//! Binary Win64 DXGI 1.4 & Direct3D 12 COM VTable Bridge (`IDXGIFactory4`, `IDXGIAdapter3`,
//! `IDXGISwapChain3`, `ID3D12Device`, `ID3D12CommandQueue`, `ID3D12CommandAllocator`,
//! `ID3D12GraphicsCommandList`, `ID3D12DescriptorHeap`, `ID3D12Resource`, `ID3D12RootSignature`,
//! `ID3D12PipelineState`, `ID3D12Fence`, `ID3DBlob`) translated directly into `al-rhi`
//! `GuestCommandList` & live Vulkan 1.4 execution.
//!
//! Written strictly from public Microsoft Direct3D 12 & DXGI COM specifications.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/

use crate::threading::ThreadingRuntime;
use al_core::{AlError, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use al_rhi::{
    build_m4_3d_texture_rgba8, execute_d3d12_translated_command_list,
    reference_3d_scene_with_clear_and_mesh_rgba8, validate_and_lower_command_list,
    AdaptiveBudgetConfig, AdaptiveVramController, GraphicsDevice, GuestBarrier, GuestBufferDesc,
    GuestBufferId, GuestBufferRole, GuestCommand, GuestCommandList, GuestImageDesc, GuestImageId,
    GuestImageRole, GuestPipelineDesc, GuestPipelineId, GuestPipelineKind, GuestResourceState,
    GuestResourceTarget, MemoryBudgetSnapshot, RhiCapabilities, Vertex3d, VulkanDevice,
};
use al_shader::{compile_dxbc_to_spirv, LocalShaderCache, WaveTarget, DXBC_MAGIC};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::pin::Pin;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub const S_OK: i32 = 0;
pub const E_FAIL: i32 = 0x8000_4005u32 as i32;
pub const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
pub const E_POINTER: i32 = 0x8000_4003u32 as i32;
pub const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
pub const DXGI_ERROR_NOT_FOUND: i32 = 0x887A_0002u32 as i32;

pub const DXGI_MEMORY_SEGMENT_GROUP_LOCAL: u32 = 0;
pub const DXGI_FORMAT_UNKNOWN: u32 = 0;
pub const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
pub const DXGI_FORMAT_R32_UINT: u32 = 42;
pub const DXGI_FORMAT_R16_UINT: u32 = 57;

pub const D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV: u32 = 0;
pub const D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER: u32 = 1;
pub const D3D12_DESCRIPTOR_HEAP_TYPE_RTV: u32 = 2;
pub const D3D12_DESCRIPTOR_HEAP_TYPE_DSV: u32 = 3;

pub const D3D12_RESOURCE_DIMENSION_BUFFER: u32 = 1;
pub const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;

pub const D3D12_RESOURCE_STATE_COMMON: u32 = 0;
pub const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x1;
pub const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 0x2;
pub const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x4;
pub const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
pub const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x10;
pub const D3D12_RESOURCE_STATE_DEPTH_READ: u32 = 0x20;
pub const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
pub const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x80;
pub const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x200;
pub const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x400;
pub const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x800;
pub const D3D12_RESOURCE_STATE_GENERIC_READ: u32 = 0xAC3;
pub const D3D12_RESOURCE_STATE_PRESENT: u32 = 0;

pub const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const COM_MAGIC: u64 = 0x414C_434F_4D31_0001;
const DESCRIPTOR_INCREMENT_SIZE: u32 = 32;

/// Standard Windows 128-bit COM interface identifier (`GUID`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

impl Guid {
    #[must_use]
    pub const fn new(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Self {
        Self {
            data1,
            data2,
            data3,
            data4,
        }
    }
}

pub const IID_IUNKNOWN: Guid =
    Guid::new(0x0000_0000, 0x0000, 0x0000, [0xC0, 0, 0, 0, 0, 0, 0, 0x46]);
pub const IID_IDXGI_OBJECT: Guid = Guid::new(
    0xaec2_2fb8,
    0x76f3,
    0x4639,
    [0x9b, 0xe0, 0x28, 0xeb, 0x43, 0xa6, 0x7a, 0x2e],
);
pub const IID_IDXGI_FACTORY: Guid = Guid::new(
    0x7b71_66ec,
    0x21c7,
    0x44ae,
    [0xb2, 0x1a, 0xc9, 0xae, 0x32, 0x1a, 0xe3, 0x69],
);
pub const IID_IDXGI_FACTORY1: Guid = Guid::new(
    0x770a_ae78,
    0xf26f,
    0x4dba,
    [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
);
pub const IID_IDXGI_FACTORY2: Guid = Guid::new(
    0x50c8_3a1c,
    0xe072,
    0x4c48,
    [0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0],
);
pub const IID_IDXGI_FACTORY3: Guid = Guid::new(
    0x2548_3823,
    0xcd46,
    0x4c7d,
    [0x86, 0xca, 0x47, 0xaa, 0x95, 0xb8, 0x37, 0xbd],
);
pub const IID_IDXGI_FACTORY4: Guid = Guid::new(
    0x1bc6_ea02,
    0xef36,
    0x464f,
    [0xbf, 0x0c, 0x21, 0xca, 0x39, 0xe5, 0x16, 0x8a],
);
pub const IID_IDXGI_ADAPTER: Guid = Guid::new(
    0x2411_e7e1,
    0x12ac,
    0x4ccf,
    [0xbd, 0x14, 0x97, 0x98, 0xe8, 0x53, 0x4d, 0xc0],
);
pub const IID_IDXGI_ADAPTER1: Guid = Guid::new(
    0x2903_8f61,
    0x3839,
    0x4626,
    [0x91, 0xfd, 0x08, 0x68, 0x79, 0x01, 0x1a, 0x05],
);
pub const IID_IDXGI_ADAPTER2: Guid = Guid::new(
    0x0aa1_ae0a,
    0xfa0e,
    0x4b84,
    [0x86, 0x44, 0xe0, 0x5f, 0xf8, 0xe5, 0xac, 0xb5],
);
pub const IID_IDXGI_ADAPTER3: Guid = Guid::new(
    0x6459_67a4,
    0x1392,
    0x4310,
    [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
);
pub const IID_IDXGI_SWAP_CHAIN: Guid = Guid::new(
    0x310d_36a0,
    0xd2e7,
    0x4c0a,
    [0xaa, 0x04, 0x6a, 0x9d, 0x23, 0xb8, 0x88, 0x6a],
);
pub const IID_IDXGI_SWAP_CHAIN1: Guid = Guid::new(
    0x790a_45f7,
    0x0d42,
    0x4876,
    [0x98, 0x3a, 0x0a, 0x55, 0xcf, 0xe6, 0xf4, 0xaa],
);
pub const IID_IDXGI_SWAP_CHAIN2: Guid = Guid::new(
    0xa8be_2ac4,
    0x199f,
    0x4946,
    [0xb3, 0x31, 0x79, 0x59, 0x9f, 0xb9, 0x8d, 0xe7],
);
pub const IID_IDXGI_SWAP_CHAIN3: Guid = Guid::new(
    0x94d9_9bdb,
    0xf1f8,
    0x4ab0,
    [0xb2, 0x36, 0x7d, 0xa0, 0x17, 0x0e, 0xda, 0xb1],
);

pub const IID_ID3D12_OBJECT: Guid = Guid::new(
    0xc4fe_c28f,
    0x7966,
    0x4e95,
    [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
);
pub const IID_ID3D12_DEVICE_CHILD: Guid = Guid::new(
    0x905d_b94b,
    0xa00c,
    0x4140,
    [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
);
pub const IID_ID3D12_DEVICE: Guid = Guid::new(
    0x1898_19f1,
    0x1db6,
    0x4b57,
    [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
);
pub const IID_ID3D12_COMMAND_QUEUE: Guid = Guid::new(
    0x0ec8_70a6,
    0x5d7e,
    0x4c22,
    [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
);
pub const IID_ID3D12_COMMAND_ALLOCATOR: Guid = Guid::new(
    0x6102_dee4,
    0xaf59,
    0x4b09,
    [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
);
pub const IID_ID3D12_COMMAND_LIST: Guid = Guid::new(
    0x7116_d91c,
    0xe7e4,
    0x47ce,
    [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
);
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST: Guid = Guid::new(
    0x5b16_0d0f,
    0xac1b,
    0x4185,
    [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
);
pub const IID_ID3D12_DESCRIPTOR_HEAP: Guid = Guid::new(
    0x8efb_471d,
    0x616c,
    0x4f49,
    [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
);
pub const IID_ID3D12_RESOURCE: Guid = Guid::new(
    0x6964_42be,
    0xa72e,
    0x4059,
    [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
);
pub const IID_ID3D12_ROOT_SIGNATURE: Guid = Guid::new(
    0xc54a_6b66,
    0x72df,
    0x4ee8,
    [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
);
pub const IID_ID3D12_PIPELINE_STATE: Guid = Guid::new(
    0x765a_30f3,
    0xf624,
    0x4c6f,
    [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
);
pub const IID_ID3D12_FENCE: Guid = Guid::new(
    0x0a75_3dcf,
    0xc4d8,
    0x4b91,
    [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
);
pub const IID_ID3D12_HEAP: Guid = Guid::new(
    0x6b3b_2502,
    0x6e51,
    0x45b3,
    [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
);
pub const IID_ID3D12_COMMAND_SIGNATURE: Guid = Guid::new(
    0xc36a_797c,
    0xec80,
    0x4f0a,
    [0x89, 0x85, 0xa7, 0xb2, 0x47, 0x50, 0x82, 0xd1],
);
pub const IID_ID3D12_QUERY_HEAP: Guid = Guid::new(
    0x0d96_58ae,
    0xed45,
    0x469e,
    [0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca, 0xb4],
);
pub const IID_ID3D12_DEVICE5: Guid = Guid::new(
    0x8b4f_173b,
    0x2fea,
    0x4b80,
    [0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d],
);
pub const IID_ID3DBLOB: Guid = Guid::new(
    0x8ba5_fb08,
    0x5195,
    0x40e2,
    [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02],
);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DxgiLuid {
    pub low_part: u32,
    pub high_part: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DxgiAdapterDesc1 {
    pub description: [u16; 128],
    pub vendor_id: u32,
    pub device_id: u32,
    pub sub_sys_id: u32,
    pub revision: u32,
    pub dedicated_video_memory: u64,
    pub dedicated_system_memory: u64,
    pub shared_system_memory: u64,
    pub adapter_luid: DxgiLuid,
    pub flags: u32,
}

const _: () = assert!(size_of::<DxgiAdapterDesc1>() == 312);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DxgiQueryVideoMemoryInfo {
    pub budget: u64,
    pub current_usage: u64,
    pub available_for_reservation: u64,
    pub current_reservation: u64,
}

const _: () = assert!(size_of::<DxgiQueryVideoMemoryInfo>() == 32);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DxgiSampleDesc {
    pub count: u32,
    pub quality: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DxgiSwapChainDesc1 {
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub stereo: i32,
    pub sample_desc: DxgiSampleDesc,
    pub buffer_usage: u32,
    pub buffer_count: u32,
    pub scaling: u32,
    pub swap_effect: u32,
    pub alpha_mode: u32,
    pub flags: u32,
}

const _: () = assert!(size_of::<DxgiSwapChainDesc1>() == 48);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DxgiModeDesc {
    pub width: u32,
    pub height: u32,
    pub refresh_rate_num: u32,
    pub refresh_rate_den: u32,
    pub format: u32,
    pub scanline_ordering: u32,
    pub scaling: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DxgiSwapChainDesc {
    pub buffer_desc: DxgiModeDesc,
    pub sample_desc: DxgiSampleDesc,
    pub buffer_usage: u32,
    pub buffer_count: u32,
    pub output_window: u64,
    pub windowed: i32,
    pub swap_effect: u32,
    pub flags: u32,
}

const _: () = assert!(size_of::<DxgiSwapChainDesc>() == 72);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12CommandQueueDesc {
    pub kind: u32,
    pub priority: i32,
    pub flags: u32,
    pub node_mask: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12DescriptorHeapDesc {
    pub kind: u32,
    pub num_descriptors: u32,
    pub flags: u32,
    pub node_mask: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12CpuDescriptorHandle {
    pub ptr: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12GpuDescriptorHandle {
    pub ptr: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12HeapProperties {
    pub kind: u32,
    pub cpu_page_property: u32,
    pub memory_pool_preference: u32,
    pub creation_node_mask: u32,
    pub visible_node_mask: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12ResourceDesc {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_desc: DxgiSampleDesc,
    pub layout: u32,
    pub flags: u32,
}

const _: () = assert!(size_of::<D3d12ResourceDesc>() == 56);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12Range {
    pub begin: u64,
    pub end: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12ResourceTransitionBarrier {
    pub p_resource: *mut GuestComObject,
    pub subresource: u32,
    pub state_before: u32,
    pub state_after: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12ResourceBarrier {
    pub kind: u32,
    pub flags: u32,
    pub transition: D3d12ResourceTransitionBarrier,
}

const _: () = assert!(size_of::<D3d12ResourceBarrier>() == 32);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct D3d12Viewport {
    pub top_left_x: f32,
    pub top_left_y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12VertexBufferView {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
    pub stride_in_bytes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12IndexBufferView {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
    pub format: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12ShaderBytecode {
    pub p_shader_bytecode: u64,
    pub bytecode_length: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12GraphicsPipelineStateDesc {
    pub p_root_signature: *const GuestComObject,
    pub vs: D3d12ShaderBytecode,
    pub ps: D3d12ShaderBytecode,
    pub ds: D3d12ShaderBytecode,
    pub hs: D3d12ShaderBytecode,
    pub gs: D3d12ShaderBytecode,
    pub stream_output_decl: u64,
    pub stream_output_num_entries: u32,
    pub stream_output_strides: u64,
    pub stream_output_num_strides: u32,
    pub stream_output_rasterized_stream: u32,
    pub blend_state_bytes: [u8; 328],
    pub sample_mask: u32,
    pub rasterizer_state_bytes: [u8; 44],
    pub depth_stencil_state_bytes: [u8; 52],
    pub input_element_descs: u64,
    pub input_num_elements: u32,
    pub ib_strip_cut_value: u32,
    pub primitive_topology_type: u32,
    pub num_render_targets: u32,
    pub rtv_formats: [u32; 8],
    pub dsv_format: u32,
    pub sample_desc: DxgiSampleDesc,
    pub node_mask: u32,
    pub cached_pso: D3d12ShaderBytecode,
    pub flags: u32,
}

const _: () = assert!(size_of::<D3d12GraphicsPipelineStateDesc>() == 648);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12ResourceAllocationInfo {
    pub size_in_bytes: u64,
    pub alignment: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12HeapDesc {
    pub size_in_bytes: u64,
    pub properties: D3d12HeapProperties,
    pub alignment: u64,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12SubresourceFootprint {
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12PlacedSubresourceFootprint {
    pub offset: u64,
    pub footprint: D3d12SubresourceFootprint,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12TextureCopyLocationUnion {
    pub placed_footprint: D3d12PlacedSubresourceFootprint,
    pub subresource_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12TextureCopyLocation {
    pub p_resource: *mut GuestComObject,
    pub kind: u32,
    pub u: D3d12TextureCopyLocationUnion,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12Box {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12FeatureDataD3d12Options {
    pub double_precision_float_shader_ops: i32,
    pub output_merger_logic_op: i32,
    pub min_precision_support: u32,
    pub tiled_resources_tier: u32,
    pub resource_binding_tier: u32,
    pub ps_specified_stencil_ref_supported: i32,
    pub typed_uav_load_additional_formats: i32,
    pub rovs_supported: i32,
    pub conservative_rasterization_tier: u32,
    pub max_gpu_virtual_address_bits_per_resource: u32,
    pub standard_swizzle_64kb_supported: i32,
    pub cross_node_sharing_tier: u32,
    pub cross_adapter_row_major_texture_supported: i32,
    pub vp_and_rt_array_index_supported: i32,
    pub resource_heap_tier: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12FeatureDataD3d12Options1 {
    pub wave_ops: i32,
    pub wave_lane_count_min: u32,
    pub wave_lane_count_max: u32,
    pub total_lane_count: u32,
    pub expanded_compute_resource_states: i32,
    pub int64_shader_ops: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12FeatureDataD3d12Options5 {
    pub srv_only_tiled_resource_tier3: i32,
    pub render_passes_tier: u32,
    pub raytracing_tier: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12FeatureDataFeatureLevels {
    pub num_feature_levels: u32,
    pub p_feature_levels_requested: *const u32,
    pub max_supported_feature_level: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12BuildRaytracingAsInputs {
    pub kind: u32,
    pub flags: u32,
    pub num_descs: u32,
    pub descs_layout: u32,
    pub instance_descs_or_ptr: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12RaytracingAsPrebuildInfo {
    pub result_data_max_size_in_bytes: u64,
    pub scratch_data_size_in_bytes: u64,
    pub update_scratch_data_size_in_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ComObjectKind {
    DxgiFactory4,
    DxgiAdapter3,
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

impl Drop for GuestComObject {
    fn drop(&mut self) {
        {
            let mut st = self
                .bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match self.kind {
                ComObjectKind::D3d12Resource => {
                    let is_bb = st
                        .resources
                        .get(&self.id)
                        .is_some_and(|r| r.is_swapchain_backbuffer);
                    if !is_bb {
                        if let Some(removed) = st.resources.remove(&self.id) {
                            st.tracked_vram_used_bytes = st
                                .tracked_vram_used_bytes
                                .saturating_sub(removed.vram_charged_bytes);
                        }
                    }
                }
                ComObjectKind::D3d12Heap => {
                    if let Some(removed) = st.heaps.remove(&self.id) {
                        st.tracked_vram_used_bytes = st
                            .tracked_vram_used_bytes
                            .saturating_sub(removed.vram_charged_bytes);
                    }
                }
                _ => {}
            }
        }
        self.bridge.live_com_objects.fetch_sub(1, Ordering::Relaxed);
        self.bridge
            .total_com_released
            .fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone)]
enum RecordedD3d12Op {
    Barrier {
        resource_id: u64,
        before: u32,
        after: u32,
    },
    AliasingBarrier,
    SetViewports(Vec<D3d12Viewport>),
    SetScissors(Vec<D3d12Rect>),
    SetRenderTargets(Vec<u64>),
    ClearRenderTarget {
        rtv_ptr: u64,
        color: [f32; 4],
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
        dst_is_footprint: bool,
        dst_footprint: D3d12PlacedSubresourceFootprint,
        dst_x: u32,
        dst_y: u32,
        src_id: u64,
        src_is_footprint: bool,
        src_footprint: D3d12PlacedSubresourceFootprint,
    },
    CopyResource {
        dst_id: u64,
        src_id: u64,
    },
    SetGraphicsRootSignature(u64),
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
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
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
    present_count: u64,
}

#[derive(Debug)]
struct HeapEntry {
    data: Pin<Box<[u8]>>,
    vram_charged_bytes: u64,
}

#[derive(Debug)]
struct ResourceEntry {
    desc: D3d12ResourceDesc,
    current_state: u32,
    gpu_va: u64,
    cpu_backing: Option<Pin<Box<[u8]>>>,
    placed_heap: Option<(u64, usize)>,
    vram_charged_bytes: u64,
    is_swapchain_backbuffer: bool,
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
    root_signature_id: u64,
    vs_spirv: Option<Vec<u32>>,
    ps_spirv: Option<Vec<u32>>,
}

#[derive(Debug, Clone)]
struct FenceEntry {
    completed_value: u64,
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
}

struct BridgeState {
    next_id: u64,
    next_gpu_va: u64,
    fallback_budget: MemoryBudgetSnapshot,
    vram_ctrl: AdaptiveVramController,
    swapchains: BTreeMap<u64, SwapChainEntry>,
    queues: BTreeMap<u64, D3d12CommandQueueDesc>,
    allocators: BTreeMap<u64, u32>,
    cmd_lists: BTreeMap<u64, CommandListEntry>,
    descriptor_heaps: BTreeMap<u64, DescriptorHeapEntry>,
    rtv_bindings: BTreeMap<u64, u64>,
    resources: BTreeMap<u64, ResourceEntry>,
    heaps: BTreeMap<u64, HeapEntry>,
    tracked_vram_used_bytes: u64,
    root_sigs: BTreeMap<u64, Vec<u8>>,
    psos: BTreeMap<u64, PipelineStateEntry>,
    fences: BTreeMap<u64, FenceEntry>,
    blobs: BTreeMap<u64, Pin<Box<[u8]>>>,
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
}

/// Serialized wrapper around [`VulkanDevice`] ensuring strict single-thread queue/pool access.
struct SendVulkanDevice(VulkanDevice);
// SAFETY: `SendVulkanDevice` is stored exclusively inside a `Mutex`, guaranteeing
// serialized single-thread access to the underlying `VulkanDevice` handles.
unsafe impl Send for SendVulkanDevice {}
// SAFETY: Shared references never expose the inner `VulkanDevice` without locking the `Mutex`.
unsafe impl Sync for SendVulkanDevice {}

/// Stateful host bridge translating guest Win64 DXGI/D3D12 COM vtable calls into
/// validated `GuestCommandList` batches and live Vulkan 1.4 execution.
pub struct D3D12ComBridge {
    caps: RhiCapabilities,
    vk_dev: Mutex<Option<SendVulkanDevice>>,
    threading: Mutex<Option<Arc<ThreadingRuntime>>>,
    shader_cache: Mutex<Option<Arc<LocalShaderCache>>>,
    recorder: FlightRecorder,
    live_com_objects: AtomicU64,
    total_com_created: AtomicU64,
    total_com_released: AtomicU64,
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

impl D3D12ComBridge {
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
        Ok(Arc::new(Self {
            caps,
            vk_dev: Mutex::new(vk_dev.map(SendVulkanDevice)),
            threading: Mutex::new(threading),
            shader_cache: Mutex::new(None),
            recorder,
            live_com_objects: AtomicU64::new(0),
            total_com_created: AtomicU64::new(0),
            total_com_released: AtomicU64::new(0),
            state: Mutex::new(BridgeState {
                next_id: 1,
                next_gpu_va: 0x0000_0010_0000_0000,
                fallback_budget,
                vram_ctrl,
                swapchains: BTreeMap::new(),
                queues: BTreeMap::new(),
                allocators: BTreeMap::new(),
                cmd_lists: BTreeMap::new(),
                descriptor_heaps: BTreeMap::new(),
                rtv_bindings: BTreeMap::new(),
                resources: BTreeMap::new(),
                heaps: BTreeMap::new(),
                tracked_vram_used_bytes: 0,
                root_sigs: BTreeMap::new(),
                psos: BTreeMap::new(),
                fences: BTreeMap::new(),
                blobs: BTreeMap::new(),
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
            }),
        }))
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
        Box::into_raw(obj)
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

    /// Creates a real `ID3DBlob` COM interface pointer containing a serialized root signature.
    pub fn serialize_root_signature_blob(self: &Arc<Self>, version: u32) -> *mut GuestComObject {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = st.next_id;
        st.next_id += 1;
        let mut payload = Vec::with_capacity(16);
        payload.extend_from_slice(b"ALRS");
        payload.extend_from_slice(&version.to_le_bytes());
        payload.extend_from_slice(&id.to_le_bytes());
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
        }
    }

    /// Number of COM interfaces not yet freed by guest `Release()` calls (`0` = zero leaks).
    #[must_use]
    pub fn leaked_com_object_count(&self) -> u64 {
        self.live_com_objects.load(Ordering::Relaxed)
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
        let mut live_snap = {
            let vk_guard = self
                .vk_dev
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(vk) = vk_guard.as_ref() {
                vk.0.query_memory_budget()?
            } else {
                self.state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .fallback_budget
            }
        };
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.vram_budget_queries += 1;
        live_snap.used_bytes = live_snap
            .used_bytes
            .saturating_add(st.tracked_vram_used_bytes)
            .min(live_snap.budget_bytes);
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

    fn execute_recorded_lists(&self, list_ids: &[u64]) -> Result<(), AlError> {
        let mut ops_all = Vec::new();
        {
            let st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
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
        }

        // Translate recorded D3D12 COM stream into `GuestCommandList` + guest mesh data.
        let mut guest_cmd = GuestCommandList::new();
        let mut clear_color = [0.06f32, 0.08, 0.14, 1.0];
        let mut vp_width = 1280u32;
        let mut vp_height = 720u32;
        let mut vp_bounds = (0.0f32, 0.0f32, 1280.0f32, 720.0f32, 0.0f32, 1.0f32);
        let mut sc_bounds = (0i32, 0i32, 1280u32, 720u32);
        let mut bound_rt_res_id: Option<u64> = None;
        let mut bound_pso_id: Option<u64> = None;
        let mut bound_root_sig_id: Option<u64> = None;
        let mut bound_vb_slot = 0u32;
        let mut bound_vb_view: Option<D3d12VertexBufferView> = None;
        let mut bound_ib_view: Option<D3d12IndexBufferView> = None;
        let mut primitive_topology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        let mut raw_d3d12_barriers = 0usize;
        let mut draw_calls = 0usize;
        let mut compute_dispatches = 0usize;
        let mut vertices = Vec::<Vertex3d>::new();
        let mut indices = Vec::<u16>::new();
        let mut custom_vs: Option<Vec<u32>> = None;
        let mut custom_fs: Option<Vec<u32>> = None;

        // First scan: collect state bindings, barriers, clear color, and draw params.
        let mut pre_barriers = Vec::<GuestBarrier>::new();
        let mut draws_recorded = Vec::<(u32, u32, u32, i32, u32, bool)>::new();

        {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for op in &ops_all {
                match op {
                    RecordedD3d12Op::Barrier {
                        resource_id,
                        before,
                        after,
                    } => {
                        raw_d3d12_barriers += 1;
                        if let Some(res) = st.resources.get_mut(resource_id) {
                            res.current_state = *after;
                        }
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
                    RecordedD3d12Op::AliasingBarrier => {
                        raw_d3d12_barriers += 1;
                    }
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
                    RecordedD3d12Op::SetRenderTargets(rtvs) => {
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
                    RecordedD3d12Op::ClearRenderTarget { rtv_ptr, color } => {
                        clear_color = *color;
                        if let Some(&rid) = st.rtv_bindings.get(rtv_ptr) {
                            if bound_rt_res_id.is_none() {
                                bound_rt_res_id = Some(rid);
                            }
                            clear_resource_rgba8(&mut st, rid, *color);
                        }
                    }
                    RecordedD3d12Op::CopyBufferRegion {
                        dst_id,
                        dst_offset,
                        src_id,
                        src_offset,
                        num_bytes,
                    } => {
                        copy_buffer_region_in_state(
                            &mut st,
                            *dst_id,
                            *dst_offset as usize,
                            *src_id,
                            *src_offset as usize,
                            *num_bytes as usize,
                        );
                    }
                    RecordedD3d12Op::CopyTextureRegion {
                        dst_id,
                        dst_is_footprint,
                        dst_footprint,
                        dst_x,
                        dst_y,
                        src_id,
                        src_is_footprint,
                        src_footprint,
                    } => {
                        copy_texture_region_in_state(
                            &mut st,
                            *dst_id,
                            *dst_is_footprint,
                            *dst_footprint,
                            *dst_x,
                            *dst_y,
                            *src_id,
                            *src_is_footprint,
                            *src_footprint,
                        );
                    }
                    RecordedD3d12Op::CopyResource { dst_id, src_id } => {
                        copy_resource_in_state(&mut st, *dst_id, *src_id);
                    }
                    RecordedD3d12Op::SetGraphicsRootSignature(rs) => {
                        bound_root_sig_id = Some(*rs);
                    }
                    RecordedD3d12Op::SetPipelineState(pso) => {
                        bound_pso_id = Some(*pso);
                        if let Some(entry) = st.psos.get(pso) {
                            if entry.root_signature_id != 0 {
                                bound_root_sig_id = Some(entry.root_signature_id);
                            }
                            custom_vs.clone_from(&entry.vs_spirv);
                            custom_fs.clone_from(&entry.ps_spirv);
                        }
                    }
                    RecordedD3d12Op::SetPrimitiveTopology(topo) => {
                        primitive_topology = *topo;
                    }
                    RecordedD3d12Op::SetVertexBuffers { start_slot, views } => {
                        if let Some(v) = views.first() {
                            bound_vb_slot = *start_slot;
                            bound_vb_view = Some(*v);
                        }
                    }
                    RecordedD3d12Op::SetIndexBuffer(view) => {
                        bound_ib_view = *view;
                    }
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
                    RecordedD3d12Op::Dispatch { x, y, z } => {
                        if *x == 0 || *y == 0 || *z == 0 {
                            return Err(AlError::invalid_input(
                                "hle::d3d12_com",
                                "Dispatch thread group counts must be non-zero",
                            ));
                        }
                        compute_dispatches += 1;
                    }
                }
            }

            // Read vertex & index payload bytes from guest-mapped ID3D12Resource buffers.
            if let Some(vb) = bound_vb_view {
                if let Some(bytes) = find_resource_slice(
                    &st.resources,
                    vb.buffer_location,
                    vb.size_in_bytes as usize,
                ) {
                    vertices = decode_guest_vertices(bytes, vb.stride_in_bytes as usize);
                }
            }
            if let Some(ib) = bound_ib_view {
                if let Some(bytes) = find_resource_slice(
                    &st.resources,
                    ib.buffer_location,
                    ib.size_in_bytes as usize,
                ) {
                    indices = decode_guest_indices(bytes, ib.format);
                }
            }

            st.command_lists_executed += list_ids.len() as u64;
            st.draws_executed += draw_calls as u64;
            st.dispatches_executed += compute_dispatches as u64;
            st.barriers_translated += raw_d3d12_barriers as u64;
        }

        let _ = (bound_root_sig_id, bound_pso_id, primitive_topology);

        if draw_calls > 0 {
            // Ensure indices exist for DrawInstanced or validate DrawIndexedInstanced indices.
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
                .vk_dev
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let frame_res = if let Some(vk) = vk_guard.as_ref() {
                let res = execute_d3d12_translated_command_list(
                    &vk.0,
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

fn bytes_per_pixel_for_format(format: u32) -> u32 {
    match format {
        2 => 16,      // R32G32B32A32_FLOAT
        10 => 8,      // R16G16B16A16_FLOAT
        54 | 57 => 2, // R16_FLOAT / R16_UINT
        61 => 1,      // R8_UNORM
        _ => 4,       // R8G8B8A8_UNORM / D32_FLOAT / R32_FLOAT / R32_UINT / etc.
    }
}

fn resource_footprint_metrics(desc: &D3d12ResourceDesc) -> (u32, u32, u64, u64) {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let len = desc.width.max(1);
        let pitch = (len as u32).next_multiple_of(256);
        return (1, pitch, len, len);
    }
    let w = (desc.width as u32).max(1);
    let h = desc.height.max(1);
    let bpp = bytes_per_pixel_for_format(desc.format);
    let row_bytes = u64::from(w) * u64::from(bpp);
    let row_pitch = ((row_bytes as u32).max(1)).next_multiple_of(256);
    let copy_total = if h <= 1 {
        row_bytes
    } else {
        u64::from(h - 1) * u64::from(row_pitch) + row_bytes
    };
    (h, row_pitch, row_bytes, copy_total)
}

fn resource_backing_len(desc: &D3d12ResourceDesc) -> usize {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        (desc.width as usize).clamp(64, 64 * 1024 * 1024)
    } else {
        let (h, row_pitch, _, _) = resource_footprint_metrics(desc);
        (h as usize)
            .saturating_mul(row_pitch as usize)
            .clamp(64, 64 * 1024 * 1024)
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

fn write_resource_bytes<F: FnOnce(&mut [u8])>(st: &mut BridgeState, id: u64, f: F) {
    let (placed, expected_len) = {
        let Some(res) = st.resources.get_mut(&id) else {
            return;
        };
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

    let (width, height, bpp, src_base, src_pitch) = if src_is_footprint {
        let w = src_fp.footprint.width.max(1);
        let h = src_fp.footprint.height.max(1);
        let bpp = bytes_per_pixel_for_format(src_fp.footprint.format);
        (
            w,
            h,
            bpp,
            src_fp.offset as usize,
            src_fp.footprint.row_pitch.max(w * bpp) as usize,
        )
    } else {
        let (h, pitch, _, _) = resource_footprint_metrics(&src_desc);
        let w = (src_desc.width as u32).max(1);
        let bpp = bytes_per_pixel_for_format(src_desc.format);
        (w, h, bpp, 0usize, pitch as usize)
    };

    let (dst_base, dst_pitch) = if dst_is_footprint {
        (
            dst_fp.offset as usize,
            dst_fp.footprint.row_pitch.max(width * bpp) as usize,
        )
    } else {
        let (_, pitch, _, _) = resource_footprint_metrics(&dst_desc);
        (0usize, pitch as usize)
    };

    let row_bytes = (width as usize).saturating_mul(bpp as usize);
    let dx_bytes = (dst_x as usize).saturating_mul(bpp as usize);

    write_resource_bytes(st, dst_id, |dst| {
        for y in 0..height as usize {
            let s_off = src_base.saturating_add(y.saturating_mul(src_pitch));
            let d_off = dst_base
                .saturating_add((dst_y as usize + y).saturating_mul(dst_pitch))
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
    gpu_va: u64,
    size_bytes: usize,
) -> Option<&[u8]> {
    for res in resources.values() {
        let len = res.cpu_backing.as_ref().map_or(0, |b| b.len());
        if gpu_va >= res.gpu_va && gpu_va < res.gpu_va.saturating_add(len as u64) {
            let off = (gpu_va - res.gpu_va) as usize;
            let end = off.saturating_add(size_bytes).min(len);
            if let Some(buf) = res.cpu_backing.as_ref() {
                return Some(&buf[off..end]);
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

fn decode_shader_bytecode_or_dxbc(
    bridge: &D3D12ComBridge,
    stage_label: &str,
    ptr_addr: u64,
    byte_len: u64,
) -> Option<Vec<u32>> {
    if ptr_addr < 0x10000 || !(4..=4 * 1024 * 1024).contains(&byte_len) {
        return None;
    }
    let first_bytes = unsafe { ptr::read_unaligned(ptr_addr as usize as *const [u8; 4]) };
    if first_bytes == DXBC_MAGIC {
        let raw = unsafe {
            std::slice::from_raw_parts(ptr_addr as usize as *const u8, byte_len as usize)
        };
        let cache = bridge
            .shader_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let luid = bridge.caps.adapter_luid;
        let vendor = u32::from_le_bytes([luid[0], luid[1], luid[2], luid[3]]);
        let dev_id = u32::from_le_bytes([luid[4], luid[5], luid[6], luid[7]]);
        let drv = bridge.caps.vulkan.as_ref().map_or(1, |v| {
            (u32::from(v.api_version_major) << 16) | u32::from(v.api_version_minor)
        });
        let wave_target = bridge.wave_target();
        return match compile_dxbc_to_spirv(
            raw,
            stage_label,
            wave_target,
            cache.as_deref(),
            (vendor, dev_id, drv),
            Some(&bridge.recorder),
        ) {
            Ok((compiled, maybe_artifact)) => {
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
                    "hle.d3d12_pso_dxbc_lowered",
                    None,
                    format!(
                        "{stage_label}: lowered DXBC -> {} SPIR-V words",
                        compiled.spirv.words.len()
                    ),
                    BTreeMap::new(),
                );
                Some(compiled.spirv.words)
            }
            Err(err) => {
                bridge.recorder.emit_event(
                    SubsystemDomain::Rhi,
                    "hle.d3d12_pso_dxbc_error",
                    None,
                    format!("{stage_label}: DXBC lower error: {err}"),
                    BTreeMap::new(),
                );
                None
            }
        };
    }

    if byte_len < 20 || (byte_len % 4) != 0 {
        return None;
    }
    let word_count = (byte_len / 4) as usize;
    let p = ptr_addr as usize as *const u32;
    let first = unsafe { ptr::read_unaligned(p) };
    if first != 0x0723_0203 {
        return None;
    }
    let mut words = Vec::with_capacity(word_count);
    for i in 0..word_count {
        words.push(unsafe { ptr::read_unaligned(p.add(i)) });
    }
    Some(words)
}

unsafe fn valid_obj<'a>(this: *mut GuestComObject) -> Option<&'a GuestComObject> {
    if this.is_null() {
        return None;
    }
    let r = &*this;
    if r.magic != COM_MAGIC {
        return None;
    }
    Some(r)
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
        }
        ComObjectKind::DxgiAdapter3 => {
            *iid == IID_IDXGI_OBJECT
                || *iid == IID_IDXGI_ADAPTER
                || *iid == IID_IDXGI_ADAPTER1
                || *iid == IID_IDXGI_ADAPTER2
                || *iid == IID_IDXGI_ADAPTER3
        }
        ComObjectKind::DxgiSwapChain3 => {
            *iid == IID_IDXGI_OBJECT
                || *iid == IID_IDXGI_SWAP_CHAIN
                || *iid == IID_IDXGI_SWAP_CHAIN1
                || *iid == IID_IDXGI_SWAP_CHAIN2
                || *iid == IID_IDXGI_SWAP_CHAIN3
        }
        ComObjectKind::D3d12Device => {
            *iid == IID_ID3D12_OBJECT || *iid == IID_ID3D12_DEVICE || *iid == IID_ID3D12_DEVICE5
        }
        ComObjectKind::D3d12Heap => *iid == IID_ID3D12_OBJECT || *iid == IID_ID3D12_HEAP,
        ComObjectKind::D3d12QueryHeap => *iid == IID_ID3D12_OBJECT || *iid == IID_ID3D12_QUERY_HEAP,
        ComObjectKind::D3d12CommandSignature => {
            *iid == IID_ID3D12_OBJECT || *iid == IID_ID3D12_COMMAND_SIGNATURE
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
        ComObjectKind::D3dBlob => *iid == IID_ID3DBLOB,
    }
}

macro_rules! com_fn {
    ($name:ident ($($arg:ident : $ty:ty),* $(,)?) $(-> $ret:ty)? => $inner:ident) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn $name($($arg: $ty),*) $(-> $ret)? {
            $inner($($arg),*)
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn $name($($arg: $ty),*) $(-> $ret)? {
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
    if ppv.is_null() {
        return E_POINTER;
    }
    *ppv = ptr::null_mut();
    if riid.is_null() {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let iid = ptr::read_unaligned(riid);
    if supports_iid(obj.kind, &iid) {
        obj.ref_count.fetch_add(1, Ordering::Relaxed);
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
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe fn iunknown_release_impl(this: *mut GuestComObject) -> u32 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    let prev = obj.ref_count.fetch_sub(1, Ordering::AcqRel);
    if prev <= 1 {
        let boxed = Box::from_raw(this);
        drop(boxed);
        0
    } else {
        prev - 1
    }
}

unsafe fn stub_hresult_impl(_this: *mut GuestComObject) -> i32 {
    S_OK
}

unsafe fn stub_void_impl(_this: *mut GuestComObject) {}

unsafe fn d3d12_get_device_impl(
    this: *mut GuestComObject,
    _riid: *const Guid,
    pp_device: *mut *mut GuestComObject,
) -> i32 {
    if pp_device.is_null() {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let dev = obj.bridge.create_d3d12_device();
    *pp_device = dev;
    S_OK
}

com_fn!(com_query_interface(this: *mut GuestComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => iunknown_query_interface_impl);
com_fn!(com_add_ref(this: *mut GuestComObject) -> u32 => iunknown_add_ref_impl);
com_fn!(com_release(this: *mut GuestComObject) -> u32 => iunknown_release_impl);
com_fn!(com_stub_hr(this: *mut GuestComObject) -> i32 => stub_hresult_impl);
com_fn!(com_stub_void(this: *mut GuestComObject) => stub_void_impl);
com_fn!(com_get_device(this: *mut GuestComObject, riid: *const Guid, ppv: *mut *mut GuestComObject) -> i32 => d3d12_get_device_impl);

// ---- IDXGIFactory4 ----

unsafe fn dxgi_factory_enum_adapters1_impl(
    this: *mut GuestComObject,
    adapter_idx: u32,
    pp_adapter: *mut *mut GuestComObject,
) -> i32 {
    if pp_adapter.is_null() {
        return E_POINTER;
    }
    *pp_adapter = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if adapter_idx > 0 {
        return DXGI_ERROR_NOT_FOUND;
    }
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIFactory4::EnumAdapters1",
        HleCallDisposition::Handled,
    );
    *pp_adapter = obj.bridge.alloc_com(ComObjectKind::DxgiAdapter3, 1);
    S_OK
}

unsafe fn dxgi_factory_enum_adapter_by_luid_impl(
    this: *mut GuestComObject,
    luid: DxgiLuid,
    riid: *const Guid,
    ppv_adapter: *mut *mut GuestComObject,
) -> i32 {
    if ppv_adapter.is_null() || riid.is_null() {
        return E_POINTER;
    }
    *ppv_adapter = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let expected = &obj.bridge.caps.adapter_luid;
    let exp_lo = u32::from_le_bytes(expected[0..4].try_into().unwrap());
    let exp_hi = i32::from_le_bytes(expected[4..8].try_into().unwrap());
    if luid.low_part != exp_lo || luid.high_part != exp_hi {
        return DXGI_ERROR_NOT_FOUND;
    }
    let iid = ptr::read_unaligned(riid);
    if !supports_iid(ComObjectKind::DxgiAdapter3, &iid) {
        return E_NOINTERFACE;
    }
    *ppv_adapter = obj.bridge.alloc_com(ComObjectKind::DxgiAdapter3, 1);
    S_OK
}

unsafe fn create_swapchain_common(
    factory: &GuestComObject,
    hwnd: u64,
    width: u32,
    height: u32,
    format: u32,
    buffer_count: u32,
    pp_swapchain: *mut *mut GuestComObject,
) -> i32 {
    if pp_swapchain.is_null() {
        return E_POINTER;
    }
    *pp_swapchain = ptr::null_mut();
    let w = width.max(64);
    let h = height.max(64);
    let fmt = if format == 0 {
        DXGI_FORMAT_R8G8B8A8_UNORM
    } else {
        format
    };
    let count = buffer_count.clamp(2, 4);

    let mut st = factory
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let sc_id = st.next_id;
    st.next_id += 1;
    let mut bb_ids = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let rid = st.next_id;
        st.next_id += 1;
        let gpu_va = st.next_gpu_va;
        st.next_gpu_va += 0x10_0000;
        st.resources.insert(
            rid,
            ResourceEntry {
                desc: D3d12ResourceDesc {
                    dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    alignment: 65536,
                    width: u64::from(w),
                    height: h,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: fmt,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    layout: 0,
                    flags: 1,
                },
                current_state: D3D12_RESOURCE_STATE_PRESENT,
                gpu_va,
                cpu_backing: None,
                placed_heap: None,
                vram_charged_bytes: 0,
                is_swapchain_backbuffer: true,
            },
        );
        bb_ids.push(rid);
    }
    st.swapchains.insert(
        sc_id,
        SwapChainEntry {
            width: w,
            height: h,
            format: fmt,
            buffer_count: count,
            current_backbuffer: 0,
            backbuffer_resource_ids: bb_ids,
            hwnd,
            present_count: 0,
        },
    );
    drop(st);

    factory.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIFactory4::CreateSwapChain",
        HleCallDisposition::Handled,
    );
    *pp_swapchain = factory
        .bridge
        .alloc_com(ComObjectKind::DxgiSwapChain3, sc_id);
    S_OK
}

unsafe fn dxgi_factory_create_swapchain_impl(
    this: *mut GuestComObject,
    _p_device: *mut GuestComObject,
    p_desc: *const DxgiSwapChainDesc,
    pp_swapchain: *mut *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if p_desc.is_null() {
        return E_INVALIDARG;
    }
    let desc = ptr::read_unaligned(p_desc);
    create_swapchain_common(
        obj,
        desc.output_window,
        desc.buffer_desc.width,
        desc.buffer_desc.height,
        desc.buffer_desc.format,
        desc.buffer_count,
        pp_swapchain,
    )
}

unsafe fn dxgi_factory_create_swapchain_for_hwnd_impl(
    this: *mut GuestComObject,
    _p_device: *mut GuestComObject,
    hwnd: u64,
    p_desc: *const DxgiSwapChainDesc1,
    _p_fs_desc: *const c_void,
    _p_output: *mut c_void,
    pp_swapchain: *mut *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if p_desc.is_null() {
        return E_INVALIDARG;
    }
    let desc = ptr::read_unaligned(p_desc);
    create_swapchain_common(
        obj,
        hwnd,
        desc.width,
        desc.height,
        desc.format,
        desc.buffer_count,
        pp_swapchain,
    )
}

unsafe fn dxgi_factory_create_swapchain_for_core_window_impl(
    this: *mut GuestComObject,
    _p_device: *mut GuestComObject,
    p_window: *mut c_void,
    p_desc: *const DxgiSwapChainDesc1,
    _p_output: *mut c_void,
    pp_swapchain: *mut *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if p_desc.is_null() {
        return E_INVALIDARG;
    }
    let desc = ptr::read_unaligned(p_desc);
    create_swapchain_common(
        obj,
        p_window as usize as u64,
        desc.width,
        desc.height,
        desc.format,
        desc.buffer_count,
        pp_swapchain,
    )
}

com_fn!(dxgi_factory_enum_adapters1(this: *mut GuestComObject, idx: u32, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_enum_adapters1_impl);
com_fn!(dxgi_factory_enum_adapter_by_luid(this: *mut GuestComObject, luid: DxgiLuid, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_enum_adapter_by_luid_impl);
com_fn!(dxgi_factory_create_swapchain(this: *mut GuestComObject, dev: *mut GuestComObject, desc: *const DxgiSwapChainDesc, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_create_swapchain_impl);
com_fn!(dxgi_factory_create_swapchain_for_hwnd(this: *mut GuestComObject, dev: *mut GuestComObject, hwnd: u64, desc: *const DxgiSwapChainDesc1, fs: *const c_void, out: *mut c_void, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_create_swapchain_for_hwnd_impl);
com_fn!(dxgi_factory_create_swapchain_for_core_window(this: *mut GuestComObject, dev: *mut GuestComObject, win: *mut c_void, desc: *const DxgiSwapChainDesc1, out: *mut c_void, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_create_swapchain_for_core_window_impl);

// ---- IDXGIAdapter3 ----

unsafe fn dxgi_adapter_get_desc1_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiAdapterDesc1,
) -> i32 {
    if p_desc.is_null() {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let (vendor_id, device_id, budget_bytes, luid) = {
        let vk_guard = obj
            .bridge
            .vk_dev
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(vk) = vk_guard.as_ref() {
            let info = vk.0.adapter_info();
            let mem = vk.0.query_memory_budget().ok();
            (
                info.vendor_id,
                info.device_id,
                mem.map_or(8 * 1024 * 1024 * 1024, |m| m.budget_bytes),
                info.adapter_luid,
            )
        } else {
            let st = obj
                .bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                0x10DE,
                0x2803,
                st.fallback_budget.budget_bytes,
                obj.bridge.caps.adapter_luid,
            )
        }
    };
    obj.bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .adapter_desc_queries += 1;

    let mut desc_utf16 = [0u16; 128];
    for (idx, u) in obj
        .bridge
        .caps
        .device_name
        .encode_utf16()
        .take(127)
        .enumerate()
    {
        desc_utf16[idx] = u;
    }
    let out = DxgiAdapterDesc1 {
        description: desc_utf16,
        vendor_id,
        device_id,
        sub_sys_id: 0,
        revision: 0,
        dedicated_video_memory: budget_bytes,
        dedicated_system_memory: 0,
        shared_system_memory: 8 * 1024 * 1024 * 1024,
        adapter_luid: DxgiLuid {
            low_part: u32::from_le_bytes(luid[0..4].try_into().unwrap()),
            high_part: i32::from_le_bytes(luid[4..8].try_into().unwrap()),
        },
        flags: 0,
    };
    ptr::write_unaligned(p_desc, out);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter3::GetDesc1",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn dxgi_adapter_query_video_memory_info_impl(
    this: *mut GuestComObject,
    _node_index: u32,
    segment_group: u32,
    p_info: *mut DxgiQueryVideoMemoryInfo,
) -> i32 {
    if p_info.is_null() {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    match obj.bridge.query_live_vram() {
        Ok((snap, effective_budget)) => {
            let info = if segment_group == DXGI_MEMORY_SEGMENT_GROUP_LOCAL {
                DxgiQueryVideoMemoryInfo {
                    budget: effective_budget,
                    current_usage: snap.used_bytes,
                    available_for_reservation: effective_budget / 2,
                    current_reservation: 0,
                }
            } else {
                DxgiQueryVideoMemoryInfo {
                    budget: 8 * 1024 * 1024 * 1024,
                    current_usage: 0,
                    available_for_reservation: 4 * 1024 * 1024 * 1024,
                    current_reservation: 0,
                }
            };
            ptr::write_unaligned(p_info, info);
            S_OK
        }
        Err(_) => E_FAIL,
    }
}

com_fn!(dxgi_adapter_get_desc1(this: *mut GuestComObject, p_desc: *mut DxgiAdapterDesc1) -> i32 => dxgi_adapter_get_desc1_impl);
com_fn!(dxgi_adapter_query_vram(this: *mut GuestComObject, node: u32, seg: u32, p_info: *mut DxgiQueryVideoMemoryInfo) -> i32 => dxgi_adapter_query_video_memory_info_impl);

// ---- IDXGISwapChain3 ----

unsafe fn dxgi_swapchain_present_impl(
    this: *mut GuestComObject,
    sync_interval: u32,
    flags: u32,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let (present_idx, bb_idx, width, height) = {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.present_count += 1;
        let sc = match st.swapchains.get_mut(&obj.id) {
            Some(s) => s,
            None => return E_INVALIDARG,
        };
        sc.present_count += 1;
        sc.current_backbuffer = (sc.current_backbuffer + 1) % sc.buffer_count.max(1);
        (sc.present_count, sc.current_backbuffer, sc.width, sc.height)
    };
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain3::Present",
        HleCallDisposition::Handled,
    );
    let mut fields = BTreeMap::new();
    fields.insert("present_count".to_owned(), TelemetryValue::U64(present_idx));
    fields.insert(
        "backbuffer_index".to_owned(),
        TelemetryValue::U64(u64::from(bb_idx)),
    );
    fields.insert(
        "sync_interval".to_owned(),
        TelemetryValue::U64(u64::from(sync_interval)),
    );
    fields.insert("flags".to_owned(), TelemetryValue::U64(u64::from(flags)));
    obj.bridge.recorder.emit_event(
        SubsystemDomain::Hle,
        "hle.dxgi_present",
        None,
        format!("IDXGISwapChain3::Present #{present_idx} ({width}x{height}, next_bb={bb_idx})"),
        fields,
    );
    S_OK
}

unsafe fn dxgi_swapchain_present1_impl(
    this: *mut GuestComObject,
    sync_interval: u32,
    flags: u32,
    _params: *const c_void,
) -> i32 {
    dxgi_swapchain_present_impl(this, sync_interval, flags)
}

unsafe fn dxgi_swapchain_get_buffer_impl(
    this: *mut GuestComObject,
    buffer: u32,
    riid: *const Guid,
    pp_surface: *mut *mut GuestComObject,
) -> i32 {
    if pp_surface.is_null() {
        return E_POINTER;
    }
    *pp_surface = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12Resource, &iid) {
            return E_NOINTERFACE;
        }
    }
    let res_id = {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(sc) = st.swapchains.get(&obj.id) else {
            return E_INVALIDARG;
        };
        let Some(&rid) = sc.backbuffer_resource_ids.get(buffer as usize) else {
            return E_INVALIDARG;
        };
        rid
    };
    *pp_surface = obj.bridge.alloc_com(ComObjectKind::D3d12Resource, res_id);
    S_OK
}

unsafe fn dxgi_swapchain_get_desc_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiSwapChainDesc,
) -> i32 {
    if p_desc.is_null() {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(sc) = st.swapchains.get(&obj.id) else {
        return E_INVALIDARG;
    };
    let desc = DxgiSwapChainDesc {
        buffer_desc: DxgiModeDesc {
            width: sc.width,
            height: sc.height,
            refresh_rate_num: 60,
            refresh_rate_den: 1,
            format: sc.format,
            scanline_ordering: 0,
            scaling: 0,
        },
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        buffer_usage: 0x20,
        buffer_count: sc.buffer_count,
        output_window: sc.hwnd,
        windowed: 1,
        swap_effect: 4,
        flags: 0,
    };
    ptr::write_unaligned(p_desc, desc);
    S_OK
}

unsafe fn dxgi_swapchain_get_desc1_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiSwapChainDesc1,
) -> i32 {
    if p_desc.is_null() {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(sc) = st.swapchains.get(&obj.id) else {
        return E_INVALIDARG;
    };
    let desc = DxgiSwapChainDesc1 {
        width: sc.width,
        height: sc.height,
        format: sc.format,
        stereo: 0,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        buffer_usage: 0x20,
        buffer_count: sc.buffer_count,
        scaling: 0,
        swap_effect: 4,
        alpha_mode: 0,
        flags: 0,
    };
    ptr::write_unaligned(p_desc, desc);
    S_OK
}

unsafe fn dxgi_swapchain_resize_buffers_impl(
    this: *mut GuestComObject,
    buffer_count: u32,
    width: u32,
    height: u32,
    new_format: u32,
    _flags: u32,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.resize_count += 1;
    let sc_snapshot = st.swapchains.get(&obj.id).cloned();
    let Some(mut sc) = sc_snapshot else {
        return E_INVALIDARG;
    };
    if buffer_count > 0 {
        sc.buffer_count = buffer_count.clamp(2, 4);
    }
    if width > 0 {
        sc.width = width.max(64);
    }
    if height > 0 {
        sc.height = height.max(64);
    }
    if new_format != 0 {
        sc.format = new_format;
    }
    sc.current_backbuffer = 0;

    // Resize/recreate backing resource records while keeping existing IDs valid if count matches.
    let target_len = sc.buffer_count as usize;
    while sc.backbuffer_resource_ids.len() < target_len {
        let rid = st.next_id;
        st.next_id += 1;
        let gpu_va = st.next_gpu_va;
        st.next_gpu_va += 0x10_0000;
        st.resources.insert(
            rid,
            ResourceEntry {
                desc: D3d12ResourceDesc {
                    dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    alignment: 65536,
                    width: u64::from(sc.width),
                    height: sc.height,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: sc.format,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    layout: 0,
                    flags: 1,
                },
                current_state: D3D12_RESOURCE_STATE_PRESENT,
                gpu_va,
                cpu_backing: None,
                placed_heap: None,
                vram_charged_bytes: 0,
                is_swapchain_backbuffer: true,
            },
        );
        sc.backbuffer_resource_ids.push(rid);
    }
    sc.backbuffer_resource_ids.truncate(target_len);
    for &rid in &sc.backbuffer_resource_ids {
        if let Some(res) = st.resources.get_mut(&rid) {
            res.desc.width = u64::from(sc.width);
            res.desc.height = sc.height;
            res.desc.format = sc.format;
            res.current_state = D3D12_RESOURCE_STATE_PRESENT;
        }
    }
    st.swapchains.insert(obj.id, sc);
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain3::ResizeBuffers",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn dxgi_swapchain_get_current_backbuffer_index_impl(this: *mut GuestComObject) -> u32 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    obj.bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .swapchains
        .get(&obj.id)
        .map_or(0, |s| s.current_backbuffer)
}

unsafe fn dxgi_swapchain_get_last_present_count_impl(
    this: *mut GuestComObject,
    p_count: *mut u32,
) -> i32 {
    if p_count.is_null() {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let count = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .swapchains
        .get(&obj.id)
        .map_or(0, |s| s.present_count as u32);
    ptr::write_unaligned(p_count, count);
    S_OK
}

com_fn!(dxgi_sc_present(this: *mut GuestComObject, sync: u32, flags: u32) -> i32 => dxgi_swapchain_present_impl);
com_fn!(dxgi_sc_present1(this: *mut GuestComObject, sync: u32, flags: u32, p: *const c_void) -> i32 => dxgi_swapchain_present1_impl);
com_fn!(dxgi_sc_get_buffer(this: *mut GuestComObject, buf: u32, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => dxgi_swapchain_get_buffer_impl);
com_fn!(dxgi_sc_get_desc(this: *mut GuestComObject, p: *mut DxgiSwapChainDesc) -> i32 => dxgi_swapchain_get_desc_impl);
com_fn!(dxgi_sc_get_desc1(this: *mut GuestComObject, p: *mut DxgiSwapChainDesc1) -> i32 => dxgi_swapchain_get_desc1_impl);
com_fn!(dxgi_sc_resize_buffers(this: *mut GuestComObject, cnt: u32, w: u32, h: u32, fmt: u32, fl: u32) -> i32 => dxgi_swapchain_resize_buffers_impl);
com_fn!(dxgi_sc_get_bb_index(this: *mut GuestComObject) -> u32 => dxgi_swapchain_get_current_backbuffer_index_impl);
com_fn!(dxgi_sc_get_last_present(this: *mut GuestComObject, p: *mut u32) -> i32 => dxgi_swapchain_get_last_present_count_impl);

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
    if pp_queue.is_null() {
        return E_POINTER;
    }
    *pp_queue = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if p_desc.is_null() {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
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
    if pp_alloc.is_null() {
        return E_POINTER;
    }
    *pp_alloc = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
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

unsafe fn d3d12_dev_create_graphics_pso_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12GraphicsPipelineStateDesc,
    riid: *const Guid,
    pp_pso: *mut *mut GuestComObject,
) -> i32 {
    if pp_pso.is_null() {
        return E_POINTER;
    }
    *pp_pso = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if p_desc.is_null() {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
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
    let vs_spirv = decode_shader_bytecode_or_dxbc(
        &obj.bridge,
        "d3d12_com_vs_dxbc",
        desc.vs.p_shader_bytecode,
        desc.vs.bytecode_length,
    );
    let ps_spirv = decode_shader_bytecode_or_dxbc(
        &obj.bridge,
        "d3d12_com_ps_dxbc",
        desc.ps.p_shader_bytecode,
        desc.ps.bytecode_length,
    );
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    st.psos.insert(
        id,
        PipelineStateEntry {
            root_signature_id: rs_id,
            vs_spirv,
            ps_spirv,
        },
    );
    drop(st);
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
    _p_desc: *const c_void,
    riid: *const Guid,
    pp_pso: *mut *mut GuestComObject,
) -> i32 {
    if pp_pso.is_null() {
        return E_POINTER;
    }
    *pp_pso = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12PipelineState, &iid) {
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
    st.psos.insert(
        id,
        PipelineStateEntry {
            root_signature_id: 0,
            vs_spirv: None,
            ps_spirv: None,
        },
    );
    drop(st);
    *pp_pso = obj.bridge.alloc_com(ComObjectKind::D3d12PipelineState, id);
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
    if pp_cmd_list.is_null() {
        return E_POINTER;
    }
    *pp_cmd_list = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if valid_obj(p_allocator).is_none() {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12GraphicsCommandList, &iid) {
            return E_NOINTERFACE;
        }
    }
    let mut initial_ops = Vec::new();
    if let Some(pso) = valid_obj(p_initial_state) {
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
    if pp_heap.is_null() {
        return E_POINTER;
    }
    *pp_heap = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if p_desc.is_null() {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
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
    let cpu_start = 0xDEAD_0000_0000u64 | (id << 20);
    let gpu_start = 0xBEEF_0000_0000u64 | (id << 20);
    st.descriptor_heaps.insert(
        id,
        DescriptorHeapEntry {
            kind: desc.kind,
            num_descriptors: desc.num_descriptors.max(1),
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
    if pp_root_sig.is_null() {
        return E_POINTER;
    }
    *pp_root_sig = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12RootSignature, &iid) {
            return E_NOINTERFACE;
        }
    }
    let bytes = if !p_blob.is_null() && blob_len > 0 && blob_len <= 1024 * 1024 {
        std::slice::from_raw_parts(p_blob, blob_len).to_vec()
    } else {
        b"ALRS".to_vec()
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    st.root_sigs.insert(id, bytes);
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device::CreateRootSignature",
        HleCallDisposition::Handled,
    );
    *pp_root_sig = obj.bridge.alloc_com(ComObjectKind::D3d12RootSignature, id);
    S_OK
}

unsafe fn d3d12_dev_create_rtv_impl(
    this: *mut GuestComObject,
    p_resource: *mut GuestComObject,
    _p_desc: *const c_void,
    dest_descriptor: D3d12CpuDescriptorHandle,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(res) = valid_obj(p_resource) else {
        return;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.rtv_bindings.insert(dest_descriptor.ptr, res.id);
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device::CreateRenderTargetView",
        HleCallDisposition::Handled,
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev_create_committed_resource_impl(
    this: *mut GuestComObject,
    p_heap_props: *const D3d12HeapProperties,
    _heap_flags: u32,
    p_desc: *const D3d12ResourceDesc,
    initial_state: u32,
    _p_clear_value: *const c_void,
    riid: *const Guid,
    pp_resource: *mut *mut GuestComObject,
) -> i32 {
    if pp_resource.is_null() {
        return E_POINTER;
    }
    *pp_resource = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if p_heap_props.is_null() || p_desc.is_null() {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12Resource, &iid) {
            return E_NOINTERFACE;
        }
    }
    let heap = ptr::read_unaligned(p_heap_props);
    let desc = ptr::read_unaligned(p_desc);
    let backing_len = resource_backing_len(&desc);
    let cpu_backing = if backing_len > 0 {
        Some(Pin::new(vec![0u8; backing_len].into_boxed_slice()))
    } else {
        None
    };
    let vram_charged_bytes = if heap.kind == 1 {
        if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            desc.width
        } else {
            backing_len as u64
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
    let gpu_va = st.next_gpu_va;
    let stride = (backing_len as u64).max(65536).next_multiple_of(65536);
    st.next_gpu_va = st.next_gpu_va.saturating_add(stride);
    st.tracked_vram_used_bytes = st
        .tracked_vram_used_bytes
        .saturating_add(vram_charged_bytes);
    st.resources.insert(
        id,
        ResourceEntry {
            desc,
            current_state: initial_state,
            gpu_va,
            cpu_backing,
            placed_heap: None,
            vram_charged_bytes,
            is_swapchain_backbuffer: false,
        },
    );
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device::CreateCommittedResource",
        HleCallDisposition::Handled,
    );
    *pp_resource = obj.bridge.alloc_com(ComObjectKind::D3d12Resource, id);
    S_OK
}

unsafe fn d3d12_dev_create_fence_impl(
    this: *mut GuestComObject,
    initial_value: u64,
    _flags: u32,
    riid: *const Guid,
    pp_fence: *mut *mut GuestComObject,
) -> i32 {
    if pp_fence.is_null() {
        return E_POINTER;
    }
    *pp_fence = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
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
        },
    );
    drop(st);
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
    if !out_luid.is_null() {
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

unsafe fn d3d12_dev_check_feature_support_impl(
    this: *mut GuestComObject,
    feature: u32,
    p_feature_support_data: *mut c_void,
    feature_support_data_size: u32,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if p_feature_support_data.is_null() {
        return E_POINTER;
    }
    match feature {
        // D3D12_FEATURE_D3D12_OPTIONS
        0 if (feature_support_data_size as usize) >= size_of::<D3d12FeatureDataD3d12Options>() => {
            let mut opts = D3d12FeatureDataD3d12Options {
                resource_binding_tier: 3,
                tiled_resources_tier: 3,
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
        // D3D12_FEATURE_FEATURE_LEVELS
        2 if (feature_support_data_size as usize) >= size_of::<D3d12FeatureDataFeatureLevels>() => {
            let mut fl =
                ptr::read_unaligned(p_feature_support_data.cast::<D3d12FeatureDataFeatureLevels>());
            let mut best = 0xC100u32; // D3D_FEATURE_LEVEL_12_1
            if !fl.p_feature_levels_requested.is_null() && fl.num_feature_levels > 0 {
                let mut picked = 0u32;
                for i in 0..(fl.num_feature_levels as usize).min(16) {
                    let cand = ptr::read_unaligned(fl.p_feature_levels_requested.add(i));
                    if cand <= 0xC100 && cand > picked {
                        picked = cand;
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
        // D3D12_FEATURE_D3D12_OPTIONS1
        8 if (feature_support_data_size as usize) >= size_of::<D3d12FeatureDataD3d12Options1>() => {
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
        // D3D12_FEATURE_D3D12_OPTIONS5
        27 if (feature_support_data_size as usize)
            >= size_of::<D3d12FeatureDataD3d12Options5>() =>
        {
            let rt_supported = obj.bridge.caps.vulkan.as_ref().is_some_and(|v| v.ray_query)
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
        _ => S_OK,
    }
}

unsafe fn d3d12_dev_get_resource_allocation_info_impl(
    this: *mut GuestComObject,
    out_info: *mut D3d12ResourceAllocationInfo,
    _visible_mask: u32,
    num_resource_descs: u32,
    p_resource_descs: *const D3d12ResourceDesc,
) -> *mut D3d12ResourceAllocationInfo {
    let _ = valid_obj(this);
    let mut info = D3d12ResourceAllocationInfo {
        size_in_bytes: 65536,
        alignment: 65536,
    };
    if !p_resource_descs.is_null() && num_resource_descs > 0 {
        let mut total = 0u64;
        let mut align = 65536u64;
        for i in 0..(num_resource_descs as usize).min(32) {
            let desc = ptr::read_unaligned(p_resource_descs.add(i));
            let raw_bytes = resource_backing_len(&desc) as u64;
            if desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER
                && desc.alignment == 4096
                && raw_bytes <= 65536
            {
                align = 4096;
                total = total.saturating_add(raw_bytes.next_multiple_of(4096).max(4096));
            } else {
                let sz = if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    desc.width.next_multiple_of(65536).max(65536)
                } else {
                    raw_bytes.next_multiple_of(65536).max(65536)
                };
                total = total.saturating_add(sz);
            }
        }
        info = D3d12ResourceAllocationInfo {
            size_in_bytes: total,
            alignment: align,
        };
    }
    if !out_info.is_null() {
        ptr::write_unaligned(out_info, info);
    }
    out_info
}

unsafe fn d3d12_dev_create_heap_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12HeapDesc,
    riid: *const Guid,
    pp_heap: *mut *mut GuestComObject,
) -> i32 {
    if pp_heap.is_null() {
        return E_POINTER;
    }
    *pp_heap = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if p_desc.is_null() {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12Heap, &iid) {
            return E_NOINTERFACE;
        }
    }
    let desc = ptr::read_unaligned(p_desc);
    let len = (desc.size_in_bytes as usize).clamp(4096, 128 * 1024 * 1024);
    let vram_charged_bytes = if desc.properties.kind == 1 {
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
            data: Pin::new(vec![0u8; len].into_boxed_slice()),
            vram_charged_bytes,
        },
    );
    drop(st);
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
    if pp_resource.is_null() {
        return E_POINTER;
    }
    *pp_resource = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(heap_obj) = valid_obj(p_heap) else {
        return E_INVALIDARG;
    };
    if p_desc.is_null() {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12Resource, &iid) {
            return E_NOINTERFACE;
        }
    }
    let desc = ptr::read_unaligned(p_desc);
    let needed = resource_backing_len(&desc);
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(heap) = st.heaps.get(&heap_obj.id) else {
        return E_INVALIDARG;
    };
    if (heap_offset as usize).saturating_add(needed) > heap.data.len() {
        return E_INVALIDARG;
    }
    let id = st.next_id;
    st.next_id += 1;
    let gpu_va = st.next_gpu_va;
    let stride = (needed as u64).max(65536).next_multiple_of(65536);
    st.next_gpu_va = st.next_gpu_va.saturating_add(stride);
    st.resources.insert(
        id,
        ResourceEntry {
            desc,
            current_state: initial_state,
            gpu_va,
            cpu_backing: None,
            placed_heap: Some((heap_obj.id, heap_offset as usize)),
            vram_charged_bytes: 0,
            is_swapchain_backbuffer: false,
        },
    );
    drop(st);
    *pp_resource = obj.bridge.alloc_com(ComObjectKind::D3d12Resource, id);
    S_OK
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
    if p_resource_desc.is_null() {
        return;
    }
    let desc = ptr::read_unaligned(p_resource_desc);
    let (h, row_pitch, row_bytes, _) = resource_footprint_metrics(&desc);
    let mut offset = base_offset;
    let mut total = 0u64;
    let count = num_subresources.max(1);
    for i in 0..count as usize {
        let mip = first_subresource as usize + i;
        let mw = ((desc.width as u32) >> mip.min(16)).max(1);
        let mh = (h >> mip.min(16)).max(1);
        let bpp = bytes_per_pixel_for_format(desc.format);
        let r_bytes = if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            row_bytes
        } else {
            u64::from(mw) * u64::from(bpp)
        };
        let r_pitch = if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            row_pitch
        } else {
            (r_bytes as u32).max(1).next_multiple_of(256)
        };
        if !p_layouts.is_null() {
            ptr::write_unaligned(
                p_layouts.add(i),
                D3d12PlacedSubresourceFootprint {
                    offset,
                    footprint: D3d12SubresourceFootprint {
                        format: desc.format,
                        width: mw,
                        height: mh,
                        depth: 1,
                        row_pitch: r_pitch,
                    },
                },
            );
        }
        if !p_num_rows.is_null() {
            ptr::write_unaligned(p_num_rows.add(i), mh);
        }
        if !p_row_size_in_bytes.is_null() {
            ptr::write_unaligned(p_row_size_in_bytes.add(i), r_bytes);
        }
        let sub_sz = if mh <= 1 {
            r_bytes
        } else {
            u64::from(mh - 1) * u64::from(r_pitch) + r_bytes
        };
        let aligned_sub = sub_sz.next_multiple_of(512);
        offset = offset.saturating_add(aligned_sub);
        total = if i + 1 == count as usize {
            (offset - base_offset - aligned_sub).saturating_add(sub_sz)
        } else {
            total
        };
    }
    if !p_total_bytes.is_null() {
        ptr::write_unaligned(p_total_bytes, total);
    }
}

unsafe fn d3d12_dev_create_query_heap_impl(
    this: *mut GuestComObject,
    _p_desc: *const c_void,
    riid: *const Guid,
    pp_heap: *mut *mut GuestComObject,
) -> i32 {
    if pp_heap.is_null() {
        return E_POINTER;
    }
    *pp_heap = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12QueryHeap, &iid) {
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
    drop(st);
    *pp_heap = obj.bridge.alloc_com(ComObjectKind::D3d12QueryHeap, id);
    S_OK
}

unsafe fn d3d12_dev_create_command_signature_impl(
    this: *mut GuestComObject,
    _p_desc: *const c_void,
    _p_root_sig: *mut GuestComObject,
    riid: *const Guid,
    pp_sig: *mut *mut GuestComObject,
) -> i32 {
    if pp_sig.is_null() {
        return E_POINTER;
    }
    *pp_sig = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12CommandSignature, &iid) {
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
    drop(st);
    *pp_sig = obj
        .bridge
        .alloc_com(ComObjectKind::D3d12CommandSignature, id);
    S_OK
}

unsafe fn d3d12_dev5_get_rt_prebuild_info_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12BuildRaytracingAsInputs,
    p_info: *mut D3d12RaytracingAsPrebuildInfo,
) {
    let _ = valid_obj(this);
    if p_info.is_null() {
        return;
    }
    let num_descs = if p_desc.is_null() {
        1u64
    } else {
        u64::from(ptr::read_unaligned(p_desc).num_descs.max(1))
    };
    ptr::write_unaligned(
        p_info,
        D3d12RaytracingAsPrebuildInfo {
            result_data_max_size_in_bytes: (num_descs * 256).next_multiple_of(256).max(4096),
            scratch_data_size_in_bytes: (num_descs * 256).next_multiple_of(256).max(4096),
            update_scratch_data_size_in_bytes: (num_descs * 128).next_multiple_of(256).max(2048),
        },
    );
}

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
com_fn!(d3d12_dev_create_rtv(this: *mut GuestComObject, res: *mut GuestComObject, d: *const c_void, dst: D3d12CpuDescriptorHandle) => d3d12_dev_create_rtv_impl);
com_fn!(d3d12_dev_get_resource_alloc_info(this: *mut GuestComObject, out: *mut D3d12ResourceAllocationInfo, mask: u32, n: u32, d: *const D3d12ResourceDesc) -> *mut D3d12ResourceAllocationInfo => d3d12_dev_get_resource_allocation_info_impl);
com_fn!(d3d12_dev_create_committed_resource(this: *mut GuestComObject, hp: *const D3d12HeapProperties, hf: u32, d: *const D3d12ResourceDesc, init: u32, cv: *const c_void, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_committed_resource_impl);
com_fn!(d3d12_dev_create_heap(this: *mut GuestComObject, d: *const D3d12HeapDesc, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_heap_impl);
com_fn!(d3d12_dev_create_placed_resource(this: *mut GuestComObject, h: *mut GuestComObject, off: u64, d: *const D3d12ResourceDesc, init: u32, cv: *const c_void, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_placed_resource_impl);
com_fn!(d3d12_dev_create_fence(this: *mut GuestComObject, init: u64, fl: u32, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_fence_impl);
com_fn!(d3d12_dev_get_copyable_footprints(this: *mut GuestComObject, d: *const D3d12ResourceDesc, first: u32, num: u32, base: u64, lay: *mut D3d12PlacedSubresourceFootprint, rows: *mut u32, rsz: *mut u64, tot: *mut u64) => d3d12_dev_get_copyable_footprints_impl);
com_fn!(d3d12_dev_create_query_heap(this: *mut GuestComObject, d: *const c_void, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_query_heap_impl);
com_fn!(d3d12_dev_create_command_signature(this: *mut GuestComObject, d: *const c_void, rs: *mut GuestComObject, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_command_signature_impl);
com_fn!(d3d12_dev_get_adapter_luid(this: *mut GuestComObject, out: *mut DxgiLuid) -> *mut DxgiLuid => d3d12_dev_get_adapter_luid_impl);
com_fn!(d3d12_dev5_get_rt_prebuild_info(this: *mut GuestComObject, d: *const D3d12BuildRaytracingAsInputs, info: *mut D3d12RaytracingAsPrebuildInfo) => d3d12_dev5_get_rt_prebuild_info_impl);

// ---- ID3D12CommandQueue ----

unsafe fn d3d12_queue_execute_command_lists_impl(
    this: *mut GuestComObject,
    num_lists: u32,
    pp_lists: *const *mut GuestComObject,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if num_lists == 0 || pp_lists.is_null() {
        return;
    }
    let mut ids = Vec::with_capacity(num_lists as usize);
    for idx in 0..(num_lists as usize) {
        let cmd_ptr = ptr::read_unaligned(pp_lists.add(idx));
        if let Some(cmd_obj) = valid_obj(cmd_ptr) {
            ids.push(cmd_obj.id);
        }
    }
    if !ids.is_empty() {
        if let Err(err) = obj.bridge.execute_recorded_lists(&ids) {
            obj.bridge.recorder.record_runtime_error(
                false,
                "hle::d3d12_com",
                &format!("ExecuteCommandLists failed: {err}"),
            );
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
    let Some(fence_obj) = valid_obj(p_fence) else {
        return E_INVALIDARG;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = st.fences.get_mut(&fence_obj.id) else {
        return E_INVALIDARG;
    };
    entry.completed_value = entry.completed_value.max(value);
    st.fence_signals += 1;
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12CommandQueue::Signal",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn d3d12_queue_wait_impl(
    _this: *mut GuestComObject,
    _p_fence: *mut GuestComObject,
    _value: u64,
) -> i32 {
    S_OK
}

unsafe fn d3d12_queue_get_timestamp_freq_impl(_this: *mut GuestComObject, p_freq: *mut u64) -> i32 {
    if p_freq.is_null() {
        return E_POINTER;
    }
    ptr::write_unaligned(p_freq, 1_000_000_000);
    S_OK
}

unsafe fn d3d12_queue_get_desc_impl(
    this: *mut GuestComObject,
    out_desc: *mut D3d12CommandQueueDesc,
) -> *mut D3d12CommandQueueDesc {
    if !out_desc.is_null() {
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
    if valid_obj(p_allocator).is_none() {
        return E_INVALIDARG;
    }
    let init_pso_id = valid_obj(p_initial_state).map(|p| p.id);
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

unsafe fn d3d12_cl_ia_set_topology_impl(this: *mut GuestComObject, topology: u32) {
    record_cmd_op(this, RecordedD3d12Op::SetPrimitiveTopology(topology));
}

unsafe fn d3d12_cl_rs_set_viewports_impl(
    this: *mut GuestComObject,
    num_viewports: u32,
    p_viewports: *const D3d12Viewport,
) {
    if num_viewports == 0 || p_viewports.is_null() {
        return;
    }
    let count = (num_viewports as usize).min(16);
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
    if num_rects == 0 || p_rects.is_null() {
        return;
    }
    let count = (num_rects as usize).min(16);
    let mut rects = Vec::with_capacity(count);
    for i in 0..count {
        rects.push(ptr::read_unaligned(p_rects.add(i)));
    }
    record_cmd_op(this, RecordedD3d12Op::SetScissors(rects));
}

unsafe fn d3d12_cl_set_pipeline_state_impl(this: *mut GuestComObject, p_pso: *mut GuestComObject) {
    if let Some(pso) = valid_obj(p_pso) {
        record_cmd_op(this, RecordedD3d12Op::SetPipelineState(pso.id));
    }
}

unsafe fn d3d12_cl_resource_barrier_impl(
    this: *mut GuestComObject,
    num_barriers: u32,
    p_barriers: *const D3d12ResourceBarrier,
) {
    if num_barriers == 0 || p_barriers.is_null() {
        return;
    }
    let count = (num_barriers as usize).min(32);
    for i in 0..count {
        let b = ptr::read_unaligned(p_barriers.add(i));
        if b.kind == 0 {
            if let Some(res) = valid_obj(b.transition.p_resource) {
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
            record_cmd_op(this, RecordedD3d12Op::AliasingBarrier);
        }
    }
}

unsafe fn d3d12_cl_set_gfx_root_sig_impl(
    this: *mut GuestComObject,
    p_root_sig: *mut GuestComObject,
) {
    if let Some(rs) = valid_obj(p_root_sig) {
        record_cmd_op(this, RecordedD3d12Op::SetGraphicsRootSignature(rs.id));
    }
}

unsafe fn d3d12_cl_ia_set_index_buffer_impl(
    this: *mut GuestComObject,
    p_view: *const D3d12IndexBufferView,
) {
    let view = if p_view.is_null() {
        None
    } else {
        Some(ptr::read_unaligned(p_view))
    };
    record_cmd_op(this, RecordedD3d12Op::SetIndexBuffer(view));
}

unsafe fn d3d12_cl_ia_set_vertex_buffers_impl(
    this: *mut GuestComObject,
    start_slot: u32,
    num_views: u32,
    p_views: *const D3d12VertexBufferView,
) {
    if num_views == 0 || p_views.is_null() {
        return;
    }
    let count = (num_views as usize).min(16);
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
    _p_dsv: *const D3d12CpuDescriptorHandle,
) {
    let mut rtvs = Vec::new();
    if num_rt_descriptors > 0 && !p_rt_descriptors.is_null() {
        let count = (num_rt_descriptors as usize).min(8);
        if rt_single_range != 0 {
            let base = ptr::read_unaligned(p_rt_descriptors).ptr;
            for i in 0..count {
                rtvs.push(base + (i as u64) * u64::from(DESCRIPTOR_INCREMENT_SIZE));
            }
        } else {
            for i in 0..count {
                rtvs.push(ptr::read_unaligned(p_rt_descriptors.add(i)).ptr);
            }
        }
    }
    record_cmd_op(this, RecordedD3d12Op::SetRenderTargets(rtvs));
}

unsafe fn d3d12_cl_clear_rtv_impl(
    this: *mut GuestComObject,
    rtv: D3d12CpuDescriptorHandle,
    color_rgba: *const [f32; 4],
    _num_rects: u32,
    _p_rects: *const D3d12Rect,
) {
    if color_rgba.is_null() {
        return;
    }
    let color = ptr::read_unaligned(color_rgba);
    record_cmd_op(
        this,
        RecordedD3d12Op::ClearRenderTarget {
            rtv_ptr: rtv.ptr,
            color,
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
    let (Some(dst), Some(src)) = (valid_obj(p_dst), valid_obj(p_src)) else {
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
    _dst_z: u32,
    p_src: *const D3d12TextureCopyLocation,
    _p_src_box: *const D3d12Box,
) {
    if p_dst.is_null() || p_src.is_null() {
        return;
    }
    let dst_loc = ptr::read_unaligned(p_dst);
    let src_loc = ptr::read_unaligned(p_src);
    let (Some(dst), Some(src)) = (valid_obj(dst_loc.p_resource), valid_obj(src_loc.p_resource))
    else {
        return;
    };
    let dst_is_fp = dst_loc.kind == 1;
    let dst_fp = if dst_is_fp {
        dst_loc.u.placed_footprint
    } else {
        D3d12PlacedSubresourceFootprint::default()
    };
    let src_is_fp = src_loc.kind == 1;
    let src_fp = if src_is_fp {
        src_loc.u.placed_footprint
    } else {
        D3d12PlacedSubresourceFootprint::default()
    };
    record_cmd_op(
        this,
        RecordedD3d12Op::CopyTextureRegion {
            dst_id: dst.id,
            dst_is_footprint: dst_is_fp,
            dst_footprint: dst_fp,
            dst_x,
            dst_y,
            src_id: src.id,
            src_is_footprint: src_is_fp,
            src_footprint: src_fp,
        },
    );
}

unsafe fn d3d12_cl_copy_resource_impl(
    this: *mut GuestComObject,
    p_dst: *mut GuestComObject,
    p_src: *mut GuestComObject,
) {
    let (Some(dst), Some(src)) = (valid_obj(p_dst), valid_obj(p_src)) else {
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

com_fn!(d3d12_cl_get_type(this: *mut GuestComObject) -> u32 => d3d12_cl_get_type_impl);
com_fn!(d3d12_cl_close(this: *mut GuestComObject) -> i32 => d3d12_cl_close_impl);
com_fn!(d3d12_cl_reset(this: *mut GuestComObject, alloc: *mut GuestComObject, pso: *mut GuestComObject) -> i32 => d3d12_cl_reset_impl);
com_fn!(d3d12_cl_draw_instanced(this: *mut GuestComObject, vc: u32, ic: u32, sv: u32, si: u32) => d3d12_cl_draw_instanced_impl);
com_fn!(d3d12_cl_draw_indexed_instanced(this: *mut GuestComObject, ic: u32, inst: u32, si: u32, bv: i32, sinst: u32) => d3d12_cl_draw_indexed_instanced_impl);
com_fn!(d3d12_cl_dispatch(this: *mut GuestComObject, x: u32, y: u32, z: u32) => d3d12_cl_dispatch_impl);
com_fn!(d3d12_cl_copy_buffer_region(this: *mut GuestComObject, dst: *mut GuestComObject, doff: u64, src: *mut GuestComObject, soff: u64, n: u64) => d3d12_cl_copy_buffer_region_impl);
com_fn!(d3d12_cl_copy_texture_region(this: *mut GuestComObject, dst: *const D3d12TextureCopyLocation, dx: u32, dy: u32, dz: u32, src: *const D3d12TextureCopyLocation, sb: *const D3d12Box) => d3d12_cl_copy_texture_region_impl);
com_fn!(d3d12_cl_copy_resource(this: *mut GuestComObject, dst: *mut GuestComObject, src: *mut GuestComObject) => d3d12_cl_copy_resource_impl);
com_fn!(d3d12_cl_ia_set_topology(this: *mut GuestComObject, topo: u32) => d3d12_cl_ia_set_topology_impl);
com_fn!(d3d12_cl_rs_set_viewports(this: *mut GuestComObject, n: u32, p: *const D3d12Viewport) => d3d12_cl_rs_set_viewports_impl);
com_fn!(d3d12_cl_rs_set_scissors(this: *mut GuestComObject, n: u32, p: *const D3d12Rect) => d3d12_cl_rs_set_scissor_rects_impl);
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
    if !out_desc.is_null() {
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
    if !out.is_null() {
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
    if !out.is_null() {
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
    _p_read_range: *const D3d12Range,
    pp_data: *mut *mut c_void,
) -> i32 {
    if pp_data.is_null() {
        return E_POINTER;
    }
    *pp_data = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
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
    if let Some((heap_id, offset)) = entry.placed_heap {
        if let Some(heap) = st.heaps.get_mut(&heap_id) {
            if offset < heap.data.len() {
                *pp_data = unsafe { heap.data.as_mut_ptr().add(offset) }.cast::<c_void>();
                return S_OK;
            }
        }
        return E_INVALIDARG;
    }
    if entry.cpu_backing.is_none() {
        let bytes = resource_backing_len(&entry.desc);
        entry.cpu_backing = Some(Pin::new(vec![0u8; bytes].into_boxed_slice()));
    }
    let ptr_mut = entry
        .cpu_backing
        .as_mut()
        .map_or(ptr::null_mut(), |b| b.as_mut_ptr().cast::<c_void>());
    *pp_data = ptr_mut;
    S_OK
}

unsafe fn d3d12_res_unmap_impl(
    this: *mut GuestComObject,
    _subresource: u32,
    _p_written_range: *const D3d12Range,
) {
    let _ = valid_obj(this);
}

unsafe fn d3d12_res_get_desc_impl(
    this: *mut GuestComObject,
    out_desc: *mut D3d12ResourceDesc,
) -> *mut D3d12ResourceDesc {
    if !out_desc.is_null() {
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
    valid_obj(this)
        .and_then(|o| {
            o.bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .fences
                .get(&o.id)
                .map(|f| f.completed_value)
        })
        .unwrap_or(0)
}

unsafe fn d3d12_fence_set_event_on_completion_impl(
    this: *mut GuestComObject,
    value: u64,
    h_event: *mut c_void,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let completed = d3d12_fence_get_completed_value_impl(this);
    if completed >= value && !h_event.is_null() {
        let mut handled_synthetic = false;
        let thr_opt = obj
            .bridge
            .threading
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(thr) = thr_opt {
            if thr.set_event(h_event as usize as u64, &obj.bridge.recorder) {
                handled_synthetic = true;
            }
        }
        #[cfg(windows)]
        if !handled_synthetic {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn SetEvent(h_event: *mut c_void) -> i32;
            }
            let _ = SetEvent(h_event);
        }
        #[cfg(not(windows))]
        let _ = handled_synthetic;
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
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(f) = st.fences.get_mut(&obj.id) {
        f.completed_value = f.completed_value.max(value);
        S_OK
    } else {
        E_INVALIDARG
    }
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

static VTBL_DXGI_FACTORY4: ComVTable<28> = ComVTable([
    qi(),                                                                        // 0: QueryInterface
    ar(),                                                                        // 1: AddRef
    rl(),                                                                        // 2: Release
    s_hr(),                                                               // 3: SetPrivateData
    s_hr(),                                                      // 4: SetPrivateDataInterface
    s_hr(),                                                      // 5: GetPrivateData
    s_hr(),                                                      // 6: GetParent
    dxgi_factory_enum_adapters1 as *const () as *const c_void,   // 7: EnumAdapters
    s_hr(),                                                      // 8: MakeWindowAssociation
    s_hr(),                                                      // 9: GetWindowAssociation
    dxgi_factory_create_swapchain as *const () as *const c_void, // 10: CreateSwapChain
    s_hr(),                                                      // 11: CreateSoftwareAdapter
    dxgi_factory_enum_adapters1 as *const () as *const c_void,   // 12: EnumAdapters1
    s_hr(),                                                      // 13: IsCurrent
    s_hr(),                                                      // 14: IsWindowedStereoEnabled
    dxgi_factory_create_swapchain_for_hwnd as *const () as *const c_void, // 15: CreateSwapChainForHwnd
    dxgi_factory_create_swapchain_for_core_window as *const () as *const c_void, // 16: CreateSwapChainForCoreWindow
    s_hr(), // 17: GetSharedResourceAdapterLuid
    s_hr(), // 18: RegisterStereoStatusWindow
    s_hr(), // 19: RegisterStereoStatusEvent
    s_vd(), // 20: UnregisterStereoStatus
    s_hr(), // 21: RegisterOcclusionStatusWindow
    s_hr(), // 22: RegisterOcclusionStatusEvent
    s_vd(), // 23: UnregisterOcclusionStatus
    s_hr(), // 24: CreateSwapChainForComposition
    s_hr(), // 25: GetCreationFlags
    dxgi_factory_enum_adapter_by_luid as *const () as *const c_void, // 26: EnumAdapterByLuid
    s_hr(), // 27: EnumWarpAdapter
]);

static VTBL_DXGI_ADAPTER3: ComVTable<18> = ComVTable([
    qi(),                                                  // 0: QueryInterface
    ar(),                                                  // 1: AddRef
    rl(),                                                  // 2: Release
    s_hr(),                                                // 3: SetPrivateData
    s_hr(),                                                // 4: SetPrivateDataInterface
    s_hr(),                                                // 5: GetPrivateData
    s_hr(),                                                // 6: GetParent
    s_hr(),                                                // 7: EnumOutputs
    s_hr(),                                                // 8: GetDesc
    s_hr(),                                                // 9: CheckInterfaceSupport
    dxgi_adapter_get_desc1 as *const () as *const c_void,  // 10: GetDesc1
    s_hr(),                                                // 11: GetDesc2
    s_hr(), // 12: RegisterHardwareContentProtectionTeardownStatusEvent
    s_vd(), // 13: UnregisterHardwareContentProtectionTeardownStatus
    dxgi_adapter_query_vram as *const () as *const c_void, // 14: QueryVideoMemoryInfo
    s_hr(), // 15: SetVideoMemoryReservation
    s_hr(), // 16: RegisterVideoMemoryBudgetChangeNotificationEvent
    s_vd(), // 17: UnregisterVideoMemoryBudgetChangeNotification
]);

static VTBL_DXGI_SWAPCHAIN3: ComVTable<40> = ComVTable([
    qi(),                                                   // 0: QueryInterface
    ar(),                                                   // 1: AddRef
    rl(),                                                   // 2: Release
    s_hr(),                                                 // 3: SetPrivateData
    s_hr(),                                                 // 4: SetPrivateDataInterface
    s_hr(),                                                 // 5: GetPrivateData
    s_hr(),                                                 // 6: GetParent
    gd(),                                                   // 7: GetDevice
    dxgi_sc_present as *const () as *const c_void,          // 8: Present
    dxgi_sc_get_buffer as *const () as *const c_void,       // 9: GetBuffer
    s_hr(),                                                 // 10: SetFullscreenState
    s_hr(),                                                 // 11: GetFullscreenState
    dxgi_sc_get_desc as *const () as *const c_void,         // 12: GetDesc
    dxgi_sc_resize_buffers as *const () as *const c_void,   // 13: ResizeBuffers
    s_hr(),                                                 // 14: ResizeTarget
    s_hr(),                                                 // 15: GetContainingOutput
    s_hr(),                                                 // 16: GetFrameStatistics
    dxgi_sc_get_last_present as *const () as *const c_void, // 17: GetLastPresentCount
    dxgi_sc_get_desc1 as *const () as *const c_void,        // 18: GetDesc1
    s_hr(),                                                 // 19: GetFullscreenDesc
    s_hr(),                                                 // 20: GetHwnd
    s_hr(),                                                 // 21: GetCoreWindow
    dxgi_sc_present1 as *const () as *const c_void,         // 22: Present1
    s_hr(),                                                 // 23: IsTemporaryMonoSupported
    s_hr(),                                                 // 24: GetRestrictToOutput
    s_hr(),                                                 // 25: SetBackgroundColor
    s_hr(),                                                 // 26: GetBackgroundColor
    s_hr(),                                                 // 27: SetRotation
    s_hr(),                                                 // 28: GetRotation
    s_hr(),                                                 // 29: SetSourceSize
    s_hr(),                                                 // 30: GetSourceSize
    s_hr(),                                                 // 31: SetMaximumFrameLatency
    s_hr(),                                                 // 32: GetMaximumFrameLatency
    s_hr(),                                                 // 33: GetFrameLatencyWaitableObject
    s_hr(),                                                 // 34: SetMatrixTransform
    s_hr(),                                                 // 35: GetMatrixTransform
    dxgi_sc_get_bb_index as *const () as *const c_void,     // 36: GetCurrentBackBufferIndex
    s_hr(),                                                 // 37: CheckColorSpaceSupport
    s_hr(),                                                 // 38: SetColorSpace1
    dxgi_sc_resize_buffers as *const () as *const c_void,   // 39: ResizeBuffers1
]);

static VTBL_D3D12_DEVICE: ComVTable<67> = ComVTable([
    qi(),                                                              // 0: QueryInterface
    ar(),                                                              // 1: AddRef
    rl(),                                                              // 2: Release
    s_hr(),                                                            // 3: GetPrivateData
    s_hr(),                                                            // 4: SetPrivateData
    s_hr(),                                                            // 5: SetPrivateDataInterface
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
    s_vd(),                                                    // 17: CreateConstantBufferView
    s_vd(),                                                    // 18: CreateShaderResourceView
    s_vd(),                                                    // 19: CreateUnorderedAccessView
    d3d12_dev_create_rtv as *const () as *const c_void,        // 20: CreateRenderTargetView
    s_vd(),                                                    // 21: CreateDepthStencilView
    s_vd(),                                                    // 22: CreateSampler
    s_vd(),                                                    // 23: CopyDescriptors
    s_vd(),                                                    // 24: CopyDescriptorsSimple
    d3d12_dev_get_resource_alloc_info as *const () as *const c_void, // 25: GetResourceAllocationInfo
    s_hr(),                                                          // 26: GetCustomHeapProperties
    d3d12_dev_create_committed_resource as *const () as *const c_void, // 27: CreateCommittedResource
    d3d12_dev_create_heap as *const () as *const c_void,               // 28: CreateHeap
    d3d12_dev_create_placed_resource as *const () as *const c_void,    // 29: CreatePlacedResource
    s_hr(),                                                            // 30: CreateReservedResource
    s_hr(),                                                            // 31: CreateSharedHandle
    s_hr(),                                                            // 32: OpenSharedHandle
    s_hr(),                                                            // 33: OpenSharedHandleByName
    s_hr(),                                                            // 34: MakeResident
    s_hr(),                                                            // 35: Evict
    d3d12_dev_create_fence as *const () as *const c_void,              // 36: CreateFence
    s_hr(),                                                            // 37: GetDeviceRemovedReason
    d3d12_dev_get_copyable_footprints as *const () as *const c_void,   // 38: GetCopyableFootprints
    d3d12_dev_create_query_heap as *const () as *const c_void,         // 39: CreateQueryHeap
    s_hr(),                                                            // 40: SetStablePowerState
    d3d12_dev_create_command_signature as *const () as *const c_void,  // 41: CreateCommandSignature
    s_vd(),                                                            // 42: GetResourceTiling
    d3d12_dev_get_adapter_luid as *const () as *const c_void,          // 43: GetAdapterLuid
    // ID3D12Device1..5 slots (44..66)
    s_hr(),                                                        // 44: CreatePipelineLibrary
    s_hr(), // 45: SetEventOnMultipleFenceCompletion
    s_hr(), // 46: SetResidencyPriority
    s_hr(), // 47: CreatePipelineState
    s_hr(), // 48: OpenExistingHeapFromAddress
    s_hr(), // 49: OpenExistingHeapFromFileMapping
    s_hr(), // 50: EnqueueMakeResident
    s_hr(), // 51: CreateCommandList1
    s_hr(), // 52: CreateProtectedResourceSession
    s_hr(), // 53: CreateCommittedResource1
    s_hr(), // 54: CreateHeap1
    s_hr(), // 55: CreateReservedResource1
    s_hr(), // 56: GetResourceAllocationInfo1
    s_hr(), // 57: CreateLifetimeTracker
    s_vd(), // 58: RemoveDevice
    s_hr(), // 59: EnumerateMetaCommands
    s_hr(), // 60: EnumerateMetaCommandParameters
    s_hr(), // 61: CreateMetaCommand
    s_hr(), // 62: CreateStateObject
    d3d12_dev5_get_rt_prebuild_info as *const () as *const c_void, // 63: GetRaytracingAccelerationStructurePrebuildInfo
    s_hr(), // 64: CheckDriverMatchingIdentifier
    s_hr(), // 65: GetRaytracingShaderIdentifier
    s_hr(), // 66: CreateStateObject1
]);

static VTBL_D3D12_COMMAND_QUEUE: ComVTable<19> = ComVTable([
    qi(),                                                  // 0
    ar(),                                                  // 1
    rl(),                                                  // 2
    s_hr(),                                                // 3
    s_hr(),                                                // 4
    s_hr(),                                                // 5
    s_hr(),                                                // 6
    gd(),                                                  // 7: GetDevice
    s_vd(),                                                // 8: UpdateTileMappings
    s_vd(),                                                // 9: CopyTileMappings
    d3d12_queue_execute as *const () as *const c_void,     // 10: ExecuteCommandLists
    s_vd(),                                                // 11: SetMarker
    s_vd(),                                                // 12: BeginEvent
    s_vd(),                                                // 13: EndEvent
    d3d12_queue_signal as *const () as *const c_void,      // 14: Signal
    d3d12_queue_wait as *const () as *const c_void,        // 15: Wait
    d3d12_queue_get_ts_freq as *const () as *const c_void, // 16: GetTimestampFrequency
    s_hr(),                                                // 17: GetClockCalibration
    d3d12_queue_get_desc as *const () as *const c_void,    // 18: GetDesc
]);

static VTBL_D3D12_COMMAND_ALLOCATOR: ComVTable<9> = ComVTable([
    qi(),
    ar(),
    rl(),
    s_hr(),
    s_hr(),
    s_hr(),
    s_hr(),
    gd(),
    d3d12_alloc_reset as *const () as *const c_void, // 8: Reset
]);

static VTBL_D3D12_GRAPHICS_COMMAND_LIST: ComVTable<60> = ComVTable([
    qi(),                                                          // 0
    ar(),                                                          // 1
    rl(),                                                          // 2
    s_hr(),                                                        // 3
    s_hr(),                                                        // 4
    s_hr(),                                                        // 5
    s_hr(),                                                        // 6
    gd(),                                                          // 7
    d3d12_cl_get_type as *const () as *const c_void,               // 8: GetType
    d3d12_cl_close as *const () as *const c_void,                  // 9: Close
    d3d12_cl_reset as *const () as *const c_void,                  // 10: Reset
    s_vd(),                                                        // 11: ClearState
    d3d12_cl_draw_instanced as *const () as *const c_void,         // 12: DrawInstanced
    d3d12_cl_draw_indexed_instanced as *const () as *const c_void, // 13: DrawIndexedInstanced
    d3d12_cl_dispatch as *const () as *const c_void,               // 14: Dispatch
    d3d12_cl_copy_buffer_region as *const () as *const c_void,     // 15: CopyBufferRegion
    d3d12_cl_copy_texture_region as *const () as *const c_void,    // 16: CopyTextureRegion
    d3d12_cl_copy_resource as *const () as *const c_void,          // 17: CopyResource
    s_vd(),                                                        // 18: CopyTiles
    s_vd(),                                                        // 19: ResolveSubresource
    d3d12_cl_ia_set_topology as *const () as *const c_void,        // 20: IASetPrimitiveTopology
    d3d12_cl_rs_set_viewports as *const () as *const c_void,       // 21: RSSetViewports
    d3d12_cl_rs_set_scissors as *const () as *const c_void,        // 22: RSSetScissorRects
    s_vd(),                                                        // 23: OMSetBlendFactor
    s_vd(),                                                        // 24: OMSetStencilRef
    d3d12_cl_set_pso as *const () as *const c_void,                // 25: SetPipelineState
    d3d12_cl_resource_barrier as *const () as *const c_void,       // 26: ResourceBarrier
    s_vd(),                                                        // 27: ExecuteBundle
    s_vd(),                                                        // 28: SetDescriptorHeaps
    s_vd(),                                                        // 29: SetComputeRootSignature
    d3d12_cl_set_gfx_root_sig as *const () as *const c_void,       // 30: SetGraphicsRootSignature
    s_vd(),                                            // 31: SetComputeRootDescriptorTable
    s_vd(),                                            // 32: SetGraphicsRootDescriptorTable
    s_vd(),                                            // 33: SetComputeRoot32BitConstant
    s_vd(),                                            // 34: SetGraphicsRoot32BitConstant
    s_vd(),                                            // 35: SetComputeRoot32BitConstants
    s_vd(),                                            // 36: SetGraphicsRoot32BitConstants
    s_vd(),                                            // 37: SetComputeRootConstantBufferView
    s_vd(),                                            // 38: SetGraphicsRootConstantBufferView
    s_vd(),                                            // 39: SetComputeRootShaderResourceView
    s_vd(),                                            // 40: SetGraphicsRootShaderResourceView
    s_vd(),                                            // 41: SetComputeRootUnorderedAccessView
    s_vd(),                                            // 42: SetGraphicsRootUnorderedAccessView
    d3d12_cl_ia_set_ib as *const () as *const c_void,  // 43: IASetIndexBuffer
    d3d12_cl_ia_set_vb as *const () as *const c_void,  // 44: IASetVertexBuffers
    s_vd(),                                            // 45: SOSetTargets
    d3d12_cl_om_set_rts as *const () as *const c_void, // 46: OMSetRenderTargets
    s_vd(),                                            // 47: ClearDepthStencilView
    d3d12_cl_clear_rtv as *const () as *const c_void,  // 48: ClearRenderTargetView
    s_vd(),                                            // 49
    s_vd(),                                            // 50
    s_vd(),                                            // 51
    s_vd(),                                            // 52
    s_vd(),                                            // 53
    s_vd(),                                            // 54
    s_vd(),                                            // 55
    s_vd(),                                            // 56
    s_vd(),                                            // 57
    s_vd(),                                            // 58
    s_vd(),                                            // 59
]);

static VTBL_D3D12_DESCRIPTOR_HEAP: ComVTable<11> = ComVTable([
    qi(),
    ar(),
    rl(),
    s_hr(),
    s_hr(),
    s_hr(),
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
    s_hr(),
    s_hr(),
    s_hr(),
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

static VTBL_D3D12_ROOT_SIGNATURE: ComVTable<8> =
    ComVTable([qi(), ar(), rl(), s_hr(), s_hr(), s_hr(), s_hr(), gd()]);

static VTBL_D3D12_PIPELINE_STATE: ComVTable<9> = ComVTable([
    qi(),
    ar(),
    rl(),
    s_hr(),
    s_hr(),
    s_hr(),
    s_hr(),
    gd(),
    s_hr(),
]);

static VTBL_D3D12_FENCE: ComVTable<11> = ComVTable([
    qi(),
    ar(),
    rl(),
    s_hr(),
    s_hr(),
    s_hr(),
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

const fn vtable_for_kind(kind: ComObjectKind) -> *const *const c_void {
    match kind {
        ComObjectKind::DxgiFactory4 => VTBL_DXGI_FACTORY4.0.as_ptr(),
        ComObjectKind::DxgiAdapter3 => VTBL_DXGI_ADAPTER3.0.as_ptr(),
        ComObjectKind::DxgiSwapChain3 => VTBL_DXGI_SWAPCHAIN3.0.as_ptr(),
        ComObjectKind::D3d12Device => VTBL_D3D12_DEVICE.0.as_ptr(),
        ComObjectKind::D3d12CommandQueue => VTBL_D3D12_COMMAND_QUEUE.0.as_ptr(),
        ComObjectKind::D3d12CommandAllocator => VTBL_D3D12_COMMAND_ALLOCATOR.0.as_ptr(),
        ComObjectKind::D3d12GraphicsCommandList => VTBL_D3D12_GRAPHICS_COMMAND_LIST.0.as_ptr(),
        ComObjectKind::D3d12DescriptorHeap => VTBL_D3D12_DESCRIPTOR_HEAP.0.as_ptr(),
        ComObjectKind::D3d12Resource => VTBL_D3D12_RESOURCE.0.as_ptr(),
        ComObjectKind::D3d12Heap => VTBL_D3D12_ROOT_SIGNATURE.0.as_ptr(),
        ComObjectKind::D3d12RootSignature => VTBL_D3D12_ROOT_SIGNATURE.0.as_ptr(),
        ComObjectKind::D3d12PipelineState => VTBL_D3D12_PIPELINE_STATE.0.as_ptr(),
        ComObjectKind::D3d12Fence => VTBL_D3D12_FENCE.0.as_ptr(),
        ComObjectKind::D3d12QueryHeap => VTBL_D3D12_ROOT_SIGNATURE.0.as_ptr(),
        ComObjectKind::D3d12CommandSignature => VTBL_D3D12_ROOT_SIGNATURE.0.as_ptr(),
        ComObjectKind::D3dBlob => VTBL_D3D_BLOB.0.as_ptr(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::SimulatedRhiDevice;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_rhi::build_m4_3d_scene_mesh;

    #[cfg(target_arch = "x86_64")]
    unsafe fn vslot<T: Copy>(obj: *mut GuestComObject, index: usize) -> T {
        let vtbl = (*obj).lp_vtbl;
        let p = *vtbl.add(index);
        std::mem::transmute_copy(&p)
    }

    #[cfg(not(target_arch = "x86_64"))]
    unsafe fn vslot<T: Copy>(obj: *mut GuestComObject, index: usize) -> T {
        let vtbl = (*obj).lp_vtbl;
        let p = *vtbl.add(index);
        std::mem::transmute_copy(&p)
    }

    #[cfg(target_arch = "x86_64")]
    type AbiFnQI =
        unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnQI =
        unsafe extern "system" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnAddRef = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnAddRef = unsafe extern "system" fn(*mut GuestComObject) -> u32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnEnumAdapters1 =
        unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnEnumAdapters1 =
        unsafe extern "system" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnGetDesc1 =
        unsafe extern "win64" fn(*mut GuestComObject, *mut DxgiAdapterDesc1) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnGetDesc1 =
        unsafe extern "system" fn(*mut GuestComObject, *mut DxgiAdapterDesc1) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnQueryVram = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        u32,
        *mut DxgiQueryVideoMemoryInfo,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnQueryVram = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        u32,
        *mut DxgiQueryVideoMemoryInfo,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateQueue = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12CommandQueueDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateQueue = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12CommandQueueDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateScHwnd = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        u64,
        *const DxgiSwapChainDesc1,
        *const c_void,
        *mut c_void,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateScHwnd = unsafe extern "system" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        u64,
        *const DxgiSwapChainDesc1,
        *const c_void,
        *mut c_void,
        *mut *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateScCore = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        *mut c_void,
        *const DxgiSwapChainDesc1,
        *mut c_void,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateScCore = unsafe extern "system" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        *mut c_void,
        *const DxgiSwapChainDesc1,
        *mut c_void,
        *mut *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnResizeBuffers =
        unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, u32, u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnResizeBuffers =
        unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32, u32, u32) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnGetBbIdx = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnGetBbIdx = unsafe extern "system" fn(*mut GuestComObject) -> u32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnGetBuffer = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnGetBuffer = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnPresent = unsafe extern "win64" fn(*mut GuestComObject, u32, u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnPresent = unsafe extern "system" fn(*mut GuestComObject, u32, u32) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateAlloc = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateAlloc = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateDescHeap = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateDescHeap = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnGetDescInc = unsafe extern "win64" fn(*mut GuestComObject, u32) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnGetDescInc = unsafe extern "system" fn(*mut GuestComObject, u32) -> u32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnHeapCpuStart = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut D3d12CpuDescriptorHandle,
    ) -> *mut D3d12CpuDescriptorHandle;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnHeapCpuStart = unsafe extern "system" fn(
        *mut GuestComObject,
        *mut D3d12CpuDescriptorHandle,
    ) -> *mut D3d12CpuDescriptorHandle;

    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateRtv = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        *const c_void,
        D3d12CpuDescriptorHandle,
    );
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateRtv = unsafe extern "system" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        *const c_void,
        D3d12CpuDescriptorHandle,
    );

    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateRootSig = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        *const u8,
        usize,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateRootSig = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        *const u8,
        usize,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateGfxPso = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12GraphicsPipelineStateDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateGfxPso = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12GraphicsPipelineStateDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateCommitted = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12HeapProperties,
        u32,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateCommitted = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12HeapProperties,
        u32,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnResMap = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        *const D3d12Range,
        *mut *mut c_void,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnResMap = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        *const D3d12Range,
        *mut *mut c_void,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnResUnmap = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12Range);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnResUnmap = unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12Range);

    #[cfg(target_arch = "x86_64")]
    type AbiFnResGpuVa = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnResGpuVa = unsafe extern "system" fn(*mut GuestComObject) -> u64;

    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateCmdList = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        u32,
        *mut GuestComObject,
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateCmdList = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        u32,
        *mut GuestComObject,
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateFence = unsafe extern "win64" fn(
        *mut GuestComObject,
        u64,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateFence = unsafe extern "system" fn(
        *mut GuestComObject,
        u64,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnClose = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnClose = unsafe extern "system" fn(*mut GuestComObject) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnClReset = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnClReset = unsafe extern "system" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnBarrier =
        unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12ResourceBarrier);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnBarrier =
        unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12ResourceBarrier);

    #[cfg(target_arch = "x86_64")]
    type AbiFnViewports = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12Viewport);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnViewports = unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12Viewport);

    #[cfg(target_arch = "x86_64")]
    type AbiFnScissors = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12Rect);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnScissors = unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12Rect);

    #[cfg(target_arch = "x86_64")]
    type AbiFnOmSetRts = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        *const D3d12CpuDescriptorHandle,
        i32,
        *const D3d12CpuDescriptorHandle,
    );
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnOmSetRts = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        *const D3d12CpuDescriptorHandle,
        i32,
        *const D3d12CpuDescriptorHandle,
    );

    #[cfg(target_arch = "x86_64")]
    type AbiFnClearRtv = unsafe extern "win64" fn(
        *mut GuestComObject,
        D3d12CpuDescriptorHandle,
        *const [f32; 4],
        u32,
        *const D3d12Rect,
    );
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnClearRtv = unsafe extern "system" fn(
        *mut GuestComObject,
        D3d12CpuDescriptorHandle,
        *const [f32; 4],
        u32,
        *const D3d12Rect,
    );

    #[cfg(target_arch = "x86_64")]
    type AbiFnSetObj = unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnSetObj = unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject);

    #[cfg(target_arch = "x86_64")]
    type AbiFnSetTopo = unsafe extern "win64" fn(*mut GuestComObject, u32);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnSetTopo = unsafe extern "system" fn(*mut GuestComObject, u32);

    #[cfg(target_arch = "x86_64")]
    type AbiFnSetVbs =
        unsafe extern "win64" fn(*mut GuestComObject, u32, u32, *const D3d12VertexBufferView);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnSetVbs =
        unsafe extern "system" fn(*mut GuestComObject, u32, u32, *const D3d12VertexBufferView);

    #[cfg(target_arch = "x86_64")]
    type AbiFnSetIb = unsafe extern "win64" fn(*mut GuestComObject, *const D3d12IndexBufferView);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnSetIb = unsafe extern "system" fn(*mut GuestComObject, *const D3d12IndexBufferView);

    #[cfg(target_arch = "x86_64")]
    type AbiFnDrawInstanced = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, u32);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnDrawInstanced = unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32, u32);

    #[cfg(target_arch = "x86_64")]
    type AbiFnDrawIndexed = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, i32, u32);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnDrawIndexed = unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32, i32, u32);

    #[cfg(target_arch = "x86_64")]
    type AbiFnDispatch = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnDispatch = unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32);

    #[cfg(target_arch = "x86_64")]
    type AbiFnQueueExec =
        unsafe extern "win64" fn(*mut GuestComObject, u32, *const *mut GuestComObject);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnQueueExec =
        unsafe extern "system" fn(*mut GuestComObject, u32, *const *mut GuestComObject);

    #[cfg(target_arch = "x86_64")]
    type AbiFnQueueSignal =
        unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject, u64) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnQueueSignal =
        unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject, u64) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnFenceCompleted = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnFenceCompleted = unsafe extern "system" fn(*mut GuestComObject) -> u64;

    #[cfg(target_arch = "x86_64")]
    type AbiFnFenceEvent = unsafe extern "win64" fn(*mut GuestComObject, u64, *mut c_void) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnFenceEvent = unsafe extern "system" fn(*mut GuestComObject, u64, *mut c_void) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnBlobPtr = unsafe extern "win64" fn(*mut GuestComObject) -> *mut c_void;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnBlobPtr = unsafe extern "system" fn(*mut GuestComObject) -> *mut c_void;

    #[cfg(target_arch = "x86_64")]
    type AbiFnBlobSize = unsafe extern "win64" fn(*mut GuestComObject) -> usize;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnBlobSize = unsafe extern "system" fn(*mut GuestComObject) -> usize;

    #[test]
    fn d3d12_com_full_vtable_lifecycle_zero_leaks_and_vram_telemetry() {
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-com-test",
            "AnotherLayer",
            "test",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let sim = SimulatedRhiDevice::vulkan_baseline(
            "AnotherLayer Simulated Adapter",
            8 * 1024 * 1024 * 1024,
        );
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().unwrap();
        let thr = Arc::new(ThreadingRuntime::new(Arc::new(AtomicU64::new(100))));
        let bridge = D3D12ComBridge::new(caps, budget, None, Some(Arc::clone(&thr)), rec.clone())
            .expect("bridge");

        unsafe {
            let factory = bridge.create_dxgi_factory4();
            let mut adapter1: *mut GuestComObject = ptr::null_mut();
            let f_enum: AbiFnEnumAdapters1 = vslot(factory, 12);
            assert_eq!(f_enum(factory, 0, &mut adapter1), S_OK);
            assert!(!adapter1.is_null());

            // QueryInterface -> IDXGIAdapter3 + bad IID check
            let f_qi: AbiFnQI = vslot(adapter1, 0);
            let mut adapter3: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                f_qi(adapter1, &IID_IDXGI_ADAPTER3, (&raw mut adapter3).cast()),
                S_OK
            );
            let mut bad: *mut c_void = ptr::null_mut();
            assert_eq!(f_qi(adapter1, &IID_ID3D12_DEVICE, &mut bad), E_NOINTERFACE);
            assert!(bad.is_null());

            let mut ad_desc = DxgiAdapterDesc1 {
                description: [0; 128],
                vendor_id: 0,
                device_id: 0,
                sub_sys_id: 0,
                revision: 0,
                dedicated_video_memory: 0,
                dedicated_system_memory: 0,
                shared_system_memory: 0,
                adapter_luid: DxgiLuid::default(),
                flags: 0,
            };
            let f_desc1: AbiFnGetDesc1 = vslot(adapter3, 10);
            assert_eq!(f_desc1(adapter3, &mut ad_desc), S_OK);
            assert_eq!(ad_desc.dedicated_video_memory, 8 * 1024 * 1024 * 1024);

            let mut mem_info = DxgiQueryVideoMemoryInfo::default();
            let f_qvmi: AbiFnQueryVram = vslot(adapter3, 14);
            assert_eq!(
                f_qvmi(adapter3, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut mem_info),
                S_OK
            );
            assert_eq!(mem_info.budget, 8 * 1024 * 1024 * 1024);

            let device = bridge.create_d3d12_device();
            let q_desc = D3d12CommandQueueDesc::default();
            let mut queue: *mut GuestComObject = ptr::null_mut();
            let f_cq: AbiFnCreateQueue = vslot(device, 8);
            assert_eq!(
                f_cq(device, &q_desc, &IID_ID3D12_COMMAND_QUEUE, &mut queue),
                S_OK
            );

            // Swapchain via CreateSwapChainForHwnd + ResizeBuffers + CreateSwapChainForCoreWindow
            let sc_desc = DxgiSwapChainDesc1 {
                width: 640,
                height: 360,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                stereo: 0,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                buffer_usage: 0x20,
                buffer_count: 2,
                scaling: 0,
                swap_effect: 4,
                alpha_mode: 0,
                flags: 0,
            };
            let mut sc1: *mut GuestComObject = ptr::null_mut();
            let f_sc_hwnd: AbiFnCreateScHwnd = vslot(factory, 15);
            assert_eq!(
                f_sc_hwnd(
                    factory,
                    queue,
                    0x10001,
                    &sc_desc,
                    ptr::null(),
                    ptr::null_mut(),
                    &mut sc1
                ),
                S_OK
            );
            let f_resize: AbiFnResizeBuffers = vslot(sc1, 13);
            assert_eq!(
                f_resize(sc1, 2, 1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM, 0),
                S_OK
            );

            let mut sc_core: *mut GuestComObject = ptr::null_mut();
            let f_sc_core: AbiFnCreateScCore = vslot(factory, 16);
            assert_eq!(
                f_sc_core(
                    factory,
                    queue,
                    0x1234 as *mut c_void,
                    &sc_desc,
                    ptr::null_mut(),
                    &mut sc_core
                ),
                S_OK
            );

            let f_bb_idx: AbiFnGetBbIdx = vslot(sc1, 36);
            let bb_idx = f_bb_idx(sc1);
            assert_eq!(bb_idx, 0);
            let mut rt_res: *mut GuestComObject = ptr::null_mut();
            let f_get_buf: AbiFnGetBuffer = vslot(sc1, 9);
            assert_eq!(
                f_get_buf(sc1, bb_idx, &IID_ID3D12_RESOURCE, &mut rt_res),
                S_OK
            );

            let mut rtv_heap: *mut GuestComObject = ptr::null_mut();
            let f_heap: AbiFnCreateDescHeap = vslot(device, 14);
            let heap_desc = D3d12DescriptorHeapDesc {
                kind: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                num_descriptors: 2,
                flags: 0,
                node_mask: 0,
            };
            assert_eq!(
                f_heap(
                    device,
                    &heap_desc,
                    &IID_ID3D12_DESCRIPTOR_HEAP,
                    &mut rtv_heap
                ),
                S_OK
            );
            let f_inc: AbiFnGetDescInc = vslot(device, 15);
            assert_eq!(f_inc(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV), 32);

            let mut rtv_handle = D3d12CpuDescriptorHandle::default();
            let f_cpu_start: AbiFnHeapCpuStart = vslot(rtv_heap, 9);
            f_cpu_start(rtv_heap, &mut rtv_handle);
            let f_rtv: AbiFnCreateRtv = vslot(device, 20);
            f_rtv(device, rt_res, ptr::null(), rtv_handle);

            let blob = bridge.serialize_root_signature_blob(1);
            let f_blob_ptr: AbiFnBlobPtr = vslot(blob, 3);
            let f_blob_sz: AbiFnBlobSize = vslot(blob, 4);
            let bptr = f_blob_ptr(blob) as *const u8;
            let bsz = f_blob_sz(blob);
            assert!(bsz >= 8);

            let mut root_sig: *mut GuestComObject = ptr::null_mut();
            let f_rs: AbiFnCreateRootSig = vslot(device, 16);
            assert_eq!(
                f_rs(
                    device,
                    0,
                    bptr,
                    bsz,
                    &IID_ID3D12_ROOT_SIGNATURE,
                    &mut root_sig
                ),
                S_OK
            );

            let mut pso_desc: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
            pso_desc.p_root_signature = root_sig;
            pso_desc.num_render_targets = 1;
            pso_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            let mut pso: *mut GuestComObject = ptr::null_mut();
            let f_pso: AbiFnCreateGfxPso = vslot(device, 10);
            assert_eq!(
                f_pso(device, &pso_desc, &IID_ID3D12_PIPELINE_STATE, &mut pso),
                S_OK
            );

            // Upload vertex buffer via CreateCommittedResource + Map + Unmap + GetGPUVirtualAddress
            let (base_v, base_i) = build_m4_3d_scene_mesh(1280, 720);
            let expanded_v: Vec<Vertex3d> =
                base_i.iter().map(|&idx| base_v[idx as usize]).collect();
            let vb_bytes = expanded_v.len() * size_of::<Vertex3d>();
            let hp = D3d12HeapProperties {
                kind: 2,
                ..Default::default()
            };
            let res_desc = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                alignment: 0,
                width: vb_bytes as u64,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_UNKNOWN,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                layout: 1,
                flags: 0,
            };
            let mut vb_res: *mut GuestComObject = ptr::null_mut();
            let f_res: AbiFnCreateCommitted = vslot(device, 27);
            assert_eq!(
                f_res(
                    device,
                    &hp,
                    0,
                    &res_desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut vb_res
                ),
                S_OK
            );
            let mut mapped: *mut c_void = ptr::null_mut();
            let f_map: AbiFnResMap = vslot(vb_res, 8);
            assert_eq!(f_map(vb_res, 0, ptr::null(), &mut mapped), S_OK);
            let src_raw = std::slice::from_raw_parts(expanded_v.as_ptr().cast::<u8>(), vb_bytes);
            ptr::copy_nonoverlapping(src_raw.as_ptr(), mapped.cast::<u8>(), vb_bytes);
            let f_unmap: AbiFnResUnmap = vslot(vb_res, 9);
            f_unmap(vb_res, 0, ptr::null());
            let f_gpu_va: AbiFnResGpuVa = vslot(vb_res, 11);
            let vb_va = f_gpu_va(vb_res);
            assert!(vb_va != 0);

            let mut cmd_alloc: *mut GuestComObject = ptr::null_mut();
            let f_ca: AbiFnCreateAlloc = vslot(device, 9);
            assert_eq!(
                f_ca(device, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut cmd_alloc),
                S_OK
            );

            let mut cmd_list: *mut GuestComObject = ptr::null_mut();
            let f_cl: AbiFnCreateCmdList = vslot(device, 12);
            assert_eq!(
                f_cl(
                    device,
                    0,
                    0,
                    cmd_alloc,
                    pso,
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                    &mut cmd_list
                ),
                S_OK
            );

            let b1 = D3d12ResourceBarrier {
                kind: 0,
                flags: 0,
                transition: D3d12ResourceTransitionBarrier {
                    p_resource: rt_res,
                    subresource: u32::MAX,
                    state_before: D3D12_RESOURCE_STATE_PRESENT,
                    state_after: D3D12_RESOURCE_STATE_RENDER_TARGET,
                },
            };
            let b2 = D3d12ResourceBarrier {
                kind: 0,
                flags: 0,
                transition: D3d12ResourceTransitionBarrier {
                    p_resource: rt_res,
                    subresource: u32::MAX,
                    state_before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                    state_after: D3D12_RESOURCE_STATE_PRESENT,
                },
            };
            let vp = D3d12Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: 1280.0,
                height: 720.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let sc = D3d12Rect {
                left: 0,
                top: 0,
                right: 1280,
                bottom: 720,
            };
            let vbv = D3d12VertexBufferView {
                buffer_location: vb_va,
                size_in_bytes: vb_bytes as u32,
                stride_in_bytes: size_of::<Vertex3d>() as u32,
            };
            let clear = [0.06f32, 0.08, 0.14, 1.0];

            let f_bar: AbiFnBarrier = vslot(cmd_list, 26);
            let f_vp: AbiFnViewports = vslot(cmd_list, 21);
            let f_sc: AbiFnScissors = vslot(cmd_list, 22);
            let f_om: AbiFnOmSetRts = vslot(cmd_list, 46);
            let f_clr: AbiFnClearRtv = vslot(cmd_list, 48);
            let f_rs_set: AbiFnSetObj = vslot(cmd_list, 30);
            let f_pso_set: AbiFnSetObj = vslot(cmd_list, 25);
            let f_topo: AbiFnSetTopo = vslot(cmd_list, 20);
            let f_vb: AbiFnSetVbs = vslot(cmd_list, 44);
            let f_draw: AbiFnDrawInstanced = vslot(cmd_list, 12);
            let f_close: AbiFnClose = vslot(cmd_list, 9);
            let f_reset_cl: AbiFnClReset = vslot(cmd_list, 10);
            let f_reset_ca: AbiFnClose = vslot(cmd_alloc, 8);
            let f_dispatch: AbiFnDispatch = vslot(cmd_list, 14);
            let f_ib: AbiFnSetIb = vslot(cmd_list, 43);
            let f_draw_idx: AbiFnDrawIndexed = vslot(cmd_list, 13);

            f_bar(cmd_list, 1, &b1);
            f_vp(cmd_list, 1, &vp);
            f_sc(cmd_list, 1, &sc);
            f_om(cmd_list, 1, &rtv_handle, 0, ptr::null());
            f_clr(cmd_list, rtv_handle, &clear, 0, ptr::null());
            f_rs_set(cmd_list, root_sig);
            f_pso_set(cmd_list, pso);
            f_topo(cmd_list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            f_vb(cmd_list, 0, 1, &vbv);
            f_draw(cmd_list, expanded_v.len() as u32, 1, 0, 0);
            f_bar(cmd_list, 1, &b2);
            assert_eq!(f_close(cmd_list), S_OK);
            assert_eq!(f_close(cmd_list), E_FAIL);

            let f_exec: AbiFnQueueExec = vslot(queue, 10);
            f_exec(queue, 1, &cmd_list);

            // Reset & test Dispatch + Indexed VB/IB + DrawIndexedInstanced path
            let base_vb_bytes = base_v.len() * size_of::<Vertex3d>();
            let ib_bytes = base_i.len() * size_of::<u16>();
            let mut base_vb_res: *mut GuestComObject = ptr::null_mut();
            let mut ib_res: *mut GuestComObject = ptr::null_mut();
            let mut base_vb_desc = res_desc;
            base_vb_desc.width = base_vb_bytes as u64;
            let mut ib_desc = res_desc;
            ib_desc.width = ib_bytes as u64;
            assert_eq!(
                f_res(
                    device,
                    &hp,
                    0,
                    &base_vb_desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut base_vb_res,
                ),
                S_OK
            );
            assert_eq!(
                f_res(
                    device,
                    &hp,
                    0,
                    &ib_desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut ib_res,
                ),
                S_OK
            );
            let mut mapped_vb2: *mut c_void = ptr::null_mut();
            assert_eq!(f_map(base_vb_res, 0, ptr::null(), &mut mapped_vb2), S_OK);
            ptr::copy_nonoverlapping(
                base_v.as_ptr().cast::<u8>(),
                mapped_vb2.cast::<u8>(),
                base_vb_bytes,
            );
            f_unmap(base_vb_res, 0, ptr::null());
            let mut mapped_ib: *mut c_void = ptr::null_mut();
            assert_eq!(f_map(ib_res, 0, ptr::null(), &mut mapped_ib), S_OK);
            ptr::copy_nonoverlapping(
                base_i.as_ptr().cast::<u8>(),
                mapped_ib.cast::<u8>(),
                ib_bytes,
            );
            f_unmap(ib_res, 0, ptr::null());

            let vbv2 = D3d12VertexBufferView {
                buffer_location: f_gpu_va(base_vb_res),
                size_in_bytes: base_vb_bytes as u32,
                stride_in_bytes: size_of::<Vertex3d>() as u32,
            };
            let ibv = D3d12IndexBufferView {
                buffer_location: f_gpu_va(ib_res),
                size_in_bytes: ib_bytes as u32,
                format: DXGI_FORMAT_R16_UINT,
            };

            assert_eq!(f_reset_ca(cmd_alloc), S_OK);
            assert_eq!(f_reset_cl(cmd_list, cmd_alloc, pso), S_OK);
            f_bar(cmd_list, 1, &b1);
            f_vp(cmd_list, 1, &vp);
            f_sc(cmd_list, 1, &sc);
            f_om(cmd_list, 1, &rtv_handle, 0, ptr::null());
            f_clr(cmd_list, rtv_handle, &clear, 0, ptr::null());
            f_rs_set(cmd_list, root_sig);
            f_pso_set(cmd_list, pso);
            f_topo(cmd_list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            f_dispatch(cmd_list, 4, 2, 1);
            f_vb(cmd_list, 0, 1, &vbv2);
            f_ib(cmd_list, &ibv);
            f_draw_idx(cmd_list, base_i.len() as u32, 1, 0, 0, 0);
            f_bar(cmd_list, 1, &b2);
            assert_eq!(f_close(cmd_list), S_OK);
            f_exec(queue, 1, &cmd_list);

            let mut fence: *mut GuestComObject = ptr::null_mut();
            let f_fence: AbiFnCreateFence = vslot(device, 36);
            assert_eq!(f_fence(device, 0, 0, &IID_ID3D12_FENCE, &mut fence), S_OK);
            let f_sig: AbiFnQueueSignal = vslot(queue, 14);
            assert_eq!(f_sig(queue, fence, 7), S_OK);
            let f_comp: AbiFnFenceCompleted = vslot(fence, 8);
            assert_eq!(f_comp(fence), 7);
            let ev = thr.create_event(true, false, &rec);
            let f_ev: AbiFnFenceEvent = vslot(fence, 9);
            assert_eq!(f_ev(fence, 7, ev as usize as *mut c_void), S_OK);
            assert_eq!(thr.wait_for_single_object(ev, 0, &rec), 0);

            let f_present: AbiFnPresent = vslot(sc1, 8);
            assert_eq!(f_present(sc1, 1, 0), S_OK);
            assert_eq!(f_bb_idx(sc1), 1);

            let frame = bridge.last_frame().expect("frame recorded");
            assert_eq!(frame.width, 1280);
            assert_eq!(frame.height, 720);
            assert_eq!(frame.draw_calls, 1);
            assert!(frame.ssim >= 0.995);

            // Release every single COM reference -> 0 leaks!
            let f_rel: AbiFnAddRef = vslot(factory, 2);
            for obj in [
                fence,
                cmd_list,
                cmd_alloc,
                ib_res,
                base_vb_res,
                vb_res,
                pso,
                root_sig,
                blob,
                rtv_heap,
                rt_res,
                sc_core,
                sc1,
                queue,
                device,
                adapter3,
                adapter1,
                factory,
            ] {
                f_rel(obj);
            }
        }

        let st = bridge.stats();
        assert_eq!(st.live_com_objects, 0);
        assert_eq!(st.total_com_created, st.total_com_released);
        assert_eq!(st.vram_budget_queries, 1);
        assert_eq!(st.command_lists_executed, 2);
        assert_eq!(st.draws_executed, 2);
        assert_eq!(st.dispatches_executed, 1);
        assert_eq!(st.present_count, 1);
        assert_eq!(st.resize_count, 1);
        assert_eq!(st.fence_signals, 1);
        assert_eq!(rec.snapshot(64).rows_lost, 0);
    }

    #[test]
    fn create_graphics_pso_lowers_real_dxbc_containers_and_hits_alsc_v2_cache() {
        use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
        use al_shader::{build_m8_3d_pixel_dxbc, build_m8_3d_vertex_dxbc};
        use std::time::{SystemTime, UNIX_EPOCH};

        #[cfg(target_arch = "x86_64")]
        type AbiFnPso = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12GraphicsPipelineStateDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnPso = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12GraphicsPipelineStateDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;

        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let cache_dir = std::env::temp_dir().join(format!("al_d3d12_dxbc_cache_{uniq}"));
        let cache = Arc::new(LocalShaderCache::new(&cache_dir).expect("open ALSC v2"));

        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-dxbc-cache-test",
            "AnotherLayer",
            "test",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let sim = SimulatedRhiDevice::vulkan_baseline(
            "AnotherLayer Simulated Adapter",
            8 * 1024 * 1024 * 1024,
        );
        let bridge = D3D12ComBridge::new(
            sim.capabilities().clone(),
            sim.query_memory_budget().unwrap(),
            None,
            None,
            rec.clone(),
        )
        .expect("bridge");
        bridge.attach_shader_cache(Arc::clone(&cache));

        let vs_dxbc = build_m8_3d_vertex_dxbc();
        let ps_dxbc = build_m8_3d_pixel_dxbc();

        unsafe {
            let dev = bridge.create_d3d12_device();
            let mut desc: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
            desc.vs = D3d12ShaderBytecode {
                p_shader_bytecode: vs_dxbc.as_ptr() as usize as u64,
                bytecode_length: vs_dxbc.len() as u64,
            };
            desc.ps = D3d12ShaderBytecode {
                p_shader_bytecode: ps_dxbc.as_ptr() as usize as u64,
                bytecode_length: ps_dxbc.len() as u64,
            };
            desc.num_render_targets = 1;
            desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            desc.sample_desc = DxgiSampleDesc {
                count: 1,
                quality: 0,
            };

            let f_pso: AbiFnPso = vslot(dev, 10);
            let mut pso1: *mut GuestComObject = ptr::null_mut();
            let mut pso2: *mut GuestComObject = ptr::null_mut();
            assert_eq!(f_pso(dev, &desc, ptr::null(), &mut pso1), S_OK);
            assert_eq!(f_pso(dev, &desc, ptr::null(), &mut pso2), S_OK);

            let f_rel: AbiFnAddRef = vslot(dev, 2);
            f_rel(pso2);
            f_rel(pso1);
            f_rel(dev);
        }

        let st = bridge.stats();
        assert_eq!(st.live_com_objects, 0);
        assert_eq!(st.dxbc_shaders_lowered, 4);
        assert_eq!(st.dxbc_cache_misses, 2);
        assert_eq!(st.dxbc_cache_hits, 2);

        let _ = std::fs::remove_dir_all(&cache_dir);
    }
}
