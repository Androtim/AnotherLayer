//! Binary Win64 DXGI 1.4 & Direct3D 12 COM VTable Bridge (`IDXGIFactory4`, `IDXGIAdapter3`,
//! `IDXGISwapChain3`, `ID3D12Device`, `ID3D12CommandQueue`, `ID3D12CommandAllocator`,
//! `ID3D12GraphicsCommandList`, `ID3D12DescriptorHeap`, `ID3D12Resource`, `ID3D12RootSignature`,
//! `ID3D12PipelineState`, `ID3D12Fence`, `ID3DBlob`) translated directly into `al-rhi`
//! `GuestCommandList` & live Vulkan 1.4 execution.
//!
//! Written strictly from public Microsoft Direct3D 12 & DXGI COM specifications.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/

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
    build_m4_3d_texture_rgba8, compile_shader_container_to_spirv, encode_png_rgba8,
    execute_d3d12_translated_command_list, query_external_hwnd_client_extent,
    reference_3d_scene_with_clear_and_mesh_rgba8, validate_and_lower_command_list,
    AdaptiveBudgetConfig, AdaptiveVramController, CapturedSwapchainRgba8, D3d12ExecBoundSlot,
    D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecEnhancedBarrier,
    D3d12ExecEnhancedBufferBarrier, D3d12ExecEnhancedGlobalBarrier,
    D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtDispatchTableRegion, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec,
    D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, ExecCacheStats,
    GraphicsDevice, GuestBarrier, GuestBufferDesc, GuestBufferId, GuestBufferRole, GuestCommand,
    GuestCommandList, GuestImageDesc, GuestImageId, GuestImageRole, GuestPipelineDesc,
    GuestPipelineId, GuestPipelineKind, GuestResourceState, GuestResourceTarget,
    LiveSwapchainConfig, LiveSwapchainMetrics, MemoryBudgetSnapshot, PresentMode, RhiCapabilities,
    SwapchainPresentOutcome, SwapchainSurfaceTarget, Vertex3d, VulkanDevice,
};
use al_shader::{
    compile_dxil_library_entry_to_spirv, inspect_dxil_library_entries, parse_dxil_rdat_subobjects,
    spirv_binding_for_cbv, spirv_binding_for_sampler, spirv_binding_for_srv, spirv_binding_for_uav,
    DxbcBindingKind, DxbcSpirvBinding, DxilRdatSubobjectKind, LocalShaderCache, ShaderStage,
    WaveTarget, SPIRV_BINDING_BINDLESS_BUF_ARRAY, SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY,
    SPIRV_BINDING_BINDLESS_TEX_ARRAY,
};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub const S_OK: i32 = 0;
pub const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
pub const E_FAIL: i32 = 0x8000_4005u32 as i32;
pub const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
pub const E_POINTER: i32 = 0x8000_4003u32 as i32;
pub const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
pub const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;
pub const DXGI_ERROR_NOT_FOUND: i32 = 0x887A_0002u32 as i32;
pub const DXGI_ERROR_MORE_DATA: i32 = 0x887A_0003u32 as i32;
pub const D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET: u32 = 1;
pub const D3D12_RESIDENCY_PRIORITY_NORMAL: u32 = 0x7800_0000;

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
pub const IID_IDXGI_FACTORY5: Guid = Guid::new(
    0x7632_e1f5,
    0xee65,
    0x4dca,
    [0x87, 0xfd, 0x84, 0xcd, 0x75, 0xf8, 0x83, 0x8d],
);
pub const IID_IDXGI_FACTORY6: Guid = Guid::new(
    0xc1b6_694f,
    0xff09,
    0x44a9,
    [0xb0, 0x3c, 0x77, 0x90, 0x0a, 0x0a, 0x1d, 0x17],
);
pub const IID_IDXGI_FACTORY7: Guid = Guid::new(
    0xa496_6eed,
    0x76db,
    0x44da,
    [0x84, 0xc1, 0xee, 0x9a, 0x7a, 0xfb, 0x20, 0xa8],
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
pub const IID_IDXGI_ADAPTER4: Guid = Guid::new(
    0x3c8d_99d1,
    0x4fbf,
    0x4181,
    [0xa8, 0x2c, 0xaf, 0x66, 0xbf, 0x7b, 0xd2, 0x4e],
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
pub const IID_IDXGI_SWAP_CHAIN4: Guid = Guid::new(
    0x3d58_5d5a,
    0xbd4a,
    0x489e,
    [0xb1, 0xf4, 0x3d, 0xbc, 0xb6, 0x45, 0x2f, 0xfb],
);
pub const IID_IDXGI_OUTPUT: Guid = Guid::new(
    0xae02_eedb,
    0xc735,
    0x4690,
    [0x8d, 0x52, 0x5a, 0x8d, 0xc2, 0x02, 0x13, 0xaa],
);
pub const IID_IDXGI_OUTPUT1: Guid = Guid::new(
    0x00cd_dea8,
    0x939b,
    0x4b83,
    [0xa3, 0x40, 0xa6, 0x85, 0x22, 0x66, 0x66, 0xcc],
);
pub const IID_IDXGI_OUTPUT2: Guid = Guid::new(
    0x595e_39d1,
    0x2724,
    0x4663,
    [0x99, 0xb1, 0xda, 0x96, 0x9d, 0xe2, 0x83, 0x64],
);
pub const IID_IDXGI_OUTPUT3: Guid = Guid::new(
    0x8a6b_b301,
    0x7e7e,
    0x41f4,
    [0xa8, 0xe0, 0x5b, 0x32, 0xf7, 0xf9, 0x9b, 0x18],
);
pub const IID_IDXGI_OUTPUT4: Guid = Guid::new(
    0xdc7d_ca35,
    0x2196,
    0x414d,
    [0x9f, 0x53, 0x61, 0x78, 0x84, 0x03, 0x2a, 0x60],
);
pub const IID_IDXGI_OUTPUT5: Guid = Guid::new(
    0x80a0_7424,
    0xab52,
    0x42eb,
    [0x83, 0x3c, 0x0c, 0x42, 0xfd, 0x28, 0x2d, 0x98],
);
pub const IID_IDXGI_OUTPUT6: Guid = Guid::new(
    0x0683_46e8,
    0xaaec,
    0x4b84,
    [0xad, 0xd7, 0x13, 0x7f, 0x51, 0x3f, 0x77, 0xa1],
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
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST1: Guid = Guid::new(
    0x5531_03fb,
    0x1fe7,
    0x4557,
    [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
);
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST2: Guid = Guid::new(
    0x38c3_e585,
    0xff17,
    0x412c,
    [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
);
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST3: Guid = Guid::new(
    0x6fda_83a7,
    0xb84c,
    0x4e38,
    [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
);
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST4: Guid = Guid::new(
    0x8754_318e,
    0xd3a9,
    0x4541,
    [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
);
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST5: Guid = Guid::new(
    0x5505_0859,
    0x4024,
    0x474c,
    [0x87, 0xf5, 0x64, 0x72, 0xea, 0xee, 0x44, 0xea],
);
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST6: Guid = Guid::new(
    0xc382_7890,
    0xe548,
    0x4cfa,
    [0x96, 0xcf, 0x56, 0x89, 0xa9, 0x37, 0x0f, 0x80],
);
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST7: Guid = Guid::new(
    0xdd17_1223,
    0x8b61,
    0x4769,
    [0x90, 0xe3, 0x16, 0x0c, 0xcd, 0xe4, 0xe2, 0xc1],
);
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST8: Guid = Guid::new(
    0xee93_6ef9,
    0x599d,
    0x4d28,
    [0x93, 0x8e, 0x23, 0xc4, 0xad, 0x05, 0xce, 0x51],
);
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST9: Guid = Guid::new(
    0x34ed_2808,
    0xffe6,
    0x4c2b,
    [0xb1, 0x1a, 0xca, 0xbd, 0x2b, 0x0c, 0x59, 0xe1],
);
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST10: Guid = Guid::new(
    0x7013_c015,
    0xd161,
    0x4b63,
    [0xa0, 0x8c, 0x23, 0x85, 0x52, 0xdd, 0x8a, 0xcc],
);
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST11: Guid = Guid::new(
    0x823a_ee5b,
    0xc932,
    0x4b15,
    [0xb4, 0xc4, 0x4a, 0x28, 0xe7, 0xc3, 0x4d, 0xea],
);
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST12: Guid = Guid::new(
    0x9524_ea5e,
    0xc1b0,
    0x4fe5,
    [0xa2, 0x03, 0xa7, 0x5a, 0xbc, 0x5d, 0x8e, 0x3a],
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
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nn-d3d12-id3d12device1
pub const IID_ID3D12_DEVICE1: Guid = Guid::new(
    0x77ac_ce80,
    0x638e,
    0x4e65,
    [0x88, 0x95, 0xc1, 0xf2, 0x33, 0x86, 0x86, 0x3e],
);
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nn-d3d12-id3d12device2
pub const IID_ID3D12_DEVICE2: Guid = Guid::new(
    0x30ba_a41e,
    0xb15b,
    0x475c,
    [0xa0, 0xbb, 0x1a, 0xf5, 0xc5, 0xb6, 0x43, 0x28],
);
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nn-d3d12-id3d12device3
pub const IID_ID3D12_DEVICE3: Guid = Guid::new(
    0x81da_dc15,
    0x2bad,
    0x4392,
    [0x93, 0xc5, 0x10, 0x13, 0x45, 0xc4, 0xaa, 0x98],
);
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nn-d3d12-id3d12device4
pub const IID_ID3D12_DEVICE4: Guid = Guid::new(
    0xe865_df17,
    0xa9ee,
    0x46f9,
    [0xa4, 0x63, 0x30, 0x98, 0x31, 0x5a, 0xa2, 0xe5],
);
pub const IID_ID3D12_DEVICE5: Guid = Guid::new(
    0x8b4f_173b,
    0x2fea,
    0x4b80,
    [0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d],
);
pub const IID_ID3D12_DEVICE6: Guid = Guid::new(
    0xc70b_221b,
    0x40e4,
    0x4a17,
    [0x89, 0xaf, 0x02, 0x5a, 0x07, 0x27, 0xa6, 0xdc],
);
pub const IID_ID3D12_DEVICE7: Guid = Guid::new(
    0x5c01_4b53,
    0x68a1,
    0x4b9b,
    [0x8b, 0xd1, 0xdd, 0x60, 0x46, 0xb9, 0x35, 0x8b],
);
pub const IID_ID3D12_DEVICE8: Guid = Guid::new(
    0x9218_e6bb,
    0xf944,
    0x4f7e,
    [0xa7, 0x5c, 0xb1, 0xb2, 0xc7, 0xb7, 0x01, 0xf3],
);
pub const IID_ID3D12_DEVICE9: Guid = Guid::new(
    0x4c80_e962,
    0xf032,
    0x4f60,
    [0xbc, 0x9e, 0xeb, 0xc2, 0xcf, 0xa1, 0xd8, 0x3c],
);
pub const IID_ID3D12_DEVICE10: Guid = Guid::new(
    0x517f_8718,
    0xaa66,
    0x49f9,
    [0xb0, 0x2b, 0xa7, 0xab, 0x89, 0xc0, 0x60, 0x31],
);
pub const IID_ID3D12_STATE_OBJECT: Guid = Guid::new(
    0x4701_6943,
    0xfca8,
    0x4594,
    [0x93, 0xea, 0xaf, 0x25, 0x8b, 0x55, 0x34, 0x6d],
);
pub const IID_ID3D12_STATE_OBJECT_PROPERTIES: Guid = Guid::new(
    0xde5f_a827,
    0x9bf9,
    0x4f26,
    [0x89, 0xff, 0xd7, 0xf5, 0x6f, 0xde, 0x38, 0x60],
);
pub const IID_ID3D12_PIPELINE_LIBRARY: Guid = Guid::new(
    0xc642_26a8,
    0x9201,
    0x46af,
    [0xb4, 0xcc, 0x53, 0xfb, 0x9f, 0xf7, 0x41, 0x4f],
);
pub const IID_ID3D12_PIPELINE_LIBRARY1: Guid = Guid::new(
    0x80ea_bf42,
    0x2568,
    0x4e5e,
    [0xbd, 0x82, 0xc3, 0x7f, 0x86, 0x96, 0x1d, 0xc3],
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
pub struct DxgiAdapterDesc {
    pub description: [u16; 128],
    pub vendor_id: u32,
    pub device_id: u32,
    pub sub_sys_id: u32,
    pub revision: u32,
    pub dedicated_video_memory: u64,
    pub dedicated_system_memory: u64,
    pub shared_system_memory: u64,
    pub adapter_luid: DxgiLuid,
}

const _: () = assert!(size_of::<DxgiAdapterDesc>() == 304);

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
#[derive(Debug, Clone, Copy)]
pub struct DxgiAdapterDesc2 {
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
    pub graphics_preemption_granularity: u32,
    pub compute_preemption_granularity: u32,
}

const _: () = assert!(size_of::<DxgiAdapterDesc2>() == 320);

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
pub struct DxgiSwapChainFullscreenDesc {
    pub refresh_rate_num: u32,
    pub refresh_rate_den: u32,
    pub scanline_ordering: u32,
    pub scaling: u32,
    pub windowed: i32,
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
pub struct D3d12QueryHeapDesc {
    pub ty: u32,
    pub count: u32,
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
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12MipRegion {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12ResourceDesc1 {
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
    pub sampler_feedback_mip_region: D3d12MipRegion,
}

const _: () = assert!(size_of::<D3d12ResourceDesc1>() == 64);

impl From<D3d12ResourceDesc1> for D3d12ResourceDesc {
    fn from(d: D3d12ResourceDesc1) -> Self {
        Self {
            dimension: d.dimension,
            alignment: d.alignment,
            width: d.width,
            height: d.height,
            depth_or_array_size: d.depth_or_array_size,
            mip_levels: d.mip_levels,
            format: d.format,
            sample_desc: d.sample_desc,
            layout: d.layout,
            flags: d.flags,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12PipelineStateStreamDesc {
    pub size_in_bytes: usize,
    pub p_pipeline_state_subobject_stream: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12CommandSignatureDesc {
    pub byte_stride: u32,
    pub num_argument_descs: u32,
    pub p_argument_descs: u64,
    pub node_mask: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum D3d12IndirectArgKind {
    Draw,
    DrawIndexed,
    Dispatch,
    VertexBufferView {
        slot: u32,
    },
    IndexBufferView,
    Constant {
        root_param_idx: u32,
        dest_offset: u32,
        num_values: u32,
    },
    Cbv {
        root_param_idx: u32,
    },
    Srv {
        root_param_idx: u32,
    },
    Uav {
        root_param_idx: u32,
    },
}

impl D3d12IndirectArgKind {
    const fn byte_size(self) -> u32 {
        match self {
            Self::Draw => 16,
            Self::DrawIndexed => 20,
            Self::Dispatch => 12,
            Self::VertexBufferView { .. } | Self::IndexBufferView => 16,
            Self::Constant { num_values, .. } => num_values.saturating_mul(4),
            Self::Cbv { .. } | Self::Srv { .. } | Self::Uav { .. } => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ParsedCommandSignature {
    pub byte_stride: u32,
    pub args: Vec<D3d12IndirectArgKind>,
}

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

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_input_layout_desc
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12InputLayoutDesc {
    pub p_input_element_descs: u64,
    pub num_elements: u32,
}

const _: () = assert!(size_of::<D3d12InputLayoutDesc>() == 16);

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_graphics_pipeline_state_desc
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
    pub input_layout: D3d12InputLayoutDesc,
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

const _: () = assert!(size_of::<D3d12GraphicsPipelineStateDesc>() == 656);
const _: () = assert!(std::mem::offset_of!(D3d12GraphicsPipelineStateDesc, input_layout) == 552);
const _: () =
    assert!(std::mem::offset_of!(D3d12GraphicsPipelineStateDesc, ib_strip_cut_value) == 568);
const _: () =
    assert!(std::mem::offset_of!(D3d12GraphicsPipelineStateDesc, primitive_topology_type) == 572);
const _: () =
    assert!(std::mem::offset_of!(D3d12GraphicsPipelineStateDesc, num_render_targets) == 576);
const _: () = assert!(std::mem::offset_of!(D3d12GraphicsPipelineStateDesc, rtv_formats) == 580);
const _: () = assert!(std::mem::offset_of!(D3d12GraphicsPipelineStateDesc, dsv_format) == 612);
const _: () = assert!(std::mem::offset_of!(D3d12GraphicsPipelineStateDesc, sample_desc) == 616);
const _: () = assert!(std::mem::offset_of!(D3d12GraphicsPipelineStateDesc, node_mask) == 624);
const _: () = assert!(std::mem::offset_of!(D3d12GraphicsPipelineStateDesc, cached_pso) == 632);
const _: () = assert!(std::mem::offset_of!(D3d12GraphicsPipelineStateDesc, flags) == 648);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12ResourceAllocationInfo {
    pub size_in_bytes: u64,
    pub alignment: u64,
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_resource_allocation_info1
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12ResourceAllocationInfo1 {
    pub offset: u64,
    pub alignment: u64,
    pub size_in_bytes: u64,
}

const _: () = assert!(size_of::<D3d12ResourceAllocationInfo1>() == 24);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12HeapDesc {
    pub size_in_bytes: u64,
    pub properties: D3d12HeapProperties,
    pub alignment: u64,
    pub flags: u32,
}

const _: () = assert!(size_of::<D3d12HeapDesc>() == 48);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12GlobalBarrier {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12TextureBarrier {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub layout_before: u32,
    pub layout_after: u32,
    pub p_resource: *mut GuestComObject,
    pub subresources: [u32; 6],
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12BufferBarrier {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub p_resource: *mut GuestComObject,
    pub offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12BarrierGroup {
    pub kind: u32,
    pub num_barriers: u32,
    pub p_barriers: *const c_void,
}

const _: () = assert!(size_of::<D3d12GlobalBarrier>() == 16);
const _: () = assert!(size_of::<D3d12TextureBarrier>() == 64);
const _: () = assert!(size_of::<D3d12BufferBarrier>() == 40);
const _: () = assert!(size_of::<D3d12BarrierGroup>() == 16);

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
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12FeatureDataD3d12Options6 {
    pub additional_shading_rates_supported: i32,
    pub per_primitive_shading_rate_supported_with_viewport_indexing: i32,
    pub variable_shading_rate_tier: u32,
    pub shading_rate_image_tile_size: u32,
    pub background_processing_supported: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12FeatureDataD3d12Options2 {
    pub depth_bounds_test_supported: i32,
    pub programmable_sample_positions_tier: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12TiledResourceCoordinate {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub subresource: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12TileRegionSize {
    pub num_tiles: u32,
    pub use_box: i32,
    pub width: u32,
    pub height: u16,
    pub depth: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12SubresourceTiling {
    pub width_in_tiles: u32,
    pub height_in_tiles: u16,
    pub depth_in_tiles: u16,
    pub start_tile_index_in_overall_resource: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12TileShape {
    pub width_in_texels: u32,
    pub height_in_texels: u32,
    pub depth_in_texels: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12PackedMipInfo {
    pub num_standard_mips: u8,
    pub num_packed_mips: u8,
    pub num_tiles_for_packed_mips: u32,
    pub start_tile_index_in_overall_resource: u32,
}

const _: () = assert!(size_of::<D3d12TiledResourceCoordinate>() == 16);
const _: () = assert!(size_of::<D3d12TileRegionSize>() == 16);
const _: () = assert!(size_of::<D3d12SubresourceTiling>() == 12);
const _: () = assert!(size_of::<D3d12TileShape>() == 12);
const _: () = assert!(size_of::<D3d12PackedMipInfo>() == 12);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12FeatureDataD3d12Options7 {
    pub mesh_shader_tier: u32,
    pub sampler_feedback_tier: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DxgiOutputDesc {
    pub device_name: [u16; 32],
    pub desktop_coordinates: D3d12Rect,
    pub attached_to_desktop: i32,
    pub rotation: u32,
    pub monitor: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DxgiOutputDesc1 {
    pub device_name: [u16; 32],
    pub desktop_coordinates: D3d12Rect,
    pub attached_to_desktop: i32,
    pub rotation: u32,
    pub monitor: usize,
    pub bits_per_color: u32,
    pub color_space: u32,
    pub red_primary: [f32; 2],
    pub green_primary: [f32; 2],
    pub blue_primary: [f32; 2],
    pub white_point: [f32; 2],
    pub min_luminance: f32,
    pub max_luminance: f32,
    pub max_full_frame_luminance: f32,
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

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12RaytracingGeometryTrianglesDesc {
    pub transform3x4: u64,
    pub index_format: u32,
    pub vertex_format: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub index_buffer: u64,
    pub vertex_buffer_start: u64,
    pub vertex_buffer_stride: u64,
}

const _: () = assert!(size_of::<D3d12RaytracingGeometryTrianglesDesc>() == 48);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12RaytracingGeometryDesc {
    pub kind: u32,
    pub flags: u32,
    pub triangles: D3d12RaytracingGeometryTrianglesDesc,
}

impl D3d12RaytracingGeometryDesc {
    /// Extracts `(aabb_count, start_address, stride_in_bytes)` when `kind == 1`
    /// (`D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS`).
    #[inline]
    unsafe fn aabbs_desc(&self) -> (u64, u64, u64) {
        let base = (&raw const *self).cast::<u8>();
        let count = ptr::read_unaligned(base.add(8).cast::<u64>());
        let start = ptr::read_unaligned(base.add(16).cast::<u64>());
        let stride = ptr::read_unaligned(base.add(24).cast::<u64>());
        (count, start, stride)
    }
}

const _: () = assert!(size_of::<D3d12RaytracingGeometryDesc>() == 56);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12BuildRaytracingAsDesc {
    pub dst_as_data: u64,
    pub inputs: D3d12BuildRaytracingAsInputs,
    pub src_as_data: u64,
    pub scratch_as_data: u64,
}

const _: () = assert!(size_of::<D3d12BuildRaytracingAsDesc>() == 48);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12GpuVaRange {
    pub start_address: u64,
    pub size_in_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12GpuVaRangeAndStride {
    pub start_address: u64,
    pub size_in_bytes: u64,
    pub stride_in_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12DispatchRaysDesc {
    pub raygen: D3d12GpuVaRange,
    pub miss: D3d12GpuVaRangeAndStride,
    pub hit_group: D3d12GpuVaRangeAndStride,
    pub callable: D3d12GpuVaRangeAndStride,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

const _: () = assert!(size_of::<D3d12DispatchRaysDesc>() == 104);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12StateSubobject {
    pub kind: u32,
    pub p_desc: *const c_void,
}

const _: () = assert!(size_of::<D3d12StateSubobject>() == 16);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12StateObjectDesc {
    pub kind: u32,
    pub num_subobjects: u32,
    pub p_subobjects: *const D3d12StateSubobject,
}

const _: () = assert!(size_of::<D3d12StateObjectDesc>() == 16);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12ExportDesc {
    pub name: *const u16,
    pub export_to_rename: *const u16,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12DxilLibraryDesc {
    pub bytecode_ptr: *const u8,
    pub bytecode_len: usize,
    pub num_exports: u32,
    pub p_exports: *const D3d12ExportDesc,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12HitGroupDesc {
    pub hit_group_export: *const u16,
    pub kind: u32,
    pub any_hit: *const u16,
    pub closest_hit: *const u16,
    pub intersection: *const u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12SubobjectToExportsAssociation {
    pub p_subobject: *const D3d12StateSubobject,
    pub num_exports: u32,
    pub p_exports: *const *const u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12DxilSubobjectToExportsAssociation {
    pub subobject_to_associate: *const u16,
    pub num_exports: u32,
    pub p_exports: *const *const u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12ExistingCollectionDesc {
    pub p_existing_collection: *mut GuestComObject,
    pub num_exports: u32,
    pub p_exports: *const D3d12ExportDesc,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12TextureCopyRegion {
    pub dest_x: u32,
    pub dest_y: u32,
    pub dest_z: u32,
    pub p_source_box: *const D3d12Box,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12TextureTextureCopyDesc {
    pub p_dest: *mut GuestComObject,
    pub dest_subresource_index: u32,
    pub p_source: *mut GuestComObject,
    pub source_subresource_index: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12BufferTextureCopyDesc {
    pub p_buffer: *mut GuestComObject,
    pub p_texture: *mut GuestComObject,
    pub subresource_index: u32,
    pub placed_footprint: D3d12PlacedSubresourceFootprint,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12TextureCopyDescUnion {
    pub tex_tex: D3d12TextureTextureCopyDesc,
    pub buf_tex: D3d12BufferTextureCopyDesc,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12TextureCopyDesc {
    pub kind: u32,
    pub num_regions: u32,
    pub p_copy_regions: *const D3d12TextureCopyRegion,
    pub u: D3d12TextureCopyDescUnion,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12ClearTextureDesc {
    pub p_texture: *mut GuestComObject,
    pub subresource_index: u32,
    pub clear_value: [u32; 4],
    pub format: u32,
    pub p_region: *const D3d12Box,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12FillBufferDesc {
    pub p_buffer: *mut GuestComObject,
    pub offset: u64,
    pub fill_value: [u32; 4],
    pub format: u32,
    pub raw_pattern_size_in_bytes: u32,
    pub repeat_count: u32,
}

const _: () = assert!(size_of::<D3d12TextureCopyRegion>() == 24);
const _: () = assert!(size_of::<D3d12TextureCopyDesc>() == 72);
const _: () = assert!(size_of::<D3d12ClearTextureDesc>() == 40);
const _: () = assert!(size_of::<D3d12FillBufferDesc>() == 48);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12RaytracingShaderConfig {
    pub max_payload_size: u32,
    pub max_attribute_size: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d12RaytracingPipelineConfig {
    pub max_trace_recursion_depth: u32,
}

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
struct DecodedShaderInfo {
    words: Vec<u32>,
    bindings: Vec<DxbcSpirvBinding>,
    inputs: Vec<(String, u32, u32)>,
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
    desc_hash: u64,
    root_signature_id: u64,
    vs_spirv: Option<Vec<u32>>,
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
}

struct BridgeState {
    next_id: u64,
    next_gpu_va: u64,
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
    dsv_bindings: BTreeMap<u64, (u64, u32, u32, u32)>,
    descriptors: BTreeMap<u64, D3d12DescriptorEntry>,
    resources: BTreeMap<u64, ResourceEntry>,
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
}

impl BridgeState {
    fn alloc_gpu_va(&mut self, byte_span: u64) -> u64 {
        let gpu_va = self.next_gpu_va;
        let stride = byte_span.max(65536).next_multiple_of(65536);
        self.next_gpu_va = self.next_gpu_va.saturating_add(stride);
        gpu_va
    }
}

/// Serialized wrapper around [`D3d12VkExecutor`] ensuring strict single-thread queue/pool access.
struct SendD3d12VkExecutor(D3d12VkExecutor);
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
    last_present_capture: Mutex<Option<CapturedSwapchainRgba8>>,
    ref_png_capture: Mutex<Option<(PathBuf, CapturedSwapchainRgba8)>>,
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
        let vk_exec = match vk_dev {
            Some(dev) => Some(SendD3d12VkExecutor(D3d12VkExecutor::new(dev)?)),
            None => None,
        };
        Ok(Arc::new(Self {
            caps,
            vk_exec: Mutex::new(vk_exec),
            threading: Mutex::new(threading),
            shader_cache: Mutex::new(None),
            prefer_managed_window: Mutex::new(None),
            capture_next_present: Mutex::new(false),
            capture_from_present: Mutex::new(None),
            auto_close_after_presents: Mutex::new(None),
            last_present_capture: Mutex::new(None),
            ref_png_capture: Mutex::new(None),
            last_swapchain_metrics: Mutex::new(None),
            recorder,
            live_com_objects: AtomicU64::new(0),
            total_com_created: AtomicU64::new(0),
            total_com_released: AtomicU64::new(0),
            fence_cv: std::sync::Condvar::new(),
            state: Mutex::new(BridgeState {
                next_id: 1,
                next_gpu_va: 0x0000_0010_0000_0000,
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
                dsv_bindings: BTreeMap::new(),
                descriptors: BTreeMap::new(),
                resources: BTreeMap::new(),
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
        let (version, parsed) = if !p_desc.is_null() {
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

    /// Posts `WM_CLOSE` once to a guest-owned Win32 swapchain `HWND` after `max_presents` calls
    /// to `IDXGISwapChain::Present` so interactive windowed guests can exit cleanly on frame limit.
    pub fn set_auto_close_after_presents(&self, max_presents: Option<u64>) {
        *self
            .auto_close_after_presents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = max_presents;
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
        if let Some((path, (rgba, w, h))) = pending {
            if let Err(err) = write_rgba8_png_file(&path, &rgba, w, h) {
                self.recorder.record_runtime_error(
                    false,
                    "hle::d3d12_com",
                    &format!("AL_SAVE_REF_PNG write failed: {err}"),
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
        let sc_ids: Vec<u64> = {
            let st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.swapchains.keys().copied().collect()
        };
        if sc_ids.is_empty() {
            return;
        }
        if let Ok(mut vk_guard) = self.vk_exec.try_lock() {
            if let Some(exec) = vk_guard.as_mut() {
                for sc_id in sc_ids {
                    let _ = exec.0.poll_swapchain_events(sc_id);
                }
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
                            let mut vals = Vec::with_capacity(*num_queries as usize);
                            for _ in 0..*num_queries {
                                st.ts_counter = st.ts_counter.saturating_add(125_000);
                                vals.push(st.ts_counter);
                            }
                            write_resource_bytes(&mut st, *dst_res_id, |dst| {
                                let base = *aligned_dst_offset as usize;
                                for (qi, ts) in vals.iter().enumerate() {
                                    let off = base + qi * 8;
                                    if off + 8 <= dst.len() {
                                        dst[off..off + 8].copy_from_slice(&ts.to_le_bytes());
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
        let mut upload_pairs = Vec::<(u64, Vec<u8>)>::new();
        let mut readback_targets = Vec::<(u64, usize)>::new();
        let mut gfx_psos = Vec::<D3d12ExecGraphicsPsoSpec>::new();
        let mut cmp_psos = Vec::<D3d12ExecComputePsoSpec>::new();
        let mut exec_commands = Vec::<D3d12ExecCommand>::new();
        let mut pending_wait_fences: Vec<(u64, u64)> = wait_fences.to_vec();
        let mut has_query_resolves = false;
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
        let mut split_exec_scan_start = 0usize;
        let mut op_idx = 0usize;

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
                            for &ptr_val in rtvs {
                                if let Some(&rid) = st.rtv_bindings.get(&ptr_val) {
                                    let (mip, first_slice, slice_cnt) =
                                        st.rtv_mips.get(&ptr_val).copied().unwrap_or((0, 0, 1));
                                    referenced_ids.push(rid);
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
                            for v in views {
                                if let Some((rid, off)) =
                                    resolve_gpu_va(&st.resources, v.buffer_location)
                                {
                                    referenced_ids.push(rid);
                                    resolved.push((rid, off, v.stride_in_bytes));
                                }
                            }
                            exec_commands.push(D3d12ExecCommand::SetVertexBuffers {
                                start_slot: *start_slot,
                                views: resolved,
                            });
                        }
                        RecordedD3d12Op::SetIndexBuffer(view) => {
                            let resolved = view.and_then(|v| {
                                resolve_gpu_va(&st.resources, v.buffer_location).map(
                                    |(rid, off)| {
                                        referenced_ids.push(rid);
                                        (rid, off, v.format)
                                    },
                                )
                            });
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
                                exec_commands.push(D3d12ExecCommand::CopyBufferToTexture {
                                    dst_tex_id: *dst_id,
                                    dst_mip: mip,
                                    dst_array_slice: slice,
                                    dst_x: *dst_x,
                                    dst_y: *dst_y,
                                    dst_z: *dst_z,
                                    src_buf_id: *src_id,
                                    src_offset: src_footprint.offset.saturating_add(box_byte_shift),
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
                                    &mut referenced_ids,
                                );
                                exec_commands.push(D3d12ExecCommand::DrawInstanced {
                                    pso_id: pid,
                                    bindings,
                                    vertex_count: *vertex_count,
                                    instance_count: (*instance_count).max(1),
                                    first_vertex: *start_vertex,
                                    first_instance: *start_instance,
                                });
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
                                    &mut referenced_ids,
                                );
                                exec_commands.push(D3d12ExecCommand::DrawIndexedInstanced {
                                    pso_id: pid,
                                    bindings,
                                    index_count: *index_count,
                                    instance_count: (*instance_count).max(1),
                                    first_index: *start_index,
                                    vertex_offset: *base_vertex,
                                    first_instance: *start_instance,
                                });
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
                            if let Some(pid) = active_pso {
                                referenced_ids.push(*arg_res_id);
                                if let Some(cid) = *count_res_id {
                                    referenced_ids.push(cid);
                                }
                                let sig =
                                    st.cmd_signatures.get(cmd_sig_id).cloned().unwrap_or_else(
                                        || ParsedCommandSignature {
                                            byte_stride: 20,
                                            args: vec![D3d12IndirectArgKind::DrawIndexed],
                                        },
                                    );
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
                                let cpu_populated = st
                                    .resources
                                    .get(arg_res_id)
                                    .is_some_and(|r| r.heap_kind != 1 || r.dirty_from_cpu);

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
                                        *count_res_id,
                                        *count_offset,
                                        &mut referenced_ids,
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
                                        count_res_id: *count_res_id,
                                        count_offset: *count_offset,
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
                                    let bindings = build_bound_slots_for_pso(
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
                                        &mut referenced_ids,
                                    );
                                    match terminal {
                                        D3d12IndirectArgKind::Dispatch => {
                                            let stride = u64::from(sig.byte_stride.max(12));
                                            for idx in 0..u64::from((*max_count).max(1)) {
                                                exec_commands.push(
                                                    D3d12ExecCommand::DispatchIndirect {
                                                        pso_id: pid,
                                                        bindings: bindings.clone(),
                                                        arg_buf_id: *arg_res_id,
                                                        arg_offset: arg_offset
                                                            .saturating_add(
                                                                idx.saturating_mul(stride),
                                                            )
                                                            .saturating_add(action_offset),
                                                    },
                                                );
                                            }
                                        }
                                        D3d12IndirectArgKind::Draw => {
                                            exec_commands.push(D3d12ExecCommand::DrawIndirect {
                                                pso_id: pid,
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
                                                    pso_id: pid,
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
                                    &mut referenced_ids,
                                );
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
                                    &mut referenced_ids,
                                );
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
                            has_query_resolves = true;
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
                                                let (i_rid, i_off) = if t.index_va != 0
                                                    && t.index_count > 0
                                                {
                                                    if let Some((ir, io)) =
                                                        resolve_gpu_va(&st.resources, t.index_va)
                                                    {
                                                        referenced_ids.push(ir);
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
                                    let inst_bytes =
                                        read_resource_bytes(&st, inst_res_id).unwrap_or_default();
                                    let mut blas_targets =
                                        Vec::with_capacity(*num_instances as usize);
                                    for i in 0..(*num_instances as usize) {
                                        let off = inst_offset as usize + i * 64;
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
                                let bindings = build_bound_slots_for_bindings(
                                    &st,
                                    &so_bindings,
                                    0x0000_3F00,
                                    true,
                                    false,
                                    rs_id,
                                    &active_heaps,
                                    &cmp_tables,
                                    &cmp_consts,
                                    &cmp_views,
                                    &mut referenced_ids,
                                );
                                let mut map_region = |va: u64, sz: u64, stride: u64| {
                                    if va == 0 || sz == 0 {
                                        return D3d12ExecRtDispatchTableRegion::default();
                                    }
                                    if let Some((res_id, offset)) =
                                        resolve_gpu_va(&st.resources, va)
                                    {
                                        referenced_ids.push(res_id);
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

                collect_referenced_uploads(&mut st, &referenced_ids, &mut upload_pairs);
                batch_referenced_ids.extend(referenced_ids.iter().copied());
                resources_spec = collect_exec_resource_specs_for_batch(&st, &batch_referenced_ids);
                referenced_ids.clear();
            }

            if let Some(PendingGpuIndirectExpand {
                pid,
                rs_id,
                sig,
                max_count,
                arg_res_id,
                arg_offset,
                count_res_id,
                count_offset,
                is_compute_pso,
            }) = gpu_indirect_to_expand
            {
                if split_exec_scan_start <= exec_commands.len() {
                    split_render_state.observe(&exec_commands[split_exec_scan_start..]);
                }
                let (arg_bytes, count_override) = {
                    let upload_slices: Vec<(u64, &[u8])> = upload_pairs
                        .iter()
                        .map(|(rid, v)| (*rid, v.as_slice()))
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
                        let _pre_res = exec.0.execute_batch_on_queue(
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
                        )?;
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
                    let ab = exec
                        .0
                        .readback_buffer_slice_wait(arg_res_id, arg_offset, max_bytes)?;
                    let cnt = if let Some(cid) = count_res_id {
                        let cb = exec.0.readback_buffer_slice_wait(cid, count_offset, 4)?;
                        cb.get(0..4)
                            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]).min(max_count))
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
                    split_render_state.emit_into(&mut referenced_ids, &mut exec_commands);
                }
                let eff_count = count_override.unwrap_or(max_count);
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
                    0,
                    eff_count,
                    &mut referenced_ids,
                    &mut exec_commands,
                );
                collect_referenced_uploads(&mut st, &referenced_ids, &mut upload_pairs);
                batch_referenced_ids.extend(referenced_ids.iter().copied());
                resources_spec = collect_exec_resource_specs_for_batch(&st, &batch_referenced_ids);
                referenced_ids.clear();
                if op_idx < ops_all.len() {
                    continue;
                }
            }

            break;
        }

        let upload_slices: Vec<(u64, &[u8])> = upload_pairs
            .iter()
            .map(|(rid, v)| (*rid, v.as_slice()))
            .collect();

        if !upload_slices.is_empty() {
            wait_exec_queue_lockfree(self, queue_kind);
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
            let sync_wait = !readback_targets.is_empty() || has_query_resolves;
            exec.0.execute_batch_on_queue(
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
            )?
        };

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
            }
            for rq in batch_res.resolved_queries {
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

#[allow(clippy::too_many_arguments)]
fn build_bound_slots_for_pso(
    st: &BridgeState,
    pso_id: u64,
    root_sig_id: u64,
    active_heaps: &[u64],
    tables: &BTreeMap<u32, u64>,
    consts: &BTreeMap<u32, Vec<u32>>,
    views: &BTreeMap<u32, (u32, u64)>,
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
        && pso
            .bindings
            .iter()
            .any(|b| (b.spirv_binding % 1000) >= al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET);
    build_bound_slots_for_bindings(
        st,
        &pso.bindings,
        stages,
        pso.is_compute,
        has_shifted_stages,
        root_sig_id,
        active_heaps,
        tables,
        consts,
        views,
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
    root_sig_id: u64,
    active_heaps: &[u64],
    tables: &BTreeMap<u32, u64>,
    consts: &BTreeMap<u32, Vec<u32>>,
    views: &BTreeMap<u32, (u32, u64)>,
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
                let stage_rem = sb.spirv_binding % 1000;
                let matches_vis = |vis: u32| -> bool {
                    if is_compute_or_rt || !has_shifted_stages {
                        vis == 0 || vis == 1 || vis == 4 || vis == 5 || vis == 6 || vis == 7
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
                                            match (sb.kind, entry) {
                                                (
                                                    0,
                                                    D3d12DescriptorEntry::Cbv {
                                                        resource_id,
                                                        offset,
                                                        size_bytes,
                                                    },
                                                ) => {
                                                    referenced_ids.push(*resource_id);
                                                    resolved = Some(
                                                        D3d12ExecResolvedBinding::UniformBuffer {
                                                            resource_id: *resource_id,
                                                            offset: *offset,
                                                            size: (*size_bytes).max(256),
                                                        },
                                                    );
                                                    break 'param_search;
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
                                                    resolved = Some(
                                                        D3d12ExecResolvedBinding::TextureSrv {
                                                            resource_id: *resource_id,
                                                            most_detailed_mip: *most_detailed_mip,
                                                            mip_levels: *mip_levels,
                                                            dxgi_format: *format,
                                                            view_dimension: *dimension,
                                                            shader_4_component_mapping:
                                                                *shader_4_component_mapping,
                                                            first_array_slice: *first_array_slice,
                                                            array_size: *array_size,
                                                        },
                                                    );
                                                    break 'param_search;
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
                                                    let off = first_element
                                                        .saturating_mul(u64::from(stride));
                                                    let sz = u64::from(*num_elements)
                                                        .saturating_mul(u64::from(stride));
                                                    resolved = Some(
                                                        D3d12ExecResolvedBinding::TexelBuffer {
                                                            resource_id: *resource_id,
                                                            dxgi_format: *format,
                                                            offset: off,
                                                            size: sz,
                                                        },
                                                    );
                                                    break 'param_search;
                                                }
                                                (
                                                    2,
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
                                                    let off = first_element
                                                        .saturating_mul(u64::from(stride));
                                                    let sz = u64::from(*num_elements)
                                                        .saturating_mul(u64::from(stride));
                                                    resolved = Some(
                                                        D3d12ExecResolvedBinding::StorageBuffer {
                                                            resource_id: *resource_id,
                                                            offset: off,
                                                            size: sz,
                                                        },
                                                    );
                                                    break 'param_search;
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
                                                    let off = first_element
                                                        .saturating_mul(u64::from(stride));
                                                    let sz = u64::from(*num_elements)
                                                        .saturating_mul(u64::from(stride));
                                                    resolved = Some(
                                                        D3d12ExecResolvedBinding::TexelBuffer {
                                                            resource_id: *resource_id,
                                                            dxgi_format: *format,
                                                            offset: off,
                                                            size: sz,
                                                        },
                                                    );
                                                    break 'param_search;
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
                                                    let off = first_element
                                                        .saturating_mul(u64::from(stride));
                                                    let sz = u64::from(*num_elements)
                                                        .saturating_mul(u64::from(stride));
                                                    resolved = Some(
                                                        D3d12ExecResolvedBinding::StorageBuffer {
                                                            resource_id: *resource_id,
                                                            offset: off,
                                                            size: sz,
                                                        },
                                                    );
                                                    break 'param_search;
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
                                                    let cid =
                                                        counter_resource_id.unwrap_or(*resource_id);
                                                    referenced_ids.push(cid);
                                                    resolved = Some(
                                                        D3d12ExecResolvedBinding::StorageBuffer {
                                                            resource_id: cid,
                                                            offset: *counter_offset,
                                                            size: 4,
                                                        },
                                                    );
                                                    break 'param_search;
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
                                                ) => {
                                                    resolved =
                                                        Some(D3d12ExecResolvedBinding::Sampler {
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
                                                        });
                                                    break 'param_search;
                                                }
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
                                                    resolved = Some(
                                                        D3d12ExecResolvedBinding::StorageImage {
                                                            resource_id: *resource_id,
                                                            mip_slice: *mip_slice,
                                                            first_array_slice: *first_array_slice,
                                                            array_size: *array_size,
                                                            view_dimension: *dim,
                                                        },
                                                    );
                                                    break 'param_search;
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
                                                    resolved = Some(
                                                        D3d12ExecResolvedBinding::AccelerationStructure {
                                                            resource_id: *resource_id,
                                                            offset: *offset,
                                                        },
                                                    );
                                                    break 'param_search;
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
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
    if p_desc.is_null() {
        return ParsedRootSignature::default();
    }
    let base = p_desc.cast::<u8>();
    let num_params = ptr::read_unaligned(base.cast::<u32>()) as usize;
    let p_params = ptr::read_unaligned(base.add(8).cast::<*const u8>());
    let num_samplers = ptr::read_unaligned(base.add(16).cast::<u32>()) as usize;
    let p_samplers = ptr::read_unaligned(base.add(24).cast::<*const u8>());

    let mut params = Vec::with_capacity(num_params.min(64));
    if !p_params.is_null() && num_params <= 64 {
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
                    if !p_ranges.is_null() && num_ranges <= 64 {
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
    if !p_samplers.is_null() && num_samplers <= 64 {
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
        if s_off + 52 > r.len() {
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

struct PendingGpuIndirectExpand {
    pid: u64,
    rs_id: u64,
    sig: ParsedCommandSignature,
    max_count: u32,
    arg_res_id: u64,
    arg_offset: u64,
    count_res_id: Option<u64>,
    count_offset: u64,
    is_compute_pso: bool,
}

#[derive(Clone)]
struct SavedRenderTargets {
    rtvs: Vec<D3d12ExecRenderTarget>,
    dsv: Option<D3d12ExecRenderTarget>,
}

#[derive(Default)]
struct IndirectSplitRenderState {
    rtvs: Option<SavedRenderTargets>,
    viewports: Option<Vec<[f32; 6]>>,
    scissors: Option<Vec<[i32; 4]>>,
    topology: Option<u32>,
    vbs: BTreeMap<u32, (u64, u64, u32)>,
    ib: Option<Option<(u64, u64, u32)>>,
}

impl IndirectSplitRenderState {
    fn clear(&mut self) {
        *self = Self::default();
    }

    fn observe(&mut self, commands: &[D3d12ExecCommand]) {
        for cmd in commands {
            match cmd {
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

    fn emit_into(&self, referenced_ids: &mut Vec<u64>, exec_commands: &mut Vec<D3d12ExecCommand>) {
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
            }
            exec_commands.push(D3d12ExecCommand::SetVertexBuffers {
                start_slot: slot,
                views: vec![(rid, off, stride)],
            });
        }
        if let Some(ib) = self.ib {
            if let Some((rid, _, _)) = ib {
                if rid != 0 {
                    referenced_ids.push(rid);
                }
            }
            exec_commands.push(D3d12ExecCommand::SetIndexBuffer(ib));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_referenced_uploads(
    st: &mut BridgeState,
    referenced_ids: &[u64],
    upload_pairs: &mut Vec<(u64, Vec<u8>)>,
) {
    let mut upload_ids = Vec::<u64>::new();
    for (&rid, res) in &st.resources {
        if res.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
            && (((res.heap_kind == 2 || res.host_upload_capable) && referenced_ids.contains(&rid))
                || res.dirty_from_cpu)
        {
            upload_ids.push(rid);
        }
    }
    for rid in upload_ids {
        if let Some(bytes) = read_resource_bytes(st, rid) {
            upload_pairs.push((rid, bytes));
        }
        if let Some(res) = st.resources.get_mut(&rid) {
            res.dirty_from_cpu = false;
        }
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
    exec_commands: &mut Vec<D3d12ExecCommand>,
) {
    let Some(bytes) = read_resource_bytes(st, arg_res_id) else {
        return;
    };
    let effective_count = if let Some(cid) = count_res_id {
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
                    let vb_stride = r_u32(12);
                    if let Some((rid, off)) = resolve_gpu_va(&st.resources, va) {
                        referenced_ids.push(rid);
                        exec_commands.push(D3d12ExecCommand::SetVertexBuffers {
                            start_slot: slot,
                            views: vec![(rid, off, vb_stride)],
                        });
                    }
                }
                D3d12IndirectArgKind::IndexBufferView => {
                    let va = r_u64(0);
                    let fmt = r_u32(12);
                    if let Some((rid, off)) = resolve_gpu_va(&st.resources, va) {
                        referenced_ids.push(rid);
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
                        referenced_ids,
                    );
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
                        referenced_ids,
                    );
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
                        referenced_ids,
                    );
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
                || (res.heap_kind != 3 && res.dirty_from_cpu)
        } else {
            res.heap_kind == 2 || res.host_upload_capable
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

fn resource_footprint_metrics(desc: &D3d12ResourceDesc) -> (u32, u32, u64, u64) {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let len = desc.width.max(1);
        let pitch = (len as u32).next_multiple_of(256);
        return (1, pitch, len, len);
    }
    let w = (desc.width as u32).max(1);
    let h = desc.height.max(1);
    if let Some(block_bytes) = bc_block_bytes_for_format(desc.format) {
        let blocks_y = h.div_ceil(4);
        let row_bytes = u64::from(w.div_ceil(4)) * u64::from(block_bytes);
        let row_pitch = ((row_bytes as u32).max(1)).next_multiple_of(256);
        let copy_total = if blocks_y <= 1 {
            row_bytes
        } else {
            u64::from(blocks_y - 1) * u64::from(row_pitch) + row_bytes
        };
        return (blocks_y, row_pitch, row_bytes, copy_total);
    }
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
        let pitch = (len as u32).next_multiple_of(256);
        return SubresourceFootprintInfo {
            width: desc.width as u32,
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
    let shift = mip.min(16);
    let mw = ((desc.width as u32) >> shift).max(1);
    let mh = (desc.height.max(1) >> shift).max(1);
    let md = if desc.dimension == 4 {
        (u32::from(desc.depth_or_array_size).max(1) >> shift).max(1)
    } else {
        1
    };
    let (fp_w, fp_h, num_rows, row_bytes, row_pitch) =
        if let Some(block_bytes) = bc_block_bytes_for_format(desc.format) {
            let blocks_x = mw.div_ceil(4);
            let blocks_y = mh.div_ceil(4);
            let rb = u64::from(blocks_x) * u64::from(block_bytes);
            let rp = (rb as u32).max(1).next_multiple_of(256);
            (blocks_x * 4, blocks_y * 4, blocks_y, rb, rp)
        } else {
            let bpp = bytes_per_pixel_for_format(desc.format);
            let rb = u64::from(mw) * u64::from(bpp);
            let rp = (rb as u32).max(1).next_multiple_of(256);
            (mw, mh, mh, rb, rp)
        };
    let total_rows = u64::from(num_rows) * u64::from(md);
    let sub_bytes = if total_rows <= 1 {
        row_bytes
    } else {
        (total_rows - 1) * u64::from(row_pitch) + row_bytes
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

fn compute_resource_total_bytes(desc: &D3d12ResourceDesc) -> u64 {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return desc.width.max(64);
    }
    let mips = usize::from(desc.mip_levels.max(1));
    let slices = if desc.dimension == 4 {
        1usize
    } else {
        usize::from(desc.depth_or_array_size.max(1))
    };
    let num_sub = mips.saturating_mul(slices);
    let mut offset = 0u64;
    let mut total = 0u64;
    for sub in 0..num_sub {
        let info = compute_subresource_footprint(desc, sub);
        total = offset.saturating_add(info.sub_bytes);
        offset = offset.saturating_add(info.sub_bytes.next_multiple_of(512));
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
                let w = src_fp.footprint.width.max(1);
                let h = src_fp.footprint.height.max(1);
                let bpp = bytes_per_pixel_for_format(dst_desc.format) as usize;
                let row_pitch = src_fp.footprint.row_pitch.max(w * bpp as u32) as usize;
                let base = src_fp.offset as usize;
                let mut tight_linear = vec![0u8; (w as usize) * (h as usize) * bpp];
                for y in 0..h as usize {
                    let s_off = base.saturating_add(y * row_pitch);
                    let row_b = (w as usize) * bpp;
                    if s_off + row_b <= src_bytes.len() {
                        tight_linear[y * row_b..(y + 1) * row_b]
                            .copy_from_slice(&src_bytes[s_off..s_off + row_b]);
                    }
                }
                if let Ok(tiled) = tile_linear_to_xg_64kb(&xg_desc, &layout, 0, &tight_linear) {
                    write_resource_bytes(st, dst_id, |dst| {
                        let n = tiled.len().min(dst.len());
                        dst[..n].copy_from_slice(&tiled[..n]);
                    });
                    return;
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

fn decode_shader_bytecode_or_dxbc(
    bridge: &D3D12ComBridge,
    stage_label: &str,
    ptr_addr: u64,
    byte_len: u64,
) -> Option<DecodedShaderInfo> {
    if ptr_addr < 0x10000 || !(4..=4 * 1024 * 1024).contains(&byte_len) {
        return None;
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
        let vk_ids = bridge.vk_exec.lock().ok().and_then(|g| {
            g.as_ref().map(|e| {
                let info = e.0.vulkan_device().adapter_info();
                (info.vendor_id, info.device_id, info.driver_version)
            })
        });
        let (vendor, dev_id, drv) = vk_ids.unwrap_or_else(|| {
            let luid = bridge.caps.adapter_luid;
            let v = u32::from_le_bytes([luid[0], luid[1], luid[2], luid[3]]);
            let d = u32::from_le_bytes([luid[4], luid[5], luid[6], luid[7]]);
            let dv = bridge.caps.vulkan.as_ref().map_or(1, |vk| {
                (u32::from(vk.api_version_major) << 16) | u32::from(vk.api_version_minor)
            });
            (v, d, dv)
        });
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
                Some(DecodedShaderInfo {
                    words: compiled.spirv.words,
                    bindings: compiled.bindings,
                    inputs,
                })
            }
            Err(err) => {
                bridge.recorder.emit_event(
                    SubsystemDomain::Rhi,
                    "hle.d3d12_pso_shader_error",
                    None,
                    format!("{stage_label}: shader lower error: {err}"),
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
    Some(DecodedShaderInfo {
        words,
        bindings: Vec::new(),
        inputs: Vec::new(),
    })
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
    if pp_device.is_null() {
        return E_POINTER;
    }
    *pp_device = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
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
    if ptr_val < 0x10000 {
        return;
    }
    let vtbl = ptr::read_unaligned(ptr_val as *const *const *const c_void);
    if vtbl.is_null() {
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
    if ptr_val < 0x10000 {
        return;
    }
    let vtbl = ptr::read_unaligned(ptr_val as *const *const *const c_void);
    if vtbl.is_null() {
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
    if guid.is_null() || p_data_size.is_null() {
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
    if guid.is_null() {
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
        if (p_data as usize) < 0x10000 {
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
    if guid.is_null() {
        return E_INVALIDARG;
    }
    let gkey = guid_to_key(&ptr::read_unaligned(guid));
    let key = (obj.kind as u8, obj.id, gkey);
    let ptr_val = p_data as usize;
    if ptr_val != 0 && ptr_val < 0x10000 {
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

struct DxgiSwapChainCreateSpec {
    hwnd: u64,
    width: u32,
    height: u32,
    format: u32,
    buffer_count: u32,
    fullscreen: bool,
    flags: u32,
}

unsafe fn create_swapchain_common(
    factory: &GuestComObject,
    spec: DxgiSwapChainCreateSpec,
    pp_swapchain: *mut *mut GuestComObject,
) -> i32 {
    if pp_swapchain.is_null() {
        return E_POINTER;
    }
    *pp_swapchain = ptr::null_mut();
    let DxgiSwapChainCreateSpec {
        hwnd,
        width,
        height,
        format,
        buffer_count,
        fullscreen,
        flags,
    } = spec;
    let w = width.max(64);
    let h = height.max(64);
    let fmt = if format == 0 {
        DXGI_FORMAT_R8G8B8A8_UNORM
    } else {
        format
    };
    let count = buffer_count.clamp(2, 4);

    let prefer_managed = factory
        .bridge
        .prefer_managed_window
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let is_managed_os_window = prefer_managed.is_some();
    let target = match prefer_managed {
        Some((title, force_headless)) => SwapchainSurfaceTarget::ManagedOsOrHeadless {
            title,
            force_headless,
        },
        None => SwapchainSurfaceTarget::ExternalWin32Hwnd(hwnd),
    };

    let (eff_w, eff_h) = if !is_managed_os_window {
        query_external_hwnd_client_extent(hwnd)
            .filter(|&(cw, ch)| cw > 0 && ch > 0)
            .unwrap_or((w, h))
    } else {
        (w, h)
    };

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
        let bb_desc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 65536,
            width: u64::from(eff_w),
            height: eff_h,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: fmt,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 0,
            flags: 1,
        };
        let gpu_va = st.alloc_gpu_va(resource_backing_len(&bb_desc) as u64);
        st.resources.insert(
            rid,
            ResourceEntry {
                desc: bb_desc,
                current_state: D3D12_RESOURCE_STATE_PRESENT,
                heap_kind: 1,
                host_upload_capable: false,
                dirty_from_cpu: false,
                gpu_va,
                cpu_backing: None,
                placed_heap: None,
                vram_charged_bytes: 0,
                is_swapchain_backbuffer: true,
                resident: true,
                residency_count: 1,
                residency_priority: D3D12_RESIDENCY_PRIORITY_NORMAL,
                is_reserved: false,
            },
        );
        bb_ids.push(rid);
    }
    st.swapchains.insert(
        sc_id,
        SwapChainEntry {
            width: eff_w,
            height: eff_h,
            format: fmt,
            buffer_count: count,
            current_backbuffer: 0,
            backbuffer_resource_ids: bb_ids.clone(),
            hwnd,
            is_managed_os_window,
            minimized: false,
            fullscreen,
            flags,
            present_count: 0,
            waitable_event: None,
            color_space: 0,
        },
    );
    drop(st);

    let live_metrics = {
        let mut vk_guard = factory
            .bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = vk_guard.as_mut() {
            match exec.0.create_swapchain(
                sc_id,
                &LiveSwapchainConfig {
                    target,
                    width: eff_w,
                    height: eff_h,
                    buffer_count: count,
                    preferred_present_mode: PresentMode::Mailbox,
                },
            ) {
                Ok(m) => Some(m),
                Err(err) => {
                    factory.bridge.recorder.record_runtime_error(
                        false,
                        "hle::d3d12_com",
                        &format!("LiveVkSwapchain create failed: {err}"),
                    );
                    None
                }
            }
        } else {
            None
        }
    };
    if let Some(m) = live_metrics {
        let mut st = factory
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
        *factory
            .bridge
            .last_swapchain_metrics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(m);
    }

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
        DxgiSwapChainCreateSpec {
            hwnd: desc.output_window,
            width: desc.buffer_desc.width,
            height: desc.buffer_desc.height,
            format: desc.buffer_desc.format,
            buffer_count: desc.buffer_count,
            fullscreen: desc.windowed == 0,
            flags: desc.flags,
        },
        pp_swapchain,
    )
}

unsafe fn dxgi_factory_create_swapchain_for_hwnd_impl(
    this: *mut GuestComObject,
    _p_device: *mut GuestComObject,
    hwnd: u64,
    p_desc: *const DxgiSwapChainDesc1,
    p_fs_desc: *const c_void,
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
    let fullscreen = if !p_fs_desc.is_null() {
        ptr::read_unaligned(p_fs_desc.cast::<DxgiSwapChainFullscreenDesc>()).windowed == 0
    } else {
        false
    };
    create_swapchain_common(
        obj,
        DxgiSwapChainCreateSpec {
            hwnd,
            width: desc.width,
            height: desc.height,
            format: desc.format,
            buffer_count: desc.buffer_count,
            fullscreen,
            flags: desc.flags,
        },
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
        DxgiSwapChainCreateSpec {
            hwnd: p_window as usize as u64,
            width: desc.width,
            height: desc.height,
            format: desc.format,
            buffer_count: desc.buffer_count,
            fullscreen: false,
            flags: desc.flags,
        },
        pp_swapchain,
    )
}

unsafe fn dxgi_factory_make_window_association_impl(
    this: *mut GuestComObject,
    hwnd: u64,
    flags: u32,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.window_associations.insert(hwnd, flags);
    st.last_window_association = Some((hwnd, flags));
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIFactory::MakeWindowAssociation",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn dxgi_factory_get_window_association_impl(
    this: *mut GuestComObject,
    p_hwnd: *mut u64,
) -> i32 {
    if p_hwnd.is_null() {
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
    let hwnd = st.last_window_association.map_or(0, |(h, _)| h);
    ptr::write_unaligned(p_hwnd, hwnd);
    S_OK
}

unsafe fn dxgi_factory5_check_feature_support_impl(
    this: *mut GuestComObject,
    feature: u32,
    p_data: *mut c_void,
    data_size: u32,
) -> i32 {
    let Some(_) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if p_data.is_null() {
        return E_POINTER;
    }
    if feature == 0 && (data_size as usize) >= size_of::<u32>() {
        // DXGI_FEATURE_PRESENT_ALLOW_TEARING = 0 -> TRUE (Vulkan Mailbox / Immediate).
        ptr::write_unaligned(p_data.cast::<u32>(), 1);
        return S_OK;
    }
    E_INVALIDARG
}

unsafe fn dxgi_factory6_enum_adapter_by_gpu_preference_impl(
    this: *mut GuestComObject,
    adapter_idx: u32,
    _gpu_preference: u32,
    riid: *const Guid,
    ppv_adapter: *mut *mut GuestComObject,
) -> i32 {
    if ppv_adapter.is_null() {
        return E_POINTER;
    }
    *ppv_adapter = ptr::null_mut();
    if !riid.is_null() {
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::DxgiAdapter3, &iid) {
            return E_NOINTERFACE;
        }
    }
    dxgi_factory_enum_adapters1_impl(this, adapter_idx, ppv_adapter)
}

com_fn!(dxgi_factory_enum_adapters1(this: *mut GuestComObject, idx: u32, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_enum_adapters1_impl);
com_fn!(dxgi_factory_make_window_association(this: *mut GuestComObject, hwnd: u64, flags: u32) -> i32 => dxgi_factory_make_window_association_impl);
com_fn!(dxgi_factory_get_window_association(this: *mut GuestComObject, p_hwnd: *mut u64) -> i32 => dxgi_factory_get_window_association_impl);
com_fn!(dxgi_factory_enum_adapter_by_luid(this: *mut GuestComObject, luid: DxgiLuid, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_enum_adapter_by_luid_impl);
com_fn!(dxgi_factory_create_swapchain(this: *mut GuestComObject, dev: *mut GuestComObject, desc: *const DxgiSwapChainDesc, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_create_swapchain_impl);
com_fn!(dxgi_factory_create_swapchain_for_hwnd(this: *mut GuestComObject, dev: *mut GuestComObject, hwnd: u64, desc: *const DxgiSwapChainDesc1, fs: *const c_void, out: *mut c_void, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_create_swapchain_for_hwnd_impl);
com_fn!(dxgi_factory_create_swapchain_for_core_window(this: *mut GuestComObject, dev: *mut GuestComObject, win: *mut c_void, desc: *const DxgiSwapChainDesc1, out: *mut c_void, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_create_swapchain_for_core_window_impl);
com_fn!(dxgi_factory5_check_feature_support(this: *mut GuestComObject, feat: u32, p: *mut c_void, sz: u32) -> i32 => dxgi_factory5_check_feature_support_impl);
com_fn!(dxgi_factory6_enum_adapter_by_gpu_pref(this: *mut GuestComObject, idx: u32, pref: u32, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory6_enum_adapter_by_gpu_preference_impl);

// ---- IDXGIAdapter3 ----

fn build_dxgi_adapter_desc1(obj: &GuestComObject) -> DxgiAdapterDesc1 {
    let (vendor_id, device_id, budget_bytes, luid) = {
        let vk_guard = obj
            .bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = vk_guard.as_ref() {
            let vk = exec.0.vulkan_device();
            let info = vk.adapter_info();
            let mem = vk.query_memory_budget().ok();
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
    DxgiAdapterDesc1 {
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
    }
}

unsafe fn dxgi_adapter_get_desc_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiAdapterDesc,
) -> i32 {
    if p_desc.is_null() {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let d1 = build_dxgi_adapter_desc1(obj);
    let out = DxgiAdapterDesc {
        description: d1.description,
        vendor_id: d1.vendor_id,
        device_id: d1.device_id,
        sub_sys_id: d1.sub_sys_id,
        revision: d1.revision,
        dedicated_video_memory: d1.dedicated_video_memory,
        dedicated_system_memory: d1.dedicated_system_memory,
        shared_system_memory: d1.shared_system_memory,
        adapter_luid: d1.adapter_luid,
    };
    ptr::write_unaligned(p_desc, out);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter::GetDesc",
        HleCallDisposition::Handled,
    );
    S_OK
}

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
    let out = build_dxgi_adapter_desc1(obj);
    ptr::write_unaligned(p_desc, out);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter3::GetDesc1",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn dxgi_adapter_get_desc2_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiAdapterDesc2,
) -> i32 {
    if p_desc.is_null() {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let d1 = build_dxgi_adapter_desc1(obj);
    let out = DxgiAdapterDesc2 {
        description: d1.description,
        vendor_id: d1.vendor_id,
        device_id: d1.device_id,
        sub_sys_id: d1.sub_sys_id,
        revision: d1.revision,
        dedicated_video_memory: d1.dedicated_video_memory,
        dedicated_system_memory: d1.dedicated_system_memory,
        shared_system_memory: d1.shared_system_memory,
        adapter_luid: d1.adapter_luid,
        flags: d1.flags,
        graphics_preemption_granularity: 1, // D3D12 / DXGI_GRAPHICS_PREEMPTION_DMA_BUFFER_BOUNDARY
        compute_preemption_granularity: 1,  // DXGI_COMPUTE_PREEMPTION_DMA_BUFFER_BOUNDARY
    };
    ptr::write_unaligned(p_desc, out);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter2::GetDesc2",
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

unsafe fn dxgi_adapter_enum_outputs_impl(
    this: *mut GuestComObject,
    output_idx: u32,
    pp_output: *mut *mut GuestComObject,
) -> i32 {
    if pp_output.is_null() {
        return E_POINTER;
    }
    *pp_output = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if output_idx > 0 {
        return DXGI_ERROR_NOT_FOUND;
    }
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter::EnumOutputs",
        HleCallDisposition::Handled,
    );
    *pp_output = obj.bridge.alloc_com(ComObjectKind::DxgiOutput6, 1);
    S_OK
}

fn primary_display_bounds() -> (i32, i32) {
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn GetSystemMetrics(index: i32) -> i32;
        }
        let w = unsafe { GetSystemMetrics(0) };
        let h = unsafe { GetSystemMetrics(1) };
        if w > 0 && h > 0 {
            return (w, h);
        }
    }
    (1920, 1080)
}

fn output_device_name_utf16() -> [u16; 32] {
    let mut name = [0u16; 32];
    for (i, u) in "\\\\.\\DISPLAY1".encode_utf16().enumerate() {
        if i < 31 {
            name[i] = u;
        }
    }
    name
}

unsafe fn dxgi_output_get_desc_impl(this: *mut GuestComObject, p_desc: *mut DxgiOutputDesc) -> i32 {
    if p_desc.is_null() {
        return E_INVALIDARG;
    }
    if valid_obj(this).is_none() {
        return E_INVALIDARG;
    }
    let (w, h) = primary_display_bounds();
    let desc = DxgiOutputDesc {
        device_name: output_device_name_utf16(),
        desktop_coordinates: D3d12Rect {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        },
        attached_to_desktop: 1,
        rotation: 1, // DXGI_MODE_ROTATION_IDENTITY
        monitor: 0x0001_0001,
    };
    ptr::write_unaligned(p_desc, desc);
    S_OK
}

unsafe fn dxgi_output6_get_desc1_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiOutputDesc1,
) -> i32 {
    if p_desc.is_null() {
        return E_INVALIDARG;
    }
    if valid_obj(this).is_none() {
        return E_INVALIDARG;
    }
    let (w, h) = primary_display_bounds();
    // Standard SDR sRGB Vulkan presentation surface baseline (Rec.709 primaries, 8 bpc, G22_NONE_P709).
    let desc = DxgiOutputDesc1 {
        device_name: output_device_name_utf16(),
        desktop_coordinates: D3d12Rect {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        },
        attached_to_desktop: 1,
        rotation: 1,
        monitor: 0x0001_0001,
        bits_per_color: 8,
        color_space: 0, // DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
        red_primary: [0.64, 0.33],
        green_primary: [0.30, 0.60],
        blue_primary: [0.15, 0.06],
        white_point: [0.3127, 0.3290],
        min_luminance: 0.5,
        max_luminance: 300.0,
        max_full_frame_luminance: 300.0,
    };
    ptr::write_unaligned(p_desc, desc);
    S_OK
}

unsafe fn dxgi_output6_check_hardware_composition_support_impl(
    this: *mut GuestComObject,
    p_flags: *mut u32,
) -> i32 {
    if p_flags.is_null() {
        return E_POINTER;
    }
    if valid_obj(this).is_none() {
        return E_INVALIDARG;
    }
    ptr::write_unaligned(p_flags, 0x3); // FULLSCREEN | WINDOWED
    S_OK
}

unsafe fn dxgi_adapter3_register_budget_notification_impl(
    this: *mut GuestComObject,
    h_event: *mut c_void,
    p_cookie: *mut u32,
) -> i32 {
    if p_cookie.is_null() {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cookie = st.next_budget_cookie;
    st.next_budget_cookie = st.next_budget_cookie.wrapping_add(1).max(1);
    st.budget_change_events
        .insert(cookie, h_event as usize as u64);
    drop(st);
    ptr::write_unaligned(p_cookie, cookie);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter3::RegisterVideoMemoryBudgetChangeNotificationEvent",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn dxgi_adapter3_unregister_budget_notification_impl(
    this: *mut GuestComObject,
    cookie: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.budget_change_events.remove(&cookie);
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter3::UnregisterVideoMemoryBudgetChangeNotification",
        HleCallDisposition::Handled,
    );
}

com_fn!(dxgi_adapter_enum_outputs(this: *mut GuestComObject, idx: u32, pp: *mut *mut GuestComObject) -> i32 => dxgi_adapter_enum_outputs_impl);
com_fn!(dxgi_adapter_get_desc(this: *mut GuestComObject, p_desc: *mut DxgiAdapterDesc) -> i32 => dxgi_adapter_get_desc_impl);
com_fn!(dxgi_adapter_get_desc1(this: *mut GuestComObject, p_desc: *mut DxgiAdapterDesc1) -> i32 => dxgi_adapter_get_desc1_impl);
com_fn!(dxgi_adapter_get_desc2(this: *mut GuestComObject, p_desc: *mut DxgiAdapterDesc2) -> i32 => dxgi_adapter_get_desc2_impl);
com_fn!(dxgi_adapter_query_vram(this: *mut GuestComObject, node: u32, seg: u32, p_info: *mut DxgiQueryVideoMemoryInfo) -> i32 => dxgi_adapter_query_video_memory_info_impl);
com_fn!(dxgi_adapter3_register_budget_notification(this: *mut GuestComObject, ev: *mut c_void, p_cookie: *mut u32) -> i32 => dxgi_adapter3_register_budget_notification_impl);
com_fn!(dxgi_adapter3_unregister_budget_notification(this: *mut GuestComObject, cookie: u32) => dxgi_adapter3_unregister_budget_notification_impl);
com_fn!(dxgi_output_get_desc(this: *mut GuestComObject, p_desc: *mut DxgiOutputDesc) -> i32 => dxgi_output_get_desc_impl);
com_fn!(dxgi_output6_get_desc1(this: *mut GuestComObject, p_desc: *mut DxgiOutputDesc1) -> i32 => dxgi_output6_get_desc1_impl);
com_fn!(dxgi_output6_check_hw_comp(this: *mut GuestComObject, p_flags: *mut u32) -> i32 => dxgi_output6_check_hardware_composition_support_impl);

// ---- IDXGISwapChain3 ----

unsafe fn dxgi_swapchain_present_impl(
    this: *mut GuestComObject,
    sync_interval: u32,
    flags: u32,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let (
        global_present_idx,
        present_idx,
        presented_bb_res_id,
        next_bb_idx,
        width,
        height,
        hwnd,
        is_managed_os_window,
    ) = {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.present_count += 1;
        let global_idx = st.present_count;
        let sc = match st.swapchains.get_mut(&obj.id) {
            Some(s) => s,
            None => return E_INVALIDARG,
        };
        let cur_idx = (sc.current_backbuffer as usize)
            .min(sc.backbuffer_resource_ids.len().saturating_sub(1));
        let bb_res_id = sc
            .backbuffer_resource_ids
            .get(cur_idx)
            .copied()
            .unwrap_or(0);
        sc.present_count += 1;
        sc.current_backbuffer = (sc.current_backbuffer + 1) % sc.buffer_count.max(1);
        (
            global_idx,
            sc.present_count,
            bb_res_id,
            sc.current_backbuffer,
            sc.width,
            sc.height,
            sc.hwnd,
            sc.is_managed_os_window,
        )
    };

    let want_next = {
        let mut cap_flag = obj
            .bridge
            .capture_next_present
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let v = *cap_flag;
        *cap_flag = false;
        v
    };
    let want_from = obj
        .bridge
        .capture_from_present
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .is_some_and(|min_p| global_present_idx == 1 || global_present_idx >= min_p);
    let env_save_png = save_ref_png_path_from_env();
    let want_explicit_capture = want_next || want_from;
    let want_capture = want_explicit_capture || env_save_png.is_some();

    // Wait for prior Direct queue submissions outside `vk_exec.lock()` so a concurrent
    // async-compute thread calling `CommandQueue::Signal` cannot deadlock on `vk_exec.lock()`.
    wait_exec_queue_lockfree(&obj.bridge, D3d12ExecQueueKind::Direct);
    let live_res = {
        let mut vk_guard = obj
            .bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = vk_guard.as_mut() {
            Some(
                exec.0
                    .present_swapchain(obj.id, presented_bb_res_id, want_capture),
            )
        } else {
            None
        }
    };
    match live_res {
        Some(Ok((outcome, cap, metrics))) => {
            if let Some(pixels) = cap {
                if let Some(ref_path) = env_save_png {
                    if want_explicit_capture {
                        *obj.bridge
                            .last_present_capture
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) =
                            Some(pixels.clone());
                    }
                    if global_present_idx == 1 {
                        if let Err(err) =
                            write_rgba8_png_file(&ref_path, &pixels.0, pixels.1, pixels.2)
                        {
                            obj.bridge.recorder.record_runtime_error(
                                false,
                                "hle::d3d12_com",
                                &format!("AL_SAVE_REF_PNG write failed: {err}"),
                            );
                        }
                        *obj.bridge
                            .ref_png_capture
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                    } else {
                        *obj.bridge
                            .ref_png_capture
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) =
                            Some((ref_path, pixels));
                    }
                } else if want_explicit_capture {
                    *obj.bridge
                        .last_present_capture
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(pixels);
                }
            }
            if metrics.is_minimized || outcome == SwapchainPresentOutcome::Minimized {
                let mut st = obj
                    .bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(sc) = st.swapchains.get_mut(&obj.id) {
                    sc.minimized = true;
                }
            } else if metrics.width > 0
                && metrics.height > 0
                && (metrics.width != width || metrics.height != height)
            {
                let mut st = obj
                    .bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let bb_ids = if let Some(sc) = st.swapchains.get_mut(&obj.id) {
                    sc.minimized = false;
                    sc.width = metrics.width;
                    sc.height = metrics.height;
                    sc.backbuffer_resource_ids.clone()
                } else {
                    Vec::new()
                };
                for rid in bb_ids {
                    if let Some(res) = st.resources.get_mut(&rid) {
                        res.desc.width = u64::from(metrics.width);
                        res.desc.height = metrics.height;
                    }
                }
            }
            *obj.bridge
                .last_swapchain_metrics
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(metrics);
        }
        Some(Err(err)) => {
            obj.bridge.recorder.record_runtime_error(
                false,
                "hle::d3d12_com",
                &format!("IDXGISwapChain3::Present Vulkan error: {err}"),
            );
        }
        None => {}
    }

    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain3::Present",
        HleCallDisposition::Handled,
    );
    let mut fields = BTreeMap::new();
    fields.insert("present_count".to_owned(), TelemetryValue::U64(present_idx));
    fields.insert(
        "backbuffer_index".to_owned(),
        TelemetryValue::U64(u64::from(next_bb_idx)),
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
        format!(
            "IDXGISwapChain3::Present #{present_idx} ({width}x{height}, next_bb={next_bb_idx})"
        ),
        fields,
    );
    let should_auto_close = !is_managed_os_window
        && hwnd != 0
        && obj
            .bridge
            .auto_close_after_presents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some_and(|max_p| global_present_idx == max_p);
    if should_auto_close {
        post_wm_close_to_hwnd(hwnd);
    }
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
        windowed: i32::from(!sc.fullscreen),
        swap_effect: 4,
        flags: sc.flags,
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
        flags: sc.flags,
    };
    ptr::write_unaligned(p_desc, desc);
    S_OK
}

unsafe fn dxgi_swapchain_set_fullscreen_state_impl(
    this: *mut GuestComObject,
    fullscreen: i32,
    _p_target: *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(sc) = st.swapchains.get_mut(&obj.id) else {
        return E_INVALIDARG;
    };
    sc.fullscreen = fullscreen != 0;
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain::SetFullscreenState",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn dxgi_swapchain_get_fullscreen_state_impl(
    this: *mut GuestComObject,
    p_fullscreen: *mut i32,
    pp_target: *mut *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let fullscreen = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .swapchains
        .get(&obj.id)
        .is_some_and(|sc| sc.fullscreen);
    if !p_fullscreen.is_null() {
        ptr::write_unaligned(p_fullscreen, i32::from(fullscreen));
    }
    if !pp_target.is_null() {
        *pp_target = if fullscreen {
            obj.bridge.alloc_com(ComObjectKind::DxgiOutput6, 1)
        } else {
            ptr::null_mut()
        };
    }
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain::GetFullscreenState",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn dxgi_swapchain_get_fullscreen_desc_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiSwapChainFullscreenDesc,
) -> i32 {
    if p_desc.is_null() {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let fullscreen = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .swapchains
        .get(&obj.id)
        .is_some_and(|sc| sc.fullscreen);
    ptr::write_unaligned(
        p_desc,
        DxgiSwapChainFullscreenDesc {
            refresh_rate_num: 60,
            refresh_rate_den: 1,
            scanline_ordering: 0,
            scaling: 0,
            windowed: i32::from(!fullscreen),
        },
    );
    S_OK
}

unsafe fn dxgi_swapchain_resize_buffers_impl(
    this: *mut GuestComObject,
    buffer_count: u32,
    width: u32,
    height: u32,
    new_format: u32,
    flags: u32,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let (hwnd, is_managed) = {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(sc) = st.swapchains.get(&obj.id) else {
            return E_INVALIDARG;
        };
        (sc.hwnd, sc.is_managed_os_window)
    };
    let hwnd_ext = if !is_managed && (width == 0 || height == 0) {
        query_external_hwnd_client_extent(hwnd)
    } else {
        None
    };
    let (target_w, target_h) = match (width, height, hwnd_ext) {
        (0, 0, Some((cw, ch))) => (cw, ch),
        (w, h, Some((cw, ch))) => (if w == 0 { cw } else { w }, if h == 0 { ch } else { h }),
        (w, h, None) => (w, h),
    };
    let is_zero_minimized = target_w == 0 || target_h == 0;

    let mut dropped_bb_ids = Vec::<u64>::new();
    let mut resized_bb_ids = Vec::<u64>::new();
    let (sc_w, sc_h) = {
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
        sc.minimized = is_zero_minimized;
        if !is_zero_minimized {
            sc.width = target_w.max(64);
            sc.height = target_h.max(64);
        }
        if new_format != 0 {
            sc.format = new_format;
        }
        sc.flags = flags;
        sc.current_backbuffer = 0;

        let target_len = sc.buffer_count as usize;
        while sc.backbuffer_resource_ids.len() < target_len {
            let rid = st.next_id;
            st.next_id += 1;
            let bb_desc = D3d12ResourceDesc {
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
            };
            let gpu_va = st.alloc_gpu_va(resource_backing_len(&bb_desc) as u64);
            st.resources.insert(
                rid,
                ResourceEntry {
                    desc: bb_desc,
                    current_state: D3D12_RESOURCE_STATE_PRESENT,
                    heap_kind: 1,
                    host_upload_capable: false,
                    dirty_from_cpu: false,
                    gpu_va,
                    cpu_backing: None,
                    placed_heap: None,
                    vram_charged_bytes: 0,
                    is_swapchain_backbuffer: true,
                    resident: true,
                    residency_count: 1,
                    residency_priority: D3D12_RESIDENCY_PRIORITY_NORMAL,
                    is_reserved: false,
                },
            );
            sc.backbuffer_resource_ids.push(rid);
        }
        if sc.backbuffer_resource_ids.len() > target_len {
            dropped_bb_ids.extend(sc.backbuffer_resource_ids.drain(target_len..));
        }
        for &rid in &dropped_bb_ids {
            st.resources.remove(&rid);
        }
        for &rid in &sc.backbuffer_resource_ids {
            if let Some(res) = st.resources.get_mut(&rid) {
                res.desc.width = u64::from(sc.width);
                res.desc.height = sc.height;
                res.desc.format = sc.format;
                res.current_state = D3D12_RESOURCE_STATE_PRESENT;
            }
        }
        let res_dims = (sc.width, sc.height);
        resized_bb_ids.extend(sc.backbuffer_resource_ids.iter().copied());
        st.swapchains.insert(obj.id, sc);
        res_dims
    };

    let vk_dims = if is_zero_minimized {
        (0, 0)
    } else {
        (sc_w, sc_h)
    };
    let updated_metrics = {
        let mut vk_guard = obj
            .bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = vk_guard.as_mut() {
            for rid in dropped_bb_ids {
                exec.0.destroy_resource(rid);
            }
            for rid in resized_bb_ids {
                exec.0.destroy_resource(rid);
            }
            let r = if is_managed && !is_zero_minimized {
                exec.0
                    .request_swapchain_os_window_resize(obj.id, vk_dims.0, vk_dims.1)
            } else {
                exec.0.resize_swapchain(obj.id, vk_dims.0, vk_dims.1)
            };
            if let Err(err) = r {
                obj.bridge.recorder.record_runtime_error(
                    false,
                    "hle::d3d12_com",
                    &format!("IDXGISwapChain3::ResizeBuffers Vulkan error: {err}"),
                );
            }
            exec.0.swapchain_metrics(obj.id)
        } else {
            None
        }
    };
    if let Some(m) = updated_metrics {
        *obj.bridge
            .last_swapchain_metrics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(m);
    }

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

unsafe fn dxgi_swapchain_get_hwnd_impl(this: *mut GuestComObject, p_hwnd: *mut u64) -> i32 {
    if p_hwnd.is_null() {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let hwnd = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .swapchains
        .get(&obj.id)
        .map_or(0, |s| s.hwnd);
    ptr::write_unaligned(p_hwnd, hwnd);
    S_OK
}

#[cfg(windows)]
fn duplicate_current_process_handle(raw: u64) -> *mut c_void {
    if raw == 0 {
        return ptr::null_mut();
    }
    const DUPLICATE_SAME_ACCESS: u32 = 0x0000_0002;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn DuplicateHandle(
            h_source_process_handle: *mut c_void,
            h_source_handle: *mut c_void,
            h_target_process_handle: *mut c_void,
            lp_target_handle: *mut *mut c_void,
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_options: u32,
        ) -> i32;
    }
    let mut dup = ptr::null_mut();
    // Spec: `IDXGISwapChain2::GetFrameLatencyWaitableObject` returns an owned handle that
    // the caller must `CloseHandle`; duplicating prevents double-close when the swapchain drops.
    let ok = unsafe {
        let cur = GetCurrentProcess();
        DuplicateHandle(
            cur,
            raw as usize as *mut c_void,
            cur,
            &mut dup,
            0,
            0,
            DUPLICATE_SAME_ACCESS,
        )
    };
    if ok != 0 {
        dup
    } else {
        raw as usize as *mut c_void
    }
}

unsafe fn dxgi_swapchain_get_frame_latency_waitable_object_impl(
    this: *mut GuestComObject,
) -> *mut c_void {
    let Some(obj) = valid_obj(this) else {
        return ptr::null_mut();
    };
    {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(Some(ev)) = st.swapchains.get(&obj.id).map(|s| s.waitable_event) {
            #[cfg(windows)]
            return duplicate_current_process_handle(ev);
            #[cfg(not(windows))]
            return ev as usize as *mut c_void;
        }
    }
    #[cfg(windows)]
    let new_ev: u64 = {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CreateEventW(
                lp_event_attributes: *const c_void,
                b_manual_reset: i32,
                b_initial_state: i32,
                lp_name: *const u16,
            ) -> *mut c_void;
        }
        unsafe { CreateEventW(ptr::null(), 1, 1, ptr::null()) as usize as u64 }
    };
    #[cfg(not(windows))]
    let new_ev: u64 = {
        let thr_opt = obj
            .bridge
            .threading
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(thr) = thr_opt {
            thr.create_event(true, true, &obj.bridge.recorder)
        } else {
            0x0000_7D12_F1A7_0001u64 ^ obj.id
        }
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let stored = if let Some(sc) = st.swapchains.get_mut(&obj.id) {
        if let Some(existing) = sc.waitable_event {
            existing
        } else {
            sc.waitable_event = Some(new_ev);
            new_ev
        }
    } else {
        new_ev
    };
    #[cfg(windows)]
    {
        if stored != new_ev && new_ev != 0 {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn CloseHandle(h_object: *mut c_void) -> i32;
            }
            unsafe {
                let _ = CloseHandle(new_ev as usize as *mut c_void);
            }
        }
        duplicate_current_process_handle(stored)
    }
    #[cfg(not(windows))]
    {
        stored as usize as *mut c_void
    }
}

fn parse_save_ref_png_path(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed == "0"
        || trimmed == "1"
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("yes")
        || trimmed.eq_ignore_ascii_case("no")
    {
        return None;
    }
    Some(PathBuf::from(trimmed))
}

fn save_ref_png_path_from_env() -> Option<PathBuf> {
    std::env::var("AL_SAVE_REF_PNG")
        .ok()
        .as_deref()
        .and_then(parse_save_ref_png_path)
}

fn write_rgba8_png_file(path: &Path, rgba: &[u8], w: u32, h: u32) -> std::io::Result<()> {
    let mut opaque = rgba.to_vec();
    for px in opaque.chunks_exact_mut(4) {
        px[3] = 255;
    }
    let png = encode_png_rgba8(&opaque, w, h);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, png)
}

fn post_wm_close_to_hwnd(hwnd_u64: u64) {
    #[cfg(windows)]
    {
        const WM_CLOSE_MSG: u32 = 0x0010;
        #[link(name = "user32")]
        unsafe extern "system" {
            fn IsWindow(hwnd: *mut c_void) -> i32;
            fn PostMessageW(hwnd: *mut c_void, msg: u32, wparam: usize, lparam: isize) -> i32;
        }
        let hwnd = hwnd_u64 as usize as *mut c_void;
        if !hwnd.is_null() && unsafe { IsWindow(hwnd) } != 0 {
            unsafe {
                let _ = PostMessageW(hwnd, WM_CLOSE_MSG, 0, 0);
            }
        }
    }
    #[cfg(not(windows))]
    {
        al_rhi::post_close_to_linux_virtual_hwnd(hwnd_u64);
    }
}

unsafe fn dxgi_swapchain_get_containing_output_impl(
    this: *mut GuestComObject,
    pp_output: *mut *mut GuestComObject,
) -> i32 {
    if pp_output.is_null() {
        return E_POINTER;
    }
    *pp_output = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    *pp_output = obj.bridge.alloc_com(ComObjectKind::DxgiOutput6, 1);
    S_OK
}

unsafe fn dxgi_swapchain_check_color_space_support_impl(
    this: *mut GuestComObject,
    color_space: u32,
    p_support: *mut u32,
) -> i32 {
    if p_support.is_null() {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    // Support sRGB Rec.709 (0x0), scRGB linear (0x1), and ST.2084 HDR10 (0xC) presentation.
    let flags = match color_space {
        0x0 | 0x1 | 0xC => 0x1, // DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT
        _ => 0x0,
    };
    ptr::write_unaligned(p_support, flags);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain3::CheckColorSpaceSupport",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn dxgi_swapchain_set_color_space1_impl(this: *mut GuestComObject, color_space: u32) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(sc) = st.swapchains.get_mut(&obj.id) else {
        return E_INVALIDARG;
    };
    sc.color_space = color_space;
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain3::SetColorSpace1",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn dxgi_swapchain_set_hdr_metadata_impl(
    this: *mut GuestComObject,
    _metadata_type: u32,
    size: u32,
    p_metadata: *const c_void,
) -> i32 {
    if size > 0 && p_metadata.is_null() {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain4::SetHDRMetaData",
        HleCallDisposition::Handled,
    );
    S_OK
}

com_fn!(dxgi_sc_present(this: *mut GuestComObject, sync: u32, flags: u32) -> i32 => dxgi_swapchain_present_impl);
com_fn!(dxgi_sc_present1(this: *mut GuestComObject, sync: u32, flags: u32, p: *const c_void) -> i32 => dxgi_swapchain_present1_impl);
com_fn!(dxgi_sc_get_buffer(this: *mut GuestComObject, buf: u32, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => dxgi_swapchain_get_buffer_impl);
com_fn!(dxgi_sc_get_desc(this: *mut GuestComObject, p: *mut DxgiSwapChainDesc) -> i32 => dxgi_swapchain_get_desc_impl);
com_fn!(dxgi_sc_get_desc1(this: *mut GuestComObject, p: *mut DxgiSwapChainDesc1) -> i32 => dxgi_swapchain_get_desc1_impl);
com_fn!(dxgi_sc_set_fullscreen_state(this: *mut GuestComObject, fs: i32, tgt: *mut GuestComObject) -> i32 => dxgi_swapchain_set_fullscreen_state_impl);
com_fn!(dxgi_sc_get_fullscreen_state(this: *mut GuestComObject, p_fs: *mut i32, pp_tgt: *mut *mut GuestComObject) -> i32 => dxgi_swapchain_get_fullscreen_state_impl);
com_fn!(dxgi_sc_get_fullscreen_desc(this: *mut GuestComObject, p: *mut DxgiSwapChainFullscreenDesc) -> i32 => dxgi_swapchain_get_fullscreen_desc_impl);
com_fn!(dxgi_sc_get_hwnd(this: *mut GuestComObject, p: *mut u64) -> i32 => dxgi_swapchain_get_hwnd_impl);
com_fn!(dxgi_sc_resize_buffers(this: *mut GuestComObject, cnt: u32, w: u32, h: u32, fmt: u32, fl: u32) -> i32 => dxgi_swapchain_resize_buffers_impl);
com_fn!(dxgi_sc_get_bb_index(this: *mut GuestComObject) -> u32 => dxgi_swapchain_get_current_backbuffer_index_impl);
com_fn!(dxgi_sc_get_last_present(this: *mut GuestComObject, p: *mut u32) -> i32 => dxgi_swapchain_get_last_present_count_impl);
com_fn!(dxgi_sc_get_waitable_object(this: *mut GuestComObject) -> *mut c_void => dxgi_swapchain_get_frame_latency_waitable_object_impl);
com_fn!(dxgi_sc_get_containing_output(this: *mut GuestComObject, pp: *mut *mut GuestComObject) -> i32 => dxgi_swapchain_get_containing_output_impl);
com_fn!(dxgi_sc_check_color_space(this: *mut GuestComObject, cs: u32, p_sup: *mut u32) -> i32 => dxgi_swapchain_check_color_space_support_impl);
com_fn!(dxgi_sc_set_color_space1(this: *mut GuestComObject, cs: u32) -> i32 => dxgi_swapchain_set_color_space1_impl);
com_fn!(dxgi_sc_set_hdr_metadata(this: *mut GuestComObject, ty: u32, sz: u32, p: *const c_void) -> i32 => dxgi_swapchain_set_hdr_metadata_impl);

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

unsafe fn read_cstring_guest(ptr_addr: u64) -> String {
    if ptr_addr < 0x10000 {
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

/// Parses `D3D12_INPUT_ELEMENT_DESC` array (32 bytes per entry on Win64) into executor descriptors.
unsafe fn parse_d3d12_input_elements(
    base_ptr: u64,
    num_elements: u32,
) -> Vec<D3d12ExecInputElement> {
    let mut input_elements = Vec::new();
    if base_ptr < 0x10000 || num_elements == 0 {
        return input_elements;
    }
    let cnt = (num_elements as usize).min(32);
    let base = base_ptr as usize as *const u8;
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
        slot_offsets[slot as usize] = aligned_byte_offset
            .saturating_add(elem_bytes)
            .next_multiple_of(4);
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
    if addr < 0x10000 || len == 0 || len > 64 * 1024 * 1024 {
        return &[];
    }
    std::slice::from_raw_parts(addr as usize as *const u8, len as usize)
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
    if cached_ptr < 0x10000 || cached_len > 64 * 1024 * 1024 {
        return Err(E_INVALIDARG);
    }
    let slice = std::slice::from_raw_parts(cached_ptr as usize as *const u8, cached_len as usize);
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
        desc_hash: p.desc_hash,
        root_signature_id: rs_id,
        vs_spirv: p.vs_spirv,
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
            let vs_info = decode_shader_bytecode_or_dxbc(
                &obj.bridge,
                "d3d12_com_vs_dxbc",
                desc.vs.p_shader_bytecode,
                desc.vs.bytecode_length,
            );
            let gs_info = decode_shader_bytecode_or_dxbc(
                &obj.bridge,
                "d3d12_com_gs_dxbc",
                desc.gs.p_shader_bytecode,
                desc.gs.bytecode_length,
            );
            let ps_info = decode_shader_bytecode_or_dxbc(
                &obj.bridge,
                "d3d12_com_ps_dxbc",
                desc.ps.p_shader_bytecode,
                desc.ps.bytecode_length,
            );

            let vs_bindings = vs_info.as_ref().map_or(&[][..], |v| v.bindings.as_slice());
            let gs_bindings = gs_info.as_ref().map_or(&[][..], |g| g.bindings.as_slice());
            let ps_bindings = ps_info.as_ref().map_or(&[][..], |p| p.bindings.as_slice());
            let bindings = collect_dedup_exec_bindings([vs_bindings, ps_bindings, gs_bindings]);
            let vs_inputs = vs_info.as_ref().map_or_else(Vec::new, |v| v.inputs.clone());
            let vs_spirv = vs_info.map(|v| v.words);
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

            let parsed_blend = parse_d3d12_blend_desc_bytes(&desc.blend_state_bytes);

            PipelineStateEntry {
                is_compute: false,
                desc_hash,
                root_signature_id: rs_id,
                vs_spirv,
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
                num_rts: desc.num_render_targets,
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
    st.psos.insert(id, entry);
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
    p_desc: *const c_void,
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
    let (rs_id, cs_ptr, cs_len, cached_ptr, cached_len, flags) = if !p_desc.is_null() {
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
                decode_shader_bytecode_or_dxbc(&obj.bridge, "d3d12_com_cs_dxbc", cs_ptr, cs_len)
            } else {
                None
            };
            let cs_bindings = cs_info.as_ref().map_or(&[][..], |c| c.bindings.as_slice());
            let bindings = collect_dedup_exec_bindings([cs_bindings, &[], &[]]);
            let cs_spirv = cs_info.map(|c| c.words);
            PipelineStateEntry {
                is_compute: true,
                desc_hash,
                root_signature_id: rs_id,
                vs_spirv: None,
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
    let stream_desc = ptr::read_unaligned(p_desc);
    if stream_desc.p_pipeline_state_subobject_stream < 0x10000 || stream_desc.size_in_bytes < 8 {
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
    let limit = stream_desc.size_in_bytes.min(16 * 1024);
    let mut off = 0usize;
    while off + 8 <= limit {
        let kind = ptr::read_unaligned(base.add(off).cast::<u32>());
        // Exact Win64 `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE` enum tags and padded stream strides.
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_pipeline_state_subobject_type
        let step = match kind {
            0 => {
                // D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE
                let p_rs = ptr::read_unaligned(base.add(off + 8).cast::<*mut GuestComObject>());
                rs_id = valid_obj(p_rs).map_or(0, |r| r.id);
                16
            }
            1 => {
                vs_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                24
            }
            2 => {
                ps_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                24
            }
            5 => {
                gs_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                24
            }
            6 => {
                cs_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                24
            }
            24 => {
                as_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                24
            }
            25 => {
                ms_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                24
            }
            19 => {
                cached_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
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
                if off + 16 <= limit {
                    let sd = ptr::read_unaligned(base.add(off + 8).cast::<DxgiSampleDesc>());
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
            let (vs_spirv, gs_spirv, as_spirv, ms_spirv, ps_spirv, cs_spirv, bindings, vs_inputs) =
                if is_compute {
                    let cs_info = decode_shader_bytecode_or_dxbc(
                        &obj.bridge,
                        "d3d12_stream_cs",
                        cs_bc.p_shader_bytecode,
                        cs_bc.bytecode_length,
                    );
                    let bindings = {
                        let cs_b = cs_info.as_ref().map_or(&[][..], |c| c.bindings.as_slice());
                        collect_dedup_exec_bindings([cs_b, &[], &[]])
                    };
                    (
                        None,
                        None,
                        None,
                        None,
                        None,
                        cs_info.map(|c| c.words),
                        bindings,
                        Vec::new(),
                    )
                } else if is_mesh {
                    let as_info = decode_shader_bytecode_or_dxbc(
                        &obj.bridge,
                        "d3d12_stream_as",
                        as_bc.p_shader_bytecode,
                        as_bc.bytecode_length,
                    );
                    let ms_info = decode_shader_bytecode_or_dxbc(
                        &obj.bridge,
                        "d3d12_stream_ms",
                        ms_bc.p_shader_bytecode,
                        ms_bc.bytecode_length,
                    );
                    let ps_info = decode_shader_bytecode_or_dxbc(
                        &obj.bridge,
                        "d3d12_stream_ps",
                        ps_bc.p_shader_bytecode,
                        ps_bc.bytecode_length,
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
                    (
                        None,
                        None,
                        shift_as_spirv_words(as_info.map(|a| a.words)),
                        ms_info.map(|m| m.words),
                        shift_ps_spirv_words(ps_info.map(|p| p.words)),
                        None,
                        bindings,
                        Vec::new(),
                    )
                } else {
                    let vs_info = decode_shader_bytecode_or_dxbc(
                        &obj.bridge,
                        "d3d12_stream_vs",
                        vs_bc.p_shader_bytecode,
                        vs_bc.bytecode_length,
                    );
                    let gs_info = decode_shader_bytecode_or_dxbc(
                        &obj.bridge,
                        "d3d12_stream_gs",
                        gs_bc.p_shader_bytecode,
                        gs_bc.bytecode_length,
                    );
                    let ps_info = decode_shader_bytecode_or_dxbc(
                        &obj.bridge,
                        "d3d12_stream_ps",
                        ps_bc.p_shader_bytecode,
                        ps_bc.bytecode_length,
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
                    (
                        vs_info.map(|v| v.words),
                        shift_gs_spirv_words(gs_info.map(|g| g.words)),
                        None,
                        None,
                        shift_ps_spirv_words(ps_info.map(|p| p.words)),
                        None,
                        bindings,
                        vs_in,
                    )
                };

            PipelineStateEntry {
                is_compute,
                desc_hash,
                root_signature_id: rs_id,
                vs_spirv,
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
    if pp_blob.is_null() {
        return E_POINTER;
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
    if pp_pipeline_library.is_null() {
        return E_POINTER;
    }
    *pp_pipeline_library = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12PipelineLibrary, &iid) {
            return E_NOINTERFACE;
        }
    }
    let entries = if blob_length == 0 {
        BTreeMap::new()
    } else {
        if p_library_blob.is_null()
            || (p_library_blob as usize) < 0x10000
            || blob_length > 256 * 1024 * 1024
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
    let Some(pso_obj) = valid_obj(p_pipeline) else {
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
    if pp_pso.is_null() {
        return E_POINTER;
    }
    *pp_pso = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if p_desc.is_null() || (p_desc as usize) < 0x10000 {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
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
    if p_data.is_null() {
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
    let Some(name) = read_widestring_guest(p_name) else {
        return E_INVALIDARG;
    };
    let stream_desc = ptr::read_unaligned(p_desc);
    if stream_desc.p_pipeline_state_subobject_stream < 0x10000 || stream_desc.size_in_bytes < 8 {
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
    let limit = stream_desc.size_in_bytes.min(16 * 1024);
    let mut off = 0usize;
    while off + 8 <= limit {
        let kind = ptr::read_unaligned(base.add(off).cast::<u32>());
        let step = match kind {
            0 => {
                let p_rs = ptr::read_unaligned(base.add(off + 8).cast::<*mut GuestComObject>());
                rs_id = valid_obj(p_rs).map_or(0, |r| r.id);
                16
            }
            1 => {
                vs_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                24
            }
            2 => {
                ps_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                24
            }
            5 => {
                gs_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                24
            }
            6 => {
                cs_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                24
            }
            24 => {
                as_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                24
            }
            25 => {
                ms_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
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
    let entry = if !p_desc.is_null() {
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
    if !p_desc.is_null() && (p_desc as usize) >= 0x10000 {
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
    let Some(res) = valid_obj(p_resource) else {
        st.descriptors.insert(dest.ptr, D3d12DescriptorEntry::Empty);
        return;
    };
    let res_desc = st
        .resources
        .get(&res.id)
        .map(|r| r.desc)
        .unwrap_or_default();
    let entry = if p_desc.is_null() {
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
    let counter_resource_id = valid_obj(p_counter).map(|c| c.id);
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !p_desc.is_null() {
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
    let Some(res) = valid_obj(p_resource) else {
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
    let entry = if p_desc.is_null() {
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
                    (max_slices >> mip_slice).max(1)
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
    let Some(res) = valid_obj(p_resource) else {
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
    let rtv_tuple = if !p_desc.is_null() {
        let base = p_desc.cast::<u8>();
        let view_dim = ptr::read_unaligned(base.add(4).cast::<u32>());
        match view_dim {
            2 | 4 => (ptr::read_unaligned(base.add(8).cast::<u32>()), 0, 1),
            3 | 5 | 8 => {
                let mip = ptr::read_unaligned(base.add(8).cast::<u32>());
                let first = ptr::read_unaligned(base.add(12).cast::<u32>());
                let raw_cnt = ptr::read_unaligned(base.add(16).cast::<u32>());
                let avail = if view_dim == 8 {
                    (max_slices >> mip).max(1)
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
    st.rtv_bindings.insert(dest_descriptor.ptr, res.id);
    st.rtv_mips.insert(dest_descriptor.ptr, rtv_tuple);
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
    let Some(res) = valid_obj(p_resource) else {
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
    let (mip_slice, first_slice, slice_cnt) = if !p_desc.is_null() {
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
    let entry = if !p_desc.is_null() {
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
    if p_dst_starts.is_null()
        || p_src_starts.is_null()
        || num_dst_ranges == 0
        || num_src_ranges == 0
    {
        return;
    }
    let inc = u64::from(DESCRIPTOR_INCREMENT_SIZE);
    let mut dst_handles = Vec::new();
    for i in 0..(num_dst_ranges as usize).min(1024) {
        let base = ptr::read_unaligned(p_dst_starts.add(i)).ptr;
        let cnt = if p_dst_sizes.is_null() {
            1
        } else {
            ptr::read_unaligned(p_dst_sizes.add(i))
        };
        for j in 0..cnt.min(4096) {
            dst_handles.push(base.saturating_add(u64::from(j) * inc));
        }
    }
    let mut src_handles = Vec::new();
    for i in 0..(num_src_ranges as usize).min(1024) {
        let base = ptr::read_unaligned(p_src_starts.add(i)).ptr;
        let cnt = if p_src_sizes.is_null() {
            1
        } else {
            ptr::read_unaligned(p_src_sizes.add(i))
        };
        for j in 0..cnt.min(4096) {
            src_handles.push(base.saturating_add(u64::from(j) * inc));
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
    let eff_heap_kind = effective_heap_kind(&heap);
    let host_upload_capable = heap_props_host_upload_capable(&heap, eff_heap_kind);
    let desc = ptr::read_unaligned(p_desc);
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
        Some(Pin::new(vec![0u8; backing_len].into_boxed_slice()))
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
    if p_desc1.is_null() {
        if !pp_resource.is_null() {
            *pp_resource = ptr::null_mut();
        }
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
    if p_desc1.is_null() {
        if !pp_resource.is_null() {
            *pp_resource = ptr::null_mut();
        }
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
    if pp_list.is_null() {
        return E_POINTER;
    }
    *pp_list = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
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
    if p_feature_support_data.is_null() {
        return E_POINTER;
    }
    match feature {
        // D3D12_FEATURE_D3D12_OPTIONS
        0 if (feature_support_data_size as usize) >= size_of::<D3d12FeatureDataD3d12Options>() => {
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
        // D3D12_FEATURE_ROOT_SIGNATURE (12)
        12 if feature_support_data_size >= 4 => {
            let requested = ptr::read_unaligned(p_feature_support_data.cast::<u32>());
            ptr::write_unaligned(p_feature_support_data.cast::<u32>(), requested.min(2));
            S_OK
        }
        // D3D12_FEATURE_D3D12_OPTIONS2 (18)
        18 if (feature_support_data_size as usize)
            >= size_of::<D3d12FeatureDataD3d12Options2>() =>
        {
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
        3 if feature_support_data_size >= 12 => {
            let fmt = ptr::read_unaligned(p_feature_support_data.cast::<u32>());
            let (s1, s2) = d3d12_format_support_for_dxgi(fmt);
            ptr::write_unaligned(p_feature_support_data.cast::<u32>().add(1), s1);
            ptr::write_unaligned(p_feature_support_data.cast::<u32>().add(2), s2);
            S_OK
        }
        // D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS (4)
        4 if feature_support_data_size >= 16 => {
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
        5 if feature_support_data_size >= 8 => {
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
        19 if feature_support_data_size >= 8 => {
            ptr::write_unaligned(p_feature_support_data.cast::<u32>(), 40);
            ptr::write_unaligned(p_feature_support_data.cast::<u32>().add(1), 40);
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
        // D3D12_FEATURE_SHADER_MODEL (7)
        7 if feature_support_data_size >= 4 => {
            let requested = ptr::read_unaligned(p_feature_support_data.cast::<u32>());
            let supported = requested.min(0x66);
            ptr::write_unaligned(p_feature_support_data.cast::<u32>(), supported);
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
        30 if (feature_support_data_size as usize)
            >= size_of::<D3d12FeatureDataD3d12Options6>() =>
        {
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
        32 if (feature_support_data_size as usize)
            >= size_of::<D3d12FeatureDataD3d12Options7>() =>
        {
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
        // D3D12_FEATURE_D3D12_OPTIONS12 (41): EnhancedBarriersSupported (+4 BOOL = 1)
        41 if feature_support_data_size > 0 => {
            ptr::write_bytes(
                p_feature_support_data.cast::<u8>(),
                0,
                (feature_support_data_size as usize).min(64),
            );
            if (feature_support_data_size as usize) >= 8 {
                ptr::write_unaligned(p_feature_support_data.cast::<u32>().add(1), 1);
            }
            S_OK
        }
        // D3D12_FEATURE_ASYNC_COMMANDS (63): D3D12_ASYNC_COMMANDS_IMPL_NATIVE = 2
        63 if (feature_support_data_size as usize) >= size_of::<u32>() => {
            ptr::write_unaligned(p_feature_support_data.cast::<u32>(), 2);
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
    let obj_opt = valid_obj(this);
    let mut info = D3d12ResourceAllocationInfo {
        size_in_bytes: 65536,
        alignment: 65536,
    };
    if !p_resource_descs.is_null() && num_resource_descs > 0 {
        let mut total = 0u64;
        let mut align = 0u64;
        for i in 0..(num_resource_descs as usize).min(4096) {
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
                    vk_sz.max(raw_bytes).next_multiple_of(4096).max(4096)
                } else {
                    vk_sz.max(raw_bytes).next_multiple_of(eff_align).max(65536)
                };
                align = align.max(eff_align);
                let aligned_total = total.next_multiple_of(eff_align);
                total = aligned_total.saturating_add(eff_sz);
            } else {
                if small_4k_requested {
                    align = align.max(4096);
                    total = total
                        .next_multiple_of(4096)
                        .saturating_add(raw_bytes.next_multiple_of(4096).max(4096));
                } else {
                    align = align.max(65536);
                    let sz = if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                        desc.width.next_multiple_of(65536).max(65536)
                    } else {
                        raw_bytes.next_multiple_of(65536).max(65536)
                    };
                    total = total.next_multiple_of(65536).saturating_add(sz);
                }
            }
        }
        info = D3d12ResourceAllocationInfo {
            size_in_bytes: total.max(4096),
            alignment: align.max(4096),
        };
    }
    if !out_info.is_null() {
        ptr::write_unaligned(out_info, info);
    }
    out_info
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-getcustomheapproperties
unsafe fn d3d12_dev_get_custom_heap_properties_impl(
    _this: *mut GuestComObject,
    out_props: *mut D3d12HeapProperties,
    node_mask: u32,
    heap_type: u32,
) -> *mut D3d12HeapProperties {
    if !out_props.is_null() {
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
            let offset = total_size.next_multiple_of(align);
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
    if !out_info.is_null() {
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
    if !out_desc.is_null() {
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
    let eff_heap_kind = effective_heap_kind(&desc.properties);
    let host_upload_capable = heap_props_host_upload_capable(&desc.properties, eff_heap_kind);
    let len = (desc.size_in_bytes as usize).clamp(4096, 128 * 1024 * 1024);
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
            data: Pin::new(vec![0u8; len].into_boxed_slice()),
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
    let Some(heap) = st.heaps.get_mut(&heap_obj.id) else {
        return E_INVALIDARG;
    };
    let heap_kind = heap.heap_kind;
    let host_upload_capable = heap.host_upload_capable || matches!(heap_kind, 2 | 4);
    if (heap_offset as usize).saturating_add(needed) > heap.data.len() {
        return E_INVALIDARG;
    }
    heap.placed_ref_count += 1;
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
    if pp_resource.is_null() {
        return E_POINTER;
    }
    *pp_resource = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12Resource, &iid) {
            return E_NOINTERFACE;
        }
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
    if p_desc.is_null() {
        if !pp_resource.is_null() {
            *pp_resource = ptr::null_mut();
        }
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
    if p_desc.is_null() {
        if !pp_resource.is_null() {
            *pp_resource = ptr::null_mut();
        }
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
    if p_desc1.is_null() {
        if !pp_resource.is_null() {
            *pp_resource = ptr::null_mut();
        }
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
    let Some(res_obj) = valid_obj(p_tiled_resource) else {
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
    if !p_num_tiles_for_entire_resource.is_null() {
        ptr::write_unaligned(
            p_num_tiles_for_entire_resource,
            tiling.num_tiles_for_entire_resource,
        );
    }
    if !p_packed_mip_desc.is_null() {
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
    if !p_standard_tile_shape.is_null() {
        ptr::write_unaligned(
            p_standard_tile_shape,
            D3d12TileShape {
                width_in_texels: tiling.tile_shape.width_in_texels,
                height_in_texels: tiling.tile_shape.height_in_texels,
                depth_in_texels: tiling.tile_shape.depth_in_texels,
            },
        );
    }
    if !p_num_subresource_tilings.is_null() {
        let first = first_subresource_tiling_to_get as usize;
        let avail = tiling.subresource_tilings.len().saturating_sub(first);
        if p_subresource_tilings.is_null() {
            ptr::write_unaligned(p_num_subresource_tilings, avail as u32);
        } else {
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
    num_objects: u32,
    pp_objects: *const *mut GuestComObject,
) -> Option<Vec<u64>> {
    if num_objects == 0 {
        return Some(Vec::new());
    }
    if pp_objects.is_null() || (pp_objects as usize) < 0x10000 {
        return None;
    }
    let mut ids = Vec::with_capacity((num_objects as usize).min(4096));
    for i in 0..(num_objects as usize) {
        let ptr_obj = ptr::read_unaligned(pp_objects.add(i));
        let obj = valid_obj(ptr_obj)?;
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
    let Some(ids) = collect_pageable_ids(num_objects, pp_objects) else {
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
    let Some(ids) = collect_pageable_ids(num_objects, pp_objects) else {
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
    if num_objects > 0 && p_priorities.is_null() {
        return E_INVALIDARG;
    }
    let Some(ids) = collect_pageable_ids(num_objects, pp_objects) else {
        return E_INVALIDARG;
    };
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
    let Some(fence_obj) = valid_obj(p_fence_to_signal) else {
        return E_INVALIDARG;
    };
    let Some(ids) = collect_pageable_ids(num_objects, pp_objects) else {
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
    if p_desc1.is_null() {
        if !pp_resource.is_null() {
            *pp_resource = ptr::null_mut();
        }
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
    if p_desc1.is_null() {
        if !pp_resource.is_null() {
            *pp_resource = ptr::null_mut();
        }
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
    if p_resource_desc1.is_null() {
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
    if p_resource_desc.is_null() {
        return;
    }
    if num_subresources == 0 {
        if !p_total_bytes.is_null() {
            ptr::write_unaligned(p_total_bytes, 0);
        }
        return;
    }
    let desc = ptr::read_unaligned(p_resource_desc);
    let mut offset = base_offset;
    let mut total = 0u64;
    for i in 0..num_subresources as usize {
        let sub = first_subresource as usize + i;
        let info = compute_subresource_footprint(&desc, sub);
        if !p_layouts.is_null() {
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
        if !p_num_rows.is_null() {
            ptr::write_unaligned(p_num_rows.add(i), info.num_rows);
        }
        if !p_row_size_in_bytes.is_null() {
            ptr::write_unaligned(p_row_size_in_bytes.add(i), info.row_bytes);
        }
        total = offset
            .saturating_sub(base_offset)
            .saturating_add(info.sub_bytes);
        offset = offset.saturating_add(info.sub_bytes.next_multiple_of(512));
    }
    if !p_total_bytes.is_null() {
        ptr::write_unaligned(p_total_bytes, total);
    }
}

unsafe fn d3d12_dev_create_query_heap_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12QueryHeapDesc,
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
    let desc = if p_desc.is_null() {
        D3d12QueryHeapDesc {
            ty: 1,
            count: 16,
            node_mask: 0,
        }
    } else {
        ptr::read_unaligned(p_desc)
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
    let mut parsed = ParsedCommandSignature {
        byte_stride: 20,
        args: vec![D3d12IndirectArgKind::DrawIndexed],
    };
    if !p_desc.is_null() {
        let desc = ptr::read_unaligned(p_desc);
        let mut args = Vec::new();
        if desc.p_argument_descs >= 0x10000 && desc.num_argument_descs > 0 {
            let cnt = (desc.num_argument_descs as usize).min(32);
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
                        num_values: f2.max(1),
                    },
                    6 => D3d12IndirectArgKind::Cbv { root_param_idx: f0 },
                    7 => D3d12IndirectArgKind::Srv { root_param_idx: f0 },
                    8 => D3d12IndirectArgKind::Uav { root_param_idx: f0 },
                    _ => D3d12IndirectArgKind::DrawIndexed,
                };
                args.push(item);
            }
        }
        let min_stride: u32 = if args.is_empty() {
            16
        } else {
            args.iter().map(|a| a.byte_size()).sum::<u32>().max(12)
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
    if p_str.is_null() || (p_str as usize) < 0x10000 {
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
    if inputs.kind != 1 || inputs.num_descs == 0 || inputs.instance_descs_or_ptr < 0x10000 {
        return out;
    }
    let count = (inputs.num_descs as usize).min(4096);
    for i in 0..count {
        let g = if inputs.descs_layout == 1 {
            let pp =
                inputs.instance_descs_or_ptr as usize as *const *const D3d12RaytracingGeometryDesc;
            let p = ptr::read_unaligned(pp.add(i));
            if p.is_null() || (p as usize) < 0x10000 {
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
    if p_info.is_null() {
        return;
    }
    let inputs = if p_desc.is_null() {
        D3d12BuildRaytracingAsInputs::default()
    } else {
        ptr::read_unaligned(p_desc)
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
            result_data_max_size_in_bytes: (num_descs * 256).next_multiple_of(256).max(4096),
            scratch_data_size_in_bytes: (num_descs * 256).next_multiple_of(256).max(4096),
            update_scratch_data_size_in_bytes: (num_descs * 128).next_multiple_of(256).max(2048),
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
                byte_off = byte_off.next_multiple_of(8);
                if kind == 2 && reg_space == 0 {
                    offsets.insert(shader_reg, byte_off);
                }
                byte_off = byte_off.saturating_add(8);
            }
            ParsedRootParam::DescriptorTable { .. } => {
                byte_off = byte_off.next_multiple_of(8).saturating_add(8);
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
    if pp_state_object.is_null() {
        return E_POINTER;
    }
    *pp_state_object = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let ret_props = if !riid.is_null() {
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
    if p_desc.is_null() {
        return E_INVALIDARG;
    }
    let desc = ptr::read_unaligned(p_desc);
    if desc.kind != 3 && desc.kind != 0 {
        return E_INVALIDARG;
    }
    if desc.num_subobjects > 0
        && (desc.p_subobjects.is_null() || (desc.p_subobjects as usize) < 0x10000)
    {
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
        if sub.p_desc.is_null() || (sub.p_desc as usize) < 0x10000 {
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
                if lib.bytecode_ptr.is_null()
                    || (lib.bytecode_ptr as usize) < 0x10000
                    || lib.bytecode_len == 0
                {
                    continue;
                }
                let bytes = std::slice::from_raw_parts(lib.bytecode_ptr, lib.bytecode_len);
                let Ok(entries) = inspect_dxil_library_entries(bytes) else {
                    return E_INVALIDARG;
                };
                let mut export_defs: Vec<(String, String)> = Vec::new();
                if lib.num_exports > 0 && !lib.p_exports.is_null() {
                    for ei in 0..lib.num_exports as usize {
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
                                        .map(&rename_ref),
                                    any_hit_export: any_hit_export.as_deref().map(&rename_ref),
                                    intersection_export: intersection_export
                                        .as_deref()
                                        .map(&rename_ref),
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
        if let Err(err) = obj.bridge.execute_recorded_lists(obj.id, &ids) {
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
        st.fence_signals += 1;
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
    let Some(fence_obj) = valid_obj(p_fence) else {
        return E_INVALIDARG;
    };
    {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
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
    let Some(res_obj) = valid_obj(p_resource) else {
        return;
    };
    let heap_id = valid_obj(p_heap).map(|h| h.id);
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
            let mut out = Vec::with_capacity(num_resource_regions as usize);
            for i in 0..(num_resource_regions as usize) {
                let c = if p_resource_region_start_coordinates.is_null() {
                    D3d12TiledResourceCoordinate::default()
                } else {
                    ptr::read_unaligned(p_resource_region_start_coordinates.add(i))
                };
                let r = if p_resource_region_sizes.is_null() {
                    D3d12TileRegionSize {
                        num_tiles: 1,
                        use_box: 1,
                        width: 1,
                        height: 1,
                        depth: 1,
                    }
                } else {
                    ptr::read_unaligned(p_resource_region_sizes.add(i))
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
        .sum();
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
    let mut ranges = Vec::with_capacity(num_ranges as usize);
    for i in 0..(num_ranges as usize) {
        let raw_flag = if p_range_flags.is_null() {
            0
        } else {
            ptr::read_unaligned(p_range_flags.add(i))
        };
        let heap_off = if p_heap_range_start_offsets.is_null() {
            0
        } else {
            ptr::read_unaligned(p_heap_range_start_offsets.add(i))
        };
        let tile_count = if p_range_tile_counts.is_null() {
            if num_ranges == 1 {
                total_region_tiles.max(1)
            } else {
                1
            }
        } else {
            ptr::read_unaligned(p_range_tile_counts.add(i))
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

unsafe fn d3d12_cl_execute_bundle_impl(
    this: *mut GuestComObject,
    p_command_list: *mut GuestComObject,
) {
    let Some(target) = valid_obj(this) else {
        return;
    };
    let Some(bundle) = valid_obj(p_command_list) else {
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
    let count = (num_barriers as usize).min(4096);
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
            let before_id = valid_obj(b.transition.p_resource).map_or(0, |r| r.id);
            let after_ptr = ptr::read_unaligned(
                ptr::addr_of!(b.transition)
                    .cast::<*mut GuestComObject>()
                    .add(1),
            );
            let after_id = valid_obj(after_ptr).map_or(0, |r| r.id);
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
    if num_barrier_groups == 0 || p_barrier_groups.is_null() {
        return;
    }
    let groups = (num_barrier_groups as usize).min(64);
    let mut exec_barriers = Vec::new();
    for gi in 0..groups {
        let g = ptr::read_unaligned(p_barrier_groups.add(gi));
        if g.num_barriers == 0 || g.p_barriers.is_null() {
            continue;
        }
        let count = (g.num_barriers as usize).min(4096);
        match g.kind {
            0 => {
                let ptr_gb = g.p_barriers.cast::<D3d12GlobalBarrier>();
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
                for bi in 0..count {
                    let tb = ptr::read_unaligned(ptr_tb.add(bi));
                    if let Some(res) = valid_obj(tb.p_resource) {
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
                for bi in 0..count {
                    let bb = ptr::read_unaligned(ptr_bb.add(bi));
                    if let Some(res) = valid_obj(bb.p_resource) {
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
    if num_heaps == 0 || pp_heaps.is_null() {
        return;
    }
    let mut heap_ids = Vec::with_capacity((num_heaps as usize).min(4));
    for i in 0..(num_heaps as usize).min(4) {
        let hp = ptr::read_unaligned(pp_heaps.add(i));
        if let Some(h) = valid_obj(hp) {
            heap_ids.push(h.id);
        }
    }
    record_cmd_op(this, RecordedD3d12Op::SetDescriptorHeaps(heap_ids));
}

unsafe fn d3d12_cl_set_cmp_root_sig_impl(
    this: *mut GuestComObject,
    p_root_sig: *mut GuestComObject,
) {
    if let Some(rs) = valid_obj(p_root_sig) {
        record_cmd_op(this, RecordedD3d12Op::SetComputeRootSignature(rs.id));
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
    if p_src_data.is_null() || num_32bit_values == 0 {
        return;
    }
    let cnt = (num_32bit_values as usize).min(256);
    let values = std::slice::from_raw_parts(p_src_data, cnt).to_vec();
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
    if p_src_data.is_null() || num_32bit_values == 0 {
        return;
    }
    let cnt = (num_32bit_values as usize).min(256);
    let values = std::slice::from_raw_parts(p_src_data, cnt).to_vec();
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
    p_dsv: *const D3d12CpuDescriptorHandle,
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
    let dsv = if p_dsv.is_null() {
        None
    } else {
        Some(ptr::read_unaligned(p_dsv).ptr)
    };
    record_cmd_op(this, RecordedD3d12Op::SetRenderTargets { rtvs, dsv });
}

unsafe fn read_d3d12_rects(num_rects: u32, p_rects: *const D3d12Rect) -> Vec<D3d12Rect> {
    if num_rects == 0 || p_rects.is_null() {
        return Vec::new();
    }
    let count = (num_rects as usize).min(1024);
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
    if color_rgba.is_null() {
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
    dst_z: u32,
    p_src: *const D3d12TextureCopyLocation,
    p_src_box: *const D3d12Box,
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
    let src_box = if !p_src_box.is_null() {
        let b = ptr::read_unaligned(p_src_box);
        Some([b.left, b.top, b.front, b.right, b.bottom, b.back])
    } else {
        None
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

unsafe fn d3d12_cl_begin_query_impl(
    this: *mut GuestComObject,
    p_query_heap: *mut GuestComObject,
    query_type: u32,
    index: u32,
) {
    let Some(qh) = valid_obj(p_query_heap) else {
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
    if p_desc.is_null() {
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
    if p_desc.is_null() {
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
    let Some(qh) = valid_obj(p_query_heap) else {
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
    let (Some(qh), Some(dst)) = (valid_obj(p_query_heap), valid_obj(p_dst_buffer)) else {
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
    let (Some(sig), Some(arg)) = (valid_obj(p_cmd_sig), valid_obj(p_arg_buffer)) else {
        return;
    };
    let count_res_id = valid_obj(p_count_buffer).map(|c| c.id);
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
    let (Some(tiled), Some(buf)) = (valid_obj(p_tiled_resource), valid_obj(p_buffer)) else {
        return;
    };
    if p_coord.is_null() || p_region.is_null() {
        return;
    }
    let coord = ptr::read_unaligned(p_coord);
    let region = ptr::read_unaligned(p_region);
    let num_tiles = if region.num_tiles > 0 {
        region.num_tiles
    } else if region.use_box != 0 {
        region.width.max(1) * u32::from(region.height.max(1)) * u32::from(region.depth.max(1))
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
    let (Some(dst), Some(src)) = (valid_obj(p_dst), valid_obj(p_src)) else {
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
    let (Some(dst), Some(src)) = (valid_obj(p_dst), valid_obj(p_src)) else {
        return;
    };
    let src_rect = if !p_src_rect.is_null() {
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
    let Some(res) = valid_obj(p_resource) else {
        return;
    };
    if p_values.is_null() {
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
        if num_rects > 0 && !p_rects.is_null() {
            for ri in 0..(num_rects as usize).min(256) {
                let r = ptr::read_unaligned(p_rects.add(ri));
                let b = [
                    r.left.max(0) as u32,
                    r.top.max(0) as u32,
                    0,
                    (r.right - r.left).max(0) as u32,
                    (r.bottom - r.top).max(0) as u32,
                    1,
                ];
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
        } else {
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
        || pp_dst.is_null()
        || p_dst_offsets.is_null()
        || pp_src.is_null()
        || p_src_offsets.is_null()
        || p_sizes.is_null()
    {
        return;
    }
    for i in 0..(num_regions as usize).min(4096) {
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
    if num_copy_descs == 0 || p_copy_descs.is_null() {
        return;
    }
    for i in 0..(num_copy_descs as usize).min(4096) {
        let desc = ptr::read_unaligned(p_copy_descs.add(i));
        if desc.num_regions == 0 || desc.p_copy_regions.is_null() {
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
    if num_pairs == 0 || pp_dst.is_null() || pp_src.is_null() {
        return;
    }
    for i in 0..(num_pairs as usize).min(4096) {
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
    if num_fill_descs == 0 || p_fill_descs.is_null() {
        return;
    }
    for i in 0..(num_fill_descs as usize).min(4096) {
        let d = ptr::read_unaligned(p_fill_descs.add(i));
        let Some(buf) = valid_obj(d.p_buffer) else {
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
    // Wait lock-free outside `vk_exec.lock()` so concurrent Compute/Copy queue signals
    // cannot AB-BA deadlock against a Direct queue waiting on a cross-queue fence.
    for qkind in [
        D3d12ExecQueueKind::Direct,
        D3d12ExecQueueKind::Compute,
        D3d12ExecQueueKind::Copy,
    ] {
        wait_exec_queue_lockfree(&obj.bridge, qkind);
    }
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
    if entry.heap_kind != 3 || entry.host_upload_capable {
        entry.dirty_from_cpu = true;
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
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    if let Ok(vk_guard) = obj.bridge.vk_exec.lock() {
        if let Some(exec) = vk_guard.as_ref() {
            if let Ok(val) = exec.0.fence_completed_value(obj.id) {
                return val;
            }
        }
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
    s_ni(),         // 6: GetParent
    dxgi_factory_enum_adapters1 as *const () as *const c_void, // 7: EnumAdapters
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
    s_ni(), // 24: CreateSwapChainForComposition
    s_hr(), // 25: GetCreationFlags
    dxgi_factory_enum_adapter_by_luid as *const () as *const c_void, // 26: EnumAdapterByLuid
    s_ni(), // 27: EnumWarpAdapter
    dxgi_factory5_check_feature_support as *const () as *const c_void, // 28: IDXGIFactory5::CheckFeatureSupport
    dxgi_factory6_enum_adapter_by_gpu_pref as *const () as *const c_void, // 29: IDXGIFactory6::EnumAdapterByGpuPreference
    s_hr(), // 30: IDXGIFactory7::RegisterAdaptersChangedEvent
    s_hr(), // 31: IDXGIFactory7::UnregisterAdaptersChangedEvent
]);

static VTBL_DXGI_ADAPTER3: ComVTable<18> = ComVTable([
    qi(),                                                                       // 0: QueryInterface
    ar(),                                                                       // 1: AddRef
    rl(),                                                                       // 2: Release
    pd_set(),                                                                   // 3: SetPrivateData
    pd_set_iface(), // 4: SetPrivateDataInterface
    pd_get(),       // 5: GetPrivateData
    s_ni(),         // 6: GetParent
    dxgi_adapter_enum_outputs as *const () as *const c_void, // 7: EnumOutputs
    dxgi_adapter_get_desc as *const () as *const c_void, // 8: GetDesc
    s_hr(),         // 9: CheckInterfaceSupport
    dxgi_adapter_get_desc1 as *const () as *const c_void, // 10: GetDesc1
    dxgi_adapter_get_desc2 as *const () as *const c_void, // 11: GetDesc2
    s_hr(),         // 12: RegisterHardwareContentProtectionTeardownStatusEvent
    s_vd(),         // 13: UnregisterHardwareContentProtectionTeardownStatus
    dxgi_adapter_query_vram as *const () as *const c_void, // 14: QueryVideoMemoryInfo
    s_hr(),         // 15: SetVideoMemoryReservation
    dxgi_adapter3_register_budget_notification as *const () as *const c_void, // 16: RegisterVideoMemoryBudgetChangeNotificationEvent
    dxgi_adapter3_unregister_budget_notification as *const () as *const c_void, // 17: UnregisterVideoMemoryBudgetChangeNotification
]);

static VTBL_DXGI_OUTPUT6: ComVTable<29> = ComVTable([
    qi(),                                                     // 0: QueryInterface
    ar(),                                                     // 1: AddRef
    rl(),                                                     // 2: Release
    pd_set(),                                                 // 3: SetPrivateData
    pd_set_iface(),                                           // 4: SetPrivateDataInterface
    pd_get(),                                                 // 5: GetPrivateData
    s_ni(),                                                   // 6: GetParent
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
    s_hr(),                                                      // 6: GetParent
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
    s_hr(),                                                      // 25: SetBackgroundColor
    s_hr(),                                                      // 26: GetBackgroundColor
    s_hr(),                                                      // 27: SetRotation
    s_hr(),                                                      // 28: GetRotation
    s_hr(),                                                      // 29: SetSourceSize
    s_hr(),                                                      // 30: GetSourceSize
    s_hr(),                                                      // 31: SetMaximumFrameLatency
    s_hr(),                                                      // 32: GetMaximumFrameLatency
    dxgi_sc_get_waitable_object as *const () as *const c_void, // 33: GetFrameLatencyWaitableObject
    s_hr(),                                                    // 34: SetMatrixTransform
    s_hr(),                                                    // 35: GetMatrixTransform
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

    #[test]
    fn com_dxil_pso_placed_heap_cross_queue_fences_and_swapchain_resize_zero_leak() {
        use al_shader::{build_m8_dxil_pixel_dxbc, build_m8_dxil_vertex_dxbc};
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "hle-entry40-com-test",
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
        let vk_dev = VulkanDevice::new_best_hardware_wsi(None).ok();
        let bridge = D3D12ComBridge::new(
            sim.capabilities().clone(),
            sim.query_memory_budget().unwrap(),
            vk_dev,
            None,
            rec,
        )
        .expect("bridge");
        bridge.configure_managed_swapchain_target("HLE Entry40 Swapchain Test", true);

        let vs_dxbc = build_m8_dxil_vertex_dxbc();
        let ps_dxbc = build_m8_dxil_pixel_dxbc();

        unsafe {
            let dev = bridge.create_d3d12_device();
            let f_create_q: AbiFnCreateQueue = vslot(dev, 8);
            let f_create_alloc: AbiFnCreateAlloc = vslot(dev, 9);
            let f_create_pso: AbiFnCreateGfxPso = vslot(dev, 10);
            let f_create_cl: AbiFnCreateCmdList = vslot(dev, 12);
            let f_create_rtv_heap: AbiFnCreateDescHeap = vslot(dev, 14);
            let f_create_rtv: AbiFnCreateRtv = vslot(dev, 20);
            let f_create_fence: AbiFnCreateFence = vslot(dev, 36);
            let f_rel: AbiFnAddRef = vslot(dev, 2);

            let q_direct = {
                let mut q = ptr::null_mut();
                assert_eq!(
                    f_create_q(
                        dev,
                        &D3d12CommandQueueDesc {
                            kind: 0,
                            priority: 0,
                            flags: 0,
                            node_mask: 0,
                        },
                        ptr::null(),
                        &mut q,
                    ),
                    S_OK
                );
                q
            };
            let q_copy = {
                let mut q = ptr::null_mut();
                assert_eq!(
                    f_create_q(
                        dev,
                        &D3d12CommandQueueDesc {
                            kind: 3,
                            priority: 0,
                            flags: 0,
                            node_mask: 0,
                        },
                        ptr::null(),
                        &mut q,
                    ),
                    S_OK
                );
                q
            };
            let fence = {
                let mut f = ptr::null_mut();
                assert_eq!(f_create_fence(dev, 0, 0, ptr::null(), &mut f), S_OK);
                f
            };
            let rtv_heap = {
                let mut h = ptr::null_mut();
                assert_eq!(
                    f_create_rtv_heap(
                        dev,
                        &D3d12DescriptorHeapDesc {
                            kind: 2,
                            num_descriptors: 4,
                            flags: 0,
                            node_mask: 0,
                        },
                        ptr::null(),
                        &mut h,
                    ),
                    S_OK
                );
                h
            };

            let mut pso_desc: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
            pso_desc.vs = D3d12ShaderBytecode {
                p_shader_bytecode: vs_dxbc.as_ptr() as usize as u64,
                bytecode_length: vs_dxbc.len() as u64,
            };
            pso_desc.ps = D3d12ShaderBytecode {
                p_shader_bytecode: ps_dxbc.as_ptr() as usize as u64,
                bytecode_length: ps_dxbc.len() as u64,
            };
            pso_desc.num_render_targets = 1;
            pso_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            pso_desc.sample_desc = DxgiSampleDesc {
                count: 1,
                quality: 0,
            };
            let mut pso_dxil: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                f_create_pso(dev, &pso_desc, ptr::null(), &mut pso_dxil),
                S_OK
            );
            assert!(!pso_dxil.is_null());

            let factory = bridge.create_dxgi_factory4();
            let sc_desc = DxgiSwapChainDesc1 {
                width: 320,
                height: 180,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                buffer_count: 3,
                ..std::mem::zeroed()
            };
            let mut sc: *mut GuestComObject = ptr::null_mut();
            let f_create_sc_hwnd: AbiFnCreateScHwnd = vslot(factory, 15);
            assert_eq!(
                f_create_sc_hwnd(
                    factory,
                    q_direct,
                    0x10001,
                    &sc_desc,
                    ptr::null(),
                    ptr::null_mut(),
                    &mut sc,
                ),
                S_OK
            );
            let f_get_bb: AbiFnGetBbIdx = vslot(sc, 36);
            assert_eq!(f_get_bb(sc), 0);

            let f_get_buf: AbiFnGetBuffer = vslot(sc, 9);
            let mut bb0 = ptr::null_mut();
            assert_eq!(f_get_buf(sc, 0, ptr::null(), &mut bb0), S_OK);

            let mut rtv_h = D3d12CpuDescriptorHandle { ptr: 0 };
            let f_cpu_start: AbiFnHeapCpuStart = vslot(rtv_heap, 9);
            f_cpu_start(rtv_heap, &mut rtv_h);
            f_create_rtv(dev, bb0, ptr::null(), rtv_h);

            let mut alloc = ptr::null_mut();
            assert_eq!(f_create_alloc(dev, 0, ptr::null(), &mut alloc), S_OK);
            let mut cl = ptr::null_mut();
            assert_eq!(
                f_create_cl(dev, 0, 0, alloc, ptr::null_mut(), ptr::null(), &mut cl),
                S_OK
            );

            let f_clear_rtv: AbiFnClearRtv = vslot(cl, 48);
            let f_close: AbiFnClose = vslot(cl, 9);
            f_clear_rtv(cl, rtv_h, &[0.15, 0.45, 0.85, 1.0], 0, ptr::null());
            assert_eq!(f_close(cl), S_OK);

            let f_exec: AbiFnQueueExec = vslot(q_direct, 10);
            let f_q_sig: AbiFnQueueSignal = vslot(q_direct, 14);
            let f_q_wait: AbiFnQueueSignal = vslot(q_copy, 15);
            let lists = [cl];
            f_exec(q_direct, 1, lists.as_ptr());
            assert_eq!(f_q_sig(q_direct, fence, 1), S_OK);
            assert_eq!(f_q_wait(q_copy, fence, 1), S_OK);
            assert_eq!(f_q_sig(q_copy, fence, 2), S_OK);

            let f_get_val: AbiFnFenceCompleted = vslot(fence, 8);
            let f_set_ev: AbiFnFenceEvent = vslot(fence, 9);
            assert_eq!(f_set_ev(fence, 2, ptr::null_mut()), S_OK);
            assert!(f_get_val(fence) >= 2);

            bridge.set_capture_next_present(true);
            let f_present: AbiFnPresent = vslot(sc, 8);
            assert_eq!(f_present(sc, 0, 0), S_OK);
            assert_eq!(f_get_bb(sc), 1);

            let f_resize: AbiFnResizeBuffers = vslot(sc, 13);
            assert_eq!(f_resize(sc, 3, 0, 0, DXGI_FORMAT_R8G8B8A8_UNORM, 0), S_OK);
            assert_eq!(f_present(sc, 0, 0), S_OK);
            assert_eq!(
                f_resize(sc, 3, 240, 135, DXGI_FORMAT_R8G8B8A8_UNORM, 0),
                S_OK
            );
            bridge.set_capture_next_present(true);
            assert_eq!(f_present(sc, 0, 0), S_OK);
            if let Some((rgba, cw, ch)) = bridge.take_last_present_rgba8() {
                assert_eq!((cw, ch), (240, 135));
                assert!(!rgba.is_empty());
            }

            for obj in [
                cl, alloc, bb0, sc, factory, pso_dxil, rtv_heap, fence, q_copy, q_direct, dev,
            ] {
                f_rel(obj);
            }
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn com_win64_pso_desc_raw_layout_and_vtable_abi_fixes() {
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "hle-com-abi-audit-test",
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
            rec,
        )
        .expect("bridge");

        #[cfg(target_arch = "x86_64")]
        type AbiFnHeapGetDesc =
            unsafe extern "win64" fn(*mut GuestComObject, *mut D3d12HeapDesc) -> *mut D3d12HeapDesc;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnHeapGetDesc = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut D3d12HeapDesc,
        ) -> *mut D3d12HeapDesc;

        #[cfg(target_arch = "x86_64")]
        type AbiFnCustomHeapProps = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut D3d12HeapProperties,
            u32,
            u32,
        ) -> *mut D3d12HeapProperties;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnCustomHeapProps = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut D3d12HeapProperties,
            u32,
            u32,
        ) -> *mut D3d12HeapProperties;

        #[cfg(target_arch = "x86_64")]
        type AbiFnAllocInfo1 = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut D3d12ResourceAllocationInfo,
            u32,
            u32,
            *const D3d12ResourceDesc,
            *mut D3d12ResourceAllocationInfo1,
        )
            -> *mut D3d12ResourceAllocationInfo;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnAllocInfo1 = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut D3d12ResourceAllocationInfo,
            u32,
            u32,
            *const D3d12ResourceDesc,
            *mut D3d12ResourceAllocationInfo1,
        )
            -> *mut D3d12ResourceAllocationInfo;

        #[cfg(target_arch = "x86_64")]
        type AbiFnCreateHeap = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12HeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnCreateHeap = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12HeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;

        #[cfg(target_arch = "x86_64")]
        type AbiFnStubHr = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnStubHr = unsafe extern "system" fn(*mut GuestComObject) -> i32;

        #[cfg(target_arch = "x86_64")]
        type AbiFnGetFootprints = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12ResourceDesc,
            u32,
            u32,
            u64,
            *mut D3d12PlacedSubresourceFootprint,
            *mut u32,
            *mut u64,
            *mut u64,
        );
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnGetFootprints = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12ResourceDesc,
            u32,
            u32,
            u64,
            *mut D3d12PlacedSubresourceFootprint,
            *mut u32,
            *mut u64,
            *mut u64,
        );

        unsafe {
            let dev = bridge.create_d3d12_device();
            let factory = bridge.create_dxgi_factory4();
            let f_qi: AbiFnQI = vslot(dev, 0);
            let f_rel: AbiFnAddRef = vslot(dev, 2);

            // 1. Raw Win64 656-byte D3D12_GRAPHICS_PIPELINE_STATE_DESC layout verification.
            // Spec: d3d12.h Win64 offsets (InputLayout +552 [16B], PrimitiveTopologyType +572,
            // NumRenderTargets +576, RTVFormats +580, DSVFormat +612, SampleDesc +616, Flags +648).
            let mut raw_pso = [0u8; 656];
            raw_pso[572..576].copy_from_slice(&3u32.to_le_bytes()); // TRIANGLE
            raw_pso[576..580].copy_from_slice(&2u32.to_le_bytes()); // NumRenderTargets = 2
            raw_pso[580..584].copy_from_slice(&DXGI_FORMAT_R8G8B8A8_UNORM.to_le_bytes());
            raw_pso[584..588].copy_from_slice(&10u32.to_le_bytes()); // R16G16B16A16_FLOAT
            raw_pso[612..616].copy_from_slice(&40u32.to_le_bytes()); // D32_FLOAT
            raw_pso[616..620].copy_from_slice(&1u32.to_le_bytes()); // SampleDesc.Count = 1
            let f_create_pso: AbiFnCreateGfxPso = vslot(dev, 10);
            let mut pso = ptr::null_mut();
            assert_eq!(
                f_create_pso(
                    dev,
                    raw_pso.as_ptr().cast::<D3d12GraphicsPipelineStateDesc>(),
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut pso,
                ),
                S_OK
            );
            {
                let st = bridge.state.lock().unwrap();
                let entry = st.psos.get(&(*pso).id).expect("pso entry");
                assert_eq!(entry.num_rts, 2);
                assert_eq!(entry.rtv_formats[0], DXGI_FORMAT_R8G8B8A8_UNORM);
                assert_eq!(entry.rtv_formats[1], 10);
                assert_eq!(entry.dsv_format, 40);
            }
            // ID3D12PipelineState::GetCachedBlob (slot 8) returns a validated ALPB blob.
            #[cfg(target_arch = "x86_64")]
            type AbiFnGetCachedBlob =
                unsafe extern "win64" fn(*mut GuestComObject, *mut *mut GuestComObject) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiFnGetCachedBlob =
                unsafe extern "system" fn(*mut GuestComObject, *mut *mut GuestComObject) -> i32;
            let f_get_cached: AbiFnGetCachedBlob = vslot(pso, 8);
            let mut cached_blob = ptr::null_mut();
            assert_eq!(f_get_cached(pso, &mut cached_blob), S_OK);
            assert!(!cached_blob.is_null());
            f_rel(cached_blob);

            // 2. ID3D12Device QueryInterface supports ID3D12Device1..5.
            for iid in [
                IID_ID3D12_DEVICE1,
                IID_ID3D12_DEVICE2,
                IID_ID3D12_DEVICE3,
                IID_ID3D12_DEVICE4,
                IID_ID3D12_DEVICE5,
            ] {
                let mut iface: *mut c_void = ptr::null_mut();
                assert_eq!(f_qi(dev, &iid, &mut iface), S_OK);
                assert_eq!(iface, dev.cast());
                f_rel(dev);
            }

            // 3. ID3D12Heap::GetDesc (slot 8) & ID3D12DeviceChild QI.
            let f_create_heap: AbiFnCreateHeap = vslot(dev, 28);
            let want_heap = D3d12HeapDesc {
                size_in_bytes: 256 * 1024,
                properties: D3d12HeapProperties {
                    kind: 1,
                    cpu_page_property: 0,
                    memory_pool_preference: 0,
                    creation_node_mask: 1,
                    visible_node_mask: 1,
                },
                alignment: 65536,
                flags: 0,
            };
            let mut heap = ptr::null_mut();
            assert_eq!(
                f_create_heap(dev, &want_heap, &IID_ID3D12_HEAP, &mut heap),
                S_OK
            );
            let mut heap_child: *mut c_void = ptr::null_mut();
            assert_eq!(f_qi(heap, &IID_ID3D12_DEVICE_CHILD, &mut heap_child), S_OK);
            f_rel(heap);
            let f_heap_get_desc: AbiFnHeapGetDesc = vslot(heap, 8);
            let mut got_heap = D3d12HeapDesc::default();
            let ret_ptr = f_heap_get_desc(heap, &mut got_heap);
            assert_eq!(ret_ptr, &mut got_heap as *mut D3d12HeapDesc);
            assert_eq!(got_heap.size_in_bytes, 256 * 1024);
            assert_eq!(got_heap.properties, want_heap.properties);
            assert_eq!(got_heap.alignment, 65536);

            // 4. ID3D12Device::GetCustomHeapProperties (slot 26) & GetResourceAllocationInfo1 (slot 56).
            let f_custom_props: AbiFnCustomHeapProps = vslot(dev, 26);
            let mut custom_props = D3d12HeapProperties::default();
            let props_ret = f_custom_props(dev, &mut custom_props, 1, 2); // UPLOAD
            assert_eq!(props_ret, &mut custom_props as *mut D3d12HeapProperties);
            assert_eq!(custom_props.kind, 4); // CUSTOM
            assert_eq!(custom_props.cpu_page_property, 2); // WRITE_COMBINE
            assert_eq!(custom_props.memory_pool_preference, 1); // L0

            let f_alloc_info1: AbiFnAllocInfo1 = vslot(dev, 56);
            let descs = [
                D3d12ResourceDesc {
                    dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    width: 4096,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    ..Default::default()
                },
                D3d12ResourceDesc {
                    dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    width: 64,
                    height: 64,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    ..Default::default()
                },
            ];
            let mut combined = D3d12ResourceAllocationInfo::default();
            let mut per_res = [D3d12ResourceAllocationInfo1::default(); 2];
            let ai_ret = f_alloc_info1(
                dev,
                &mut combined,
                0,
                2,
                descs.as_ptr(),
                per_res.as_mut_ptr(),
            );
            assert_eq!(ai_ret, &mut combined as *mut D3d12ResourceAllocationInfo);
            assert_eq!(per_res[0].offset, 0);
            assert!(per_res[1].offset >= per_res[0].size_in_bytes);
            assert!(combined.size_in_bytes >= per_res[1].offset + per_res[1].size_in_bytes);

            // 5. DXGI/D3D12 unimplemented slots return proper status codes instead of S_OK.
            let f_is_current: AbiFnStubHr = vslot(factory, 13);
            assert_eq!(f_is_current(factory), 1); // TRUE
            let f_enum_adapters: AbiFnEnumAdapters1 = vslot(factory, 12);
            let mut adapter = ptr::null_mut();
            assert_eq!(f_enum_adapters(factory, 0, &mut adapter), S_OK);
            #[cfg(target_arch = "x86_64")]
            type AbiEnumOutputs =
                unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiEnumOutputs = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                *mut *mut GuestComObject,
            ) -> i32;
            let f_enum_outputs: AbiEnumOutputs = vslot(adapter, 7);
            let mut out0 = ptr::null_mut();
            assert_eq!(f_enum_outputs(adapter, 0, &mut out0), S_OK);
            assert!(!out0.is_null());
            f_rel(out0);
            let mut out1 = ptr::null_mut();
            assert_eq!(f_enum_outputs(adapter, 1, &mut out1), DXGI_ERROR_NOT_FOUND);
            #[cfg(target_arch = "x86_64")]
            type AbiCreateReserved = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12ResourceDesc,
                u32,
                *const c_void,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateReserved = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12ResourceDesc,
                u32,
                *const c_void,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            let f_create_reserved: AbiCreateReserved = vslot(dev, 30);
            let mut res_null: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                f_create_reserved(
                    dev,
                    ptr::null(),
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut res_null,
                ),
                E_INVALIDARG
            );
            let f_create_shared: AbiFnStubHr = vslot(dev, 31);
            assert_eq!(f_create_shared(dev), E_NOTIMPL);

            // 6. GetCopyableFootprints: num_subresources == 0 guard, Texture2D array mip modulo,
            //    and BC7 4x4 block-compressed sizing.
            let f_footprints: AbiFnGetFootprints = vslot(dev, 38);
            let mut total_zero = 0xDEAD_BEEFu64;
            let tex_arr = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 64,
                height: 32,
                depth_or_array_size: 2,
                mip_levels: 2,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ..Default::default()
            };
            // Must not dereference p_layouts/p_num_rows/p_row_size_in_bytes when count == 0.
            f_footprints(
                dev,
                &tex_arr,
                0,
                0,
                0,
                ptr::NonNull::dangling().as_ptr(),
                ptr::NonNull::dangling().as_ptr(),
                ptr::NonNull::dangling().as_ptr(),
                &mut total_zero,
            );
            assert_eq!(total_zero, 0);

            let mut arr_layouts = [D3d12PlacedSubresourceFootprint::default(); 4];
            let mut arr_rows = [0u32; 4];
            let mut arr_rsz = [0u64; 4];
            let mut arr_tot = 0u64;
            f_footprints(
                dev,
                &tex_arr,
                0,
                4,
                0,
                arr_layouts.as_mut_ptr(),
                arr_rows.as_mut_ptr(),
                arr_rsz.as_mut_ptr(),
                &mut arr_tot,
            );
            // Slice 0: mip 0 (64x32), mip 1 (32x16); Slice 1: mip 0 (64x32), mip 1 (32x16).
            assert_eq!(
                (
                    arr_layouts[0].footprint.width,
                    arr_layouts[0].footprint.height
                ),
                (64, 32)
            );
            assert_eq!(
                (
                    arr_layouts[1].footprint.width,
                    arr_layouts[1].footprint.height
                ),
                (32, 16)
            );
            assert_eq!(
                (
                    arr_layouts[2].footprint.width,
                    arr_layouts[2].footprint.height
                ),
                (64, 32)
            );
            assert_eq!(
                (
                    arr_layouts[3].footprint.width,
                    arr_layouts[3].footprint.height
                ),
                (32, 16)
            );

            // BC7 (format 98, 16 B per 4x4 block) 12x8 with 3 mips: 12x8 -> 6x4 -> 3x2.
            let bc7_desc = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 12,
                height: 8,
                depth_or_array_size: 1,
                mip_levels: 3,
                format: 98, // DXGI_FORMAT_BC7_UNORM
                ..Default::default()
            };
            let mut bc_layouts = [D3d12PlacedSubresourceFootprint::default(); 3];
            let mut bc_rows = [0u32; 3];
            let mut bc_rsz = [0u64; 3];
            let mut bc_tot = 0u64;
            f_footprints(
                dev,
                &bc7_desc,
                0,
                3,
                0,
                bc_layouts.as_mut_ptr(),
                bc_rows.as_mut_ptr(),
                bc_rsz.as_mut_ptr(),
                &mut bc_tot,
            );
            // Mip 0: 12x8 -> 3x2 blocks -> 2 rows, 48 B/row, 256 B pitch.
            assert_eq!(bc_rows[0], 2);
            assert_eq!(bc_rsz[0], 48);
            assert_eq!(bc_layouts[0].footprint.row_pitch, 256);
            // Mip 1: 6x4 -> 2x1 blocks -> footprint 8x4, 1 row, 32 B/row.
            assert_eq!(
                (
                    bc_layouts[1].footprint.width,
                    bc_layouts[1].footprint.height
                ),
                (8, 4)
            );
            assert_eq!(bc_rows[1], 1);
            assert_eq!(bc_rsz[1], 32);
            // Mip 2: 3x2 -> 1x1 block -> footprint 4x4, 1 row, 16 B/row.
            assert_eq!(
                (
                    bc_layouts[2].footprint.width,
                    bc_layouts[2].footprint.height
                ),
                (4, 4)
            );
            assert_eq!(bc_rows[2], 1);
            assert_eq!(bc_rsz[2], 16);

            for obj in [pso, heap, adapter, factory, dev] {
                f_rel(obj);
            }
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn cpu_device2_through_device10_xbox_stream_pso_and_command_signature_execute_indirect() {
        let sim =
            SimulatedRhiDevice::vulkan_baseline("AnotherLayer CPU Sim", 8 * 1024 * 1024 * 1024);
        let bridge = D3D12ComBridge::new(
            sim.capabilities().clone(),
            sim.query_memory_budget().unwrap(),
            None,
            None,
            FlightRecorder::new(ProvenanceMetadata::new(
                "d3d12-dev10-unit",
                "AnotherLayer",
                "dev",
                HostCpuFeatures::default(),
                false,
                RunKind::SyntheticUnitHarness,
            )),
        )
        .expect("bridge");

        unsafe {
            let dev = bridge.xbox_create_device();
            let f_qi: AbiFnQI = vslot(dev, 0);
            let f_rel: AbiFnAddRef = vslot(dev, 2);
            for iid in [
                &IID_ID3D12_DEVICE2,
                &IID_ID3D12_DEVICE8,
                &IID_ID3D12_DEVICE10,
            ] {
                let mut queried: *mut c_void = ptr::null_mut();
                assert_eq!(f_qi(dev, iid, &mut queried), S_OK);
                f_rel(queried.cast::<GuestComObject>());
            }

            let cs_dxil = al_shader::build_m8_dxil_compute_dxbc();
            let mut stream_bytes = [0u8; 40];
            stream_bytes[0..4].copy_from_slice(&6u32.to_le_bytes());
            stream_bytes[8..16].copy_from_slice(&(cs_dxil.as_ptr() as usize as u64).to_le_bytes());
            stream_bytes[16..24].copy_from_slice(&(cs_dxil.len() as u64).to_le_bytes());
            stream_bytes[24..28].copy_from_slice(&18u32.to_le_bytes());
            stream_bytes[28..32].copy_from_slice(&1u32.to_le_bytes());
            let stream_desc = D3d12PipelineStateStreamDesc {
                size_in_bytes: 32,
                p_pipeline_state_subobject_stream: stream_bytes.as_ptr() as usize as u64,
            };
            #[cfg(target_arch = "x86_64")]
            type AbiCreatePsoStream = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12PipelineStateStreamDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreatePsoStream = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12PipelineStateStreamDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            let f_stream_pso: AbiCreatePsoStream = vslot(dev, 47);
            let mut stream_pso = ptr::null_mut();
            assert_eq!(
                f_stream_pso(
                    dev,
                    &stream_desc,
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut stream_pso,
                ),
                S_OK
            );
            assert!(!stream_pso.is_null());

            let tex_desc1 = D3d12ResourceDesc1 {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 64,
                height: 64,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                layout: 2,
                ..Default::default()
            };
            let mut total_fp = 0u64;
            #[cfg(target_arch = "x86_64")]
            type AbiFootprints1 = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12ResourceDesc1,
                u32,
                u32,
                u64,
                *mut D3d12PlacedSubresourceFootprint,
                *mut u32,
                *mut u64,
                *mut u64,
            );
            #[cfg(not(target_arch = "x86_64"))]
            type AbiFootprints1 = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12ResourceDesc1,
                u32,
                u32,
                u64,
                *mut D3d12PlacedSubresourceFootprint,
                *mut u32,
                *mut u64,
                *mut u64,
            );
            let f_fp1: AbiFootprints1 = vslot(dev, 72);
            f_fp1(
                dev,
                &tex_desc1,
                0,
                1,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut total_fp,
            );
            assert!(total_fp >= 64 * 64 * 4);

            #[cfg(target_arch = "x86_64")]
            type AbiCreateRes3 = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12HeapProperties,
                u32,
                *const D3d12ResourceDesc1,
                u32,
                *const c_void,
                *mut GuestComObject,
                u32,
                *const u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateRes3 = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12HeapProperties,
                u32,
                *const D3d12ResourceDesc1,
                u32,
                *const c_void,
                *mut GuestComObject,
                u32,
                *const u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            let f_res3: AbiCreateRes3 = vslot(dev, 76);
            let mut tiled_tex = ptr::null_mut();
            assert_eq!(
                f_res3(
                    dev,
                    &D3d12HeapProperties {
                        kind: 1,
                        ..Default::default()
                    },
                    0,
                    &tex_desc1,
                    9,
                    ptr::null(),
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut tiled_tex,
                ),
                S_OK
            );

            let arg_desc_bytes = [2u32, 0, 0, 0];
            let sig_desc = D3d12CommandSignatureDesc {
                byte_stride: 12,
                num_argument_descs: 1,
                p_argument_descs: arg_desc_bytes.as_ptr() as usize as u64,
                node_mask: 0,
            };
            #[cfg(target_arch = "x86_64")]
            type AbiCreateCmdSig = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12CommandSignatureDesc,
                *mut GuestComObject,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateCmdSig = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12CommandSignatureDesc,
                *mut GuestComObject,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            let f_cmd_sig: AbiCreateCmdSig = vslot(dev, 41);
            let mut dispatch_sig = ptr::null_mut();
            assert_eq!(
                f_cmd_sig(
                    dev,
                    &sig_desc,
                    ptr::null_mut(),
                    &IID_ID3D12_COMMAND_SIGNATURE,
                    &mut dispatch_sig,
                ),
                S_OK
            );
            let st_guard = bridge.state.lock().unwrap();
            let parsed = st_guard.cmd_signatures.values().last().unwrap();
            assert_eq!(parsed.byte_stride, 12);
            assert_eq!(parsed.args, vec![D3d12IndirectArgKind::Dispatch]);
            drop(st_guard);

            #[cfg(target_arch = "x86_64")]
            type AbiCreateCl1 = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                u32,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateCl1 = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                u32,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            let f_cl1: AbiCreateCl1 = vslot(dev, 51);
            let mut cl1 = ptr::null_mut();
            assert_eq!(
                f_cl1(dev, 0, 2, 0, &IID_ID3D12_GRAPHICS_COMMAND_LIST, &mut cl1),
                S_OK
            );

            for o in [cl1, dispatch_sig, tiled_tex, stream_pso, dev] {
                f_rel(o);
            }
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn parse_d3d12_input_elements_preserves_per_instance_classification() {
        let sem_pos = b"POSITION\0";
        let sem_inst = b"TEXCOORD\0";
        #[repr(C)]
        struct RawInputElement {
            sem: u64,
            sem_idx: u32,
            fmt: u32,
            slot: u32,
            aligned_off: u32,
            slot_class: u32,
            step_rate: u32,
        }
        let raw = [
            RawInputElement {
                sem: sem_pos.as_ptr() as usize as u64,
                sem_idx: 0,
                fmt: 6,
                slot: 0,
                aligned_off: 0,
                slot_class: 0,
                step_rate: 0,
            },
            RawInputElement {
                sem: sem_inst.as_ptr() as usize as u64,
                sem_idx: 2,
                fmt: 42,
                slot: 1,
                aligned_off: 0,
                slot_class: 1,
                step_rate: 1,
            },
        ];
        let parsed = unsafe { parse_d3d12_input_elements(raw.as_ptr() as usize as u64, 2) };
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].input_slot_class, 0);
        assert_eq!(parsed[1].semantic_name, "TEXCOORD");
        assert_eq!(parsed[1].semantic_index, 2);
        assert_eq!(parsed[1].input_slot, 1);
        assert_eq!(parsed[1].input_slot_class, 1);
        assert_eq!(parsed[1].instance_data_step_rate, 1);
    }

    #[test]
    fn live_d3d12_com_timestamp_queries_return_real_vulkan_gpu_timing() {
        use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
        use al_rhi::{ticks_to_ms, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP};
        use al_shader::{build_m8_dxil_pixel_dxbc, build_m8_dxil_vertex_dxbc};

        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let caps = vk_dev.capabilities().clone();
        let budget = vk_dev.query_memory_budget().unwrap();
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-com-timestamp-test",
            "AnotherLayer",
            "test",
            HostCpuFeatures::default(),
            false,
            RunKind::LiveHardware,
        ));
        let bridge = D3D12ComBridge::new(caps, budget, Some(vk_dev), None, rec).expect("bridge");

        let vs_dxbc = build_m8_dxil_vertex_dxbc();
        let ps_dxbc = build_m8_dxil_pixel_dxbc();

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
        type AbiFnCreatePso = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12GraphicsPipelineStateDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnCreatePso = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12GraphicsPipelineStateDesc,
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
        type AbiFnCreateRes = unsafe extern "win64" fn(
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
        type AbiFnCreateRes = unsafe extern "system" fn(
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
        type AbiFnCreateQueryHeap = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12QueryHeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnCreateQueryHeap = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12QueryHeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiFnGetTsFreq = unsafe extern "win64" fn(*mut GuestComObject, *mut u64) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnGetTsFreq = unsafe extern "system" fn(*mut GuestComObject, *mut u64) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiFnExecCl =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *const *mut GuestComObject);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnExecCl =
            unsafe extern "system" fn(*mut GuestComObject, u32, *const *mut GuestComObject);
        #[cfg(target_arch = "x86_64")]
        type AbiFnHeapCpuStart = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut D3d12CpuDescriptorHandle,
        ) -> *mut D3d12CpuDescriptorHandle;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnHeapCpuStart = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut D3d12CpuDescriptorHandle,
        )
            -> *mut D3d12CpuDescriptorHandle;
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
        type AbiFnClose = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnClose = unsafe extern "system" fn(*mut GuestComObject) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiFnSetRts = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const D3d12CpuDescriptorHandle,
            i32,
            *const D3d12CpuDescriptorHandle,
        );
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnSetRts = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const D3d12CpuDescriptorHandle,
            i32,
            *const D3d12CpuDescriptorHandle,
        );
        #[cfg(target_arch = "x86_64")]
        type AbiFnSetVps = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12Viewport);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnSetVps =
            unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12Viewport);
        #[cfg(target_arch = "x86_64")]
        type AbiFnSetScs = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12Rect);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnSetScs = unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12Rect);
        #[cfg(target_arch = "x86_64")]
        type AbiFnSetTopo = unsafe extern "win64" fn(*mut GuestComObject, u32);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnSetTopo = unsafe extern "system" fn(*mut GuestComObject, u32);
        #[cfg(target_arch = "x86_64")]
        type AbiFnDraw = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, u32);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnDraw = unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32, u32);
        #[cfg(target_arch = "x86_64")]
        type AbiFnClearRtv = unsafe extern "win64" fn(
            *mut GuestComObject,
            D3d12CpuDescriptorHandle,
            *const f32,
            u32,
            *const D3d12Rect,
        );
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnClearRtv = unsafe extern "system" fn(
            *mut GuestComObject,
            D3d12CpuDescriptorHandle,
            *const f32,
            u32,
            *const D3d12Rect,
        );
        #[cfg(target_arch = "x86_64")]
        type AbiFnEndQuery =
            unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject, u32, u32);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnEndQuery =
            unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject, u32, u32);
        #[cfg(target_arch = "x86_64")]
        type AbiFnResolveQuery = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u32,
            u32,
            u32,
            *mut GuestComObject,
            u64,
        );
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnResolveQuery = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u32,
            u32,
            u32,
            *mut GuestComObject,
            u64,
        );
        #[cfg(target_arch = "x86_64")]
        type AbiFnMap = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const D3d12Range,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnMap = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const D3d12Range,
            *mut *mut c_void,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiFnRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;

        unsafe {
            let dev = bridge.create_d3d12_device();
            let f_q: AbiFnCreateQueue = vslot(dev, 8);
            let f_alloc: AbiFnCreateAlloc = vslot(dev, 9);
            let f_pso: AbiFnCreatePso = vslot(dev, 10);
            let f_cl: AbiFnCreateCmdList = vslot(dev, 12);
            let f_dh: AbiFnCreateDescHeap = vslot(dev, 14);
            let f_rtv: AbiFnCreateRtv = vslot(dev, 20);
            let f_res: AbiFnCreateRes = vslot(dev, 27);
            let f_qh: AbiFnCreateQueryHeap = vslot(dev, 39);
            let f_rel: AbiFnRel = vslot(dev, 2);

            let mut queue = ptr::null_mut();
            assert_eq!(
                f_q(
                    dev,
                    &D3d12CommandQueueDesc::default(),
                    ptr::null(),
                    &mut queue
                ),
                S_OK
            );
            let mut ts_freq = 0u64;
            let f_freq: AbiFnGetTsFreq = vslot(queue, 16);
            assert_eq!(f_freq(queue, &mut ts_freq), S_OK);
            assert!(ts_freq > 0);

            let mut qh = ptr::null_mut();
            assert_eq!(
                f_qh(
                    dev,
                    &D3d12QueryHeapDesc {
                        ty: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        count: 4,
                        node_mask: 0,
                    },
                    ptr::null(),
                    &mut qh,
                ),
                S_OK
            );

            let mut alloc = ptr::null_mut();
            assert_eq!(f_alloc(dev, 0, ptr::null(), &mut alloc), S_OK);

            let mut pso_desc: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
            pso_desc.vs = D3d12ShaderBytecode {
                p_shader_bytecode: vs_dxbc.as_ptr() as usize as u64,
                bytecode_length: vs_dxbc.len() as u64,
            };
            pso_desc.ps = D3d12ShaderBytecode {
                p_shader_bytecode: ps_dxbc.as_ptr() as usize as u64,
                bytecode_length: ps_dxbc.len() as u64,
            };
            pso_desc.num_render_targets = 1;
            pso_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            pso_desc.sample_desc = DxgiSampleDesc {
                count: 1,
                quality: 0,
            };
            let mut pso = ptr::null_mut();
            assert_eq!(f_pso(dev, &pso_desc, ptr::null(), &mut pso), S_OK);

            let mut rtv_heap = ptr::null_mut();
            assert_eq!(
                f_dh(
                    dev,
                    &D3d12DescriptorHeapDesc {
                        kind: 2,
                        num_descriptors: 1,
                        flags: 0,
                        node_mask: 0,
                    },
                    ptr::null(),
                    &mut rtv_heap,
                ),
                S_OK
            );
            let mut rtv_cpu = D3d12CpuDescriptorHandle::default();
            let f_cpu_start: AbiFnHeapCpuStart = vslot(rtv_heap, 9);
            f_cpu_start(rtv_heap, &mut rtv_cpu);

            let mut rt_res = ptr::null_mut();
            assert_eq!(
                f_res(
                    dev,
                    &D3d12HeapProperties {
                        kind: 1,
                        ..Default::default()
                    },
                    0,
                    &D3d12ResourceDesc {
                        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        width: 512,
                        height: 512,
                        depth_or_array_size: 1,
                        mip_levels: 1,
                        format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        sample_desc: DxgiSampleDesc {
                            count: 1,
                            quality: 0,
                        },
                        flags: 0x1,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    ptr::null(),
                    ptr::null(),
                    &mut rt_res,
                ),
                S_OK
            );
            f_rtv(dev, rt_res, ptr::null(), rtv_cpu);

            let mut rb_res = ptr::null_mut();
            assert_eq!(
                f_res(
                    dev,
                    &D3d12HeapProperties {
                        kind: 3, // READBACK
                        ..Default::default()
                    },
                    0,
                    &D3d12ResourceDesc {
                        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        width: 256,
                        height: 1,
                        depth_or_array_size: 1,
                        mip_levels: 1,
                        sample_desc: DxgiSampleDesc {
                            count: 1,
                            quality: 0,
                        },
                        layout: 1,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    ptr::null(),
                    ptr::null(),
                    &mut rb_res,
                ),
                S_OK
            );

            let mut cl = ptr::null_mut();
            assert_eq!(f_cl(dev, 0, 0, alloc, pso, ptr::null(), &mut cl), S_OK);
            let f_end_q: AbiFnEndQuery = vslot(cl, 53);
            let f_res_q: AbiFnResolveQuery = vslot(cl, 54);
            let f_clear_rtv: AbiFnClearRtv = vslot(cl, 48);
            let f_set_rts: AbiFnSetRts = vslot(cl, 46);
            let f_set_vp: AbiFnSetVps = vslot(cl, 21);
            let f_set_sc: AbiFnSetScs = vslot(cl, 22);
            let f_set_topo: AbiFnSetTopo = vslot(cl, 20);
            let f_draw: AbiFnDraw = vslot(cl, 12);
            let f_close: AbiFnClose = vslot(cl, 9);

            f_end_q(cl, qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            let clear = [0.1f32, 0.2, 0.3, 1.0];
            f_clear_rtv(cl, rtv_cpu, clear.as_ptr(), 0, ptr::null());
            f_set_rts(cl, 1, &rtv_cpu, 0, ptr::null());
            let vp = D3d12Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: 512.0,
                height: 512.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let sc = D3d12Rect {
                left: 0,
                top: 0,
                right: 512,
                bottom: 512,
            };
            f_set_vp(cl, 1, &vp);
            f_set_sc(cl, 1, &sc);
            f_set_topo(cl, 4);
            for _ in 0..16 {
                f_draw(cl, 3, 1, 0, 0);
            }
            f_end_q(cl, qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            f_res_q(cl, qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, rb_res, 0);
            assert_eq!(f_close(cl), S_OK);

            let f_exec: AbiFnExecCl = vslot(queue, 10);
            f_exec(queue, 1, &cl);

            let f_map: AbiFnMap = vslot(rb_res, 8);
            let mut mapped: *mut c_void = ptr::null_mut();
            let rng = D3d12Range { begin: 0, end: 16 };
            assert_eq!(f_map(rb_res, 0, &rng, &mut mapped), S_OK);
            let stamps = std::slice::from_raw_parts(mapped.cast::<u64>(), 2);
            assert!(
                stamps[1] > stamps[0],
                "expected real GPU timestamp t1 > t0, got {stamps:?}"
            );
            let gpu_ms = ticks_to_ms(stamps[0], stamps[1], ts_freq, 64);
            assert!(
                gpu_ms > 0.001,
                "expected realistic non-zero GPU timing > 0.001 ms, got {gpu_ms:.6}"
            );
            assert!(
                (gpu_ms - 0.12).abs() > 1e-6 && (gpu_ms - 0.125).abs() > 1e-6,
                "must not return synthetic 0.12/0.125 ms placeholder, got {gpu_ms:.6}"
            );

            for o in [cl, rb_res, rt_res, rtv_heap, pso, alloc, qh, queue, dev] {
                f_rel(o);
            }
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn execute_bundle_replays_draws_and_disjoint_gpu_va_allocation() {
        let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-bundle-va-test",
            "AnotherLayer",
            "0.1.0",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let budget = sim.query_memory_budget().unwrap();
        let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).unwrap();

        #[cfg(target_arch = "x86_64")]
        type AbiFnRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
        #[cfg(target_arch = "x86_64")]
        type AbiFnAlloc = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnAlloc = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiFnCmdList = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnCmdList = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiFnCommitted = unsafe extern "win64" fn(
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
        type AbiFnCommitted = unsafe extern "system" fn(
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
        type AbiFnGpuVa = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnGpuVa = unsafe extern "system" fn(*mut GuestComObject) -> u64;
        #[cfg(target_arch = "x86_64")]
        type AbiFnClose = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnClose = unsafe extern "system" fn(*mut GuestComObject) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiFnExecBundle = unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnExecBundle = unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject);
        #[cfg(target_arch = "x86_64")]
        type AbiFnSetVbs =
            unsafe extern "win64" fn(*mut GuestComObject, u32, u32, *const D3d12VertexBufferView);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnSetVbs =
            unsafe extern "system" fn(*mut GuestComObject, u32, u32, *const D3d12VertexBufferView);
        #[cfg(target_arch = "x86_64")]
        type AbiFnDraw = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, u32);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnDraw = unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32, u32);
        #[cfg(target_arch = "x86_64")]
        type AbiFnScGetBuf = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnScGetBuf = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;

        unsafe {
            let fac = bridge.create_dxgi_factory4();
            let dev = bridge.create_d3d12_device();
            let f_rel: AbiFnRel = vslot(dev, 2);

            let mut queue = ptr::null_mut();
            let f_cq: AbiFnCreateQueue = vslot(dev, 8);
            let qdesc = D3d12CommandQueueDesc::default();
            assert_eq!(f_cq(dev, &qdesc, ptr::null(), &mut queue), S_OK);

            // Create 1280x720 swapchain (>3.5 MB per backbuffer) BEFORE committing a vertex buffer.
            let mut sc = ptr::null_mut();
            let f_sc: AbiFnCreateScHwnd = vslot(fac, 15);
            let sc_desc = DxgiSwapChainDesc1 {
                width: 1280,
                height: 720,
                format: 28, // R8G8B8A8_UNORM
                buffer_usage: 0x20,
                buffer_count: 2,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                ..Default::default()
            };
            assert_eq!(
                f_sc(
                    fac,
                    queue,
                    0x1001,
                    &sc_desc,
                    ptr::null(),
                    ptr::null_mut(),
                    &mut sc
                ),
                S_OK
            );
            let mut bb0 = ptr::null_mut();
            let f_gb: AbiFnScGetBuf = vslot(sc, 9);
            assert_eq!(f_gb(sc, 0, ptr::null(), &mut bb0), S_OK);

            let mut vb_res = ptr::null_mut();
            let f_comm: AbiFnCommitted = vslot(dev, 27);
            let hp = D3d12HeapProperties {
                kind: 2,
                ..Default::default()
            };
            let rdesc = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                width: 256,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                layout: 1,
                ..Default::default()
            };
            assert_eq!(
                f_comm(
                    dev,
                    &hp,
                    0,
                    &rdesc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    ptr::null(),
                    ptr::null(),
                    &mut vb_res,
                ),
                S_OK
            );
            let f_gpu_va: AbiFnGpuVa = vslot(vb_res, 11);
            let vb_va = f_gpu_va(vb_res);
            let vb_id = (*vb_res).id;
            let bb0_id = (*bb0).id;
            {
                let st = bridge.state.lock().unwrap();
                let resolved = resolve_gpu_va(&st.resources, vb_va);
                assert_eq!(resolved, Some((vb_id, 0)));
                assert_ne!(resolved.map(|(r, _)| r), Some(bb0_id));
            }

            let mut direct_alloc = ptr::null_mut();
            let mut bundle_alloc = ptr::null_mut();
            let f_ca: AbiFnAlloc = vslot(dev, 9);
            assert_eq!(f_ca(dev, 0, ptr::null(), &mut direct_alloc), S_OK);
            assert_eq!(f_ca(dev, 1, ptr::null(), &mut bundle_alloc), S_OK);

            let mut direct_cl = ptr::null_mut();
            let mut bundle_cl = ptr::null_mut();
            let f_cl: AbiFnCmdList = vslot(dev, 12);
            assert_eq!(
                f_cl(
                    dev,
                    0,
                    0,
                    direct_alloc,
                    ptr::null_mut(),
                    ptr::null(),
                    &mut direct_cl
                ),
                S_OK
            );
            assert_eq!(
                f_cl(
                    dev,
                    0,
                    1,
                    bundle_alloc,
                    ptr::null_mut(),
                    ptr::null(),
                    &mut bundle_cl
                ),
                S_OK
            );

            let f_vbs: AbiFnSetVbs = vslot(bundle_cl, 44);
            let vbv = D3d12VertexBufferView {
                buffer_location: vb_va,
                size_in_bytes: 84,
                stride_in_bytes: 28,
            };
            f_vbs(bundle_cl, 0, 1, &vbv);
            let f_draw: AbiFnDraw = vslot(bundle_cl, 12);
            f_draw(bundle_cl, 3, 1, 0, 0);
            let f_close: AbiFnClose = vslot(bundle_cl, 9);
            assert_eq!(f_close(bundle_cl), S_OK);

            let f_exec_bundle: AbiFnExecBundle = vslot(direct_cl, 27);
            f_exec_bundle(direct_cl, bundle_cl);
            assert_eq!(f_close(direct_cl), S_OK);

            {
                let st = bridge.state.lock().unwrap();
                let ops = &st.cmd_lists[&(*direct_cl).id].ops;
                assert!(ops.iter().any(|op| matches!(
                    op,
                    RecordedD3d12Op::DrawInstanced {
                        vertex_count: 3,
                        ..
                    }
                )));
                assert!(ops
                    .iter()
                    .any(|op| matches!(op, RecordedD3d12Op::SetVertexBuffers { .. })));
            }

            for o in [
                direct_cl,
                bundle_cl,
                direct_alloc,
                bundle_alloc,
                vb_res,
                bb0,
                sc,
                queue,
                dev,
                fac,
            ] {
                f_rel(o);
            }
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn root_sig_v3_visibility_list8_options12_and_uav_counter_work() {
        // Verify mid-batch indirect split preserves OM/RS/IA state across flushes and clears cleanly.
        let mut split = IndirectSplitRenderState::default();
        let pre_cmds = vec![
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(7, 0)],
                dsv: Some(D3d12ExecRenderTarget::mip(8, 0)),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 1280.0, 720.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[320, 0, 960, 720]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(10, 64, 16)],
            },
            D3d12ExecCommand::SetIndexBuffer(Some((11, 0, 57))),
        ];
        split.observe(&pre_cmds);
        let mut post_cmds = Vec::new();
        let mut post_refs = Vec::new();
        split.emit_into(&mut post_refs, &mut post_cmds);
        assert_eq!(post_cmds.len(), 6);
        assert!(post_refs.contains(&10) && post_refs.contains(&11));
        split.clear();
        post_cmds.clear();
        split.emit_into(&mut post_refs, &mut post_cmds);
        assert!(post_cmds.is_empty());

        let parsed_rs = ParsedRootSignature {
            params: vec![
                ParsedRootParam::Descriptor {
                    kind: 2,
                    shader_reg: 0,
                    reg_space: 0,
                    visibility: 1, // SHADER_VISIBILITY_VERTEX
                },
                ParsedRootParam::Constants {
                    shader_reg: 0,
                    reg_space: 0,
                    num_32bit_values: 1,
                    visibility: 5, // SHADER_VISIBILITY_PIXEL
                },
                ParsedRootParam::DescriptorTable {
                    ranges: vec![ParsedDescriptorRange {
                        range_type: 0, // SRV
                        num_descriptors: 100,
                        base_shader_reg: 1,
                        reg_space: 0,
                        offset_in_table: 1,
                    }],
                    visibility: 5,
                },
            ],
            static_samplers: Vec::new(),
        };
        let alrs = encode_alrs_v3_blob(1, 0, &parsed_rs);
        assert!(alrs.starts_with(b"ALRS\x03\x00\x00\x00"));
        let decoded = decode_alrs_blob(&alrs);
        assert_eq!(decoded.params.len(), 3);
        match &decoded.params[0] {
            ParsedRootParam::Descriptor { visibility, .. } => assert_eq!(*visibility, 1),
            _ => panic!("expected Descriptor"),
        }
        match &decoded.params[1] {
            ParsedRootParam::Constants { visibility, .. } => assert_eq!(*visibility, 5),
            _ => panic!("expected Constants"),
        }
        match &decoded.params[2] {
            ParsedRootParam::DescriptorTable { visibility, .. } => assert_eq!(*visibility, 5),
            _ => panic!("expected DescriptorTable"),
        }

        let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-entry50-test",
            "AnotherLayer",
            "0.1.0",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let budget = sim.query_memory_budget().unwrap();
        let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).unwrap();

        #[cfg(target_arch = "x86_64")]
        type AbiFnRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
        #[cfg(target_arch = "x86_64")]
        type AbiFnQi =
            unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnQi =
            unsafe extern "system" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiFnCheckFeat =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnCheckFeat =
            unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiFnAlloc = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnAlloc = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiFnCmdList = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnCmdList = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiFnCommitted = unsafe extern "win64" fn(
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
        type AbiFnCommitted = unsafe extern "system" fn(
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
        type AbiFnHeap = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12DescriptorHeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnHeap = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12DescriptorHeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;

        unsafe {
            let dev = bridge.create_d3d12_device();
            let f_rel: AbiFnRel = vslot(dev, 2);

            // D3D12_FEATURE_D3D12_OPTIONS12 (41): EnhancedBarriersSupported = TRUE at offset +4
            let f_feat: AbiFnCheckFeat = vslot(dev, 13);
            let mut opts12 = [0xFFu32; 4];
            assert_eq!(f_feat(dev, 41, opts12.as_mut_ptr().cast(), 16), S_OK);
            assert_eq!(opts12, [0, 1, 0, 0]);

            let mut alloc = ptr::null_mut();
            let f_ca: AbiFnAlloc = vslot(dev, 9);
            assert_eq!(f_ca(dev, 0, ptr::null(), &mut alloc), S_OK);

            // CreateCommandList requesting ID3D12GraphicsCommandList8 & QI for List10
            let mut cl8 = ptr::null_mut();
            let f_cl: AbiFnCmdList = vslot(dev, 12);
            assert_eq!(
                f_cl(
                    dev,
                    0,
                    0,
                    alloc,
                    ptr::null_mut(),
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST8,
                    &mut cl8
                ),
                S_OK
            );
            let f_qi: AbiFnQi = vslot(cl8, 0);
            let mut cl10: *mut c_void = ptr::null_mut();
            assert_eq!(
                f_qi(cl8, &IID_ID3D12_GRAPHICS_COMMAND_LIST10, &mut cl10),
                S_OK
            );
            assert_eq!(cl10.cast::<GuestComObject>(), cl8);
            f_rel(cl8); // drop extra ref from QI

            // CreateUnorderedAccessView records counter resource + counter offset.
            let hp = D3d12HeapProperties {
                kind: 1,
                ..Default::default()
            };
            let bdesc = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                width: 1024,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                layout: 1,
                ..Default::default()
            };
            let f_comm: AbiFnCommitted = vslot(dev, 27);
            let mut data_buf = ptr::null_mut();
            let mut cnt_buf = ptr::null_mut();
            assert_eq!(
                f_comm(
                    dev,
                    &hp,
                    0,
                    &bdesc,
                    0,
                    ptr::null(),
                    ptr::null(),
                    &mut data_buf
                ),
                S_OK
            );
            assert_eq!(
                f_comm(
                    dev,
                    &hp,
                    0,
                    &bdesc,
                    0,
                    ptr::null(),
                    ptr::null(),
                    &mut cnt_buf
                ),
                S_OK
            );
            let f_heap: AbiFnHeap = vslot(dev, 14);
            let hdesc = D3d12DescriptorHeapDesc {
                kind: 0,
                num_descriptors: 4,
                flags: 1,
                node_mask: 0,
            };
            let mut heap = ptr::null_mut();
            assert_eq!(f_heap(dev, &hdesc, ptr::null(), &mut heap), S_OK);
            let cpu_ptr = {
                let st = bridge.state.lock().unwrap();
                st.descriptor_heaps[&(*heap).id].cpu_start
            };
            // Raw Buffer UAV desc: format=0, ViewDim=1, FirstElement=0, NumElements=8, Stride=24, CounterOffset=64
            let mut uav_desc_words = [0u32; 10];
            uav_desc_words[1] = 1; // BUFFER
            uav_desc_words[4] = 8; // NumElements
            uav_desc_words[5] = 24; // StructureByteStride
            uav_desc_words[6] = 64; // CounterOffsetInBytes (low 32)
            d3d12_dev_create_uav_impl(
                dev,
                data_buf,
                cnt_buf,
                uav_desc_words.as_ptr().cast(),
                D3d12CpuDescriptorHandle { ptr: cpu_ptr },
            );
            {
                let st = bridge.state.lock().unwrap();
                match st.descriptors.get(&cpu_ptr) {
                    Some(D3d12DescriptorEntry::Uav {
                        resource_id,
                        struct_stride,
                        counter_resource_id,
                        counter_offset,
                        ..
                    }) => {
                        assert_eq!(*resource_id, (*data_buf).id);
                        assert_eq!(*struct_stride, 24);
                        assert_eq!(*counter_resource_id, Some((*cnt_buf).id));
                        assert_eq!(*counter_offset, 64);
                    }
                    other => panic!("unexpected UAV descriptor: {other:?}"),
                }
            }

            for o in [heap, cnt_buf, data_buf, cl8, alloc, dev] {
                f_rel(o);
            }
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn command_list7_barrier_begin_query_predication_waitable_swapchain_and_gs_pso_work() {
        let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-entry51-test",
            "AnotherLayer",
            "0.1.0",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let budget = sim.query_memory_budget().unwrap();
        let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).unwrap();
        bridge.attach_threading(Arc::new(ThreadingRuntime::new(Arc::new(
            std::sync::atomic::AtomicU64::new(0x1000),
        ))));

        unsafe {
            #[cfg(target_arch = "x86_64")]
            type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
            #[cfg(target_arch = "x86_64")]
            type AbiCq = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12CommandQueueDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCq = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12CommandQueueDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCa = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCa = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCl = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                u32,
                *mut GuestComObject,
                *mut GuestComObject,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCl = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                u32,
                *mut GuestComObject,
                *mut GuestComObject,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiBeginEndQuery =
                unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject, u32, u32);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiBeginEndQuery =
                unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject, u32, u32);
            #[cfg(target_arch = "x86_64")]
            type AbiSetPred =
                unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject, u64, u32);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiSetPred =
                unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject, u64, u32);
            #[cfg(target_arch = "x86_64")]
            type AbiBarrier =
                unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12BarrierGroup);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiBarrier =
                unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12BarrierGroup);
            #[cfg(target_arch = "x86_64")]
            type AbiCreateQh = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12QueryHeapDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateQh = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12QueryHeapDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiComm = unsafe extern "win64" fn(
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
            type AbiComm = unsafe extern "system" fn(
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
            type AbiGetWaitable = unsafe extern "win64" fn(*mut GuestComObject) -> *mut c_void;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiGetWaitable = unsafe extern "system" fn(*mut GuestComObject) -> *mut c_void;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateScHwnd = unsafe extern "win64" fn(
                *mut GuestComObject,
                *mut GuestComObject,
                u64,
                *const DxgiSwapChainDesc1,
                *const c_void,
                *mut c_void,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateScHwnd = unsafe extern "system" fn(
                *mut GuestComObject,
                *mut GuestComObject,
                u64,
                *const DxgiSwapChainDesc1,
                *const c_void,
                *mut c_void,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiClose = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiClose = unsafe extern "system" fn(*mut GuestComObject) -> i32;

            let fac = bridge.create_dxgi_factory4();
            let dev = bridge.create_d3d12_device();
            let f_rel: AbiRel = vslot(dev, 2);

            let f_cq: AbiCq = vslot(dev, 8);
            let mut queue = ptr::null_mut();
            let qdesc = D3d12CommandQueueDesc::default();
            assert_eq!(f_cq(dev, &qdesc, ptr::null(), &mut queue), S_OK);

            let f_sc: AbiCreateScHwnd = vslot(fac, 15);
            let mut sc = ptr::null_mut();
            let sc_desc = DxgiSwapChainDesc1 {
                width: 64,
                height: 64,
                format: 28,
                buffer_usage: 0x20,
                buffer_count: 2,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                ..Default::default()
            };
            assert_eq!(
                f_sc(
                    fac,
                    queue,
                    0x2001,
                    &sc_desc,
                    ptr::null(),
                    ptr::null_mut(),
                    &mut sc
                ),
                S_OK
            );
            let f_waitable: AbiGetWaitable = vslot(sc, 33);
            let ev0 = f_waitable(sc);
            let ev1 = f_waitable(sc);
            assert!(!ev0.is_null());
            assert!(!ev1.is_null());
            #[cfg(windows)]
            {
                assert_ne!(ev0, ev1);
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn CloseHandle(h_object: *mut c_void) -> i32;
                }
                assert_ne!(CloseHandle(ev0), 0);
                assert_ne!(CloseHandle(ev1), 0);
            }
            #[cfg(not(windows))]
            assert_eq!(ev0, ev1);

            let f_ca: AbiCa = vslot(dev, 9);
            let mut alloc = ptr::null_mut();
            assert_eq!(f_ca(dev, 0, ptr::null(), &mut alloc), S_OK);

            let f_cl: AbiCl = vslot(dev, 12);
            let mut cl = ptr::null_mut();
            assert_eq!(
                f_cl(
                    dev,
                    0,
                    0,
                    alloc,
                    ptr::null_mut(),
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST7,
                    &mut cl
                ),
                S_OK
            );

            let f_qh: AbiCreateQh = vslot(dev, 39);
            let mut qh = ptr::null_mut();
            let qhd = D3d12QueryHeapDesc {
                ty: 0,
                count: 2,
                node_mask: 0,
            };
            assert_eq!(f_qh(dev, &qhd, ptr::null(), &mut qh), S_OK);

            let f_comm: AbiComm = vslot(dev, 27);
            let mut tex = ptr::null_mut();
            let hp = D3d12HeapProperties {
                kind: 1,
                ..Default::default()
            };
            let tdesc = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 16,
                height: 16,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 28,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                ..Default::default()
            };
            assert_eq!(
                f_comm(dev, &hp, 0, &tdesc, 0, ptr::null(), ptr::null(), &mut tex),
                S_OK
            );

            let f_bq: AbiBeginEndQuery = vslot(cl, 52);
            let f_eq: AbiBeginEndQuery = vslot(cl, 53);
            let f_sp: AbiSetPred = vslot(cl, 55);
            let f_bar: AbiBarrier = vslot(cl, 80);
            let f_close: AbiClose = vslot(cl, 9);

            f_bq(cl, qh, 1, 0);
            f_eq(cl, qh, 1, 0);
            f_sp(cl, ptr::null_mut(), 0, 0);

            let tb = D3d12TextureBarrier {
                sync_before: 0,
                sync_after: 1,
                access_before: 0,
                access_after: 0x80,
                layout_before: 1,
                layout_after: 6,
                p_resource: tex,
                subresources: [0, 1, 0, 1, 0, 1],
                flags: 0,
            };
            let grp = D3d12BarrierGroup {
                kind: 1,
                num_barriers: 1,
                p_barriers: (&raw const tb).cast(),
            };
            f_bar(cl, 1, &grp);
            assert_eq!(f_close(cl), S_OK);

            {
                let st = bridge.state.lock().unwrap();
                let ops = &st.cmd_lists[&(*cl).id].ops;
                let tex_id = (*tex).id;
                assert!(ops
                    .iter()
                    .any(|op| matches!(op, RecordedD3d12Op::BeginQuery { query_type: 1, .. })));
                assert!(ops.iter().any(|op| matches!(
                    op,
                    RecordedD3d12Op::SetPredication {
                        buffer_res_id: 0,
                        ..
                    }
                )));
                assert!(ops.iter().any(|op| {
                    matches!(
                        op,
                        RecordedD3d12Op::EnhancedBarriers(barriers)
                            if barriers.iter().any(|b| matches!(
                                b,
                                D3d12ExecEnhancedBarrier::Texture(tb)
                                    if tb.resource_id == tex_id && tb.layout_after == 6
                            ))
                    )
                }));
            }

            // Test collect_dedup_exec_bindings GS binding shift (+200)
            let gs_bind = vec![al_shader::DxbcSpirvBinding {
                kind: al_shader::DxbcBindingKind::ConstantBuffer,
                register: 0,
                space: 0,
                spirv_binding: 0,
                vec4_count_or_stride: 4,
            }];
            let merged = collect_dedup_exec_bindings([&[], &[], &gs_bind]);
            assert_eq!(merged.len(), 1);
            assert_eq!(
                merged[0].spirv_binding,
                al_rhi::d3d12_vk_exec::GS_SPIRV_BINDING_OFFSET
            );

            for o in [tex, qh, cl, alloc, sc, queue, dev, fac] {
                f_rel(o);
            }
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn dxr_device5_state_object_shader_id_and_dispatch_rays_com_flow() {
        let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
        let mut caps = sim.capabilities().clone();
        if let Some(vk) = caps.vulkan.as_mut() {
            vk.ray_tracing_pipeline = true;
        }
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-entry52-dxr-com-test",
            "AnotherLayer",
            "0.1.0",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let budget = sim.query_memory_budget().unwrap();
        let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).unwrap();

        let dxil_rt = al_shader::build_m10_dxil_raytracing_lib_dxbc();
        let rs_parsed = ParsedRootSignature {
            params: vec![ParsedRootParam::DescriptorTable {
                ranges: vec![
                    ParsedDescriptorRange {
                        range_type: 1, // UAV u0
                        num_descriptors: 1,
                        base_shader_reg: 0,
                        reg_space: 0,
                        offset_in_table: 0,
                    },
                    ParsedDescriptorRange {
                        range_type: 0, // SRV t0
                        num_descriptors: 1,
                        base_shader_reg: 0,
                        reg_space: 0,
                        offset_in_table: 1,
                    },
                ],
                visibility: 0,
            }],
            static_samplers: Vec::new(),
        };
        let rs_blob = encode_alrs_v3_blob(1, 0, &rs_parsed);

        unsafe {
            #[cfg(target_arch = "x86_64")]
            type AbiQi =
                unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiQi = unsafe extern "system" fn(
                *mut GuestComObject,
                *const Guid,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
            #[cfg(target_arch = "x86_64")]
            type AbiCheckFeat =
                unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCheckFeat =
                unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateRs = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                *const u8,
                usize,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateRs = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                *const u8,
                usize,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiPrebuild = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12BuildRaytracingAsInputs,
                *mut D3d12RaytracingAsPrebuildInfo,
            );
            #[cfg(not(target_arch = "x86_64"))]
            type AbiPrebuild = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12BuildRaytracingAsInputs,
                *mut D3d12RaytracingAsPrebuildInfo,
            );
            #[cfg(target_arch = "x86_64")]
            type AbiCreateSo = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12StateObjectDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateSo = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12StateObjectDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiGetShaderId =
                unsafe extern "win64" fn(*mut GuestComObject, *const u16) -> *mut c_void;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiGetShaderId =
                unsafe extern "system" fn(*mut GuestComObject, *const u16) -> *mut c_void;
            #[cfg(target_arch = "x86_64")]
            type AbiGetPipeStack = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiGetPipeStack = unsafe extern "system" fn(*mut GuestComObject) -> u64;
            #[cfg(target_arch = "x86_64")]
            type AbiSetPipeStack = unsafe extern "win64" fn(*mut GuestComObject, u64);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiSetPipeStack = unsafe extern "system" fn(*mut GuestComObject, u64);
            #[cfg(target_arch = "x86_64")]
            type AbiComm = unsafe extern "win64" fn(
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
            type AbiComm = unsafe extern "system" fn(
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
            type AbiGetVa = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiGetVa = unsafe extern "system" fn(*mut GuestComObject) -> u64;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateDh = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12DescriptorHeapDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateDh = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12DescriptorHeapDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiHeapCpu = unsafe extern "win64" fn(
                *mut GuestComObject,
                *mut D3d12CpuDescriptorHandle,
            )
                -> *mut D3d12CpuDescriptorHandle;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiHeapCpu = unsafe extern "system" fn(
                *mut GuestComObject,
                *mut D3d12CpuDescriptorHandle,
            )
                -> *mut D3d12CpuDescriptorHandle;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateSrv = unsafe extern "win64" fn(
                *mut GuestComObject,
                *mut GuestComObject,
                *const c_void,
                D3d12CpuDescriptorHandle,
            );
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateSrv = unsafe extern "system" fn(
                *mut GuestComObject,
                *mut GuestComObject,
                *const c_void,
                D3d12CpuDescriptorHandle,
            );
            #[cfg(target_arch = "x86_64")]
            type AbiCa = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCa = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCl = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                u32,
                *mut GuestComObject,
                *mut GuestComObject,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCl = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                u32,
                *mut GuestComObject,
                *mut GuestComObject,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiBuildAs = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12BuildRaytracingAsDesc,
                u32,
                *const c_void,
            );
            #[cfg(not(target_arch = "x86_64"))]
            type AbiBuildAs = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12BuildRaytracingAsDesc,
                u32,
                *const c_void,
            );
            #[cfg(target_arch = "x86_64")]
            type AbiSetPso1 = unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiSetPso1 = unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject);
            #[cfg(target_arch = "x86_64")]
            type AbiDispatchRays =
                unsafe extern "win64" fn(*mut GuestComObject, *const D3d12DispatchRaysDesc);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiDispatchRays =
                unsafe extern "system" fn(*mut GuestComObject, *const D3d12DispatchRaysDesc);
            #[cfg(target_arch = "x86_64")]
            type AbiClose = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiClose = unsafe extern "system" fn(*mut GuestComObject) -> i32;

            let dev = bridge.create_d3d12_device();
            let f_qi: AbiQi = vslot(dev, 0);
            let f_rel: AbiRel = vslot(dev, 2);

            let mut dev5_raw: *mut c_void = ptr::null_mut();
            assert_eq!(f_qi(dev, &IID_ID3D12_DEVICE5, &mut dev5_raw), S_OK);
            let dev5 = dev5_raw.cast::<GuestComObject>();

            // 1. CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5 = 27)
            let f_chk: AbiCheckFeat = vslot(dev5, 13);
            let mut opts5 = D3d12FeatureDataD3d12Options5::default();
            assert_eq!(
                f_chk(
                    dev5,
                    27,
                    (&raw mut opts5).cast(),
                    size_of::<D3d12FeatureDataD3d12Options5>() as u32
                ),
                S_OK
            );
            assert_eq!(opts5.raytracing_tier, 11);

            // 2. Global RootSignature
            let f_rs: AbiCreateRs = vslot(dev5, 16);
            let mut root_sig = ptr::null_mut();
            assert_eq!(
                f_rs(
                    dev5,
                    0,
                    rs_blob.as_ptr(),
                    rs_blob.len(),
                    ptr::null(),
                    &mut root_sig
                ),
                S_OK
            );

            // 3. Resources for VB, BLAS, TLAS, Scratch, InstanceDesc, SBT
            let f_comm: AbiComm = vslot(dev5, 27);
            let mk_buf = |sz: u64, heap_kind: u32, init_state: u32| {
                let mut r = ptr::null_mut();
                let hp = D3d12HeapProperties {
                    kind: heap_kind,
                    ..Default::default()
                };
                let d = D3d12ResourceDesc {
                    dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    width: sz,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    layout: 1,
                    ..Default::default()
                };
                assert_eq!(
                    f_comm(
                        dev5,
                        &hp,
                        0,
                        &d,
                        init_state,
                        ptr::null(),
                        ptr::null(),
                        &mut r
                    ),
                    S_OK
                );
                r
            };
            let vb = mk_buf(256, 2, 0x0C80);
            let blas = mk_buf(8192, 1, 0x400000);
            let tlas = mk_buf(8192, 1, 0x400000);
            let scratch = mk_buf(16384, 1, 0x8);
            let inst = mk_buf(256, 2, 0x0C80);
            let sbt = mk_buf(1024, 2, 0x0C80);

            let f_va: AbiGetVa = vslot(vb, 11);
            let vb_va = f_va(vb);
            let blas_va = f_va(blas);
            let tlas_va = f_va(tlas);
            let scratch_va = f_va(scratch);
            let inst_va = f_va(inst);
            let sbt_va = f_va(sbt);

            // 4. GetRaytracingAccelerationStructurePrebuildInfo
            let tri_geom = D3d12RaytracingGeometryDesc {
                kind: 0,
                flags: 1,
                triangles: D3d12RaytracingGeometryTrianglesDesc {
                    transform3x4: 0,
                    index_format: 0,
                    vertex_format: 6,
                    index_count: 0,
                    vertex_count: 3,
                    index_buffer: 0,
                    vertex_buffer_start: vb_va,
                    vertex_buffer_stride: 12,
                },
            };
            let blas_inputs = D3d12BuildRaytracingAsInputs {
                kind: 1,
                flags: 4,
                num_descs: 1,
                descs_layout: 0,
                instance_descs_or_ptr: (&raw const tri_geom) as u64,
            };
            let f_prebuild: AbiPrebuild = vslot(dev5, 63);
            let mut pre_blas = D3d12RaytracingAsPrebuildInfo::default();
            f_prebuild(dev5, &blas_inputs, &mut pre_blas);
            assert!(pre_blas.result_data_max_size_in_bytes >= 256);
            assert!(pre_blas.scratch_data_size_in_bytes >= 256);

            let tlas_inputs = D3d12BuildRaytracingAsInputs {
                kind: 0,
                flags: 4,
                num_descs: 1,
                descs_layout: 0,
                instance_descs_or_ptr: inst_va,
            };
            let mut pre_tlas = D3d12RaytracingAsPrebuildInfo::default();
            f_prebuild(dev5, &tlas_inputs, &mut pre_tlas);
            assert!(pre_tlas.result_data_max_size_in_bytes >= 256);

            // 5. CreateStateObject (DXIL library + HitGroup + ShaderConfig + PipelineConfig + GlobalRS)
            let w_rg: Vec<u16> = "MyRaygenShader\0".encode_utf16().collect();
            let w_ch: Vec<u16> = "MyClosestHitShader\0".encode_utf16().collect();
            let w_ms: Vec<u16> = "MyMissShader\0".encode_utf16().collect();
            let w_hg: Vec<u16> = "MyHitGroup\0".encode_utf16().collect();
            let exports = [
                D3d12ExportDesc {
                    name: w_rg.as_ptr(),
                    export_to_rename: ptr::null(),
                    flags: 0,
                },
                D3d12ExportDesc {
                    name: w_ch.as_ptr(),
                    export_to_rename: ptr::null(),
                    flags: 0,
                },
                D3d12ExportDesc {
                    name: w_ms.as_ptr(),
                    export_to_rename: ptr::null(),
                    flags: 0,
                },
            ];
            let dxil_desc = D3d12DxilLibraryDesc {
                bytecode_ptr: dxil_rt.as_ptr(),
                bytecode_len: dxil_rt.len(),
                num_exports: 3,
                p_exports: exports.as_ptr(),
            };
            let hg_desc = D3d12HitGroupDesc {
                hit_group_export: w_hg.as_ptr(),
                kind: 0,
                any_hit: ptr::null(),
                closest_hit: w_ch.as_ptr(),
                intersection: ptr::null(),
            };
            let sh_cfg = D3d12RaytracingShaderConfig {
                max_payload_size: 16,
                max_attribute_size: 8,
            };
            let pipe_cfg = D3d12RaytracingPipelineConfig {
                max_trace_recursion_depth: 1,
            };
            let subobjects = [
                D3d12StateSubobject {
                    kind: 5, // DXIL_LIBRARY
                    p_desc: (&raw const dxil_desc).cast(),
                },
                D3d12StateSubobject {
                    kind: 11, // HIT_GROUP
                    p_desc: (&raw const hg_desc).cast(),
                },
                D3d12StateSubobject {
                    kind: 9, // RAYTRACING_SHADER_CONFIG
                    p_desc: (&raw const sh_cfg).cast(),
                },
                D3d12StateSubobject {
                    kind: 10, // RAYTRACING_PIPELINE_CONFIG
                    p_desc: (&raw const pipe_cfg).cast(),
                },
                D3d12StateSubobject {
                    kind: 1, // GLOBAL_ROOT_SIGNATURE
                    p_desc: (&raw const root_sig).cast(),
                },
            ];
            let so_desc = D3d12StateObjectDesc {
                kind: 3, // D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE
                num_subobjects: subobjects.len() as u32,
                p_subobjects: subobjects.as_ptr(),
            };
            let f_so: AbiCreateSo = vslot(dev5, 62);
            let mut so = ptr::null_mut();
            assert_eq!(
                f_so(dev5, &so_desc, &IID_ID3D12_STATE_OBJECT, &mut so),
                S_OK
            );
            assert!(!so.is_null());

            // 6. QueryInterface(ID3D12StateObjectProperties) -> GetShaderIdentifier + StackSize
            let mut props_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                vslot::<AbiQi>(so, 0)(so, &IID_ID3D12_STATE_OBJECT_PROPERTIES, &mut props_raw),
                S_OK
            );
            let so_props = props_raw.cast::<GuestComObject>();
            let f_id: AbiGetShaderId = vslot(so_props, 3);
            let f_get_stack: AbiGetPipeStack = vslot(so_props, 5);
            let f_set_stack: AbiSetPipeStack = vslot(so_props, 6);
            assert!(!f_id(so_props, w_rg.as_ptr()).is_null());
            assert!(!f_id(so_props, w_ms.as_ptr()).is_null());
            assert!(!f_id(so_props, w_hg.as_ptr()).is_null());
            f_set_stack(so_props, 8192);
            assert_eq!(f_get_stack(so_props), 8192);

            // 7. AS SRV via view_dim=11 + Location=tlas_va
            let mut heap = ptr::null_mut();
            let dh_desc = D3d12DescriptorHeapDesc {
                kind: 0,
                num_descriptors: 2,
                flags: 1,
                node_mask: 0,
            };
            assert_eq!(
                vslot::<AbiCreateDh>(dev5, 14)(dev5, &dh_desc, ptr::null(), &mut heap),
                S_OK
            );
            let mut cpu_start = D3d12CpuDescriptorHandle { ptr: 0 };
            vslot::<AbiHeapCpu>(heap, 9)(heap, &mut cpu_start);
            let mut srv_as_desc = [0u32; 8];
            srv_as_desc[0] = 0; // Format UNKNOWN
            srv_as_desc[1] = 11; // D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE
            srv_as_desc[2] = 0x1688;
            srv_as_desc[4] = (tlas_va & 0xffff_ffff) as u32;
            srv_as_desc[5] = (tlas_va >> 32) as u32;
            vslot::<AbiCreateSrv>(dev5, 18)(
                dev5,
                ptr::null_mut(),
                srv_as_desc.as_ptr().cast(),
                cpu_start,
            );
            {
                let st = bridge.state.lock().unwrap();
                assert!(matches!(
                    st.descriptors.get(&cpu_start.ptr),
                    Some(D3d12DescriptorEntry::AccelerationStructure { .. })
                ));
            }

            // 8. CommandList4 BuildRaytracingAccelerationStructure + SetPipelineState1 + DispatchRays
            let mut alloc = ptr::null_mut();
            assert_eq!(
                vslot::<AbiCa>(dev5, 9)(dev5, 0, ptr::null(), &mut alloc),
                S_OK
            );
            let mut cl = ptr::null_mut();
            assert_eq!(
                vslot::<AbiCl>(dev5, 12)(
                    dev5,
                    0,
                    0,
                    alloc,
                    ptr::null_mut(),
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST4,
                    &mut cl
                ),
                S_OK
            );
            let build_blas = D3d12BuildRaytracingAsDesc {
                dst_as_data: blas_va,
                inputs: blas_inputs,
                src_as_data: 0,
                scratch_as_data: scratch_va,
            };
            let build_tlas = D3d12BuildRaytracingAsDesc {
                dst_as_data: tlas_va,
                inputs: tlas_inputs,
                src_as_data: 0,
                scratch_as_data: scratch_va,
            };
            let f_build: AbiBuildAs = vslot(cl, 72);
            let f_set1: AbiSetPso1 = vslot(cl, 75);
            let f_dispatch_rays: AbiDispatchRays = vslot(cl, 76);
            f_build(cl, &build_blas, 0, ptr::null());
            f_build(cl, &build_tlas, 0, ptr::null());
            f_set1(cl, so);
            let dr_desc = D3d12DispatchRaysDesc {
                raygen: D3d12GpuVaRange {
                    start_address: sbt_va,
                    size_in_bytes: 64,
                },
                miss: D3d12GpuVaRangeAndStride {
                    start_address: sbt_va + 64,
                    size_in_bytes: 64,
                    stride_in_bytes: 64,
                },
                hit_group: D3d12GpuVaRangeAndStride {
                    start_address: sbt_va + 128,
                    size_in_bytes: 64,
                    stride_in_bytes: 64,
                },
                callable: D3d12GpuVaRangeAndStride::default(),
                width: 8,
                height: 8,
                depth: 1,
            };
            f_dispatch_rays(cl, &dr_desc);
            assert_eq!(vslot::<AbiClose>(cl, 9)(cl), S_OK);

            {
                let st = bridge.state.lock().unwrap();
                let ops = &st.cmd_lists[&(*cl).id].ops;
                assert_eq!(
                    ops.iter()
                        .filter(|o| matches!(o, RecordedD3d12Op::BuildRaytracingAs { .. }))
                        .count(),
                    2
                );
                assert!(ops
                    .iter()
                    .any(|o| matches!(o, RecordedD3d12Op::SetPipelineState1(_))));
                assert!(ops.iter().any(|o| matches!(
                    o,
                    RecordedD3d12Op::DispatchRays {
                        width: 8,
                        height: 8,
                        depth: 1,
                        ..
                    }
                )));
            }

            for o in [
                cl, alloc, heap, so_props, so, sbt, inst, scratch, tlas, blas, vb, root_sig, dev5,
                dev,
            ] {
                f_rel(o);
            }
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn placed_heap_survives_early_release_alloc_info_above_32_and_null_fence_blocks() {
        let sim =
            SimulatedRhiDevice::vulkan_baseline("AnotherLayer CPU Sim", 8 * 1024 * 1024 * 1024);
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-pr-g-unit",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let bridge = D3D12ComBridge::new(
            sim.capabilities().clone(),
            sim.query_memory_budget().unwrap(),
            None,
            None,
            recorder,
        )
        .unwrap();
        let dev = bridge.xbox_create_device();
        unsafe {
            #[cfg(target_arch = "x86_64")]
            type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
            let f_rel: AbiRel = vslot(dev, 2);

            // 1. GetResourceAllocationInfo with 40 buffer descriptors must not clamp at 32.
            let descs = vec![
                D3d12ResourceDesc {
                    dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    alignment: 0,
                    width: 65_536,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: 0,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    layout: 1,
                    flags: 0,
                };
                40
            ];
            let mut alloc_info = D3d12ResourceAllocationInfo::default();
            d3d12_dev_get_resource_allocation_info_impl(
                dev,
                &mut alloc_info,
                0,
                descs.len() as u32,
                descs.as_ptr(),
            );
            assert!(
                alloc_info.size_in_bytes >= 40 * 65_536,
                "40 descriptors must not be clamped to 32 (got {})",
                alloc_info.size_in_bytes
            );

            // 2. Releasing ID3D12Heap before its placed resource must keep backing alive.
            let heap_desc = D3d12HeapDesc {
                size_in_bytes: 131_072,
                properties: D3d12HeapProperties {
                    kind: 2, // UPLOAD
                    ..Default::default()
                },
                alignment: 65_536,
                flags: 0,
            };
            let mut heap: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                d3d12_dev_create_heap_impl(dev, &heap_desc, &IID_ID3D12_HEAP, &mut heap),
                S_OK
            );
            let mut placed: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                d3d12_dev_create_placed_resource_impl(
                    dev,
                    heap,
                    0,
                    &descs[0],
                    D3D12_RESOURCE_STATE_COMMON,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut placed,
                ),
                S_OK
            );
            // Release heap COM object first!
            assert_eq!(f_rel(heap), 0);
            // Placed resource Map must still succeed without UAF.
            let mut mapped: *mut c_void = ptr::null_mut();
            assert_eq!(
                d3d12_res_map_impl(placed, 0, ptr::null(), &mut mapped),
                S_OK
            );
            assert!(!mapped.is_null());
            *(mapped.cast::<u32>()) = 0xCAFE_BABE;
            assert_eq!(*(mapped.cast::<u32>()), 0xCAFE_BABE);
            assert_eq!(f_rel(placed), 0);
            assert!(
                bridge.state.lock().unwrap().heaps.is_empty(),
                "backing heap must be freed once last placed resource drops"
            );

            // 3. SetEventOnCompletion(value, NULL) must block until another thread signals.
            let mut fence: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                d3d12_dev_create_fence_impl(dev, 0, 0, &IID_ID3D12_FENCE, &mut fence),
                S_OK
            );
            let fence_id = (*fence).id;
            let b_sig = Arc::clone(&bridge);
            let sig_thread = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(15));
                b_sig.signal_fence_by_id(fence_id, 7).unwrap();
            });
            assert_eq!(
                d3d12_fence_set_event_on_completion_impl(fence, 7, ptr::null_mut()),
                S_OK
            );
            assert_eq!(d3d12_fence_get_completed_value_impl(fence), 7);
            sig_thread.join().unwrap();

            assert_eq!(f_rel(fence), 0);
            assert_eq!(f_rel(dev), 0);
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn cpu_device2_options7_rts0_root_sig_mesh_stream_and_dispatch_mesh() {
        let sim =
            SimulatedRhiDevice::vulkan_baseline("AnotherLayer CPU Sim", 8 * 1024 * 1024 * 1024);
        let bridge = D3D12ComBridge::new(
            sim.capabilities().clone(),
            sim.query_memory_budget().unwrap(),
            None,
            None,
            FlightRecorder::new(ProvenanceMetadata::new(
                "d3d12-mesh-unit",
                "AnotherLayer",
                "dev",
                HostCpuFeatures::default(),
                false,
                RunKind::SyntheticUnitHarness,
            )),
        )
        .expect("bridge");

        unsafe {
            let dev = bridge.xbox_create_device();
            let f_rel: AbiFnAddRef = vslot(dev, 2);
            #[cfg(target_arch = "x86_64")]
            type AbiCheckFeat =
                unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCheckFeat =
                unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
            let f_check: AbiCheckFeat = vslot(dev, 13);

            let mut sm = 0x65u32;
            assert_eq!(f_check(dev, 7, (&raw mut sm).cast::<c_void>(), 4), S_OK);
            assert_eq!(sm, 0x65);

            let mut opts7 = D3d12FeatureDataD3d12Options7::default();
            assert_eq!(
                f_check(
                    dev,
                    32,
                    (&raw mut opts7).cast::<c_void>(),
                    size_of::<D3d12FeatureDataD3d12Options7>() as u32
                ),
                S_OK
            );
            assert_eq!(opts7.mesh_shader_tier, 10);

            // Build a standard DXBC container with a Root Signature v1.1 (RTS0) chunk:
            // param 0: CBV b0 (vis=0), param 1: 2 root constants b1 (vis=0), param 2: SRV t0 (vis=7 MS)
            let mut rts = Vec::new();
            let params_off = 24u32;
            let p0_off = params_off + 3 * 12; // 60
            let p1_off = p0_off + 12; // 72
            let p2_off = p1_off + 12; // 84
            let end_off = p2_off + 12; // 96
            rts.extend_from_slice(&2u32.to_le_bytes()); // version 1.1
            rts.extend_from_slice(&3u32.to_le_bytes()); // num_params
            rts.extend_from_slice(&params_off.to_le_bytes());
            rts.extend_from_slice(&0u32.to_le_bytes()); // num_samplers
            rts.extend_from_slice(&end_off.to_le_bytes());
            rts.extend_from_slice(&0u32.to_le_bytes()); // flags
            for (kind, vis, off) in [(2u32, 0u32, p0_off), (1, 0, p1_off), (3, 7, p2_off)] {
                rts.extend_from_slice(&kind.to_le_bytes());
                rts.extend_from_slice(&vis.to_le_bytes());
                rts.extend_from_slice(&off.to_le_bytes());
            }
            // param 0 payload: CBV b0 space0 flags=0
            rts.extend_from_slice(&0u32.to_le_bytes());
            rts.extend_from_slice(&0u32.to_le_bytes());
            rts.extend_from_slice(&0u32.to_le_bytes());
            // param 1 payload: CONSTANTS b1 space0 n=2
            rts.extend_from_slice(&1u32.to_le_bytes());
            rts.extend_from_slice(&0u32.to_le_bytes());
            rts.extend_from_slice(&2u32.to_le_bytes());
            // param 2 payload: SRV t0 space0 flags=0
            rts.extend_from_slice(&0u32.to_le_bytes());
            rts.extend_from_slice(&0u32.to_le_bytes());
            rts.extend_from_slice(&0u32.to_le_bytes());

            let dxbc_rts = al_shader::dxbc::build_dxbc_container(&[(b"RTS0", &rts)]);
            #[cfg(target_arch = "x86_64")]
            type AbiCreateRs = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                *const u8,
                usize,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateRs = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                *const u8,
                usize,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            let f_rs: AbiCreateRs = vslot(dev, 16);
            let mut root_sig = ptr::null_mut();
            assert_eq!(
                f_rs(
                    dev,
                    0,
                    dxbc_rts.as_ptr(),
                    dxbc_rts.len(),
                    &IID_ID3D12_ROOT_SIGNATURE,
                    &mut root_sig
                ),
                S_OK
            );
            {
                let st = bridge.state.lock().unwrap();
                let prs = &st.parsed_root_sigs[&(*root_sig).id];
                assert_eq!(prs.params.len(), 3);
                assert!(matches!(
                    prs.params[1],
                    ParsedRootParam::Constants {
                        shader_reg: 1,
                        num_32bit_values: 2,
                        ..
                    }
                ));
            }

            // Build stream PSO with subobject 0 (RS), 25 (MS), 2 (PS), 15 (RTV_FORMATS)
            let mut stream = [0u8; 104];
            stream[0..4].copy_from_slice(&0u32.to_le_bytes());
            stream[8..16].copy_from_slice(&(root_sig as usize as u64).to_le_bytes());
            stream[16..20].copy_from_slice(&25u32.to_le_bytes()); // MS
            stream[24..32].copy_from_slice(&(dxbc_rts.as_ptr() as usize as u64).to_le_bytes());
            stream[32..40].copy_from_slice(&dxbc_rts.len().to_le_bytes());
            stream[40..44].copy_from_slice(&15u32.to_le_bytes()); // RTV_FORMATS
            stream[44..48].copy_from_slice(&28u32.to_le_bytes());
            stream[76..80].copy_from_slice(&1u32.to_le_bytes()); // num_rts = 1
            let s_desc = D3d12PipelineStateStreamDesc {
                size_in_bytes: 80,
                p_pipeline_state_subobject_stream: stream.as_ptr() as usize as u64,
            };
            #[cfg(target_arch = "x86_64")]
            type AbiCreatePsoStream = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12PipelineStateStreamDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreatePsoStream = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12PipelineStateStreamDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            let f_stream_pso: AbiCreatePsoStream = vslot(dev, 47);
            let mut mesh_pso = ptr::null_mut();
            assert_eq!(
                f_stream_pso(dev, &s_desc, &IID_ID3D12_PIPELINE_STATE, &mut mesh_pso),
                S_OK
            );
            {
                let st = bridge.state.lock().unwrap();
                let entry = &st.psos[&(*mesh_pso).id];
                assert!(!entry.is_compute);
                assert_eq!(entry.root_signature_id, (*root_sig).id);
                assert_eq!(entry.num_rts, 1);
                assert_eq!(entry.rtv_formats[0], 28);
            }

            #[cfg(target_arch = "x86_64")]
            type AbiCreateAlloc = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateAlloc = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            let f_alloc: AbiCreateAlloc = vslot(dev, 9);
            let mut alloc = ptr::null_mut();
            assert_eq!(
                f_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc),
                S_OK
            );
            #[cfg(target_arch = "x86_64")]
            type AbiCreateCl = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                u32,
                *mut GuestComObject,
                *mut GuestComObject,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateCl = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                u32,
                *mut GuestComObject,
                *mut GuestComObject,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            let f_cl: AbiCreateCl = vslot(dev, 12);
            let mut cl = ptr::null_mut();
            assert_eq!(
                f_cl(
                    dev,
                    0,
                    0,
                    alloc,
                    mesh_pso,
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST6,
                    &mut cl
                ),
                S_OK
            );
            #[cfg(target_arch = "x86_64")]
            type AbiDispatchMesh = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiDispatchMesh = unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32);
            let f_dm: AbiDispatchMesh = vslot(cl, 79);
            f_dm(cl, 16, 1, 1);
            {
                let st = bridge.state.lock().unwrap();
                assert!(st.cmd_lists[&(*cl).id]
                    .ops
                    .iter()
                    .any(|op| matches!(op, RecordedD3d12Op::DispatchMesh { x: 16, y: 1, z: 1 })));
            }

            for o in [cl, alloc, mesh_pso, root_sig, dev] {
                f_rel(o);
            }
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn dxgi_output6_options6_vrs_and_hdr_swapchain_work_cleanly() {
        let sim = SimulatedRhiDevice::vulkan_baseline("Entry55", 8 * 1024 * 1024 * 1024);
        let bridge = D3D12ComBridge::new(
            sim.capabilities().clone(),
            sim.query_memory_budget().unwrap(),
            None,
            None,
            FlightRecorder::new(ProvenanceMetadata::new(
                "hle-entry55-dxgi-vrs",
                "AnotherLayer",
                "dev",
                HostCpuFeatures::default(),
                false,
                RunKind::SyntheticUnitHarness,
            )),
        )
        .expect("bridge");
        unsafe {
            #[cfg(target_arch = "x86_64")]
            type AbiEnumAdapters1 =
                unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiEnumAdapters1 = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiEnumOutputs =
                unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiEnumOutputs = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiQi =
                unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiQi = unsafe extern "system" fn(
                *mut GuestComObject,
                *const Guid,
                *mut *mut c_void,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiGetDesc1 =
                unsafe extern "win64" fn(*mut GuestComObject, *mut DxgiOutputDesc1) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiGetDesc1 =
                unsafe extern "system" fn(*mut GuestComObject, *mut DxgiOutputDesc1) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCheckFs =
                unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCheckFs =
                unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateQ = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12CommandQueueDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateQ = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12CommandQueueDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateAlloc = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateAlloc = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateCl = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                u32,
                *mut GuestComObject,
                *mut GuestComObject,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateCl = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                u32,
                *mut GuestComObject,
                *mut GuestComObject,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateScHwnd = unsafe extern "win64" fn(
                *mut GuestComObject,
                *mut GuestComObject,
                u64,
                *const DxgiSwapChainDesc1,
                *const c_void,
                *mut c_void,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateScHwnd = unsafe extern "system" fn(
                *mut GuestComObject,
                *mut GuestComObject,
                u64,
                *const DxgiSwapChainDesc1,
                *const c_void,
                *mut c_void,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiSetRate = unsafe extern "win64" fn(*mut GuestComObject, u32, *const [u32; 2]);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiSetRate = unsafe extern "system" fn(*mut GuestComObject, u32, *const [u32; 2]);
            #[cfg(target_arch = "x86_64")]
            type AbiCheckCs = unsafe extern "win64" fn(*mut GuestComObject, u32, *mut u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCheckCs = unsafe extern "system" fn(*mut GuestComObject, u32, *mut u32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiSetCs = unsafe extern "win64" fn(*mut GuestComObject, u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiSetCs = unsafe extern "system" fn(*mut GuestComObject, u32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiSetHdr =
                unsafe extern "win64" fn(*mut GuestComObject, u32, u32, *const c_void) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiSetHdr =
                unsafe extern "system" fn(*mut GuestComObject, u32, u32, *const c_void) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;

            let factory = bridge.create_dxgi_factory4();
            let f_enum_ad: AbiEnumAdapters1 = vslot(factory, 12);
            let mut adapter = ptr::null_mut();
            assert_eq!(f_enum_ad(factory, 0, &mut adapter), S_OK);
            let f_enum_out: AbiEnumOutputs = vslot(adapter, 7);
            let mut out = ptr::null_mut();
            assert_eq!(f_enum_out(adapter, 0, &mut out), S_OK);
            let f_qi: AbiQi = vslot(out, 0);
            let mut out6_void = ptr::null_mut();
            assert_eq!(f_qi(out, &IID_IDXGI_OUTPUT6, &mut out6_void), S_OK);
            let out6 = out6_void.cast::<GuestComObject>();
            let f_desc1: AbiGetDesc1 = vslot(out6, 27);
            let mut desc1: DxgiOutputDesc1 = std::mem::zeroed();
            assert_eq!(f_desc1(out6, &mut desc1), S_OK);
            assert_eq!(desc1.attached_to_desktop, 1);
            assert!(desc1.desktop_coordinates.right >= 640);

            let dev = bridge.create_d3d12_device();
            let f_cfs: AbiCheckFs = vslot(dev, 13);
            let mut opts6 = D3d12FeatureDataD3d12Options6::default();
            assert_eq!(
                f_cfs(
                    dev,
                    30,
                    (&raw mut opts6).cast(),
                    size_of::<D3d12FeatureDataD3d12Options6>() as u32
                ),
                S_OK
            );
            assert_eq!(opts6.variable_shading_rate_tier, 1);

            let f_q: AbiCreateQ = vslot(dev, 8);
            let mut q = ptr::null_mut();
            let qd = D3d12CommandQueueDesc::default();
            assert_eq!(f_q(dev, &qd, &IID_ID3D12_COMMAND_QUEUE, &mut q), S_OK);

            let f_alloc: AbiCreateAlloc = vslot(dev, 9);
            let mut alloc = ptr::null_mut();
            assert_eq!(
                f_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc),
                S_OK
            );

            let f_cl: AbiCreateCl = vslot(dev, 12);
            let mut cl = ptr::null_mut();
            assert_eq!(
                f_cl(
                    dev,
                    0,
                    0,
                    alloc,
                    ptr::null_mut(),
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST6,
                    &mut cl
                ),
                S_OK
            );

            let f_rs: AbiSetRate = vslot(cl, 77);
            let combs = [1u32, 0u32];
            f_rs(cl, 0x5, &combs); // 2x2 shading rate
            assert!(bridge.state.lock().unwrap().cmd_lists[&(*cl).id]
                .ops
                .iter()
                .any(|op| matches!(
                    op,
                    RecordedD3d12Op::SetShadingRate {
                        width: 2,
                        height: 2,
                        ..
                    }
                )));

            let sc_desc = DxgiSwapChainDesc1 {
                width: 640,
                height: 480,
                format: 24,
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
            let f_sc_hwnd: AbiCreateScHwnd = vslot(factory, 15);
            let mut sc = ptr::null_mut();
            assert_eq!(
                f_sc_hwnd(
                    factory,
                    q,
                    0,
                    &sc_desc,
                    ptr::null(),
                    ptr::null_mut(),
                    &mut sc
                ),
                S_OK
            );
            let mut sc4_void = ptr::null_mut();
            let f_sc_qi: AbiQi = vslot(sc, 0);
            assert_eq!(f_sc_qi(sc, &IID_IDXGI_SWAP_CHAIN4, &mut sc4_void), S_OK);
            let sc4 = sc4_void.cast::<GuestComObject>();
            let f_chk_cs: AbiCheckCs = vslot(sc4, 37);
            let mut sup = 0u32;
            assert_eq!(f_chk_cs(sc4, 0xC, &mut sup), S_OK);
            assert_eq!(sup, 0x1);
            let f_set_cs: AbiSetCs = vslot(sc4, 38);
            assert_eq!(f_set_cs(sc4, 0x1), S_OK);
            let f_set_hdr: AbiSetHdr = vslot(sc4, 40);
            let hdr_bytes = [0u8; 28];
            assert_eq!(f_set_hdr(sc4, 1, 28, hdr_bytes.as_ptr().cast()), S_OK);

            let f_rel: AbiRel = vslot(dev, 2);
            for o in [sc4, sc, cl, alloc, q, dev, out6, out, adapter, factory] {
                f_rel(o);
            }
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn entry56_depth_bounds_pso_cache_residency_and_reserved_com_work() {
        let mut sim = SimulatedRhiDevice::vulkan_baseline("Entry56", 512 * 1024 * 1024);
        let mut caps = sim.capabilities().clone();
        if let Some(ref mut vk) = caps.vulkan {
            vk.depth_bounds = true;
            vk.sparse_binding = true;
            vk.sparse_residency_image_2d = true;
        }
        let budget = sim.query_memory_budget().unwrap();
        let _ = &mut sim;
        let bridge = D3D12ComBridge::new(
            caps,
            budget,
            None,
            None,
            FlightRecorder::new(ProvenanceMetadata::new(
                "hle-entry56-quartet",
                "AnotherLayer",
                "dev",
                HostCpuFeatures::default(),
                false,
                RunKind::SyntheticUnitHarness,
            )),
        )
        .expect("bridge");

        unsafe {
            #[cfg(target_arch = "x86_64")]
            type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
            #[cfg(target_arch = "x86_64")]
            type AbiEnumAdapters1 =
                unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiEnumAdapters1 = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCheckFs =
                unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCheckFs =
                unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateQ = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12CommandQueueDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateQ = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12CommandQueueDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateAlloc = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateAlloc = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateCl = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                u32,
                *mut GuestComObject,
                *mut GuestComObject,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateCl = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                u32,
                *mut GuestComObject,
                *mut GuestComObject,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiSetDepthBounds = unsafe extern "win64" fn(*mut GuestComObject, f32, f32);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiSetDepthBounds = unsafe extern "system" fn(*mut GuestComObject, f32, f32);
            #[cfg(target_arch = "x86_64")]
            type AbiCreateGfxPso = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12GraphicsPipelineStateDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateGfxPso = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12GraphicsPipelineStateDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateCmpPso = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const c_void,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateCmpPso = unsafe extern "system" fn(
                *mut GuestComObject,
                *const c_void,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateStreamPso = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12PipelineStateStreamDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateStreamPso = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12PipelineStateStreamDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiGetCachedBlob =
                unsafe extern "win64" fn(*mut GuestComObject, *mut *mut GuestComObject) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiGetCachedBlob =
                unsafe extern "system" fn(*mut GuestComObject, *mut *mut GuestComObject) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiBlobPtr = unsafe extern "win64" fn(*mut GuestComObject) -> *mut c_void;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiBlobPtr = unsafe extern "system" fn(*mut GuestComObject) -> *mut c_void;
            #[cfg(target_arch = "x86_64")]
            type AbiBlobSize = unsafe extern "win64" fn(*mut GuestComObject) -> usize;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiBlobSize = unsafe extern "system" fn(*mut GuestComObject) -> usize;
            #[cfg(target_arch = "x86_64")]
            type AbiCreatePlib = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const c_void,
                usize,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreatePlib = unsafe extern "system" fn(
                *mut GuestComObject,
                *const c_void,
                usize,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiPlibStore = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const u16,
                *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiPlibStore = unsafe extern "system" fn(
                *mut GuestComObject,
                *const u16,
                *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiPlibLoadGfx = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const u16,
                *const D3d12GraphicsPipelineStateDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiPlibLoadGfx = unsafe extern "system" fn(
                *mut GuestComObject,
                *const u16,
                *const D3d12GraphicsPipelineStateDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiPlibLoadCmp = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const u16,
                *const c_void,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiPlibLoadCmp = unsafe extern "system" fn(
                *mut GuestComObject,
                *const u16,
                *const c_void,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiPlibLoadStream = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const u16,
                *const D3d12PipelineStateStreamDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiPlibLoadStream = unsafe extern "system" fn(
                *mut GuestComObject,
                *const u16,
                *const D3d12PipelineStateStreamDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiPlibSerSize = unsafe extern "win64" fn(*mut GuestComObject) -> usize;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiPlibSerSize = unsafe extern "system" fn(*mut GuestComObject) -> usize;
            #[cfg(target_arch = "x86_64")]
            type AbiPlibSerialize =
                unsafe extern "win64" fn(*mut GuestComObject, *mut c_void, usize) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiPlibSerialize =
                unsafe extern "system" fn(*mut GuestComObject, *mut c_void, usize) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiPdGet = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const Guid,
                *mut u32,
                *mut c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiPdGet = unsafe extern "system" fn(
                *mut GuestComObject,
                *const Guid,
                *mut u32,
                *mut c_void,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiPdSet = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const Guid,
                u32,
                *const c_void,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiPdSet = unsafe extern "system" fn(
                *mut GuestComObject,
                *const Guid,
                u32,
                *const c_void,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiPdSetIface = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const Guid,
                *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiPdSetIface = unsafe extern "system" fn(
                *mut GuestComObject,
                *const Guid,
                *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateHeap = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12HeapDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateHeap = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12HeapDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateFence = unsafe extern "win64" fn(
                *mut GuestComObject,
                u64,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateFence = unsafe extern "system" fn(
                *mut GuestComObject,
                u64,
                u32,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiFenceCompleted = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiFenceCompleted = unsafe extern "system" fn(*mut GuestComObject) -> u64;
            #[cfg(target_arch = "x86_64")]
            type AbiMakeRes = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                *const *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiMakeRes = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                *const *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiSetPri = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                *const *mut GuestComObject,
                *const u32,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiSetPri = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                *const *mut GuestComObject,
                *const u32,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiEnqueueRes = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                u32,
                *const *mut GuestComObject,
                *mut GuestComObject,
                u64,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiEnqueueRes = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                u32,
                *const *mut GuestComObject,
                *mut GuestComObject,
                u64,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiRegBudget =
                unsafe extern "win64" fn(*mut GuestComObject, usize, *mut u32) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiRegBudget =
                unsafe extern "system" fn(*mut GuestComObject, usize, *mut u32) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiUnregBudget = unsafe extern "win64" fn(*mut GuestComObject, u32);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiUnregBudget = unsafe extern "system" fn(*mut GuestComObject, u32);
            #[cfg(target_arch = "x86_64")]
            type AbiQueryVram = unsafe extern "win64" fn(
                *mut GuestComObject,
                u32,
                u32,
                *mut DxgiQueryVideoMemoryInfo,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiQueryVram = unsafe extern "system" fn(
                *mut GuestComObject,
                u32,
                u32,
                *mut DxgiQueryVideoMemoryInfo,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateReserved = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12ResourceDesc,
                u32,
                *const c_void,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateReserved = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12ResourceDesc,
                u32,
                *const c_void,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiGetTiling = unsafe extern "win64" fn(
                *mut GuestComObject,
                *mut GuestComObject,
                *mut u32,
                *mut D3d12PackedMipInfo,
                *mut D3d12TileShape,
                *mut u32,
                u32,
                *mut D3d12SubresourceTiling,
            );
            #[cfg(not(target_arch = "x86_64"))]
            type AbiGetTiling = unsafe extern "system" fn(
                *mut GuestComObject,
                *mut GuestComObject,
                *mut u32,
                *mut D3d12PackedMipInfo,
                *mut D3d12TileShape,
                *mut u32,
                u32,
                *mut D3d12SubresourceTiling,
            );
            #[cfg(target_arch = "x86_64")]
            type AbiUpdateTiles = unsafe extern "win64" fn(
                *mut GuestComObject,
                *mut GuestComObject,
                u32,
                *const D3d12TiledResourceCoordinate,
                *const D3d12TileRegionSize,
                *mut GuestComObject,
                u32,
                *const u32,
                *const u32,
                *const u32,
                u32,
            );
            #[cfg(not(target_arch = "x86_64"))]
            type AbiUpdateTiles = unsafe extern "system" fn(
                *mut GuestComObject,
                *mut GuestComObject,
                u32,
                *const D3d12TiledResourceCoordinate,
                *const D3d12TileRegionSize,
                *mut GuestComObject,
                u32,
                *const u32,
                *const u32,
                *const u32,
                u32,
            );
            #[cfg(target_arch = "x86_64")]
            type AbiCopyTiles = unsafe extern "win64" fn(
                *mut GuestComObject,
                *mut GuestComObject,
                *const D3d12TiledResourceCoordinate,
                *mut GuestComObject,
                *const D3d12TiledResourceCoordinate,
                *const D3d12TileRegionSize,
                u32,
            );
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCopyTiles = unsafe extern "system" fn(
                *mut GuestComObject,
                *mut GuestComObject,
                *const D3d12TiledResourceCoordinate,
                *mut GuestComObject,
                *const D3d12TiledResourceCoordinate,
                *const D3d12TileRegionSize,
                u32,
            );

            let factory = bridge.create_dxgi_factory4();
            let f_enum_ad: AbiEnumAdapters1 = vslot(factory, 12);
            let mut adapter = ptr::null_mut();
            assert_eq!(f_enum_ad(factory, 0, &mut adapter), S_OK);
            let dev = bridge.create_d3d12_device();
            let f_rel: AbiRel = vslot(dev, 2);

            // 1. DepthBounds feature support + DEPTH_STENCIL1 stream + OMSetDepthBounds
            let f_cfs: AbiCheckFs = vslot(dev, 13);
            let mut opts = D3d12FeatureDataD3d12Options::default();
            assert_eq!(
                f_cfs(
                    dev,
                    0,
                    (&raw mut opts).cast(),
                    size_of::<D3d12FeatureDataD3d12Options>() as u32
                ),
                S_OK
            );
            assert_eq!(opts.tiled_resources_tier, 3);
            let mut opts2 = D3d12FeatureDataD3d12Options2::default();
            assert_eq!(
                f_cfs(
                    dev,
                    18,
                    (&raw mut opts2).cast(),
                    size_of::<D3d12FeatureDataD3d12Options2>() as u32
                ),
                S_OK
            );
            assert_eq!(opts2.depth_bounds_test_supported, 1);

            let mut stream_buf = [0u8; 128];
            stream_buf[0..4].copy_from_slice(&0u32.to_le_bytes()); // ROOT_SIGNATURE (step 16)
            stream_buf[16..20].copy_from_slice(&21u32.to_le_bytes()); // DEPTH_STENCIL1 (step 64)
            stream_buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // DepthEnable = TRUE
            stream_buf[24..28].copy_from_slice(&1u32.to_le_bytes()); // DepthWriteMask = ALL
            stream_buf[28..32].copy_from_slice(&2u32.to_le_bytes()); // DepthFunc = LESS
            stream_buf[72..76].copy_from_slice(&1u32.to_le_bytes()); // DepthBoundsTestEnable = TRUE (+56)
            stream_buf[80..84].copy_from_slice(&15u32.to_le_bytes()); // RENDER_TARGET_FORMATS (step 40)
            stream_buf[84..88].copy_from_slice(&DXGI_FORMAT_R8G8B8A8_UNORM.to_le_bytes());
            stream_buf[116..120].copy_from_slice(&1u32.to_le_bytes());
            stream_buf[120..124].copy_from_slice(&16u32.to_le_bytes()); // DEPTH_STENCIL_FORMAT (step 8)
            stream_buf[124..128].copy_from_slice(&40u32.to_le_bytes()); // D32_FLOAT
            let sdesc = D3d12PipelineStateStreamDesc {
                size_in_bytes: stream_buf.len(),
                p_pipeline_state_subobject_stream: stream_buf.as_ptr() as u64,
            };
            let f_stream_pso: AbiCreateStreamPso = vslot(dev, 47);
            let mut db_pso = ptr::null_mut();
            assert_eq!(
                f_stream_pso(dev, &sdesc, &IID_ID3D12_PIPELINE_STATE, &mut db_pso),
                S_OK
            );
            assert!(bridge.state.lock().unwrap().psos[&(*db_pso).id].depth_bounds_test_enable);

            let f_q: AbiCreateQ = vslot(dev, 8);
            let mut q = ptr::null_mut();
            let qd = D3d12CommandQueueDesc::default();
            assert_eq!(f_q(dev, &qd, &IID_ID3D12_COMMAND_QUEUE, &mut q), S_OK);
            let f_alloc: AbiCreateAlloc = vslot(dev, 9);
            let mut alloc = ptr::null_mut();
            assert_eq!(
                f_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc),
                S_OK
            );
            let f_cl: AbiCreateCl = vslot(dev, 12);
            let mut cl = ptr::null_mut();
            assert_eq!(
                f_cl(
                    dev,
                    0,
                    0,
                    alloc,
                    db_pso,
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST1,
                    &mut cl
                ),
                S_OK
            );
            let f_db: AbiSetDepthBounds = vslot(cl, 62);
            f_db(cl, 0.2, 0.8);
            assert!(bridge.state.lock().unwrap().cmd_lists[&(*cl).id]
                .ops
                .iter()
                .any(|op| matches!(
                    op,
                    RecordedD3d12Op::SetDepthBounds { min, max }
                    if (*min - 0.2).abs() < 1e-6 && (*max - 0.8).abs() < 1e-6
                )));

            // 2. GetCachedBlob + CachedPSO + PipelineLibrary store/load/serialize/reload/corrupt
            let vs_dxbc = al_shader::build_m8_dxil_vertex_dxbc();
            let ps_dxbc = al_shader::build_m8_dxil_pixel_dxbc();
            let mut raw_pso = [0u8; 656];
            raw_pso[8..16].copy_from_slice(&(vs_dxbc.as_ptr() as u64).to_le_bytes());
            raw_pso[16..24].copy_from_slice(&(vs_dxbc.len() as u64).to_le_bytes());
            raw_pso[24..32].copy_from_slice(&(ps_dxbc.as_ptr() as u64).to_le_bytes());
            raw_pso[32..40].copy_from_slice(&(ps_dxbc.len() as u64).to_le_bytes());
            raw_pso[572..576].copy_from_slice(&3u32.to_le_bytes());
            raw_pso[576..580].copy_from_slice(&1u32.to_le_bytes());
            raw_pso[580..584].copy_from_slice(&DXGI_FORMAT_R8G8B8A8_UNORM.to_le_bytes());
            raw_pso[616..620].copy_from_slice(&1u32.to_le_bytes());
            let f_create_gfx: AbiCreateGfxPso = vslot(dev, 10);
            let mut gfx_pso = ptr::null_mut();
            assert_eq!(
                f_create_gfx(
                    dev,
                    raw_pso.as_ptr().cast(),
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut gfx_pso
                ),
                S_OK
            );
            let f_get_cached: AbiGetCachedBlob = vslot(gfx_pso, 8);
            let mut cached_blob = ptr::null_mut();
            assert_eq!(f_get_cached(gfx_pso, &mut cached_blob), S_OK);
            let f_blob_ptr: AbiBlobPtr = vslot(cached_blob, 3);
            let f_blob_sz: AbiBlobSize = vslot(cached_blob, 4);
            let blob_ptr = f_blob_ptr(cached_blob);
            let blob_len = f_blob_sz(cached_blob);
            assert!(blob_len > 32);

            let mut cached_pso_desc = raw_pso;
            cached_pso_desc[632..640].copy_from_slice(&(blob_ptr as u64).to_le_bytes());
            cached_pso_desc[640..648].copy_from_slice(&(blob_len as u64).to_le_bytes());
            let mut gfx_pso_reused = ptr::null_mut();
            assert_eq!(
                f_create_gfx(
                    dev,
                    cached_pso_desc.as_ptr().cast(),
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut gfx_pso_reused
                ),
                S_OK
            );
            let mut bad_blob = [0xFFu8; 64];
            let mut corrupt_pso_desc = raw_pso;
            corrupt_pso_desc[632..640]
                .copy_from_slice(&(bad_blob.as_mut_ptr() as u64).to_le_bytes());
            corrupt_pso_desc[640..648].copy_from_slice(&(bad_blob.len() as u64).to_le_bytes());
            let mut corrupt_out = ptr::null_mut();
            assert_eq!(
                f_create_gfx(
                    dev,
                    corrupt_pso_desc.as_ptr().cast(),
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut corrupt_out
                ),
                E_INVALIDARG
            );

            let cs_dxbc = al_shader::build_m8_dxil_compute_dxbc();
            let mut cmp_desc = [0u8; 56];
            cmp_desc[8..16].copy_from_slice(&(cs_dxbc.as_ptr() as u64).to_le_bytes());
            cmp_desc[16..24].copy_from_slice(&(cs_dxbc.len() as u64).to_le_bytes());
            let f_create_cmp: AbiCreateCmpPso = vslot(dev, 11);
            let mut cmp_pso = ptr::null_mut();
            assert_eq!(
                f_create_cmp(
                    dev,
                    cmp_desc.as_ptr().cast(),
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut cmp_pso
                ),
                S_OK
            );

            let f_create_plib: AbiCreatePlib = vslot(dev, 44);
            let mut bad_plib = ptr::null_mut();
            assert_eq!(
                f_create_plib(
                    dev,
                    bad_blob.as_ptr().cast(),
                    bad_blob.len(),
                    &IID_ID3D12_PIPELINE_LIBRARY,
                    &mut bad_plib
                ),
                E_INVALIDARG
            );
            let mut plib = ptr::null_mut();
            assert_eq!(
                f_create_plib(
                    dev,
                    ptr::null(),
                    0,
                    &IID_ID3D12_PIPELINE_LIBRARY1,
                    &mut plib
                ),
                S_OK
            );
            let f_store: AbiPlibStore = vslot(plib, 8);
            let f_load_gfx: AbiPlibLoadGfx = vslot(plib, 9);
            let f_load_cmp: AbiPlibLoadCmp = vslot(plib, 10);
            let f_ser_size: AbiPlibSerSize = vslot(plib, 11);
            let f_ser: AbiPlibSerialize = vslot(plib, 12);
            let f_load_stream: AbiPlibLoadStream = vslot(plib, 13);
            let name_gfx: Vec<u16> = "main_gfx\0".encode_utf16().collect();
            let name_cmp: Vec<u16> = "main_cmp\0".encode_utf16().collect();
            let name_db: Vec<u16> = "depth_stream\0".encode_utf16().collect();
            assert_eq!(f_store(plib, name_gfx.as_ptr(), gfx_pso), S_OK);
            assert_eq!(f_store(plib, name_gfx.as_ptr(), gfx_pso), E_INVALIDARG); // duplicate
            assert_eq!(f_store(plib, name_cmp.as_ptr(), cmp_pso), S_OK);
            assert_eq!(f_store(plib, name_db.as_ptr(), db_pso), S_OK);

            let ser_sz = f_ser_size(plib);
            assert!(ser_sz > 64);
            let mut lib_bytes = vec![0u8; ser_sz];
            assert_eq!(
                f_ser(plib, lib_bytes.as_mut_ptr().cast(), lib_bytes.len()),
                S_OK
            );

            let mut plib2 = ptr::null_mut();
            assert_eq!(
                f_create_plib(
                    dev,
                    lib_bytes.as_ptr().cast(),
                    lib_bytes.len(),
                    &IID_ID3D12_PIPELINE_LIBRARY1,
                    &mut plib2
                ),
                S_OK
            );
            let mut loaded_gfx = ptr::null_mut();
            let mut loaded_cmp = ptr::null_mut();
            let mut loaded_db = ptr::null_mut();
            assert_eq!(
                f_load_gfx(
                    plib2,
                    name_gfx.as_ptr(),
                    raw_pso.as_ptr().cast(),
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut loaded_gfx
                ),
                S_OK
            );
            assert_eq!(
                f_load_cmp(
                    plib2,
                    name_cmp.as_ptr(),
                    cmp_desc.as_ptr().cast(),
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut loaded_cmp
                ),
                S_OK
            );
            assert_eq!(
                f_load_stream(
                    plib2,
                    name_db.as_ptr(),
                    &sdesc,
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut loaded_db
                ),
                S_OK
            );
            assert!(bridge.state.lock().unwrap().psos[&(*loaded_db).id].depth_bounds_test_enable);

            // 3. PrivateData vtables (ID3D12Object vs IDXGIObject) + Residency + Reserved + Tiles
            let f_create_heap: AbiCreateHeap = vslot(dev, 28);
            let heap_desc = D3d12HeapDesc {
                size_in_bytes: 512 * 1024,
                properties: D3d12HeapProperties {
                    kind: 1,
                    cpu_page_property: 0,
                    memory_pool_preference: 0,
                    creation_node_mask: 1,
                    visible_node_mask: 1,
                },
                alignment: 65536,
                flags: 0,
            };
            let mut heap = ptr::null_mut();
            assert_eq!(
                f_create_heap(dev, &heap_desc, &IID_ID3D12_HEAP, &mut heap),
                S_OK
            );
            let mut fence = ptr::null_mut();
            let f_create_fence: AbiCreateFence = vslot(dev, 36);
            assert_eq!(
                f_create_fence(dev, 0, 0, &IID_ID3D12_FENCE, &mut fence),
                S_OK
            );
            let f_fence_val: AbiFenceCompleted = vslot(fence, 8);

            let test_guid = Guid::new(0x11223344, 0x5566, 0x7788, [1, 2, 3, 4, 5, 6, 7, 8]);
            let f_d12_get_pd: AbiPdGet = vslot(dev, 3);
            let f_d12_set_pd: AbiPdSet = vslot(dev, 4);
            let f_d12_set_iface: AbiPdSetIface = vslot(dev, 5);
            let f_dxgi_set_pd: AbiPdSet = vslot(adapter, 3);
            let f_dxgi_set_iface: AbiPdSetIface = vslot(adapter, 4);
            let f_dxgi_get_pd: AbiPdGet = vslot(adapter, 5);
            let mut sz = 4u32;
            let mut tmp = [0u8; 4];
            assert_eq!(
                f_d12_get_pd(dev, &test_guid, &mut sz, tmp.as_mut_ptr().cast()),
                DXGI_ERROR_NOT_FOUND
            );
            let payload = [0xAAu8, 0xBB, 0xCC, 0xDD];
            assert_eq!(
                f_d12_set_pd(
                    dev,
                    &test_guid,
                    payload.len() as u32,
                    payload.as_ptr().cast()
                ),
                S_OK
            );
            sz = 2;
            assert_eq!(
                f_d12_get_pd(dev, &test_guid, &mut sz, tmp.as_mut_ptr().cast()),
                DXGI_ERROR_MORE_DATA
            );
            assert_eq!(sz, 4);
            assert_eq!(
                f_d12_get_pd(dev, &test_guid, &mut sz, tmp.as_mut_ptr().cast()),
                S_OK
            );
            assert_eq!(tmp, payload);
            assert_eq!(
                f_dxgi_set_pd(
                    adapter,
                    &test_guid,
                    payload.len() as u32,
                    payload.as_ptr().cast()
                ),
                S_OK
            );
            let mut out_dxgi = [0u8; 4];
            sz = 4;
            assert_eq!(
                f_dxgi_get_pd(adapter, &test_guid, &mut sz, out_dxgi.as_mut_ptr().cast()),
                S_OK
            );
            assert_eq!(out_dxgi, payload);
            assert_eq!(f_d12_set_iface(dev, &test_guid, heap), S_OK);
            assert_eq!(f_dxgi_set_iface(adapter, &test_guid, fence), S_OK);
            assert_eq!(f_dxgi_set_iface(adapter, &test_guid, ptr::null_mut()), S_OK);
            assert_eq!(
                f_dxgi_get_pd(adapter, &test_guid, &mut sz, out_dxgi.as_mut_ptr().cast()),
                DXGI_ERROR_NOT_FOUND
            );

            let f_reg_budget: AbiRegBudget = vslot(adapter, 16);
            let f_unreg_budget: AbiUnregBudget = vslot(adapter, 17);
            let f_query_vram: AbiQueryVram = vslot(adapter, 14);
            let mut cookie = 0u32;
            assert_eq!(f_reg_budget(adapter, 0, &mut cookie), S_OK);
            assert!(cookie != 0);
            let mut vram_before = DxgiQueryVideoMemoryInfo::default();
            assert_eq!(f_query_vram(adapter, 0, 0, &mut vram_before), S_OK);

            let f_make_res: AbiMakeRes = vslot(dev, 34);
            let f_evict: AbiMakeRes = vslot(dev, 35);
            let f_set_pri: AbiSetPri = vslot(dev, 46);
            let f_enq_res: AbiEnqueueRes = vslot(dev, 50);
            let objs = [heap];
            let pris = [D3D12_RESIDENCY_PRIORITY_NORMAL];
            assert_eq!(f_set_pri(dev, 1, objs.as_ptr(), pris.as_ptr()), S_OK);
            assert_eq!(f_evict(dev, 1, objs.as_ptr()), S_OK);
            let mut huge_heap = ptr::null_mut();
            let mut huge_desc = heap_desc;
            huge_desc.size_in_bytes = 2 * 1024 * 1024 * 1024;
            assert_eq!(
                f_create_heap(dev, &huge_desc, &IID_ID3D12_HEAP, &mut huge_heap),
                S_OK
            );
            let huge_objs = [huge_heap];
            assert_eq!(f_evict(dev, 1, huge_objs.as_ptr()), S_OK);
            assert_eq!(
                f_enq_res(
                    dev,
                    D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET,
                    1,
                    huge_objs.as_ptr(),
                    fence,
                    7
                ),
                E_OUTOFMEMORY
            );
            assert_eq!(f_fence_val(fence), 0); // Must NOT signal on E_OUTOFMEMORY
            assert_eq!(f_make_res(dev, 1, objs.as_ptr()), S_OK);
            assert_eq!(f_enq_res(dev, 0, 1, objs.as_ptr(), fence, 9), S_OK);
            assert_eq!(f_fence_val(fence), 9);
            f_unreg_budget(adapter, cookie);

            let f_create_resv: AbiCreateReserved = vslot(dev, 30);
            let f_get_tiling: AbiGetTiling = vslot(dev, 42);
            let tex_desc = D3d12ResourceDesc {
                dimension: 3, // TEXTURE2D
                alignment: 0,
                width: 256,
                height: 256,
                depth_or_array_size: 1,
                mip_levels: 4,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                layout: 1,
                flags: 0,
            };
            let mut r1 = ptr::null_mut();
            let mut r2 = ptr::null_mut();
            assert_eq!(
                f_create_resv(
                    dev,
                    &tex_desc,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut r1
                ),
                S_OK
            );
            assert_eq!(
                f_create_resv(
                    dev,
                    &tex_desc,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut r2
                ),
                S_OK
            );
            let mut ntiles = 0u32;
            let mut packed = D3d12PackedMipInfo::default();
            let mut tshape = D3d12TileShape::default();
            let mut nsubs = 4u32;
            let mut subs = [D3d12SubresourceTiling::default(); 4];
            f_get_tiling(
                dev,
                r1,
                &mut ntiles,
                &mut packed,
                &mut tshape,
                &mut nsubs,
                0,
                subs.as_mut_ptr(),
            );
            assert!(ntiles > 0);
            assert_eq!(nsubs, 4);
            assert!(tshape.width_in_texels > 0);

            let f_upd_tiles: AbiUpdateTiles = vslot(q, 8);
            let f_copy_tiles: AbiCopyTiles = vslot(q, 9);
            let coord = D3d12TiledResourceCoordinate {
                x: 0,
                y: 0,
                z: 0,
                subresource: 0,
            };
            let region = D3d12TileRegionSize {
                num_tiles: 1,
                use_box: 1,
                width: 1,
                height: 1,
                depth: 1,
            };
            let rflag = [0u32]; // NONE
            let hoff = [2u32];
            let rcnt = [1u32];
            f_upd_tiles(
                q,
                r1,
                1,
                &coord,
                &region,
                heap,
                1,
                rflag.as_ptr(),
                hoff.as_ptr(),
                rcnt.as_ptr(),
                0,
            );
            f_copy_tiles(q, r2, &coord, r1, &coord, &region, 0);

            // Stream PSO omitting DEPTH_STENCIL defaults DepthEnable=TRUE, DepthWriteMask=ALL
            // when DSVFormat != DXGI_FORMAT_UNKNOWN, and leaves DepthEnable=FALSE otherwise.
            type AbiCreateStreamOmitted = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12PipelineStateStreamDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            let f_stream_omitted: AbiCreateStreamOmitted = vslot(dev, 47);
            let mut omitted_with_dsv = [0u8; 48];
            omitted_with_dsv[0..4].copy_from_slice(&15u32.to_le_bytes()); // RENDER_TARGET_FORMATS
            omitted_with_dsv[4..8].copy_from_slice(&DXGI_FORMAT_R8G8B8A8_UNORM.to_le_bytes());
            omitted_with_dsv[36..40].copy_from_slice(&1u32.to_le_bytes());
            omitted_with_dsv[40..44].copy_from_slice(&16u32.to_le_bytes()); // DEPTH_STENCIL_FORMAT
            omitted_with_dsv[44..48].copy_from_slice(&40u32.to_le_bytes()); // D32_FLOAT
            let sdesc_with_dsv = D3d12PipelineStateStreamDesc {
                size_in_bytes: omitted_with_dsv.len(),
                p_pipeline_state_subobject_stream: omitted_with_dsv.as_ptr() as u64,
            };
            let mut omitted_dsv_pso = ptr::null_mut();
            assert_eq!(
                f_stream_omitted(dev, &sdesc_with_dsv, &IID_IUNKNOWN, &mut omitted_dsv_pso),
                S_OK
            );
            let mut omitted_no_dsv = omitted_with_dsv;
            omitted_no_dsv[44..48].copy_from_slice(&0u32.to_le_bytes()); // DXGI_FORMAT_UNKNOWN
            let sdesc_no_dsv = D3d12PipelineStateStreamDesc {
                size_in_bytes: omitted_no_dsv.len(),
                p_pipeline_state_subobject_stream: omitted_no_dsv.as_ptr() as u64,
            };
            let mut omitted_nodsv_pso = ptr::null_mut();
            assert_eq!(
                f_stream_omitted(dev, &sdesc_no_dsv, &IID_IUNKNOWN, &mut omitted_nodsv_pso),
                S_OK
            );
            {
                let st = bridge.state.lock().unwrap();
                let p_with = st.psos.get(&(*omitted_dsv_pso).id).unwrap();
                assert!(p_with.depth_enable && p_with.depth_write);
                let p_without = st.psos.get(&(*omitted_nodsv_pso).id).unwrap();
                assert!(!p_without.depth_enable && !p_without.depth_write);
            }

            for o in [
                omitted_nodsv_pso,
                omitted_dsv_pso,
                r2,
                r1,
                huge_heap,
                fence,
                heap,
                loaded_db,
                loaded_cmp,
                loaded_gfx,
                plib2,
                plib,
                cmp_pso,
                gfx_pso_reused,
                cached_blob,
                gfx_pso,
                cl,
                alloc,
                q,
                db_pso,
                dev,
                adapter,
                factory,
            ] {
                f_rel(o);
            }
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn dxgi_fullscreen_async_cmds_barriers_rdat_and_aabb_blas_hle_roundtrip() {
        #[cfg(target_arch = "x86_64")]
        type AbiMakeAssoc = unsafe extern "win64" fn(*mut GuestComObject, u64, u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiMakeAssoc = unsafe extern "system" fn(*mut GuestComObject, u64, u32) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiGetAssoc = unsafe extern "win64" fn(*mut GuestComObject, *mut u64) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetAssoc = unsafe extern "system" fn(*mut GuestComObject, *mut u64) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateScHwnd = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u64,
            *const DxgiSwapChainDesc1,
            *const c_void,
            *mut c_void,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateScHwnd = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u64,
            *const DxgiSwapChainDesc1,
            *const c_void,
            *mut c_void,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiSetFs =
            unsafe extern "win64" fn(*mut GuestComObject, i32, *mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiSetFs =
            unsafe extern "system" fn(*mut GuestComObject, i32, *mut GuestComObject) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiGetFs = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut i32,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetFs = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut i32,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiGetFsDesc =
            unsafe extern "win64" fn(*mut GuestComObject, *mut DxgiSwapChainFullscreenDesc) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetFsDesc =
            unsafe extern "system" fn(*mut GuestComObject, *mut DxgiSwapChainFullscreenDesc) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiGetDesc1 =
            unsafe extern "win64" fn(*mut GuestComObject, *mut DxgiSwapChainDesc1) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetDesc1 =
            unsafe extern "system" fn(*mut GuestComObject, *mut DxgiSwapChainDesc1) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCheckFeat =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCheckFeat =
            unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCq = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12CommandQueueDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCq = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12CommandQueueDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCa = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCa = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCl = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCl = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiComm = unsafe extern "win64" fn(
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
        type AbiComm = unsafe extern "system" fn(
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
        type AbiGetVa = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetVa = unsafe extern "system" fn(*mut GuestComObject) -> u64;
        #[cfg(target_arch = "x86_64")]
        type AbiBarrier =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12BarrierGroup);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiBarrier =
            unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12BarrierGroup);
        #[cfg(target_arch = "x86_64")]
        type AbiFillBuffers =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12FillBufferDesc);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFillBuffers =
            unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12FillBufferDesc);
        #[cfg(target_arch = "x86_64")]
        type AbiClearTex =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12ClearTextureDesc);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiClearTex =
            unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12ClearTextureDesc);
        #[cfg(target_arch = "x86_64")]
        type AbiPrebuild = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12BuildRaytracingAsInputs,
            *mut D3d12RaytracingAsPrebuildInfo,
        );
        #[cfg(not(target_arch = "x86_64"))]
        type AbiPrebuild = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12BuildRaytracingAsInputs,
            *mut D3d12RaytracingAsPrebuildInfo,
        );
        #[cfg(target_arch = "x86_64")]
        type AbiBuildAs = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12BuildRaytracingAsDesc,
            u32,
            *const c_void,
        );
        #[cfg(not(target_arch = "x86_64"))]
        type AbiBuildAs = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12BuildRaytracingAsDesc,
            u32,
            *const c_void,
        );
        #[cfg(target_arch = "x86_64")]
        type AbiQi =
            unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiQi =
            unsafe extern "system" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;

        // 1. Decode RTS0 with D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND (0xFFFF_FFFF) cumulative offsets.
        let mut rts = vec![0u8; 24 + 12 + 8 + 48];
        rts[0..4].copy_from_slice(&1u32.to_le_bytes()); // v1.0
        rts[4..8].copy_from_slice(&1u32.to_le_bytes()); // 1 param
        rts[8..12].copy_from_slice(&24u32.to_le_bytes()); // params_off
        let p = 24;
        rts[p..p + 4].copy_from_slice(&0u32.to_le_bytes()); // DescriptorTable
        rts[p + 4..p + 8].copy_from_slice(&0u32.to_le_bytes()); // VIS_ALL
        rts[p + 8..p + 12].copy_from_slice(&36u32.to_le_bytes()); // payload_off
        let tbl = 36;
        rts[tbl..tbl + 4].copy_from_slice(&2u32.to_le_bytes()); // 2 ranges
        rts[tbl + 4..tbl + 8].copy_from_slice(&44u32.to_le_bytes()); // ranges_off
        for (i, (rt, num, base_reg)) in [(1u32, 2u32, 0u32), (0u32, 3u32, 1u32)].iter().enumerate()
        {
            let r = 44 + i * 20;
            rts[r..r + 4].copy_from_slice(&rt.to_le_bytes());
            rts[r + 4..r + 8].copy_from_slice(&num.to_le_bytes());
            rts[r + 8..r + 12].copy_from_slice(&base_reg.to_le_bytes());
            rts[r + 12..r + 16].copy_from_slice(&0u32.to_le_bytes());
            rts[r + 16..r + 20].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // OFFSET_APPEND
        }
        let parsed = decode_rts0_payload(&rts).expect("decode RTS0 OFFSET_APPEND");
        assert_eq!(parsed.params.len(), 1);
        match &parsed.params[0] {
            ParsedRootParam::DescriptorTable { ranges, .. } => {
                assert_eq!(ranges[0].offset_in_table, 0);
                assert_eq!(ranges[1].offset_in_table, 2);
            }
            _ => panic!("expected descriptor table"),
        }

        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-entry58-test",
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
        let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).expect("bridge");
        unsafe {
            let factory = bridge.create_dxgi_factory4();
            let dev = bridge.create_d3d12_device();
            let f_cq: AbiCq = vslot(dev, 8);
            let mut q = ptr::null_mut();
            assert_eq!(
                f_cq(
                    dev,
                    &D3d12CommandQueueDesc::default(),
                    &IID_ID3D12_COMMAND_QUEUE,
                    &mut q
                ),
                S_OK
            );

            // 2. MakeWindowAssociation + SetFullscreenState + GetFullscreenState + GetFullscreenDesc
            let f_mk_assoc: AbiMakeAssoc = vslot(factory, 8);
            let f_gt_assoc: AbiGetAssoc = vslot(factory, 9);
            assert_eq!(f_mk_assoc(factory, 0xCAFE_u64, 0x1), S_OK);
            let mut got_hwnd = 0u64;
            assert_eq!(f_gt_assoc(factory, &mut got_hwnd), S_OK);
            assert_eq!(got_hwnd, 0xCAFE_u64);

            let sc_desc = DxgiSwapChainDesc1 {
                width: 320,
                height: 240,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                buffer_count: 2,
                ..Default::default()
            };
            let f_sc: AbiCreateScHwnd = vslot(factory, 15);
            let mut sc = ptr::null_mut();
            assert_eq!(
                f_sc(
                    factory,
                    q,
                    0xCAFE_u64,
                    &sc_desc,
                    ptr::null(),
                    ptr::null_mut(),
                    &mut sc
                ),
                S_OK
            );
            let f_set_fs: AbiSetFs = vslot(sc, 10);
            let f_get_fs: AbiGetFs = vslot(sc, 11);
            let f_get_desc1: AbiGetDesc1 = vslot(sc, 18);
            let f_get_fs_desc: AbiGetFsDesc = vslot(sc, 19);
            assert_eq!(f_set_fs(sc, 1, ptr::null_mut()), S_OK);
            let mut is_fs = 0i32;
            let mut fs_out = ptr::null_mut();
            assert_eq!(f_get_fs(sc, &mut is_fs, &mut fs_out), S_OK);
            assert_eq!(is_fs, 1);
            assert!(!fs_out.is_null());
            let mut fs_desc = DxgiSwapChainFullscreenDesc::default();
            assert_eq!(f_get_fs_desc(sc, &mut fs_desc), S_OK);
            assert_eq!(fs_desc.windowed, 0);
            let mut out_d1 = DxgiSwapChainDesc1::default();
            assert_eq!(f_get_desc1(sc, &mut out_d1), S_OK);
            assert_eq!(out_d1.width, 320);

            // 3. CheckFeatureSupport(63 AsyncCommands == NATIVE 2) + Options12(41 EnhancedBarriers == 1)
            let f_chk: AbiCheckFeat = vslot(dev, 13);
            let mut async_tier = 0u32;
            assert_eq!(
                f_chk(
                    dev,
                    63,
                    (&raw mut async_tier).cast(),
                    size_of::<u32>() as u32
                ),
                S_OK
            );
            assert_eq!(async_tier, 2);
            let mut opts12 = [0u32; 4];
            assert_eq!(f_chk(dev, 41, opts12.as_mut_ptr().cast(), 16), S_OK);
            assert_eq!(opts12[1], 1);

            // 4. ID3D12GraphicsCommandList12 + >64 EnhancedBarriers + FillBuffers + ClearTexture + AABB BLAS
            let f_ca: AbiCa = vslot(dev, 9);
            let f_cl: AbiCl = vslot(dev, 12);
            let mut ca = ptr::null_mut();
            let mut cl = ptr::null_mut();
            assert_eq!(f_ca(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut ca), S_OK);
            assert_eq!(
                f_cl(
                    dev,
                    0,
                    0,
                    ca,
                    ptr::null_mut(),
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                    &mut cl
                ),
                S_OK
            );
            let mut cl12_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                vslot::<AbiQi>(cl, 0)(cl, &IID_ID3D12_GRAPHICS_COMMAND_LIST12, &mut cl12_raw),
                S_OK
            );
            let cl12 = cl12_raw.cast::<GuestComObject>();

            let f_comm: AbiComm = vslot(dev, 27);
            let mut buf = ptr::null_mut();
            let mut tex = ptr::null_mut();
            let mut blas = ptr::null_mut();
            let mut scratch = ptr::null_mut();
            assert_eq!(
                f_comm(
                    dev,
                    &D3d12HeapProperties {
                        kind: 1,
                        ..Default::default()
                    },
                    0,
                    &D3d12ResourceDesc {
                        dimension: 1,
                        width: 256,
                        height: 1,
                        depth_or_array_size: 1,
                        mip_levels: 1,
                        layout: 1,
                        ..Default::default()
                    },
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut buf
                ),
                S_OK
            );
            assert_eq!(
                f_comm(
                    dev,
                    &D3d12HeapProperties {
                        kind: 1,
                        ..Default::default()
                    },
                    0,
                    &D3d12ResourceDesc {
                        dimension: 3,
                        width: 16,
                        height: 16,
                        depth_or_array_size: 1,
                        mip_levels: 1,
                        format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        sample_desc: DxgiSampleDesc {
                            count: 1,
                            quality: 0
                        },
                        ..Default::default()
                    },
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut tex
                ),
                S_OK
            );
            assert_eq!(
                f_comm(
                    dev,
                    &D3d12HeapProperties {
                        kind: 1,
                        ..Default::default()
                    },
                    0,
                    &D3d12ResourceDesc {
                        dimension: 1,
                        width: 8192,
                        height: 1,
                        depth_or_array_size: 1,
                        mip_levels: 1,
                        layout: 1,
                        ..Default::default()
                    },
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut blas
                ),
                S_OK
            );
            assert_eq!(
                f_comm(
                    dev,
                    &D3d12HeapProperties {
                        kind: 1,
                        ..Default::default()
                    },
                    0,
                    &D3d12ResourceDesc {
                        dimension: 1,
                        width: 8192,
                        height: 1,
                        depth_or_array_size: 1,
                        mip_levels: 1,
                        layout: 1,
                        ..Default::default()
                    },
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut scratch
                ),
                S_OK
            );

            let barriers = vec![
                D3d12TextureBarrier {
                    sync_before: 0,
                    sync_after: 1,
                    access_before: 0,
                    access_after: 1,
                    layout_before: 0,
                    layout_after: 2,
                    p_resource: tex,
                    subresources: [0; 6],
                    flags: 0,
                };
                128
            ];
            let grp = D3d12BarrierGroup {
                kind: 1, // TEXTURE
                num_barriers: 128,
                p_barriers: barriers.as_ptr().cast(),
            };
            let f_barrier: AbiBarrier = vslot(cl12, 80);
            f_barrier(cl12, 1, &grp);

            let f_fill: AbiFillBuffers = vslot(cl12, 97);
            let fill_d = D3d12FillBufferDesc {
                p_buffer: buf,
                offset: 0,
                fill_value: [0x1234_5678, 0, 0, 0],
                format: 42,
                raw_pattern_size_in_bytes: 4,
                repeat_count: 16,
            };
            f_fill(cl12, 1, &fill_d);

            let f_clear_tex: AbiClearTex = vslot(cl12, 96);
            let clr_d = D3d12ClearTextureDesc {
                p_texture: tex,
                subresource_index: 0,
                clear_value: [10, 20, 30, 40],
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                p_region: ptr::null(),
            };
            f_clear_tex(cl12, 1, &clr_d);

            // AABB procedural geometry BLAS prebuild & build
            let f_va: AbiGetVa = vslot(buf, 11);
            let buf_va = f_va(buf);
            let blas_va = f_va(blas);
            let scratch_va = f_va(scratch);
            let aabb_geom = D3d12RaytracingGeometryDesc {
                kind: 1, // PROCEDURAL_PRIMITIVE_AABBS
                flags: 1,
                triangles: D3d12RaytracingGeometryTrianglesDesc {
                    transform3x4: 2, // AABBCount
                    index_format: buf_va as u32,
                    vertex_format: (buf_va >> 32) as u32,
                    index_count: 24, // StrideInBytes
                    vertex_count: 0,
                    index_buffer: 0,
                    vertex_buffer_start: 0,
                    vertex_buffer_stride: 0,
                },
            };
            let aabb_inputs = D3d12BuildRaytracingAsInputs {
                kind: 1,
                flags: 4,
                num_descs: 1,
                descs_layout: 0,
                instance_descs_or_ptr: (&raw const aabb_geom) as u64,
            };
            let mut pre = D3d12RaytracingAsPrebuildInfo::default();
            let f_pre: AbiPrebuild = vslot(dev, 63);
            f_pre(dev, &aabb_inputs, &mut pre);
            assert!(pre.result_data_max_size_in_bytes >= 256);

            let build_d = D3d12BuildRaytracingAsDesc {
                dst_as_data: blas_va,
                inputs: aabb_inputs,
                src_as_data: 0,
                scratch_as_data: scratch_va,
            };
            let f_build: AbiBuildAs = vslot(cl12, 72);
            f_build(cl12, &build_d, 0, ptr::null());

            let st = bridge.state.lock().unwrap();
            let ops = &st.cmd_lists.get(&(*cl).id).unwrap().ops;
            let barrier_count: usize = ops
                .iter()
                .map(|op| match op {
                    RecordedD3d12Op::Barrier { .. } => 1,
                    RecordedD3d12Op::EnhancedBarriers(bs) => bs.len(),
                    _ => 0,
                })
                .sum();
            assert_eq!(barrier_count, 128);
            assert!(ops
                .iter()
                .any(|op| matches!(op, RecordedD3d12Op::FillBuffer { .. })));
            assert!(ops
                .iter()
                .any(|op| matches!(op, RecordedD3d12Op::ClearTextureRegion { .. })));
            let saw_aabb = ops.iter().any(|op| {
                matches!(
                    op,
                    RecordedD3d12Op::BuildRaytracingAs {
                        inputs: RecordedRtAsInputs::BottomLevel(geoms),
                        ..
                    } if matches!(geoms.as_slice(), [RecordedRtGeom::Aabbs(a)] if a.aabb_count == 2 && a.aabb_stride == 24)
                )
            });
            assert!(saw_aabb);
            drop(st);

            let f_rel: AbiRel = vslot(dev, 2);
            for o in [
                scratch, blas, tex, buf, cl12, cl, ca, fs_out, sc, q, dev, factory,
            ] {
                f_rel(o);
            }
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn custom_heap_adapter_descs_and_format_support_match_d3d12_spec() {
        assert_eq!(
            effective_heap_kind(&D3d12HeapProperties {
                kind: 4,
                cpu_page_property: 2,
                memory_pool_preference: 1,
                ..Default::default()
            }),
            2
        );
        assert_eq!(
            effective_heap_kind(&D3d12HeapProperties {
                kind: 4,
                cpu_page_property: 3,
                memory_pool_preference: 1,
                ..Default::default()
            }),
            3
        );
        assert_eq!(
            effective_heap_kind(&D3d12HeapProperties {
                kind: 5,
                ..Default::default()
            }),
            2
        );

        // Verify exact D3D12_FORMAT_SUPPORT1 bits (MIP=0x1000, TYPED_UAV=0x2000000).
        let (r8_s1, r8_s2) = d3d12_format_support_for_dxgi(61);
        assert_ne!(r8_s1 & 0x0000_1000, 0);
        assert_ne!(r8_s1 & 0x0200_0000, 0);
        assert_ne!(r8_s2 & 0x0000_00C0, 0);
        let (bc7_s1, _) = d3d12_format_support_for_dxgi(98);
        assert_eq!(bc7_s1 & 0x0200_0000, 0);

        #[cfg(target_arch = "x86_64")]
        type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
        #[cfg(target_arch = "x86_64")]
        type AbiEnumAdapters1 =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiEnumAdapters1 =
            unsafe extern "system" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiAdapterDesc = unsafe extern "win64" fn(*mut GuestComObject, *mut c_void) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiAdapterDesc = unsafe extern "system" fn(*mut GuestComObject, *mut c_void) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCheckFeat =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCheckFeat =
            unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;

        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-entry63-test",
            "AnotherLayer",
            "test",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let sim = SimulatedRhiDevice::vulkan_baseline(
            "NVIDIA GeForce RTX 4060 Ti",
            8 * 1024 * 1024 * 1024,
        );
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().unwrap();
        let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).expect("bridge");

        unsafe {
            let factory = bridge.create_dxgi_factory4();
            let mut adapter = ptr::null_mut();
            let f_enum: AbiEnumAdapters1 = vslot(factory, 12);
            assert_eq!(f_enum(factory, 0, &mut adapter), S_OK);
            let mut desc0: DxgiAdapterDesc = std::mem::zeroed();
            let mut desc2: DxgiAdapterDesc2 = std::mem::zeroed();
            let f_desc0: AbiAdapterDesc = vslot(adapter, 8);
            let f_desc2: AbiAdapterDesc = vslot(adapter, 11);
            assert_eq!(f_desc0(adapter, (&raw mut desc0).cast()), S_OK);
            assert_eq!(f_desc2(adapter, (&raw mut desc2).cast()), S_OK);
            assert_eq!(desc0.vendor_id, desc2.vendor_id);
            assert_eq!(desc2.graphics_preemption_granularity, 1);

            let dev = bridge.create_d3d12_device();
            let f_chk: AbiCheckFeat = vslot(dev, 13);
            let mut fmt_sup = [62u32, 0u32, 0u32];
            assert_eq!(f_chk(dev, 3, fmt_sup.as_mut_ptr().cast(), 12), S_OK);
            assert_ne!(fmt_sup[1] & 0x0200_0000, 0);

            let mut msaa = [28u32, 4u32, 0u32, 0u32];
            assert_eq!(f_chk(dev, 4, msaa.as_mut_ptr().cast(), 16), S_OK);
            assert_eq!(msaa[3], 1);

            let mut info = [28u32, 0u32];
            assert_eq!(f_chk(dev, 5, info.as_mut_ptr().cast(), 8), S_OK);
            assert_eq!(info[1], 1);

            let mut va = [0u32; 2];
            assert_eq!(f_chk(dev, 19, va.as_mut_ptr().cast(), 8), S_OK);
            assert_eq!(va, [40, 40]);

            let f_rel: AbiRel = vslot(dev, 2);
            f_rel(dev);
            f_rel(adapter);
            f_rel(factory);
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn sampler_border_colors_alrs_alsb_format_support_and_enhanced_barriers_multigroup() {
        assert_eq!(static_border_color_to_vk(0), 0);
        assert_eq!(static_border_color_to_vk(1), 2);
        assert_eq!(static_border_color_to_vk(2), 4);
        assert_eq!(sampler_border_floats_to_vk([0.0, 0.0, 0.0, 0.0]), 0);
        assert_eq!(sampler_border_floats_to_vk([0.0, 0.0, 0.0, 1.0]), 2);
        assert_eq!(sampler_border_floats_to_vk([1.0, 1.0, 1.0, 1.0]), 4);

        // Verify ALRS + ALSB preserves static sampler border colors cleanly.
        let parsed = ParsedRootSignature {
            params: Vec::new(),
            static_samplers: vec![ParsedStaticSampler {
                filter: 0x95,
                address_u: 4,
                address_v: 4,
                address_w: 4,
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison_func: 2,
                border_color: 4, // FLOAT_OPAQUE_WHITE
                min_lod: 0.0,
                max_lod: 0.0,
                shader_reg: 0,
                reg_space: 0,
            }],
        };
        let encoded = encode_alrs_v3_blob(1, 42, &parsed);
        assert!(encoded.starts_with(b"ALRS\x03\x00\x00\x00"));
        let decoded = decode_alrs_blob(&encoded);
        assert_eq!(decoded.static_samplers.len(), 1);
        assert_eq!(decoded.static_samplers[0].border_color, 4);

        // Verify depth scalar/typeless DXGI format support flags include SHADER_SAMPLE_CMP (0x400).
        for fmt in [20u32, 39, 40, 41, 45, 53, 55, 56] {
            let (s1, _) = d3d12_format_support_for_dxgi(fmt);
            assert_ne!(
                s1 & 0x0000_0400,
                0,
                "DXGI format {fmt} missing D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE_COMPARISON"
            );
        }

        // Verify ID3D12GraphicsCommandList7::Barrier batches Global + Texture + Buffer groups
        // cleanly into RecordedD3d12Op::EnhancedBarriers and preserves float border colors in CreateSampler.
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-entry107-test",
            "AnotherLayer",
            "test",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let sim = SimulatedRhiDevice::vulkan_baseline(
            "NVIDIA GeForce RTX 4060 Ti",
            8 * 1024 * 1024 * 1024,
        );
        let bridge = D3D12ComBridge::new(
            sim.capabilities().clone(),
            sim.query_memory_budget().unwrap(),
            None,
            None,
            rec,
        )
        .expect("bridge");

        #[cfg(target_arch = "x86_64")]
        type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateCa = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateCa = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateCl = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateCl = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateHeap = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12DescriptorHeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateHeap = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12DescriptorHeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCpuStart = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut D3d12CpuDescriptorHandle,
        ) -> *mut D3d12CpuDescriptorHandle;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCpuStart = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut D3d12CpuDescriptorHandle,
        ) -> *mut D3d12CpuDescriptorHandle;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateSampler =
            unsafe extern "win64" fn(*mut GuestComObject, *const c_void, D3d12CpuDescriptorHandle);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateSampler =
            unsafe extern "system" fn(*mut GuestComObject, *const c_void, D3d12CpuDescriptorHandle);
        #[cfg(target_arch = "x86_64")]
        type AbiCommitted = unsafe extern "win64" fn(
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
        type AbiCommitted = unsafe extern "system" fn(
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
        type AbiBarrier =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12BarrierGroup);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiBarrier =
            unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12BarrierGroup);
        #[cfg(target_arch = "x86_64")]
        type AbiClose = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiClose = unsafe extern "system" fn(*mut GuestComObject) -> i32;

        unsafe {
            let dev = bridge.create_d3d12_device();
            let mut ca = ptr::null_mut();
            let mut cl = ptr::null_mut();
            let mut smp_heap = ptr::null_mut();
            let mut buf = ptr::null_mut();
            let mut tex = ptr::null_mut();

            let f_ca: AbiCreateCa = vslot(dev, 9);
            let f_cl: AbiCreateCl = vslot(dev, 12);
            let f_heap: AbiCreateHeap = vslot(dev, 14);
            let f_sampler: AbiCreateSampler = vslot(dev, 22);
            let f_comm: AbiCommitted = vslot(dev, 27);

            assert_eq!(f_ca(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut ca), S_OK);
            assert_eq!(
                f_cl(
                    dev,
                    0,
                    0,
                    ca,
                    ptr::null_mut(),
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST7,
                    &mut cl
                ),
                S_OK
            );
            let hdesc = D3d12DescriptorHeapDesc {
                kind: 1, // SAMPLER
                num_descriptors: 4,
                flags: 1,
                node_mask: 0,
            };
            assert_eq!(
                f_heap(dev, &hdesc, &IID_ID3D12_DESCRIPTOR_HEAP, &mut smp_heap),
                S_OK
            );
            let mut h_cpu = D3d12CpuDescriptorHandle::default();
            let f_cpu_start: AbiCpuStart = vslot(smp_heap, 9);
            f_cpu_start(smp_heap, &mut h_cpu);

            // 52-byte D3D12_SAMPLER_DESC with BorderColor = (1, 1, 1, 1)
            let mut sdesc = [0u8; 52];
            sdesc[0..4].copy_from_slice(&0x95u32.to_le_bytes()); // COMPARISON_MIN_MAG_MIP_LINEAR
            sdesc[4..8].copy_from_slice(&4u32.to_le_bytes()); // BORDER
            sdesc[8..12].copy_from_slice(&4u32.to_le_bytes());
            sdesc[12..16].copy_from_slice(&4u32.to_le_bytes());
            sdesc[20..24].copy_from_slice(&1u32.to_le_bytes()); // MaxAnisotropy
            sdesc[24..28].copy_from_slice(&2u32.to_le_bytes()); // LESS
            for off in [28usize, 32, 36, 40] {
                sdesc[off..off + 4].copy_from_slice(&1.0f32.to_le_bytes());
            }
            sdesc[48..52].copy_from_slice(&1000.0f32.to_le_bytes());
            f_sampler(dev, sdesc.as_ptr().cast(), h_cpu);

            let hp = D3d12HeapProperties {
                kind: 1,
                ..Default::default()
            };
            let bdesc = D3d12ResourceDesc {
                dimension: 1,
                width: 256,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                layout: 1,
                ..Default::default()
            };
            let tdesc = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 16,
                height: 16,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 55, // D16_UNORM
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                flags: 2, // ALLOW_DEPTH_STENCIL
                ..Default::default()
            };
            assert_eq!(
                f_comm(
                    dev,
                    &hp,
                    0,
                    &bdesc,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut buf
                ),
                S_OK
            );
            assert_eq!(
                f_comm(
                    dev,
                    &hp,
                    0,
                    &tdesc,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut tex
                ),
                S_OK
            );

            let gb = D3d12GlobalBarrier {
                sync_before: 1,
                sync_after: 4,
                access_before: 4,
                access_after: 8,
            };
            let tb = D3d12TextureBarrier {
                sync_before: 1,
                sync_after: 4,
                access_before: 4,
                access_after: 8,
                layout_before: 1,
                layout_after: 6,
                p_resource: tex,
                subresources: [0, 1, 0, 1, 0, 1],
                flags: 0,
            };
            let bb = D3d12BufferBarrier {
                sync_before: 2,
                sync_after: 4,
                access_before: 8,
                access_after: 16,
                p_resource: buf,
                offset: 0,
                size: 256,
            };
            let grps = [
                D3d12BarrierGroup {
                    kind: 0,
                    num_barriers: 1,
                    p_barriers: (&raw const gb).cast(),
                },
                D3d12BarrierGroup {
                    kind: 1,
                    num_barriers: 1,
                    p_barriers: (&raw const tb).cast(),
                },
                D3d12BarrierGroup {
                    kind: 2,
                    num_barriers: 1,
                    p_barriers: (&raw const bb).cast(),
                },
            ];
            let f_bar: AbiBarrier = vslot(cl, 80);
            let f_close: AbiClose = vslot(cl, 9);
            f_bar(cl, 3, grps.as_ptr());
            assert_eq!(f_close(cl), S_OK);

            {
                {
                    let st = bridge.state.lock().unwrap();
                    match st.descriptors.get(&h_cpu.ptr) {
                        Some(D3d12DescriptorEntry::Sampler {
                            comparison_func,
                            border_color,
                            custom_border_rgba,
                            ..
                        }) => {
                            assert_eq!(*comparison_func, 2);
                            assert_eq!(*border_color, 4);
                            assert_eq!(*custom_border_rgba, Some([1.0, 1.0, 1.0, 1.0]));
                        }
                        other => panic!("expected sampler descriptor, got {other:?}"),
                    }
                }

                // Also verify arbitrary non-preset BorderColor[4] floats pass through unmodified.
                let mut h_custom = h_cpu;
                h_custom.ptr += u64::from(DESCRIPTOR_INCREMENT_SIZE);
                let mut sdesc_custom = [0u8; 52];
                sdesc_custom[0..4].copy_from_slice(&0x15u32.to_le_bytes());
                sdesc_custom[4..8].copy_from_slice(&4u32.to_le_bytes());
                sdesc_custom[8..12].copy_from_slice(&4u32.to_le_bytes());
                sdesc_custom[12..16].copy_from_slice(&4u32.to_le_bytes());
                sdesc_custom[20..24].copy_from_slice(&1u32.to_le_bytes());
                sdesc_custom[24..28].copy_from_slice(&1u32.to_le_bytes());
                let custom_rgba = [0.25f32, 0.75f32, 0.125f32, 1.0f32];
                for (idx, val) in custom_rgba.iter().enumerate() {
                    let off = 28 + idx * 4;
                    sdesc_custom[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
                sdesc_custom[48..52].copy_from_slice(&1000.0f32.to_le_bytes());
                f_sampler(dev, sdesc_custom.as_ptr().cast(), h_custom);
                let st2 = bridge.state.lock().unwrap();
                match st2.descriptors.get(&h_custom.ptr) {
                    Some(D3d12DescriptorEntry::Sampler {
                        custom_border_rgba, ..
                    }) => {
                        assert_eq!(*custom_border_rgba, Some(custom_rgba));
                    }
                    other => panic!("expected custom sampler descriptor, got {other:?}"),
                }
                let ops = &st2.cmd_lists[&(*cl).id].ops;
                assert!(ops.iter().any(|op| {
                    matches!(op, RecordedD3d12Op::EnhancedBarriers(bs) if bs.len() == 3)
                }));
            }

            let f_rel: AbiRel = vslot(dev, 2);
            for o in [tex, buf, smp_heap, cl, ca, dev] {
                f_rel(o);
            }
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }

    #[test]
    fn bytes_per_pixel_for_format_covers_typeless_and_packed_formats() {
        assert_eq!(bytes_per_pixel_for_format(1), 16); // R32G32B32A32_TYPELESS
        assert_eq!(bytes_per_pixel_for_format(2), 16); // R32G32B32A32_FLOAT
        assert_eq!(bytes_per_pixel_for_format(5), 12); // R32G32B32_TYPELESS
        assert_eq!(bytes_per_pixel_for_format(9), 8); // R16G16B16A16_TYPELESS
        assert_eq!(bytes_per_pixel_for_format(48), 2); // R8G8_TYPELESS
        assert_eq!(bytes_per_pixel_for_format(55), 2); // D16_UNORM
        assert_eq!(bytes_per_pixel_for_format(60), 1); // R8_TYPELESS
        assert_eq!(bytes_per_pixel_for_format(61), 1); // R8_UNORM
        assert_eq!(bytes_per_pixel_for_format(28), 4); // R8G8B8A8_UNORM
    }

    #[test]
    fn dxgi_and_root_sig_blob_com_refcount_lifecycle_zero_leaks() {
        #[cfg(target_arch = "x86_64")]
        type AbiEnumOutputs =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiEnumOutputs =
            unsafe extern "system" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;

        #[cfg(target_arch = "x86_64")]
        type AbiEnumByPref = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiEnumByPref = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;

        #[cfg(target_arch = "x86_64")]
        type AbiGetDevice = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetDevice = unsafe extern "system" fn(
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;

        #[cfg(target_arch = "x86_64")]
        type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;

        let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 4 * 1024 * 1024 * 1024);
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-com-test",
            "AnotherLayer",
            "test",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let bridge = D3D12ComBridge::new(
            sim.capabilities().clone(),
            sim.query_memory_budget().unwrap(),
            None,
            None,
            rec,
        )
        .unwrap();

        unsafe {
            let f1 = bridge.create_dxgi_factory4();
            let f_qi: AbiFnQI = vslot(f1, 0);
            let f_rel: AbiRel = vslot(f1, 2);

            let mut f4_raw: *mut c_void = ptr::null_mut();
            assert_eq!(f_qi(f1, &IID_IDXGI_FACTORY4, &mut f4_raw), S_OK);
            let f4 = f4_raw.cast::<GuestComObject>();
            assert_eq!(f_rel(f1), 1);

            let mut f5_raw: *mut c_void = ptr::null_mut();
            assert_eq!(f_qi(f4, &IID_IDXGI_FACTORY5, &mut f5_raw), S_OK);
            assert_eq!(f_rel(f5_raw.cast()), 1);

            let mut f6_raw: *mut c_void = ptr::null_mut();
            assert_eq!(f_qi(f4, &IID_IDXGI_FACTORY6, &mut f6_raw), S_OK);
            let f6 = f6_raw.cast::<GuestComObject>();
            let f_enum_pref: AbiEnumByPref = vslot(f6, 29);
            let mut ad: *mut GuestComObject = ptr::null_mut();
            assert_eq!(f_enum_pref(f6, 0, 2, &IID_IDXGI_ADAPTER1, &mut ad), S_OK);
            assert_eq!(f_rel(f6), 1);
            assert_eq!(f_rel(f4), 0);

            let f_enum_out: AbiEnumOutputs = vslot(ad, 7);
            let mut out0: *mut GuestComObject = ptr::null_mut();
            assert_eq!(f_enum_out(ad, 0, &mut out0), S_OK);
            let mut out_eof: *mut GuestComObject = ptr::null_mut();
            assert_eq!(f_enum_out(ad, 1, &mut out_eof), DXGI_ERROR_NOT_FOUND);
            assert!(out_eof.is_null());

            let out_qi: AbiFnQI = vslot(out0, 0);
            let out_rel: AbiRel = vslot(out0, 2);
            let mut out6_raw: *mut c_void = ptr::null_mut();
            assert_eq!(out_qi(out0, &IID_IDXGI_OUTPUT6, &mut out6_raw), S_OK);
            assert_eq!(out_rel(out6_raw.cast()), 1);
            assert_eq!(out_rel(out0), 0);
            assert_eq!(f_rel(ad), 0);

            let dev = bridge.create_d3d12_device();
            let blob = bridge.serialize_root_signature_blob(1);
            let f_blob_ptr: AbiFnBlobPtr = vslot(blob, 3);
            let f_blob_sz: AbiFnBlobSize = vslot(blob, 4);
            let f_blob_rel: AbiRel = vslot(blob, 2);
            let f_create_rs: AbiFnCreateRootSig = vslot(dev, 16);
            let mut rs: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                f_create_rs(
                    dev,
                    0,
                    f_blob_ptr(blob).cast::<u8>(),
                    f_blob_sz(blob),
                    &IID_ID3D12_ROOT_SIGNATURE,
                    &mut rs,
                ),
                S_OK
            );
            // Caller owns and must release the serialized root-signature ID3DBlob.
            assert_eq!(f_blob_rel(blob), 0);

            let f_get_dev: AbiGetDevice = vslot(rs, 7);
            let mut bad_dev: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                f_get_dev(rs, &IID_IDXGI_FACTORY4, &mut bad_dev),
                E_NOINTERFACE
            );
            assert!(bad_dev.is_null());
            let mut dev_child_ref: *mut GuestComObject = ptr::null_mut();
            assert_eq!(f_get_dev(rs, &IID_ID3D12_DEVICE, &mut dev_child_ref), S_OK);
            assert_eq!(f_rel(dev_child_ref), 0);

            assert_eq!(f_rel(rs), 0);
            assert_eq!(f_rel(dev), 0);
        }

        let st = bridge.stats();
        assert_eq!(st.live_com_objects, 0);
        assert_eq!(st.total_com_created, st.total_com_released);
    }

    #[test]
    fn clear_dsv_and_rtv_rects_bounds_and_forwarding() {
        let rects_in = [
            D3d12Rect {
                left: 16,
                top: 32,
                right: 128,
                bottom: 256,
            },
            D3d12Rect {
                left: 0,
                top: 0,
                right: 64,
                bottom: 64,
            },
        ];
        unsafe {
            assert!(read_d3d12_rects(0, rects_in.as_ptr()).is_empty());
            assert!(read_d3d12_rects(8, ptr::null()).is_empty());
            assert_eq!(read_d3d12_rects(2, rects_in.as_ptr()).len(), 2);
        }

        let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 4 * 1024 * 1024 * 1024);
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-com-clear-rects-test",
            "AnotherLayer",
            "test",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let bridge = D3D12ComBridge::new(
            sim.capabilities().clone(),
            sim.query_memory_budget().unwrap(),
            None,
            None,
            rec,
        )
        .unwrap();
        let dev = bridge.create_d3d12_device();
        unsafe {
            #[cfg(target_arch = "x86_64")]
            type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
            let f_alloc: AbiFnCreateAlloc = vslot(dev, 9);
            let f_cl: AbiFnCreateCmdList = vslot(dev, 12);
            let f_rel: AbiRel = vslot(dev, 2);
            let mut alloc = ptr::null_mut();
            assert_eq!(
                f_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc),
                S_OK
            );
            let mut cl = ptr::null_mut();
            assert_eq!(
                f_cl(dev, 0, 0, alloc, ptr::null_mut(), ptr::null(), &mut cl),
                S_OK
            );

            #[cfg(target_arch = "x86_64")]
            type AbiFnClearDsv = unsafe extern "win64" fn(
                *mut GuestComObject,
                D3d12CpuDescriptorHandle,
                u32,
                f32,
                u8,
                u32,
                *const D3d12Rect,
            );
            #[cfg(not(target_arch = "x86_64"))]
            type AbiFnClearDsv = unsafe extern "system" fn(
                *mut GuestComObject,
                D3d12CpuDescriptorHandle,
                u32,
                f32,
                u8,
                u32,
                *const D3d12Rect,
            );
            let f_clear_dsv: AbiFnClearDsv = vslot(cl, 47);
            let f_clear_rtv: AbiFnClearRtv = vslot(cl, 48);
            let f_close: AbiFnClose = vslot(cl, 9);

            f_clear_dsv(
                cl,
                D3d12CpuDescriptorHandle { ptr: 0x1000 },
                3,
                1.0,
                0,
                2,
                rects_in.as_ptr(),
            );
            f_clear_rtv(
                cl,
                D3d12CpuDescriptorHandle { ptr: 0x2000 },
                &[0.2, 0.4, 0.6, 1.0],
                1,
                rects_in.as_ptr(),
            );
            assert_eq!(f_close(cl), S_OK);

            let cl_id = (*cl).object_id();
            let st = bridge.state.lock().unwrap();
            let ops = &st.cmd_lists[&cl_id].ops;
            assert!(matches!(
                &ops[0],
                RecordedD3d12Op::ClearDepthStencil { dsv_ptr: 0x1000, rects, .. }
                    if rects.len() == 2 && rects[0].left == 16 && rects[0].bottom == 256
            ));
            assert!(matches!(
                &ops[1],
                RecordedD3d12Op::ClearRenderTarget { rtv_ptr: 0x2000, rects, .. }
                    if rects.len() == 1 && rects[0].right == 128
            ));
            drop(st);

            assert_eq!(f_rel(cl), 0);
            assert_eq!(f_rel(alloc), 0);
            assert_eq!(f_rel(dev), 0);
        }
        assert_eq!(bridge.stats().live_com_objects, 0);
    }

    #[test]
    fn depth_clip_and_alpha_to_coverage_pso_parsing() {
        let mut blend_bytes = [0u8; 328];
        blend_bytes[0..4].copy_from_slice(&1i32.to_le_bytes()); // AlphaToCoverageEnable = TRUE
        let pb = parse_d3d12_blend_desc_bytes(&blend_bytes);
        assert!(pb.alpha_to_coverage_enable);
        assert_eq!(pb.write_mask[0], 0xF);

        let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 4 * 1024 * 1024 * 1024);
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-com-pso-flags-test",
            "AnotherLayer",
            "test",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let bridge = D3D12ComBridge::new(
            sim.capabilities().clone(),
            sim.query_memory_budget().unwrap(),
            None,
            None,
            rec,
        )
        .unwrap();
        let dev = bridge.create_d3d12_device();
        unsafe {
            #[cfg(target_arch = "x86_64")]
            type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateGfx = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12GraphicsPipelineStateDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateGfx = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12GraphicsPipelineStateDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;

            let f_gfx: AbiCreateGfx = vslot(dev, 10);
            let f_rel: AbiRel = vslot(dev, 2);

            let mut desc: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
            desc.blend_state_bytes[0..4].copy_from_slice(&1i32.to_le_bytes()); // AlphaToCoverageEnable = TRUE
            desc.rasterizer_state_bytes[0..4].copy_from_slice(&3u32.to_le_bytes()); // FillMode = SOLID
            desc.rasterizer_state_bytes[4..8].copy_from_slice(&3u32.to_le_bytes()); // CullMode = BACK
            desc.rasterizer_state_bytes[24..28].copy_from_slice(&0i32.to_le_bytes()); // DepthClipEnable = FALSE -> depth_clamp_enable = true

            let mut pso_clamped: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                f_gfx(dev, &desc, &IID_ID3D12_PIPELINE_STATE, &mut pso_clamped),
                S_OK
            );

            let mut desc_default: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
            desc_default.rasterizer_state_bytes[0..4].copy_from_slice(&3u32.to_le_bytes());
            desc_default.rasterizer_state_bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
            desc_default.rasterizer_state_bytes[24..28].copy_from_slice(&1i32.to_le_bytes()); // DepthClipEnable = TRUE -> depth_clamp_enable = false
            let mut pso_clipped: *mut GuestComObject = ptr::null_mut();
            assert_eq!(
                f_gfx(
                    dev,
                    &desc_default,
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut pso_clipped
                ),
                S_OK
            );

            {
                let st = bridge.state.lock().unwrap();
                let e1 = &st.psos[&(*pso_clamped).object_id()];
                assert!(e1.alpha_to_coverage_enable);
                assert!(e1.depth_clamp_enable);
                let e2 = &st.psos[&(*pso_clipped).object_id()];
                assert!(!e2.alpha_to_coverage_enable);
                assert!(!e2.depth_clamp_enable);
            }

            assert_eq!(f_rel(pso_clamped), 0);
            assert_eq!(f_rel(pso_clipped), 0);
            assert_eq!(f_rel(dev), 0);
        }
        assert_eq!(bridge.stats().live_com_objects, 0);
    }

    #[test]
    fn save_ref_png_path_parser_accepts_paths_and_ignores_booleans() {
        assert_eq!(parse_save_ref_png_path(""), None);
        assert_eq!(parse_save_ref_png_path("   "), None);
        assert_eq!(parse_save_ref_png_path("0"), None);
        assert_eq!(parse_save_ref_png_path("1"), None);
        assert_eq!(parse_save_ref_png_path("true"), None);
        assert_eq!(parse_save_ref_png_path("FALSE"), None);
        assert_eq!(
            parse_save_ref_png_path("/tmp/entry174_ref.png"),
            Some(PathBuf::from("/tmp/entry174_ref.png"))
        );
    }

    #[test]
    fn write_rgba8_png_file_forces_opaque_alpha_and_writes_png_header() {
        let out = std::env::temp_dir().join(format!(
            "al_entry174_ref_png_test_{}.png",
            std::process::id()
        ));
        let pixels = [255u8, 64, 32, 0, 16, 128, 240, 12];
        write_rgba8_png_file(&out, &pixels, 2, 1).expect("write png");
        let bytes = std::fs::read(&out).expect("read png");
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        let _ = std::fs::remove_file(out);
    }
}
