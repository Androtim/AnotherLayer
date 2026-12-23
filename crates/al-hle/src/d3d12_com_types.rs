//! Public DXGI 1.4 & Direct3D 12 COM ABI constants, GUIDs/IIDs, and descriptor structs.
//! Split out of `d3d12_com.rs` for modularity (Entry #766).

use super::GuestComObject;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;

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
pub const DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL: u32 = 1;
pub const DXGI_FEATURE_PRESENT_ALLOW_TEARING: u32 = 0;
pub const DXGI_GPU_PREFERENCE_UNSPECIFIED: u32 = 0;
pub const DXGI_GPU_PREFERENCE_MINIMUM_POWER: u32 = 1;
pub const DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE: u32 = 2;
pub const DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709: u32 = 0;
pub const DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709: u32 = 1;
pub const DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020: u32 = 12;
pub const DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT: u32 = 1;
pub const DXGI_HDR_METADATA_TYPE_NONE: u32 = 0;
pub const DXGI_HDR_METADATA_TYPE_HDR10: u32 = 1;
pub const DXGI_HDR_METADATA_TYPE_HDR10PLUS: u32 = 2;
pub(super) const DXGI_HDR_METADATA_HDR10PLUS_BYTES: u32 = 72;
pub(super) const DXGI_NON_LOCAL_FALLBACK_BUDGET_BYTES: u64 = 8 * 1024 * 1024 * 1024;
pub const DXGI_ADAPTER_FLAG_NONE: u32 = 0;
pub const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
pub const DXGI_FORMAT_UNKNOWN: u32 = 0;
pub const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
pub const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
pub const DXGI_FORMAT_R32_UINT: u32 = 42;
pub const DXGI_FORMAT_R16_UINT: u32 = 57;
pub const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
pub const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: u32 = 91;

/// Returns true when `format` requests an sRGB-encoded swapchain target.
#[must_use]
pub const fn dxgi_format_is_srgb(format: u32) -> bool {
    matches!(
        format,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
    )
}

pub const D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV: u32 = 0;
pub const D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER: u32 = 1;
pub const D3D12_DESCRIPTOR_HEAP_TYPE_RTV: u32 = 2;
pub const D3D12_DESCRIPTOR_HEAP_TYPE_DSV: u32 = 3;

pub const D3D12_RESOURCE_DIMENSION_BUFFER: u32 = 1;
pub const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
pub const D3D12_RESOURCE_DIMENSION_TEXTURE3D: u32 = 4;
pub(super) const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
pub(super) const D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT: u64 = 512;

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

pub(super) const COM_MAGIC: u64 = 0x414C_434F_4D31_0001;
pub(super) const DESCRIPTOR_INCREMENT_SIZE: u32 = 32;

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
#[derive(Debug, Clone, Copy)]
pub struct DxgiAdapterDesc3 {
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

const _: () = assert!(size_of::<DxgiAdapterDesc3>() == 320);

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
    pub(super) const fn byte_size(self) -> u32 {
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
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12FeatureDataD3d12Options7 {
    pub mesh_shader_tier: u32,
    pub sampler_feedback_tier: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12FeatureDataD3d12Options12 {
    pub ms_primitives_pipeline_statistic_includes_culled_primitives: i32,
    pub enhanced_barriers_supported: i32,
    pub relaxed_format_casting_supported: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12FeatureDataArchitecture {
    pub node_index: u32,
    pub tile_based_renderer: i32,
    pub uma: i32,
    pub cache_coherent_uma: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12FeatureDataArchitecture1 {
    pub node_index: u32,
    pub tile_based_renderer: i32,
    pub uma: i32,
    pub cache_coherent_uma: i32,
    pub isolated_mmu: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DxgiHdrMetadataHdr10 {
    pub red_primary: [u16; 2],
    pub green_primary: [u16; 2],
    pub blue_primary: [u16; 2],
    pub white_point: [u16; 2],
    pub max_mastering_luminance: u32,
    pub min_mastering_luminance: u32,
    pub max_content_light_level: u16,
    pub max_frame_average_light_level: u16,
}

const _: () = assert!(size_of::<D3d12FeatureDataD3d12Options>() == 60);
const _: () = assert!(size_of::<D3d12FeatureDataD3d12Options1>() == 24);
const _: () = assert!(size_of::<D3d12FeatureDataD3d12Options2>() == 8);
const _: () = assert!(size_of::<D3d12FeatureDataD3d12Options5>() == 12);
const _: () = assert!(size_of::<D3d12FeatureDataD3d12Options6>() == 20);
const _: () = assert!(size_of::<D3d12FeatureDataD3d12Options7>() == 8);
const _: () = assert!(size_of::<D3d12FeatureDataD3d12Options12>() == 12);
const _: () = assert!(size_of::<D3d12FeatureDataArchitecture>() == 16);
const _: () = assert!(size_of::<D3d12FeatureDataArchitecture1>() == 20);
const _: () = assert!(size_of::<DxgiHdrMetadataHdr10>() == 28);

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
    pub(super) unsafe fn aabbs_desc(&self) -> (u64, u64, u64) {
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
