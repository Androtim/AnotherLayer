//! From-scratch live Windows DXGI 1.4 + D3D12 adapter, budget probe, and oracle backend.
//!
//! - Dynamically loads `dxgi.dll` and `d3d12.dll` via `LoadLibraryA` / `GetProcAddress`
//!   using pure-Rust COM vtable FFI (zero external crates, zero MSVC runtime dependency,
//!   compiles cleanly on `x86_64-pc-windows-gnu`).
//! - On non-Windows targets (`#[cfg(not(windows))]`), compiles cleanly as an explicit
//!   `ErrorKind::Unsupported` (`BackendUnavailable`) stub so Linux CI remains 100% green.

// Spec: https://microsoft.github.io/DirectX-Specs/d3d/ResourceBinding.html
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nn-dxgi1_4-idxgiadapter3

#[cfg(not(windows))]
mod imp {
    use crate::allocator::GpuResourceAllocator;
    use crate::oracle::OracleFrameOutput;
    use crate::{
        BackendKind, CommandQueueDesc, CommandQueueHandle, FenceHandle, GraphicsDevice,
        MemoryBudgetSnapshot, RhiCapabilities,
    };
    use al_core::{AlError, ErrorKind, FlightRecorder};

    /// Stub adapter descriptor on non-Windows hosts.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct D3D12AdapterInfo {
        pub index: usize,
        pub description: String,
        pub vendor_id: u32,
        pub device_id: u32,
        pub dedicated_video_memory_bytes: u64,
        pub adapter_luid: [u8; 8],
        pub is_software: bool,
    }

    /// Unavailable stub on non-Windows platforms.
    pub struct D3D12Device;

    /// Stub DXGI display/VRR capability report on non-Windows hosts.
    #[derive(Debug, Clone, PartialEq)]
    pub struct DxgiDisplayProbe {
        pub allow_tearing_supported: bool,
        pub hdr_output_active: bool,
        pub bits_per_color: u32,
        pub color_space: u32,
        pub max_luminance_nits: f32,
        pub min_luminance_nits: f32,
    }

    pub fn probe_dxgi_display_capabilities() -> Result<DxgiDisplayProbe, AlError> {
        Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::d3d12",
            "DXGI display probe unavailable on non-Windows host",
        ))
    }

    pub fn enumerate_d3d12_adapters() -> Result<Vec<D3D12AdapterInfo>, AlError> {
        Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::d3d12",
            "D3D12/DXGI backend unavailable on non-Windows host",
        ))
    }

    impl D3D12Device {
        pub fn new_best_hardware(_recorder: Option<&FlightRecorder>) -> Result<Self, AlError> {
            Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12",
                "D3D12/DXGI backend unavailable on non-Windows host",
            ))
        }

        pub fn adapter_info(&self) -> &D3D12AdapterInfo {
            unreachable!("D3D12Device cannot be constructed on non-Windows")
        }

        pub fn query_video_memory_details(&self) -> Result<(u64, u64, u64, u64), AlError> {
            Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12",
                "D3D12/DXGI backend unavailable on non-Windows host",
            ))
        }

        pub fn execute_oracle_clear_color(
            &mut self,
            _allocator: &mut GpuResourceAllocator,
            _recorder: Option<&FlightRecorder>,
        ) -> Result<OracleFrameOutput, AlError> {
            Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12",
                "D3D12/DXGI backend unavailable on non-Windows host",
            ))
        }
    }

    impl GraphicsDevice for D3D12Device {
        fn backend_kind(&self) -> BackendKind {
            BackendKind::D3D12
        }
        fn capabilities(&self) -> &RhiCapabilities {
            unreachable!("D3D12Device cannot be constructed on non-Windows")
        }
        fn query_memory_budget(&self) -> Result<MemoryBudgetSnapshot, AlError> {
            Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12",
                "D3D12/DXGI backend unavailable on non-Windows host",
            ))
        }
        fn create_command_queue(
            &mut self,
            _desc: CommandQueueDesc,
        ) -> Result<CommandQueueHandle, AlError> {
            Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12",
                "D3D12/DXGI backend unavailable on non-Windows host",
            ))
        }
        fn create_fence(&mut self, _initial_value: u64) -> Result<FenceHandle, AlError> {
            Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12",
                "D3D12/DXGI backend unavailable on non-Windows host",
            ))
        }
        fn signal_fence(&mut self, _fence: FenceHandle, _value: u64) -> Result<(), AlError> {
            Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12",
                "D3D12/DXGI backend unavailable on non-Windows host",
            ))
        }
    }
}

#[cfg(windows)]
mod imp {
    use crate::allocator::GpuResourceAllocator;
    use crate::oracle::{fnv1a_64, sha256_hex, OracleFrameOutput, ORACLE_TARGET_SIZE};
    use crate::{
        BackendKind, CommandQueueDesc, CommandQueueHandle, CommandQueueKind, D3D12Capabilities,
        FenceHandle, GraphicsDevice, MemoryBudgetSnapshot, RhiCapabilities,
    };
    use al_core::{
        AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
    };
    use std::collections::BTreeMap;
    use std::ffi::c_void;
    use std::mem::zeroed;
    use std::ptr;
    use std::sync::OnceLock;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    type Hresult = i32;
    type Handle = *mut c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
        fn CreateEventW(
            lp_event_attributes: *const c_void,
            b_manual_reset: i32,
            b_initial_state: i32,
            lp_name: *const u16,
        ) -> Handle;
        fn WaitForSingleObject(h_handle: Handle, dw_milliseconds: u32) -> u32;
        fn CloseHandle(h_object: Handle) -> i32;
    }

    const INFINITE: u32 = u32::MAX;
    const S_OK: Hresult = 0;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const fn guid(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> Guid {
        Guid {
            data1: d1,
            data2: d2,
            data3: d3,
            data4: d4,
        }
    }

    // Spec: Windows SDK 10.0.22000.0 shared/dxgi1_4.h, dxgi1_5.h, dxgi1_6.h & um/d3d12.h
    const IID_IDXGIFACTORY4: Guid = guid(
        0x1bc6_ea02,
        0xef36,
        0x464f,
        [0xbf, 0x0c, 0x21, 0xca, 0x39, 0xe5, 0x16, 0x8a],
    );
    const IID_IDXGIFACTORY5: Guid = guid(
        0x7632_e1f5,
        0xee65,
        0x4dca,
        [0x87, 0xfd, 0x84, 0xcd, 0x75, 0xf8, 0x83, 0x8d],
    );
    const IID_IDXGIOUTPUT6: Guid = guid(
        0x0683_46e8,
        0xaaec,
        0x4b84,
        [0xad, 0xd7, 0x13, 0x7f, 0x51, 0x3f, 0x77, 0xa1],
    );
    const IID_IDXGIADAPTER3: Guid = guid(
        0x6459_67a4,
        0x1392,
        0x4310,
        [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    );
    const IID_ID3D12DEVICE: Guid = guid(
        0x1898_19f1,
        0x1db6,
        0x4b57,
        [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
    );
    const IID_ID3D12COMMANDQUEUE: Guid = guid(
        0x0ec8_70a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    );
    const IID_ID3D12COMMANDALLOCATOR: Guid = guid(
        0x6102_dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    );
    const IID_ID3D12GRAPHICSCOMMANDLIST: Guid = guid(
        0x5b16_0d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    );
    const IID_ID3D12DESCRIPTORHEAP: Guid = guid(
        0x8efb_471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    );
    const IID_ID3D12FENCE: Guid = guid(
        0x0a75_3dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    );
    const IID_ID3D12RESOURCE: Guid = guid(
        0x6964_42be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    );

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

    impl Luid {
        fn to_bytes(self) -> [u8; 8] {
            let mut out = [0u8; 8];
            out[0..4].copy_from_slice(&self.low_part.to_le_bytes());
            out[4..8].copy_from_slice(&self.high_part.to_le_bytes());
            out
        }
    }

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: Luid,
        flags: u32,
    }

    #[repr(C)]
    struct DxgiQueryVideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
    const DXGI_MEMORY_SEGMENT_GROUP_LOCAL: u32 = 0;
    const DXGI_ERROR_NOT_FOUND: Hresult = 0x887A_0002u32 as i32;
    const D3D_FEATURE_LEVEL_12_0: u32 = 0xc000;
    const D3D_FEATURE_LEVEL_12_1: u32 = 0xc100;
    const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
    const DXGI_FORMAT_UNKNOWN: u32 = 0;

    const D3D12_COMMAND_LIST_TYPE_DIRECT: u32 = 0;
    const D3D12_COMMAND_LIST_TYPE_COMPUTE: u32 = 2;
    const D3D12_COMMAND_LIST_TYPE_COPY: u32 = 3;

    const D3D12_HEAP_TYPE_DEFAULT: u32 = 1;
    const D3D12_HEAP_TYPE_READBACK: u32 = 3;
    const D3D12_RESOURCE_DIMENSION_BUFFER: u32 = 1;
    const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
    const D3D12_TEXTURE_LAYOUT_UNKNOWN: u32 = 0;
    const D3D12_TEXTURE_LAYOUT_ROW_MAJOR: u32 = 1;
    const D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
    const D3D12_RESOURCE_STATE_COMMON: u32 = 0;
    const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x4;
    const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x400;
    const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x800;
    const D3D12_DESCRIPTOR_HEAP_TYPE_RTV: u32 = 2;
    const D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX: u32 = 0;
    const D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT: u32 = 1;

    const D3D12_FEATURE_D3D12_OPTIONS: u32 = 0;
    const D3D12_FEATURE_SHADER_MODEL: u32 = 7;
    const D3D12_FEATURE_D3D12_OPTIONS5: u32 = 27;
    const D3D12_FEATURE_D3D12_OPTIONS12: u32 = 41;
    const D3D12_FEATURE_D3D12_OPTIONS16: u32 = 45;

    #[repr(C)]
    struct D3d12FeatureDataOptions {
        double_precision_float_shader_ops: i32,
        output_merger_logic_op: i32,
        min_precision_support: u32,
        tiled_resources_tier: u32,
        resource_binding_tier: u32,
        ps_specified_stencil_ref_supported: i32,
        typed_uav_load_additional_formats: i32,
        rovs_supported: i32,
        conservative_rasterization_tier: u32,
        max_gpu_virtual_address_bits_per_resource: u32,
        standard_swizzle_64kb_supported: i32,
        cross_node_sharing_tier: u32,
        cross_adapter_row_major_texture_supported: i32,
        vp_and_rt_array_index_from_any_shader_feeding_rasterizer: i32,
        resource_heap_tier: u32,
    }

    #[repr(C)]
    struct D3d12FeatureDataShaderModel {
        highest_shader_model: u32,
    }

    #[repr(C)]
    struct D3d12FeatureDataOptions5 {
        srv_only_tiled_resource_tier3: i32,
        render_passes_tier: u32,
        raytracing_tier: u32,
    }

    #[repr(C)]
    struct D3d12FeatureDataOptions12 {
        ms_primitives_pipeline_statistic_includes_culled: i32,
        enhanced_barriers_supported: i32,
        relaxed_format_casting_supported: i32,
    }

    #[repr(C)]
    struct D3d12FeatureDataOptions16 {
        dynamic_depth_bias_supported: i32,
        gpu_upload_heap_supported: i32,
    }

    #[repr(C)]
    struct D3d12CommandQueueDesc {
        kind: u32,
        priority: i32,
        flags: u32,
        node_mask: u32,
    }

    #[repr(C)]
    struct D3d12HeapProperties {
        kind: u32,
        cpu_page_property: u32,
        memory_pool_preference: u32,
        creation_node_mask: u32,
        visible_node_mask: u32,
    }

    #[repr(C)]
    struct DxgiSampleDesc {
        count: u32,
        quality: u32,
    }

    #[repr(C)]
    struct D3d12ResourceDesc {
        dimension: u32,
        alignment: u64,
        width: u64,
        height: u32,
        depth_or_array_size: u16,
        mip_levels: u16,
        format: u32,
        sample_desc: DxgiSampleDesc,
        layout: u32,
        flags: u32,
    }

    #[repr(C)]
    struct D3d12DescriptorHeapDesc {
        kind: u32,
        num_descriptors: u32,
        flags: u32,
        node_mask: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct D3d12CpuDescriptorHandle {
        ptr: usize,
    }

    #[repr(C)]
    struct D3d12Range {
        begin: usize,
        end: usize,
    }

    #[repr(C)]
    struct D3d12ResourceTransitionBarrier {
        p_resource: *mut ComObj,
        subresource: u32,
        state_before: u32,
        state_after: u32,
    }

    #[repr(C)]
    struct D3d12ResourceBarrier {
        kind: u32,
        flags: u32,
        transition: D3d12ResourceTransitionBarrier,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct D3d12SubresourceFootprint {
        format: u32,
        width: u32,
        height: u32,
        depth: u32,
        row_pitch: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct D3d12PlacedSubresourceFootprint {
        offset: u64,
        footprint: D3d12SubresourceFootprint,
    }

    #[repr(C)]
    union D3d12TextureCopyUnion {
        placed_footprint: D3d12PlacedSubresourceFootprint,
        subresource_index: u32,
    }

    #[repr(C)]
    struct D3d12TextureCopyLocation {
        p_resource: *mut ComObj,
        kind: u32,
        u: D3d12TextureCopyUnion,
    }

    #[repr(C)]
    struct ComObj {
        vtbl: *const *const c_void,
    }

    #[inline]
    unsafe fn vtbl_slot<T: Copy>(obj: *mut ComObj, index: usize) -> T {
        let vtbl = (*obj).vtbl;
        let ptr = *vtbl.add(index);
        std::mem::transmute_copy(&ptr)
    }

    #[inline]
    unsafe fn com_query_interface(obj: *mut ComObj, riid: &Guid, out: *mut *mut ComObj) -> Hresult {
        type FnQI =
            unsafe extern "system" fn(*mut ComObj, *const Guid, *mut *mut ComObj) -> Hresult;
        let f: FnQI = vtbl_slot(obj, 0);
        f(obj, riid, out)
    }

    #[inline]
    unsafe fn com_release(obj: *mut ComObj) {
        if !obj.is_null() {
            type FnRel = unsafe extern "system" fn(*mut ComObj) -> u32;
            let f: FnRel = vtbl_slot(obj, 2);
            let _ = f(obj);
        }
    }

    type FnCreateDxgiFactory2 =
        unsafe extern "system" fn(u32, *const Guid, *mut *mut ComObj) -> Hresult;
    type FnD3d12CreateDevice =
        unsafe extern "system" fn(*mut ComObj, u32, *const Guid, *mut *mut ComObj) -> Hresult;

    #[derive(Clone, Copy)]
    struct DxLibraries {
        _dxgi: *mut c_void,
        _d3d12: *mut c_void,
        create_dxgi_factory2: FnCreateDxgiFactory2,
        d3d12_create_device: FnD3d12CreateDevice,
    }

    // SAFETY: `dxgi.dll` and `d3d12.dll` stay loaded for the process lifetime via `DX_LIBRARIES`
    // (never `FreeLibrary`ed mid-flight during parallel tests), and factory/device entrypoints are
    // process-global function pointers.
    unsafe impl Send for DxLibraries {}
    unsafe impl Sync for DxLibraries {}

    static DX_LIBRARIES: OnceLock<Result<DxLibraries, AlError>> = OnceLock::new();

    impl DxLibraries {
        fn open() -> Result<Self, AlError> {
            DX_LIBRARIES
                .get_or_init(|| {
                    let dxgi = unsafe { LoadLibraryA(c"dxgi.dll".as_ptr().cast()) };
                    if dxgi.is_null() {
                        return Err(AlError::new(
                            ErrorKind::Unsupported,
                            "rhi::d3d12",
                            "dxgi.dll unavailable on host",
                        ));
                    }
                    let d3d12 = unsafe { LoadLibraryA(c"d3d12.dll".as_ptr().cast()) };
                    if d3d12.is_null() {
                        unsafe { FreeLibrary(dxgi) };
                        return Err(AlError::new(
                            ErrorKind::Unsupported,
                            "rhi::d3d12",
                            "d3d12.dll unavailable on host",
                        ));
                    }

                    let f_fac =
                        unsafe { GetProcAddress(dxgi, c"CreateDXGIFactory2".as_ptr().cast()) };
                    let f_dev =
                        unsafe { GetProcAddress(d3d12, c"D3D12CreateDevice".as_ptr().cast()) };
                    if f_fac.is_null() || f_dev.is_null() {
                        unsafe {
                            FreeLibrary(d3d12);
                            FreeLibrary(dxgi);
                        }
                        return Err(AlError::new(
                            ErrorKind::Unsupported,
                            "rhi::d3d12",
                            "CreateDXGIFactory2 or D3D12CreateDevice missing",
                        ));
                    }

                    Ok(Self {
                        _dxgi: dxgi,
                        _d3d12: d3d12,
                        create_dxgi_factory2: unsafe {
                            std::mem::transmute::<*mut c_void, FnCreateDxgiFactory2>(f_fac)
                        },
                        d3d12_create_device: unsafe {
                            std::mem::transmute::<*mut c_void, FnD3d12CreateDevice>(f_dev)
                        },
                    })
                })
                .clone()
        }
    }

    /// Discovered Windows DXGI adapter metadata.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct D3D12AdapterInfo {
        pub index: usize,
        pub description: String,
        pub vendor_id: u32,
        pub device_id: u32,
        pub dedicated_video_memory_bytes: u64,
        pub adapter_luid: [u8; 8],
        pub is_software: bool,
    }

    fn utf16_fixed_to_string(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len])
    }

    /// Live Windows DXGI 1.5/1.6 display VRR (`DXGI_FEATURE_PRESENT_ALLOW_TEARING`) & HDR output probe.
    #[derive(Debug, Clone, PartialEq)]
    pub struct DxgiDisplayProbe {
        pub allow_tearing_supported: bool,
        pub hdr_output_active: bool,
        pub bits_per_color: u32,
        pub color_space: u32,
        pub max_luminance_nits: f32,
        pub min_luminance_nits: f32,
    }

    #[repr(C)]
    struct DxgiOutputDesc1 {
        device_name: [u16; 32],
        desktop_coordinates: [i32; 4],
        attached_to_desktop: i32,
        rotation: u32,
        monitor: *mut c_void,
        bits_per_color: u32,
        color_space: u32,
        red_primary: [f32; 2],
        green_primary: [f32; 2],
        blue_primary: [f32; 2],
        white_point: [f32; 2],
        min_luminance: f32,
        max_luminance: f32,
        max_full_frame_luminance: f32,
    }

    /// Queries `IDXGIFactory5::CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING)` and
    /// `IDXGIOutput6::GetDesc1` on the primary output.
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_5/nf-dxgi1_5-idxgifactory5-checkfeaturesupport
    pub fn probe_dxgi_display_capabilities() -> Result<DxgiDisplayProbe, AlError> {
        const DXGI_FEATURE_PRESENT_ALLOW_TEARING: u32 = 0;
        const DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020: u32 = 12;

        let libs = DxLibraries::open()?;
        let mut factory4: *mut ComObj = ptr::null_mut();
        let hr = unsafe { (libs.create_dxgi_factory2)(0, &IID_IDXGIFACTORY4, &mut factory4) };
        if hr != S_OK || factory4.is_null() {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12",
                format!("CreateDXGIFactory2 failed: 0x{hr:08x}"),
            ));
        }

        let mut allow_tearing_supported = false;
        let mut factory5: *mut ComObj = ptr::null_mut();
        if unsafe { com_query_interface(factory4, &IID_IDXGIFACTORY5, &mut factory5) } == S_OK
            && !factory5.is_null()
        {
            type FnCheckFeatureSupport =
                unsafe extern "system" fn(*mut ComObj, u32, *mut c_void, u32) -> Hresult;
            let check_feature: FnCheckFeatureSupport = unsafe { vtbl_slot(factory5, 28) };
            let mut allow_tearing: i32 = 0;
            if unsafe {
                check_feature(
                    factory5,
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    (&raw mut allow_tearing).cast(),
                    std::mem::size_of::<i32>() as u32,
                )
            } == S_OK
            {
                allow_tearing_supported = allow_tearing != 0;
            }
            unsafe { com_release(factory5) };
        }

        let mut hdr_output_active = false;
        let mut bits_per_color = 8u32;
        let mut color_space = 0u32;
        let mut max_luminance_nits = 80.0f32;
        let mut min_luminance_nits = 0.0f32;

        type FnEnumAdapters1 =
            unsafe extern "system" fn(*mut ComObj, u32, *mut *mut ComObj) -> Hresult;
        type FnEnumOutputs =
            unsafe extern "system" fn(*mut ComObj, u32, *mut *mut ComObj) -> Hresult;
        type FnGetDesc1Output6 =
            unsafe extern "system" fn(*mut ComObj, *mut DxgiOutputDesc1) -> Hresult;

        let enum_adapters1: FnEnumAdapters1 = unsafe { vtbl_slot(factory4, 12) };
        for a_idx in 0..8u32 {
            let mut adapter1: *mut ComObj = ptr::null_mut();
            if unsafe { enum_adapters1(factory4, a_idx, &mut adapter1) } != S_OK
                || adapter1.is_null()
            {
                break;
            }
            let enum_outputs: FnEnumOutputs = unsafe { vtbl_slot(adapter1, 7) };
            let mut output: *mut ComObj = ptr::null_mut();
            let got_out =
                unsafe { enum_outputs(adapter1, 0, &mut output) } == S_OK && !output.is_null();
            if got_out {
                let mut output6: *mut ComObj = ptr::null_mut();
                if unsafe { com_query_interface(output, &IID_IDXGIOUTPUT6, &mut output6) } == S_OK
                    && !output6.is_null()
                {
                    let get_desc1: FnGetDesc1Output6 = unsafe { vtbl_slot(output6, 27) };
                    let mut out_desc: DxgiOutputDesc1 = unsafe { zeroed() };
                    if unsafe { get_desc1(output6, &mut out_desc) } == S_OK {
                        bits_per_color = out_desc.bits_per_color;
                        color_space = out_desc.color_space;
                        max_luminance_nits = out_desc.max_luminance;
                        min_luminance_nits = out_desc.min_luminance;
                        hdr_output_active =
                            out_desc.color_space == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
                    }
                    unsafe { com_release(output6) };
                }
                unsafe { com_release(output) };
                unsafe { com_release(adapter1) };
                break;
            }
            unsafe { com_release(adapter1) };
        }

        unsafe { com_release(factory4) };
        Ok(DxgiDisplayProbe {
            allow_tearing_supported,
            hdr_output_active,
            bits_per_color,
            color_space,
            max_luminance_nits,
            min_luminance_nits,
        })
    }

    /// Enumerates DXGI hardware/software adapters available on Windows.
    pub fn enumerate_d3d12_adapters() -> Result<Vec<D3D12AdapterInfo>, AlError> {
        let libs = DxLibraries::open()?;
        let mut factory: *mut ComObj = ptr::null_mut();
        let hr = unsafe { (libs.create_dxgi_factory2)(0, &IID_IDXGIFACTORY4, &mut factory) };
        if hr != S_OK || factory.is_null() {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12",
                format!("CreateDXGIFactory2 failed: 0x{hr:08x}"),
            ));
        }

        let mut adapters = Vec::new();
        type FnEnumAdapters1 =
            unsafe extern "system" fn(*mut ComObj, u32, *mut *mut ComObj) -> Hresult;
        type FnGetDesc1 = unsafe extern "system" fn(*mut ComObj, *mut DxgiAdapterDesc1) -> Hresult;
        let enum_adapters1: FnEnumAdapters1 = unsafe { vtbl_slot(factory, 12) };

        for idx in 0..16u32 {
            let mut adapter1: *mut ComObj = ptr::null_mut();
            let hr = unsafe { enum_adapters1(factory, idx, &mut adapter1) };
            if hr == DXGI_ERROR_NOT_FOUND || hr != S_OK || adapter1.is_null() {
                break;
            }
            let get_desc1: FnGetDesc1 = unsafe { vtbl_slot(adapter1, 10) };
            let mut desc: DxgiAdapterDesc1 = unsafe { zeroed() };
            if unsafe { get_desc1(adapter1, &mut desc) } == S_OK {
                adapters.push(D3D12AdapterInfo {
                    index: idx as usize,
                    description: utf16_fixed_to_string(&desc.description),
                    vendor_id: desc.vendor_id,
                    device_id: desc.device_id,
                    dedicated_video_memory_bytes: desc.dedicated_video_memory as u64,
                    adapter_luid: desc.adapter_luid.to_bytes(),
                    is_software: (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0,
                });
            }
            unsafe { com_release(adapter1) };
        }

        unsafe { com_release(factory) };
        if adapters.is_empty() {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12",
                "no DXGI adapters found",
            ));
        }
        Ok(adapters)
    }

    /// Live Windows D3D12 hardware device + `IDXGIAdapter3` VRAM budget probe.
    pub struct D3D12Device {
        adapter3: *mut ComObj,
        device: *mut ComObj,
        direct_queue: *mut ComObj,
        copy_queue: *mut ComObj,
        adapter_info: D3D12AdapterInfo,
        caps: RhiCapabilities,
        queues: BTreeMap<u64, (*mut ComObj, CommandQueueDesc)>,
        next_queue_id: u64,
        fences: BTreeMap<u64, *mut ComObj>,
        next_fence_id: u64,
        _libs: DxLibraries,
    }

    impl D3D12Device {
        /// Opens the best available hardware DXGI/D3D12 adapter and initializes
        /// `ID3D12Device`, a Direct command queue, and an async Copy command queue.
        pub fn new_best_hardware(recorder: Option<&FlightRecorder>) -> Result<Self, AlError> {
            let libs = DxLibraries::open()?;
            let mut factory: *mut ComObj = ptr::null_mut();
            let hr = unsafe { (libs.create_dxgi_factory2)(0, &IID_IDXGIFACTORY4, &mut factory) };
            if hr != S_OK || factory.is_null() {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12",
                    format!("CreateDXGIFactory2 failed: 0x{hr:08x}"),
                ));
            }

            type FnEnumAdapters1 =
                unsafe extern "system" fn(*mut ComObj, u32, *mut *mut ComObj) -> Hresult;
            type FnGetDesc1 =
                unsafe extern "system" fn(*mut ComObj, *mut DxgiAdapterDesc1) -> Hresult;
            let enum_adapters1: FnEnumAdapters1 = unsafe { vtbl_slot(factory, 12) };

            let mut best: Option<(D3D12AdapterInfo, *mut ComObj)> = None;
            for idx in 0..16u32 {
                let mut adapter1: *mut ComObj = ptr::null_mut();
                let hr = unsafe { enum_adapters1(factory, idx, &mut adapter1) };
                if hr == DXGI_ERROR_NOT_FOUND || hr != S_OK || adapter1.is_null() {
                    break;
                }
                let get_desc1: FnGetDesc1 = unsafe { vtbl_slot(adapter1, 10) };
                let mut desc: DxgiAdapterDesc1 = unsafe { zeroed() };
                if unsafe { get_desc1(adapter1, &mut desc) } != S_OK {
                    unsafe { com_release(adapter1) };
                    continue;
                }
                let is_sw = (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                let info = D3D12AdapterInfo {
                    index: idx as usize,
                    description: utf16_fixed_to_string(&desc.description),
                    vendor_id: desc.vendor_id,
                    device_id: desc.device_id,
                    dedicated_video_memory_bytes: desc.dedicated_video_memory as u64,
                    adapter_luid: desc.adapter_luid.to_bytes(),
                    is_software: is_sw,
                };
                let replace = match &best {
                    None => true,
                    Some((cur, _)) => {
                        (!info.is_software && cur.is_software)
                            || (info.is_software == cur.is_software
                                && info.dedicated_video_memory_bytes
                                    > cur.dedicated_video_memory_bytes)
                    }
                };
                if replace {
                    if let Some((_, old)) = best.replace((info, adapter1)) {
                        unsafe { com_release(old) };
                    }
                } else {
                    unsafe { com_release(adapter1) };
                }
            }
            unsafe { com_release(factory) };

            let Some((adapter_info, adapter1)) = best else {
                return Err(AlError::new(
                    ErrorKind::Unsupported,
                    "rhi::d3d12",
                    "no usable DXGI adapter found",
                ));
            };

            let mut adapter3: *mut ComObj = ptr::null_mut();
            let qi_hr = unsafe { com_query_interface(adapter1, &IID_IDXGIADAPTER3, &mut adapter3) };
            if qi_hr != S_OK || adapter3.is_null() {
                unsafe { com_release(adapter1) };
                return Err(AlError::new(
                    ErrorKind::Unsupported,
                    "rhi::d3d12",
                    format!("IDXGIAdapter3 QueryInterface failed: 0x{qi_hr:08x}"),
                ));
            }

            let mut device: *mut ComObj = ptr::null_mut();
            let mut dev_hr = unsafe {
                (libs.d3d12_create_device)(
                    adapter1,
                    D3D_FEATURE_LEVEL_12_1,
                    &IID_ID3D12DEVICE,
                    &mut device,
                )
            };
            if dev_hr != S_OK || device.is_null() {
                dev_hr = unsafe {
                    (libs.d3d12_create_device)(
                        adapter1,
                        D3D_FEATURE_LEVEL_12_0,
                        &IID_ID3D12DEVICE,
                        &mut device,
                    )
                };
            }
            unsafe { com_release(adapter1) };
            if dev_hr != S_OK || device.is_null() {
                unsafe { com_release(adapter3) };
                return Err(AlError::new(
                    ErrorKind::Unsupported,
                    "rhi::d3d12",
                    format!("D3D12CreateDevice failed: 0x{dev_hr:08x}"),
                ));
            }

            // Query D3D12 capabilities via ID3D12Device::CheckFeatureSupport (slot 13).
            type FnCheckFeatureSupport =
                unsafe extern "system" fn(*mut ComObj, u32, *mut c_void, u32) -> Hresult;
            let check_feat: FnCheckFeatureSupport = unsafe { vtbl_slot(device, 13) };

            let mut sm_data = D3d12FeatureDataShaderModel {
                highest_shader_model: 0x67,
            };
            let (sm_major, sm_minor) = if unsafe {
                check_feat(
                    device,
                    D3D12_FEATURE_SHADER_MODEL,
                    (&raw mut sm_data).cast(),
                    std::mem::size_of::<D3d12FeatureDataShaderModel>() as u32,
                )
            } == S_OK
            {
                (
                    ((sm_data.highest_shader_model >> 4) & 0xF) as u8,
                    (sm_data.highest_shader_model & 0xF) as u8,
                )
            } else {
                (6, 0)
            };

            let mut opts: D3d12FeatureDataOptions = unsafe { zeroed() };
            let binding_tier = if unsafe {
                check_feat(
                    device,
                    D3D12_FEATURE_D3D12_OPTIONS,
                    (&raw mut opts).cast(),
                    std::mem::size_of::<D3d12FeatureDataOptions>() as u32,
                )
            } == S_OK
            {
                opts.resource_binding_tier as u8
            } else {
                1
            };

            let mut opts5: D3d12FeatureDataOptions5 = unsafe { zeroed() };
            let dxr_tier = if unsafe {
                check_feat(
                    device,
                    D3D12_FEATURE_D3D12_OPTIONS5,
                    (&raw mut opts5).cast(),
                    std::mem::size_of::<D3d12FeatureDataOptions5>() as u32,
                )
            } == S_OK
            {
                match opts5.raytracing_tier {
                    0 => 0,
                    10 => 1,
                    11 => 2,
                    t if t >= 12 => 3,
                    _ => 1,
                }
            } else {
                0
            };

            let mut opts12: D3d12FeatureDataOptions12 = unsafe { zeroed() };
            let enhanced_barriers = unsafe {
                check_feat(
                    device,
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    (&raw mut opts12).cast(),
                    std::mem::size_of::<D3d12FeatureDataOptions12>() as u32,
                )
            } == S_OK
                && opts12.enhanced_barriers_supported != 0;

            let mut opts16: D3d12FeatureDataOptions16 = unsafe { zeroed() };
            let gpu_upload_heap_supported = unsafe {
                check_feat(
                    device,
                    D3D12_FEATURE_D3D12_OPTIONS16,
                    (&raw mut opts16).cast(),
                    std::mem::size_of::<D3d12FeatureDataOptions16>() as u32,
                )
            } == S_OK
                && opts16.gpu_upload_heap_supported != 0;

            // Create Direct and Copy command queues (slot 8: CreateCommandQueue).
            type FnCreateCommandQueue = unsafe extern "system" fn(
                *mut ComObj,
                *const D3d12CommandQueueDesc,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;
            let create_queue: FnCreateCommandQueue = unsafe { vtbl_slot(device, 8) };

            let mut direct_queue: *mut ComObj = ptr::null_mut();
            let direct_desc = D3d12CommandQueueDesc {
                kind: D3D12_COMMAND_LIST_TYPE_DIRECT,
                priority: 0,
                flags: 0,
                node_mask: 0,
            };
            let q_hr = unsafe {
                create_queue(
                    device,
                    &direct_desc,
                    &IID_ID3D12COMMANDQUEUE,
                    &mut direct_queue,
                )
            };
            if q_hr != S_OK || direct_queue.is_null() {
                unsafe {
                    com_release(device);
                    com_release(adapter3);
                }
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12",
                    format!("CreateCommandQueue(DIRECT) failed: 0x{q_hr:08x}"),
                ));
            }

            let mut copy_queue: *mut ComObj = ptr::null_mut();
            let copy_desc = D3d12CommandQueueDesc {
                kind: D3D12_COMMAND_LIST_TYPE_COPY,
                priority: 0,
                flags: 0,
                node_mask: 0,
            };
            let cq_hr = unsafe {
                create_queue(device, &copy_desc, &IID_ID3D12COMMANDQUEUE, &mut copy_queue)
            };
            if cq_hr != S_OK || copy_queue.is_null() {
                unsafe {
                    com_release(direct_queue);
                    com_release(device);
                    com_release(adapter3);
                }
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12",
                    format!("CreateCommandQueue(COPY) failed: 0x{cq_hr:08x}"),
                ));
            }

            // Read GetAdapterLuid (slot 43, hidden RetVal per MSVC C++ COM ABI).
            type FnGetAdapterLuid = unsafe extern "system" fn(*mut ComObj, *mut Luid) -> *mut Luid;
            let get_luid: FnGetAdapterLuid = unsafe { vtbl_slot(device, 43) };
            let mut luid = Luid {
                low_part: 0,
                high_part: 0,
            };
            unsafe { get_luid(device, &mut luid) };

            let d3d12_caps = D3D12Capabilities {
                shader_model_major: sm_major,
                shader_model_minor: sm_minor,
                resource_binding_tier: binding_tier,
                dxr_tier,
                enhanced_barriers,
                gpu_upload_heap_supported,
            };
            let caps = RhiCapabilities {
                backend: BackendKind::D3D12,
                device_name: adapter_info.description.clone(),
                adapter_luid: luid.to_bytes(),
                vulkan: None,
                d3d12: Some(d3d12_caps),
            };

            if let Some(rec) = recorder {
                let mut fields = BTreeMap::new();
                fields.insert(
                    "device_name".to_owned(),
                    TelemetryValue::Str(adapter_info.description.clone()),
                );
                fields.insert(
                    "shader_model".to_owned(),
                    TelemetryValue::Str(format!("{sm_major}.{sm_minor}")),
                );
                fields.insert(
                    "resource_binding_tier".to_owned(),
                    TelemetryValue::U64(u64::from(binding_tier)),
                );
                fields.insert(
                    "dxr_tier".to_owned(),
                    TelemetryValue::U64(u64::from(dxr_tier)),
                );
                fields.insert(
                    "baseline_bindless".to_owned(),
                    TelemetryValue::Bool(caps.supports_baseline_bindless()),
                );
                rec.emit_event(
                    SubsystemDomain::Rhi,
                    "d3d12.device_init",
                    None,
                    format!(
                        "D3D12 initialized on `{}` (SM {sm_major}.{sm_minor}, Tier {binding_tier}, DXR {dxr_tier})",
                        adapter_info.description
                    ),
                    fields,
                );
            }

            Ok(Self {
                adapter3,
                device,
                direct_queue,
                copy_queue,
                adapter_info,
                caps,
                queues: BTreeMap::new(),
                next_queue_id: 1,
                fences: BTreeMap::new(),
                next_fence_id: 1,
                _libs: libs,
            })
        }

        #[must_use]
        pub const fn adapter_info(&self) -> &D3D12AdapterInfo {
            &self.adapter_info
        }

        /// Queries live DXGI `IDXGIAdapter3::QueryVideoMemoryInfo(DXGI_MEMORY_SEGMENT_GROUP_LOCAL)`.
        /// Returns `(budget, current_usage, available_for_reservation, current_reservation)`.
        pub fn query_video_memory_details(&self) -> Result<(u64, u64, u64, u64), AlError> {
            type FnQueryVideoMemoryInfo = unsafe extern "system" fn(
                *mut ComObj,
                u32,
                u32,
                *mut DxgiQueryVideoMemoryInfo,
            ) -> Hresult;
            let qvmi: FnQueryVideoMemoryInfo = unsafe { vtbl_slot(self.adapter3, 14) };
            let mut info: DxgiQueryVideoMemoryInfo = unsafe { zeroed() };
            let hr = unsafe { qvmi(self.adapter3, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) };
            if hr != S_OK {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12",
                    format!("IDXGIAdapter3::QueryVideoMemoryInfo failed: 0x{hr:08x}"),
                ));
            }
            Ok((
                info.budget,
                info.current_usage,
                info.available_for_reservation,
                info.current_reservation,
            ))
        }

        /// Executes `oracle_clear_color` genuinely on the physical GPU via D3D12
        /// (`ClearRenderTargetView` + `CopyTextureRegion` into `D3D12_HEAP_TYPE_READBACK`),
        /// enforcing `GpuResourceAllocator`'s readback cap, and hashes the resulting pixels.
        pub fn execute_oracle_clear_color(
            &mut self,
            allocator: &mut GpuResourceAllocator,
            recorder: Option<&FlightRecorder>,
        ) -> Result<OracleFrameOutput, AlError> {
            let start = Instant::now();
            let w = ORACLE_TARGET_SIZE;
            let h = ORACLE_TARGET_SIZE;
            // D3D12_TEXTURE_DATA_PITCH_ALIGNMENT = 256; 64 * 4 = 256 bytes per row!
            let row_pitch = w * 4;
            let byte_len = u64::from(row_pitch) * u64::from(h);

            let gpu_placed = allocator.alloc_placed(
                TelemetryMemoryClass::DeviceLocal,
                byte_len,
                64 * 1024,
                recorder,
            )?;
            let readback_handle = allocator.alloc_readback_buffer(byte_len, recorder)?;

            type FnCreateCommittedResource = unsafe extern "system" fn(
                *mut ComObj,
                *const D3d12HeapProperties,
                u32,
                *const D3d12ResourceDesc,
                u32,
                *const c_void,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;
            type FnCreateDescriptorHeap = unsafe extern "system" fn(
                *mut ComObj,
                *const D3d12DescriptorHeapDesc,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;
            type FnGetCpuHandle = unsafe extern "system" fn(
                *mut ComObj,
                *mut D3d12CpuDescriptorHandle,
            )
                -> *mut D3d12CpuDescriptorHandle;
            type FnCreateRtv = unsafe extern "system" fn(
                *mut ComObj,
                *mut ComObj,
                *const c_void,
                D3d12CpuDescriptorHandle,
            );
            type FnCreateCommandAllocator = unsafe extern "system" fn(
                *mut ComObj,
                u32,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;
            type FnCreateCommandList = unsafe extern "system" fn(
                *mut ComObj,
                u32,
                u32,
                *mut ComObj,
                *mut ComObj,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;
            type FnCreateFence = unsafe extern "system" fn(
                *mut ComObj,
                u64,
                u32,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;

            let create_res: FnCreateCommittedResource = unsafe { vtbl_slot(self.device, 27) };
            let create_heap: FnCreateDescriptorHeap = unsafe { vtbl_slot(self.device, 14) };
            let create_rtv: FnCreateRtv = unsafe { vtbl_slot(self.device, 20) };
            let create_alloc: FnCreateCommandAllocator = unsafe { vtbl_slot(self.device, 9) };
            let create_list: FnCreateCommandList = unsafe { vtbl_slot(self.device, 12) };
            let create_fence: FnCreateFence = unsafe { vtbl_slot(self.device, 36) };

            let default_heap = D3d12HeapProperties {
                kind: D3D12_HEAP_TYPE_DEFAULT,
                cpu_page_property: 0,
                memory_pool_preference: 0,
                creation_node_mask: 1,
                visible_node_mask: 1,
            };
            let rt_desc = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                alignment: 0,
                width: u64::from(w),
                height: h,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            };

            let readback_heap = D3d12HeapProperties {
                kind: D3D12_HEAP_TYPE_READBACK,
                cpu_page_property: 0,
                memory_pool_preference: 0,
                creation_node_mask: 1,
                visible_node_mask: 1,
            };
            let rb_desc = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                alignment: 0,
                width: byte_len,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_UNKNOWN,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                flags: 0,
            };

            let mut rt_res: *mut ComObj = ptr::null_mut();
            let mut rb_res: *mut ComObj = ptr::null_mut();
            let mut rtv_heap: *mut ComObj = ptr::null_mut();
            let mut cmd_alloc: *mut ComObj = ptr::null_mut();
            let mut cmd_list: *mut ComObj = ptr::null_mut();
            let mut fence: *mut ComObj = ptr::null_mut();

            let exec_res = (|| -> Result<Vec<u8>, AlError> {
                let hr1 = unsafe {
                    create_res(
                        self.device,
                        &default_heap,
                        0,
                        &rt_desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        ptr::null(),
                        &IID_ID3D12RESOURCE,
                        &mut rt_res,
                    )
                };
                if hr1 != S_OK {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12",
                        format!("CreateCommittedResource(RT) failed: 0x{hr1:08x}"),
                    ));
                }

                let hr2 = unsafe {
                    create_res(
                        self.device,
                        &readback_heap,
                        0,
                        &rb_desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        ptr::null(),
                        &IID_ID3D12RESOURCE,
                        &mut rb_res,
                    )
                };
                if hr2 != S_OK {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12",
                        format!("CreateCommittedResource(Readback) failed: 0x{hr2:08x}"),
                    ));
                }

                let heap_desc = D3d12DescriptorHeapDesc {
                    kind: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: 1,
                    flags: 0,
                    node_mask: 0,
                };
                let hr3 = unsafe {
                    create_heap(
                        self.device,
                        &heap_desc,
                        &IID_ID3D12DESCRIPTORHEAP,
                        &mut rtv_heap,
                    )
                };
                if hr3 != S_OK {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12",
                        format!("CreateDescriptorHeap(RTV) failed: 0x{hr3:08x}"),
                    ));
                }

                let get_cpu: FnGetCpuHandle = unsafe { vtbl_slot(rtv_heap, 9) };
                let mut rtv_handle = D3d12CpuDescriptorHandle { ptr: 0 };
                unsafe { get_cpu(rtv_heap, &mut rtv_handle) };
                unsafe { create_rtv(self.device, rt_res, ptr::null(), rtv_handle) };

                let hr4 = unsafe {
                    create_alloc(
                        self.device,
                        D3D12_COMMAND_LIST_TYPE_DIRECT,
                        &IID_ID3D12COMMANDALLOCATOR,
                        &mut cmd_alloc,
                    )
                };
                if hr4 != S_OK {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12",
                        format!("CreateCommandAllocator failed: 0x{hr4:08x}"),
                    ));
                }

                let hr5 = unsafe {
                    create_list(
                        self.device,
                        0,
                        D3D12_COMMAND_LIST_TYPE_DIRECT,
                        cmd_alloc,
                        ptr::null_mut(),
                        &IID_ID3D12GRAPHICSCOMMANDLIST,
                        &mut cmd_list,
                    )
                };
                if hr5 != S_OK {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12",
                        format!("CreateCommandList failed: 0x{hr5:08x}"),
                    ));
                }

                let hr6 = unsafe { create_fence(self.device, 0, 0, &IID_ID3D12FENCE, &mut fence) };
                if hr6 != S_OK {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12",
                        format!("CreateFence failed: 0x{hr6:08x}"),
                    ));
                }

                // ID3D12GraphicsCommandList slots (verified against um/d3d12.h lines 5986-6390):
                // 9: Close, 16: CopyTextureRegion, 26: ResourceBarrier, 48: ClearRenderTargetView
                type FnClose = unsafe extern "system" fn(*mut ComObj) -> Hresult;
                type FnResourceBarrier =
                    unsafe extern "system" fn(*mut ComObj, u32, *const D3d12ResourceBarrier);
                type FnClearRtv = unsafe extern "system" fn(
                    *mut ComObj,
                    D3d12CpuDescriptorHandle,
                    *const f32,
                    u32,
                    *const c_void,
                );
                type FnCopyTex = unsafe extern "system" fn(
                    *mut ComObj,
                    *const D3d12TextureCopyLocation,
                    u32,
                    u32,
                    u32,
                    *const D3d12TextureCopyLocation,
                    *const c_void,
                );

                let cmd_close: FnClose = unsafe { vtbl_slot(cmd_list, 9) };
                let cmd_barrier: FnResourceBarrier = unsafe { vtbl_slot(cmd_list, 26) };
                let cmd_clear_rtv: FnClearRtv = unsafe { vtbl_slot(cmd_list, 48) };
                let cmd_copy_tex: FnCopyTex = unsafe { vtbl_slot(cmd_list, 16) };

                let barrier_to_rt = D3d12ResourceBarrier {
                    kind: 0,
                    flags: 0,
                    transition: D3d12ResourceTransitionBarrier {
                        p_resource: rt_res,
                        subresource: u32::MAX,
                        state_before: D3D12_RESOURCE_STATE_COMMON,
                        state_after: D3D12_RESOURCE_STATE_RENDER_TARGET,
                    },
                };
                unsafe { cmd_barrier(cmd_list, 1, &barrier_to_rt) };

                let clear_rgba = [0.2f32, 0.4, 0.8, 1.0];
                unsafe { cmd_clear_rtv(cmd_list, rtv_handle, clear_rgba.as_ptr(), 0, ptr::null()) };

                let barrier_to_copy = D3d12ResourceBarrier {
                    kind: 0,
                    flags: 0,
                    transition: D3d12ResourceTransitionBarrier {
                        p_resource: rt_res,
                        subresource: u32::MAX,
                        state_before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                        state_after: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    },
                };
                unsafe { cmd_barrier(cmd_list, 1, &barrier_to_copy) };

                let dst_loc = D3d12TextureCopyLocation {
                    p_resource: rb_res,
                    kind: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    u: D3d12TextureCopyUnion {
                        placed_footprint: D3d12PlacedSubresourceFootprint {
                            offset: 0,
                            footprint: D3d12SubresourceFootprint {
                                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                width: w,
                                height: h,
                                depth: 1,
                                row_pitch,
                            },
                        },
                    },
                };
                let src_loc = D3d12TextureCopyLocation {
                    p_resource: rt_res,
                    kind: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    u: D3d12TextureCopyUnion {
                        subresource_index: 0,
                    },
                };
                unsafe { cmd_copy_tex(cmd_list, &dst_loc, 0, 0, 0, &src_loc, ptr::null()) };

                let close_hr = unsafe { cmd_close(cmd_list) };
                if close_hr != S_OK {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12",
                        format!("CommandList::Close failed: 0x{close_hr:08x}"),
                    ));
                }

                allocator.submit_readback(&gpu_placed, &readback_handle, byte_len, recorder)?;

                // Execute on direct queue and wait on fence.
                type FnExec = unsafe extern "system" fn(*mut ComObj, u32, *const *mut ComObj);
                type FnQueueSignal =
                    unsafe extern "system" fn(*mut ComObj, *mut ComObj, u64) -> Hresult;
                type FnFenceCompleted = unsafe extern "system" fn(*mut ComObj) -> u64;
                type FnFenceSetEvent =
                    unsafe extern "system" fn(*mut ComObj, u64, Handle) -> Hresult;

                let q_exec: FnExec = unsafe { vtbl_slot(self.direct_queue, 10) };
                let q_signal: FnQueueSignal = unsafe { vtbl_slot(self.direct_queue, 14) };
                let f_completed: FnFenceCompleted = unsafe { vtbl_slot(fence, 8) };
                let f_set_event: FnFenceSetEvent = unsafe { vtbl_slot(fence, 9) };

                unsafe { q_exec(self.direct_queue, 1, &cmd_list) };
                let sig_hr = unsafe { q_signal(self.direct_queue, fence, 1) };
                if sig_hr != S_OK {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12",
                        format!("CommandQueue::Signal failed: 0x{sig_hr:08x}"),
                    ));
                }

                if unsafe { f_completed(fence) } < 1 {
                    let ev = unsafe { CreateEventW(ptr::null(), 0, 0, ptr::null()) };
                    if ev.is_null() {
                        return Err(AlError::new(
                            ErrorKind::BackendFailure,
                            "rhi::d3d12",
                            "CreateEventW failed",
                        ));
                    }
                    let ev_hr = unsafe { f_set_event(fence, 1, ev) };
                    if ev_hr == S_OK {
                        unsafe { WaitForSingleObject(ev, INFINITE) };
                    }
                    unsafe { CloseHandle(ev) };
                    if ev_hr != S_OK {
                        return Err(AlError::new(
                            ErrorKind::BackendFailure,
                            "rhi::d3d12",
                            format!("ID3D12Fence::SetEventOnCompletion failed: 0x{ev_hr:08x}"),
                        ));
                    }
                }

                type FnMap = unsafe extern "system" fn(
                    *mut ComObj,
                    u32,
                    *const D3d12Range,
                    *mut *mut c_void,
                ) -> Hresult;
                type FnUnmap = unsafe extern "system" fn(*mut ComObj, u32, *const D3d12Range);
                let res_map: FnMap = unsafe { vtbl_slot(rb_res, 8) };
                let res_unmap: FnUnmap = unsafe { vtbl_slot(rb_res, 9) };

                let read_range = D3d12Range {
                    begin: 0,
                    end: byte_len as usize,
                };
                let empty_range = D3d12Range { begin: 0, end: 0 };
                let mut mapped: *mut c_void = ptr::null_mut();
                let map_hr = unsafe { res_map(rb_res, 0, &read_range, &mut mapped) };
                if map_hr != S_OK || mapped.is_null() {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12",
                        format!("ID3D12Resource::Map(Readback) failed: 0x{map_hr:08x}"),
                    ));
                }
                let bytes =
                    unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), byte_len as usize) }
                        .to_vec();
                unsafe { res_unmap(rb_res, 0, &empty_range) };
                Ok(bytes)
            })();

            unsafe {
                com_release(fence);
                com_release(cmd_list);
                com_release(cmd_alloc);
                com_release(rtv_heap);
                com_release(rb_res);
                com_release(rt_res);
            }
            let _ = allocator.free_dma_buffer(readback_handle.id, recorder);
            let _ = allocator.release_placed(gpu_placed.id, 1, recorder);

            let fb = exec_res?;
            let hash = fnv1a_64(&fb);
            let hash_hex = format!("0x{hash:016x}");
            let sha_hex = sha256_hex(&fb);

            if let Some(rec) = recorder {
                let wall_us = start.elapsed().as_micros().max(1) as u64;
                let frame_ms = (wall_us as f64 / 1000.0).max(0.05);
                rec.record_frame_sample(frame_ms, wall_us, wall_us, 1, 0);
                rec.record_visual_hash("d3d12_oracle_clear_color", 0, &hash_hex);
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
                        "Live D3D12 GPU `oracle_clear_color` (64x64) hash={hash_hex} sha256={}",
                        &sha_hex[..16]
                    ),
                    fields,
                );
            }

            Ok(OracleFrameOutput {
                scene: "oracle_clear_color".to_owned(),
                frame_index: 0,
                width: w,
                height: h,
                framebuffer_rgba8: fb,
                fnv1a_64: hash,
                fnv1a_64_hex: hash_hex,
                sha256_hex: sha_hex,
                draw_calls: 0,
                barriers: 2,
            })
        }
    }

    impl GraphicsDevice for D3D12Device {
        fn backend_kind(&self) -> BackendKind {
            BackendKind::D3D12
        }

        fn capabilities(&self) -> &RhiCapabilities {
            &self.caps
        }

        fn query_memory_budget(&self) -> Result<MemoryBudgetSnapshot, AlError> {
            let (budget_bytes, used_bytes, _, _) = self.query_video_memory_details()?;
            let timestamp_ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(1, |d| d.as_nanos() as u64);
            Ok(MemoryBudgetSnapshot {
                used_bytes,
                budget_bytes,
                external_process_bytes: 0,
                timestamp_ns,
            })
        }

        fn create_command_queue(
            &mut self,
            desc: CommandQueueDesc,
        ) -> Result<CommandQueueHandle, AlError> {
            type FnCreateCommandQueue = unsafe extern "system" fn(
                *mut ComObj,
                *const D3d12CommandQueueDesc,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;
            let create_queue: FnCreateCommandQueue = unsafe { vtbl_slot(self.device, 8) };
            let q_desc = D3d12CommandQueueDesc {
                kind: match desc.kind {
                    CommandQueueKind::Direct => D3D12_COMMAND_LIST_TYPE_DIRECT,
                    CommandQueueKind::Compute => D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    CommandQueueKind::Copy => D3D12_COMMAND_LIST_TYPE_COPY,
                },
                priority: desc.priority,
                flags: 0,
                node_mask: 0,
            };
            let mut q: *mut ComObj = ptr::null_mut();
            let hr = unsafe { create_queue(self.device, &q_desc, &IID_ID3D12COMMANDQUEUE, &mut q) };
            if hr != S_OK || q.is_null() {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12",
                    format!("CreateCommandQueue failed: 0x{hr:08x}"),
                ));
            }
            let id = self.next_queue_id;
            self.next_queue_id += 1;
            self.queues.insert(id, (q, desc));
            Ok(CommandQueueHandle(id))
        }

        fn create_fence(&mut self, initial_value: u64) -> Result<FenceHandle, AlError> {
            type FnCreateFence = unsafe extern "system" fn(
                *mut ComObj,
                u64,
                u32,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;
            let create_fence: FnCreateFence = unsafe { vtbl_slot(self.device, 36) };
            let mut fence: *mut ComObj = ptr::null_mut();
            let hr = unsafe {
                create_fence(self.device, initial_value, 0, &IID_ID3D12FENCE, &mut fence)
            };
            if hr != S_OK || fence.is_null() {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12",
                    format!("CreateFence failed: 0x{hr:08x}"),
                ));
            }
            let id = self.next_fence_id;
            self.next_fence_id += 1;
            self.fences.insert(id, fence);
            Ok(FenceHandle(id))
        }

        fn signal_fence(&mut self, fence: FenceHandle, value: u64) -> Result<(), AlError> {
            let &ptr = self.fences.get(&fence.0).ok_or_else(|| {
                AlError::invalid_input("rhi::d3d12", format!("unknown fence handle {}", fence.0))
            })?;
            type FnSignal = unsafe extern "system" fn(*mut ComObj, u64) -> Hresult;
            let signal: FnSignal = unsafe { vtbl_slot(ptr, 10) };
            let hr = unsafe { signal(ptr, value) };
            if hr != S_OK {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12",
                    format!("ID3D12Fence::Signal failed: 0x{hr:08x}"),
                ));
            }
            Ok(())
        }
    }

    impl Drop for D3D12Device {
        fn drop(&mut self) {
            unsafe {
                for &fence in self.fences.values() {
                    com_release(fence);
                }
                for (q, _) in self.queues.values() {
                    com_release(*q);
                }
                com_release(self.copy_queue);
                com_release(self.direct_queue);
                com_release(self.device);
                com_release(self.adapter3);
            }
        }
    }
}

pub use imp::{
    enumerate_d3d12_adapters, probe_dxgi_display_capabilities, D3D12AdapterInfo, D3D12Device,
    DxgiDisplayProbe,
};

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::ErrorKind;

    #[test]
    fn d3d12_probe_handles_windows_hardware_or_headless_gracefully() {
        let _gpu_guard = crate::gpu_test_lock();
        match enumerate_d3d12_adapters() {
            Ok(adapters) => {
                assert!(!adapters.is_empty());
                assert!(!adapters[0].description.is_empty());
            }
            Err(err) => {
                assert!(matches!(
                    err.kind(),
                    ErrorKind::Unsupported | ErrorKind::BackendFailure
                ));
            }
        }
    }
}
