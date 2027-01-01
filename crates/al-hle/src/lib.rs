//! From-scratch Win64 API-Set & Xbox GDK High-Level Emulation (HLE) resolver,
//! stateful runtime dispatch shims, RHI bootstrap bridge, and import coverage auditor.

pub mod async_io;
#[cfg(target_os = "linux")]
pub mod audio_alsa;
pub mod audio_apu;
pub mod audio_dsound;
pub mod audio_input_com;
pub mod audio_wasapi;
pub mod bcrypt_crypt32;
pub mod bvh_builder;
pub mod d2d1_com;
pub mod d3d11_com;
pub mod d3d11on12_d2d;
pub mod d3d12_agility;
pub mod d3d12_com;
pub mod d3dcompiler;
pub mod d3dcompiler_com;
pub mod dcomp_com;
pub mod dstorage_com;
pub mod dwrite_com;
pub mod evdev;
pub mod evdev_device;
pub mod evdev_map;
#[cfg(target_os = "linux")]
mod evdev_output;
pub mod evdev_poll;
pub mod fidelityfx;
pub mod input;
pub mod input_win32;
pub mod loader_hle;
pub mod mfplat_aac;
pub mod mfplat_adpcm;
pub mod mfplat_avi;
pub mod mfplat_com;
pub mod mfplat_demux;
pub mod mfplat_ebml;
pub mod mfplat_h264;
pub mod mfplat_mft;
pub mod mfplat_mp3;
pub mod mfplat_ogg_flac;
pub mod mfplat_vorbis;
pub mod oleaut32_com;
pub mod pso_library;
pub mod resolver;
pub mod runtime;
pub mod spatial_audio;
pub mod sys_services;
pub mod threading;
pub mod tls13;
pub mod veh;
pub mod vfs;
pub mod video_bridge;
pub mod vmem;
pub mod websocket;
pub mod wic_com;
pub mod wic_encode;
pub mod wic_gif;
pub mod wic_ico_tiff;
pub mod wic_jpeg;
pub mod win64_os_ext;
pub mod window;
pub mod winsock_sandbox;
pub mod xaudio2_com;
pub mod xg_layout;

pub use async_io::{
    AsyncIoManager, IoCompletionPortHandle, OverlappedIoStatus, OverlappedRequestId,
    OverlappedResult, QueuedCompletionStatus, ERROR_HANDLE_EOF, ERROR_IO_INCOMPLETE,
    ERROR_IO_PENDING, ERROR_NOT_FOUND, ERROR_OPERATION_ABORTED, INVALID_HANDLE_VALUE,
};
#[cfg(target_os = "linux")]
pub use audio_alsa::AlsaAudioSink;
pub use audio_apu::{
    soft_limit_sample, AcpHalHandle, AcpShapeContextPool, ApuAllocation, AudioApuRuntime,
    AudioMixerEngine, AudioMixerStats, MixerRenderStats, MixerVoiceDesc, MixerVoiceHandle,
    MixerVoicePcm, StereoPcmRingBuffer, XApuCommand, XApuConnectionHandle, XApuResult,
    XDspConnectionHandle, AUDIO_MIXER_CHANNELS, AUDIO_MIXER_SAMPLE_RATE_HZ,
    DEFAULT_MIXER_RING_FRAMES, SOFT_LIMITER_KNEE,
};
pub use audio_input_com::{
    xinput_to_gameinput_gamepad, AudioInputComBridge, AudioInputComKind, AudioInputComObject,
    AudioInputComStats, GameInputGamepadState, WaveFormatEx, XAudio2Buffer, XAudio2VoiceDetails,
    XAudio2VoiceState, GAMEINPUT_GAMEPAD_A, GAMEINPUT_GAMEPAD_MENU, GAMEINPUT_KIND_GAMEPAD,
};
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub use audio_wasapi::WasapiAudioSink;
pub use audio_wasapi::{
    open_default_audio_sink, AudioSink, CaptureAudioSink, WASAPI_CHANNELS, WASAPI_SAMPLE_RATE_HZ,
};
pub use bvh_builder::{
    compute_prebuild_sizes, BvhAccelKind, BvhBatchedBuildDesc, BvhBuildFlags, BvhBuilderHandle,
    BvhBuilderRuntime, BvhCopyMode, BvhPrebuildInfo, BvhPrebuildInputs,
};
pub use d3d11on12_d2d::{
    hle_d2d1_create_factory, hle_d3d11on12_create_device, hle_dwrite_create_factory,
    D3d11D2dComObject,
};
pub use d3d12_com::{
    D3D12ComBridge, D3D12ComStats, D3D12FrameExecutionResult, D3d12CommandQueueDesc,
    D3d12CommandSignatureDesc, D3d12CpuDescriptorHandle, D3d12DescriptorHeapDesc,
    D3d12GpuDescriptorHandle, D3d12GraphicsPipelineStateDesc, D3d12HeapDesc, D3d12HeapProperties,
    D3d12IndexBufferView, D3d12IndirectArgKind, D3d12InputLayoutDesc, D3d12PipelineStateStreamDesc,
    D3d12Range, D3d12Rect, D3d12ResourceAllocationInfo, D3d12ResourceAllocationInfo1,
    D3d12ResourceBarrier, D3d12ResourceDesc, D3d12ResourceDesc1, D3d12ResourceTransitionBarrier,
    D3d12ShaderBytecode, D3d12VertexBufferView, D3d12Viewport, DxgiAdapterDesc1, DxgiLuid,
    DxgiModeDesc, DxgiQueryVideoMemoryInfo, DxgiSampleDesc, DxgiSwapChainDesc, DxgiSwapChainDesc1,
    GuestComObject, Guid, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_PRESENT,
    D3D12_RESOURCE_STATE_RENDER_TARGET, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, DXGI_FORMAT_R16_UINT,
    DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN,
    DXGI_MEMORY_SEGMENT_GROUP_LOCAL, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER,
    IID_ID3D12_COMMAND_ALLOCATOR, IID_ID3D12_COMMAND_LIST, IID_ID3D12_COMMAND_QUEUE,
    IID_ID3D12_COMMAND_SIGNATURE, IID_ID3D12_DESCRIPTOR_HEAP, IID_ID3D12_DEVICE,
    IID_ID3D12_DEVICE1, IID_ID3D12_DEVICE10, IID_ID3D12_DEVICE2, IID_ID3D12_DEVICE3,
    IID_ID3D12_DEVICE4, IID_ID3D12_DEVICE5, IID_ID3D12_FENCE, IID_ID3D12_GRAPHICS_COMMAND_LIST,
    IID_ID3D12_PIPELINE_STATE, IID_ID3D12_RESOURCE, IID_ID3D12_ROOT_SIGNATURE, IID_ID3DBLOB,
    IID_IDXGI_ADAPTER1, IID_IDXGI_ADAPTER3, IID_IDXGI_FACTORY4, IID_IDXGI_SWAP_CHAIN,
    IID_IDXGI_SWAP_CHAIN1, IID_IDXGI_SWAP_CHAIN3, IID_IUNKNOWN, S_OK,
};
pub use d3dcompiler::{
    hle_d3d_compile, hle_d3d_compile2, hle_d3d_create_blob, hle_d3d_reflect, D3dShaderMacro,
    E_OUTOFMEMORY,
};
pub use dstorage_com::{
    dstorage_get_factory_com, DStorageComBridge, DStorageComKind, DStorageComObject,
    DStorageComStats, DStorageDestinationBuffer, DStorageDestinationMemory,
    DStorageDestinationTextureRegion, DStorageErrorRecord, DStorageQueueDesc, DStorageQueueInfo,
    DStorageRequestOptions, DStorageRequestRaw, DStorageSourceFile, DStorageSourceMemory,
    Win32ByHandleFileInformation, DSTORAGE_COMPRESSION_FORMAT_NONE,
    DSTORAGE_REQUEST_DESTINATION_BUFFER, DSTORAGE_REQUEST_DESTINATION_MEMORY,
    DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION, DSTORAGE_REQUEST_SOURCE_FILE,
    DSTORAGE_REQUEST_SOURCE_MEMORY, IID_IDSTORAGE_FACTORY, IID_IDSTORAGE_FILE, IID_IDSTORAGE_QUEUE,
    IID_IDSTORAGE_QUEUE1, IID_IDSTORAGE_STATUS_ARRAY,
};
pub use evdev::{
    parse_input_events, EvdevGamepadState, EvdevGamepadTracker, LinuxInputEvent,
    LINUX_INPUT_EVENT_BYTES,
};
pub use evdev_device::{
    capability_has_bit, discover_gamepads, discover_gamepads_in, is_gamepad,
    parse_capability_bitmap, EvdevDeviceInfo, EvdevReader, EvdevStreamDecoder,
};
pub use evdev_map::{evdev_to_xinput, AxisRange, EvdevAxisRanges, EvdevCalibration};
pub use evdev_poll::EvdevGamepad;
pub use fidelityfx::{
    FfxContextHandle, FfxCreateContextDesc, FfxDispatchDesc, FfxEffectKind, FfxQueryRequest,
    FfxQueryResult, FfxRuntime, FfxUpscaleQualityMode,
};
pub use input::{
    normalize_thumbstick_circular, normalize_trigger, GameInputReading, InputRuntime,
    NormalizedStick, XInputCapabilities, XInputGamepad, XInputState, XInputVibration,
    ERROR_DEVICE_NOT_CONNECTED, ERROR_SUCCESS, XINPUT_DEVSUBTYPE_GAMEPAD, XINPUT_DEVTYPE_GAMEPAD,
    XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK, XINPUT_GAMEPAD_DPAD_DOWN,
    XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT, XINPUT_GAMEPAD_DPAD_UP,
    XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB, XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE,
    XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE,
    XINPUT_GAMEPAD_START, XINPUT_GAMEPAD_TRIGGER_THRESHOLD, XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y,
    XINPUT_MAX_SLOTS,
};
pub use input_win32::{Win32XInputPoller, XInputPollSummary};
pub use loader_hle::{
    bcrypt_gen_random, bcrypt_gen_random_vec, DynamicModuleRegistry, ProcLookup,
    ERROR_INVALID_HANDLE, ERROR_MOD_NOT_FOUND, ERROR_PROC_NOT_FOUND, NTSTATUS_INVALID_PARAMETER,
    NTSTATUS_SUCCESS,
};
pub use resolver::{
    audit_imports, classify_import, resolve_import_symbol_name, resolve_ordinal_symbol,
    DllImportAudit, ImportAuditReport, ImportResolution,
};
pub use runtime::{
    D3D12CommandQueueHandle, D3D12DeviceHandle, DStorageFactoryHandle, DStorageQueueHandle,
    DStorageQueueStatus, DStorageSourceType, DxgiFactoryHandle, HleCallArgs, HleCallOutcome,
    HleCallValue, HleDispatchTable, HleRuntime, HleRuntimeConfig, HleRuntimeContext,
    SimulatedRhiDevice, XAsyncBlockId, XAsyncStatus, XMemAllocation, XMemTitleMemoryStatus,
    XSystemDeviceType, XSystemRuntimeInfo, XTaskQueueHandle,
};
pub use spatial_audio::{
    AudioListener3D, SchroederReverbBus, SpatialAudioEngine, SpatialEmitterDesc,
    SpatialEmitterHandle, SpatialEmitterParams, SpatialMixStats, DEFAULT_SPEED_OF_SOUND_MPS,
    MAX_ITD_SECONDS,
};
pub use sys_services::{
    GuestSystemInfo, LogicalProcessorInfoEx, LogicalProcessorRelation, MonotonicClock,
    ProcessorNumber, StorageContainerHandle, StorageProviderHandle, SysServicesRuntime,
    DEFAULT_LOCAL_USER_ID, WIN32_QPC_FREQUENCY_HZ,
};
pub use threading::{
    AsyncWorkerPool, FlsCallback, InitOnceBeginResult, ThreadingRuntime,
    CONDITION_VARIABLE_LOCKMODE_SHARED, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
    CREATE_WAITABLE_TIMER_MANUAL_RESET, FLS_OUT_OF_INDEXES, INFINITE, INIT_ONCE_ASYNC,
    INIT_ONCE_CHECK_ONLY, INIT_ONCE_CTX_RESERVED_BITS, INIT_ONCE_INIT_FAILED, MAX_FLS_SLOTS,
    MAX_TLS_SLOTS, TLS_OUT_OF_INDEXES, WAIT_ABANDONED, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
pub use veh::{
    GuestContextRecord, GuestExceptionPointers, GuestExceptionRecord, VehCallback,
    VehDispatchResult, VehHandle, VehManager, EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT,
    EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_EXECUTE_HANDLER,
    EXCEPTION_GUARD_PAGE, EXCEPTION_ILLEGAL_INSTRUCTION, EXCEPTION_MAXIMUM_PARAMETERS,
    EXCEPTION_NONCONTINUABLE, EXCEPTION_STACK_OVERFLOW, MAX_NESTED_EXCEPTION_DEPTH,
    STATUS_NONCONTINUABLE_EXCEPTION,
};
pub use vfs::{
    enumerate_host_dir_entries, matches_win32_wildcard, pack_dir_info_entries, DirInfoLayout,
    DirPackResult, SeekOrigin, VfsDirEntry, VfsFileAttributeData, VfsFindData, VfsFindHandle,
    VfsHandle, VfsMount, VfsOverlayResolver, VfsRouter, FILE_ATTRIBUTE_ARCHIVE,
    FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT, IO_REPARSE_TAG_SYMLINK,
};
pub use video_bridge::{
    bt709_studio_yuv_to_rgba8, decode_nv12_bt709_to_rgba8, decode_yuv420p_bt709_to_rgba8,
    encode_rgba8_to_nv12_bt709, BinkFrameBuffersInfo, BinkHandle, BinkOpenOptions,
    BinkPlatformInfo, BinkSessionSnapshot, DecodedRgba8Frame, Nv12Frame, VideoBridgeRuntime,
    Yuv420pFrame,
};
pub use vmem::{
    run_vmem_concurrent_stress, FileMappingHandle, GuestMemoryFault, GuestVmemManager, HeapHandle,
    MemAddressRequirements, MemExtendedParameter, MemoryBasicInformation, PageProtection,
    VmemStats, VmemStressReport, DEFAULT_PROCESS_HEAP, GUEST_ALLOC_GRANULARITY, GUEST_PAGE_SIZE,
    HEAP_CREATE_ENABLE_EXECUTE, HEAP_GENERATE_EXCEPTIONS, HEAP_NO_SERIALIZE, HEAP_ZERO_MEMORY,
    MEM_COMMIT, MEM_DECOMMIT, MEM_FREE, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY,
    PAGE_READWRITE, PAGE_WRITECOPY,
};
pub use window::{
    CreateWindowDesc, WindowMessage, WindowRuntime, WindowState, CW_USEDEFAULT, PM_NOREMOVE,
    PM_REMOVE, SIZE_MINIMIZED, SIZE_RESTORED, SW_HIDE, SW_MINIMIZE, SW_RESTORE, SW_SHOW,
    SW_SHOWMAXIMIZED, SW_SHOWMINIMIZED, SW_SHOWNORMAL, WM_CREATE, WM_DESTROY, WM_QUIT,
    WM_SHOWWINDOW, WM_SIZE,
};
pub use winsock_sandbox::{
    parse_sockaddr_un_path, write_sockaddr_un_path, SandboxAddrInfo, SandboxSockAddr,
    SelectReadySets, WinsockSandbox, WinsockSandboxStats, WsaDataInfo, AF_INET, AF_INET6, AF_UNIX,
    AF_UNSPEC, FIONBIO, FIONREAD, INVALID_SOCKET, IPPROTO_IP, IPPROTO_IPV6, IPPROTO_TCP,
    IPPROTO_UDP, IPV6_V6ONLY, SOCKET_ERROR, SOCK_DGRAM, SOCK_STREAM, WINSOCK_VERSION_2_2,
    WSAEADDRINUSE, WSAEAFNOSUPPORT, WSAECONNREFUSED, WSAEHOSTUNREACH, WSAEINVAL, WSAENOTCONN,
    WSAENOTSOCK, WSAEWOULDBLOCK, WSANOTINITIALISED, WSAVERNOTSUPPORTED, WSA_SUCCESS,
};
pub use xg_layout::{
    compute_texture_layout, tile_linear_to_xg_64kb, untile_xg_64kb_to_linear, XgComputerHandle,
    XgFormat, XgLayoutRuntime, XgMipLevelLayout, XgSwizzleMode, XgTextureDesc, XgTextureDimension,
    XgTextureLayout, XG_ROW_PITCH_ALIGNMENT, XG_STANDARD_TILE_BYTES,
};

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{
        FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind,
    };
    use al_loader::{ImportDescriptorEntry, ImportSymbol, Pe64Image};
    use al_rhi::CommandQueueKind;

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "hle-unit",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn classifies_win_apisets_and_xbox_gdk_imports_cleanly() {
        assert_eq!(
            classify_import(
                "api-ms-win-core-processthreads-l1-1-0.dll",
                &ImportSymbol::ByName {
                    hint: 0,
                    name: "GetCurrentThreadId".to_owned(),
                },
            ),
            ImportResolution::NativeHostForward
        );
        assert_eq!(
            classify_import(
                "api-ms-win-crt-runtime-l1-1-0.dll",
                &ImportSymbol::ByName {
                    hint: 0,
                    name: "_initterm".to_owned(),
                },
            ),
            ImportResolution::NativeHostForward
        );
        assert_eq!(
            classify_import(
                "xgameruntime.dll",
                &ImportSymbol::ByName {
                    hint: 0,
                    name: "XMemAlloc".to_owned(),
                },
            ),
            ImportResolution::HleImplemented
        );
        assert_eq!(
            classify_import(
                "xgameruntime.dll",
                &ImportSymbol::ByName {
                    hint: 0,
                    name: "XUserAddAsync".to_owned(),
                },
            ),
            ImportResolution::HleStubbed
        );
        assert_eq!(
            classify_import(
                "unknown_vendor_ext.dll",
                &ImportSymbol::ByName {
                    hint: 0,
                    name: "CustomEntry".to_owned(),
                },
            ),
            ImportResolution::Unsupported
        );
    }

    #[test]
    fn audits_pe64_imports_losslessly_into_flight_recorder() {
        let mut pe = Pe64Image::parse(&[]).unwrap_or_else(|_| Pe64Image {
            e_lfanew: 0x80,
            coff: al_loader::CoffHeader {
                machine: al_loader::IMAGE_FILE_MACHINE_AMD64,
                number_of_sections: 0,
                time_date_stamp: 0,
                pointer_to_symbol_table: 0,
                number_of_symbols: 0,
                size_of_optional_header: 240,
                characteristics: 0,
            },
            optional: al_loader::OptionalHeader64 {
                magic: al_loader::IMAGE_NT_OPTIONAL_HDR64_MAGIC,
                major_linker_version: 14,
                minor_linker_version: 0,
                size_of_code: 0,
                address_of_entry_point: 0,
                image_base: 0x1_4000_0000,
                section_alignment: 0x1000,
                file_alignment: 0x200,
                size_of_image: 0x1000,
                size_of_headers: 0x400,
                subsystem: 3,
                dll_characteristics: 0,
                number_of_rva_and_sizes: 16,
                data_directories: Vec::new(),
            },
            sections: Vec::new(),
            imports: vec![
                ImportDescriptorEntry {
                    dll_name: "api-ms-win-core-heap-l1-1-0.dll".to_owned(),
                    original_first_thunk_rva: 0,
                    time_date_stamp: 0,
                    forwarder_chain: 0,
                    first_thunk_rva: 0,
                    symbols: vec![ImportSymbol::ByName {
                        hint: 0,
                        name: "GetProcessHeap".to_owned(),
                    }],
                },
                ImportDescriptorEntry {
                    dll_name: "xgameruntime.dll".to_owned(),
                    original_first_thunk_rva: 0,
                    time_date_stamp: 0,
                    forwarder_chain: 0,
                    first_thunk_rva: 0,
                    symbols: vec![
                        ImportSymbol::ByName {
                            hint: 0,
                            name: "XSystemGetDeviceType".to_owned(),
                        },
                        ImportSymbol::ByName {
                            hint: 0,
                            name: "XThreadAssertMsg".to_owned(),
                        },
                    ],
                },
                ImportDescriptorEntry {
                    dll_name: "mystery.dll".to_owned(),
                    original_first_thunk_rva: 0,
                    time_date_stamp: 0,
                    forwarder_chain: 0,
                    first_thunk_rva: 0,
                    symbols: vec![ImportSymbol::ByName {
                        hint: 0,
                        name: "MysteryFn".to_owned(),
                    }],
                },
            ],
            delay_imports: Vec::new(),
        });
        pe.imports.push(ImportDescriptorEntry {
            dll_name: "d3d12.dll".to_owned(),
            original_first_thunk_rva: 0,
            time_date_stamp: 0,
            forwarder_chain: 0,
            first_thunk_rva: 0,
            symbols: vec![ImportSymbol::ByName {
                hint: 0,
                name: "D3D12CreateDevice".to_owned(),
            }],
        });

        let mut rec = test_recorder();
        let report = audit_imports(&pe, &mut rec);
        assert_eq!(report.dll_count, 4);
        assert_eq!(report.total_imports, 5);
        assert_eq!(report.native_forward, 1);
        assert_eq!(report.hle_implemented, 2);
        assert_eq!(report.hle_stubbed, 1);
        assert_eq!(report.unsupported, 1);

        let snap = rec.snapshot(16);
        assert_eq!(snap.rows_lost, 0);
        assert_eq!(snap.hle.import_calls_handled, 3);
        assert_eq!(snap.hle.import_calls_stubbed, 1);
        assert_eq!(snap.hle.import_calls_unhandled, 1);
    }

    #[test]
    fn hle_runtime_dispatch_reaches_rhi_device_queue_and_dstorage_init() {
        let rec = test_recorder();
        let mut ctx = HleRuntimeContext::new(HleRuntimeConfig::default()).unwrap();
        let mut rhi =
            SimulatedRhiDevice::vulkan_baseline("Mock Vulkan GPU", 8 * 1024 * 1024 * 1024);

        let dev_type = HleDispatchTable::dispatch(
            &mut ctx,
            Some(&mut rhi),
            "xgameruntime.dll",
            "XSystemGetDeviceType",
            HleCallArgs::None,
            &rec,
        )
        .unwrap();
        assert_eq!(
            dev_type.value,
            HleCallValue::DeviceType(XSystemDeviceType::XboxScarlettAnaconda)
        );

        let mem_stat = HleDispatchTable::dispatch(
            &mut ctx,
            Some(&mut rhi),
            "xgameruntime.dll",
            "XMemQueryTitleMemory",
            HleCallArgs::None,
            &rec,
        )
        .unwrap();
        let HleCallValue::TitleMemory(tm) = mem_stat.value else {
            panic!("expected TitleMemory");
        };
        assert!(tm.available_bytes > 0);
        assert_eq!(tm.budget_clamp_ratio, 1.0);

        let alloc = HleDispatchTable::dispatch(
            &mut ctx,
            Some(&mut rhi),
            "xgameruntime.dll",
            "XMemAlloc",
            HleCallArgs::Alloc {
                size: 65_536,
                alignment: 4096,
                tag: 1,
            },
            &rec,
        )
        .unwrap();
        let HleCallValue::U64(ptr) = alloc.value else {
            panic!("expected pointer");
        };
        assert_eq!(ctx.allocated_title_bytes(), 65_536);

        let HleCallValue::TaskQueue(tq) = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "xgameruntime.dll",
            "XTaskQueueCreate",
            HleCallArgs::None,
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected TaskQueue");
        };

        let HleCallValue::AsyncId(async_id) = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "xgameruntime.dll",
            "XAsyncBegin",
            HleCallArgs::AsyncBegin {
                queue: tq,
                label: "init_user".to_owned(),
                payload: vec![1, 2, 3, 4],
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected AsyncId");
        };

        assert_eq!(
            HleDispatchTable::dispatch(
                &mut ctx,
                None,
                "xgameruntime.dll",
                "XAsyncGetStatus",
                HleCallArgs::AsyncQuery { async_id },
                &rec,
            )
            .unwrap()
            .value,
            HleCallValue::AsyncStatus(XAsyncStatus::Pending)
        );

        HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "xgameruntime.dll",
            "XTaskQueueDispatch",
            HleCallArgs::TaskQueueDispatch {
                queue: tq,
                max_items: 8,
            },
            &rec,
        )
        .unwrap();

        assert_eq!(
            HleDispatchTable::dispatch(
                &mut ctx,
                None,
                "xgameruntime.dll",
                "XAsyncGetStatus",
                HleCallArgs::AsyncQuery { async_id },
                &rec,
            )
            .unwrap()
            .value,
            HleCallValue::AsyncStatus(XAsyncStatus::Completed(0))
        );

        let HleCallValue::D3D12Device(d3d_dev) = HleDispatchTable::dispatch(
            &mut ctx,
            Some(&mut rhi),
            "d3d12.dll",
            "D3D12CreateDevice",
            HleCallArgs::None,
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected D3D12Device");
        };

        let HleCallValue::D3D12Queue(d3d_q) = HleDispatchTable::dispatch(
            &mut ctx,
            Some(&mut rhi),
            "d3d12.dll",
            "D3D12CreateCommandQueue",
            HleCallArgs::D3D12CreateQueue {
                device: d3d_dev,
                kind: CommandQueueKind::Direct,
                priority: 0,
                label: "main_direct".to_owned(),
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected D3D12Queue");
        };
        assert_eq!(rhi.created_queues.len(), 1);

        let HleCallValue::Fence(fence) = HleDispatchTable::dispatch(
            &mut ctx,
            Some(&mut rhi),
            "d3d12.dll",
            "D3D12CreateFence",
            HleCallArgs::D3D12CreateFence {
                device: d3d_dev,
                initial_value: 0,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected Fence");
        };

        HleDispatchTable::dispatch(
            &mut ctx,
            Some(&mut rhi),
            "d3d12.dll",
            "D3D12SignalFence",
            HleCallArgs::D3D12SignalFence {
                queue: d3d_q,
                fence,
                value: 1,
            },
            &rec,
        )
        .unwrap();

        let HleCallValue::DStorageFactory(ds_factory) = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "dstorage.dll",
            "DStorageGetFactory",
            HleCallArgs::None,
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected DStorageFactory");
        };

        let HleCallValue::DStorageQueue(ds_q) = HleDispatchTable::dispatch(
            &mut ctx,
            Some(&mut rhi),
            "dstorage.dll",
            "DStorageCreateQueue",
            HleCallArgs::DStorageCreateQueue {
                factory: ds_factory,
                source_type: DStorageSourceType::File,
                capacity: 64,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected DStorageQueue");
        };

        let HleCallValue::DStorageStatus(ds_status) = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "dstorage.dll",
            "DStorageQueryStatus",
            HleCallArgs::DStorageQueryQueue { queue: ds_q },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected DStorageStatus");
        };
        assert_eq!(ds_status.error_count, 0);
        assert!(ds_status.completion_fence.is_some());

        HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "xgameruntime.dll",
            "XMemFree",
            HleCallArgs::Free { addr: ptr },
            &rec,
        )
        .unwrap();
        assert_eq!(ctx.allocated_title_bytes(), 0);

        let stub = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "xgameruntime.dll",
            "XUserGetState",
            HleCallArgs::None,
            &rec,
        )
        .unwrap();
        assert_eq!(stub.disposition, HleCallDisposition::Stubbed);

        let snap = rec.snapshot(64);
        assert_eq!(snap.rows_lost, 0);
        assert_eq!(snap.hle.fault_count, 0);
        assert_eq!(snap.hle.error_count, 0);
        assert!(snap.hle.import_calls_handled >= 10);
        assert_eq!(snap.hle.import_calls_stubbed, 1);
    }

    #[test]
    fn classifies_and_dispatches_block4_gdk_middleware_modules() {
        for (dll, sym) in [
            (
                "XboxBvhBuilder.dll",
                "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXXZ",
            ),
            ("xg_xs.dll", "XGCreateTextureComputer"),
            ("xg_xs.dll", "XGSuggestSwizzleMode"),
            ("amd_fidelityfx_loader_xbox.dll", "ffxCreateContext"),
            ("amd_fidelityfx_loader_xbox.dll", "ffxDispatch"),
            ("AcpHal.dll", "ApuCreateHeap"),
            ("xapu.dll", "XApuConnect"),
            ("chad.dll", "XDspConnectWithMaximumStreamLimit"),
            ("Bink2Scarlett.dll", "BinkOpenWithOptions"),
        ] {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    }
                ),
                ImportResolution::HleImplemented,
                "expected HleImplemented for {dll}!{sym}"
            );
        }

        let rec = test_recorder();
        let mut ctx = HleRuntimeContext::new(HleRuntimeConfig::default()).unwrap();
        let mut rhi =
            SimulatedRhiDevice::vulkan_baseline("Mock Vulkan GPU", 8 * 1024 * 1024 * 1024);

        let HleCallValue::XgSwizzle(swizzle) = HleDispatchTable::dispatch(
            &mut ctx,
            Some(&mut rhi),
            "xg_xs.dll",
            "XGSuggestSwizzleMode",
            HleCallArgs::XgTexture(XgTextureDesc {
                dimension: XgTextureDimension::Tex2D,
                width: 32,
                height: 32,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: XgFormat::R8G8B8A8Unorm,
                allow_display: false,
                allow_render_target: false,
                allow_unordered_access: false,
            }),
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected XgSwizzle");
        };
        assert_eq!(swizzle, XgSwizzleMode::Standard4KB);

        let HleCallValue::FfxContext(ffx_ctx) = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "amd_fidelityfx_loader_xbox.dll",
            "ffxCreateContext",
            HleCallArgs::FfxCreate(FfxCreateContextDesc {
                effect: FfxEffectKind::Upscaler,
                max_render_width: 1920,
                max_render_height: 1080,
                max_upscale_width: 3840,
                max_upscale_height: 2160,
                hdr_input: true,
                inverted_depth: true,
            }),
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected FfxContext");
        };

        HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "amd_fidelityfx_loader_xbox.dll",
            "ffxDestroyContext",
            HleCallArgs::FfxDestroy(ffx_ctx),
            &rec,
        )
        .unwrap();

        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn classifies_and_dispatches_xinput_and_audio_mixer_hle_shims() {
        for (dll, sym) in [
            ("xinput1_4.dll", "XInputGetState"),
            ("xinput1_4.dll", "XInputSetState"),
            ("xinput9_1_0.dll", "XInputGetCapabilities"),
            ("gameinput.dll", "GameInputGetCurrentReading"),
            ("xaudio2_9.dll", "XAudio2Create"),
        ] {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    }
                ),
                ImportResolution::HleImplemented,
                "expected HleImplemented for {dll}!{sym}"
            );
        }

        let rec = test_recorder();
        let mut ctx = HleRuntimeContext::new(HleRuntimeConfig::default()).unwrap();
        ctx.input
            .push_input(
                0,
                XInputGamepad {
                    buttons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START,
                    left_trigger: 255,
                    right_trigger: 10,
                    thumb_lx: 20_000,
                    thumb_ly: 0,
                    thumb_rx: 0,
                    thumb_ry: 0,
                },
            )
            .expect("slot 0 connected");

        let st_out = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "xinput1_4.dll",
            "XInputGetState",
            HleCallArgs::XInputSlot {
                user_index: 0,
                flags: 0,
            },
            &rec,
        )
        .unwrap();
        let HleCallValue::XInputStateResult(Ok(st)) = st_out.value else {
            panic!("expected XInputStateResult(Ok)");
        };
        assert_eq!(st.gamepad.buttons, XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START);

        let vib_out = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "xinput1_4.dll",
            "XInputSetState",
            HleCallArgs::XInputSetState {
                user_index: 0,
                left_motor: 80_000,
                right_motor: 16_384,
            },
            &rec,
        )
        .unwrap();
        let HleCallValue::XInputVibrationResult(Ok(vib)) = vib_out.value else {
            panic!("expected XInputVibrationResult(Ok)");
        };
        assert_eq!(vib.left_motor_speed, u16::MAX);
        assert_eq!(vib.right_motor_speed, 16_384);

        let disconn = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "xinput1_4.dll",
            "XInputGetCapabilities",
            HleCallArgs::XInputSlot {
                user_index: 2,
                flags: 0,
            },
            &rec,
        )
        .unwrap();
        assert_eq!(
            disconn.value,
            HleCallValue::XInputCapabilitiesResult(Err(ERROR_DEVICE_NOT_CONNECTED))
        );

        ctx.audio_apu
            .mixer
            .submit_voice(MixerVoiceDesc {
                pcm: MixerVoicePcm::Mono(vec![0.5, -0.5, 0.25, -0.25]),
                gain: 1.0,
                pan: 0.0,
                looping: false,
            })
            .expect("submit voice");
        let mix = ctx.audio_apu.mixer.mix_frames(4, Some(&rec));
        assert_eq!(mix.frames_written, 4);
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn gameinput_ordinal_1_and_window_lifecycle_dispatch_cleanly() {
        // 1. GameInput.dll ordinal #1 -> GameInputCreate classification & runtime dispatch
        assert_eq!(
            classify_import("GameInput.dll", &ImportSymbol::ByOrdinal(1)),
            ImportResolution::HleImplemented
        );
        assert_eq!(
            resolve_ordinal_symbol("GameInput.dll", 1),
            Some("GameInputCreate")
        );
        assert_eq!(
            resolve_import_symbol_name("GameInput.dll", "#1"),
            "GameInputCreate"
        );
        assert_eq!(
            resolve_import_symbol_name("user32.dll", "GameInput.dll#1"),
            "GameInputCreate"
        );

        let rec = test_recorder();
        let ctx = std::sync::Arc::new(std::sync::Mutex::new(
            HleRuntimeContext::new(HleRuntimeConfig::default()).unwrap(),
        ));

        let gi_out = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "GameInput.dll",
            "#1",
            HleCallArgs::None,
            &rec,
        )
        .unwrap();
        assert_eq!(gi_out.disposition, HleCallDisposition::Handled);
        let HleCallValue::U64(gi_handle) = gi_out.value else {
            panic!("expected non-zero GameInput handle");
        };
        assert_ne!(gi_handle, 0);
        assert_eq!(ctx.lock().unwrap().input.game_input_instance_count(), 1);

        // 2. Window lifecycle shims via HleDispatchTable + SwapchainBridge resize bridging
        for sym in [
            "CreateWindowExA",
            "CreateWindowExW",
            "ShowWindow",
            "DestroyWindow",
            "PeekMessageA",
        ] {
            assert_eq!(
                classify_import(
                    "user32.dll",
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    }
                ),
                ImportResolution::HleImplemented,
                "expected HleImplemented for user32!{sym}"
            );
        }

        let bridge = std::sync::Arc::new(std::sync::Mutex::new(
            al_rhi::SwapchainBridge::new(
                al_rhi::SwapchainConfig {
                    width: 1280,
                    height: 720,
                    ..al_rhi::SwapchainConfig::default()
                },
                al_rhi::SwapchainCapabilities::default(),
                Some(&rec),
            )
            .unwrap(),
        ));
        ctx.lock()
            .unwrap()
            .window
            .attach_swapchain_bridge(std::sync::Arc::clone(&bridge));

        let win_out = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "user32.dll",
            "CreateWindowExA",
            HleCallArgs::CreateWindowEx(CreateWindowDesc {
                title: "AnotherLayer M4 Test".to_owned(),
                width: 1280,
                height: 720,
                ..CreateWindowDesc::default()
            }),
            &rec,
        )
        .unwrap();
        let HleCallValue::U64(hwnd) = win_out.value else {
            panic!("expected HWND");
        };
        assert_ne!(hwnd, 0);

        let show_out = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "user32.dll",
            "ShowWindow",
            HleCallArgs::ShowWindow {
                hwnd,
                cmd_show: SW_SHOW,
            },
            &rec,
        )
        .unwrap();
        assert_eq!(show_out.value, HleCallValue::Bool(false));

        HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "user32.dll",
            "ResizeWindow",
            HleCallArgs::ResizeWindow {
                hwnd,
                width: 2560,
                height: 1440,
            },
            &rec,
        )
        .unwrap();
        assert_eq!(bridge.lock().unwrap().dimensions(), (2560, 1440));

        let peek_out = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "user32.dll",
            "PeekMessageA",
            HleCallArgs::PeekMessage {
                hwnd,
                msg_filter_min: WM_CREATE,
                msg_filter_max: WM_CREATE,
                remove_flags: PM_REMOVE,
            },
            &rec,
        )
        .unwrap();
        let HleCallValue::WindowMessage(Some(msg)) = peek_out.value else {
            panic!("expected WM_CREATE message");
        };
        assert_eq!(msg.hwnd, hwnd);
        assert_eq!(msg.message, WM_CREATE);

        let destroy_out = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "user32.dll",
            "DestroyWindow",
            HleCallArgs::Handle(hwnd),
            &rec,
        )
        .unwrap();
        assert_eq!(destroy_out.value, HleCallValue::Bool(true));
        assert_eq!(ctx.lock().unwrap().window.active_window_count(), 0);
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn hle_dispatch_shared_timers_semaphores_and_sandboxed_storage() {
        use std::sync::{Arc, Mutex};
        use std::thread;
        use std::time::Duration;

        let rec = test_recorder();
        let ctx = Arc::new(Mutex::new(
            HleRuntimeContext::new(HleRuntimeConfig::default()).expect("ctx"),
        ));

        let sandbox =
            std::env::temp_dir().join(format!("al_hle_dispatch_storage_{}", std::process::id()));
        std::fs::create_dir_all(&sandbox).expect("create sandbox dir");
        ctx.lock()
            .unwrap()
            .sys_services
            .set_storage_root(&sandbox)
            .expect("set storage root");

        // 1) Timers via HleDispatchTable::dispatch_shared
        let freq = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "QueryPerformanceFrequency",
            HleCallArgs::None,
            &rec,
        )
        .unwrap();
        assert_eq!(freq.value, HleCallValue::U64(WIN32_QPC_FREQUENCY_HZ));

        let q0 = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "QueryPerformanceCounter",
            HleCallArgs::None,
            &rec,
        )
        .unwrap();
        let t0 = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "GetTickCount64",
            HleCallArgs::None,
            &rec,
        )
        .unwrap();
        thread::sleep(Duration::from_millis(12));
        let q1 = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "QueryPerformanceCounter",
            HleCallArgs::None,
            &rec,
        )
        .unwrap();
        let t1 = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "GetTickCount64",
            HleCallArgs::None,
            &rec,
        )
        .unwrap();
        if let (
            HleCallValue::U64(v0),
            HleCallValue::U64(v1),
            HleCallValue::U64(ms0),
            HleCallValue::U64(ms1),
        ) = (q0.value, q1.value, t0.value, t1.value)
        {
            assert!(v1 > v0);
            assert!(ms1 >= ms0 + 5);
        } else {
            panic!("expected U64 timer outputs");
        }

        // 2) Multi-thread CreateSemaphoreW / WaitForSingleObject / ReleaseSemaphore / CloseHandle
        let HleCallValue::U64(sem) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "CreateSemaphoreW",
            HleCallArgs::CreateSemaphore {
                initial_count: 0,
                maximum_count: 2,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected semaphore handle");
        };

        let ctx_worker = Arc::clone(&ctx);
        let rec_worker = rec.clone();
        let waiter = thread::spawn(move || {
            let out = HleDispatchTable::dispatch_shared(
                &ctx_worker,
                None,
                "KERNEL32.dll",
                "WaitForSingleObject",
                HleCallArgs::WaitSingle {
                    handle: sem,
                    timeout_ms: 2_000,
                },
                &rec_worker,
            )
            .unwrap();
            assert_eq!(out.value, HleCallValue::U32(WAIT_OBJECT_0));
        });

        thread::sleep(Duration::from_millis(10));
        let rel = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "ReleaseSemaphore",
            HleCallArgs::ReleaseSemaphore {
                handle: sem,
                release_count: 1,
            },
            &rec,
        )
        .unwrap();
        assert_eq!(rel.value, HleCallValue::I32(0));
        waiter.join().expect("waiter join");

        let closed = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "CloseHandle",
            HleCallArgs::Handle(sem),
            &rec,
        )
        .unwrap();
        assert_eq!(closed.value, HleCallValue::Bool(true));

        // 3) User ID + sandboxed persistent storage via dispatch_shared
        let HleCallValue::U64(uid) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "xgameruntime.dll",
            "XUserGetId",
            HleCallArgs::None,
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected user id");
        };
        assert_eq!(uid, DEFAULT_LOCAL_USER_ID);

        let HleCallValue::StorageProvider(prov) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "xgameruntime.dll",
            "XGameSaveInitializeProvider",
            HleCallArgs::StorageInitProvider {
                user_id: uid,
                scid: "scid-demo-01".to_owned(),
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected provider handle");
        };
        let HleCallValue::StorageContainer(cont) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "xgameruntime.dll",
            "XGameSaveCreateContainer",
            HleCallArgs::StorageCreateContainer {
                provider: prov,
                name: "slot-a".to_owned(),
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected container handle");
        };

        let bytes = b"al-storage-check".to_vec();
        let wr = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "xgameruntime.dll",
            "XGameSaveWriteBlobData",
            HleCallArgs::StorageWriteBlob {
                container: cont,
                blob_name: "state.dat".to_owned(),
                data: bytes.clone(),
            },
            &rec,
        )
        .unwrap();
        assert_eq!(wr.value, HleCallValue::U64(bytes.len() as u64));

        let rd = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "xgameruntime.dll",
            "XGameSaveReadBlobData",
            HleCallArgs::StorageReadBlob {
                container: cont,
                blob_name: "state.dat".to_owned(),
            },
            &rec,
        )
        .unwrap();
        assert_eq!(rd.value, HleCallValue::Bytes(bytes));

        // Traversal escape must error cleanly
        assert!(HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "xgameruntime.dll",
            "XGameSaveWriteBlobData",
            HleCallArgs::StorageWriteBlob {
                container: cont,
                blob_name: "../escape.dat".to_owned(),
                data: vec![1, 2, 3],
            },
            &rec,
        )
        .is_err());

        HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "xgameruntime.dll",
            "XGameSaveCloseContainer",
            HleCallArgs::StorageContainerHandle(cont),
            &rec,
        )
        .unwrap();
        HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "xgameruntime.dll",
            "XGameSaveCloseProvider",
            HleCallArgs::StorageProviderHandle(prov),
            &rec,
        )
        .unwrap();

        assert_eq!(rec.snapshot(32).rows_lost, 0);
        let _ = std::fs::remove_dir_all(&sandbox);
    }

    #[test]
    fn vmem_and_win64_heap_dispatch_enforces_wx() {
        let rec = test_recorder();
        let mut ctx = HleRuntime::new(HleRuntimeConfig::default()).expect("ctx");

        assert!(HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "kernel32.dll",
            "VirtualAlloc",
            HleCallArgs::VirtualAlloc {
                addr: 0,
                size: 4096,
                alloc_type: MEM_RESERVE | MEM_COMMIT,
                protect: PAGE_EXECUTE_READWRITE,
            },
            &rec,
        )
        .is_err());

        let HleCallValue::U64(va) = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "kernel32.dll",
            "VirtualAlloc",
            HleCallArgs::VirtualAlloc {
                addr: 0,
                size: 8192,
                alloc_type: MEM_RESERVE | MEM_COMMIT,
                protect: PAGE_READWRITE,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected VA");
        };

        let HleCallValue::U32(old_prot) = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "kernel32.dll",
            "VirtualProtect",
            HleCallArgs::VirtualProtect {
                addr: va,
                size: 4096,
                new_protect: PAGE_EXECUTE_READ,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected old_prot");
        };
        assert_eq!(old_prot, PAGE_READWRITE);

        let HleCallValue::MemoryBasicInfo(mbi) = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "kernel32.dll",
            "VirtualQuery",
            HleCallArgs::VirtualQuery { addr: va },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected MemoryBasicInfo");
        };
        assert_eq!(mbi.state, MEM_COMMIT);
        assert_eq!(mbi.protect, PAGE_EXECUTE_READ);

        HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "kernel32.dll",
            "VirtualFree",
            HleCallArgs::VirtualFree {
                addr: va,
                size: 0,
                free_type: MEM_RELEASE,
            },
            &rec,
        )
        .unwrap();

        let HleCallValue::U64(heap) = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "kernel32.dll",
            "HeapCreate",
            HleCallArgs::HeapCreate {
                options: 0,
                initial_size: 65_536,
                maximum_size: 0,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected heap handle");
        };
        let HleCallValue::U64(p) = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "kernel32.dll",
            "HeapAlloc",
            HleCallArgs::HeapAlloc {
                heap,
                flags: HEAP_ZERO_MEMORY,
                bytes: 256,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected heap ptr");
        };
        let HleCallValue::U64(p2) = HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "kernel32.dll",
            "HeapReAlloc",
            HleCallArgs::HeapReAlloc {
                heap,
                flags: HEAP_ZERO_MEMORY,
                ptr: p,
                bytes: 1024,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected realloc ptr");
        };
        HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "kernel32.dll",
            "HeapFree",
            HleCallArgs::HeapFree {
                heap,
                flags: 0,
                ptr: p2,
            },
            &rec,
        )
        .unwrap();
        HleDispatchTable::dispatch(
            &mut ctx,
            None,
            "kernel32.dll",
            "HeapDestroy",
            HleCallArgs::HeapDestroy { heap },
            &rec,
        )
        .unwrap();
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn hle_dispatch_shared_srw_condvar_and_vmem_wait_on_address() {
        let rec = test_recorder();
        let ctx = std::sync::Arc::new(std::sync::Mutex::new(
            HleRuntimeContext::new(HleRuntimeConfig::default()).unwrap(),
        ));
        let addr = {
            let g = ctx.lock().unwrap();
            let p = g
                .vmem
                .virtual_alloc(None, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
                .unwrap();
            g.vmem.write_guest_bytes(p, &10u32.to_le_bytes()).unwrap();
            p
        };

        assert_eq!(
            classify_import(
                "API-MS-WIN-CORE-SYNCH-L1-2-0.dll",
                &ImportSymbol::ByName {
                    hint: 0,
                    name: "WaitOnAddress".to_owned(),
                },
            ),
            ImportResolution::HleImplemented
        );
        assert_eq!(
            classify_import(
                "kernel32.dll",
                &ImportSymbol::ByName {
                    hint: 0,
                    name: "SleepConditionVariableSRW".to_owned(),
                },
            ),
            ImportResolution::HleImplemented
        );

        let srw_addr = addr + 64;
        let cv_addr = addr + 128;

        HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "kernel32.dll",
            "InitializeSRWLock",
            HleCallArgs::SrwLock(srw_addr),
            &rec,
        )
        .unwrap();
        HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "kernel32.dll",
            "InitializeConditionVariable",
            HleCallArgs::ConditionVariable(cv_addr),
            &rec,
        )
        .unwrap();

        // AcquireSRWLockShared -> SleepConditionVariableSRW timeout -> ReleaseSRWLockShared
        HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "kernel32.dll",
            "AcquireSRWLockShared",
            HleCallArgs::SrwLock(srw_addr),
            &rec,
        )
        .unwrap();
        let timed_out = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "kernel32.dll",
            "SleepConditionVariableSRW",
            HleCallArgs::SleepConditionVariableSrw {
                cv_addr,
                lock_addr: srw_addr,
                timeout_ms: 5,
                flags: CONDITION_VARIABLE_LOCKMODE_SHARED,
            },
            &rec,
        )
        .unwrap();
        assert_eq!(timed_out.value, HleCallValue::Bool(false));
        HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "kernel32.dll",
            "ReleaseSRWLockShared",
            HleCallArgs::SrwLock(srw_addr),
            &rec,
        )
        .unwrap();

        // Concurrent WaitOnAddress over GuestVmemManager + WakeByAddressSingle
        let ctx_w = std::sync::Arc::clone(&ctx);
        let rec_w = rec.clone();
        let waiter = std::thread::spawn(move || {
            HleDispatchTable::dispatch_shared(
                &ctx_w,
                None,
                "API-MS-WIN-CORE-SYNCH-L1-2-0.dll",
                "WaitOnAddress",
                HleCallArgs::WaitOnAddress {
                    addr,
                    compare_bytes: 10u32.to_le_bytes().to_vec(),
                    timeout_ms: 2_000,
                },
                &rec_w,
            )
            .unwrap()
        });
        std::thread::sleep(std::time::Duration::from_millis(10));
        {
            let g = ctx.lock().unwrap();
            g.vmem
                .write_guest_bytes(addr, &20u32.to_le_bytes())
                .unwrap();
        }
        HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "API-MS-WIN-CORE-SYNCH-L1-2-0.dll",
            "WakeByAddressSingle",
            HleCallArgs::Address(addr),
            &rec,
        )
        .unwrap();
        assert_eq!(waiter.join().unwrap().value, HleCallValue::Bool(true));
        assert_eq!(rec.snapshot(64).rows_lost, 0);
    }

    #[test]
    fn hle_dispatch_shared_iocp_overlapped_read_cancel_and_close() {
        use al_core::sha256_hex;
        use al_loader::ImportSymbol;

        let rec = test_recorder();
        let temp_dir = std::env::temp_dir().join(format!(
            "al_hle_dispatch_iocp_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&temp_dir).unwrap();
        let payload: Vec<u8> = (0u32..4096)
            .map(|i| ((i.wrapping_mul(29) ^ (i >> 3)) & 0xff) as u8)
            .collect();
        let expected_sha = sha256_hex(&payload[128..128 + 1024]);
        std::fs::write(temp_dir.join("stream.bin"), &payload).unwrap();

        let ctx = std::sync::Arc::new(std::sync::Mutex::new(
            HleRuntimeContext::new(HleRuntimeConfig::default()).unwrap(),
        ));
        ctx.lock().unwrap().vfs.mount_root("G:", &temp_dir).unwrap();

        for sym in [
            "CreateIoCompletionPort",
            "ReadFileOverlapped",
            "GetQueuedCompletionStatus",
            "CancelIoEx",
            "GetOverlappedResult",
        ] {
            assert_eq!(
                classify_import(
                    "KERNEL32.dll",
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                ),
                ImportResolution::HleImplemented,
                "symbol {sym} should resolve to HleImplemented"
            );
        }

        let HleCallValue::VfsHandle(file_h) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "CreateFileW",
            HleCallArgs::CreateFile {
                path: "G:\\stream.bin".to_owned(),
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected VfsHandle");
        };

        let HleCallValue::IoCompletionPort(port) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "CreateIoCompletionPort",
            HleCallArgs::CreateIoCompletionPort {
                file_handle: Some(file_h),
                existing_port: None,
                completion_key: 0x4C59_5231,
                concurrent_threads: 4,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected IoCompletionPort");
        };

        let HleCallValue::OverlappedRequest(req) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "ReadFileOverlapped",
            HleCallArgs::ReadFileOverlapped {
                handle: file_h,
                offset: 128,
                max_bytes: 1024,
                overlapped_ptr: 0x2000_1000,
                event_handle: None,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected OverlappedRequest");
        };

        let HleCallValue::QueuedCompletion(Some(pkt)) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "GetQueuedCompletionStatus",
            HleCallArgs::GetQueuedCompletionStatus {
                port,
                timeout_ms: 5_000,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected completion packet");
        };
        assert_eq!(pkt.completion_key, 0x4C59_5231);
        assert_eq!(pkt.overlapped_ptr, 0x2000_1000);
        assert_eq!(pkt.bytes_transferred, 1024);

        let HleCallValue::OverlappedResult(res) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "GetOverlappedResult",
            HleCallArgs::GetOverlappedResult {
                request_id: req,
                wait: true,
                timeout_ms: 1_000,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected OverlappedResult");
        };
        assert_eq!(res.bytes_transferred, 1024);
        assert_eq!(sha256_hex(&res.data), expected_sha);

        let HleCallValue::U32(cancelled) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "CancelIoEx",
            HleCallArgs::CancelIoEx {
                handle: file_h,
                overlapped_ptr: None,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected u32 cancel count");
        };
        assert_eq!(cancelled, 0);

        let closed = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "CloseHandle",
            HleCallArgs::Handle(file_h.0),
            &rec,
        )
        .unwrap();
        assert_eq!(closed.value, HleCallValue::Bool(true));

        let aio = ctx.lock().unwrap().async_io_handle();
        assert_eq!(aio.open_port_count(), 1);
        assert_eq!(aio.active_request_count(), 0);
        // CloseHandle on the VFS handle automatically reaped retained requests (zero leaks).
        assert_eq!(aio.retained_request_count(), 0);
        assert!(aio.close_port(port, &rec));
        assert_eq!(aio.open_port_count(), 0);
        assert_eq!(rec.snapshot(64).rows_lost, 0);
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn hle_dispatch_shared_fls_and_waitable_timer() {
        use std::sync::{Arc, Mutex};
        let rec = test_recorder();
        let ctx = Arc::new(Mutex::new(
            HleRuntimeContext::new(HleRuntimeConfig::default()).unwrap(),
        ));

        let HleCallValue::U32(fls_slot) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "FlsAlloc",
            HleCallArgs::None,
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected u32 fls slot");
        };
        assert_ne!(fls_slot, FLS_OUT_OF_INDEXES);

        let set_ok = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "FlsSetValue",
            HleCallArgs::FlsSet {
                slot: fls_slot,
                value: 0xDEAD_BEEF_1234,
            },
            &rec,
        )
        .unwrap();
        assert_eq!(set_ok.value, HleCallValue::Bool(true));

        let get_val = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "FlsGetValue",
            HleCallArgs::FlsSlot(fls_slot),
            &rec,
        )
        .unwrap();
        assert_eq!(get_val.value, HleCallValue::U64(0xDEAD_BEEF_1234));

        let free_ok = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "FlsFree",
            HleCallArgs::FlsSlot(fls_slot),
            &rec,
        )
        .unwrap();
        assert_eq!(free_ok.value, HleCallValue::Bool(true));

        let HleCallValue::U64(timer_h) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "CreateWaitableTimerExW",
            HleCallArgs::CreateWaitableTimer {
                flags: CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected u64 timer handle");
        };

        let set_timer = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "SetWaitableTimer",
            HleCallArgs::SetWaitableTimer {
                handle: timer_h,
                due_time_100ns: -50_000, // 5 ms relative
                period_ms: 0,
            },
            &rec,
        )
        .unwrap();
        assert_eq!(set_timer.value, HleCallValue::Bool(true));

        let wait_res = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "WaitForSingleObject",
            HleCallArgs::WaitSingle {
                handle: timer_h,
                timeout_ms: 2_000,
            },
            &rec,
        )
        .unwrap();
        assert_eq!(wait_res.value, HleCallValue::U32(WAIT_OBJECT_0));

        let cancel_res = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "CancelWaitableTimer",
            HleCallArgs::Handle(timer_h),
            &rec,
        )
        .unwrap();
        assert_eq!(cancel_res.value, HleCallValue::Bool(true));

        let close_res = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "CloseHandle",
            HleCallArgs::Handle(timer_h),
            &rec,
        )
        .unwrap();
        assert_eq!(close_res.value, HleCallValue::Bool(true));
        assert_eq!(rec.snapshot(64).rows_lost, 0);
    }

    #[test]
    fn hle_dispatch_shared_veh_and_guard_page_recovery() {
        let rec = test_recorder();
        let ctx = std::sync::Arc::new(std::sync::Mutex::new(
            HleRuntimeContext::new(HleRuntimeConfig::default()).unwrap(),
        ));

        let HleCallValue::U64(h_first) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "AddVectoredExceptionHandler",
            HleCallArgs::AddVectoredExceptionHandler {
                first: 1,
                handler_addr: 0x0001_4000_2000,
                default_disposition: EXCEPTION_CONTINUE_EXECUTION,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected VEH handle");
        };

        let raised = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "RaiseException",
            HleCallArgs::RaiseException {
                code: EXCEPTION_BREAKPOINT,
                flags: 0,
                args: vec![0xAA, 0xBB],
            },
            &rec,
        )
        .unwrap();
        assert_eq!(
            raised.value,
            HleCallValue::I32(EXCEPTION_CONTINUE_EXECUTION)
        );

        let removed = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "RemoveVectoredExceptionHandler",
            HleCallArgs::RemoveVectoredExceptionHandler { handle: h_first },
            &rec,
        )
        .unwrap();
        assert_eq!(removed.value, HleCallValue::U32(1));

        let raised_after = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "KERNEL32.dll",
            "RaiseException",
            HleCallArgs::RaiseException {
                code: EXCEPTION_BREAKPOINT,
                flags: 0,
                args: Vec::new(),
            },
            &rec,
        )
        .unwrap();
        assert_eq!(
            raised_after.value,
            HleCallValue::I32(EXCEPTION_CONTINUE_SEARCH)
        );
        assert_eq!(rec.snapshot(64).rows_lost, 0);
    }

    #[test]
    fn hle_dispatch_shared_offline_winsock_sandbox_loopback_and_host_unreach() {
        for sym in [
            "WSAStartup",
            "WSACleanup",
            "socket",
            "closesocket",
            "bind",
            "connect",
            "getaddrinfo",
        ] {
            assert_eq!(
                classify_import(
                    "ws2_32.dll",
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned()
                    }
                ),
                ImportResolution::HleImplemented
            );
        }

        let rec = test_recorder();
        let ctx = std::sync::Arc::new(std::sync::Mutex::new(
            HleRuntimeContext::new(HleRuntimeConfig::default()).unwrap(),
        ));

        let startup = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "ws2_32.dll",
            "WSAStartup",
            HleCallArgs::WsaStartup {
                requested_version: WINSOCK_VERSION_2_2,
            },
            &rec,
        )
        .unwrap();
        assert!(matches!(startup.value, HleCallValue::WsaData(Ok(_))));

        let HleCallValue::U64(sock) = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "ws2_32.dll",
            "socket",
            HleCallArgs::SocketCreate {
                af: AF_INET,
                sock_type: SOCK_STREAM,
                protocol: IPPROTO_TCP,
            },
            &rec,
        )
        .unwrap()
        .value
        else {
            panic!("expected synthetic socket handle");
        };
        assert_ne!(sock, INVALID_SOCKET);

        let bind_loopback = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "ws2_32.dll",
            "bind",
            HleCallArgs::SocketAddr {
                sock,
                addr: SandboxSockAddr::ipv4([127, 0, 0, 1], 27015),
            },
            &rec,
        )
        .unwrap();
        assert_eq!(bind_loopback.value, HleCallValue::I32(WSA_SUCCESS));

        let connect_ext = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "ws2_32.dll",
            "connect",
            HleCallArgs::SocketAddr {
                sock,
                addr: SandboxSockAddr::ipv4([8, 8, 8, 8], 443),
            },
            &rec,
        )
        .unwrap();
        assert_eq!(connect_ext.value, HleCallValue::I32(SOCKET_ERROR));

        let last_err = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "ws2_32.dll",
            "WSAGetLastError",
            HleCallArgs::None,
            &rec,
        )
        .unwrap();
        assert_eq!(last_err.value, HleCallValue::I32(WSAEHOSTUNREACH));

        let gai_ext = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "ws2_32.dll",
            "getaddrinfo",
            HleCallArgs::GetAddrInfo {
                node: Some("example.com".to_owned()),
                service: Some("443".to_owned()),
                af_hint: AF_UNSPEC,
                sock_type_hint: SOCK_STREAM,
            },
            &rec,
        )
        .unwrap();
        assert_eq!(
            gai_ext.value,
            HleCallValue::AddrInfoList(Err(WSAEHOSTUNREACH))
        );

        let gai_local = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "ws2_32.dll",
            "getaddrinfo",
            HleCallArgs::GetAddrInfo {
                node: Some("localhost".to_owned()),
                service: Some("27015".to_owned()),
                af_hint: AF_INET,
                sock_type_hint: SOCK_STREAM,
            },
            &rec,
        )
        .unwrap();
        assert!(matches!(
            gai_local.value,
            HleCallValue::AddrInfoList(Ok(ref list)) if list.len() == 1
        ));

        let closed = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "ws2_32.dll",
            "closesocket",
            HleCallArgs::Handle(sock),
            &rec,
        )
        .unwrap();
        assert_eq!(closed.value, HleCallValue::I32(WSA_SUCCESS));

        let cleanup = HleDispatchTable::dispatch_shared(
            &ctx,
            None,
            "ws2_32.dll",
            "WSACleanup",
            HleCallArgs::None,
            &rec,
        )
        .unwrap();
        assert_eq!(cleanup.value, HleCallValue::I32(WSA_SUCCESS));
        assert_eq!(rec.snapshot(64).rows_lost, 0);
    }

    #[test]
    fn dispatch_covers_full_win64_boot_surface() {
        use std::sync::{Arc, Mutex};
        let rec = test_recorder();
        let temp_dir = std::env::temp_dir().join("al_hle_win64_boot_surface_test");
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(temp_dir.join("assets")).unwrap();
        std::fs::write(temp_dir.join("assets/sample_asset.bin"), b"boot-data-01").unwrap();

        let ctx = HleRuntimeContext::new(HleRuntimeConfig::default()).unwrap();
        ctx.vfs.mount_root("T:\\", &temp_dir).unwrap();
        ctx.dynamic_loader
            .register_guest_image("boot.exe", 0x0000_0001_4100_0000, "T:\\boot.exe");
        ctx.sys_services.register_unwind_table(
            0x0000_0001_4100_0000,
            0x1_0000,
            vec![al_loader::RuntimeFunction {
                begin_rva: 0x1000,
                end_rva: 0x1060,
                unwind_info_rva: 0x2000,
            }],
        );
        let shared = Arc::new(Mutex::new(ctx));

        // 1. Dynamic loader + API-Set + ordinal lookup
        let h_guest = HleDispatchTable::dispatch_shared(
            &shared,
            None,
            "kernel32.dll",
            "GetModuleHandleW",
            HleCallArgs::ModuleName { name: None },
            &rec,
        )
        .unwrap();
        assert_eq!(
            h_guest.value,
            HleCallValue::ModuleResult(Ok(0x0000_0001_4100_0000))
        );

        let h_api = HleDispatchTable::dispatch_shared(
            &shared,
            None,
            "api-ms-win-core-libraryloader-l1-2-0.dll",
            "LoadLibraryW",
            HleCallArgs::ModuleName {
                name: Some("api-ms-win-core-sysinfo-l1-2-0.dll".to_owned()),
            },
            &rec,
        )
        .unwrap();
        let HleCallValue::ModuleResult(Ok(hmod_k32)) = h_api.value else {
            panic!("LoadLibraryW should succeed");
        };

        let proc_res = HleDispatchTable::dispatch_shared(
            &shared,
            None,
            "kernel32.dll",
            "GetProcAddress",
            HleCallArgs::GetProcAddress {
                hmodule: hmod_k32,
                name: Some("GetSystemInfo".to_owned()),
                ordinal: None,
            },
            &rec,
        )
        .unwrap();
        assert!(matches!(proc_res.value, HleCallValue::ModuleResult(Ok(addr)) if addr != 0));

        let fname = HleDispatchTable::dispatch_shared(
            &shared,
            None,
            "kernel32.dll",
            "GetModuleFileNameW",
            HleCallArgs::ModuleHandle(None),
            &rec,
        )
        .unwrap();
        assert_eq!(
            fname.value,
            HleCallValue::ModulePathResult(Ok("T:\\boot.exe".to_owned()))
        );

        // 2. System topology + QPC + FILETIME + CmdLine + Env + FlushInstructionCache
        let sys_info = HleDispatchTable::dispatch_shared(
            &shared,
            None,
            "kernel32.dll",
            "GetSystemInfo",
            HleCallArgs::None,
            &rec,
        )
        .unwrap();
        assert!(matches!(sys_info.value, HleCallValue::SystemInfo(s) if s.page_size == 4096));

        let topo = HleDispatchTable::dispatch_shared(
            &shared,
            None,
            "kernel32.dll",
            "GetLogicalProcessorInformationEx",
            HleCallArgs::ProcessorTopologyRelation(LogicalProcessorRelation::ProcessorCore),
            &rec,
        )
        .unwrap();
        assert!(
            matches!(topo.value, HleCallValue::LogicalProcessorInfo(t) if t.logical_processors >= 1)
        );

        let env = HleDispatchTable::dispatch_shared(
            &shared,
            None,
            "kernel32.dll",
            "GetEnvironmentVariableW",
            HleCallArgs::EnvVarName {
                name: "PROCESSOR_ARCHITECTURE".to_owned(),
            },
            &rec,
        )
        .unwrap();
        assert_eq!(
            env.value,
            HleCallValue::OptionalString(Some("AMD64".to_owned()))
        );

        let ft = HleDispatchTable::dispatch_shared(
            &shared,
            None,
            "kernel32.dll",
            "GetSystemTimeAsFileTime",
            HleCallArgs::None,
            &rec,
        )
        .unwrap();
        assert!(matches!(ft.value, HleCallValue::U64(v) if v > 116_000_000_000_000_000));

        // 3. Jailed FindFirstFileW + GetFileAttributesExW
        let first = HleDispatchTable::dispatch_shared(
            &shared,
            None,
            "kernel32.dll",
            "FindFirstFileW",
            HleCallArgs::PathQuery {
                path: "T:\\assets\\*.bin".to_owned(),
            },
            &rec,
        )
        .unwrap();
        let HleCallValue::FindFirstResult(Some((h_find, entry))) = first.value else {
            panic!("FindFirstFileW should locate sample_asset.bin");
        };
        assert_eq!(entry.file_name, "sample_asset.bin");
        assert_eq!(entry.file_size, 12);
        let _ = HleDispatchTable::dispatch_shared(
            &shared,
            None,
            "kernel32.dll",
            "FindClose",
            HleCallArgs::FindHandle(h_find),
            &rec,
        )
        .unwrap();

        let attr = HleDispatchTable::dispatch_shared(
            &shared,
            None,
            "kernel32.dll",
            "GetFileAttributesExW",
            HleCallArgs::PathQuery {
                path: "T:\\assets\\sample_asset.bin".to_owned(),
            },
            &rec,
        )
        .unwrap();
        assert!(matches!(attr.value, HleCallValue::FileAttributes(a) if a.file_size == 12));

        // 4. CSPRNG (BCryptGenRandom), .pdata unwind (RtlLookupFunctionEntry), XAudio2Create
        let rng = HleDispatchTable::dispatch_shared(
            &shared,
            None,
            "bcrypt.dll",
            "BCryptGenRandom",
            HleCallArgs::RandomBytesLen(16),
            &rec,
        )
        .unwrap();
        assert!(
            matches!(rng.value, HleCallValue::Bytes(ref b) if b.len() == 16 && b.iter().any(|&x| x != 0))
        );

        let rf = HleDispatchTable::dispatch_shared(
            &shared,
            None,
            "ntdll.dll",
            "RtlLookupFunctionEntry",
            HleCallArgs::LookupFunctionEntry {
                control_pc: 0x0000_0001_4100_1020,
            },
            &rec,
        )
        .unwrap();
        assert!(
            matches!(rf.value, HleCallValue::RuntimeFunctionEntry(Some((_, f))) if f.begin_rva == 0x1000)
        );

        let xa = HleDispatchTable::dispatch_shared(
            &shared,
            None,
            "xaudio2_9.dll",
            "XAudio2Create",
            HleCallArgs::None,
            &rec,
        )
        .unwrap();
        assert!(matches!(xa.value, HleCallValue::U64(h) if h > 0));

        // Keep `audit_imports` happy against zero-unsupported synthetic API-Set symbols
        let _ = classify_import(
            "api-ms-win-core-sysinfo-l1-2-0.dll",
            &ImportSymbol::ByName {
                hint: 0,
                name: "GetLogicalProcessorInformationEx".to_owned(),
            },
        );
        let _ = rec.snapshot(64).rows_lost;
        let _ = std::fs::remove_dir_all(&temp_dir);
        assert_eq!(rec.snapshot(64).rows_lost, 0);
    }
}
