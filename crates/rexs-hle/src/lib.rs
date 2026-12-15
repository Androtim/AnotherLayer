//! From-scratch Win64 API-Set & Xbox GDK High-Level Emulation (HLE) resolver,
//! stateful runtime dispatch shims, RHI bootstrap bridge, and import coverage auditor.

pub mod audio_apu;
pub mod bvh_builder;
pub mod fidelityfx;
pub mod resolver;
pub mod runtime;
pub mod threading;
pub mod vfs;
pub mod video_bridge;
pub mod xg_layout;

pub use audio_apu::{
    AcpHalHandle, AcpShapeContextPool, ApuAllocation, AudioApuRuntime, XApuCommand,
    XApuConnectionHandle, XApuResult, XDspConnectionHandle,
};
pub use bvh_builder::{
    compute_prebuild_sizes, BvhAccelKind, BvhBatchedBuildDesc, BvhBuildFlags, BvhBuilderHandle,
    BvhBuilderRuntime, BvhCopyMode, BvhPrebuildInfo, BvhPrebuildInputs,
};
pub use fidelityfx::{
    FfxContextHandle, FfxCreateContextDesc, FfxDispatchDesc, FfxEffectKind, FfxQueryRequest,
    FfxQueryResult, FfxRuntime, FfxUpscaleQualityMode,
};
pub use resolver::{
    audit_imports, classify_import, DllImportAudit, ImportAuditReport, ImportResolution,
};
pub use runtime::{
    D3D12CommandQueueHandle, D3D12DeviceHandle, DStorageFactoryHandle, DStorageQueueHandle,
    DStorageQueueStatus, DStorageSourceType, DxgiFactoryHandle, HleCallArgs, HleCallOutcome,
    HleCallValue, HleDispatchTable, HleRuntimeConfig, HleRuntimeContext, SimulatedRhiDevice,
    XAsyncBlockId, XAsyncStatus, XMemAllocation, XMemTitleMemoryStatus, XSystemDeviceType,
    XSystemRuntimeInfo, XTaskQueueHandle,
};
pub use threading::{
    AsyncWorkerPool, ThreadingRuntime, INFINITE, TLS_OUT_OF_INDEXES, WAIT_FAILED, WAIT_OBJECT_0,
    WAIT_TIMEOUT,
};
pub use vfs::{SeekOrigin, VfsHandle, VfsMount, VfsRouter};
pub use video_bridge::{
    BinkFrameBuffersInfo, BinkHandle, BinkOpenOptions, BinkPlatformInfo, BinkSessionSnapshot,
    VideoBridgeRuntime,
};
pub use xg_layout::{
    compute_texture_layout, XgComputerHandle, XgFormat, XgLayoutRuntime, XgMipLevelLayout,
    XgSwizzleMode, XgTextureDesc, XgTextureDimension, XgTextureLayout, XG_ROW_PITCH_ALIGNMENT,
    XG_STANDARD_TILE_BYTES,
};

#[cfg(test)]
mod tests {
    use super::*;
    use rexs_core::{
        FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind,
    };
    use rexs_loader::{ImportDescriptorEntry, ImportSymbol, Pe64Image};
    use rexs_rhi::CommandQueueKind;

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "hle-unit",
            "ReXS",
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
            coff: rexs_loader::CoffHeader {
                machine: rexs_loader::IMAGE_FILE_MACHINE_AMD64,
                number_of_sections: 0,
                time_date_stamp: 0,
                pointer_to_symbol_table: 0,
                number_of_symbols: 0,
                size_of_optional_header: 240,
                characteristics: 0,
            },
            optional: rexs_loader::OptionalHeader64 {
                magic: rexs_loader::IMAGE_NT_OPTIONAL_HDR64_MAGIC,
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
}
