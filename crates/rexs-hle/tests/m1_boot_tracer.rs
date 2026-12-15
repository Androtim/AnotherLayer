//! End-to-End M1 Tracer Bullet Integration Test:
//! Synthetic PE64 -> `rexs-loader` (parse + map + relocs + static TLS + eager `.pdata` AMD-ISA scan/rewrite, 0 unhandled `#UD`)
//! -> `rexs-hle` import resolution & boot shim dispatch (`XSystem`, `XMem`, `XTaskQueue`/`XAsync`, `DXGI`/`D3D12`, `DStorage`)
//! -> `rexs-rhi` simulated device/queue initialization
//! -> lossless `FlightRecorder` verification (`rows_lost == 0`).

use rexs_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use rexs_hle::{
    audit_imports, DStorageSourceType, HleCallArgs, HleCallValue, HleDispatchTable,
    HleRuntimeConfig, HleRuntimeContext, SimulatedRhiDevice, XAsyncStatus, XSystemDeviceType,
};
use rexs_loader::{
    run_m1_loader_pipeline, IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_EXCEPTION,
    IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
};
use rexs_rhi::CommandQueueKind;

fn put_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

/// Builds a deterministic synthetic PE32+ image containing:
/// - `.text`: AMD-ISA instructions (`clzero`, `extrq`, `insertq`, `monitorx`, `mwaitx`) + reloc slots + `0xCC` relay slack
/// - `.rdata`: Multi-DLL Import Table (`api-ms-win-core-*`, `api-ms-win-crt-*`, `xgameruntime.dll`, `dxgi.dll`, `d3d12.dll`, `dstorage.dll`, `USER32.dll`) + `IMAGE_TLS_DIRECTORY64`
/// - `.pdata`: 2 `RUNTIME_FUNCTION` descriptors
/// - `.reloc`: `DIR64` + `HIGHLOW` relocations
fn build_synthetic_m1_boot_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0x1000];

    put_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    let e_lfanew = 0x80usize;
    put_u32(&mut img, 0x3C, e_lfanew as u32);
    put_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

    let coff_off = e_lfanew + 4;
    put_u16(&mut img, coff_off, IMAGE_FILE_MACHINE_AMD64);
    put_u16(&mut img, coff_off + 2, 4);
    put_u16(&mut img, coff_off + 16, 240);
    put_u16(&mut img, coff_off + 18, 0x0022);

    let opt_off = coff_off + 20;
    put_u16(&mut img, opt_off, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    img[opt_off + 2] = 14;
    put_u32(&mut img, opt_off + 4, 0x200);
    put_u32(&mut img, opt_off + 16, 0x1000);
    put_u64(&mut img, opt_off + 24, 0x0000_0001_4000_0000);
    put_u32(&mut img, opt_off + 32, 0x1000);
    put_u32(&mut img, opt_off + 36, 0x200);
    put_u32(&mut img, opt_off + 56, 0x5000);
    put_u32(&mut img, opt_off + 60, 0x400);
    put_u16(&mut img, opt_off + 68, 3);
    put_u32(&mut img, opt_off + 108, 16);

    let dir_base = opt_off + 112;
    // Import directory at VA 0x2000 (5 descriptors + null terminator = 120 bytes)
    put_u32(
        &mut img,
        dir_base + IMAGE_DIRECTORY_ENTRY_IMPORT * 8,
        0x2000,
    );
    put_u32(
        &mut img,
        dir_base + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4,
        120,
    );
    put_u32(
        &mut img,
        dir_base + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8,
        0x3000,
    );
    put_u32(
        &mut img,
        dir_base + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4,
        24,
    );
    put_u32(
        &mut img,
        dir_base + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8,
        0x4000,
    );
    put_u32(
        &mut img,
        dir_base + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4,
        16,
    );
    put_u32(&mut img, dir_base + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x2400);
    put_u32(&mut img, dir_base + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);

    let sec_base = opt_off + 240;
    let sections = [
        (
            *b".text\0\0\0",
            0x180u32,
            0x1000u32,
            0x200u32,
            0x400u32,
            0x6000_0020u32,
        ),
        (*b".rdata\0\0", 0x600, 0x2000, 0x600, 0x600, 0x4000_0040),
        (*b".pdata\0\0", 0x018, 0x3000, 0x200, 0xC00, 0x4000_0040),
        (*b".reloc\0\0", 0x010, 0x4000, 0x200, 0xE00, 0x4200_0040),
    ];
    for (i, (name, vsize, va, rsize, ptr, chars)) in sections.iter().enumerate() {
        let off = sec_base + i * 40;
        img[off..off + 8].copy_from_slice(name);
        put_u32(&mut img, off + 8, *vsize);
        put_u32(&mut img, off + 12, *va);
        put_u32(&mut img, off + 16, *rsize);
        put_u32(&mut img, off + 20, *ptr);
        put_u32(&mut img, off + 36, *chars);
    }

    // .text (raw 0x400, VA 0x1000)
    img[0x400..0x4C0].fill(0xCC);
    let fn0 = [
        0x48, 0x89, 0xC8, // mov rax, rcx
        0x0F, 0x01, 0xFC, // clzero
        0x66, 0x0F, 0x78, 0xC0, 0x08, 0x04, // extrq xmm0, 8, 4
        0x66, 0x0F, 0x79, 0xC1, // extrq xmm0, xmm1
        0xF2, 0x0F, 0x78, 0xD3, 0x0C, 0x10, // insertq xmm2, xmm3, 12, 16
        0xF2, 0x0F, 0x79, 0xD4, // insertq xmm2, xmm4
        0xC3, // ret
    ];
    img[0x400..0x400 + fn0.len()].copy_from_slice(&fn0);
    put_u64(&mut img, 0x440, 0x0000_0001_4000_2000);
    put_u32(&mut img, 0x450, 0x4000_2010);
    let fn1 = [0x0F, 0x01, 0xFA, 0x0F, 0x01, 0xFB, 0xC3];
    img[0x460..0x460 + fn1.len()].copy_from_slice(&fn1);

    // .rdata (raw 0x600..0xC00, VA 0x2000..0x2600)
    // Helper to populate import descriptors sequentially inside .rdata
    let dlls: [(&str, &[&str]); 5] = [
        (
            "api-ms-win-core-heap-l1-1-0.dll",
            &["GetProcessHeap", "HeapAlloc"],
        ),
        (
            "xgameruntime.dll",
            &[
                "XSystemGetDeviceType",
                "XMemAlloc",
                "XTaskQueueCreate",
                "XAsyncBegin",
                "XUserGetState",
            ],
        ),
        ("dxgi.dll", &["CreateDXGIFactory2"]),
        ("d3d12.dll", &["D3D12CreateDevice"]),
        ("dstorage.dll", &["DStorageGetFactory"]),
    ];

    let mut thunk_cursor = 0x680usize; // raw offset (VA 0x2080)
    let mut str_cursor = 0x800usize; // raw offset (VA 0x2200)
    for (idx, (dll, syms)) in dlls.iter().enumerate() {
        let desc_off = 0x600 + idx * 20;
        let ilt_raw = thunk_cursor;
        let ilt_rva = (ilt_raw - 0x600 + 0x2000) as u32;

        let dll_name_raw = str_cursor;
        let dll_name_rva = (dll_name_raw - 0x600 + 0x2000) as u32;
        img[str_cursor..str_cursor + dll.len()].copy_from_slice(dll.as_bytes());
        str_cursor += dll.len() + 1;

        for (s_i, sym) in syms.iter().enumerate() {
            let hint_name_raw = str_cursor;
            let hint_name_rva = (hint_name_raw - 0x600 + 0x2000) as u64;
            put_u16(&mut img, hint_name_raw, (s_i + 1) as u16);
            img[hint_name_raw + 2..hint_name_raw + 2 + sym.len()].copy_from_slice(sym.as_bytes());
            str_cursor += 2 + sym.len() + 1;
            if str_cursor % 2 != 0 {
                str_cursor += 1;
            }
            put_u64(&mut img, thunk_cursor, hint_name_rva);
            thunk_cursor += 8;
        }
        put_u64(&mut img, thunk_cursor, 0);
        thunk_cursor += 8;

        put_u32(&mut img, desc_off, ilt_rva);
        put_u32(&mut img, desc_off + 12, dll_name_rva);
        put_u32(&mut img, desc_off + 16, ilt_rva);
    }

    // IMAGE_TLS_DIRECTORY64 at VA 0x2400 (raw 0xA00)
    put_u64(&mut img, 0xA00, 0x0000_0001_4000_2450);
    put_u64(&mut img, 0xA08, 0x0000_0001_4000_2460);
    put_u64(&mut img, 0xA10, 0x0000_0001_4000_2440);
    put_u64(&mut img, 0xA18, 0x0000_0001_4000_2470);
    put_u32(&mut img, 0xA20, 64);
    put_u32(&mut img, 0xA24, 0x0050_0000);
    img[0xA50..0xA60].copy_from_slice(b"REXS_TLS_INIT\0\0\0");
    put_u64(&mut img, 0xA70, 0x0000_0001_4000_1010);
    put_u64(&mut img, 0xA78, 0);

    // .pdata at raw 0xC00 (VA 0x3000)
    put_u32(&mut img, 0xC00, 0x1000);
    put_u32(&mut img, 0xC04, 0x101B);
    put_u32(&mut img, 0xC08, 0x24A0);
    put_u32(&mut img, 0xC0C, 0x1060);
    put_u32(&mut img, 0xC10, 0x1067);
    put_u32(&mut img, 0xC14, 0x24B0);

    // .reloc at raw 0xE00 (VA 0x4000)
    put_u32(&mut img, 0xE00, 0x1000);
    put_u32(&mut img, 0xE04, 16);
    put_u16(&mut img, 0xE08, (10u16 << 12) | 0x040);
    put_u16(&mut img, 0xE0A, (3u16 << 12) | 0x050);

    img
}

#[test]
fn m1_end_to_end_boot_tracer_reaches_rhi_device_and_queue_losslessly() {
    let pe_bytes = build_synthetic_m1_boot_pe64();
    let mut rec = FlightRecorder::new(ProvenanceMetadata::new(
        "m1-boot-tracer",
        "ReXS",
        "m1-g4-tracer",
        HostCpuFeatures {
            sse4_2: true,
            avx: true,
            avx2: true,
            xsave: true,
            sse4a_supported: false,
            clzero_supported: false,
        },
        false,
        RunKind::SyntheticUnitHarness,
    ));

    // Stage 1: rexs-loader (PE64 map + relocs + static TLS + eager .pdata AMD-ISA rewrite)
    let (pe, _mapped, loader_audit) = run_m1_loader_pipeline(
        &pe_bytes,
        Some(0x0000_0001_4010_0000),
        Some(0x1100),
        Some(&rec),
    )
    .expect("M1 loader pipeline succeeds");
    assert_eq!(loader_audit.pdata_scan.runtime_functions.len(), 2);
    assert_eq!(
        loader_audit.isa_rewrite_plan.rewritten_inline_or_trampoline,
        7
    );

    // Stage 2: rexs-hle import coverage audit
    let import_audit = audit_imports(&pe, &mut rec);
    assert_eq!(import_audit.dll_count, 5);
    assert_eq!(import_audit.total_imports, 10);
    assert_eq!(import_audit.native_forward, 2);
    assert_eq!(import_audit.hle_implemented, 7);
    assert_eq!(import_audit.hle_stubbed, 1);
    assert_eq!(import_audit.unsupported, 0);

    // Stage 3: rexs-hle runtime dispatch reaching rexs-rhi device & command queue creation
    let mut ctx = HleRuntimeContext::new(HleRuntimeConfig::default()).expect("HLE context");
    let mut rhi =
        SimulatedRhiDevice::vulkan_baseline("Mock Vulkan 1.3 Adapter", 8 * 1024 * 1024 * 1024);

    assert_eq!(
        HleDispatchTable::dispatch(
            &mut ctx,
            Some(&mut rhi),
            "xgameruntime.dll",
            "XSystemGetDeviceType",
            HleCallArgs::None,
            &rec,
        )
        .unwrap()
        .value,
        HleCallValue::DeviceType(XSystemDeviceType::XboxScarlettAnaconda)
    );

    let HleCallValue::U64(title_buf) = HleDispatchTable::dispatch(
        &mut ctx,
        Some(&mut rhi),
        "xgameruntime.dll",
        "XMemAlloc",
        HleCallArgs::Alloc {
            size: 1024 * 1024,
            alignment: 65_536,
            tag: 0x10,
        },
        &rec,
    )
    .unwrap()
    .value
    else {
        panic!("XMemAlloc must return pointer");
    };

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
        panic!("XTaskQueueCreate must return handle");
    };

    let HleCallValue::AsyncId(async_id) = HleDispatchTable::dispatch(
        &mut ctx,
        None,
        "xgameruntime.dll",
        "XAsyncBegin",
        HleCallArgs::AsyncBegin {
            queue: tq,
            label: "boot_device".to_owned(),
            payload: vec![0x01, 0x00, 0x00, 0x00],
        },
        &rec,
    )
    .unwrap()
    .value
    else {
        panic!("XAsyncBegin must return id");
    };

    let HleCallValue::DxgiFactory(_) = HleDispatchTable::dispatch(
        &mut ctx,
        Some(&mut rhi),
        "dxgi.dll",
        "CreateDXGIFactory2",
        HleCallArgs::None,
        &rec,
    )
    .unwrap()
    .value
    else {
        panic!("CreateDXGIFactory2 must return factory");
    };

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
        panic!("D3D12CreateDevice must return device");
    };

    let HleCallValue::D3D12Queue(direct_q) = HleDispatchTable::dispatch(
        &mut ctx,
        Some(&mut rhi),
        "d3d12.dll",
        "D3D12CreateCommandQueue",
        HleCallArgs::D3D12CreateQueue {
            device: d3d_dev,
            kind: CommandQueueKind::Direct,
            priority: 0,
            label: "boot_direct_queue".to_owned(),
        },
        &rec,
    )
    .unwrap()
    .value
    else {
        panic!("D3D12CreateCommandQueue must return queue");
    };

    let HleCallValue::Fence(boot_fence) = HleDispatchTable::dispatch(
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
        panic!("D3D12CreateFence must return fence");
    };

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
        panic!("DStorageGetFactory must return factory");
    };

    HleDispatchTable::dispatch(
        &mut ctx,
        Some(&mut rhi),
        "dstorage.dll",
        "DStorageCreateQueue",
        HleCallArgs::DStorageCreateQueue {
            factory: ds_factory,
            source_type: DStorageSourceType::File,
            capacity: 128,
        },
        &rec,
    )
    .unwrap();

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

    HleDispatchTable::dispatch(
        &mut ctx,
        Some(&mut rhi),
        "d3d12.dll",
        "D3D12SignalFence",
        HleCallArgs::D3D12SignalFence {
            queue: direct_q,
            fence: boot_fence,
            value: 1,
        },
        &rec,
    )
    .unwrap();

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

    HleDispatchTable::dispatch(
        &mut ctx,
        None,
        "xgameruntime.dll",
        "XMemFree",
        HleCallArgs::Free { addr: title_buf },
        &rec,
    )
    .unwrap();

    // Stage 4: Verify RHI bridge + lossless FlightRecorder invariants
    assert_eq!(rhi.created_queues.len(), 1);
    assert_eq!(rhi.created_queues[0].kind, CommandQueueKind::Direct);
    assert_eq!(rhi.signaled_fences, vec![(boot_fence, 1)]);

    let snap = rec.snapshot(64);
    assert_eq!(snap.rows_lost, 0);
    assert!(snap.is_lossless());
    assert_eq!(snap.loader.ud_traps_unhandled, 0);
    assert_eq!(snap.loader.amd_isa_rewritten_total, 7);
    assert_eq!(snap.hle.fault_count, 0);
    assert_eq!(snap.hle.error_count, 0);
    assert_eq!(snap.hle.import_calls_unhandled, 0);
    assert!(snap.hle.import_calls_handled >= 20);
    assert_eq!(snap.hle.import_calls_stubbed, 2); // 1 from audit + 1 from dispatch

    let jsonl = rec.to_jsonl();
    assert_eq!(jsonl.lines().count(), snap.event_count as usize);
    let summary = snap.to_summary_json();
    assert!(summary.contains("\"rows_lost\": 0"));
    assert!(summary.contains("\"d3d12.dll!D3D12CreateDevice\""));
    assert!(summary.contains("\"d3d12.dll!D3D12CreateCommandQueue\""));
}
