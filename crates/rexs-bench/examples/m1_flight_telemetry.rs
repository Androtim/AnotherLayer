//! Generates `progress/traces/m1-loader-isa-telemetry.json` from a deterministic
//! synthetic M1 harness exercising `rexs-loader` (M1-G2 reloc + static TLS,
//! M1-G3 `.pdata` AMD-ISA rewriter), `rexs-hle` (M1-G4 import coverage audit &
//! Win64/GDK HLE boot dispatch reaching `rexs-rhi` device/queue init),
//! `rexs-rhi` (`AdaptiveVramController` + `GraphicsDevice`), and `rexs-core`
//! (`FlightRecorder` across all 5 lossless telemetry domains).

use rexs_bench::export_flight_bundle;
use rexs_core::{
    FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind,
    TelemetryMemoryClass,
};
use rexs_hle::{
    audit_imports, DStorageSourceType, HleCallArgs, HleCallValue, HleDispatchTable,
    HleRuntimeConfig, HleRuntimeContext, SimulatedRhiDevice,
};
use rexs_loader::{
    run_m1_loader_pipeline, IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_EXCEPTION,
    IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
};
use rexs_rhi::{
    AdaptiveBudgetConfig, AdaptiveVramController, CommandQueueKind, MemoryBudgetSnapshot,
};
use std::env;
use std::fs;
use std::path::PathBuf;

fn put_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn build_synthetic_m1_pe64() -> Vec<u8> {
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

    let mut thunk_cursor = 0x680usize;
    let mut str_cursor = 0x800usize;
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

    put_u64(&mut img, 0xA00, 0x0000_0001_4000_2450);
    put_u64(&mut img, 0xA08, 0x0000_0001_4000_2460);
    put_u64(&mut img, 0xA10, 0x0000_0001_4000_2440);
    put_u64(&mut img, 0xA18, 0x0000_0001_4000_2470);
    put_u32(&mut img, 0xA20, 64);
    put_u32(&mut img, 0xA24, 0x0050_0000);
    img[0xA50..0xA60].copy_from_slice(b"REXS_TLS_INIT\0\0\0");
    put_u64(&mut img, 0xA70, 0x0000_0001_4000_1010);
    put_u64(&mut img, 0xA78, 0);

    put_u32(&mut img, 0xC00, 0x1000);
    put_u32(&mut img, 0xC04, 0x101B);
    put_u32(&mut img, 0xC08, 0x24A0);
    put_u32(&mut img, 0xC0C, 0x1060);
    put_u32(&mut img, 0xC10, 0x1067);
    put_u32(&mut img, 0xC14, 0x24B0);

    put_u32(&mut img, 0xE00, 0x1000);
    put_u32(&mut img, 0xE04, 16);
    put_u16(&mut img, 0xE08, (10u16 << 12) | 0x040);
    put_u16(&mut img, 0xE0A, (3u16 << 12) | 0x050);

    img
}

pub fn generate_m1_flight_recorder() -> FlightRecorder {
    let provenance = ProvenanceMetadata::new(
        "m1-loader-isa-telemetry",
        "ReXS",
        "m1-g4-synthetic",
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
    );
    let mut rec = FlightRecorder::new(provenance);

    let pe_bytes = build_synthetic_m1_pe64();
    let (pe, _mapped, _audit) = run_m1_loader_pipeline(
        &pe_bytes,
        Some(0x0000_0001_4010_0000),
        Some(0x1100),
        Some(&rec),
    )
    .expect("synthetic M1 loader pipeline succeeds");

    // Audit PE64 imports & exercise M1-G4 Win64/GDK HLE boot dispatch -> RHI device/queue init
    let _import_audit = audit_imports(&pe, &mut rec);
    let mut hle_ctx = HleRuntimeContext::new(HleRuntimeConfig::default()).expect("HLE context");
    let mut rhi_dev =
        SimulatedRhiDevice::vulkan_baseline("Mock Vulkan 1.3 Adapter", 7680 * 1024 * 1024);

    let _ = HleDispatchTable::dispatch(
        &mut hle_ctx,
        Some(&mut rhi_dev),
        "xgameruntime.dll",
        "XSystemGetDeviceType",
        HleCallArgs::None,
        &rec,
    )
    .expect("XSystemGetDeviceType");

    let HleCallValue::TaskQueue(tq) = HleDispatchTable::dispatch(
        &mut hle_ctx,
        None,
        "xgameruntime.dll",
        "XTaskQueueCreate",
        HleCallArgs::None,
        &rec,
    )
    .expect("XTaskQueueCreate")
    .value
    else {
        panic!("expected TaskQueue");
    };

    let _ = HleDispatchTable::dispatch(
        &mut hle_ctx,
        None,
        "xgameruntime.dll",
        "XAsyncBegin",
        HleCallArgs::AsyncBegin {
            queue: tq,
            label: "m1_boot".to_owned(),
            payload: vec![1, 0, 0, 0],
        },
        &rec,
    )
    .expect("XAsyncBegin");

    let _ = HleDispatchTable::dispatch(
        &mut hle_ctx,
        Some(&mut rhi_dev),
        "dxgi.dll",
        "CreateDXGIFactory2",
        HleCallArgs::None,
        &rec,
    )
    .expect("CreateDXGIFactory2");

    let HleCallValue::D3D12Device(d3d_dev) = HleDispatchTable::dispatch(
        &mut hle_ctx,
        Some(&mut rhi_dev),
        "d3d12.dll",
        "D3D12CreateDevice",
        HleCallArgs::None,
        &rec,
    )
    .expect("D3D12CreateDevice")
    .value
    else {
        panic!("expected D3D12Device");
    };

    let HleCallValue::D3D12Queue(direct_q) = HleDispatchTable::dispatch(
        &mut hle_ctx,
        Some(&mut rhi_dev),
        "d3d12.dll",
        "D3D12CreateCommandQueue",
        HleCallArgs::D3D12CreateQueue {
            device: d3d_dev,
            kind: CommandQueueKind::Direct,
            priority: 0,
            label: "m1_direct_queue".to_owned(),
        },
        &rec,
    )
    .expect("D3D12CreateCommandQueue")
    .value
    else {
        panic!("expected D3D12Queue");
    };

    let HleCallValue::Fence(fence) = HleDispatchTable::dispatch(
        &mut hle_ctx,
        Some(&mut rhi_dev),
        "d3d12.dll",
        "D3D12CreateFence",
        HleCallArgs::D3D12CreateFence {
            device: d3d_dev,
            initial_value: 0,
        },
        &rec,
    )
    .expect("D3D12CreateFence")
    .value
    else {
        panic!("expected Fence");
    };

    let HleCallValue::DStorageFactory(ds_factory) = HleDispatchTable::dispatch(
        &mut hle_ctx,
        None,
        "dstorage.dll",
        "DStorageGetFactory",
        HleCallArgs::None,
        &rec,
    )
    .expect("DStorageGetFactory")
    .value
    else {
        panic!("expected DStorageFactory");
    };

    let _ = HleDispatchTable::dispatch(
        &mut hle_ctx,
        Some(&mut rhi_dev),
        "dstorage.dll",
        "DStorageCreateQueue",
        HleCallArgs::DStorageCreateQueue {
            factory: ds_factory,
            source_type: DStorageSourceType::File,
            capacity: 64,
        },
        &rec,
    )
    .expect("DStorageCreateQueue");

    let _ = HleDispatchTable::dispatch(
        &mut hle_ctx,
        None,
        "xgameruntime.dll",
        "XTaskQueueDispatch",
        HleCallArgs::TaskQueueDispatch {
            queue: tq,
            max_items: 8,
        },
        &rec,
    )
    .expect("XTaskQueueDispatch");

    let _ = HleDispatchTable::dispatch(
        &mut hle_ctx,
        Some(&mut rhi_dev),
        "d3d12.dll",
        "D3D12SignalFence",
        HleCallArgs::D3D12SignalFence {
            queue: direct_q,
            fence,
            value: 1,
        },
        &rec,
    )
    .expect("D3D12SignalFence");

    // Populate 5-class Memory & DMA synthetic harness telemetry
    let mib = 1024 * 1024u64;
    rec.record_memory_alloc(TelemetryMemoryClass::DeviceLocal, 3350 * mib);
    rec.record_memory_alloc(TelemetryMemoryClass::Upload, 128 * mib);
    rec.record_memory_alloc(TelemetryMemoryClass::Readback, 4 * mib);
    rec.record_memory_alloc(TelemetryMemoryClass::HostMappedDynamic, 64 * mib);
    rec.record_memory_alloc(TelemetryMemoryClass::TransientAliased, 192 * mib);
    rec.record_memory_free(TelemetryMemoryClass::Upload, 64 * mib);
    rec.record_memory_free(TelemetryMemoryClass::TransientAliased, 96 * mib);
    rec.record_dma_transfer(512 * mib, 4 * mib, false);
    rec.record_pool_reuse(256, 256 * 61_440, 84, 6);

    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config");
    let budget_bytes = 7680 * mib;
    let usage_bytes = 5450 * mib;
    let act = ctrl
        .update(&MemoryBudgetSnapshot {
            used_bytes: usage_bytes,
            budget_bytes,
            external_process_bytes: 0,
            timestamp_ns: 1,
        })
        .expect("valid snapshot");
    rec.record_vram_budget_sample(
        budget_bytes,
        usage_bytes,
        f64::from(act.throttle_factor),
        f64::from(act.reported_budget_clamp_ratio),
    );

    // Populate synthetic RHI frame-pacing samples (explicitly non-render synthetic steps)
    for tick in 0..120u64 {
        let step_ms = 8.20 + ((tick as f64) * 0.45).sin() * 0.15;
        rec.record_frame_sample(step_ms, 1_150, 6_450, 4, 0);
    }
    rec.record_pso_activity(12, 108, 12);
    rec.record_swapchain_resize(3840, 2160);

    // Record additional Win64 HLE calls
    for _ in 0..12 {
        rec.record_hle_call("KERNEL32.dll", "VirtualAlloc", HleCallDisposition::Handled);
    }
    rec.record_hle_call("KERNEL32.dll", "TlsAlloc", HleCallDisposition::Handled);
    for _ in 0..120 {
        rec.record_hle_call(
            "KERNEL32.dll",
            "QueryPerformanceCounter",
            HleCallDisposition::Handled,
        );
    }
    rec.record_hle_call(
        "USER32.dll",
        "SetProcessDPIAware",
        HleCallDisposition::Stubbed,
    );
    rec.record_visual_hash("synthetic_m1_gate", 0, "0x9e3779b97f4a7c15");

    rec
}

#[allow(dead_code)]
fn main() {
    let out_path = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("progress/traces/m1-loader-isa-telemetry.json"));

    let rec = generate_m1_flight_recorder();
    let bundle = export_flight_bundle(&rec, 24).expect("valid flight recorder bundle");

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create trace directory");
    }
    fs::write(&out_path, &bundle.summary_json).expect("write M1 telemetry trace JSON");
    println!(
        "Generated {} (events={}, rows_lost={})",
        out_path.display(),
        bundle.event_count,
        bundle.rows_lost
    );
}
