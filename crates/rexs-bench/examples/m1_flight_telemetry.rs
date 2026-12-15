//! Generates `progress/traces/m1-loader-isa-telemetry.json` from a deterministic
//! synthetic M1 harness exercising `rexs-loader` (M1-G2 reloc + static TLS,
//! M1-G3 `.pdata` AMD-ISA rewriter), `rexs-rhi` (`AdaptiveVramController`), and
//! `rexs-core` (`FlightRecorder` across all 5 lossless telemetry domains).

use rexs_bench::export_flight_bundle;
use rexs_core::{
    FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind,
    TelemetryMemoryClass,
};
use rexs_loader::{
    run_m1_loader_pipeline, IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_EXCEPTION,
    IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
};
use rexs_rhi::{AdaptiveBudgetConfig, AdaptiveVramController, MemoryBudgetSnapshot};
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
    let mut img = vec![0u8; 0xC00];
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
        40,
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
    put_u32(&mut img, dir_base + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x2100);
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
        (*b".rdata\0\0", 0x200, 0x2000, 0x200, 0x600, 0x4000_0040),
        (*b".pdata\0\0", 0x018, 0x3000, 0x200, 0x800, 0x4000_0040),
        (*b".reloc\0\0", 0x010, 0x4000, 0x200, 0xA00, 0x4200_0040),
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

    put_u32(&mut img, 0x600, 0x2040);
    put_u32(&mut img, 0x600 + 12, 0x2060);
    put_u32(&mut img, 0x600 + 16, 0x2070);
    put_u64(&mut img, 0x640, 0x2080);
    img[0x660..0x66D].copy_from_slice(b"KERNEL32.dll\0");
    put_u16(&mut img, 0x680, 1);
    img[0x682..0x68A].copy_from_slice(b"TlsAlloc");

    put_u64(&mut img, 0x700, 0x0000_0001_4000_2150);
    put_u64(&mut img, 0x708, 0x0000_0001_4000_2160);
    put_u64(&mut img, 0x710, 0x0000_0001_4000_2140);
    put_u64(&mut img, 0x718, 0x0000_0001_4000_2170);
    put_u32(&mut img, 0x720, 64);
    put_u32(&mut img, 0x724, 0x0050_0000);
    img[0x750..0x760].copy_from_slice(b"REXS_TLS_INIT\0\0\0");
    put_u64(&mut img, 0x770, 0x0000_0001_4000_1010);
    put_u64(&mut img, 0x778, 0x0000_0001_4000_1020);

    put_u32(&mut img, 0x800, 0x1000);
    put_u32(&mut img, 0x804, 0x101B);
    put_u32(&mut img, 0x808, 0x21A0);
    put_u32(&mut img, 0x80C, 0x1060);
    put_u32(&mut img, 0x810, 0x1067);
    put_u32(&mut img, 0x814, 0x21B0);

    put_u32(&mut img, 0xA00, 0x1000);
    put_u32(&mut img, 0xA04, 16);
    put_u16(&mut img, 0xA08, (10u16 << 12) | 0x040);
    put_u16(&mut img, 0xA0A, (3u16 << 12) | 0x050);

    img
}

pub fn generate_m1_flight_recorder() -> FlightRecorder {
    let provenance = ProvenanceMetadata::new(
        "m1-loader-isa-telemetry",
        "ReXS",
        "m1-g2-g3-synthetic",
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
    let rec = FlightRecorder::new(provenance);

    let pe_bytes = build_synthetic_m1_pe64();
    let _ = run_m1_loader_pipeline(
        &pe_bytes,
        Some(0x0000_0001_4010_0000),
        Some(0x1100),
        Some(&rec),
    )
    .expect("synthetic M1 loader pipeline succeeds");

    // Populate 5-class Memory & DMA synthetic harness telemetry
    let mib = 1024 * 1024u64;
    rec.record_memory_alloc(TelemetryMemoryClass::DeviceLocal, 3350 * mib);
    rec.record_memory_alloc(TelemetryMemoryClass::Upload, 128 * mib);
    rec.record_memory_alloc(TelemetryMemoryClass::Readback, 4 * mib);
    rec.record_memory_alloc(TelemetryMemoryClass::HostMappedDynamic, 64 * mib);
    rec.record_memory_alloc(TelemetryMemoryClass::TransientAliased, 192 * mib);
    rec.record_memory_free(TelemetryMemoryClass::Upload, 64 * mib);
    rec.record_memory_free(TelemetryMemoryClass::TransientAliased, 96 * mib);
    rec.record_dma_transfer(512 * mib, 4 * mib, 1 == 0);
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

    // Populate minimal Win64 HLE & health telemetry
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
