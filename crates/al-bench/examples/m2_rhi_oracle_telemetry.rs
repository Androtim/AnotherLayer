//! Generates `progress/traces/m2-rhi-oracle-telemetry.json` from a deterministic
//! synthetic M2 Part 1 harness exercising:
//! - 2-level `64 KiB` GPU VA page table (`GpuVaPageTable`, cross-L1 + `HostMappedDynamic` dirty flush)
//! - `4 KiB` small-texture pool (`>75%` alignment savings), fence-gated placed-resource reuse,
//!   closed-loop `AdaptiveVramController` pressure trim/recovery, and capped DMA readbacks
//! - `ReferenceRhiDevice` deterministic `64x64 RGBA8` draw oracles (`oracle_clear_color`,
//!   `oracle_gradient_triangle`, `oracle_textured_quad`) wired into `FlightRecorder` (`rows_lost == 0`).

use al_bench::export_flight_bundle;
use al_core::{
    ErrorKind, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind, TelemetryMemoryClass,
};
use al_rhi::{
    run_all_m2_oracles, AdaptiveBudgetConfig, AdaptiveVramController, AllocatorConfig,
    GpuResourceAllocator, GpuVaPageTable, MemoryBudgetSnapshot, OracleFrameOutput, PageFlags,
    ReferenceRhiDevice, GPU_PAGE_SIZE, STANDARD_TEXTURE_PLACEMENT_BYTES,
};
use std::env;
use std::fs;
use std::path::PathBuf;

/// Summary metrics produced by the M2 Part 1 end-to-end synthetic harness.
#[derive(Debug, Clone)]
pub struct M2OracleHarnessReport {
    pub oracle_outputs: Vec<OracleFrameOutput>,
    pub pool_savings_pct: f64,
    pub small_tex_saved_bytes: u64,
    pub small_tex_hits: u64,
    pub placed_reuse_hits: u64,
    pub readback_cap_hits: u64,
}

#[must_use]
pub fn generate_m2_flight_recorder() -> (FlightRecorder, M2OracleHarnessReport) {
    let provenance = ProvenanceMetadata::new(
        "m2-rhi-oracle-telemetry",
        "AnotherLayer",
        "m2-part1-synthetic",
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

    // 1. Exercise 2-level 64 KiB GPU VA page table (cross-L1 boundary + HostMappedDynamic dirty flush).
    let mut va_table = GpuVaPageTable::new();
    let cross_l1_va = 0x0000_7FF0_FFFF_0000u64;
    va_table
        .map_range(
            cross_l1_va,
            2 * GPU_PAGE_SIZE,
            101,
            TelemetryMemoryClass::DeviceLocal,
            0,
            PageFlags::DEVICE_LOCAL,
            Some(&rec),
        )
        .expect("cross-L1 DeviceLocal mapping");
    let _ = va_table
        .translate_or_fault(cross_l1_va + GPU_PAGE_SIZE + 0x40, Some(&rec))
        .expect("O(1) translate across L1 boundary");

    let host_va = 0x0000_2000_0000_0000u64;
    va_table
        .map_range(
            host_va,
            3 * GPU_PAGE_SIZE,
            102,
            TelemetryMemoryClass::HostMappedDynamic,
            0,
            PageFlags::NONE,
            Some(&rec),
        )
        .expect("HostMappedDynamic mapping");
    va_table.mark_dirty(host_va).expect("mark page 0 dirty");
    va_table
        .mark_dirty(host_va + GPU_PAGE_SIZE)
        .expect("mark page 1 dirty");
    let spans = va_table.flush_dirty_pages(Some(&rec));
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].page_count, 2);

    // 2. Exercise 4 KiB small-texture pool, fence-gated reuse, adaptive pressure, & readback cap.
    let mut alloc = GpuResourceAllocator::new(AllocatorConfig {
        reuse_cache_ceiling_bytes: 8 * 1024 * 1024,
        per_frame_readback_cap_bytes: 512 * 1024,
        ..AllocatorConfig::default()
    });
    let mut baseline_placed_bytes = 0u64;
    let mut small_ids = Vec::with_capacity(100);
    for i in 0..100u64 {
        let req = ((i % 4) + 1) * 4096;
        baseline_placed_bytes += STANDARD_TEXTURE_PLACEMENT_BYTES;
        let tex = alloc
            .alloc_small_texture(req, Some(&rec))
            .expect("small texture pool alloc");
        small_ids.push(tex.id);
    }
    let small_tex_saved_bytes = alloc.small_pool().saved_alignment_bytes();
    let small_tex_hits = alloc.small_pool().hits();
    let pool_savings_pct = (small_tex_saved_bytes as f64 / baseline_placed_bytes as f64) * 100.0;

    // Fence-gated placed-resource reuse + adaptive trim/recovery.
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig {
        ema_alpha: 0.5,
        hysteresis_dwell_frames: 4,
        ..AdaptiveBudgetConfig::default()
    })
    .expect("adaptive config");
    let budget_bytes = 8 * 1024 * 1024 * 1024u64;
    let snap = |ratio: f64| MemoryBudgetSnapshot {
        used_bytes: ((budget_bytes as f64) * ratio) as u64,
        budget_bytes,
        external_process_bytes: 0,
        timestamp_ns: 1,
    };
    alloc
        .update_adaptive_budget(&mut ctrl, &snap(0.55), Some(&rec))
        .expect("nominal budget");

    let p1 = alloc
        .alloc_placed(
            TelemetryMemoryClass::TransientAliased,
            512 * 1024,
            GPU_PAGE_SIZE,
            Some(&rec),
        )
        .expect("placed alloc 1");
    alloc
        .release_placed(p1.id, 1, Some(&rec))
        .expect("retire placed 1");
    alloc.advance_fence_epoch(1, Some(&rec));
    let p2 = alloc
        .alloc_placed(
            TelemetryMemoryClass::TransientAliased,
            512 * 1024,
            GPU_PAGE_SIZE,
            Some(&rec),
        )
        .expect("reused placed alloc 2");
    assert!(p2.reused);

    // Directional DMA upload & capped readback enforcement.
    let upload = alloc
        .alloc_upload_buffer(512 * 1024, Some(&rec))
        .expect("upload buffer");
    let readback = alloc
        .alloc_readback_buffer(512 * 1024, Some(&rec))
        .expect("readback buffer");
    alloc
        .submit_dma_upload(&upload, &p2, 256 * 1024, Some(&rec))
        .expect("DMA upload");
    alloc
        .submit_readback(&p2, &readback, 384 * 1024, Some(&rec))
        .expect("bounded readback");
    let cap_err = alloc
        .submit_readback(&p2, &readback, 256 * 1024, Some(&rec))
        .expect_err("excess readback hits per-frame cap");
    assert_eq!(cap_err.kind(), ErrorKind::BudgetExhausted);

    // Trigger adaptive pressure trim and recovery back to nominal.
    alloc
        .release_placed(p2.id, 2, Some(&rec))
        .expect("retire placed 2");
    alloc.advance_fence_epoch(2, Some(&rec));
    for _ in 0..6 {
        alloc
            .update_adaptive_budget(&mut ctrl, &snap(0.95), Some(&rec))
            .expect("pressure spike");
    }
    for _ in 0..16 {
        alloc
            .update_adaptive_budget(&mut ctrl, &snap(0.58), Some(&rec))
            .expect("pressure recovery");
    }

    // 3. Execute all 3 deterministic M2 reference draw oracles (64x64 RGBA8).
    let mut rhi_dev = ReferenceRhiDevice::new_reference_oracle(
        "AnotherLayer Reference Software Oracle",
        budget_bytes,
    );
    let oracle_outputs =
        run_all_m2_oracles(&mut rhi_dev, Some(&rec)).expect("M2 draw oracles succeed");

    // Verify independent determinism by running a fresh second device and comparing digests.
    let mut rhi_check = ReferenceRhiDevice::new_reference_oracle(
        "AnotherLayer Reference Software Oracle",
        budget_bytes,
    );
    let check_outputs =
        run_all_m2_oracles(&mut rhi_check, None).expect("M2 determinism cross-check succeeds");
    for (a, b) in oracle_outputs.iter().zip(check_outputs.iter()) {
        assert_eq!(a.fnv1a_64, b.fnv1a_64);
        assert_eq!(a.sha256_hex, b.sha256_hex);
    }

    for id in small_ids {
        alloc
            .free_small_texture(id, Some(&rec))
            .expect("free small texture");
    }
    alloc
        .free_dma_buffer(upload.id, Some(&rec))
        .expect("free upload");
    alloc
        .free_dma_buffer(readback.id, Some(&rec))
        .expect("free readback");

    let report = M2OracleHarnessReport {
        oracle_outputs,
        pool_savings_pct,
        small_tex_saved_bytes,
        small_tex_hits,
        placed_reuse_hits: alloc.placed_reuse_hits(),
        readback_cap_hits: alloc.readback_cap_hits(),
    };
    (rec, report)
}

#[allow(dead_code)]
fn main() {
    let out_path = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("progress/traces/m2-rhi-oracle-telemetry.json"));

    let (rec, report) = generate_m2_flight_recorder();
    let bundle = export_flight_bundle(&rec, 32).expect("valid flight recorder bundle");

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create trace directory");
    }
    fs::write(&out_path, &bundle.summary_json).expect("write M2 telemetry trace JSON");

    println!(
        "Generated {} (events={}, rows_lost={}, pool_savings={:.2}%, small_hits={}, reuse_hits={}, readback_cap_hits={})",
        out_path.display(),
        bundle.event_count,
        bundle.rows_lost,
        report.pool_savings_pct,
        report.small_tex_hits,
        report.placed_reuse_hits,
        report.readback_cap_hits,
    );
    for o in &report.oracle_outputs {
        println!(
            "  oracle[{}] {} -> fnv1a={} sha256={}",
            o.frame_index, o.scene, o.fnv1a_64_hex, o.sha256_hex
        );
    }
}
