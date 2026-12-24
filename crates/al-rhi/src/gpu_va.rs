//! From-scratch 2-level 64 KiB GPU Virtual Address (GPU VA) page table over a sparse 48-bit VA space.
//!
//! - L1 root directory (`65,536` slots, bits `[47:32]`, `4 GiB` per L1 slot)
//! - Lazily allocated L2 leaf tables (`65,536` x `64 KiB` pages, bits `[31:16]`)
//! - Strict O(1) page translation (`translate(gpu_va)`)
//! - Dirty-page tracking strictly for `HostMappedDynamic` / host-shared pages
//!   (`DeviceLocal` pages are never shadowed in RAM)
//! - Lossless `FlightRecorder` telemetry counters and spans (`rows_lost == 0`)

// Spec: https://microsoft.github.io/DirectX-Specs/d3d/D3D12TiledResources.html (64 KiB GPU VA page/tile granularity)
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_buffer_device_address.html

use al_core::{AlError, FlightRecorder, TelemetryMemoryClass};
use std::collections::BTreeSet;
use std::time::Instant;

/// Bit width of the sparse GPU virtual address space (`48`-bit canonical GPU VA).
pub const GPU_VA_BITS: u32 = 48;

/// Exclusive upper bound of valid 48-bit GPU virtual addresses (`256 TiB`).
pub const GPU_VA_LIMIT: u64 = 1u64 << GPU_VA_BITS;

/// Log2 of the `64 KiB` GPU page size.
pub const GPU_PAGE_SHIFT: u32 = 16;

/// GPU page granularity (`64 KiB` = `0x10000` bytes).
pub const GPU_PAGE_SIZE: u64 = 1u64 << GPU_PAGE_SHIFT;

/// Bit mask for page-offset bits `[15:0]`.
pub const GPU_PAGE_MASK: u64 = GPU_PAGE_SIZE - 1;

/// Number of bits indexed by the L1 directory (`[47:32]`).
pub const L1_BITS: u32 = 16;

/// Number of bits indexed by each L2 leaf table (`[31:16]`).
pub const L2_BITS: u32 = 16;

/// Number of entries in the L1 directory (`65,536`).
pub const L1_ENTRY_COUNT: usize = 1usize << L1_BITS;

/// Number of `64 KiB` page entries in each L2 leaf table (`65,536`, covering `4 GiB`).
pub const L2_ENTRY_COUNT: usize = 1usize << L2_BITS;

/// Page mapping attribute flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PageFlags(u8);

impl PageFlags {
    pub const NONE: Self = Self(0);
    pub const DEVICE_LOCAL: Self = Self(1 << 0);
    pub const HOST_SHARED: Self = Self(1 << 1);
    pub const DIRTY: Self = Self(1 << 2);

    #[must_use]
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & (Self::DEVICE_LOCAL.0 | Self::HOST_SHARED.0 | Self::DIRTY.0))
    }

    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    #[must_use]
    pub const fn is_device_local(self) -> bool {
        self.contains(Self::DEVICE_LOCAL)
    }

    #[must_use]
    pub const fn is_host_shared(self) -> bool {
        self.contains(Self::HOST_SHARED)
    }

    #[must_use]
    pub const fn is_dirty(self) -> bool {
        self.contains(Self::DIRTY)
    }
}

/// Per-64 KiB page mapping entry stored inside an L2 leaf table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageMapping {
    pub resource_id: u64,
    pub memory_class: TelemetryMemoryClass,
    pub offset_in_resource: u64,
    pub flags: PageFlags,
}

impl PageMapping {
    /// Returns `true` when this page permits RAM-side dirty-page tracking.
    #[must_use]
    pub const fn supports_dirty_tracking(&self) -> bool {
        !matches!(self.memory_class, TelemetryMemoryClass::DeviceLocal)
            && (matches!(self.memory_class, TelemetryMemoryClass::HostMappedDynamic)
                || self.flags.is_host_shared())
    }
}

/// Result of an O(1) GPU VA translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VaTranslation {
    pub mapping: PageMapping,
    pub page_base_va: u64,
    pub page_offset: u64,
    pub resource_offset: u64,
}

/// Coalesced contiguous span of dirty `64 KiB` host-shared pages returned by a flush.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirtyPageSpan {
    pub base_va: u64,
    pub page_count: u64,
    pub byte_len: u64,
}

#[derive(Debug)]
struct L2Table {
    entries: Box<[Option<PageMapping>]>,
    mapped_count: usize,
}

impl L2Table {
    fn new_empty() -> Box<Self> {
        let entries = vec![None; L2_ENTRY_COUNT].into_boxed_slice();
        Box::new(Self {
            entries,
            mapped_count: 0,
        })
    }
}

/// Sparse 48-bit 2-level `64 KiB` GPU Virtual Address page table.
#[derive(Debug)]
pub struct GpuVaPageTable {
    l1: Box<[Option<Box<L2Table>>]>,
    allocated_l2_count: usize,
    mapped_page_count: usize,
    dirty_pages: BTreeSet<u64>,
}

impl Default for GpuVaPageTable {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuVaPageTable {
    /// Constructs an empty sparse 48-bit page table with zero L2 leaf tables allocated.
    #[must_use]
    pub fn new() -> Self {
        let mut l1 = Vec::with_capacity(L1_ENTRY_COUNT);
        l1.resize_with(L1_ENTRY_COUNT, || None);
        Self {
            l1: l1.into_boxed_slice(),
            allocated_l2_count: 0,
            mapped_page_count: 0,
            dirty_pages: BTreeSet::new(),
        }
    }

    /// Number of lazily allocated L2 leaf tables currently resident.
    #[must_use]
    pub const fn allocated_l2_tables(&self) -> usize {
        self.allocated_l2_count
    }

    /// Total number of currently mapped `64 KiB` GPU VA pages.
    #[must_use]
    pub const fn mapped_page_count(&self) -> usize {
        self.mapped_page_count
    }

    /// Number of dirty host-shared pages awaiting flush.
    #[must_use]
    pub fn pending_dirty_page_count(&self) -> usize {
        self.dirty_pages.len()
    }

    /// Estimated heap memory footprint of the L1 directory + active L2 tables in bytes.
    #[must_use]
    pub fn estimated_ram_bytes(&self) -> usize {
        let l1_bytes = L1_ENTRY_COUNT * std::mem::size_of::<Option<Box<L2Table>>>();
        let l2_bytes = self.allocated_l2_count
            * (std::mem::size_of::<L2Table>()
                + L2_ENTRY_COUNT * std::mem::size_of::<Option<PageMapping>>());
        l1_bytes + l2_bytes
    }

    #[inline]
    const fn split_va(gpu_va: u64) -> Option<(usize, usize, u64)> {
        if gpu_va >= GPU_VA_LIMIT {
            return None;
        }
        let l1_idx = ((gpu_va >> (GPU_PAGE_SHIFT + L2_BITS)) & ((1 << L1_BITS) - 1)) as usize;
        let l2_idx = ((gpu_va >> GPU_PAGE_SHIFT) & ((1 << L2_BITS) - 1)) as usize;
        let offset = gpu_va & GPU_PAGE_MASK;
        Some((l1_idx, l2_idx, offset))
    }

    fn validate_range(base_va: u64, size_bytes: u64) -> Result<u64, AlError> {
        if size_bytes == 0 {
            return Err(AlError::invalid_input(
                "rhi::gpu_va",
                "mapping size_bytes must be > 0",
            ));
        }
        if (base_va & GPU_PAGE_MASK) != 0 {
            return Err(AlError::invalid_input(
                "rhi::gpu_va",
                format!("base_va 0x{base_va:016x} is not 64 KiB aligned"),
            ));
        }
        if (size_bytes & GPU_PAGE_MASK) != 0 {
            return Err(AlError::invalid_input(
                "rhi::gpu_va",
                format!("size_bytes {size_bytes} is not a multiple of 64 KiB"),
            ));
        }
        let end_va = base_va
            .checked_add(size_bytes)
            .ok_or_else(|| AlError::invalid_input("rhi::gpu_va", "GPU VA range overflows u64"))?;
        if end_va > GPU_VA_LIMIT {
            return Err(AlError::invalid_input(
                "rhi::gpu_va",
                format!("GPU VA range end 0x{end_va:016x} exceeds 48-bit VA limit"),
            ));
        }
        Ok(size_bytes >> GPU_PAGE_SHIFT)
    }

    /// Maps `[base_va, base_va + size_bytes)` to `(resource_id, memory_class, offset_in_resource)`.
    ///
    /// Enforces `64 KiB` alignment, `48`-bit VA range bounds, overlap rejection, and
    /// prohibits `HOST_SHARED` / `DIRTY` flags on `DeviceLocal` pages.
    #[allow(clippy::too_many_arguments)]
    pub fn map_range(
        &mut self,
        base_va: u64,
        size_bytes: u64,
        resource_id: u64,
        memory_class: TelemetryMemoryClass,
        offset_in_resource: u64,
        mut flags: PageFlags,
        recorder: Option<&FlightRecorder>,
    ) -> Result<u64, AlError> {
        let start = Instant::now();
        let page_count = Self::validate_range(base_va, size_bytes)?;

        if matches!(memory_class, TelemetryMemoryClass::DeviceLocal) {
            if flags.is_host_shared() || flags.is_dirty() {
                return Err(AlError::invalid_input(
                    "rhi::gpu_va",
                    "DeviceLocal pages cannot be mapped HOST_SHARED or DIRTY (never shadowed in RAM)",
                ));
            }
            flags.insert(PageFlags::DEVICE_LOCAL);
        } else if matches!(memory_class, TelemetryMemoryClass::HostMappedDynamic) {
            flags.insert(PageFlags::HOST_SHARED);
        }

        // Pre-pass: ensure offset_in_resource + range cannot overflow u64 (including page_offset
        // during translate) and zero overlap across the entire range before mutating any L2 table.
        if offset_in_resource.checked_add(size_bytes - 1).is_none() {
            return Err(AlError::invalid_input(
                "rhi::gpu_va",
                "offset_in_resource overflow",
            ));
        }
        if flags.is_dirty() && !flags.is_host_shared() {
            return Err(AlError::invalid_input(
                "rhi::gpu_va",
                "DIRTY flag requires HostMappedDynamic or HOST_SHARED mapping",
            ));
        }
        for page_idx in 0..page_count {
            let page_va = base_va + (page_idx << GPU_PAGE_SHIFT);
            let (l1_idx, l2_idx, _) = Self::split_va(page_va).ok_or_else(|| {
                AlError::invalid_input("rhi::gpu_va", "GPU VA out of 48-bit bounds")
            })?;
            if let Some(l2) = self.l1[l1_idx].as_ref() {
                if l2.entries[l2_idx].is_some() {
                    return Err(AlError::invalid_input(
                        "rhi::gpu_va",
                        format!("GPU VA mapping overlap detected at page 0x{page_va:012x}"),
                    ));
                }
            }
        }

        // Commit pages across L1/L2 boundaries.
        for page_idx in 0..page_count {
            let page_va = base_va + (page_idx << GPU_PAGE_SHIFT);
            let page_res_off = offset_in_resource
                .checked_add(page_idx << GPU_PAGE_SHIFT)
                .ok_or_else(|| {
                    AlError::invalid_input("rhi::gpu_va", "offset_in_resource overflow")
                })?;
            let (l1_idx, l2_idx, _) = Self::split_va(page_va).expect("validated 48-bit VA");
            if self.l1[l1_idx].is_none() {
                self.l1[l1_idx] = Some(L2Table::new_empty());
                self.allocated_l2_count += 1;
            }
            let l2 = self.l1[l1_idx].as_mut().expect("L2 allocated");
            l2.entries[l2_idx] = Some(PageMapping {
                resource_id,
                memory_class,
                offset_in_resource: page_res_off,
                flags,
            });
            l2.mapped_count += 1;
            self.mapped_page_count += 1;

            if flags.is_dirty() {
                self.dirty_pages.insert(page_va);
            }
        }

        if let Some(rec) = recorder {
            let elapsed_us = start.elapsed().as_micros() as u64;
            rec.record_va_map(base_va, page_count, memory_class, resource_id, elapsed_us);
        }

        Ok(page_count)
    }

    /// Unmaps `[base_va, base_va + size_bytes)` and frees any L2 leaf tables whose occupancy drops to `0`.
    pub fn unmap_range(
        &mut self,
        base_va: u64,
        size_bytes: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<u64, AlError> {
        let start = Instant::now();
        let page_count = Self::validate_range(base_va, size_bytes)?;

        // Atomic pre-check: all pages in the range must be mapped.
        for page_idx in 0..page_count {
            let page_va = base_va + (page_idx << GPU_PAGE_SHIFT);
            let (l1_idx, l2_idx, _) = Self::split_va(page_va).expect("validated 48-bit VA");
            let mapped = self.l1[l1_idx]
                .as_ref()
                .is_some_and(|l2| l2.entries[l2_idx].is_some());
            if !mapped {
                return Err(AlError::invalid_input(
                    "rhi::gpu_va",
                    format!("cannot unmap unmapped page at 0x{page_va:012x}"),
                ));
            }
        }

        for page_idx in 0..page_count {
            let page_va = base_va + (page_idx << GPU_PAGE_SHIFT);
            let (l1_idx, l2_idx, _) = Self::split_va(page_va).expect("validated 48-bit VA");
            self.dirty_pages.remove(&page_va);

            let drop_l2 = {
                let l2 = self.l1[l1_idx].as_mut().expect("validated L2 present");
                l2.entries[l2_idx] = None;
                l2.mapped_count -= 1;
                l2.mapped_count == 0
            };
            self.mapped_page_count -= 1;

            if drop_l2 {
                self.l1[l1_idx] = None;
                self.allocated_l2_count -= 1;
            }
        }

        if let Some(rec) = recorder {
            let elapsed_us = start.elapsed().as_micros() as u64;
            rec.record_va_unmap(base_va, page_count, elapsed_us);
        }

        Ok(page_count)
    }

    /// Strict O(1) GPU virtual address translation returning the `PageMapping` and resource byte offset.
    #[inline]
    #[must_use]
    pub fn translate(&self, gpu_va: u64) -> Option<VaTranslation> {
        let (l1_idx, l2_idx, page_offset) = Self::split_va(gpu_va)?;
        let l2 = self.l1[l1_idx].as_ref()?;
        let mapping = l2.entries[l2_idx]?;
        Some(VaTranslation {
            mapping,
            page_base_va: gpu_va & !GPU_PAGE_MASK,
            page_offset,
            resource_offset: mapping.offset_in_resource.saturating_add(page_offset),
        })
    }

    /// O(1) GPU VA translation that emits a lossless `va.fault` telemetry event on miss or OOB.
    pub fn translate_or_fault(
        &self,
        gpu_va: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<VaTranslation, AlError> {
        if gpu_va >= GPU_VA_LIMIT {
            if let Some(rec) = recorder {
                rec.record_va_fault(gpu_va, "out_of_48bit_bounds");
            }
            return Err(AlError::invalid_input(
                "rhi::gpu_va",
                format!("GPU VA 0x{gpu_va:016x} exceeds 48-bit VA space"),
            ));
        }

        match self.translate(gpu_va) {
            Some(tr) => Ok(tr),
            None => {
                if let Some(rec) = recorder {
                    rec.record_va_fault(gpu_va, "unmapped_page");
                }
                Err(AlError::invalid_input(
                    "rhi::gpu_va",
                    format!("GPU VA page fault at unmapped address 0x{gpu_va:012x}"),
                ))
            }
        }
    }

    /// Marks the `64 KiB` page containing `gpu_va` dirty.
    ///
    /// Strictly permitted only for `HostMappedDynamic` / host-shared pages; `DeviceLocal`
    /// pages are never shadowed in RAM and return an error.
    pub fn mark_dirty(&mut self, gpu_va: u64) -> Result<(), AlError> {
        let page_va = gpu_va & !GPU_PAGE_MASK;
        let (l1_idx, l2_idx, _) = Self::split_va(page_va)
            .ok_or_else(|| AlError::invalid_input("rhi::gpu_va", "GPU VA exceeds 48-bit limit"))?;
        let l2 = self.l1[l1_idx].as_mut().ok_or_else(|| {
            AlError::invalid_input(
                "rhi::gpu_va",
                format!("cannot mark unmapped page 0x{page_va:012x} dirty"),
            )
        })?;
        let entry = l2.entries[l2_idx].as_mut().ok_or_else(|| {
            AlError::invalid_input(
                "rhi::gpu_va",
                format!("cannot mark unmapped page 0x{page_va:012x} dirty"),
            )
        })?;
        if !entry.supports_dirty_tracking() {
            return Err(AlError::invalid_input(
                "rhi::gpu_va",
                format!(
                    "dirty-page tracking disallowed for {} page at 0x{page_va:012x}",
                    entry.memory_class.as_str()
                ),
            ));
        }
        entry.flags.insert(PageFlags::DIRTY);
        self.dirty_pages.insert(page_va);
        Ok(())
    }

    /// Marks every `64 KiB` page in `[base_va, base_va + size_bytes)` dirty.
    pub fn mark_range_dirty(&mut self, base_va: u64, size_bytes: u64) -> Result<u64, AlError> {
        let page_count = Self::validate_range(base_va, size_bytes)?;
        for page_idx in 0..page_count {
            let page_va = base_va + (page_idx << GPU_PAGE_SHIFT);
            let tr = self.translate(page_va).ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::gpu_va",
                    format!("cannot mark unmapped page 0x{page_va:012x} dirty"),
                )
            })?;
            if !tr.mapping.supports_dirty_tracking() {
                return Err(AlError::invalid_input(
                    "rhi::gpu_va",
                    format!(
                        "dirty-page tracking disallowed for {} page at 0x{page_va:012x}",
                        tr.mapping.memory_class.as_str()
                    ),
                ));
            }
        }
        for page_idx in 0..page_count {
            self.mark_dirty(base_va + (page_idx << GPU_PAGE_SHIFT))?;
        }
        Ok(page_count)
    }

    /// Single-pass coalesces all dirty `HostMappedDynamic` / host-shared `64 KiB` pages
    /// into contiguous `DirtyPageSpan`s, clears their `DIRTY` bit, and emits telemetry.
    pub fn flush_dirty_pages(&mut self, recorder: Option<&FlightRecorder>) -> Vec<DirtyPageSpan> {
        if self.dirty_pages.is_empty() {
            return Vec::new();
        }
        let start = Instant::now();
        let dirty_vas: Vec<u64> = std::mem::take(&mut self.dirty_pages).into_iter().collect();
        let mut spans: Vec<DirtyPageSpan> = Vec::new();
        let mut total_pages = 0u64;

        for page_va in dirty_vas {
            if let Some((l1_idx, l2_idx, _)) = Self::split_va(page_va) {
                if let Some(l2) = self.l1[l1_idx].as_mut() {
                    if let Some(entry) = l2.entries[l2_idx].as_mut() {
                        entry.flags.remove(PageFlags::DIRTY);
                    }
                }
            }
            total_pages += 1;
            if let Some(last) = spans.last_mut() {
                if last.base_va + last.byte_len == page_va {
                    last.page_count += 1;
                    last.byte_len += GPU_PAGE_SIZE;
                    continue;
                }
            }
            spans.push(DirtyPageSpan {
                base_va: page_va,
                page_count: 1,
                byte_len: GPU_PAGE_SIZE,
            });
        }

        if let Some(rec) = recorder {
            let elapsed_us = start.elapsed().as_micros() as u64;
            rec.record_va_dirty_flush(spans.len() as u64, total_pages, elapsed_us);
        }

        spans
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "gpu-va-unit",
            "AnotherLayer",
            "local",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn sparse_high_address_mapping_uses_minimal_ram_and_o1_translate() {
        let rec = test_recorder();
        let mut pt = GpuVaPageTable::new();
        assert_eq!(pt.allocated_l2_tables(), 0);

        let high_va = 0x0000_7FF0_0000_0000u64;
        let pages = pt
            .map_range(
                high_va,
                2 * GPU_PAGE_SIZE,
                42,
                TelemetryMemoryClass::DeviceLocal,
                0x2_0000,
                PageFlags::DEVICE_LOCAL,
                Some(&rec),
            )
            .expect("sparse high mapping succeeds");
        assert_eq!(pages, 2);
        assert_eq!(pt.allocated_l2_tables(), 1);
        assert_eq!(pt.mapped_page_count(), 2);
        // Entire 48-bit sparse space with 1 L2 table stays well under 8 MiB of RAM.
        assert!(pt.estimated_ram_bytes() < 8 * 1024 * 1024);

        let tr0 = pt.translate(high_va + 0x1234).expect("first page mapped");
        assert_eq!(tr0.mapping.resource_id, 42);
        assert_eq!(tr0.page_base_va, high_va);
        assert_eq!(tr0.page_offset, 0x1234);
        assert_eq!(tr0.resource_offset, 0x2_1234);

        let tr1 = pt
            .translate(high_va + GPU_PAGE_SIZE + 0x80)
            .expect("second page mapped");
        assert_eq!(tr1.resource_offset, 0x3_0080);

        assert!(pt.translate(high_va + 2 * GPU_PAGE_SIZE).is_none());
        assert_eq!(rec.snapshot(8).memory.va_mapped_pages, 2);
        assert_eq!(rec.rows_lost(), 0);
    }

    #[test]
    fn rejects_unaligned_out_of_range_and_overlapping_mappings() {
        let mut pt = GpuVaPageTable::new();
        assert!(pt
            .map_range(
                0x1000,
                GPU_PAGE_SIZE,
                1,
                TelemetryMemoryClass::DeviceLocal,
                0,
                PageFlags::DEVICE_LOCAL,
                None,
            )
            .is_err());
        assert!(pt
            .map_range(
                0x1_0000,
                0x1000,
                1,
                TelemetryMemoryClass::DeviceLocal,
                0,
                PageFlags::DEVICE_LOCAL,
                None,
            )
            .is_err());
        assert!(pt
            .map_range(
                GPU_VA_LIMIT,
                GPU_PAGE_SIZE,
                1,
                TelemetryMemoryClass::DeviceLocal,
                0,
                PageFlags::DEVICE_LOCAL,
                None,
            )
            .is_err());

        pt.map_range(
            0x10_0000,
            2 * GPU_PAGE_SIZE,
            10,
            TelemetryMemoryClass::DeviceLocal,
            0,
            PageFlags::DEVICE_LOCAL,
            None,
        )
        .unwrap();

        // Overlapping at second page must be rejected atomically without modifying page 0x12_0000.
        assert!(pt
            .map_range(
                0x11_0000,
                2 * GPU_PAGE_SIZE,
                11,
                TelemetryMemoryClass::DeviceLocal,
                0,
                PageFlags::DEVICE_LOCAL,
                None,
            )
            .is_err());
        assert_eq!(pt.mapped_page_count(), 2);
        assert!(pt.translate(0x12_0000).is_none());
    }

    #[test]
    fn cross_l1_boundary_mapping_and_unmap_cleanup() {
        let rec = test_recorder();
        let mut pt = GpuVaPageTable::new();

        // L1 boundary occurs every 4 GiB (0x1_0000_0000). Start 2 pages before 0x0000_7FF1_0000_0000.
        let boundary_base = 0x0000_7FF0_FFFE_0000u64;
        let mapped = pt
            .map_range(
                boundary_base,
                4 * GPU_PAGE_SIZE,
                77,
                TelemetryMemoryClass::DeviceLocal,
                0,
                PageFlags::DEVICE_LOCAL,
                Some(&rec),
            )
            .expect("cross-L1 mapping succeeds");
        assert_eq!(mapped, 4);
        assert_eq!(pt.allocated_l2_tables(), 2);

        let before = pt.translate(0x0000_7FF0_FFFF_0100).unwrap();
        let after = pt.translate(0x0000_7FF1_0000_0200).unwrap();
        assert_eq!(before.resource_offset, GPU_PAGE_SIZE + 0x100);
        assert_eq!(after.resource_offset, 2 * GPU_PAGE_SIZE + 0x200);

        // Unmap the entire 4-page range -> both L2 leaf tables must be freed cleanly.
        let unmapped = pt
            .unmap_range(boundary_base, 4 * GPU_PAGE_SIZE, Some(&rec))
            .expect("cross-L1 unmap succeeds");
        assert_eq!(unmapped, 4);
        assert_eq!(pt.allocated_l2_tables(), 0);
        assert_eq!(pt.mapped_page_count(), 0);
        assert!(pt.translate(0x0000_7FF1_0000_0000).is_none());

        let snap = rec.snapshot(8);
        assert_eq!(snap.memory.va_mapped_pages, 0);
        assert_eq!(snap.memory.va_map_ops, 1);
        assert_eq!(snap.memory.va_unmap_ops, 1);
        assert_eq!(snap.rows_lost, 0);
    }

    #[test]
    fn dirty_page_tracking_strictly_host_shared_only_and_coalesces_on_flush() {
        let rec = test_recorder();
        let mut pt = GpuVaPageTable::new();

        // DeviceLocal must never accept HOST_SHARED/DIRTY flags or mark_dirty.
        let dev_va = 0x0000_1000_0000_0000u64;
        assert!(pt
            .map_range(
                dev_va,
                GPU_PAGE_SIZE,
                1,
                TelemetryMemoryClass::DeviceLocal,
                0,
                PageFlags::HOST_SHARED,
                None,
            )
            .is_err());

        pt.map_range(
            dev_va,
            GPU_PAGE_SIZE,
            1,
            TelemetryMemoryClass::DeviceLocal,
            0,
            PageFlags::DEVICE_LOCAL,
            Some(&rec),
        )
        .unwrap();
        assert!(pt.mark_dirty(dev_va).is_err());
        assert_eq!(pt.pending_dirty_page_count(), 0);

        // HostMappedDynamic allows dirty tracking and coalesces contiguous dirty spans.
        let host_va = 0x0000_2000_0000_0000u64;
        pt.map_range(
            host_va,
            5 * GPU_PAGE_SIZE,
            2,
            TelemetryMemoryClass::HostMappedDynamic,
            0,
            PageFlags::NONE,
            Some(&rec),
        )
        .unwrap();

        pt.mark_dirty(host_va + 0x10).unwrap();
        pt.mark_dirty(host_va + GPU_PAGE_SIZE + 0x20).unwrap();
        pt.mark_dirty(host_va + 3 * GPU_PAGE_SIZE).unwrap();
        assert_eq!(pt.pending_dirty_page_count(), 3);

        let spans = pt.flush_dirty_pages(Some(&rec));
        assert_eq!(
            spans,
            vec![
                DirtyPageSpan {
                    base_va: host_va,
                    page_count: 2,
                    byte_len: 2 * GPU_PAGE_SIZE,
                },
                DirtyPageSpan {
                    base_va: host_va + 3 * GPU_PAGE_SIZE,
                    page_count: 1,
                    byte_len: GPU_PAGE_SIZE,
                },
            ]
        );
        assert_eq!(pt.pending_dirty_page_count(), 0);
        assert!(!pt.translate(host_va).unwrap().mapping.flags.is_dirty());

        let snap = rec.snapshot(16);
        assert_eq!(snap.memory.va_dirty_flushes, 1);
        assert_eq!(snap.memory.va_dirty_pages_flushed, 3);
        assert_eq!(snap.rows_lost, 0);
    }

    #[test]
    fn emits_fault_telemetry_on_unmapped_or_oob_translate() {
        let rec = test_recorder();
        let pt = GpuVaPageTable::new();
        assert!(pt
            .translate_or_fault(0x0000_0000_0001_0000, Some(&rec))
            .is_err());
        assert!(pt
            .translate_or_fault(GPU_VA_LIMIT + 0x1000, Some(&rec))
            .is_err());

        let snap = rec.snapshot(8);
        assert_eq!(snap.memory.va_fault_count, 2);
        assert_eq!(snap.rows_lost, 0);
    }
}
