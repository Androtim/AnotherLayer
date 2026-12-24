//! Hardware ray-tracing acceleration structure builder shim (`XboxBvhBuilder.dll`).
//!
//! Models prebuild size queries, batched BLAS/TLAS builds, serialized AS rehydration,
//! acceleration structure copies, and 64-bit Morton code configuration against the
//! `al-rhi` `GraphicsDevice` capability and fence contract.
// Spec: https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_acceleration_structure.html

use al_core::{
    AlError, ErrorKind, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryMemoryClass,
    TelemetryValue,
};
use al_rhi::{BackendKind, FenceHandle, GraphicsDevice};
use std::collections::BTreeMap;
use std::time::Instant;

const AS_BUFFER_ALIGNMENT_BYTES: u64 = 256;
const AS_SCRATCH_ALIGNMENT_BYTES: u64 = 256;
/// Maximum number of active `XboxBvhBuilder` instances tracked concurrently.
pub const MAX_BVH_BUILDERS: usize = 4096;
/// Maximum number of acceleration structures tracked per builder instance.
pub const MAX_TRACKED_AS_PER_BUILDER: usize = 65_536;
/// Maximum number of items accepted in a single batched build or rehydrate call.
pub const MAX_BVH_BATCH_SIZE: usize = 16_384;

/// Opaque handle to an `XboxBvhBuilder` instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BvhBuilderHandle(pub u64);

/// Acceleration structure level (`TLAS` vs `BLAS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvhAccelKind {
    TopLevel,
    BottomLevel,
}

impl BvhAccelKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TopLevel => "tlas",
            Self::BottomLevel => "blas",
        }
    }
}

/// Build preference flags mirroring D3D12/Vulkan AS build flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BvhBuildFlags {
    pub allow_update: bool,
    pub allow_compaction: bool,
    pub prefer_fast_trace: bool,
    pub prefer_fast_build: bool,
}

impl Default for BvhBuildFlags {
    fn default() -> Self {
        Self {
            allow_update: false,
            allow_compaction: true,
            prefer_fast_trace: true,
            prefer_fast_build: false,
        }
    }
}

/// Inputs passed to `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BvhPrebuildInputs {
    pub kind: BvhAccelKind,
    pub geometry_count: u32,
    pub primitive_or_instance_count: u32,
    pub flags: BvhBuildFlags,
    pub stream_compressed: bool,
}

/// Aligned prebuild byte sizes returned by `GetRaytracingAccelerationStructurePrebuildInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BvhPrebuildInfo {
    pub result_data_max_size_bytes: u64,
    pub scratch_data_size_bytes: u64,
    pub update_scratch_data_size_bytes: u64,
    pub serialized_data_size_bytes: u64,
    pub uses_64bit_morton_codes: bool,
}

/// Single batched AS build item (`BuildRaytracingAccelerationStructureBatched2X`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BvhBatchedBuildDesc {
    pub dst_gpu_va: u64,
    pub scratch_gpu_va: u64,
    pub inputs: BvhPrebuildInputs,
}

/// Copy operation mode (`CopyRaytracingAccelerationStructure`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvhCopyMode {
    Clone,
    Compact,
    Serialize,
    Deserialize,
}

impl BvhCopyMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Clone => "clone",
            Self::Compact => "compact",
            Self::Serialize => "serialize",
            Self::Deserialize => "deserialize",
        }
    }
}

#[derive(Debug, Clone)]
struct BvhBuilderInstance {
    morton_64bit: bool,
    built_count: u64,
    rehydrated_count: u64,
    copied_count: u64,
    tracked_as: BTreeMap<u64, BvhPrebuildInfo>,
}

/// Stateful runtime tracking `XboxBvhBuilder.dll` instances and built acceleration structures.
#[derive(Debug)]
pub struct BvhBuilderRuntime {
    next_id: u64,
    builders: BTreeMap<BvhBuilderHandle, BvhBuilderInstance>,
}

impl Default for BvhBuilderRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl BvhBuilderRuntime {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            builders: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn active_builder_count(&self) -> usize {
        self.builders.len()
    }

    /// Creates a builder instance (`XboxBvhBuilder::XboxBvhBuilder`), validating that the
    /// attached `GraphicsDevice` supports hardware ray tracing (`VK_KHR_ray_query` / DXR).
    pub fn create_builder(
        &mut self,
        rhi_device: Option<&dyn GraphicsDevice>,
        initial_64bit_morton: bool,
        recorder: &FlightRecorder,
    ) -> Result<BvhBuilderHandle, AlError> {
        if let Some(dev) = rhi_device {
            let caps = dev.capabilities();
            let rt_ok = match caps.backend {
                BackendKind::Vulkan => caps.vulkan.is_some_and(|v| v.ray_query),
                BackendKind::D3D12 => caps.d3d12.is_some_and(|d| d.dxr_tier >= 1),
            };
            if !rt_ok {
                recorder.record_runtime_error(
                    true,
                    "hle::bvh_builder",
                    "GraphicsDevice lacks hardware ray-tracing support",
                );
                return Err(AlError::new(
                    ErrorKind::Unsupported,
                    "hle::bvh_builder",
                    "GraphicsDevice does not support hardware ray tracing",
                ));
            }
        }

        if self.builders.len() >= MAX_BVH_BUILDERS {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::bvh_builder",
                "active BvhBuilder instance limit reached",
            ));
        }

        let handle = BvhBuilderHandle(self.next_id);
        self.next_id = self.next_id.checked_add(1).ok_or_else(|| {
            AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::bvh_builder",
                "BvhBuilderHandle space exhausted",
            )
        })?;
        self.builders.insert(
            handle,
            BvhBuilderInstance {
                morton_64bit: initial_64bit_morton,
                built_count: 0,
                rehydrated_count: 0,
                copied_count: 0,
                tracked_as: BTreeMap::new(),
            },
        );

        recorder.record_hle_call(
            "XboxBvhBuilder.dll",
            "XboxBvhBuilder::XboxBvhBuilder",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert("builder_handle".to_owned(), TelemetryValue::U64(handle.0));
        fields.insert(
            "morton_64bit".to_owned(),
            TelemetryValue::Bool(initial_64bit_morton),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.bvh_builder_create",
            None,
            format!(
                "XboxBvhBuilder::create -> handle={} (morton_64bit={initial_64bit_morton})",
                handle.0
            ),
            fields,
        );
        Ok(handle)
    }

    /// Destroys a builder instance (`XboxBvhBuilder::~XboxBvhBuilder`).
    pub fn destroy_builder(
        &mut self,
        handle: BvhBuilderHandle,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        if self.builders.remove(&handle).is_none() {
            return Err(AlError::invalid_input(
                "hle::bvh_builder",
                format!("unknown BvhBuilderHandle {}", handle.0),
            ));
        }
        recorder.record_hle_call(
            "XboxBvhBuilder.dll",
            "XboxBvhBuilder::~XboxBvhBuilder",
            HleCallDisposition::Handled,
        );
        Ok(())
    }

    /// Enables or disables 64-bit Morton code sorting (`XboxBvhBuilder::Set64BitMortonCodes`).
    pub fn set_64bit_morton_codes(
        &mut self,
        handle: BvhBuilderHandle,
        enabled: bool,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        let builder = self.builders.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::bvh_builder",
                format!("unknown BvhBuilderHandle {}", handle.0),
            )
        })?;
        builder.morton_64bit = enabled;
        recorder.record_hle_call(
            "XboxBvhBuilder.dll",
            "Set64BitMortonCodes",
            HleCallDisposition::Handled,
        );
        Ok(())
    }

    /// Computes aligned AS result, build scratch, update scratch, and serialized sizes
    /// (`XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`).
    pub fn get_prebuild_info(
        &self,
        handle: BvhBuilderHandle,
        inputs: BvhPrebuildInputs,
        recorder: &FlightRecorder,
    ) -> Result<BvhPrebuildInfo, AlError> {
        let builder = self.builders.get(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::bvh_builder",
                format!("unknown BvhBuilderHandle {}", handle.0),
            )
        })?;

        let info = compute_prebuild_sizes(inputs, builder.morton_64bit);
        recorder.record_hle_call(
            "XboxBvhBuilder.dll",
            "GetRaytracingAccelerationStructurePrebuildInfo",
            HleCallDisposition::Handled,
        );

        let mut fields = BTreeMap::new();
        fields.insert(
            "kind".to_owned(),
            TelemetryValue::Str(inputs.kind.as_str().to_owned()),
        );
        fields.insert(
            "count".to_owned(),
            TelemetryValue::U64(u64::from(inputs.primitive_or_instance_count)),
        );
        fields.insert(
            "result_bytes".to_owned(),
            TelemetryValue::U64(info.result_data_max_size_bytes),
        );
        fields.insert(
            "scratch_bytes".to_owned(),
            TelemetryValue::U64(info.scratch_data_size_bytes),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.bvh_prebuild_info",
            None,
            format!(
                "GetRaytracingAccelerationStructurePrebuildInfo({}, count={}) -> result={} B scratch={} B",
                inputs.kind.as_str(),
                inputs.primitive_or_instance_count,
                info.result_data_max_size_bytes,
                info.scratch_data_size_bytes
            ),
            fields,
        );
        Ok(info)
    }

    /// Records a batched AS build (`BuildRaytracingAccelerationStructureBatched2X`) and optionally
    /// signals a completion fence on the attached `GraphicsDevice`.
    pub fn build_batched_2x(
        &mut self,
        handle: BvhBuilderHandle,
        batches: &[BvhBatchedBuildDesc],
        rhi_device: Option<&mut dyn GraphicsDevice>,
        recorder: &FlightRecorder,
    ) -> Result<Option<FenceHandle>, AlError> {
        let start = Instant::now();
        if batches.is_empty() || batches.len() > MAX_BVH_BATCH_SIZE {
            return Err(AlError::invalid_input(
                "hle::bvh_builder",
                "BuildRaytracingAccelerationStructureBatched2X requires 1..=MAX_BVH_BATCH_SIZE batches",
            ));
        }
        let builder = self.builders.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::bvh_builder",
                format!("unknown BvhBuilderHandle {}", handle.0),
            )
        })?;

        let mut pending: Vec<(u64, BvhPrebuildInfo)> = Vec::with_capacity(batches.len());
        let mut new_entries = 0usize;
        let mut total_result_bytes = 0u64;
        let mut total_scratch_bytes = 0u64;
        for batch in batches {
            if batch.dst_gpu_va == 0 || batch.dst_gpu_va % AS_BUFFER_ALIGNMENT_BYTES != 0 {
                return Err(AlError::invalid_input(
                    "hle::bvh_builder",
                    "AS destination GPU VA must be non-zero and 256-byte aligned",
                ));
            }
            if batch.scratch_gpu_va == 0 || batch.scratch_gpu_va % AS_SCRATCH_ALIGNMENT_BYTES != 0 {
                return Err(AlError::invalid_input(
                    "hle::bvh_builder",
                    "AS scratch GPU VA must be non-zero and 256-byte aligned",
                ));
            }
            if !builder.tracked_as.contains_key(&batch.dst_gpu_va) {
                new_entries += 1;
            }
            let info = compute_prebuild_sizes(batch.inputs, builder.morton_64bit);
            total_result_bytes = total_result_bytes.saturating_add(info.result_data_max_size_bytes);
            total_scratch_bytes = total_scratch_bytes.saturating_add(info.scratch_data_size_bytes);
            pending.push((batch.dst_gpu_va, info));
        }
        if builder.tracked_as.len().saturating_add(new_entries) > MAX_TRACKED_AS_PER_BUILDER {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::bvh_builder",
                "tracked acceleration structure limit exceeded",
            ));
        }
        for (dst_va, info) in pending {
            builder.tracked_as.insert(dst_va, info);
            builder.built_count = builder.built_count.saturating_add(1);
        }

        let fence = match rhi_device {
            Some(dev) => {
                let f = dev.create_fence(0)?;
                dev.signal_fence(f, batches.len() as u64)?;
                Some(f)
            }
            None => None,
        };

        recorder.record_memory_alloc(TelemetryMemoryClass::DeviceLocal, total_result_bytes);
        recorder.record_hle_call(
            "XboxBvhBuilder.dll",
            "BuildRaytracingAccelerationStructureBatched2X",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert(
            "batch_count".to_owned(),
            TelemetryValue::U64(batches.len() as u64),
        );
        fields.insert(
            "result_bytes".to_owned(),
            TelemetryValue::U64(total_result_bytes),
        );
        fields.insert(
            "scratch_bytes".to_owned(),
            TelemetryValue::U64(total_scratch_bytes),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.bvh_build_batched",
            Some(start.elapsed().as_micros() as u64),
            format!(
                "BuildRaytracingAccelerationStructureBatched2X(count={}) -> result={} B scratch={} B",
                batches.len(),
                total_result_bytes,
                total_scratch_bytes
            ),
            fields,
        );
        Ok(fence)
    }

    /// Rehydrates a streamed/serialized BVH batch (`RehydrateRaytracingAccelerationStructureBatched2X`).
    pub fn rehydrate_batched_2x(
        &mut self,
        handle: BvhBuilderHandle,
        dst_gpu_vas: &[u64],
        serialized_sizes: &[u64],
        rhi_device: Option<&mut dyn GraphicsDevice>,
        recorder: &FlightRecorder,
    ) -> Result<Option<FenceHandle>, AlError> {
        let start = Instant::now();
        if dst_gpu_vas.is_empty()
            || dst_gpu_vas.len() != serialized_sizes.len()
            || dst_gpu_vas.len() > MAX_BVH_BATCH_SIZE
        {
            return Err(AlError::invalid_input(
                "hle::bvh_builder",
                "RehydrateRaytracingAccelerationStructureBatched2X requires matching non-empty VA and size slices within batch limit",
            ));
        }
        let builder = self.builders.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::bvh_builder",
                format!("unknown BvhBuilderHandle {}", handle.0),
            )
        })?;

        let mut pending: Vec<(u64, u64)> = Vec::with_capacity(dst_gpu_vas.len());
        let mut new_entries = 0usize;
        let mut total_bytes = 0u64;
        for (&va, &sz) in dst_gpu_vas.iter().zip(serialized_sizes.iter()) {
            if va == 0
                || va % AS_BUFFER_ALIGNMENT_BYTES != 0
                || sz == 0
                || sz > u64::MAX - (AS_BUFFER_ALIGNMENT_BYTES - 1)
            {
                return Err(AlError::invalid_input(
                    "hle::bvh_builder",
                    "rehydrate target VA must be 256-byte aligned with valid non-zero serialized size",
                ));
            }
            if !builder.tracked_as.contains_key(&va) {
                new_entries += 1;
            }
            let aligned_sz = align_up(sz, AS_BUFFER_ALIGNMENT_BYTES);
            total_bytes = total_bytes.saturating_add(aligned_sz);
            pending.push((va, aligned_sz));
        }
        if builder.tracked_as.len().saturating_add(new_entries) > MAX_TRACKED_AS_PER_BUILDER {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::bvh_builder",
                "tracked acceleration structure limit exceeded",
            ));
        }
        for (va, aligned_sz) in pending {
            builder.tracked_as.entry(va).or_insert(BvhPrebuildInfo {
                result_data_max_size_bytes: aligned_sz,
                scratch_data_size_bytes: AS_SCRATCH_ALIGNMENT_BYTES,
                update_scratch_data_size_bytes: AS_SCRATCH_ALIGNMENT_BYTES,
                serialized_data_size_bytes: aligned_sz,
                uses_64bit_morton_codes: builder.morton_64bit,
            });
            builder.rehydrated_count = builder.rehydrated_count.saturating_add(1);
        }

        let fence = match rhi_device {
            Some(dev) => {
                let f = dev.create_fence(0)?;
                dev.signal_fence(f, dst_gpu_vas.len() as u64)?;
                Some(f)
            }
            None => None,
        };

        recorder.record_hle_call(
            "XboxBvhBuilder.dll",
            "RehydrateRaytracingAccelerationStructureBatched2X",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert(
            "batch_count".to_owned(),
            TelemetryValue::U64(dst_gpu_vas.len() as u64),
        );
        fields.insert("total_bytes".to_owned(), TelemetryValue::U64(total_bytes));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.bvh_rehydrate_batched",
            Some(start.elapsed().as_micros() as u64),
            format!(
                "RehydrateRaytracingAccelerationStructureBatched2X(count={}) -> {} B",
                dst_gpu_vas.len(),
                total_bytes
            ),
            fields,
        );
        Ok(fence)
    }

    /// Copies, compacts, serializes, or deserializes an acceleration structure
    /// (`CopyRaytracingAccelerationStructure`).
    pub fn copy_acceleration_structure(
        &mut self,
        handle: BvhBuilderHandle,
        dst_gpu_va: u64,
        src_gpu_va: u64,
        mode: BvhCopyMode,
        recorder: &FlightRecorder,
    ) -> Result<u64, AlError> {
        let builder = self.builders.get_mut(&handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::bvh_builder",
                format!("unknown BvhBuilderHandle {}", handle.0),
            )
        })?;
        if dst_gpu_va == 0 || src_gpu_va == 0 {
            return Err(AlError::invalid_input(
                "hle::bvh_builder",
                "CopyRaytracingAccelerationStructure requires non-zero src and dst GPU VAs",
            ));
        }

        let src_info = builder
            .tracked_as
            .get(&src_gpu_va)
            .copied()
            .unwrap_or(BvhPrebuildInfo {
                result_data_max_size_bytes: 2048,
                scratch_data_size_bytes: 1024,
                update_scratch_data_size_bytes: 512,
                serialized_data_size_bytes: 2104,
                uses_64bit_morton_codes: builder.morton_64bit,
            });
        let copied_size = match mode {
            BvhCopyMode::Compact => {
                let compacted = ((u128::from(src_info.result_data_max_size_bytes) * 3) / 4) as u64;
                align_up(compacted, AS_BUFFER_ALIGNMENT_BYTES)
            }
            BvhCopyMode::Serialize => src_info.serialized_data_size_bytes,
            BvhCopyMode::Clone | BvhCopyMode::Deserialize => src_info.result_data_max_size_bytes,
        };
        if !builder.tracked_as.contains_key(&dst_gpu_va)
            && builder.tracked_as.len() >= MAX_TRACKED_AS_PER_BUILDER
        {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::bvh_builder",
                "tracked acceleration structure limit exceeded",
            ));
        }
        builder.tracked_as.insert(
            dst_gpu_va,
            BvhPrebuildInfo {
                result_data_max_size_bytes: copied_size,
                ..src_info
            },
        );
        builder.copied_count = builder.copied_count.saturating_add(1);

        recorder.record_hle_call(
            "XboxBvhBuilder.dll",
            "CopyRaytracingAccelerationStructure",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert(
            "mode".to_owned(),
            TelemetryValue::Str(mode.as_str().to_owned()),
        );
        fields.insert("copied_bytes".to_owned(), TelemetryValue::U64(copied_size));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.bvh_copy",
            None,
            format!(
                "CopyRaytracingAccelerationStructure(mode={}) -> {} B",
                mode.as_str(),
                copied_size
            ),
            fields,
        );
        Ok(copied_size)
    }

    #[must_use]
    pub fn builder_stats(&self, handle: BvhBuilderHandle) -> Option<(u64, u64, u64, bool)> {
        self.builders.get(&handle).map(|b| {
            (
                b.built_count,
                b.rehydrated_count,
                b.copied_count,
                b.morton_64bit,
            )
        })
    }
}

/// Computes aligned AS sizes using public D3D12/Vulkan BVH memory layout formulas.
#[must_use]
pub fn compute_prebuild_sizes(inputs: BvhPrebuildInputs, morton_64bit: bool) -> BvhPrebuildInfo {
    let count = u64::from(inputs.primitive_or_instance_count.max(1));
    let geom = u64::from(inputs.geometry_count.max(1));
    let (base_header, per_item_result, per_item_scratch) = match inputs.kind {
        BvhAccelKind::TopLevel => (1024u64, 128u64, 160u64),
        BvhAccelKind::BottomLevel => (2048u64, 192u64, 256u64),
    };

    let mut result_raw = base_header
        .saturating_add(geom.saturating_mul(128))
        .saturating_add(count.saturating_mul(per_item_result));
    let mut scratch_raw = 1024u64
        .saturating_add(geom.saturating_mul(64))
        .saturating_add(count.saturating_mul(per_item_scratch));

    if morton_64bit {
        scratch_raw = scratch_raw.saturating_add(count.saturating_mul(16));
    }
    if inputs.flags.allow_update {
        result_raw = result_raw.saturating_add(result_raw / 8);
    }
    if inputs.flags.prefer_fast_trace && !inputs.flags.prefer_fast_build {
        scratch_raw = scratch_raw.saturating_add(scratch_raw / 4);
    }
    if inputs.stream_compressed {
        result_raw = result_raw.saturating_add(256);
    }

    let result_data_max_size_bytes = align_up(result_raw, AS_BUFFER_ALIGNMENT_BYTES);
    let scratch_data_size_bytes = align_up(scratch_raw, AS_SCRATCH_ALIGNMENT_BYTES);
    let update_scratch_data_size_bytes = if inputs.flags.allow_update {
        align_up(scratch_raw / 2, AS_SCRATCH_ALIGNMENT_BYTES)
    } else {
        AS_SCRATCH_ALIGNMENT_BYTES
    };
    let serialized_data_size_bytes = align_up(result_data_max_size_bytes.saturating_add(56), 8);

    BvhPrebuildInfo {
        result_data_max_size_bytes,
        scratch_data_size_bytes,
        update_scratch_data_size_bytes,
        serialized_data_size_bytes,
        uses_64bit_morton_codes: morton_64bit,
    }
}

#[must_use]
const fn align_up(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SimulatedRhiDevice;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-bvh-builder",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn bvh_builder_prebuild_build_rehydrate_and_copy_lifecycle() {
        let rec = test_recorder();
        let mut rhi = SimulatedRhiDevice::vulkan_baseline("Mock GPU", 8 * 1024 * 1024 * 1024);
        let mut rt = BvhBuilderRuntime::new();

        let builder = rt
            .create_builder(Some(&rhi), false, &rec)
            .expect("create builder");
        rt.set_64bit_morton_codes(builder, true, &rec)
            .expect("enable 64-bit morton");

        let inputs = BvhPrebuildInputs {
            kind: BvhAccelKind::BottomLevel,
            geometry_count: 1,
            primitive_or_instance_count: 128,
            flags: BvhBuildFlags::default(),
            stream_compressed: false,
        };
        let prebuild = rt
            .get_prebuild_info(builder, inputs, &rec)
            .expect("prebuild info");
        assert_eq!(prebuild.result_data_max_size_bytes % 256, 0);
        assert_eq!(prebuild.scratch_data_size_bytes % 256, 0);
        assert!(prebuild.uses_64bit_morton_codes);
        assert!(prebuild.serialized_data_size_bytes > prebuild.result_data_max_size_bytes);

        let fence = rt
            .build_batched_2x(
                builder,
                &[BvhBatchedBuildDesc {
                    dst_gpu_va: 0x1_0000_1000,
                    scratch_gpu_va: 0x1_0010_0000,
                    inputs,
                }],
                Some(&mut rhi),
                &rec,
            )
            .expect("batched build");
        assert!(fence.is_some());
        assert_eq!(rhi.signaled_fences.len(), 1);

        let rehydrate_fence = rt
            .rehydrate_batched_2x(
                builder,
                &[0x1_0020_0000],
                &[prebuild.serialized_data_size_bytes],
                Some(&mut rhi),
                &rec,
            )
            .expect("rehydrate");
        assert!(rehydrate_fence.is_some());

        let ser_bytes = rt
            .copy_acceleration_structure(
                builder,
                0x1_0030_0000,
                0x1_0000_1000,
                BvhCopyMode::Serialize,
                &rec,
            )
            .expect("serialize copy");
        assert_eq!(ser_bytes, prebuild.serialized_data_size_bytes);

        let stats = rt.builder_stats(builder).expect("stats present");
        assert_eq!(stats, (1, 1, 1, true));

        rt.destroy_builder(builder, &rec).expect("destroy");
        assert_eq!(rt.active_builder_count(), 0);
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }
}
