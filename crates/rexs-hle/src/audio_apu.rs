//! Xbox Audio Coprocessor (APU / ACP HAL / DSP) shims (`AcpHal.dll`, `xapu.dll`, `chad.dll`).
//!
//! Models:
//! - `AcpHal.dll`: APU virtual heap (`ApuCreateHeap`, `ApuAlloc`, `ApuFree`,
//!   `ApuIsVirtualAddressValid`, `ApuMapVirtualAddress`, `ApuMapApuAddress`)
//!   and ACP shape-context pools (`AcpHalCreate`, `AcpHalAllocateShapeContexts`,
//!   `AcpHalReleaseShapeContexts`).
//! - `xapu.dll`: APU command/result queues (`XApuConnect`, `XApuEnqueueCommand`,
//!   `XApuGetResultCount`, `XApuDequeueResult`, `XApuDisconnect`).
//! - `chad.dll`: Hardware DSP stream sessions (`XDspConnectWithMaximumStreamLimit`,
//!   `XDspActivate`, `XDspSubmitCommand`, `XDspDeactivate`, `XDspDisconnect`).
// Spec: https://learn.microsoft.com/en-us/gaming/gdk/_content/gc/audio/overviews/audio-hardware-acceleration

use rexs_core::{
    ErrorKind, FlightRecorder, HleCallDisposition, RexsError, SubsystemDomain,
    TelemetryMemoryClass, TelemetryValue,
};
use std::collections::{BTreeMap, VecDeque};

const ACPHAL_DLL: &str = "AcpHal.dll";
const XAPU_DLL: &str = "xapu.dll";
const CHAD_DLL: &str = "chad.dll";

/// Opaque handle to an ACP HAL instance (`AcpHalCreate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AcpHalHandle(pub u64);

/// Opaque handle to an XAPU command-queue connection (`XApuConnect`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct XApuConnectionHandle(pub u64);

/// Opaque handle to a CHAD DSP connection (`XDspConnectWithMaximumStreamLimit`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct XDspConnectionHandle(pub u64);

/// APU virtual heap allocation mapping guest VA <-> APU address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApuAllocation {
    pub virtual_addr: u64,
    pub apu_addr: u32,
    pub size_bytes: u32,
    pub alignment: u32,
    pub flags: u32,
}

/// Shape context pool allocation (`AcpHalAllocateShapeContexts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcpShapeContextPool {
    pub pool_id: u64,
    pub count: u32,
    pub base_apu_addr: u32,
}

/// Command submitted to `XApuEnqueueCommand`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XApuCommand {
    pub opcode: u32,
    pub command_id: u64,
    pub payload_bytes: u32,
}

/// Completion result dequeued via `XApuDequeueResult`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XApuResult {
    pub command_id: u64,
    pub opcode: u32,
    pub status_code: i32,
}

#[derive(Debug, Clone, Default)]
struct ApuHeapState {
    initial_size: u32,
    max_size: u32,
    used_bytes: u32,
    next_va: u64,
    next_apu: u32,
    allocations: BTreeMap<u64, ApuAllocation>,
    apu_to_va: BTreeMap<u32, u64>,
}

#[derive(Debug, Clone)]
struct AcpHalInstance {
    next_pool_id: u64,
    shape_pools: BTreeMap<u64, AcpShapeContextPool>,
}

#[derive(Debug, Clone, Default)]
struct XApuConnectionState {
    results: VecDeque<XApuResult>,
    enqueued_total: u64,
}

#[derive(Debug, Clone)]
struct XDspSessionState {
    max_streams: u32,
    active_streams: BTreeMap<u32, u64>,
    submitted_commands: u64,
}

/// Unified pure-Rust Xbox audio coprocessor & DSP HLE state machine.
#[derive(Debug)]
pub struct AudioApuRuntime {
    next_id: u64,
    heap: Option<ApuHeapState>,
    acp_hal_instances: BTreeMap<AcpHalHandle, AcpHalInstance>,
    xapu_connections: BTreeMap<XApuConnectionHandle, XApuConnectionState>,
    xdsp_sessions: BTreeMap<XDspConnectionHandle, XDspSessionState>,
}

impl Default for AudioApuRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioApuRuntime {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            heap: None,
            acp_hal_instances: BTreeMap::new(),
            xapu_connections: BTreeMap::new(),
            xdsp_sessions: BTreeMap::new(),
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    // ---- AcpHal.dll: APU Virtual Heap ----

    /// Initializes the global APU virtual audio heap (`ApuCreateHeap`).
    pub fn apu_create_heap(
        &mut self,
        initial_size: u32,
        maximum_size: u32,
        recorder: &FlightRecorder,
    ) -> Result<(), RexsError> {
        if maximum_size == 0 || initial_size > maximum_size {
            return Err(RexsError::invalid_input(
                "hle::audio_apu",
                "ApuCreateHeap requires 0 < maximum_size and initial_size <= maximum_size",
            ));
        }
        self.heap = Some(ApuHeapState {
            initial_size,
            max_size: maximum_size,
            used_bytes: 0,
            next_va: 0x0000_0200_0000_0000,
            next_apu: 0x1000_0000,
            allocations: BTreeMap::new(),
            apu_to_va: BTreeMap::new(),
        });
        recorder.record_hle_call(ACPHAL_DLL, "ApuCreateHeap", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert(
            "initial_size".to_owned(),
            TelemetryValue::U64(u64::from(initial_size)),
        );
        fields.insert(
            "maximum_size".to_owned(),
            TelemetryValue::U64(u64::from(maximum_size)),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.apu_create_heap",
            None,
            format!("ApuCreateHeap(init={initial_size} B, max={maximum_size} B)"),
            fields,
        );
        Ok(())
    }

    /// Allocates aligned memory in the APU virtual heap (`ApuAlloc`).
    pub fn apu_alloc(
        &mut self,
        size: u32,
        alignment: u32,
        flags: u32,
        recorder: &FlightRecorder,
    ) -> Result<ApuAllocation, RexsError> {
        let heap = self.heap.as_mut().ok_or_else(|| {
            RexsError::new(
                ErrorKind::InvalidInput,
                "hle::audio_apu",
                "ApuAlloc called before ApuCreateHeap",
            )
        })?;
        if size == 0 {
            return Err(RexsError::invalid_input(
                "hle::audio_apu",
                "ApuAlloc size must be > 0",
            ));
        }
        let align = alignment.max(64).next_power_of_two();
        let aligned_size = align_up_u32(size, align);
        if heap.used_bytes.saturating_add(aligned_size) > heap.max_size {
            return Err(RexsError::new(
                ErrorKind::BudgetExhausted,
                "hle::audio_apu",
                "ApuAlloc exceeds APU heap maximum_size",
            ));
        }

        let va = align_up_u64(heap.next_va, u64::from(align));
        let apu = align_up_u32(heap.next_apu, align);
        heap.next_va = va.saturating_add(u64::from(aligned_size.max(4096)));
        heap.next_apu = apu.saturating_add(aligned_size.max(4096));
        heap.used_bytes = heap.used_bytes.saturating_add(aligned_size);

        let alloc = ApuAllocation {
            virtual_addr: va,
            apu_addr: apu,
            size_bytes: aligned_size,
            alignment: align,
            flags,
        };
        heap.allocations.insert(va, alloc);
        heap.apu_to_va.insert(apu, va);

        recorder.record_memory_alloc(
            TelemetryMemoryClass::HostMappedDynamic,
            u64::from(aligned_size),
        );
        recorder.record_hle_call(ACPHAL_DLL, "ApuAlloc", HleCallDisposition::Handled);
        Ok(alloc)
    }

    /// Frees an APU heap allocation (`ApuFree`).
    pub fn apu_free(
        &mut self,
        virtual_addr: u64,
        recorder: &FlightRecorder,
    ) -> Result<(), RexsError> {
        let heap = self.heap.as_mut().ok_or_else(|| {
            RexsError::invalid_input("hle::audio_apu", "ApuFree called without active APU heap")
        })?;
        let entry = heap.allocations.remove(&virtual_addr).ok_or_else(|| {
            RexsError::invalid_input(
                "hle::audio_apu",
                format!("unknown APU virtual address 0x{virtual_addr:012x}"),
            )
        })?;
        heap.apu_to_va.remove(&entry.apu_addr);
        heap.used_bytes = heap.used_bytes.saturating_sub(entry.size_bytes);
        recorder.record_memory_free(
            TelemetryMemoryClass::HostMappedDynamic,
            u64::from(entry.size_bytes),
        );
        recorder.record_hle_call(ACPHAL_DLL, "ApuFree", HleCallDisposition::Handled);
        Ok(())
    }

    /// Returns `true` if `virtual_addr` falls inside a live APU allocation (`ApuIsVirtualAddressValid`).
    #[must_use]
    pub fn apu_is_virtual_address_valid(
        &self,
        virtual_addr: u64,
        recorder: &FlightRecorder,
    ) -> bool {
        recorder.record_hle_call(
            ACPHAL_DLL,
            "ApuIsVirtualAddressValid",
            HleCallDisposition::Handled,
        );
        self.find_by_va(virtual_addr).is_some()
    }

    /// Maps a guest virtual address to its APU bus address (`ApuMapVirtualAddress`).
    pub fn apu_map_virtual_address(
        &self,
        virtual_addr: u64,
        recorder: &FlightRecorder,
    ) -> Result<u32, RexsError> {
        let entry = self.find_by_va(virtual_addr).ok_or_else(|| {
            RexsError::invalid_input(
                "hle::audio_apu",
                format!("ApuMapVirtualAddress: unmapped VA 0x{virtual_addr:012x}"),
            )
        })?;
        let offset = (virtual_addr - entry.virtual_addr) as u32;
        recorder.record_hle_call(
            ACPHAL_DLL,
            "ApuMapVirtualAddress",
            HleCallDisposition::Handled,
        );
        Ok(entry.apu_addr.saturating_add(offset))
    }

    /// Maps an APU bus address back to its guest virtual address (`ApuMapApuAddress`).
    pub fn apu_map_apu_address(
        &self,
        apu_addr: u32,
        recorder: &FlightRecorder,
    ) -> Result<u64, RexsError> {
        let heap = self.heap.as_ref().ok_or_else(|| {
            RexsError::invalid_input("hle::audio_apu", "ApuMapApuAddress without active APU heap")
        })?;
        let found = heap
            .allocations
            .values()
            .find(|a| apu_addr >= a.apu_addr && apu_addr < a.apu_addr.saturating_add(a.size_bytes));
        let entry = found.ok_or_else(|| {
            RexsError::invalid_input(
                "hle::audio_apu",
                format!("ApuMapApuAddress: unmapped APU addr 0x{apu_addr:08x}"),
            )
        })?;
        let offset = u64::from(apu_addr - entry.apu_addr);
        recorder.record_hle_call(ACPHAL_DLL, "ApuMapApuAddress", HleCallDisposition::Handled);
        Ok(entry.virtual_addr.saturating_add(offset))
    }

    fn find_by_va(&self, va: u64) -> Option<&ApuAllocation> {
        let heap = self.heap.as_ref()?;
        heap.allocations.values().find(|a| {
            va >= a.virtual_addr && va < a.virtual_addr.saturating_add(u64::from(a.size_bytes))
        })
    }

    // ---- AcpHal.dll: Shape Contexts ----

    /// Creates an ACP HAL instance (`AcpHalCreate`).
    pub fn acp_hal_create(&mut self, recorder: &FlightRecorder) -> AcpHalHandle {
        let handle = AcpHalHandle(self.alloc_id());
        self.acp_hal_instances.insert(
            handle,
            AcpHalInstance {
                next_pool_id: 1,
                shape_pools: BTreeMap::new(),
            },
        );
        recorder.record_hle_call(ACPHAL_DLL, "AcpHalCreate", HleCallDisposition::Handled);
        handle
    }

    /// Allocates ACP shape contexts (`AcpHalAllocateShapeContexts`).
    pub fn acp_hal_allocate_shape_contexts(
        &mut self,
        handle: AcpHalHandle,
        count: u32,
        recorder: &FlightRecorder,
    ) -> Result<AcpShapeContextPool, RexsError> {
        if count == 0 {
            return Err(RexsError::invalid_input(
                "hle::audio_apu",
                "AcpHalAllocateShapeContexts count must be > 0",
            ));
        }
        let inst = self.acp_hal_instances.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
                "hle::audio_apu",
                format!("unknown AcpHalHandle {}", handle.0),
            )
        })?;
        let pool_id = inst.next_pool_id;
        inst.next_pool_id += 1;
        let pool = AcpShapeContextPool {
            pool_id,
            count,
            base_apu_addr: 0x2000_0000u32.saturating_add((pool_id as u32) * 0x10000),
        };
        inst.shape_pools.insert(pool_id, pool);
        recorder.record_hle_call(
            ACPHAL_DLL,
            "AcpHalAllocateShapeContexts",
            HleCallDisposition::Handled,
        );
        Ok(pool)
    }

    /// Releases previously allocated ACP shape contexts (`AcpHalReleaseShapeContexts`).
    pub fn acp_hal_release_shape_contexts(
        &mut self,
        handle: AcpHalHandle,
        pool_id: u64,
        recorder: &FlightRecorder,
    ) -> Result<(), RexsError> {
        let inst = self.acp_hal_instances.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
                "hle::audio_apu",
                format!("unknown AcpHalHandle {}", handle.0),
            )
        })?;
        if inst.shape_pools.remove(&pool_id).is_none() {
            return Err(RexsError::invalid_input(
                "hle::audio_apu",
                format!("unknown shape context pool {pool_id}"),
            ));
        }
        recorder.record_hle_call(
            ACPHAL_DLL,
            "AcpHalReleaseShapeContexts",
            HleCallDisposition::Handled,
        );
        Ok(())
    }

    // ---- xapu.dll: APU Command & Result Queue ----

    /// Opens an XAPU command queue connection (`XApuConnect`).
    pub fn xapu_connect(&mut self, recorder: &FlightRecorder) -> XApuConnectionHandle {
        let handle = XApuConnectionHandle(self.alloc_id());
        self.xapu_connections
            .insert(handle, XApuConnectionState::default());
        recorder.record_hle_call(XAPU_DLL, "XApuConnect", HleCallDisposition::Handled);
        handle
    }

    /// Enqueues an XAPU command and produces a deterministic completion result (`XApuEnqueueCommand`).
    pub fn xapu_enqueue_command(
        &mut self,
        handle: XApuConnectionHandle,
        cmd: XApuCommand,
        recorder: &FlightRecorder,
    ) -> Result<(), RexsError> {
        let conn = self.xapu_connections.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
                "hle::audio_apu",
                format!("unknown XApuConnectionHandle {}", handle.0),
            )
        })?;
        conn.enqueued_total += 1;
        conn.results.push_back(XApuResult {
            command_id: cmd.command_id,
            opcode: cmd.opcode,
            status_code: 0,
        });
        recorder.record_hle_call(XAPU_DLL, "XApuEnqueueCommand", HleCallDisposition::Handled);
        Ok(())
    }

    /// Queries the number of completed XAPU results ready to dequeue (`XApuGetResultCount`).
    pub fn xapu_get_result_count(
        &self,
        handle: XApuConnectionHandle,
        recorder: &FlightRecorder,
    ) -> Result<usize, RexsError> {
        let conn = self.xapu_connections.get(&handle).ok_or_else(|| {
            RexsError::invalid_input(
                "hle::audio_apu",
                format!("unknown XApuConnectionHandle {}", handle.0),
            )
        })?;
        recorder.record_hle_call(XAPU_DLL, "XApuGetResultCount", HleCallDisposition::Handled);
        Ok(conn.results.len())
    }

    /// Dequeues the oldest completed XAPU result (`XApuDequeueResult`).
    pub fn xapu_dequeue_result(
        &mut self,
        handle: XApuConnectionHandle,
        recorder: &FlightRecorder,
    ) -> Result<Option<XApuResult>, RexsError> {
        let conn = self.xapu_connections.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
                "hle::audio_apu",
                format!("unknown XApuConnectionHandle {}", handle.0),
            )
        })?;
        recorder.record_hle_call(XAPU_DLL, "XApuDequeueResult", HleCallDisposition::Handled);
        Ok(conn.results.pop_front())
    }

    /// Closes an XAPU connection (`XApuDisconnect`).
    pub fn xapu_disconnect(
        &mut self,
        handle: XApuConnectionHandle,
        recorder: &FlightRecorder,
    ) -> Result<(), RexsError> {
        if self.xapu_connections.remove(&handle).is_none() {
            return Err(RexsError::invalid_input(
                "hle::audio_apu",
                format!("unknown XApuConnectionHandle {}", handle.0),
            ));
        }
        recorder.record_hle_call(XAPU_DLL, "XApuDisconnect", HleCallDisposition::Handled);
        Ok(())
    }

    // ---- chad.dll: Hardware DSP Stream Sessions ----

    /// Connects to the DSP engine with a stream limit (`XDspConnectWithMaximumStreamLimit`).
    pub fn xdsp_connect(
        &mut self,
        max_streams: u32,
        recorder: &FlightRecorder,
    ) -> Result<XDspConnectionHandle, RexsError> {
        if max_streams == 0 {
            return Err(RexsError::invalid_input(
                "hle::audio_apu",
                "XDspConnectWithMaximumStreamLimit requires max_streams > 0",
            ));
        }
        let handle = XDspConnectionHandle(self.alloc_id());
        self.xdsp_sessions.insert(
            handle,
            XDspSessionState {
                max_streams,
                active_streams: BTreeMap::new(),
                submitted_commands: 0,
            },
        );
        recorder.record_hle_call(
            CHAD_DLL,
            "XDspConnectWithMaximumStreamLimit",
            HleCallDisposition::Handled,
        );
        Ok(handle)
    }

    /// Activates a DSP stream index (`XDspActivate`).
    pub fn xdsp_activate(
        &mut self,
        handle: XDspConnectionHandle,
        stream_id: u32,
        recorder: &FlightRecorder,
    ) -> Result<(), RexsError> {
        let sess = self.xdsp_sessions.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
                "hle::audio_apu",
                format!("unknown XDspConnectionHandle {}", handle.0),
            )
        })?;
        if stream_id >= sess.max_streams {
            return Err(RexsError::invalid_input(
                "hle::audio_apu",
                format!(
                    "DSP stream_id {stream_id} exceeds max_streams {}",
                    sess.max_streams
                ),
            ));
        }
        sess.active_streams.entry(stream_id).or_insert(0);
        recorder.record_hle_call(CHAD_DLL, "XDspActivate", HleCallDisposition::Handled);
        Ok(())
    }

    /// Submits a command packet to an active DSP stream (`XDspSubmitCommand`).
    pub fn xdsp_submit_command(
        &mut self,
        handle: XDspConnectionHandle,
        stream_id: u32,
        recorder: &FlightRecorder,
    ) -> Result<u64, RexsError> {
        let sess = self.xdsp_sessions.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
                "hle::audio_apu",
                format!("unknown XDspConnectionHandle {}", handle.0),
            )
        })?;
        let count = sess.active_streams.get_mut(&stream_id).ok_or_else(|| {
            RexsError::invalid_input(
                "hle::audio_apu",
                format!("DSP stream {stream_id} is not active"),
            )
        })?;
        *count += 1;
        sess.submitted_commands += 1;
        recorder.record_hle_call(CHAD_DLL, "XDspSubmitCommand", HleCallDisposition::Handled);
        Ok(sess.submitted_commands)
    }

    /// Deactivates a DSP stream (`XDspDeactivate`).
    pub fn xdsp_deactivate(
        &mut self,
        handle: XDspConnectionHandle,
        stream_id: u32,
        recorder: &FlightRecorder,
    ) -> Result<(), RexsError> {
        let sess = self.xdsp_sessions.get_mut(&handle).ok_or_else(|| {
            RexsError::invalid_input(
                "hle::audio_apu",
                format!("unknown XDspConnectionHandle {}", handle.0),
            )
        })?;
        sess.active_streams.remove(&stream_id);
        recorder.record_hle_call(CHAD_DLL, "XDspDeactivate", HleCallDisposition::Handled);
        Ok(())
    }

    /// Disconnects a DSP session (`XDspDisconnect`).
    pub fn xdsp_disconnect(
        &mut self,
        handle: XDspConnectionHandle,
        recorder: &FlightRecorder,
    ) -> Result<(), RexsError> {
        if self.xdsp_sessions.remove(&handle).is_none() {
            return Err(RexsError::invalid_input(
                "hle::audio_apu",
                format!("unknown XDspConnectionHandle {}", handle.0),
            ));
        }
        recorder.record_hle_call(CHAD_DLL, "XDspDisconnect", HleCallDisposition::Handled);
        Ok(())
    }

    #[must_use]
    pub fn heap_used_bytes(&self) -> u32 {
        self.heap.as_ref().map_or(0, |h| h.used_bytes)
    }

    #[must_use]
    pub fn heap_initial_size(&self) -> u32 {
        self.heap.as_ref().map_or(0, |h| h.initial_size)
    }
}

#[must_use]
const fn align_up_u32(val: u32, align: u32) -> u32 {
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

#[must_use]
const fn align_up_u64(val: u64, align: u64) -> u64 {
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
    use rexs_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-audio-apu",
            "ReXS",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn apu_heap_acphal_xapu_and_chad_dsp_lifecycle() {
        let rec = test_recorder();
        let mut apu = AudioApuRuntime::new();

        apu.apu_create_heap(1024 * 1024, 16 * 1024 * 1024, &rec)
            .expect("create heap");
        assert_eq!(apu.heap_initial_size(), 1024 * 1024);

        let alloc = apu.apu_alloc(4096, 256, 0, &rec).expect("apu alloc");
        assert!(apu.apu_is_virtual_address_valid(alloc.virtual_addr + 128, &rec));
        let mapped_apu = apu
            .apu_map_virtual_address(alloc.virtual_addr + 128, &rec)
            .expect("map va");
        assert_eq!(mapped_apu, alloc.apu_addr + 128);
        let mapped_va = apu.apu_map_apu_address(mapped_apu, &rec).expect("map apu");
        assert_eq!(mapped_va, alloc.virtual_addr + 128);

        let hal = apu.acp_hal_create(&rec);
        let pool = apu
            .acp_hal_allocate_shape_contexts(hal, 8, &rec)
            .expect("shape pool");
        assert_eq!(pool.count, 8);
        apu.acp_hal_release_shape_contexts(hal, pool.pool_id, &rec)
            .expect("release shape pool");

        let xapu = apu.xapu_connect(&rec);
        apu.xapu_enqueue_command(
            xapu,
            XApuCommand {
                opcode: 1,
                command_id: 42,
                payload_bytes: 64,
            },
            &rec,
        )
        .expect("enqueue");
        assert_eq!(apu.xapu_get_result_count(xapu, &rec).unwrap(), 1);
        let res = apu.xapu_dequeue_result(xapu, &rec).unwrap().unwrap();
        assert_eq!(res.command_id, 42);
        assert_eq!(res.status_code, 0);
        apu.xapu_disconnect(xapu, &rec).expect("disconnect");

        let dsp = apu.xdsp_connect(16, &rec).expect("dsp connect");
        apu.xdsp_activate(dsp, 0, &rec).expect("dsp activate");
        let cmd_seq = apu.xdsp_submit_command(dsp, 0, &rec).expect("dsp submit");
        assert_eq!(cmd_seq, 1);
        apu.xdsp_deactivate(dsp, 0, &rec).expect("dsp deactivate");
        apu.xdsp_disconnect(dsp, &rec).expect("dsp disconnect");

        apu.apu_free(alloc.virtual_addr, &rec).expect("apu free");
        assert_eq!(apu.heap_used_bytes(), 0);
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }
}
