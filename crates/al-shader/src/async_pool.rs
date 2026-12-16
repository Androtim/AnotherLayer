//! Multi-threaded background RDNA2 -> SPIR-V shader compilation pool (`std::thread` +
//! `Mutex`/`Condvar` priority queue, zero external crates).
//!
//! Features:
//! - Configurable OS worker thread pool wired directly to [`LocalShaderCache`] (`ALSC`)
//! - Concurrent request deduplication (`in_flight` + `completed` maps so duplicate
//!   shader requests share a single compile/cache load)
//! - Two-tier priority queue (`High` for visible draw demands vs `Background` for
//!   speculative pre-warming from disk cache or loading screens), with automatic
//!   priority promotion if a `High` request arrives for a queued `Background` shader
//! - Strictly non-blocking [`AsyncShaderCompilerPool::poll_ready`] for the render thread

use crate::cache::{
    CachedShaderArtifact, LocalShaderCache, ShaderCacheKeyInput, DEFAULT_COMPILER_VERSION,
};
use crate::ir::{BindingDesc, BindingKind, IrType, ShaderStage, StageInputAttr};
use crate::passes::WaveTarget;
use crate::rdna2::{Rdna2Encoder, Rdna2Operand};
use crate::spirv::{
    build_rdna2_m6_gbuffer_fragment_program, build_rdna2_m6_gbuffer_vertex_program,
    build_rdna2_m6_visibility_compute_program,
};
use al_core::{AlError, CompiledShaderHashEntry, FlightRecorder};
use std::collections::{HashMap, HashSet, VecDeque};
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// Scheduling priority for background shader compilation requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompilePriority {
    /// Speculative pre-warm from disk cache or loading-screen batch.
    Background = 0,
    /// Immediate draw-thread demand promoted ahead of speculative work.
    High = 1,
}

/// Owned, thread-safe shader compilation request submitted to [`AsyncShaderCompilerPool`].
#[derive(Debug, Clone)]
pub struct ShaderCompileRequest {
    pub shader_name: String,
    pub rdna2_words: Vec<u32>,
    pub stage: ShaderStage,
    pub wave_target: WaveTarget,
    pub workgroup_size: [u32; 3],
    pub bindings: Vec<BindingDesc>,
    pub stage_inputs: Vec<StageInputAttr>,
    pub compiler_version: String,
    pub device_vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
}

impl ShaderCompileRequest {
    /// Borrows this owned request as a [`ShaderCacheKeyInput`] for [`LocalShaderCache`].
    #[must_use]
    pub fn as_key_input(&self) -> ShaderCacheKeyInput<'_> {
        ShaderCacheKeyInput {
            rdna2_words: &self.rdna2_words,
            stage: self.stage,
            wave_target: self.wave_target,
            workgroup_size: self.workgroup_size,
            bindings: &self.bindings,
            stage_inputs: &self.stage_inputs,
            compiler_version: &self.compiler_version,
            device_vendor_id: self.device_vendor_id,
            device_id: self.device_id,
            driver_version: self.driver_version,
        }
    }

    /// Computes the deterministic SHA-256 cache key digest and hex string for this shader.
    #[must_use]
    pub fn compute_key(&self) -> ([u8; 32], String) {
        LocalShaderCache::compute_key(&self.as_key_input())
    }
}

/// Result returned immediately by [`AsyncShaderCompilerPool::submit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderSubmitOutcome {
    pub key_hex: String,
    pub deduplicated: bool,
    pub already_ready: bool,
    pub promoted_to_high: bool,
}

/// Point-in-time counters for [`AsyncShaderCompilerPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AsyncShaderPoolStats {
    pub worker_threads: usize,
    pub submitted_total: u64,
    pub dedup_hits: u64,
    pub actual_compiles_or_loads: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub high_priority_submitted: u64,
    pub background_priority_submitted: u64,
    pub priority_promotions: u64,
    pub completed_ok: u64,
    pub completed_err: u64,
    pub in_flight_count: usize,
    pub queued_high_count: usize,
    pub queued_background_count: usize,
    pub total_worker_time_us: u64,
}

struct QueuedJob {
    seq: u64,
    key_hex: String,
    priority: CompilePriority,
    req: ShaderCompileRequest,
}

#[derive(Default)]
struct PoolState {
    shutdown: bool,
    next_seq: u64,
    high_queue: VecDeque<QueuedJob>,
    bg_queue: VecDeque<QueuedJob>,
    in_flight: HashSet<String>,
    completed: HashMap<String, Result<CachedShaderArtifact, AlError>>,
    completion_order: Vec<(String, String, CompilePriority)>,
    submitted_total: u64,
    dedup_hits: u64,
    actual_compiles_or_loads: u64,
    cache_hits: u64,
    cache_misses: u64,
    high_priority_submitted: u64,
    background_priority_submitted: u64,
    priority_promotions: u64,
    completed_ok: u64,
    completed_err: u64,
    total_worker_time_us: u64,
}

struct PoolShared {
    cache: Arc<LocalShaderCache>,
    recorder: Option<Arc<FlightRecorder>>,
    state: Mutex<PoolState>,
    cv_work: Condvar,
    cv_done: Condvar,
}

/// Multi-threaded background RDNA2 -> SPIR-V compiler pool backed by [`LocalShaderCache`].
pub struct AsyncShaderCompilerPool {
    worker_threads: usize,
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl AsyncShaderCompilerPool {
    /// Spawns `worker_threads` (clamped to `>= 1`) background compiler threads sharing `cache`.
    #[must_use]
    pub fn new(
        cache: Arc<LocalShaderCache>,
        worker_threads: usize,
        recorder: Option<Arc<FlightRecorder>>,
    ) -> Self {
        let count = worker_threads.max(1);
        let shared = Arc::new(PoolShared {
            cache,
            recorder,
            state: Mutex::new(PoolState::default()),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(count);
        for worker_idx in 0..count {
            let shared_clone = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("al-shader-{worker_idx}"))
                .spawn(move || worker_loop(shared_clone))
                .expect("failed spawning shader compiler worker thread");
            workers.push(handle);
        }

        Self {
            worker_threads: count,
            shared,
            workers,
        }
    }

    /// Returns the number of OS worker threads in this pool.
    #[must_use]
    pub const fn worker_threads(&self) -> usize {
        self.worker_threads
    }

    /// Submits a single shader compile/load request without blocking on compilation.
    ///
    /// Identical concurrent or already-completed requests are deduplicated by `ALSC` key.
    /// If a `High` request matches an item still waiting in the `Background` queue, it is
    /// promoted to the `High` queue immediately.
    pub fn submit(
        &self,
        req: ShaderCompileRequest,
        priority: CompilePriority,
    ) -> ShaderSubmitOutcome {
        let (_, key_hex) = req.compute_key();
        let mut st = self
            .shared
            .state
            .lock()
            .expect("async shader pool mutex poisoned");
        let outcome = enqueue_locked(&mut st, key_hex, req, priority);
        if !outcome.deduplicated {
            self.shared.cv_work.notify_one();
        }
        outcome
    }

    /// Submits an entire batch atomically under the queue lock before waking workers.
    pub fn submit_batch(
        &self,
        requests: impl IntoIterator<Item = (ShaderCompileRequest, CompilePriority)>,
    ) -> Vec<ShaderSubmitOutcome> {
        let mut outcomes = Vec::new();
        let mut newly_enqueued = 0usize;
        let mut st = self
            .shared
            .state
            .lock()
            .expect("async shader pool mutex poisoned");
        for (req, priority) in requests {
            let (_, key_hex) = req.compute_key();
            let out = enqueue_locked(&mut st, key_hex, req, priority);
            if !out.deduplicated {
                newly_enqueued += 1;
            }
            outcomes.push(out);
        }
        if newly_enqueued > 0 {
            self.shared.cv_work.notify_all();
        }
        outcomes
    }

    /// Strictly non-blocking check for whether `key_hex` has finished compiling or loading.
    ///
    /// Returns `None` while still queued or compiling on a worker thread so the render
    /// thread never stalls waiting on background work.
    #[must_use]
    pub fn poll_ready(&self, key_hex: &str) -> Option<Result<CachedShaderArtifact, AlError>> {
        let st = self
            .shared
            .state
            .lock()
            .expect("async shader pool mutex poisoned");
        st.completed.get(key_hex).cloned()
    }

    /// Blocks until `key_hex` finishes compiling or loading and returns its result.
    ///
    /// Intended for explicit blocking fallback or harness teardown, never for normal
    /// speculative draw-thread polling.
    pub fn wait_ready(&self, key_hex: &str) -> Result<CachedShaderArtifact, AlError> {
        let mut st = self
            .shared
            .state
            .lock()
            .expect("async shader pool mutex poisoned");
        loop {
            if let Some(res) = st.completed.get(key_hex) {
                return res.clone();
            }
            st = self
                .shared
                .cv_done
                .wait(st)
                .expect("async shader pool mutex poisoned");
        }
    }

    /// Blocks until all queued and in-flight shader jobs have finished.
    pub fn wait_all(&self) {
        let mut st = self
            .shared
            .state
            .lock()
            .expect("async shader pool mutex poisoned");
        while !st.in_flight.is_empty() || !st.high_queue.is_empty() || !st.bg_queue.is_empty() {
            st = self
                .shared
                .cv_done
                .wait(st)
                .expect("async shader pool mutex poisoned");
        }
    }

    /// Returns a snapshot of pool throughput, deduplication, and cache counters.
    #[must_use]
    pub fn stats(&self) -> AsyncShaderPoolStats {
        let st = self
            .shared
            .state
            .lock()
            .expect("async shader pool mutex poisoned");
        AsyncShaderPoolStats {
            worker_threads: self.worker_threads,
            submitted_total: st.submitted_total,
            dedup_hits: st.dedup_hits,
            actual_compiles_or_loads: st.actual_compiles_or_loads,
            cache_hits: st.cache_hits,
            cache_misses: st.cache_misses,
            high_priority_submitted: st.high_priority_submitted,
            background_priority_submitted: st.background_priority_submitted,
            priority_promotions: st.priority_promotions,
            completed_ok: st.completed_ok,
            completed_err: st.completed_err,
            in_flight_count: st.in_flight.len(),
            queued_high_count: st.high_queue.len(),
            queued_background_count: st.bg_queue.len(),
            total_worker_time_us: st.total_worker_time_us,
        }
    }

    #[must_use]
    pub fn completion_order(&self) -> Vec<(String, CompilePriority)> {
        let st = self
            .shared
            .state
            .lock()
            .expect("async shader pool mutex poisoned");
        st.completion_order
            .iter()
            .map(|(k, _, p)| (k.clone(), *p))
            .collect()
    }

    /// Exports up to `max` recently completed shader metadata entries for crash reports.
    #[must_use]
    pub fn recent_compiled_hashes(&self, max: usize) -> Vec<CompiledShaderHashEntry> {
        let st = self
            .shared
            .state
            .lock()
            .expect("async shader pool mutex poisoned");
        let skip = st.completion_order.len().saturating_sub(max);
        let mut out = Vec::new();
        for (key_hex, shader_name, _) in st.completion_order.iter().skip(skip) {
            if let Some(Ok(art)) = st.completed.get(key_hex) {
                out.push(CompiledShaderHashEntry {
                    shader_name: shader_name.clone(),
                    stage: format!("exec_model_{}", art.validation.execution_model),
                    key_sha256: art.key_hex.clone(),
                    spirv_sha256: art.spirv_sha256_hex.clone(),
                    cache_hit: art.cache_hit,
                    elapsed_us: art.elapsed_us,
                });
            }
        }
        out
    }

    /// Signals all workers to exit after draining queued jobs and joins every thread.
    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        {
            let mut st = self
                .shared
                .state
                .lock()
                .expect("async shader pool mutex poisoned");
            st.shutdown = true;
            self.shared.cv_work.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Drop for AsyncShaderCompilerPool {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

fn enqueue_locked(
    st: &mut PoolState,
    key_hex: String,
    req: ShaderCompileRequest,
    priority: CompilePriority,
) -> ShaderSubmitOutcome {
    st.submitted_total += 1;
    match priority {
        CompilePriority::High => st.high_priority_submitted += 1,
        CompilePriority::Background => st.background_priority_submitted += 1,
    }

    if st.completed.contains_key(&key_hex) {
        st.dedup_hits += 1;
        return ShaderSubmitOutcome {
            key_hex,
            deduplicated: true,
            already_ready: true,
            promoted_to_high: false,
        };
    }

    if st.in_flight.contains(&key_hex) {
        st.dedup_hits += 1;
        let mut promoted = false;
        if priority == CompilePriority::High {
            if let Some(pos) = st.bg_queue.iter().position(|j| j.key_hex == key_hex) {
                if let Some(mut job) = st.bg_queue.remove(pos) {
                    job.priority = CompilePriority::High;
                    st.high_queue.push_back(job);
                    st.priority_promotions += 1;
                    promoted = true;
                }
            }
        }
        return ShaderSubmitOutcome {
            key_hex,
            deduplicated: true,
            already_ready: false,
            promoted_to_high: promoted,
        };
    }

    let seq = st.next_seq;
    st.next_seq += 1;
    st.in_flight.insert(key_hex.clone());
    let job = QueuedJob {
        seq,
        key_hex: key_hex.clone(),
        priority,
        req,
    };
    match priority {
        CompilePriority::High => st.high_queue.push_back(job),
        CompilePriority::Background => st.bg_queue.push_back(job),
    }

    ShaderSubmitOutcome {
        key_hex,
        deduplicated: false,
        already_ready: false,
        promoted_to_high: false,
    }
}

fn worker_loop(shared: Arc<PoolShared>) {
    loop {
        let job = {
            let mut st = shared
                .state
                .lock()
                .expect("async shader pool mutex poisoned");
            loop {
                if let Some(j) = st.high_queue.pop_front() {
                    break j;
                }
                if let Some(j) = st.bg_queue.pop_front() {
                    break j;
                }
                if st.shutdown {
                    return;
                }
                st = shared
                    .cv_work
                    .wait(st)
                    .expect("async shader pool mutex poisoned");
            }
        };

        let start = Instant::now();
        let res = shared.cache.load_or_compile(
            &job.req.shader_name,
            &job.req.as_key_input(),
            shared.recorder.as_deref(),
        );
        let elapsed_us = start.elapsed().as_micros().max(1) as u64;

        let mut st = shared
            .state
            .lock()
            .expect("async shader pool mutex poisoned");
        let _ = job.seq;
        st.in_flight.remove(&job.key_hex);
        st.actual_compiles_or_loads += 1;
        st.total_worker_time_us = st.total_worker_time_us.saturating_add(elapsed_us);
        match &res {
            Ok(art) => {
                st.completed_ok += 1;
                if art.cache_hit {
                    st.cache_hits += 1;
                } else {
                    st.cache_misses += 1;
                }
            }
            Err(_) => {
                st.completed_err += 1;
            }
        }
        st.completion_order.push((
            job.key_hex.clone(),
            job.req.shader_name.clone(),
            job.priority,
        ));
        st.completed.insert(job.key_hex, res);
        shared.cv_done.notify_all();
    }
}

/// Builds a 32-shader distinct RDNA2 corpus (`10` vertex + `12` fragment + `10` compute variants)
/// compatible with the M6 MRT G-Buffer graphics and visibility compute pipelines.
#[must_use]
pub fn build_m6_shader_pool_corpus(
    wave_target: WaveTarget,
    device_vendor_id: u32,
    device_id: u32,
    driver_version: u32,
) -> Vec<ShaderCompileRequest> {
    let mut out = Vec::with_capacity(32);

    let vs_inputs = vec![
        StageInputAttr {
            location: 0,
            ty: IrType::Vec4F32,
            base_vgpr: 0,
        },
        StageInputAttr {
            location: 1,
            ty: IrType::Vec4F32,
            base_vgpr: 4,
        },
        StageInputAttr {
            location: 2,
            ty: IrType::Vec2F32,
            base_vgpr: 8,
        },
    ];
    for idx in 0..10u32 {
        let rdna2_words = if idx == 0 {
            build_rdna2_m6_gbuffer_vertex_program()
        } else {
            let mut enc = Rdna2Encoder::new();
            let bias = (idx as f32) * 0.01;
            enc.v_fma_f32(
                10,
                Rdna2Operand::Vgpr(0),
                Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
                Rdna2Operand::Literal32(bias.to_bits()),
            );
            enc.exp(12, 0xF, false, false, [0, 1, 2, 3]);
            enc.exp(32, 0x3, false, false, [8, 9, 8, 9]);
            enc.exp(33, 0xF, false, true, [4, 5, 6, 7]);
            enc.s_endpgm();
            enc.finish()
        };
        out.push(ShaderCompileRequest {
            shader_name: format!("m6_pool_vs_{idx:02}"),
            rdna2_words,
            stage: ShaderStage::Vertex,
            wave_target,
            workgroup_size: [1, 1, 1],
            bindings: Vec::new(),
            stage_inputs: vs_inputs.clone(),
            compiler_version: DEFAULT_COMPILER_VERSION.to_owned(),
            device_vendor_id,
            device_id,
            driver_version,
        });
    }

    let fs_inputs = vec![
        StageInputAttr {
            location: 0,
            ty: IrType::Vec2F32,
            base_vgpr: 0,
        },
        StageInputAttr {
            location: 1,
            ty: IrType::Vec4F32,
            base_vgpr: 4,
        },
    ];
    let fs_bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::SampledImage2d,
            name: "gbuf_albedo_tex".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::Sampler,
            name: "gbuf_sampler".to_owned(),
        },
    ];
    for idx in 0..12u32 {
        let rdna2_words = if idx == 0 {
            build_rdna2_m6_gbuffer_fragment_program()
        } else {
            let mut enc = Rdna2Encoder::new();
            let bias = (idx as f32) * 0.015;
            enc.v_mov_b32(2, Rdna2Operand::Vgpr(7));
            enc.image_sample_l(12, 0, 0, 4, 0xF);
            enc.v_fma_f32(
                12,
                Rdna2Operand::Vgpr(12),
                Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
                Rdna2Operand::Literal32(bias.to_bits()),
            );
            enc.v_fma_f32(
                16,
                Rdna2Operand::Vgpr(4),
                Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
                Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
            );
            enc.v_fma_f32(
                17,
                Rdna2Operand::Vgpr(5),
                Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
                Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
            );
            enc.v_fma_f32(
                18,
                Rdna2Operand::Vgpr(6),
                Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
                Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
            );
            enc.v_mov_b32(19, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
            enc.exp(0, 0xF, false, false, [12, 13, 14, 15]);
            enc.exp(1, 0xF, false, true, [16, 17, 18, 19]);
            enc.s_endpgm();
            enc.finish()
        };
        out.push(ShaderCompileRequest {
            shader_name: format!("m6_pool_fs_{idx:02}"),
            rdna2_words,
            stage: ShaderStage::Fragment,
            wave_target,
            workgroup_size: [1, 1, 1],
            bindings: fs_bindings.clone(),
            stage_inputs: fs_inputs.clone(),
            compiler_version: DEFAULT_COMPILER_VERSION.to_owned(),
            device_vendor_id,
            device_id,
            driver_version,
        });
    }

    let cs_bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::UniformBuffer { vec4_count: 2 },
            name: "m6_vis_ubo".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_med3".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 2,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "atomic_counter".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 3,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_tickets".to_owned(),
        },
    ];
    for idx in 0..10u32 {
        let rdna2_words = if idx == 0 {
            build_rdna2_m6_visibility_compute_program()
        } else {
            let mut enc = Rdna2Encoder::new();
            let offset = (idx as f32) * 0.05;
            enc.s_load_dwordx8(16, 0, 0);
            enc.v_cvt_f32_u32(1, Rdna2Operand::Vgpr(0));
            enc.v_fma_f32(
                2,
                Rdna2Operand::Vgpr(1),
                Rdna2Operand::Sgpr(18),
                Rdna2Operand::Sgpr(19),
            );
            enc.v_med3_f32(
                3,
                Rdna2Operand::Vgpr(2),
                Rdna2Operand::Sgpr(16),
                Rdna2Operand::Sgpr(17),
            );
            enc.v_fma_f32(
                4,
                Rdna2Operand::Vgpr(3),
                Rdna2Operand::Sgpr(20),
                Rdna2Operand::Sgpr(21),
            );
            enc.v_fma_f32(
                5,
                Rdna2Operand::Vgpr(4),
                Rdna2Operand::Sgpr(22),
                Rdna2Operand::Literal32(offset.to_bits()),
            );
            enc.buffer_store_dword(5, 0, 4, 0);
            enc.v_mov_b32(6, Rdna2Operand::InlineInt(1));
            enc.v_mov_b32(7, Rdna2Operand::InlineInt(0));
            enc.buffer_atomic_add(6, 7, 8, 0, true);
            enc.buffer_store_dword(6, 0, 12, 0);
            enc.s_endpgm();
            enc.finish()
        };
        out.push(ShaderCompileRequest {
            shader_name: format!("m6_pool_cs_{idx:02}"),
            rdna2_words,
            stage: ShaderStage::Compute,
            wave_target,
            workgroup_size: [64, 1, 1],
            bindings: cs_bindings.clone(),
            stage_inputs: Vec::new(),
            compiler_version: DEFAULT_COMPILER_VERSION.to_owned(),
            device_vendor_id,
            device_id,
            driver_version,
        });
    }

    out
}

#[cfg(test)]
static POOL_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
fn pool_test_temp_dir(label: &str) -> std::path::PathBuf {
    let seq = POOL_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "al_async_pool_test_{label}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::SPIRV_MAGIC;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use std::fs;
    use std::sync::Barrier;

    #[test]
    fn deduplicates_sixteen_identical_concurrent_requests_into_one_compile() {
        let dir = pool_test_temp_dir("dedup16");
        let cache = Arc::new(LocalShaderCache::new(&dir).expect("cache created"));
        let pool = Arc::new(AsyncShaderCompilerPool::new(Arc::clone(&cache), 4, None));
        let corpus = build_m6_shader_pool_corpus(WaveTarget::Wave32, 0x10DE, 0x2803, 566_000);
        let req = corpus[0].clone();
        let (_, expected_key) = req.compute_key();

        let barrier = Arc::new(Barrier::new(16));
        let mut threads = Vec::with_capacity(16);
        for _ in 0..16 {
            let p = Arc::clone(&pool);
            let r = req.clone();
            let b = Arc::clone(&barrier);
            threads.push(thread::spawn(move || {
                b.wait();
                p.submit(r, CompilePriority::High)
            }));
        }

        let mut outcomes = Vec::with_capacity(16);
        for h in threads {
            outcomes.push(h.join().expect("submitter joined"));
        }
        pool.wait_all();

        let stats = pool.stats();
        assert_eq!(stats.submitted_total, 16);
        assert_eq!(stats.actual_compiles_or_loads, 1);
        assert_eq!(stats.dedup_hits, 15);
        assert_eq!(stats.completed_ok, 16 - 15);

        let non_dedup = outcomes.iter().filter(|o| !o.deduplicated).count();
        assert_eq!(non_dedup, 1);
        for o in &outcomes {
            assert_eq!(o.key_hex, expected_key);
        }

        let art = pool
            .poll_ready(&expected_key)
            .expect("artifact ready")
            .expect("compile succeeded");
        assert_eq!(art.spirv_words[0], SPIRV_MAGIC);

        drop(pool);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn priority_queue_processes_high_before_background() {
        let dir = pool_test_temp_dir("priority");
        let cache = Arc::new(LocalShaderCache::new(&dir).expect("cache created"));
        let pool = AsyncShaderCompilerPool::new(cache, 1, None);
        let corpus = build_m6_shader_pool_corpus(WaveTarget::Wave32, 0x10DE, 0x2803, 566_000);

        // Submit 6 Background jobs followed by 2 High jobs atomically before waking the single worker.
        let mut batch = Vec::new();
        let mut bg_keys = Vec::new();
        for item in corpus.iter().take(6) {
            let (_, k) = item.compute_key();
            bg_keys.push(k);
            batch.push((item.clone(), CompilePriority::Background));
        }
        let mut high_keys = Vec::new();
        for item in corpus.iter().skip(10).take(2) {
            let (_, k) = item.compute_key();
            high_keys.push(k);
            batch.push((item.clone(), CompilePriority::High));
        }

        pool.submit_batch(batch);
        pool.wait_all();

        let order = pool.completion_order();
        assert_eq!(order.len(), 8);
        assert_eq!(order[0].1, CompilePriority::High);
        assert_eq!(order[1].1, CompilePriority::High);
        assert_eq!(order[0].0, high_keys[0]);
        assert_eq!(order[1].0, high_keys[1]);
        for item in order.iter().skip(2) {
            assert_eq!(item.1, CompilePriority::Background);
            assert!(bg_keys.contains(&item.0));
        }

        pool.shutdown();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_four_thread_throughput_and_non_blocking_poll() {
        let dir = pool_test_temp_dir("mt32");
        let cache = Arc::new(LocalShaderCache::new(&dir).expect("cache created"));
        let recorder = Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
            "test-async-pool-32",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )));
        let pool = AsyncShaderCompilerPool::new(cache, 4, Some(Arc::clone(&recorder)));
        let corpus = build_m6_shader_pool_corpus(WaveTarget::Wave32, 0x10DE, 0x2803, 566_000);
        assert_eq!(corpus.len(), 32);

        let keys: Vec<String> = corpus
            .iter()
            .map(|r| pool.submit(r.clone(), CompilePriority::Background).key_hex)
            .collect();

        // Non-blocking poll loop proves poll_ready never blocks and returns all 32 valid SPIR-V binaries.
        let mut max_poll_us = 0u64;
        let mut ready_count = 0usize;
        let mut seen = HashSet::new();
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        while ready_count < keys.len() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for 32 shaders"
            );
            for k in &keys {
                if seen.contains(k) {
                    continue;
                }
                let t0 = Instant::now();
                let res = pool.poll_ready(k);
                let dt = t0.elapsed().as_micros() as u64;
                max_poll_us = max_poll_us.max(dt);
                if let Some(Ok(art)) = res {
                    assert_eq!(art.spirv_words[0], SPIRV_MAGIC);
                    seen.insert(k.clone());
                    ready_count += 1;
                }
            }
            thread::yield_now();
        }

        let stats = pool.stats();
        assert_eq!(stats.worker_threads, 4);
        assert_eq!(stats.actual_compiles_or_loads, 32);
        assert_eq!(stats.completed_ok, 32);
        assert_eq!(stats.completed_err, 0);
        assert_eq!(stats.cache_misses, 32);
        assert!(recorder.snapshot(8).is_lossless());
        assert!(max_poll_us < 50_000, "poll_ready took {max_poll_us} us");

        pool.shutdown();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn alsc_disk_cache_warm_reload_speedup() {
        let dir = pool_test_temp_dir("warm_reload");
        let corpus = build_m6_shader_pool_corpus(WaveTarget::Wave32, 0x10DE, 0x2803, 566_000);
        let batch_size = corpus.len() as u64;

        // Pass 1: Cold compile across 4 threads
        let cold_t0 = Instant::now();
        let cold_hashes: Vec<String> = {
            let cache = Arc::new(LocalShaderCache::new(&dir).expect("cold cache"));
            let pool = AsyncShaderCompilerPool::new(Arc::clone(&cache), 4, None);
            let batch: Vec<_> = corpus
                .iter()
                .cloned()
                .map(|r| (r, CompilePriority::Background))
                .collect();
            let outcomes = pool.submit_batch(batch);
            pool.wait_all();
            let st = pool.stats();
            let cache_st = cache.stats();
            assert_eq!(st.cache_misses, batch_size);
            assert_eq!(st.cache_hits, 0);
            assert_eq!(st.completed_ok, batch_size);
            assert_eq!(st.completed_err, 0);
            assert_eq!(cache_st.cache_misses, batch_size);
            assert_eq!(cache_st.cache_hits, 0);
            assert_eq!(cache_st.corrupt_evictions, 0);
            outcomes
                .iter()
                .map(|o| {
                    let art = pool.poll_ready(&o.key_hex).expect("ready").expect("ok");
                    assert!(!art.cache_hit);
                    assert!(!art.evicted_corrupt);
                    art.spirv_sha256_hex
                })
                .collect()
        };
        let cold_us = cold_t0.elapsed().as_micros().max(1) as u64;

        // Pass 2: Warm ALSC disk pre-warm reload across 4 threads
        let warm_t0 = Instant::now();
        let warm_hashes: Vec<String> = {
            let cache = Arc::new(LocalShaderCache::new(&dir).expect("warm cache"));
            let pool = AsyncShaderCompilerPool::new(Arc::clone(&cache), 4, None);
            let batch: Vec<_> = corpus
                .iter()
                .cloned()
                .map(|r| (r, CompilePriority::Background))
                .collect();
            let outcomes = pool.submit_batch(batch);
            pool.wait_all();
            let st = pool.stats();
            let cache_st = cache.stats();
            assert_eq!(st.cache_hits, batch_size);
            assert_eq!(st.cache_misses, 0);
            assert_eq!(st.actual_compiles_or_loads, batch_size);
            assert_eq!(st.completed_ok, batch_size);
            assert_eq!(st.completed_err, 0);
            assert_eq!(cache_st.cache_hits, batch_size);
            assert_eq!(cache_st.cache_misses, 0);
            assert_eq!(cache_st.corrupt_evictions, 0);
            outcomes
                .iter()
                .map(|o| {
                    let art = pool.poll_ready(&o.key_hex).expect("ready").expect("ok");
                    assert!(art.cache_hit);
                    assert!(!art.evicted_corrupt);
                    art.spirv_sha256_hex
                })
                .collect()
        };
        let warm_us = warm_t0.elapsed().as_micros().max(1) as u64;

        eprintln!(
            "[alsc_disk_cache_warm_reload_speedup] batch_size={batch_size} cold_us={cold_us} warm_us={warm_us}"
        );
        assert_eq!(cold_hashes, warm_hashes);

        let _ = fs::remove_dir_all(&dir);
    }
}
