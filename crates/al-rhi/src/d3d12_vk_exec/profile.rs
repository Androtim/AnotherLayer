//! Opt-in CPU phase and Vulkan GPU timestamp profiler for [`super::D3d12VkExecutor`].
//!
//! Activated only when `AL_RHI_PROFILE` is set to a non-empty value other than `"0"`
//! (e.g. `"1"` for stderr summary, or a `.json` file path for structured JSON output).
//! When disabled, `D3d12VkExecutor::profiler` is `None` so overhead is a single branch.

use super::ffi::{
    FnCmdResetQueryPool, FnCmdWriteTimestamp, FnCreateQueryPool, FnDestroyQueryPool,
    FnGetQueryPoolResults, VkQueryPool, VkQueryPoolCreateInfo,
    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, VK_QUERY_RESULT_64_BIT, VK_QUERY_RESULT_WAIT_BIT,
    VK_QUERY_TYPE_TIMESTAMP, VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
};
use super::timestamps::ticks_to_ns;
use super::types::D3d12ExecQueueKind;
use crate::vulkan::{
    VkCommandBuffer, VkDevice, VK_NULL_HANDLE, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_SUCCESS,
};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::ptr;

#[derive(Debug, Default, Clone)]
pub(super) struct ProfCounters {
    pub batches_direct_compute_copy: [u64; 3],
    pub draws: u64,
    pub dispatches: u64,
    pub clear_rtv: u64,
    pub clear_dsv: u64,
    pub copies: u64,
    pub vk_barriers_emitted: u64,
    pub vk_barrier_cmds: u64,
    pub draw_time_barriers: u64,
    pub explicit_legacy_barriers: u64,
    pub explicit_enhanced_barriers: u64,
    pub render_passes: u64,
    pub render_pass_breaks_by_barrier: u64,
    pub render_pass_breaks_by_rt: u64,
    pub render_pass_breaks_by_clear: u64,
    pub render_pass_breaks_by_copy: u64,
    pub render_pass_breaks_by_dispatch: u64,
    pub render_pass_breaks_by_query: u64,
    pub images_created: u64,
    pub images_mutable: u64,
    pub images_concurrent: u64,
    pub images_exclusive: u64,
    pub bind_pipeline: u64,
    pub bind_pipeline_skipped: u64,
    pub bind_viewport: u64,
    pub bind_viewport_skipped: u64,
    pub bind_scissor: u64,
    pub bind_scissor_skipped: u64,
    pub bind_vb: u64,
    pub bind_vb_skipped: u64,
    pub bind_ib: u64,
    pub bind_ib_skipped: u64,
    pub bind_dset: u64,
    pub bind_dset_identical_reused: u64,
    pub bind_dset_cached_reused: u64,
    pub descriptor_writes: u64,
    pub push_descriptor_sets: u64,
    pub inline_ubo_allocs: u64,
    pub ensure_res_hits: u64,
    pub ensure_res_buf_creates: u64,
    pub ensure_res_img_creates: u64,
    pub ensure_res_slab_hits: u64,
    pub ensure_res_slab_recycles: u64,
    pub ensure_res_slab_allocs: u64,
    pub ensure_res_dedicated_allocs: u64,
    pub ensure_res_slab_frees: u64,
    pub ensure_res_drain_waits: u64,

    // CPU phase timings (ns)
    pub cpu_execute_batch_total_ns: u64,
    pub cpu_ensure_resources_ns: u64,
    pub cpu_ensure_res_vk_alloc_ns: u64,
    pub cpu_ensure_res_vk_obj_ns: u64,
    pub cpu_ensure_res_drain_ns: u64,
    pub cpu_uav_promote_ns: u64,
    pub cpu_upload_wait_ns: u64,
    pub cpu_upload_copy_ns: u64,
    pub cpu_ensure_psos_ns: u64,
    pub cpu_desc_pool_create_ns: u64,
    pub cpu_record_commands_ns: u64,
    pub cpu_barrier_ns: u64,
    pub cpu_descriptor_ns: u64,
    pub cpu_inline_ubo_ns: u64,
    pub cpu_pso_lookup_ns: u64,
    pub cpu_render_pass_ns: u64,
    pub cpu_draw_dispatch_ns: u64,
    pub cpu_qfot_submit_ns: u64,
    pub cpu_queue_submit_ns: u64,
    pub cpu_sync_wait_ns: u64,
    pub cpu_readback_ns: u64,
    pub cpu_retire_ns: u64,

    // GPU timestamp aggregates (ns)
    pub gpu_batch_total_ns: u64,
    pub gpu_rp_total_ns: u64,
    pub gpu_compute_total_ns: u64,
    pub gpu_copy_total_ns: u64,
    pub gpu_clear_total_ns: u64,
    pub gpu_barrier_total_ns: u64,
    pub gpu_other_total_ns: u64,
    pub gpu_batch_count_with_ts: u64,
}

#[derive(Debug, Clone)]
pub(super) enum ProfSpanKind {
    RenderPass {
        width: u32,
        height: u32,
        rt_count: u32,
        has_dsv: bool,
        draws: u32,
        continuation_after_break: bool,
    },
    Compute {
        pso_id: u64,
    },
    Copy,
    Clear,
    Barrier,
    Other,
}

#[derive(Debug, Clone)]
pub(super) struct ProfSpanRecord {
    pub kind: ProfSpanKind,
    pub start_slot: u32,
    pub end_slot: u32,
}

#[derive(Debug, Default, Clone)]
pub(super) struct ProfBucketStats {
    pub count: u64,
    pub draws: u64,
    pub gpu_ns: u64,
}

pub(super) struct ProfBatchQueries {
    pub pool: VkQueryPool,
    pub query_count: u32,
    pub ts_valid_bits: u32,
    pub batch_start_slot: u32,
    pub batch_end_slot: u32,
    pub spans: Vec<ProfSpanRecord>,
    pub queue_kind: D3d12ExecQueueKind,
}

pub(super) struct ProfBatchRecorder {
    pool: VkQueryPool,
    capacity: u32,
    next_slot: u32,
    ts_valid_bits: u32,
    batch_start_slot: u32,
    spans: Vec<ProfSpanRecord>,
    open_span: Option<usize>,
    queue_kind: D3d12ExecQueueKind,
}

impl ProfBatchRecorder {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn begin(
        dev: VkDevice,
        create_query_pool: FnCreateQueryPool,
        cmd_reset_query_pool: FnCmdResetQueryPool,
        cmd_write_timestamp: FnCmdWriteTimestamp,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        ts_valid_bits: u32,
        estimated_slots: u32,
    ) -> Option<Self> {
        if ts_valid_bits == 0 {
            return None;
        }
        let capacity = estimated_slots.clamp(64, 32_768);
        let ci = VkQueryPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            query_type: VK_QUERY_TYPE_TIMESTAMP,
            query_count: capacity,
            pipeline_statistics: 0,
        };
        let mut pool: VkQueryPool = VK_NULL_HANDLE;
        let res = unsafe { create_query_pool(dev, &ci, ptr::null(), &mut pool) };
        if res != VK_SUCCESS || pool == VK_NULL_HANDLE {
            return None;
        }
        unsafe {
            cmd_reset_query_pool(vk_cmd, pool, 0, capacity);
            cmd_write_timestamp(vk_cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 0);
        }
        Some(Self {
            pool,
            capacity,
            next_slot: 1,
            ts_valid_bits,
            batch_start_slot: 0,
            spans: Vec::with_capacity(64),
            open_span: None,
            queue_kind,
        })
    }

    fn alloc_pair(&mut self) -> Option<(u32, u32)> {
        if self.next_slot + 2 >= self.capacity {
            return None;
        }
        let s = self.next_slot;
        self.next_slot += 2;
        Some((s, s + 1))
    }

    pub(super) fn begin_span(
        &mut self,
        cmd_write_timestamp: FnCmdWriteTimestamp,
        vk_cmd: VkCommandBuffer,
        kind: ProfSpanKind,
    ) {
        if self.open_span.is_some() {
            return;
        }
        let Some((s, e)) = self.alloc_pair() else {
            return;
        };
        unsafe {
            cmd_write_timestamp(vk_cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, self.pool, s);
        }
        self.spans.push(ProfSpanRecord {
            kind,
            start_slot: s,
            end_slot: e,
        });
        self.open_span = Some(self.spans.len() - 1);
    }

    pub(super) fn mark_rp_draw(&mut self) {
        if let Some(idx) = self.open_span {
            if let Some(rec) = self.spans.get_mut(idx) {
                if let ProfSpanKind::RenderPass { draws, .. } = &mut rec.kind {
                    *draws = draws.saturating_add(1);
                }
            }
        }
    }

    pub(super) fn end_span(
        &mut self,
        cmd_write_timestamp: FnCmdWriteTimestamp,
        vk_cmd: VkCommandBuffer,
    ) {
        let Some(idx) = self.open_span.take() else {
            return;
        };
        if let Some(rec) = self.spans.get(idx) {
            unsafe {
                cmd_write_timestamp(
                    vk_cmd,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.pool,
                    rec.end_slot,
                );
            }
        }
    }

    pub(super) fn finish(
        mut self,
        cmd_write_timestamp: FnCmdWriteTimestamp,
        vk_cmd: VkCommandBuffer,
    ) -> ProfBatchQueries {
        self.end_span(cmd_write_timestamp, vk_cmd);
        let end_slot = self.next_slot.min(self.capacity - 1);
        self.next_slot = (end_slot + 1).min(self.capacity);
        unsafe {
            cmd_write_timestamp(
                vk_cmd,
                VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                self.pool,
                end_slot,
            );
        }
        ProfBatchQueries {
            pool: self.pool,
            query_count: self.next_slot,
            ts_valid_bits: self.ts_valid_bits,
            batch_start_slot: self.batch_start_slot,
            batch_end_slot: end_slot,
            spans: self.spans,
            queue_kind: self.queue_kind,
        }
    }

    pub(super) fn abort(self, dev: VkDevice, destroy_query_pool: FnDestroyQueryPool) {
        if self.pool != VK_NULL_HANDLE {
            unsafe {
                destroy_query_pool(dev, self.pool, ptr::null());
            }
        }
    }
}

pub(super) struct RhiProfiler {
    out_path: Option<PathBuf>,
    timestamp_period_ns: f32,
    pub counters: ProfCounters,
    pub buckets: BTreeMap<String, ProfBucketStats>,
}

impl RhiProfiler {
    pub(super) fn from_env(timestamp_period_ns: f32) -> Option<Self> {
        let val = std::env::var("AL_RHI_PROFILE").ok()?;
        let trimmed = val.trim();
        if trimmed.is_empty() || trimmed == "0" {
            return None;
        }
        let out_path = if trimmed == "1" || trimmed.eq_ignore_ascii_case("stderr") {
            None
        } else {
            Some(PathBuf::from(trimmed))
        };
        Some(Self {
            out_path,
            timestamp_period_ns,
            counters: ProfCounters::default(),
            buckets: BTreeMap::new(),
        })
    }

    pub(super) fn resolve_and_destroy_batch_queries(
        &mut self,
        dev: VkDevice,
        get_query_pool_results: FnGetQueryPoolResults,
        destroy_query_pool: FnDestroyQueryPool,
        batch: ProfBatchQueries,
    ) {
        if batch.pool == VK_NULL_HANDLE {
            return;
        }
        let n = batch.query_count as usize;
        if n > 0 && batch.ts_valid_bits > 0 {
            let mut results = vec![0u64; n];
            let res = unsafe {
                get_query_pool_results(
                    dev,
                    batch.pool,
                    0,
                    batch.query_count,
                    n * std::mem::size_of::<u64>(),
                    results.as_mut_ptr().cast(),
                    std::mem::size_of::<u64>() as u64,
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
                )
            };
            if res == VK_SUCCESS {
                let period = self.timestamp_period_ns;
                let bits = batch.ts_valid_bits;
                let b0 = results[batch.batch_start_slot as usize];
                let b1 = results[batch.batch_end_slot as usize];
                let batch_ns = ticks_to_ns(b0, b1, period, bits).round() as u64;
                self.counters.gpu_batch_total_ns =
                    self.counters.gpu_batch_total_ns.saturating_add(batch_ns);
                self.counters.gpu_batch_count_with_ts += 1;

                for span in &batch.spans {
                    let s = results[span.start_slot as usize];
                    let e = results[span.end_slot as usize];
                    let ns = ticks_to_ns(s, e, period, bits).round() as u64;
                    let (key, draws_inc) = match span.kind {
                        ProfSpanKind::RenderPass {
                            width,
                            height,
                            rt_count,
                            has_dsv,
                            draws,
                            continuation_after_break,
                        } => {
                            self.counters.gpu_rp_total_ns =
                                self.counters.gpu_rp_total_ns.saturating_add(ns);
                            let br = if continuation_after_break {
                                "brk"
                            } else {
                                "new"
                            };
                            (
                                format!(
                                    "RP:{width}x{height}:rt{rt_count}:dsv{}:{br}",
                                    u8::from(has_dsv)
                                ),
                                u64::from(draws),
                            )
                        }
                        ProfSpanKind::Compute { pso_id } => {
                            self.counters.gpu_compute_total_ns =
                                self.counters.gpu_compute_total_ns.saturating_add(ns);
                            (format!("CS:pso_{pso_id}"), 0)
                        }
                        ProfSpanKind::Copy => {
                            self.counters.gpu_copy_total_ns =
                                self.counters.gpu_copy_total_ns.saturating_add(ns);
                            ("COPY".to_owned(), 0)
                        }
                        ProfSpanKind::Clear => {
                            self.counters.gpu_clear_total_ns =
                                self.counters.gpu_clear_total_ns.saturating_add(ns);
                            ("CLEAR".to_owned(), 0)
                        }
                        ProfSpanKind::Barrier => {
                            self.counters.gpu_barrier_total_ns =
                                self.counters.gpu_barrier_total_ns.saturating_add(ns);
                            ("BARRIER".to_owned(), 0)
                        }
                        ProfSpanKind::Other => {
                            self.counters.gpu_other_total_ns =
                                self.counters.gpu_other_total_ns.saturating_add(ns);
                            (format!("OTHER:{:?}", batch.queue_kind), 0)
                        }
                    };
                    let entry = self.buckets.entry(key).or_default();
                    entry.count += 1;
                    entry.draws += draws_inc;
                    entry.gpu_ns = entry.gpu_ns.saturating_add(ns);
                }
            }
        }
        unsafe {
            destroy_query_pool(dev, batch.pool, ptr::null());
        }
    }

    pub(super) fn destroy_pending_only(
        dev: VkDevice,
        destroy_query_pool: FnDestroyQueryPool,
        batch: ProfBatchQueries,
    ) {
        if batch.pool != VK_NULL_HANDLE {
            unsafe {
                destroy_query_pool(dev, batch.pool, ptr::null());
            }
        }
    }

    pub(super) fn flush(&self) {
        let c = &self.counters;
        let to_ms = |ns: u64| (ns as f64) / 1_000_000.0;
        let mut bucket_vec: Vec<(&String, &ProfBucketStats)> = self.buckets.iter().collect();
        bucket_vec.sort_by_key(|a| std::cmp::Reverse(a.1.gpu_ns));

        eprintln!(
            "[al-rhi-profile] batches={:?} draws={} dispatches={} rp={} (brk_bar={} brk_rt={} brk_clr={} brk_copy={} brk_dsp={} brk_qry={}) barriers={} (cmds={}) dset={} (ident={} cached={} writes={} push={}) inline_ubos={} imgs={} (mut={} excl={} conc={})",
            c.batches_direct_compute_copy,
            c.draws,
            c.dispatches,
            c.render_passes,
            c.render_pass_breaks_by_barrier,
            c.render_pass_breaks_by_rt,
            c.render_pass_breaks_by_clear,
            c.render_pass_breaks_by_copy,
            c.render_pass_breaks_by_dispatch,
            c.render_pass_breaks_by_query,
            c.vk_barriers_emitted,
            c.vk_barrier_cmds,
            c.bind_dset,
            c.bind_dset_identical_reused,
            c.bind_dset_cached_reused,
            c.descriptor_writes,
            c.push_descriptor_sets,
            c.inline_ubo_allocs,
            c.images_created,
            c.images_mutable,
            c.images_exclusive,
            c.images_concurrent,
        );
        eprintln!(
            "[al-rhi-profile] CPU_ms: total={:.2} ensure_res={:.2} uav_prom={:.2} upl_wait={:.2} upl_copy={:.2} pso_ens={:.2} dpool={:.2} rec={:.2} [bar={:.2} desc={:.2} iubo={:.2} pso={:.2} rp={:.2} draw={:.2}] qfot={:.2} sub={:.2} sync_wait={:.2} rb={:.2} retire={:.2}",
            to_ms(c.cpu_execute_batch_total_ns),
            to_ms(c.cpu_ensure_resources_ns),
            to_ms(c.cpu_uav_promote_ns),
            to_ms(c.cpu_upload_wait_ns),
            to_ms(c.cpu_upload_copy_ns),
            to_ms(c.cpu_ensure_psos_ns),
            to_ms(c.cpu_desc_pool_create_ns),
            to_ms(c.cpu_record_commands_ns),
            to_ms(c.cpu_barrier_ns),
            to_ms(c.cpu_descriptor_ns),
            to_ms(c.cpu_inline_ubo_ns),
            to_ms(c.cpu_pso_lookup_ns),
            to_ms(c.cpu_render_pass_ns),
            to_ms(c.cpu_draw_dispatch_ns),
            to_ms(c.cpu_qfot_submit_ns),
            to_ms(c.cpu_queue_submit_ns),
            to_ms(c.cpu_sync_wait_ns),
            to_ms(c.cpu_readback_ns),
            to_ms(c.cpu_retire_ns),
        );
        eprintln!(
            "[al-rhi-profile] RES: hits={} buf_new={} img_new={} slab_hit={} slab_recyc={} slab_new={} ded_new={} slab_free={} drain_wait={} | vk_alloc_ms={:.2} vk_obj_ms={:.2} drain_ms={:.2}",
            c.ensure_res_hits,
            c.ensure_res_buf_creates,
            c.ensure_res_img_creates,
            c.ensure_res_slab_hits,
            c.ensure_res_slab_recycles,
            c.ensure_res_slab_allocs,
            c.ensure_res_dedicated_allocs,
            c.ensure_res_slab_frees,
            c.ensure_res_drain_waits,
            to_ms(c.cpu_ensure_res_vk_alloc_ns),
            to_ms(c.cpu_ensure_res_vk_obj_ns),
            to_ms(c.cpu_ensure_res_drain_ns),
        );
        eprintln!(
            "[al-rhi-profile] GPU_ms: batch_total={:.2} (n={}) rp={:.2} cs={:.2} copy={:.2} clear={:.2} barrier={:.2} other={:.2}",
            to_ms(c.gpu_batch_total_ns),
            c.gpu_batch_count_with_ts,
            to_ms(c.gpu_rp_total_ns),
            to_ms(c.gpu_compute_total_ns),
            to_ms(c.gpu_copy_total_ns),
            to_ms(c.gpu_clear_total_ns),
            to_ms(c.gpu_barrier_total_ns),
            to_ms(c.gpu_other_total_ns),
        );
        for (k, st) in bucket_vec.iter().take(15) {
            eprintln!(
                "[al-rhi-profile]   {:<34} count={:<5} draws={:<6} gpu_ms={:.3}",
                k,
                st.count,
                st.draws,
                to_ms(st.gpu_ns)
            );
        }

        if let Some(path) = &self.out_path {
            let mut json = String::with_capacity(4096);
            json.push_str("{\n");
            json.push_str(&format!(
                "  \"batches_direct_compute_copy\": [{}, {}, {}],\n",
                c.batches_direct_compute_copy[0],
                c.batches_direct_compute_copy[1],
                c.batches_direct_compute_copy[2]
            ));
            json.push_str(&format!("  \"draws\": {},\n", c.draws));
            json.push_str(&format!("  \"dispatches\": {},\n", c.dispatches));
            json.push_str(&format!("  \"clear_rtv\": {},\n", c.clear_rtv));
            json.push_str(&format!("  \"clear_dsv\": {},\n", c.clear_dsv));
            json.push_str(&format!("  \"copies\": {},\n", c.copies));
            json.push_str(&format!(
                "  \"vk_barriers_emitted\": {},\n",
                c.vk_barriers_emitted
            ));
            json.push_str(&format!("  \"vk_barrier_cmds\": {},\n", c.vk_barrier_cmds));
            json.push_str(&format!(
                "  \"draw_time_barriers\": {},\n",
                c.draw_time_barriers
            ));
            json.push_str(&format!(
                "  \"explicit_legacy_barriers\": {},\n",
                c.explicit_legacy_barriers
            ));
            json.push_str(&format!(
                "  \"explicit_enhanced_barriers\": {},\n",
                c.explicit_enhanced_barriers
            ));
            json.push_str(&format!("  \"render_passes\": {},\n", c.render_passes));
            json.push_str(&format!(
                "  \"render_pass_breaks_by_barrier\": {},\n",
                c.render_pass_breaks_by_barrier
            ));
            json.push_str(&format!(
                "  \"render_pass_breaks_by_rt\": {},\n",
                c.render_pass_breaks_by_rt
            ));
            json.push_str(&format!(
                "  \"render_pass_breaks_by_clear\": {},\n",
                c.render_pass_breaks_by_clear
            ));
            json.push_str(&format!(
                "  \"render_pass_breaks_by_copy\": {},\n",
                c.render_pass_breaks_by_copy
            ));
            json.push_str(&format!(
                "  \"render_pass_breaks_by_dispatch\": {},\n",
                c.render_pass_breaks_by_dispatch
            ));
            json.push_str(&format!(
                "  \"render_pass_breaks_by_query\": {},\n",
                c.render_pass_breaks_by_query
            ));
            json.push_str(&format!("  \"images_created\": {},\n", c.images_created));
            json.push_str(&format!("  \"images_mutable\": {},\n", c.images_mutable));
            json.push_str(&format!(
                "  \"images_concurrent\": {},\n",
                c.images_concurrent
            ));
            json.push_str(&format!(
                "  \"images_exclusive\": {},\n",
                c.images_exclusive
            ));
            json.push_str("  \"binds\": {\n");
            json.push_str(&format!("    \"pipeline\": {},\n", c.bind_pipeline));
            json.push_str(&format!(
                "    \"pipeline_redundant_skipped\": {},\n",
                c.bind_pipeline_skipped
            ));
            json.push_str(&format!("    \"viewport\": {},\n", c.bind_viewport));
            json.push_str(&format!(
                "    \"viewport_redundant_skipped\": {},\n",
                c.bind_viewport_skipped
            ));
            json.push_str(&format!("    \"scissor\": {},\n", c.bind_scissor));
            json.push_str(&format!(
                "    \"scissor_redundant_skipped\": {},\n",
                c.bind_scissor_skipped
            ));
            json.push_str(&format!("    \"vertex_buffers\": {},\n", c.bind_vb));
            json.push_str(&format!(
                "    \"vertex_buffers_redundant_skipped\": {},\n",
                c.bind_vb_skipped
            ));
            json.push_str(&format!("    \"index_buffers\": {},\n", c.bind_ib));
            json.push_str(&format!(
                "    \"index_buffers_redundant_skipped\": {},\n",
                c.bind_ib_skipped
            ));
            json.push_str(&format!("    \"descriptor_sets\": {},\n", c.bind_dset));
            json.push_str(&format!(
                "    \"descriptor_sets_identical_reused\": {},\n",
                c.bind_dset_identical_reused
            ));
            json.push_str(&format!(
                "    \"descriptor_sets_cached_reused\": {},\n",
                c.bind_dset_cached_reused
            ));
            json.push_str(&format!(
                "    \"descriptor_writes\": {},\n",
                c.descriptor_writes
            ));
            json.push_str(&format!(
                "    \"push_descriptor_sets\": {},\n",
                c.push_descriptor_sets
            ));
            json.push_str(&format!(
                "    \"inline_ubo_allocs\": {}\n",
                c.inline_ubo_allocs
            ));
            json.push_str("  },\n");
            json.push_str("  \"cpu_ms\": {\n");
            json.push_str(&format!(
                "    \"execute_batch_total\": {:.4},\n",
                to_ms(c.cpu_execute_batch_total_ns)
            ));
            json.push_str(&format!(
                "    \"ensure_resources\": {:.4},\n",
                to_ms(c.cpu_ensure_resources_ns)
            ));
            json.push_str(&format!(
                "    \"uav_promote\": {:.4},\n",
                to_ms(c.cpu_uav_promote_ns)
            ));
            json.push_str(&format!(
                "    \"upload_wait\": {:.4},\n",
                to_ms(c.cpu_upload_wait_ns)
            ));
            json.push_str(&format!(
                "    \"upload_copy\": {:.4},\n",
                to_ms(c.cpu_upload_copy_ns)
            ));
            json.push_str(&format!(
                "    \"ensure_psos\": {:.4},\n",
                to_ms(c.cpu_ensure_psos_ns)
            ));
            json.push_str(&format!(
                "    \"desc_pool_create\": {:.4},\n",
                to_ms(c.cpu_desc_pool_create_ns)
            ));
            json.push_str(&format!(
                "    \"record_commands\": {:.4},\n",
                to_ms(c.cpu_record_commands_ns)
            ));
            json.push_str(&format!(
                "    \"rec_barrier\": {:.4},\n",
                to_ms(c.cpu_barrier_ns)
            ));
            json.push_str(&format!(
                "    \"rec_descriptor\": {:.4},\n",
                to_ms(c.cpu_descriptor_ns)
            ));
            json.push_str(&format!(
                "    \"rec_inline_ubo\": {:.4},\n",
                to_ms(c.cpu_inline_ubo_ns)
            ));
            json.push_str(&format!(
                "    \"rec_pso_lookup\": {:.4},\n",
                to_ms(c.cpu_pso_lookup_ns)
            ));
            json.push_str(&format!(
                "    \"rec_render_pass\": {:.4},\n",
                to_ms(c.cpu_render_pass_ns)
            ));
            json.push_str(&format!(
                "    \"rec_draw_dispatch\": {:.4},\n",
                to_ms(c.cpu_draw_dispatch_ns)
            ));
            json.push_str(&format!(
                "    \"qfot_submit\": {:.4},\n",
                to_ms(c.cpu_qfot_submit_ns)
            ));
            json.push_str(&format!(
                "    \"queue_submit\": {:.4},\n",
                to_ms(c.cpu_queue_submit_ns)
            ));
            json.push_str(&format!(
                "    \"sync_wait\": {:.4},\n",
                to_ms(c.cpu_sync_wait_ns)
            ));
            json.push_str(&format!(
                "    \"readback\": {:.4},\n",
                to_ms(c.cpu_readback_ns)
            ));
            json.push_str(&format!("    \"retire\": {:.4}\n", to_ms(c.cpu_retire_ns)));
            json.push_str("  },\n");
            json.push_str("  \"gpu_ms\": {\n");
            json.push_str(&format!(
                "    \"batch_total\": {:.4},\n",
                to_ms(c.gpu_batch_total_ns)
            ));
            json.push_str(&format!(
                "    \"batch_count\": {},\n",
                c.gpu_batch_count_with_ts
            ));
            json.push_str(&format!(
                "    \"render_passes\": {:.4},\n",
                to_ms(c.gpu_rp_total_ns)
            ));
            json.push_str(&format!(
                "    \"compute\": {:.4},\n",
                to_ms(c.gpu_compute_total_ns)
            ));
            json.push_str(&format!(
                "    \"copy\": {:.4},\n",
                to_ms(c.gpu_copy_total_ns)
            ));
            json.push_str(&format!(
                "    \"clear\": {:.4},\n",
                to_ms(c.gpu_clear_total_ns)
            ));
            json.push_str(&format!(
                "    \"barrier\": {:.4},\n",
                to_ms(c.gpu_barrier_total_ns)
            ));
            json.push_str(&format!(
                "    \"other\": {:.4}\n",
                to_ms(c.gpu_other_total_ns)
            ));
            json.push_str("  },\n");
            json.push_str("  \"gpu_buckets\": [\n");
            for (i, (k, st)) in bucket_vec.iter().enumerate() {
                let comma = if i + 1 < bucket_vec.len() { "," } else { "" };
                json.push_str(&format!(
                    "    {{\"name\": \"{}\", \"count\": {}, \"draws\": {}, \"gpu_ms\": {:.4}}}{}\n",
                    k.replace('\\', "\\\\").replace('"', "\\\""),
                    st.count,
                    st.draws,
                    to_ms(st.gpu_ns),
                    comma
                ));
            }
            json.push_str("  ]\n");
            json.push_str("}\n");
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Ok(mut f) = fs::File::create(path) {
                let _ = f.write_all(json.as_bytes());
            }
        }
    }
}
