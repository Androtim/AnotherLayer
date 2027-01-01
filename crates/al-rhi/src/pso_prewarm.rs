//! Adaptive, zero-stutter background pipeline pre-warming queue and deterministic
//! on-disk warm-up manifest (`ALPW`) for smooth 0.1% frame-time lows.
//!
//! Built purely on `std::sync` and `std::thread` with zero external dependencies:
//! - Smoothly sizes worker concurrency from `std::thread::available_parallelism()` and
//!   live render-thread headroom without hardcoded core-count `if/else` cliffs.
//! - Three-tier priority queue (`Urgent` > `Normal` > `Background`) with lock-protected
//!   key deduplication on 64-bit / 128-bit [`PipelineKey`] identifiers and shared
//!   `Condvar` completion delivery across concurrent waiters.
//! - Dynamic priority promotion when [`PsoPrewarmer::wait_urgent`] or an `Urgent`
//!   submission matches a pipeline still queued at `Background` or `Normal` priority.
//! - Deterministic `ALPW` binary warm-up manifest (`magic + version + CRC-32 + SHA-256 +
//!   sorted keys + hit counts + last-used frame`) so relaunches queue the hottest
//!   pipelines at `Background` priority right at startup.

use crate::pso_cache::PsoKey;
use al_core::{sha256, AlError, ErrorKind};
use al_shader::crc32_ieee;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Four-byte file magic identifying AnotherLayer pipeline pre-warm manifests (`ALPW`).
pub const PREWARM_MANIFEST_MAGIC: [u8; 4] = *b"ALPW";
/// Binary format version for [`WarmupManifest`].
pub const PREWARM_MANIFEST_VERSION: u32 = 1;

const MANIFEST_HEADER_BYTES: usize = 4 + 4 + 4 + 4 + 8; // 24 bytes
const MANIFEST_ENTRY_BYTES: usize = 16 + 8 + 8; // 32 bytes
const MANIFEST_TRAILER_BYTES: usize = 4 + 32; // CRC-32 (4 B) + SHA-256 (32 B)
/// Maximum entries accepted in a single `ALPW` warm-up manifest (262,144 entries = 8 MiB payload).
pub const MAX_WARMUP_MANIFEST_ENTRIES: usize = 262_144;
/// Maximum byte length accepted for a serialized `ALPW` warm-up manifest.
pub const MAX_WARMUP_MANIFEST_BYTES: usize = MANIFEST_HEADER_BYTES
    + MAX_WARMUP_MANIFEST_ENTRIES * MANIFEST_ENTRY_BYTES
    + MANIFEST_TRAILER_BYTES;

static MANIFEST_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Compact 128-bit pipeline identifier supporting both 64-bit and 128-bit pipeline keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct PipelineKey(pub u128);

impl PipelineKey {
    /// Constructs a [`PipelineKey`] from a 64-bit pipeline key (zero-extended into low 64 bits).
    #[must_use]
    pub const fn from_u64(key: u64) -> Self {
        Self(key as u128)
    }

    /// Constructs a [`PipelineKey`] from a full 128-bit pipeline key.
    #[must_use]
    pub const fn from_u128(key: u128) -> Self {
        Self(key)
    }

    /// Constructs a [`PipelineKey`] from explicit `(high, low)` 64-bit halves.
    #[must_use]
    pub const fn from_u64_pair(high: u64, low: u64) -> Self {
        Self(((high as u128) << 64) | (low as u128))
    }

    /// Decodes a [`PipelineKey`] from 16 little-endian bytes.
    #[must_use]
    pub const fn from_le_bytes(bytes: [u8; 16]) -> Self {
        Self(u128::from_le_bytes(bytes))
    }

    /// Encodes this [`PipelineKey`] into 16 little-endian bytes.
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    /// Returns the raw 128-bit key value.
    #[must_use]
    pub const fn as_u128(self) -> u128 {
        self.0
    }

    /// Returns the upper 64 bits of the key.
    #[must_use]
    pub const fn high_u64(self) -> u64 {
        (self.0 >> 64) as u64
    }

    /// Returns the lower 64 bits of the key.
    #[must_use]
    pub const fn low_u64(self) -> u64 {
        self.0 as u64
    }

    /// Derives a collision-resistant 128-bit [`PipelineKey`] from an `al-rhi` [`PsoKey`].
    #[must_use]
    pub fn from_pso_key(key: &PsoKey) -> Self {
        let mut buf = [0u8; 36];
        buf[0..8].copy_from_slice(b"ALPW-PSO");
        buf[8..16].copy_from_slice(&key.vs_hash.to_le_bytes());
        buf[16..24].copy_from_slice(&key.fs_hash.to_le_bytes());
        buf[24] = match key.cull_mode {
            crate::oracle::CullMode::None => 0,
            crate::oracle::CullMode::Back => 1,
            crate::oracle::CullMode::Front => 2,
        };
        buf[25] = u8::from(key.depth_test);
        buf[26] = u8::from(key.depth_write);
        buf[27] = match key.blend_mode {
            crate::pso_cache::BlendMode::Opaque => 0,
            crate::pso_cache::BlendMode::AlphaBlend => 1,
            crate::pso_cache::BlendMode::Additive => 2,
        };
        buf[28..32].copy_from_slice(&key.color_format.to_le_bytes());
        buf[32..36].copy_from_slice(&key.depth_format.to_le_bytes());
        let digest = sha256(&buf);
        let mut low16 = [0u8; 16];
        low16.copy_from_slice(&digest[..16]);
        Self::from_le_bytes(low16)
    }
}

impl From<u64> for PipelineKey {
    fn from(value: u64) -> Self {
        Self::from_u64(value)
    }
}

impl From<u128> for PipelineKey {
    fn from(value: u128) -> Self {
        Self::from_u128(value)
    }
}

impl From<[u8; 16]> for PipelineKey {
    fn from(bytes: [u8; 16]) -> Self {
        Self::from_le_bytes(bytes)
    }
}

impl fmt::Display for PipelineKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

/// Compilation priority for [`PsoPrewarmer`] requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrewarmPriority {
    /// Speculative warm-up queued from the on-disk `ALPW` manifest or background streaming.
    Background = 0,
    /// Upcoming draw or asynchronous pass preparation.
    Normal = 1,
    /// Needed immediately by the active frame; drains ahead of `Normal` and `Background`.
    Urgent = 2,
}

/// Backend pipeline compiler abstraction driven by [`PsoPrewarmer`].
pub trait PsoCompiler: Send + Sync + 'static {
    /// Owned pipeline description passed to [`PsoCompiler::compile`].
    type Desc: Clone + Send + 'static;
    /// Compiled pipeline artifact returned to callers and shared across deduplicated waiters.
    type Output: Clone + Send + Sync + 'static;

    /// Compiles a single pipeline for `key` from `desc`.
    fn compile(&self, key: PipelineKey, desc: &Self::Desc) -> Result<Self::Output, AlError>;
}

/// Queries logical host hardware parallelism via `std::thread::available_parallelism()`,
/// falling back cleanly to `1` if the OS query fails.
#[must_use]
pub fn detect_hardware_parallelism() -> usize {
    thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .max(1)
}

/// Computes the default bounded pre-launch warm-up worker count:
/// `min(4, available_parallelism)` (always at least `1`).
#[must_use]
pub fn default_prewarm_worker_count() -> usize {
    detect_hardware_parallelism().clamp(1, 4)
}

/// Adaptive concurrency and throttling configuration for [`PsoPrewarmer`].
///
/// Uses continuous normalized scaling rather than discrete core-count `if/else` cliffs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrewarmConfig {
    /// Fraction of logical host threads reserved as CPU headroom for the render and main threads.
    pub headroom_fraction: f32,
    /// Optional explicit upper bound on worker thread pool size (`None` = scale smoothly with host).
    pub max_workers_cap: Option<usize>,
    /// EMA smoothing factor in `(0.0, 1.0]` for live render-pressure feedback.
    pub pressure_ema_alpha: f32,
    /// Normalized frame-CPU ratio (`cpu_us / budget_us`) where background throttling begins.
    pub throttle_start_ratio: f32,
    /// Normalized frame-CPU ratio at which background concurrency scales smoothly down to 1 worker.
    pub throttle_full_ratio: f32,
}

impl Default for PrewarmConfig {
    fn default() -> Self {
        Self {
            headroom_fraction: 0.25,
            max_workers_cap: None,
            pressure_ema_alpha: 0.25,
            throttle_start_ratio: 0.55,
            throttle_full_ratio: 0.95,
        }
    }
}

impl PrewarmConfig {
    /// Validates normalized concurrency configuration parameters.
    pub fn validate(&self) -> Result<(), AlError> {
        if !self.headroom_fraction.is_finite() || !(0.05..=0.90).contains(&self.headroom_fraction) {
            return Err(AlError::invalid_input(
                "rhi::pso_prewarm",
                "headroom_fraction must lie in [0.05, 0.90]",
            ));
        }
        if !self.pressure_ema_alpha.is_finite()
            || !(0.0 < self.pressure_ema_alpha && self.pressure_ema_alpha <= 1.0)
        {
            return Err(AlError::invalid_input(
                "rhi::pso_prewarm",
                "pressure_ema_alpha must lie in (0.0, 1.0]",
            ));
        }
        if !self.throttle_start_ratio.is_finite()
            || !self.throttle_full_ratio.is_finite()
            || !(0.0 <= self.throttle_start_ratio
                && self.throttle_start_ratio < self.throttle_full_ratio
                && self.throttle_full_ratio <= 2.0)
        {
            return Err(AlError::invalid_input(
                "rhi::pso_prewarm",
                "throttle_start_ratio < throttle_full_ratio must lie within [0.0, 2.0]",
            ));
        }
        if let Some(cap) = self.max_workers_cap {
            if cap == 0 {
                return Err(AlError::invalid_input(
                    "rhi::pso_prewarm",
                    "max_workers_cap must be >= 1 when specified",
                ));
            }
        }
        Ok(())
    }

    /// Computes total background worker threads smoothly from `hardware_threads` while
    /// reserving continuous render/main-thread headroom (at least 1 core whenever `hw >= 2`).
    #[must_use]
    pub fn worker_pool_size(&self, hardware_threads: usize) -> usize {
        let hw = hardware_threads.max(1);
        let headroom = if self.headroom_fraction.is_finite() {
            self.headroom_fraction.clamp(0.05, 0.90)
        } else {
            0.25
        };
        let reserved = ((hw as f64) * f64::from(headroom)).ceil().max(1.0) as usize;
        let mut target = hw.saturating_sub(reserved).max(1);
        if let Some(cap) = self.max_workers_cap {
            target = target.min(cap.max(1));
        }
        target
    }

    /// Computes the active concurrency budget in `1..=max_workers` for non-urgent work from
    /// smoothed render pressure (`pressure_ema`) using a smoothstep curve.
    #[must_use]
    pub fn active_background_budget(&self, max_workers: usize, pressure_ema: f32) -> usize {
        let max_w = max_workers.max(1);
        if max_w == 1 || pressure_ema.is_nan() {
            return 1;
        }
        let span = (self.throttle_full_ratio - self.throttle_start_ratio).max(1e-4);
        let t = ((pressure_ema - self.throttle_start_ratio) / span).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        let availability = 1.0 - f64::from(smooth);
        let scaled = 1.0 + ((max_w - 1) as f64) * availability;
        (scaled.round() as usize).clamp(1, max_w)
    }
}

/// Immediate disposition returned by [`PsoPrewarmer::submit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrewarmSubmitStatus {
    Enqueued,
    DeduplicatedQueued,
    PromotedPriority,
    DeduplicatedInFlight,
    AlreadyCompleted,
    RejectedShutdown,
}

/// Result returned immediately by [`PsoPrewarmer::submit`] without blocking on compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrewarmSubmitOutcome {
    pub key: PipelineKey,
    pub status: PrewarmSubmitStatus,
    pub deduplicated: bool,
    pub already_ready: bool,
    pub promoted_to_urgent: bool,
}

/// Point-in-time telemetry snapshot returned by [`PsoPrewarmer::stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrewarmStats {
    pub submitted: u64,
    pub deduped: u64,
    pub completed: u64,
    pub failed: u64,
    pub promoted_to_urgent: u64,
    pub avg_compile_us: u64,
    pub peak_queue_depth: usize,
    pub cancelled: u64,
    pub current_queue_depth: usize,
    pub in_flight_count: usize,
    pub worker_threads: usize,
    pub active_background_budget: usize,
    pub hardware_parallelism: usize,
    pub total_compile_us: u64,
}

/// Single pipeline usage record stored inside an `ALPW` warm-up manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmupManifestEntry {
    pub key: PipelineKey,
    pub hit_count: u64,
    pub last_used_frame: u64,
}

/// Deterministic, CRC-32 + SHA-256 verified binary warm-up manifest (`ALPW`).
///
/// Entries are always stored in strictly ascending [`PipelineKey`] order for repeatable
/// serialization and ranked by hotness (`hit_count`, `last_used_frame`) on startup warm-up.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WarmupManifest {
    pub snapshot_frame: u64,
    entries: Vec<WarmupManifestEntry>,
}

impl WarmupManifest {
    /// Builds a canonical manifest from arbitrary entries, merging duplicate keys and
    /// sorting strictly ascending by [`PipelineKey`].
    #[must_use]
    pub fn new(
        snapshot_frame: u64,
        entries: impl IntoIterator<Item = WarmupManifestEntry>,
    ) -> Self {
        let mut by_key: BTreeMap<PipelineKey, WarmupManifestEntry> = BTreeMap::new();
        for entry in entries {
            by_key
                .entry(entry.key)
                .and_modify(|existing| {
                    existing.hit_count = existing.hit_count.saturating_add(entry.hit_count);
                    existing.last_used_frame = existing.last_used_frame.max(entry.last_used_frame);
                })
                .or_insert(entry);
        }
        Self {
            snapshot_frame,
            entries: by_key.into_values().collect(),
        }
    }

    /// Returns entries in canonical ascending [`PipelineKey`] order.
    #[must_use]
    pub fn entries(&self) -> &[WarmupManifestEntry] {
        &self.entries
    }

    /// Returns entries ordered from hottest to coldest (`hit_count` desc, `last_used_frame` desc,
    /// deterministic tie-break by ascending `key`).
    #[must_use]
    pub fn entries_by_hotness(&self) -> Vec<WarmupManifestEntry> {
        let mut ranked = self.entries.clone();
        ranked.sort_by(|a, b| {
            b.hit_count
                .cmp(&a.hit_count)
                .then_with(|| b.last_used_frame.cmp(&a.last_used_frame))
                .then_with(|| a.key.cmp(&b.key))
        });
        ranked
    }

    /// Encodes the manifest into compact deterministic binary bytes (`ALPW` header + sorted
    /// records + IEEE CRC-32 + SHA-256 trailer).
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let count = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
        let used = usize::try_from(count).unwrap_or(self.entries.len());
        let body_len = MANIFEST_HEADER_BYTES + used * MANIFEST_ENTRY_BYTES;
        let mut out = Vec::with_capacity(body_len + MANIFEST_TRAILER_BYTES);

        out.extend_from_slice(&PREWARM_MANIFEST_MAGIC);
        out.extend_from_slice(&PREWARM_MANIFEST_VERSION.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&self.snapshot_frame.to_le_bytes());

        for entry in self.entries.iter().take(used) {
            out.extend_from_slice(&entry.key.to_le_bytes());
            out.extend_from_slice(&entry.hit_count.to_le_bytes());
            out.extend_from_slice(&entry.last_used_frame.to_le_bytes());
        }

        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        let digest = sha256(&out);
        out.extend_from_slice(&digest);
        out
    }

    /// Decodes and validates an `ALPW` manifest, rejecting bad headers, unsupported versions,
    /// corrupt checksums/hashes, truncation, trailing data, or unsorted/duplicate keys.
    pub fn decode(bytes: &[u8]) -> Result<Self, AlError> {
        let min_len = MANIFEST_HEADER_BYTES + MANIFEST_TRAILER_BYTES;
        if bytes.len() < min_len {
            return Err(AlError::parse(
                "rhi::pso_prewarm",
                format!(
                    "ALPW manifest truncated ({} < {min_len} bytes)",
                    bytes.len()
                ),
            ));
        }
        if bytes.len() > MAX_WARMUP_MANIFEST_BYTES {
            return Err(AlError::parse(
                "rhi::pso_prewarm",
                format!(
                    "ALPW manifest oversized ({} > {MAX_WARMUP_MANIFEST_BYTES} bytes)",
                    bytes.len()
                ),
            ));
        }

        let sha_start = bytes.len() - 32;
        let crc_start = sha_start - 4;
        if sha256(&bytes[..sha_start]) != bytes[sha_start..] {
            return Err(AlError::parse(
                "rhi::pso_prewarm",
                "ALPW manifest SHA-256 verification failed",
            ));
        }

        let expected_crc = u32::from_le_bytes([
            bytes[crc_start],
            bytes[crc_start + 1],
            bytes[crc_start + 2],
            bytes[crc_start + 3],
        ]);
        if crc32_ieee(&bytes[..crc_start]) != expected_crc {
            return Err(AlError::parse(
                "rhi::pso_prewarm",
                "ALPW manifest CRC-32 verification failed",
            ));
        }

        if bytes[0..4] != PREWARM_MANIFEST_MAGIC {
            return Err(AlError::parse(
                "rhi::pso_prewarm",
                "invalid ALPW manifest magic bytes",
            ));
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != PREWARM_MANIFEST_VERSION {
            return Err(AlError::parse(
                "rhi::pso_prewarm",
                format!("unsupported ALPW manifest version {version}"),
            ));
        }
        let flags = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if flags != 0 {
            return Err(AlError::parse(
                "rhi::pso_prewarm",
                format!("unsupported ALPW manifest flags 0x{flags:08x}"),
            ));
        }
        let entry_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        if entry_count > MAX_WARMUP_MANIFEST_ENTRIES {
            return Err(AlError::parse(
                "rhi::pso_prewarm",
                format!(
                    "ALPW manifest entry count {entry_count} exceeds max {MAX_WARMUP_MANIFEST_ENTRIES}"
                ),
            ));
        }
        let snapshot_frame = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);

        let payload_bytes = entry_count
            .checked_mul(MANIFEST_ENTRY_BYTES)
            .and_then(|n| n.checked_add(MANIFEST_HEADER_BYTES))
            .ok_or_else(|| {
                AlError::parse("rhi::pso_prewarm", "ALPW entry count overflows byte length")
            })?;
        if payload_bytes != crc_start {
            return Err(AlError::parse(
                "rhi::pso_prewarm",
                format!(
                    "ALPW manifest length mismatch (expected {payload_bytes} payload bytes, got {crc_start})"
                ),
            ));
        }

        let mut entries = Vec::with_capacity(entry_count);
        let mut prev_key: Option<PipelineKey> = None;
        for idx in 0..entry_count {
            let off = MANIFEST_HEADER_BYTES + idx * MANIFEST_ENTRY_BYTES;
            let mut key_bytes = [0u8; 16];
            key_bytes.copy_from_slice(&bytes[off..off + 16]);
            let key = PipelineKey::from_le_bytes(key_bytes);
            if let Some(prev) = prev_key {
                if key <= prev {
                    return Err(AlError::parse(
                        "rhi::pso_prewarm",
                        "ALPW manifest keys are not strictly sorted and unique",
                    ));
                }
            }
            prev_key = Some(key);

            let hit_count = u64::from_le_bytes([
                bytes[off + 16],
                bytes[off + 17],
                bytes[off + 18],
                bytes[off + 19],
                bytes[off + 20],
                bytes[off + 21],
                bytes[off + 22],
                bytes[off + 23],
            ]);
            let last_used_frame = u64::from_le_bytes([
                bytes[off + 24],
                bytes[off + 25],
                bytes[off + 26],
                bytes[off + 27],
                bytes[off + 28],
                bytes[off + 29],
                bytes[off + 30],
                bytes[off + 31],
            ]);
            entries.push(WarmupManifestEntry {
                key,
                hit_count,
                last_used_frame,
            });
        }

        Ok(Self {
            snapshot_frame,
            entries,
        })
    }

    /// Writes this manifest atomically to `path` via write-temp -> flush -> sync -> rename.
    pub fn save_atomic(&self, path: &Path) -> Result<(), AlError> {
        let encoded = self.encode();
        write_atomic_bytes(path, &encoded)
    }

    /// Reads and validates an `ALPW` manifest from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, AlError> {
        let meta = fs::metadata(path).map_err(|err| {
            AlError::new(
                ErrorKind::Io,
                "rhi::pso_prewarm",
                format!("failed stating ALPW manifest {}: {err}", path.display()),
            )
        })?;
        if meta.len() > MAX_WARMUP_MANIFEST_BYTES as u64 {
            return Err(AlError::parse(
                "rhi::pso_prewarm",
                format!(
                    "ALPW manifest file {} oversized ({} > {MAX_WARMUP_MANIFEST_BYTES} bytes)",
                    path.display(),
                    meta.len()
                ),
            ));
        }
        let bytes = fs::read(path).map_err(|err| {
            AlError::new(
                ErrorKind::Io,
                "rhi::pso_prewarm",
                format!("failed reading ALPW manifest {}: {err}", path.display()),
            )
        })?;
        Self::decode(&bytes)
    }
}

fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<(), AlError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|err| {
            AlError::new(
                ErrorKind::Io,
                "rhi::pso_prewarm",
                format!(
                    "failed creating manifest parent {}: {err}",
                    parent.display()
                ),
            )
        })?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("pso_prewarm.alpw");
    let seq = MANIFEST_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{file_name}.{}.{seq}.tmp", std::process::id());
    let tmp_path = path.with_file_name(tmp_name);
    {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|err| {
                AlError::new(
                    ErrorKind::Io,
                    "rhi::pso_prewarm",
                    format!(
                        "failed creating temp manifest {}: {err}",
                        tmp_path.display()
                    ),
                )
            })?;
        if let Err(err) = f.write_all(bytes).and_then(|()| f.flush()) {
            drop(f);
            let _ = fs::remove_file(&tmp_path);
            return Err(AlError::new(
                ErrorKind::Io,
                "rhi::pso_prewarm",
                format!("failed writing temp manifest {}: {err}", tmp_path.display()),
            ));
        }
        let _ = f.sync_all();
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(AlError::new(
            ErrorKind::Io,
            "rhi::pso_prewarm",
            format!("failed renaming manifest to {}: {err}", path.display()),
        ));
    }
    Ok(())
}

enum EntryState<D, O> {
    Queued { priority: PrewarmPriority, desc: D },
    InFlight,
    Completed(Result<O, AlError>),
}

struct QueueState<D, O> {
    shutdown: bool,
    current_frame: u64,
    max_workers: usize,
    hardware_parallelism: usize,
    pressure_ema: f32,
    active_background_budget: usize,
    urgent_q: VecDeque<PipelineKey>,
    normal_q: VecDeque<PipelineKey>,
    background_q: VecDeque<PipelineKey>,
    entries: HashMap<PipelineKey, EntryState<D, O>>,
    in_flight_count: usize,
    usage: BTreeMap<PipelineKey, WarmupManifestEntry>,
    submitted: u64,
    deduped: u64,
    completed: u64,
    failed: u64,
    promoted_to_urgent: u64,
    cancelled: u64,
    peak_queue_depth: usize,
    total_compile_us: u64,
    compile_samples: u64,
}

impl<D, O> QueueState<D, O> {
    fn queue_len(&self) -> usize {
        self.urgent_q.len() + self.normal_q.len() + self.background_q.len()
    }

    fn queue_for_mut(&mut self, prio: PrewarmPriority) -> &mut VecDeque<PipelineKey> {
        match prio {
            PrewarmPriority::Urgent => &mut self.urgent_q,
            PrewarmPriority::Normal => &mut self.normal_q,
            PrewarmPriority::Background => &mut self.background_q,
        }
    }

    fn remove_from_queue(&mut self, key: PipelineKey, prio: PrewarmPriority) {
        let q = self.queue_for_mut(prio);
        if let Some(pos) = q.iter().position(|k| *k == key) {
            q.remove(pos);
        }
    }

    fn record_usage(&mut self, key: PipelineKey, delta_hits: u64, min_frame: u64) {
        let frame = self.current_frame.max(min_frame);
        self.usage
            .entry(key)
            .and_modify(|e| {
                e.hit_count = e.hit_count.saturating_add(delta_hits);
                e.last_used_frame = e.last_used_frame.max(frame);
            })
            .or_insert(WarmupManifestEntry {
                key,
                hit_count: delta_hits,
                last_used_frame: frame,
            });
    }

    fn update_peak_depth(&mut self) {
        let depth = self.queue_len();
        if depth > self.peak_queue_depth {
            self.peak_queue_depth = depth;
        }
    }
}

struct SharedState<C: PsoCompiler> {
    compiler: Arc<C>,
    config: PrewarmConfig,
    state: Mutex<QueueState<C::Desc, C::Output>>,
    cv_work: Condvar,
    cv_done: Condvar,
}

/// Adaptive, multi-threaded background PSO compiler queue with priority promotion,
/// concurrent request deduplication, `Condvar` completion sharing, and `ALPW` warm-up manifests.
pub struct PsoPrewarmer<C: PsoCompiler> {
    shared: Arc<SharedState<C>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl<C: PsoCompiler> PsoPrewarmer<C> {
    /// Creates a [`PsoPrewarmer`] using `std::thread::available_parallelism()` and `config`.
    pub fn new(compiler: Arc<C>, config: PrewarmConfig) -> Result<Self, AlError> {
        let hw = detect_hardware_parallelism();
        Self::with_hardware_parallelism(compiler, hw, config)
    }

    /// Creates a [`PsoPrewarmer`] using `PrewarmConfig::default()`.
    #[must_use]
    pub fn with_default_config(compiler: Arc<C>) -> Self {
        Self::new(compiler, PrewarmConfig::default()).expect("default PrewarmConfig is valid")
    }

    /// Creates a [`PsoPrewarmer`] sized smoothly for an explicit hardware concurrency value.
    pub fn with_hardware_parallelism(
        compiler: Arc<C>,
        hardware_threads: usize,
        config: PrewarmConfig,
    ) -> Result<Self, AlError> {
        config.validate()?;
        let hw = hardware_threads.max(1);
        let max_workers = config.worker_pool_size(hw);
        let initial_budget = config.active_background_budget(max_workers, 0.0);

        let shared = Arc::new(SharedState {
            compiler,
            config,
            state: Mutex::new(QueueState {
                shutdown: false,
                current_frame: 0,
                max_workers,
                hardware_parallelism: hw,
                pressure_ema: 0.0,
                active_background_budget: initial_budget,
                urgent_q: VecDeque::new(),
                normal_q: VecDeque::new(),
                background_q: VecDeque::new(),
                entries: HashMap::new(),
                in_flight_count: 0,
                usage: BTreeMap::new(),
                submitted: 0,
                deduped: 0,
                completed: 0,
                failed: 0,
                promoted_to_urgent: 0,
                cancelled: 0,
                peak_queue_depth: 0,
                total_compile_us: 0,
                compile_samples: 0,
            }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(max_workers);
        for worker_idx in 0..max_workers {
            let shared_clone = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("al-pso-prewarm-{worker_idx}"))
                .spawn(move || worker_loop(shared_clone, worker_idx))
                .map_err(|err| {
                    AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::pso_prewarm",
                        format!("failed spawning PSO pre-warm worker {worker_idx}: {err}"),
                    )
                })?;
            workers.push(handle);
        }

        Ok(Self {
            shared,
            workers: Mutex::new(workers),
        })
    }

    /// Advances the active frame counter recorded in manifest usage metadata.
    pub fn advance_frame(&self, frame_index: u64) {
        let mut st = lock_unpoisoned(&self.shared.state);
        if frame_index > st.current_frame {
            st.current_frame = frame_index;
        }
    }

    /// Feeds live render-thread CPU frame-time telemetry into the closed-loop concurrency
    /// controller, smoothly throttling background workers during heavy frames and recovering
    /// full throughput when headroom returns. Returns the updated active background budget.
    pub fn report_frame_headroom(&self, frame_cpu_us: u64, frame_budget_us: u64) -> usize {
        let raw_pressure = if frame_budget_us == 0 {
            1.0
        } else {
            ((frame_cpu_us as f64) / (frame_budget_us as f64)).clamp(0.0, 2.0) as f32
        };

        let mut st = lock_unpoisoned(&self.shared.state);
        let alpha = self.shared.config.pressure_ema_alpha;
        st.pressure_ema = alpha * raw_pressure + (1.0 - alpha) * st.pressure_ema;
        let prev_budget = st.active_background_budget;
        let next_budget = self
            .shared
            .config
            .active_background_budget(st.max_workers, st.pressure_ema);
        st.active_background_budget = next_budget;
        if next_budget > prev_budget && (!st.normal_q.is_empty() || !st.background_q.is_empty()) {
            self.shared.cv_work.notify_all();
        }
        next_budget
    }

    /// Submits a pipeline compile request without blocking on compilation.
    ///
    /// Duplicate concurrent or already-completed requests share a single compilation.
    /// Submitting at a higher priority promotes queued items immediately.
    pub fn submit(
        &self,
        key: PipelineKey,
        desc: C::Desc,
        priority: PrewarmPriority,
    ) -> PrewarmSubmitOutcome {
        let mut st = lock_unpoisoned(&self.shared.state);
        let (outcome, wake_all, wake_one) = enqueue_locked(&mut st, key, desc, priority, 1, 0);
        if wake_all {
            self.shared.cv_work.notify_all();
        } else if wake_one {
            self.shared.cv_work.notify_one();
        }
        outcome
    }

    /// Atomically enqueues a batch under the queue mutex before waking worker threads.
    pub fn submit_batch(
        &self,
        items: impl IntoIterator<Item = (PipelineKey, C::Desc, PrewarmPriority)>,
    ) -> Vec<PrewarmSubmitOutcome> {
        let mut outcomes = Vec::new();
        let mut wake_any = false;
        let mut st = lock_unpoisoned(&self.shared.state);
        for (key, desc, priority) in items {
            let (outcome, wake_all, wake_one) = enqueue_locked(&mut st, key, desc, priority, 1, 0);
            wake_any |= wake_all || wake_one;
            outcomes.push(outcome);
        }
        if wake_any {
            self.shared.cv_work.notify_all();
        }
        outcomes
    }

    /// Strictly non-blocking check for whether `key` has finished compiling.
    ///
    /// Returns `None` while `key` is still queued, compiling, or unknown so the render
    /// thread never stalls waiting on background work.
    #[must_use]
    pub fn try_get(&self, key: PipelineKey) -> Option<Result<C::Output, AlError>> {
        let mut st = lock_unpoisoned(&self.shared.state);
        let cloned = match st.entries.get(&key) {
            Some(EntryState::Completed(res)) => Some(res.clone()),
            _ => None,
        };
        if let Some(Ok(_)) = &cloned {
            st.record_usage(key, 1, 0);
        }
        cloned
    }

    /// Blocks until `key` completes, promoting any queued `Background` or `Normal` job for
    /// `key` to `Urgent` immediately so it jumps ahead of speculative work.
    pub fn wait_urgent(&self, key: PipelineKey) -> Result<C::Output, AlError> {
        let mut st = lock_unpoisoned(&self.shared.state);
        loop {
            match st.entries.get(&key) {
                Some(EntryState::Completed(res)) => {
                    let out = res.clone();
                    if out.is_ok() {
                        st.record_usage(key, 1, 0);
                    }
                    return out;
                }
                None => {
                    return Err(AlError::invalid_input(
                        "rhi::pso_prewarm",
                        format!("wait_urgent requested for unsubmitted pipeline key {key}"),
                    ));
                }
                Some(EntryState::Queued { priority, .. }) => {
                    if st.shutdown {
                        return Err(AlError::new(
                            ErrorKind::BackendFailure,
                            "rhi::pso_prewarm",
                            "pipeline pre-warmer shut down before job started",
                        ));
                    }
                    let old_prio = *priority;
                    if old_prio != PrewarmPriority::Urgent {
                        promote_to_urgent_locked(&mut st, key, old_prio);
                        self.shared.cv_work.notify_all();
                    }
                }
                Some(EntryState::InFlight) => {}
            }
            st = self
                .shared
                .cv_done
                .wait(st)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Submits `(key, desc)` at `Urgent` priority (or promotes an existing queued entry) and
    /// blocks until compilation completes, sharing work with any in-flight compile for `key`.
    pub fn get_or_compile_urgent(
        &self,
        key: PipelineKey,
        desc: C::Desc,
    ) -> Result<C::Output, AlError> {
        let _ = self.submit(key, desc, PrewarmPriority::Urgent);
        self.wait_urgent(key)
    }

    /// Removes a completed entry for `key` so a subsequent submission can recompile it.
    /// Returns `false` if `key` was not in the completed state.
    pub fn invalidate(&self, key: PipelineKey) -> bool {
        let mut st = lock_unpoisoned(&self.shared.state);
        if matches!(st.entries.get(&key), Some(EntryState::Completed(_))) {
            st.entries.remove(&key);
            true
        } else {
            false
        }
    }

    /// Blocks until all queued and in-flight jobs finish (or until shutdown).
    pub fn wait_idle(&self) {
        let mut st = lock_unpoisoned(&self.shared.state);
        while !st.shutdown && (st.queue_len() > 0 || st.in_flight_count > 0) {
            st = self
                .shared
                .cv_done
                .wait(st)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Returns a point-in-time snapshot of queue, deduplication, promotion, and timing telemetry.
    #[must_use]
    pub fn stats(&self) -> PrewarmStats {
        let st = lock_unpoisoned(&self.shared.state);
        let avg_compile_us = st
            .total_compile_us
            .checked_div(st.compile_samples)
            .unwrap_or(0);
        PrewarmStats {
            submitted: st.submitted,
            deduped: st.deduped,
            completed: st.completed,
            failed: st.failed,
            promoted_to_urgent: st.promoted_to_urgent,
            avg_compile_us,
            peak_queue_depth: st.peak_queue_depth,
            cancelled: st.cancelled,
            current_queue_depth: st.queue_len(),
            in_flight_count: st.in_flight_count,
            worker_threads: st.max_workers,
            active_background_budget: st.active_background_budget,
            hardware_parallelism: st.hardware_parallelism,
            total_compile_us: st.total_compile_us,
        }
    }

    /// Exports all tracked pipeline usage counts into a deterministic [`WarmupManifest`].
    #[must_use]
    pub fn snapshot_manifest(&self) -> WarmupManifest {
        let st = lock_unpoisoned(&self.shared.state);
        WarmupManifest {
            snapshot_frame: st.current_frame,
            entries: st.usage.values().copied().collect(),
        }
    }

    /// Snapshots and atomically writes the `ALPW` warm-up manifest to `path`.
    pub fn save_manifest(&self, path: &Path) -> Result<usize, AlError> {
        let manifest = self.snapshot_manifest();
        let count = manifest.entries().len();
        manifest.save_atomic(path)?;
        Ok(count)
    }

    /// Queues the hottest pipelines from `manifest` in `PrewarmPriority::Background` priority,
    /// preserving recorded hit counts and last-used frames. Returns the number queued.
    pub fn warm_from_manifest(
        &self,
        manifest: &WarmupManifest,
        max_entries: Option<usize>,
        mut resolve_desc: impl FnMut(PipelineKey) -> Option<C::Desc>,
    ) -> usize {
        let ranked = manifest.entries_by_hotness();
        let limit = max_entries.unwrap_or(ranked.len());
        let mut items = Vec::new();
        for entry in ranked.into_iter().take(limit) {
            if let Some(desc) = resolve_desc(entry.key) {
                items.push((entry, desc));
            }
        }
        if items.is_empty() {
            return 0;
        }

        let mut queued = 0usize;
        let mut wake_any = false;
        let mut st = lock_unpoisoned(&self.shared.state);
        for (entry, desc) in items {
            let (outcome, wake_all, wake_one) = enqueue_locked(
                &mut st,
                entry.key,
                desc,
                PrewarmPriority::Background,
                entry.hit_count,
                entry.last_used_frame,
            );
            if outcome.status == PrewarmSubmitStatus::Enqueued {
                queued += 1;
            }
            wake_any |= wake_all || wake_one;
        }
        if wake_any {
            self.shared.cv_work.notify_all();
        }
        queued
    }

    /// Loads and validates an `ALPW` manifest file from `path` and queues its hottest
    /// pipelines at `Background` priority.
    pub fn warm_from_manifest_file(
        &self,
        path: &Path,
        max_entries: Option<usize>,
        resolve_desc: impl FnMut(PipelineKey) -> Option<C::Desc>,
    ) -> Result<usize, AlError> {
        let manifest = WarmupManifest::load_from_file(path)?;
        Ok(self.warm_from_manifest(&manifest, max_entries, resolve_desc))
    }

    /// Gracefully cancels unstarted queued work under the queue mutex, wakes workers and
    /// waiters cleanly, and joins every worker thread. Safe to call via `Arc<Self>` while
    /// concurrent callers wait in [`Self::wait_urgent`].
    pub fn cancel_and_shutdown(&self) {
        {
            let mut st = lock_unpoisoned(&self.shared.state);
            if !st.shutdown {
                st.shutdown = true;
                let cancelled_err = AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::pso_prewarm",
                    "pipeline pre-warming cancelled during shutdown",
                );
                let mut cancelled_keys = Vec::new();
                cancelled_keys.extend(st.urgent_q.drain(..));
                cancelled_keys.extend(st.normal_q.drain(..));
                cancelled_keys.extend(st.background_q.drain(..));
                for key in cancelled_keys {
                    st.cancelled += 1;
                    st.entries
                        .insert(key, EntryState::Completed(Err(cancelled_err.clone())));
                }
                self.shared.cv_work.notify_all();
                self.shared.cv_done.notify_all();
            }
        }
        let handles: Vec<JoinHandle<()>> = lock_unpoisoned(&self.workers).drain(..).collect();
        for handle in handles {
            let _ = handle.join();
        }
    }

    /// Consumes this pre-warmer, cancelling queued work and joining all worker threads.
    pub fn shutdown(self) {
        self.cancel_and_shutdown();
    }
}

impl<C: PsoCompiler> Drop for PsoPrewarmer<C> {
    fn drop(&mut self) {
        self.cancel_and_shutdown();
    }
}

/// Configuration for the bounded pre-launch [`PsoPrewarmQueue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsoPrewarmQueueConfig {
    /// Worker thread count (defaults to `min(4, available_parallelism)`).
    pub worker_count: usize,
    /// Maximum number of queued (not yet started) descriptors retained in memory.
    pub max_queue_capacity: usize,
    /// Optional default timeout applied when draining the queue.
    pub default_timeout: Option<Duration>,
}

impl Default for PsoPrewarmQueueConfig {
    fn default() -> Self {
        Self {
            worker_count: default_prewarm_worker_count(),
            max_queue_capacity: 1024,
            default_timeout: None,
        }
    }
}

impl PsoPrewarmQueueConfig {
    /// Validates bounded queue configuration parameters.
    pub fn validate(&self) -> Result<(), AlError> {
        if self.worker_count == 0 {
            return Err(AlError::invalid_input(
                "rhi::pso_prewarm",
                "worker_count must be >= 1",
            ));
        }
        if self.max_queue_capacity == 0 {
            return Err(AlError::invalid_input(
                "rhi::pso_prewarm",
                "max_queue_capacity must be >= 1",
            ));
        }
        Ok(())
    }
}

/// Disposition returned by [`PsoPrewarmQueue::enqueue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsoPrewarmEnqueueStatus {
    Queued,
    DedupInFlight,
    DedupQueued,
    CacheHit,
    RejectedQueueFull,
    RejectedCancelled,
}

/// Result returned immediately by [`PsoPrewarmQueue::enqueue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsoPrewarmEnqueueOutcome {
    pub key: PipelineKey,
    pub status: PsoPrewarmEnqueueStatus,
}

/// Telemetry snapshot reported by [`PsoPrewarmQueue::telemetry`] and
/// [`PsoPrewarmQueue::drain_with_timeout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PsoPrewarmQueueTelemetry {
    pub queued: u64,
    pub compiled_ok: u64,
    pub dedup_hits: u64,
    pub cache_hits: u64,
    pub failed: u64,
    pub cancelled: u64,
    pub rejected_full: u64,
    pub elapsed_us: u64,
    pub p99_compile_us: u64,
    pub in_flight: usize,
    pub pending: usize,
    pub worker_threads: usize,
    pub max_queue_capacity: usize,
    pub timed_out: bool,
}

/// Final summary report returned by [`PsoPrewarmQueue::drain_with_timeout`].
pub type PsoPrewarmReport = PsoPrewarmQueueTelemetry;

struct BoundedQueueState<D, O> {
    cancelled: bool,
    pending: VecDeque<(PipelineKey, D)>,
    queued_keys: HashSet<PipelineKey>,
    in_flight_keys: HashSet<PipelineKey>,
    warm_cache_keys: HashSet<PipelineKey>,
    completed: HashMap<PipelineKey, Result<O, AlError>>,
    queued: u64,
    compiled_ok: u64,
    dedup_hits: u64,
    cache_hits: u64,
    failed: u64,
    cancelled_count: u64,
    rejected_full: u64,
    compile_durations_us: Vec<u64>,
    timed_out: bool,
}

struct BoundedShared<C: PsoCompiler> {
    compiler: Arc<C>,
    worker_threads: usize,
    max_queue_capacity: usize,
    started_at: Instant,
    state: Mutex<BoundedQueueState<C::Desc, C::Output>>,
    cv_work: Condvar,
    cv_done: Condvar,
}

/// Pure-std bounded multi-threaded pre-launch PSO warm-up queue.
///
/// Accepts persisted ALSC/PSO descriptor keys before first draw, deduplicates queued and
/// in-flight keys, compiles pipelines across `min(4, available_parallelism)` workers by
/// default, catches failing or panicking compiler callbacks safely, supports graceful
/// cancellation and timeout, and reports crisp latency/hit telemetry.
pub struct PsoPrewarmQueue<C: PsoCompiler> {
    shared: Arc<BoundedShared<C>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl<C: PsoCompiler> PsoPrewarmQueue<C> {
    /// Creates and starts a [`PsoPrewarmQueue`] with `config`.
    pub fn new(compiler: Arc<C>, config: PsoPrewarmQueueConfig) -> Result<Self, AlError> {
        config.validate()?;
        let shared = Arc::new(BoundedShared {
            compiler,
            worker_threads: config.worker_count,
            max_queue_capacity: config.max_queue_capacity,
            started_at: Instant::now(),
            state: Mutex::new(BoundedQueueState {
                cancelled: false,
                pending: VecDeque::new(),
                queued_keys: HashSet::new(),
                in_flight_keys: HashSet::new(),
                warm_cache_keys: HashSet::new(),
                completed: HashMap::new(),
                queued: 0,
                compiled_ok: 0,
                dedup_hits: 0,
                cache_hits: 0,
                failed: 0,
                cancelled_count: 0,
                rejected_full: 0,
                compile_durations_us: Vec::new(),
                timed_out: false,
            }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(config.worker_count);
        for idx in 0..config.worker_count {
            let shared_clone = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("al-pso-qwarm-{idx}"))
                .spawn(move || bounded_worker_loop(shared_clone))
                .map_err(|err| {
                    AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::pso_prewarm",
                        format!("failed spawning bounded PSO warm-up worker {idx}: {err}"),
                    )
                })?;
            workers.push(handle);
        }

        Ok(Self {
            shared,
            workers: Mutex::new(workers),
        })
    }

    /// Creates a [`PsoPrewarmQueue`] using [`PsoPrewarmQueueConfig::default`].
    #[must_use]
    pub fn with_default_config(compiler: Arc<C>) -> Self {
        Self::new(compiler, PsoPrewarmQueueConfig::default())
            .expect("default PsoPrewarmQueueConfig is valid")
    }

    /// Marks `key` as already resident in a persistent warm cache (e.g., on-disk ALSC/PSO cache)
    /// so subsequent submissions report `CacheHit` immediately without recompiling.
    pub fn mark_cached(&self, key: PipelineKey) {
        let mut st = lock_unpoisoned(&self.shared.state);
        st.warm_cache_keys.insert(key);
    }

    /// Enqueues a single `(key, desc)` pair for background compilation, deduplicating queued
    /// and in-flight keys and enforcing `max_queue_capacity`.
    pub fn enqueue(&self, key: PipelineKey, desc: C::Desc) -> PsoPrewarmEnqueueOutcome {
        let mut st = lock_unpoisoned(&self.shared.state);
        if st.cancelled {
            return PsoPrewarmEnqueueOutcome {
                key,
                status: PsoPrewarmEnqueueStatus::RejectedCancelled,
            };
        }
        if st.warm_cache_keys.contains(&key) || st.completed.contains_key(&key) {
            st.cache_hits += 1;
            return PsoPrewarmEnqueueOutcome {
                key,
                status: PsoPrewarmEnqueueStatus::CacheHit,
            };
        }
        if st.in_flight_keys.contains(&key) {
            st.dedup_hits += 1;
            return PsoPrewarmEnqueueOutcome {
                key,
                status: PsoPrewarmEnqueueStatus::DedupInFlight,
            };
        }
        if st.queued_keys.contains(&key) {
            st.dedup_hits += 1;
            return PsoPrewarmEnqueueOutcome {
                key,
                status: PsoPrewarmEnqueueStatus::DedupQueued,
            };
        }
        if st.pending.len() >= self.shared.max_queue_capacity {
            st.rejected_full += 1;
            return PsoPrewarmEnqueueOutcome {
                key,
                status: PsoPrewarmEnqueueStatus::RejectedQueueFull,
            };
        }

        st.queued += 1;
        st.queued_keys.insert(key);
        st.pending.push_back((key, desc));
        self.shared.cv_work.notify_one();
        PsoPrewarmEnqueueOutcome {
            key,
            status: PsoPrewarmEnqueueStatus::Queued,
        }
    }

    /// Enqueues a batch of `(key, desc)` pairs atomically under the queue mutex.
    pub fn enqueue_batch(
        &self,
        items: impl IntoIterator<Item = (PipelineKey, C::Desc)>,
    ) -> Vec<PsoPrewarmEnqueueOutcome> {
        let mut out = Vec::new();
        let mut wake = false;
        let mut st = lock_unpoisoned(&self.shared.state);
        for (key, desc) in items {
            if st.cancelled {
                out.push(PsoPrewarmEnqueueOutcome {
                    key,
                    status: PsoPrewarmEnqueueStatus::RejectedCancelled,
                });
                continue;
            }
            if st.warm_cache_keys.contains(&key) || st.completed.contains_key(&key) {
                st.cache_hits += 1;
                out.push(PsoPrewarmEnqueueOutcome {
                    key,
                    status: PsoPrewarmEnqueueStatus::CacheHit,
                });
                continue;
            }
            if st.in_flight_keys.contains(&key) {
                st.dedup_hits += 1;
                out.push(PsoPrewarmEnqueueOutcome {
                    key,
                    status: PsoPrewarmEnqueueStatus::DedupInFlight,
                });
                continue;
            }
            if st.queued_keys.contains(&key) {
                st.dedup_hits += 1;
                out.push(PsoPrewarmEnqueueOutcome {
                    key,
                    status: PsoPrewarmEnqueueStatus::DedupQueued,
                });
                continue;
            }
            if st.pending.len() >= self.shared.max_queue_capacity {
                st.rejected_full += 1;
                out.push(PsoPrewarmEnqueueOutcome {
                    key,
                    status: PsoPrewarmEnqueueStatus::RejectedQueueFull,
                });
                continue;
            }
            st.queued += 1;
            st.queued_keys.insert(key);
            st.pending.push_back((key, desc));
            wake = true;
            out.push(PsoPrewarmEnqueueOutcome {
                key,
                status: PsoPrewarmEnqueueStatus::Queued,
            });
        }
        if wake {
            self.shared.cv_work.notify_all();
        }
        out
    }

    /// Enqueues the hottest descriptors from an `ALPW` [`WarmupManifest`].
    pub fn enqueue_from_manifest(
        &self,
        manifest: &WarmupManifest,
        max_entries: Option<usize>,
        mut resolve_desc: impl FnMut(PipelineKey) -> Option<C::Desc>,
    ) -> usize {
        let ranked = manifest.entries_by_hotness();
        let limit = max_entries.unwrap_or(ranked.len());
        let mut batch = Vec::new();
        for entry in ranked.into_iter().take(limit) {
            if let Some(desc) = resolve_desc(entry.key) {
                batch.push((entry.key, desc));
            }
        }
        self.enqueue_batch(batch)
            .into_iter()
            .filter(|o| o.status == PsoPrewarmEnqueueStatus::Queued)
            .count()
    }

    /// Returns a cloned copy of the compiled result for `key` if completed.
    #[must_use]
    pub fn try_get(&self, key: PipelineKey) -> Option<Result<C::Output, AlError>> {
        let st = lock_unpoisoned(&self.shared.state);
        st.completed.get(&key).cloned()
    }

    /// Returns all successfully compiled `(PipelineKey, Output)` pairs currently retained.
    #[must_use]
    pub fn take_compiled_ok(&self) -> Vec<(PipelineKey, C::Output)> {
        let st = lock_unpoisoned(&self.shared.state);
        st.completed
            .iter()
            .filter_map(|(&k, res)| res.as_ref().ok().cloned().map(|v| (k, v)))
            .collect()
    }

    /// Signals graceful cancellation: drains unstarted queued items cleanly, records
    /// `cancelled` telemetry, and wakes workers and waiters without blocking on in-flight work.
    pub fn cancel(&self) {
        let mut st = lock_unpoisoned(&self.shared.state);
        if st.cancelled {
            return;
        }
        st.cancelled = true;
        let drained = st.pending.len();
        st.pending.clear();
        st.queued_keys.clear();
        st.cancelled_count += drained as u64;
        self.shared.cv_work.notify_all();
        self.shared.cv_done.notify_all();
    }

    /// Returns `true` after [`Self::cancel`] has been called or a drain timeout fired.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        lock_unpoisoned(&self.shared.state).cancelled
    }

    /// Waits for all queued and in-flight items to complete, cancelling unstarted work
    /// gracefully if `timeout` elapses first.
    pub fn drain_with_timeout(&self, timeout: Duration) -> PsoPrewarmReport {
        let deadline = Instant::now() + timeout;
        let mut st = lock_unpoisoned(&self.shared.state);
        while !st.pending.is_empty() || !st.in_flight_keys.is_empty() {
            let now = Instant::now();
            if now >= deadline {
                st.timed_out = true;
                if !st.cancelled {
                    st.cancelled = true;
                    let drained = st.pending.len();
                    st.pending.clear();
                    st.queued_keys.clear();
                    st.cancelled_count += drained as u64;
                    self.shared.cv_work.notify_all();
                }
                break;
            }
            let wait_for = deadline - now;
            let (guard, timeout_res) = self
                .shared
                .cv_done
                .wait_timeout(st, wait_for)
                .unwrap_or_else(PoisonError::into_inner);
            st = guard;
            if timeout_res.timed_out() && (!st.pending.is_empty() || !st.in_flight_keys.is_empty())
            {
                st.timed_out = true;
                if !st.cancelled {
                    st.cancelled = true;
                    let drained = st.pending.len();
                    st.pending.clear();
                    st.queued_keys.clear();
                    st.cancelled_count += drained as u64;
                    self.shared.cv_work.notify_all();
                }
                break;
            }
        }
        snapshot_bounded_telemetry(&self.shared, &st)
    }

    /// Waits until all queued and in-flight work finishes (no timeout).
    pub fn drain(&self) -> PsoPrewarmReport {
        let mut st = lock_unpoisoned(&self.shared.state);
        while !st.pending.is_empty() || !st.in_flight_keys.is_empty() {
            st = self
                .shared
                .cv_done
                .wait(st)
                .unwrap_or_else(PoisonError::into_inner);
        }
        snapshot_bounded_telemetry(&self.shared, &st)
    }

    /// Returns a point-in-time telemetry snapshot.
    #[must_use]
    pub fn telemetry(&self) -> PsoPrewarmQueueTelemetry {
        let st = lock_unpoisoned(&self.shared.state);
        snapshot_bounded_telemetry(&self.shared, &st)
    }

    /// Cancels unstarted work and joins every worker thread cleanly.
    pub fn shutdown(&self) {
        self.cancel();
        let handles: Vec<JoinHandle<()>> = lock_unpoisoned(&self.workers).drain(..).collect();
        for handle in handles {
            let _ = handle.join();
        }
    }
}

impl<C: PsoCompiler> Drop for PsoPrewarmQueue<C> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn compute_p99_us(samples: &[u64]) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let idx = ((sorted.len() * 99) / 100).min(sorted.len() - 1);
    sorted[idx]
}

fn snapshot_bounded_telemetry<C: PsoCompiler>(
    shared: &BoundedShared<C>,
    st: &BoundedQueueState<C::Desc, C::Output>,
) -> PsoPrewarmQueueTelemetry {
    PsoPrewarmQueueTelemetry {
        queued: st.queued,
        compiled_ok: st.compiled_ok,
        dedup_hits: st.dedup_hits,
        cache_hits: st.cache_hits,
        failed: st.failed,
        cancelled: st.cancelled_count,
        rejected_full: st.rejected_full,
        elapsed_us: shared.started_at.elapsed().as_micros() as u64,
        p99_compile_us: compute_p99_us(&st.compile_durations_us),
        in_flight: st.in_flight_keys.len(),
        pending: st.pending.len(),
        worker_threads: shared.worker_threads,
        max_queue_capacity: shared.max_queue_capacity,
        timed_out: st.timed_out,
    }
}

fn bounded_worker_loop<C: PsoCompiler>(shared: Arc<BoundedShared<C>>) {
    loop {
        let (key, desc) = {
            let mut st = lock_unpoisoned(&shared.state);
            loop {
                if st.cancelled {
                    return;
                }
                if let Some(job) = st.pending.pop_front() {
                    st.queued_keys.remove(&job.0);
                    st.in_flight_keys.insert(job.0);
                    break job;
                }
                st = shared
                    .cv_work
                    .wait(st)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        };

        let started = Instant::now();
        let compile_result = catch_unwind(AssertUnwindSafe(|| shared.compiler.compile(key, &desc)))
            .unwrap_or_else(|_| {
                Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::pso_prewarm",
                    format!("compile callback panicked for pipeline key {key}"),
                ))
            });
        let elapsed_us = started.elapsed().as_micros() as u64;

        let mut st = lock_unpoisoned(&shared.state);
        st.in_flight_keys.remove(&key);
        st.compile_durations_us.push(elapsed_us);
        if compile_result.is_ok() {
            st.compiled_ok += 1;
        } else {
            st.failed += 1;
        }
        st.completed.insert(key, compile_result);
        shared.cv_done.notify_all();
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn promote_to_urgent_locked<D, O>(
    st: &mut QueueState<D, O>,
    key: PipelineKey,
    old_priority: PrewarmPriority,
) {
    st.remove_from_queue(key, old_priority);
    if let Some(EntryState::Queued { priority, .. }) = st.entries.get_mut(&key) {
        *priority = PrewarmPriority::Urgent;
    }
    st.urgent_q.push_back(key);
    st.promoted_to_urgent += 1;
}

fn enqueue_locked<D, O>(
    st: &mut QueueState<D, O>,
    key: PipelineKey,
    desc: D,
    priority: PrewarmPriority,
    hit_delta: u64,
    min_frame: u64,
) -> (PrewarmSubmitOutcome, bool, bool) {
    if st.shutdown {
        return (
            PrewarmSubmitOutcome {
                key,
                status: PrewarmSubmitStatus::RejectedShutdown,
                deduplicated: false,
                already_ready: false,
                promoted_to_urgent: false,
            },
            false,
            false,
        );
    }

    st.submitted += 1;
    st.record_usage(key, hit_delta, min_frame);

    match st.entries.get(&key) {
        Some(EntryState::Completed(_)) => {
            st.deduped += 1;
            return (
                PrewarmSubmitOutcome {
                    key,
                    status: PrewarmSubmitStatus::AlreadyCompleted,
                    deduplicated: true,
                    already_ready: true,
                    promoted_to_urgent: false,
                },
                false,
                false,
            );
        }
        Some(EntryState::InFlight) => {
            st.deduped += 1;
            return (
                PrewarmSubmitOutcome {
                    key,
                    status: PrewarmSubmitStatus::DeduplicatedInFlight,
                    deduplicated: true,
                    already_ready: false,
                    promoted_to_urgent: false,
                },
                false,
                false,
            );
        }
        Some(EntryState::Queued {
            priority: existing_prio,
            ..
        }) => {
            let existing = *existing_prio;
            st.deduped += 1;
            if priority > existing {
                if priority == PrewarmPriority::Urgent {
                    promote_to_urgent_locked(st, key, existing);
                    return (
                        PrewarmSubmitOutcome {
                            key,
                            status: PrewarmSubmitStatus::PromotedPriority,
                            deduplicated: true,
                            already_ready: false,
                            promoted_to_urgent: true,
                        },
                        true,
                        false,
                    );
                }
                st.remove_from_queue(key, existing);
                if let Some(EntryState::Queued {
                    priority: slot_prio,
                    ..
                }) = st.entries.get_mut(&key)
                {
                    *slot_prio = priority;
                }
                st.queue_for_mut(priority).push_back(key);
                return (
                    PrewarmSubmitOutcome {
                        key,
                        status: PrewarmSubmitStatus::PromotedPriority,
                        deduplicated: true,
                        already_ready: false,
                        promoted_to_urgent: false,
                    },
                    false,
                    true,
                );
            }
            return (
                PrewarmSubmitOutcome {
                    key,
                    status: PrewarmSubmitStatus::DeduplicatedQueued,
                    deduplicated: true,
                    already_ready: false,
                    promoted_to_urgent: false,
                },
                false,
                false,
            );
        }
        None => {}
    }

    st.entries
        .insert(key, EntryState::Queued { priority, desc });
    st.queue_for_mut(priority).push_back(key);
    st.update_peak_depth();

    let wake_all = priority == PrewarmPriority::Urgent;
    (
        PrewarmSubmitOutcome {
            key,
            status: PrewarmSubmitStatus::Enqueued,
            deduplicated: false,
            already_ready: false,
            promoted_to_urgent: false,
        },
        wake_all,
        !wake_all,
    )
}

fn pop_next_job_locked<D, O>(
    st: &mut QueueState<D, O>,
    worker_idx: usize,
) -> Option<(PipelineKey, D)> {
    // Urgent requests mobilize the full worker pool (which already leaves render headroom).
    let key = if let Some(k) = st.urgent_q.pop_front() {
        k
    } else if worker_idx < st.active_background_budget {
        if let Some(k) = st.normal_q.pop_front() {
            k
        } else {
            st.background_q.pop_front()?
        }
    } else {
        return None;
    };

    match st.entries.insert(key, EntryState::InFlight) {
        Some(EntryState::Queued { desc, .. }) => {
            st.in_flight_count += 1;
            Some((key, desc))
        }
        other => {
            if let Some(prev) = other {
                st.entries.insert(key, prev);
            } else {
                st.entries.remove(&key);
            }
            None
        }
    }
}

struct InFlightPanicGuard<'a, C: PsoCompiler> {
    shared: &'a SharedState<C>,
    key: PipelineKey,
    armed: bool,
}

impl<C: PsoCompiler> Drop for InFlightPanicGuard<'_, C> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut st = lock_unpoisoned(&self.shared.state);
        st.in_flight_count = st.in_flight_count.saturating_sub(1);
        st.failed += 1;
        st.entries.insert(
            self.key,
            EntryState::Completed(Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::pso_prewarm",
                "worker panicked while compiling pipeline",
            ))),
        );
        self.shared.cv_done.notify_all();
    }
}

fn worker_loop<C: PsoCompiler>(shared: Arc<SharedState<C>>, worker_idx: usize) {
    loop {
        let (key, desc) = {
            let mut st = lock_unpoisoned(&shared.state);
            loop {
                if st.shutdown {
                    return;
                }
                if let Some(job) = pop_next_job_locked(&mut st, worker_idx) {
                    break job;
                }
                st = shared
                    .cv_work
                    .wait(st)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        };

        let mut panic_guard = InFlightPanicGuard {
            shared: &shared,
            key,
            armed: true,
        };
        let started = Instant::now();
        let result = shared.compiler.compile(key, &desc);
        let elapsed_us = started.elapsed().as_micros() as u64;
        panic_guard.armed = false;

        let mut st = lock_unpoisoned(&shared.state);
        st.in_flight_count = st.in_flight_count.saturating_sub(1);
        st.total_compile_us = st.total_compile_us.saturating_add(elapsed_us);
        st.compile_samples += 1;
        if result.is_ok() {
            st.completed += 1;
        } else {
            st.failed += 1;
        }
        st.entries.insert(key, EntryState::Completed(result));
        shared.cv_done.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oracle::CullMode;
    use crate::pso_cache::BlendMode;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Barrier;
    use std::time::Duration;

    #[derive(Clone, Debug)]
    struct MockPipelineDesc {
        label: String,
        delay_ms: u64,
        fail: bool,
    }

    impl MockPipelineDesc {
        fn ok(label: &str) -> Self {
            Self {
                label: label.to_owned(),
                delay_ms: 0,
                fail: false,
            }
        }

        fn delayed(label: &str, delay_ms: u64) -> Self {
            Self {
                label: label.to_owned(),
                delay_ms,
                fail: false,
            }
        }

        fn failing(label: &str) -> Self {
            Self {
                label: label.to_owned(),
                delay_ms: 0,
                fail: true,
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct MockCompiledPso {
        key: PipelineKey,
        label: String,
        compile_seq: usize,
    }

    struct MockCompiler {
        compile_calls: AtomicUsize,
        order_log: Mutex<Vec<PipelineKey>>,
        gate: Mutex<bool>,
        gate_cv: Condvar,
        hold_key: Option<PipelineKey>,
        on_start_count: AtomicUsize,
    }

    impl MockCompiler {
        fn immediate() -> Self {
            Self {
                compile_calls: AtomicUsize::new(0),
                order_log: Mutex::new(Vec::new()),
                gate: Mutex::new(true),
                gate_cv: Condvar::new(),
                hold_key: None,
                on_start_count: AtomicUsize::new(0),
            }
        }

        fn gated(hold_key: Option<PipelineKey>) -> Self {
            Self {
                compile_calls: AtomicUsize::new(0),
                order_log: Mutex::new(Vec::new()),
                gate: Mutex::new(false),
                gate_cv: Condvar::new(),
                hold_key,
                on_start_count: AtomicUsize::new(0),
            }
        }

        fn release_gate(&self) {
            let mut open = lock_unpoisoned(&self.gate);
            *open = true;
            self.gate_cv.notify_all();
        }
    }

    impl PsoCompiler for MockCompiler {
        type Desc = MockPipelineDesc;
        type Output = MockCompiledPso;

        fn compile(&self, key: PipelineKey, desc: &Self::Desc) -> Result<Self::Output, AlError> {
            self.on_start_count.fetch_add(1, Ordering::SeqCst);
            let should_wait = self.hold_key.is_none_or(|target| target == key);
            if should_wait {
                let mut open = lock_unpoisoned(&self.gate);
                while !*open {
                    open = self
                        .gate_cv
                        .wait(open)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            }
            if desc.delay_ms > 0 {
                thread::sleep(Duration::from_millis(desc.delay_ms));
            }
            let seq = self.compile_calls.fetch_add(1, Ordering::SeqCst) + 1;
            lock_unpoisoned(&self.order_log).push(key);
            if desc.fail {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "mock::compiler",
                    format!("simulated compile failure for {}", desc.label),
                ));
            }
            Ok(MockCompiledPso {
                key,
                label: desc.label.clone(),
                compile_seq: seq,
            })
        }
    }

    fn temp_manifest_path(tag: &str) -> std::path::PathBuf {
        let seq = MANIFEST_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "al_pso_prewarm_test_{tag}_{}_{seq}.alpw",
            std::process::id()
        ))
    }

    #[test]
    fn adaptive_concurrency_scales_smoothly_without_core_cliffs_and_adapts_bidirectionally() {
        let cfg = PrewarmConfig::default();
        cfg.validate().expect("default config is valid");

        // Monotonic scaling across arbitrary hardware thread counts, always >= 1 worker
        // and always leaving headroom for the render/main thread whenever hw >= 2.
        let mut prev_workers = 0usize;
        for hw in [1usize, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64] {
            let workers = cfg.worker_pool_size(hw);
            assert!(workers >= 1, "must keep >= 1 worker on {hw} threads");
            assert!(
                workers >= prev_workers,
                "worker count must scale monotonically ({hw} -> {workers} < {prev_workers})"
            );
            if hw >= 2 {
                assert!(
                    workers < hw,
                    "must reserve render-thread headroom on {hw}-thread host (got {workers})"
                );
            }
            prev_workers = workers;
        }

        // Verify live bidirectional scaling in response to render-frame pressure signals.
        let compiler = Arc::new(MockCompiler::immediate());
        let prewarmer = PsoPrewarmer::with_hardware_parallelism(compiler, 16, cfg)
            .expect("prewarmer builds cleanly");
        let initial_stats = prewarmer.stats();
        assert_eq!(initial_stats.hardware_parallelism, 16);
        assert_eq!(initial_stats.worker_threads, 12);
        assert_eq!(initial_stats.active_background_budget, 12);

        // Escalate render CPU pressure near budget -> background concurrency throttles down.
        let mut throttled_budget = initial_stats.active_background_budget;
        for _ in 0..16 {
            throttled_budget = prewarmer.report_frame_headroom(16_500, 16_667);
        }
        assert_eq!(
            throttled_budget, 1,
            "heavy render pressure should smoothly throttle background workers to 1"
        );

        // Relieve render pressure -> background concurrency smoothly recovers back up.
        let mut recovered_budget = throttled_budget;
        for _ in 0..24 {
            recovered_budget = prewarmer.report_frame_headroom(4_000, 16_667);
        }
        assert_eq!(
            recovered_budget, 12,
            "recovered frame headroom should smoothly restore full background concurrency"
        );
    }

    #[test]
    fn priority_ordering_drains_urgent_before_normal_before_background() {
        let cfg = PrewarmConfig {
            max_workers_cap: Some(1),
            ..PrewarmConfig::default()
        };
        // Hold the single worker on a blocker job while queueing Background, Normal, Urgent.
        let blocker_key = PipelineKey::from_u64(1);
        let bg_key = PipelineKey::from_u64(10);
        let normal_key = PipelineKey::from_u64(20);
        let urgent_key = PipelineKey::from_u64(30);

        let compiler = Arc::new(MockCompiler::gated(Some(blocker_key)));
        let prewarmer = PsoPrewarmer::with_hardware_parallelism(Arc::clone(&compiler), 8, cfg)
            .expect("single-worker test pool");

        prewarmer.submit(
            blocker_key,
            MockPipelineDesc::ok("blocker"),
            PrewarmPriority::Urgent,
        );
        while compiler.on_start_count.load(Ordering::SeqCst) == 0 {
            thread::yield_now();
        }

        prewarmer.submit_batch([
            (
                bg_key,
                MockPipelineDesc::ok("bg"),
                PrewarmPriority::Background,
            ),
            (
                normal_key,
                MockPipelineDesc::ok("normal"),
                PrewarmPriority::Normal,
            ),
            (
                urgent_key,
                MockPipelineDesc::ok("urgent"),
                PrewarmPriority::Urgent,
            ),
        ]);

        let pre_stats = prewarmer.stats();
        assert_eq!(pre_stats.peak_queue_depth, 3);
        assert!(prewarmer.try_get(bg_key).is_none());
        assert!(prewarmer.try_get(urgent_key).is_none());

        compiler.release_gate();
        prewarmer.wait_idle();

        let order = lock_unpoisoned(&compiler.order_log).clone();
        assert_eq!(order, vec![blocker_key, urgent_key, normal_key, bg_key]);
        let stats = prewarmer.stats();
        assert_eq!(stats.submitted, 4);
        assert_eq!(stats.completed, 4);
        assert_eq!(stats.failed, 0);
    }

    #[test]
    fn deduplicates_concurrent_requests_and_shares_result_across_waiters() {
        let key_128 = PipelineKey::from_u64_pair(0xDEAD_BEEF_CAFE_BABE, 0x0123_4567_89AB_CDEF);
        let compiler = Arc::new(MockCompiler::gated(None));
        let prewarmer = Arc::new(
            PsoPrewarmer::with_hardware_parallelism(
                Arc::clone(&compiler),
                8,
                PrewarmConfig::default(),
            )
            .expect("pool"),
        );

        let first = prewarmer.submit(
            key_128,
            MockPipelineDesc::delayed("shared_pso", 5),
            PrewarmPriority::Normal,
        );
        assert_eq!(first.status, PrewarmSubmitStatus::Enqueued);
        assert!(!first.deduplicated);

        // Wait until the worker thread has transitioned the job to InFlight.
        while compiler.on_start_count.load(Ordering::SeqCst) == 0 {
            thread::yield_now();
        }

        let dup_inflight = prewarmer.submit(
            key_128,
            MockPipelineDesc::ok("shared_pso"),
            PrewarmPriority::Normal,
        );
        assert_eq!(
            dup_inflight.status,
            PrewarmSubmitStatus::DeduplicatedInFlight
        );
        assert!(dup_inflight.deduplicated);
        assert!(!dup_inflight.already_ready);

        let barrier = Arc::new(Barrier::new(5));
        let mut waiter_handles = Vec::new();
        for _ in 0..4 {
            let pw = Arc::clone(&prewarmer);
            let b = Arc::clone(&barrier);
            waiter_handles.push(thread::spawn(move || {
                b.wait();
                pw.wait_urgent(key_128)
            }));
        }

        barrier.wait();
        thread::sleep(Duration::from_millis(5));
        compiler.release_gate();

        let mut results = Vec::new();
        for h in waiter_handles {
            results.push(h.join().expect("waiter joined").expect("compile ok"));
        }
        for res in &results {
            assert_eq!(res.key, key_128);
            assert_eq!(res.compile_seq, 1);
            assert_eq!(res.label, "shared_pso");
        }
        assert_eq!(compiler.compile_calls.load(Ordering::SeqCst), 1);

        let dup_done = prewarmer.submit(
            key_128,
            MockPipelineDesc::ok("shared_pso"),
            PrewarmPriority::Background,
        );
        assert_eq!(dup_done.status, PrewarmSubmitStatus::AlreadyCompleted);
        assert!(dup_done.already_ready);
        assert!(dup_done.deduplicated);

        let ready = prewarmer.try_get(key_128).expect("ready").expect("ok");
        assert_eq!(ready, results[0]);

        let stats = prewarmer.stats();
        assert_eq!(stats.submitted, 3);
        assert_eq!(stats.deduped, 2);
        assert_eq!(stats.completed, 1);
    }

    #[test]
    fn wait_urgent_promotes_queued_background_job_ahead_of_normal_backlog() {
        let cfg = PrewarmConfig {
            max_workers_cap: Some(1),
            ..PrewarmConfig::default()
        };
        let blocker = PipelineKey::from_u64(100);
        let normal_1 = PipelineKey::from_u64(101);
        let normal_2 = PipelineKey::from_u64(102);
        let target_bg = PipelineKey::from_u64(103);

        let compiler = Arc::new(MockCompiler::gated(Some(blocker)));
        let prewarmer = Arc::new(
            PsoPrewarmer::with_hardware_parallelism(Arc::clone(&compiler), 8, cfg).expect("pool"),
        );

        prewarmer.submit(
            blocker,
            MockPipelineDesc::ok("blocker"),
            PrewarmPriority::Urgent,
        );
        while compiler.on_start_count.load(Ordering::SeqCst) == 0 {
            thread::yield_now();
        }

        prewarmer.submit_batch([
            (
                normal_1,
                MockPipelineDesc::ok("n1"),
                PrewarmPriority::Normal,
            ),
            (
                normal_2,
                MockPipelineDesc::ok("n2"),
                PrewarmPriority::Normal,
            ),
            (
                target_bg,
                MockPipelineDesc::ok("target_bg"),
                PrewarmPriority::Background,
            ),
        ]);

        // Promote target_bg while blocker is still holding the single worker.
        let pw_wait = Arc::clone(&prewarmer);
        let wait_handle = thread::spawn(move || pw_wait.wait_urgent(target_bg));

        while prewarmer.stats().promoted_to_urgent == 0 {
            thread::yield_now();
        }
        compiler.release_gate();

        let compiled = wait_handle.join().expect("join").expect("ok");
        assert_eq!(compiled.key, target_bg);
        prewarmer.wait_idle();

        let order = lock_unpoisoned(&compiler.order_log).clone();
        assert_eq!(order, vec![blocker, target_bg, normal_1, normal_2]);
        assert_eq!(prewarmer.stats().promoted_to_urgent, 1);
    }

    #[test]
    fn failure_propagates_cleanly_to_concurrent_waiters_and_stats() {
        let key = PipelineKey::from_u64(777);
        let compiler = Arc::new(MockCompiler::gated(None));
        let prewarmer = Arc::new(
            PsoPrewarmer::with_hardware_parallelism(
                Arc::clone(&compiler),
                4,
                PrewarmConfig::default(),
            )
            .expect("pool"),
        );

        prewarmer.submit(
            key,
            MockPipelineDesc::failing("bad_pso"),
            PrewarmPriority::Normal,
        );
        let pw1 = Arc::clone(&prewarmer);
        let pw2 = Arc::clone(&prewarmer);
        let h1 = thread::spawn(move || pw1.wait_urgent(key));
        let h2 = thread::spawn(move || pw2.wait_urgent(key));

        thread::sleep(Duration::from_millis(5));
        compiler.release_gate();

        let r1 = h1
            .join()
            .expect("join1")
            .expect_err("must propagate failure");
        let r2 = h2
            .join()
            .expect("join2")
            .expect_err("must propagate failure");
        assert_eq!(r1.kind(), ErrorKind::BackendFailure);
        assert_eq!(r2.kind(), ErrorKind::BackendFailure);

        let stats = prewarmer.stats();
        assert_eq!(stats.completed, 0);
        assert_eq!(stats.failed, 1);
        assert!(prewarmer.try_get(key).expect("finished").is_err());

        // Invalidation clears the failed entry so it can be re-submitted cleanly.
        assert!(prewarmer.invalidate(key));
        assert!(prewarmer.try_get(key).is_none());
        let ok = prewarmer
            .get_or_compile_urgent(key, MockPipelineDesc::ok("recovered"))
            .expect("recompiled cleanly");
        assert_eq!(ok.label, "recovered");
    }

    #[test]
    fn warmup_manifest_roundtrip_sorts_keys_ranks_hotness_and_rejects_corruption() {
        let pso_a = PsoKey {
            vs_hash: 0x1111,
            fs_hash: 0x2222,
            cull_mode: CullMode::Back,
            depth_test: true,
            depth_write: true,
            blend_mode: BlendMode::Opaque,
            color_format: 28,
            depth_format: 40,
        };
        let key_hot = PipelineKey::from_pso_key(&pso_a);
        let key_warm = PipelineKey::from_u128(50);
        let key_cold = PipelineKey::from_u64(5);

        let compiler1 = Arc::new(MockCompiler::immediate());
        let pw1 = PsoPrewarmer::with_hardware_parallelism(
            Arc::clone(&compiler1),
            4,
            PrewarmConfig::default(),
        )
        .expect("pool1");
        pw1.advance_frame(120);
        pw1.submit(
            key_cold,
            MockPipelineDesc::ok("cold"),
            PrewarmPriority::Normal,
        );
        pw1.submit(
            key_warm,
            MockPipelineDesc::ok("warm"),
            PrewarmPriority::Normal,
        );
        pw1.submit(
            key_hot,
            MockPipelineDesc::ok("hot"),
            PrewarmPriority::Normal,
        );
        pw1.wait_idle();

        // Simulate frame hits: hot used 5 times, warm used 2 times, cold used 0 extra times.
        for f in 121..=125 {
            pw1.advance_frame(f);
            assert!(pw1.try_get(key_hot).expect("ready").is_ok());
        }
        pw1.advance_frame(126);
        assert!(pw1.try_get(key_warm).expect("ready").is_ok());
        assert!(pw1.try_get(key_warm).expect("ready").is_ok());

        let manifest_path = temp_manifest_path("roundtrip");
        let saved_count = pw1.save_manifest(&manifest_path).expect("save manifest");
        assert_eq!(saved_count, 3);

        let bytes = fs::read(&manifest_path).expect("read manifest bytes");
        assert_eq!(&bytes[..4], b"ALPW");
        let decoded = WarmupManifest::decode(&bytes).expect("decode clean manifest");
        assert_eq!(decoded.snapshot_frame, 126);
        // Binary storage order is strictly ascending by PipelineKey.
        let stored_keys: Vec<PipelineKey> = decoded.entries().iter().map(|e| e.key).collect();
        let mut expected_sorted = stored_keys.clone();
        expected_sorted.sort();
        assert_eq!(stored_keys, expected_sorted);

        // Encoding is byte-for-byte deterministic.
        assert_eq!(decoded.encode(), bytes);

        // Relaunch warm-up queues hottest entries first in Background priority.
        let cfg_single = PrewarmConfig {
            max_workers_cap: Some(1),
            ..PrewarmConfig::default()
        };
        let compiler2 = Arc::new(MockCompiler::gated(None));
        let pw2 = PsoPrewarmer::with_hardware_parallelism(Arc::clone(&compiler2), 4, cfg_single)
            .expect("pool2");

        let queued = pw2
            .warm_from_manifest_file(&manifest_path, None, |k| {
                Some(MockPipelineDesc::ok(&format!("relaunch_{k}")))
            })
            .expect("load and warm");
        assert_eq!(queued, 3);

        compiler2.release_gate();
        pw2.wait_idle();
        let launch_order = lock_unpoisoned(&compiler2.order_log).clone();
        assert_eq!(launch_order, vec![key_hot, key_warm, key_cold]);

        // Corrupt manifest rejection checks.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(WarmupManifest::decode(&bad_magic).is_err());

        let mut bad_version = bytes.clone();
        bad_version[4] = 99;
        assert!(WarmupManifest::decode(&bad_version).is_err());

        let mut bitflip_payload = bytes.clone();
        bitflip_payload[26] ^= 0x01;
        assert!(WarmupManifest::decode(&bitflip_payload).is_err());

        let mut bad_crc = bytes.clone();
        let crc_idx = bad_crc.len() - 36;
        bad_crc[crc_idx] ^= 0xFF;
        assert!(WarmupManifest::decode(&bad_crc).is_err());

        let truncated = &bytes[..bytes.len() - 5];
        assert!(WarmupManifest::decode(truncated).is_err());

        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(WarmupManifest::decode(&trailing).is_err());

        let _ = fs::remove_file(&manifest_path);
    }

    #[test]
    fn corrupt_unsorted_manifest_keys_rejected_even_with_valid_checksums() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&PREWARM_MANIFEST_MAGIC);
        raw.extend_from_slice(&PREWARM_MANIFEST_VERSION.to_le_bytes());
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&2u32.to_le_bytes());
        raw.extend_from_slice(&10u64.to_le_bytes());

        // Write keys out of order (20 before 10).
        for (k, hits, frame) in [(20u128, 3u64, 1u64), (10u128, 4u64, 2u64)] {
            raw.extend_from_slice(&k.to_le_bytes());
            raw.extend_from_slice(&hits.to_le_bytes());
            raw.extend_from_slice(&frame.to_le_bytes());
        }
        let crc = crc32_ieee(&raw);
        raw.extend_from_slice(&crc.to_le_bytes());
        let digest = sha256(&raw);
        raw.extend_from_slice(&digest);

        assert!(
            WarmupManifest::decode(&raw).is_err(),
            "unsorted keys must be rejected even with valid CRC/SHA-256"
        );
    }

    #[test]
    fn drop_and_cancellation_stress_never_deadlock_on_lost_wakeup() {
        for round in 0..32u64 {
            let compiler = Arc::new(MockCompiler::immediate());
            let pw = Arc::new(
                PsoPrewarmer::with_hardware_parallelism(
                    Arc::clone(&compiler),
                    8,
                    PrewarmConfig::default(),
                )
                .expect("stress pool"),
            );
            for i in 0..40u64 {
                let prio = match i % 3 {
                    0 => PrewarmPriority::Background,
                    1 => PrewarmPriority::Normal,
                    _ => PrewarmPriority::Urgent,
                };
                pw.submit(
                    PipelineKey::from_u64(round * 100 + i),
                    MockPipelineDesc::delayed("stress", u64::from(i % 4 == 0)),
                    prio,
                );
            }
            drop(pw);
        }

        // Verify pending queued jobs and blocked waiters wake up cleanly with cancellation error.
        let cfg = PrewarmConfig {
            max_workers_cap: Some(1),
            ..PrewarmConfig::default()
        };
        let blocker = PipelineKey::from_u64(1);
        let queued_victim = PipelineKey::from_u64(2);
        let compiler = Arc::new(MockCompiler::gated(Some(blocker)));
        let pw = Arc::new(
            PsoPrewarmer::with_hardware_parallelism(Arc::clone(&compiler), 4, cfg)
                .expect("cancel pool"),
        );
        pw.submit(
            blocker,
            MockPipelineDesc::ok("blocker"),
            PrewarmPriority::Urgent,
        );
        while compiler.on_start_count.load(Ordering::SeqCst) == 0 {
            thread::yield_now();
        }
        pw.submit(
            queued_victim,
            MockPipelineDesc::ok("victim"),
            PrewarmPriority::Background,
        );
        let pw_wait = Arc::clone(&pw);
        let waiter = thread::spawn(move || pw_wait.wait_urgent(queued_victim));
        while pw.stats().promoted_to_urgent == 0 {
            thread::yield_now();
        }

        let pw_shut = Arc::clone(&pw);
        let shut_handle = thread::spawn(move || pw_shut.cancel_and_shutdown());
        while pw.stats().cancelled == 0 {
            thread::yield_now();
        }
        let wait_res = waiter.join().expect("waiter joined cleanly");
        assert!(
            wait_res.is_err(),
            "cancelled waiter must receive error cleanly"
        );
        assert_eq!(pw.stats().cancelled, 1);

        compiler.release_gate();
        shut_handle.join().expect("shutdown joined cleanly");
    }

    #[derive(Clone, Debug)]
    struct PanicOrFailDesc {
        label: String,
        delay_ms: u64,
        fail: bool,
        panic: bool,
    }

    struct PanicOrFailCompiler {
        calls: AtomicUsize,
        order_log: Mutex<Vec<PipelineKey>>,
        gate: Mutex<bool>,
        gate_cv: Condvar,
        started: AtomicUsize,
    }

    impl PanicOrFailCompiler {
        fn immediate() -> Self {
            Self {
                calls: AtomicUsize::new(0),
                order_log: Mutex::new(Vec::new()),
                gate: Mutex::new(true),
                gate_cv: Condvar::new(),
                started: AtomicUsize::new(0),
            }
        }

        fn gated() -> Self {
            Self {
                calls: AtomicUsize::new(0),
                order_log: Mutex::new(Vec::new()),
                gate: Mutex::new(false),
                gate_cv: Condvar::new(),
                started: AtomicUsize::new(0),
            }
        }

        fn release(&self) {
            let mut open = lock_unpoisoned(&self.gate);
            *open = true;
            self.gate_cv.notify_all();
        }
    }

    impl PsoCompiler for PanicOrFailCompiler {
        type Desc = PanicOrFailDesc;
        type Output = String;

        fn compile(&self, key: PipelineKey, desc: &Self::Desc) -> Result<Self::Output, AlError> {
            self.started.fetch_add(1, Ordering::SeqCst);
            {
                let mut open = lock_unpoisoned(&self.gate);
                while !*open {
                    open = self
                        .gate_cv
                        .wait(open)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            }
            if desc.delay_ms > 0 {
                thread::sleep(Duration::from_millis(desc.delay_ms));
            }
            self.calls.fetch_add(1, Ordering::SeqCst);
            lock_unpoisoned(&self.order_log).push(key);
            if desc.panic {
                panic!("simulated compiler panic for {}", desc.label);
            }
            if desc.fail {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "mock::bounded",
                    format!("simulated failure for {}", desc.label),
                ));
            }
            Ok(desc.label.clone())
        }
    }

    #[test]
    fn bounded_prewarm_queue_deduplicates_tracks_cache_hits_and_enforces_capacity() {
        let default_workers = default_prewarm_worker_count();
        assert!((1..=4).contains(&default_workers));

        let compiler = Arc::new(PanicOrFailCompiler::gated());
        let queue = PsoPrewarmQueue::new(
            Arc::clone(&compiler),
            PsoPrewarmQueueConfig {
                worker_count: 1,
                max_queue_capacity: 2,
                default_timeout: Some(Duration::from_secs(2)),
            },
        )
        .expect("bounded queue builds");

        let k_cached = PipelineKey::from_u64(1);
        let k_a = PipelineKey::from_u64(2);
        let k_b = PipelineKey::from_u64(3);
        let k_c = PipelineKey::from_u64(4);
        let k_overflow = PipelineKey::from_u64(5);

        queue.mark_cached(k_cached);
        assert_eq!(
            queue
                .enqueue(
                    k_cached,
                    PanicOrFailDesc {
                        label: "cached".to_owned(),
                        delay_ms: 0,
                        fail: false,
                        panic: false,
                    }
                )
                .status,
            PsoPrewarmEnqueueStatus::CacheHit
        );

        let desc = |s: &str| PanicOrFailDesc {
            label: s.to_owned(),
            delay_ms: 0,
            fail: false,
            panic: false,
        };

        // First item starts immediately on the single worker and blocks on gate.
        assert_eq!(
            queue.enqueue(k_a, desc("a")).status,
            PsoPrewarmEnqueueStatus::Queued
        );
        while compiler.started.load(Ordering::SeqCst) == 0 {
            thread::yield_now();
        }
        assert_eq!(
            queue.enqueue(k_a, desc("a_dup")).status,
            PsoPrewarmEnqueueStatus::DedupInFlight
        );

        // Fill bounded pending queue (capacity 2) and verify dedup + overflow rejection.
        assert_eq!(
            queue.enqueue(k_b, desc("b")).status,
            PsoPrewarmEnqueueStatus::Queued
        );
        assert_eq!(
            queue.enqueue(k_b, desc("b_dup")).status,
            PsoPrewarmEnqueueStatus::DedupQueued
        );
        assert_eq!(
            queue.enqueue(k_c, desc("c")).status,
            PsoPrewarmEnqueueStatus::Queued
        );
        assert_eq!(
            queue.enqueue(k_overflow, desc("overflow")).status,
            PsoPrewarmEnqueueStatus::RejectedQueueFull
        );

        compiler.release();
        let report = queue.drain_with_timeout(Duration::from_secs(2));
        assert!(!report.timed_out);
        assert_eq!(report.queued, 3);
        assert_eq!(report.compiled_ok, 3);
        assert_eq!(report.dedup_hits, 2);
        assert_eq!(report.cache_hits, 1);
        assert_eq!(report.rejected_full, 1);
        assert_eq!(report.failed, 0);
        assert_eq!(compiler.calls.load(Ordering::SeqCst), 3);
        assert_eq!(
            lock_unpoisoned(&compiler.order_log).clone(),
            vec![k_a, k_b, k_c]
        );
        assert!(report.p99_compile_us <= report.elapsed_us.saturating_add(1_000));
    }

    #[test]
    fn bounded_prewarm_queue_catches_errors_and_panics_and_cancels_on_timeout() {
        let compiler = Arc::new(PanicOrFailCompiler::immediate());
        let queue = PsoPrewarmQueue::with_default_config(Arc::clone(&compiler));

        let k_ok = PipelineKey::from_u64(11);
        let k_err = PipelineKey::from_u64(12);
        let k_panic = PipelineKey::from_u64(13);

        queue.enqueue_batch([
            (
                k_ok,
                PanicOrFailDesc {
                    label: "ok".to_owned(),
                    delay_ms: 1,
                    fail: false,
                    panic: false,
                },
            ),
            (
                k_err,
                PanicOrFailDesc {
                    label: "err".to_owned(),
                    delay_ms: 0,
                    fail: true,
                    panic: false,
                },
            ),
            (
                k_panic,
                PanicOrFailDesc {
                    label: "panic".to_owned(),
                    delay_ms: 0,
                    fail: false,
                    panic: true,
                },
            ),
        ]);

        let report = queue.drain_with_timeout(Duration::from_secs(2));
        assert!(!report.timed_out);
        assert_eq!(report.compiled_ok, 1);
        assert_eq!(report.failed, 2);
        assert!(queue.try_get(k_ok).expect("ok present").is_ok());
        assert!(queue.try_get(k_err).expect("err present").is_err());
        assert!(queue.try_get(k_panic).expect("panic present").is_err());
        assert!(report.p99_compile_us > 0 || report.elapsed_us > 0);

        // Verify graceful timeout cancellation drops queued work cleanly.
        let slow_compiler = Arc::new(PanicOrFailCompiler::gated());
        let slow_queue = PsoPrewarmQueue::new(
            Arc::clone(&slow_compiler),
            PsoPrewarmQueueConfig {
                worker_count: 1,
                max_queue_capacity: 8,
                default_timeout: Some(Duration::from_millis(15)),
            },
        )
        .expect("slow queue");
        slow_queue.enqueue(
            PipelineKey::from_u64(100),
            PanicOrFailDesc {
                label: "held".to_owned(),
                delay_ms: 0,
                fail: false,
                panic: false,
            },
        );
        while slow_compiler.started.load(Ordering::SeqCst) == 0 {
            thread::yield_now();
        }
        slow_queue.enqueue(
            PipelineKey::from_u64(101),
            PanicOrFailDesc {
                label: "cancelled_1".to_owned(),
                delay_ms: 0,
                fail: false,
                panic: false,
            },
        );
        slow_queue.enqueue(
            PipelineKey::from_u64(102),
            PanicOrFailDesc {
                label: "cancelled_2".to_owned(),
                delay_ms: 0,
                fail: false,
                panic: false,
            },
        );

        let timeout_report = slow_queue.drain_with_timeout(Duration::from_millis(20));
        assert!(timeout_report.timed_out);
        assert!(slow_queue.is_cancelled());
        assert_eq!(timeout_report.cancelled, 2);
        slow_compiler.release();
        slow_queue.shutdown();
    }

    #[test]
    fn bounded_prewarm_queue_achieves_100_percent_warm_pso_cache_hit_rate() {
        let mut cache = crate::pso_cache::PsoCache::<String>::new(16).expect("cache");
        let pso_keys: Vec<PsoKey> = (1..=8u64)
            .map(|i| PsoKey {
                vs_hash: i * 17,
                fs_hash: i * 31,
                cull_mode: CullMode::Back,
                depth_test: true,
                depth_write: true,
                blend_mode: BlendMode::Opaque,
                color_format: 44,
                depth_format: 126,
            })
            .collect();
        let mut by_pipe_key = HashMap::new();
        let compiler = Arc::new(PanicOrFailCompiler::immediate());
        let queue = PsoPrewarmQueue::with_default_config(Arc::clone(&compiler));

        for (idx, pso_key) in pso_keys.iter().enumerate() {
            let pk = PipelineKey::from_pso_key(pso_key);
            by_pipe_key.insert(pk, *pso_key);
            queue.enqueue(
                pk,
                PanicOrFailDesc {
                    label: format!("pso_{idx}"),
                    delay_ms: 0,
                    fail: false,
                    panic: false,
                },
            );
        }
        let report = queue.drain();
        assert_eq!(report.compiled_ok, 8);
        assert_eq!(report.failed, 0);

        for (pk, compiled) in queue.take_compiled_ok() {
            let pso_key = by_pipe_key[&pk];
            assert!(cache.insert_prewarmed(pso_key, compiled, |_, _| {}));
        }
        for (idx, pso_key) in pso_keys.iter().enumerate() {
            assert_eq!(cache.get_cloned(pso_key), Some(format!("pso_{idx}")));
        }
        let cache_stats = cache.stats();
        assert_eq!(cache_stats.hits, 8);
        assert_eq!(cache_stats.misses, 0);
        assert!((cache_stats.hit_ratio() - 1.0).abs() < 1e-12);
    }
}
