//! Local machine-only, atomic, SHA-256-verified on-disk SPIR-V shader cache (`ALSC`).
//!
//! Never downloads or shares precompiled shaders over the network. Cache entries are
//! keyed by SHA-256 over the RDNA2 machine words, stage, wave target, binding & input
//! layout, compiler version, and live GPU vendor/device/driver identifiers.

use crate::ir::{BindingDesc, BindingKind, IrType, ShaderStage, StageInputAttr};
use crate::passes::WaveTarget;
use crate::spirv::{
    compile_rdna2_to_spirv_with_inputs, compile_rdna2_to_spirv_with_vs_stride, validate_spirv,
    SpirvValidationReport,
};
use al_core::{
    sha256, sha256_hex, AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue,
};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Four-byte file magic identifying AnotherLayer local SPIR-V cache entries.
pub const SHADER_CACHE_MAGIC: [u8; 4] = *b"ALSC";
/// Binary cache format version (`v2`: LZ-compressed payload + CRC32 + SHA-256 verification).
pub const SHADER_CACHE_VERSION: u32 = 2;
/// Payload codec tag: uncompressed raw SPIR-V bytes.
pub const ALSC_CODEC_RAW: u32 = 0;
/// Payload codec tag: pure-`std` LZ77 byte-token compression (`ALZ1`).
pub const ALSC_CODEC_LZ: u32 = 1;
/// Default compiler version tag included in the cache key hash.
pub const DEFAULT_COMPILER_VERSION: &str = concat!(
    "al-shader-",
    env!("CARGO_PKG_VERSION"),
    "-m14.241-rdna2-mubuf-offen-exp-compr"
);

const HEADER_BYTES: usize = 4 + 4 + 32 + 4 + 8 + 4 + 4 + 4 + 4 + 4; // 72 bytes
const TRAILER_BYTES: usize = 32; // trailing SHA-256 over [0..len-32]

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Inputs hashed to form a deterministic, driver- and layout-scoped shader cache key.
#[derive(Debug, Clone)]
pub struct ShaderCacheKeyInput<'a> {
    pub rdna2_words: &'a [u32],
    pub stage: ShaderStage,
    pub wave_target: WaveTarget,
    pub workgroup_size: [u32; 3],
    pub bindings: &'a [BindingDesc],
    pub stage_inputs: &'a [StageInputAttr],
    pub compiler_version: &'a str,
    pub device_vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
}

/// Inputs hashed to form a deterministic, driver- and source-byte-scoped shader cache key
/// for non-RDNA2 shader payloads (such as DXBC containers).
#[derive(Debug, Clone)]
pub struct ShaderCacheBytesKeyInput<'a> {
    pub source_tag: &'a str,
    pub source_bytes: &'a [u8],
    pub wave_target: WaveTarget,
    pub compiler_version: &'a str,
    pub device_vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
}

/// Cumulative counters tracked by [`LocalShaderCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShaderCacheStats {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub corrupt_evictions: u64,
    pub compile_time_saved_us: u64,
    pub last_compile_us: u64,
    pub last_load_us: u64,
    pub disk_bytes_saved: u64,
}

/// Cache lookup outcome returned by [`LocalShaderCache::load_or_compile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedShaderArtifact {
    pub cache_hit: bool,
    pub evicted_corrupt: bool,
    pub key_hex: String,
    pub entry_path: PathBuf,
    pub rdna2_instruction_count: usize,
    pub spirv_words: Vec<u32>,
    pub spirv_sha256_hex: String,
    pub validation: SpirvValidationReport,
    pub elapsed_us: u64,
    pub baseline_compile_us: u64,
    pub raw_spirv_bytes: usize,
    pub compressed_payload_bytes: usize,
    pub on_disk_bytes: usize,
    pub compression_codec: u32,
    pub crc32_u32: u32,
}

/// Thread-safe, atomic, machine-local on-disk SPIR-V shader cache.
pub struct LocalShaderCache {
    cache_dir: PathBuf,
    stats: Mutex<ShaderCacheStats>,
    write_lock: Mutex<()>,
}

/// Maximum on-disk `ALSC` cache entry size accepted before loading into memory (64 MiB).
pub const MAX_ALSC_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum decompressed `ALZ1` / `ALSC` SPIR-V payload size accepted (64 MiB).
pub const MAX_ALZ1_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;

impl LocalShaderCache {
    /// Opens or creates a local on-disk shader cache rooted at `cache_dir`.
    pub fn new(cache_dir: impl AsRef<Path>) -> Result<Self, AlError> {
        let dir = cache_dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir).map_err(|err| {
            AlError::new(
                ErrorKind::Io,
                "shader::cache",
                format!("failed to create shader cache dir {}: {err}", dir.display()),
            )
        })?;
        Ok(Self {
            cache_dir: dir,
            stats: Mutex::new(ShaderCacheStats::default()),
            write_lock: Mutex::new(()),
        })
    }

    /// Returns the root cache directory on disk.
    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Returns a snapshot of cache hits, misses, corrupt evictions, and compile time saved.
    #[must_use]
    pub fn stats(&self) -> ShaderCacheStats {
        *self
            .stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Computes the deterministic SHA-256 key digest and lowercase hex string for `input`.
    #[must_use]
    pub fn compute_key(input: &ShaderCacheKeyInput<'_>) -> ([u8; 32], String) {
        let mut buf = Vec::with_capacity(256 + input.rdna2_words.len() * 4);
        // Older RDNA2 entries can contain duplicate SPIR-V merge targets.
        buf.extend_from_slice(b"ALSC-KEY-V7");

        buf.extend_from_slice(&(input.rdna2_words.len() as u32).to_le_bytes());
        for &w in input.rdna2_words {
            buf.extend_from_slice(&w.to_le_bytes());
        }

        buf.push(stage_tag(input.stage));
        buf.push(match input.wave_target {
            WaveTarget::Wave32 => 32,
            WaveTarget::Wave64 => 64,
        });
        for &dim in &input.workgroup_size {
            buf.extend_from_slice(&dim.to_le_bytes());
        }

        buf.extend_from_slice(&(input.bindings.len() as u32).to_le_bytes());
        for b in input.bindings {
            buf.extend_from_slice(&b.set.to_le_bytes());
            buf.extend_from_slice(&b.binding.to_le_bytes());
            encode_binding_kind(&mut buf, b.kind);
            buf.extend_from_slice(&(b.name.len() as u32).to_le_bytes());
            buf.extend_from_slice(b.name.as_bytes());
        }

        buf.extend_from_slice(&(input.stage_inputs.len() as u32).to_le_bytes());
        for attr in input.stage_inputs {
            buf.extend_from_slice(&attr.location.to_le_bytes());
            buf.push(ir_type_tag(attr.ty));
            buf.push(attr.base_vgpr);
        }

        buf.extend_from_slice(&(input.compiler_version.len() as u32).to_le_bytes());
        buf.extend_from_slice(input.compiler_version.as_bytes());
        buf.extend_from_slice(&input.device_vendor_id.to_le_bytes());
        buf.extend_from_slice(&input.device_id.to_le_bytes());
        buf.extend_from_slice(&input.driver_version.to_le_bytes());

        let digest = sha256(&buf);
        let hex = sha256_hex(&buf);
        (digest, hex)
    }

    /// Computes the deterministic SHA-256 key digest and lowercase hex string for a raw
    /// source-byte payload (such as a DXBC/DXIL shader container).
    #[must_use]
    pub fn compute_bytes_key(input: &ShaderCacheBytesKeyInput<'_>) -> ([u8; 32], String) {
        let mut buf = Vec::with_capacity(64 + input.source_tag.len() + input.source_bytes.len());
        buf.extend_from_slice(b"ALSC-BYTES-V1");
        buf.extend_from_slice(&(input.source_tag.len() as u32).to_le_bytes());
        buf.extend_from_slice(input.source_tag.as_bytes());
        buf.extend_from_slice(&(input.source_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(input.source_bytes);
        buf.push(match input.wave_target {
            WaveTarget::Wave32 => 32,
            WaveTarget::Wave64 => 64,
        });
        buf.extend_from_slice(&(input.compiler_version.len() as u32).to_le_bytes());
        buf.extend_from_slice(input.compiler_version.as_bytes());
        buf.extend_from_slice(&input.device_vendor_id.to_le_bytes());
        buf.extend_from_slice(&input.device_id.to_le_bytes());
        buf.extend_from_slice(&input.driver_version.to_le_bytes());

        let digest = sha256(&buf);
        let hex = sha256_hex(&buf);
        (digest, hex)
    }

    /// Returns the filesystem path for a cache entry key.
    #[must_use]
    pub fn entry_path(&self, key_hex: &str) -> PathBuf {
        self.cache_dir.join(format!("{key_hex}.alsc"))
    }

    /// Looks up a compiled SPIR-V binary on disk by key, verifying SHA-256 integrity
    /// and structural SPIR-V validity. On miss or corruption, compiles from RDNA2 and
    /// writes the new entry atomically via write-temp-then-rename.
    pub fn load_or_compile(
        &self,
        shader_name: &str,
        key_input: &ShaderCacheKeyInput<'_>,
        recorder: Option<&FlightRecorder>,
    ) -> Result<CachedShaderArtifact, AlError> {
        self.load_or_compile_with_vs_stride(shader_name, key_input, None, recorder)
    }

    /// Loads a cached SPIR-V shader or compiles it with an optional runtime vertex-buffer-0
    /// byte stride override. Callers passing `Some(stride)` should include the stride in
    /// `key_input.compiler_version` so cache keys stay unique per stride.
    pub fn load_or_compile_with_vs_stride(
        &self,
        shader_name: &str,
        key_input: &ShaderCacheKeyInput<'_>,
        vs_vertex_stride_bytes: Option<u32>,
        recorder: Option<&FlightRecorder>,
    ) -> Result<CachedShaderArtifact, AlError> {
        let (key_digest, key_hex) = Self::compute_key(key_input);
        self.load_or_compile_with(shader_name, key_digest, key_hex, recorder, || {
            let compiled = if key_input.stage_inputs.is_empty() {
                compile_rdna2_to_spirv_with_vs_stride(
                    shader_name,
                    key_input.stage,
                    key_input.workgroup_size,
                    key_input.bindings.to_vec(),
                    vs_vertex_stride_bytes,
                    key_input.rdna2_words,
                    key_input.wave_target,
                    recorder,
                )?
            } else {
                compile_rdna2_to_spirv_with_inputs(
                    shader_name,
                    key_input.stage,
                    key_input.workgroup_size,
                    key_input.bindings.to_vec(),
                    key_input.stage_inputs,
                    key_input.rdna2_words,
                    key_input.wave_target,
                    recorder,
                )?
            };
            Ok((
                compiled.rdna2_instruction_count,
                compiled.spirv.words,
                compiled.spirv.validation,
            ))
        })
    }

    /// Looks up or compiles any custom-keyed shader payload (e.g., DXBC -> SPIR-V 1.5)
    /// inside the same `ALSC v2` LZ77 + CRC32 + SHA-256 atomic disk cache.
    pub fn load_or_compile_bytes<F>(
        &self,
        shader_name: &str,
        key_input: &ShaderCacheBytesKeyInput<'_>,
        recorder: Option<&FlightRecorder>,
        compile_fn: F,
    ) -> Result<CachedShaderArtifact, AlError>
    where
        F: FnOnce() -> Result<(usize, Vec<u32>, SpirvValidationReport), AlError>,
    {
        let (key_digest, key_hex) = Self::compute_bytes_key(key_input);
        self.load_or_compile_with(shader_name, key_digest, key_hex, recorder, compile_fn)
    }

    fn load_or_compile_with<F>(
        &self,
        shader_name: &str,
        key_digest: [u8; 32],
        key_hex: String,
        recorder: Option<&FlightRecorder>,
        compile_fn: F,
    ) -> Result<CachedShaderArtifact, AlError>
    where
        F: FnOnce() -> Result<(usize, Vec<u32>, SpirvValidationReport), AlError>,
    {
        let entry_path = self.entry_path(&key_hex);
        let mut evicted_corrupt = false;

        let load_start = Instant::now();
        if entry_path.exists() {
            match Self::read_verified_entry(&entry_path, &key_digest) {
                Ok(entry) => {
                    let load_us = load_start.elapsed().as_micros().max(1) as u64;
                    let saved_us = entry.compile_us.saturating_sub(load_us);
                    let spirv_sha256_hex = sha256_words_hex(&entry.spirv_words);

                    let stats_snap = {
                        let mut st = self
                            .stats
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        st.cache_hits += 1;
                        st.last_load_us = load_us;
                        st.compile_time_saved_us =
                            st.compile_time_saved_us.saturating_add(saved_us);
                        st.disk_bytes_saved = st.disk_bytes_saved.saturating_add(
                            entry
                                .raw_spirv_bytes
                                .saturating_sub(entry.compressed_payload_bytes)
                                as u64,
                        );
                        *st
                    };

                    if let Some(rec) = recorder {
                        rec.record_pso_activity(0, 1, 0);
                        let mut fields = BTreeMap::new();
                        fields.insert(
                            "shader".to_owned(),
                            TelemetryValue::Str(shader_name.to_owned()),
                        );
                        fields.insert(
                            "key_sha256".to_owned(),
                            TelemetryValue::Str(key_hex.clone()),
                        );
                        fields.insert(
                            "spirv_sha256".to_owned(),
                            TelemetryValue::Str(spirv_sha256_hex.clone()),
                        );
                        fields.insert(
                            "cache_hits".to_owned(),
                            TelemetryValue::U64(stats_snap.cache_hits),
                        );
                        fields.insert(
                            "cache_misses".to_owned(),
                            TelemetryValue::U64(stats_snap.cache_misses),
                        );
                        fields.insert(
                            "corrupt_evictions".to_owned(),
                            TelemetryValue::U64(stats_snap.corrupt_evictions),
                        );
                        fields.insert(
                            "compile_time_saved_us".to_owned(),
                            TelemetryValue::U64(stats_snap.compile_time_saved_us),
                        );
                        fields.insert(
                            "raw_spirv_bytes".to_owned(),
                            TelemetryValue::U64(entry.raw_spirv_bytes as u64),
                        );
                        fields.insert(
                            "on_disk_bytes".to_owned(),
                            TelemetryValue::U64(entry.on_disk_bytes as u64),
                        );
                        fields.insert(
                            "crc32".to_owned(),
                            TelemetryValue::U64(u64::from(entry.uncompressed_crc32)),
                        );
                        fields.insert("load_us".to_owned(), TelemetryValue::U64(load_us));
                        rec.emit_event(
                            SubsystemDomain::Rhi,
                            "shader.cache_hit",
                            Some(load_us),
                            format!(
                                "LocalShaderCache HIT `{shader_name}` key={}... load={} us saved={} us ({}->{})",
                                &key_hex[..12],
                                load_us,
                                saved_us,
                                entry.raw_spirv_bytes,
                                entry.on_disk_bytes
                            ),
                            fields,
                        );
                    }

                    return Ok(CachedShaderArtifact {
                        cache_hit: true,
                        evicted_corrupt: false,
                        key_hex,
                        entry_path,
                        rdna2_instruction_count: entry.rdna2_insn_count,
                        spirv_words: entry.spirv_words,
                        spirv_sha256_hex,
                        validation: entry.validation,
                        elapsed_us: load_us,
                        baseline_compile_us: entry.compile_us,
                        raw_spirv_bytes: entry.raw_spirv_bytes,
                        compressed_payload_bytes: entry.compressed_payload_bytes,
                        on_disk_bytes: entry.on_disk_bytes,
                        compression_codec: entry.compression_codec,
                        crc32_u32: entry.uncompressed_crc32,
                    });
                }
                Err(reason) if reason.starts_with("read error:") => {
                    // Transient OS sharing/permission read failure (e.g., concurrent rename or scanner)
                    // should trigger a local compile without evicting a potentially valid entry.
                }
                Err(reason) => {
                    // Auto-discard corrupt / truncated / mismatched-driver cache entries safely.
                    let _ = fs::remove_file(&entry_path);
                    evicted_corrupt = true;
                    let stats_snap = {
                        let mut st = self
                            .stats
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        st.corrupt_evictions += 1;
                        *st
                    };
                    if let Some(rec) = recorder {
                        let mut fields = BTreeMap::new();
                        fields.insert(
                            "shader".to_owned(),
                            TelemetryValue::Str(shader_name.to_owned()),
                        );
                        fields.insert(
                            "key_sha256".to_owned(),
                            TelemetryValue::Str(key_hex.clone()),
                        );
                        fields.insert("reason".to_owned(), TelemetryValue::Str(reason.clone()));
                        fields.insert(
                            "corrupt_evictions".to_owned(),
                            TelemetryValue::U64(stats_snap.corrupt_evictions),
                        );
                        rec.emit_event(
                            SubsystemDomain::Rhi,
                            "shader.cache_corrupt_eviction",
                            None,
                            format!(
                                "LocalShaderCache auto-evicted corrupt entry `{shader_name}` ({reason})"
                            ),
                            fields,
                        );
                    }
                }
            }
        }

        // Cold compile on cache miss (or after corrupt eviction) outside the write lock
        // so parallel worker threads compile shaders concurrently.
        let compile_start = Instant::now();
        let (insn_count, spirv_words, validation) = compile_fn()?;
        let compile_us = compile_start.elapsed().as_micros().max(1) as u64;

        let (written, cache_write_err) = {
            let _write_guard = self
                .write_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // Another worker thread may have finished compiling and persisting this exact key
            // while we were compiling; reuse its verified disk entry without racing rename.
            if !evicted_corrupt && entry_path.exists() {
                if let Ok(existing) = Self::read_verified_entry(&entry_path, &key_digest) {
                    (
                        WrittenAlscMeta {
                            raw_spirv_bytes: existing.raw_spirv_bytes,
                            compressed_payload_bytes: existing.compressed_payload_bytes,
                            on_disk_bytes: existing.on_disk_bytes,
                            compression_codec: existing.compression_codec,
                            uncompressed_crc32: existing.uncompressed_crc32,
                        },
                        None,
                    )
                } else {
                    Self::persist_or_fallback_meta(
                        &self.cache_dir,
                        &entry_path,
                        &key_hex,
                        &key_digest,
                        insn_count as u32,
                        compile_us,
                        &spirv_words,
                    )
                }
            } else {
                Self::persist_or_fallback_meta(
                    &self.cache_dir,
                    &entry_path,
                    &key_hex,
                    &key_digest,
                    insn_count as u32,
                    compile_us,
                    &spirv_words,
                )
            }
        };

        if let (Some(err_msg), Some(rec)) = (cache_write_err, recorder) {
            let mut fields = BTreeMap::new();
            fields.insert(
                "shader".to_owned(),
                TelemetryValue::Str(shader_name.to_owned()),
            );
            fields.insert(
                "key_sha256".to_owned(),
                TelemetryValue::Str(key_hex.clone()),
            );
            fields.insert("reason".to_owned(), TelemetryValue::Str(err_msg.clone()));
            rec.emit_event(
                SubsystemDomain::Rhi,
                "shader.cache_write_skipped",
                None,
                format!(
                    "LocalShaderCache skipped disk write for `{shader_name}` ({err_msg}); keeping in-memory SPIR-V"
                ),
                fields,
            );
        }

        let spirv_sha256_hex = sha256_words_hex(&spirv_words);
        let stats_snap = {
            let mut st = self
                .stats
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.cache_misses += 1;
            st.last_compile_us = compile_us;
            if written.on_disk_bytes > 0 {
                st.disk_bytes_saved = st.disk_bytes_saved.saturating_add(
                    written
                        .raw_spirv_bytes
                        .saturating_sub(written.compressed_payload_bytes)
                        as u64,
                );
            }
            *st
        };

        if let Some(rec) = recorder {
            let mut fields = BTreeMap::new();
            fields.insert(
                "shader".to_owned(),
                TelemetryValue::Str(shader_name.to_owned()),
            );
            fields.insert(
                "key_sha256".to_owned(),
                TelemetryValue::Str(key_hex.clone()),
            );
            fields.insert(
                "spirv_sha256".to_owned(),
                TelemetryValue::Str(spirv_sha256_hex.clone()),
            );
            fields.insert(
                "evicted_corrupt".to_owned(),
                TelemetryValue::Bool(evicted_corrupt),
            );
            fields.insert(
                "cache_hits".to_owned(),
                TelemetryValue::U64(stats_snap.cache_hits),
            );
            fields.insert(
                "cache_misses".to_owned(),
                TelemetryValue::U64(stats_snap.cache_misses),
            );
            fields.insert(
                "corrupt_evictions".to_owned(),
                TelemetryValue::U64(stats_snap.corrupt_evictions),
            );
            fields.insert(
                "compile_time_saved_us".to_owned(),
                TelemetryValue::U64(stats_snap.compile_time_saved_us),
            );
            fields.insert(
                "raw_spirv_bytes".to_owned(),
                TelemetryValue::U64(written.raw_spirv_bytes as u64),
            );
            fields.insert(
                "on_disk_bytes".to_owned(),
                TelemetryValue::U64(written.on_disk_bytes as u64),
            );
            fields.insert("compile_us".to_owned(), TelemetryValue::U64(compile_us));
            rec.emit_event(
                SubsystemDomain::Rhi,
                "shader.cache_miss",
                Some(compile_us),
                format!(
                    "LocalShaderCache MISS `{shader_name}` key={}... compiled in {} us (evicted_corrupt={evicted_corrupt}, {}->{} B)",
                    &key_hex[..12],
                    compile_us,
                    written.raw_spirv_bytes,
                    written.on_disk_bytes
                ),
                fields,
            );
        }

        Ok(CachedShaderArtifact {
            cache_hit: false,
            evicted_corrupt,
            key_hex,
            entry_path,
            rdna2_instruction_count: insn_count,
            spirv_words,
            spirv_sha256_hex,
            validation,
            elapsed_us: compile_us,
            baseline_compile_us: compile_us,
            raw_spirv_bytes: written.raw_spirv_bytes,
            compressed_payload_bytes: written.compressed_payload_bytes,
            on_disk_bytes: written.on_disk_bytes,
            compression_codec: written.compression_codec,
            crc32_u32: written.uncompressed_crc32,
        })
    }

    /// Encodes a SPIR-V module into an `ALSC` v2 binary payload (header + raw/LZ77 payload +
    /// CRC32 + trailing SHA-256) in memory.
    #[must_use]
    pub fn encode_alsc_entry_bytes(
        key_digest: &[u8; 32],
        rdna2_insn_count: u32,
        compile_us: u64,
        spirv_words: &[u32],
    ) -> Vec<u8> {
        Self::encode_entry_payload(key_digest, rdna2_insn_count, compile_us, spirv_words).1
    }

    /// Verifies and decodes an in-memory `ALSC` v2 binary payload against `expected_key`,
    /// enforcing file/decompressed size caps, SHA-256 integrity, dual CRC32 checks, LZ77 bounds,
    /// and structural SPIR-V validation.
    pub fn decode_verified_alsc_bytes(
        bytes: &[u8],
        expected_key: &[u8; 32],
    ) -> Result<DecodedAlscEntry, String> {
        let entry = Self::parse_verified_entry_bytes(bytes, expected_key)?;
        Ok(DecodedAlscEntry {
            rdna2_insn_count: entry.rdna2_insn_count,
            compile_us: entry.compile_us,
            spirv_words: entry.spirv_words,
            validation: entry.validation,
            raw_spirv_bytes: entry.raw_spirv_bytes,
            compressed_payload_bytes: entry.compressed_payload_bytes,
            on_disk_bytes: entry.on_disk_bytes,
            compression_codec: entry.compression_codec,
            uncompressed_crc32: entry.uncompressed_crc32,
        })
    }

    fn read_verified_entry(
        entry_path: &Path,
        expected_key: &[u8; 32],
    ) -> Result<VerifiedAlscEntry, String> {
        let meta = fs::metadata(entry_path).map_err(|e| format!("metadata error: {e}"))?;
        if !meta.is_file() {
            return Err("read error: cache entry path is not a regular file".to_owned());
        }
        if meta.len() > MAX_ALSC_FILE_BYTES {
            return Err(format!(
                "cache entry size {} exceeds {} byte safety cap",
                meta.len(),
                MAX_ALSC_FILE_BYTES
            ));
        }
        // Bounded read prevents TOCTOU growth past MAX_ALSC_FILE_BYTES between metadata and read.
        let file = fs::File::open(entry_path).map_err(|e| format!("read error: {e}"))?;
        let mut bytes = Vec::with_capacity((meta.len() as usize).min(1024 * 1024));
        file.take(MAX_ALSC_FILE_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("read error: {e}"))?;
        Self::parse_verified_entry_bytes(&bytes, expected_key)
    }

    fn parse_verified_entry_bytes(
        bytes: &[u8],
        expected_key: &[u8; 32],
    ) -> Result<VerifiedAlscEntry, String> {
        if bytes.len() as u64 > MAX_ALSC_FILE_BYTES {
            return Err(format!(
                "cache entry size {} exceeds {} byte safety cap",
                bytes.len(),
                MAX_ALSC_FILE_BYTES
            ));
        }
        if bytes.len() < HEADER_BYTES + TRAILER_BYTES + 1 {
            return Err(format!("truncated cache entry ({} bytes)", bytes.len()));
        }
        if bytes[0..4] != SHADER_CACHE_MAGIC {
            return Err("invalid ALSC magic".to_owned());
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != SHADER_CACHE_VERSION {
            return Err(format!("unsupported cache format version {version}"));
        }
        if &bytes[8..40] != expected_key {
            return Err("cache key digest mismatch".to_owned());
        }
        let rdna2_insn_count =
            u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]) as usize;
        let compile_us = u64::from_le_bytes([
            bytes[44], bytes[45], bytes[46], bytes[47], bytes[48], bytes[49], bytes[50], bytes[51],
        ]);
        let word_count = u32::from_le_bytes([bytes[52], bytes[53], bytes[54], bytes[55]]) as usize;
        let stored_len = u32::from_le_bytes([bytes[56], bytes[57], bytes[58], bytes[59]]) as usize;
        let compression_codec = u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]);
        let uncompressed_crc32 = u32::from_le_bytes([bytes[64], bytes[65], bytes[66], bytes[67]]);
        let payload_crc32 = u32::from_le_bytes([bytes[68], bytes[69], bytes[70], bytes[71]]);

        let raw_spirv_bytes = word_count
            .checked_mul(4)
            .ok_or_else(|| "cache word_count overflow".to_owned())?;
        if raw_spirv_bytes < 20 {
            return Err("cached SPIR-V header shorter than 5 words".to_owned());
        }
        if raw_spirv_bytes > MAX_ALZ1_DECOMPRESSED_BYTES {
            return Err(format!(
                "cached SPIR-V size {raw_spirv_bytes} exceeds {MAX_ALZ1_DECOMPRESSED_BYTES} byte safety cap"
            ));
        }

        let expected_len = HEADER_BYTES
            .checked_add(stored_len)
            .and_then(|v| v.checked_add(TRAILER_BYTES))
            .ok_or_else(|| "cache payload size overflow".to_owned())?;
        if bytes.len() != expected_len {
            return Err(format!(
                "length mismatch: got {} bytes, expected {expected_len}",
                bytes.len()
            ));
        }

        let payload_end = bytes.len() - TRAILER_BYTES;
        let expected_digest = sha256(&bytes[..payload_end]);
        if bytes[payload_end..] != expected_digest {
            return Err("SHA-256 integrity checksum mismatch".to_owned());
        }

        let stored_payload = &bytes[HEADER_BYTES..payload_end];
        if crc32_ieee(stored_payload) != payload_crc32 {
            return Err("compressed payload CRC32 mismatch".to_owned());
        }

        let raw_bytes = match compression_codec {
            ALSC_CODEC_RAW => {
                if stored_payload.len() != raw_spirv_bytes {
                    return Err("raw payload length mismatch".to_owned());
                }
                stored_payload.to_vec()
            }
            ALSC_CODEC_LZ => {
                let transposed = decompress_lz_bytes(stored_payload, raw_spirv_bytes)?;
                untranspose_u32_lanes(&transposed)
            }
            other => return Err(format!("unsupported ALSC codec tag {other}")),
        };

        if crc32_ieee(&raw_bytes) != uncompressed_crc32 {
            return Err("uncompressed SPIR-V CRC32 mismatch".to_owned());
        }

        let mut words = Vec::with_capacity(word_count);
        for chunk in raw_bytes.chunks_exact(4) {
            words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let validation =
            validate_spirv(&words).map_err(|e| format!("cached SPIR-V failed validation: {e}"))?;
        Ok(VerifiedAlscEntry {
            rdna2_insn_count,
            compile_us,
            spirv_words: words,
            validation,
            raw_spirv_bytes,
            compressed_payload_bytes: stored_len,
            on_disk_bytes: bytes.len(),
            compression_codec,
            uncompressed_crc32,
        })
    }

    fn encode_entry_payload(
        key_digest: &[u8; 32],
        rdna2_insn_count: u32,
        compile_us: u64,
        spirv_words: &[u32],
    ) -> (WrittenAlscMeta, Vec<u8>) {
        let mut raw_bytes = Vec::with_capacity(spirv_words.len() * 4);
        for &w in spirv_words {
            raw_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let uncompressed_crc32 = crc32_ieee(&raw_bytes);
        let transposed = transpose_u32_lanes(&raw_bytes);
        let compressed = compress_lz_bytes(&transposed);
        let (codec, stored_payload): (u32, &[u8]) = if compressed.len() < raw_bytes.len() {
            (ALSC_CODEC_LZ, &compressed)
        } else {
            (ALSC_CODEC_RAW, &raw_bytes)
        };
        let payload_crc32 = crc32_ieee(stored_payload);

        let mut payload = Vec::with_capacity(HEADER_BYTES + stored_payload.len() + TRAILER_BYTES);
        payload.extend_from_slice(&SHADER_CACHE_MAGIC);
        payload.extend_from_slice(&SHADER_CACHE_VERSION.to_le_bytes());
        payload.extend_from_slice(key_digest);
        payload.extend_from_slice(&rdna2_insn_count.to_le_bytes());
        payload.extend_from_slice(&compile_us.to_le_bytes());
        payload.extend_from_slice(&(spirv_words.len() as u32).to_le_bytes());
        payload.extend_from_slice(&(stored_payload.len() as u32).to_le_bytes());
        payload.extend_from_slice(&codec.to_le_bytes());
        payload.extend_from_slice(&uncompressed_crc32.to_le_bytes());
        payload.extend_from_slice(&payload_crc32.to_le_bytes());
        payload.extend_from_slice(stored_payload);
        let digest = sha256(&payload);
        payload.extend_from_slice(&digest);

        let meta = WrittenAlscMeta {
            raw_spirv_bytes: raw_bytes.len(),
            compressed_payload_bytes: stored_payload.len(),
            on_disk_bytes: payload.len(),
            compression_codec: codec,
            uncompressed_crc32,
        };
        (meta, payload)
    }

    /// Persists an `ALSC` entry to disk, falling back to in-memory metadata if disk persistence
    /// is blocked by transient OS file locking or read-only storage so valid shaders are never lost.
    fn persist_or_fallback_meta(
        cache_dir: &Path,
        final_path: &Path,
        key_hex: &str,
        key_digest: &[u8; 32],
        rdna2_insn_count: u32,
        compile_us: u64,
        spirv_words: &[u32],
    ) -> (WrittenAlscMeta, Option<String>) {
        let (mut meta, payload) =
            Self::encode_entry_payload(key_digest, rdna2_insn_count, compile_us, spirv_words);
        match Self::write_encoded_atomic(cache_dir, final_path, key_hex, key_digest, &payload) {
            Ok(()) => (meta, None),
            Err(err) => {
                meta.on_disk_bytes = 0;
                (meta, Some(err.to_string()))
            }
        }
    }

    fn write_encoded_atomic(
        cache_dir: &Path,
        final_path: &Path,
        key_hex: &str,
        key_digest: &[u8; 32],
        payload: &[u8],
    ) -> Result<(), AlError> {
        fs::create_dir_all(cache_dir).map_err(|err| {
            AlError::new(
                ErrorKind::Io,
                "shader::cache",
                format!("failed to ensure cache dir: {err}"),
            )
        })?;

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp_path = cache_dir.join(format!("{key_hex}.alsc.tmp.{pid}.{seq}"));

        let write_res = (|| -> std::io::Result<()> {
            let mut f = fs::File::create(&tmp_path)?;
            f.write_all(payload)?;
            f.flush()?;
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(AlError::new(
                ErrorKind::Io,
                "shader::cache",
                format!(
                    "failed writing temp cache file {}: {err}",
                    tmp_path.display()
                ),
            ));
        }

        let mut last_err = None;
        for attempt in 0..4 {
            match fs::rename(&tmp_path, final_path) {
                Ok(()) => {
                    last_err = None;
                    break;
                }
                Err(err) => {
                    // Another process may have completed writing the identical verified entry,
                    // or a scanner/reader on Windows briefly held the destination file handle.
                    if Self::read_verified_entry(final_path, key_digest).is_ok() {
                        let _ = fs::remove_file(&tmp_path);
                        return Ok(());
                    }
                    last_err = Some(err);
                    if attempt < 3 {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                }
            }
        }
        if let Some(err) = last_err {
            let _ = fs::remove_file(&tmp_path);
            return Err(AlError::new(
                ErrorKind::Io,
                "shader::cache",
                format!(
                    "failed atomic rename {} -> {}: {err}",
                    tmp_path.display(),
                    final_path.display()
                ),
            ));
        }

        Ok(())
    }
}

/// Verified in-memory representation of a decoded `ALSC` v2 binary cache entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedAlscEntry {
    pub rdna2_insn_count: usize,
    pub compile_us: u64,
    pub spirv_words: Vec<u32>,
    pub validation: SpirvValidationReport,
    pub raw_spirv_bytes: usize,
    pub compressed_payload_bytes: usize,
    pub on_disk_bytes: usize,
    pub compression_codec: u32,
    pub uncompressed_crc32: u32,
}

struct VerifiedAlscEntry {
    rdna2_insn_count: usize,
    compile_us: u64,
    spirv_words: Vec<u32>,
    validation: SpirvValidationReport,
    raw_spirv_bytes: usize,
    compressed_payload_bytes: usize,
    on_disk_bytes: usize,
    compression_codec: u32,
    uncompressed_crc32: u32,
}

struct WrittenAlscMeta {
    raw_spirv_bytes: usize,
    compressed_payload_bytes: usize,
    on_disk_bytes: usize,
    compression_codec: u32,
    uncompressed_crc32: u32,
}

/// Computes the standard IEEE 802.3 CRC-32 checksum over `data`.
#[must_use]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Reorders 4-byte aligned SPIR-V words into 4 byte-lanes `[b0...][b1...][b2...][b3...]`
/// so common zero/opcode high bytes coalesce into long runs for LZ compression.
fn transpose_u32_lanes(raw: &[u8]) -> Vec<u8> {
    let words = raw.len() / 4;
    let mut out = vec![0u8; raw.len()];
    for (i, chunk) in raw.chunks_exact(4).enumerate() {
        out[i] = chunk[0];
        out[words + i] = chunk[1];
        out[2 * words + i] = chunk[2];
        out[3 * words + i] = chunk[3];
    }
    out
}

/// Inverse of [`transpose_u32_lanes`].
fn untranspose_u32_lanes(transposed: &[u8]) -> Vec<u8> {
    let words = transposed.len() / 4;
    let mut out = vec![0u8; transposed.len()];
    for i in 0..words {
        let base = i * 4;
        out[base] = transposed[i];
        out[base + 1] = transposed[words + i];
        out[base + 2] = transposed[2 * words + i];
        out[base + 3] = transposed[3 * words + i];
    }
    out
}

/// Compresses raw bytes using a deterministic, pure-`std` LZ77 byte-token codec (`ALZ1`).
///
/// Format:
/// - `tag` in `0x00..=0x7F`: literal run of `(tag + 1)` bytes (`1..=128`), followed by raw bytes.
/// - `tag` in `0x80..=0xFF`: back-reference match of `((tag & 0x7F) + 4)` bytes (`4..=131`)
///   followed by a `u16` little-endian backward offset (`1..=65535`).
#[must_use]
pub fn compress_lz_bytes(input: &[u8]) -> Vec<u8> {
    const HASH_BITS: usize = 12;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    const MAX_DIST: usize = 65_535;
    const MIN_MATCH: usize = 4;
    const MAX_MATCH: usize = 131;

    let mut out = Vec::with_capacity(input.len());
    let mut head = vec![u32::MAX; HASH_SIZE];
    let mut pos = 0usize;
    let mut lit_start = 0usize;

    let flush_literals = |out: &mut Vec<u8>, input: &[u8], start: usize, end: usize| {
        let mut cur = start;
        while cur < end {
            let chunk = (end - cur).min(128);
            out.push((chunk - 1) as u8);
            out.extend_from_slice(&input[cur..cur + chunk]);
            cur += chunk;
        }
    };

    while pos + MIN_MATCH <= input.len() {
        let h = ((usize::from(input[pos]) << 9)
            ^ (usize::from(input[pos + 1]) << 6)
            ^ (usize::from(input[pos + 2]) << 3)
            ^ usize::from(input[pos + 3]))
            & (HASH_SIZE - 1);
        let cand = head[h];
        head[h] = pos as u32;

        let mut best_len = 0usize;
        let mut best_off = 0usize;
        if cand != u32::MAX {
            let cand_idx = cand as usize;
            let dist = pos - cand_idx;
            if (1..=MAX_DIST).contains(&dist)
                && input[cand_idx..cand_idx + 4] == input[pos..pos + 4]
            {
                let max_len = (input.len() - pos).min(MAX_MATCH);
                let mut len = 4usize;
                while len < max_len && input[cand_idx + len] == input[pos + len] {
                    len += 1;
                }
                best_len = len;
                best_off = dist;
            }
        }

        if best_len >= MIN_MATCH {
            if lit_start < pos {
                flush_literals(&mut out, input, lit_start, pos);
            }
            out.push(0x80 | ((best_len - MIN_MATCH) as u8));
            out.extend_from_slice(&(best_off as u16).to_le_bytes());

            let end_match = pos + best_len;
            pos += 1;
            while pos < end_match && pos + MIN_MATCH <= input.len() {
                let hh = ((usize::from(input[pos]) << 9)
                    ^ (usize::from(input[pos + 1]) << 6)
                    ^ (usize::from(input[pos + 2]) << 3)
                    ^ usize::from(input[pos + 3]))
                    & (HASH_SIZE - 1);
                head[hh] = pos as u32;
                pos += 1;
            }
            pos = end_match;
            lit_start = pos;
        } else {
            pos += 1;
        }
    }

    if lit_start < input.len() {
        flush_literals(&mut out, input, lit_start, input.len());
    }
    out
}

/// Decompresses an `ALZ1` byte stream produced by [`compress_lz_bytes`], strictly validating
/// offsets, bounds, and exact `expected_len`.
pub fn decompress_lz_bytes(compressed: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if expected_len > MAX_ALZ1_DECOMPRESSED_BYTES {
        return Err(format!(
            "ALZ1 expected length {expected_len} exceeds {MAX_ALZ1_DECOMPRESSED_BYTES} byte safety cap"
        ));
    }
    // Each 3-byte match token expands to at most 131 bytes, so cap pre-allocation
    // against malformed or huge `expected_len` values.
    let initial_cap = expected_len
        .min(compressed.len().saturating_mul(44).saturating_add(128))
        .min(1024 * 1024);
    let mut out = Vec::with_capacity(initial_cap);
    let mut i = 0usize;
    while i < compressed.len() {
        let tag = compressed[i];
        i += 1;
        if tag < 0x80 {
            let lit_len = usize::from(tag) + 1;
            let lit_end = i
                .checked_add(lit_len)
                .ok_or_else(|| "ALZ1 literal offset overflow".to_owned())?;
            if lit_end > compressed.len() {
                return Err("ALZ1 truncated literal run".to_owned());
            }
            if lit_len > expected_len - out.len() {
                return Err("ALZ1 decompressed literal exceeds expected length".to_owned());
            }
            out.extend_from_slice(&compressed[i..lit_end]);
            i = lit_end;
        } else {
            let off_end = i
                .checked_add(2)
                .ok_or_else(|| "ALZ1 match offset overflow".to_owned())?;
            if off_end > compressed.len() {
                return Err("ALZ1 truncated match offset".to_owned());
            }
            let match_len = usize::from(tag & 0x7F) + 4;
            let offset = usize::from(u16::from_le_bytes([compressed[i], compressed[i + 1]]));
            i = off_end;
            if offset == 0 || offset > out.len() {
                return Err(format!(
                    "ALZ1 invalid match offset {offset} at out_len={}",
                    out.len()
                ));
            }
            if match_len > expected_len - out.len() {
                return Err("ALZ1 decompressed match exceeds expected length".to_owned());
            }
            for _ in 0..match_len {
                let b = out[out.len() - offset];
                out.push(b);
            }
        }
    }
    if out.len() != expected_len {
        return Err(format!(
            "ALZ1 decompressed length mismatch: got {} bytes, expected {expected_len}",
            out.len()
        ));
    }
    Ok(out)
}

fn sha256_words_hex(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    sha256_hex(&bytes)
}

const fn stage_tag(stage: ShaderStage) -> u8 {
    match stage {
        ShaderStage::Compute => 1,
        ShaderStage::Vertex => 2,
        ShaderStage::Hull => 3,
        ShaderStage::Domain => 4,
        ShaderStage::Geometry => 5,
        ShaderStage::Fragment => 6,
        ShaderStage::MergedVsHs => 7,
        ShaderStage::MergedVsGs => 8,
        ShaderStage::RayGeneration => 9,
        ShaderStage::Intersection => 10,
        ShaderStage::AnyHit => 11,
        ShaderStage::ClosestHit => 12,
        ShaderStage::Miss => 13,
        ShaderStage::Callable => 14,
        ShaderStage::Amplification => 15,
        ShaderStage::Mesh => 16,
    }
}

const fn ir_type_tag(ty: IrType) -> u8 {
    match ty {
        IrType::Void => 0,
        IrType::Bool => 1,
        IrType::U32 => 2,
        IrType::I32 => 3,
        IrType::F32 => 4,
        IrType::U64 => 5,
        IrType::Vec2F32 => 6,
        IrType::Vec3F32 => 7,
        IrType::Vec4F32 => 8,
        IrType::Vec4U32 => 9,
        IrType::RayQuery => 10,
    }
}

fn encode_binding_kind(buf: &mut Vec<u8>, kind: BindingKind) {
    match kind {
        BindingKind::StorageBufferF32 { readonly } => {
            buf.push(1);
            buf.push(u8::from(readonly));
        }
        BindingKind::StorageBufferU32 { readonly } => {
            buf.push(2);
            buf.push(u8::from(readonly));
        }
        BindingKind::UniformBuffer { vec4_count } => {
            buf.push(3);
            buf.extend_from_slice(&vec4_count.to_le_bytes());
        }
        BindingKind::AccelerationStructure => buf.push(4),
        BindingKind::SampledImage2d => buf.push(5),
        BindingKind::SampledImage2dArray => buf.push(6),
        BindingKind::Sampler => buf.push(7),
        BindingKind::SampledDepthImage2d => buf.push(8),
        BindingKind::BindlessStorageBufferArray { readonly } => {
            buf.push(9);
            buf.push(u8::from(readonly));
        }
        BindingKind::BindlessSamplerArray => buf.push(10),
        BindingKind::StorageImage2d => buf.push(11),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::{build_rdna2_ubo_compute_program, m4_ubo_compute_bindings};
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_temp_dir(label: &str) -> PathBuf {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "al_shader_cache_test_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn cache_cold_miss_warm_hit_and_corrupt_recovery_are_atomic_and_lossless() {
        let dir = test_temp_dir("roundtrip");
        let cache = LocalShaderCache::new(&dir).expect("cache dir created");
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "test-shader-cache",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));

        let words = build_rdna2_ubo_compute_program();
        let bindings = m4_ubo_compute_bindings();
        let key_in = ShaderCacheKeyInput {
            rdna2_words: &words,
            stage: ShaderStage::Compute,
            wave_target: WaveTarget::Wave32,
            workgroup_size: [64, 1, 1],
            bindings: &bindings,
            stage_inputs: &[],
            compiler_version: DEFAULT_COMPILER_VERSION,
            device_vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 566_000,
        };

        // 1. Cold compile (miss + atomic write)
        let cold = cache
            .load_or_compile("ubo_test", &key_in, Some(&recorder))
            .expect("cold compile succeeds");
        assert!(!cold.cache_hit);
        assert!(!cold.evicted_corrupt);
        assert!(cold.entry_path.exists());

        // 2. Warm reload (hit + SHA-256 verified)
        let warm = cache
            .load_or_compile("ubo_test", &key_in, Some(&recorder))
            .expect("warm reload succeeds");
        assert!(warm.cache_hit);
        assert!(!warm.evicted_corrupt);
        assert_eq!(warm.spirv_words, cold.spirv_words);
        assert_eq!(warm.spirv_sha256_hex, cold.spirv_sha256_hex);

        // 3. Corrupt the on-disk file and verify auto-eviction + clean recompile
        let mut raw = fs::read(&cold.entry_path).expect("read cached alsc");
        let flip_idx = raw.len() - 40;
        raw[flip_idx] ^= 0xAA;
        fs::write(&cold.entry_path, &raw).expect("corrupt cache file");

        let recovered = cache
            .load_or_compile("ubo_test", &key_in, Some(&recorder))
            .expect("corrupt entry safely recovered");
        assert!(!recovered.cache_hit);
        assert!(recovered.evicted_corrupt);
        assert_eq!(recovered.spirv_words, cold.spirv_words);
        assert_eq!(recovered.spirv_sha256_hex, cold.spirv_sha256_hex);

        // 4. Subsequent warm reload hits the healed entry cleanly
        let warm_after = cache
            .load_or_compile("ubo_test", &key_in, Some(&recorder))
            .expect("warm reload after recovery succeeds");
        assert!(warm_after.cache_hit);

        let stats = cache.stats();
        assert_eq!(stats.cache_hits, 2);
        assert_eq!(stats.cache_misses, 2);
        assert_eq!(stats.corrupt_evictions, 1);

        let snap = recorder.snapshot(32);
        assert!(snap.is_lossless());
        assert_eq!(snap.rhi.pso_cache_hits, 2);
        assert_eq!(snap.rhi.pso_cache_misses, 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_key_separates_driver_version_and_wave_target() {
        let words = build_rdna2_ubo_compute_program();
        let bindings = m4_ubo_compute_bindings();
        let base = ShaderCacheKeyInput {
            rdna2_words: &words,
            stage: ShaderStage::Compute,
            wave_target: WaveTarget::Wave32,
            workgroup_size: [64, 1, 1],
            bindings: &bindings,
            stage_inputs: &[],
            compiler_version: DEFAULT_COMPILER_VERSION,
            device_vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 100,
        };
        let mut diff_driver = base.clone();
        diff_driver.driver_version = 101;
        let mut diff_wave = base.clone();
        diff_wave.wave_target = WaveTarget::Wave64;

        let (_, k_base) = LocalShaderCache::compute_key(&base);
        let (_, k_drv) = LocalShaderCache::compute_key(&diff_driver);
        let (_, k_wave) = LocalShaderCache::compute_key(&diff_wave);
        assert_ne!(k_base, k_drv);
        assert_ne!(k_base, k_wave);
        assert_ne!(k_drv, k_wave);
    }

    #[test]
    fn alsc_v2_lz_compression_reduces_spirv_disk_size_and_roundtrips_bit_exact() {
        use crate::async_pool::build_m6_shader_pool_corpus;

        let dir = test_temp_dir("lz_corpus");
        let cache = LocalShaderCache::new(&dir).expect("cache dir created");
        let corpus = build_m6_shader_pool_corpus(WaveTarget::Wave32, 0x10DE, 0x2803, 566_000);
        assert_eq!(corpus.len(), 32);

        let mut total_raw = 0usize;
        let mut total_compressed_payload = 0usize;
        let mut total_disk = 0usize;
        let mut lz_used = 0usize;

        for req in &corpus {
            let key_in = ShaderCacheKeyInput {
                rdna2_words: &req.rdna2_words,
                stage: req.stage,
                wave_target: req.wave_target,
                workgroup_size: req.workgroup_size,
                bindings: &req.bindings,
                stage_inputs: &req.stage_inputs,
                compiler_version: DEFAULT_COMPILER_VERSION,
                device_vendor_id: 0x10DE,
                device_id: 0x2803,
                driver_version: 566_000,
            };
            let cold = cache
                .load_or_compile(&req.shader_name, &key_in, None)
                .expect("cold compile");
            assert!(!cold.cache_hit);
            total_raw += cold.raw_spirv_bytes;
            total_compressed_payload += cold.compressed_payload_bytes;
            total_disk += cold.on_disk_bytes;
            if cold.compression_codec == ALSC_CODEC_LZ {
                lz_used += 1;
            }

            let warm = cache
                .load_or_compile(&req.shader_name, &key_in, None)
                .expect("warm reload");
            assert!(warm.cache_hit);
            assert_eq!(warm.spirv_words, cold.spirv_words);
            assert_eq!(warm.spirv_sha256_hex, cold.spirv_sha256_hex);
            assert_eq!(warm.crc32_u32, cold.crc32_u32);
        }

        assert!(lz_used >= 24, "expected most SPIR-V binaries to compress");
        assert!(
            total_compressed_payload * 100 < total_raw * 75,
            "expected >=25% SPIR-V compression savings: raw={total_raw} compressed={total_compressed_payload}"
        );
        assert!(
            total_disk < total_raw,
            "expected total ALSC v2 files ({total_disk} B) < raw SPIR-V ({total_raw} B)"
        );
        eprintln!(
            "[alsc_v2_lz_compression] corpus=32 lz_used={lz_used}/32 raw_spirv={total_raw}B compressed_payload={total_compressed_payload}B on_disk_total={total_disk}B"
        );
        assert!(cache.stats().disk_bytes_saved > 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn alsc_v2_rejects_tampered_crc_truncated_and_malformed_lz_streams() {
        let dir = test_temp_dir("tamper");
        let cache = LocalShaderCache::new(&dir).expect("cache dir created");
        let words = build_rdna2_ubo_compute_program();
        let bindings = m4_ubo_compute_bindings();
        let key_in = ShaderCacheKeyInput {
            rdna2_words: &words,
            stage: ShaderStage::Compute,
            wave_target: WaveTarget::Wave32,
            workgroup_size: [64, 1, 1],
            bindings: &bindings,
            stage_inputs: &[],
            compiler_version: DEFAULT_COMPILER_VERSION,
            device_vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 566_000,
        };
        let (key_digest, _) = LocalShaderCache::compute_key(&key_in);

        let cold = cache
            .load_or_compile("tamper_test", &key_in, None)
            .expect("cold");

        // 1. Truncated file is cleanly rejected
        let orig = fs::read(&cold.entry_path).expect("read alsc");
        fs::write(&cold.entry_path, &orig[..orig.len() / 2]).expect("write truncated");
        assert!(LocalShaderCache::read_verified_entry(&cold.entry_path, &key_digest).is_err());

        // 2. Forged SHA-256 trailer with tampered uncompressed CRC32 is caught by CRC32 check
        let mut forged = orig.clone();
        forged[64] ^= 0x55; // flip bit in uncompressed_crc32
        let body_end = forged.len() - TRAILER_BYTES;
        let new_sha = sha256(&forged[..body_end]);
        forged[body_end..].copy_from_slice(&new_sha);
        fs::write(&cold.entry_path, &forged).expect("write forged crc");
        let err = LocalShaderCache::read_verified_entry(&cold.entry_path, &key_digest)
            .err()
            .expect("CRC32 mismatch must reject");
        assert!(err.contains("CRC32"), "unexpected error: {err}");

        // 3. Direct LZ stream corruption guards
        assert!(decompress_lz_bytes(&[0x80, 0x00, 0x00], 10).is_err()); // zero offset
        assert!(decompress_lz_bytes(&[0x01, b'A', b'B', 0x80, 0x05, 0x00], 10).is_err()); // OOB offset
        assert!(decompress_lz_bytes(&[0x03, b'A', b'B', b'C', b'D'], 2).is_err()); // overflow
        assert!(decompress_lz_bytes(&[0x01, b'A', b'B'], 10).is_err()); // short output

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_cold_miss_same_key_never_fails_or_loses_spirv() {
        use std::sync::{Arc, Barrier};

        let dir = test_temp_dir("concurrent_same_key");
        let cache = Arc::new(LocalShaderCache::new(&dir).expect("cache dir created"));
        let words = build_rdna2_ubo_compute_program();
        let bindings = m4_ubo_compute_bindings();

        let threads = 8usize;
        let barrier = Arc::new(Barrier::new(threads));
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let c = Arc::clone(&cache);
            let b = Arc::clone(&barrier);
            let w = words.clone();
            let bnd = bindings.clone();
            handles.push(std::thread::spawn(move || {
                let key_in = ShaderCacheKeyInput {
                    rdna2_words: &w,
                    stage: ShaderStage::Compute,
                    wave_target: WaveTarget::Wave32,
                    workgroup_size: [64, 1, 1],
                    bindings: &bnd,
                    stage_inputs: &[],
                    compiler_version: DEFAULT_COMPILER_VERSION,
                    device_vendor_id: 0x10DE,
                    device_id: 0x2803,
                    driver_version: 566_000,
                };
                b.wait();
                c.load_or_compile("concurrent_test", &key_in, None)
                    .expect("concurrent cold compile must succeed")
            }));
        }

        let mut results = Vec::with_capacity(threads);
        for h in handles {
            results.push(h.join().expect("worker panicked"));
        }
        let expected_sha = &results[0].spirv_sha256_hex;
        for r in &results {
            assert_eq!(&r.spirv_sha256_hex, expected_sha);
            assert!(!r.spirv_words.is_empty());
            assert!(r.on_disk_bytes > 0);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_persistence_failure_still_returns_compiled_spirv() {
        let dir = test_temp_dir("write_fallback");
        let cache = LocalShaderCache::new(&dir).expect("cache dir created");
        let words = build_rdna2_ubo_compute_program();
        let bindings = m4_ubo_compute_bindings();
        let key_in = ShaderCacheKeyInput {
            rdna2_words: &words,
            stage: ShaderStage::Compute,
            wave_target: WaveTarget::Wave32,
            workgroup_size: [64, 1, 1],
            bindings: &bindings,
            stage_inputs: &[],
            compiler_version: DEFAULT_COMPILER_VERSION,
            device_vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 566_000,
        };
        let (_, key_hex) = LocalShaderCache::compute_key(&key_in);
        let entry_path = cache.entry_path(&key_hex);
        // Block atomic rename by placing a non-empty directory at the destination path.
        fs::create_dir_all(entry_path.join("lock_dir")).expect("create blocking dir");

        let art = cache
            .load_or_compile("blocked_write_test", &key_in, None)
            .expect("compile must succeed even when disk cache rename fails");
        assert!(!art.cache_hit);
        assert_eq!(art.on_disk_bytes, 0);
        assert!(!art.spirv_words.is_empty());
        assert_eq!(cache.stats().corrupt_evictions, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_compiler_version_entry_is_not_reused_after_version_bump() {
        let dir = test_temp_dir("stale_compiler_tag");
        let cache = LocalShaderCache::new(&dir).expect("cache dir created");
        let words = build_rdna2_ubo_compute_program();
        let bindings = m4_ubo_compute_bindings();

        let old_key = ShaderCacheKeyInput {
            rdna2_words: &words,
            stage: ShaderStage::Compute,
            wave_target: WaveTarget::Wave32,
            workgroup_size: [64, 1, 1],
            bindings: &bindings,
            stage_inputs: &[],
            compiler_version: "al-shader-0.1.0-m14.162",
            device_vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 566_000,
        };
        let old_art = cache
            .load_or_compile("stale_ver_test", &old_key, None)
            .expect("old compiler compile");
        assert!(!old_art.cache_hit);

        let cur_key = ShaderCacheKeyInput {
            compiler_version: DEFAULT_COMPILER_VERSION,
            ..old_key
        };
        let cur_art = cache
            .load_or_compile("stale_ver_test", &cur_key, None)
            .expect("current compiler compile");
        assert!(
            !cur_art.cache_hit,
            "current compiler version must not reuse stale m14.162 cache entry"
        );
        assert_ne!(old_art.key_hex, cur_art.key_hex);

        let warm_cur = cache
            .load_or_compile("stale_ver_test", &cur_key, None)
            .expect("warm current compiler load");
        assert!(warm_cur.cache_hit);

        let _ = fs::remove_dir_all(&dir);
    }
}
