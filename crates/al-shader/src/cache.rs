//! Local machine-only, atomic, SHA-256-verified on-disk SPIR-V shader cache (`ALSC`).
//!
//! Never downloads or shares precompiled shaders over the network. Cache entries are
//! keyed by SHA-256 over the RDNA2 machine words, stage, wave target, binding & input
//! layout, compiler version, and live GPU vendor/device/driver identifiers.

use crate::ir::{BindingDesc, BindingKind, IrType, ShaderStage, StageInputAttr};
use crate::passes::WaveTarget;
use crate::spirv::{
    compile_rdna2_to_spirv, compile_rdna2_to_spirv_with_inputs, validate_spirv,
    SpirvValidationReport,
};
use al_core::{
    sha256, sha256_hex, AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue,
};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Four-byte file magic identifying AnotherLayer local SPIR-V cache entries.
pub const SHADER_CACHE_MAGIC: [u8; 4] = *b"ALSC";
/// Binary cache format version.
pub const SHADER_CACHE_VERSION: u32 = 1;
/// Default compiler version tag included in the cache key hash.
pub const DEFAULT_COMPILER_VERSION: &str = concat!("al-shader-", env!("CARGO_PKG_VERSION"));

const HEADER_BYTES: usize = 4 + 4 + 32 + 4 + 8 + 4; // magic + ver + key + insn_cnt + compile_us + word_cnt = 56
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

/// Cumulative counters tracked by [`LocalShaderCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShaderCacheStats {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub corrupt_evictions: u64,
    pub compile_time_saved_us: u64,
    pub last_compile_us: u64,
    pub last_load_us: u64,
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
}

/// Thread-safe, atomic, machine-local on-disk SPIR-V shader cache.
pub struct LocalShaderCache {
    cache_dir: PathBuf,
    stats: Mutex<ShaderCacheStats>,
}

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
            .expect("shader cache stats mutex poisoned")
    }

    /// Computes the deterministic SHA-256 key digest and lowercase hex string for `input`.
    #[must_use]
    pub fn compute_key(input: &ShaderCacheKeyInput<'_>) -> ([u8; 32], String) {
        let mut buf = Vec::with_capacity(256 + input.rdna2_words.len() * 4);
        buf.extend_from_slice(b"ALSC-KEY-V1");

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
        let (key_digest, key_hex) = Self::compute_key(key_input);
        let entry_path = self.entry_path(&key_hex);
        let mut evicted_corrupt = false;

        let load_start = Instant::now();
        if entry_path.exists() {
            match Self::read_verified_entry(&entry_path, &key_digest) {
                Ok((rdna2_insn_count, baseline_compile_us, spirv_words, validation)) => {
                    let load_us = load_start.elapsed().as_micros().max(1) as u64;
                    let saved_us = baseline_compile_us.saturating_sub(load_us);
                    let spirv_sha256_hex = sha256_words_hex(&spirv_words);

                    let stats_snap = {
                        let mut st = self
                            .stats
                            .lock()
                            .expect("shader cache stats mutex poisoned");
                        st.cache_hits += 1;
                        st.last_load_us = load_us;
                        st.compile_time_saved_us =
                            st.compile_time_saved_us.saturating_add(saved_us);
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
                        fields.insert("load_us".to_owned(), TelemetryValue::U64(load_us));
                        rec.emit_event(
                            SubsystemDomain::Rhi,
                            "shader.cache_hit",
                            Some(load_us),
                            format!(
                                "LocalShaderCache HIT `{shader_name}` key={}... load={} us saved={} us",
                                &key_hex[..12],
                                load_us,
                                saved_us
                            ),
                            fields,
                        );
                    }

                    return Ok(CachedShaderArtifact {
                        cache_hit: true,
                        evicted_corrupt: false,
                        key_hex,
                        entry_path,
                        rdna2_instruction_count: rdna2_insn_count,
                        spirv_words,
                        spirv_sha256_hex,
                        validation,
                        elapsed_us: load_us,
                        baseline_compile_us,
                    });
                }
                Err(reason) => {
                    // Auto-discard corrupt / truncated / mismatched-driver cache entries safely.
                    let _ = fs::remove_file(&entry_path);
                    evicted_corrupt = true;
                    let stats_snap = {
                        let mut st = self
                            .stats
                            .lock()
                            .expect("shader cache stats mutex poisoned");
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

        // Cold compile on cache miss (or after corrupt eviction).
        let compile_start = Instant::now();
        let compiled = if key_input.stage_inputs.is_empty() {
            compile_rdna2_to_spirv(
                shader_name,
                key_input.stage,
                key_input.workgroup_size,
                key_input.bindings.to_vec(),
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
        let compile_us = compile_start.elapsed().as_micros().max(1) as u64;

        Self::write_atomic_entry(
            &self.cache_dir,
            &entry_path,
            &key_hex,
            &key_digest,
            compiled.rdna2_instruction_count as u32,
            compile_us,
            &compiled.spirv.words,
        )?;

        let spirv_sha256_hex = sha256_words_hex(&compiled.spirv.words);
        let stats_snap = {
            let mut st = self
                .stats
                .lock()
                .expect("shader cache stats mutex poisoned");
            st.cache_misses += 1;
            st.last_compile_us = compile_us;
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
            fields.insert("compile_us".to_owned(), TelemetryValue::U64(compile_us));
            rec.emit_event(
                SubsystemDomain::Rhi,
                "shader.cache_miss",
                Some(compile_us),
                format!(
                    "LocalShaderCache MISS `{shader_name}` key={}... compiled in {} us (evicted_corrupt={evicted_corrupt})",
                    &key_hex[..12],
                    compile_us
                ),
                fields,
            );
        }

        Ok(CachedShaderArtifact {
            cache_hit: false,
            evicted_corrupt,
            key_hex,
            entry_path,
            rdna2_instruction_count: compiled.rdna2_instruction_count,
            spirv_words: compiled.spirv.words,
            spirv_sha256_hex,
            validation: compiled.spirv.validation,
            elapsed_us: compile_us,
            baseline_compile_us: compile_us,
        })
    }

    fn read_verified_entry(
        entry_path: &Path,
        expected_key: &[u8; 32],
    ) -> Result<(usize, u64, Vec<u32>, SpirvValidationReport), String> {
        let bytes = fs::read(entry_path).map_err(|e| format!("read error: {e}"))?;
        if bytes.len() < HEADER_BYTES + TRAILER_BYTES + 24 {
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
        let expected_len = HEADER_BYTES
            .checked_add(word_count.saturating_mul(4))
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

        let mut words = Vec::with_capacity(word_count);
        for chunk in bytes[HEADER_BYTES..payload_end].chunks_exact(4) {
            words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let validation =
            validate_spirv(&words).map_err(|e| format!("cached SPIR-V failed validation: {e}"))?;
        Ok((rdna2_insn_count, compile_us, words, validation))
    }

    fn write_atomic_entry(
        cache_dir: &Path,
        final_path: &Path,
        key_hex: &str,
        key_digest: &[u8; 32],
        rdna2_insn_count: u32,
        compile_us: u64,
        spirv_words: &[u32],
    ) -> Result<(), AlError> {
        fs::create_dir_all(cache_dir).map_err(|err| {
            AlError::new(
                ErrorKind::Io,
                "shader::cache",
                format!("failed to ensure cache dir: {err}"),
            )
        })?;

        let mut payload = Vec::with_capacity(HEADER_BYTES + spirv_words.len() * 4 + TRAILER_BYTES);
        payload.extend_from_slice(&SHADER_CACHE_MAGIC);
        payload.extend_from_slice(&SHADER_CACHE_VERSION.to_le_bytes());
        payload.extend_from_slice(key_digest);
        payload.extend_from_slice(&rdna2_insn_count.to_le_bytes());
        payload.extend_from_slice(&compile_us.to_le_bytes());
        payload.extend_from_slice(&(spirv_words.len() as u32).to_le_bytes());
        for &w in spirv_words {
            payload.extend_from_slice(&w.to_le_bytes());
        }
        let digest = sha256(&payload);
        payload.extend_from_slice(&digest);

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp_path = cache_dir.join(format!("{key_hex}.alsc.tmp.{pid}.{seq}"));

        let write_res = (|| -> std::io::Result<()> {
            let mut f = fs::File::create(&tmp_path)?;
            f.write_all(&payload)?;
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

        if let Err(err) = fs::rename(&tmp_path, final_path) {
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
}
