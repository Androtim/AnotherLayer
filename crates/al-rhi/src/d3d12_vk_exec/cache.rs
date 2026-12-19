//! Zero-dependency, atomic on-disk cache for Vulkan `VkPipelineCache` blobs (`ALPC`)
//! and compiled DXBC/DXIL -> SPIR-V shader modules (`ALSP`).
//!
//! Cache root precedence:
//! 1. `AL_CACHE_DIR` environment variable override (when non-empty).
//! 2. OS user local cache directory (`%LOCALAPPDATA%\AnotherLayer\cache` on Windows,
//!    `$XDG_CACHE_HOME/anotherlayer` or `$HOME/.cache/anotherlayer` on Linux/Unix).
//! 3. `std::env::temp_dir().join("anotherlayer-cache")` fallback.

use super::ffi::{
    D3d12VkFns, VkPipelineCache, VkPipelineCacheCreateInfo, VK_INCOMPLETE,
    VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
};
use super::types::{compile_shader_container_to_spirv, D3d12ShaderContainerKind};
use crate::vulkan::{VulkanDevice, VK_NULL_HANDLE, VK_SUCCESS};
use al_core::{sha256, sha256_hex, AlError, ErrorKind, FlightRecorder};
use al_shader::{
    validate_spirv, CompiledDxbcShader, DxbcBindingKind, DxbcSignatureElement, DxbcSpirvBinding,
    ShaderStage, SpirvCompileResult, WaveTarget,
};
use std::ffi::c_void;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

const ALPC_MAGIC: [u8; 4] = *b"ALPC";
const ALPC_VERSION: u32 = 1;
const ALPC_HEADER_BYTES: usize = 4 + 4 + 4 + 4 + 4 + 16 + 8; // 44 bytes
const MAX_ALPC_FILE_BYTES: u64 = 512 * 1024 * 1024;
/// Minimum byte length of a Vulkan `VkPipelineCacheHeaderVersionOne` header.
pub const VK_PIPELINE_CACHE_HEADER_MIN_BYTES: usize = 32;
/// `VK_PIPELINE_CACHE_HEADER_VERSION_ONE` enum value from the Vulkan specification.
pub const VK_PIPELINE_CACHE_HEADER_VERSION_ONE: u32 = 1;
const ALSP_MAGIC: [u8; 4] = *b"ALSP";
const ALSP_VERSION: u32 = 2;
const MAX_ALSP_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ALSP_SIG_NAME_BYTES: usize = 4096;
const MAX_ALSP_SPIRV_WORDS: usize = 16 * 1024 * 1024;
const MAX_SANITIZED_TAG_BYTES: usize = 64;
const TRAILER_SHA256_BYTES: usize = 32;

/// Default compiler version tag embedded in persistent DXBC/DXIL -> SPIR-V cache keys.
pub const DEFAULT_EXEC_SHADER_COMPILER_TAG: &str =
    concat!("al-rhi-exec-", env!("CARGO_PKG_VERSION"), "-entry107a");

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Resolves the root directory for AnotherLayer persistent shader & pipeline caches.
///
/// Never writes inside the repository workspace; always targets `AL_CACHE_DIR`,
/// the OS local user cache directory, or `std::env::temp_dir().join("anotherlayer-cache")`.
#[must_use]
pub fn resolve_cache_root() -> PathBuf {
    let al_cache = std::env::var("AL_CACHE_DIR").ok();
    let local_app_data = std::env::var("LOCALAPPDATA").ok();
    let xdg_cache = std::env::var("XDG_CACHE_HOME").ok();
    let home = std::env::var("HOME").ok();
    resolve_cache_root_from(
        al_cache.as_deref(),
        local_app_data.as_deref(),
        xdg_cache.as_deref(),
        home.as_deref(),
        &std::env::temp_dir(),
        cfg!(target_os = "windows"),
    )
}

pub(crate) fn resolve_cache_root_from(
    al_cache_dir: Option<&str>,
    local_app_data: Option<&str>,
    xdg_cache_home: Option<&str>,
    home: Option<&str>,
    temp_dir: &Path,
    is_windows: bool,
) -> PathBuf {
    fn non_empty(opt: Option<&str>) -> Option<&str> {
        opt.map(str::trim).filter(|s| !s.is_empty())
    }
    if let Some(override_dir) = non_empty(al_cache_dir) {
        return PathBuf::from(override_dir);
    }
    if is_windows {
        if let Some(local_app) = non_empty(local_app_data) {
            return PathBuf::from(local_app).join("AnotherLayer").join("cache");
        }
    } else {
        if let Some(xdg) = non_empty(xdg_cache_home) {
            return PathBuf::from(xdg).join("anotherlayer");
        }
        if let Some(h) = non_empty(home) {
            return PathBuf::from(h).join(".cache").join("anotherlayer");
        }
    }
    temp_dir.join("anotherlayer-cache")
}

/// Hardware/driver key scoping a Vulkan `VkPipelineCache` blob on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineCacheDeviceKey {
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub pipeline_cache_uuid: [u8; 16],
}

impl PipelineCacheDeviceKey {
    /// Extracts the hardware/driver identity directly from a live [`VulkanDevice`].
    #[must_use]
    pub fn from_vulkan_device(vk_dev: &VulkanDevice) -> Self {
        let info = vk_dev.adapter_info();
        Self {
            vendor_id: info.vendor_id,
            device_id: info.device_id,
            driver_version: info.driver_version,
            pipeline_cache_uuid: info.pipeline_cache_uuid,
        }
    }

    fn uuid_hex(&self) -> String {
        let mut s = String::with_capacity(32);
        for b in self.pipeline_cache_uuid {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    fn file_name(&self) -> String {
        format!(
            "vk_pipe_{:04x}_{:04x}_{:08x}_{}.alpc",
            self.vendor_id,
            self.device_id,
            self.driver_version,
            self.uuid_hex()
        )
    }
}

/// Cumulative runtime counters for [`ExecDiskCache`] & `VkPipelineCache`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExecCacheStats {
    pub pipeline_cache_loaded_from_disk: bool,
    pub pipeline_cache_disk_misses: u64,
    pub pipeline_cache_loaded_bytes: u64,
    pub pipeline_cache_flushed_bytes: u64,
    pub pipelines_compiled: u64,
    pub spirv_cache_hits: u64,
    pub spirv_cache_misses: u64,
    pub corrupt_evictions: u64,
    pub pso_prewarm_submitted: u64,
    pub pso_prewarm_hits: u64,
    pub pso_prewarm_manifest_loaded: bool,
    pub pso_prewarm_manifest_entries: u64,
}

/// Zero-dependency, atomic on-disk cache manager for [`super::D3d12VkExecutor`].
#[derive(Debug, Clone)]
pub struct ExecDiskCache {
    root: PathBuf,
}

impl ExecDiskCache {
    /// Creates a cache manager rooted at `root`.
    #[must_use]
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    /// Creates a cache manager using [`resolve_cache_root`].
    #[must_use]
    pub fn with_default_root() -> Self {
        Self::new(resolve_cache_root())
    }

    /// Returns the configured cache root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Returns the file path for a specific GPU/driver `VkPipelineCache` key.
    #[must_use]
    pub fn pipeline_cache_path(&self, key: &PipelineCacheDeviceKey) -> PathBuf {
        self.root.join("pipelines").join(key.file_name())
    }

    /// Returns the file path for the persistent `ALPW` PSO warm-up manifest matching `key`.
    #[must_use]
    pub fn prewarm_manifest_path(&self, key: &PipelineCacheDeviceKey) -> PathBuf {
        let file = format!(
            "alpw_{:04x}_{:04x}_{:08x}_{}.alpw",
            key.vendor_id,
            key.device_id,
            key.driver_version,
            key.uuid_hex()
        );
        self.root.join("pipelines").join(file)
    }

    /// Loads and verifies a persisted `VkPipelineCache` blob for `key`.
    ///
    /// Returns `Ok(None)` cleanly on cache miss, UUID/driver/vendor mismatch, or corruption
    /// (auto-evicting invalid blobs so startup never fails).
    pub fn load_pipeline_cache(
        &self,
        key: &PipelineCacheDeviceKey,
        stats: &mut ExecCacheStats,
    ) -> Option<Vec<u8>> {
        let path = self.pipeline_cache_path(key);
        let Ok(meta) = fs::metadata(&path) else {
            stats.pipeline_cache_disk_misses += 1;
            return None;
        };
        if meta.len() > MAX_ALPC_FILE_BYTES {
            stats.corrupt_evictions += 1;
            stats.pipeline_cache_disk_misses += 1;
            let _ = fs::remove_file(&path);
            return None;
        }
        let Ok(bytes) = fs::read(&path) else {
            stats.pipeline_cache_disk_misses += 1;
            return None;
        };
        match decode_pipeline_cache_blob(&bytes, key) {
            Some(payload) => {
                stats.pipeline_cache_loaded_from_disk = true;
                stats.pipeline_cache_loaded_bytes = payload.len() as u64;
                Some(payload)
            }
            None => {
                stats.corrupt_evictions += 1;
                stats.pipeline_cache_disk_misses += 1;
                let _ = fs::remove_file(&path);
                None
            }
        }
    }

    /// Atomically persists a `VkPipelineCache` binary blob (`write temp -> flush -> rename`).
    pub fn save_pipeline_cache_atomic(
        &self,
        key: &PipelineCacheDeviceKey,
        payload: &[u8],
    ) -> Result<PathBuf, AlError> {
        let path = self.pipeline_cache_path(key);
        let encoded = encode_pipeline_cache_blob(key, payload);
        write_atomic(&path, &encoded)?;
        Ok(path)
    }

    /// Computes the deterministic SHA-256 key and file path for a compiled SPIR-V blob.
    #[must_use]
    pub fn spirv_cache_entry_path(
        &self,
        compiler_version_tag: &str,
        shader_stage: &str,
        wave_target: WaveTarget,
        source_bytes: &[u8],
    ) -> ([u8; 32], PathBuf) {
        let (digest, hex) = compute_spirv_key(
            compiler_version_tag,
            shader_stage,
            wave_target,
            source_bytes,
        );
        let safe_ver = sanitize_tag(compiler_version_tag);
        let safe_stage = sanitize_tag(shader_stage);
        let file = format!("{safe_ver}_{safe_stage}_{hex}.alspv");
        (digest, self.root.join("spirv").join(file))
    }

    /// Loads and integrity-verifies a cached compiled DXBC/DXIL -> SPIR-V artifact if present.
    pub fn load_spirv_artifact(
        &self,
        compiler_version_tag: &str,
        shader_stage: &str,
        shader_name: &str,
        wave_target: WaveTarget,
        source_bytes: &[u8],
        stats: &mut ExecCacheStats,
    ) -> Option<(D3d12ShaderContainerKind, CompiledDxbcShader)> {
        let (digest, path) = self.spirv_cache_entry_path(
            compiler_version_tag,
            shader_stage,
            wave_target,
            source_bytes,
        );
        let Ok(meta) = fs::metadata(&path) else {
            return None;
        };
        if meta.len() > MAX_ALSP_FILE_BYTES {
            stats.corrupt_evictions += 1;
            let _ = fs::remove_file(&path);
            return None;
        }
        let Ok(bytes) = fs::read(&path) else {
            return None;
        };
        match decode_spirv_blob(&bytes, &digest, shader_name) {
            Some(decoded) => {
                stats.spirv_cache_hits += 1;
                Some(decoded)
            }
            None => {
                stats.corrupt_evictions += 1;
                let _ = fs::remove_file(&path);
                None
            }
        }
    }

    /// Atomically persists a compiled DXBC/DXIL -> SPIR-V artifact (`write temp -> rename`).
    pub fn save_spirv_artifact_atomic(
        &self,
        compiler_version_tag: &str,
        shader_stage: &str,
        wave_target: WaveTarget,
        source_bytes: &[u8],
        kind: D3d12ShaderContainerKind,
        compiled: &CompiledDxbcShader,
    ) -> Result<PathBuf, AlError> {
        let (digest, path) = self.spirv_cache_entry_path(
            compiler_version_tag,
            shader_stage,
            wave_target,
            source_bytes,
        );
        let encoded = encode_spirv_blob(&digest, kind, compiled);
        write_atomic(&path, &encoded)?;
        Ok(path)
    }
}

/// Compiler and device context passed to [`compile_shader_with_exec_cache`].
pub(super) struct ExecShaderTarget<'a> {
    pub(super) wave_target: WaveTarget,
    pub(super) local_cache: Option<&'a al_shader::LocalShaderCache>,
    pub(super) device_ids: (u32, u32, u32),
    pub(super) recorder: Option<&'a FlightRecorder>,
}

/// Compiles DXBC/DXIL shader bytecode to SPIR-V 1.5, consulting [`ExecDiskCache`] (`ALSP`)
/// and optionally `LocalShaderCache` (`ALSC`), so repeated runs skip redundant bytecode lowering.
pub(super) fn compile_shader_with_exec_cache(
    disk_cache: &ExecDiskCache,
    stats: &mut ExecCacheStats,
    bytes: &[u8],
    shader_name: &str,
    target: ExecShaderTarget<'_>,
) -> Result<(D3d12ShaderContainerKind, CompiledDxbcShader, bool), AlError> {
    let wave_target = target.wave_target;
    let local_cache = target.local_cache;
    let stage_tag = infer_shader_stage_tag(bytes, shader_name);
    if local_cache.is_none() {
        if let Some((kind, compiled)) = disk_cache.load_spirv_artifact(
            DEFAULT_EXEC_SHADER_COMPILER_TAG,
            stage_tag,
            shader_name,
            wave_target,
            bytes,
            stats,
        ) {
            return Ok((kind, compiled, true));
        }
        stats.spirv_cache_misses += 1;
    }
    let (kind, compiled, maybe_art) = compile_shader_container_to_spirv(
        bytes,
        shader_name,
        wave_target,
        local_cache,
        target.device_ids,
        target.recorder,
    )?;
    if local_cache.is_none() {
        let _ = disk_cache.save_spirv_artifact_atomic(
            DEFAULT_EXEC_SHADER_COMPILER_TAG,
            stage_tag,
            wave_target,
            bytes,
            kind,
            &compiled,
        );
        return Ok((kind, compiled, false));
    }
    let hit = maybe_art.is_some_and(|a| a.cache_hit);
    if hit {
        stats.spirv_cache_hits += 1;
    } else {
        stats.spirv_cache_misses += 1;
    }
    Ok((kind, compiled, hit))
}

/// Validates a raw Vulkan `VkPipelineCache` binary header against `expected`.
///
/// Checks `headerSize >= 32` and `headerSize <= bytes.len()`,
/// `headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE`, `vendorID`, `deviceID`,
/// and `pipelineCacheUUID` so stale or cross-driver blobs are rejected safely before
/// invoking `vkCreatePipelineCache`.
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPipelineCacheHeaderVersionOne.html
#[must_use]
pub fn validate_vk_pipeline_cache_header(bytes: &[u8], expected: &PipelineCacheDeviceKey) -> bool {
    if bytes.len() < VK_PIPELINE_CACHE_HEADER_MIN_BYTES {
        return false;
    }
    let header_size = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let header_version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let vendor_id = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let device_id = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let uuid = &bytes[16..32];

    header_size >= VK_PIPELINE_CACHE_HEADER_MIN_BYTES
        && header_size <= bytes.len()
        && header_version == VK_PIPELINE_CACHE_HEADER_VERSION_ONE
        && vendor_id == expected.vendor_id
        && device_id == expected.device_id
        && uuid == expected.pipeline_cache_uuid
}

pub(super) fn create_vk_pipeline_cache(
    vk_dev: &VulkanDevice,
    fns: &D3d12VkFns,
    disk_cache: &ExecDiskCache,
    key: &PipelineCacheDeviceKey,
    stats: &mut ExecCacheStats,
) -> VkPipelineCache {
    let initial = disk_cache.load_pipeline_cache(key, stats);
    let dev = vk_dev.vk_device();
    if let Some(ref blob) = initial {
        if !blob.is_empty() {
            if !validate_vk_pipeline_cache_header(blob, key) {
                stats.corrupt_evictions += 1;
                stats.pipeline_cache_loaded_from_disk = false;
                stats.pipeline_cache_loaded_bytes = 0;
                let _ = fs::remove_file(disk_cache.pipeline_cache_path(key));
            } else {
                let ci = VkPipelineCacheCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    initial_data_size: blob.len(),
                    p_initial_data: blob.as_ptr().cast::<c_void>(),
                };
                let mut cache: VkPipelineCache = VK_NULL_HANDLE;
                let res = unsafe { (fns.create_pipeline_cache)(dev, &ci, ptr::null(), &mut cache) };
                if res == VK_SUCCESS && cache != VK_NULL_HANDLE {
                    return cache;
                }
                // Driver rejected stale/corrupt initial data; evict and fall back cleanly.
                stats.corrupt_evictions += 1;
                stats.pipeline_cache_loaded_from_disk = false;
                stats.pipeline_cache_loaded_bytes = 0;
                let _ = fs::remove_file(disk_cache.pipeline_cache_path(key));
            }
        }
    }
    let empty_ci = VkPipelineCacheCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        initial_data_size: 0,
        p_initial_data: ptr::null(),
    };
    let mut cache: VkPipelineCache = VK_NULL_HANDLE;
    let res = unsafe { (fns.create_pipeline_cache)(dev, &empty_ci, ptr::null(), &mut cache) };
    if res == VK_SUCCESS {
        cache
    } else {
        VK_NULL_HANDLE
    }
}

pub(super) fn import_vk_pipeline_cache_blobs(
    vk_dev: &VulkanDevice,
    fns: &D3d12VkFns,
    dst_cache: VkPipelineCache,
    key: &PipelineCacheDeviceKey,
    blobs: &[&[u8]],
    stats: &mut ExecCacheStats,
) -> Result<usize, AlError> {
    if dst_cache == VK_NULL_HANDLE || blobs.is_empty() {
        return Ok(0);
    }
    let dev = vk_dev.vk_device();
    let mut src_caches: Vec<VkPipelineCache> = Vec::with_capacity(blobs.len());
    for blob in blobs {
        if !validate_vk_pipeline_cache_header(blob, key) {
            stats.corrupt_evictions += 1;
            continue;
        }
        let ci = VkPipelineCacheCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            initial_data_size: blob.len(),
            p_initial_data: blob.as_ptr().cast::<c_void>(),
        };
        let mut src: VkPipelineCache = VK_NULL_HANDLE;
        let res = unsafe { (fns.create_pipeline_cache)(dev, &ci, ptr::null(), &mut src) };
        if res == VK_SUCCESS && src != VK_NULL_HANDLE {
            src_caches.push(src);
        } else {
            stats.corrupt_evictions += 1;
        }
    }
    if src_caches.is_empty() {
        return Ok(0);
    }
    let merge_res = unsafe {
        (fns.merge_pipeline_caches)(dev, dst_cache, src_caches.len() as u32, src_caches.as_ptr())
    };
    let merged_bytes: u64 = blobs
        .iter()
        .filter(|b| validate_vk_pipeline_cache_header(b, key))
        .map(|b| b.len() as u64)
        .sum();
    for src in &src_caches {
        unsafe {
            (fns.destroy_pipeline_cache)(dev, *src, ptr::null());
        }
    }
    if merge_res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::d3d12_vk_exec::cache",
            format!("vkMergePipelineCaches failed: {merge_res}"),
        ));
    }
    stats.pipeline_cache_loaded_bytes = stats
        .pipeline_cache_loaded_bytes
        .saturating_add(merged_bytes);
    Ok(src_caches.len())
}

pub(super) fn extract_vk_pipeline_cache_data(
    vk_dev: &VulkanDevice,
    fns: &D3d12VkFns,
    cache: VkPipelineCache,
) -> Result<Vec<u8>, AlError> {
    if cache == VK_NULL_HANDLE {
        return Ok(Vec::new());
    }
    let dev = vk_dev.vk_device();
    let mut size: usize = 0;
    let res = unsafe { (fns.get_pipeline_cache_data)(dev, cache, &mut size, ptr::null_mut()) };
    if res != VK_SUCCESS || size == 0 {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::d3d12_vk_exec::cache",
            format!("vkGetPipelineCacheData(size) failed: {res}"),
        ));
    }
    let mut data = vec![0u8; size];
    let res = unsafe {
        (fns.get_pipeline_cache_data)(dev, cache, &mut size, data.as_mut_ptr().cast::<c_void>())
    };
    if res != VK_SUCCESS && res != VK_INCOMPLETE {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::d3d12_vk_exec::cache",
            format!("vkGetPipelineCacheData(read) failed: {res}"),
        ));
    }
    data.truncate(size);
    Ok(data)
}

pub(super) fn infer_shader_stage_tag(bytes: &[u8], fallback_name: &str) -> &'static str {
    if bytes.starts_with(b"DXBC") && bytes.len() >= 36 {
        let chunk_count = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as usize;
        let offsets_end = 32usize.saturating_add(chunk_count.saturating_mul(4));
        if chunk_count <= 32 && offsets_end <= bytes.len() {
            for idx in 0..chunk_count {
                let off_pos = 32 + idx * 4;
                let chunk_off = u32::from_le_bytes([
                    bytes[off_pos],
                    bytes[off_pos + 1],
                    bytes[off_pos + 2],
                    bytes[off_pos + 3],
                ]) as usize;
                if chunk_off.checked_add(12).is_some_and(|e| e <= bytes.len()) {
                    let fourcc = &bytes[chunk_off..chunk_off + 4];
                    if fourcc == b"SHEX" || fourcc == b"SHDR" {
                        let ver = u32::from_le_bytes([
                            bytes[chunk_off + 8],
                            bytes[chunk_off + 9],
                            bytes[chunk_off + 10],
                            bytes[chunk_off + 11],
                        ]);
                        return match ver >> 16 {
                            0 => "ps",
                            1 => "vs",
                            2 => "gs",
                            3 => "hs",
                            4 => "ds",
                            5 => "cs",
                            _ => "sm5",
                        };
                    }
                    if fourcc == b"DXIL"
                        && chunk_off.checked_add(16).is_some_and(|e| e <= bytes.len())
                    {
                        let dxil_ver = u32::from_le_bytes([
                            bytes[chunk_off + 8],
                            bytes[chunk_off + 9],
                            bytes[chunk_off + 10],
                            bytes[chunk_off + 11],
                        ]);
                        return match dxil_ver >> 16 {
                            0 => "ps",
                            1 => "vs",
                            2 => "gs",
                            3 => "hs",
                            4 => "ds",
                            5 => "cs",
                            13 => "ms",
                            14 => "as",
                            _ => "dxil",
                        };
                    }
                }
            }
        }
    }
    let lower = fallback_name.to_ascii_lowercase();
    if lower.contains("vs") || lower.contains("vert") {
        "vs"
    } else if lower.contains("ps") || lower.contains("frag") || lower.contains("pixel") {
        "ps"
    } else if lower.contains("cs") || lower.contains("comp") {
        "cs"
    } else if lower.contains("mesh") || lower.ends_with("_ms") {
        "ms"
    } else if lower.contains("amp") || lower.contains("task") || lower.ends_with("_as") {
        "as"
    } else {
        "shader"
    }
}

fn sanitize_tag(raw: &str) -> String {
    raw.chars()
        .take(MAX_SANITIZED_TAG_BYTES)
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), AlError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|err| {
                AlError::new(
                    ErrorKind::Io,
                    "rhi::d3d12_vk_exec::cache",
                    format!("create_dir_all({}) failed: {err}", parent.display()),
                )
            })?;
        }
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("cache_blob");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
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
                    "rhi::d3d12_vk_exec::cache",
                    format!(
                        "create temp cache file {} failed: {err}",
                        tmp_path.display()
                    ),
                )
            })?;
        if let Err(err) = f.write_all(bytes).and_then(|()| f.flush()) {
            drop(f);
            let _ = fs::remove_file(&tmp_path);
            return Err(AlError::new(
                ErrorKind::Io,
                "rhi::d3d12_vk_exec::cache",
                format!("write temp cache file {} failed: {err}", tmp_path.display()),
            ));
        }
        let _ = f.sync_all();
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(AlError::new(
            ErrorKind::Io,
            "rhi::d3d12_vk_exec::cache",
            format!("atomic rename to {} failed: {err}", path.display()),
        ));
    }
    Ok(())
}

#[doc(hidden)]
pub fn encode_pipeline_cache_blob(key: &PipelineCacheDeviceKey, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ALPC_HEADER_BYTES + payload.len() + TRAILER_SHA256_BYTES);
    out.extend_from_slice(&ALPC_MAGIC);
    out.extend_from_slice(&ALPC_VERSION.to_le_bytes());
    out.extend_from_slice(&key.vendor_id.to_le_bytes());
    out.extend_from_slice(&key.device_id.to_le_bytes());
    out.extend_from_slice(&key.driver_version.to_le_bytes());
    out.extend_from_slice(&key.pipeline_cache_uuid);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(payload);
    let digest = sha256(&out);
    out.extend_from_slice(&digest);
    out
}

#[doc(hidden)]
pub fn decode_pipeline_cache_blob(
    bytes: &[u8],
    expected: &PipelineCacheDeviceKey,
) -> Option<Vec<u8>> {
    if bytes.len() < ALPC_HEADER_BYTES + TRAILER_SHA256_BYTES
        || (bytes.len() as u64) > MAX_ALPC_FILE_BYTES
    {
        return None;
    }
    let body_end = bytes.len() - TRAILER_SHA256_BYTES;
    let body = &bytes[..body_end];
    if sha256(body) != bytes[body_end..] {
        return None;
    }
    if body[0..4] != ALPC_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(body[4..8].try_into().ok()?);
    if version != ALPC_VERSION {
        return None;
    }
    let vendor_id = u32::from_le_bytes(body[8..12].try_into().ok()?);
    let device_id = u32::from_le_bytes(body[12..16].try_into().ok()?);
    let driver_version = u32::from_le_bytes(body[16..20].try_into().ok()?);
    let uuid: [u8; 16] = body[20..36].try_into().ok()?;
    if vendor_id != expected.vendor_id
        || device_id != expected.device_id
        || driver_version != expected.driver_version
        || uuid != expected.pipeline_cache_uuid
    {
        return None;
    }
    let payload_len = usize::try_from(u64::from_le_bytes(body[36..44].try_into().ok()?)).ok()?;
    let payload = &body[ALPC_HEADER_BYTES..];
    if payload.len() != payload_len {
        return None;
    }
    Some(payload.to_vec())
}

fn compute_spirv_key(
    compiler_version_tag: &str,
    shader_stage: &str,
    wave_target: WaveTarget,
    source_bytes: &[u8],
) -> ([u8; 32], String) {
    let source_hash = sha256(source_bytes);
    let mut key_buf = Vec::with_capacity(64 + compiler_version_tag.len() + shader_stage.len());
    // ALSP can bypass the shader compiler entirely on a hit. Invalidate artifacts
    // from before SM5 GS instancing and track the compiler as well as the executor.
    key_buf.extend_from_slice(b"ALSP-KEY-V2");
    let compiler = al_shader::DEFAULT_COMPILER_VERSION.as_bytes();
    key_buf.extend_from_slice(&(compiler.len() as u32).to_le_bytes());
    key_buf.extend_from_slice(compiler);
    key_buf.extend_from_slice(&(compiler_version_tag.len() as u32).to_le_bytes());
    key_buf.extend_from_slice(compiler_version_tag.as_bytes());
    key_buf.extend_from_slice(&(shader_stage.len() as u32).to_le_bytes());
    key_buf.extend_from_slice(shader_stage.as_bytes());
    key_buf.push(match wave_target {
        WaveTarget::Wave32 => 0,
        WaveTarget::Wave64 => 1,
    });
    key_buf.extend_from_slice(&(source_bytes.len() as u64).to_le_bytes());
    key_buf.extend_from_slice(&source_hash);
    let digest = sha256(&key_buf);
    (digest, sha256_hex(&key_buf))
}

fn stage_to_code(stage: ShaderStage) -> u8 {
    match stage {
        ShaderStage::Compute => 0,
        ShaderStage::Vertex => 1,
        ShaderStage::Hull => 2,
        ShaderStage::Domain => 3,
        ShaderStage::Geometry => 4,
        ShaderStage::Fragment => 5,
        ShaderStage::MergedVsHs => 6,
        ShaderStage::MergedVsGs => 7,
        ShaderStage::RayGeneration => 8,
        ShaderStage::Intersection => 9,
        ShaderStage::AnyHit => 10,
        ShaderStage::ClosestHit => 11,
        ShaderStage::Miss => 12,
        ShaderStage::Callable => 13,
        ShaderStage::Amplification => 14,
        ShaderStage::Mesh => 15,
    }
}

fn code_to_stage(code: u8) -> Option<ShaderStage> {
    match code {
        0 => Some(ShaderStage::Compute),
        1 => Some(ShaderStage::Vertex),
        2 => Some(ShaderStage::Hull),
        3 => Some(ShaderStage::Domain),
        4 => Some(ShaderStage::Geometry),
        5 => Some(ShaderStage::Fragment),
        6 => Some(ShaderStage::MergedVsHs),
        7 => Some(ShaderStage::MergedVsGs),
        8 => Some(ShaderStage::RayGeneration),
        9 => Some(ShaderStage::Intersection),
        10 => Some(ShaderStage::AnyHit),
        11 => Some(ShaderStage::ClosestHit),
        12 => Some(ShaderStage::Miss),
        13 => Some(ShaderStage::Callable),
        14 => Some(ShaderStage::Amplification),
        15 => Some(ShaderStage::Mesh),
        _ => None,
    }
}

fn binding_kind_to_u8(kind: DxbcBindingKind) -> u8 {
    match kind {
        DxbcBindingKind::ConstantBuffer => 0,
        DxbcBindingKind::TextureSrv => 1,
        DxbcBindingKind::StructuredSrv => 2,
        DxbcBindingKind::Sampler => 3,
        DxbcBindingKind::StructuredUav => 4,
        DxbcBindingKind::BindlessTextureArray => 5,
        DxbcBindingKind::BindlessStorageBufferArray => 6,
        DxbcBindingKind::BindlessSamplerArray => 7,
        DxbcBindingKind::TextureSrvArray => 8,
        DxbcBindingKind::UavCounter => 9,
        DxbcBindingKind::StorageImage => 10,
        DxbcBindingKind::AccelerationStructure => 11,
        DxbcBindingKind::TexelBufferSrv => 12,
        DxbcBindingKind::TexelBufferUav => 13,
    }
}

fn u8_to_binding_kind(code: u8) -> Option<DxbcBindingKind> {
    match code {
        0 => Some(DxbcBindingKind::ConstantBuffer),
        1 => Some(DxbcBindingKind::TextureSrv),
        2 => Some(DxbcBindingKind::StructuredSrv),
        3 => Some(DxbcBindingKind::Sampler),
        4 => Some(DxbcBindingKind::StructuredUav),
        5 => Some(DxbcBindingKind::BindlessTextureArray),
        6 => Some(DxbcBindingKind::BindlessStorageBufferArray),
        7 => Some(DxbcBindingKind::BindlessSamplerArray),
        8 => Some(DxbcBindingKind::TextureSrvArray),
        9 => Some(DxbcBindingKind::UavCounter),
        10 => Some(DxbcBindingKind::StorageImage),
        11 => Some(DxbcBindingKind::AccelerationStructure),
        12 => Some(DxbcBindingKind::TexelBufferSrv),
        13 => Some(DxbcBindingKind::TexelBufferUav),
        _ => None,
    }
}

fn write_sig_elements(out: &mut Vec<u8>, elems: &[DxbcSignatureElement]) {
    out.extend_from_slice(&(elems.len() as u32).to_le_bytes());
    for e in elems {
        out.extend_from_slice(&(e.semantic_name.len() as u32).to_le_bytes());
        out.extend_from_slice(e.semantic_name.as_bytes());
        out.extend_from_slice(&e.semantic_index.to_le_bytes());
        out.extend_from_slice(&e.system_value_type.to_le_bytes());
        out.extend_from_slice(&e.component_type.to_le_bytes());
        out.extend_from_slice(&e.register.to_le_bytes());
        out.push(e.mask);
        out.push(e.rw_mask);
    }
}

fn read_sig_elements(body: &[u8], cur: &mut usize) -> Option<Vec<DxbcSignatureElement>> {
    let count = read_u32(body, cur)? as usize;
    if count > 4096 {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let name_len = read_u32(body, cur)? as usize;
        if name_len > MAX_ALSP_SIG_NAME_BYTES {
            return None;
        }
        let name_bytes = read_slice(body, cur, name_len)?;
        let semantic_name = String::from_utf8(name_bytes.to_vec()).ok()?;
        let semantic_index = read_u32(body, cur)?;
        let system_value_type = read_u32(body, cur)?;
        let component_type = read_u32(body, cur)?;
        let register = read_u32(body, cur)?;
        let mask = read_u8(body, cur)?;
        let rw_mask = read_u8(body, cur)?;
        out.push(DxbcSignatureElement {
            semantic_name,
            semantic_index,
            system_value_type,
            component_type,
            register,
            mask,
            rw_mask,
        });
    }
    Some(out)
}

fn read_u8(bytes: &[u8], cur: &mut usize) -> Option<u8> {
    let b = *bytes.get(*cur)?;
    *cur += 1;
    Some(b)
}

fn read_u32(bytes: &[u8], cur: &mut usize) -> Option<u32> {
    let end = cur.checked_add(4)?;
    let s = bytes.get(*cur..end)?;
    *cur = end;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_slice<'a>(bytes: &'a [u8], cur: &mut usize, len: usize) -> Option<&'a [u8]> {
    let end = cur.checked_add(len)?;
    let s = bytes.get(*cur..end)?;
    *cur = end;
    Some(s)
}

#[doc(hidden)]
pub fn encode_spirv_blob(
    key_digest: &[u8; 32],
    kind: D3d12ShaderContainerKind,
    compiled: &CompiledDxbcShader,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(128 + compiled.spirv.words.len() * 4);
    out.extend_from_slice(&ALSP_MAGIC);
    out.extend_from_slice(&ALSP_VERSION.to_le_bytes());
    out.extend_from_slice(key_digest);
    out.push(match kind {
        D3d12ShaderContainerKind::DxbcSm5 => 0,
        D3d12ShaderContainerKind::DxilContainer => 1,
        D3d12ShaderContainerKind::DxilRawBitcode => 2,
    });
    out.push(stage_to_code(compiled.stage));
    out.push(match compiled.wave_target {
        WaveTarget::Wave32 => 0,
        WaveTarget::Wave64 => 1,
    });
    out.push(u8::from(compiled.has_dxil));
    out.extend_from_slice(&(compiled.decoded_instruction_count as u32).to_le_bytes());
    out.extend_from_slice(&(compiled.lowered_ir_ops as u32).to_le_bytes());
    for wg in compiled.workgroup_size {
        out.extend_from_slice(&wg.to_le_bytes());
    }
    out.extend_from_slice(&(compiled.bindings.len() as u32).to_le_bytes());
    for b in &compiled.bindings {
        out.push(binding_kind_to_u8(b.kind));
        out.extend_from_slice(&b.register.to_le_bytes());
        out.extend_from_slice(&b.space.to_le_bytes());
        out.extend_from_slice(&b.spirv_binding.to_le_bytes());
        out.extend_from_slice(&b.vec4_count_or_stride.to_le_bytes());
    }
    write_sig_elements(&mut out, &compiled.input_signature);
    write_sig_elements(&mut out, &compiled.output_signature);
    out.extend_from_slice(&(compiled.spirv.words.len() as u32).to_le_bytes());
    for &w in &compiled.spirv.words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    let trailer = sha256(&out);
    out.extend_from_slice(&trailer);
    out
}

#[doc(hidden)]
pub fn decode_spirv_blob(
    bytes: &[u8],
    expected_key: &[u8; 32],
    shader_name: &str,
) -> Option<(D3d12ShaderContainerKind, CompiledDxbcShader)> {
    if bytes.len() < 4 + 4 + 32 + TRAILER_SHA256_BYTES || (bytes.len() as u64) > MAX_ALSP_FILE_BYTES
    {
        return None;
    }
    let body_end = bytes.len() - TRAILER_SHA256_BYTES;
    let body = &bytes[..body_end];
    if sha256(body) != bytes[body_end..] {
        return None;
    }
    let mut cur = 0usize;
    if read_slice(body, &mut cur, 4)? != ALSP_MAGIC {
        return None;
    }
    if read_u32(body, &mut cur)? != ALSP_VERSION {
        return None;
    }
    if read_slice(body, &mut cur, 32)? != expected_key {
        return None;
    }
    let kind = match read_u8(body, &mut cur)? {
        0 => D3d12ShaderContainerKind::DxbcSm5,
        1 => D3d12ShaderContainerKind::DxilContainer,
        2 => D3d12ShaderContainerKind::DxilRawBitcode,
        _ => return None,
    };
    let stage = code_to_stage(read_u8(body, &mut cur)?)?;
    let wave_target = match read_u8(body, &mut cur)? {
        0 => WaveTarget::Wave32,
        1 => WaveTarget::Wave64,
        _ => return None,
    };
    let has_dxil = match read_u8(body, &mut cur)? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let decoded_instruction_count = read_u32(body, &mut cur)? as usize;
    let lowered_ir_ops = read_u32(body, &mut cur)? as usize;
    let workgroup_size = [
        read_u32(body, &mut cur)?,
        read_u32(body, &mut cur)?,
        read_u32(body, &mut cur)?,
    ];
    let binding_count = read_u32(body, &mut cur)? as usize;
    if binding_count > 4096 {
        return None;
    }
    let mut bindings = Vec::with_capacity(binding_count);
    for _ in 0..binding_count {
        let bk = u8_to_binding_kind(read_u8(body, &mut cur)?)?;
        let register = read_u32(body, &mut cur)?;
        let space = read_u32(body, &mut cur)?;
        let spirv_binding = read_u32(body, &mut cur)?;
        let vec4_count_or_stride = read_u32(body, &mut cur)?;
        bindings.push(DxbcSpirvBinding {
            kind: bk,
            register,
            space,
            spirv_binding,
            vec4_count_or_stride,
        });
    }
    let input_signature = read_sig_elements(body, &mut cur)?;
    let output_signature = read_sig_elements(body, &mut cur)?;
    let word_count = read_u32(body, &mut cur)? as usize;
    if !(5..=MAX_ALSP_SPIRV_WORDS).contains(&word_count) {
        return None;
    }
    let word_bytes = read_slice(body, &mut cur, word_count.checked_mul(4)?)?;
    if cur != body.len() {
        return None;
    }
    let mut words = Vec::with_capacity(word_count);
    for chunk in word_bytes.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    let validation = validate_spirv(&words).ok()?;
    Some((
        kind,
        CompiledDxbcShader {
            name: shader_name.to_owned(),
            stage,
            wave_target,
            decoded_instruction_count,
            lowered_ir_ops,
            has_dxil,
            bindings,
            workgroup_size,
            input_signature,
            output_signature,
            spirv: SpirvCompileResult { words, validation },
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3d12_vk_exec::types::D3d12ExecGraphicsPsoSpec;
    use crate::d3d12_vk_exec::D3d12VkExecutor;
    use al_shader::{build_m8_dxil_pixel_dxbc, build_m8_dxil_vertex_dxbc};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn fresh_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("al_rhi_cache_{tag}_{nanos}_{seq}"))
    }

    #[test]
    fn resolve_cache_root_respects_env_and_platform_fallbacks() {
        let tmp = Path::new("/tmp_root");
        assert_eq!(
            resolve_cache_root_from(
                Some("  D:\\CustomCache  "),
                Some("C:\\Users\\Test\\AppData\\Local"),
                Some("/xdg"),
                Some("/home/u"),
                tmp,
                true
            ),
            PathBuf::from("D:\\CustomCache")
        );
        assert_eq!(
            resolve_cache_root_from(Some("   "), Some("C:\\LocalApp"), None, None, tmp, true),
            PathBuf::from("C:\\LocalApp")
                .join("AnotherLayer")
                .join("cache")
        );
        assert_eq!(
            resolve_cache_root_from(
                None,
                None,
                Some("/home/u/.xdg"),
                Some("/home/u"),
                tmp,
                false
            ),
            PathBuf::from("/home/u/.xdg").join("anotherlayer")
        );
        assert_eq!(
            resolve_cache_root_from(None, None, None, Some("/home/u"), tmp, false),
            PathBuf::from("/home/u").join(".cache").join("anotherlayer")
        );
        assert_eq!(
            resolve_cache_root_from(None, None, None, None, tmp, false),
            tmp.join("anotherlayer-cache")
        );
    }

    #[test]
    fn pipeline_cache_roundtrip_and_atomic_overwrite() {
        let dir = fresh_temp_dir("pipe_roundtrip");
        let cache = ExecDiskCache::new(dir.clone());
        let key = PipelineCacheDeviceKey {
            vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 0x8CE0_0001,
            pipeline_cache_uuid: [0xAB; 16],
        };

        let mut stats = ExecCacheStats::default();
        assert!(cache.load_pipeline_cache(&key, &mut stats).is_none());
        assert_eq!(stats.pipeline_cache_disk_misses, 1);

        let v1 = vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9];
        let saved_path = cache
            .save_pipeline_cache_atomic(&key, &v1)
            .expect("save v1");
        assert!(saved_path.exists());

        let loaded1 = cache
            .load_pipeline_cache(&key, &mut stats)
            .expect("load v1");
        assert_eq!(loaded1, v1);
        assert!(stats.pipeline_cache_loaded_from_disk);

        // Atomic overwrite replaces the previous blob cleanly with zero leftover .tmp files.
        let v2 = vec![0xDEu8, 0xAD, 0xBE, 0xEF, 42, 43];
        cache
            .save_pipeline_cache_atomic(&key, &v2)
            .expect("overwrite v2");
        let loaded2 = cache
            .load_pipeline_cache(&key, &mut stats)
            .expect("load v2");
        assert_eq!(loaded2, v2);

        let leftovers: Vec<_> = fs::read_dir(dir.join("pipelines"))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "temp files leaked: {leftovers:?}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pipeline_cache_uuid_and_driver_mismatch_invalidates_cleanly() {
        let dir = fresh_temp_dir("pipe_uuid");
        let cache = ExecDiskCache::new(dir.clone());
        let key_a = PipelineCacheDeviceKey {
            vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 100,
            pipeline_cache_uuid: [0x11; 16],
        };
        let key_diff_uuid = PipelineCacheDeviceKey {
            pipeline_cache_uuid: [0x22; 16],
            ..key_a
        };
        let key_diff_driver = PipelineCacheDeviceKey {
            driver_version: 101,
            ..key_a
        };
        let key_diff_gpu = PipelineCacheDeviceKey {
            vendor_id: 0x1002,
            device_id: 0x73FF,
            ..key_a
        };

        cache
            .save_pipeline_cache_atomic(&key_a, b"pipeline-binary-a")
            .expect("save key_a");

        let mut stats = ExecCacheStats::default();
        assert!(cache
            .load_pipeline_cache(&key_diff_uuid, &mut stats)
            .is_none());
        assert!(cache
            .load_pipeline_cache(&key_diff_driver, &mut stats)
            .is_none());
        assert!(cache
            .load_pipeline_cache(&key_diff_gpu, &mut stats)
            .is_none());

        // Also test tampering/mismatch inside the exact file of key_a (simulating stale payload copy).
        let stale_bytes = encode_pipeline_cache_blob(&key_diff_uuid, b"stale-driver-payload");
        fs::write(cache.pipeline_cache_path(&key_a), stale_bytes).unwrap();
        assert!(cache.load_pipeline_cache(&key_a, &mut stats).is_none());
        assert_eq!(stats.corrupt_evictions, 1);
        assert!(!cache.pipeline_cache_path(&key_a).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pipeline_cache_corrupt_blob_recovers_gracefully() {
        let dir = fresh_temp_dir("pipe_corrupt");
        let cache = ExecDiskCache::new(dir.clone());
        let key = PipelineCacheDeviceKey {
            vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 500,
            pipeline_cache_uuid: [0x55; 16],
        };
        let path = cache
            .save_pipeline_cache_atomic(&key, b"valid-blob")
            .unwrap();

        // Corrupt a payload byte -> must fail SHA-256 verification and evict cleanly.
        let mut raw = fs::read(&path).unwrap();
        let mid = raw.len() / 2;
        raw[mid] ^= 0xFF;
        fs::write(&path, &raw).unwrap();

        let mut stats = ExecCacheStats::default();
        assert!(cache.load_pipeline_cache(&key, &mut stats).is_none());
        assert_eq!(stats.corrupt_evictions, 1);
        assert!(!path.exists());

        // Truncated garbage must also recover cleanly without panicking.
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"BAD!").unwrap();
        assert!(cache.load_pipeline_cache(&key, &mut stats).is_none());
        assert_eq!(stats.corrupt_evictions, 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn spirv_disk_cache_roundtrip_and_corruption_recovery() {
        let dir = fresh_temp_dir("spirv_roundtrip");
        let cache = ExecDiskCache::new(dir.clone());
        let vs_bytes = build_m8_dxil_vertex_dxbc();

        let mut stats = ExecCacheStats::default();
        let (kind1, c1, hit1) = compile_shader_with_exec_cache(
            &cache,
            &mut stats,
            &vs_bytes,
            "run1_vs",
            ExecShaderTarget {
                wave_target: WaveTarget::Wave32,
                local_cache: None,
                device_ids: (0, 0, 0),
                recorder: None,
            },
        )
        .expect("cold compile");
        assert!(!hit1);
        assert_eq!(stats.spirv_cache_misses, 1);
        assert_eq!(stats.spirv_cache_hits, 0);

        // Second compilation with a DIFFERENT shader_name still hits because key excludes runtime name!
        let (kind2, c2, hit2) = compile_shader_with_exec_cache(
            &cache,
            &mut stats,
            &vs_bytes,
            "run2_vs_different_pso_id",
            ExecShaderTarget {
                wave_target: WaveTarget::Wave32,
                local_cache: None,
                device_ids: (0, 0, 0),
                recorder: None,
            },
        )
        .expect("warm hit");
        assert!(hit2);
        assert_eq!(kind1, kind2);
        assert_eq!(c1.spirv.words, c2.spirv.words);
        assert_eq!(c1.bindings, c2.bindings);
        assert_eq!(c1.input_signature, c2.input_signature);
        assert_eq!(stats.spirv_cache_hits, 1);

        // Corrupt the cached .alspv file -> auto-evicts and cleanly recompiles without startup failure!
        let (_, spv_path) = cache.spirv_cache_entry_path(
            DEFAULT_EXEC_SHADER_COMPILER_TAG,
            "vs",
            WaveTarget::Wave32,
            &vs_bytes,
        );
        let mut raw = fs::read(&spv_path).unwrap();
        raw[60] ^= 0xAA;
        fs::write(&spv_path, &raw).unwrap();

        let (_kind3, c3, hit3) = compile_shader_with_exec_cache(
            &cache,
            &mut stats,
            &vs_bytes,
            "run3_recover",
            ExecShaderTarget {
                wave_target: WaveTarget::Wave32,
                local_cache: None,
                device_ids: (0, 0, 0),
                recorder: None,
            },
        )
        .expect("recover recompile");
        assert!(!hit3);
        assert_eq!(c3.spirv.words, c1.spirv.words);
        assert_eq!(stats.corrupt_evictions, 1);
        assert_eq!(stats.spirv_cache_misses, 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_vk_pipeline_cache_cold_vs_warm_roundtrip() {
        let _gpu_guard = crate::gpu_test_lock();
        let dir = fresh_temp_dir("live_vk_pipe");
        let vs_bytes = build_m8_dxil_vertex_dxbc();
        let ps_bytes = build_m8_dxil_pixel_dxbc();

        let (vk_dev1, _dummy) = match VulkanDevice::new_best_hardware_wsi(None) {
            Ok(d) => (d, ()),
            Err(_) => return,
        };
        let mut exec1 = D3d12VkExecutor::new_with_cache_dir(vk_dev1, &dir).expect("exec1");
        assert!(!exec1.cache_stats().pipeline_cache_loaded_from_disk);

        let (pso_spec, _, _) = D3d12ExecGraphicsPsoSpec::from_shader_containers(
            1,
            &vs_bytes,
            Some(&ps_bytes),
            WaveTarget::Wave32,
            Vec::new(),
            3,
            1,
            false,
            0,
            0.0,
            false,
            false,
            2,
            [false; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [0xF; 8],
            1,
            [28; 8],
            0,
            None,
            (0, 0, 0),
            None,
        )
        .expect("pso spec");
        // Compile a pipeline via execute_batch (dummy draw onto 8x8 RT)
        let res_spec = [super::super::types::D3d12ExecResourceSpec {
            id: 1,
            kind: super::super::types::D3d12ExecResourceKind::Texture2D {
                width: 8,
                height: 8,
                mip_levels: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        }];
        exec1
            .execute_batch(
                &res_spec,
                &[],
                &[],
                std::slice::from_ref(&pso_spec),
                &[],
                &[
                    super::super::types::D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![super::super::types::D3d12ExecRenderTarget::mip(1, 0)],
                        dsv: None,
                    },
                    super::super::types::D3d12ExecCommand::DrawInstanced {
                        pso_id: 1,
                        bindings: Vec::new(),
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                ],
                None,
            )
            .expect("cold draw");
        let flushed = exec1.flush_pipeline_cache().expect("flush cache");
        assert!(flushed > 0, "expected non-empty VkPipelineCache blob");
        drop(exec1);

        // Second executor with same cache dir must load the persisted VkPipelineCache from disk!
        let vk_dev2 = VulkanDevice::new_best_hardware_wsi(None).expect("vk2");
        let exec2 = D3d12VkExecutor::new_with_cache_dir(vk_dev2, &dir).expect("exec2");
        assert!(exec2.cache_stats().pipeline_cache_loaded_from_disk);
        assert!(exec2.cache_stats().pipeline_cache_loaded_bytes > 0);
        drop(exec2);

        // Corrupt the saved .alpc file -> third executor must STILL start cleanly without failing!
        let pipe_dir = dir.join("pipelines");
        for entry in fs::read_dir(&pipe_dir).unwrap().filter_map(Result::ok) {
            fs::write(entry.path(), b"corrupt-vk-pipeline-cache").unwrap();
        }
        let vk_dev3 = VulkanDevice::new_best_hardware_wsi(None).expect("vk3");
        let exec3 = D3d12VkExecutor::new_with_cache_dir(vk_dev3, &dir).expect("exec3");
        assert!(!exec3.cache_stats().pipeline_cache_loaded_from_disk);
        assert_eq!(exec3.cache_stats().corrupt_evictions, 1);
        drop(exec3);
        let _ = fs::remove_dir_all(&dir);
    }

    fn make_synthetic_vk_cache_header(
        header_size: u32,
        header_version: u32,
        key: &PipelineCacheDeviceKey,
        extra: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(VK_PIPELINE_CACHE_HEADER_MIN_BYTES + extra.len());
        out.extend_from_slice(&header_size.to_le_bytes());
        out.extend_from_slice(&header_version.to_le_bytes());
        out.extend_from_slice(&key.vendor_id.to_le_bytes());
        out.extend_from_slice(&key.device_id.to_le_bytes());
        out.extend_from_slice(&key.pipeline_cache_uuid);
        out.extend_from_slice(extra);
        out
    }

    #[test]
    fn vk_pipeline_cache_header_validation_rejects_corrupt_and_mismatched_blobs() {
        let key = PipelineCacheDeviceKey {
            vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 560,
            pipeline_cache_uuid: [0x3C; 16],
        };
        let valid = make_synthetic_vk_cache_header(
            32,
            VK_PIPELINE_CACHE_HEADER_VERSION_ONE,
            &key,
            &[1, 2, 3, 4],
        );
        assert!(validate_vk_pipeline_cache_header(&valid, &key));

        // Truncated below 32 bytes.
        assert!(!validate_vk_pipeline_cache_header(&valid[..31], &key));
        assert!(!validate_vk_pipeline_cache_header(&[], &key));

        // headerSize < 32.
        let small_hdr =
            make_synthetic_vk_cache_header(16, VK_PIPELINE_CACHE_HEADER_VERSION_ONE, &key, &[]);
        assert!(!validate_vk_pipeline_cache_header(&small_hdr, &key));

        // headerSize > blob.len().
        let huge_hdr = make_synthetic_vk_cache_header(
            128,
            VK_PIPELINE_CACHE_HEADER_VERSION_ONE,
            &key,
            &[0; 8],
        );
        assert!(!validate_vk_pipeline_cache_header(&huge_hdr, &key));

        // Wrong headerVersion.
        let bad_ver = make_synthetic_vk_cache_header(32, 2, &key, &[]);
        assert!(!validate_vk_pipeline_cache_header(&bad_ver, &key));

        // Vendor ID mismatch.
        let diff_vendor = PipelineCacheDeviceKey {
            vendor_id: 0x1002,
            ..key
        };
        assert!(!validate_vk_pipeline_cache_header(&valid, &diff_vendor));

        // Device ID mismatch.
        let diff_device = PipelineCacheDeviceKey {
            device_id: 0x9999,
            ..key
        };
        assert!(!validate_vk_pipeline_cache_header(&valid, &diff_device));

        // UUID mismatch.
        let diff_uuid = PipelineCacheDeviceKey {
            pipeline_cache_uuid: [0x7E; 16],
            ..key
        };
        assert!(!validate_vk_pipeline_cache_header(&valid, &diff_uuid));
    }

    #[test]
    fn live_vk_pipeline_cache_export_import_merge_and_pixel_parity() {
        let _gpu_guard = crate::gpu_test_lock();
        let dir1 = fresh_temp_dir("vkcache_exp_imp_1");
        let dir2 = fresh_temp_dir("vkcache_exp_imp_2");
        let vs_bytes = build_m8_dxil_vertex_dxbc();
        let ps_bytes = build_m8_dxil_pixel_dxbc();

        let Ok(vk_dev1) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec1 = D3d12VkExecutor::new_with_cache_dir(vk_dev1, &dir1).expect("exec1");
        let (pso_spec, _, _) = D3d12ExecGraphicsPsoSpec::from_shader_containers(
            42,
            &vs_bytes,
            Some(&ps_bytes),
            WaveTarget::Wave32,
            Vec::new(),
            3,
            1,
            false,
            0,
            0.0,
            false,
            false,
            2,
            [false; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [0xF; 8],
            1,
            [28; 8],
            0,
            None,
            (0, 0, 0),
            None,
        )
        .expect("pso spec");
        let resources = [
            super::super::types::D3d12ExecResourceSpec {
                id: 1,
                kind: super::super::types::D3d12ExecResourceKind::Texture2D {
                    width: 8,
                    height: 8,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            super::super::types::D3d12ExecResourceSpec {
                id: 2,
                kind: super::super::types::D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 8,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];
        let cmds = [
            super::super::types::D3d12ExecCommand::ClearRtv {
                resource_id: 1,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            super::super::types::D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![super::super::types::D3d12ExecRenderTarget::mip(1, 0)],
                dsv: None,
            },
            super::super::types::D3d12ExecCommand::DrawInstanced {
                pso_id: 42,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            super::super::types::D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 2,
                dst_offset: 0,
                row_pitch: 256,
                width: 8,
                height: 8,
                src_tex_id: 1,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let out1 = exec1
            .execute_batch(
                &resources,
                &[],
                &[(2, 256 * 8)],
                std::slice::from_ref(&pso_spec),
                &[],
                &cmds,
                None,
            )
            .expect("exec1 render");
        let pixels1 = out1.readback_buffers[0].1.clone();
        let exported = exec1
            .export_vk_pipeline_cache_bytes()
            .expect("export vk pipeline cache");
        assert!(exported.len() >= VK_PIPELINE_CACHE_HEADER_MIN_BYTES);
        assert!(validate_vk_pipeline_cache_header(
            &exported,
            &exec1.pipeline_cache_key
        ));
        drop(exec1);

        // Fresh executor: verify corrupt & UUID-mismatched blobs are rejected cleanly,
        // then import & merge the valid exported blob and assert identical pixels.
        let vk_dev2 = VulkanDevice::new_best_hardware_wsi(None).expect("vk2");
        let mut exec2 = D3d12VkExecutor::new_with_cache_dir(vk_dev2, &dir2).expect("exec2");

        assert!(!exec2
            .import_vk_pipeline_cache_bytes(&exported[..16])
            .expect("truncated import returns false"));
        let mut bad_uuid = exported.clone();
        bad_uuid[16] ^= 0xFF;
        assert!(!exec2
            .import_vk_pipeline_cache_bytes(&bad_uuid)
            .expect("mismatched UUID import returns false"));
        assert!(exec2
            .import_vk_pipeline_cache_bytes(&exported)
            .expect("valid import succeeds"));
        let merged = exec2
            .merge_vk_pipeline_cache_blobs(&[&bad_uuid, &exported])
            .expect("merge filters invalid and merges valid");
        assert_eq!(merged, 1);

        let out2 = exec2
            .execute_batch(
                &resources,
                &[],
                &[(2, 256 * 8)],
                std::slice::from_ref(&pso_spec),
                &[],
                &cmds,
                None,
            )
            .expect("exec2 render");
        assert_eq!(out2.readback_buffers[0].1, pixels1);
        drop(exec2);
        let _ = fs::remove_dir_all(&dir1);
        let _ = fs::remove_dir_all(&dir2);
    }
}
