//! Sandboxed Virtual Filesystem (`VfsRouter`) and Win64 file handle table.
//!
//! Maps guest paths (`T:\`, `D:\`, `/content`) strictly to explicit caller-provided
//! host directories with rigorous traversal (`..`), UNC, device-path, and symlink-escape
//! rejection. Safe for concurrent multi-threaded reads via per-handle synchronization.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-readfile

use al_core::{
    AlError, ErrorKind, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue,
};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Win32 file attribute flags for VFS metadata queries.
pub const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
pub const FILE_ATTRIBUTE_ARCHIVE: u32 = 0x0000_0020;
pub const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
pub const IO_REPARSE_TAG_SYMLINK: u32 = 0xA000_000C;
/// Maximum allowed guest path length in bytes (matching Win32 extended path cap).
pub const MAX_VFS_PATH_LEN: usize = 32_767;
/// Maximum single `read_file` / `read_file_at` buffer allocation (256 MiB).
pub const MAX_VFS_READ_BYTES: usize = 256 * 1024 * 1024;
/// Maximum concurrent open VFS file handles.
pub const MAX_VFS_OPEN_HANDLES: usize = 4_096;
/// Maximum concurrent open VFS directory search handles.
pub const MAX_VFS_FIND_HANDLES: usize = 1_024;
/// Maximum directory entries materialized per search or enumeration snapshot.
pub const MAX_VFS_FIND_ENTRIES: usize = 65_536;
const WINDOWS_TO_UNIX_EPOCH_100NS: u64 = 116_444_736_000_000_000;

/// Opaque Win64-compatible virtual file handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VfsHandle(pub u64);

/// Opaque Win64-compatible search handle returned by `FindFirstFileW`/`A`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VfsFindHandle(pub u64);

/// Metadata entry produced by `FindFirstFileW` / `FindNextFileW`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VfsFindData {
    pub file_name: String,
    pub file_size: u64,
    pub file_attributes: u32,
    pub creation_time_100ns: u64,
    pub last_write_time_100ns: u64,
}

/// Rich directory entry metadata used by `GetFileInformationByHandleEx` and `NtQueryDirectoryFile`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VfsDirEntry {
    pub file_name: String,
    pub file_size: u64,
    pub allocation_size: u64,
    pub file_attributes: u32,
    pub creation_time_100ns: u64,
    pub last_access_time_100ns: u64,
    pub last_write_time_100ns: u64,
    pub ea_size: u32,
    pub file_id: u64,
}

/// Windows directory information struct layout shared by `GetFileInformationByHandleEx`
/// and `NtQueryDirectoryFile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirInfoLayout {
    /// `FILE_DIRECTORY_INFORMATION` (`NtQueryDirectoryFile` class `1`).
    Directory,
    /// `FILE_FULL_DIR_INFO` / `FILE_FULL_DIRECTORY_INFORMATION` (`FileFullDirectoryInfo = 14`, NT `2`).
    FullDirectory,
    /// `FILE_BOTH_DIRECTORY_INFORMATION` (`NtQueryDirectoryFile` class `3`).
    BothDirectory,
    /// `FILE_NAMES_INFORMATION` (`NtQueryDirectoryFile` class `12`).
    Names,
    /// `FILE_ID_BOTH_DIR_INFO` / `FILE_ID_BOTH_DIRECTORY_INFORMATION` (`FileIdBothDirectoryInfo = 10`, NT `37`).
    IdBothDirectory,
    /// `FILE_ID_FULL_DIR_INFORMATION` (`NtQueryDirectoryFile` class `38`).
    IdFullDirectory,
    /// `FILE_ID_EXTD_DIR_INFO` / `FILE_ID_EXTD_DIRECTORY_INFORMATION` (`FileIdExtdDirectoryInfo = 19`, NT `60`).
    IdExtdDirectory,
}

impl DirInfoLayout {
    /// Fixed byte header size preceding the variable-length UTF-16LE `FileName` field.
    #[must_use]
    pub const fn header_size(self) -> usize {
        match self {
            Self::Names => 12,
            Self::Directory => 64,
            Self::FullDirectory => 68,
            Self::IdFullDirectory => 80,
            Self::IdExtdDirectory => 88,
            Self::BothDirectory => 94,
            Self::IdBothDirectory => 104,
        }
    }
}

/// Result of packing directory entries into a caller-supplied Win32/NT buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirPackResult {
    /// Wrote `entries_consumed` entries totaling `bytes_written` bytes.
    Written {
        bytes_written: usize,
        entries_consumed: usize,
    },
    /// Buffer was too small to hold even a single entry starting at `cursor`.
    BufferTooSmall,
    /// `cursor` has already reached the end of the directory listing.
    NoMoreFiles,
}

/// File attribute block produced by `GetFileAttributesExW` / `GetFileAttributesW`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VfsFileAttributeData {
    pub file_attributes: u32,
    pub file_size: u64,
    pub creation_time_100ns: u64,
    pub last_write_time_100ns: u64,
}

/// Seek origin matching Win32 `SetFilePointerEx` (`FILE_BEGIN`, `FILE_CURRENT`, `FILE_END`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeekOrigin {
    Begin = 0,
    Current = 1,
    End = 2,
}

impl SeekOrigin {
    /// Converts a raw Win32 `dwMoveMethod` integer into `SeekOrigin`.
    pub fn try_from_u32(val: u32) -> Result<Self, AlError> {
        match val {
            0 => Ok(Self::Begin),
            1 => Ok(Self::Current),
            2 => Ok(Self::End),
            _ => Err(AlError::invalid_input(
                "hle::vfs",
                format!("invalid SetFilePointerEx move method {val}"),
            )),
        }
    }
}

/// Configured sandbox mount mapping a guest root prefix to a canonicalized host directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VfsMount {
    pub guest_prefix: String,
    pub is_drive_mount: bool,
    pub host_root: PathBuf,
}

#[derive(Debug)]
struct VfsOpenFile {
    guest_path: String,
    host_path: PathBuf,
    file: File,
    cursor: u64,
    size: u64,
}

#[derive(Debug)]
struct FindEnumeratorState {
    entries: Vec<VfsFindData>,
    cursor: usize,
}

/// Optional host-side VFS path overlay callback (e.g. wired from ABI v2 `VFS_OVERLAY` plugins).
///
/// Receives a guest path string and returns `Some(host_path)` to transparently redirect reads
/// and opens to an alternate host file, or `None` to fall through to normal mounted VFS roots.
pub type VfsOverlayResolver = Arc<dyn Fn(&str) -> Option<PathBuf> + Send + Sync>;

/// Thread-safe sandboxed Virtual Filesystem router and open file handle table.
pub struct VfsRouter {
    mounts: RwLock<Vec<VfsMount>>,
    handles: Mutex<BTreeMap<u64, Arc<Mutex<VfsOpenFile>>>>,
    find_handles: Mutex<BTreeMap<u64, FindEnumeratorState>>,
    guest_cwd: RwLock<Option<String>>,
    overlay_resolver: RwLock<Option<VfsOverlayResolver>>,
    next_handle: Arc<AtomicU64>,
}

impl std::fmt::Debug for VfsRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VfsRouter")
            .field("mount_count", &self.mount_count())
            .field("open_handle_count", &self.open_handle_count())
            .field("has_overlay_resolver", &self.has_overlay_resolver())
            .finish()
    }
}

impl Default for VfsRouter {
    fn default() -> Self {
        Self::new(Arc::new(AtomicU64::new(0x1000)))
    }
}

impl VfsRouter {
    /// Creates an empty `VfsRouter` sharing the runtime's handle allocator.
    #[must_use]
    pub fn new(next_handle: Arc<AtomicU64>) -> Self {
        Self {
            mounts: RwLock::new(Vec::new()),
            handles: Mutex::new(BTreeMap::new()),
            find_handles: Mutex::new(BTreeMap::new()),
            guest_cwd: RwLock::new(None),
            overlay_resolver: RwLock::new(None),
            next_handle,
        }
    }

    /// Attaches or clears an optional VFS overlay path resolver (for `VFS_OVERLAY` plugins).
    pub fn set_overlay_resolver(&self, resolver: Option<VfsOverlayResolver>) {
        let mut slot = self
            .overlay_resolver
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *slot = resolver;
    }

    /// Returns `true` when a VFS overlay path resolver is currently attached.
    #[must_use]
    pub fn has_overlay_resolver(&self) -> bool {
        self.overlay_resolver
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }

    /// Queries the attached VFS overlay resolver (if any), rejecting empty, NUL-containing,
    /// or `..`-traversing redirected paths.
    #[must_use]
    pub fn resolve_overlay_path(&self, guest_path: &str) -> Option<PathBuf> {
        let resolver = self
            .overlay_resolver
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()?;
        let redirected = resolver(guest_path)?;
        let raw = redirected.to_string_lossy();
        if raw.trim().is_empty()
            || raw.len() > MAX_VFS_PATH_LEN
            || raw.contains('\0')
            || redirected
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return None;
        }
        Some(redirected)
    }

    /// Records the guest's current working directory so relative guest paths can resolve
    /// safely inside a mounted sandbox root.
    pub fn set_guest_cwd(&self, cwd: &str) {
        let mut slot = self
            .guest_cwd
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let trimmed = cwd.trim();
        *slot = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        };
    }

    /// Returns the guest's current working directory, if one has been recorded.
    #[must_use]
    pub fn guest_cwd(&self) -> Option<String> {
        self.guest_cwd
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Mounts a guest root (`T:\`, `D:\`, `/content`) onto a real host sandbox directory.
    /// Rejects non-directory roots or empty prefixes.
    pub fn mount_root(
        &self,
        guest_prefix: &str,
        host_root: impl AsRef<Path>,
    ) -> Result<(), AlError> {
        let (norm_prefix, is_drive_mount) = normalize_mount_prefix(guest_prefix)?;
        let canonical_root = fs::canonicalize(host_root.as_ref()).map_err(|err| {
            AlError::new(
                ErrorKind::InvalidInput,
                "hle::vfs",
                format!(
                    "failed to canonicalize VFS sandbox root `{}`: {err}",
                    host_root.as_ref().display()
                ),
            )
        })?;
        if !canonical_root.is_dir() {
            return Err(AlError::invalid_input(
                "hle::vfs",
                format!(
                    "VFS sandbox root `{}` is not a directory",
                    canonical_root.display()
                ),
            ));
        }

        let mut mounts = self
            .mounts
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        mounts.retain(|m| m.guest_prefix != norm_prefix);
        mounts.push(VfsMount {
            guest_prefix: norm_prefix,
            is_drive_mount,
            host_root: canonical_root,
        });
        // Match longest mount prefix first.
        mounts.sort_by_key(|a| std::cmp::Reverse(a.guest_prefix.len()));
        Ok(())
    }

    /// Number of configured mount points.
    #[must_use]
    pub fn mount_count(&self) -> usize {
        self.mounts
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Translates a host sandbox path back to its mounted Win32 drive path (`C:\...`, `T:\...`),
    /// picking the most specific drive mount whose `host_root` is a prefix of `host_path`.
    #[must_use]
    pub fn host_to_guest_win32_path(&self, host_path: &Path) -> Option<PathBuf> {
        let canonical = fs::canonicalize(host_path).unwrap_or_else(|_| host_path.to_path_buf());
        let mounts = self
            .mounts
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut best: Option<(&VfsMount, PathBuf)> = None;
        for m in mounts.iter().filter(|m| m.is_drive_mount) {
            if let Ok(rel) = canonical.strip_prefix(&m.host_root) {
                let replace = match &best {
                    Some((prev_m, _)) => {
                        m.host_root.as_os_str().len() > prev_m.host_root.as_os_str().len()
                    }
                    None => true,
                };
                if replace {
                    best = Some((m, rel.to_path_buf()));
                }
            }
        }
        let (mount, rel) = best?;
        let mut out = format!("{}\\", mount.guest_prefix);
        let rel_str = rel.to_string_lossy().replace('/', "\\");
        let trimmed = rel_str.trim_start_matches('\\');
        if !trimmed.is_empty() {
            out.push_str(trimmed);
        }
        Some(PathBuf::from(out))
    }

    /// Number of currently open VFS file handles.
    #[must_use]
    pub fn open_handle_count(&self) -> usize {
        self.handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Resolves `guest_path` strictly inside a mounted sandbox root, rejecting all
    /// `..` traversal, UNC/device prefixes, unmounted drives, and symlink escapes.
    pub fn resolve_guest_path(&self, guest_path: &str) -> Result<(PathBuf, PathBuf), AlError> {
        if guest_path.is_empty() || guest_path.contains('\0') {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "hle::vfs",
                "empty or NUL-containing guest path rejected",
            ));
        }
        if guest_path.len() > MAX_VFS_PATH_LEN {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "hle::vfs",
                format!(
                    "guest path length {} exceeds limit {MAX_VFS_PATH_LEN}",
                    guest_path.len()
                ),
            ));
        }
        if guest_path.starts_with("\\\\") || guest_path.starts_with("//") {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "hle::vfs",
                format!("UNC or device path `{guest_path}` rejected"),
            ));
        }

        let mut normalized = guest_path.replace('\\', "/");
        if normalized.starts_with("//") || is_nt_namespace_prefix(&normalized) {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "hle::vfs",
                format!("UNC or NT device path `{guest_path}` rejected"),
            ));
        }
        let has_drive_prefix = normalized.len() >= 2
            && normalized.as_bytes()[0].is_ascii_alphabetic()
            && normalized.as_bytes()[1] == b':';
        if !has_drive_prefix && !normalized.starts_with('/') {
            let cwd_opt = self
                .guest_cwd
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if let Some(cwd) = cwd_opt {
                if cwd.contains('\0') {
                    return Err(AlError::new(
                        ErrorKind::PolicyViolation,
                        "hle::vfs",
                        "NUL-containing guest_cwd rejected",
                    ));
                }
                let cwd_norm = cwd.replace('\\', "/");
                let cwd_trim = cwd_norm.trim_end_matches('/');
                if cwd_trim.starts_with("//") || is_nt_namespace_prefix(cwd_trim) {
                    return Err(AlError::new(
                        ErrorKind::PolicyViolation,
                        "hle::vfs",
                        "UNC or NT device guest_cwd rejected",
                    ));
                }
                if !cwd_trim.is_empty() {
                    normalized = format!("{cwd_trim}/{normalized}");
                    if normalized.len() > MAX_VFS_PATH_LEN {
                        return Err(AlError::new(
                            ErrorKind::PolicyViolation,
                            "hle::vfs",
                            format!(
                                "resolved guest path length {} exceeds limit {MAX_VFS_PATH_LEN}",
                                normalized.len()
                            ),
                        ));
                    }
                }
            }
        }
        // Reject guest traversal segments before consulting any VFS overlay plugin.
        for seg in normalized.split('/') {
            if seg.is_empty() || seg == "." {
                continue;
            }
            if seg.trim_matches(['.', ' ']).is_empty() || seg.trim_matches(' ') == ".." {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::vfs",
                    format!("path traversal segment rejected in `{guest_path}`"),
                ));
            }
        }

        if let Some(override_host) = self.resolve_overlay_path(guest_path).or_else(|| {
            (normalized != guest_path)
                .then(|| self.resolve_overlay_path(&normalized))
                .flatten()
        }) {
            let resolved_target = if override_host.exists() {
                fs::canonicalize(&override_host).unwrap_or(override_host)
            } else {
                override_host
            };
            let root = resolved_target
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| resolved_target.clone());
            return Ok((root, resolved_target));
        }

        let mounts = self
            .mounts
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut matched: Option<(&VfsMount, &str)> = None;
        for m in mounts.iter() {
            if m.is_drive_mount {
                // Compare as ASCII bytes so multi-byte UTF-8 paths never panic on a
                // non-char-boundary slice at `m.guest_prefix.len()`.
                if normalized
                    .as_bytes()
                    .get(..m.guest_prefix.len())
                    .is_some_and(|p| p.eq_ignore_ascii_case(m.guest_prefix.as_bytes()))
                {
                    let rest = &normalized[m.guest_prefix.len()..];
                    if rest.is_empty() || rest.starts_with('/') {
                        matched = Some((m, rest));
                        break;
                    }
                }
            } else if normalized == m.guest_prefix
                || normalized
                    .strip_prefix(&m.guest_prefix)
                    .is_some_and(|r| r.starts_with('/'))
            {
                let rest = &normalized[m.guest_prefix.len()..];
                matched = Some((m, rest));
                break;
            }
        }

        let Some((mount, rest)) = matched else {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "hle::vfs",
                format!("guest path `{guest_path}` is outside mounted VFS roots"),
            ));
        };

        let mut candidate = mount.host_root.clone();
        for seg in rest.split('/') {
            if seg.is_empty() || seg == "." {
                continue;
            }
            let seg_trimmed = seg.trim_end_matches([' ', '.']);
            if seg_trimmed.is_empty()
                || seg.trim_matches(['.', ' ']).is_empty()
                || seg.trim_matches(' ') == ".."
            {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::vfs",
                    format!("path traversal segment rejected in `{guest_path}`"),
                ));
            }
            if seg.contains(':') {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::vfs",
                    format!("colon/ADS segment rejected in `{guest_path}`"),
                ));
            }
            if is_reserved_win32_device_name(seg) {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::vfs",
                    format!("reserved Win32 device name rejected in `{guest_path}`"),
                ));
            }
            candidate.push(seg);
        }

        // Verify symlink containment against the canonicalized sandbox root.
        let check_target = if candidate.exists() {
            fs::canonicalize(&candidate).map_err(|err| {
                AlError::new(
                    ErrorKind::Io,
                    "hle::vfs",
                    format!("failed to canonicalize `{guest_path}`: {err}"),
                )
            })?
        } else {
            // Reject dangling symlinks (symlink_metadata exists while target does not) so a
            // symlink pointing outside the sandbox cannot slip past parent canonicalization.
            let mut probe = candidate.as_path();
            while !probe.exists() {
                if probe.symlink_metadata().is_ok() {
                    return Err(AlError::new(
                        ErrorKind::PolicyViolation,
                        "hle::vfs",
                        format!("dangling symlink `{guest_path}` rejected by sandbox"),
                    ));
                }
                match probe.parent() {
                    Some(p) => probe = p,
                    None => break,
                }
            }
            let canon_anc = fs::canonicalize(probe).map_err(|err| {
                AlError::new(
                    ErrorKind::Io,
                    "hle::vfs",
                    format!("failed to canonicalize parent of `{guest_path}`: {err}"),
                )
            })?;
            if !canon_anc.starts_with(&mount.host_root) {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::vfs",
                    format!("path `{guest_path}` escapes sandbox root"),
                ));
            }
            candidate
        };

        if !check_target.starts_with(&mount.host_root) {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "hle::vfs",
                format!("symlink or path `{guest_path}` escapes sandbox root"),
            ));
        }

        Ok((mount.host_root.clone(), check_target))
    }

    /// Opens an existing file inside the sandbox (`CreateFileW` / `CreateFileA` shim).
    pub fn create_file(
        &self,
        guest_path: &str,
        wide: bool,
        recorder: &FlightRecorder,
    ) -> Result<VfsHandle, AlError> {
        let start = Instant::now();
        let sym = if wide { "CreateFileW" } else { "CreateFileA" };
        let (_, host_path) = match self.resolve_guest_path(guest_path) {
            Ok(paths) => paths,
            Err(err) => {
                recorder.record_runtime_error(false, "hle::vfs_open", err.message());
                recorder.record_hle_call("KERNEL32.dll", sym, HleCallDisposition::Handled);
                let mut fields = BTreeMap::new();
                fields.insert("denied".to_owned(), TelemetryValue::Bool(true));
                recorder.emit_event(
                    SubsystemDomain::Hle,
                    "hle.vfs_denied",
                    Some(start.elapsed().as_micros() as u64),
                    format!("{sym} denied sandbox escape attempt"),
                    fields,
                );
                return Err(err);
            }
        };

        let file = File::open(&host_path).map_err(|err| {
            recorder.record_runtime_error(false, "hle::vfs_open", &err.to_string());
            AlError::new(
                ErrorKind::Io,
                "hle::vfs",
                format!("unable to open `{guest_path}`: {err}"),
            )
        })?;
        let size = file.metadata()?.len();

        let entry = Arc::new(Mutex::new(VfsOpenFile {
            guest_path: guest_path.to_owned(),
            host_path,
            file,
            cursor: 0,
            size,
        }));
        let handle_id = {
            let mut handles = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if handles.len() >= MAX_VFS_OPEN_HANDLES {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::vfs",
                    format!("open VFS handle cap ({MAX_VFS_OPEN_HANDLES}) reached"),
                ));
            }
            let id = loop {
                let candidate = self.next_handle.fetch_add(1, Ordering::Relaxed);
                if candidate != 0 && candidate != u64::MAX && !handles.contains_key(&candidate) {
                    break candidate;
                }
            };
            handles.insert(id, entry);
            id
        };
        let handle = VfsHandle(handle_id);

        recorder.record_hle_call("KERNEL32.dll", sym, HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("handle".to_owned(), TelemetryValue::U64(handle_id));
        fields.insert("size_bytes".to_owned(), TelemetryValue::U64(size));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.vfs_open",
            Some(start.elapsed().as_micros() as u64),
            format!("{sym} -> handle={handle_id} ({size} B)"),
            fields,
        );
        Ok(handle)
    }

    fn lookup_entry(&self, handle: VfsHandle) -> Result<Arc<Mutex<VfsOpenFile>>, AlError> {
        self.handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle.0)
            .cloned()
            .ok_or_else(|| {
                AlError::invalid_input("hle::vfs", format!("unknown VFS file handle {}", handle.0))
            })
    }

    /// Resolves an open [`VfsHandle`] to its sandbox-validated canonical host path and size.
    pub fn resolve_open_handle(&self, handle: VfsHandle) -> Result<(PathBuf, u64), AlError> {
        let entry = self.lookup_entry(handle)?;
        let guard = entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok((guard.host_path.clone(), guard.size))
    }

    /// Reads up to `max_bytes` sequentially from `handle` (`ReadFile` shim).
    pub fn read_file(
        &self,
        handle: VfsHandle,
        max_bytes: usize,
        recorder: &FlightRecorder,
    ) -> Result<Vec<u8>, AlError> {
        let start = Instant::now();
        let entry = self.lookup_entry(handle)?;
        let mut guard = entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let pos = guard.cursor;
        let remaining = guard.size.saturating_sub(pos);
        let alloc_len = max_bytes.min(remaining.min(MAX_VFS_READ_BYTES as u64) as usize);
        guard.file.seek(SeekFrom::Start(pos))?;
        let mut buf = vec![0u8; alloc_len];
        let n = read_exact_or_eof(&mut guard.file, &mut buf)?;
        buf.truncate(n);
        guard.cursor = guard.cursor.saturating_add(n as u64);

        recorder.record_hle_call("KERNEL32.dll", "ReadFile", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("handle".to_owned(), TelemetryValue::U64(handle.0));
        fields.insert("bytes_read".to_owned(), TelemetryValue::U64(n as u64));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.vfs_read",
            Some(start.elapsed().as_micros() as u64),
            format!("ReadFile(handle={}) -> {n} B", handle.0),
            fields,
        );
        Ok(buf)
    }

    /// Reads up to `max_bytes` at an explicit byte `offset` without disturbing sequential cursor.
    /// Designed for concurrent `XAsync` worker-thread streaming.
    pub fn read_file_at(
        &self,
        handle: VfsHandle,
        offset: u64,
        max_bytes: usize,
        recorder: &FlightRecorder,
    ) -> Result<Vec<u8>, AlError> {
        let start = Instant::now();
        let entry = self.lookup_entry(handle)?;
        let (mut buf, n) = {
            let mut guard = entry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = (&guard.guest_path, &guard.host_path);
            let remaining = guard.size.saturating_sub(offset);
            let alloc_len = max_bytes.min(remaining.min(MAX_VFS_READ_BYTES as u64) as usize);
            let mut buf = vec![0u8; alloc_len];
            let saved_cursor = guard.cursor;
            guard.file.seek(SeekFrom::Start(offset))?;
            let read_res = read_exact_or_eof(&mut guard.file, &mut buf);
            let _ = guard.file.seek(SeekFrom::Start(saved_cursor));
            let n = read_res?;
            (buf, n)
        };
        buf.truncate(n);

        recorder.record_hle_call("KERNEL32.dll", "ReadFile", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("handle".to_owned(), TelemetryValue::U64(handle.0));
        fields.insert("offset".to_owned(), TelemetryValue::U64(offset));
        fields.insert("bytes_read".to_owned(), TelemetryValue::U64(n as u64));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.vfs_read_async",
            Some(start.elapsed().as_micros() as u64),
            format!("AsyncReadFile(handle={}, off={offset}) -> {n} B", handle.0),
            fields,
        );
        Ok(buf)
    }

    /// Queries total byte size (`GetFileSizeEx` shim).
    pub fn get_file_size_ex(
        &self,
        handle: VfsHandle,
        recorder: &FlightRecorder,
    ) -> Result<u64, AlError> {
        let entry = self.lookup_entry(handle)?;
        let size = entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .size;
        recorder.record_hle_call("KERNEL32.dll", "GetFileSizeEx", HleCallDisposition::Handled);
        Ok(size)
    }

    /// Updates file cursor (`SetFilePointerEx` shim).
    pub fn set_file_pointer_ex(
        &self,
        handle: VfsHandle,
        distance: i64,
        origin: SeekOrigin,
        recorder: &FlightRecorder,
    ) -> Result<u64, AlError> {
        let entry = self.lookup_entry(handle)?;
        let mut guard = entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let base: i128 = match origin {
            SeekOrigin::Begin => 0,
            SeekOrigin::Current => i128::from(guard.cursor),
            SeekOrigin::End => i128::from(guard.size),
        };
        let next = base + i128::from(distance);
        if next < 0 {
            return Err(AlError::invalid_input(
                "hle::vfs",
                "SetFilePointerEx cannot seek before offset 0",
            ));
        }
        let next_u64 = u64::try_from(next)
            .map_err(|_| AlError::invalid_input("hle::vfs", "file pointer overflow"))?;
        guard.file.seek(SeekFrom::Start(next_u64))?;
        guard.cursor = next_u64;
        recorder.record_hle_call(
            "KERNEL32.dll",
            "SetFilePointerEx",
            HleCallDisposition::Handled,
        );
        Ok(next_u64)
    }

    /// Closes a VFS file handle if owned by `VfsRouter`.
    pub fn close_handle(&self, handle: VfsHandle, recorder: &FlightRecorder) -> bool {
        let removed = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&handle.0)
            .is_some();
        if removed {
            recorder.record_hle_call("KERNEL32.dll", "CloseHandle", HleCallDisposition::Handled);
        }
        removed
    }

    /// Queries metadata strictly inside the sandbox (`GetFileAttributesExW` / `GetFileAttributesW`).
    pub fn get_file_attributes_ex(
        &self,
        guest_path: &str,
        wide: bool,
        recorder: &FlightRecorder,
    ) -> Result<VfsFileAttributeData, AlError> {
        let sym = if wide {
            "GetFileAttributesExW"
        } else {
            "GetFileAttributesExA"
        };
        let (_root, host_path) = self.resolve_guest_path(guest_path)?;
        let meta = fs::metadata(&host_path).map_err(|err| {
            AlError::new(
                ErrorKind::Io,
                "hle::vfs",
                format!("unable to stat `{guest_path}`: {err}"),
            )
        })?;
        recorder.record_hle_call("KERNEL32.dll", sym, HleCallDisposition::Handled);
        Ok(metadata_to_attr_data(&meta))
    }

    /// Opens a sandbox-jailed directory enumeration (`FindFirstFileW` / `FindFirstFileA`).
    ///
    /// Supports Win32 wildcards (`*`, `?`, `*.*`) in the final path component while
    /// enforcing traversal, drive, UNC, and symlink containment on the directory root.
    pub fn find_first_file(
        &self,
        guest_pattern: &str,
        wide: bool,
        recorder: &FlightRecorder,
    ) -> Result<Option<(VfsFindHandle, VfsFindData)>, AlError> {
        let sym = if wide {
            "FindFirstFileW"
        } else {
            "FindFirstFileA"
        };
        let (dir_guest, file_pattern) = split_guest_dir_and_pattern(guest_pattern)?;
        if !file_pattern.contains('*') && !file_pattern.contains('?') {
            if let Some(override_host) = self.resolve_overlay_path(guest_pattern) {
                if let Ok(meta) = fs::metadata(&override_host) {
                    let attr = metadata_to_attr_data(&meta);
                    let first = VfsFindData {
                        file_name: file_pattern,
                        file_size: attr.file_size,
                        file_attributes: attr.file_attributes,
                        creation_time_100ns: attr.creation_time_100ns,
                        last_write_time_100ns: attr.last_write_time_100ns,
                    };
                    recorder.record_hle_call("KERNEL32.dll", sym, HleCallDisposition::Handled);
                    let handle_id = {
                        let mut find_handles = self
                            .find_handles
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if find_handles.len() >= MAX_VFS_FIND_HANDLES {
                            return Err(AlError::new(
                                ErrorKind::PolicyViolation,
                                "hle::vfs",
                                format!(
                                    "open VFS find handle cap ({MAX_VFS_FIND_HANDLES}) reached"
                                ),
                            ));
                        }
                        let id = self.next_handle.fetch_add(1, Ordering::Relaxed);
                        find_handles.insert(
                            id,
                            FindEnumeratorState {
                                entries: vec![first.clone()],
                                cursor: 1,
                            },
                        );
                        id
                    };
                    return Ok(Some((VfsFindHandle(handle_id), first)));
                }
            }
        }
        let (host_root, host_dir) = self.resolve_guest_path(&dir_guest)?;

        if !host_dir.is_dir() {
            recorder.record_hle_call("KERNEL32.dll", sym, HleCallDisposition::Handled);
            return Ok(None);
        }

        let mut matches = Vec::new();
        for entry_res in fs::read_dir(&host_dir).map_err(|err| {
            AlError::new(
                ErrorKind::Io,
                "hle::vfs",
                format!("read_dir failed for `{dir_guest}`: {err}"),
            )
        })? {
            let entry = match entry_res {
                Ok(e) => e,
                Err(_) => continue,
            };
            let file_name = entry.file_name().to_string_lossy().into_owned();
            if !matches_win32_wildcard(&file_pattern, &file_name) {
                continue;
            }
            // Enforce symlink jail for every enumerated child entry.
            let Ok(canon_child) = fs::canonicalize(entry.path()) else {
                continue;
            };
            if !canon_child.starts_with(&host_root) {
                continue;
            }
            let Ok(meta) = fs::metadata(&canon_child) else {
                continue;
            };
            let attr = metadata_to_attr_data(&meta);
            if matches.len() >= MAX_VFS_FIND_ENTRIES {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::vfs",
                    format!("directory enumeration cap ({MAX_VFS_FIND_ENTRIES}) exceeded"),
                ));
            }
            matches.push(VfsFindData {
                file_name,
                file_size: attr.file_size,
                file_attributes: attr.file_attributes,
                creation_time_100ns: attr.creation_time_100ns,
                last_write_time_100ns: attr.last_write_time_100ns,
            });
        }

        matches.sort_by(|a, b| a.file_name.cmp(&b.file_name));
        recorder.record_hle_call("KERNEL32.dll", sym, HleCallDisposition::Handled);

        let Some(first) = matches.first().cloned() else {
            return Ok(None);
        };

        let handle_id = {
            let mut find_handles = self
                .find_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if find_handles.len() >= MAX_VFS_FIND_HANDLES {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::vfs",
                    format!("open VFS find handle cap ({MAX_VFS_FIND_HANDLES}) reached"),
                ));
            }
            let id = loop {
                let candidate = self.next_handle.fetch_add(1, Ordering::Relaxed);
                if candidate != 0 && candidate != u64::MAX && !find_handles.contains_key(&candidate)
                {
                    break candidate;
                }
            };
            find_handles.insert(
                id,
                FindEnumeratorState {
                    entries: matches,
                    cursor: 1,
                },
            );
            id
        };

        Ok(Some((VfsFindHandle(handle_id), first)))
    }

    /// Advances an open sandbox search handle (`FindNextFileW` / `FindNextFileA`).
    pub fn find_next_file(
        &self,
        handle: VfsFindHandle,
        wide: bool,
        recorder: &FlightRecorder,
    ) -> Result<Option<VfsFindData>, AlError> {
        let sym = if wide {
            "FindNextFileW"
        } else {
            "FindNextFileA"
        };
        let mut guard = self
            .find_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let state = guard.get_mut(&handle.0).ok_or_else(|| {
            AlError::invalid_input("hle::vfs", format!("unknown VFS find handle {}", handle.0))
        })?;
        let next = state.entries.get(state.cursor).cloned();
        if next.is_some() {
            state.cursor += 1;
        }
        recorder.record_hle_call("KERNEL32.dll", sym, HleCallDisposition::Handled);
        Ok(next)
    }

    /// Closes a sandbox search handle (`FindClose`).
    pub fn find_close(&self, handle: VfsFindHandle, recorder: &FlightRecorder) -> bool {
        let removed = self
            .find_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&handle.0)
            .is_some();
        recorder.record_hle_call("KERNEL32.dll", "FindClose", HleCallDisposition::Handled);
        removed
    }
}

fn system_time_to_filetime(t: std::io::Result<SystemTime>) -> u64 {
    t.ok()
        .and_then(|st| st.duration_since(UNIX_EPOCH).ok())
        .map_or(WINDOWS_TO_UNIX_EPOCH_100NS, |d| {
            WINDOWS_TO_UNIX_EPOCH_100NS.saturating_add((d.as_nanos() / 100) as u64)
        })
}

fn metadata_to_attr_data(meta: &fs::Metadata) -> VfsFileAttributeData {
    let attrs = if meta.is_dir() {
        FILE_ATTRIBUTE_DIRECTORY
    } else {
        FILE_ATTRIBUTE_ARCHIVE
    };
    let len = if meta.is_dir() { 0 } else { meta.len() };
    let write_ft = system_time_to_filetime(meta.modified());
    let create_ft = meta
        .created()
        .ok()
        .and_then(|st| st.duration_since(UNIX_EPOCH).ok())
        .map_or(write_ft, |d| {
            WINDOWS_TO_UNIX_EPOCH_100NS.saturating_add((d.as_nanos() / 100) as u64)
        });
    VfsFileAttributeData {
        file_attributes: attrs,
        file_size: len,
        creation_time_100ns: create_ft,
        last_write_time_100ns: write_ft,
    }
}

/// Splits a Win32 search pattern into `(guest_dir, wildcard_pattern)`.
pub fn split_guest_dir_and_pattern(raw_pattern: &str) -> Result<(String, String), AlError> {
    if raw_pattern.len() > MAX_VFS_PATH_LEN {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "hle::vfs",
            format!(
                "FindFirstFile pattern length {} exceeds limit {MAX_VFS_PATH_LEN}",
                raw_pattern.len()
            ),
        ));
    }
    let norm = raw_pattern.trim().replace('\\', "/");
    if norm.is_empty() || norm.contains('\0') {
        return Err(AlError::invalid_input(
            "hle::vfs",
            "FindFirstFile pattern must not be empty",
        ));
    }
    let Some((dir, pat)) = norm.rsplit_once('/') else {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "hle::vfs",
            format!("unmounted relative search pattern `{raw_pattern}` rejected"),
        ));
    };
    if pat.contains(':')
        || (!pat.is_empty() && pat != "." && pat.trim_matches(['.', ' ']).is_empty())
    {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "hle::vfs",
            format!("unsafe search pattern `{raw_pattern}` rejected"),
        ));
    }
    let clean_dir = if dir.ends_with(':') {
        format!("{dir}/")
    } else if dir.is_empty() {
        "/".to_owned()
    } else {
        dir.to_owned()
    };
    let clean_pat = if pat.is_empty() {
        "*".to_owned()
    } else {
        pat.to_owned()
    };
    Ok((clean_dir, clean_pat))
}

/// Evaluates case-insensitive Win32 `*` / `?` wildcard matching against `name`.
#[must_use]
pub fn matches_win32_wildcard(pattern: &str, name: &str) -> bool {
    if pattern == "*" || pattern == "*.*" {
        return true;
    }
    let p: Vec<u8> = pattern.to_ascii_lowercase().into_bytes();
    let s: Vec<u8> = name.to_ascii_lowercase().into_bytes();
    wildcard_dp(&p, &s)
}

fn wildcard_dp(p: &[u8], s: &[u8]) -> bool {
    let (mut pi, mut si) = (0usize, 0usize);
    let mut star_p = None;
    let mut star_s = 0usize;
    while si < s.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == s[si]) {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_p = Some(pi);
            star_s = si;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_s += 1;
            si = star_s;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn read_exact_or_eof(file: &mut File, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut total = 0usize;
    while total < buf.len() {
        let n = file.read(&mut buf[total..])?;
        if n == 0 {
            break;
        }
        total += n;
    }
    Ok(total)
}

fn is_nt_namespace_prefix(norm_slash_path: &str) -> bool {
    let Some(rest) = norm_slash_path.strip_prefix('/') else {
        return false;
    };
    let first_seg = rest.split('/').next().unwrap_or("");
    first_seg == "?"
        || first_seg == "??"
        || first_seg.eq_ignore_ascii_case("device")
        || first_seg.eq_ignore_ascii_case("dosdevices")
        || first_seg.eq_ignore_ascii_case("global??")
}

/// Returns `true` if a path segment refers to a reserved Win32 DOS device name
/// (`CON`, `PRN`, `AUX`, `NUL`, `CONIN$`, `CONOUT$`, `COM1`..`COM9`, `LPT1`..`LPT9`), accounting for
/// ASCII case-insensitivity, extensions, and trailing dots/spaces.
#[must_use]
pub fn is_reserved_win32_device_name(seg: &str) -> bool {
    let trimmed = seg.trim_end_matches([' ', '.']);
    let stem = trimmed
        .split('.')
        .next()
        .unwrap_or("")
        .trim_end_matches(' ');
    let upper = stem.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || matches!(
        upper.as_bytes(),
        [b'C', b'O', b'M', b'1'..=b'9'] | [b'L', b'P', b'T', b'1'..=b'9']
    )
}

/// Normalizes a VFS mount prefix (`T:\` or `/content`) and reports whether it is a drive mount.
pub fn normalize_mount_prefix(raw: &str) -> Result<(String, bool), AlError> {
    if raw.contains('\0') {
        return Err(AlError::invalid_input(
            "hle::vfs",
            "mount guest_prefix must not contain NUL bytes",
        ));
    }
    if raw.len() > MAX_VFS_PATH_LEN {
        return Err(AlError::invalid_input(
            "hle::vfs",
            format!(
                "mount guest_prefix length {} exceeds limit {MAX_VFS_PATH_LEN}",
                raw.len()
            ),
        ));
    }
    let trimmed = raw.trim().replace('\\', "/");
    if trimmed.starts_with("//") {
        return Err(AlError::invalid_input(
            "hle::vfs",
            format!("UNC/device mount prefix `{raw}` rejected"),
        ));
    }
    let stripped = trimmed.trim_end_matches('/');
    if stripped.is_empty() {
        return Err(AlError::invalid_input(
            "hle::vfs",
            "mount guest_prefix must not be empty",
        ));
    }
    let bytes = stripped.as_bytes();
    if bytes.len() == 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Ok((stripped.to_ascii_lowercase(), true));
    }
    if let Some(rest) = stripped.strip_prefix('/') {
        if is_nt_namespace_prefix(stripped) {
            return Err(AlError::invalid_input(
                "hle::vfs",
                format!("NT namespace mount prefix `{raw}` rejected"),
            ));
        }
        for seg in rest.split('/') {
            if seg.is_empty() || seg.trim_matches(['.', ' ']).is_empty() || seg.contains(':') {
                return Err(AlError::invalid_input(
                    "hle::vfs",
                    format!("invalid segment in mount prefix `{raw}`"),
                ));
            }
        }
        return Ok((stripped.to_owned(), false));
    }
    Err(AlError::invalid_input(
        "hle::vfs",
        format!("unsupported mount prefix `{raw}` (expected `T:\\` or `/content`)"),
    ))
}

fn dir_entry_from_metadata(
    file_name: String,
    meta: &fs::Metadata,
    is_symlink: bool,
    _fallback_id: u64,
) -> VfsDirEntry {
    let attr = metadata_to_attr_data(meta);
    let mut file_attributes = attr.file_attributes;
    let mut ea_size = 0u32;
    if is_symlink {
        file_attributes |= FILE_ATTRIBUTE_REPARSE_POINT;
        ea_size = IO_REPARSE_TAG_SYMLINK;
    }
    #[cfg(unix)]
    let file_id = {
        use std::os::unix::fs::MetadataExt;
        meta.ino()
    };
    #[cfg(not(unix))]
    let file_id = _fallback_id;

    let file_size = if meta.is_dir() { 0 } else { attr.file_size };
    let allocation_size = file_size.div_ceil(4096).saturating_mul(4096);
    let last_access_time_100ns = system_time_to_filetime(meta.accessed());
    VfsDirEntry {
        file_name,
        file_size,
        allocation_size,
        file_attributes,
        creation_time_100ns: attr.creation_time_100ns,
        last_access_time_100ns,
        last_write_time_100ns: attr.last_write_time_100ns,
        ea_size,
        file_id,
    }
}

/// Enumerates a host directory (including `.` and `..`, plus sorted child entries),
/// optionally filtered by a case-insensitive Win32 wildcard `pattern`, jailed to `host_dir`.
pub fn enumerate_host_dir_entries(
    host_dir: &Path,
    pattern: Option<&str>,
) -> std::io::Result<Vec<VfsDirEntry>> {
    enumerate_host_dir_entries_in_sandbox(host_dir, host_dir, pattern)
}

/// Enumerates a host directory strictly inside `host_root`, clamping `".."` at `host_root`
/// and skipping symlink children whose canonical targets escape `host_root`.
pub fn enumerate_host_dir_entries_in_sandbox(
    host_root: &Path,
    host_dir: &Path,
    pattern: Option<&str>,
) -> std::io::Result<Vec<VfsDirEntry>> {
    let canon_root = fs::canonicalize(host_root)?;
    let canon_dir = fs::canonicalize(host_dir)?;
    if !canon_dir.starts_with(&canon_root) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "directory escapes sandbox root",
        ));
    }
    let dir_meta = fs::metadata(&canon_dir)?;
    if !dir_meta.is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "path is not a directory",
        ));
    }

    let matches_pat = |name: &str| match pattern {
        Some(pat) if !pat.is_empty() => matches_win32_wildcard(pat, name),
        _ => true,
    };

    let mut entries = Vec::new();
    if matches_pat(".") {
        entries.push(dir_entry_from_metadata(".".to_owned(), &dir_meta, false, 1));
    }
    if matches_pat("..") {
        let parent_meta = if canon_dir == canon_root {
            dir_meta.clone()
        } else {
            canon_dir
                .parent()
                .filter(|p| p.starts_with(&canon_root))
                .and_then(|p| fs::metadata(p).ok())
                .unwrap_or_else(|| dir_meta.clone())
        };
        entries.push(dir_entry_from_metadata(
            "..".to_owned(),
            &parent_meta,
            false,
            2,
        ));
    }

    let mut children = Vec::new();
    let rd = fs::read_dir(&canon_dir)?;
    for (idx, item) in rd.enumerate() {
        let Ok(entry) = item else {
            continue;
        };
        let file_name = entry.file_name().to_string_lossy().into_owned();
        if !matches_pat(&file_name) {
            continue;
        }
        let is_symlink = entry.file_type().is_ok_and(|ft| ft.is_symlink());
        let meta = if is_symlink {
            let Ok(canon_child) = fs::canonicalize(entry.path()) else {
                continue;
            };
            if !canon_child.starts_with(&canon_root) {
                continue;
            }
            fs::metadata(&canon_child)
        } else {
            entry.metadata()
        };
        let Ok(meta) = meta else {
            continue;
        };
        if children.len() >= MAX_VFS_FIND_ENTRIES {
            break;
        }
        children.push(dir_entry_from_metadata(
            file_name,
            &meta,
            is_symlink,
            (idx as u64) + 3,
        ));
    }
    children.sort_by(|a, b| a.file_name.cmp(&b.file_name));
    entries.extend(children);
    Ok(entries)
}

/// Packs directory entries starting at `cursor` into `out_buf` using the requested
/// Win32/NT directory info struct layout (`FILE_ID_BOTH_DIR_INFO`, `FILE_FULL_DIR_INFO`, etc.).
#[must_use]
pub fn pack_dir_info_entries(
    entries: &[VfsDirEntry],
    cursor: usize,
    layout: DirInfoLayout,
    single_entry: bool,
    out_buf: &mut [u8],
) -> DirPackResult {
    if cursor >= entries.len() {
        return DirPackResult::NoMoreFiles;
    }

    let header_size = layout.header_size();
    let mut offset = 0usize;
    let mut written_count = 0usize;
    let mut prev_offset = 0usize;
    let mut prev_end = 0usize;

    for (idx, entry) in entries.iter().enumerate().skip(cursor) {
        let name_units: Vec<u16> = entry.file_name.encode_utf16().collect();
        let name_bytes = name_units.len() * 2;
        let Some(entry_end) = offset
            .checked_add(header_size)
            .and_then(|v| v.checked_add(name_bytes))
        else {
            return DirPackResult::BufferTooSmall;
        };
        if entry_end > out_buf.len() {
            if written_count == 0 {
                return DirPackResult::BufferTooSmall;
            }
            out_buf[prev_offset..prev_offset + 4].copy_from_slice(&0u32.to_le_bytes());
            return DirPackResult::Written {
                bytes_written: prev_end,
                entries_consumed: written_count,
            };
        }

        out_buf[offset..entry_end].fill(0);
        let Some(aligned_next) = entry_end.checked_add(7).map(|v| v & !7) else {
            return DirPackResult::BufferTooSmall;
        };
        let next_off = (aligned_next - offset) as u32;
        out_buf[offset..offset + 4].copy_from_slice(&next_off.to_le_bytes());
        out_buf[offset + 4..offset + 8].copy_from_slice(&(idx as u32).to_le_bytes());

        match layout {
            DirInfoLayout::Names => {
                out_buf[offset + 8..offset + 12]
                    .copy_from_slice(&(name_bytes as u32).to_le_bytes());
            }
            DirInfoLayout::Directory
            | DirInfoLayout::FullDirectory
            | DirInfoLayout::BothDirectory
            | DirInfoLayout::IdBothDirectory
            | DirInfoLayout::IdFullDirectory
            | DirInfoLayout::IdExtdDirectory => {
                out_buf[offset + 8..offset + 16]
                    .copy_from_slice(&entry.creation_time_100ns.to_le_bytes());
                out_buf[offset + 16..offset + 24]
                    .copy_from_slice(&entry.last_access_time_100ns.to_le_bytes());
                out_buf[offset + 24..offset + 32]
                    .copy_from_slice(&entry.last_write_time_100ns.to_le_bytes());
                out_buf[offset + 32..offset + 40]
                    .copy_from_slice(&entry.last_write_time_100ns.to_le_bytes());
                out_buf[offset + 40..offset + 48].copy_from_slice(&entry.file_size.to_le_bytes());
                out_buf[offset + 48..offset + 56]
                    .copy_from_slice(&entry.allocation_size.to_le_bytes());
                out_buf[offset + 56..offset + 60]
                    .copy_from_slice(&entry.file_attributes.to_le_bytes());
                out_buf[offset + 60..offset + 64]
                    .copy_from_slice(&(name_bytes as u32).to_le_bytes());
                match layout {
                    DirInfoLayout::Directory => {}
                    DirInfoLayout::FullDirectory | DirInfoLayout::BothDirectory => {
                        out_buf[offset + 64..offset + 68]
                            .copy_from_slice(&entry.ea_size.to_le_bytes());
                    }
                    DirInfoLayout::IdBothDirectory => {
                        out_buf[offset + 64..offset + 68]
                            .copy_from_slice(&entry.ea_size.to_le_bytes());
                        out_buf[offset + 96..offset + 104]
                            .copy_from_slice(&entry.file_id.to_le_bytes());
                    }
                    DirInfoLayout::IdFullDirectory => {
                        out_buf[offset + 64..offset + 68]
                            .copy_from_slice(&entry.ea_size.to_le_bytes());
                        out_buf[offset + 72..offset + 80]
                            .copy_from_slice(&entry.file_id.to_le_bytes());
                    }
                    DirInfoLayout::IdExtdDirectory => {
                        out_buf[offset + 64..offset + 68]
                            .copy_from_slice(&entry.ea_size.to_le_bytes());
                        out_buf[offset + 68..offset + 72]
                            .copy_from_slice(&entry.ea_size.to_le_bytes());
                        out_buf[offset + 72..offset + 80]
                            .copy_from_slice(&entry.file_id.to_le_bytes());
                    }
                    DirInfoLayout::Names => {}
                }
            }
        }

        let name_start = offset + header_size;
        for (i, u) in name_units.iter().enumerate() {
            out_buf[name_start + i * 2..name_start + i * 2 + 2].copy_from_slice(&u.to_le_bytes());
        }

        written_count += 1;
        prev_offset = offset;
        prev_end = entry_end;

        if single_entry || idx + 1 == entries.len() {
            out_buf[offset..offset + 4].copy_from_slice(&0u32.to_le_bytes());
            return DirPackResult::Written {
                bytes_written: entry_end,
                entries_consumed: written_count,
            };
        }

        let pad_end = aligned_next.min(out_buf.len());
        if pad_end > entry_end {
            out_buf[entry_end..pad_end].fill(0);
        }
        offset = aligned_next;
    }

    out_buf[prev_offset..prev_offset + 4].copy_from_slice(&0u32.to_le_bytes());
    DirPackResult::Written {
        bytes_written: prev_end,
        entries_consumed: written_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "vfs-unit",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    fn make_temp_sandbox(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("al_vfs_{tag}_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn vfs_mounts_reads_seeks_and_blocks_traversal() {
        let sandbox = make_temp_sandbox("basic");
        let sub = sandbox.join("chunks");
        fs::create_dir_all(&sub).unwrap();
        let file_path = sub.join("test.bin");
        fs::write(&file_path, b"0123456789ABCDEF").unwrap();

        let vfs = VfsRouter::default();
        vfs.mount_root("T:\\", &sandbox).unwrap();
        vfs.mount_root("/content", &sandbox).unwrap();

        let rec = test_recorder();
        let h = vfs.create_file("T:\\chunks\\test.bin", true, &rec).unwrap();
        assert_eq!(vfs.get_file_size_ex(h, &rec).unwrap(), 16);

        let pos = vfs
            .set_file_pointer_ex(h, 4, SeekOrigin::Begin, &rec)
            .unwrap();
        assert_eq!(pos, 4);
        assert_eq!(vfs.read_file(h, 6, &rec).unwrap(), b"456789");
        assert_eq!(vfs.read_file_at(h, 10, 6, &rec).unwrap(), b"ABCDEF");
        assert!(vfs.close_handle(h, &rec));
        assert_eq!(vfs.open_handle_count(), 0);

        // Strict path-traversal & host escape denials
        for bad in [
            "T:\\..\\secret.txt",
            "T:/chunks/../../etc/passwd",
            "/content/../escape.bin",
            "\\\\server\\share\\x.bin",
            "C:\\Windows\\System32\\kernel32.dll",
            "T:\\chunks\\bad:stream",
        ] {
            let err = vfs.create_file(bad, false, &rec).unwrap_err();
            assert_eq!(
                err.kind(),
                ErrorKind::PolicyViolation,
                "expected PolicyViolation for {bad}"
            );
        }

        let _ = fs::remove_dir_all(&sandbox);
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn jailed_find_first_next_close_and_get_file_attributes_ex() {
        let rec = test_recorder();
        let sandbox = make_temp_sandbox("find");
        fs::create_dir_all(sandbox.join("shaders")).unwrap();
        fs::write(sandbox.join("shaders/vs_main.spv"), b"spv-vs-12345").unwrap();
        fs::write(sandbox.join("shaders/fs_main.spv"), b"spv-fs-1234567").unwrap();
        fs::write(sandbox.join("shaders/readme.txt"), b"note").unwrap();

        let vfs = VfsRouter::default();
        vfs.mount_root("T:\\", &sandbox).unwrap();

        let attr = vfs
            .get_file_attributes_ex("T:\\shaders\\fs_main.spv", true, &rec)
            .expect("attributes query inside sandbox");
        assert_eq!(attr.file_size, 14);
        assert_eq!(attr.file_attributes, FILE_ATTRIBUTE_ARCHIVE);

        let dir_attr = vfs
            .get_file_attributes_ex("T:\\shaders", true, &rec)
            .expect("directory attributes");
        assert_eq!(dir_attr.file_attributes, FILE_ATTRIBUTE_DIRECTORY);

        let (h_find, first) = vfs
            .find_first_file("T:\\shaders\\*.spv", true, &rec)
            .expect("find succeeds")
            .expect("at least one .spv");
        let second = vfs
            .find_next_file(h_find, true, &rec)
            .expect("second file")
            .expect("two .spv files");
        assert!(vfs.find_next_file(h_find, true, &rec).unwrap().is_none());
        assert!(vfs.find_close(h_find, &rec));
        assert_eq!(
            vec![first.file_name, second.file_name],
            vec!["fs_main.spv".to_owned(), "vs_main.spv".to_owned()]
        );

        // Escape attempts via FindFirstFileW / GetFileAttributesExW must fail with PolicyViolation
        assert_eq!(
            vfs.find_first_file("T:\\..\\*", true, &rec)
                .unwrap_err()
                .kind(),
            ErrorKind::PolicyViolation
        );
        assert_eq!(
            vfs.get_file_attributes_ex("C:\\Windows\\win.ini", true, &rec)
                .unwrap_err()
                .kind(),
            ErrorKind::PolicyViolation
        );

        let _ = fs::remove_dir_all(&sandbox);
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn multibyte_utf8_guest_path_does_not_panic_and_read_file_at_preserves_cursor() {
        let sandbox = make_temp_sandbox("utf8_read_at");
        fs::write(sandbox.join("data.bin"), b"0123456789ABCDEF").unwrap();
        let vfs = VfsRouter::new(Arc::new(AtomicU64::new(200)));
        vfs.mount_root("D:", &sandbox).unwrap();
        let rec = test_recorder();

        // Multi-byte UTF-8 prefix must return PolicyViolation instead of panicking on byte slice.
        assert_eq!(
            vfs.resolve_guest_path("あ/data.bin").unwrap_err().kind(),
            ErrorKind::PolicyViolation
        );

        let h = vfs.create_file("D:\\data.bin", false, &rec).unwrap();
        assert_eq!(vfs.read_file(h, 4, &rec).unwrap(), b"0123");
        assert_eq!(vfs.read_file_at(h, 10, 4, &rec).unwrap(), b"ABCD");
        // Sequential cursor must still be at offset 4.
        assert_eq!(vfs.read_file(h, 4, &rec).unwrap(), b"4567");
        assert!(vfs.close_handle(h, &rec));
        let _ = fs::remove_dir_all(&sandbox);
    }

    #[test]
    fn dir_info_enumeration_and_packing_supports_all_win32_layouts_and_pagination() {
        let dir = make_temp_sandbox("dir_pack");
        fs::create_dir_all(dir.join("sub")).unwrap();
        fs::write(dir.join("in.ts"), b"console.log(42);\n").unwrap();
        fs::write(dir.join("math.ts"), b"export const x = 1;\n").unwrap();

        let entries = enumerate_host_dir_entries(&dir, None).unwrap();
        let names: Vec<&str> = entries.iter().map(|e| e.file_name.as_str()).collect();
        assert_eq!(names, vec![".", "..", "in.ts", "math.ts", "sub"]);
        assert_ne!(entries[0].file_attributes & FILE_ATTRIBUTE_DIRECTORY, 0);
        assert_ne!(entries[4].file_attributes & FILE_ATTRIBUTE_DIRECTORY, 0);
        assert_eq!(entries[2].file_size, 17);

        // Filtered enumeration
        let ts_only = enumerate_host_dir_entries(&dir, Some("*.ts")).unwrap();
        let ts_names: Vec<&str> = ts_only.iter().map(|e| e.file_name.as_str()).collect();
        assert_eq!(ts_names, vec!["in.ts", "math.ts"]);

        // Test all directory layouts for valid alignment, FileNameLength, and NextEntryOffset chain
        for layout in [
            DirInfoLayout::IdBothDirectory,
            DirInfoLayout::FullDirectory,
            DirInfoLayout::IdExtdDirectory,
            DirInfoLayout::BothDirectory,
            DirInfoLayout::Directory,
            DirInfoLayout::IdFullDirectory,
            DirInfoLayout::Names,
        ] {
            let mut buf = vec![0xAAu8; 4096];
            let DirPackResult::Written {
                bytes_written,
                entries_consumed,
            } = pack_dir_info_entries(&entries, 0, layout, false, &mut buf)
            else {
                panic!("expected Written for {layout:?}");
            };
            assert_eq!(entries_consumed, entries.len());
            assert!(bytes_written <= buf.len());

            // Walk NextEntryOffset chain
            let mut off = 0usize;
            let mut decoded = Vec::new();
            loop {
                let next_off = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
                let name_len_off = if layout == DirInfoLayout::Names {
                    8
                } else {
                    60
                };
                let name_len = u32::from_le_bytes(
                    buf[off + name_len_off..off + name_len_off + 4]
                        .try_into()
                        .unwrap(),
                ) as usize;
                let name_start = off + layout.header_size();
                let units: Vec<u16> = buf[name_start..name_start + name_len]
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                decoded.push(String::from_utf16(&units).unwrap());
                if next_off == 0 {
                    break;
                }
                assert_eq!(next_off % 8, 0, "NextEntryOffset must be 8-byte aligned");
                off += next_off;
            }
            assert_eq!(decoded, vec![".", "..", "in.ts", "math.ts", "sub"]);
            assert_eq!(
                pack_dir_info_entries(&entries, entries_consumed, layout, false, &mut buf),
                DirPackResult::NoMoreFiles
            );
        }

        // Test BufferTooSmall and multi-call pagination
        let mut tiny = [0u8; 16];
        assert_eq!(
            pack_dir_info_entries(
                &entries,
                0,
                DirInfoLayout::IdBothDirectory,
                false,
                &mut tiny
            ),
            DirPackResult::BufferTooSmall
        );

        let mut single_buf = vec![0u8; 130]; // fits 1 entry of IdBothDirectory (104 + 10 = 114), not 2
        let mut cursor = 0usize;
        let mut collected = Vec::new();
        loop {
            match pack_dir_info_entries(
                &entries,
                cursor,
                DirInfoLayout::IdBothDirectory,
                false,
                &mut single_buf,
            ) {
                DirPackResult::Written {
                    entries_consumed, ..
                } => {
                    assert_eq!(entries_consumed, 1);
                    let name_len =
                        u32::from_le_bytes(single_buf[60..64].try_into().unwrap()) as usize;
                    let units: Vec<u16> = single_buf[104..104 + name_len]
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    collected.push(String::from_utf16(&units).unwrap());
                    cursor += entries_consumed;
                }
                DirPackResult::NoMoreFiles => break,
                DirPackResult::BufferTooSmall => panic!("unexpected BufferTooSmall"),
            }
        }
        assert_eq!(collected, vec![".", "..", "in.ts", "math.ts", "sub"]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vfs_resolve_relative_path_uses_guest_cwd_and_blocks_escape() {
        let dir = std::env::temp_dir().join(format!("al_vfs_rel_cwd_{}", std::process::id()));
        let sub = dir.join("work");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&sub).expect("create temp sub dir");
        let sample = sub.join("alpha.dat");
        fs::write(&sample, b"abc").expect("write sample");

        let vfs = VfsRouter::new(Arc::new(AtomicU64::new(0x9000)));
        vfs.mount_root("D:\\", &dir).expect("mount D:");

        // Without guest_cwd configured, bare relative paths remain rejected.
        assert_eq!(
            vfs.resolve_guest_path(r"work\alpha.dat")
                .unwrap_err()
                .kind(),
            ErrorKind::PolicyViolation
        );

        // With guest_cwd configured, relative paths resolve safely inside the mounted root.
        vfs.set_guest_cwd(r"D:\work");
        let (_, resolved) = vfs
            .resolve_guest_path(r"alpha.dat")
            .expect("relative path inside cwd should resolve");
        assert_eq!(resolved, fs::canonicalize(&sample).unwrap());

        // Traversal escapes above the mounted root are still rejected.
        assert_eq!(
            vfs.resolve_guest_path(r"..\..\escape.dat")
                .unwrap_err()
                .kind(),
            ErrorKind::PolicyViolation
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vfs_rejects_reserved_devices_mixed_unc_dot_space_and_oversized_paths() {
        let sandbox = make_temp_sandbox("hardening");
        fs::write(sandbox.join("ok.bin"), b"ok").unwrap();
        let vfs = VfsRouter::default();
        vfs.mount_root("T:\\", &sandbox).unwrap();

        // Case-insensitive drive mount & mixed slashes resolve inside sandbox.
        let (root, resolved) = vfs.resolve_guest_path("t:/ok.bin").unwrap();
        assert_eq!(resolved, root.join("ok.bin"));
        assert!(vfs.resolve_guest_path("T:\\ok.bin").is_ok());

        // Extended-length/device/UNC prefixes, mixed slashes, trailing dot/space traversal,
        // reserved Win32 device names, embedded NULs, and oversized paths must all be rejected.
        let oversized = format!("T:\\{}", "a".repeat(MAX_VFS_PATH_LEN));
        let mut rejected: Vec<String> = vec![
            r"\\?\C:\Windows\win.ini".to_owned(),
            r"\\.\PhysicalDrive0".to_owned(),
            r"\/server\share\file.bin".to_owned(),
            r"/\server\share\file.bin".to_owned(),
            "//server/share/file.bin".to_owned(),
            "T:\\\0secret.txt".to_owned(),
            "T:\\sub\\.. \\secret.txt".to_owned(),
            "T:\\sub\\...\\secret.txt".to_owned(),
            "T:\\sub\\. .\\secret.txt".to_owned(),
            "T:\\sub\\. \\secret.txt".to_owned(),
            "T:\\NUL".to_owned(),
            "T:\\nul.txt".to_owned(),
            "T:\\CON. ".to_owned(),
            "T:\\sub\\AUX.dat".to_owned(),
            "T:\\PRN".to_owned(),
            "T:\\COM1".to_owned(),
            "T:\\com9.log".to_owned(),
            "T:\\LPT1".to_owned(),
            "T:\\lpt9.bin".to_owned(),
            "T:relative.txt".to_owned(),
            "Z:\\unmounted.bin".to_owned(),
            oversized,
        ];
        rejected.push(format!("T:\\{}", "b".repeat(MAX_VFS_PATH_LEN + 10)));

        for bad in &rejected {
            let err = vfs
                .resolve_guest_path(bad)
                .expect_err(&format!("expected rejection for {bad:?}"));
            assert_eq!(
                err.kind(),
                ErrorKind::PolicyViolation,
                "expected PolicyViolation for {bad:?}"
            );
        }

        // guest_cwd set to a UNC path must never allow relative path resolution.
        vfs.set_guest_cwd(r"\\server\share");
        assert_eq!(
            vfs.resolve_guest_path("ok.bin").unwrap_err().kind(),
            ErrorKind::PolicyViolation
        );

        // normalize_mount_prefix must reject NUL, UNC, and traversal prefixes.
        for bad_mount in ["//server/share", r"\\?\C:", "/a/../b", "/a\0b", ""] {
            assert!(
                normalize_mount_prefix(bad_mount).is_err(),
                "expected mount prefix error for {bad_mount:?}"
            );
        }

        let _ = fs::remove_dir_all(&sandbox);
    }

    #[test]
    fn fuzz_1000_adversarial_vfs_paths() {
        let sandbox = make_temp_sandbox("fuzz1000");
        let canon_root = fs::canonicalize(&sandbox).unwrap();
        let vfs = VfsRouter::default();
        vfs.mount_root("T:\\", &sandbox).unwrap();
        vfs.mount_root("/content", &sandbox).unwrap();

        let tokens = [
            "T:\\",
            "t:/",
            "/content/",
            "C:\\",
            r"\\?\",
            r"\\.\",
            r"\\srv\sh\",
            r"\/srv\",
            r"/\srv\",
            "..",
            "...",
            ".. ",
            ". ",
            ". .",
            ".",
            "/",
            "\\",
            "\0",
            ":",
            "NUL",
            "nul.txt",
            "CON",
            "AUX. ",
            "PRN",
            "COM1",
            "LPT9.bin",
            "assets",
            "shader.spv",
            "あ",
            "a:b",
        ];

        let mut rng_state = 0x517C_C1B7_2722_0A95u64;
        let mut next_u64 = || -> u64 {
            let mut x = rng_state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            rng_state = x;
            x
        };

        for _ in 0..1_000usize {
            let count = ((next_u64() % 7) + 1) as usize;
            let mut path = String::new();
            for _ in 0..count {
                let idx = (next_u64() as usize) % tokens.len();
                path.push_str(tokens[idx]);
                if next_u64() % 3 == 0 {
                    path.push(if next_u64() % 2 == 0 { '/' } else { '\\' });
                }
            }
            if let Ok((root, resolved)) = vfs.resolve_guest_path(&path) {
                assert_eq!(root, canon_root);
                assert!(
                    resolved.starts_with(&canon_root),
                    "sandbox escape for path `{path}` -> `{}`",
                    resolved.display()
                );
                for comp in resolved.components() {
                    if let Some(s) = comp.as_os_str().to_str() {
                        assert!(
                            !is_reserved_win32_device_name(s),
                            "reserved device leaked for `{path}`: `{s}`"
                        );
                    }
                }
            }
        }

        let _ = fs::remove_dir_all(&sandbox);
    }
}
