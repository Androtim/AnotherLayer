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
use std::time::Instant;

/// Opaque Win64-compatible virtual file handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VfsHandle(pub u64);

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

/// Thread-safe sandboxed Virtual Filesystem router and open file handle table.
#[derive(Debug)]
pub struct VfsRouter {
    mounts: RwLock<Vec<VfsMount>>,
    handles: Mutex<BTreeMap<u64, Arc<Mutex<VfsOpenFile>>>>,
    next_handle: Arc<AtomicU64>,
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
            next_handle,
        }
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
        if guest_path.starts_with("\\\\") || guest_path.starts_with("//") {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "hle::vfs",
                format!("UNC or device path `{guest_path}` rejected"),
            ));
        }

        let normalized = guest_path.replace('\\', "/");
        let mounts = self
            .mounts
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut matched: Option<(&VfsMount, &str)> = None;
        for m in mounts.iter() {
            if m.is_drive_mount {
                if normalized.len() >= m.guest_prefix.len()
                    && normalized[..m.guest_prefix.len()].eq_ignore_ascii_case(&m.guest_prefix)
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
            if seg == ".." || seg.contains("..") && seg.trim_matches('.').is_empty() {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::vfs",
                    format!("path traversal segment `..` rejected in `{guest_path}`"),
                ));
            }
            if seg.contains(':') {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::vfs",
                    format!("colon/ADS segment rejected in `{guest_path}`"),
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
            let mut probe = candidate.as_path();
            while !probe.exists() {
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
        let handle_id = self.next_handle.fetch_add(1, Ordering::Relaxed);
        let handle = VfsHandle(handle_id);

        let entry = Arc::new(Mutex::new(VfsOpenFile {
            guest_path: guest_path.to_owned(),
            host_path,
            file,
            cursor: 0,
            size,
        }));
        self.handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle_id, entry);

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
        guard.file.seek(SeekFrom::Start(pos))?;
        let mut buf = vec![0u8; max_bytes];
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
        let host_path = {
            let guard = entry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = &guard.guest_path;
            guard.host_path.clone()
        };
        let mut f = File::open(&host_path)?;
        f.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0u8; max_bytes];
        let n = read_exact_or_eof(&mut f, &mut buf)?;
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

fn normalize_mount_prefix(raw: &str) -> Result<(String, bool), AlError> {
    let trimmed = raw.trim().replace('\\', "/");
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
    if stripped.starts_with('/') {
        return Ok((stripped.to_owned(), false));
    }
    Err(AlError::invalid_input(
        "hle::vfs",
        format!("unsupported mount prefix `{raw}` (expected `T:\\` or `/content`)"),
    ))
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
}
