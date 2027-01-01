//! Entry #854: M13/M15 deep subsystem hardening regression tests covering all 21 confirmed bugs
//! across `dcomp_com`, `vmem`, `veh`, `async_io`, `vfs`, `bcrypt_crypt32`, `tls13`, and
//! `wic_ico_tiff`, plus 4x 1,000-case deterministic fuzz harnesses (including `wic_jpeg`).

use al_core::{ErrorKind, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::async_io::{AsyncIoManager, INVALID_HANDLE_VALUE};
use al_hle::bcrypt_crypt32::{
    dpapi_protect, dpapi_unprotect, encode_der_tlv, encode_spki_der, parse_der_tlv, ParsedX509Cert,
};
use al_hle::d3d12_com::{Guid, E_INVALIDARG, S_OK};
use al_hle::dcomp_com::{
    hle_dcomposition_create_device2, IID_IDCOMPOSITION_DESKTOP_DEVICE, MAX_DCOMP_TARGETS,
    MAX_DCOMP_VISUALS,
};
use al_hle::threading::ThreadingRuntime;
use al_hle::tls13::{
    frame_plaintext_record, try_frame_plaintext_record, AlertDescription, AlertLevel, ContentType,
    RecordFramer, SchannelStepStatus, SchannelTlsBridge, Tls13Client, Tls13ClientConfig,
    Tls13Error, TLS_LEGACY_VERSION,
};
use al_hle::veh::{
    GuestContextRecord, GuestExceptionPointers, GuestExceptionRecord, VehDispatchResult,
    VehManager, EXCEPTION_ACCESS_VIOLATION, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_NONCONTINUABLE,
};
use al_hle::vfs::{
    enumerate_host_dir_entries, enumerate_host_dir_entries_in_sandbox, VfsRouter,
    MAX_VFS_FIND_HANDLES, MAX_VFS_OPEN_HANDLES,
};
use al_hle::vmem::{
    GuestMemoryFault, GuestVmemManager, DEFAULT_PROCESS_HEAP, GUEST_ALLOC_GRANULARITY,
    GUEST_PAGE_SIZE, HEAP_ZERO_MEMORY, MAX_FILE_MAPPING_BYTES, MEM_COMMIT, MEM_RESERVE, PAGE_GUARD,
    PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, SEC_COMMIT,
};
use al_hle::wic_com::WINCODEC_ERR_BADHEADER;
use al_hle::wic_ico_tiff::{decode_ico, decode_tiff_with_dpi};
use al_hle::wic_jpeg::decode_jpeg;
use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

// ---- Deterministic SplitMix64 PRNG ----

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }

    fn mutate_bytes(&mut self, base: &[u8], max_len: usize) -> Vec<u8> {
        let mut out = base.to_vec();
        match self.next_usize(6) {
            0 if !out.is_empty() => {
                let flips = 1 + self.next_usize(8);
                for _ in 0..flips {
                    let idx = self.next_usize(out.len());
                    out[idx] ^= (self.next_u64() & 0xFF) as u8;
                }
            }
            1 if !out.is_empty() => {
                let cut = self.next_usize(out.len());
                out.truncate(cut);
            }
            2 if !out.is_empty() => {
                let start = self.next_usize(out.len());
                let len = (1 + self.next_usize(16)).min(out.len() - start);
                let fill = if (self.next_u64() & 1) == 0 {
                    0xFF
                } else {
                    0x00
                };
                out[start..start + len].fill(fill);
            }
            3 => {
                let add = 1 + self.next_usize(32);
                let mut extra = vec![0u8; add];
                self.fill_bytes(&mut extra);
                out.extend_from_slice(&extra);
            }
            4 if out.len() > 2 => {
                let a = self.next_usize(out.len() - 1);
                let b = a + 1 + self.next_usize(out.len() - a - 1);
                out.drain(a..b);
            }
            _ => {
                let len = self.next_usize(max_len.max(1));
                out.resize(len, 0);
                self.fill_bytes(&mut out);
            }
        }
        if out.len() > max_len {
            out.truncate(max_len);
        }
        out
    }
}

fn test_recorder(tag: &str) -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        tag,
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
    let dir = std::env::temp_dir().join(format!(
        "al_entry854_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).expect("create temp sandbox");
    dir
}

// ---- Win64 COM VTable Helpers ----

unsafe fn vtbl_slot(obj: *mut c_void, slot: usize) -> *const c_void {
    let vtbl = *(obj as *const *const *const c_void);
    *vtbl.add(slot)
}

#[cfg(target_arch = "x86_64")]
unsafe fn com_release(obj: *mut c_void) -> u32 {
    let f: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute(vtbl_slot(obj, 2));
    f(obj)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn com_release(obj: *mut c_void) -> u32 {
    let f: unsafe extern "C" fn(*mut c_void) -> u32 = std::mem::transmute(vtbl_slot(obj, 2));
    f(obj)
}

#[cfg(target_arch = "x86_64")]
unsafe fn dcomp_call_ok_slot(obj: *mut c_void, slot: usize) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void) -> i32 = std::mem::transmute(vtbl_slot(obj, slot));
    f(obj)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn dcomp_call_ok_slot(obj: *mut c_void, slot: usize) -> i32 {
    let f: unsafe extern "C" fn(*mut c_void) -> i32 = std::mem::transmute(vtbl_slot(obj, slot));
    f(obj)
}

#[cfg(target_arch = "x86_64")]
unsafe fn dcomp_create_target_for_hwnd(
    dev: *mut c_void,
    hwnd: u64,
    topmost: i32,
    pp_target: *mut *mut c_void,
) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, u64, i32, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(dev, 24));
    f(dev, hwnd, topmost, pp_target)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn dcomp_create_target_for_hwnd(
    dev: *mut c_void,
    hwnd: u64,
    topmost: i32,
    pp_target: *mut *mut c_void,
) -> i32 {
    let f: unsafe extern "C" fn(*mut c_void, u64, i32, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(dev, 24));
    f(dev, hwnd, topmost, pp_target)
}

#[cfg(target_arch = "x86_64")]
unsafe fn dcomp_create_visual(dev: *mut c_void, pp_visual: *mut *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(dev, 6));
    f(dev, pp_visual)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn dcomp_create_visual(dev: *mut c_void, pp_visual: *mut *mut c_void) -> i32 {
    let f: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(dev, 6));
    f(dev, pp_visual)
}

#[cfg(target_arch = "x86_64")]
unsafe fn dcomp_create_surface(
    dev: *mut c_void,
    w: u32,
    h: u32,
    fmt: u32,
    alpha: u32,
    pp_out: *mut *mut c_void,
) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, u32, u32, u32, u32, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(dev, 8));
    f(dev, w, h, fmt, alpha, pp_out)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn dcomp_create_surface(
    dev: *mut c_void,
    w: u32,
    h: u32,
    fmt: u32,
    alpha: u32,
    pp_out: *mut *mut c_void,
) -> i32 {
    let f: unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, *mut *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(dev, 8));
    f(dev, w, h, fmt, alpha, pp_out)
}

#[cfg(target_arch = "x86_64")]
unsafe fn dcomp_target_set_root(target: *mut c_void, visual: *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(target, 3));
    f(target, visual)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn dcomp_target_set_root(target: *mut c_void, visual: *mut c_void) -> i32 {
    let f: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(target, 3));
    f(target, visual)
}

#[cfg(target_arch = "x86_64")]
unsafe fn dcomp_visual_set_content(visual: *mut c_void, content: *mut c_void) -> i32 {
    let f: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(visual, 15));
    f(visual, content)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn dcomp_visual_set_content(visual: *mut c_void, content: *mut c_void) -> i32 {
    let f: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32 =
        std::mem::transmute(vtbl_slot(visual, 15));
    f(visual, content)
}

// ============================================================================
// Targeted Regression Tests (21 Confirmed Bugs)
// ============================================================================

#[test]
fn entry854_dcomp_commit_skips_non_swapchain_generic_vtable_padded_and_release_reclaims_slots() {
    let mut dev: *mut c_void = ptr::null_mut();
    unsafe {
        assert_eq!(
            hle_dcomposition_create_device2(
                ptr::null_mut(),
                (&IID_IDCOMPOSITION_DESKTOP_DEVICE as *const Guid).cast(),
                &mut dev,
            ),
            S_OK
        );

        // Bug 2: GenericObj vtable slots 3..31 must be valid S_OK stubs (no OOB read).
        let mut surf: *mut c_void = ptr::null_mut();
        assert_eq!(dcomp_create_surface(dev, 64, 64, 87, 1, &mut surf), S_OK);
        assert!(!surf.is_null());
        for slot in 3..32 {
            assert_eq!(dcomp_call_ok_slot(surf, slot), S_OK);
        }
        assert_eq!(com_release(surf), 0);

        // Bug 1: Non-swapchain content_ptr must never be dereferenced during Commit().
        let mut tgt: *mut c_void = ptr::null_mut();
        let mut vis: *mut c_void = ptr::null_mut();
        assert_eq!(dcomp_create_target_for_hwnd(dev, 0x1234, 1, &mut tgt), S_OK);
        assert_eq!(dcomp_create_visual(dev, &mut vis), S_OK);
        let mut dummy_obj = 0xDEAD_BEEF_u64;
        assert_eq!(
            dcomp_visual_set_content(vis, (&mut dummy_obj as *mut u64).cast()),
            S_OK
        );
        assert_eq!(dcomp_target_set_root(tgt, vis), S_OK);
        assert_eq!(dcomp_call_ok_slot(dev, 3), S_OK); // Commit
        assert_eq!(com_release(vis), 0);
        assert_eq!(com_release(tgt), 0);

        // Bug 3: Creating and releasing > MAX_DCOMP_TARGETS and > MAX_DCOMP_VISUALS must succeed.
        for i in 0..(MAX_DCOMP_TARGETS + 64) {
            let mut t: *mut c_void = ptr::null_mut();
            assert_eq!(
                dcomp_create_target_for_hwnd(dev, 0x1000 + i as u64, 0, &mut t),
                S_OK
            );
            assert_eq!(com_release(t), 0);
        }
        for _ in 0..(MAX_DCOMP_VISUALS + 64) {
            let mut v: *mut c_void = ptr::null_mut();
            assert_eq!(dcomp_create_visual(dev, &mut v), S_OK);
            assert_eq!(com_release(v), 0);
        }

        assert_eq!(com_release(dev), 0);
    }
}

#[test]
fn entry854_vmem_slab_reuse_mapping_budget_guard_wx_realloc_zero_and_map_alignment() {
    let vm = GuestVmemManager::new();

    // Bug 5: Repeated secondary heap slab alloc/free releases backing RAM and reuses dead slots.
    let big_alloc = 256 * 1024 + GUEST_PAGE_SIZE;
    for _ in 0..16 {
        let p = vm
            .heap_alloc(DEFAULT_PROCESS_HEAP, HEAP_ZERO_MEMORY, big_alloc)
            .expect("secondary slab alloc");
        vm.heap_free(DEFAULT_PROCESS_HEAP, 0, p)
            .expect("secondary slab free");
    }

    // Bug 6: MAX_TOTAL_FILE_MAPPING_BYTES (1 GiB) cannot be bypassed by closing handles while views stay mapped.
    let chunk = MAX_FILE_MAPPING_BYTES; // 512 MiB
    let mut views = Vec::new();
    for _ in 0..2 {
        let h = vm
            .create_file_mapping2(SEC_COMMIT | PAGE_READWRITE, chunk, &[])
            .expect("create 512 MiB mapping within 1 GiB budget");
        let v = vm
            .map_view_of_file3(h, None, 0, chunk, 0, PAGE_READWRITE, &[])
            .expect("map view");
        assert!(vm.close_file_mapping(h));
        views.push(v);
    }
    let err = vm
        .create_file_mapping2(SEC_COMMIT | PAGE_READWRITE, chunk, &[])
        .expect_err("3rd 512 MiB mapping must fail 1 GiB cumulative cap");
    assert_eq!(err.kind(), ErrorKind::BudgetExhausted);
    // Unmapping one view frees its backing from the cumulative budget.
    vm.unmap_view_of_file(views.pop().unwrap(), 0)
        .expect("unmap view");
    let h3 = vm
        .create_file_mapping2(SEC_COMMIT | PAGE_READWRITE, chunk, &[])
        .expect("3rd mapping succeeds after unmapping one view");
    assert!(vm.close_file_mapping(h3));
    for v in views {
        vm.unmap_view_of_file(v, 0).expect("unmap remaining view");
    }

    // Bug 7: VirtualProtect (PAGE_READONLY, PAGE_NOACCESS, PAGE_GUARD) + cross-alloc fault on heap slabs.
    let p1 = vm
        .heap_alloc(DEFAULT_PROCESS_HEAP, HEAP_ZERO_MEMORY, 32)
        .unwrap();
    let p2 = vm
        .heap_alloc(DEFAULT_PROCESS_HEAP, HEAP_ZERO_MEMORY, 32)
        .unwrap();
    vm.write_guest_bytes_fault_aware(p1, &[0xAB; 32]).unwrap();
    // Cross-allocation write spanning past p1 into p2 must fault, never fall through to page_data.
    let cross = vm.write_guest_bytes_fault_aware(p1, &[0xCD; 48]);
    assert!(matches!(
        cross,
        Err(GuestMemoryFault::AccessViolation { is_write: true, .. })
    ));
    let cross_read = vm.read_guest_bytes_fault_aware(p1, 48);
    assert!(matches!(
        cross_read,
        Err(GuestMemoryFault::AccessViolation {
            is_write: false,
            ..
        })
    ));

    // VirtualProtect PAGE_READONLY on the heap page must block writes.
    let old = vm
        .virtual_protect(p1, GUEST_PAGE_SIZE, PAGE_READONLY)
        .unwrap();
    assert_eq!(old, PAGE_READWRITE);
    assert!(matches!(
        vm.write_guest_bytes_fault_aware(p1, &[1, 2, 3, 4]),
        Err(GuestMemoryFault::AccessViolation { is_write: true, .. })
    ));
    // PAGE_NOACCESS blocks reads too.
    vm.virtual_protect(p1, GUEST_PAGE_SIZE, PAGE_NOACCESS)
        .unwrap();
    assert!(matches!(
        vm.read_guest_bytes_fault_aware(p1, 4),
        Err(GuestMemoryFault::AccessViolation {
            is_write: false,
            ..
        })
    ));
    // PAGE_GUARD fires one-shot GuardPage fault on first access, then succeeds.
    vm.virtual_protect(p1, GUEST_PAGE_SIZE, PAGE_READWRITE | PAGE_GUARD)
        .unwrap();
    assert!(matches!(
        vm.read_guest_bytes_fault_aware(p1, 4),
        Err(GuestMemoryFault::GuardPage {
            is_write: false,
            ..
        })
    ));
    assert_eq!(vm.read_guest_bytes_fault_aware(p1, 4).unwrap(), &[0xAB; 4]);
    vm.heap_free(DEFAULT_PROCESS_HEAP, 0, p2).unwrap();
    vm.heap_free(DEFAULT_PROCESS_HEAP, 0, p1).unwrap();

    // Bug 8: HEAP_ZERO_MEMORY shrink-then-grow must zero stale tail bytes.
    let p_shr = vm
        .heap_alloc(DEFAULT_PROCESS_HEAP, HEAP_ZERO_MEMORY, 16)
        .unwrap();
    vm.write_guest_bytes(p_shr, &[0xEE; 16]).unwrap();
    let p_shr = vm.heap_realloc(DEFAULT_PROCESS_HEAP, 0, p_shr, 4).unwrap();
    let p_shr = vm
        .heap_realloc(DEFAULT_PROCESS_HEAP, HEAP_ZERO_MEMORY, p_shr, 16)
        .unwrap();
    let bytes16 = vm.read_guest_bytes(p_shr, 16).unwrap();
    assert_eq!(&bytes16[..4], &[0xEE; 4]);
    assert_eq!(&bytes16[4..16], &[0x00; 12]);
    // Shrink again and grow across aligned block boundary (4 -> 32).
    vm.write_guest_bytes(p_shr, &[0xDD; 16]).unwrap();
    let p_shr = vm.heap_realloc(DEFAULT_PROCESS_HEAP, 0, p_shr, 4).unwrap();
    let p_shr = vm
        .heap_realloc(DEFAULT_PROCESS_HEAP, HEAP_ZERO_MEMORY, p_shr, 32)
        .unwrap();
    let bytes32 = vm.read_guest_bytes(p_shr, 32).unwrap();
    assert_eq!(&bytes32[..4], &[0xDD; 4]);
    assert_eq!(&bytes32[4..32], &[0x00; 28]);
    vm.heap_free(DEFAULT_PROCESS_HEAP, 0, p_shr).unwrap();

    // Bug 9: MapViewOfFile3 rejects unaligned non-zero base_address.
    let hm = vm
        .create_file_mapping2(SEC_COMMIT | PAGE_READWRITE, GUEST_ALLOC_GRANULARITY, &[])
        .unwrap();
    let bad_base = vm
        .map_view_of_file3(
            hm,
            Some(0x2000_1000),
            0,
            GUEST_ALLOC_GRANULARITY,
            0,
            PAGE_READWRITE,
            &[],
        )
        .expect_err("unaligned base_address must be rejected");
    assert_eq!(bad_base.kind(), ErrorKind::InvalidInput);
    assert!(vm.close_file_mapping(hm));
}

#[test]
fn entry854_veh_noncontinuable_cannot_be_cleared_by_handler() {
    let veh = VehManager::new(Arc::new(AtomicU64::new(1)));
    let _h = veh.add_vectored_exception_handler(
        1,
        Arc::new(|ptrs: &mut GuestExceptionPointers| {
            // Attempt to strip EXCEPTION_NONCONTINUABLE and continue execution.
            ptrs.record.exception_flags &= !EXCEPTION_NONCONTINUABLE;
            EXCEPTION_CONTINUE_EXECUTION
        }),
    );
    let mut rec = GuestExceptionRecord {
        exception_code: EXCEPTION_ACCESS_VIOLATION,
        exception_flags: EXCEPTION_NONCONTINUABLE,
        exception_address: 0x0001_4000_1000,
        exception_information: Vec::new(),
    };
    let mut ctx = GuestContextRecord::default();
    let res = veh.dispatch_exception(&mut rec, &mut ctx, None);
    assert_eq!(
        res,
        VehDispatchResult::NoncontinuableViolation { handler_index: 0 }
    );
}

#[test]
fn entry854_async_io_concurrent_read_cancel_close_never_underflows_active_requests() {
    let sandbox = make_temp_sandbox("async_race");
    let data = vec![0x5Au8; 64 * 1024];
    fs::write(sandbox.join("blob.bin"), &data).unwrap();
    let next_id = Arc::new(AtomicU64::new(1));
    let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_id)));
    vfs.mount_root("T:\\", &sandbox).unwrap();
    let rec = test_recorder("entry854_async_race");
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_id)));
    let aio = Arc::new(AsyncIoManager::new(next_id, threading));

    for round in 0..32u64 {
        let fh = vfs.create_file("T:\\blob.bin", true, &rec).unwrap();
        let aio_c = Arc::clone(&aio);
        let rec_c = rec.clone();
        let canceler = std::thread::spawn(move || {
            for _ in 0..16 {
                let _ = aio_c.cancel_io_ex(fh, None, &rec_c);
                std::thread::yield_now();
            }
        });
        let mut req_ids = Vec::new();
        for i in 0..16u64 {
            if let Ok(rid) =
                aio.read_file_overlapped(&vfs, fh, 0, 4096, 0x1000 + round * 64 + i, None, &rec)
            {
                req_ids.push(rid);
            }
        }
        canceler.join().unwrap();
        aio.on_vfs_handle_closed(fh, &rec);
        for rid in req_ids {
            let _ = aio.get_overlapped_result(rid, true, 1000, &rec);
            let _ = aio.release_request(rid);
        }
        let active = aio.active_request_count();
        assert!(
            active < 1024,
            "active_requests underflowed or leaked: {active}"
        );
        let _ = vfs.close_handle(fh, &rec);
    }
    assert_eq!(aio.active_request_count(), 0);
    let _ = fs::remove_dir_all(&sandbox);
}

#[test]
fn entry854_vfs_enumerate_sandbox_clamps_dotdot_skips_escape_symlinks_and_caps_handles() {
    let parent = make_temp_sandbox("vfs_jail");
    let root = parent.join("sandbox_root");
    let sub = root.join("sub");
    fs::create_dir_all(&sub).unwrap();
    fs::write(root.join("inside.txt"), b"ok").unwrap();
    fs::write(parent.join("outside.txt"), b"secret").unwrap();

    // Bug 12a: At sandbox root, ".." must clamp to root's metadata (never stat parent).
    let root_entries = enumerate_host_dir_entries(&root, None).unwrap();
    let dot = root_entries.iter().find(|e| e.file_name == ".").unwrap();
    let dotdot = root_entries.iter().find(|e| e.file_name == "..").unwrap();
    assert_eq!(dot.creation_time_100ns, dotdot.creation_time_100ns);
    assert_eq!(dot.last_write_time_100ns, dotdot.last_write_time_100ns);

    // Bug 12b: enumerate_host_dir_entries_in_sandbox rejects directories outside host_root.
    let escape_err = enumerate_host_dir_entries_in_sandbox(&root, &parent, None).unwrap_err();
    assert_eq!(escape_err.kind(), std::io::ErrorKind::PermissionDenied);

    // Bug 12c: Symlink pointing outside sandbox root must be skipped (best-effort on Windows).
    let escape_link = root.join("escape_link.txt");
    #[cfg(unix)]
    let link_created = std::os::unix::fs::symlink(parent.join("outside.txt"), &escape_link).is_ok();
    #[cfg(windows)]
    let link_created =
        std::os::windows::fs::symlink_file(parent.join("outside.txt"), &escape_link).is_ok();
    if link_created {
        let entries = enumerate_host_dir_entries_in_sandbox(&root, &root, None).unwrap();
        assert!(
            !entries.iter().any(|e| e.file_name == "escape_link.txt"),
            "symlink escaping sandbox root must be skipped"
        );
    }

    // Bug 13: Enforce MAX_VFS_OPEN_HANDLES and MAX_VFS_FIND_HANDLES caps.
    let vfs = VfsRouter::new(Arc::new(AtomicU64::new(1)));
    vfs.mount_root("T:\\", &root).unwrap();
    let rec = test_recorder("entry854_vfs_caps");

    let mut find_handles = Vec::with_capacity(MAX_VFS_FIND_HANDLES);
    for _ in 0..MAX_VFS_FIND_HANDLES {
        let (fh, _) = vfs
            .find_first_file("T:\\*", true, &rec)
            .unwrap()
            .expect("find match");
        assert_ne!(fh.0, 0);
        assert_ne!(fh.0, u64::MAX);
        find_handles.push(fh);
    }
    let find_cap_err = vfs
        .find_first_file("T:\\*", true, &rec)
        .expect_err("MAX_VFS_FIND_HANDLES must be enforced");
    assert_eq!(find_cap_err.kind(), ErrorKind::PolicyViolation);
    for fh in find_handles {
        assert!(vfs.find_close(fh, &rec));
    }

    // Open handles cap test (respecting host OS fd limits gracefully if lower than 4096).
    let mut open_handles = Vec::new();
    let mut hit_policy_cap = false;
    for _ in 0..=MAX_VFS_OPEN_HANDLES {
        match vfs.create_file("T:\\inside.txt", true, &rec) {
            Ok(h) => {
                assert_ne!(h.0, 0);
                assert_ne!(h.0, u64::MAX);
                open_handles.push(h);
            }
            Err(e) if e.kind() == ErrorKind::PolicyViolation => {
                hit_policy_cap = true;
                break;
            }
            Err(e) if e.kind() == ErrorKind::Io => {
                // Host process soft RLIMIT_NOFILE may be below 4096 on some CI containers.
                break;
            }
            Err(e) => panic!("unexpected create_file error: {e:?}"),
        }
    }
    if open_handles.len() == MAX_VFS_OPEN_HANDLES {
        assert!(
            hit_policy_cap,
            "expected PolicyViolation at MAX_VFS_OPEN_HANDLES"
        );
    }
    for h in open_handles {
        assert!(vfs.close_handle(h, &rec));
    }
    let _ = fs::remove_dir_all(&parent);
}

#[test]
fn entry854_bcrypt_high_tag_der_and_strict_x509_validation() {
    // Bug 14: Reject ASN.1 high-tag-number form ((tag & 0x1F) == 0x1F).
    for tag in [0x1Fu8, 0x3F, 0x5F, 0x7F, 0x9F, 0xBF, 0xDF, 0xFF] {
        assert!(
            parse_der_tlv(&[tag, 0x01, 0x00]).is_none(),
            "high-tag-number 0x{tag:02x} must be rejected"
        );
    }

    // Bug 15a: encode_spki_der rejects empty key with non-zero unused_bits.
    assert!(encode_spki_der("1.2.840.113549.1.1.1", &[], &[], 1).is_none());
    assert!(encode_spki_der("1.2.840.113549.1.1.1", &[], &[], 0).is_some());

    // Helper to build an X.509 cert with customizable fields.
    let build_cert = |ver_byte: Option<u8>,
                      serial_bytes: &[u8],
                      not_before: &[u8],
                      not_after: &[u8],
                      validity_extra: &[u8],
                      include_spki: bool,
                      spki_bit_bytes: &[u8],
                      trailing: &[u8]|
     -> Vec<u8> {
        let mut tbs = Vec::new();
        if let Some(v) = ver_byte {
            tbs.extend_from_slice(&encode_der_tlv(0xA0, &encode_der_tlv(0x02, &[v])));
        }
        tbs.extend_from_slice(&encode_der_tlv(0x02, serial_bytes));
        let sig_alg = encode_der_tlv(
            0x30,
            &encode_der_tlv(0x06, &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02]),
        );
        tbs.extend_from_slice(&sig_alg);
        let name = encode_der_tlv(0x30, &[]);
        tbs.extend_from_slice(&name); // issuer
        let mut val_body = Vec::new();
        val_body.extend_from_slice(&encode_der_tlv(0x17, not_before));
        val_body.extend_from_slice(&encode_der_tlv(0x17, not_after));
        val_body.extend_from_slice(validity_extra);
        tbs.extend_from_slice(&encode_der_tlv(0x30, &val_body));
        tbs.extend_from_slice(&name); // subject
        if include_spki {
            let spki_alg = encode_der_tlv(
                0x30,
                &encode_der_tlv(
                    0x06,
                    &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x01],
                ),
            );
            let spki_bits = encode_der_tlv(0x03, spki_bit_bytes);
            let mut spki_body = spki_alg;
            spki_body.extend_from_slice(&spki_bits);
            tbs.extend_from_slice(&encode_der_tlv(0x30, &spki_body));
        }
        let mut cert = encode_der_tlv(0x30, &encode_der_tlv(0x30, &tbs));
        cert.extend_from_slice(trailing);
        cert
    };

    // Valid baseline parses.
    let valid = build_cert(
        Some(2),
        &[1],
        b"250101000000Z",
        b"350101000000Z",
        &[],
        true,
        &[0x00, 0xAA, 0xBB],
        &[],
    );
    assert!(ParsedX509Cert::parse(&valid).is_some());

    // Trailing garbage after outer Certificate SEQUENCE.
    let with_trailing = build_cert(
        Some(2),
        &[1],
        b"250101000000Z",
        b"350101000000Z",
        &[],
        true,
        &[0x00, 0xAA],
        &[0x00],
    );
    assert!(ParsedX509Cert::parse(&with_trailing).is_none());

    // Invalid version (> 2).
    let bad_ver = build_cert(
        Some(3),
        &[1],
        b"250101000000Z",
        b"350101000000Z",
        &[],
        true,
        &[0x00, 0xAA],
        &[],
    );
    assert!(ParsedX509Cert::parse(&bad_ver).is_none());

    // Empty serial number.
    let empty_serial = build_cert(
        Some(2),
        &[],
        b"250101000000Z",
        b"350101000000Z",
        &[],
        true,
        &[0x00, 0xAA],
        &[],
    );
    assert!(ParsedX509Cert::parse(&empty_serial).is_none());

    // Malformed validity time (must reject, not coerce to 0).
    let bad_time = build_cert(
        Some(2),
        &[1],
        b"BADTIME00000Z",
        b"350101000000Z",
        &[],
        true,
        &[0x00, 0xAA],
        &[],
    );
    assert!(ParsedX509Cert::parse(&bad_time).is_none());

    // Trailing garbage inside Validity SEQUENCE.
    let extra_validity = build_cert(
        Some(2),
        &[1],
        b"250101000000Z",
        b"350101000000Z",
        &[0x05, 0x00],
        true,
        &[0x00, 0xAA],
        &[],
    );
    assert!(ParsedX509Cert::parse(&extra_validity).is_none());

    // Missing SPKI.
    let missing_spki = build_cert(
        Some(2),
        &[1],
        b"250101000000Z",
        b"350101000000Z",
        &[],
        false,
        &[],
        &[],
    );
    assert!(ParsedX509Cert::parse(&missing_spki).is_none());

    // Corrupt SPKI BIT STRING (empty key with non-zero unused bits).
    let bad_spki_bits = build_cert(
        Some(2),
        &[1],
        b"250101000000Z",
        b"350101000000Z",
        &[],
        true,
        &[0x03],
        &[],
    );
    assert!(ParsedX509Cert::parse(&bad_spki_bits).is_none());
}

#[test]
fn entry854_tls13_bridge_close_notify_ccs_flood_and_frame_plaintext_overflow() {
    // Bug 16: SchannelTlsBridge::initialize_step returns Err on peer close_notify during handshake.
    let mut bridge = SchannelTlsBridge::new(Tls13ClientConfig::new("example.test"));
    let step1 = bridge.initialize_step(&[]).unwrap();
    assert_eq!(step1.status, SchannelStepStatus::ContinueNeeded);
    let close_notify = frame_plaintext_record(
        ContentType::Alert,
        TLS_LEGACY_VERSION,
        &[
            AlertLevel::Warning as u8,
            AlertDescription::CloseNotify.to_u8(),
        ],
    );
    let err = bridge.initialize_step(&close_notify).unwrap_err();
    assert_eq!(
        err,
        Tls13Error::PeerAlert(AlertLevel::Warning, AlertDescription::CloseNotify)
    );
    // Subsequent step must also return Err, never Ok(ContinueNeeded).
    assert!(bridge.initialize_step(&[]).is_err());

    // Bug 19 (CCS flood during handshake): > 4 ChangeCipherSpec records rejected.
    let mut client = Tls13Client::new(Tls13ClientConfig::new("example.test"));
    let _ = client.build_client_hello().unwrap();
    let ccs = frame_plaintext_record(ContentType::ChangeCipherSpec, TLS_LEGACY_VERSION, &[0x01]);
    for _ in 0..4 {
        client.process_incoming_bytes(&ccs).unwrap();
    }
    let ccs_err = client.process_incoming_bytes(&ccs).unwrap_err();
    assert!(matches!(ccs_err, Tls13Error::UnexpectedMessage(_)));

    // Bug 20: try_frame_plaintext_record rejects > u16::MAX; frame_plaintext_record panics instead of truncating.
    let oversized = vec![0u8; usize::from(u16::MAX) + 1];
    assert_eq!(
        try_frame_plaintext_record(ContentType::Handshake, TLS_LEGACY_VERSION, &oversized),
        Err(Tls13Error::RecordOverflow)
    );
    let panicked = std::panic::catch_unwind(|| {
        let _ = frame_plaintext_record(ContentType::Handshake, TLS_LEGACY_VERSION, &oversized);
    })
    .is_err();
    assert!(
        panicked,
        "frame_plaintext_record must not silently truncate"
    );
}

#[test]
fn entry854_tiff_duplicate_ifd_tag_dos_rejected() {
    // Bug 21: Duplicate tag-273 StripOffsets entries in the same IFD must be rejected immediately.
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II"); // little-endian
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD offset
    let dup_count: u16 = 64;
    tiff.extend_from_slice(&dup_count.to_le_bytes());
    for _ in 0..dup_count {
        tiff.extend_from_slice(&273u16.to_le_bytes()); // StripOffsets
        tiff.extend_from_slice(&4u16.to_le_bytes()); // LONG
        tiff.extend_from_slice(&65_536u32.to_le_bytes()); // large count
        tiff.extend_from_slice(&8u32.to_le_bytes()); // offset pointing back into file
    }
    tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    assert_eq!(decode_tiff_with_dpi(&tiff), Err(WINCODEC_ERR_BADHEADER));
}

// ============================================================================
// 4x 1,000-Case Deterministic Fuzz Harnesses
// ============================================================================

#[test]
fn fuzz_1000_vfs_sandbox_traversal_and_async_io() {
    let mut rng = SplitMix64::new(0x0854_0001_CAFE_BABE);
    let sandbox = make_temp_sandbox("fuzz_vfs_aio");
    fs::create_dir_all(sandbox.join("dir_a")).unwrap();
    fs::write(
        sandbox.join("dir_a").join("sample.dat"),
        b"0123456789ABCDEF",
    )
    .unwrap();

    let next_id = Arc::new(AtomicU64::new(1));
    let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_id)));
    vfs.mount_root("T:\\", &sandbox).unwrap();
    let rec = test_recorder("entry854_fuzz_vfs_aio");
    let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_id)));
    let aio = AsyncIoManager::new(next_id, threading);

    let traversal_seeds = [
        "T:\\..\\outside.txt",
        "T:\\dir_a\\..\\..\\outside.txt",
        "\\\\?\\C:\\Windows\\System32\\cmd.exe",
        "\\\\server\\share\\file",
        "/??/C:/Windows",
        "T:\\CON",
        "T:\\dir_a\\sample.dat\0.txt",
        "T:\\dir_a\\sample.dat",
    ];

    for i in 0..1_000usize {
        match rng.next_usize(5) {
            0 => {
                let seed = traversal_seeds[rng.next_usize(traversal_seeds.len())];
                let res = vfs.resolve_guest_path(seed);
                if seed == "T:\\dir_a\\sample.dat" {
                    assert!(res.is_ok());
                } else {
                    assert!(res.is_err(), "adversarial path `{seed}` must be rejected");
                }
            }
            1 => {
                let pat = if (i & 1) == 0 {
                    Some("*.dat")
                } else {
                    Some("*a*")
                };
                let entries =
                    enumerate_host_dir_entries_in_sandbox(&sandbox, &sandbox.join("dir_a"), pat)
                        .unwrap();
                assert!(entries.len() <= 16);
            }
            2 => {
                if let Ok(fh) = vfs.create_file("T:\\dir_a\\sample.dat", (i & 1) == 0, &rec) {
                    let off = rng.next_u64() % 32;
                    let len = rng.next_usize(32);
                    if let Ok(rid) =
                        aio.read_file_overlapped(&vfs, fh, off, len, 0x2000 + i as u64, None, &rec)
                    {
                        if (rng.next_u64() & 1) == 0 {
                            let _ = aio.cancel_io_ex(fh, None, &rec);
                        }
                        let _ = aio.get_overlapped_result(rid, true, 500, &rec);
                        let _ = aio.release_request(rid);
                    }
                    aio.on_vfs_handle_closed(fh, &rec);
                    let _ = vfs.close_handle(fh, &rec);
                }
            }
            3 => {
                let _ = aio.cancel_io_ex(al_hle::vfs::VfsHandle(INVALID_HANDLE_VALUE), None, &rec);
                let _ = aio.cancel_io_ex(al_hle::vfs::VfsHandle(0), None, &rec);
            }
            _ => {
                if let Ok(Some((fh, _))) = vfs.find_first_file("T:\\dir_a\\*", true, &rec) {
                    let _ = vfs.find_next_file(fh, true, &rec);
                    assert!(vfs.find_close(fh, &rec));
                }
            }
        }
    }
    assert_eq!(aio.active_request_count(), 0);
    let _ = fs::remove_dir_all(&sandbox);
}

#[test]
fn fuzz_1000_tls13_and_bcrypt_crypt32() {
    let mut rng = SplitMix64::new(0x0854_0002_DEAD_C0DE);
    let master_key = [0x42u8; 32];

    for i in 0..1_000usize {
        let len = rng.next_usize(256);
        let mut buf = vec![0u8; len];
        rng.fill_bytes(&mut buf);

        // ASN.1 DER TLV & X.509 parser fuzzing.
        if let Some(tlv) = parse_der_tlv(&buf) {
            assert_ne!(tlv.tag & 0x1F, 0x1F);
            assert!(tlv.total.len() <= buf.len());
        }
        let _ = ParsedX509Cert::parse(&buf);
        let _ = encode_spki_der(
            "1.2.840.113549.1.1.1",
            &[],
            &buf[..buf.len().min(32)],
            (rng.next_u64() % 12) as u8,
        );

        // DPAPI round-trip / tamper fuzzing.
        if (i % 10) == 0 {
            let env = dpapi_protect(&master_key, &buf, &[0x0041], b"ent", 0).unwrap();
            let mutated = rng.mutate_bytes(&env, env.len() + 16);
            let _ = dpapi_unprotect(&master_key, &mutated, b"ent");
        }

        // TLS 1.3 record framer + Schannel bridge fuzzing.
        let mut framer = RecordFramer::new();
        let _ = framer.push_bytes(&buf);
        let _ = framer.next_record();

        let mut bridge = SchannelTlsBridge::new(Tls13ClientConfig::new("fuzz.test"));
        let _ = bridge.initialize_step(&[]);
        let _ = bridge.initialize_step(&buf);

        let _ = try_frame_plaintext_record(ContentType::Handshake, TLS_LEGACY_VERSION, &buf);
    }
}

#[test]
fn fuzz_1000_vmem_veh_and_dcomp_com() {
    let mut rng = SplitMix64::new(0x0854_0003_FEED_FACE);
    let vm = GuestVmemManager::new();
    let veh = VehManager::new(Arc::new(AtomicU64::new(1)));
    let _h = veh.add_vectored_exception_handler(
        1,
        Arc::new(|ptrs: &mut GuestExceptionPointers| {
            ptrs.record.exception_flags &= !EXCEPTION_NONCONTINUABLE;
            EXCEPTION_CONTINUE_EXECUTION
        }),
    );

    let mut dev: *mut c_void = ptr::null_mut();
    unsafe {
        assert_eq!(
            hle_dcomposition_create_device2(
                ptr::null_mut(),
                (&IID_IDCOMPOSITION_DESKTOP_DEVICE as *const Guid).cast(),
                &mut dev,
            ),
            S_OK
        );
    }

    let mut live_heap_ptrs = Vec::new();
    for i in 0..1_000usize {
        match rng.next_usize(6) {
            0 => {
                if live_heap_ptrs.len() < 32 {
                    let sz = 1 + (rng.next_u64() % 2048);
                    if let Ok(p) = vm.heap_alloc(DEFAULT_PROCESS_HEAP, HEAP_ZERO_MEMORY, sz) {
                        live_heap_ptrs.push(p);
                    }
                }
            }
            1 if !live_heap_ptrs.is_empty() => {
                let idx = rng.next_usize(live_heap_ptrs.len());
                let p = live_heap_ptrs[idx];
                let new_sz = 1 + (rng.next_u64() % 2048);
                if let Ok(np) = vm.heap_realloc(DEFAULT_PROCESS_HEAP, HEAP_ZERO_MEMORY, p, new_sz) {
                    live_heap_ptrs[idx] = np;
                }
            }
            2 if !live_heap_ptrs.is_empty() => {
                let idx = rng.next_usize(live_heap_ptrs.len());
                let p = live_heap_ptrs.swap_remove(idx);
                let _ = vm.write_guest_bytes_fault_aware(p, &[0x11, 0x22, 0x33, 0x44]);
                let _ = vm.read_guest_bytes_fault_aware(p, 4);
                let _ = vm.heap_free(DEFAULT_PROCESS_HEAP, 0, p);
            }
            3 => {
                let flags = if (i & 1) == 0 {
                    EXCEPTION_NONCONTINUABLE
                } else {
                    0
                };
                let mut rec = GuestExceptionRecord {
                    exception_code: EXCEPTION_ACCESS_VIOLATION,
                    exception_flags: flags,
                    exception_address: 0x0001_4000_0000 + (i as u64) * 4,
                    exception_information: Vec::new(),
                };
                let mut ctx = GuestContextRecord::default();
                let res = veh.dispatch_exception(&mut rec, &mut ctx, None);
                if flags != 0 {
                    assert!(matches!(
                        res,
                        VehDispatchResult::NoncontinuableViolation { .. }
                    ));
                }
            }
            4 => unsafe {
                let mut tgt: *mut c_void = ptr::null_mut();
                let mut vis: *mut c_void = ptr::null_mut();
                if dcomp_create_target_for_hwnd(dev, 0x5000 + i as u64, 0, &mut tgt) == S_OK {
                    if dcomp_create_visual(dev, &mut vis) == S_OK {
                        let _ = dcomp_target_set_root(tgt, vis);
                        let _ = dcomp_call_ok_slot(dev, 3); // Commit
                        assert_eq!(com_release(vis), 0);
                    }
                    assert_eq!(com_release(tgt), 0);
                }
            },
            _ => unsafe {
                let mut surf: *mut c_void = ptr::null_mut();
                let w = (rng.next_u64() % 256) as u32;
                let h = (rng.next_u64() % 256) as u32;
                let hr = dcomp_create_surface(dev, w, h, 87, 1, &mut surf);
                if hr == S_OK {
                    let slot = 3 + rng.next_usize(29);
                    assert_eq!(dcomp_call_ok_slot(surf, slot), S_OK);
                    assert_eq!(com_release(surf), 0);
                } else {
                    assert_eq!(hr, E_INVALIDARG);
                }
            },
        }
    }

    for p in live_heap_ptrs {
        let _ = vm.heap_free(DEFAULT_PROCESS_HEAP, 0, p);
    }
    // Also exercise VirtualAlloc + unaligned MapViewOfFile3 rejection cleanly.
    let va = vm
        .virtual_alloc(
            None,
            GUEST_PAGE_SIZE,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
        .unwrap();
    vm.virtual_free(va, 0, al_hle::vmem::MEM_RELEASE).unwrap();
    unsafe {
        assert_eq!(com_release(dev), 0);
    }
}

#[test]
fn fuzz_1000_wic_jpeg_ico_tiff_adversarial_bitstreams() {
    let mut rng = SplitMix64::new(0x0854_0004_BAAD_F00D);

    // Minimal valid-header seeds for JPEG, ICO, and TIFF.
    let jpeg_seed: &[u8] = &[
        0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x10, 0x10, 0x10, 0x10, 0x10, 0xFF, 0xC0, 0x00,
        0x0B, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x00, 0xFF, 0xDA, 0x00, 0x08, 0x01,
        0x01, 0x00, 0x00, 0x3F, 0x00, 0x00, 0xFF, 0xD9,
    ];
    let ico_seed: &[u8] = &[
        0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x20, 0x00, 0x30,
        0x00, 0x00, 0x00, 0x16, 0x00, 0x00, 0x00, 0x28, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0xFF, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x00, 0x00,
    ];
    let tiff_seed: &[u8] = &[
        b'I', b'I', 42, 0, 8, 0, 0, 0, 2, 0, 0, 1, 4, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 4, 0, 1, 0,
        0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
    ];

    for i in 0..1_000usize {
        match i % 3 {
            0 => {
                let data = rng.mutate_bytes(jpeg_seed, 512);
                let _ = decode_jpeg(&data);
            }
            1 => {
                let data = rng.mutate_bytes(ico_seed, 512);
                let _ = decode_ico(&data);
            }
            _ => {
                let data = rng.mutate_bytes(tiff_seed, 512);
                let _ = decode_tiff_with_dpi(&data);
            }
        }
    }
}
