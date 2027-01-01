//! Entry #901: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-runtime` SEH unwinding/dispatch, `/proc/maps` parsing, `--guest-args`, and VFS path jail.

use al_hle::vfs::{
    is_reserved_win32_device_name, matches_win32_wildcard, split_guest_dir_and_pattern, VfsRouter,
};
use al_loader::RuntimeFunction;
use al_runtime::external_exec::parse_guest_args_string;
use al_runtime::seh_dispatch::{
    CScopeTable, CaptureContextSnapshot, ExceptionDisposition, HostCheckedMemory,
    RtlUnwindExStopReason, SafeGuestMemory, SehDispatcher,
};
use al_runtime::seh_unwind::{
    unwind_stack_trace, virtual_unwind_step, FunctionTableRegistry, GuestMemoryMap, UnwindContext,
    UnwindStopReason, UNW_FLAG_CHAININFO, UNW_FLAG_UHANDLER,
};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(1024 * 1024)
        .spawn(f)
        .expect("spawn 1 MiB stack thread");
    handle.join().expect("1 MiB stack thread panicked");
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("al_entry901_{prefix}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn proc_maps_parser_rejects_malformed_perms_and_kernel_special_pages() {
    let sample = "\
00010000-00020000 rw-p 00000000 00:00 0 [heap]
00020000-00030000 r-xp 00000000 00:00 0 /bin/app
00030000-00040000 r    00000000 00:00 0 malformed_short_perms
00040000-00050000 read 00000000 00:00 0 malformed_word_perms
00050000-00060000 rwx! 00000000 00:00 0 malformed_flag4
00060000-00070000 r--p 00000000 00:00 0 [vvar]
00070000-00080000 r--p 00000000 00:00 0 [vvar_vclock]
00080000-00090000 r-xp 00000000 00:00 0 [vsyscall]
00090000-00010000 rw-p 00000000 00:00 0 inverted_range
not-a-range rw-p 00000000 00:00 0 garbage
00000000-00008000 rw-p 00000000 00:00 0 null_guard_region
";
    let mem = HostCheckedMemory::parse_proc_maps_str(sample);
    assert_eq!(mem.spans().len(), 2);
    assert!(mem.covers_range(0x10000, 0x1000, true));
    assert!(mem.covers_range(0x20000, 0x1000, false));
    assert!(!mem.covers_range(0x20000, 0x1000, true));
    for rejected in [0x30000u64, 0x40000, 0x50000, 0x60000, 0x70000, 0x80000] {
        assert!(
            !mem.covers_range(rejected, 8, false),
            "address 0x{rejected:x} must not be accepted"
        );
    }
}

#[test]
fn seh_unwind_rejects_chaininfo_cycles_scope_table_bombs_and_collided_loops() {
    let base = 0x1_4000_0000u64;
    let mut mem = GuestMemoryMap::new();
    mem.map_region(base, 0x4000);
    mem.map_region(0x0020_0000, 0x2000);

    // 1. UNW_FLAG_CHAININFO cycle: 0x1000 -> 0x1040 -> 0x1000.
    let mut uw_a = [0u8; 16];
    uw_a[0] = 1 | (UNW_FLAG_CHAININFO << 3);
    uw_a[4..8].copy_from_slice(&0x0100u32.to_le_bytes());
    uw_a[8..12].copy_from_slice(&0x0200u32.to_le_bytes());
    uw_a[12..16].copy_from_slice(&0x1040u32.to_le_bytes());
    assert!(mem.write_bytes(base + 0x1000, &uw_a));

    let mut uw_b = [0u8; 16];
    uw_b[0] = 1 | (UNW_FLAG_CHAININFO << 3);
    uw_b[4..8].copy_from_slice(&0x0200u32.to_le_bytes());
    uw_b[8..12].copy_from_slice(&0x0300u32.to_le_bytes());
    uw_b[12..16].copy_from_slice(&0x1000u32.to_le_bytes());
    assert!(mem.write_bytes(base + 0x1040, &uw_b));

    let rf = RuntimeFunction {
        begin_rva: 0x0100,
        end_rva: 0x0200,
        unwind_info_rva: 0x1000,
    };
    let mut ctx = UnwindContext {
        rip: base + 0x0120,
        rsp: 0x0020_1000,
        ..Default::default()
    };
    assert!(virtual_unwind_step(&mem, base, rf, &mut ctx).is_err());

    // 2. CScopeTable OOM/huge count & truncated reads rejected cleanly.
    assert!(mem.write_u32(base + 0x2000, u32::MAX));
    assert!(CScopeTable::read_from_guest(&mem, base + 0x2000).is_err());
    assert!(mem.write_u32(base + 0x2000, 65_536));
    assert!(CScopeTable::read_from_guest(&mem, base + 0x2000).is_err());
    assert!(CScopeTable::read_from_guest(&mem, 0).is_err());
    assert!(CScopeTable::read_from_guest(&mem, u64::MAX).is_err());

    // 3. RtlUnwindEx collided-unwind loop terminates cleanly at max_frames without stack overflow.
    let mut uw_uhandler = [0u8; 8];
    uw_uhandler[0] = 1 | (UNW_FLAG_UHANDLER << 3);
    uw_uhandler[4..8].copy_from_slice(&0x0500u32.to_le_bytes());
    assert!(mem.write_bytes(base + 0x1200, &uw_uhandler));
    assert!(mem.write_u64(0x0020_1000, base + 0x0320)); // self-returning frame

    let safe_mem = SafeGuestMemory::new(mem);
    let disp = SehDispatcher::new();
    let loop_rf = RuntimeFunction {
        begin_rva: 0x0300,
        end_rva: 0x0400,
        unwind_info_rva: 0x1200,
    };
    assert_eq!(disp.register_image_pdata(base, 0x4000, &[loop_rf]), 1);

    let snap = CaptureContextSnapshot::from_unwind_context(UnwindContext {
        rip: base + 0x0320,
        rsp: 0x0020_1000,
        ..Default::default()
    });
    let report = disp.rtl_unwind(&safe_mem, 0, 0, 0, 0, &snap, |_inv| {
        ExceptionDisposition::ExceptionCollidedUnwind
    });
    assert_eq!(report.stop_reason, RtlUnwindExStopReason::MaxDepthReached);
}

#[test]
fn vfs_path_jail_and_guest_args_reject_traversal_devices_and_redos_wildcards() {
    let tmp = TempDirGuard::new("vfs_jail");
    let root = tmp.0.join("sandbox");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("ok.txt"), b"hello").unwrap();

    let vfs = VfsRouter::new(Arc::new(AtomicU64::new(1)));
    vfs.mount_root("C:\\", &root).expect("mount C:");

    // Valid path inside sandbox succeeds.
    assert!(vfs.resolve_guest_path(r"C:\ok.txt").is_ok());

    // Traversal, UNC, NT device, ADS colon, reserved DOS names, and NUL must all be rejected.
    let bad_paths = [
        "",
        "C:\\ok.txt\0extra",
        r"C:\..\outside.txt",
        r"C:\sub\..\..\outside.txt",
        r"C:\...\file.txt",
        r"\\server\share\file.txt",
        r"//server/share/file.txt",
        r"\??\C:\Windows\System32\cmd.exe",
        r"\Device\HarddiskVolume1\file.txt",
        r"C:\ok.txt:Zone.Identifier",
        r"C:\CON",
        r"C:\NUL.txt",
        r"C:\COM1 ",
        r"C:\LPT9.log",
        r"D:\unmounted.txt",
    ];
    for p in bad_paths {
        assert!(
            vfs.resolve_guest_path(p).is_err(),
            "VFS must reject unsafe path `{p}`"
        );
    }

    assert!(is_reserved_win32_device_name("con.txt"));
    assert!(is_reserved_win32_device_name("AUX ."));
    assert!(!is_reserved_win32_device_name("console.txt"));
    assert!(split_guest_dir_and_pattern("C:\\foo:bar").is_err());

    // Exponential-backtracking wildcard pattern must complete in O(N*M) linear/DP time.
    let evil_pat = "*a*a*a*a*a*a*a*a*a*a*a*a*a*a*a*a*b";
    let evil_name = "a".repeat(256);
    assert!(!matches_win32_wildcard(evil_pat, &evil_name));

    // --guest-args NUL stripping, unterminated quotes, and 4096-token cap.
    let parsed = parse_guest_args_string("--flag \"hello \\\"world\\\"\" \0tail \"unterminated");
    assert_eq!(
        parsed,
        vec!["--flag", "hello \"world\"", "tail", "unterminated"]
    );
    let many = "x ".repeat(5_000);
    assert_eq!(parse_guest_args_string(&many).len(), 4_096);
}

#[test]
fn fuzz_seh_unwind_dispatch_and_proc_maps_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry901-runtime-seh-fuzz", || {
        let mut rng = XorShift64(0xE901_5345_4855_0003);
        let base = 0x1_4000_0000u64;
        let disp = SehDispatcher::new();

        for case in 0..1_000usize {
            let mut img = vec![0u8; 256];
            for b in &mut img {
                *b = rng.next_u32() as u8;
            }
            let mut mem = GuestMemoryMap::new();
            mem.map_bytes(base, &img);
            mem.map_region(0x0030_0000, 256);
            let _ = mem.write_u64(0x0030_0080, base + (rng.next_u64() % 256));

            let rf = RuntimeFunction {
                begin_rva: 0x0010,
                end_rva: 0x00F0,
                unwind_info_rva: rng.next_u32() % 256,
            };
            let mut ctx = UnwindContext {
                rip: base + 0x0020 + (rng.next_u64() % 0x80),
                rsp: 0x0030_0080,
                rbp: 0x0030_0090,
                ..Default::default()
            };
            let _ = virtual_unwind_step(&mem, base, rf, &mut ctx);

            let mut reg = FunctionTableRegistry::new();
            reg.register_image_table(base, 256, &[rf]);
            let trace = unwind_stack_trace(&reg, &mem, &ctx, 16);
            if let Ok(t) = trace {
                assert!(matches!(
                    t.stop_reason,
                    UnwindStopReason::ZeroRip
                        | UnwindStopReason::LeafFrame
                        | UnwindStopReason::CycleDetected
                        | UnwindStopReason::MaxFramesReached
                ));
            }

            let _ = CScopeTable::read_from_guest(&mem, base + (rng.next_u64() % 256));

            // Exercise malformed /proc/maps parser on fuzzed lines.
            let lo = rng.next_u64();
            let hi = rng.next_u64();
            let perm = match case % 6 {
                0 => "rw-p",
                1 => "r-xp",
                2 => "r",
                3 => "read",
                4 => "----",
                _ => "rwxs",
            };
            let tag = match case % 5 {
                0 => "[vvar]",
                1 => "[vvar_vclock]",
                2 => "[vsyscall]",
                3 => "[heap]",
                _ => "",
            };
            let maps = format!("{lo:x}-{hi:x} {perm} 00000000 00:00 0 {tag}\n");
            let parsed = HostCheckedMemory::parse_proc_maps_str(&maps);
            assert!(!parsed.covers_range(0, 8, false));

            // Reject bogus dynamic function table counts/pointers cleanly.
            let bad_ptr = if (case & 1) == 0 { 0 } else { u64::MAX };
            assert!(!disp.rtl_add_function_table(&mem, bad_ptr, rng.next_u32(), base));
        }
    });
}

#[test]
fn fuzz_vfs_path_jail_and_guest_args_1000_cases_on_1mib_stack() {
    run_on_1mib_stack("entry901-runtime-vfs-args-fuzz", || {
        let mut rng = XorShift64(0xE901_5646_5341_0004);
        let tmp = TempDirGuard::new("vfs_fuzz");
        let root = tmp.0.join("root");
        fs::create_dir_all(&root).unwrap();
        let vfs = VfsRouter::new(Arc::new(AtomicU64::new(1)));
        vfs.mount_root("C:\\", &root).expect("mount C:");

        let prefixes = [
            "C:\\",
            "c:/",
            "\\\\?\\C:\\",
            "\\??\\C:\\",
            "//host/share/",
            "D:\\",
            "/",
            "",
        ];
        let segs = [
            "..",
            "...",
            ".",
            " ",
            "CON",
            "NUL.txt",
            "COM1",
            "a:b",
            "file\0name",
            "normal",
            "sub",
            "日本語",
        ];

        for _ in 0..1_000usize {
            let mut path = String::from(prefixes[rng.next_usize(prefixes.len())]);
            let depth = rng.next_usize(8);
            for d in 0..depth {
                if d > 0 {
                    path.push(if (rng.next_u32() & 1) == 0 { '\\' } else { '/' });
                }
                path.push_str(segs[rng.next_usize(segs.len())]);
            }
            if let Ok((mount_root, resolved)) = vfs.resolve_guest_path(&path) {
                assert!(
                    resolved.starts_with(&mount_root),
                    "resolved path escaped sandbox root"
                );
            }
            let _ = split_guest_dir_and_pattern(&path);

            let pat_len = rng.next_usize(32);
            let mut pat = String::with_capacity(pat_len);
            for _ in 0..pat_len {
                let ch = match rng.next_usize(5) {
                    0 => '*',
                    1 => '?',
                    2 => 'a',
                    3 => 'b',
                    _ => '.',
                };
                pat.push(ch);
            }
            let _ = matches_win32_wildcard(&pat, "aaabbb.txt");

            // Fuzz parse_guest_args_string with quotes, escapes, NULs, and whitespace.
            let arg_len = rng.next_usize(96);
            let mut raw = String::with_capacity(arg_len);
            for _ in 0..arg_len {
                let ch = match rng.next_usize(8) {
                    0 => '"',
                    1 => '\\',
                    2 => ' ',
                    3 => '\t',
                    4 => '\0',
                    5 => '\n',
                    _ => (b'a' + (rng.next_u32() % 26) as u8) as char,
                };
                raw.push(ch);
            }
            let args = parse_guest_args_string(&raw);
            assert!(args.len() <= 4_096);
            assert!(args.iter().all(|a| !a.contains('\0')));
        }
    });
}
