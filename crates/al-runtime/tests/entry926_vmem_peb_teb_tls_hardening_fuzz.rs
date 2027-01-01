//! Entry #926: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-runtime` virtual memory mapping/W^X, thunk arenas, and PEB/TEB/TLS bounds.

use al_runtime::mapper::MAX_THUNK_ARENA_SIZE;
use al_runtime::{ExecutableThunkArena, PageProtection};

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

#[test]
fn thunk_arena_and_page_protection_wx_bounds_on_1mib_stack() {
    run_on_1mib_stack("entry926-rt-thunk-wx", || {
        // Oversized thunk arena requests must be rejected cleanly.
        assert!(ExecutableThunkArena::new(MAX_THUNK_ARENA_SIZE + 1).is_err());
        assert!(ExecutableThunkArena::new(usize::MAX).is_err());

        // Zero-size arena rounds up to one page and enforces W^X after finalization.
        let mut arena = ExecutableThunkArena::new(0).expect("min 1 page arena");
        assert_ne!(arena.base_addr(), 0);
        let stub_addr = arena.emit_stub(&[0xC3]).expect("emit stub");
        assert_eq!(stub_addr, arena.base_addr());
        // Oversized stub exceeding arena capacity must fail cleanly.
        assert!(arena.emit_stub(&vec![0x90u8; 8192]).is_err());
        arena.finalize_rx().expect("finalize RX");
        assert!(arena.is_finalized());
        assert!(arena.emit_stub(&[0xC3]).is_err());

        // W^X section characteristics check: execute always strips write.
        assert_eq!(
            PageProtection::from_section_characteristics(0xE000_0020),
            PageProtection::ExecuteRead
        );
        assert_eq!(
            PageProtection::from_section_characteristics(0xFFFF_FFFF),
            PageProtection::ExecuteRead
        );
        assert_eq!(
            PageProtection::from_section_characteristics(0x8000_0000),
            PageProtection::ReadWrite
        );
        assert_eq!(
            PageProtection::from_section_characteristics(0x0000_0000),
            PageProtection::ReadOnly
        );
    });
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linux_peb_teb_tls_and_vm_mapping_bounds_on_1mib_stack() {
    use al_runtime::linux_abi::{
        GuestPeb, GuestStaticTlsTemplate, GuestTeb, LinuxVmMapping, LinuxVmProt, GUEST_TLS_SLOTS,
        TEB_TLS_SLOT_COUNT,
    };

    run_on_1mib_stack("entry926-rt-linux-peb-teb-tls", || {
        // 1. GuestPeb must clamp extreme image_path and command_line lengths within u16 UNICODE_STRING.
        let huge = "A".repeat(100_000);
        let peb = GuestPeb::new(0x1_4000_0000, &huge, &huge, 0x2_0000_0000);
        assert_ne!(peb.address(), 0);
        assert_eq!(peb.image_base(), 0x1_4000_0000);
        assert_ne!(peb.process_parameters_address(), 0);

        // 2. GuestTeb must reject out-of-bounds static TLS slot index and oversized zero-fill bombs.
        let oob_tls = GuestStaticTlsTemplate {
            tls_index: GUEST_TLS_SLOTS as u32,
            template_data: vec![1, 2, 3, 4],
            zero_fill_bytes: 0,
            alignment: 64,
        };
        assert!(GuestTeb::install_with_context(Some(peb.clone()), Some(&oob_tls)).is_err());

        let bomb_tls = GuestStaticTlsTemplate {
            tls_index: 0,
            template_data: vec![1, 2, 3, 4],
            zero_fill_bytes: u32::MAX,
            alignment: 64,
        };
        assert!(GuestTeb::install_with_context(Some(peb.clone()), Some(&bomb_tls)).is_err());

        // 3. Valid TEB installation, out-of-bounds TLS slot reads/writes stay safe.
        let ok_tls = GuestStaticTlsTemplate {
            tls_index: 1,
            template_data: vec![0xAA; 32],
            zero_fill_bytes: 64,
            alignment: 64,
        };
        let teb = GuestTeb::install_with_context(Some(peb), Some(&ok_tls)).expect("install TEB");
        assert_ne!(teb.address(), 0);
        assert_ne!(teb.tls_slot_address(1), 0);
        assert_eq!(teb.tls_slot_address(GUEST_TLS_SLOTS), 0);
        assert_eq!(teb.tls_slot_address(usize::MAX), 0);

        // Writing in-bounds and out-of-bounds dynamic TLS slots must never corrupt memory.
        GuestTeb::set_current_tls_slot(0, 0x1234);
        GuestTeb::set_current_tls_slot((TEB_TLS_SLOT_COUNT - 1) as u32, 0x5678);
        GuestTeb::set_current_tls_slot(TEB_TLS_SLOT_COUNT as u32, 0xDEAD);
        GuestTeb::set_current_tls_slot(u32::MAX, 0xBEEF);
        drop(teb);

        // 4. LinuxVmMapping overflow sizes and alignments must fail cleanly without panicking.
        assert!(LinuxVmMapping::map_with_prot_aligned(
            None,
            usize::MAX,
            4096,
            LinuxVmProt::ReadWrite
        )
        .is_err());
        assert!(LinuxVmMapping::map_with_prot_aligned(
            None,
            usize::MAX - 4095,
            4096,
            LinuxVmProt::ReadWrite
        )
        .is_err());
        assert!(LinuxVmMapping::map_with_prot_aligned(
            None,
            4096,
            usize::MAX,
            LinuxVmProt::ReadWrite
        )
        .is_err());

        // 5. LinuxVmProt::from_win32_wx never produces RWX.
        let (p, g) = LinuxVmProt::from_win32_wx(0x40 | 0x100); // PAGE_EXECUTE_READWRITE | PAGE_GUARD
        assert_eq!(p, LinuxVmProt::ReadWrite);
        assert!(g);
    });
}

#[test]
fn fuzz_1000_cases_runtime_wx_thunk_and_vmem_bounds_on_1mib_stack() {
    run_on_1mib_stack("entry926-rt-fuzz-1000", || {
        let mut rng = XorShift64(0xE926_0926_0000_B001);
        for case in 0..1_000u64 {
            let chars = rng.next_u32();
            let prot = PageProtection::from_section_characteristics(chars);
            if (chars & 0x2000_0000) != 0 {
                assert_eq!(prot, PageProtection::ExecuteRead);
            }
            assert!(matches!(prot.as_str(), "R" | "RW" | "RX"));

            if case % 50 == 0 {
                let mut arena = ExecutableThunkArena::new(4096).expect("arena");
                let stub_len = rng.next_usize(64).max(1);
                let stub = vec![0xC3u8; stub_len];
                assert!(arena.emit_stub(&stub).is_ok());
                assert!(arena.finalize_rx().is_ok());
                assert!(arena.emit_stub(&[0xC3]).is_err());
            }

            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            {
                use al_runtime::linux_abi::LinuxVmProt;
                let win_prot = rng.next_u32();
                let (lp, _guard) = LinuxVmProt::from_win32_wx(win_prot);
                let posix = lp.to_posix();
                // W^X: never both PROT_WRITE (2) and PROT_EXEC (4).
                assert_ne!(posix & 6, 6);
            }
        }
    });
}
