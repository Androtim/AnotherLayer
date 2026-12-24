//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch15`) for M12
//! live verification of official, unmodified Windows x64 open-source releases:
//! `qpdf/qpdf` `v12.4.4` (Apache-2.0, C++ MSVC), `evanw/esbuild` `v0.28.2`
//! (MIT, Go), `google/brotli` `v1.2.1` (MIT, C MSVC static),
//! `luau-lang/luau` `0.751` (MIT, C++ MSVC VM, JIT, compiler, and analyzer),
//! and `ninja-build/ninja` `v1.13.2` (Apache-2.0, C++ MSVC).
//!
//! All 5 suites already achieved 100% static import resolution on Linux; the
//! real runtime failure surfaced in `luau-analyze.exe` was caused by the no-op
//! `MSVCP140.dll` export
//! `??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z`
//! in `human_cpp_batch2::hle_ostream_ins_sb`, which silently dropped embedded
//! library definitions when Luau built its global type preamble with
//! `std::ostringstream`. That implementation is fixed in `human_cpp_batch2.rs`
//! and verified thoroughly by the unit tests below.

use crate::resolver::ImportResolution;

/// Classifies any new Win64 OS exports added in batch 15.
///
/// Batch 15 fixed an existing `MSVCP140.dll` handler in `human_cpp_batch2.rs`
/// rather than duplicating an already-registered symbol name.
pub fn classify_export(_module_name: &str, _sym_name: &str) -> Option<ImportResolution> {
    None
}

/// Resolves any new Win64 OS exports added in batch 15.
pub fn lookup_export(_module_name: &str, _sym_name: &str) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::{classify_win64_os_symbol, human_cpp_batch2, lookup_win64_os_export};
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const SYM_OSTREAM_INS_SB: &str =
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z";
    const IOS_EOFBIT: i32 = 1;
    const IOS_FAILBIT: i32 = 2;
    const IOS_BADBIT: i32 = 4;
    const IOS_STATE_OFFSET: usize = 0x10;
    const IOS_RDBUF_OFFSET: usize = 0x48;

    static TEST_VBTABLE: [i32; 2] = [0, 0x10];

    struct FakeStream {
        mem: Vec<u8>,
    }

    impl FakeStream {
        fn new(rdbuf: *mut c_void) -> Self {
            let mut mem = vec![0u8; 0x80];
            unsafe {
                ptr::write_unaligned(mem.as_mut_ptr().cast::<*const i32>(), TEST_VBTABLE.as_ptr());
                ptr::write_unaligned(
                    mem.as_mut_ptr()
                        .add(0x10 + IOS_RDBUF_OFFSET)
                        .cast::<*mut c_void>(),
                    rdbuf,
                );
            }
            Self { mem }
        }

        fn as_mut_ptr(&mut self) -> *mut c_void {
            self.mem.as_mut_ptr().cast::<c_void>()
        }

        fn state(&self) -> i32 {
            unsafe {
                ptr::read_unaligned(self.mem.as_ptr().add(0x10 + IOS_STATE_OFFSET).cast::<i32>())
            }
        }

        fn set_state(&mut self, state: i32) {
            unsafe {
                ptr::write_unaligned(
                    self.mem
                        .as_mut_ptr()
                        .add(0x10 + IOS_STATE_OFFSET)
                        .cast::<i32>(),
                    state,
                );
            }
        }
    }

    struct FakeStreambuf {
        mem: Box<[u8; 0x70]>,
    }

    impl FakeStreambuf {
        fn new(vtbl: *const usize) -> Self {
            let mut mem = Box::new([0u8; 0x70]);
            let base = mem.as_mut_ptr();
            unsafe {
                ptr::write_unaligned(base.cast::<*const usize>(), vtbl);
                let gfirst_slot = base.add(0x08).cast::<*mut u8>() as usize;
                let pfirst_slot = base.add(0x10).cast::<*mut u8>() as usize;
                let gnext_slot = base.add(0x28).cast::<*mut u8>() as usize;
                let pnext_slot = base.add(0x30).cast::<*mut u8>() as usize;
                let gcount_slot = base.add(0x48).cast::<i32>() as usize;
                let pcount_slot = base.add(0x4C).cast::<i32>() as usize;
                ptr::write_unaligned(base.add(0x18).cast::<usize>(), gfirst_slot);
                ptr::write_unaligned(base.add(0x20).cast::<usize>(), pfirst_slot);
                ptr::write_unaligned(base.add(0x38).cast::<usize>(), gnext_slot);
                ptr::write_unaligned(base.add(0x40).cast::<usize>(), pnext_slot);
                ptr::write_unaligned(base.add(0x50).cast::<usize>(), gcount_slot);
                ptr::write_unaligned(base.add(0x58).cast::<usize>(), pcount_slot);
            }
            Self { mem }
        }

        fn as_mut_ptr(&mut self) -> *mut c_void {
            self.mem.as_mut_ptr().cast::<c_void>()
        }

        fn set_get_area(&mut self, buf: *mut u8, len: usize) {
            let base = self.mem.as_mut_ptr();
            unsafe {
                ptr::write_unaligned(base.add(0x08).cast::<*mut u8>(), buf);
                ptr::write_unaligned(base.add(0x28).cast::<*mut u8>(), buf);
                ptr::write_unaligned(base.add(0x48).cast::<i32>(), len as i32);
            }
        }

        fn set_put_area(&mut self, buf: *mut u8, len: usize) {
            let base = self.mem.as_mut_ptr();
            unsafe {
                ptr::write_unaligned(base.add(0x10).cast::<*mut u8>(), buf);
                ptr::write_unaligned(base.add(0x30).cast::<*mut u8>(), buf);
                ptr::write_unaligned(base.add(0x4C).cast::<i32>(), len as i32);
            }
        }

        fn gcount(&self) -> i32 {
            unsafe { ptr::read_unaligned(self.mem.as_ptr().add(0x48).cast::<i32>()) }
        }

        fn put_written(&self, start: *const u8) -> usize {
            unsafe {
                let pnext = ptr::read_unaligned(self.mem.as_ptr().add(0x30).cast::<*const u8>());
                pnext as usize - start as usize
            }
        }
    }

    static ZERO_VTABLE: [usize; 12] = [0; 12];

    #[cfg(target_arch = "x86_64")]
    extern "win64" fn lazy_underflow_fn(this: *mut c_void) -> i32 {
        static LAZY_STATE: AtomicUsize = AtomicUsize::new(0);
        static LAZY_DATA: &[u8] = b"declare function assert<T>(v: T): T\n";
        let step = LAZY_STATE.fetch_add(1, Ordering::Relaxed);
        if step == 0 {
            let base = this.cast::<u8>();
            unsafe {
                let ig_first = ptr::read_unaligned(base.add(0x18).cast::<*mut *mut u8>());
                let ig_next = ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u8>());
                let ig_count = ptr::read_unaligned(base.add(0x50).cast::<*mut i32>());
                let p = LAZY_DATA.as_ptr().cast_mut();
                ptr::write_unaligned(ig_first, p);
                ptr::write_unaligned(ig_next, p);
                ptr::write_unaligned(ig_count, LAZY_DATA.len() as i32);
            }
            i32::from(LAZY_DATA[0])
        } else {
            -1
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    extern "system" fn lazy_underflow_fn(_this: *mut c_void) -> i32 {
        -1
    }

    static UFLOW_POS: AtomicUsize = AtomicUsize::new(0);
    const UFLOW_DATA: &[u8] = b"luau-776";

    #[cfg(target_arch = "x86_64")]
    extern "win64" fn single_underflow_fn(_this: *mut c_void) -> i32 {
        let i = UFLOW_POS.load(Ordering::Relaxed);
        UFLOW_DATA.get(i).map_or(-1, |&b| i32::from(b))
    }

    #[cfg(not(target_arch = "x86_64"))]
    extern "system" fn single_underflow_fn(_this: *mut c_void) -> i32 {
        -1
    }

    #[cfg(target_arch = "x86_64")]
    extern "win64" fn single_uflow_fn(_this: *mut c_void) -> i32 {
        let i = UFLOW_POS.fetch_add(1, Ordering::Relaxed);
        UFLOW_DATA.get(i).map_or(-1, |&b| i32::from(b))
    }

    #[cfg(not(target_arch = "x86_64"))]
    extern "system" fn single_uflow_fn(_this: *mut c_void) -> i32 {
        -1
    }

    #[test]
    fn classify_and_lookup_ostream_ins_sb_export() {
        assert_eq!(classify_export("msvcp140.dll", SYM_OSTREAM_INS_SB), None);
        assert_eq!(lookup_export("msvcp140.dll", SYM_OSTREAM_INS_SB), None);
        assert_eq!(
            classify_win64_os_symbol("MSVCP140.dll", SYM_OSTREAM_INS_SB),
            Some(ImportResolution::HleImplemented)
        );
        assert_eq!(
            lookup_win64_os_export("MSVCP140.dll", SYM_OSTREAM_INS_SB),
            Some(human_cpp_batch2::hle_ostream_ins_sb as *const () as usize as u64)
        );
    }

    #[test]
    fn ostream_ins_sb_null_and_bad_state_contracts() {
        unsafe {
            assert!(
                human_cpp_batch2::hle_ostream_ins_sb(ptr::null_mut(), ptr::null_mut()).is_null()
            );

            let mut dst_buf = vec![0u8; 64];
            let mut dst_sb = FakeStreambuf::new(ZERO_VTABLE.as_ptr());
            dst_sb.set_put_area(dst_buf.as_mut_ptr(), dst_buf.len());
            let mut stream = FakeStream::new(dst_sb.as_mut_ptr());

            let ret = human_cpp_batch2::hle_ostream_ins_sb(stream.as_mut_ptr(), ptr::null_mut());
            assert_eq!(ret, stream.as_mut_ptr());
            assert_eq!(stream.state(), IOS_BADBIT);

            // Non-zero state must short-circuit without consuming source data.
            let mut src_data = b"skip-me".to_vec();
            let mut src_sb = FakeStreambuf::new(ZERO_VTABLE.as_ptr());
            src_sb.set_get_area(src_data.as_mut_ptr(), src_data.len());
            stream.set_state(IOS_EOFBIT);
            let _ = human_cpp_batch2::hle_ostream_ins_sb(stream.as_mut_ptr(), src_sb.as_mut_ptr());
            assert_eq!(src_sb.gcount(), src_data.len() as i32);
            assert_eq!(dst_sb.put_written(dst_buf.as_ptr()), 0);

            // Null destination rdbuf sets badbit.
            let mut null_dst_stream = FakeStream::new(ptr::null_mut());
            let _ = human_cpp_batch2::hle_ostream_ins_sb(
                null_dst_stream.as_mut_ptr(),
                src_sb.as_mut_ptr(),
            );
            assert_eq!(null_dst_stream.state(), IOS_BADBIT);
        }
    }

    #[test]
    fn ostream_ins_sb_copies_multi_chunk_get_area() {
        let mut src_data: Vec<u8> = (0..9000usize).map(|i| (i % 251) as u8).collect();
        let mut dst_buf = vec![0u8; 16384];
        let mut src_sb = FakeStreambuf::new(ZERO_VTABLE.as_ptr());
        src_sb.set_get_area(src_data.as_mut_ptr(), src_data.len());
        let mut dst_sb = FakeStreambuf::new(ZERO_VTABLE.as_ptr());
        dst_sb.set_put_area(dst_buf.as_mut_ptr(), dst_buf.len());
        let mut stream = FakeStream::new(dst_sb.as_mut_ptr());

        unsafe {
            let ret =
                human_cpp_batch2::hle_ostream_ins_sb(stream.as_mut_ptr(), src_sb.as_mut_ptr());
            assert_eq!(ret, stream.as_mut_ptr());
        }
        assert_eq!(stream.state(), 0);
        assert_eq!(src_sb.gcount(), 0);
        let written = dst_sb.put_written(dst_buf.as_ptr());
        assert_eq!(written, src_data.len());
        assert_eq!(&dst_buf[..written], src_data.as_slice());
    }

    #[test]
    fn ostream_ins_sb_empty_source_sets_failbit() {
        let mut dst_buf = vec![0u8; 64];
        let mut src_sb = FakeStreambuf::new(ZERO_VTABLE.as_ptr());
        let mut dst_sb = FakeStreambuf::new(ZERO_VTABLE.as_ptr());
        dst_sb.set_put_area(dst_buf.as_mut_ptr(), dst_buf.len());
        let mut stream = FakeStream::new(dst_sb.as_mut_ptr());

        unsafe {
            let _ = human_cpp_batch2::hle_ostream_ins_sb(stream.as_mut_ptr(), src_sb.as_mut_ptr());
        }
        assert_eq!(stream.state(), IOS_FAILBIT);
        assert_eq!(dst_sb.put_written(dst_buf.as_ptr()), 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn ostream_ins_sb_underflow_and_uflow_callbacks() {
        let mut lazy_vtable = [0usize; 12];
        lazy_vtable[6] = lazy_underflow_fn as *const () as usize;

        let mut dst_buf = vec![0u8; 128];
        let mut src_sb = FakeStreambuf::new(lazy_vtable.as_ptr());
        let mut dst_sb = FakeStreambuf::new(ZERO_VTABLE.as_ptr());
        dst_sb.set_put_area(dst_buf.as_mut_ptr(), dst_buf.len());
        let mut stream = FakeStream::new(dst_sb.as_mut_ptr());

        unsafe {
            let _ = human_cpp_batch2::hle_ostream_ins_sb(stream.as_mut_ptr(), src_sb.as_mut_ptr());
        }
        assert_eq!(stream.state(), 0);
        let written = dst_sb.put_written(dst_buf.as_ptr());
        assert_eq!(
            &dst_buf[..written],
            b"declare function assert<T>(v: T): T\n"
        );

        UFLOW_POS.store(0, Ordering::Relaxed);
        let mut uflow_vtable = [0usize; 12];
        uflow_vtable[6] = single_underflow_fn as *const () as usize;
        uflow_vtable[7] = single_uflow_fn as *const () as usize;

        let mut dst_buf2 = vec![0u8; 64];
        let mut src_sb2 = FakeStreambuf::new(uflow_vtable.as_ptr());
        let mut dst_sb2 = FakeStreambuf::new(ZERO_VTABLE.as_ptr());
        dst_sb2.set_put_area(dst_buf2.as_mut_ptr(), dst_buf2.len());
        let mut stream2 = FakeStream::new(dst_sb2.as_mut_ptr());

        unsafe {
            let _ =
                human_cpp_batch2::hle_ostream_ins_sb(stream2.as_mut_ptr(), src_sb2.as_mut_ptr());
        }
        assert_eq!(stream2.state(), 0);
        let written2 = dst_sb2.put_written(dst_buf2.as_ptr());
        assert_eq!(&dst_buf2[..written2], UFLOW_DATA);
    }

    #[test]
    fn ostream_ins_sb_self_alias_does_not_corrupt() {
        let mut backing = vec![0u8; 256];
        let msg = b"self-aliased-stream-buffer-payload";
        backing[..msg.len()].copy_from_slice(msg);
        let mut sb = FakeStreambuf::new(ZERO_VTABLE.as_ptr());
        sb.set_get_area(backing.as_mut_ptr(), msg.len());
        sb.set_put_area(unsafe { backing.as_mut_ptr().add(msg.len()) }, msg.len());
        let mut stream = FakeStream::new(sb.as_mut_ptr());

        unsafe {
            let _ = human_cpp_batch2::hle_ostream_ins_sb(stream.as_mut_ptr(), sb.as_mut_ptr());
        }
        assert_eq!(stream.state(), 0);
        assert_eq!(sb.gcount(), 0);
        assert_eq!(&backing[..msg.len()], msg);
        assert_eq!(&backing[msg.len()..msg.len() * 2], msg);
    }
}
