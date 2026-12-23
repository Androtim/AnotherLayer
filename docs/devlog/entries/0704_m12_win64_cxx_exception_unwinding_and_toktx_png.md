# Entry #704: M12 Real Windows x64 C++ Exception Unwinding (`_CxxThrowException` + `__CxxFrameHandler3`) and Unmodified `toktx.exe` / `ktx.exe create` on PNG and PPM

**Date:** 2026-12-23
**Branch:** `entry704-m12-win64-cxx-exception-unwinding-and-toktx-png`
**Milestone:** M12 (App Compatibility)

## Summary

Implemented real Windows x64 C++ exception unwinding (`_CxxThrowException` + `__CxxFrameHandler3`) and the companion `MSVCP140` `std::basic_istream` / `basic_streambuf` behaviors needed for unmodified `KhronosGroup/KTX-Software` `v4.4.2` (`toktx.exe` and `ktx.exe`) to decode and encode PNG and PPM images into valid UASTC KTX2 textures under `al-run --exec <exe> --no-gpu` on Linux WSL (zero external crates, strict `al-runtime` `linux64_exec` scope):

1. **Real MSVC x64 C++ Exception Unwinding (`crates/al-runtime/src/linux64_exec/cxx_eh.rs` + `linux64_exec.rs` + `symbol_table.rs`):**
   - Added a bounds-checked MSVC x64 EH metadata parser and matcher (`parse_func_info`, `state_from_control_pc`, `plan_unwind_actions`, `read_try_block`, `read_handler_type`, `parse_throw_info`, `read_catchable_type_list`, `read_type_descriptor_name`, `type_matches`, `find_matching_handler`, `adjust_pointer`, `resolve_parent_establisher_frame`, and `build_catch_object`).
   - Replaced the terminating `_CxxThrowException` stub with a naked x86-64 register-capturing Win64 trampoline (`hle_vcrt_cxx_throw_exception` -> `hle_vcrt_cxx_throw_exception_inner`) that captures all non-volatile GPRs, XMM6-XMM15, `RSP`, and `RIP`, supports `throw;` rethrows via thread-local `ActiveCatchFrame` state, resolves the throwing module's `ImageBase`, and dispatches `0xE06D7363` (`EH_EXCEPTION_NUMBER`) through the shared `.pdata` SEH walker (`dispatch_win64_exception_with_regs`).
   - Replaced the no-op `__CxxFrameHandler3` stub with a real two-pass handler (`hle_vcrt_cxx_frame_handler`):
     - Pass 1 matches `ThrowInfo->pCatchableTypeArray` against `TryBlockMap` / `HandlerType` (exact type match, base-class match with `PMD` pointer adjustment, `catch (...)`, and qualifier/`CT_BY_REFERENCE_ONLY` checks).
     - Pass 2 drives `RtlUnwindEx` with `STATUS_UNWIND_CONSOLIDATE` (`0x80000029`), executing `UnwindMap` destructor funclets along every unwound frame and down to `tryLow - 1` on the target frame (tracking `dispUnwindHelp` to avoid double-destruction), populates the catch variable slot (by reference, bitwise copy, or copy constructor), runs the catch funclet `(handler_va, establisher_frame)`, destroys the thrown object via `ThrowInfo->pmfnUnwind` on normal catch exit, and resumes the target frame at the returned continuation IP with restored non-volatile registers.
     - Bridges nested throws and rethrows from inside catch funclets back to the parent guest frame's `CONTEXT` (using `parent_caller_context` for Pass 1 search and `parent_context` for Pass 2 unwind).
   - Wired live `std::uncaught_exceptions()` / `std::uncaught_exception()` (`__uncaught_exceptions`, `?uncaught_exceptions@std@@YAHXZ`, `?uncaught_exception@std@@YA_NXZ`) to the thread-local counter.
   - Falls back cleanly with the decorated C++ type name in the exit label (`CxxThrowException(<type>)`) if no matching catch handler exists.

2. **`MSVCP140` `basic_istream` / `basic_streambuf` Live Stream Fixes (`crates/al-runtime/src/linux64_exec.rs` + `symbol_table.rs`):**
   - Fixed `basic_istream::swap` (`hle_msvcp_istream_swap`) to preserve `basic_ios::_Mystrbuf` (`ios + 0x48..0x50`) per C++ `[basic.ios.members]`, fixing `std::ifstream` move-construction where swapping `_Mystrbuf` previously left the destination stream pointing at the emptied source `filebuf`.
   - Added live `crt_streams`-backed `sgetc`, `sbumpc`/`uflow`, `snextc`, `peek`, `_Ipfx`, `operator>>(unsigned int&)`, and `pubseekoff`.
   - Added synthetic `std::ios_base::failure` C++ exception throwing in `hle_msvcp_istream_peek` when `eofbit` is set and enabled in `ios_base::_Except` (`ios + 0x14`), which `KTX-Software`'s `NetpbmInput` uses to terminate its multi-image PPM read loop.

3. **Unit Tests (`crates/al-runtime/src/linux64_exec/tests.rs`):**
   - `entry704_cxx_eh_funcinfo_tryblock_catchable_matching_and_catch_object`: validates `FuncInfo` parsing, `IPtoStateMap` lookup, `UnwindMap` state planning down to `tryLow - 1`, exact match (`different_format@ImageInput@@`), base-class match (`std::exception` with `mdisp=0x10`), catch-all `...`, reference catch slot writes, and copy-constructor invocation.
   - `entry704_cxx_eh_rejects_malformed_metadata_and_cycles`: verifies bounds-checked rejection of bad `FuncInfo` magic, excessive `max_state`, out-of-bounds pointers, unterminated `TypeDescriptor` names, cyclic `UnwindMap` chains, and qualifier/`CT_BY_REFERENCE_ONLY` mismatches.
   - `entry704_pdata_xdata_virtual_unwind_covers_alloc_push_save_fpreg_and_chain`: verifies PE `.pdata`/`.xdata` `UNWIND_INFO` virtual unwinding across `UWOP_ALLOC_SMALL`, `UWOP_ALLOC_LARGE`, `UWOP_PUSH_NONVOL`, `UWOP_SAVE_NONVOL`, `UWOP_SET_FPREG`, and `UNW_FLAG_CHAININFO`.

4. **Modular Split for `max-blob-size` Headroom (`crates/al-runtime/src/linux64_exec/`):**
   - Extracted pure submodules with zero behavior change so `crates/al-runtime/src/linux64_exec.rs` stays well below `900 KiB` on both LF and Windows CRLF checkouts (`~841 KiB` LF / `~866 KiB` CRLF vs the `1 MiB` `max-blob-size` policy limit):
     - `cxx_eh_runtime.rs`: Entry #704 C++ EH runtime glue, trampolines (`_CxxThrowException`, `__CxxFrameHandler3`), `uncaught_exceptions`, and `TLS_CXX_EXCEPTION_STATE`.
     - `msvcp_streams.rs`: `MSVCP140` `basic_istream` / `basic_streambuf` live stream bridges and MSVC x64 RTTI `__RTDynamicCast` helpers.
     - `os_ext_hooks.rs`: `al_hle::win64_os_ext::*` runtime hook adapters, drop guards, and sandboxed child-process / NT pipe helpers used by those hooks.

## Live Verification (`KhronosGroup/KTX-Software` `v4.4.2`, Linux WSL)

Outputs and traces were written under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w110_704/` reusing the cached `v4.4.2` binaries and `tex_128.png` from `/mnt/d/AnotherLayer-cache/wsl-test-apps/w107_692/`.

| Workload | Exit | HLE Calls / Errors | W^X | Result |
| :--- | :---: | :---: | :---: | :--- |
| `toktx.exe --t2 --encode uastc out_png.ktx2 tex_128.png` | `0` (`crt_exit`) | `613` / `0` | `0` | Wrote valid 16,656-byte UASTC KTX2 (`128x128`) |
| `toktx.exe --threads 1 --t2 --encode uastc out_ppm_1t.ktx2 tex_128.ppm` | `0` (`crt_exit`) | `593` / `0` | `0` | Wrote valid 16,656-byte UASTC KTX2 (`128x128`) |
| `ktx.exe create --format R8G8B8A8_UNORM --encode uastc tex_128.png out_ktx_png.ktx2` | `0` (`crt_exit`) | `19,008` / `0` | `0` | Wrote valid 16,592-byte UASTC KTX2 (`128x128`) |
| `ktx.exe validate` (`out_png.ktx2`, `out_ppm_1t.ktx2`, `out_ktx_png.ktx2`) | `0` (`crt_exit`) | `7,687` / `0` | `0` | `Validation successful` on all outputs |
| `ktx.exe info out_png.ktx2` | `0` (`crt_exit`) | - | `0` | Confirmed `128x128`, `Level0.byteLength: 16384`, KHR DFD |
| `ktx.exe --version` | `0` (`crt_exit`) | `6,549` / `0` | `0` | Printed `ktx version: v4.4.2` |
| `ktx.exe create --raw` + `ktx.exe extract --raw` | `0` (`crt_exit`) | `18,697` / `0` & `8,440` / `0` | `0` | Byte-exact `RAW_ROUNDTRIP_OK` |

## Validation Commands

- Windows (`RUSTUP_TOOLCHAIN=1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot1`):
  - `cargo fmt --all -- --check`
  - `cargo clippy -p al-runtime --tests -j 2 -- -D warnings`
  - `cargo test -p al-runtime --lib -- --test-threads=1 -q`
  - `cargo run -p xtask -- policy`
  - `cargo run -p xtask -- devlog-check`
