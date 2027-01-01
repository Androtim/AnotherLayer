# Entry #964: Generic PE64 Static TLS Slot-0 (`local-exec`) Redirection

**Date:** 2027-01-01
**Branch:** `fix/entry964-guest-tls-slot0`
**Milestone:** Core PE64 Loader & Runtime Hardening (Unified `_tls_index` and hardcoded `gs:[0x58][0]` static TLS resolution for manually mapped PE64 executables)

## Summary

1. **Root Cause (Windows PE64 `local-exec` Static TLS):**
   - MSVC and Clang PE64 `.exe` binaries compiled with `local-exec` static TLS emit both `_tls_index`-indexed accesses (`mov eax, [_tls_index]; mov rdx, gs:[0x58]; mov rax, [rdx + rax*8]`) and hardcoded Slot-0 accesses (`mov reg, gs:[0x58]; mov reg, [reg]`) because the Windows OS loader always assigns TLS index `0` to a process's main executable.
   - When `al-run.exe` manually maps a PE64 guest executable, `gs:[0x58][0]` belongs to the host runner itself (typically only 8 bytes), while `GuestTlsModule` allocates an OS-managed non-zero TLS slot `K` for the guest.
   - Any guest `local-exec` write against hardcoded `slot[0]` overruns the host's 8-byte `slot[0]` heap allocation, corrupting adjacent heap chunk headers (`0xC0000374 STATUS_HEAP_CORRUPTION`) or reading garbage pointers (`0xC0000005 STATUS_ACCESS_VIOLATION`).

2. **Flag-Preserving `gs:[0x58]` Redirection in `al-loader` (`crates/al-loader/src/tls.rs`, `crates/al-loader/src/pdata_isa.rs`):**
   - Added `build_tls_slot0_trampoline_stub` and `rewrite_guest_tls_slot0_in_mapped_image` (with `TlsSlot0RewriteReport`).
   - Walks all executable PE64 sections, scanning `.pdata` `RUNTIME_FUNCTION` ranges at decoded x86-64 instruction boundaries and non-`.pdata` gaps (such as leaf functions without unwind entries) for `mov r64, qword ptr gs:[0x58]` (both 9-byte SIB `0x25` disp32 across all 15 non-`rsp` GPRs and 11-byte `moffs64` `A1` encodings).
   - Patches each site in-place with `CALL rel32` + `NOP` padding targeting at most 15 shared per-GPR stubs (`mov rA, gs:[0x58]; lea rA, [rA + K*8]; ret`), preserving all `RFLAGS` (including the `r12` SIB byte `0x24`), keeping `teb_tls[0]` and host `std::thread_local!` completely untouched, and remaining immune to concurrent `TEB.ThreadLocalStoragePointer` reallocations during DLL loads.

3. **W^X-Compliant Trampoline Tail & Runtime Wiring (`crates/al-runtime/src/mapper.rs`, `crates/al-runtime/src/external_exec.rs`):**
   - Extended `MappedPe64Image` with `map_from_pe_with_exec_tail`, `exec_tail_rva`, and `as_mut_slice_with_exec_tail` to reserve one contiguous 4 KiB page immediately after `aligned_size` (guaranteed within `+/- 2 GiB` for `CALL rel32`, initialized to `0xCC`, and locked to `PAGE_EXECUTE_READ` on `finalize_wx_protections`).
   - Updated `run_native_win64` to present `_tls_index = 0` to the guest (matching native Windows main-executable ABI) and redirect guest `gs:[0x58]` loads to `&teb_tls[os_tls_index]`, so both `_tls_index`-indexed and hardcoded Slot-0 accesses resolve to the exact same OS-managed per-thread guest TLS block across the main thread, `CreateThread` workers, threadpool threads, and TLS callbacks.

4. **End-to-End Regression Coverage (`crates/al-runtime/tests/entry964_guest_static_tls_slot0.rs`):**
   - Builds a relocatable PE64 executable with an 8 KiB static TLS block (512 B template + 7,680 B zero-fill), exercises both `_tls_index`-indexed and hardcoded Slot-0 accesses (including `r12` and a non-`.pdata` leaf helper using `moffs64`) across both the main thread and a `CreateThread` worker across repeated back-to-back runs, and verifies zero heap corruption, per-thread isolation, and intact host `std::thread_local!`.

## Verification

- **Windows (`C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -j 3 -p al-loader tls`: PASS.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -j 3 -p al-runtime --test entry964_guest_static_tls_slot0`: PASS.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -j 3 -p al-runtime --lib static_tls` and `--lib guest_tls`: PASS.
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-loader -j 3`: PASS.
  - `cargo test -p al-runtime --lib -j 3`: PASS.
  - `cargo test -p al-runtime --test entry964_guest_static_tls_slot0 -j 3`: PASS.
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
