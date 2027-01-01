# Entry #938: M13/M15 Deep Hardening & 1 MiB Stack Fuzzing for `al-hle` WinSock/WinINet/WinTrust & Input/RawMouse/Window and `al-shader` `spv_opt` / `spirv`

**Date:** 2027-01-01
**Branch:** `feat/entry938-m13-m15-net-hid-spvopt-hardening`
**Milestone:** M13 / M15 (defensive hardening across `al-hle` WinSock sandbox, WinINet URL/HTTP/1.1 & pointer validation, WinTrust/ImageHlp PE checksum & pointer validation, `AudioInputComBridge`, and `WindowRuntime` / raw-mouse input handling, plus `al-shader` `spv_opt` optimizer and `spirv` validator/parser on malformed and cyclic word streams, backed by 6 targeted regression and 6x 1,000-case 1 MiB stack fuzz tests)

## Summary

Audited and hardened live implementation files across `crates/al-hle/src/winsock_sandbox.rs`, `crates/al-hle/src/win64_os_ext/wininet_ext.rs`, `crates/al-hle/src/win64_os_ext/wintrust_ext.rs`, `crates/al-hle/src/audio_input_com.rs`, `crates/al-hle/src/window.rs`, `crates/al-hle/src/window/raw_mouse.rs`, `crates/al-shader/src/spv_opt.rs`, and `crates/al-shader/src/spirv.rs`, fixing real non-canonical pointer dereferences, out-of-bounds panics, integer overflows, unbounded handle/header/option growth, and CFG dominator loop termination hazards directly in `src/`:

1. **`crates/al-hle/src/audio_input_com.rs` (Boundary-crossing struct pointer SIGSEGV fix):**
   - Tightened `is_valid_ptr<T>` and `is_valid_mut_ptr<T>` to validate the full `size_of::<T>()` byte span (`addr >= 0x10000` and `addr.checked_add(size) <= MAX_GUEST_USER_ADDR`), fixing a real SIGSEGV caught by our 1 MiB stack fuzzer when a pointer just below `MAX_GUEST_USER_ADDR` (`0x0000_7FFF_FFFF_FFFD`) crossed into non-canonical address space while reading or writing multi-byte COM structs (`WaveFormatEx`, `XAudio2Buffer`, `XAudio2VoiceDetails`, `XAudio2VoiceState`, pointer out-params).

2. **`crates/al-hle/src/win64_os_ext/wininet_ext.rs` (Canonical user-mode pointer range checks and resource caps):**
   - Hardened `is_valid_guest_ptr<T>` with upper-bound canonical user-mode span validation (`MAX_GUEST_USER_ADDR = 0x0000_7FFF_FFFF_FFFF`) and added `is_valid_guest_range<T>` for bounded buffer reads/writes in `read_url_units`, `set_option_impl`, `send_request_impl`, and `read_file`.
   - Added hard resource caps (`MAX_HINTERNET_HANDLES = 4096`, `MAX_REQUEST_HEADERS = 512`, `MAX_HANDLE_OPTIONS = 256`) to prevent unbounded handle, header, or option table growth.

3. **`crates/al-hle/src/win64_os_ext/wintrust_ext.rs` (Canonical pointer range checks and catalog handle cap):**
   - Hardened `is_valid_guest_ptr<T>` with full `size_of::<T>()` canonical user-mode upper-bound validation (`MAX_GUEST_USER_ADDR`), and checked mapped PE buffer and output-pointer end addresses against `MAX_GUEST_USER_ADDR` in `check_sum_mapped_file` and `image_nt_header`.
   - Added `MAX_CAT_ADMIN_HANDLES = 4096` to `CatAdminHandleTable::allocate`.

4. **`crates/al-hle/src/window/raw_mouse.rs` (Saturating arithmetic guards):**
   - Replaced unchecked subtraction and addition in pending-queue reservation checks and keyboard break-message synthesis (`message + 1` -> `message.saturating_add(1)`) with saturating arithmetic so extreme message IDs or reservation counts cannot overflow.

5. **`crates/al-shader/src/spv_opt.rs` and `crates/al-shader/src/spirv.rs` (Synthetic opcode injection panic fix, vector count bounds, and dominator loop bounds):**
   - Rejected synthetic internal mem2reg opcodes (`OP_INTERNAL_SLOT_LOAD = 0xFF01`, `OP_INTERNAL_SLOT_STORE = 0xFF02`) inside `SpvModule::parse`, eliminating an out-of-bounds slice panic in `rename_block` when hostile SPIR-V word streams inject internal opcodes with arbitrary slot indices.
   - Restricted `OP_TYPE_VECTOR` recording in `ModuleTables::build` to valid vector lengths (`2..=16`) so malformed `OpTypeVector` counts (`u32::MAX`) cannot poison `OpVectorShuffle` index arithmetic.
   - Bounded both the outer dominator fixpoint loop and inner dominance-frontier walk in `CfgInfo::compute`, and used `checked_add` for instruction word-count stepping in `SpvModule::parse` and `transform_spirv_bindings`.

## New Regression & 6x 1,000-Case 1 MiB Stack Fuzz Suite

Added 6 integration tests (with 6x 1,000-case deterministic fuzz harnesses running inside explicit `std::thread::Builder::new().stack_size(1024 * 1024)` threads with `RUST_MIN_STACK` unset):

- `crates/al-hle/tests/entry938_net_hid_rawmouse_window_hardening_fuzz.rs`:
  - `winsock_sandbox_malformed_sockaddr_unix_and_1000_case_fuzzer_1mib_stack` (1,000 cases, 1 MiB stack)
  - `wininet_noncanonical_ptrs_url_http11_and_1000_case_fuzzer_1mib_stack` (1,000 cases, 1 MiB stack)
  - `wintrust_noncanonical_ptrs_pe_checksum_and_1000_case_fuzzer_1mib_stack` (1,000 cases, 1 MiB stack)
  - `audio_input_com_and_window_rawmouse_hardening_1000_case_fuzzer_1mib_stack` (1,000 cases, 1 MiB stack, zero COM leaks)
- `crates/al-shader/tests/entry938_spvopt_spirv_hardening_fuzz.rs`:
  - `spirv_validator_malformed_cyclic_and_1000_case_fuzzer_1mib_stack` (1,000 cases, 1 MiB stack)
  - `spv_opt_malformed_internal_opcodes_cyclic_and_1000_case_fuzzer_1mib_stack` (1,000 cases, 1 MiB stack)

## Verification

- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `unset RUST_MIN_STACK`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --lib --test "entry938*" -j 3`: PASS (1,381 unit passed, 1 ignored + 4/4 Entry #938).
  - `cargo test -p al-shader --lib --test "entry938*" -j 3`: PASS (295 unit passed + 2/2 Entry #938).
- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-hle -p al-shader --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-hle --test "entry938*" -j 3`: PASS (4/4).
  - `cargo test -p al-shader --test "entry938*" -j 3`: PASS (2/2).
- **Repository policy & devlog checks:**
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
