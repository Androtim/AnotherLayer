# Entry 0714: M13 Harden `mfplat_h264.rs` and `mfplat_com.rs` with 1,000-Case Fuzz Harnesses

## What Changed

We audited and hardened the H.264 video decoder (`crates/al-hle/src/mfplat_h264.rs`) and the Media Foundation COM layer (`crates/al-hle/src/mfplat_com.rs`) against integer overflows, out-of-bounds access, bad guest pointers, and unbounded reference buffer growth. Both modules now include targeted edge-case unit tests and deterministic 1,000-case fuzz harnesses using zero external crates.

### `mfplat_h264.rs`
- Guarded `find_start_code` against `from + 3` overflow near `usize::MAX`.
- Replaced unchecked `slice_qp_y` arithmetic in `parse_slice_header` with `checked_add`, returning `MF_E_UNSUPPORTED_BYTESTREAM_TYPE` on extreme `slice_qp_delta` values instead of panicking or wrapping.
- Widened `update_qp_y` to `i64` so extreme `qp_delta` values wrap cleanly without signed overflow panics.
- Hardened `Dpb::mark_reference` MMCO handling (`UnusedShortTerm`, `ShortToLongTerm`, `MaxLongTermIdx`) using `i64` arithmetic to eliminate signed overflow panics on `u32::MAX` or `0x8000_0000` operands, and ensured long-term picture insertion always evicts when `entries.len() >= cap` so the DPB never exceeds `MAX_DPB_FRAMES`.
- Hardened `H264Decoder::compute_poc` POC types 0, 1, and 2 using `i64` intermediates and wrapping arithmetic to handle extreme `delta_pic_order_cnt` and offset values cleanly.
- Guarded `ref_list0` indexing in both CAVLC (`decode_slice`) and CABAC (`decode_slice_cabac`) P-slice skip paths with `.first()`, and guarded `skip_run` against `mb_addr + skip_run` overflow.
- Replaced unchecked timestamp/duration multiplications in `parse_annex_b_h264` with `saturating_mul`, and replaced direct slicing in `decode_annex_b_h264_frame` with checked `offset + size` and `.get()`.
- Added `hardening_edge_cases_h264_overflows_and_bounds` and `fuzz_h264_1000_cases_no_panics_or_oom`.

### `mfplat_com.rs`
- Added canonical 64-bit address validation (`is_canonical_addr`) inside `is_valid_guest_ptr` and `is_valid_guest_mut_ptr` so non-canonical pointers such as `0xDEAD_BEEF_DEAD_BEEF` and `0x8000_0000_0000_0000` are rejected cleanly with `E_POINTER` or `E_INVALIDARG`.
- Fixed `MfDxgiBufferState::scanline0_and_pitch` so `pitch == i32::MIN` no longer panics on negation when computing negative row pitch.
- Clamped `pos_100ns` to `>= 0` at entry to `MfSourceReaderState::seek_to_100ns` so negative timestamps cannot sign-extend and overflow `u128` sample-rate multiplication.
- Added `hardening_edge_cases_mf_com_pointers_and_overflows` and `fuzz_mf_com_1000_cases_no_panics`.

## Verification
- Windows `cargo clippy -p al-hle --tests -j 2 -- -D warnings` (toolchain `1.98.1-x86_64-pc-windows-gnu`, `target-cpu-slot1`): PASS.
- WSL `cargo fmt --all -- --check` (`target-wsl-slot3`): PASS.
- WSL `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: PASS.
- WSL `cargo test -p al-hle -j 2 --lib mfplat_h264`: 38 passed, 0 failed (0.66s).
- WSL `cargo test -p al-hle -j 2 --lib mfplat_com`: 52 passed, 0 failed, 1 ignored (0.85s).
- WSL `cargo run -p xtask -- policy`: PASS (1346 files scanned).
- WSL `cargo run -p xtask -- devlog-check`: PASS (48 progress/trace files validated).

Note: Our new `mfplat_com` edge-case test caught a `SIGSEGV` when `usize::MAX` (a kernel-space canonical address) bypassed the initial canonical check in `is_valid_guest_ptr`. Tightening `is_canonical_addr` to `addr <= 0x0000_7FFF_FFFF_FFFF` on 64-bit resolved it cleanly.
