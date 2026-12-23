# Entry #666: M15 `al-loader` PE64 Edge-Case Audit and 5,000-Case Deterministic Fuzz Suite

## Summary

Audited `crates/al-loader/src/` for malformed and adversarial PE64 edge cases across delay-load imports (`DataDirectory[13]`), export directories and forwarder chains (`DataDirectory[0]`), `.pdata` / `UNWIND_INFO` (`DataDirectory[3]`), and base relocations (`DataDirectory[5]`). No new panic, infinite-loop, or stack-overflow bugs were uncovered in `crates/al-loader/src/`; existing bounds checks, `checked_add` / `checked_sub` arithmetic, cycle-detection sets, iterative unwind walkers, and entry-count limits already guard these paths cleanly.

Added `crates/al-loader/tests/entry666_pe64_adversarial_5000_fuzz.rs` with zero external crates:

1. **Delay-load imports (`DataDirectory[13]`):** Verifies huge name RVAs (`0xFFFF_FFF0`) are rejected, legacy VA descriptors (`grAttrs = 0`) below `ImageBase` fail cleanly, unterminated descriptor tables are rejected, and `delay_imports::parse_delay_imports_from_mapped` parses valid mapped `.didat` descriptors.
2. **Export directory & forwarder chains (`DataDirectory[0]`):** Verifies `DLL.Symbol` and `DLL.#Ordinal` forwarder parsing, malformed forwarder rejection, `u64`-widened `is_forwarded_export_rva` boundary handling without `u32` wraparound, `OrdinalBase` overflow (`u32::MAX`), zero-count export directories, oversized `NumberOfFunctions`, and immediate detection of cyclic forwarder chains.
3. **`.pdata` / `UNWIND_INFO` (`DataDirectory[3]`):** Verifies rejection of direct self-referential and 2-node circular `UNW_FLAG_CHAININFO` chains, correct 4-byte padding for odd unwind code counts (count = 3), and rejection of truncated multi-slot opcodes (`UWOP_ALLOC_LARGE`, `UWOP_SAVE_NONVOL_FAR`, `UWOP_SAVE_XMM128_FAR`).
4. **Base relocations (`DataDirectory[5]`):** Verifies zero `SizeOfBlock` with non-zero `VirtualAddress` fails cleanly without looping, truncated `IMAGE_REL_BASED_HIGHADJ` entries are rejected, and `DIR64` relocations crossing a 4 KiB page boundary apply inside image bounds and fail cleanly past image end.
5. **5,000-case deterministic mutation fuzz suite:** Mutates a full synthetic PE64 image (headers, sections, exports, imports, delay imports, `.pdata`/`.xdata`, `.reloc`, TLS, and truncations) across 5,000 `SplitMix64` seeds with zero panics, zero hangs, and completion well under the 5s budget (0.12s on Windows debug).

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo fmt -- --check crates/al-loader/tests/entry666_pe64_adversarial_5000_fuzz.rs`: passed.
  - `cargo clippy -p al-loader --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-loader -q`: 120 passed, 0 failed (`entry666_pe64_adversarial_5000_fuzz`: 5 passed in 0.12s).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-loader --tests -j 2 -- -D warnings`: passed.
  - `cargo test -p al-loader -q`: 120 passed, 0 failed (`entry666_pe64_adversarial_5000_fuzz`: 5 passed in 0.09s).
  - `xtask policy`: PASS (1275 files scanned).
  - `xtask devlog-check`: PASS (48 progress/trace files validated).
