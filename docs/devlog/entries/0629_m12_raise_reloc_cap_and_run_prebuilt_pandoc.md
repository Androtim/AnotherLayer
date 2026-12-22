# Entry #629: M12/M15 Raise `al-loader` `MAX_RELOC_ENTRIES` Cap and Run Prebuilt Haskell `pandoc.exe 3.15`

**Date:** 2026-12-22
**Branch:** `entry629-m12-raise-reloc-cap-and-run-prebuilt-pandoc`
**Milestone:** M12 (App Compatibility) / M15 (Loader Hardening)

## Summary

Entry #622 found that the unmodified 250 MiB Windows x86_64 release of `pandoc.exe 3.15` (Haskell GHC Runtime System plus C libraries and Lua 5.4) has `4,188` valid relocation blocks and `1,317,706` base relocation entries, exceeding `crates/al-loader/src/reloc.rs`'s old `MAX_RELOC_ENTRIES = 1_048_576` safety cap.

This entry raises `MAX_RELOC_ENTRIES` to `4_194_304` (4M entries), adds a unit test covering both the >1.3M pass case and the >4M rejection guard, and runs the unmodified 250 MiB `pandoc.exe 3.15` directly under `al-run --exec` on Linux WSL. `pandoc.exe` passed PE64 inspection with `unresolved=0` across all 516 imports, printed `--version`, and converted a Markdown document (headings, table, Rust code block, inline and display LaTeX math, list) into valid HTML5, JSON AST, LaTeX, and `.docx` files.

Zero external crates were added. Only `crates/al-loader/src/reloc.rs` and this devlog entry were modified.

## Loader Change (`crates/al-loader/src/reloc.rs`)

- Raised `MAX_RELOC_ENTRIES` from `1_048_576` to `4_194_304` (4M entries), keeping a bounded safety limit against malformed inputs while allowing large native binaries produced by GHC RTS and similar toolchains.
- Checked neighboring `al-loader` limits for 250+ MiB PE64 images:
  - `MAX_RELOC_BLOCKS` is `65_536` (well above `pandoc.exe`'s `4,188` blocks).
  - `map_image_buffer` `size_of_image` limit in `crates/al-loader/src/lib.rs` is `512 MiB` (well above `pandoc.exe`'s `0xb029000` / ~176 MiB virtual image).
  - `MAX_RUNTIME_FUNCTIONS_GUARD` in `crates/al-loader/src/pdata_isa.rs` is `4_000_000` (well above `pandoc.exe`'s `3,118` `.pdata` entries).
- Added unit test `parses_large_reloc_table_above_1m_and_rejects_above_4m_cap`:
  - Builds a synthetic `.reloc` directory with `1,320,000` `DIR64` entries across valid blocks and verifies `parse_base_relocations` accepts it.
  - Builds a synthetic `.reloc` directory with `MAX_RELOC_ENTRIES + 1` (`4,194,305`) entries and verifies it is rejected with `ErrorKind::ParseError` citing `4194304`.

## Live Test: Unmodified `pandoc.exe 3.15` Under `al-run --exec`

Binary reused from `/mnt/d/AnotherLayer-cache/wsl-test-apps/w90_622/prebuilt/pandoc/pandoc-3.15/pandoc.exe`:

- **Size:** `250,831,624` bytes
- **SHA-256:** `9cc4872a05c76f20584b8cf57ddda21e4b4ee472e7a03c6bcfa314ad0f4f8025`
- **All outputs/logs/traces:** `/mnt/d/AnotherLayer-cache/wsl-test-apps/w92_629/`

### `--inspect-only` Result

- `Headers: ImageBase=0x0000000140000000 EntryRVA=0x00001430 SizeOfImage=0xb029000 Subsystem=3 ASLR=true NX=true HighEntropy=true`
- `Sections (18): .text:RX .rdata:R .buildid:R .data:RW .pdata:R .eh_fram:R .rdata:RW .tls:RW .rsrc:R .reloc:R /4:R /18:R /33:R /46:R /58:R /70:R /81:R /95:R`
- `Relocs: 4188 blocks, 1317706 entries | TLS: 16 B template + 0 B zero-fill (2 callbacks)`
- `.pdata SEH & AMD-ISA: 3118 functions, 482806 decoded insns, 0 AMD-only rewrite sites`
- `Imports (24 DLLs, 516 symbols): hle_intercepted=39 host_forwarded=467 hle_stubbed=10 unresolved=0`
- `Linux HLE Import Coverage: handled=514/516 unresolved=2` (`KERNEL32.dll!GetSystemTimeAdjustment`, `KERNEL32.dll!SetSystemTime`)

### Conversion Runs (Relative Paths in `w92_629/`)

Input `sample.md` (`742` bytes) includes H1/H2 headings, a 4-row Markdown table, a fenced Rust code block, inline and display LaTeX math, and a bulleted list with bold, italic, link, and inline code.

| Command | Output File | Output Verified | Telemetry | Exit Code |
| :--- | :--- | :--- | :--- | :--- |
| `--version` | stdout | Printed `pandoc 3.15`, `+server +lua`, `Lua 5.4`, Windows user data path | `hle_calls=990`, `hle_errors=0`, `relocs=1317706`, `wx_violations=0`, `wall=1159.98ms` | `1` (shutdown `OpenThread`) |
| `-s -t html5 -o out.html sample.md` | `out.html` (`10,394` B) | Valid `<!DOCTYPE html>`, headings, `<table>`, syntax-highlighted Rust block, MathML `<math>` for `E = mc^2` and integral | `hle_calls=1322`, `hle_errors=0`, `api-ms-win-crt-private=59796`, `api-ms-win-crt-string=6633`, `wall=5311.78ms` | `1` (shutdown `OpenThread`) |
| `-t json -o out.json sample.md` | `out.json` (`4,465` B) | Valid JSON, `pandoc-api-version: [1, 24]`, `11` AST blocks | `hle_calls=1129`, `hle_errors=0`, `api-ms-win-crt-private=2336`, `api-ms-win-crt-string=1161`, `wall=1535.08ms` | `1` (shutdown `OpenThread`) |
| `-t latex -o out.tex sample.md` | `out.tex` (`1,516` B) | Valid `\section`, `\begin{longtable}`, `\begin{Highlighting}`, `\(E = mc^2\)`, `\[\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}\]` | `hle_calls=1116`, `hle_errors=0`, `api-ms-win-crt-private=8715`, `api-ms-win-crt-string=2233`, `wall=1337.11ms` | `1` (shutdown `OpenThread`) |
| `-o out.docx sample.md` | `out.docx` (`11,987` B) | Valid ZIP (`testzip() == None`, 16 entries), well-formed `word/document.xml` (`9,520` B) containing headings, table, and code block | `hle_calls=2463`, `hle_errors=0`, `api-ms-win-crt-private=129435`, `api-ms-win-crt-string=9333`, `wall=1356.01ms` | `1` (shutdown `OpenThread`) |

### Follow-Up Issue Found Outside `crates/al-loader/`

Every run printed its full output or flushed its complete converted file with `hle_errors=0` and `rows_lost=0`, then at shutdown GHC RTS reported:

```text
pandoc.exe: osThreadIsAlive: OpenThread: The parameter is incorrect.
```

and exited with code `1` via `crt_exit`. Also, passing Linux POSIX paths (`/mnt/d/.../sample.md`) as guest arguments failed with `withBinaryFile: does not exist`; relative Windows paths succeeded immediately. Fixing `OpenThread` in `crates/al-hle/` is left as a separate follow-up to preserve strict file disjointness.

## Verification

Run in WSL with `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`:

- `cargo fmt --all -- --check`: passed
- `cargo clippy -p al-loader --tests -j 2 -- -D warnings`: passed
- `cargo test -p al-loader -q`: passed (69 unit + 43 integration tests)
- `cargo run -p xtask -- policy`: passed
- `cargo run -p xtask -- devlog-check`: passed
