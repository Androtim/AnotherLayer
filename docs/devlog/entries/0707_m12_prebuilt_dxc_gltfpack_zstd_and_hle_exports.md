# Entry #707: M12 Prebuilt `dxc.exe`, `gltfpack.exe`, and `zstd.exe` on Linux plus `OLEAUT32` `#313`/`#314` and Real `IMalloc`

**Date:** 2026-12-23
**Branch:** `entry707-m12-prebuilt-dxc-gltfpack-zstd-and-hle-exports`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-tested three unmodified official prebuilt Windows x64 open-source toolchains (zero recompilation, zero new external crates, permissive licenses) under `al-run --exec <exe> --no-gpu` on Linux WSL: `microsoft/DirectXShaderCompiler` `v1.10.2611` (`NCSA/LLVM`, C++ MSVC), `zeux/meshoptimizer` `v1.3` (`MIT`, C++ MSVC), and `facebook/zstd` (`meta/zstd`) `v1.6.0` (`BSD-3-Clause`, C MinGW-w64).

All three toolchains passed every end-to-end workload with `hle_errors=0`, `wx_violations=0`, `rows_lost=0`, and `live_com_leaked=0`, and every generated artifact passed independent Python verification:

- **`microsoft/DirectXShaderCompiler` `v1.10.2611` (`NCSA/LLVM`, C++ MSVC):** Initially failed before launch with one unresolved import (`OLEAUT32.dll!#314`, `VarBstrCmp`). Inspecting `dxcompiler.dll` (`22,462,304` B, `43,896` functions, `4,493,042` decoded instructions) also surfaced `OLEAUT32.dll!#313` (`VarBstrCat`). After adding `VarBstrCat` (`#313`) and `VarBstrCmp` (`#314`) in `engine_ui_sys.rs` + `mod.rs`, `dxc.exe` resolved all `126/126` imports (`unresolved=0`) but exited `1` right after calling `ole32.dll!CoGetMalloc`, which was stubbed to return `E_NOTIMPL` in `gui_apps_batch2.rs`. Replacing that stub with a real Win64 `IMalloc` singleton COM vtable backed by `ole32.rs`'s `ComRuntimeState` unlocked full end-to-end execution of `dxc.exe`, `dxcompiler.dll`, and `dxil.dll`: `--version`, `-help`, SM6.0 vertex shader (`vs_6_0`) compilation to `simple_vs.dxil` (`4,760` B, valid `DXBC` container), SM6.0 compute shader (`cs_6_0`) compilation to `simple_cs.dxil` (`3,928` B, valid `DXBC` container), `-dumpbin` LLVM/DXIL disassembly of both shaders, and `-spirv` compilation to `simple_vs.spv` (`1,536` B, valid SPIR-V `1.0`).
- **`zeux/meshoptimizer` `v1.3` (`MIT`, C++ MSVC, `gltfpack.exe`):** Resolved `101/101` imports (`unresolved=0`) out of the box. `-v` printed `gltfpack 1.3` (`exit_code=0`), `-h` printed the full usage text (`exit_code=1` by design in `meshoptimizer`), and packing a synthetic 400-vertex / 722-triangle PBR wave-grid `.gltf` scene (`1,934` B JSON + `21,464` B binary = `23,398` B) produced `out.glb` (`10,288` B, `56.0%` smaller) with valid `glTF` v2 magic, matching declared length, JSON chunk (`1,128` B, `0x4e4f534a`), binary chunk (`9,132` B, `0x004e4942`), `KHR_mesh_quantization`, `1` material, `1` mesh, and `3` accessors.
- **`facebook/zstd` `v1.6.0` (`BSD-3-Clause`, C MinGW-w64, `zstd.exe`):** Resolved `113/113` imports (`unresolved=0`) out of the box. `--version` printed `*** Zstandard CLI (64-bit) v1.6.0, by Yann Collet ***`, `-19` compressed a deterministic `4,194,304` B mixed text/random payload to `1,235,900` B (`29.47%`), `-T4` compressed it to `1,299,172` B (`30.97%`), `-t` verified both archives (`exit_code=0`), and `-d` restored both outputs with exact SHA-256 round-trip parity.

## Official Binaries

All downloaded archives, extracted binaries, fixtures, scripts, logs, traces, and outputs were stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w111_707/`.

- `dxc_2026_11_26.zip` (`v1.10.2611`, `32,522,444` B): `c3a3a2ae487b80907671eb2b141749a875fe316f50de228d1bf20eb96374f113`
  - `https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.10.2611/dxc_2026_11_26.zip`
- `gltfpack-windows.zip` (`v1.3`, `1,482,895` B): `f6e9c09d66af23da3da71b86f0652d2413e81c734e0aecd1cd3d0e6e6e8645c0`
  - `https://github.com/zeux/meshoptimizer/releases/download/v1.3/gltfpack-windows.zip`
- `zstd-v1.6.0-win64.zip` (`v1.6.0`, `1,560,495` B): `d1b4337932739f4dca65c9e98517d1dc6724d6f378dfff2ebb0ead81b9e6d4f2`
  - `https://github.com/meta/zstd/releases/download/v1.6.0/zstd-v1.6.0-win64.zip`

| Binary | Version | License | Size | SHA-256 | PE Profile |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `dxc.exe` | `v1.10.2611` | NCSA/LLVM | `1,366,336` B | `b72f208e5df4d40c7eb52a241942f49f88dccc377af6701b4b575f80a8b1cc0c` | 7 sections, 56 reloc blocks / 7,372 entries, 32 B TLS (0 callbacks), 1,751 SEH, 109,526 insns, 126 imports (Linux `126/126`) |
| `dxcompiler.dll` | `v1.10.2611` | NCSA/LLVM | `22,462,304` B | `518cca724267f5d89e1ab5610b70cdcb29311ed65bb9f20ce956f451e7245238` | 7 sections, 352 reloc blocks / 55,094 entries, 28 B TLS (0 callbacks), 43,896 SEH, 4,493,042 insns, 146 imports |
| `dxil.dll` | `v1.10.2611` | NCSA/LLVM | `2,070,824` B | `5f85c590a2580c261c8969d1667b8ffeb9bd4bb4e983e067ec880ae4e7039b85` | 7 sections, 43 reloc blocks / 4,348 entries, 28 B TLS (0 callbacks), 5,316 SEH, 396,459 insns, 114 imports |
| `gltfpack.exe` | `v1.3` | MIT | `2,985,984` B | `a082a0db2332908133100332caeeddaa304afcf5e8094adc755ebdea8c720984` | 7 sections, 27 reloc blocks / 1,548 entries, no TLS, 4,919 SEH, 522,382 insns, 101 imports (Linux `101/101`) |
| `zstd.exe` | `v1.6.0` | BSD-3-Clause | `1,548,299` B | `9bcb7c177aeac2cac5855683281af2dad59485bb45a43bea1e7716684ae2b408` | 10 sections (MinGW `.eh_fram`/`.xdata`), 11 reloc blocks / 572 entries, no TLS, 1,133 SEH, 297,476 insns, 113 imports (Linux `113/113`) |

## HLE Changes (`crates/al-hle/src/win64_os_ext/`)

Strictly scoped edits inside `crates/al-hle/src/win64_os_ext/` (zero external crates, zero changes to `Cargo.toml`/`Cargo.lock`):

1. `crates/al-hle/src/win64_os_ext/engine_ui_sys.rs` + `crates/al-hle/src/win64_os_ext/mod.rs`
   - Added `oleaut32.dll!VarBstrCat` (ordinal `#313`) and `oleaut32.dll!VarBstrCmp` (ordinal `#314`), matching both name and ordinal lookups (`"VarBstrCat" | "#313"`, `"VarBstrCmp" | "#314"`).
   - Added `read_bstr_units` (reads `bstr_allocs` first, then falls back to the standard Win32 4-byte byte-length prefix at `bstr - 4` so untracked guest or `oleaut32_com` BSTRs work seamlessly) and `sys_alloc_string_units` (allocates tracked 8-byte-aligned BSTRs preserving embedded NULs so `SysFreeString` frees them cleanly).
   - `VarBstrCmp` treats `NULL` BSTRs as empty strings per Microsoft's documented contract, supports `NORM_IGNORECASE` (`0x1`), and returns `VARCMP_LT` (`0`), `VARCMP_EQ` (`1`), or `VARCMP_GT` (`2`).
   - Added unit test `entry707_oleaut32_var_bstr_cat_and_cmp_work_by_name_and_ordinal`.
2. `crates/al-hle/src/win64_os_ext/ole32.rs` + `crates/al-hle/src/win64_os_ext/gui_apps_batch2.rs`
   - Added `ComRuntimeState::task_mem_size` in `ole32.rs` to report the tracked requested allocation size for `IMalloc::GetSize`.
   - Replaced the `E_NOTIMPL` stub in `gui_apps_batch2.rs!hle_co_get_malloc` with a real static Win64 `IMalloc` singleton COM vtable (`QueryInterface` for `IID_IUnknown`/`IID_IMalloc`, `AddRef`, `Release`, `Alloc`, `Realloc`, `Free`, `GetSize`, `DidAlloc`, `HeapMinimize`) backed directly by `default_os_ext().com`.
   - Stored vtable entries as `*const ()` function pointers to avoid integer casts during const evaluation and stay MSRV `1.80.0` clean.
   - Added unit test `entry707_co_get_malloc_returns_working_imalloc`.

## Live Run Results (`al-run --exec <exe> --no-gpu`)

Executed with rebuilt `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run` on branch `entry707-m12-prebuilt-dxc-gltfpack-zstd-and-hle-exports` (branched from `cff03e2`).

### `microsoft/DirectXShaderCompiler` `v1.10.2611` (C++ MSVC, NCSA/LLVM)

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `dxc.exe --version` | `0` (`ExitProcess`) | `1,154` / `0` | `0` | `536.24ms` | Printed `dxcompiler.dll: 1.10(5607-b6a4228f)(1.10.2611.19) - 1.10.2611.19 (b6a4228f9)` |
| `dxc.exe -help` | `0` (`ExitProcess`) | `1,857` / `0` | `0` | `487.79ms` | Printed full HLSL compiler CLI usage |
| `dxc.exe -T vs_6_0 -E main -Fo out/dxc/simple_vs.dxil fixtures/dxc/simple_vs.hlsl` | `0` (`ExitProcess`) | `17,451` / `0` | `0` | `522.99ms` | `4,760` B `DXBC` v1 (`SFI0`, `ISG1`, `OSG1`, `PSV0`, `STAT`, `HASH`, `DXIL`) |
| `dxc.exe -T cs_6_0 -E main -Fo out/dxc/simple_cs.dxil fixtures/dxc/simple_cs.hlsl` | `0` (`ExitProcess`) | `14,904` / `0` | `0` | `514.36ms` | `3,928` B `DXBC` v1 (`SFI0`, `ISG1`, `OSG1`, `PSV0`, `STAT`, `HASH`, `DXIL`) |
| `dxc.exe -dumpbin out/dxc/simple_vs.dxil` | `0` (`ExitProcess`) | `4,043` / `0` | `0` | `502.38ms` | Full input/output signatures, `PSVRuntimeInfo`, `cbuffer Transform`, `ViewId`, DXIL IR |
| `dxc.exe -dumpbin out/dxc/simple_cs.dxil` | `0` (`ExitProcess`) | `3,740` / `0` | `0` | `497.39ms` | `NumThreads=(8,8,1)`, `Params`/`src`/`dst` resource bindings, DXIL IR |
| `dxc.exe -spirv -T vs_6_0 -E main -Fo out/dxc/simple_vs.spv fixtures/dxc/simple_vs.hlsl` | `0` (`ExitProcess`) | `35,498` / `0` | `0` | `560.13ms` | `1,536` B (`384` words), magic `0x07230203`, SPIR-V `1.0`, bound `53` |

Every `dxc.exe` run recorded `dyn_load=18`, `dyn_proc=40`, `rows_lost=0`, `live_com_leaked=0`.

### `zeux/meshoptimizer` `v1.3` (C++ MSVC, MIT)

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `gltfpack.exe -v` | `0` (`ExitProcess`) | `103` / `0` | `0` | `149.43ms` | Printed `gltfpack 1.3` |
| `gltfpack.exe -h` | `1` (`ExitProcess`) | `169` / `0` | `0` | `163.55ms` | Printed full CLI help (`gltfpack` exits `1` on `-h` by design) |
| `gltfpack.exe -i fixtures/gltf/mesh.gltf -o out/gltf/out.glb` | `0` (`ExitProcess`) | `409` / `0` | `0` | `191.00ms` | Packed `23,398` B input to `10,288` B `glTF` v2 GLB (`56.0%` smaller, `KHR_mesh_quantization`) |

### `facebook/zstd` `v1.6.0` (C MinGW-w64, BSD-3-Clause)

| Workload | Exit | HLE Calls / Errors | W^X | Wall | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `zstd.exe --version` | `0` (`crt_exit`) | `20` / `0` | `0` | `125.67ms` | Printed `*** Zstandard CLI (64-bit) v1.6.0, by Yann Collet ***` |
| `zstd.exe -19 -f -o out/zstd/payload_19.zst fixtures/zstd/payload_4m.bin` | `0` (`crt_exit`) | `142` / `0` | `0` | `1,127.14ms` | `4,194,304` B -> `1,235,900` B (`29.47%`) |
| `zstd.exe -T4 -f -o out/zstd/payload_t4.zst fixtures/zstd/payload_4m.bin` | `0` (`crt_exit`) | `130` / `0` | `0` | `459.62ms` | `4,194,304` B -> `1,299,172` B (`30.97%`) |
| `zstd.exe -t out/zstd/payload_19.zst` | `0` (`crt_exit`) | `373` / `0` | `0` | `151.11ms` | Integrity verified (`4,194,304` bytes) |
| `zstd.exe -t out/zstd/payload_t4.zst` | `0` (`crt_exit`) | `381` / `0` | `0` | `155.06ms` | Integrity verified (`4,194,304` bytes) |
| `zstd.exe -d -f -o out/zstd/roundtrip_19.bin out/zstd/payload_19.zst` | `0` (`crt_exit`) | `393` / `0` | `0` | `631.41ms` | Byte-exact SHA-256 match with `payload_4m.bin` |
| `zstd.exe -d -f -o out/zstd/roundtrip_t4.bin out/zstd/payload_t4.zst` | `0` (`crt_exit`) | `402` / `0` | `0` | `719.03ms` | Byte-exact SHA-256 match with `payload_4m.bin` |

## Fixture & Output SHA-256 Hashes

- `fixtures/dxc/simple_vs.hlsl` (`504` B): `f17f981343b9d4435a5d3aefe14fe82c820795732b381429d42a3a84c784c81e`
- `fixtures/dxc/simple_cs.hlsl` (`391` B): `65df4b7ab9a48479297fca8129c117ee6ad495ebd883dc6a5cd4e86ba996891f`
- `out/dxc/simple_vs.dxil` (`4,760` B): `c7f9236fc780373db6b8c14825242c0834f44e9dbe72f7bb9c014f1786a49ed5`
- `out/dxc/simple_cs.dxil` (`3,928` B): `90cf8f8db2d5ba4d991a8acda81a3153348692656a64d3eb1d48a7f0919a3ab1`
- `out/dxc/simple_vs.spv` (`1,536` B): `333ab5ce2adb4e0b1bd0b10ffa51fb71e7499066bee91992c0139e35c69c102d`
- `fixtures/gltf/mesh.gltf` (`1,934` B): `0530ae41589214dc7bd24d255506899290f2e6cf40f8dc0bbd927ec3db9c3d80`
- `fixtures/gltf/mesh.bin` (`21,464` B): `901b3fc906605f10410bd6226b70b0f4343ed74bfcdf888a0b7ed873ab0d0880`
- `out/gltf/out.glb` (`10,288` B): `edeac5704cae16db3e0b5b1b14e95e31388b65fe840421ad118434e37b54311f`
- `fixtures/zstd/payload_4m.bin` (`4,194,304` B): `5c0e9d905c13be777ed6bd9da86d57351cba067953a5343c76ecc7128ed94a5e`
- `out/zstd/payload_19.zst` (`1,235,900` B): `45e7b1be8e45bb0acb20e9ed3e69646b089ede2c19edcc1ce4c0ba9e50eb019f`
- `out/zstd/payload_t4.zst` (`1,299,172` B): `5d9e5ad1fae9335e9cf629d5a17c28cd2b01bd754e3f515a9b41e59aa5f44c36`
- `out/zstd/roundtrip_19.bin` (`4,194,304` B): `5c0e9d905c13be777ed6bd9da86d57351cba067953a5343c76ecc7128ed94a5e` (exact match)
- `out/zstd/roundtrip_t4.bin` (`4,194,304` B): `5c0e9d905c13be777ed6bd9da86d57351cba067953a5343c76ecc7128ed94a5e` (exact match)

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only; `36.56s`).
- WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` warnings; `2m 35s`).
  - `cargo test -p al-hle -j 2 --lib -q`: passed (`1164 passed; 0 failed; 1 ignored; 11.93s`), including `entry707_oleaut32_var_bstr_cat_and_cmp_work_by_name_and_ordinal` and `entry707_co_get_malloc_returns_working_imalloc`.
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0.06s`).
  - `cargo run -p xtask -- policy`: `PASS (1334 files scanned under /mnt/d/AnotherLayer-wt-707)`.
  - `cargo run -p xtask -- devlog-check`: `PASS (48 progress/trace files validated under /mnt/d/AnotherLayer-wt-707)`.
