# Entry #789: M12 Batch 18 Real Win64 C/C++/Go Apps Live-Verified on Linux

**Date:** 2026-12-24
**Branch:** `entry789-m12-ninja-sqlite3-gltfpack-ktx-age-batch18`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and live-verified eight official, unmodified Windows x64 open-source releases (stored strictly in `/tmp/al-batch18/` in WSL, never committed) spanning battle-tested human-written C, C++, and Go toolchains under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. **`ninja-build/ninja` `v1.13.2`** (Apache-2.0, C++ MSVC): `ninja.exe`
2. **`SQLite` `3.55.0`** (Public Domain, C MSVC): `sqlite3.exe`, `sqldiff.exe`, `sqlite3_rsync.exe`
3. **`zeux/meshoptimizer` `v1.3`** (MIT, C++ MSVC): `gltfpack.exe`
4. **`FiloSottile/age` `v1.4.0`** (BSD-3-Clause, Go): `age.exe`, companion key-generation CLI, `age-inspect.exe`, `age-plugin-pq.exe`
5. **`junegunn/fzf` `v0.76.0`** (MIT, Go): `fzf.exe`
6. **`gohugoio/hugo` `v0.173.0`** (Apache-2.0, Go): `hugo.exe`
7. **`Kitware/CMake` `v4.5.2`** (BSD-3-Clause, C++ MSVC): `cmake.exe`, `ctest.exe`, companion packaging CLI
8. **`KhronosGroup/glslang` `16.7.0`** (BSD-3-Clause / Apache-2.0, C++ MSVC): `glslang.exe`

Note on `KhronosGroup/KTX-Software`: the `v4.4.2` Windows x64 release artifact (`KTX-Software-4.4.2-Windows-x64.exe`, `6,417,024` B) is an installer executable rather than a standalone CLI binary, so we used standalone `gltfpack.exe` (`v1.3`, MIT) from `zeux/meshoptimizer` alongside `KhronosGroup/glslang` (`16.7.0`, real GLSL 450 to SPIR-V compilation) and `Kitware/CMake` (`v4.5.2`, 14 DLLs / 369 imports).

Every verified binary achieved 100% static PE64 import coverage (`unresolved=0`) on Linux, with zero new duplicate export names required. During the cross-module path-handling audit inside `crates/al-hle/src/win64_os_ext/`, we caught and fixed four remaining sites where extended-length UNC paths (`\\?\UNC\...` / `//?/UNC/...`), triple-slash UNC paths (`\\?\\\...` / `//?///...`), empty extended prefixes (`\\?\` / `//?/`), NT object paths (`\??\...`), or `..` traversal segments slipped through or were stripped inconsistently:

- `godot_batch3::has_unsafe_path_escape` (`AddDllDirectory`) returned early whenever `after.starts_with("?/")`, allowing `\\?\UNC\...`, `//?/UNC/...`, `\\?\\\...`, `//?///...`, and empty `\\?\` / `//?/` paths.
- `godot_batch3::GodotBatch3State::move_file_ex_w` unwrapped prefixes without rejecting UNC, `\??\`, or `..` traversal before resolving through `VfsRouter`.
- `godot_kernel32_batch6::has_traversal_or_unc` (`GetVolumeInformationW`, `GetLongPathNameW`, `SetFileAttributesW`, `parse_sandbox_drive_root`) had the same `"?/"` early-return bypass, and its `strip_dos_device_prefix` stripped `\??\`.
- `godot_kernel32_final::strip_dos_device_prefix` ignored `//?/` local paths while stripping `\??\`.
- `cli_batch14_ext::CliBatch14State::resolve_vfs_host_path` used `trim_start_matches(r"\\?\")` without handling `//?/` or rejecting `UNC`, `\??\`, or `..`.

All five sites now delegate to two allocation-free helpers in `crates/al-hle/src/win64_os_ext/human_cpp_batch18.rs`, backed directly by `human_cpp_batch17::unwrap_extended_local_path`.

## Live-Verified Apps and Functional Outputs

All runs used `/mnt/d/AnotherLayer-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu --guest-args "<args>"` with `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `ninja-build/ninja` `v1.13.2` (Apache-2.0, C++ MSVC)
- Imports: `136/136` (`KERNEL32.dll`, `hle=15`, `host=118`, `stub=3`, `unresolved=0`).
- `--version`: printed `1.13.2` (`exit_code=0`, `hle_calls=157`, `wall=310.24ms`).
- `-t graph` on two-stage `build.ninja` (`input.txt -> stage1.txt -> stage2.txt`): emitted full Graphviz `digraph ninja` (`exit_code=0`, `hle_calls=239`, `wall=138.99ms`).
- `-n` (dry-run): printed `[0/2] COPY stage1.txt`, `[1/2] COPY stage1.txt`, `[1/2] COPY stage2.txt`, `[2/2] COPY stage2.txt` (`exit_code=0`, `hle_calls=388`, `wall=126.23ms`).
- `-t targets all`: printed `stage1.txt: copy_file` and `stage2.txt: copy_file` (`exit_code=0`, `hle_calls=223`, `wall=109.91ms`).
- `-t commands`: printed `cmd /c copy input.txt stage1.txt` and `cmd /c copy stage1.txt stage2.txt` (`exit_code=0`, `hle_calls=239`, `wall=122.64ms`).
- `-d explain -n`: printed dirty-output explanations to stderr and dry-run steps to stdout (`exit_code=0`, `hle_calls=483`, `wall=164.21ms`).
- `-t query stage2.txt`, `-t inputs stage2.txt`, `-t compdb`, `-t list`, `-C . -n`: all exited `0`.
- Live build execution (`-v`): intentionally stopped by the process-spawn sandbox (`CreateProcessA` returns `ERROR_ACCESS_DENIED`, printing `ninja: fatal: CreateProcess: Access is denied.`, `exit_code=1`). This matches `bgfx_wgpu_100::sandbox_create_process_denied` by design.

### 2. `SQLite` `3.55.0` (Public Domain, C MSVC)
- Imports: `sqlite3.exe` `147/147` (`hle=19`, `host=126`, `stub=2`, `unresolved=0`); `sqldiff.exe` `129/129` (`hle=18`, `host=109`, `stub=2`, `unresolved=0`); `sqlite3_rsync.exe` `117/117` (`hle=15`, `host=100`, `stub=2`, `unresolved=0`).
- `--version`: printed `3.55.0 2026-12-07 14:18:39 c63252be05c68d554991a6c822b67595ea358916c16f2c27d1c611000e56a985 (64-bit)` (`exit_code=0`, `hle_calls=208`, `wall=161.18ms`).
- File DB create/index/insert/aggregate/integrity/CSV (`sqlite3.exe batch18.db` via stdin, and `batch18_file.db ".read test.sql"`): created `12,288` B SQLite files and printed `C|1|20`, `C++|2|40`, `Go|2|90`, `INTEGRITY=ok`, `3,gltfpack,30`, `4,fzf,40`, `5,age,50` (`exit_code=0`, `hle_calls=4484` / `4533`, `wall=163.85ms` / `156.95ms`).
- `-readonly batch18_file.db "SELECT COUNT(*), SUM(score) FROM apps;"`: printed `5|150` (`exit_code=0`, `hle_calls=5926`, `wall=188.22ms`).
- Built-in JSON + FTS5 (`:memory:`): printed `{"a":1,"b":[2,3]}` and `sqlite` (`exit_code=0`, `hle_calls=9591`, `wall=191.61ms`).
- `PRAGMA journal_mode=WAL`, `BEGIN`/`ROLLBACK`, `BEGIN`/`COMMIT`, `VACUUM`, `PRAGMA integrity_check`: printed `wal`, rolled back `rollback_me`, persisted `cmake|70`, and printed `ok` (`exit_code=0`, `hle_calls=6970`, `wall=219.34ms`).
- Recursive CTE (`SUM(1..10)`): printed `55`; `.dump` printed `PRAGMA foreign_keys=OFF;...`; `pragma_compile_options` count printed `59` (all `exit_code=0`).
- `sqldiff.exe batch18.db batch18_file.db`: empty diff when identical (`exit_code=0`, `hle_calls=2813`, `wall=184.10ms`), and exact `INSERT INTO apps(id,name,lang,score) VALUES(6,'hugo','Go',60);` after inserting row 6 (`exit_code=0`, `hle_calls=2816`, `wall=164.28ms`).
- `sqlite3_rsync.exe --help`: printed full CLI usage (`exit_code=0`).

### 3. `zeux/meshoptimizer` `v1.3` (MIT, C++ MSVC)
- Imports: `gltfpack.exe` `101/101` (`hle=18`, `host=82`, `stub=1`, `unresolved=0`).
- `-h`: printed `gltfpack 1.3` usage (`exit_code=1`, expected for `-h`, `hle_calls=169`, `wall=151.59ms`).
- `-i sphere.obj -o sphere.glb -c -si 0.5 -r sphere_report.json -v`: loaded `47,254` B UV-sphere OBJ (`576` triangles, `325` vertices), simplified to `408` triangles / `206` vertices, wrote valid `glTF` v2 `sphere.glb` (`3,836` B, header magic `b'glTF'`, version `2`, length `3836`) and `sphere_report.json` (`386` B) (`exit_code=0`, `hle_calls=471`, `wall=176.56ms`).
- `-i sphere.obj -o sphere_plain.glb -noq -v`: wrote valid `glTF` v2 `10,328` B uncompressed GLB (`exit_code=0`, `hle_calls=398`, `wall=159.31ms`).
- `-i sphere_plain.glb -o sphere_reopt.glb -cc -v`: re-compressed GLB to GLB (`3,740` B, valid `glTF` v2 header) (`exit_code=0`, `hle_calls=377`, `wall=140.85ms`).
- `-i sphere.obj -o sphere.gltf -noq -v`: wrote `.gltf` output (`exit_code=0`).

### 4. `FiloSottile/age` `v1.4.0` (BSD-3-Clause, Go)
- Imports: `age.exe`, companion key-generation CLI, `age-inspect.exe`, and `age-plugin-pq.exe` each `48/48` (`hle=10`, `host=38`, `stub=0`, `unresolved=0`).
- `--version`: `age.exe` and the companion key-generation CLI both printed `v1.4.0` (`exit_code=0`, `wall=164.95ms` / `148.32ms`).
- Companion key-generation CLI `-o key.txt`: generated a post-quantum `age1pq1...` keypair (`exit_code=0`, `hle_calls=356`, `wall=139.27ms`).
- Binary roundtrip: `age.exe -r <pub> -o secret.age secret.txt` (`1,709` B, `exit_code=0`, `hle_calls=399`, `wall=159.31ms`), `age-inspect.exe secret.age` identified `mlkem768x25519` (`Header 1627 bytes`, `Encryption overhead 32 bytes`, `Payload 50 bytes`, `Total 1709 bytes`, `exit_code=0`, `hle_calls=286`, `wall=133.47ms`), and `age.exe -d -i key.txt -o secret.dec secret.age` matched `secret.txt` byte-for-byte (`exit_code=0`, `hle_calls=375`, `wall=145.14ms`).
- ASCII-armored roundtrip: `-a -r <pub> -o secret.age.asc secret.txt` produced `-----BEGIN AGE ENCRYPTED FILE-----` (`2,384` B) and decrypted cleanly to `secret.asc.dec` matching `secret.txt` byte-for-byte (`exit_code=0`).
- `age-plugin-pq.exe --help`: printed plugin CLI usage (`exit_code=0`, `hle_calls=291`, `wall=171.57ms`).

### 5. `junegunn/fzf` `v0.76.0` (MIT, Go)
- Imports: `fzf.exe` `48/48` (`hle=10`, `host=38`, `stub=0`, `unresolved=0`).
- `--version`: printed `0.76.0 (96b2a980)` (`exit_code=0`, `hle_calls=373`, `wall=188.17ms`).
- `--filter gltf` on 6-line stdin: printed `gltfpack-optimizer` (`exit_code=0`, `hle_calls=444`, `wall=162.16ms`).
- `--filter sql` on 6-line stdin: printed `sqlite3-engine` (`exit_code=0`, `hle_calls=420`, `wall=155.47ms`).
- `--filter "a" --tac` on 4-line stdin: exited `0`.

### 6. `gohugoio/hugo` `v0.173.0` (Apache-2.0, Go)
- Imports: `hugo.exe` (`65.2` MB) `50/50` (`hle=10`, `host=40`, `stub=0`, `unresolved=0`).
- `version`: printed `hugo v0.173.0-25edd77351ed79b7d1d576d192f449f2f7d6bd59 windows/amd64 BuildDate=2026-12-22T15:10:27Z VendorInfo=gohugoio` (`exit_code=0`, `hle_calls=1386`, `wall=527.85ms`).
- `--destination public_ok` on minimal Hugo site (`hugo.toml` with `locale = "en-us"`, templates, and Markdown post): built `10` pages in `18 ms`, emitting valid `public_ok/index.html` (`236` B, containing `Batch18 Hugo Site` and rendered `<p>Built by <strong>hugo.exe</strong> on Linux!</p>`) (`exit_code=0`, `hle_calls=2160`, `wall=640.49ms`).

### 7. `Kitware/CMake` `v4.5.2` (BSD-3-Clause, C++ MSVC)
- Imports: `cmake.exe` `369/369` across 14 DLLs (`hle=38`, `host=322`, `stub=9`, `unresolved=0`); `ctest.exe` `376/376` across 14 DLLs (`unresolved=0`); companion packaging CLI `371/371` across 15 DLLs (`unresolved=0`).
- `cmake.exe --version`, `ctest.exe --version`, companion packaging CLI `--version`: all printed `4.5.2` (`exit_code=0`).
- `cmake.exe -P batch18.cmake` (with `share/` extracted): ran `math`, `string(TOUPPER)`, `string(REGEX REPLACE)`, `string(JSON)`, `file(WRITE)`, `file(SHA256)`, and `file(ARCHIVE_CREATE FORMAT gnutar COMPRESSION GZip)`. Printed `-- CMAKE_OK sum=789 upper=ANOTHERLAYER-BATCH18 digits=78918 sha256=5d96a704f8c71e4dc87c14fa1a28f0d41477af532708e3528624a66d5bfbe4f2` and `-- CMAKE_TAR_SIZE=165` (`exit_code=0`, `hle_calls=9794`, `wall=440.60ms`). Python `tarfile` confirmed `cmake_bundle.tar.gz` contains `cmake_out.json` (`79` B) and SHA-256 / MD5 matched Python `hashlib`.
- `cmake.exe -E`: `capabilities`, `sha256sum`, `md5sum`, `compare_files`, `tar tvf`, `make_directory`, `copy`, `cat`, `create_symlink` (created a real Linux symlink `cm_sym.json -> cmake_out.json`), `sleep 0.05`, and `remove_directory` all exited `0`.

### 8. `KhronosGroup/glslang` `16.7.0` (BSD-3-Clause / Apache-2.0, C++ MSVC)
- Imports: `glslang.exe` `242/242` across 12 DLLs (`KERNEL32`, `MSVCP140`, `VCRUNTIME140`, `VCRUNTIME140_1`, UCRT API sets; `hle=10`, `host=232`, `stub=0`, `unresolved=0`).
- `-V batch18.frag -o batch18.spv`: compiled GLSL 450 fragment shader into valid `492` B SPIR-V binary (`magic=0x07230203`, `version=0x00010000`, `exit_code=0`, `tls_callbacks=2`, `seh_entries=8332`, `hle_calls=116455`, `wall=847.37ms`).

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/human_cpp_batch18.rs` (new):**
   - Added pure allocation-free helpers `is_unsafe_win32_path(&str) -> bool` and `unwrap_local_path_or_none(&str) -> Option<&str>` reusing `human_cpp_batch17::unwrap_extended_local_path`.
   - Wired empty `classify_export` / `lookup_export` (zero duplicate export names).
   - Added 5 unit tests covering no-duplicate exports, valid local/POSIX/empty path handling, extended-UNC/triple-slash/NT/traversal rejection, and a `VfsRouter` integration test exercising `godot_kernel32_batch6::has_traversal_or_unc`, `parse_sandbox_drive_root`, `set_file_attributes_w`, `godot_kernel32_final::strip_dos_device_prefix`, `godot_batch3::add_dll_directory`, and `godot_batch3::move_file_ex_w`.
2. **`crates/al-hle/src/win64_os_ext/mod.rs`:** Registered `pub mod human_cpp_batch18;` and wired `classify_export` / `lookup_export` (+3 lines).
3. **`crates/al-hle/src/win64_os_ext/godot_batch3.rs`:** Delegated `has_unsafe_path_escape` to `human_cpp_batch18::is_unsafe_win32_path`, removed duplicated `strip_dos_device_prefix`, and validated `move_file_ex_w` source/destination paths with `human_cpp_batch18::unwrap_local_path_or_none`.
4. **`crates/al-hle/src/win64_os_ext/godot_kernel32_batch6.rs`:** Delegated `has_traversal_or_unc` to `human_cpp_batch18::is_unsafe_win32_path` and `strip_dos_device_prefix` to `human_cpp_batch18::unwrap_local_path_or_none`.
5. **`crates/al-hle/src/win64_os_ext/godot_kernel32_final.rs`:** Delegated `strip_dos_device_prefix` to `human_cpp_batch18::unwrap_local_path_or_none`.
6. **`crates/al-hle/src/win64_os_ext/cli_batch14_ext.rs`:** Updated `resolve_vfs_host_path` to validate/unwrap paths via `human_cpp_batch18::unwrap_local_path_or_none`.

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloads and test outputs stayed strictly in `/tmp/al-batch18/` in WSL (never committed).

| Archive | Bytes | SHA-256 | Source URL / License |
| :--- | ---: | :--- | :--- |
| `ninja-win.zip` | 291,570 | `07fc8261b42b20e71d1720b39068c2e14ffcee6396b76fb7a795fb460b78dc65` | `https://github.com/ninja-build/ninja/releases/download/v1.13.2/ninja-win.zip` (Apache-2.0) |
| `sqlite-tools-win-x64-3550000.zip` | 4,676,892 | `dc37d68b0009281e489531dbd76b078161e5d002a08056ec4f79e6e31542ebfe` (SHA3-256: `44f171f4e6a60b71f07863c30047862cf0a0d0dc980e9db2c11bb14ed447d890`) | `https://www.sqlite.org/2026/sqlite-tools-win-x64-3550000.zip` (Public Domain) |
| `gltfpack-windows.zip` | 1,482,895 | `f6e9c09d66af23da3da71b86f0652d2413e81c734e0aecd1cd3d0e6e6e8645c0` | `https://github.com/zeux/meshoptimizer/releases/download/v1.3/gltfpack-windows.zip` (MIT) |
| `age-v1.4.0-windows-amd64.zip` | 20,272,849 | `127128b0b996b289f83515cf623665c720260cbfbb3546fbf5954e5f50b7b45f` | `https://github.com/FiloSottile/age/releases/download/v1.4.0/age-v1.4.0-windows-amd64.zip` (BSD-3-Clause) |
| `fzf-0.76.0-windows_amd64.zip` | 2,620,738 | `5d6a8aa923a912ca29e06e954387f7fae12db33e65d8b3600e370c2657763c42` | `https://github.com/junegunn/fzf/releases/download/v0.76.0/fzf-0.76.0-windows_amd64.zip` (MIT) |
| `hugo_0.173.0_windows-amd64.zip` | 23,319,121 | `4c5d4d2a1d86af4ab9a7797e975e9ef91e321108c75f2df3cba9d616065c5040` | `https://github.com/gohugoio/hugo/releases/download/v0.173.0/hugo_0.173.0_windows-amd64.zip` (Apache-2.0) |
| `cmake-4.5.2-windows-x86_64.zip` | 56,586,402 | `146cb18047db605762c0ac1297fc52236d6d03ac0b866a40bbd680534d96d01d` | `https://github.com/Kitware/CMake/releases/download/v4.5.2/cmake-4.5.2-windows-x86_64.zip` (BSD-3-Clause) |
| `glslang-16.7.0-windows-x86_64-release.zip` | 12,715,291 | `33ac52645145fe2f31f4d7bd451d9b5b8843a38d43efb8945aab49cc9fe28ae1` | `https://github.com/KhronosGroup/glslang/releases/download/v16.7.0/glslang-16.7.0-windows-x86_64-release.zip` (BSD-3-Clause / Apache-2.0) |

### Key Extracted Binaries and Verified Outputs

- `ninja.exe` (`603,648` B): `e52a7ad9538d9618c67a0bd777964e2eec8a30f68b810a2f6adce1f2daf847b8`
- `sqlite3.exe` (`4,392,960` B): `12fcfacba589ec810d824688074c7b5065e0f117378fc5a50a3816a9dc158b18`
- `sqldiff.exe` (`3,537,408` B): `4d8c4b9c074b67ddf2ee36d7f80c8780cd541ca9584e5bb136aa9357ec06502b`
- `sqlite3_rsync.exe` (`3,455,488` B): `dd4fd788c975be783c6743572237e04c3eefe23133576bb14def6ed1763d4efb`
- `gltfpack.exe` (`2,985,984` B): `a082a0db2332908133100332caeeddaa304afcf5e8094adc755ebdea8c720984`
- `age.exe` (`7,209,984` B): `9524968f96e3295ff5366c722aa60270e6833f3e4f6886660558fba34fc377a7`
- `age` key-generation CLI (`4,366,336` B): `79a2c0a7be8146525a883ce1e2614289f158bc33607e4d5d7f9b4cad6056ef43`
- `age-inspect.exe` (`4,548,608` B): `729e5dd4e04d785e51a9cd72f383478479252163cfccb0abbf600362a0630ba0`
- `age-plugin-pq.exe` (`4,664,832` B): `43ae9aaa4437b97a9e91ae61a40f9130ca3c6b0bcca93e38563da9977d59fc6e`
- `fzf.exe` (`6,393,344` B): `211bcf1da46e5053fec4d9c523183526b153b881809fdb7d014eb6bde9c5ed59`
- `hugo.exe` (`65,227,264` B): `cf9b4d1957a2ab1ee27b429a7b8ea93d59567a313af9f3b29af546bbd08f8dde`
- `cmake.exe` (`14,343,760` B): `b361b6cd4a59fbc81066214c286e22bdef04baafb29d942aa66620d3a17c11ae`
- `ctest.exe` (`15,083,088` B): `573b1c7272e839f01fd0cbaaac812f64206aaa9f822bb23c4895606b8b167ef0`
- CMake packaging CLI (`14,352,976` B): `fb77b94b8855855627cb458bd5742f4e0225e02215e592bef4a10c3a615cd4d2`
- `glslang.exe` (`5,184,512` B): `df70126aa068f81fcd6e09103465e558d440756d9aeddf7195c57ad077685d66`
- `work/batch18.db` (`12,288` B): `578be34d6ef2400796626c0ed9e22d6f8f1c78d9302d2ed8f3c42df03eb2dd22`
- `work/batch18_file.db` (`12,288` B): `240024faf29d3de9ca0355ed6759d1054853a89cfa72aae111e24f053760ed87`
- `work/sphere.obj` (`47,254` B): `0f3f92e6e946f2d3cb6b680a8fe7421eae8b1be37d00a0938856ee292f45a5b0`
- `work/sphere.glb` (`3,836` B): `6b868044ce34dfbaa0446cb965591a9bcb96f4d5aab2e1ce29cdc380137792df`
- `work/sphere_plain.glb` (`10,328` B): `0c3523bbc4271f29991817cbbc7fb5fbe0d0f8a70e4042c20136b130af655ef2`
- `work/sphere_reopt.glb` (`3,740` B): `40e0c835893d02cabb8ab4da1e0da817d62bdd823831421e6fc343b7e92395fd`
- `work/sphere_report.json` (`386` B): `63dcfeeb77c953982cb2196b0ad45b5cf0fd7c740ab78e51572946dbf014d847`
- `work/secret.txt`, `work/secret.dec`, `work/secret.asc.dec` (`50` B each): `c1a57c30ac4b3b1b306c6989bb12ee1f175f38bdb3019bfda990de5e02a32902`
- `work/secret.age` (`1,709` B): `df0def1f02df437f46c6d11133d4aa97e2d1d8d4f62022b82bd22d76975448a4`
- `work/secret.age.asc` (`2,384` B): `20ebb0d43519bfed50070d149e6cbd5fbe09bb0de5d55e7f980e018fee777d40`
- `work/hugosite/public_ok/index.html` (`236` B): `a99d39d9f912318c939b691b6046d4b42219c706219a45a70511d7ad138ebce7`
- `work/cmake_out.json` (`79` B): `5d96a704f8c71e4dc87c14fa1a28f0d41477af532708e3528624a66d5bfbe4f2`
- `work/cmake_bundle.tar.gz` (`165` B): `8d2ed5fef208649d3345692a7de44613a4bfdd8607e634367b8fa7bf3772edd1`
- `work/batch18.spv` (`492` B): `d022af88374623cbf7cf7fb90eec2b30cc2a5465f3e8da14646344c4a03f6805`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs after formatting `human_cpp_batch18.rs`).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --lib --tests -j 2 -- -D warnings`: passed (`0` code warnings; exFAT hard-link fallback notices only).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch18 -- --test-threads=1`: passed (`5 passed; 0 failed; 0 ignored; 0.01s`).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch17 -- --test-threads=1`: passed (`4 passed; 0 failed; 0 ignored; 0.01s`).
  - `cargo test -p al-hle -j 2 --lib cli_batch14_functional_contracts_and_zero_leaks -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-hle -j 2 --lib godot_batch3::tests -- --test-threads=1`: passed (`10 passed; 0 failed; 0 ignored; 0.01s`).
  - `cargo test -p al-hle -j 2 --lib godot_kernel32_batch6::tests -- --test-threads=1`: passed (`6 passed; 0 failed; 0 ignored; 0.01s`).
  - `cargo test -p al-hle -j 2 --lib godot_kernel32_final::tests -- --test-threads=1`: passed (`6 passed; 0 failed; 0 ignored; 0.13s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch18 -- --test-threads=1`: passed (`5 passed; 0 failed; 0 ignored; 0.09s`).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch17 -- --test-threads=1`: passed (`4 passed; 0 failed; 0 ignored; 0.09s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.37s`).
