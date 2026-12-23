# Entry #772: M12 jq, lz4, nasm, and Native C/C++ Batch 14

**Date:** 2026-12-24
**Branch:** `entry772-m12-jq-lz4-nasm-ktx-batch14`
**Milestone:** M12 (App Compatibility)

## Summary

Downloaded and tested official, unmodified Windows x64 open-source C/C++ releases (stored strictly in `/tmp/al_test_772/` outside the repo) under `al-run --exec <exe> --no-gpu` on Linux (WSL). Added `6` missing `MSVCP140.dll` iostream exports in `crates/al-hle/src/win64_os_ext/human_cpp_batch14.rs` to bring `assimp-vc145-mt.dll` (`v6.0.6`, BSD-3-Clause) to `279/279` (`0` unresolved) imports on Linux, and fixed a real Win64 OpenMP ABI truncation bug in `crates/al-hle/src/win64_os_ext/human_cpp_batch6.rs` (`_vcomp_fork`) uncovered when Microsoft DirectXTex `texconv.exe` (`dec2026`, MIT) crashed during CPU BC3 and BC7 texture compression.

Note on the 4th tool selection: `KhronosGroup/KTX-Software` `v4.4.2` ships Windows binaries only as an installer (`.exe`), and `assimp/assimp` `v6.0.6` ships only `assimp-vc145-mt.dll` (no CLI `.exe`) inside `windows-x64-v6.0.6.zip`. `ARM-software/astc-encoder` `5.7.1` (`astcenc-avx2.exe`, Apache-2.0) and `microsoft/DirectXTex` `dec2026` (`texconv.exe`, MIT) were both downloaded and live-verified end-to-end as standalone native C++ Windows x64 tools alongside auditing and closing `assimp-vc145-mt.dll`.

### Live-Verified End-to-End (exit_code=0, hle_errors=0, wx_violations=0, live_com_leaked=0)

1. **`jqlang/jq` `jq-1.8.2` (MIT, C MinGW/UCRT: `jq-windows-amd64.exe`):**
   - Import coverage: `214/214` (`hle=10`, `host=204`, `stub=0`, `unresolved=0`).
   - `--version`: printed `jq-1.8.2` (`hle_calls=63`, `wall=554.50ms`).
   - Filter, aggregation, and `group_by` query on `data.json`: printed exact compact JSON `{"project":"AnotherLayer","count":5,"tools":["cmake","protoc","jq","lz4","nasm"],"total_ms":3346,"grouped":{"BSD-2-Clause":2,"BSD-3-Clause":2,"MIT":1}}` (`hle_calls=15,398`, `wall=626.33ms`).
   - Range, math, and regex query (`-n "[range(1;6) | . * .] | {squares: ., sum: add, pi_floor: (3.14159 | floor), re: (\"hello-772\" | test(\"-[0-9]+$\"))}"`): printed `{"squares":[1,4,9,16,25],"sum":55,"pi_floor":3,"re":true}` formatted across lines (`hle_calls=15,002`, `wall=1183.57ms`).

2. **`lz4/lz4` `v1.11.1` (library BSD-2-Clause / CLI wrapper GPL-2.0-or-later, C MinGW-w64: `lz4.exe`):**
   - Import coverage: `122/122` (`hle=13`, `host=109`, `stub=0`, `unresolved=0`).
   - `--version`: printed `*** lz4 v1.11.1 64-bit multithread, by Yann Collet ***` (`hle_calls=17`, `wall=124.08ms`).
   - `33,792`-byte test file: `-f -9 sample.bin sample.lz4` compressed to `472` bytes (`1.40%`, `hle_calls=47`, `wall=80.26ms`); `-d -f sample.lz4 sample_out.bin` decoded `33,792` bytes (`hle_calls=113`, `wall=91.09ms`); exact SHA-256 match (`3fa6e18811444863b45f922dd83ea151075195523c77d865a881fca3e68d28c8`).
   - `1,048,576`-byte (1 MiB) test file: `-f -1 big.bin big.lz4` compressed to `4,446` bytes (`0.42%`, `wall=182.14ms`); `-t big.lz4` integrity check passed (`wall=224.53ms`); `-d -f big.lz4 big_out.bin` decoded `1,048,576` bytes (`wall=215.91ms`); exact SHA-256 match (`ea61f74aa78d3c6e9b3a6babdbfd151719b54e449d37aa67912808b7f314457f`).

3. **Netwide Assembler `nasm` / `ndisasm` `3.02` (BSD-2-Clause, C MSVC/UCRT):**
   - Import coverage: `nasm.exe` `111/111` (`hle=8`, `host=103`, `stub=0`, `unresolved=0`); `ndisasm.exe` `77/77` (`hle=8`, `host=69`, `stub=0`, `unresolved=0`).
   - `nasm.exe --version`: printed `NASM version 3.02 compiled on Jun 28 2026` (`hle_calls=17`, `wall=44.70ms`).
   - `ndisasm.exe -v`: printed `NDISASM version 3.02 compiled on Jun 28 2026` (`hle_calls=8`, `wall=32.09ms`).
   - `-f bin -o hello.bin hello.asm`: emitted exact `34`-byte x86-64 machine code payload `48b888776655443322114883c0424831dbb90400000048ffc3e2fbc3414c37373200` (`hle_calls=25,783`, `wall=122.13ms`).
   - `ndisasm.exe -b 64 -o 0x1000 hello.bin`: disassembled `mov rax,0x1122334455667788`, `add rax,0x42`, `xor rbx,rbx`, `mov ecx,0x4`, `inc rbx`, `loop 0x1016`, `retq` (`hle_calls=128`, `wall=43.91ms`).
   - `-f win64 -o obj_test.obj obj_test.asm`: emitted valid `307`-byte x86-64 COFF object (`machine=0x8664`, `sections=2`, `hle_calls=21,467`, `wall=253.09ms`).

4. **`ARM-software/astc-encoder` `5.7.1` (Apache-2.0, C++ MSVC AVX2 multithreaded: `astcenc-avx2.exe`):**
   - Import coverage: `104/104` (`hle=17`, `host=86`, `stub=1`, `unresolved=0`).
   - `-cl grad.tga grad.astc 4x4 -medium -j 1`: encoded `128x128` 32-bit TGA to `16,400`-byte ASTC file (magic `13aba15c`, `hle_calls=1,499`, `wall=147.81ms`).
   - `-cl grad.tga grad_mt.astc 4x4 -medium -j 4`: produced a byte-for-byte identical `16,400`-byte ASTC file (`hle_calls=1,565`, `wall=147.47ms`, coding rate `3.2244 MT/s`).
   - `-dl grad.astc grad_out.tga`: decoded back to a `65,682`-byte RLE-compressed 32-bit TGA (`hle_calls=395`, `wall=176.04ms`, roundtrip `MSE=0.1172`, `PSNR=57.44 dB` against the source TGA after decoding RLE and accounting for bottom-left TGA origin).

5. **Bonus: `microsoft/DirectXTex` `dec2026` (`2026.12.15.2`, MIT, C++ MSVC + OpenMP: `texconv.exe`):**
   - Import coverage: `183/183` (`hle=12`, `host=170`, `stub=1`, `unresolved=0`).
   - Initial `-f BC3_UNORM` and `-f BC7_UNORM` runs crashed with `EXCEPTION_ACCESS_VIOLATION` reading `0x58` inside `texconv.exe+0x3afd6` after `3` `VCOMP140.DLL` calls. Disassembling the call site at `0x14003b1de` showed `texconv.exe` passes `nargs = 0x12` (`18` arguments) to `_vcomp_fork`, while `human_cpp_batch6::hle_vcomp_fork` only forwarded up to `16` (`a0..a15`) and dropped `a16` and `a17`.
   - After expanding `hle_vcomp_fork` to forward up to `32` arguments (`a0..a31`):
     - `-f R8G8B8A8_UNORM -m 1 -y -o out_dds grad.tga`: wrote `65,664`-byte DDS (`exit_code=0`, `hle_calls=170`, `wall=147.64ms`).
     - `-f BC3_UNORM -nogpu -m 1 -y -o out_dds grad.tga`: wrote `16,512`-byte `DXT5` DDS (`exit_code=0`, `hle_calls=243`, `VCOMP140.DLL=1027`, `wall=129.15ms`); decoded back to TGA with `MSE=4.1960`, `PSNR=41.90 dB`.
     - `-f BC7_UNORM -nogpu -m 1 -y -o out_bc7 grad.tga`: wrote `16,532`-byte `DX10` DDS (`exit_code=0`, `hle_calls=261`, `VCOMP140.DLL=1027`, `wall=3203.23ms`); decoded back to TGA with `MSE=0.4506`, `PSNR=51.59 dB`.
   - Out-of-scope follow-up noted: reading `grad.png` and generating mipmaps (`-m 0`) on `grad.tga` both hit `E_NOTIMPL` (`0x80004001`) inside `crates/al-hle/src/wic_com.rs`, which is outside this batch's strict `win64_os_ext/` file scope.

6. **Bonus: `assimp/assimp` `v6.0.6` (BSD-3-Clause, C++ MSVC DLL: `assimp-vc145-mt.dll`):**
   - Import coverage improved from `273/279` (`6` unresolved `MSVCP140.dll` symbols) to **`279/279` (`0` unresolved)** after `human_cpp_batch14.rs`.

## Code Changes (`crates/al-hle/src/win64_os_ext/`)

1. **`crates/al-hle/src/win64_os_ext/human_cpp_batch14.rs` (new, `6` exports):**
   - `MSVCP140.dll`:
     - `?gcount@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEBA_JXZ`
     - `?read@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@PEA_W_J@Z`
     - `?seekg@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@_JH@Z`
     - `?tellg@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ`
     - `?swap@?$basic_ostream@DU?$char_traits@D@std@@@std@@IEAAXAEAV12@@Z`
     - `?swap@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXAEAV12@@Z`
   - Added `4` unit tests verifying classification/lookup of all 6 exports, `basic_istream<wchar_t>` `read`/`gcount`/`seekg`/`tellg` and null-safety behavior, `basic_streambuf::swap` and `basic_ostream::swap` (preserving `rdbuf` per C++ standard), and 18-argument forwarding through `human_cpp_batch6::hle_vcomp_fork`.
2. **`crates/al-hle/src/win64_os_ext/human_cpp_batch6.rs`:**
   - Expanded `hle_vcomp_fork` from `16` (`a0..a15`) to `32` (`a0..a31`) variadic Win64 arguments using a small `vcomp_fork_arm!` macro, fixing the `texconv.exe` BC3/BC7 OpenMP crash.
3. **`crates/al-hle/src/win64_os_ext/mod.rs`:**
   - Registered `human_cpp_batch14` in the module list, `classify_win64_os_symbol`, and `lookup_win64_os_export`.

## Official Archives, Binaries, and Output SHA-256 Hashes

All files stayed strictly in `/tmp/al_test_772/` (never committed).

| File | Size | SHA-256 | Source / License |
| :--- | :---: | :--- | :--- |
| `jq-windows-amd64.exe` | `1,035,264` B | `a6fc67fedaf9128a3309a1e2ebb8b986aeccf70122ee46d2cb4849e423f0c627` | `jqlang/jq` `jq-1.8.2` (MIT) |
| `lz4_win64_v1_11_1.zip` | `336,455` B | `60eb63e00f83fc9613f16cc05cb198f91b41acf903e9092e98b4a7de9ac9783b` | `lz4/lz4` `v1.11.1` (lib BSD-2-Clause / CLI GPL-2.0+) |
| `nasm-3.02-win64.zip` | `641,314` B | `161d0bfaff53c2f9e9f3e69fd0672323ebabafd1268976a5cec11be92a19aee7` | NASM `3.02` (BSD-2-Clause) |
| `astcenc-5.7.1-windows-x64.zip` | `1,661,795` B | `117ed7cc2b0cc4f3d5774eaa1bde3a2ba75695c2f490e84e4a08d1726c963db8` | `ARM-software/astc-encoder` `5.7.1` (Apache-2.0) |
| `texconv.exe` | `969,536` B | `0b45ededa2cd2ef99e90bdbbc4c201ed96e1cf6497ce188c8a6aedca91f7fa3c` | `microsoft/DirectXTex` `dec2026` (MIT) |
| `assimp-windows-x64-v6.0.6.zip` | `18,664,122` B | `e610390f681f1afd3a8de88dd32162aa8e9be5a468176517db73ab0c42f75bcc` | `assimp/assimp` `v6.0.6` (BSD-3-Clause) |

### Key Binaries and Verified Outputs

- `lz4.exe`: `70dbd4182085e48f7139fe94faf1ad90afcf636077a5156bb856f7b9d60db423`
- `nasm.exe`: `04ec2385879f7e1c45dbe76c4020970555de48eeb97c23f59620ede061328f51`
- `ndisasm.exe`: `81f1de14f5b2b4c443cc148897b6102fff67202789efca82c5b6e1b8b9c81e17`
- `astcenc-avx2.exe`: `7fd10738a6ec864b8d5615228c5e918c172f128ceec2ec65288c2dbf6c07ee46`
- `assimp-vc145-mt.dll`: `3b51235ec11b989a7125d3e6268be9e704f68aea7d48ca2fd622bf3e09d2bbb6`
- `sample.bin` / `sample_out.bin` (`33,792` B, exact match): `3fa6e18811444863b45f922dd83ea151075195523c77d865a881fca3e68d28c8`
- `sample.lz4` (`472` B): `6cc63e0341846161668e4f4d968975f277f7ef7bb8e00459b55ddbdbb0673995`
- `big.bin` / `big_out.bin` (`1,048,576` B, exact match): `ea61f74aa78d3c6e9b3a6babdbfd151719b54e449d37aa67912808b7f314457f`
- `big.lz4` (`4,446` B): `5af75caa3abe3af938a6495d424c40c95d1c9f1b88d6f6bc4b467eb32e3f00f4`
- `hello.bin` (`34` B): `97edb26077904897783a2facabd2ecaf42c9c2ec19e8db7a7bafdcd407729471`
- `obj_test.obj` (`307` B): `43c5869f0c7049c1b86602f7b3961780b99942ce7eac7ccc6fffeeb410ddc4ff`
- `grad.astc` / `grad_mt.astc` (`16,400` B, identical `-j 1` vs `-j 4`): `3c1107b6994c24d0631c38fcbe9b81e29648311e18ffb510816309bc0c8ab5f2`
- `grad_out.tga` (`65,682` B, `57.44 dB` PSNR): `ca6c1f4a742f08b6cfe3c2653630e51f644dfadd14e1a473cf2fc80f5c5960a5`
- `out_dds/grad.dds` BC3 `DXT5` (`16,512` B, `41.90 dB` PSNR): `894edea5bda973f3d9d46dd3d44ec874f66efb0151039ecfe7a376eb58e04d80`
- `out_bc7/grad.dds` BC7 `DX10` (`16,532` B, `51.59 dB` PSNR): `4c74c5d76d0aa0ed897a3711b1ca1583f491bed7974d2fbe8bc586537fe4ef1c`

## Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`D:\AnotherLayer-cache\target-cpu-slot2`):
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (`0` code warnings, `1m 09s`; exFAT hard-link fallback notices only).
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch14`: passed (`4 passed; 0 failed; 0 ignored; 0.00s`).
- WSL (`/mnt/d/AnotherLayer-cache/target-wsl-slot2`):
  - `cargo test -p al-hle -j 2 --lib human_cpp_batch14`: passed (`4 passed; 0 failed; 0 ignored; 0.03s`).
  - `cargo test -p al-runtime -j 2 --lib pre_emit_hle_catalog_has_no_duplicates -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.03s`).
  - `cargo build -p al-runtime --bin al-run -j 2`: passed (`3m 18s`).
- `xtask policy --root D:\AnotherLayer-wt-772`: passed (`1490` files scanned).
- `xtask devlog-check --root D:\AnotherLayer-wt-772`: verified after writing this entry.
