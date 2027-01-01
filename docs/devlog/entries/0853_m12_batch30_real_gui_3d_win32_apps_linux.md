# Entry #853: M12 Batch 30 Real Win64 3D PBR, Neural Net, OpenGL, Networking, Rust, and Go Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `entry853-m12-batch30-real-apps-linux`
**Milestone:** M12 (App Compatibility)

## Summary

Live-verified **18 strictly permissive (MIT / Apache-2.0 / BSD-3-Clause / Zlib)** official, unmodified Windows x64 open-source releases (kept strictly outside the repository under `/home/androtim/al-cache/tmp-batch30/`, never committed) spanning Google's C++ 3D PBR rendering toolkit (16 tools), Tencent's C++ neural-network inference tools (10 tools), GLEW OpenGL extension utilities, `SDL3_net` networking DLL (with companion `SDL3.dll`), Rust WebAssembly and TeX engines, and diverse Go infrastructure/developer CLIs under `al-run --exec <exe> --no-gpu` on Linux (WSL):

1. **`google/filament`** (Apache-2.0, C++ 3D PBR engine, 16 tools): `matc.exe`, `cmgen.exe`, `filamesh.exe`, `mipgen.exe`, `gltf_viewer.exe`, `material_sandbox.exe`, `basisu.exe`, `matinfo.exe`, `resgen.exe`, `diffimg.exe`, `glslminifier.exe`, `normal-blending.exe`, `roughness-prefilter.exe`, `specgen.exe`, `specular-color.exe`, `uberz.exe` (including real `.mat` to `.filamat` shader compilation)
2. **`Tencent/ncnn` `20261020`** (BSD-3-Clause, C++ neural-network inference toolkit, 10 x64 tools): `ncnnoptimize.exe`, `ncnn2mem.exe`, `ncnnmerge.exe`, `caffe2ncnn.exe`, `darknet2ncnn.exe`, `mxnet2ncnn.exe`, `ncnn2int8.exe`, `ncnn2table.exe`, `ncnnllm2int.exe`, `ncnnllm2table.exe`
3. **`nigels-com/glew` `2.3.1`** (BSD-3-Clause / MIT, C OpenGL extension wrangler): `glewinfo.exe`, `visualinfo.exe` (**unlocked by Batch 30**), `glew32.dll` (audited; pure export DLL with no entry point)
4. **`libsdl-org/SDL_net`** (Zlib, C networking DLL with companion `SDL3.dll`): `SDL3_net.dll`
5. **`bytecodealliance/wasm-tools` `1.264.0`** (Apache-2.0 WITH LLVM-exception / MIT, Rust WebAssembly toolkit): `wasm-tools.exe` (real `parse` -> `validate` -> `print` round-trip)
6. **`tectonic-typesetting/tectonic` `0.17.0`** (MIT, Rust TeX/LaTeX engine): `tectonic.exe`
7. **`cloudflare/cloudflared` `2026.12.2`** (Apache-2.0, Go tunnel client/daemon): `cloudflared.exe`
8. **`fatedier/frp` `0.73.0`** (Apache-2.0, Go reverse proxy): `frpc.exe`, `frps.exe`
9. **`golang-migrate/migrate` `4.20.1`** (MIT, Go database migration CLI): `migrate.exe`
10. **`pressly/goose` `v3.30.2`** (MIT, Go database migration CLI): `goose.exe`
11. **`projectdiscovery/dnsx` `1.3.1`** (MIT, Go DNS toolkit): `dnsx.exe`
12. **`projectdiscovery/subfinder` `v2.17.0`** (MIT, Go subdomain discovery CLI): `subfinder.exe`
13. **`projectdiscovery/nuclei` `v3.11.1`** (MIT, Go template scanner CLI): `nuclei.exe`
14. **`gotestyourself/gotestsum` `v1.13.0`** (Apache-2.0, Go test runner): `gotestsum.exe`
15. **`evilmartians/lefthook` `2.3.3`** (MIT, Go Git hooks manager): `lefthook.exe`
16. **`bojand/ghz` `v0.121.0`** (Apache-2.0, Go gRPC load tester): `ghz.exe`, `ghz-web.exe` (`v0.121.0-beta`)
17. **`jpillora/chisel` `1.13.1`** (MIT, Go TCP/UDP tunnel over HTTP): `chisel.exe`
18. **`yorukot/superfile` `v1.6.1`** (MIT, Go terminal file manager): `spf.exe`

Note on `filament.tgz`: the previously extracted `ext/filament/bin/*.exe` files were 0 bytes from an interrupted extraction; re-extracting `bin/` directly from the intact `dl/filament.tgz` (`tar -tzf` exit code `0`, `873,639,911` B) restored all 16 official Win64 binaries cleanly.

## New Win64 Export Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch30.rs`)

Implemented **1 missing Win64 export** (zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and a new `"glu32.dll"` arm of `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`:

- **`glu32.dll` (1 export, unlocks `glew/visualinfo.exe` from `92/93` to `93/93` imports):**
  - `gluGetString(GLenum name)`: follows the public GLU 1.2 specification. Returns `"1.2.2.0 Microsoft Corporation"` for `GLU_VERSION` (`100800`), `""` for `GLU_EXTENSIONS` (`100801`), and null for unknown enum values.

## Live-Verified Apps and Functional Outputs

All runs used `/home/androtim/al-cache/target-wsl-slot2/debug/al-run --exec <exe> --no-gpu` (with `--guest-args` where noted) and reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`.

### 1. `google/filament` (Apache-2.0, C++ 3D PBR toolkit, 16/16 tools `--help` exit `0`)
All 16 official Win64 tools passed `--help` (or `-help` for `basisu.exe`) with `exit_code=0`, `unresolved=0`, and `hle_errors=0`:
- `matc.exe --help`: `121` imports (`unresolved=0`), `17,304` relocs, `11,825` SEH entries, `hle_calls=1,444`, `wall=123.94ms`.
- **`matc.exe -o simple.filamat simple.mat` (functional shader compilation):** compiled an unlit PBR material definition on Linux into a real `27,813`-byte `.filamat` archive with magic header `53 52 45 56 5f 54 41 4d` (`SREV_TAM`, version `4`), `exit_code=0`, `hle_calls=5,988,182`, `hle_errors=0`, `wall=4,627.55ms`.
- **`specgen.exe -n 4 -m fraunhofer` (functional spectral matrix generation):** printed real `K0..K3` dispersion integration matrices, `Offsets: 0.70795215 0.24790980 0.00000000 -0.29204785`, and `Average offset distance: 0.33333333` (`exit_code=0`, `hle_calls=792`, `wall=36.60ms`).
- **`glslminifier.exe test.glsl` (functional GLSL minification):** stripped single-line and block comments cleanly from disk input and printed minified GLSL (`exit_code=0`, `hle_calls=4,291`, `wall=44.74ms`).
- `cmgen.exe --help`: `116` imports (`unresolved=0`), `1,966` relocs, `hle_calls=567`, `wall=45.16ms`.
- `filamesh.exe --help`: `103` imports (`unresolved=0`), `2,022` relocs, `hle_calls=180`, `wall=41.84ms`.
- `mipgen.exe --help`: `119` imports (`unresolved=0`), `2,110` relocs, `hle_calls=188`, `wall=72.35ms`.
- `gltf_viewer.exe --help`: `374` imports (`unresolved=0`), `27,090` relocs, `25,635` SEH entries, `hle_calls=2,785`, `wall=204.63ms`.
- `material_sandbox.exe --help`: `373` imports (`unresolved=0`), `26,894` relocs, `24,008` SEH entries, `hle_calls=2,772`, `wall=195.82ms`.
- `basisu.exe -help`: printed `Basis Universal LDR/HDR GPU Texture Supercompression System v2.10.0 (x64)` (`106` imports, `unresolved=0`, `hle_calls=38,078`, `wall=241.15ms`).
- `matinfo.exe --help`: `162` imports (`unresolved=0`), `9,674` relocs, `hle_calls=1,376`, `wall=91.21ms`. (See follow-up note below on inspecting `simple.filamat`.)
- `resgen.exe --help`: `98` imports (`unresolved=0`), `hle_calls=179`, `wall=37.83ms`.
- `diffimg.exe --help`: `108` imports (`unresolved=0`), `hle_calls=187`, `wall=37.99ms`.
- `normal-blending.exe --help`: `108` imports (`unresolved=0`), `hle_calls=192`, `wall=57.99ms`.
- `roughness-prefilter.exe --help`: `114` imports (`unresolved=0`), `hle_calls=192`, `wall=48.36ms`.
- `specular-color.exe --help`: `96` imports (`unresolved=0`), `hle_calls=179`, `wall=36.35ms`.
- `uberz.exe --help`: `101` imports (`unresolved=0`), `hle_calls=193`, `wall=43.40ms`.

### 2. `Tencent/ncnn` `20261020` (BSD-3-Clause, C++ neural-network inference tools)
All x64 tools loaded with `unresolved=0`, `hle_errors=0`, and printed their real usage strings (no-args invocations exit `-1` / `4294967295` by design):
- `ncnnoptimize.exe` (no args): `202` imports (`unresolved=0`), `11,818` relocs, `17,457` SEH entries, `hle_calls=992`, `wall=249.20ms`.
- `ncnnoptimize.exe t2.param tiny.bin t3_opt.param t3_opt.bin 0`: ran shape inference and wrote `7767517\n0 0` (`exit_code=0`, `hle_calls=1,054`, `wall=337.40ms`; see follow-up note on `hle_stdio_common_vfscanf`).
- `ncnn2mem.exe` (no args): `198` imports (`unresolved=0`), `11,670` relocs, `17,126` SEH entries, `hle_calls=991`, `wall=247.23ms`.
- `ncnnmerge.exe` (no args): `66` imports (`unresolved=0`), `hle_calls=4`, `wall=24.08ms`.
- Additional x64 tools verified (`unresolved=0`, printed real usage): `caffe2ncnn.exe` (`142` imports), `darknet2ncnn.exe` (`139` imports), `mxnet2ncnn.exe` (`66` imports), `ncnn2int8.exe` (`204` imports), `ncnnllm2int.exe`, and `ncnnllm2table.exe`.

### 3. `nigels-com/glew` `2.3.1` (BSD-3-Clause / MIT, C OpenGL extension wrangler)
- `visualinfo.exe` (**unlocked by Batch 30**): previously blocked by 1 unresolved import (`GLU32.dll!gluGetString`, `92/93`). After adding `glu32.dll!gluGetString`, `--inspect-only` reported `handled=93/93`, `unresolved=0`. Running `visualinfo.exe -h` printed full usage (`-a`, `-s`, `-pf <id>`, `-h`) with `hle_calls=15`, `hle_errors=0`, `wall=40.88ms` (`exit_code=1` via `crt_exit` is GLEW's standard `-h` exit code).
- `glewinfo.exe -h`: printed full usage (`-pf`, `-version`, `-profile`, `-flag`, `-experimental`), `91` imports (`unresolved=0`), `hle_calls=11`, `hle_errors=0`, `wall=43.48ms` (`exit_code=1` via `crt_exit` is GLEW's standard `-h` exit code).
- `glew32.dll` (audited): pure export DLL with no `AddressOfEntryPoint` (`PE64 image has no AddressOfEntryPoint`).

### 4. `libsdl-org/SDL_net` (Zlib, C networking DLL)
- `SDL3_net.dll` (with companion `SDL3.dll` `release-3.4.22` alongside): ran entry point cleanly (`exit_code=0`, `EntryReturn`, `780` relocs, `463` SEH entries, `hle_calls=47`, `dyn_load=3`, `dyn_proc=2`, `wall=58.17ms`; static `SDL3.dll` entries resolved from side-by-side `SDL3.dll`).

### 5. `bytecodealliance/wasm-tools` `1.264.0` (Apache-2.0 WITH LLVM-exception / MIT, Rust)
- `wasm-tools.exe --version`: printed `wasm-tools 1.264.0 (9929c14cf 2026-12-02)` (`exit_code=0`, `127` imports, `unresolved=0`, `33,768` relocs, `16,071` SEH entries, `hle_calls=5,592`, `wall=204.91ms`).
- **`parse` -> `validate` -> `print` round-trip (functional):** compiled `add.wat` to valid `41`-byte `add.wasm` (`exit_code=0`, `hle_calls=6,206`, `wall=232.32ms`), validated it (`exit_code=0`, `hle_calls=7,962`, `wall=224.42ms`), and printed back the exact canonical module text (`exit_code=0`, `hle_calls=6,148`, `wall=216.21ms`).

### 6. `tectonic-typesetting/tectonic` `0.17.0` (MIT, Rust TeX engine)
- `tectonic.exe --version`: printed `Tectonic 0.17.0` (`exit_code=0`, `242` imports, `unresolved=0`, `84,130` relocs, `49,940` SEH entries, `hle_calls=700`, `wall=259.84ms`).

### 7. `cloudflare/cloudflared` `2026.12.2` (Apache-2.0, Go)
- `cloudflared.exe --version`: printed `cloudflared version 2026.12.2 (built 2026-12-17T05:15 UTC)` (`exit_code=0`, `89` imports, `unresolved=0`, `141,802` relocs, `27,136` SEH entries, `hle_calls=6,196`, `wall=1,325.76ms`).

### 8. `fatedier/frp` `0.73.0` (Apache-2.0, Go)
- `frpc.exe --version`: printed `0.73.0` (`exit_code=0`, `50` imports, `unresolved=0`, `74,074` relocs, `15,607` SEH entries, `hle_calls=398`, `wall=156.29ms`).
- `frps.exe --version`: printed `0.73.0` (`exit_code=0`, `50` imports, `unresolved=0`, `93,558` relocs, `19,429` SEH entries, `hle_calls=559`, `wall=184.40ms`).

### 9. `golang-migrate/migrate` `4.20.1` (MIT, Go)
- `migrate.exe -version`: printed `4.20.1` (`exit_code=0`, `48` imports, `unresolved=0`, `305,740` relocs, `59,487` SEH entries, `hle_calls=1,626`, `wall=447.11ms`).

### 10. `pressly/goose` `v3.30.2` (MIT, Go)
- `goose.exe -version`: printed `goose version: v3.30.2` (`exit_code=0`, `48` imports, `unresolved=0`, `200,668` relocs, `44,567` SEH entries, `hle_calls=592`, `wall=355.26ms`).

### 11. `projectdiscovery/dnsx` `1.3.1` (MIT, Go)
- `dnsx.exe -version`: printed banner and `[INF] Current Version: 1.3.1` (`exit_code=0`, `46` imports, `unresolved=0`, `112,232` relocs, `20,841` SEH entries, `hle_calls=1,653`, `wall=273.99ms`).

### 12. `projectdiscovery/subfinder` `v2.17.0` (MIT, Go)
- `subfinder.exe -version`: printed `[INF] Current Version: v2.17.0` (`exit_code=0`, `48` imports, `unresolved=0`, `128,760` relocs, `22,068` SEH entries, `hle_calls=2,105`, `wall=328.92ms`).

### 13. `projectdiscovery/nuclei` `v3.11.1` (MIT, Go)
- `nuclei.exe -version`: printed `[INF] Nuclei Engine Version: v3.11.1` (`exit_code=0`, `50` imports, `unresolved=0`, `642,758` relocs, `101,628` SEH entries, `hle_calls=3,136`, `wall=1,061.51ms`).

### 14. `gotestyourself/gotestsum` `v1.13.0` (Apache-2.0, Go)
- `gotestsum.exe --version`: printed `gotestsum version v1.13.0+dirty` (`exit_code=0`, `46` imports, `unresolved=0`, `30,882` relocs, `5,282` SEH entries, `hle_calls=357`, `wall=79.25ms`).

### 15. `evilmartians/lefthook` `2.3.3` (MIT, Go)
- `lefthook.exe version`: printed `2.3.3` (`exit_code=0`, `48` imports, `unresolved=0`, `58,908` relocs, `13,387` SEH entries, `hle_calls=364`, `wall=138.76ms`).

### 16. `bojand/ghz` `v0.121.0` (Apache-2.0, Go)
- `ghz.exe --version`: printed `v0.121.0` (`exit_code=0`, `46` imports, `unresolved=0`, `133,056` relocs, `28,881` SEH entries, `hle_calls=591`, `wall=213.62ms`).
- `ghz-web.exe -v`: printed `refs/tags/v0.121.0-beta` (`exit_code=0`, `153` imports, `unresolved=0`, `136,010` relocs, `30,629` SEH entries, `hle_calls=1,029`, `wall=275.90ms`).

### 17. `jpillora/chisel` `1.13.1` (MIT, Go)
- `chisel.exe --version`: printed `1.13.1` (`exit_code=0`, `48` imports, `unresolved=0`, `51,042` relocs, `10,880` SEH entries, `hle_calls=365`, `wall=118.07ms`).

### 18. `yorukot/superfile` `v1.6.1` (MIT, Go)
- `spf.exe --version`: printed `superfile version v1.6.1` (`exit_code=0`, `48` imports, `unresolved=0`, `84,274` relocs, `16,221` SEH entries, `hle_calls=1,299`, `wall=185.20ms`).

## Follow-Up Findings Outside `win64_os_ext/human_cpp_batch30.rs`

1. **`__stdio_common_vfscanf` stub returns `0` (`crates/al-hle/src/win64_os_ext/gui_apps_batch8.rs:106`):** `ncnnoptimize.exe` opened `t2.param` cleanly, ran shape inference, and wrote `t3_opt.param`, but printed `parse magic failed` and emitted an empty graph (`7767517\n0 0`) because `hle_stdio_common_vfscanf` is currently a stub returning `0`. Implementing full variadic `vfscanf` parsing is a clean standalone follow-up that will unlock full `ncnn` model parsing (including `ncnn2mem.exe`, which also printed `read magic failed 0`).
2. **`matinfo.exe` null-pointer dereference on `simple.filamat`:** While `matinfo.exe --help` exits `0`, passing the compiled `simple.filamat` (`27,813` B, valid `SREV_TAM` header) triggered `EXCEPTION_ACCESS_VIOLATION (0xc0000005)` reading `0x0` at `matinfo.exe+0x370761` (`unwind_info=0x004cfe50`). Worth a targeted trace in a follow-up entry.
3. **`glew32.dll` has no `AddressOfEntryPoint`:** Pure export DLL with zero `DllMain`; `al-run --exec` correctly rejects it as lacking an entry point, while `glewinfo.exe` and `visualinfo.exe` link OpenGL/GLU directly and run cleanly.

## Official Archives, Binaries, and Output SHA-256 Hashes

All downloads and test outputs stayed strictly outside the repo under `/home/androtim/al-cache/tmp-batch30/` (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `filament.tgz` | 873,639,911 | `acf6c7fe79226235b82bdfdcd507bffb3c0ef1ee807426085b1e646c03f8a8b3` | Apache-2.0 |
| `ncnn.zip` | 120,006,680 | `ef9fe4463e5db0f41484ad25e91686e709b91e400858639aed631c280dfa91d4` | BSD-3-Clause |
| `glew.zip` | 2,703,503 | `3792b7bb563d2870ce08491fd3f1147f2fe6a27a43076df475eea7c2b853fd0f` | BSD-3-Clause / MIT |
| `sdl3.zip` (companion) | 1,168,379 | `274a51d063f1e66dc4a529af80e52e5f9de382be3f045b84f0560d76b277f417` | Zlib |
| `sdl3_net.zip` | 68,402 | `13fca1f21f684a275597b4cf383370ae17c9fa06a6fcdd22654c84eb0c7aac08` | Zlib |
| `wasm-tools.zip` | 4,824,658 | `6426c58f28d0b835967e68a82f3b0d34e73371b5095df0c58d4b374731fc2d45` | Apache-2.0 WITH LLVM-exception / MIT |
| `tectonic.zip` | 21,060,223 | `f61ce51f0b0ade1015b7de7ef368541c5424e9756ecbd0d7af97d6d48030845f` | MIT |
| `cloudflared.exe` | 56,006,800 | `6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264` | Apache-2.0 |
| `frp.zip` | 14,692,534 | `446f015639edb81cb8eb9da14b5f12801fa16f3e29b697f0961e269a120444c8` | Apache-2.0 |
| `migrate.zip` | 18,828,629 | `bf68e2fdd1c8efd3cac59c6cb4cddca51546c402e3fc616172329d7686875ce8` | MIT |
| `goose.exe` | 44,085,760 | `15b48a6018045bc88049c7806230306a1154fa143152cfa2b553ca08798682e7` | MIT |
| `dnsx.zip` | 10,077,681 | `112c2d62d67d26a1b940ed9d10d500d2aa1ee3e3e18393d181ac4969936b9d96` | MIT |
| `subfinder.zip` | 10,578,907 | `a3fd612928d591fb31c1e59a2e06055e364421ba32251e553073f5673a2d3103` | MIT |
| `nuclei.zip` | 46,067,128 | `bb6cb9ff8939b753f6fcab06fd30a15f5bc61d8382a597871334c007a85ff9d2` | MIT |
| `gotestsum.tar.gz` | 2,706,110 | `fd5a6dc69e46a0970593e70d85a7e75f16714e9c61d6d72ccc324eb82df5bb8a` | Apache-2.0 |
| `lefthook.exe` | 15,566,848 | `145a1ebd724a9d3ef032fd8f3267a44dd5198756c73c05502894e3d35fb6a036` | MIT |
| `ghz.zip` | 18,613,210 | `80329e20b6fe6ccf1cda7c6fe454b2611d12298d6056d067f2229b57d8b151ca` | Apache-2.0 |
| `chisel.zip` | 4,931,601 | `304e85bf9d095b590f682d695c433e9b0506376cd7bb029155669106f6095d85` | MIT |
| `superfile.zip` | 14,683,054 | `dd7156c51bbbba7a0a0d1fcb10ebf60560762c4917729c40450641e27e2cb7c5` | MIT |

### Key Extracted Binaries and Verified Functional Outputs

- `filament/bin/matc.exe` (`7,912,448` B): `2fa86554830d15be46c5ad9bf362338b3ebd1c2576193ca3aafd915cd8a06da7`
- `filament/bin/cmgen.exe` (`942,592` B): `7eed7884507d2db9d09c7ee159d8ed4d6971517517755ced99b7abb6746df46f`
- `filament/bin/filamesh.exe` (`1,123,840` B): `aa9887fa52028e370281de8f487a1548e0d0653c3f90635c798fe42e8744c732`
- `filament/bin/mipgen.exe` (`3,463,168` B): `2870c578912df3193c5281cf65cb58e0bcfc7cfa432555632e6f8eeb3470fe24`
- `filament/bin/gltf_viewer.exe` (`21,381,120` B): `130d1a4afa5d959a0608b79520237a523f97da15811f692c38523e88138e1e99`
- `filament/bin/material_sandbox.exe` (`21,273,600` B): `ab1ea9430644507fb25f713785db7c746762affe53f88f04c84e7b50042a1a90`
- `filament/bin/basisu.exe` (`3,367,424` B): `57f912977d9a9cab330a0d1adc92820729d044e9fa9aa3c66f2adcf76476b2c5`
- `filament/bin/matinfo.exe` (`5,266,432` B): `19f037383827eeba90689d57d25f03d58ca870505869c20fa48404400af6b64f`
- `filament/bin/resgen.exe` (`691,712` B): `78e7cbeb56c286e4a533dac09c27707714252cb45b14d724818da234c0203d2c`
- `filament/bin/diffimg.exe` (`754,176` B): `de3b87a94bb104b87682a51b102ff472839fefdcad74f522925a7dab23a5c5b8`
- `filament/bin/glslminifier.exe` (`309,760` B): `95be12ddda458e9d9cb671cc308a674ce912397eabf0f40dbe02ada1afa8904d`
- `filament/bin/normal-blending.exe` (`716,288` B): `34e66c27566f6525f68a0196bc1b42863bd1c2eb86a662fa8d0028bcd5e6287c`
- `filament/bin/roughness-prefilter.exe` (`777,728` B): `96a67645cbb2c5f078c8907ecd144f349f00057636eea25fcbc2876adaa8e321`
- `filament/bin/specgen.exe` (`323,584` B): `9df4e01c0baa191b1101e649f2e9db391fcb55b9227d6c5bc60c02deb3276c4d`
- `filament/bin/specular-color.exe` (`368,640` B): `099e0b7ea3ce7f7ebf0b9081a2ec54c8a2a0e6589cd66594e709c7dd1549f2a6`
- `filament/bin/uberz.exe` (`741,888` B): `cfc66998029490b0f6f1306bfeb4b9fad169960243f5fefd45bf2f322ae6b4ff`
- `ncnnoptimize.exe` (`18,796,032` B): `3a5e3940bd2f0f54e5588794f0389a52235b89eb5c65427dcb8c3d95826408c8`
- `ncnn2mem.exe` (`18,583,040` B): `b48335a6a47b4df64780d4b93b1bd6aa713872512d1584975875353b45633b9b`
- `ncnnmerge.exe` (`17,920` B): `e642981f685f29ce6330d9e1414e790d8b964f2892dbf70e4b703bed9ee84b4a`
- `glewinfo.exe` (`540,672` B): `0d3939199e7a515a953351072dbd30fecfb042557a712f6ef4842f6b879bc75e`
- `visualinfo.exe` (`350,208` B): `953972f5aa48043cd5fb1d1b3875e9872e20e0bfdb05b31c42566116bce02b6f`
- `glew32.dll` (`472,576` B): `a4428b3283ded13b701797d433343eb923d29efe198d27d89e1f3f64f6516427`
- `SDL3.dll` (`2,876,416` B): `6cffcf8abea2d0368ac7685e1e9bdf02a4f8d02bc33f623801f5898de70c9aa1`
- `SDL3_net.dll` (`132,608` B): `b9634482e1cc284b890634e931d9c563b6a12f5b0768c3ca5152642ea9b24bd4`
- `wasm-tools.exe` (`13,223,424` B): `ebd4890ceffef3b0d0ca5de5067746228c216e3d5154d16a7af529fe4775a9d7`
- `tectonic.exe` (`51,538,432` B): `99ffcfdbf1ebf8bdda9e791942e3d06aedb12463fddc33f07de6f5211c8bf08d`
- `cloudflared.exe` (`56,006,800` B): `6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264`
- `frpc.exe` (`17,686,528` B): `8b7a81a7d83ceb4f8c6e8d1b499d3f692c1791449bac62664adde4805bc3ad64`
- `frps.exe` (`21,686,784` B): `4dac09673f1e0c44fd239c38898cd40369ad4bb2fcb9f9c372a46245cb9cdddf`
- `migrate.exe` (`62,682,112` B): `f8940a41869426ccd9d5554e15aa6f043b56b7e44c0f348677109c468cd759ed`
- `goose.exe` (`44,085,760` B): `15b48a6018045bc88049c7806230306a1154fa143152cfa2b553ca08798682e7`
- `dnsx.exe` (`29,313,024` B): `d6a537c3de479f02727a09e7291ab42f7676df7a8c86b396829e83108b8aa42f`
- `subfinder.exe` (`31,289,856` B): `163c509636aaea3d333c5f3119fd9152cf661d7aef7212522509c14aa20475c6`
- `nuclei.exe` (`144,920,576` B): `73d5e5b0dde9ea5d5fc15dcc34c756148ccae20dc431a21e611af11b8649b480`
- `gotestsum.exe` (`6,332,416` B): `1f697326e03391d9417e6dff8c7d218296d120e482c61e62aa0a67e40a0a5802`
- `lefthook.exe` (`15,566,848` B): `145a1ebd724a9d3ef032fd8f3267a44dd5198756c73c05502894e3d35fb6a036`
- `ghz.exe` (`28,057,600` B): `b141d50a92024408a19a41edaa262363cf043bf0fca97d8816f8b51e2c689187`
- `ghz-web.exe` (`29,882,880` B): `7bec99d0caddf982a7870e2ef723158925dd3242971895671a1a5e46bf5293c0`
- `chisel.exe` (`12,092,416` B): `39206985e53ea00098c03232e0dda248685e57811ef36d6b0d24cdf4569cc615`
- `spf.exe` (`30,005,248` B): `3e8f264234c5ff498c987323eac61dbf3b27a12cf0b5966d21a143ca91124af8`
- `work/func/simple.filamat` (`27,813` B): `00b526078c7b59bf3032da72f3aa06cda85fc7d099fd25518d52ef485265e3d1`
- `work/func/add.wasm` (`41` B): `f61fd62f57c41269c3c23f360eeaf1090b1db9c38651106674d48bc65dba88ba`

## Verification

- Windows `1.98.1-x86_64-pc-windows-gnu` (`C:\AnotherLayer-cache\target-slot2`):
  - `cargo clippy -p al-hle --lib --tests -j 3 -- -D warnings`: passed (`0` warnings; `1m 28s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch30`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
- WSL (`/home/androtim/al-cache/target-wsl-slot2`):
  - `cargo fmt --all -- --check`: passed (`0` diffs after placing `pub mod human_cpp_batch30;` in sorted order after `human_cpp_batch3`).
  - `cargo clippy -p al-hle --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `56.02s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch30`: passed (`2 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo build -p al-runtime --bin al-run -j 3`: passed (`23.69s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Policy checks (`C:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root C:\AnotherLayer-wt-853`: passed.
  - `xtask devlog-check --root C:\AnotherLayer-wt-853`: passed.
