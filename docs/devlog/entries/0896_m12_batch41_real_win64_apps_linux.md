# Entry #896: M12 Batch 41 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `entry896-m12-batch41-real-win64-apps-linux`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **12 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch41.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs` with zero visibility edits needed in other modules), unlocking live Linux execution across **3 major C++ and Go binaries**:

- `WasmEdge/WasmEdge` `0.19.0` (`Apache-2.0`, C++ WebAssembly runtime and AOT compiler): **`MoveFileTransactedW`, `RemoveDirectoryTransactedW`, `SymRefreshModuleList`, `feholdexcept`, `fesetenv`, `?_Getcat@facet@locale@std@@SA_KPEAPEBV123@PEBV23@@Z`, `?is@?$ctype@D@std@@QEBA_NFD@Z`, and `?sync_with_stdio@ios_base@std@@SA_N_N@Z` unlocked `wasmedge.dll` (`536/536`, `unresolved=0`, `exit_code=0`, `EntryReturn`, `133,616` SEH entries, `95,702` relocs, `wall=1,190.56ms`), `wasmedge.exe`, and `wasmedgec.exe`**. Running `wasmedge.exe --reactor add.wasm add 19 23` executed real WebAssembly bytecode and printed `42` (`exit_code=0`, `crt_exit`, `4,394` HLE calls, `hle_errors=0`).
- `google-deepmind/mujoco` `4.2.0` (`Apache-2.0`, C++ physics engine and tools): **`MSVCP140.dll!??_8?$basic_istream@DU?$char_traits@D@std@@@std@@7B@` unlocked `mujoco.dll` (`236/236`, `unresolved=0`, `exit_code=0`, `EntryReturn`, `9,216` SEH entries, `wall=191.05ms`)**, `dependencies.exe` (`exit_code=0`, `crt_exit`, `597` HLE calls, `hle_errors=0`), `testspeed.exe` (`exit_code=0`, `crt_exit`), and `compile.exe` (printed full usage, `exit_code=1` as documented when run with no arguments).
- `go-gost/gost` `v3.3.3` (`MIT`, Go proxy/tunnel with Win32 serial support): **`KERNEL32.dll!SetCommMask`, `SetupComm`, and `WaitCommEvent` unlocked `gost.exe` past `serial.init.0()`**, printing `gost 3.3.3 (go1.27.3 windows/amd64)` and `-h` usage (`exit_code=0`, `ExitProcess`, `50/50` imports, `unresolved=0`, `200,718` relocs, `45,203` SEH entries, `846..863` HLE calls, `hle_errors=0`).

It live-verifies **18 strictly permissive (MIT / Apache-2.0 / BSD-3-Clause / Unlicense)** official, unmodified Windows x64 open-source releases (**20+ verified `.exe` and `.dll` targets**, zero overlap with Batches 1-40, unpacked strictly inside `/tmp/m12_batch41/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C++, Haskell/GHC, Rust, and Go. Every verified run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `WasmEdge/WasmEdge` `0.19.0` (`Apache-2.0`, C++ WebAssembly runtime): **unlocked `wasmedge.dll` (`536/536`), `wasmedge.exe`, and `wasmedgec.exe`**; ran `add.wasm` (`19 + 23` -> `42`, `exit_code=0`, `crt_exit`, `4,394` HLE calls)
2. `google-deepmind/mujoco` `4.2.0` (`Apache-2.0`, C++ physics engine): **unlocked `mujoco.dll` (`236/236`)**, `dependencies.exe` (`exit_code=0`, `crt_exit`, `597` HLE calls), `testspeed.exe` (`exit_code=0`, `crt_exit`), and `compile.exe` usage
3. `go-gost/gost` `v3.3.3` (`MIT`, Go proxy/tunnel): **unlocked `gost.exe`**, `-V` (`gost 3.3.3 (go1.27.3 windows/amd64)`) and `-h` (`exit_code=0`, `ExitProcess`, `863` HLE calls)
4. `horsicq/DIE-engine` `4.0.0` (`MIT`, C++ Detect-It-Easy PE/ELF analyzer): `diec.exe -j jwt.exe` parsed a 3.37 MB PE64 binary and emitted JSON identifying `"filetype": "PE64"`, `"size": "3373056"`, `"name": "Rust"`, `"string": "Compiler: Rust"` (`exit_code=0`, `crt_exit`, `2,340,804` HLE calls, `wall=8,323.94ms`)
5. `unisonweb/unison` `release/2.0.2` (`MIT`, Haskell/GHC Unison language, `179.0 MB` `unison.exe` + `77.5 MB` `unisonrt.exe`): `unison.exe --version` (`release/2.0.2 (built on 2026-11-22)`, `511` imports, `unresolved=0`, `1,240,930` relocs, `2,276` HLE calls) and `unisonrt.exe --version` (`435` imports, `unresolved=0`, `543,858` relocs, `2,246` HLE calls), both `exit_code=0` (`crt_exit`)
6. `ruffle-rs/ruffle` `v0.8.0` (`MIT`/`Apache-2.0`, Rust Flash emulator): `--version` (`Ruffle 0.8.0-stable (cd4cb8f45f144d5a9209f496ee09b60ad136b5b3 2026-11-19)`, `340` imports, `unresolved=0`, `19,231` SEH entries, `664` HLE calls, `exit_code=0`)
7. `str4d/rage` `v0.13.0` (`Apache-2.0`, Rust age encryption and companion identity generator): generated a real post-quantum `age1pq1...` keypair, encrypted `secret.txt` (`43` B) -> `secret.age` (`1,769` B), and decrypted back to exact byte-for-byte SHA-256 match (`exit_code=0`, `crt_exit`)
8. `mike-engel/jwt-cli` `6.2.0` (`MIT`, Rust JWT encoder/decoder): signed HS256 JWT (`sub=anotherlayer`, `num=42`) and verified/decoded it back across a separate process with `--ignore-exp --secret alsecret` (`exit_code=0`, `ExitProcess`, `499` / `448` HLE calls)
9. `medialab/xan` `0.61.0` (`Unlicense`, Rust CSV toolkit): sorted `items.csv` numerically descending (`sort -s score -N -R -o sorted.csv`) producing `name,score / beta,25 / alpha,10 / gamma,7` (`exit_code=0`, `ExitProcess`, `45,912` HLE calls)
10. `sqldef/sqldef` `v3.12.0` (`MIT` + `Apache-2.0` parser, Go SQL schema migration, `sqlite3def.exe` + `mysqldef.exe`): applied `schema.sql` to persist a real `8,192` B SQLite database `test.db` (`512` HLE calls) and exported `CREATE TABLE widgets (id INTEGER PRIMARY KEY, name TEXT NOT NULL, score INTEGER);` in a follow-up process (`487` HLE calls), plus `mysqldef.exe --version` (`3.12.0 (fea6e6c)`, `exit_code=0`)
11. `go-acme/lego` `v5.10.3` (`MIT`, Go ACME TLS client): `--version` (`lego version 5.10.3 windows/amd64`, `262,132` relocs, `33,627` SEH entries, `1,552` HLE calls, `exit_code=0`)
12. `stefanprodan/timoni` `v0.38.0` (`Apache-2.0`, Go CUE/K8s package manager): `version` (`client: 0.38.0`, `cue: 0.18.0`, `238,814` relocs, `61,668` SEH entries, `1,889` HLE calls, `exit_code=0`)
13. `caddyserver/xcaddy` `v0.4.7` (`Apache-2.0`, Go Caddy builder): `version` (`v0.4.7`, `385` HLE calls, `exit_code=0`)
14. `itchyny/mmv` `v0.1.6` (`MIT`, Go batch renamer): `--version` (`mmv 0.1.6 (rev: cf6f045/go1.20.3)`, `343` HLE calls, `exit_code=0`)
15. `noahgorstein/jqp` `v0.9.0` (`MIT`, Go jq TUI): `--version` (`jqp version 0.9.0`, `1,177` HLE calls, `exit_code=0`)
16. `jaegertracing/jaeger` `v2.23.0` (`Apache-2.0`, Go tracing tools, `jaeger-esmapping-generator.exe`): `--help` (`718` HLE calls, `exit_code=0`)
17. `projectdiscovery/mapcidr` `v1.1.97` (`MIT`, Go CIDR toolkit): `-cidr 192.0.2.0/30 -silent` expanded `192.0.2.0`, `192.0.2.1`, `192.0.2.2`, ... (`exit_code=0`, `1,425` HLE calls)
18. `projectdiscovery/asnmap` `v1.2.0`, `cdncheck` `v1.4.0`, `uncover` `v1.2.1`, `urlfinder` `v0.0.3`, `notify` `v1.0.7` (`MIT`, Go security suite): all verified `-version` with `exit_code=0`, `unresolved=0`, `hle_errors=0` (`1,317..1,918` HLE calls)

Additional analyzed targets (`compile.exe` XML load hang, `mmv` wildcard rename path handling, `diel.exe`/`die.exe` GUI timeouts, and `mujoco_studio.exe`) are recorded under Follow-Up Findings below.

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch41.rs`)

Implemented **12 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem/registry/network escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`. Reused existing repo helpers directly (`uv_ext::resolve_sandbox_path`, `human_cpp_batch2::ASCII_CTYPE_TABLE`, `gui_apps_batch2::hle_crt_fegetround`, `gui_apps_batch2::hle_crt_fesetround`) with zero edits to earlier modules:

- **`kernel32.dll` / `kernelbase.dll` (5 exports):**
  - `MoveFileTransactedW`: validates non-null transaction handle (`ERROR_INVALID_HANDLE`), resolves both UTF-16 paths inside `uv_ext::resolve_sandbox_path`, enforces `MOVEFILE_REPLACE_EXISTING`, and renames strictly within the sandbox.
  - `RemoveDirectoryTransactedW`: validates non-null transaction handle, resolves UTF-16 path inside `uv_ext::resolve_sandbox_path`, and removes an empty directory with Win32 error mapping.
  - `SetCommMask`: validates non-null handle and stores the event mask in a bounded `Mutex<BTreeMap<usize, u32>>` (cap `256`).
  - `SetupComm`: validates non-null handle and returns `TRUE` with `ERROR_SUCCESS`.
  - `WaitCommEvent`: validates non-null handle and writable `lpEvtMask`, writes `0` (no pending event), and returns `TRUE`.
- **`dbghelp.dll` (1 export):**
  - `SymRefreshModuleList`: validates non-null process handle (`ERROR_INVALID_HANDLE`) and returns `TRUE` with `ERROR_SUCCESS`.
- **`msvcp140.dll` (4 exports):**
  - `??_8?$basic_istream@DU?$char_traits@D@std@@@std@@7B@`: static MSVC x64 `vbtable` `[0i32, 0x10]` pointing to the `std::basic_ios<char>` virtual base at offset `+0x10`.
  - `?_Getcat@facet@locale@std@@SA_KPEAPEBV123@PEBV23@@Z`: documented MSVC `<xlocale>` base fallback returning `usize::MAX` (`(size_t)-1`).
  - `?is@?$ctype@D@std@@QEBA_NFD@Z`: reads `_Ctype._Table` at `this + 0x18` when valid (falling back to `human_cpp_batch2::ASCII_CTYPE_TABLE`) and tests `(table[ch as u8] & mask) != 0`.
  - `?sync_with_stdio@ios_base@std@@SA_N_N@Z`: atomic boolean flag (default `true`), atomically swaps and returns previous value.
- **`ucrtbase.dll` / `msvcrt.dll` (and `api-ms-win-crt-*` aliases) (2 exports):**
  - `feholdexcept`: saves current FP rounding mode via `gui_apps_batch2::hle_crt_fegetround` and zero exception status into the 8-byte MSVC UCRT `FenvT`.
  - `fesetenv`: handles null (`-1`), `FE_DFL_ENV` sentinel pointers (default rounding mode `0`), or valid `FenvT` pointers, forwarding masked rounding bits (`0x0300`) to `gui_apps_batch2::hle_crt_fesetround`.

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`google-deepmind/mujoco` `4.2.0` XML compilation:** `mujoco.dll` (`236/236`), `dependencies.exe`, and `testspeed.exe` all load and exit `0` (`hle_errors=0`). Passing an XML path to `compile.exe` (even `nonexistent.xml`) timed out at `5s..25s`, likely inside MuJoCo's file/exception path on startup. Needs focused trace debugging.
2. **`horsicq/DIE-engine` `4.0.0` GUI companion binaries:** `diec.exe` passed both `-v` and full PE64 JSON analysis (`-j jwt.exe`, `2,340,804` HLE calls, `hle_errors=0`), while `diel.exe` and `die.exe` timed out at `20s`. Also note `diec.exe` reports `unresolved=853` for unused/delay-loaded imports that were not invoked during CLI inspection.
3. **`itchyny/mmv` `v0.1.6` wildcard rename:** `--version` exits `0`, while `mmv.exe foo_*.txt bar_#1.txt` reported `The system cannot find the file specified.` inside the sandbox working directory.
4. **`projectdiscovery/mapcidr` `v1.1.97` `-o ips.txt`:** Printed the expanded `192.0.2.0/30` addresses cleanly to stdout while leaving `ips.txt` at `0` bytes.
5. **`jaegertracing/jaeger` `v2.23.0` mapping generation:** `--help` exits `0`; running with `--backend es8` exited `1` requesting the required `--mapping` flag.

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/m12_batch41/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `mujoco-4.2.0-windows-x86_64.zip` | 21,825,434 | `3e423ba77687a34cdca54d25db443542708c746a46373e7e0673006c699872ff` | Apache-2.0 |
| `WasmEdge-0.19.0-windows.zip` | 25,926,092 | `a5240c7dafbb70c970e2fa56c047103638e04e22d1963d7d6405738db5d893e8` | Apache-2.0 |
| `die_win64_4.0.0.zip` | 31,415,455 | `522a649e795123ab89bb7963e3b7c0b492af5a1ece8052f1dee04f3d5cd58593` | MIT |
| `ucm-windows-x64.zip` | 66,399,682 | `a392cb0c11b91e71c63115043892ea160d0bc4aceda5a07fc7c12dc84ac7978d` | MIT |
| `ruffle-0.8.0-windows-x86_64.zip` | 21,818,922 | `7833834077b76700dd69e01c0dbd8e7fce735235da555a59f9e83f27793bcf82` | MIT / Apache-2.0 |
| `rage-v0.13.0-x86_64-windows.zip` | 2,675,572 | `61db312eafa0f8a3e15a027fb99016060da6587105c2cef8752f53979d4de42d` | Apache-2.0 |
| `jwt-windows.tar.gz` | 1,361,998 | `f8dc93223cf7f778e1d8c2787832b4a5f70511ad0073424d27bbdb3f071ddd4f` | MIT |
| `xan-x86_64-pc-windows-msvc.zip` | 6,473,075 | `5f7bef4dcffbfb3a3a937ac180ed76cdf966cb13647251beffddb84d01c1ae54` | Unlicense |
| `sqlite3def_windows_amd64.zip` | 4,684,102 | `5eb15040c8b2fbb524afa1c9729de3bc73f7663052592490f212c9f1de1b3e58` | MIT / Apache-2.0 |
| `mysqldef_windows_amd64.zip` | 4,216,029 | `c310bff2b173545a97c03a98050f11ec7d8078747911db8850d044d7fd703d92` | MIT / Apache-2.0 |
| `lego_v5.10.3_windows_amd64.zip` | 15,736,727 | `05a5433f6d64b1d8998e9cea2a18c78cbae1741a08ff3e2be4c34d33d88883d3` | MIT |
| `xcaddy_0.4.7_windows_amd64.zip` | 2,094,136 | `9d9f078975f81e3249ffc71f2b919612098429a040d6f600ce1f4e48ba733c2d` | Apache-2.0 |
| `mmv_v0.1.6_windows_amd64.zip` | 839,188 | `28a5dcca076b71b0e5fe011fe96f8e1b8e9283f4f0b6b5ba6830fb50d2dfcc94` | MIT |
| `jqp_Windows_x86_64.tar.gz` | 5,150,679 | `926a509b9fb5fd8d5876a1db42a79baf46de2e14948bc2b19e3d1069fdd42476` | MIT |
| `gost_3.3.3_windows_amd64v3.zip` | 17,510,738 | `e333f301943ab6a6af4857a22fbfa83adfb6a9b3cb87f822195fa652b283e168` | MIT |
| `timoni_0.38.0_windows_amd64.zip` | 23,072,505 | `e664cfc7c7507a71605d5932c8a249a3151d035e416ec85ce6778387cd995ff4` | Apache-2.0 |
| `jaeger-tools-2.23.0-windows-amd64.zip` | 44,615,167 | `565f8a1b6ab3a72cf551558d6d95c0e4bb9c9638891f3e8c503a39e04cd2a740` | Apache-2.0 |
| `mapcidr_1.1.97_windows_amd64.zip` | 10,581,926 | `36eb0501a196fae6dc0fc24d3cad6e3db213f6e3d65547b2b2a073a4b734ee8c` | MIT |
| `asnmap_1.2.0_windows_amd64.zip` | 9,281,294 | `78b3f436bc7b78898740f6e5f61907520fb7da774ecec15d8ba9dccd01a111ad` | MIT |
| `cdncheck_1.4.0_windows_amd64.zip` | 8,017,173 | `b1ad3184d09ee4ffb99724b472daf0bb4e19c69fd1122ea28c6bfc1e6239d76c` | MIT |
| `uncover_1.2.1_windows_amd64.zip` | 10,510,935 | `09e10b9e0c8b0ec723b86d56af8f3b416bb462d6c85c831e53eeaf678d8f61fd` | MIT |
| `urlfinder_0.0.3_windows_amd64.zip` | 6,600,675 | `f49cbfe4253d147d9a094cd8c336016311d79e64cc22d6a8336be48ef1cb6fb1` | MIT |
| `notify_1.0.7_windows_amd64.zip` | 6,603,713 | `1480b43f2e6c961c68fc3cbdf69772c168ca70049e849925d854c2cb4d96a570` | MIT |

### Key Extracted Binaries and Verified Functional Outputs

- `bin/wasmedge/bin/wasmedge.exe` (`17,920` B): `c4c35edae4c65c786e4edbc4f2ab9b115003cb9976d6b5b597f6618665c46ba3`
- `bin/wasmedge/bin/wasmedgec.exe` (`17,920` B): `66cac31f3cccb38b373fb53fc653daebb77386f9ee225c8c7f1b3692452f7395`
- `bin/mujoco/bin/compile.exe` (`29,336` B): `b35d7d565c2b602d97c6212b2c9ae56ee7cbfcf1e389327e2ae975660b567cec`
- `bin/mujoco/bin/dependencies.exe` (`31,896` B): `1f35f74655abfb4273750271d5a6c53279fc297ccf55e3bacbab2b5c3ed89543`
- `bin/mujoco/bin/testspeed.exe` (`102,552` B): `d51a614271c9be8f6b72dd823d9aadedb92dd84858d176f4f3069642236ffa87`
- `bin/gost/gost.exe` (`48,705,024` B): `b3fbeea1b779b0d1a637ef482c10dda0a0adac226baed5275054b6e3cbd98a09`
- `bin/die/diec.exe` (`8,085,504` B): `60e2383d89a9880a520c753b027e8178154077af1883384c3a819c0a89ded8eb`
- `bin/unison/unison/unison.exe` (`178,978,816` B): `b91222f39fbdcda71bf5dbcc10556dc8c2cf0f36c86d6d63e7014e57c84fa0e6`
- `bin/unison/unison/unisonrt.exe` (`77,541,888` B): `a99933a0454066ad297c1ea9e01af7481f0116fc785b57817121a3cec95564e6`
- `bin/ruffle/ruffle.exe` (`27,445,760` B): `9f92a16c183b947778e51a95ad2cfb0d4cc35c27d0b51d0ddacd5f6f21546eba`
- `bin/rage/rage/<identity-gen>.exe` (`2,619,392` B): `0c71a7527957afa823a8503696138e266c60a3d8d29b217434622986b89f2956`
- `bin/rage/rage/rage.exe` (`4,142,080` B): `48c62f9a490f2f048107d95bc5ca1ce6d7a2de2c3dffac162128a2c28608e43f`
- `bin/jwt/jwt.exe` (`3,373,056` B): `3ce53fa9413714a1b3c27da1da7346f1cd18a09a7b2b8e52032912d5de3409b5`
- `bin/xan/xan.exe` (`18,447,872` B): `0f0350a0856ab0e5a391ed37d36451f569a2a7f68123ff66fd23c24f5c3a6363`
- `bin/sqlite3def/sqlite3def.exe` (`11,514,880` B): `4a091c55faa34e4e0a9712879ddbf3095b5b1f9417bcd5d925b6ef6c1ce7ea43`
- `bin/mysqldef/mysqldef.exe` (`10,756,608` B): `83accaa14aa931212a784648fdac781cd0afd23e259aa096ab80f47a5dfe3876`
- `bin/lego/lego.exe` (`43,712,512` B): `73029398d87a666f6a3f1632d033a6ba720ff6a540e40e5950294ed24a9c9eb9`
- `bin/xcaddy/xcaddy.exe` (`5,191,680` B): `f86eebf3908e1a997a20c266b2d09fcb7b84e7914969dccfbdc3acdb66bc4a98`
- `bin/mmv/mmv_v0.1.6_windows_amd64/mmv.exe` (`1,807,360` B): `4164bc30b4a3f7040a42b59be7e306f656052d37a4368ff2bf7834a0561b6e15`
- `bin/jqp/jqp.exe` (`13,999,104` B): `64b7722407f71185cda6e7e174a7c77a612e5a3c51f5b044e7173baaeba2bb57`
- `bin/timoni/timoni.exe` (`66,806,272` B): `12d6edce2b44211859e5dc44f5408b4fe43c33c15edef277a9b4d7308c980951`
- `bin/jaeger/jaeger-tools-2.23.0-windows-amd64/jaeger-esmapping-generator.exe` (`27,007,488` B): `34ef6bcad72c6cf62af66e271851ba3dbdfdbb9e370c7eedb3bd43843d8bdfe0`
- `bin/mapcidr/mapcidr.exe` (`29,518,848` B): `ccf4941e421843fde5da80066954f9f77e4c4dd81b7b2069b85ab7ac2903996a`
- `bin/asnmap/asnmap.exe` (`26,461,184` B): `0567bd371bea67c323e92e8b2969641e36852d46ed107d442c0a4315346338f8`
- `bin/cdncheck/cdncheck.exe` (`24,360,448` B): `75fa3bc6d9e413735eddbf9a78417702b1efdaa95a099fafcf7a1f8029751629`
- `bin/uncover/uncover.exe` (`30,922,752` B): `03981704ff12e55d66fa8ca0dac43c18ccc25b27ca0cf3efd74e6a308dc56f3b`
- `bin/urlfinder/urlfinder.exe` (`19,238,912` B): `5227b4bf462b88994d4fe703aacbe8ec203c73b58c32415a785b2cd94902f4d7`
- `bin/notify/notify.exe` (`18,769,920` B): `d338889fd86b68cccf8c0315d2d59fa278857cd3df95e5766205012cb9db6612`
- `work/add.wasm` (`41` B): `f61fd62f57c41269c3c23f360eeaf1090b1db9c38651106674d48bc65dba88ba`
- `work/secret.txt` (`43` B): `24c68fd5dfa3cd2a794f15ffc2ff8e114c04c8068e1afa30b090a983871d387c`
- `work/secret.age` (`1,769` B): `0d734e3eeba94b598a7a50a798458c866ac69989b223531c401a1ecd43117347`
- `work/secret.dec.txt` (`43` B): `24c68fd5dfa3cd2a794f15ffc2ff8e114c04c8068e1afa30b090a983871d387c`
- `work/items.csv` (`36` B): `c1f1dbe6840ed1567b3c5637b9328b629793f8de00eaed646965943514d1fea2`
- `work/sorted.csv` (`36` B): `f97f0e20950f581084b9bfce597a65c43b16197257fc4289d8cd6eabcb450b02`
- `work/sqldef_test/schema.sql` (`82` B): `87e5658120dcc6a0c76a4101030de60edabe126521559f01fbdc5d7e5ebed6cb`
- `work/sqldef_test/test.db` (`8,192` B): `14a94cd42071d04062298b28f89c80246890483463015ed325fcb509644b5c75`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 05s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch41`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows `1.98.1-x86_64-pc-windows-gnu` (`C:\AnotherLayer-cache\target-slot2`):
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 41s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch41`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
- Policy checks (`C:\AnotherLayer\target\debug\xtask.exe`):
  - `xtask policy --root C:\AnotherLayer-wt-896`: `PASS` (`2112` files scanned).
  - `xtask devlog-check --root C:\AnotherLayer-wt-896`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/m12_batch41` removed inside WSL and verified absent (`CLEANUP_OK`).
