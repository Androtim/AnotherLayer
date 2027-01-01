# Entry #903: M12 Batch 43 Real Human-Written Win64 Apps Live-Verified on Linux

**Date:** 2027-01-01
**Branch:** `feat/entry903-m12-batch43`
**Milestone:** M12 (App Compatibility)

## Summary

This entry adds **24 missing documented Win64 exports** in `crates/al-hle/src/win64_os_ext/human_cpp_batch43.rs` (zero duplicates with earlier batches, wired into `crates/al-hle/src/win64_os_ext/mod.rs`) plus **6 documented DLL ordinal mappings** in `crates/al-hle/src/resolver.rs` (`comctl32.dll!#2` -> `MenuHelp`, `comctl32.dll!#4` -> `GetEffectiveClientRect`, `oleaut32.dll!#94` -> `VarDateFromStr`, `oleaut32.dll!#185` -> existing `VariantTimeToSystemTime` in `oleaut32_com.rs`, `shell32.dll!#42` -> `IsLFNDriveW`, and `shell32.dll!#66` -> `IsNetDrive`):

- `microsoft/winfile` `v10.4.0.0` (`MIT`, C Win32 classic Windows File Manager): **all 25 unique unresolved PE64 imports across 8 DLLs are now resolved (`372/372`, `unresolved=0`, `wx_violations=0`, `hle_errors=0`)**. On live Linux execution, `Winfile.exe` runs through CRT startup, `KERNEL32.dll` (`121/121`), `USER32.dll` (`138/138`), `GDI32.dll` (`22/22`), `ADVAPI32.dll` (`10/10`), `ole32.dll` (`7/7`), `OLEAUT32.dll` (`2/2`), `SHELL32.dll` (`7/7`), `SHLWAPI.dll` (`7/7`), `COMCTL32.dll` (`4/4`), `VERSION.dll` (`3/3`), `MSVCP140.dll` (`2/2`), `VCRUNTIME140*.dll` (`12/12`), and UCRT (`37/37`) before hitting a separate resource-handle follow-up finding in `kernel32_rsrc.rs` (`0x474C_0001`).

It live-verifies **18 strictly permissive (MIT / Apache-2.0)** official, unmodified Windows x64 open-source releases (**21 inspected and executed `.exe` targets**, zero overlap with Batches 1-42, unpacked strictly inside `/tmp/al_batch43/` in WSL and deleted completely before finishing, never committed) under `al-run --exec <exe> --no-gpu` on Linux (WSL), spanning C, C++, C++/Qt5, and Go. Every verified passing run reported `wx_violations=0`, `rows_lost=0`, `live_com_leaked=0`, and `hle_errors=0`:

1. `gbdev/rgbds` `v1.0.5` (`MIT`, C++ SM83 assembler, linker, header fixer, and graphics converter; 4 binaries verified):
   - `rgbasm.exe -V` (`rgbasm v1.0.5`, `102/102`, `unresolved=0`, `exit_code=0`, `ExitProcess`, `65.67ms`) and **end-to-end assembly** of `T:\hello.asm` (`183` B) into `T:\hello.o` (`293` B, valid `RGB9` object magic `524742390d000000`, `1,197` HLE calls, `exit_code=0`, `67.99ms`).
   - `rgblink.exe -V` (`rgblink v1.0.5`, `92/92`, `unresolved=0`, `exit_code=0`, `68.54ms`) and **end-to-end link** of `T:\hello.o` into `T:\hello.bin` (`32,768` B exact 32 KiB ROM image, `395,370` HLE calls, `exit_code=0`, `1,666.91ms`).
   - `rgbfix.exe -V` (`rgbfix v1.0.5`, `97/97`, `unresolved=0`, `exit_code=0`, `46.48ms`) and **end-to-end header/padding fix** (`-v -p 0xFF T:\hello.bin`, `466` HLE calls, `exit_code=0`, `40.21ms`).
   - `rgbgfx.exe -V` (`rgbgfx v1.0.5`, `92/92`, `unresolved=0`, `exit_code=0`, `56.98ms`).
2. `Chlumsky/msdfgen` `v1.13.1` (`MIT`, C++ multi-channel signed distance field generator):
   - `msdfgen.exe --help` (`Multi-channel signed distance field generator by Viktor Chlumsky v1.13.1 with Skia`, `88/88`, `unresolved=0`, `exit_code=0`, `91.46ms`).
   - **End-to-end MSDF PNG generation** (`msdf -defineshape "{0,0; 10,0; 10,10; 0,10; #}" -size 64 64 -pxrange 4 -o T:\quad_msdf.png`): produced valid PNG `quad_msdf.png` (`211` B, magic `89504e470d0a1a0a`, `185` HLE calls, `exit_code=0`, `75.50ms`).
   - **End-to-end SDF PNG generation** (`sdf ... -size 32 32 -pxrange 4 -o T:\quad_sdf.png`): produced valid PNG `quad_sdf.png` (`128` B, magic `89504e470d0a1a0a`, `173` HLE calls, `exit_code=0`, `63.50ms`).
3. `Chlumsky/msdf-atlas-gen` `v1.4` (`MIT`, C++ SDF font atlas generator): `msdf-atlas-gen.exe --help` (`MSDF Atlas Generator by Viktor Chlumsky v1.4.0 (with MSDFgen v1.13.0 & Skia)`, `98/98`, `unresolved=0`, `exit_code=0`, `88.94ms`).
4. `microsoft/winfile` `v10.4.0.0` (`MIT`, C Win32 classic Windows File Manager): **unlocked all 25 missing imports (`372/372`, `unresolved=0`, `hle_errors=0`, `wx_violations=0`)**; see Follow-Up Findings for the `kernel32_rsrc.rs` resource-handle fault.
5. `horsicq/XAPKDetector` `0.03` (`MIT`, C++/Qt5): `xapkdc.exe -v` ran cleanly through CRT startup (`exit_code=0`, `crt_exit`, `174` HLE calls, `hle_errors=0`, `299.27ms`), emitting `[AnotherLayer MessageBoxW] xapkd: xapkd 0.03`; all OS imports resolved (`78/363`, remaining `285` are Qt5 DLLs).
6. `google/addlicense` `v1.2.0` (`Apache-2.0`, Go):
   - `-h` (`46/46`, `unresolved=0`, `302` HLE calls, `exit_code=0`, `120.07ms`).
   - **End-to-end license header workflow**: `-check T:\sample.go` flagged missing header (`exit_code=1`, printed `T:\sample.go`), `-l mit -c TestAuthor -y 2027 T:\sample.go` inserted the full MIT copyright header (`29` B -> `1,138` B, `exit_code=0`, `72.65ms`), and re-running `-check T:\sample.go` passed (`exit_code=0`, `70.58ms`).
7. `kubernetes/kompose` `v1.39.0` (`Apache-2.0`, Go):
   - `version` (`1.39.0 (f90c0f540)`, `46/46`, `unresolved=0`, `exit_code=0`, `435.38ms`).
   - **End-to-end Compose-to-Kubernetes conversion** (`convert -f T:\compose.yaml -o T:\k8s_out`): generated `web-deployment.yaml` (`775` B) and `web-service.yaml` (`368` B) with `exit_code=0`, `1,356` HLE calls, `hle_errors=0`, `405.39ms`.
8. `cloudflare/pint` `v0.91.0` (`Apache-2.0`, Go):
   - `version` (`0.91.0 (revision: 5bb7e605d94723a00e676ee64eea5814b567ad6c)`, `50/50`, `unresolved=0`, `exit_code=0`, `405.21ms`).
   - **End-to-end rule lint** (`lint --offline T:\rules.yml`): checked Prometheus rules with 10 workers offline (`702` HLE calls, `exit_code=0`, `362.69ms`).
9. `fairwindsops/polaris` `10.2.9` (`Apache-2.0`, Go):
   - `version` (`Polaris version:10.2.9`, `50/50`, `unresolved=0`, `exit_code=0`, `770.88ms`).
   - **End-to-end YAML audit** (`audit --audit-path T:\deploy.yaml --format json`): emitted structured JSON (`"PolarisOutputVersion": "1.0"`, `2,046` HLE calls, `exit_code=0`, `739.64ms`).
10. `stripe/stripe-cli` `v1.57.0` (`Apache-2.0`, Go): `version` (`stripe version 1.57.0`, `48/48`, `unresolved=0`, `25,093` SEH entries, `exit_code=0`, `2,448.61ms`).
11. `planetscale/cli` `v0.367.0` (`Apache-2.0`, Go): `version` (`pscale version 0.367.0 (build date: 2026-12-18T19:25:07Z commit: dac88c3f)`, `48/48`, `unresolved=0`, `33,941` SEH entries, `exit_code=0`, `989.91ms`).
12. `digitalocean/doctl` `v2.20.0` (`Apache-2.0`, Go): `version` (`doctl version 2.20.0-release`, `Git commit hash: eb501e69`, `48/48`, `unresolved=0`, `36,416` SEH entries, `exit_code=0`, `660.92ms`).
13. `hetznercloud/cli` `v1.72.1` (`MIT`, Go): `version` (`hcloud 1.72.1`, `48/48`, `unresolved=0`, `18,416` SEH entries, `exit_code=0`, `323.83ms`).
14. `cilium/hubble` `v1.20.6` (`Apache-2.0`, Go): `version` (`hubble v1.20.6@HEAD-f88b0fe compiled with go1.27.4 on windows/amd64`, `48/48`, `unresolved=0`, `62,061` SEH entries, `exit_code=0`, `890.55ms`).
15. `fairwindsops/nova` `v3.13.1` (`Apache-2.0`, Go): `version` (`Version:3.13.1 Commit:fdb2690a14d41638f40eaf6f168207c6149347d9`, `48/48`, `unresolved=0`, `26,355` SEH entries, `exit_code=0`, `515.27ms`).
16. `charmbracelet/pop` `v0.5.0` (`MIT`, Go): `--version` (`pop version v0.5.0 (cc5a0a7)`, `48/48`, `unresolved=0`, `12,743` SEH entries, `exit_code=0`, `206.41ms`).
17. `horsicq/XOpcodeCalc` `0.05` (`MIT`, C++/Qt5 GUI): all OS imports resolved (`55/689`, remaining `634` are Qt5 DLLs; timed out at `12s` waiting for GUI event loop).
18. `horsicq/XMachOViewer` `0.04` (`MIT`, C++/Qt5 GUI): all OS imports resolved (`97/2,449`, remaining `2,352` are Qt5 DLLs; timed out at `12s` waiting for GUI event loop).

## New Win64 Exports Added (`crates/al-hle/src/win64_os_ext/human_cpp_batch43.rs`)

Implemented **24 documented Win64 exports** (pure Rust `std`, zero external crates, zero host filesystem, registry, or drive-format escapes, zero duplicates with earlier batches), wired into `classify_win64_os_symbol` and `lookup_win64_os_export` in `crates/al-hle/src/win64_os_ext/mod.rs`, plus **6 ordinal mappings** in `crates/al-hle/src/resolver.rs`:

- **`api-ms-win-crt-string-l1-1-0.dll` / `ucrtbase.dll` (2):**
  - `_wcslwr_s`: validates pointer/size and NUL termination, lowercases UTF-16 BMP characters in place (`EINVAL=22` on invalid input).
  - `wcsncat_s`: appends wide characters with `_TRUNCATE` (`STRUNCATE=80`) and overflow (`ERANGE=34`) handling.
- **`comctl32.dll` (2, ordinals `#2` and `#4`):**
  - `MenuHelp`: sandboxed headless status-bar menu help handler.
  - `GetEffectiveClientRect`: queries `GetClientRect` via `lookup_win64_os_export` and walks bounded `(flag, control_id)` pairs.
- **`gdi32.dll` (2):**
  - `GetLayout` / `SetLayout`: tracks per-DC layout flags in a bounded map (cap `512`), returning `GDI_ERROR` on null DC.
- **`kernel32.dll` / `kernelbase.dll` (6):**
  - `GetProfileStringW` / `WriteProfileStringW`: sandboxed in-memory `[section]/key` profile store (cap `512`, zero host `win.ini` access) with multi-string section/key enumeration and delete semantics.
  - `LocalSize`: delegates directly to `default_os_ext().godot_kernel32_batch6.global_size` for live heap allocation size lookup.
  - `LocalUnlock`: fixed-pointer semantics (`FALSE` with `ERROR_SUCCESS` for non-null handles, `ERROR_INVALID_HANDLE` for null).
  - `SetThreadLocale`: updates thread-local LCID (`ERROR_INVALID_PARAMETER` for `0`).
  - `VerLanguageNameW`: maps common Win32 LANGIDs to bounded UTF-16 language names.
- **`ole32.dll` / `combase.dll` (1):**
  - `CoLockObjectExternal`: validates non-null `pUnk` (`E_INVALIDARG`) and tracks external lock counts in a bounded map (cap `1024`).
- **`oleaut32.dll` (1 new export + 2 ordinal mappings):**
  - `VarDateFromStr` (ordinal `#94`): parses ISO `YYYY-MM-DD[ HH:MM[:SS]]` and US `M/D/YYYY` strings into OLE Automation `DATE` values with exact Gregorian leap-year validation (`DISP_E_TYPEMISMATCH` on invalid dates).
  - Ordinal `#185` maps to existing `oleaut32_com::hle_variant_time_to_system_time`.
- **`shell32.dll` (3, ordinals `#42` and `#66` plus named export):**
  - `IsLFNDriveW` (`#42`): returns `TRUE` for non-null sandboxed VFS paths.
  - `IsNetDrive` (`#66`): returns `0` (all sandboxed drives are local).
  - `SHFormatDrive`: sandboxed safety guard returning `SHFMT_CANCEL` (`0xFFFF_FFFD`), never formatting any drive.
- **`user32.dll` (7):**
  - `DefFrameProcW` / `DefMDIChildProcW`: forward cleanly to `user32.dll!DefWindowProcW`.
  - `DragObject`: returns `0` in headless/sandboxed mode.
  - `GetClassNameA`: delegates to `user32.dll!GetClassNameW` and transcodes to bounded ASCII/UTF-8 with NUL terminator.
  - `GetScrollPos`: delegates to `user32.dll!GetScrollInfo` with `SIF_POS`.
  - `SetWindowsHookW`: delegates to `user32.dll!SetWindowsHookExW` with bounded synthetic fallback handle.
  - `TranslateMDISysAccel`: returns `0` (not translated).

## Follow-Up Findings (Outside This Disjoint Scope)

1. **`microsoft/winfile` `v10.4.0.0` `HGLOBAL` resource handle dereference:** After resolving all 25 missing imports (`372/372`, `unresolved=0`, `hle_errors=0`), `Winfile.exe` faults with `EXCEPTION_ACCESS_VIOLATION` reading `0x00000000474C0001` (`HGLOBAL_HANDLE_BASE` in `crates/al-hle/src/win64_os_ext/kernel32_rsrc.rs:33`). Inspecting `LoadResource` / `LockResource` handling for `Winfile.exe` will unlock its next initialization stage.
2. **`horsicq/XOpcodeCalc` `0.05` & `XMachOViewer` `0.04` (`MIT`, C++/Qt5):** All OS imports resolve (`0` missing OS symbols); remaining unresolved symbols are Qt5 DLLs (`Qt5Core.dll`, `Qt5Gui.dll`, `Qt5Widgets.dll`, `Qt5Network.dll`). Both GUI apps timed out at `12s` on launch, while CLI companion `xapkdc.exe -v` exited `0` cleanly.

## Official Archives, Binaries, and Verified Output SHA-256 Hashes

All downloads and test artifacts lived strictly inside `/tmp/al_batch43/` in WSL and were deleted completely after verification (never committed).

| Archive / File | Bytes | SHA-256 | License |
| :--- | ---: | :--- | :--- |
| `msdfgen-1.13.1-win64.zip` | 885,386 | `f02241793bc15d3a0567046fea21c47c7c0d022ce2bbe4d3752da92f135a0371` | MIT |
| `msdf-atlas-gen-1.4-win64.zip` | 862,006 | `55ab2bef57b9c7bf305b610989fa8eeda812d85bc93e632b8c39ce05b6e64e9d` | MIT |
| `Winfile_v10.4.0.0.zip` | 2,861,875 | `5c7f9504fce89ceb2d127529e4157869bea7a5a0114fb400f49905e0203dd3ba` | MIT |
| `rgbds-win64.zip` | 1,039,316 | `3d7dda693251331fe851acc565fc7f24fb29a10877bf8d108b635cf34159b735` | MIT |
| `xopcodecalc_win64_portable_0.05.zip` | 9,102,832 | `e3365cf6c0878d8d89ec1081a86f3a7283a6d8ae1cb8d94635ea29830bf29b24` | MIT |
| `xmachoviewer_win64_portable_0.04.zip` | 16,939,538 | `edc42181660ded523d05db8a8134557af2994b67207d465f42790b9e659284ac` | MIT |
| `xapkdetector_win64_portable_0.03.zip` | 14,295,100 | `6467cb9cb76b730336552c23fe40846e83e18d0a1c25abcebfd01ea04216f458` | MIT |
| `pint-0.91.0-windows-amd64.tar.gz` | 10,465,682 | `d046497da3ac49c28d43c465bdc29449eec4f5d30fbeb6604cdc8399ad5a3bf8` | Apache-2.0 |
| `kompose-windows-amd64.exe.tar.gz` | 8,900,931 | `3ad8c29fb565c725c594500783051a0d347738347c57b3dcee334dd7c0b15001` | Apache-2.0 |
| `stripe_1.57.0_windows_x86_64.zip` | 12,095,152 | `53b6dec33c71fad6c7e436b82c0e4b44d74d4b520897f608ca13b7357049a905` | Apache-2.0 |
| `pscale_0.367.0_windows_amd64.zip` | 13,462,378 | `9a327499e334a1290d7084b37c988ec2f0d8f325794cf310ca8eb909baa0c89d` | Apache-2.0 |
| `doctl-2.20.0-windows-amd64.zip` | 25,947,994 | `4922dab3a8ca7b2d30f426f576b077a88df6d7f44e62945a21b2903ddfb3d35f` | Apache-2.0 |
| `hcloud-windows-amd64.zip` | 7,880,941 | `6d8ab5474134b73fff705bdca1dff0da1a3c900f0dd6d5184a90ac64cc5549a6` | MIT |
| `addlicense_v1.2.0_Windows_x86_64.zip` | 1,389,333 | `fe4f4a54daa4a750ffa7d1b0da471d077ac24f09d04d7c1f307e7b7950969d25` | Apache-2.0 |
| `hubble-windows-amd64.tar.gz` | 17,816,338 | `f51e2dbfd89dab4a68be666a7c95dcbb07ac82e2bf66b560a24fe1f7bd54a1c4` | Apache-2.0 |
| `polaris_10.2.9_windows_amd64.tar.gz` | 16,823,018 | `0e2cf58b19368613d6dcb87a6fc888672636830629e6fec065f62bcfc62559c3` | Apache-2.0 |
| `nova_3.13.1_windows_amd64.tar.gz` | 11,169,424 | `bc471831740e61976ad6017acd394b801181bd6f64158472e37d6d74181c2f60` | Apache-2.0 |
| `pop_0.5.0_Windows_x86_64.zip` | 5,465,224 | `5ef4ac43bb8b0ef256500dbce2d62ed79094742ec1d772a8d1f569c06b2e488e` | MIT |

### Key Extracted Binaries and Verified Functional Outputs

- `bin/msdfgen/msdfgen/msdfgen.exe` (`1,801,728` B): `96d182114a36241eab32e01034b3c5a74b24650bfbeba9e06eb142a08f683fa2`
- `bin/msdf-atlas-gen/msdf-atlas-gen/msdf-atlas-gen.exe` (`1,799,680` B): `92ea31177dcc375b350436b64f704b17c87c67ba4578d1b235c0cf7df0ea1510`
- `bin/winfile/Winfile_v10.4.0.0/x64/Winfile.exe` (`971,848` B): `d23fc52d2259221a84d0475ce5e750f8824681d5e3e40e60f9184a95b32e483e`
- `bin/rgbds/rgbasm.exe` (`690,688` B): `cd5f3add243b334b8c1732732d57061f4d96de9942cec15104a8543755b00cfa`
- `bin/rgbds/rgbfix.exe` (`312,320` B): `0264b5b1e404955352ff8c27581a985bdb6acec45fb4bd713260e580052cdfe9`
- `bin/rgbds/rgbgfx.exe` (`617,984` B): `1745221134691463ff84eb468f45d694e1d485966c7570ac366cf0c4453e9fa3`
- `bin/rgbds/rgblink.exe` (`461,824` B): `2f9f144daa0ed2fbf4856d68991f0f9e4848c020769819e05d5768bd9a141350`
- `bin/xapkdetector/xapkdc.exe` (`7,902,208` B): `5f0f7ed7db2a7a9cf34c7aecabe050c89da5c9a6cc53c54fa94cdc7f1e470c0a`
- `bin/xopcodecalc/xocalc.exe` (`404,480` B): `40ebaf485c559c4ff8397639517efebd19f04738c3f75ca31ea4ba562830577d`
- `bin/xmachoviewer/xmachoviewer.exe` (`11,008,512` B): `f5f58219f654d6e811a221bebfdc6bb1e1a5d8d65b33bc3776819c0b8d01aee3`
- `bin/pint/pint-windows-amd64.exe` (`30,890,496` B): `87f9162c3eb5a4a7b88772897065ad4e48a065aa3a9db97fa0ac100598255725`
- `bin/kompose/kompose-windows-amd64.exe` (`26,142,208` B): `663ae6648256b0f58120ed5a2b810c6739a2b068e68d813b2a7fbc82341a7730`
- `bin/stripe/stripe.exe` (`34,862,080` B): `dca96b8885298468f6f6c75513a7e5d59fef01856d70d43fe4ce0b376621bd19`
- `bin/pscale/pscale.exe` (`39,493,120` B): `b27939bf1d9051d5cde4e270dd28256a8ecf6d5ebb408b24100ca55bd711e1a3`
- `bin/doctl/doctl.exe` (`56,492,032` B): `d524d652845b5be0d4a0b3bf49f2ea39105cc2b196e4b72ed9e16cec7869819f`
- `bin/hcloud/hcloud.exe` (`20,691,968` B): `84417447558574acc1a15893123b9cb501b467e878e546bce18cd625cbb2554f`
- `bin/addlicense/addlicense.exe` (`3,279,872` B): `065596e72687004f91907fc2f004a23874bcd73e04d59a2ec99e86d59d85e134`
- `bin/hubble/hubble.exe` (`59,124,736` B): `9a3f2e9f2398f035b0ce30674d5fb109dcc1146a9900bc6eb037762fb0bc42d9`
- `bin/polaris/polaris.exe` (`55,520,768` B): `d69a43ed39885b6afeb8b4ab11ae623b2706d7fb2c09772eed8a27ca4058b78f`
- `bin/nova/nova.exe` (`33,042,432` B): `d6cc9aaa5c0565a26b3f9bcf355695fd627e372f65adb9b6a9dfe4f895f32fd3`
- `bin/pop/pop_0.5.0_Windows_x86_64/pop.exe` (`14,686,208` B): `a8ff6c6435e965531f3642a45e2380793e4ea570c5f83cc4884f150285b10506`
- `rgbds/hello.asm` (`183` B): `e95e439a45b118308e3125aa72fec66737d49cdbec204018fe13ba41e6be7152`
- `rgbds/hello.o` (`293` B, `RGB9` magic `524742390d000000`): `b2f9276047f107094180b246232f60e1d32e97d241bbca9068a8a71811c9b1f3`
- `rgbds/hello.bin` (`32,768` B): `0a0c628ddf2b4e7a19ff15c1d10a5a043fcd06a7cb9d86b3b94dd43b13b5c255`
- `msdfgen/msdfgen/quad_msdf.png` (`211` B, PNG magic `89504e470d0a1a0a`): `ddf641e106079ba69bb89162496eb561277511a29c30199205d231c7938142ab`
- `msdfgen/msdfgen/quad_sdf.png` (`128` B, PNG magic `89504e470d0a1a0a`): `799bbbc441c2fca2101b26188622d72285ee01a9b1c52572fb10950026dd17d7`
- `addlicense/sample.go` (`1,138` B, after MIT header insert): `12ff011d8661353d52914c6419c052d90af00f39b0c426a3aa958860c1af033a`
- `kompose/k8s_out/web-deployment.yaml` (`775` B): `54a214cf700f6db0d5e13d2c89d7955d530454ece5dbdd675dfdcbcdfebeb767`
- `kompose/k8s_out/web-service.yaml` (`368` B): `b399a88f065eb613321bdb10761335204f6c55ba5980a93128299cba94d13c47`
- `pint/rules.yml` (`140` B): `3ac8d71e7f54389d9b07f1ca4cd6c271bb966a8b07f612920d55e335c1e4e706`
- `polaris/deploy.yaml` (`258` B): `0fa5314caf59b0e06ed7e6e5f6dc6e0540565f944005618cc8db1a44db447e3b`

## Verification

- WSL (`/home/androtim/al-cache/target-slot2-wsl`):
  - `cargo fmt --all -- --check`: passed (`0` diffs).
  - `cargo clippy -p al-hle -p al-runtime --all-targets -j 3 -- -D warnings`: passed (`0` warnings; `1m 01s`).
  - `cargo test -p al-hle --lib -j 3 -- human_cpp_batch43`: passed (`3 passed; 0 failed; 0 ignored; 0.00s`).
  - `cargo test -p al-runtime --lib pre_emit_hle_catalog_has_no_duplicates -j 3 -- --test-threads=1`: passed (`1 passed; 0 failed; 0 ignored; 0.00s`).
- Windows (`C:\AnotherLayer-cache\target-slot2`, toolchain `1.98.1-x86_64-pc-windows-gnu`):
  - `cargo run -p xtask -j 3 -- policy`: `PASS` (`2142` files scanned).
  - `cargo run -p xtask -j 3 -- devlog-check`: `PASS` (`48` progress/trace files validated).
- Cleanup:
  - `/tmp/al_batch43` removed inside WSL and verified absent (`CLEANUP_OK`).
