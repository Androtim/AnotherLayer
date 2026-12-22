# 0635: M13 Direct3D 11 Deferred Context & Dynamic Map/Unmap Streaming Verification

- **Date:** 2026-12-23
- **Milestone:** M13 (Direct3D 11 compatibility and rendering correctness)
- **Status:** Verified (no Rust changes needed)

## What Was Checked

We audited the Direct3D 11 deferred context and dynamic buffer streaming paths in `crates/al-hle/src/d3d11_com.rs` (`CreateDeferredContext`, `FinishCommandList`, `ExecuteCommandList`, `Map`/`Unmap` with `D3D11_MAP_WRITE_DISCARD` and `D3D11_MAP_WRITE_NO_OVERWRITE`, and `CopySubresourceRegion`).

To exercise these paths end to end on real Vulkan execution, we built a standalone Win64 C++17 Direct3D 11 test app (`m13_d3d11_deferred_ctx_app.exe`, compiled with Zig `0.15.2` targeting `x86_64-windows-gnu`) stored under `/mnt/d/AnotherLayer-cache/wsl-test-apps/w93_635/`. The app uses `D3DCompile` via `d3dcompiler_47.dll` and checks every pixel through a `D3D11_USAGE_STAGING` readback texture (`CopySubresourceRegion` + `Map(D3D11_MAP_READ)`).

## Test Coverage and Results

Running `m13_d3d11_deferred_ctx_app.exe` under `al-run` on `llvmpipe (LLVM 21.1.8, 256 bits) (1.4.335)` exited with `exit_code=0`, `hle_calls=133`, `hle_errors=0`, `rows_lost=0`, `live_com_leaked=0`, and `wall=1162.29ms`.

1. **Deferred context clear, non-indexed draw, and indexed draw:**
   - Recorded `ClearRenderTargetView` (dark blue `0,0,128`), a non-indexed red quad (top-left), and an indexed `R16_UINT` green quad (top-right) onto a deferred context (`GetType() == 1`).
   - Called `FinishCommandList(FALSE, &cmd1)` and replayed on the immediate context with `ExecuteCommandList(cmd1, FALSE)`.
   - Pixel readback matched exactly: top-left `(255,0,0,255)`, top-right `(0,255,0,255)`, bottom-left and bottom-right `(0,0,128,255)`.
2. **Immediate context dynamic vertex and constant buffer streaming:**
   - Created `D3D11_USAGE_DYNAMIC` + `D3D11_CPU_ACCESS_WRITE` vertex and constant buffers.
   - Issued four draws in one frame using `Map(WRITE_DISCARD)` for the first vertex quad, `Map(WRITE_NO_OVERWRITE)` for the next three non-overlapping vertex quads, and consecutive `Map(WRITE_DISCARD)` updates on the constant buffer between draws.
   - All four quadrants matched exactly: red `(255,0,0,255)`, green `(0,255,0,255)`, blue `(0,0,255,255)`, yellow `(255,255,0,255)`.
3. **Deferred context dynamic vertex and constant buffer streaming in one command list:**
   - Recorded the same four-quadrant `WRITE_DISCARD` + `WRITE_NO_OVERWRITE` vertex buffer and `WRITE_DISCARD` constant buffer sequence into a single command list (`cmd2`).
   - After `FinishCommandList(FALSE, &cmd2)` and `ExecuteCommandList(cmd2, FALSE)`, all four quadrants matched exactly: cyan `(0,255,255,255)`, magenta `(255,0,255,255)`, orange `(255,128,0,255)`, white `(255,255,255,255)`.
4. **Command list replay and COM cleanup:**
   - Cleared the render target to black and executed `cmd2` a second time with `restore_context_state = TRUE`. All four quadrants matched again, confirming scratch upload ID remapping across replays.
   - Released all 15 COM interfaces (`cmd1`, `cmd2`, `deferred`, buffers, views, textures, shaders, input layout, immediate context, and device). Every interface reached reference count `0` (`live_com_leaked=0`).

## Notes

- All four rendered frames were converted to PNGs and visually inspected (`01_deferred_ctx_basic.png`, `02_imm_dynamic_stream.png`, `03_deferred_dynamic_stream.png`, `04_deferred_replay.png`). Each quadrant edge and solid fill matched expectations.
- `crates/al-hle/src/dxgi_com.rs` is not present in this repository layout.
- No defects or missing COM methods were found in `crates/al-hle/src/d3d11_com.rs`, so no Rust source files were modified.

## Verification

- Test harness: `bash /mnt/d/AnotherLayer-cache/wsl-test-apps/w93_635/build_and_run_635.sh` (`BUILD_RC=0`, `RUN_RC=0`, `SUMMARY: failures=0 live_com_leaked=0`).
- Repo checks run in WSL with `CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot2`:
  - `cargo fmt --all -- --check`
  - `cargo run -p xtask -- policy`
  - `cargo run -p xtask -- devlog-check`
