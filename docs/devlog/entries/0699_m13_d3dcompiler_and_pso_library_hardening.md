# Entry #699: M13 Hardening for D3DCompiler COM and PSO Library Serialization

## Summary

Audited and hardened the built-from-scratch `d3dcompiler_47.dll` HLE entrypoint layer (`crates/al-hle/src/d3dcompiler.rs`), standalone Win64 ABI DXBC/reflection COM layer (`crates/al-hle/src/d3dcompiler_com.rs`), and binary PSO cache/library codec (`crates/al-hle/src/pso_library.rs`) for M13 and M15 Windows desktop and interactive application compatibility.

### `D3DCompiler` HLE (`crates/al-hle/src/d3dcompiler.rs`)

- **Strict source-length and C-string termination checks:**
  - Updated `read_c_string` to return `None` when no NUL terminator is found within `max_bytes`, matching `read_wide_cstr` and preventing silent truncation of oversized `pEntrypoint` or `pTarget` identifiers.
  - Updated `read_hlsl_source` to return `Result<String, i32>` and reject `src_data_size > MAX_HLSL_SOURCE_BYTES` (`16 MiB`) with `E_OUTOFMEMORY` and a populated error `ID3DBlob` instead of silently clamping and reading past the caller's intent.
- **Recursive `#include` expansion budget:**
  - Enforced `MAX_HLSL_SOURCE_BYTES` against the accumulated output size in `expand_hlsl_includes` so nested include fan-out cannot exhaust host memory even when each individual file is below the limit.
- **Note on `D3DDisassemble` and `hle_d3d_reflect`:**
  - `d3dcompiler.rs::hle_d3d_reflect` remains the minimal `E_NOTIMPL` stub, while `d3dcompiler_com.rs` exports the full standalone `D3DReflect`, `D3DCreateBlob`, `D3DGetBlobPart`, signature helpers, and `D3DStripShader` implementations. No `D3DDisassemble` export is present in either module.
- **New unit and fuzz tests:**
  - `d3d_compile_rejects_null_and_oversized_inputs_without_leaking_blobs`: verifies `E_INVALIDARG` / `E_OUTOFMEMORY` returns, nulled output pointers, populated error blobs, unterminated entrypoint rejection, and zero leaked COM objects across `hle_d3d_compile` and `hle_d3d_create_blob`.
  - `d3d_compile_malformed_hlsl_fuzz_1000_no_panics_no_leaks`: deterministic 1,000-iteration malformed HLSL/target fuzz harness asserting zero panics and `live_com_objects == 0`.

### `D3DCompiler` COM & DXBC Reflection (`crates/al-hle/src/d3dcompiler_com.rs`)

- **Refcount overflow/underflow safety:**
  - Added `saturating_add_ref` using a `compare_exchange_weak` loop capped at `u32::MAX` for both `D3dBlobComObject` and `ShaderReflectionComObject` (`QueryInterface` and `AddRef`).
  - Guarded `blob_release_impl` and `reflect_release_impl` with `compare_exchange_weak` so a zero refcount never wraps to `u32::MAX`.
- **DXBC reflection bounds hardening:**
  - In `parse_rdef_chunk`, tightened the minimum `rb_offset` check for `RD11` extended SM5.1 headers from `28` to `60` bytes so resource binding descriptors cannot overlap the 60-byte `RD11` header.
  - In `parse_sm5_metrics`, replaced unchecked `pc * 4`, `(pc + 1) * 4`, and `pc + inst_len` arithmetic with `checked_mul` and `checked_add`, preventing integer overflow on crafted extended customdata (`0x6B`) instructions with `inst_len = u32::MAX`.
- **New unit and fuzz tests:**
  - `dxbc_reflection_rejects_sm5_customdata_overflow_and_rd11_header_overlap`: verifies `E_INVALIDARG` rejection for overflowing SM5 customdata lengths and `RD11` resource-binding header overlaps.
  - `dxbc_malformed_container_fuzz_1000_no_panics_no_leaks`: deterministic 1,000-iteration malformed/truncated/mutated DXBC container fuzz harness exercising `parse_dxbc_view`, `verify_dxbc_md5`, `get_dxbc_blob_part_bytes`, `strip_dxbc_shader_bytes`, `D3DGetBlobPart`, `D3DStripShader`, and `D3DReflect` (both D3D12 and D3D11 interfaces), asserting zero panics and releasing every `S_OK` COM object to refcount `0`.

### Pipeline State Object Library (`crates/al-hle/src/pso_library.rs`)

- **Render-target count bounds validation:**
  - Validated `num_rts <= 8` (`D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT`) inside `decode_payload_body`, rejecting out-of-range values with `HRESULT_INVALIDARG` (`E_INVALIDARG`).
- **Duplicate pipeline name conflict rejection:**
  - Updated `decode_pipeline_library` to check `map.contains_key(&name)` before insertion and return `Err(HRESULT_INVALIDARG)` on duplicate names inside an `ALPL` archive instead of silently overwriting the earlier entry.
- **Note on COM wrapper methods:**
  - `StorePipeline`, `LoadGraphicsPipeline`, `LoadComputePipeline`, `GetSerializedSize`, and `Serialize` reside in `crates/al-hle/src/d3d12_com.rs` (outside this entry's file scope) and delegate serialization/deserialization to `pso_library.rs`.
- **New unit and fuzz tests:**
  - `pipeline_library_rejects_corrupt_header_checksum_duplicates_and_bad_num_rts`: verifies `HRESULT_INVALIDARG` for corrupt magic, corrupt version, corrupt SHA-256 trailer, duplicate pipeline names in `ALPL`, `num_rts > 8`, entry-count overflow (`u32::MAX`), and trailing garbage bytes (with recomputed SHA-256 where needed to reach each parser check).
  - `pso_library_malformed_blob_fuzz_1000_no_panics`: deterministic 1,000-iteration malformed `ALPB` / `ALPL` fuzz harness covering mutated blobs, truncated slices, valid-checksum random bodies, and pure random bytes, asserting zero panics.

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-cpu-slot1`):**
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 code warnings; only filesystem hard-linking notices).
- **WSL (`CARGO_TARGET_DIR=/mnt/d/AnotherLayer-cache/target-wsl-slot3`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-hle --tests -j 2 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-hle --lib d3dcompiler -- --nocapture`: 19 passed, 0 failed (0.94s).
  - `cargo test -p al-hle --lib pso_library -- --nocapture`: 4 passed, 0 failed (0.04s).
  - `cargo test -p al-hle --lib -q`: 1148 passed, 0 failed, 1 ignored (11.98s).
- **Policy and devlog checks:**
  - `cargo run -p xtask -- policy`: PASS (1322 files scanned).
  - `cargo run -p xtask -- devlog-check`: PASS (48 progress/trace files validated).
