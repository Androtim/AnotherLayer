# Entry #967: Generic `"ALR2"` (AnotherLayer RDNA2) Shader Bytecode Support

**Date:** 2027-01-01
**Branch:** `feat/entry967-alr2-rdna2-bytecode`
**Milestone:** Generic AMD RDNA2 Shader ISA Lowering in D3D12 COM PSO Creation (`ALR2` -> SPIR-V 1.5 -> `VkPipeline`)

## Summary

1. **Generic `"ALR2"` Shader Bytecode Container v1 (`crates/al-hle/src/d3d12_com.rs`):**
   - Documented and implemented the 36-byte little-endian `"ALR2"` container header accepted in `D3D12_SHADER_BYTECODE` alongside DXBC, DXIL, and raw SPIR-V (`0x0723_0203`):
     - `0..4`: `magic` (`b"ALR2"`, `0x3252_4C41` LE)
     - `4..8`: `version` (`u32 = 1`)
     - `8..12`: `stage` (`u32`: `0=VS`, `1=PS`, `2=CS`, `3=GS`, `4=HS`, `5=DS`, `6=MS`, `7=AS`)
     - `12..16`: `wave_mode` (`u32`: `0=auto`, `32=Wave32`, `64=Wave64`)
     - `16..20`: `wg_x` (`u32`, `0` treated as `1`, used for CS/MS/AS)
     - `20..24`: `wg_y` (`u32`, `0` treated as `1`, used for CS/MS/AS)
     - `24..28`: `wg_z` (`u32`, `0` treated as `1`, used for CS/MS/AS)
     - `28..32`: `flags` (`u32`, reserved, must be `0` in v1)
     - `32..36`: `rdna2_byte_len` (`u32`, non-zero multiple of 4, `36 + rdna2_byte_len <= total <= 16 MiB`)
     - `36..36+N`: raw little-endian AMD RDNA2 (GFX10.3) ISA DWORDs (trailing alignment padding after the last `s_endpgm` is trimmed cleanly).
   - Strict validation rejects truncated headers, unsupported versions, out-of-range stages, invalid wave modes, non-zero reserved flags, zero or unaligned payload lengths, truncated payloads, oversized blobs (`> 16 MiB`), and invalid RDNA2 instruction streams with `E_INVALIDARG` without panicking.

2. **Full PSO Integration, Root Signature Binding Wiring, and Two-Level Caching (`crates/al-hle/src/d3d12_com.rs`):**
   - Updated `decode_shader_bytecode_or_dxbc` to route `"ALR2"` blobs through `al_shader::compile_rdna2_to_spirv` and wired all three PSO creation entrypoints (`CreateGraphicsPipelineState`, `CreateComputePipelineState`, and `ID3D12Device2::CreatePipelineState`) to propagate `E_INVALIDARG` cleanly on malformed `"ALR2"` containers.
   - Mapped `st.parsed_root_sigs` parameters and static samplers into `al_shader::BindingDesc` and `DxbcSpirvBinding` slots so RDNA2 descriptor registers align with the D3D12 root signature binding layout.
   - Wired both a bounded SHA-256 in-memory cache (`BridgeState::alr2_mem_cache`) and `al-hle`'s `LocalShaderCache` (`ALSC v2` disk cache via `LocalShaderCache::load_or_compile`), tracked by `D3D12ComStats::{alr2_shaders_lowered, alr2_cache_hits, alr2_cache_misses}`.

3. **Unit Tests (`crates/al-hle/src/d3d12_com_alr2_tests.rs`):**
   - Verifies all malformed `"ALR2"` cases return `E_INVALIDARG` cleanly without panicking.
   - Verifies real AMD RDNA2 CS, VS, and PS `"ALR2"` round-trips to validated SPIR-V 1.5, trailing padding cleanup after `s_endpgm`, in-memory cache hits, and cross-bridge `ALSC v2` disk cache hits.
   - Verifies `CreateComputePipelineState`, `CreateGraphicsPipelineState`, and `ID3D12Device2::CreatePipelineState` stream creation with root-signature binding propagation and zero COM object leaks.

## Verification

- **Windows (`C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle --lib alr2 -j 3`: PASS.
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -p al-hle --lib d3d12_com -j 3`: PASS.
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-shader --lib -j 3`: PASS.
  - `cargo test -p al-hle --lib -j 3`: PASS.
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
