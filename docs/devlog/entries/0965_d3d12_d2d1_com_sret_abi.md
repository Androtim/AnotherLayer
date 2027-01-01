# Entry #965: Dual-ABI Win64 COM `sret` Argument Normalization (D3D12 & D2D1)

**Date:** 2027-01-01
**Branch:** `fix/entry965-d3d12-com-sret-abi`
**Milestone:** Core Win64 COM ABI Hardening (Support both MSVC C++ `(this, out)` and C-interface / Clang / MinGW `(out, this)` struct-return register order)

## Summary

1. **Root Cause (Win64 COM Struct-Return `sret` Register Order Mismatch):**
   - On x86-64 Windows, COM methods that return a struct by value use a hidden output pointer (`sret`) and return that output pointer in `RAX`.
   - MSVC C++ member-function ABI passes `(RCX = this, RDX = sret out)`, whereas C-interface COM (`CINTERFACE` `lpVtbl`), MinGW/GCC, and Clang Win64 pass `(RCX = sret out, RDX = this)`. All remaining parameters (`R8`, `R9`, and stack arguments) occupy identical slots in both ABIs.
   - Previously, `crates/al-hle/src/d3d12_com.rs` and `crates/al-hle/src/d2d1_com.rs` assumed `(RCX = this, RDX = out)` unconditionally. When a caller using the `(RCX = out, RDX = this)` convention invoked a struct-returning COM method such as `ID3D12Device::GetCustomHeapProperties`, the handler wrote the returned struct directly into `RDX` (`this`), overwriting the COM object's `lp_vtbl` pointer at offset `0` and causing `0xC0000005` (`STATUS_ACCESS_VIOLATION`) on the very next COM call against that object.

2. **Safe Registry-Backed `sret` Normalization (`crates/al-hle/src/d3d12_com.rs`, `crates/al-hle/src/d2d1_com.rs`):**
   - Added `normalize_com_sret_args<T>(arg0, arg1)` in `crates/al-hle/src/d3d12_com.rs` and `normalize_d2d1_sret_args<T>(arg0, arg1)` in `crates/al-hle/src/d2d1_com.rs`.
   - Each helper checks live COM object registry membership (`valid_obj` / `valid_d2d1_obj`) without dereferencing unvalidated arbitrary pointers: if `arg0` is not a live COM object and `arg1` is a live COM object, it swaps them to `(this = arg1, out = arg0)`. Otherwise it keeps `(this = arg0, out = arg1)`. In both cases, `out` is returned in `RAX`.
   - Applied normalization consistently across all 11 struct-returning D3D12 COM methods (`ID3D12Device::GetResourceAllocationInfo`, `GetCustomHeapProperties`, `GetResourceAllocationInfo1`, `GetAdapterLuid`, `ID3D12Device8::GetResourceAllocationInfo2`, `ID3D12Heap::GetDesc`, `ID3D12CommandQueue::GetDesc`, `ID3D12DescriptorHeap::GetDesc`, `GetCPUDescriptorHandleForHeapStart`, `GetGPUDescriptorHandleForHeapStart`, `ID3D12Resource::GetDesc`) and all 12 struct-returning D2D1 COM methods (`ID2D1SolidColorBrush::GetColor`, `ID2D1LinearGradientBrush::GetStartPoint`/`GetEndPoint`, `ID2D1RadialGradientBrush::GetCenter`/`GetGradientOriginOffset`, `ID2D1Layer::GetSize`, `ID2D1Bitmap::GetSize`/`GetPixelSize`/`GetPixelFormat`, `ID2D1RenderTarget::GetPixelFormat`/`GetSize`/`GetPixelSize`), plus consistent `is_valid_mut_ptr` guards on output buffers.

3. **Regression Coverage (`crates/al-hle/src/d3d12_com_extra_tests.rs`, `crates/al-hle/src/d2d1_com.rs`):**
   - Added `d3d12_sret_methods_support_both_msvc_and_cinterface_abis`, invoking all 11 D3D12 struct-returning COM methods directly through their real `lp_vtbl` slots in both `(this, out, ...)` and `(out, this, ...)` `extern "win64"` register orders (including consecutive `GetCustomHeapProperties` calls for `DEFAULT`, `UPLOAD`, and `READBACK` on the same `ID3D12Device*`), verifying that `lp_vtbl` is never overwritten, `out` receives the exact spec-valid struct bytes, and `RAX` equals `out`.
   - Added `d2d1_sret_methods_support_both_msvc_and_cinterface_abis` verifying both register orders on D2D1 brush and render-target `sret` getters with intact `lp_vtbl`.

## Verification

- **Windows (`C:\AnotherLayer-cache\target-slot1`, `cargo +1.98.1-x86_64-pc-windows-gnu`, `-j 3`):**
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -j 3 -p al-hle --lib sret`: PASS (2/2).
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -j 3 -p al-hle --lib d3d12_com`: PASS (53/53).
  - `cargo +1.98.1-x86_64-pc-windows-gnu test -j 3 -p al-hle --lib d2d1_com`: PASS (22/22).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy --workspace --all-targets -j 3 -- -D warnings`: PASS.
  - `cargo test -p al-hle --lib -j 3`: PASS.
  - `cargo run -p xtask -j 3 -- policy`: PASS.
  - `cargo run -p xtask -j 3 -- devlog-check`: PASS.
- **`Cargo.lock` external crates:** 0 external crates (workspace members only).
