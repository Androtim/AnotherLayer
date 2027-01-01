# Entry #863: M13/M15 Deep Security, Memory & ABI Hardening & 4x 1,000-Case Fuzz Harnesses for `al-loader` and `al-hle`

**Date:** 2027-01-01
**Branch:** `entry863-m13-m15-loader-hle-deep-hardening-fuzz`
**Milestone:** M13 / M15 (deep defensive hardening across `al-loader` and `al-hle` GUI/Win32/DXGI/Registry/Shell surfaces, backed by targeted regression tests and 4x 1,000-case deterministic fuzz harnesses)

## Summary

Audited and hardened 7 modules across `al-loader` and `al-hle` covering surfaces not previously addressed by Entries #848, #849, #850, and #854:

1. **`crates/al-loader/src/load_config.rs` (1 bug fixed):**
   - Added 64-bit VA end-address overflow validation (`va.checked_add(byte_span)`) in `validate_load_config_table` so crafted `IMAGE_LOAD_CONFIG_DIRECTORY64` handler/GuardCF tables near `u64::MAX` cannot wrap around 64-bit address space.

2. **`crates/al-loader/src/tls.rs` (1 bug fixed):**
   - Added fallible `StaticTlsPlan::try_materialize_thread_slot` enforcing the 64 MiB `MAX_TLS_TOTAL_SLOT_BYTES` safety cap and fallible zeroed allocation (`try_alloc_zeroed`), and routed `materialize_thread_slot` through it so untrusted or synthetic plans with huge `size_of_zero_fill` never trigger OOM panics.

3. **`crates/al-hle/src/win64_os_ext/gdi_framebuffer.rs` (4 bugs fixed):**
   - Fixed signed `i32` overflow panics and multi-billion-iteration off-screen DoS loops in `blit_xrgb_clipped_to_hdc`, `blit_hdc_to_hdc`, `blit_hdc_to_hdc_scaled`, and `blit_packed32_to_hdc` by computing exact clipped destination/source intersection bounds in `i64` before iterating.

4. **`crates/al-hle/src/win64_os_ext/gdi_raster.rs` (4 bugs fixed):**
   - Fixed `i32` subtraction/abs/multiply overflow panics in `draw_line` by performing Bresenham stepping in `i64`.
   - Fixed `i32` overflow and unbounded loop hangs in `draw_focus_rect` by clamping iteration ranges to `[0, 4096)` and computing dash parity in `i64`.
   - Hardened `draw_hline`, `draw_vline`, `draw_rect_outline`, `draw_edge`, `draw_frame_control`, `draw_text_at`, and `draw_text_in_rect` with `i64` extent math and checked/saturating coordinate arithmetic so extreme `i32::MIN` / `i32::MAX` bounds never panic.

5. **`crates/al-hle/src/win64_os_ext/gdiplus_vec.rs` (5 bugs fixed):**
   - Eliminated `i32` overflow panics on large or non-finite floating-point bounds (`bounds.x + bounds.width` / `pad`) in `fill_path_aa`, `stroke_path_aa`, `add_scan_coverage`, and `PathData::bounds`.
   - Added upper bounds on `hle_gdip_add_path_beziers` (`MAX_GDIPLUS_PATH_POINTS = 4096`), total points per `PathData` (`MAX_GDIPLUS_TOTAL_PATH_POINTS = 65_536`), `hle_gdip_save_graphics` state stack depth (`MAX_GDIPLUS_STATE_STACK = 256`), and per-kind object registry growth (`MAX_GDIPLUS_OBJECTS_PER_KIND = 8192`).
   - Rejected non-finite (`NaN`/`Inf`) parameters in `hle_gdip_create_matrix2`, `hle_gdip_create_pen1`/`2`, `hle_gdip_set_pen_width`, and `hle_gdip_create_font`, clamping pen widths and font em sizes to safe upper bounds.

6. **`crates/al-hle/src/win64_os_ext/advapi32.rs` (4 bugs fixed):**
   - Added safety caps to `Advapi32State` (`MAX_REG_OPEN_HANDLES = 4096`, `MAX_REG_KEY_DEPTH = 64` preventing recursive `Drop` stack overflow on deeply nested subkeys, `MAX_REG_SUBKEYS_PER_NODE = 4096`, `MAX_REG_VALUES_PER_NODE = 4096`, `MAX_REG_VALUE_BYTES = 1 MiB`, and `MAX_CRYPT_PROVIDERS = 4096`).
   - Fixed unchecked low guest pointer dereferences (`< 0x10000`) on `lp_class`/`lpcch_class` in `hle_reg_enum_key_ex_w`, `lp_data`/`lpcb_data`/`lp_type` in `hle_reg_enum_value_w`, and `pcb_data` (plus unbounded zero-fill length) on the `RRF_ZEROONFAILURE` error path of `reg_get_value_common`.
   - Enforced `MAX_REG_VALUE_BYTES` before calling `std::slice::from_raw_parts` in `hle_reg_set_value_ex_w` and `hle_reg_set_value_ex_a`.

7. **`crates/al-hle/src/win64_os_ext/shell32.rs` & `crates/al-hle/src/d3d12_com_dxgi.rs` (4 bugs fixed):**
   - Added `MAX_ARGV_ALLOCS = 4096` and checked allocation byte-size arithmetic in `ShellSandboxState::command_line_to_argv_w`, and replaced unaligned raw pointer dereferences in `hle_path_remove_file_spec_w` and `hle_path_find_extension_w` with `ptr::read_unaligned` / `ptr::write_unaligned`.
   - Enforced `buffer_count <= DXGI_MAX_SWAP_CHAIN_BUFFERS` (16) in `create_swapchain_common` (matching `dxgi_swapchain_resize_buffers_impl`) and switched COM output pointer writes in `create_swapchain_common` and `dxgi_swapchain_get_buffer_impl` to `ptr::write_unaligned`.

## New Regression & 4x 1,000-Case Fuzz Suite

Added 10 integration tests (6 targeted regression tests + 4x 1,000-case deterministic fuzz harnesses, 4,000+ adversarial cases with zero panics and < 5s runtime) across two test binaries:

- `crates/al-loader/tests/entry863_loader_hardening_fuzz.rs`:
  - `entry863_load_config_table_va_overflow_rejected`
  - `entry863_tls_try_materialize_slot_rejects_oversized_zero_fill`
  - `fuzz_1000_pe64_delay_load_config_debug_export_reloc_security_tls` (1,000 cases)
  - `fuzz_1000_resource_decoders_dialog_menu_bitmap_icon_version_manifest_accel` (1,000 cases)
- `crates/al-hle/tests/entry863_hle_win32_dxgi_hardening_fuzz.rs`:
  - `entry863_gdi_framebuffer_and_raster_extreme_coords_no_overflow_or_hang`
  - `entry863_gdiplus_nan_inf_bounds_bezier_count_and_stack_cap`
  - `entry863_advapi32_registry_depth_value_size_and_low_ptr_guards`
  - `entry863_dxgi_swapchain_excessive_buffer_count_rejected`
  - `fuzz_1000_gdi_framebuffer_raster_and_gdiplus_vector` (1,000 cases)
  - `fuzz_1000_advapi32_shell32_window_and_dxgi_abi` (1,000 cases)

## Verification

- **Windows (`1.98.1-x86_64-pc-windows-gnu`, `C:\AnotherLayer-cache\target-slot1`, `-j 3`):**
  - `cargo clippy -p al-loader -p al-hle --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-loader --test entry863_loader_hardening_fuzz -j 3 -- --nocapture`: PASS (4/4, 0.01s).
  - `cargo test -p al-hle --test entry863_hle_win32_dxgi_hardening_fuzz -j 3 -- --nocapture`: PASS (6/6, 2.83s).
- **WSL Linux (`/home/androtim/al-cache/target-slot1-wsl`, `-j 3`):**
  - `cargo fmt --all -- --check`: PASS.
  - `cargo clippy -p al-loader -p al-hle --all-targets -j 3 -- -D warnings`: PASS (0 warnings).
  - `cargo test -p al-loader -j 3`: PASS (72 unit + all integration tests passed, 0 failed).
  - `cargo test -p al-hle --test entry863_hle_win32_dxgi_hardening_fuzz -j 3 -- --nocapture`: PASS (6/6, 4.39s).
  - `cargo test -p al-hle --lib -j 3 -- gdi_framebuffer:: gdi_raster:: gdiplus_vec:: advapi32:: shell32:: d3d12_com_tests::d3d12_com_full_vtable_lifecycle`: PASS (20/20, 0.06s).
- **Repository policy & devlog checks:**
  - `C:\AnotherLayer\target\debug\xtask.exe policy`: PASS.
  - `C:\AnotherLayer\target\debug\xtask.exe devlog-check`: PASS.
