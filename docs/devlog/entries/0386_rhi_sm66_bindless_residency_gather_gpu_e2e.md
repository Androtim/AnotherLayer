# Entry 0386: Live RTX 4060 Ti + WSL Lavapipe GPU E2E Verification for SM 6.6 Bindless Heaps, Residency Feedback, and Gather/GatherCmp

## Summary
- Verified Entry #383 pure-Rust HLSL Shader Model 6.6 `ResourceDescriptorHeap[]` / `SamplerDescriptorHeap[]` (with `NonUniformResourceIndex`), `CheckAccessFullyMapped(status)` sparse residency feedback, and `GatherRed/Green/Blue/Alpha` + `GatherCmpRed` across `Texture2D`, `Texture2DArray`, `TextureCube`, and `TextureCubeArray` on both live **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe (`llvmpipe LLVM 21.1.8`)**.
- Fixed real `al-rhi` descriptor-indexing gaps discovered for unbounded `ConstantBuffer<T>` (`VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER`) descriptor arrays and compute shader entry point names.
- Zero edits outside `crates/al-rhi/**` and `docs/devlog/entries/0386_*.md`; zero external crates added (`Cargo.lock` untouched).

## Changes
- `crates/al-rhi/src/vulkan.rs`: Enabled `VkPhysicalDeviceVulkan12Features::descriptor_binding_uniform_buffer_update_after_bind` when advertised by the adapter, stored `uniform_buffer_update_after_bind_enabled`, and exposed `supports_uniform_buffer_update_after_bind()`.
- `crates/al-rhi/src/d3d12_vk_exec/mod.rs`: Included `supports_uniform_buffer_update_after_bind()` when deciding whether to set `VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT` in `create_descriptor_pool_for_budget`.
- `crates/al-rhi/src/d3d12_vk_exec/descriptors.rs`:
  - Updated `bindless_binding_flags` to gate `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER` on `uniform_buffer_update_after_bind` instead of falling through to `sampled_image_update_after_bind` (preventing invalid update-after-bind flags when only sampled images advertise the feature).
  - Updated `BatchDescriptorPoolBudget::add_fallback_slots` so kind `0` (`UniformBuffer`) `DescriptorArray` slots reserve `BINDLESS_DESCRIPTOR_ARRAY_CAPACITY` and mark `needs_update_after_bind`.
  - Added `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER` handling to both empty and non-empty `DescriptorArray` descriptor resolution (`UniformBuffer` and `InlineConstants`), which previously fell through to sampler (empty) or silently dropped writes (non-empty).
  - Expanded `bindless_binding_flags_fixed_arrays` and `bindless_binding_flags_omit_chain_without_required_features` unit tests to cover `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER`.
- `crates/al-rhi/src/d3d12_vk_exec/pipelines.rs`: Extracted compute shader entry point names via `extract_spirv_entry_point_name(&spec.cs_spirv, Some(5))` instead of hardcoding `"main"` so HLSL entry points such as `CSMain` bind directly.
- `crates/al-rhi/tests/entry386_sm66_bindless_residency_gather_gpu_e2e.rs`: Added 4 live GPU E2E tests compiling real HLSL at runtime through `al-shader` + `spv_opt`:
  - `entry386_sm66_bindless_all_families_compute_gpu_e2e`: `ResourceDescriptorHeap[]` + `SamplerDescriptorHeap[]` with `NonUniformResourceIndex` across `Texture2D`, `ConstantBuffer<T>`, `StructuredBuffer<T>`, `RWStructuredBuffer<T>`, `RWTexture2D<T>`, `Buffer<T>`, and `RWBuffer<T>`.
  - `entry386_sm66_bindless_graphics_ps_gpu_e2e`: Graphics pixel shader sampling `ResourceDescriptorHeap[]` (`Texture2D` + `ConstantBuffer<T>`) and `SamplerDescriptorHeap[]` across 4 quadrants.
  - `entry386_hlsl_check_access_fully_mapped_residency_gpu_e2e`: `CheckAccessFullyMapped(status)` with `SampleLevel`, `Load`, and `GatherRed` on a non-sparse resident `Texture2D` (hardware adapters) and a live 2x1-tile reserved sparse `Texture2D` bound/rebound via `vkQueueBindSparse` (both RTX 4060 Ti and Lavapipe, verifying `[1, 1, 1, 0, 0, 0]` before rebind and `[1, 1, 1, 1, 1, 1]` after rebind).
  - `entry386_hlsl_gather_channels_and_cmp_all_dims_gpu_e2e`: `GatherRed`/`Green`/`Blue`/`Alpha` and `GatherCmpRed` (`LESS` and `GREATER`) across `Texture2D`, `Texture2DArray`, `TextureCube`, and `TextureCubeArray`.

## Driver Finding (WSL Mesa Lavapipe)
- On `llvmpipe (LLVM 21.1.8, 256 bits)` (vendor `0x10005`), `OpImageSparseFetch` against a non-sparse `VkImage` (without `VK_IMAGE_CREATE_SPARSE_BINDING_BIT`) triggers a SIGSEGV inside the JIT compute shader, while all three `OpImageSparse*` ops (`Load`, `SampleLevel`, `GatherRed`) pass cleanly against a reserved sparse `VkImage` (`create_reserved_resource`).
- Sub-test 3a (non-sparse resident `OpImageSparse*`) is skipped with an explicit log message on vendor `0x10005` while running on RTX 4060 Ti and other hardware adapters; sub-test 3b (reserved sparse image with `Load`/`SampleLevel`/`GatherRed` + tile rebind) runs and passes on both RTX 4060 Ti and Lavapipe.

## Verification
- Windows GNU toolchain (`1.98.1-x86_64-pc-windows-gnu`, `CARGO_TARGET_DIR=D:\AnotherLayer-cache\target-rhi`):
  - `cargo fmt --check`: passed.
  - `cargo clippy -p al-rhi --tests -- -D warnings`: passed.
  - `cargo test -p al-rhi --lib descriptors::tests`: 7 passed, 0 failed.
  - `entry386_sm66_bindless_residency_gather_gpu_e2e` on RTX 4060 Ti: 4 passed, 0 failed (resident `[1, 1, 1]`, sparse `[1, 1, 1, 0, 0, 0]` -> `[1, 1, 1, 1, 1, 1]`, all 7 bindless families + graphics PS, Gather R/G/B/A + GatherCmpRed across all 4 dimensions).
  - Regression suites on RTX 4060 Ti:
    - `entry361_indexed_resource_arrays_gpu_e2e`: 5 passed, 0 failed.
    - `entry375_texel_buffer_arrays_3d_uav_indirect_gpu_e2e`: 5 passed, 0 failed.
    - `entry381_hlsl_mesh_task_dxr_lib_gpu_e2e`: 5 passed, 0 failed.
    - `entry384_indirect_mesh_predication_queries_multiqueue_e2e`: 4 passed, 0 failed.
- WSL Mesa Lavapipe (`CARGO_TARGET_DIR=$HOME/.cache/al-wsl-rhi`, `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`):
  - `entry386_sm66_bindless_residency_gather_gpu_e2e`: 4 passed, 0 failed (all 7 bindless families + graphics PS, reserved sparse `[1, 1, 1, 0, 0, 0]` -> `[1, 1, 1, 1, 1, 1]`, Gather R/G/B/A + GatherCmpRed across all 4 dimensions).
  - `entry343_counters_demote_sparse_gpu_e2e::dxil_sparse_residency_check_access_fully_mapped_gpu_e2e`: passed.
