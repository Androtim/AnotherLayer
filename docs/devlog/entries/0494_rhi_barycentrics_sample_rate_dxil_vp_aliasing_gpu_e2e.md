# Entry #494: Live GPU E2E Verification for Barycentrics/FrontFace, 4x MSAA Sample-Rate Shading, Binary DXIL Viewport/RTArray, and 16-Cycle Placed Resource Aliasing

**Date:** 2026-12-21
**Branch:** `entry494-rhi-barycentrics-sample-rate-dxil-vp-aliasing-gpu-e2e` (base `ac3a0de`)
**Scope:** `crates/al-rhi/tests/entry494_barycentrics_sample_rate_dxil_vp_aliasing_gpu_e2e.rs`, `docs/devlog/entries/0494_rhi_barycentrics_sample_rate_dxil_vp_aliasing_gpu_e2e.md` (zero changes to `crates/al-rhi/src/`, `Cargo.toml`, `Cargo.lock`, `al-shader`, `al-hle`, `al-runtime`, `al-loader`, or `xtask`).

## Summary

Confirmed `VK_KHR_fragment_shader_barycentric` (`fragmentShaderBarycentric`) is already queried, chained into device creation, and exposed via `VulkanDevice::supports_fragment_shader_barycentric()` in `crates/al-rhi/src/vulkan.rs` without altering `VulkanCapabilities`. Added a 4-test live GPU E2E suite verifying Entry #492 shader paths, 4x MSAA sample-rate shading and `EvaluateAttributeAtSample`, binary DXIL `vs_6_0` multi-viewport and layered `Texture2DArray` rendering, and 16-cycle placed-resource aliasing across both **NVIDIA GeForce RTX 4060 Ti** and **WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`)**, alongside the Entry #491 regression suite. All tests passed on both adapters with zero `al-rhi` source fixes required.

## `VK_KHR_fragment_shader_barycentric` Audit (`crates/al-rhi/src/vulkan.rs`)

- Physical device query chains `VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR` (`sType = 1_000_203_000`) through `depth_clip_feats.p_next` into `vkGetPhysicalDeviceFeatures2`.
- Device creation checks `has_ext("VK_KHR_fragment_shader_barycentric") && bary_feats.fragment_shader_barycentric == VK_TRUE`, pushes `"VK_KHR_fragment_shader_barycentric"` into `ext_names`, sets `bary_enable.fragment_shader_barycentric = VK_TRUE`, and chains `bary_enable` into `vk13_enable.p_next`.
- Read-only getter `VulkanDevice::supports_fragment_shader_barycentric(&self) -> bool` is already exposed (`true` on RTX 4060 Ti, `false` on WSL Mesa Lavapipe).

## Tests Added (`crates/al-rhi/tests/entry494_barycentrics_sample_rate_dxil_vp_aliasing_gpu_e2e.rs`)

1. **`entry494_barycentrics_and_is_front_face_live_gpu_e2e`**
   - Always compiles and validates Entry #492's `SV_Barycentrics` + `SV_IsFrontFace` `ps_5_0` shader, confirming `OpCapability FragmentBarycentricKHR`, `SPV_KHR_fragment_shader_barycentric`, `BuiltIn BaryCoordKHR`, and `BuiltIn FrontFacing`.
   - Draws two opposite-winding triangles under `CULL_NONE`.
   - On RTX 4060 Ti (`bary=true`): verifies interior barycentric sum (`~255`), all three weights positive (`>= 20`), distinct dominant channels across all three corners on both triangles, and distinct front vs back alpha values (`255` vs `64`).
   - On WSL Mesa Lavapipe (`bary=false`): exercises the graceful `SV_IsFrontFace`-only fallback, verifying distinct green/red RGB and `255` vs `64` alpha across the two triangles.

2. **`entry494_msaa_sample_rate_shading_and_eval_at_sample_gpu_e2e`**
   - Runs 4x MSAA per-sample shading (`SV_SampleIndex` + `with_sample_shading(true, 1.0)`) writing unique colors for samples `0..3` (red, green, blue, yellow).
   - Reads back `GetDimensions` and all 4 individual samples via compute `Texture2DMS<float4, 4>.Load(pos, sampleIdx)`, confirming exact sample values and computed average `[128, 128, 64, 255]`.
   - Confirms both hardware `ResolveSubresource` and custom pixel shader `Texture2DMS.Load` resolve match `[128, 128, 64, 255]`.
   - Draws a second 4x MSAA pass calling `EvaluateAttributeAtSample(uv, sampleIdx)` and verifies all 4 samples yield pairwise distinct sub-pixel UV coordinates.

3. **`entry494_dxil_viewport_and_rtarray_live_gpu_e2e`**
   - Builds synthetic binary DXIL `vs_6_0` shader containers (wrapped with `ISGN`, `OSGN`, and `DXIL` chunks) that read `SV_VertexID` and `SV_InstanceID`, compute triangle positions via LLVM `CMP2` + `VSELECT`, and write `SV_ViewportArrayIndex` and `SV_RenderTargetArrayIndex`.
   - Validates `OpCapability ShaderLayer`, `OpCapability ShaderViewportIndex`, `BuiltIn Layer`, and `BuiltIn ViewportIndex` post-optimization.
   - Executes single `DrawInstanced(3, 4)` draws paired with `ps_5_0` shaders reading those built-ins, verifying exact quadrant colors `[red, green, blue, yellow]` and untouched black scissor borders across all 4 viewports, plus exact foreground and distinct per-slice background colors `[cyan, magenta, gray, black]` across all 4 slices of a `Texture2DArray`.

4. **`entry494_placed_resource_aliasing_16cycle_gpu_e2e`**
   - Allocates a shared device-local heap via `create_heap` and places 4 overlapping resources at offset `0` (`buf_a` 16 KiB, `tex_c` 64x64 `R8G8B8A8_UNORM` RTV, `buf_b` 16 KiB, `tex_d` 32x32 `B8G8R8A8_UNORM` RTV) plus a disjoint companion `tex_e` at aligned offset above the alias span.
   - Runs 16 rapid cycles inside a single `execute_batch` call (64 `AliasingBarrier` transitions total), copying each cycle's result into per-cycle readback slices.
   - Verifies exact FNV-1a 64-bit hashes for all 64 cycle outputs and confirms `tex_e` stays untouched (`[10, 200, 220, 255]`) across all 4,096 pixels.

## Notes During Test Authoring

- Updated synthetic DXIL `vs_6_0` bitcode authoring in Test 3 for two LLVM 3.7 encoding rules: void `dx.op.storeOutput.*` calls do not advance `cur_val_id`, and `CST_CODE_INTEGER` operands use signed VBR encoding (`encode_signed_vbr`) including `i8` column constants.
- Removed one unused `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT` constant to keep clippy warning-free.

## Verification Results

### Static Checks & API Compatibility
- `cargo fmt -p al-rhi -- --check` (Windows `1.98.1-x86_64-pc-windows-gnu`): PASS (`FMT_CHECK_EXIT=0`)
- `cargo clippy -p al-rhi --tests -- -D warnings` (Windows `1.98.1-x86_64-pc-windows-gnu`): PASS (`WIN_CLIPPY_EXIT=0`, 0 warnings; ran prior to whitespace-only `rustfmt` wraps)
- `cargo clippy -p al-rhi --tests -- -D warnings` (WSL `rustc 1.100.1`): PASS (`WSL_CLIPPY_EXIT=0`, 0 warnings, 17.02s; ran prior to whitespace-only `rustfmt` wraps)
- `cargo check -p al-hle` (WSL `rustc 1.100.1`): PASS (`WSL_HLE_EXIT=0`, 32.09s)

### Live NVIDIA GeForce RTX 4060 Ti
- `entry494_`: **4/4 PASS** (11.13s, `WIN_E494_EXIT=0`)
  - Test 1 (`bary_ff`): PASS (`bary=true left_inner=[92, 83, 80, 255] right_inner=[92, 80, 83, 64]`)
  - Test 2 (`msaa_sample_rate`): PASS (`samples=exact avg=[128, 128, 64, 255] eval_at_sample=[[96, 223, 0, 255], [223, 159, 0, 255], [32, 96, 0, 255], [159, 32, 0, 255]]`)
  - Test 3 (`dxil_vp_rtarray`): PASS (`vp=true rt=true exact`)
  - Test 4 (`aliasing_16cycle`): PASS (64 transitions verified; last hashes `A=0xb20444894496a325 C=0xf006d23d7ce6c325 B=0x986f0aa72c17e325 D=0xbb40c629c236a325`)
- `entry491_` regression: **4/4 PASS** (10.98s, `WIN_E491_EXIT=0`)

### Live WSL Mesa Lavapipe (`llvmpipe (LLVM 21.1.8, 256 bits)`)
- `entry494_`: **4/4 PASS** (0.33s, `WSL_E494_EXIT=0`)
  - Test 1 (`bary_ff`): PASS fallback (`SV_IsFrontFace` only, `left=[0, 255, 0, 255] right=[255, 0, 0, 64]`)
  - Test 2 (`msaa_sample_rate`): PASS (`samples=exact avg=[128, 128, 64, 255] eval_at_sample=[[96, 223, 0, 255], [223, 159, 0, 255], [32, 96, 0, 255], [159, 32, 0, 255]]`)
  - Test 3 (`dxil_vp_rtarray`): PASS (`vp=true rt=true exact`)
  - Test 4 (`aliasing_16cycle`): PASS (64 transitions verified; identical hashes `A=0xb20444894496a325 C=0xf006d23d7ce6c325 B=0x986f0aa72c17e325 D=0xbb40c629c236a325`)
- `entry491_` regression: **4/4 PASS** (0.27s, `WSL_E491_EXIT=0`)
