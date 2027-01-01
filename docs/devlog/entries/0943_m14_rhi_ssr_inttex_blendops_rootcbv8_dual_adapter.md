# Entry #943: M14 `al-rhi` Dual-Adapter Screen-Space Reflections Depth-March Floor Mirror, `R16G16B16A16_SINT` + `R32G32_UINT` Integer UAV->SRV Pack/Unpack, 5-Strip All-Blend-Op Matrix, and 8-Offset Inline `SetGraphicsRootConstantBufferView` GPU VA Ring E2E

**Date:** 2027-01-01
**Branch:** `feat/entry943-m14-gpu-ssr-inttex-blendops-rootcbv8`
**Milestone:** M14 (Graphics / RHI, advances GitHub issue #84)

## Summary

Added `crates/al-rhi/tests/entry943_ssr_inttex_blendops_rootcbv8_dual_adapter.rs` verifying four end-to-end AAA-style D3D12-on-Vulkan GPU pipelines on both physical NVIDIA hardware (`NVIDIA GeForce RTX 4060 Ti`) and software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`), with strict zero-leak teardown verification and graceful headless CI skipping on every test:

1. **Screen-Space Reflections Depth-March Floor Mirror (`entry943_ssr_depth_march_floor_mirror_dual_adapter`):**
   - Renders a vertical cyan-to-magenta gradient pillar standing over a sloped dark-slate horizontal floor into `R8G8B8A8_UNORM` + `D32_FLOAT` (`64x64`).
   - Transitions both scene color and `D32_FLOAT` depth to `NON_PIXEL_SHADER_RESOURCE` and dispatches a compute SSR depth-march pass that marches reflected rays upward across the depth buffer (`dz = +0.006/step` vs floor slope `+0.0143/step`) and blends reflected pillar color (`lerp(base, refl, 0.70)`) onto floor pixels in front of the pillar.
   - Readback verifies all `4096/4096` pixels match the CPU SSR depth-march reference (`max_scene_err=1` RTX 4060 Ti / `0` Lavapipe, `max_ssr_err=1` on both), confirms `416` reflected floor pixels showing the inverted vertical pillar gradient (`near_base=[178, 52, 154, 255]`, `mid=[142, 84, 161..162, 255]`, `far=[100, 119, 171, 255]`), confirms `1248` unreflected dark floor pixels outside the pillar X-span, and verifies strict zero-leak teardown.

2. **`R16G16B16A16_SINT` + `R32G32_UINT` Integer UAV->SRV Pack/Unpack (`entry943_inttex_r16g16b16a16_sint_r32g32_uint_dual_adapter`):**
   - Compute shader writes signed negative and positive 16-bit integers (`-32000..+30000`) into `RWTexture2D<int4>` (`DXGI_FORMAT_R16G16B16A16_SINT`, DXGI 14) and 64-bit unsigned bit-patterns with high bit set (`0xA5000000u | ...`, `0xDEADBEEFu ^ ...`) into `RWTexture2D<uint2>` (`DXGI_FORMAT_R32G32_UINT`, DXGI 17).
   - Transitions both integer textures from `UNORDERED_ACCESS` to `PIXEL_SHADER_RESOURCE`, then a pixel shader loads both via `.Load(int3(p, 0))` and outputs bit-exact verification colors into `R8G8B8A8_UNORM`.
   - Readback verifies every texel of raw `R16G16B16A16_SINT` (`1024/1024`), raw `R32G32_UINT` (`1024/1024`), and the decoded `RGBA8` verification image (`1024/1024`), plus strict zero-leak teardown.

3. **All 5 D3D12 Blend-Ops Matrix (`entry943_blend_ops_5strip_matrix_dual_adapter`):**
   - Clears a `160x32` `R8G8B8A8_UNORM` RTV to `[100, 120, 140, 255]`, then renders 5 vertical `32x32` strips with source `[180, 70, 140, 255]` exercising all 5 D3D12 blend ops: `ADD` (`[255, 190, 255, 255]`), `SUBTRACT` (`[80, 0, 0, 255]`), `REV_SUBTRACT` (`[0, 50, 0, 255]`), `MIN` (`[100, 70, 140, 255]`), and `MAX` (`[180, 120, 140, 255]`).
   - Readback verifies exact per-strip arithmetic (`max_err=0`) across all `5120/5120` pixels on both adapters and strict zero-leak teardown.

4. **8-Offset Inline `SetGraphicsRootConstantBufferView` GPU VA Ring (`entry943_root_cbv_8offset_va_ring_dual_adapter`):**
   - Allocates one `4 KiB` upload buffer containing 8 distinct 256-byte-aligned CBV structs (`gBaseColor + gAccentBias`) at byte offsets `0, 256, 512, 768, 1024, 1280, 1536, 1792`.
   - Issues 8 sequential draws in a single render pass binding `UniformBuffer { resource_id, offset: i * 256, size: 256 }` (lowered from `SetGraphicsRootConstantBufferView(0, base_va + i * 256)`) into a `4x2` grid of `32x32` screen tiles (`128x64`).
   - Readback verifies all `8192/8192` pixels across all 8 tiles render their exact VA-offset CBV color (`max_err=1`) with zero offset lag and strict zero-leak teardown.

## Files Changed

- `crates/al-rhi/tests/entry943_ssr_inttex_blendops_rootcbv8_dual_adapter.rs`
- `docs/devlog/entries/0943_m14_rhi_ssr_inttex_blendops_rootcbv8_dual_adapter.md`

## Dual-Adapter Results

| Test | NVIDIA GeForce RTX 4060 Ti (`0x10de:0x2803`) | WSL Lavapipe (`llvmpipe LLVM 21.1.8`) | Teardown (Both Adapters) |
| :--- | :--- | :--- | :--- |
| `entry943_ssr_depth_march_floor_mirror_dual_adapter` | PASS (`reflected_floor_px=416`, `unreflected_floor_px=1248`, `near_base=[178,52,154,255]`, `mid=[142,84,161,255]`, `far=[100,119,171,255]`, `max_scene_err=1`, `max_ssr_err=1`) | PASS (`reflected_floor_px=416`, `unreflected_floor_px=1248`, `near_base=[178,52,154,255]`, `mid=[142,84,162,255]`, `far=[100,119,171,255]`, `max_scene_err=0`, `max_ssr_err=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry943_inttex_r16g16b16a16_sint_r32g32_uint_dual_adapter` | PASS (`sint_exact=1024/1024`, `uint_exact=1024/1024`, `ps_verify_exact=1024/1024`) | PASS (`sint_exact=1024/1024`, `uint_exact=1024/1024`, `ps_verify_exact=1024/1024`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry943_blend_ops_5strip_matrix_dual_adapter` | PASS (`ADD=[255,190,255,255]`, `SUBTRACT=[80,0,0,255]`, `REV_SUBTRACT=[0,50,0,255]`, `MIN=[100,70,140,255]`, `MAX=[180,120,140,255]`, `max_err=0`) | PASS (`ADD=[255,190,255,255]`, `SUBTRACT=[80,0,0,255]`, `REV_SUBTRACT=[0,50,0,255]`, `MIN=[100,70,140,255]`, `MAX=[180,120,140,255]`, `max_err=0`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |
| `entry943_root_cbv_8offset_va_ring_dual_adapter` | PASS (8 tiles `t0..t7`, `max_err=1`) | PASS (8 tiles `t0..t7`, `max_err=1`) | `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0) mat_res=0 mat_heaps=0` |

## Verification

- **Windows RTX 4060 Ti (`CARGO_TARGET_DIR=C:\AnotherLayer-cache\target-slot3`, `1.98.1-x86_64-pc-windows-gnu`):**
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry943_ssr_inttex_blendops_rootcbv8_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`0.91s`).
- **WSL Lavapipe (`CARGO_TARGET_DIR=/home/androtim/al-cache/target-slot3-wsl`, `llvmpipe (LLVM 21.1.8, 256 bits)`):**
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy -p al-rhi --all-targets -j 3 -- -D warnings`: passed (0 warnings).
  - `cargo test -p al-rhi --test entry943_ssr_inttex_blendops_rootcbv8_dual_adapter -j 3 -- --nocapture`: 4 passed, 0 failed (`2.34s`).
- **Policy & Devlog Checks:**
  - `cargo run -p xtask -j 3 -- policy`: passed.
  - `cargo run -p xtask -j 3 -- devlog-check`: passed.
