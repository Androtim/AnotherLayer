//! Entry #875: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **BC1 + BC3 + BC7 Block-Compressed Texture Upload (`CopyTextureRegion` with 256-Byte
//!    Row Pitch) & Hardware Sampling Parity
//!    (`entry875_bc1_bc3_bc7_upload_and_sampling_parity_dual_adapter`):**
//!    - Encodes deterministic `16x16` (`4x4` blocks) BC1 (opaque 4-color RGB565), BC3
//!      (8-alpha + RGB565), and BC7 (Mode 6 7-bit + P-bit RGBA endpoints with 4-bit
//!      interpolation weights) textures in pure Rust.
//!    - Uploads all three textures via `CopyBufferToTexture` using 256-byte D3D12 row pitch
//!      alignment (exceeding the 32-byte BC1 and 64-byte BC3/BC7 packed block-row strides).
//!    - Samples all three textures into 3 bands of a `64x64` `R8G8B8A8_UNORM` target so every
//!      texel of all 16 blocks per format is exercised, and verifies `4096/4096` pixel parity
//!      (`<= 1 LSB` tolerance) against pure-Rust CPU BC1/BC3/BC7 reference decoders + zero-leak
//!      teardown.
//!
//! 2. **3D Volume Texture (`Texture3D`, `16x16x16`) Slice-by-Slice Upload & Trilinear Sampling
//!    (`entry875_texture3d_volume_trilinear_sampling_dual_adapter`):**
//!    - Creates a `16x16x16` `R8G8B8A8_UNORM` `Texture3D` populated with `R = x*17, G = y*17,
//!      B = z*17, A = 255` via 16 individual slice-by-slice `CopyBufferToTexture` commands
//!      (`dst_z = 0..16`, `depth = 1`, `row_pitch = 256`).
//!    - Runs a pixel shader sampling 4 midpoint depth slices (`z = 0.125, 0.375, 0.625, 0.875`)
//!      with linear filtering into 4 `32x32` quadrants of a `64x64` target, exercising full
//!      X/Y/Z trilinear interpolation on every pixel, and verifies `4096/4096` pixel parity
//!      against a CPU trilinear reference + zero-leak teardown.
//!
//! 3. **Multi-MRT Independent Blending (`IndependentBlendEnable = TRUE`) + `OMSetBlendFactor` +
//!    Per-RT `RenderTargetWriteMask`
//!    (`entry875_multi_mrt_independent_blend_and_write_mask_dual_adapter`):**
//!    - Clears 4 `64x64` `R8G8B8A8_UNORM` render targets to distinct base colors, sets
//!      `OMSetBlendFactor([0.25, 0.5, 0.75, 1.0])`, and executes 2 overlapping draws into all
//!      4 MRTs simultaneously:
//!      - `RT0`: Additive (`ONE / ONE`, `ADD`, write mask `ALL`).
//!      - `RT1`: `BLEND_FACTOR / INV_BLEND_FACTOR` (`ADD`, write mask `ALL`).
//!      - `RT2`: `SUBTRACT` (Draw 1) and `REV_SUBTRACT` (Draw 2) with `RED | BLUE` write mask
//!        only (`0x5`), proving `GREEN` and `ALPHA` remain locked to their cleared values.
//!      - `RT3`: `MIN` (Draw 1) and `MAX` (Draw 2) blend ops (write mask `ALL`).
//!    - Reads back all 4 MRTs (`16,384` pixels total) and verifies CPU-reference parity across
//!      all 4 overlap regions + zero-leak teardown.
//!
//! 4. **Compute-Driven Skeletal Vertex Skinning (`UAV -> VERTEX_AND_CONSTANT_BUFFER` Barrier) ->
//!    Indexed 3D Mesh Draw
//!    (`entry875_compute_vertex_skinning_indexed_draw_dual_adapter`):**
//!    - A compute shader skins an 8-vertex 2-bone weighted bind-pose mesh (`StructuredBuffer`)
//!      using a 2-matrix bone palette CBV into a device-local output vertex buffer
//!      (`RWStructuredBuffer`), exercising pure bone-0, 50/50 blended seam, and pure bone-1
//!      vertices.
//!    - Transitions `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER`, binds the skinned vertex
//!      buffer and an `R16_UINT` index buffer, and renders the 4-triangle indexed mesh into a
//!      `64x64` target.
//!    - Verifies exact float parity of the readback skinned vertices, `4096/4096` rendered pixel
//!      parity against CPU reference, and zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16_UINT: u32 = 57;
const DXGI_FORMAT_BC1_UNORM: u32 = 71;
const DXGI_FORMAT_BC3_UNORM: u32 = 77;
const DXGI_FORMAT_BC7_UNORM: u32 = 98;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_BLEND_FACTOR: u32 = 14;
const D3D12_BLEND_INV_BLEND_FACTOR: u32 = 15;

const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_BLEND_OP_SUBTRACT: u32 = 2;
const D3D12_BLEND_OP_REV_SUBTRACT: u32 = 3;
const D3D12_BLEND_OP_MIN: u32 = 4;
const D3D12_BLEND_OP_MAX: u32 = 5;

const D3D12_COLOR_WRITE_ENABLE_RED: u8 = 0x1;
const D3D12_COLOR_WRITE_ENABLE_BLUE: u8 = 0x4;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;

const D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA: u32 = 0;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 0x0000_0002;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    texture_compression_bc: bool,
    independent_blend: bool,
}

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry875_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry875 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        texture_compression_bc: vk_dev.supports_texture_compression_bc(),
        independent_blend: vk_dev.supports_independent_blend(),
    };
    eprintln!(
        "[entry875] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} bc={} indep_blend={}",
        caps.device_name,
        caps.vendor_id,
        caps.device_id,
        caps.texture_compression_bc,
        caps.independent_blend,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry875 skip] {label}: executor init failed ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    Some((exec, caps, cache_dir))
}

fn binding_kind_code(kind: DxbcBindingKind) -> u32 {
    match kind {
        DxbcBindingKind::ConstantBuffer => 0,
        DxbcBindingKind::TextureSrv => 1,
        DxbcBindingKind::StructuredSrv => 2,
        DxbcBindingKind::Sampler => 3,
        DxbcBindingKind::StructuredUav => 4,
        DxbcBindingKind::BindlessTextureArray => 5,
        DxbcBindingKind::BindlessStorageBufferArray => 6,
        DxbcBindingKind::BindlessSamplerArray => 7,
        DxbcBindingKind::TextureSrvArray => 8,
        DxbcBindingKind::UavCounter => 9,
        DxbcBindingKind::StorageImage => 10,
        DxbcBindingKind::AccelerationStructure => 11,
        DxbcBindingKind::TexelBufferSrv => 12,
        DxbcBindingKind::TexelBufferUav => 13,
    }
}

fn convert_bindings(bindings: &[DxbcSpirvBinding], offset: u32) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding.saturating_add(offset),
        })
        .collect()
}

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        for &b in *list {
            if !out.iter().any(|e: &D3d12ExecShaderBindingSpec| {
                e.spirv_binding == b.spirv_binding && e.kind == b.kind
            }) {
                out.push(b);
            }
        }
    }
    out
}

fn find_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kinds: &[u32],
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| kinds.contains(&b.kind) && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kinds={kinds:?} reg={register} in {bindings:?}"))
}

fn compile_hlsl_stage(
    source_name: &str,
    src: &str,
    entry_point: &str,
    target: &str,
    expected_stage: ShaderStage,
    binding_offset: u32,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let compiled = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name,
            entry_point,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{source_name}: compile_hlsl_to_spirv failed ({target}): {e}"));
    assert_eq!(
        compiled.stage, expected_stage,
        "{source_name}: stage mismatch"
    );
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{source_name}: pre-opt validate_spirv failed: {e}"));
    let (mut opt_words, _stats) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{source_name}: spv_opt failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{source_name}: post-opt validate_spirv failed: {e}"));
    if binding_offset != 0 {
        shift_spirv_bindings(&mut opt_words, binding_offset);
    }
    let exec_bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt_words, exec_bindings)
}

const fn aligned_pitch(row_bytes: u32) -> u32 {
    let a = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    row_bytes.div_ceil(a) * a
}

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    }
}

fn make_buffer_spec(
    id: u64,
    size_bytes: u64,
    is_upload: bool,
    is_readback: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: size_bytes.max(256),
            is_upload,
            is_readback,
        },
        placed_heap: None,
    }
}

fn make_tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn make_tex3d_spec(
    id: u64,
    width: u32,
    height: u32,
    depth: u32,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 4,
            width,
            height,
            depth_or_array_size: depth,
            mip_levels,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = rtv_format;
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
        bindings,
        vs_inputs,
        input_elements,
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_COMPARISON_FUNC_LESS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil(),
        back_stencil: default_stencil(),
        sample_count: 1,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [D3D12_BLEND_ONE; 8],
        dst_blend: [D3D12_BLEND_ZERO; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [D3D12_BLEND_ZERO; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts: 1,
        rtv_formats,
        dsv_format: 0,
    }
}

fn barrier_cmd(resource_id: u64, before: u32, after: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::ResourceBarrier {
        resource_id,
        before,
        after,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba8(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn max_rgba_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .max(a[3].abs_diff(b[3]))
}

fn unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn push_fullscreen_pos3_quad(out: &mut Vec<u8>) {
    let verts = [
        [-1.0f32, 1.0, 0.5],
        [1.0, 1.0, 0.5],
        [-1.0, -1.0, 0.5],
        [1.0, 1.0, 0.5],
        [1.0, -1.0, 0.5],
        [-1.0, -1.0, 0.5],
    ];
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
}

fn push_rect_pos3_quad(out: &mut Vec<u8>, x0_px: u32, y0_px: u32, x1_px: u32, y1_px: u32) {
    let l = (x0_px as f32 / IMG_W as f32) * 2.0 - 1.0;
    let r = (x1_px as f32 / IMG_W as f32) * 2.0 - 1.0;
    let t = 1.0 - (y0_px as f32 / IMG_H as f32) * 2.0;
    let b = 1.0 - (y1_px as f32 / IMG_H as f32) * 2.0;
    let verts = [
        [l, t, 0.5],
        [r, t, 0.5],
        [l, b, 0.5],
        [r, t, 0.5],
        [r, b, 0.5],
        [l, b, 0.5],
    ];
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, resource_ids: &[u64], label: &str) {
    for &id in resource_ids {
        exec.destroy_resource(id);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();

    let (standby_before_trim, _) = exec.recycled_slab_stats();
    if standby_before_trim > 0 {
        let tight_snap = MemoryBudgetSnapshot {
            used_bytes: 600 * 1024 * 1024,
            budget_bytes: 512 * 1024 * 1024,
            external_process_bytes: 0,
            timestamp_ns: 0,
        };
        let tight_act = BudgetActuators {
            pressure_level: PressureLevel::Critical,
            smoothed_utilization: 1.17,
            throttle_factor: 1.0,
            transient_aliasing_bias: 1.0,
            idle_pool_retire_aggressiveness: 1.0,
            reported_budget_clamp_ratio: 0.75,
        };
        let _ = exec.trim_pools_under_pressure(&tight_act, &tight_snap);
    }
    let _ = exec.evict_resources(resource_ids);

    let (mat_res, mat_heaps) = exec.materialized_ids();
    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry875 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        mat_res.len(),
        mat_heaps.len(),
    );
    assert!(
        mat_res.is_empty(),
        "{label}: materialized resources leaked: {mat_res:?}"
    );
    assert!(
        mat_heaps.is_empty(),
        "{label}: materialized heaps leaked: {mat_heaps:?}"
    );
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
    assert_eq!(tracked, 0, "{label}: tracked byte leak");
    assert_eq!(ring.active_slab_count, 0, "{label}: active_slab_count leak");
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident_slab_bytes leak"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending_res_destroys leak"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending_slab_retires leak"
    );
    assert_eq!(ring.pending_submits, 0, "{label}: pending_submits leak");
}

// ============================================================================
// Pure-Rust BC1, BC3, and BC7 (Mode 6) Encoders + CPU Reference Decoders
// ============================================================================

const fn pack_rgb565(r5: u8, g6: u8, b5: u8) -> u16 {
    ((r5 as u16 & 0x1F) << 11) | ((g6 as u16 & 0x3F) << 5) | (b5 as u16 & 0x1F)
}

const fn unpack_rgb565(c: u16) -> [u8; 3] {
    let r5 = ((c >> 11) & 0x1F) as u8;
    let g6 = ((c >> 5) & 0x3F) as u8;
    let b5 = (c & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
    ]
}

fn encode_bc1_block(c0: u16, c1: u16, indices: [u8; 16]) -> [u8; 8] {
    assert!(c0 > c1, "BC1 test blocks use 4-color opaque mode (c0 > c1)");
    let mut idx_bits = 0u32;
    for (i, &idx) in indices.iter().enumerate() {
        idx_bits |= u32::from(idx & 0x3) << (i * 2);
    }
    let mut block = [0u8; 8];
    block[0..2].copy_from_slice(&c0.to_le_bytes());
    block[2..4].copy_from_slice(&c1.to_le_bytes());
    block[4..8].copy_from_slice(&idx_bits.to_le_bytes());
    block
}

fn decode_bc1_block(block: &[u8; 8]) -> [[u8; 4]; 16] {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let idx_bits = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let rgb0 = unpack_rgb565(c0);
    let rgb1 = unpack_rgb565(c1);
    let mut pal = [[0u8; 4]; 4];
    pal[0] = [rgb0[0], rgb0[1], rgb0[2], 255];
    pal[1] = [rgb1[0], rgb1[1], rgb1[2], 255];
    for ch in 0..3 {
        let a = u16::from(rgb0[ch]);
        let b = u16::from(rgb1[ch]);
        pal[2][ch] = ((2 * a + b + 1) / 3) as u8;
        pal[3][ch] = ((a + 2 * b + 1) / 3) as u8;
    }
    pal[2][3] = 255;
    pal[3][3] = 255;
    let mut out = [[0u8; 4]; 16];
    for (i, px) in out.iter_mut().enumerate() {
        let idx = ((idx_bits >> (i * 2)) & 0x3) as usize;
        *px = pal[idx];
    }
    out
}

fn encode_bc3_block(
    a0: u8,
    a1: u8,
    alpha_indices: [u8; 16],
    c0: u16,
    c1: u16,
    color_indices: [u8; 16],
) -> [u8; 16] {
    assert!(a0 > a1, "BC3 test blocks use 8-alpha mode (a0 > a1)");
    let mut alpha_bits = 0u64;
    for (i, &idx) in alpha_indices.iter().enumerate() {
        alpha_bits |= u64::from(idx & 0x7) << (i * 3);
    }
    let color_block = encode_bc1_block(c0, c1, color_indices);
    let mut block = [0u8; 16];
    block[0] = a0;
    block[1] = a1;
    block[2..8].copy_from_slice(&alpha_bits.to_le_bytes()[0..6]);
    block[8..16].copy_from_slice(&color_block);
    block
}

fn decode_bc3_block(block: &[u8; 16]) -> [[u8; 4]; 16] {
    let a0 = u16::from(block[0]);
    let a1 = u16::from(block[1]);
    let mut alpha_bytes = [0u8; 8];
    alpha_bytes[0..6].copy_from_slice(&block[2..8]);
    let alpha_bits = u64::from_le_bytes(alpha_bytes);
    let mut apal = [0u8; 8];
    apal[0] = a0 as u8;
    apal[1] = a1 as u8;
    for k in 0..6u16 {
        apal[2 + k as usize] = (((6 - k) * a0 + (1 + k) * a1 + 3) / 7) as u8;
    }
    let mut color_slice = [0u8; 8];
    color_slice.copy_from_slice(&block[8..16]);
    let mut out = decode_bc1_block(&color_slice);
    for (i, px) in out.iter_mut().enumerate() {
        let aidx = ((alpha_bits >> (i * 3)) & 0x7) as usize;
        px[3] = apal[aidx];
    }
    out
}

const BC7_WEIGHT4: [u16; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

fn encode_bc7_mode6_block(
    ep0_rgba7: [u8; 4],
    ep1_rgba7: [u8; 4],
    p0: u8,
    p1: u8,
    indices: [u8; 16],
) -> [u8; 16] {
    // Anchor index 0 in BC7 mode 6 has 3 bits (MSB must be 0).
    assert!(indices[0] < 8, "BC7 mode 6 anchor index 0 must be < 8");
    let mut bits = 0u128;
    let mut pos = 0u32;
    let mut push = |val: u128, count: u32| {
        let mask = (1u128 << count) - 1;
        bits |= (val & mask) << pos;
        pos += count;
    };
    // Mode 6: 6 zero bits followed by a 1 bit (0b100_0000 = 0x40).
    push(0x40, 7);
    // Interleaved channel endpoints: R0, R1, G0, G1, B0, B1, A0, A1 (7 bits each).
    for ch in 0..4 {
        push(u128::from(ep0_rgba7[ch] & 0x7F), 7);
        push(u128::from(ep1_rgba7[ch] & 0x7F), 7);
    }
    // Unique P-bits per endpoint: P0, P1.
    push(u128::from(p0 & 1), 1);
    push(u128::from(p1 & 1), 1);
    // 16 indices: index 0 is 3 bits (anchor), indices 1..15 are 4 bits each.
    push(u128::from(indices[0] & 0x7), 3);
    for &idx in &indices[1..] {
        push(u128::from(idx & 0xF), 4);
    }
    assert_eq!(pos, 128);
    bits.to_le_bytes()
}

fn decode_bc7_mode6_block(block: &[u8; 16]) -> [[u8; 4]; 16] {
    let bits = u128::from_le_bytes(*block);
    let mut pos = 0u32;
    let mut pull = |count: u32| -> u8 {
        let mask = (1u128 << count) - 1;
        let v = ((bits >> pos) & mask) as u8;
        pos += count;
        v
    };
    let mode = pull(7);
    assert_eq!(mode, 0x40, "expected BC7 mode 6");
    let mut e0_7 = [0u8; 4];
    let mut e1_7 = [0u8; 4];
    for ch in 0..4 {
        e0_7[ch] = pull(7);
        e1_7[ch] = pull(7);
    }
    let p0 = pull(1);
    let p1 = pull(1);
    let mut e0 = [0u16; 4];
    let mut e1 = [0u16; 4];
    for ch in 0..4 {
        e0[ch] = u16::from((e0_7[ch] << 1) | p0);
        e1[ch] = u16::from((e1_7[ch] << 1) | p1);
    }
    let mut idxs = [0usize; 16];
    idxs[0] = usize::from(pull(3));
    for slot in &mut idxs[1..] {
        *slot = usize::from(pull(4));
    }
    assert_eq!(pos, 128);

    let mut out = [[0u8; 4]; 16];
    for (i, px) in out.iter_mut().enumerate() {
        let w = BC7_WEIGHT4[idxs[i]];
        for ch in 0..4 {
            px[ch] = (((64 - w) * e0[ch] + w * e1[ch] + 32) >> 6) as u8;
        }
    }
    out
}

// ============================================================================
// Test 1: BC1 + BC3 + BC7 Upload (256-Byte Row Pitch) & Sampling Parity
// ============================================================================

#[test]
fn entry875_bc1_bc3_bc7_upload_and_sampling_parity_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("bc1_bc3_bc7") else {
        return;
    };
    if !caps.texture_compression_bc {
        eprintln!(
            "[entry875 skip] bc1_bc3_bc7: adapter `{}` lacks textureCompressionBC",
            caps.device_name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const TEX_W: u32 = 16;
    const TEX_H: u32 = 16;
    const BLOCKS_X: usize = 4;
    const BLOCKS_Y: usize = 4;
    const BC_ROW_PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;

    let mut bc1_upload = vec![0u8; BLOCKS_Y * BC_ROW_PITCH as usize];
    let mut bc3_upload = vec![0u8; BLOCKS_Y * BC_ROW_PITCH as usize];
    let mut bc7_upload = vec![0u8; BLOCKS_Y * BC_ROW_PITCH as usize];

    let mut bc1_ref = [[[0u8; 4]; 16]; 16];
    let mut bc3_ref = [[[0u8; 4]; 16]; 16];
    let mut bc7_ref = [[[0u8; 4]; 16]; 16];

    for by in 0..BLOCKS_Y {
        for bx in 0..BLOCKS_X {
            let b_idx = by * BLOCKS_X + bx;
            // BC1: distinct RGB565 endpoints per block (strictly c0 > c1, contrast <= 48/255 so
            // hardware 11/16 BC1 interpolation and exact 2/3 agree within <= 1 LSB) and full
            // 4-index gradient.
            let r1 = 10 + (by as u8) * 4;
            let g1 = 18 + (bx as u8) * 8;
            let b1 = 8 + ((bx ^ by) as u8) * 4;
            let c0 = pack_rgb565(r1 + 5, g1 + 10, b1 + 5);
            let c1 = pack_rgb565(r1, g1, b1);
            let mut bc1_idxs = [0u8; 16];
            for ly in 0..4 {
                for lx in 0..4 {
                    bc1_idxs[ly * 4 + lx] = ((lx + ly + bx + by) & 3) as u8;
                }
            }
            let bc1_blk = encode_bc1_block(c0, c1, bc1_idxs);
            let dst_off_1 = by * BC_ROW_PITCH as usize + bx * 8;
            bc1_upload[dst_off_1..dst_off_1 + 8].copy_from_slice(&bc1_blk);
            let dec1 = decode_bc1_block(&bc1_blk);
            for ly in 0..4 {
                for lx in 0..4 {
                    bc1_ref[by * 4 + ly][bx * 4 + lx] = dec1[ly * 4 + lx];
                }
            }

            // BC3: distinct 8-alpha ramp (a0 > a1, step = 9 so all 8 levels are exact integers
            // and hardware fixed-point 1/7 interpolation stays within <= 1 LSB) + distinct RGB565.
            let a0 = 220u8.saturating_sub((b_idx as u8) * 4);
            let a1 = a0 - 63;
            let mut alpha_idxs = [0u8; 16];
            let mut bc3_cidxs = [0u8; 16];
            for ly in 0..4 {
                for lx in 0..4 {
                    alpha_idxs[ly * 4 + lx] = ((lx * 2 + ly + b_idx) & 7) as u8;
                    bc3_cidxs[ly * 4 + lx] = ((lx * 3 + ly + by) & 3) as u8;
                }
            }
            let r1_3 = 8 + (bx as u8) * 4;
            let g1_3 = 14 + (by as u8) * 8;
            let b1_3 = 10 + (by as u8) * 4;
            let c0_3 = pack_rgb565(r1_3 + 5, g1_3 + 10, b1_3 + 5);
            let c1_3 = pack_rgb565(r1_3, g1_3, b1_3);
            let bc3_blk = encode_bc3_block(a0, a1, alpha_idxs, c0_3, c1_3, bc3_cidxs);
            let dst_off_3 = by * BC_ROW_PITCH as usize + bx * 16;
            bc3_upload[dst_off_3..dst_off_3 + 16].copy_from_slice(&bc3_blk);
            let dec3 = decode_bc3_block(&bc3_blk);
            for ly in 0..4 {
                for lx in 0..4 {
                    bc3_ref[by * 4 + ly][bx * 4 + lx] = dec3[ly * 4 + lx];
                }
            }

            // BC7 Mode 6: full RGBA 7-bit + P-bit endpoints and 4-bit weights (anchor 0 < 8).
            let ep0 = [
                10 + (bx as u8) * 14,
                20 + (by as u8) * 12,
                100 - (bx as u8) * 10,
                30 + (b_idx as u8) * 4,
            ];
            let ep1 = [
                115 - (by as u8) * 10,
                110 - (bx as u8) * 8,
                12 + (by as u8) * 16,
                124 - (b_idx as u8) * 2,
            ];
            let p0 = (bx & 1) as u8;
            let p1 = (by & 1) as u8;
            let mut bc7_idxs = [0u8; 16];
            for ly in 0..4 {
                for lx in 0..4 {
                    let i = ly * 4 + lx;
                    bc7_idxs[i] = if i == 0 {
                        ((bx + by) & 7) as u8
                    } else {
                        ((i + b_idx) & 15) as u8
                    };
                }
            }
            let bc7_blk = encode_bc7_mode6_block(ep0, ep1, p0, p1, bc7_idxs);
            let dst_off_7 = by * BC_ROW_PITCH as usize + bx * 16;
            bc7_upload[dst_off_7..dst_off_7 + 16].copy_from_slice(&bc7_blk);
            let dec7 = decode_bc7_mode6_block(&bc7_blk);
            for ly in 0..4 {
                for lx in 0..4 {
                    bc7_ref[by * 4 + ly][bx * 4 + lx] = dec7[ly * 4 + lx];
                }
            }
        }
    }

    const VS_SRC: &str = r#"
struct VsIn { float3 pos : POSITION; };
struct VsOut { float4 pos : SV_Position; };
VsOut main(VsIn v) {
    VsOut o;
    o.pos = float4(v.pos, 1.0);
    return o;
}
"#;

    const PS_SRC: &str = r#"
Texture2D<float4> texBc1 : register(t0);
Texture2D<float4> texBc3 : register(t1);
Texture2D<float4> texBc7 : register(t2);
SamplerState sampPt : register(s0);

float4 main(float4 pos : SV_Position) : SV_Target {
    int ix = (int)floor(pos.x);
    int iy = (int)floor(pos.y);
    int tx = ix / 4;
    float u = ((float)tx + 0.5) / 16.0;
    if (iy < 21) {
        int ty = iy - (iy / 16) * 16;
        float v = ((float)ty + 0.5) / 16.0;
        return texBc1.SampleLevel(sampPt, float2(u, v), 0.0);
    } else if (iy < 42) {
        int local_y = iy - 21;
        int ty = local_y - (local_y / 16) * 16;
        float v = ((float)ty + 0.5) / 16.0;
        return texBc3.SampleLevel(sampPt, float2(u, v), 0.0);
    } else {
        int local_y = iy - 42;
        int ty = local_y - (local_y / 16) * 16;
        float v = ((float)ty + 0.5) / 16.0;
        return texBc7.SampleLevel(sampPt, float2(u, v), 0.0);
    }
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry875_bc_vs",
        VS_SRC,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry875_bc_ps",
        PS_SRC,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const VB_ID: u64 = 1001;
    const UP_BC1_ID: u64 = 1002;
    const UP_BC3_ID: u64 = 1003;
    const UP_BC7_ID: u64 = 1004;
    const TEX_BC1_ID: u64 = 1005;
    const TEX_BC3_ID: u64 = 1006;
    const TEX_BC7_ID: u64 = 1007;
    const RT_ID: u64 = 1008;
    const RB_ID: u64 = 1009;
    const PSO_ID: u64 = 1101;

    let mut vb_bytes = Vec::new();
    push_fullscreen_pos3_quad(&mut vb_bytes);
    let rb_pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(rb_pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_buffer_spec(UP_BC1_ID, bc1_upload.len() as u64, true, false),
        make_buffer_spec(UP_BC3_ID, bc3_upload.len() as u64, true, false),
        make_buffer_spec(UP_BC7_ID, bc7_upload.len() as u64, true, false),
        make_tex2d_spec(
            TEX_BC1_ID,
            TEX_W,
            TEX_H,
            1,
            DXGI_FORMAT_BC1_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_BC3_ID,
            TEX_W,
            TEX_H,
            1,
            DXGI_FORMAT_BC3_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_BC7_ID,
            TEX_W,
            TEX_H,
            1,
            DXGI_FORMAT_BC7_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            RT_ID,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_ID, rb_size, false, true),
    ];

    let pso = base_gfx_pso(
        PSO_ID,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        }],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let b_t0 = find_binding(&ps_b, &[1], 0);
    let b_t1 = find_binding(&ps_b, &[1], 1);
    let b_t2 = find_binding(&ps_b, &[1], 2);
    let b_s0 = find_binding(&ps_b, &[3], 0);

    let draw_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: b_t0.spirv_binding,
            kind: b_t0.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: TEX_BC1_ID,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_BC1_UNORM,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: 1,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_t1.spirv_binding,
            kind: b_t1.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: TEX_BC3_ID,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_BC3_UNORM,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: 1,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_t2.spirv_binding,
            kind: b_t2.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: TEX_BC7_ID,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_BC7_UNORM,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: 1,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_s0.spirv_binding,
            kind: b_s0.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::Sampler {
                filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison_func: 0,
                border_color: 0,
                custom_border_rgba: None,
                min_lod: 0.0,
                max_lod: 0.0,
            },
        },
    ];

    let commands = vec![
        barrier_cmd(
            TEX_BC1_ID,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            TEX_BC3_ID,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            TEX_BC7_ID,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_BC1_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_BC1_ID,
            src_offset: 0,
            row_pitch: BC_ROW_PITCH,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_BC3_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_BC3_ID,
            src_offset: 0,
            row_pitch: BC_ROW_PITCH,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_BC7_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_BC7_ID,
            src_offset: 0,
            row_pitch: BC_ROW_PITCH,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        },
        barrier_cmd(
            TEX_BC1_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_BC3_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_BC7_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: draw_bindings,
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: rb_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let uploads: [(u64, &[u8]); 4] = [
        (VB_ID, &vb_bytes),
        (UP_BC1_ID, &bc1_upload),
        (UP_BC3_ID, &bc3_upload),
        (UP_BC7_ID, &bc7_upload),
    ];

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(RB_ID, rb_size as usize)],
            &[pso],
            &[],
            &commands,
            None,
        )
        .expect("execute_batch bc1_bc3_bc7");

    let img = find_rb(&res.readback_buffers, RB_ID);
    let mut matched = 0u32;
    let mut max_diff = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let tx = (x / 4) as usize;
            let expected = if y < 21 {
                bc1_ref[(y % 16) as usize][tx]
            } else if y < 42 {
                bc3_ref[((y - 21) % 16) as usize][tx]
            } else {
                bc7_ref[((y - 42) % 16) as usize][tx]
            };
            let got = read_rgba8(img, rb_pitch, x, y);
            let diff = max_rgba_diff(got, expected);
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 1,
                "bc1_bc3_bc7 pixel ({x},{y}) mismatch: got={got:?} expected={expected:?} diff={diff}"
            );
            matched += 1;
        }
    }
    eprintln!(
        "[entry875] bc1_bc3_bc7 PASS on `{}`: pixels={matched}/{}, max_diff={max_diff} LSB (BC1+BC3+BC7 256B pitch)",
        caps.device_name,
        IMG_W * IMG_H
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, "bc1_bc3_bc7");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: 3D Volume Texture (Texture3D, 16x16x16) Upload & Trilinear Sampling
// ============================================================================

fn sample_volume_trilinear_cpu(vol: &[[[[u8; 4]; 16]; 16]; 16], u: f32, v: f32, w: f32) -> [u8; 4] {
    let fx = (u * 16.0 - 0.5).clamp(0.0, 15.0);
    let fy = (v * 16.0 - 0.5).clamp(0.0, 15.0);
    let fz = (w * 16.0 - 0.5).clamp(0.0, 15.0);

    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let z0 = fz.floor() as usize;
    let x1 = (x0 + 1).min(15);
    let y1 = (y0 + 1).min(15);
    let z1 = (z0 + 1).min(15);

    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let tz = fz - z0 as f32;

    let mut out = [0u8; 4];
    for ch in 0..4 {
        let c000 = f32::from(vol[z0][y0][x0][ch]);
        let c100 = f32::from(vol[z0][y0][x1][ch]);
        let c010 = f32::from(vol[z0][y1][x0][ch]);
        let c110 = f32::from(vol[z0][y1][x1][ch]);
        let c001 = f32::from(vol[z1][y0][x0][ch]);
        let c101 = f32::from(vol[z1][y0][x1][ch]);
        let c011 = f32::from(vol[z1][y1][x0][ch]);
        let c111 = f32::from(vol[z1][y1][x1][ch]);

        let c00 = c000 + (c100 - c000) * tx;
        let c10 = c010 + (c110 - c010) * tx;
        let c01 = c001 + (c101 - c001) * tx;
        let c11 = c011 + (c111 - c011) * tx;

        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;

        let val = c0 + (c1 - c0) * tz;
        out[ch] = val.round().clamp(0.0, 255.0) as u8;
    }
    out
}

#[test]
fn entry875_texture3d_volume_trilinear_sampling_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("tex3d_trilinear") else {
        return;
    };

    const VOL_DIM: u32 = 16;
    const SLICE_ROW_PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const SLICE_BYTES: usize = (VOL_DIM * SLICE_ROW_PITCH) as usize;

    let mut vol_ref = [[[[0u8; 4]; 16]; 16]; 16];
    let mut vol_upload = vec![0u8; (VOL_DIM as usize) * SLICE_BYTES];

    for (z, slice) in vol_ref.iter_mut().enumerate() {
        for (y, row) in slice.iter_mut().enumerate() {
            let row_off = z * SLICE_BYTES + y * SLICE_ROW_PITCH as usize;
            for (x, voxel) in row.iter_mut().enumerate() {
                let rgba = [(x * 17) as u8, (y * 17) as u8, (z * 17) as u8, 255];
                *voxel = rgba;
                vol_upload[row_off + x * 4..row_off + x * 4 + 4].copy_from_slice(&rgba);
            }
        }
    }

    const VS_SRC: &str = r#"
struct VsIn { float3 pos : POSITION; };
struct VsOut { float4 pos : SV_Position; };
VsOut main(VsIn v) {
    VsOut o;
    o.pos = float4(v.pos, 1.0);
    return o;
}
"#;

    const PS_SRC: &str = r#"
Texture3D<float4> volTex : register(t0);
SamplerState linSamp : register(s0);

float4 main(float4 pos : SV_Position) : SV_Target {
    int ix = (int)floor(pos.x);
    int iy = (int)floor(pos.y);
    int qx = ix / 32;
    int qy = iy / 32;
    int lx = ix - qx * 32;
    int ly = iy - qy * 32;
    float u = ((float)lx + 0.5) / 32.0;
    float v = ((float)ly + 0.5) / 32.0;
    float z = 0.125;
    if (qx == 1 && qy == 0) {
        z = 0.375;
    } else if (qx == 0 && qy == 1) {
        z = 0.625;
    } else if (qx == 1 && qy == 1) {
        z = 0.875;
    }
    return volTex.SampleLevel(linSamp, float3(u, v, z), 0.0);
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry875_tex3d_vs",
        VS_SRC,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry875_tex3d_ps",
        PS_SRC,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const VB_ID: u64 = 2001;
    const UP_VOL_ID: u64 = 2002;
    const VOL_TEX_ID: u64 = 2003;
    const RT_ID: u64 = 2004;
    const RB_ID: u64 = 2005;
    const PSO_ID: u64 = 2101;

    let mut vb_bytes = Vec::new();
    push_fullscreen_pos3_quad(&mut vb_bytes);
    let rb_pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(rb_pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_buffer_spec(UP_VOL_ID, vol_upload.len() as u64, true, false),
        make_tex3d_spec(
            VOL_TEX_ID,
            VOL_DIM,
            VOL_DIM,
            VOL_DIM,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_tex2d_spec(
            RT_ID,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_ID, rb_size, false, true),
    ];

    let pso = base_gfx_pso(
        PSO_ID,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        }],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let b_t0 = find_binding(&ps_b, &[1], 0);
    let b_s0 = find_binding(&ps_b, &[3], 0);

    let draw_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: b_t0.spirv_binding,
            kind: b_t0.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: VOL_TEX_ID,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE3D,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: 1,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_s0.spirv_binding,
            kind: b_s0.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::Sampler {
                filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison_func: 0,
                border_color: 0,
                custom_border_rgba: None,
                min_lod: 0.0,
                max_lod: 0.0,
            },
        },
    ];

    let mut commands = vec![barrier_cmd(
        VOL_TEX_ID,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )];
    // Slice-by-slice 3D upload (16 slices, dst_z = 0..16, depth = 1).
    for z in 0..VOL_DIM {
        commands.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: VOL_TEX_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: z,
            src_buf_id: UP_VOL_ID,
            src_offset: (z as usize * SLICE_BYTES) as u64,
            row_pitch: SLICE_ROW_PITCH,
            width: VOL_DIM,
            height: VOL_DIM,
            depth: 1,
        });
    }
    commands.extend([
        barrier_cmd(
            VOL_TEX_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: draw_bindings,
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: rb_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let uploads: [(u64, &[u8]); 2] = [(VB_ID, &vb_bytes), (UP_VOL_ID, &vol_upload)];
    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(RB_ID, rb_size as usize)],
            &[pso],
            &[],
            &commands,
            None,
        )
        .expect("execute_batch tex3d_trilinear");

    let img = find_rb(&res.readback_buffers, RB_ID);
    let mut matched = 0u32;
    let mut max_diff = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let qx = x / 32;
            let qy = y / 32;
            let lx = x % 32;
            let ly = y % 32;
            let u = (lx as f32 + 0.5) / 32.0;
            let v = (ly as f32 + 0.5) / 32.0;
            let z = match (qx, qy) {
                (0, 0) => 0.125,
                (1, 0) => 0.375,
                (0, 1) => 0.625,
                _ => 0.875,
            };
            let expected = sample_volume_trilinear_cpu(&vol_ref, u, v, z);
            let got = read_rgba8(img, rb_pitch, x, y);
            let diff = max_rgba_diff(got, expected);
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 1,
                "tex3d_trilinear pixel ({x},{y}) q=({qx},{qy}) z={z} mismatch: got={got:?} expected={expected:?} diff={diff}"
            );
            matched += 1;
        }
    }
    eprintln!(
        "[entry875] tex3d_trilinear PASS on `{}`: pixels={matched}/{}, max_diff={max_diff} LSB (16x16x16 4-quadrant trilinear)",
        caps.device_name,
        IMG_W * IMG_H
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, "tex3d_trilinear");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Multi-MRT Independent Blending + OMSetBlendFactor + Per-RT WriteMask
// ============================================================================

#[test]
fn entry875_multi_mrt_independent_blend_and_write_mask_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("mrt_indep_blend") else {
        return;
    };
    if !caps.independent_blend {
        eprintln!(
            "[entry875 skip] mrt_indep_blend: adapter `{}` lacks independentBlend",
            caps.device_name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const VS_SRC: &str = r#"
struct VsIn { float3 pos : POSITION; };
struct VsOut { float4 pos : SV_Position; };
VsOut main(VsIn v) {
    VsOut o;
    o.pos = float4(v.pos, 1.0);
    return o;
}
"#;

    // Draw 1 outputs distinct per-RT source colors (exact k/255 fractions to avoid .5 tie drift).
    const PS_DRAW1_SRC: &str = r#"
struct PsOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
};
PsOut main(float4 pos : SV_Position) {
    PsOut o;
    o.rt0 = float4(76.0/255.0, 64.0/255.0, 52.0/255.0, 40.0/255.0);
    o.rt1 = float4(52.0/255.0, 204.0/255.0, 152.0/255.0, 100.0/255.0);
    o.rt2 = float4(216.0/255.0, 24.0/255.0, 228.0/255.0, 36.0/255.0);
    o.rt3 = float4(64.0/255.0, 152.0/255.0, 100.0/255.0, 204.0/255.0);
    return o;
}
"#;

    // Draw 2 outputs a second set of distinct per-RT source colors.
    const PS_DRAW2_SRC: &str = r#"
struct PsOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
};
PsOut main(float4 pos : SV_Position) {
    PsOut o;
    o.rt0 = float4(64.0/255.0, 88.0/255.0, 100.0/255.0, 76.0/255.0);
    o.rt1 = float4(228.0/255.0, 52.0/255.0, 204.0/255.0, 152.0/255.0);
    o.rt2 = float4(52.0/255.0, 240.0/255.0, 88.0/255.0, 12.0/255.0);
    o.rt3 = float4(192.0/255.0, 116.0/255.0, 216.0/255.0, 88.0/255.0);
    return o;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry875_mrt_vs",
        VS_SRC,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps1_spv, ps1_b) = compile_hlsl_stage(
        "entry875_mrt_ps1",
        PS_DRAW1_SRC,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps2_spv, ps2_b) = compile_hlsl_stage(
        "entry875_mrt_ps2",
        PS_DRAW2_SRC,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const VB1_ID: u64 = 3001;
    const VB2_ID: u64 = 3002;
    const RT_IDS: [u64; 4] = [3010, 3011, 3012, 3013];
    const RB_IDS: [u64; 4] = [3020, 3021, 3022, 3023];
    const PSO1_ID: u64 = 3101;
    const PSO2_ID: u64 = 3102;

    // Draw 1 covers [0..48, 0..48], Draw 2 covers [16..64, 16..64].
    // This produces 4 distinct regions: background, Draw 1 only, Draw 2 only, and Draw 1 + Draw 2.
    let mut vb1_bytes = Vec::new();
    push_rect_pos3_quad(&mut vb1_bytes, 0, 0, 48, 48);
    let mut vb2_bytes = Vec::new();
    push_rect_pos3_quad(&mut vb2_bytes, 16, 16, 64, 64);

    let rb_pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(rb_pitch * IMG_H);

    let mut resources = vec![
        make_buffer_spec(VB1_ID, vb1_bytes.len() as u64, true, false),
        make_buffer_spec(VB2_ID, vb2_bytes.len() as u64, true, false),
    ];
    for &rt_id in &RT_IDS {
        resources.push(make_tex2d_spec(
            rt_id,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ));
    }
    for &rb_id in &RB_IDS {
        resources.push(make_buffer_spec(rb_id, rb_size, false, true));
    }

    let make_mrt_pso = |id: u64,
                        ps_spv: Vec<u32>,
                        ps_b: &[D3d12ExecShaderBindingSpec],
                        rt2_op: u32,
                        rt3_op: u32| {
        let mut pso = base_gfx_pso(
            id,
            vs_spv.clone(),
            Some(ps_spv),
            merge_bindings(&[&vs_b, ps_b]),
            vec![("POSITION".to_string(), 0, 0)],
            vec![D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            }],
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        pso.num_rts = 4;
        pso.rtv_formats[0..4].fill(DXGI_FORMAT_R8G8B8A8_UNORM);

        // RT0: Additive (ONE / ONE, ADD, ALL)
        pso.blend_enable[0] = true;
        pso.src_blend[0] = D3D12_BLEND_ONE;
        pso.dst_blend[0] = D3D12_BLEND_ONE;
        pso.blend_op[0] = D3D12_BLEND_OP_ADD;
        pso.src_blend_alpha[0] = D3D12_BLEND_ONE;
        pso.dst_blend_alpha[0] = D3D12_BLEND_ONE;
        pso.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;
        pso.write_mask[0] = D3D12_COLOR_WRITE_ENABLE_ALL;

        // RT1: BLEND_FACTOR / INV_BLEND_FACTOR (ADD, ALL)
        pso.blend_enable[1] = true;
        pso.src_blend[1] = D3D12_BLEND_BLEND_FACTOR;
        pso.dst_blend[1] = D3D12_BLEND_INV_BLEND_FACTOR;
        pso.blend_op[1] = D3D12_BLEND_OP_ADD;
        pso.src_blend_alpha[1] = D3D12_BLEND_BLEND_FACTOR;
        pso.dst_blend_alpha[1] = D3D12_BLEND_INV_BLEND_FACTOR;
        pso.blend_op_alpha[1] = D3D12_BLEND_OP_ADD;
        pso.write_mask[1] = D3D12_COLOR_WRITE_ENABLE_ALL;

        // RT2: SUBTRACT (Draw 1) / REV_SUBTRACT (Draw 2) with RED | BLUE write mask only.
        pso.blend_enable[2] = true;
        pso.src_blend[2] = D3D12_BLEND_ONE;
        pso.dst_blend[2] = D3D12_BLEND_ONE;
        pso.blend_op[2] = rt2_op;
        pso.src_blend_alpha[2] = D3D12_BLEND_ONE;
        pso.dst_blend_alpha[2] = D3D12_BLEND_ONE;
        pso.blend_op_alpha[2] = rt2_op;
        pso.write_mask[2] = D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_BLUE;

        // RT3: MIN (Draw 1) / MAX (Draw 2), ALL.
        pso.blend_enable[3] = true;
        pso.src_blend[3] = D3D12_BLEND_ONE;
        pso.dst_blend[3] = D3D12_BLEND_ONE;
        pso.blend_op[3] = rt3_op;
        pso.src_blend_alpha[3] = D3D12_BLEND_ONE;
        pso.dst_blend_alpha[3] = D3D12_BLEND_ONE;
        pso.blend_op_alpha[3] = rt3_op;
        pso.write_mask[3] = D3D12_COLOR_WRITE_ENABLE_ALL;

        pso
    };

    let pso1 = make_mrt_pso(
        PSO1_ID,
        ps1_spv,
        &ps1_b,
        D3D12_BLEND_OP_SUBTRACT,
        D3D12_BLEND_OP_MIN,
    );
    let pso2 = make_mrt_pso(
        PSO2_ID,
        ps2_spv,
        &ps2_b,
        D3D12_BLEND_OP_REV_SUBTRACT,
        D3D12_BLEND_OP_MAX,
    );

    let clear_colors: [[f32; 4]; 4] = [
        [24.0 / 255.0, 52.0 / 255.0, 76.0 / 255.0, 100.0 / 255.0],
        [204.0 / 255.0, 100.0 / 255.0, 52.0 / 255.0, 255.0 / 255.0],
        [116.0 / 255.0, 180.0 / 255.0, 76.0 / 255.0, 228.0 / 255.0],
        [128.0 / 255.0, 76.0 / 255.0, 180.0 / 255.0, 128.0 / 255.0],
    ];
    let blend_factor: [f32; 4] = [0.25, 0.50, 0.75, 1.00];

    let mut commands = Vec::new();
    for (i, &rt_id) in RT_IDS.iter().enumerate() {
        commands.push(barrier_cmd(
            rt_id,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ));
        commands.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_colors[i],
            rects: Vec::new(),
        });
    }
    commands.extend([
        D3d12ExecCommand::SetRenderTargets {
            rtvs: RT_IDS
                .iter()
                .map(|&rt_id| D3d12ExecRenderTarget {
                    resource_id: rt_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                })
                .collect(),
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetBlendFactor(blend_factor),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB1_ID, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO1_ID,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB2_ID, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO2_ID,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ]);
    for i in 0..4 {
        commands.push(barrier_cmd(
            RT_IDS[i],
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ));
        commands.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IDS[i],
            dst_offset: 0,
            row_pitch: rb_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RT_IDS[i],
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let uploads: [(u64, &[u8]); 2] = [(VB1_ID, &vb1_bytes), (VB2_ID, &vb2_bytes)];
    let readback_reqs: Vec<(u64, usize)> =
        RB_IDS.iter().map(|&id| (id, rb_size as usize)).collect();

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &readback_reqs,
            &[pso1, pso2],
            &[],
            &commands,
            None,
        )
        .expect("execute_batch mrt_indep_blend");

    let draw1_src: [[f32; 4]; 4] = [
        [76.0 / 255.0, 64.0 / 255.0, 52.0 / 255.0, 40.0 / 255.0],
        [52.0 / 255.0, 204.0 / 255.0, 152.0 / 255.0, 100.0 / 255.0],
        [216.0 / 255.0, 24.0 / 255.0, 228.0 / 255.0, 36.0 / 255.0],
        [64.0 / 255.0, 152.0 / 255.0, 100.0 / 255.0, 204.0 / 255.0],
    ];
    let draw2_src: [[f32; 4]; 4] = [
        [64.0 / 255.0, 88.0 / 255.0, 100.0 / 255.0, 76.0 / 255.0],
        [228.0 / 255.0, 52.0 / 255.0, 204.0 / 255.0, 152.0 / 255.0],
        [52.0 / 255.0, 240.0 / 255.0, 88.0 / 255.0, 12.0 / 255.0],
        [192.0 / 255.0, 116.0 / 255.0, 216.0 / 255.0, 88.0 / 255.0],
    ];

    let apply_draw = |rt_idx: usize, dst: [f32; 4], src: [f32; 4], is_draw2: bool| -> [f32; 4] {
        let mut out = dst;
        for ch in 0..4 {
            let val = match rt_idx {
                0 => (src[ch] + dst[ch]).clamp(0.0, 1.0),
                1 => {
                    let bf = blend_factor[ch];
                    (src[ch] * bf + dst[ch] * (1.0 - bf)).clamp(0.0, 1.0)
                }
                2 => {
                    if ch == 1 || ch == 3 {
                        // Write mask RED|BLUE (0x5): G and A must never change.
                        dst[ch]
                    } else if is_draw2 {
                        (dst[ch] - src[ch]).clamp(0.0, 1.0)
                    } else {
                        (src[ch] - dst[ch]).clamp(0.0, 1.0)
                    }
                }
                _ => {
                    if is_draw2 {
                        src[ch].max(dst[ch])
                    } else {
                        src[ch].min(dst[ch])
                    }
                }
            };
            // Quantize to UNORM8 between draws to match hardware render target storage.
            out[ch] = f32::from(unorm8(val)) / 255.0;
        }
        out
    };

    let mut total_pixels = 0u32;
    let mut max_diff = 0u8;
    for rt_idx in 0..4 {
        let img = find_rb(&res.readback_buffers, RB_IDS[rt_idx]);
        let clear_q = clear_colors[rt_idx].map(|c| f32::from(unorm8(c)) / 255.0);
        for y in 0..IMG_H {
            for x in 0..IMG_W {
                let in1 = x < 48 && y < 48;
                let in2 = x >= 16 && y >= 16;
                let mut cur = clear_q;
                if in1 {
                    cur = apply_draw(rt_idx, cur, draw1_src[rt_idx], false);
                }
                if in2 {
                    cur = apply_draw(rt_idx, cur, draw2_src[rt_idx], true);
                }
                let expected = cur.map(unorm8);
                let got = read_rgba8(img, rb_pitch, x, y);
                let diff = max_rgba_diff(got, expected);
                max_diff = max_diff.max(diff);
                assert!(
                    diff <= 1,
                    "mrt_indep_blend RT{rt_idx} pixel ({x},{y}) in1={in1} in2={in2} mismatch: got={got:?} expected={expected:?} diff={diff}"
                );
                // Explicitly verify RT2 write mask preserved G and A exactly at clear values.
                if rt_idx == 2 {
                    assert_eq!(
                        got[1],
                        unorm8(clear_colors[2][1]),
                        "RT2 GREEN leaked past RED|BLUE write mask at ({x},{y})"
                    );
                    assert_eq!(
                        got[3],
                        unorm8(clear_colors[2][3]),
                        "RT2 ALPHA leaked past RED|BLUE write mask at ({x},{y})"
                    );
                }
                total_pixels += 1;
            }
        }
    }
    eprintln!(
        "[entry875] mrt_indep_blend PASS on `{}`: pixels={total_pixels}/16384 across 4 MRTs, max_diff={max_diff} LSB",
        caps.device_name
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, "mrt_indep_blend");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Compute-Driven Skeletal Vertex Skinning -> Indexed 3D Mesh Draw
// ============================================================================

#[derive(Clone, Copy)]
struct SkinInputVertex {
    pos: [f32; 4],
    weights_indices: [f32; 4], // (w0, w1, bone_idx0, bone_idx1)
    color: [f32; 4],
}

fn mat4_mul_vec4_rows(m: &[[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2] + m[0][3] * v[3],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2] + m[1][3] * v[3],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2] + m[2][3] * v[3],
        m[3][0] * v[0] + m[3][1] * v[1] + m[3][2] * v[2] + m[3][3] * v[3],
    ]
}

#[test]
fn entry875_compute_vertex_skinning_indexed_draw_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("compute_skinning") else {
        return;
    };

    // Two distinct 3D bone matrices (row vectors):
    // Bone 0: 90-degree CCW rotation in XY + scale 0.5 + translate (-0.25, +0.25, 0.0)
    let bone0: [[f32; 4]; 4] = [
        [0.0, -0.5, 0.0, -0.25],
        [0.5, 0.0, 0.0, 0.25],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    // Bone 1: scale 0.5 in XY + translate (+0.25, -0.25, 0.0)
    let bone1: [[f32; 4]; 4] = [
        [0.5, 0.0, 0.0, 0.25],
        [0.0, 0.5, 0.0, -0.25],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let bones = [bone0, bone1];

    // Check skinned coordinates for each vertex:
    // Quad A (pure Bone 0, solid red-orange):
    //   v0: pos=( 1.0,  1.0, 0.5, 1.0), w=(1,0) -> (-0.75,  0.75, 0.5, 1.0)
    //   v1: pos=( 1.0,  0.0, 0.5, 1.0), w=(1,0) -> (-0.25,  0.75, 0.5, 1.0)
    //   v2: pos=( 0.0,  1.0, 0.5, 1.0), w=(1,0) -> (-0.75,  0.25, 0.5, 1.0)
    //   v3: pos=( 0.0,  0.0, 0.5, 1.0), w=(1,0) -> (-0.25,  0.25, 0.5, 1.0)
    // Quad B (50/50 blended Bone 0 + Bone 1, solid cyan-green):
    //   Avg(x, y) = (0.25*(x - y), 0.25*(x + y))
    //   To get ( 0.25, -0.25): x - y =  1.0, x + y = -1.0 -> x =  0.0, y = -1.0
    //   To get ( 0.75, -0.25): x - y =  3.0, x + y = -1.0 -> x =  1.0, y = -2.0
    //   To get ( 0.25, -0.75): x - y =  1.0, x + y = -3.0 -> x = -1.0, y = -2.0
    //   To get ( 0.75, -0.75): x - y =  3.0, x + y = -3.0 -> x =  0.0, y = -3.0
    // Quad C (pure Bone 1, solid blue-violet):
    //   Bone1(x, y) = (0.5*x + 0.25, 0.5*y - 0.25)
    //   To get ( 0.25,  0.75): x = 0.0, y = 2.0
    //   To get ( 0.75,  0.75): x = 1.0, y = 2.0
    //   To get ( 0.25,  0.25): x = 0.0, y = 1.0
    //   To get ( 0.75,  0.25): x = 1.0, y = 1.0
    let col_a = [0.90f32, 0.25, 0.15, 1.0];
    let col_b = [0.15f32, 0.85, 0.45, 1.0];
    let col_c = [0.20f32, 0.35, 0.95, 1.0];

    let input_verts = [
        // Quad A: 100% Bone 0
        SkinInputVertex {
            pos: [1.0, 1.0, 0.5, 1.0],
            weights_indices: [1.0, 0.0, 0.0, 1.0],
            color: col_a,
        },
        SkinInputVertex {
            pos: [1.0, 0.0, 0.5, 1.0],
            weights_indices: [1.0, 0.0, 0.0, 1.0],
            color: col_a,
        },
        SkinInputVertex {
            pos: [0.0, 1.0, 0.5, 1.0],
            weights_indices: [1.0, 0.0, 0.0, 1.0],
            color: col_a,
        },
        SkinInputVertex {
            pos: [0.0, 0.0, 0.5, 1.0],
            weights_indices: [1.0, 0.0, 0.0, 1.0],
            color: col_a,
        },
        // Quad B: 50% Bone 0 + 50% Bone 1
        SkinInputVertex {
            pos: [0.0, -1.0, 0.5, 1.0],
            weights_indices: [0.5, 0.5, 0.0, 1.0],
            color: col_b,
        },
        SkinInputVertex {
            pos: [1.0, -2.0, 0.5, 1.0],
            weights_indices: [0.5, 0.5, 0.0, 1.0],
            color: col_b,
        },
        SkinInputVertex {
            pos: [-1.0, -2.0, 0.5, 1.0],
            weights_indices: [0.5, 0.5, 0.0, 1.0],
            color: col_b,
        },
        SkinInputVertex {
            pos: [0.0, -3.0, 0.5, 1.0],
            weights_indices: [0.5, 0.5, 0.0, 1.0],
            color: col_b,
        },
        // Quad C: 100% Bone 1
        SkinInputVertex {
            pos: [0.0, 2.0, 0.5, 1.0],
            weights_indices: [0.0, 1.0, 0.0, 1.0],
            color: col_c,
        },
        SkinInputVertex {
            pos: [1.0, 2.0, 0.5, 1.0],
            weights_indices: [0.0, 1.0, 0.0, 1.0],
            color: col_c,
        },
        SkinInputVertex {
            pos: [0.0, 1.0, 0.5, 1.0],
            weights_indices: [0.0, 1.0, 0.0, 1.0],
            color: col_c,
        },
        SkinInputVertex {
            pos: [1.0, 1.0, 0.5, 1.0],
            weights_indices: [0.0, 1.0, 0.0, 1.0],
            color: col_c,
        },
    ];

    let indices_u16: [u16; 18] = [
        0, 1, 2, 1, 3, 2, // Quad A
        4, 5, 6, 5, 7, 6, // Quad B
        8, 9, 10, 9, 11, 10, // Quad C
    ];

    // CPU reference skinning
    let mut cpu_skinned: Vec<([f32; 4], [f32; 4])> = Vec::with_capacity(input_verts.len());
    for v in &input_verts {
        let w0 = v.weights_indices[0];
        let w1 = v.weights_indices[1];
        let i0 = v.weights_indices[2] as usize;
        let i1 = v.weights_indices[3] as usize;
        let p0 = mat4_mul_vec4_rows(&bones[i0], v.pos);
        let p1 = mat4_mul_vec4_rows(&bones[i1], v.pos);
        let pos = [
            p0[0] * w0 + p1[0] * w1,
            p0[1] * w0 + p1[1] * w1,
            p0[2] * w0 + p1[2] * w1,
            1.0,
        ];
        cpu_skinned.push((pos, v.color));
    }

    const CS_SRC: &str = r#"
struct SkinIn {
    float4 pos;
    float4 weights_indices;
    float4 color;
};
struct SkinOut {
    float4 pos;
    float4 color;
};
cbuffer BonePalette : register(b0) {
    float4 b0_r0;
    float4 b0_r1;
    float4 b0_r2;
    float4 b0_r3;
    float4 b1_r0;
    float4 b1_r1;
    float4 b1_r2;
    float4 b1_r3;
};
StructuredBuffer<SkinIn> inVerts : register(t0);
RWStructuredBuffer<SkinOut> outVerts : register(u0);

float4 mulBone0(float4 p) {
    return float4(dot(b0_r0, p), dot(b0_r1, p), dot(b0_r2, p), dot(b0_r3, p));
}
float4 mulBone1(float4 p) {
    return float4(dot(b1_r0, p), dot(b1_r1, p), dot(b1_r2, p), dot(b1_r3, p));
}

[numthreads(12, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= 12) {
        return;
    }
    SkinIn v = inVerts[i];
    float w0 = v.weights_indices.x;
    float w1 = v.weights_indices.y;
    int i0 = (int)v.weights_indices.z;
    int i1 = (int)v.weights_indices.w;
    float4 p0 = (i0 == 0) ? mulBone0(v.pos) : mulBone1(v.pos);
    float4 p1 = (i1 == 0) ? mulBone0(v.pos) : mulBone1(v.pos);
    SkinOut o;
    o.pos = float4(p0.xyz * w0 + p1.xyz * w1, 1.0);
    o.color = v.color;
    outVerts[i] = o;
}
"#;

    const VS_SRC: &str = r#"
struct VsIn {
    float4 pos : POSITION;
    float4 color : COLOR;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 color : COLOR;
};
VsOut main(VsIn v) {
    VsOut o;
    o.pos = v.pos;
    o.color = v.color;
    return o;
}
"#;

    const PS_SRC: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 color : COLOR;
};
float4 main(PsIn i) : SV_Target {
    return i.color;
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry875_skin_cs",
        CS_SRC,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry875_skin_vs",
        VS_SRC,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry875_skin_ps",
        PS_SRC,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const CB_BONES_ID: u64 = 4001;
    const UP_IN_VB_ID: u64 = 4002;
    const DEV_IN_VB_ID: u64 = 4003;
    const DEV_SKINNED_VB_ID: u64 = 4004;
    const UP_IB_ID: u64 = 4005;
    const DEV_IB_ID: u64 = 4006;
    const RT_ID: u64 = 4007;
    const RB_IMG_ID: u64 = 4008;
    const RB_VB_ID: u64 = 4009;
    const CS_PSO_ID: u64 = 4101;
    const GFX_PSO_ID: u64 = 4102;

    let mut cb_bytes = Vec::with_capacity(256);
    for bone in &bones {
        for row in bone {
            for &f in row {
                cb_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
    }
    cb_bytes.resize(256, 0);

    let mut in_vb_bytes = Vec::with_capacity(input_verts.len() * 48);
    for v in &input_verts {
        for f in v
            .pos
            .iter()
            .chain(v.weights_indices.iter())
            .chain(v.color.iter())
        {
            in_vb_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    let skinned_vb_size = (input_verts.len() * 32) as u64;

    let mut ib_bytes = Vec::with_capacity(indices_u16.len() * 2);
    for &idx in &indices_u16 {
        ib_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    let rb_pitch = aligned_pitch(IMG_W * 4);
    let rb_img_size = u64::from(rb_pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(CB_BONES_ID, 256, true, false),
        make_buffer_spec(UP_IN_VB_ID, in_vb_bytes.len() as u64, true, false),
        make_buffer_spec(DEV_IN_VB_ID, in_vb_bytes.len() as u64, false, false),
        make_buffer_spec(DEV_SKINNED_VB_ID, skinned_vb_size, false, false),
        make_buffer_spec(UP_IB_ID, ib_bytes.len() as u64, true, false),
        make_buffer_spec(DEV_IB_ID, ib_bytes.len() as u64, false, false),
        make_tex2d_spec(
            RT_ID,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_IMG_ID, rb_img_size, false, true),
        make_buffer_spec(RB_VB_ID, skinned_vb_size, false, true),
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: CS_PSO_ID,
        cs_spirv: cs_spv,
        bindings: cs_b.clone(),
    };
    let gfx_pso = base_gfx_pso(
        GFX_PSO_ID,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let b_cb0 = find_binding(&cs_b, &[0], 0);
    let b_t0 = find_binding(&cs_b, &[2], 0);
    let b_u0 = find_binding(&cs_b, &[4], 0);

    let cs_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: b_cb0.spirv_binding,
            kind: b_cb0.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: CB_BONES_ID,
                offset: 0,
                size: 256,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_t0.spirv_binding,
            kind: b_t0.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: DEV_IN_VB_ID,
                offset: 0,
                size: in_vb_bytes.len() as u64,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_u0.spirv_binding,
            kind: b_u0.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: DEV_SKINNED_VB_ID,
                offset: 0,
                size: skinned_vb_size,
            },
        },
    ];

    let clear_bg = [0.08f32, 0.10, 0.14, 1.0];
    let commands = vec![
        barrier_cmd(
            DEV_IN_VB_ID,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            DEV_IB_ID,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: DEV_IN_VB_ID,
            dst_offset: 0,
            src_id: UP_IN_VB_ID,
            src_offset: 0,
            num_bytes: in_vb_bytes.len() as u64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: DEV_IB_ID,
            dst_offset: 0,
            src_id: UP_IB_ID,
            src_offset: 0,
            num_bytes: ib_bytes.len() as u64,
        },
        barrier_cmd(
            DEV_IN_VB_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            DEV_IB_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_INDEX_BUFFER,
        ),
        barrier_cmd(
            DEV_SKINNED_VB_ID,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: CS_PSO_ID,
            bindings: cs_bindings,
            x: 1,
            y: 1,
            z: 1,
        },
        // Critical synchronization barrier: UAV compute write -> vertex buffer input read.
        barrier_cmd(
            DEV_SKINNED_VB_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_bg,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(DEV_SKINNED_VB_ID, 0, 32)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((DEV_IB_ID, 0, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: GFX_PSO_ID,
            bindings: Vec::new(),
            index_count: indices_u16.len() as u32,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IMG_ID,
            dst_offset: 0,
            row_pitch: rb_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            DEV_SKINNED_VB_ID,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_VB_ID,
            dst_offset: 0,
            src_id: DEV_SKINNED_VB_ID,
            src_offset: 0,
            num_bytes: skinned_vb_size,
        },
    ];

    let uploads: [(u64, &[u8]); 3] = [
        (CB_BONES_ID, &cb_bytes),
        (UP_IN_VB_ID, &in_vb_bytes),
        (UP_IB_ID, &ib_bytes),
    ];

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &[
                (RB_IMG_ID, rb_img_size as usize),
                (RB_VB_ID, skinned_vb_size as usize),
            ],
            &[gfx_pso],
            &[cs_pso],
            &commands,
            None,
        )
        .expect("execute_batch compute_skinning");

    // 1. Verify exact float parity of all 12 skinned output vertices.
    let vb_rb = find_rb(&res.readback_buffers, RB_VB_ID);
    for (vi, (exp_pos, exp_col)) in cpu_skinned.iter().enumerate() {
        let base = vi * 32;
        let mut got_pos = [0.0f32; 4];
        let mut got_col = [0.0f32; 4];
        for ch in 0..4 {
            let p_off = base + ch * 4;
            let c_off = base + 16 + ch * 4;
            got_pos[ch] = f32::from_le_bytes(vb_rb[p_off..p_off + 4].try_into().unwrap());
            got_col[ch] = f32::from_le_bytes(vb_rb[c_off..c_off + 4].try_into().unwrap());
            assert!(
                (got_pos[ch] - exp_pos[ch]).abs() < 1e-5,
                "skinned vertex {vi} pos[{ch}] mismatch: got={} expected={}",
                got_pos[ch],
                exp_pos[ch]
            );
            assert!(
                (got_col[ch] - exp_col[ch]).abs() < 1e-5,
                "skinned vertex {vi} col[{ch}] mismatch: got={} expected={}",
                got_col[ch],
                exp_col[ch]
            );
        }
    }

    // 2. Verify exact 4096/4096 rendered pixel parity.
    // NDC to pixel mapping (64x64):
    //   Quad A: x in [-0.75, -0.25] -> px [8..24],  y in [+0.25, +0.75] -> py [8..24]
    //   Quad B: x in [+0.25, +0.75] -> px [40..56], y in [-0.75, -0.25] -> py [40..56]
    //   Quad C: x in [+0.25, +0.75] -> px [40..56], y in [+0.25, +0.75] -> py [8..24]
    let img = find_rb(&res.readback_buffers, RB_IMG_ID);
    let bg_u8 = clear_bg.map(unorm8);
    let col_a_u8 = col_a.map(unorm8);
    let col_b_u8 = col_b.map(unorm8);
    let col_c_u8 = col_c.map(unorm8);

    let mut matched = 0u32;
    let mut max_diff = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let expected = if (8..24).contains(&x) && (8..24).contains(&y) {
                col_a_u8
            } else if (40..56).contains(&x) && (40..56).contains(&y) {
                col_b_u8
            } else if (40..56).contains(&x) && (8..24).contains(&y) {
                col_c_u8
            } else {
                bg_u8
            };
            let got = read_rgba8(img, rb_pitch, x, y);
            let diff = max_rgba_diff(got, expected);
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 1,
                "compute_skinning pixel ({x},{y}) mismatch: got={got:?} expected={expected:?} diff={diff}"
            );
            matched += 1;
        }
    }
    eprintln!(
        "[entry875] compute_skinning PASS on `{}`: verts=12/12, pixels={matched}/{}, max_diff={max_diff} LSB (2-bone CS -> UAV->VB barrier -> indexed draw)",
        caps.device_name,
        IMG_W * IMG_H
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, "compute_skinning");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
