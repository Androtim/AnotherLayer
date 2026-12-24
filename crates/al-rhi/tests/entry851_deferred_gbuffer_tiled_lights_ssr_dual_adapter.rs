//! Entry #851: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **4-MRT Deferred G-Buffer (`RGBA8` Albedo+Metallic, `RGBA16F` Normal+Roughness,
//!    `R11G11B10F` Emissive, `RGBA16F` WorldPos+AO, `D32F` Depth) -> Compute Tiled
//!    16-Point-Light Deferred Shading (`entry851_deferred_4mrt_gbuffer_tiled_16_point_lights_dual_adapter`):**
//!    - Graphics Pass 1 (`vs_5_0` + `ps_5_0`) renders a multi-object 3D scene (backdrop plane plus
//!      4 overlapping 3D objects at distinct depths with depth test `LESS` and depth write ON)
//!      into 4 simultaneous color render targets (`R8G8B8A8_UNORM`, `R16G16B16A16_FLOAT`,
//!      `R11G11B10_FLOAT`, `R16G16B16A16_FLOAT`) and `R32_TYPELESS` (`D32_FLOAT` DSV / `R32_FLOAT`
//!      SRV).
//!    - Compute Pass 2 (`cs_5_0`, `8x8` tiles = 64 tiles) reduces per-tile depth min/max in
//!      `groupshared` memory, culls 16 point lights against each tile's world AABB and depth range
//!      into a `groupshared` light list via `InterlockedAdd`, records per-tile culled light counts,
//!      and shades every pixel with diffuse + specular PBR lighting, AO, and `R11G11B10F` emissive.
//!    - Verifies exact 64-tile light-culling counts, depth occlusion across overlapping objects,
//!      all `4096/4096` pixels against the CPU reference (`max_lsb <= 1`), and strict zero-leak
//!      teardown.
//!
//! 2. **Screen-Space Reflections (SSR) 4-Level Hi-Z Min-Z Depth Pyramid Raymarch + Bilateral
//!    Depth-Aware Blur (`entry851_ssr_hiz_4level_raymarch_bilateral_blur_dual_adapter`):**
//!    - Compute Pass 1 (`cs_5_0`) synthesizes a `64x64` scene with a 4-band emissive wall, a close
//!      foreground pillar occluder (`z = 0.22`), and a sloping reflective floor with alternating
//!      mirror (`roughness = 0.08`) and semi-rough (`roughness = 0.42`) strips into `RGBA16F`
//!      scene color, `RGBA16F` normal+roughness, and mip 0 of a 4-mip `R32_FLOAT` Hi-Z texture.
//!    - Compute Pass 2 (`cs_5_0`, 3 dispatches with explicit UAV barriers) builds the 4-level
//!      min-Z depth pyramid (`64x64 -> 32x32 -> 16x16 -> 8x8`).
//!    - Compute Pass 3 (`cs_5_0`) performs hierarchical Hi-Z SSR raymarching (coarse cell skipping
//!      up to mip 3, refinement down to mip 0, thickness hit test) into `RGBA16F` raw reflections
//!      and accumulates hit + Hi-Z coarse-skip counters.
//!    - Compute Pass 4 (`cs_5_0`) runs a 5x5 bilateral depth-aware + normal-aware blur (sharp on
//!      mirror strips, wider on rough strips, edge-stopped across the pillar depth discontinuity)
//!      and composites into `64x64` `R8G8B8A8_UNORM`.
//!    - Verifies `hiz_coarse_skips > 0`, exact hit counters, zero pillar bleed, all `4096/4096`
//!      pixels against the CPU reference (`max_lsb <= 1`), and strict zero-leak teardown.
//!
//! 3. **Compute Procedural Terrain Heightmap (`R32F`) + Normal Map (`RGBA16F`) -> Frustum-Culled
//!    Instanced Patch Mesh Rendering (`DrawIndirect` with Count Buffer) + Exponential Height Fog
//!    (`entry851_compute_terrain_heightmap_instanced_patches_frustum_cull_fog_dual_adapter`):**
//!    - Compute Pass 1 (`cs_5_0`) generates a `64x64` analytic multi-octave `R32_FLOAT` terrain
//!      heightmap.
//!    - Compute Pass 2 (`cs_5_0`) computes finite-difference surface normals + elevation into a
//!      `64x64` `R16G16B16A16_FLOAT` normal map.
//!    - Compute Pass 3 (`cs_5_0`) frustum-culls 20 candidate terrain patches (16 visible in a 4x4
//!      grid, 4 outside the frustum), compacts surviving `PatchInstance` records, and writes
//!      `DrawInstanced` indirect arguments (`vertex_count = 96, instance_count = 16`) plus the
//!      indirect draw count (`1`).
//!    - Graphics Pass 4 (`vs_5_0` + `ps_5_0`) executes `DrawIndirect` with `count_buf_id`: the
//!      vertex shader fetches `gHeightmap` per vertex (`SampleLevel`) to displace elevation and
//!      depth (`D32_FLOAT`), and the pixel shader lights each pixel with `gNormalMap`, elevation
//!      biome coloring, and exponential height fog into `64x64` `R8G8B8A8_UNORM`.
//!    - Verifies exact heightmap readback, frustum-culled indirect args (`[96, 16, 0, 0]`,
//!      `count == 1`), all `4096/4096` pixels against the CPU reference (`max_lsb <= 1`), and
//!      strict zero-leak teardown.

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
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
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
    let base = if cfg!(windows) && Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry851")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry851_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry851 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
    };
    eprintln!(
        "[entry851] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry851 skip] {label}: executor init failed ({e:?})");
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

fn make_buffer_spec(
    id: u64,
    size_bytes: u64,
    is_upload: bool,
    is_readback: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes,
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

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_formats: [u32; 8],
    num_rts: u32,
    dsv_format: u32,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
) -> D3d12ExecGraphicsPsoSpec {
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
        depth_enable,
        depth_write,
        depth_func,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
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
        num_rts,
        rtv_formats,
        dsv_format,
    }
}

fn barrier_cmd(resource_id: u64, before: u32, after: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::ResourceBarrier {
        resource_id,
        before,
        after,
    }
}

fn uav_barrier_cmd(resource_id: u64) -> D3d12ExecCommand {
    barrier_cmd(
        resource_id,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )
}

fn storage_buf_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    offset: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset,
            size,
        },
    }
}

fn inline_cbv_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    words: Vec<u32>,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::InlineConstants { words },
    }
}

fn tex2d_srv_slot_mips(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    most_detailed_mip: u32,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip,
            mip_levels,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn tex2d_srv_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    tex2d_srv_slot_mips(slot, stages, resource_id, 0, 1, dxgi_format)
}

fn tex2d_uav_slot_mip(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    mip_slice: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        },
    }
}

fn tex2d_uav_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
) -> D3d12ExecBoundSlot {
    tex2d_uav_slot_mip(slot, stages, resource_id, 0)
}

fn sampler_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    filter: u32,
    address_mode: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u: address_mode,
            address_v: address_mode,
            address_w: address_mode,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D12_COMPARISON_FUNC_NEVER,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 16.0,
        },
    }
}

fn push_f32s(buf: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_u32s(buf: &mut Vec<u8>, vals: &[u32]) {
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn read_u32(bytes: &[u8], index: usize) -> u32 {
    let off = index * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_f32_tex(bytes: &[u8], pitch: u32, x: u32, y: u32) -> f32 {
    let off = (y * pitch + x * 4) as usize;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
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

fn quantize_unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

fn rgba_f32_to_u8(c: [f32; 4]) -> [u8; 4] {
    [
        quantize_unorm8(c[0]),
        quantize_unorm8(c[1]),
        quantize_unorm8(c[2]),
        quantize_unorm8(c[3]),
    ]
}

fn max_rgba_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .max(a[3].abs_diff(b[3]))
}

/// Round an IEEE-754 f32 to IEEE-754 binary16 (round-to-nearest-even) and back to f32,
/// matching `DXGI_FORMAT_R16G16B16A16_FLOAT` storage quantization on the GPU.
fn round_f32_via_f16(v: f32) -> f32 {
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    let h: u16 = if exp == 0xFF {
        if mant != 0 {
            (sign | 0x7E00) as u16
        } else {
            (sign | 0x7C00) as u16
        }
    } else {
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            (sign | 0x7C00) as u16
        } else if new_exp <= 0 {
            if new_exp < -10 {
                sign as u16
            } else {
                let m = (mant | 0x0080_0000) >> (1 - new_exp);
                let round_bit = 1u32 << 12;
                let rounded = (m + round_bit - 1 + ((m >> 13) & 1)) >> 13;
                (sign | rounded) as u16
            }
        } else {
            let round_bit = 1u32 << 12;
            let rounded = mant + round_bit - 1 + ((mant >> 13) & 1);
            if rounded >= 0x0080_0000 {
                let e = new_exp + 1;
                if e >= 31 {
                    (sign | 0x7C00) as u16
                } else {
                    (sign | ((e as u32) << 10)) as u16
                }
            } else {
                (sign | ((new_exp as u32) << 10) | (rounded >> 13)) as u16
            }
        }
    };

    let s = u32::from(h & 0x8000) << 16;
    let e = u32::from((h >> 10) & 0x1F);
    let m = u32::from(h & 0x03FF);
    let f_bits = if e == 0 {
        if m == 0 {
            s
        } else {
            let mut mm = m;
            let mut ee = 127 - 14;
            while (mm & 0x0400) == 0 {
                mm <<= 1;
                ee -= 1;
            }
            mm &= 0x03FF;
            s | (ee << 23) | (mm << 13)
        }
    } else if e == 31 {
        s | 0x7F80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(f_bits)
}

fn round_unorm8(v: f32) -> f32 {
    f32::from(quantize_unorm8(v)) / 255.0
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-8 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry851 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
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
}

// =============================================================================
// Test 1: 4-MRT Deferred G-Buffer (Albedo+Metallic RGBA8, Normal+Roughness
//         RGBA16F, Emissive R11G11B10F, WorldPos+AO RGBA16F, Depth D32F)
//         -> Compute Tiled 16-Point-Light Deferred Shading
// =============================================================================

#[test]
fn entry851_deferred_4mrt_gbuffer_tiled_16_point_lights_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("deferred_4mrt_tiled_lights") else {
        return;
    };

    struct SceneQuad {
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
        depth_z: f32,
        world_z: f32,
        albedo: [f32; 3],
        metallic: f32,
        normal: [f32; 3],
        roughness: f32,
        emissive: [f32; 3], // exact dyadic fractions for lossless R11G11B10F
        ao: f32,
    }

    let quads = [
        // Backdrop plane covering entire 64x64 viewport at z = 0.80
        SceneQuad {
            x0: 0,
            y0: 0,
            x1: 64,
            y1: 64,
            depth_z: 0.80,
            world_z: 0.0,
            albedo: [0.32, 0.36, 0.42],
            metallic: 0.10,
            normal: [0.0, 0.0, 1.0],
            roughness: 0.65,
            emissive: [0.0, 0.0, 0.0],
            ao: 0.85,
        },
        // Object A: Metallic brass pillar
        SceneQuad {
            x0: 8,
            y0: 8,
            x1: 28,
            y1: 30,
            depth_z: 0.45,
            world_z: 1.0,
            albedo: [0.85, 0.65, 0.25],
            metallic: 0.85,
            normal: normalize3([0.25, 0.15, 0.95]),
            roughness: 0.25,
            emissive: [0.0, 0.0, 0.0],
            ao: 0.95,
        },
        // Object B: Emissive cyan-green core (closer depth_z=0.30, overlaps Object A!)
        SceneQuad {
            x0: 20,
            y0: 18,
            x1: 38,
            y1: 36,
            depth_z: 0.30,
            world_z: 1.6,
            albedo: [0.20, 0.55, 0.80],
            metallic: 0.20,
            normal: normalize3([-0.20, 0.25, 0.95]),
            roughness: 0.35,
            emissive: [0.125, 0.50, 0.25],
            ao: 1.0,
        },
        // Object C: Matte terracotta block
        SceneQuad {
            x0: 36,
            y0: 10,
            x1: 56,
            y1: 34,
            depth_z: 0.50,
            world_z: 0.8,
            albedo: [0.72, 0.32, 0.24],
            metallic: 0.05,
            normal: normalize3([0.0, -0.30, 0.95]),
            roughness: 0.80,
            emissive: [0.0, 0.0, 0.0],
            ao: 0.70,
        },
        // Object D: Foreground emissive shield
        SceneQuad {
            x0: 14,
            y0: 40,
            x1: 52,
            y1: 56,
            depth_z: 0.25,
            world_z: 1.8,
            albedo: [0.28, 0.72, 0.48],
            metallic: 0.60,
            normal: normalize3([0.15, -0.20, 0.96]),
            roughness: 0.30,
            emissive: [0.25, 0.0, 0.125],
            ao: 0.90,
        },
    ];

    // Vertex layout: 19 floats (76 bytes) per vertex:
    //   POSITION (float3), TEXCOORD0 (world_pos.xyz, ao), TEXCOORD1 (normal.xyz, roughness),
    //   TEXCOORD2 (albedo.rgb, metallic), TEXCOORD3 (emissive.rgb, 0.0).
    let mut vb_bytes = Vec::new();
    let px_to_ndc_x = |px: u32| (px as f32 / IMG_W as f32) * 2.0 - 1.0;
    let px_to_ndc_y = |py: u32| 1.0 - (py as f32 / IMG_H as f32) * 2.0;
    let px_to_world_x = |px: u32| (px as f32 / IMG_W as f32) * 8.0 - 4.0;
    let px_to_world_y = |py: u32| (py as f32 / IMG_H as f32) * 8.0 - 4.0;

    for q in &quads {
        let corners = [
            (q.x0, q.y0),
            (q.x1, q.y0),
            (q.x1, q.y1),
            (q.x0, q.y0),
            (q.x1, q.y1),
            (q.x0, q.y1),
        ];
        for (cx, cy) in corners {
            push_f32s(
                &mut vb_bytes,
                &[
                    px_to_ndc_x(cx),
                    px_to_ndc_y(cy),
                    q.depth_z,
                    px_to_world_x(cx),
                    px_to_world_y(cy),
                    q.world_z,
                    q.ao,
                    q.normal[0],
                    q.normal[1],
                    q.normal[2],
                    q.roughness,
                    q.albedo[0],
                    q.albedo[1],
                    q.albedo[2],
                    q.metallic,
                    q.emissive[0],
                    q.emissive[1],
                    q.emissive[2],
                    0.0,
                ],
            );
        }
    }
    let total_verts = (quads.len() * 6) as u32;

    // 16 point lights distributed across the 8x8 tile grid with varying radii and colors.
    struct PointLight {
        pos: [f32; 3],
        radius: f32,
        color: [f32; 3],
        intensity: f32,
    }
    const NUM_LIGHTS: usize = 16;
    let lights: [PointLight; NUM_LIGHTS] = [
        PointLight {
            pos: [-3.1, -3.0, 2.0],
            radius: 2.3,
            color: [1.0, 0.35, 0.20],
            intensity: 1.6,
        },
        PointLight {
            pos: [-1.0, -2.8, 2.2],
            radius: 2.4,
            color: [0.30, 0.95, 0.40],
            intensity: 1.5,
        },
        PointLight {
            pos: [1.2, -3.1, 1.9],
            radius: 2.1,
            color: [0.25, 0.55, 1.0],
            intensity: 1.7,
        },
        PointLight {
            pos: [3.2, -2.6, 2.1],
            radius: 2.2,
            color: [1.0, 0.85, 0.25],
            intensity: 1.5,
        },
        PointLight {
            pos: [-2.8, -0.9, 2.3],
            radius: 2.5,
            color: [0.95, 0.30, 0.85],
            intensity: 1.4,
        },
        PointLight {
            pos: [-0.6, -0.7, 2.5],
            radius: 2.7,
            color: [1.0, 0.92, 0.80],
            intensity: 1.8,
        },
        PointLight {
            pos: [1.5, -0.8, 2.0],
            radius: 2.3,
            color: [0.20, 0.90, 0.95],
            intensity: 1.6,
        },
        PointLight {
            pos: [3.1, -0.5, 2.2],
            radius: 2.0,
            color: [1.0, 0.50, 0.15],
            intensity: 1.5,
        },
        PointLight {
            pos: [-3.0, 1.1, 2.1],
            radius: 2.2,
            color: [0.45, 0.85, 1.0],
            intensity: 1.5,
        },
        PointLight {
            pos: [-0.9, 1.3, 2.6],
            radius: 2.6,
            color: [1.0, 0.40, 0.45],
            intensity: 1.7,
        },
        PointLight {
            pos: [1.1, 1.2, 2.4],
            radius: 2.5,
            color: [0.55, 1.0, 0.30],
            intensity: 1.6,
        },
        PointLight {
            pos: [3.0, 1.4, 2.0],
            radius: 2.1,
            color: [0.75, 0.40, 1.0],
            intensity: 1.5,
        },
        PointLight {
            pos: [-2.7, 3.0, 2.3],
            radius: 2.3,
            color: [1.0, 0.70, 0.30],
            intensity: 1.6,
        },
        PointLight {
            pos: [-0.5, 2.8, 2.5],
            radius: 2.4,
            color: [0.25, 1.0, 0.70],
            intensity: 1.5,
        },
        PointLight {
            pos: [1.6, 3.1, 2.2],
            radius: 2.3,
            color: [0.35, 0.45, 1.0],
            intensity: 1.7,
        },
        PointLight {
            pos: [3.2, 2.9, 2.1],
            radius: 2.2,
            color: [1.0, 0.30, 0.60],
            intensity: 1.5,
        },
    ];
    let mut light_bytes = Vec::with_capacity(NUM_LIGHTS * 32);
    for l in &lights {
        push_f32s(
            &mut light_bytes,
            &[
                l.pos[0],
                l.pos[1],
                l.pos[2],
                l.radius,
                l.color[0],
                l.color[1],
                l.color[2],
                l.intensity,
            ],
        );
    }

    const GBUF_VS: &str = r#"
struct VsIn {
    float3 pos       : POSITION;
    float4 world_ao  : TEXCOORD0;
    float4 norm_rgh  : TEXCOORD1;
    float4 alb_met   : TEXCOORD2;
    float4 emis_pad  : TEXCOORD3;
};
struct VsOut {
    float4 pos       : SV_Position;
    float4 world_ao  : TEXCOORD0;
    float4 norm_rgh  : TEXCOORD1;
    float4 alb_met   : TEXCOORD2;
    float4 emis_pad  : TEXCOORD3;
};
VsOut VSMain(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.world_ao = input.world_ao;
    o.norm_rgh = input.norm_rgh;
    o.alb_met = input.alb_met;
    o.emis_pad = input.emis_pad;
    return o;
}
"#;

    const GBUF_PS: &str = r#"
struct PsIn {
    float4 pos       : SV_Position;
    float4 world_ao  : TEXCOORD0;
    float4 norm_rgh  : TEXCOORD1;
    float4 alb_met   : TEXCOORD2;
    float4 emis_pad  : TEXCOORD3;
};
struct PsOut {
    float4 rt0_albedo_metal : SV_Target0;
    float4 rt1_normal_rough : SV_Target1;
    float4 rt2_emissive     : SV_Target2;
    float4 rt3_pos_ao       : SV_Target3;
};
PsOut PSMain(PsIn input) {
    PsOut o;
    o.rt0_albedo_metal = input.alb_met;
    o.rt1_normal_rough = float4(normalize(input.norm_rgh.xyz), input.norm_rgh.w);
    o.rt2_emissive = float4(input.emis_pad.rgb, 1.0);
    o.rt3_pos_ao = input.world_ao;
    return o;
}
"#;

    const TILED_SHADE_CS: &str = r#"
struct PointLight {
    float4 pos_radius;      // xyz = world pos, w = radius
    float4 color_intensity; // rgb = color, w = intensity
};

Texture2D<float4> gAlbedoMetal : register(t0);
Texture2D<float4> gNormalRough : register(t1);
Texture2D<float4> gEmissive    : register(t2);
Texture2D<float4> gPosAo       : register(t3);
Texture2D<float>  gDepth       : register(t4);
StructuredBuffer<PointLight> gLights : register(t5);

RWTexture2D<float4> gOutColor       : register(u0);
RWStructuredBuffer<uint> gTileCount : register(u1);

groupshared uint gs_min_z_u;
groupshared uint gs_max_z_u;
groupshared uint gs_light_count;
groupshared uint gs_light_indices[16];

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint flat_tid = gtid.y * 8u + gtid.x;
    if (flat_tid == 0u) {
        gs_min_z_u = 0x7F7FFFFFu;
        gs_max_z_u = 0u;
        gs_light_count = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    int2 px = int2(dtid.xy);
    float depth = gDepth.Load(int3(px, 0));
    uint depth_u = asuint(depth);
    InterlockedMin(gs_min_z_u, depth_u);
    InterlockedMax(gs_max_z_u, depth_u);
    GroupMemoryBarrierWithGroupSync();

    // Tile world-space XY AABB and depth-derived Z bounds.
    float tile_min_x = (float(gid.x * 8u) / 64.0) * 8.0 - 4.0;
    float tile_max_x = (float((gid.x + 1u) * 8u) / 64.0) * 8.0 - 4.0;
    float tile_min_y = (float(gid.y * 8u) / 64.0) * 8.0 - 4.0;
    float tile_max_y = (float((gid.y + 1u) * 8u) / 64.0) * 8.0 - 4.0;
    float tile_min_d = asfloat(gs_min_z_u);
    float tile_max_d = asfloat(gs_max_z_u);
    // Depth 0.80 -> world_z 0.0, depth 0.25 -> world_z 1.8. Conservative Z bounds:
    float tile_z_lo = max(0.0, (0.85 - tile_max_d) * 3.0 - 0.5);
    float tile_z_hi = min(2.5, (0.85 - tile_min_d) * 3.5 + 0.5);

    if (flat_tid < 16u) {
        PointLight l = gLights[flat_tid];
        float3 lp = l.pos_radius.xyz;
        float r = l.pos_radius.w;
        float cx = clamp(lp.x, tile_min_x, tile_max_x);
        float cy = clamp(lp.y, tile_min_y, tile_max_y);
        float cz = clamp(lp.z, tile_z_lo, tile_z_hi);
        float3 d = lp - float3(cx, cy, cz);
        if (dot(d, d) <= r * r) {
            uint slot = 0u;
            InterlockedAdd(gs_light_count, 1u, slot);
            gs_light_indices[slot] = flat_tid;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (flat_tid == 0u) {
        uint tile_idx = gid.y * 8u + gid.x;
        gTileCount[tile_idx] = gs_light_count;
    }

    float4 alb_met = gAlbedoMetal.Load(int3(px, 0));
    float4 norm_rgh = gNormalRough.Load(int3(px, 0));
    float3 emissive = gEmissive.Load(int3(px, 0)).rgb;
    float4 pos_ao = gPosAo.Load(int3(px, 0));

    float3 albedo = alb_met.rgb;
    float metallic = alb_met.a;
    float3 N = normalize(norm_rgh.xyz);
    float roughness = clamp(norm_rgh.w, 0.05, 1.0);
    float3 W = pos_ao.xyz;
    float ao = pos_ao.w;

    float3 V = normalize(float3(0.0, 0.0, 6.0) - W);
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 kD = (1.0 - metallic) * albedo;
    float spec_exp = lerp(64.0, 6.0, roughness);

    float3 radiance = albedo * (0.10 * ao) + emissive;
    uint count = gs_light_count;
    for (uint i = 0u; i < count; ++i) {
        uint li = gs_light_indices[i];
        PointLight l = gLights[li];
        float3 to_l = l.pos_radius.xyz - W;
        float dist = length(to_l);
        float r = l.pos_radius.w;
        if (dist < r && dist > 1e-4) {
            float3 L = to_l / dist;
            float ndotl = max(dot(N, L), 0.0);
            float ratio = dist / r;
            float att = max(0.0, 1.0 - ratio * ratio);
            att = att * att * l.color_intensity.w;
            float3 H = normalize(L + V);
            float ndoth = max(dot(N, H), 0.0);
            float spec = pow(ndoth, spec_exp) * ((spec_exp + 2.0) / 16.0);
            radiance += (kD * 0.318309886 + F0 * spec) * l.color_intensity.rgb * (ndotl * att);
        }
    }

    float3 ldr = radiance / (1.0 + radiance);
    gOutColor[px] = float4(saturate(ldr), 1.0);
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e851_t1_gbuf_vs",
        GBUF_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e851_t1_gbuf_ps",
        GBUF_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_spv, cs_b) = compile_hlsl_stage(
        "e851_t1_tiled_cs",
        TILED_SHADE_CS,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    const ID_VB: u64 = 101;
    const ID_LIGHTS: u64 = 102;
    const ID_RT0_ALBEDO: u64 = 103;
    const ID_RT1_NORMAL: u64 = 104;
    const ID_RT2_EMISSIVE: u64 = 105;
    const ID_RT3_POS_AO: u64 = 106;
    const ID_DEPTH: u64 = 107;
    const ID_OUT_COLOR: u64 = 108;
    const ID_TILE_COUNTS: u64 = 109;
    const ID_OUT_RB: u64 = 110;
    const ID_TILE_COUNTS_RB: u64 = 111;

    const PSO_GBUF: u64 = 1001;
    const PSO_TILED_CS: u64 = 1002;

    let out_pitch = aligned_pitch(IMG_W * 4);
    let out_rb_bytes = u64::from(out_pitch * IMG_H);

    let all_resources = vec![
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(ID_LIGHTS, light_bytes.len() as u64, true, false),
        make_tex2d_spec(
            ID_RT0_ALBEDO,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_RT1_NORMAL,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_RT2_EMISSIVE,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R11G11B10_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_RT3_POS_AO,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_DEPTH,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32_TYPELESS,
            true,
            false,
        ),
        make_tex2d_spec(
            ID_OUT_COLOR,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(ID_TILE_COUNTS, 64 * 4, false, false),
        make_buffer_spec(ID_OUT_RB, out_rb_bytes, false, true),
        make_buffer_spec(ID_TILE_COUNTS_RB, 64 * 4, false, true),
    ];
    let all_ids: Vec<u64> = all_resources.iter().map(|r| r.id).collect();

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    rtv_formats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    rtv_formats[2] = DXGI_FORMAT_R11G11B10_FLOAT;
    rtv_formats[3] = DXGI_FORMAT_R16G16B16A16_FLOAT;

    let gbuf_pso = make_gfx_pso(
        PSO_GBUF,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![
            ("POSITION".to_string(), 0, 0),
            ("TEXCOORD".to_string(), 0, 1),
            ("TEXCOORD".to_string(), 1, 2),
            ("TEXCOORD".to_string(), 2, 3),
            ("TEXCOORD".to_string(), 3, 4),
        ],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 12,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_string(),
                semantic_index: 1,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 28,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_string(),
                semantic_index: 2,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 44,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_string(),
                semantic_index: 3,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 60,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        rtv_formats,
        4,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS,
    );

    let tiled_cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_TILED_CS,
        cs_spirv: cs_spv,
        bindings: cs_b.clone(),
    };

    let cs_t0 = find_binding(&cs_b, &[1], 0);
    let cs_t1 = find_binding(&cs_b, &[1], 1);
    let cs_t2 = find_binding(&cs_b, &[1], 2);
    let cs_t3 = find_binding(&cs_b, &[1], 3);
    let cs_t4 = find_binding(&cs_b, &[1], 4);
    let cs_t5 = find_binding(&cs_b, &[2], 5);
    let cs_u0 = find_binding(&cs_b, &[10], 0);
    let cs_u1 = find_binding(&cs_b, &[4], 1);

    let cmds = vec![
        barrier_cmd(ID_VB, 0, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
        barrier_cmd(ID_RT0_ALBEDO, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        barrier_cmd(ID_RT1_NORMAL, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        barrier_cmd(ID_RT2_EMISSIVE, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        barrier_cmd(ID_RT3_POS_AO, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        barrier_cmd(ID_DEPTH, 0, D3D12_RESOURCE_STATE_DEPTH_WRITE),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT0_ALBEDO,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT1_NORMAL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT2_EMISSIVE,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT3_POS_AO,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(ID_RT0_ALBEDO, 0),
                D3d12ExecRenderTarget::mip(ID_RT1_NORMAL, 0),
                D3d12ExecRenderTarget::mip(ID_RT2_EMISSIVE, 0),
                D3d12ExecRenderTarget::mip(ID_RT3_POS_AO, 0),
            ],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DEPTH, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 76)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GBUF,
            bindings: Vec::new(),
            vertex_count: total_verts,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_RT0_ALBEDO,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_RT1_NORMAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_RT2_EMISSIVE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_RT3_POS_AO,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_DEPTH,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(ID_OUT_COLOR, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(ID_TILE_COUNTS, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_TILED_CS,
            bindings: vec![
                tex2d_srv_slot(
                    cs_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_RT0_ALBEDO,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                ),
                tex2d_srv_slot(
                    cs_t1,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_RT1_NORMAL,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_srv_slot(
                    cs_t2,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_RT2_EMISSIVE,
                    DXGI_FORMAT_R11G11B10_FLOAT,
                ),
                tex2d_srv_slot(
                    cs_t3,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_RT3_POS_AO,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_srv_slot(
                    cs_t4,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_DEPTH,
                    DXGI_FORMAT_R32_FLOAT,
                ),
                storage_buf_slot(
                    cs_t5,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_LIGHTS,
                    0,
                    light_bytes.len() as u64,
                ),
                tex2d_uav_slot(cs_u0, SHADER_STAGE_COMPUTE_BIT, ID_OUT_COLOR),
                storage_buf_slot(cs_u1, SHADER_STAGE_COMPUTE_BIT, ID_TILE_COUNTS, 0, 64 * 4),
            ],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        barrier_cmd(
            ID_OUT_COLOR,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_TILE_COUNTS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_OUT_RB,
            dst_offset: 0,
            row_pitch: out_pitch,
            src_tex_id: ID_OUT_COLOR,
            src_mip: 0,
            src_array_slice: 0,
            width: IMG_W,
            height: IMG_H,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_TILE_COUNTS_RB,
            dst_offset: 0,
            src_id: ID_TILE_COUNTS,
            src_offset: 0,
            num_bytes: 64 * 4,
        },
    ];

    let batch = exec
        .execute_batch(
            &all_resources,
            &[
                (ID_VB, vb_bytes.as_slice()),
                (ID_LIGHTS, light_bytes.as_slice()),
            ],
            &[
                (ID_OUT_RB, out_rb_bytes as usize),
                (ID_TILE_COUNTS_RB, 64 * 4),
            ],
            &[gbuf_pso],
            &[tiled_cs_pso],
            &cmds,
            None,
        )
        .expect("entry851 test1 execute_batch");
    assert_eq!(batch.draw_calls, 1);
    assert_eq!(batch.compute_dispatches, 1);

    // CPU reference G-Buffer + Tiled 16-Point-Light oracle.
    #[derive(Clone, Copy)]
    struct GbufPx {
        depth: f32,
        albedo: [f32; 3],
        metallic: f32,
        normal: [f32; 3],
        roughness: f32,
        emissive: [f32; 3],
        world: [f32; 3],
        ao: f32,
    }
    let mut gbuf = vec![
        GbufPx {
            depth: 1.0,
            albedo: [0.0; 3],
            metallic: 0.0,
            normal: [0.0, 0.0, 1.0],
            roughness: 1.0,
            emissive: [0.0; 3],
            world: [0.0; 3],
            ao: 1.0,
        };
        (IMG_W * IMG_H) as usize
    ];
    for q in &quads {
        for y in q.y0..q.y1 {
            for x in q.x0..q.x1 {
                let idx = (y * IMG_W + x) as usize;
                if q.depth_z < gbuf[idx].depth {
                    let wx = ((x as f32 + 0.5) / IMG_W as f32) * 8.0 - 4.0;
                    let wy = ((y as f32 + 0.5) / IMG_H as f32) * 8.0 - 4.0;
                    gbuf[idx] = GbufPx {
                        depth: q.depth_z,
                        albedo: [
                            round_unorm8(q.albedo[0]),
                            round_unorm8(q.albedo[1]),
                            round_unorm8(q.albedo[2]),
                        ],
                        metallic: round_unorm8(q.metallic),
                        normal: [
                            round_f32_via_f16(q.normal[0]),
                            round_f32_via_f16(q.normal[1]),
                            round_f32_via_f16(q.normal[2]),
                        ],
                        roughness: round_f32_via_f16(q.roughness),
                        emissive: q.emissive,
                        world: [
                            round_f32_via_f16(wx),
                            round_f32_via_f16(wy),
                            round_f32_via_f16(q.world_z),
                        ],
                        ao: round_f32_via_f16(q.ao),
                    };
                }
            }
        }
    }

    let tile_counts_rb = find_rb(&batch.readback_buffers, ID_TILE_COUNTS_RB);
    let out_rb = find_rb(&batch.readback_buffers, ID_OUT_RB);

    let mut min_tile_lights = u32::MAX;
    let mut max_tile_lights = 0u32;
    let mut sum_tile_lights = 0u32;
    let mut max_lsb = 0u8;
    let mut matched_pixels = 0u32;

    for ty in 0..8u32 {
        for tx in 0..8u32 {
            let mut tile_min_d = f32::MAX;
            let mut tile_max_d = 0.0f32;
            for ly in 0..8u32 {
                for lx in 0..8u32 {
                    let d = gbuf[((ty * 8 + ly) * IMG_W + (tx * 8 + lx)) as usize].depth;
                    tile_min_d = tile_min_d.min(d);
                    tile_max_d = tile_max_d.max(d);
                }
            }
            let tile_min_x = ((tx * 8) as f32 / 64.0) * 8.0 - 4.0;
            let tile_max_x = (((tx + 1) * 8) as f32 / 64.0) * 8.0 - 4.0;
            let tile_min_y = ((ty * 8) as f32 / 64.0) * 8.0 - 4.0;
            let tile_max_y = (((ty + 1) * 8) as f32 / 64.0) * 8.0 - 4.0;
            let tile_z_lo = ((0.85 - tile_max_d) * 3.0 - 0.5).max(0.0);
            let tile_z_hi = ((0.85 - tile_min_d) * 3.5 + 0.5).min(2.5);

            let mut tile_lights = Vec::new();
            for (li, l) in lights.iter().enumerate() {
                let cx = l.pos[0].clamp(tile_min_x, tile_max_x);
                let cy = l.pos[1].clamp(tile_min_y, tile_max_y);
                let cz = l.pos[2].clamp(tile_z_lo, tile_z_hi);
                let dx = l.pos[0] - cx;
                let dy = l.pos[1] - cy;
                let dz = l.pos[2] - cz;
                if dx * dx + dy * dy + dz * dz <= l.radius * l.radius {
                    tile_lights.push(li);
                }
            }
            let tile_idx = (ty * 8 + tx) as usize;
            let gpu_cnt = read_u32(tile_counts_rb, tile_idx);
            assert_eq!(
                gpu_cnt,
                tile_lights.len() as u32,
                "tile ({tx}, {ty}) culled light count mismatch"
            );
            min_tile_lights = min_tile_lights.min(gpu_cnt);
            max_tile_lights = max_tile_lights.max(gpu_cnt);
            sum_tile_lights += gpu_cnt;

            for ly in 0..8u32 {
                for lx in 0..8u32 {
                    let x = tx * 8 + lx;
                    let y = ty * 8 + ly;
                    let g = gbuf[(y * IMG_W + x) as usize];
                    let n = normalize3(g.normal);
                    let rough = g.roughness.clamp(0.05, 1.0);
                    let v = normalize3([-g.world[0], -g.world[1], 6.0 - g.world[2]]);
                    let f0 = [
                        0.04 * (1.0 - g.metallic) + g.albedo[0] * g.metallic,
                        0.04 * (1.0 - g.metallic) + g.albedo[1] * g.metallic,
                        0.04 * (1.0 - g.metallic) + g.albedo[2] * g.metallic,
                    ];
                    let kd = [
                        (1.0 - g.metallic) * g.albedo[0],
                        (1.0 - g.metallic) * g.albedo[1],
                        (1.0 - g.metallic) * g.albedo[2],
                    ];
                    let spec_exp = 64.0 * (1.0 - rough) + 6.0 * rough;
                    let mut rad = [
                        g.albedo[0] * (0.10 * g.ao) + g.emissive[0],
                        g.albedo[1] * (0.10 * g.ao) + g.emissive[1],
                        g.albedo[2] * (0.10 * g.ao) + g.emissive[2],
                    ];
                    for &li in &tile_lights {
                        let l = &lights[li];
                        let to_l = [
                            l.pos[0] - g.world[0],
                            l.pos[1] - g.world[1],
                            l.pos[2] - g.world[2],
                        ];
                        let dist =
                            (to_l[0] * to_l[0] + to_l[1] * to_l[1] + to_l[2] * to_l[2]).sqrt();
                        if dist < l.radius && dist > 1e-4 {
                            let ldir = [to_l[0] / dist, to_l[1] / dist, to_l[2] / dist];
                            let ndotl = dot3(n, ldir).max(0.0);
                            let ratio = dist / l.radius;
                            let mut att = (1.0 - ratio * ratio).max(0.0);
                            att = att * att * l.intensity;
                            let h = normalize3([ldir[0] + v[0], ldir[1] + v[1], ldir[2] + v[2]]);
                            let ndoth = dot3(n, h).max(0.0);
                            let spec = ndoth.powf(spec_exp) * ((spec_exp + 2.0) / 16.0);
                            for c in 0..3 {
                                rad[c] += (kd[c] * 0.318_309_87 + f0[c] * spec)
                                    * l.color[c]
                                    * (ndotl * att);
                            }
                        }
                    }
                    let exp_px = rgba_f32_to_u8([
                        rad[0] / (1.0 + rad[0]),
                        rad[1] / (1.0 + rad[1]),
                        rad[2] / (1.0 + rad[2]),
                        1.0,
                    ]);
                    let got_px = read_rgba8(out_rb, out_pitch, x, y);
                    let diff = max_rgba_diff(got_px, exp_px);
                    max_lsb = max_lsb.max(diff);
                    assert!(
                        diff <= 1,
                        "test1 pixel ({x},{y}) mismatch: got={got_px:?} exp={exp_px:?}"
                    );
                    matched_pixels += 1;
                }
            }
        }
    }

    // Verify depth occlusion at overlap (24, 24) where Object B (emissive cyan-green, z=0.30)
    // occludes Object A (brass pillar, z=0.45), and verify tiling actually culled lights per tile.
    assert!(
        min_tile_lights >= 1 && max_tile_lights < NUM_LIGHTS as u32,
        "expected genuine per-tile culling: min={min_tile_lights} max={max_tile_lights}"
    );
    let overlap_px = read_rgba8(out_rb, out_pitch, 24, 24);
    assert!(
        overlap_px[1] > overlap_px[0],
        "Object B emissive green should occlude Object A brass at (24,24): got={overlap_px:?}"
    );

    eprintln!(
        "[entry851 PASS] deferred_4mrt_tiled_lights ({}): tiles=64 lights_per_tile=[{min_tile_lights}..{max_tile_lights}] avg={:.2} overlap_px={overlap_px:?} pixels={matched_pixels}/4096 max_lsb={max_lsb}",
        caps.device_name,
        sum_tile_lights as f32 / 64.0,
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, "deferred_4mrt_tiled_lights");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 2: Screen-Space Reflections (SSR) 4-Level Hi-Z Min-Z Depth Pyramid
//         Raymarch + Bilateral Depth-Aware Blur
// =============================================================================

#[test]
fn entry851_ssr_hiz_4level_raymarch_bilateral_blur_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("ssr_hiz_bilateral") else {
        return;
    };

    const HIZ_MIPS: u32 = 4; // 64x64, 32x32, 16x16, 8x8

    const CS_GEN_SCENE: &str = r#"
RWTexture2D<float4> gSceneColor  : register(u0);
RWTexture2D<float4> gNormalRough : register(u1);
RWTexture2D<float>  gHiZMip0     : register(u2);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    int2 px = int2(dtid.xy);
    uint x = dtid.x;
    uint y = dtid.y;

    // Foreground pillar occluder: x in [26..38), y in [16..42), depth z = 0.48
    bool is_pillar = (x >= 26u && x < 38u && y >= 16u && y < 42u);
    float3 color;
    float3 normal;
    float roughness;
    float depth;

    if (is_pillar) {
        color = float3(0.18, 0.88, 0.96);
        normal = float3(0.0, 0.0, 1.0);
        roughness = 1.0;
        depth = 0.48;
    } else if (y < 32u) {
        // Vertical wall with 4 emissive color bands + vertical gradient
        float grad = 0.45 + 0.55 * (1.0 - float(y) / 31.0);
        if (x < 16u) {
            color = float3(0.95, 0.20, 0.15) * grad;
        } else if (x < 32u) {
            color = float3(0.18, 0.92, 0.28) * grad;
        } else if (x < 48u) {
            color = float3(0.20, 0.45, 0.98) * grad;
        } else {
            color = float3(0.96, 0.78, 0.16) * grad;
        }
        normal = float3(0.0, 0.0, 1.0);
        roughness = 1.0;
        depth = 0.80;
    } else {
        // Reflective floor: sloping depth 0.50 (y=32) down to 0.24 (y=63)
        float t = float(y - 32u) / 31.0;
        depth = 0.50 - 0.26 * t;
        color = float3(0.07, 0.08, 0.11);
        normal = float3(0.0, 1.0, 0.0);
        // Alternating mirror (0.08) and semi-rough (0.42) 8-pixel strips
        roughness = (((x / 8u) & 1u) == 0u) ? 0.08 : 0.42;
    }

    gSceneColor[px] = float4(color, 1.0);
    gNormalRough[px] = float4(normal, roughness);
    gHiZMip0[px] = depth;
}
"#;

    const CS_HIZ_MIN_DOWN: &str = r#"
cbuffer DownParams : register(b0) {
    uint dst_w;
    uint dst_h;
    uint pad0;
    uint pad1;
};
RWTexture2D<float> gSrcMip : register(u0);
RWTexture2D<float> gDstMip : register(u1);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= dst_w || dtid.y >= dst_h) {
        return;
    }
    int2 b = int2(dtid.xy) * 2;
    float d00 = gSrcMip[b + int2(0, 0)];
    float d10 = gSrcMip[b + int2(1, 0)];
    float d01 = gSrcMip[b + int2(0, 1)];
    float d11 = gSrcMip[b + int2(1, 1)];
    gDstMip[int2(dtid.xy)] = min(min(d00, d10), min(d01, d11));
}
"#;

    const CS_SSR_HIZ_MARCH: &str = r#"
Texture2D<float4> gSceneColor  : register(t0);
Texture2D<float4> gNormalRough : register(t1);
Texture2D<float>  gHiZ         : register(t2);

RWTexture2D<float4> gSsrRaw    : register(u0);
RWStructuredBuffer<uint> gStats : register(u1); // [0]=floor_hits, [1]=wall_hits, [2]=pillar_hits, [3]=coarse_skips

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    int2 px = int2(dtid.xy);
    float4 nr = gNormalRough.Load(int3(px, 0));
    float roughness = nr.w;
    if (roughness > 0.60) {
        gSsrRaw[px] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float z0 = gHiZ.Load(int3(px, 0));
    // Screen-space upward reflection ray marching toward wall and pillar.
    int rx = px.x;
    int ry = px.y - 1;
    float dz = 0.014;
    float rz = z0 + dz;

    int level = 2; // start at mip 2 (4x4 cells) to exercise hierarchical Hi-Z skipping
    float3 hit_col = float3(0.0, 0.0, 0.0);
    float hit_mask = 0.0;
    uint local_skips = 0u;

    for (uint iter = 0u; iter < 96u; ++iter) {
        if (ry < 0 || rz > 1.05) {
            break;
        }
        int cell_x = rx >> level;
        int cell_y = ry >> level;
        float hiz_min_z = gHiZ.Load(int3(cell_x, cell_y, level));

        if (rz < hiz_min_z) {
            // Ray is strictly in front of everything in this Hi-Z cell: skip to top of cell!
            int cell_top_y = cell_y << level;
            int step_px = (ry - cell_top_y) + 1;
            if (level > 0) {
                local_skips += 1u;
            }
            ry -= step_px;
            rz += dz * float(step_px);
            level = min(level + 1, 3);
        } else if (level > 0) {
            level -= 1;
        } else {
            // Mip 0 intersection test with thickness tolerance.
            if (rz >= hiz_min_z && rz <= hiz_min_z + 0.30) {
                hit_col = gSceneColor.Load(int3(rx, ry, 0)).rgb;
                hit_mask = 1.0;
                uint dummy = 0u;
                InterlockedAdd(gStats[0], 1u, dummy);
                if (hiz_min_z < 0.55 && ry < 42) {
                    InterlockedAdd(gStats[2], 1u, dummy);
                } else {
                    InterlockedAdd(gStats[1], 1u, dummy);
                }
                break;
            }
            ry -= 1;
            rz += dz;
        }
    }

    if (local_skips > 0u) {
        uint dummy = 0u;
        InterlockedAdd(gStats[3], local_skips, dummy);
    }
    gSsrRaw[px] = float4(hit_col, hit_mask);
}
"#;

    const CS_BILATERAL_COMPOSITE: &str = r#"
Texture2D<float4> gSceneColor  : register(t0);
Texture2D<float4> gNormalRough : register(t1);
Texture2D<float>  gHiZ         : register(t2);
Texture2D<float4> gSsrRaw      : register(t3);

RWTexture2D<float4> gFinalOut  : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    int2 px = int2(dtid.xy);
    float3 base_col = gSceneColor.Load(int3(px, 0)).rgb;
    float4 nr = gNormalRough.Load(int3(px, 0));
    float3 n_c = nr.xyz;
    float rough = nr.w;
    float z_c = gHiZ.Load(int3(px, 0));

    float3 ssr_blur = float3(0.0, 0.0, 0.0);
    if (rough <= 0.60) {
        float sigma_s = (rough < 0.20) ? 0.55 : 1.65;
        float inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s);
        float3 acc = float3(0.0, 0.0, 0.0);
        float w_sum = 0.0;

        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                int2 sp = clamp(px + int2(dx, dy), int2(0, 0), int2(63, 63));
                float4 ssr = gSsrRaw.Load(int3(sp, 0));
                float z_s = gHiZ.Load(int3(sp, 0));
                float3 n_s = gNormalRough.Load(int3(sp, 0)).xyz;
                float dist2 = float(dx * dx + dy * dy);
                float w_spatial = exp(-dist2 * inv_2s2);
                float w_depth = exp(-abs(z_s - z_c) * 45.0);
                float w_norm = pow(max(0.0, dot(n_c, n_s)), 8.0);
                float w = w_spatial * w_depth * w_norm * ssr.a;
                acc += ssr.rgb * w;
                w_sum += w;
            }
        }
        if (w_sum > 1e-5) {
            ssr_blur = acc / w_sum;
        }
    }

    float fresnel = (rough <= 0.60) ? lerp(0.85, 0.45, rough) : 0.0;
    float3 hdr = base_col + ssr_blur * fresnel;
    float3 ldr = hdr / (1.0 + hdr);
    gFinalOut[px] = float4(saturate(ldr), 1.0);
}
"#;

    let (cs_gen_spv, cs_gen_b) = compile_hlsl_stage(
        "e851_t2_gen",
        CS_GEN_SCENE,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (cs_down_spv, cs_down_b) = compile_hlsl_stage(
        "e851_t2_down",
        CS_HIZ_MIN_DOWN,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (cs_ssr_spv, cs_ssr_b) = compile_hlsl_stage(
        "e851_t2_ssr",
        CS_SSR_HIZ_MARCH,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (cs_blur_spv, cs_blur_b) = compile_hlsl_stage(
        "e851_t2_blur",
        CS_BILATERAL_COMPOSITE,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    const ID_SCENE_COL: u64 = 201;
    const ID_NORM_ROUGH: u64 = 202;
    const ID_HIZ: u64 = 203;
    const ID_SSR_RAW: u64 = 204;
    const ID_FINAL: u64 = 205;
    const ID_STATS: u64 = 206;
    const ID_ZERO_UP: u64 = 207;
    const ID_FINAL_RB: u64 = 208;
    const ID_STATS_RB: u64 = 209;

    const PSO_GEN: u64 = 2001;
    const PSO_DOWN: u64 = 2002;
    const PSO_SSR: u64 = 2003;
    const PSO_BLUR: u64 = 2004;

    let out_pitch = aligned_pitch(IMG_W * 4);
    let out_rb_bytes = u64::from(out_pitch * IMG_H);
    let zero_stats = [0u8; 16];

    let all_resources = vec![
        make_tex2d_spec(
            ID_SCENE_COL,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_NORM_ROUGH,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_HIZ,
            IMG_W,
            IMG_H,
            HIZ_MIPS,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_SSR_RAW,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_FINAL,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(ID_STATS, 16, false, false),
        make_buffer_spec(ID_ZERO_UP, 16, true, false),
        make_buffer_spec(ID_FINAL_RB, out_rb_bytes, false, true),
        make_buffer_spec(ID_STATS_RB, 16, false, true),
    ];
    let all_ids: Vec<u64> = all_resources.iter().map(|r| r.id).collect();

    let gen_u0 = find_binding(&cs_gen_b, &[10], 0);
    let gen_u1 = find_binding(&cs_gen_b, &[10], 1);
    let gen_u2 = find_binding(&cs_gen_b, &[10], 2);

    let down_b0 = find_binding(&cs_down_b, &[0], 0);
    let down_u0 = find_binding(&cs_down_b, &[10], 0);
    let down_u1 = find_binding(&cs_down_b, &[10], 1);

    let ssr_t0 = find_binding(&cs_ssr_b, &[1], 0);
    let ssr_t1 = find_binding(&cs_ssr_b, &[1], 1);
    let ssr_t2 = find_binding(&cs_ssr_b, &[1], 2);
    let ssr_u0 = find_binding(&cs_ssr_b, &[10], 0);
    let ssr_u1 = find_binding(&cs_ssr_b, &[4], 1);

    let blur_t0 = find_binding(&cs_blur_b, &[1], 0);
    let blur_t1 = find_binding(&cs_blur_b, &[1], 1);
    let blur_t2 = find_binding(&cs_blur_b, &[1], 2);
    let blur_t3 = find_binding(&cs_blur_b, &[1], 3);
    let blur_u0 = find_binding(&cs_blur_b, &[10], 0);

    let mut cmds = vec![
        barrier_cmd(ID_SCENE_COL, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(ID_NORM_ROUGH, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(ID_HIZ, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(ID_STATS, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_STATS,
            dst_offset: 0,
            src_id: ID_ZERO_UP,
            src_offset: 0,
            num_bytes: 16,
        },
        barrier_cmd(
            ID_STATS,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Pass 1: Synthesize scene color, normal+roughness, and Hi-Z mip 0
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_GEN,
            bindings: vec![
                tex2d_uav_slot(gen_u0, SHADER_STAGE_COMPUTE_BIT, ID_SCENE_COL),
                tex2d_uav_slot(gen_u1, SHADER_STAGE_COMPUTE_BIT, ID_NORM_ROUGH),
                tex2d_uav_slot_mip(gen_u2, SHADER_STAGE_COMPUTE_BIT, ID_HIZ, 0),
            ],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        uav_barrier_cmd(ID_HIZ),
    ];

    // Pass 2: Build 4-level Min-Z Hi-Z pyramid (mips 1, 2, 3)
    for mip in 1..HIZ_MIPS {
        let dst_w = (IMG_W >> mip).max(1);
        let dst_h = (IMG_H >> mip).max(1);
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_DOWN,
            bindings: vec![
                inline_cbv_slot(down_b0, SHADER_STAGE_COMPUTE_BIT, vec![dst_w, dst_h, 0, 0]),
                tex2d_uav_slot_mip(down_u0, SHADER_STAGE_COMPUTE_BIT, ID_HIZ, mip - 1),
                tex2d_uav_slot_mip(down_u1, SHADER_STAGE_COMPUTE_BIT, ID_HIZ, mip),
            ],
            x: dst_w.div_ceil(8),
            y: dst_h.div_ceil(8),
            z: 1,
        });
        cmds.push(uav_barrier_cmd(ID_HIZ));
    }

    // Pass 3: Hi-Z SSR Raymarch
    cmds.extend([
        barrier_cmd(
            ID_SCENE_COL,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_NORM_ROUGH,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_HIZ,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(ID_SSR_RAW, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SSR,
            bindings: vec![
                tex2d_srv_slot(
                    ssr_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_SCENE_COL,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_srv_slot(
                    ssr_t1,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_NORM_ROUGH,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_srv_slot_mips(
                    ssr_t2,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_HIZ,
                    0,
                    HIZ_MIPS,
                    DXGI_FORMAT_R32_FLOAT,
                ),
                tex2d_uav_slot(ssr_u0, SHADER_STAGE_COMPUTE_BIT, ID_SSR_RAW),
                storage_buf_slot(ssr_u1, SHADER_STAGE_COMPUTE_BIT, ID_STATS, 0, 16),
            ],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        // Pass 4: Bilateral Depth-Aware Blur + Composite
        barrier_cmd(
            ID_SSR_RAW,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(ID_FINAL, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BLUR,
            bindings: vec![
                tex2d_srv_slot(
                    blur_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_SCENE_COL,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_srv_slot(
                    blur_t1,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_NORM_ROUGH,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_srv_slot_mips(
                    blur_t2,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_HIZ,
                    0,
                    HIZ_MIPS,
                    DXGI_FORMAT_R32_FLOAT,
                ),
                tex2d_srv_slot(
                    blur_t3,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_SSR_RAW,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                tex2d_uav_slot(blur_u0, SHADER_STAGE_COMPUTE_BIT, ID_FINAL),
            ],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        barrier_cmd(
            ID_FINAL,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_STATS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_FINAL_RB,
            dst_offset: 0,
            row_pitch: out_pitch,
            src_tex_id: ID_FINAL,
            src_mip: 0,
            src_array_slice: 0,
            width: IMG_W,
            height: IMG_H,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_STATS_RB,
            dst_offset: 0,
            src_id: ID_STATS,
            src_offset: 0,
            num_bytes: 16,
        },
    ]);

    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_GEN,
            cs_spirv: cs_gen_spv,
            bindings: cs_gen_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_DOWN,
            cs_spirv: cs_down_spv,
            bindings: cs_down_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_SSR,
            cs_spirv: cs_ssr_spv,
            bindings: cs_ssr_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_BLUR,
            cs_spirv: cs_blur_spv,
            bindings: cs_blur_b,
        },
    ];

    let batch = exec
        .execute_batch(
            &all_resources,
            &[(ID_ZERO_UP, zero_stats.as_slice())],
            &[(ID_FINAL_RB, out_rb_bytes as usize), (ID_STATS_RB, 16)],
            &[],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("entry851 test2 execute_batch");
    assert_eq!(batch.compute_dispatches, 6);

    // CPU reference oracle for Scene + 4-level Hi-Z + SSR Raymarch + Bilateral Blur.
    let mut scene_col = vec![[0.0f32; 3]; (IMG_W * IMG_H) as usize];
    let mut norm_rough = vec![[0.0f32; 4]; (IMG_W * IMG_H) as usize];
    let mut hiz: Vec<Vec<f32>> = (0..HIZ_MIPS)
        .map(|m| vec![0.0f32; ((IMG_W >> m) * (IMG_H >> m)) as usize])
        .collect();

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            let is_pillar = (26..38).contains(&x) && (16..42).contains(&y);
            let (col, n, rgh, d) = if is_pillar {
                ([0.18, 0.88, 0.96], [0.0, 0.0, 1.0], 1.0, 0.48)
            } else if y < 32 {
                let grad = 0.45 + 0.55 * (1.0 - y as f32 / 31.0);
                let c = if x < 16 {
                    [0.95 * grad, 0.20 * grad, 0.15 * grad]
                } else if x < 32 {
                    [0.18 * grad, 0.92 * grad, 0.28 * grad]
                } else if x < 48 {
                    [0.20 * grad, 0.45 * grad, 0.98 * grad]
                } else {
                    [0.96 * grad, 0.78 * grad, 0.16 * grad]
                };
                (c, [0.0, 0.0, 1.0], 1.0, 0.80)
            } else {
                let t = (y - 32) as f32 / 31.0;
                let depth = 0.50 - 0.26 * t;
                let rough = if ((x / 8) & 1) == 0 { 0.08 } else { 0.42 };
                ([0.07, 0.08, 0.11], [0.0, 1.0, 0.0], rough, depth)
            };
            scene_col[idx] = [
                round_f32_via_f16(col[0]),
                round_f32_via_f16(col[1]),
                round_f32_via_f16(col[2]),
            ];
            norm_rough[idx] = [
                round_f32_via_f16(n[0]),
                round_f32_via_f16(n[1]),
                round_f32_via_f16(n[2]),
                round_f32_via_f16(rgh),
            ];
            hiz[0][idx] = d;
        }
    }
    for mip in 1..HIZ_MIPS as usize {
        let w = (IMG_W >> mip) as usize;
        let h = (IMG_H >> mip) as usize;
        let pw = (IMG_W >> (mip - 1)) as usize;
        for y in 0..h {
            for x in 0..w {
                let d00 = hiz[mip - 1][(2 * y) * pw + (2 * x)];
                let d10 = hiz[mip - 1][(2 * y) * pw + (2 * x + 1)];
                let d01 = hiz[mip - 1][(2 * y + 1) * pw + (2 * x)];
                let d11 = hiz[mip - 1][(2 * y + 1) * pw + (2 * x + 1)];
                hiz[mip][y * w + x] = d00.min(d10).min(d01.min(d11));
            }
        }
    }

    let mut ssr_raw = vec![[0.0f32; 4]; (IMG_W * IMG_H) as usize];
    let mut exp_floor_hits = 0u32;
    let mut exp_wall_hits = 0u32;
    let mut exp_pillar_hits = 0u32;
    let mut exp_coarse_skips = 0u32;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            if norm_rough[idx][3] > 0.60 {
                continue;
            }
            let z0 = hiz[0][idx];
            let rx = x as i32;
            let mut ry = y as i32 - 1;
            let dz = 0.014f32;
            let mut rz = z0 + dz;
            let mut level = 2i32;
            let mut hit_col = [0.0f32; 3];
            let mut hit_mask = 0.0f32;

            for _ in 0..96u32 {
                if ry < 0 || rz > 1.05 {
                    break;
                }
                let cx = (rx >> level) as usize;
                let cy = (ry >> level) as usize;
                let mw = (IMG_W >> level) as usize;
                let hiz_min_z = hiz[level as usize][cy * mw + cx];
                if rz < hiz_min_z {
                    let cell_top_y = (cy as i32) << level;
                    let step_px = (ry - cell_top_y) + 1;
                    if level > 0 {
                        exp_coarse_skips += 1;
                    }
                    ry -= step_px;
                    rz += dz * step_px as f32;
                    level = (level + 1).min(3);
                } else if level > 0 {
                    level -= 1;
                } else {
                    if rz >= hiz_min_z && rz <= hiz_min_z + 0.30 {
                        hit_col = scene_col[(ry as u32 * IMG_W + rx as u32) as usize];
                        hit_mask = 1.0;
                        exp_floor_hits += 1;
                        if hiz_min_z < 0.55 && ry < 42 {
                            exp_pillar_hits += 1;
                        } else {
                            exp_wall_hits += 1;
                        }
                        break;
                    }
                    ry -= 1;
                    rz += dz;
                }
            }
            ssr_raw[idx] = [
                round_f32_via_f16(hit_col[0]),
                round_f32_via_f16(hit_col[1]),
                round_f32_via_f16(hit_col[2]),
                round_f32_via_f16(hit_mask),
            ];
        }
    }

    let stats_rb = find_rb(&batch.readback_buffers, ID_STATS_RB);
    let gpu_floor_hits = read_u32(stats_rb, 0);
    let gpu_wall_hits = read_u32(stats_rb, 1);
    let gpu_pillar_hits = read_u32(stats_rb, 2);
    let gpu_coarse_skips = read_u32(stats_rb, 3);
    assert_eq!(gpu_floor_hits, exp_floor_hits, "SSR floor_hits mismatch");
    assert_eq!(gpu_wall_hits, exp_wall_hits, "SSR wall_hits mismatch");
    assert_eq!(gpu_pillar_hits, exp_pillar_hits, "SSR pillar_hits mismatch");
    assert_eq!(
        gpu_coarse_skips, exp_coarse_skips,
        "SSR Hi-Z coarse_skips mismatch"
    );
    assert!(
        gpu_coarse_skips > 100 && gpu_wall_hits > 1000 && gpu_pillar_hits > 100,
        "expected active Hi-Z skips, wall hits, and pillar hits: stats=({gpu_floor_hits}, {gpu_wall_hits}, {gpu_pillar_hits}, {gpu_coarse_skips})"
    );

    let final_rb = find_rb(&batch.readback_buffers, ID_FINAL_RB);
    let mut max_lsb = 0u8;
    let mut matched_pixels = 0u32;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let idx = (y * IMG_W + x) as usize;
            let base_col = scene_col[idx];
            let nr = norm_rough[idx];
            let n_c = [nr[0], nr[1], nr[2]];
            let rough = nr[3];
            let z_c = hiz[0][idx];

            let mut ssr_blur = [0.0f32; 3];
            if rough <= 0.60 {
                let sigma_s = if rough < 0.20 { 0.55f32 } else { 1.65f32 };
                let inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s);
                let mut acc = [0.0f32; 3];
                let mut w_sum = 0.0f32;
                for dy in -2i32..=2 {
                    for dx in -2i32..=2 {
                        let sx = (x as i32 + dx).clamp(0, 63) as u32;
                        let sy = (y as i32 + dy).clamp(0, 63) as u32;
                        let sidx = (sy * IMG_W + sx) as usize;
                        let ssr = ssr_raw[sidx];
                        let z_s = hiz[0][sidx];
                        let n_s = [
                            norm_rough[sidx][0],
                            norm_rough[sidx][1],
                            norm_rough[sidx][2],
                        ];
                        let dist2 = (dx * dx + dy * dy) as f32;
                        let w_spatial = (-dist2 * inv_2s2).exp();
                        let w_depth = (-(z_s - z_c).abs() * 45.0).exp();
                        let w_norm = dot3(n_c, n_s).max(0.0).powf(8.0);
                        let w = w_spatial * w_depth * w_norm * ssr[3];
                        for c in 0..3 {
                            acc[c] += ssr[c] * w;
                        }
                        w_sum += w;
                    }
                }
                if w_sum > 1e-5 {
                    for c in 0..3 {
                        ssr_blur[c] = acc[c] / w_sum;
                    }
                }
            }
            let fresnel = if rough <= 0.60 {
                0.85 * (1.0 - rough) + 0.45 * rough
            } else {
                0.0
            };
            let hdr = [
                base_col[0] + ssr_blur[0] * fresnel,
                base_col[1] + ssr_blur[1] * fresnel,
                base_col[2] + ssr_blur[2] * fresnel,
            ];
            let exp_px = rgba_f32_to_u8([
                hdr[0] / (1.0 + hdr[0]),
                hdr[1] / (1.0 + hdr[1]),
                hdr[2] / (1.0 + hdr[2]),
                1.0,
            ]);
            let got_px = read_rgba8(final_rb, out_pitch, x, y);
            let diff = max_rgba_diff(got_px, exp_px);
            max_lsb = max_lsb.max(diff);
            assert!(
                diff <= 1,
                "test2 pixel ({x},{y}) mismatch: got={got_px:?} exp={exp_px:?}"
            );
            matched_pixels += 1;
        }
    }

    // Verify pillar boundary (26, 36) remains crisp cyan with zero floor bleed.
    let pillar_edge = read_rgba8(final_rb, out_pitch, 26, 36);
    assert!(
        pillar_edge[2] > 110 && pillar_edge[0] < 50,
        "pillar depth edge should stay crisp cyan: got={pillar_edge:?}"
    );

    eprintln!(
        "[entry851 PASS] ssr_hiz_bilateral ({}): floor_hits={gpu_floor_hits} wall_hits={gpu_wall_hits} pillar_hits={gpu_pillar_hits} hiz_coarse_skips={gpu_coarse_skips} pixels={matched_pixels}/4096 max_lsb={max_lsb}",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, "ssr_hiz_bilateral");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 3: Compute Procedural Terrain Heightmap (R32F) + Normal Map (RGBA16F)
//         -> Instanced Patch Mesh Rendering with Frustum Cull & Height Fog
// =============================================================================

#[test]
fn entry851_compute_terrain_heightmap_instanced_patches_frustum_cull_fog_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("terrain_patches_cull_fog") else {
        return;
    };

    // Build a reusable 4x4-cell terrain patch mesh in local [0, 1] x [0, 1] UV coordinates
    // (16 quads = 32 triangles = 96 vertices).
    const PATCH_CELLS: u32 = 4;
    const PATCH_VERTS: u32 = PATCH_CELLS * PATCH_CELLS * 6; // 96
    let mut patch_vb = Vec::with_capacity((PATCH_VERTS * 8) as usize);
    for cy in 0..PATCH_CELLS {
        for cx in 0..PATCH_CELLS {
            let u0 = cx as f32 / PATCH_CELLS as f32;
            let v0 = cy as f32 / PATCH_CELLS as f32;
            let u1 = (cx + 1) as f32 / PATCH_CELLS as f32;
            let v1 = (cy + 1) as f32 / PATCH_CELLS as f32;
            push_f32s(
                &mut patch_vb,
                &[u0, v0, u1, v0, u1, v1, u0, v0, u1, v1, u0, v1],
            );
        }
    }

    // 20 candidate terrain patches: 16 visible forming an exact 4x4 grid over [-1, 1] x [-1, 1],
    // plus 4 out-of-frustum patches that Compute Pass 3 must cull.
    const NUM_CANDIDATES: u32 = 20;
    let mut cand_bytes = Vec::with_capacity((NUM_CANDIDATES * 32) as usize);
    // 16 visible patches: ndc_origin (x0, y0_top), ndc_size (w, h), uv_origin (u0, v0), uv_size (du, dv)
    for py in 0..4u32 {
        for px in 0..4u32 {
            let ndc_x0 = -1.0 + px as f32 * 0.5;
            let ndc_y0 = 1.0 - py as f32 * 0.5; // top edge in NDC (+Y up)
            let uv_x0 = px as f32 * 0.25;
            let uv_y0 = py as f32 * 0.25;
            push_f32s(
                &mut cand_bytes,
                &[ndc_x0, ndc_y0, 0.5, 0.5, uv_x0, uv_y0, 0.25, 0.25],
            );
        }
    }
    // 4 out-of-frustum patches
    let culled_origins = [
        (-1.80f32, 0.50f32),
        (1.20f32, 0.50f32),
        (-0.25f32, 1.75f32),
        (-0.25f32, -1.25f32),
    ];
    for &(nx, ny) in &culled_origins {
        push_f32s(&mut cand_bytes, &[nx, ny, 0.5, 0.5, 0.0, 0.0, 0.25, 0.25]);
    }

    // Initial indirect DrawInstanced args: [vertex_count=96, instance_count=0, start_v=0, start_i=0]
    let mut init_args = Vec::with_capacity(16);
    push_u32s(&mut init_args, &[PATCH_VERTS, 0, 0, 0]);
    let zero_count = [0u8; 16];

    const CS_HEIGHTMAP: &str = r#"
RWTexture2D<float> gHeightmap : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    float u = (float(dtid.x) + 0.5) / 64.0;
    float v = (float(dtid.y) + 0.5) / 64.0;
    float pi = 3.14159265;
    float h = 0.42
            + 0.26 * sin(u * pi * 2.0) * cos(v * pi * 2.0)
            + 0.16 * cos((u + v) * pi * 3.0)
            + 0.10 * sin(u * pi * 4.0);
    gHeightmap[int2(dtid.xy)] = clamp(h, 0.02, 0.98);
}
"#;

    const CS_NORMALS: &str = r#"
Texture2D<float> gHeightmap : register(t0);
RWTexture2D<float4> gNormalMap : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    int2 p = int2(dtid.xy);
    int2 pL = int2(max(p.x - 1, 0), p.y);
    int2 pR = int2(min(p.x + 1, 63), p.y);
    int2 pU = int2(p.x, max(p.y - 1, 0));
    int2 pD = int2(p.x, min(p.y + 1, 63));

    float hC = gHeightmap.Load(int3(p, 0));
    float dhdx = (gHeightmap.Load(int3(pR, 0)) - gHeightmap.Load(int3(pL, 0))) * 6.0;
    float dhdy = (gHeightmap.Load(int3(pD, 0)) - gHeightmap.Load(int3(pU, 0))) * 6.0;
    float3 N = normalize(float3(-dhdx, 1.0, -dhdy));
    gNormalMap[p] = float4(N, hC);
}
"#;

    const CS_FRUSTUM_CULL: &str = r#"
struct PatchDesc {
    float4 ndc_rect; // x0, y0_top, w, h
    float4 uv_rect;  // u0, v0, du, dv
};

StructuredBuffer<PatchDesc> gCandidates : register(t0);
RWStructuredBuffer<PatchDesc> gVisible  : register(u0);
RWStructuredBuffer<uint> gDrawArgs      : register(u1); // [vertex_count, instance_count, 0, 0]
RWStructuredBuffer<uint> gDrawCount     : register(u2); // [1] when >= 1 patch survives

[numthreads(32, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= 20u) {
        return;
    }
    PatchDesc p = gCandidates[idx];
    float x0 = p.ndc_rect.x;
    float x1 = x0 + p.ndc_rect.z;
    float y1 = p.ndc_rect.y;
    float y0 = y1 - p.ndc_rect.w;

    bool in_frustum = (x1 >= -1.0) && (x0 <= 1.0) && (y1 >= -1.0) && (y0 <= 1.0);
    if (in_frustum) {
        uint slot = 0u;
        InterlockedAdd(gDrawArgs[1], 1u, slot);
        gVisible[slot] = p;
        gDrawCount[0] = 1u;
    }
}
"#;

    const TERRAIN_VS: &str = r#"
struct PatchDesc {
    float4 ndc_rect;
    float4 uv_rect;
};
StructuredBuffer<PatchDesc> gVisible : register(t0);
Texture2D<float> gHeightmap : register(t1);
SamplerState gLinearClamp : register(s0);

struct VsIn {
    float2 local_uv : POSITION;
};
struct VsOut {
    float4 pos     : SV_Position;
    float2 uv      : TEXCOORD0;
    float  world_y : TEXCOORD1;
};

VsOut VSMain(VsIn input, uint inst_id : SV_InstanceID) {
    PatchDesc p = gVisible[inst_id];
    float2 uv = p.uv_rect.xy + input.local_uv * p.uv_rect.zw;
    float h = gHeightmap.SampleLevel(gLinearClamp, uv, 0.0);
    float ndc_x = p.ndc_rect.x + input.local_uv.x * p.ndc_rect.z;
    float ndc_y = p.ndc_rect.y - input.local_uv.y * p.ndc_rect.w;
    float depth_z = 0.85 - h * 0.65;

    VsOut o;
    o.pos = float4(ndc_x, ndc_y, depth_z, 1.0);
    o.uv = uv;
    o.world_y = h * 4.0;
    return o;
}
"#;

    const TERRAIN_PS: &str = r#"
Texture2D<float4> gNormalMap : register(t0);

struct PsIn {
    float4 pos     : SV_Position;
    float2 uv      : TEXCOORD0;
    float  world_y : TEXCOORD1;
};

float4 PSMain(PsIn input) : SV_Target0 {
    int2 px = clamp(int2(input.pos.xy), int2(0, 0), int2(63, 63));
    float4 nh = gNormalMap.Load(int3(px, 0));
    float3 N = normalize(nh.xyz);
    float h_vs = input.world_y * 0.25;

    // Elevation biome coloring (driven by vertex-shader heightmap displacement)
    float3 valley = float3(0.18, 0.48, 0.22);
    float3 rock   = float3(0.52, 0.44, 0.36);
    float3 snow   = float3(0.92, 0.94, 0.98);
    float3 albedo = (h_vs < 0.50)
        ? lerp(valley, rock, saturate(h_vs * 2.0))
        : lerp(rock, snow, saturate((h_vs - 0.50) * 2.0));

    float3 sun_dir = normalize(float3(0.55, 0.72, 0.42));
    float ndotl = max(dot(N, sun_dir), 0.0);
    float3 lit = albedo * (0.22 + 0.88 * ndotl);

    // Exponential height fog (denser in low valleys, clear on high peaks)
    float fog_h = max(0.0, 2.2 - input.world_y);
    float fog_factor = 1.0 - exp(-0.45 * fog_h * fog_h);
    float3 fog_color = float3(0.62, 0.74, 0.88);
    float3 final_rgb = lerp(lit, fog_color, fog_factor);
    return float4(saturate(final_rgb), 1.0);
}
"#;

    let (cs_hm_spv, cs_hm_b) = compile_hlsl_stage(
        "e851_t3_hm",
        CS_HEIGHTMAP,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (cs_nm_spv, cs_nm_b) = compile_hlsl_stage(
        "e851_t3_nm",
        CS_NORMALS,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (cs_cull_spv, cs_cull_b) = compile_hlsl_stage(
        "e851_t3_cull",
        CS_FRUSTUM_CULL,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e851_t3_vs",
        TERRAIN_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e851_t3_ps",
        TERRAIN_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const ID_PATCH_VB: u64 = 301;
    const ID_CANDIDATES: u64 = 302;
    const ID_VISIBLE: u64 = 303;
    const ID_DRAW_ARGS: u64 = 304;
    const ID_DRAW_COUNT: u64 = 305;
    const ID_INIT_ARGS_UP: u64 = 306;
    const ID_ZERO_CNT_UP: u64 = 307;
    const ID_HEIGHTMAP: u64 = 308;
    const ID_NORMALMAP: u64 = 309;
    const ID_TERRAIN_RT: u64 = 310;
    const ID_TERRAIN_DSV: u64 = 311;
    const ID_RT_RB: u64 = 312;
    const ID_HM_RB: u64 = 313;
    const ID_ARGS_RB: u64 = 314;
    const ID_CNT_RB: u64 = 315;

    const PSO_HM: u64 = 3001;
    const PSO_NM: u64 = 3002;
    const PSO_CULL: u64 = 3003;
    const PSO_TERRAIN: u64 = 3004;

    let out_pitch = aligned_pitch(IMG_W * 4);
    let out_rb_bytes = u64::from(out_pitch * IMG_H);

    let all_resources = vec![
        make_buffer_spec(ID_PATCH_VB, patch_vb.len() as u64, true, false),
        make_buffer_spec(ID_CANDIDATES, cand_bytes.len() as u64, true, false),
        make_buffer_spec(ID_VISIBLE, cand_bytes.len() as u64, false, false),
        make_buffer_spec(ID_DRAW_ARGS, 16, false, false),
        make_buffer_spec(ID_DRAW_COUNT, 16, false, false),
        make_buffer_spec(ID_INIT_ARGS_UP, 16, true, false),
        make_buffer_spec(ID_ZERO_CNT_UP, 16, true, false),
        make_tex2d_spec(
            ID_HEIGHTMAP,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_NORMALMAP,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_TERRAIN_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_TERRAIN_DSV,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_buffer_spec(ID_RT_RB, out_rb_bytes, false, true),
        make_buffer_spec(ID_HM_RB, out_rb_bytes, false, true),
        make_buffer_spec(ID_ARGS_RB, 16, false, true),
        make_buffer_spec(ID_CNT_RB, 16, false, true),
    ];
    let all_ids: Vec<u64> = all_resources.iter().map(|r| r.id).collect();

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let terrain_pso = make_gfx_pso(
        PSO_TERRAIN,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        rtv_formats,
        1,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS_EQUAL,
    );

    let hm_u0 = find_binding(&cs_hm_b, &[10], 0);
    let nm_t0 = find_binding(&cs_nm_b, &[1], 0);
    let nm_u0 = find_binding(&cs_nm_b, &[10], 0);
    let cull_t0 = find_binding(&cs_cull_b, &[2], 0);
    let cull_u0 = find_binding(&cs_cull_b, &[4], 0);
    let cull_u1 = find_binding(&cs_cull_b, &[4], 1);
    let cull_u2 = find_binding(&cs_cull_b, &[4], 2);
    let vs_t0 = find_binding(&vs_b, &[2], 0);
    let vs_t1 = find_binding(&vs_b, &[1], 1);
    let vs_s0 = find_binding(&vs_b, &[3], 0);
    let ps_t0 = find_binding(&ps_b, &[1], 0);

    let cmds = vec![
        // Pass 1: Compute Procedural Heightmap
        barrier_cmd(ID_HEIGHTMAP, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_HM,
            bindings: vec![tex2d_uav_slot(
                hm_u0,
                SHADER_STAGE_COMPUTE_BIT,
                ID_HEIGHTMAP,
            )],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        barrier_cmd(
            ID_HEIGHTMAP,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // Pass 2: Compute Normal Map from Heightmap
        barrier_cmd(ID_NORMALMAP, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_NM,
            bindings: vec![
                tex2d_srv_slot(
                    nm_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_HEIGHTMAP,
                    DXGI_FORMAT_R32_FLOAT,
                ),
                tex2d_uav_slot(nm_u0, SHADER_STAGE_COMPUTE_BIT, ID_NORMALMAP),
            ],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        // Pass 3: Frustum Cull 20 Terrain Patches -> DrawIndirect args + count
        barrier_cmd(ID_DRAW_ARGS, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(ID_DRAW_COUNT, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_DRAW_ARGS,
            dst_offset: 0,
            src_id: ID_INIT_ARGS_UP,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_DRAW_COUNT,
            dst_offset: 0,
            src_id: ID_ZERO_CNT_UP,
            src_offset: 0,
            num_bytes: 16,
        },
        barrier_cmd(
            ID_DRAW_ARGS,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            ID_DRAW_COUNT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(ID_VISIBLE, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CULL,
            bindings: vec![
                storage_buf_slot(
                    cull_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_CANDIDATES,
                    0,
                    cand_bytes.len() as u64,
                ),
                storage_buf_slot(
                    cull_u0,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_VISIBLE,
                    0,
                    cand_bytes.len() as u64,
                ),
                storage_buf_slot(cull_u1, SHADER_STAGE_COMPUTE_BIT, ID_DRAW_ARGS, 0, 16),
                storage_buf_slot(cull_u2, SHADER_STAGE_COMPUTE_BIT, ID_DRAW_COUNT, 0, 16),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // Transition resources for Graphics Pass 4
        barrier_cmd(
            ID_VISIBLE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_DRAW_ARGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            ID_DRAW_COUNT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            ID_NORMALMAP,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_PATCH_VB,
            0,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(ID_TERRAIN_RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        barrier_cmd(ID_TERRAIN_DSV, 0, D3D12_RESOURCE_STATE_DEPTH_WRITE),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_TERRAIN_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_TERRAIN_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_TERRAIN_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_TERRAIN_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_PATCH_VB, 0, 8)],
        },
        D3d12ExecCommand::DrawIndirect {
            pso_id: PSO_TERRAIN,
            bindings: vec![
                storage_buf_slot(
                    vs_t0,
                    SHADER_STAGE_VERTEX_BIT,
                    ID_VISIBLE,
                    0,
                    cand_bytes.len() as u64,
                ),
                tex2d_srv_slot(
                    vs_t1,
                    SHADER_STAGE_VERTEX_BIT,
                    ID_HEIGHTMAP,
                    DXGI_FORMAT_R32_FLOAT,
                ),
                sampler_slot(
                    vs_s0,
                    SHADER_STAGE_VERTEX_BIT,
                    D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                ),
                tex2d_srv_slot(
                    ps_t0,
                    SHADER_STAGE_FRAGMENT_BIT,
                    ID_NORMALMAP,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
            ],
            arg_buf_id: ID_DRAW_ARGS,
            arg_offset: 0,
            count_buf_id: Some(ID_DRAW_COUNT),
            count_offset: 0,
            max_count: 1,
            stride: 16,
        },
        // Readbacks
        barrier_cmd(
            ID_TERRAIN_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_HEIGHTMAP,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_DRAW_ARGS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_DRAW_COUNT,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RT_RB,
            dst_offset: 0,
            row_pitch: out_pitch,
            src_tex_id: ID_TERRAIN_RT,
            src_mip: 0,
            src_array_slice: 0,
            width: IMG_W,
            height: IMG_H,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_HM_RB,
            dst_offset: 0,
            row_pitch: out_pitch,
            src_tex_id: ID_HEIGHTMAP,
            src_mip: 0,
            src_array_slice: 0,
            width: IMG_W,
            height: IMG_H,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_ARGS_RB,
            dst_offset: 0,
            src_id: ID_DRAW_ARGS,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_CNT_RB,
            dst_offset: 0,
            src_id: ID_DRAW_COUNT,
            src_offset: 0,
            num_bytes: 16,
        },
    ];

    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_HM,
            cs_spirv: cs_hm_spv,
            bindings: cs_hm_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_NM,
            cs_spirv: cs_nm_spv,
            bindings: cs_nm_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_CULL,
            cs_spirv: cs_cull_spv,
            bindings: cs_cull_b,
        },
    ];

    let batch = exec
        .execute_batch(
            &all_resources,
            &[
                (ID_PATCH_VB, patch_vb.as_slice()),
                (ID_CANDIDATES, cand_bytes.as_slice()),
                (ID_INIT_ARGS_UP, init_args.as_slice()),
                (ID_ZERO_CNT_UP, zero_count.as_slice()),
            ],
            &[
                (ID_RT_RB, out_rb_bytes as usize),
                (ID_HM_RB, out_rb_bytes as usize),
                (ID_ARGS_RB, 16),
                (ID_CNT_RB, 16),
            ],
            &[terrain_pso],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("entry851 test3 execute_batch");
    assert_eq!(batch.compute_dispatches, 3);
    assert_eq!(batch.draw_calls, 1);

    // Verify frustum-culled indirect draw args + count
    let args_rb = find_rb(&batch.readback_buffers, ID_ARGS_RB);
    let cnt_rb = find_rb(&batch.readback_buffers, ID_CNT_RB);
    let draw_args = [
        read_u32(args_rb, 0),
        read_u32(args_rb, 1),
        read_u32(args_rb, 2),
        read_u32(args_rb, 3),
    ];
    let draw_count = read_u32(cnt_rb, 0);
    assert_eq!(
        draw_args,
        [PATCH_VERTS, 16, 0, 0],
        "frustum-culled DrawInstanced args mismatch"
    );
    assert_eq!(draw_count, 1, "indirect draw count mismatch");

    // CPU reference heightmap + normal map + vertex-interpolated terrain lighting & height fog
    let hm_rb = find_rb(&batch.readback_buffers, ID_HM_RB);
    let rt_rb = find_rb(&batch.readback_buffers, ID_RT_RB);

    let mut hm = vec![0.0f32; (IMG_W * IMG_H) as usize];
    let mut hm_min = f32::MAX;
    let mut hm_max = f32::MIN;
    let mut max_hm_err = 0.0f32;
    let pi = std::f32::consts::PI;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let u = (x as f32 + 0.5) / 64.0;
            let v = (y as f32 + 0.5) / 64.0;
            let h = (0.42
                + 0.26 * (u * pi * 2.0).sin() * (v * pi * 2.0).cos()
                + 0.16 * ((u + v) * pi * 3.0).cos()
                + 0.10 * (u * pi * 4.0).sin())
            .clamp(0.02, 0.98);
            hm[(y * IMG_W + x) as usize] = h;
            hm_min = hm_min.min(h);
            hm_max = hm_max.max(h);
            let gpu_h = read_f32_tex(hm_rb, out_pitch, x, y);
            let err = (gpu_h - h).abs();
            max_hm_err = max_hm_err.max(err);
            assert!(
                err < 1e-4,
                "heightmap ({x},{y}) mismatch: gpu={gpu_h} cpu={h}"
            );
        }
    }

    let mut normals = vec![[0.0f32; 3]; (IMG_W * IMG_H) as usize];
    for y in 0..IMG_H as i32 {
        for x in 0..IMG_W as i32 {
            let xl = (x - 1).max(0) as u32;
            let xr = (x + 1).min(63) as u32;
            let yu = (y - 1).max(0) as u32;
            let yd = (y + 1).min(63) as u32;
            let dhdx =
                (hm[(y as u32 * IMG_W + xr) as usize] - hm[(y as u32 * IMG_W + xl) as usize]) * 6.0;
            let dhdy =
                (hm[(yd * IMG_W + x as u32) as usize] - hm[(yu * IMG_W + x as u32) as usize]) * 6.0;
            let n = normalize3([-dhdx, 1.0, -dhdy]);
            normals[(y as u32 * IMG_W + x as u32) as usize] = [
                round_f32_via_f16(n[0]),
                round_f32_via_f16(n[1]),
                round_f32_via_f16(n[2]),
            ];
        }
    }

    // Standard bilinear texture sample (CLAMP) matching VS SampleLevel(gLinearClamp, uv, 0)
    let sample_hm_linear = |u: f32, v: f32| -> f32 {
        let fx = u * 64.0 - 0.5;
        let fy = v * 64.0 - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let c = |ix: i32, iy: i32| -> f32 {
            let cx = ix.clamp(0, 63) as u32;
            let cy = iy.clamp(0, 63) as u32;
            hm[(cy * IMG_W + cx) as usize]
        };
        let h00 = c(x0, y0);
        let h10 = c(x0 + 1, y0);
        let h01 = c(x0, y0 + 1);
        let h11 = c(x0 + 1, y0 + 1);
        let h0 = h00 + (h10 - h00) * tx;
        let h1 = h01 + (h11 - h01) * tx;
        h0 + (h1 - h0) * ty
    };

    let sun_dir = normalize3([0.55, 0.72, 0.42]);
    let valley = [0.18f32, 0.48, 0.22];
    let rock = [0.52f32, 0.44, 0.36];
    let snow = [0.92f32, 0.94, 0.98];
    let fog_color = [0.62f32, 0.74, 0.88];

    let mut max_lsb = 0u8;
    let mut matched_pixels = 0u32;

    // Each cell in the 16x16 global grid covers 4x4 pixels, split into two triangles:
    // tri 0: (u0,v0)-(u1,v0)-(u1,v1) where lx >= ly
    // tri 1: (u0,v0)-(u1,v1)-(u0,v1) where lx < ly
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let cell_x = x / 4;
            let cell_y = y / 4;
            let u0 = (cell_x * 4) as f32 / 64.0;
            let v0 = (cell_y * 4) as f32 / 64.0;
            let u1 = ((cell_x + 1) * 4) as f32 / 64.0;
            let v1 = ((cell_y + 1) * 4) as f32 / 64.0;

            let h00 = sample_hm_linear(u0, v0) * 4.0;
            let h10 = sample_hm_linear(u1, v0) * 4.0;
            let h01 = sample_hm_linear(u0, v1) * 4.0;
            let h11 = sample_hm_linear(u1, v1) * 4.0;

            let fx = ((x % 4) as f32 + 0.5) / 4.0;
            let fy = ((y % 4) as f32 + 0.5) / 4.0;
            let world_y = if fx >= fy {
                // Upper-right triangle (0,0)-(1,0)-(1,1)
                h00 * (1.0 - fx) + h10 * (fx - fy) + h11 * fy
            } else {
                // Lower-left triangle (0,0)-(1,1)-(0,1)
                h00 * (1.0 - fy) + h11 * fx + h01 * (fy - fx)
            };

            let n = normalize3(normals[(y * IMG_W + x) as usize]);
            let h_vs = world_y * 0.25;
            let mut albedo = [0.0f32; 3];
            if h_vs < 0.50 {
                let t = (h_vs * 2.0).clamp(0.0, 1.0);
                for c in 0..3 {
                    albedo[c] = valley[c] * (1.0 - t) + rock[c] * t;
                }
            } else {
                let t = ((h_vs - 0.50) * 2.0).clamp(0.0, 1.0);
                for c in 0..3 {
                    albedo[c] = rock[c] * (1.0 - t) + snow[c] * t;
                }
            }
            let ndotl = dot3(n, sun_dir).max(0.0);
            let fog_h = (2.2 - world_y).max(0.0);
            let fog_factor = 1.0 - (-0.45 * fog_h * fog_h).exp();
            let mut final_rgb = [0.0f32; 3];
            for c in 0..3 {
                let lit = albedo[c] * (0.22 + 0.88 * ndotl);
                final_rgb[c] = lit * (1.0 - fog_factor) + fog_color[c] * fog_factor;
            }
            let exp_px = rgba_f32_to_u8([final_rgb[0], final_rgb[1], final_rgb[2], 1.0]);
            let got_px = read_rgba8(rt_rb, out_pitch, x, y);
            let diff = max_rgba_diff(got_px, exp_px);
            max_lsb = max_lsb.max(diff);
            assert!(
                diff <= 1,
                "test3 pixel ({x},{y}) mismatch: got={got_px:?} exp={exp_px:?} world_y={world_y:.4}"
            );
            matched_pixels += 1;
        }
    }

    eprintln!(
        "[entry851 PASS] terrain_patches_cull_fog ({}): draw_args={draw_args:?} draw_count={draw_count} hm=[{hm_min:.3}..{hm_max:.3}] max_hm_err={max_hm_err:.6} pixels={matched_pixels}/4096 max_lsb={max_lsb}",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, "terrain_patches_cull_fog");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
