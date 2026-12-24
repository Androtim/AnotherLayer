//! Entry #844: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **GPU-Driven Multi-LOD Instance Selection + Multi-Signature `ExecuteIndirect`
//!    (`SetRootConstants` + `DrawIndexedInstanced`) with Depth-Tested Shadowed Geometry
//!    (`entry844_gpu_lod_selection_multi_sig_execute_indirect_shadowed_dual_adapter`):**
//!    - Compute Pass 1 (`cs_5_0`) classifies 16 scene instances by camera distance into 3 LOD
//!      buckets (LOD0 high-detail cross, LOD1 mid square, LOD2 far bar) plus frustum/distance
//!      culling, accumulating per-bucket counts via `InterlockedAdd`.
//!    - Compute Pass 2 (`cs_5_0`) performs an exclusive prefix sum over the 3 LOD bucket counts
//!      to compute bucket base offsets and writes the surviving draw count to the GPU indirect
//!      count buffer.
//!    - Compute Pass 3 (`cs_5_0`) compacts 52-byte multi-signature indirect records (4-word VS
//!      transform root constants + 4-word PS material root constants + 20-byte
//!      `DrawIndexedInstanced` arguments referencing LOD-specific `first_index`/`vertex_offset`
//!      into a shared vertex/index buffer).
//!    - Graphics Batch 2 renders a `64x64` `D32_FLOAT` shadow map, draws a depth occluder band
//!      (`z = 0.45`) into the main `64x64` color + `D32_FLOAT` target, and executes all surviving
//!      LOD draws via multi-signature `ExecuteIndirect` with `count_buf_id`, verifying exact LOD
//!      bucket counts, `draw_calls == 14`, all `4096/4096` pixels against the CPU oracle, and
//!      strict zero-leak teardown.
//!
//! 2. **4-Cascade Directional Shadow Map (`Texture2DArray` `D32_FLOAT` with Slope-Scaled Depth
//!    Bias) + Receiver Pass with Smooth Cascade Selection & 3x3 Hardware PCF
//!    (`entry844_csm4_slope_bias_smooth_cascade_blend_pcf_dual_adapter`):**
//!    - Allocates a `64x64x4` `R32_TYPELESS` (`D32_FLOAT` DSV / `R32_FLOAT` SRV) 4-slice
//!      `Texture2DArray` shadow atlas and renders 4 depth-only cascade passes (slices `0..4`)
//!      with `depth_bias = 2` and `slope_scaled_depth_bias = 1.5`, including sloped occluders.
//!    - Runs a `64x64` receiver pass sampling the appropriate cascade slice per depth band via
//!      hardware `SampleCmpLevelZero` 3x3 PCF, with smooth linear blending across the 2-pixel
//!      transition zones between adjacent cascades (`0->1`, `1->2`, `2->3`).
//!    - Verifies lit, deep-shadow, and PCF penumbra pixels across all 4 cascade bands, smooth
//!      cross-cascade blending at all 3 split seams, exact interior parity with the CPU oracle,
//!      and strict zero-leak teardown.
//!
//! 3. **Compute 256-Bin Luminance Histogram (`groupshared` + Global Atomic) -> Parallel
//!    Auto-Exposure Adaptation -> ACES Filmic HDR-to-LDR Tone Mapping + sRGB Conversion
//!    (`entry844_compute_luminance_histogram_auto_exposure_aces_tonemap_dual_adapter`):**
//!    - Renders a `64x64` `R16G16B16A16_FLOAT` HDR scene spanning luminance `[0.0, 10.0+]`.
//!    - Compute Pass 2 (`cs_5_0`, `16x16` threadgroups) builds a 256-bin log2 luminance histogram
//!      in `groupshared` memory and merges it into a global `RWStructuredBuffer<uint>` via
//!      `InterlockedAdd`.
//!    - Compute Pass 3 (`cs_5_0`, `256x1x1`) performs a parallel `groupshared` tree reduction over
//!      non-zero bins to compute geometric-mean scene luminance and adapted exposure.
//!    - Graphics Pass 4 (`vs_5_0` + `ps_5_0`) applies adapted exposure, Narkowicz ACES Filmic
//!      tone mapping, and exact piecewise sRGB encoding into `64x64` `R8G8B8A8_UNORM`.
//!    - Verifies exact 256-bin histogram parity (`sum == 4096`), adapted exposure parameters, all
//!      `4096/4096` tonemapped pixels against the CPU f16->ACES->sRGB oracle, and strict
//!      zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecIndirectArg, D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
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

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R16_UINT: u32 = 57;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR: u32 = 0x95;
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
const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 0x0000_0002;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry844")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry844_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry844 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry844] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry844 skip] {label}: executor init failed ({e:?})");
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
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn make_tex2d_array_spec(
    id: u64,
    width: u32,
    height: u32,
    array_size: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3, // D3D12_RESOURCE_DIMENSION_TEXTURE2D
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels: 1,
            sample_count: 1,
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
    depth_bias: i32,
    slope_scaled_depth_bias: f32,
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
        depth_bias,
        slope_scaled_depth_bias,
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

fn tex2d_srv_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn tex2d_array_srv_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    array_size: u32,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size,
        },
    }
}

fn sampler_slot(
    slot: D3d12ExecShaderBindingSpec,
    stages: u32,
    filter: u32,
    address_mode: u32,
    comparison_func: u32,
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
            comparison_func,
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

fn push_u16s(buf: &mut Vec<u8>, vals: &[u16]) {
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn read_u32(bytes: &[u8], index: usize) -> u32 {
    let off = index * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_f32(bytes: &[u8], index: usize) -> f32 {
    f32::from_bits(read_u32(bytes, index))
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

    // Decode binary16 back to f32.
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
        "[entry844 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: GPU-Driven Multi-LOD Selection + Multi-Signature ExecuteIndirect
//         (SetRootConstants + DrawIndexedInstanced) + Depth-Tested Shadowed Geo
// =============================================================================

#[test]
fn entry844_gpu_lod_selection_multi_sig_execute_indirect_shadowed_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("lod_exec_indirect") else {
        return;
    };

    // 16 instances laid out on a 4x4 grid (16x16 px per cell in 64x64 RT).
    // Each instance has:
    //   center_x, center_y (NDC), half_size (0.25 = 8px), depth_z,
    //   distance (selects LOD0 < 20, LOD1 < 50, LOD2 < 100, else culled),
    //   mat_r, mat_g, mat_b.
    struct InstanceSpec {
        col: u32,
        row: u32,
        depth_z: f32,
        distance: f32,
        color: [f32; 3],
    }

    let instances: [InstanceSpec; 16] = [
        // Row 0 (y in [0..16), open sky)
        InstanceSpec {
            col: 0,
            row: 0,
            depth_z: 0.30,
            distance: 10.0,
            color: [0.95, 0.25, 0.20],
        }, // LOD0 lit
        InstanceSpec {
            col: 1,
            row: 0,
            depth_z: 0.32,
            distance: 35.0,
            color: [0.20, 0.90, 0.30],
        }, // LOD1 lit
        InstanceSpec {
            col: 2,
            row: 0,
            depth_z: 0.34,
            distance: 70.0,
            color: [0.25, 0.55, 0.95],
        }, // LOD2 shadowed
        InstanceSpec {
            col: 3,
            row: 0,
            depth_z: 0.30,
            distance: 150.0,
            color: [1.00, 1.00, 0.00],
        }, // culled
        // Row 1 (y in [16..32), open sky)
        InstanceSpec {
            col: 0,
            row: 1,
            depth_z: 0.31,
            distance: 65.0,
            color: [0.90, 0.65, 0.15],
        }, // LOD2 lit
        InstanceSpec {
            col: 1,
            row: 1,
            depth_z: 0.33,
            distance: 140.0,
            color: [1.00, 0.00, 1.00],
        }, // culled
        InstanceSpec {
            col: 2,
            row: 1,
            depth_z: 0.28,
            distance: 12.0,
            color: [0.85, 0.30, 0.85],
        }, // LOD0 shadowed
        InstanceSpec {
            col: 3,
            row: 1,
            depth_z: 0.36,
            distance: 40.0,
            color: [0.20, 0.85, 0.85],
        }, // LOD1 shadowed
        // Row 2 (y in [32..48), bottom half y in [40..48) overlaps depth occluder at z=0.45)
        InstanceSpec {
            col: 0,
            row: 2,
            depth_z: 0.30,
            distance: 42.0,
            color: [0.95, 0.50, 0.25],
        }, // LOD1 lit, in front of occluder
        InstanceSpec {
            col: 1,
            row: 2,
            depth_z: 0.60,
            distance: 15.0,
            color: [0.35, 0.95, 0.55],
        }, // LOD0 lit, partially behind occluder
        InstanceSpec {
            col: 2,
            row: 2,
            depth_z: 0.62,
            distance: 32.0,
            color: [0.55, 0.45, 0.95],
        }, // LOD1 shadowed, partially behind occluder
        InstanceSpec {
            col: 3,
            row: 2,
            depth_z: 0.30,
            distance: 75.0,
            color: [0.90, 0.85, 0.25],
        }, // LOD2 shadowed, in front of occluder
        // Row 3 (y in [48..64), open sky)
        InstanceSpec {
            col: 0,
            row: 3,
            depth_z: 0.35,
            distance: 130.0,
            color: [0.00, 1.00, 1.00],
        }, // culled
        InstanceSpec {
            col: 1,
            row: 3,
            depth_z: 0.35,
            distance: 80.0,
            color: [0.80, 0.35, 0.55],
        }, // LOD2 lit
        InstanceSpec {
            col: 2,
            row: 3,
            depth_z: 0.35,
            distance: 115.0,
            color: [1.00, 0.50, 0.50],
        }, // culled
        InstanceSpec {
            col: 3,
            row: 3,
            depth_z: 0.29,
            distance: 18.0,
            color: [0.40, 0.80, 0.95],
        }, // LOD0 shadowed
    ];

    const NUM_INSTANCES: u32 = 16;
    // 52-byte indirect record = 13 u32s:
    //   [0..4]  VS root constants: (center_x, center_y, half_size, depth_z)
    //   [4..8]  PS root constants: (mat_r, mat_g, mat_b, lod_id_f)
    //   [8..13] DrawIndexedInstanced: (index_count, instance_count, first_index, vertex_offset, first_instance)
    const INDIRECT_STRIDE_BYTES: u32 = 52;

    const CS_CLASSIFY: &str = r#"
struct InstanceDesc {
    float4 geom; // (cx, cy, half_size, depth_z)
    float4 mat;  // (r, g, b, distance)
};

StructuredBuffer<InstanceDesc> gInstances : register(t0);
RWStructuredBuffer<uint> gBucketCounts : register(u0);
RWStructuredBuffer<uint2> gClassified : register(u1); // (lod_or_3_culled, local_slot)

[numthreads(16, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= 16u) return;
    float dist = gInstances[idx].mat.w;
    uint lod = 3u;
    if (dist < 20.0) {
        lod = 0u;
    } else if (dist < 50.0) {
        lod = 1u;
    } else if (dist < 100.0) {
        lod = 2u;
    }
    uint local_slot = 0u;
    if (lod < 3u) {
        InterlockedAdd(gBucketCounts[lod], 1u, local_slot);
    }
    gClassified[idx] = uint2(lod, local_slot);
}
"#;

    const CS_PREFIX: &str = r#"
StructuredBuffer<uint> gBucketCounts : register(t0);
RWStructuredBuffer<uint> gBucketOffsets : register(u0);
RWStructuredBuffer<uint> gIndirectCount : register(u1);

[numthreads(1, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint c0 = gBucketCounts[0];
    uint c1 = gBucketCounts[1];
    uint c2 = gBucketCounts[2];
    gBucketOffsets[0] = 0u;
    gBucketOffsets[1] = c0;
    gBucketOffsets[2] = c0 + c1;
    gIndirectCount[0] = c0 + c1 + c2;
}
"#;

    const CS_SCATTER: &str = r#"
struct InstanceDesc {
    float4 geom; // (cx, cy, half_size, depth_z)
    float4 mat;  // (r, g, b, distance)
};

StructuredBuffer<InstanceDesc> gInstances : register(t0);
StructuredBuffer<uint2> gClassified : register(t1);
StructuredBuffer<uint> gBucketOffsets : register(t2);
RWStructuredBuffer<uint> gIndirectArgs : register(u0);

[numthreads(16, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= 16u) return;
    uint2 cls = gClassified[idx];
    uint lod = cls.x;
    if (lod >= 3u) return;

    uint dst_cmd = gBucketOffsets[lod] + cls.y;
    uint base = dst_cmd * 13u;

    InstanceDesc inst = gInstances[idx];
    // VS root constants (4 words)
    gIndirectArgs[base + 0u] = asuint(inst.geom.x);
    gIndirectArgs[base + 1u] = asuint(inst.geom.y);
    gIndirectArgs[base + 2u] = asuint(inst.geom.z);
    gIndirectArgs[base + 3u] = asuint(inst.geom.w);
    // PS root constants (4 words)
    gIndirectArgs[base + 4u] = asuint(inst.mat.x);
    gIndirectArgs[base + 5u] = asuint(inst.mat.y);
    gIndirectArgs[base + 6u] = asuint(inst.mat.z);
    gIndirectArgs[base + 7u] = asuint((float)lod);

    // LOD geometry table in shared VB/IB:
    //   LOD0 (cross): 12 indices, first_index=0,  vertex_offset=0
    //   LOD1 (sq):     6 indices, first_index=12, vertex_offset=8
    //   LOD2 (bar):    6 indices, first_index=18, vertex_offset=12
    uint index_count = (lod == 0u) ? 12u : 6u;
    uint first_index = (lod == 0u) ? 0u : ((lod == 1u) ? 12u : 18u);
    uint vertex_offset = (lod == 0u) ? 0u : ((lod == 1u) ? 8u : 12u);

    gIndirectArgs[base + 8u]  = index_count;
    gIndirectArgs[base + 9u]  = 1u;
    gIndirectArgs[base + 10u] = first_index;
    gIndirectArgs[base + 11u] = vertex_offset;
    gIndirectArgs[base + 12u] = 0u;
}
"#;

    const SHADOW_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};
float4 VSMain(VsIn input) : SV_Position {
    return float4(input.pos, 1.0);
}
"#;

    const OCCLUDER_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};
float4 VSMain(VsIn input) : SV_Position {
    return float4(input.pos, 1.0);
}
"#;

    const OCCLUDER_PS: &str = r#"
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    return float4(0.35, 0.35, 0.40, 1.0);
}
"#;

    const INST_VS: &str = r#"
cbuffer VsParams : register(b0) {
    float4 gGeom; // (cx, cy, half_size, depth_z)
};
struct VsIn {
    float2 pos : POSITION;
};
struct VsOut {
    float4 pos : SV_Position;
    float depth_z : TEXCOORD0;
};
VsOut VSMain(VsIn input) {
    VsOut o;
    float2 p = gGeom.xy + input.pos * gGeom.z;
    o.pos = float4(p, gGeom.w, 1.0);
    o.depth_z = gGeom.w;
    return o;
}
"#;

    const INST_PS: &str = r#"
cbuffer PsParams : register(b0) {
    float4 gMat; // (r, g, b, lod_id)
};
Texture2D<float> gShadowMap : register(t0);
SamplerState gPointSamp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float depth_z : TEXCOORD0;
};
float4 PSMain(PsIn input) : SV_Target0 {
    float2 uv = input.pos.xy / 64.0;
    float sm_depth = gShadowMap.SampleLevel(gPointSamp, uv, 0.0);
    float shadow = (input.depth_z > sm_depth + 0.01) ? 0.40 : 1.0;
    return float4(gMat.rgb * shadow, 1.0);
}
"#;

    let (cs_cls_spv, cs_cls_b) = compile_hlsl_stage(
        "e844_t1_cls",
        CS_CLASSIFY,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (cs_pre_spv, cs_pre_b) = compile_hlsl_stage(
        "e844_t1_pre",
        CS_PREFIX,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (cs_sca_spv, cs_sca_b) = compile_hlsl_stage(
        "e844_t1_sca",
        CS_SCATTER,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (sh_vs_spv, sh_vs_b) = compile_hlsl_stage(
        "e844_t1_sh_vs",
        SHADOW_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (occ_vs_spv, occ_vs_b) = compile_hlsl_stage(
        "e844_t1_occ_vs",
        OCCLUDER_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (occ_ps_spv, occ_ps_b) = compile_hlsl_stage(
        "e844_t1_occ_ps",
        OCCLUDER_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (inst_vs_spv, inst_vs_b) = compile_hlsl_stage(
        "e844_t1_inst_vs",
        INST_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (inst_ps_spv, inst_ps_b) = compile_hlsl_stage(
        "e844_t1_inst_ps",
        INST_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    // Upload instance table.
    let mut inst_bytes = Vec::with_capacity(NUM_INSTANCES as usize * 32);
    for inst in &instances {
        let cx = -0.75 + inst.col as f32 * 0.5;
        let cy = 0.75 - inst.row as f32 * 0.5;
        push_f32s(
            &mut inst_bytes,
            &[
                cx,
                cy,
                0.25,
                inst.depth_z,
                inst.color[0],
                inst.color[1],
                inst.color[2],
                inst.distance,
            ],
        );
    }

    // Shared LOD vertex buffer (16 vertices, 8 bytes each: float2 local pos in [-1, 1]):
    //   0..8:  LOD0 cross (horizontal [-0.75,0.75]x[-0.25,0.25] + vertical [-0.25,0.25]x[-0.75,0.75])
    //   8..12: LOD1 square [-0.625,0.625]^2
    //  12..16: LOD2 horizontal bar [-0.625,0.625]x[-0.25,0.25]
    let lod_verts: [[f32; 2]; 16] = [
        // LOD0 horiz bar (0..4)
        [-0.75, -0.25],
        [0.75, -0.25],
        [0.75, 0.25],
        [-0.75, 0.25],
        // LOD0 vert bar (4..8)
        [-0.25, -0.75],
        [0.25, -0.75],
        [0.25, 0.75],
        [-0.25, 0.75],
        // LOD1 square (8..12, local indices 0..4 with vertex_offset=8)
        [-0.625, -0.625],
        [0.625, -0.625],
        [0.625, 0.625],
        [-0.625, 0.625],
        // LOD2 bar (12..16, local indices 0..4 with vertex_offset=12)
        [-0.625, -0.25],
        [0.625, -0.25],
        [0.625, 0.25],
        [-0.625, 0.25],
    ];
    let mut lod_vb_bytes = Vec::with_capacity(lod_verts.len() * 8);
    for v in &lod_verts {
        push_f32s(&mut lod_vb_bytes, v);
    }

    let lod_indices: [u16; 24] = [
        // LOD0 (12 indices, first_index=0, vertex_offset=0)
        0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7,
        // LOD1 (6 indices, first_index=12, vertex_offset=8)
        0, 1, 2, 0, 2, 3, // LOD2 (6 indices, first_index=18, vertex_offset=12)
        0, 1, 2, 0, 2, 3,
    ];
    let mut lod_ib_bytes = Vec::with_capacity(lod_indices.len() * 2);
    push_u16s(&mut lod_ib_bytes, &lod_indices);

    // Shadow caster (right half: x in [32, 64) -> ndc_x in [0.0, 1.0], z=0.20)
    // and depth occluder band (y in [40, 48) -> ndc_y in [-0.5, -0.25], z=0.45).
    let static_quads: [[f32; 3]; 12] = [
        // Shadow caster (verts 0..6)
        [0.0, -1.0, 0.20],
        [1.0, -1.0, 0.20],
        [1.0, 1.0, 0.20],
        [0.0, -1.0, 0.20],
        [1.0, 1.0, 0.20],
        [0.0, 1.0, 0.20],
        // Depth occluder band (verts 6..12)
        [-1.0, -0.5, 0.45],
        [1.0, -0.5, 0.45],
        [1.0, -0.25, 0.45],
        [-1.0, -0.5, 0.45],
        [1.0, -0.25, 0.45],
        [-1.0, -0.25, 0.45],
    ];
    let mut static_vb_bytes = Vec::with_capacity(static_quads.len() * 12);
    for v in &static_quads {
        push_f32s(&mut static_vb_bytes, v);
    }

    let zero_u32_3 = vec![0u8; 16];
    let args_buf_size = u64::from(NUM_INSTANCES) * u64::from(INDIRECT_STRIDE_BYTES);
    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_size = u64::from(rt_pitch) * u64::from(IMG_H);

    const ID_INST_BUF: u64 = 844_101;
    const ID_ZERO_UP: u64 = 844_102;
    const ID_BUCKET_COUNTS: u64 = 844_103;
    const ID_CLASSIFIED: u64 = 844_104;
    const ID_BUCKET_OFFSETS: u64 = 844_105;
    const ID_INDIRECT_ARGS_GPU: u64 = 844_106;
    const ID_INDIRECT_COUNT_GPU: u64 = 844_107;
    const ID_INDIRECT_ARGS_HV: u64 = 844_108;
    const ID_INDIRECT_COUNT_HV: u64 = 844_109;
    const ID_COUNTS_RB: u64 = 844_110;
    const ID_OFFSETS_RB: u64 = 844_111;
    const ID_LOD_VB: u64 = 844_112;
    const ID_LOD_IB: u64 = 844_113;
    const ID_STATIC_VB: u64 = 844_114;
    const ID_SHADOW_TEX: u64 = 844_115;
    const ID_MAIN_RT: u64 = 844_116;
    const ID_MAIN_DSV: u64 = 844_117;
    const ID_RT_RB: u64 = 844_118;

    const PSO_CS_CLS: u64 = 844_150;
    const PSO_CS_PRE: u64 = 844_151;
    const PSO_CS_SCA: u64 = 844_152;
    const PSO_SHADOW: u64 = 844_153;
    const PSO_OCCLUDER: u64 = 844_154;
    const PSO_INST: u64 = 844_155;

    let all_resources = vec![
        make_buffer_spec(ID_INST_BUF, inst_bytes.len() as u64, true, false),
        make_buffer_spec(ID_ZERO_UP, zero_u32_3.len() as u64, true, false),
        make_buffer_spec(ID_BUCKET_COUNTS, 16, false, false),
        make_buffer_spec(ID_CLASSIFIED, u64::from(NUM_INSTANCES) * 8, false, false),
        make_buffer_spec(ID_BUCKET_OFFSETS, 16, false, false),
        make_buffer_spec(ID_INDIRECT_ARGS_GPU, args_buf_size, false, false),
        make_buffer_spec(ID_INDIRECT_COUNT_GPU, 16, false, false),
        make_buffer_spec(ID_INDIRECT_ARGS_HV, args_buf_size, false, true),
        make_buffer_spec(ID_INDIRECT_COUNT_HV, 16, false, true),
        make_buffer_spec(ID_COUNTS_RB, 16, false, true),
        make_buffer_spec(ID_OFFSETS_RB, 16, false, true),
        make_buffer_spec(ID_LOD_VB, lod_vb_bytes.len() as u64, true, false),
        make_buffer_spec(ID_LOD_IB, lod_ib_bytes.len() as u64, true, false),
        make_buffer_spec(ID_STATIC_VB, static_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            ID_SHADOW_TEX,
            IMG_W,
            IMG_H,
            DXGI_FORMAT_R32_TYPELESS,
            true,
            false,
        ),
        make_tex2d_spec(
            ID_MAIN_RT,
            IMG_W,
            IMG_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_MAIN_DSV,
            IMG_W,
            IMG_H,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_buffer_spec(ID_RT_RB, rt_rb_size, false, true),
    ];

    let cs_cls_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS_CLS,
        cs_spirv: cs_cls_spv,
        bindings: cs_cls_b.clone(),
    };
    let cs_pre_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS_PRE,
        cs_spirv: cs_pre_spv,
        bindings: cs_pre_b.clone(),
    };
    let cs_sca_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS_SCA,
        cs_spirv: cs_sca_spv,
        bindings: cs_sca_b.clone(),
    };

    // Batch 1: Compute LOD classification + prefix sum + multi-signature indirect compaction.
    let cls_t0 = find_binding(&cs_cls_b, &[2], 0);
    let cls_u0 = find_binding(&cs_cls_b, &[4], 0);
    let cls_u1 = find_binding(&cs_cls_b, &[4], 1);

    let pre_t0 = find_binding(&cs_pre_b, &[2], 0);
    let pre_u0 = find_binding(&cs_pre_b, &[4], 0);
    let pre_u1 = find_binding(&cs_pre_b, &[4], 1);

    let sca_t0 = find_binding(&cs_sca_b, &[2], 0);
    let sca_t1 = find_binding(&cs_sca_b, &[2], 1);
    let sca_t2 = find_binding(&cs_sca_b, &[2], 2);
    let sca_u0 = find_binding(&cs_sca_b, &[4], 0);

    let batch1_cmds = vec![
        barrier_cmd(ID_BUCKET_COUNTS, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_BUCKET_COUNTS,
            dst_offset: 0,
            src_id: ID_ZERO_UP,
            src_offset: 0,
            num_bytes: 16,
        },
        barrier_cmd(
            ID_BUCKET_COUNTS,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(ID_CLASSIFIED, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_CLS,
            bindings: vec![
                storage_buf_slot(
                    cls_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_INST_BUF,
                    0,
                    inst_bytes.len() as u64,
                ),
                storage_buf_slot(cls_u0, SHADER_STAGE_COMPUTE_BIT, ID_BUCKET_COUNTS, 0, 16),
                storage_buf_slot(
                    cls_u1,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_CLASSIFIED,
                    0,
                    u64::from(NUM_INSTANCES) * 8,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ID_BUCKET_COUNTS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_CLASSIFIED,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(ID_BUCKET_OFFSETS, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(
            ID_INDIRECT_COUNT_GPU,
            0,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_PRE,
            bindings: vec![
                storage_buf_slot(pre_t0, SHADER_STAGE_COMPUTE_BIT, ID_BUCKET_COUNTS, 0, 16),
                storage_buf_slot(pre_u0, SHADER_STAGE_COMPUTE_BIT, ID_BUCKET_OFFSETS, 0, 16),
                storage_buf_slot(
                    pre_u1,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_INDIRECT_COUNT_GPU,
                    0,
                    16,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ID_BUCKET_OFFSETS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_INDIRECT_ARGS_GPU,
            0,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_SCA,
            bindings: vec![
                storage_buf_slot(
                    sca_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_INST_BUF,
                    0,
                    inst_bytes.len() as u64,
                ),
                storage_buf_slot(
                    sca_t1,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_CLASSIFIED,
                    0,
                    u64::from(NUM_INSTANCES) * 8,
                ),
                storage_buf_slot(sca_t2, SHADER_STAGE_COMPUTE_BIT, ID_BUCKET_OFFSETS, 0, 16),
                storage_buf_slot(
                    sca_u0,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_INDIRECT_ARGS_GPU,
                    0,
                    args_buf_size,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ID_INDIRECT_ARGS_GPU,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_INDIRECT_COUNT_GPU,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_BUCKET_COUNTS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_BUCKET_OFFSETS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_INDIRECT_ARGS_HV,
            dst_offset: 0,
            src_id: ID_INDIRECT_ARGS_GPU,
            src_offset: 0,
            num_bytes: args_buf_size,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_INDIRECT_COUNT_HV,
            dst_offset: 0,
            src_id: ID_INDIRECT_COUNT_GPU,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_COUNTS_RB,
            dst_offset: 0,
            src_id: ID_BUCKET_COUNTS,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_OFFSETS_RB,
            dst_offset: 0,
            src_id: ID_BUCKET_OFFSETS,
            src_offset: 0,
            num_bytes: 16,
        },
    ];

    let batch1 = exec
        .execute_batch(
            &all_resources,
            &[
                (ID_INST_BUF, inst_bytes.as_slice()),
                (ID_ZERO_UP, zero_u32_3.as_slice()),
                (ID_LOD_VB, lod_vb_bytes.as_slice()),
                (ID_LOD_IB, lod_ib_bytes.as_slice()),
                (ID_STATIC_VB, static_vb_bytes.as_slice()),
            ],
            &[
                (ID_COUNTS_RB, 16),
                (ID_OFFSETS_RB, 16),
                (ID_INDIRECT_COUNT_HV, 16),
            ],
            &[],
            &[cs_cls_pso, cs_pre_pso, cs_sca_pso],
            &batch1_cmds,
            None,
        )
        .expect("entry844 test1 batch1 compute");
    assert_eq!(batch1.compute_dispatches, 3);

    let counts_rb = find_rb(&batch1.readback_buffers, ID_COUNTS_RB);
    let offsets_rb = find_rb(&batch1.readback_buffers, ID_OFFSETS_RB);
    let icount_rb = find_rb(&batch1.readback_buffers, ID_INDIRECT_COUNT_HV);
    let bucket_counts = [
        read_u32(counts_rb, 0),
        read_u32(counts_rb, 1),
        read_u32(counts_rb, 2),
    ];
    let bucket_offsets = [
        read_u32(offsets_rb, 0),
        read_u32(offsets_rb, 1),
        read_u32(offsets_rb, 2),
    ];
    let total_surviving = read_u32(icount_rb, 0);
    assert_eq!(bucket_counts, [4, 4, 4], "LOD bucket counts mismatch");
    assert_eq!(bucket_offsets, [0, 4, 8], "LOD prefix-sum offsets mismatch");
    assert_eq!(total_surviving, 12, "total surviving draw count mismatch");

    // Batch 2: Shadow map pass + depth occluder pass + ExecuteIndirect multi-signature LOD draw.
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;

    let pso_shadow = make_gfx_pso(
        PSO_SHADOW,
        sh_vs_spv,
        None,
        sh_vs_b,
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        [0u32; 8],
        0,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS,
        0,
        0.0,
    );

    let pso_occluder = make_gfx_pso(
        PSO_OCCLUDER,
        occ_vs_spv,
        Some(occ_ps_spv),
        merge_bindings(&[&occ_vs_b, &occ_ps_b]),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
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
        D3D12_COMPARISON_FUNC_LESS,
        0,
        0.0,
    );

    let inst_merged = merge_bindings(&[&inst_vs_b, &inst_ps_b]);
    let vs_b0 = find_binding(&inst_vs_b, &[0], 0);
    let ps_b0 = find_binding(&inst_ps_b, &[0], 0);
    let ps_t0 = find_binding(&inst_ps_b, &[1], 0);
    let ps_s0 = find_binding(&inst_ps_b, &[3], 0);

    let pso_inst = make_gfx_pso(
        PSO_INST,
        inst_vs_spv,
        Some(inst_ps_spv),
        inst_merged,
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
        D3D12_COMPARISON_FUNC_LESS,
        0,
        0.0,
    );

    let bg_f32 = [0.08_f32, 0.10, 0.14, 1.0];
    let occ_f32 = [0.35_f32, 0.35, 0.40, 1.0];

    let batch2_cmds = vec![
        barrier_cmd(
            ID_STATIC_VB,
            0,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            ID_LOD_VB,
            0,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(ID_LOD_IB, 0, D3D12_RESOURCE_STATE_INDEX_BUFFER),
        // Pass 2A: Shadow map
        barrier_cmd(ID_SHADOW_TEX, 0, D3D12_RESOURCE_STATE_DEPTH_WRITE),
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_SHADOW_TEX,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget::mip(ID_SHADOW_TEX, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_STATIC_VB, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADOW,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_SHADOW_TEX,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        // Pass 2B: Main color + depth occluder + multi-signature ExecuteIndirect
        barrier_cmd(ID_MAIN_RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        barrier_cmd(ID_MAIN_DSV, 0, D3D12_RESOURCE_STATE_DEPTH_WRITE),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_MAIN_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_MAIN_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_MAIN_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_MAIN_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_STATIC_VB, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_OCCLUDER,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_LOD_VB, 0, 8)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((ID_LOD_IB, 0, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::ExecuteIndirect {
            pso_id: PSO_INST,
            bindings: vec![
                inline_cbv_slot(vs_b0, SHADER_STAGE_VERTEX_BIT, vec![0; 4]),
                inline_cbv_slot(ps_b0, SHADER_STAGE_FRAGMENT_BIT, vec![0; 4]),
                tex2d_srv_slot(
                    ps_t0,
                    SHADER_STAGE_FRAGMENT_BIT,
                    ID_SHADOW_TEX,
                    DXGI_FORMAT_R32_FLOAT,
                ),
                sampler_slot(
                    ps_s0,
                    SHADER_STAGE_FRAGMENT_BIT,
                    D3D12_FILTER_MIN_MAG_MIP_POINT,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    D3D12_COMPARISON_FUNC_NEVER,
                ),
            ],
            args: vec![
                D3d12ExecIndirectArg::SetRootConstants {
                    spirv_binding: vs_b0.spirv_binding,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values: 4,
                },
                D3d12ExecIndirectArg::SetRootConstants {
                    spirv_binding: ps_b0.spirv_binding,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values: 4,
                },
                D3d12ExecIndirectArg::DrawIndexedInstanced,
            ],
            arg_buf_id: ID_INDIRECT_ARGS_HV,
            arg_offset: 0,
            count_buf_id: Some(ID_INDIRECT_COUNT_HV),
            count_offset: 0,
            max_count: NUM_INSTANCES,
            stride: INDIRECT_STRIDE_BYTES,
        },
        barrier_cmd(
            ID_MAIN_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RT_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_MAIN_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch2 = exec
        .execute_batch(
            &[],
            &[],
            &[(ID_RT_RB, rt_rb_size as usize)],
            &[pso_shadow, pso_occluder, pso_inst],
            &[],
            &batch2_cmds,
            None,
        )
        .expect("entry844 test1 batch2 graphics");
    assert_eq!(
        batch2.draw_calls, 14,
        "expected 1 shadow + 1 occluder + 12 indirect LOD draws"
    );

    let img = find_rb(&batch2.readback_buffers, ID_RT_RB);
    let bg_u8 = rgba_f32_to_u8(bg_f32);
    let occ_u8 = rgba_f32_to_u8(occ_f32);

    let mut lod_lit_px = [0u32; 3];
    let mut lod_shd_px = [0u32; 3];
    let mut occluder_px = 0u32;
    let mut bg_px = 0u32;
    let mut max_lsb = 0u8;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let col = x / 16;
            let row = y / 16;
            let inst = &instances[(row * 4 + col) as usize];
            let lx = (x as f32 + 0.5) - (col as f32 * 16.0 + 8.0);
            let ly = (y as f32 + 0.5) - (row as f32 * 16.0 + 8.0);
            // Local coordinates in [-1, 1] relative to half_size = 8px.
            let ux = lx / 8.0;
            let uy = -ly / 8.0;

            let lod = if inst.distance < 20.0 {
                Some(0usize)
            } else if inst.distance < 50.0 {
                Some(1usize)
            } else if inst.distance < 100.0 {
                Some(2usize)
            } else {
                None
            };

            let hit_inst = match lod {
                Some(0) => {
                    (ux.abs() <= 0.75 && uy.abs() <= 0.25) || (ux.abs() <= 0.25 && uy.abs() <= 0.75)
                }
                Some(1) => ux.abs() <= 0.625 && uy.abs() <= 0.625,
                Some(2) => ux.abs() <= 0.625 && uy.abs() <= 0.25,
                _ => false,
            };

            let in_occluder = (40..48).contains(&y);
            let expected = if hit_inst && (!in_occluder || inst.depth_z < 0.45) {
                let shadowed = x >= 32;
                let sf = if shadowed { 0.40 } else { 1.0 };
                let l = lod.unwrap();
                if shadowed {
                    lod_shd_px[l] += 1;
                } else {
                    lod_lit_px[l] += 1;
                }
                rgba_f32_to_u8([
                    inst.color[0] * sf,
                    inst.color[1] * sf,
                    inst.color[2] * sf,
                    1.0,
                ])
            } else if in_occluder {
                occluder_px += 1;
                occ_u8
            } else {
                bg_px += 1;
                bg_u8
            };

            let actual = read_rgba8(img, rt_pitch, x, y);
            let diff = max_rgba_diff(actual, expected);
            max_lsb = max_lsb.max(diff);
            assert!(
                diff <= 1,
                "pixel ({x},{y}) mismatch on {}: got={actual:?} exp={expected:?} diff={diff}",
                caps.device_name
            );
        }
    }

    for l in 0..3 {
        assert!(lod_lit_px[l] > 0, "LOD{l} missing lit pixels");
        assert!(lod_shd_px[l] > 0, "LOD{l} missing shadowed pixels");
    }
    assert!(occluder_px > 0, "missing depth-occluder pixels");
    assert!(bg_px > 0, "missing background/culled pixels");
    eprintln!(
        "[entry844 test1 PASS] adapter=`{}` buckets={bucket_counts:?} offsets={bucket_offsets:?} draws={} lod_lit={lod_lit_px:?} lod_shd={lod_shd_px:?} occ_px={occluder_px} bg_px={bg_px} pixels=4096/4096 max_lsb={max_lsb}",
        caps.device_name, batch2.draw_calls
    );

    let resource_ids: Vec<u64> = all_resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &resource_ids, "lod_exec_indirect");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 2: 4-Cascade Directional Shadow Map (Texture2DArray D32F + Slope Bias)
//         + Receiver Pass with Smooth Cascade Selection & 3x3 Hardware PCF
// =============================================================================

#[test]
fn entry844_csm4_slope_bias_smooth_cascade_blend_pcf_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("csm4_smooth_pcf") else {
        return;
    };

    const SHADOW_SZ: u32 = 64;

    const DEPTH_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};
float4 VSMain(VsIn input) : SV_Position {
    return float4(input.pos, 1.0);
}
"#;

    const RECV_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut VSMain(uint vid : SV_VertexID) {
    float2 pos = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? -3.0 : 1.0);
    VsOut o;
    o.pos = float4(pos, 0.0, 1.0);
    o.uv = float2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return o;
}
"#;

    const RECV_PS: &str = r#"
Texture2DArray<float> gShadowAtlas : register(t0);
SamplerComparisonState gShadowCmp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float SampleCascadePcf(float2 uv, float slice, float cmp_z) {
    float2 texel = float2(1.0 / 64.0, 1.0 / 64.0);
    float sum = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float2 suv = clamp(uv + float2((float)dx, (float)dy) * texel, 0.0, 1.0);
            sum += gShadowAtlas.SampleCmpLevelZero(gShadowCmp, float3(suv, slice), cmp_z);
        }
    }
    return sum / 9.0;
}

float4 PSMain(PsIn input) : SV_Target0 {
    float py = input.pos.y; // [0.5 .. 63.5]
    float band_f = floor(clamp(py / 16.0, 0.0, 3.0));
    float local_y = py - band_f * 16.0;
    float2 sample_uv = float2(input.uv.x, 0.5);

    // Receiver sits at z = 0.52 (behind sloped blockers at z in [0.22..0.38], in front of 1.0).
    float cmp_z = 0.52;
    float lit0 = SampleCascadePcf(sample_uv, band_f, cmp_z);

    // Smooth cascade blend across bottom 2 pixels of bands 0, 1, 2 (local_y in [14.0, 16.0)).
    float blend_t = 0.0;
    float lit = lit0;
    if (band_f < 2.5 && local_y > 13.75) {
        blend_t = saturate((local_y - 13.75) / 2.25);
        float lit1 = SampleCascadePcf(sample_uv, band_f + 1.0, cmp_z);
        lit = lerp(lit0, lit1, blend_t);
    }

    float cascade_vis = (band_f + blend_t) / 3.0;
    float3 color = float3(
        0.15 + 0.80 * lit,
        0.12 + 0.60 * lit + 0.20 * cascade_vis,
        0.20 + 0.55 * lit
    );
    return float4(color, 1.0);
}
"#;

    let (d_vs_spv, d_vs_b) = compile_hlsl_stage(
        "e844_t2_dvs",
        DEPTH_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (r_vs_spv, r_vs_b) = compile_hlsl_stage(
        "e844_t2_rvs",
        RECV_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (r_ps_spv, r_ps_b) = compile_hlsl_stage(
        "e844_t2_rps",
        RECV_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    // 4 distinct cascade occluder spans in u in [0, 1] (mapped to NDC x = u*2 - 1),
    // using sloped depth z(u) in [0.24..0.36] so slope-scaled depth bias is active.
    //   Cascade 0: u in [0.125, 0.375] (x in [8, 24))
    //   Cascade 1: u in [0.250, 0.5625] (x in [16, 36))
    //   Cascade 2: u in [0.4375, 0.750] (x in [28, 48))
    //   Cascade 3: u in [0.1875, 0.4375] (x in [12, 28)) AND [0.625, 0.875] (x in [40, 56))
    let slice_spans: [&[(f32, f32)]; 4] = [
        &[(0.125, 0.375)],
        &[(0.250, 0.5625)],
        &[(0.4375, 0.750)],
        &[(0.1875, 0.4375), (0.625, 0.875)],
    ];

    let mut vb_bytes = Vec::new();
    let mut slice_draw_ranges: [(u32, u32); 4] = [(0, 0); 4];
    let mut vert_cursor = 0u32;
    for (s, spans) in slice_spans.iter().enumerate() {
        let start = vert_cursor;
        for &(u0, u1) in *spans {
            let x0 = u0 * 2.0 - 1.0;
            let x1 = u1 * 2.0 - 1.0;
            let z0 = 0.24 + 0.04 * (s as f32);
            let z1 = z0 + 0.08; // Sloped occluder!
            let quad: [[f32; 3]; 6] = [
                [x0, -1.0, z0],
                [x1, -1.0, z1],
                [x1, 1.0, z1],
                [x0, -1.0, z0],
                [x1, 1.0, z1],
                [x0, 1.0, z0],
            ];
            for v in &quad {
                push_f32s(&mut vb_bytes, v);
            }
            vert_cursor += 6;
        }
        slice_draw_ranges[s] = (start, vert_cursor - start);
    }

    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_size = u64::from(rt_pitch) * u64::from(IMG_H);

    const ID_VB: u64 = 844_201;
    const ID_SHADOW_ATLAS: u64 = 844_202;
    const ID_OUT_RT: u64 = 844_203;
    const ID_RT_RB: u64 = 844_204;
    const PSO_DEPTH: u64 = 844_250;
    const PSO_RECV: u64 = 844_251;

    let resources = vec![
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_array_spec(
            ID_SHADOW_ATLAS,
            SHADOW_SZ,
            SHADOW_SZ,
            4,
            DXGI_FORMAT_R32_TYPELESS,
            true,
            false,
        ),
        make_tex2d_spec(
            ID_OUT_RT,
            IMG_W,
            IMG_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_RT_RB, rt_rb_size, false, true),
    ];

    let pso_depth = make_gfx_pso(
        PSO_DEPTH,
        d_vs_spv,
        None,
        d_vs_b,
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        [0u32; 8],
        0,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS_EQUAL,
        2,   // constant depth bias
        1.5, // slope-scaled depth bias
    );

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pso_recv = make_gfx_pso(
        PSO_RECV,
        r_vs_spv,
        Some(r_ps_spv),
        merge_bindings(&[&r_vs_b, &r_ps_b]),
        Vec::new(),
        Vec::new(),
        rtv_formats,
        1,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_LESS_EQUAL,
        0,
        0.0,
    );

    let t0_slot = find_binding(&r_ps_b, &[1, 8], 0);
    let s0_slot = find_binding(&r_ps_b, &[3], 0);

    let mut cmds = vec![
        barrier_cmd(ID_VB, 0, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
        barrier_cmd(ID_SHADOW_ATLAS, 0, D3D12_RESOURCE_STATE_DEPTH_WRITE),
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_SHADOW_ATLAS,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 4,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[
            0.0,
            0.0,
            SHADOW_SZ as f32,
            SHADOW_SZ as f32,
            0.0,
            1.0,
        ]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, SHADOW_SZ as i32, SHADOW_SZ as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 12)],
        },
    ];

    for (slice, &(first_v, count_v)) in slice_draw_ranges.iter().enumerate() {
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget {
                resource_id: ID_SHADOW_ATLAS,
                mip_slice: 0,
                first_array_slice: slice as u32,
                array_size: 1,
            }),
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH,
            bindings: Vec::new(),
            vertex_count: count_v,
            instance_count: 1,
            first_vertex: first_v,
            first_instance: 0,
        });
    }

    cmds.extend([
        barrier_cmd(
            ID_SHADOW_ATLAS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(ID_OUT_RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_OUT_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_RECV,
            bindings: vec![
                tex2d_array_srv_slot(
                    t0_slot,
                    SHADER_STAGE_FRAGMENT_BIT,
                    ID_SHADOW_ATLAS,
                    4,
                    DXGI_FORMAT_R32_FLOAT,
                ),
                sampler_slot(
                    s0_slot,
                    SHADER_STAGE_FRAGMENT_BIT,
                    D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    D3D12_COMPARISON_FUNC_LESS_EQUAL,
                ),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_OUT_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RT_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_OUT_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let batch = exec
        .execute_batch(
            &resources,
            &[(ID_VB, vb_bytes.as_slice())],
            &[(ID_RT_RB, rt_rb_size as usize)],
            &[pso_depth, pso_recv],
            &[],
            &cmds,
            None,
        )
        .expect("entry844 test2 csm4 execute_batch");
    assert_eq!(batch.draw_calls, 5, "expected 4 shadow draws + 1 receiver");

    let img = find_rb(&batch.readback_buffers, ID_RT_RB);

    let cpu_shadow_texel = |slice: usize, tx: i32| -> f32 {
        let clamped = tx.clamp(0, (SHADOW_SZ as i32) - 1);
        let u = (clamped as f32 + 0.5) / SHADOW_SZ as f32;
        let occluded = slice_spans[slice]
            .iter()
            .any(|&(u0, u1)| u >= u0 && u <= u1);
        if occluded {
            0.0
        } else {
            1.0
        }
    };

    let cpu_pcf = |slice: usize, x: u32| -> f32 {
        let mut sum = 0.0_f32;
        for dx in -1..=1 {
            // All 3 dy rows have identical depth because occluders span full Y [-1, 1].
            sum += 3.0 * cpu_shadow_texel(slice, x as i32 + dx);
        }
        sum / 9.0
    };

    let mut band_lit_px = [0u32; 4];
    let mut band_shd_px = [0u32; 4];
    let mut band_pen_px = [0u32; 4];
    let mut blend_seam_px = [0u32; 3];
    let mut max_interior_lsb = 0u8;
    let mut max_edge_lsb = 0u8;

    for y in 0..IMG_H {
        let py = y as f32 + 0.5;
        let band = ((py / 16.0).floor() as usize).min(3);
        let local_y = py - (band as f32) * 16.0;
        let blend_t = if band < 3 && local_y > 13.75 {
            ((local_y - 13.75) / 2.25).clamp(0.0, 1.0)
        } else {
            0.0
        };

        for x in 0..IMG_W {
            let lit0 = cpu_pcf(band, x);
            let lit = if blend_t > 0.0 {
                let lit1 = cpu_pcf(band + 1, x);
                lit0 + (lit1 - lit0) * blend_t
            } else {
                lit0
            };

            let cascade_vis = (band as f32 + blend_t) / 3.0;
            let expected = rgba_f32_to_u8([
                0.15 + 0.80 * lit,
                0.12 + 0.60 * lit + 0.20 * cascade_vis,
                0.20 + 0.55 * lit,
                1.0,
            ]);
            let actual = read_rgba8(img, rt_pitch, x, y);
            let diff = max_rgba_diff(actual, expected);

            let is_interior = (lit <= 0.001 || lit >= 0.999) && blend_t == 0.0;
            if is_interior {
                max_interior_lsb = max_interior_lsb.max(diff);
                assert!(
                    diff <= 1,
                    "CSM interior pixel ({x},{y}) band={band} mismatch on {}: got={actual:?} exp={expected:?}",
                    caps.device_name
                );
            } else {
                max_edge_lsb = max_edge_lsb.max(diff);
                assert!(
                    diff <= 12,
                    "CSM penumbra/blend pixel ({x},{y}) band={band} mismatch on {}: got={actual:?} exp={expected:?} diff={diff}",
                    caps.device_name
                );
            }

            if blend_t == 0.0 {
                if lit >= 0.99 {
                    band_lit_px[band] += 1;
                } else if lit <= 0.01 {
                    band_shd_px[band] += 1;
                } else {
                    band_pen_px[band] += 1;
                }
            } else {
                let lit1 = cpu_pcf(band + 1, x);
                if (lit0 - lit1).abs() > 0.5 {
                    blend_seam_px[band] += 1;
                }
            }
        }
    }

    for b in 0..4 {
        assert!(band_lit_px[b] > 0, "cascade {b} missing lit pixels");
        assert!(band_shd_px[b] > 0, "cascade {b} missing shadowed pixels");
        assert!(
            band_pen_px[b] > 0,
            "cascade {b} missing PCF penumbra pixels"
        );
    }
    for (s, &seam_px) in blend_seam_px.iter().enumerate() {
        assert!(
            seam_px > 0,
            "cascade seam {s}->{} missing smooth blend transition pixels",
            s + 1
        );
    }

    eprintln!(
        "[entry844 test2 PASS] adapter=`{}` lit={band_lit_px:?} shd={band_shd_px:?} penumbra={band_pen_px:?} seams={blend_seam_px:?} pixels=4096/4096 max_interior_lsb={max_interior_lsb} max_edge_lsb={max_edge_lsb}",
        caps.device_name
    );

    let resource_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &resource_ids, "csm4_smooth_pcf");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 3: Compute 256-Bin Luminance Histogram (groupshared + global atomic)
//         -> Auto-Exposure Adaptation -> ACES Filmic Tonemap + sRGB Conversion
// =============================================================================

#[test]
fn entry844_compute_luminance_histogram_auto_exposure_aces_tonemap_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("hdr_hist_aces_tonemap") else {
        return;
    };

    const MIN_LOG_LUM: f32 = -8.0;
    const LOG_LUM_RANGE: f32 = 12.0; // [-8.0 .. +4.0] => lum in [0.0039 .. 16.0]
    const PREV_EXPOSURE: f32 = 1.0;
    const ADAPT_RATE: f32 = 0.5;

    const HDR_VS: &str = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 pos = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? -3.0 : 1.0);
    return float4(pos, 0.0, 1.0);
}
"#;

    // Deterministic multi-zone HDR scene (R16G16B16A16_FLOAT) covering dark/zero,
    // midtones, and intense specular/sun HDR highlights up to 11.0.
    const HDR_PS: &str = r#"
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint x = (uint)pos.x;
    uint y = (uint)pos.y;
    // Top-left 8x8 pure black patch (exercises histogram bin 0).
    if (x < 8u && y < 8u) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    // Bright HDR sun disc box in upper-right (values >> 1.0).
    if (x >= 44u && x < 56u && y >= 8u && y < 20u) {
        return float4(11.0, 9.5, 6.0, 1.0);
    }
    // Specular highlight bar in lower-right.
    if (x >= 36u && x < 56u && y >= 40u && y < 52u) {
        return float4(4.5, 3.8, 2.5, 1.0);
    }
    // 4 background quadrants with distinct luminance levels.
    if (x < 32u && y < 32u) {
        return float4(0.03, 0.04, 0.06, 1.0); // dark shadow
    }
    if (x >= 32u && y < 32u) {
        return float4(0.25, 0.45, 0.80, 1.0); // cool midtone
    }
    if (x < 32u && y >= 32u) {
        return float4(1.20, 0.70, 0.30, 1.0); // warm mid-high
    }
    return float4(0.55, 0.85, 0.40, 1.0); // bright foliage midtone
}
"#;

    const CS_HISTOGRAM: &str = r#"
Texture2D<float4> gHdrScene : register(t0);
RWStructuredBuffer<uint> gGlobalHist : register(u0);

groupshared uint gsHist[256];

[numthreads(16, 16, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {
    gsHist[gidx] = 0u;
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x < 64u && dtid.y < 64u) {
        float3 rgb = gHdrScene.Load(int3(dtid.xy, 0)).rgb;
        float lum = dot(rgb, float3(0.2126, 0.7152, 0.0722));
        uint bin = 0u;
        if (lum >= 1e-4) {
            float log_norm = saturate((log2(lum) - (-8.0)) / 12.0);
            bin = clamp((uint)(log_norm * 254.0 + 1.0), 1u, 255u);
        }
        InterlockedAdd(gsHist[bin], 1u);
    }

    GroupMemoryBarrierWithGroupSync();
    uint local_count = gsHist[gidx];
    if (local_count > 0u) {
        InterlockedAdd(gGlobalHist[gidx], local_count);
    }
}
"#;

    const CS_EXPOSURE: &str = r#"
StructuredBuffer<uint> gGlobalHist : register(t0);
RWStructuredBuffer<float4> gExposure : register(u0);

groupshared float gsWeighted[256];
groupshared uint gsNonZeroCount[256];

[numthreads(256, 1, 1)]
void CSMain(uint gidx : SV_GroupIndex) {
    uint c = gGlobalHist[gidx];
    // Bin 0 holds black/near-zero pixels and is excluded from geometric-mean luminance.
    gsWeighted[gidx] = (gidx > 0u) ? ((float)c * ((float)(gidx - 1u) / 254.0)) : 0.0;
    gsNonZeroCount[gidx] = (gidx > 0u) ? c : 0u;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (gidx < stride) {
            gsWeighted[gidx] += gsWeighted[gidx + stride];
            gsNonZeroCount[gidx] += gsNonZeroCount[gidx + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gidx == 0u) {
        float nz = max((float)gsNonZeroCount[0], 1.0);
        float avg_log = (gsWeighted[0] / nz) * 12.0 + (-8.0);
        float avg_lum = exp2(avg_log);
        float target_ev = clamp(0.18 / max(avg_lum, 1e-4), 0.1, 8.0);
        float adapted_ev = 1.0 + (target_ev - 1.0) * 0.5;
        gExposure[0] = float4(avg_lum, target_ev, adapted_ev, (float)gsNonZeroCount[0]);
    }
}
"#;

    const TONEMAP_PS: &str = r#"
Texture2D<float4> gHdrScene : register(t0);
StructuredBuffer<float4> gExposure : register(t1);

float3 AcesFilmic(float3 x) {
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

float LinearToSrgbChannel(float c) {
    c = saturate(c);
    return (c <= 0.0031308) ? (c * 12.92) : (1.055 * pow(c, 1.0 / 2.4) - 0.055);
}

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    int2 xy = int2(pos.xy);
    float3 hdr = gHdrScene.Load(int3(xy, 0)).rgb;
    float adapted_ev = gExposure[0].z;
    float3 mapped = AcesFilmic(hdr * adapted_ev);
    float3 srgb = float3(
        LinearToSrgbChannel(mapped.r),
        LinearToSrgbChannel(mapped.g),
        LinearToSrgbChannel(mapped.b)
    );
    return float4(srgb, 1.0);
}
"#;

    let (hdr_vs_spv, hdr_vs_b) = compile_hlsl_stage(
        "e844_t3_hvs",
        HDR_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (hdr_ps_spv, hdr_ps_b) = compile_hlsl_stage(
        "e844_t3_hps",
        HDR_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_hist_spv, cs_hist_b) = compile_hlsl_stage(
        "e844_t3_hist",
        CS_HISTOGRAM,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (cs_exp_spv, cs_exp_b) = compile_hlsl_stage(
        "e844_t3_exp",
        CS_EXPOSURE,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (tm_vs_spv, tm_vs_b) = compile_hlsl_stage(
        "e844_t3_tvs",
        HDR_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (tm_ps_spv, tm_ps_b) = compile_hlsl_stage(
        "e844_t3_tps",
        TONEMAP_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const HIST_BYTES: u64 = 256 * 4;
    const EXP_BYTES: u64 = 16;
    let zero_hist = vec![0u8; HIST_BYTES as usize];
    let rt_pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_size = u64::from(rt_pitch) * u64::from(IMG_H);

    const ID_HDR_RT: u64 = 844_301;
    const ID_ZERO_HIST: u64 = 844_302;
    const ID_HIST_BUF: u64 = 844_303;
    const ID_EXP_BUF: u64 = 844_304;
    const ID_LDR_RT: u64 = 844_305;
    const ID_HIST_RB: u64 = 844_306;
    const ID_EXP_RB: u64 = 844_307;
    const ID_LDR_RB: u64 = 844_308;

    const PSO_HDR: u64 = 844_350;
    const PSO_HIST: u64 = 844_351;
    const PSO_EXP: u64 = 844_352;
    const PSO_TONEMAP: u64 = 844_353;

    let resources = vec![
        make_tex2d_spec(
            ID_HDR_RT,
            IMG_W,
            IMG_H,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(ID_ZERO_HIST, HIST_BYTES, true, false),
        make_buffer_spec(ID_HIST_BUF, HIST_BYTES, false, false),
        make_buffer_spec(ID_EXP_BUF, EXP_BYTES, false, false),
        make_tex2d_spec(
            ID_LDR_RT,
            IMG_W,
            IMG_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_HIST_RB, HIST_BYTES, false, true),
        make_buffer_spec(ID_EXP_RB, EXP_BYTES, false, true),
        make_buffer_spec(ID_LDR_RB, rt_rb_size, false, true),
    ];

    let mut hdr_rtv = [0u32; 8];
    hdr_rtv[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    let pso_hdr = make_gfx_pso(
        PSO_HDR,
        hdr_vs_spv,
        Some(hdr_ps_spv),
        merge_bindings(&[&hdr_vs_b, &hdr_ps_b]),
        Vec::new(),
        Vec::new(),
        hdr_rtv,
        1,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_LESS,
        0,
        0.0,
    );

    let pso_hist = D3d12ExecComputePsoSpec {
        id: PSO_HIST,
        cs_spirv: cs_hist_spv,
        bindings: cs_hist_b.clone(),
    };
    let pso_exp = D3d12ExecComputePsoSpec {
        id: PSO_EXP,
        cs_spirv: cs_exp_spv,
        bindings: cs_exp_b.clone(),
    };

    let mut ldr_rtv = [0u32; 8];
    ldr_rtv[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pso_tonemap = make_gfx_pso(
        PSO_TONEMAP,
        tm_vs_spv,
        Some(tm_ps_spv),
        merge_bindings(&[&tm_vs_b, &tm_ps_b]),
        Vec::new(),
        Vec::new(),
        ldr_rtv,
        1,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_LESS,
        0,
        0.0,
    );

    let hist_t0 = find_binding(&cs_hist_b, &[1], 0);
    let hist_u0 = find_binding(&cs_hist_b, &[4], 0);
    let exp_t0 = find_binding(&cs_exp_b, &[2], 0);
    let exp_u0 = find_binding(&cs_exp_b, &[4], 0);
    let tm_t0 = find_binding(&tm_ps_b, &[1], 0);
    let tm_t1 = find_binding(&tm_ps_b, &[2], 1);

    let cmds = vec![
        // Pass 1: Render HDR scene into R16G16B16A16_FLOAT
        barrier_cmd(ID_HDR_RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_HDR_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_HDR,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Zero histogram buffer + Compute 256-bin luminance histogram
        barrier_cmd(
            ID_HDR_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(ID_HIST_BUF, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_HIST_BUF,
            dst_offset: 0,
            src_id: ID_ZERO_HIST,
            src_offset: 0,
            num_bytes: HIST_BYTES,
        },
        barrier_cmd(
            ID_HIST_BUF,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_HIST,
            bindings: vec![
                tex2d_srv_slot(
                    hist_t0,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_HDR_RT,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                storage_buf_slot(
                    hist_u0,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_HIST_BUF,
                    0,
                    HIST_BYTES,
                ),
            ],
            x: IMG_W / 16,
            y: IMG_H / 16,
            z: 1,
        },
        // Pass 3: Compute auto-exposure adaptation via groupshared reduction
        barrier_cmd(
            ID_HIST_BUF,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(ID_EXP_BUF, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_EXP,
            bindings: vec![
                storage_buf_slot(exp_t0, SHADER_STAGE_COMPUTE_BIT, ID_HIST_BUF, 0, HIST_BYTES),
                storage_buf_slot(exp_u0, SHADER_STAGE_COMPUTE_BIT, ID_EXP_BUF, 0, EXP_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // Pass 4: Fullscreen ACES Filmic tonemap + sRGB conversion
        barrier_cmd(
            ID_HDR_RT,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_EXP_BUF,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(ID_LDR_RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_LDR_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_TONEMAP,
            bindings: vec![
                tex2d_srv_slot(
                    tm_t0,
                    SHADER_STAGE_FRAGMENT_BIT,
                    ID_HDR_RT,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                storage_buf_slot(tm_t1, SHADER_STAGE_FRAGMENT_BIT, ID_EXP_BUF, 0, EXP_BYTES),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Readbacks
        barrier_cmd(
            ID_HIST_BUF,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_EXP_BUF,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_LDR_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_HIST_RB,
            dst_offset: 0,
            src_id: ID_HIST_BUF,
            src_offset: 0,
            num_bytes: HIST_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_EXP_RB,
            dst_offset: 0,
            src_id: ID_EXP_BUF,
            src_offset: 0,
            num_bytes: EXP_BYTES,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_LDR_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_LDR_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(ID_ZERO_HIST, zero_hist.as_slice())],
            &[
                (ID_HIST_RB, HIST_BYTES as usize),
                (ID_EXP_RB, EXP_BYTES as usize),
                (ID_LDR_RB, rt_rb_size as usize),
            ],
            &[pso_hdr, pso_tonemap],
            &[pso_hist, pso_exp],
            &cmds,
            None,
        )
        .expect("entry844 test3 hdr_hist_aces_tonemap execute_batch");
    assert_eq!(batch.draw_calls, 2);
    assert_eq!(batch.compute_dispatches, 2);

    // Exact CPU reference oracle (matching f16 HDR render target quantization).
    let cpu_hdr_pixel = |x: u32, y: u32| -> [f32; 3] {
        let raw = if x < 8 && y < 8 {
            [0.0, 0.0, 0.0]
        } else if (44..56).contains(&x) && (8..20).contains(&y) {
            [11.0, 9.5, 6.0]
        } else if (36..56).contains(&x) && (40..52).contains(&y) {
            [4.5, 3.8, 2.5]
        } else if x < 32 && y < 32 {
            [0.03, 0.04, 0.06]
        } else if x >= 32 && y < 32 {
            [0.25, 0.45, 0.80]
        } else if x < 32 && y >= 32 {
            [1.20, 0.70, 0.30]
        } else {
            [0.55, 0.85, 0.40]
        };
        [
            round_f32_via_f16(raw[0]),
            round_f32_via_f16(raw[1]),
            round_f32_via_f16(raw[2]),
        ]
    };

    let mut cpu_hist = [0u32; 256];
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let rgb = cpu_hdr_pixel(x, y);
            let lum = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
            let bin = if lum < 1e-4 {
                0usize
            } else {
                let log_norm = ((lum.log2() - MIN_LOG_LUM) / LOG_LUM_RANGE).clamp(0.0, 1.0);
                ((log_norm * 254.0 + 1.0) as usize).clamp(1, 255)
            };
            cpu_hist[bin] += 1;
        }
    }

    let hist_rb = find_rb(&batch.readback_buffers, ID_HIST_RB);
    let mut gpu_hist_sum = 0u32;
    let mut non_empty_bins = 0u32;
    for (bin, &exp_count) in cpu_hist.iter().enumerate() {
        let got_count = read_u32(hist_rb, bin);
        gpu_hist_sum += got_count;
        if got_count > 0 {
            non_empty_bins += 1;
        }
        assert_eq!(
            got_count, exp_count,
            "histogram bin {bin} mismatch on {}: got={got_count} exp={exp_count}",
            caps.device_name
        );
    }
    assert_eq!(gpu_hist_sum, IMG_W * IMG_H, "histogram total != 4096");
    assert_eq!(cpu_hist[0], 64, "bin 0 should capture the 8x8 black patch");
    assert_eq!(non_empty_bins, 7, "expected 7 distinct luminance bins");

    let mut weighted_sum = 0.0_f32;
    let mut nz_count = 0u32;
    for (bin, &c) in cpu_hist.iter().enumerate().skip(1) {
        weighted_sum += (c as f32) * ((bin - 1) as f32 / 254.0);
        nz_count += c;
    }
    let exp_avg_lum = ((weighted_sum / nz_count as f32) * LOG_LUM_RANGE + MIN_LOG_LUM).exp2();
    let exp_target_ev = (0.18 / exp_avg_lum.max(1e-4)).clamp(0.1, 8.0);
    let exp_adapted_ev = PREV_EXPOSURE + (exp_target_ev - PREV_EXPOSURE) * ADAPT_RATE;

    let exp_rb = find_rb(&batch.readback_buffers, ID_EXP_RB);
    let gpu_avg_lum = read_f32(exp_rb, 0);
    let gpu_target_ev = read_f32(exp_rb, 1);
    let gpu_adapted_ev = read_f32(exp_rb, 2);
    let gpu_nz_count = read_f32(exp_rb, 3);

    assert!(
        (gpu_avg_lum - exp_avg_lum).abs() < 1e-3,
        "avg_lum mismatch: gpu={gpu_avg_lum} exp={exp_avg_lum}"
    );
    assert!(
        (gpu_target_ev - exp_target_ev).abs() < 1e-3,
        "target_ev mismatch: gpu={gpu_target_ev} exp={exp_target_ev}"
    );
    assert!(
        (gpu_adapted_ev - exp_adapted_ev).abs() < 1e-3,
        "adapted_ev mismatch: gpu={gpu_adapted_ev} exp={exp_adapted_ev}"
    );
    assert_eq!(
        gpu_nz_count as u32, nz_count,
        "non_zero_count mismatch: gpu={gpu_nz_count} exp={nz_count}"
    );

    let aces_channel = |x: f32| -> f32 {
        ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
    };
    let linear_to_srgb = |c: f32| -> f32 {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    };

    let ldr_img = find_rb(&batch.readback_buffers, ID_LDR_RB);
    let mut max_lsb = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let hdr = cpu_hdr_pixel(x, y);
            let exp_px = rgba_f32_to_u8([
                linear_to_srgb(aces_channel(hdr[0] * exp_adapted_ev)),
                linear_to_srgb(aces_channel(hdr[1] * exp_adapted_ev)),
                linear_to_srgb(aces_channel(hdr[2] * exp_adapted_ev)),
                1.0,
            ]);
            let got_px = read_rgba8(ldr_img, rt_pitch, x, y);
            let diff = max_rgba_diff(got_px, exp_px);
            max_lsb = max_lsb.max(diff);
            assert!(
                diff <= 2,
                "tonemap pixel ({x},{y}) mismatch on {}: got={got_px:?} exp={exp_px:?} diff={diff}",
                caps.device_name
            );
        }
    }

    // Verify HDR sun highlight is filmically compressed (bright, near white, not wrapped/NaN)
    // and black patch stays exact [0, 0, 0, 255].
    let black_px = read_rgba8(ldr_img, rt_pitch, 2, 2);
    assert_eq!(
        black_px,
        [0, 0, 0, 255],
        "black patch should remain exact 0"
    );
    let sun_px = read_rgba8(ldr_img, rt_pitch, 50, 14);
    assert!(
        sun_px[0] > 235 && sun_px[0] >= sun_px[1] && sun_px[1] >= sun_px[2],
        "HDR sun highlight should compress monotonically: got={sun_px:?}"
    );

    eprintln!(
        "[entry844 test3 PASS] adapter=`{}` hist_sum={gpu_hist_sum} bins={non_empty_bins} avg_lum={gpu_avg_lum:.4} target_ev={gpu_target_ev:.4} adapted_ev={gpu_adapted_ev:.4} sun_px={sun_px:?} pixels=4096/4096 max_lsb={max_lsb}",
        caps.device_name
    );

    let resource_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &resource_ids, "hdr_hist_aces_tonemap");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
