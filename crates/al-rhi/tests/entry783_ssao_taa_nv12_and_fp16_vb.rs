//! Entry #783: Dual-adapter AAA Post-Processing, Planar Video, and FP16 Vertex Skinning
//! GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **SSAO + Depth-Aware Bilateral Blur + 2-Frame Temporal History Ping-Pong (TAA-style):**
//!    - Pass 1: Renders a stepped-depth 3D test scene (background floor at `z = 0.80` + raised
//!      L-shaped foreground walls on `x < 24` and `y < 24` at `z = 0.25`) writing `D32_FLOAT`
//!      depth (`R32_TYPELESS`) and `R16G16B16A16_FLOAT` normal/albedo G-buffer.
//!    - Pass 2: Compute hemisphere SSAO (`cs_5_0`) reading Depth SRV + Normal SRV and writing
//!      an `R8_UNORM` occlusion target, proving interior concave corners (`x >= 24, y >= 24`
//!      near both walls) are strongly darkened, single-wall edges are moderately darkened, and
//!      flat open regions stay bright (`~1.0`).
//!    - Pass 3: Compute 5x5 depth-aware bilateral blur (`cs_5_0`) reading raw SSAO SRV + Depth SRV
//!      and writing `R16_FLOAT`, preserving sharp depth discontinuities across the `x = 23 <-> 24`
//!      and `y = 23 <-> 24` cliffs without bleeding occlusion across the step.
//!    - Pass 4: 2-frame ping-pong temporal history resolve (`HIST_A <-> HIST_B`, `R16_FLOAT`)
//!      blending Frame 0 history + Frame 1 jittered current sample (`alpha = 0.25`), verifying
//!      exact convergent history values across all 4096 pixels on both RTX 4060 Ti and Lavapipe.
//!
//! 2. **Dual-Plane Video YUV/NV12-Style (`R8_UNORM` + `R8G8_UNORM`) & 10-Bit P010-Style
//!    (`R16_UNORM` + `R16G16_UNORM`) Compute BT.709 Conversion + Alpha-Blended HUD Overlay:**
//!    - Uploads 4-bar BT.709 color patterns (Red, Green, Blue, Yellow) into full-res `64x64` Y
//!      and half-res `32x32` interleaved UV planes for both 8-bit NV12-style and 10-bit P010-style
//!      (top 10 bits of `u16`).
//!    - Runs compute BT.709 YUV->RGB conversion with hardware bilinear UV upsampling into
//!      `RGBA8_UNORM` targets, then transitions `UNORDERED_ACCESS -> RENDER_TARGET` and composites
//!      a semi-transparent alpha-blended (`SRC_ALPHA` / `INV_SRC_ALPHA`) graphics HUD bar on top.
//!    - Verifies exact decoded color bars, smooth bilinear chroma seam transitions, and exact
//!      alpha-blended HUD pixels for both 8-bit and 10-bit pipelines on both adapters.
//!
//! 3. **Packed Half-Float Vertex Input (`R16G16B16A16_FLOAT` Position + `R16G16_FLOAT` UV) +
//!    Compute `f16tof32`/`f32tof16` `RWByteAddressBuffer` Vertex Skinning + Indexed Draw:**
//!    - Uploads 8 rest-pose vertices packed at 12 bytes/vertex (`4 x f16` position + `2 x f16` UV)
//!      into a `ByteAddressBuffer`, runs a 2-bone compute skinning pass that unpacks via
//!      `f16tof32`, transforms positions and UVs, and repacks via `f32tof16` into an output
//!      `RWByteAddressBuffer`.
//!    - Transitions `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER`, draws 2 indexed quads
//!      (4 triangles, 12 indices) using packed `R16G16B16A16_FLOAT` + `R16G16_FLOAT` input layout,
//!      and verifies bit-exact repacked `f16` vertex words, exact rendered pixels (`4096 / 4096`),
//!      and zero leaked slabs/resources/descriptors on teardown on both adapters.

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
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
const DXGI_FORMAT_R16G16_UNORM: u32 = 35;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R8G8_UNORM: u32 = 49;
const DXGI_FORMAT_R16_FLOAT: u32 = 54;
const DXGI_FORMAT_R16_UNORM: u32 = 56;
const DXGI_FORMAT_R8_UNORM: u32 = 61;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_SRC_ALPHA: u32 = 5;
const D3D12_BLEND_INV_SRC_ALPHA: u32 = 6;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 0x0000_0002;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry783")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry783_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry783 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry783] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry783 skip] {label}: executor init failed ({e:?})");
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
    alpha_blend_rt0: bool,
) -> D3d12ExecGraphicsPsoSpec {
    let mut blend_enable = [false; 8];
    let mut src_blend = [D3D12_BLEND_ONE; 8];
    let mut dst_blend = [D3D12_BLEND_ZERO; 8];
    if alpha_blend_rt0 {
        blend_enable[0] = true;
        src_blend[0] = D3D12_BLEND_SRC_ALPHA;
        dst_blend[0] = D3D12_BLEND_INV_SRC_ALPHA;
    }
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
        depth_func: if depth_enable {
            D3D12_COMPARISON_FUNC_LESS_EQUAL
        } else {
            D3D12_COMPARISON_FUNC_ALWAYS
        },
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
        sample_count: 1,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable,
        src_blend,
        dst_blend,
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

fn read_u8(bytes: &[u8], pitch: u32, x: u32, y: u32) -> u8 {
    bytes[(y * pitch + x) as usize]
}

fn read_u16(bytes: &[u8], pitch: u32, x: u32, y: u32) -> u16 {
    let off = (y * pitch + x * 2) as usize;
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn push_f32s(dst: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_u32s(dst: &mut Vec<u8>, vals: &[u32]) {
    for &v in vals {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16).max(1);
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32 + 13;
        if shift > 24 {
            return sign;
        }
        let sig = 0x0080_0000u32 | mant;
        let q = sig >> shift;
        let rem = sig & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let rounded = if rem > half || (rem == half && (q & 1) != 0) {
            q + 1
        } else {
            q
        };
        return sign | (rounded as u16);
    }
    let h_exp = (unbiased + 15) as u32;
    let h_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let mut packed = (h_exp << 10) | h_mant;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        packed += 1;
    }
    sign | (packed as u16)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
}

fn pack_f16x2(a: f32, b: f32) -> u32 {
    (f32_to_f16(a) as u32) | ((f32_to_f16(b) as u32) << 16)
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
        "[entry783 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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

fn cs_tex_srv(
    slot: D3d12ExecShaderBindingSpec,
    resource_id: u64,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages: SHADER_STAGE_COMPUTE_BIT,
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

fn cs_tex_uav(slot: D3d12ExecShaderBindingSpec, resource_id: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        },
    }
}

fn cs_inline_f32s(slot: D3d12ExecShaderBindingSpec, vals: [f32; 4]) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: slot.spirv_binding,
        kind: slot.kind,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::InlineConstants {
            words: vals.iter().map(|v| v.to_bits()).collect(),
        },
    }
}

// ============================================================================
// Test 1: SSAO + Depth-Aware Bilateral Blur + 2-Frame Temporal Ping-Pong (TAA)
// ============================================================================

#[test]
fn entry783_ssao_bilateral_blur_taa_pingpong_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("ssao_bilateral_taa") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;

    const GBUF_VB: u64 = 783_101;
    const GBUF_DEPTH: u64 = 783_102;
    const GBUF_NORMAL: u64 = 783_103;
    const SSAO_RAW: u64 = 783_104;
    const SSAO_BLUR: u64 = 783_105;
    const HIST_A: u64 = 783_106;
    const HIST_B: u64 = 783_107;
    const RB_SSAO_RAW: u64 = 783_110;
    const RB_HIST_A: u64 = 783_111;
    const RB_BLUR_1: u64 = 783_112;
    const RB_HIST_B: u64 = 783_113;

    const PSO_GBUF: u64 = 783_150;
    const PSO_SSAO: u64 = 783_151;
    const PSO_BLUR: u64 = 783_152;
    const PSO_TAA: u64 = 783_153;

    // Stepped-depth 3D test scene:
    // 1. Background floor covering [0..64) x [0..64) at z = 0.80, normal = (0, 0, 1).
    // 2. Left raised wall covering [0..24) x [0..64) at z = 0.25, normal = (0, 0, 1).
    // 3. Top raised wall covering [0..64) x [0..24) at z = 0.25, normal = (0, 0, 1).
    let mut vb_bytes = Vec::new();
    let push_quad = |buf: &mut Vec<u8>, x0: f32, y0: f32, x1: f32, y1: f32, z: f32, albedo: f32| {
        let verts = [
            [x0, y0, z, 1.0, 0.0, 0.0, 1.0, albedo],
            [x1, y0, z, 1.0, 0.0, 0.0, 1.0, albedo],
            [x1, y1, z, 1.0, 0.0, 0.0, 1.0, albedo],
            [x0, y0, z, 1.0, 0.0, 0.0, 1.0, albedo],
            [x1, y1, z, 1.0, 0.0, 0.0, 1.0, albedo],
            [x0, y1, z, 1.0, 0.0, 0.0, 1.0, albedo],
        ];
        for v in verts {
            push_f32s(buf, &v);
        }
    };
    push_quad(&mut vb_bytes, -1.0, -1.0, 1.0, 1.0, 0.80, 0.60);
    push_quad(&mut vb_bytes, -1.0, -1.0, -0.25, 1.0, 0.25, 0.90);
    push_quad(&mut vb_bytes, -1.0, 0.25, 1.0, 1.0, 0.25, 0.90);
    let vertex_count = 18u32;

    let gbuf_hlsl = r#"
struct VsIn {
    float4 pos : POSITION;
    float4 norm_alb : TEXCOORD0;
};
struct VsOut {
    float4 pos : SV_POSITION;
    float4 norm_alb : TEXCOORD0;
};
VsOut VSMain(VsIn i) {
    VsOut o;
    o.pos = i.pos;
    o.norm_alb = i.norm_alb;
    return o;
}
float4 PSMain(VsOut i) : SV_Target0 {
    return i.norm_alb;
}
"#;

    let ssao_hlsl = r#"
cbuffer Params : register(b0) {
    float g_frame_idx;
    float g_alpha;
    float g_jitter;
    float g_pad;
};
Texture2D<float> g_depth : register(t0);
Texture2D<float4> g_normal : register(t1);
RWTexture2D<float> g_ao_out : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    int2 p = int2(dtid.xy);
    if (p.x >= 64 || p.y >= 64) {
        return;
    }
    float z_c = g_depth.Load(int3(p, 0));
    float3 n_c = g_normal.Load(int3(p, 0)).xyz;
    float n_weight = saturate(dot(n_c, float3(0.0, 0.0, 1.0)));

    int r1 = (g_jitter > 0.5) ? 4 : 3;
    int r2 = (g_jitter > 0.5) ? 7 : 6;
    int2 offsets[8] = {
        int2(-r1, 0), int2(r1, 0), int2(0, -r1), int2(0, r1),
        int2(-r2, -r2), int2(r2, -r2), int2(-r2, r2), int2(r2, r2)
    };

    float occ = 0.0;
    for (int i = 0; i < 8; ++i) {
        int2 sp = clamp(p + offsets[i], int2(0, 0), int2(63, 63));
        float z_s = g_depth.Load(int3(sp, 0));
        float dz = z_c - z_s;
        if (dz > 0.05 && dz < 0.75) {
            occ += 1.0;
        }
    }
    float ao = saturate(1.0 - (occ / 8.0) * 0.85 * n_weight);
    if (g_frame_idx > 0.5) {
        ao = saturate(ao * 0.92 + 0.04);
    }
    g_ao_out[dtid.xy] = ao;
}
"#;

    let blur_hlsl = r#"
Texture2D<float> g_ssao : register(t0);
Texture2D<float> g_depth : register(t1);
RWTexture2D<float> g_blur_out : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    int2 p = int2(dtid.xy);
    if (p.x >= 64 || p.y >= 64) {
        return;
    }
    float z_c = g_depth.Load(int3(p, 0));
    float sum = 0.0;
    float wsum = 0.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int2 sp = clamp(p + int2(dx, dy), int2(0, 0), int2(63, 63));
            float z_s = g_depth.Load(int3(sp, 0));
            float ao_s = g_ssao.Load(int3(sp, 0));
            float dist2 = float(dx * dx + dy * dy);
            float w_spatial = exp(-dist2 * 0.25);
            float dz = abs(z_s - z_c);
            float w_depth = (dz < 0.10) ? exp(-dz * 30.0) : 0.0;
            float w = w_spatial * w_depth;
            sum += ao_s * w;
            wsum += w;
        }
    }
    g_blur_out[dtid.xy] = (wsum > 1e-5) ? (sum / wsum) : g_ssao.Load(int3(p, 0));
}
"#;

    let taa_hlsl = r#"
cbuffer Params : register(b0) {
    float g_frame_idx;
    float g_alpha;
    float g_jitter;
    float g_pad;
};
Texture2D<float> g_curr : register(t0);
Texture2D<float> g_hist : register(t1);
RWTexture2D<float> g_out : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    int2 p = int2(dtid.xy);
    if (p.x >= 64 || p.y >= 64) {
        return;
    }
    float curr = g_curr.Load(int3(p, 0));
    float hist = g_hist.Load(int3(p, 0));
    float resolved = (g_frame_idx < 0.5) ? curr : lerp(hist, curr, g_alpha);
    g_out[dtid.xy] = resolved;
}
"#;

    let (gbuf_vs, gbuf_vs_b) = compile_hlsl_stage(
        "ssao_gbuf_vs",
        gbuf_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (gbuf_ps, gbuf_ps_b) = compile_hlsl_stage(
        "ssao_gbuf_ps",
        gbuf_hlsl,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ssao_cs, ssao_b) = compile_hlsl_stage(
        "ssao_cs",
        ssao_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (blur_cs, blur_b) = compile_hlsl_stage(
        "blur_cs",
        blur_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (taa_cs, taa_b) = compile_hlsl_stage(
        "taa_cs",
        taa_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    let ssao_b_cb = find_binding(&ssao_b, &[0], 0);
    let ssao_b_depth = find_binding(&ssao_b, &[1], 0);
    let ssao_b_norm = find_binding(&ssao_b, &[1], 1);
    let ssao_b_out = find_binding(&ssao_b, &[10], 0);

    let blur_b_ssao = find_binding(&blur_b, &[1], 0);
    let blur_b_depth = find_binding(&blur_b, &[1], 1);
    let blur_b_out = find_binding(&blur_b, &[10], 0);

    let taa_b_cb = find_binding(&taa_b, &[0], 0);
    let taa_b_curr = find_binding(&taa_b, &[1], 0);
    let taa_b_hist = find_binding(&taa_b, &[1], 1);
    let taa_b_out = find_binding(&taa_b, &[10], 0);

    let r8_pitch = aligned_pitch(W);
    let r16_pitch = aligned_pitch(W * 2);
    let r8_rb_bytes = (r8_pitch * H) as usize;
    let r16_rb_bytes = (r16_pitch * H) as usize;

    let specs = vec![
        make_buffer_spec(GBUF_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(GBUF_DEPTH, W, H, DXGI_FORMAT_R32_TYPELESS, true, false),
        make_tex2d_spec(
            GBUF_NORMAL,
            W,
            H,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(SSAO_RAW, W, H, DXGI_FORMAT_R8_UNORM, false, false),
        make_tex2d_spec(SSAO_BLUR, W, H, DXGI_FORMAT_R16_FLOAT, false, false),
        make_tex2d_spec(HIST_A, W, H, DXGI_FORMAT_R16_FLOAT, false, false),
        make_tex2d_spec(HIST_B, W, H, DXGI_FORMAT_R16_FLOAT, false, false),
        make_buffer_spec(RB_SSAO_RAW, r8_rb_bytes as u64, false, true),
        make_buffer_spec(RB_HIST_A, r16_rb_bytes as u64, false, true),
        make_buffer_spec(RB_BLUR_1, r16_rb_bytes as u64, false, true),
        make_buffer_spec(RB_HIST_B, r16_rb_bytes as u64, false, true),
    ];
    let all_res_ids: Vec<u64> = specs.iter().map(|s| s.id).collect();

    let mut rtv_fmts = [0u32; 8];
    rtv_fmts[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    let gfx_psos = vec![make_gfx_pso(
        PSO_GBUF,
        gbuf_vs,
        Some(gbuf_ps),
        merge_bindings(&[&gbuf_vs_b, &gbuf_ps_b]),
        vec![("POSITION".into(), 0, 0), ("TEXCOORD".into(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        rtv_fmts,
        1,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        false,
    )];

    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_SSAO,
            cs_spirv: ssao_cs,
            bindings: ssao_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_BLUR,
            cs_spirv: blur_cs,
            bindings: blur_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_TAA,
            cs_spirv: taa_cs,
            bindings: taa_b,
        },
    ];

    let frame0_params = [0.0f32, 1.0, 0.0, 0.0];
    let frame1_params = [1.0f32, 0.25, 1.0, 0.0];

    let cmds = vec![
        // Pass 1: G-Buffer Depth + Normal/Albedo
        barrier_cmd(GBUF_VB, 0, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
        barrier_cmd(GBUF_DEPTH, 0, D3D12_RESOURCE_STATE_DEPTH_WRITE),
        barrier_cmd(GBUF_NORMAL, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::ClearDsv {
            resource_id: GBUF_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: GBUF_NORMAL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(GBUF_NORMAL, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(GBUF_DEPTH, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(GBUF_VB, 0, 32)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GBUF,
            bindings: Vec::new(),
            vertex_count,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            GBUF_DEPTH,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            GBUF_NORMAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // ---- FRAME 0: SSAO -> Bilateral Blur -> TAA write HIST_A ----
        barrier_cmd(SSAO_RAW, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SSAO,
            bindings: vec![
                cs_inline_f32s(ssao_b_cb, frame0_params),
                cs_tex_srv(ssao_b_depth, GBUF_DEPTH, DXGI_FORMAT_R32_FLOAT),
                cs_tex_srv(ssao_b_norm, GBUF_NORMAL, DXGI_FORMAT_R16G16B16A16_FLOAT),
                cs_tex_uav(ssao_b_out, SSAO_RAW),
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            SSAO_RAW,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_SSAO_RAW,
            dst_offset: 0,
            row_pitch: r8_pitch,
            width: W,
            height: H,
            src_tex_id: SSAO_RAW,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            SSAO_RAW,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(SSAO_BLUR, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BLUR,
            bindings: vec![
                cs_tex_srv(blur_b_ssao, SSAO_RAW, DXGI_FORMAT_R8_UNORM),
                cs_tex_srv(blur_b_depth, GBUF_DEPTH, DXGI_FORMAT_R32_FLOAT),
                cs_tex_uav(blur_b_out, SSAO_BLUR),
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            SSAO_BLUR,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(HIST_B, 0, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        barrier_cmd(HIST_A, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_TAA,
            bindings: vec![
                cs_inline_f32s(taa_b_cb, frame0_params),
                cs_tex_srv(taa_b_curr, SSAO_BLUR, DXGI_FORMAT_R16_FLOAT),
                cs_tex_srv(taa_b_hist, HIST_B, DXGI_FORMAT_R16_FLOAT),
                cs_tex_uav(taa_b_out, HIST_A),
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            HIST_A,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_HIST_A,
            dst_offset: 0,
            row_pitch: r16_pitch,
            width: W,
            height: H,
            src_tex_id: HIST_A,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            HIST_A,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // ---- FRAME 1: Jittered SSAO -> Bilateral Blur -> TAA ping-pong (HIST_A -> HIST_B) ----
        barrier_cmd(
            SSAO_RAW,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SSAO,
            bindings: vec![
                cs_inline_f32s(ssao_b_cb, frame1_params),
                cs_tex_srv(ssao_b_depth, GBUF_DEPTH, DXGI_FORMAT_R32_FLOAT),
                cs_tex_srv(ssao_b_norm, GBUF_NORMAL, DXGI_FORMAT_R16G16B16A16_FLOAT),
                cs_tex_uav(ssao_b_out, SSAO_RAW),
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            SSAO_RAW,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            SSAO_BLUR,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BLUR,
            bindings: vec![
                cs_tex_srv(blur_b_ssao, SSAO_RAW, DXGI_FORMAT_R8_UNORM),
                cs_tex_srv(blur_b_depth, GBUF_DEPTH, DXGI_FORMAT_R32_FLOAT),
                cs_tex_uav(blur_b_out, SSAO_BLUR),
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            SSAO_BLUR,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_BLUR_1,
            dst_offset: 0,
            row_pitch: r16_pitch,
            width: W,
            height: H,
            src_tex_id: SSAO_BLUR,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            SSAO_BLUR,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            HIST_B,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_TAA,
            bindings: vec![
                cs_inline_f32s(taa_b_cb, frame1_params),
                cs_tex_srv(taa_b_curr, SSAO_BLUR, DXGI_FORMAT_R16_FLOAT),
                cs_tex_srv(taa_b_hist, HIST_A, DXGI_FORMAT_R16_FLOAT),
                cs_tex_uav(taa_b_out, HIST_B),
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            HIST_B,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_HIST_B,
            dst_offset: 0,
            row_pitch: r16_pitch,
            width: W,
            height: H,
            src_tex_id: HIST_B,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &specs,
            &[(GBUF_VB, vb_bytes.as_slice())],
            &[
                (RB_SSAO_RAW, r8_rb_bytes),
                (RB_HIST_A, r16_rb_bytes),
                (RB_BLUR_1, r16_rb_bytes),
                (RB_HIST_B, r16_rb_bytes),
            ],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("entry783 SSAO + bilateral blur + TAA ping-pong execute_batch");

    let raw0 = find_rb(&batch.readback_buffers, RB_SSAO_RAW);
    let hist0 = find_rb(&batch.readback_buffers, RB_HIST_A);
    let blur1 = find_rb(&batch.readback_buffers, RB_BLUR_1);
    let hist1 = find_rb(&batch.readback_buffers, RB_HIST_B);

    let raw0_val = |x: u32, y: u32| f32::from(read_u8(raw0, r8_pitch, x, y)) / 255.0;
    let hist0_val = |x: u32, y: u32| f16_to_f32(read_u16(hist0, r16_pitch, x, y));
    let blur1_val = |x: u32, y: u32| f16_to_f32(read_u16(blur1, r16_pitch, x, y));
    let hist1_val = |x: u32, y: u32| f16_to_f32(read_u16(hist1, r16_pitch, x, y));

    let raw_corner = raw0_val(25, 25);
    let raw_edge = raw0_val(25, 50);
    let raw_open = raw0_val(52, 52);
    let raw_wall = raw0_val(10, 10);
    assert!(
        raw_corner < 0.50,
        "raw SSAO concave corner (25,25) should be strongly darkened, got {raw_corner:.4}"
    );
    assert!(
        raw_edge > raw_corner + 0.15 && raw_edge < 0.85,
        "raw SSAO single-wall edge (25,50) should be moderately darkened, got {raw_edge:.4} vs corner {raw_corner:.4}"
    );
    assert!(
        raw_open > 0.98,
        "raw SSAO flat open floor (52,52) should stay bright, got {raw_open:.4}"
    );
    assert!(
        raw_wall > 0.98,
        "raw SSAO raised wall top (10,10) should stay bright, got {raw_wall:.4}"
    );

    let cliff_wall_side = hist0_val(23, 50);
    let cliff_floor_side = hist0_val(24, 50);
    assert!(
        cliff_wall_side > 0.98,
        "bilateral blur leaked dark floor AO onto raised wall (23,50): got {cliff_wall_side:.4}"
    );
    assert!(
        cliff_floor_side < 0.78,
        "bilateral blur leaked bright wall AO onto occluded floor (24,50): got {cliff_floor_side:.4}"
    );
    assert!(
        (cliff_wall_side - cliff_floor_side) > 0.20,
        "depth edge contrast too weak across x=23..24: wall={cliff_wall_side:.4} floor={cliff_floor_side:.4}"
    );

    let mut max_taa_err = 0.0f32;
    let mut changed_pixels = 0u32;
    for y in 0..H {
        for x in 0..W {
            let h0 = hist0_val(x, y);
            let b1 = blur1_val(x, y);
            let h1 = hist1_val(x, y);
            let exp = h0 * 0.75 + b1 * 0.25;
            let err = (h1 - exp).abs();
            max_taa_err = max_taa_err.max(err);
            assert!(
                err <= 0.005,
                "TAA ping-pong mismatch at ({x},{y}): h0={h0:.4} b1={b1:.4} h1={h1:.4} exp={exp:.4} err={err:.5}"
            );
            if (h1 - h0).abs() > 0.002 {
                changed_pixels += 1;
            }
        }
    }
    assert!(
        changed_pixels > 1000,
        "expected Frame 1 jitter/shift to produce measurable temporal blend updates, got {changed_pixels}"
    );

    eprintln!(
        "[entry783 PASS] ssao_bilateral_taa on `{}`: raw=(corner={raw_corner:.4}, edge={raw_edge:.4}, open={raw_open:.4}, wall={raw_wall:.4}) cliff=(wall23={cliff_wall_side:.4}, floor24={cliff_floor_side:.4}) taa_max_err={max_taa_err:.5} blended_px={changed_pixels}/4096",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, "ssao_bilateral_taa");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: NV12 (8-bit) & P010 (10-bit) Planar Video BT.709 + Alpha HUD Overlay
// ============================================================================

fn rgb_to_bt709_yuv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let y = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
    let cb = (-0.114_572 * r - 0.385_428 * g + 0.500_000 * b + 0.5).clamp(0.0, 1.0);
    let cr = (0.500_000 * r - 0.454_153 * g - 0.045_847 * b + 0.5).clamp(0.0, 1.0);
    (y, cb, cr)
}

#[test]
fn entry783_nv12_p010_planar_bt709_and_hud_blend_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("nv12_p010_hud") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const CW: u32 = W / 2;
    const CH: u32 = H / 2;

    const UP_NV12_Y: u64 = 783_201;
    const UP_NV12_UV: u64 = 783_202;
    const UP_P010_Y: u64 = 783_203;
    const UP_P010_UV: u64 = 783_204;
    const TEX_NV12_Y: u64 = 783_205;
    const TEX_NV12_UV: u64 = 783_206;
    const TEX_P010_Y: u64 = 783_207;
    const TEX_P010_UV: u64 = 783_208;
    const OUT_NV12: u64 = 783_209;
    const OUT_P010: u64 = 783_210;
    const HUD_VB: u64 = 783_211;
    const RB_NV12: u64 = 783_212;
    const RB_P010: u64 = 783_213;

    const PSO_YUV2RGB: u64 = 783_250;
    const PSO_HUD: u64 = 783_251;

    let bar_rgb: [[f32; 3]; 4] = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
    ];
    let bar_yuv: [(f32, f32, f32); 4] = [
        rgb_to_bt709_yuv(bar_rgb[0][0], bar_rgb[0][1], bar_rgb[0][2]),
        rgb_to_bt709_yuv(bar_rgb[1][0], bar_rgb[1][1], bar_rgb[1][2]),
        rgb_to_bt709_yuv(bar_rgb[2][0], bar_rgb[2][1], bar_rgb[2][2]),
        rgb_to_bt709_yuv(bar_rgb[3][0], bar_rgb[3][1], bar_rgb[3][2]),
    ];

    let nv12_y_pitch = aligned_pitch(W);
    let nv12_uv_pitch = aligned_pitch(CW * 2);
    let p010_y_pitch = aligned_pitch(W * 2);
    let p010_uv_pitch = aligned_pitch(CW * 4);
    let rgba_pitch = aligned_pitch(W * 4);
    let rgba_rb_bytes = (rgba_pitch * H) as usize;

    let mut nv12_y_data = vec![0u8; (nv12_y_pitch * H) as usize];
    let mut nv12_uv_data = vec![0u8; (nv12_uv_pitch * CH) as usize];
    let mut p010_y_data = vec![0u8; (p010_y_pitch * H) as usize];
    let mut p010_uv_data = vec![0u8; (p010_uv_pitch * CH) as usize];

    for y in 0..H {
        for x in 0..W {
            let band = (x / 16) as usize;
            let (luma, _, _) = bar_yuv[band];
            nv12_y_data[(y * nv12_y_pitch + x) as usize] = (luma * 255.0).round() as u8;
            let y10 = ((luma * 1023.0).round() as u16).min(1023);
            let y16 = y10 << 6;
            let off16 = (y * p010_y_pitch + x * 2) as usize;
            p010_y_data[off16..off16 + 2].copy_from_slice(&y16.to_le_bytes());
        }
    }
    for cy in 0..CH {
        for cx in 0..CW {
            let band = (cx / 8) as usize;
            let (_, cb, cr) = bar_yuv[band];
            let off8 = (cy * nv12_uv_pitch + cx * 2) as usize;
            nv12_uv_data[off8] = (cb * 255.0).round() as u8;
            nv12_uv_data[off8 + 1] = (cr * 255.0).round() as u8;

            let cb10 = ((cb * 1023.0).round() as u16).min(1023);
            let cr10 = ((cr * 1023.0).round() as u16).min(1023);
            let off16 = (cy * p010_uv_pitch + cx * 4) as usize;
            p010_uv_data[off16..off16 + 2].copy_from_slice(&(cb10 << 6).to_le_bytes());
            p010_uv_data[off16 + 2..off16 + 4].copy_from_slice(&(cr10 << 6).to_le_bytes());
        }
    }

    let hud_color = [0.20f32, 0.40, 0.80, 0.50];
    let mut hud_vb = Vec::new();
    let hud_verts = [
        [
            -1.0f32,
            -0.375,
            0.0,
            1.0,
            hud_color[0],
            hud_color[1],
            hud_color[2],
            hud_color[3],
        ],
        [
            1.0,
            -0.375,
            0.0,
            1.0,
            hud_color[0],
            hud_color[1],
            hud_color[2],
            hud_color[3],
        ],
        [
            1.0,
            -0.875,
            0.0,
            1.0,
            hud_color[0],
            hud_color[1],
            hud_color[2],
            hud_color[3],
        ],
        [
            -1.0,
            -0.375,
            0.0,
            1.0,
            hud_color[0],
            hud_color[1],
            hud_color[2],
            hud_color[3],
        ],
        [
            1.0,
            -0.875,
            0.0,
            1.0,
            hud_color[0],
            hud_color[1],
            hud_color[2],
            hud_color[3],
        ],
        [
            -1.0,
            -0.875,
            0.0,
            1.0,
            hud_color[0],
            hud_color[1],
            hud_color[2],
            hud_color[3],
        ],
    ];
    for v in hud_verts {
        push_f32s(&mut hud_vb, &v);
    }

    let yuv2rgb_hlsl = r#"
Texture2D<float> g_y : register(t0);
Texture2D<float2> g_uv : register(t1);
SamplerState g_linear : register(s0);
RWTexture2D<float4> g_rgb_out : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 64 || dtid.y >= 64) {
        return;
    }
    float y = g_y.Load(int3(int2(dtid.xy), 0));
    float2 tc = (float2(dtid.xy) + 0.5) / float2(64.0, 64.0);
    float2 uv = g_uv.SampleLevel(g_linear, tc, 0.0);
    float u = uv.x - 0.5;
    float v = uv.y - 0.5;
    float r = saturate(y + 1.5748 * v);
    float g = saturate(y - 0.187324 * u - 0.468124 * v);
    float b = saturate(y + 1.8556 * u);
    g_rgb_out[dtid.xy] = float4(r, g, b, 1.0);
}
"#;

    let hud_hlsl = r#"
struct VsIn {
    float4 pos : POSITION;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_POSITION;
    float4 col : COLOR0;
};
VsOut VSMain(VsIn i) {
    VsOut o;
    o.pos = i.pos;
    o.col = i.col;
    return o;
}
float4 PSMain(VsOut i) : SV_Target0 {
    return i.col;
}
"#;

    let (yuv_cs, yuv_b) = compile_hlsl_stage(
        "yuv2rgb_cs",
        yuv2rgb_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (hud_vs, hud_vs_b) = compile_hlsl_stage(
        "hud_vs",
        hud_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (hud_ps, hud_ps_b) = compile_hlsl_stage(
        "hud_ps",
        hud_hlsl,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let yuv_b_y = find_binding(&yuv_b, &[1], 0);
    let yuv_b_uv = find_binding(&yuv_b, &[1], 1);
    let yuv_b_samp = find_binding(&yuv_b, &[3], 0);
    let yuv_b_out = find_binding(&yuv_b, &[10], 0);

    let specs = vec![
        make_buffer_spec(UP_NV12_Y, nv12_y_data.len() as u64, true, false),
        make_buffer_spec(UP_NV12_UV, nv12_uv_data.len() as u64, true, false),
        make_buffer_spec(UP_P010_Y, p010_y_data.len() as u64, true, false),
        make_buffer_spec(UP_P010_UV, p010_uv_data.len() as u64, true, false),
        make_tex2d_spec(TEX_NV12_Y, W, H, DXGI_FORMAT_R8_UNORM, false, false),
        make_tex2d_spec(TEX_NV12_UV, CW, CH, DXGI_FORMAT_R8G8_UNORM, false, false),
        make_tex2d_spec(TEX_P010_Y, W, H, DXGI_FORMAT_R16_UNORM, false, false),
        make_tex2d_spec(TEX_P010_UV, CW, CH, DXGI_FORMAT_R16G16_UNORM, false, false),
        make_tex2d_spec(OUT_NV12, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(OUT_P010, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(HUD_VB, hud_vb.len() as u64, true, false),
        make_buffer_spec(RB_NV12, rgba_rb_bytes as u64, false, true),
        make_buffer_spec(RB_P010, rgba_rb_bytes as u64, false, true),
    ];
    let all_res_ids: Vec<u64> = specs.iter().map(|s| s.id).collect();

    let mut rtv_fmts = [0u32; 8];
    rtv_fmts[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let gfx_psos = vec![make_gfx_pso(
        PSO_HUD,
        hud_vs,
        Some(hud_ps),
        merge_bindings(&[&hud_vs_b, &hud_ps_b]),
        vec![("POSITION".into(), 0, 0), ("COLOR".into(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        rtv_fmts,
        1,
        0,
        false,
        false,
        true,
    )];

    let compute_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_YUV2RGB,
        cs_spirv: yuv_cs,
        bindings: yuv_b,
    }];

    let linear_sampler = D3d12ExecBoundSlot {
        spirv_binding: yuv_b_samp.spirv_binding,
        kind: yuv_b_samp.kind,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 0.0,
        },
    };

    let cmds = vec![
        barrier_cmd(UP_NV12_Y, 0, D3D12_RESOURCE_STATE_COPY_SOURCE),
        barrier_cmd(UP_NV12_UV, 0, D3D12_RESOURCE_STATE_COPY_SOURCE),
        barrier_cmd(UP_P010_Y, 0, D3D12_RESOURCE_STATE_COPY_SOURCE),
        barrier_cmd(UP_P010_UV, 0, D3D12_RESOURCE_STATE_COPY_SOURCE),
        barrier_cmd(TEX_NV12_Y, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(TEX_NV12_UV, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(TEX_P010_Y, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(TEX_P010_UV, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_NV12_Y,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_NV12_Y,
            src_offset: 0,
            row_pitch: nv12_y_pitch,
            width: W,
            height: H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_NV12_UV,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_NV12_UV,
            src_offset: 0,
            row_pitch: nv12_uv_pitch,
            width: CW,
            height: CH,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_P010_Y,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_P010_Y,
            src_offset: 0,
            row_pitch: p010_y_pitch,
            width: W,
            height: H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_P010_UV,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_P010_UV,
            src_offset: 0,
            row_pitch: p010_uv_pitch,
            width: CW,
            height: CH,
            depth: 1,
        },
        barrier_cmd(
            TEX_NV12_Y,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_NV12_UV,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_P010_Y,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_P010_UV,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(OUT_NV12, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        barrier_cmd(OUT_P010, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_YUV2RGB,
            bindings: vec![
                cs_tex_srv(yuv_b_y, TEX_NV12_Y, DXGI_FORMAT_R8_UNORM),
                cs_tex_srv(yuv_b_uv, TEX_NV12_UV, DXGI_FORMAT_R8G8_UNORM),
                linear_sampler.clone(),
                cs_tex_uav(yuv_b_out, OUT_NV12),
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_YUV2RGB,
            bindings: vec![
                cs_tex_srv(yuv_b_y, TEX_P010_Y, DXGI_FORMAT_R16_UNORM),
                cs_tex_srv(yuv_b_uv, TEX_P010_UV, DXGI_FORMAT_R16G16_UNORM),
                linear_sampler,
                cs_tex_uav(yuv_b_out, OUT_P010),
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(HUD_VB, 0, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
        barrier_cmd(
            OUT_NV12,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            OUT_P010,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(HUD_VB, 0, 32)],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(OUT_NV12, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_HUD,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(OUT_P010, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_HUD,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            OUT_NV12,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            OUT_P010,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_NV12,
            dst_offset: 0,
            row_pitch: rgba_pitch,
            width: W,
            height: H,
            src_tex_id: OUT_NV12,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_P010,
            dst_offset: 0,
            row_pitch: rgba_pitch,
            width: W,
            height: H,
            src_tex_id: OUT_P010,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &specs,
            &[
                (UP_NV12_Y, nv12_y_data.as_slice()),
                (UP_NV12_UV, nv12_uv_data.as_slice()),
                (UP_P010_Y, p010_y_data.as_slice()),
                (UP_P010_UV, p010_uv_data.as_slice()),
                (HUD_VB, hud_vb.as_slice()),
            ],
            &[(RB_NV12, rgba_rb_bytes), (RB_P010, rgba_rb_bytes)],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("entry783 NV12/P010 BT.709 + HUD execute_batch");

    let rb_nv12 = find_rb(&batch.readback_buffers, RB_NV12);
    let rb_p010 = find_rb(&batch.readback_buffers, RB_P010);

    let check_pipeline = |name: &str, rb: &[u8], max_tol: i32| -> (i32, [u8; 4]) {
        let mut max_err = 0i32;
        for (band, &base) in bar_rgb.iter().enumerate() {
            let x = (band as u32) * 16 + 8;
            let exp_vid = [
                (base[0] * 255.0).round() as i32,
                (base[1] * 255.0).round() as i32,
                (base[2] * 255.0).round() as i32,
            ];
            let exp_hud = [
                ((0.5 * hud_color[0] + 0.5 * base[0]) * 255.0).round() as i32,
                ((0.5 * hud_color[1] + 0.5 * base[1]) * 255.0).round() as i32,
                ((0.5 * hud_color[2] + 0.5 * base[2]) * 255.0).round() as i32,
            ];

            for y in [20u32, 62u32] {
                let got = read_rgba8(rb, rgba_pitch, x, y);
                for c in 0..3 {
                    let err = (i32::from(got[c]) - exp_vid[c]).abs();
                    max_err = max_err.max(err);
                    assert!(
                        err <= max_tol,
                        "{name} video bar={band} ({x},{y}) chan {c}: got={} exp={} (max_tol={max_tol})",
                        got[c],
                        exp_vid[c]
                    );
                }
                assert_eq!(got[3], 255, "{name} video alpha mismatch at ({x},{y})");
            }

            let got_hud = read_rgba8(rb, rgba_pitch, x, 52);
            for c in 0..3 {
                let err = (i32::from(got_hud[c]) - exp_hud[c]).abs();
                max_err = max_err.max(err);
                assert!(
                    err <= max_tol,
                    "{name} HUD bar={band} ({x},52) chan {c}: got={} exp={} (max_tol={max_tol})",
                    got_hud[c],
                    exp_hud[c]
                );
            }
        }
        let seam = read_rgba8(rb, rgba_pitch, 15, 20);
        assert!(
            seam[0] > 100 && seam[0] < 245,
            "{name} expected bilinear chroma upsampling at seam (15,20), got {seam:?}"
        );
        (max_err, seam)
    };

    let (nv12_err, nv12_seam) = check_pipeline("NV12-8bit", rb_nv12, 3);
    let (p010_err, p010_seam) = check_pipeline("P010-10bit", rb_p010, 2);

    eprintln!(
        "[entry783 PASS] nv12_p010_hud on `{}`: nv12_max_err={nv12_err} seam={nv12_seam:?}, p010_max_err={p010_err} seam={p010_seam:?}",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, "nv12_p010_hud");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Packed FP16 Vertex Input + Compute f16tof32/f32tof16 RWByteAddressBuffer
//         Skinning + Indexed Draw
// ============================================================================

#[test]
fn entry783_fp16_rwbyteaddress_skinning_and_indexed_draw_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("fp16_bab_skinning") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const NUM_VERTS: u32 = 8;
    const VERT_STRIDE: u32 = 12;

    const SRC_VB: u64 = 783_301;
    const SKIN_VB: u64 = 783_302;
    const IB_BUF: u64 = 783_303;
    const RT_OUT: u64 = 783_304;
    const RB_SKIN_VB: u64 = 783_305;
    const RB_RT: u64 = 783_306;

    const PSO_SKIN: u64 = 783_350;
    const PSO_DRAW: u64 = 783_351;

    let rest_verts: [([f32; 4], [f32; 2]); 8] = [
        ([-0.25, 0.25, 0.0, 1.0], [0.50, 0.25]),
        ([0.25, 0.25, 0.0, 1.0], [0.50, 0.25]),
        ([0.25, -0.25, 0.0, 1.0], [0.50, 0.25]),
        ([-0.25, -0.25, 0.0, 1.0], [0.50, 0.25]),
        ([-0.25, 0.25, 0.0, 1.0], [0.25, 0.25]),
        ([0.25, 0.25, 0.0, 1.0], [0.25, 0.25]),
        ([0.25, -0.25, 0.0, 1.0], [0.25, 0.25]),
        ([-0.25, -0.25, 0.0, 1.0], [0.25, 0.25]),
    ];

    let mut src_vb_bytes = Vec::with_capacity((NUM_VERTS * VERT_STRIDE) as usize);
    for (pos, uv) in rest_verts {
        push_u32s(
            &mut src_vb_bytes,
            &[
                pack_f16x2(pos[0], pos[1]),
                pack_f16x2(pos[2], pos[3]),
                pack_f16x2(uv[0], uv[1]),
            ],
        );
    }

    let indices: [u32; 12] = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    let mut ib_bytes = Vec::with_capacity(indices.len() * 4);
    push_u32s(&mut ib_bytes, &indices);

    let skin_hlsl = r#"
ByteAddressBuffer g_src : register(t0);
RWByteAddressBuffer g_dst : register(u0);

[numthreads(8, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint vid = dtid.x;
    if (vid >= 8u) {
        return;
    }
    uint base_off = vid * 12u;
    uint w0 = g_src.Load(base_off + 0u);
    uint w1 = g_src.Load(base_off + 4u);
    uint w2 = g_src.Load(base_off + 8u);

    float x = f16tof32(w0 & 0xFFFFu);
    float y = f16tof32(w0 >> 16u);
    float z = f16tof32(w1 & 0xFFFFu);
    float w = f16tof32(w1 >> 16u);
    float u = f16tof32(w2 & 0xFFFFu);
    float v = f16tof32(w2 >> 16u);

    float bw0 = (vid < 4u) ? 1.0 : 0.0;
    float bw1 = 1.0 - bw0;

    float2 p0 = float2(x - 0.5, y + 0.5);
    float2 p1 = float2(x + 0.5, y - 0.5);
    float2 skinned_xy = p0 * bw0 + p1 * bw1;

    float2 uv0 = float2(u + 0.25, v);
    float2 uv1 = float2(u, v + 0.50);
    float2 skinned_uv = uv0 * bw0 + uv1 * bw1;

    uint out0 = (f32tof16(skinned_xy.x) & 0xFFFFu) | ((f32tof16(skinned_xy.y) & 0xFFFFu) << 16u);
    uint out1 = (f32tof16(z) & 0xFFFFu) | ((f32tof16(w) & 0xFFFFu) << 16u);
    uint out2 = (f32tof16(skinned_uv.x) & 0xFFFFu) | ((f32tof16(skinned_uv.y) & 0xFFFFu) << 16u);

    g_dst.Store(base_off + 0u, out0);
    g_dst.Store(base_off + 4u, out1);
    g_dst.Store(base_off + 8u, out2);
}
"#;

    let draw_hlsl = r#"
struct VsIn {
    float4 pos : POSITION;
    float2 uv  : TEXCOORD0;
};
struct VsOut {
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
};
VsOut VSMain(VsIn i) {
    VsOut o;
    o.pos = i.pos;
    o.uv = i.uv;
    return o;
}
float4 PSMain(VsOut i) : SV_Target0 {
    return float4(i.uv.x, i.uv.y, 0.5, 1.0);
}
"#;

    let (skin_cs, skin_b) = compile_hlsl_stage(
        "fp16_skin_cs",
        skin_hlsl,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (draw_vs, draw_vs_b) = compile_hlsl_stage(
        "fp16_draw_vs",
        draw_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (draw_ps, draw_ps_b) = compile_hlsl_stage(
        "fp16_draw_ps",
        draw_hlsl,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let skin_b_src = find_binding(&skin_b, &[2], 0);
    let skin_b_dst = find_binding(&skin_b, &[4], 0);

    let vb_size = u64::from(NUM_VERTS * VERT_STRIDE);
    let rgba_pitch = aligned_pitch(W * 4);
    let rgba_rb_bytes = (rgba_pitch * H) as usize;

    let specs = vec![
        make_buffer_spec(SRC_VB, vb_size, true, false),
        make_buffer_spec(SKIN_VB, vb_size, false, false),
        make_buffer_spec(IB_BUF, ib_bytes.len() as u64, true, false),
        make_tex2d_spec(RT_OUT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_SKIN_VB, vb_size, false, true),
        make_buffer_spec(RB_RT, rgba_rb_bytes as u64, false, true),
    ];
    let all_res_ids: Vec<u64> = specs.iter().map(|s| s.id).collect();

    let mut rtv_fmts = [0u32; 8];
    rtv_fmts[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let gfx_psos = vec![make_gfx_pso(
        PSO_DRAW,
        draw_vs,
        Some(draw_ps),
        merge_bindings(&[&draw_vs_b, &draw_ps_b]),
        vec![("POSITION".into(), 0, 0), ("TEXCOORD".into(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R16G16_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 8,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        rtv_fmts,
        1,
        0,
        false,
        false,
        false,
    )];

    let compute_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_SKIN,
        cs_spirv: skin_cs,
        bindings: skin_b,
    }];

    let cmds = vec![
        barrier_cmd(SRC_VB, 0, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        barrier_cmd(SKIN_VB, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SKIN,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: skin_b_src.spirv_binding,
                    kind: skin_b_src.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: SRC_VB,
                        offset: 0,
                        size: vb_size,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: skin_b_dst.spirv_binding,
                    kind: skin_b_dst.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: SKIN_VB,
                        offset: 0,
                        size: vb_size,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            SKIN_VB,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(IB_BUF, 0, D3D12_RESOURCE_STATE_INDEX_BUFFER),
        barrier_cmd(RT_OUT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(SKIN_VB, 0, VERT_STRIDE)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB_BUF, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_DRAW,
            bindings: Vec::new(),
            index_count: indices.len() as u32,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        barrier_cmd(
            SKIN_VB,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_SKIN_VB,
            dst_offset: 0,
            src_id: SKIN_VB,
            src_offset: 0,
            num_bytes: vb_size,
        },
        barrier_cmd(
            RT_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_RT,
            dst_offset: 0,
            row_pitch: rgba_pitch,
            width: W,
            height: H,
            src_tex_id: RT_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &specs,
            &[
                (SRC_VB, src_vb_bytes.as_slice()),
                (IB_BUF, ib_bytes.as_slice()),
            ],
            &[(RB_SKIN_VB, vb_size as usize), (RB_RT, rgba_rb_bytes)],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("entry783 FP16 skinning + indexed draw execute_batch");

    let rb_vb = find_rb(&batch.readback_buffers, RB_SKIN_VB);
    for (vid, (pos, uv)) in rest_verts.iter().enumerate() {
        let (dx, dy, du, dv) = if vid < 4 {
            (-0.5f32, 0.5f32, 0.25f32, 0.0f32)
        } else {
            (0.5f32, -0.5f32, 0.0f32, 0.50f32)
        };
        let exp0 = pack_f16x2(pos[0] + dx, pos[1] + dy);
        let exp1 = pack_f16x2(pos[2], pos[3]);
        let exp2 = pack_f16x2(uv[0] + du, uv[1] + dv);
        let base = vid * 12;
        assert_eq!(
            read_u32(rb_vb, base),
            exp0,
            "skinned FP16 VB vid={vid} word0 mismatch"
        );
        assert_eq!(
            read_u32(rb_vb, base + 4),
            exp1,
            "skinned FP16 VB vid={vid} word1 mismatch"
        );
        assert_eq!(
            read_u32(rb_vb, base + 8),
            exp2,
            "skinned FP16 VB vid={vid} word2 mismatch"
        );
    }

    let rb_rt = find_rb(&batch.readback_buffers, RB_RT);
    let mut q0_px = 0u32;
    let mut q1_px = 0u32;
    let mut bg_px = 0u32;
    for y in 0..H {
        for x in 0..W {
            let got = read_rgba8(rb_rt, rgba_pitch, x, y);
            let in_q0 = (8..24).contains(&x) && (8..24).contains(&y);
            let in_q1 = (40..56).contains(&x) && (40..56).contains(&y);
            if in_q0 {
                q0_px += 1;
                assert!(
                    (i32::from(got[0]) - 191).abs() <= 1
                        && (i32::from(got[1]) - 64).abs() <= 1
                        && (i32::from(got[2]) - 128).abs() <= 1
                        && got[3] == 255,
                    "Quad 0 pixel ({x},{y}) mismatch: got {got:?}"
                );
            } else if in_q1 {
                q1_px += 1;
                assert!(
                    (i32::from(got[0]) - 64).abs() <= 1
                        && (i32::from(got[1]) - 191).abs() <= 1
                        && (i32::from(got[2]) - 128).abs() <= 1
                        && got[3] == 255,
                    "Quad 1 pixel ({x},{y}) mismatch: got {got:?}"
                );
            } else {
                bg_px += 1;
                assert_eq!(got, [0, 0, 0, 255], "Background pixel ({x},{y}) mismatch");
            }
        }
    }
    assert_eq!(q0_px, 256);
    assert_eq!(q1_px, 256);
    assert_eq!(bg_px, 3584);

    eprintln!(
        "[entry783 PASS] fp16_bab_skinning on `{}`: 24/24 f16 words bit-exact, q0_px={q0_px}, q1_px={q1_px}, bg_px={bg_px}, 4096/4096 verified",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &all_res_ids, "fp16_bab_skinning");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
