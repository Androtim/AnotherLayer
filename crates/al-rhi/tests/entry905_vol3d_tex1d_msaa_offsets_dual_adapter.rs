//! Entry #905: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Compute `RWTexture3D` Volume Population + Trilinear Raymarch
//!    (`entry905_vol3d_compute_raymarch_dual_adapter`):**
//!    - Compute shader populates a `16x16x16` `RWTexture3D<float4>` (`R8G8B8A8_UNORM`) with
//!      concentric colored density shells (warm red-orange core, emerald middle shell, cool blue
//!      outer shell, and empty exterior).
//!    - Transitions the 3D volume to `PIXEL_SHADER_RESOURCE` and renders a `64x64` raymarch pass
//!      that steps 32 samples along Z using trilinear `Texture3D::SampleLevel` with front-to-back
//!      alpha compositing over a dark background.
//!    - Readback verifies distinct center, mid-shell, outer-shell, and background colors, plus
//!      full-image parity against a CPU trilinear volume raymarch reference and zero-leak teardown.
//!
//! 2. **`Texture1DArray` 4-Slice Palette LUT + `R16_FLOAT` / `R32G32_FLOAT` Formats
//!    (`entry905_tex1d_array_palette_r16f_r32g32f_dual_adapter`):**
//!    - Populates a `64x1x4` `Texture1DArray` (`R8G8B8A8_UNORM`) with 4 mutually distinct palette
//!      ramps (slices 0..3).
//!    - Pass 1 renders MRTs into `64x64` `R16_FLOAT` (palette coordinate) and `R32G32_FLOAT`
//!      (quadrant slice index + high-precision row gain) targets.
//!    - Pass 2 samples `Texture1DArray` (`slices 0..3`), `R16_FLOAT` SRV, and `R32G32_FLOAT` SRV
//!      into a 4-quadrant `R8G8B8A8_UNORM` target.
//!    - Readback verifies `R16_FLOAT` precision, `R32G32_FLOAT` precision, exact 4-slice isolation,
//!      full-image parity against CPU reference (`<= 1 LSB`), and zero-leak teardown.
//!
//! 3. **`COPY` -> `DIRECT` Timeline + 4x MSAA Edge Resolve + Sub-Rect Crop
//!    (`entry905_copy_direct_timeline_msaa4x_resolve_crop_dual_adapter`):**
//!    - `COPY` queue uploads vertex and constant buffers into device-local memory and signals a
//!      timeline fence (`value = 1`).
//!    - `DIRECT` queue waits on the timeline fence, renders tilted diagonal foreground triangles
//!      into a `64x64` 4x MSAA `R8G8B8A8_UNORM` RTV, executes `ResolveSubresource` into a 1x
//!      target, and crops a `32x24` sub-rectangle via `CopyTextureToTextureRegion` into a staging
//!      target (`value = 2`).
//!    - Readback verifies pure background, pure foreground, antialiased intermediate edge pixels
//!      strictly between background and foreground, bit-for-bit crop alignment across all 768
//!      cropped pixels, and zero-leak teardown.
//!
//! 4. **Multi-Mesh Shared VB/IB/Instance Buffer with Non-Zero `BaseVertex` / `StartIndex` /
//!    `StartInstance` Offsets (`entry905_shared_vb_ib_inst_nonzero_offsets_dual_adapter`):**
//!    - Packs 4 distinct quadrant meshes (with decoy vertices between them) into ONE shared VB,
//!      all 4 index runs (with decoy index prefixes) into ONE shared IB, and a poison record plus
//!      4 distinct instance color records into ONE shared instance buffer.
//!    - Executes 4 `DrawIndexedInstanced` calls with non-zero `BaseVertexLocation`,
//!      `StartIndexLocation`, and `StartInstanceLocation`, validating D3D12 `SV_VertexID` and
//!      `SV_InstanceID` semantics on Vulkan inside the vertex shader.
//!    - Readback verifies all 4 quadrant colors, positions, and background margins with zero
//!      offset corruption and zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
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

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R16_FLOAT: u32 = 54;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;

const D3D12_SRV_DIMENSION_TEXTURE1DARRAY: u32 = 3;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 0x0000_0002;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;
const D3D12_RESOURCE_STATE_RESOLVE_DEST: u32 = 0x0000_1000;
const D3D12_RESOURCE_STATE_RESOLVE_SOURCE: u32 = 0x0000_2000;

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
    let dir = std::env::temp_dir().join(format!("al_entry905_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor_in_dir(label: &str, cache_dir: &Path) -> Option<(D3d12VkExecutor, AdapterCaps)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry905 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry905] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry905 skip] {label}: executor init failed ({e:?})");
            return None;
        }
    };
    Some((exec, caps))
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let Some((exec, caps)) = open_executor_in_dir(label, &cache_dir) else {
        let _ = std::fs::remove_dir_all(&cache_dir);
        return None;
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

fn make_fullscreen_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_formats_slice: &[u32],
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    for (i, &fmt) in rtv_formats_slice.iter().enumerate().take(8) {
        rtv_formats[i] = fmt;
    }
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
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
        num_rts: rtv_formats_slice.len() as u32,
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

fn clamp_sampler(filter: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter,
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

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x3FF);
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let v = (frac as f32) * 2.0f32.powi(-24);
            if sign != 0 {
                -v
            } else {
                v
            }
        }
    } else if exp == 31 {
        let f_bits = sign | (0xFF << 23) | (frac << 13);
        f32::from_bits(f_bits)
    } else {
        let f_exp = (exp + 112) << 23;
        let f_frac = frac << 13;
        f32::from_bits(sign | f_exp | f_frac)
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
        "[entry905 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        mat_res.len(),
        mat_heaps.len(),
    );
    assert_eq!(ring.active_slab_count, 0, "{label}: active slab leak");
    assert_eq!(ring.resident_slab_bytes, 0, "{label}: resident slab leak");
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroy leak"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retire leak"
    );
    assert_eq!(tracked, 0, "{label}: tracked allocated bytes leak");
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
    assert!(
        mat_res.is_empty(),
        "{label}: materialized resource leak: {mat_res:?}"
    );
    assert!(
        mat_heaps.is_empty(),
        "{label}: materialized heap leak: {mat_heaps:?}"
    );
}

const FULLSCREEN_TRI_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
};

VsOut main(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? -3.0 : 1.0);
    VsOut o;
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;

// ============================================================================
// Test 1: Compute RWTexture3D Volume Population + Trilinear Raymarch
// ============================================================================

const VOL3D_POPULATE_CS_HLSL: &str = r#"
RWTexture3D<float4> gVol : register(u0);

[numthreads(4, 4, 4)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 16u || tid.y >= 16u || tid.z >= 16u) {
        return;
    }
    float3 p = ((float3(tid) + 0.5) / 16.0) * 2.0 - 1.0;
    float r = length(p);

    float4 col = float4(0.0, 0.0, 0.0, 0.0);
    if (r < 0.35) {
        col = float4(1.0, 0.25, 0.10, 0.90);
    } else if (r < 0.65) {
        col = float4(0.10, 0.85, 0.30, 0.55);
    } else if (r < 0.88) {
        col = float4(0.15, 0.35, 0.95, 0.30);
    }
    gVol[tid] = col;
}
"#;

const VOL3D_RAYMARCH_PS_HLSL: &str = r#"
Texture3D<float4> gVol : register(t0);
SamplerState gSamp : register(s0);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    float2 uv = pos.xy / 64.0;
    float3 accum = float3(0.0, 0.0, 0.0);
    float trans = 1.0;
    for (uint i = 0u; i < 32u; i = i + 1u) {
        float z = (float(i) + 0.5) / 32.0;
        float4 s = gVol.SampleLevel(gSamp, float3(uv.x, uv.y, z), 0.0);
        float a = saturate(s.a * 0.35);
        accum = accum + trans * s.rgb * a;
        trans = trans * (1.0 - a);
    }
    float3 bg = float3(0.08, 0.06, 0.14);
    float3 out_col = saturate(accum + trans * bg);
    return float4(out_col, 1.0);
}
"#;

fn cpu_vol3d_voxel(x: u32, y: u32, z: u32) -> [f32; 4] {
    let px = ((x as f32 + 0.5) / 16.0) * 2.0 - 1.0;
    let py = ((y as f32 + 0.5) / 16.0) * 2.0 - 1.0;
    let pz = ((z as f32 + 0.5) / 16.0) * 2.0 - 1.0;
    let r = (px * px + py * py + pz * pz).sqrt();
    let raw = if r < 0.35 {
        [1.0f32, 0.25, 0.10, 0.90]
    } else if r < 0.65 {
        [0.10, 0.85, 0.30, 0.55]
    } else if r < 0.88 {
        [0.15, 0.35, 0.95, 0.30]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    };
    // Quantize to R8G8B8A8_UNORM to match RWTexture3D storage.
    [
        (raw[0] * 255.0).round() / 255.0,
        (raw[1] * 255.0).round() / 255.0,
        (raw[2] * 255.0).round() / 255.0,
        (raw[3] * 255.0).round() / 255.0,
    ]
}

fn cpu_vol3d_sample_trilinear(vol: &[[f32; 4]; 16 * 16 * 16], u: f32, v: f32, w: f32) -> [f32; 4] {
    let fx = u.clamp(0.0, 1.0) * 16.0 - 0.5;
    let fy = v.clamp(0.0, 1.0) * 16.0 - 0.5;
    let fz = w.clamp(0.0, 1.0) * 16.0 - 0.5;

    let x0 = (fx.floor() as i32).clamp(0, 15) as usize;
    let x1 = (fx.floor() as i32 + 1).clamp(0, 15) as usize;
    let y0 = (fy.floor() as i32).clamp(0, 15) as usize;
    let y1 = (fy.floor() as i32 + 1).clamp(0, 15) as usize;
    let z0 = (fz.floor() as i32).clamp(0, 15) as usize;
    let z1 = (fz.floor() as i32 + 1).clamp(0, 15) as usize;

    let tx = (fx - fx.floor()).clamp(0.0, 1.0);
    let ty = (fy - fy.floor()).clamp(0.0, 1.0);
    let tz = (fz - fz.floor()).clamp(0.0, 1.0);

    let idx = |x: usize, y: usize, z: usize| z * 256 + y * 16 + x;
    let mut out = [0.0f32; 4];
    for ch in 0..4 {
        let c000 = vol[idx(x0, y0, z0)][ch];
        let c100 = vol[idx(x1, y0, z0)][ch];
        let c010 = vol[idx(x0, y1, z0)][ch];
        let c110 = vol[idx(x1, y1, z0)][ch];
        let c001 = vol[idx(x0, y0, z1)][ch];
        let c101 = vol[idx(x1, y0, z1)][ch];
        let c011 = vol[idx(x0, y1, z1)][ch];
        let c111 = vol[idx(x1, y1, z1)][ch];

        let c00 = c000 + (c100 - c000) * tx;
        let c10 = c010 + (c110 - c010) * tx;
        let c01 = c001 + (c101 - c001) * tx;
        let c11 = c011 + (c111 - c011) * tx;

        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;
        out[ch] = c0 + (c1 - c0) * tz;
    }
    out
}

fn cpu_vol3d_raymarch_pixel(vol: &[[f32; 4]; 16 * 16 * 16], x: u32, y: u32) -> [u8; 4] {
    let u = (x as f32 + 0.5) / 64.0;
    let v = (y as f32 + 0.5) / 64.0;
    let mut accum = [0.0f32; 3];
    let mut trans = 1.0f32;
    for i in 0..32u32 {
        let z = (i as f32 + 0.5) / 32.0;
        let s = cpu_vol3d_sample_trilinear(vol, u, v, z);
        let a = (s[3] * 0.35).clamp(0.0, 1.0);
        for ch in 0..3 {
            accum[ch] += trans * s[ch] * a;
        }
        trans *= 1.0 - a;
    }
    let bg = [0.08f32, 0.06, 0.14];
    [
        ((accum[0] + trans * bg[0]).clamp(0.0, 1.0) * 255.0).round() as u8,
        ((accum[1] + trans * bg[1]).clamp(0.0, 1.0) * 255.0).round() as u8,
        ((accum[2] + trans * bg[2]).clamp(0.0, 1.0) * 255.0).round() as u8,
        255,
    ]
}

#[test]
fn entry905_vol3d_compute_raymarch_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "vol3d_compute_raymarch";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const VOL_DIM: u32 = 16;
    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    const RES_VOL3D: u64 = 905_1001;
    const RES_RTV: u64 = 905_1002;
    const RES_RB: u64 = 905_1003;

    const PSO_CS: u64 = 905_1101;
    const PSO_GFX: u64 = 905_1102;

    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "entry905_vol3d_pop_cs.hlsl",
        VOL3D_POPULATE_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry905_vol3d_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry905_vol3d_raymarch_ps.hlsl",
        VOL3D_RAYMARCH_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cs_vol = find_binding(&cs_bindings, &[10], 0);
    let b_ps_vol = find_binding(&ps_bindings, &[1], 0);
    let b_ps_samp = find_binding(&ps_bindings, &[3], 0);

    let resources = [
        D3d12ExecResourceSpec {
            id: RES_VOL3D,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 4,
                width: VOL_DIM,
                height: VOL_DIM,
                depth_or_array_size: VOL_DIM,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        make_tex2d_spec(RES_RTV, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RES_RB, RB_BYTES as u64, false, true),
    ];

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };
    let gfx_pso = make_fullscreen_gfx_pso(
        PSO_GFX,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
    );

    let cmds = vec![
        barrier_cmd(
            RES_VOL3D,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_cs_vol.spirv_binding,
                kind: b_cs_vol.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: RES_VOL3D,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: VOL_DIM,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                },
            }],
            x: VOL_DIM / 4,
            y: VOL_DIM / 4,
            z: VOL_DIM / 4,
        },
        barrier_cmd(
            RES_VOL3D,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RTV, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_vol.spirv_binding,
                    kind: b_ps_vol.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_VOL3D,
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
                    spirv_binding: b_ps_samp.spirv_binding,
                    kind: b_ps_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: clamp_sampler(D3D12_FILTER_MIN_MAG_MIP_LINEAR),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RES_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(RES_RB, RB_BYTES)],
            &[gfx_pso],
            &[cmp_pso],
            &cmds,
            None,
        )
        .expect("entry905 test 1 execute_batch");

    let mut cpu_vol = [[0.0f32; 4]; 16 * 16 * 16];
    for z in 0..16u32 {
        for y in 0..16u32 {
            for x in 0..16u32 {
                cpu_vol[(z * 256 + y * 16 + x) as usize] = cpu_vol3d_voxel(x, y, z);
            }
        }
    }

    let rb = find_rb(&batch.readback_buffers, RES_RB);
    let mut max_diff = 0u8;
    let mut over_tol = 0usize;
    for y in 0..H {
        for x in 0..W {
            let got = read_rgba8(rb, PITCH, x, y);
            let expected = cpu_vol3d_raymarch_pixel(&cpu_vol, x, y);
            for ch in 0..4 {
                let d = got[ch].abs_diff(expected[ch]);
                if d > max_diff {
                    max_diff = d;
                }
                if d > 3 {
                    if over_tol < 8 {
                        eprintln!(
                            "[entry905 test 1 mismatch] ({x},{y}) got={got:?} expected={expected:?}"
                        );
                    }
                    over_tol += 1;
                }
            }
        }
    }

    let center_px = read_rgba8(rb, PITCH, 32, 32);
    let mid_shell_px = read_rgba8(rb, PITCH, 47, 32);
    let outer_shell_px = read_rgba8(rb, PITCH, 56, 32);
    let bg_px = read_rgba8(rb, PITCH, 2, 2);

    eprintln!(
        "[entry905 test 1] adapter=`{}` max_diff={max_diff} over_tol={over_tol} center={center_px:?} mid_shell={mid_shell_px:?} outer_shell={outer_shell_px:?} bg={bg_px:?}",
        caps.device_name,
    );

    assert_eq!(
        over_tol, 0,
        "RWTexture3D raymarch exceeded 3 LSB tolerance (max_diff={max_diff})"
    );
    // Verify distinct center (core red-orange contribution), mid-shell (emerald), outer-shell
    // (blue), and pure background.
    assert!(
        bg_px[0].abs_diff(20) <= 1 && bg_px[1].abs_diff(15) <= 1 && bg_px[2].abs_diff(36) <= 1,
        "corner background must match dark backdrop, got {bg_px:?}"
    );
    assert!(
        center_px[0] > mid_shell_px[0] + 15 && center_px[0] > bg_px[0] + 40,
        "center ray must pick up dense red-orange core: center={center_px:?} mid={mid_shell_px:?} bg={bg_px:?}"
    );
    assert!(
        mid_shell_px[1] > mid_shell_px[0] + 40 && mid_shell_px[1] > mid_shell_px[2] + 15,
        "mid-shell ring must be strongly emerald-dominant: mid={mid_shell_px:?}"
    );
    assert!(
        outer_shell_px[2] > outer_shell_px[0] + 40
            && outer_shell_px[2] > outer_shell_px[1] + 20
            && outer_shell_px[2] > bg_px[2] + 35,
        "outer-shell ring must be distinctly blue above background: outer={outer_shell_px:?} bg={bg_px:?}"
    );

    let all_ids = [RES_VOL3D, RES_RTV, RES_RB];
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Texture1DArray 4-Slice Palette LUT + R16_FLOAT / R32G32_FLOAT
// ============================================================================

const FLOAT_MRT_GEN_PS_HLSL: &str = r#"
struct MrtOut {
    float  coord : SV_Target0;
    float2 meta  : SV_Target1;
};

MrtOut main(float4 pos : SV_Position) {
    uint x = uint(pos.x);
    uint y = uint(pos.y);
    uint qx = x >> 5u;
    uint qy = y >> 5u;
    uint slice = qy * 2u + qx;
    uint lx = x & 31u;
    uint ly = y & 31u;

    // Palette lookup coordinate in [0, 1] targeting exact even texels (2*lx + 0.5)/64.
    float u_lut = (float(lx * 2u) + 0.5) / 64.0;
    // Fine-grained 32-bit float gain in [0.75, 0.9921875] exercising R32G32_FLOAT precision.
    float gain = 0.75 + float(ly) * (0.25 / 32.0) + float(lx) * 0.000125;

    MrtOut o;
    o.coord = u_lut;
    o.meta = float2(float(slice), gain);
    return o;
}
"#;

const TEX1D_ARRAY_SAMPLE_PS_HLSL: &str = r#"
Texture1DArray<float4> gPalette : register(t0);
Texture2D<float>       gCoord16 : register(t1);
Texture2D<float2>      gMeta32  : register(t2);
SamplerState           gSamp    : register(s0);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    int2 xy = int2(pos.xy);
    float u_lut = gCoord16.Load(int3(xy, 0));
    float2 meta = gMeta32.Load(int3(xy, 0));
    float4 pal = gPalette.SampleLevel(gSamp, float2(u_lut, meta.x), 0.0);
    return float4(saturate(pal.rgb * meta.y), 1.0);
}
"#;

fn palette_texel(slice: u32, idx: u32) -> [u8; 4] {
    let i = idx as u8;
    match slice {
        0 => [40u8.saturating_add(i.saturating_mul(3)), 20, 30, 255],
        1 => [24, 40u8.saturating_add(i.saturating_mul(3)), 36, 255],
        2 => [28, 34, 40u8.saturating_add(i.saturating_mul(3)), 255],
        _ => [
            240u8.saturating_sub(i.saturating_mul(2)),
            50u8.saturating_add(i.saturating_mul(3)),
            190u8.saturating_sub(i.saturating_mul(2)),
            255,
        ],
    }
}

#[test]
fn entry905_tex1d_array_palette_r16f_r32g32f_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "tex1d_array_palette_r16f_r32g32f";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const LUT_W: u32 = 64;
    const SLICES: u32 = 4;
    const LUT_PITCH: u32 = aligned_pitch(LUT_W * 4);
    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH_R16F: u32 = aligned_pitch(W * 2);
    const PITCH_R32G32F: u32 = aligned_pitch(W * 8);
    const PITCH_RGBA: u32 = aligned_pitch(W * 4);

    const RES_LUT_UP: u64 = 905_2001;
    const RES_LUT_1DA: u64 = 905_2002;
    const RES_R16F: u64 = 905_2003;
    const RES_R32G32F: u64 = 905_2004;
    const RES_OUT_RTV: u64 = 905_2005;
    const RES_RB_R16F: u64 = 905_2006;
    const RES_RB_R32G32F: u64 = 905_2007;
    const RES_RB_OUT: u64 = 905_2008;

    const PSO_MRT: u64 = 905_2101;
    const PSO_PAL: u64 = 905_2102;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry905_t2_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_mrt_spv, ps_mrt_bindings) = compile_hlsl_stage(
        "entry905_t2_mrt_ps.hlsl",
        FLOAT_MRT_GEN_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_pal_spv, ps_pal_bindings) = compile_hlsl_stage(
        "entry905_t2_pal_ps.hlsl",
        TEX1D_ARRAY_SAMPLE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_pal = find_binding(&ps_pal_bindings, &[1], 0);
    let b_r16 = find_binding(&ps_pal_bindings, &[1], 1);
    let b_r32g32 = find_binding(&ps_pal_bindings, &[1], 2);
    let b_samp = find_binding(&ps_pal_bindings, &[3], 0);

    let mut lut_upload = vec![0u8; (LUT_PITCH * SLICES) as usize];
    for s in 0..SLICES {
        let base = (s * LUT_PITCH) as usize;
        for i in 0..LUT_W {
            let px = palette_texel(s, i);
            let off = base + (i * 4) as usize;
            lut_upload[off..off + 4].copy_from_slice(&px);
        }
    }

    let resources = [
        make_buffer_spec(RES_LUT_UP, lut_upload.len() as u64, true, false),
        D3d12ExecResourceSpec {
            id: RES_LUT_1DA,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 2,
                width: LUT_W,
                height: 1,
                depth_or_array_size: SLICES,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        make_tex2d_spec(RES_R16F, W, H, 1, DXGI_FORMAT_R16_FLOAT, false, true),
        make_tex2d_spec(RES_R32G32F, W, H, 1, DXGI_FORMAT_R32G32_FLOAT, false, true),
        make_tex2d_spec(
            RES_OUT_RTV,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB_R16F, u64::from(PITCH_R16F * H), false, true),
        make_buffer_spec(RES_RB_R32G32F, u64::from(PITCH_R32G32F * H), false, true),
        make_buffer_spec(RES_RB_OUT, u64::from(PITCH_RGBA * H), false, true),
    ];

    let gfx_psos = [
        make_fullscreen_gfx_pso(
            PSO_MRT,
            vs_spv.clone(),
            ps_mrt_spv,
            merge_bindings(&[&vs_bindings, &ps_mrt_bindings]),
            &[DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R32G32_FLOAT],
        ),
        make_fullscreen_gfx_pso(
            PSO_PAL,
            vs_spv,
            ps_pal_spv,
            merge_bindings(&[&vs_bindings, &ps_pal_bindings]),
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
        ),
    ];

    let mut cmds = vec![barrier_cmd(
        RES_LUT_1DA,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )];
    for s in 0..SLICES {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: RES_LUT_1DA,
            dst_mip: 0,
            dst_array_slice: s,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: RES_LUT_UP,
            src_offset: u64::from(s * LUT_PITCH),
            row_pitch: LUT_PITCH,
            width: LUT_W,
            height: 1,
            depth: 1,
        });
    }
    cmds.extend([
        barrier_cmd(
            RES_LUT_1DA,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_R16F,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            RES_R32G32F,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(RES_R16F, 0),
                D3d12ExecRenderTarget::mip(RES_R32G32F, 0),
            ],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MRT,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_R16F,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_R32G32F,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_OUT_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_OUT_RTV, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_PAL,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_pal.spirv_binding,
                    kind: b_pal.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_LUT_1DA,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: SLICES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_r16.spirv_binding,
                    kind: b_r16.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_R16F, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_r32g32.spirv_binding,
                    kind: b_r32g32.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_R32G32F, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_samp.spirv_binding,
                    kind: b_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: clamp_sampler(D3D12_FILTER_MIN_MAG_MIP_POINT),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_R16F,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RES_R32G32F,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RES_OUT_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_R16F,
            dst_offset: 0,
            row_pitch: PITCH_R16F,
            width: W,
            height: H,
            src_tex_id: RES_R16F,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_R32G32F,
            dst_offset: 0,
            row_pitch: PITCH_R32G32F,
            width: W,
            height: H,
            src_tex_id: RES_R32G32F,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_OUT,
            dst_offset: 0,
            row_pitch: PITCH_RGBA,
            width: W,
            height: H,
            src_tex_id: RES_OUT_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let batch = exec
        .execute_batch(
            &resources,
            &[(RES_LUT_UP, lut_upload.as_slice())],
            &[
                (RES_RB_R16F, (PITCH_R16F * H) as usize),
                (RES_RB_R32G32F, (PITCH_R32G32F * H) as usize),
                (RES_RB_OUT, (PITCH_RGBA * H) as usize),
            ],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("entry905 test 2 execute_batch");

    let rb_r16 = find_rb(&batch.readback_buffers, RES_RB_R16F);
    let rb_r32g32 = find_rb(&batch.readback_buffers, RES_RB_R32G32F);
    let rb_out = find_rb(&batch.readback_buffers, RES_RB_OUT);

    let mut max_r16_err = 0.0f32;
    let mut max_r32_err = 0.0f32;
    let mut max_rgb_diff = 0u8;
    let mut rgb_over_1lsb = 0usize;

    for y in 0..H {
        for x in 0..W {
            let qx = x >> 5;
            let qy = y >> 5;
            let slice = qy * 2 + qx;
            let lx = x & 31;
            let ly = y & 31;

            let expected_u = ((lx * 2) as f32 + 0.5) / 64.0;
            let expected_gain = 0.75 + (ly as f32) * (0.25 / 32.0) + (lx as f32) * 0.000125;

            let off16 = (y * PITCH_R16F + x * 2) as usize;
            let got_u = f16_to_f32(u16::from_le_bytes([rb_r16[off16], rb_r16[off16 + 1]]));
            max_r16_err = max_r16_err.max((got_u - expected_u).abs());

            let off32 = (y * PITCH_R32G32F + x * 8) as usize;
            let got_slice = f32::from_le_bytes(rb_r32g32[off32..off32 + 4].try_into().unwrap());
            let got_gain = f32::from_le_bytes(rb_r32g32[off32 + 4..off32 + 8].try_into().unwrap());
            max_r32_err = max_r32_err
                .max((got_slice - slice as f32).abs())
                .max((got_gain - expected_gain).abs());

            let pal = palette_texel(slice, lx * 2);
            let exp_px = [
                ((f32::from(pal[0]) / 255.0 * expected_gain).clamp(0.0, 1.0) * 255.0).round() as u8,
                ((f32::from(pal[1]) / 255.0 * expected_gain).clamp(0.0, 1.0) * 255.0).round() as u8,
                ((f32::from(pal[2]) / 255.0 * expected_gain).clamp(0.0, 1.0) * 255.0).round() as u8,
                255,
            ];
            let got_px = read_rgba8(rb_out, PITCH_RGBA, x, y);
            for ch in 0..4 {
                let d = got_px[ch].abs_diff(exp_px[ch]);
                if d > max_rgb_diff {
                    max_rgb_diff = d;
                }
                if d > 1 {
                    if rgb_over_1lsb < 8 {
                        eprintln!(
                            "[entry905 test 2 mismatch] ({x},{y}) slice={slice} got={got_px:?} expected={exp_px:?}"
                        );
                    }
                    rgb_over_1lsb += 1;
                }
            }
        }
    }

    let q0 = read_rgba8(rb_out, PITCH_RGBA, 24, 16);
    let q1 = read_rgba8(rb_out, PITCH_RGBA, 56, 16);
    let q2 = read_rgba8(rb_out, PITCH_RGBA, 24, 48);
    let q3 = read_rgba8(rb_out, PITCH_RGBA, 56, 48);
    eprintln!(
        "[entry905 test 2] adapter=`{}` max_r16_err={max_r16_err:.6} max_r32_err={max_r32_err:.8} max_rgb_diff={max_rgb_diff} q0={q0:?} q1={q1:?} q2={q2:?} q3={q3:?}",
        caps.device_name,
    );

    assert!(
        max_r16_err <= 1e-3,
        "R16_FLOAT precision error too high: {max_r16_err}"
    );
    assert!(
        max_r32_err <= 1e-6,
        "R32G32_FLOAT precision error too high: {max_r32_err}"
    );
    assert_eq!(
        rgb_over_1lsb, 0,
        "Texture1DArray 4-quadrant parity exceeded 1 LSB (max_diff={max_rgb_diff})"
    );
    // Explicit 4-slice isolation checks.
    assert!(
        q0[0] > q0[1] + 100 && q0[0] > q0[2] + 100,
        "Q0 slice 0 must be red-dominant: {q0:?}"
    );
    assert!(
        q1[1] > q1[0] + 100 && q1[1] > q1[2] + 100,
        "Q1 slice 1 must be green-dominant: {q1:?}"
    );
    assert!(
        q2[2] > q2[0] + 100 && q2[2] > q2[1] + 100,
        "Q2 slice 2 must be blue-dominant: {q2:?}"
    );
    assert!(
        q3[0] > 100 && q3[1] > 100 && q3[2] > 60,
        "Q3 slice 3 must match distinct multi-channel ramp: {q3:?}"
    );

    let all_ids = [
        RES_LUT_UP,
        RES_LUT_1DA,
        RES_R16F,
        RES_R32G32F,
        RES_OUT_RTV,
        RES_RB_R16F,
        RES_RB_R32G32F,
        RES_RB_OUT,
    ];
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: COPY -> DIRECT Timeline + 4x MSAA Edge Resolve + Sub-Rect Crop
// ============================================================================

const MSAA_DIAG_VS_HLSL: &str = r#"
cbuffer DrawParams : register(b0) {
    float4 gFgColor;
    float4 gScaleOffset;
};

struct VsIn {
    float2 pos : POSITION;
};

struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

VsOut main(VsIn input) {
    VsOut o;
    float2 p = input.pos * gScaleOffset.xy + gScaleOffset.zw;
    o.pos = float4(p, 0.0, 1.0);
    o.col = gFgColor;
    return o;
}
"#;

const MSAA_DIAG_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

#[test]
fn entry905_copy_direct_timeline_msaa4x_resolve_crop_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "copy_direct_timeline_msaa4x_resolve_crop";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const CROP_X: u32 = 16;
    const CROP_Y: u32 = 20;
    const CROP_W: u32 = 32;
    const CROP_H: u32 = 24;
    const FULL_PITCH: u32 = aligned_pitch(W * 4);
    const CROP_PITCH: u32 = aligned_pitch(CROP_W * 4);

    const FENCE_ID: u64 = 905_3901;
    const RES_STAGE_UP: u64 = 905_3001;
    const RES_VB: u64 = 905_3002;
    const RES_CB: u64 = 905_3003;
    const RES_MSAA_RTV: u64 = 905_3004;
    const RES_RESOLVED: u64 = 905_3005;
    const RES_CROP: u64 = 905_3006;
    const RES_RB_FULL: u64 = 905_3007;
    const RES_RB_CROP: u64 = 905_3008;

    const PSO_MSAA4: u64 = 905_3101;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry905_t3_msaa_vs.hlsl",
        MSAA_DIAG_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry905_t3_msaa_ps.hlsl",
        MSAA_DIAG_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_vs_cb = find_binding(&vs_bindings, &[0], 0);

    // Tilted diagonal foreground strip (2 triangles, 6 vertices) cutting across the center and
    // through the [16..48, 20..44] crop region at a non-axis-aligned angle (~27 deg) so 4x MSAA
    // produces rich partial-coverage antialiased edges.
    let verts: [[f32; 2]; 6] = [
        [-0.85, -0.55],
        [0.85, 0.30],
        [0.55, 0.75],
        [-0.85, -0.55],
        [0.55, 0.75],
        [-0.95, -0.10],
    ];
    let mut stage_bytes = Vec::with_capacity(512);
    for v in &verts {
        stage_bytes.extend_from_slice(&v[0].to_le_bytes());
        stage_bytes.extend_from_slice(&v[1].to_le_bytes());
    }
    stage_bytes.resize(256, 0);
    // Offset 256: CBV data (fg color = bright orange-red, scale=(1,1), offset=(0,0)).
    let fg_color = [0.95f32, 0.25, 0.15, 1.0];
    let scale_offset = [1.0f32, 1.0, 0.0, 0.0];
    for f in fg_color.iter().chain(scale_offset.iter()) {
        stage_bytes.extend_from_slice(&f.to_le_bytes());
    }
    stage_bytes.resize(512, 0);

    let resources = [
        make_buffer_spec(RES_STAGE_UP, 512, true, false),
        make_buffer_spec(RES_VB, 256, false, false),
        make_buffer_spec(RES_CB, 256, false, false),
        D3d12ExecResourceSpec {
            id: RES_MSAA_RTV,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: W,
                height: H,
                mip_levels: 1,
                sample_count: 4,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        make_tex2d_spec(
            RES_RESOLVED,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            RES_CROP,
            CROP_W,
            CROP_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(RES_RB_FULL, u64::from(FULL_PITCH * H), false, true),
        make_buffer_spec(RES_RB_CROP, u64::from(CROP_PITCH * CROP_H), false, true),
    ];

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pso_msaa4 = D3d12ExecGraphicsPsoSpec {
        id: PSO_MSAA4,
        vs_spirv: vs_spv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spv),
        bindings: merge_bindings(&[&vs_bindings, &ps_bindings]),
        vs_inputs: vec![("POSITION".to_owned(), 0, 0)],
        input_elements: vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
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
        sample_count: 4,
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
    };

    exec.create_fence(FENCE_ID, 0).expect("create_fence");

    // Stage 1: COPY queue uploads vertex + constant data and signals timeline fence = 1.
    let copy_cmds = vec![
        barrier_cmd(
            RES_VB,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            RES_CB,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_VB,
            dst_offset: 0,
            src_id: RES_STAGE_UP,
            src_offset: 0,
            num_bytes: (verts.len() * 8) as u64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_CB,
            dst_offset: 0,
            src_id: RES_STAGE_UP,
            src_offset: 256,
            num_bytes: 32,
        },
        barrier_cmd(
            RES_VB,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COMMON,
        ),
        barrier_cmd(
            RES_CB,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COMMON,
        ),
    ];

    let s1 = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            &resources,
            &[(RES_STAGE_UP, stage_bytes.as_slice())],
            &[],
            &[pso_msaa4],
            &[],
            &copy_cmds,
            &[],
            &[(FENCE_ID, 1)],
            false,
            None,
        )
        .expect("entry905 test 3 stage 1 copy");

    // Stage 2: DIRECT queue waits on fence = 1, renders into 4x MSAA RTV, resolves to 1x,
    // crops a 32x24 sub-rectangle into RES_CROP, and signals fence = 2.
    let direct_cmds = vec![
        barrier_cmd(
            RES_VB,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            RES_CB,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            RES_MSAA_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_MSAA_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.10, 0.20, 0.80, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_MSAA_RTV, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB, 0, 8)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MSAA4,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_vs_cb.spirv_binding,
                kind: b_vs_cb.kind,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: RES_CB,
                    offset: 0,
                    size: 256,
                },
            }],
            vertex_count: verts.len() as u32,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_MSAA_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
        ),
        barrier_cmd(
            RES_RESOLVED,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
        ),
        D3d12ExecCommand::ResolveSubresource {
            dst_id: RES_RESOLVED,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: RES_MSAA_RTV,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        barrier_cmd(
            RES_RESOLVED,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RES_CROP,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: RES_CROP,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0, 0],
            src_id: RES_RESOLVED,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [CROP_X, CROP_Y, 0],
            extent: [CROP_W, CROP_H, 1],
        },
        barrier_cmd(
            RES_CROP,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_FULL,
            dst_offset: 0,
            row_pitch: FULL_PITCH,
            width: W,
            height: H,
            src_tex_id: RES_RESOLVED,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_CROP,
            dst_offset: 0,
            row_pitch: CROP_PITCH,
            width: CROP_W,
            height: CROP_H,
            src_tex_id: RES_CROP,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let s2 = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[
                (RES_RB_FULL, (FULL_PITCH * H) as usize),
                (RES_RB_CROP, (CROP_PITCH * CROP_H) as usize),
            ],
            &[],
            &[],
            &direct_cmds,
            &[(FENCE_ID, 1)],
            &[(FENCE_ID, 2)],
            true,
            None,
        )
        .expect("entry905 test 3 stage 2 direct");

    let completed = exec
        .fence_completed_value(FENCE_ID)
        .expect("fence_completed_value");
    assert!(
        completed >= 2,
        "COPY -> DIRECT timeline fence must reach >= 2, got {completed}"
    );

    let full_rb = find_rb(&s2.readback_buffers, RES_RB_FULL);
    let crop_rb = find_rb(&s2.readback_buffers, RES_RB_CROP);

    let bg_ref = [26u8, 51, 204, 255];
    let fg_ref = [242u8, 64, 38, 255];
    let is_near = |a: [u8; 4], b: [u8; 4]| {
        a[0].abs_diff(b[0]) <= 2 && a[1].abs_diff(b[1]) <= 2 && a[2].abs_diff(b[2]) <= 2
    };
    let is_aa_edge = |p: [u8; 4]| {
        p[0] > bg_ref[0] + 15
            && p[0] < fg_ref[0] - 15
            && p[2] > fg_ref[2] + 15
            && p[2] < bg_ref[2] - 15
    };

    let mut full_bg = 0usize;
    let mut full_fg = 0usize;
    let mut full_edge = 0usize;
    for y in 0..H {
        for x in 0..W {
            let p = read_rgba8(full_rb, FULL_PITCH, x, y);
            if is_near(p, bg_ref) {
                full_bg += 1;
            } else if is_near(p, fg_ref) {
                full_fg += 1;
            } else if is_aa_edge(p) {
                full_edge += 1;
            }
        }
    }

    let mut crop_mismatches = 0usize;
    let mut crop_bg = 0usize;
    let mut crop_fg = 0usize;
    let mut crop_edge = 0usize;
    for cy in 0..CROP_H {
        for cx in 0..CROP_W {
            let got_crop = read_rgba8(crop_rb, CROP_PITCH, cx, cy);
            let got_full = read_rgba8(full_rb, FULL_PITCH, CROP_X + cx, CROP_Y + cy);
            if got_crop != got_full {
                if crop_mismatches < 8 {
                    eprintln!(
                        "[entry905 test 3 crop mismatch] crop=({cx},{cy}) got={got_crop:?} expected={got_full:?}"
                    );
                }
                crop_mismatches += 1;
            }
            if is_near(got_crop, bg_ref) {
                crop_bg += 1;
            } else if is_near(got_crop, fg_ref) {
                crop_fg += 1;
            } else if is_aa_edge(got_crop) {
                crop_edge += 1;
            }
        }
    }

    eprintln!(
        "[entry905 test 3] adapter=`{}` slots=({},{}) fence={completed} full=(bg:{full_bg},fg:{full_fg},aa_edge:{full_edge}) crop=(bg:{crop_bg},fg:{crop_fg},aa_edge:{crop_edge}) crop_mismatches={crop_mismatches}",
        caps.device_name, s1.submitted_queue_slot, s2.submitted_queue_slot,
    );

    assert!(full_bg >= 100, "expected >= 100 bg pixels, got {full_bg}");
    assert!(full_fg >= 100, "expected >= 100 fg pixels, got {full_fg}");
    assert!(
        full_edge >= 16,
        "expected >= 16 4x MSAA antialiased edge pixels strictly between bg and fg, got {full_edge}"
    );
    assert_eq!(
        crop_mismatches, 0,
        "CopyTextureToTextureRegion crop must match resolved target bit-for-bit"
    );
    assert!(
        crop_bg > 0 && crop_fg > 0 && crop_edge >= 4,
        "cropped 32x24 region must contain bg, fg, and antialiased edge pixels: bg={crop_bg} fg={crop_fg} edge={crop_edge}"
    );

    let all_ids = [
        RES_STAGE_UP,
        RES_VB,
        RES_CB,
        RES_MSAA_RTV,
        RES_RESOLVED,
        RES_CROP,
        RES_RB_FULL,
        RES_RB_CROP,
    ];
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Shared VB/IB/Instance Buffer with Non-Zero BaseVertex / StartIndex /
//         StartInstance Offsets + SV_VertexID / SV_InstanceID Verification
// ============================================================================

const OFFSET_INST_VS_HLSL: &str = r#"
struct VsIn {
    float2 pos      : POSITION;
    float4 inst_col : COLOR0;
    uint   vid      : SV_VertexID;
    uint   iid      : SV_InstanceID;
};

struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 0.0, 1.0);
    // D3D12 semantics on Vulkan:
    // - SV_VertexID for DrawIndexedInstanced equals the index-buffer value (0..=3),
    //   NOT index + BaseVertexLocation.
    // - SV_InstanceID equals 0..instance_count (here 0), NOT StartInstanceLocation.
    // If either offset leaks into SV_VertexID or SV_InstanceID, paint poison magenta.
    bool valid_sysvals = (input.vid <= 3u) && (input.iid == 0u);
    o.col = valid_sysvals ? input.inst_col : float4(1.0, 0.0, 1.0, 1.0);
    return o;
}
"#;

const OFFSET_INST_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

fn push_quad_verts(vb: &mut Vec<[f32; 2]>, x0: f32, y0: f32, x1: f32, y1: f32) {
    vb.push([x0, y0]);
    vb.push([x1, y0]);
    vb.push([x1, y1]);
    vb.push([x0, y1]);
}

#[test]
fn entry905_shared_vb_ib_inst_nonzero_offsets_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "shared_vb_ib_inst_nonzero_offsets";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    const RES_VB_UP: u64 = 905_4001;
    const RES_IB_UP: u64 = 905_4002;
    const RES_INST_UP: u64 = 905_4003;
    const RES_RTV: u64 = 905_4004;
    const RES_RB: u64 = 905_4005;

    const PSO_GFX: u64 = 905_4101;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry905_t4_offsets_vs.hlsl",
        OFFSET_INST_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry905_t4_offsets_ps.hlsl",
        OFFSET_INST_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    // Pack 4 distinct quadrant meshes into ONE shared VB with decoy vertices in front and between
    // them so all 4 BaseVertexLocation values are strictly non-zero and non-uniform.
    let mut vb_verts: Vec<[f32; 2]> = Vec::new();
    // 3 decoy vertices at indices 0..3 (off-screen/poison).
    vb_verts.extend_from_slice(&[[-2.0, -2.0], [-2.0, -2.0], [-2.0, -2.0]]);
    let base_v0 = vb_verts.len() as i32; // 3: Top-Left quadrant (NDC y in [0.125, 0.875])
    push_quad_verts(&mut vb_verts, -0.875, 0.125, -0.125, 0.875);

    vb_verts.extend_from_slice(&[[-2.0, -2.0], [-2.0, -2.0]]);
    let base_v1 = vb_verts.len() as i32; // 9: Top-Right quadrant
    push_quad_verts(&mut vb_verts, 0.125, 0.125, 0.875, 0.875);

    vb_verts.extend_from_slice(&[[-2.0, -2.0], [-2.0, -2.0], [-2.0, -2.0]]);
    let base_v2 = vb_verts.len() as i32; // 16: Bottom-Left quadrant (NDC y in [-0.875, -0.125])
    push_quad_verts(&mut vb_verts, -0.875, -0.875, -0.125, -0.125);

    vb_verts.push([-2.0, -2.0]);
    let base_v3 = vb_verts.len() as i32; // 21: Bottom-Right quadrant
    push_quad_verts(&mut vb_verts, 0.125, -0.875, 0.875, -0.125);

    let mut vb_bytes = Vec::with_capacity(vb_verts.len() * 8);
    for v in &vb_verts {
        vb_bytes.extend_from_slice(&v[0].to_le_bytes());
        vb_bytes.extend_from_slice(&v[1].to_le_bytes());
    }
    vb_bytes.resize(vb_bytes.len().max(256), 0);

    // Pack 4 index runs into ONE shared IB with decoy index prefixes so all 4 StartIndexLocation
    // values are strictly non-zero.
    let mut ib_indices: Vec<u32> = Vec::new();
    ib_indices.extend_from_slice(&[0, 0, 0, 0]);
    let start_i0 = ib_indices.len() as u32; // 4
    ib_indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);

    ib_indices.extend_from_slice(&[0, 0, 0]);
    let start_i1 = ib_indices.len() as u32; // 13
    ib_indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);

    ib_indices.extend_from_slice(&[0, 0, 0]);
    let start_i2 = ib_indices.len() as u32; // 22
    ib_indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);

    ib_indices.extend_from_slice(&[0, 0, 0, 0, 0]);
    let start_i3 = ib_indices.len() as u32; // 33
    ib_indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);

    let mut ib_bytes = Vec::with_capacity(ib_indices.len() * 4);
    for idx in &ib_indices {
        ib_bytes.extend_from_slice(&idx.to_le_bytes());
    }
    ib_bytes.resize(ib_bytes.len().max(256), 0);

    // Pack 1 poison record at slot 0 + 4 distinct instance color records at slots 1..=4 so all 4
    // StartInstanceLocation values are strictly non-zero.
    let inst_colors: [[f32; 4]; 5] = [
        [1.0, 0.0, 1.0, 1.0],    // slot 0: poison magenta (must never be read)
        [0.92, 0.20, 0.16, 1.0], // slot 1: Q0 Top-Left red
        [0.16, 0.86, 0.28, 1.0], // slot 2: Q1 Top-Right green
        [0.18, 0.36, 0.94, 1.0], // slot 3: Q2 Bottom-Left blue
        [0.95, 0.82, 0.14, 1.0], // slot 4: Q3 Bottom-Right gold
    ];
    let mut inst_bytes = Vec::with_capacity(inst_colors.len() * 16);
    for c in &inst_colors {
        for f in c {
            inst_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    inst_bytes.resize(inst_bytes.len().max(256), 0);

    let resources = [
        make_buffer_spec(RES_VB_UP, vb_bytes.len() as u64, true, false),
        make_buffer_spec(RES_IB_UP, ib_bytes.len() as u64, true, false),
        make_buffer_spec(RES_INST_UP, inst_bytes.len() as u64, true, false),
        make_tex2d_spec(RES_RTV, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RES_RB, RB_BYTES as u64, false, true),
    ];

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let gfx_pso = D3d12ExecGraphicsPsoSpec {
        id: PSO_GFX,
        vs_spirv: vs_spv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spv),
        bindings: merge_bindings(&[&vs_bindings, &ps_bindings]),
        vs_inputs: vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)],
        input_elements: vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 1,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: 1,
            },
        ],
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
    };

    let cmds = vec![
        barrier_cmd(
            RES_VB_UP,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            RES_INST_UP,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            RES_IB_UP,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_INDEX_BUFFER,
        ),
        barrier_cmd(
            RES_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.05, 0.05, 0.08, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RTV, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB_UP, 0, 8), (RES_INST_UP, 0, 16)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((RES_IB_UP, 0, DXGI_FORMAT_R32_UINT))),
        // 4 indexed instanced draws with strictly non-zero BaseVertex, StartIndex, StartInstance.
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: start_i0,
            vertex_offset: base_v0,
            first_instance: 1,
        },
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: start_i1,
            vertex_offset: base_v1,
            first_instance: 2,
        },
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: start_i2,
            vertex_offset: base_v2,
            first_instance: 3,
        },
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: start_i3,
            vertex_offset: base_v3,
            first_instance: 4,
        },
        barrier_cmd(
            RES_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RES_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (RES_VB_UP, vb_bytes.as_slice()),
                (RES_IB_UP, ib_bytes.as_slice()),
                (RES_INST_UP, inst_bytes.as_slice()),
            ],
            &[(RES_RB, RB_BYTES)],
            &[gfx_pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry905 test 4 execute_batch");

    let rb = find_rb(&batch.readback_buffers, RES_RB);

    let to_u8 = |c: [f32; 4]| -> [u8; 4] {
        [
            (c[0] * 255.0).round() as u8,
            (c[1] * 255.0).round() as u8,
            (c[2] * 255.0).round() as u8,
            255,
        ]
    };
    let bg_u8 = to_u8([0.05, 0.05, 0.08, 1.0]);
    let q0_u8 = to_u8(inst_colors[1]);
    let q1_u8 = to_u8(inst_colors[2]);
    let q2_u8 = to_u8(inst_colors[3]);
    let q3_u8 = to_u8(inst_colors[4]);

    let mut mismatches = 0usize;
    for y in 0..H {
        for x in 0..W {
            let in_left = (4..28).contains(&x);
            let in_right = (36..60).contains(&x);
            let in_top = (4..28).contains(&y);
            let in_bot = (36..60).contains(&y);
            let expected = if in_left && in_top {
                q0_u8
            } else if in_right && in_top {
                q1_u8
            } else if in_left && in_bot {
                q2_u8
            } else if in_right && in_bot {
                q3_u8
            } else {
                bg_u8
            };
            let got = read_rgba8(rb, PITCH, x, y);
            let diff = got[0]
                .abs_diff(expected[0])
                .max(got[1].abs_diff(expected[1]))
                .max(got[2].abs_diff(expected[2]));
            if diff > 1 {
                if mismatches < 12 {
                    eprintln!(
                        "[entry905 test 4 mismatch] ({x},{y}) got={got:?} expected={expected:?}"
                    );
                }
                mismatches += 1;
            }
        }
    }

    let c_tl = read_rgba8(rb, PITCH, 16, 16);
    let c_tr = read_rgba8(rb, PITCH, 48, 16);
    let c_bl = read_rgba8(rb, PITCH, 16, 48);
    let c_br = read_rgba8(rb, PITCH, 48, 48);
    let c_mid = read_rgba8(rb, PITCH, 32, 32);
    eprintln!(
        "[entry905 test 4] adapter=`{}` offsets=bv({base_v0},{base_v1},{base_v2},{base_v3}) si({start_i0},{start_i1},{start_i2},{start_i3}) inst(1,2,3,4) tl={c_tl:?} tr={c_tr:?} bl={c_bl:?} br={c_br:?} mid={c_mid:?} mismatches={mismatches}",
        caps.device_name,
    );
    assert_eq!(
        mismatches, 0,
        "shared VB/IB/instance non-zero offset draws had {mismatches} pixel mismatches"
    );

    let all_ids = [RES_VB_UP, RES_IB_UP, RES_INST_UP, RES_RTV, RES_RB];
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
