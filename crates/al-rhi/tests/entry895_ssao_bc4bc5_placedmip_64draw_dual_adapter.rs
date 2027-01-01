//! Entry #895: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Compute SSAO Hemispherical Depth-Buffer Occlusion Pass (`entry895_compute_ssao_depth_occlusion_dual_adapter`):**
//!    - Renders a recessed box cavity (raised surrounding walls at `z=0.35`, recessed cavity floor
//!      at `z=0.85`, open outer plane at `z=0.35`) into a `64x64` `R32_TYPELESS` (`D32_FLOAT` DSV)
//!      depth buffer using a depth-only graphics PSO.
//!    - Transitions `DEPTH_WRITE` -> `NON_PIXEL_SHADER_RESOURCE`, binds the depth buffer as an
//!      `R32_FLOAT` `Texture2D<float>` SRV, and runs an 8-tap `cs_6_0` hemispherical SSAO shader
//!      reconstructing view-space positions and testing depth occlusion against neighboring taps.
//!    - Verifies exact darkened corner crevices vs mid-occluded cavity edges vs bright open planes
//!      across all `4096/4096` pixels within `<= 1 LSB` against CPU SSAO reference + zero-leak teardown.
//!
//! 2. **`BC4_UNORM` & `BC5_UNORM` Block-Compressed Normal-Map Sampling Parity (`entry895_bc4_bc5_normal_map_sampling_parity_dual_adapter`):**
//!    - Encodes deterministic `16x16` `BC4_UNORM` (single-channel height/AO covering both 8-entry
//!      `a0 > a1` and 6-entry + `0/1` `a0 <= a1` interpolation modes) and `BC5_UNORM` (2-channel
//!      tangent-space normal map) textures in pure Rust.
//!    - Uploads both via 256-byte row-pitch `CopyBufferToTexture`, reconstructs
//!      `normal.z = sqrt(saturate(1 - nx^2 - ny^2))` and directional dot-product lighting scaled by
//!      BC4 AO in a `ps_6_0` pixel shader, and verifies all `256/256` pixels (`1024/1024` channels)
//!      within `<= 1 LSB` against a pure-Rust CPU BC4/BC5 decoder reference + zero-leak teardown.
//!
//! 3. **Placed Multi-Mip Texture (`64x64`, 4 Mips) on Explicit D3D12 Heap + Per-Mip Upload & `SampleLevel` (`entry895_placed_multimip_texture_heap_samplelevel_dual_adapter`):**
//!    - Allocates a 2 MiB `D3D12_HEAP_TYPE_DEFAULT` heap via `create_heap`, creates a 4-mip placed
//!      `64x64` `R8G8B8A8_UNORM` texture at a 64 KiB aligned offset (`65536`), uploads distinct
//!      solid colors to mips `0..=3` via per-mip `CopyBufferToTexture`, and samples all 4 mips via
//!      `SampleLevel` into 4 quadrants of a `64x64` RTV.
//!    - Verifies exact `4096/4096` (`0 LSB`) pixel parity + clean placed-resource and heap teardown.
//!
//! 4. **64-Draw Dynamic Root-CBV Offset Tile Grid (`8x8` Tiles in One Command List) (`entry895_64draw_dynamic_root_cbv_offset_grid_dual_adapter`):**
//!    - Renders an `8x8` grid of 64 uniquely colored `8x8`-pixel tiles in a single render pass by
//!      advancing 256-byte aligned `UniformBuffer` CBV offsets (`0..64 * 256`) across all 64 draws
//!      in one command list.
//!    - Verifies all `64/64` tiles (`4096/4096` pixels) match exact expected RGBA colors (`0 LSB`)
//!      with zero descriptor-pool exhaustion and zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecHeapSpec, D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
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
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_BC4_UNORM: u32 = 80;
const DXGI_FORMAT_BC5_UNORM: u32 = 83;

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

const D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA: u32 = 0;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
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
    let dir = std::env::temp_dir().join(format!("al_entry895_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor_in_dir(label: &str, cache_dir: &Path) -> Option<(D3d12VkExecutor, AdapterCaps)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry895 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry895] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry895 skip] {label}: executor init failed ({e:?})");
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

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 15.0,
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

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
    dsv_format: u32,
    depth_enable: bool,
    depth_write: bool,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    let num_rts = if rtv_format != 0 {
        rtv_formats[0] = rtv_format;
        1
    } else {
        0
    };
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

fn cleanup_and_check_leaks(
    exec: &mut D3d12VkExecutor,
    resource_ids: &[u64],
    heap_ids: &[u64],
    label: &str,
) {
    for &id in resource_ids {
        exec.destroy_resource(id);
    }
    for &hid in heap_ids {
        exec.destroy_heap(hid);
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
        "[entry895 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        mat_res.len(),
        mat_heaps.len(),
    );
    assert_eq!(ring.active_slab_count, 0, "{label}: leaked active slabs");
    assert_eq!(ring.resident_slab_bytes, 0, "{label}: leaked slab bytes");
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: leaked pending resources"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: leaked pending slabs"
    );
    assert_eq!(tracked, 0, "{label}: leaked tracked bytes");
    assert_eq!(recycled, (0, 0), "{label}: leaked recycled slabs");
    assert!(mat_res.is_empty(), "{label}: leaked materialized resources");
    assert!(mat_heaps.is_empty(), "{label}: leaked materialized heaps");
}

// =============================================================================
// Test 1: Compute SSAO Hemispherical Depth-Buffer Occlusion Pass
// =============================================================================

fn push_pixel_aligned_quad(
    verts: &mut Vec<[f32; 3]>,
    x0_px: u32,
    y0_px: u32,
    x1_px: u32,
    y1_px: u32,
    z: f32,
    dim: f32,
) {
    let x0 = (x0_px as f32 / dim) * 2.0 - 1.0;
    let x1 = (x1_px as f32 / dim) * 2.0 - 1.0;
    let y0 = 1.0 - (y0_px as f32 / dim) * 2.0;
    let y1 = 1.0 - (y1_px as f32 / dim) * 2.0;
    verts.push([x0, y0, z]);
    verts.push([x1, y0, z]);
    verts.push([x1, y1, z]);
    verts.push([x0, y0, z]);
    verts.push([x1, y1, z]);
    verts.push([x0, y1, z]);
}

fn cpu_reconstruct_view_pos(x: i32, y: i32, depth: f32) -> [f32; 3] {
    let near = 0.5_f32;
    let far = 20.0_f32;
    let vz = (near * far) / (far - depth * (far - near));
    let ndc_x = ((x as f32 + 0.5) / 64.0) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((y as f32 + 0.5) / 64.0) * 2.0;
    [ndc_x * vz, ndc_y * vz, vz]
}

#[test]
fn entry895_compute_ssao_depth_occlusion_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "ssao_depth_occlusion";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const DIM: u32 = 64;
    const Z_FLOOR: f32 = 0.85;
    const Z_WALL: f32 = 0.35;

    const DEPTH_VS_HLSL: &str = r#"
struct VSIn {
    float3 pos : POSITION;
};
float4 VSMain(VSIn input) : SV_Position {
    return float4(input.pos, 1.0);
}
"#;

    const SSAO_CS_HLSL: &str = r#"
Texture2D<float> g_depth : register(t0);
RWTexture2D<unorm float4> g_ao_out : register(u0);

float3 reconstruct_view_pos(int2 p, float d) {
    float near_z = 0.5;
    float far_z = 20.0;
    float vz = (near_z * far_z) / (far_z - d * (far_z - near_z));
    float ndc_x = ((float(p.x) + 0.5) / 64.0) * 2.0 - 1.0;
    float ndc_y = 1.0 - ((float(p.y) + 0.5) / 64.0) * 2.0;
    return float3(ndc_x * vz, ndc_y * vz, vz);
}

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64u || tid.y >= 64u) {
        return;
    }
    int2 c = int2(tid.xy);
    float dc = g_depth.Load(int3(c, 0));
    float3 pos_c = reconstruct_view_pos(c, dc);

    static const int2 kOffsets[8] = {
        int2(-4,  0), int2( 4,  0), int2( 0, -4), int2( 0,  4),
        int2(-3, -3), int2( 3, -3), int2(-3,  3), int2( 3,  3)
    };

    float occ = 0.0;
    [unroll]
    for (int i = 0; i < 8; ++i) {
        int2 s = clamp(c + kOffsets[i], int2(0, 0), int2(63, 63));
        float ds = g_depth.Load(int3(s, 0));
        float3 pos_s = reconstruct_view_pos(s, ds);
        float dz = pos_c.z - pos_s.z;
        if (dz > 0.05 && dz < 4.0) {
            float range_w = saturate(1.0 - (dz - 0.05) / 3.95);
            occ += range_w;
        }
    }

    float ao = saturate(1.0 - occ / 8.0);
    g_ao_out[tid.xy] = float4(ao, ao, ao, 1.0);
}
"#;

    let (vs_spirv, vs_bindings) = compile_hlsl_stage(
        "entry895_depth_vs.hlsl",
        DEPTH_VS_HLSL,
        "VSMain",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (cs_spirv, cs_bindings) = compile_hlsl_stage(
        "entry895_ssao_cs.hlsl",
        SSAO_CS_HLSL,
        "CSMain",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );

    let b_depth = find_binding(&cs_bindings, &[1], 0);
    let b_ao = find_binding(&cs_bindings, &[10], 0);

    let pso_depth = make_gfx_pso(
        895_1001,
        vs_spirv,
        None,
        vs_bindings,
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
        0,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
    );
    let pso_ssao = D3d12ExecComputePsoSpec {
        id: 895_1002,
        cs_spirv,
        bindings: cs_bindings,
    };

    // Scene geometry: recessed [16, 48) x [16, 48) box cavity at Z_FLOOR=0.85 surrounded
    // by raised walls / outer plane at Z_WALL=0.35 on the 4 surrounding strips.
    let mut verts: Vec<[f32; 3]> = Vec::new();
    // Cavity floor covering full viewport at Z_FLOOR
    push_pixel_aligned_quad(&mut verts, 0, 0, DIM, DIM, Z_FLOOR, DIM as f32);
    // Raised top strip [0..64, 0..16)
    push_pixel_aligned_quad(&mut verts, 0, 0, DIM, 16, Z_WALL, DIM as f32);
    // Raised bottom strip [0..64, 48..64)
    push_pixel_aligned_quad(&mut verts, 0, 48, DIM, DIM, Z_WALL, DIM as f32);
    // Raised left strip [0..16, 16..48)
    push_pixel_aligned_quad(&mut verts, 0, 16, 16, 48, Z_WALL, DIM as f32);
    // Raised right strip [48..64, 16..48)
    push_pixel_aligned_quad(&mut verts, 48, 16, DIM, 48, Z_WALL, DIM as f32);

    let mut vb_bytes = Vec::with_capacity(verts.len() * 12);
    for v in &verts {
        for f in v {
            vb_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }

    // CPU depth map & SSAO reference
    let mut cpu_depth = vec![Z_FLOOR; (DIM * DIM) as usize];
    for y in 0..DIM {
        for x in 0..DIM {
            if !(16..48).contains(&x) || !(16..48).contains(&y) {
                cpu_depth[(y * DIM + x) as usize] = Z_WALL;
            }
        }
    }
    const OFFSETS: [(i32, i32); 8] = [
        (-4, 0),
        (4, 0),
        (0, -4),
        (0, 4),
        (-3, -3),
        (3, -3),
        (-3, 3),
        (3, 3),
    ];
    let mut cpu_ao = vec![0u8; (DIM * DIM) as usize];
    for y in 0..DIM as i32 {
        for x in 0..DIM as i32 {
            let dc = cpu_depth[(y as u32 * DIM + x as u32) as usize];
            let pos_c = cpu_reconstruct_view_pos(x, y, dc);
            let mut occ = 0.0_f32;
            for &(ox, oy) in &OFFSETS {
                let sx = (x + ox).clamp(0, 63);
                let sy = (y + oy).clamp(0, 63);
                let ds = cpu_depth[(sy as u32 * DIM + sx as u32) as usize];
                let pos_s = cpu_reconstruct_view_pos(sx, sy, ds);
                let dz = pos_c[2] - pos_s[2];
                if dz > 0.05 && dz < 4.0 {
                    let range_w = (1.0 - (dz - 0.05) / 3.95).clamp(0.0, 1.0);
                    occ += range_w;
                }
            }
            let ao = (1.0 - occ / 8.0).clamp(0.0, 1.0);
            cpu_ao[(y as u32 * DIM + x as u32) as usize] = (ao * 255.0).round() as u8;
        }
    }

    let id_vb_up = 895_1101;
    let id_vb = 895_1102;
    let id_depth = 895_1103;
    let id_ao = 895_1104;
    let id_rb = 895_1105;

    let pitch = aligned_pitch(DIM * 4);
    let rb_bytes = u64::from(pitch) * u64::from(DIM);

    let specs = vec![
        make_buffer_spec(id_vb_up, vb_bytes.len() as u64, true, false),
        make_buffer_spec(id_vb, vb_bytes.len() as u64, false, false),
        make_tex2d_spec(id_depth, DIM, DIM, 1, DXGI_FORMAT_R32_TYPELESS, true, false),
        make_tex2d_spec(id_ao, DIM, DIM, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
        make_buffer_spec(id_rb, rb_bytes, false, true),
    ];

    let cmds = vec![
        barrier_cmd(
            id_vb,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_vb,
            dst_offset: 0,
            src_id: id_vb_up,
            src_offset: 0,
            num_bytes: vb_bytes.len() as u64,
        },
        barrier_cmd(
            id_vb,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            id_depth,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearDsv {
            resource_id: id_depth,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget::mip(id_depth, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, DIM as f32, DIM as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, DIM as i32, DIM as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(id_vb, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_depth.id,
            bindings: Vec::new(),
            vertex_count: verts.len() as u32,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            id_depth,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            id_ao,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: pso_ssao.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_depth.spirv_binding,
                    kind: b_depth.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_depth,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ao.spirv_binding,
                    kind: b_ao.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: id_ao,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    },
                },
            ],
            x: DIM / 8,
            y: DIM / 8,
            z: 1,
        },
        barrier_cmd(
            id_ao,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb,
            dst_offset: 0,
            row_pitch: pitch,
            width: DIM,
            height: DIM,
            src_tex_id: id_ao,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let report = exec
        .execute_batch(
            &specs,
            &[(id_vb_up, vb_bytes.as_slice())],
            &[(id_rb, rb_bytes as usize)],
            &[pso_depth],
            &[pso_ssao],
            &cmds,
            None,
        )
        .expect("SSAO execute_batch failed");

    let rb = find_rb(&report.readback_buffers, id_rb);
    let mut max_err = 0u8;
    let mut matched = 0usize;
    for y in 0..DIM {
        for x in 0..DIM {
            let px = read_rgba8(rb, pitch, x, y);
            let exp = cpu_ao[(y * DIM + x) as usize];
            let err_r = px[0].abs_diff(exp);
            let err_g = px[1].abs_diff(exp);
            let err_b = px[2].abs_diff(exp);
            let err_a = px[3].abs_diff(255);
            let err = err_r.max(err_g).max(err_b).max(err_a);
            max_err = max_err.max(err);
            assert!(
                err <= 1,
                "SSAO mismatch at ({x},{y}): gpu={px:?} expected=[{exp},{exp},{exp},255] err={err}"
            );
            matched += 1;
        }
    }

    let corner_ao = read_rgba8(rb, pitch, 17, 17)[0];
    let edge_ao = read_rgba8(rb, pitch, 32, 17)[0];
    let center_ao = read_rgba8(rb, pitch, 32, 32)[0];
    let outer_ao = read_rgba8(rb, pitch, 4, 4)[0];
    assert!(
        corner_ao < edge_ao && edge_ao < center_ao && center_ao == 255 && outer_ao == 255,
        "SSAO occlusion gradient failed: corner={corner_ao} edge={edge_ao} center={center_ao} outer={outer_ao}"
    );

    eprintln!(
        "[entry895 pass] {label} on `{}`: pixels={matched}/4096 max_err={max_err} LSB corner={corner_ao} edge={edge_ao} center={center_ao} outer={outer_ao}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[id_vb_up, id_vb, id_depth, id_ao, id_rb],
        &[],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 2: BC4_UNORM & BC5_UNORM Normal-Map Sampling Parity
// =============================================================================

fn encode_bc4_block(a0: u8, a1: u8, indices: &[u8; 16]) -> [u8; 8] {
    let mut bits = 0u64;
    for (i, &idx) in indices.iter().enumerate() {
        bits |= (u64::from(idx & 7)) << (i * 3);
    }
    let b = bits.to_le_bytes();
    [a0, a1, b[0], b[1], b[2], b[3], b[4], b[5]]
}

fn decode_bc4_block(block: &[u8; 8]) -> [f32; 16] {
    let a0 = f32::from(block[0]) / 255.0;
    let a1 = f32::from(block[1]) / 255.0;
    let palette = if block[0] > block[1] {
        [
            a0,
            a1,
            (6.0 * a0 + 1.0 * a1) / 7.0,
            (5.0 * a0 + 2.0 * a1) / 7.0,
            (4.0 * a0 + 3.0 * a1) / 7.0,
            (3.0 * a0 + 4.0 * a1) / 7.0,
            (2.0 * a0 + 5.0 * a1) / 7.0,
            (1.0 * a0 + 6.0 * a1) / 7.0,
        ]
    } else {
        [
            a0,
            a1,
            (4.0 * a0 + 1.0 * a1) / 5.0,
            (3.0 * a0 + 2.0 * a1) / 5.0,
            (2.0 * a0 + 3.0 * a1) / 5.0,
            (1.0 * a0 + 4.0 * a1) / 5.0,
            0.0,
            1.0,
        ]
    };
    let bits = u64::from_le_bytes([
        block[2], block[3], block[4], block[5], block[6], block[7], 0, 0,
    ]);
    let mut out = [0.0_f32; 16];
    for (i, slot) in out.iter_mut().enumerate() {
        let idx = ((bits >> (i * 3)) & 7) as usize;
        *slot = palette[idx];
    }
    out
}

#[test]
fn entry895_bc4_bc5_normal_map_sampling_parity_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "bc4_bc5_normal_map";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const DIM: u32 = 16;
    const BLOCKS_X: u32 = DIM / 4;
    const BLOCKS_Y: u32 = DIM / 4;

    const FS_VS_HLSL: &str = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 pos = float2(
        (vid == 1u) ? 3.0 : -1.0,
        (vid == 2u) ? -3.0 : 1.0
    );
    return float4(pos, 0.0, 1.0);
}
"#;

    const BC_PS_HLSL: &str = r#"
Texture2D<float> g_bc4 : register(t0);
Texture2D<float2> g_bc5 : register(t1);
SamplerState g_samp : register(s0);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    float2 uv = pos.xy / 16.0;
    float ao = g_bc4.SampleLevel(g_samp, uv, 0.0).r;
    float2 rg = g_bc5.SampleLevel(g_samp, uv, 0.0).rg;
    float nx = rg.x * 2.0 - 1.0;
    float ny = rg.y * 2.0 - 1.0;
    float nz = sqrt(saturate(1.0 - nx * nx - ny * ny));
    float3 n = float3(nx, ny, nz);
    float3 l = float3(0.25, -0.25, 0.9354144);
    float ndotl = saturate(dot(n, l));
    return float4(ndotl, nz, ao, 1.0);
}
"#;

    let (vs_spirv, vs_bindings) = compile_hlsl_stage(
        "entry895_bc_vs.hlsl",
        FS_VS_HLSL,
        "VSMain",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spirv, ps_bindings) = compile_hlsl_stage(
        "entry895_bc_ps.hlsl",
        BC_PS_HLSL,
        "PSMain",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_bc4 = find_binding(&ps_bindings, &[1], 0);
    let b_bc5 = find_binding(&ps_bindings, &[1], 1);
    let b_samp = find_binding(&ps_bindings, &[3], 0);

    let pso_bc = make_gfx_pso(
        895_2001,
        vs_spirv,
        Some(ps_spirv),
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        false,
        false,
    );

    // Build deterministic 16x16 BC4_UNORM (8B/block) and BC5_UNORM (16B/block) textures
    let bc4_pitch = aligned_pitch(BLOCKS_X * 8);
    let bc5_pitch = aligned_pitch(BLOCKS_X * 16);
    let mut bc4_upload = vec![0xAAu8; (bc4_pitch * BLOCKS_Y) as usize];
    let mut bc5_upload = vec![0x55u8; (bc5_pitch * BLOCKS_Y) as usize];

    let mut cpu_bc4 = vec![0.0_f32; (DIM * DIM) as usize];
    let mut cpu_bc5_x = vec![0.0_f32; (DIM * DIM) as usize];
    let mut cpu_bc5_y = vec![0.0_f32; (DIM * DIM) as usize];

    let mut mode8_blocks = 0usize;
    let mut mode6_blocks = 0usize;

    for by in 0..BLOCKS_Y {
        for bx in 0..BLOCKS_X {
            let b_idx = by * BLOCKS_X + bx;
            // Alternate between mode-8 (a0 > a1) and mode-6 (a0 <= a1) blocks.
            // Use exact multiples of 7 (span=70) for mode-8 and multiples of 5 (span=30)
            // for mode-6 so hardware fixed-point BC4/BC5 interpolators (e.g. NVIDIA Ada
            // fixed-point weights) and Lavapipe both stay within <= 1 LSB of exact float
            // interpolation, while mode-6 indices 6 and 7 still exercise exact 0.0 and 1.0.
            let (a0, a1) = if (b_idx & 1) == 0 {
                mode8_blocks += 1;
                let base = 125u8 - (b_idx as u8) * 2;
                (base + 70, base)
            } else {
                mode6_blocks += 1;
                let base = 110u8 + (b_idx as u8) * 2;
                (base, base + 30)
            };
            let mut idx_ao = [0u8; 16];
            for (i, slot) in idx_ao.iter_mut().enumerate() {
                *slot = ((i as u32 + b_idx * 3) & 7) as u8;
            }
            let blk4 = encode_bc4_block(a0, a1, &idx_ao);
            let dst4 = (by * bc4_pitch + bx * 8) as usize;
            bc4_upload[dst4..dst4 + 8].copy_from_slice(&blk4);
            let dec4 = decode_bc4_block(&blk4);

            // BC5 normal map: exact multiples of 7 (mode-8, span=56) and 5 (mode-6, span=30),
            // keeping nx, ny well inside [-0.6, +0.6] so nz = sqrt(1 - nx^2 - ny^2) is smooth.
            let (rx0, rx1) = if (b_idx & 1) == 0 {
                let base = 120u8 - (bx as u8) * 12;
                (base + 56, base)
            } else {
                let base = 105u8 + (bx as u8) * 10;
                (base, base + 30)
            };
            let (gy0, gy1) = if (b_idx & 2) == 0 {
                let base = 112u8 - (by as u8) * 12;
                (base + 56, base)
            } else {
                let base = 100u8 + (by as u8) * 10;
                (base, base + 30)
            };
            let mut idx_x = [0u8; 16];
            let mut idx_y = [0u8; 16];
            for i in 0..16 {
                // Avoid idx 6/7 (0.0/1.0) in mode-6 blocks for normals so nx^2+ny^2 stays < 1.0
                idx_x[i] = ((i as u32 + bx * 2 + by) % 6) as u8;
                idx_y[i] = ((i as u32 * 3 + by * 2 + bx) % 6) as u8;
            }
            let blkx = encode_bc4_block(rx0, rx1, &idx_x);
            let blky = encode_bc4_block(gy0, gy1, &idx_y);
            let dst5 = (by * bc5_pitch + bx * 16) as usize;
            bc5_upload[dst5..dst5 + 8].copy_from_slice(&blkx);
            bc5_upload[dst5 + 8..dst5 + 16].copy_from_slice(&blky);
            let decx = decode_bc4_block(&blkx);
            let decy = decode_bc4_block(&blky);

            for ly in 0..4 {
                for lx in 0..4 {
                    let gx = bx * 4 + lx;
                    let gy = by * 4 + ly;
                    let p = (gy * DIM + gx) as usize;
                    let li = (ly * 4 + lx) as usize;
                    cpu_bc4[p] = dec4[li];
                    cpu_bc5_x[p] = decx[li];
                    cpu_bc5_y[p] = decy[li];
                }
            }
        }
    }
    assert_eq!(mode8_blocks, 8);
    assert_eq!(mode6_blocks, 8);

    let id_up4 = 895_2101;
    let id_up5 = 895_2102;
    let id_tex4 = 895_2103;
    let id_tex5 = 895_2104;
    let id_rtv = 895_2105;
    let id_rb = 895_2106;

    let rb_pitch = aligned_pitch(DIM * 4);
    let rb_bytes = u64::from(rb_pitch) * u64::from(DIM);

    let specs = vec![
        make_buffer_spec(id_up4, bc4_upload.len() as u64, true, false),
        make_buffer_spec(id_up5, bc5_upload.len() as u64, true, false),
        make_tex2d_spec(id_tex4, DIM, DIM, 1, DXGI_FORMAT_BC4_UNORM, false, false),
        make_tex2d_spec(id_tex5, DIM, DIM, 1, DXGI_FORMAT_BC5_UNORM, false, false),
        make_tex2d_spec(id_rtv, DIM, DIM, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(id_rb, rb_bytes, false, true),
    ];

    let cmds = vec![
        barrier_cmd(
            id_tex4,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            id_tex5,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_tex4,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up4,
            src_offset: 0,
            row_pitch: bc4_pitch,
            width: DIM,
            height: DIM,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_tex5,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up5,
            src_offset: 0,
            row_pitch: bc5_pitch,
            width: DIM,
            height: DIM,
            depth: 1,
        },
        barrier_cmd(
            id_tex4,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            id_tex5,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rtv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rtv, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, DIM as f32, DIM as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, DIM as i32, DIM as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_bc.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_bc4.spirv_binding,
                    kind: b_bc4.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(id_tex4, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_bc5.spirv_binding,
                    kind: b_bc5.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(id_tex5, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_samp.spirv_binding,
                    kind: b_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb,
            dst_offset: 0,
            row_pitch: rb_pitch,
            width: DIM,
            height: DIM,
            src_tex_id: id_rtv,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let report = exec
        .execute_batch(
            &specs,
            &[
                (id_up4, bc4_upload.as_slice()),
                (id_up5, bc5_upload.as_slice()),
            ],
            &[(id_rb, rb_bytes as usize)],
            &[pso_bc],
            &[],
            &cmds,
            None,
        )
        .expect("BC4/BC5 execute_batch failed");

    let rb = find_rb(&report.readback_buffers, id_rb);
    let mut max_err = 0u8;
    let mut matched = 0usize;
    let light = [0.25_f32, -0.25_f32, 0.935_414_4_f32];

    for y in 0..DIM {
        for x in 0..DIM {
            let p = (y * DIM + x) as usize;
            let ao = cpu_bc4[p];
            let nx = cpu_bc5_x[p] * 2.0 - 1.0;
            let ny = cpu_bc5_y[p] * 2.0 - 1.0;
            let nz = (1.0 - nx * nx - ny * ny).clamp(0.0, 1.0).sqrt();
            let ndotl = (nx * light[0] + ny * light[1] + nz * light[2]).clamp(0.0, 1.0);

            let exp = [
                (ndotl * 255.0).round() as u8,
                (nz * 255.0).round() as u8,
                (ao * 255.0).round() as u8,
                255u8,
            ];
            let got = read_rgba8(rb, rb_pitch, x, y);
            let err = got[0]
                .abs_diff(exp[0])
                .max(got[1].abs_diff(exp[1]))
                .max(got[2].abs_diff(exp[2]))
                .max(got[3].abs_diff(exp[3]));
            max_err = max_err.max(err);
            assert!(
                err <= 1,
                "BC4/BC5 mismatch at ({x},{y}): gpu={got:?} expected={exp:?} err={err}"
            );
            matched += 1;
        }
    }

    eprintln!(
        "[entry895 pass] {label} on `{}`: pixels={matched}/256 channels={}/1024 max_err={max_err} LSB (mode8={mode8_blocks}, mode6={mode6_blocks})",
        caps.device_name,
        matched * 4,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[id_up4, id_up5, id_tex4, id_tex5, id_rtv, id_rb],
        &[],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 3: Placed Multi-Mip Texture (64x64, 4 Mips) on Explicit D3D12 Heap
// =============================================================================

#[test]
fn entry895_placed_multimip_texture_heap_samplelevel_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "placed_multimip_heap";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const DIM: u32 = 64;
    const MIP_COUNT: u32 = 4;
    const HEAP_ID: u64 = 895_3000;
    const HEAP_SIZE: u64 = 2 * 1024 * 1024;
    const PLACED_OFFSET: u64 = 65_536;

    const MIP_COLORS: [[u8; 4]; 4] = [
        [220, 40, 40, 255],  // Mip 0 (64x64): crimson
        [40, 210, 60, 255],  // Mip 1 (32x32): emerald
        [45, 90, 230, 255],  // Mip 2 (16x16): cobalt
        [240, 200, 30, 255], // Mip 3 (8x8):   gold
    ];

    const FS_VS_HLSL: &str = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 pos = float2(
        (vid == 1u) ? 3.0 : -1.0,
        (vid == 2u) ? -3.0 : 1.0
    );
    return float4(pos, 0.0, 1.0);
}
"#;

    const MIP_PS_HLSL: &str = r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    float lod = 0.0;
    if (pos.x >= 32.0 && pos.y < 32.0) {
        lod = 1.0;
    } else if (pos.x < 32.0 && pos.y >= 32.0) {
        lod = 2.0;
    } else if (pos.x >= 32.0 && pos.y >= 32.0) {
        lod = 3.0;
    }
    return g_tex.SampleLevel(g_samp, float2(0.5, 0.5), lod);
}
"#;

    let (vs_spirv, vs_bindings) = compile_hlsl_stage(
        "entry895_mip_vs.hlsl",
        FS_VS_HLSL,
        "VSMain",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spirv, ps_bindings) = compile_hlsl_stage(
        "entry895_mip_ps.hlsl",
        MIP_PS_HLSL,
        "PSMain",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_tex = find_binding(&ps_bindings, &[1], 0);
    let b_samp = find_binding(&ps_bindings, &[3], 0);

    let pso_mip = make_gfx_pso(
        895_3001,
        vs_spirv,
        Some(ps_spirv),
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        false,
        false,
    );

    exec.create_heap(D3d12ExecHeapSpec {
        id: HEAP_ID,
        size_bytes: HEAP_SIZE,
        host_visible: false,
    })
    .expect("create_heap(DEFAULT 2 MiB) failed");

    // Pack all 4 mip staging regions into a single upload buffer with 512-byte D3D12 subresource offsets
    let mut upload_bytes: Vec<u8> = Vec::new();
    let mut mip_uploads: Vec<(u32, u32, u32, u64, u32)> = Vec::new();
    for (mip, &rgba) in MIP_COLORS.iter().enumerate() {
        let mw = DIM >> mip;
        let mh = DIM >> mip;
        let pitch = aligned_pitch(mw * 4);
        let offset = (upload_bytes.len().div_ceil(512) * 512) as u64;
        upload_bytes.resize(offset as usize, 0);
        let start = upload_bytes.len();
        upload_bytes.resize(start + (pitch * mh) as usize, 0xCC);
        for y in 0..mh {
            for x in 0..mw {
                let dst = start + (y * pitch + x * 4) as usize;
                upload_bytes[dst..dst + 4].copy_from_slice(&rgba);
            }
        }
        mip_uploads.push((mip as u32, mw, mh, offset, pitch));
    }

    let id_up = 895_3101;
    let id_placed_tex = 895_3102;
    let id_rtv = 895_3103;
    let id_rb = 895_3104;

    let rb_pitch = aligned_pitch(DIM * 4);
    let rb_bytes = u64::from(rb_pitch) * u64::from(DIM);

    let specs = vec![
        make_buffer_spec(id_up, upload_bytes.len() as u64, true, false),
        D3d12ExecResourceSpec {
            id: id_placed_tex,
            kind: D3d12ExecResourceKind::Texture2D {
                width: DIM,
                height: DIM,
                mip_levels: MIP_COUNT,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: Some((HEAP_ID, PLACED_OFFSET)),
        },
        make_tex2d_spec(id_rtv, DIM, DIM, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(id_rb, rb_bytes, false, true),
    ];

    let mut cmds = vec![barrier_cmd(
        id_placed_tex,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )];
    for &(mip, mw, mh, src_offset, row_pitch) in &mip_uploads {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_placed_tex,
            dst_mip: mip,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up,
            src_offset,
            row_pitch,
            width: mw,
            height: mh,
            depth: 1,
        });
    }
    cmds.extend([
        barrier_cmd(
            id_placed_tex,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rtv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rtv, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, DIM as f32, DIM as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, DIM as i32, DIM as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_mip.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_tex.spirv_binding,
                    kind: b_tex.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(id_placed_tex, 0, MIP_COUNT),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_samp.spirv_binding,
                    kind: b_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb,
            dst_offset: 0,
            row_pitch: rb_pitch,
            width: DIM,
            height: DIM,
            src_tex_id: id_rtv,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let report = exec
        .execute_batch(
            &specs,
            &[(id_up, upload_bytes.as_slice())],
            &[(id_rb, rb_bytes as usize)],
            &[pso_mip],
            &[],
            &cmds,
            None,
        )
        .expect("placed multi-mip execute_batch failed");

    let rb = find_rb(&report.readback_buffers, id_rb);
    let mut exact = 0usize;
    for y in 0..DIM {
        for x in 0..DIM {
            let quad = usize::from(x >= 32) + usize::from(y >= 32) * 2;
            let exp = MIP_COLORS[quad];
            let got = read_rgba8(rb, rb_pitch, x, y);
            assert_eq!(
                got, exp,
                "placed multi-mip mismatch at ({x},{y}) quad={quad}: gpu={got:?} expected={exp:?}"
            );
            exact += 1;
        }
    }

    eprintln!(
        "[entry895 pass] {label} on `{}`: exact={exact}/4096 pixels across 4 mips at heap_offset={PLACED_OFFSET}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[id_up, id_placed_tex, id_rtv, id_rb],
        &[HEAP_ID],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =============================================================================
// Test 4: 64-Draw Dynamic Root-CBV Offset Tile Grid (8x8 Tiles in One CmdList)
// =============================================================================

#[test]
fn entry895_64draw_dynamic_root_cbv_offset_grid_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "64draw_dynamic_root_cbv";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const DIM: u32 = 64;
    const GRID: u32 = 8;
    const TILE_PX: u32 = DIM / GRID;
    const NUM_DRAWS: usize = (GRID * GRID) as usize;
    const CBV_STRIDE: u64 = 256;
    const CBV_TOTAL_BYTES: u64 = (NUM_DRAWS as u64) * CBV_STRIDE;

    const TILE_VS_HLSL: &str = r#"
cbuffer TileCB : register(b0) {
    float4 g_rect;
    float4 g_color;
};

float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p;
    if (vid == 0u || vid == 3u) {
        p = float2(g_rect.x, g_rect.y);
    } else if (vid == 1u) {
        p = float2(g_rect.z, g_rect.y);
    } else if (vid == 2u || vid == 4u) {
        p = float2(g_rect.z, g_rect.w);
    } else {
        p = float2(g_rect.x, g_rect.w);
    }
    return float4(p, 0.0, 1.0);
}
"#;

    const TILE_PS_HLSL: &str = r#"
cbuffer TileCB : register(b0) {
    float4 g_rect;
    float4 g_color;
};

float4 PSMain() : SV_Target0 {
    return g_color;
}
"#;

    let (vs_spirv, vs_bindings) = compile_hlsl_stage(
        "entry895_tile_vs.hlsl",
        TILE_VS_HLSL,
        "VSMain",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spirv, ps_bindings) = compile_hlsl_stage(
        "entry895_tile_ps.hlsl",
        TILE_PS_HLSL,
        "PSMain",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_vs_cbv = find_binding(&vs_bindings, &[0], 0);
    let b_ps_cbv = find_binding(&ps_bindings, &[0], 0);

    let pso_tile = make_gfx_pso(
        895_4001,
        vs_spirv,
        Some(ps_spirv),
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        false,
        false,
    );

    let mut cbv_bytes = vec![0u8; CBV_TOTAL_BYTES as usize];
    let mut expected_tile_rgba = [[0u8; 4]; NUM_DRAWS];
    for row in 0..GRID {
        for col in 0..GRID {
            let idx = (row * GRID + col) as usize;
            let x0 = ((col * TILE_PX) as f32 / DIM as f32) * 2.0 - 1.0;
            let x1 = (((col + 1) * TILE_PX) as f32 / DIM as f32) * 2.0 - 1.0;
            let y0 = 1.0 - ((row * TILE_PX) as f32 / DIM as f32) * 2.0;
            let y1 = 1.0 - (((row + 1) * TILE_PX) as f32 / DIM as f32) * 2.0;

            let r = ((col * 31 + 17) & 0xFF) as u8;
            let g = ((row * 31 + 23) & 0xFF) as u8;
            let b = (((idx as u32) * 3 + 41) & 0xFF) as u8;
            let a = 255u8;
            expected_tile_rgba[idx] = [r, g, b, a];

            let base = idx * (CBV_STRIDE as usize);
            let floats = [
                x0,
                y0,
                x1,
                y1,
                f32::from(r) / 255.0,
                f32::from(g) / 255.0,
                f32::from(b) / 255.0,
                1.0_f32,
            ];
            for (fi, f) in floats.iter().enumerate() {
                cbv_bytes[base + fi * 4..base + fi * 4 + 4].copy_from_slice(&f.to_le_bytes());
            }
        }
    }

    let id_cbv_up = 895_4101;
    let id_cbv_gpu = 895_4102;
    let id_rtv = 895_4103;
    let id_rb = 895_4104;

    let rb_pitch = aligned_pitch(DIM * 4);
    let rb_bytes = u64::from(rb_pitch) * u64::from(DIM);

    let specs = vec![
        make_buffer_spec(id_cbv_up, CBV_TOTAL_BYTES, true, false),
        make_buffer_spec(id_cbv_gpu, CBV_TOTAL_BYTES, false, false),
        make_tex2d_spec(id_rtv, DIM, DIM, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(id_rb, rb_bytes, false, true),
    ];

    let mut cmds = vec![
        barrier_cmd(
            id_cbv_gpu,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_cbv_gpu,
            dst_offset: 0,
            src_id: id_cbv_up,
            src_offset: 0,
            num_bytes: CBV_TOTAL_BYTES,
        },
        barrier_cmd(
            id_cbv_gpu,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rtv,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rtv, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, DIM as f32, DIM as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, DIM as i32, DIM as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
    ];

    for i in 0..NUM_DRAWS {
        let cbv_offset = (i as u64) * CBV_STRIDE;
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: pso_tile.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_vs_cbv.spirv_binding,
                    kind: b_vs_cbv.kind,
                    stages: SHADER_STAGE_VERTEX_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: id_cbv_gpu,
                        offset: cbv_offset,
                        size: CBV_STRIDE,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_cbv.spirv_binding,
                    kind: b_ps_cbv.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: id_cbv_gpu,
                        offset: cbv_offset,
                        size: CBV_STRIDE,
                    },
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    cmds.extend([
        barrier_cmd(
            id_rtv,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb,
            dst_offset: 0,
            row_pitch: rb_pitch,
            width: DIM,
            height: DIM,
            src_tex_id: id_rtv,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let report = exec
        .execute_batch(
            &specs,
            &[(id_cbv_up, cbv_bytes.as_slice())],
            &[(id_rb, rb_bytes as usize)],
            &[pso_tile],
            &[],
            &cmds,
            None,
        )
        .expect("64-draw dynamic root CBV execute_batch failed");

    let rb = find_rb(&report.readback_buffers, id_rb);
    let mut exact = 0usize;
    let mut tiles_verified = 0usize;
    for row in 0..GRID {
        for col in 0..GRID {
            let idx = (row * GRID + col) as usize;
            let exp = expected_tile_rgba[idx];
            for ty in 0..TILE_PX {
                for tx in 0..TILE_PX {
                    let x = col * TILE_PX + tx;
                    let y = row * TILE_PX + ty;
                    let got = read_rgba8(rb, rb_pitch, x, y);
                    assert_eq!(
                        got, exp,
                        "64-draw tile ({col},{row}) mismatch at ({x},{y}): gpu={got:?} expected={exp:?}"
                    );
                    exact += 1;
                }
            }
            tiles_verified += 1;
        }
    }
    assert_eq!(tiles_verified, NUM_DRAWS);

    eprintln!(
        "[entry895 pass] {label} on `{}`: tiles={tiles_verified}/64 exact={exact}/4096 pixels across 64 256B-aligned CBV offsets",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[id_cbv_up, id_cbv_gpu, id_rtv, id_rb],
        &[],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
