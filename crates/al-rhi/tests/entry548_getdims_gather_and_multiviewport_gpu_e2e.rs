//! Entry #548: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. `GetDimensions` across all 12 resource types in `cs_6_6`: `Texture1D` (`16`, 3 mips),
//!    `Texture1DArray` (`12`, 3 slices, 2 mips), `Texture2D` (`32x16`, 4 mips),
//!    `Texture2DArray` (`24x12`, 5 slices, 3 mips), `Texture2DMS` (`20x10`, 4 samples),
//!    `Texture3D` (`16x8x4`, 3 mips), `TextureCube` (`8x8`, 3 mips),
//!    `TextureCubeArray` (`8x8`, 2 cubes = 12 faces, 2 mips), `RWTexture2D` (`28x14`),
//!    `RWTexture3D` (`10x6x4`), `Buffer` (17 elements), and `RWBuffer` (23 elements), plus
//!    mip-level-1 queries and zero-leak teardown.
//! 2. `GatherRed`, `GatherGreen`, `GatherBlue`, `GatherAlpha`, and `GatherCmp`
//!    (`SamplerComparisonState` with `LESS`) on deterministic `4x4 RGBA8_UNORM` and
//!    `4x4 D32_FLOAT` textures at exact texel-quad centers in both `cs_6_6` and `ps_6_6`,
//!    checking exact 4-texel `(W, Z, Y, X)` footprints and zero-leak teardown.
//! 3. Four simultaneous viewports and four distinct asymmetric per-viewport scissor rects
//!    (`SetViewports(4)` + `SetScissors(4)`) driven by `vs_5_0` + `gs_5_0` + `ps_5_0`
//!    routing 4 primitives to `SV_ViewportArrayIndex = 0, 1, 2, 3` into a `64x64 RGBA8_UNORM`
//!    target, verifying every pixel matches its quadrant color inside its scissor rect and
//!    remains untouched outside, with strict zero-leak teardown.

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
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D12_RESOURCE_DIM_TEXTURE1D: u32 = 2;
const D3D12_RESOURCE_DIM_TEXTURE2D: u32 = 3;
const D3D12_RESOURCE_DIM_TEXTURE3D: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_SRV_DIMENSION_TEXTURE1DARRAY: u32 = 3;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;

const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;

const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT: u32 = 0x80;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry548")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry548_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    device_name: String,
    geometry_shader: bool,
    multi_viewport: bool,
    max_viewports: u32,
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry548 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        geometry_shader: vk_dev.supports_geometry_shader(),
        multi_viewport: vk_dev.supports_multi_viewport(),
        max_viewports: vk_dev.max_viewports(),
    };
    eprintln!(
        "[entry548] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} gs={} multi_vp={} max_vp={}",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        caps.geometry_shader,
        caps.multi_viewport,
        caps.max_viewports,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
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

fn compile_hlsl_opt(
    source_name: &str,
    src: &str,
    entry_point: &str,
    target: &str,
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
    .unwrap_or_else(|e| panic!("HLSL compile failed for {source_name} ({target}): {e:?}"));
    let mut words = compiled.spirv.words;
    if binding_offset != 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt1, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).unwrap_or_else(|e| {
        panic!("second optimize_spirv_with_stats failed for {source_name}: {e:?}")
    });
    assert_eq!(opt1, opt2, "{source_name}: optimizer must be idempotent");
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt1, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32, space: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg && b.space == space)
        .unwrap_or_else(|| {
            panic!("missing binding kind={kind} reg={reg} space={space} in {bindings:?}")
        })
        .spirv_binding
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
fn make_tex_spec(
    id: u64,
    dimension: u32,
    width: u32,
    height: u32,
    depth_or_array_size: u32,
    mip_levels: u32,
    sample_count: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension,
            width,
            height,
            depth_or_array_size,
            mip_levels,
            sample_count,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn srv_tex_slot(
    stages: u32,
    spirv_binding: u32,
    resource_id: u64,
    view_dimension: u32,
    mip_levels: u32,
    array_size: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::TextureSrv),
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels,
            dxgi_format: 0,
            view_dimension,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size,
        },
    }
}

fn storage_img_slot(
    stages: u32,
    spirv_binding: u32,
    resource_id: u64,
    view_dimension: u32,
    array_size: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::StorageImage),
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size,
            view_dimension,
        },
    }
}

fn texel_buf_slot(
    stages: u32,
    spirv_binding: u32,
    kind: u32,
    resource_id: u64,
    dxgi_format: u32,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind,
        stages,
        payload: D3d12ExecResolvedBinding::TexelBuffer {
            resource_id,
            dxgi_format,
            offset: 0,
            size,
        },
    }
}

fn storage_slot(
    stages: u32,
    spirv_binding: u32,
    kind: u32,
    res_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn sampler_slot(
    stages: u32,
    spirv_binding: u32,
    filter: u32,
    comparison_func: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: binding_kind_code(DxbcBindingKind::Sampler),
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 0.0,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    gs_spirv: Option<Vec<u32>>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv,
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
        depth_func: D3D12_COMPARISON_FUNC_ALWAYS,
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
        num_rts: u32::from(rtv_format != 0),
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    &readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
        .1
}

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "u32 readback length must be 4-aligned");
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0, "f32 readback length must be 4-aligned");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_rgba(bytes: &[u8], row_pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * row_pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn assert_vec4_near(actual: [f32; 4], expected: [f32; 4], eps: f32, label: &str) {
    for c in 0..4 {
        let diff = (actual[c] - expected[c]).abs();
        assert!(
            diff <= eps,
            "{label} lane {c}: actual={actual:?} expected={expected:?} (diff={diff} > eps={eps})"
        );
    }
}

fn assert_zero_leaks(exec: &mut D3d12VkExecutor, ids: &[u64]) {
    for &id in ids {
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
    let _ = exec.evict_resources(ids);

    assert_eq!(exec.recycled_slab_stats(), (0, 0));
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.resident_slab_bytes, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);
}

// ============================================================================
// Test 1: GetDimensions across all 12 resource types in cs_6_6
// ============================================================================

#[test]
fn entry548_get_dimensions_all_12_resource_types_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("getdims12") else {
        return;
    };

    let cs_hlsl = r#"
Texture1D<float4>        gTex1D       : register(t0);
Texture1DArray<float4>   gTex1DArr    : register(t1);
Texture2D<float4>        gTex2D       : register(t2);
Texture2DArray<float4>   gTex2DArr    : register(t3);
Texture2DMS<float4>      gTex2DMS     : register(t4);
Texture3D<float4>        gTex3D       : register(t5);
TextureCube<float4>      gTexCube     : register(t6);
TextureCubeArray<float4> gTexCubeArr  : register(t7);
Buffer<uint>             gBuf         : register(t8);

RWTexture2D<float4>      gRwTex2D     : register(u0);
RWTexture3D<float4>      gRwTex3D     : register(u1);
RWBuffer<uint>           gRwBuf       : register(u2);
RWStructuredBuffer<uint> gOut         : register(u3);

[numthreads(1, 1, 1)]
void main() {
    uint w1, m1;
    gTex1D.GetDimensions(0, w1, m1);
    uint w1_m1, m1_m1;
    gTex1D.GetDimensions(1, w1_m1, m1_m1);

    uint w1a, el1a, m1a;
    gTex1DArr.GetDimensions(0, w1a, el1a, m1a);

    uint w2, h2, m2;
    gTex2D.GetDimensions(0, w2, h2, m2);
    uint w2_m1, h2_m1, m2_m1;
    gTex2D.GetDimensions(1, w2_m1, h2_m1, m2_m1);

    uint w2a, h2a, el2a, m2a;
    gTex2DArr.GetDimensions(0, w2a, h2a, el2a, m2a);

    uint wms, hms, sms;
    gTex2DMS.GetDimensions(wms, hms, sms);

    uint w3, h3, d3, m3;
    gTex3D.GetDimensions(0, w3, h3, d3, m3);
    uint w3_m1, h3_m1, d3_m1, m3_m1;
    gTex3D.GetDimensions(1, w3_m1, h3_m1, d3_m1, m3_m1);

    uint wc, hc, mc;
    gTexCube.GetDimensions(0, wc, hc, mc);

    uint wca, hca, elca, mca;
    gTexCubeArr.GetDimensions(0, wca, hca, elca, mca);

    uint rw2w, rw2h;
    gRwTex2D.GetDimensions(rw2w, rw2h);

    uint rw3w, rw3h, rw3d;
    gRwTex3D.GetDimensions(rw3w, rw3h, rw3d);

    uint bufLen;
    gBuf.GetDimensions(bufLen);

    uint rwBufLen;
    gRwBuf.GetDimensions(rwBufLen);

    // 0..3: Texture1D (mip0 w, mips, mip1 w, mip1 mips)
    gOut[0] = w1;
    gOut[1] = m1;
    gOut[2] = w1_m1;
    gOut[3] = m1_m1;

    // 4..6: Texture1DArray (w, slices, mips)
    gOut[4] = w1a;
    gOut[5] = el1a;
    gOut[6] = m1a;

    // 7..12: Texture2D (mip0 w, h, mips, mip1 w, h, mips)
    gOut[7] = w2;
    gOut[8] = h2;
    gOut[9] = m2;
    gOut[10] = w2_m1;
    gOut[11] = h2_m1;
    gOut[12] = m2_m1;

    // 13..16: Texture2DArray (w, h, slices, mips)
    gOut[13] = w2a;
    gOut[14] = h2a;
    gOut[15] = el2a;
    gOut[16] = m2a;

    // 17..19: Texture2DMS (w, h, samples)
    gOut[17] = wms;
    gOut[18] = hms;
    gOut[19] = sms;

    // 20..27: Texture3D (mip0 w, h, d, mips, mip1 w, h, d, mips)
    gOut[20] = w3;
    gOut[21] = h3;
    gOut[22] = d3;
    gOut[23] = m3;
    gOut[24] = w3_m1;
    gOut[25] = h3_m1;
    gOut[26] = d3_m1;
    gOut[27] = m3_m1;

    // 28..30: TextureCube (w, h, mips)
    gOut[28] = wc;
    gOut[29] = hc;
    gOut[30] = mc;

    // 31..34: TextureCubeArray (w, h, cubes, mips)
    gOut[31] = wca;
    gOut[32] = hca;
    gOut[33] = elca;
    gOut[34] = mca;

    // 35..36: RWTexture2D (w, h)
    gOut[35] = rw2w;
    gOut[36] = rw2h;

    // 37..39: RWTexture3D (w, h, d)
    gOut[37] = rw3w;
    gOut[38] = rw3h;
    gOut[39] = rw3d;

    // 40..41: Buffer (elements), RWBuffer (elements)
    gOut[40] = bufLen;
    gOut[41] = rwBufLen;
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e548_getdims12_cs", cs_hlsl, "main", "cs_6_6", 0);

    const OUT_WORDS: usize = 42;
    const OUT_BYTES: u64 = (OUT_WORDS * 4) as u64;
    const BUF_ELEMS: u64 = 17;
    const RWBUF_ELEMS: u64 = 23;
    const BUF_BYTES: u64 = BUF_ELEMS * 4;
    const RWBUF_BYTES: u64 = RWBUF_ELEMS * 4;

    const ID_TEX1D: u64 = 548_101;
    const ID_TEX1D_ARR: u64 = 548_102;
    const ID_TEX2D: u64 = 548_103;
    const ID_TEX2D_ARR: u64 = 548_104;
    const ID_TEX2DMS: u64 = 548_105;
    const ID_TEX3D: u64 = 548_106;
    const ID_TEXCUBE: u64 = 548_107;
    const ID_TEXCUBE_ARR: u64 = 548_108;
    const ID_BUF: u64 = 548_109;
    const ID_RWTEX2D: u64 = 548_110;
    const ID_RWTEX3D: u64 = 548_111;
    const ID_RWBUF: u64 = 548_112;
    const ID_OUT: u64 = 548_113;

    let all_ids = [
        ID_TEX1D,
        ID_TEX1D_ARR,
        ID_TEX2D,
        ID_TEX2D_ARR,
        ID_TEX2DMS,
        ID_TEX3D,
        ID_TEXCUBE,
        ID_TEXCUBE_ARR,
        ID_BUF,
        ID_RWTEX2D,
        ID_RWTEX3D,
        ID_RWBUF,
        ID_OUT,
    ];

    let resources = vec![
        make_tex_spec(
            ID_TEX1D,
            D3D12_RESOURCE_DIM_TEXTURE1D,
            16,
            1,
            1,
            3,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex_spec(
            ID_TEX1D_ARR,
            D3D12_RESOURCE_DIM_TEXTURE1D,
            12,
            1,
            3,
            2,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex_spec(
            ID_TEX2D,
            D3D12_RESOURCE_DIM_TEXTURE2D,
            32,
            16,
            1,
            4,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex_spec(
            ID_TEX2D_ARR,
            D3D12_RESOURCE_DIM_TEXTURE2D,
            24,
            12,
            5,
            3,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex_spec(
            ID_TEX2DMS,
            D3D12_RESOURCE_DIM_TEXTURE2D,
            20,
            10,
            1,
            1,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex_spec(
            ID_TEX3D,
            D3D12_RESOURCE_DIM_TEXTURE3D,
            16,
            8,
            4,
            3,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex_spec(
            ID_TEXCUBE,
            D3D12_RESOURCE_DIM_TEXTURE2D,
            8,
            8,
            6,
            3,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex_spec(
            ID_TEXCUBE_ARR,
            D3D12_RESOURCE_DIM_TEXTURE2D,
            8,
            8,
            12,
            2,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(ID_BUF, BUF_BYTES, false, false),
        make_tex_spec(
            ID_RWTEX2D,
            D3D12_RESOURCE_DIM_TEXTURE2D,
            28,
            14,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex_spec(
            ID_RWTEX3D,
            D3D12_RESOURCE_DIM_TEXTURE3D,
            10,
            6,
            4,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(ID_RWBUF, RWBUF_BYTES, false, false),
        make_buffer_spec(ID_OUT, OUT_BYTES, false, true),
    ];

    let k_srv = binding_kind_code(DxbcBindingKind::TextureSrv);
    let k_tbuf_srv = binding_kind_code(DxbcBindingKind::TexelBufferSrv);
    let k_tbuf_uav = binding_kind_code(DxbcBindingKind::TexelBufferUav);
    let k_img_uav = binding_kind_code(DxbcBindingKind::StorageImage);
    let k_sb_uav = binding_kind_code(DxbcBindingKind::StructuredUav);

    let slots = vec![
        srv_tex_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_srv, 0, 0),
            ID_TEX1D,
            D3D12_SRV_DIMENSION_TEXTURE1D,
            3,
            1,
        ),
        srv_tex_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_srv, 1, 0),
            ID_TEX1D_ARR,
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
            2,
            3,
        ),
        srv_tex_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_srv, 2, 0),
            ID_TEX2D,
            D3D12_SRV_DIMENSION_TEXTURE2D,
            4,
            1,
        ),
        srv_tex_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_srv, 3, 0),
            ID_TEX2D_ARR,
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            3,
            5,
        ),
        srv_tex_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_srv, 4, 0),
            ID_TEX2DMS,
            D3D12_SRV_DIMENSION_TEXTURE2DMS,
            1,
            1,
        ),
        srv_tex_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_srv, 5, 0),
            ID_TEX3D,
            D3D12_SRV_DIMENSION_TEXTURE3D,
            3,
            1,
        ),
        srv_tex_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_srv, 6, 0),
            ID_TEXCUBE,
            D3D12_SRV_DIMENSION_TEXTURECUBE,
            3,
            6,
        ),
        srv_tex_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_srv, 7, 0),
            ID_TEXCUBE_ARR,
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
            2,
            12,
        ),
        texel_buf_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_tbuf_srv, 8, 0),
            k_tbuf_srv,
            ID_BUF,
            DXGI_FORMAT_R32_UINT,
            BUF_BYTES,
        ),
        storage_img_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_img_uav, 0, 0),
            ID_RWTEX2D,
            D3D12_UAV_DIMENSION_TEXTURE2D,
            1,
        ),
        storage_img_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_img_uav, 1, 0),
            ID_RWTEX3D,
            D3D12_UAV_DIMENSION_TEXTURE3D,
            4,
        ),
        texel_buf_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_tbuf_uav, 2, 0),
            k_tbuf_uav,
            ID_RWBUF,
            DXGI_FORMAT_R32_UINT,
            RWBUF_BYTES,
        ),
        storage_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_sb_uav, 3, 0),
            k_sb_uav,
            ID_OUT,
            OUT_BYTES,
        ),
    ];

    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 548_100,
        cs_spirv: cs_spv,
        bindings: cs_b,
    }];
    let cmds = vec![
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_OUT,
            dst_offset: 0,
            num_bytes: OUT_BYTES,
            pattern: vec![0xCC; 4],
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 548_100,
            bindings: slots,
            x: 1,
            y: 1,
            z: 1,
        },
    ];
    let readbacks = vec![(ID_OUT, OUT_BYTES as usize)];

    let res = exec
        .execute_batch(&resources, &[], &readbacks, &[], &cmp_psos, &cmds, None)
        .expect("execute_batch getdims12");
    let got = bytes_to_u32_vec(find_rb(&res.readback_buffers, ID_OUT));
    assert_eq!(got.len(), OUT_WORDS);

    let expected: [(&str, usize, u32); OUT_WORDS] = [
        ("Texture1D.w0", 0, 16),
        ("Texture1D.mips0", 1, 3),
        ("Texture1D.w1", 2, 8),
        ("Texture1D.mips1", 3, 3),
        ("Texture1DArray.w", 4, 12),
        ("Texture1DArray.slices", 5, 3),
        ("Texture1DArray.mips", 6, 2),
        ("Texture2D.w0", 7, 32),
        ("Texture2D.h0", 8, 16),
        ("Texture2D.mips0", 9, 4),
        ("Texture2D.w1", 10, 16),
        ("Texture2D.h1", 11, 8),
        ("Texture2D.mips1", 12, 4),
        ("Texture2DArray.w", 13, 24),
        ("Texture2DArray.h", 14, 12),
        ("Texture2DArray.slices", 15, 5),
        ("Texture2DArray.mips", 16, 3),
        ("Texture2DMS.w", 17, 20),
        ("Texture2DMS.h", 18, 10),
        ("Texture2DMS.samples", 19, 4),
        ("Texture3D.w0", 20, 16),
        ("Texture3D.h0", 21, 8),
        ("Texture3D.d0", 22, 4),
        ("Texture3D.mips0", 23, 3),
        ("Texture3D.w1", 24, 8),
        ("Texture3D.h1", 25, 4),
        ("Texture3D.d1", 26, 2),
        ("Texture3D.mips1", 27, 3),
        ("TextureCube.w", 28, 8),
        ("TextureCube.h", 29, 8),
        ("TextureCube.mips", 30, 3),
        ("TextureCubeArray.w", 31, 8),
        ("TextureCubeArray.h", 32, 8),
        ("TextureCubeArray.cubes", 33, 2),
        ("TextureCubeArray.mips", 34, 2),
        ("RWTexture2D.w", 35, 28),
        ("RWTexture2D.h", 36, 14),
        ("RWTexture3D.w", 37, 10),
        ("RWTexture3D.h", 38, 6),
        ("RWTexture3D.d", 39, 4),
        ("Buffer.elements", 40, BUF_ELEMS as u32),
        ("RWBuffer.elements", 41, RWBUF_ELEMS as u32),
    ];

    let mut mismatches = Vec::new();
    for (name, idx, exp) in expected {
        if got[idx] != exp {
            mismatches.push(format!("{name}[{idx}]: got={} expected={exp}", got[idx]));
        }
    }
    assert!(
        mismatches.is_empty(),
        "GetDimensions mismatches on `{}`: {}",
        caps.device_name,
        mismatches.join(", ")
    );

    eprintln!(
        "[entry548::getdims12] PASS on `{}`: all 12 resource types exact (42 checks)",
        caps.device_name
    );

    assert_zero_leaks(&mut exec, &all_ids);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: GatherRed/Green/Blue/Alpha + GatherCmp (LESS) in cs_6_6 and ps_6_6
// ============================================================================

fn rgba_texel(x: usize, y: usize) -> [u8; 4] {
    let idx = y * 4 + x;
    let r = (10 + idx * 15) as u8;
    let g = (240 - idx * 15) as u8;
    let b = (15 + ((idx * 7 + 3) % 16) * 14) as u8;
    let a = (18 + ((idx * 11 + 5) % 16) * 14) as u8;
    [r, g, b, a]
}

fn depth_texel(x: usize, y: usize) -> f32 {
    let idx = y * 4 + x;
    0.05 + ((idx * 5 + 2) % 16) as f32 * 0.06
}

fn expected_gather_quad(tex: &[[u8; 4]; 16], qx: usize, qy: usize, chan: usize) -> [f32; 4] {
    // HLSL Gather returns (x, y, z, w) = ((qx, qy+1), (qx+1, qy+1), (qx+1, qy), (qx, qy)).
    let bl = tex[(qy + 1) * 4 + qx][chan] as f32 / 255.0;
    let br = tex[(qy + 1) * 4 + (qx + 1)][chan] as f32 / 255.0;
    let tr = tex[qy * 4 + (qx + 1)][chan] as f32 / 255.0;
    let tl = tex[qy * 4 + qx][chan] as f32 / 255.0;
    [bl, br, tr, tl]
}

fn expected_gather_cmp_quad(depths: &[f32; 16], qx: usize, qy: usize, ref_z: f32) -> [f32; 4] {
    let cmp = |d: f32| if ref_z < d { 1.0 } else { 0.0 };
    let bl = cmp(depths[(qy + 1) * 4 + qx]);
    let br = cmp(depths[(qy + 1) * 4 + (qx + 1)]);
    let tr = cmp(depths[qy * 4 + (qx + 1)]);
    let tl = cmp(depths[qy * 4 + qx]);
    [bl, br, tr, tl]
}

fn check_gather_results(
    data: &[f32],
    stage: &str,
    dev_name: &str,
    tex: &[[u8; 4]; 16],
    depths: &[f32; 16],
    quads: &[(usize, usize); 4],
    refs: &[f32; 3],
) {
    // 4 quads * 4 RGBA channels + 4 quads * 3 ref_z GatherCmp = 28 float4 values.
    assert_eq!(data.len(), 28 * 4, "{stage}: unexpected output length");
    let vec4_at = |slot: usize| -> [f32; 4] {
        let base = slot * 4;
        [data[base], data[base + 1], data[base + 2], data[base + 3]]
    };
    let eps = 1.0 / 255.0 + 1e-4;
    let chan_names = ["GatherRed", "GatherGreen", "GatherBlue", "GatherAlpha"];
    for (qi, &(qx, qy)) in quads.iter().enumerate() {
        for (ci, cname) in chan_names.iter().enumerate() {
            let slot = qi * 4 + ci;
            let got = vec4_at(slot);
            let exp = expected_gather_quad(tex, qx, qy, ci);
            assert_vec4_near(
                got,
                exp,
                eps,
                &format!("{dev_name} {stage} {cname} quad=({qx},{qy})"),
            );
        }
    }
    for (ri, &rz) in refs.iter().enumerate() {
        for (qi, &(qx, qy)) in quads.iter().enumerate() {
            let slot = 16 + ri * 4 + qi;
            let got = vec4_at(slot);
            let exp = expected_gather_cmp_quad(depths, qx, qy, rz);
            assert_vec4_near(
                got,
                exp,
                1e-5,
                &format!("{dev_name} {stage} GatherCmp(LESS, ref={rz:.2}) quad=({qx},{qy})"),
            );
        }
    }
}

#[test]
fn entry548_texture_gather_rgba_and_gather_cmp_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("gather_cmp") else {
        return;
    };

    let body_hlsl = r#"
Texture2D<float4>       gColorTex : register(t0);
Texture2D<float>        gDepthTex : register(t1);
SamplerState            gSamp     : register(s0);
SamplerComparisonState  gCmpSamp  : register(s1);
RWStructuredBuffer<float4> gOut   : register(u0);

void run_gather_checks() {
    float2 uvs[4] = {
        float2(0.25, 0.25),
        float2(0.50, 0.50),
        float2(0.75, 0.75),
        float2(0.50, 0.25),
    };
    float refs[3] = { 0.20, 0.50, 0.80 };

    [unroll]
    for (uint q = 0; q < 4; q = q + 1) {
        uint base = q * 4;
        gOut[base + 0] = gColorTex.GatherRed(gSamp, uvs[q]);
        gOut[base + 1] = gColorTex.GatherGreen(gSamp, uvs[q]);
        gOut[base + 2] = gColorTex.GatherBlue(gSamp, uvs[q]);
        gOut[base + 3] = gColorTex.GatherAlpha(gSamp, uvs[q]);
    }
    [unroll]
    for (uint r = 0; r < 3; r = r + 1) {
        [unroll]
        for (uint q = 0; q < 4; q = q + 1) {
            gOut[16 + r * 4 + q] = gDepthTex.GatherCmp(gCmpSamp, uvs[q], refs[r]);
        }
    }
}
"#;

    let cs_hlsl =
        format!("{body_hlsl}\n[numthreads(1, 1, 1)]\nvoid main() {{ run_gather_checks(); }}\n");
    let ps_hlsl = format!(
        "{body_hlsl}\nfloat4 main() : SV_Target0 {{ run_gather_checks(); return float4(0.0, 1.0, 0.0, 1.0); }}\n"
    );
    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    return float4(p, 0.0, 1.0);
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e548_gather_cs", &cs_hlsl, "main", "cs_6_6", 0);
    let (vs_spv, _) = compile_hlsl_opt("e548_gather_vs", vs_hlsl, "main", "vs_6_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e548_gather_ps",
        &ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    // Build deterministic 4x4 RGBA8_UNORM and 4x4 D32_FLOAT textures.
    let mut color_table = [[0u8; 4]; 16];
    let mut depth_table = [0.0f32; 16];
    let pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize;
    let mut color_upload = vec![0u8; pitch * 4];
    let mut depth_upload = vec![0u8; pitch * 4];
    for y in 0..4usize {
        for x in 0..4usize {
            let idx = y * 4 + x;
            let px = rgba_texel(x, y);
            color_table[idx] = px;
            let off = y * pitch + x * 4;
            color_upload[off..off + 4].copy_from_slice(&px);

            let d = depth_texel(x, y);
            depth_table[idx] = d;
            depth_upload[off..off + 4].copy_from_slice(&d.to_le_bytes());
        }
    }

    const OUT_VEC4S: usize = 28;
    const OUT_BYTES: u64 = (OUT_VEC4S * 16) as u64;

    const ID_COLOR_UP: u64 = 548_201;
    const ID_DEPTH_UP: u64 = 548_202;
    const ID_COLOR_TEX: u64 = 548_203;
    const ID_DEPTH_TEX: u64 = 548_204;
    const ID_CS_OUT: u64 = 548_205;
    const ID_PS_OUT: u64 = 548_206;
    const ID_PS_RT: u64 = 548_207;

    let all_ids = [
        ID_COLOR_UP,
        ID_DEPTH_UP,
        ID_COLOR_TEX,
        ID_DEPTH_TEX,
        ID_CS_OUT,
        ID_PS_OUT,
        ID_PS_RT,
    ];

    let resources = vec![
        make_buffer_spec(ID_COLOR_UP, color_upload.len() as u64, true, false),
        make_buffer_spec(ID_DEPTH_UP, depth_upload.len() as u64, true, false),
        make_tex2d_spec(
            ID_COLOR_TEX,
            4,
            4,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(ID_DEPTH_TEX, 4, 4, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(ID_CS_OUT, OUT_BYTES, false, true),
        make_buffer_spec(ID_PS_OUT, OUT_BYTES, false, true),
        make_tex2d_spec(ID_PS_RT, 1, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
    ];

    let uploads: [(u64, &[u8]); 2] = [(ID_COLOR_UP, &color_upload), (ID_DEPTH_UP, &depth_upload)];
    let readbacks = vec![
        (ID_CS_OUT, OUT_BYTES as usize),
        (ID_PS_OUT, OUT_BYTES as usize),
    ];

    let k_srv = binding_kind_code(DxbcBindingKind::TextureSrv);
    let k_samp = binding_kind_code(DxbcBindingKind::Sampler);
    let k_sb_uav = binding_kind_code(DxbcBindingKind::StructuredUav);

    let cs_slots = vec![
        srv_tex_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_srv, 0, 0),
            ID_COLOR_TEX,
            D3D12_SRV_DIMENSION_TEXTURE2D,
            1,
            1,
        ),
        srv_tex_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_srv, 1, 0),
            ID_DEPTH_TEX,
            D3D12_SRV_DIMENSION_TEXTURE2D,
            1,
            1,
        ),
        sampler_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_samp, 0, 0),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_COMPARISON_FUNC_ALWAYS,
        ),
        sampler_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_samp, 1, 0),
            D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT,
            D3D12_COMPARISON_FUNC_LESS,
        ),
        storage_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, k_sb_uav, 0, 0),
            k_sb_uav,
            ID_CS_OUT,
            OUT_BYTES,
        ),
    ];

    let ps_slots = vec![
        srv_tex_slot(
            SHADER_STAGE_PIXEL_BIT,
            find_binding(&ps_b, k_srv, 0, 0),
            ID_COLOR_TEX,
            D3D12_SRV_DIMENSION_TEXTURE2D,
            1,
            1,
        ),
        srv_tex_slot(
            SHADER_STAGE_PIXEL_BIT,
            find_binding(&ps_b, k_srv, 1, 0),
            ID_DEPTH_TEX,
            D3D12_SRV_DIMENSION_TEXTURE2D,
            1,
            1,
        ),
        sampler_slot(
            SHADER_STAGE_PIXEL_BIT,
            find_binding(&ps_b, k_samp, 0, 0),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_COMPARISON_FUNC_ALWAYS,
        ),
        sampler_slot(
            SHADER_STAGE_PIXEL_BIT,
            find_binding(&ps_b, k_samp, 1, 0),
            D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT,
            D3D12_COMPARISON_FUNC_LESS,
        ),
        storage_slot(
            SHADER_STAGE_PIXEL_BIT,
            find_binding(&ps_b, k_sb_uav, 0, 0),
            k_sb_uav,
            ID_PS_OUT,
            OUT_BYTES,
        ),
    ];

    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 548_200,
        cs_spirv: cs_spv,
        bindings: cs_b,
    }];
    let gfx_psos = vec![default_gfx_pso(
        548_210,
        vs_spv,
        None,
        Some(ps_spv),
        ps_b,
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    )];

    let cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_COLOR_TEX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_COLOR_UP,
            src_offset: 0,
            row_pitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_DEPTH_TEX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_DEPTH_UP,
            src_offset: 0,
            row_pitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_CS_OUT,
            dst_offset: 0,
            num_bytes: OUT_BYTES,
            pattern: vec![0xFF; 4],
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_PS_OUT,
            dst_offset: 0,
            num_bytes: OUT_BYTES,
            pattern: vec![0xFF; 4],
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 548_200,
            bindings: cs_slots,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_PS_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 1.0, 1.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 1, 1]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_PS_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 548_210,
            bindings: ps_slots,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources, &uploads, &readbacks, &gfx_psos, &cmp_psos, &cmds, None,
        )
        .expect("execute_batch gather_cmp");

    let quads = [(0usize, 0usize), (1, 1), (2, 2), (1, 0)];
    let refs = [0.20f32, 0.50f32, 0.80f32];
    let cs_f32 = bytes_to_f32_vec(find_rb(&res.readback_buffers, ID_CS_OUT));
    let ps_f32 = bytes_to_f32_vec(find_rb(&res.readback_buffers, ID_PS_OUT));

    check_gather_results(
        &cs_f32,
        "cs_6_6",
        &caps.device_name,
        &color_table,
        &depth_table,
        &quads,
        &refs,
    );
    check_gather_results(
        &ps_f32,
        "ps_6_6",
        &caps.device_name,
        &color_table,
        &depth_table,
        &quads,
        &refs,
    );

    eprintln!(
        "[entry548::gather_cmp] PASS on `{}`: GatherR/G/B/A + GatherCmp(LESS) exact in cs_6_6 and ps_6_6 (4 quads x 3 refs)",
        caps.device_name
    );

    assert_zero_leaks(&mut exec, &all_ids);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 4 viewports + 4 asymmetric scissors via vs_5_0 + gs_5_0 + ps_5_0
// ============================================================================

#[test]
fn entry548_multi_viewport_4quadrant_gs_array_index_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("multivp4") else {
        return;
    };

    if !caps.geometry_shader || !caps.multi_viewport || caps.max_viewports < 4 {
        eprintln!(
            "[entry548 skip] multivp4: gs={} multi_vp={} max_vp={}",
            caps.geometry_shader, caps.multi_viewport, caps.max_viewports
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const BUF_BYTES: u64 = (ROW_PITCH * H) as u64;

    let vs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
    nointerpolation uint vp_idx : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID) {
    uint tri = vid / 3u;
    uint corner = vid % 3u;
    float2 p = (corner == 0u) ? float2(-1.0, -1.0)
             : (corner == 1u) ? float2( 3.0, -1.0)
                              : float2(-1.0,  3.0);
    VSOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.vp_idx = tri;
    return o;
}
"#;

    let gs_hlsl = r#"
struct GSIn {
    float4 pos : SV_Position;
    nointerpolation uint vp_idx : TEXCOORD0;
};
struct GSOut {
    float4 pos : SV_Position;
    float4 col : TEXCOORD0;
    uint vp_idx : SV_ViewportArrayIndex;
};
[maxvertexcount(3)]
void main(triangle GSIn inp[3], inout TriangleStream<GSOut> stream) {
    uint vp = inp[0].vp_idx;
    float4 colors[4] = {
        float4(1.0, 0.0, 0.0, 1.0),
        float4(0.0, 1.0, 0.0, 1.0),
        float4(0.0, 0.0, 1.0, 1.0),
        float4(1.0, 1.0, 0.0, 1.0),
    };
    GSOut o;
    for (int i = 0; i < 3; i = i + 1) {
        o.pos = inp[i].pos;
        o.col = colors[vp];
        o.vp_idx = vp;
        stream.Append(o);
    }
    stream.RestartStrip();
}
"#;

    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : TEXCOORD0;
};
float4 main(PSIn inp) : SV_Target0 {
    return inp.col;
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e548_mv_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (gs_spv, _) = compile_hlsl_opt("e548_mv_gs", gs_hlsl, "main", "gs_5_0", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e548_mv_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    const ID_RT: u64 = 548_301;
    const ID_RB: u64 = 548_302;
    let all_ids = [ID_RT, ID_RB];

    let resources = vec![
        make_tex2d_spec(ID_RT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_RB, BUF_BYTES, false, true),
    ];
    let readbacks = vec![(ID_RB, BUF_BYTES as usize)];
    let gfx_psos = vec![default_gfx_pso(
        548_300,
        vs_spv,
        Some(gs_spv),
        Some(ps_spv),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    )];

    // Asymmetric per-viewport scissor rects inside each 32x32 quadrant.
    let scissors: [[i32; 4]; 4] = [
        [2, 4, 28, 26],
        [38, 2, 60, 30],
        [6, 36, 24, 58],
        [34, 40, 62, 60],
    ];
    let expected_colors: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    let sentinel: [u8; 4] = [17, 34, 51, 255];
    let clear_color: [f32; 4] = [
        sentinel[0] as f32 / 255.0,
        sentinel[1] as f32 / 255.0,
        sentinel[2] as f32 / 255.0,
        sentinel[3] as f32 / 255.0,
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_color,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![
            [0.0, 0.0, 32.0, 32.0, 0.0, 1.0],
            [32.0, 0.0, 32.0, 32.0, 0.0, 1.0],
            [0.0, 32.0, 32.0, 32.0, 0.0, 1.0],
            [32.0, 32.0, 32.0, 32.0, 0.0, 1.0],
        ]),
        D3d12ExecCommand::SetScissors(scissors.to_vec()),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 548_300,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(&resources, &[], &readbacks, &gfx_psos, &[], &cmds, None)
        .expect("execute_batch multivp4");
    let img = find_rb(&res.readback_buffers, ID_RB);

    let mut inside_counts = [0usize; 4];
    let mut outside_count = 0usize;
    for y in 0..H {
        for x in 0..W {
            let px = read_rgba(img, ROW_PITCH as usize, x, y);
            let mut matched = None;
            for (qi, sc) in scissors.iter().enumerate() {
                if (x as i32) >= sc[0]
                    && (x as i32) < sc[2]
                    && (y as i32) >= sc[1]
                    && (y as i32) < sc[3]
                {
                    matched = Some(qi);
                    break;
                }
            }
            if let Some(qi) = matched {
                assert_eq!(
                    px, expected_colors[qi],
                    "pixel ({x},{y}) inside viewport {qi} scissor {:?} mismatch on `{}`",
                    scissors[qi], caps.device_name
                );
                inside_counts[qi] += 1;
            } else {
                assert_eq!(
                    px, sentinel,
                    "pixel ({x},{y}) outside all 4 scissors must stay sentinel on `{}`",
                    caps.device_name
                );
                outside_count += 1;
            }
        }
    }

    eprintln!(
        "[entry548::multivp4] PASS on `{}`: 4096/4096 pixels exact (inside={inside_counts:?}, outside={outside_count})",
        caps.device_name
    );

    assert_zero_leaks(&mut exec, &all_ids);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
