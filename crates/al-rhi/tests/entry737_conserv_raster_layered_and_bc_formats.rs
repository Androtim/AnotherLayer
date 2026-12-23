//! Entry #737: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Conservative Rasterization (`OVERESTIMATE` vs `OFF` on sub-pixel geometry missing pixel
//!    centers) + 4x MSAA `AlphaToCoverageEnable` and explicit `SampleMask` resolve, verifying
//!    exact pixel coverage counts and sample-mask composition.
//! 2. Layered rendering via `SV_RenderTargetArrayIndex` (rendering 6 distinct colors into a
//!    6-slice `Texture2DArray` in a single draw call) + Multi-viewport rendering via
//!    `SV_ViewportArrayIndex` (4 distinct viewports/quadrants in a single draw call), verifying
//!    exact pixels across all 6 slices and all 4 quadrants.
//! 3. Block-compressed texture formats `BC1_UNORM`, `BC3_UNORM`, `BC4_UNORM`, `BC5_UNORM`, and
//!    `BC6H_UF16`: upload pre-encoded 4x4 BC blocks into 8x8 textures, perform 4x4-aligned
//!    sub-box `CopyTextureRegion` updates (both buffer-to-texture and texture-to-texture),
//!    sample them in PS into `R8G8B8A8_UNORM` / `R16G16B16A16_FLOAT` render targets, and verify
//!    exact decoded texels (including BC1 1-bit transparency and BC6H HDR values > 1.0).
//! 4. Zero-leak teardown: asserts `active_slabs == 0`, `resident_bytes == 0`,
//!    `pending_res == 0`, `pending_slabs == 0`, `tracked == 0`, and `recycled == (0, 0)` on all
//!    3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecConservativeRasterMode, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_BC1_UNORM: u32 = 71;
const DXGI_FORMAT_BC3_UNORM: u32 = 77;
const DXGI_FORMAT_BC4_UNORM: u32 = 80;
const DXGI_FORMAT_BC5_UNORM: u32 = 83;
const DXGI_FORMAT_BC6H_UF16: u32 = 95;

const D3D_PRIMITIVE_TOPOLOGY_POINTLIST: u32 = 1;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_ADDR_CLAMP: u32 = 3;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;
const D3D12_RESOURCE_STATE_RESOLVE_DEST: u32 = 0x0000_1000;
const D3D12_RESOURCE_STATE_RESOLVE_SOURCE: u32 = 0x0000_2000;

struct AdapterCaps {
    device_name: String,
    conservative_raster: bool,
    geometry_shader: bool,
    multi_viewport: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry737")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry737_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry737 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        conservative_raster: vk_dev.supports_conservative_rasterization(),
        geometry_shader: vk_dev.supports_geometry_shader(),
        multi_viewport: vk_dev.supports_multi_viewport(),
    };
    eprintln!(
        "[entry737] {label}: adapter={} vendor=0x{:04x} device=0x{:04x} conserv_raster={} gs={} multi_vp={}",
        caps.device_name,
        info.vendor_id,
        info.device_id,
        caps.conservative_raster,
        caps.geometry_shader,
        caps.multi_viewport,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry737 skip] {label}: executor init failed ({e:?})");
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

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, register: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
        .spirv_binding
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
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn make_tex2d_msaa_spec(
    id: u64,
    width: u32,
    height: u32,
    sample_count: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            sample_count,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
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
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    gs_spirv: Option<Vec<u32>>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    sample_count: u32,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [DXGI_FORMAT_R8G8B8A8_UNORM; 8];
    rtv_formats[0] = rtv_format;
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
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
        sample_count,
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

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

fn read_rgba16f(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [f32; 4] {
    let off = y as usize * pitch + x as usize * 8;
    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let bits = u16::from_le_bytes([bytes[off + c * 2], bytes[off + c * 2 + 1]]);
        out[c] = f16_bits_to_f32(bits);
    }
    out
}

fn assert_rgba_near(actual: [u8; 4], expected: [u8; 4], tol: u8, ctx: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{ctx}: channel {c} mismatch: actual={actual:?} expected={expected:?} (tol={tol})"
        );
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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry737 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        recycled,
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

fn push_vertex_pos_col(dst: &mut Vec<u8>, pos: [f32; 4], col: [f32; 4]) {
    for f in pos {
        dst.extend_from_slice(&f.to_le_bytes());
    }
    for f in col {
        dst.extend_from_slice(&f.to_le_bytes());
    }
}

#[allow(clippy::too_many_arguments)]
fn push_quad_px(
    dst: &mut Vec<u8>,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    rt_w: f32,
    rt_h: f32,
    col: [f32; 4],
) {
    let nx0 = (x0 / rt_w) * 2.0 - 1.0;
    let nx1 = (x1 / rt_w) * 2.0 - 1.0;
    let ny0 = 1.0 - (y0 / rt_h) * 2.0;
    let ny1 = 1.0 - (y1 / rt_h) * 2.0;
    let p00 = [nx0, ny0, 0.5, 1.0];
    let p10 = [nx1, ny0, 0.5, 1.0];
    let p01 = [nx0, ny1, 0.5, 1.0];
    let p11 = [nx1, ny1, 0.5, 1.0];
    push_vertex_pos_col(dst, p00, col);
    push_vertex_pos_col(dst, p10, col);
    push_vertex_pos_col(dst, p11, col);
    push_vertex_pos_col(dst, p00, col);
    push_vertex_pos_col(dst, p11, col);
    push_vertex_pos_col(dst, p01, col);
}

// ============================================================================
// Test 1: Conservative Rasterization (OVERESTIMATE vs OFF) + 4x MSAA
//         AlphaToCoverageEnable & explicit SampleMask resolve
// ============================================================================

#[test]
fn entry737_conservative_raster_and_msaa_alpha_to_coverage_sample_mask() {
    let _guard = gpu_test_lock();
    let label = "conserv_raster_msaa_a2c_mask";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    let vs_hlsl = r#"
struct VSIn {
    float4 pos : POSITION;
    float4 col : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(VSIn inp) {
    VSOut o;
    o.pos = inp.pos;
    o.col = inp.col;
    return o;
}
"#;
    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PSIn inp) : SV_Target0 {
    return inp.col;
}
"#;

    let (vs_spv, _) = compile_hlsl_stage(
        "e737_t1_vs.hlsl",
        vs_hlsl,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, _) = compile_hlsl_stage(
        "e737_t1_ps.hlsl",
        ps_hlsl,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let vs_inputs = vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)];
    let input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 16,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    // ------------------------------------------------------------------------
    // Part A: Conservative Rasterization (OFF vs OVERESTIMATE) on 4 sub-pixel
    //         triangles positioned strictly away from pixel centers (x+0.5, y+0.5).
    // ------------------------------------------------------------------------
    let target_pixels: [(u32, u32); 4] = [(16, 16), (32, 16), (16, 32), (32, 32)];
    let micro_color = [1.0f32, 0.25, 0.125, 1.0];
    let mut micro_vb = Vec::new();
    for &(px, py) in &target_pixels {
        let fx = px as f32;
        let fy = py as f32;
        // Triangle inside [px + 0.10, px + 0.30] x [py + 0.10, py + 0.30],
        // missing pixel center (px + 0.5, py + 0.5) by a wide margin.
        let pts = [
            (fx + 0.10, fy + 0.10),
            (fx + 0.30, fy + 0.10),
            (fx + 0.10, fy + 0.30),
        ];
        for (x, y) in pts {
            let nx = (x / W as f32) * 2.0 - 1.0;
            let ny = 1.0 - (y / H as f32) * 2.0;
            push_vertex_pos_col(&mut micro_vb, [nx, ny, 0.5, 1.0], micro_color);
        }
    }

    // ------------------------------------------------------------------------
    // Part B: 4x MSAA AlphaToCoverageEnable (4 vertical bands: a=0.0, 0.5, 1.0, 0.0)
    // ------------------------------------------------------------------------
    let mut a2c_vb = Vec::new();
    push_quad_px(
        &mut a2c_vb,
        0.0,
        0.0,
        16.0,
        H as f32,
        W as f32,
        H as f32,
        [1.0, 1.0, 1.0, 0.0],
    );
    push_quad_px(
        &mut a2c_vb,
        16.0,
        0.0,
        32.0,
        H as f32,
        W as f32,
        H as f32,
        [1.0, 1.0, 1.0, 0.5],
    );
    push_quad_px(
        &mut a2c_vb,
        32.0,
        0.0,
        48.0,
        H as f32,
        W as f32,
        H as f32,
        [1.0, 1.0, 1.0, 1.0],
    );
    push_quad_px(
        &mut a2c_vb,
        48.0,
        0.0,
        64.0,
        H as f32,
        W as f32,
        H as f32,
        [0.0, 1.0, 0.0, 1.0],
    );

    // ------------------------------------------------------------------------
    // Part C: 4x MSAA explicit SampleMask (0x1, 0x3, 0x7, and disjoint 0x5 + 0xA)
    // ------------------------------------------------------------------------
    let mut mask_vb = Vec::new();
    // Draw 0 (verts 0..6): x in 0..16, red, mask=0x1 -> 1/4 = [64, 0, 0, 255]
    push_quad_px(
        &mut mask_vb,
        0.0,
        0.0,
        16.0,
        H as f32,
        W as f32,
        H as f32,
        [1.0, 0.0, 0.0, 1.0],
    );
    // Draw 1 (verts 6..12): x in 16..32, green, mask=0x3 -> 2/4 = [0, 128, 0, 255]
    push_quad_px(
        &mut mask_vb,
        16.0,
        0.0,
        32.0,
        H as f32,
        W as f32,
        H as f32,
        [0.0, 1.0, 0.0, 1.0],
    );
    // Draw 2 (verts 12..18): x in 32..48, blue, mask=0x7 -> 3/4 = [0, 0, 191, 255]
    push_quad_px(
        &mut mask_vb,
        32.0,
        0.0,
        48.0,
        H as f32,
        W as f32,
        H as f32,
        [0.0, 0.0, 1.0, 1.0],
    );
    // Draw 3a (verts 18..24): x in 48..64, red, mask=0x5 (samples 0,2)
    push_quad_px(
        &mut mask_vb,
        48.0,
        0.0,
        64.0,
        H as f32,
        W as f32,
        H as f32,
        [1.0, 0.0, 0.0, 1.0],
    );
    // Draw 3b (verts 24..30): x in 48..64, blue, mask=0xA (samples 1,3) -> combined [128, 0, 128, 255]
    push_quad_px(
        &mut mask_vb,
        48.0,
        0.0,
        64.0,
        H as f32,
        W as f32,
        H as f32,
        [0.0, 0.0, 1.0, 1.0],
    );

    // Resource IDs
    const RT_OFF: u64 = 1001;
    const RT_ON: u64 = 1002;
    const RT_MSAA: u64 = 1003;
    const RT_RESOLVED_A2C: u64 = 1004;
    const RT_RESOLVED_MASK: u64 = 1005;
    const VB_MICRO: u64 = 1010;
    const VB_A2C: u64 = 1011;
    const VB_MASK: u64 = 1012;
    const RB_OFF: u64 = 1020;
    const RB_ON: u64 = 1021;
    const RB_A2C: u64 = 1022;
    const RB_MASK: u64 = 1023;

    let res_ids = [
        RT_OFF,
        RT_ON,
        RT_MSAA,
        RT_RESOLVED_A2C,
        RT_RESOLVED_MASK,
        VB_MICRO,
        VB_A2C,
        VB_MASK,
        RB_OFF,
        RB_ON,
        RB_A2C,
        RB_MASK,
    ];
    let specs = vec![
        make_tex2d_spec(RT_OFF, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_tex2d_spec(RT_ON, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_tex2d_msaa_spec(RT_MSAA, W, H, 4, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_tex2d_spec(RT_RESOLVED_A2C, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_tex2d_spec(RT_RESOLVED_MASK, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(VB_MICRO, micro_vb.len() as u64, true, false),
        make_buffer_spec(VB_A2C, a2c_vb.len() as u64, true, false),
        make_buffer_spec(VB_MASK, mask_vb.len() as u64, true, false),
        make_buffer_spec(RB_OFF, rb_bytes, false, true),
        make_buffer_spec(RB_ON, rb_bytes, false, true),
        make_buffer_spec(RB_A2C, rb_bytes, false, true),
        make_buffer_spec(RB_MASK, rb_bytes, false, true),
    ];

    // PSOs
    const PSO_CONS_OFF: u64 = 1101;
    const PSO_CONS_ON: u64 = 1102;
    const PSO_MSAA_A2C: u64 = 1103;
    const PSO_MSAA_MASK_1: u64 = 1104;
    const PSO_MSAA_MASK_3: u64 = 1105;
    const PSO_MSAA_MASK_7: u64 = 1106;
    const PSO_MSAA_MASK_5: u64 = 1107;
    const PSO_MSAA_MASK_A: u64 = 1108;

    let pso_off = base_gfx_pso(
        PSO_CONS_OFF,
        vs_spv.clone(),
        None,
        ps_spv.clone(),
        Vec::new(),
        vs_inputs.clone(),
        input_elements.clone(),
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let pso_on = base_gfx_pso(
        PSO_CONS_ON,
        vs_spv.clone(),
        None,
        ps_spv.clone(),
        Vec::new(),
        vs_inputs.clone(),
        input_elements.clone(),
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let pso_a2c = base_gfx_pso(
        PSO_MSAA_A2C,
        vs_spv.clone(),
        None,
        ps_spv.clone(),
        Vec::new(),
        vs_inputs.clone(),
        input_elements.clone(),
        4,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )
    .with_alpha_to_coverage(true);

    let make_mask_pso = |id: u64| {
        base_gfx_pso(
            id,
            vs_spv.clone(),
            None,
            ps_spv.clone(),
            Vec::new(),
            vs_inputs.clone(),
            input_elements.clone(),
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        )
    };

    let gfx_psos = vec![
        pso_off,
        pso_on,
        pso_a2c,
        make_mask_pso(PSO_MSAA_MASK_1),
        make_mask_pso(PSO_MSAA_MASK_3),
        make_mask_pso(PSO_MSAA_MASK_7),
        make_mask_pso(PSO_MSAA_MASK_5),
        make_mask_pso(PSO_MSAA_MASK_A),
    ];
    exec.set_graphics_pso_ext(
        PSO_CONS_ON,
        D3d12ExecGraphicsPsoExt::default()
            .with_conservative_raster(D3d12ExecConservativeRasterMode::On),
    );
    exec.set_graphics_pso_ext(
        PSO_MSAA_A2C,
        D3d12ExecGraphicsPsoExt::default().with_sample_mask(0xF),
    );
    exec.set_graphics_pso_ext(
        PSO_MSAA_MASK_1,
        D3d12ExecGraphicsPsoExt::default().with_sample_mask(0x1),
    );
    exec.set_graphics_pso_ext(
        PSO_MSAA_MASK_3,
        D3d12ExecGraphicsPsoExt::default().with_sample_mask(0x3),
    );
    exec.set_graphics_pso_ext(
        PSO_MSAA_MASK_7,
        D3d12ExecGraphicsPsoExt::default().with_sample_mask(0x7),
    );
    exec.set_graphics_pso_ext(
        PSO_MSAA_MASK_5,
        D3d12ExecGraphicsPsoExt::default().with_sample_mask(0x5),
    );
    exec.set_graphics_pso_ext(
        PSO_MSAA_MASK_A,
        D3d12ExecGraphicsPsoExt::default().with_sample_mask(0xA),
    );

    let vp = vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]];
    let sc = vec![[0, 0, W as i32, H as i32]];
    let stride = 32u32;

    let cmds = vec![
        // ---- Pass 1: Conservative Raster OFF ----
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_OFF,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_OFF, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vp.clone()),
        D3d12ExecCommand::SetScissors(sc.clone()),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_MICRO, 0, stride)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CONS_OFF,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_OFF,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_OFF,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_OFF,
            src_mip: 0,
            src_array_slice: 0,
        },
        // ---- Pass 2: Conservative Raster OVERESTIMATE ----
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ON,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ON, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vp.clone()),
        D3d12ExecCommand::SetScissors(sc.clone()),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_MICRO, 0, stride)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CONS_ON,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_ON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ON,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_ON,
            src_mip: 0,
            src_array_slice: 0,
        },
        // ---- Pass 3: 4x MSAA AlphaToCoverageEnable ----
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_MSAA,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_MSAA, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vp.clone()),
        D3d12ExecCommand::SetScissors(sc.clone()),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_A2C, 0, stride)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MSAA_A2C,
            bindings: Vec::new(),
            vertex_count: 24,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_MSAA,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
        ),
        barrier_cmd(
            RT_RESOLVED_A2C,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
        ),
        D3d12ExecCommand::ResolveSubresource {
            dst_id: RT_RESOLVED_A2C,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: RT_MSAA,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        barrier_cmd(
            RT_RESOLVED_A2C,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_A2C,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_RESOLVED_A2C,
            src_mip: 0,
            src_array_slice: 0,
        },
        // ---- Pass 4: 4x MSAA explicit SampleMask (0x1, 0x3, 0x7, 0x5+0xA) ----
        barrier_cmd(
            RT_MSAA,
            D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_MSAA,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_MSAA, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vp),
        D3d12ExecCommand::SetScissors(sc),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_MASK, 0, stride)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MSAA_MASK_1,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MSAA_MASK_3,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MSAA_MASK_7,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MSAA_MASK_5,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MSAA_MASK_A,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        },
        barrier_cmd(
            RT_MSAA,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
        ),
        barrier_cmd(
            RT_RESOLVED_MASK,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
        ),
        D3d12ExecCommand::ResolveSubresource {
            dst_id: RT_RESOLVED_MASK,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: RT_MSAA,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        barrier_cmd(
            RT_RESOLVED_MASK,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_MASK,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_RESOLVED_MASK,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let rb_sz = rb_bytes as usize;
    let res = exec
        .execute_batch(
            &specs,
            &[
                (VB_MICRO, micro_vb.as_slice()),
                (VB_A2C, a2c_vb.as_slice()),
                (VB_MASK, mask_vb.as_slice()),
            ],
            &[
                (RB_OFF, rb_sz),
                (RB_ON, rb_sz),
                (RB_A2C, rb_sz),
                (RB_MASK, rb_sz),
            ],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch conserv_raster + msaa_a2c_mask");

    let pitch_sz = pitch as usize;
    let off_bytes = find_rb(&res.readback_buffers, RB_OFF);
    let on_bytes = find_rb(&res.readback_buffers, RB_ON);
    let a2c_bytes = find_rb(&res.readback_buffers, RB_A2C);
    let mask_bytes = find_rb(&res.readback_buffers, RB_MASK);

    // Verify Conservative Raster OFF: 0 covered pixels across entire 64x64 RT
    let mut covered_off = 0usize;
    for y in 0..H {
        for x in 0..W {
            let px = read_rgba8(off_bytes, pitch_sz, x, y);
            if px[0] > 0 || px[1] > 0 || px[2] > 0 {
                covered_off += 1;
            }
        }
    }
    assert_eq!(
        covered_off, 0,
        "conservative raster OFF should cover 0 pixels on sub-pixel micro-triangles"
    );

    // Verify Conservative Raster OVERESTIMATE
    let mut covered_on = 0usize;
    for y in 0..H {
        for x in 0..W {
            let px = read_rgba8(on_bytes, pitch_sz, x, y);
            if px[0] > 0 || px[1] > 0 || px[2] > 0 {
                covered_on += 1;
            }
        }
    }
    eprintln!(
        "[entry737] {label} ({}): conserv_raster={} covered_off={} covered_on={}",
        caps.device_name, caps.conservative_raster, covered_off, covered_on
    );
    if caps.conservative_raster {
        assert!(
            (4..=36).contains(&covered_on),
            "conservative raster ON should cover the 4 target pixels (with optional small hardware dilation), got {covered_on}"
        );
        for &(tx, ty) in &target_pixels {
            let px = read_rgba8(on_bytes, pitch_sz, tx, ty);
            assert_rgba_near(
                px,
                [255, 64, 32, 255],
                2,
                &format!("conserv_raster ON pixel ({tx},{ty})"),
            );
        }
        // Far background pixel must remain untouched black
        assert_rgba_near(
            read_rgba8(on_bytes, pitch_sz, 0, 0),
            [0, 0, 0, 255],
            0,
            "conserv_raster ON background (0,0)",
        );
    }

    // Verify 4x MSAA AlphaToCoverageEnable
    let mut band0_lit = 0usize;
    let mut band1_sum_r = 0u64;
    let mut band1_count = 0u64;
    let mut band2_exact = 0usize;
    let mut band3_exact = 0usize;
    for y in 0..H {
        for x in 0..W {
            let px = read_rgba8(a2c_bytes, pitch_sz, x, y);
            if x < 16 {
                if px[0] != 0 || px[1] != 0 || px[2] != 0 {
                    band0_lit += 1;
                }
            } else if x < 32 {
                band1_sum_r += u64::from(px[0]);
                band1_count += 1;
                // Partial coverage should never be 0 or 255 on every pixel; R == G == B
                assert!(
                    px[0].abs_diff(px[1]) <= 1 && px[0].abs_diff(px[2]) <= 1,
                    "A2C band1 ({x},{y}) expected gray, got {px:?}"
                );
            } else if x < 48 {
                if px == [255, 255, 255, 255] {
                    band2_exact += 1;
                }
            } else if px == [0, 255, 0, 255] {
                band3_exact += 1;
            }
        }
    }
    let band1_avg_r = band1_sum_r as f64 / band1_count as f64;
    eprintln!(
        "[entry737] {label} A2C: band0_lit={band0_lit}/1024 band1_avg_r={band1_avg_r:.2} band2_exact={band2_exact}/1024 band3_exact={band3_exact}/1024"
    );
    assert_eq!(band0_lit, 0, "A2C alpha=0.0 band must have 0 lit pixels");
    assert!(
        (110.0..=146.0).contains(&band1_avg_r),
        "A2C alpha=0.5 band should average ~127.5 (2/4 samples), got {band1_avg_r:.2}"
    );
    assert_eq!(
        band2_exact, 1024,
        "A2C alpha=1.0 white band must cover all 1024 pixels"
    );
    assert_eq!(
        band3_exact, 1024,
        "A2C alpha=1.0 green band must cover all 1024 pixels"
    );

    // Verify 4x MSAA explicit SampleMask (0x1, 0x3, 0x7, 0x5+0xA)
    let mut mask_ok = [0usize; 4];
    for y in 0..H {
        for x in 0..W {
            let px = read_rgba8(mask_bytes, pitch_sz, x, y);
            let band = (x / 16) as usize;
            let expected = match band {
                0 => [64, 0, 0, 255],
                1 => [0, 128, 0, 255],
                2 => [0, 0, 191, 255],
                _ => [128, 0, 128, 255],
            };
            assert_rgba_near(
                px,
                expected,
                2,
                &format!("SampleMask band={band} pixel ({x},{y})"),
            );
            mask_ok[band] += 1;
        }
    }
    assert_eq!(
        mask_ok,
        [1024, 1024, 1024, 1024],
        "SampleMask all 4 bands must match 1024/1024 pixels"
    );

    cleanup_and_check_leaks(&mut exec, &res_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Layered SV_RenderTargetArrayIndex (6 slices in 1 draw) +
//         Multi-Viewport SV_ViewportArrayIndex (4 quadrants in 1 draw)
// ============================================================================

#[test]
fn entry737_layered_rt_array_index_and_multi_viewport_index() {
    let _guard = gpu_test_lock();
    let label = "layered_rt_and_multi_viewport";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };
    if !caps.geometry_shader {
        eprintln!(
            "[entry737 skip] {label}: adapter `{}` lacks geometryShader",
            caps.device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let passthrough_vs = r#"
struct VSOut {
    float4 pos : SV_Position;
    uint idx : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    o.pos = float4(0.0, 0.0, 0.5, 1.0);
    o.idx = vid;
    return o;
}
"#;

    // GS emitting 1 fullscreen triangle per point vertex, routed via SV_RenderTargetArrayIndex
    let layered_gs = r#"
struct GSIn {
    float4 pos : SV_Position;
    uint idx : TEXCOORD0;
};
struct GSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
    uint rt_idx : SV_RenderTargetArrayIndex;
};
[maxvertexcount(3)]
void main(point GSIn inp[1], inout TriangleStream<GSOut> stream) {
    uint layer = inp[0].idx;
    float4 color = float4(1.0, 0.0, 0.0, 1.0);
    if (layer == 1u) { color = float4(0.0, 1.0, 0.0, 1.0); }
    else if (layer == 2u) { color = float4(0.0, 0.0, 1.0, 1.0); }
    else if (layer == 3u) { color = float4(1.0, 1.0, 0.0, 1.0); }
    else if (layer == 4u) { color = float4(0.0, 1.0, 1.0, 1.0); }
    else if (layer == 5u) { color = float4(1.0, 0.0, 1.0, 1.0); }

    GSOut v0; v0.pos = float4(-1.0, -1.0, 0.5, 1.0); v0.col = color; v0.rt_idx = layer;
    GSOut v1; v1.pos = float4( 3.0, -1.0, 0.5, 1.0); v1.col = color; v1.rt_idx = layer;
    GSOut v2; v2.pos = float4(-1.0,  3.0, 0.5, 1.0); v2.col = color; v2.rt_idx = layer;
    stream.Append(v0);
    stream.Append(v1);
    stream.Append(v2);
    stream.RestartStrip();
}
"#;

    // GS emitting 1 fullscreen triangle per point vertex, routed via SV_ViewportArrayIndex
    let multivp_gs = r#"
struct GSIn {
    float4 pos : SV_Position;
    uint idx : TEXCOORD0;
};
struct GSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
    uint vp_idx : SV_ViewportArrayIndex;
};
[maxvertexcount(3)]
void main(point GSIn inp[1], inout TriangleStream<GSOut> stream) {
    uint vp = inp[0].idx;
    float4 color = float4(1.0, 0.2, 0.2, 1.0);
    if (vp == 1u) { color = float4(0.2, 1.0, 0.2, 1.0); }
    else if (vp == 2u) { color = float4(0.2, 0.2, 1.0, 1.0); }
    else if (vp == 3u) { color = float4(1.0, 1.0, 0.2, 1.0); }

    GSOut v0; v0.pos = float4(-1.0, -1.0, 0.5, 1.0); v0.col = color; v0.vp_idx = vp;
    GSOut v1; v1.pos = float4( 3.0, -1.0, 0.5, 1.0); v1.col = color; v1.vp_idx = vp;
    GSOut v2; v2.pos = float4(-1.0,  3.0, 0.5, 1.0); v2.col = color; v2.vp_idx = vp;
    stream.Append(v0);
    stream.Append(v1);
    stream.Append(v2);
    stream.RestartStrip();
}
"#;

    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PSIn inp) : SV_Target0 {
    return inp.col;
}
"#;

    let (vs_spv, _) = compile_hlsl_stage(
        "e737_t2_vs.hlsl",
        passthrough_vs,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (layered_gs_spv, _) = compile_hlsl_stage(
        "e737_t2_layered_gs.hlsl",
        layered_gs,
        "main",
        "gs_5_0",
        ShaderStage::Geometry,
        0,
    );
    let (multivp_gs_spv, _) = compile_hlsl_stage(
        "e737_t2_multivp_gs.hlsl",
        multivp_gs,
        "main",
        "gs_5_0",
        ShaderStage::Geometry,
        0,
    );
    let (ps_spv, _) = compile_hlsl_stage(
        "e737_t2_ps.hlsl",
        ps_hlsl,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const LAYER_W: u32 = 32;
    const LAYER_H: u32 = 32;
    const SLICES: u32 = 6;
    let layer_pitch = aligned_pitch(LAYER_W * 4);
    let layer_slice_bytes = u64::from(layer_pitch) * u64::from(LAYER_H);

    const VP_W: u32 = 64;
    const VP_H: u32 = 64;
    let vp_pitch = aligned_pitch(VP_W * 4);
    let vp_rb_bytes = u64::from(vp_pitch) * u64::from(VP_H);

    const TEX_ARRAY: u64 = 2001;
    const RT_MULTIVP: u64 = 2002;
    const RB_SLICE_BASE: u64 = 2010; // 2010..2016
    const RB_MULTIVP: u64 = 2020;

    let mut res_ids = vec![TEX_ARRAY, RT_MULTIVP, RB_MULTIVP];
    let mut specs = vec![
        make_tex2d_array_spec(
            TEX_ARRAY,
            LAYER_W,
            LAYER_H,
            SLICES,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        make_tex2d_spec(RT_MULTIVP, VP_W, VP_H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(RB_MULTIVP, vp_rb_bytes, false, true),
    ];
    let mut readback_targets = Vec::new();
    for s in 0..SLICES {
        let rb_id = RB_SLICE_BASE + u64::from(s);
        res_ids.push(rb_id);
        readback_targets.push((rb_id, layer_slice_bytes as usize));
        specs.push(make_buffer_spec(rb_id, layer_slice_bytes, false, true));
    }
    if caps.multi_viewport {
        readback_targets.push((RB_MULTIVP, vp_rb_bytes as usize));
    }

    const PSO_LAYERED: u64 = 2101;
    const PSO_MULTIVP: u64 = 2102;

    let gfx_psos = vec![
        base_gfx_pso(
            PSO_LAYERED,
            vs_spv.clone(),
            Some(layered_gs_spv),
            ps_spv.clone(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        base_gfx_pso(
            PSO_MULTIVP,
            vs_spv,
            Some(multivp_gs_spv),
            ps_spv,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
    ];

    let mut cmds = vec![
        // ---- Pass 1: Single draw call rendering 6 distinct colors into 6 slices ----
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_ARRAY,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: SLICES,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: TEX_ARRAY,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: SLICES,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, LAYER_W as f32, LAYER_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, LAYER_W as i32, LAYER_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_LAYERED,
            bindings: Vec::new(),
            vertex_count: SLICES,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_ARRAY,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
    ];

    for s in 0..SLICES {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_SLICE_BASE + u64::from(s),
            dst_offset: 0,
            row_pitch: layer_pitch,
            width: LAYER_W,
            height: LAYER_H,
            src_tex_id: TEX_ARRAY,
            src_mip: 0,
            src_array_slice: s,
        });
    }

    if caps.multi_viewport {
        // ---- Pass 2: Single draw call rendering 4 distinct colors into 4 quadrant viewports ----
        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_MULTIVP,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_MULTIVP, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![
                [0.0, 0.0, 32.0, 32.0, 0.0, 1.0],   // VP 0: top-left
                [32.0, 0.0, 32.0, 32.0, 0.0, 1.0],  // VP 1: top-right
                [0.0, 32.0, 32.0, 32.0, 0.0, 1.0],  // VP 2: bottom-left
                [32.0, 32.0, 32.0, 32.0, 0.0, 1.0], // VP 3: bottom-right
            ]),
            D3d12ExecCommand::SetScissors(vec![
                [0, 0, 32, 32],
                [32, 0, 64, 32],
                [0, 32, 32, 64],
                [32, 32, 64, 64],
            ]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_MULTIVP,
                bindings: Vec::new(),
                vertex_count: 4,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            barrier_cmd(
                RT_MULTIVP,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_MULTIVP,
                dst_offset: 0,
                row_pitch: vp_pitch,
                width: VP_W,
                height: VP_H,
                src_tex_id: RT_MULTIVP,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    let res = exec
        .execute_batch(&specs, &[], &readback_targets, &gfx_psos, &[], &cmds, None)
        .expect("execute_batch layered_rt + multi_viewport");

    let expected_slice_colors: [[u8; 4]; 6] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [0, 255, 255, 255],
        [255, 0, 255, 255],
    ];
    for (s, &exp_col) in expected_slice_colors.iter().enumerate() {
        let slice_bytes = find_rb(&res.readback_buffers, RB_SLICE_BASE + s as u64);
        for y in 0..LAYER_H {
            for x in 0..LAYER_W {
                let px = read_rgba8(slice_bytes, layer_pitch as usize, x, y);
                assert_rgba_near(px, exp_col, 1, &format!("slice {s} pixel ({x},{y})"));
            }
        }
    }
    eprintln!(
        "[entry737] {label} ({}): verified all 6 Texture2DArray slices (6 x 1024/1024 exact pixels) in 1 draw call",
        caps.device_name
    );

    if caps.multi_viewport {
        let vp_bytes = find_rb(&res.readback_buffers, RB_MULTIVP);
        let expected_quad_colors: [[u8; 4]; 4] = [
            [255, 51, 51, 255],
            [51, 255, 51, 255],
            [51, 51, 255, 255],
            [255, 255, 51, 255],
        ];
        for y in 0..VP_H {
            for x in 0..VP_W {
                let q = usize::from(x >= 32) + usize::from(y >= 32) * 2;
                let px = read_rgba8(vp_bytes, vp_pitch as usize, x, y);
                assert_rgba_near(
                    px,
                    expected_quad_colors[q],
                    2,
                    &format!("multi-viewport quadrant {q} pixel ({x},{y})"),
                );
            }
        }
        eprintln!(
            "[entry737] {label} ({}): verified all 4 SV_ViewportArrayIndex quadrants (4 x 1024/1024 exact pixels) in 1 draw call",
            caps.device_name
        );
    }

    cleanup_and_check_leaks(&mut exec, &res_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: BC1_UNORM, BC3_UNORM, BC4_UNORM, BC5_UNORM, and BC6H_UF16
//         4x4-aligned sub-box CopyTextureRegion update + PS sampling
// ============================================================================

fn write_bits_le(buf: &mut [u8], bit_offset: usize, num_bits: usize, value: u32) {
    for i in 0..num_bits {
        if ((value >> i) & 1) != 0 {
            let bit = bit_offset + i;
            buf[bit / 8] |= 1u8 << (bit % 8);
        }
    }
}

fn encode_bc1_opaque_solid(rgb565: u16) -> [u8; 8] {
    // Ensure c0 > c1 for 4-color opaque mode; index 0 -> c0, alpha = 255.
    let c0 = rgb565.max(1);
    let c1 = 0u16;
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    // All 16 2-bit indices = 0 -> selects c0.
    out
}

fn encode_bc1_transparent_solid() -> [u8; 8] {
    // c0 <= c1 -> 3-color + 1-bit transparent mode; index 3 (0b11) -> (0, 0, 0, 0).
    [0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]
}

fn encode_bc4_solid(v: u8) -> [u8; 8] {
    // a0 = v, a1 = 0, all 3-bit indices = 0 -> selects a0 exactly.
    [v, 0, 0, 0, 0, 0, 0, 0]
}

fn encode_bc3_solid(rgb565: u16, alpha: u8) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&encode_bc4_solid(alpha));
    out[8..16].copy_from_slice(&encode_bc1_opaque_solid(rgb565));
    out
}

fn encode_bc5_solid(r: u8, g: u8) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&encode_bc4_solid(r));
    out[8..16].copy_from_slice(&encode_bc4_solid(g));
    out
}

fn bc6h_uf16_unquant10(e: u32) -> f32 {
    let unq = if e == 0 {
        0
    } else if e == 0x3FF {
        0xFFFF
    } else {
        (e << 6) + 0x20
    };
    let finished = ((unq * 31) >> 6) as u16;
    f16_bits_to_f32(finished)
}

fn encode_bc6h_uf16_solid(r10: u32, g10: u32, b10: u32) -> ([u8; 16], [f32; 4]) {
    let mut block = [0u8; 16];
    write_bits_le(&mut block, 0, 5, 0b00011); // Mode 11 (1-region, direct 10-bit endpoints)
    write_bits_le(&mut block, 5, 10, r10);
    write_bits_le(&mut block, 15, 10, g10);
    write_bits_le(&mut block, 25, 10, b10);
    write_bits_le(&mut block, 35, 10, r10);
    write_bits_le(&mut block, 45, 10, g10);
    write_bits_le(&mut block, 55, 10, b10);
    let expected = [
        bc6h_uf16_unquant10(r10),
        bc6h_uf16_unquant10(g10),
        bc6h_uf16_unquant10(b10),
        1.0,
    ];
    (block, expected)
}

/// Packs 2x2 BC blocks (an 8x8 texture) with 256-byte aligned row pitch.
fn pack_2x2_bc_blocks(blocks: &[&[u8]; 4], block_bytes: usize) -> (Vec<u8>, u32) {
    let row_pitch = aligned_pitch((block_bytes * 2) as u32);
    let mut buf = vec![0u8; row_pitch as usize * 2];
    // Row 0: blocks[0] at (0,0), blocks[1] at (4,0)
    buf[0..block_bytes].copy_from_slice(blocks[0]);
    buf[block_bytes..block_bytes * 2].copy_from_slice(blocks[1]);
    // Row 1: blocks[2] at (0,4), blocks[3] at (4,4)
    let r1 = row_pitch as usize;
    buf[r1..r1 + block_bytes].copy_from_slice(blocks[2]);
    buf[r1 + block_bytes..r1 + block_bytes * 2].copy_from_slice(blocks[3]);
    (buf, row_pitch)
}

/// Packs a single 4x4 BC block with 256-byte aligned row pitch.
fn pack_1x1_bc_block(block: &[u8]) -> (Vec<u8>, u32) {
    let row_pitch = aligned_pitch(block.len() as u32);
    let mut buf = vec![0u8; row_pitch as usize];
    buf[0..block.len()].copy_from_slice(block);
    (buf, row_pitch)
}

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: D3D12_ADDR_CLAMP,
        address_v: D3D12_ADDR_CLAMP,
        address_w: D3D12_ADDR_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 0.0,
    }
}

#[test]
fn entry737_bc1_bc3_bc4_bc5_bc6h_subbox_copy_and_sampling() {
    let _guard = gpu_test_lock();
    let label = "bc1_bc3_bc4_bc5_bc6h_subbox";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    let fs_vs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5, 1.0);
    o.uv = uv;
    return o;
}
"#;
    let sample_ps_hlsl = r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_smp : register(s0);
struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PSIn inp) : SV_Target0 {
    return g_tex.SampleLevel(g_smp, inp.uv, 0.0);
}
"#;

    let (vs_spv, _) = compile_hlsl_stage(
        "e737_t3_vs.hlsl",
        fs_vs_hlsl,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "e737_t3_ps.hlsl",
        sample_ps_hlsl,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let tex_spv_binding = find_binding(&ps_bindings, 1, 0);
    let smp_spv_binding = find_binding(&ps_bindings, 3, 0);

    const PSO_SAMPLE_RGBA8: u64 = 3101;
    const PSO_SAMPLE_RGBA16F: u64 = 3102;
    let gfx_psos = vec![
        base_gfx_pso(
            PSO_SAMPLE_RGBA8,
            vs_spv.clone(),
            None,
            ps_spv.clone(),
            ps_bindings.clone(),
            Vec::new(),
            Vec::new(),
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        base_gfx_pso(
            PSO_SAMPLE_RGBA16F,
            vs_spv,
            None,
            ps_spv,
            ps_bindings,
            Vec::new(),
            Vec::new(),
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ),
    ];

    // Pre-encoded 4x4 blocks for all 5 BC formats.
    // For each 8x8 texture (2x2 blocks):
    // - Initial upload fills all 4 blocks: [B0, dummy, B2, dummy]
    // - Sub-box CopyBufferToTexture updates top-right 4x4 block at (4, 0) -> B1
    // - Sub-box CopyTextureToTextureRegion copies a 4x4 staging BC texture into (4, 4) -> B3
    let bc1_b0 = encode_bc1_opaque_solid(0xF800); // Red (255, 0, 0, 255)
    let bc1_b1 = encode_bc1_opaque_solid(0x07E0); // Green (0, 255, 0, 255)
    let bc1_b2 = encode_bc1_opaque_solid(0x001F); // Blue (0, 0, 255, 255)
    let bc1_b3 = encode_bc1_transparent_solid(); // Transparent (0, 0, 0, 0)
    let bc1_dummy = encode_bc1_opaque_solid(0xFFFF);

    let bc3_b0 = encode_bc3_solid(0xF800, 64); // (255, 0, 0, 64)
    let bc3_b1 = encode_bc3_solid(0x07E0, 128); // (0, 255, 0, 128)
    let bc3_b2 = encode_bc3_solid(0x001F, 192); // (0, 0, 255, 192)
    let bc3_b3 = encode_bc3_solid(0xFFE0, 255); // (255, 255, 0, 255)
    let bc3_dummy = encode_bc3_solid(0xFFFF, 10);

    let bc4_b0 = encode_bc4_solid(40);
    let bc4_b1 = encode_bc4_solid(120);
    let bc4_b2 = encode_bc4_solid(200);
    let bc4_b3 = encode_bc4_solid(255);
    let bc4_dummy = encode_bc4_solid(10);

    let bc5_b0 = encode_bc5_solid(32, 224);
    let bc5_b1 = encode_bc5_solid(96, 160);
    let bc5_b2 = encode_bc5_solid(192, 64);
    let bc5_b3 = encode_bc5_solid(255, 128);
    let bc5_dummy = encode_bc5_solid(10, 10);

    let (bc6_b0, bc6_exp0) = encode_bc6h_uf16_solid(480, 0, 0); // HDR red
    let (bc6_b1, bc6_exp1) = encode_bc6h_uf16_solid(0, 560, 0); // HDR green (> 1.0)
    let (bc6_b2, bc6_exp2) = encode_bc6h_uf16_solid(0, 0, 600); // HDR blue (> 1.0)
    let (bc6_b3, bc6_exp3) = encode_bc6h_uf16_solid(540, 512, 480); // HDR multi-channel
    let (bc6_dummy, _) = encode_bc6h_uf16_solid(10, 10, 10);

    struct BcCase<'a> {
        dxgi_format: u32,
        is_hdr: bool,
        block_bytes: usize,
        init_blocks: [&'a [u8]; 4],
        subbox_buf_block: &'a [u8],
        subbox_tex_block: &'a [u8],
    }

    let cases = [
        BcCase {
            dxgi_format: DXGI_FORMAT_BC1_UNORM,
            is_hdr: false,
            block_bytes: 8,
            init_blocks: [&bc1_b0, &bc1_dummy, &bc1_b2, &bc1_dummy],
            subbox_buf_block: &bc1_b1,
            subbox_tex_block: &bc1_b3,
        },
        BcCase {
            dxgi_format: DXGI_FORMAT_BC3_UNORM,
            is_hdr: false,
            block_bytes: 16,
            init_blocks: [&bc3_b0, &bc3_dummy, &bc3_b2, &bc3_dummy],
            subbox_buf_block: &bc3_b1,
            subbox_tex_block: &bc3_b3,
        },
        BcCase {
            dxgi_format: DXGI_FORMAT_BC4_UNORM,
            is_hdr: false,
            block_bytes: 8,
            init_blocks: [&bc4_b0, &bc4_dummy, &bc4_b2, &bc4_dummy],
            subbox_buf_block: &bc4_b1,
            subbox_tex_block: &bc4_b3,
        },
        BcCase {
            dxgi_format: DXGI_FORMAT_BC5_UNORM,
            is_hdr: false,
            block_bytes: 16,
            init_blocks: [&bc5_b0, &bc5_dummy, &bc5_b2, &bc5_dummy],
            subbox_buf_block: &bc5_b1,
            subbox_tex_block: &bc5_b3,
        },
        BcCase {
            dxgi_format: DXGI_FORMAT_BC6H_UF16,
            is_hdr: true,
            block_bytes: 16,
            init_blocks: [&bc6_b0, &bc6_dummy, &bc6_b2, &bc6_dummy],
            subbox_buf_block: &bc6_b1,
            subbox_tex_block: &bc6_b3,
        },
    ];

    const TEX_W: u32 = 8;
    const TEX_H: u32 = 8;
    const RT_W: u32 = 16;
    const RT_H: u32 = 16;
    let pitch_rgba8 = aligned_pitch(RT_W * 4);
    let pitch_rgba16f = aligned_pitch(RT_W * 8);

    let mut specs = Vec::new();
    let mut uploads_owned: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut cmds = Vec::new();
    let mut readback_targets = Vec::new();
    let mut res_ids = Vec::new();

    for (idx, case) in cases.iter().enumerate() {
        let base = 3200 + (idx as u64) * 16;
        let tex_id = base;
        let stage_tex_id = base + 1;
        let rt_id = base + 2;
        let up_full_id = base + 3;
        let up_sub_buf_id = base + 4;
        let up_sub_tex_id = base + 5;
        let rb_id = base + 6;

        let (full_data, full_pitch) = pack_2x2_bc_blocks(&case.init_blocks, case.block_bytes);
        let (sub_buf_data, sub_buf_pitch) = pack_1x1_bc_block(case.subbox_buf_block);
        let (sub_tex_data, sub_tex_pitch) = pack_1x1_bc_block(case.subbox_tex_block);

        let rt_fmt = if case.is_hdr {
            DXGI_FORMAT_R16G16B16A16_FLOAT
        } else {
            DXGI_FORMAT_R8G8B8A8_UNORM
        };
        let rt_pitch = if case.is_hdr {
            pitch_rgba16f
        } else {
            pitch_rgba8
        };
        let rt_rb_bytes = u64::from(rt_pitch) * u64::from(RT_H);

        res_ids.extend([
            tex_id,
            stage_tex_id,
            rt_id,
            up_full_id,
            up_sub_buf_id,
            up_sub_tex_id,
            rb_id,
        ]);
        readback_targets.push((rb_id, rt_rb_bytes as usize));

        specs.extend([
            make_tex2d_spec(tex_id, TEX_W, TEX_H, case.dxgi_format, false),
            make_tex2d_spec(stage_tex_id, 4, 4, case.dxgi_format, false),
            make_tex2d_spec(rt_id, RT_W, RT_H, rt_fmt, true),
            make_buffer_spec(up_full_id, full_data.len() as u64, true, false),
            make_buffer_spec(up_sub_buf_id, sub_buf_data.len() as u64, true, false),
            make_buffer_spec(up_sub_tex_id, sub_tex_data.len() as u64, true, false),
            make_buffer_spec(rb_id, rt_rb_bytes, false, true),
        ]);
        uploads_owned.push((up_full_id, full_data));
        uploads_owned.push((up_sub_buf_id, sub_buf_data));
        uploads_owned.push((up_sub_tex_id, sub_tex_data));

        let pso_id = if case.is_hdr {
            PSO_SAMPLE_RGBA16F
        } else {
            PSO_SAMPLE_RGBA8
        };

        cmds.extend([
            // 1. Upload initial 8x8 BC texture
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: tex_id,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: up_full_id,
                src_offset: 0,
                row_pitch: full_pitch,
                width: TEX_W,
                height: TEX_H,
                depth: 1,
            },
            // 2. 4x4-aligned sub-box CopyBufferToTexture update at (4, 0)
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: tex_id,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 4,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: up_sub_buf_id,
                src_offset: 0,
                row_pitch: sub_buf_pitch,
                width: 4,
                height: 4,
                depth: 1,
            },
            // 3. Upload 4x4 staging BC texture and 4x4-aligned CopyTextureToTextureRegion to (4, 4)
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: stage_tex_id,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: up_sub_tex_id,
                src_offset: 0,
                row_pitch: sub_tex_pitch,
                width: 4,
                height: 4,
                depth: 1,
            },
            barrier_cmd(
                stage_tex_id,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToTextureRegion {
                dst_id: tex_id,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [4, 4, 0],
                src_id: stage_tex_id,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [0, 0, 0],
                extent: [4, 4, 1],
            },
            barrier_cmd(
                tex_id,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ),
            // 4. Sample into 16x16 RT (each 4x4 BC block maps to an 8x8 quadrant of RT)
            D3d12ExecCommand::ClearRtv {
                resource_id: rt_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: tex_spv_binding,
                        kind: 1,
                        stages: SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::texture_srv_2d(tex_id, 0, 1),
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: smp_spv_binding,
                        kind: 3,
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
                rt_id,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: rt_pitch,
                width: RT_W,
                height: RT_H,
                src_tex_id: rt_id,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    let upload_slices: Vec<(u64, &[u8])> = uploads_owned
        .iter()
        .map(|(id, data)| (*id, data.as_slice()))
        .collect();

    let res = exec
        .execute_batch(
            &specs,
            &upload_slices,
            &readback_targets,
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch bc formats");

    // Verify all 4 quadrants (256/256 pixels) for each of the 4 UNORM BC formats
    let expected_unorm: [(&str, [[u8; 4]; 4]); 4] = [
        (
            "BC1_UNORM",
            [
                [255, 0, 0, 255],
                [0, 255, 0, 255],
                [0, 0, 255, 255],
                [0, 0, 0, 0],
            ],
        ),
        (
            "BC3_UNORM",
            [
                [255, 0, 0, 64],
                [0, 255, 0, 128],
                [0, 0, 255, 192],
                [255, 255, 0, 255],
            ],
        ),
        (
            "BC4_UNORM",
            [
                [40, 0, 0, 255],
                [120, 0, 0, 255],
                [200, 0, 0, 255],
                [255, 0, 0, 255],
            ],
        ),
        (
            "BC5_UNORM",
            [
                [32, 224, 0, 255],
                [96, 160, 0, 255],
                [192, 64, 0, 255],
                [255, 128, 0, 255],
            ],
        ),
    ];

    for (idx, (fmt_name, exp_quads)) in expected_unorm.iter().enumerate() {
        let rb_id = 3200 + (idx as u64) * 16 + 6;
        let rb = find_rb(&res.readback_buffers, rb_id);
        for y in 0..RT_H {
            for x in 0..RT_W {
                let q = usize::from(x >= 8) + usize::from(y >= 8) * 2;
                let px = read_rgba8(rb, pitch_rgba8 as usize, x, y);
                assert_rgba_near(
                    px,
                    exp_quads[q],
                    1,
                    &format!("{fmt_name} quadrant {q} pixel ({x},{y})"),
                );
            }
        }
        eprintln!(
            "[entry737] {label} ({}): {fmt_name} verified 256/256 decoded texels (init + sub-box buf + sub-box tex)",
            caps.device_name
        );
    }

    // Verify BC6H_UF16 HDR decoded values in RGBA16F RT
    let bc6_rb_id = 3200 + 4 * 16 + 6;
    let bc6_rb = find_rb(&res.readback_buffers, bc6_rb_id);
    let bc6_expected = [bc6_exp0, bc6_exp1, bc6_exp2, bc6_exp3];
    assert!(
        bc6_exp1[1] > 1.0 && bc6_exp2[2] > 1.0,
        "BC6H test must exercise HDR values > 1.0 (got g={:.3}, b={:.3})",
        bc6_exp1[1],
        bc6_exp2[2]
    );
    for y in 0..RT_H {
        for x in 0..RT_W {
            let q = usize::from(x >= 8) + usize::from(y >= 8) * 2;
            let px = read_rgba16f(bc6_rb, pitch_rgba16f as usize, x, y);
            let exp = bc6_expected[q];
            for c in 0..4 {
                let tol = (exp[c].abs() * 0.02).max(0.01);
                let diff = (px[c] - exp[c]).abs();
                assert!(
                    diff <= tol,
                    "BC6H_UF16 quadrant {q} pixel ({x},{y}) ch {c}: actual={:.4} expected={:.4} (tol={:.4})",
                    px[c],
                    exp[c],
                    tol
                );
            }
        }
    }
    eprintln!(
        "[entry737] {label} ({}): BC6H_UF16 verified 256/256 HDR texels (g={:.3}, b={:.3})",
        caps.device_name, bc6_exp1[1], bc6_exp2[2]
    );

    cleanup_and_check_leaks(&mut exec, &res_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
