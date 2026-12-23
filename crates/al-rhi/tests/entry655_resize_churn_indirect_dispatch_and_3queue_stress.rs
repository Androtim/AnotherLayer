//! Entry #655: Live dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. 10-step rapid RT/DSV resize and format churn (`64x64`, `1920x1080`, `320x180`, `1280x720`
//!    across `RGBA8_UNORM`, `RGBA16_FLOAT`, and `D32_FLOAT`): renders with active depth testing
//!    (near quad drawn before far fullscreen triangle), reads back all 4 corners and the center
//!    pixel on every step, destroys previous targets, and verifies zero VRAM/slab leaks.
//! 2. Multi-argument `ExecuteIndirect` `Dispatch` (`SetRootConstants` + `Dispatch`) with padded
//!    stride, `AppendStructuredBuffer` UAV counter, and optional GPU `count_buf_id` clamping:
//!    drives 4 indirect compute dispatches from one indirect buffer where each record changes
//!    inline root constants (slot offset, tag, count), verifying exact counter value, exact
//!    output slots, sentinel preservation, and exact appended records.
//! 3. 32-wave 3-queue (`Copy` -> `Compute` -> `Graphics`) timeline-fence ping-pong stress:
//!    uploads wave payloads on `Copy`, transforms on `Compute`, samples/renders on `Graphics`,
//!    hands off via explicit timeline fence waits/signals, reads back every 8th wave + final wave
//!    with bit-exact verification, and checks zero leaked slabs/bytes on teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecIndirectArg, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry655")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry655_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, String, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry655 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let name = info.device_name.clone();
    eprintln!(
        "[entry655] {label}: adapter=`{name}` vendor=0x{:04x} device=0x{:04x} discrete={}",
        info.vendor_id, info.device_id, info.is_discrete,
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, name, cache_dir))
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
        out.extend_from_slice(list);
    }
    out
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
    let (opt, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
        .spirv_binding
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

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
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
        ps_spirv: Some(ps_spirv),
        bindings,
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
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

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut e = -14i32;
        let mut f = frac;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let f_exp = (e + 127) as u32;
        f32::from_bits((sign << 31) | (f_exp << 23) | (f << 13))
    } else if exp == 31 {
        f32::from_bits((sign << 31) | (0xFF << 23) | (frac << 13))
    } else {
        let f_exp = (exp - 15 + 127) as u32;
        f32::from_bits((sign << 31) | (f_exp << 23) | (frac << 13))
    }
}

fn read_px_f32(buf: &[u8], row_pitch: usize, x: u32, y: u32, dxgi_format: u32) -> [f32; 4] {
    match dxgi_format {
        DXGI_FORMAT_R8G8B8A8_UNORM => {
            let off = y as usize * row_pitch + x as usize * 4;
            [
                buf[off] as f32 / 255.0,
                buf[off + 1] as f32 / 255.0,
                buf[off + 2] as f32 / 255.0,
                buf[off + 3] as f32 / 255.0,
            ]
        }
        DXGI_FORMAT_R16G16B16A16_FLOAT => {
            let off = y as usize * row_pitch + x as usize * 8;
            [
                f16_to_f32(u16::from_le_bytes([buf[off], buf[off + 1]])),
                f16_to_f32(u16::from_le_bytes([buf[off + 2], buf[off + 3]])),
                f16_to_f32(u16::from_le_bytes([buf[off + 4], buf[off + 5]])),
                f16_to_f32(u16::from_le_bytes([buf[off + 6], buf[off + 7]])),
            ]
        }
        other => panic!("unsupported readback format {other}"),
    }
}

fn assert_rgba_f32_close(got: [f32; 4], exp: [f32; 4], tol: f32, label: &str) {
    for c in 0..4 {
        let diff = (got[c] - exp[c]).abs();
        assert!(
            diff <= tol,
            "{label} channel {c} mismatch: got={got:?} exp={exp:?} diff={diff} tol={tol}"
        );
    }
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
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
    if !ids.is_empty() {
        let _ = exec.evict_resources(ids);
    }

    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry655 leaks] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        exec.tracked_allocated_bytes(),
        exec.recycled_slab_stats(),
    );
    assert_eq!(
        exec.recycled_slab_stats(),
        (0, 0),
        "{label}: recycled slabs leaked"
    );
    assert_eq!(
        exec.tracked_allocated_bytes(),
        0,
        "{label}: tracked bytes leaked"
    );
    assert_eq!(ring.active_slab_count, 0, "{label}: active_slabs leaked");
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident_bytes leaked"
    );
    assert_eq!(ring.pending_res_destroys, 0, "{label}: pending_res leaked");
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending_slabs leaked"
    );
}

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(
        bytes.len() % 4,
        0,
        "byte slice length must be multiple of 4"
    );
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// ============================================================================
// Test 1: 10-step rapid RT/DSV resize and format churn with active depth test
// ============================================================================

#[test]
fn test_entry655_rt_dsv_10step_resize_and_format_churn() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("resize_churn") else {
        return;
    };

    // DrawRC holds (scale, depth, unused, unused) and (r, g, b, a).
    const VS_HLSL: &str = r#"
cbuffer DrawRC : register(b0) {
    float4 gParams;
    float4 gColor;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
VsOut main(uint vid : SV_VertexID) {
    // 6-vertex unit quad covering [-1, 1] x [-1, 1] scaled by gParams.x.
    float2 corners[6] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2(-1.0,  1.0),
        float2(-1.0,  1.0),
        float2( 1.0, -1.0),
        float2( 1.0,  1.0)
    };
    VsOut o;
    o.pos = float4(corners[vid] * gParams.x, gParams.y, 1.0);
    o.col = gColor;
    return o;
}
"#;

    const PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_opt("e655_churn_vs", VS_HLSL, "main", "vs_6_6", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e655_churn_ps",
        PS_HLSL,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let rc_binding = find_binding(&vs_b, 0, 0);
    let merged_b = merge_bindings(&[&vs_b, &ps_b]);

    let pso_rgba8 = make_gfx_pso(
        655_001,
        vs_spv.clone(),
        ps_spv.clone(),
        merged_b.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS,
    );
    let pso_fp16 = make_gfx_pso(
        655_002,
        vs_spv,
        ps_spv,
        merged_b,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS,
    );

    let steps: [(u32, u32, u32); 10] = [
        (64, 64, DXGI_FORMAT_R8G8B8A8_UNORM),
        (1920, 1080, DXGI_FORMAT_R8G8B8A8_UNORM),
        (320, 180, DXGI_FORMAT_R16G16B16A16_FLOAT),
        (1280, 720, DXGI_FORMAT_R16G16B16A16_FLOAT),
        (64, 64, DXGI_FORMAT_R16G16B16A16_FLOAT),
        (1920, 1080, DXGI_FORMAT_R16G16B16A16_FLOAT),
        (320, 180, DXGI_FORMAT_R8G8B8A8_UNORM),
        (1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM),
        (1920, 1080, DXGI_FORMAT_R8G8B8A8_UNORM),
        (1280, 720, DXGI_FORMAT_R16G16B16A16_FLOAT),
    ];

    let mut prev_ids: Vec<u64> = Vec::new();
    for (step, &(w, h, fmt)) in steps.iter().enumerate() {
        let rt_id = 655_100 + step as u64 * 3;
        let dsv_id = rt_id + 1;
        let rb_id = rt_id + 2;
        let bpp = if fmt == DXGI_FORMAT_R16G16B16A16_FLOAT {
            8u32
        } else {
            4u32
        };
        let pitch = aligned_pitch(w * bpp);
        let rb_bytes = u64::from(pitch) * u64::from(h);
        let pso_id = if fmt == DXGI_FORMAT_R16G16B16A16_FLOAT {
            pso_fp16.id
        } else {
            pso_rgba8.id
        };

        // Exact dyadic values representable cleanly in both UNORM8 (scaled) and FP16.
        let s = (step + 1) as f32;
        let bg = [0.0, 0.0, 0.0, 1.0];
        let near_col = if fmt == DXGI_FORMAT_R16G16B16A16_FLOAT {
            [0.25 + s * 0.125, 0.5, 0.125 * s, 1.0]
        } else {
            [
                ((30 + step * 20) & 0xFF) as f32 / 255.0,
                ((200 - step * 10) & 0xFF) as f32 / 255.0,
                ((60 + step * 15) & 0xFF) as f32 / 255.0,
                1.0,
            ]
        };
        let far_col = if fmt == DXGI_FORMAT_R16G16B16A16_FLOAT {
            [0.125, 0.25 + s * 0.0625, 0.75 + s * 0.125, 1.0]
        } else {
            [
                ((210 - step * 12) & 0xFF) as f32 / 255.0,
                ((40 + step * 18) & 0xFF) as f32 / 255.0,
                ((220 - step * 8) & 0xFF) as f32 / 255.0,
                1.0,
            ]
        };

        let near_words = vec![
            0.5f32.to_bits(),
            0.25f32.to_bits(),
            0u32,
            0u32,
            near_col[0].to_bits(),
            near_col[1].to_bits(),
            near_col[2].to_bits(),
            near_col[3].to_bits(),
        ];
        let far_words = vec![
            1.0f32.to_bits(),
            0.75f32.to_bits(),
            0u32,
            0u32,
            far_col[0].to_bits(),
            far_col[1].to_bits(),
            far_col[2].to_bits(),
            far_col[3].to_bits(),
        ];

        let resources = vec![
            make_tex2d_spec(rt_id, w, h, fmt, false, true),
            make_tex2d_spec(dsv_id, w, h, DXGI_FORMAT_D32_FLOAT, true, false),
            make_buffer_spec(rb_id, rb_bytes, false, true),
        ];

        let gfx_psos: &[D3d12ExecGraphicsPsoSpec] = if step == 0 {
            &[pso_rgba8.clone(), pso_fp16.clone()]
        } else {
            &[]
        };

        // Draw near center quad FIRST (z=0.25), then far fullscreen quad SECOND (z=0.75).
        // Active D32_FLOAT LESS depth test must preserve near_col at center and draw far_col at corners.
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: rt_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: bg,
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: dsv_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 1.0,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                dsv: Some(D3d12ExecRenderTarget::mip(dsv_id, 0)),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: rc_binding,
                    kind: 0,
                    stages: SHADER_STAGE_VERTEX_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants { words: near_words },
                }],
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: rc_binding,
                    kind: 0,
                    stages: SHADER_STAGE_VERTEX_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants { words: far_words },
                }],
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: rt_id,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: pitch,
                width: w,
                height: h,
                src_tex_id: rt_id,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let batch = exec
            .execute_batch(
                &resources,
                &[],
                &[(rb_id, rb_bytes as usize)],
                gfx_psos,
                &[],
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("step {step} ({w}x{h} fmt={fmt}) failed: {e}"));
        assert_eq!(batch.draw_calls, 2);

        let img = find_rb(&batch.readback_buffers, rb_id);
        let rp = pitch as usize;
        let tol = if fmt == DXGI_FORMAT_R16G16B16A16_FLOAT {
            0.002
        } else {
            1.5 / 255.0
        };
        let corners = [
            (0u32, 0u32, "top-left"),
            (w - 1, 0, "top-right"),
            (0, h - 1, "bottom-left"),
            (w - 1, h - 1, "bottom-right"),
        ];
        for (cx, cy, cname) in corners {
            let got = read_px_f32(img, rp, cx, cy, fmt);
            assert_rgba_f32_close(
                got,
                far_col,
                tol,
                &format!("step {step} {w}x{h} fmt={fmt} {cname}"),
            );
        }
        let center = read_px_f32(img, rp, w / 2, h / 2, fmt);
        assert_rgba_f32_close(
            center,
            near_col,
            tol,
            &format!("step {step} {w}x{h} fmt={fmt} center"),
        );

        // Destroy previous targets after completing the new step's render & readback.
        for old_id in prev_ids.drain(..) {
            exec.destroy_resource(old_id);
        }
        exec.wait_all_pending_submissions()
            .expect("wait_all_pending_submissions between resize steps");
        exec.retire_completed();
        prev_ids.extend_from_slice(&[rt_id, dsv_id, rb_id]);
    }

    eprintln!(
        "[entry655 PASS] rt_dsv_10step_resize_churn on `{adapter_name}`: 10/10 steps depth-tested & verified"
    );
    cleanup_and_check_leaks(&mut exec, &prev_ids, "rt_dsv_10step_resize_churn");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Multi-argument ExecuteIndirect Dispatch (SetRootConstants + Dispatch)
//         with AppendStructuredBuffer UAV counter and count_buf_id clamping
// ============================================================================

#[test]
fn test_entry655_execute_indirect_dispatch_rootconst_and_uav_counter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("indirect_dispatch_rc") else {
        return;
    };

    const CS_HLSL: &str = r#"
cbuffer DispatchRC : register(b0) {
    uint gSlotOffset;
    uint gTag;
    uint gCount;
    uint gPad;
};
RWStructuredBuffer<uint4> gOut : register(u0);
AppendStructuredBuffer<uint4> gAppend : register(u1);

[numthreads(4, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx < gCount) {
        uint val = gTag ^ (idx * 0x01010001u + 0x1357u);
        uint4 rec = uint4(gSlotOffset + idx, gTag, val, idx);
        gOut[gSlotOffset + idx] = rec;
        gAppend.Append(rec);
    }
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e655_ei_cs", CS_HLSL, "CSMain", "cs_5_1", 0);
    let rc_b = find_binding(&cs_b, 0, 0);
    let out_b = find_binding(&cs_b, 4, 0);
    let app_b = find_binding(&cs_b, 4, 1);
    let ctr_b = find_binding(&cs_b, 9, 1);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 655_201,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    // 4 records with padded stride = 32 bytes (16B root constants + 12B Dispatch + 4B sentinel).
    const STRIDE: usize = 32;
    const SENTINEL: u32 = 0xCAFE_BABE;
    let records: [(u32, u32, u32, [u32; 3]); 4] = [
        (0, 0x1100_0001, 4, [1, 1, 1]),
        (4, 0x2200_0002, 7, [2, 1, 1]),
        (12, 0x3300_0003, 8, [2, 1, 1]),
        (20, 0x4400_0004, 5, [2, 1, 1]),
    ];
    let mut arg_bytes = vec![0u8; STRIDE * records.len()];
    for (i, &(slot_off, tag, count, groups)) in records.iter().enumerate() {
        let base = i * STRIDE;
        let words = [
            slot_off,
            tag,
            count,
            0u32,
            groups[0],
            groups[1],
            groups[2],
            0xDEAD_BEEFu32,
        ];
        for (w, &val) in words.iter().enumerate() {
            arg_bytes[base + w * 4..base + (w + 1) * 4].copy_from_slice(&val.to_le_bytes());
        }
    }
    let count_two_bytes = 2u32.to_le_bytes();

    const OUT_SLOTS: usize = 32;
    const OUT_BYTES: u64 = (OUT_SLOTS * 16) as u64;
    const APP_BYTES: u64 = (OUT_SLOTS * 16) as u64;
    const CTR_BYTES: u64 = 16;

    let mut sentinel_buf = Vec::with_capacity(OUT_BYTES as usize);
    for _ in 0..(OUT_BYTES as usize / 4) {
        sentinel_buf.extend_from_slice(&SENTINEL.to_le_bytes());
    }
    let zero_ctr = [0u8; CTR_BYTES as usize];

    let sig_args = vec![
        D3d12ExecIndirectArg::SetRootConstants {
            spirv_binding: rc_b,
            dest_offset_in_32bit_values: 0,
            num_32bit_values: 4,
        },
        D3d12ExecIndirectArg::Dispatch,
    ];

    const ARG_ID: u64 = 655_210;
    const CNT_ID: u64 = 655_211;
    const OUT_ID: u64 = 655_212;
    const APP_ID: u64 = 655_213;
    const CTR_ID: u64 = 655_214;
    const ALL_IDS: [u64; 5] = [ARG_ID, CNT_ID, OUT_ID, APP_ID, CTR_ID];

    let resources = vec![
        make_buffer_spec(ARG_ID, arg_bytes.len() as u64, true, false),
        make_buffer_spec(CNT_ID, 16, true, false),
        make_buffer_spec(OUT_ID, OUT_BYTES, true, true),
        make_buffer_spec(APP_ID, APP_BYTES, true, true),
        make_buffer_spec(CTR_ID, CTR_BYTES, true, true),
    ];

    let storage_slot = |binding: u32, res_id: u64, size: u64| D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 4,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    };
    let uav_bindings = vec![
        storage_slot(out_b, OUT_ID, OUT_BYTES),
        storage_slot(app_b, APP_ID, APP_BYTES),
        D3d12ExecBoundSlot {
            spirv_binding: ctr_b,
            kind: 9,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: CTR_ID,
                offset: 0,
                size: CTR_BYTES,
            },
        },
    ];

    // Pass 1: All 4 indirect dispatches (4 + 7 + 8 + 5 = 24 elements).
    let b1 = exec
        .execute_batch(
            &resources,
            &[
                (ARG_ID, &arg_bytes),
                (CNT_ID, &count_two_bytes),
                (OUT_ID, &sentinel_buf),
                (APP_ID, &sentinel_buf),
                (CTR_ID, &zero_ctr),
            ],
            &[
                (OUT_ID, OUT_BYTES as usize),
                (APP_ID, APP_BYTES as usize),
                (CTR_ID, 4),
            ],
            &[],
            std::slice::from_ref(&cs_pso),
            &[D3d12ExecCommand::ExecuteIndirect {
                pso_id: cs_pso.id,
                bindings: uav_bindings.clone(),
                args: sig_args.clone(),
                arg_buf_id: ARG_ID,
                arg_offset: 0,
                count_buf_id: None,
                count_offset: 0,
                max_count: 4,
                stride: STRIDE as u32,
            }],
            None,
        )
        .expect("entry655 indirect dispatch full batch");
    assert_eq!(b1.compute_dispatches, 4, "expected 4 emitted dispatches");

    let ctr_full = bytes_to_u32_vec(find_rb(&b1.readback_buffers, CTR_ID))[0];
    assert_eq!(ctr_full, 24, "expected 24 appended elements in full pass");

    let out_words = bytes_to_u32_vec(find_rb(&b1.readback_buffers, OUT_ID));
    let mut expected_slots = vec![[SENTINEL; 4]; OUT_SLOTS];
    let mut expected_set = BTreeSet::new();
    for &(slot_off, tag, count, _) in &records {
        for idx in 0..count {
            let val = tag ^ (idx.wrapping_mul(0x0101_0001).wrapping_add(0x1357));
            let rec = [slot_off + idx, tag, val, idx];
            expected_slots[(slot_off + idx) as usize] = rec;
            expected_set.insert(rec);
        }
    }
    for (slot, &exp) in expected_slots.iter().enumerate() {
        let got = [
            out_words[slot * 4],
            out_words[slot * 4 + 1],
            out_words[slot * 4 + 2],
            out_words[slot * 4 + 3],
        ];
        assert_eq!(got, exp, "full pass output slot {slot} mismatch");
    }

    let app_words = bytes_to_u32_vec(find_rb(&b1.readback_buffers, APP_ID));
    let mut got_app_set = BTreeSet::new();
    for i in 0..24 {
        let rec = [
            app_words[i * 4],
            app_words[i * 4 + 1],
            app_words[i * 4 + 2],
            app_words[i * 4 + 3],
        ];
        assert!(
            got_app_set.insert(rec),
            "duplicate appended record {rec:?} at index {i}"
        );
    }
    assert_eq!(got_app_set, expected_set, "appended record set mismatch");

    // Pass 2: GPU count_buf_id clamped to 2/4 records (4 + 7 = 11 elements).
    let b2 = exec
        .execute_batch(
            &[],
            &[
                (OUT_ID, &sentinel_buf),
                (APP_ID, &sentinel_buf),
                (CTR_ID, &zero_ctr),
            ],
            &[(OUT_ID, OUT_BYTES as usize), (CTR_ID, 4)],
            &[],
            &[],
            &[D3d12ExecCommand::ExecuteIndirect {
                pso_id: cs_pso.id,
                bindings: uav_bindings,
                args: sig_args,
                arg_buf_id: ARG_ID,
                arg_offset: 0,
                count_buf_id: Some(CNT_ID),
                count_offset: 0,
                max_count: 4,
                stride: STRIDE as u32,
            }],
            None,
        )
        .expect("entry655 indirect dispatch clamped batch");
    assert_eq!(b2.compute_dispatches, 2, "expected 2 clamped dispatches");
    let ctr_clamped = bytes_to_u32_vec(find_rb(&b2.readback_buffers, CTR_ID))[0];
    assert_eq!(
        ctr_clamped, 11,
        "expected 11 appended elements when clamped"
    );

    let out_clamped = bytes_to_u32_vec(find_rb(&b2.readback_buffers, OUT_ID));
    for slot in 0..OUT_SLOTS {
        let got = [
            out_clamped[slot * 4],
            out_clamped[slot * 4 + 1],
            out_clamped[slot * 4 + 2],
            out_clamped[slot * 4 + 3],
        ];
        let exp = if slot < 11 {
            expected_slots[slot]
        } else {
            [SENTINEL; 4]
        };
        assert_eq!(got, exp, "clamped pass output slot {slot} mismatch");
    }

    eprintln!(
        "[entry655 PASS] execute_indirect_dispatch_rootconst on `{adapter_name}`: full=4/4 (ctr=24), clamped=2/4 (ctr=11)"
    );
    cleanup_and_check_leaks(&mut exec, &ALL_IDS, "execute_indirect_dispatch_rootconst");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 32-wave 3-queue (Copy -> Compute -> Graphics) timeline ping-pong
// ============================================================================

#[test]
fn test_entry655_32wave_3queue_timeline_pingpong_stress() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("3queue_32wave") else {
        return;
    };

    const TEX_W: u32 = 4;
    const TEX_H: u32 = 4;
    const ROW_PITCH: u32 = 256;
    const TEX_STAGING_BYTES: usize = (ROW_PITCH * TEX_H) as usize;
    const BUF_LANES: usize = 4;
    const BUF_BYTES: usize = BUF_LANES * 16;

    const RES_TEX_UPLOAD: u64 = 655_301;
    const RES_BUF_UPLOAD: u64 = 655_302;
    const RES_WAVE_CB: u64 = 655_303;
    const RES_BUF_IN: u64 = 655_304;
    const RES_BUF_OUT: u64 = 655_305;
    const RES_TEX_SRC: u64 = 655_306;
    const RES_TEX_UAV: u64 = 655_307;
    const RES_RT_OUT: u64 = 655_308;
    const RES_RB_TEX: u64 = 655_309;
    const RES_RB_BUF: u64 = 655_310;
    const ALL_RESOURCES: [u64; 10] = [
        RES_TEX_UPLOAD,
        RES_BUF_UPLOAD,
        RES_WAVE_CB,
        RES_BUF_IN,
        RES_BUF_OUT,
        RES_TEX_SRC,
        RES_TEX_UAV,
        RES_RT_OUT,
        RES_RB_TEX,
        RES_RB_BUF,
    ];
    const FENCE_ID: u64 = 655_399;

    const CS_HLSL: &str = r#"
cbuffer WaveParams : register(b0) {
    uint4 gParams;
};
StructuredBuffer<uint4> gInBuf : register(t0);
Texture2D<float4> gInTex : register(t1);
RWStructuredBuffer<uint4> gOutBuf : register(u0);
RWTexture2D<float4> gOutTex : register(u1);

[numthreads(4, 4, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint4 p = (uint4)round(gInTex.Load(int3(dtid.x, dtid.y, 0)) * 255.0);
    uint r = (p.x + gParams.x + dtid.x * 11u) & 255u;
    uint g = (p.y + gParams.y + dtid.y * 17u) & 255u;
    uint b = (p.z ^ ((gParams.x + dtid.x * 3u + dtid.y * 5u) & 255u)) & 255u;
    gOutTex[dtid.xy] = float4((float)r, (float)g, (float)b, 255.0) / 255.0;

    if (dtid.y == 0u) {
        uint lane = dtid.x;
        uint4 v = gInBuf[lane];
        uint4 mask = uint4(gParams.x, gParams.y, gParams.x ^ gParams.y, 0x5A5AA5A5u);
        uint4 addv = uint4(lane * 19u + 3u, lane * 31u + 5u, lane * 47u + 7u, lane * 67u + 11u);
        gOutBuf[lane] = (v ^ mask) + addv;
    }
}
"#;

    const VS_HLSL: &str = r#"
struct VsOut { float4 pos : SV_Position; };
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}
"#;

    const PS_HLSL: &str = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gSamp : register(s0);
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    return gTex.Sample(gSamp, pos.xy / float2(4.0, 4.0));
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e655_3q_cs", CS_HLSL, "CSMain", "cs_6_0", 0);
    let (vs_spv, vs_b) = compile_hlsl_opt("e655_3q_vs", VS_HLSL, "main", "vs_6_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e655_3q_ps",
        PS_HLSL,
        "PSMain",
        "ps_6_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_cb = find_binding(&cs_b, 0, 0);
    let cs_in_buf = find_binding(&cs_b, 2, 0);
    let cs_in_tex = find_binding(&cs_b, 1, 1);
    let cs_out_buf = find_binding(&cs_b, 4, 0);
    let cs_out_tex = find_binding(&cs_b, 10, 1);
    let ps_tex = find_binding(&ps_b, 1, 0);
    let ps_samp = find_binding(&ps_b, 3, 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 655_350,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let gfx_pso = make_gfx_pso(
        655_351,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_b, &ps_b]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );

    let resources = vec![
        make_buffer_spec(RES_TEX_UPLOAD, TEX_STAGING_BYTES as u64, true, false),
        make_buffer_spec(RES_BUF_UPLOAD, BUF_BYTES as u64, true, false),
        make_buffer_spec(RES_WAVE_CB, 256, true, false),
        make_buffer_spec(RES_BUF_IN, BUF_BYTES as u64, false, false),
        make_buffer_spec(RES_BUF_OUT, BUF_BYTES as u64, false, false),
        make_tex2d_spec(
            RES_TEX_SRC,
            TEX_W,
            TEX_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            RES_TEX_UAV,
            TEX_W,
            TEX_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            RES_RT_OUT,
            TEX_W,
            TEX_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB_TEX, TEX_STAGING_BYTES as u64, false, true),
        make_buffer_spec(RES_RB_BUF, BUF_BYTES as u64, false, true),
    ];

    let copy_upload_cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: RES_TEX_SRC,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: RES_TEX_UPLOAD,
            src_offset: 0,
            row_pitch: ROW_PITCH,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_BUF_IN,
            dst_offset: 0,
            src_id: RES_BUF_UPLOAD,
            src_offset: 0,
            num_bytes: BUF_BYTES as u64,
        },
    ];
    let compute_cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: cs_pso.id,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: cs_cb,
                kind: 0,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: RES_WAVE_CB,
                    offset: 0,
                    size: 256,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: cs_in_buf,
                kind: 2,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: RES_BUF_IN,
                    offset: 0,
                    size: BUF_BYTES as u64,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: cs_in_tex,
                kind: 1,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: RES_TEX_SRC,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 1,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: cs_out_buf,
                kind: 4,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: RES_BUF_OUT,
                    offset: 0,
                    size: BUF_BYTES as u64,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: cs_out_tex,
                kind: 10,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: RES_TEX_UAV,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                },
            },
        ],
        x: 1,
        y: 1,
        z: 1,
    }];
    let direct_cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RT_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, TEX_W as f32, TEX_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, TEX_W as i32, TEX_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: gfx_pso.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: ps_tex,
                    kind: 1,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_TEX_UAV,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ps_samp,
                    kind: 3,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        mip_lod_bias: 0.0,
                        max_anisotropy: 1,
                        comparison_func: D3D12_COMPARISON_FUNC_NEVER,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: 0.0,
                        max_lod: 1000.0,
                    },
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];
    let copy_rb_cmds = vec![
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_TEX,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: TEX_W,
            height: TEX_H,
            src_tex_id: RES_RT_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_RB_BUF,
            dst_offset: 0,
            src_id: RES_BUF_OUT,
            src_offset: 0,
            num_bytes: BUF_BYTES as u64,
        },
    ];

    exec.create_fence(FENCE_ID, 0).expect("create fence");

    let mut seq = 0u64;
    let mut verified_waves = 0u32;
    for wave in 0..32u32 {
        let p0 = (wave.wrapping_mul(13) + 5) & 0xFF;
        let p1 = (wave.wrapping_mul(29) + 17) & 0xFF;
        let mut cb_bytes = vec![0u8; 256];
        for (i, v) in [p0, p1, wave, 0u32].iter().enumerate() {
            cb_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }

        let mut tex_staging = vec![0u8; TEX_STAGING_BYTES];
        let mut exp_tex = [[0u8; 4]; (TEX_W * TEX_H) as usize];
        for y in 0..TEX_H {
            for x in 0..TEX_W {
                let r_in = (x * 41 + wave * 9 + 3) & 0xFF;
                let g_in = (y * 53 + wave * 15 + 7) & 0xFF;
                let b_in = ((x ^ y) * 37 + wave * 21 + 11) & 0xFF;
                let off = (y * ROW_PITCH + x * 4) as usize;
                tex_staging[off] = r_in as u8;
                tex_staging[off + 1] = g_in as u8;
                tex_staging[off + 2] = b_in as u8;
                tex_staging[off + 3] = 255;

                let r_out = (r_in + p0 + x * 11) & 0xFF;
                let g_out = (g_in + p1 + y * 17) & 0xFF;
                let b_out = (b_in ^ ((p0 + x * 3 + y * 5) & 0xFF)) & 0xFF;
                exp_tex[(y * TEX_W + x) as usize] = [r_out as u8, g_out as u8, b_out as u8, 255];
            }
        }

        let mut buf_staging = Vec::with_capacity(BUF_BYTES);
        let mut exp_buf = [0u32; BUF_LANES * 4];
        let mask = [p0, p1, p0 ^ p1, 0x5A5A_A5A5u32];
        for lane in 0..BUF_LANES {
            let l = lane as u32;
            let v_in = [
                wave.wrapping_mul(0x0101_0101) ^ l,
                (wave + 1).wrapping_mul(0x0204_0810) + l * 7,
                0x1357_9BDFu32 ^ (wave << 8) ^ l,
                0xFDB9_7531u32.wrapping_add(wave * 101 + l),
            ];
            let addv = [l * 19 + 3, l * 31 + 5, l * 47 + 7, l * 67 + 11];
            for c in 0..4 {
                buf_staging.extend_from_slice(&v_in[c].to_le_bytes());
                exp_buf[lane * 4 + c] = (v_in[c] ^ mask[c]).wrapping_add(addv[c]);
            }
        }

        let v1 = seq + 1;
        let v2 = seq + 2;
        let v3 = seq + 3;
        let readback_this_wave = wave % 8 == 7 || wave == 31;
        let wait_prev: &[(u64, u64)] = if seq == 0 { &[] } else { &[(FENCE_ID, seq)] };
        let res_slice: &[D3d12ExecResourceSpec] = if wave == 0 { &resources } else { &[] };
        let gfx_slice: &[D3d12ExecGraphicsPsoSpec] = if wave == 0 {
            std::slice::from_ref(&gfx_pso)
        } else {
            &[]
        };
        let cmp_slice: &[D3d12ExecComputePsoSpec] = if wave == 0 {
            std::slice::from_ref(&cs_pso)
        } else {
            &[]
        };

        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            res_slice,
            &[
                (RES_TEX_UPLOAD, &tex_staging),
                (RES_BUF_UPLOAD, &buf_staging),
                (RES_WAVE_CB, &cb_bytes),
            ],
            &[],
            gfx_slice,
            cmp_slice,
            &copy_upload_cmds,
            wait_prev,
            &[(FENCE_ID, v1)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("wave {wave} Copy upload failed: {e}"));

        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            &[],
            &compute_cmds,
            &[(FENCE_ID, v1)],
            &[(FENCE_ID, v2)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("wave {wave} Compute failed: {e}"));

        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[],
            &[],
            &[],
            &direct_cmds,
            &[(FENCE_ID, v2)],
            &[(FENCE_ID, v3)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("wave {wave} Direct failed: {e}"));

        if readback_this_wave {
            let v4 = v3 + 1;
            let out = exec
                .execute_batch_on_queue(
                    D3d12ExecQueueKind::Copy,
                    &[],
                    &[],
                    &[(RES_RB_TEX, TEX_STAGING_BYTES), (RES_RB_BUF, BUF_BYTES)],
                    &[],
                    &[],
                    &copy_rb_cmds,
                    &[(FENCE_ID, v3)],
                    &[(FENCE_ID, v4)],
                    true,
                    None,
                )
                .unwrap_or_else(|e| panic!("wave {wave} Copy readback failed: {e}"));
            assert_eq!(exec.fence_completed_value(FENCE_ID).unwrap(), v4);

            let tex_rb = find_rb(&out.readback_buffers, RES_RB_TEX);
            for y in 0..TEX_H {
                for x in 0..TEX_W {
                    let off = (y * ROW_PITCH + x * 4) as usize;
                    let got = [
                        tex_rb[off],
                        tex_rb[off + 1],
                        tex_rb[off + 2],
                        tex_rb[off + 3],
                    ];
                    let exp = exp_tex[(y * TEX_W + x) as usize];
                    assert_eq!(
                        got, exp,
                        "wave {wave} pixel ({x},{y}) mismatch: got={got:?} exp={exp:?}"
                    );
                }
            }
            let buf_words = bytes_to_u32_vec(find_rb(&out.readback_buffers, RES_RB_BUF));
            assert_eq!(
                buf_words.as_slice(),
                &exp_buf,
                "wave {wave} transformed buffer mismatch"
            );
            verified_waves += 1;
            seq = v4;
        } else {
            // Wait before overwriting host-visible upload staging buffers in the next wave.
            seq = v3;
            exec.wait_all_pending_submissions()
                .unwrap_or_else(|e| panic!("wave {wave} wait failed: {e}"));
            assert_eq!(exec.fence_completed_value(FENCE_ID).unwrap(), seq);
        }
    }

    assert_eq!(verified_waves, 4, "expected waves 7, 15, 23, 31 verified");
    exec.destroy_fence(FENCE_ID);
    eprintln!(
        "[entry655 PASS] 32wave_3queue_pingpong on `{adapter_name}`: final_fence={seq} verified_waves={verified_waves}"
    );
    cleanup_and_check_leaks(&mut exec, &ALL_RESOURCES, "32wave_3queue_pingpong");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
