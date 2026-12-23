//! Entry #691: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Hardware Tessellation (`hs_5_0` + `ds_5_0` with `3_CONTROL_POINT_PATCHLIST`):
//!    subdivides a single screen-space triangle patch spanning `[-0.75, -0.75]`,
//!    `[0.75, -0.75]`, `[0.0, 0.75]` with `SV_TessFactor = 4.0`, `SV_InsideTessFactor = 4.0`,
//!    `partitioning("fractional_even")`, and `outputtopology("triangle_cw")`, outputting
//!    interpolated barycentric `SV_DomainLocation` RGB colors onto a `64x64` `R8G8B8A8_UNORM`
//!    target and verifying interior barycentric RGB (`max_diff <= 2`) plus untouched exterior
//!    background pixels.
//! 2. Mixed-Format 4-MRT Simultaneous Draw (`R8G8B8A8_UNORM` + `R16G16B16A16_FLOAT` +
//!    `R32_UINT` + `R11G11B10_FLOAT`): clears all four `32x32` render targets to distinct known
//!    values, draws one centered quad outputting simultaneously to all four formats (including
//!    HDR floats, negative float, and exact integer `0x1234_5678`), and verifies exact interior
//!    and untouched border values across all four targets.
//! 3. Compute Root-CBV Dynamic Offset -> GPU-Generated `ExecuteIndirect` `DrawInstanced` Chain:
//!    uploads one 512-byte constant buffer containing two 256-byte-aligned parameter blocks at
//!    offsets `0` and `256`, dispatches two compute passes binding the same buffer at `+0` and
//!    `+256` to write two `D3D12_DRAW_ARGUMENTS` records into an `RWByteAddressBuffer`,
//!    transitions `UNORDERED_ACCESS -> INDIRECT_ARGUMENT`, executes `DrawIndirect` (`max_count=2`)
//!    onto a `64x64` `R8G8B8A8_UNORM` target, and verifies exact pixels for both quads plus
//!    untouched background (`max_diff = 0`).
//! 4. Asserts zero-leak teardown (`active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0
//!    tracked=0 recycled=(0, 0)`) on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, DS_SPIRV_BINDING_OFFSET, HS_SPIRV_BINDING_OFFSET,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST: u32 = 35;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x4;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x200;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x800;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

struct AdapterCaps {
    name: String,
    tessellation: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry691")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry691_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry691 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        name: info.device_name.clone(),
        tessellation: vk_dev.supports_tessellation_shader(),
    };
    eprintln!(
        "[entry691] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} tess={}",
        caps.name, info.vendor_id, info.device_id, caps.tessellation,
    );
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

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        out.extend_from_slice(list);
    }
    out
}

fn find_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kind: u32,
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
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
    (opt, convert_bindings(&compiled.bindings, binding_offset))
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

fn make_rtv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    num_rts: u32,
    rtv_formats: [u32; 8],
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
        num_rts,
        rtv_formats,
        dsv_format: 0,
    }
}

fn find_readback(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn sample_rgba8(buf: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn sample_u32(buf: &[u8], pitch: u32, x: u32, y: u32) -> u32 {
    let off = (y * pitch + x * 4) as usize;
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            let f_exp = ((e + 127) as u32) << 23;
            f32::from_bits(sign | f_exp | (m << 13))
        }
    } else if exp == 31 {
        let f_exp = 0xFFu32 << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    } else {
        let f_exp = (exp + 112) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

fn sample_rgba16f(buf: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 4] {
    let off = (y * pitch + x * 8) as usize;
    let mut out = [0.0f32; 4];
    for (c, item) in out.iter_mut().enumerate() {
        let b = off + c * 2;
        *item = f16_to_f32(u16::from_le_bytes([buf[b], buf[b + 1]]));
    }
    out
}

fn ufloat_to_f32(raw: u32, mant_bits: u32) -> f32 {
    let exp_mask = 0x1Fu32;
    let mant_mask = (1u32 << mant_bits) - 1;
    let exp = (raw >> mant_bits) & exp_mask;
    let mant = raw & mant_mask;
    if exp == 0 {
        if mant == 0 {
            0.0
        } else {
            // Subnormal unsigned float: (mant / 2^mant_bits) * 2^-14
            (mant as f32) * 2.0f32.powi(-(14 + mant_bits as i32))
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        let f_exp = (exp + 112) << 23;
        let f_mant = mant << (23 - mant_bits);
        f32::from_bits(f_exp | f_mant)
    }
}

fn sample_r11g11b10f(buf: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 3] {
    let packed = sample_u32(buf, pitch, x, y);
    let r = ufloat_to_f32(packed & 0x7FF, 6);
    let g = ufloat_to_f32((packed >> 11) & 0x7FF, 6);
    let b = ufloat_to_f32((packed >> 22) & 0x3FF, 5);
    [r, g, b]
}

fn max_channel_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    let mut max_d = 0u8;
    for c in 0..4 {
        max_d = max_d.max(a[c].abs_diff(b[c]));
    }
    max_d
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    let _ = exec.evict_resources(ids);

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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry691 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        recycled,
    );
    assert_eq!(
        ring.active_slab_count, 0,
        "{label}: active slab leak remains"
    );
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident slab byte leak remains"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroys remain"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires remain"
    );
    assert_eq!(tracked, 0, "{label}: tracked byte leak");
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
}

// =========================================================================
// Test 1: Hardware Tessellation (hs_5_0 + ds_5_0, 3-CP patchlist,
//         SV_TessFactor=4.0, SV_InsideTessFactor=4.0, barycentric RGB)
// =========================================================================

#[test]
fn entry691_tessellation_barycentric_triangle() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("tess_bary") else {
        return;
    };
    if !caps.tessellation {
        eprintln!(
            "[entry691 skip] tess_bary: adapter `{}` lacks tessellationShader",
            caps.name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let vs_hlsl = r#"
struct VsIn {
    float3 pos : POSITION;
};
struct VsOut {
    float3 pos : POSITION;
};
VsOut VSMain(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    return o;
}
"#;

    let hs_hlsl = r#"
struct VsOut {
    float3 pos : POSITION;
};
struct HsPatchConst {
    float edges[3] : SV_TessFactor;
    float inside   : SV_InsideTessFactor;
};
HsPatchConst HSConst(InputPatch<VsOut, 3> patch, uint pid : SV_PrimitiveID) {
    HsPatchConst o;
    o.edges[0] = 4.0f;
    o.edges[1] = 4.0f;
    o.edges[2] = 4.0f;
    o.inside   = 4.0f;
    return o;
}
[domain("tri")]
[partitioning("fractional_even")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("HSConst")]
VsOut HSMain(InputPatch<VsOut, 3> patch, uint i : SV_OutputControlPointID) {
    return patch[i];
}
"#;

    let ds_hlsl = r#"
struct VsOut {
    float3 pos : POSITION;
};
struct HsPatchConst {
    float edges[3] : SV_TessFactor;
    float inside   : SV_InsideTessFactor;
};
struct DsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
[domain("tri")]
DsOut DSMain(HsPatchConst pc, float3 bary : SV_DomainLocation, const OutputPatch<VsOut, 3> patch) {
    DsOut o;
    float3 p = patch[0].pos * bary.x + patch[1].pos * bary.y + patch[2].pos * bary.z;
    o.pos = float4(p, 1.0f);
    o.col = float4(bary.x, bary.y, bary.z, 1.0f);
    return o;
}
"#;

    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 PSMain(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_opt("e691_tess_vs.hlsl", vs_hlsl, "VSMain", "vs_5_0", 0);
    let (hs_spv, hs_b) = compile_hlsl_opt(
        "e691_tess_hs.hlsl",
        hs_hlsl,
        "HSMain",
        "hs_5_0",
        HS_SPIRV_BINDING_OFFSET,
    );
    let (ds_spv, ds_b) = compile_hlsl_opt(
        "e691_tess_ds.hlsl",
        ds_hlsl,
        "DSMain",
        "ds_5_0",
        DS_SPIRV_BINDING_OFFSET,
    );
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e691_tess_ps.hlsl",
        ps_hlsl,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let bindings = merge_bindings(&[&vs_b, &hs_b, &ds_b, &ps_b]);

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);
    let bg: [u8; 4] = [12, 24, 36, 255];
    let bg_f32: [f32; 4] = bg.map(|c| f32::from(c) / 255.0);

    const RT_ID: u64 = 691_100;
    const VB_ID: u64 = 691_101;
    const RB_ID: u64 = 691_102;
    const PSO_ID: u64 = 691_150;

    let verts: [f32; 9] = [
        -0.75, -0.75, 0.0, // v0: bottom-left (bary = 1,0,0 -> red)
        0.75, -0.75, 0.0, // v1: bottom-right (bary = 0,1,0 -> green)
        0.0, 0.75, 0.0, // v2: top-center (bary = 0,0,1 -> blue)
    ];
    let vb_data: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let mut pso = base_gfx_pso(PSO_ID, vs_spv, ps_spv, bindings, 1, rtv_formats);
    pso.vs_inputs = vec![("POSITION".to_string(), 0, 0)];
    pso.input_elements = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];
    exec.set_graphics_pso_tessellation(PSO_ID, hs_spv, ds_spv, 3);

    let resources = vec![
        make_rtv_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(VB_ID, vb_data.len() as u64, true, false),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(VB_ID, vb_data.as_slice())],
            &[(RB_ID, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("entry691 tess_bary execute_batch_on_queue");

    let img = find_readback(&res.readback_buffers, RB_ID);

    // Check interior pixels strictly inside the triangle (distance from edge >= 2 pixels).
    let mut interior_checked = 0usize;
    let mut max_interior_diff = 0u8;
    let mut exterior_checked = 0usize;
    let mut max_exterior_diff = 0u8;

    for y in 0..H {
        for x in 0..W {
            let ndc_x = (x as f32 + 0.5) / (W as f32) * 2.0 - 1.0;
            let ndc_y = 1.0 - (y as f32 + 0.5) / (H as f32) * 2.0;
            let bz = (ndc_y + 0.75) / 1.5;
            let bx = 0.5 * (1.0 - bz - ndc_x / 0.75);
            let by = 0.5 * (1.0 - bz + ndc_x / 0.75);

            let got = sample_rgba8(img, pitch, x, y);
            let margin = 0.08f32;
            if bx > margin && by > margin && bz > margin {
                let exp = [
                    (bx * 255.0).round().clamp(0.0, 255.0) as u8,
                    (by * 255.0).round().clamp(0.0, 255.0) as u8,
                    (bz * 255.0).round().clamp(0.0, 255.0) as u8,
                    255,
                ];
                let d = max_channel_diff(got, exp);
                max_interior_diff = max_interior_diff.max(d);
                assert!(
                    d <= 2,
                    "tess interior ({x},{y}) bary=({bx:.3},{by:.3},{bz:.3}): got={got:?} exp={exp:?} diff={d}"
                );
                interior_checked += 1;
            } else if bx < -margin || by < -margin || bz < -margin {
                let d = max_channel_diff(got, bg);
                max_exterior_diff = max_exterior_diff.max(d);
                assert_eq!(
                    got, bg,
                    "tess exterior ({x},{y}): got={got:?} expected bg={bg:?}"
                );
                exterior_checked += 1;
            }
        }
    }

    assert!(
        interior_checked > 500,
        "expected >500 interior pixels checked, got {interior_checked}"
    );
    assert!(
        exterior_checked > 2000,
        "expected >2000 exterior pixels checked, got {exterior_checked}"
    );

    let center = sample_rgba8(img, pitch, 32, 40);
    let corner_r = sample_rgba8(img, pitch, 14, 52);
    let corner_g = sample_rgba8(img, pitch, 50, 52);
    let corner_b = sample_rgba8(img, pitch, 32, 14);
    eprintln!(
        "[entry691 pass] tess_bary on `{}`: interior_px={interior_checked} max_interior_diff={max_interior_diff} exterior_px={exterior_checked} max_exterior_diff={max_exterior_diff} samples=(center={center:?}, r={corner_r:?}, g={corner_g:?}, b={corner_b:?})",
        caps.name
    );

    cleanup_and_check_leaks(&mut exec, &[RT_ID, VB_ID, RB_ID], "tess_bary");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =========================================================================
// Test 2: Mixed-Format 4-MRT Simultaneous Draw
//         (R8G8B8A8_UNORM + R16G16B16A16_FLOAT + R32_UINT + R11G11B10_FLOAT)
// =========================================================================

#[test]
fn entry691_mixed_format_mrt4_with_r11g11b10() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("mixed_mrt4") else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    let pitch_4b = aligned_pitch(W * 4);
    let pitch_8b = aligned_pitch(W * 8);
    let rb_4b_bytes = u64::from(pitch_4b) * u64::from(H);
    let rb_8b_bytes = u64::from(pitch_8b) * u64::from(H);

    let clear0_u8: [u8; 4] = [10, 20, 30, 255];
    let clear0_f32: [f32; 4] = clear0_u8.map(|c| f32::from(c) / 255.0);
    let clear1_f32: [f32; 4] = [0.25, 0.50, 0.75, 1.0];
    let clear2_u32: u32 = 0x0000_0007;
    let clear3_f32: [f32; 4] = [0.5, 0.25, 0.125, 0.0];

    let exp_int0_u8: [u8; 4] = [200, 100, 50, 255];
    let exp_int1_f32: [f32; 4] = [2.5, -1.25, 4.0, 0.5];
    let exp_int2_u32: u32 = 0x1234_5678;
    let exp_int3_f32: [f32; 3] = [3.0, 1.5, 0.75];

    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 corners[6] = {
        float2(-0.5, -0.5),
        float2( 0.5, -0.5),
        float2( 0.5,  0.5),
        float2(-0.5, -0.5),
        float2( 0.5,  0.5),
        float2(-0.5,  0.5),
    };
    return float4(corners[vid], 0.0, 1.0);
}
"#;

    let ps_hlsl = r#"
struct MRTOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    uint   rt2 : SV_Target2;
    float3 rt3 : SV_Target3;
};
MRTOut main(float4 pos : SV_Position) {
    MRTOut o;
    o.rt0 = float4(200.0 / 255.0, 100.0 / 255.0, 50.0 / 255.0, 1.0);
    o.rt1 = float4(2.5, -1.25, 4.0, 0.5);
    o.rt2 = 0x12345678u;
    o.rt3 = float3(3.0, 1.5, 0.75);
    return o;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_opt("e691_mrt4_vs.hlsl", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e691_mrt4_ps.hlsl",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let bindings = merge_bindings(&[&vs_b, &ps_b]);

    let rtv_formats = [
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R32_UINT,
        DXGI_FORMAT_R11G11B10_FLOAT,
        0,
        0,
        0,
        0,
    ];
    let pso = base_gfx_pso(691_250, vs_spv, ps_spv, bindings, 4, rtv_formats);

    const RT_IDS: [u64; 4] = [691_201, 691_202, 691_203, 691_204];
    const RB_IDS: [u64; 4] = [691_211, 691_212, 691_213, 691_214];

    let resources = vec![
        make_rtv_spec(RT_IDS[0], W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_rtv_spec(RT_IDS[1], W, H, DXGI_FORMAT_R16G16B16A16_FLOAT),
        make_rtv_spec(RT_IDS[2], W, H, DXGI_FORMAT_R32_UINT),
        make_rtv_spec(RT_IDS[3], W, H, DXGI_FORMAT_R11G11B10_FLOAT),
        make_buffer_spec(RB_IDS[0], rb_4b_bytes, false, true),
        make_buffer_spec(RB_IDS[1], rb_8b_bytes, false, true),
        make_buffer_spec(RB_IDS[2], rb_4b_bytes, false, true),
        make_buffer_spec(RB_IDS[3], rb_4b_bytes, false, true),
    ];

    let readback_reqs = vec![
        (RB_IDS[0], rb_4b_bytes as usize),
        (RB_IDS[1], rb_8b_bytes as usize),
        (RB_IDS[2], rb_4b_bytes as usize),
        (RB_IDS[3], rb_4b_bytes as usize),
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_IDS[0],
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear0_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_IDS[1],
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear1_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_IDS[2],
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [clear2_u32 as f32, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_IDS[3],
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear3_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: RT_IDS
                .iter()
                .map(|&id| D3d12ExecRenderTarget::mip(id, 0))
                .collect(),
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso.id,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_IDS[0],
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_IDS[1],
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_IDS[2],
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_IDS[3],
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IDS[0],
            dst_offset: 0,
            row_pitch: pitch_4b,
            width: W,
            height: H,
            src_tex_id: RT_IDS[0],
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IDS[1],
            dst_offset: 0,
            row_pitch: pitch_8b,
            width: W,
            height: H,
            src_tex_id: RT_IDS[1],
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IDS[2],
            dst_offset: 0,
            row_pitch: pitch_4b,
            width: W,
            height: H,
            src_tex_id: RT_IDS[2],
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IDS[3],
            dst_offset: 0,
            row_pitch: pitch_4b,
            width: W,
            height: H,
            src_tex_id: RT_IDS[3],
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &readback_reqs,
            &[pso],
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("entry691 mixed_mrt4 execute_batch_on_queue");

    let rb0 = find_readback(&res.readback_buffers, RB_IDS[0]);
    let rb1 = find_readback(&res.readback_buffers, RB_IDS[1]);
    let rb2 = find_readback(&res.readback_buffers, RB_IDS[2]);
    let rb3 = find_readback(&res.readback_buffers, RB_IDS[3]);

    let mut interior_px = 0usize;
    let mut border_px = 0usize;
    let mut max_rt0_diff = 0u8;
    let mut max_rt1_diff = 0.0f32;
    let mut max_rt3_diff = 0.0f32;

    for y in 0..H {
        for x in 0..W {
            let in_quad = (8..24).contains(&x) && (8..24).contains(&y);
            let p0 = sample_rgba8(rb0, pitch_4b, x, y);
            let p1 = sample_rgba16f(rb1, pitch_8b, x, y);
            let p2 = sample_u32(rb2, pitch_4b, x, y);
            let p3 = sample_r11g11b10f(rb3, pitch_4b, x, y);

            let (e0, e1, e2, e3) = if in_quad {
                interior_px += 1;
                (exp_int0_u8, exp_int1_f32, exp_int2_u32, exp_int3_f32)
            } else {
                border_px += 1;
                (
                    clear0_u8,
                    clear1_f32,
                    clear2_u32,
                    [clear3_f32[0], clear3_f32[1], clear3_f32[2]],
                )
            };

            let d0 = max_channel_diff(p0, e0);
            max_rt0_diff = max_rt0_diff.max(d0);
            assert!(
                d0 <= 1,
                "mrt4 rt0 ({x},{y}) in_quad={in_quad}: got={p0:?} exp={e0:?} diff={d0}"
            );

            for c in 0..4 {
                let d1 = (p1[c] - e1[c]).abs();
                max_rt1_diff = max_rt1_diff.max(d1);
                assert!(
                    d1 <= 1e-3,
                    "mrt4 rt1[{c}] ({x},{y}) in_quad={in_quad}: got={} exp={}",
                    p1[c],
                    e1[c]
                );
            }

            assert_eq!(
                p2, e2,
                "mrt4 rt2 ({x},{y}) in_quad={in_quad}: got=0x{p2:08x} exp=0x{e2:08x}"
            );

            for c in 0..3 {
                let d3 = (p3[c] - e3[c]).abs();
                max_rt3_diff = max_rt3_diff.max(d3);
                assert!(
                    d3 <= 1e-3,
                    "mrt4 rt3[{c}] ({x},{y}) in_quad={in_quad}: got={} exp={}",
                    p3[c],
                    e3[c]
                );
            }
        }
    }

    assert_eq!(interior_px, 256);
    assert_eq!(border_px, 768);

    eprintln!(
        "[entry691 pass] mixed_mrt4 on `{}`: interior_px={interior_px} border_px={border_px} rt0_max_diff={max_rt0_diff} rt1_max_diff={max_rt1_diff:.6} rt2_exact=(int=0x{exp_int2_u32:08x}, clr=0x{clear2_u32:08x}) rt3_max_diff={max_rt3_diff:.6}",
        caps.name
    );

    let all_ids = [
        RT_IDS[0], RT_IDS[1], RT_IDS[2], RT_IDS[3], RB_IDS[0], RB_IDS[1], RB_IDS[2], RB_IDS[3],
    ];
    cleanup_and_check_leaks(&mut exec, &all_ids, "mixed_mrt4");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =========================================================================
// Test 3: Compute Root-CBV Dynamic Offset (+0 / +256) -> GPU-Generated
//         ExecuteIndirect DrawInstanced Chain
// =========================================================================

#[test]
fn entry691_compute_root_cbv_offset_to_indirect_draw_chain() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("cbv_offset_indirect") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);
    let rb_img_bytes = u64::from(pitch) * u64::from(H);
    let arg_bytes: u64 = 32; // Two 16-byte D3D12_DRAW_ARGUMENTS structs.

    let bg: [u8; 4] = [15, 25, 35, 255];
    let bg_f32: [f32; 4] = bg.map(|c| f32::from(c) / 255.0);
    let quad0_col: [u8; 4] = [240, 60, 80, 255];
    let quad1_col: [u8; 4] = [60, 220, 120, 255];

    let cs_hlsl = r#"
cbuffer DrawGenParams : register(b0) {
    uint vertex_count;
    uint instance_count;
    uint start_vertex;
    uint start_instance;
    uint out_byte_offset;
    uint pad0;
    uint pad1;
    uint pad2;
};
RWByteAddressBuffer OutArgs : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    OutArgs.Store4(
        out_byte_offset,
        uint4(vertex_count, instance_count, start_vertex, start_instance)
    );
}
"#;

    let vs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(uint vid : SV_VertexID) {
    uint quad_idx = vid / 6u;
    uint corner = vid % 6u;
    float x0;
    float x1;
    float4 col;
    if (quad_idx == 0u) {
        x0 = -0.75;
        x1 = -0.25;
        col = float4(240.0 / 255.0, 60.0 / 255.0, 80.0 / 255.0, 1.0);
    } else {
        x0 = 0.25;
        x1 = 0.75;
        col = float4(60.0 / 255.0, 220.0 / 255.0, 120.0 / 255.0, 1.0);
    }
    float y0 = -0.5;
    float y1 =  0.5;
    float2 p;
    if (corner == 0u || corner == 3u) {
        p = float2(x0, y0);
    } else if (corner == 1u) {
        p = float2(x1, y0);
    } else if (corner == 2u || corner == 4u) {
        p = float2(x1, y1);
    } else {
        p = float2(x0, y1);
    }
    VSOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.col = col;
    return o;
}
"#;

    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PSIn input) : SV_Target0 {
    return input.col;
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e691_ind_cs.hlsl", cs_hlsl, "main", "cs_5_0", 0);
    let (vs_spv, vs_b) = compile_hlsl_opt("e691_ind_vs.hlsl", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e691_ind_ps.hlsl",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let gfx_bindings = merge_bindings(&[&vs_b, &ps_b]);

    let cb_slot_spec = find_binding(&cs_b, 0, 0);
    let uav_slot_spec = find_binding(&cs_b, 4, 0);

    const CB_ID: u64 = 691_301;
    const ARG_ID: u64 = 691_302;
    const RT_ID: u64 = 691_303;
    const RB_IMG_ID: u64 = 691_304;
    const RB_ARGS_ID: u64 = 691_305;
    const CS_PSO_ID: u64 = 691_350;
    const GFX_PSO_ID: u64 = 691_351;

    // Single 512-byte constant buffer with two 256-byte-aligned parameter blocks.
    let mut cb_bytes = vec![0u8; 512];
    let block0: [u32; 8] = [6, 1, 0, 0, 0, 0, 0, 0];
    let block1: [u32; 8] = [6, 1, 6, 0, 16, 0, 0, 0];
    for (i, &w) in block0.iter().enumerate() {
        cb_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    for (i, &w) in block1.iter().enumerate() {
        let base = 256 + i * 4;
        cb_bytes[base..base + 4].copy_from_slice(&w.to_le_bytes());
    }

    let cs_pso = D3d12ExecComputePsoSpec {
        id: CS_PSO_ID,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let gfx_pso = base_gfx_pso(GFX_PSO_ID, vs_spv, ps_spv, gfx_bindings, 1, rtv_formats);

    let resources = vec![
        make_buffer_spec(CB_ID, cb_bytes.len() as u64, true, false),
        make_buffer_spec(ARG_ID, arg_bytes, false, false),
        make_rtv_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(RB_IMG_ID, rb_img_bytes, false, true),
        make_buffer_spec(RB_ARGS_ID, arg_bytes, false, true),
    ];

    let cs_bindings_0 = vec![
        D3d12ExecBoundSlot {
            spirv_binding: cb_slot_spec.spirv_binding,
            kind: 0,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: CB_ID,
                offset: 0,
                size: 256,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: uav_slot_spec.spirv_binding,
            kind: 4,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: ARG_ID,
                offset: 0,
                size: arg_bytes,
            },
        },
    ];
    let cs_bindings_1 = vec![
        D3d12ExecBoundSlot {
            spirv_binding: cb_slot_spec.spirv_binding,
            kind: 0,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: CB_ID,
                offset: 256,
                size: 256,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: uav_slot_spec.spirv_binding,
            kind: 4,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: ARG_ID,
                offset: 0,
                size: arg_bytes,
            },
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::FillBuffer {
            dst_id: ARG_ID,
            dst_offset: 0,
            num_bytes: arg_bytes,
            pattern: 0u32.to_le_bytes().to_vec(),
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ARG_ID,
            before: D3D12_RESOURCE_STATE_COMMON,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: CS_PSO_ID,
            bindings: cs_bindings_0,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: CS_PSO_ID,
            bindings: cs_bindings_1,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ARG_ID,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawIndirect {
            pso_id: GFX_PSO_ID,
            bindings: Vec::new(),
            arg_buf_id: ARG_ID,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 2,
            stride: 16,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ARG_ID,
            before: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_ARGS_ID,
            dst_offset: 0,
            src_id: ARG_ID,
            src_offset: 0,
            num_bytes: arg_bytes,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IMG_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(CB_ID, cb_bytes.as_slice())],
            &[
                (RB_IMG_ID, rb_img_bytes as usize),
                (RB_ARGS_ID, arg_bytes as usize),
            ],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("entry691 cbv_offset_indirect execute_batch_on_queue");

    let args_raw = find_readback(&res.readback_buffers, RB_ARGS_ID);
    let args_words: Vec<u32> = args_raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(
        args_words,
        vec![6, 1, 0, 0, 6, 1, 6, 0],
        "GPU-generated D3D12_DRAW_ARGUMENTS mismatch"
    );

    let img = find_readback(&res.readback_buffers, RB_IMG_ID);
    let mut quad0_px = 0usize;
    let mut quad1_px = 0usize;
    let mut bg_px = 0usize;
    let mut max_diff = 0u8;

    for y in 0..H {
        for x in 0..W {
            let got = sample_rgba8(img, pitch, x, y);
            let in_q0 = (8..24).contains(&x) && (16..48).contains(&y);
            let in_q1 = (40..56).contains(&x) && (16..48).contains(&y);
            let exp = if in_q0 {
                quad0_px += 1;
                quad0_col
            } else if in_q1 {
                quad1_px += 1;
                quad1_col
            } else {
                bg_px += 1;
                bg
            };
            let d = max_channel_diff(got, exp);
            max_diff = max_diff.max(d);
            assert_eq!(
                got, exp,
                "cbv_offset_indirect ({x},{y}): got={got:?} exp={exp:?}"
            );
        }
    }

    assert_eq!(quad0_px, 512);
    assert_eq!(quad1_px, 512);
    assert_eq!(bg_px, 3072);
    assert_eq!(max_diff, 0);

    eprintln!(
        "[entry691 pass] cbv_offset_indirect on `{}`: args={args_words:?} quad0_px={quad0_px} quad1_px={quad1_px} bg_px={bg_px} max_diff={max_diff}",
        caps.name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[CB_ID, ARG_ID, RT_ID, RB_IMG_ID, RB_ARGS_ID],
        "cbv_offset_indirect",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
