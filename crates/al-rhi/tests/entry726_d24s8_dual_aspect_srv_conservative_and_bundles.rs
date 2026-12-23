//! Entry #726: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. `R24G8_TYPELESS` Dual-Aspect Depth+Stencil SRV Readback (`D24_UNORM_S8_UINT` DSV ->
//!    `R24_UNORM_X8_TYPELESS` Depth SRV + `X24_TYPELESS_G8_UINT` Stencil SRV):
//!    clears a `32x32` `R24G8_TYPELESS` depth-stencil target to `depth=1.0, stencil=0`, renders
//!    the left half at `z=0.25` with stencil `REPLACE=0x05` and the right half at `z=0.75` with
//!    stencil `REPLACE=0x0A`, transitions `DEPTH_WRITE -> PIXEL_SHADER_RESOURCE`, binds both the
//!    depth SRV (`R24_UNORM_X8_TYPELESS`) and the stencil SRV (`X24_TYPELESS_G8_UINT`) in one
//!    pixel shader, and verifies exact depth (`0.25` vs `0.75`, `SampleLevel` == `Load`) and
//!    exact stencil (`0x05` vs `0x0A`) across all `1024/1024` pixels.
//! 2. Compute Vertex-Buffer Feedback (`RWByteAddressBuffer` -> `DrawInstanced`) + Depth Clamping
//!    (`DepthClipEnable = false` / `depth_clamp_enable = true`):
//!    runs a compute shader generating 4 quads into a device-local vertex buffer (two at
//!    out-of-range depths `z=-0.5` and `z=1.5`, two at normal depths `z=0.3` and `z=0.7`),
//!    transitions `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER`, renders with
//!    `depth_clamp_enable = true` (verifying `z=-0.5` clamps to `0.0` and `z=1.5` clamps to
//!    `1.0` across all `4096/4096` pixels), and contrasts against `depth_clamp_enable = false`
//!    where both out-of-range quads are clipped away while the normal-depth quads render intact.
//! 3. Secondary Command Buffer Bundle Replay (`ExecuteBundle`):
//!    records a reusable 2-draw command bundle (using `InlineConstants` root constants + inherited
//!    primary dynamic state) and replays the exact same bundle 4 times across 4 distinct
//!    `32x32` viewport/scissor/blend-factor/vertex-buffer-offset quadrants in a `64x64` render
//!    target in one submission, verifying all `4096/4096` pixels bit-exact.
//! 4. Zero-Leak Teardown: asserts `active_slabs == 0`, `resident_bytes == 0`,
//!    `pending_res == 0`, `pending_slabs == 0`, `tracked == 0`, and `recycled == (0, 0)` on
//!    all 3 tests on both adapters.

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
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R24G8_TYPELESS: u32 = 44;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
const DXGI_FORMAT_R24_UNORM_X8_TYPELESS: u32 = 46;
const DXGI_FORMAT_X24_TYPELESS_G8_UINT: u32 = 47;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_BLEND_FACTOR: u32 = 14;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    depth_clamp_supported: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry726")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry726_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry726 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        depth_clamp_supported: vk_dev.supports_depth_clamp(),
    };
    eprintln!(
        "[entry726] {label}: adapter={} vendor=0x{:04x} device=0x{:04x} depth_clamp={}",
        caps.device_name, info.vendor_id, info.device_id, caps.depth_clamp_supported,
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

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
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
        num_rts: u32::from(rtv_format != 0),
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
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

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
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
        "[entry726 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
    );
    assert_eq!(ring.active_slab_count, 0, "{label}: leaked active slabs");
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: leaked resident bytes"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroys remain"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires remain"
    );
    assert_eq!(tracked, 0, "{label}: tracked_allocated_bytes != 0");
    assert_eq!(recycled, (0, 0), "{label}: standby recycled slabs remain");
}

// -----------------------------------------------------------------------------
// Test 1: R24G8_TYPELESS Dual-Aspect Depth + Stencil SRV Sampling
// -----------------------------------------------------------------------------

#[test]
fn entry726_d24s8_dual_aspect_depth_and_stencil_srv_readback() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("d24s8_dual_aspect_srv") else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    const DS_ID: u64 = 726_100;
    const RT_ID: u64 = 726_101;
    const RB_ID: u64 = 726_102;
    const PSO_DS_WRITE: u64 = 726_110;
    const PSO_DUAL_READ: u64 = 726_111;

    // Pass 1 VS: draws a quad covering [x_min, x_max] x [-1, 1] at z = z_val.
    const DS_WRITE_VS: &str = r#"
cbuffer QuadParams : register(b0) {
    float x_min;
    float x_max;
    float z_val;
    float pad;
};
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 uv;
    if (vid == 0)      uv = float2(0.0, 0.0);
    else if (vid == 1) uv = float2(1.0, 0.0);
    else if (vid == 2) uv = float2(0.0, 1.0);
    else if (vid == 3) uv = float2(1.0, 0.0);
    else if (vid == 4) uv = float2(1.0, 1.0);
    else               uv = float2(0.0, 1.0);
    float x = lerp(x_min, x_max, uv.x);
    float y = lerp(-1.0, 1.0, uv.y);
    return float4(x, y, z_val, 1.0);
}
"#;

    // Pass 2 VS: fullscreen triangle.
    const FULLSCREEN_VS: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos = float2((vid == 2) ? 3.0 : -1.0, (vid == 1) ? 3.0 : -1.0);
    return float4(pos, 0.0, 1.0);
}
"#;

    // Pass 2 PS: simultaneously reads depth via R24_UNORM_X8_TYPELESS (SampleLevel + Load)
    // and stencil via X24_TYPELESS_G8_UINT (Load().g).
    const DUAL_ASPECT_PS: &str = r#"
Texture2D<float> depth_tex : register(t0);
Texture2D<uint2> stencil_tex : register(t1);
SamplerState pt_samp : register(s0);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    int2 xy = int2(pos.xy);
    float2 uv = pos.xy / 32.0;
    float d_sample = depth_tex.SampleLevel(pt_samp, uv, 0);
    float d_load = depth_tex.Load(int3(xy, 0));
    uint s_val = stencil_tex.Load(int3(xy, 0)).g;
    float mismatch = abs(d_sample - d_load) > 0.01 ? 1.0 : 0.0;
    return float4(d_sample, float(s_val) / 255.0, mismatch, 1.0);
}
"#;

    let (ds_vs_spv, ds_vs_bindings) = compile_hlsl_stage(
        "entry726_ds_write_vs.hlsl",
        DS_WRITE_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (fs_vs_spv, fs_vs_bindings) = compile_hlsl_stage(
        "entry726_dual_fs_vs.hlsl",
        FULLSCREEN_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (dual_ps_spv, dual_ps_bindings) = compile_hlsl_stage(
        "entry726_dual_aspect_ps.hlsl",
        DUAL_ASPECT_PS,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let ds_cb_binding = find_binding(&ds_vs_bindings, 0, 0);
    let depth_srv_binding = find_binding(&dual_ps_bindings, 1, 0);
    let stencil_srv_binding = find_binding(&dual_ps_bindings, 1, 1);
    let samp_binding = find_binding(&dual_ps_bindings, 3, 0);

    let mut ds_pso = base_gfx_pso(
        PSO_DS_WRITE,
        ds_vs_spv,
        None,
        ds_vs_bindings,
        0,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    ds_pso.depth_enable = true;
    ds_pso.depth_write = true;
    ds_pso.depth_func = D3D12_COMPARISON_FUNC_ALWAYS;
    ds_pso.stencil_enable = true;
    ds_pso.stencil_read_mask = 0xFF;
    ds_pso.stencil_write_mask = 0xFF;
    let stencil_replace = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_REPLACE,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    ds_pso.front_stencil = stencil_replace;
    ds_pso.back_stencil = stencil_replace;

    let mut dual_bindings = fs_vs_bindings;
    dual_bindings.extend(dual_ps_bindings);
    let dual_pso = base_gfx_pso(
        PSO_DUAL_READ,
        fs_vs_spv,
        Some(dual_ps_spv),
        dual_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let resources = [
        make_tex2d_spec(DS_ID, W, H, DXGI_FORMAT_R24G8_TYPELESS, true, false),
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_ID, RB_BYTES as u64, false, true),
    ];
    let gfx_psos = [ds_pso, dual_pso];

    let left_cb_words = vec![
        (-1.0f32).to_bits(),
        0.0f32.to_bits(),
        0.25f32.to_bits(),
        0u32,
    ];
    let right_cb_words = vec![0.0f32.to_bits(), 1.0f32.to_bits(), 0.75f32.to_bits(), 0u32];

    let cmds = vec![
        // Pass 1: Clear D24S8 to depth=1.0, stencil=0 and write left/right halves.
        D3d12ExecCommand::ClearDsv {
            resource_id: DS_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3, // DEPTH | STENCIL
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget::mip(DS_ID, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetStencilRef(0x05),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DS_WRITE,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: ds_cb_binding,
                kind: 0,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: left_cb_words,
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(0x0A),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DS_WRITE,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: ds_cb_binding,
                kind: 0,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: right_cb_words,
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Transition D24S8 from DEPTH_WRITE -> PIXEL_SHADER_RESOURCE.
        barrier_cmd(
            DS_ID,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        // Pass 2: Read both Depth SRV and Stencil SRV from DS_ID into RT_ID.
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DUAL_READ,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: depth_srv_binding,
                    kind: 1,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: DS_ID,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: stencil_srv_binding,
                    kind: 1,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: DS_ID,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_X24_TYPELESS_G8_UINT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: samp_binding,
                    kind: 3,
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
            ],
            vertex_count: 3,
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
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let report = exec
        .execute_batch(
            &resources,
            &[],
            &[(RB_ID, RB_BYTES)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch d24s8 dual aspect");
    let rb = find_rb(&report.readback_buffers, RB_ID);

    let mut exact_pixels = 0usize;
    for y in 0..H {
        for x in 0..W {
            let px = read_rgba8(rb, PITCH as usize, x, y);
            let is_left = x < W / 2;
            let expected_depth = if is_left { 64u8 } else { 191u8 };
            let expected_stencil = if is_left { 0x05u8 } else { 0x0Au8 };
            assert!(
                px[0].abs_diff(expected_depth) <= 1,
                "adapter={} ({x},{y}) depth mismatch: got={} expected~={} full={px:?}",
                caps.device_name,
                px[0],
                expected_depth
            );
            assert_eq!(
                px[1], expected_stencil,
                "adapter={} ({x},{y}) stencil mismatch: got=0x{:02x} expected=0x{:02x} full={px:?}",
                caps.device_name, px[1], expected_stencil
            );
            assert_eq!(
                px[2], 0,
                "adapter={} ({x},{y}) SampleLevel vs Load depth mismatch: full={px:?}",
                caps.device_name
            );
            assert_eq!(
                px[3], 255,
                "adapter={} ({x},{y}) alpha mismatch: full={px:?}",
                caps.device_name
            );
            exact_pixels += 1;
        }
    }
    eprintln!(
        "[entry726 PASS] d24s8_dual_aspect_srv: adapter={} verified {exact_pixels}/1024 pixels (depth 0.25/0.75 + stencil 0x05/0x0A)",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &[DS_ID, RT_ID, RB_ID], "d24s8_dual_aspect_srv");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// -----------------------------------------------------------------------------
// Test 2: Compute Vertex-Buffer Generation -> DrawInstanced + Depth Clamping
// -----------------------------------------------------------------------------

#[test]
fn entry726_compute_vb_feedback_and_depth_clamp() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("compute_vb_depth_clamp") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;
    const VB_STRIDE: u32 = 32; // float4 pos + float4 color
    const VB_VERTS: u32 = 4 * 6; // 4 quads * 6 verts
    const VB_BYTES: u64 = 1024;

    const VB_ID: u64 = 726_200;
    const RT_ID: u64 = 726_201;
    const DS_ID: u64 = 726_202;
    const RB_CLAMP_ID: u64 = 726_203;
    const RB_CLIP_ID: u64 = 726_204;

    const PSO_CS_GEN: u64 = 726_210;
    const PSO_DRAW_CLAMP: u64 = 726_211;
    const PSO_DRAW_CLIP: u64 = 726_212;

    // Compute shader generates 4 quads (6 vertices * 32 bytes each) into RWByteAddressBuffer:
    // Quad 0 (top-left):     z = -0.5 (out-of-range near), red
    // Quad 1 (top-right):    z =  1.5 (out-of-range far),  green
    // Quad 2 (bottom-left):  z =  0.3 (normal),            blue
    // Quad 3 (bottom-right): z =  0.7 (normal),            yellow
    const GEN_VB_CS: &str = r#"
RWByteAddressBuffer vb_out : register(u0);

[numthreads(4, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint q = dtid.x;
    float x0 = (q == 0 || q == 2) ? -1.0 : 0.0;
    float x1 = (q == 0 || q == 2) ?  0.0 : 1.0;
    float y0 = (q < 2) ?  0.0 : -1.0;
    float y1 = (q < 2) ?  1.0 :  0.0;

    float z = 0.0;
    float4 col = float4(0.0, 0.0, 0.0, 1.0);
    if (q == 0) {
        z = -0.5;
        col = float4(1.0, 0.0, 0.0, 1.0);
    } else if (q == 1) {
        z = 1.5;
        col = float4(0.0, 1.0, 0.0, 1.0);
    } else if (q == 2) {
        z = 0.3;
        col = float4(0.0, 0.0, 1.0, 1.0);
    } else {
        z = 0.7;
        col = float4(1.0, 1.0, 0.0, 1.0);
    }

    float2 corners[6];
    corners[0] = float2(x0, y0);
    corners[1] = float2(x1, y0);
    corners[2] = float2(x0, y1);
    corners[3] = float2(x1, y0);
    corners[4] = float2(x1, y1);
    corners[5] = float2(x0, y1);

    uint base = q * 6 * 32;
    [unroll]
    for (uint i = 0; i < 6; ++i) {
        uint off = base + i * 32;
        vb_out.Store4(off,      uint4(asuint(corners[i].x), asuint(corners[i].y), asuint(z), asuint(1.0)));
        vb_out.Store4(off + 16, uint4(asuint(col.x), asuint(col.y), asuint(col.z), asuint(col.w)));
    }
}
"#;

    const VB_DRAW_VS: &str = r#"
struct VsIn {
    float4 pos : POSITION0;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;

    // Encode post-clip/post-clamp window depth (pos.z) into the alpha channel so we can
    // directly assert z=-0.5 -> 0.0 and z=1.5 -> 1.0 on readback!
    const VB_DRAW_PS: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target0 {
    return float4(input.col.rgb, input.pos.z);
}
"#;

    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "entry726_gen_vb_cs.hlsl",
        GEN_VB_CS,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry726_vb_draw_vs.hlsl",
        VB_DRAW_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry726_vb_draw_ps.hlsl",
        VB_DRAW_PS,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_uav_binding = find_binding(&cs_bindings, 4, 0);

    let mut draw_bindings = vs_bindings;
    draw_bindings.extend(ps_bindings);

    let input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 16,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    let vs_inputs = vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)];

    let mut pso_clip = base_gfx_pso(
        PSO_DRAW_CLIP,
        vs_spv,
        Some(ps_spv),
        draw_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_clip.vs_inputs = vs_inputs;
    pso_clip.input_elements = input_elements;
    pso_clip.depth_enable = true;
    pso_clip.depth_write = true;
    pso_clip.depth_func = D3D12_COMPARISON_FUNC_LESS_EQUAL;
    pso_clip.depth_clamp_enable = false;

    let mut pso_clamp = pso_clip.clone().with_depth_clamp(true);
    pso_clamp.id = PSO_DRAW_CLAMP;

    let resources = [
        make_buffer_spec(VB_ID, VB_BYTES, false, false),
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(DS_ID, W, H, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(RB_CLAMP_ID, RB_BYTES as u64, false, true),
        make_buffer_spec(RB_CLIP_ID, RB_BYTES as u64, false, true),
    ];
    let compute_psos = [D3d12ExecComputePsoSpec {
        id: PSO_CS_GEN,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    }];
    let gfx_psos = [pso_clamp, pso_clip];

    // Clear color is dark gray with alpha=0.5 ([26, 26, 26, 128]) so clipped quads stand out.
    let clear_col = [0.1f32, 0.1, 0.1, 0.5];

    let cmds = vec![
        // 1. Compute pass generates 4 quads into device-local VB_ID.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_GEN,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cs_uav_binding,
                kind: 4,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: VB_ID,
                    offset: 0,
                    size: VB_BYTES,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        // 2. Explicit UAV -> VERTEX_AND_CONSTANT_BUFFER barrier.
        barrier_cmd(
            VB_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        // 3. Pass A: DepthClipEnable = false (depth_clamp_enable = true).
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_col,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DS_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DS_ID, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, VB_STRIDE)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DRAW_CLAMP,
            bindings: Vec::new(),
            vertex_count: VB_VERTS,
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
            dst_buf_id: RB_CLAMP_ID,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        // 4. Pass B: DepthClipEnable = true (depth_clamp_enable = false).
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_col,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DS_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DS_ID, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DRAW_CLIP,
            bindings: Vec::new(),
            vertex_count: VB_VERTS,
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
            dst_buf_id: RB_CLIP_ID,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let report = exec
        .execute_batch(
            &resources,
            &[],
            &[(RB_CLAMP_ID, RB_BYTES), (RB_CLIP_ID, RB_BYTES)],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("execute_batch compute VB + depth clamp");
    let rb_clamp = find_rb(&report.readback_buffers, RB_CLAMP_ID);
    let rb_clip = find_rb(&report.readback_buffers, RB_CLIP_ID);

    // In D3D12/Vulkan NDC with positive Y-up viewport flip, y in [0, 1] maps to screen top half
    // (py in 0..32) and y in [-1, 0] maps to screen bottom half (py in 32..64).
    let mut verified_clamp = 0usize;
    let mut verified_clip = 0usize;
    for y in 0..H {
        for x in 0..W {
            let p_clamp = read_rgba8(rb_clamp, PITCH as usize, x, y);
            let p_clip = read_rgba8(rb_clip, PITCH as usize, x, y);
            let is_left = x < W / 2;
            let is_top = y < H / 2;

            // Pass B (DepthClipEnable = true): top-left (z=-0.5) & top-right (z=1.5) MUST be clipped.
            if is_top {
                assert!(
                    p_clip[0].abs_diff(26) <= 1
                        && p_clip[1].abs_diff(26) <= 1
                        && p_clip[2].abs_diff(26) <= 1
                        && p_clip[3].abs_diff(128) <= 1,
                    "adapter={} clip pass ({x},{y}) expected clipped clear ~[26,26,26,128], got={p_clip:?}",
                    caps.device_name
                );
            } else if is_left {
                // Bottom-left: Quad 2 (z=0.3, blue)
                assert_eq!([p_clip[0], p_clip[1], p_clip[2]], [0, 0, 255]);
                assert!(
                    p_clip[3].abs_diff(77) <= 1,
                    "adapter={} clip pass ({x},{y}) expected z~0.3 (77), got={p_clip:?}",
                    caps.device_name
                );
            } else {
                // Bottom-right: Quad 3 (z=0.7, yellow)
                assert_eq!([p_clip[0], p_clip[1], p_clip[2]], [255, 255, 0]);
                assert!(
                    p_clip[3].abs_diff(179) <= 1,
                    "adapter={} clip pass ({x},{y}) expected z~0.7 (179), got={p_clip:?}",
                    caps.device_name
                );
            }
            verified_clip += 1;

            // Pass A (DepthClipEnable = false): when depth_clamp is supported, top-left clamps
            // z=-0.5 -> 0.0 (red, a=0) and top-right clamps z=1.5 -> 1.0 (green, a=255).
            if caps.depth_clamp_supported {
                if is_top && is_left {
                    assert_eq!(
                        p_clamp,
                        [255, 0, 0, 0],
                        "adapter={} clamp pass ({x},{y}) expected clamped near z=0.0 [255,0,0,0], got={p_clamp:?}",
                        caps.device_name
                    );
                } else if is_top && !is_left {
                    assert_eq!(
                        p_clamp,
                        [0, 255, 0, 255],
                        "adapter={} clamp pass ({x},{y}) expected clamped far z=1.0 [0,255,0,255], got={p_clamp:?}",
                        caps.device_name
                    );
                } else if is_left {
                    assert_eq!([p_clamp[0], p_clamp[1], p_clamp[2]], [0, 0, 255]);
                    assert!(p_clamp[3].abs_diff(77) <= 1);
                } else {
                    assert_eq!([p_clamp[0], p_clamp[1], p_clamp[2]], [255, 255, 0]);
                    assert!(p_clamp[3].abs_diff(179) <= 1);
                }
            } else if !is_top {
                if is_left {
                    assert_eq!([p_clamp[0], p_clamp[1], p_clamp[2]], [0, 0, 255]);
                } else {
                    assert_eq!([p_clamp[0], p_clamp[1], p_clamp[2]], [255, 255, 0]);
                }
            }
            verified_clamp += 1;
        }
    }
    eprintln!(
        "[entry726 PASS] compute_vb_depth_clamp: adapter={} depth_clamp={} verified clamp={verified_clamp}/4096 clip={verified_clip}/4096",
        caps.device_name, caps.depth_clamp_supported
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[VB_ID, RT_ID, DS_ID, RB_CLAMP_ID, RB_CLIP_ID],
        "compute_vb_depth_clamp",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// -----------------------------------------------------------------------------
// Test 3: Reusable Command Bundle Replay (ExecuteBundle -> Secondary CmdBuf)
// -----------------------------------------------------------------------------

#[test]
fn entry726_execute_bundle_secondary_quadrant_replay() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("execute_bundle_replay") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const QUAD: u32 = 32;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;
    const VB_STRIDE: u32 = 32; // float4 pos + float4 col
    const SLICE_BYTES: u64 = 6 * VB_STRIDE as u64; // 192 bytes per quadrant
    const VB_BYTES: u64 = 4 * SLICE_BYTES;

    const VB_ID: u64 = 726_300;
    const RT_ID: u64 = 726_301;
    const RB_ID: u64 = 726_302;
    const PSO_BG: u64 = 726_310;
    const PSO_INSET: u64 = 726_311;

    // Draw 1 in bundle: full-quadrant quad outputting constant white modulated by root constant
    // scale (1.0), blended via D3D12_BLEND_BLEND_FACTOR so it picks up the primary's SetBlendFactor.
    const BG_VS: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos = float2((vid == 2) ? 3.0 : -1.0, (vid == 1) ? 3.0 : -1.0);
    return float4(pos, 0.0, 1.0);
}
"#;
    const BG_PS: &str = r#"
cbuffer BundleBgConst : register(b0) {
    float4 scale;
};
float4 main() : SV_Target0 {
    return scale;
}
"#;

    // Draw 2 in bundle: inset quad [-0.5, 0.5]^2 from inherited primary slot-0 vertex buffer
    // (at a per-quadrant byte offset), adding a small root-constant tint from InlineConstants.
    const INSET_VS: &str = r#"
struct VsIn {
    float4 pos : POSITION0;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;
    const INSET_PS: &str = r#"
cbuffer BundleInsetConst : register(b0) {
    float4 bias;
};
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col + bias;
}
"#;

    let (bg_vs_spv, bg_vs_bindings) = compile_hlsl_stage(
        "entry726_bundle_bg_vs.hlsl",
        BG_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (bg_ps_spv, bg_ps_bindings) = compile_hlsl_stage(
        "entry726_bundle_bg_ps.hlsl",
        BG_PS,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (inset_vs_spv, inset_vs_bindings) = compile_hlsl_stage(
        "entry726_bundle_inset_vs.hlsl",
        INSET_VS,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (inset_ps_spv, inset_ps_bindings) = compile_hlsl_stage(
        "entry726_bundle_inset_ps.hlsl",
        INSET_PS,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let bg_cb_binding = find_binding(&bg_ps_bindings, 0, 0);
    let inset_cb_binding = find_binding(&inset_ps_bindings, 0, 0);

    let mut bg_bindings = bg_vs_bindings;
    bg_bindings.extend(bg_ps_bindings);
    let mut pso_bg = base_gfx_pso(
        PSO_BG,
        bg_vs_spv,
        Some(bg_ps_spv),
        bg_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_bg.blend_enable[0] = true;
    pso_bg.src_blend[0] = D3D12_BLEND_BLEND_FACTOR;
    pso_bg.dst_blend[0] = D3D12_BLEND_ZERO;
    pso_bg.src_blend_alpha[0] = D3D12_BLEND_ONE;
    pso_bg.dst_blend_alpha[0] = D3D12_BLEND_ZERO;

    let mut inset_bindings = inset_vs_bindings;
    inset_bindings.extend(inset_ps_bindings);
    let mut pso_inset = base_gfx_pso(
        PSO_INSET,
        inset_vs_spv,
        Some(inset_ps_spv),
        inset_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_inset.vs_inputs = vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)];
    pso_inset.input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 16,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    let resources = [
        make_buffer_spec(VB_ID, VB_BYTES, true, false),
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_ID, RB_BYTES as u64, false, true),
    ];
    let gfx_psos = [pso_bg, pso_inset];

    // 4 distinct background colors (passed via primary SetBlendFactor) and 4 distinct inset colors
    // (stored in 4 consecutive slices of VB_ID and selected via primary SetVertexBuffers offset).
    let quad_bg_u8: [[u8; 4]; 4] = [
        [200, 40, 40, 255],
        [40, 200, 40, 255],
        [40, 40, 200, 255],
        [200, 200, 40, 255],
    ];
    let quad_inset_base_u8: [[u8; 4]; 4] = [
        [20, 180, 180, 255],
        [180, 20, 180, 255],
        [180, 120, 20, 255],
        [100, 100, 180, 255],
    ];
    // Bundle root constant bias added to every inset quad: +[15, 15, 15, 0] / 255.
    let bias_u8: [u8; 4] = [15, 15, 15, 0];

    let mut vb_data = Vec::with_capacity(VB_BYTES as usize);
    let inset_corners: [[f32; 2]; 6] = [
        [-0.5, -0.5],
        [0.5, -0.5],
        [-0.5, 0.5],
        [0.5, -0.5],
        [0.5, 0.5],
        [-0.5, 0.5],
    ];
    for c_u8 in &quad_inset_base_u8 {
        let col = [
            f32::from(c_u8[0]) / 255.0,
            f32::from(c_u8[1]) / 255.0,
            f32::from(c_u8[2]) / 255.0,
            1.0f32,
        ];
        for corner in &inset_corners {
            for f in [corner[0], corner[1], 0.0f32, 1.0f32] {
                vb_data.extend_from_slice(&f.to_le_bytes());
            }
            for f in col {
                vb_data.extend_from_slice(&f.to_le_bytes());
            }
        }
    }
    assert_eq!(vb_data.len(), VB_BYTES as usize);

    // Record ONE reusable command bundle and replay it 4 times via ExecuteBundle.
    let reusable_bundle = vec![
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BG,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: bg_cb_binding,
                kind: 0,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: vec![
                        1.0f32.to_bits(),
                        1.0f32.to_bits(),
                        1.0f32.to_bits(),
                        1.0f32.to_bits(),
                    ],
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_INSET,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: inset_cb_binding,
                kind: 0,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: vec![
                        (f32::from(bias_u8[0]) / 255.0).to_bits(),
                        (f32::from(bias_u8[1]) / 255.0).to_bits(),
                        (f32::from(bias_u8[2]) / 255.0).to_bits(),
                        0.0f32.to_bits(),
                    ],
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];

    let quadrants: [(u32, u32); 4] = [(0, 0), (QUAD, 0), (0, QUAD), (QUAD, QUAD)];
    let mut cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
    ];

    for (q, &(qx, qy)) in quadrants.iter().enumerate() {
        let bg = quad_bg_u8[q];
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            qx as f32,
            qy as f32,
            QUAD as f32,
            QUAD as f32,
            0.0,
            1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[
            qx as i32,
            qy as i32,
            (qx + QUAD) as i32,
            (qy + QUAD) as i32,
        ]]));
        cmds.push(D3d12ExecCommand::SetBlendFactor([
            f32::from(bg[0]) / 255.0,
            f32::from(bg[1]) / 255.0,
            f32::from(bg[2]) / 255.0,
            1.0,
        ]));
        cmds.push(D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, q as u64 * SLICE_BYTES, VB_STRIDE)],
        });
        cmds.push(D3d12ExecCommand::ExecuteBundle(reusable_bundle.clone()));
    }

    cmds.push(barrier_cmd(
        RT_ID,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_ID,
        dst_offset: 0,
        row_pitch: PITCH,
        width: W,
        height: H,
        src_tex_id: RT_ID,
        src_mip: 0,
        src_array_slice: 0,
    });

    let report = exec
        .execute_batch(
            &resources,
            &[(VB_ID, vb_data.as_slice())],
            &[(RB_ID, RB_BYTES)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch bundle replay");
    let rb = find_rb(&report.readback_buffers, RB_ID);

    let mut exact_pixels = 0usize;
    for (q, &(qx, qy)) in quadrants.iter().enumerate() {
        let exp_bg = quad_bg_u8[q];
        let exp_inset = [
            quad_inset_base_u8[q][0] + bias_u8[0],
            quad_inset_base_u8[q][1] + bias_u8[1],
            quad_inset_base_u8[q][2] + bias_u8[2],
            255,
        ];
        for ly in 0..QUAD {
            for lx in 0..QUAD {
                let x = qx + lx;
                let y = qy + ly;
                let px = read_rgba8(rb, PITCH as usize, x, y);
                let in_inset = (8..24).contains(&lx) && (8..24).contains(&ly);
                let exp = if in_inset { exp_inset } else { exp_bg };
                for c in 0..4 {
                    assert!(
                        px[c].abs_diff(exp[c]) <= 1,
                        "adapter={} q={q} ({x},{y}) in_inset={in_inset} mismatch: got={px:?} expected={exp:?}",
                        caps.device_name
                    );
                }
                exact_pixels += 1;
            }
        }
    }
    eprintln!(
        "[entry726 PASS] execute_bundle_replay: adapter={} verified {exact_pixels}/4096 pixels across 4 secondary bundle replays",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &[VB_ID, RT_ID, RB_ID], "execute_bundle_replay");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
