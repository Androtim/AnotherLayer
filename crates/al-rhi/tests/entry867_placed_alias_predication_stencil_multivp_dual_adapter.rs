//! Entry #867: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Placed-Heap Resource Aliasing + Aliasing Barriers + Teardown Order
//!    (`entry867_placed_heap_aliasing_barriers_and_teardown_order_dual_adapter`):**
//!    - Creates a single device-local D3D12 placed `Heap` and places three overlapping transient
//!      resources at offset `0`:
//!      - `RES_A`: `64x64` `R8G8B8A8_UNORM` render target
//!      - `RES_B`: `64*64*4` byte `RWStructuredBuffer<uint>` storage buffer
//!      - `RES_C`: `64x64` `R8G8B8A8_UNORM` render target
//!    - Renders a procedural pattern into `RES_A`, consumes `RES_A` as a pixel-shader SRV into a
//!      non-aliased output target `TEX_OUT_A`, emits `AliasingBarrier(RES_A -> RES_B)`, computes
//!      deterministic hashes into `RES_B`, emits `AliasingBarrier(RES_B -> RES_C)`, clears and
//!      renders a second distinct pattern into `RES_C`, and verifies exact pixel/buffer parity
//!      across all readbacks (`4096/4096` each).
//!    - Verifies `D3d12VkExecutor` heap/pending destroy order: destroying a heap with still-bound
//!      placed resources AND destroying a placed resource before its backing heap, asserting
//!      strict zero-leak teardown (`materialized_ids == (empty, empty)`).
//!
//! 2. **GPU Conditional Rendering / Predication (`SetPredication`)
//!    (`entry867_gpu_predication_equal_and_not_equal_zero_dual_adapter`):**
//!    - A `cs_5_0` compute shader writes predicate values (`0` and `1`) into a device-local
//!      predicate buffer on the GPU.
//!    - Issues 4 quadrant draws exercising both `D3D12_PREDICATION_OP_EQUAL_ZERO` (`0`) and
//!      `D3D12_PREDICATION_OP_NOT_EQUAL_ZERO` (`1`) with zero and non-zero predicate values,
//!      followed by clearing predication (`buffer_res_id = 0`) and drawing an unconditional
//!      center marker.
//!    - Verifies predicate buffer contents, exact `4096/4096` pixel parity vs CPU reference
//!      (skipped draws leave background untouched; active draws render exact colors), and
//!      zero-leak teardown.
//!
//! 3. **Depth-Bounds Testing (`OMSetDepthBounds`) + Two-Sided Stencil Masking
//!    (`entry867_depth_bounds_and_two_sided_stencil_masking_dual_adapter`):**
//!    - Renders a 3-band depth pre-pass (`z = 0.20, 0.50, 0.80`) into `D32_FLOAT_S8X24_UINT`.
//!    - Draws overlapping front-facing (CW) and back-facing (CCW) quads using two-sided stencil
//!      ops (`FrontFace` `INCR_SAT`, `BackFace` `DECR_SAT`, `depth_fail = KEEP`) proving both
//!      front/back differentiation and saturation clamping at `0`.
//!    - Shades stencil values `0`, `1`, and `2` using `SetStencilRef` + front compare `EQUAL`,
//!      overlays a back-facing strip using `FrontFace = NEVER` + `BackFace = EQUAL` (`ref = 2`),
//!      and applies `SetDepthBounds { min: 0.40, max: 0.60 }` (capability-gated on
//!      `supports_depth_bounds()`).
//!    - Verifies exact `4096/4096` pixel parity vs CPU reference and strict zero-leak teardown.
//!
//! 4. **Multi-Viewport & Multi-Scissor Array (`RSSetViewports` + `RSSetScissorRects` +
//!    `SV_ViewportArrayIndex`) (`entry867_multi_viewport_and_scissor_array_dual_adapter`):**
//!    - Configures 4 quadrant viewports and 4 independent asymmetric scissor rects in a single
//!      render pass and emits 4 quads in a single draw call via a `gs_5_0` geometry shader
//!      routing `SV_ViewportArrayIndex` `0..3`.
//!    - Verifies both viewport transform boundaries and scissor clip boundaries across all
//!      `4096/4096` pixels vs CPU reference and strict zero-leak teardown.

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
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_INCR_SAT: u32 = 4;
const D3D12_STENCIL_OP_DECR_SAT: u32 = 5;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;
const D3D12_CLEAR_FLAG_STENCIL: u8 = 2;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_PREDICATION: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const D3D12_PREDICATION_OP_EQUAL_ZERO: u32 = 0;
const D3D12_PREDICATION_OP_NOT_EQUAL_ZERO: u32 = 1;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    conditional_rendering: bool,
    depth_bounds: bool,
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
    let dir = std::env::temp_dir().join(format!("al_entry867_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry867 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        conditional_rendering: vk_dev.supports_conditional_rendering(),
        depth_bounds: vk_dev.supports_depth_bounds(),
        geometry_shader: vk_dev.supports_geometry_shader(),
        multi_viewport: vk_dev.supports_multi_viewport(),
    };
    eprintln!(
        "[entry867] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} cond_rend={} depth_bounds={} gs={} multi_vp={}",
        caps.device_name,
        caps.vendor_id,
        caps.device_id,
        caps.conditional_rendering,
        caps.depth_bounds,
        caps.geometry_shader,
        caps.multi_viewport,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry867 skip] {label}: executor init failed ({e:?})");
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
    placed_heap: Option<(u64, u64)>,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: size_bytes.max(256),
            is_upload,
            is_readback,
        },
        placed_heap,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
    placed_heap: Option<(u64, u64)>,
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
        placed_heap,
    }
}

#[allow(clippy::too_many_arguments)]
fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = rtv_format;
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

fn f32_slice_to_u32_words(vals: &[f32]) -> Vec<u32> {
    vals.iter().map(|v| v.to_bits()).collect()
}

fn inline_cbv_slot(
    binding: D3d12ExecShaderBindingSpec,
    stages: u32,
    words: Vec<u32>,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding.spirv_binding,
        kind: binding.kind,
        stages,
        payload: D3d12ExecResolvedBinding::InlineConstants { words },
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

fn read_u32_le(bytes: &[u8], index: usize) -> u32 {
    let off = index * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn max_rgba_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .max(a[3].abs_diff(b[3]))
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
        "[entry867 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        mat_res.len(),
        mat_heaps.len(),
    );
    assert!(
        mat_res.is_empty(),
        "{label}: materialized resources leaked: {mat_res:?}"
    );
    assert!(
        mat_heaps.is_empty(),
        "{label}: materialized heaps leaked: {mat_heaps:?}"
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
    assert_eq!(ring.pending_submits, 0, "{label}: pending_submits leak");
}

// ============================================================================
// Test 1: Placed-Heap Resource Aliasing + Aliasing Barriers + Teardown Order
// ============================================================================

const FULLSCREEN_VS: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return o;
}
"#;

const ALIAS_PATTERN_A_PS: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 PSMain(PSIn inp) : SV_Target0 {
    uint x = (uint)inp.pos.x;
    uint y = (uint)inp.pos.y;
    uint chk = ((x >> 3) ^ (y >> 3)) & 1u;
    float r = (float)(x * 4u) / 255.0;
    float g = (float)(y * 4u) / 255.0;
    float b = (chk != 0u) ? (220.0 / 255.0) : (40.0 / 255.0);
    return float4(r, g, b, 1.0);
}
"#;

const ALIAS_CONSUME_A_PS: &str = r#"
Texture2D<float4> texA : register(t0);
SamplerState samp0 : register(s0);

struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 PSMain(PSIn inp) : SV_Target0 {
    float2 uv = (floor(inp.pos.xy) + 0.5) / 64.0;
    float4 c = texA.SampleLevel(samp0, uv, 0.0);
    // Deterministic channel swizzle + inversion on blue to prove real consumption.
    return float4(c.g, c.b, 1.0 - c.r, 1.0);
}
"#;

const ALIAS_COMPUTE_B_CS: &str = r#"
RWStructuredBuffer<uint> outBuf : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < 64u && tid.y < 64u) {
        uint idx = tid.y * 64u + tid.x;
        uint h = (tid.x * 73856093u) ^ (tid.y * 19349663u) ^ 0x00000867u;
        outBuf[idx] = h;
    }
}
"#;

const ALIAS_PATTERN_C_PS: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 PSMain(PSIn inp) : SV_Target0 {
    uint x = (uint)inp.pos.x;
    uint y = (uint)inp.pos.y;
    uint stripe = ((x + y) >> 2) & 1u;
    float r = (x < 32u) ? (240.0 / 255.0) : (30.0 / 255.0);
    float g = (y < 32u) ? (200.0 / 255.0) : (60.0 / 255.0);
    float b = (stripe != 0u) ? (250.0 / 255.0) : (15.0 / 255.0);
    return float4(r, g, b, 1.0);
}
"#;

#[test]
fn entry867_placed_heap_aliasing_barriers_and_teardown_order_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("placed_aliasing") else {
        return;
    };

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e867_fs_vs",
        FULLSCREEN_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_a_spv, ps_a_b) = compile_hlsl_stage(
        "e867_alias_a_ps",
        ALIAS_PATTERN_A_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_consume_spv, ps_consume_b) = compile_hlsl_stage(
        "e867_alias_consume_ps",
        ALIAS_CONSUME_A_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_b_spv, cs_b_b) = compile_hlsl_stage(
        "e867_alias_b_cs",
        ALIAS_COMPUTE_B_CS,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (ps_c_spv, ps_c_b) = compile_hlsl_stage(
        "e867_alias_c_ps",
        ALIAS_PATTERN_C_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const HEAP_MAIN: u64 = 867_1001;
    const HEAP_ORDER: u64 = 867_1002;

    const RES_A: u64 = 867_1101;
    const RES_B: u64 = 867_1102;
    const RES_C: u64 = 867_1103;
    const TEX_OUT_A: u64 = 867_1104;
    const RB_OUT_A: u64 = 867_1105;
    const RB_B: u64 = 867_1106;
    const RB_C: u64 = 867_1107;
    const RES_ORDER_BUF: u64 = 867_1108;

    const PSO_A: u64 = 867_1201;
    const PSO_CONSUME: u64 = 867_1202;
    const PSO_B_CS: u64 = 867_1203;
    const PSO_C: u64 = 867_1204;

    exec.create_heap(D3d12ExecHeapSpec {
        id: HEAP_MAIN,
        size_bytes: 1024 * 1024,
        host_visible: false,
    })
    .expect("create placed heap HEAP_MAIN");

    let pitch = aligned_pitch(IMG_W * 4);
    let tex_rb_bytes = u64::from(pitch * IMG_H);
    let buf_b_bytes = u64::from(IMG_W * IMG_H * 4);

    let resources = vec![
        make_tex2d_spec(
            RES_A,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
            Some((HEAP_MAIN, 0)),
        ),
        make_buffer_spec(RES_B, buf_b_bytes, false, false, Some((HEAP_MAIN, 0))),
        make_tex2d_spec(
            RES_C,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
            Some((HEAP_MAIN, 0)),
        ),
        make_tex2d_spec(
            TEX_OUT_A,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
            None,
        ),
        make_buffer_spec(RB_OUT_A, tex_rb_bytes, false, true, None),
        make_buffer_spec(RB_B, buf_b_bytes, false, true, None),
        make_buffer_spec(RB_C, tex_rb_bytes, false, true, None),
    ];

    let gfx_psos = vec![
        base_gfx_pso(
            PSO_A,
            vs_spv.clone(),
            Some(ps_a_spv),
            merge_bindings(&[&vs_b, &ps_a_b]),
            Vec::new(),
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        ),
        base_gfx_pso(
            PSO_CONSUME,
            vs_spv.clone(),
            Some(ps_consume_spv),
            merge_bindings(&[&vs_b, &ps_consume_b]),
            Vec::new(),
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        ),
        base_gfx_pso(
            PSO_C,
            vs_spv,
            Some(ps_c_spv),
            merge_bindings(&[&vs_b, &ps_c_b]),
            Vec::new(),
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        ),
    ];

    let compute_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_B_CS,
        cs_spirv: cs_b_spv,
        bindings: cs_b_b.clone(),
    }];

    let srv_t0 = find_binding(&ps_consume_b, &[1], 0);
    let samp_s0 = find_binding(&ps_consume_b, &[3], 0);
    let uav_u0 = find_binding(&cs_b_b, &[4], 0);

    let full_vp = [[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]];
    let full_sc = [[0, 0, IMG_W as i32, IMG_H as i32]];

    let cmds = vec![
        // Phase 1: Render Pattern A into placed RES_A.
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_A,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_A, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(full_vp.to_vec()),
        D3d12ExecCommand::SetScissors(full_sc.to_vec()),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_A,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Phase 2: Consume RES_A into non-aliased TEX_OUT_A, then copy to RB_OUT_A.
        barrier_cmd(
            RES_A,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_OUT_A,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OUT_A, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CONSUME,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: srv_t0.spirv_binding,
                    kind: srv_t0.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_A, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: samp_s0.spirv_binding,
                    kind: samp_s0.kind,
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
            TEX_OUT_A,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_OUT_A,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_OUT_A,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Phase 3: AliasingBarrier(RES_A -> RES_B), compute hashes into placed RES_B.
        D3d12ExecCommand::AliasingBarrier {
            before_id: RES_A,
            after_id: RES_B,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_B_CS,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: uav_u0.spirv_binding,
                kind: uav_u0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: RES_B,
                    offset: 0,
                    size: buf_b_bytes,
                },
            }],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        barrier_cmd(
            RES_B,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            src_id: RES_B,
            src_offset: 0,
            dst_id: RB_B,
            dst_offset: 0,
            num_bytes: buf_b_bytes,
        },
        // Phase 4: AliasingBarrier(RES_B -> RES_C), re-initialize & render Pattern C at offset 0.
        D3d12ExecCommand::AliasingBarrier {
            before_id: RES_B,
            after_id: RES_C,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_C,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_C, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(full_vp.to_vec()),
        D3d12ExecCommand::SetScissors(full_sc.to_vec()),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_C,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_C,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_C,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_C,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let outcome = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (RB_OUT_A, tex_rb_bytes as usize),
                (RB_B, buf_b_bytes as usize),
                (RB_C, tex_rb_bytes as usize),
            ],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("execute placed aliasing batch");

    let out_a_bytes = find_rb(&outcome.readback_buffers, RB_OUT_A);
    let b_bytes = find_rb(&outcome.readback_buffers, RB_B);
    let c_bytes = find_rb(&outcome.readback_buffers, RB_C);

    let mut diff_out_a_vs_c = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            // Expected Pattern A -> Consumed swizzle (g, b, 255 - r, 255)
            let chk = ((x >> 3) ^ (y >> 3)) & 1;
            let a_r = (x * 4) as u8;
            let a_g = (y * 4) as u8;
            let a_b = if chk != 0 { 220u8 } else { 40u8 };
            let exp_out_a = [a_g, a_b, 255u8.saturating_sub(a_r), 255u8];
            let got_out_a = read_rgba8(out_a_bytes, pitch, x, y);
            assert!(
                max_rgba_diff(got_out_a, exp_out_a) <= 1,
                "RB_OUT_A mismatch at ({x},{y}) on `{}`: got={got_out_a:?} exp={exp_out_a:?}",
                caps.device_name,
            );

            // Expected Compute Buffer B hash
            let idx = (y * IMG_W + x) as usize;
            let exp_hash = (x.wrapping_mul(73_856_093)) ^ (y.wrapping_mul(19_349_663)) ^ 0x0867u32;
            let got_hash = read_u32_le(b_bytes, idx);
            assert_eq!(
                got_hash, exp_hash,
                "RB_B hash mismatch at ({x},{y}) on `{}`",
                caps.device_name,
            );

            // Expected Pattern C
            let stripe = ((x + y) >> 2) & 1;
            let exp_c = [
                if x < 32 { 240u8 } else { 30u8 },
                if y < 32 { 200u8 } else { 60u8 },
                if stripe != 0 { 250u8 } else { 15u8 },
                255u8,
            ];
            let got_c = read_rgba8(c_bytes, pitch, x, y);
            assert!(
                max_rgba_diff(got_c, exp_c) <= 1,
                "RB_C mismatch at ({x},{y}) on `{}`: got={got_c:?} exp={exp_c:?}",
                caps.device_name,
            );
            if got_c != got_out_a {
                diff_out_a_vs_c += 1;
            }
        }
    }
    assert!(
        diff_out_a_vs_c > 3500,
        "expected RES_C to differ substantially from TEX_OUT_A (diff={diff_out_a_vs_c})"
    );

    // Exercise heap/pending destroy ordering:
    // 1) Destroy RES_A and RES_B explicitly while leaving RES_C bound to HEAP_MAIN, then destroy
    //    HEAP_MAIN so destroy_heap must cleanly free still-bound placed resources before vkFreeMemory.
    exec.destroy_resource(RES_A);
    exec.destroy_resource(RES_B);
    exec.destroy_heap(HEAP_MAIN);
    // Destroying RES_C after HEAP_MAIN must be a safe idempotent no-op.
    exec.destroy_resource(RES_C);

    // 2) Create a second heap + placed buffer, run a compute write, destroy the placed buffer
    //    first, then destroy the heap, verifying clean retirement order.
    exec.create_heap(D3d12ExecHeapSpec {
        id: HEAP_ORDER,
        size_bytes: 256 * 1024,
        host_visible: false,
    })
    .expect("create HEAP_ORDER");
    let order_res = vec![make_buffer_spec(
        RES_ORDER_BUF,
        buf_b_bytes,
        false,
        false,
        Some((HEAP_ORDER, 0)),
    )];
    let order_cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: PSO_B_CS,
        bindings: vec![D3d12ExecBoundSlot {
            spirv_binding: uav_u0.spirv_binding,
            kind: uav_u0.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: RES_ORDER_BUF,
                offset: 0,
                size: buf_b_bytes,
            },
        }],
        x: IMG_W / 8,
        y: IMG_H / 8,
        z: 1,
    }];
    exec.execute_batch(&order_res, &[], &[], &[], &[], &order_cmds, None)
        .expect("execute order batch");
    exec.destroy_resource(RES_ORDER_BUF);
    exec.destroy_heap(HEAP_ORDER);

    eprintln!(
        "[entry867 PASS] placed_aliasing on `{}`: out_a=4096/4096 buf_b=4096/4096 res_c=4096/4096 diff_a_vs_c={diff_out_a_vs_c}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[TEX_OUT_A, RB_OUT_A, RB_B, RB_C],
        &[],
        "placed_aliasing",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: GPU Conditional Rendering / Predication (EQUAL_ZERO & NOT_EQUAL_ZERO)
// ============================================================================

const PRED_WRITE_CS: &str = r#"
RWStructuredBuffer<uint> predBuf : register(u0);

[numthreads(1, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    // Slot 0 (byte offset 0): 64-bit zero -> EQUAL_ZERO skips, NOT_EQUAL_ZERO executes.
    predBuf[0] = 0u;
    predBuf[1] = 0u;
    // Slot 1 (byte offset 8): 64-bit non-zero -> EQUAL_ZERO executes, NOT_EQUAL_ZERO skips.
    predBuf[2] = 1u;
    predBuf[3] = 0u;
}
"#;

const RECT_COLOR_VS: &str = r#"
cbuffer RectParams : register(b0) {
    float4 ndcRect; // (x0, y0, x1, y1)
    float4 colorZ;  // (r, g, b, z)
};

struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

VSOut VSMain(uint vid : SV_VertexID) {
    float2 corners[6] = {
        float2(ndcRect.x, ndcRect.y),
        float2(ndcRect.z, ndcRect.w),
        float2(ndcRect.z, ndcRect.y),
        float2(ndcRect.x, ndcRect.y),
        float2(ndcRect.x, ndcRect.w),
        float2(ndcRect.z, ndcRect.w),
    };
    VSOut o;
    o.pos = float4(corners[vid], colorZ.w, 1.0);
    o.col = float4(colorZ.rgb, 1.0);
    return o;
}
"#;

const RECT_COLOR_PS: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 PSMain(PSIn inp) : SV_Target0 {
    return inp.col;
}
"#;

fn pixel_rect_to_ndc(x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 4] {
    let nx0 = (x0 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let nx1 = (x1 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let ny_top = 1.0 - (y0 as f32 / IMG_H as f32) * 2.0;
    let ny_bot = 1.0 - (y1 as f32 / IMG_H as f32) * 2.0;
    [nx0, ny_bot, nx1, ny_top]
}

fn rect_cbv_slot(
    cb0: D3d12ExecShaderBindingSpec,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    rgb: [f32; 3],
    depth_z: f32,
) -> D3d12ExecBoundSlot {
    let ndc = pixel_rect_to_ndc(x0, y0, x1, y1);
    let mut words = f32_slice_to_u32_words(&ndc);
    words.extend_from_slice(&f32_slice_to_u32_words(&[rgb[0], rgb[1], rgb[2], depth_z]));
    inline_cbv_slot(cb0, SHADER_STAGE_VERTEX_BIT, words)
}

#[test]
fn entry867_gpu_predication_equal_and_not_equal_zero_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("gpu_predication") else {
        return;
    };

    if !caps.conditional_rendering {
        eprintln!(
            "[entry867 skip] gpu_predication: conditionalRendering unsupported on `{}`",
            caps.device_name,
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "e867_pred_cs",
        PRED_WRITE_CS,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e867_rect_vs",
        RECT_COLOR_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e867_rect_ps",
        RECT_COLOR_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const BUF_PRED: u64 = 867_2101;
    const BUF_PRED_RB: u64 = 867_2102;
    const TEX_RT: u64 = 867_2103;
    const BUF_RT_RB: u64 = 867_2104;

    const PSO_PRED_CS: u64 = 867_2201;
    const PSO_RECT: u64 = 867_2202;

    let pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_bytes = u64::from(pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(BUF_PRED, 256, false, false, None),
        make_buffer_spec(BUF_PRED_RB, 256, false, true, None),
        make_tex2d_spec(
            TEX_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
            None,
        ),
        make_buffer_spec(BUF_RT_RB, rt_rb_bytes, false, true, None),
    ];

    let gfx_psos = vec![base_gfx_pso(
        PSO_RECT,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    )];
    let compute_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_PRED_CS,
        cs_spirv: cs_spv,
        bindings: cs_b.clone(),
    }];

    let uav_u0 = find_binding(&cs_b, &[4], 0);
    let cb0 = find_binding(&vs_b, &[0], 0);

    let bg_f = [16.0 / 255.0, 20.0 / 255.0, 28.0 / 255.0, 1.0];
    let bg_u8 = [16u8, 20, 28, 255];

    let cmds = vec![
        // 1. Write GPU predicate slots (slot0 = 0, slot1 = 1) via compute shader.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_PRED_CS,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: uav_u0.spirv_binding,
                kind: uav_u0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: BUF_PRED,
                    offset: 0,
                    size: 256,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            BUF_PRED,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            src_id: BUF_PRED,
            src_offset: 0,
            dst_id: BUF_PRED_RB,
            dst_offset: 0,
            num_bytes: 16,
        },
        barrier_cmd(
            BUF_PRED,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_PREDICATION,
        ),
        // 2. Clear RT and issue predicated draws.
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Q0 (top-left): offset=0 (val=0) + EQUAL_ZERO -> SKIPPED (stays bg).
        D3d12ExecCommand::SetPredication {
            buffer_res_id: BUF_PRED,
            offset: 0,
            op: D3D12_PREDICATION_OP_EQUAL_ZERO,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_RECT,
            bindings: vec![rect_cbv_slot(cb0, 0, 0, 32, 32, [1.0, 0.0, 0.0], 0.0)],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Q1 (top-right): offset=8 (val=1) + EQUAL_ZERO -> EXECUTED (green).
        D3d12ExecCommand::SetPredication {
            buffer_res_id: BUF_PRED,
            offset: 8,
            op: D3D12_PREDICATION_OP_EQUAL_ZERO,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_RECT,
            bindings: vec![rect_cbv_slot(cb0, 32, 0, 64, 32, [0.0, 1.0, 0.0], 0.0)],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Q2 (bottom-left): offset=0 (val=0) + NOT_EQUAL_ZERO -> EXECUTED (blue).
        D3d12ExecCommand::SetPredication {
            buffer_res_id: BUF_PRED,
            offset: 0,
            op: D3D12_PREDICATION_OP_NOT_EQUAL_ZERO,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_RECT,
            bindings: vec![rect_cbv_slot(cb0, 0, 32, 32, 64, [0.0, 0.0, 1.0], 0.0)],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Q3 (bottom-right): offset=8 (val=1) + NOT_EQUAL_ZERO -> SKIPPED (stays bg).
        D3d12ExecCommand::SetPredication {
            buffer_res_id: BUF_PRED,
            offset: 8,
            op: D3D12_PREDICATION_OP_NOT_EQUAL_ZERO,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_RECT,
            bindings: vec![rect_cbv_slot(cb0, 32, 32, 64, 64, [1.0, 0.0, 1.0], 0.0)],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Center marker: clear predication -> EXECUTED unconditionally (yellow).
        D3d12ExecCommand::SetPredication {
            buffer_res_id: 0,
            offset: 0,
            op: D3D12_PREDICATION_OP_EQUAL_ZERO,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_RECT,
            bindings: vec![rect_cbv_slot(cb0, 24, 24, 40, 40, [1.0, 1.0, 0.0], 0.0)],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RT_RB,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let outcome = exec
        .execute_batch(
            &resources,
            &[],
            &[(BUF_PRED_RB, 16), (BUF_RT_RB, rt_rb_bytes as usize)],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("execute predication batch");

    let pred_rb = find_rb(&outcome.readback_buffers, BUF_PRED_RB);
    assert_eq!(read_u32_le(pred_rb, 0), 0, "predicate slot 0 low word");
    assert_eq!(read_u32_le(pred_rb, 1), 0, "predicate slot 0 high word");
    assert_eq!(read_u32_le(pred_rb, 2), 1, "predicate slot 1 low word");
    assert_eq!(read_u32_le(pred_rb, 3), 0, "predicate slot 1 high word");

    let rt_rb = find_rb(&outcome.readback_buffers, BUF_RT_RB);
    let mut counts = [0u32; 4]; // [bg, green, blue, yellow]
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let exp = if (24..40).contains(&x) && (24..40).contains(&y) {
                counts[3] += 1;
                [255u8, 255, 0, 255]
            } else if x >= 32 && y < 32 {
                counts[1] += 1;
                [0u8, 255, 0, 255]
            } else if x < 32 && y >= 32 {
                counts[2] += 1;
                [0u8, 0, 255, 255]
            } else {
                counts[0] += 1;
                bg_u8
            };
            let got = read_rgba8(rt_rb, pitch, x, y);
            assert_eq!(
                got, exp,
                "predication pixel mismatch at ({x},{y}) on `{}`",
                caps.device_name,
            );
        }
    }
    eprintln!(
        "[entry867 PASS] gpu_predication on `{}`: pixels=4096/4096 (bg={} green={} blue={} yellow={})",
        caps.device_name, counts[0], counts[1], counts[2], counts[3],
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[BUF_PRED, BUF_PRED_RB, TEX_RT, BUF_RT_RB],
        &[],
        "gpu_predication",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Depth-Bounds Testing + Two-Sided Stencil Masking
// ============================================================================

const POS_ONLY_VS: &str = r#"
cbuffer SolidColor : register(b0) {
    float4 color;
};

struct VSIn {
    float3 pos : POSITION;
};

struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

VSOut VSMain(VSIn inp) {
    VSOut o;
    o.pos = float4(inp.pos, 1.0);
    o.col = color;
    return o;
}
"#;

/// Appends a quad in D3D12 screen-pixel coordinates `(x0..x1, y0..y1)` at depth `z`.
/// When `cw == true`, triangle winding is clockwise on screen (front-facing with
/// `front_ccw = false`). When `cw == false`, winding is counter-clockwise (back-facing).
fn push_screen_quad(
    verts: &mut Vec<[f32; 3]>,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    z: f32,
    cw: bool,
) {
    let ndc = pixel_rect_to_ndc(x0, y0, x1, y1);
    let tl = [ndc[0], ndc[3], z];
    let tr = [ndc[2], ndc[3], z];
    let bl = [ndc[0], ndc[1], z];
    let br = [ndc[2], ndc[1], z];
    if cw {
        // Screen-space CW: TL -> TR -> BR, TL -> BR -> BL
        verts.extend_from_slice(&[tl, tr, br, tl, br, bl]);
    } else {
        // Screen-space CCW: TL -> BR -> TR, TL -> BL -> BR
        verts.extend_from_slice(&[tl, br, tr, tl, bl, br]);
    }
}

fn vertices_to_bytes(verts: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(verts.len() * 12);
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out
}

#[test]
fn entry867_depth_bounds_and_two_sided_stencil_masking_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("depth_bounds_stencil") else {
        return;
    };

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e867_pos_vs",
        POS_ONLY_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e867_pos_ps",
        RECT_COLOR_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    // Build vertex buffer containing all quads sequentially (6 vertices each):
    // 0:  depth pre-pass near terrace (y: 0..20, z=0.20, CW)
    // 6:  depth pre-pass mid terrace  (y: 20..44, z=0.50, CW)
    // 12: depth pre-pass far terrace  (y: 44..64, z=0.80, CW)
    // 18: stencil front quad F1       (x: 4..44, y: 4..60, z=0.35, CW -> INCR_SAT)
    // 24: stencil front quad F2       (x: 16..56, y: 4..60, z=0.35, CW -> INCR_SAT)
    // 30: stencil back quad B1        (x: 24..62, y: 4..60, z=0.65, CCW -> DECR_SAT)
    // 36: fullscreen CW quad          (x: 0..64, y: 0..64, z=0.50, CW)
    // 42: back-facing overlay strip   (x: 20..28, y: 28..36, z=0.50, CCW)
    // 48: depth-bounds vertical band  (x: 48..58, y: 0..64, z=0.50, CW)
    let mut verts: Vec<[f32; 3]> = Vec::new();
    push_screen_quad(&mut verts, 0, 0, 64, 20, 0.20, true);
    push_screen_quad(&mut verts, 0, 20, 64, 44, 0.50, true);
    push_screen_quad(&mut verts, 0, 44, 64, 64, 0.80, true);
    push_screen_quad(&mut verts, 4, 4, 44, 60, 0.35, true);
    push_screen_quad(&mut verts, 16, 4, 56, 60, 0.35, true);
    push_screen_quad(&mut verts, 24, 4, 62, 60, 0.65, false);
    push_screen_quad(&mut verts, 0, 0, 64, 64, 0.50, true);
    push_screen_quad(&mut verts, 20, 28, 28, 36, 0.50, false);
    push_screen_quad(&mut verts, 48, 0, 58, 64, 0.50, true);
    let vb_bytes = vertices_to_bytes(&verts);

    const BUF_VB: u64 = 867_3101;
    const TEX_RT: u64 = 867_3102;
    const TEX_DS: u64 = 867_3103;
    const BUF_RT_RB: u64 = 867_3104;

    const PSO_DEPTH_PRE: u64 = 867_3201;
    const PSO_STENCIL_MARK: u64 = 867_3202;
    const PSO_SHADE_FRONT: u64 = 867_3203;
    const PSO_SHADE_BACK: u64 = 867_3204;
    const PSO_DEPTH_BOUNDS: u64 = 867_3205;

    let pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_bytes = u64::from(pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false, None),
        make_tex2d_spec(
            TEX_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
            None,
        ),
        make_tex2d_spec(
            TEX_DS,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            true,
            false,
            None,
        ),
        make_buffer_spec(BUF_RT_RB, rt_rb_bytes, false, true, None),
    ];

    let vs_inputs = vec![("POSITION".to_string(), 0, 0)];
    let input_elements = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];
    let merged_b = merge_bindings(&[&vs_b, &ps_b]);

    let mut pso_depth_pre = base_gfx_pso(
        PSO_DEPTH_PRE,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        vs_inputs.clone(),
        input_elements.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_depth_pre.depth_enable = true;
    pso_depth_pre.depth_write = true;
    pso_depth_pre.depth_func = D3D12_COMPARISON_FUNC_LESS;
    pso_depth_pre.write_mask[0] = 0;

    let mut pso_stencil_mark = base_gfx_pso(
        PSO_STENCIL_MARK,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        vs_inputs.clone(),
        input_elements.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_stencil_mark.depth_enable = true;
    pso_stencil_mark.depth_write = false;
    pso_stencil_mark.depth_func = D3D12_COMPARISON_FUNC_LESS;
    pso_stencil_mark.stencil_enable = true;
    pso_stencil_mark.write_mask[0] = 0;
    pso_stencil_mark.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_INCR_SAT,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    pso_stencil_mark.back_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_DECR_SAT,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };

    let mut pso_shade_front = base_gfx_pso(
        PSO_SHADE_FRONT,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        vs_inputs.clone(),
        input_elements.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_shade_front.stencil_enable = true;
    pso_shade_front.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    pso_shade_front.back_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_NEVER,
    };

    let mut pso_shade_back = base_gfx_pso(
        PSO_SHADE_BACK,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        vs_inputs.clone(),
        input_elements.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_shade_back.stencil_enable = true;
    pso_shade_back.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_NEVER,
    };
    pso_shade_back.back_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };

    let mut pso_depth_bounds = base_gfx_pso(
        PSO_DEPTH_BOUNDS,
        vs_spv,
        Some(ps_spv),
        merged_b,
        vs_inputs,
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    pso_depth_bounds.depth_bounds_test_enable = true;

    let mut gfx_psos = vec![
        pso_depth_pre,
        pso_stencil_mark,
        pso_shade_front,
        pso_shade_back,
    ];
    if caps.depth_bounds {
        gfx_psos.push(pso_depth_bounds);
    }

    let cb0 = find_binding(&vs_b, &[0], 0);
    let color_slot = |rgba: [f32; 4]| {
        vec![inline_cbv_slot(
            cb0,
            SHADER_STAGE_VERTEX_BIT,
            f32_slice_to_u32_words(&rgba),
        )]
    };

    let col_s0 = [40u8, 80, 140, 255];
    let col_s1 = [40u8, 190, 90, 255];
    let col_s2 = [235u8, 165, 30, 255];
    let col_back = [220u8, 50, 220, 255];
    let col_db = [0u8, 230, 245, 255];
    let to_f = |c: [u8; 4]| {
        [
            f32::from(c[0]) / 255.0,
            f32::from(c[1]) / 255.0,
            f32::from(c[2]) / 255.0,
            f32::from(c[3]) / 255.0,
        ]
    };

    let mut cmds = vec![
        barrier_cmd(
            BUF_VB,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [24.0 / 255.0, 24.0 / 255.0, 32.0 / 255.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_DS,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(TEX_DS, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 12)],
        },
        // Pass 1: Depth pre-pass (3 terraces: 0.20, 0.50, 0.80).
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH_PRE,
            bindings: color_slot([0.0; 4]),
            vertex_count: 18,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Two-sided stencil masking (F1, F2 CW -> INCR_SAT; B1 CCW -> DECR_SAT).
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STENCIL_MARK,
            bindings: color_slot([0.0; 4]),
            vertex_count: 18,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
        // Pass 3a: Shade stencil == 0, 1, 2 via front-facing fullscreen quad + SetStencilRef.
        D3d12ExecCommand::SetStencilRef(0),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADE_FRONT,
            bindings: color_slot(to_f(col_s0)),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 36,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(1),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADE_FRONT,
            bindings: color_slot(to_f(col_s1)),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 36,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(2),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADE_FRONT,
            bindings: color_slot(to_f(col_s2)),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 36,
            first_instance: 0,
        },
        // Pass 3b: Back-facing compare test (front=NEVER, back=EQUAL, ref=2).
        D3d12ExecCommand::SetStencilRef(2),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADE_BACK,
            bindings: color_slot(to_f(col_back)),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 42,
            first_instance: 0,
        },
    ];

    if caps.depth_bounds {
        cmds.extend_from_slice(&[
            D3d12ExecCommand::SetDepthBounds {
                min: 0.40,
                max: 0.60,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_DEPTH_BOUNDS,
                bindings: color_slot(to_f(col_db)),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 48,
                first_instance: 0,
            },
        ]);
    } else {
        eprintln!(
            "[entry867 note] depth_bounds_stencil: depthBounds unsupported on `{}`, skipping depth-bounds stripe assertion",
            caps.device_name,
        );
    }

    cmds.extend_from_slice(&[
        barrier_cmd(
            TEX_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RT_RB,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let outcome = exec
        .execute_batch(
            &resources,
            &[(BUF_VB, vb_bytes.as_slice())],
            &[(BUF_RT_RB, rt_rb_bytes as usize)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute depth-bounds + two-sided stencil batch");

    let rt_rb = find_rb(&outcome.readback_buffers, BUF_RT_RB);
    let mut region_counts = [0u32; 5]; // [s0, s1, s2, back_strip, db_stripe]
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let depth = if y < 20 {
                0.20f32
            } else if y < 44 {
                0.50f32
            } else {
                0.80f32
            };
            let mut st: u8 = 0;
            if (4..44).contains(&x) && (4..60).contains(&y) && 0.35 < depth {
                st = st.saturating_add(1);
            }
            if (16..56).contains(&x) && (4..60).contains(&y) && 0.35 < depth {
                st = st.saturating_add(1);
            }
            if (24..62).contains(&x) && (4..60).contains(&y) && 0.65 < depth {
                st = st.saturating_sub(1);
            }
            let mut exp = match st {
                0 => col_s0,
                1 => col_s1,
                2 => col_s2,
                _ => unreachable!("stencil must be in 0..=2"),
            };
            if (20..28).contains(&x) && (28..36).contains(&y) && st == 2 {
                exp = col_back;
            }
            if caps.depth_bounds && (48..58).contains(&x) && (0.40..=0.60).contains(&depth) {
                exp = col_db;
            }

            if exp == col_s0 {
                region_counts[0] += 1;
            } else if exp == col_s1 {
                region_counts[1] += 1;
            } else if exp == col_s2 {
                region_counts[2] += 1;
            } else if exp == col_back {
                region_counts[3] += 1;
            } else if exp == col_db {
                region_counts[4] += 1;
            }

            let got = read_rgba8(rt_rb, pitch, x, y);
            assert_eq!(
                got, exp,
                "stencil/depth-bounds mismatch at ({x},{y}) depth={depth} st={st} on `{}`",
                caps.device_name,
            );
        }
    }
    assert!(region_counts[0] > 0 && region_counts[1] > 0 && region_counts[2] > 0);
    assert_eq!(
        region_counts[3], 64,
        "back-facing stencil strip must cover 8x8"
    );
    if caps.depth_bounds {
        assert_eq!(
            region_counts[4], 240,
            "depth-bounds stripe must cover 10x24 mid-terrace pixels"
        );
    }

    eprintln!(
        "[entry867 PASS] depth_bounds_stencil on `{}`: pixels=4096/4096 depth_bounds={} regions=(s0={}, s1={}, s2={}, back={}, db={})",
        caps.device_name,
        caps.depth_bounds,
        region_counts[0],
        region_counts[1],
        region_counts[2],
        region_counts[3],
        region_counts[4],
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[BUF_VB, TEX_RT, TEX_DS, BUF_RT_RB],
        &[],
        "depth_bounds_stencil",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Multi-Viewport & Multi-Scissor Array (SV_ViewportArrayIndex)
// ============================================================================

const MULTIVP_VS: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
};

VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = (vid == 0u) ? float2(-1.0, -1.0)
             : (vid == 1u) ? float2( 1.0, -1.0)
                           : float2(-1.0,  1.0);
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;

const MULTIVP_GS: &str = r#"
struct GSIn {
    float4 pos : SV_Position;
};

struct GSOut {
    float4 pos    : SV_Position;
    float4 col    : TEXCOORD0;
    uint   vp_idx : SV_ViewportArrayIndex;
};

[maxvertexcount(16)]
void GSMain(triangle GSIn inp[3], inout TriangleStream<GSOut> stream) {
    float4 colors[4] = {
        float4(230.0 / 255.0,  50.0 / 255.0,  50.0 / 255.0, 1.0),
        float4( 50.0 / 255.0, 215.0 / 255.0,  70.0 / 255.0, 1.0),
        float4( 50.0 / 255.0, 110.0 / 255.0, 240.0 / 255.0, 1.0),
        float4(245.0 / 255.0, 200.0 / 255.0,  40.0 / 255.0, 1.0),
    };
    // Quad covering NDC [-0.875, 0.875]^2 maps to local pixels [2, 30) x [2, 30) in each 32x32 VP.
    float2 strip[4] = {
        float2(-0.875, -0.875),
        float2( 0.875, -0.875),
        float2(-0.875,  0.875),
        float2( 0.875,  0.875),
    };
    for (uint vp = 0u; vp < 4u; vp = vp + 1u) {
        GSOut o;
        o.col = colors[vp];
        o.vp_idx = vp;
        for (uint i = 0u; i < 4u; i = i + 1u) {
            o.pos = float4(strip[i], 0.0, 1.0);
            stream.Append(o);
        }
        stream.RestartStrip();
    }
}
"#;

const MULTIVP_PS: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : TEXCOORD0;
};

float4 PSMain(PSIn inp) : SV_Target0 {
    return inp.col;
}
"#;

#[test]
fn entry867_multi_viewport_and_scissor_array_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("multi_viewport_scissor") else {
        return;
    };

    if !caps.geometry_shader || !caps.multi_viewport {
        eprintln!(
            "[entry867 skip] multi_viewport_scissor: gs={} multi_vp={} on `{}`",
            caps.geometry_shader, caps.multi_viewport, caps.device_name,
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e867_mvp_vs",
        MULTIVP_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (gs_spv, gs_b) = compile_hlsl_stage(
        "e867_mvp_gs",
        MULTIVP_GS,
        "GSMain",
        "gs_5_0",
        ShaderStage::Geometry,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e867_mvp_ps",
        MULTIVP_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const TEX_RT: u64 = 867_4101;
    const BUF_RT_RB: u64 = 867_4102;
    const PSO_MVP: u64 = 867_4201;

    let pitch = aligned_pitch(IMG_W * 4);
    let rt_rb_bytes = u64::from(pitch * IMG_H);

    let resources = vec![
        make_tex2d_spec(
            TEX_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
            None,
        ),
        make_buffer_spec(BUF_RT_RB, rt_rb_bytes, false, true, None),
    ];

    let mut pso_mvp = base_gfx_pso(
        PSO_MVP,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &gs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_mvp.gs_spirv = Some(gs_spv);
    let gfx_psos = vec![pso_mvp];

    // 4 quadrant viewports (each 32x32) with asymmetric scissor rects so both viewport
    // transform boundaries ([+2, +30)) and scissor clip edges are verified in every quadrant.
    let viewports = vec![
        [0.0, 0.0, 32.0, 32.0, 0.0, 1.0],
        [32.0, 0.0, 32.0, 32.0, 0.0, 1.0],
        [0.0, 32.0, 32.0, 32.0, 0.0, 1.0],
        [32.0, 32.0, 32.0, 32.0, 0.0, 1.0],
    ];
    let scissors = vec![
        [4, 1, 28, 31],   // clips X to [4, 28), Y bounded by VP quad [2, 30)
        [33, 5, 63, 27],  // X bounded by VP quad [34, 62), clips Y to [5, 27)
        [5, 37, 29, 61],  // clips X to [5, 29), Y to [37, 61)
        [35, 35, 59, 59], // clips all 4 sides to [35, 59) x [35, 59)
    ];

    let bg_u8 = [18u8, 22, 30, 255];
    let bg_f = [
        f32::from(bg_u8[0]) / 255.0,
        f32::from(bg_u8[1]) / 255.0,
        f32::from(bg_u8[2]) / 255.0,
        1.0,
    ];
    let vp_colors: [[u8; 4]; 4] = [
        [230, 50, 50, 255],
        [50, 215, 70, 255],
        [50, 110, 240, 255],
        [245, 200, 40, 255],
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(viewports),
        D3d12ExecCommand::SetScissors(scissors),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MVP,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RT_RB,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: TEX_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let outcome = exec
        .execute_batch(
            &resources,
            &[],
            &[(BUF_RT_RB, rt_rb_bytes as usize)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute multi-viewport/scissor batch");

    let rt_rb = find_rb(&outcome.readback_buffers, BUF_RT_RB);
    // Expected clipped rectangles: intersection of VP quad ([vp_x+2..vp_x+30, vp_y+2..vp_y+30])
    // and each viewport's scissor rect.
    let expected_rects: [(u32, u32, u32, u32); 4] = [
        (4, 2, 28, 30),   // 24 x 28 = 672 px
        (34, 5, 62, 27),  // 28 x 22 = 616 px
        (5, 37, 29, 61),  // 24 x 24 = 576 px
        (35, 35, 59, 59), // 24 x 24 = 576 px
    ];

    let mut q_counts = [0u32; 5]; // [q0, q1, q2, q3, bg]
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let mut exp = bg_u8;
            let mut hit_idx = 4usize;
            for (i, &(x0, y0, x1, y1)) in expected_rects.iter().enumerate() {
                if (x0..x1).contains(&x) && (y0..y1).contains(&y) {
                    exp = vp_colors[i];
                    hit_idx = i;
                    break;
                }
            }
            q_counts[hit_idx] += 1;
            let got = read_rgba8(rt_rb, pitch, x, y);
            assert!(
                max_rgba_diff(got, exp) <= 1,
                "multi-vp pixel mismatch at ({x},{y}) on `{}`: got={got:?} exp={exp:?}",
                caps.device_name,
            );
        }
    }
    assert_eq!(q_counts[0], 672);
    assert_eq!(q_counts[1], 616);
    assert_eq!(q_counts[2], 576);
    assert_eq!(q_counts[3], 576);
    assert_eq!(q_counts[4], 4096 - (672 + 616 + 576 + 576));

    eprintln!(
        "[entry867 PASS] multi_viewport_scissor on `{}`: pixels=4096/4096 (vp0={} vp1={} vp2={} vp3={} bg={})",
        caps.device_name, q_counts[0], q_counts[1], q_counts[2], q_counts[3], q_counts[4],
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[TEX_RT, BUF_RT_RB],
        &[],
        "multi_viewport_scissor",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
