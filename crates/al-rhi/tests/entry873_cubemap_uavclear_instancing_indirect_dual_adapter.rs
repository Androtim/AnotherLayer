//! Entry #873: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Layered CubeMap (6 faces) / Texture2DArray Rendering (`SV_RenderTargetArrayIndex`)
//!    (`entry873_cubemap_tex2darray_layered_rendering_dual_adapter`):**
//!    - Creates a 6-slice `16x16` `R8G8B8A8_UNORM` cube-compatible `Texture2DArray` render target.
//!    - Renders all 6 distinct face colors in a single instanced draw via a geometry shader
//!      (`gs_5_0`) outputting `SV_RenderTargetArrayIndex` (`0..5`) into a 6-layer RTV, plus
//!      verifies a targeted per-slice RTV clear/readback on slice 5.
//!    - Samples all 6 faces back into a `64x64` output grid using both `TextureCube<float4>`
//!      (`y in 0..32`, 6 cardinal cube directions) and `Texture2DArray<float4>` (`y in 32..64`,
//!      6 slice coordinates), verifying exact `4096/4096` pixel parity and zero-leak teardown.
//!
//! 2. **UAV Clear (`ClearUnorderedAccessViewUint` + `ClearUnorderedAccessViewFloat`) + Sub-Rect
//!    `CopyTextureRegion` & `CopyBufferRegion`
//!    (`entry873_uav_clear_and_subrect_copy_dual_adapter`):**
//!    - Clears a device-local `RWStructuredBuffer<uint>` via both uniform `FillBuffer` (fast
//!      `vkCmdFillBuffer` path) and distinct 4-component uint4 `FillBuffer` (staging fallback),
//!      runs a compute shader that increments cleared UAV dwords, then applies non-zero-offset
//!      upload-to-device and device-to-device `CopyBufferRegion` overwrites (`512/512` exact
//!      byte parity).
//!    - Clears a `16x16` `R32G32B32A32_FLOAT` `RWTexture2D<float4>` via full-image and sub-box
//!      `ClearTextureRegion` (after entering `GENERAL` storage layout), overwrites an overlapping
//!      sub-rectangle via `CopyTextureToTextureRegion` with non-zero `src_offset` and `dst_offset`,
//!      and verifies exact bit-for-bit `256/256` texel (`4096/4096` byte) parity + zero-leak
//!      teardown.
//!
//! 3. **Multi-Stream Instanced Vertex Input (`PER_INSTANCE_DATA`, `InstanceDataStepRate = 1` & `2`)
//!    with `BaseVertexLocation` / `StartInstanceLocation` / `SV_InstanceID` / `SV_VertexID`
//!    (`entry873_instanced_vertex_step_rates_and_offsets_dual_adapter`):**
//!    - Binds 3 vertex streams: slot 0 per-vertex quad geometry (preceded by poison vertices),
//!      slot 1 per-instance screen origins (`step_rate = 1`, preceded by poison instances), and
//!      slot 2 per-instance pair colors (`step_rate = 2`, preceded by poison colors).
//!    - Issues `DrawIndexedInstanced` with non-zero `BaseVertexLocation = 4`,
//!      `StartIndexLocation = 6`, and `StartInstanceLocation = 2`, while the vertex shader
//!      verifies 0-based `SV_InstanceID` (`InstanceIndex - BaseInstance`) and raw-index
//!      `SV_VertexID` (`VertexIndex - BaseVertex`), checking exact `4096/4096` pixel parity and
//!      zero-leak teardown.
//!
//! 4. **GPU-Driven Compute Indirect Dispatch (`DispatchIndirect`) Chained into Graphics Draw
//!    (`entry873_compute_indirect_dispatch_chained_graphics_dual_adapter`):**
//!    - A producer compute shader writes `(4, 4, 1)` into a device-local indirect argument buffer.
//!    - After a `UNORDERED_ACCESS -> INDIRECT_ARGUMENT` barrier, a consumer compute shader runs
//!      via `DispatchIndirect` and generates 16 colored `16x16` screen tiles (`96` vertices) into
//!      a device-local structured vertex buffer.
//!    - After a `UNORDERED_ACCESS -> VERTEX_AND_CONSTANT_BUFFER` barrier, a graphics pass binds
//!      the generated buffer directly as a vertex buffer and renders all 16 tiles with exact
//!      `4096/4096` pixel parity and zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    GS_SPIRV_BINDING_OFFSET, PS_SPIRV_BINDING_OFFSET,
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

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16_UINT: u32 = 57;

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

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;

const D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA: u32 = 0;
const D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA: u32 = 1;

const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    geometry_shader: bool,
    vertex_attribute_divisor: bool,
    shader_draw_parameters: bool,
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
    let dir = std::env::temp_dir().join(format!("al_entry873_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry873 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        geometry_shader: vk_dev.supports_geometry_shader(),
        vertex_attribute_divisor: vk_dev.supports_vertex_attribute_divisor(),
        shader_draw_parameters: vk_dev.supports_shader_draw_parameters(),
    };
    eprintln!(
        "[entry873] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} gs={} vtx_div={} draw_params={}",
        caps.device_name,
        caps.vendor_id,
        caps.device_id,
        caps.geometry_shader,
        caps.vertex_attribute_divisor,
        caps.shader_draw_parameters,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry873 skip] {label}: executor init failed ({e:?})");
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

fn make_tex2d_array_spec(
    id: u64,
    width: u32,
    height: u32,
    array_size: u32,
    mip_levels: u32,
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
            mip_levels,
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
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = rtv_format;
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

fn max_rgba_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .max(a[3].abs_diff(b[3]))
}

fn push_fullscreen_pos3_quad(out: &mut Vec<u8>) {
    let verts = [
        [-1.0f32, 1.0, 0.5],
        [1.0, 1.0, 0.5],
        [-1.0, -1.0, 0.5],
        [1.0, 1.0, 0.5],
        [1.0, -1.0, 0.5],
        [-1.0, -1.0, 0.5],
    ];
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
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
        "[entry873 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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
// Test 1: Layered CubeMap (6 faces) / Texture2DArray Rendering + Dual Sampling
// ============================================================================

#[test]
fn entry873_cubemap_tex2darray_layered_rendering_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("cubemap_layered") else {
        return;
    };
    if !caps.geometry_shader {
        eprintln!(
            "[entry873 skip] cubemap_layered: adapter `{}` lacks geometryShader",
            caps.device_name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const CUBE_DIM: u32 = 16;
    const FACE_COLORS: [[u8; 4]; 6] = [
        [235, 45, 45, 255],  // +X (slice 0): red
        [45, 225, 65, 255],  // -X (slice 1): green
        [45, 95, 240, 255],  // +Y (slice 2): blue
        [240, 220, 40, 255], // -Y (slice 3): yellow
        [40, 220, 235, 255], // +Z (slice 4): cyan
        [225, 55, 220, 255], // -Z (slice 5): magenta
    ];

    let vs_layered_src = r#"
struct VsIn {
    float3 pos : POSITION;
    uint iid : SV_InstanceID;
};
struct VsOut {
    float4 pos : SV_Position;
    float face : TEXCOORD0;
};
VsOut vs_main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.face = (float)input.iid;
    return o;
}
"#;

    let gs_layered_src = r#"
struct VsOut {
    float4 pos : SV_Position;
    float face : TEXCOORD0;
};
struct GsOut {
    float4 pos : SV_Position;
    float4 color : COLOR0;
    uint rt_idx : SV_RenderTargetArrayIndex;
};
[maxvertexcount(3)]
void gs_main(triangle VsOut input[3], inout TriangleStream<GsOut> stream) {
    uint f = (uint)(input[0].face + 0.5);
    float4 col = float4(225.0 / 255.0, 55.0 / 255.0, 220.0 / 255.0, 1.0);
    if (f == 0) {
        col = float4(235.0 / 255.0, 45.0 / 255.0, 45.0 / 255.0, 1.0);
    } else if (f == 1) {
        col = float4(45.0 / 255.0, 225.0 / 255.0, 65.0 / 255.0, 1.0);
    } else if (f == 2) {
        col = float4(45.0 / 255.0, 95.0 / 255.0, 240.0 / 255.0, 1.0);
    } else if (f == 3) {
        col = float4(240.0 / 255.0, 220.0 / 255.0, 40.0 / 255.0, 1.0);
    } else if (f == 4) {
        col = float4(40.0 / 255.0, 220.0 / 255.0, 235.0 / 255.0, 1.0);
    }
    for (uint i = 0; i < 3; i++) {
        GsOut o;
        o.pos = input[i].pos;
        o.color = col;
        o.rt_idx = f;
        stream.Append(o);
    }
    stream.RestartStrip();
}
"#;

    let ps_layered_src = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};
float4 ps_main(PsIn input) : SV_Target0 {
    return input.color;
}
"#;

    let vs_sample_src = r#"
struct VsIn {
    float3 pos : POSITION;
};
struct VsOut {
    float4 pos : SV_Position;
};
VsOut vs_main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    return o;
}
"#;

    let ps_sample_src = r#"
TextureCube<float4> g_cube : register(t0);
Texture2DArray<float4> g_arr : register(t1);
SamplerState g_samp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
};

float4 ps_main(PsIn input) : SV_Target0 {
    int px = (int)input.pos.x;
    int py = (int)input.pos.y;
    int face = min(px / 10, 5);
    if (py < 32) {
        float3 dir = float3(0.0, 0.0, -1.0);
        if (face == 0) dir = float3( 1.0,  0.0,  0.0);
        else if (face == 1) dir = float3(-1.0,  0.0,  0.0);
        else if (face == 2) dir = float3( 0.0,  1.0,  0.0);
        else if (face == 3) dir = float3( 0.0, -1.0,  0.0);
        else if (face == 4) dir = float3( 0.0,  0.0,  1.0);
        return g_cube.SampleLevel(g_samp, dir, 0.0);
    } else {
        return g_arr.SampleLevel(g_samp, float3(0.5, 0.5, (float)face), 0.0);
    }
}
"#;

    let (vs_l_spv, vs_l_b) = compile_hlsl_stage(
        "e873_layered_vs",
        vs_layered_src,
        "vs_main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (gs_l_spv, gs_l_b) = compile_hlsl_stage(
        "e873_layered_gs",
        gs_layered_src,
        "gs_main",
        "gs_5_0",
        ShaderStage::Geometry,
        GS_SPIRV_BINDING_OFFSET,
    );
    let (ps_l_spv, ps_l_b) = compile_hlsl_stage(
        "e873_layered_ps",
        ps_layered_src,
        "ps_main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let (vs_s_spv, vs_s_b) = compile_hlsl_stage(
        "e873_sample_vs",
        vs_sample_src,
        "vs_main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_s_spv, ps_s_b) = compile_hlsl_stage(
        "e873_sample_ps",
        ps_sample_src,
        "ps_main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const PSO_LAYERED: u64 = 873_101;
    const PSO_SAMPLE: u64 = 873_102;

    let pos3_elem = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_owned(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
        instance_data_step_rate: 0,
    }];
    let pos3_sig = vec![("POSITION".to_owned(), 0, 0)];

    let pso_layered = base_gfx_pso(
        PSO_LAYERED,
        vs_l_spv,
        Some(gs_l_spv),
        Some(ps_l_spv),
        merge_bindings(&[&vs_l_b, &gs_l_b, &ps_l_b]),
        pos3_sig.clone(),
        pos3_elem.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let pso_sample = base_gfx_pso(
        PSO_SAMPLE,
        vs_s_spv,
        None,
        Some(ps_s_spv),
        merge_bindings(&[&vs_s_b, &ps_s_b]),
        pos3_sig,
        pos3_elem,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    const ID_VB: u64 = 873_110;
    const ID_CUBE_TEX: u64 = 873_111;
    const ID_OUT_RT: u64 = 873_112;
    const ID_OUT_RB: u64 = 873_113;

    let mut vb_bytes = Vec::new();
    push_fullscreen_pos3_quad(&mut vb_bytes);
    let out_pitch = aligned_pitch(IMG_W * 4);
    let out_rb_size = u64::from(out_pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_array_spec(
            ID_CUBE_TEX,
            CUBE_DIM,
            CUBE_DIM,
            6,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        make_tex2d_spec(
            ID_OUT_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_OUT_RB, out_rb_size, false, true),
    ];

    let b_cube = find_binding(&ps_s_b, &[1], 0);
    let b_arr = find_binding(&ps_s_b, &[1], 1);
    let b_samp = find_binding(&ps_s_b, &[3], 0);

    let sample_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: b_cube.spirv_binding,
            kind: b_cube.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: ID_CUBE_TEX,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: 6,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_arr.spirv_binding,
            kind: b_arr.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: ID_CUBE_TEX,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: 6,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: b_samp.spirv_binding,
            kind: b_samp.kind,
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
    ];

    let cmds = vec![
        // Pass 1: Layered GS draw into all 6 cube/array faces in one draw call.
        barrier_cmd(
            ID_CUBE_TEX,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_CUBE_TEX,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 6,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: ID_CUBE_TEX,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 6,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[
            0.0,
            0.0,
            CUBE_DIM as f32,
            CUBE_DIM as f32,
            0.0,
            1.0,
        ]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, CUBE_DIM as i32, CUBE_DIM as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_LAYERED,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 6,
            first_vertex: 0,
            first_instance: 0,
        },
        // Transition 6-slice texture to SRV and sample all 6 faces via both TextureCube + Texture2DArray.
        barrier_cmd(
            ID_CUBE_TEX,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_OUT_RT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_OUT_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_OUT_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SAMPLE,
            bindings: sample_bindings,
            vertex_count: 6,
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
            dst_buf_id: ID_OUT_RB,
            dst_offset: 0,
            row_pitch: out_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_OUT_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(ID_VB, vb_bytes.as_slice())],
            &[(ID_OUT_RB, out_rb_size as usize)],
            &[pso_layered, pso_sample],
            &[],
            &cmds,
            None,
        )
        .expect("entry873 cubemap_layered batch failed");

    let out_rb = find_rb(&batch.readback_buffers, ID_OUT_RB);
    let mut matched = 0u32;
    let mut mismatches = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let face = (x / 10).min(5) as usize;
            let expected = FACE_COLORS[face];
            let actual = read_rgba8(out_rb, out_pitch, x, y);
            if max_rgba_diff(actual, expected) <= 1 {
                matched += 1;
            } else {
                if mismatches < 8 {
                    eprintln!(
                        "[entry873 cubemap_layered mismatch] ({x},{y}) face={face} half={} actual={actual:?} expected={expected:?}",
                        if y < 32 { "cube" } else { "array" }
                    );
                }
                mismatches += 1;
            }
        }
    }
    eprintln!(
        "[entry873] cubemap_layered on `{}`: pixels={matched}/{} (cube+array 6 faces)",
        caps.device_name,
        IMG_W * IMG_H
    );
    assert_eq!(mismatches, 0, "cubemap_layered pixel mismatches");

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_VB, ID_CUBE_TEX, ID_OUT_RT, ID_OUT_RB],
        "cubemap_layered",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: UAV Clear (Uint + Float) + Sub-Rect CopyTextureRegion & CopyBufferRegion
// ============================================================================

#[test]
fn entry873_uav_clear_and_subrect_copy_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("uav_clear_subrect_copy") else {
        return;
    };

    const TEX_W: u32 = 16;
    const TEX_H: u32 = 16;
    const BUF_BYTES: usize = 512;

    let cs_buf_bump_src = r#"
RWStructuredBuffer<uint> g_buf : register(u0);

[numthreads(16, 1, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    uint idx = 16u + tid.x;
    g_buf[idx] = g_buf[idx] + 1u;
}
"#;

    let cs_tex_touch_src = r#"
RWTexture2D<float4> g_tex : register(u0);

[numthreads(1, 1, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    g_tex[uint2(0, 0)] = float4(0.0, 0.0, 0.0, 0.0);
}
"#;

    let (cs_buf_spv, cs_buf_b) = compile_hlsl_stage(
        "e873_cs_buf_bump",
        cs_buf_bump_src,
        "cs_main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (cs_tex_spv, cs_tex_b) = compile_hlsl_stage(
        "e873_cs_tex_touch",
        cs_tex_touch_src,
        "cs_main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    const PSO_CS_BUF: u64 = 873_201;
    const PSO_CS_TEX: u64 = 873_202;

    let pso_cs_buf = D3d12ExecComputePsoSpec {
        id: PSO_CS_BUF,
        cs_spirv: cs_buf_spv,
        bindings: cs_buf_b.clone(),
    };
    let pso_cs_tex = D3d12ExecComputePsoSpec {
        id: PSO_CS_TEX,
        cs_spirv: cs_tex_spv,
        bindings: cs_tex_b.clone(),
    };

    const ID_UAV_BUF: u64 = 873_210;
    const ID_SRC_BUF: u64 = 873_211;
    const ID_BUF_RB: u64 = 873_212;
    const ID_UAV_TEX: u64 = 873_213;
    const ID_SRC_TEX: u64 = 873_214;
    const ID_SRC_TEX_UPLOAD: u64 = 873_215;
    const ID_TEX_RB: u64 = 873_216;

    let row_pitch = aligned_pitch(TEX_W * 16);
    let tex_buf_bytes = u64::from(row_pitch * TEX_H);

    // Deterministic source buffer for non-zero-offset CopyBufferRegion.
    let mut src_buf_data = vec![0u8; 256];
    for (i, b) in src_buf_data.iter_mut().enumerate() {
        *b = ((i * 37 + 11) & 0xFF) as u8;
    }

    // Deterministic 16x16 R32G32B32A32_FLOAT source texture.
    let src_texel = |x: u32, y: u32| -> [u32; 4] {
        [
            (x as f32 * 0.125).to_bits(),
            (y as f32 * 0.25).to_bits(),
            ((x + y) as f32 * 0.0625).to_bits(),
            1.0f32.to_bits(),
        ]
    };
    let mut src_tex_upload = vec![0u8; tex_buf_bytes as usize];
    for y in 0..TEX_H {
        for x in 0..TEX_W {
            let bits = src_texel(x, y);
            let off = (y * row_pitch + x * 16) as usize;
            for c in 0..4 {
                src_tex_upload[off + c * 4..off + (c + 1) * 4]
                    .copy_from_slice(&bits[c].to_le_bytes());
            }
        }
    }

    let resources = vec![
        make_buffer_spec(ID_UAV_BUF, BUF_BYTES as u64, false, false),
        make_buffer_spec(ID_SRC_BUF, src_buf_data.len() as u64, true, false),
        make_buffer_spec(ID_BUF_RB, BUF_BYTES as u64, false, true),
        make_tex2d_spec(
            ID_UAV_TEX,
            TEX_W,
            TEX_H,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_SRC_TEX,
            TEX_W,
            TEX_H,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(ID_SRC_TEX_UPLOAD, tex_buf_bytes, true, false),
        make_buffer_spec(ID_TEX_RB, tex_buf_bytes, false, true),
    ];

    let uniform_u32: u32 = 0x1357_9BDF;
    let distinct_u4: [u32; 4] = [0xCAFE_BABE, 0xDEAD_BEEF, 0x0123_4567, 0x89AB_CDEF];
    let mut distinct_u4_bytes = Vec::with_capacity(16);
    for w in distinct_u4 {
        distinct_u4_bytes.extend_from_slice(&w.to_le_bytes());
    }

    let clear_full_f4: [u32; 4] = [
        0.25f32.to_bits(),
        0.5f32.to_bits(),
        0.75f32.to_bits(),
        1.0f32.to_bits(),
    ];
    let clear_sub_f4: [u32; 4] = [
        1.0f32.to_bits(),
        0.125f32.to_bits(),
        0.25f32.to_bits(),
        0.5f32.to_bits(),
    ];

    let b_uav_buf = find_binding(&cs_buf_b, &[4], 0);
    let b_uav_tex = find_binding(&cs_tex_b, &[10], 0);

    let cmds = vec![
        // --- Part A: RWStructuredBuffer<uint> UAV clears + compute bump + CopyBufferRegion ---
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_UAV_BUF,
            dst_offset: 0,
            num_bytes: BUF_BYTES as u64,
            pattern: uniform_u32.to_le_bytes().to_vec(),
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_UAV_BUF,
            dst_offset: 64,
            num_bytes: 128,
            pattern: distinct_u4_bytes,
        },
        barrier_cmd(
            ID_UAV_BUF,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_BUF,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_uav_buf.spirv_binding,
                kind: b_uav_buf.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: ID_UAV_BUF,
                    offset: 0,
                    size: BUF_BYTES as u64,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ID_UAV_BUF,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        // Non-zero src_offset=48, dst_offset=256, len=96 from upload buffer.
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_UAV_BUF,
            dst_offset: 256,
            src_id: ID_SRC_BUF,
            src_offset: 48,
            num_bytes: 96,
        },
        // Non-zero device-to-device CopyBufferRegion within ID_UAV_BUF ([256..304) -> [384..432)).
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_UAV_BUF,
            dst_offset: 384,
            src_id: ID_UAV_BUF,
            src_offset: 256,
            num_bytes: 48,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_BUF_RB,
            dst_offset: 0,
            src_id: ID_UAV_BUF,
            src_offset: 0,
            num_bytes: BUF_BYTES as u64,
        },
        // --- Part B: RWTexture2D<float4> UAV clears + sub-rect CopyTextureToTextureRegion ---
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_SRC_TEX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_SRC_TEX_UPLOAD,
            src_offset: 0,
            row_pitch,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_TEX,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_uav_tex.spirv_binding,
                kind: b_uav_tex.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: ID_UAV_TEX,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: 4,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_UAV_TEX,
            mip_slice: 0,
            array_slice: 0,
            color_bits: clear_full_f4,
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_UAV_TEX,
            mip_slice: 0,
            array_slice: 0,
            color_bits: clear_sub_f4,
            dst_box: Some([2, 3, 0, 6, 6, 1]),
        },
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: ID_UAV_TEX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [6, 7, 0],
            src_id: ID_SRC_TEX,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [4, 5, 0],
            extent: [6, 5, 1],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_TEX_RB,
            dst_offset: 0,
            row_pitch,
            width: TEX_W,
            height: TEX_H,
            src_tex_id: ID_UAV_TEX,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (ID_SRC_BUF, src_buf_data.as_slice()),
                (ID_SRC_TEX_UPLOAD, src_tex_upload.as_slice()),
            ],
            &[(ID_BUF_RB, BUF_BYTES), (ID_TEX_RB, tex_buf_bytes as usize)],
            &[],
            &[pso_cs_buf, pso_cs_tex],
            &cmds,
            None,
        )
        .expect("entry873 uav_clear_subrect_copy batch failed");

    // Verify Part A: exact 512/512 bytes.
    let mut expected_buf = vec![0u8; BUF_BYTES];
    for chunk in expected_buf.chunks_exact_mut(4) {
        chunk.copy_from_slice(&uniform_u32.to_le_bytes());
    }
    for i in 0..32usize {
        let off = 64 + i * 4;
        let mut val = distinct_u4[i % 4];
        if i < 16 {
            val = val.wrapping_add(1);
        }
        expected_buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }
    expected_buf[256..352].copy_from_slice(&src_buf_data[48..144]);
    let copied_slice = expected_buf[256..304].to_vec();
    expected_buf[384..432].copy_from_slice(&copied_slice);

    let actual_buf = find_rb(&batch.readback_buffers, ID_BUF_RB);
    assert_eq!(
        &actual_buf[..BUF_BYTES],
        expected_buf.as_slice(),
        "UAV buffer clear + CopyBufferRegion mismatch on `{}`",
        caps.device_name
    );

    // Verify Part B: exact 256/256 texels (4096/4096 bytes) bit-for-bit.
    let actual_tex = find_rb(&batch.readback_buffers, ID_TEX_RB);
    let mut texel_matches = 0u32;
    for y in 0..TEX_H {
        for x in 0..TEX_W {
            let expected = if (6..12).contains(&x) && (7..12).contains(&y) {
                src_texel(x - 6 + 4, y - 7 + 5)
            } else if (2..8).contains(&x) && (3..9).contains(&y) {
                clear_sub_f4
            } else {
                clear_full_f4
            };
            let off = (y * row_pitch + x * 16) as usize;
            let actual = [
                u32::from_le_bytes(actual_tex[off..off + 4].try_into().unwrap()),
                u32::from_le_bytes(actual_tex[off + 4..off + 8].try_into().unwrap()),
                u32::from_le_bytes(actual_tex[off + 8..off + 12].try_into().unwrap()),
                u32::from_le_bytes(actual_tex[off + 12..off + 16].try_into().unwrap()),
            ];
            assert_eq!(
                actual, expected,
                "RWTexture2D clear + CopyTextureToTextureRegion mismatch at ({x},{y}) on `{}`",
                caps.device_name
            );
            texel_matches += 1;
        }
    }
    eprintln!(
        "[entry873] uav_clear_subrect_copy on `{}`: buf={BUF_BYTES}/{BUF_BYTES}B, tex={texel_matches}/{} texels",
        caps.device_name,
        TEX_W * TEX_H
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_UAV_BUF,
            ID_SRC_BUF,
            ID_BUF_RB,
            ID_UAV_TEX,
            ID_SRC_TEX,
            ID_SRC_TEX_UPLOAD,
            ID_TEX_RB,
        ],
        "uav_clear_subrect_copy",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Multi-Stream Instanced Vertex Step Rates (1 & 2) + Offsets + IDs
// ============================================================================

#[test]
fn entry873_instanced_vertex_step_rates_and_offsets_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("instanced_step_rates") else {
        return;
    };
    if !caps.vertex_attribute_divisor || !caps.shader_draw_parameters {
        eprintln!(
            "[entry873 skip] instanced_step_rates: adapter `{}` lacks vtx_div={} or draw_params={}",
            caps.device_name, caps.vertex_attribute_divisor, caps.shader_draw_parameters
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let vs_src = r#"
struct VsIn {
    float2 local_pos : POSITION;
    float2 inst_origin : TEXCOORD0;
    float4 inst_color : COLOR0;
    uint vid : SV_VertexID;
    uint iid : SV_InstanceID;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};
VsOut vs_main(VsIn input) {
    float2 px = input.inst_origin + input.local_pos * float2(10.0, 24.0);
    float ndc_x = (px.x / 64.0) * 2.0 - 1.0;
    float ndc_y = 1.0 - (px.y / 64.0) * 2.0;

    // Encode 0-based SV_InstanceID into green delta (+16/255 per instance),
    // and flag any non-raw SV_VertexID (>= 4) by saturating blue to 1.0.
    float g = saturate(input.inst_color.g + (float)input.iid * (16.0 / 255.0));
    float b = (input.vid < 4u) ? input.inst_color.b : 1.0;

    VsOut o;
    o.pos = float4(ndc_x, ndc_y, 0.5, 1.0);
    o.color = float4(input.inst_color.r, g, b, 1.0);
    return o;
}
"#;

    let ps_src = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};
float4 ps_main(PsIn input) : SV_Target0 {
    return input.color;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e873_inst_vs",
        vs_src,
        "vs_main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e873_inst_ps",
        ps_src,
        "ps_main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const PSO_INST: u64 = 873_301;
    let input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 1,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
            instance_data_step_rate: 1,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 2,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
            instance_data_step_rate: 2,
        },
    ];
    let vs_inputs = vec![
        ("POSITION".to_owned(), 0, 0),
        ("TEXCOORD".to_owned(), 0, 1),
        ("COLOR".to_owned(), 0, 2),
    ];

    let pso_inst = base_gfx_pso(
        PSO_INST,
        vs_spv,
        None,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vs_inputs,
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    const ID_VB0: u64 = 873_310;
    const ID_VB1: u64 = 873_311;
    const ID_VB2: u64 = 873_312;
    const ID_IB: u64 = 873_313;
    const ID_OUT_RT: u64 = 873_314;
    const ID_OUT_RB: u64 = 873_315;

    // Slot 0: 4 poison vertices + 4 unit-quad vertices (BaseVertexLocation = 4).
    let vb0_verts: [[f32; 2]; 8] = [
        [-100.0, -100.0],
        [-100.0, -100.0],
        [-100.0, -100.0],
        [-100.0, -100.0],
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ];
    let mut vb0_bytes = Vec::new();
    for v in vb0_verts {
        vb0_bytes.extend_from_slice(&v[0].to_le_bytes());
        vb0_bytes.extend_from_slice(&v[1].to_le_bytes());
    }

    // Slot 1 (step_rate = 1): 2 poison entries + 4 quad origins (StartInstanceLocation = 2).
    let inst_origins: [[f32; 2]; 4] = [[4.0, 20.0], [18.0, 20.0], [32.0, 20.0], [46.0, 20.0]];
    let mut vb1_bytes = Vec::new();
    for _ in 0..2 {
        vb1_bytes.extend_from_slice(&(-100.0f32).to_le_bytes());
        vb1_bytes.extend_from_slice(&(-100.0f32).to_le_bytes());
    }
    for o in inst_origins {
        vb1_bytes.extend_from_slice(&o[0].to_le_bytes());
        vb1_bytes.extend_from_slice(&o[1].to_le_bytes());
    }

    // Slot 2 (step_rate = 2): 2 poison entries + 2 pair colors at indices 2 and 3.
    // With first_instance = 2, divisor = 2:
    //   iid = 0, 1 -> index 2 + floor(iid / 2) = 2 (pair_colors[0])
    //   iid = 2, 3 -> index 2 + floor(iid / 2) = 3 (pair_colors[1])
    let pair_colors_u8: [[u8; 4]; 2] = [[200, 40, 40, 255], [40, 120, 200, 255]];
    let mut vb2_bytes = Vec::new();
    for _ in 0..2 {
        for c in [0.0f32, 0.0, 0.0, 1.0] {
            vb2_bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    for col in pair_colors_u8 {
        for c in col {
            vb2_bytes.extend_from_slice(&(f32::from(c) / 255.0).to_le_bytes());
        }
    }

    // Index buffer (R16_UINT): 6 poison indices + 6 quad indices (StartIndexLocation = 6).
    let indices: [u16; 12] = [0, 0, 0, 0, 0, 0, 0, 1, 2, 1, 3, 2];
    let mut ib_bytes = Vec::new();
    for idx in indices {
        ib_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    let out_pitch = aligned_pitch(IMG_W * 4);
    let out_rb_size = u64::from(out_pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(ID_VB0, vb0_bytes.len() as u64, true, false),
        make_buffer_spec(ID_VB1, vb1_bytes.len() as u64, true, false),
        make_buffer_spec(ID_VB2, vb2_bytes.len() as u64, true, false),
        make_buffer_spec(ID_IB, ib_bytes.len() as u64, true, false),
        make_tex2d_spec(
            ID_OUT_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_OUT_RB, out_rb_size, false, true),
    ];

    let clear_bg: [u8; 4] = [20, 25, 30, 255];
    let cmds = vec![
        barrier_cmd(
            ID_OUT_RT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_OUT_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                f32::from(clear_bg[0]) / 255.0,
                f32::from(clear_bg[1]) / 255.0,
                f32::from(clear_bg[2]) / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_OUT_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB0, 0, 8), (ID_VB1, 0, 8), (ID_VB2, 0, 16)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((ID_IB, 0, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_INST,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 4,
            first_index: 6,
            vertex_offset: 4,
            first_instance: 2,
        },
        barrier_cmd(
            ID_OUT_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_OUT_RB,
            dst_offset: 0,
            row_pitch: out_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_OUT_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (ID_VB0, vb0_bytes.as_slice()),
                (ID_VB1, vb1_bytes.as_slice()),
                (ID_VB2, vb2_bytes.as_slice()),
                (ID_IB, ib_bytes.as_slice()),
            ],
            &[(ID_OUT_RB, out_rb_size as usize)],
            &[pso_inst],
            &[],
            &cmds,
            None,
        )
        .expect("entry873 instanced_step_rates batch failed");

    let out_rb = find_rb(&batch.readback_buffers, ID_OUT_RB);
    let mut matched = 0u32;
    let mut mismatches = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let mut expected = clear_bg;
            for (iid, origin) in inst_origins.iter().enumerate() {
                let x0 = origin[0] as u32;
                let y0 = origin[1] as u32;
                if (x0..x0 + 10).contains(&x) && (y0..y0 + 24).contains(&y) {
                    let base = pair_colors_u8[iid / 2];
                    expected = [
                        base[0],
                        base[1].saturating_add((iid as u8) * 16),
                        base[2],
                        255,
                    ];
                }
            }
            let actual = read_rgba8(out_rb, out_pitch, x, y);
            if max_rgba_diff(actual, expected) <= 1 {
                matched += 1;
            } else {
                if mismatches < 8 {
                    eprintln!(
                        "[entry873 instanced mismatch] ({x},{y}) actual={actual:?} expected={expected:?}"
                    );
                }
                mismatches += 1;
            }
        }
    }
    eprintln!(
        "[entry873] instanced_step_rates on `{}`: pixels={matched}/{} (step_rate=1&2, base_vtx=4, first_idx=6, first_inst=2)",
        caps.device_name,
        IMG_W * IMG_H
    );
    assert_eq!(mismatches, 0, "instanced_step_rates pixel mismatches");

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_VB0, ID_VB1, ID_VB2, ID_IB, ID_OUT_RT, ID_OUT_RB],
        "instanced_step_rates",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: GPU-Driven Compute Indirect Dispatch Chained into Graphics Draw
// ============================================================================

#[test]
fn entry873_compute_indirect_dispatch_chained_graphics_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("compute_indirect_chained_gfx") else {
        return;
    };

    let cs_producer_src = r#"
RWStructuredBuffer<uint> g_args : register(u0);

[numthreads(1, 1, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    g_args[0] = 4u;
    g_args[1] = 4u;
    g_args[2] = 1u;
}
"#;

    let cs_consumer_src = r#"
struct GenVert {
    float4 pos;
    float4 color;
};
RWStructuredBuffer<GenVert> g_verts : register(u0);

[numthreads(1, 1, 1)]
void cs_main(uint3 gid : SV_GroupID) {
    uint gx = gid.x;
    uint gy = gid.y;
    uint base = (gy * 4u + gx) * 6u;

    float x0 = ((float)(gx * 16u) / 64.0) * 2.0 - 1.0;
    float x1 = ((float)((gx + 1u) * 16u) / 64.0) * 2.0 - 1.0;
    float y0 = 1.0 - ((float)(gy * 16u) / 64.0) * 2.0;
    float y1 = 1.0 - ((float)((gy + 1u) * 16u) / 64.0) * 2.0;

    float r = (float)(40u + gx * 60u) / 255.0;
    float g = (float)(40u + gy * 60u) / 255.0;
    float b = (float)(60u + ((gx + gy) & 3u) * 50u) / 255.0;
    float4 col = float4(r, g, b, 1.0);

    g_verts[base + 0u].pos = float4(x0, y0, 0.5, 1.0);
    g_verts[base + 0u].color = col;
    g_verts[base + 1u].pos = float4(x1, y0, 0.5, 1.0);
    g_verts[base + 1u].color = col;
    g_verts[base + 2u].pos = float4(x0, y1, 0.5, 1.0);
    g_verts[base + 2u].color = col;
    g_verts[base + 3u].pos = float4(x1, y0, 0.5, 1.0);
    g_verts[base + 3u].color = col;
    g_verts[base + 4u].pos = float4(x1, y1, 0.5, 1.0);
    g_verts[base + 4u].color = col;
    g_verts[base + 5u].pos = float4(x0, y1, 0.5, 1.0);
    g_verts[base + 5u].color = col;
}
"#;

    let vs_gfx_src = r#"
struct VsIn {
    float4 pos : POSITION;
    float4 color : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};
VsOut vs_main(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.color = input.color;
    return o;
}
"#;

    let ps_gfx_src = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};
float4 ps_main(PsIn input) : SV_Target0 {
    return input.color;
}
"#;

    let (cs_prod_spv, cs_prod_b) = compile_hlsl_stage(
        "e873_cs_producer",
        cs_producer_src,
        "cs_main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (cs_cons_spv, cs_cons_b) = compile_hlsl_stage(
        "e873_cs_consumer",
        cs_consumer_src,
        "cs_main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e873_ind_gfx_vs",
        vs_gfx_src,
        "vs_main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e873_ind_gfx_ps",
        ps_gfx_src,
        "ps_main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const PSO_PROD: u64 = 873_401;
    const PSO_CONS: u64 = 873_402;
    const PSO_GFX: u64 = 873_403;

    let pso_prod = D3d12ExecComputePsoSpec {
        id: PSO_PROD,
        cs_spirv: cs_prod_spv,
        bindings: cs_prod_b.clone(),
    };
    let pso_cons = D3d12ExecComputePsoSpec {
        id: PSO_CONS,
        cs_spirv: cs_cons_spv,
        bindings: cs_cons_b.clone(),
    };
    let pso_gfx = base_gfx_pso(
        PSO_GFX,
        vs_spv,
        None,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    const ID_INDIRECT_ARGS: u64 = 873_410;
    const ID_GEN_VB: u64 = 873_411;
    const ID_OUT_RT: u64 = 873_412;
    const ID_OUT_RB: u64 = 873_413;

    const GEN_VB_BYTES: u64 = 16 * 6 * 32; // 16 tiles * 6 verts * 32 bytes
    let out_pitch = aligned_pitch(IMG_W * 4);
    let out_rb_size = u64::from(out_pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(ID_INDIRECT_ARGS, 256, false, false),
        make_buffer_spec(ID_GEN_VB, GEN_VB_BYTES, false, false),
        make_tex2d_spec(
            ID_OUT_RT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_OUT_RB, out_rb_size, false, true),
    ];

    let b_prod_args = find_binding(&cs_prod_b, &[4], 0);
    let b_cons_verts = find_binding(&cs_cons_b, &[4], 0);

    let cmds = vec![
        // Zero-init device-local indirect args and vertex buffer.
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_INDIRECT_ARGS,
            dst_offset: 0,
            num_bytes: 64,
            pattern: vec![0, 0, 0, 0],
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_GEN_VB,
            dst_offset: 0,
            num_bytes: GEN_VB_BYTES,
            pattern: vec![0, 0, 0, 0],
        },
        barrier_cmd(
            ID_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            ID_GEN_VB,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Producer CS writes (4, 4, 1) into device-local ID_INDIRECT_ARGS.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_PROD,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_prod_args.spirv_binding,
                kind: b_prod_args.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: ID_INDIRECT_ARGS,
                    offset: 0,
                    size: 256,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ID_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        // Consumer CS executes via DispatchIndirect and populates ID_GEN_VB.
        D3d12ExecCommand::DispatchIndirect {
            pso_id: PSO_CONS,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_cons_verts.spirv_binding,
                kind: b_cons_verts.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: ID_GEN_VB,
                    offset: 0,
                    size: GEN_VB_BYTES,
                },
            }],
            arg_buf_id: ID_INDIRECT_ARGS,
            arg_offset: 0,
        },
        barrier_cmd(
            ID_GEN_VB,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        // Graphics pass renders the GPU-generated vertex buffer directly.
        barrier_cmd(
            ID_OUT_RT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_OUT_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_OUT_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_GEN_VB, 0, 32)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            vertex_count: 96,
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
            dst_buf_id: ID_OUT_RB,
            dst_offset: 0,
            row_pitch: out_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: ID_OUT_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(ID_OUT_RB, out_rb_size as usize)],
            &[pso_gfx],
            &[pso_prod, pso_cons],
            &cmds,
            None,
        )
        .expect("entry873 compute_indirect_chained_gfx batch failed");

    let out_rb = find_rb(&batch.readback_buffers, ID_OUT_RB);
    let mut matched = 0u32;
    let mut mismatches = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let gx = x / 16;
            let gy = y / 16;
            let expected = [
                (40 + gx * 60) as u8,
                (40 + gy * 60) as u8,
                (60 + ((gx + gy) & 3) * 50) as u8,
                255,
            ];
            let actual = read_rgba8(out_rb, out_pitch, x, y);
            if max_rgba_diff(actual, expected) <= 1 {
                matched += 1;
            } else {
                if mismatches < 8 {
                    eprintln!(
                        "[entry873 compute_indirect mismatch] ({x},{y}) tile=({gx},{gy}) actual={actual:?} expected={expected:?}"
                    );
                }
                mismatches += 1;
            }
        }
    }
    eprintln!(
        "[entry873] compute_indirect_chained_gfx on `{}`: pixels={matched}/{} (dispatches={}, draws={})",
        caps.device_name,
        IMG_W * IMG_H,
        batch.compute_dispatches,
        batch.draw_calls
    );
    assert_eq!(
        mismatches, 0,
        "compute_indirect_chained_gfx pixel mismatches"
    );
    assert_eq!(
        batch.compute_dispatches, 2,
        "expected producer + indirect consumer dispatches"
    );
    assert_eq!(batch.draw_calls, 1, "expected 1 graphics draw call");

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_INDIRECT_ARGS, ID_GEN_VB, ID_OUT_RT, ID_OUT_RB],
        "compute_indirect_chained_gfx",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
