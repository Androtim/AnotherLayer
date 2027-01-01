//! Entry #900: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **GPU-Driven Indirect Indexed Instancing (`entry900_gpu_indirect_indexed_instancing_dual_adapter`):**
//!    - A `cs_6_0` compute shader evaluates 16 candidate instances, filters the 8 active entries,
//!      atomically increments `D3D12_DRAW_INDEXED_ARGUMENTS::InstanceCount` via
//!      `RWByteAddressBuffer::InterlockedAdd`, and writes compacted per-instance NDC rectangles and
//!      distinct colors into an instance structured buffer.
//!    - Transitions the arguments buffer `UNORDERED_ACCESS -> INDIRECT_ARGUMENT` and the instance
//!      buffer `UNORDERED_ACCESS -> NON_PIXEL_SHADER_RESOURCE`, then issues `ExecuteIndirect`
//!      (`DrawIndexedInstanced`) on a `64x64` `R8G8B8A8_UNORM` RTV.
//!    - Verifies exact `[6, 8, 0, 0, 0]` indirect arguments readback, `4096/4096` (`0 LSB`) pixel
//!      parity across all 8 distinct colored instanced quads and borders, zero dropped instances,
//!      and zero-leak teardown.
//!
//! 2. **6-Face Mipped `TextureCube` `CopyTextureRegion` (`entry900_mipped_texturecube_copy_6face_dual_adapter`):**
//!    - Populates all 12 subresources (6 cube faces x 2 mip levels: `16x16` mip 0 and `8x8` mip 1)
//!      of a `TextureCube` via `CopyBufferToTexture` (`CopyTextureRegion`), with distinct per-face
//!      RGB palettes, spatial `(x, y)` gradients, and distinct mip 0 vs mip 1 signatures.
//!    - Renders a `96x32` (`6x2` grid of `16x16` tiles) pass sampling all 6 cube face directions
//!      (`+X, -X, +Y, -Y, +Z, -Z`) at LOD `0.0` (top row) and LOD `1.0` (bottom row) via
//!      `TextureCube::SampleLevel`.
//!    - Verifies exact `3072/3072` (`0 LSB`) pixel parity, zero face-order swap, and clean mip
//!      gradient separation + zero-leak teardown.
//!
//! 3. **Dual-Queue Async Compute <-> Direct Timeline Handshake (`entry900_dual_queue_compute_direct_timeline_handshake_dual_adapter`):**
//!    - Creates a shared Vulkan timeline fence (`create_fence`) and runs a 3-stage ping-pong across
//!      `D3d12ExecQueueKind::Compute` and `D3d12ExecQueueKind::Direct`:
//!      - Stage 1 (`COMPUTE`): Generates a `64x64` procedural normal/height texture and signals
//!        `fence = 1`.
//!      - Stage 2 (`DIRECT`): Waits on `fence = 1`, renders directional lit geometry sampling the
//!        procedural normal/height texture into an RTV, and signals `fence = 2`.
//!      - Stage 3 (`COMPUTE`): Waits on `fence = 2`, executes a compute luminance + position-weighted
//!        checksum reduction pass over the rendered RTV into a storage buffer, copies both RTV and
//!        reduction buffer to readback, and signals `fence = 3`.
//!    - Verifies `fence_completed_value >= 3`, `4096/4096` rendered RGB parity (`<= 1 LSB`) against
//!      the pure-Rust CPU reference, bit-exact (`0` delta) parity between GPU reduction and readback
//!      RGB sums/luma/checksum, and zero-leak teardown.
//!
//! 4. **Multi-Pass `OMSetStencilRef` Portal Masking + Depth Read-Only SRV (`entry900_stencil_portal_masking_depth_srv_dual_adapter`):**
//!    - Uses a `64x64` `D24_UNORM_S8_UINT` depth-stencil buffer (`ClearDsv(depth=1.0, stencil=0)`).
//!    - Pass A writes two disjoint portal rectangles with `color_write_mask = 0` and stencil
//!      `REPLACE`: Portal 1 (`ref = 1`, `z = 0.25`, 800 px) and Portal 2 (`ref = 2`, `z = 0.75`,
//!      800 px).
//!    - Pass B renders two full-screen color passes with stencil `EQUAL` (`write_mask = 0`) using
//!      dynamic `SetStencilRef(1)` (orange) and `SetStencilRef(2)` (cyan).
//!    - Pass C transitions the DSV to read-only shader resource and samples it through an
//!      `R24_UNORM_X8_TYPELESS` `Texture2D<float>` SRV to classify and verify depth values across
//!      Portal 1, Portal 2, and background.
//!    - Verifies exact region counts (`800` Portal 1, `800` Portal 2, `2496` background), zero
//!      stencil bleed, `4096/4096` parity on both RTVs, and zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecIndirectArg, D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget,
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

const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
const DXGI_FORMAT_R24_UNORM_X8_TYPELESS: u32 = 46;
const DXGI_FORMAT_R16_UINT: u32 = 57;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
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
    let dir = std::env::temp_dir().join(format!("al_entry900_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor_in_dir(label: &str, cache_dir: &Path) -> Option<(D3d12VkExecutor, AdapterCaps)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry900 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry900] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry900 skip] {label}: executor init failed ({e:?})");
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

fn make_fullscreen_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = rtv_format;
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
        "[entry900 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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

// ============================================================================
// Test 1: GPU-Driven Indirect Indexed Instancing (UAV Atomics -> ExecuteIndirect)
// ============================================================================

const INDIRECT_BUILD_CS_HLSL: &str = r#"
struct InstanceData {
    float4 rect_ndc;
    float4 color;
};

RWByteAddressBuffer gArgs : register(u0);
RWStructuredBuffer<InstanceData> gInstances : register(u1);

[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint cand = tid.x;
    if (cand >= 16) {
        return;
    }
    // Keep only even candidates (8 active instances out of 16) to exercise atomic compaction.
    if ((cand & 1u) != 0u) {
        return;
    }

    uint idx = cand >> 1u; // 0..7
    uint slot = 0;
    gArgs.InterlockedAdd(4u, 1u, slot);

    uint col = idx & 3u;
    uint row = idx >> 2u;

    // Each tile is 16x32 in a 64x64 RTV; draw inner 12x24 rect leaving crisp background borders.
    float x0 = float(col * 16u + 2u) / 64.0 * 2.0 - 1.0;
    float x1 = float(col * 16u + 14u) / 64.0 * 2.0 - 1.0;
    float y_top = 1.0 - float(row * 32u + 4u) / 64.0 * 2.0;
    float y_bot = 1.0 - float(row * 32u + 28u) / 64.0 * 2.0;

    float3 palette[8] = {
        float3(235.0,  64.0,  52.0) / 255.0,
        float3( 52.0, 210.0,  88.0) / 255.0,
        float3( 56.0, 128.0, 240.0) / 255.0,
        float3(244.0, 208.0,  48.0) / 255.0,
        float3( 48.0, 224.0, 224.0) / 255.0,
        float3(228.0,  72.0, 216.0) / 255.0,
        float3(244.0, 140.0,  44.0) / 255.0,
        float3(168.0, 112.0, 244.0) / 255.0
    };

    InstanceData d;
    d.rect_ndc = float4(x0, y_bot, x1, y_top);
    d.color = float4(palette[idx], 1.0);
    gInstances[slot] = d;
}
"#;

const INDIRECT_INSTANCED_VS_HLSL: &str = r#"
struct InstanceData {
    float4 rect_ndc;
    float4 color;
};

StructuredBuffer<InstanceData> gInstances : register(t0);

struct VsIn {
    float2 pos : POSITION;
    uint inst_id : SV_InstanceID;
};

struct VsOut {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

VsOut main(VsIn input) {
    InstanceData inst = gInstances[input.inst_id];
    float x = lerp(inst.rect_ndc.x, inst.rect_ndc.z, input.pos.x);
    float y = lerp(inst.rect_ndc.y, inst.rect_ndc.w, input.pos.y);
    VsOut o;
    o.pos = float4(x, y, 0.0, 1.0);
    o.color = inst.color;
    return o;
}
"#;

const INDIRECT_INSTANCED_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

float4 main(PsIn input) : SV_Target0 {
    return input.color;
}
"#;

#[test]
fn entry900_gpu_indirect_indexed_instancing_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "gpu_indirect_indexed_instancing";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_IMG_BYTES: usize = (PITCH * H) as usize;
    const ARGS_BYTES: usize = 256;
    const INST_BYTES: usize = 8 * 32;

    const RES_VB_UP: u64 = 900_1001;
    const RES_IB_UP: u64 = 900_1002;
    const RES_ARGS_INIT_UP: u64 = 900_1003;
    const RES_ARGS: u64 = 900_1004;
    const RES_INSTANCES: u64 = 900_1005;
    const RES_RTV: u64 = 900_1006;
    const RES_RB_IMG: u64 = 900_1007;
    const RES_RB_ARGS: u64 = 900_1008;

    const PSO_CS: u64 = 900_1101;
    const PSO_GFX: u64 = 900_1102;

    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "entry900_indirect_build_cs.hlsl",
        INDIRECT_BUILD_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry900_indirect_instanced_vs.hlsl",
        INDIRECT_INSTANCED_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry900_indirect_instanced_ps.hlsl",
        INDIRECT_INSTANCED_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cs_args = find_binding(&cs_bindings, &[4], 0);
    let b_cs_inst = find_binding(&cs_bindings, &[4], 1);
    let b_vs_inst = find_binding(&vs_bindings, &[2], 0);

    // Unit quad vertices: (0,0), (1,0), (1,1), (0,1).
    let quad_verts: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut vb_bytes = Vec::with_capacity(256);
    for v in &quad_verts {
        vb_bytes.extend_from_slice(&v[0].to_le_bytes());
        vb_bytes.extend_from_slice(&v[1].to_le_bytes());
    }
    vb_bytes.resize(256, 0);

    let quad_indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let mut ib_bytes = Vec::with_capacity(256);
    for idx in &quad_indices {
        ib_bytes.extend_from_slice(&idx.to_le_bytes());
    }
    ib_bytes.resize(256, 0);

    // Initial D3D12_DRAW_INDEXED_ARGUMENTS: IndexCount=6, InstanceCount=0, StartIndex=0, BaseVertex=0, StartInstance=0.
    let init_args: [u32; 5] = [6, 0, 0, 0, 0];
    let mut args_init_bytes = Vec::with_capacity(ARGS_BYTES);
    for w in &init_args {
        args_init_bytes.extend_from_slice(&w.to_le_bytes());
    }
    args_init_bytes.resize(ARGS_BYTES, 0);

    let resources = [
        make_buffer_spec(RES_VB_UP, 256, true, false),
        make_buffer_spec(RES_IB_UP, 256, true, false),
        make_buffer_spec(RES_ARGS_INIT_UP, ARGS_BYTES as u64, true, false),
        make_buffer_spec(RES_ARGS, ARGS_BYTES as u64, false, false),
        make_buffer_spec(RES_INSTANCES, INST_BYTES as u64, false, false),
        make_tex2d_spec(RES_RTV, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RES_RB_IMG, RB_IMG_BYTES as u64, false, true),
        make_buffer_spec(RES_RB_ARGS, ARGS_BYTES as u64, false, true),
    ];

    let cmp_psos = [D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    }];

    let mut gfx_pso = make_fullscreen_gfx_pso(
        PSO_GFX,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    gfx_pso.vs_inputs = vec![("POSITION".to_string(), 0, 0)];
    gfx_pso.input_elements = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    let bg_u8: [u8; 4] = [16, 20, 28, 255];
    let bg_f32: [f32; 4] = [
        bg_u8[0] as f32 / 255.0,
        bg_u8[1] as f32 / 255.0,
        bg_u8[2] as f32 / 255.0,
        1.0,
    ];

    let cmds = vec![
        barrier_cmd(
            RES_ARGS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_ARGS,
            dst_offset: 0,
            src_id: RES_ARGS_INIT_UP,
            src_offset: 0,
            num_bytes: 20,
        },
        barrier_cmd(
            RES_ARGS,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            RES_INSTANCES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_args.spirv_binding,
                    kind: b_cs_args.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_ARGS,
                        offset: 0,
                        size: ARGS_BYTES as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_inst.spirv_binding,
                    kind: b_cs_inst.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_INSTANCES,
                        offset: 0,
                        size: INST_BYTES as u64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // UAV -> IndirectArgument and UAV -> NonPixelShaderResource barriers before ExecuteIndirect.
        barrier_cmd(
            RES_ARGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            RES_INSTANCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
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
            color: bg_f32,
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
            views: vec![(RES_VB_UP, 0, 8)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((RES_IB_UP, 0, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::ExecuteIndirect {
            pso_id: PSO_GFX,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_vs_inst.spirv_binding,
                kind: b_vs_inst.kind,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: RES_INSTANCES,
                    offset: 0,
                    size: INST_BYTES as u64,
                },
            }],
            args: vec![D3d12ExecIndirectArg::DrawIndexedInstanced],
            arg_buf_id: RES_ARGS,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 20,
        },
        barrier_cmd(
            RES_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RES_ARGS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_IMG,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RES_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_RB_ARGS,
            dst_offset: 0,
            src_id: RES_ARGS,
            src_offset: 0,
            num_bytes: 20,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (RES_VB_UP, vb_bytes.as_slice()),
                (RES_IB_UP, ib_bytes.as_slice()),
                (RES_ARGS_INIT_UP, args_init_bytes.as_slice()),
            ],
            &[(RES_RB_IMG, RB_IMG_BYTES), (RES_RB_ARGS, ARGS_BYTES)],
            &[gfx_pso],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("entry900 test 1 execute_batch");

    let args_rb = find_rb(&batch.readback_buffers, RES_RB_ARGS);
    let gpu_args: [u32; 5] = [
        u32::from_le_bytes(args_rb[0..4].try_into().unwrap()),
        u32::from_le_bytes(args_rb[4..8].try_into().unwrap()),
        u32::from_le_bytes(args_rb[8..12].try_into().unwrap()),
        u32::from_le_bytes(args_rb[12..16].try_into().unwrap()),
        u32::from_le_bytes(args_rb[16..20].try_into().unwrap()),
    ];
    assert_eq!(
        gpu_args,
        [6, 8, 0, 0, 0],
        "indirect DrawIndexedInstanced args mismatch on `{}`",
        caps.device_name
    );

    let palette: [[u8; 4]; 8] = [
        [235, 64, 52, 255],
        [52, 210, 88, 255],
        [56, 128, 240, 255],
        [244, 208, 48, 255],
        [48, 224, 224, 255],
        [228, 72, 216, 255],
        [244, 140, 44, 255],
        [168, 112, 244, 255],
    ];

    let img_rb = find_rb(&batch.readback_buffers, RES_RB_IMG);
    let mut tile_counts = [0usize; 8];
    let mut bg_count = 0usize;
    let mut mismatches = 0usize;
    for y in 0..H {
        for x in 0..W {
            let col = (x / 16) as usize;
            let row = (y / 32) as usize;
            let lx = x % 16;
            let ly = y % 32;
            let inside = (2..14).contains(&lx) && (4..28).contains(&ly);
            let idx = row * 4 + col;
            let expected = if inside {
                tile_counts[idx] += 1;
                palette[idx]
            } else {
                bg_count += 1;
                bg_u8
            };
            let got = read_rgba8(img_rb, PITCH, x, y);
            if got != expected {
                if mismatches < 8 {
                    eprintln!(
                        "[entry900 test 1 mismatch] ({x},{y}) got={got:?} expected={expected:?}"
                    );
                }
                mismatches += 1;
            }
        }
    }

    eprintln!(
        "[entry900 test 1] adapter=`{}` args={gpu_args:?} tile_counts={tile_counts:?} bg={bg_count} mismatches={mismatches}",
        caps.device_name,
    );
    assert_eq!(mismatches, 0, "indirect instanced pixel parity mismatch");
    assert_eq!(
        tile_counts, [288; 8],
        "each of 8 quads must cover 12x24=288 px"
    );
    assert_eq!(
        bg_count,
        4096 - 8 * 288,
        "background border pixel count mismatch"
    );

    let all_ids = [
        RES_VB_UP,
        RES_IB_UP,
        RES_ARGS_INIT_UP,
        RES_ARGS,
        RES_INSTANCES,
        RES_RTV,
        RES_RB_IMG,
        RES_RB_ARGS,
    ];
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: 6-Face Mipped TextureCube CopyTextureRegion + SampleLevel
// ============================================================================

const FULLSCREEN_TRI_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VsOut main(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? -3.0 : 1.0);
    VsOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return o;
}
"#;

const CUBE_SAMPLE_PS_HLSL: &str = r#"
TextureCube<float4> gCube : register(t0);
SamplerState gSamp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn input) : SV_Target0 {
    uint px = uint(input.pos.x);
    uint py = uint(input.pos.y);

    uint face = min(px / 16u, 5u);
    uint mip = (py >= 16u) ? 1u : 0u;
    float lx = float(px % 16u);
    float ly = float(py % 16u);

    float s = (lx + 0.5) / 16.0 * 2.0 - 1.0;
    float t = (ly + 0.5) / 16.0 * 2.0 - 1.0;

    float3 dir;
    if (face == 0u) {
        dir = float3( 1.0, -t, -s); // +X
    } else if (face == 1u) {
        dir = float3(-1.0, -t,  s); // -X
    } else if (face == 2u) {
        dir = float3( s,  1.0,  t); // +Y
    } else if (face == 3u) {
        dir = float3( s, -1.0, -t); // -Y
    } else if (face == 4u) {
        dir = float3( s, -t,  1.0); // +Z
    } else {
        dir = float3(-s, -t, -1.0); // -Z
    }

    return gCube.SampleLevel(gSamp, dir, float(mip));
}
"#;

fn cube_texel_color(face: u32, mip: u32, x: u32, y: u32) -> [u8; 4] {
    // Distinct base RGB per face on mip 0 and unmistakably shifted palette on mip 1,
    // plus monotonic (x, y) spatial gradients to verify orientation and zero face-order swap.
    const MIP0_BASE: [[u8; 3]; 6] = [
        [180, 20, 24],  // +X: red
        [24, 176, 32],  // -X: green
        [28, 36, 184],  // +Y: blue
        [184, 172, 20], // -Y: yellow
        [20, 176, 180], // +Z: cyan
        [180, 24, 176], // -Z: magenta
    ];
    const MIP1_BASE: [[u8; 3]; 6] = [
        [120, 84, 48],  // +X mip1
        [48, 120, 88],  // -X mip1
        [88, 52, 124],  // +Y mip1
        [124, 108, 64], // -Y mip1
        [56, 124, 116], // +Z mip1
        [116, 60, 120], // -Z mip1
    ];
    let f = face as usize;
    if mip == 0 {
        let b = MIP0_BASE[f];
        [
            b[0].saturating_add((x * 4) as u8),
            b[1].saturating_add((y * 4) as u8),
            b[2].saturating_add(((x + y) * 2) as u8),
            255,
        ]
    } else {
        let b = MIP1_BASE[f];
        [
            b[0].saturating_add((x * 8) as u8),
            b[1].saturating_add((y * 8) as u8),
            b[2].saturating_add(((x + y) * 4) as u8),
            255,
        ]
    }
}

#[test]
fn entry900_mipped_texturecube_copy_6face_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "mipped_texturecube_copy_6face";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const FACE_DIM: u32 = 16;
    const MIP_COUNT: u32 = 2;
    const OUT_W: u32 = FACE_DIM * 6; // 96
    const OUT_H: u32 = FACE_DIM * 2; // 32
    const OUT_PITCH: u32 = aligned_pitch(OUT_W * 4);
    const RB_BYTES: usize = (OUT_PITCH * OUT_H) as usize;

    const RES_CUBE: u64 = 900_2001;
    const RES_UP: u64 = 900_2002;
    const RES_RTV: u64 = 900_2003;
    const RES_RB: u64 = 900_2004;
    const PSO_GFX: u64 = 900_2101;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry900_cube_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry900_cube_ps.hlsl",
        CUBE_SAMPLE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_cube = find_binding(&ps_bindings, &[1], 0);
    let b_samp = find_binding(&ps_bindings, &[3], 0);

    // Pack all 12 subresources (6 faces x 2 mips) into one upload buffer with 512-byte offset alignment.
    let mut upload_bytes = Vec::new();
    let mut subres_copies: Vec<(u32, u32, u64, u32, u32)> = Vec::new();
    for face in 0..6u32 {
        for mip in 0..MIP_COUNT {
            let dim = FACE_DIM >> mip;
            let row_pitch = aligned_pitch(dim * 4);
            let aligned_off = upload_bytes.len().div_ceil(512) * 512;
            upload_bytes.resize(aligned_off, 0);
            let start_off = upload_bytes.len() as u64;
            let sub_size = (row_pitch * dim) as usize;
            upload_bytes.resize(upload_bytes.len() + sub_size, 0);
            for y in 0..dim {
                for x in 0..dim {
                    let px = cube_texel_color(face, mip, x, y);
                    let dst = start_off as usize + (y * row_pitch + x * 4) as usize;
                    upload_bytes[dst..dst + 4].copy_from_slice(&px);
                }
            }
            subres_copies.push((face, mip, start_off, row_pitch, dim));
        }
    }

    let resources = [
        D3d12ExecResourceSpec {
            id: RES_CUBE,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 3,
                width: FACE_DIM,
                height: FACE_DIM,
                depth_or_array_size: 6,
                mip_levels: MIP_COUNT,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        make_buffer_spec(RES_UP, upload_bytes.len() as u64, true, false),
        make_tex2d_spec(
            RES_RTV,
            OUT_W,
            OUT_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB, RB_BYTES as u64, false, true),
    ];

    let gfx_pso = make_fullscreen_gfx_pso(
        PSO_GFX,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let mut cmds = vec![barrier_cmd(
        RES_CUBE,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )];
    for &(face, mip, src_offset, row_pitch, dim) in &subres_copies {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: RES_CUBE,
            dst_mip: mip,
            dst_array_slice: face,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: RES_UP,
            src_offset,
            row_pitch,
            width: dim,
            height: dim,
            depth: 1,
        });
    }
    cmds.extend([
        barrier_cmd(
            RES_CUBE,
            D3D12_RESOURCE_STATE_COPY_DEST,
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
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, OUT_W as f32, OUT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, OUT_W as i32, OUT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cube.spirv_binding,
                    kind: b_cube.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_CUBE,
                        most_detailed_mip: 0,
                        mip_levels: MIP_COUNT,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 6,
                    },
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
            RES_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB,
            dst_offset: 0,
            row_pitch: OUT_PITCH,
            width: OUT_W,
            height: OUT_H,
            src_tex_id: RES_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let batch = exec
        .execute_batch(
            &resources,
            &[(RES_UP, upload_bytes.as_slice())],
            &[(RES_RB, RB_BYTES)],
            &[gfx_pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry900 test 2 execute_batch");

    let rb = find_rb(&batch.readback_buffers, RES_RB);
    let mut mismatches = 0usize;
    let mut face_mip0_centers = [[0u8; 4]; 6];
    let mut face_mip1_centers = [[0u8; 4]; 6];
    for py in 0..OUT_H {
        for px in 0..OUT_W {
            let face = px / FACE_DIM;
            let mip = u32::from(py >= FACE_DIM);
            let lx = px % FACE_DIM;
            let ly = py % FACE_DIM;
            let tx = lx >> mip;
            let ty = ly >> mip;
            let expected = cube_texel_color(face, mip, tx, ty);
            let got = read_rgba8(rb, OUT_PITCH, px, py);
            if lx == 8 && ly == 8 {
                if mip == 0 {
                    face_mip0_centers[face as usize] = got;
                } else {
                    face_mip1_centers[face as usize] = got;
                }
            }
            if got != expected {
                if mismatches < 12 {
                    eprintln!(
                        "[entry900 test 2 mismatch] ({px},{py}) face={face} mip={mip} got={got:?} expected={expected:?}"
                    );
                }
                mismatches += 1;
            }
        }
    }

    // Confirm all 6 faces are mutually distinct and mip0 != mip1 on every face.
    for a in 0..6 {
        assert_ne!(
            face_mip0_centers[a], face_mip1_centers[a],
            "face {a} mip 0 and mip 1 must differ"
        );
        for b in (a + 1)..6 {
            assert_ne!(
                face_mip0_centers[a], face_mip0_centers[b],
                "faces {a} and {b} mip 0 must be distinct"
            );
        }
    }

    eprintln!(
        "[entry900 test 2] adapter=`{}` faces=6 mips=2 pixels=3072 mismatches={mismatches}",
        caps.device_name,
    );
    assert_eq!(mismatches, 0, "TextureCube 6-face mip parity mismatch");

    let all_ids = [RES_CUBE, RES_UP, RES_RTV, RES_RB];
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Dual-Queue Async Compute <-> Direct Timeline Handshake
// ============================================================================

const GEN_HEIGHT_NORM_CS_HLSL: &str = r#"
RWTexture2D<float4> gHeightNorm : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    float u = (float(tid.x) + 0.5) / 64.0;
    float v = (float(tid.y) + 0.5) / 64.0;
    float two_pi = 6.28318530;

    float sx = sin(u * two_pi);
    float cx = cos(u * two_pi);
    float sy = sin(v * two_pi);
    float cy = cos(v * two_pi);

    float h = 0.5 + 0.25 * sx * cy;
    float dh_du = 0.25 * cx * cy * two_pi * 0.22;
    float dh_dv = -0.25 * sx * sy * two_pi * 0.22;
    float3 n = normalize(float3(-dh_du, -dh_dv, 1.0));

    gHeightNorm[tid.xy] = float4(n * 0.5 + 0.5, h);
}
"#;

const LIT_HEIGHT_PS_HLSL: &str = r#"
Texture2D<float4> gHeightNorm : register(t0);
SamplerState gSamp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn input) : SV_Target0 {
    float4 hn = gHeightNorm.SampleLevel(gSamp, input.uv, 0.0);
    float3 n = normalize(hn.rgb * 2.0 - 1.0);
    float h = hn.a;

    float3 l = normalize(float3(0.55, 0.45, 0.70));
    float ndl = saturate(dot(n, l));

    float3 low_col  = float3(0.18, 0.36, 0.72);
    float3 high_col = float3(0.88, 0.62, 0.28);
    float3 albedo = lerp(low_col, high_col, h);

    float3 lit = saturate(albedo * (0.22 + 0.78 * ndl));
    return float4(lit, 1.0);
}
"#;

const REDUCE_LUMA_CHECKSUM_CS_HLSL: &str = r#"
Texture2D<float4> gLit : register(t0);
RWByteAddressBuffer gOut : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }
    float4 c = gLit.Load(int3(tid.xy, 0));
    uint r = uint(round(saturate(c.r) * 255.0));
    uint g = uint(round(saturate(c.g) * 255.0));
    uint b = uint(round(saturate(c.b) * 255.0));
    uint luma = (77u * r + 150u * g + 29u * b) >> 8u;
    uint wsum = (tid.x + 1u) * r + (tid.y + 1u) * g + ((tid.x ^ tid.y) + 1u) * b;

    uint dummy;
    gOut.InterlockedAdd(0u, r, dummy);
    gOut.InterlockedAdd(4u, g, dummy);
    gOut.InterlockedAdd(8u, b, dummy);
    gOut.InterlockedAdd(12u, luma, dummy);
    gOut.InterlockedAdd(16u, 1u, dummy);
    gOut.InterlockedAdd(20u, wsum, dummy);
}
"#;

fn cpu_stage3_lit_pixel(x: u32, y: u32) -> [u8; 4] {
    let u = (x as f32 + 0.5) / 64.0;
    let v = (y as f32 + 0.5) / 64.0;
    let two_pi = std::f32::consts::TAU;

    let sx = (u * two_pi).sin();
    let cx = (u * two_pi).cos();
    let sy = (v * two_pi).sin();
    let cy = (v * two_pi).cos();

    let h = 0.5 + 0.25 * sx * cy;
    let dh_du = 0.25 * cx * cy * two_pi * 0.22;
    let dh_dv = -0.25 * sx * sy * two_pi * 0.22;
    let n_len = (dh_du * dh_du + dh_dv * dh_dv + 1.0).sqrt();
    let nx = -dh_du / n_len;
    let ny = -dh_dv / n_len;
    let nz = 1.0 / n_len;

    // R16G16B16A16_FLOAT intermediate preserves full normal/height precision without 8-bit cliff.
    let nn = [nx, ny, nz];
    let q_h = h.clamp(0.0, 1.0);

    let l_raw = [0.55f32, 0.45, 0.70];
    let l_len = (l_raw[0] * l_raw[0] + l_raw[1] * l_raw[1] + l_raw[2] * l_raw[2]).sqrt();
    let l = [l_raw[0] / l_len, l_raw[1] / l_len, l_raw[2] / l_len];

    let ndl = (nn[0] * l[0] + nn[1] * l[1] + nn[2] * l[2]).clamp(0.0, 1.0);
    let low = [0.18f32, 0.36, 0.72];
    let high = [0.88f32, 0.62, 0.28];
    let shade = 0.22 + 0.78 * ndl;
    let out_r = ((low[0] + (high[0] - low[0]) * q_h) * shade).clamp(0.0, 1.0);
    let out_g = ((low[1] + (high[1] - low[1]) * q_h) * shade).clamp(0.0, 1.0);
    let out_b = ((low[2] + (high[2] - low[2]) * q_h) * shade).clamp(0.0, 1.0);

    [
        (out_r * 255.0).round() as u8,
        (out_g * 255.0).round() as u8,
        (out_b * 255.0).round() as u8,
        255,
    ]
}

#[test]
fn entry900_dual_queue_compute_direct_timeline_handshake_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "dual_queue_compute_direct_timeline_handshake";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_IMG_BYTES: usize = (PITCH * H) as usize;
    const REDUCE_BYTES: usize = 256;

    const FENCE_ID: u64 = 900_3901;
    const RES_HEIGHT_NORM: u64 = 900_3001;
    const RES_LIT_RTV: u64 = 900_3002;
    const RES_REDUCE: u64 = 900_3003;
    const RES_RB_IMG: u64 = 900_3004;
    const RES_RB_REDUCE: u64 = 900_3005;

    const PSO_GEN_CS: u64 = 900_3101;
    const PSO_LIT_GFX: u64 = 900_3102;
    const PSO_REDUCE_CS: u64 = 900_3103;

    let (gen_spv, gen_bindings) = compile_hlsl_stage(
        "entry900_gen_height_norm_cs.hlsl",
        GEN_HEIGHT_NORM_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry900_lit_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry900_lit_ps.hlsl",
        LIT_HEIGHT_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (red_spv, red_bindings) = compile_hlsl_stage(
        "entry900_reduce_cs.hlsl",
        REDUCE_LUMA_CHECKSUM_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );

    let b_gen_out = find_binding(&gen_bindings, &[10], 0);
    let b_ps_tex = find_binding(&ps_bindings, &[1], 0);
    let b_ps_samp = find_binding(&ps_bindings, &[3], 0);
    let b_red_in = find_binding(&red_bindings, &[1], 0);
    let b_red_out = find_binding(&red_bindings, &[4], 0);

    let resources = [
        make_tex2d_spec(
            RES_HEIGHT_NORM,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            RES_LIT_RTV,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_REDUCE, REDUCE_BYTES as u64, false, false),
        make_buffer_spec(RES_RB_IMG, RB_IMG_BYTES as u64, false, true),
        make_buffer_spec(RES_RB_REDUCE, REDUCE_BYTES as u64, false, true),
    ];

    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_GEN_CS,
            cs_spirv: gen_spv,
            bindings: gen_bindings,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_REDUCE_CS,
            cs_spirv: red_spv,
            bindings: red_bindings,
        },
    ];
    let gfx_psos = [make_fullscreen_gfx_pso(
        PSO_LIT_GFX,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];

    exec.create_fence(FENCE_ID, 0).expect("create_fence");

    // Stage 1: COMPUTE queue generates procedural normal/height texture and signals fence=1.
    let stage1_cmds = vec![
        barrier_cmd(
            RES_HEIGHT_NORM,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_GEN_CS,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_gen_out.spirv_binding,
                kind: b_gen_out.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: RES_HEIGHT_NORM,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                },
            }],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            RES_HEIGHT_NORM,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        ),
    ];

    let s1 = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &resources,
            &[],
            &[],
            &gfx_psos,
            &cmp_psos,
            &stage1_cmds,
            &[],
            &[(FENCE_ID, 1)],
            false,
            None,
        )
        .expect("entry900 test 3 stage 1 compute");

    // Stage 2: DIRECT queue waits on fence=1, renders lit geometry reading normal/height texture,
    // and signals fence=2 back to COMPUTE.
    let stage2_cmds = vec![
        barrier_cmd(
            RES_HEIGHT_NORM,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_LIT_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_LIT_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_LIT_RTV, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_LIT_GFX,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_tex.spirv_binding,
                    kind: b_ps_tex.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_HEIGHT_NORM, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_samp.spirv_binding,
                    kind: b_ps_samp.kind,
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
            RES_LIT_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COMMON,
        ),
    ];

    let s2 = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[],
            &[],
            &[],
            &stage2_cmds,
            &[(FENCE_ID, 1)],
            &[(FENCE_ID, 2)],
            false,
            None,
        )
        .expect("entry900 test 3 stage 2 direct");

    // Stage 3: COMPUTE queue waits on fence=2, reduces rendered RTV luminance/checksum,
    // copies both RTV and reduction buffer to readback, and signals fence=3.
    let stage3_cmds = vec![
        barrier_cmd(
            RES_REDUCE,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::FillBuffer {
            dst_id: RES_REDUCE,
            dst_offset: 0,
            num_bytes: 32,
            pattern: vec![0u8; 4],
        },
        barrier_cmd(
            RES_REDUCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            RES_LIT_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_REDUCE_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_red_in.spirv_binding,
                    kind: b_red_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_LIT_RTV, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_red_out.spirv_binding,
                    kind: b_red_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_REDUCE,
                        offset: 0,
                        size: REDUCE_BYTES as u64,
                    },
                },
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            RES_LIT_RTV,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RES_REDUCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_IMG,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RES_LIT_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_RB_REDUCE,
            dst_offset: 0,
            src_id: RES_REDUCE,
            src_offset: 0,
            num_bytes: 24,
        },
    ];

    let s3 = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[(RES_RB_IMG, RB_IMG_BYTES), (RES_RB_REDUCE, REDUCE_BYTES)],
            &[],
            &[],
            &stage3_cmds,
            &[(FENCE_ID, 2)],
            &[(FENCE_ID, 3)],
            true,
            None,
        )
        .expect("entry900 test 3 stage 3 compute");

    let completed = exec
        .fence_completed_value(FENCE_ID)
        .expect("fence_completed_value");
    assert!(
        completed >= 3,
        "timeline fence must reach >= 3, got {completed}"
    );

    let img_rb = find_rb(&s3.readback_buffers, RES_RB_IMG);
    let red_rb = find_rb(&s3.readback_buffers, RES_RB_REDUCE);
    let gpu_red: [u32; 6] = [
        u32::from_le_bytes(red_rb[0..4].try_into().unwrap()),
        u32::from_le_bytes(red_rb[4..8].try_into().unwrap()),
        u32::from_le_bytes(red_rb[8..12].try_into().unwrap()),
        u32::from_le_bytes(red_rb[12..16].try_into().unwrap()),
        u32::from_le_bytes(red_rb[16..20].try_into().unwrap()),
        u32::from_le_bytes(red_rb[20..24].try_into().unwrap()),
    ];

    let mut max_rgb_diff = 0u8;
    let mut rgb_over_1lsb = 0usize;
    let mut rb_sum_r = 0u32;
    let mut rb_sum_g = 0u32;
    let mut rb_sum_b = 0u32;
    let mut rb_sum_luma = 0u32;
    let mut rb_wsum = 0u32;

    for y in 0..H {
        for x in 0..W {
            let got = read_rgba8(img_rb, PITCH, x, y);
            let ref_px = cpu_stage3_lit_pixel(x, y);
            for ch in 0..4 {
                let diff = got[ch].abs_diff(ref_px[ch]);
                if diff > max_rgb_diff {
                    max_rgb_diff = diff;
                }
                if diff > 1 {
                    rgb_over_1lsb += 1;
                }
            }
            let r = u32::from(got[0]);
            let g = u32::from(got[1]);
            let b = u32::from(got[2]);
            let luma = (77 * r + 150 * g + 29 * b) >> 8;
            let wsum = (x + 1) * r + (y + 1) * g + ((x ^ y) + 1) * b;
            rb_sum_r = rb_sum_r.wrapping_add(r);
            rb_sum_g = rb_sum_g.wrapping_add(g);
            rb_sum_b = rb_sum_b.wrapping_add(b);
            rb_sum_luma = rb_sum_luma.wrapping_add(luma);
            rb_wsum = rb_wsum.wrapping_add(wsum);
        }
    }

    let expected_red = [rb_sum_r, rb_sum_g, rb_sum_b, rb_sum_luma, W * H, rb_wsum];
    eprintln!(
        "[entry900 test 3] adapter=`{}` slots=({},{},{}) fence={completed} max_rgb_diff={max_rgb_diff} gpu_red={gpu_red:?} rb_red={expected_red:?}",
        caps.device_name, s1.submitted_queue_slot, s2.submitted_queue_slot, s3.submitted_queue_slot,
    );
    assert_eq!(
        rgb_over_1lsb, 0,
        "rendered lit RGB exceeded 1 LSB against CPU reference (max_diff={max_rgb_diff})"
    );
    assert_eq!(
        gpu_red, expected_red,
        "compute reduction must match rendered RTV readback bit-for-bit"
    );

    exec.destroy_fence(FENCE_ID);
    let all_ids = [
        RES_HEIGHT_NORM,
        RES_LIT_RTV,
        RES_REDUCE,
        RES_RB_IMG,
        RES_RB_REDUCE,
    ];
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Multi-Pass OMSetStencilRef Portal Masking + Depth Read-Only SRV
// ============================================================================

const PORTAL_RECT_VS_HLSL: &str = r#"
cbuffer RectParams : register(b0) {
    float4 gRectNdc; // (x0, y_bot, x1, y_top)
    float4 gColorDepth; // rgb = color, a = depth_z
};

struct VsOut {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

VsOut main(uint vid : SV_VertexID) {
    // 2 triangles (6 vertices) covering gRectNdc.
    float2 corners[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0)
    };
    float2 c = corners[vid];
    float x = lerp(gRectNdc.x, gRectNdc.z, c.x);
    float y = lerp(gRectNdc.y, gRectNdc.w, c.y);
    VsOut o;
    o.pos = float4(x, y, gColorDepth.a, 1.0);
    o.color = float4(gColorDepth.rgb, 1.0);
    return o;
}
"#;

const SOLID_COLOR_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

float4 main(PsIn input) : SV_Target0 {
    return input.color;
}
"#;

const DEPTH_SRV_VIS_PS_HLSL: &str = r#"
Texture2D<float> gDepth : register(t0);
SamplerState gSamp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn input) : SV_Target0 {
    float d = gDepth.SampleLevel(gSamp, input.uv, 0.0);
    float in_p1 = (abs(d - 0.25) < 0.02) ? 1.0 : 0.0;
    float in_p2 = (abs(d - 0.75) < 0.02) ? 1.0 : 0.0;
    return float4(saturate(d), in_p1, in_p2, 1.0);
}
"#;

fn pack_rect_cb(rect_ndc: [f32; 4], color_depth: [f32; 4]) -> [u8; 256] {
    let mut out = [0u8; 256];
    for (i, v) in rect_ndc.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, v) in color_depth.iter().enumerate() {
        out[16 + i * 4..16 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn entry900_stencil_portal_masking_depth_srv_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "stencil_portal_masking_depth_srv";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    const RES_DSV: u64 = 900_4001;
    const RES_PORTAL_RTV: u64 = 900_4002;
    const RES_DEPTH_RTV: u64 = 900_4003;
    const RES_CB_UP: u64 = 900_4004;
    const RES_RB_PORTAL: u64 = 900_4005;
    const RES_RB_DEPTH: u64 = 900_4006;

    const PSO_STENCIL_WRITE: u64 = 900_4101;
    const PSO_STENCIL_TEST: u64 = 900_4102;
    const PSO_DEPTH_VIS: u64 = 900_4103;

    let (rect_vs_spv, rect_vs_bindings) = compile_hlsl_stage(
        "entry900_portal_rect_vs.hlsl",
        PORTAL_RECT_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (solid_ps_spv, solid_ps_bindings) = compile_hlsl_stage(
        "entry900_portal_solid_ps.hlsl",
        SOLID_COLOR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (fs_vs_spv, fs_vs_bindings) = compile_hlsl_stage(
        "entry900_depth_vis_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (depth_ps_spv, depth_ps_bindings) = compile_hlsl_stage(
        "entry900_depth_vis_ps.hlsl",
        DEPTH_SRV_VIS_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_vs_cb = find_binding(&rect_vs_bindings, &[0], 0);
    let b_depth_srv = find_binding(&depth_ps_bindings, &[1], 0);
    let b_depth_samp = find_binding(&depth_ps_bindings, &[3], 0);

    // 4 CBV slices at 256-byte offsets:
    //   0: Portal 1 mask rect [8..28) x [12..52), z = 0.25
    //   1: Portal 2 mask rect [36..56) x [12..52), z = 0.75
    //   2: Fullscreen orange (240, 120, 32) for stencil ref=1
    //   3: Fullscreen cyan (32, 200, 232) for stencil ref=2
    let p1_ndc = [
        8.0 / 64.0 * 2.0 - 1.0,
        1.0 - 52.0 / 64.0 * 2.0,
        28.0 / 64.0 * 2.0 - 1.0,
        1.0 - 12.0 / 64.0 * 2.0,
    ];
    let p2_ndc = [
        36.0 / 64.0 * 2.0 - 1.0,
        1.0 - 52.0 / 64.0 * 2.0,
        56.0 / 64.0 * 2.0 - 1.0,
        1.0 - 12.0 / 64.0 * 2.0,
    ];
    let full_ndc = [-1.0, -1.0, 1.0, 1.0];

    let p1_col_u8: [u8; 4] = [240, 120, 32, 255];
    let p2_col_u8: [u8; 4] = [32, 200, 232, 255];
    let bg_col_u8: [u8; 4] = [20, 24, 32, 255];

    let mut cb_bytes = Vec::with_capacity(4 * 256);
    cb_bytes.extend_from_slice(&pack_rect_cb(p1_ndc, [1.0, 0.0, 0.0, 0.25]));
    cb_bytes.extend_from_slice(&pack_rect_cb(p2_ndc, [0.0, 0.0, 1.0, 0.75]));
    cb_bytes.extend_from_slice(&pack_rect_cb(
        full_ndc,
        [
            p1_col_u8[0] as f32 / 255.0,
            p1_col_u8[1] as f32 / 255.0,
            p1_col_u8[2] as f32 / 255.0,
            0.5,
        ],
    ));
    cb_bytes.extend_from_slice(&pack_rect_cb(
        full_ndc,
        [
            p2_col_u8[0] as f32 / 255.0,
            p2_col_u8[1] as f32 / 255.0,
            p2_col_u8[2] as f32 / 255.0,
            0.5,
        ],
    ));

    let resources = [
        make_tex2d_spec(RES_DSV, W, H, 1, DXGI_FORMAT_D24_UNORM_S8_UINT, true, false),
        make_tex2d_spec(
            RES_PORTAL_RTV,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            RES_DEPTH_RTV,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_CB_UP, cb_bytes.len() as u64, true, false),
        make_buffer_spec(RES_RB_PORTAL, RB_BYTES as u64, false, true),
        make_buffer_spec(RES_RB_DEPTH, RB_BYTES as u64, false, true),
    ];

    let rect_bindings = merge_bindings(&[&rect_vs_bindings, &solid_ps_bindings]);

    // PSO A: Write depth + stencil (REPLACE with dynamic StencilRef), color write mask = 0.
    let mut pso_write = make_fullscreen_gfx_pso(
        PSO_STENCIL_WRITE,
        rect_vs_spv.clone(),
        solid_ps_spv.clone(),
        rect_bindings.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_write.dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    pso_write.write_mask[0] = 0;
    pso_write.depth_enable = true;
    pso_write.depth_write = true;
    pso_write.depth_func = D3D12_COMPARISON_FUNC_LESS;
    pso_write.stencil_enable = true;
    pso_write.stencil_read_mask = 0xFF;
    pso_write.stencil_write_mask = 0xFF;
    let stencil_write_op = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_REPLACE,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    pso_write.front_stencil = stencil_write_op;
    pso_write.back_stencil = stencil_write_op;

    // PSO B: Stencil-masked color pass (EQUAL to dynamic StencilRef), depth test disabled,
    // stencil write mask = 0.
    let mut pso_test = make_fullscreen_gfx_pso(
        PSO_STENCIL_TEST,
        rect_vs_spv,
        solid_ps_spv,
        rect_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_test.dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    pso_test.write_mask[0] = D3D12_COLOR_WRITE_ENABLE_ALL;
    pso_test.depth_enable = false;
    pso_test.depth_write = false;
    pso_test.stencil_enable = true;
    pso_test.stencil_read_mask = 0xFF;
    pso_test.stencil_write_mask = 0x00;
    let stencil_test_op = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    pso_test.front_stencil = stencil_test_op;
    pso_test.back_stencil = stencil_test_op;

    // PSO C: Depth read-only SRV visualization pass (R24_UNORM_X8_TYPELESS).
    let pso_depth = make_fullscreen_gfx_pso(
        PSO_DEPTH_VIS,
        fs_vs_spv,
        depth_ps_spv,
        merge_bindings(&[&fs_vs_bindings, &depth_ps_bindings]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let cb_slot = |idx: u64| {
        vec![D3d12ExecBoundSlot {
            spirv_binding: b_vs_cb.spirv_binding,
            kind: b_vs_cb.kind,
            stages: SHADER_STAGE_VERTEX_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: RES_CB_UP,
                offset: idx * 256,
                size: 256,
            },
        }]
    };

    let cmds = vec![
        barrier_cmd(
            RES_PORTAL_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            RES_DSV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_PORTAL_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                bg_col_u8[0] as f32 / 255.0,
                bg_col_u8[1] as f32 / 255.0,
                bg_col_u8[2] as f32 / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: RES_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3, // DEPTH | STENCIL
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_PORTAL_RTV, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(RES_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Pass A: Portal 1 mask (ref=1, z=0.25) and Portal 2 mask (ref=2, z=0.75).
        D3d12ExecCommand::SetStencilRef(1),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STENCIL_WRITE,
            bindings: cb_slot(0),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(2),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STENCIL_WRITE,
            bindings: cb_slot(1),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass B: Stencil-masked fullscreen fills using dynamic OMSetStencilRef (1 vs 2).
        D3d12ExecCommand::SetStencilRef(1),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STENCIL_TEST,
            bindings: cb_slot(2),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(2),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STENCIL_TEST,
            bindings: cb_slot(3),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass C: Transition DSV -> read-only SRV (R24_UNORM_X8_TYPELESS) and sample depth.
        barrier_cmd(
            RES_DSV,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_DEPTH_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_DEPTH_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_DEPTH_RTV, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH_VIS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_depth_srv.spirv_binding,
                    kind: b_depth_srv.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_DSV,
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
                    spirv_binding: b_depth_samp.spirv_binding,
                    kind: b_depth_samp.kind,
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
            RES_PORTAL_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RES_DEPTH_RTV,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_PORTAL,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RES_PORTAL_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_DEPTH,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RES_DEPTH_RTV,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(RES_CB_UP, cb_bytes.as_slice())],
            &[(RES_RB_PORTAL, RB_BYTES), (RES_RB_DEPTH, RB_BYTES)],
            &[pso_write, pso_test, pso_depth],
            &[],
            &cmds,
            None,
        )
        .expect("entry900 test 4 execute_batch");

    let portal_rb = find_rb(&batch.readback_buffers, RES_RB_PORTAL);
    let depth_rb = find_rb(&batch.readback_buffers, RES_RB_DEPTH);

    let mut p1_count = 0usize;
    let mut p2_count = 0usize;
    let mut bg_count = 0usize;
    let mut portal_mismatches = 0usize;
    let mut depth_mismatches = 0usize;

    for y in 0..H {
        for x in 0..W {
            let in_p1 = (8..28).contains(&x) && (12..52).contains(&y);
            let in_p2 = (36..56).contains(&x) && (12..52).contains(&y);

            let exp_portal = if in_p1 {
                p1_count += 1;
                p1_col_u8
            } else if in_p2 {
                p2_count += 1;
                p2_col_u8
            } else {
                bg_count += 1;
                bg_col_u8
            };
            let got_portal = read_rgba8(portal_rb, PITCH, x, y);
            if got_portal != exp_portal {
                if portal_mismatches < 8 {
                    eprintln!(
                        "[entry900 test 4 portal mismatch] ({x},{y}) got={got_portal:?} expected={exp_portal:?}"
                    );
                }
                portal_mismatches += 1;
            }

            let got_depth = read_rgba8(depth_rb, PITCH, x, y);
            let (exp_d_r, exp_g, exp_b) = if in_p1 {
                (64u8, 255u8, 0u8)
            } else if in_p2 {
                (191u8, 0u8, 255u8)
            } else {
                (255u8, 0u8, 0u8)
            };
            let depth_ok = got_depth[0].abs_diff(exp_d_r) <= 1
                && got_depth[1] == exp_g
                && got_depth[2] == exp_b
                && got_depth[3] == 255;
            if !depth_ok {
                if depth_mismatches < 8 {
                    eprintln!(
                        "[entry900 test 4 depth SRV mismatch] ({x},{y}) got={got_depth:?} expected=({exp_d_r},{exp_g},{exp_b},255)"
                    );
                }
                depth_mismatches += 1;
            }
        }
    }

    eprintln!(
        "[entry900 test 4] adapter=`{}` portal_counts=(p1={p1_count}, p2={p2_count}, bg={bg_count}) portal_mismatches={portal_mismatches} depth_srv_mismatches={depth_mismatches}",
        caps.device_name,
    );
    assert_eq!(p1_count, 800, "Portal 1 region count must be 20x40=800");
    assert_eq!(p2_count, 800, "Portal 2 region count must be 20x40=800");
    assert_eq!(bg_count, 2496, "Background region count must be 2496");
    assert_eq!(
        portal_mismatches, 0,
        "stencil portal masking mismatch / bleed"
    );
    assert_eq!(
        depth_mismatches, 0,
        "depth read-only SRV (R24_UNORM_X8_TYPELESS) mismatch"
    );

    let all_ids = [
        RES_DSV,
        RES_PORTAL_RTV,
        RES_DEPTH_RTV,
        RES_CB_UP,
        RES_RB_PORTAL,
        RES_RB_DEPTH,
    ];
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
