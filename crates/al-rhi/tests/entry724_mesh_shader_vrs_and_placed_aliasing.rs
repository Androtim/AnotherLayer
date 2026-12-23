//! Entry #724: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Hardware Mesh Shader (`DispatchMesh` / `VK_EXT_mesh_shader`) Multi-Workgroup Primitive
//!    Emission with Per-Primitive Attributes: compiles `ms_6_5` + `ps_6_5` via `al-shader`,
//!    dispatches `DispatchMesh(2, 2, 1)` where each workgroup uses `SV_GroupID` to emit a
//!    distinct colored quadrant with a `PerPrimitive` color attribute into a `64x64`
//!    `R8G8B8A8_UNORM` render target, and verifies `4096/4096` exact pixels on readback.
//!    Capability-gated cleanly on adapters without `VK_EXT_mesh_shader`.
//! 2. Variable Rate Shading (`RSSetShadingRate` 1x1 vs 2x2) with Mid-Pass Rate Switching:
//!    inside a single `SetRenderTargets` render pass on a `64x64` `R8G8B8A8_UNORM` target,
//!    draws a high-frequency 1-pixel checkerboard to the left half (`x in 0..32`) at `1x1`
//!    shading rate, then switches dynamically mid-pass to `2x2` shading rate and draws the
//!    right half (`x in 32..64`). On VRS-capable adapters, verifies `1024/1024` horizontal
//!    and vertical pixel transitions on the left half and exact `2x2` coarse-block uniformity
//!    (`0` intra-block diffs across all `256` non-black `2x2` blocks) on the right half; on
//!    adapters lacking VRS, verifies clean fallback rendering without errors.
//! 3. Placed-Heap Resource Aliasing (`CreatePlacedResource` + Explicit `AliasingBarrier`):
//!    allocates a single device-local heap, places Texture A (`64x64` `R8G8B8A8_UNORM`) and
//!    Texture B (`32x32` `R32G32B32A32_FLOAT`) at the same heap offset `0`, renders and reads
//!    back Texture A (`4096/4096` exact RGBA8 pixels), issues `AliasingBarrier(A -> B)`,
//!    clears + renders + reads back Texture B (`1024/1024` exact RGBA32F pixels), then issues
//!    `AliasingBarrier(B -> A)`, clears + renders a new pattern + reads back Texture A
//!    (`4096/4096` exact RGBA8 pixels).
//! 4. Zero-Leak Teardown: asserts `active_slabs == 0`, `resident_bytes == 0`,
//!    `pending_res == 0`, `pending_slabs == 0`, `tracked == 0`, and `recycled == (0, 0)` on
//!    all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec, D3d12ExecRenderTarget,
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
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    mesh_shader_supported: bool,
    vrs_supported: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry724")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry724_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry724 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        mesh_shader_supported: vk_dev.supports_mesh_shader(),
        vrs_supported: vk_dev.supports_fragment_shading_rate(),
    };
    eprintln!(
        "[entry724] {label}: adapter={} vendor=0x{:04x} device=0x{:04x} mesh_shader={} vrs={}",
        caps.device_name,
        info.vendor_id,
        info.device_id,
        caps.mesh_shader_supported,
        caps.vrs_supported,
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

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ms_spirv: Option<Vec<u32>>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv,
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
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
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

fn read_rgba32f(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [f32; 4] {
    let off = y as usize * pitch + x as usize * 16;
    [
        f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn align_up(value: u64, alignment: u64) -> u64 {
    let a = alignment.max(1);
    value.div_ceil(a) * a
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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry724 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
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

// ============================================================================
// Test 1: Hardware Mesh Shader (DispatchMesh(2, 2, 1) + Per-Primitive Color)
// ============================================================================

#[test]
fn entry724_mesh_shader_multi_workgroup_per_primitive_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("mesh_shader") else {
        return;
    };
    if !caps.mesh_shader_supported {
        eprintln!(
            "[entry724 skip] mesh_shader: adapter={} lacks VK_EXT_mesh_shader",
            caps.device_name
        );
        cleanup_and_check_leaks(&mut exec, &[], &[], "mesh_shader_skip");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    // 4 workgroups via DispatchMesh(2, 2, 1):
    //   gid = (0, 0): top-left quadrant     -> Red    (255,   0,   0, 255)
    //   gid = (1, 0): top-right quadrant    -> Green  (  0, 255,   0, 255)
    //   gid = (0, 1): bottom-left quadrant  -> Blue   (  0,   0, 255, 255)
    //   gid = (1, 1): bottom-right quadrant -> Yellow (255, 255,   0, 255)
    // Note: D3D12 NDC y = +1 maps to pixel row 0 (top) and y = -1 maps to pixel row 63 (bottom).
    let ms_hlsl = r#"
struct VertOut {
    float4 pos : SV_Position;
};

struct PrimOut {
    bool cull : SV_CullPrimitive;
    float4 color : COLOR0;
};

[numthreads(1, 1, 1)]
[outputtopology("triangle")]
void MS_Quadrants(
    uint3 gid : SV_GroupID,
    uint gtid : SV_GroupThreadID,
    out vertices VertOut verts[4],
    out indices uint3 tris[2],
    out primitives PrimOut prims[2]
) {
    SetMeshOutputCounts(4u, 2u);
    if (gtid == 0u) {
        float x0 = -1.0f + float(gid.x);
        float x1 = x0 + 1.0f;
        float y_top = 1.0f - float(gid.y);
        float y_bot = y_top - 1.0f;

        verts[0].pos = float4(x0, y_bot, 0.0f, 1.0f);
        verts[1].pos = float4(x1, y_bot, 0.0f, 1.0f);
        verts[2].pos = float4(x1, y_top, 0.0f, 1.0f);
        verts[3].pos = float4(x0, y_top, 0.0f, 1.0f);

        tris[0] = uint3(0u, 1u, 2u);
        tris[1] = uint3(0u, 2u, 3u);

        float4 qcolor = float4(1.0f, 0.0f, 0.0f, 1.0f);
        if (gid.x == 1u && gid.y == 0u) {
            qcolor = float4(0.0f, 1.0f, 0.0f, 1.0f);
        } else if (gid.x == 0u && gid.y == 1u) {
            qcolor = float4(0.0f, 0.0f, 1.0f, 1.0f);
        } else if (gid.x == 1u && gid.y == 1u) {
            qcolor = float4(1.0f, 1.0f, 0.0f, 1.0f);
        }

        prims[0].cull = false;
        prims[0].color = qcolor;
        prims[1].cull = false;
        prims[1].color = qcolor;
    }
}
"#;

    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    perprimitive float4 color : COLOR0;
};

float4 PS_Quadrants(PSIn inp) : SV_Target0 {
    return inp.color;
}
"#;

    let (ms_spv, _ms_bind) = compile_hlsl_stage(
        "entry724_mesh_ms.hlsl",
        ms_hlsl,
        "MS_Quadrants",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (ps_spv, _ps_bind) = compile_hlsl_stage(
        "entry724_mesh_ps.hlsl",
        ps_hlsl,
        "PS_Quadrants",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const W: u32 = 64;
    const H: u32 = 64;
    let row_pitch = (W * 4).next_multiple_of(256);
    let rb_bytes = u64::from(row_pitch) * u64::from(H);

    const RT_ID: u64 = 724_101;
    const RB_ID: u64 = 724_102;
    const PSO_ID: u64 = 724_103;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: RT_ID,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RB_ID,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: rb_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let pso = make_gfx_pso(
        PSO_ID,
        Vec::new(),
        Some(ms_spv),
        ps_spv,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let cmds = vec![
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
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DispatchMesh {
            pso_id: PSO_ID,
            bindings: Vec::new(),
            x: 2,
            y: 2,
            z: 1,
        },
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[],
            &[(RB_ID, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute mesh shader batch");
    let raw = find_rb(&out.readback_buffers, RB_ID);

    let mut exact = 0usize;
    let mut quad_counts = [0usize; 4];
    for y in 0..H {
        for x in 0..W {
            let px = read_rgba8(raw, row_pitch as usize, x, y);
            let qx = usize::from(x >= W / 2);
            let qy = usize::from(y >= H / 2);
            let q_idx = qy * 2 + qx;
            let expected = match q_idx {
                0 => [255, 0, 0, 255],
                1 => [0, 255, 0, 255],
                2 => [0, 0, 255, 255],
                _ => [255, 255, 0, 255],
            };
            assert_eq!(
                px, expected,
                "mesh shader pixel mismatch at ({x}, {y}) quadrant={q_idx}"
            );
            exact += 1;
            quad_counts[q_idx] += 1;
        }
    }
    assert_eq!(exact, (W * H) as usize, "expected 4096/4096 exact pixels");
    assert_eq!(quad_counts, [1024, 1024, 1024, 1024]);
    eprintln!(
        "[entry724 pass] mesh_shader on {}: exact={exact}/4096 quadrants={quad_counts:?}",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &[RT_ID, RB_ID], &[], "mesh_shader");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Variable Rate Shading (1x1 vs 2x2 Mid-Pass Shading Rate Switch)
// ============================================================================

#[test]
fn entry724_vrs_mid_pass_switch_1x1_vs_2x2_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("vrs_mid_pass") else {
        return;
    };

    let vs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
};

VSOut VS_Full(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2(-1.0f, -1.0f);
    if (vid == 1u) {
        p = float2(3.0f, -1.0f);
    } else if (vid == 2u) {
        p = float2(-1.0f, 3.0f);
    }
    o.pos = float4(p, 0.0f, 1.0f);
    return o;
}
"#;

    // High-frequency 1-pixel checkerboard driven by SV_Position:
    //   R = (px & 1) ? 1.0 : 0.2
    //   G = (py & 1) ? 1.0 : 0.2
    //   B = ((px ^ py) & 1) ? 0.9 : 0.3
    // Under 1x1 shading, every adjacent pixel toggles R horizontally and G vertically.
    // Under 2x2 shading, each 2x2 coarse block runs PS once and broadcasts the same RGB
    // to all 4 pixels in that 2x2 block, while staying clearly non-black (R >= 51, G >= 51).
    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
};

float4 PS_Checker(PSIn inp) : SV_Target0 {
    uint px = uint(inp.pos.x);
    uint py = uint(inp.pos.y);
    float r = ((px & 1u) != 0u) ? 1.0f : 0.2f;
    float g = ((py & 1u) != 0u) ? 1.0f : 0.2f;
    float b = (((px ^ py) & 1u) != 0u) ? 0.9f : 0.3f;
    return float4(r, g, b, 1.0f);
}
"#;

    let (vs_spv, _vs_bind) = compile_hlsl_stage(
        "entry724_vrs_vs.hlsl",
        vs_hlsl,
        "VS_Full",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, _ps_bind) = compile_hlsl_stage(
        "entry724_vrs_ps.hlsl",
        ps_hlsl,
        "PS_Checker",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const W: u32 = 64;
    const H: u32 = 64;
    let row_pitch = (W * 4).next_multiple_of(256);
    let rb_bytes = u64::from(row_pitch) * u64::from(H);

    const RT_ID: u64 = 724_201;
    const RB_ID: u64 = 724_202;
    const PSO_ID: u64 = 724_203;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: RT_ID,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RB_ID,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: rb_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let pso = make_gfx_pso(
        PSO_ID,
        vs_spv,
        None,
        ps_spv,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    // Single render pass: draw left half at 1x1, then switch mid-pass to 2x2 for right half.
    let cmds = vec![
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
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Left half: 1x1 fine shading.
        D3d12ExecCommand::SetScissors(vec![[0, 0, (W / 2) as i32, H as i32]]),
        D3d12ExecCommand::SetShadingRate {
            width: 1,
            height: 1,
            combiners: [0, 0],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Mid-pass switch (same render pass): right half at 2x2 coarse shading.
        D3d12ExecCommand::SetScissors(vec![[(W / 2) as i32, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetShadingRate {
            width: 2,
            height: 2,
            combiners: [0, 0],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: Vec::new(),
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
            row_pitch,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[],
            &[(RB_ID, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute VRS mid-pass batch");
    let raw = find_rb(&out.readback_buffers, RB_ID);

    // Every pixel across both halves must be non-black (shaded by PS_Checker).
    for y in 0..H {
        for x in 0..W {
            let px = read_rgba8(raw, row_pitch as usize, x, y);
            assert!(
                px[0] >= 40 && px[1] >= 40 && px[3] == 255,
                "unshaded pixel at ({x}, {y}): {px:?}"
            );
        }
    }

    let count_horiz_diffs = |x_start: u32, x_end: u32| -> usize {
        let mut diffs = 0usize;
        for y in 0..H {
            for x in (x_start..x_end).step_by(2) {
                let p0 = read_rgba8(raw, row_pitch as usize, x, y);
                let p1 = read_rgba8(raw, row_pitch as usize, x + 1, y);
                if p0[0] != p1[0] {
                    diffs += 1;
                }
            }
        }
        diffs
    };
    let count_vert_diffs = |x_start: u32, x_end: u32| -> usize {
        let mut diffs = 0usize;
        for y in (0..H).step_by(2) {
            for x in x_start..x_end {
                let p0 = read_rgba8(raw, row_pitch as usize, x, y);
                let p1 = read_rgba8(raw, row_pitch as usize, x, y + 1);
                if p0[1] != p1[1] {
                    diffs += 1;
                }
            }
        }
        diffs
    };

    let left_h = count_horiz_diffs(0, W / 2);
    let left_v = count_vert_diffs(0, W / 2);
    let right_h = count_horiz_diffs(W / 2, W);
    let right_v = count_vert_diffs(W / 2, W);

    // Left half is always 1x1 fine shading: 16*64 = 1024 horiz pairs, 32*32 = 1024 vert pairs.
    assert_eq!(left_h, 1024, "left 1x1 half horizontal diffs");
    assert_eq!(left_v, 1024, "left 1x1 half vertical diffs");

    if caps.vrs_supported {
        // Right half is 2x2 coarse shading: every 2x2 block has 4 identical pixels.
        assert_eq!(
            right_h, 0,
            "right 2x2 half must have 0 intra-block horiz diffs"
        );
        assert_eq!(
            right_v, 0,
            "right 2x2 half must have 0 intra-block vert diffs"
        );
        let mut uniform_blocks = 0usize;
        for by in (0..H).step_by(2) {
            for bx in (W / 2..W).step_by(2) {
                let p00 = read_rgba8(raw, row_pitch as usize, bx, by);
                let p10 = read_rgba8(raw, row_pitch as usize, bx + 1, by);
                let p01 = read_rgba8(raw, row_pitch as usize, bx, by + 1);
                let p11 = read_rgba8(raw, row_pitch as usize, bx + 1, by + 1);
                assert_eq!(p00, p10, "2x2 block ({bx},{by}) top row mismatch");
                assert_eq!(p00, p01, "2x2 block ({bx},{by}) left col mismatch");
                assert_eq!(p00, p11, "2x2 block ({bx},{by}) diag mismatch");
                uniform_blocks += 1;
            }
        }
        assert_eq!(
            uniform_blocks, 512,
            "expected 16x32 = 512 uniform 2x2 blocks"
        );
        eprintln!(
            "[entry724 pass] vrs_mid_pass on {}: left_1x1=({left_h},{left_v}) right_2x2=({right_h},{right_v}) uniform_2x2_blocks={uniform_blocks}",
            caps.device_name
        );
    } else {
        // Adapter lacks VK_KHR_fragment_shading_rate: clean fallback renders 1x1 on both halves.
        assert_eq!(right_h, 1024, "VRS fallback right half horizontal diffs");
        assert_eq!(right_v, 1024, "VRS fallback right half vertical diffs");
        eprintln!(
            "[entry724 fallback] vrs_mid_pass on {}: VRS unsupported, verified clean 1x1 fallback left=({left_h},{left_v}) right=({right_h},{right_v})",
            caps.device_name
        );
    }

    cleanup_and_check_leaks(&mut exec, &[RT_ID, RB_ID], &[], "vrs_mid_pass");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Placed-Heap Resource Aliasing (Texture A <-> Texture B Roundtrip)
// ============================================================================

#[test]
fn entry724_placed_heap_aliasing_roundtrip_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("placed_aliasing") else {
        return;
    };

    let vs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
};

VSOut VS_Full(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2(-1.0f, -1.0f);
    if (vid == 1u) {
        p = float2(3.0f, -1.0f);
    } else if (vid == 2u) {
        p = float2(-1.0f, 3.0f);
    }
    o.pos = float4(p, 0.0f, 1.0f);
    return o;
}
"#;

    // Phase 1 (Texture A, 64x64 RGBA8): vertical split (left crimson, right teal).
    let ps_a1_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
};

float4 PS_A1(PSIn inp) : SV_Target0 {
    if (inp.pos.x < 32.0f) {
        return float4(220.0f / 255.0f, 40.0f / 255.0f, 60.0f / 255.0f, 1.0f);
    }
    return float4(30.0f / 255.0f, 190.0f / 255.0f, 170.0f / 255.0f, 1.0f);
}
"#;

    // Phase 2 (Texture B, 32x32 RGBA32F): horizontal split with HDR float values > 1.0.
    let ps_b_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
};

float4 PS_B(PSIn inp) : SV_Target0 {
    if (inp.pos.y < 16.0f) {
        return float4(2.5f, 0.75f, 1.25f, 1.0f);
    }
    return float4(0.5f, 3.25f, 0.25f, 1.0f);
}
"#;

    // Phase 3 (Texture A re-aliased, 64x64 RGBA8): horizontal split (top amber, bottom violet).
    let ps_a2_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
};

float4 PS_A2(PSIn inp) : SV_Target0 {
    if (inp.pos.y < 32.0f) {
        return float4(240.0f / 255.0f, 180.0f / 255.0f, 20.0f / 255.0f, 1.0f);
    }
    return float4(140.0f / 255.0f, 60.0f / 255.0f, 220.0f / 255.0f, 1.0f);
}
"#;

    let (vs_spv, _) = compile_hlsl_stage(
        "entry724_alias_vs.hlsl",
        vs_hlsl,
        "VS_Full",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_a1_spv, _) = compile_hlsl_stage(
        "entry724_alias_ps_a1.hlsl",
        ps_a1_hlsl,
        "PS_A1",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_b_spv, _) = compile_hlsl_stage(
        "entry724_alias_ps_b.hlsl",
        ps_b_hlsl,
        "PS_B",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_a2_spv, _) = compile_hlsl_stage(
        "entry724_alias_ps_a2.hlsl",
        ps_a2_hlsl,
        "PS_A2",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const WA: u32 = 64;
    const HA: u32 = 64;
    const WB: u32 = 32;
    const HB: u32 = 32;

    let pitch_a = (WA * 4).next_multiple_of(256);
    let bytes_a = u64::from(pitch_a) * u64::from(HA);
    let pitch_b = (WB * 16).next_multiple_of(256);
    let bytes_b = u64::from(pitch_b) * u64::from(HB);

    let tex_a_kind = D3d12ExecResourceKind::Texture2D {
        width: WA,
        height: HA,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: true,
    };
    let tex_b_kind = D3d12ExecResourceKind::Texture2D {
        width: WB,
        height: HB,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        is_depth: false,
        is_rtv: true,
    };

    let (sz_a, al_a) = exec
        .query_resource_allocation_info(&tex_a_kind)
        .expect("query Texture A allocation info");
    let (sz_b, al_b) = exec
        .query_resource_allocation_info(&tex_b_kind)
        .expect("query Texture B allocation info");
    let heap_size = align_up(sz_a.max(sz_b), al_a.max(al_b).max(65_536));

    const HEAP_ID: u64 = 724_300;
    const TEX_A: u64 = 724_301;
    const TEX_B: u64 = 724_302;
    const RB_A1: u64 = 724_303;
    const RB_B: u64 = 724_304;
    const RB_A2: u64 = 724_305;
    const PSO_A1: u64 = 724_310;
    const PSO_B: u64 = 724_311;
    const PSO_A2: u64 = 724_312;

    exec.create_heap(D3d12ExecHeapSpec {
        id: HEAP_ID,
        size_bytes: heap_size,
        host_visible: false,
    })
    .expect("create device-local aliasing heap");

    let resources = vec![
        D3d12ExecResourceSpec {
            id: TEX_A,
            kind: tex_a_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: TEX_B,
            kind: tex_b_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: RB_A1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: bytes_a,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RB_B,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: bytes_b,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RB_A2,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: bytes_a,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let psos = vec![
        make_gfx_pso(
            PSO_A1,
            vs_spv.clone(),
            None,
            ps_a1_spv,
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_gfx_pso(
            PSO_B,
            vs_spv.clone(),
            None,
            ps_b_spv,
            Vec::new(),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        ),
        make_gfx_pso(
            PSO_A2,
            vs_spv,
            None,
            ps_a2_spv,
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
    ];

    // Single batch exercising A -> AliasingBarrier(A->B) -> B -> AliasingBarrier(B->A) -> A.
    let cmds = vec![
        // Phase 1: Render and read back Texture A (64x64 RGBA8).
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_A,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_A, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, WA as f32, HA as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, WA as i32, HA as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_A1,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_A,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_A1,
            dst_offset: 0,
            row_pitch: pitch_a,
            width: WA,
            height: HA,
            src_tex_id: TEX_A,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Phase 2: Explicit AliasingBarrier(A -> B), then clear, render, and read back Texture B.
        D3d12ExecCommand::AliasingBarrier {
            before_id: TEX_A,
            after_id: TEX_B,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_B,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.125, 0.25, 0.5, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_B, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, WB as f32, HB as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, WB as i32, HB as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_B,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_B,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_B,
            dst_offset: 0,
            row_pitch: pitch_b,
            width: WB,
            height: HB,
            src_tex_id: TEX_B,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Phase 3: Explicit AliasingBarrier(B -> A), then clear, render new pattern, and read back A.
        D3d12ExecCommand::AliasingBarrier {
            before_id: TEX_B,
            after_id: TEX_A,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_A,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_A, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, WA as f32, HA as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, WA as i32, HA as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_A2,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_A,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_A2,
            dst_offset: 0,
            row_pitch: pitch_a,
            width: WA,
            height: HA,
            src_tex_id: TEX_A,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (RB_A1, bytes_a as usize),
                (RB_B, bytes_b as usize),
                (RB_A2, bytes_a as usize),
            ],
            &psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute placed-heap aliasing roundtrip batch");

    // Verify Phase 1 (Texture A: 64x64 RGBA8 vertical split).
    let raw_a1 = find_rb(&out.readback_buffers, RB_A1);
    for y in 0..HA {
        for x in 0..WA {
            let px = read_rgba8(raw_a1, pitch_a as usize, x, y);
            let expected = if x < WA / 2 {
                [220, 40, 60, 255]
            } else {
                [30, 190, 170, 255]
            };
            assert_eq!(px, expected, "Phase 1 Texture A mismatch at ({x}, {y})");
        }
    }

    // Verify Phase 2 (Texture B: 32x32 RGBA32F horizontal split).
    let raw_b = find_rb(&out.readback_buffers, RB_B);
    for y in 0..HB {
        for x in 0..WB {
            let px = read_rgba32f(raw_b, pitch_b as usize, x, y);
            let expected = if y < HB / 2 {
                [2.5f32, 0.75, 1.25, 1.0]
            } else {
                [0.5f32, 3.25, 0.25, 1.0]
            };
            for c in 0..4 {
                assert!(
                    (px[c] - expected[c]).abs() < 1e-5,
                    "Phase 2 Texture B mismatch at ({x}, {y}) ch={c}: got={px:?} expected={expected:?}"
                );
            }
        }
    }

    // Verify Phase 3 (Texture A re-aliased: 64x64 RGBA8 horizontal split).
    let raw_a2 = find_rb(&out.readback_buffers, RB_A2);
    for y in 0..HA {
        for x in 0..WA {
            let px = read_rgba8(raw_a2, pitch_a as usize, x, y);
            let expected = if y < HA / 2 {
                [240, 180, 20, 255]
            } else {
                [140, 60, 220, 255]
            };
            assert_eq!(px, expected, "Phase 3 Texture A mismatch at ({x}, {y})");
        }
    }

    eprintln!(
        "[entry724 pass] placed_aliasing on {}: heap_size={heap_size} phase1_A=4096/4096 phase2_B=1024/1024 phase3_A=4096/4096",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[TEX_A, TEX_B, RB_A1, RB_B, RB_A2],
        &[HEAP_ID],
        "placed_aliasing",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
