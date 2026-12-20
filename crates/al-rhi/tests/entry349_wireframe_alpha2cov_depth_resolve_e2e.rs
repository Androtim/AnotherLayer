//! Entry #349: Live Vulkan GPU E2E verification for:
//! 1. Wireframe fill mode (`D3D12_FILL_MODE_WIREFRAME` -> `VK_POLYGON_MODE_LINE`, gated by
//!    `fillModeNonSolid`) vs solid fill (`D3D12_FILL_MODE_SOLID` -> `VK_POLYGON_MODE_FILL`),
//!    verifying exact hollow interior vs filled interior pixels on GPU.
//! 2. Two-sided `SV_IsFrontFace` + `nointerpolation` flat shading + separate front vs back face
//!    depth-stencil operations (`KEEP`, `REPLACE`, `INCR_SAT`, `DECR_SAT`) on overlapping CCW and
//!    CW triangles, asserting exact per-face colors and stencil-masked output on GPU.
//! 3. MSAA 4x `AlphaToCoverageEnable` + per-sample `sampleRateShading` feature enablement +
//!    color & depth resolve (`VK_KHR_depth_stencil_resolve` / `ResolveSubresourceRegion` with
//!    `MIN`, `MAX`, `AVERAGE`, and `SAMPLE_ZERO` modes) + subresource `DiscardResource` isolation
//!    (and partial-subresource `EnhancedBarriers` layout preservation) leaving live adjacent slice 1
//!    untouched.
//!
//! All live GPU tests skip gracefully on headless CI runners lacking a Vulkan adapter or the
//! required physical device feature.

use al_rhi::d3d12_vk_exec::{
    d3d12_resolve_mode_to_vk, D3d12ExecCommand, D3d12ExecEnhancedBarrier,
    D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoExt, D3d12ExecGraphicsPsoSpec,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolveMode, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, VK_RESOLVE_MODE_AVERAGE_BIT,
    VK_RESOLVE_MODE_MAX_BIT, VK_RESOLVE_MODE_MIN_BIT, VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
};
use al_rhi::enhanced_barriers::{
    D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_RENDER_TARGET,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_SYNC_COPY,
    D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::{compile_dxbc_to_spirv, compile_hlsl_to_dxbc, HlslCompileOptions, WaveTarget};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;

const D3D12_FILL_MODE_WIREFRAME: u32 = 2;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;
const D3D12_STENCIL_OP_INCR_SAT: u32 = 4;
const D3D12_STENCIL_OP_DECR_SAT: u32 = 5;

const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry349_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn default_gfx_pso(id: u64, vs_spirv: Vec<u32>, ps_spirv: Vec<u32>) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings: Vec::new(),
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: true,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_COMPARISON_FUNC_LESS,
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
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
        dsv_format: 0,
    }
}

fn compile_hlsl_pair(label: &str, vs_hlsl: &str, ps_hlsl: &str) -> (Vec<u32>, Vec<u32>) {
    let vs_dxbc = compile_hlsl_to_dxbc(
        vs_hlsl,
        &HlslCompileOptions {
            source_name: &format!("{label}_vs.hlsl"),
            entry_point: "main",
            target: "vs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile vs hlsl");
    let ps_dxbc = compile_hlsl_to_dxbc(
        ps_hlsl,
        &HlslCompileOptions {
            source_name: &format!("{label}_ps.hlsl"),
            entry_point: "main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile ps hlsl");
    let (vs, _) = compile_dxbc_to_spirv(
        &vs_dxbc,
        &format!("{label}_vs"),
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("vs dxbc->spirv");
    let (ps, _) = compile_dxbc_to_spirv(
        &ps_dxbc,
        &format!("{label}_ps"),
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("ps dxbc->spirv");
    (vs.spirv.words, ps.spirv.words)
}

fn rtv_spec(
    id: u64,
    width: u32,
    height: u32,
    sample_count: u32,
    layers: u32,
) -> D3d12ExecResourceSpec {
    let kind = if layers > 1 {
        D3d12ExecResourceKind::Texture {
            dimension: 3, // TEX2D
            width,
            height,
            depth_or_array_size: layers,
            mip_levels: 1,
            sample_count,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            is_depth: false,
            is_rtv: true,
        }
    } else if sample_count > 1 {
        D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            sample_count,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            is_depth: false,
            is_rtv: true,
        }
    } else {
        D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            is_depth: false,
            is_rtv: true,
        }
    };
    D3d12ExecResourceSpec {
        id,
        kind,
        placed_heap: None,
    }
}

fn dsv_spec(
    id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    sample_count: u32,
) -> D3d12ExecResourceSpec {
    let kind = if sample_count > 1 {
        D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            sample_count,
            dxgi_format,
            is_depth: true,
            is_rtv: false,
        }
    } else {
        D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: true,
            is_rtv: false,
        }
    };
    D3d12ExecResourceSpec {
        id,
        kind,
        placed_heap: None,
    }
}

fn readback_buf_spec(id: u64, size_bytes: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: size_bytes as u64,
            is_upload: false,
            is_readback: true,
        },
        placed_heap: None,
    }
}

fn read_rgba(bytes: &[u8], row_pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * row_pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_f32(bytes: &[u8], row_pitch: usize, x: usize, y: usize) -> f32 {
    let off = y * row_pitch + x * 4;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn full_rtv(id: u64, slice: u32) -> D3d12ExecRenderTarget {
    D3d12ExecRenderTarget {
        resource_id: id,
        mip_slice: 0,
        first_array_slice: slice,
        array_size: 1,
    }
}

fn try_create_executor(label: &str) -> Option<(VulkanDevice, D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware_wsi(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry349::{label}] SKIP: no Vulkan adapter ({e})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry349::{label}] adapter='{}' fillModeNonSolid={} sampleRateShading={} dsResolveModes=0x{:x} stencilResolveModes=0x{:x} indepNone={} indep={}",
        info.device_name,
        vk_dev.supports_fill_mode_non_solid(),
        vk_dev.supports_sample_rate_shading(),
        vk_dev.supported_depth_resolve_modes(),
        vk_dev.supported_stencil_resolve_modes(),
        vk_dev.supports_depth_stencil_independent_resolve_none(),
        vk_dev.supports_depth_stencil_independent_resolve(),
    );
    let probe = VulkanDevice::new_best_hardware_wsi(None).ok()?;
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir).expect("create executor");
    Some((probe, exec, cache_dir))
}

#[test]
fn wireframe_fill_mode_vs_solid_fill_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((probe, mut exec, cache_dir)) = try_create_executor("wireframe") else {
        return;
    };
    if !probe.supports_fill_mode_non_solid() {
        eprintln!("[entry349::wireframe] SKIP: fillModeNonSolid unsupported");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = 256;
    const BUF_BYTES: u32 = ROW_PITCH * H;

    // Centered quad spanning x in [12, 52], y in [12, 52] via NDC [-0.625, 0.625].
    let vs = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p[6] = {
        float2(-0.625, -0.625),
        float2( 0.625, -0.625),
        float2( 0.625,  0.625),
        float2(-0.625, -0.625),
        float2( 0.625,  0.625),
        float2(-0.625,  0.625),
    };
    return float4(p[vid], 0.5, 1.0);
}
"#;
    let ps_green = "float4 main() : SV_Target { return float4(0.0, 1.0, 0.0, 1.0); }";
    let ps_red = "float4 main() : SV_Target { return float4(1.0, 0.0, 0.0, 1.0); }";

    let (vs_spv, ps_green_spv) = compile_hlsl_pair("e349_solid", vs, ps_green);
    let (_, ps_red_spv) = compile_hlsl_pair("e349_wire", vs, ps_red);

    let mut solid_pso = default_gfx_pso(101, vs_spv.clone(), ps_green_spv);
    solid_pso.fill_mode = D3D12_FILL_MODE_SOLID;
    let mut wire_pso = default_gfx_pso(102, vs_spv, ps_red_spv);
    wire_pso.fill_mode = D3D12_FILL_MODE_WIREFRAME;

    let gfx_psos = vec![solid_pso, wire_pso];
    let resources = vec![
        rtv_spec(1001, W, H, 1, 1),
        rtv_spec(1002, W, H, 1, 1),
        readback_buf_spec(1003, BUF_BYTES),
        readback_buf_spec(1004, BUF_BYTES),
    ];
    let readbacks = vec![(1003, BUF_BYTES as usize), (1004, BUF_BYTES as usize)];

    let cmds = vec![
        // Solid fill pass -> green on rt 1001
        D3d12ExecCommand::ClearRtv {
            resource_id: 1001,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(1001, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 101,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Wireframe fill pass -> red on rt 1002
        D3d12ExecCommand::ClearRtv {
            resource_id: 1002,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(1002, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 102,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 1003,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 1001,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 1004,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 1002,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &readbacks,
            &gfx_psos,
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("execute wireframe batch");
    let map: BTreeMap<u64, &[u8]> = batch
        .readback_buffers
        .iter()
        .map(|(id, bytes)| (*id, bytes.as_slice()))
        .collect();
    let solid = map[&1003];
    let wire = map[&1004];

    let mut solid_green = 0usize;
    let mut wire_red = 0usize;
    for y in 0..H as usize {
        for x in 0..W as usize {
            let sp = read_rgba(solid, ROW_PITCH as usize, x, y);
            if sp == [0, 255, 0, 255] {
                solid_green += 1;
            }
            let wp = read_rgba(wire, ROW_PITCH as usize, x, y);
            if wp == [255, 0, 0, 255] {
                wire_red += 1;
            }
        }
    }

    // Solid interior is filled green; corners are untouched black.
    assert_eq!(
        read_rgba(solid, ROW_PITCH as usize, 32, 32),
        [0, 255, 0, 255]
    );
    assert_eq!(
        read_rgba(solid, ROW_PITCH as usize, 22, 36),
        [0, 255, 0, 255]
    );
    assert_eq!(
        read_rgba(solid, ROW_PITCH as usize, 42, 26),
        [0, 255, 0, 255]
    );
    assert_eq!(read_rgba(solid, ROW_PITCH as usize, 2, 2), [0, 0, 0, 255]);

    // Wireframe interior away from edges and diagonal MUST be hollow background black.
    assert_eq!(
        read_rgba(wire, ROW_PITCH as usize, 22, 36),
        [0, 0, 0, 255],
        "wireframe lower triangle interior must be hollow"
    );
    assert_eq!(
        read_rgba(wire, ROW_PITCH as usize, 42, 26),
        [0, 0, 0, 255],
        "wireframe upper triangle interior must be hollow"
    );
    assert_eq!(read_rgba(wire, ROW_PITCH as usize, 2, 2), [0, 0, 0, 255]);

    // Wireframe edges (top y~12, bottom y~51, left x~12, right x~51, diagonal) MUST have red lines.
    let top_edge_hit =
        (10..=14).any(|y| read_rgba(wire, ROW_PITCH as usize, 32, y) == [255, 0, 0, 255]);
    let bot_edge_hit =
        (49..=53).any(|y| read_rgba(wire, ROW_PITCH as usize, 32, y) == [255, 0, 0, 255]);
    let left_edge_hit =
        (10..=14).any(|x| read_rgba(wire, ROW_PITCH as usize, x, 32) == [255, 0, 0, 255]);
    let right_edge_hit =
        (49..=53).any(|x| read_rgba(wire, ROW_PITCH as usize, x, 32) == [255, 0, 0, 255]);
    let diag_hit =
        (30..=34).any(|x| read_rgba(wire, ROW_PITCH as usize, x, 32) == [255, 0, 0, 255]);
    assert!(top_edge_hit, "missing wireframe top edge");
    assert!(bot_edge_hit, "missing wireframe bottom edge");
    assert!(left_edge_hit, "missing wireframe left edge");
    assert!(right_edge_hit, "missing wireframe right edge");
    assert!(diag_hit, "missing wireframe shared diagonal edge");

    assert!(
        solid_green >= 1400,
        "unexpected solid pixel count {solid_green}"
    );
    assert!(
        wire_red >= 120 && wire_red * 3 < solid_green,
        "wireframe must have thin edges ({wire_red}) vs solid fill ({solid_green})"
    );
    eprintln!("[entry349::wireframe] PASS: solid_green={solid_green} wire_red={wire_red}");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn two_sided_front_face_nointerpolation_and_stencil_ops_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((_probe, mut exec, cache_dir)) = try_create_executor("frontface_stencil") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = 256;
    const BUF_BYTES: u32 = ROW_PITCH * H;

    // Two overlapping large triangles:
    // - Triangle 0 (vid 0..3): CCW (front-facing), covers left + center (x in [-0.95, 0.35], y in [-0.9, 0.9]).
    //   Provoking vertex 0 carries flat_tag = 0.4; vertices 1 and 2 carry 0.9 (must NOT interpolate!).
    // - Triangle 1 (vid 3..6): CW (back-facing), covers center + right (x in [-0.35, 0.95], y in [-0.9, 0.9]).
    //   Provoking vertex 3 carries flat_tag = 0.8; vertices 4 and 5 carry 0.1 (must NOT interpolate!).
    let vs = r#"
struct VsOut {
    float4 pos : SV_Position;
    nointerpolation float flat_tag : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    float2 p[6] = {
        // CCW front-facing triangle covering left & center
        float2(-0.95, -0.95),
        float2( 0.45, -0.95),
        float2(-0.95,  2.20),
        // CW back-facing triangle covering center & right
        float2( 0.95, -0.95),
        float2(-0.45, -0.95),
        float2( 0.95,  2.20),
    };
    float tags[6] = { 0.4, 0.95, 0.95, 0.8, 0.05, 0.05 };
    VsOut o;
    o.pos = float4(p[vid], 0.5, 1.0);
    o.flat_tag = tags[vid];
    return o;
}
"#;
    // Actually use symmetric tall triangles covering full y in [-1, 1] at x bands:
    // Simplify with full-height quads/rects for each side!
    // Wait: let's emit 2 CCW triangles (left rect) + 2 CW triangles (right rect) with identical flat_tag
    // per triangle, so we have clean vertical strips:
    //   Left  only: x in [4, 20]  (CCW only)
    //   Overlap:    x in [24, 40] (CCW then CW)
    //   Right only: x in [44, 60] (CW only)
    let vs_clean = r#"
struct VsOut {
    float4 pos : SV_Position;
    nointerpolation float flat_tag : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    float2 p[12] = {
        // Left rect x in [-0.9, 0.25], y in [-0.9, 0.9] - CCW (front-facing)
        float2(-0.90, -0.90), float2( 0.25, -0.90), float2( 0.25,  0.90),
        float2(-0.90, -0.90), float2( 0.25,  0.90), float2(-0.90,  0.90),
        // Right rect x in [-0.25, 0.9], y in [-0.9, 0.9] - CW (back-facing)
        float2(-0.25, -0.90), float2(-0.25,  0.90), float2( 0.90,  0.90),
        float2(-0.25, -0.90), float2( 0.90,  0.90), float2( 0.90, -0.90),
    };
    float tags[12] = {
        0.4, 0.95, 0.95,
        0.4, 0.95, 0.95,
        0.8, 0.05, 0.05,
        0.8, 0.05, 0.05,
    };
    VsOut o;
    o.pos = float4(p[vid], 0.5, 1.0);
    o.flat_tag = tags[vid];
    return o;
}
"#;
    let vs_probe = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    return float4(p[vid], 0.5, 1.0);
}
"#;
    let ps_yellow = "float4 main() : SV_Target { return float4(1.0, 1.0, 0.0, 1.0); }";
    let ps_cyan = "float4 main() : SV_Target { return float4(0.0, 1.0, 1.0, 1.0); }";
    let ps_white = "float4 main() : SV_Target { return float4(1.0, 1.0, 1.0, 1.0); }";

    let _ = vs;
    let (vs_face_spv, _) = compile_hlsl_pair("e349_face", vs_clean, ps_yellow);
    let ps_face_spv = build_frontface_flat_ps_spv();
    let (vs_probe_spv, ps_yellow_spv) = compile_hlsl_pair("e349_probe_y", vs_probe, ps_yellow);
    let (_, ps_cyan_spv) = compile_hlsl_pair("e349_probe_c", vs_probe, ps_cyan);
    let (_, ps_white_spv) = compile_hlsl_pair("e349_probe_w", vs_probe, ps_white);

    // PSO 201: Two-sided color + separate front/back stencil ops:
    //   front (CCW): ALWAYS -> INCR_SAT (initial 1 -> 2)
    //   back  (CW):  ALWAYS -> DECR_SAT (left overlap 2 -> 1, right only 1 -> 0)
    let mut face_pso = default_gfx_pso(201, vs_face_spv, ps_face_spv);
    face_pso.front_ccw = true;
    face_pso.stencil_enable = true;
    face_pso.dsv_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    face_pso.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_INCR_SAT,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    face_pso.back_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_DECR_SAT,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };

    // PSO 202: stencil == 2 -> yellow (KEEP) -> lights up CCW-only left strip.
    let mut probe_eq2 = default_gfx_pso(202, vs_probe_spv.clone(), ps_yellow_spv);
    probe_eq2.stencil_enable = true;
    probe_eq2.dsv_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    probe_eq2.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    probe_eq2.back_stencil = probe_eq2.front_stencil;

    // PSO 203: stencil == 0 -> cyan AND REPLACE stencil with 7 -> lights up CW-only right strip.
    // Note: pass_op = REPLACE writes the current StencilRef (0), so we verify 0->0 first with cyan,
    // and use a separate non-zero ref=7 test on a second pass using stencil == 1? Actually
    // D3D12_STENCIL_OP_REPLACE writes stencil_ref itself, so for EQUAL with ref=7 to differ from 0,
    // use back/front stencil with INCR_SAT or test REPLACE on ALWAYS!
    // Let's test REPLACE cleanly with a scissor-bounded ALWAYS->REPLACE(ref=7) on the top strip
    // (y in [8, 20]), leaving bottom strip (y in [24, 56]) untouched for pure color+stencil asserts!
    let mut probe_eq0 = default_gfx_pso(203, vs_probe_spv.clone(), ps_cyan_spv);
    probe_eq0.stencil_enable = true;
    probe_eq0.dsv_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    probe_eq0.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    probe_eq0.back_stencil = probe_eq0.front_stencil;

    let mut replace_pso = default_gfx_pso(204, vs_probe_spv.clone(), ps_white_spv.clone());
    replace_pso.stencil_enable = true;
    replace_pso.dsv_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    replace_pso.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_REPLACE,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    replace_pso.back_stencil = replace_pso.front_stencil;
    replace_pso.write_mask = [0; 8]; // stencil-only write

    let mut probe_eq7 = default_gfx_pso(205, vs_probe_spv, ps_white_spv);
    probe_eq7.stencil_enable = true;
    probe_eq7.dsv_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    probe_eq7.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    probe_eq7.back_stencil = probe_eq7.front_stencil;

    let gfx_psos = vec![face_pso, probe_eq2, probe_eq0, replace_pso, probe_eq7];
    let resources = vec![
        rtv_spec(2001, W, H, 1, 1), // direct SV_IsFrontFace + nointerpolation output
        rtv_spec(2002, W, H, 1, 1), // stencil-masked probe output
        dsv_spec(2003, W, H, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 1),
        readback_buf_spec(2004, BUF_BYTES),
        readback_buf_spec(2005, BUF_BYTES),
    ];
    let readbacks = vec![(2004, BUF_BYTES as usize), (2005, BUF_BYTES as usize)];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 2001,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 2002,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 2003,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3, // depth + stencil
            depth: 1.0,
            stencil: 1,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        // Draw overlapping CCW (left+center) then CW (center+right) into rt 2001 + dsv 2003
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(2001, 0)],
            dsv: Some(full_rtv(2003, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 201,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Now stencil on dsv 2003 is:
        //   left  strip (x~12): 2 (1 -> INCR_SAT -> 2)
        //   center strip(x~32): 1 (1 -> INCR_SAT -> 2 -> DECR_SAT -> 1)
        //   right strip (x~52): 0 (1 -> DECR_SAT -> 0)
        // Test REPLACE on top band [0, 0, 64, 16]: write stencil=7 unconditionally.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(2002, 0)],
            dsv: Some(full_rtv(2003, 0)),
        },
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, 16]]),
        D3d12ExecCommand::SetStencilRef(7),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 204,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Probe fullscreen against rt 2002:
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        // stencil == 2 -> yellow (left strip, y >= 16)
        D3d12ExecCommand::SetStencilRef(2),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 202,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // stencil == 0 -> cyan (right strip, y >= 16)
        D3d12ExecCommand::SetStencilRef(0),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 203,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // stencil == 7 -> white (top band, y < 16)
        D3d12ExecCommand::SetStencilRef(7),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 205,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 2004,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 2001,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 2005,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 2002,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &readbacks,
            &gfx_psos,
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("execute frontface stencil batch");
    let map: BTreeMap<u64, &[u8]> = batch
        .readback_buffers
        .iter()
        .map(|(id, bytes)| (*id, bytes.as_slice()))
        .collect();
    let face = map[&2004];
    let probe = map[&2005];

    // Direct per-face color + nointerpolation flat shading check (y = 32):
    //   left (x = 12): CCW front-facing -> (0, 255, round(0.4*255)=102, 255)
    //   center (x = 32): CW back-facing overdrew CCW -> (255, 0, round(0.8*255)=204, 255)
    //   right (x = 52): CW back-facing -> (255, 0, round(0.8*255)=204, 255)
    let left_face = read_rgba(face, ROW_PITCH as usize, 12, 32);
    let center_face = read_rgba(face, ROW_PITCH as usize, 32, 32);
    let right_face = read_rgba(face, ROW_PITCH as usize, 52, 32);
    assert_eq!(
        left_face[0], 0,
        "left must be front-facing green, got {left_face:?}"
    );
    assert_eq!(
        left_face[1], 255,
        "left must be front-facing green, got {left_face:?}"
    );
    assert!(
        (left_face[2] as i32 - 102).abs() <= 2,
        "left flat_tag must be provoking 0.4 (~102), not interpolated, got {left_face:?}"
    );
    assert_eq!(
        center_face[0], 255,
        "center must be back-facing red, got {center_face:?}"
    );
    assert_eq!(
        center_face[1], 0,
        "center must be back-facing red, got {center_face:?}"
    );
    assert!(
        (center_face[2] as i32 - 204).abs() <= 2,
        "center flat_tag must be provoking 0.8 (~204), not interpolated, got {center_face:?}"
    );
    assert_eq!(
        right_face[0], 255,
        "right must be back-facing red, got {right_face:?}"
    );
    assert_eq!(
        right_face[1], 0,
        "right must be back-facing red, got {right_face:?}"
    );
    assert!(
        (right_face[2] as i32 - 204).abs() <= 2,
        "right flat_tag must be provoking 0.8 (~204), not interpolated, got {right_face:?}"
    );

    // Check stencil-masked probe output:
    assert_eq!(
        read_rgba(probe, ROW_PITCH as usize, 12, 32),
        [255, 255, 0, 255],
        "CCW-only left strip must have stencil==2 (INCR_SAT from 1) -> yellow"
    );
    assert_eq!(
        read_rgba(probe, ROW_PITCH as usize, 32, 32),
        [0, 0, 0, 255],
        "overlap center must have stencil==1 (1->INCR_SAT->2->DECR_SAT->1) -> unmasked black"
    );
    assert_eq!(
        read_rgba(probe, ROW_PITCH as usize, 52, 32),
        [0, 255, 255, 255],
        "CW-only right strip must have stencil==0 (DECR_SAT from 1) -> cyan"
    );
    assert_eq!(
        read_rgba(probe, ROW_PITCH as usize, 32, 8),
        [255, 255, 255, 255],
        "scissor top band must have stencil==7 (REPLACE) -> white"
    );
    eprintln!(
        "[entry349::frontface_stencil] PASS: left={left_face:?} center={center_face:?} right={right_face:?}"
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

/// Builds a SPIR-V 1.4 fragment shader with `Flat` (`nointerpolation`) `Location 0` float input
/// and `BuiltIn FrontFacing` (`SV_IsFrontFace`):
/// - front-facing: `(0.0, 1.0, flat_tag, 1.0)`
/// - back-facing:  `(1.0, 0.0, flat_tag, 1.0)`
///
/// (SM5 `dxbc.rs` in `al-shader` does not yet lower `SV_IsFrontFace`; this tests live GPU
/// `BuiltIn FrontFacing` + `Flat` + separate front/back stencil ops directly in `al-rhi`.)
fn build_frontface_flat_ps_spv() -> Vec<u32> {
    struct Spv {
        words: Vec<u32>,
        next_id: u32,
    }
    impl Spv {
        fn new() -> Self {
            Self {
                words: vec![0x0723_0203, 0x0001_0400, 0, 0, 0],
                next_id: 1,
            }
        }
        fn id(&mut self) -> u32 {
            let v = self.next_id;
            self.next_id += 1;
            v
        }
        fn emit(&mut self, op: u16, ops: &[u32]) {
            self.words
                .push((((ops.len() + 1) as u32) << 16) | u32::from(op));
            self.words.extend_from_slice(ops);
        }
        fn emit_entry(&mut self, model: u32, func: u32, name: &str, iface: &[u32]) {
            let mut ops = vec![model, func];
            let b = name.as_bytes();
            let nw = (b.len() + 4) / 4;
            for w in 0..nw {
                let mut val = 0u32;
                for i in 0..4 {
                    if let Some(&ch) = b.get(w * 4 + i) {
                        val |= u32::from(ch) << (i * 8);
                    }
                }
                ops.push(val);
            }
            ops.extend_from_slice(iface);
            self.emit(15, &ops); // OpEntryPoint
        }
        fn finish(mut self) -> Vec<u32> {
            self.words[3] = self.next_id;
            self.words
        }
    }

    let mut s = Spv::new();
    s.emit(17, &[1]); // OpCapability Shader
    s.emit(14, &[0, 1]); // OpMemoryModel Logical GLSL450

    let main_fn = s.id();
    let in_tag = s.id();
    let in_front = s.id();
    let out_col = s.id();
    s.emit_entry(4, main_fn, "main", &[in_tag, in_front, out_col]);
    s.emit(16, &[main_fn, 7]); // OriginUpperLeft

    s.emit(71, &[in_tag, 30, 1]); // Location 1 (matches DXBC o1 register)
    s.emit(71, &[in_tag, 14]); // Flat (nointerpolation)
    s.emit(71, &[in_front, 11, 17]); // BuiltIn FrontFacing
    s.emit(71, &[out_col, 30, 0]); // Location 0

    let t_void = s.id();
    let t_bool = s.id();
    let t_f32 = s.id();
    let t_v4 = s.id();
    let t_fn = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_in_bool = s.id();
    let t_ptr_out_v4 = s.id();

    s.emit(19, &[t_void]);
    s.emit(20, &[t_bool]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4]); // Input vec4 (matches DXBC o1.xyzw register)
    s.emit(32, &[t_ptr_in_bool, 1, t_bool]); // Input bool
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]); // Output vec4

    let c0 = s.id();
    let c1 = s.id();
    s.emit(43, &[t_f32, c0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, c1, 1.0f32.to_bits()]);

    s.emit(59, &[t_ptr_in_v4, in_tag, 1]);
    s.emit(59, &[t_ptr_in_bool, in_front, 1]);
    s.emit(59, &[t_ptr_out_v4, out_col, 3]);

    let lbl = s.id();
    let tag_vec = s.id();
    let tag_val = s.id();
    let front_val = s.id();
    let r = s.id();
    let g = s.id();
    let out_v = s.id();

    s.emit(54, &[t_void, main_fn, 0, t_fn]);
    s.emit(248, &[lbl]);
    s.emit(61, &[t_v4, tag_vec, in_tag]);
    s.emit(81, &[t_f32, tag_val, tag_vec, 0]); // OpCompositeExtract .x
    s.emit(61, &[t_bool, front_val, in_front]);
    s.emit(169, &[t_f32, r, front_val, c0, c1]); // OpSelect: front ? 0 : 1
    s.emit(169, &[t_f32, g, front_val, c1, c0]); // OpSelect: front ? 1 : 0
    s.emit(80, &[t_v4, out_v, r, g, tag_val, c1]); // OpCompositeConstruct
    s.emit(62, &[out_col, out_v]);
    s.emit(253, &[]); // OpReturn
    s.emit(56, &[]); // OpFunctionEnd
    s.finish()
}

#[test]
fn msaa4x_alpha_to_coverage_depth_resolve_and_discard_isolation_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((probe, mut exec, cache_dir)) = try_create_executor("msaa_a2c_ds_discard") else {
        return;
    };

    // Sanity-check Vulkan depth resolve mode mapping table against live adapter capabilities.
    let ds_modes = probe.supported_depth_resolve_modes();
    assert_ne!(
        ds_modes & VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
        0,
        "Vulkan 1.2+ adapters must advertise VK_RESOLVE_MODE_SAMPLE_ZERO_BIT for depth resolve"
    );
    assert_eq!(
        d3d12_resolve_mode_to_vk(D3d12ExecResolveMode::SampleZero, ds_modes),
        VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
    );

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = 256;
    const BUF_BYTES: u32 = ROW_PITCH * H;

    let vs_quad = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    return float4(p[vid], 0.25, 1.0);
}
"#;
    // Output RGB=(1,1,1) with alpha chosen by pixel X band:
    //   x < 20  -> alpha 0.0 (0/4 coverage)
    //   x 20..44 -> alpha 0.5 (partial coverage, ~2/4 samples)
    //   x >= 44 -> alpha 1.0 (4/4 coverage)
    let ps_a2c = r#"
float4 main(float4 pos : SV_Position) : SV_Target {
    float a = (pos.x < 20.0) ? 0.0 : ((pos.x < 44.0) ? 0.5 : 1.0);
    return float4(1.0, 1.0, 1.0, a);
}
"#;
    let ps_depth_half = "float4 main() : SV_Target { return float4(1.0, 1.0, 1.0, 0.5); }";
    let ps_red = "float4 main() : SV_Target { return float4(1.0, 0.0, 0.0, 1.0); }";
    let ps_green = "float4 main() : SV_Target { return float4(0.0, 1.0, 0.0, 1.0); }";
    let ps_blue = "float4 main() : SV_Target { return float4(0.0, 0.0, 1.0, 1.0); }";
    let ps_yellow = "float4 main() : SV_Target { return float4(1.0, 1.0, 0.0, 1.0); }";

    let (vs_spv, ps_a2c_spv) = compile_hlsl_pair("e349_a2c", vs_quad, ps_a2c);
    let (_, ps_dh_spv) = compile_hlsl_pair("e349_dh", vs_quad, ps_depth_half);
    let (_, ps_red_spv) = compile_hlsl_pair("e349_r", vs_quad, ps_red);
    let (_, ps_green_spv) = compile_hlsl_pair("e349_g", vs_quad, ps_green);
    let (_, ps_blue_spv) = compile_hlsl_pair("e349_b", vs_quad, ps_blue);
    let (_, ps_yellow_spv) = compile_hlsl_pair("e349_y", vs_quad, ps_yellow);

    // PSO 301: 4x MSAA AlphaToCoverageEnable (pixel-rate A2C matches D3D12 default and avoids
    // Mesa llvmpipe's sampleShadingEnable+alphaToCoverage quirk).
    let mut a2c_pso = default_gfx_pso(301, vs_spv.clone(), ps_a2c_spv).with_alpha_to_coverage(true);
    a2c_pso.sample_count = 4;

    // PSO 307: 4x MSAA per-sample shading PSO (validates live sampleRateShading feature enablement).
    let mut srs_pso = default_gfx_pso(307, vs_spv.clone(), ps_blue_spv.clone());
    srs_pso.sample_count = 4;
    exec.set_graphics_pso_ext(
        307,
        D3d12ExecGraphicsPsoExt::default()
            .with_sample_shading(probe.supports_sample_rate_shading(), 1.0),
    );

    // PSO 302: 4x MSAA AlphaToCoverageEnable writing depth=0.25 to ~half the MSAA samples over 0.8 clear.
    let mut ds_half_pso =
        default_gfx_pso(302, vs_spv.clone(), ps_dh_spv).with_alpha_to_coverage(true);
    ds_half_pso.sample_count = 4;
    ds_half_pso.depth_enable = true;
    ds_half_pso.depth_write = true;
    ds_half_pso.depth_func = D3D12_COMPARISON_FUNC_LESS;
    ds_half_pso.dsv_format = DXGI_FORMAT_D32_FLOAT;

    // 1x solid color PSOs for DiscardResource slice isolation.
    let gfx_psos = vec![
        a2c_pso,
        ds_half_pso,
        default_gfx_pso(303, vs_spv.clone(), ps_red_spv),
        default_gfx_pso(304, vs_spv.clone(), ps_green_spv),
        default_gfx_pso(305, vs_spv.clone(), ps_blue_spv),
        default_gfx_pso(306, vs_spv, ps_yellow_spv),
        srs_pso,
    ];

    let resources = vec![
        // 3a: MSAA 4x color + 1x resolve target
        rtv_spec(3001, W, H, 4, 1),
        rtv_spec(3002, W, H, 1, 1),
        readback_buf_spec(3003, BUF_BYTES),
        // 3b: MSAA 4x D32_FLOAT + 1x D32_FLOAT resolve targets for each mode
        dsv_spec(3010, W, H, DXGI_FORMAT_D32_FLOAT, 4),
        dsv_spec(3011, W, H, DXGI_FORMAT_D32_FLOAT, 1), // SAMPLE_ZERO
        dsv_spec(3012, W, H, DXGI_FORMAT_D32_FLOAT, 1), // MIN
        dsv_spec(3013, W, H, DXGI_FORMAT_D32_FLOAT, 1), // MAX
        dsv_spec(3014, W, H, DXGI_FORMAT_D32_FLOAT, 1), // AVERAGE
        readback_buf_spec(3021, BUF_BYTES),
        readback_buf_spec(3022, BUF_BYTES),
        readback_buf_spec(3023, BUF_BYTES),
        readback_buf_spec(3024, BUF_BYTES),
        // 3c: 2-slice RGBA8 array textures for DiscardResource isolation (rendered + pending clear)
        rtv_spec(3030, 32, 32, 1, 2),
        readback_buf_spec(3031, 256 * 32),
        readback_buf_spec(3032, 256 * 32),
        rtv_spec(3040, 32, 32, 1, 2),
        readback_buf_spec(3041, 256 * 32),
        readback_buf_spec(3042, 256 * 32),
    ];

    let mut cmds = vec![
        // --- 3a: MSAA 4x AlphaToCoverage + Color Resolve ---
        D3d12ExecCommand::ClearRtv {
            resource_id: 3001,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(3001, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 301,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: 3002,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 3001,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 3003,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 3002,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Verify per-sample shading 4x MSAA pipeline compiles and executes cleanly.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(3001, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 307,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // --- 3b: MSAA 4x Depth Resolve (SAMPLE_ZERO / MIN / MAX / AVERAGE) ---
        D3d12ExecCommand::ClearRtv {
            resource_id: 3001,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 3010,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1, // depth only
            depth: 0.8,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(3001, 0)],
            dsv: Some(full_rtv(3010, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 302,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: 3011,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 3010,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
            mode: D3d12ExecResolveMode::SampleZero,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 3021,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 3011,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let has_min = (ds_modes & VK_RESOLVE_MODE_MIN_BIT) != 0;
    let has_max = (ds_modes & VK_RESOLVE_MODE_MAX_BIT) != 0;
    let has_avg = (ds_modes & VK_RESOLVE_MODE_AVERAGE_BIT) != 0;
    let mut readbacks = vec![
        (3003, BUF_BYTES as usize),
        (3021, BUF_BYTES as usize),
        (3031, 256 * 32),
        (3032, 256 * 32),
        (3041, 256 * 32),
        (3042, 256 * 32),
    ];
    if has_min {
        cmds.push(D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: 3012,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 3010,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
            mode: D3d12ExecResolveMode::Min,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 3022,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 3012,
            src_mip: 0,
            src_array_slice: 0,
        });
        readbacks.push((3022, BUF_BYTES as usize));
    }
    if has_max {
        cmds.push(D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: 3013,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 3010,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
            mode: D3d12ExecResolveMode::Max,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 3023,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 3013,
            src_mip: 0,
            src_array_slice: 0,
        });
        readbacks.push((3023, BUF_BYTES as usize));
    }
    if has_avg {
        cmds.push(D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: 3014,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 3010,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
            mode: D3d12ExecResolveMode::Average,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 3024,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 3014,
            src_mip: 0,
            src_array_slice: 0,
        });
        readbacks.push((3024, BUF_BYTES as usize));
    }

    // --- 3c: Subresource DiscardResource isolation (rendered GPU contents + partial EnhancedBarrier) ---
    cmds.extend([
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 32.0, 32.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 32, 32]]),
        // Materialize red on slice 0, green on slice 1
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(3030, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 303,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(3030, 1)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 304,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // DiscardResource on slice 0 ONLY -> next draw on slice 0 uses LOAD_OP_DONT_CARE.
        D3d12ExecCommand::DiscardResource {
            resource_id: 3030,
            mip_slice: 0,
            mip_count: 1,
            first_array_slice: 0,
            array_count: 1,
        },
        // Draw blue onto discarded slice 0 (no ClearRtv issued!)
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(3030, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 305,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Also exercise a partial-subresource EnhancedBarriers DISCARD transition on slice 0 ONLY.
        D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
            D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_RENDER_TARGET.0,
                sync_after: D3D12_BARRIER_SYNC_COPY.0,
                access_before: D3D12_BARRIER_ACCESS_RENDER_TARGET.0,
                access_after: D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
                layout_before: D3D12_BARRIER_LAYOUT_RENDER_TARGET.0,
                layout_after: D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
                resource_id: 3030,
                subresources: [0, 1, 0, 1, 0, 1], // slice 0 ONLY
                flags: D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0,
            },
        )]),
        // Re-materialize slice 0 blue (after DISCARD barrier) before readback, leaving slice 1 untouched.
        D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
            D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_COPY.0,
                sync_after: D3D12_BARRIER_SYNC_RENDER_TARGET.0,
                access_before: D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
                access_after: D3D12_BARRIER_ACCESS_RENDER_TARGET.0,
                layout_before: D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
                layout_after: D3D12_BARRIER_LAYOUT_RENDER_TARGET.0,
                resource_id: 3030,
                subresources: [0, 1, 0, 1, 0, 1],
                flags: D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0,
            },
        )]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 305,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 3031,
            dst_offset: 0,
            row_pitch: 256,
            width: 32,
            height: 32,
            src_tex_id: 3030,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 3032,
            dst_offset: 0,
            row_pitch: 256,
            width: 32,
            height: 32,
            src_tex_id: 3030,
            src_mip: 0,
            src_array_slice: 1,
        },
        // Pending-clear discard isolation: queue red clear on slice 0, green clear on slice 1,
        // DiscardResource slice 0 ONLY, draw yellow to slice 0 -> slice 1 keeps green clear!
        D3d12ExecCommand::ClearRtv {
            resource_id: 3040,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 3040,
            mip_slice: 0,
            first_array_slice: 1,
            array_size: 1,
            color: [0.0, 1.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::DiscardResource {
            resource_id: 3040,
            mip_slice: 0,
            mip_count: 1,
            first_array_slice: 0,
            array_count: 1,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(3040, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 306,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 3041,
            dst_offset: 0,
            row_pitch: 256,
            width: 32,
            height: 32,
            src_tex_id: 3040,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 3042,
            dst_offset: 0,
            row_pitch: 256,
            width: 32,
            height: 32,
            src_tex_id: 3040,
            src_mip: 0,
            src_array_slice: 1,
        },
    ]);

    let batch = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &readbacks,
            &gfx_psos,
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("execute msaa/depth-resolve/discard batch");
    let map: BTreeMap<u64, &[u8]> = batch
        .readback_buffers
        .iter()
        .map(|(id, bytes)| (*id, bytes.as_slice()))
        .collect();

    // Assert 3a: AlphaToCoverage fractional resolve
    let a2c = map[&3003];
    let p_zero = read_rgba(a2c, ROW_PITCH as usize, 10, 32);
    let p_half = read_rgba(a2c, ROW_PITCH as usize, 32, 32);
    let p_full = read_rgba(a2c, ROW_PITCH as usize, 54, 32);
    let mut half_sum_r = 0u32;
    let mut half_cnt = 0u32;
    for y in 20..44usize {
        for x in 22..42usize {
            half_sum_r += u32::from(read_rgba(a2c, ROW_PITCH as usize, x, y)[0]);
            half_cnt += 1;
        }
    }
    let half_avg_r = half_sum_r / half_cnt.max(1);
    eprintln!(
        "[entry349::a2c_probe] p_zero={p_zero:?} p_half={p_half:?} p_full={p_full:?} half_avg_r={half_avg_r}"
    );
    assert_eq!(
        p_zero[0], 0,
        "alpha=0.0 must cover 0/4 samples, got {p_zero:?}"
    );
    assert_eq!(p_zero[1], 0);
    assert_eq!(p_zero[2], 0);
    assert!(
        (60..=195).contains(&half_avg_r),
        "alpha=0.5 band must average fractional MSAA coverage (~128), got p_half={p_half:?} half_avg_r={half_avg_r}"
    );
    assert_eq!(
        p_full[0], 255,
        "alpha=1.0 must cover 4/4 samples, got {p_full:?}"
    );
    assert_eq!(p_full[1], 255);
    assert_eq!(p_full[2], 255);

    // Assert 3b: MSAA 4x depth resolve modes
    let d_sz = read_f32(map[&3021], ROW_PITCH as usize, 32, 32);
    assert!(
        (d_sz - 0.25).abs() < 1e-3 || (d_sz - 0.8).abs() < 1e-3,
        "SAMPLE_ZERO depth resolve must equal one sample (0.25 or 0.8), got {d_sz}"
    );
    let d_min = has_min.then(|| {
        let v = read_f32(map[&3022], ROW_PITCH as usize, 32, 32);
        assert!(
            (v - 0.25).abs() < 1e-3,
            "MIN depth resolve must be 0.25, got {v}"
        );
        v
    });
    let d_max = has_max.then(|| {
        let v = read_f32(map[&3023], ROW_PITCH as usize, 32, 32);
        assert!(
            (v - 0.8).abs() < 1e-3,
            "MAX depth resolve must be 0.8, got {v}"
        );
        v
    });
    let d_avg = has_avg.then(|| {
        let v = read_f32(map[&3024], ROW_PITCH as usize, 32, 32);
        assert!(
            v > 0.30 && v < 0.75,
            "AVERAGE depth resolve must blend 0.25 and 0.8 samples, got {v}"
        );
        v
    });

    // Assert 3c: DiscardResource subresource isolation
    assert_eq!(
        read_rgba(map[&3031], 256, 16, 16),
        [0, 0, 255, 255],
        "discarded slice 0 redrawn blue must be exact blue"
    );
    assert_eq!(
        read_rgba(map[&3032], 256, 16, 16),
        [0, 255, 0, 255],
        "live adjacent slice 1 must stay exact green after DiscardResource on slice 0"
    );
    assert_eq!(
        read_rgba(map[&3041], 256, 16, 16),
        [255, 255, 0, 255],
        "discarded pending-clear slice 0 redrawn yellow must be exact yellow"
    );
    assert_eq!(
        read_rgba(map[&3042], 256, 16, 16),
        [0, 255, 0, 255],
        "live adjacent pending-clear slice 1 must preserve exact green clear"
    );

    eprintln!(
        "[entry349::msaa_a2c_ds_discard] PASS: a2c=({p_zero:?},{p_half:?},{p_full:?}) ds=(sz={d_sz:.3},min={d_min:?},max={d_max:?},avg={d_avg:?}) discard=isolated"
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
