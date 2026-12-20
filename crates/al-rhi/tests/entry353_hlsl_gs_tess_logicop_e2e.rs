//! Entry #353: Live Vulkan GPU E2E verification for:
//! 1. Pure-Rust HLSL `vs_5_0` + `gs_5_0` + `ps_5_0` Layered Rendering
//!    (`SV_RenderTargetArrayIndex` + `TriangleStream::Append` + `RestartStrip`) compiled through
//!    `al-shader` (`spv_opt` ON), verifying per-layer clears and exact pixel readback from BOTH
//!    layers of a 2-layer `Texture2DArray` render target.
//! 2. Pure-Rust HLSL `vs_5_0` + `hs_5_0` + `ds_5_0` + `ps_5_0` Triangle Tessellation compiled
//!    through `al-shader` (`spv_opt` ON), verifying genuine GPU subdivision via midpoint bulge
//!    displacement outside the un-tessellated base triangle plus barycentric color readback.
//! 3. `D3D12_LOGIC_OP` (`VkLogicOp`) `XOR` and `OR` blend states drawing overlapping geometry onto
//!    both `R8G8B8A8_UINT` and `R8G8B8A8_UNORM` render targets and asserting exact bitwise pixel
//!    outputs on GPU (gracefully skipping only if the adapter lacks `logicOp`).
//!
//! All live GPU tests skip gracefully on headless CI runners lacking a Vulkan adapter.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecCommand, D3d12ExecGraphicsPsoExt, D3d12ExecGraphicsPsoSpec, D3d12ExecLogicOp,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, validate_spirv, HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UINT: u32 = 30;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;

const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TOPOLOGY_3_CONTROL_POINT_PATCHLIST: u32 = 35;

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry353_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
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
        rtv_formats: [rtv_format; 8],
        dsv_format: 0,
    }
}

fn compile_hlsl_stage_opt(label: &str, hlsl: &str, entry: &str, target: &str) -> Vec<u32> {
    let dxbc = compile_hlsl_to_dxbc(
        hlsl,
        &HlslCompileOptions {
            source_name: &format!("{label}.hlsl"),
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed ({label} {entry} {target}): {e}\n---\n{hlsl}"));

    let (compiled, _) =
        compile_dxbc_to_spirv(&dxbc, label, WaveTarget::Wave32, None, (0, 0, 0), None)
            .unwrap_or_else(|e| panic!("DXBC->SPIR-V failed ({label}): {e:?}\n---\n{hlsl}"));

    let raw = compiled.spirv.words;
    validate_spirv(&raw).unwrap_or_else(|e| panic!("validate_spirv(raw) failed ({label}): {e:?}"));

    let (opt, _) = optimize_spirv_with_stats(raw)
        .unwrap_or_else(|e| panic!("spv_opt failed ({label}): {e:?}"));
    validate_spirv(&opt).unwrap_or_else(|e| panic!("validate_spirv(opt) failed ({label}): {e:?}"));
    opt
}

fn rtv_2d_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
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

fn rtv_array_spec(
    id: u64,
    width: u32,
    height: u32,
    layers: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3, // TEXTURE2D
            width,
            height,
            depth_or_array_size: layers,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn readback_buf_spec(id: u64, size_bytes: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: u64::from(size_bytes),
            is_upload: false,
            is_readback: true,
        },
        placed_heap: None,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn read_rgba(buf: &[u8], row_pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * row_pitch + x * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn assert_rgba_near(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{label}: channel {c} expected {expected:?}, got {actual:?} (diff={diff} > tol={tol})"
        );
    }
}

fn try_create_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry353 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry353] {label}: adapter={} vendor=0x{:04x} gs={} tess={} logic_op={}",
        info.device_name,
        info.vendor_id,
        vk_dev.supports_geometry_shader(),
        vk_dev.supports_tessellation_shader(),
        vk_dev.supports_logic_op(),
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir))
}

#[test]
fn entry353_hlsl_gs_layered_rendering_2d_array_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("gs_layered") else {
        return;
    };
    if !exec.vulkan_device().supports_geometry_shader() {
        eprintln!("[entry353 skip] adapter lacks geometryShader");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = W * 4;
    const BUF_BYTES: u32 = ROW_PITCH * H;

    let vs_hlsl = r#"
        struct VSOut {
            float4 pos : SV_Position;
            float4 col : TEXCOORD0;
        };
        VSOut main(uint vid : SV_VertexID) {
            VSOut o;
            float2 p = float2((vid == 1u) ? 0.8 : -0.8, (vid == 2u) ? 0.8 : -0.8);
            o.pos = float4(p, 0.0, 1.0);
            o.col = float4(1.0, 0.0, 0.0, 1.0);
            return o;
        }
    "#;

    let gs_hlsl = r#"
        struct GSIn {
            float4 pos : SV_Position;
            float4 col : TEXCOORD0;
        };
        struct GSOut {
            float4 pos : SV_Position;
            float4 col : TEXCOORD0;
            uint rt_idx : SV_RenderTargetArrayIndex;
        };
        [maxvertexcount(6)]
        void main(triangle GSIn inp[3], inout TriangleStream<GSOut> stream) {
            // Emit Layer 0 triangle in pure red covering bottom-left diagonal half.
            GSOut o;
            for (int i = 0; i < 3; i = i + 1) {
                o.pos = inp[i].pos;
                o.col = float4(1.0, 0.0, 0.0, 1.0);
                o.rt_idx = 0u;
                stream.Append(o);
            }
            stream.RestartStrip();

            // Emit Layer 1 triangle in pure green mirrored across the origin.
            for (int j = 0; j < 3; j = j + 1) {
                o.pos = float4(-inp[j].pos.x, -inp[j].pos.y, 0.0, 1.0);
                o.col = float4(0.0, 1.0, 0.0, 1.0);
                o.rt_idx = 1u;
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

    let vs = compile_hlsl_stage_opt("e353_gs_vs", vs_hlsl, "main", "vs_5_0");
    let gs = compile_hlsl_stage_opt("e353_gs_gs", gs_hlsl, "main", "gs_5_0");
    let ps = compile_hlsl_stage_opt("e353_gs_ps", ps_hlsl, "main", "ps_5_0");

    let mut pso = default_gfx_pso(353_001, vs, ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pso.gs_spirv = Some(gs);

    let resources = vec![
        rtv_array_spec(1001, W, H, 2, DXGI_FORMAT_R8G8B8A8_UNORM),
        readback_buf_spec(1002, BUF_BYTES),
        readback_buf_spec(1003, BUF_BYTES),
    ];

    // Separately clear Layer 0 (blue) and Layer 1 (yellow) to also verify that pending per-layer
    // clears are flushed before opening the 2-layer dynamic render pass and never clobber draws.
    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 1001,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 1001,
            mip_slice: 0,
            first_array_slice: 1,
            array_size: 1,
            color: [1.0, 1.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: 1001,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 2,
            }],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 353_001,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 1002,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 1001,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 1003,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 1001,
            src_mip: 0,
            src_array_slice: 1,
        },
    ];

    let batch = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &[(1002, BUF_BYTES as usize), (1003, BUF_BYTES as usize)],
            &[pso],
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("execute GS layered rendering batch");

    let layer0 = find_rb(&batch.readback_buffers, 1002);
    let layer1 = find_rb(&batch.readback_buffers, 1003);

    // Layer 0 triangle covers vertices (-0.8,-0.8), (0.8,-0.8), (-0.8,0.8) -> x + y <= 0.
    // Layer 1 triangle is negated: (0.8,0.8), (-0.8,0.8), (0.8,-0.8) -> x + y >= 0.
    // Regardless of Y-flip, (14, 32) is at x=-0.56, y=0 -> inside Layer 0 and outside Layer 1,
    // and (50, 32) is at x=+0.56, y=0 -> outside Layer 0 and inside Layer 1!
    let l0_in = read_rgba(layer0, ROW_PITCH as usize, 14, 32);
    let l0_out = read_rgba(layer0, ROW_PITCH as usize, 50, 32);
    let l1_out = read_rgba(layer1, ROW_PITCH as usize, 14, 32);
    let l1_in = read_rgba(layer1, ROW_PITCH as usize, 50, 32);

    assert_rgba_near(
        l0_in,
        [255, 0, 0, 255],
        2,
        "layer0 inside GS triangle (red)",
    );
    assert_rgba_near(
        l0_out,
        [0, 0, 255, 255],
        2,
        "layer0 clear background (blue)",
    );
    assert_rgba_near(
        l1_in,
        [0, 255, 0, 255],
        2,
        "layer1 inside GS triangle (green)",
    );
    assert_rgba_near(
        l1_out,
        [255, 255, 0, 255],
        2,
        "layer1 clear background (yellow)",
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry353_hlsl_hs_ds_triangle_tessellation_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("tess_tri") else {
        return;
    };
    if !exec.vulkan_device().supports_tessellation_shader() {
        eprintln!("[entry353 skip] adapter lacks tessellationShader");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = W * 4;
    const BUF_BYTES: u32 = ROW_PITCH * H;

    let vs_hlsl = r#"
        struct CP {
            float4 pos : SV_Position;
            float4 col : TEXCOORD0;
        };
        CP main(uint vid : SV_VertexID) {
            CP o;
            // Base right triangle: v0=(-0.8,-0.8), v1=(0.0,-0.8), v2=(0.0,0.8)
            // Un-tessellated vertical right edge v1->v2 lies on x = 0.0.
            // Tessellating with an outward +X bulge along v1-v2 covers (x=+0.31, y=0) cleanly!
            float2 p = float2(-0.8, -0.8);
            float4 c = float4(1.0, 0.0, 0.0, 1.0);
            if (vid == 1u) {
                p = float2(0.0, -0.8);
                c = float4(0.0, 1.0, 0.0, 1.0);
            } else if (vid == 2u) {
                p = float2(0.0, 0.8);
                c = float4(0.0, 0.0, 1.0, 1.0);
            }
            o.pos = float4(p, 0.0, 1.0);
            o.col = c;
            return o;
        }
    "#;

    let hs_hlsl = r#"
        struct CP {
            float4 pos : SV_Position;
            float4 col : TEXCOORD0;
        };
        struct HSConst {
            float edges[3] : SV_TessFactor;
            float inside : SV_InsideTessFactor;
        };
        HSConst PatchConst(InputPatch<CP, 3> patch, uint pid : SV_PrimitiveID) {
            HSConst c;
            c.edges[0] = 8.0f;
            c.edges[1] = 8.0f;
            c.edges[2] = 8.0f;
            c.inside = 8.0f;
            return c;
        }
        [domain("tri")]
        [partitioning("integer")]
        [outputtopology("triangle_cw")]
        [outputcontrolpoints(3)]
        [patchconstantfunc("PatchConst")]
        [maxtessfactor(16.0f)]
        CP main(InputPatch<CP, 3> patch, uint i : SV_OutputControlPointID) {
            return patch[i];
        }
    "#;

    let ds_hlsl = r#"
        struct CP {
            float4 pos : SV_Position;
            float4 col : TEXCOORD0;
        };
        struct HSConst {
            float edges[3] : SV_TessFactor;
            float inside : SV_InsideTessFactor;
        };
        struct DSOut {
            float4 pos : SV_Position;
            float4 col : TEXCOORD0;
        };
        [domain("tri")]
        DSOut main(HSConst hc, float3 uvw : SV_DomainLocation, const OutputPatch<CP, 3> patch) {
            DSOut o;
            float4 p = patch[0].pos * uvw.x + patch[1].pos * uvw.y + patch[2].pos * uvw.z;
            // Bend the vertical right edge (v1->v2, where uvw.x=0) outward to x = +0.6 at its midpoint!
            float bulge = 4.0f * uvw.y * uvw.z * 0.6f;
            p.x = p.x + bulge;
            o.pos = p;
            o.col = patch[0].col * uvw.x + patch[1].col * uvw.y + patch[2].col * uvw.z;
            return o;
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

    let vs = compile_hlsl_stage_opt("e353_tess_vs", vs_hlsl, "main", "vs_5_0");
    let hs = compile_hlsl_stage_opt("e353_tess_hs", hs_hlsl, "main", "hs_5_0");
    let ds = compile_hlsl_stage_opt("e353_tess_ds", ds_hlsl, "main", "ds_5_0");
    let ps = compile_hlsl_stage_opt("e353_tess_ps", ps_hlsl, "main", "ps_5_0");

    let pso = default_gfx_pso(353_002, vs, ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    exec.set_graphics_pso_ext(
        353_002,
        D3d12ExecGraphicsPsoExt::default().with_tessellation(hs, ds, 3),
    );

    let resources = vec![
        rtv_2d_spec(2001, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        readback_buf_spec(2002, BUF_BYTES),
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 2001,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_3_CONTROL_POINT_PATCHLIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: 2001,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 353_002,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 2002,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 2001,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &[(2002, BUF_BYTES as usize)],
            &[pso],
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("execute HS/DS tessellation batch");

    let img = find_rb(&batch.readback_buffers, 2002);

    // Flat base triangle stops strictly at x <= 0.0 (px <= 32).
    // At y=0 (py=32):
    // - Inside bulge at x=+0.31 (px=42): MUST be shaded cyan-ish (0, ~128, ~128, 255), NOT black!
    // - Past bulge at x=+0.84 (px=59): MUST stay cleared black (0, 0, 0, 255).
    // - Inside base triangle at x=-0.31 (px=22): has non-zero red + green/blue mix.
    let bulge_px = read_rgba(img, ROW_PITCH as usize, 42, 32);
    let outside_px = read_rgba(img, ROW_PITCH as usize, 59, 32);
    let interior_px = read_rgba(img, ROW_PITCH as usize, 22, 32);

    assert!(
        bulge_px[1] > 80 && bulge_px[2] > 80 && bulge_px[0] < 40,
        "expected tessellated bulge at (42,32) to be cyan-ish (G+B, low R), got {bulge_px:?}"
    );
    assert_rgba_near(outside_px, [0, 0, 0, 255], 1, "outside tessellated bulge");
    assert!(
        interior_px[0] > 40 && (interior_px[1] > 40 || interior_px[2] > 40),
        "expected interpolated interior pixel at (22,32), got {interior_px:?}"
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry353_d3d12_logic_op_xor_and_or_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("logic_op") else {
        return;
    };
    if !exec.vulkan_device().supports_logic_op() {
        eprintln!("[entry353 skip] adapter lacks logicOp");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 32;
    const H: u32 = 32;
    const ROW_PITCH: u32 = W * 4;
    const BUF_BYTES: u32 = ROW_PITCH * H;

    let vs_full_hlsl = r#"
        float4 main(uint vid : SV_VertexID) : SV_Position {
            float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
            return float4(p, 0.0, 1.0);
        }
    "#;
    // Second pass covers only the left half (x in [-1, 0]).
    let vs_half_hlsl = r#"
        float4 main(uint vid : SV_VertexID) : SV_Position {
            float2 p = float2(-1.0, -1.0);
            if (vid == 1u) { p = float2(0.0, -1.0); }
            else if (vid == 2u) { p = float2(-1.0, 1.0); }
            else if (vid == 3u) { p = float2(0.0, -1.0); }
            else if (vid == 4u) { p = float2(0.0, 1.0); }
            else if (vid == 5u) { p = float2(-1.0, 1.0); }
            return float4(p, 0.0, 1.0);
        }
    "#;

    // --- UINT target shaders ---
    let ps_uint_xor_base = r#"
        uint4 main() : SV_Target0 { return uint4(0xCCu, 0x33u, 0xF0u, 0xFFu); }
    "#;
    let ps_uint_xor_src = r#"
        uint4 main() : SV_Target0 { return uint4(0xAAu, 0x55u, 0x0Fu, 0xFFu); }
    "#;
    let ps_uint_or_base = r#"
        uint4 main() : SV_Target0 { return uint4(0xC0u, 0x30u, 0x0Au, 0x0Fu); }
    "#;
    let ps_uint_or_src = r#"
        uint4 main() : SV_Target0 { return uint4(0x0Fu, 0x05u, 0xA0u, 0xF0u); }
    "#;

    // --- UNORM target shaders ---
    let ps_unorm_xor_base = r#"
        float4 main() : SV_Target0 { return float4(204.0/255.0, 51.0/255.0, 240.0/255.0, 1.0); }
    "#;
    let ps_unorm_xor_src = r#"
        float4 main() : SV_Target0 { return float4(170.0/255.0, 85.0/255.0, 15.0/255.0, 1.0); }
    "#;
    let ps_unorm_or_base = r#"
        float4 main() : SV_Target0 { return float4(192.0/255.0, 48.0/255.0, 10.0/255.0, 15.0/255.0); }
    "#;
    let ps_unorm_or_src = r#"
        float4 main() : SV_Target0 { return float4(15.0/255.0, 5.0/255.0, 160.0/255.0, 240.0/255.0); }
    "#;

    let vs_full = compile_hlsl_stage_opt("e353_lo_vs_full", vs_full_hlsl, "main", "vs_5_0");
    let vs_half = compile_hlsl_stage_opt("e353_lo_vs_half", vs_half_hlsl, "main", "vs_5_0");

    let ps_ub_x = compile_hlsl_stage_opt("e353_lo_ubx", ps_uint_xor_base, "main", "ps_5_0");
    let ps_us_x = compile_hlsl_stage_opt("e353_lo_usx", ps_uint_xor_src, "main", "ps_5_0");
    let ps_ub_o = compile_hlsl_stage_opt("e353_lo_ubo", ps_uint_or_base, "main", "ps_5_0");
    let ps_us_o = compile_hlsl_stage_opt("e353_lo_uso", ps_uint_or_src, "main", "ps_5_0");

    let ps_nb_x = compile_hlsl_stage_opt("e353_lo_nbx", ps_unorm_xor_base, "main", "ps_5_0");
    let ps_ns_x = compile_hlsl_stage_opt("e353_lo_nsx", ps_unorm_xor_src, "main", "ps_5_0");
    let ps_nb_o = compile_hlsl_stage_opt("e353_lo_nbo", ps_unorm_or_base, "main", "ps_5_0");
    let ps_ns_o = compile_hlsl_stage_opt("e353_lo_nso", ps_unorm_or_src, "main", "ps_5_0");

    let gfx_psos = vec![
        default_gfx_pso(353_101, vs_full.clone(), ps_ub_x, DXGI_FORMAT_R8G8B8A8_UINT),
        default_gfx_pso(353_102, vs_half.clone(), ps_us_x, DXGI_FORMAT_R8G8B8A8_UINT),
        default_gfx_pso(353_103, vs_full.clone(), ps_ub_o, DXGI_FORMAT_R8G8B8A8_UINT),
        default_gfx_pso(353_104, vs_half.clone(), ps_us_o, DXGI_FORMAT_R8G8B8A8_UINT),
        default_gfx_pso(
            353_201,
            vs_full.clone(),
            ps_nb_x,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        default_gfx_pso(
            353_202,
            vs_half.clone(),
            ps_ns_x,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        default_gfx_pso(353_203, vs_full, ps_nb_o, DXGI_FORMAT_R8G8B8A8_UNORM),
        default_gfx_pso(353_204, vs_half, ps_ns_o, DXGI_FORMAT_R8G8B8A8_UNORM),
    ];

    exec.set_graphics_pso_logic_op(353_101, true, D3d12ExecLogicOp::Copy);
    exec.set_graphics_pso_logic_op(353_102, true, D3d12ExecLogicOp::Xor);
    exec.set_graphics_pso_logic_op(353_103, true, D3d12ExecLogicOp::Copy);
    exec.set_graphics_pso_logic_op(353_104, true, D3d12ExecLogicOp::Or);

    exec.set_graphics_pso_logic_op(353_201, true, D3d12ExecLogicOp::Copy);
    exec.set_graphics_pso_logic_op(353_202, true, D3d12ExecLogicOp::Xor);
    exec.set_graphics_pso_logic_op(353_203, true, D3d12ExecLogicOp::Copy);
    exec.set_graphics_pso_logic_op(353_204, true, D3d12ExecLogicOp::Or);

    let resources = vec![
        rtv_2d_spec(3001, W, H, DXGI_FORMAT_R8G8B8A8_UINT),
        rtv_2d_spec(3002, W, H, DXGI_FORMAT_R8G8B8A8_UINT),
        rtv_2d_spec(3003, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        rtv_2d_spec(3004, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        readback_buf_spec(3011, BUF_BYTES),
        readback_buf_spec(3012, BUF_BYTES),
        readback_buf_spec(3013, BUF_BYTES),
        readback_buf_spec(3014, BUF_BYTES),
    ];

    let mut cmds = vec![
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
    ];

    for (rt_id, rb_id, base_pso, op_pso) in [
        (3001, 3011, 353_101, 353_102),
        (3002, 3012, 353_103, 353_104),
        (3003, 3013, 353_201, 353_202),
        (3004, 3014, 353_203, 353_204),
    ] {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0; 4],
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: rt_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: base_pso,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: op_pso,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let batch = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &[
                (3011, BUF_BYTES as usize),
                (3012, BUF_BYTES as usize),
                (3013, BUF_BYTES as usize),
                (3014, BUF_BYTES as usize),
            ],
            &gfx_psos,
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("execute logic_op batch");

    let u_xor = find_rb(&batch.readback_buffers, 3011);
    let u_or = find_rb(&batch.readback_buffers, 3012);
    let n_xor = find_rb(&batch.readback_buffers, 3013);
    let n_or = find_rb(&batch.readback_buffers, 3014);

    // UINT targets: exact bitwise XOR and OR results.
    assert_eq!(
        read_rgba(u_xor, ROW_PITCH as usize, 8, 16),
        [0x66, 0x66, 0xFF, 0x00],
        "R8G8B8A8_UINT XOR overlapped"
    );
    assert_eq!(
        read_rgba(u_xor, ROW_PITCH as usize, 24, 16),
        [0xCC, 0x33, 0xF0, 0xFF],
        "R8G8B8A8_UINT XOR base"
    );
    assert_eq!(
        read_rgba(u_or, ROW_PITCH as usize, 8, 16),
        [0xCF, 0x35, 0xAA, 0xFF],
        "R8G8B8A8_UINT OR overlapped"
    );
    assert_eq!(
        read_rgba(u_or, ROW_PITCH as usize, 24, 16),
        [0xC0, 0x30, 0x0A, 0x0F],
        "R8G8B8A8_UINT OR base"
    );

    // UNORM targets: verify logicOp operates on quantized byte values identically.
    assert_eq!(
        read_rgba(n_xor, ROW_PITCH as usize, 8, 16),
        [0x66, 0x66, 0xFF, 0x00],
        "R8G8B8A8_UNORM XOR overlapped"
    );
    assert_eq!(
        read_rgba(n_xor, ROW_PITCH as usize, 24, 16),
        [0xCC, 0x33, 0xF0, 0xFF],
        "R8G8B8A8_UNORM XOR base"
    );
    assert_eq!(
        read_rgba(n_or, ROW_PITCH as usize, 8, 16),
        [0xCF, 0x35, 0xAA, 0xFF],
        "R8G8B8A8_UNORM OR overlapped"
    );
    assert_eq!(
        read_rgba(n_or, ROW_PITCH as usize, 24, 16),
        [0xC0, 0x30, 0x0A, 0x0F],
        "R8G8B8A8_UNORM OR base"
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
}
