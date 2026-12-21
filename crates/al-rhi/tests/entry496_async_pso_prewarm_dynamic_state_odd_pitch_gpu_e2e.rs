//! Entry #496: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. Async background PSO prewarming, `VkPipelineCache` persistence, `ALPW` warm-up manifest
//!    round-trip, `set_graphics_pso_ext` invalidation safety, and clean `Drop` teardown across
//!    16 graphics and compute PSOs over two executor lifetimes.
//! 2. Cull mode (`NONE` / `FRONT` / `BACK`), front-face winding (`CW` / `CCW`), depth test/write
//!    and compare ops (`ALWAYS` / `LESS` / `GREATER`), and stencil test/ops/masks with dynamic
//!    `SetStencilRef` across 4 quadrants inside one render pass.
//! 3. Odd-dimension textures (`13x9`, `37x19`, `127x63`) across `R8_UNORM`, `R16G16_FLOAT`,
//!    `R8G8B8A8_UNORM`, and `R32G32B32A32_FLOAT` with D3D12 256-byte-aligned row pitches,
//!    non-zero sub-rect offsets, and `CopyBufferToTexture` -> `CopyTextureToBuffer` byte-exact
//!    round-trips (including untouched border and row-padding canary verification).
//! 4. A 3-stage GPU-driven pipeline inside one batch with zero CPU waits between stages:
//!    compute writes `[gx, gy, gz]` into an indirect dispatch buffer -> `DispatchIndirect`
//!    accumulates weighted atomic histogram counts in a UAV -> `DrawInstanced` reads the
//!    histogram SRV and renders exact color-coded bars to an RTV.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
const DXGI_FORMAT_R8_UNORM: u32 = 61;

const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CULL_MODE_FRONT: u32 = 2;
const D3D12_CULL_MODE_BACK: u32 = 3;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_GREATER: u32 = 5;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;
const D3D12_STENCIL_OP_INCR_SAT: u32 = 4;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry496_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(cache_dir: &Path, label: &str) -> Option<D3d12VkExecutor> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry496 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry496] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        info.device_name, info.vendor_id, info.device_id,
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(exec)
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

fn find_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kind: u32,
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register}: {bindings:?}"))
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

fn buf_spec(id: u64, size_bytes: u64, is_upload: bool, is_readback: bool) -> D3d12ExecResourceSpec {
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

fn tex2d_spec(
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

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
    cull_mode: u32,
    front_ccw: bool,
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
        cull_mode,
        front_ccw,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable,
        depth_write,
        depth_func,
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
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn align_up_u32(val: u32, align: u32) -> u32 {
    (val + align - 1) & !(align - 1)
}

fn read_px(bytes: &[u8], pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

#[test]
fn entry496_async_prewarm_handoff_and_clean_drop_gpu_e2e() {
    let _guard = gpu_test_lock();
    let cache_dir = temp_cache_dir("prewarm_16pso");

    let vs_src = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = (vid == 0) ? float2(-1.0, -1.0)
             : (vid == 1) ? float2( 3.0, -1.0)
                          : float2(-1.0,  3.0);
    return float4(p, 0.5, 1.0);
}
"#;
    let (vs_spv, _vs_b) = compile_hlsl_opt("e496_pw_vs", vs_src, "main", "vs_5_0", 0);

    // Build 12 distinct graphics PSOs (unique pixel shader RGB constants) + 4 distinct compute PSOs.
    let mut gfx_psos = Vec::with_capacity(12);
    let mut gfx_expected: Vec<[u8; 4]> = Vec::with_capacity(12);
    for i in 0u32..12 {
        let r = 20 + i * 19;
        let g = 240 - i * 15;
        let b = 35 + ((i * 37) % 200);
        let ps_src = format!(
            "float4 main() : SV_Target {{ return float4({:.6}, {:.6}, {:.6}, 1.0); }}",
            (r as f32) / 255.0,
            (g as f32) / 255.0,
            (b as f32) / 255.0
        );
        let (ps_spv, _ps_b) = compile_hlsl_opt(
            &format!("e496_pw_ps_{i}"),
            &ps_src,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        gfx_psos.push(make_gfx_pso(
            496_100 + u64::from(i),
            vs_spv.clone(),
            ps_spv,
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
            D3D12_CULL_MODE_NONE,
            false,
            false,
            false,
            D3D12_COMPARISON_FUNC_LESS,
        ));
        gfx_expected.push([r as u8, g as u8, b as u8, 255]);
    }

    let mut cmp_psos = Vec::with_capacity(4);
    let mut cmp_bindings = Vec::with_capacity(4);
    let mut cmp_expected = Vec::with_capacity(4);
    for i in 0u32..4 {
        let tag = 0x4960_0000u32 | (i * 0x1111 + 0x00A5);
        let cs_src = format!(
            r#"
RWStructuredBuffer<uint> g_out : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    g_out[tid.x] = 0x{tag:08x}u ^ tid.x;
}}
"#
        );
        let (cs_spv, cs_b) =
            compile_hlsl_opt(&format!("e496_pw_cs_{i}"), &cs_src, "main", "cs_5_0", 0);
        let u0 = find_binding(&cs_b, 4, 0);
        cmp_psos.push(D3d12ExecComputePsoSpec {
            id: 496_200 + u64::from(i),
            cs_spirv: cs_spv,
            bindings: cs_b,
        });
        cmp_bindings.push(u0);
        cmp_expected.push(tag);
    }

    let rt_w = 8u32;
    let rt_h = 8u32;
    let rt_pitch = align_up_u32(rt_w * 4, 256) as usize;
    let rt_read_bytes = rt_pitch * rt_h as usize;

    // Session 1: compile, render with all 12 graphics PSOs + 4 compute PSOs, plus invalidate
    // one graphics PSO via set_graphics_pso_ext to verify safe prewarm handoff + teardown.
    {
        let Some(mut exec) = open_executor(&cache_dir, "prewarm_session1") else {
            let _ = std::fs::remove_dir_all(&cache_dir);
            return;
        };

        let mut resources = Vec::new();
        let mut readback_targets = Vec::new();
        for i in 0..12 {
            let rt_id = 496_1000 + i as u64;
            let rb_id = 496_1100 + i as u64;
            resources.push(tex2d_spec(
                rt_id,
                rt_w,
                rt_h,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                false,
                true,
            ));
            resources.push(buf_spec(rb_id, rt_read_bytes as u64, false, true));
            readback_targets.push((rb_id, rt_read_bytes));
        }
        for i in 0..4 {
            let buf_id = 496_1200 + i as u64;
            resources.push(buf_spec(buf_id, 64, false, true));
            readback_targets.push((buf_id, 16));
        }

        let mut cmds = Vec::new();
        for (i, pso) in gfx_psos.iter().enumerate() {
            let rt_id = 496_1000 + i as u64;
            let rb_id = 496_1100 + i as u64;
            cmds.push(D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                dsv: None,
            });
            cmds.push(D3d12ExecCommand::SetViewports(vec![[
                0.0,
                0.0,
                rt_w as f32,
                rt_h as f32,
                0.0,
                1.0,
            ]]));
            cmds.push(D3d12ExecCommand::SetScissors(vec![[
                0,
                0,
                rt_w as i32,
                rt_h as i32,
            ]]));
            cmds.push(D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST));
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: pso.id,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: rt_pitch as u32,
                width: rt_w,
                height: rt_h,
                src_tex_id: rt_id,
                src_mip: 0,
                src_array_slice: 0,
            });
        }
        for (i, cpso) in cmp_psos.iter().enumerate() {
            let buf_id = 496_1200 + i as u64;
            let u0 = cmp_bindings[i];
            cmds.push(D3d12ExecCommand::Dispatch {
                pso_id: cpso.id,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: u0.spirv_binding,
                    kind: u0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: buf_id,
                        offset: 0,
                        size: 16,
                    },
                }],
                x: 1,
                y: 1,
                z: 1,
            });
        }

        let res1 = exec
            .execute_batch(
                &resources,
                &[],
                &readback_targets,
                &gfx_psos,
                &cmp_psos,
                &cmds,
                None,
            )
            .expect("session1 execute_batch");

        for (i, &exp) in gfx_expected.iter().enumerate() {
            let rb = find_rb(&res1.readback_buffers, 496_1100 + i as u64);
            let got = read_px(rb, rt_pitch, 4, 4);
            assert!(
                (0..4).all(|c| (i32::from(got[c]) - i32::from(exp[c])).abs() <= 1),
                "session1 gfx PSO {i} pixel mismatch: got={got:?} exp={exp:?}"
            );
        }
        for (i, &tag) in cmp_expected.iter().enumerate() {
            let rb = find_rb(&res1.readback_buffers, 496_1200 + i as u64);
            for lane in 0u32..4 {
                let off = (lane * 4) as usize;
                let got = u32::from_le_bytes(rb[off..off + 4].try_into().unwrap());
                assert_eq!(got, tag ^ lane, "session1 cmp PSO {i} lane {lane} mismatch");
            }
        }

        // Exercise invalidation of a live prewarmed PSO and re-draw with it.
        let inval_pso_id = gfx_psos[0].id;
        exec.set_graphics_pso_ext(inval_pso_id, D3d12ExecGraphicsPsoExt::default());
        let rt0_id = 496_1000u64;
        let rb0_id = 496_1100u64;
        let redraw_cmds = vec![
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(rt0_id, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, rt_w as f32, rt_h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, rt_w as i32, rt_h as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: inval_pso_id,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb0_id,
                dst_offset: 0,
                row_pitch: rt_pitch as u32,
                width: rt_w,
                height: rt_h,
                src_tex_id: rt0_id,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let res_re = exec
            .execute_batch(
                &[],
                &[],
                &[(rb0_id, rt_read_bytes)],
                &gfx_psos[0..1],
                &[],
                &redraw_cmds,
                None,
            )
            .expect("session1 post-invalidation redraw");
        let got_re = read_px(find_rb(&res_re.readback_buffers, rb0_id), rt_pitch, 4, 4);
        assert!(
            (0..4).all(|c| (i32::from(got_re[c]) - i32::from(gfx_expected[0][c])).abs() <= 1),
            "post-invalidation redraw mismatch: got={got_re:?} exp={:?}",
            gfx_expected[0]
        );

        let st1 = exec.cache_stats();
        eprintln!(
            "[entry496] session1 stats: compiled={} prewarm_submitted={} prewarm_hits={} flushed_bytes={}",
            st1.pipelines_compiled,
            st1.pso_prewarm_submitted,
            st1.pso_prewarm_hits,
            st1.pipeline_cache_flushed_bytes
        );
        assert!(st1.pipelines_compiled >= 16);
        assert!(st1.pso_prewarm_submitted >= 12);
        // Drop exec here to flush VkPipelineCache + ALPW manifest and destroy all prewarmed handles.
    }

    // Session 2: reopen on the same cache directory, confirm cache + ALPW manifest loaded,
    // register all 12 graphics PSOs (6 drawn, 6 left unconsumed in the prewarm queue on Drop),
    // and verify exact pixel output + clean teardown.
    {
        let Some(mut exec2) = open_executor(&cache_dir, "prewarm_session2") else {
            let _ = std::fs::remove_dir_all(&cache_dir);
            return;
        };
        let st2_init = exec2.cache_stats();
        eprintln!(
            "[entry496] session2 init: cache_loaded={} cache_bytes={} manifest_loaded={} manifest_entries={}",
            st2_init.pipeline_cache_loaded_from_disk,
            st2_init.pipeline_cache_loaded_bytes,
            st2_init.pso_prewarm_manifest_loaded,
            st2_init.pso_prewarm_manifest_entries
        );
        assert!(
            st2_init.pipeline_cache_loaded_from_disk,
            "expected persisted VkPipelineCache to load in session 2"
        );
        assert!(
            st2_init.pso_prewarm_manifest_loaded,
            "expected persisted ALPW warm-up manifest to load in session 2"
        );
        assert!(
            st2_init.pso_prewarm_manifest_entries >= 1,
            "expected >= 1 manifest entry from session 1"
        );

        let mut resources = Vec::new();
        let mut readback_targets = Vec::new();
        let mut cmds = Vec::new();
        for (i, pso) in gfx_psos.iter().enumerate().take(6) {
            let rt_id = 496_2000 + i as u64;
            let rb_id = 496_2100 + i as u64;
            resources.push(tex2d_spec(
                rt_id,
                rt_w,
                rt_h,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                false,
                true,
            ));
            resources.push(buf_spec(rb_id, rt_read_bytes as u64, false, true));
            readback_targets.push((rb_id, rt_read_bytes));
            cmds.push(D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                dsv: None,
            });
            cmds.push(D3d12ExecCommand::SetViewports(vec![[
                0.0,
                0.0,
                rt_w as f32,
                rt_h as f32,
                0.0,
                1.0,
            ]]));
            cmds.push(D3d12ExecCommand::SetScissors(vec![[
                0,
                0,
                rt_w as i32,
                rt_h as i32,
            ]]));
            cmds.push(D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST));
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: pso.id,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: rt_pitch as u32,
                width: rt_w,
                height: rt_h,
                src_tex_id: rt_id,
                src_mip: 0,
                src_array_slice: 0,
            });
        }

        // Submit all 12 gfx PSOs while only drawing 6: the remaining 6 stay in the prewarmer
        // and must be cleanly cancelled/joined/destroyed on Drop without leaking or hanging.
        let res2 = exec2
            .execute_batch(
                &resources,
                &[],
                &readback_targets,
                &gfx_psos,
                &[],
                &cmds,
                None,
            )
            .expect("session2 execute_batch");

        for (i, &exp) in gfx_expected.iter().take(6).enumerate() {
            let rb = find_rb(&res2.readback_buffers, 496_2100 + i as u64);
            let got = read_px(rb, rt_pitch, 4, 4);
            assert!(
                (0..4).all(|c| (i32::from(got[c]) - i32::from(exp[c])).abs() <= 1),
                "session2 gfx PSO {i} pixel mismatch: got={got:?} exp={exp:?}"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry496_dynamic_cull_frontface_depth_stencil_state_gpu_e2e() {
    let _guard = gpu_test_lock();
    let cache_dir = temp_cache_dir("dyn_state");
    let Some(mut exec) = open_executor(&cache_dir, "dyn_state") else {
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    };

    let vs_src = r#"
cbuffer Params : register(b0) {
    float4 g_params; // x = winding_flip (+1 CW / -1 CCW), y = depth z
};
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = (vid == 0) ? float2(-1.0, -1.0)
             : (vid == 1) ? float2( 3.0, -1.0)
                          : float2(-1.0,  3.0);
    if (g_params.x < 0.0) {
        p = (vid == 0) ? float2(-1.0, -1.0)
          : (vid == 1) ? float2(-1.0,  3.0)
                       : float2( 3.0, -1.0);
    }
    return float4(p, g_params.y, 1.0);
}
"#;
    let ps_src = r#"
cbuffer ColorCb : register(b0) {
    float4 g_color;
};
float4 main() : SV_Target {
    return g_color;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_opt("e496_ds_vs", vs_src, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e496_ds_ps",
        ps_src,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let vs_cb = find_binding(&vs_b, 0, 0);
    let ps_cb = find_binding(&ps_b, 0, 0);
    let mut all_bindings = vs_b;
    all_bindings.extend(ps_b);

    let make_state_pso = |id: u64,
                          cull_mode: u32,
                          front_ccw: bool,
                          depth_enable: bool,
                          depth_write: bool,
                          depth_func: u32,
                          stencil_enable: bool,
                          read_mask: u8,
                          write_mask: u8,
                          front_st: D3d12ExecStencilOpDesc,
                          back_st: D3d12ExecStencilOpDesc| {
        let mut p = make_gfx_pso(
            id,
            vs_spv.clone(),
            ps_spv.clone(),
            all_bindings.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            cull_mode,
            front_ccw,
            depth_enable,
            depth_write,
            depth_func,
        );
        p.stencil_enable = stencil_enable;
        p.stencil_read_mask = read_mask;
        p.stencil_write_mask = write_mask;
        p.front_stencil = front_st;
        p.back_stencil = back_st;
        p
    };

    let st_always_keep = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    let st_always_replace = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_REPLACE,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    let st_equal_keep = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    let st_always_incr = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_INCR_SAT,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };

    let gfx_psos = vec![
        make_state_pso(
            496_300,
            D3D12_CULL_MODE_NONE,
            false,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
            false,
            0xFF,
            0xFF,
            st_always_keep,
            st_always_keep,
        ),
        make_state_pso(
            496_301,
            D3D12_CULL_MODE_BACK,
            false,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
            false,
            0xFF,
            0xFF,
            st_always_keep,
            st_always_keep,
        ),
        make_state_pso(
            496_302,
            D3D12_CULL_MODE_FRONT,
            true,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
            false,
            0xFF,
            0xFF,
            st_always_keep,
            st_always_keep,
        ),
        make_state_pso(
            496_310,
            D3D12_CULL_MODE_NONE,
            false,
            true,
            true,
            D3D12_COMPARISON_FUNC_ALWAYS,
            false,
            0xFF,
            0xFF,
            st_always_keep,
            st_always_keep,
        ),
        make_state_pso(
            496_311,
            D3D12_CULL_MODE_NONE,
            false,
            true,
            true,
            D3D12_COMPARISON_FUNC_LESS,
            false,
            0xFF,
            0xFF,
            st_always_keep,
            st_always_keep,
        ),
        make_state_pso(
            496_312,
            D3D12_CULL_MODE_NONE,
            false,
            true,
            false,
            D3D12_COMPARISON_FUNC_LESS,
            false,
            0xFF,
            0xFF,
            st_always_keep,
            st_always_keep,
        ),
        make_state_pso(
            496_313,
            D3D12_CULL_MODE_NONE,
            false,
            true,
            false,
            D3D12_COMPARISON_FUNC_GREATER,
            false,
            0xFF,
            0xFF,
            st_always_keep,
            st_always_keep,
        ),
        make_state_pso(
            496_320,
            D3D12_CULL_MODE_NONE,
            false,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
            true,
            0xFF,
            0x0F,
            st_always_replace,
            st_always_replace,
        ),
        make_state_pso(
            496_321,
            D3D12_CULL_MODE_NONE,
            false,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
            true,
            0xFF,
            0x00,
            st_equal_keep,
            st_equal_keep,
        ),
        make_state_pso(
            496_322,
            D3D12_CULL_MODE_NONE,
            false,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
            true,
            0xFF,
            0xFF,
            st_always_incr,
            st_always_incr,
        ),
    ];

    let w = 64u32;
    let h = 64u32;
    let pitch = align_up_u32(w * 4, 256) as usize;
    let rb_bytes = pitch * h as usize;

    let resources = vec![
        tex2d_spec(496_3000, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        tex2d_spec(496_3001, w, h, DXGI_FORMAT_D24_UNORM_S8_UINT, true, false),
        buf_spec(496_3002, rb_bytes as u64, false, true),
    ];

    let mk_draw = |pso_id: u64, flip: f32, z: f32, color: [f32; 4]| {
        let param_words = vec![flip.to_bits(), z.to_bits(), 0, 0];
        let color_words = vec![
            color[0].to_bits(),
            color[1].to_bits(),
            color[2].to_bits(),
            color[3].to_bits(),
        ];
        D3d12ExecCommand::DrawInstanced {
            pso_id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: vs_cb.spirv_binding,
                    kind: vs_cb.kind,
                    stages: SHADER_STAGE_VERTEX_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants { words: param_words },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ps_cb.spirv_binding,
                    kind: ps_cb.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants { words: color_words },
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        }
    };
    let set_rect = |x: i32, y: i32, rw: i32, rh: i32| {
        vec![
            D3d12ExecCommand::SetViewports(vec![[
                x as f32, y as f32, rw as f32, rh as f32, 0.0, 1.0,
            ]]),
            D3d12ExecCommand::SetScissors(vec![[x, y, x + rw, y + rh]]),
        ]
    };

    // Single render pass executing all 4 quadrants.
    let mut cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(496_3000, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(496_3001, 0)),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 496_3000,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 496_3001,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
    ];

    // Q0: Cull mode & winding matrix across 4 sub-rects inside [0..32, 0..32].
    cmds.extend(set_rect(0, 0, 16, 16));
    cmds.push(mk_draw(496_301, 1.0, 0.5, [0.0, 1.0, 0.0, 1.0]));
    cmds.extend(set_rect(16, 0, 16, 16));
    cmds.push(mk_draw(496_301, -1.0, 0.5, [1.0, 0.0, 0.0, 1.0]));
    cmds.extend(set_rect(0, 16, 16, 16));
    cmds.push(mk_draw(496_302, 1.0, 0.5, [0.0, 1.0, 1.0, 1.0]));
    cmds.extend(set_rect(16, 16, 16, 16));
    cmds.push(mk_draw(496_300, -1.0, 0.5, [1.0, 0.0, 1.0, 1.0]));

    // Q1: Depth test/write/compare-op across [32..64, 0..32].
    cmds.extend(set_rect(32, 0, 16, 32));
    cmds.push(mk_draw(496_310, 1.0, 0.5, [1.0, 0.0, 0.0, 1.0]));
    cmds.push(mk_draw(496_311, 1.0, 0.8, [1.0, 1.0, 1.0, 1.0]));
    cmds.push(mk_draw(496_312, 1.0, 0.2, [0.0, 1.0, 0.0, 1.0]));
    cmds.push(mk_draw(496_312, 1.0, 0.3, [0.0, 0.0, 1.0, 1.0]));
    cmds.extend(set_rect(48, 0, 16, 32));
    cmds.push(mk_draw(496_310, 1.0, 0.5, [1.0, 0.0, 0.0, 1.0]));
    cmds.push(mk_draw(496_313, 1.0, 0.8, [1.0, 1.0, 0.0, 1.0]));
    cmds.push(mk_draw(496_313, 1.0, 0.4, [0.0, 0.0, 1.0, 1.0]));

    // Q2: Stencil write_mask=0x0F + dynamic SetStencilRef inside [0..32, 32..64].
    cmds.extend(set_rect(0, 32, 32, 32));
    cmds.push(D3d12ExecCommand::SetStencilRef(0x5A));
    cmds.push(mk_draw(496_320, 1.0, 0.5, [0.2, 0.2, 0.2, 1.0]));
    cmds.push(D3d12ExecCommand::SetStencilRef(0x0A));
    cmds.push(mk_draw(496_321, 1.0, 0.5, [1.0, 128.0 / 255.0, 0.0, 1.0]));
    cmds.push(D3d12ExecCommand::SetStencilRef(0x5A));
    cmds.push(mk_draw(496_321, 1.0, 0.5, [1.0, 0.0, 0.0, 1.0]));

    // Q3: Stencil INCR_SAT on BOTH front (+1) and back (-1) faces inside [32..64, 32..64].
    cmds.extend(set_rect(32, 32, 32, 32));
    cmds.push(D3d12ExecCommand::SetStencilRef(0));
    cmds.push(mk_draw(496_322, 1.0, 0.5, [0.1, 0.1, 0.1, 1.0]));
    cmds.push(mk_draw(496_322, -1.0, 0.5, [0.2, 0.2, 0.2, 1.0]));
    cmds.push(D3d12ExecCommand::SetStencilRef(2));
    cmds.push(mk_draw(496_321, 1.0, 0.5, [1.0, 1.0, 1.0, 1.0]));
    cmds.push(D3d12ExecCommand::SetStencilRef(3));
    cmds.push(mk_draw(496_321, 1.0, 0.5, [1.0, 0.0, 0.0, 1.0]));

    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: 496_3002,
        dst_offset: 0,
        row_pitch: pitch as u32,
        width: w,
        height: h,
        src_tex_id: 496_3000,
        src_mip: 0,
        src_array_slice: 0,
    });

    let res = exec
        .execute_batch(
            &resources,
            &[],
            &[(496_3002, rb_bytes)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("dyn_state execute_batch");
    let readback = find_rb(&res.readback_buffers, 496_3002);

    let sentinel = [10u8, 20, 30, 255];
    let q0_a = read_px(readback, pitch, 8, 8);
    let q0_b = read_px(readback, pitch, 24, 8);
    let q0_c = read_px(readback, pitch, 8, 24);
    let q0_d = read_px(readback, pitch, 24, 24);
    eprintln!("[entry496] Q0 cull/winding: a={q0_a:?} b={q0_b:?} c={q0_c:?} d={q0_d:?}");
    assert!(
        (q0_a == [0, 255, 0, 255] && q0_b == sentinel)
            || (q0_a == sentinel && q0_b == [255, 0, 0, 255]),
        "Q0 CULL_BACK mismatch: a={q0_a:?} b={q0_b:?}"
    );
    if q0_a == [0, 255, 0, 255] {
        assert_eq!(q0_c, [0, 255, 255, 255], "Q0 CULL_FRONT+CCW expected pass");
    } else {
        assert_eq!(q0_c, sentinel, "Q0 CULL_FRONT+CCW expected culled");
    }
    assert_eq!(q0_d, [255, 0, 255, 255], "Q0 CULL_NONE expected magenta");

    let q1_left = read_px(readback, pitch, 40, 16);
    let q1_right = read_px(readback, pitch, 56, 16);
    eprintln!("[entry496] Q1 depth: left={q1_left:?} right={q1_right:?}");
    assert_eq!(
        q1_left,
        [0, 0, 255, 255],
        "Q1 LESS no-write depth check failed"
    );
    assert_eq!(
        q1_right,
        [255, 255, 0, 255],
        "Q1 GREATER depth check failed"
    );

    let q2 = read_px(readback, pitch, 16, 48);
    eprintln!("[entry496] Q2 stencil mask/ref: {q2:?}");
    assert_eq!(q2, [255, 128, 0, 255], "Q2 stencil write_mask/ref mismatch");

    let q3 = read_px(readback, pitch, 48, 48);
    eprintln!("[entry496] Q3 stencil incr front+back: {q3:?}");
    assert_eq!(
        q3,
        [255, 255, 255, 255],
        "Q3 stencil INCR_SAT front+back mismatch"
    );

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry496_odd_width_row_pitch_subrect_tex_copy_gpu_e2e() {
    let _guard = gpu_test_lock();
    let cache_dir = temp_cache_dir("odd_pitch");
    let Some(mut exec) = open_executor(&cache_dir, "odd_pitch") else {
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    };

    let dims: [(u32, u32); 3] = [(13, 9), (37, 19), (127, 63)];
    let formats: [(&str, u32, u32); 4] = [
        ("R8_UNORM", DXGI_FORMAT_R8_UNORM, 1),
        ("R16G16_FLOAT", DXGI_FORMAT_R16G16_FLOAT, 4),
        ("R8G8B8A8_UNORM", DXGI_FORMAT_R8G8B8A8_UNORM, 4),
        ("R32G32B32A32_FLOAT", DXGI_FORMAT_R32G32B32A32_FLOAT, 16),
    ];

    let mut next_id = 496_5000u64;
    for &(w, h) in &dims {
        for &(fmt_name, dxgi_fmt, bpp) in &formats {
            let full_row_pitch = align_up_u32(w * bpp, 256);
            let sub_x = 3u32;
            let sub_y = 2u32;
            let sub_w = w - 5;
            let sub_h = h - 4;
            let sub_row_pitch = align_up_u32(sub_w * bpp, 256);
            let full_off = 256usize;
            let sub_off = 512usize;
            let rb_off = 256usize;

            let full_buf_len = full_off + (full_row_pitch * h) as usize;
            let sub_buf_len = sub_off + (sub_row_pitch * sub_h) as usize;
            let rb_buf_len = rb_off + (full_row_pitch * h) as usize;

            let mut full_upload = vec![0x5Au8; full_buf_len];
            let mut sub_upload = vec![0x3Cu8; sub_buf_len];
            let mut expected = vec![0u8; (w * h * bpp) as usize];

            for y in 0..h {
                for x in 0..w {
                    let row_start = full_off + (y * full_row_pitch) as usize;
                    let px_start = row_start + (x * bpp) as usize;
                    let exp_start = ((y * w + x) * bpp) as usize;
                    for b in 0..bpp {
                        let v = match dxgi_fmt {
                            DXGI_FORMAT_R16G16_FLOAT => {
                                let lo = ((x * 13 + y * 7 + b * 31) & 0xFF) as u8;
                                if (b & 1) == 1 {
                                    0x38 | (lo & 0x07)
                                } else {
                                    lo
                                }
                            }
                            DXGI_FORMAT_R32G32B32A32_FLOAT => {
                                if (b & 3) == 3 {
                                    0x3F
                                } else {
                                    ((x * 17 + y * 29 + b * 11 + 3) & 0xFF) as u8
                                }
                            }
                            _ => ((x * 19 + y * 31 + b * 43 + dxgi_fmt) & 0xFF) as u8,
                        };
                        full_upload[px_start + b as usize] = v;
                        expected[exp_start + b as usize] = v;
                    }
                }
            }

            for sy in 0..sub_h {
                for sx in 0..sub_w {
                    let tx = sub_x + sx;
                    let ty = sub_y + sy;
                    let row_start = sub_off + (sy * sub_row_pitch) as usize;
                    let px_start = row_start + (sx * bpp) as usize;
                    let exp_start = ((ty * w + tx) * bpp) as usize;
                    for b in 0..bpp {
                        let v = match dxgi_fmt {
                            DXGI_FORMAT_R16G16_FLOAT => {
                                let lo = ((sx * 23 + sy * 11 + b * 17 + 0x41) & 0xFF) as u8;
                                if (b & 1) == 1 {
                                    0x40 | (lo & 0x07)
                                } else {
                                    lo
                                }
                            }
                            DXGI_FORMAT_R32G32B32A32_FLOAT => {
                                if (b & 3) == 3 {
                                    0x40
                                } else {
                                    ((sx * 23 + sy * 37 + b * 13 + 0x71) & 0xFF) as u8
                                }
                            }
                            _ => ((sx * 29 + sy * 41 + b * 53 + 0x77) & 0xFF) as u8,
                        };
                        sub_upload[px_start + b as usize] = v;
                        expected[exp_start + b as usize] = v;
                    }
                }
            }

            let tex_id = next_id;
            let full_id = next_id + 1;
            let sub_id = next_id + 2;
            let rb_id = next_id + 3;
            next_id += 10;

            let resources = vec![
                tex2d_spec(tex_id, w, h, dxgi_fmt, false, false),
                buf_spec(full_id, full_buf_len as u64, true, false),
                buf_spec(sub_id, sub_buf_len as u64, true, false),
                buf_spec(rb_id, rb_buf_len as u64, false, true),
            ];
            let uploads = [
                (full_id, full_upload.as_slice()),
                (sub_id, sub_upload.as_slice()),
            ];
            let cmds = vec![
                // Seed entire readback buffer with 0xA5 canary bytes on GPU.
                D3d12ExecCommand::FillBuffer {
                    dst_id: rb_id,
                    dst_offset: 0,
                    num_bytes: rb_buf_len as u64,
                    pattern: vec![0xA5, 0xA5, 0xA5, 0xA5],
                },
                D3d12ExecCommand::CopyBufferToTexture {
                    dst_tex_id: tex_id,
                    dst_mip: 0,
                    dst_array_slice: 0,
                    dst_x: 0,
                    dst_y: 0,
                    dst_z: 0,
                    src_buf_id: full_id,
                    src_offset: full_off as u64,
                    row_pitch: full_row_pitch,
                    width: w,
                    height: h,
                    depth: 1,
                },
                D3d12ExecCommand::CopyBufferToTexture {
                    dst_tex_id: tex_id,
                    dst_mip: 0,
                    dst_array_slice: 0,
                    dst_x: sub_x,
                    dst_y: sub_y,
                    dst_z: 0,
                    src_buf_id: sub_id,
                    src_offset: sub_off as u64,
                    row_pitch: sub_row_pitch,
                    width: sub_w,
                    height: sub_h,
                    depth: 1,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_id,
                    dst_offset: rb_off as u64,
                    row_pitch: full_row_pitch,
                    width: w,
                    height: h,
                    src_tex_id: tex_id,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ];

            let res = exec
                .execute_batch(
                    &resources,
                    &uploads,
                    &[(rb_id, rb_buf_len)],
                    &[],
                    &[],
                    &cmds,
                    None,
                )
                .unwrap_or_else(|e| panic!("odd pitch {fmt_name} {w}x{h} failed: {e:?}"));
            let readback = find_rb(&res.readback_buffers, rb_id);

            assert!(
                readback[..rb_off].iter().all(|&b| b == 0xA5),
                "{fmt_name} {w}x{h}: leading buffer canary corrupted"
            );
            let active_row_bytes = (w * bpp) as usize;
            for y in 0..h {
                let row_start = rb_off + (y * full_row_pitch) as usize;
                let exp_row = (y * w * bpp) as usize;
                assert_eq!(
                    &readback[row_start..row_start + active_row_bytes],
                    &expected[exp_row..exp_row + active_row_bytes],
                    "{fmt_name} {w}x{h} row {y} byte mismatch"
                );
                assert!(
                    readback[row_start + active_row_bytes..row_start + full_row_pitch as usize]
                        .iter()
                        .all(|&b| b == 0xA5),
                    "{fmt_name} {w}x{h} row {y} padding canary corrupted"
                );
            }
            eprintln!("[entry496] odd-pitch {fmt_name} {w}x{h} (pitch={full_row_pitch}, sub=({sub_x},{sub_y}) {sub_w}x{sub_h}): PASS");
        }
    }

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry496_gpu_driven_indirect_dispatch_uav_to_draw_chain_gpu_e2e() {
    let _guard = gpu_test_lock();
    let cache_dir = temp_cache_dir("gpu_driven_chain");
    let Some(mut exec) = open_executor(&cache_dir, "gpu_driven_chain") else {
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    };

    let cs0_src = r#"
RWStructuredBuffer<uint> g_args : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    g_args[0] = 4u;
    g_args[1] = 1u;
    g_args[2] = 1u;
}
"#;
    let cs1_src = r#"
RWStructuredBuffer<uint> g_hist : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint bin = tid.x & 3u;
    InterlockedAdd(g_hist[bin], bin + 1u);
}
"#;
    let vs_src = r#"
struct VsOut {
    float4 pos : SV_Position;
    nointerpolation uint bin : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    float x0 = -1.0 + float(iid) * 0.5;
    float x1 = x0 + 0.5;
    float2 uv = (vid == 0) ? float2(0.0, 0.0)
              : (vid == 1) ? float2(1.0, 0.0)
              : (vid == 2) ? float2(0.0, 1.0)
              : (vid == 3) ? float2(1.0, 0.0)
              : (vid == 4) ? float2(1.0, 1.0)
                           : float2(0.0, 1.0);
    VsOut o;
    o.pos = float4(lerp(x0, x1, uv.x), lerp(-1.0, 1.0, uv.y), 0.5, 1.0);
    o.bin = iid;
    return o;
}
"#;
    let ps_src = r#"
StructuredBuffer<uint> g_hist : register(t0);
struct PsIn {
    float4 pos : SV_Position;
    nointerpolation uint bin : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target {
    uint count = g_hist[input.bin];
    float bar_h = float(count) * 2.0; // 16, 32, 48, 64 pixels tall
    if (input.pos.y < bar_h) {
        if (input.bin == 0u) return float4(1.0, 0.0, 0.0, 1.0);
        if (input.bin == 1u) return float4(0.0, 1.0, 0.0, 1.0);
        if (input.bin == 2u) return float4(0.0, 0.0, 1.0, 1.0);
        return float4(1.0, 1.0, 0.0, 1.0);
    }
    return float4(16.0 / 255.0, 16.0 / 255.0, 16.0 / 255.0, 1.0);
}
"#;

    let (cs0_spv, cs0_b) = compile_hlsl_opt("e496_gd_cs0", cs0_src, "main", "cs_5_0", 0);
    let (cs1_spv, cs1_b) = compile_hlsl_opt("e496_gd_cs1", cs1_src, "main", "cs_5_0", 0);
    let (vs_spv, _vs_b) = compile_hlsl_opt("e496_gd_vs", vs_src, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e496_gd_ps",
        ps_src,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs0_u0 = find_binding(&cs0_b, 4, 0);
    let cs1_u0 = find_binding(&cs1_b, 4, 0);
    let ps_t0 = find_binding(&ps_b, 2, 0);

    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: 496_700,
            cs_spirv: cs0_spv,
            bindings: cs0_b,
        },
        D3d12ExecComputePsoSpec {
            id: 496_701,
            cs_spirv: cs1_spv,
            bindings: cs1_b,
        },
    ];
    let gfx_psos = vec![make_gfx_pso(
        496_710,
        vs_spv,
        ps_spv,
        ps_b,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        D3D12_CULL_MODE_NONE,
        false,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    )];

    let w = 64u32;
    let h = 64u32;
    let pitch = align_up_u32(w * 4, 256) as usize;
    let rt_rb_bytes = pitch * h as usize;

    let resources = vec![
        buf_spec(496_7000, 64, false, true),
        buf_spec(496_7001, 64, false, true),
        tex2d_spec(496_7002, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        buf_spec(496_7003, rt_rb_bytes as u64, false, true),
    ];

    // ONE batch, ZERO CPU waits between Stage 0, Stage 1, and Stage 2.
    let cmds = vec![
        D3d12ExecCommand::FillBuffer {
            dst_id: 496_7001,
            dst_offset: 0,
            num_bytes: 16,
            pattern: vec![0, 0, 0, 0],
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 496_700,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cs0_u0.spirv_binding,
                kind: cs0_u0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 496_7000,
                    offset: 0,
                    size: 16,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::DispatchIndirect {
            pso_id: 496_701,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cs1_u0.spirv_binding,
                kind: cs1_u0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 496_7001,
                    offset: 0,
                    size: 16,
                },
            }],
            arg_buf_id: 496_7000,
            arg_offset: 0,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(496_7002, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 496_710,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: ps_t0.spirv_binding,
                kind: ps_t0.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 496_7001,
                    offset: 0,
                    size: 16,
                },
            }],
            vertex_count: 6,
            instance_count: 4,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 496_7003,
            dst_offset: 0,
            row_pitch: pitch as u32,
            width: w,
            height: h,
            src_tex_id: 496_7002,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[],
            &[(496_7000, 16), (496_7001, 16), (496_7003, rt_rb_bytes)],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("gpu_driven_chain execute_batch");

    let arg_bytes = find_rb(&res.readback_buffers, 496_7000);
    let hist_bytes = find_rb(&res.readback_buffers, 496_7001);
    let rt_readback = find_rb(&res.readback_buffers, 496_7003);

    let args = [
        u32::from_le_bytes(arg_bytes[0..4].try_into().unwrap()),
        u32::from_le_bytes(arg_bytes[4..8].try_into().unwrap()),
        u32::from_le_bytes(arg_bytes[8..12].try_into().unwrap()),
    ];
    let hist = [
        u32::from_le_bytes(hist_bytes[0..4].try_into().unwrap()),
        u32::from_le_bytes(hist_bytes[4..8].try_into().unwrap()),
        u32::from_le_bytes(hist_bytes[8..12].try_into().unwrap()),
        u32::from_le_bytes(hist_bytes[12..16].try_into().unwrap()),
    ];
    eprintln!("[entry496] gpu_driven args={args:?} hist={hist:?}");
    assert_eq!(args, [4, 1, 1], "Stage 0 indirect dispatch args mismatch");
    assert_eq!(hist, [8, 16, 24, 32], "Stage 1 atomic histogram mismatch");

    let bar_colors: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    let bg = [16u8, 16, 16, 255];
    let bar_heights = [16usize, 32, 48, 64];
    for bin in 0..4usize {
        let cx = bin * 16 + 8;
        let expected_h = bar_heights[bin];
        for y in 0..h as usize {
            let got = read_px(rt_readback, pitch, cx, y);
            let exp = if y < expected_h { bar_colors[bin] } else { bg };
            assert_eq!(
                got, exp,
                "Stage 2 bar {bin} mismatch at ({cx},{y}): got={got:?} exp={exp:?}"
            );
        }
    }

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
