//! Entry #384: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for
//! GPU-driven DX12 Ultimate rendering features:
//! 1. Indirect `DispatchMesh` (`vkCmdDrawMeshTasksIndirectEXT`) and CountBuffer
//!    variant (`vkCmdDrawMeshTasksIndirectCountEXT`) driven by GPU-written
//!    indirect argument and count buffers produced by a compute shader.
//! 2. `SetPredication` (`VK_EXT_conditional_rendering`) in both
//!    `OP_EQUAL_ZERO` (0) and `OP_NOT_EQUAL_ZERO` (1) modes, driven directly
//!    from live in-batch occlusion query results (plus `DispatchMesh` predication).
//! 3. Query heaps and `ResolveQueryData`: exact `OCCLUSION` sample counts,
//!    `BINARY_OCCLUSION`, `PIPELINE_STATISTICS` (IA/VS/Clipper/PS counters),
//!    and monotonic GPU `TIMESTAMP` queries.
//! 4. Cross-queue Async `Compute` -> `Direct` Graphics -> `Copy` Queue timeline
//!    fence handoff across 8 back-to-back iterations with varying seeds and zero
//!    CPU waits between stages, verifying exact pixel readback with zero race.
//!
//! Each test skips gracefully only extensions or hardware queues the active
//! Vulkan adapter genuinely lacks.

use al_rhi::d3d12_vk_exec::{
    ticks_to_ms, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_PIPELINE_STATISTICS_STRIDE_BYTES, D3D12_QUERY_HEAP_TYPE_OCCLUSION,
    D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
    D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION,
    D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_TIMESTAMP, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_PREDICATION_OP_EQUAL_ZERO: u32 = 0;
const D3D12_PREDICATION_OP_NOT_EQUAL_ZERO: u32 = 1;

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
    let dir = std::env::temp_dir().join(format!("al_entry384_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    device_name: String,
    supports_mesh: bool,
    supports_cond: bool,
    supports_pipeline_stats: bool,
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry384 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_cond = vk_dev.supports_conditional_rendering();
    let supports_pipeline_stats = vk_dev.supports_pipeline_statistics_query();
    eprintln!(
        "[entry384] {label}: adapter=`{}` vendor=0x{:04x} mesh={} cond_render={} pipe_stats={} gfx_qf={} cmp_qf={}",
        info.device_name,
        info.vendor_id,
        supports_mesh,
        supports_cond,
        supports_pipeline_stats,
        vk_dev.graphics_queue_family(),
        vk_dev.async_compute_queue_family(),
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        device_name: info.device_name,
        supports_mesh,
        supports_cond,
        supports_pipeline_stats,
    })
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

fn to_exec_bindings(bindings: &[DxbcSpirvBinding], offset: u32) -> Vec<D3d12ExecShaderBindingSpec> {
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
        for b in *list {
            if !out.iter().any(|existing: &D3d12ExecShaderBindingSpec| {
                existing.spirv_binding == b.spirv_binding
            }) {
                out.push(*b);
            }
        }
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

fn compile_hlsl_stage(
    label: &str,
    source: &str,
    entry: &str,
    target: &str,
    expected_stage: ShaderStage,
    binding_offset: u32,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| {
        panic!("{label}: compile_hlsl_to_spirv failed for {entry} ({target}): {e}")
    });
    assert_eq!(compiled.stage, expected_stage, "{label}: unexpected stage");
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: pre-opt validate_spirv failed: {e}"));
    let (mut opt_words, _stats) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label}: spv_opt failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{label}: post-opt validate_spirv failed: {e}"));
    if binding_offset != 0 {
        shift_spirv_bindings(&mut opt_words, binding_offset);
    }
    (
        opt_words,
        to_exec_bindings(&compiled.bindings, binding_offset),
    )
}

fn make_mesh_pso(
    id: u64,
    ms_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: Vec::new(),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: Some(ms_spirv),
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
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        vs_inputs,
        input_elements,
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
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn read_rgba8(buf: &[u8], row_pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * row_pitch + x * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32s_to_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
        .1
        .as_slice()
}

fn buffer_spec(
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

// ============================================================================
// 1. GPU-driven Indirect DispatchMesh + CountBuffer Variant
// ============================================================================

#[test]
fn entry384_indirect_dispatch_mesh_and_count_buffer_gpu_driven() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("indirect_mesh") else {
        return;
    };
    if !env.supports_mesh {
        eprintln!("[entry384 skip] indirect_mesh: adapter lacks VK_EXT_mesh_shader");
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    // Compute shader writes two VkDrawMeshTasksIndirectCommandEXT entries at stride 16
    // starting at byte offset 16 (u32 word index 4), plus a draw count at byte offset 8
    // (u32 word index 2) of u_count.
    let cs_hlsl = r#"
        cbuffer ArgsCB : register(b0) {
            uint u_groupX0;
            uint u_groupX1;
            uint u_drawCount;
            uint u_pad;
        };
        RWStructuredBuffer<uint> u_args : register(u0);
        RWStructuredBuffer<uint> u_count : register(u1);

        [numthreads(1, 1, 1)]
        void CS_WriteArgs(uint3 tid : SV_DispatchThreadID) {
            if (tid.x == 0u) {
                // Slot 0 at byte offset 16 (stride 16)
                u_args[4] = u_groupX0;
                u_args[5] = 1u;
                u_args[6] = 1u;
                u_args[7] = 0u;
                // Slot 1 at byte offset 32 (stride 16)
                u_args[8] = u_groupX1;
                u_args[9] = 1u;
                u_args[10] = 1u;
                u_args[11] = 0u;
                // Count at byte offset 8
                u_count[2] = u_drawCount;
            }
        }
    "#;

    // Mesh shader draws a colored strip selected by SV_GroupID:
    //   gid == 0 -> left   (x in [-1.0, -0.34]) green
    //   gid == 1 -> middle (x in [-0.33, 0.33]) magenta
    //   gid == 2 -> right  (x in [ 0.34, 1.0])  red
    let ms_hlsl = r#"
        struct VertOut {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };

        [outputtopology("triangle")]
        [numthreads(1, 1, 1)]
        void MS_Indirect(
            uint gid : SV_GroupID,
            out vertices VertOut verts[4],
            out indices uint3 tris[2]
        ) {
            SetMeshOutputCounts(4u, 2u);
            float x0 = -1.0f;
            float x1 = -0.34f;
            float4 col = float4(0.0f, 1.0f, 0.0f, 1.0f);
            if (gid == 1u) {
                x0 = -0.33f;
                x1 =  0.33f;
                col = float4(1.0f, 0.0f, 1.0f, 1.0f);
            } else if (gid == 2u) {
                x0 =  0.34f;
                x1 =  1.0f;
                col = float4(1.0f, 0.0f, 0.0f, 1.0f);
            }
            VertOut v0; v0.pos = float4(x0, -1.0f, 0.0f, 1.0f); v0.color = col;
            VertOut v1; v1.pos = float4(x1, -1.0f, 0.0f, 1.0f); v1.color = col;
            VertOut v2; v2.pos = float4(x1,  1.0f, 0.0f, 1.0f); v2.color = col;
            VertOut v3; v3.pos = float4(x0,  1.0f, 0.0f, 1.0f); v3.color = col;
            verts[0] = v0;
            verts[1] = v1;
            verts[2] = v2;
            verts[3] = v3;
            tris[0] = uint3(0u, 1u, 2u);
            tris[1] = uint3(0u, 2u, 3u);
        }
    "#;

    // COLOR0 precedes SV_Position so both Entry #380 MeshEXT and SM5 PS agree on Location 0.
    let ps_hlsl = r#"
        struct PSIn {
            float4 color : COLOR0;
            float4 pos : SV_Position;
        };
        float4 PS_Pass(PSIn i) : SV_Target0 { return i.color; }
    "#;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "e384_cs_args.hlsl",
        cs_hlsl,
        "CS_WriteArgs",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (ms_spv, ms_b) = compile_hlsl_stage(
        "e384_ms_ind.hlsl",
        ms_hlsl,
        "MS_Indirect",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e384_ps_ind.hlsl",
        ps_hlsl,
        "PS_Pass",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_cb = find_binding(&cs_b, 0, 0);
    let cs_u0 = find_binding(&cs_b, 4, 0);
    let cs_u1 = find_binding(&cs_b, 4, 1);

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 38401,
        cs_spirv: cs_spv,
        bindings: cs_b.clone(),
    };
    let gfx_pso = make_mesh_pso(38402, ms_spv, ps_spv, merge_bindings(&[&ms_b, &ps_b]));

    let w = 24u32;
    let h = 8u32;
    let pitch = 256u32;
    let rb_sz = usize::try_from(pitch * h).unwrap();

    const ID_RT: u64 = 38410;
    const ID_ARGS: u64 = 38411;
    const ID_COUNT: u64 = 38412;
    const ID_CB_A: u64 = 38413; // groupX0=2, groupX1=3, count=1 (indirect without count)
    const ID_CB_B: u64 = 38414; // groupX0=2, groupX1=3, count=0 (count=0 skips draw)
    const ID_CB_C: u64 = 38415; // groupX0=1, groupX1=3, count=1 (count=1 executes slot 0 only)
    const ID_RB_IND: u64 = 38416;
    const ID_RB_CNT0: u64 = 38417;
    const ID_RB_CNT1: u64 = 38418;

    let resources = vec![
        tex2d_spec(ID_RT, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        buffer_spec(ID_ARGS, 64, false, false),
        buffer_spec(ID_COUNT, 32, false, false),
        buffer_spec(ID_CB_A, 256, true, false),
        buffer_spec(ID_CB_B, 256, true, false),
        buffer_spec(ID_CB_C, 256, true, false),
        buffer_spec(ID_RB_IND, u64::from(pitch * h), false, true),
        buffer_spec(ID_RB_CNT0, u64::from(pitch * h), false, true),
        buffer_spec(ID_RB_CNT1, u64::from(pitch * h), false, true),
    ];

    let cb_a = u32s_to_bytes(&[2, 3, 1, 0]);
    let cb_b = u32s_to_bytes(&[2, 3, 0, 0]);
    let cb_c = u32s_to_bytes(&[1, 3, 1, 0]);

    let make_cs_slots = |cb_id: u64| {
        vec![
            D3d12ExecBoundSlot {
                spirv_binding: cs_cb.spirv_binding,
                kind: cs_cb.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: cb_id,
                    offset: 0,
                    size: 256,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: cs_u0.spirv_binding,
                kind: cs_u0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: ID_ARGS,
                    offset: 0,
                    size: 64,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: cs_u1.spirv_binding,
                kind: cs_u1.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: ID_COUNT,
                    offset: 0,
                    size: 32,
                },
            },
        ]
    };

    let cmds = vec![
        // Phase A: CS writes args[0]=(2,1,1), then DispatchMeshIndirect (no count buffer).
        D3d12ExecCommand::Dispatch {
            pso_id: cmp_pso.id,
            bindings: make_cs_slots(ID_CB_A),
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::DispatchMeshIndirect {
            pso_id: gfx_pso.id,
            bindings: Vec::new(),
            arg_buf_id: ID_ARGS,
            arg_offset: 16,
            count_buf_id: None,
            count_offset: 0,
            draw_count: 1,
            stride: 16,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_IND,
            dst_offset: 0,
            row_pitch: pitch,
            width: w,
            height: h,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Phase B: CS writes count=0, DispatchMeshIndirectCount must skip everything.
        D3d12ExecCommand::Dispatch {
            pso_id: cmp_pso.id,
            bindings: make_cs_slots(ID_CB_B),
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::DispatchMeshIndirect {
            pso_id: gfx_pso.id,
            bindings: Vec::new(),
            arg_buf_id: ID_ARGS,
            arg_offset: 16,
            count_buf_id: Some(ID_COUNT),
            count_offset: 8,
            draw_count: 2,
            stride: 16,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_CNT0,
            dst_offset: 0,
            row_pitch: pitch,
            width: w,
            height: h,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Phase C: CS writes args[0]=(1,1,1), args[1]=(3,1,1), count=1.
        // DispatchMeshIndirectCount (max_count=2) must execute ONLY slot 0 (left green strip).
        D3d12ExecCommand::Dispatch {
            pso_id: cmp_pso.id,
            bindings: make_cs_slots(ID_CB_C),
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::DispatchMeshIndirect {
            pso_id: gfx_pso.id,
            bindings: Vec::new(),
            arg_buf_id: ID_ARGS,
            arg_offset: 16,
            count_buf_id: Some(ID_COUNT),
            count_offset: 8,
            draw_count: 2,
            stride: 16,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_CNT1,
            dst_offset: 0,
            row_pitch: pitch,
            width: w,
            height: h,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = env
        .exec
        .execute_batch(
            &resources,
            &[(ID_CB_A, &cb_a), (ID_CB_B, &cb_b), (ID_CB_C, &cb_c)],
            &[(ID_RB_IND, rb_sz), (ID_RB_CNT0, rb_sz), (ID_RB_CNT1, rb_sz)],
            &[gfx_pso],
            &[cmp_pso],
            &cmds,
            None,
        )
        .expect("entry384 indirect mesh batch");

    let ind = find_rb(&out.readback_buffers, ID_RB_IND);
    let cnt0 = find_rb(&out.readback_buffers, ID_RB_CNT0);
    let cnt1 = find_rb(&out.readback_buffers, ID_RB_CNT1);

    let p = pitch as usize;
    // Phase A: (2, 1, 1) -> left=green, mid=magenta, right=blue(clear)
    assert_eq!(read_rgba8(ind, p, 3, 4), [0, 255, 0, 255], "ind left");
    assert_eq!(read_rgba8(ind, p, 12, 4), [255, 0, 255, 255], "ind mid");
    assert_eq!(read_rgba8(ind, p, 20, 4), [0, 0, 255, 255], "ind right");

    // Phase B: count=0 -> all strips remain clear blue
    assert_eq!(read_rgba8(cnt0, p, 3, 4), [0, 0, 255, 255], "cnt0 left");
    assert_eq!(read_rgba8(cnt0, p, 12, 4), [0, 0, 255, 255], "cnt0 mid");
    assert_eq!(read_rgba8(cnt0, p, 20, 4), [0, 0, 255, 255], "cnt0 right");

    // Phase C: count=1, slot0=(1,1,1), slot1=(3,1,1) -> ONLY left=green (slot 1 skipped!)
    assert_eq!(read_rgba8(cnt1, p, 3, 4), [0, 255, 0, 255], "cnt1 left");
    assert_eq!(read_rgba8(cnt1, p, 12, 4), [0, 0, 255, 255], "cnt1 mid");
    assert_eq!(read_rgba8(cnt1, p, 20, 4), [0, 0, 255, 255], "cnt1 right");

    eprintln!(
        "[entry384] indirect_mesh PASS on `{}`: args=(2,1,1) count=0 count=1 verified",
        env.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 2. Occlusion, BinaryOcclusion, PipelineStats, Timestamp Queries +
//    Occlusion-Driven SetPredication (EQUAL_ZERO / NOT_EQUAL_ZERO)
// ============================================================================

#[test]
fn entry384_queries_and_occlusion_driven_predication() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("queries_pred") else {
        return;
    };

    let vs_hlsl = r#"
        struct VSIn { float3 pos : POSITION; };
        struct VSOut { float4 pos : SV_Position; };
        VSOut VS_Main(VSIn i) {
            VSOut o;
            o.pos = float4(i.pos, 1.0f);
            return o;
        }
    "#;
    let ps_hlsl = r#"
        cbuffer ColorCB : register(b0) { float4 u_color; };
        float4 PS_Main(float4 pos : SV_Position) : SV_Target0 { return u_color; }
    "#;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e384_q_vs.hlsl",
        vs_hlsl,
        "VS_Main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e384_q_ps.hlsl",
        ps_hlsl,
        "PS_Main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let ps_cb = find_binding(&ps_b, 0, 0);

    let gfx_pso = make_gfx_pso(
        38420,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".to_owned(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        true,
        false,
        D3D12_COMPARISON_FUNC_LESS,
        DXGI_FORMAT_D32_FLOAT,
    );

    let w = 16u32;
    let h = 16u32;
    let pitch = 256u32;
    let rb_img_sz = usize::try_from(pitch * h).unwrap();

    // Left-half quad (x in [-1, 0], y in [-1, 1]) at z = 0.25 (passes depth clear 0.5): 8x16 = 128 pixels.
    // Fullscreen quad at z = 0.75 (fails depth clear 0.5): 0 pixels.
    let vb_data = f32s_to_bytes(&[
        // Vertices 0..6: visible left-half quad (z = 0.25)
        -1.0, -1.0, 0.25, 0.0, -1.0, 0.25, 0.0, 1.0, 0.25, -1.0, -1.0, 0.25, 0.0, 1.0, 0.25, -1.0,
        1.0, 0.25, // Vertices 6..12: depth-rejected fullscreen quad (z = 0.75)
        -1.0, -1.0, 0.75, 1.0, -1.0, 0.75, 1.0, 1.0, 0.75, -1.0, -1.0, 0.75, 1.0, 1.0, 0.75, -1.0,
        1.0, 0.75,
    ]);

    let cb_green = f32s_to_bytes(&[0.0, 1.0, 0.0, 1.0]);
    let cb_yellow = f32s_to_bytes(&[1.0, 1.0, 0.0, 1.0]);

    const ID_RT: u64 = 38430;
    const ID_DSV: u64 = 38431;
    const ID_VB: u64 = 38432;
    const ID_CB_GREEN: u64 = 38433;
    const ID_CB_YELLOW: u64 = 38434;
    const ID_OCC_RB: u64 = 38435; // 4 x u64 (occ_vis, occ_hid, bin_vis, bin_hid)
    const ID_STATS_RB: u64 = 38436; // 11 x u64 = 88 bytes
    const ID_TS_RB: u64 = 38437; // 3 x u64 = 24 bytes
    const ID_PRED_EQ0_SKIP: u64 = 38438;
    const ID_PRED_EQ0_DRAW: u64 = 38439;
    const ID_PRED_NE0_SKIP: u64 = 38440;
    const ID_PRED_NE0_DRAW: u64 = 38441;

    const QH_OCC: u64 = 38450;
    const QH_STATS: u64 = 38451;
    const QH_TS: u64 = 38452;

    env.exec
        .create_query_heap(QH_OCC, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 4)
        .expect("create occ heap");
    let has_stats = env.supports_pipeline_stats;
    if has_stats {
        env.exec
            .create_query_heap(QH_STATS, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 2)
            .expect("create stats heap");
    }
    let ts_bits = env
        .exec
        .queue_timestamp_valid_bits(D3d12ExecQueueKind::Direct);
    let ts_freq = env.exec.timestamp_frequency(D3d12ExecQueueKind::Direct);
    if ts_bits > 0 {
        env.exec
            .create_query_heap(QH_TS, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 4)
            .expect("create ts heap");
    }

    let resources = vec![
        tex2d_spec(ID_RT, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        tex2d_spec(ID_DSV, w, h, DXGI_FORMAT_D32_FLOAT, true, false),
        buffer_spec(ID_VB, vb_data.len() as u64, true, false),
        buffer_spec(ID_CB_GREEN, 256, true, false),
        buffer_spec(ID_CB_YELLOW, 256, true, false),
        buffer_spec(ID_OCC_RB, 64, false, true),
        buffer_spec(
            ID_STATS_RB,
            D3D12_PIPELINE_STATISTICS_STRIDE_BYTES,
            false,
            true,
        ),
        buffer_spec(ID_TS_RB, 64, false, true),
        buffer_spec(ID_PRED_EQ0_SKIP, u64::from(pitch * h), false, true),
        buffer_spec(ID_PRED_EQ0_DRAW, u64::from(pitch * h), false, true),
        buffer_spec(ID_PRED_NE0_SKIP, u64::from(pitch * h), false, true),
        buffer_spec(ID_PRED_NE0_DRAW, u64::from(pitch * h), false, true),
    ];

    let color_slot = |cb_id: u64| {
        vec![D3d12ExecBoundSlot {
            spirv_binding: ps_cb.spirv_binding,
            kind: ps_cb.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT | SHADER_STAGE_VERTEX_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: cb_id,
                offset: 0,
                size: 256,
            },
        }]
    };

    let mut cmds = Vec::new();
    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 0,
        });
    }
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ID_RT,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 1.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::ClearDsv {
        resource_id: ID_DSV,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        clear_flags: 1,
        depth: 0.5,
        stencil: 0,
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
        dsv: Some(D3d12ExecRenderTarget::mip(ID_DSV, 0)),
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, w as f32, h as f32, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0, 0, w as i32, h as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetVertexBuffers {
        start_slot: 0,
        views: vec![(ID_VB, 0, 12)],
    });

    // Slot 0: visible left-half quad (128 samples passed) + pipeline stats
    if has_stats {
        cmds.push(D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        });
    }
    cmds.push(D3d12ExecCommand::BeginQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_OCCLUSION,
        index: 0,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: gfx_pso.id,
        bindings: color_slot(ID_CB_GREEN),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_OCCLUSION,
        index: 0,
    });
    if has_stats {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        });
    }

    // Slot 1: depth-rejected fullscreen quad (0 samples passed)
    cmds.push(D3d12ExecCommand::BeginQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_OCCLUSION,
        index: 1,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: gfx_pso.id,
        bindings: color_slot(ID_CB_YELLOW),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 6,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_OCCLUSION,
        index: 1,
    });

    // Slot 2 & 3: binary occlusion (visible / hidden)
    cmds.push(D3d12ExecCommand::BeginQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
        index: 2,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: gfx_pso.id,
        bindings: color_slot(ID_CB_GREEN),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
        index: 2,
    });
    cmds.push(D3d12ExecCommand::BeginQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
        index: 3,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: gfx_pso.id,
        bindings: color_slot(ID_CB_YELLOW),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 6,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
        index: 3,
    });

    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 1,
        });
    }

    // Resolve queries into GPU-visible readback buffer (also acts as predication source!).
    cmds.push(D3d12ExecCommand::ResolveQueryData {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_OCCLUSION,
        start_index: 0,
        num_queries: 2,
        dst_res_id: ID_OCC_RB,
        aligned_dst_offset: 0,
    });
    cmds.push(D3d12ExecCommand::ResolveQueryData {
        query_heap_id: QH_OCC,
        query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
        start_index: 2,
        num_queries: 2,
        dst_res_id: ID_OCC_RB,
        aligned_dst_offset: 16,
    });
    if has_stats {
        cmds.push(D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            start_index: 0,
            num_queries: 1,
            dst_res_id: ID_STATS_RB,
            aligned_dst_offset: 0,
        });
    }

    // In-batch occlusion-driven SetPredication using resolved counts at offset 0 (>0) and 8 (==0).
    let pred_cases = [
        (8u64, D3D12_PREDICATION_OP_EQUAL_ZERO, ID_PRED_EQ0_SKIP),
        (0u64, D3D12_PREDICATION_OP_EQUAL_ZERO, ID_PRED_EQ0_DRAW),
        (0u64, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO, ID_PRED_NE0_SKIP),
        (8u64, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO, ID_PRED_NE0_DRAW),
    ];
    if env.supports_cond {
        for (pred_off, pred_op, rb_id) in pred_cases {
            cmds.push(D3d12ExecCommand::ClearRtv {
                resource_id: ID_RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [1.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            });
            cmds.push(D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
                dsv: Some(D3d12ExecRenderTarget::mip(ID_DSV, 0)),
            });
            cmds.push(D3d12ExecCommand::SetViewports(vec![[
                0.0, 0.0, w as f32, h as f32, 0.0, 1.0,
            ]]));
            cmds.push(D3d12ExecCommand::SetScissors(vec![[
                0, 0, w as i32, h as i32,
            ]]));
            cmds.push(D3d12ExecCommand::SetPredication {
                buffer_res_id: ID_OCC_RB,
                offset: pred_off,
                op: pred_op,
            });
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: gfx_pso.id,
                bindings: color_slot(ID_CB_GREEN),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
            cmds.push(D3d12ExecCommand::SetPredication {
                buffer_res_id: 0,
                offset: 0,
                op: 0,
            });
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: pitch,
                width: w,
                height: h,
                src_tex_id: ID_RT,
                src_mip: 0,
                src_array_slice: 0,
            });
        }
    }

    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 2,
        });
        cmds.push(D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            start_index: 0,
            num_queries: 3,
            dst_res_id: ID_TS_RB,
            aligned_dst_offset: 0,
        });
    }

    let out = env
        .exec
        .execute_batch(
            &resources,
            &[
                (ID_VB, &vb_data),
                (ID_CB_GREEN, &cb_green),
                (ID_CB_YELLOW, &cb_yellow),
            ],
            &[
                (ID_OCC_RB, 32),
                (ID_STATS_RB, D3D12_PIPELINE_STATISTICS_STRIDE_BYTES as usize),
                (ID_TS_RB, 24),
                (ID_PRED_EQ0_SKIP, rb_img_sz),
                (ID_PRED_EQ0_DRAW, rb_img_sz),
                (ID_PRED_NE0_SKIP, rb_img_sz),
                (ID_PRED_NE0_DRAW, rb_img_sz),
            ],
            &[gfx_pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry384 queries + predication batch");

    let occ_rb = find_rb(&out.readback_buffers, ID_OCC_RB);
    let occ_vis = u64::from_le_bytes(occ_rb[0..8].try_into().unwrap());
    let occ_hid = u64::from_le_bytes(occ_rb[8..16].try_into().unwrap());
    let bin_vis = u64::from_le_bytes(occ_rb[16..24].try_into().unwrap());
    let bin_hid = u64::from_le_bytes(occ_rb[24..32].try_into().unwrap());

    assert_eq!(
        occ_vis, 128,
        "expected 8x16=128 passed samples, got {occ_vis}"
    );
    assert_eq!(occ_hid, 0, "expected occluded quad == 0, got {occ_hid}");
    assert!(
        bin_vis > 0,
        "expected binary occlusion visible > 0, got {bin_vis}"
    );
    assert_eq!(
        bin_hid, 0,
        "expected binary occlusion hidden == 0, got {bin_hid}"
    );

    if has_stats {
        let srb = find_rb(&out.readback_buffers, ID_STATS_RB);
        let mut stats = [0u64; 11];
        for (i, slot) in stats.iter_mut().enumerate() {
            *slot = u64::from_le_bytes(srb[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        assert_eq!(stats[0], 6, "IAVertices expected 6, got {stats:?}");
        assert_eq!(stats[1], 2, "IAPrimitives expected 2, got {stats:?}");
        assert_eq!(stats[2], 6, "VSInvocations expected 6, got {stats:?}");
        assert!(
            stats[7] >= 128,
            "PSInvocations expected >= 128, got {stats:?}"
        );
        eprintln!("[entry384] pipeline_stats={stats:?}");
    } else {
        eprintln!("[entry384 skip] pipeline_stats: adapter lacks pipelineStatisticsQuery");
    }

    if ts_bits > 0 {
        let trb = find_rb(&out.readback_buffers, ID_TS_RB);
        let t0 = u64::from_le_bytes(trb[0..8].try_into().unwrap());
        let t1 = u64::from_le_bytes(trb[8..16].try_into().unwrap());
        let t2 = u64::from_le_bytes(trb[16..24].try_into().unwrap());
        assert_eq!(out.resolved_queries.len(), 1);
        assert_eq!(out.resolved_queries[0].timestamps, vec![t0, t1, t2]);
        assert!(
            t1 >= t0 && t2 >= t1,
            "timestamps must be monotonic: t0={t0} t1={t1} t2={t2}"
        );
        assert!(
            t2 > t0,
            "expected non-zero GPU span t2 > t0: t0={t0} t2={t2}"
        );
        let ms = ticks_to_ms(t0, t2, ts_freq, ts_bits);
        assert!(ms.is_finite() && ms > 0.0, "invalid elapsed ms={ms}");
        eprintln!(
            "[entry384] timestamps: bits={ts_bits} freq={ts_freq} t=[{t0}, {t1}, {t2}] elapsed={ms:.6}ms"
        );
    } else {
        eprintln!("[entry384 skip] timestamps: adapter lacks direct timestamps");
    }

    if env.supports_cond {
        let p = pitch as usize;
        assert_eq!(
            read_rgba8(find_rb(&out.readback_buffers, ID_PRED_EQ0_SKIP), p, 2, 8),
            [255, 0, 0, 255],
            "EQUAL_ZERO on occluded query (0) must skip"
        );
        assert_eq!(
            read_rgba8(find_rb(&out.readback_buffers, ID_PRED_EQ0_DRAW), p, 2, 8),
            [0, 255, 0, 255],
            "EQUAL_ZERO on visible query (128) must draw"
        );
        assert_eq!(
            read_rgba8(find_rb(&out.readback_buffers, ID_PRED_NE0_SKIP), p, 2, 8),
            [255, 0, 0, 255],
            "NOT_EQUAL_ZERO on visible query (128) must skip"
        );
        assert_eq!(
            read_rgba8(find_rb(&out.readback_buffers, ID_PRED_NE0_DRAW), p, 2, 8),
            [0, 255, 0, 255],
            "NOT_EQUAL_ZERO on occluded query (0) must draw"
        );
    } else {
        eprintln!("[entry384 skip] predication: adapter lacks VK_EXT_conditional_rendering");
    }

    eprintln!(
        "[entry384] queries_pred PASS on `{}`: occ=({occ_vis},{occ_hid}) bin=({bin_vis},{bin_hid})",
        env.device_name
    );
    env.exec.destroy_query_heap(QH_OCC);
    if has_stats {
        env.exec.destroy_query_heap(QH_STATS);
    }
    if ts_bits > 0 {
        env.exec.destroy_query_heap(QH_TS);
    }
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 3. Cross-Queue Async Compute -> Direct Graphics -> Copy Queue Fence Handoff
// ============================================================================

#[test]
fn entry384_cross_queue_compute_to_graphics_to_copy_sync() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("cross_queue") else {
        return;
    };

    let cs_hlsl = r#"
        cbuffer SeedCB : register(b0) {
            uint u_seed;
            uint u_pad0;
            uint u_pad1;
            uint u_pad2;
        };
        RWStructuredBuffer<float4> u_palette : register(u0);

        [numthreads(4, 1, 1)]
        void CS_GenPalette(uint3 tid : SV_DispatchThreadID) {
            uint i = tid.x;
            float r = float((u_seed + i * 37u) & 255u) / 255.0f;
            float g = float((u_seed * 3u + i * 71u) & 255u) / 255.0f;
            float b = float((u_seed * 7u + i * 113u) & 255u) / 255.0f;
            u_palette[i] = float4(r, g, b, 1.0f);
        }
    "#;

    let vs_hlsl = r#"
        struct VSOut {
            float4 pos : SV_Position;
        };
        VSOut VS_Full(uint vid : SV_VertexID) {
            VSOut o;
            float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
            o.pos = float4(p, 0.0f, 1.0f);
            return o;
        }
    "#;

    let ps_hlsl = r#"
        StructuredBuffer<float4> g_palette : register(t0);
        float4 PS_Shade(float4 pos : SV_Position) : SV_Target0 {
            // Divide 16px width into 4 vertical bands indexed 0..3.
            uint band = min(uint(pos.x) / 4u, 3u);
            return g_palette[band];
        }
    "#;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "e384_xq_cs.hlsl",
        cs_hlsl,
        "CS_GenPalette",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e384_xq_vs.hlsl",
        vs_hlsl,
        "VS_Full",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e384_xq_ps.hlsl",
        ps_hlsl,
        "PS_Shade",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_cb = find_binding(&cs_b, 0, 0);
    let cs_u0 = find_binding(&cs_b, 4, 0);
    let ps_t0 = find_binding(&ps_b, 2, 0);

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 38460,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let gfx_pso = make_gfx_pso(
        38461,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
        0,
    );

    let w = 16u32;
    let h = 4u32;
    let pitch = 256u32;
    let rb_sz = usize::try_from(pitch * h).unwrap();

    const ID_SEED_CB: u64 = 38470;
    const ID_PALETTE: u64 = 38471;
    const ID_RT: u64 = 38472;
    const ID_RB: u64 = 38473;
    const FENCE_ID: u64 = 38480;

    let resources = vec![
        buffer_spec(ID_SEED_CB, 256, true, false),
        buffer_spec(ID_PALETTE, 64, false, false),
        tex2d_spec(ID_RT, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        buffer_spec(ID_RB, u64::from(pitch * h), false, true),
    ];

    env.exec.create_fence(FENCE_ID, 0).expect("create fence");

    let mut expected_val = 0u64;
    for iter in 0u32..8 {
        let seed = 17u32 + iter * 53;
        let seed_bytes = u32s_to_bytes(&[seed, 0, 0, 0]);
        let f_cmp = expected_val + 1;
        let f_gfx = expected_val + 2;
        let f_copy = expected_val + 3;
        let wait_prev: Vec<(u64, u64)> = if expected_val == 0 {
            Vec::new()
        } else {
            vec![(FENCE_ID, expected_val)]
        };

        let cmp_cmds = vec![D3d12ExecCommand::Dispatch {
            pso_id: cmp_pso.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_cb.spirv_binding,
                    kind: cs_cb.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: ID_SEED_CB,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_u0.spirv_binding,
                    kind: cs_u0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ID_PALETTE,
                        offset: 0,
                        size: 64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        }];
        let gfx_cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: ID_RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: gfx_pso.id,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: ps_t0.spirv_binding,
                    kind: ps_t0.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT | SHADER_STAGE_VERTEX_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ID_PALETTE,
                        offset: 0,
                        size: 64,
                    },
                }],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ];
        let copy_cmds = vec![D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: pitch,
            width: w,
            height: h,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        }];

        // Submit Compute -> Direct -> Copy strictly via timeline fences without intermediate CPU waits.
        env.exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Compute,
                &resources,
                &[(ID_SEED_CB, &seed_bytes)],
                &[],
                &[],
                std::slice::from_ref(&cmp_pso),
                &cmp_cmds,
                &wait_prev,
                &[(FENCE_ID, f_cmp)],
                false,
                None,
            )
            .expect("compute queue submit");

        env.exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Direct,
                &[],
                &[],
                &[],
                std::slice::from_ref(&gfx_pso),
                &[],
                &gfx_cmds,
                &[(FENCE_ID, f_cmp)],
                &[(FENCE_ID, f_gfx)],
                false,
                None,
            )
            .expect("direct queue submit");

        let copy_out = env
            .exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Copy,
                &[],
                &[],
                &[(ID_RB, rb_sz)],
                &[],
                &[],
                &copy_cmds,
                &[(FENCE_ID, f_gfx)],
                &[(FENCE_ID, f_copy)],
                true,
                None,
            )
            .expect("copy queue submit");

        let done = env
            .exec
            .fence_completed_value(FENCE_ID)
            .expect("fence value");
        assert!(
            done >= f_copy,
            "iter {iter}: expected fence >= {f_copy}, got {done}"
        );

        let rb = find_rb(&copy_out.readback_buffers, ID_RB);
        for band in 0u32..4 {
            let expected = [
                ((seed + band * 37) & 255) as u8,
                ((seed * 3 + band * 71) & 255) as u8,
                ((seed * 7 + band * 113) & 255) as u8,
                255u8,
            ];
            let actual = read_rgba8(rb, pitch as usize, (band * 4 + 2) as usize, 2);
            for c in 0..4 {
                assert!(
                    actual[c].abs_diff(expected[c]) <= 1,
                    "iter {iter} band {band} mismatch: actual={actual:?} expected={expected:?}"
                );
            }
        }
        expected_val = f_copy;
    }

    eprintln!(
        "[entry384] cross_queue Compute->Direct->Copy PASS on `{}`: 8/8 iterations exact (final fence={})",
        env.device_name, expected_val
    );
    env.exec.destroy_fence(FENCE_ID);
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 4. Predicated DispatchMesh (OP_EQUAL_ZERO & OP_NOT_EQUAL_ZERO)
// ============================================================================

#[test]
fn entry384_predicated_dispatch_mesh_gpu_driven() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("pred_mesh") else {
        return;
    };
    if !env.supports_mesh {
        eprintln!("[entry384 skip] pred_mesh: adapter lacks VK_EXT_mesh_shader");
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }
    if !env.supports_cond {
        eprintln!("[entry384 skip] pred_mesh: adapter lacks VK_EXT_conditional_rendering");
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let ms_hlsl = r#"
        struct VertOut {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };
        [outputtopology("triangle")]
        [numthreads(1, 1, 1)]
        void MS_Quad(out vertices VertOut verts[4], out indices uint3 tris[2]) {
            SetMeshOutputCounts(4u, 2u);
            float4 col = float4(0.0f, 1.0f, 0.5f, 1.0f);
            VertOut v0; v0.pos = float4(-1.0f, -1.0f, 0.0f, 1.0f); v0.color = col;
            VertOut v1; v1.pos = float4( 1.0f, -1.0f, 0.0f, 1.0f); v1.color = col;
            VertOut v2; v2.pos = float4( 1.0f,  1.0f, 0.0f, 1.0f); v2.color = col;
            VertOut v3; v3.pos = float4(-1.0f,  1.0f, 0.0f, 1.0f); v3.color = col;
            verts[0] = v0; verts[1] = v1; verts[2] = v2; verts[3] = v3;
            tris[0] = uint3(0u, 1u, 2u); tris[1] = uint3(0u, 2u, 3u);
        }
    "#;
    let ps_hlsl = r#"
        struct PSIn { float4 color : COLOR0; float4 pos : SV_Position; };
        float4 PS_Pass(PSIn i) : SV_Target0 { return i.color; }
    "#;
    let (ms_spv, ms_b) = compile_hlsl_stage(
        "e384_pm_ms.hlsl",
        ms_hlsl,
        "MS_Quad",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e384_pm_ps.hlsl",
        ps_hlsl,
        "PS_Pass",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let pso = make_mesh_pso(38490, ms_spv, ps_spv, merge_bindings(&[&ms_b, &ps_b]));

    let w = 8u32;
    let h = 8u32;
    let pitch = 256u32;
    let rb_sz = usize::try_from(pitch * h).unwrap();
    let resources = vec![
        tex2d_spec(38491, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        buffer_spec(38492, 64, true, false),
        buffer_spec(38493, u64::from(pitch * h), false, true),
        buffer_spec(38494, u64::from(pitch * h), false, true),
        buffer_spec(38495, u64::from(pitch * h), false, true),
        buffer_spec(38496, u64::from(pitch * h), false, true),
    ];
    // pred_buf: offset 0 = 0 (u64), offset 8 = 1 (u64)
    let pred_bytes = u32s_to_bytes(&[0, 0, 1, 0]);
    let cases = [
        (
            0u64,
            D3D12_PREDICATION_OP_EQUAL_ZERO,
            38493u64,
            [255, 0, 0, 255],
        ),
        (
            8u64,
            D3D12_PREDICATION_OP_EQUAL_ZERO,
            38494u64,
            [0, 255, 128, 255],
        ),
        (
            8u64,
            D3D12_PREDICATION_OP_NOT_EQUAL_ZERO,
            38495u64,
            [255, 0, 0, 255],
        ),
        (
            0u64,
            D3D12_PREDICATION_OP_NOT_EQUAL_ZERO,
            38496u64,
            [0, 255, 128, 255],
        ),
    ];

    let mut cmds = Vec::new();
    for (off, op, rb_id, _) in cases {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: 38491,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(38491, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, w as f32, h as f32, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[
            0, 0, w as i32, h as i32,
        ]]));
        cmds.push(D3d12ExecCommand::SetPredication {
            buffer_res_id: 38492,
            offset: off,
            op,
        });
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: pso.id,
            bindings: Vec::new(),
            x: 1,
            y: 1,
            z: 1,
        });
        cmds.push(D3d12ExecCommand::SetPredication {
            buffer_res_id: 0,
            offset: 0,
            op: 0,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: pitch,
            width: w,
            height: h,
            src_tex_id: 38491,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let out = env
        .exec
        .execute_batch(
            &resources,
            &[(38492, &pred_bytes)],
            &[
                (38493, rb_sz),
                (38494, rb_sz),
                (38495, rb_sz),
                (38496, rb_sz),
            ],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry384 predicated mesh batch");

    for (off, op, rb_id, expected) in cases {
        let actual = read_rgba8(find_rb(&out.readback_buffers, rb_id), pitch as usize, 4, 4);
        for c in 0..4 {
            assert!(
                actual[c].abs_diff(expected[c]) <= 1,
                "pred_mesh off={off} op={op}: actual={actual:?} expected={expected:?}"
            );
        }
    }

    eprintln!(
        "[entry384] pred_mesh PASS on `{}`: EQUAL_ZERO + NOT_EQUAL_ZERO verified",
        env.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}
