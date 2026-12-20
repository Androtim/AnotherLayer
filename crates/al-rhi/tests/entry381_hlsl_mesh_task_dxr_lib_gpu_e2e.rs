//! Entry #381: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for Entry #380
//! pure-Rust DX12 Ultimate HLSL -> SPIR-V 1.5 compilation:
//! - Mesh Shaders (`ms_6_5` -> `MeshEXT`) + Pixel Shader (`ps_5_0`)
//! - Amplification/Task Shaders (`as_6_5` -> `TaskEXT`) dispatching payload to Mesh Shader
//! - DXR 1.0/1.1 Shader Libraries (`lib_6_5` -> `RayGenerationKHR`, `ClosestHitKHR`,
//!   `MissKHR`, `AnyHitKHR`) executing `TraceRay` against a live BLAS + TLAS.
//!
//! Also checks that unsupported `[shader("intersection")]` in Entry #380 returns a clean
//! HLSL diagnostic instead of panicking or emitting invalid SPIR-V.
//!
//! On adapters lacking `VK_EXT_mesh_shader`, `taskShader`, or `VK_KHR_ray_tracing_pipeline`,
//! the corresponding test skips gracefully while still testing everything supported.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecGraphicsPsoSpec,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecRtAsInputs, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec,
    D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord, AS_SPIRV_BINDING_OFFSET,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, CompiledHlslSpirv,
    DxbcBindingKind, DxbcSpirvBinding, HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_TASK_BIT_EXT: u32 = 0x40;
const SHADER_STAGE_MESH_BIT_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry381_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: al_rhi::vulkan::VulkanAdapterInfo,
    supports_mesh: bool,
    supports_task: bool,
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry381 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_task = vk_dev.supports_task_shader();
    eprintln!(
        "[entry381] {label}: adapter=`{}` vendor=0x{:04x} mesh={} task={} rt_pipe={} rt_handle_sz={} rt_handle_align={} rt_base_align={}",
        info.device_name,
        info.vendor_id,
        supports_mesh,
        supports_task,
        info.capabilities.ray_tracing_pipeline,
        info.rt_shader_group_handle_size,
        info.rt_shader_group_handle_alignment,
        info.rt_shader_group_base_alignment,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_mesh,
        supports_task,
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
) -> (CompiledHlslSpirv, Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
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
    assert_eq!(
        compiled.spirv.words[1], SPIRV_VERSION_1_5,
        "{label}: expected SPIR-V 1.5 header"
    );
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: pre-opt validate_spirv failed: {e}"));
    let (mut opt_words, _stats) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label}: spv_opt failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{label}: post-opt validate_spirv failed: {e}"));
    if binding_offset != 0 {
        shift_spirv_bindings(&mut opt_words, binding_offset);
    }
    let exec_bindings = to_exec_bindings(&compiled.bindings, binding_offset);
    (compiled, opt_words, exec_bindings)
}

fn make_mesh_pso_spec(
    id: u64,
    as_spirv: Option<Vec<u32>>,
    ms_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: Vec::new(),
        gs_spirv: None,
        as_spirv,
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

fn identity_tlas_instance_bytes(mask: u32, custom_index: u32, sbt_offset: u32) -> [u8; 64] {
    let mut inst = [0u8; 64];
    for (i, val) in [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ]
    .iter()
    .enumerate()
    {
        inst[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let custom_and_mask = (custom_index & 0x00FF_FFFF) | ((mask & 0xFF) << 24);
    inst[48..52].copy_from_slice(&custom_and_mask.to_le_bytes());
    // sbt_offset (24 bits) | flags (8 bits)
    inst[52..56].copy_from_slice(&(sbt_offset & 0x00FF_FFFF).to_le_bytes());
    inst
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_rgba8_pixel(buf: &[u8], row_pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * row_pitch + x * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn read_rgba32f_pixel(buf: &[u8], row_pitch: usize, x: usize, y: usize) -> [f32; 4] {
    let off = y * row_pitch + x * 16;
    [
        f32::from_le_bytes(buf[off..off + 4].try_into().unwrap()),
        f32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()),
        f32::from_le_bytes(buf[off + 8..off + 12].try_into().unwrap()),
        f32::from_le_bytes(buf[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn assert_rgba8_near(actual: [u8; 4], expected: [u8; 4], tol: u8, ctx: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{ctx}: channel {c} mismatch actual={actual:?} expected={expected:?} (diff={diff} > tol={tol})"
        );
    }
}

fn assert_f32_near(actual: f32, expected: f32, tol: f32, ctx: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol && actual.is_finite(),
        "{ctx}: actual={actual} expected={expected} (diff={diff} > tol={tol})"
    );
}

// ============================================================================
// 1. Standalone HLSL Mesh Shader (ms_6_5) + Pixel Shader (ps_5_0)
// ============================================================================

#[test]
fn entry381_hlsl_mesh_shader_standalone_rgba8() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("mesh_standalone") else {
        return;
    };
    if !env.supports_mesh {
        eprintln!("[entry381 skip] mesh_standalone: adapter lacks VK_EXT_mesh_shader");
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    // Emits a colored quad on the left half of NDC (x in [-1.0, 0.0], y in [-1.0, 1.0])
    // using a cbuffer tint (b0) and vertex output COLOR0, plus a 3rd triangle on the
    // right half that is culled via per-primitive SV_CullPrimitive = true.
    let ms_hlsl = r#"
        cbuffer MeshCB : register(b0) {
            float4 u_tint;
        };

        struct VertOut {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };

        struct PrimOut {
            bool cull : SV_CullPrimitive;
        };

        [outputtopology("triangle")]
        [numthreads(32, 1, 1)]
        void MS_Main(
            uint gtid : SV_GroupThreadID,
            out vertices VertOut verts[6],
            out indices uint3 tris[3],
            out primitives PrimOut prims[3]
        ) {
            SetMeshOutputCounts(6u, 3u);
            if (gtid == 0u) {
                VertOut v0; v0.pos = float4(-1.0f, -1.0f, 0.0f, 1.0f); v0.color = u_tint;
                VertOut v1; v1.pos = float4( 0.0f, -1.0f, 0.0f, 1.0f); v1.color = u_tint;
                VertOut v2; v2.pos = float4( 0.0f,  1.0f, 0.0f, 1.0f); v2.color = u_tint;
                VertOut v3; v3.pos = float4(-1.0f,  1.0f, 0.0f, 1.0f); v3.color = u_tint;
                // Right-half triangle whose primitive will be culled via SV_CullPrimitive.
                VertOut v4; v4.pos = float4( 0.0f, -1.0f, 0.0f, 1.0f); v4.color = float4(1.0f, 1.0f, 0.0f, 1.0f);
                VertOut v5; v5.pos = float4( 1.0f,  1.0f, 0.0f, 1.0f); v5.color = float4(1.0f, 1.0f, 0.0f, 1.0f);

                verts[0] = v0;
                verts[1] = v1;
                verts[2] = v2;
                verts[3] = v3;
                verts[4] = v4;
                verts[5] = v5;

                tris[0] = uint3(0u, 1u, 2u);
                tris[1] = uint3(0u, 2u, 3u);
                tris[2] = uint3(4u, 2u, 5u);

                prims[0].cull = false;
                prims[1].cull = false;
                prims[2].cull = true;
            }
        }
    "#;

    // Note: Entry #380 dx12u_spirv.rs assigns Location 0 to the first non-builtin mesh vertex
    // output (COLOR0), while SM5 ps_5_0 assigns Location = ISGN register index. Putting COLOR0
    // before SV_Position (or omitting SV_Position) binds COLOR0 to Location 0 in both stages.
    // The Location mismatch when SV_Position precedes COLOR0 is documented in Entry #381 devlog.
    let ps_hlsl = r#"
        struct PSIn {
            float4 color : COLOR0;
            float4 pos : SV_Position;
        };

        float4 PS_Main(PSIn i) : SV_Target0 {
            return i.color;
        }
    "#;

    let (_, ms_spirv, ms_bindings) = compile_hlsl_stage(
        "entry381_ms.hlsl",
        ms_hlsl,
        "MS_Main",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (_, ps_spirv, ps_bindings) = compile_hlsl_stage(
        "entry381_ps.hlsl",
        ps_hlsl,
        "PS_Main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let all_bindings = merge_bindings(&[&ms_bindings, &ps_bindings]);
    let cb_binding = find_binding(&ms_bindings, 0, 0);

    let w = 16u32;
    let h = 16u32;
    let row_pitch = 256u32;
    let rt_id = 38101u64;
    let rb_id = 38102u64;
    let cb_id = 38103u64;

    let pso_spec = make_mesh_pso_spec(38104, None, ms_spirv, ps_spirv, all_bindings);
    let resources = vec![
        D3d12ExecResourceSpec {
            id: rt_id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: rb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(row_pitch * h),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: cb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
    ];

    // Orange-red tint from cbuffer b0.
    let cb_bytes = f32s_to_bytes(&[1.0, 0.25, 0.0, 1.0]);
    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::DispatchMesh {
            pso_id: pso_spec.id,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cb_binding.spirv_binding,
                kind: cb_binding.kind,
                stages: SHADER_STAGE_MESH_BIT_EXT | SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: cb_id,
                    offset: 0,
                    size: 256,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[(cb_id, cb_bytes.as_slice())],
            &[(rb_id, (row_pitch * h) as usize)],
            &[pso_spec],
            &[],
            &cmds,
            None,
        )
        .expect("entry381 standalone HLSL mesh shader batch");

    let buf = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == rb_id)
        .expect("readback buffer")
        .1;

    let left_px = read_rgba8_pixel(buf, row_pitch as usize, 3, 8);
    let right_px = read_rgba8_pixel(buf, row_pitch as usize, 12, 8);
    eprintln!("[entry381] mesh_standalone: left={left_px:?} right={right_px:?}");

    // Left half covered by uncullled quad tinted by cbuffer (1.0, 0.25, 0.0, 1.0).
    assert_rgba8_near(left_px, [255, 64, 0, 255], 2, "mesh quad interior");
    // Right half remains clear blue because primitive 2 was culled by SV_CullPrimitive.
    assert_rgba8_near(right_px, [0, 0, 255, 255], 1, "culled primitive area");

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 2. HLSL Amplification Shader (as_6_5) -> Mesh Shader (ms_6_5) Payload
// ============================================================================

#[test]
fn entry381_hlsl_amplification_to_mesh_payload_rgba8() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("as_ms_payload") else {
        return;
    };
    if !env.supports_task {
        eprintln!("[entry381 skip] as_ms_payload: adapter lacks VK_EXT_mesh_shader taskShader");
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    // Amplification shader reads cbuffer b0 and populates TaskPayload for 2 mesh workgroups:
    //   gid=0 -> left quadrant colored green
    //   gid=1 -> right quadrant colored magenta
    // Mesh shader receives `in payload TaskPayload payload`, positions a quad from payload.bounds,
    // and passes payload.colors[gid] to the pixel shader.
    let as_hlsl = r#"
        cbuffer TaskCB : register(b0) {
            float4 u_leftColor;
            float4 u_rightColor;
            uint u_groupCount;
        };

        struct TaskPayload {
            float4 colors[2];
            float4 xRanges[2];
        };

        groupshared TaskPayload s_payload;

        [numthreads(1, 1, 1)]
        void AS_Main(uint gtid : SV_GroupThreadID) {
            if (gtid == 0u) {
                s_payload.colors[0] = u_leftColor;
                s_payload.colors[1] = u_rightColor;
                s_payload.xRanges[0] = float4(-0.9f, -0.1f, -0.8f, 0.8f);
                s_payload.xRanges[1] = float4( 0.1f,  0.9f, -0.8f, 0.8f);
            }
            GroupMemoryBarrierWithGroupSync();
            DispatchMesh(u_groupCount, 1u, 1u, s_payload);
        }
    "#;

    let ms_hlsl = r#"
        struct TaskPayload {
            float4 colors[2];
            float4 xRanges[2];
        };

        struct VertOut {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };

        [outputtopology("triangle")]
        [numthreads(1, 1, 1)]
        void MS_FromTask(
            uint gid : SV_GroupID,
            in payload TaskPayload payload,
            out vertices VertOut verts[4],
            out indices uint3 tris[2]
        ) {
            SetMeshOutputCounts(4u, 2u);
            float4 r = payload.xRanges[gid];
            float4 c = payload.colors[gid];
            VertOut v0; v0.pos = float4(r.x, r.z, 0.0f, 1.0f); v0.color = c;
            VertOut v1; v1.pos = float4(r.y, r.z, 0.0f, 1.0f); v1.color = c;
            VertOut v2; v2.pos = float4(r.y, r.w, 0.0f, 1.0f); v2.color = c;
            VertOut v3; v3.pos = float4(r.x, r.w, 0.0f, 1.0f); v3.color = c;
            verts[0] = v0;
            verts[1] = v1;
            verts[2] = v2;
            verts[3] = v3;
            tris[0] = uint3(0u, 1u, 2u);
            tris[1] = uint3(0u, 2u, 3u);
        }
    "#;

    let ps_hlsl = r#"
        struct PSIn {
            float4 color : COLOR0;
            float4 pos : SV_Position;
        };

        float4 PS_Pass(PSIn i) : SV_Target0 {
            return i.color;
        }
    "#;

    let (_, as_spirv, as_bindings) = compile_hlsl_stage(
        "entry381_as.hlsl",
        as_hlsl,
        "AS_Main",
        "as_6_5",
        ShaderStage::Amplification,
        AS_SPIRV_BINDING_OFFSET,
    );
    let (_, ms_spirv, ms_bindings) = compile_hlsl_stage(
        "entry381_ms_task.hlsl",
        ms_hlsl,
        "MS_FromTask",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (_, ps_spirv, ps_bindings) = compile_hlsl_stage(
        "entry381_ps_task.hlsl",
        ps_hlsl,
        "PS_Pass",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let all_bindings = merge_bindings(&[&as_bindings, &ms_bindings, &ps_bindings]);
    let task_cb = find_binding(&as_bindings, 0, 0);

    let w = 32u32;
    let h = 16u32;
    let row_pitch = 256u32;
    let rt_id = 38111u64;
    let rb_id = 38112u64;
    let cb_id = 38113u64;

    let pso_spec = make_mesh_pso_spec(38114, Some(as_spirv), ms_spirv, ps_spirv, all_bindings);
    let resources = vec![
        D3d12ExecResourceSpec {
            id: rt_id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: rb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(row_pitch * h),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: cb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
    ];

    let mut cb_bytes = f32s_to_bytes(&[
        0.0, 1.0, 0.0, 1.0, // u_leftColor = green
        1.0, 0.0, 1.0, 1.0, // u_rightColor = magenta
    ]);
    cb_bytes.extend_from_slice(&2u32.to_le_bytes()); // u_groupCount = 2

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::DispatchMesh {
            pso_id: pso_spec.id,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: task_cb.spirv_binding,
                kind: task_cb.kind,
                stages: SHADER_STAGE_TASK_BIT_EXT
                    | SHADER_STAGE_MESH_BIT_EXT
                    | SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: cb_id,
                    offset: 0,
                    size: 256,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[(cb_id, cb_bytes.as_slice())],
            &[(rb_id, (row_pitch * h) as usize)],
            &[pso_spec],
            &[],
            &cmds,
            None,
        )
        .expect("entry381 AS+MS+PS payload batch");

    let buf = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == rb_id)
        .expect("readback buffer")
        .1;

    let left_px = read_rgba8_pixel(buf, row_pitch as usize, 8, 8);
    let mid_px = read_rgba8_pixel(buf, row_pitch as usize, 16, 8);
    let right_px = read_rgba8_pixel(buf, row_pitch as usize, 24, 8);
    eprintln!("[entry381] as_ms_payload: left={left_px:?} mid={mid_px:?} right={right_px:?}");

    assert_rgba8_near(left_px, [0, 255, 0, 255], 1, "AS->MS gid=0 green quad");
    assert_rgba8_near(mid_px, [0, 0, 0, 255], 1, "gap between AS->MS quads");
    assert_rgba8_near(right_px, [255, 0, 255, 255], 1, "AS->MS gid=1 magenta quad");

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 3. HLSL DXR Shader Library (lib_6_5): RayGen + ClosestHit + Miss
// ============================================================================

#[test]
fn entry381_hlsl_dxr_lib_trace_ray_storage_image() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("dxr_lib_basic") else {
        return;
    };
    let info = env.info.clone();
    if !info.capabilities.ray_tracing_pipeline {
        eprintln!(
            "[entry381 skip] dxr_lib_basic: adapter `{}` lacks VK_KHR_ray_tracing_pipeline",
            info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let lib_hlsl = r#"
        cbuffer CameraCB : register(b0) {
            float4 u_missColor;
        };

        RaytracingAccelerationStructure g_scene : register(t0);
        RWTexture2D<float4> g_output : register(u0);

        struct RayPayload {
            float4 color;
            float hitT;
            uint hit;
        };

        [shader("raygeneration")]
        void RayGenMain() {
            uint3 idx = DispatchRaysIndex();
            uint3 dim = DispatchRaysDimensions();
            float2 uv = (float2(idx.xy) + 0.5f) / float2(dim.xy);

            RayDesc ray;
            // Trace straight along +Z from (uv.x * 2, uv.y * 2, 0).
            ray.Origin = float3(uv.x * 2.0f, uv.y * 2.0f, 0.0f);
            ray.Direction = float3(0.0f, 0.0f, 1.0f);
            ray.TMin = 0.01f;
            ray.TMax = 10.0f;

            RayPayload payload;
            payload.color = float4(0.0f, 0.0f, 0.0f, 0.0f);
            payload.hitT = -1.0f;
            payload.hit = 0u;

            TraceRay(
                g_scene,
                RAY_FLAG_FORCE_OPAQUE,
                0xFFu,
                0u,
                1u,
                0u,
                ray,
                payload
            );
            g_output[idx.xy] = payload.color;
        }

        [shader("closesthit")]
        void ClosestHitMain(
            inout RayPayload payload,
            in BuiltInTriangleIntersectionAttributes attr
        ) {
            float t = RayTCurrent();
            // Store (bary.x, bary.y, hitT, 1.0) so we verify exact intersection attributes and t.
            payload.color = float4(attr.barycentrics.x, attr.barycentrics.y, t, 1.0f);
            payload.hitT = t;
            payload.hit = 1u;
        }

        [shader("miss")]
        void MissMain(inout RayPayload payload) {
            payload.color = u_missColor;
            payload.hitT = -1.0f;
            payload.hit = 0u;
        }
    "#;

    let (_, rg_spirv, rg_bindings) = compile_hlsl_stage(
        "entry381_dxr.hlsl",
        lib_hlsl,
        "RayGenMain",
        "lib_6_5",
        ShaderStage::RayGeneration,
        0,
    );
    let (_, ch_spirv, ch_bindings) = compile_hlsl_stage(
        "entry381_dxr.hlsl",
        lib_hlsl,
        "ClosestHitMain",
        "lib_6_5",
        ShaderStage::ClosestHit,
        0,
    );
    let (_, ms_spirv, ms_bindings) = compile_hlsl_stage(
        "entry381_dxr.hlsl",
        lib_hlsl,
        "MissMain",
        "lib_6_5",
        ShaderStage::Miss,
        0,
    );

    let pso_spec = D3d12ExecRtPsoSpec {
        id: 38120,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RayGenMain".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg_spirv,
                bindings: rg_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "MissMain".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: ms_spirv,
                bindings: ms_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "ClosestHitMain".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch_spirv,
                bindings: ch_bindings.clone(),
            },
        ],
        hit_groups: vec![D3d12ExecRtHitGroupSpec {
            name: "TriHitGroup".to_owned(),
            group_type: 0,
            closest_hit_export: Some("ClosestHitMain".to_owned()),
            any_hit_export: None,
            intersection_export: None,
        }],
        max_recursion_depth: 1,
    };

    let handles = env
        .exec
        .ensure_rt_pso(&pso_spec)
        .expect("ensure_rt_pso for HLSL lib_6_5");

    let align = SbtAlignment::from_adapter_props(
        info.rt_shader_group_handle_size,
        info.rt_shader_group_handle_alignment,
        info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["RayGenMain"]),
        &[SbtRecord::handle_only(&handles["MissMain"])],
        &[SbtRecord::handle_only(&handles["TriHitGroup"])],
        &[],
    )
    .expect("pack SBT buffer");

    // 1 triangle in z = 1.5 plane covering x + y <= 1.2 (for rays with origin in [0, 2] x [0, 2]).
    let verts = [0.0f32, 0.0, 1.5, 1.2, 0.0, 1.5, 0.0, 1.2, 1.5];
    let vb_bytes = f32s_to_bytes(&verts);
    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: 38121,
        vertex_offset: 0,
        vertex_count: 3,
        vertex_stride: 12,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];
    let blas_info = env
        .exec
        .query_rt_as_prebuild_info(false, &tri_spec, 0)
        .expect("BLAS prebuild");
    let tlas_info = env
        .exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("TLAS prebuild");

    let inst_bytes = identity_tlas_instance_bytes(0xFF, 0, 0).to_vec();
    let cb_bytes = f32s_to_bytes(&[0.1, 0.3, 0.9, 1.0]); // u_missColor

    let w = 8u32;
    let h = 8u32;
    let row_pitch = 256u32; // >= 8 * 16 = 128 bytes
    let vb_id = 38121u64;
    let blas_id = 38122u64;
    let tlas_id = 38123u64;
    let scratch_id = 38124u64;
    let inst_id = 38125u64;
    let sbt_id = 38126u64;
    let cb_id = 38127u64;
    let out_img_id = 38128u64;
    let rb_id = 38129u64;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: vb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: blas_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: tlas_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: tlas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: scratch_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info
                    .scratch_data_size_bytes
                    .max(tlas_info.scratch_data_size_bytes)
                    .max(65536),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: inst_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: sbt_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: sbt_layout.total_bytes.max(256),
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: cb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: out_img_id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: rb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(row_pitch * h),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let all_bindings = merge_bindings(&[&rg_bindings, &ch_bindings, &ms_bindings]);
    let tlas_b = find_binding(&all_bindings, 11, 0);
    let out_b = find_binding(&all_bindings, 10, 0);
    let cb_b = find_binding(&all_bindings, 0, 0);

    let bound_slots = vec![
        D3d12ExecBoundSlot {
            spirv_binding: tlas_b.spirv_binding,
            kind: tlas_b.kind,
            stages: SHADER_STAGE_ALL_RT_KHR,
            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: tlas_id,
                offset: 0,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: out_b.spirv_binding,
            kind: out_b.kind,
            stages: SHADER_STAGE_ALL_RT_KHR,
            payload: D3d12ExecResolvedBinding::StorageImage {
                resource_id: out_img_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                view_dimension: 4,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: cb_b.spirv_binding,
            kind: cb_b.kind,
            stages: SHADER_STAGE_ALL_RT_KHR,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: cb_id,
                offset: 0,
                size: 256,
            },
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: blas_id,
            dst_offset: 0,
            scratch_res_id: scratch_id,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: tlas_id,
            dst_offset: 0,
            scratch_res_id: scratch_id,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: inst_id,
                instance_buf_offset: 0,
                instance_count: 1,
                instance_blas_targets: vec![(blas_id, 0)],
            },
        },
        D3d12ExecCommand::TraceRays {
            pso_id: pso_spec.id,
            bindings: bound_slots,
            raygen: sbt_layout.raygen.to_dispatch_region(sbt_id),
            miss: sbt_layout.miss.to_dispatch_region(sbt_id),
            hit_group: sbt_layout.hit_group.to_dispatch_region(sbt_id),
            callable: sbt_layout.callable.to_dispatch_region(sbt_id),
            width: w,
            height: h,
            depth: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: out_img_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[
                (vb_id, vb_bytes.as_slice()),
                (inst_id, inst_bytes.as_slice()),
                (sbt_id, sbt_bytes.as_slice()),
                (cb_id, cb_bytes.as_slice()),
            ],
            &[(rb_id, (row_pitch * h) as usize)],
            &[],
            &[],
            &cmds,
            None,
        )
        .expect("entry381 DXR lib_6_5 TraceRay batch");

    let buf = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == rb_id)
        .expect("readback buffer")
        .1;

    // Pixel (0,0): uv=(0.0625, 0.0625) -> ray origin (0.125, 0.125, 0.0), hits z=1.5 triangle.
    let hit_px = read_rgba32f_pixel(buf, row_pitch as usize, 0, 0);
    // Pixel (7,7): uv=(0.9375, 0.9375) -> ray origin (1.875, 1.875, 0.0), misses triangle.
    let miss_px = read_rgba32f_pixel(buf, row_pitch as usize, 7, 7);
    eprintln!("[entry381] dxr_lib_basic: hit(0,0)={hit_px:?} miss(7,7)={miss_px:?}");

    let exp_bary = 0.125f32 / 1.2f32;
    assert_f32_near(hit_px[0], exp_bary, 0.01, "hit bary.x");
    assert_f32_near(hit_px[1], exp_bary, 0.01, "hit bary.y");
    assert_f32_near(hit_px[2], 1.5, 0.01, "hit t");
    assert_f32_near(hit_px[3], 1.0, 0.01, "hit alpha");

    assert_f32_near(miss_px[0], 0.1, 0.005, "miss r");
    assert_f32_near(miss_px[1], 0.3, 0.005, "miss g");
    assert_f32_near(miss_px[2], 0.9, 0.005, "miss b");
    assert_f32_near(miss_px[3], 1.0, 0.005, "miss a");

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 4. HLSL DXR Shader Library (lib_6_5): AnyHit IgnoreHit & AcceptHitAndEndSearch
// ============================================================================

#[test]
fn entry381_hlsl_dxr_lib_anyhit_ignore_and_accept() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("dxr_lib_anyhit") else {
        return;
    };
    let info = env.info.clone();
    if !info.capabilities.ray_tracing_pipeline {
        eprintln!(
            "[entry381 skip] dxr_lib_anyhit: adapter `{}` lacks VK_KHR_ray_tracing_pipeline",
            info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let lib_hlsl = r#"
        cbuffer AnyHitCB : register(b0) {
            float4 u_missColor;
            float u_ignoreThreshold;
        };

        RaytracingAccelerationStructure g_scene : register(t0);
        RWTexture2D<float4> g_output : register(u0);

        struct RayPayload {
            float4 color;
            uint anyHitFlag;
        };

        [shader("raygeneration")]
        void RayGenAnyHit() {
            uint3 idx = DispatchRaysIndex();
            uint3 dim = DispatchRaysDimensions();
            float2 uv = (float2(idx.xy) + 0.5f) / float2(dim.xy);

            RayDesc ray;
            // Launch along +Z with x in [0, 2], y fixed near 0.25 so rays span x across both quads.
            ray.Origin = float3(uv.x * 2.0f, 0.25f, 0.0f);
            ray.Direction = float3(0.0f, 0.0f, 1.0f);
            ray.TMin = 0.01f;
            ray.TMax = 10.0f;

            RayPayload payload;
            payload.color = float4(0.0f, 0.0f, 0.0f, 0.0f);
            payload.anyHitFlag = 0u;

            // Do NOT force opaque so AnyHitMain executes for non-opaque BLAS geometry.
            TraceRay(
                g_scene,
                RAY_FLAG_NONE,
                0xFFu,
                0u,
                1u,
                0u,
                ray,
                payload
            );
            g_output[idx.xy] = payload.color;
        }

        [shader("anyhit")]
        void AnyHitMain(
            inout RayPayload payload,
            in BuiltInTriangleIntersectionAttributes attr
        ) {
            // Front triangle (prim 0, z=1.0): ignore hits where bary.x > u_ignoreThreshold
            // so the ray passes through to the back triangle (prim 1, z=2.0).
            if (PrimitiveIndex() == 0u && attr.barycentrics.x > u_ignoreThreshold) {
                IgnoreHit();
            }
            if (PrimitiveIndex() == 0u) {
                payload.anyHitFlag = 1u;
                AcceptHitAndEndSearch();
            }
        }

        [shader("closesthit")]
        void ClosestHitAnyHit(
            inout RayPayload payload,
            in BuiltInTriangleIntersectionAttributes attr
        ) {
            if (PrimitiveIndex() == 0u) {
                // Accepted front triangle: green (flag in B channel).
                payload.color = float4(0.0f, 1.0f, float(payload.anyHitFlag), 1.0f);
            } else {
                // Back triangle reached after IgnoreHit(): orange.
                payload.color = float4(1.0f, 0.5f, 0.0f, 1.0f);
            }
        }

        [shader("miss")]
        void MissAnyHit(inout RayPayload payload) {
            payload.color = u_missColor;
        }
    "#;

    let (_, rg_spirv, rg_bindings) = compile_hlsl_stage(
        "entry381_anyhit.hlsl",
        lib_hlsl,
        "RayGenAnyHit",
        "lib_6_5",
        ShaderStage::RayGeneration,
        0,
    );
    let (_, ah_spirv, ah_bindings) = compile_hlsl_stage(
        "entry381_anyhit.hlsl",
        lib_hlsl,
        "AnyHitMain",
        "lib_6_5",
        ShaderStage::AnyHit,
        0,
    );
    let (_, ch_spirv, ch_bindings) = compile_hlsl_stage(
        "entry381_anyhit.hlsl",
        lib_hlsl,
        "ClosestHitAnyHit",
        "lib_6_5",
        ShaderStage::ClosestHit,
        0,
    );
    let (_, ms_spirv, ms_bindings) = compile_hlsl_stage(
        "entry381_anyhit.hlsl",
        lib_hlsl,
        "MissAnyHit",
        "lib_6_5",
        ShaderStage::Miss,
        0,
    );

    let pso_spec = D3d12ExecRtPsoSpec {
        id: 38130,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RayGenAnyHit".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg_spirv,
                bindings: rg_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "MissAnyHit".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: ms_spirv,
                bindings: ms_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "ClosestHitAnyHit".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch_spirv,
                bindings: ch_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "AnyHitMain".to_owned(),
                stage: D3d12ExecRtShaderStage::AnyHit,
                spirv: ah_spirv,
                bindings: ah_bindings.clone(),
            },
        ],
        hit_groups: vec![D3d12ExecRtHitGroupSpec {
            name: "AlphaTriHitGroup".to_owned(),
            group_type: 0,
            closest_hit_export: Some("ClosestHitAnyHit".to_owned()),
            any_hit_export: Some("AnyHitMain".to_owned()),
            intersection_export: None,
        }],
        max_recursion_depth: 1,
    };

    let handles = env
        .exec
        .ensure_rt_pso(&pso_spec)
        .expect("ensure_rt_pso for HLSL lib_6_5 with AnyHit");

    let align = SbtAlignment::from_adapter_props(
        info.rt_shader_group_handle_size,
        info.rt_shader_group_handle_alignment,
        info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["RayGenAnyHit"]),
        &[SbtRecord::handle_only(&handles["MissAnyHit"])],
        &[SbtRecord::handle_only(&handles["AlphaTriHitGroup"])],
        &[],
    )
    .expect("pack SBT buffer");

    // Two overlapping non-opaque triangles:
    //   prim 0 at z = 1.0: (0,0,1), (1.5,0,1), (0,2,1)
    //   prim 1 at z = 2.0: (0,0,2), (1.5,0,2), (0,2,2)
    let verts = [
        0.0f32, 0.0, 1.0, 1.5, 0.0, 1.0, 0.0, 2.0, 1.0, // prim 0
        0.0f32, 0.0, 2.0, 1.5, 0.0, 2.0, 0.0, 2.0, 2.0, // prim 1
    ];
    let vb_bytes = f32s_to_bytes(&verts);
    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: 38131,
        vertex_offset: 0,
        vertex_count: 6,
        vertex_stride: 12,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: false,
    }];
    let blas_info = env
        .exec
        .query_rt_as_prebuild_info(false, &tri_spec, 0)
        .expect("BLAS prebuild");
    let tlas_info = env
        .exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("TLAS prebuild");

    let inst_bytes = identity_tlas_instance_bytes(0xFF, 0, 0).to_vec();
    let mut cb_bytes = f32s_to_bytes(&[0.2, 0.2, 0.8, 1.0]); // u_missColor
    cb_bytes.extend_from_slice(&0.35f32.to_le_bytes()); // u_ignoreThreshold

    let w = 8u32;
    let h = 1u32;
    let row_pitch = 256u32;
    let vb_id = 38131u64;
    let blas_id = 38132u64;
    let tlas_id = 38133u64;
    let scratch_id = 38134u64;
    let inst_id = 38135u64;
    let sbt_id = 38136u64;
    let cb_id = 38137u64;
    let out_img_id = 38138u64;
    let rb_id = 38139u64;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: vb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: blas_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: tlas_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: tlas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: scratch_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info
                    .scratch_data_size_bytes
                    .max(tlas_info.scratch_data_size_bytes)
                    .max(65536),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: inst_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: sbt_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: sbt_layout.total_bytes.max(256),
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: cb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: out_img_id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: rb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(row_pitch * h),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let all_bindings = merge_bindings(&[&rg_bindings, &ah_bindings, &ch_bindings, &ms_bindings]);
    let tlas_b = find_binding(&all_bindings, 11, 0);
    let out_b = find_binding(&all_bindings, 10, 0);
    let cb_b = find_binding(&all_bindings, 0, 0);

    let bound_slots = vec![
        D3d12ExecBoundSlot {
            spirv_binding: tlas_b.spirv_binding,
            kind: tlas_b.kind,
            stages: SHADER_STAGE_ALL_RT_KHR,
            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: tlas_id,
                offset: 0,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: out_b.spirv_binding,
            kind: out_b.kind,
            stages: SHADER_STAGE_ALL_RT_KHR,
            payload: D3d12ExecResolvedBinding::StorageImage {
                resource_id: out_img_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                view_dimension: 4,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: cb_b.spirv_binding,
            kind: cb_b.kind,
            stages: SHADER_STAGE_ALL_RT_KHR,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: cb_id,
                offset: 0,
                size: 256,
            },
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: blas_id,
            dst_offset: 0,
            scratch_res_id: scratch_id,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: tlas_id,
            dst_offset: 0,
            scratch_res_id: scratch_id,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: inst_id,
                instance_buf_offset: 0,
                instance_count: 1,
                instance_blas_targets: vec![(blas_id, 0)],
            },
        },
        D3d12ExecCommand::TraceRays {
            pso_id: pso_spec.id,
            bindings: bound_slots,
            raygen: sbt_layout.raygen.to_dispatch_region(sbt_id),
            miss: sbt_layout.miss.to_dispatch_region(sbt_id),
            hit_group: sbt_layout.hit_group.to_dispatch_region(sbt_id),
            callable: sbt_layout.callable.to_dispatch_region(sbt_id),
            width: w,
            height: h,
            depth: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: out_img_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[
                (vb_id, vb_bytes.as_slice()),
                (inst_id, inst_bytes.as_slice()),
                (sbt_id, sbt_bytes.as_slice()),
                (cb_id, cb_bytes.as_slice()),
            ],
            &[(rb_id, (row_pitch * h) as usize)],
            &[],
            &[],
            &cmds,
            None,
        )
        .expect("entry381 DXR lib_6_5 AnyHit batch");

    let buf = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == rb_id)
        .expect("readback buffer")
        .1;

    let accept_px = read_rgba32f_pixel(buf, row_pitch as usize, 0, 0); // x=0.125, bary.x=0.083 <= 0.35 -> accept prim 0
    let ignore_px = read_rgba32f_pixel(buf, row_pitch as usize, 3, 0); // x=0.875, bary.x=0.583 > 0.35 -> ignore prim 0, hit prim 1
    let miss_px = read_rgba32f_pixel(buf, row_pitch as usize, 7, 0); // x=1.875 -> miss both
    eprintln!(
        "[entry381] dxr_lib_anyhit: accept(0)={accept_px:?} ignore(3)={ignore_px:?} miss(7)={miss_px:?}"
    );

    assert_f32_near(accept_px[0], 0.0, 0.01, "accept prim0 r");
    assert_f32_near(accept_px[1], 1.0, 0.01, "accept prim0 g");
    assert_f32_near(accept_px[2], 1.0, 0.01, "accept prim0 anyHitFlag");

    assert_f32_near(ignore_px[0], 1.0, 0.01, "ignore prim0 -> prim1 r");
    assert_f32_near(ignore_px[1], 0.5, 0.01, "ignore prim0 -> prim1 g");
    assert_f32_near(ignore_px[2], 0.0, 0.01, "ignore prim0 -> prim1 b");

    assert_f32_near(miss_px[0], 0.2, 0.01, "miss r");
    assert_f32_near(miss_px[1], 0.2, 0.01, "miss g");
    assert_f32_near(miss_px[2], 0.8, 0.01, "miss b");

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 5. Intersection stage clean diagnostic check (Entry #380 scope boundary)
// ============================================================================

#[test]
fn entry381_hlsl_dxr_intersection_stage_reports_unsupported_cleanly() {
    let lib_hlsl = r#"
        struct SphereAttr { float3 normal; };
        [shader("intersection")]
        void SphereIntersect() {
            SphereAttr a;
            a.normal = float3(0.0f, 1.0f, 0.0f);
            ReportHit(1.0f, 0u, a);
        }
    "#;
    let err = compile_hlsl_to_spirv(
        lib_hlsl,
        &HlslCompileOptions {
            source_name: "entry381_isect.hlsl",
            entry_point: "SphereIntersect",
            target: "lib_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("Entry #380 does not yet lower [shader(\"intersection\")]");
    assert!(
        err.message.contains("intersection"),
        "expected diagnostic mentioning intersection stage, got: {}",
        err.message
    );
}
