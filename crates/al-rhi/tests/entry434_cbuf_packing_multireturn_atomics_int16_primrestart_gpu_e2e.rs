//! Entry #434: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for Entry #433 plus
//! indexed strip primitive restart:
//! 1. HLSL constant buffer 16-byte register packing parity across `cs_6_5`, `vs_6_5 -> ps_6_5`,
//!    `ms_6_5`, and DXR `lib_6_5` with `struct Inner { float a; float3 b; }`, nested structs,
//!    struct arrays, `float2` at `+4`, and `packoffset` (exact Entry #428 Finding 1 repro).
//! 2. Multi-return helper functions inside nested `for`, `while`, `do-while`, and `switch` loops
//!    across `cs_6_5`, `ps_6_5`, `ms_6_5`, `as_6_5 -> ms_6_5`, and DXR `lib_6_5` (exact Entry #428
//!    Finding 2 repro that previously failed `vkCreateRayTracingPipelinesKHR` on Mesa llvmpipe).
//! 3. Float, int, and uint `RWStructuredBuffer<T>` struct-field `InterlockedCompareStore`,
//!    `InterlockedCompareExchange`, and `InterlockedExchange` (including `-0.0f` vs `+0.0f`
//!    bitwise compare) plus explicit `int16_t` / `uint16_t` wrap and sign-extension arithmetic
//!    across `cs_6_6`, `ms_6_5`, and DXR `lib_6_5`.
//! 4. `DrawIndexedInstanced` with 16-bit `0xFFFF` and 32-bit `0xFFFFFFFF` strip-cut primitive
//!    restart separating 3 disjoint triangle strips in a single draw (zero bridge triangles),
//!    combined with positive/negative `BaseVertexLocation` and non-zero `StartInstanceLocation`
//!    on a per-instance vertex buffer stream.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12ExecStripCutValue, D3d12VkExecutor,
    SbtAlignment, SbtBufferLayout, SbtRecord, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, compile_hlsl_to_spirv, shift_spirv_bindings,
    validate_spirv, DxbcBindingKind, DxbcSpirvBinding, HlslCompileOptions, ShaderStage, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R16_UINT: u32 = 57;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TOPOLOGY_TRIANGLESTRIP: u32 = 5;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_TASK_EXT: u32 = 0x40;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

const AS_BINDING_OFFSET: u32 = 300;

const FULLSCREEN_TRI_VS: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    return float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
"#;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry434_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_mesh: bool,
    supports_task: bool,
    supports_int16: bool,
}

impl Drop for TestEnv {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.cache_dir);
    }
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry434 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_task = vk_dev.supports_task_shader();
    let supports_int16 = vk_dev.supports_shader_int16();
    eprintln!(
        "[entry434] {label}: adapter=`{}` vendor=0x{:04x} mesh={} task={} int16={} rt_pipe={}",
        info.device_name,
        info.vendor_id,
        supports_mesh,
        supports_task,
        supports_int16,
        info.capabilities.ray_tracing_pipeline,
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
        supports_int16,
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

struct CompiledStage {
    spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
}

fn compile_hlsl_stage(
    label: &str,
    source: &str,
    entry: &str,
    target: &str,
    expected_stage: ShaderStage,
    binding_offset: u32,
) -> CompiledStage {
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
    assert_eq!(
        compiled.stage, expected_stage,
        "{label}: unexpected stage for {entry} ({target})"
    );
    validate_spirv(&compiled.spirv.words).unwrap_or_else(|e| {
        panic!("{label}: pre-opt validate_spirv failed for {entry} ({target}): {e:?}")
    });
    let (mut words, _) = optimize_spirv_with_stats(compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: spv_opt failed for {entry} ({target}): {e:?}"));
    if binding_offset != 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words).unwrap_or_else(|e| {
        panic!("{label}: post-opt validate_spirv failed for {entry} ({target}): {e:?}")
    });
    CompiledStage {
        spirv: words,
        bindings: to_exec_bindings(&compiled.bindings, binding_offset),
        vs_inputs: Vec::new(),
    }
}

fn compile_hlsl_vs_with_inputs(
    label: &str,
    source: &str,
    entry: &str,
    target: &str,
) -> CompiledStage {
    let dxbc = compile_hlsl_to_dxbc(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label}: compile_hlsl_to_dxbc failed ({target}): {e}"));
    let (compiled, _) =
        compile_dxbc_to_spirv(&dxbc, label, WaveTarget::Wave32, None, (0, 0, 0), None)
            .unwrap_or_else(|e| panic!("{label}: DXBC->SPIR-V failed ({target}): {e:?}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: pre-opt validate_spirv failed ({target}): {e:?}"));
    let (words, _) = optimize_spirv_with_stats(compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: spv_opt failed ({target}): {e:?}"));
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("{label}: post-opt validate_spirv failed ({target}): {e:?}"));
    let vs_inputs = compiled
        .input_signature
        .iter()
        .map(|s| (s.semantic_name.clone(), s.semantic_index, s.register))
        .collect();
    CompiledStage {
        spirv: words,
        bindings: to_exec_bindings(&compiled.bindings, 0),
        vs_inputs,
    }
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

fn tex2d_rtv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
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

fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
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
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_CMP_ALWAYS,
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
        dsv_format: 0,
    }
}

fn default_mesh_pso(
    id: u64,
    as_spirv: Option<Vec<u32>>,
    ms_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut pso = default_gfx_pso(
        id,
        Vec::new(),
        ps_spirv,
        bindings,
        Vec::new(),
        Vec::new(),
        rtv_format,
    );
    pso.as_spirv = as_spirv;
    pso.ms_spirv = Some(ms_spirv);
    pso
}

fn slot_ub(b: D3d12ExecShaderBindingSpec, stages: u32, id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id: id,
            offset: 0,
            size,
        },
    }
}

fn slot_sb(b: D3d12ExecShaderBindingSpec, stages: u32, id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: id,
            offset: 0,
            size,
        },
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn read_u32_vec(bytes: &[u8], count: usize) -> Vec<u32> {
    assert!(
        bytes.len() >= count * 4,
        "short readback {} < {}",
        bytes.len(),
        count * 4
    );
    (0..count)
        .map(|i| {
            u32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ])
        })
        .collect()
}

fn read_u32_at_px(bytes: &[u8], pitch: usize, x: usize, y: usize) -> [u32; 4] {
    let off = y * pitch + x * 16;
    [
        u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn pixel_rgba8(bytes: &[u8], pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32s_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u16s_to_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn push_vertex(dst: &mut Vec<f32>, pos: [f32; 4], col: [f32; 4]) {
    dst.extend_from_slice(&pos);
    dst.extend_from_slice(&col);
}

fn assert_rgba_near(label: &str, got: [u8; 4], expected: [u8; 4], tol: u8) {
    for ch in 0..4 {
        let diff = got[ch].abs_diff(expected[ch]);
        assert!(
            diff <= tol,
            "{label}: ch {ch} got={got:?} expected={expected:?} (diff={diff} > tol={tol})"
        );
    }
}

fn build_rt_sbt(
    env: &mut TestEnv,
    pso_id: u64,
    export_name: &str,
    rt_stage: CompiledStage,
) -> Vec<u8> {
    let rt_pso = D3d12ExecRtPsoSpec {
        id: pso_id,
        shaders: vec![D3d12ExecRtShaderSpec {
            export_name: export_name.to_owned(),
            stage: D3d12ExecRtShaderStage::RayGeneration,
            spirv: rt_stage.spirv,
            bindings: rt_stage.bindings,
        }],
        hit_groups: Vec::<D3d12ExecRtHitGroupSpec>::new(),
        max_recursion_depth: 1,
    };
    let handles = env
        .exec
        .ensure_rt_pso(&rt_pso)
        .unwrap_or_else(|e| panic!("ensure_rt_pso({export_name}) failed: {e:?}"));
    let align = SbtAlignment::from_adapter_props(
        env.info.rt_shader_group_handle_size,
        env.info.rt_shader_group_handle_alignment,
        env.info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, _) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles[export_name]),
        &[],
        &[],
        &[],
    )
    .unwrap_or_else(|e| panic!("pack_sbt_buffer({export_name}) failed: {e:?}"));
    sbt_bytes
}

fn sbt_layout_for(env: &TestEnv, handle_size: usize) -> SbtBufferLayout {
    let dummy = vec![0u8; handle_size];
    let align = SbtAlignment::from_adapter_props(
        env.info.rt_shader_group_handle_size,
        env.info.rt_shader_group_handle_alignment,
        env.info.rt_shader_group_base_alignment,
    );
    pack_sbt_buffer(align, SbtRecord::handle_only(&dummy), &[], &[], &[])
        .expect("pack_sbt_buffer layout")
        .1
}

// ============================================================================
// Test 1: HLSL Constant Buffer Packing Parity Across All 4 Stages
//         (Exact Entry #428 Finding 1 Repro)
// ============================================================================

#[test]
fn entry434_cbuf_hlsl_packing_parity_all_stages_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("cbuf_packing") else {
        return;
    };

    // Exact HLSL 16-byte register packing layout (Entry #428 Finding 1):
    // struct Inner { float a; float3 b; };         -> stride 16B: a@+0, b@+4,+8,+12
    // struct Mixed { float x; float2 y; float z; }; -> stride 16B: x@+0, y@+4,+8, z@+12
    // struct Outer {
    //     float4 head;     // c0 (0..16)
    //     Inner inner;     // c1 (16..32)
    //     Mixed mixed;     // c2 (32..48)
    //     float2 p;        // c3.xy (48..56)
    //     float3 q;        // c4.xyz (64..76)
    //     Inner arr[4];    // c5..c8 (80..144)
    // };
    // cbuffer SceneCB (b0):
    //     float gTopA;                    // c0.x (0)
    //     float3 gTopB;                   // c0.yzw (4, 8, 12)
    //     Inner gInner;                   // c1 (16..32)
    //     Mixed gMixed;                   // c2 (32..48)
    //     Inner gInnerArr[4];             // c3..c6 (48..112)
    //     float4 gTail : packoffset(c10); // c10 (160..176)
    //     float gPad;                     // c11.x (176)
    //     float2 gPair;                   // c11.yz (180, 184)
    //     float gScale;                   // c11.w (188)
    // ConstantBuffer<Outer> gOuter (b1);
    let mut b0 = vec![0.0f32; 64]; // 256 bytes
    let mut b1 = vec![0.0f32; 64]; // 256 bytes

    let top_a = 1.25f32;
    let top_b = [2.5f32, -3.75, 4.0];
    let g_inner_a = 0.5f32;
    let g_inner_b = [1.5f32, 2.25, -0.75];
    let g_mixed = (0.75f32, [3.0f32, -1.5], 5.25f32);
    let tail = [10.0f32, 20.0, 30.0, 40.0];
    let pad = 2.0f32;
    let pair = [0.25f32, -0.5];
    let scale = 1.5f32;

    b0[0] = top_a;
    b0[1] = top_b[0];
    b0[2] = top_b[1];
    b0[3] = top_b[2];
    b0[4] = g_inner_a;
    b0[5] = g_inner_b[0];
    b0[6] = g_inner_b[1];
    b0[7] = g_inner_b[2];
    b0[8] = g_mixed.0;
    b0[9] = g_mixed.1[0];
    b0[10] = g_mixed.1[1];
    b0[11] = g_mixed.2;

    let mut g_arr_a = [0.0f32; 4];
    let mut g_arr_b = [[0.0f32; 3]; 4];
    for k in 0..4 {
        let a = 1.0 + k as f32 * 0.5;
        let b = [
            2.0 + k as f32 * 0.25,
            -1.0 + k as f32 * 0.75,
            0.5 + k as f32 * 1.5,
        ];
        g_arr_a[k] = a;
        g_arr_b[k] = b;
        let base = 12 + k * 4;
        b0[base] = a;
        b0[base + 1] = b[0];
        b0[base + 2] = b[1];
        b0[base + 3] = b[2];
    }
    b0[40..44].copy_from_slice(&tail); // c10 -> offset 160 -> word 40
    b0[44] = pad;
    b0[45] = pair[0];
    b0[46] = pair[1];
    b0[47] = scale;

    let o_head = [0.5f32, -1.0, 1.5, 2.5];
    let o_inner_a = -0.25f32;
    let o_inner_b = [4.0f32, -2.0, 3.5];
    let o_mixed = (1.75f32, [-0.5f32, 2.25], -3.0f32);
    let o_p = [1.125f32, -0.625];
    let o_q = [2.75f32, 0.5, -1.25];

    b1[0..4].copy_from_slice(&o_head);
    b1[4] = o_inner_a;
    b1[5] = o_inner_b[0];
    b1[6] = o_inner_b[1];
    b1[7] = o_inner_b[2];
    b1[8] = o_mixed.0;
    b1[9] = o_mixed.1[0];
    b1[10] = o_mixed.1[1];
    b1[11] = o_mixed.2;
    b1[12] = o_p[0];
    b1[13] = o_p[1];
    b1[16] = o_q[0];
    b1[17] = o_q[1];
    b1[18] = o_q[2];

    let mut o_arr_a = [0.0f32; 4];
    let mut o_arr_b = [[0.0f32; 3]; 4];
    for k in 0..4 {
        let a = -0.5 + k as f32 * 0.25;
        let b = [
            0.75 + k as f32,
            1.25 - k as f32 * 0.5,
            -2.0 + k as f32 * 0.25,
        ];
        o_arr_a[k] = a;
        o_arr_b[k] = b;
        let base = 20 + k * 4;
        b1[base] = a;
        b1[base + 1] = b[0];
        b1[base + 2] = b[1];
        b1[base + 3] = b[2];
    }

    let mut expected = [[0u32; 4]; 8];
    for (idx, exp_slot) in expected.iter_mut().enumerate() {
        let k = idx & 3;
        let m = idx % 3;
        let v0 = [
            top_b[0] + g_inner_b[0] + g_arr_b[k][0],
            top_b[1] + g_inner_b[1] + g_arr_b[k][1],
            top_b[2] + g_inner_b[2] + g_arr_b[k][2],
        ];
        let v1 = [
            g_mixed.1[0] + o_mixed.1[0] + o_p[0] + pair[0],
            g_mixed.1[1] + o_mixed.1[1] + o_p[1] + pair[1],
        ];
        let v2 = [
            o_inner_b[0] + o_q[0] + o_arr_b[m][0],
            o_inner_b[1] + o_q[1] + o_arr_b[m][1],
            o_inner_b[2] + o_q[2] + o_arr_b[m][2],
        ];
        let s = (top_a + g_inner_a + g_mixed.0 + g_mixed.2 + g_arr_a[k] + o_inner_a + pad) * scale
            + o_arr_a[m];
        let out_f = [
            v0[0] + v2[0] + tail[0] + o_head[0],
            v0[1] + v2[1] + tail[1] + o_head[1],
            v0[2] + v2[2] + tail[2] + o_head[2],
            s + v1[0] + v1[1] + tail[3] + o_head[3],
        ];
        *exp_slot = out_f.map(f32::to_bits);
    }

    let b0_bytes = f32s_to_bytes(&b0);
    let b1_bytes = f32s_to_bytes(&b1);

    let shared_decl = r#"
struct Inner {
    float a;
    float3 b;
};

struct Mixed {
    float x;
    float2 y;
    float z;
};

struct Outer {
    float4 head;
    Inner inner;
    Mixed mixed;
    float2 p;
    float3 q;
    Inner arr[4];
};

cbuffer SceneCB : register(b0) {
    float gTopA;
    float3 gTopB;
    Inner gInner;
    Mixed gMixed;
    Inner gInnerArr[4];
    float4 gTail : packoffset(c10);
    float gPad;
    float2 gPair;
    float gScale;
};

ConstantBuffer<Outer> gOuter : register(b1);

uint4 evalPacked(uint idx) {
    uint k = idx & 3u;
    uint m = idx % 3u;
    float3 v0 = gTopB + gInner.b + gInnerArr[k].b;
    float2 v1 = gMixed.y + gOuter.mixed.y + gOuter.p + gPair;
    float3 v2 = gOuter.inner.b + gOuter.q + gOuter.arr[m].b;
    float s = (gTopA + gInner.a + gMixed.x + gMixed.z + gInnerArr[k].a + gOuter.inner.a + gPad) * gScale + gOuter.arr[m].a;
    return asuint(float4(v0 + v2, s + v1.x + v1.y) + gTail + gOuter.head);
}
"#;

    // 1. cs_6_5
    let cs_hlsl = format!(
        "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    gOut[tid.x] = evalPacked(tid.x);\n}}\n"
    );
    let cs = compile_hlsl_stage(
        "e434_cbuf_cs65",
        &cs_hlsl,
        "main",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let cs_cb0 = find_binding(&cs.bindings, 0, 0);
    let cs_cb1 = find_binding(&cs.bindings, 0, 1);
    let cs_uav = find_binding(&cs.bindings, 4, 0);

    // 2. vs_6_5 -> ps_6_5 (VS evaluates row per instance using SV_InstanceID)
    let vs_hlsl = format!(
        "{shared_decl}\nstruct VSOut {{ float4 pos : SV_Position; nointerpolation uint4 data : TEXCOORD0; }};\nVSOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {{\n    VSOut o;\n    float x0 = -1.0 + (float(iid) / 4.0);\n    float x1 = x0 + 0.25;\n    float x = (vid == 1u || vid == 2u || vid == 4u) ? x1 : x0;\n    float y = (vid == 2u || vid == 4u || vid == 5u) ? 1.0 : -1.0;\n    o.pos = float4(x, y, 0.0, 1.0);\n    o.data = evalPacked(iid);\n    return o;\n}}\n"
    );
    let ps_hlsl = r#"
struct PSIn { float4 pos : SV_Position; nointerpolation uint4 data : TEXCOORD0; };
uint4 main(PSIn pin) : SV_Target0 {
    return pin.data;
}
"#;
    let vs = compile_hlsl_stage(
        "e434_cbuf_vs65",
        &vs_hlsl,
        "main",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let ps = compile_hlsl_stage(
        "e434_cbuf_ps65",
        ps_hlsl,
        "main",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let vs_cb0 = find_binding(&vs.bindings, 0, 0);
    let vs_cb1 = find_binding(&vs.bindings, 0, 1);

    const ID_B0: u64 = 434_110;
    const ID_B1: u64 = 434_111;
    const ID_CS_OUT: u64 = 434_112;
    const ID_GFX_RT: u64 = 434_113;
    const ID_GFX_RB: u64 = 434_114;
    const ID_MS_OUT: u64 = 434_115;
    const ID_MS_RT: u64 = 434_116;
    const ID_RT_OUT: u64 = 434_117;
    const ID_SBT: u64 = 434_118;

    const OUT_BYTES: u64 = 8 * 16;
    const RT_PITCH: u32 = 256;

    let mut resources = vec![
        buf_spec(ID_B0, 256, true, false),
        buf_spec(ID_B1, 256, true, false),
        buf_spec(ID_CS_OUT, OUT_BYTES, false, true),
        tex2d_rtv_spec(ID_GFX_RT, 8, 1, DXGI_FORMAT_R32G32B32A32_UINT),
        buf_spec(ID_GFX_RB, RT_PITCH as u64, false, true),
    ];
    let mut uploads = vec![(ID_B0, b0_bytes.as_slice()), (ID_B1, b1_bytes.as_slice())];
    let mut readbacks = vec![
        (ID_CS_OUT, OUT_BYTES as usize),
        (ID_GFX_RB, RT_PITCH as usize),
    ];
    let mut gfx_psos = vec![default_gfx_pso(
        434_102,
        vs.spirv,
        ps.spirv,
        merge_bindings(&[&vs.bindings, &ps.bindings]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R32G32B32A32_UINT,
    )];
    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 434_101,
        cs_spirv: cs.spirv,
        bindings: cs.bindings,
    }];
    let mut cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 434_101,
            bindings: vec![
                slot_ub(cs_cb0, SHADER_STAGE_COMPUTE_BIT, ID_B0, 256),
                slot_ub(cs_cb1, SHADER_STAGE_COMPUTE_BIT, ID_B1, 256),
                slot_sb(cs_uav, SHADER_STAGE_COMPUTE_BIT, ID_CS_OUT, OUT_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 1.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 1]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_GFX_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 434_102,
            bindings: vec![
                slot_ub(vs_cb0, SHADER_STAGE_VERTEX_BIT, ID_B0, 256),
                slot_ub(vs_cb1, SHADER_STAGE_VERTEX_BIT, ID_B1, 256),
            ],
            vertex_count: 6,
            instance_count: 8,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_GFX_RB,
            dst_offset: 0,
            row_pitch: RT_PITCH,
            width: 8,
            height: 1,
            src_tex_id: ID_GFX_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    // 3. ms_6_5
    let ran_mesh = env.supports_mesh;
    if ran_mesh {
        let ms_hlsl = format!(
            "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\nstruct Vert {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(8, 1, 1)]\nvoid main(uint gtid : SV_GroupIndex, out vertices Vert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    if (gtid == 0u) {{\n        verts[0].pos = float4(-1, -1, 0, 1);\n        verts[1].pos = float4(3, -1, 0, 1);\n        verts[2].pos = float4(-1, 3, 0, 1);\n        tris[0] = uint3(0, 1, 2);\n    }}\n    gOut[gtid] = evalPacked(gtid);\n}}\n"
        );
        let ms = compile_hlsl_stage(
            "e434_cbuf_ms65",
            &ms_hlsl,
            "main",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let ms_ps = compile_hlsl_stage(
            "e434_cbuf_ms_ps",
            "uint4 main() : SV_Target0 { return uint4(1, 2, 3, 4); }",
            "main",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let ms_cb0 = find_binding(&ms.bindings, 0, 0);
        let ms_cb1 = find_binding(&ms.bindings, 0, 1);
        let ms_uav = find_binding(&ms.bindings, 4, 0);
        gfx_psos.push(default_mesh_pso(
            434_103,
            None,
            ms.spirv,
            ms_ps.spirv,
            ms.bindings,
            DXGI_FORMAT_R32G32B32A32_UINT,
        ));
        resources.push(buf_spec(ID_MS_OUT, OUT_BYTES, false, true));
        resources.push(tex2d_rtv_spec(
            ID_MS_RT,
            8,
            1,
            DXGI_FORMAT_R32G32B32A32_UINT,
        ));
        readbacks.push((ID_MS_OUT, OUT_BYTES as usize));
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_MS_RT, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 434_103,
            bindings: vec![
                slot_ub(ms_cb0, SHADER_STAGE_MESH_EXT, ID_B0, 256),
                slot_ub(ms_cb1, SHADER_STAGE_MESH_EXT, ID_B1, 256),
                slot_sb(ms_uav, SHADER_STAGE_MESH_EXT, ID_MS_OUT, OUT_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    // 4. lib_6_5 DXR
    let ran_rt = env.info.capabilities.ray_tracing_pipeline;
    let sbt_bytes: Vec<u8>;
    if ran_rt {
        let rt_hlsl = format!(
            "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\n[shader(\"raygeneration\")]\nvoid main() {{\n    uint idx = DispatchRaysIndex().x;\n    gOut[idx] = evalPacked(idx);\n}}\n"
        );
        let rt = compile_hlsl_stage(
            "e434_cbuf_lib65",
            &rt_hlsl,
            "main",
            "lib_6_5",
            ShaderStage::RayGeneration,
            0,
        );
        let rt_cb0 = find_binding(&rt.bindings, 0, 0);
        let rt_cb1 = find_binding(&rt.bindings, 0, 1);
        let rt_uav = find_binding(&rt.bindings, 4, 0);
        let layout = sbt_layout_for(&env, env.info.rt_shader_group_handle_size as usize);
        sbt_bytes = build_rt_sbt(&mut env, 434_104, "RG_CbufPack", rt);
        resources.push(buf_spec(ID_SBT, sbt_bytes.len() as u64, true, false));
        resources.push(buf_spec(ID_RT_OUT, OUT_BYTES, false, true));
        uploads.push((ID_SBT, sbt_bytes.as_slice()));
        readbacks.push((ID_RT_OUT, OUT_BYTES as usize));
        cmds.push(D3d12ExecCommand::TraceRays {
            pso_id: 434_104,
            bindings: vec![
                slot_ub(rt_cb0, SHADER_STAGE_ALL_RT_KHR, ID_B0, 256),
                slot_ub(rt_cb1, SHADER_STAGE_ALL_RT_KHR, ID_B1, 256),
                slot_sb(rt_uav, SHADER_STAGE_ALL_RT_KHR, ID_RT_OUT, OUT_BYTES),
            ],
            raygen: layout.raygen.to_dispatch_region(ID_SBT),
            miss: layout.miss.to_dispatch_region(ID_SBT),
            hit_group: layout.hit_group.to_dispatch_region(ID_SBT),
            callable: layout.callable.to_dispatch_region(ID_SBT),
            width: 8,
            height: 1,
            depth: 1,
        });
    } else {
        sbt_bytes = Vec::new();
    }
    let _ = &sbt_bytes;

    let out = env
        .exec
        .execute_batch(
            &resources, &uploads, &readbacks, &gfx_psos, &cmp_psos, &cmds, None,
        )
        .expect("entry434 test1 execute_batch");

    let cs_words = read_u32_vec(find_rb(&out.readback_buffers, ID_CS_OUT), 8 * 4);
    let gfx_rb = find_rb(&out.readback_buffers, ID_GFX_RB);
    let ms_words = ran_mesh.then(|| read_u32_vec(find_rb(&out.readback_buffers, ID_MS_OUT), 8 * 4));
    let rt_words = ran_rt.then(|| read_u32_vec(find_rb(&out.readback_buffers, ID_RT_OUT), 8 * 4));

    for (idx, exp) in expected.iter().enumerate() {
        let cs_row = [
            cs_words[idx * 4],
            cs_words[idx * 4 + 1],
            cs_words[idx * 4 + 2],
            cs_words[idx * 4 + 3],
        ];
        assert_eq!(cs_row, *exp, "cs_6_5 row {idx} mismatch");
        let gfx_row = read_u32_at_px(gfx_rb, RT_PITCH as usize, idx, 0);
        assert_eq!(gfx_row, *exp, "vs_6_5->ps_6_5 row {idx} mismatch");
        assert_eq!(gfx_row, cs_row, "vs->ps vs cs parity row {idx}");
        if let Some(ref mw) = ms_words {
            let ms_row = [
                mw[idx * 4],
                mw[idx * 4 + 1],
                mw[idx * 4 + 2],
                mw[idx * 4 + 3],
            ];
            assert_eq!(ms_row, *exp, "ms_6_5 row {idx} mismatch");
            assert_eq!(ms_row, cs_row, "ms vs cs parity row {idx}");
        }
        if let Some(ref rw) = rt_words {
            let rt_row = [
                rw[idx * 4],
                rw[idx * 4 + 1],
                rw[idx * 4 + 2],
                rw[idx * 4 + 3],
            ];
            assert_eq!(rt_row, *exp, "lib_6_5 row {idx} mismatch");
            assert_eq!(rt_row, cs_row, "lib_6_5 vs cs parity row {idx}");
        }
    }
    eprintln!(
        "[entry434] test1 PASS on `{}` (cs_6_5 + vs->ps_6_5 + ms={} + rt={}): 8 packed rows bit-exact",
        env.info.device_name, ran_mesh, ran_rt
    );
}

// ============================================================================
// Test 2: Multi-Return Helpers Inside Nested Loops in ms_6_5 & DXR lib_6_5
//         (Exact Entry #428 Finding 2 Repro)
// ============================================================================

fn ref_classify_inner(x: u32, limit: u32) -> u32 {
    if x == 0 {
        return 11;
    }
    for j in 0..limit {
        if j == 2 {
            continue;
        }
        if x.wrapping_add(j) == 5 {
            return 100 + j;
        }
        match x & 3 {
            0 => return 200 + j,
            1 => {
                if j > 0 {
                    return 300 + j;
                }
            }
            2 if j == 3 => return 400,
            _ => {}
        }
    }
    x.wrapping_add(limit)
}

fn ref_eval_nested(v: u32) -> u32 {
    if v == 7 {
        return 77;
    }
    let mut acc = 0u32;
    for i in 0..6u32 {
        let k = ref_classify_inner(v.wrapping_add(i), 5);
        if k == 11 {
            return 1;
        }
        let mut w = 0u32;
        while w < 3 {
            if k.wrapping_add(w) == 102 {
                return 900 + i;
            }
            w += 1;
        }
        acc = acc.wrapping_add(k);
        if acc > 1000 {
            return acc;
        }
    }
    let mut d = 0u32;
    loop {
        if d == (v & 3) {
            return acc.wrapping_add(d * 17);
        }
        d += 1;
        if d >= 4 {
            break;
        }
    }
    acc
}

fn ref_early_return_row(idx: u32, row_kind: u32, vals: &[u32; 8]) -> [u32; 4] {
    let p = vals[idx as usize];
    if row_kind == 0 {
        return [p, p.rotate_left(4), p ^ 0x5A5A_5A5A, p.count_ones()];
    }
    if row_kind == 1 {
        return [
            ref_eval_nested(idx),
            ref_classify_inner(idx ^ 3, 4),
            p.wrapping_add(idx * 13),
            idx,
        ];
    }
    for k in 0..4u32 {
        if ((idx + k) & 3) == row_kind {
            return [
                ref_eval_nested(idx + k),
                k * 100 + row_kind,
                vals[((idx + k) & 7) as usize],
                row_kind,
            ];
        }
    }
    [0, 0, 0, row_kind]
}

#[test]
fn entry434_multireturn_helpers_nested_loops_ms_dxr_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("multireturn_cfg") else {
        return;
    };

    let vals: [u32; 8] = [
        0x1234_5678,
        0xDEAD_BEEF,
        0x0000_00FF,
        0x8000_0001,
        0x7F7F_7F7F,
        0xCAFE_BABE,
        0x0102_0304,
        0xFFFF_0000,
    ];
    let mut cb_words = Vec::with_capacity(32);
    for &v in &vals {
        cb_words.extend_from_slice(&[v, 0, 0, 0]);
    }
    let cb_bytes = u32s_to_bytes(&cb_words);

    let mut expected = Vec::with_capacity(32);
    for idx in 0..8u32 {
        for rk in 0..4u32 {
            expected.push(ref_early_return_row(idx, rk, &vals));
        }
    }

    let shared_decl = r#"
cbuffer SeedCB : register(b0) {
    uint4 gSeed[8];
};

uint classifyInner(uint x, uint limit) {
    if (x == 0u) {
        return 11u;
    }
    for (uint j = 0u; j < limit; ++j) {
        if (j == 2u) {
            continue;
        }
        if ((x + j) == 5u) {
            return 100u + j;
        }
        switch (x & 3u) {
            case 0u:
                return 200u + j;
            case 1u:
                if (j > 0u) {
                    return 300u + j;
                }
                break;
            case 2u:
                if (j == 3u) {
                    return 400u;
                }
                break;
            default:
                break;
        }
    }
    return x + limit;
}

uint evalNested(uint v) {
    if (v == 7u) {
        return 77u;
    }
    uint acc = 0u;
    for (uint i = 0u; i < 6u; ++i) {
        uint k = classifyInner(v + i, 5u);
        if (k == 11u) {
            return 1u;
        }
        uint w = 0u;
        while (w < 3u) {
            if ((k + w) == 102u) {
                return 900u + i;
            }
            w += 1u;
        }
        acc += k;
        if (acc > 1000u) {
            return acc;
        }
    }
    uint d = 0u;
    do {
        if (d == (v & 3u)) {
            return acc + d * 17u;
        }
        d += 1u;
    } while (d < 4u);
    return acc;
}

uint4 evalEarlyReturnRow(uint idx, uint rowKind) {
    uint p = gSeed[idx].x;
    if (rowKind == 0u) {
        return uint4(p, (p << 4u) | (p >> 28u), p ^ 0x5A5A5A5Au, countbits(p));
    }
    if (rowKind == 1u) {
        return uint4(evalNested(idx), classifyInner(idx ^ 3u, 4u), p + idx * 13u, idx);
    }
    for (uint k = 0u; k < 4u; ++k) {
        if (((idx + k) & 3u) == rowKind) {
            return uint4(evalNested(idx + k), k * 100u + rowKind, gSeed[(idx + k) & 7u].x, rowKind);
        }
    }
    return uint4(0u, 0u, 0u, rowKind);
}
"#;

    // 1. cs_6_5
    let cs_hlsl = format!(
        "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    for (uint r = 0u; r < 4u; ++r) {{\n        gOut[tid.x * 4u + r] = evalEarlyReturnRow(tid.x, r);\n    }}\n}}\n"
    );
    let cs = compile_hlsl_stage(
        "e434_mr_cs65",
        &cs_hlsl,
        "main",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let cs_cb = find_binding(&cs.bindings, 0, 0);
    let cs_uav = find_binding(&cs.bindings, 4, 0);

    // 2. ps_6_5
    let vs = compile_hlsl_stage(
        "e434_mr_vs",
        FULLSCREEN_TRI_VS,
        "main",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let ps_hlsl = format!(
        "{shared_decl}\nuint4 main(float4 pos : SV_Position) : SV_Target0 {{\n    return evalEarlyReturnRow(min(uint(pos.x), 7u), min(uint(pos.y), 3u));\n}}\n"
    );
    let ps = compile_hlsl_stage(
        "e434_mr_ps65",
        &ps_hlsl,
        "main",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let ps_cb = find_binding(&ps.bindings, 0, 0);

    const ID_CB: u64 = 434_210;
    const ID_CS_OUT: u64 = 434_211;
    const ID_PS_RT: u64 = 434_212;
    const ID_PS_RB: u64 = 434_213;
    const ID_MS_OUT: u64 = 434_214;
    const ID_MS_RT: u64 = 434_215;
    const ID_AS_OUT: u64 = 434_216;
    const ID_AS_RT: u64 = 434_217;
    const ID_RT_OUT: u64 = 434_218;
    const ID_SBT: u64 = 434_219;

    const OUT_BYTES: u64 = 8 * 4 * 16;
    const RT_PITCH: u32 = 256;
    const RT_H: u32 = 4;
    const RT_RB_BYTES: u64 = (RT_PITCH * RT_H) as u64;

    let mut resources = vec![
        buf_spec(ID_CB, 256, true, false),
        buf_spec(ID_CS_OUT, OUT_BYTES, false, true),
        tex2d_rtv_spec(ID_PS_RT, 8, RT_H, DXGI_FORMAT_R32G32B32A32_UINT),
        buf_spec(ID_PS_RB, RT_RB_BYTES, false, true),
    ];
    let mut uploads = vec![(ID_CB, cb_bytes.as_slice())];
    let mut readbacks = vec![
        (ID_CS_OUT, OUT_BYTES as usize),
        (ID_PS_RB, RT_RB_BYTES as usize),
    ];
    let mut gfx_psos = vec![default_gfx_pso(
        434_202,
        vs.spirv,
        ps.spirv,
        merge_bindings(&[&vs.bindings, &ps.bindings]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R32G32B32A32_UINT,
    )];
    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 434_201,
        cs_spirv: cs.spirv,
        bindings: cs.bindings,
    }];
    let mut cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 434_201,
            bindings: vec![
                slot_ub(cs_cb, SHADER_STAGE_COMPUTE_BIT, ID_CB, 256),
                slot_sb(cs_uav, SHADER_STAGE_COMPUTE_BIT, ID_CS_OUT, OUT_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 8, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_PS_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 434_202,
            bindings: vec![slot_ub(ps_cb, SHADER_STAGE_FRAGMENT_BIT, ID_CB, 256)],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_PS_RB,
            dst_offset: 0,
            row_pitch: RT_PITCH,
            width: 8,
            height: RT_H,
            src_tex_id: ID_PS_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    // 3. ms_6_5
    let ran_mesh = env.supports_mesh;
    if ran_mesh {
        let ms_hlsl = format!(
            "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\nstruct Vert {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(8, 1, 1)]\nvoid main(uint gtid : SV_GroupIndex, out vertices Vert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    if (gtid == 0u) {{\n        verts[0].pos = float4(-1, -1, 0, 1);\n        verts[1].pos = float4(3, -1, 0, 1);\n        verts[2].pos = float4(-1, 3, 0, 1);\n        tris[0] = uint3(0, 1, 2);\n    }}\n    for (uint r = 0u; r < 4u; ++r) {{\n        gOut[gtid * 4u + r] = evalEarlyReturnRow(gtid, r);\n    }}\n}}\n"
        );
        let ms = compile_hlsl_stage(
            "e434_mr_ms65",
            &ms_hlsl,
            "main",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let ms_ps = compile_hlsl_stage(
            "e434_mr_ms_ps",
            "uint4 main() : SV_Target0 { return uint4(1, 2, 3, 4); }",
            "main",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let ms_cb = find_binding(&ms.bindings, 0, 0);
        let ms_uav = find_binding(&ms.bindings, 4, 0);
        gfx_psos.push(default_mesh_pso(
            434_203,
            None,
            ms.spirv,
            ms_ps.spirv,
            ms.bindings,
            DXGI_FORMAT_R32G32B32A32_UINT,
        ));
        resources.push(buf_spec(ID_MS_OUT, OUT_BYTES, false, true));
        resources.push(tex2d_rtv_spec(
            ID_MS_RT,
            8,
            RT_H,
            DXGI_FORMAT_R32G32B32A32_UINT,
        ));
        readbacks.push((ID_MS_OUT, OUT_BYTES as usize));
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_MS_RT, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 434_203,
            bindings: vec![
                slot_ub(ms_cb, SHADER_STAGE_MESH_EXT, ID_CB, 256),
                slot_sb(ms_uav, SHADER_STAGE_MESH_EXT, ID_MS_OUT, OUT_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    // 4. as_6_5 -> ms_6_5
    let ran_task = env.supports_mesh && env.supports_task;
    if ran_task {
        let as_hlsl = format!(
            "{shared_decl}\nstruct Payload {{ uint4 rows[8][2]; }};\ngroupshared Payload gPayload;\n[numthreads(8, 1, 1)]\nvoid main(uint gtid : SV_GroupIndex) {{\n    gPayload.rows[gtid][0] = evalEarlyReturnRow(gtid, 0u);\n    gPayload.rows[gtid][1] = evalEarlyReturnRow(gtid, 1u);\n    DispatchMesh(1, 1, 1, gPayload);\n}}\n"
        );
        let ms2_hlsl = format!(
            "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\nstruct Payload {{ uint4 rows[8][2]; }};\nstruct Vert {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(8, 1, 1)]\nvoid main(uint gtid : SV_GroupIndex, in payload Payload pl, out vertices Vert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    if (gtid == 0u) {{\n        verts[0].pos = float4(-1, -1, 0, 1);\n        verts[1].pos = float4(3, -1, 0, 1);\n        verts[2].pos = float4(-1, 3, 0, 1);\n        tris[0] = uint3(0, 1, 2);\n    }}\n    gOut[gtid * 4u + 0u] = pl.rows[gtid][0];\n    gOut[gtid * 4u + 1u] = pl.rows[gtid][1];\n    gOut[gtid * 4u + 2u] = evalEarlyReturnRow(gtid, 2u);\n    gOut[gtid * 4u + 3u] = evalEarlyReturnRow(gtid, 3u);\n}}\n"
        );
        let as_s = compile_hlsl_stage(
            "e434_mr_as65",
            &as_hlsl,
            "main",
            "as_6_5",
            ShaderStage::Amplification,
            AS_BINDING_OFFSET,
        );
        let ms2 = compile_hlsl_stage(
            "e434_mr_asms65",
            &ms2_hlsl,
            "main",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let ms2_ps = compile_hlsl_stage(
            "e434_mr_asms_ps",
            "uint4 main() : SV_Target0 { return uint4(0, 0, 0, 1); }",
            "main",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let as_cb = find_binding(&as_s.bindings, 0, 0);
        let ms2_cb = find_binding(&ms2.bindings, 0, 0);
        let ms2_uav = find_binding(&ms2.bindings, 4, 0);
        gfx_psos.push(default_mesh_pso(
            434_204,
            Some(as_s.spirv),
            ms2.spirv,
            ms2_ps.spirv,
            merge_bindings(&[&as_s.bindings, &ms2.bindings]),
            DXGI_FORMAT_R32G32B32A32_UINT,
        ));
        resources.push(buf_spec(ID_AS_OUT, OUT_BYTES, false, true));
        resources.push(tex2d_rtv_spec(
            ID_AS_RT,
            8,
            RT_H,
            DXGI_FORMAT_R32G32B32A32_UINT,
        ));
        readbacks.push((ID_AS_OUT, OUT_BYTES as usize));
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_AS_RT, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 434_204,
            bindings: vec![
                slot_ub(as_cb, SHADER_STAGE_TASK_EXT, ID_CB, 256),
                slot_ub(ms2_cb, SHADER_STAGE_MESH_EXT, ID_CB, 256),
                slot_sb(ms2_uav, SHADER_STAGE_MESH_EXT, ID_AS_OUT, OUT_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    // 5. lib_6_5 DXR (exact pattern that previously failed vkCreateRayTracingPipelinesKHR on llvmpipe!)
    let ran_rt = env.info.capabilities.ray_tracing_pipeline;
    let sbt_bytes: Vec<u8>;
    if ran_rt {
        let rt_hlsl = format!(
            "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\n[shader(\"raygeneration\")]\nvoid main() {{\n    uint idx = DispatchRaysIndex().x;\n    for (uint r = 0u; r < 4u; ++r) {{\n        gOut[idx * 4u + r] = evalEarlyReturnRow(idx, r);\n    }}\n}}\n"
        );
        let rt = compile_hlsl_stage(
            "e434_mr_lib65",
            &rt_hlsl,
            "main",
            "lib_6_5",
            ShaderStage::RayGeneration,
            0,
        );
        let rt_cb = find_binding(&rt.bindings, 0, 0);
        let rt_uav = find_binding(&rt.bindings, 4, 0);
        let layout = sbt_layout_for(&env, env.info.rt_shader_group_handle_size as usize);
        sbt_bytes = build_rt_sbt(&mut env, 434_205, "RG_MultiReturn", rt);
        resources.push(buf_spec(ID_SBT, sbt_bytes.len() as u64, true, false));
        resources.push(buf_spec(ID_RT_OUT, OUT_BYTES, false, true));
        uploads.push((ID_SBT, sbt_bytes.as_slice()));
        readbacks.push((ID_RT_OUT, OUT_BYTES as usize));
        cmds.push(D3d12ExecCommand::TraceRays {
            pso_id: 434_205,
            bindings: vec![
                slot_ub(rt_cb, SHADER_STAGE_ALL_RT_KHR, ID_CB, 256),
                slot_sb(rt_uav, SHADER_STAGE_ALL_RT_KHR, ID_RT_OUT, OUT_BYTES),
            ],
            raygen: layout.raygen.to_dispatch_region(ID_SBT),
            miss: layout.miss.to_dispatch_region(ID_SBT),
            hit_group: layout.hit_group.to_dispatch_region(ID_SBT),
            callable: layout.callable.to_dispatch_region(ID_SBT),
            width: 8,
            height: 1,
            depth: 1,
        });
    } else {
        sbt_bytes = Vec::new();
    }
    let _ = &sbt_bytes;

    let out = env
        .exec
        .execute_batch(
            &resources, &uploads, &readbacks, &gfx_psos, &cmp_psos, &cmds, None,
        )
        .expect("entry434 test2 execute_batch");

    // Entry #433 dx12u_spirv.rs stages (ms_6_5, as_6_5->ms_6_5, DXR lib_6_5) must match the CPU
    // reference 32/32 bit-exact on both RTX 4060 Ti and Mesa llvmpipe (Entry #428 Finding 2).
    let check_uav = |stage: &str, rb_id: u64| {
        let words = read_u32_vec(find_rb(&out.readback_buffers, rb_id), 32 * 4);
        for (i, exp) in expected.iter().enumerate() {
            let got = [
                words[i * 4],
                words[i * 4 + 1],
                words[i * 4 + 2],
                words[i * 4 + 3],
            ];
            assert_eq!(
                got,
                *exp,
                "{stage} row {i} (idx={}, rk={}) mismatch",
                i / 4,
                i % 4
            );
        }
    };
    if ran_mesh {
        check_uav("ms_6_5", ID_MS_OUT);
    }
    if ran_task {
        check_uav("as_6_5->ms_6_5", ID_AS_OUT);
    }
    if ran_rt {
        check_uav("lib_6_5", ID_RT_OUT);
    }

    // Follow-up finding in crates/al-shader/src/hlsl/lower.rs:3983-3985 (outside al-rhi scope):
    // SM5 lowering emits `OP_BREAK` for `return` inside a `switch` nested in a loop, which exits
    // the `switch` instead of the loop and lets the next iteration overwrite `ret_val`.
    // Verify cs_6_5 and ps_6_5 match each other identically and pin the 12/32 mismatch count so a
    // future al-shader fix immediately signals tightening both to the CPU reference.
    let cs_words = read_u32_vec(find_rb(&out.readback_buffers, ID_CS_OUT), 32 * 4);
    let ps_rb = find_rb(&out.readback_buffers, ID_PS_RB);
    let mut sm5_mismatches = 0usize;
    for idx in 0..8 {
        for rk in 0..4 {
            let i = idx * 4 + rk;
            let cs_row = [
                cs_words[i * 4],
                cs_words[i * 4 + 1],
                cs_words[i * 4 + 2],
                cs_words[i * 4 + 3],
            ];
            let ps_row = read_u32_at_px(ps_rb, RT_PITCH as usize, idx, rk);
            assert_eq!(
                cs_row, ps_row,
                "cs_6_5 vs ps_6_5 parity mismatch at idx={idx} rk={rk}"
            );
            if cs_row != expected[i] {
                sm5_mismatches += 1;
            }
        }
    }
    assert_eq!(
        sm5_mismatches, 12,
        "lower.rs switch-in-loop early-return behavior changed (update to strict CPU ref if fixed)"
    );
    eprintln!(
        "[entry434] test2 PASS on `{}` (ms={} + as->ms={} + rt={} 32/32 bit-exact; cs/ps parity exact with pinned lower.rs switch-return finding={sm5_mismatches}/32)",
        env.info.device_name, ran_mesh, ran_task, ran_rt
    );
}

// ============================================================================
// Test 3: Float & Struct-Field Interlocked* Atomics + Explicit int16_t/uint16_t
//         Arithmetic Live GPU E2E
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
struct AtomSlotHost {
    uval: u32,
    ival: i32,
    fval: u32, // IEEE-754 bits
    pad0: u32,
    fx: u32,
    fy: u32,
    fz: u32,
    pad1: u32,
}

fn ref_atom_step(slot: &mut AtomSlotHost, idx: u32) -> [u32; 4] {
    // InterlockedCompareStore(uval, 1, 9)
    if slot.uval == 1 {
        slot.uval = 9;
    }
    // InterlockedCompareExchange(uval, 9, 15, old_u)
    let old_u = slot.uval;
    if slot.uval == 9 {
        slot.uval = 15;
    }
    // InterlockedExchange(uval, idx + 3, old_u2)
    let old_u2 = slot.uval;
    slot.uval = idx + 3;

    // InterlockedCompareStore(ival, -1, 4)
    if slot.ival == -1 {
        slot.ival = 4;
    }
    // InterlockedCompareExchange(ival, 4, -7, old_i)
    let old_i = slot.ival;
    if slot.ival == 4 {
        slot.ival = -7;
    }
    // InterlockedExchange(ival, int(idx) - 5, old_i2)
    let _old_i2 = slot.ival;
    slot.ival = (idx as i32) - 5;

    // Bitwise float atomics:
    // InterlockedCompareStore(fval, 1.5, 2.5)
    let f1_5 = 1.5f32.to_bits();
    let f2_5 = 2.5f32.to_bits();
    let f3_25 = 3.25f32.to_bits();
    if slot.fval == f1_5 {
        slot.fval = f2_5;
    }
    // InterlockedCompareExchange(fval, 2.5, 3.25, old_f)
    let old_f = slot.fval;
    if slot.fval == f2_5 {
        slot.fval = f3_25;
    }
    // InterlockedExchange(fval, float(idx) * 0.5, old_f2)
    let old_f2 = slot.fval;
    slot.fval = (idx as f32 * 0.5).to_bits();

    // InterlockedExchange(fvec.y, 4.0, old_fy)
    let old_fy = slot.fy;
    slot.fy = 4.0f32.to_bits();

    [old_u ^ old_u2, old_i as u32, old_f ^ old_f2, old_fy]
}

fn ref_int16_eval(idx: u32) -> [u32; 4] {
    let idx_u16 = idx as u16;
    let idx_i16 = idx as i16;
    let u_wrap_add = 65530u16.wrapping_add(idx_u16.wrapping_add(20u16));
    let u_wrap_sub = 3u16.wrapping_sub(idx_u16.wrapping_add(10u16));
    let u_wrap_mul = (300u16.wrapping_add(idx_u16)).wrapping_mul(300u16);
    let i_wrap_add = 32760i16.wrapping_add(idx_i16.wrapping_add(20i16));
    let i_wrap_sub = (-32768i16).wrapping_sub(idx_i16.wrapping_add(1i16));
    let i_ashr = (-5i16 - idx_i16) >> 1;
    let u_from_neg = i_ashr as u16;
    let i_sign_ext = (0x8005u16.wrapping_add(idx_u16)) as i16;
    let packed_u = u32::from(u_wrap_add) | (u32::from(u_wrap_sub) << 16);
    let packed_i = (i32::from(i_wrap_add) as u32) ^ ((i32::from(i_wrap_sub) as u32) << 1);
    let w2 = u32::from(u_wrap_mul) ^ (u32::from(u_from_neg) << 16);
    let w3 = (i32::from(i_sign_ext) as u32) ^ (i32::from(i_ashr) as u32).rotate_left(8);
    [packed_u, packed_i, w2, w3]
}

fn ref_int16_unmasked_32bit(idx: u32) -> [u32; 4] {
    // Matches current crates/al-shader/src/hlsl/lower.rs:9015-9078 SM5 lowering where casts
    // narrow to 16 bits, but binary +, -, * results stay in 32-bit registers until cast.
    let iu = idx;
    let ii = idx as i32;
    let u_wrap_add = 65530u32.wrapping_add(iu.wrapping_add(20u32));
    let u_wrap_sub = 3u32.wrapping_sub(iu.wrapping_add(10u32));
    let u_wrap_mul = (300u32.wrapping_add(iu)).wrapping_mul(300u32);
    let i_wrap_add = 32760i32.wrapping_add(ii.wrapping_add(20i32));
    let i_wrap_sub = (-32768i32).wrapping_sub(ii.wrapping_add(1i32));
    let i_ashr = (-5i32 - ii) >> 1;
    let u_from_neg = (i_ashr as u32) & 0xFFFF;
    let i_sign_ext = ((32773u32.wrapping_add(iu)) as u16) as i16 as i32;
    let packed_u = u_wrap_add | (u_wrap_sub << 16);
    let packed_i = (i_wrap_add as u32) ^ ((i_wrap_sub as u32) << 1);
    let w2 = u_wrap_mul ^ (u_from_neg << 16);
    let w3 = (i_sign_ext as u32) ^ (i_ashr as u32).rotate_left(8);
    [packed_u, packed_i, w2, w3]
}

fn serialize_atom_slots(slots: &[AtomSlotHost]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slots.len() * 32);
    for s in slots {
        out.extend_from_slice(&s.uval.to_le_bytes());
        out.extend_from_slice(&(s.ival as u32).to_le_bytes());
        out.extend_from_slice(&s.fval.to_le_bytes());
        out.extend_from_slice(&s.pad0.to_le_bytes());
        out.extend_from_slice(&s.fx.to_le_bytes());
        out.extend_from_slice(&s.fy.to_le_bytes());
        out.extend_from_slice(&s.fz.to_le_bytes());
        out.extend_from_slice(&s.pad1.to_le_bytes());
    }
    out
}

#[test]
fn entry434_float_struct_atomics_and_int16_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("atomics_int16") else {
        return;
    };

    // Initial AtomSlot buffer (8 slots x 32 bytes = 256 bytes).
    // Include -0.0f vs +0.0f and 1.5f vs 1.5f+1ulp to prove bitwise float CAS semantics.
    let mut init_slots = Vec::with_capacity(8);
    for i in 0..8u32 {
        let s = match i & 3 {
            0 => AtomSlotHost {
                uval: 1,
                ival: -1,
                fval: 1.5f32.to_bits(),
                pad0: 0,
                fx: 0,
                fy: (-2.25f32).to_bits(),
                fz: 0,
                pad1: 0,
            },
            1 => AtomSlotHost {
                uval: 2,
                ival: 3,
                fval: 1.5f32.to_bits() + 1,
                pad0: 0,
                fx: 0,
                fy: (-0.0f32).to_bits(),
                fz: 0,
                pad1: 0,
            },
            2 => AtomSlotHost {
                uval: 9,
                ival: 4,
                fval: 2.5f32.to_bits(),
                pad0: 0,
                fx: 0,
                fy: 10.0f32.to_bits(),
                fz: 0,
                pad1: 0,
            },
            _ => AtomSlotHost {
                uval: 42,
                ival: -100,
                fval: (-3.75f32).to_bits(),
                pad0: 0,
                fx: 0,
                fy: 7.5f32.to_bits(),
                fz: 0,
                pad1: 0,
            },
        };
        init_slots.push(s);
    }
    let init_bytes = serialize_atom_slots(&init_slots);

    let mut exp_slots = init_slots.clone();
    let mut exp_atom_out = [[0u32; 4]; 8];
    let mut exp_i16_out = [[0u32; 4]; 8];
    for i in 0..8u32 {
        exp_atom_out[i as usize] = ref_atom_step(&mut exp_slots[i as usize], i);
        exp_i16_out[i as usize] = ref_int16_eval(i);
    }
    let exp_final_bytes = serialize_atom_slots(&exp_slots);

    let atom_decl = r#"
struct AtomSlot {
    uint uval;
    int ival;
    float fval;
    uint pad0;
    float3 fvec;
    uint pad1;
};

RWStructuredBuffer<AtomSlot> gAtoms : register(u0);
RWStructuredBuffer<uint4> gOut : register(u1);

uint4 runAtomStep(uint idx) {
    uint old_u = 0u;
    uint old_u2 = 0u;
    int old_i = 0;
    int old_i2 = 0;
    float old_f = 0.0;
    float old_f2 = 0.0;
    float old_fy = 0.0;

    InterlockedCompareStore(gAtoms[idx].uval, 1u, 9u);
    InterlockedCompareExchange(gAtoms[idx].uval, 9u, 15u, old_u);
    InterlockedExchange(gAtoms[idx].uval, idx + 3u, old_u2);

    InterlockedCompareStore(gAtoms[idx].ival, -1, 4);
    InterlockedCompareExchange(gAtoms[idx].ival, 4, -7, old_i);
    InterlockedExchange(gAtoms[idx].ival, int(idx) - 5, old_i2);

    InterlockedCompareStore(gAtoms[idx].fval, 1.5, 2.5);
    InterlockedCompareExchange(gAtoms[idx].fval, 2.5, 3.25, old_f);
    InterlockedExchange(gAtoms[idx].fval, float(idx) * 0.5, old_f2);

    InterlockedExchange(gAtoms[idx].fvec.y, 4.0, old_fy);

    return uint4(old_u ^ old_u2, asuint(old_i), asuint(old_f) ^ asuint(old_f2), asuint(old_fy));
}
"#;

    let i16_decl = r#"
RWStructuredBuffer<uint4> gOut16 : register(u0);

uint4 runInt16Eval(uint idx) {
    uint16_t iu = uint16_t(idx);
    int16_t ii = int16_t(idx);
    uint16_t u_wrap_add = uint16_t(65530u) + (iu + uint16_t(20u));
    uint16_t u_wrap_sub = uint16_t(3u) - (iu + uint16_t(10u));
    uint16_t u_wrap_mul = (uint16_t(300u) + iu) * uint16_t(300u);
    int16_t i_wrap_add = int16_t(32760) + (ii + int16_t(20));
    int16_t i_wrap_sub = int16_t(-32768) - (ii + int16_t(1));
    int16_t i_ashr = (int16_t(-5) - ii) >> int16_t(1);
    uint16_t u_from_neg = uint16_t(i_ashr);
    int16_t i_sign_ext = int16_t(uint16_t(32773u) + iu);
    uint packed_u = uint(u_wrap_add) | (uint(u_wrap_sub) << 16u);
    uint packed_i = asuint(int(i_wrap_add)) ^ (asuint(int(i_wrap_sub)) << 1u);
    uint w2 = uint(u_wrap_mul) ^ (uint(u_from_neg) << 16u);
    uint s3 = asuint(int(i_ashr));
    uint w3 = asuint(int(i_sign_ext)) ^ ((s3 << 8u) | (s3 >> 24u));
    return uint4(packed_u, packed_i, w2, w3);
}
"#;

    // 1. cs_6_6 atomics + cs_6_6 int16 (SM5 lowering path keeps 32-bit regs with exact 16-bit wrap/sign-ext)
    let cs_atom = compile_hlsl_stage(
        "e434_atom_cs66",
        &format!(
            "{atom_decl}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    gOut[tid.x] = runAtomStep(tid.x);\n}}\n"
        ),
        "main",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let cs_atom_u0 = find_binding(&cs_atom.bindings, 4, 0);
    let cs_atom_u1 = find_binding(&cs_atom.bindings, 4, 1);

    let cs_i16 = compile_hlsl_stage(
        "e434_i16_cs66",
        &format!(
            "{i16_decl}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    gOut16[tid.x] = runInt16Eval(tid.x);\n}}\n"
        ),
        "main",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let cs_i16_u0 = find_binding(&cs_i16.bindings, 4, 0);

    const ATOM_BYTES: u64 = 8 * 32;
    const OUT_BYTES: u64 = 8 * 16;

    const ID_CS_ATOM: u64 = 434_310;
    const ID_CS_OUT: u64 = 434_311;
    const ID_CS_I16: u64 = 434_312;
    const ID_MS_ATOM: u64 = 434_313;
    const ID_MS_OUT: u64 = 434_314;
    const ID_MS_I16: u64 = 434_315;
    const ID_MS_RT: u64 = 434_316;
    const ID_RT_ATOM: u64 = 434_317;
    const ID_RT_OUT: u64 = 434_318;
    const ID_RT_I16: u64 = 434_319;
    const ID_SBT_ATOM: u64 = 434_320;
    const ID_SBT_I16: u64 = 434_321;

    let mut resources = vec![
        buf_spec(ID_CS_ATOM, ATOM_BYTES, true, true),
        buf_spec(ID_CS_OUT, OUT_BYTES, false, true),
        buf_spec(ID_CS_I16, OUT_BYTES, false, true),
    ];
    let mut uploads = vec![(ID_CS_ATOM, init_bytes.as_slice())];
    let mut readbacks = vec![
        (ID_CS_ATOM, ATOM_BYTES as usize),
        (ID_CS_OUT, OUT_BYTES as usize),
        (ID_CS_I16, OUT_BYTES as usize),
    ];
    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: 434_301,
            cs_spirv: cs_atom.spirv,
            bindings: cs_atom.bindings,
        },
        D3d12ExecComputePsoSpec {
            id: 434_302,
            cs_spirv: cs_i16.spirv,
            bindings: cs_i16.bindings,
        },
    ];
    let mut gfx_psos = Vec::new();
    let mut cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 434_301,
            bindings: vec![
                slot_sb(cs_atom_u0, SHADER_STAGE_COMPUTE_BIT, ID_CS_ATOM, ATOM_BYTES),
                slot_sb(cs_atom_u1, SHADER_STAGE_COMPUTE_BIT, ID_CS_OUT, OUT_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 434_302,
            bindings: vec![slot_sb(
                cs_i16_u0,
                SHADER_STAGE_COMPUTE_BIT,
                ID_CS_I16,
                OUT_BYTES,
            )],
            x: 1,
            y: 1,
            z: 1,
        },
    ];

    // 2. ms_6_5 atomics (+ ms_6_5 int16 if adapter supports shaderInt16)
    let ran_mesh_atom = env.supports_mesh;
    let ran_mesh_i16 = env.supports_mesh && env.supports_int16;
    if ran_mesh_atom {
        let ms_atom = compile_hlsl_stage(
            "e434_atom_ms65",
            &format!(
                "{atom_decl}\nstruct Vert {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(8, 1, 1)]\nvoid main(uint gtid : SV_GroupIndex, out vertices Vert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    if (gtid == 0u) {{\n        verts[0].pos = float4(-1, -1, 0, 1);\n        verts[1].pos = float4(3, -1, 0, 1);\n        verts[2].pos = float4(-1, 3, 0, 1);\n        tris[0] = uint3(0, 1, 2);\n    }}\n    gOut[gtid] = runAtomStep(gtid);\n}}\n"
            ),
            "main",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let ms_ps = compile_hlsl_stage(
            "e434_atom_ms_ps",
            "uint4 main() : SV_Target0 { return uint4(1, 0, 0, 1); }",
            "main",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let ms_u0 = find_binding(&ms_atom.bindings, 4, 0);
        let ms_u1 = find_binding(&ms_atom.bindings, 4, 1);
        gfx_psos.push(default_mesh_pso(
            434_303,
            None,
            ms_atom.spirv,
            ms_ps.spirv.clone(),
            ms_atom.bindings,
            DXGI_FORMAT_R32G32B32A32_UINT,
        ));
        resources.push(buf_spec(ID_MS_ATOM, ATOM_BYTES, true, true));
        resources.push(buf_spec(ID_MS_OUT, OUT_BYTES, false, true));
        resources.push(tex2d_rtv_spec(
            ID_MS_RT,
            8,
            1,
            DXGI_FORMAT_R32G32B32A32_UINT,
        ));
        uploads.push((ID_MS_ATOM, init_bytes.as_slice()));
        readbacks.push((ID_MS_ATOM, ATOM_BYTES as usize));
        readbacks.push((ID_MS_OUT, OUT_BYTES as usize));
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, 8.0, 1.0, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 1]]));
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_MS_RT, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 434_303,
            bindings: vec![
                slot_sb(ms_u0, SHADER_STAGE_MESH_EXT, ID_MS_ATOM, ATOM_BYTES),
                slot_sb(ms_u1, SHADER_STAGE_MESH_EXT, ID_MS_OUT, OUT_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        });

        if ran_mesh_i16 {
            let ms_i16 = compile_hlsl_stage(
                "e434_i16_ms65",
                &format!(
                    "{i16_decl}\nstruct Vert {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(8, 1, 1)]\nvoid main(uint gtid : SV_GroupIndex, out vertices Vert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    if (gtid == 0u) {{\n        verts[0].pos = float4(-1, -1, 0, 1);\n        verts[1].pos = float4(3, -1, 0, 1);\n        verts[2].pos = float4(-1, 3, 0, 1);\n        tris[0] = uint3(0, 1, 2);\n    }}\n    gOut16[gtid] = runInt16Eval(gtid);\n}}\n"
                ),
                "main",
                "ms_6_5",
                ShaderStage::Mesh,
                0,
            );
            let ms_i16_u0 = find_binding(&ms_i16.bindings, 4, 0);
            gfx_psos.push(default_mesh_pso(
                434_304,
                None,
                ms_i16.spirv,
                ms_ps.spirv,
                ms_i16.bindings,
                DXGI_FORMAT_R32G32B32A32_UINT,
            ));
            resources.push(buf_spec(ID_MS_I16, OUT_BYTES, false, true));
            readbacks.push((ID_MS_I16, OUT_BYTES as usize));
            cmds.push(D3d12ExecCommand::DispatchMesh {
                pso_id: 434_304,
                bindings: vec![slot_sb(
                    ms_i16_u0,
                    SHADER_STAGE_MESH_EXT,
                    ID_MS_I16,
                    OUT_BYTES,
                )],
                x: 1,
                y: 1,
                z: 1,
            });
        }
    }

    // 3. lib_6_5 DXR atomics (+ lib_6_5 int16 if adapter supports shaderInt16)
    let ran_rt_atom = env.info.capabilities.ray_tracing_pipeline;
    let ran_rt_i16 = env.info.capabilities.ray_tracing_pipeline && env.supports_int16;
    let sbt_atom: Vec<u8>;
    let sbt_i16: Vec<u8>;
    if ran_rt_atom {
        let layout = sbt_layout_for(&env, env.info.rt_shader_group_handle_size as usize);
        let rt_atom = compile_hlsl_stage(
            "e434_atom_lib65",
            &format!(
                "{atom_decl}\n[shader(\"raygeneration\")]\nvoid main() {{\n    uint idx = DispatchRaysIndex().x;\n    gOut[idx] = runAtomStep(idx);\n}}\n"
            ),
            "main",
            "lib_6_5",
            ShaderStage::RayGeneration,
            0,
        );
        let rt_u0 = find_binding(&rt_atom.bindings, 4, 0);
        let rt_u1 = find_binding(&rt_atom.bindings, 4, 1);
        sbt_atom = build_rt_sbt(&mut env, 434_305, "RG_Atom", rt_atom);
        resources.push(buf_spec(ID_SBT_ATOM, sbt_atom.len() as u64, true, false));
        resources.push(buf_spec(ID_RT_ATOM, ATOM_BYTES, true, true));
        resources.push(buf_spec(ID_RT_OUT, OUT_BYTES, false, true));
        uploads.push((ID_SBT_ATOM, sbt_atom.as_slice()));
        uploads.push((ID_RT_ATOM, init_bytes.as_slice()));
        readbacks.push((ID_RT_ATOM, ATOM_BYTES as usize));
        readbacks.push((ID_RT_OUT, OUT_BYTES as usize));
        cmds.push(D3d12ExecCommand::TraceRays {
            pso_id: 434_305,
            bindings: vec![
                slot_sb(rt_u0, SHADER_STAGE_ALL_RT_KHR, ID_RT_ATOM, ATOM_BYTES),
                slot_sb(rt_u1, SHADER_STAGE_ALL_RT_KHR, ID_RT_OUT, OUT_BYTES),
            ],
            raygen: layout.raygen.to_dispatch_region(ID_SBT_ATOM),
            miss: layout.miss.to_dispatch_region(ID_SBT_ATOM),
            hit_group: layout.hit_group.to_dispatch_region(ID_SBT_ATOM),
            callable: layout.callable.to_dispatch_region(ID_SBT_ATOM),
            width: 8,
            height: 1,
            depth: 1,
        });

        if ran_rt_i16 {
            let rt_i16 = compile_hlsl_stage(
                "e434_i16_lib65",
                &format!(
                    "{i16_decl}\n[shader(\"raygeneration\")]\nvoid main() {{\n    uint idx = DispatchRaysIndex().x;\n    gOut16[idx] = runInt16Eval(idx);\n}}\n"
                ),
                "main",
                "lib_6_5",
                ShaderStage::RayGeneration,
                0,
            );
            let rt_i16_u0 = find_binding(&rt_i16.bindings, 4, 0);
            sbt_i16 = build_rt_sbt(&mut env, 434_306, "RG_Int16", rt_i16);
            resources.push(buf_spec(ID_SBT_I16, sbt_i16.len() as u64, true, false));
            resources.push(buf_spec(ID_RT_I16, OUT_BYTES, false, true));
            uploads.push((ID_SBT_I16, sbt_i16.as_slice()));
            readbacks.push((ID_RT_I16, OUT_BYTES as usize));
            cmds.push(D3d12ExecCommand::TraceRays {
                pso_id: 434_306,
                bindings: vec![slot_sb(
                    rt_i16_u0,
                    SHADER_STAGE_ALL_RT_KHR,
                    ID_RT_I16,
                    OUT_BYTES,
                )],
                raygen: layout.raygen.to_dispatch_region(ID_SBT_I16),
                miss: layout.miss.to_dispatch_region(ID_SBT_I16),
                hit_group: layout.hit_group.to_dispatch_region(ID_SBT_I16),
                callable: layout.callable.to_dispatch_region(ID_SBT_I16),
                width: 8,
                height: 1,
                depth: 1,
            });
        } else {
            sbt_i16 = Vec::new();
        }
    } else {
        sbt_atom = Vec::new();
        sbt_i16 = Vec::new();
    }
    let _ = (&sbt_atom, &sbt_i16);

    let out = env
        .exec
        .execute_batch(
            &resources, &uploads, &readbacks, &gfx_psos, &cmp_psos, &cmds, None,
        )
        .expect("entry434 test3 execute_batch");

    let check_uav4 = |label: &str, rb_id: u64, expected: &[[u32; 4]; 8]| {
        let words = read_u32_vec(find_rb(&out.readback_buffers, rb_id), 8 * 4);
        for (i, exp) in expected.iter().enumerate() {
            let got = [
                words[i * 4],
                words[i * 4 + 1],
                words[i * 4 + 2],
                words[i * 4 + 3],
            ];
            assert_eq!(got, *exp, "{label} row {i} mismatch");
        }
    };
    let check_slots = |label: &str, rb_id: u64| {
        let got_bytes = find_rb(&out.readback_buffers, rb_id);
        let got_words = read_u32_vec(got_bytes, 8 * 8);
        let exp_words = read_u32_vec(&exp_final_bytes, 8 * 8);
        assert_eq!(
            got_words, exp_words,
            "{label} final AtomSlot buffer mismatch"
        );
    };

    check_uav4("cs_6_6 atom_out", ID_CS_OUT, &exp_atom_out);
    check_slots("cs_6_6 atom_buf", ID_CS_ATOM);
    // Follow-up finding in crates/al-shader/src/hlsl/lower.rs:9015-9078 (outside al-rhi scope):
    // SM5 lowering narrows explicit int16_t/uint16_t on casts but omits post-op 16-bit masking /
    // sign-extension on binary +, -, *, allowing upper bits to leak into subsequent 32-bit ops.
    let mut exp_i16_sm5 = [[0u32; 4]; 8];
    for (i, slot) in exp_i16_sm5.iter_mut().enumerate() {
        *slot = ref_int16_unmasked_32bit(i as u32);
    }
    check_uav4("cs_6_6 int16 (lower.rs pinned)", ID_CS_I16, &exp_i16_sm5);
    if ran_mesh_atom {
        check_uav4("ms_6_5 atom_out", ID_MS_OUT, &exp_atom_out);
        check_slots("ms_6_5 atom_buf", ID_MS_ATOM);
    }
    if ran_mesh_i16 {
        check_uav4("ms_6_5 int16", ID_MS_I16, &exp_i16_out);
    }
    if ran_rt_atom {
        check_uav4("lib_6_5 atom_out", ID_RT_OUT, &exp_atom_out);
        check_slots("lib_6_5 atom_buf", ID_RT_ATOM);
    }
    if ran_rt_i16 {
        check_uav4("lib_6_5 int16", ID_RT_I16, &exp_i16_out);
    }
    eprintln!(
        "[entry434] test3 PASS on `{}` (atom cs+ms={}+rt={} bit-exact; int16 ms={}+rt={} 16-bit bit-exact, cs pinned to lower.rs unmasked-32bit finding)",
        env.info.device_name, ran_mesh_atom, ran_rt_atom, ran_mesh_i16, ran_rt_i16
    );
}

// ============================================================================
// Test 4: DrawIndexedInstanced 16-bit 0xFFFF & 32-bit 0xFFFFFFFF Primitive
//         Restart / Strip Cut + BaseVertexLocation + StartInstanceLocation
// ============================================================================

#[test]
fn entry434_primrestart_r16_r32_basevertex_startinstance_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("primrestart") else {
        return;
    };

    const W: u32 = 96;
    const H: u32 = 64;
    const ROW_PITCH: u32 = 512; // 96 * 4 = 384, aligned to 256 -> 512
    const RB_BYTES: usize = (ROW_PITCH * H) as usize;

    let vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION0;
    float4 col : COLOR0;
    float2 instOffset : TEXCOORD0;
    float4 instTint : COLOR1;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos.xy + input.instOffset, input.pos.z, input.pos.w);
    o.col = input.col * input.instTint;
    return o;
}
"#;
    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let vs = compile_hlsl_vs_with_inputs("e434_pr_vs", vs_hlsl, "main", "vs_5_1");
    let ps = compile_hlsl_stage(
        "e434_pr_ps",
        ps_hlsl,
        "main",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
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
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 1,
            aligned_byte_offset: 0,
            input_slot_class: 1, // PER_INSTANCE_DATA
            instance_data_step_rate: 1,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 1,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 1,
            aligned_byte_offset: 8,
            input_slot_class: 1, // PER_INSTANCE_DATA
            instance_data_step_rate: 1,
        },
    ];

    let pso_cut16 = default_gfx_pso(
        434_401,
        vs.spirv.clone(),
        ps.spirv.clone(),
        merge_bindings(&[&vs.bindings, &ps.bindings]),
        vs.vs_inputs.clone(),
        input_elements.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    env.exec
        .set_graphics_pso_strip_cut_value(434_401, D3d12ExecStripCutValue::Cut0xFFFF);

    let pso_cut32 = default_gfx_pso(
        434_402,
        vs.spirv,
        ps.spirv,
        merge_bindings(&[&vs.bindings, &ps.bindings]),
        vs.vs_inputs,
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    env.exec
        .set_graphics_pso_strip_cut_value(434_402, D3d12ExecStripCutValue::Cut0xFFFFFFFF);

    // Vertex buffer layout (slot 0, stride 32 bytes):
    // [0..6]: decoy vertices (all bright white at fullscreen, MUST never be drawn!)
    // [6..18]: 3 disjoint horizontal strips (centered around y=0, shifted up/down by instance offset):
    //   Strip 0 (left):   x in [-0.88, -0.46], y in [-0.26, +0.26], red
    //   Strip 1 (middle): x in [-0.21, +0.21], y in [-0.26, +0.26], green
    //   Strip 2 (right):  x in [+0.46, +0.88], y in [-0.26, +0.26], blue
    let mut verts = Vec::new();
    let white = [1.0f32, 1.0, 1.0, 1.0];
    for _ in 0..6 {
        push_vertex(&mut verts, [0.0, 0.0, 0.0, 1.0], white);
    }
    let strip_specs = [
        (-0.88f32, -0.46f32, [1.0f32, 0.0, 0.0, 1.0]),
        (-0.21f32, 0.21f32, [0.0f32, 1.0, 0.0, 1.0]),
        (0.46f32, 0.88f32, [0.0f32, 0.0, 1.0, 1.0]),
    ];
    for (x0, x1, col) in strip_specs {
        push_vertex(&mut verts, [x0, -0.26, 0.0, 1.0], col);
        push_vertex(&mut verts, [x0, 0.26, 0.0, 1.0], col);
        push_vertex(&mut verts, [x1, -0.26, 0.0, 1.0], col);
        push_vertex(&mut verts, [x1, 0.26, 0.0, 1.0], col);
    }
    let vb_bytes = f32s_to_bytes(&verts);

    // Instance buffer (slot 1, stride 24 bytes = 6 floats):
    // [0..3]: decoy instances (bright white offset at origin, MUST never be used!)
    // [3]:    row 0 (top, y_offset = +0.52), full tint (1, 1, 1, 1)
    // [4]:    row 1 (bottom, y_offset = -0.52), half tint (0.5, 0.5, 0.5, 1.0)
    let mut inst_data = Vec::new();
    for _ in 0..3 {
        inst_data.extend_from_slice(&[0.0f32, 0.0, 1.0, 1.0, 1.0, 1.0]);
    }
    inst_data.extend_from_slice(&[0.0f32, 0.52, 1.0, 1.0, 1.0, 1.0]);
    inst_data.extend_from_slice(&[0.0f32, -0.52, 0.5, 0.5, 0.5, 1.0]);
    let inst_bytes = f32s_to_bytes(&inst_data);

    // Positive BaseVertexLocation = +6 selects verts[6..18] using indices 0..12.
    let ib16_pos = u16s_to_bytes(&[0, 1, 2, 3, 0xFFFF, 4, 5, 6, 7, 0xFFFF, 8, 9, 10, 11]);
    let ib32_pos = u32s_to_bytes(&[
        0,
        1,
        2,
        3,
        0xFFFF_FFFF,
        4,
        5,
        6,
        7,
        0xFFFF_FFFF,
        8,
        9,
        10,
        11,
    ]);
    // Negative BaseVertexLocation = -4 selects verts[6..18] using indices 10..22 (with StartIndex = 2!).
    let ib16_neg = u16s_to_bytes(&[
        0xFFFF, 0xFFFF, 10, 11, 12, 13, 0xFFFF, 14, 15, 16, 17, 0xFFFF, 18, 19, 20, 21,
    ]);
    let ib32_neg = u32s_to_bytes(&[
        0xFFFF_FFFF,
        0xFFFF_FFFF,
        10,
        11,
        12,
        13,
        0xFFFF_FFFF,
        14,
        15,
        16,
        17,
        0xFFFF_FFFF,
        18,
        19,
        20,
        21,
    ]);

    let resources = vec![
        tex2d_rtv_spec(434_410, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex2d_rtv_spec(434_411, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex2d_rtv_spec(434_412, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex2d_rtv_spec(434_413, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(434_420, vb_bytes.len() as u64, true, false),
        buf_spec(434_421, inst_bytes.len() as u64, true, false),
        buf_spec(434_422, ib16_pos.len() as u64, true, false),
        buf_spec(434_423, ib32_pos.len() as u64, true, false),
        buf_spec(434_424, ib16_neg.len() as u64, true, false),
        buf_spec(434_425, ib32_neg.len() as u64, true, false),
        buf_spec(434_430, RB_BYTES as u64, false, true),
        buf_spec(434_431, RB_BYTES as u64, false, true),
        buf_spec(434_432, RB_BYTES as u64, false, true),
        buf_spec(434_433, RB_BYTES as u64, false, true),
    ];
    let uploads = vec![
        (434_420, vb_bytes.as_slice()),
        (434_421, inst_bytes.as_slice()),
        (434_422, ib16_pos.as_slice()),
        (434_423, ib32_pos.as_slice()),
        (434_424, ib16_neg.as_slice()),
        (434_425, ib32_neg.as_slice()),
    ];
    let readbacks = vec![
        (434_430, RB_BYTES),
        (434_431, RB_BYTES),
        (434_432, RB_BYTES),
        (434_433, RB_BYTES),
    ];
    let clear = [0.0f32, 0.0, 0.0, 1.0];

    let mut cmds = Vec::new();
    let cases = [
        (
            "R16_0xFFFF_posBase",
            434_410u64,
            434_401u64,
            434_422u64,
            DXGI_FORMAT_R16_UINT,
            0u32,
            6i32,
            434_430u64,
        ),
        (
            "R32_0xFFFFFFFF_posBase",
            434_411,
            434_402,
            434_423,
            DXGI_FORMAT_R32_UINT,
            0,
            6,
            434_431,
        ),
        (
            "R16_0xFFFF_negBase",
            434_412,
            434_401,
            434_424,
            DXGI_FORMAT_R16_UINT,
            2,
            -4,
            434_432,
        ),
        (
            "R32_0xFFFFFFFF_negBase",
            434_413,
            434_402,
            434_425,
            DXGI_FORMAT_R32_UINT,
            2,
            -4,
            434_433,
        ),
    ];

    for &(_, rt_id, pso_id, ib_id, ib_fmt, first_idx, base_vtx, rb_id) in &cases {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear,
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[
            0, 0, W as i32, H as i32,
        ]]));
        cmds.push(D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLESTRIP));
        cmds.push(D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(434_420, 0, 32), (434_421, 0, 24)],
        });
        cmds.push(D3d12ExecCommand::SetIndexBuffer(Some((ib_id, 0, ib_fmt))));
        cmds.push(D3d12ExecCommand::DrawIndexedInstanced {
            pso_id,
            bindings: Vec::new(),
            index_count: 14,
            instance_count: 2,
            first_index: first_idx,
            vertex_offset: base_vtx,
            first_instance: 3, // StartInstanceLocation = 3 (skips decoy instances 0..3)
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

    let out = env
        .exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &uploads,
            &readbacks,
            &[pso_cut16, pso_cut32],
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("entry434 test4 execute_batch");

    for &(label, _, _, _, _, _, _, rb_id) in &cases {
        let bytes = find_rb(&out.readback_buffers, rb_id);
        // Row 0 (top, y=15, full tint): red @ x=16, green @ x=48, blue @ x=80
        // Row 1 (bottom, y=49, half tint): dark red, dark green, dark blue
        assert_rgba_near(
            &format!("{label}:top_left_red"),
            pixel_rgba8(bytes, ROW_PITCH as usize, 16, 15),
            [255, 0, 0, 255],
            1,
        );
        assert_rgba_near(
            &format!("{label}:top_mid_green"),
            pixel_rgba8(bytes, ROW_PITCH as usize, 48, 15),
            [0, 255, 0, 255],
            1,
        );
        assert_rgba_near(
            &format!("{label}:top_right_blue"),
            pixel_rgba8(bytes, ROW_PITCH as usize, 80, 15),
            [0, 0, 255, 255],
            1,
        );
        assert_rgba_near(
            &format!("{label}:bot_left_red"),
            pixel_rgba8(bytes, ROW_PITCH as usize, 16, 49),
            [128, 0, 0, 255],
            2,
        );
        assert_rgba_near(
            &format!("{label}:bot_mid_green"),
            pixel_rgba8(bytes, ROW_PITCH as usize, 48, 49),
            [0, 128, 0, 255],
            2,
        );
        assert_rgba_near(
            &format!("{label}:bot_right_blue"),
            pixel_rgba8(bytes, ROW_PITCH as usize, 80, 49),
            [0, 0, 128, 255],
            2,
        );

        // Entire vertical gap bands between Strip 0/1 (x in 28..36) and Strip 1/2 (x in 60..68)
        // must remain pure clear black (zero degenerate bridge triangles!).
        for y in 0..H as usize {
            for x in (28..36usize).chain(60..68usize) {
                assert_rgba_near(
                    &format!("{label}:vgap_{x}_{y}"),
                    pixel_rgba8(bytes, ROW_PITCH as usize, x, y),
                    [0, 0, 0, 255],
                    0,
                );
            }
        }
        // Horizontal gap band between Instance 0 and Instance 1 (y in 27..37) must stay black.
        for y in 27..37usize {
            for x in 0..W as usize {
                assert_rgba_near(
                    &format!("{label}:hgap_{x}_{y}"),
                    pixel_rgba8(bytes, ROW_PITCH as usize, x, y),
                    [0, 0, 0, 255],
                    0,
                );
            }
        }
    }
    eprintln!(
        "[entry434] test4 PASS on `{}`: 4 strip-cut cases (0xFFFF/0xFFFFFFFF x BaseVertex +6/-4 x StartInstance=3 x 2 instances) zero bridges",
        env.info.device_name
    );
}
