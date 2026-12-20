//! Entry #441: Live RTX 4060 Ti + WSL Lavapipe GPU E2E suite covering:
//! 1. Entry #439 `RWByteAddressBuffer` 32-bit and 64-bit atomics (`InterlockedAdd`, `And`, `Or`,
//!    `Xor`, `Min`, `Max`, `Exchange`, `CompareStore`, `CompareExchange`, plus `*64` forms) and
//!    mixed 32/64-bit `RWStructuredBuffer<Node64>` struct-field atomics across `cs_6_6`, `ps_6_6`,
//!    `ms_6_5`, and DXR `lib_6_5` (gating `Int64Atomics`, mesh, and RT cleanly on adapter caps).
//! 2. D3D12 `ExecuteIndirect` state-changing command signature execution paths inside `al-rhi`:
//!    per-draw inline root constants (`InlineConstants`), per-draw Vertex Buffer View changes
//!    (distinct buffer, non-zero offset, different stride), per-draw Index Buffer View changes
//!    (`R16_UINT` / `R32_UINT` with non-zero offsets), `DrawIndexedIndirect` with `CountBuffer`
//!    clamping (`0`, partial `2/4`, and over-max `6 -> 3`), and chained `DispatchIndirect` at
//!    non-zero offsets (active and zero-group).
//! 3. `ClearUnorderedAccessViewUint` / `ClearUnorderedAccessViewFloat` (`ClearTextureRegion` and
//!    `FillBuffer`) across `Texture2D` (UINT + FLOAT), `Texture2DArray` (single sub-slice clear
//!    preserving sibling slices), `Texture3D` (z sub-box preserving outer slices), and
//!    `RWByteAddressBuffer` (uniform word, distinct `uint4`, distinct `float4`), combined with
//!    non-zero offset `CopyBufferRegion` and `CopyTextureToTextureRegion` sub-boxes in one batch.
//! 4. Split dynamic rendering `LoadOp`/`StoreOp` preservation across 3 separate passes (Pass 1
//!    `Clear+Store` color+depth -> split -> Pass 2 `Load+Store` partial overwrite with depth
//!    write -> mid-batch snapshot split -> Pass 3 `Load+Store` depth test with depth write off),
//!    verifying every pixel of both color and depth buffers survives intact.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment,
    SbtBufferLayout, SbtRecord, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R8G8B8A8_UINT: u32 = 30;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R16_UINT: u32 = 57;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x4;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x10;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x800;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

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
    let dir = std::env::temp_dir().join(format!("al_entry441_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_int64: bool,
    supports_buf_int64_atomics: bool,
    supports_mesh: bool,
    supports_rt: bool,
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
            eprintln!("[entry441 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_int64 = vk_dev.supports_shader_int64();
    let supports_buf_int64_atomics = vk_dev.supports_shader_buffer_int64_atomics();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_rt = info.capabilities.ray_tracing_pipeline;
    eprintln!(
        "[entry441] {label}: adapter=`{}` vendor=0x{:04x} int64={} buf_atom64={} mesh={} rt_pipe={}",
        info.device_name,
        info.vendor_id,
        supports_int64,
        supports_buf_int64_atomics,
        supports_mesh,
        supports_rt,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_int64,
        supports_buf_int64_atomics,
        supports_mesh,
        supports_rt,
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
            .unwrap_or_else(|e| panic!("{label}: compile_dxbc_to_spirv failed ({target}): {e:?}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: VS pre-opt validate_spirv failed: {e:?}"));
    let (words, _) = optimize_spirv_with_stats(compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: VS spv_opt failed: {e:?}"));
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("{label}: VS post-opt validate_spirv failed: {e:?}"));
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

fn tex2d_dsv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: true,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn tex2d_array_spec(
    id: u64,
    width: u32,
    height: u32,
    array_size: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn tex3d_spec(
    id: u64,
    width: u32,
    height: u32,
    depth: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 4,
            width,
            height,
            depth_or_array_size: depth,
            mip_levels: 1,
            sample_count: 1,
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
    pso.ms_spirv = Some(ms_spirv);
    pso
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

fn slot_inline_consts(
    b: D3d12ExecShaderBindingSpec,
    stages: u32,
    words: Vec<u32>,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::InlineConstants { words },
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
        .map(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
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

fn read_rgba8_at(bytes: &[u8], pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_f32_at(bytes: &[u8], pitch: usize, x: usize, y: usize) -> f32 {
    let off = y * pitch + x * 4;
    f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn push_u32s(out: &mut Vec<u8>, words: &[u32]) {
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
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
    pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles[export_name]),
        &[],
        &[],
        &[],
    )
    .unwrap_or_else(|e| panic!("pack_sbt_buffer({export_name}) failed: {e:?}"))
    .0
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
// Test 1: Entry #439 RWByteAddressBuffer 32-bit/64-bit Atomics and Mixed
//         RWStructuredBuffer<Node64> 64-bit Struct-Field Atomics Across Stages
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Node64Host {
    tag: u32,
    pad0: u32,
    u64sum: u64,
    i64min: i64,
    u64xor: u64,
    pair64_x: u64,
    pair64_y: u64,
}

const _: () = assert!(std::mem::size_of::<Node64Host>() == 48);

fn node64_to_bytes(nodes: &[Node64Host]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nodes.len() * 48);
    for n in nodes {
        out.extend_from_slice(&n.tag.to_le_bytes());
        out.extend_from_slice(&n.pad0.to_le_bytes());
        out.extend_from_slice(&n.u64sum.to_le_bytes());
        out.extend_from_slice(&n.i64min.to_le_bytes());
        out.extend_from_slice(&n.u64xor.to_le_bytes());
        out.extend_from_slice(&n.pair64_x.to_le_bytes());
        out.extend_from_slice(&n.pair64_y.to_le_bytes());
    }
    out
}

fn bytes_to_node64(bytes: &[u8]) -> Vec<Node64Host> {
    assert_eq!(bytes.len() % 48, 0);
    bytes
        .chunks_exact(48)
        .map(|c| Node64Host {
            tag: u32::from_le_bytes(c[0..4].try_into().unwrap()),
            pad0: u32::from_le_bytes(c[4..8].try_into().unwrap()),
            u64sum: u64::from_le_bytes(c[8..16].try_into().unwrap()),
            i64min: i64::from_le_bytes(c[16..24].try_into().unwrap()),
            u64xor: u64::from_le_bytes(c[24..32].try_into().unwrap()),
            pair64_x: u64::from_le_bytes(c[32..40].try_into().unwrap()),
            pair64_y: u64::from_le_bytes(c[40..48].try_into().unwrap()),
        })
        .collect()
}

fn seed_bab32(idx: usize) -> [u32; 16] {
    let i = idx as u32;
    [
        10 + i * 3,                       // +0: Add(5 + i)
        0xF0F0_0FF0 ^ i,                  // +4: And(0xFF00_F0F0)
        0x0010_0001 | i,                  // +8: Or(0x00F0_0002)
        0xAAAA_5555 ^ i,                  // +12: Xor(0x55AA_0F0F)
        12 + i,                           // +16: Min(10 + 2*i)
        8 + i,                            // +20: Max(6 + 2*i)
        100 + i,                          // +24: Exchange(42 + i)
        if idx % 2 == 0 { 1 } else { 9 }, // +28: CompareStore(1, 2)
        if idx % 2 == 0 { 3 } else { 7 }, // +32: CompareExchange(3, 4)
        0xDEAD_0000 | i,                  // +36: sentinel untouched
        0xBEEF_0000 | i,                  // +40: sentinel untouched
        0,
        0,
        0,
        0,
        0,
    ]
}

fn ref_bab32(words: &mut [u32], idx: usize) -> [u32; 4] {
    let i = idx as u32;
    let b = idx * 16;
    let o_add = words[b];
    words[b] = words[b].wrapping_add(5 + i);

    let o_and = words[b + 1];
    words[b + 1] &= 0xFF00_F0F0;

    let o_or = words[b + 2];
    words[b + 2] |= 0x00F0_0002;

    let o_xor = words[b + 3];
    words[b + 3] ^= 0x55AA_0F0F;

    let o_min = words[b + 4];
    words[b + 4] = words[b + 4].min(10 + 2 * i);

    let o_max = words[b + 5];
    words[b + 5] = words[b + 5].max(6 + 2 * i);

    let o_ex = words[b + 6];
    words[b + 6] = 42 + i;

    if words[b + 7] == 1 {
        words[b + 7] = 2;
    }

    let o_ce = words[b + 8];
    if words[b + 8] == 3 {
        words[b + 8] = 4;
    }

    [o_add ^ o_min, o_max ^ o_and, o_or ^ o_xor, o_ex ^ o_ce]
}

fn seed_bab64(idx: usize) -> [u64; 10] {
    let i = idx as u64;
    [
        0x0000_0001_FFFF_FFFE + i, // +0: Add64(7) crosses 32-bit carry
        0xFFFF_FFFF_1234_5678,     // +8: And64(0xFFFF_0000_FFFF_0000)
        0x0001_0000_0002_0000,     // +16: Or64(0x0000_FFFF_0000_FFFF)
        0x0123_4567_89AB_CDEF,     // +24: Xor64(0xAAAA_AAAA_AAAA_AAAA)
        if idx % 2 == 0 { 2 } else { (-12i64) as u64 }, // +32: Min64(-9) signed
        10 + i * 5,                // +40: Max64(15) (unsuffixed uint64_t on GPU)
        0x1111_2222_3333_4444 + i, // +48: Exchange64(0x9999_8888_7777_6666)
        if idx % 2 == 0 {
            0x1000_0000_0000_0001
        } else {
            0x2000_0000_0000_0001
        }, // +56: CompareStore64
        if idx % 2 == 0 {
            0x3000_0000_0000_0003
        } else {
            0x4000_0000_0000_0003
        }, // +64: CompareExchange64
        0xCAFE_BABE_DEAD_BEEF ^ i, // +72: sentinel untouched
    ]
}

fn seed_node64(idx: usize) -> Node64Host {
    let i = idx as u64;
    Node64Host {
        tag: 0x100 + idx as u32,
        pad0: 0,
        u64sum: 0x0000_0002_FFFF_FFF8 + i,
        i64min: if idx % 2 == 0 { 10 } else { -20 },
        u64xor: 0x0F0F_0F0F_F0F0_F0F0 ^ i,
        pair64_x: 0x1357_9BDF_2468_ACE0 + i,
        pair64_y: 0xFFFF_F0F0_ABCD_1234,
    }
}

fn ref_atom64(bab: &mut [u64], nodes: &mut [Node64Host], idx: usize) -> [u32; 4] {
    let i = idx as u64;
    let b = idx * 10;

    let o_raw_add = bab[b];
    bab[b] = bab[b].wrapping_add(7);

    let o_raw_and = bab[b + 1];
    bab[b + 1] &= 0xFFFF_0000_FFFF_0000;

    let o_raw_or = bab[b + 2];
    bab[b + 2] |= 0x0000_FFFF_0000_FFFF;

    let o_raw_xor = bab[b + 3];
    bab[b + 3] ^= 0xAAAA_AAAA_AAAA_AAAA;

    let old_raw_min = bab[b + 4] as i64;
    bab[b + 4] = (old_raw_min.min(-9)) as u64;

    let o_raw_max = bab[b + 5];
    bab[b + 5] = o_raw_max.max(15 + i);

    let o_raw_ex = bab[b + 6];
    bab[b + 6] = 0x9999_8888_7777_6666 + i;

    if bab[b + 7] == 0x1000_0000_0000_0001 {
        bab[b + 7] = 0x5555_0000_0000_0002;
    }

    let o_raw_ce = bab[b + 8];
    if o_raw_ce == 0x3000_0000_0000_0003 {
        bab[b + 8] = 0x6666_0000_0000_0004;
    }

    let n = &mut nodes[idx];
    let o_n_sum = n.u64sum;
    n.u64sum = n.u64sum.wrapping_add(16 + i);
    let o_n_min = n.i64min;
    n.i64min = n.i64min.min(-5);
    n.i64min = n.i64min.max(0);
    let o_n_xor = n.u64xor;
    n.u64xor ^= 0x1234_5678_9ABC_DEF0;
    n.u64xor |= 0xF0;
    let o_n_py = n.pair64_y;
    n.pair64_y &= 0x0F0F_0F0F_0F0F_0F0F;
    let o_n_ex = n.u64sum;
    n.u64sum = 0x0000_0003_0000_0000 + i;
    if n.u64sum == 0x0000_0003_0000_0000 {
        n.u64sum = 0x0000_0004_0000_0001;
    }
    let o_n_ce = n.u64sum;
    if n.u64sum == 0x0000_0003_0000_0002 {
        n.u64sum = 0x0000_0005_0000_0009;
    }

    let w0 = (o_raw_add ^ o_raw_and ^ o_raw_or ^ o_raw_xor) as u32;
    let w1 = (o_raw_max ^ o_raw_ex ^ o_raw_ce ^ (old_raw_min as u64)) as u32;
    let w2 = (o_n_sum ^ o_n_xor ^ o_n_py) as u32;
    let w3 = (o_n_ex ^ o_n_ce ^ (o_n_min as u64)) as u32;
    [w0, w1, w2, w3]
}

#[test]
fn entry441_bab_atomic32_atomic64_node64_all_stages_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("bab_atom64") else {
        return;
    };

    const COUNT: usize = 4;
    const BAB32_BYTES: u64 = (COUNT * 16 * 4) as u64;
    const BAB64_BYTES: u64 = (COUNT * 10 * 8) as u64;
    const NODE64_BYTES: u64 = (COUNT * 48) as u64;
    const OUT_BYTES: u64 = (COUNT * 16) as u64;
    const RT_PITCH: u32 = 256;

    let bab32_decl = r#"
RWByteAddressBuffer gRaw : register(u0);
RWStructuredBuffer<uint4> gOut : register(u1);

uint4 runBab32(uint idx) {
    uint base = idx * 64u;
    uint oAdd = 0u, oAnd = 0u, oOr = 0u, oXor = 0u, oMin = 0u, oMax = 0u, oEx = 0u, oCe = 0u;
    gRaw.InterlockedAdd(base + 0u, 5u + idx, oAdd);
    gRaw.InterlockedAnd(base + 4u, 0xFF00F0F0u, oAnd);
    gRaw.InterlockedOr(base + 8u, 0x00F00002u, oOr);
    gRaw.InterlockedXor(base + 12u, 0x55AA0F0Fu, oXor);
    gRaw.InterlockedMin(base + 16u, 10u + 2u * idx, oMin);
    gRaw.InterlockedMax(base + 20u, 6u + 2u * idx, oMax);
    gRaw.InterlockedExchange(base + 24u, 42u + idx, oEx);
    gRaw.InterlockedCompareStore(base + 28u, 1u, 2u);
    gRaw.InterlockedCompareExchange(base + 32u, 3u, 4u, oCe);
    return uint4(oAdd ^ oMin, oMax ^ oAnd, oOr ^ oXor, oEx ^ oCe);
}
"#;

    let bab32_cs = format!(
        "{bab32_decl}\n[numthreads(4, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    gOut[tid.x] = runBab32(tid.x);\n}}\n"
    );
    let bab32_ps = format!(
        "{bab32_decl}\nuint4 main(float4 pos : SV_Position) : SV_Target0 {{\n    uint ix = uint(pos.x);\n    uint iy = uint(pos.y);\n    if (iy == 0u && ix < 4u) {{\n        uint4 r = runBab32(ix);\n        gOut[ix] = r;\n        return r;\n    }}\n    return uint4(0u, 0u, 0u, 0u);\n}}\n"
    );
    let bab32_ms = format!(
        "{bab32_decl}\nstruct V {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")][numthreads(4, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID, out vertices V verts[4], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(4, 1);\n    gOut[tid.x] = runBab32(tid.x);\n    verts[tid.x].pos = float4(-2.0, -2.0, 0.0, 1.0);\n    if (tid.x == 0u) tris[0] = uint3(0, 1, 2);\n}}\n"
    );
    let bab32_lib = format!(
        "{bab32_decl}\n[shader(\"raygeneration\")]\nvoid main() {{\n    uint tid = DispatchRaysIndex().x;\n    gOut[tid] = runBab32(tid);\n}}\n"
    );

    let a64_decl = r#"
struct Node64 {
    uint tag;
    uint64_t u64sum;
    int64_t i64min;
    uint64_t u64xor;
    uint64_t2 pair64;
};

RWByteAddressBuffer gRaw : register(u0);
RWStructuredBuffer<Node64> gNodes : register(u1);
RWStructuredBuffer<uint4> gOut : register(u2);

uint4 runAtom64(uint idx) {
    uint bo = idx * 80u;
    uint64_t oAdd = 0ull, oAnd = 0ull, oOr = 0ull, oXor = 0ull;
    int64_t oMin = 0ll;
    uint64_t oMax = 0ull, oEx = 0ull, oCe = 0ull;
    gRaw.InterlockedAdd64(bo + 0u, uint64_t(7u), oAdd);
    gRaw.InterlockedAnd64(bo + 8u, 0xFFFF0000FFFF0000ull, oAnd);
    gRaw.InterlockedOr64(bo + 16u, 0x0000FFFF0000FFFFull, oOr);
    gRaw.InterlockedXor64(bo + 24u, 0xAAAAAAAAAAAAAAAAull, oXor);
    gRaw.InterlockedMin64(bo + 32u, int64_t(-9), oMin);
    gRaw.InterlockedMax(bo + 40u, uint64_t(15u + idx), oMax);
    gRaw.InterlockedExchange64(bo + 48u, 0x9999888877776666ull + uint64_t(idx), oEx);
    gRaw.InterlockedCompareStore64(bo + 56u, 0x1000000000000001ull, 0x5555000000000002ull);
    gRaw.InterlockedCompareExchange64(bo + 64u, 0x3000000000000003ull, 0x6666000000000004ull, oCe);

    uint64_t oNSum = 0ull, oNXor = 0ull, oNPy = 0ull, oNEx = 0ull, oNCe = 0ull;
    int64_t oNMin = 0ll;
    InterlockedAdd(gNodes[idx].u64sum, uint64_t(16u + idx), oNSum);
    InterlockedMin(gNodes[idx].i64min, int64_t(-5), oNMin);
    InterlockedMax(gNodes[idx].i64min, int64_t(0));
    InterlockedXor(gNodes[idx].u64xor, 0x123456789ABCDEF0ull, oNXor);
    InterlockedOr64(gNodes[idx].u64xor, 0xF0ull);
    InterlockedAnd(gNodes[idx].pair64.y, 0x0F0F0F0F0F0F0F0Full, oNPy);
    InterlockedExchange64(gNodes[idx].u64sum, 0x0000000300000000ull + uint64_t(idx), oNEx);
    InterlockedCompareStore64(gNodes[idx].u64sum, 0x0000000300000000ull, 0x0000000400000001ull);
    InterlockedCompareExchange(gNodes[idx].u64sum, 0x0000000300000002ull, 0x0000000500000009ull, oNCe);

    uint w0 = uint(oAdd ^ oAnd ^ oOr ^ oXor);
    uint w1 = uint(oMax ^ oEx ^ oCe ^ uint64_t(oMin));
    uint w2 = uint(oNSum ^ oNXor ^ oNPy);
    uint w3 = uint(oNEx ^ oNCe ^ uint64_t(oNMin));
    return uint4(w0, w1, w2, w3);
}
"#;

    let a64_cs = format!(
        "{a64_decl}\n[numthreads(4, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    gOut[tid.x] = runAtom64(tid.x);\n}}\n"
    );
    let a64_ps = format!(
        "{a64_decl}\nuint4 main(float4 pos : SV_Position) : SV_Target0 {{\n    uint ix = uint(pos.x);\n    uint iy = uint(pos.y);\n    if (iy == 0u && ix < 4u) {{\n        uint4 r = runAtom64(ix);\n        gOut[ix] = r;\n        return r;\n    }}\n    return uint4(0u, 0u, 0u, 0u);\n}}\n"
    );
    let a64_ms = format!(
        "{a64_decl}\nstruct V {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")][numthreads(4, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID, out vertices V verts[4], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(4, 1);\n    gOut[tid.x] = runAtom64(tid.x);\n    verts[tid.x].pos = float4(-2.0, -2.0, 0.0, 1.0);\n    if (tid.x == 0u) tris[0] = uint3(0, 1, 2);\n}}\n"
    );
    let a64_lib = format!(
        "{a64_decl}\n[shader(\"raygeneration\")]\nvoid main() {{\n    uint tid = DispatchRaysIndex().x;\n    gOut[tid] = runAtom64(tid);\n}}\n"
    );

    // Prepare CPU seeds & expected outputs
    let mut seed32_words = Vec::with_capacity(COUNT * 16);
    for i in 0..COUNT {
        seed32_words.extend_from_slice(&seed_bab32(i));
    }
    let mut exp32_words = seed32_words.clone();
    let exp32_out: Vec<[u32; 4]> = (0..COUNT).map(|i| ref_bab32(&mut exp32_words, i)).collect();
    let mut seed32_bytes = Vec::with_capacity(BAB32_BYTES as usize);
    push_u32s(&mut seed32_bytes, &seed32_words);

    let mut seed64_words = Vec::with_capacity(COUNT * 10);
    let mut seed_nodes = Vec::with_capacity(COUNT);
    for i in 0..COUNT {
        seed64_words.extend_from_slice(&seed_bab64(i));
        seed_nodes.push(seed_node64(i));
    }
    let mut exp64_words = seed64_words.clone();
    let mut exp_nodes = seed_nodes.clone();
    let exp64_out: Vec<[u32; 4]> = (0..COUNT)
        .map(|i| ref_atom64(&mut exp64_words, &mut exp_nodes, i))
        .collect();
    let mut seed64_bytes = Vec::with_capacity(BAB64_BYTES as usize);
    for &w in &seed64_words {
        seed64_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let seed_nodes_bytes = node64_to_bytes(&seed_nodes);

    let fs_vs = compile_hlsl_stage(
        "e441_fs_vs",
        FULLSCREEN_TRI_VS,
        "main",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let dummy_ps = compile_hlsl_stage(
        "e441_dummy_ps",
        "uint4 main() : SV_Target0 { return uint4(0, 0, 0, 1); }",
        "main",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let mut resources = Vec::new();
    let mut uploads: Vec<(u64, &[u8])> = Vec::new();
    let mut readbacks: Vec<(u64, usize)> = Vec::new();
    let mut gfx_psos = Vec::new();
    let mut cmp_psos = Vec::new();
    let mut cmds = Vec::new();
    let mut sbt_store: Vec<Vec<u8>> = Vec::new();

    // Record 32-bit BAB stages
    let mut stages32 = vec![("cs_6_6", 1u64), ("ps_6_6", 2u64)];
    if env.supports_mesh {
        stages32.push(("ms_6_5", 3u64));
    }
    if env.supports_rt {
        stages32.push(("lib_6_5", 4u64));
    }

    for (stage_name, idx_base) in &stages32 {
        let bab_id = idx_base * 100 + 1;
        let out_id = idx_base * 100 + 2;
        let rt_id = idx_base * 100 + 3;
        let rb_rt_id = idx_base * 100 + 4;
        let sbt_id = idx_base * 100 + 5;
        let pso_id = 441_100 + idx_base;

        resources.push(buf_spec(bab_id, BAB32_BYTES, true, true));
        resources.push(buf_spec(out_id, OUT_BYTES, false, true));
        uploads.push((bab_id, seed32_bytes.as_slice()));
        readbacks.push((bab_id, BAB32_BYTES as usize));
        readbacks.push((out_id, OUT_BYTES as usize));

        match *stage_name {
            "cs_6_6" => {
                let s = compile_hlsl_stage(
                    "e441_bab32_cs66",
                    &bab32_cs,
                    "main",
                    "cs_6_6",
                    ShaderStage::Compute,
                    0,
                );
                let u0 = find_binding(&s.bindings, 4, 0);
                let u1 = find_binding(&s.bindings, 4, 1);
                cmp_psos.push(D3d12ExecComputePsoSpec {
                    id: pso_id,
                    cs_spirv: s.spirv,
                    bindings: s.bindings,
                });
                cmds.push(D3d12ExecCommand::Dispatch {
                    pso_id,
                    bindings: vec![
                        slot_sb(u0, SHADER_STAGE_COMPUTE_BIT, bab_id, BAB32_BYTES),
                        slot_sb(u1, SHADER_STAGE_COMPUTE_BIT, out_id, OUT_BYTES),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                });
            }
            "ps_6_6" => {
                let ps = compile_hlsl_stage(
                    "e441_bab32_ps66",
                    &bab32_ps,
                    "main",
                    "ps_6_6",
                    ShaderStage::Fragment,
                    PS_SPIRV_BINDING_OFFSET,
                );
                let u0 = find_binding(&ps.bindings, 4, 0);
                let u1 = find_binding(&ps.bindings, 4, 1);
                gfx_psos.push(default_gfx_pso(
                    pso_id,
                    fs_vs.spirv.clone(),
                    ps.spirv,
                    ps.bindings,
                    Vec::new(),
                    Vec::new(),
                    DXGI_FORMAT_R32G32B32A32_UINT,
                ));
                resources.push(tex2d_rtv_spec(rt_id, 4, 1, DXGI_FORMAT_R32G32B32A32_UINT));
                resources.push(buf_spec(rb_rt_id, RT_PITCH as u64, false, true));
                readbacks.push((rb_rt_id, RT_PITCH as usize));
                cmds.push(D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                    dsv: None,
                });
                cmds.push(D3d12ExecCommand::SetViewports(vec![[
                    0.0, 0.0, 4.0, 1.0, 0.0, 1.0,
                ]]));
                cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 1]]));
                cmds.push(D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST));
                cmds.push(D3d12ExecCommand::DrawInstanced {
                    pso_id,
                    bindings: vec![
                        slot_sb(u0, SHADER_STAGE_FRAGMENT_BIT, bab_id, BAB32_BYTES),
                        slot_sb(u1, SHADER_STAGE_FRAGMENT_BIT, out_id, OUT_BYTES),
                    ],
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                });
                cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_rt_id,
                    dst_offset: 0,
                    row_pitch: RT_PITCH,
                    width: 4,
                    height: 1,
                    src_tex_id: rt_id,
                    src_mip: 0,
                    src_array_slice: 0,
                });
            }
            "ms_6_5" => {
                let ms = compile_hlsl_stage(
                    "e441_bab32_ms65",
                    &bab32_ms,
                    "main",
                    "ms_6_5",
                    ShaderStage::Mesh,
                    0,
                );
                let u0 = find_binding(&ms.bindings, 4, 0);
                let u1 = find_binding(&ms.bindings, 4, 1);
                gfx_psos.push(default_mesh_pso(
                    pso_id,
                    ms.spirv,
                    dummy_ps.spirv.clone(),
                    ms.bindings,
                    DXGI_FORMAT_R32G32B32A32_UINT,
                ));
                resources.push(tex2d_rtv_spec(rt_id, 4, 1, DXGI_FORMAT_R32G32B32A32_UINT));
                cmds.push(D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                    dsv: None,
                });
                cmds.push(D3d12ExecCommand::SetViewports(vec![[
                    0.0, 0.0, 4.0, 1.0, 0.0, 1.0,
                ]]));
                cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 1]]));
                cmds.push(D3d12ExecCommand::DispatchMesh {
                    pso_id,
                    bindings: vec![
                        slot_sb(u0, SHADER_STAGE_MESH_EXT, bab_id, BAB32_BYTES),
                        slot_sb(u1, SHADER_STAGE_MESH_EXT, out_id, OUT_BYTES),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                });
            }
            "lib_6_5" => {
                let rt = compile_hlsl_stage(
                    "e441_bab32_lib65",
                    &bab32_lib,
                    "main",
                    "lib_6_5",
                    ShaderStage::RayGeneration,
                    0,
                );
                let u0 = find_binding(&rt.bindings, 4, 0);
                let u1 = find_binding(&rt.bindings, 4, 1);
                let layout = sbt_layout_for(&env, env.info.rt_shader_group_handle_size as usize);
                let sbt = build_rt_sbt(&mut env, pso_id, "RG_Bab32", rt);
                resources.push(buf_spec(sbt_id, sbt.len() as u64, true, false));
                sbt_store.push(sbt);
                cmds.push(D3d12ExecCommand::TraceRays {
                    pso_id,
                    bindings: vec![
                        slot_sb(u0, SHADER_STAGE_ALL_RT_KHR, bab_id, BAB32_BYTES),
                        slot_sb(u1, SHADER_STAGE_ALL_RT_KHR, out_id, OUT_BYTES),
                    ],
                    raygen: layout.raygen.to_dispatch_region(sbt_id),
                    miss: layout.miss.to_dispatch_region(sbt_id),
                    hit_group: layout.hit_group.to_dispatch_region(sbt_id),
                    callable: layout.callable.to_dispatch_region(sbt_id),
                    width: COUNT as u32,
                    height: 1,
                    depth: 1,
                });
            }
            _ => unreachable!(),
        }
    }

    // Record 64-bit BAB + Node64 stages when adapter supports Int64 + buffer Int64 atomics
    let run_a64 = env.supports_int64 && env.supports_buf_int64_atomics;
    let mut stages64 = Vec::new();
    if run_a64 {
        stages64.push(("cs_6_6", 11u64));
        stages64.push(("ps_6_6", 12u64));
        if env.supports_mesh {
            stages64.push(("ms_6_5", 13u64));
        }
        if env.supports_rt {
            stages64.push(("lib_6_5", 14u64));
        }
    } else {
        eprintln!(
            "[entry441] adapter `{}` lacks shaderInt64/shaderBufferInt64Atomics; skipping 64-bit atomic live run",
            env.info.device_name
        );
    }

    for (stage_name, idx_base) in &stages64 {
        let bab_id = idx_base * 100 + 1;
        let nodes_id = idx_base * 100 + 2;
        let out_id = idx_base * 100 + 3;
        let rt_id = idx_base * 100 + 4;
        let rb_rt_id = idx_base * 100 + 5;
        let sbt_id = idx_base * 100 + 6;
        let pso_id = 441_200 + idx_base;

        resources.push(buf_spec(bab_id, BAB64_BYTES, true, true));
        resources.push(buf_spec(nodes_id, NODE64_BYTES, true, true));
        resources.push(buf_spec(out_id, OUT_BYTES, false, true));
        uploads.push((bab_id, seed64_bytes.as_slice()));
        uploads.push((nodes_id, seed_nodes_bytes.as_slice()));
        readbacks.push((bab_id, BAB64_BYTES as usize));
        readbacks.push((nodes_id, NODE64_BYTES as usize));
        readbacks.push((out_id, OUT_BYTES as usize));

        match *stage_name {
            "cs_6_6" => {
                let s = compile_hlsl_stage(
                    "e441_a64_cs66",
                    &a64_cs,
                    "main",
                    "cs_6_6",
                    ShaderStage::Compute,
                    0,
                );
                let u0 = find_binding(&s.bindings, 4, 0);
                let u1 = find_binding(&s.bindings, 4, 1);
                let u2 = find_binding(&s.bindings, 4, 2);
                cmp_psos.push(D3d12ExecComputePsoSpec {
                    id: pso_id,
                    cs_spirv: s.spirv,
                    bindings: s.bindings,
                });
                cmds.push(D3d12ExecCommand::Dispatch {
                    pso_id,
                    bindings: vec![
                        slot_sb(u0, SHADER_STAGE_COMPUTE_BIT, bab_id, BAB64_BYTES),
                        slot_sb(u1, SHADER_STAGE_COMPUTE_BIT, nodes_id, NODE64_BYTES),
                        slot_sb(u2, SHADER_STAGE_COMPUTE_BIT, out_id, OUT_BYTES),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                });
            }
            "ps_6_6" => {
                let ps = compile_hlsl_stage(
                    "e441_a64_ps66",
                    &a64_ps,
                    "main",
                    "ps_6_6",
                    ShaderStage::Fragment,
                    PS_SPIRV_BINDING_OFFSET,
                );
                let u0 = find_binding(&ps.bindings, 4, 0);
                let u1 = find_binding(&ps.bindings, 4, 1);
                let u2 = find_binding(&ps.bindings, 4, 2);
                gfx_psos.push(default_gfx_pso(
                    pso_id,
                    fs_vs.spirv.clone(),
                    ps.spirv,
                    ps.bindings,
                    Vec::new(),
                    Vec::new(),
                    DXGI_FORMAT_R32G32B32A32_UINT,
                ));
                resources.push(tex2d_rtv_spec(rt_id, 4, 1, DXGI_FORMAT_R32G32B32A32_UINT));
                resources.push(buf_spec(rb_rt_id, RT_PITCH as u64, false, true));
                readbacks.push((rb_rt_id, RT_PITCH as usize));
                cmds.push(D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                    dsv: None,
                });
                cmds.push(D3d12ExecCommand::SetViewports(vec![[
                    0.0, 0.0, 4.0, 1.0, 0.0, 1.0,
                ]]));
                cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 1]]));
                cmds.push(D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST));
                cmds.push(D3d12ExecCommand::DrawInstanced {
                    pso_id,
                    bindings: vec![
                        slot_sb(u0, SHADER_STAGE_FRAGMENT_BIT, bab_id, BAB64_BYTES),
                        slot_sb(u1, SHADER_STAGE_FRAGMENT_BIT, nodes_id, NODE64_BYTES),
                        slot_sb(u2, SHADER_STAGE_FRAGMENT_BIT, out_id, OUT_BYTES),
                    ],
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                });
                cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_rt_id,
                    dst_offset: 0,
                    row_pitch: RT_PITCH,
                    width: 4,
                    height: 1,
                    src_tex_id: rt_id,
                    src_mip: 0,
                    src_array_slice: 0,
                });
            }
            "ms_6_5" => {
                let ms = compile_hlsl_stage(
                    "e441_a64_ms65",
                    &a64_ms,
                    "main",
                    "ms_6_5",
                    ShaderStage::Mesh,
                    0,
                );
                let u0 = find_binding(&ms.bindings, 4, 0);
                let u1 = find_binding(&ms.bindings, 4, 1);
                let u2 = find_binding(&ms.bindings, 4, 2);
                gfx_psos.push(default_mesh_pso(
                    pso_id,
                    ms.spirv,
                    dummy_ps.spirv.clone(),
                    ms.bindings,
                    DXGI_FORMAT_R32G32B32A32_UINT,
                ));
                resources.push(tex2d_rtv_spec(rt_id, 4, 1, DXGI_FORMAT_R32G32B32A32_UINT));
                cmds.push(D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                    dsv: None,
                });
                cmds.push(D3d12ExecCommand::SetViewports(vec![[
                    0.0, 0.0, 4.0, 1.0, 0.0, 1.0,
                ]]));
                cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 1]]));
                cmds.push(D3d12ExecCommand::DispatchMesh {
                    pso_id,
                    bindings: vec![
                        slot_sb(u0, SHADER_STAGE_MESH_EXT, bab_id, BAB64_BYTES),
                        slot_sb(u1, SHADER_STAGE_MESH_EXT, nodes_id, NODE64_BYTES),
                        slot_sb(u2, SHADER_STAGE_MESH_EXT, out_id, OUT_BYTES),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                });
            }
            "lib_6_5" => {
                let rt = compile_hlsl_stage(
                    "e441_a64_lib65",
                    &a64_lib,
                    "main",
                    "lib_6_5",
                    ShaderStage::RayGeneration,
                    0,
                );
                let u0 = find_binding(&rt.bindings, 4, 0);
                let u1 = find_binding(&rt.bindings, 4, 1);
                let u2 = find_binding(&rt.bindings, 4, 2);
                let layout = sbt_layout_for(&env, env.info.rt_shader_group_handle_size as usize);
                let sbt = build_rt_sbt(&mut env, pso_id, "RG_Atom64", rt);
                resources.push(buf_spec(sbt_id, sbt.len() as u64, true, false));
                sbt_store.push(sbt);
                cmds.push(D3d12ExecCommand::TraceRays {
                    pso_id,
                    bindings: vec![
                        slot_sb(u0, SHADER_STAGE_ALL_RT_KHR, bab_id, BAB64_BYTES),
                        slot_sb(u1, SHADER_STAGE_ALL_RT_KHR, nodes_id, NODE64_BYTES),
                        slot_sb(u2, SHADER_STAGE_ALL_RT_KHR, out_id, OUT_BYTES),
                    ],
                    raygen: layout.raygen.to_dispatch_region(sbt_id),
                    miss: layout.miss.to_dispatch_region(sbt_id),
                    hit_group: layout.hit_group.to_dispatch_region(sbt_id),
                    callable: layout.callable.to_dispatch_region(sbt_id),
                    width: COUNT as u32,
                    height: 1,
                    depth: 1,
                });
            }
            _ => unreachable!(),
        }
    }

    // Bind SBT uploads after sbt_store stops growing
    let mut sbt_idx = 0usize;
    for (stage_name, idx_base) in stages32.iter().chain(stages64.iter()) {
        if *stage_name == "lib_6_5" {
            let sbt_id = if *idx_base < 10 {
                idx_base * 100 + 5
            } else {
                idx_base * 100 + 6
            };
            uploads.push((sbt_id, sbt_store[sbt_idx].as_slice()));
            sbt_idx += 1;
        }
    }

    let out = env
        .exec
        .execute_batch(
            &resources, &uploads, &readbacks, &gfx_psos, &cmp_psos, &cmds, None,
        )
        .expect("entry441 test1 execute_batch");

    // Verify 32-bit BAB atomics across all active stages
    for (stage_name, idx_base) in &stages32 {
        let bab_id = idx_base * 100 + 1;
        let out_id = idx_base * 100 + 2;
        let rb_rt_id = idx_base * 100 + 4;
        let got_bab = read_u32_vec(find_rb(&out.readback_buffers, bab_id), COUNT * 16);
        let got_out = read_u32_vec(find_rb(&out.readback_buffers, out_id), COUNT * 4);
        assert_eq!(
            got_bab, exp32_words,
            "bab32 {stage_name}: final RWByteAddressBuffer mismatch"
        );
        for (i, exp) in exp32_out.iter().enumerate() {
            let got = [
                got_out[i * 4],
                got_out[i * 4 + 1],
                got_out[i * 4 + 2],
                got_out[i * 4 + 3],
            ];
            assert_eq!(
                got, *exp,
                "bab32 {stage_name}: old_* output idx={i} mismatch"
            );
        }
        if *stage_name == "ps_6_6" {
            let rt_bytes = find_rb(&out.readback_buffers, rb_rt_id);
            for (i, exp) in exp32_out.iter().enumerate() {
                assert_eq!(
                    read_u32_at_px(rt_bytes, RT_PITCH as usize, i, 0),
                    *exp,
                    "bab32 ps_6_6 RT pixel {i} mismatch"
                );
            }
        }
    }

    // Verify 64-bit BAB + Node64 struct-field atomics across all active stages
    for (stage_name, idx_base) in &stages64 {
        let bab_id = idx_base * 100 + 1;
        let nodes_id = idx_base * 100 + 2;
        let out_id = idx_base * 100 + 3;
        let rb_rt_id = idx_base * 100 + 5;

        let raw_bab = find_rb(&out.readback_buffers, bab_id);
        let got_bab64: Vec<u64> = raw_bab
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            got_bab64, exp64_words,
            "atom64 {stage_name}: final RWByteAddressBuffer64 mismatch"
        );

        let got_nodes = bytes_to_node64(find_rb(&out.readback_buffers, nodes_id));
        assert_eq!(
            got_nodes, exp_nodes,
            "atom64 {stage_name}: final RWStructuredBuffer<Node64> mismatch"
        );

        let got_out = read_u32_vec(find_rb(&out.readback_buffers, out_id), COUNT * 4);
        for (i, exp) in exp64_out.iter().enumerate() {
            let got = [
                got_out[i * 4],
                got_out[i * 4 + 1],
                got_out[i * 4 + 2],
                got_out[i * 4 + 3],
            ];
            assert_eq!(
                got, *exp,
                "atom64 {stage_name}: old_* output idx={i} mismatch"
            );
        }
        if *stage_name == "ps_6_6" {
            let rt_bytes = find_rb(&out.readback_buffers, rb_rt_id);
            for (i, exp) in exp64_out.iter().enumerate() {
                assert_eq!(
                    read_u32_at_px(rt_bytes, RT_PITCH as usize, i, 0),
                    *exp,
                    "atom64 ps_6_6 RT pixel {i} mismatch"
                );
            }
        }
    }

    eprintln!(
        "[entry441] test1 PASS on `{}` (bab32 stages={}, atom64 stages={} bit-exact)",
        env.info.device_name,
        stages32.len(),
        stages64.len()
    );
}

// ============================================================================
// Test 2: ExecuteIndirect State-Changing Root Constants, VB/IB View Swaps,
//         DrawIndexedIndirect CountBuffer Clamping (0, 2/4, 6->3), and
//         Chained DispatchIndirect
// ============================================================================

#[test]
fn entry441_execute_indirect_state_rootconst_vb_ib_count_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("indirect_state") else {
        return;
    };

    const RT_W: u32 = 64;
    const RT_H: u32 = 64;
    const RT_PITCH: u32 = 256;
    const RT_BYTES: usize = (RT_PITCH * RT_H) as usize;

    let vs_hlsl = r#"
cbuffer DrawPC : register(b0) {
    float4 gColor;
    float2 gOffset;
    float2 gScale;
};

struct VsIn {
    float2 pos : POSITION;
    float2 uv  : TEXCOORD0;
};

struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

PsIn main(VsIn v) {
    PsIn o;
    float2 p = v.pos * gScale + gOffset;
    o.pos = float4(p, 0.0, 1.0);
    o.col = gColor;
    return o;
}
"#;
    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn i) : SV_Target0 {
    return i.col;
}
"#;
    let cs_hlsl = r#"
RWStructuredBuffer<uint> gOut : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    gOut[tid.x] = 0x4410u + tid.x;
}
"#;

    let vs = compile_hlsl_vs_with_inputs("e441_ind_vs", vs_hlsl, "main", "vs_5_0");
    let ps = compile_hlsl_stage(
        "e441_ind_ps",
        ps_hlsl,
        "main",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let cs = compile_hlsl_stage(
        "e441_ind_cs",
        cs_hlsl,
        "main",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let vs_cb = find_binding(&vs.bindings, 0, 0);
    let cs_u0 = find_binding(&cs.bindings, 4, 0);

    // Quad vertices centered at (0,0) half-size 0.18 in NDC
    let make_compact_vb = |hx: f32, hy: f32| -> [[f32; 4]; 4] {
        [
            [-hx, -hy, 0.0, 0.0],
            [hx, -hy, 1.0, 0.0],
            [hx, hy, 1.0, 1.0],
            [-hx, hy, 0.0, 1.0],
        ]
    };
    let mut vb_a_bytes = Vec::new();
    // Slot at offset 0: small quad
    for v in make_compact_vb(0.16, 0.16) {
        for f in v {
            vb_a_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    // Slot at non-zero offset 64: slightly wider quad
    for v in make_compact_vb(0.18, 0.18) {
        for f in v {
            vb_a_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    // VB_B: stride 32 bytes (float2 pos, float2 pad, float2 uv, float2 pad2)
    let mut vb_b_bytes = Vec::new();
    for v in make_compact_vb(0.16, 0.16) {
        for f in [v[0], v[1], 0.0, 0.0, v[2], v[3], 0.0, 0.0] {
            vb_b_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }

    // IB_U16: 2 dummy indices at offset 0..4, real quad indices at non-zero offset 4
    let mut ib_u16_bytes = Vec::new();
    for idx in [0u16, 0, 0, 1, 2, 0, 2, 3] {
        ib_u16_bytes.extend_from_slice(&idx.to_le_bytes());
    }
    // IB_U32: 2 dummy indices at offset 0..8, real quad indices at non-zero offset 8
    let mut ib_u32_bytes = Vec::new();
    for idx in [0u32, 0, 0, 1, 2, 0, 2, 3] {
        ib_u32_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    // Helper for DrawIndexedIndirectArgs padded to 32-byte stride
    let push_ind_draw = |buf: &mut Vec<u8>, inst_cnt: u32, first_inst: u32| {
        push_u32s(
            buf,
            &[6, inst_cnt, 0, 0, first_inst, 0xAAAA, 0xBBBB, 0xCCCC],
        );
    };

    // Arg buffer layout:
    //   offset 0:   sentinel 32 bytes
    //   offset 32:  3 draws for count=0 test (must draw 0!)
    //   offset 128: 4 draws for partial count=2 test (max_count=4 -> only slots 0,1 draw!)
    //   offset 256: 4 draws for over-max count=6 test (max_count=3 -> clamps strictly to 3!)
    let mut ind_arg_bytes = Vec::new();
    push_u32s(&mut ind_arg_bytes, &[0; 8]);
    // 3 draws at offset 32 (all suppressed when count=0)
    push_ind_draw(&mut ind_arg_bytes, 1, 0);
    push_ind_draw(&mut ind_arg_bytes, 1, 0);
    push_ind_draw(&mut ind_arg_bytes, 1, 0);
    // 4 draws at offset 128 (partial count=2)
    push_ind_draw(&mut ind_arg_bytes, 1, 0);
    push_ind_draw(&mut ind_arg_bytes, 1, 0);
    push_ind_draw(&mut ind_arg_bytes, 1, 0);
    push_ind_draw(&mut ind_arg_bytes, 1, 0);
    // 4 draws at offset 256 (count=6, max_count=3 -> draw 3 only)
    push_ind_draw(&mut ind_arg_bytes, 1, 0);
    push_ind_draw(&mut ind_arg_bytes, 1, 0);
    push_ind_draw(&mut ind_arg_bytes, 1, 0);
    push_ind_draw(&mut ind_arg_bytes, 1, 0);

    // Count buffer with non-zero offsets:
    //   offset 16 -> 0 (count=0)
    //   offset 32 -> 2 (partial 2/4)
    //   offset 48 -> 6 (over-max -> clamped to 3)
    let mut cnt_words = vec![0xFFFFu32; 16];
    cnt_words[4] = 0;
    cnt_words[8] = 2;
    cnt_words[12] = 6;
    let mut cnt_bytes = Vec::new();
    push_u32s(&mut cnt_bytes, &cnt_words);

    // DispatchIndirect args buffer at non-zero offsets:
    //   offset 64:  (3, 1, 1) -> writes 24 words
    //   offset 128: (0, 1, 1) -> writes 0 words
    let mut disp_words = vec![0u32; 40];
    disp_words[16] = 3;
    disp_words[17] = 1;
    disp_words[18] = 1;
    disp_words[32] = 0;
    disp_words[33] = 1;
    disp_words[34] = 1;
    let mut disp_bytes = Vec::new();
    push_u32s(&mut disp_bytes, &disp_words);

    // Seed compute output buffers with sentinel 0xBEEF_0000
    let mut cmp_seed = Vec::new();
    push_u32s(&mut cmp_seed, &[0xBEEF_0000u32; 32]);

    // 4x2 grid of non-overlapping cells on 64x64 RT (wait: 4 columns across X, 4 rows across Y)
    let ndc_x = |col: usize| -> f32 { -0.75 + col as f32 * 0.5 };
    let ndc_y = |row: usize| -> f32 { 0.75 - row as f32 * 0.5 }; // top row = y=0..16
    let pc_words = |rgba: [u8; 4], col: usize, row: usize| -> Vec<u32> {
        vec![
            (rgba[0] as f32 / 255.0).to_bits(),
            (rgba[1] as f32 / 255.0).to_bits(),
            (rgba[2] as f32 / 255.0).to_bits(),
            (rgba[3] as f32 / 255.0).to_bits(),
            ndc_x(col).to_bits(),
            ndc_y(row).to_bits(),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
        ]
    };

    let clear_col = [10u8, 12, 18, 255];
    let c_red = [240u8, 30, 30, 255];
    let c_grn = [30u8, 220, 60, 255];
    let c_blu = [40u8, 90, 245, 255];
    let c_yel = [245u8, 220, 20, 255];
    let c_cyn = [20u8, 225, 225, 255];
    let c_mag = [225u8, 40, 225, 255];
    let c_org = [250u8, 130, 20, 255];

    const ID_RT: u64 = 1;
    const ID_RB: u64 = 2;
    const ID_VB_A: u64 = 3;
    const ID_VB_B: u64 = 4;
    const ID_IB16: u64 = 5;
    const ID_IB32: u64 = 6;
    const ID_IND_ARGS: u64 = 7;
    const ID_CNT: u64 = 8;
    const ID_DISP_ARGS: u64 = 9;
    const ID_CMP_ACTIVE: u64 = 10;
    const ID_CMP_ZERO: u64 = 11;

    let resources = [
        tex2d_rtv_spec(ID_RT, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(ID_RB, RT_BYTES as u64, false, true),
        buf_spec(ID_VB_A, vb_a_bytes.len() as u64, true, false),
        buf_spec(ID_VB_B, vb_b_bytes.len() as u64, true, false),
        buf_spec(ID_IB16, ib_u16_bytes.len() as u64, true, false),
        buf_spec(ID_IB32, ib_u32_bytes.len() as u64, true, false),
        buf_spec(ID_IND_ARGS, ind_arg_bytes.len() as u64, true, false),
        buf_spec(ID_CNT, cnt_bytes.len() as u64, true, false),
        buf_spec(ID_DISP_ARGS, disp_bytes.len() as u64, true, false),
        buf_spec(ID_CMP_ACTIVE, 128, true, true),
        buf_spec(ID_CMP_ZERO, 128, true, true),
    ];
    let uploads = [
        (ID_VB_A, vb_a_bytes.as_slice()),
        (ID_VB_B, vb_b_bytes.as_slice()),
        (ID_IB16, ib_u16_bytes.as_slice()),
        (ID_IB32, ib_u32_bytes.as_slice()),
        (ID_IND_ARGS, ind_arg_bytes.as_slice()),
        (ID_CNT, cnt_bytes.as_slice()),
        (ID_DISP_ARGS, disp_bytes.as_slice()),
        (ID_CMP_ACTIVE, cmp_seed.as_slice()),
        (ID_CMP_ZERO, cmp_seed.as_slice()),
    ];
    let readbacks = [(ID_RB, RT_BYTES), (ID_CMP_ACTIVE, 128), (ID_CMP_ZERO, 128)];

    let input_elems = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 8,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    let gfx_pso = default_gfx_pso(
        441_301,
        vs.spirv,
        ps.spirv,
        merge_bindings(&[&vs.bindings, &ps.bindings]),
        vs.vs_inputs,
        input_elems,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 441_302,
        cs_spirv: cs.spirv,
        bindings: cs.bindings,
    };

    // Row 0: per-draw inline root constants + VB/IB swaps (4 distinct draws)
    //   (0,0): VB_A@0 (stride 16), IB16@4, red
    //   (1,0): VB_A@64 (stride 16), IB32@8, green
    //   (2,0): VB_B@0 (stride 32), IB16@4, blue
    //   (3,0): VB_B@0 (stride 32), IB32@8, yellow
    // Row 1: count=0 clamping test (3 draws suppressed -> stays clear)
    // Row 2: count=2 partial clamping test (draws (0,2)=cyan and (1,2)=magenta; (2,2),(3,2) clear)
    // Row 3: count=6, max_count=3 over-max clamp test (Wait: DrawIndexedIndirect draws all in one
    //        call using same PC; we place 4 non-overlapping quads via SV_InstanceID or separate
    //        arg entries!)
    // Let's also verify per-draw arg offset clamping directly using vertex offsets in ind args!
    let mut cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                clear_col[0] as f32 / 255.0,
                clear_col[1] as f32 / 255.0,
                clear_col[2] as f32 / 255.0,
                1.0,
            ],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        // Draw (0,0): VB_A@0 stride 16, IB16@4, red
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB_A, 0, 16)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((ID_IB16, 4, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: 441_301,
            bindings: vec![slot_inline_consts(
                vs_cb,
                SHADER_STAGE_VERTEX_BIT,
                pc_words(c_red, 0, 0),
            )],
            arg_buf_id: ID_IND_ARGS,
            arg_offset: 128,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 32,
        },
        // Draw (1,0): VB_A@64 (non-zero offset!), IB32@8 (format switch R16->R32!), green
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB_A, 64, 16)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((ID_IB32, 8, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: 441_301,
            bindings: vec![slot_inline_consts(
                vs_cb,
                SHADER_STAGE_VERTEX_BIT,
                pc_words(c_grn, 1, 0),
            )],
            arg_buf_id: ID_IND_ARGS,
            arg_offset: 128,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 32,
        },
        // Draw (2,0): VB_B@0 stride 32 (different VB + stride!), IB16@4, blue
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB_B, 0, 32)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((ID_IB16, 4, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: 441_301,
            bindings: vec![slot_inline_consts(
                vs_cb,
                SHADER_STAGE_VERTEX_BIT,
                pc_words(c_blu, 2, 0),
            )],
            arg_buf_id: ID_IND_ARGS,
            arg_offset: 128,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 32,
        },
        // Draw (3,0): VB_B@0 stride 32, IB32@8, yellow
        D3d12ExecCommand::SetIndexBuffer(Some((ID_IB32, 8, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: 441_301,
            bindings: vec![slot_inline_consts(
                vs_cb,
                SHADER_STAGE_VERTEX_BIT,
                pc_words(c_yel, 3, 0),
            )],
            arg_buf_id: ID_IND_ARGS,
            arg_offset: 128,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 32,
        },
        // Row 1: CountBuffer == 0 (max_count = 3) -> MUST draw zero pixels!
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: 441_301,
            bindings: vec![slot_inline_consts(
                vs_cb,
                SHADER_STAGE_VERTEX_BIT,
                pc_words(c_red, 0, 1),
            )],
            arg_buf_id: ID_IND_ARGS,
            arg_offset: 32,
            count_buf_id: Some(ID_CNT),
            count_offset: 16,
            max_count: 3,
            stride: 32,
        },
    ];

    // Row 2: Use a second PSO that shifts X by SV_InstanceID so a SINGLE CountBuffer draw
    // visibly separates slot 0, 1, 2, 3 across columns 0..4!
    let vs_inst_hlsl = r#"
cbuffer DrawPC : register(b0) {
    float4 gColor;
    float2 gOffset;
    float2 gScale;
};

struct VsIn {
    float2 pos : POSITION;
    float2 uv  : TEXCOORD0;
};

struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

PsIn main(VsIn v, uint iid : SV_InstanceID) {
    PsIn o;
    float2 p = v.pos * gScale + float2(gOffset.x + float(iid) * 0.5, gOffset.y);
    o.pos = float4(p, 0.0, 1.0);
    o.col = gColor;
    return o;
}
"#;
    let vs_inst = compile_hlsl_vs_with_inputs("e441_ind_inst_vs", vs_inst_hlsl, "main", "vs_5_0");
    let vs_inst_cb = find_binding(&vs_inst.bindings, 0, 0);
    let ps2 = compile_hlsl_stage(
        "e441_ind_ps2",
        ps_hlsl,
        "main",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let gfx_pso_inst = default_gfx_pso(
        441_303,
        vs_inst.spirv,
        ps2.spirv,
        merge_bindings(&[&vs_inst.bindings, &ps2.bindings]),
        vs_inst.vs_inputs,
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 8,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    // Distinct indirect arg buffer for instance-offset multi-draw count tests
    let mut inst_ind_bytes = Vec::new();
    // offset 0: 4 draws with first_instance = 0, 1, 2, 3 (stride 32)
    push_ind_draw(&mut inst_ind_bytes, 1, 0);
    push_ind_draw(&mut inst_ind_bytes, 1, 1);
    push_ind_draw(&mut inst_ind_bytes, 1, 2);
    push_ind_draw(&mut inst_ind_bytes, 1, 3);
    const ID_INST_IND_ARGS: u64 = 12;

    let mut resources_ext = resources.to_vec();
    resources_ext.push(buf_spec(
        ID_INST_IND_ARGS,
        inst_ind_bytes.len() as u64,
        true,
        false,
    ));
    let mut uploads_ext = uploads.to_vec();
    uploads_ext.push((ID_INST_IND_ARGS, inst_ind_bytes.as_slice()));

    cmds.push(D3d12ExecCommand::SetVertexBuffers {
        start_slot: 0,
        views: vec![(ID_VB_A, 0, 16)],
    });
    cmds.push(D3d12ExecCommand::SetIndexBuffer(Some((
        ID_IB32,
        8,
        DXGI_FORMAT_R32_UINT,
    ))));
    // Row 2: partial count = 2 out of max_count = 4 -> columns 0, 1 cyan; columns 2, 3 clear!
    cmds.push(D3d12ExecCommand::DrawIndexedIndirect {
        pso_id: 441_303,
        bindings: vec![slot_inline_consts(
            vs_inst_cb,
            SHADER_STAGE_VERTEX_BIT,
            pc_words(c_cyn, 0, 2),
        )],
        arg_buf_id: ID_INST_IND_ARGS,
        arg_offset: 0,
        count_buf_id: Some(ID_CNT),
        count_offset: 32,
        max_count: 4,
        stride: 32,
    });
    // Row 3: count = 6 > max_count = 3 -> clamps to 3 -> columns 0, 1, 2 orange; column 3 clear!
    cmds.push(D3d12ExecCommand::DrawIndexedIndirect {
        pso_id: 441_303,
        bindings: vec![slot_inline_consts(
            vs_inst_cb,
            SHADER_STAGE_VERTEX_BIT,
            pc_words(c_org, 0, 3),
        )],
        arg_buf_id: ID_INST_IND_ARGS,
        arg_offset: 0,
        count_buf_id: Some(ID_CNT),
        count_offset: 48,
        max_count: 3,
        stride: 32,
    });
    // Sanity draw: check cell (3,1) magenta via inline const change back to non-inst PSO
    cmds.push(D3d12ExecCommand::DrawIndexedIndirect {
        pso_id: 441_301,
        bindings: vec![slot_inline_consts(
            vs_cb,
            SHADER_STAGE_VERTEX_BIT,
            pc_words(c_mag, 3, 1),
        )],
        arg_buf_id: ID_IND_ARGS,
        arg_offset: 128,
        count_buf_id: None,
        count_offset: 0,
        max_count: 1,
        stride: 32,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB,
        dst_offset: 0,
        row_pitch: RT_PITCH,
        width: RT_W,
        height: RT_H,
        src_tex_id: ID_RT,
        src_mip: 0,
        src_array_slice: 0,
    });
    // Chained DispatchIndirect: active (3,1,1) at offset 64, and zero-group (0,1,1) at offset 128
    cmds.push(D3d12ExecCommand::DispatchIndirect {
        pso_id: 441_302,
        bindings: vec![slot_sb(cs_u0, SHADER_STAGE_COMPUTE_BIT, ID_CMP_ACTIVE, 128)],
        arg_buf_id: ID_DISP_ARGS,
        arg_offset: 64,
    });
    cmds.push(D3d12ExecCommand::DispatchIndirect {
        pso_id: 441_302,
        bindings: vec![slot_sb(cs_u0, SHADER_STAGE_COMPUTE_BIT, ID_CMP_ZERO, 128)],
        arg_buf_id: ID_DISP_ARGS,
        arg_offset: 128,
    });

    let out = env
        .exec
        .execute_batch(
            &resources_ext,
            &uploads_ext,
            &readbacks,
            &[gfx_pso, gfx_pso_inst],
            &[cmp_pso],
            &cmds,
            None,
        )
        .expect("entry441 test2 execute_batch");

    let img = find_rb(&out.readback_buffers, ID_RB);
    let cell_px =
        |col: usize, row: usize| read_rgba8_at(img, RT_PITCH as usize, col * 16 + 8, row * 16 + 8);
    let assert_px = |col: usize, row: usize, exp: [u8; 4], label: &str| {
        let got = cell_px(col, row);
        for c in 0..4 {
            assert!(
                (got[c] as i32 - exp[c] as i32).abs() <= 2,
                "{label} cell ({col},{row}): expected {exp:?}, got {got:?}"
            );
        }
    };

    // Row 0: per-draw inline root constants + VB/IB view swaps
    assert_px(0, 0, c_red, "VB_A@0 IB16 red");
    assert_px(1, 0, c_grn, "VB_A@64 IB32 green");
    assert_px(2, 0, c_blu, "VB_B@0s32 IB16 blue");
    assert_px(3, 0, c_yel, "VB_B@0s32 IB32 yellow");
    // Row 1: count=0 clamping (cols 0,1,2 stay clear; col 3 magenta sanity draw)
    assert_px(0, 1, clear_col, "count=0 col0");
    assert_px(1, 1, clear_col, "count=0 col1");
    assert_px(2, 1, clear_col, "count=0 col2");
    assert_px(3, 1, c_mag, "inline PC magenta");
    // Row 2: partial count=2 out of max_count=4
    assert_px(0, 2, c_cyn, "count=2/4 col0");
    assert_px(1, 2, c_cyn, "count=2/4 col1");
    assert_px(2, 2, clear_col, "count=2/4 col2");
    assert_px(3, 2, clear_col, "count=2/4 col3");
    // Row 3: count=6 clamped to max_count=3
    assert_px(0, 3, c_org, "count=6->3 col0");
    assert_px(1, 3, c_org, "count=6->3 col1");
    assert_px(2, 3, c_org, "count=6->3 col2");
    assert_px(3, 3, clear_col, "count=6->3 col3");

    // Verify DispatchIndirect outputs
    let disp_act = read_u32_vec(find_rb(&out.readback_buffers, ID_CMP_ACTIVE), 32);
    for (i, &v) in disp_act.iter().enumerate() {
        let exp = if i < 24 {
            0x4410 + i as u32
        } else {
            0xBEEF_0000
        };
        assert_eq!(v, exp, "DispatchIndirect active word[{i}] mismatch");
    }
    let disp_zero = read_u32_vec(find_rb(&out.readback_buffers, ID_CMP_ZERO), 32);
    assert!(
        disp_zero.iter().all(|&v| v == 0xBEEF_0000),
        "DispatchIndirect (0,1,1) unexpectedly wrote buffer: {disp_zero:?}"
    );

    eprintln!(
        "[entry441] test2 PASS on `{}` (rootconst + VB/IB swaps + count 0/partial/over-max + DispatchIndirect)",
        env.info.device_name
    );
}

// ============================================================================
// Test 3: ClearUAV (Uint/Float) Across Texture2D, Texture2DArray, Texture3D,
//         and RWByteAddressBuffer + Non-Zero Offset Buffer/Texture Sub-Box Copies
// ============================================================================

#[test]
fn entry441_clear_uav_2d_array_3d_bab_and_subbox_copies_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("clear_uav_subbox") else {
        return;
    };

    const W: u32 = 8;
    const H: u32 = 8;
    const D3: u32 = 4;
    const PITCH_RGBA8: u32 = 256;
    const PITCH_RGBA32: u32 = 256;
    const SLICE_RGBA8_BYTES: usize = (PITCH_RGBA8 * H) as usize;
    const SLICE_RGBA32_BYTES: usize = (PITCH_RGBA32 * H) as usize;

    const ID_TEX2D_UINT: u64 = 1;
    const ID_TEX2D_FLT: u64 = 2;
    const ID_TEX2D_DST: u64 = 3;
    const ID_ARR_UNORM: u64 = 4;
    const ID_ARR_UINT: u64 = 5;
    const ID_TEX3D: u64 = 6;
    const ID_TEX3D_DST: u64 = 7;
    const ID_BAB: u64 = 8;
    const ID_BUF_COPY_SRC: u64 = 9;
    const ID_BUF_COPY_DST: u64 = 10;

    const ID_RB_T2D_U: u64 = 21;
    const ID_RB_T2D_F: u64 = 22;
    const ID_RB_T2D_DST: u64 = 23;
    const ID_RB_ARR_U0: u64 = 24;
    const ID_RB_ARR_U1: u64 = 25;
    const ID_RB_ARR_U2: u64 = 26;
    const ID_RB_ARR_I0: u64 = 27;
    const ID_RB_ARR_I1: u64 = 28;
    const ID_RB_ARR_I2: u64 = 29;
    const ID_RB_3D_BASE: u64 = 30; // 30..34
    const ID_RB_3D_DST_BASE: u64 = 40; // 40..44

    let mut copy_src_words = vec![0u32; 128];
    for (i, w) in copy_src_words.iter_mut().enumerate() {
        *w = 0x7700_0000 | i as u32;
    }
    let mut copy_src_bytes = Vec::new();
    push_u32s(&mut copy_src_bytes, &copy_src_words);
    let mut guard_words = vec![0xA5A5_5A5Au32; 128];
    for (i, w) in guard_words.iter_mut().enumerate() {
        *w = 0xC000_0000 | i as u32;
    }
    let mut guard_bytes = Vec::new();
    push_u32s(&mut guard_bytes, &guard_words);

    let mut resources = vec![
        tex2d_rtv_spec(ID_TEX2D_UINT, W, H, DXGI_FORMAT_R32G32B32A32_UINT),
        tex2d_rtv_spec(ID_TEX2D_FLT, W, H, DXGI_FORMAT_R32G32B32A32_FLOAT),
        tex2d_rtv_spec(ID_TEX2D_DST, W, H, DXGI_FORMAT_R32G32B32A32_UINT),
        tex2d_array_spec(ID_ARR_UNORM, W, H, 3, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex2d_array_spec(ID_ARR_UINT, W, H, 3, DXGI_FORMAT_R8G8B8A8_UINT),
        tex3d_spec(ID_TEX3D, W, H, D3, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex3d_spec(ID_TEX3D_DST, W, H, D3, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(ID_BAB, 512, true, true),
        buf_spec(ID_BUF_COPY_SRC, 512, true, true),
        buf_spec(ID_BUF_COPY_DST, 512, true, true),
        buf_spec(ID_RB_T2D_U, SLICE_RGBA32_BYTES as u64, false, true),
        buf_spec(ID_RB_T2D_F, SLICE_RGBA32_BYTES as u64, false, true),
        buf_spec(ID_RB_T2D_DST, SLICE_RGBA32_BYTES as u64, false, true),
        buf_spec(ID_RB_ARR_U0, SLICE_RGBA8_BYTES as u64, false, true),
        buf_spec(ID_RB_ARR_U1, SLICE_RGBA8_BYTES as u64, false, true),
        buf_spec(ID_RB_ARR_U2, SLICE_RGBA8_BYTES as u64, false, true),
        buf_spec(ID_RB_ARR_I0, SLICE_RGBA8_BYTES as u64, false, true),
        buf_spec(ID_RB_ARR_I1, SLICE_RGBA8_BYTES as u64, false, true),
        buf_spec(ID_RB_ARR_I2, SLICE_RGBA8_BYTES as u64, false, true),
    ];
    let mut readbacks = vec![
        (ID_BAB, 512),
        (ID_BUF_COPY_SRC, 512),
        (ID_BUF_COPY_DST, 512),
        (ID_RB_T2D_U, SLICE_RGBA32_BYTES),
        (ID_RB_T2D_F, SLICE_RGBA32_BYTES),
        (ID_RB_T2D_DST, SLICE_RGBA32_BYTES),
        (ID_RB_ARR_U0, SLICE_RGBA8_BYTES),
        (ID_RB_ARR_U1, SLICE_RGBA8_BYTES),
        (ID_RB_ARR_U2, SLICE_RGBA8_BYTES),
        (ID_RB_ARR_I0, SLICE_RGBA8_BYTES),
        (ID_RB_ARR_I1, SLICE_RGBA8_BYTES),
        (ID_RB_ARR_I2, SLICE_RGBA8_BYTES),
    ];
    for z in 0..D3 {
        resources.push(buf_spec(
            ID_RB_3D_BASE + z as u64,
            SLICE_RGBA8_BYTES as u64,
            false,
            true,
        ));
        resources.push(buf_spec(
            ID_RB_3D_DST_BASE + z as u64,
            SLICE_RGBA8_BYTES as u64,
            false,
            true,
        ));
        readbacks.push((ID_RB_3D_BASE + z as u64, SLICE_RGBA8_BYTES));
        readbacks.push((ID_RB_3D_DST_BASE + z as u64, SLICE_RGBA8_BYTES));
    }

    let rgba_f_bits = |r: u8, g: u8, b: u8, a: u8| -> [u32; 4] {
        [
            (r as f32 / 255.0).to_bits(),
            (g as f32 / 255.0).to_bits(),
            (b as f32 / 255.0).to_bits(),
            (a as f32 / 255.0).to_bits(),
        ]
    };

    let u2d_base = [11u32, 22, 33, 44];
    let u2d_sub = [101u32, 202, 303, 404];
    let u2d_dst_base = [7u32, 8, 9, 10];
    let f2d_base = [
        1.25f32.to_bits(),
        (-2.5f32).to_bits(),
        3.75f32.to_bits(),
        1.0f32.to_bits(),
    ];
    let f2d_sub = [
        0.5f32.to_bits(),
        4.5f32.to_bits(),
        (-8.0f32).to_bits(),
        0.25f32.to_bits(),
    ];

    let arr_u0 = [20u8, 40, 60, 255];
    let arr_u1 = [80u8, 100, 120, 255];
    let arr_u2 = [140u8, 160, 180, 255];
    let arr_u1_sub = [250u8, 15, 200, 255];

    let arr_i0 = [1u32, 2, 3, 4];
    let arr_i1 = [5u32, 6, 7, 8];
    let arr_i2 = [9u32, 10, 11, 12];
    let arr_i1_sub = [210u32, 220, 230, 240];

    let v3d_base = [30u8, 50, 70, 255];
    let v3d_sub = [240u8, 180, 40, 255];
    let v3d_dst_base = [12u8, 14, 16, 255];

    let pat_u4 = [0x1111_0001u32, 0x2222_0002, 0x3333_0003, 0x4444_0004];
    let mut pat_u4_bytes = Vec::new();
    push_u32s(&mut pat_u4_bytes, &pat_u4);
    let pat_f4 = [
        1.5f32.to_bits(),
        (-2.25f32).to_bits(),
        4.0f32.to_bits(),
        0.125f32.to_bits(),
    ];
    let mut pat_f4_bytes = Vec::new();
    push_u32s(&mut pat_f4_bytes, &pat_f4);

    let uploads = [
        (ID_BAB, guard_bytes.as_slice()),
        (ID_BUF_COPY_SRC, copy_src_bytes.as_slice()),
        (ID_BUF_COPY_DST, guard_bytes.as_slice()),
    ];

    let mut cmds = vec![
        // 1. Texture2D UINT full + sub-box [2..6, 1..5]
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_TEX2D_UINT,
            mip_slice: 0,
            array_slice: 0,
            color_bits: u2d_base,
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_TEX2D_UINT,
            mip_slice: 0,
            array_slice: 0,
            color_bits: u2d_sub,
            dst_box: Some([2, 1, 0, 4, 4, 1]),
        },
        // 2. Texture2D FLOAT full + sub-box [1..5, 3..7]
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_TEX2D_FLT,
            mip_slice: 0,
            array_slice: 0,
            color_bits: f2d_base,
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_TEX2D_FLT,
            mip_slice: 0,
            array_slice: 0,
            color_bits: f2d_sub,
            dst_box: Some([1, 3, 0, 4, 4, 1]),
        },
        // 3. Texture2DArray UNORM (FLOAT clear): clear all 3 slices, sub-box slice 1 only
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_ARR_UNORM,
            mip_slice: 0,
            array_slice: 0,
            color_bits: rgba_f_bits(arr_u0[0], arr_u0[1], arr_u0[2], arr_u0[3]),
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_ARR_UNORM,
            mip_slice: 0,
            array_slice: 1,
            color_bits: rgba_f_bits(arr_u1[0], arr_u1[1], arr_u1[2], arr_u1[3]),
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_ARR_UNORM,
            mip_slice: 0,
            array_slice: 2,
            color_bits: rgba_f_bits(arr_u2[0], arr_u2[1], arr_u2[2], arr_u2[3]),
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_ARR_UNORM,
            mip_slice: 0,
            array_slice: 1,
            color_bits: rgba_f_bits(arr_u1_sub[0], arr_u1_sub[1], arr_u1_sub[2], arr_u1_sub[3]),
            dst_box: Some([2, 2, 0, 4, 4, 1]),
        },
        // 4. Texture2DArray UINT: clear all 3 slices, sub-box slice 1 only
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_ARR_UINT,
            mip_slice: 0,
            array_slice: 0,
            color_bits: arr_i0,
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_ARR_UINT,
            mip_slice: 0,
            array_slice: 1,
            color_bits: arr_i1,
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_ARR_UINT,
            mip_slice: 0,
            array_slice: 2,
            color_bits: arr_i2,
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_ARR_UINT,
            mip_slice: 0,
            array_slice: 1,
            color_bits: arr_i1_sub,
            dst_box: Some([1, 2, 0, 5, 3, 1]),
        },
        // 5. Texture3D UNORM (FLOAT clear): full clear + sub-box [2..6, 1..5, 1..3]
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_TEX3D,
            mip_slice: 0,
            array_slice: 0,
            color_bits: rgba_f_bits(v3d_base[0], v3d_base[1], v3d_base[2], v3d_base[3]),
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_TEX3D,
            mip_slice: 0,
            array_slice: 0,
            color_bits: rgba_f_bits(v3d_sub[0], v3d_sub[1], v3d_sub[2], v3d_sub[3]),
            dst_box: Some([2, 1, 1, 4, 4, 2]),
        },
        // 6. RWByteAddressBuffer FillBuffer: uniform 32-bit + distinct uint4 + distinct float4
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_BAB,
            dst_offset: 64,
            num_bytes: 64,
            pattern: 0x0441_CAFEu32.to_le_bytes().to_vec(),
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_BAB,
            dst_offset: 192,
            num_bytes: 64,
            pattern: pat_u4_bytes,
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_BAB,
            dst_offset: 320,
            num_bytes: 64,
            pattern: pat_f4_bytes,
        },
        // 7. Non-zero offset CopyBufferRegion (disjoint + overlapping self-copy)
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_BUF_COPY_DST,
            dst_offset: 256,
            src_id: ID_BUF_COPY_SRC,
            src_offset: 64,
            num_bytes: 128,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_BUF_COPY_SRC,
            dst_offset: 32,
            src_id: ID_BUF_COPY_SRC,
            src_offset: 16,
            num_bytes: 48,
        },
        // 8. Non-zero offset CopyTextureToTextureRegion sub-boxes in same batch
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_TEX2D_DST,
            mip_slice: 0,
            array_slice: 0,
            color_bits: u2d_dst_base,
            dst_box: None,
        },
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: ID_TEX2D_DST,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [3, 2, 0],
            src_id: ID_TEX2D_UINT,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [2, 1, 0],
            extent: [4, 3, 1],
        },
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: ID_ARR_UNORM,
            dst_mip: 0,
            dst_array_slice: 2,
            dst_offset: [1, 1, 0],
            src_id: ID_ARR_UNORM,
            src_mip: 0,
            src_array_slice: 1,
            src_offset: [2, 2, 0],
            extent: [4, 4, 1],
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_TEX3D_DST,
            mip_slice: 0,
            array_slice: 0,
            color_bits: rgba_f_bits(
                v3d_dst_base[0],
                v3d_dst_base[1],
                v3d_dst_base[2],
                v3d_dst_base[3],
            ),
            dst_box: None,
        },
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: ID_TEX3D_DST,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [1, 2, 2],
            src_id: ID_TEX3D,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [2, 1, 1],
            extent: [3, 3, 2],
        },
        // Readbacks
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_T2D_U,
            dst_offset: 0,
            row_pitch: PITCH_RGBA32,
            width: W,
            height: H,
            src_tex_id: ID_TEX2D_UINT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_T2D_F,
            dst_offset: 0,
            row_pitch: PITCH_RGBA32,
            width: W,
            height: H,
            src_tex_id: ID_TEX2D_FLT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_T2D_DST,
            dst_offset: 0,
            row_pitch: PITCH_RGBA32,
            width: W,
            height: H,
            src_tex_id: ID_TEX2D_DST,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_ARR_U0,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: ID_ARR_UNORM,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_ARR_U1,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: ID_ARR_UNORM,
            src_mip: 0,
            src_array_slice: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_ARR_U2,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: ID_ARR_UNORM,
            src_mip: 0,
            src_array_slice: 2,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_ARR_I0,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: ID_ARR_UINT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_ARR_I1,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: ID_ARR_UINT,
            src_mip: 0,
            src_array_slice: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_ARR_I2,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: ID_ARR_UINT,
            src_mip: 0,
            src_array_slice: 2,
        },
    ];
    for z in 0..D3 {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_3D_BASE + z as u64,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: ID_TEX3D,
            src_mip: 0,
            src_array_slice: z,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_3D_DST_BASE + z as u64,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: ID_TEX3D_DST,
            src_mip: 0,
            src_array_slice: z,
        });
    }

    let out = env
        .exec
        .execute_batch(&resources, &uploads, &readbacks, &[], &[], &cmds, None)
        .expect("entry441 test3 execute_batch");

    // Verify Texture2D UINT & FLOAT + copied sub-box
    let t2d_u = find_rb(&out.readback_buffers, ID_RB_T2D_U);
    let t2d_f = find_rb(&out.readback_buffers, ID_RB_T2D_F);
    let t2d_d = find_rb(&out.readback_buffers, ID_RB_T2D_DST);
    for y in 0..H as usize {
        for x in 0..W as usize {
            let exp_u = if (2..6).contains(&x) && (1..5).contains(&y) {
                u2d_sub
            } else {
                u2d_base
            };
            assert_eq!(
                read_u32_at_px(t2d_u, PITCH_RGBA32 as usize, x, y),
                exp_u,
                "tex2d_u ({x},{y})"
            );
            let exp_f = if (1..5).contains(&x) && (3..7).contains(&y) {
                f2d_sub
            } else {
                f2d_base
            };
            assert_eq!(
                read_u32_at_px(t2d_f, PITCH_RGBA32 as usize, x, y),
                exp_f,
                "tex2d_f ({x},{y})"
            );
            let exp_d = if (3..7).contains(&x) && (2..5).contains(&y) {
                u2d_sub
            } else {
                u2d_dst_base
            };
            assert_eq!(
                read_u32_at_px(t2d_d, PITCH_RGBA32 as usize, x, y),
                exp_d,
                "tex2d_dst ({x},{y})"
            );
        }
    }

    // Verify Texture2DArray UNORM (slice 0 untouched, slice 1 sub-box, slice 2 received sub-box copy)
    let u0 = find_rb(&out.readback_buffers, ID_RB_ARR_U0);
    let u1 = find_rb(&out.readback_buffers, ID_RB_ARR_U1);
    let u2 = find_rb(&out.readback_buffers, ID_RB_ARR_U2);
    for y in 0..H as usize {
        for x in 0..W as usize {
            assert_eq!(
                read_rgba8_at(u0, PITCH_RGBA8 as usize, x, y),
                arr_u0,
                "arr_unorm s0 ({x},{y})"
            );
            let exp1 = if (2..6).contains(&x) && (2..6).contains(&y) {
                arr_u1_sub
            } else {
                arr_u1
            };
            assert_eq!(
                read_rgba8_at(u1, PITCH_RGBA8 as usize, x, y),
                exp1,
                "arr_unorm s1 ({x},{y})"
            );
            let exp2 = if (1..5).contains(&x) && (1..5).contains(&y) {
                arr_u1_sub
            } else {
                arr_u2
            };
            assert_eq!(
                read_rgba8_at(u2, PITCH_RGBA8 as usize, x, y),
                exp2,
                "arr_unorm s2 ({x},{y})"
            );
        }
    }

    // Verify Texture2DArray UINT
    let i0 = find_rb(&out.readback_buffers, ID_RB_ARR_I0);
    let i1 = find_rb(&out.readback_buffers, ID_RB_ARR_I1);
    let i2 = find_rb(&out.readback_buffers, ID_RB_ARR_I2);
    let to_u8 = |v: [u32; 4]| [v[0] as u8, v[1] as u8, v[2] as u8, v[3] as u8];
    for y in 0..H as usize {
        for x in 0..W as usize {
            assert_eq!(
                read_rgba8_at(i0, PITCH_RGBA8 as usize, x, y),
                to_u8(arr_i0),
                "arr_uint s0 ({x},{y})"
            );
            let exp1 = if (1..6).contains(&x) && (2..5).contains(&y) {
                arr_i1_sub
            } else {
                arr_i1
            };
            assert_eq!(
                read_rgba8_at(i1, PITCH_RGBA8 as usize, x, y),
                to_u8(exp1),
                "arr_uint s1 ({x},{y})"
            );
            assert_eq!(
                read_rgba8_at(i2, PITCH_RGBA8 as usize, x, y),
                to_u8(arr_i2),
                "arr_uint s2 ({x},{y})"
            );
        }
    }

    // Verify Texture3D source & sub-box copied destination
    for z in 0..D3 as usize {
        let s = find_rb(&out.readback_buffers, ID_RB_3D_BASE + z as u64);
        let d = find_rb(&out.readback_buffers, ID_RB_3D_DST_BASE + z as u64);
        for y in 0..H as usize {
            for x in 0..W as usize {
                let exp_s = if (2..6).contains(&x) && (1..5).contains(&y) && (1..3).contains(&z) {
                    v3d_sub
                } else {
                    v3d_base
                };
                assert_eq!(
                    read_rgba8_at(s, PITCH_RGBA8 as usize, x, y),
                    exp_s,
                    "tex3d ({x},{y},{z})"
                );
                let exp_d = if (1..4).contains(&x) && (2..5).contains(&y) && (2..4).contains(&z) {
                    // Copied from src (2..5, 1..4, 1..3): src_z = z - 1 is in 1..3, so all are v3d_sub!
                    v3d_sub
                } else {
                    v3d_dst_base
                };
                assert_eq!(
                    read_rgba8_at(d, PITCH_RGBA8 as usize, x, y),
                    exp_d,
                    "tex3d_dst ({x},{y},{z})"
                );
            }
        }
    }

    // Verify RWByteAddressBuffer FillBuffer regions & guard sentinels
    let bab = read_u32_vec(find_rb(&out.readback_buffers, ID_BAB), 128);
    for (i, &got) in bab.iter().enumerate() {
        let exp = if (16..32).contains(&i) {
            0x0441_CAFE
        } else if (48..64).contains(&i) {
            pat_u4[(i - 48) % 4]
        } else if (80..96).contains(&i) {
            pat_f4[(i - 80) % 4]
        } else {
            guard_words[i]
        };
        assert_eq!(got, exp, "BAB word[{i}] mismatch");
    }

    // Verify non-zero offset disjoint CopyBufferRegion and overlapping self-copy
    let mut exp_self = copy_src_words.clone();
    exp_self.copy_within(4..16, 8);
    let got_self = read_u32_vec(find_rb(&out.readback_buffers, ID_BUF_COPY_SRC), 128);
    assert_eq!(
        got_self, exp_self,
        "overlapping CopyBufferRegion self-copy mismatch"
    );

    let mut exp_dst = guard_words.clone();
    exp_dst[64..96].copy_from_slice(&copy_src_words[16..48]);
    let got_dst = read_u32_vec(find_rb(&out.readback_buffers, ID_BUF_COPY_DST), 128);
    assert_eq!(
        got_dst, exp_dst,
        "disjoint non-zero offset CopyBufferRegion mismatch"
    );

    eprintln!(
        "[entry441] test3 PASS on `{}` (ClearUAV 2D/2DArray/3D/BAB + sub-box copies all bit-exact)",
        env.info.device_name
    );
}

// ============================================================================
// Test 4: Split Dynamic Rendering LoadOp/StoreOp Preservation (Color + Depth)
// ============================================================================

#[test]
fn entry441_split_dynamic_rendering_loadop_storeop_color_depth_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("split_loadop_storeop") else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const PITCH: u32 = 256;
    const RB_BYTES: usize = (PITCH * H) as usize;

    let vs_hlsl = r#"
cbuffer QuadCB : register(b0) {
    float4 gRect; // minX, minY, maxX, maxY in pixel coords
    float4 gColor;
    float  gDepth;
    float3 gPad;
};

struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

PsIn main(uint vid : SV_VertexID) {
    float2 c;
    if (vid == 0u)      c = float2(0.0, 0.0);
    else if (vid == 1u) c = float2(1.0, 0.0);
    else if (vid == 2u) c = float2(1.0, 1.0);
    else if (vid == 3u) c = float2(0.0, 0.0);
    else if (vid == 4u) c = float2(1.0, 1.0);
    else                c = float2(0.0, 1.0);

    float px = lerp(gRect.x, gRect.z, c.x);
    float py = lerp(gRect.y, gRect.w, c.y);
    float ndc_x = (px / 32.0) * 2.0 - 1.0;
    float ndc_y = 1.0 - (py / 32.0) * 2.0;

    PsIn o;
    o.pos = float4(ndc_x, ndc_y, gDepth, 1.0);
    o.col = gColor;
    return o;
}
"#;
    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn i) : SV_Target0 {
    return i.col;
}
"#;
    let cs_split_hlsl = r#"
RWStructuredBuffer<uint> gMark : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    gMark[tid.x] = 0x5151u;
}
"#;

    let vs = compile_hlsl_stage(
        "e441_rp_vs",
        vs_hlsl,
        "main",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let ps = compile_hlsl_stage(
        "e441_rp_ps",
        ps_hlsl,
        "main",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let cs_split = compile_hlsl_stage(
        "e441_rp_split_cs",
        cs_split_hlsl,
        "main",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let vs_cb = find_binding(&vs.bindings, 0, 0);
    let cs_u0 = find_binding(&cs_split.bindings, 4, 0);

    let mut pso_write = default_gfx_pso(
        441_401,
        vs.spirv.clone(),
        ps.spirv.clone(),
        merge_bindings(&[&vs.bindings, &ps.bindings]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_write.depth_enable = true;
    pso_write.depth_write = true;
    pso_write.depth_func = D3D12_CMP_LESS;
    pso_write.dsv_format = DXGI_FORMAT_D32_FLOAT;

    let mut pso_readonly_depth = pso_write.clone();
    pso_readonly_depth.id = 441_402;
    pso_readonly_depth.depth_write = false;

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 441_403,
        cs_spirv: cs_split.spirv,
        bindings: cs_split.bindings,
    };

    let quad_words = |rect: [f32; 4], rgba: [u8; 4], depth: f32| -> Vec<u32> {
        vec![
            rect[0].to_bits(),
            rect[1].to_bits(),
            rect[2].to_bits(),
            rect[3].to_bits(),
            (rgba[0] as f32 / 255.0).to_bits(),
            (rgba[1] as f32 / 255.0).to_bits(),
            (rgba[2] as f32 / 255.0).to_bits(),
            (rgba[3] as f32 / 255.0).to_bits(),
            depth.to_bits(),
            0,
            0,
            0,
        ]
    };

    let col_clear = [16u8, 24, 40, 255];
    let col_red = [220u8, 40, 40, 255];
    let col_grn = [40u8, 210, 60, 255];
    let col_blu = [40u8, 80, 235, 255];
    let col_gold = [245u8, 200, 30, 255];

    const ID_COLOR: u64 = 1;
    const ID_DEPTH: u64 = 2;
    const ID_MARK: u64 = 3;
    const ID_RB_COL_P2: u64 = 4;
    const ID_RB_DEP_P2: u64 = 5;
    const ID_RB_COL_P3: u64 = 6;
    const ID_RB_DEP_P3: u64 = 7;

    let resources = [
        tex2d_rtv_spec(ID_COLOR, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex2d_dsv_spec(ID_DEPTH, W, H, DXGI_FORMAT_D32_FLOAT),
        buf_spec(ID_MARK, 16, false, true),
        buf_spec(ID_RB_COL_P2, RB_BYTES as u64, false, true),
        buf_spec(ID_RB_DEP_P2, RB_BYTES as u64, false, true),
        buf_spec(ID_RB_COL_P3, RB_BYTES as u64, false, true),
        buf_spec(ID_RB_DEP_P3, RB_BYTES as u64, false, true),
    ];
    let readbacks = [
        (ID_MARK, 16),
        (ID_RB_COL_P2, RB_BYTES),
        (ID_RB_DEP_P2, RB_BYTES),
        (ID_RB_COL_P3, RB_BYTES),
        (ID_RB_DEP_P3, RB_BYTES),
    ];

    let cmds = vec![
        // Pass 1: Clear+Store color (col_clear) and depth (0.80)
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_COLOR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                col_clear[0] as f32 / 255.0,
                col_clear[1] as f32 / 255.0,
                col_clear[2] as f32 / 255.0,
                1.0,
            ],
            rects: vec![],
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 0.80,
            stencil: 0,
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_COLOR, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DEPTH, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        // Left half [0..16, 0..32] at z=0.50 red
        D3d12ExecCommand::DrawInstanced {
            pso_id: 441_401,
            bindings: vec![slot_inline_consts(
                vs_cb,
                SHADER_STAGE_VERTEX_BIT,
                quad_words([0.0, 0.0, 16.0, 32.0], col_red, 0.50),
            )],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Top-right [16..32, 0..16] at z=0.30 green
        D3d12ExecCommand::DrawInstanced {
            pso_id: 441_401,
            bindings: vec![slot_inline_consts(
                vs_cb,
                SHADER_STAGE_VERTEX_BIT,
                quad_words([16.0, 0.0, 32.0, 16.0], col_grn, 0.30),
            )],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Split 1: force end of Pass 1 via compute dispatch + explicit barrier
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![],
            dsv: None,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 441_403,
            bindings: vec![slot_sb(cs_u0, SHADER_STAGE_COMPUTE_BIT, ID_MARK, 16)],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_COLOR,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COMMON,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_DEPTH,
            before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
            after: D3D12_RESOURCE_STATE_COMMON,
        },
        // Pass 2: NO clears -> Load+Store color+depth, partial overwrite [8..24, 8..24] at z=0.40 blue
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_COLOR, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DEPTH, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 441_401,
            bindings: vec![slot_inline_consts(
                vs_cb,
                SHADER_STAGE_VERTEX_BIT,
                quad_words([8.0, 8.0, 24.0, 24.0], col_blu, 0.40),
            )],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Split 2: snapshot color and depth mid-batch via CopyTextureToBuffer
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_COLOR,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_DEPTH,
            before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_COL_P2,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_COLOR,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_DEP_P2,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_DEPTH,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 3: Load+Store with depth test LESS and depth write OFF:
        // Strip [0..32, 20..24] at z=0.45 gold:
        //   x in [0..8):   depth 0.50 -> gold wins color, depth stays 0.50
        //   x in [8..24):  depth 0.40 -> Pass 2 blue survives, depth stays 0.40
        //   x in [24..32): depth 0.80 -> gold wins color, depth stays 0.80
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_COLOR, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DEPTH, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 441_402,
            bindings: vec![slot_inline_consts(
                vs_cb,
                SHADER_STAGE_VERTEX_BIT,
                quad_words([0.0, 20.0, 32.0, 24.0], col_gold, 0.45),
            )],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_COL_P3,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_COLOR,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_DEP_P3,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_DEPTH,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_MARK,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
    ];

    let out = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &readbacks,
            &[pso_write, pso_readonly_depth],
            &[cmp_pso],
            &cmds,
            None,
        )
        .expect("entry441 test4 execute_batch");

    let mark = read_u32_vec(find_rb(&out.readback_buffers, ID_MARK), 1);
    assert_eq!(mark[0], 0x5151, "split compute marker mismatch");

    let col_p2 = find_rb(&out.readback_buffers, ID_RB_COL_P2);
    let dep_p2 = find_rb(&out.readback_buffers, ID_RB_DEP_P2);
    let col_p3 = find_rb(&out.readback_buffers, ID_RB_COL_P3);
    let dep_p3 = find_rb(&out.readback_buffers, ID_RB_DEP_P3);

    for y in 0..H as usize {
        for x in 0..W as usize {
            // Pass 1 baseline
            let (p1_col, p1_dep) = if x < 16 {
                (col_red, 0.50f32)
            } else if y < 16 {
                (col_grn, 0.30f32)
            } else {
                (col_clear, 0.80f32)
            };
            // Pass 2 overlap [8..24, 8..24] at z=0.40 blue
            let in_p2 = (8..24).contains(&x) && (8..24).contains(&y);
            let (p2_col, p2_dep) = if in_p2 && 0.40f32 < p1_dep {
                (col_blu, 0.40f32)
            } else {
                (p1_col, p1_dep)
            };
            // Pass 3 strip [0..32, 20..24] at z=0.45 gold, depth write OFF
            let in_p3 = (20..24).contains(&y);
            let p3_col = if in_p3 && 0.45f32 < p2_dep {
                col_gold
            } else {
                p2_col
            };
            let p3_dep = p2_dep;

            assert_eq!(
                read_rgba8_at(col_p2, PITCH as usize, x, y),
                p2_col,
                "Pass2 color mismatch at ({x},{y})"
            );
            let d2 = read_f32_at(dep_p2, PITCH as usize, x, y);
            assert!(
                (d2 - p2_dep).abs() <= 1e-5,
                "Pass2 depth mismatch at ({x},{y}): expected {p2_dep}, got {d2}"
            );

            assert_eq!(
                read_rgba8_at(col_p3, PITCH as usize, x, y),
                p3_col,
                "Pass3 color mismatch at ({x},{y})"
            );
            let d3 = read_f32_at(dep_p3, PITCH as usize, x, y);
            assert!(
                (d3 - p3_dep).abs() <= 1e-5,
                "Pass3 depth mismatch at ({x},{y}): expected {p3_dep}, got {d3}"
            );
        }
    }

    eprintln!(
        "[entry441] test4 PASS on `{}` (3-pass split dynamic rendering color+depth LoadOp/StoreOp 1024/1024 exact)",
        env.info.device_name
    );
}
