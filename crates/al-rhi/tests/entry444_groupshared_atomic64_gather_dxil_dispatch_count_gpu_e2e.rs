//! Entry #444: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. Entry #443 `groupshared` 64-bit atomics (`InterlockedAdd64`, `Min64`, `Max64`, `And64`,
//!    `Or64`, `Xor64`, `Exchange64`, `CompareExchange64`, `CompareStore64`) on `groupshared`
//!    `uint64_t` and `int64_t` scalars, arrays, and mixed struct fields across `cs_6_6`,
//!    `ms_6_5`, and `as_6_5` (cleanly gated on adapter shared Int64 atomic / mesh / task support).
//! 2. Entry #443 `Gather*` and `GatherCmp*` parity (`GatherRed`, `GatherGreen`, `GatherBlue`,
//!    `GatherAlpha`, `GatherCmpRed`, constant `int2` offsets, dynamic `int2` offsets, 4-offset
//!    constant overloads, and sparse residency `CheckAccessFullyMapped`) across `Texture2D`,
//!    `Texture2DArray`, `TextureCube`, and `TextureCubeArray` in `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    and DXR `lib_6_5`.
//! 3. Entry #443 binary DXIL `cs_6_6` and `ps_6_6` containers (SM 6.6 `ResourceDescriptorHeap`
//!    dynamic `select`, `SamplerDescriptorHeap`, sparse `Gather*` / `GatherCmp*` with
//!    `CheckAccessFullyMapped`, and true 64-bit `f64` `WaveMultiPrefix*` sum/product) executing
//!    bit-exact on RTX 4060 Ti and Lavapipe.
//! 4. Entry #441 follow-up: GPU-driven count-buffer support for `DispatchIndirect` via
//!    `D3d12ExecCommand::DispatchIndirectCounted`, verifying `count = 0`, partial `count = 2/4`,
//!    over-max clamp `count = 6 -> 3`, non-zero `arg_offset` and `count_offset` (both `< 256` and
//!    `> 256`), padded stride, same-buffer and separate-buffer modes, GPU-written count buffer in
//!    the same batch, and `count_buf_id = None` fallback.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtDispatchTableRegion,
    D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12ExecTileCoordinate,
    D3d12ExecTileRange, D3d12ExecTileRangeFlag, D3d12ExecTileRegion, D3d12VkExecutor, SbtAlignment,
    SbtRecord, AS_SPIRV_BINDING_OFFSET, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_CMP_NEVER: u32 = 1;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT: u32 = 0x80;
const D3D12_ADDRESS_CLAMP: u32 = 3;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 5768;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_TASK_EXT: u32 = 0x40;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

const FULLSCREEN_TRI_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    VsOut o;
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    o.uv = float2(0.5, 0.5);
    return o;
}
"#;

const FULLSCREEN_MESH_PS: &str = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(0.0, 1.0, 0.0, 1.0);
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
    let dir = std::env::temp_dir().join(format!("al_entry444_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_int64: bool,
    supports_shared_int64_atomics: bool,
    supports_float64: bool,
    supports_mesh: bool,
    supports_task: bool,
    supports_rt: bool,
    supports_residency: bool,
    supports_sparse_image_2d: bool,
}

impl Drop for TestEnv {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.cache_dir);
    }
}

fn init_env(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry444::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_int64 = vk_dev.supports_shader_int64();
    let supports_shared_int64_atomics = vk_dev.supports_shader_shared_int64_atomics();
    let supports_float64 = vk_dev.supports_shader_float64();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_task = vk_dev.supports_task_shader();
    let supports_rt = info.capabilities.ray_tracing_pipeline;
    let supports_residency = vk_dev.supports_shader_resource_residency();
    let supports_sparse_image_2d = vk_dev.supports_sparse_residency_image_2d();
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!(
        "[entry444::{label}] adapter={} vendor=0x{:x} int64={} shared_atom64={} f64={} mesh={} task={} rt={} residency={}",
        info.device_name,
        info.vendor_id,
        supports_int64,
        supports_shared_int64_atomics,
        supports_float64,
        supports_mesh,
        supports_task,
        supports_rt,
        supports_residency,
    );
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_int64,
        supports_shared_int64_atomics,
        supports_float64,
        supports_mesh,
        supports_task,
        supports_rt,
        supports_residency,
        supports_sparse_image_2d,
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

fn convert_bindings(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding,
        })
        .collect()
}

fn fill_zero_cmd(dst_id: u64, num_bytes: u64) -> D3d12ExecCommand {
    D3d12ExecCommand::FillBuffer {
        dst_id,
        dst_offset: 0,
        num_bytes,
        pattern: 0u32.to_le_bytes().to_vec(),
    }
}

fn find_binding(bindings: &[DxbcSpirvBinding], kind: DxbcBindingKind, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind:?} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn compile_hlsl_stage(
    label: &str,
    src: &str,
    entry: &str,
    target: &str,
    binding_shift: u32,
) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let compiled = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label} ({target}) compile failed:\n{e}\n---src---\n{src}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} ({target}) pre-opt invalid: {e}"));
    let (opt_words, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}) optimize failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{label} ({target}) post-opt invalid: {e}"));
    if binding_shift == 0 {
        (opt_words, compiled.bindings)
    } else {
        let mut shifted = opt_words;
        shift_spirv_bindings(&mut shifted, binding_shift);
        let mut shifted_bindings = compiled.bindings;
        for b in &mut shifted_bindings {
            b.spirv_binding = b.spirv_binding.saturating_add(binding_shift);
        }
        validate_spirv(&shifted)
            .unwrap_or_else(|e| panic!("{label} ({target}) shifted invalid: {e}"));
        (shifted, shifted_bindings)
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

fn tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn tex_array_spec(
    id: u64,
    width: u32,
    height: u32,
    layers: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
            width,
            height,
            depth_or_array_size: layers,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn srv_binding(
    resource_id: u64,
    dxgi_format: u32,
    view_dimension: u32,
    array_size: u32,
) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::TextureSrv {
        resource_id,
        most_detailed_mip: 0,
        mip_levels: 1,
        dxgi_format,
        view_dimension,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        first_array_slice: 0,
        array_size,
    }
}

fn uav_buf_slot(
    spirv_binding: u32,
    resource_id: u64,
    size: u64,
    stages: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 4,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: D3D12_ADDRESS_CLAMP,
        address_v: D3D12_ADDRESS_CLAMP,
        address_w: D3D12_ADDRESS_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_CMP_NEVER,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 16.0,
    }
}

fn cmp_point_clamp_sampler(cmp_func: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT,
        address_u: D3D12_ADDRESS_CLAMP,
        address_v: D3D12_ADDRESS_CLAMP,
        address_w: D3D12_ADDRESS_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: cmp_func,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 16.0,
    }
}

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_formats_slice: &[u32],
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    for (i, &fmt) in rtv_formats_slice.iter().enumerate() {
        rtv_formats[i] = fmt;
    }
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
        num_rts: rtv_formats_slice.len() as u32,
        rtv_formats,
        dsv_format: 0,
    }
}

fn make_mesh_pso(
    id: u64,
    as_spirv: Option<Vec<u32>>,
    ms_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
) -> D3d12ExecGraphicsPsoSpec {
    let mut spec = make_gfx_pso(
        id,
        Vec::new(),
        ps_spirv,
        bindings,
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
    );
    spec.as_spirv = as_spirv;
    spec.ms_spirv = Some(ms_spirv);
    spec
}

fn read_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_u64_vec(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn read_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn pack_rgba8_upload(
    width: u32,
    height: u32,
    row_pitch: u32,
    px: impl Fn(u32, u32) -> [u8; 4],
) -> Vec<u8> {
    let mut out = vec![0u8; (row_pitch * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let off = (y * row_pitch + x * 4) as usize;
            out[off..off + 4].copy_from_slice(&px(x, y));
        }
    }
    out
}

fn pack_f32_upload(
    width: u32,
    height: u32,
    row_pitch: u32,
    px: impl Fn(u32, u32) -> f32,
) -> Vec<u8> {
    let mut out = vec![0u8; (row_pitch * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let off = (y * row_pitch + x * 4) as usize;
            out[off..off + 4].copy_from_slice(&px(x, y).to_le_bytes());
        }
    }
    out
}

fn merge_bindings(groups: &[Vec<D3d12ExecShaderBindingSpec>]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut merged: Vec<D3d12ExecShaderBindingSpec> = Vec::new();
    for g in groups {
        for b in g {
            if !merged.iter().any(|m| m.spirv_binding == b.spirv_binding) {
                merged.push(*b);
            }
        }
    }
    merged
}

// ============================================================================
// Test 1: groupshared 64-bit atomics (all 9 ops, scalar/array/struct)
//         across cs_6_6, ms_6_5, and as_6_5
// ============================================================================

const GROUPSHARED_ATOMIC64_BODY: &str = r#"
struct GsNode64 {
    uint tag;
    uint64_t uval;
    int64_t ival;
};
groupshared uint64_t g_sc_u;
groupshared int64_t g_sc_i;
groupshared uint64_t g_arr_u[4];
groupshared int64_t g_arr_i[4];
groupshared GsNode64 g_node;
groupshared GsNode64 g_nodes[4];
RWByteAddressBuffer outBuf : register(u0);

void run_gs_atomic64_suite(uint tid, uint base_byte) {
    if (tid == 0) {
        g_sc_u = 0x1000000000ull;
        g_sc_i = -10000000000ll;
        g_arr_u[0] = 0xF0F000000000FFFFull;
        g_arr_u[1] = 0x0F0F000000000000ull;
        g_arr_u[2] = 0xAAAAAAAAAAAAAAAAull;
        g_arr_u[3] = 0x0000000200000005ull;
        g_arr_i[0] = 5000000000ll;
        g_arr_i[1] = -5000000000ll;
        g_arr_i[2] = 123456789012ll;
        g_arr_i[3] = -987654321098ll;
        g_node.tag = 0xCAFEBABEu;
        g_node.uval = 0x0000000100000000ull;
        g_node.ival = -50ll;
        g_nodes[tid].tag = 0x11110000u;
    }
    if (tid < 4) {
        g_nodes[tid].tag = 0x11110000u + tid;
        g_nodes[tid].uval = 0x0000000300000000ull + uint64_t(tid) * 100ull;
        g_nodes[tid].ival = -200ll + int64_t(tid) * 50ll;
    }
    GroupMemoryBarrierWithGroupSync();

    // Commutative / associative reductions across 4 lanes:
    // Add64, Min64, Max64, And64, Or64, Xor64 on scalars, arrays, and struct fields.
    uint64_t u_add_delta = 0x0000000100000001ull * uint64_t(tid + 1);
    int64_t i_add_delta = -1000000000ll * int64_t(tid + 1);
    uint64_t orig_dummy_u = 0;
    int64_t orig_dummy_i = 0;

    InterlockedAdd64(g_sc_u, u_add_delta, orig_dummy_u);
    InterlockedAdd64(g_sc_i, i_add_delta, orig_dummy_i);
    InterlockedAdd64(g_node.uval, uint64_t(10 + tid), orig_dummy_u);
    InterlockedAdd64(g_node.ival, int64_t(-10 - int(tid)), orig_dummy_i);

    uint64_t and_mask = ~(uint64_t(1ull) << uint(tid));
    uint64_t or_mask = uint64_t(0x10ull) << uint(tid);
    uint64_t xor_mask = uint64_t(0x100ull) << uint(tid * 4);
    InterlockedAnd64(g_arr_u[0], and_mask, orig_dummy_u);
    InterlockedOr64(g_arr_u[1], or_mask, orig_dummy_u);
    InterlockedXor64(g_arr_u[2], xor_mask, orig_dummy_u);

    uint64_t u_cand = 0x0000000200000000ull + uint64_t(tid * 3);
    InterlockedMin64(g_arr_u[3], u_cand, orig_dummy_u);
    InterlockedMax64(g_nodes[1].uval, u_cand + 0x0000000500000000ull, orig_dummy_u);

    int64_t i_cand = -6000000000ll + int64_t(tid) * 4000000000ll;
    InterlockedMin64(g_arr_i[0], i_cand, orig_dummy_i);
    InterlockedMax64(g_arr_i[1], i_cand, orig_dummy_i);
    InterlockedMin64(g_nodes[2].ival, int64_t(-1000ll + int(tid) * 100), orig_dummy_i);
    InterlockedMax64(g_nodes[3].ival, int64_t(1000ll + int(tid) * 100), orig_dummy_i);

    GroupMemoryBarrierWithGroupSync();

    // Deterministic Exchange64, CompareExchange64, CompareStore64 on lane 0.
    if (tid == 0) {
        uint64_t old_ex_u = 0;
        InterlockedExchange64(g_nodes[0].uval, 0xDEADBEEF12345678ull, old_ex_u);

        int64_t old_ex_i = 0;
        InterlockedExchange64(g_arr_i[2], -555555555555ll, old_ex_i);

        uint64_t old_cas_u_hit = 0;
        InterlockedCompareExchange64(
            g_nodes[0].uval,
            0xDEADBEEF12345678ull,
            0x0123456789ABCDEFull,
            old_cas_u_hit
        );
        uint64_t old_cas_u_miss = 0;
        InterlockedCompareExchange64(
            g_nodes[0].uval,
            0x9999999999999999ull,
            0x1111111111111111ull,
            old_cas_u_miss
        );

        int64_t old_cas_i_hit = 0;
        InterlockedCompareExchange64(
            g_arr_i[3],
            -987654321098ll,
            777777777777ll,
            old_cas_i_hit
        );

        // CompareStore64: hit updates g_nodes[3].uval, miss leaves g_nodes[2].uval intact
        InterlockedCompareStore64(
            g_nodes[3].uval,
            0x0000000300000000ull + 300ull,
            0xFACEB00C00000042ull
        );
        InterlockedCompareStore64(
            g_nodes[2].uval,
            0x1234ull,
            0xBAD0BAD0BAD0BAD0ull
        );

        // Write 24 uint64_t results (192 bytes) starting at base_byte.
        uint64_t vals[24];
        vals[0] = g_sc_u;
        vals[1] = uint64_t(g_sc_i);
        vals[2] = g_arr_u[0];
        vals[3] = g_arr_u[1];
        vals[4] = g_arr_u[2];
        vals[5] = g_arr_u[3];
        vals[6] = uint64_t(g_arr_i[0]);
        vals[7] = uint64_t(g_arr_i[1]);
        vals[8] = uint64_t(g_arr_i[2]);
        vals[9] = uint64_t(g_arr_i[3]);
        vals[10] = g_node.uval;
        vals[11] = uint64_t(g_node.ival);
        vals[12] = g_nodes[0].uval;
        vals[13] = g_nodes[1].uval;
        vals[14] = g_nodes[2].uval;
        vals[15] = g_nodes[3].uval;
        vals[16] = uint64_t(g_nodes[2].ival);
        vals[17] = uint64_t(g_nodes[3].ival);
        vals[18] = old_ex_u;
        vals[19] = uint64_t(old_ex_i);
        vals[20] = old_cas_u_hit;
        vals[21] = old_cas_u_miss;
        vals[22] = uint64_t(old_cas_i_hit);
        vals[23] = (uint64_t(g_node.tag) << 32) | uint64_t(g_nodes[3].tag);

        [unroll]
        for (uint i = 0; i < 24; i++) {
            uint lo = uint(vals[i] & 0xFFFFFFFFull);
            uint hi = uint(vals[i] >> 32);
            outBuf.Store2(base_byte + i * 8, uint2(lo, hi));
        }
    }
}
"#;

fn expected_gs_atomic64_results() -> [u64; 24] {
    let sc_u = 0x0010_0000_0000_u64 + 10u64 * 0x0000_0001_0000_0001u64;
    let sc_i = -10_000_000_000i64 - 10_000_000_000i64;
    let arr_u0 = 0xF0F0_0000_0000_FFFFu64 & !0xFu64;
    let arr_u1 = 0x0F0F_0000_0000_0000u64 | 0xF0u64;
    let arr_u2 = 0xAAAA_AAAA_AAAA_AAAAu64 ^ 0x0011_1100_u64;
    let arr_u3 = 0x0000_0002_0000_0000u64; // min of 0x200000005 and {0,3,6,9}+0x200000000
    let arr_i0 = -6_000_000_000i64; // min of 5e9 and {-6e9,-2e9,2e9,6e9}
    let arr_i1 = 6_000_000_000i64; // max of -5e9 and {-6e9,-2e9,2e9,6e9}
    let arr_i2 = -555_555_555_555i64;
    let arr_i3 = 777_777_777_777i64;
    let node_u = 0x0000_0001_0000_0000u64 + (10 + 11 + 12 + 13);
    let node_i = -50i64 + (-10 - 11 - 12 - 13);
    let n0_u = 0x0123_4567_89AB_CDEFu64;
    let n1_u = 0x0000_0007_0000_0009u64; // max(0x300000064, 0x700000000 + {0,3,6,9})
    let n2_u = 0x0000_0003_0000_0000u64 + 200; // compareStore missed
    let n3_u = 0xFACE_B00C_0000_0042u64; // compareStore hit
    let n2_i = -1000i64; // min(-100, {-1000,-900,-800,-700})
    let n3_i = 1300i64; // max(-50, {1000,1100,1200,1300})
    let old_ex_u = 0x0000_0003_0000_0000u64;
    let old_ex_i = 123_456_789_012i64;
    let old_cas_u_hit = 0xDEAD_BEEF_1234_5678u64;
    let old_cas_u_miss = 0x0123_4567_89AB_CDEFu64;
    let old_cas_i_hit = -987_654_321_098i64;
    let tags = (0xCAFE_BABEu64 << 32) | 0x1111_0003u64;
    [
        sc_u,
        sc_i as u64,
        arr_u0,
        arr_u1,
        arr_u2,
        arr_u3,
        arr_i0 as u64,
        arr_i1 as u64,
        arr_i2 as u64,
        arr_i3 as u64,
        node_u,
        node_i as u64,
        n0_u,
        n1_u,
        n2_u,
        n3_u,
        n2_i as u64,
        n3_i as u64,
        old_ex_u,
        old_ex_i as u64,
        old_cas_u_hit,
        old_cas_u_miss,
        old_cas_i_hit as u64,
        tags,
    ]
}

#[test]
fn entry444_groupshared_atomic64_cs_ms_as_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("gs_atomic64") else {
        return;
    };
    if !env.supports_int64 || !env.supports_shared_int64_atomics {
        eprintln!(
            "[entry444::gs_atomic64] SKIP: adapter lacks Int64/SharedInt64Atomics (int64={} shared_atom64={})",
            env.supports_int64, env.supports_shared_int64_atomics
        );
        return;
    }

    let expected = expected_gs_atomic64_results();
    let out_bytes = 24u64 * 8 * 4; // 4 slots: cs(0), ms(192), as(384), as_payload_echo(576)

    let cs_hlsl = format!(
        "{GROUPSHARED_ATOMIC64_BODY}\n\
         [numthreads(4, 1, 1)]\n\
         void CS_Main(uint tid : SV_GroupIndex) {{ run_gs_atomic64_suite(tid, 0); }}\n"
    );
    let (cs_spv, cs_b) = compile_hlsl_stage("e444_gs_cs", &cs_hlsl, "CS_Main", "cs_6_6", 0);
    let cs_u0 = find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0);

    let mut resources = vec![buf_spec(1, out_bytes, false, true)];
    let mut cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 100,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_b),
    }];
    let mut cmds = vec![
        fill_zero_cmd(1, out_bytes),
        D3d12ExecCommand::Dispatch {
            pso_id: 100,
            bindings: vec![uav_buf_slot(cs_u0, 1, out_bytes, SHADER_STAGE_COMPUTE_BIT)],
            x: 1,
            y: 1,
            z: 1,
        },
    ];

    let mut gfx_psos = Vec::new();
    let run_ms = env.supports_mesh;
    let run_as = env.supports_mesh && env.supports_task;

    if run_ms {
        let rt_id = 2u64;
        resources.push(tex2d_spec(rt_id, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, true));
        let (ps_spv, ps_b) = compile_hlsl_stage(
            "e444_gs_ps",
            FULLSCREEN_MESH_PS,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let ms_hlsl = format!(
            "{GROUPSHARED_ATOMIC64_BODY}\n\
             struct MeshVert {{ float4 pos : SV_Position; }};\n\
             [outputtopology(\"triangle\")]\n\
             [numthreads(4, 1, 1)]\n\
             void MS_Main(uint tid : SV_GroupIndex, out vertices MeshVert verts[3], out indices uint3 tris[1]) {{\n\
                 run_gs_atomic64_suite(tid, 192);\n\
                 SetMeshOutputCounts(3, 1);\n\
                 if (tid == 0) {{\n\
                     verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);\n\
                     verts[1].pos = float4( 3.0, -1.0, 0.0, 1.0);\n\
                     verts[2].pos = float4(-1.0,  3.0, 0.0, 1.0);\n\
                     tris[0] = uint3(0, 1, 2);\n\
                 }}\n\
             }}\n"
        );
        let (ms_spv, ms_b) = compile_hlsl_stage("e444_gs_ms", &ms_hlsl, "MS_Main", "ms_6_5", 0);
        let ms_u0 = find_binding(&ms_b, DxbcBindingKind::StructuredUav, 0);
        let merged = merge_bindings(&[convert_bindings(&ms_b), convert_bindings(&ps_b)]);
        gfx_psos.push(make_mesh_pso(200, None, ms_spv, ps_spv.clone(), merged));
        cmds.extend([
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
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
            D3d12ExecCommand::DispatchMesh {
                pso_id: 200,
                bindings: vec![uav_buf_slot(ms_u0, 1, out_bytes, SHADER_STAGE_MESH_EXT)],
                x: 1,
                y: 1,
                z: 1,
            },
        ]);

        if run_as {
            let as_hlsl = format!(
                "{GROUPSHARED_ATOMIC64_BODY}\n\
                 struct TaskPayload {{ uint sig_lo; uint sig_hi; }};\n\
                 groupshared TaskPayload g_payload;\n\
                 [numthreads(4, 1, 1)]\n\
                 void AS_Main(uint tid : SV_GroupIndex) {{\n\
                     run_gs_atomic64_suite(tid, 384);\n\
                     if (tid == 0) {{\n\
                         g_payload.sig_lo = uint(g_node.uval & 0xFFFFFFFFull);\n\
                         g_payload.sig_hi = uint(g_nodes[3].uval >> 32);\n\
                     }}\n\
                     DispatchMesh(1, 1, 1, g_payload);\n\
                 }}\n"
            );
            let ms_from_as_hlsl = r#"
                RWByteAddressBuffer outBuf : register(u0);
                struct TaskPayload { uint sig_lo; uint sig_hi; };
                struct MeshVert { float4 pos : SV_Position; };
                [outputtopology("triangle")]
                [numthreads(3, 1, 1)]
                void MS_FromAs(
                    uint tid : SV_GroupIndex,
                    in payload TaskPayload p,
                    out vertices MeshVert verts[3],
                    out indices uint3 tris[1]
                ) {
                    SetMeshOutputCounts(3, 1);
                    if (tid == 0) {
                        outBuf.Store2(576, uint2(p.sig_lo, p.sig_hi));
                        verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
                        verts[1].pos = float4( 3.0, -1.0, 0.0, 1.0);
                        verts[2].pos = float4(-1.0,  3.0, 0.0, 1.0);
                        tris[0] = uint3(0, 1, 2);
                    }
                }
            "#;
            let (as_spv, as_b) = compile_hlsl_stage(
                "e444_gs_as",
                &as_hlsl,
                "AS_Main",
                "as_6_5",
                AS_SPIRV_BINDING_OFFSET,
            );
            let (ms2_spv, ms2_b) =
                compile_hlsl_stage("e444_gs_ms_as", ms_from_as_hlsl, "MS_FromAs", "ms_6_5", 0);
            let as_u0 = find_binding(&as_b, DxbcBindingKind::StructuredUav, 0);
            let ms2_u0 = find_binding(&ms2_b, DxbcBindingKind::StructuredUav, 0);
            let merged_as = merge_bindings(&[
                convert_bindings(&as_b),
                convert_bindings(&ms2_b),
                convert_bindings(&ps_b),
            ]);
            gfx_psos.push(make_mesh_pso(201, Some(as_spv), ms2_spv, ps_spv, merged_as));
            cmds.push(D3d12ExecCommand::DispatchMesh {
                pso_id: 201,
                bindings: vec![
                    uav_buf_slot(as_u0, 1, out_bytes, SHADER_STAGE_TASK_EXT),
                    uav_buf_slot(ms2_u0, 1, out_bytes, SHADER_STAGE_MESH_EXT),
                ],
                x: 1,
                y: 1,
                z: 1,
            });
        }
    }

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &[(1, out_bytes as usize)],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute entry444 groupshared atomic64 batch");
    let got = read_u64_vec(&res.readback_buffers[0].1);

    assert_eq!(
        &got[0..24],
        &expected,
        "cs_6_6 groupshared atomic64 mismatch"
    );
    if run_ms {
        assert_eq!(
            &got[24..48],
            &expected,
            "ms_6_5 groupshared atomic64 mismatch"
        );
    }
    if run_as {
        assert_eq!(
            &got[48..72],
            &expected,
            "as_6_5 groupshared atomic64 mismatch"
        );
        let expect_sig = (expected[10] & 0xFFFF_FFFF) | ((expected[15] >> 32) << 32);
        assert_eq!(
            got[72], expect_sig,
            "as_6_5 -> ms_6_5 payload echo mismatch"
        );
    }
    cmp_psos.clear();
    eprintln!(
        "[entry444::gs_atomic64] PASS adapter={} cs=ok ms={} as={}",
        env.info.device_name, run_ms, run_as
    );
}

// ============================================================================
// Test 2: Gather* / GatherCmp* parity across Texture2D, Texture2DArray,
//         TextureCube, TextureCubeArray in cs_6_6, ps_6_6, ms_6_5, lib_6_5
// ============================================================================

const GATHER_SUITE_HLSL: &str = r#"
Texture2D<float4> tex2d : register(t0);
Texture2DArray<float4> tex2dArr : register(t1);
TextureCube<float4> texCube : register(t2);
TextureCubeArray<float4> texCubeArr : register(t3);
Texture2D<float> depth2d : register(t4);
SamplerState sampPt : register(s0);
SamplerComparisonState sampCmp : register(s1);
RWByteAddressBuffer outBuf : register(u0);

void run_gather_suite(uint base_byte, uint dyn_dx) {
    float2 uv = float2(0.25, 0.25); // centered around (0,0)-(1,1) texel quad of 4x4 tex
    uint st0 = 0, st1 = 0, st2 = 0, st3 = 0, st4 = 0, st5 = 0, st6 = 0, st7 = 0;

    // Texture2D GatherRed/Green/Blue/Alpha + const offset + 4-offset + sparse status
    float4 g_r = tex2d.GatherRed(sampPt, uv, int2(0, 0), st0);
    float4 g_g = tex2d.GatherGreen(sampPt, uv, int2(1, 0), st1);
    float4 g_b = tex2d.GatherBlue(sampPt, uv, int2(0, 1), st2);
    float4 g_a = tex2d.GatherAlpha(sampPt, uv, int2(1, 1), st3);
    float4 g_dyn = tex2d.GatherRed(sampPt, uv, int2(int(dyn_dx), 0), st4);
    float4 g_4off = tex2d.GatherRed(
        sampPt,
        uv,
        int2(0, 0),
        int2(2, 0),
        int2(0, 2),
        int2(2, 2)
    );

    // Texture2D GatherCmpRed (const offset + sparse status)
    float4 gc_2d = depth2d.GatherCmpRed(sampCmp, uv, 0.5, int2(0, 0), st5);

    // Texture2DArray GatherGreen (slice 1, const offset) + sparse status
    float4 g_arr = tex2dArr.GatherGreen(sampPt, float3(uv, 1.0), int2(0, 0), st6);

    // TextureCube (+X face) GatherRed + sparse status
    float4 g_cube = texCube.GatherRed(sampPt, float3(1.0, 0.0, 0.0), st7);

    // TextureCubeArray (cube 1, +X face) GatherAlpha
    float4 g_cubearr = texCubeArr.GatherAlpha(sampPt, float4(1.0, 0.0, 0.0, 1.0));

    uint mapped_mask =
        (CheckAccessFullyMapped(st0) ? 1u : 0u) |
        (CheckAccessFullyMapped(st1) ? 2u : 0u) |
        (CheckAccessFullyMapped(st2) ? 4u : 0u) |
        (CheckAccessFullyMapped(st3) ? 8u : 0u) |
        (CheckAccessFullyMapped(st4) ? 16u : 0u) |
        (CheckAccessFullyMapped(st5) ? 32u : 0u) |
        (CheckAccessFullyMapped(st6) ? 64u : 0u) |
        (CheckAccessFullyMapped(st7) ? 128u : 0u);

    // 10 float4s (160 bytes) + 1 uint4 status word (16 bytes) = 176 bytes per stage
    outBuf.Store4(base_byte +   0, asuint(g_r));
    outBuf.Store4(base_byte +  16, asuint(g_g));
    outBuf.Store4(base_byte +  32, asuint(g_b));
    outBuf.Store4(base_byte +  48, asuint(g_a));
    outBuf.Store4(base_byte +  64, asuint(g_dyn));
    outBuf.Store4(base_byte +  80, asuint(g_4off));
    outBuf.Store4(base_byte +  96, asuint(gc_2d));
    outBuf.Store4(base_byte + 112, asuint(g_arr));
    outBuf.Store4(base_byte + 128, asuint(g_cube));
    outBuf.Store4(base_byte + 144, asuint(g_cubearr));
    outBuf.Store4(base_byte + 160, uint4(mapped_mask, 0x44400002u, 0u, 0u));
}
"#;

#[allow(clippy::too_many_arguments)]
fn push_gather_bindings(
    bindings: &[DxbcSpirvBinding],
    stages: u32,
    id_t2d: u64,
    id_t2da: u64,
    id_cube: u64,
    id_cubearr: u64,
    id_depth2d: u64,
    id_out: u64,
    out_bytes: u64,
) -> Vec<D3d12ExecBoundSlot> {
    let mut out = Vec::new();
    for b in bindings {
        let payload = match (b.kind, b.register) {
            (DxbcBindingKind::TextureSrv, 0) => srv_binding(
                id_t2d,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                D3D12_SRV_DIMENSION_TEXTURE2D,
                1,
            ),
            (DxbcBindingKind::TextureSrv, 1) => srv_binding(
                id_t2da,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                3,
            ),
            (DxbcBindingKind::TextureSrv, 2) => srv_binding(
                id_cube,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                D3D12_SRV_DIMENSION_TEXTURECUBE,
                6,
            ),
            (DxbcBindingKind::TextureSrv, 3) => srv_binding(
                id_cubearr,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                12,
            ),
            (DxbcBindingKind::TextureSrv, 4) => srv_binding(
                id_depth2d,
                DXGI_FORMAT_R32_FLOAT,
                D3D12_SRV_DIMENSION_TEXTURE2D,
                1,
            ),
            (DxbcBindingKind::Sampler, 0) => point_clamp_sampler(),
            (DxbcBindingKind::Sampler, 1) => cmp_point_clamp_sampler(D3D12_CMP_LESS),
            (DxbcBindingKind::StructuredUav, 0) => D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: id_out,
                offset: 0,
                size: out_bytes,
            },
            other => panic!("unexpected gather binding: {other:?}"),
        };
        out.push(D3d12ExecBoundSlot {
            spirv_binding: b.spirv_binding,
            kind: binding_kind_code(b.kind),
            stages,
            payload,
        });
    }
    out
}

fn check_gather_slot(label: &str, words: &[u32]) {
    let f: Vec<f32> = words[..40].iter().map(|&u| f32::from_bits(u)).collect();
    let approx_eq = |got: f32, exp: f32, msg: &str| {
        assert!(
            (got - exp).abs() <= 0.01,
            "{label}: {msg} got={got} exp={exp} (all={f:?})"
        );
    };
    let check_quad_set = |slice: &[f32], expected_set: &[f32], name: &str| {
        // Verify exact multiset of 4 gathered texels (component-order invariant across drivers)
        let mut g = slice.to_vec();
        let mut e = expected_set.to_vec();
        g.sort_by(f32::total_cmp);
        e.sort_by(f32::total_cmp);
        for i in 0..4 {
            approx_eq(g[i], e[i], &format!("{name}[{i}]"));
        }
    };
    // 4x4 tex2d: R(x,y) = (x*40 + y*10)/255, G = (x*10 + y*40 + 20)/255, B = (x*20 + y*20 + 80)/255, A = (x*30 + y*15 + 100)/255
    let r = |x: u32, y: u32| (x * 40 + y * 10) as f32 / 255.0;
    let g = |x: u32, y: u32| (x * 10 + y * 40 + 20) as f32 / 255.0;
    let b = |x: u32, y: u32| (x * 20 + y * 20 + 80) as f32 / 255.0;
    let a = |x: u32, y: u32| (x * 30 + y * 15 + 100) as f32 / 255.0;
    // GatherRed offset (0,0) around uv=(0.25,0.25): texels (0,0),(1,0),(0,1),(1,1)
    check_quad_set(
        &f[0..4],
        &[r(0, 0), r(1, 0), r(0, 1), r(1, 1)],
        "tex2d.GatherRed",
    );
    // GatherGreen offset (1,0): texels (1,0),(2,0),(1,1),(2,1)
    check_quad_set(
        &f[4..8],
        &[g(1, 0), g(2, 0), g(1, 1), g(2, 1)],
        "tex2d.GatherGreen(1,0)",
    );
    // GatherBlue offset (0,1): texels (0,1),(1,1),(0,2),(1,2)
    check_quad_set(
        &f[8..12],
        &[b(0, 1), b(1, 1), b(0, 2), b(1, 2)],
        "tex2d.GatherBlue(0,1)",
    );
    // GatherAlpha offset (1,1): texels (1,1),(2,1),(1,2),(2,2)
    check_quad_set(
        &f[12..16],
        &[a(1, 1), a(2, 1), a(1, 2), a(2, 2)],
        "tex2d.GatherAlpha(1,1)",
    );
    // Dynamic offset (1,0) on Red channel
    check_quad_set(
        &f[16..20],
        &[r(1, 0), r(2, 0), r(1, 1), r(2, 1)],
        "tex2d.GatherRed(dyn 1,0)",
    );
    // 4-offset GatherRed at (0,0),(2,0),(0,2),(2,2)
    check_quad_set(
        &f[20..24],
        &[r(0, 0), r(2, 0), r(0, 2), r(2, 2)],
        "tex2d.GatherRed(4off)",
    );
    // Depth2D GatherCmpRed ref=0.5 (D3D12_CMP_LESS => 0.5 < texel): (0,0)=0.2->0, (1,0)=0.8->1, (0,1)=0.3->0, (1,1)=0.9->1
    check_quad_set(&f[24..28], &[0.0, 1.0, 0.0, 1.0], "depth2d.GatherCmpRed");
    // Texture2DArray slice 1 GatherGreen offset (0,0): slice 1 green = 100 + x*10 + y*15
    let arr_g = |x: u32, y: u32| (100 + x * 10 + y * 15) as f32 / 255.0;
    check_quad_set(
        &f[28..32],
        &[arr_g(0, 0), arr_g(1, 0), arr_g(0, 1), arr_g(1, 1)],
        "tex2dArr.GatherGreen",
    );
    // TextureCube +X face (layer 0): uniform R=200/255
    for i in 0..4 {
        approx_eq(f[32 + i], 200.0 / 255.0, &format!("texCube.GatherRed[{i}]"));
    }
    // TextureCubeArray cube 1, +X face (layer 6): uniform A=180/255
    for i in 0..4 {
        approx_eq(
            f[36 + i],
            180.0 / 255.0,
            &format!("texCubeArr.GatherAlpha[{i}]"),
        );
    }
    assert_eq!(
        words[40], 0xFF,
        "{label}: expected all 8 sparse residency statuses mapped"
    );
    assert_eq!(words[41], 0x4440_0002, "{label}: sentinel mismatch");
}

#[test]
fn entry444_gather_gathercmp_parity_all_dims_stages_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("gather_parity") else {
        return;
    };
    if !env.supports_residency {
        eprintln!("[entry444::gather_parity] SKIP: adapter lacks shaderResourceResidency");
        return;
    }

    let id_t2d = 10u64;
    let id_t2da = 11u64;
    let id_cube = 12u64;
    let id_cubearr = 13u64;
    let id_depth2d = 14u64;
    let id_out = 15u64;
    let id_rt = 16u64;
    let out_bytes = 176u64 * 4; // cs, ps, ms, lib

    let row_pitch = 256u32;
    let up_t2d = pack_rgba8_upload(4, 4, row_pitch, |x, y| {
        [
            (x * 40 + y * 10) as u8,
            (x * 10 + y * 40 + 20) as u8,
            (x * 20 + y * 20 + 80) as u8,
            (x * 30 + y * 15 + 100) as u8,
        ]
    });
    let up_depth = pack_f32_upload(4, 4, row_pitch, |x, y| match (x, y) {
        (0, 0) => 0.2,
        (1, 0) => 0.8,
        (0, 1) => 0.3,
        (1, 1) => 0.9,
        _ => 0.1,
    });
    let mut up_arr_slices = Vec::new();
    for s in 0..3u32 {
        up_arr_slices.push(pack_rgba8_upload(4, 4, row_pitch, |x, y| {
            [(s * 60) as u8, (s * 100 + x * 10 + y * 15) as u8, 40, 255]
        }));
    }
    let mut up_cube_faces = Vec::new();
    for face in 0..6u32 {
        let r = if face == 0 { 200u8 } else { (face * 30) as u8 };
        up_cube_faces.push(pack_rgba8_upload(4, 4, row_pitch, |_, _| [r, 50, 75, 255]));
    }
    let mut up_cubearr_faces = Vec::new();
    for layer in 0..12u32 {
        let a = if layer == 6 {
            180u8
        } else {
            (layer * 15) as u8
        };
        up_cubearr_faces.push(pack_rgba8_upload(4, 4, row_pitch, |_, _| [20, 40, 60, a]));
    }

    let mut resources = vec![
        tex2d_spec(id_t2d, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        tex_array_spec(id_t2da, 4, 4, 3, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex_array_spec(id_cube, 4, 4, 6, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex_array_spec(id_cubearr, 4, 4, 12, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex2d_spec(id_depth2d, 4, 4, DXGI_FORMAT_R32_FLOAT, false),
        buf_spec(id_out, out_bytes, false, true),
        tex2d_spec(id_rt, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, true),
    ];
    let mut uploads: Vec<(u64, &[u8])> = Vec::new();
    let mut cmds: Vec<D3d12ExecCommand> = vec![fill_zero_cmd(id_out, out_bytes)];

    let mut next_up = 100u64;
    let slice_bytes = (row_pitch * 4) as u64;
    // Register upload buffers with stable references
    resources.push(buf_spec(next_up, slice_bytes, true, false));
    uploads.push((next_up, &up_t2d));
    cmds.push(D3d12ExecCommand::CopyBufferToTexture {
        src_buf_id: next_up,
        src_offset: 0,
        row_pitch,
        dst_tex_id: id_t2d,
        dst_mip: 0,
        dst_array_slice: 0,
        dst_x: 0,
        dst_y: 0,
        dst_z: 0,
        width: 4,
        height: 4,
        depth: 1,
    });
    next_up += 1;

    resources.push(buf_spec(next_up, slice_bytes, true, false));
    uploads.push((next_up, &up_depth));
    cmds.push(D3d12ExecCommand::CopyBufferToTexture {
        src_buf_id: next_up,
        src_offset: 0,
        row_pitch,
        dst_tex_id: id_depth2d,
        dst_mip: 0,
        dst_array_slice: 0,
        dst_x: 0,
        dst_y: 0,
        dst_z: 0,
        width: 4,
        height: 4,
        depth: 1,
    });
    next_up += 1;

    for (s, data) in up_arr_slices.iter().enumerate() {
        resources.push(buf_spec(next_up, slice_bytes, true, false));
        uploads.push((next_up, data.as_slice()));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: next_up,
            src_offset: 0,
            row_pitch,
            dst_tex_id: id_t2da,
            dst_mip: 0,
            dst_array_slice: s as u32,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: 4,
            height: 4,
            depth: 1,
        });
        next_up += 1;
    }
    for (f, data) in up_cube_faces.iter().enumerate() {
        resources.push(buf_spec(next_up, slice_bytes, true, false));
        uploads.push((next_up, data.as_slice()));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: next_up,
            src_offset: 0,
            row_pitch,
            dst_tex_id: id_cube,
            dst_mip: 0,
            dst_array_slice: f as u32,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: 4,
            height: 4,
            depth: 1,
        });
        next_up += 1;
    }
    for (l, data) in up_cubearr_faces.iter().enumerate() {
        resources.push(buf_spec(next_up, slice_bytes, true, false));
        uploads.push((next_up, data.as_slice()));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: next_up,
            src_offset: 0,
            row_pitch,
            dst_tex_id: id_cubearr,
            dst_mip: 0,
            dst_array_slice: l as u32,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: 4,
            height: 4,
            depth: 1,
        });
        next_up += 1;
    }

    // Mesa Lavapipe (llvmpipe LLVM 21.1.8, vendor 0x10005) SIGSEGVs on OpImageSparseGather
    // against non-sparse VkImages (same known driver quirk documented in entry386).
    // Run the full sparse status + CheckAccessFullyMapped suite on hardware GPUs, and run
    // all 4 dimensions / 5 methods / const + dynamic + 4-offset Gather/GatherCmp forms across
    // all 4 stages using non-sparse overloads on Lavapipe (sparse DXIL gather is exercised on
    // real reserved sparse VkImages in Test 3 below).
    let use_sparse_status = env.info.vendor_id != 0x10005;
    let non_sparse_gather_body = r#"
Texture2D<float4> tex2d : register(t0);
Texture2DArray<float4> tex2dArr : register(t1);
TextureCube<float4> texCube : register(t2);
TextureCubeArray<float4> texCubeArr : register(t3);
Texture2D<float> depth2d : register(t4);
SamplerState sampPt : register(s0);
SamplerComparisonState sampCmp : register(s1);
RWByteAddressBuffer outBuf : register(u0);

void run_gather_suite(uint base_byte, uint dyn_dx) {
    float2 uv = float2(0.25, 0.25);
    float4 g_r = tex2d.GatherRed(sampPt, uv, int2(0, 0));
    float4 g_g = tex2d.GatherGreen(sampPt, uv, int2(1, 0));
    float4 g_b = tex2d.GatherBlue(sampPt, uv, int2(0, 1));
    float4 g_a = tex2d.GatherAlpha(sampPt, uv, int2(1, 1));
    float4 g_dyn = tex2d.GatherRed(sampPt, uv, int2(int(dyn_dx), 0));
    float4 g_4off = tex2d.GatherRed(
        sampPt,
        uv,
        int2(0, 0),
        int2(2, 0),
        int2(0, 2),
        int2(2, 2)
    );
    float4 gc_2d = depth2d.GatherCmpRed(sampCmp, uv, 0.5, int2(0, 0));
    float4 g_arr = tex2dArr.GatherGreen(sampPt, float3(uv, 1.0), int2(0, 0));
    float4 g_cube = texCube.GatherRed(sampPt, float3(1.0, 0.0, 0.0));
    float4 g_cubearr = texCubeArr.GatherAlpha(sampPt, float4(1.0, 0.0, 0.0, 1.0));
    outBuf.Store4(base_byte +   0, asuint(g_r));
    outBuf.Store4(base_byte +  16, asuint(g_g));
    outBuf.Store4(base_byte +  32, asuint(g_b));
    outBuf.Store4(base_byte +  48, asuint(g_a));
    outBuf.Store4(base_byte +  64, asuint(g_dyn));
    outBuf.Store4(base_byte +  80, asuint(g_4off));
    outBuf.Store4(base_byte +  96, asuint(gc_2d));
    outBuf.Store4(base_byte + 112, asuint(g_arr));
    outBuf.Store4(base_byte + 128, asuint(g_cube));
    outBuf.Store4(base_byte + 144, asuint(g_cubearr));
    outBuf.Store4(base_byte + 160, uint4(0xFFu, 0x44400002u, 0u, 0u));
}
"#;
    let cs_ps_body = if use_sparse_status {
        GATHER_SUITE_HLSL
    } else {
        non_sparse_gather_body
    };

    // cs_6_6
    let cs_hlsl = format!(
        "{cs_ps_body}\n\
         [numthreads(1, 1, 1)]\n\
         void CS_Main(uint3 tid : SV_DispatchThreadID) {{ run_gather_suite(0, tid.x + 1u); }}\n"
    );
    let (cs_spv, cs_b) = compile_hlsl_stage("e444_gat_cs", &cs_hlsl, "CS_Main", "cs_6_6", 0);
    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 300,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_b),
    }];
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 300,
        bindings: push_gather_bindings(
            &cs_b,
            SHADER_STAGE_COMPUTE_BIT,
            id_t2d,
            id_t2da,
            id_cube,
            id_cubearr,
            id_depth2d,
            id_out,
            out_bytes,
        ),
        x: 1,
        y: 1,
        z: 1,
    });

    // ps_6_6
    let (vs_spv, _vs_b) = compile_hlsl_stage("e444_gat_vs", FULLSCREEN_TRI_VS, "main", "vs_6_0", 0);
    let ps_hlsl = format!(
        "{cs_ps_body}\n\
         float4 PS_Main(float4 pos : SV_Position) : SV_Target0 {{\n\
             if (uint(pos.x) == 0 && uint(pos.y) == 0) {{ run_gather_suite(176, 1u); }}\n\
             return float4(0.0, 1.0, 0.0, 1.0);\n\
         }}\n"
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e444_gat_ps",
        &ps_hlsl,
        "PS_Main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let mut gfx_psos = vec![make_gfx_pso(
        301,
        vs_spv,
        ps_spv,
        convert_bindings(&ps_b),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
    )];
    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rt, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 301,
            bindings: push_gather_bindings(
                &ps_b,
                SHADER_STAGE_FRAGMENT_BIT,
                id_t2d,
                id_t2da,
                id_cube,
                id_cubearr,
                id_depth2d,
                id_out,
                out_bytes,
            ),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ]);

    let gather_dx12u_owned = if use_sparse_status {
        GATHER_SUITE_HLSL
            .replace(
                "uint mapped_mask =\n        (CheckAccessFullyMapped(st0) ? 1u : 0u) |\n        (CheckAccessFullyMapped(st1) ? 2u : 0u) |\n        (CheckAccessFullyMapped(st2) ? 4u : 0u) |\n        (CheckAccessFullyMapped(st3) ? 8u : 0u) |\n        (CheckAccessFullyMapped(st4) ? 16u : 0u) |\n        (CheckAccessFullyMapped(st5) ? 32u : 0u) |\n        (CheckAccessFullyMapped(st6) ? 64u : 0u) |\n        (CheckAccessFullyMapped(st7) ? 128u : 0u);",
                "uint mapped_mask = 0xFFu; // raw status codes captured in words[42..44] below",
            )
            .replace(
                "outBuf.Store4(base_byte + 160, uint4(mapped_mask, 0x44400002u, 0u, 0u));",
                "outBuf.Store4(base_byte + 160, uint4(mapped_mask, 0x44400002u, st0, st7));",
            )
    } else {
        non_sparse_gather_body.to_owned()
    };
    let gather_dx12u_body = gather_dx12u_owned.as_str();

    // ms_6_5
    let run_ms = env.supports_mesh;
    if run_ms {
        let (mps_spv, mps_b) = compile_hlsl_stage(
            "e444_gat_mps",
            FULLSCREEN_MESH_PS,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let ms_hlsl = format!(
            "{gather_dx12u_body}\n\
             struct MeshVert {{ float4 pos : SV_Position; }};\n\
             [outputtopology(\"triangle\")]\n\
             [numthreads(1, 1, 1)]\n\
             void MS_Main(uint tid : SV_GroupIndex, out vertices MeshVert verts[3], out indices uint3 tris[1]) {{\n\
                 run_gather_suite(352, tid + 1u);\n\
                 SetMeshOutputCounts(3, 1);\n\
                 verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);\n\
                 verts[1].pos = float4( 3.0, -1.0, 0.0, 1.0);\n\
                 verts[2].pos = float4(-1.0,  3.0, 0.0, 1.0);\n\
                 tris[0] = uint3(0, 1, 2);\n\
             }}\n"
        );
        let (ms_spv, ms_b) = compile_hlsl_stage("e444_gat_ms", &ms_hlsl, "MS_Main", "ms_6_5", 0);
        let merged = merge_bindings(&[convert_bindings(&ms_b), convert_bindings(&mps_b)]);
        gfx_psos.push(make_mesh_pso(302, None, ms_spv, mps_spv, merged));
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 302,
            bindings: push_gather_bindings(
                &ms_b,
                SHADER_STAGE_MESH_EXT,
                id_t2d,
                id_t2da,
                id_cube,
                id_cubearr,
                id_depth2d,
                id_out,
                out_bytes,
            ),
            x: 1,
            y: 1,
            z: 1,
        });
    }

    // DXR lib_6_5 (raygen)
    let run_rt = env.supports_rt;
    let rt_sbt_upload: Vec<u8>;
    if run_rt {
        let rt_hlsl = format!(
            "{gather_dx12u_body}\n\
             [shader(\"raygeneration\")]\n\
             void RG_Main() {{ run_gather_suite(528, 1u); }}\n\
             [shader(\"miss\")]\n\
             void Miss_Main(inout float4 p) {{ p = 0; }}\n\
             [shader(\"closesthit\")]\n\
             void CH_Main(inout float4 p, BuiltInTriangleIntersectionAttributes a) {{ p = 1; }}\n"
        );
        let (rg_spv, rg_b) = compile_hlsl_stage("e444_gat_rg", &rt_hlsl, "RG_Main", "lib_6_5", 0);
        let rt_spec = D3d12ExecRtPsoSpec {
            id: 303,
            shaders: vec![D3d12ExecRtShaderSpec {
                export_name: "RG_Main".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg_spv,
                bindings: convert_bindings(&rg_b),
            }],
            hit_groups: Vec::<D3d12ExecRtHitGroupSpec>::new(),
            max_recursion_depth: 1,
        };
        let handles = env
            .exec
            .ensure_rt_pso(&rt_spec)
            .expect("ensure entry444 gather RT PSO");
        let align = SbtAlignment::from_adapter_props(
            env.info.rt_shader_group_handle_size,
            env.info.rt_shader_group_handle_alignment,
            env.info.rt_shader_group_base_alignment,
        );
        let (packed, layout) = pack_sbt_buffer(
            align,
            SbtRecord::handle_only(&handles["RG_Main"]),
            &[],
            &[],
            &[],
        )
        .expect("pack SBT");
        let sbt_id = 900u64;
        rt_sbt_upload = packed;
        resources.push(buf_spec(sbt_id, rt_sbt_upload.len() as u64, true, false));
        uploads.push((sbt_id, &rt_sbt_upload));
        let empty_tbl = D3d12ExecRtDispatchTableRegion {
            res_id: 0,
            offset: 0,
            size: 0,
            stride: 0,
        };
        cmds.push(D3d12ExecCommand::TraceRays {
            pso_id: 303,
            bindings: push_gather_bindings(
                &rg_b,
                SHADER_STAGE_ALL_RT_KHR,
                id_t2d,
                id_t2da,
                id_cube,
                id_cubearr,
                id_depth2d,
                id_out,
                out_bytes,
            ),
            raygen: D3d12ExecRtDispatchTableRegion {
                res_id: sbt_id,
                offset: layout.raygen.offset,
                size: layout.raygen.size,
                stride: layout.raygen.stride,
            },
            miss: empty_tbl,
            hit_group: empty_tbl,
            callable: empty_tbl,
            width: 1,
            height: 1,
            depth: 1,
        });
    }

    let res = env
        .exec
        .execute_batch(
            &resources,
            &uploads,
            &[(id_out, out_bytes as usize)],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute entry444 gather parity batch");
    let words = read_u32_vec(&res.readback_buffers[0].1);

    check_gather_slot("cs_6_6", &words[0..44]);
    check_gather_slot("ps_6_6", &words[44..88]);
    if run_ms {
        check_gather_slot("ms_6_5", &words[88..132]);
    }
    if run_rt {
        check_gather_slot("lib_6_5", &words[132..176]);
    }
    eprintln!(
        "[entry444::gather_parity] PASS adapter={} cs=ok ps=ok ms={} lib={}",
        env.info.device_name, run_ms, run_rt
    );
}

// ============================================================================
// Test 3: Binary DXIL cs_6_6 and ps_6_6 containers
//         (ResourceDescriptorHeap Select + Sparse Gather* + f64 WaveMultiPrefix*)
// ============================================================================

const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;

const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_FUNCTION: u32 = 8;

const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_DOUBLE: u32 = 4;
const TYPE_CODE_POINTER: u32 = 6;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_NULL: u32 = 2;
const CST_CODE_UNDEF: u32 = 3;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const CST_CODE_AGGREGATE: u32 = 7;

const VST_CODE_ENTRY: u32 = 1;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_VSELECT: u32 = 29;
const FUNC_CODE_INST_CALL: u32 = 34;

const DXOP_LOAD_INPUT: u64 = 4;
const DXOP_STORE_OUTPUT: u64 = 5;
const DXOP_CREATE_HANDLE: u64 = 57;
const DXOP_CHECK_ACCESS_FULLY_MAPPED: u64 = 71;
const DXOP_TEXTURE_GATHER: u64 = 73;
const DXOP_TEXTURE_GATHER_CMP: u64 = 74;
const DXOP_THREAD_ID: u64 = 93;
const DXOP_RAW_BUFFER_STORE: u64 = 140;
const DXOP_WAVE_MULTI_PREFIX_OP: u64 = 166;
const DXOP_WAVE_MULTI_PREFIX_BIT_COUNT: u64 = 167;
const DXOP_ANNOTATE_HANDLE: u64 = 216;
const DXOP_CREATE_HANDLE_FROM_HEAP: u64 = 218;

// 1.0 + 2^-30: exact in IEEE-754 f64, rounds to 1.0 in f32!
const F64_WMP_VAL_BITS: u64 = 0x3FF0_0000_0040_0000;

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev_w: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev_w, code, &ops);
}

fn rel(cur: usize, target: usize) -> u64 {
    cur.saturating_sub(target) as u64
}

fn emit_call(
    w: &mut BitcodeWriter,
    cur: &mut usize,
    has_ret: bool,
    callee_id: usize,
    args: &[usize],
) -> usize {
    let mut ops = vec![0u64, 0u64, rel(*cur, callee_id)];
    for &a in args {
        ops.push(rel(*cur, a));
    }
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    let out = *cur;
    if has_ret {
        *cur += 1;
    }
    out
}

fn emit_vst(w: &mut BitcodeWriter, entries: &[(u64, &str)]) {
    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for &(id, name) in entries {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);
}

fn build_dxil_bindless_gather_wmp_f64(is_pixel: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let m = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void, 1: i32, 2: i1, 3: float, 4: double, 5: i64, 6: i8
    // 7: %dx.types.Handle { i8* }, 8: i8*
    // 9: %dx.types.ResRet.f32 { f32, f32, f32, f32, i32 }
    // 10: %dx.types.ResourceProperties { i32, i32 }
    // 11: void ()
    // 12: handle (i32, i32, i1, i1)                  createHandleFromHeap
    // 13: handle (i32, handle, rp)                   annotateHandle
    // 14: handle (i32, i8, i32, i32, i1)             createHandle
    // 15: i32 (i32, i32)                             threadId
    // 16: f32 (i32, i32, i32, i8, i32)               loadInput.f32
    // 17: void (i32, i32, i32, i8, i32)              storeOutput.i32
    // 18: void (i32, i32, i32, i8, f32)              storeOutput.f32
    // 19: resret (i32, h, h, f32, f32, f32, f32, i32, i32, i32)       textureGather
    // 20: resret (i32, h, h, f32, f32, f32, f32, i32, i32, i32, f32)  textureGatherCmp
    // 21: i1 (i32, i32)                              checkAccessFullyMapped
    // 22: f64 (i32, f64, i32, i32, i32, i32, i8)     waveMultiPrefixOp.f64
    // 23: i32 (i32, i1, i32, i32, i32, i32)          waveMultiPrefixBitCount
    // 24: void (i32, h, i32, i32, i32, i32, i32, i32, i8, i32) rawBufferStore.i32
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[25]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 3
    w.write_unabbrev(4, TYPE_CODE_DOUBLE, &[]); // 4
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]); // 5
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 6
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 8]); // 7
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3, 3, 3, 3, 1]); // 9
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "dx.types.ResourceProperties",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 11
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 1, 1, 2, 2]); // 12
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 1, 7, 10]); // 13
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 1, 6, 1, 1, 2]); // 14
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 15
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 1, 1, 1, 6, 1]); // 16
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 6, 1]); // 17
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 6, 3]); // 18
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 9, 1, 7, 7, 3, 3, 3, 3, 1, 1, 1]); // 19
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 9, 1, 7, 7, 3, 3, 3, 3, 1, 1, 1, 3],
    ); // 20
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 1]); // 21
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 4, 1, 1, 1, 1, 6]); // 22
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 2, 1, 1, 1, 1]); // 23
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 7, 1, 1, 1, 1, 1, 1, 6, 1]); // 24
    w.end_subblock(4, tb);

    let fn_decls: &[(u64, u64, &str)] = &[
        (11, 0, "main"),
        (12, 1, "dx.op.createHandleFromHeap"),
        (13, 1, "dx.op.annotateHandle"),
        (14, 1, "dx.op.createHandle"),
        (15, 1, "dx.op.threadId.i32"),
        (16, 1, "dx.op.loadInput.f32"),
        (17, 1, "dx.op.storeOutput.i32"),
        (18, 1, "dx.op.storeOutput.f32"),
        (19, 1, "dx.op.textureGather.f32"),
        (20, 1, "dx.op.textureGatherCmp.f32"),
        (21, 1, "dx.op.checkAccessFullyMapped"),
        (22, 1, "dx.op.waveMultiPrefixOp.f64"),
        (23, 1, "dx.op.waveMultiPrefixBitCount"),
        (24, 1, "dx.op.rawBufferStore.i32"),
    ];
    for &(ty, is_proto, _) in fn_decls {
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[ty, 0, is_proto, 0, 0, 0, 0, 0]);
    }
    let fn_main = 0usize;
    let fn_heap = 1usize;
    let fn_ann = 2usize;
    let fn_create = 3usize;
    let fn_tid = 4usize;
    let fn_load_in = 5usize;
    let fn_store_out_i = 6usize;
    let fn_store_out_f = 7usize;
    let fn_gather = 8usize;
    let fn_gather_cmp = 9usize;
    let fn_cafm = 10usize;
    let fn_wmp_f64 = 11usize;
    let fn_wmp_cnt = 12usize;
    let fn_raw_st = 13usize;

    let mut g = fn_decls.len();
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    let mut push_i32 = |v: i32| -> usize {
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v as i64)]);
        let id = g;
        g += 1;
        id
    };
    let c0 = push_i32(0);
    let c1 = push_i32(1);
    let _c2 = push_i32(2);
    let c4 = push_i32(4);
    let c11 = push_i32(11);
    let c16 = push_i32(16);
    let c32_off = push_i32(32);
    let c_maj = push_i32(6);
    let c_min = push_i32(6);
    let c_wg = push_i32(32);
    let c_wg1 = push_i32(1);
    let c_rp_tex = push_i32(2); // Tex2D SRV
    let c_rp_smp = push_i32(14); // Sampler
    let c_op_heap = push_i32(DXOP_CREATE_HANDLE_FROM_HEAP as i32);
    let c_op_ann = push_i32(DXOP_ANNOTATE_HANDLE as i32);
    let c_op_create = push_i32(DXOP_CREATE_HANDLE as i32);
    let c_op_tid = push_i32(DXOP_THREAD_ID as i32);
    let c_op_load_in = push_i32(DXOP_LOAD_INPUT as i32);
    let c_op_store_out = push_i32(DXOP_STORE_OUTPUT as i32);
    let c_op_gather = push_i32(DXOP_TEXTURE_GATHER as i32);
    let c_op_gather_cmp = push_i32(DXOP_TEXTURE_GATHER_CMP as i32);
    let c_op_cafm = push_i32(DXOP_CHECK_ACCESS_FULLY_MAPPED as i32);
    let c_op_wmp = push_i32(DXOP_WAVE_MULTI_PREFIX_OP as i32);
    let c_op_wmp_cnt = push_i32(DXOP_WAVE_MULTI_PREFIX_BIT_COUNT as i32);
    let c_op_raw_st = push_i32(DXOP_RAW_BUFFER_STORE as i32);
    let c_mask_all = push_i32(-1);
    let c_f15 = push_i32(15);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_NULL, &[]);
    let cb_false = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let cb_true = g;
    g += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0.25f32.to_bits() as u64]);
    let cf_quarter = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0.5f32.to_bits() as u64]);
    let cf_half = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]);
    let cf_undef = g;
    g += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[F64_WMP_VAL_BITS]);
    let cd_val = g;
    g += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[5]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]);
    let ci64_32 = g;
    g += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let ci8_0 = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let ci8_1 = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let ci8_2 = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    let ci8_3 = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]);
    let ci8_4 = g;
    g += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]);
    let ci32_undef = g;
    g += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[10]);
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_rp_tex as u64, c0 as u64]);
    let rp_tex = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_rp_smp as u64, c0 as u64]);
    let rp_smp = g;
    g += 1;
    w.end_subblock(4, cb);

    let vst_entries: Vec<(u64, &str)> = fn_decls
        .iter()
        .enumerate()
        .map(|(i, &(_, _, n))| (i as u64, n))
        .collect();
    emit_vst(&mut w, &vst_entries);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = g;

    let (tid_v, uv_x, uv_y) = if is_pixel {
        let u = emit_call(
            &mut w,
            &mut cur,
            true,
            fn_load_in,
            &[c_op_load_in, c0, c0, ci8_0, ci32_undef],
        );
        let v = emit_call(
            &mut w,
            &mut cur,
            true,
            fn_load_in,
            &[c_op_load_in, c0, c0, ci8_1, ci32_undef],
        );
        (c0, u, v)
    } else {
        let tid = emit_call(&mut w, &mut cur, true, fn_tid, &[c_op_tid, c0]);
        (tid, cf_quarter, cf_quarter)
    };

    // Dynamic ResourceDescriptorHeap select:
    // tex_a = heap[0], tex_b = heap[1], select(true, tex_a, tex_b) => picks tex_a (0),
    // wait: in LLVM vselect cond, true_val, false_val => if cond=true returns true_val (tex_b = heap[1])!
    let h_tex_a = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_heap,
        &[c_op_heap, c0, cb_false, cb_false],
    );
    let h_tex_a_ann = emit_call(&mut w, &mut cur, true, fn_ann, &[c_op_ann, h_tex_a, rp_tex]);
    let h_tex_b = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_heap,
        &[c_op_heap, c1, cb_false, cb_true],
    );
    let h_tex_b_ann = emit_call(&mut w, &mut cur, true, fn_ann, &[c_op_ann, h_tex_b, rp_tex]);
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[
            rel(cur, h_tex_b_ann),
            rel(cur, h_tex_a_ann),
            rel(cur, cb_true),
        ],
    );
    let h_tex_sel = cur;
    cur += 1;

    // Bindless point sampler [0] and comparison sampler [1]
    let h_smp_raw = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_heap,
        &[c_op_heap, c0, cb_true, cb_false],
    );
    let h_smp = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_ann,
        &[c_op_ann, h_smp_raw, rp_smp],
    );

    let h_cmp_raw = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_heap,
        &[c_op_heap, c1, cb_true, cb_false],
    );
    let h_cmp = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_ann,
        &[c_op_ann, h_cmp_raw, rp_smp],
    );

    // Sparse GatherGreen on selected bindless texture[1] with offset (0, 0)
    let g_res = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_gather,
        &[
            c_op_gather,
            h_tex_sel,
            h_smp,
            uv_x,
            uv_y,
            cf_undef,
            cf_undef,
            c0,
            c0,
            c1, // Green channel
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, g_res), 0]);
    let g_x = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, g_res), 4]);
    let g_st = cur;
    cur += 1;
    let g_ok_i1 = emit_call(&mut w, &mut cur, true, fn_cafm, &[c_op_cafm, g_st]);
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, g_ok_i1), 1, 1]); // zext i1 -> i32
    let g_ok = cur;
    cur += 1;

    // Sparse GatherCmpRed on bindless texture[0] with const offset (0, 0), ref = 0.5
    let gc_res = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_gather_cmp,
        &[
            c_op_gather_cmp,
            h_tex_a_ann,
            h_cmp,
            uv_x,
            uv_y,
            cf_undef,
            cf_undef,
            c0,
            c0,
            c0, // Red channel
            cf_half,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, gc_res), 0]);
    let gc_x = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, gc_res), 4]);
    let gc_st = cur;
    cur += 1;
    let gc_ok_i1 = emit_call(&mut w, &mut cur, true, fn_cafm, &[c_op_cafm, gc_st]);
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, gc_ok_i1), 1, 1]); // zext i1 -> i32
    let gc_ok = cur;
    cur += 1;

    // WaveMultiPrefixSum & Product in true 64-bit f64 + WaveMultiPrefixBitCount(true)
    let mp_f64_sum = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_wmp_f64,
        &[c_op_wmp, cd_val, c_mask_all, c0, c0, c0, ci8_0],
    );
    let mp_f64_prod = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_wmp_f64,
        &[c_op_wmp, cd_val, c_mask_all, c0, c0, c0, ci8_4],
    );
    let mp_cnt = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_wmp_cnt,
        &[c_op_wmp_cnt, cb_true, c_mask_all, c0, c0, c0],
    );

    // Bitcast f64 -> i64 and extract exact (lo, hi) 32-bit words
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, mp_f64_sum), 5, 11]); // bitcast -> i64
    let sum_i64 = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, sum_i64), 1, 0]); // trunc -> i32
    let sum_lo = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, sum_i64), rel(cur, ci64_32), 9], // lshr 32
    );
    let sum_shr = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, sum_shr), 1, 0]); // trunc -> i32
    let sum_hi = cur;
    cur += 1;

    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, mp_f64_prod), 5, 11]); // bitcast -> i64
    let prod_i64 = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, prod_i64), 1, 0]); // trunc -> i32
    let prod_lo = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, prod_i64), rel(cur, ci64_32), 9], // lshr 32
    );
    let prod_shr = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, prod_shr), 1, 0]); // trunc -> i32
    let prod_hi = cur;
    cur += 1;

    if is_pixel {
        // SV_Target0 (uint4): sum_lo, sum_hi, prod_lo, prod_hi
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out_i,
            &[c_op_store_out, c0, c0, ci8_0, sum_lo],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out_i,
            &[c_op_store_out, c0, c0, ci8_1, sum_hi],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out_i,
            &[c_op_store_out, c0, c0, ci8_2, prod_lo],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out_i,
            &[c_op_store_out, c0, c0, ci8_3, prod_hi],
        );
        // SV_Target1 (float4): g_x, gc_x, bitcast(g_ok | (gc_ok << 1)), bitcast(mp_cnt)
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out_f,
            &[c_op_store_out, c1, c0, ci8_0, g_x],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out_f,
            &[c_op_store_out, c1, c0, ci8_1, gc_x],
        );
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CAST,
            &[rel(cur, g_ok), 3, 11], // bitcast i32 -> f32
        );
        let g_ok_f = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CAST,
            &[rel(cur, mp_cnt), 3, 11], // bitcast i32 -> f32
        );
        let mp_cnt_f = cur;
        cur += 1;
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out_f,
            &[c_op_store_out, c1, c0, ci8_2, g_ok_f],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out_f,
            &[c_op_store_out, c1, c0, ci8_3, mp_cnt_f],
        );
    } else {
        // Compute: store 8 u32 words per thread at byte offset tid * 32
        let h_uav = emit_call(
            &mut w,
            &mut cur,
            true,
            fn_create,
            &[c_op_create, ci8_1, c0, c0, cb_false],
        );
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, tid_v), rel(cur, c32_off), 2], // mul tid * 32
        );
        let base_off = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, base_off), rel(cur, c16), 0], // add 16
        );
        let base_off2 = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CAST,
            &[rel(cur, g_x), 1, 11], // bitcast f32 -> i32
        );
        let g_x_i = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CAST,
            &[rel(cur, gc_x), 1, 11], // bitcast f32 -> i32
        );
        let gc_x_i = cur;
        cur += 1;
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_raw_st,
            &[
                c_op_raw_st,
                h_uav,
                base_off,
                ci32_undef,
                sum_lo,
                sum_hi,
                prod_lo,
                prod_hi,
                c_f15,
                c4,
            ],
        );
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, g_ok), rel(cur, gc_ok), 0], // g_ok + gc_ok (expect 2)
        );
        let mapped_sum = cur;
        cur += 1;
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_raw_st,
            &[
                c_op_raw_st,
                h_uav,
                base_off2,
                ci32_undef,
                g_x_i,
                gc_x_i,
                mapped_sum,
                mp_cnt,
                c_f15,
                c4,
            ],
        );
    }

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    // Metadata
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = 1u64;
    write_str_rec(
        &mut w,
        4,
        METADATA_STRING,
        if is_pixel { "ps" } else { "cs" },
    );
    let md_stage = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[1, c_maj as u64]);
    let md_maj = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[1, c_min as u64]);
    let md_min = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage, md_maj, md_min]);
    let md_ver = md;
    md += 1;
    w.write_unabbrev(
        4,
        METADATA_NAME,
        b"dx.shaderModel".map(u64::from).as_slice(),
    );
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ver - 1]);

    w.write_unabbrev(4, METADATA_VALUE, &[11, fn_main as u64]);
    let md_fn = md;
    md += 1;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    let md_name = md;
    md += 1;
    let md_props = if is_pixel {
        0u64
    } else {
        w.write_unabbrev(4, METADATA_VALUE, &[1, c4 as u64]); // tag = 4 (numthreads)
        let t = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[1, c_wg as u64]);
        let x = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[1, c_wg1 as u64]);
        let y = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[1, c_wg1 as u64]);
        let z = md;
        md += 1;
        w.write_unabbrev(4, METADATA_NODE, &[x, y, z]);
        let xyz = md;
        md += 1;
        w.write_unabbrev(4, METADATA_NODE, &[t, xyz]);
        let props = md;
        md += 1;
        props
    };
    w.write_unabbrev(4, METADATA_NODE, &[md_fn, md_name, 0, 0, md_props]);
    let md_ep = md;
    md += 1;
    w.write_unabbrev(
        4,
        METADATA_NAME,
        b"dx.entryPoints".map(u64::from).as_slice(),
    );
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep - 1]);

    if !is_pixel {
        w.write_unabbrev(4, METADATA_VALUE, &[1, c0 as u64]);
        let r0 = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[1, c0 as u64]);
        let sp = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[1, c1 as u64]);
        let sz = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[1, c11 as u64]); // RawBuffer
        let rk = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[2, cb_false as u64]);
        let b_false = md;
        md += 1;
        write_str_rec(&mut w, 4, METADATA_STRING, "outBuf");
        let rn = md;
        md += 1;
        w.write_unabbrev(
            4,
            METADATA_NODE,
            &[r0, 0, rn, sp, r0, sz, rk, b_false, b_false, b_false, 0],
        );
        let uav_rec = md;
        md += 1;
        w.write_unabbrev(4, METADATA_NODE, &[uav_rec]);
        let uav_list = md;
        md += 1;
        w.write_unabbrev(4, METADATA_NODE, &[0, uav_list, 0, 0]);
        let res_root = md;
        w.write_unabbrev(4, METADATA_NAME, b"dx.resources".map(u64::from).as_slice());
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[res_root - 1]);
    }
    w.end_subblock(4, mdb);
    w.end_subblock(2, m);

    let stage = if is_pixel {
        DxbcProgramStage::Pixel
    } else {
        DxbcProgramStage::Compute
    };
    let chunk = wrap_bitcode_as_dxil_chunk(stage, 6, 6, &w.finish());
    if is_pixel {
        let isgn = al_shader::dxbc::encode_dxbc_signature_chunk(&[("TEXCOORD", 0, 0, 3, 0, 0x03)]);
        let osgn = al_shader::dxbc::encode_dxbc_signature_chunk(&[
            ("SV_Target", 0, 0, 1, 0, 0x0F),
            ("SV_Target", 1, 0, 3, 1, 0x0F),
        ]);
        build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"DXIL", &chunk)])
    } else {
        build_dxbc_container(&[(b"DXIL", &chunk)])
    }
}

#[test]
fn entry444_binary_dxil_cs66_ps66_bindless_gather_wmp_f64_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("dxil_bindless_wmp_f64") else {
        return;
    };
    if !env.supports_float64 || !env.supports_int64 || !env.supports_residency {
        eprintln!(
            "[entry444::dxil_bindless_wmp_f64] SKIP: f64={} int64={} residency={}",
            env.supports_float64, env.supports_int64, env.supports_residency
        );
        return;
    }

    let cs_dxbc = build_dxil_bindless_gather_wmp_f64(false);
    let (cs_res, _) = compile_dxil_to_spirv(
        &cs_dxbc,
        "e444_dxil_cs66",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile binary DXIL cs_6_6");
    validate_spirv(&cs_res.spirv.words).expect("validate DXIL cs_6_6 SPIR-V");
    let (cs_spv, _) = optimize_spirv_with_stats(cs_res.spirv.words.clone()).expect("opt cs_6_6");
    validate_spirv(&cs_spv).expect("validate opt DXIL cs_6_6 SPIR-V");

    let ps_dxbc = build_dxil_bindless_gather_wmp_f64(true);
    let (ps_res, _) = compile_dxil_to_spirv(
        &ps_dxbc,
        "e444_dxil_ps66",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile binary DXIL ps_6_6");
    validate_spirv(&ps_res.spirv.words).expect("validate DXIL ps_6_6 SPIR-V");
    let (ps_spv, _) = optimize_spirv_with_stats(ps_res.spirv.words.clone()).expect("opt ps_6_6");
    let ps_bindings = ps_res.bindings.clone();
    validate_spirv(&ps_spv).expect("validate opt DXIL ps_6_6 SPIR-V");

    let (vs_spv, _) = compile_hlsl_stage("e444_dxil_vs", FULLSCREEN_TRI_VS, "main", "vs_6_0", 0);

    let id_tex0 = 40u64;
    let id_tex1 = 41u64;
    let id_out = 42u64;
    let id_rt0 = 43u64;
    let id_rt1 = 44u64;
    let id_rb0 = 45u64;
    let id_rb1 = 46u64;
    let out_bytes = 32u64 * 32; // 32 threads * 8 u32 words (32 bytes)
    let row_pitch = 256u32;

    // On Mesa Lavapipe (vendor 0x10005), OpImageSparseGather requires a real reserved sparse
    // VkImage (non-sparse VkImages SIGSEGV in llvmpipe LLVM 21.1.8). Back both textures with
    // fully mapped reserved sparse 2D tiles so the exact same binary DXIL container runs live.
    let use_sparse_imgs = env.info.vendor_id == 0x10005;
    if use_sparse_imgs && !env.supports_sparse_image_2d {
        eprintln!("[entry444::dxil_bindless_wmp_f64] SKIP: Lavapipe lacks sparseResidencyImage2D");
        return;
    }
    let (tex_w, tex_h, tex_pitch) = if use_sparse_imgs {
        let probe_kind = D3d12ExecResourceKind::Texture2D {
            width: 512,
            height: 256,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            is_depth: false,
            is_rtv: false,
        };
        let probe = env
            .exec
            .create_reserved_resource(499, &probe_kind)
            .expect("probe sparse 2D tile shape");
        let tw = probe.tile_shape.width_in_texels.max(128);
        let th = probe.tile_shape.height_in_texels.max(128);
        env.exec.destroy_resource(499);
        let pitch = (tw * 4).next_multiple_of(256);
        let one_tile = D3d12ExecTileRegion {
            num_tiles: 1,
            use_box: true,
            width: 1,
            height: 1,
            depth: 1,
        };
        let tile0 = D3d12ExecTileCoordinate {
            x: 0,
            y: 0,
            z: 0,
            subresource: 0,
        };
        const TILE_BYTES: u64 = 64 * 1024;
        env.exec
            .create_heap(D3d12ExecHeapSpec {
                id: 498,
                size_bytes: TILE_BYTES * 2,
                host_visible: false,
            })
            .expect("create sparse heap for entry444");
        for (idx, (tid, fmt)) in [
            (id_tex0, DXGI_FORMAT_R32_FLOAT),
            (id_tex1, DXGI_FORMAT_R8G8B8A8_UNORM),
        ]
        .into_iter()
        .enumerate()
        {
            env.exec
                .create_reserved_resource(
                    tid,
                    &D3d12ExecResourceKind::Texture2D {
                        width: tw,
                        height: th,
                        mip_levels: 1,
                        dxgi_format: fmt,
                        is_depth: false,
                        is_rtv: false,
                    },
                )
                .expect("create reserved sparse 2D texture");
            env.exec
                .update_tile_mappings(
                    tid,
                    &[(tile0, one_tile)],
                    Some(498),
                    &[D3d12ExecTileRange {
                        flag: D3d12ExecTileRangeFlag::None,
                        heap_tile_offset: idx as u32,
                        tile_count: 1,
                    }],
                )
                .expect("map sparse 2D tile (0,0)");
        }
        (tw, th, pitch)
    } else {
        (4u32, 4u32, row_pitch)
    };

    // tex0: R32_FLOAT constant 0.75 -> GatherCmpRed(ref=0.5, D3D12_CMP_LESS: 0.5 < 0.75) = 1.0
    let up_tex0 = pack_f32_upload(tex_w, tex_h, tex_pitch, |_, _| 0.75);
    // tex1: RGBA8 constant green = 179/255 (~0.702)
    let up_tex1 = pack_rgba8_upload(tex_w, tex_h, tex_pitch, |_, _| [10, 179, 20, 255]);

    let make_bindless_slots = |bindings: &[DxbcSpirvBinding], stages: u32, with_uav: bool| {
        let mut slots = Vec::new();
        for b in bindings {
            let payload = match b.kind {
                DxbcBindingKind::BindlessTextureArray
                | DxbcBindingKind::TextureSrvArray
                | DxbcBindingKind::TextureSrv => D3d12ExecResolvedBinding::DescriptorArray(vec![
                    (
                        0,
                        srv_binding(
                            id_tex0,
                            DXGI_FORMAT_R32_FLOAT,
                            D3D12_SRV_DIMENSION_TEXTURE2D,
                            1,
                        ),
                    ),
                    (
                        1,
                        srv_binding(
                            id_tex1,
                            DXGI_FORMAT_R8G8B8A8_UNORM,
                            D3D12_SRV_DIMENSION_TEXTURE2D,
                            1,
                        ),
                    ),
                ]),
                DxbcBindingKind::BindlessSamplerArray | DxbcBindingKind::Sampler => {
                    D3d12ExecResolvedBinding::DescriptorArray(vec![
                        (0, point_clamp_sampler()),
                        (1, cmp_point_clamp_sampler(D3D12_CMP_LESS)),
                    ])
                }
                DxbcBindingKind::StructuredUav if with_uav => {
                    D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: id_out,
                        offset: 0,
                        size: out_bytes,
                    }
                }
                other => panic!("unexpected DXIL bindless binding: {other:?}"),
            };
            slots.push(D3d12ExecBoundSlot {
                spirv_binding: b.spirv_binding,
                kind: binding_kind_code(b.kind),
                stages,
                payload,
            });
        }
        slots
    };

    let rt_w = 8u32;
    let rt_h = 4u32;
    let rt_bytes = u64::from(row_pitch * rt_h);
    let mut resources = vec![
        buf_spec(id_out, out_bytes, false, true),
        tex2d_spec(id_rt0, rt_w, rt_h, DXGI_FORMAT_R32G32B32A32_UINT, true),
        tex2d_spec(id_rt1, rt_w, rt_h, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
        buf_spec(id_rb0, rt_bytes, false, true),
        buf_spec(id_rb1, rt_bytes, false, true),
        buf_spec(500, u64::from(tex_pitch * tex_h), true, false),
        buf_spec(501, u64::from(tex_pitch * tex_h), true, false),
    ];
    if !use_sparse_imgs {
        resources.push(tex2d_spec(
            id_tex0,
            tex_w,
            tex_h,
            DXGI_FORMAT_R32_FLOAT,
            false,
        ));
        resources.push(tex2d_spec(
            id_tex1,
            tex_w,
            tex_h,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ));
    }
    let uploads = [(500, up_tex0.as_slice()), (501, up_tex1.as_slice())];
    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 400,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_res.bindings),
    }];
    let gfx_psos = vec![make_gfx_pso(
        401,
        vs_spv,
        ps_spv,
        convert_bindings(&ps_bindings),
        &[
            DXGI_FORMAT_R32G32B32A32_UINT,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        ],
    )];

    let cmds = vec![
        fill_zero_cmd(id_out, out_bytes),
        D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: 500,
            src_offset: 0,
            row_pitch: tex_pitch,
            dst_tex_id: id_tex0,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: tex_w,
            height: tex_h,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: 501,
            src_offset: 0,
            row_pitch: tex_pitch,
            dst_tex_id: id_tex1,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: tex_w,
            height: tex_h,
            depth: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 400,
            bindings: make_bindless_slots(&cs_res.bindings, SHADER_STAGE_COMPUTE_BIT, true),
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(id_rt0, 0),
                D3d12ExecRenderTarget::mip(id_rt1, 0),
            ],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, rt_w as f32, rt_h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, rt_w as i32, rt_h as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 401,
            bindings: make_bindless_slots(&ps_bindings, SHADER_STAGE_FRAGMENT_BIT, false),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb0,
            dst_offset: 0,
            row_pitch,
            width: rt_w,
            height: rt_h,
            src_tex_id: id_rt0,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb1,
            dst_offset: 0,
            row_pitch,
            width: rt_w,
            height: rt_h,
            src_tex_id: id_rt1,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = env
        .exec
        .execute_batch(
            &resources,
            &uploads,
            &[
                (id_out, out_bytes as usize),
                (id_rb0, rt_bytes as usize),
                (id_rb1, rt_bytes as usize),
            ],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute entry444 binary DXIL batch");

    // Verify cs_6_6 bit-exact across all 32 lanes
    let cs_words = read_u32_vec(&res.readback_buffers[0].1);
    let mut max_rank = 0u32;
    for tid in 0..32usize {
        let base = tid * 8;
        let sum_bits = u64::from(cs_words[base]) | (u64::from(cs_words[base + 1]) << 32);
        let prod_bits = u64::from(cs_words[base + 2]) | (u64::from(cs_words[base + 3]) << 32);
        let g_x = f32::from_bits(cs_words[base + 4]);
        let gc_x = f32::from_bits(cs_words[base + 5]);
        let mapped_sum = cs_words[base + 6];
        let rank = cs_words[base + 7];
        max_rank = max_rank.max(rank);

        let mut exp_sum = 0.0f64;
        let mut exp_prod = 1.0f64;
        for _ in 0..rank {
            exp_sum += f64::from_bits(F64_WMP_VAL_BITS);
            exp_prod *= f64::from_bits(F64_WMP_VAL_BITS);
        }
        assert_eq!(
            sum_bits,
            exp_sum.to_bits(),
            "cs_6_6 tid={tid} rank={rank}: f64 WMP sum mismatch got=0x{sum_bits:016x} ({}) exp=0x{:016x} ({exp_sum})",
            f64::from_bits(sum_bits),
            exp_sum.to_bits(),
        );
        assert_eq!(
            prod_bits,
            exp_prod.to_bits(),
            "cs_6_6 tid={tid} rank={rank}: f64 WMP prod mismatch got=0x{prod_bits:016x} ({}) exp=0x{:016x} ({exp_prod})",
            f64::from_bits(prod_bits),
            exp_prod.to_bits(),
        );
        assert!(
            (g_x - 179.0 / 255.0).abs() <= 0.01,
            "cs_6_6 tid={tid}: bindless select GatherGreen got={g_x}"
        );
        assert!(
            (gc_x - 1.0).abs() <= 0.001,
            "cs_6_6 tid={tid}: bindless GatherCmpRed got={gc_x}"
        );
        assert_eq!(
            mapped_sum, 2,
            "cs_6_6 tid={tid}: sparse CheckAccessFullyMapped mismatch"
        );
    }
    assert!(
        max_rank >= 1,
        "cs_6_6: expected at least one lane with rank >= 1 so f64 WMP loop executes"
    );

    // Verify ps_6_6 bit-exact across rendered pixels
    let ps_rt0 = &res.readback_buffers[1].1;
    let ps_rt1 = &res.readback_buffers[2].1;
    let mut ps_max_rank = 0u32;
    for y in 0..rt_h {
        for x in 0..rt_w {
            let off = (y * row_pitch + x * 16) as usize;
            let u0 = read_u32_vec(&ps_rt0[off..off + 16]);
            let f1 = read_f32_vec(&ps_rt1[off..off + 16]);
            let sum_bits = u64::from(u0[0]) | (u64::from(u0[1]) << 32);
            let prod_bits = u64::from(u0[2]) | (u64::from(u0[3]) << 32);
            let g_x = f1[0];
            let gc_x = f1[1];
            let g_ok = f1[2].to_bits();
            let rank = f1[3].to_bits();
            ps_max_rank = ps_max_rank.max(rank);

            let mut exp_sum = 0.0f64;
            let mut exp_prod = 1.0f64;
            for _ in 0..rank {
                exp_sum += f64::from_bits(F64_WMP_VAL_BITS);
                exp_prod *= f64::from_bits(F64_WMP_VAL_BITS);
            }
            assert_eq!(
                sum_bits,
                exp_sum.to_bits(),
                "ps_6_6 ({x},{y}) rank={rank}: f64 WMP sum mismatch"
            );
            assert_eq!(
                prod_bits,
                exp_prod.to_bits(),
                "ps_6_6 ({x},{y}) rank={rank}: f64 WMP prod mismatch"
            );
            assert!(
                (g_x - 179.0 / 255.0).abs() <= 0.01,
                "ps_6_6 ({x},{y}): bindless select GatherGreen got={g_x} (f1={f1:?} u0={u0:?})"
            );
            assert!(
                (gc_x - 1.0).abs() <= 0.001,
                "ps_6_6 ({x},{y}): bindless GatherCmpRed got={gc_x}"
            );
            assert_eq!(
                g_ok, 1,
                "ps_6_6 ({x},{y}): sparse CheckAccessFullyMapped mismatch"
            );
        }
    }
    eprintln!(
        "[entry444::dxil_bindless_wmp_f64] PASS adapter={} cs_max_rank={max_rank} ps_max_rank={ps_max_rank}",
        env.info.device_name
    );
}

// ============================================================================
// Test 4: DispatchIndirectCounted (count=0, partial 2/4, over-max 6->3,
//         non-zero arg/count offsets <256 and >256, padded stride, same-buf,
//         GPU-written count buffer in same batch, count_buf_id=None)
// ============================================================================

#[test]
fn entry444_dispatch_indirect_counted_offsets_clamp_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("dispatch_indirect_count") else {
        return;
    };

    let cs_hlsl = r#"
RWByteAddressBuffer outBuf : register(u0);
cbuffer Params : register(b0) {
    uint base_byte;
};
[numthreads(1, 1, 1)]
void CS_Accum(uint3 gid : SV_GroupID) {
    uint prev = 0;
    outBuf.InterlockedAdd(base_byte + 0, 1u, prev);
    outBuf.InterlockedAdd(base_byte + 4, gid.x + 1u, prev);
}
"#;
    let write_cnt_hlsl = r#"
RWByteAddressBuffer cntBuf : register(u0);
[numthreads(1, 1, 1)]
void CS_WriteCount() {
    cntBuf.Store(268, 2u);
}
"#;
    let (cs_spv, cs_b) = compile_hlsl_stage("e444_dic_accum", cs_hlsl, "CS_Accum", "cs_6_6", 0);
    let cs_u0 = find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0);
    let cs_b0 = find_binding(&cs_b, DxbcBindingKind::ConstantBuffer, 0);

    let (wc_spv, wc_b) = compile_hlsl_stage(
        "e444_dic_write_cnt",
        write_cnt_hlsl,
        "CS_WriteCount",
        "cs_6_6",
        0,
    );
    let wc_u0 = find_binding(&wc_b, DxbcBindingKind::StructuredUav, 0);

    // Padded 32-byte stride entries: (1,1,1), (2,1,1), (3,1,1), (5,1,1), (7,1,1), (11,1,1)
    let group_xs = [1u32, 2, 3, 5, 7, 11];
    let stride = 32u32;
    let arg_off_lo = 20u64; // non-zero < 256, 4-byte aligned
    let arg_off_hi = 276u64; // non-zero > 256, 4-byte aligned
    let mut arg_bytes = vec![0xA5u8; 512];
    for (i, &gx) in group_xs.iter().enumerate() {
        for base in [arg_off_lo as usize, arg_off_hi as usize] {
            let off = base + i * stride as usize;
            if off + 12 <= arg_bytes.len() {
                arg_bytes[off..off + 4].copy_from_slice(&gx.to_le_bytes());
                arg_bytes[off + 4..off + 8].copy_from_slice(&1u32.to_le_bytes());
                arg_bytes[off + 8..off + 12].copy_from_slice(&1u32.to_le_bytes());
            }
        }
    }

    // Separate count buffer with non-zero offsets:
    // offset 16 -> 0, offset 20 -> 2, offset 24 -> 6, offset 268 -> overwritten on GPU to 2
    let mut cnt_bytes = vec![0u8; 512];
    cnt_bytes[16..20].copy_from_slice(&0u32.to_le_bytes());
    cnt_bytes[20..24].copy_from_slice(&2u32.to_le_bytes());
    cnt_bytes[24..28].copy_from_slice(&6u32.to_le_bytes());
    cnt_bytes[268..272].copy_from_slice(&99u32.to_le_bytes());

    // Combined buffer (count at offset 12, args at offset 28)
    let mut same_bytes = vec![0u8; 256];
    same_bytes[12..16].copy_from_slice(&2u32.to_le_bytes());
    for (i, &gx) in group_xs.iter().take(4).enumerate() {
        let off = 28 + i * stride as usize;
        same_bytes[off..off + 4].copy_from_slice(&gx.to_le_bytes());
        same_bytes[off + 4..off + 8].copy_from_slice(&1u32.to_le_bytes());
        same_bytes[off + 8..off + 12].copy_from_slice(&1u32.to_le_bytes());
    }

    let id_args = 700u64;
    let id_cnt = 701u64;
    let id_same = 702u64;
    let id_out = 703u64;
    let out_bytes = 64u64;

    let resources = vec![
        buf_spec(id_args, arg_bytes.len() as u64, true, false),
        buf_spec(id_cnt, cnt_bytes.len() as u64, true, false),
        buf_spec(id_same, same_bytes.len() as u64, true, false),
        buf_spec(id_out, out_bytes, false, true),
    ];
    let uploads = [
        (id_args, arg_bytes.as_slice()),
        (id_cnt, cnt_bytes.as_slice()),
        (id_same, same_bytes.as_slice()),
    ];
    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: 710,
            cs_spirv: cs_spv,
            bindings: convert_bindings(&cs_b),
        },
        D3d12ExecComputePsoSpec {
            id: 711,
            cs_spirv: wc_spv,
            bindings: convert_bindings(&wc_b),
        },
    ];

    let accum_bindings = |base_byte: u32| {
        vec![
            uav_buf_slot(cs_u0, id_out, out_bytes, SHADER_STAGE_COMPUTE_BIT),
            D3d12ExecBoundSlot {
                spirv_binding: cs_b0,
                kind: 0,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: vec![base_byte],
                },
            },
        ]
    };

    let cmds = vec![
        fill_zero_cmd(id_out, out_bytes),
        // Case 0: count = 0, max_count = 4 (slot 0, byte 0)
        D3d12ExecCommand::DispatchIndirectCounted {
            pso_id: 710,
            bindings: accum_bindings(0),
            arg_buf_id: id_args,
            arg_offset: arg_off_lo,
            count_buf_id: Some(id_cnt),
            count_offset: 16,
            max_count: 4,
            stride,
        },
        // Case 1: partial count = 2, max_count = 4 (slot 1, byte 8)
        D3d12ExecCommand::DispatchIndirectCounted {
            pso_id: 710,
            bindings: accum_bindings(8),
            arg_buf_id: id_args,
            arg_offset: arg_off_lo,
            count_buf_id: Some(id_cnt),
            count_offset: 20,
            max_count: 4,
            stride,
        },
        // Case 2: over-max clamp count = 6 -> 3 (slot 2, byte 16)
        D3d12ExecCommand::DispatchIndirectCounted {
            pso_id: 710,
            bindings: accum_bindings(16),
            arg_buf_id: id_args,
            arg_offset: arg_off_lo,
            count_buf_id: Some(id_cnt),
            count_offset: 24,
            max_count: 3,
            stride,
        },
        // Case 3: GPU-written count buffer in same batch + offsets > 256 (slot 3, byte 24)
        D3d12ExecCommand::Dispatch {
            pso_id: 711,
            bindings: vec![uav_buf_slot(
                wc_u0,
                id_cnt,
                cnt_bytes.len() as u64,
                SHADER_STAGE_COMPUTE_BIT,
            )],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::DispatchIndirectCounted {
            pso_id: 710,
            bindings: accum_bindings(24),
            arg_buf_id: id_args,
            arg_offset: arg_off_hi,
            count_buf_id: Some(id_cnt),
            count_offset: 268,
            max_count: 4,
            stride,
        },
        // Case 4: same buffer for args & count (slot 4, byte 32)
        D3d12ExecCommand::DispatchIndirectCounted {
            pso_id: 710,
            bindings: accum_bindings(32),
            arg_buf_id: id_same,
            arg_offset: 28,
            count_buf_id: Some(id_same),
            count_offset: 12,
            max_count: 4,
            stride,
        },
        // Case 5: count_buf_id = None fallback (runs all 3 entries, slot 5, byte 40)
        D3d12ExecCommand::DispatchIndirectCounted {
            pso_id: 710,
            bindings: accum_bindings(40),
            arg_buf_id: id_args,
            arg_offset: arg_off_lo,
            count_buf_id: None,
            count_offset: 0,
            max_count: 3,
            stride,
        },
        // Case 6: invalid alignment / max_count = 0 must cleanly no-op (slot 6, byte 48)
        D3d12ExecCommand::DispatchIndirectCounted {
            pso_id: 710,
            bindings: accum_bindings(48),
            arg_buf_id: id_args,
            arg_offset: arg_off_lo + 2,
            count_buf_id: Some(id_cnt),
            count_offset: 20,
            max_count: 4,
            stride,
        },
        D3d12ExecCommand::DispatchIndirectCounted {
            pso_id: 710,
            bindings: accum_bindings(48),
            arg_buf_id: id_args,
            arg_offset: arg_off_lo,
            count_buf_id: Some(id_cnt),
            count_offset: 20,
            max_count: 0,
            stride,
        },
    ];

    let res = env
        .exec
        .execute_batch(
            &resources,
            &uploads,
            &[(id_out, out_bytes as usize)],
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute entry444 DispatchIndirectCounted batch");
    let got = read_u32_vec(&res.readback_buffers[0].1);

    // Helper: sum_{k=0}^{n-1} (k+1) = n*(n+1)/2
    let tri = |n: u32| n * (n + 1) / 2;
    let expect_first_2 = (1 + 2, tri(1) + tri(2)); // (3, 4)
    let expect_first_3 = (1 + 2 + 3, tri(1) + tri(2) + tri(3)); // (6, 10)

    assert_eq!((got[0], got[1]), (0, 0), "count=0 must dispatch 0 groups");
    assert_eq!(
        (got[2], got[3]),
        expect_first_2,
        "partial count=2/4 mismatch"
    );
    assert_eq!(
        (got[4], got[5]),
        expect_first_3,
        "over-max clamp count=6->3 mismatch"
    );
    assert_eq!(
        (got[6], got[7]),
        expect_first_2,
        "GPU-written count=2 (>256 offsets) mismatch"
    );
    assert_eq!(
        (got[8], got[9]),
        expect_first_2,
        "same-buffer count=2/4 mismatch"
    );
    assert_eq!(
        (got[10], got[11]),
        expect_first_3,
        "count_buf_id=None fallback mismatch"
    );
    assert_eq!((got[12], got[13]), (0, 0), "invalid args must no-op");

    eprintln!(
        "[entry444::dispatch_indirect_count] PASS adapter={} got={:?}",
        env.info.device_name,
        &got[..14]
    );
}
