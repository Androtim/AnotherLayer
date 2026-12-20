//! Entry #427: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for:
//! 1. Exact IEEE-754 `double` (f64) arithmetic, comparisons, ternary, and math intrinsics
//!    (`+`, `-`, `*`, `/`, unary `-`, `fma`, `mad`, `min`, `max`, `abs`, `clamp`, `rcp`, `sqrt`,
//!    `floor`, `ceil`, `trunc`, `frac`) across `cs_6_6`, `ps_6_6`, and `ms_6_5`, including the
//!    exact Entry #421 repros and `double` / `double2` / `double3` / `double4` vectors.
//! 2. DX12U texture variants (`Texture2DArray`, `Texture3D`, `TextureCube`, `TextureCubeArray`
//!    with `SampleLevel` and `SampleCmpLevelZero`, `Texture2DMS.Load`) and `RWTexture1D` /
//!    `RWTexture2DArray` / `RWTexture3D` reads/writes and `InterlockedAdd`/`Max`/`Xor` atomics
//!    in `ms_6_5`, `as_6_5 -> ms_6_5`, and DXR `lib_6_5`.
//! 3. DXR dynamic BLAS refit (`ALLOW_UPDATE` / `PERFORM_UPDATE` in-place via `BuildRaytracingAsEx`
//!    with GPU-side `CopyBufferRegion` vertex update) and TLAS instance transform + visibility
//!    mask update, verifying initial hit position / `InstanceID`, updated hit position, and
//!    masked-out instance miss.
//! 4. `ClearUnorderedAccessViewUint` / `ClearUnorderedAccessViewFloat` across `RWBuffer`,
//!    `RWTexture2D`, `RWTexture2DArray`, and `RWTexture3D` (full and sub-box clears with negative,
//!    fractional, and sentinel bit patterns) plus chained non-zero-offset and overlapping
//!    `CopyBufferRegion` transfers.

use al_rhi::d3d12_vk_exec::{
    d3d12_rt_as_build_flags_to_vk, pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtGeomSpec, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec,
    D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord,
    D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE, D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE,
    D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_LESS_EQUAL: u32 = 4;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT: u32 = 0x80;
const D3D12_ADDR_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;

const D3D12_UAV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;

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

const MINIMAL_PS: &str = r#"
float4 main() : SV_Target0 {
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
    let dir = std::env::temp_dir().join(format!("al_entry427_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_mesh: bool,
    supports_task: bool,
    supports_f64: bool,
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
            eprintln!("[entry427 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_task = vk_dev.supports_task_shader();
    let supports_f64 = vk_dev.supports_shader_float64();
    eprintln!(
        "[entry427] {label}: adapter=`{}` vendor=0x{:04x} f64={} mesh={} task={} rt_pipe={}",
        info.device_name,
        info.vendor_id,
        supports_f64,
        supports_mesh,
        supports_task,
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
        supports_f64,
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
    let bindings = to_exec_bindings(&compiled.bindings, binding_offset);
    (words, bindings)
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

#[allow(clippy::too_many_arguments)]
fn tex_spec(
    id: u64,
    dimension: u32,
    width: u32,
    height: u32,
    depth_or_array_size: u32,
    mip_levels: u32,
    sample_count: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension,
            width,
            height,
            depth_or_array_size,
            mip_levels,
            sample_count,
            dxgi_format,
            is_depth,
            is_rtv,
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

fn storage_slot(
    stages: u32,
    b: D3d12ExecShaderBindingSpec,
    resource_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn tex_srv_slot(
    stages: u32,
    b: D3d12ExecShaderBindingSpec,
    resource_id: u64,
    dxgi_format: u32,
    view_dimension: u32,
    array_size: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format,
            view_dimension,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size,
        },
    }
}

fn storage_img_slot(
    stages: u32,
    b: D3d12ExecShaderBindingSpec,
    resource_id: u64,
    view_dimension: u32,
    array_size: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size,
            view_dimension,
        },
    }
}

fn point_sampler_slot(stages: u32, b: D3d12ExecShaderBindingSpec) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D12_ADDR_CLAMP,
            address_v: D3D12_ADDR_CLAMP,
            address_w: D3D12_ADDR_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D12_CMP_ALWAYS,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 16.0,
        },
    }
}

fn cmp_sampler_slot(stages: u32, b: D3d12ExecShaderBindingSpec) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT,
            address_u: D3D12_ADDR_CLAMP,
            address_v: D3D12_ADDR_CLAMP,
            address_w: D3D12_ADDR_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D12_CMP_LESS_EQUAL,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 16.0,
        },
    }
}

fn clear_rtv_zero(resource_id: u64) -> D3d12ExecCommand {
    D3d12ExecCommand::ClearRtv {
        resource_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    }
}

fn copy_buf_cmd(dst_id: u64, src_id: u64, num_bytes: u64) -> D3d12ExecCommand {
    D3d12ExecCommand::CopyBufferRegion {
        dst_id,
        dst_offset: 0,
        src_id,
        src_offset: 0,
        num_bytes,
    }
}

fn copy_buf_off(
    dst_id: u64,
    dst_offset: u64,
    src_id: u64,
    src_offset: u64,
    num_bytes: u64,
) -> D3d12ExecCommand {
    D3d12ExecCommand::CopyBufferRegion {
        dst_id,
        dst_offset,
        src_id,
        src_offset,
        num_bytes,
    }
}

fn align_pitch(row_bytes: u32) -> u32 {
    row_bytes.div_ceil(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
}

fn pack_rows_pitched(row_bytes: usize, rows: &[Vec<u8>]) -> (Vec<u8>, u32) {
    let pitch = align_pitch(row_bytes as u32) as usize;
    let mut out = vec![0u8; pitch * rows.len()];
    for (y, row) in rows.iter().enumerate() {
        out[y * pitch..y * pitch + row.len()].copy_from_slice(row);
    }
    (out, pitch as u32)
}

fn upload_tex2d_slice(
    tex_id: u64,
    buf_id: u64,
    slice: u32,
    w: u32,
    h: u32,
    row_pitch: u32,
) -> D3d12ExecCommand {
    D3d12ExecCommand::CopyBufferToTexture {
        dst_tex_id: tex_id,
        dst_mip: 0,
        dst_array_slice: slice,
        dst_x: 0,
        dst_y: 0,
        dst_z: 0,
        src_buf_id: buf_id,
        src_offset: 0,
        row_pitch,
        width: w,
        height: h,
        depth: 1,
    }
}

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    as_spirv: Option<Vec<u32>>,
    ms_spirv: Option<Vec<u32>>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv,
        ms_spirv,
        ps_spirv,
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
        num_rts: 1,
        rtv_formats: [rtv_format; 8],
        dsv_format: 0,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn read_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

fn read_f32(bytes: &[u8], off: usize) -> f32 {
    f32::from_bits(read_u32(bytes, off))
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32s_to_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn make_tlas_instance(
    transform: [f32; 12],
    instance_id: u32,
    mask: u8,
    hit_group_offset: u32,
    flags: u8,
) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, v) in transform.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let id_and_mask = (instance_id & 0x00FF_FFFF) | (u32::from(mask) << 24);
    let sbt_and_flags = (hit_group_offset & 0x00FF_FFFF) | (u32::from(flags) << 24);
    out[48..52].copy_from_slice(&id_and_mask.to_le_bytes());
    out[52..56].copy_from_slice(&sbt_and_flags.to_le_bytes());
    out
}

fn identity_xform(tx: f32, ty: f32, tz: f32) -> [f32; 12] {
    [1.0, 0.0, 0.0, tx, 0.0, 1.0, 0.0, ty, 0.0, 0.0, 1.0, tz]
}

// ============================================================================
// Test 1: IEEE-754 double/f64 Arithmetic, Comparisons, Ternary & Intrinsics
// ============================================================================

#[test]
fn entry427_f64_arith_compare_ternary_intrinsics_live_gpu_e2e() {
    let _gpu = gpu_test_lock();
    let Some(mut env) = try_create_executor("f64_arith") else {
        return;
    };
    assert!(
        env.supports_f64,
        "adapter `{}` must advertise shaderFloat64 for Entry #427 Test 1",
        env.info.device_name
    );

    let cs_hlsl = r#"
RWStructuredBuffer<uint> OutWords : register(u0);

void StoreF64(uint slot, double v) {
    uint lo = 0;
    uint hi = 0;
    asuint(v, lo, hi);
    OutWords[slot * 2 + 0] = lo;
    OutWords[slot * 2 + 1] = hi;
}

void StoreU64(uint slot, uint64_t v) {
    OutWords[slot * 2 + 0] = uint(v & 0xFFFFFFFFull);
    OutWords[slot * 2 + 1] = uint(v >> 32);
}

[numthreads(1, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    // Exact Entry #421 repros
    double r0 = double(1.5) + double(-10.0) + double(3.0);
    uint64_t r1 = uint64_t(double(16) + double(8) * 0.25) + 21;
    StoreF64(0, r0);
    StoreU64(1, r1);

    // High-precision >24-bit mantissa arithmetic (cannot be represented in float32)
    double tiny = asdouble(0x00000001u, 0x3FF00000u); // 1.0 + 2^-52
    double tiny_sum = tiny + asdouble(0x00000003u, 0x3FF00000u); // 2.0 + 4 * 2^-52
    StoreF64(2, tiny_sum);

    // Scalar +, -, *, /, unary -
    double a = double(12.5);
    double b = double(4.0);
    StoreF64(3, a + b);
    StoreF64(4, a - b);
    StoreF64(5, a * b);
    StoreF64(6, a / b);
    StoreF64(7, -a);

    // Scalar comparisons packed into bitmask (slots 8..9)
    uint cmp_mask = 0;
    cmp_mask |= (r0 == double(-5.5)) ? (1u << 0) : 0u;
    cmp_mask |= (r0 != double(-5.0)) ? (1u << 1) : 0u;
    cmp_mask |= (r0 < double(0.0)) ? (1u << 2) : 0u;
    cmp_mask |= (r0 <= double(-5.5)) ? (1u << 3) : 0u;
    cmp_mask |= (a >= double(12.5)) ? (1u << 4) : 0u;
    cmp_mask |= (a > double(12.0)) ? (1u << 5) : 0u;
    cmp_mask |= (r0 == double(1.0)) ? (1u << 6) : 0u; // must be 0
    cmp_mask |= (a < b) ? (1u << 7) : 0u;             // must be 0
    StoreU64(8, uint64_t(cmp_mask));

    // Scalar ternary
    double t_true = (r0 < double(0.0)) ? double(42.25) : double(-1.0);
    double t_false = (r0 > double(0.0)) ? double(42.25) : double(-9.75);
    StoreF64(9, t_true);
    StoreF64(10, t_false);

    // Scalar intrinsics
    StoreF64(11, fma(double(1.5), double(3.0), double(0.25)));
    StoreF64(12, mad(double(2.5), double(-4.0), double(1.25)));
    StoreF64(13, min(double(-3.5), double(2.0)));
    StoreF64(14, max(double(-3.5), double(2.0)));
    StoreF64(15, abs(double(-7.125)));
    StoreF64(16, clamp(double(9.5), double(-1.0), double(4.25)));
    StoreF64(17, rcp(double(4.0)));
    StoreF64(18, sqrt(double(6.25)));
    StoreF64(19, floor(double(-1.25)));
    StoreF64(20, ceil(double(-1.25)));
    StoreF64(21, trunc(double(-1.75)));
    StoreF64(22, frac(double(3.25)));

    // double2 ops, compare, ternary, intrinsics
    double2 v2a = double2(1.5, -2.5);
    double2 v2b = double2(4.0, 2.0);
    double2 v2_res = (-v2a + v2b) * double2(2.0, 0.5) - double2(1.0, 0.25);
    StoreF64(23, v2_res.x);
    StoreF64(24, v2_res.y);
    double2 v2_tern = (v2a < double2(0.0, 0.0)) ? double2(10.0, 20.0) : double2(30.0, 40.0);
    StoreF64(25, v2_tern.x);
    StoreF64(26, v2_tern.y);
    double2 v2_int = clamp(abs(v2a), double2(2.0, 1.0), double2(5.0, 2.0));
    StoreF64(27, v2_int.x);
    StoreF64(28, v2_int.y);

    // double3 ops, intrinsics
    double3 v3a = double3(1.0, -3.25, 9.0);
    double3 v3b = double3(2.0, 4.0, 0.25);
    double3 v3_res = fma(v3a, v3b, double3(0.5, 1.0, 0.75));
    StoreF64(29, v3_res.x);
    StoreF64(30, v3_res.y);
    StoreF64(31, v3_res.z);
    double3 v3_div = double3(8.0, -6.0, 4.0) / double3(2.0, 4.0, 8.0);
    StoreF64(32, v3_div.x);
    StoreF64(33, v3_div.y);
    StoreF64(34, v3_div.z);

    // double4 ops, compare, intrinsics
    double4 v4a = double4(-1.25, 2.75, -3.5, 16.0);
    double4 v4_fl = floor(v4a);
    double4 v4_ce = ceil(v4a);
    StoreF64(35, v4_fl.x);
    StoreF64(36, v4_fl.y);
    StoreF64(37, v4_ce.z);
    StoreF64(38, sqrt(v4a.w));
    double4 v4_sub = v4a - double4(0.25, 0.75, -0.5, 1.0);
    StoreF64(39, v4_sub.x);
    StoreF64(40, v4_sub.y);
    StoreF64(41, v4_sub.z);
    StoreF64(42, v4_sub.w);
    uint v4_cmp = 0;
    bool4 b4 = (v4a > double4(0.0, 0.0, 0.0, 0.0));
    v4_cmp |= b4.x ? 1u : 0u;
    v4_cmp |= b4.y ? 2u : 0u;
    v4_cmp |= b4.z ? 4u : 0u;
    v4_cmp |= b4.w ? 8u : 0u;
    StoreU64(43, uint64_t(v4_cmp));
}
"#;

    let ps_hlsl = r#"
RWStructuredBuffer<uint> PsOut : register(u0);

void StoreF64(uint slot, double v) {
    uint lo = 0;
    uint hi = 0;
    asuint(v, lo, hi);
    PsOut[slot * 2 + 0] = lo;
    PsOut[slot * 2 + 1] = hi;
}

float4 main() : SV_Target0 {
    double r0 = double(1.5) + double(-10.0) + double(3.0);
    uint64_t r1 = uint64_t(double(16) + double(8) * 0.25) + 21;
    double3 v = mad(double3(1.5, -2.0, 4.0), double3(2.0, 3.0, 0.25), double3(0.5, 1.0, 0.0));
    StoreF64(0, r0);
    PsOut[2] = uint(r1 & 0xFFFFFFFFull);
    PsOut[3] = uint(r1 >> 32);
    StoreF64(2, abs(v.y));
    StoreF64(3, (v.x > double(3.0)) ? sqrt(double(9.0)) : double(-1.0));
    StoreF64(4, floor(double(-2.25)));
    StoreF64(5, frac(double(5.75)));
    StoreF64(6, rcp(double(8.0)));
    StoreF64(7, v.z);
    return float4(1.0, 0.0, 0.0, 1.0);
}
"#;

    let ms_hlsl = r#"
RWStructuredBuffer<uint> MsOut : register(u0);

void StoreF64(uint slot, double v) {
    uint lo = 0;
    uint hi = 0;
    asuint(v, lo, hi);
    MsOut[slot * 2 + 0] = lo;
    MsOut[slot * 2 + 1] = hi;
}

struct VertOut {
    float4 pos : SV_Position;
};

[numthreads(1, 1, 1)]
[outputtopology("triangle")]
void main(uint tid : SV_GroupIndex, out vertices VertOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    if (tid == 0) {
        verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
        verts[1].pos = float4( 3.0, -1.0, 0.0, 1.0);
        verts[2].pos = float4(-1.0,  3.0, 0.0, 1.0);
        tris[0] = uint3(0, 1, 2);

        double r0 = double(1.5) + double(-10.0) + double(3.0);
        uint64_t r1 = uint64_t(double(16) + double(8) * 0.25) + 21;
        double4 d4 = double4(1.5, -2.5, 4.0, 9.0);
        double4 r4 = fma(d4, double4(2.0, -2.0, 0.5, 0.25), double4(0.0, 0.0, 1.0, 0.0));
        StoreF64(0, r0);
        MsOut[2] = uint(r1 & 0xFFFFFFFFull);
        MsOut[3] = uint(r1 >> 32);
        StoreF64(2, r4.x);
        StoreF64(3, r4.y);
        StoreF64(4, r4.z);
        StoreF64(5, sqrt(d4.w));
        StoreF64(6, ceil(double(-3.75)));
        StoreF64(7, trunc(double(-3.75)));
    }
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry427_f64_cs",
        cs_hlsl,
        "main",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let cs_u0 = find_binding(&cs_b, 4, 0);
    let cs_bytes = 44u64 * 8;
    let cs_pso = D3d12ExecComputePsoSpec {
        id: 42701,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let cs_res = env
        .exec
        .execute_batch(
            &[
                buf_spec(42710, cs_bytes, false, false),
                buf_spec(42711, cs_bytes, false, true),
            ],
            &[],
            &[(42711, cs_bytes as usize)],
            &[],
            &[cs_pso],
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id: 42701,
                    bindings: vec![storage_slot(
                        SHADER_STAGE_COMPUTE_BIT,
                        cs_u0,
                        42710,
                        cs_bytes,
                    )],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                copy_buf_cmd(42711, 42710, cs_bytes),
            ],
            None,
        )
        .expect("entry427 cs_6_6 f64 dispatch");
    let rb = find_rb(&cs_res.readback_buffers, 42711);
    let expected_f64: &[(usize, f64, &str)] = &[
        (0, -5.5, "repro r0"),
        (
            2,
            f64::from_bits(0x4000_0000_0000_0002),
            "tiny_sum >24-bit mantissa",
        ),
        (3, 16.5, "a + b"),
        (4, 8.5, "a - b"),
        (5, 50.0, "a * b"),
        (6, 3.125, "a / b"),
        (7, -12.5, "-a"),
        (9, 42.25, "ternary true"),
        (10, -9.75, "ternary false"),
        (11, 4.75, "fma"),
        (12, -8.75, "mad"),
        (13, -3.5, "min"),
        (14, 2.0, "max"),
        (15, 7.125, "abs"),
        (16, 4.25, "clamp"),
        (17, 0.25, "rcp(4.0)"),
        (18, 2.5, "sqrt(6.25)"),
        (19, -2.0, "floor(-1.25)"),
        (20, -1.0, "ceil(-1.25)"),
        (21, -1.0, "trunc(-1.75)"),
        (22, 0.25, "frac(3.25)"),
        (23, 4.0, "double2.x"),
        (24, 2.0, "double2.y"),
        (25, 30.0, "double2 ternary.x"),
        (26, 20.0, "double2 ternary.y"),
        (27, 2.0, "double2 clamp.x"),
        (28, 2.0, "double2 clamp.y"),
        (29, 2.5, "double3 fma.x"),
        (30, -12.0, "double3 fma.y"),
        (31, 3.0, "double3 fma.z"),
        (32, 4.0, "double3 div.x"),
        (33, -1.5, "double3 div.y"),
        (34, 0.5, "double3 div.z"),
        (35, -2.0, "double4 floor.x"),
        (36, 2.0, "double4 floor.y"),
        (37, -3.0, "double4 ceil.z"),
        (38, 4.0, "double4 sqrt.w"),
        (39, -1.5, "double4 sub.x"),
        (40, 2.0, "double4 sub.y"),
        (41, -3.0, "double4 sub.z"),
        (42, 15.0, "double4 sub.w"),
    ];
    for &(slot, exp, name) in expected_f64 {
        let got_bits = read_u64(rb, slot * 8);
        let exp_bits = exp.to_bits();
        assert_eq!(
            got_bits,
            exp_bits,
            "cs_6_6 f64 `{name}` (slot {slot}): got 0x{got_bits:016x} ({}), expected 0x{exp_bits:016x} ({exp})",
            f64::from_bits(got_bits)
        );
    }
    assert_eq!(read_u64(rb, 8), 39, "cs_6_6 repro r1 uint64_t");
    assert_eq!(read_u64(rb, 8 * 8), 0x3F, "cs_6_6 scalar compare bitmask");
    assert_eq!(
        read_u64(rb, 43 * 8),
        0b1010,
        "cs_6_6 double4 compare bitmask"
    );

    // ps_6_6
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry427_fs_vs",
        FULLSCREEN_TRI_VS,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry427_f64_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let ps_u0 = find_binding(&ps_b, 4, 0);
    let ps_bytes = 8u64 * 8;
    let ps_pso = make_gfx_pso(
        42702,
        vs_spv,
        None,
        None,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    );
    let ps_res = env
        .exec
        .execute_batch(
            &[
                tex2d_spec(42712, 1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
                buf_spec(42713, ps_bytes, false, false),
                buf_spec(42714, ps_bytes, false, true),
            ],
            &[],
            &[(42714, ps_bytes as usize)],
            &[ps_pso],
            &[],
            &[
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(42712, 0)],
                    dsv: None,
                },
                clear_rtv_zero(42712),
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 1.0, 1.0, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, 1, 1]]),
                D3d12ExecCommand::SetTopology(4),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: 42702,
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                    bindings: vec![storage_slot(
                        SHADER_STAGE_FRAGMENT_BIT,
                        ps_u0,
                        42713,
                        ps_bytes,
                    )],
                },
                copy_buf_cmd(42714, 42713, ps_bytes),
            ],
            None,
        )
        .expect("entry427 ps_6_6 f64 draw");
    let ps_rb = find_rb(&ps_res.readback_buffers, 42714);
    assert_eq!(read_u64(ps_rb, 0), (-5.5f64).to_bits(), "ps_6_6 repro r0");
    assert_eq!(read_u64(ps_rb, 8), 39, "ps_6_6 repro r1");
    assert_eq!(read_u64(ps_rb, 16), 5.0f64.to_bits(), "ps_6_6 abs(mad.y)");
    assert_eq!(read_u64(ps_rb, 24), 3.0f64.to_bits(), "ps_6_6 ternary sqrt");
    assert_eq!(read_u64(ps_rb, 32), (-3.0f64).to_bits(), "ps_6_6 floor");
    assert_eq!(read_u64(ps_rb, 40), 0.75f64.to_bits(), "ps_6_6 frac");
    assert_eq!(read_u64(ps_rb, 48), 0.125f64.to_bits(), "ps_6_6 rcp(8.0)");
    assert_eq!(read_u64(ps_rb, 56), 1.0f64.to_bits(), "ps_6_6 mad.z");

    // ms_6_5
    if env.supports_mesh {
        let (ms_spv, ms_b) = compile_hlsl_stage(
            "entry427_f64_ms",
            ms_hlsl,
            "main",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let (mps_spv, mps_b) = compile_hlsl_stage(
            "entry427_min_ps",
            MINIMAL_PS,
            "main",
            "ps_6_0",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let ms_u0 = find_binding(&ms_b, 4, 0);
        let ms_bytes = 8u64 * 8;
        let ms_pso = make_gfx_pso(
            42703,
            Vec::new(),
            None,
            Some(ms_spv),
            Some(mps_spv),
            merge_bindings(&[&ms_b, &mps_b]),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        );
        let ms_res = env
            .exec
            .execute_batch(
                &[
                    tex2d_spec(42715, 2, 2, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
                    buf_spec(42716, ms_bytes, false, false),
                    buf_spec(42717, ms_bytes, false, true),
                ],
                &[],
                &[(42717, ms_bytes as usize)],
                &[ms_pso],
                &[],
                &[
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![D3d12ExecRenderTarget::mip(42715, 0)],
                        dsv: None,
                    },
                    clear_rtv_zero(42715),
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 2.0, 2.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 2, 2]]),
                    D3d12ExecCommand::DispatchMesh {
                        pso_id: 42703,
                        bindings: vec![storage_slot(SHADER_STAGE_MESH_EXT, ms_u0, 42716, ms_bytes)],
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                    copy_buf_cmd(42717, 42716, ms_bytes),
                ],
                None,
            )
            .expect("entry427 ms_6_5 f64 DispatchMesh");
        let ms_rb = find_rb(&ms_res.readback_buffers, 42717);
        assert_eq!(read_u64(ms_rb, 0), (-5.5f64).to_bits(), "ms_6_5 repro r0");
        assert_eq!(read_u64(ms_rb, 8), 39, "ms_6_5 repro r1");
        assert_eq!(read_u64(ms_rb, 16), 3.0f64.to_bits(), "ms_6_5 fma.x");
        assert_eq!(read_u64(ms_rb, 24), 5.0f64.to_bits(), "ms_6_5 fma.y");
        assert_eq!(read_u64(ms_rb, 32), 3.0f64.to_bits(), "ms_6_5 fma.z");
        assert_eq!(read_u64(ms_rb, 40), 3.0f64.to_bits(), "ms_6_5 sqrt");
        assert_eq!(read_u64(ms_rb, 48), (-3.0f64).to_bits(), "ms_6_5 ceil");
        assert_eq!(read_u64(ms_rb, 56), (-3.0f64).to_bits(), "ms_6_5 trunc");
    } else {
        eprintln!("[entry427 skip] ms_6_5 f64 subtest: mesh shaders unsupported");
    }
}

// ============================================================================
// Test 2: DX12U Texture Variants & RWTexture* Atomics in ms_6_5 / as_6_5 / lib_6_5
// ============================================================================

#[test]
fn entry427_dx12u_tex_variants_and_rwtex_atomics_live_gpu_e2e() {
    let _gpu = gpu_test_lock();
    let Some(mut env) = try_create_executor("dx12u_tex_variants") else {
        return;
    };
    if !env.supports_mesh || !env.supports_task || !env.info.capabilities.ray_tracing_pipeline {
        eprintln!(
            "[entry427 skip] Test 2 requires mesh={} task={} rt_pipe={}",
            env.supports_mesh, env.supports_task, env.info.capabilities.ray_tracing_pipeline
        );
        return;
    }

    // Prepare deterministic texture resources:
    // - Texture2DArray (4x4, 2 slices, RGBA32_FLOAT): slice0=(1,2,3,4), slice1=(5,6,7,8)
    // - Texture3D (2x2x2, RGBA32_FLOAT): z0=(10,20,30,40), z1=(50,60,70,80)
    // - TextureCube (2x2, 6 faces, RGBA32_FLOAT): face f=(f+1, 0, 0, 1)
    // - TextureCubeArray (2x2, 12 slices = 2 cubes, R32_FLOAT): cube0=0.25, cube1=0.75
    // - Texture2DMS (2x2, 4 samples, RGBA32_FLOAT): rendered via PS using SV_SampleIndex
    let tex2darr_id = 42720u64;
    let tex3d_id = 42721u64;
    let texcube_id = 42722u64;
    let texcubearr_id = 42723u64;
    let tex2dms_id = 42724u64;
    let rw1d_id = 42725u64;
    let rw2darr_id = 42726u64;
    let rw3d_id = 42727u64;

    let mut up_bufs: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut prep_res: Vec<D3d12ExecResourceSpec> = vec![
        tex_spec(
            tex2darr_id,
            3,
            2,
            2,
            2,
            1,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        tex_spec(
            tex3d_id,
            4,
            2,
            2,
            2,
            1,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        tex_spec(
            texcube_id,
            3,
            2,
            2,
            6,
            1,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        tex_spec(
            texcubearr_id,
            3,
            2,
            2,
            12,
            1,
            1,
            DXGI_FORMAT_R32_FLOAT,
            false,
            false,
        ),
        tex_spec(
            tex2dms_id,
            3,
            2,
            2,
            1,
            1,
            4,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        tex_spec(
            rw1d_id,
            2,
            4,
            1,
            1,
            1,
            1,
            DXGI_FORMAT_R32_UINT,
            false,
            false,
        ),
        tex_spec(
            rw2darr_id,
            3,
            2,
            2,
            2,
            1,
            1,
            DXGI_FORMAT_R32_UINT,
            false,
            false,
        ),
        tex_spec(
            rw3d_id,
            4,
            2,
            2,
            2,
            1,
            1,
            DXGI_FORMAT_R32_UINT,
            false,
            false,
        ),
    ];
    let mut prep_cmds: Vec<D3d12ExecCommand> = Vec::new();

    // Texture2DArray slices (2x2 RGBA32F each)
    for slice in 0..2u32 {
        let base = if slice == 0 { 1.0f32 } else { 5.0f32 };
        let px = f32s_to_bytes(&[base, base + 1.0, base + 2.0, base + 3.0]);
        let row = [px.clone(), px].concat();
        let (bytes, pitch) = pack_rows_pitched(row.len(), &[row.clone(), row]);
        let bid = 42730 + u64::from(slice);
        prep_res.push(buf_spec(bid, bytes.len() as u64, true, false));
        up_bufs.push((bid, bytes));
        prep_cmds.push(upload_tex2d_slice(tex2darr_id, bid, slice, 2, 2, pitch));
    }

    // Texture3D (2x2x2 RGBA32F)
    {
        let mut all_slices = Vec::new();
        let px0 = f32s_to_bytes(&[10.0, 20.0, 30.0, 40.0]);
        let px1 = f32s_to_bytes(&[50.0, 60.0, 70.0, 80.0]);
        let row0 = [px0.clone(), px0].concat();
        let row1 = [px1.clone(), px1].concat();
        let (s0, pitch) = pack_rows_pitched(row0.len(), &[row0.clone(), row0]);
        let (s1, _) = pack_rows_pitched(row1.len(), &[row1.clone(), row1]);
        all_slices.extend_from_slice(&s0);
        all_slices.extend_from_slice(&s1);
        let bid = 42732u64;
        prep_res.push(buf_spec(bid, all_slices.len() as u64, true, false));
        up_bufs.push((bid, all_slices));
        prep_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex3d_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: bid,
            src_offset: 0,
            row_pitch: pitch,
            width: 2,
            height: 2,
            depth: 2,
        });
    }

    // TextureCube (6 faces, 2x2 RGBA32F): face f has (f+1, 0, 0, 1)
    for face in 0..6u32 {
        let px = f32s_to_bytes(&[(face + 1) as f32, 0.0, 0.0, 1.0]);
        let row = [px.clone(), px].concat();
        let (bytes, pitch) = pack_rows_pitched(row.len(), &[row.clone(), row]);
        let bid = 42740 + u64::from(face);
        prep_res.push(buf_spec(bid, bytes.len() as u64, true, false));
        up_bufs.push((bid, bytes));
        prep_cmds.push(upload_tex2d_slice(texcube_id, bid, face, 2, 2, pitch));
    }

    // TextureCubeArray (2 cubes = 12 slices, 2x2 R32F): cube0=0.25, cube1=0.75
    for slice in 0..12u32 {
        let v = if slice < 6 { 0.25f32 } else { 0.75f32 };
        let row = f32s_to_bytes(&[v, v]);
        let (bytes, pitch) = pack_rows_pitched(row.len(), &[row.clone(), row]);
        let bid = 42750 + u64::from(slice);
        prep_res.push(buf_spec(bid, bytes.len() as u64, true, false));
        up_bufs.push((bid, bytes));
        prep_cmds.push(upload_tex2d_slice(texcubearr_id, bid, slice, 2, 2, pitch));
    }

    // Clear RWTexture* to known zero state (and rw1d[2] = 0x55 before Xor)
    prep_cmds.push(D3d12ExecCommand::ClearTextureRegion {
        dst_id: rw1d_id,
        mip_slice: 0,
        array_slice: 0,
        color_bits: [0, 0, 0, 0],
        dst_box: None,
    });
    for s in 0..2u32 {
        prep_cmds.push(D3d12ExecCommand::ClearTextureRegion {
            dst_id: rw2darr_id,
            mip_slice: 0,
            array_slice: s,
            color_bits: [0, 0, 0, 0],
            dst_box: None,
        });
    }
    prep_cmds.push(D3d12ExecCommand::ClearTextureRegion {
        dst_id: rw3d_id,
        mip_slice: 0,
        array_slice: 0,
        color_bits: [0, 0, 0, 0],
        dst_box: None,
    });

    // Populate Texture2DMS (4 samples) via MSAA PS writing sample-distinct color.
    let msaa_ps_hlsl = r#"
float4 main(uint sid : SV_SampleIndex) : SV_Target0 {
    return float4(float(sid + 1), float(sid * 10 + 1), 0.5, 1.0);
}
"#;
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry427_msaa_vs",
        FULLSCREEN_TRI_VS,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (msaa_ps_spv, msaa_ps_b) = compile_hlsl_stage(
        "entry427_msaa_ps",
        msaa_ps_hlsl,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let mut msaa_pso = make_gfx_pso(
        42720,
        vs_spv,
        None,
        None,
        Some(msaa_ps_spv),
        merge_bindings(&[&vs_b, &msaa_ps_b]),
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    );
    msaa_pso.sample_count = 4;
    prep_cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(tex2dms_id, 0)],
        dsv: None,
    });
    prep_cmds.push(clear_rtv_zero(tex2dms_id));
    prep_cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, 2.0, 2.0, 0.0, 1.0,
    ]]));
    prep_cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 2, 2]]));
    prep_cmds.push(D3d12ExecCommand::SetTopology(4));
    prep_cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 42720,
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
        bindings: Vec::new(),
    });

    let up_refs: Vec<(u64, &[u8])> = up_bufs.iter().map(|(id, b)| (*id, b.as_slice())).collect();
    env.exec
        .execute_batch(&prep_res, &up_refs, &[], &[msaa_pso], &[], &prep_cmds, None)
        .expect("entry427 Test 2 resource upload and MSAA fill");

    // 2a: as_6_5 -> ms_6_5 exercising all texture variants & RWTexture* atomics
    let as_hlsl = r#"
Texture2DArray<float4> T2dArr : register(t0);
Texture3D<float4> T3d : register(t1);
TextureCube<float4> TCube : register(t2);
TextureCubeArray<float> TCubeArr : register(t3);
Texture2DMS<float4> T2dMs : register(t4);
SamplerState Smp : register(s0);
SamplerComparisonState CmpSmp : register(s1);
RWTexture1D<uint> Rw1d : register(u0);
RWTexture2DArray<uint> Rw2dArr : register(u1);
RWTexture3D<uint> Rw3d : register(u2);

struct Payload {
    float4 a;
    float4 b;
    uint cmp_bits;
};

groupshared Payload gPayload;

[numthreads(1, 1, 1)]
void main() {
    float4 s2a = T2dArr.SampleLevel(Smp, float3(0.5, 0.5, 1.0), 0.0);
    float4 s3d = T3d.SampleLevel(Smp, float3(0.5, 0.5, 0.75), 0.0);
    float4 sc = TCube.SampleLevel(Smp, float3(0.0, 1.0, 0.0), 0.0); // +Y face = index 2 -> red=3
    float4 ms2 = T2dMs.Load(int2(1, 1), 2); // sample 2 -> (3, 21, 0.5, 1)
    gPayload.a = float4(s2a.x, s3d.x, sc.x, ms2.y);
    float ca0 = TCubeArr.SampleLevel(Smp, float4(1.0, 0.0, 0.0, 0.0), 0.0);
    float ca1 = TCubeArr.SampleLevel(Smp, float4(1.0, 0.0, 0.0, 1.0), 0.0);
    gPayload.b = float4(ca0, ca1, s2a.w, s3d.w);
    // D3D12 comparison LessEqual: ref <= sampled
    float c0 = TCubeArr.SampleCmpLevelZero(CmpSmp, float4(1.0, 0.0, 0.0, 0.0), 0.2); // 0.2 <= 0.25 => 1
    float c1 = TCubeArr.SampleCmpLevelZero(CmpSmp, float4(1.0, 0.0, 0.0, 0.0), 0.5); // 0.5 <= 0.25 => 0
    float c2 = TCubeArr.SampleCmpLevelZero(CmpSmp, float4(1.0, 0.0, 0.0, 1.0), 0.5); // 0.5 <= 0.75 => 1
    gPayload.cmp_bits = (c0 > 0.5 ? 1u : 0u) | (c1 > 0.5 ? 2u : 0u) | (c2 > 0.5 ? 4u : 0u);

    uint prev = 0;
    InterlockedAdd(Rw1d[0], 10u, prev);
    InterlockedMax(Rw1d[1], 77u, prev);
    InterlockedXor(Rw1d[2], 0x1234u, prev);
    InterlockedAdd(Rw2dArr[uint3(1, 0, 1)], 20u, prev);
    InterlockedMax(Rw2dArr[uint3(0, 1, 0)], 55u, prev);
    InterlockedXor(Rw2dArr[uint3(1, 1, 1)], 0x00F0u, prev);
    InterlockedAdd(Rw3d[uint3(1, 1, 1)], 30u, prev);
    InterlockedMax(Rw3d[uint3(0, 0, 1)], 99u, prev);
    InterlockedXor(Rw3d[uint3(1, 0, 0)], 0xAA00u, prev);

    DispatchMesh(1, 1, 1, gPayload);
}
"#;

    let ms_hlsl = r#"
Texture2DArray<float4> T2dArr : register(t0);
Texture3D<float4> T3d : register(t1);
TextureCube<float4> TCube : register(t2);
TextureCubeArray<float> TCubeArr : register(t3);
Texture2DMS<float4> T2dMs : register(t4);
SamplerState Smp : register(s0);
SamplerComparisonState CmpSmp : register(s1);
RWTexture1D<uint> Rw1d : register(u0);
RWTexture2DArray<uint> Rw2dArr : register(u1);
RWTexture3D<uint> Rw3d : register(u2);
RWStructuredBuffer<uint> OutBuf : register(u3);

struct Payload {
    float4 a;
    float4 b;
    uint cmp_bits;
};

struct VertOut {
    float4 pos : SV_Position;
};

[numthreads(1, 1, 1)]
[outputtopology("triangle")]
void main(uint tid : SV_GroupIndex, in payload Payload p, out vertices VertOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    if (tid == 0) {
        verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
        verts[1].pos = float4( 3.0, -1.0, 0.0, 1.0);
        verts[2].pos = float4(-1.0,  3.0, 0.0, 1.0);
        tris[0] = uint3(0, 1, 2);

        uint prev = 0;
        InterlockedAdd(Rw1d[0], 5u, prev);
        InterlockedMax(Rw1d[1], 123u, prev);
        InterlockedXor(Rw1d[2], 0x00FFu, prev);
        InterlockedAdd(Rw2dArr[uint3(1, 0, 1)], 7u, prev);
        InterlockedMax(Rw2dArr[uint3(0, 1, 0)], 88u, prev);
        InterlockedXor(Rw2dArr[uint3(1, 1, 1)], 0x0F0Fu, prev);
        InterlockedAdd(Rw3d[uint3(1, 1, 1)], 11u, prev);
        InterlockedMax(Rw3d[uint3(0, 0, 1)], 44u, prev);
        InterlockedXor(Rw3d[uint3(1, 0, 0)], 0x0055u, prev);

        float4 ms0 = T2dMs.Load(int2(0, 0), 1); // sample 1 -> (2, 11, 0.5, 1)
        float4 s2a0 = T2dArr.SampleLevel(Smp, float3(0.5, 0.5, 0.0), 0.0);
        float4 s3d0 = T3d.SampleLevel(Smp, float3(0.5, 0.5, 0.25), 0.0);
        float4 sc0 = TCube.SampleLevel(Smp, float3(1.0, 0.0, 0.0), 0.0); // +X face = index 0 -> red=1
        float cmp0 = TCubeArr.SampleCmpLevelZero(CmpSmp, float4(-1.0, 0.0, 0.0, 1.0), 0.7);

        OutBuf[0] = asuint(p.a.x); // 5.0
        OutBuf[1] = asuint(p.a.y); // 50.0
        OutBuf[2] = asuint(p.a.z); // 3.0
        OutBuf[3] = asuint(p.a.w); // 21.0
        OutBuf[4] = asuint(p.b.x); // 0.25
        OutBuf[5] = asuint(p.b.y); // 0.75
        OutBuf[6] = p.cmp_bits;    // 0b101 = 5
        OutBuf[7] = asuint(ms0.y); // 11.0
        OutBuf[8] = asuint(s2a0.x); // 1.0
        OutBuf[9] = asuint(s3d0.x); // 10.0
        OutBuf[10] = asuint(sc0.x); // 1.0
        OutBuf[11] = asuint(cmp0);  // 1.0
    }
}
"#;

    let (as_spv, as_b) = compile_hlsl_stage(
        "entry427_tex_as",
        as_hlsl,
        "main",
        "as_6_5",
        ShaderStage::Amplification,
        AS_BINDING_OFFSET,
    );
    let (ms_spv, ms_b) = compile_hlsl_stage(
        "entry427_tex_ms",
        ms_hlsl,
        "main",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (mps_spv, mps_b) = compile_hlsl_stage(
        "entry427_tex_ps",
        MINIMAL_PS,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let asms_pso = make_gfx_pso(
        42721,
        Vec::new(),
        Some(as_spv),
        Some(ms_spv),
        Some(mps_spv),
        merge_bindings(&[&as_b, &ms_b, &mps_b]),
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    );

    let mut asms_slots = Vec::new();
    for (stage, b) in [
        (SHADER_STAGE_TASK_EXT, as_b.as_slice()),
        (SHADER_STAGE_MESH_EXT, ms_b.as_slice()),
    ] {
        asms_slots.push(tex_srv_slot(
            stage,
            find_binding(b, 1, 0),
            tex2darr_id,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            2,
        ));
        asms_slots.push(tex_srv_slot(
            stage,
            find_binding(b, 1, 1),
            tex3d_id,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            D3D12_SRV_DIMENSION_TEXTURE3D,
            1,
        ));
        asms_slots.push(tex_srv_slot(
            stage,
            find_binding(b, 1, 2),
            texcube_id,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            D3D12_SRV_DIMENSION_TEXTURECUBE,
            6,
        ));
        asms_slots.push(tex_srv_slot(
            stage,
            find_binding(b, 1, 3),
            texcubearr_id,
            DXGI_FORMAT_R32_FLOAT,
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
            12,
        ));
        asms_slots.push(tex_srv_slot(
            stage,
            find_binding(b, 1, 4),
            tex2dms_id,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            D3D12_SRV_DIMENSION_TEXTURE2DMS,
            1,
        ));
        asms_slots.push(point_sampler_slot(stage, find_binding(b, 3, 0)));
        asms_slots.push(cmp_sampler_slot(stage, find_binding(b, 3, 1)));
        asms_slots.push(storage_img_slot(
            stage,
            find_binding(b, 10, 0),
            rw1d_id,
            D3D12_UAV_DIMENSION_TEXTURE1D,
            1,
        ));
        asms_slots.push(storage_img_slot(
            stage,
            find_binding(b, 10, 1),
            rw2darr_id,
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            2,
        ));
        asms_slots.push(storage_img_slot(
            stage,
            find_binding(b, 10, 2),
            rw3d_id,
            D3D12_UAV_DIMENSION_TEXTURE3D,
            1,
        ));
    }
    asms_slots.push(storage_slot(
        SHADER_STAGE_MESH_EXT,
        find_binding(&ms_b, 4, 3),
        42761,
        64,
    ));

    let asms_res = env
        .exec
        .execute_batch(
            &[
                tex2d_spec(42760, 2, 2, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
                buf_spec(42761, 64, false, false),
                buf_spec(42762, 64, false, true),
            ],
            &[],
            &[(42762, 64)],
            &[asms_pso],
            &[],
            &[
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(42760, 0)],
                    dsv: None,
                },
                clear_rtv_zero(42760),
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 2.0, 2.0, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, 2, 2]]),
                D3d12ExecCommand::DispatchMesh {
                    pso_id: 42721,
                    bindings: asms_slots,
                    x: 1,
                    y: 1,
                    z: 1,
                },
                copy_buf_cmd(42762, 42761, 64),
            ],
            None,
        )
        .expect("entry427 as_6_5->ms_6_5 texture variants dispatch");

    let out_a = find_rb(&asms_res.readback_buffers, 42762);
    assert_eq!(
        read_f32(out_a, 0).to_bits(),
        5.0f32.to_bits(),
        "as T2dArr slice1.x"
    );
    assert_eq!(
        read_f32(out_a, 4).to_bits(),
        50.0f32.to_bits(),
        "as T3d z1.x"
    );
    assert_eq!(
        read_f32(out_a, 8).to_bits(),
        3.0f32.to_bits(),
        "as TCube +Y.x"
    );
    assert_eq!(
        read_f32(out_a, 12).to_bits(),
        21.0f32.to_bits(),
        "as T2dMs sample2.y"
    );
    assert_eq!(
        read_f32(out_a, 16).to_bits(),
        0.25f32.to_bits(),
        "as TCubeArr cube0"
    );
    assert_eq!(
        read_f32(out_a, 20).to_bits(),
        0.75f32.to_bits(),
        "as TCubeArr cube1"
    );
    assert_eq!(
        read_u32(out_a, 24),
        0b101,
        "as TCubeArr SampleCmpLevelZero bits"
    );
    assert_eq!(
        read_f32(out_a, 28).to_bits(),
        11.0f32.to_bits(),
        "ms T2dMs sample1.y"
    );
    assert_eq!(
        read_f32(out_a, 32).to_bits(),
        1.0f32.to_bits(),
        "ms T2dArr slice0.x"
    );
    assert_eq!(
        read_f32(out_a, 36).to_bits(),
        10.0f32.to_bits(),
        "ms T3d z0.x"
    );
    assert_eq!(
        read_f32(out_a, 40).to_bits(),
        1.0f32.to_bits(),
        "ms TCube +X.x"
    );
    assert_eq!(
        read_f32(out_a, 44).to_bits(),
        1.0f32.to_bits(),
        "ms TCubeArr SampleCmpLevelZero"
    );

    // 2b: DXR lib_6_5 reading/atomically updating the same texture variants & RWTextures
    let rt_hlsl = r#"
RaytracingAccelerationStructure Scene : register(t0);
Texture2DArray<float4> T2dArr : register(t1);
Texture3D<float4> T3d : register(t2);
TextureCube<float4> TCube : register(t3);
TextureCubeArray<float> TCubeArr : register(t4);
Texture2DMS<float4> T2dMs : register(t5);
SamplerState Smp : register(s0);
SamplerComparisonState CmpSmp : register(s1);
RWTexture1D<uint> Rw1d : register(u0);
RWTexture2DArray<uint> Rw2dArr : register(u1);
RWTexture3D<uint> Rw3d : register(u2);
RWStructuredBuffer<uint> RtOut : register(u3);

struct Pay {
    uint hit;
};

[shader("raygeneration")]
void RG_Tex() {
    RayDesc ray;
    ray.Origin = float3(0.0, 0.0, 0.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.01;
    ray.TMax = 100.0;
    Pay p;
    p.hit = 0;
    TraceRay(Scene, RAY_FLAG_NONE, 0xFF, 0, 1, 0, ray, p);
    RtOut[0] = p.hit;
    RtOut[1] = Rw1d[0];
    RtOut[2] = Rw1d[1];
    RtOut[3] = Rw1d[2];
    RtOut[4] = Rw2dArr[uint3(1, 0, 1)];
    RtOut[5] = Rw2dArr[uint3(0, 1, 0)];
    RtOut[6] = Rw2dArr[uint3(1, 1, 1)];
    RtOut[7] = Rw3d[uint3(1, 1, 1)];
    RtOut[8] = Rw3d[uint3(0, 0, 1)];
    RtOut[9] = Rw3d[uint3(1, 0, 0)];
}

[shader("closesthit")]
void CH_Tex(inout Pay p, in BuiltInTriangleIntersectionAttributes attr) {
    p.hit = 1;
    uint prev = 0;
    InterlockedAdd(Rw1d[0], 3u, prev);
    InterlockedMax(Rw1d[1], 200u, prev);
    InterlockedXor(Rw1d[2], 0x0100u, prev);
    InterlockedAdd(Rw2dArr[uint3(1, 0, 1)], 2u, prev);
    InterlockedMax(Rw2dArr[uint3(0, 1, 0)], 111u, prev);
    InterlockedXor(Rw2dArr[uint3(1, 1, 1)], 0x1000u, prev);
    InterlockedAdd(Rw3d[uint3(1, 1, 1)], 4u, prev);
    InterlockedMax(Rw3d[uint3(0, 0, 1)], 150u, prev);
    InterlockedXor(Rw3d[uint3(1, 0, 0)], 0x000Fu, prev);

    float4 s2a = T2dArr.SampleLevel(Smp, float3(0.5, 0.5, 1.0), 0.0);
    float4 s3d = T3d.SampleLevel(Smp, float3(0.5, 0.5, 0.75), 0.0);
    float4 sc = TCube.SampleLevel(Smp, float3(0.0, 0.0, 1.0), 0.0); // +Z face = index 4 -> red=5
    float cmp_hi = TCubeArr.SampleCmpLevelZero(CmpSmp, float4(1.0, 0.0, 0.0, 1.0), 0.8); // 0.8 <= 0.75 => 0
    float4 ms3 = T2dMs.Load(int2(0, 1), 3); // sample 3 -> (4, 31, 0.5, 1)
    RtOut[10] = asuint(s2a.y);
    RtOut[11] = asuint(s3d.y);
    RtOut[12] = asuint(sc.x);
    RtOut[13] = asuint(cmp_hi);
    RtOut[14] = asuint(ms3.y);
}

[shader("miss")]
void MS_Tex(inout Pay p) {
    p.hit = 0;
}
"#;
    let (rg_spv, rg_b) = compile_hlsl_stage(
        "entry427_rt_tex_rg",
        rt_hlsl,
        "RG_Tex",
        "lib_6_5",
        ShaderStage::RayGeneration,
        0,
    );
    let (ch_spv, ch_b) = compile_hlsl_stage(
        "entry427_rt_tex_ch",
        rt_hlsl,
        "CH_Tex",
        "lib_6_5",
        ShaderStage::ClosestHit,
        0,
    );
    let (ms_spv, ms_b) = compile_hlsl_stage(
        "entry427_rt_tex_ms",
        rt_hlsl,
        "MS_Tex",
        "lib_6_5",
        ShaderStage::Miss,
        0,
    );

    let rt_pso = D3d12ExecRtPsoSpec {
        id: 42725,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RG_Tex".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg_spv,
                bindings: rg_b.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "CH_Tex".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch_spv,
                bindings: ch_b.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "MS_Tex".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: ms_spv,
                bindings: ms_b.clone(),
            },
        ],
        hit_groups: vec![D3d12ExecRtHitGroupSpec {
            name: "HG_Tex".to_owned(),
            group_type: 0,
            closest_hit_export: Some("CH_Tex".to_owned()),
            any_hit_export: None,
            intersection_export: None,
        }],
        max_recursion_depth: 1,
    };
    let handles = env.exec.ensure_rt_pso(&rt_pso).expect("ensure_rt_pso Tex");
    let align = SbtAlignment::from_adapter_props(
        env.info.rt_shader_group_handle_size,
        env.info.rt_shader_group_handle_alignment,
        env.info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["RG_Tex"]),
        &[SbtRecord::handle_only(&handles["MS_Tex"])],
        &[SbtRecord::handle_only(&handles["HG_Tex"])],
        &[],
    )
    .expect("pack SBT Tex");

    let verts: [f32; 9] = [-2.0, -2.0, 2.0, 4.0, -2.0, 2.0, -2.0, 4.0, 2.0];
    let vert_bytes = f32s_to_bytes(&verts);
    let tri_geom = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: 42770,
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
        .query_rt_as_prebuild_info(false, &tri_geom, 0)
        .expect("BLAS prebuild");
    let tlas_info = env
        .exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("TLAS prebuild");
    let inst_bytes = make_tlas_instance(identity_xform(0.0, 0.0, 0.0), 0, 0xFF, 0, 0).to_vec();

    let all_b = merge_bindings(&[&rg_b, &ch_b, &ms_b]);
    let rt_slots = vec![
        D3d12ExecBoundSlot {
            spirv_binding: find_binding(&all_b, 11, 0).spirv_binding,
            kind: 11,
            stages: SHADER_STAGE_ALL_RT_KHR,
            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: 42772,
                offset: 0,
            },
        },
        tex_srv_slot(
            SHADER_STAGE_ALL_RT_KHR,
            find_binding(&all_b, 1, 1),
            tex2darr_id,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            2,
        ),
        tex_srv_slot(
            SHADER_STAGE_ALL_RT_KHR,
            find_binding(&all_b, 1, 2),
            tex3d_id,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            D3D12_SRV_DIMENSION_TEXTURE3D,
            1,
        ),
        tex_srv_slot(
            SHADER_STAGE_ALL_RT_KHR,
            find_binding(&all_b, 1, 3),
            texcube_id,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            D3D12_SRV_DIMENSION_TEXTURECUBE,
            6,
        ),
        tex_srv_slot(
            SHADER_STAGE_ALL_RT_KHR,
            find_binding(&all_b, 1, 4),
            texcubearr_id,
            DXGI_FORMAT_R32_FLOAT,
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
            12,
        ),
        tex_srv_slot(
            SHADER_STAGE_ALL_RT_KHR,
            find_binding(&all_b, 1, 5),
            tex2dms_id,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            D3D12_SRV_DIMENSION_TEXTURE2DMS,
            1,
        ),
        point_sampler_slot(SHADER_STAGE_ALL_RT_KHR, find_binding(&all_b, 3, 0)),
        cmp_sampler_slot(SHADER_STAGE_ALL_RT_KHR, find_binding(&all_b, 3, 1)),
        storage_img_slot(
            SHADER_STAGE_ALL_RT_KHR,
            find_binding(&all_b, 10, 0),
            rw1d_id,
            D3D12_UAV_DIMENSION_TEXTURE1D,
            1,
        ),
        storage_img_slot(
            SHADER_STAGE_ALL_RT_KHR,
            find_binding(&all_b, 10, 1),
            rw2darr_id,
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            2,
        ),
        storage_img_slot(
            SHADER_STAGE_ALL_RT_KHR,
            find_binding(&all_b, 10, 2),
            rw3d_id,
            D3D12_UAV_DIMENSION_TEXTURE3D,
            1,
        ),
        storage_slot(
            SHADER_STAGE_ALL_RT_KHR,
            find_binding(&all_b, 4, 3),
            42776,
            64,
        ),
    ];

    let rt_res = env
        .exec
        .execute_batch(
            &[
                buf_spec(42770, 256, true, false),
                buf_spec(
                    42771,
                    blas_info.result_data_max_size_bytes.max(4096),
                    false,
                    false,
                ),
                buf_spec(
                    42772,
                    tlas_info.result_data_max_size_bytes.max(4096),
                    false,
                    false,
                ),
                buf_spec(
                    42773,
                    blas_info
                        .scratch_data_size_bytes
                        .max(tlas_info.scratch_data_size_bytes)
                        .max(65536),
                    false,
                    false,
                ),
                buf_spec(42774, 256, true, false),
                buf_spec(42775, sbt_layout.total_bytes.max(256), true, false),
                buf_spec(42776, 64, false, false),
                buf_spec(42777, 64, false, true),
            ],
            &[
                (42770, &vert_bytes),
                (42774, &inst_bytes),
                (42775, &sbt_bytes),
            ],
            &[(42777, 64)],
            &[],
            &[],
            &[
                D3d12ExecCommand::BuildRaytracingAs {
                    dst_res_id: 42771,
                    dst_offset: 0,
                    scratch_res_id: 42773,
                    scratch_offset: 0,
                    inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_geom.to_vec()),
                },
                D3d12ExecCommand::BuildRaytracingAs {
                    dst_res_id: 42772,
                    dst_offset: 0,
                    scratch_res_id: 42773,
                    scratch_offset: 0,
                    inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                        instance_buf_id: 42774,
                        instance_buf_offset: 0,
                        instance_count: 1,
                        instance_blas_targets: vec![(42771, 0)],
                    },
                },
                D3d12ExecCommand::TraceRays {
                    pso_id: rt_pso.id,
                    bindings: rt_slots,
                    raygen: sbt_layout.raygen.to_dispatch_region(42775),
                    miss: sbt_layout.miss.to_dispatch_region(42775),
                    hit_group: sbt_layout.hit_group.to_dispatch_region(42775),
                    callable: sbt_layout.callable.to_dispatch_region(42775),
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                copy_buf_cmd(42777, 42776, 64),
            ],
            None,
        )
        .expect("entry427 lib_6_5 texture variants TraceRays");

    let out_rt = find_rb(&rt_res.readback_buffers, 42777);
    assert_eq!(read_u32(out_rt, 0), 1, "DXR hit flag");
    assert_eq!(read_u32(out_rt, 4), 10 + 5 + 3, "Rw1d[0] Add chain");
    assert_eq!(read_u32(out_rt, 8), 200, "Rw1d[1] Max chain");
    assert_eq!(
        read_u32(out_rt, 12),
        0x1234 ^ 0x00FF ^ 0x0100,
        "Rw1d[2] Xor chain"
    );
    assert_eq!(read_u32(out_rt, 16), 20 + 7 + 2, "Rw2dArr Add chain");
    assert_eq!(read_u32(out_rt, 20), 111, "Rw2dArr Max chain");
    assert_eq!(
        read_u32(out_rt, 24),
        0x00F0 ^ 0x0F0F ^ 0x1000,
        "Rw2dArr Xor chain"
    );
    assert_eq!(read_u32(out_rt, 28), 30 + 11 + 4, "Rw3d Add chain");
    assert_eq!(read_u32(out_rt, 32), 150, "Rw3d Max chain");
    assert_eq!(
        read_u32(out_rt, 36),
        0xAA00 ^ 0x0055 ^ 0x000F,
        "Rw3d Xor chain"
    );
    assert_eq!(
        read_f32(out_rt, 40).to_bits(),
        6.0f32.to_bits(),
        "rt T2dArr slice1.y"
    );
    assert_eq!(
        read_f32(out_rt, 44).to_bits(),
        60.0f32.to_bits(),
        "rt T3d z1.y"
    );
    assert_eq!(
        read_f32(out_rt, 48).to_bits(),
        5.0f32.to_bits(),
        "rt TCube +Z.x"
    );
    assert_eq!(
        read_f32(out_rt, 52).to_bits(),
        0.0f32.to_bits(),
        "rt TCubeArr SampleCmpLevelZero miss"
    );
    assert_eq!(
        read_f32(out_rt, 56).to_bits(),
        31.0f32.to_bits(),
        "rt T2dMs sample3.y"
    );
}

// ============================================================================
// Test 3: DXR Dynamic BLAS Refit (ALLOW_UPDATE/PERFORM_UPDATE) & TLAS Transform/Mask
// ============================================================================

#[test]
fn entry427_dxr_blas_refit_and_tlas_transform_mask_update_live_gpu_e2e() {
    let _gpu = gpu_test_lock();
    let Some(mut env) = try_create_executor("dxr_refit") else {
        return;
    };
    if !env.info.capabilities.ray_tracing_pipeline {
        eprintln!("[entry427 skip] Test 3 requires ray_tracing_pipeline");
        return;
    }

    // Pure flag mapping unit check.
    let (vk_allow, vk_build_mode) = d3d12_rt_as_build_flags_to_vk(
        D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE | D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
    );
    assert_eq!(vk_allow, 0x01 | 0x04);
    assert_eq!(vk_build_mode, 0);
    let (_, vk_upd_mode) = d3d12_rt_as_build_flags_to_vk(
        D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE | D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE,
    );
    assert_eq!(vk_upd_mode, 1);

    let rt_hlsl = r#"
RaytracingAccelerationStructure Scene : register(t0);
RWStructuredBuffer<uint> OutBuf : register(u0);

struct Pay {
    uint hit;
    uint inst_id;
    float3 pos;
};

[shader("raygeneration")]
void RG_Refit() {
    uint idx = DispatchRaysIndex().x;
    RayDesc ray;
    // Ray 0 aims at x=-1.0 (instance 0), Ray 1 aims at x=+3.0 (instance 1).
    ray.Origin = float3(idx == 0 ? -1.0 : 3.0, 0.0, 0.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.01;
    ray.TMax = 100.0;
    Pay p;
    p.hit = 0;
    p.inst_id = 999;
    p.pos = float3(0.0, 0.0, 0.0);
    TraceRay(Scene, RAY_FLAG_NONE, 0xFF, 0, 1, 0, ray, p);
    uint base = idx * 8;
    OutBuf[base + 0] = p.hit;
    OutBuf[base + 1] = p.inst_id;
    OutBuf[base + 2] = asuint(p.pos.x);
    OutBuf[base + 3] = asuint(p.pos.y);
    OutBuf[base + 4] = asuint(p.pos.z);
}

[shader("closesthit")]
void CH_Refit(inout Pay p, in BuiltInTriangleIntersectionAttributes attr) {
    p.hit = 1;
    p.inst_id = InstanceID();
    p.pos = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
}

[shader("miss")]
void MS_Refit(inout Pay p) {
    p.hit = 0;
    p.inst_id = 0xFFFFu;
    p.pos = float3(-1.0, -1.0, -1.0);
}
"#;

    let (rg_spv, rg_b) = compile_hlsl_stage(
        "entry427_refit_rg",
        rt_hlsl,
        "RG_Refit",
        "lib_6_5",
        ShaderStage::RayGeneration,
        0,
    );
    let (ch_spv, ch_b) = compile_hlsl_stage(
        "entry427_refit_ch",
        rt_hlsl,
        "CH_Refit",
        "lib_6_5",
        ShaderStage::ClosestHit,
        0,
    );
    let (ms_spv, ms_b) = compile_hlsl_stage(
        "entry427_refit_ms",
        rt_hlsl,
        "MS_Refit",
        "lib_6_5",
        ShaderStage::Miss,
        0,
    );

    let rt_pso = D3d12ExecRtPsoSpec {
        id: 42780,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RG_Refit".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg_spv,
                bindings: rg_b.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "CH_Refit".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch_spv,
                bindings: ch_b.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "MS_Refit".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: ms_spv,
                bindings: ms_b.clone(),
            },
        ],
        hit_groups: vec![D3d12ExecRtHitGroupSpec {
            name: "HG_Refit".to_owned(),
            group_type: 0,
            closest_hit_export: Some("CH_Refit".to_owned()),
            any_hit_export: None,
            intersection_export: None,
        }],
        max_recursion_depth: 1,
    };
    let handles = env
        .exec
        .ensure_rt_pso(&rt_pso)
        .expect("ensure_rt_pso Refit");
    let align = SbtAlignment::from_adapter_props(
        env.info.rt_shader_group_handle_size,
        env.info.rt_shader_group_handle_alignment,
        env.info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["RG_Refit"]),
        &[SbtRecord::handle_only(&handles["MS_Refit"])],
        &[SbtRecord::handle_only(&handles["HG_Refit"])],
        &[],
    )
    .expect("pack SBT Refit");

    // Local-space triangle covering x in [-1.5, 1.5], y in [-1.5, 1.5] at z = 2.0.
    let verts_v0 = f32s_to_bytes(&[-1.5, -1.5, 2.0, 1.5, -1.5, 2.0, 0.0, 2.5, 2.0]);
    // Updated vertex positions shifted to z = 4.5.
    let verts_v1 = f32s_to_bytes(&[-1.5, -1.5, 4.5, 1.5, -1.5, 4.5, 0.0, 2.5, 4.5]);
    assert_eq!(verts_v0.len(), 36);

    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: 42781,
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
    let geom_spec = [D3d12ExecRtGeomSpec::Triangles(tri_spec[0].clone())];
    let allow_flags =
        D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE | D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE;
    let update_flags = allow_flags | D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE;

    let blas_info = env
        .exec
        .query_rt_as_prebuild_info_geoms_with_flags(false, &geom_spec, 0, allow_flags)
        .expect("BLAS prebuild ALLOW_UPDATE");
    let tlas_info = env
        .exec
        .query_rt_as_prebuild_info_geoms_with_flags(true, &[], 2, allow_flags)
        .expect("TLAS prebuild ALLOW_UPDATE");
    let scratch_bytes = blas_info
        .scratch_data_size_bytes
        .max(blas_info.update_scratch_data_size_bytes)
        .max(tlas_info.scratch_data_size_bytes)
        .max(tlas_info.update_scratch_data_size_bytes)
        .max(65536);

    let mut inst_v0 = Vec::with_capacity(128);
    inst_v0.extend_from_slice(&make_tlas_instance(
        identity_xform(-1.0, 0.0, 0.0),
        7,
        0x01,
        0,
        0,
    ));
    inst_v0.extend_from_slice(&make_tlas_instance(
        identity_xform(3.0, 0.0, 1.0),
        42,
        0x02,
        0,
        0,
    ));

    let all_b = merge_bindings(&[&rg_b, &ch_b, &ms_b]);
    let make_slots = || {
        vec![
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(&all_b, 11, 0).spirv_binding,
                kind: 11,
                stages: SHADER_STAGE_ALL_RT_KHR,
                payload: D3d12ExecResolvedBinding::AccelerationStructure {
                    resource_id: 42783,
                    offset: 0,
                },
            },
            storage_slot(
                SHADER_STAGE_ALL_RT_KHR,
                find_binding(&all_b, 4, 0),
                42787,
                64,
            ),
        ]
    };

    let res_spec = vec![
        buf_spec(42781, 256, true, false),
        buf_spec(
            42782,
            blas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        buf_spec(
            42783,
            tlas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        buf_spec(42784, scratch_bytes, false, false),
        buf_spec(42785, 256, true, false),
        buf_spec(42786, sbt_layout.total_bytes.max(256), true, false),
        buf_spec(42787, 64, false, false),
        buf_spec(42788, 64, false, true),
        buf_spec(42789, 256, true, false), // staging buffer for GPU-side vertex update
    ];

    // Step 1: Initial ALLOW_UPDATE build + TraceRays
    let res1 = env
        .exec
        .execute_batch(
            &res_spec,
            &[
                (42781, &verts_v0),
                (42785, &inst_v0),
                (42786, &sbt_bytes),
                (42789, &verts_v1),
            ],
            &[(42788, 64)],
            &[],
            &[],
            &[
                D3d12ExecCommand::BuildRaytracingAsEx {
                    dst_res_id: 42782,
                    dst_offset: 0,
                    scratch_res_id: 42784,
                    scratch_offset: 0,
                    src_res_id: None,
                    src_offset: 0,
                    build_flags: allow_flags,
                    inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
                },
                D3d12ExecCommand::BuildRaytracingAsEx {
                    dst_res_id: 42783,
                    dst_offset: 0,
                    scratch_res_id: 42784,
                    scratch_offset: 0,
                    src_res_id: None,
                    src_offset: 0,
                    build_flags: allow_flags,
                    inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                        instance_buf_id: 42785,
                        instance_buf_offset: 0,
                        instance_count: 2,
                        instance_blas_targets: vec![(42782, 0), (42782, 0)],
                    },
                },
                D3d12ExecCommand::TraceRays {
                    pso_id: rt_pso.id,
                    bindings: make_slots(),
                    raygen: sbt_layout.raygen.to_dispatch_region(42786),
                    miss: sbt_layout.miss.to_dispatch_region(42786),
                    hit_group: sbt_layout.hit_group.to_dispatch_region(42786),
                    callable: sbt_layout.callable.to_dispatch_region(42786),
                    width: 2,
                    height: 1,
                    depth: 1,
                },
                copy_buf_cmd(42788, 42787, 64),
            ],
            None,
        )
        .expect("entry427 initial ALLOW_UPDATE build + TraceRays");

    let rb1 = find_rb(&res1.readback_buffers, 42788);
    assert_eq!(read_u32(rb1, 0), 1, "initial ray 0 must hit");
    assert_eq!(read_u32(rb1, 4), 7, "initial ray 0 InstanceID");
    assert_eq!(read_f32(rb1, 16), 2.0, "initial ray 0 hit z");
    assert_eq!(read_u32(rb1, 32), 1, "initial ray 1 must hit");
    assert_eq!(read_u32(rb1, 36), 42, "initial ray 1 InstanceID");
    assert_eq!(read_f32(rb1, 48), 3.0, "initial ray 1 hit z (2.0 + 1.0)");

    // Step 2: GPU-side CopyBufferRegion vertex update -> in-place BLAS PERFORM_UPDATE refit
    //         + TLAS transform shift (+1.5 in z for inst 0) and visibility mask=0 for inst 1!
    let mut inst_v1 = Vec::with_capacity(128);
    inst_v1.extend_from_slice(&make_tlas_instance(
        identity_xform(-1.0, 0.0, 1.5),
        7,
        0x01,
        0,
        0,
    ));
    inst_v1.extend_from_slice(&make_tlas_instance(
        identity_xform(3.0, 0.0, 1.0),
        42,
        0x00,
        0,
        0,
    ));

    let res2 = env
        .exec
        .execute_batch(
            &[],
            &[(42785, &inst_v1)],
            &[(42788, 64)],
            &[],
            &[],
            &[
                copy_buf_off(42781, 0, 42789, 0, verts_v1.len() as u64),
                D3d12ExecCommand::BuildRaytracingAsEx {
                    dst_res_id: 42782,
                    dst_offset: 0,
                    scratch_res_id: 42784,
                    scratch_offset: 0,
                    src_res_id: Some(42782),
                    src_offset: 0,
                    build_flags: update_flags,
                    inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
                },
                D3d12ExecCommand::BuildRaytracingAsEx {
                    dst_res_id: 42783,
                    dst_offset: 0,
                    scratch_res_id: 42784,
                    scratch_offset: 0,
                    src_res_id: Some(42783),
                    src_offset: 0,
                    build_flags: update_flags,
                    inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                        instance_buf_id: 42785,
                        instance_buf_offset: 0,
                        instance_count: 2,
                        instance_blas_targets: vec![(42782, 0), (42782, 0)],
                    },
                },
                D3d12ExecCommand::TraceRays {
                    pso_id: rt_pso.id,
                    bindings: make_slots(),
                    raygen: sbt_layout.raygen.to_dispatch_region(42786),
                    miss: sbt_layout.miss.to_dispatch_region(42786),
                    hit_group: sbt_layout.hit_group.to_dispatch_region(42786),
                    callable: sbt_layout.callable.to_dispatch_region(42786),
                    width: 2,
                    height: 1,
                    depth: 1,
                },
                copy_buf_cmd(42788, 42787, 64),
            ],
            None,
        )
        .expect("entry427 BLAS refit + TLAS update + TraceRays");

    let rb2 = find_rb(&res2.readback_buffers, 42788);
    assert_eq!(read_u32(rb2, 0), 1, "refit ray 0 must still hit");
    assert_eq!(read_u32(rb2, 4), 7, "refit ray 0 InstanceID");
    assert_eq!(
        read_f32(rb2, 16),
        6.0,
        "refit ray 0 hit z must equal refit vertex z (4.5) + TLAS tz (1.5)"
    );
    assert_eq!(read_u32(rb2, 32), 0, "masked-out inst 1 must miss");
    assert_eq!(read_u32(rb2, 36), 0xFFFF, "masked-out inst 1 miss sentinel");

    // Step 3: Verify PERFORM_UPDATE rejects a static AS built without ALLOW_UPDATE.
    let err = env.exec.execute_batch(
        &[buf_spec(
            42790,
            blas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        )],
        &[],
        &[],
        &[],
        &[],
        &[
            D3d12ExecCommand::BuildRaytracingAs {
                dst_res_id: 42790,
                dst_offset: 0,
                scratch_res_id: 42784,
                scratch_offset: 0,
                inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
            },
            D3d12ExecCommand::BuildRaytracingAsEx {
                dst_res_id: 42790,
                dst_offset: 0,
                scratch_res_id: 42784,
                scratch_offset: 0,
                src_res_id: Some(42790),
                src_offset: 0,
                build_flags: D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE,
                inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
            },
        ],
        None,
    );
    assert!(
        err.is_err(),
        "PERFORM_UPDATE on non-ALLOW_UPDATE AS must return Err"
    );
}

// ============================================================================
// Test 4: ClearUnorderedAccessViewUint / Float & CopyBufferRegion Offset Stress
// ============================================================================

#[test]
fn entry427_clear_uav_and_copy_buffer_region_offset_stress_live_gpu_e2e() {
    let _gpu = gpu_test_lock();
    let Some(mut env) = try_create_executor("clear_uav_copy_buf") else {
        return;
    };

    let cs_hlsl = r#"
RWTexture2D<uint4> Tex2dU : register(u0);
RWTexture2D<float4> Tex2dF : register(u1);
RWTexture2DArray<uint4> Tex2dArrU : register(u2);
RWTexture2DArray<float4> Tex2dArrF : register(u3);
RWTexture3D<uint4> Tex3dU : register(u4);
RWTexture3D<float4> Tex3dF : register(u5);
RWStructuredBuffer<uint4> OutU : register(u6);

[numthreads(1, 1, 1)]
void main() {
    // Tex2dU: (0,0) full clear, (2,1) sub-box clear
    OutU[0] = Tex2dU.Load(int2(0, 0));
    OutU[1] = Tex2dU.Load(int2(2, 1));
    // Tex2dF: (0,0) full clear, (1,2) sub-box clear
    OutU[2] = asuint(Tex2dF.Load(int2(0, 0)));
    OutU[3] = asuint(Tex2dF.Load(int2(1, 2)));
    // Tex2dArrU: slice 0 full, slice 1 outside, slice 1 sub-box
    OutU[4] = Tex2dArrU.Load(int3(0, 0, 0));
    OutU[5] = Tex2dArrU.Load(int3(0, 0, 1));
    OutU[6] = Tex2dArrU.Load(int3(2, 2, 1));
    // Tex2dArrF: slice 0 full, slice 1 full
    OutU[7] = asuint(Tex2dArrF.Load(int3(1, 1, 0)));
    OutU[8] = asuint(Tex2dArrF.Load(int3(2, 1, 1)));
    // Tex3dU: z0 full, z1 outside, z1 sub-box
    OutU[9] = Tex3dU.Load(int3(0, 0, 0));
    OutU[10] = Tex3dU.Load(int3(0, 0, 1));
    OutU[11] = Tex3dU.Load(int3(2, 2, 1));
    // Tex3dF: z0 full, z2 sub-box
    OutU[12] = asuint(Tex3dF.Load(int3(0, 0, 0)));
    OutU[13] = asuint(Tex3dF.Load(int3(1, 1, 2)));
}
"#;
    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry427_clear_verify_cs",
        cs_hlsl,
        "main",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let cs_pso = D3d12ExecComputePsoSpec {
        id: 42795,
        cs_spirv: cs_spv,
        bindings: cs_b.clone(),
    };

    let rwbuf_u_id = 42800u64;
    let rwbuf_f_id = 42801u64;
    let rwbuf_u_rb = 42802u64;
    let rwbuf_f_rb = 42803u64;

    let t2d_u = 42810u64;
    let t2d_f = 42811u64;
    let t2da_u = 42812u64;
    let t2da_f = 42813u64;
    let t3d_u = 42814u64;
    let t3d_f = 42815u64;
    let tex_out = 42816u64;
    let tex_out_rb = 42817u64;

    // BufferRegion chain & overlap stress buffers
    let ch_src = 42820u64;
    let ch_m1 = 42821u64;
    let ch_m2 = 42822u64;
    let ch_dst = 42823u64;
    let ch_rb = 42824u64;
    let ov_buf = 42825u64;
    let ov_rb = 42826u64;

    let u_uniform = 0xDEAD_BEEFu32;
    let u_vec4: [u32; 4] = [0xDEAD_BEEF, 0x7F80_0001, 0x0123_4567, 0x8000_0000];
    let f_vec4_f32: [f32; 4] = [-3.25, 0.125, 1024.5, f32::from_bits(0x8000_0000)];
    let f_vec4: [u32; 4] = f_vec4_f32.map(f32::to_bits);
    let u_sub: [u32; 4] = [0xCAFE_BABE, 0x1122_3344, 0x5566_7788, 0x99AA_BBCC];
    let f_sub: [u32; 4] = [-0.75f32, 42.25f32, -128.125f32, 0.5f32].map(f32::to_bits);
    let f_slice1: [u32; 4] = [7.5f32, -9.25f32, 0.0625f32, 2.0f32].map(f32::to_bits);

    let mut ch_src_data = vec![0xA5u8; 512];
    let payload: Vec<u8> = (0u8..96u8)
        .map(|i| i.wrapping_mul(3).wrapping_add(11))
        .collect();
    ch_src_data[28..28 + 96].copy_from_slice(&payload);
    let guard_fill = [0x5Au8; 4];

    let mut ov_init = vec![0u8; 256];
    for (i, b) in ov_init.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(7).wrapping_add(3);
    }
    // Expected after forward overlap (offset 20 -> 36, len 48) then backward overlap (offset 120 -> 108, len 40)
    let mut ov_expected = ov_init.clone();
    ov_expected.copy_within(20..20 + 48, 36);
    ov_expected.copy_within(120..120 + 40, 108);

    let out_bytes = 14u64 * 16;
    let res = env
        .exec
        .execute_batch(
            &[
                buf_spec(rwbuf_u_id, 256, false, false),
                buf_spec(rwbuf_f_id, 256, false, false),
                buf_spec(rwbuf_u_rb, 256, false, true),
                buf_spec(rwbuf_f_rb, 256, false, true),
                tex_spec(
                    t2d_u,
                    3,
                    4,
                    4,
                    1,
                    1,
                    1,
                    DXGI_FORMAT_R32G32B32A32_UINT,
                    false,
                    false,
                ),
                tex_spec(
                    t2d_f,
                    3,
                    4,
                    4,
                    1,
                    1,
                    1,
                    DXGI_FORMAT_R32G32B32A32_FLOAT,
                    false,
                    false,
                ),
                tex_spec(
                    t2da_u,
                    3,
                    4,
                    4,
                    2,
                    1,
                    1,
                    DXGI_FORMAT_R32G32B32A32_UINT,
                    false,
                    false,
                ),
                tex_spec(
                    t2da_f,
                    3,
                    4,
                    4,
                    2,
                    1,
                    1,
                    DXGI_FORMAT_R32G32B32A32_FLOAT,
                    false,
                    false,
                ),
                tex_spec(
                    t3d_u,
                    4,
                    4,
                    4,
                    4,
                    1,
                    1,
                    DXGI_FORMAT_R32G32B32A32_UINT,
                    false,
                    false,
                ),
                tex_spec(
                    t3d_f,
                    4,
                    4,
                    4,
                    4,
                    1,
                    1,
                    DXGI_FORMAT_R32G32B32A32_FLOAT,
                    false,
                    false,
                ),
                buf_spec(tex_out, out_bytes, false, false),
                buf_spec(tex_out_rb, out_bytes, false, true),
                buf_spec(ch_src, 512, true, false),
                buf_spec(ch_m1, 512, false, false),
                buf_spec(ch_m2, 512, false, false),
                buf_spec(ch_dst, 512, false, false),
                buf_spec(ch_rb, 512, false, true),
                buf_spec(ov_buf, 256, true, false),
                buf_spec(ov_rb, 256, false, true),
            ],
            &[(ch_src, &ch_src_data), (ov_buf, &ov_init)],
            &[
                (rwbuf_u_rb, 256),
                (rwbuf_f_rb, 256),
                (tex_out_rb, out_bytes as usize),
                (ch_rb, 512),
                (ov_rb, 256),
            ],
            &[],
            &[cs_pso],
            &[
                // RWBuffer Uint: uniform half + distinct uint4 half
                D3d12ExecCommand::FillBuffer {
                    dst_id: rwbuf_u_id,
                    dst_offset: 0,
                    num_bytes: 128,
                    pattern: u_uniform.to_le_bytes().to_vec(),
                },
                D3d12ExecCommand::FillBuffer {
                    dst_id: rwbuf_u_id,
                    dst_offset: 128,
                    num_bytes: 128,
                    pattern: u32s_to_bytes(&u_vec4),
                },
                // RWBuffer Float: distinct float4 with negative, fractional, and -0.0
                D3d12ExecCommand::FillBuffer {
                    dst_id: rwbuf_f_id,
                    dst_offset: 0,
                    num_bytes: 256,
                    pattern: u32s_to_bytes(&f_vec4),
                },
                copy_buf_cmd(rwbuf_u_rb, rwbuf_u_id, 256),
                copy_buf_cmd(rwbuf_f_rb, rwbuf_f_id, 256),
                // RWTexture2D Uint & Float: full + sub-box
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id: t2d_u,
                    mip_slice: 0,
                    array_slice: 0,
                    color_bits: u_vec4,
                    dst_box: None,
                },
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id: t2d_u,
                    mip_slice: 0,
                    array_slice: 0,
                    color_bits: u_sub,
                    dst_box: Some([2, 1, 0, 2, 2, 1]),
                },
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id: t2d_f,
                    mip_slice: 0,
                    array_slice: 0,
                    color_bits: f_vec4,
                    dst_box: None,
                },
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id: t2d_f,
                    mip_slice: 0,
                    array_slice: 0,
                    color_bits: f_sub,
                    dst_box: Some([1, 2, 0, 2, 2, 1]),
                },
                // RWTexture2DArray Uint & Float
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id: t2da_u,
                    mip_slice: 0,
                    array_slice: 0,
                    color_bits: u_vec4,
                    dst_box: None,
                },
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id: t2da_u,
                    mip_slice: 0,
                    array_slice: 1,
                    color_bits: [u_uniform; 4],
                    dst_box: None,
                },
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id: t2da_u,
                    mip_slice: 0,
                    array_slice: 1,
                    color_bits: u_sub,
                    dst_box: Some([2, 2, 0, 2, 2, 1]),
                },
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id: t2da_f,
                    mip_slice: 0,
                    array_slice: 0,
                    color_bits: f_vec4,
                    dst_box: None,
                },
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id: t2da_f,
                    mip_slice: 0,
                    array_slice: 1,
                    color_bits: f_slice1,
                    dst_box: None,
                },
                // RWTexture3D Uint & Float: full + sub-box
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id: t3d_u,
                    mip_slice: 0,
                    array_slice: 0,
                    color_bits: u_vec4,
                    dst_box: None,
                },
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id: t3d_u,
                    mip_slice: 0,
                    array_slice: 0,
                    color_bits: u_sub,
                    dst_box: Some([2, 2, 1, 2, 2, 2]),
                },
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id: t3d_f,
                    mip_slice: 0,
                    array_slice: 0,
                    color_bits: f_vec4,
                    dst_box: None,
                },
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id: t3d_f,
                    mip_slice: 0,
                    array_slice: 0,
                    color_bits: f_sub,
                    dst_box: Some([1, 1, 2, 2, 2, 2]),
                },
                D3d12ExecCommand::Dispatch {
                    pso_id: 42795,
                    bindings: vec![
                        storage_img_slot(
                            SHADER_STAGE_COMPUTE_BIT,
                            find_binding(&cs_b, 10, 0),
                            t2d_u,
                            D3D12_UAV_DIMENSION_TEXTURE2D,
                            1,
                        ),
                        storage_img_slot(
                            SHADER_STAGE_COMPUTE_BIT,
                            find_binding(&cs_b, 10, 1),
                            t2d_f,
                            D3D12_UAV_DIMENSION_TEXTURE2D,
                            1,
                        ),
                        storage_img_slot(
                            SHADER_STAGE_COMPUTE_BIT,
                            find_binding(&cs_b, 10, 2),
                            t2da_u,
                            D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                            2,
                        ),
                        storage_img_slot(
                            SHADER_STAGE_COMPUTE_BIT,
                            find_binding(&cs_b, 10, 3),
                            t2da_f,
                            D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                            2,
                        ),
                        storage_img_slot(
                            SHADER_STAGE_COMPUTE_BIT,
                            find_binding(&cs_b, 10, 4),
                            t3d_u,
                            D3D12_UAV_DIMENSION_TEXTURE3D,
                            1,
                        ),
                        storage_img_slot(
                            SHADER_STAGE_COMPUTE_BIT,
                            find_binding(&cs_b, 10, 5),
                            t3d_f,
                            D3D12_UAV_DIMENSION_TEXTURE3D,
                            1,
                        ),
                        storage_slot(
                            SHADER_STAGE_COMPUTE_BIT,
                            find_binding(&cs_b, 4, 6),
                            tex_out,
                            out_bytes,
                        ),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                copy_buf_cmd(tex_out_rb, tex_out, out_bytes),
                // Chained non-zero-offset CopyBufferRegion: guard fill + 3-hop chain
                D3d12ExecCommand::FillBuffer {
                    dst_id: ch_dst,
                    dst_offset: 0,
                    num_bytes: 512,
                    pattern: guard_fill.to_vec(),
                },
                copy_buf_off(ch_m1, 76, ch_src, 28, 96),
                copy_buf_off(ch_m2, 164, ch_m1, 76, 96),
                copy_buf_off(ch_dst, 212, ch_m2, 164, 96),
                copy_buf_cmd(ch_rb, ch_dst, 512),
                // Same-buffer overlapping forward + backward CopyBufferRegion
                copy_buf_off(ov_buf, 36, ov_buf, 20, 48),
                copy_buf_off(ov_buf, 108, ov_buf, 120, 40),
                copy_buf_cmd(ov_rb, ov_buf, 256),
            ],
            None,
        )
        .expect("entry427 Test 4 clear UAV and CopyBufferRegion stress");

    // Verify RWBuffer Uint
    let rbu = find_rb(&res.readback_buffers, rwbuf_u_rb);
    for i in 0..32usize {
        assert_eq!(read_u32(rbu, i * 4), u_uniform, "rwbuf_u uniform word {i}");
    }
    for i in 0..32usize {
        assert_eq!(
            read_u32(rbu, 128 + i * 4),
            u_vec4[i % 4],
            "rwbuf_u vec4 word {i}"
        );
    }

    // Verify RWBuffer Float
    let rbf = find_rb(&res.readback_buffers, rwbuf_f_rb);
    for i in 0..64usize {
        assert_eq!(read_u32(rbf, i * 4), f_vec4[i % 4], "rwbuf_f vec4 word {i}");
    }

    // Verify RWTexture2D / RWTexture2DArray / RWTexture3D reads
    let tx = find_rb(&res.readback_buffers, tex_out_rb);
    let read_u4 = |slot: usize| -> [u32; 4] {
        [
            read_u32(tx, slot * 16),
            read_u32(tx, slot * 16 + 4),
            read_u32(tx, slot * 16 + 8),
            read_u32(tx, slot * 16 + 12),
        ]
    };
    assert_eq!(read_u4(0), u_vec4, "Tex2dU full");
    assert_eq!(read_u4(1), u_sub, "Tex2dU sub-box");
    assert_eq!(read_u4(2), f_vec4, "Tex2dF full");
    assert_eq!(read_u4(3), f_sub, "Tex2dF sub-box");
    assert_eq!(read_u4(4), u_vec4, "Tex2dArrU slice0 full");
    assert_eq!(read_u4(5), [u_uniform; 4], "Tex2dArrU slice1 outside");
    assert_eq!(read_u4(6), u_sub, "Tex2dArrU slice1 sub-box");
    assert_eq!(read_u4(7), f_vec4, "Tex2dArrF slice0 full");
    assert_eq!(read_u4(8), f_slice1, "Tex2dArrF slice1 full");
    assert_eq!(read_u4(9), u_vec4, "Tex3dU z0 outside");
    assert_eq!(read_u4(10), u_vec4, "Tex3dU z1 outside");
    assert_eq!(read_u4(11), u_sub, "Tex3dU z1 sub-box");
    assert_eq!(read_u4(12), f_vec4, "Tex3dF z0 outside");
    assert_eq!(read_u4(13), f_sub, "Tex3dF z2 sub-box");

    // Verify chained non-zero-offset CopyBufferRegion + guard bytes
    let ch = find_rb(&res.readback_buffers, ch_rb);
    assert_eq!(
        &ch[212..212 + 96],
        payload.as_slice(),
        "chained non-zero CopyBufferRegion payload"
    );
    assert!(
        ch[..212].iter().all(|&b| b == 0x5A),
        "leading guard bytes modified"
    );
    assert!(
        ch[212 + 96..].iter().all(|&b| b == 0x5A),
        "trailing guard bytes modified"
    );

    // Verify overlapping same-buffer forward & backward CopyBufferRegion
    let ov = find_rb(&res.readback_buffers, ov_rb);
    assert_eq!(
        ov,
        ov_expected.as_slice(),
        "same-buffer overlapping CopyBufferRegion"
    );
}
