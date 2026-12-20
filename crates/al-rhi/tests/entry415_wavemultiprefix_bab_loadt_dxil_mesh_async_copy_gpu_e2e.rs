//! Entry #415: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for:
//! 1. SM 6.6 `WaveMultiPrefix*` (all 6 intrinsics: Sum, Product, CountBits,
//!    BitAnd, BitOr, BitXor) with partitioned masks across `cs_6_6`, `ps_6_6`,
//!    `ms_6_5`, and DXR `lib_6_5`, including 64-bit `uint64_t`, `int64_t`, and
//!    `double` via `ByteAddressBuffer.Load<double>`.
//! 2. Templated `ByteAddressBuffer.Load<T>` and `RWByteAddressBuffer.Load<T>` /
//!    `Store<T>` for nested user structs, `float4x4`, `uint64_t`, `float2`,
//!    `uint3`, and mixed-type payloads across `cs_6_5`, `vs_6_5 -> ps_6_5`,
//!    `ms_6_5`, and DXR `lib_6_5`.
//! 3. Minimal binary LLVM bitcode DXIL `ms_6_5` and `as_6_5 -> ms_6_5`
//!    containers lowered via `al_shader::dxil::compile_dxil_to_spirv` and
//!    executed live with a real `ps_6_5` pixel shader.
//! 4. Multi-queue async stress (16 interleaved rounds): Copy queue uploads 2D
//!    texture mip 0 via `CopyBufferToTexture` (D3D12 `CopyTextureRegion`),
//!    signals timeline fence to Compute queue (transforms mip 0 into mip 1),
//!    signals Direct queue (samples mip 1 and renders to RT), and signals Copy
//!    queue for readback via `CopyTextureToBuffer`.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs, D3d12ExecRtHitGroupSpec,
    D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::dxil::{compile_dxil_to_spirv, BitcodeWriter};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage, WaveTarget,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_ALL_GRAPHICS: u32 = 0x1F;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry415_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_mesh: bool,
    supports_task: bool,
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry415 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_task = vk_dev.supports_task_shader();
    eprintln!(
        "[entry415] {label}: adapter=`{}` vendor=0x{:04x} mesh={} task={} rt_pipe={}",
        info.device_name,
        info.vendor_id,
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

fn tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn aligned_pitch(width: u32, bpp: u32) -> u32 {
    let raw = width * bpp;
    raw.div_ceil(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
}

fn read_u32(buf: &[u8], byte_off: usize) -> u32 {
    u32::from_le_bytes(buf[byte_off..byte_off + 4].try_into().unwrap())
}

fn read_u64(buf: &[u8], byte_off: usize) -> u64 {
    u64::from_le_bytes(buf[byte_off..byte_off + 8].try_into().unwrap())
}

fn read_f32(buf: &[u8], byte_off: usize) -> f32 {
    f32::from_bits(read_u32(buf, byte_off))
}

fn read_f64(buf: &[u8], byte_off: usize) -> f64 {
    f64::from_bits(read_u64(buf, byte_off))
}

fn read_rgba8(buf: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn read_rgba32f(buf: &[u8], pitch: usize, x: u32, y: u32) -> [f32; 4] {
    let off = y as usize * pitch + x as usize * 16;
    [
        read_f32(buf, off),
        read_f32(buf, off + 4),
        read_f32(buf, off + 8),
        read_f32(buf, off + 12),
    ]
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = rtv_format;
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
        src_blend: [1; 8],
        dst_blend: [0; 8],
        blend_op: [1; 8],
        src_blend_alpha: [1; 8],
        dst_blend_alpha: [0; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0x0F; 8],
        num_rts: 1,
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
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut pso = make_gfx_pso(id, Vec::new(), ps_spirv, bindings, rtv_format);
    pso.as_spirv = as_spirv;
    pso.ms_spirv = Some(ms_spirv);
    pso
}

struct RtTriCtx {
    vb_bytes: Vec<u8>,
    inst_bytes: [u8; 64],
    tri_spec: Vec<D3d12ExecRtTriangleGeomSpec>,
    blas_size: u64,
    tlas_size: u64,
    scratch_size: u64,
}

fn build_rt_tri_ctx(exec: &D3d12VkExecutor, vb_id: u64) -> RtTriCtx {
    let vb_bytes = f32s_to_bytes(&[-1.0, -1.0, 1.0, 3.0, -1.0, 1.0, -1.0, 3.0, 1.0]);
    let tri_spec = vec![D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: vb_id,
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
    let blas_info = exec
        .query_rt_as_prebuild_info(false, &tri_spec, 0)
        .expect("BLAS prebuild");
    let tlas_info = exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("TLAS prebuild");
    let mut inst_bytes = [0u8; 64];
    inst_bytes[0..4].copy_from_slice(&1.0f32.to_le_bytes());
    inst_bytes[20..24].copy_from_slice(&1.0f32.to_le_bytes());
    inst_bytes[40..44].copy_from_slice(&1.0f32.to_le_bytes());
    inst_bytes[48..52].copy_from_slice(&(0xFFu32 << 24).to_le_bytes());
    inst_bytes[52..56].copy_from_slice(&(0x01u32 << 24).to_le_bytes());
    RtTriCtx {
        vb_bytes,
        inst_bytes,
        tri_spec,
        blas_size: blas_info.result_data_max_size_bytes.max(4096),
        tlas_size: tlas_info.result_data_max_size_bytes.max(4096),
        scratch_size: blas_info
            .scratch_data_size_bytes
            .max(tlas_info.scratch_data_size_bytes)
            .max(65536),
    }
}

/// CPU reference inputs matching the HLSL formulas across all stages.
fn wmp_u_in(lane: u32) -> u32 {
    lane + 1
}
fn wmp_i_in(lane: u32) -> i32 {
    (lane as i32) - 5
}
fn wmp_f_in(lane: u32) -> f32 {
    ((lane % 4) + 1) as f32 * 0.5
}
fn wmp_prod_u_in(lane: u32) -> u32 {
    if (lane & 7) == 0 {
        3
    } else if (lane & 3) == 0 {
        2
    } else {
        1
    }
}
fn wmp_prod_i_in(lane: u32) -> i32 {
    if (lane & 7) == 0 {
        -2
    } else if (lane & 3) == 0 {
        3
    } else {
        1
    }
}
fn wmp_prod_f_in(lane: u32) -> f32 {
    if (lane & 7) == 0 {
        2.0
    } else if (lane & 3) == 0 {
        0.5
    } else {
        1.0
    }
}
fn wmp_and_in(lane: u32) -> u32 {
    0xFFFF_00F0 | (lane & 0x0F) | (((lane ^ 5) & 0x0F) << 8)
}
fn wmp_or_in(lane: u32) -> u32 {
    1u32 << (lane & 15)
}
fn wmp_xor_in(lane: u32) -> u32 {
    lane.wrapping_mul(0x0103).wrapping_add(0x11)
}
fn wmp_cnt_pred(lane: u32) -> bool {
    (lane & 2) != 0
}
fn wmp_u64_in(lane: u32) -> u64 {
    0x0001_0000_0000_0000u64 | (u64::from(lane) + 3)
}
fn wmp_u64_prod_in(lane: u32) -> u64 {
    if (lane & 7) == 0 {
        5
    } else if (lane & 3) == 0 {
        3
    } else {
        1
    }
}
fn wmp_i64_in(lane: u32) -> i64 {
    (i64::from(lane) - 7) * 0x0001_0000_0001i64
}
fn wmp_i64_prod_in(lane: u32) -> i64 {
    if (lane & 7) == 0 {
        -3
    } else if (lane & 3) == 0 {
        2
    } else {
        1
    }
}
fn wmp_u64_and_in(lane: u32) -> u64 {
    0x00FF_00FF_FFFF_0000u64 | u64::from(lane & 0x0F) | (u64::from((lane ^ 3) & 0x0F) << 32)
}
fn wmp_u64_or_in(lane: u32) -> u64 {
    1u64 << (lane & 31) | (1u64 << (32 + (lane & 15)))
}
fn wmp_u64_xor_in(lane: u32) -> u64 {
    u64::from(lane).wrapping_mul(0x0001_0000_0000_0003u64) ^ 0x0055_00AA_0033_00CCu64
}
fn wmp_d_in(lane: u32) -> f64 {
    f64::from((lane % 8) + 1) * 0.25
}
fn wmp_d_prod_in(lane: u32) -> f64 {
    if (lane & 7) == 0 {
        2.0
    } else if (lane & 3) == 0 {
        0.5
    } else {
        1.0
    }
}

#[derive(Default, Debug)]
struct Wmp32Expected {
    u_sum: u32,
    i_sum: i32,
    f_sum: f32,
    u_prod: u32,
    i_prod: i32,
    f_prod: f32,
    cnt: u32,
    bit_and: u32,
    bit_or: u32,
    bit_xor: u32,
}

fn eval_wmp32_ref(lane: u32, mask: [u32; 4]) -> Wmp32Expected {
    let mut r = Wmp32Expected {
        u_sum: 0,
        i_sum: 0,
        f_sum: 0.0,
        u_prod: 1,
        i_prod: 1,
        f_prod: 1.0,
        cnt: 0,
        bit_and: u32::MAX,
        bit_or: 0,
        bit_xor: 0,
    };
    for p in 0..lane {
        let word = (p / 32) as usize;
        let bit = p % 32;
        if ((mask[word] >> bit) & 1) != 0 {
            r.u_sum = r.u_sum.wrapping_add(wmp_u_in(p));
            r.i_sum = r.i_sum.wrapping_add(wmp_i_in(p));
            r.f_sum += wmp_f_in(p);
            r.u_prod = r.u_prod.wrapping_mul(wmp_prod_u_in(p));
            r.i_prod = r.i_prod.wrapping_mul(wmp_prod_i_in(p));
            r.f_prod *= wmp_prod_f_in(p);
            if wmp_cnt_pred(p) {
                r.cnt += 1;
            }
            r.bit_and &= wmp_and_in(p);
            r.bit_or |= wmp_or_in(p);
            r.bit_xor ^= wmp_xor_in(p);
        }
    }
    r
}

#[derive(Default, Debug)]
struct Wmp64Expected {
    u64_sum: u64,
    i64_sum: i64,
    u64_prod: u64,
    i64_prod: i64,
    u64_and: u64,
    u64_or: u64,
    u64_xor: u64,
    d_sum: f64,
    d_prod: f64,
}

fn eval_wmp64_ref(lane: u32, mask: [u32; 4]) -> Wmp64Expected {
    let mut r = Wmp64Expected {
        u64_sum: 0,
        i64_sum: 0,
        u64_prod: 1,
        i64_prod: 1,
        u64_and: u64::MAX,
        u64_or: 0,
        u64_xor: 0,
        d_sum: 0.0,
        d_prod: 1.0,
    };
    for p in 0..lane {
        let word = (p / 32) as usize;
        let bit = p % 32;
        if ((mask[word] >> bit) & 1) != 0 {
            r.u64_sum = r.u64_sum.wrapping_add(wmp_u64_in(p));
            r.i64_sum = r.i64_sum.wrapping_add(wmp_i64_in(p));
            r.u64_prod = r.u64_prod.wrapping_mul(wmp_u64_prod_in(p));
            r.i64_prod = r.i64_prod.wrapping_mul(wmp_i64_prod_in(p));
            r.u64_and &= wmp_u64_and_in(p);
            r.u64_or |= wmp_u64_or_in(p);
            r.u64_xor ^= wmp_u64_xor_in(p);
            r.d_sum += wmp_d_in(p);
            r.d_prod *= wmp_d_prod_in(p);
        }
    }
    r
}

fn verify_wmp32_record(buf: &[u8], off: usize, tag: &str) -> (u32, u32) {
    let lane = read_u32(buf, off);
    let wsize = read_u32(buf, off + 4);
    let mask = [
        read_u32(buf, off + 8),
        read_u32(buf, off + 12),
        read_u32(buf, off + 16),
        read_u32(buf, off + 20),
    ];
    let exp = eval_wmp32_ref(lane, mask);
    let u_sum = read_u32(buf, off + 24);
    let i_sum = read_u32(buf, off + 28) as i32;
    let f_sum_bits = read_u32(buf, off + 32);
    let u_prod = read_u32(buf, off + 36);
    let i_prod = read_u32(buf, off + 40) as i32;
    let f_prod_bits = read_u32(buf, off + 44);
    let cnt = read_u32(buf, off + 48);
    let bit_and = read_u32(buf, off + 52);
    let bit_or = read_u32(buf, off + 56);
    let bit_xor = read_u32(buf, off + 60);

    assert_eq!(u_sum, exp.u_sum, "{tag} lane={lane} mask={mask:?}: u_sum");
    assert_eq!(i_sum, exp.i_sum, "{tag} lane={lane} mask={mask:?}: i_sum");
    assert_eq!(
        f_sum_bits,
        exp.f_sum.to_bits(),
        "{tag} lane={lane} mask={mask:?}: f_sum got={} exp={}",
        f32::from_bits(f_sum_bits),
        exp.f_sum
    );
    assert_eq!(
        u_prod, exp.u_prod,
        "{tag} lane={lane} mask={mask:?}: u_prod"
    );
    assert_eq!(
        i_prod, exp.i_prod,
        "{tag} lane={lane} mask={mask:?}: i_prod"
    );
    assert_eq!(
        f_prod_bits,
        exp.f_prod.to_bits(),
        "{tag} lane={lane} mask={mask:?}: f_prod got={} exp={}",
        f32::from_bits(f_prod_bits),
        exp.f_prod
    );
    assert_eq!(cnt, exp.cnt, "{tag} lane={lane} mask={mask:?}: cnt");
    assert_eq!(
        bit_and, exp.bit_and,
        "{tag} lane={lane} mask={mask:?}: bit_and got={bit_and:#x} exp={:#x}",
        exp.bit_and
    );
    assert_eq!(
        bit_or, exp.bit_or,
        "{tag} lane={lane} mask={mask:?}: bit_or got={bit_or:#x} exp={:#x}",
        exp.bit_or
    );
    assert_eq!(
        bit_xor, exp.bit_xor,
        "{tag} lane={lane} mask={mask:?}: bit_xor got={bit_xor:#x} exp={:#x}",
        exp.bit_xor
    );
    (lane, wsize)
}

const WMP_HLSL_HELPERS: &str = r#"
uint4 PartitionMask(uint lane) {
    uint grp = lane & 3u;
    uint4 m0 = WaveActiveBallot((lane & 3u) == 0u);
    uint4 m1 = WaveActiveBallot((lane & 3u) == 1u);
    uint4 m2 = WaveActiveBallot((lane & 3u) == 2u);
    uint4 m3 = WaveActiveBallot((lane & 3u) == 3u);
    if (grp == 0u) return m0;
    if (grp == 1u) return m1;
    if (grp == 2u) return m2;
    return m3;
}

void WriteWmp32(RWByteAddressBuffer dst, uint off, uint lane, uint wsize, uint4 mask) {
    uint u_in = lane + 1u;
    int i_in = int(lane) - 5;
    float f_in = float((lane % 4u) + 1u) * 0.5;
    uint pu_in = ((lane & 7u) == 0u) ? 3u : (((lane & 3u) == 0u) ? 2u : 1u);
    int pi_in = ((lane & 7u) == 0u) ? -2 : (((lane & 3u) == 0u) ? 3 : 1);
    float pf_in = ((lane & 7u) == 0u) ? 2.0 : (((lane & 3u) == 0u) ? 0.5 : 1.0);
    uint a_in = 0xFFFF00F0u | (lane & 0x0Fu) | (((lane ^ 5u) & 0x0Fu) << 8u);
    uint o_in = 1u << (lane & 15u);
    uint x_in = lane * 0x0103u + 0x11u;
    bool c_pred = (lane & 2u) != 0u;

    uint u_sum = WaveMultiPrefixSum(u_in, mask);
    int i_sum = WaveMultiPrefixSum(i_in, mask);
    float f_sum = WaveMultiPrefixSum(f_in, mask);
    uint u_prod = WaveMultiPrefixProduct(pu_in, mask);
    int i_prod = WaveMultiPrefixProduct(pi_in, mask);
    float f_prod = WaveMultiPrefixProduct(pf_in, mask);
    uint cnt = WaveMultiPrefixCountBits(c_pred, mask);
    uint b_and = WaveMultiPrefixBitAnd(a_in, mask);
    uint b_or = WaveMultiPrefixBitOr(o_in, mask);
    uint b_xor = WaveMultiPrefixBitXor(x_in, mask);

    dst.Store(off + 0u, lane);
    dst.Store(off + 4u, wsize);
    dst.Store(off + 8u, mask.x);
    dst.Store(off + 12u, mask.y);
    dst.Store(off + 16u, mask.z);
    dst.Store(off + 20u, mask.w);
    dst.Store(off + 24u, u_sum);
    dst.Store(off + 28u, asuint(i_sum));
    dst.Store(off + 32u, asuint(f_sum));
    dst.Store(off + 36u, u_prod);
    dst.Store(off + 40u, asuint(i_prod));
    dst.Store(off + 44u, asuint(f_prod));
    dst.Store(off + 48u, cnt);
    dst.Store(off + 52u, b_and);
    dst.Store(off + 56u, b_or);
    dst.Store(off + 60u, b_xor);
}
"#;

// ============================================================================
// Test 1: SM 6.6 WaveMultiPrefix* (all 6 intrinsics + 64-bit) live GPU E2E
// ============================================================================

#[test]
fn entry415_hlsl_wavemultiprefix_all6_64bit_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("wmp_all6_64bit") else {
        return;
    };

    // --- 1A. cs_6_6 (32-bit + 64-bit uint64_t, int64_t, double via ByteAddressBuffer.Load<double>) ---
    let mut d_in_bytes = Vec::with_capacity(32 * 8);
    for lane in 0u32..32u32 {
        d_in_bytes.extend_from_slice(&wmp_d_in(lane).to_le_bytes());
    }
    let mut dp_in_bytes = Vec::with_capacity(32 * 8);
    for lane in 0u32..32u32 {
        dp_in_bytes.extend_from_slice(&wmp_d_prod_in(lane).to_le_bytes());
    }
    let mut in_buf_bytes = Vec::with_capacity(512);
    in_buf_bytes.extend_from_slice(&d_in_bytes); // offset 0..256
    in_buf_bytes.extend_from_slice(&dp_in_bytes); // offset 256..512

    let cs_hlsl = format!(
        r#"
ByteAddressBuffer g_din : register(t0);
RWByteAddressBuffer g_out32 : register(u0);
RWByteAddressBuffer g_out64 : register(u1);
{WMP_HLSL_HELPERS}
[numthreads(32, 1, 1)]
void CS_Wmp(uint gtid : SV_GroupThreadID) {{
    uint lane = WaveGetLaneIndex();
    uint wsize = WaveGetLaneCount();
    uint4 mask = PartitionMask(lane);
    WriteWmp32(g_out32, gtid * 64u, lane, wsize, mask);

    uint64_t u64_in = (uint64_t(0x00010000u) << 32u) | uint64_t(lane + 3u);
    int64_t i64_in = (int64_t(lane) - int64_t(7)) * ((int64_t(1) << 32u) | int64_t(1));
    uint64_t pu64_in = ((lane & 7u) == 0u) ? uint64_t(5u) : (((lane & 3u) == 0u) ? uint64_t(3u) : uint64_t(1u));
    int64_t pi64_in = ((lane & 7u) == 0u) ? int64_t(-3) : (((lane & 3u) == 0u) ? int64_t(2) : int64_t(1));
    uint64_t a64_in = ((uint64_t(0x00FF00FFu) << 32u) | uint64_t(0xFFFF0000u)) | uint64_t(lane & 0x0Fu) | (uint64_t((lane ^ 3u) & 0x0Fu) << 32u);
    uint64_t o64_in = (uint64_t(1u) << (lane & 31u)) | (uint64_t(1u) << (32u + (lane & 15u)));
    uint64_t x64_in = (uint64_t(lane) * ((uint64_t(0x00010000u) << 32u) | uint64_t(3u))) ^ ((uint64_t(0x005500AAu) << 32u) | uint64_t(0x003300CCu));
    double d_in = g_din.Load<double>(lane * 8u);
    double dp_in = g_din.Load<double>(256u + lane * 8u);

    uint64_t u64_sum = WaveMultiPrefixSum(u64_in, mask);
    int64_t i64_sum = WaveMultiPrefixSum(i64_in, mask);
    uint64_t u64_prod = WaveMultiPrefixProduct(pu64_in, mask);
    int64_t i64_prod = WaveMultiPrefixProduct(pi64_in, mask);
    uint64_t u64_and = WaveMultiPrefixBitAnd(a64_in, mask);
    uint64_t u64_or = WaveMultiPrefixBitOr(o64_in, mask);
    uint64_t u64_xor = WaveMultiPrefixBitXor(x64_in, mask);
    double d_sum = WaveMultiPrefixSum(d_in, mask);
    double d_prod = WaveMultiPrefixProduct(dp_in, mask);

    uint off64 = gtid * 80u;
    g_out64.Store<uint64_t>(off64 + 0u, u64_sum);
    g_out64.Store<int64_t>(off64 + 8u, i64_sum);
    g_out64.Store<uint64_t>(off64 + 16u, u64_prod);
    g_out64.Store<int64_t>(off64 + 24u, i64_prod);
    g_out64.Store<uint64_t>(off64 + 32u, u64_and);
    g_out64.Store<uint64_t>(off64 + 40u, u64_or);
    g_out64.Store<uint64_t>(off64 + 48u, u64_xor);
    g_out64.Store<double>(off64 + 56u, d_sum);
    g_out64.Store<double>(off64 + 64u, d_prod);
    g_out64.Store(off64 + 72u, lane);
    g_out64.Store(off64 + 76u, mask.x);
}}
"#
    );

    let (cs_spv, cs_bind) = compile_hlsl_stage(
        "entry415_wmp_cs.hlsl",
        &cs_hlsl,
        "CS_Wmp",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let cs_t0 = find_binding(&cs_bind, 2, 0);
    let cs_u0 = find_binding(&cs_bind, 4, 0);
    let cs_u1 = find_binding(&cs_bind, 4, 1);
    let cs_pso = D3d12ExecComputePsoSpec {
        id: 41501,
        cs_spirv: cs_spv,
        bindings: cs_bind,
    };

    let out32_sz = 32usize * 64;
    let out64_sz = 32usize * 80;
    let id_in = 41500u64;
    let id_o32 = 41501u64;
    let id_o64 = 41502u64;
    let id_rb32 = 41503u64;
    let id_rb64 = 41504u64;

    let cs_res = env
        .exec
        .execute_batch(
            &[
                buf_spec(id_in, in_buf_bytes.len() as u64, true, false),
                buf_spec(id_o32, out32_sz as u64, false, false),
                buf_spec(id_o64, out64_sz as u64, false, false),
                buf_spec(id_rb32, out32_sz as u64, false, true),
                buf_spec(id_rb64, out64_sz as u64, false, true),
            ],
            &[(id_in, in_buf_bytes.as_slice())],
            &[(id_rb32, out32_sz), (id_rb64, out64_sz)],
            &[],
            &[cs_pso],
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id: 41501,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: cs_t0.spirv_binding,
                            kind: cs_t0.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: id_in,
                                offset: 0,
                                size: in_buf_bytes.len() as u64,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: cs_u0.spirv_binding,
                            kind: cs_u0.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: id_o32,
                                offset: 0,
                                size: out32_sz as u64,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: cs_u1.spirv_binding,
                            kind: cs_u1.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: id_o64,
                                offset: 0,
                                size: out64_sz as u64,
                            },
                        },
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: id_rb32,
                    dst_offset: 0,
                    src_id: id_o32,
                    src_offset: 0,
                    num_bytes: out32_sz as u64,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: id_rb64,
                    dst_offset: 0,
                    src_id: id_o64,
                    src_offset: 0,
                    num_bytes: out64_sz as u64,
                },
            ],
            None,
        )
        .expect("CS_Wmp batch");
    let rb32 = &cs_res.readback_buffers[0].1;
    let rb64 = &cs_res.readback_buffers[1].1;
    let mut cs_wsize = 0u32;
    for t in 0..32usize {
        let (lane, wsize) = verify_wmp32_record(rb32, t * 64, &format!("cs_6_6 t={t}"));
        cs_wsize = wsize;
        let off64 = t * 80;
        let mask_x = read_u32(rb64, off64 + 76);
        let mask = [mask_x, 0, 0, 0];
        let exp = eval_wmp64_ref(lane, mask);
        assert_eq!(
            read_u64(rb64, off64),
            exp.u64_sum,
            "cs_6_6 t={t} lane={lane}: u64_sum"
        );
        assert_eq!(
            read_u64(rb64, off64 + 8) as i64,
            exp.i64_sum,
            "cs_6_6 t={t} lane={lane}: i64_sum"
        );
        assert_eq!(
            read_u64(rb64, off64 + 16),
            exp.u64_prod,
            "cs_6_6 t={t} lane={lane}: u64_prod"
        );
        assert_eq!(
            read_u64(rb64, off64 + 24) as i64,
            exp.i64_prod,
            "cs_6_6 t={t} lane={lane}: i64_prod"
        );
        assert_eq!(
            read_u64(rb64, off64 + 32),
            exp.u64_and,
            "cs_6_6 t={t} lane={lane}: u64_and"
        );
        assert_eq!(
            read_u64(rb64, off64 + 40),
            exp.u64_or,
            "cs_6_6 t={t} lane={lane}: u64_or"
        );
        assert_eq!(
            read_u64(rb64, off64 + 48),
            exp.u64_xor,
            "cs_6_6 t={t} lane={lane}: u64_xor"
        );
        let d_sum_bits = read_u64(rb64, off64 + 56);
        assert_eq!(
            d_sum_bits,
            exp.d_sum.to_bits(),
            "cs_6_6 t={t} lane={lane}: d_sum got={} exp={}",
            read_f64(rb64, off64 + 56),
            exp.d_sum
        );
        let d_prod_bits = read_u64(rb64, off64 + 64);
        assert_eq!(
            d_prod_bits,
            exp.d_prod.to_bits(),
            "cs_6_6 t={t} lane={lane}: d_prod got={} exp={}",
            read_f64(rb64, off64 + 64),
            exp.d_prod
        );
    }
    eprintln!(
        "[entry415 pass] WaveMultiPrefix* cs_6_6 (32-bit + 64-bit u64/i64/double) on `{}` (wsize={cs_wsize})",
        env.info.device_name
    );

    // --- 1B. ps_6_6 (all 6 intrinsics with partitioned masks -> RWByteAddressBuffer) ---
    let ps_vs_hlsl = r#"
float4 VS_Full(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    return float4(p, 0.0, 1.0);
}
"#;
    let ps_wmp_hlsl = format!(
        r#"
RWByteAddressBuffer g_out : register(u0);
{WMP_HLSL_HELPERS}
float4 PS_Wmp(float4 pos : SV_Position) : SV_Target0 {{
    uint px = uint(pos.x);
    uint py = uint(pos.y);
    uint idx = py * 8u + px;
    uint lane = WaveGetLaneIndex();
    uint wsize = WaveGetLaneCount();
    uint4 mask = PartitionMask(lane);
    WriteWmp32(g_out, idx * 64u, lane, wsize, mask);
    return float4(1.0, 0.0, 0.0, 1.0);
}}
"#
    );
    let (vs_spv, vs_bind) = compile_hlsl_stage(
        "entry415_wmp_vs.hlsl",
        ps_vs_hlsl,
        "VS_Full",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bind) = compile_hlsl_stage(
        "entry415_wmp_ps.hlsl",
        &ps_wmp_hlsl,
        "PS_Wmp",
        "ps_6_6",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let ps_u0 = find_binding(&ps_bind, 4, 0);
    let ps_merged = merge_bindings(&[&vs_bind, &ps_bind]);
    let ps_pso = make_gfx_pso(41502, vs_spv, ps_spv, ps_merged, DXGI_FORMAT_R8G8B8A8_UNORM);
    let ps_w = 8u32;
    let ps_h = 8u32;
    let ps_out_sz = (ps_w * ps_h * 64) as usize;
    let id_ps_rt = 41510u64;
    let id_ps_uav = 41511u64;
    let id_ps_rb = 41512u64;
    let ps_res = env
        .exec
        .execute_batch(
            &[
                tex2d_spec(id_ps_rt, ps_w, ps_h, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
                buf_spec(id_ps_uav, ps_out_sz as u64, false, false),
                buf_spec(id_ps_rb, ps_out_sz as u64, false, true),
            ],
            &[],
            &[(id_ps_rb, ps_out_sz)],
            &[ps_pso],
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: id_ps_rt,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(id_ps_rt, 0)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[
                    0.0,
                    0.0,
                    ps_w as f32,
                    ps_h as f32,
                    0.0,
                    1.0,
                ]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, ps_w as i32, ps_h as i32]]),
                D3d12ExecCommand::SetTopology(4),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: 41502,
                    bindings: vec![D3d12ExecBoundSlot {
                        spirv_binding: ps_u0.spirv_binding,
                        kind: ps_u0.kind,
                        stages: SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: id_ps_uav,
                            offset: 0,
                            size: ps_out_sz as u64,
                        },
                    }],
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: id_ps_rb,
                    dst_offset: 0,
                    src_id: id_ps_uav,
                    src_offset: 0,
                    num_bytes: ps_out_sz as u64,
                },
            ],
            None,
        )
        .expect("PS_Wmp batch");
    let ps_rb = &ps_res.readback_buffers[0].1;
    let mut ps_wsize = 0u32;
    for idx in 0..(ps_w * ps_h) as usize {
        let (_, wsize) = verify_wmp32_record(ps_rb, idx * 64, &format!("ps_6_6 px={idx}"));
        ps_wsize = wsize;
    }
    eprintln!(
        "[entry415 pass] WaveMultiPrefix* ps_6_6 (64 pixels) on `{}` (wsize={ps_wsize})",
        env.info.device_name
    );

    // --- 1C. ms_6_5 (all 6 intrinsics with partitioned masks -> RWByteAddressBuffer) ---
    if env.supports_mesh {
        let ms_wmp_hlsl = r#"
RWByteAddressBuffer g_out : register(u0);
struct V { float4 pos : SV_Position; };
[numthreads(32, 1, 1)]
[outputtopology("triangle")]
void MS_Wmp(uint gtid : SV_GroupThreadID, out vertices V v[3], out indices uint3 t[1]) {
    uint lane = WaveGetLaneIndex();
    uint wsize = WaveGetLaneCount();
    uint grp = lane & 3u;
    uint4 m0 = WaveActiveBallot((lane & 3u) == 0u);
    uint4 m1 = WaveActiveBallot((lane & 3u) == 1u);
    uint4 m2 = WaveActiveBallot((lane & 3u) == 2u);
    uint4 m3 = WaveActiveBallot((lane & 3u) == 3u);
    uint4 mask = (grp == 0u) ? m0 : ((grp == 1u) ? m1 : ((grp == 2u) ? m2 : m3));

    uint u_in = lane + 1u;
    int i_in = int(lane) - 5;
    float f_in = float((lane % 4u) + 1u) * 0.5;
    uint pu_in = ((lane & 7u) == 0u) ? 3u : (((lane & 3u) == 0u) ? 2u : 1u);
    int pi_in = ((lane & 7u) == 0u) ? -2 : (((lane & 3u) == 0u) ? 3 : 1);
    float pf_in = ((lane & 7u) == 0u) ? 2.0 : (((lane & 3u) == 0u) ? 0.5 : 1.0);
    uint a_in = 0xFFFF00F0u | (lane & 0x0Fu) | (((lane ^ 5u) & 0x0Fu) << 8u);
    uint o_in = 1u << (lane & 15u);
    uint x_in = lane * 0x0103u + 0x11u;
    bool c_pred = (lane & 2u) != 0u;

    uint u_sum = WaveMultiPrefixSum(u_in, mask);
    int i_sum = WaveMultiPrefixSum(i_in, mask);
    float f_sum = WaveMultiPrefixSum(f_in, mask);
    uint u_prod = WaveMultiPrefixProduct(pu_in, mask);
    int i_prod = WaveMultiPrefixProduct(pi_in, mask);
    float f_prod = WaveMultiPrefixProduct(pf_in, mask);
    uint cnt = WaveMultiPrefixCountBits(c_pred, mask);
    uint b_and = WaveMultiPrefixBitAnd(a_in, mask);
    uint b_or = WaveMultiPrefixBitOr(o_in, mask);
    uint b_xor = WaveMultiPrefixBitXor(x_in, mask);

    uint off = gtid * 64u;
    g_out.Store(off + 0u, lane);
    g_out.Store(off + 4u, wsize);
    g_out.Store(off + 8u, mask.x);
    g_out.Store(off + 12u, mask.y);
    g_out.Store(off + 16u, mask.z);
    g_out.Store(off + 20u, mask.w);
    g_out.Store(off + 24u, u_sum);
    g_out.Store(off + 28u, asuint(i_sum));
    g_out.Store(off + 32u, asuint(f_sum));
    g_out.Store(off + 36u, u_prod);
    g_out.Store(off + 40u, asuint(i_prod));
    g_out.Store(off + 44u, asuint(f_prod));
    g_out.Store(off + 48u, cnt);
    g_out.Store(off + 52u, b_and);
    g_out.Store(off + 56u, b_or);
    g_out.Store(off + 60u, b_xor);

    SetMeshOutputCounts(3, 1);
    if (gtid == 0u) {
        v[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
        v[1].pos = float4( 3.0, -1.0, 0.0, 1.0);
        v[2].pos = float4(-1.0,  3.0, 0.0, 1.0);
        t[0] = uint3(0, 1, 2);
    }
}
"#;
        let dummy_ps_hlsl = r#"
float4 PS_Solid(float4 pos : SV_Position) : SV_Target0 { return float4(0.0, 1.0, 0.0, 1.0); }
"#;
        let (ms_spv, ms_bind) = compile_hlsl_stage(
            "entry415_wmp_ms.hlsl",
            ms_wmp_hlsl,
            "MS_Wmp",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let (dps_spv, dps_bind) = compile_hlsl_stage(
            "entry415_wmp_dps.hlsl",
            dummy_ps_hlsl,
            "PS_Solid",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let ms_u0 = find_binding(&ms_bind, 4, 0);
        let ms_merged = merge_bindings(&[&ms_bind, &dps_bind]);
        let ms_pso = make_mesh_pso(
            41503,
            None,
            ms_spv,
            dps_spv,
            ms_merged,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        let ms_out_sz = 32usize * 64;
        let id_ms_rt = 41520u64;
        let id_ms_uav = 41521u64;
        let id_ms_rb = 41522u64;
        let ms_res = env
            .exec
            .execute_batch(
                &[
                    tex2d_spec(id_ms_rt, 4, 4, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
                    buf_spec(id_ms_uav, ms_out_sz as u64, false, false),
                    buf_spec(id_ms_rb, ms_out_sz as u64, false, true),
                ],
                &[],
                &[(id_ms_rb, ms_out_sz)],
                &[ms_pso],
                &[],
                &[
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![D3d12ExecRenderTarget::mip(id_ms_rt, 0)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                    D3d12ExecCommand::DispatchMesh {
                        pso_id: 41503,
                        bindings: vec![D3d12ExecBoundSlot {
                            spirv_binding: ms_u0.spirv_binding,
                            kind: ms_u0.kind,
                            stages: SHADER_STAGE_MESH_EXT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: id_ms_uav,
                                offset: 0,
                                size: ms_out_sz as u64,
                            },
                        }],
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                    D3d12ExecCommand::CopyBufferRegion {
                        dst_id: id_ms_rb,
                        dst_offset: 0,
                        src_id: id_ms_uav,
                        src_offset: 0,
                        num_bytes: ms_out_sz as u64,
                    },
                ],
                None,
            )
            .expect("MS_Wmp batch");
        let ms_rb = &ms_res.readback_buffers[0].1;
        let mut ms_wsize = 0u32;
        for t in 0..32usize {
            let (_, wsize) = verify_wmp32_record(ms_rb, t * 64, &format!("ms_6_5 t={t}"));
            ms_wsize = wsize;
        }
        eprintln!(
            "[entry415 pass] WaveMultiPrefix* ms_6_5 (32 lanes) on `{}` (wsize={ms_wsize})",
            env.info.device_name
        );
    }

    // --- 1D. DXR lib_6_5 (all 6 intrinsics with partitioned masks + TraceRay) ---
    if env.info.capabilities.ray_tracing_pipeline {
        let rt_hlsl = r#"
RaytracingAccelerationStructure g_scene : register(t0);
RWByteAddressBuffer g_out : register(u0);
struct RayPayload { uint hit; };
[shader("raygeneration")]
void RayGenWmp() {
    uint3 idx = DispatchRaysIndex();
    uint lane = WaveGetLaneIndex();
    uint wsize = WaveGetLaneCount();
    uint grp = lane & 3u;
    uint4 m0 = WaveActiveBallot((lane & 3u) == 0u);
    uint4 m1 = WaveActiveBallot((lane & 3u) == 1u);
    uint4 m2 = WaveActiveBallot((lane & 3u) == 2u);
    uint4 m3 = WaveActiveBallot((lane & 3u) == 3u);
    uint4 mask = (grp == 0u) ? m0 : ((grp == 1u) ? m1 : ((grp == 2u) ? m2 : m3));

    uint u_in = lane + 1u;
    int i_in = int(lane) - 5;
    float f_in = float((lane % 4u) + 1u) * 0.5;
    uint pu_in = ((lane & 7u) == 0u) ? 3u : (((lane & 3u) == 0u) ? 2u : 1u);
    int pi_in = ((lane & 7u) == 0u) ? -2 : (((lane & 3u) == 0u) ? 3 : 1);
    float pf_in = ((lane & 7u) == 0u) ? 2.0 : (((lane & 3u) == 0u) ? 0.5 : 1.0);
    uint a_in = 0xFFFF00F0u | (lane & 0x0Fu) | (((lane ^ 5u) & 0x0Fu) << 8u);
    uint o_in = 1u << (lane & 15u);
    uint x_in = lane * 0x0103u + 0x11u;
    bool c_pred = (lane & 2u) != 0u;

    uint u_sum = WaveMultiPrefixSum(u_in, mask);
    int i_sum = WaveMultiPrefixSum(i_in, mask);
    float f_sum = WaveMultiPrefixSum(f_in, mask);
    uint u_prod = WaveMultiPrefixProduct(pu_in, mask);
    int i_prod = WaveMultiPrefixProduct(pi_in, mask);
    float f_prod = WaveMultiPrefixProduct(pf_in, mask);
    uint cnt = WaveMultiPrefixCountBits(c_pred, mask);
    uint b_and = WaveMultiPrefixBitAnd(a_in, mask);
    uint b_or = WaveMultiPrefixBitOr(o_in, mask);
    uint b_xor = WaveMultiPrefixBitXor(x_in, mask);

    uint off = idx.x * 68u;
    g_out.Store(off + 0u, lane);
    g_out.Store(off + 4u, wsize);
    g_out.Store(off + 8u, mask.x);
    g_out.Store(off + 12u, mask.y);
    g_out.Store(off + 16u, mask.z);
    g_out.Store(off + 20u, mask.w);
    g_out.Store(off + 24u, u_sum);
    g_out.Store(off + 28u, asuint(i_sum));
    g_out.Store(off + 32u, asuint(f_sum));
    g_out.Store(off + 36u, u_prod);
    g_out.Store(off + 40u, asuint(i_prod));
    g_out.Store(off + 44u, asuint(f_prod));
    g_out.Store(off + 48u, cnt);
    g_out.Store(off + 52u, b_and);
    g_out.Store(off + 56u, b_or);
    g_out.Store(off + 60u, b_xor);

    RayDesc ray;
    ray.Origin = float3(0.1, 0.1, 0.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.01;
    ray.TMax = 5.0;
    RayPayload p;
    p.hit = 0u;
    TraceRay(g_scene, RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0u, 1u, 0u, ray, p);
    g_out.Store(off + 64u, p.hit);
}
[shader("closesthit")]
void ClosestHitWmp(inout RayPayload p, in BuiltInTriangleIntersectionAttributes attr) {
    p.hit = 0xCAFEu;
}
[shader("miss")]
void MissWmp(inout RayPayload p) {
    p.hit = 0u;
}
"#;
        let (rg_spv, rg_bind) = compile_hlsl_stage(
            "entry415_wmp_dxr.hlsl",
            rt_hlsl,
            "RayGenWmp",
            "lib_6_5",
            ShaderStage::RayGeneration,
            0,
        );
        let (ch_spv, ch_bind) = compile_hlsl_stage(
            "entry415_wmp_dxr.hlsl",
            rt_hlsl,
            "ClosestHitWmp",
            "lib_6_5",
            ShaderStage::ClosestHit,
            0,
        );
        let (ms_spv, ms_bind) = compile_hlsl_stage(
            "entry415_wmp_dxr.hlsl",
            rt_hlsl,
            "MissWmp",
            "lib_6_5",
            ShaderStage::Miss,
            0,
        );
        let pso_spec = D3d12ExecRtPsoSpec {
            id: 41504,
            shaders: vec![
                D3d12ExecRtShaderSpec {
                    export_name: "RayGenWmp".to_owned(),
                    stage: D3d12ExecRtShaderStage::RayGeneration,
                    spirv: rg_spv,
                    bindings: rg_bind.clone(),
                },
                D3d12ExecRtShaderSpec {
                    export_name: "MissWmp".to_owned(),
                    stage: D3d12ExecRtShaderStage::Miss,
                    spirv: ms_spv,
                    bindings: ms_bind,
                },
                D3d12ExecRtShaderSpec {
                    export_name: "ClosestHitWmp".to_owned(),
                    stage: D3d12ExecRtShaderStage::ClosestHit,
                    spirv: ch_spv,
                    bindings: ch_bind,
                },
            ],
            hit_groups: vec![D3d12ExecRtHitGroupSpec {
                name: "TriHit".to_owned(),
                group_type: 0,
                closest_hit_export: Some("ClosestHitWmp".to_owned()),
                any_hit_export: None,
                intersection_export: None,
            }],
            max_recursion_depth: 1,
        };
        let handles = env
            .exec
            .ensure_rt_pso(&pso_spec)
            .expect("ensure_rt_pso wmp");
        let align = SbtAlignment::from_adapter_props(
            env.info.rt_shader_group_handle_size,
            env.info.rt_shader_group_handle_alignment,
            env.info.rt_shader_group_base_alignment,
        );
        let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
            align,
            SbtRecord::handle_only(&handles["RayGenWmp"]),
            &[SbtRecord::handle_only(&handles["MissWmp"])],
            &[SbtRecord::handle_only(&handles["TriHit"])],
            &[],
        )
        .expect("pack SBT");

        let vb_id = 41530u64;
        let inst_id = 41531u64;
        let sbt_id = 41532u64;
        let blas_id = 41533u64;
        let tlas_id = 41534u64;
        let scratch_id = 41535u64;
        let out_id = 41536u64;
        let rb_id = 41537u64;
        let rt_ctx = build_rt_tri_ctx(&env.exec, vb_id);
        let n = 32u32;
        let out_sz = (n * 68) as usize;
        let t0_b = find_binding(&rg_bind, 11, 0);
        let u0_b = find_binding(&rg_bind, 4, 0);

        let rt_res = env
            .exec
            .execute_batch(
                &[
                    buf_spec(vb_id, 256, true, false),
                    buf_spec(inst_id, 256, true, false),
                    buf_spec(sbt_id, sbt_layout.total_bytes.max(256), true, false),
                    buf_spec(blas_id, rt_ctx.blas_size, false, false),
                    buf_spec(tlas_id, rt_ctx.tlas_size, false, false),
                    buf_spec(scratch_id, rt_ctx.scratch_size, false, false),
                    buf_spec(out_id, out_sz as u64, false, false),
                    buf_spec(rb_id, out_sz as u64, false, true),
                ],
                &[
                    (vb_id, rt_ctx.vb_bytes.as_slice()),
                    (inst_id, rt_ctx.inst_bytes.as_slice()),
                    (sbt_id, sbt_bytes.as_slice()),
                ],
                &[(rb_id, out_sz)],
                &[],
                &[],
                &[
                    D3d12ExecCommand::BuildRaytracingAs {
                        dst_res_id: blas_id,
                        dst_offset: 0,
                        scratch_res_id: scratch_id,
                        scratch_offset: 0,
                        inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(rt_ctx.tri_spec),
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
                        bindings: vec![
                            D3d12ExecBoundSlot {
                                spirv_binding: t0_b.spirv_binding,
                                kind: t0_b.kind,
                                stages: SHADER_STAGE_ALL_RT_KHR,
                                payload: D3d12ExecResolvedBinding::AccelerationStructure {
                                    resource_id: tlas_id,
                                    offset: 0,
                                },
                            },
                            D3d12ExecBoundSlot {
                                spirv_binding: u0_b.spirv_binding,
                                kind: u0_b.kind,
                                stages: SHADER_STAGE_ALL_RT_KHR,
                                payload: D3d12ExecResolvedBinding::StorageBuffer {
                                    resource_id: out_id,
                                    offset: 0,
                                    size: out_sz as u64,
                                },
                            },
                        ],
                        raygen: sbt_layout.raygen.to_dispatch_region(sbt_id),
                        miss: sbt_layout.miss.to_dispatch_region(sbt_id),
                        hit_group: sbt_layout.hit_group.to_dispatch_region(sbt_id),
                        callable: sbt_layout.callable.to_dispatch_region(sbt_id),
                        width: n,
                        height: 1,
                        depth: 1,
                    },
                    D3d12ExecCommand::CopyBufferRegion {
                        dst_id: rb_id,
                        dst_offset: 0,
                        src_id: out_id,
                        src_offset: 0,
                        num_bytes: out_sz as u64,
                    },
                ],
                None,
            )
            .expect("DXR lib_6_5 WaveMultiPrefix batch");
        let rt_rb = &rt_res.readback_buffers[0].1;
        let mut rt_wsize = 0u32;
        for x in 0..n as usize {
            let (_, wsize) = verify_wmp32_record(rt_rb, x * 68, &format!("lib_6_5 x={x}"));
            rt_wsize = wsize;
            assert_eq!(
                read_u32(rt_rb, x * 68 + 64),
                0xCAFE,
                "lib_6_5 x={x}: TraceRay closest hit flag"
            );
        }
        eprintln!(
            "[entry415 pass] WaveMultiPrefix* lib_6_5 DXR (32 rays) on `{}` (wsize={rt_wsize})",
            env.info.device_name
        );
    }

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// Test 2: Templated ByteAddressBuffer.Load<T> & RWByteAddressBuffer.Load<T>/Store<T>
// ============================================================================

/// Packed byte size matching word-aligned HLSL `load_from_raw_typed` / `store_to_raw_typed`:
/// Using explicit 4-byte-aligned field layout so `uint64_t` starts at byte offset 24.
const BAB_PACKED_DEFS: &str = r#"
struct InnerPair {
    float2 uv;
    uint3 ids;
    uint flags;
};
struct MixedPayload {
    InnerPair inner;
    uint64_t tag;
    float4x4 xform;
};
"#;

fn pack_mixed_payload(
    uv: [f32; 2],
    ids: [u32; 3],
    flags: u32,
    tag: u64,
    xform: [f32; 16],
) -> [u8; 96] {
    let mut b = [0u8; 96];
    b[0..4].copy_from_slice(&uv[0].to_le_bytes());
    b[4..8].copy_from_slice(&uv[1].to_le_bytes());
    b[8..12].copy_from_slice(&ids[0].to_le_bytes());
    b[12..16].copy_from_slice(&ids[1].to_le_bytes());
    b[16..20].copy_from_slice(&ids[2].to_le_bytes());
    b[20..24].copy_from_slice(&flags.to_le_bytes());
    b[24..32].copy_from_slice(&tag.to_le_bytes());
    for (i, val) in xform.iter().enumerate() {
        let o = 32 + i * 4;
        b[o..o + 4].copy_from_slice(&val.to_le_bytes());
    }
    b
}

fn transform_expected_payload(
    uv: [f32; 2],
    ids: [u32; 3],
    flags: u32,
    tag: u64,
    xform: [f32; 16],
    salt: u32,
) -> [u8; 96] {
    let out_uv = [uv[0] + 1.5, uv[1] * 2.0];
    let out_ids = [
        ids[0].wrapping_add(salt),
        ids[1] ^ 0xA5A5_0001,
        ids[2].wrapping_mul(3),
    ];
    let out_flags = flags | (salt << 8);
    let out_tag = tag ^ 0x1122_3344_5566_7788u64;
    let mut out_x = xform;
    for item in &mut out_x {
        *item *= 2.0;
    }
    pack_mixed_payload(out_uv, out_ids, out_flags, out_tag, out_x)
}

fn assert_payload_eq(actual: &[u8], expected: &[u8; 96], label: &str) {
    assert_eq!(actual.len(), 96, "{label}: len");
    for word in 0..24usize {
        let off = word * 4;
        let got_w = read_u32(actual, off);
        let exp_w = read_u32(expected, off);
        assert_eq!(
            got_w, exp_w,
            "{label}: word {word} (byteOff={off}) mismatch: got={got_w:#010x} exp={exp_w:#010x}"
        );
    }
}

#[test]
fn entry415_hlsl_bab_loadt_storet_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("bab_loadt_storet") else {
        return;
    };

    let uv = [0.25f32, 1.75f32];
    let ids = [7u32, 0x1234_5678u32, 42u32];
    let flags = 0x0000_005Au32;
    let tag = 0xDEAD_BEEF_CAFE_BABEu64;
    let mut xform = [0.0f32; 16];
    for (i, item) in xform.iter_mut().enumerate() {
        *item = (i as f32) + 0.5;
    }
    let in_payload = pack_mixed_payload(uv, ids, flags, tag, xform);

    let transform_fn = format!(
        r#"
{BAB_PACKED_DEFS}
MixedPayload TransformPayload(MixedPayload p, uint salt) {{
    MixedPayload o;
    o.inner.uv = float2(p.inner.uv.x + 1.5, p.inner.uv.y * 2.0);
    o.inner.ids = uint3(p.inner.ids.x + salt, p.inner.ids.y ^ 0xA5A50001u, p.inner.ids.z * 3u);
    o.inner.flags = p.inner.flags | (salt << 8u);
    o.tag = p.tag ^ ((uint64_t(0x11223344u) << 32u) | uint64_t(0x55667788u));
    o.xform = p.xform * 2.0;
    return o;
}}
"#
    );

    // --- 2A. cs_6_5 ---
    let cs_hlsl = format!(
        r#"
ByteAddressBuffer g_in : register(t0);
RWByteAddressBuffer g_rw : register(u0);
{transform_fn}
[numthreads(1, 1, 1)]
void CS_Bab() {{
    MixedPayload p = g_in.Load<MixedPayload>(0u);
    MixedPayload t = TransformPayload(p, 11u);
    g_rw.Store<MixedPayload>(0u, t);
    MixedPayload r = g_rw.Load<MixedPayload>(0u);
    g_rw.Store<MixedPayload>(96u, r);
    // Also exercise individual typed Load<T>/Store<T> for float2, uint3, uint64_t, float4x4.
    float2 uv_only = g_in.Load<float2>(0u);
    uint3 ids_only = g_in.Load<uint3>(8u);
    uint64_t tag_only = g_in.Load<uint64_t>(24u);
    float4x4 m_only = g_in.Load<float4x4>(32u);
    g_rw.Store<float2>(192u, uv_only);
    g_rw.Store<uint3>(200u, ids_only);
    g_rw.Store<uint64_t>(216u, tag_only);
    g_rw.Store<float4x4>(224u, m_only);
}}
"#
    );
    let (cs_spv, cs_bind) = compile_hlsl_stage(
        "entry415_bab_cs.hlsl",
        &cs_hlsl,
        "CS_Bab",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let cs_t0 = find_binding(&cs_bind, 2, 0);
    let cs_u0 = find_binding(&cs_bind, 4, 0);
    let cs_pso = D3d12ExecComputePsoSpec {
        id: 41510,
        cs_spirv: cs_spv,
        bindings: cs_bind,
    };
    let cs_rw_sz = 320usize;
    let id_in = 41540u64;
    let id_rw = 41541u64;
    let id_rb = 41542u64;
    let cs_res = env
        .exec
        .execute_batch(
            &[
                buf_spec(id_in, 256, true, false),
                buf_spec(id_rw, cs_rw_sz as u64, false, false),
                buf_spec(id_rb, cs_rw_sz as u64, false, true),
            ],
            &[(id_in, in_payload.as_slice())],
            &[(id_rb, cs_rw_sz)],
            &[],
            &[cs_pso],
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id: 41510,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: cs_t0.spirv_binding,
                            kind: cs_t0.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: id_in,
                                offset: 0,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: cs_u0.spirv_binding,
                            kind: cs_u0.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: id_rw,
                                offset: 0,
                                size: cs_rw_sz as u64,
                            },
                        },
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: id_rb,
                    dst_offset: 0,
                    src_id: id_rw,
                    src_offset: 0,
                    num_bytes: cs_rw_sz as u64,
                },
            ],
            None,
        )
        .expect("CS_Bab batch");
    let cs_rb = &cs_res.readback_buffers[0].1;
    let exp_cs = transform_expected_payload(uv, ids, flags, tag, xform, 11);
    assert_payload_eq(&cs_rb[0..96], &exp_cs, "cs_6_5 Store<MixedPayload>");
    assert_payload_eq(&cs_rb[96..192], &exp_cs, "cs_6_5 Load->Store roundtrip");
    assert_eq!(
        read_f32(cs_rb, 192).to_bits(),
        uv[0].to_bits(),
        "cs float2.x"
    );
    assert_eq!(
        read_f32(cs_rb, 196).to_bits(),
        uv[1].to_bits(),
        "cs float2.y"
    );
    assert_eq!(read_u32(cs_rb, 200), ids[0], "cs uint3.x");
    assert_eq!(read_u32(cs_rb, 204), ids[1], "cs uint3.y");
    assert_eq!(read_u32(cs_rb, 208), ids[2], "cs uint3.z");
    assert_eq!(read_u64(cs_rb, 216), tag, "cs uint64_t");
    for (i, val) in xform.iter().enumerate() {
        assert_eq!(
            read_f32(cs_rb, 224 + i * 4).to_bits(),
            val.to_bits(),
            "cs float4x4[{i}]"
        );
    }
    eprintln!(
        "[entry415 pass] ByteAddressBuffer.Load<T>/Store<T> cs_6_5 on `{}`",
        env.info.device_name
    );

    // --- 2B. vs_6_5 -> ps_6_5 ---
    let vs_hlsl = format!(
        r#"
ByteAddressBuffer g_in : register(t0);
{BAB_PACKED_DEFS}
struct VOut {{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
    nointerpolation uint3 ids : TEXCOORD1;
    nointerpolation uint flags : TEXCOORD2;
}};
VOut VS_Bab(uint vid : SV_VertexID) {{
    MixedPayload p = g_in.Load<MixedPayload>(0u);
    VOut o;
    o.pos = float4((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0, 0.0, 1.0);
    o.uv = p.inner.uv;
    o.ids = p.inner.ids;
    o.flags = p.inner.flags;
    return o;
}}
"#
    );
    let ps_hlsl = format!(
        r#"
ByteAddressBuffer g_in : register(t0);
RWByteAddressBuffer g_rw : register(u0);
{transform_fn}
struct VOut {{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
    nointerpolation uint3 ids : TEXCOORD1;
    nointerpolation uint flags : TEXCOORD2;
}};
float4 PS_Bab(VOut inp) : SV_Target0 {{
    if (uint(inp.pos.x) == 0u && uint(inp.pos.y) == 0u) {{
        MixedPayload p = g_in.Load<MixedPayload>(0u);
        p.inner.uv = inp.uv;
        p.inner.ids = inp.ids;
        p.inner.flags = inp.flags;
        MixedPayload t = TransformPayload(p, 23u);
        g_rw.Store<MixedPayload>(0u, t);
    }}
    return float4(0.0, 0.0, 1.0, 1.0);
}}
"#
    );
    let (vs_spv, vs_bind) = compile_hlsl_stage(
        "entry415_bab_vs.hlsl",
        &vs_hlsl,
        "VS_Bab",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bind) = compile_hlsl_stage(
        "entry415_bab_ps.hlsl",
        &ps_hlsl,
        "PS_Bab",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let vs_t0 = find_binding(&vs_bind, 2, 0);
    let ps_t0 = find_binding(&ps_bind, 2, 0);
    let ps_u0 = find_binding(&ps_bind, 4, 0);
    let vp_merged = merge_bindings(&[&vs_bind, &ps_bind]);
    let vp_pso = make_gfx_pso(41511, vs_spv, ps_spv, vp_merged, DXGI_FORMAT_R8G8B8A8_UNORM);
    let id_vp_rt = 41545u64;
    let id_vp_rw = 41546u64;
    let id_vp_rb = 41547u64;
    let vp_res = env
        .exec
        .execute_batch(
            &[
                tex2d_spec(id_vp_rt, 4, 4, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
                buf_spec(id_vp_rw, 96, false, false),
                buf_spec(id_vp_rb, 96, false, true),
            ],
            &[],
            &[(id_vp_rb, 96)],
            &[vp_pso],
            &[],
            &[
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(id_vp_rt, 0)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                D3d12ExecCommand::SetTopology(4),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: 41511,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: vs_t0.spirv_binding,
                            kind: vs_t0.kind,
                            stages: SHADER_STAGE_ALL_GRAPHICS,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: id_in,
                                offset: 0,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: ps_t0.spirv_binding,
                            kind: ps_t0.kind,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: id_in,
                                offset: 0,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: ps_u0.spirv_binding,
                            kind: ps_u0.kind,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: id_vp_rw,
                                offset: 0,
                                size: 96,
                            },
                        },
                    ],
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: id_vp_rb,
                    dst_offset: 0,
                    src_id: id_vp_rw,
                    src_offset: 0,
                    num_bytes: 96,
                },
            ],
            None,
        )
        .expect("VS->PS Bab batch");
    let exp_vp = transform_expected_payload(uv, ids, flags, tag, xform, 23);
    assert_payload_eq(&vp_res.readback_buffers[0].1, &exp_vp, "vs_6_5->ps_6_5");
    eprintln!(
        "[entry415 pass] ByteAddressBuffer.Load<T>/Store<T> vs_6_5->ps_6_5 on `{}`",
        env.info.device_name
    );

    // --- 2C. ms_6_5 ---
    if env.supports_mesh {
        let ms_hlsl = format!(
            r#"
ByteAddressBuffer g_in : register(t0);
RWByteAddressBuffer g_rw : register(u0);
{transform_fn}
struct V {{ float4 pos : SV_Position; }};
[numthreads(1, 1, 1)]
[outputtopology("triangle")]
void MS_Bab(uint gtid : SV_GroupThreadID, out vertices V v[3], out indices uint3 t[1]) {{
    if (gtid == 0u) {{
        MixedPayload p = g_in.Load<MixedPayload>(0u);
        MixedPayload tr = TransformPayload(p, 37u);
        g_rw.Store<MixedPayload>(0u, tr);
    }}
    SetMeshOutputCounts(3, 1);
    v[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
    v[1].pos = float4( 3.0, -1.0, 0.0, 1.0);
    v[2].pos = float4(-1.0,  3.0, 0.0, 1.0);
    t[0] = uint3(0, 1, 2);
}}
"#
        );
        let dps_hlsl =
            r#"float4 PS_S(float4 pos : SV_Position) : SV_Target0 { return float4(0,1,0,1); }"#;
        let (ms_spv, ms_bind) = compile_hlsl_stage(
            "entry415_bab_ms.hlsl",
            &ms_hlsl,
            "MS_Bab",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let (dps_spv, dps_bind) = compile_hlsl_stage(
            "entry415_bab_dps.hlsl",
            dps_hlsl,
            "PS_S",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let ms_t0 = find_binding(&ms_bind, 2, 0);
        let ms_u0 = find_binding(&ms_bind, 4, 0);
        let ms_merged = merge_bindings(&[&ms_bind, &dps_bind]);
        let ms_pso = make_mesh_pso(
            41512,
            None,
            ms_spv,
            dps_spv,
            ms_merged,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        let id_ms_rt = 41550u64;
        let id_ms_rw = 41551u64;
        let id_ms_rb = 41552u64;
        let ms_res = env
            .exec
            .execute_batch(
                &[
                    tex2d_spec(id_ms_rt, 4, 4, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
                    buf_spec(id_ms_rw, 96, false, false),
                    buf_spec(id_ms_rb, 96, false, true),
                ],
                &[],
                &[(id_ms_rb, 96)],
                &[ms_pso],
                &[],
                &[
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![D3d12ExecRenderTarget::mip(id_ms_rt, 0)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                    D3d12ExecCommand::DispatchMesh {
                        pso_id: 41512,
                        bindings: vec![
                            D3d12ExecBoundSlot {
                                spirv_binding: ms_t0.spirv_binding,
                                kind: ms_t0.kind,
                                stages: SHADER_STAGE_MESH_EXT,
                                payload: D3d12ExecResolvedBinding::StorageBuffer {
                                    resource_id: id_in,
                                    offset: 0,
                                    size: 256,
                                },
                            },
                            D3d12ExecBoundSlot {
                                spirv_binding: ms_u0.spirv_binding,
                                kind: ms_u0.kind,
                                stages: SHADER_STAGE_MESH_EXT,
                                payload: D3d12ExecResolvedBinding::StorageBuffer {
                                    resource_id: id_ms_rw,
                                    offset: 0,
                                    size: 96,
                                },
                            },
                        ],
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                    D3d12ExecCommand::CopyBufferRegion {
                        dst_id: id_ms_rb,
                        dst_offset: 0,
                        src_id: id_ms_rw,
                        src_offset: 0,
                        num_bytes: 96,
                    },
                ],
                None,
            )
            .expect("MS_Bab batch");
        let exp_ms = transform_expected_payload(uv, ids, flags, tag, xform, 37);
        assert_payload_eq(&ms_res.readback_buffers[0].1, &exp_ms, "ms_6_5");
        eprintln!(
            "[entry415 pass] ByteAddressBuffer.Load<T>/Store<T> ms_6_5 on `{}`",
            env.info.device_name
        );
    }

    // --- 2D. DXR lib_6_5 ---
    if env.info.capabilities.ray_tracing_pipeline {
        let rt_hlsl = format!(
            r#"
RaytracingAccelerationStructure g_scene : register(t0);
ByteAddressBuffer g_in : register(t1);
RWByteAddressBuffer g_rw : register(u0);
struct RayPayload {{ uint salt; }};
{transform_fn}
[shader("raygeneration")]
void RayGenBab() {{
    RayDesc ray;
    ray.Origin = float3(0.1, 0.1, 0.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.01;
    ray.TMax = 5.0;
    RayPayload rp;
    rp.salt = 0u;
    TraceRay(g_scene, RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0u, 1u, 0u, ray, rp);
    MixedPayload p = g_in.Load<MixedPayload>(0u);
    MixedPayload tr = TransformPayload(p, rp.salt);
    g_rw.Store<MixedPayload>(0u, tr);
}}
[shader("closesthit")]
void ClosestHitBab(inout RayPayload rp, in BuiltInTriangleIntersectionAttributes attr) {{
    rp.salt = 53u;
}}
[shader("miss")]
void MissBab(inout RayPayload rp) {{
    rp.salt = 0u;
}}
"#
        );
        let (rg_spv, rg_bind) = compile_hlsl_stage(
            "entry415_bab_dxr.hlsl",
            &rt_hlsl,
            "RayGenBab",
            "lib_6_5",
            ShaderStage::RayGeneration,
            0,
        );
        let (ch_spv, ch_bind) = compile_hlsl_stage(
            "entry415_bab_dxr.hlsl",
            &rt_hlsl,
            "ClosestHitBab",
            "lib_6_5",
            ShaderStage::ClosestHit,
            0,
        );
        let (ms_spv, ms_bind) = compile_hlsl_stage(
            "entry415_bab_dxr.hlsl",
            &rt_hlsl,
            "MissBab",
            "lib_6_5",
            ShaderStage::Miss,
            0,
        );
        let pso_spec = D3d12ExecRtPsoSpec {
            id: 41513,
            shaders: vec![
                D3d12ExecRtShaderSpec {
                    export_name: "RayGenBab".to_owned(),
                    stage: D3d12ExecRtShaderStage::RayGeneration,
                    spirv: rg_spv,
                    bindings: rg_bind.clone(),
                },
                D3d12ExecRtShaderSpec {
                    export_name: "MissBab".to_owned(),
                    stage: D3d12ExecRtShaderStage::Miss,
                    spirv: ms_spv,
                    bindings: ms_bind,
                },
                D3d12ExecRtShaderSpec {
                    export_name: "ClosestHitBab".to_owned(),
                    stage: D3d12ExecRtShaderStage::ClosestHit,
                    spirv: ch_spv,
                    bindings: ch_bind,
                },
            ],
            hit_groups: vec![D3d12ExecRtHitGroupSpec {
                name: "TriHit".to_owned(),
                group_type: 0,
                closest_hit_export: Some("ClosestHitBab".to_owned()),
                any_hit_export: None,
                intersection_export: None,
            }],
            max_recursion_depth: 1,
        };
        let handles = env
            .exec
            .ensure_rt_pso(&pso_spec)
            .expect("ensure_rt_pso bab");
        let align = SbtAlignment::from_adapter_props(
            env.info.rt_shader_group_handle_size,
            env.info.rt_shader_group_handle_alignment,
            env.info.rt_shader_group_base_alignment,
        );
        let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
            align,
            SbtRecord::handle_only(&handles["RayGenBab"]),
            &[SbtRecord::handle_only(&handles["MissBab"])],
            &[SbtRecord::handle_only(&handles["TriHit"])],
            &[],
        )
        .expect("pack SBT");
        let vb_id = 41560u64;
        let inst_id = 41561u64;
        let sbt_id = 41562u64;
        let blas_id = 41563u64;
        let tlas_id = 41564u64;
        let scratch_id = 41565u64;
        let rw_id = 41566u64;
        let rb_id = 41567u64;
        let rt_ctx = build_rt_tri_ctx(&env.exec, vb_id);
        let t0_b = find_binding(&rg_bind, 11, 0);
        let t1_b = find_binding(&rg_bind, 2, 1);
        let u0_b = find_binding(&rg_bind, 4, 0);
        let rt_res = env
            .exec
            .execute_batch(
                &[
                    buf_spec(vb_id, 256, true, false),
                    buf_spec(inst_id, 256, true, false),
                    buf_spec(sbt_id, sbt_layout.total_bytes.max(256), true, false),
                    buf_spec(blas_id, rt_ctx.blas_size, false, false),
                    buf_spec(tlas_id, rt_ctx.tlas_size, false, false),
                    buf_spec(scratch_id, rt_ctx.scratch_size, false, false),
                    buf_spec(rw_id, 96, false, false),
                    buf_spec(rb_id, 96, false, true),
                ],
                &[
                    (vb_id, rt_ctx.vb_bytes.as_slice()),
                    (inst_id, rt_ctx.inst_bytes.as_slice()),
                    (sbt_id, sbt_bytes.as_slice()),
                ],
                &[(rb_id, 96)],
                &[],
                &[],
                &[
                    D3d12ExecCommand::BuildRaytracingAs {
                        dst_res_id: blas_id,
                        dst_offset: 0,
                        scratch_res_id: scratch_id,
                        scratch_offset: 0,
                        inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(rt_ctx.tri_spec),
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
                        bindings: vec![
                            D3d12ExecBoundSlot {
                                spirv_binding: t0_b.spirv_binding,
                                kind: t0_b.kind,
                                stages: SHADER_STAGE_ALL_RT_KHR,
                                payload: D3d12ExecResolvedBinding::AccelerationStructure {
                                    resource_id: tlas_id,
                                    offset: 0,
                                },
                            },
                            D3d12ExecBoundSlot {
                                spirv_binding: t1_b.spirv_binding,
                                kind: t1_b.kind,
                                stages: SHADER_STAGE_ALL_RT_KHR,
                                payload: D3d12ExecResolvedBinding::StorageBuffer {
                                    resource_id: id_in,
                                    offset: 0,
                                    size: 256,
                                },
                            },
                            D3d12ExecBoundSlot {
                                spirv_binding: u0_b.spirv_binding,
                                kind: u0_b.kind,
                                stages: SHADER_STAGE_ALL_RT_KHR,
                                payload: D3d12ExecResolvedBinding::StorageBuffer {
                                    resource_id: rw_id,
                                    offset: 0,
                                    size: 96,
                                },
                            },
                        ],
                        raygen: sbt_layout.raygen.to_dispatch_region(sbt_id),
                        miss: sbt_layout.miss.to_dispatch_region(sbt_id),
                        hit_group: sbt_layout.hit_group.to_dispatch_region(sbt_id),
                        callable: sbt_layout.callable.to_dispatch_region(sbt_id),
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                    D3d12ExecCommand::CopyBufferRegion {
                        dst_id: rb_id,
                        dst_offset: 0,
                        src_id: rw_id,
                        src_offset: 0,
                        num_bytes: 96,
                    },
                ],
                None,
            )
            .expect("DXR lib_6_5 Bab batch");
        let exp_rt = transform_expected_payload(uv, ids, flags, tag, xform, 53);
        assert_payload_eq(&rt_res.readback_buffers[0].1, &exp_rt, "lib_6_5 DXR");
        eprintln!(
            "[entry415 pass] ByteAddressBuffer.Load<T>/Store<T> lib_6_5 DXR on `{}`",
            env.info.device_name
        );
    }

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// Test 3: Binary LLVM bitcode DXIL ms_6_5 & as_6_5 -> ms_6_5 live GPU E2E
// ============================================================================

const BLOCKINFO_BLOCK_ID: u32 = 0;
const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;
const BLOCKINFO_CODE_SETBID: u32 = 1;
const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_GLOBALVAR: u32 = 7;
const MODULE_CODE_FUNCTION: u32 = 8;
const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;
const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const VST_CODE_ENTRY: u32 = 1;
const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;
const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_LOAD: u32 = 20;
const FUNC_CODE_INST_CALL: u32 = 34;
const FUNC_CODE_INST_GEP: u32 = 43;
const FUNC_CODE_INST_STORE: u32 = 44;
const DXOP_SET_MESH_OUTPUT_COUNTS: u32 = 168;
const DXOP_EMIT_INDICES: u32 = 169;
const DXOP_GET_MESH_PAYLOAD: u32 = 170;
const DXOP_STORE_VERTEX_OUTPUT: u32 = 171;
const DXOP_STORE_PRIMITIVE_OUTPUT: u32 = 172;
const DXOP_DISPATCH_MESH: u32 = 173;

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v) as u64) << 1 | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abw: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    w.write_unabbrev(abw, code, &ops);
}

/// Builds a minimal binary LLVM bitcode DXIL `ms_6_5` module emitting a
/// screen-covering triangle with:
/// - vertex `SV_Position` (`sig=0`)
/// - vertex `COLOR` (`sig=1`, `row=0`, Location 0) = `(0.25, 0.5, 0.75, 1.0)`
/// - colliding primitive `PRIMCOLOR` (`sig=0`, `row=0`, shifted to Location 1) = `(0.5, 0.25, 1.0, 1.0)`
/// - primitive `SV_CullPrimitive` (`sig=1`, `false`)
/// - primitive `SV_PrimitiveID` (`sig=2`, constant `prim_id` OR loaded from `TaskPayloadWorkgroupEXT.tag` when `read_payload_pid` is true)
fn build_binary_dxil_ms_6_5(read_payload_pid: bool) -> Vec<u8> {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void, 1: f32, 2: i32, 3: i1
    // 4: Payload { i32, f32 }, 5: Payload* (addr_space 0)
    // 6: ()->void, 7: (i32)->Payload*
    // 8: (i32, i32, i32)->void
    // 9: (i32, i32, i32, i32, f32, i32)->void
    // 10: (i32, i32, i32, i32, i1, i32)->void
    // 11: (i32, i32, i32, i32, i32, i32)->void
    // 12: (i32, i32, i32, i32, i32)->void
    // 13: i32* (addr_space 3)
    // 14: i32* (addr_space 0) for GEP into Payload.tag
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 1]); // 4
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 0]); // 5
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 1, 2]); // 9
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 3, 2]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 2, 2]); // 11
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 2]); // 12
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 3]); // 13
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]); // 14
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[13, 0, 0]); // 0: gs i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 1: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 2: getMeshPayload
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 3: setMeshOutputCounts
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 4: storeVertexOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 5: storePrimitiveOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 6: storePrimitiveOutput.i1
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 7: storePrimitiveOutput.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 8: emitIndices

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 9: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 10: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 11: 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 12: 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 13: 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 14: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 15: 8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 16: 9
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]); // 17: 7 (PrimitiveID semantic / test id)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 18: 32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(29)]); // 19: 29 (CullPrimitive)
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (1u64, "main"),
        (2, "dx.op.getMeshPayload.struct.Payload"),
        (3, "dx.op.setMeshOutputCounts"),
        (4, "dx.op.storeVertexOutput.f32"),
        (5, "dx.op.storePrimitiveOutput.f32"),
        (6, "dx.op.storePrimitiveOutput.i1"),
        (7, "dx.op.storePrimitiveOutput.i32"),
        (8, "dx.op.emitIndices"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "ms"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 14]); // 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // 2: i32 5
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3: !{!"ms", 6, 5}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);

    w.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // 4: 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // 5: 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, 11]); // 6: 2
    w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 7: 3
    w.write_unabbrev(4, METADATA_VALUE, &[2, 15]); // 8: 8
    w.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // 9: 9 (compType f32 / kDxilMSStateTag)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 18]); // 10: 32
    w.write_unabbrev(4, METADATA_VALUE, &[2, 19]); // 11: 29 (CullPrimitive)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 17]); // 12: 7 (PrimitiveID)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // 13: 1 (unused placeholder)
    w.write_unabbrev(4, METADATA_NODE, &[5]); // 14: !{i32 0}

    write_str_rec(&mut w, 4, METADATA_STRING, "SV_Position"); // 15
    write_str_rec(&mut w, 4, METADATA_STRING, "COLOR"); // 16
    write_str_rec(&mut w, 4, METADATA_STRING, "PRIMCOLOR"); // 17
    write_str_rec(&mut w, 4, METADATA_STRING, "SV_CullPrimitive"); // 18
    write_str_rec(&mut w, 4, METADATA_STRING, "SV_PrimitiveID"); // 19
    w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 20: 3 (SemanticKind Position)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // 21: 5 (compType u32)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // 22: 1 (compType i1)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 23: 3
    w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 24: 3
    w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 25: 3

    // vert 0: SV_Position (sig 0, row 0, cols 4, semKind=3)
    w.write_unabbrev(4, METADATA_NODE, &[5, 16, 10, 21, 15, 5, 6, 8, 5, 5, 0]); // 26
                                                                                // vert 1: COLOR (sig 1, row 1, cols 4, semKind=0) -> Location 1 (matches ps_6_5 SV_Position@0, vcol@1)
    w.write_unabbrev(4, METADATA_NODE, &[6, 17, 10, 5, 15, 5, 6, 8, 6, 5, 0]); // 27
                                                                               // prim 0: PRIMCOLOR (sig 0, row 1, cols 4) -> collides with COLOR row 1, shifted to Location 2!
    w.write_unabbrev(4, METADATA_NODE, &[5, 18, 10, 5, 15, 5, 6, 8, 6, 5, 0]); // 28
                                                                               // prim 1: SV_CullPrimitive (sig 1, row 1, cols 1, semKind=29)
    w.write_unabbrev(4, METADATA_NODE, &[6, 19, 23, 12, 15, 5, 6, 6, 6, 5, 0]); // 29
                                                                                // prim 2: SV_PrimitiveID (sig 2, row 2, cols 1, semKind=7)
    w.write_unabbrev(4, METADATA_NODE, &[7, 20, 22, 13, 15, 5, 6, 6, 7, 5, 0]); // 30
    w.write_unabbrev(4, METADATA_NODE, &[27, 28]); // 31: vert outputs
    w.write_unabbrev(4, METADATA_NODE, &[29, 30, 31]); // 32: prim outputs
    w.write_unabbrev(4, METADATA_NODE, &[0, 32, 33]); // 33: signatures
    w.write_unabbrev(4, METADATA_NODE, &[11, 6, 6]); // 34: !{32, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[35, 8, 6, 7, 9]); // 35: ms state
    w.write_unabbrev(4, METADATA_NODE, &[10, 36]); // 36: props !{9, ms_state}
    w.write_unabbrev(4, METADATA_VALUE, &[6, 1]); // 37: fn main
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // 38
    w.write_unabbrev(4, METADATA_NODE, &[38, 39, 34, 0, 37]); // 39: ep
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[39]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_GET_MESH_PAYLOAD))],
    ); // 20
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_SET_MESH_OUTPUT_COUNTS))],
    ); // 21
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_STORE_VERTEX_OUTPUT))],
    ); // 22
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_STORE_PRIMITIVE_OUTPUT))],
    ); // 23
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_EMIT_INDICES))],
    ); // 24
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]); // 25: 0.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.25f32.to_bits())]); // 26: 0.25
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 27: 0.5
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.75f32.to_bits())]); // 28: 0.75
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 29: 1.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from((-1.0f32).to_bits())]); // 30: -1.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(3.0f32.to_bits())]); // 31: 3.0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 32: false
    w.end_subblock(4, fcb);

    // Function value IDs start at 33.
    let mut cur = 33usize;
    // 33: payload_ptr = getMeshPayload(170)
    let payload_ptr = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 2), rel(cur, 20)]);
    cur += 1;
    let pid_val = if read_payload_pid {
        // GEP into Payload.tag (field 0): [inbounds=1, elem_ty=4, payload_ptr, 0, 0]
        let tag_ptr = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 4, rel(cur, payload_ptr), rel(cur, 9), rel(cur, 9)],
        );
        cur += 1;
        // Load i32 from tag_ptr: [tag_ptr, ty=2, align=0, volatile=0]
        let loaded = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, tag_ptr), 2, 0, 0]);
        cur += 1;
        loaded
    } else {
        17 // constant i32 7
    };

    // setMeshOutputCounts(168, 3, 1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 3), rel(cur, 21), rel(cur, 12), rel(cur, 10)],
    );

    let emit_v = |w: &mut BitcodeWriter, sig_v: usize, col_v: usize, f_v: usize, idx_v: usize| {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 4),
                rel(cur, 22),
                rel(cur, sig_v),
                rel(cur, 9),
                rel(cur, col_v),
                rel(cur, f_v),
                rel(cur, idx_v),
            ],
        );
    };
    let emit_p_f = |w: &mut BitcodeWriter, sig_v: usize, col_v: usize, f_v: usize| {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 5),
                rel(cur, 23),
                rel(cur, sig_v),
                rel(cur, 9),
                rel(cur, col_v),
                rel(cur, f_v),
                rel(cur, 9),
            ],
        );
    };

    // Screen-covering triangle positions (sig=9 i.e. 0):
    // v0 = (-1, -1, 0, 1), v1 = (3, -1, 0, 1), v2 = (-1, 3, 0, 1)
    let c0 = 9;
    let c1 = 10;
    let c2 = 11;
    let f0 = 25;
    let f025 = 26;
    let f05 = 27;
    let f075 = 28;
    let f1 = 29;
    let fm1 = 30;
    let f3 = 31;
    for (iv, xv, yv) in [(c0, fm1, fm1), (c1, f3, fm1), (c2, fm1, f3)] {
        emit_v(&mut w, c0, c0, xv, iv);
        emit_v(&mut w, c0, c1, yv, iv);
        emit_v(&mut w, c0, c2, f0, iv);
        emit_v(&mut w, c0, 12, f1, iv);
        // Vertex COLOR (sig=1): (0.25, 0.5, 0.75, 1.0)
        emit_v(&mut w, c1, c0, f025, iv);
        emit_v(&mut w, c1, c1, f05, iv);
        emit_v(&mut w, c1, c2, f075, iv);
        emit_v(&mut w, c1, 12, f1, iv);
    }
    // Primitive PRIMCOLOR (sig=0 -> shifted to Location 1): (0.5, 0.25, 1.0, 1.0)
    emit_p_f(&mut w, c0, c0, f05);
    emit_p_f(&mut w, c0, c1, f025);
    emit_p_f(&mut w, c0, c2, f1);
    emit_p_f(&mut w, c0, 12, f1);
    // SV_CullPrimitive (sig=1): false
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 6),
            rel(cur, 23),
            rel(cur, c1),
            rel(cur, c0),
            rel(cur, c0),
            rel(cur, 32),
            rel(cur, c0),
        ],
    );
    // SV_PrimitiveID (sig=2): pid_val (7 or loaded from payload.tag)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 7),
            rel(cur, 23),
            rel(cur, c2),
            rel(cur, c0),
            rel(cur, c0),
            rel(cur, pid_val),
            rel(cur, c0),
        ],
    );
    // emitIndices(169, primIdx=0, 0, 1, 2)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 8),
            rel(cur, 24),
            rel(cur, c0),
            rel(cur, c0),
            rel(cur, c1),
            rel(cur, c2),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

/// Builds a minimal binary LLVM bitcode DXIL `as_6_5` module that stores
/// `payload_tag` into `TaskPayloadWorkgroupEXT.tag` (field 0) and calls
/// `dx.op.dispatchMesh(173, 1, 1, 1, @payload)`.
fn build_binary_dxil_as_6_5(payload_tag: i64) -> Vec<u8> {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void, 1: f32, 2: i32
    // 3: Payload { i32, f32 }, 4: Payload addrspace(3)*
    // 5: ()->void, 6: (i32, i32, i32, i32, Payload*)->void
    // 7: i32 addrspace(3)*
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 1]); // 3
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[3, 3]); // 4
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 4]); // 6
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 3]); // 7
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[4, 0, 0]); // 0: @payload
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[7, 0, 0]); // 1: @scratch
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 2: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 3: dispatchMesh

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 4: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 5: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 6: 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 7: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 8: 8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(10)]); // 9: 10 (kDxilASStateTag)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 10: 32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(payload_tag)]); // 11: payload_tag
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [(2u64, "main"), (3, "dx.op.dispatchMesh.struct.Payload")] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "as"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // 1: 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, 6]); // 2: 5
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3: !{!"as", 6, 5}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    w.write_unabbrev(4, METADATA_VALUE, &[2, 5]); // 4: 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // 5: 8
    w.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // 6: 10
    w.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // 7: 32
    w.write_unabbrev(4, METADATA_NODE, &[8, 5, 5]); // 8: !{32, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[9, 6]); // 9: !{!{32,1,1}, 8}
    w.write_unabbrev(4, METADATA_NODE, &[7, 10]); // 10: !{10, as_state}
    w.write_unabbrev(4, METADATA_VALUE, &[5, 2]); // 11: fn main
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // 12
    w.write_unabbrev(4, METADATA_NODE, &[12, 13, 0, 0, 11]); // 13: ep
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[13]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_DISPATCH_MESH))],
    ); // 12
    w.end_subblock(4, fcb);

    // 13: tag_ptr = GEP @payload, 0, 0
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 3, rel(13, 0), rel(13, 4), rel(13, 4)],
    );
    // store payload_tag -> tag_ptr
    w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(14, 13), rel(14, 11), 0, 0]);
    // store 1 -> @scratch
    w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(14, 1), rel(14, 5), 0, 0]);
    // dispatchMesh(173, 1, 1, 1, @payload)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(14, 3),
            rel(14, 12),
            rel(14, 5),
            rel(14, 5),
            rel(14, 5),
            rel(14, 0),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

#[test]
fn entry415_binary_dxil_ms_as_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("dxil_ms_as") else {
        return;
    };
    if !env.supports_mesh {
        eprintln!(
            "[entry415 skip] dxil_ms_as: adapter `{}` lacks VK_EXT_mesh_shader",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 vcol : COLOR0;
    perprimitive float4 pcol : TEXCOORD0;
    uint pid : SV_PrimitiveID;
};
float4 PS_DxilMesh(PSIn inp) : SV_Target0 {
    return float4(inp.vcol.r, inp.pcol.g, inp.vcol.b, float(inp.pid));
}
"#;
    let (ps_spv, ps_bind) = compile_hlsl_stage(
        "entry415_dxil_mesh_ps.hlsl",
        ps_hlsl,
        "PS_DxilMesh",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let compile_dxil_opt = |bc: &[u8], name: &str| -> Vec<u32> {
        let (compiled, _) = compile_dxil_to_spirv(
            bc,
            name,
            WaveTarget::Wave32,
            None,
            (env.info.vendor_id, env.info.device_id, 1),
            None,
        )
        .unwrap_or_else(|e| panic!("{name}: compile_dxil_to_spirv failed: {e}"));
        validate_spirv(&compiled.spirv.words).expect("pre-opt DXIL SPIR-V valid");
        let (opt, _) = optimize_spirv_with_stats(compiled.spirv.words).expect("opt DXIL SPIR-V");
        validate_spirv(&opt).expect("post-opt DXIL SPIR-V valid");
        opt
    };

    // --- 3A. Binary DXIL ms_6_5 -> ps_6_5 ---
    let ms_bc = build_binary_dxil_ms_6_5(false);
    let ms_spv = compile_dxil_opt(&ms_bc, "entry415_bin_ms_6_5");
    let pso_ms = make_mesh_pso(
        41520,
        None,
        ms_spv,
        ps_spv.clone(),
        ps_bind.clone(),
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    );
    let w = 16u32;
    let h = 16u32;
    let pitch = aligned_pitch(w, 16);
    let rb_sz = (pitch * h) as usize;
    let id_rt_a = 41570u64;
    let id_rb_a = 41571u64;
    let res_a = env
        .exec
        .execute_batch(
            &[
                tex2d_spec(id_rt_a, w, h, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
                buf_spec(id_rb_a, rb_sz as u64, false, true),
            ],
            &[],
            &[(id_rb_a, rb_sz)],
            &[pso_ms],
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: id_rt_a,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 0.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(id_rt_a, 0)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
                D3d12ExecCommand::DispatchMesh {
                    pso_id: 41520,
                    bindings: Vec::new(),
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: id_rb_a,
                    dst_offset: 0,
                    row_pitch: pitch,
                    width: w,
                    height: h,
                    src_tex_id: id_rt_a,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            None,
        )
        .expect("binary DXIL ms_6_5 batch");
    let rb_a = &res_a.readback_buffers[0].1;
    let exp_a = [0.25f32, 0.25f32, 0.75f32, 7.0f32];
    for y in 0..h {
        for x in 0..w {
            let px = read_rgba32f(rb_a, pitch as usize, x, y);
            for c in 0..4 {
                assert_eq!(
                    px[c].to_bits(),
                    exp_a[c].to_bits(),
                    "dxil ms_6_5 ({x},{y})[{c}]: got={} exp={}",
                    px[c],
                    exp_a[c]
                );
            }
        }
    }
    eprintln!(
        "[entry415 pass] binary DXIL ms_6_5 -> ps_6_5 ({w}x{h} exact) on `{}`: px0={:?}",
        env.info.device_name,
        read_rgba32f(rb_a, pitch as usize, 0, 0)
    );

    // --- 3B. Binary DXIL as_6_5 -> ms_6_5 -> ps_6_5 (with live TaskPayloadWorkgroupEXT transfer) ---
    if env.supports_task {
        let as_bc = build_binary_dxil_as_6_5(13);
        let ms_pl_bc = build_binary_dxil_ms_6_5(true);
        let as_spv = compile_dxil_opt(&as_bc, "entry415_bin_as_6_5");
        let ms_pl_spv = compile_dxil_opt(&ms_pl_bc, "entry415_bin_ms_pl_6_5");
        let pso_as_ms = make_mesh_pso(
            41521,
            Some(as_spv),
            ms_pl_spv,
            ps_spv,
            ps_bind,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        );
        let id_rt_b = 41572u64;
        let id_rb_b = 41573u64;
        let res_b = env
            .exec
            .execute_batch(
                &[
                    tex2d_spec(id_rt_b, w, h, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
                    buf_spec(id_rb_b, rb_sz as u64, false, true),
                ],
                &[],
                &[(id_rb_b, rb_sz)],
                &[pso_as_ms],
                &[],
                &[
                    D3d12ExecCommand::ClearRtv {
                        resource_id: id_rt_b,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        color: [0.0, 0.0, 0.0, 0.0],
                        rects: Vec::new(),
                    },
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![D3d12ExecRenderTarget::mip(id_rt_b, 0)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
                    D3d12ExecCommand::DispatchMesh {
                        pso_id: 41521,
                        bindings: Vec::new(),
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: id_rb_b,
                        dst_offset: 0,
                        row_pitch: pitch,
                        width: w,
                        height: h,
                        src_tex_id: id_rt_b,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ],
                None,
            )
            .expect("binary DXIL as_6_5->ms_6_5 batch");
        let rb_b = &res_b.readback_buffers[0].1;
        let exp_b = [0.25f32, 0.25f32, 0.75f32, 13.0f32];
        for y in 0..h {
            for x in 0..w {
                let px = read_rgba32f(rb_b, pitch as usize, x, y);
                for c in 0..4 {
                    assert_eq!(
                        px[c].to_bits(),
                        exp_b[c].to_bits(),
                        "dxil as_6_5->ms_6_5 ({x},{y})[{c}]: got={} exp={}",
                        px[c],
                        exp_b[c]
                    );
                }
            }
        }
        eprintln!(
            "[entry415 pass] binary DXIL as_6_5 -> ms_6_5 -> ps_6_5 ({w}x{h} exact, payload tag=13) on `{}`: px0={:?}",
            env.info.device_name,
            read_rgba32f(rb_b, pitch as usize, 0, 0)
        );
    }

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// Test 4: Multi-queue Async CopyTextureRegion -> Compute -> Direct -> Copy Stress
// ============================================================================

#[test]
fn entry415_multiqueue_async_copy_compute_direct_readback_stress_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("multiqueue_stress") else {
        return;
    };

    const ROUNDS: usize = 16;
    const FENCE_ID: u64 = 41590;
    let w0 = 32u32;
    let h0 = 32u32;
    let w1 = 16u32;
    let h1 = 16u32;
    let pitch0 = aligned_pitch(w0, 4);
    let pitch1 = aligned_pitch(w1, 4);
    let up_sz = (pitch0 * h0) as usize;
    let rb_sz = (pitch1 * h1) as usize;

    // Compute transforms mip 0 -> mip 1 using 2x2 downsampled exact integer transform.
    let cs_hlsl = r#"
cbuffer Params : register(b0) { uint g_round; };
Texture2D<unorm float4> g_src : register(t0);
RWTexture2D<unorm float4> g_dst : register(u0);

[numthreads(8, 8, 1)]
void CS_Xform(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 16u || dtid.y >= 16u) return;
    float4 c = g_src.Load(int3(int(dtid.x * 2u), int(dtid.y * 2u), 0));
    uint r = (uint(round(c.r * 255.0)) + g_round * 7u) & 255u;
    uint g = (uint(round(c.g * 255.0)) ^ (g_round * 13u)) & 255u;
    uint b = (uint(round(c.b * 255.0)) + 29u) & 255u;
    g_dst[dtid.xy] = float4(float(r) / 255.0, float(g) / 255.0, float(b) / 255.0, 1.0);
}
"#;
    let vs_hlsl = r#"
float4 VS_Full(uint vid : SV_VertexID) : SV_Position {
    return float4((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0, 0.0, 1.0);
}
"#;
    let ps_hlsl = r#"
Texture2D<unorm float4> g_mip1 : register(t0);
float4 PS_Sample(float4 pos : SV_Position) : SV_Target0 {
    uint2 p = uint2(pos.xy);
    float4 c = g_mip1.Load(int3(int(p.x), int(p.y), 0));
    // Distinct swizzle in Direct pass so we prove Direct ran after Compute.
    return float4(c.b, c.r, c.g, 1.0);
}
"#;

    let (cs_spv, cs_bind) = compile_hlsl_stage(
        "entry415_mq_cs.hlsl",
        cs_hlsl,
        "CS_Xform",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_bind) = compile_hlsl_stage(
        "entry415_mq_vs.hlsl",
        vs_hlsl,
        "VS_Full",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bind) = compile_hlsl_stage(
        "entry415_mq_ps.hlsl",
        ps_hlsl,
        "PS_Sample",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_b0 = find_binding(&cs_bind, 0, 0);
    let cs_t0 = find_binding(&cs_bind, 1, 0);
    let cs_u0 = find_binding(&cs_bind, 10, 0);
    let ps_t0 = find_binding(&ps_bind, 1, 0);
    let cs_pso = D3d12ExecComputePsoSpec {
        id: 41530,
        cs_spirv: cs_spv,
        bindings: cs_bind,
    };
    let gfx_merged = merge_bindings(&[&vs_bind, &ps_bind]);
    let gfx_pso = make_gfx_pso(
        41531,
        vs_spv,
        ps_spv,
        gfx_merged,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    env.exec.create_fence(FENCE_ID, 0).expect("create fence");

    struct RoundExpect {
        round: usize,
        rb_m1_id: u64,
        rb_rt_id: u64,
        exp_m1: Vec<[u8; 4]>,
        exp_rt: Vec<[u8; 4]>,
    }
    let mut expected: Vec<RoundExpect> = Vec::with_capacity(ROUNDS);
    let mut readback_reqs = Vec::with_capacity(ROUNDS * 2);

    for r in 0..ROUNDS {
        let base_id = 42000u64 + (r as u64) * 16;
        let up_id = base_id;
        let cb_id = base_id + 1;
        let tex_id = base_id + 2;
        let rt_id = base_id + 3;
        let rb_m1_id = base_id + 4;
        let rb_rt_id = base_id + 5;

        let mut up_bytes = vec![0u8; up_sz];
        for y in 0..h0 {
            for x in 0..w0 {
                let off = (y * pitch0 + x * 4) as usize;
                up_bytes[off] = ((x * 7 + r as u32 * 19) & 255) as u8;
                up_bytes[off + 1] = ((y * 11 + r as u32 * 23) & 255) as u8;
                up_bytes[off + 2] = (((x ^ y) * 17 + r as u32 * 5) & 255) as u8;
                up_bytes[off + 3] = 255;
            }
        }
        let mut exp_m1 = Vec::with_capacity((w1 * h1) as usize);
        let mut exp_rt = Vec::with_capacity((w1 * h1) as usize);
        for y in 0..h1 {
            for x in 0..w1 {
                let sx = x * 2;
                let sy = y * 2;
                let src = read_rgba8(&up_bytes, pitch0 as usize, sx, sy);
                let mr = ((u32::from(src[0]) + (r as u32) * 7) & 255) as u8;
                let mg = ((u32::from(src[1]) ^ ((r as u32) * 13)) & 255) as u8;
                let mb = ((u32::from(src[2]) + 29) & 255) as u8;
                exp_m1.push([mr, mg, mb, 255]);
                exp_rt.push([mb, mr, mg, 255]);
            }
        }

        let mut cb_bytes = [0u8; 256];
        cb_bytes[0..4].copy_from_slice(&(r as u32).to_le_bytes());

        let base_fence = (r as u64) * 4;
        let f_copy_up = base_fence + 1;
        let f_cmp = base_fence + 2;
        let f_gfx = base_fence + 3;
        let f_copy_rb = base_fence + 4;

        // 1. Copy queue: upload mip 0 via CopyBufferToTexture (CopyTextureRegion)
        env.exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Copy,
                &[
                    buf_spec(up_id, up_sz as u64, true, false),
                    buf_spec(cb_id, 256, true, false),
                    tex2d_spec(tex_id, w0, h0, 2, DXGI_FORMAT_R8G8B8A8_UNORM, false),
                    tex2d_spec(rt_id, w1, h1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
                    buf_spec(rb_m1_id, rb_sz as u64, false, true),
                    buf_spec(rb_rt_id, rb_sz as u64, false, true),
                ],
                &[(up_id, up_bytes.as_slice()), (cb_id, cb_bytes.as_slice())],
                &[],
                &[],
                &[],
                &[D3d12ExecCommand::CopyBufferToTexture {
                    dst_tex_id: tex_id,
                    dst_mip: 0,
                    dst_array_slice: 0,
                    dst_x: 0,
                    dst_y: 0,
                    dst_z: 0,
                    src_buf_id: up_id,
                    src_offset: 0,
                    row_pitch: pitch0,
                    width: w0,
                    height: h0,
                    depth: 1,
                }],
                &[],
                &[(FENCE_ID, f_copy_up)],
                false,
                None,
            )
            .unwrap_or_else(|e| panic!("round {r} copy upload failed: {e:?}"));

        // 2. Compute queue: wait Copy -> read mip 0, write transformed mip 1
        let cmp_psos = if r == 0 {
            vec![cs_pso.clone()]
        } else {
            Vec::new()
        };
        env.exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Compute,
                &[],
                &[],
                &[],
                &[],
                &cmp_psos,
                &[D3d12ExecCommand::Dispatch {
                    pso_id: 41530,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: cs_b0.spirv_binding,
                            kind: cs_b0.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::UniformBuffer {
                                resource_id: cb_id,
                                offset: 0,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: cs_t0.spirv_binding,
                            kind: cs_t0.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::TextureSrv {
                                resource_id: tex_id,
                                most_detailed_mip: 0,
                                mip_levels: 1,
                                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                                shader_4_component_mapping:
                                    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                first_array_slice: 0,
                                array_size: 1,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: cs_u0.spirv_binding,
                            kind: cs_u0.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageImage {
                                resource_id: tex_id,
                                mip_slice: 1,
                                first_array_slice: 0,
                                array_size: 1,
                                view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                            },
                        },
                    ],
                    x: 2,
                    y: 2,
                    z: 1,
                }],
                &[(FENCE_ID, f_copy_up)],
                &[(FENCE_ID, f_cmp)],
                false,
                None,
            )
            .unwrap_or_else(|e| panic!("round {r} compute failed: {e:?}"));

        // 3. Direct queue: wait Compute -> sample mip 1 and render RT
        let gfx_psos = if r == 0 {
            vec![gfx_pso.clone()]
        } else {
            Vec::new()
        };
        env.exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Direct,
                &[],
                &[],
                &[],
                &gfx_psos,
                &[],
                &[
                    D3d12ExecCommand::ClearRtv {
                        resource_id: rt_id,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        color: [0.0, 0.0, 0.0, 0.0],
                        rects: Vec::new(),
                    },
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[
                        0.0, 0.0, w1 as f32, h1 as f32, 0.0, 1.0,
                    ]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, w1 as i32, h1 as i32]]),
                    D3d12ExecCommand::SetTopology(4),
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: 41531,
                        bindings: vec![D3d12ExecBoundSlot {
                            spirv_binding: ps_t0.spirv_binding,
                            kind: ps_t0.kind,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: D3d12ExecResolvedBinding::TextureSrv {
                                resource_id: tex_id,
                                most_detailed_mip: 1,
                                mip_levels: 1,
                                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                                shader_4_component_mapping:
                                    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                first_array_slice: 0,
                                array_size: 1,
                            },
                        }],
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                ],
                &[(FENCE_ID, f_cmp)],
                &[(FENCE_ID, f_gfx)],
                false,
                None,
            )
            .unwrap_or_else(|e| panic!("round {r} direct failed: {e:?}"));

        // 4. Copy queue: wait Direct -> read back mip 1 and RT via CopyTextureToBuffer
        env.exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Copy,
                &[],
                &[],
                &[],
                &[],
                &[],
                &[
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: rb_m1_id,
                        dst_offset: 0,
                        row_pitch: pitch1,
                        width: w1,
                        height: h1,
                        src_tex_id: tex_id,
                        src_mip: 1,
                        src_array_slice: 0,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: rb_rt_id,
                        dst_offset: 0,
                        row_pitch: pitch1,
                        width: w1,
                        height: h1,
                        src_tex_id: rt_id,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ],
                &[(FENCE_ID, f_gfx)],
                &[(FENCE_ID, f_copy_rb)],
                false,
                None,
            )
            .unwrap_or_else(|e| panic!("round {r} copy readback failed: {e:?}"));

        readback_reqs.push((rb_m1_id, rb_sz));
        readback_reqs.push((rb_rt_id, rb_sz));
        expected.push(RoundExpect {
            round: r,
            rb_m1_id,
            rb_rt_id,
            exp_m1,
            exp_rt,
        });
    }

    let final_fence = (ROUNDS as u64) * 4;
    env.exec
        .fence_wait_cpu(FENCE_ID, final_fence)
        .expect("wait all 16 interleaved rounds");
    assert_eq!(
        env.exec.fence_completed_value(FENCE_ID).expect("fence val"),
        final_fence
    );

    let rb_res = env
        .exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &readback_reqs,
            &[],
            &[],
            &[],
            &[(FENCE_ID, final_fence)],
            &[],
            true,
            None,
        )
        .expect("readback all 16 rounds");

    let rb_map: BTreeMap<u64, &[u8]> = rb_res
        .readback_buffers
        .iter()
        .map(|(id, bytes)| (*id, bytes.as_slice()))
        .collect();
    let mut verified_ids = BTreeSet::new();
    for item in expected {
        let RoundExpect {
            round: r,
            rb_m1_id,
            rb_rt_id,
            exp_m1,
            exp_rt,
        } = item;
        let m1_bytes = rb_map[&rb_m1_id];
        let rt_bytes = rb_map[&rb_rt_id];
        verified_ids.insert(rb_m1_id);
        verified_ids.insert(rb_rt_id);
        for y in 0..h1 {
            for x in 0..w1 {
                let idx = (y * w1 + x) as usize;
                let got_m1 = read_rgba8(m1_bytes, pitch1 as usize, x, y);
                let got_rt = read_rgba8(rt_bytes, pitch1 as usize, x, y);
                assert_eq!(
                    got_m1, exp_m1[idx],
                    "round {r} mip1 ({x},{y}): got={got_m1:?} exp={:?}",
                    exp_m1[idx]
                );
                assert_eq!(
                    got_rt, exp_rt[idx],
                    "round {r} rt ({x},{y}): got={got_rt:?} exp={:?}",
                    exp_rt[idx]
                );
            }
        }
    }
    assert_eq!(verified_ids.len(), ROUNDS * 2);
    eprintln!(
        "[entry415 pass] multi-queue async Copy->Compute->Direct->Copy ({ROUNDS} interleaved rounds, 100% bit-exact) on `{}`",
        env.info.device_name
    );

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}
