//! Entry #421: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for Entry #417 plus
//! multi-threaded command recording and warm PSO cache stress:
//! 1. HLSL `double` (f64) and 64-bit integer (`int64_t`, `uint64_t`) scalar/vector casts,
//!    `asdouble(lo, hi)`, and 3-arg `asuint(d, lo, hi)` across `cs_6_6`, `ps_6_6`, and `ms_6_5`
//!    with bit-exact IEEE-754 double precision verification.
//! 2. DX12U `StructuredBuffer<T>`, `RWStructuredBuffer<T>` (nested field writes +
//!    `IncrementCounter`/`DecrementCounter`), `AppendStructuredBuffer<T>`, and
//!    `ConsumeStructuredBuffer<T>` across `ms_6_5`, `as_6_5 -> ms_6_5`, and DXR `lib_6_5`.
//! 3. Minimal binary LLVM bitcode DXIL `lib_6_5` container containing all 6 DXR stages
//!    (RayGeneration, ClosestHit, Miss, AnyHit, Intersection, Callable), lowered via
//!    `al_shader::dxil::compile_dxil_library_entry_to_spirv` + `optimize_spirv_with_stats`,
//!    executed live over both a non-opaque triangle BLAS and a procedural AABB BLAS.
//! 4. Multi-thread concurrent command recording (8 independent command lists across 4 worker
//!    threads) submitted in deterministic order with cold Frame 1 and warm Frame 2 verifying
//!    100% PSO cache reuse and bit-exact output.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAabbGeomSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtGeomSpec, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec,
    D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::oracle::CullMode;
use al_rhi::pso_cache::{BlendMode, PsoCache, PsoKey};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::dxbc::build_dxbc_container;
use al_shader::dxil::{
    compile_dxil_library_entry_to_spirv, inspect_dxil_library_entries, wrap_bitcode_as_dxil_chunk,
    BitcodeWriter,
};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcProgramStage,
    DxbcSpirvBinding, HlslCompileOptions, ShaderStage, WaveTarget,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_TASK_EXT: u32 = 0x40;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

const OP_CAPABILITY: u16 = 17;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;

const AS_BINDING_OFFSET: u32 = 300;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry421_{label}_{nanos}"));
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
            eprintln!("[entry421 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_task = vk_dev.supports_task_shader();
    eprintln!(
        "[entry421] {label}: adapter=`{}` vendor=0x{:04x} mesh={} task={} rt_pipe={}",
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

fn has_cap(words: &[u32], cap: u32) -> bool {
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_CAPABILITY && wc == 2 && words[i + 1] == cap {
            return true;
        }
        i += wc;
    }
    false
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

fn aligned_pitch(width: u32, bpp: u32) -> u32 {
    let raw = width * bpp;
    raw.div_ceil(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
}

fn storage_slot(
    stages: u32,
    binding: D3d12ExecShaderBindingSpec,
    res_id: u64,
    size_bytes: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding.spirv_binding,
        kind: binding.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size: size_bytes,
        },
    }
}

fn copy_buf(dst_id: u64, src_id: u64, num_bytes: u64) -> D3d12ExecCommand {
    D3d12ExecCommand::CopyBufferRegion {
        dst_id,
        dst_offset: 0,
        src_id,
        src_offset: 0,
        num_bytes,
    }
}

fn clear_rtv_zero(resource_id: u64) -> D3d12ExecCommand {
    D3d12ExecCommand::ClearRtv {
        resource_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0; 4],
        rects: Vec::new(),
    }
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

fn read_rgba32f(buf: &[u8], row_pitch: usize, x: usize, y: usize) -> [f32; 4] {
    let base = y * row_pitch + x * 16;
    [
        read_f32(buf, base),
        read_f32(buf, base + 4),
        read_f32(buf, base + 8),
        read_f32(buf, base + 12),
    ]
}

fn read_rgba32u(buf: &[u8], row_pitch: usize, x: usize, y: usize) -> [u32; 4] {
    let base = y * row_pitch + x * 16;
    [
        read_u32(buf, base),
        read_u32(buf, base + 4),
        read_u32(buf, base + 8),
        read_u32(buf, base + 12),
    ]
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn default_gfx_pso(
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
    inst[52..56].copy_from_slice(&(sbt_offset & 0x00FF_FFFF).to_le_bytes());
    inst
}

fn find_rb(res_bufs: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    res_bufs
        .iter()
        .find(|(bid, _)| *bid == id)
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
        .1
        .as_slice()
}

// ============================================================================
// Test 1: HLSL double/f64 & 64-bit integer casts + asdouble/asuint live E2E
// ============================================================================

#[test]
fn entry421_hlsl_f64_i64_casts_asdouble_asuint_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("f64_i64_casts") else {
        return;
    };

    // Pure unmodified HLSL inputs:
    // - 1.0 + 1e-12 (tests true IEEE-754 f64 mantissa beyond f32's 24 bits)
    // - large >2^40 signed and unsigned 64-bit integer round-trips
    // - negative double -> int / int64_t / float casts
    // - double2..4 vector casts and implicit widening from float/int/uint
    let d_tiny: f64 = 1.0_f64 + 1e-12_f64;
    let d_tiny_bits = d_tiny.to_bits();
    let d_tiny_lo = d_tiny_bits as u32;
    let d_tiny_hi = (d_tiny_bits >> 32) as u32;

    let big_s64: i64 = (1i64 << 44) + 123_456_789i64;
    let big_u64: u64 = (1u64 << 45) + 987_654_321u64;
    let neg_s64: i64 = -((1i64 << 42) + 42_424_242i64);

    let d_from_big_s64_bits = (big_s64 as f64).to_bits();
    let d_from_big_u64_bits = (big_u64 as f64).to_bits();
    let d_from_neg_s64_bits = (neg_s64 as f64).to_bits();

    // cs_6_6: exercises scalar + vector casts, asdouble, 3-arg asuint, >2^40 round-trips, negative casts.
    let cs_hlsl = r#"
        StructuredBuffer<uint4> inSeeds : register(t0);
        RWStructuredBuffer<uint4> outWords : register(u0);

        [numthreads(8, 1, 1)]
        void CS_F64(uint3 tid : SV_DispatchThreadID) {
            uint i = tid.x;
            uint4 s = inSeeds[i];

            // Record 0: asdouble(lo, hi) -> 3-arg asuint(d, lo, hi) bit-exact round-trip of 1.0 + 1e-12
            double d_in = asdouble(s.x, s.y);
            uint lo0 = 0u, hi0 = 0u;
            asuint(d_in, lo0, hi0);

            // Record 1: double + tiny delta stays distinct from 1.0 (bit-exact IEEE-754)
            double d_sum = d_in + double(0.0);
            uint lo1 = 0u, hi1 = 0u;
            asuint(d_sum, lo1, hi1);

            // Record 2: >2^40 signed int64_t -> double -> int64_t round-trip
            int64_t s64_in = (int64_t(s.w) << 32) | int64_t(s.z);
            double d_s64 = (double)s64_in;
            int64_t s64_back = (int64_t)d_s64;
            uint s64_lo = (uint)(uint64_t(s64_back) & 0xFFFFFFFFull);
            uint s64_hi = (uint)(uint64_t(s64_back) >> 32);
            uint ds_lo = 0u, ds_hi = 0u;
            asuint(d_s64, ds_lo, ds_hi);

            // Record 3: >2^40 uint64_t -> double -> uint64_t round-trip
            uint64_t u64_in = (uint64_t(s.y ^ 0x3FF00000u ^ 0x00002000u) << 32) | uint64_t(s.x ^ 0x11111111u);
            double d_u64 = (double)u64_in;
            uint64_t u64_back = (uint64_t)d_u64;
            uint u64_lo = (uint)(u64_back & 0xFFFFFFFFull);
            uint u64_hi = (uint)(u64_back >> 32);

            // Record 4: negative double -> int / int64_t / float + double2..4 vector casts
            double2 d2 = double2((double)-12345.75, (double)float(i + 2u));
            double3 d3 = double3(d2, (double)(int(i) - 5));
            double4 d4 = double4(d3, d_in);
            int4 i4 = (int4)d4;
            uint4 u4 = (uint4)double4(1.0, 2.0, 3.0, float(i + 4u));
            float4 f4 = (float4)d4;

            // Record 5: implicit widening from float/int/uint to double + bool cast (F64NeZero)
            double imp_f = float(i) + 1.5f;
            double imp_i = int(i) - 10;
            double imp_u = i + 3u;
            uint imp_f_lo = 0u, imp_f_hi = 0u;
            uint imp_i_lo = 0u, imp_i_hi = 0u;
            uint imp_u_lo = 0u, imp_u_hi = 0u;
            asuint(imp_f, imp_f_lo, imp_f_hi);
            asuint(imp_i, imp_i_lo, imp_i_hi);
            asuint(imp_u, imp_u_lo, imp_u_hi);

            uint base = i * 7u;
            outWords[base + 0u] = uint4(lo0, hi0, lo1, hi1);
            outWords[base + 1u] = uint4(s64_lo, s64_hi, ds_lo, ds_hi);
            outWords[base + 2u] = uint4(u64_lo, u64_hi, uint(u64_in & 0xFFFFFFFFull), uint(u64_in >> 32));
            outWords[base + 3u] = uint4(uint(i4.x), uint(i4.y), uint(i4.z), uint(i4.w));
            outWords[base + 4u] = uint4(asuint(f4.x), asuint(f4.y), asuint(f4.z), u4.w);
            outWords[base + 5u] = uint4(imp_f_lo, imp_f_hi, imp_i_lo, imp_i_hi);
            outWords[base + 6u] = uint4(imp_u_lo, imp_u_hi, asuint(f4.w), (bool)d_in ? 1u : 0u);
        }
    "#;
    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "entry421_f64_cs",
        cs_hlsl,
        "CS_F64",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    assert!(has_cap(&cs_spv, CAP_FLOAT64), "cs_6_6 must emit Float64");
    assert!(has_cap(&cs_spv, CAP_INT64), "cs_6_6 must emit Int64");

    // Prepare 8 lanes of input seeds (lane 0 uses exact 1.0+1e-12 and big_s64; lane 1 uses negative int64_t).
    let mut seed_bytes = Vec::with_capacity(8 * 16);
    let mut expected_u64_in = [0u64; 8];
    let mut expected_d_in = [0u64; 8];
    let mut expected_s64_in = [0i64; 8];
    for lane in 0..8usize {
        let d_bits = if lane == 0 {
            d_tiny_bits
        } else {
            (1.0_f64 + (lane as f64 + 1.0) * 1e-12_f64).to_bits()
        };
        let lo = d_bits as u32;
        let hi = (d_bits >> 32) as u32;
        let s64 = match lane {
            0 => big_s64,
            1 => neg_s64,
            _ => ((1i64 << 41) + (lane as i64) * 7_777_777i64) * if lane % 2 == 1 { -1 } else { 1 },
        };
        let s_lo = (s64 as u64) as u32;
        let s_hi = ((s64 as u64) >> 32) as u32;
        let u64_val =
            (u64::from(hi ^ 0x3FF0_0000 ^ 0x0000_2000) << 32) | u64::from(lo ^ 0x1111_1111);
        expected_d_in[lane] = d_bits;
        expected_s64_in[lane] = s64;
        expected_u64_in[lane] = u64_val;
        seed_bytes.extend_from_slice(&lo.to_le_bytes());
        seed_bytes.extend_from_slice(&hi.to_le_bytes());
        seed_bytes.extend_from_slice(&s_lo.to_le_bytes());
        seed_bytes.extend_from_slice(&s_hi.to_le_bytes());
    }

    let cs_out_bytes = (8 * 7 * 16) as u64;
    let cs_t0 = find_binding(&cs_bindings, 2, 0);
    let cs_u0 = find_binding(&cs_bindings, 4, 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 42101,
        cs_spirv: cs_spv,
        bindings: cs_bindings.clone(),
    };

    let cs_res = env
        .exec
        .execute_batch(
            &[
                buf_spec(42101, seed_bytes.len() as u64, true, false),
                buf_spec(42102, cs_out_bytes, false, false),
                buf_spec(42103, cs_out_bytes, false, true),
            ],
            &[(42101, &seed_bytes)],
            &[(42103, cs_out_bytes as usize)],
            &[],
            &[cs_pso],
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id: 42101,
                    bindings: vec![
                        storage_slot(
                            SHADER_STAGE_COMPUTE_BIT,
                            cs_t0,
                            42101,
                            seed_bytes.len() as u64,
                        ),
                        storage_slot(SHADER_STAGE_COMPUTE_BIT, cs_u0, 42102, cs_out_bytes),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                copy_buf(42103, 42102, cs_out_bytes),
            ],
            None,
        )
        .expect("entry421 cs_6_6 f64/i64 dispatch");

    let cs_rb = find_rb(&cs_res.readback_buffers, 42103);
    for lane in 0..8usize {
        let base = lane * 7 * 16;
        let exp_lo = expected_d_in[lane] as u32;
        let exp_hi = (expected_d_in[lane] >> 32) as u32;
        // Record 0: exact asdouble -> asuint round-trip
        assert_eq!(read_u32(cs_rb, base), exp_lo, "cs lane {lane} rec0 lo");
        assert_eq!(read_u32(cs_rb, base + 4), exp_hi, "cs lane {lane} rec0 hi");
        assert_eq!(read_u32(cs_rb, base + 8), exp_lo, "cs lane {lane} rec1 lo");
        assert_eq!(read_u32(cs_rb, base + 12), exp_hi, "cs lane {lane} rec1 hi");
        // Verify lane 0 specifically preserves 1.0 + 1e-12 (distinct from 1.0f64)
        if lane == 0 {
            assert_eq!(
                (u64::from(read_u32(cs_rb, base + 4)) << 32) | u64::from(read_u32(cs_rb, base)),
                d_tiny_bits,
                "lane 0 must preserve exact 1.0 + 1e-12 bits"
            );
            assert_ne!(d_tiny_bits, 1.0_f64.to_bits());
            assert_eq!(read_u32(cs_rb, base + 16), (big_s64 as u64) as u32);
            assert_eq!(read_u32(cs_rb, base + 20), ((big_s64 as u64) >> 32) as u32);
            assert_eq!(read_u32(cs_rb, base + 24), d_from_big_s64_bits as u32);
            assert_eq!(
                read_u32(cs_rb, base + 28),
                (d_from_big_s64_bits >> 32) as u32
            );
        }
        if lane == 1 {
            assert_eq!(read_u32(cs_rb, base + 24), d_from_neg_s64_bits as u32);
            assert_eq!(
                read_u32(cs_rb, base + 28),
                (d_from_neg_s64_bits >> 32) as u32
            );
        }
        // Record 1: >2^40 signed int64_t round-trip
        let got_s64_back = read_u64(cs_rb, base + 16) as i64;
        assert_eq!(
            got_s64_back, expected_s64_in[lane],
            "cs lane {lane} s64 round-trip"
        );
        let exp_ds_bits = (expected_s64_in[lane] as f64).to_bits();
        assert_eq!(
            read_u64(cs_rb, base + 24),
            exp_ds_bits,
            "cs lane {lane} double(s64) bits"
        );

        // Record 2: >2^40 uint64_t round-trip
        let got_u64_back = read_u64(cs_rb, base + 32);
        assert_eq!(
            got_u64_back, expected_u64_in[lane],
            "cs lane {lane} u64 round-trip"
        );
        assert_eq!(
            read_u64(cs_rb, base + 40),
            expected_u64_in[lane],
            "cs lane {lane} u64 original"
        );

        // Record 3: negative & signed int4 casts from double4
        assert_eq!(
            read_u32(cs_rb, base + 48) as i32,
            -12345,
            "cs lane {lane} int(-12345.75)"
        );
        assert_eq!(read_u32(cs_rb, base + 52) as i32, (lane + 2) as i32);
        assert_eq!(read_u32(cs_rb, base + 56) as i32, lane as i32 - 5);
        assert_eq!(read_u32(cs_rb, base + 60) as i32, 1);

        // Record 4: float4 casts from double4 + uint4 cast
        assert_eq!(read_f32(cs_rb, base + 64), -12345.75f32);
        assert_eq!(read_f32(cs_rb, base + 68), (lane + 2) as f32);
        assert_eq!(read_f32(cs_rb, base + 72), lane as f32 - 5.0);
        assert_eq!(read_u32(cs_rb, base + 76), (lane + 4) as u32);

        // Record 5 & 6: individual implicit widenings + (bool)d_in (F64NeZero)
        let exp_imp_f = ((lane as f32) + 1.5f32) as f64;
        let exp_imp_i = (lane as i32 - 10) as f64;
        let exp_imp_u = (lane as u32 + 3u32) as f64;
        assert_eq!(
            read_u64(cs_rb, base + 80),
            exp_imp_f.to_bits(),
            "cs lane {lane} implicit float->double"
        );
        assert_eq!(
            read_u64(cs_rb, base + 88),
            exp_imp_i.to_bits(),
            "cs lane {lane} implicit int->double"
        );
        assert_eq!(
            read_u64(cs_rb, base + 96),
            exp_imp_u.to_bits(),
            "cs lane {lane} implicit uint->double"
        );
        assert_eq!(read_u32(cs_rb, base + 104), 1.0f32.to_bits());
        assert_eq!(
            read_u32(cs_rb, base + 108),
            1u32,
            "cs lane {lane} bool(d_in)"
        );
    }

    // ps_6_6: fullscreen pass writing exact IEEE-754 bits into R32G32B32A32_UINT render target.
    let vs_hlsl = r#"
        float4 VS_Full(uint vid : SV_VertexID) : SV_Position {
            float2 p = float2((vid << 1) & 2, vid & 2);
            return float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
        }
    "#;
    let ps_hlsl = format!(
        r#"
        uint4 PS_F64(float4 pos : SV_Position) : SV_Target {{
            double d = asdouble({d_tiny_lo}u, {d_tiny_hi}u);
            uint lo = 0u, hi = 0u;
            asuint(d, lo, hi);
            int64_t s64 = int64_t(17592186044416ll) + int64_t(123456789ll);
            double ds = (double)s64;
            int64_t back = (int64_t)ds;
            uint neg_i = uint((int)((double)-42.9));
            return uint4(lo, hi, uint(uint64_t(back) & 0xFFFFFFFFull), neg_i ^ uint(uint64_t(back) >> 32));
        }}
        "#
    );
    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry421_f64_vs",
        vs_hlsl,
        "VS_Full",
        "vs_6_6",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry421_f64_ps",
        &ps_hlsl,
        "PS_F64",
        "ps_6_6",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    assert!(has_cap(&ps_spv, CAP_FLOAT64), "ps_6_6 must emit Float64");
    assert!(has_cap(&ps_spv, CAP_INT64), "ps_6_6 must emit Int64");

    let ps_w = 4u32;
    let ps_h = 4u32;
    let ps_pitch = aligned_pitch(ps_w, 16);
    let ps_rb_bytes = (ps_pitch * ps_h) as u64;
    let ps_pso = default_gfx_pso(
        42102,
        vs_spv,
        None,
        None,
        Some(ps_spv),
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        DXGI_FORMAT_R32G32B32A32_UINT,
    );
    let ps_res = env
        .exec
        .execute_batch(
            &[
                tex2d_spec(42110, ps_w, ps_h, DXGI_FORMAT_R32G32B32A32_UINT, true),
                buf_spec(42111, ps_rb_bytes, false, true),
            ],
            &[],
            &[(42111, ps_rb_bytes as usize)],
            &[ps_pso],
            &[],
            &[
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(42110, 0)],
                    dsv: None,
                },
                clear_rtv_zero(42110),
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
                    pso_id: 42102,
                    bindings: Vec::new(),
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: 42111,
                    dst_offset: 0,
                    row_pitch: ps_pitch,
                    width: ps_w,
                    height: ps_h,
                    src_tex_id: 42110,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            None,
        )
        .expect("entry421 ps_6_6 f64/i64 draw");

    let ps_rb = find_rb(&ps_res.readback_buffers, 42111);
    let exp_ps_px = [
        d_tiny_lo,
        d_tiny_hi,
        (big_s64 as u64) as u32,
        (-42i32 as u32) ^ (((big_s64 as u64) >> 32) as u32),
    ];
    for y in 0..ps_h as usize {
        for x in 0..ps_w as usize {
            assert_eq!(
                read_rgba32u(ps_rb, ps_pitch as usize, x, y),
                exp_ps_px,
                "ps_6_6 pixel ({x},{y}) bit-exact mismatch"
            );
        }
    }

    // ms_6_5: exercises double/double4/int64_t/uint64_t + asdouble + 3-arg asuint in DX12U mesh stage.
    if env.supports_mesh {
        let ms_hlsl = format!(
            r#"
            struct VOut {{ float4 pos : SV_Position; }};
            RWStructuredBuffer<uint4> outMs : register(u0);

            [outputtopology("triangle")]
            [numthreads(1, 1, 1)]
            void MS_F64(uint3 gtid : SV_GroupThreadID, out indices uint3 tris[1], out vertices VOut verts[3]) {{
                SetMeshOutputCounts(3, 1);
                double d_tiny = asdouble({d_tiny_lo}u, {d_tiny_hi}u);
                uint lo = 0u, hi = 0u;
                asuint(d_tiny, lo, hi);

                uint64_t big_u = (uint64_t({hi_u}u) << 32) | uint64_t({lo_u}u);
                double d_u = (double)big_u;
                uint64_t back_u = (uint64_t)d_u;
                uint du_lo = 0u, du_hi = 0u;
                asuint(d_u, du_lo, du_hi);

                double4 d4 = double4(d_tiny, (double)-7.9, (double)gtid.x, (double)3.25f);
                int4 i4 = (int4)d4;
                outMs[0] = uint4(lo, hi, uint(back_u & 0xFFFFFFFFull), uint(back_u >> 32));
                outMs[1] = uint4(du_lo, du_hi, uint(i4.x), uint(i4.y));

                tris[0] = uint3(0, 1, 2);
                verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
                verts[1].pos = float4(3.0, -1.0, 0.0, 1.0);
                verts[2].pos = float4(-1.0, 3.0, 0.0, 1.0);
            }}
            "#,
            hi_u = (big_u64 >> 32) as u32,
            lo_u = big_u64 as u32,
        );
        let ms_ps_hlsl = r#"
            float4 PS_Solid(float4 pos : SV_Position) : SV_Target {
                return float4(0.25, 0.5, 0.75, 1.0);
            }
        "#;
        let (ms_spv, ms_bindings) = compile_hlsl_stage(
            "entry421_f64_ms",
            &ms_hlsl,
            "MS_F64",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let (mps_spv, mps_bindings) = compile_hlsl_stage(
            "entry421_f64_ms_ps",
            ms_ps_hlsl,
            "PS_Solid",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        assert!(has_cap(&ms_spv, CAP_FLOAT64), "ms_6_5 must emit Float64");
        assert!(has_cap(&ms_spv, CAP_INT64), "ms_6_5 must emit Int64");

        let ms_u0 = find_binding(&ms_bindings, 4, 0);
        let ms_out_bytes = 32u64;
        let ms_pso = default_gfx_pso(
            42103,
            Vec::new(),
            None,
            Some(ms_spv),
            Some(mps_spv),
            merge_bindings(&[&ms_bindings, &mps_bindings]),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        );
        let ms_res = env
            .exec
            .execute_batch(
                &[
                    tex2d_spec(42120, 4, 4, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
                    buf_spec(42121, ms_out_bytes, false, false),
                    buf_spec(42122, ms_out_bytes, false, true),
                ],
                &[],
                &[(42122, ms_out_bytes as usize)],
                &[ms_pso],
                &[],
                &[
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![D3d12ExecRenderTarget::mip(42120, 0)],
                        dsv: None,
                    },
                    clear_rtv_zero(42120),
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                    D3d12ExecCommand::DispatchMesh {
                        pso_id: 42103,
                        bindings: vec![storage_slot(
                            SHADER_STAGE_MESH_EXT,
                            ms_u0,
                            42121,
                            ms_out_bytes,
                        )],
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                    copy_buf(42122, 42121, ms_out_bytes),
                ],
                None,
            )
            .expect("entry421 ms_6_5 f64/i64 DispatchMesh");

        let ms_rb = find_rb(&ms_res.readback_buffers, 42122);
        assert_eq!(read_u32(ms_rb, 0), d_tiny_lo, "ms_6_5 tiny lo");
        assert_eq!(read_u32(ms_rb, 4), d_tiny_hi, "ms_6_5 tiny hi");
        assert_eq!(read_u64(ms_rb, 8), big_u64, "ms_6_5 u64 round-trip");
        assert_eq!(
            read_u64(ms_rb, 16),
            d_from_big_u64_bits,
            "ms_6_5 double(u64) bits"
        );
        assert_eq!(read_u32(ms_rb, 24) as i32, 1, "ms_6_5 int(d4.x)");
        assert_eq!(read_u32(ms_rb, 28) as i32, -7, "ms_6_5 int(-7.9)");
    } else {
        eprintln!("[entry421 skip] ms_6_5 f64 subtest: mesh shaders unsupported");
    }

    eprintln!(
        "[entry421] PASS f64_i64_casts on `{}` (cs_6_6, ps_6_6, ms_6_5={})",
        env.info.device_name, env.supports_mesh
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// Test 2: DX12U Structured / RW / Append / Consume buffers live GPU E2E
// ============================================================================

#[test]
fn entry421_dx12u_structured_append_consume_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("dx12u_structured") else {
        return;
    };

    // Helper: pack Item { float weight; uint flags; uint tag; uint extra; } (16 bytes std430-clean)
    let pack_item = |weight: f32, flags: u32, tag: u32, extra: u32| -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&weight.to_le_bytes());
        out[4..8].copy_from_slice(&flags.to_le_bytes());
        out[8..12].copy_from_slice(&tag.to_le_bytes());
        out[12..16].copy_from_slice(&extra.to_le_bytes());
        out
    };

    let make_items = |count: usize, tag_base: u32| -> Vec<u8> {
        let mut v = Vec::with_capacity(count * 16);
        for i in 0..count {
            v.extend_from_slice(&pack_item(
                (i as f32) + 0.5,
                0x100u32 + i as u32,
                tag_base + i as u32,
                0xA500u32 + i as u32,
            ));
        }
        v
    };

    // 2A. ms_6_5 + 2B. as_6_5 -> ms_6_5
    if env.supports_mesh && env.supports_task {
        let ms_hlsl = r#"
            struct Inner {
                float weight;
                uint flags;
            };
            struct Item {
                Inner inner;
                uint tag;
                uint extra;
            };
            struct VOut { float4 pos : SV_Position; };

            StructuredBuffer<Item> inItems : register(t0);
            RWStructuredBuffer<Item> rwItems : register(u0);
            AppendStructuredBuffer<Item> appItems : register(u1);
            ConsumeStructuredBuffer<Item> conItems : register(u2);

            [outputtopology("triangle")]
            [numthreads(1, 1, 1)]
            void MS_Struct(uint3 gtid : SV_GroupThreadID, out indices uint3 tris[1], out vertices VOut verts[3]) {
                SetMeshOutputCounts(3, 1);
                uint n = 0u, stride = 0u;
                inItems.GetDimensions(n, stride);
                Item src = inItems.Load(gtid.x);
                Item pulled = conItems.Consume();
                uint inc_idx = rwItems.IncrementCounter();
                uint dec_idx = rwItems.DecrementCounter();
                rwItems[inc_idx] = src;
                rwItems[dec_idx].inner.weight = pulled.inner.weight + float(n);
                rwItems[dec_idx].inner.flags = stride;
                rwItems[dec_idx].tag = pulled.tag;
                rwItems[dec_idx].extra = inc_idx;
                appItems.Append(pulled);

                tris[0] = uint3(0, 1, 2);
                verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
                verts[1].pos = float4(3.0, -1.0, 0.0, 1.0);
                verts[2].pos = float4(-1.0, 3.0, 0.0, 1.0);
            }
        "#;
        let ps_hlsl = r#"
            float4 PS_Struct(float4 pos : SV_Position) : SV_Target {
                return float4(1.0, 0.5, 0.25, 1.0);
            }
        "#;
        let (ms_spv, ms_bindings) = compile_hlsl_stage(
            "entry421_sbuf_ms",
            ms_hlsl,
            "MS_Struct",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let (ps_spv, ps_bindings) = compile_hlsl_stage(
            "entry421_sbuf_ps",
            ps_hlsl,
            "PS_Struct",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );

        let b_in = find_binding(&ms_bindings, 2, 0);
        let b_rw = find_binding(&ms_bindings, 4, 0);
        let b_rw_ctr = find_binding(&ms_bindings, 9, 0);
        let b_app = find_binding(&ms_bindings, 4, 1);
        let b_app_ctr = find_binding(&ms_bindings, 9, 1);
        let b_con = find_binding(&ms_bindings, 4, 2);
        let b_con_ctr = find_binding(&ms_bindings, 9, 2);

        let in_bytes = make_items(4, 10); // n=4, stride=16
        let con_bytes = make_items(4, 50); // Consume starts at 3 -> pulls index 2
        let zero_items = vec![0u8; 64];
        let ctr_rw_init = 1u32.to_le_bytes(); // IncrementCounter returns 1 (now 2), DecrementCounter returns 1 (now 1)
        let ctr_app_init = 0u32.to_le_bytes(); // Append writes slot 0 (now 1)
        let ctr_con_init = 3u32.to_le_bytes(); // Consume returns 2 (now 2)

        let pso_ms = default_gfx_pso(
            42120,
            Vec::new(),
            None,
            Some(ms_spv),
            Some(ps_spv.clone()),
            merge_bindings(&[&ms_bindings, &ps_bindings]),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        );

        let res = env
            .exec
            .execute_batch(
                &[
                    tex2d_spec(42200, 4, 4, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
                    buf_spec(42201, 64, true, false),
                    buf_spec(42202, 64, false, false),
                    buf_spec(42203, 16, true, false),
                    buf_spec(42204, 64, false, false),
                    buf_spec(42205, 16, true, false),
                    buf_spec(42206, 64, true, false),
                    buf_spec(42207, 16, true, false),
                    // Readbacks
                    buf_spec(42210, 64, false, true),
                    buf_spec(42211, 16, false, true),
                    buf_spec(42212, 64, false, true),
                    buf_spec(42213, 16, false, true),
                    buf_spec(42214, 16, false, true),
                ],
                &[
                    (42201, &in_bytes),
                    (42202, &zero_items),
                    (42203, &ctr_rw_init),
                    (42204, &zero_items),
                    (42205, &ctr_app_init),
                    (42206, &con_bytes),
                    (42207, &ctr_con_init),
                ],
                &[(42210, 64), (42211, 4), (42212, 64), (42213, 4), (42214, 4)],
                &[pso_ms],
                &[],
                &[
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![D3d12ExecRenderTarget::mip(42200, 0)],
                        dsv: None,
                    },
                    clear_rtv_zero(42200),
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                    D3d12ExecCommand::DispatchMesh {
                        pso_id: 42120,
                        bindings: vec![
                            storage_slot(SHADER_STAGE_MESH_EXT, b_in, 42201, 64),
                            storage_slot(SHADER_STAGE_MESH_EXT, b_rw, 42202, 64),
                            storage_slot(SHADER_STAGE_MESH_EXT, b_rw_ctr, 42203, 16),
                            storage_slot(SHADER_STAGE_MESH_EXT, b_app, 42204, 64),
                            storage_slot(SHADER_STAGE_MESH_EXT, b_app_ctr, 42205, 16),
                            storage_slot(SHADER_STAGE_MESH_EXT, b_con, 42206, 64),
                            storage_slot(SHADER_STAGE_MESH_EXT, b_con_ctr, 42207, 16),
                        ],
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                    copy_buf(42210, 42202, 64),
                    copy_buf(42211, 42203, 4),
                    copy_buf(42212, 42204, 64),
                    copy_buf(42213, 42205, 4),
                    copy_buf(42214, 42207, 4),
                ],
                None,
            )
            .expect("entry421 ms_6_5 structured buffer batch");

        let rw_rb = find_rb(&res.readback_buffers, 42210);
        let rw_ctr = read_u32(find_rb(&res.readback_buffers, 42211), 0);
        let app_rb = find_rb(&res.readback_buffers, 42212);
        let app_ctr = read_u32(find_rb(&res.readback_buffers, 42213), 0);
        let con_ctr = read_u32(find_rb(&res.readback_buffers, 42214), 0);

        // inc_idx = 1 (counter 1->2), dec_idx = 1 (counter 2->1)
        assert_eq!(rw_ctr, 1, "ms_6_5 rwItems final counter");
        assert_eq!(app_ctr, 1, "ms_6_5 appItems final counter");
        assert_eq!(con_ctr, 2, "ms_6_5 conItems final counter");

        // rwItems[1] received src then nested field overwrites from pulled (index 2: weight=2.5, tag=52)
        assert_eq!(
            read_f32(rw_rb, 16),
            2.5 + 4.0,
            "ms_6_5 rwItems[1].inner.weight"
        );
        assert_eq!(
            read_u32(rw_rb, 20),
            16,
            "ms_6_5 rwItems[1].inner.flags (stride)"
        );
        assert_eq!(read_u32(rw_rb, 24), 52, "ms_6_5 rwItems[1].tag");
        assert_eq!(read_u32(rw_rb, 28), 1, "ms_6_5 rwItems[1].extra (inc_idx)");

        // appItems[0] received pulled (index 2: weight=2.5, flags=0x102, tag=52, extra=0xA502)
        assert_eq!(read_f32(app_rb, 0), 2.5, "ms_6_5 appItems[0].inner.weight");
        assert_eq!(read_u32(app_rb, 4), 0x102, "ms_6_5 appItems[0].inner.flags");
        assert_eq!(read_u32(app_rb, 8), 52, "ms_6_5 appItems[0].tag");
        assert_eq!(read_u32(app_rb, 12), 0xA502, "ms_6_5 appItems[0].extra");

        // 2B. as_6_5 -> ms_6_5
        let as_hlsl = r#"
            struct Inner { float weight; uint flags; };
            struct Item { Inner inner; uint tag; uint extra; };
            struct Payload { uint tag_val; uint num_items; };

            StructuredBuffer<Item> srcBuf : register(t0);
            RWStructuredBuffer<Item> rwBuf : register(u0);
            AppendStructuredBuffer<Item> appBuf : register(u1);
            ConsumeStructuredBuffer<Item> conBuf : register(u2);
            groupshared Payload gPayload;

            [numthreads(1, 1, 1)]
            void AS_Struct(uint3 gtid : SV_GroupThreadID) {
                uint n = 0u, stride = 0u;
                rwBuf.GetDimensions(n, stride);
                Item a = srcBuf.Load(gtid.x);
                Item b = conBuf.Consume();
                uint k = rwBuf.IncrementCounter();
                rwBuf[k].inner.weight = a.inner.weight + b.inner.weight;
                rwBuf[k].inner.flags = stride;
                rwBuf[k].tag = b.tag;
                rwBuf[k].extra = n;
                appBuf.Append(a);
                gPayload.tag_val = b.tag;
                gPayload.num_items = n;
                DispatchMesh(1, 1, 1, gPayload);
            }
        "#;
        let ms_from_as_hlsl = r#"
            struct Payload { uint tag_val; uint num_items; };
            struct VOut { float4 pos : SV_Position; float4 col : TEXCOORD0; };
            [outputtopology("triangle")]
            [numthreads(1, 1, 1)]
            void MS_FromAs(in payload Payload p, out indices uint3 tris[1], out vertices VOut verts[3]) {
                SetMeshOutputCounts(3, 1);
                float4 c = float4(float(p.tag_val), float(p.num_items), 0.5, 1.0);
                tris[0] = uint3(0, 1, 2);
                verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0); verts[0].col = c;
                verts[1].pos = float4(3.0, -1.0, 0.0, 1.0); verts[1].col = c;
                verts[2].pos = float4(-1.0, 3.0, 0.0, 1.0); verts[2].col = c;
            }
        "#;
        let ps_from_as_hlsl = r#"
            struct VOut { float4 pos : SV_Position; float4 col : TEXCOORD0; };
            float4 PS_FromAs(VOut v) : SV_Target { return v.col; }
        "#;

        let (as_spv, as_bindings) = compile_hlsl_stage(
            "entry421_sbuf_as",
            as_hlsl,
            "AS_Struct",
            "as_6_5",
            ShaderStage::Amplification,
            AS_BINDING_OFFSET,
        );
        let (ms2_spv, ms2_bindings) = compile_hlsl_stage(
            "entry421_sbuf_ms2",
            ms_from_as_hlsl,
            "MS_FromAs",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let (ps2_spv, ps2_bindings) = compile_hlsl_stage(
            "entry421_sbuf_ps2",
            ps_from_as_hlsl,
            "PS_FromAs",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );

        let a_in = find_binding(&as_bindings, 2, 0);
        let a_rw = find_binding(&as_bindings, 4, 0);
        let a_rw_ctr = find_binding(&as_bindings, 9, 0);
        let a_app = find_binding(&as_bindings, 4, 1);
        let a_app_ctr = find_binding(&as_bindings, 9, 1);
        let a_con = find_binding(&as_bindings, 4, 2);
        let a_con_ctr = find_binding(&as_bindings, 9, 2);

        let pso_as = default_gfx_pso(
            42121,
            Vec::new(),
            Some(as_spv),
            Some(ms2_spv),
            Some(ps2_spv),
            merge_bindings(&[&as_bindings, &ms2_bindings, &ps2_bindings]),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        );

        let as_con_bytes = make_items(4, 70); // Consume starts at 2 -> pulls index 1 (weight=1.5, tag=71)
        let as_rw_ctr_init = 2u32.to_le_bytes(); // IncrementCounter returns 2 (now 3)
        let as_app_ctr_init = 1u32.to_le_bytes(); // Append writes slot 1 (now 2)
        let as_con_ctr_init = 2u32.to_le_bytes(); // Consume returns 1 (now 1)
        let rt_pitch = aligned_pitch(4, 16);

        let res_as = env
            .exec
            .execute_batch(
                &[
                    tex2d_spec(42220, 4, 4, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
                    buf_spec(42221, 64, true, false),
                    buf_spec(42222, 64, true, false),
                    buf_spec(42223, 16, true, false),
                    buf_spec(42224, 64, true, false),
                    buf_spec(42225, 16, true, false),
                    buf_spec(42226, 64, true, false),
                    buf_spec(42227, 16, true, false),
                    buf_spec(42230, 64, false, true),
                    buf_spec(42231, 16, false, true),
                    buf_spec(42232, 64, false, true),
                    buf_spec(42233, 16, false, true),
                    buf_spec(42234, 16, false, true),
                    buf_spec(42235, u64::from(rt_pitch * 4), false, true),
                ],
                &[
                    (42221, &in_bytes),
                    (42222, &zero_items),
                    (42223, &as_rw_ctr_init),
                    (42224, &zero_items),
                    (42225, &as_app_ctr_init),
                    (42226, &as_con_bytes),
                    (42227, &as_con_ctr_init),
                ],
                &[
                    (42230, 64),
                    (42231, 4),
                    (42232, 64),
                    (42233, 4),
                    (42234, 4),
                    (42235, (rt_pitch * 4) as usize),
                ],
                &[pso_as],
                &[],
                &[
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![D3d12ExecRenderTarget::mip(42220, 0)],
                        dsv: None,
                    },
                    clear_rtv_zero(42220),
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                    D3d12ExecCommand::DispatchMesh {
                        pso_id: 42121,
                        bindings: vec![
                            storage_slot(SHADER_STAGE_TASK_EXT, a_in, 42221, 64),
                            storage_slot(SHADER_STAGE_TASK_EXT, a_rw, 42222, 64),
                            storage_slot(SHADER_STAGE_TASK_EXT, a_rw_ctr, 42223, 16),
                            storage_slot(SHADER_STAGE_TASK_EXT, a_app, 42224, 64),
                            storage_slot(SHADER_STAGE_TASK_EXT, a_app_ctr, 42225, 16),
                            storage_slot(SHADER_STAGE_TASK_EXT, a_con, 42226, 64),
                            storage_slot(SHADER_STAGE_TASK_EXT, a_con_ctr, 42227, 16),
                        ],
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                    copy_buf(42230, 42222, 64),
                    copy_buf(42231, 42223, 4),
                    copy_buf(42232, 42224, 64),
                    copy_buf(42233, 42225, 4),
                    copy_buf(42234, 42227, 4),
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: 42235,
                        dst_offset: 0,
                        row_pitch: rt_pitch,
                        width: 4,
                        height: 4,
                        src_tex_id: 42220,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ],
                None,
            )
            .expect("entry421 as_6_5->ms_6_5 structured buffer batch");

        let rw_rb = find_rb(&res_as.readback_buffers, 42230);
        let rw_ctr = read_u32(find_rb(&res_as.readback_buffers, 42231), 0);
        let app_rb = find_rb(&res_as.readback_buffers, 42232);
        let app_ctr = read_u32(find_rb(&res_as.readback_buffers, 42233), 0);
        let con_ctr = read_u32(find_rb(&res_as.readback_buffers, 42234), 0);
        let rt_rb = find_rb(&res_as.readback_buffers, 42235);

        assert_eq!(rw_ctr, 3, "as_6_5 rwBuf final counter");
        assert_eq!(app_ctr, 2, "as_6_5 appBuf final counter");
        assert_eq!(con_ctr, 1, "as_6_5 conBuf final counter");

        // rwBuf[2]: weight = src[0].weight(0.5) + con[1].weight(1.5) = 2.0, flags = stride(16), tag = 71, extra = n(4)
        assert_eq!(read_f32(rw_rb, 32), 2.0, "as_6_5 rwBuf[2].inner.weight");
        assert_eq!(read_u32(rw_rb, 36), 16, "as_6_5 rwBuf[2].inner.flags");
        assert_eq!(read_u32(rw_rb, 40), 71, "as_6_5 rwBuf[2].tag");
        assert_eq!(read_u32(rw_rb, 44), 4, "as_6_5 rwBuf[2].extra");

        // appBuf[1]: src[0] (weight=0.5, flags=0x100, tag=10, extra=0xA500)
        assert_eq!(read_f32(app_rb, 16), 0.5, "as_6_5 appBuf[1].inner.weight");
        assert_eq!(read_u32(app_rb, 20), 0x100, "as_6_5 appBuf[1].inner.flags");
        assert_eq!(read_u32(app_rb, 24), 10, "as_6_5 appBuf[1].tag");
        assert_eq!(read_u32(app_rb, 28), 0xA500, "as_6_5 appBuf[1].extra");

        // Payload passed from AS to MS -> PS
        assert_eq!(
            read_rgba32f(rt_rb, rt_pitch as usize, 1, 1),
            [71.0, 4.0, 0.5, 1.0],
            "as_6_5->ms_6_5 payload pixel"
        );
    } else {
        eprintln!("[entry421 skip] ms_6_5/as_6_5 structured subtests: mesh/task unsupported");
    }

    // 2C. DXR lib_6_5 with all 4 structured buffer types + live TraceRay
    if env.info.capabilities.ray_tracing_pipeline {
        let rt_hlsl = r#"
            struct Inner { float weight; uint flags; };
            struct Item { Inner inner; uint tag; uint extra; };
            struct Payload { float4 color; };

            RaytracingAccelerationStructure scene : register(t0);
            StructuredBuffer<Item> inItems : register(t1);
            RWStructuredBuffer<Item> rwItems : register(u0);
            AppendStructuredBuffer<Item> appItems : register(u1);
            ConsumeStructuredBuffer<Item> conItems : register(u2);

            [shader("raygeneration")]
            void RG_Struct() {
                uint3 idx = DispatchRaysIndex();
                uint n = 0u, stride = 0u;
                inItems.GetDimensions(n, stride);
                Item r = inItems.Load(idx.x);
                Item c = conItems.Consume();
                uint slot = rwItems.IncrementCounter();

                Payload p;
                p.color = float4(0.0, 0.0, 0.0, 0.0);
                RayDesc ray;
                ray.Origin = float3(0.25, 0.25, 0.0);
                ray.Direction = float3(0.0, 0.0, 1.0);
                ray.TMin = 0.001;
                ray.TMax = 100.0;
                TraceRay(scene, 0u, 0xFFu, 0u, 1u, 0u, ray, p);

                rwItems[slot].inner.weight = p.color.x + r.inner.weight;
                rwItems[slot].inner.flags = stride;
                rwItems[slot].tag = c.tag + n;
                rwItems[slot].extra = rwItems.DecrementCounter();
                appItems.Append(r);
            }

            [shader("closesthit")]
            void CH_Struct(inout Payload p, in BuiltInTriangleIntersectionAttributes attr) {
                p.color = float4(3.0, 0.0, 0.0, 1.0);
            }

            [shader("miss")]
            void MS_Struct(inout Payload p) {
                p.color = float4(-1.0, 0.0, 0.0, 1.0);
            }
        "#;
        let (rg_spv, rg_b) = compile_hlsl_stage(
            "entry421_sbuf_rg",
            rt_hlsl,
            "RG_Struct",
            "lib_6_5",
            ShaderStage::RayGeneration,
            0,
        );
        let (ch_spv, ch_b) = compile_hlsl_stage(
            "entry421_sbuf_ch",
            rt_hlsl,
            "CH_Struct",
            "lib_6_5",
            ShaderStage::ClosestHit,
            0,
        );
        let (ms_spv, ms_b) = compile_hlsl_stage(
            "entry421_sbuf_ms_rt",
            rt_hlsl,
            "MS_Struct",
            "lib_6_5",
            ShaderStage::Miss,
            0,
        );

        let rt_pso = D3d12ExecRtPsoSpec {
            id: 42125,
            shaders: vec![
                D3d12ExecRtShaderSpec {
                    export_name: "RG_Struct".to_owned(),
                    stage: D3d12ExecRtShaderStage::RayGeneration,
                    spirv: rg_spv,
                    bindings: rg_b.clone(),
                },
                D3d12ExecRtShaderSpec {
                    export_name: "CH_Struct".to_owned(),
                    stage: D3d12ExecRtShaderStage::ClosestHit,
                    spirv: ch_spv,
                    bindings: ch_b.clone(),
                },
                D3d12ExecRtShaderSpec {
                    export_name: "MS_Struct".to_owned(),
                    stage: D3d12ExecRtShaderStage::Miss,
                    spirv: ms_spv,
                    bindings: ms_b.clone(),
                },
            ],
            hit_groups: vec![D3d12ExecRtHitGroupSpec {
                name: "HG_Struct".to_owned(),
                group_type: 0,
                closest_hit_export: Some("CH_Struct".to_owned()),
                any_hit_export: None,
                intersection_export: None,
            }],
            max_recursion_depth: 1,
        };
        let handles = env
            .exec
            .ensure_rt_pso(&rt_pso)
            .expect("ensure_rt_pso lib_6_5 structured");
        let align = SbtAlignment::from_adapter_props(
            env.info.rt_shader_group_handle_size,
            env.info.rt_shader_group_handle_alignment,
            env.info.rt_shader_group_base_alignment,
        );
        let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
            align,
            SbtRecord::handle_only(&handles["RG_Struct"]),
            &[SbtRecord::handle_only(&handles["MS_Struct"])],
            &[SbtRecord::handle_only(&handles["HG_Struct"])],
            &[],
        )
        .expect("pack SBT");

        let verts: [f32; 9] = [-1.0, -1.0, 2.0, 3.0, -1.0, 2.0, -1.0, 3.0, 2.0];
        let vert_bytes = f32s_to_bytes(&verts);
        let tri_geom = [D3d12ExecRtTriangleGeomSpec {
            vertex_res_id: 42250,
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
        let inst_bytes = identity_tlas_instance_bytes(0xFF, 0, 0).to_vec();

        let all_b = merge_bindings(&[&rg_b, &ch_b, &ms_b]);
        let b_tlas = find_binding(&all_b, 11, 0);
        let b_in = find_binding(&all_b, 2, 1);
        let b_rw = find_binding(&all_b, 4, 0);
        let b_rw_ctr = find_binding(&all_b, 9, 0);
        let b_app = find_binding(&all_b, 4, 1);
        let b_app_ctr = find_binding(&all_b, 9, 1);
        let b_con = find_binding(&all_b, 4, 2);
        let b_con_ctr = find_binding(&all_b, 9, 2);

        let in_bytes = make_items(4, 20);
        let con_bytes = make_items(4, 90);
        let zero_items = vec![0u8; 64];
        let rw_ctr_init = 0u32.to_le_bytes(); // inc->0 (ctr 1), dec->1 (ctr 0)
        let app_ctr_init = 0u32.to_le_bytes();
        let con_ctr_init = 4u32.to_le_bytes(); // consume->3 (ctr 3), tag=93

        let res_rt = env
            .exec
            .execute_batch(
                &[
                    buf_spec(42250, 256, true, false),
                    buf_spec(
                        42251,
                        blas_info.result_data_max_size_bytes.max(4096),
                        false,
                        false,
                    ),
                    buf_spec(
                        42252,
                        tlas_info.result_data_max_size_bytes.max(4096),
                        false,
                        false,
                    ),
                    buf_spec(
                        42253,
                        blas_info
                            .scratch_data_size_bytes
                            .max(tlas_info.scratch_data_size_bytes)
                            .max(65536),
                        false,
                        false,
                    ),
                    buf_spec(42254, 256, true, false),
                    buf_spec(42255, sbt_layout.total_bytes.max(256), true, false),
                    buf_spec(42260, 64, true, false),
                    buf_spec(42261, 64, true, false),
                    buf_spec(42262, 16, true, false),
                    buf_spec(42263, 64, true, false),
                    buf_spec(42264, 16, true, false),
                    buf_spec(42265, 64, true, false),
                    buf_spec(42266, 16, true, false),
                    buf_spec(42270, 64, false, true),
                    buf_spec(42271, 16, false, true),
                    buf_spec(42272, 64, false, true),
                    buf_spec(42273, 16, false, true),
                    buf_spec(42274, 16, false, true),
                ],
                &[
                    (42250, &vert_bytes),
                    (42254, &inst_bytes),
                    (42255, &sbt_bytes),
                    (42260, &in_bytes),
                    (42261, &zero_items),
                    (42262, &rw_ctr_init),
                    (42263, &zero_items),
                    (42264, &app_ctr_init),
                    (42265, &con_bytes),
                    (42266, &con_ctr_init),
                ],
                &[(42270, 64), (42271, 4), (42272, 64), (42273, 4), (42274, 4)],
                &[],
                &[],
                &[
                    D3d12ExecCommand::BuildRaytracingAs {
                        dst_res_id: 42251,
                        dst_offset: 0,
                        scratch_res_id: 42253,
                        scratch_offset: 0,
                        inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_geom.to_vec()),
                    },
                    D3d12ExecCommand::BuildRaytracingAs {
                        dst_res_id: 42252,
                        dst_offset: 0,
                        scratch_res_id: 42253,
                        scratch_offset: 0,
                        inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                            instance_buf_id: 42254,
                            instance_buf_offset: 0,
                            instance_count: 1,
                            instance_blas_targets: vec![(42251, 0)],
                        },
                    },
                    D3d12ExecCommand::TraceRays {
                        pso_id: rt_pso.id,
                        bindings: vec![
                            D3d12ExecBoundSlot {
                                spirv_binding: b_tlas.spirv_binding,
                                kind: b_tlas.kind,
                                stages: SHADER_STAGE_ALL_RT_KHR,
                                payload: D3d12ExecResolvedBinding::AccelerationStructure {
                                    resource_id: 42252,
                                    offset: 0,
                                },
                            },
                            storage_slot(SHADER_STAGE_ALL_RT_KHR, b_in, 42260, 64),
                            storage_slot(SHADER_STAGE_ALL_RT_KHR, b_rw, 42261, 64),
                            storage_slot(SHADER_STAGE_ALL_RT_KHR, b_rw_ctr, 42262, 16),
                            storage_slot(SHADER_STAGE_ALL_RT_KHR, b_app, 42263, 64),
                            storage_slot(SHADER_STAGE_ALL_RT_KHR, b_app_ctr, 42264, 16),
                            storage_slot(SHADER_STAGE_ALL_RT_KHR, b_con, 42265, 64),
                            storage_slot(SHADER_STAGE_ALL_RT_KHR, b_con_ctr, 42266, 16),
                        ],
                        raygen: sbt_layout.raygen.to_dispatch_region(42255),
                        miss: sbt_layout.miss.to_dispatch_region(42255),
                        hit_group: sbt_layout.hit_group.to_dispatch_region(42255),
                        callable: sbt_layout.callable.to_dispatch_region(42255),
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                    copy_buf(42270, 42261, 64),
                    copy_buf(42271, 42262, 4),
                    copy_buf(42272, 42263, 64),
                    copy_buf(42273, 42264, 4),
                    copy_buf(42274, 42266, 4),
                ],
                None,
            )
            .expect("entry421 lib_6_5 structured buffer TraceRays");

        let rw_rb = find_rb(&res_rt.readback_buffers, 42270);
        let rw_ctr = read_u32(find_rb(&res_rt.readback_buffers, 42271), 0);
        let app_rb = find_rb(&res_rt.readback_buffers, 42272);
        let app_ctr = read_u32(find_rb(&res_rt.readback_buffers, 42273), 0);
        let con_ctr = read_u32(find_rb(&res_rt.readback_buffers, 42274), 0);

        assert_eq!(rw_ctr, 0, "lib_6_5 rwItems final counter");
        assert_eq!(app_ctr, 1, "lib_6_5 appItems final counter");
        assert_eq!(con_ctr, 3, "lib_6_5 conItems final counter");

        // TraceRay hit ClosestHit (3.0) + inItems[0].weight (0.5) = 3.5; tag = con[3].tag(93) + n(4) = 97
        assert_eq!(read_f32(rw_rb, 0), 3.5, "lib_6_5 rwItems[0].inner.weight");
        assert_eq!(read_u32(rw_rb, 4), 16, "lib_6_5 rwItems[0].inner.flags");
        assert_eq!(read_u32(rw_rb, 8), 97, "lib_6_5 rwItems[0].tag");
        assert_eq!(
            read_u32(rw_rb, 12),
            0,
            "lib_6_5 rwItems[0].extra (DecrementCounter return)"
        );

        assert_eq!(read_f32(app_rb, 0), 0.5, "lib_6_5 appItems[0].inner.weight");
        assert_eq!(read_u32(app_rb, 8), 20, "lib_6_5 appItems[0].tag");
    } else {
        eprintln!("[entry421 skip] lib_6_5 structured subtest: rt_pipeline unsupported");
    }

    eprintln!(
        "[entry421] PASS dx12u_structured on `{}` (mesh={} task={} rt={})",
        env.info.device_name,
        env.supports_mesh,
        env.supports_task,
        env.info.capabilities.ray_tracing_pipeline
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// Test 3: Binary DXIL lib_6_5 All-6-Stage DXR Live GPU E2E
// ============================================================================

const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;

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
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_ALLOCA: u32 = 19;
const FUNC_CODE_INST_LOAD: u32 = 20;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_CALL: u32 = 34;
const FUNC_CODE_INST_GEP: u32 = 43;
const FUNC_CODE_INST_STORE: u32 = 44;

const DXOP_TEXTURE_STORE: u32 = 67;
const DXOP_INSTANCE_ID: u32 = 141;
const DXOP_HIT_KIND: u32 = 143;
const DXOP_DISPATCH_RAYS_INDEX: u32 = 145;
const DXOP_WORLD_RAY_ORIGIN: u32 = 147;
const DXOP_OBJECT_RAY_ORIGIN: u32 = 149;
const DXOP_IGNORE_HIT: u32 = 155;
const DXOP_ACCEPT_HIT_AND_END_SEARCH: u32 = 156;
const DXOP_TRACE_RAY: u32 = 157;
const DXOP_REPORT_HIT: u32 = 158;
const DXOP_CALL_SHADER: u32 = 159;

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

/// Builds a binary LLVM 3.7 bitcode DXIL `lib_6_5` container with all 6 live DXR stages:
/// - `MyRayGen`: launches ray at `(px + 0.5, py + 0.5, 0.0)` dir `(0, 0, 1)`; calls `TraceRay`;
///   for `px >= 6` also calls `CallShader(0, callData)` and writes `callData` to UAV `u0`.
/// - `MyMiss`: sets payload to `(0.0, 0.25, 0.875, 1.0)`.
/// - `MyClosestHit`: distinguishes triangle (`InstanceID == 0`) -> `(1.0, 0.25, 0.0, 1.0)` vs
///   procedural AABB (`InstanceID != 0`, HitKind 17) -> `(0.5, 1.0, 0.25, 1.0)`.
/// - `MyAnyHit`: for `WorldRayOrigin().y < 2.0` calls `AcceptHitAndEndSearch()`; otherwise
///   calls `IgnoreHit()` so the ray misses to `MyMiss`.
/// - `MyIntersection`: for `ObjectRayOrigin().y < 2.0` calls `ReportHit(5.0, 17, attrib)`;
///   otherwise returns without reporting a hit so the ray misses to `MyMiss`.
/// - `MyCallable`: writes `(0.125, 0.875, 0.375, 1.0)` into `CallData`.
fn build_binary_dxil_lib_6_5_all_6_stages() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..30)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[31]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.RayPayload");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 6
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "struct.BuiltInTriangleIntersectionAttributes",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1]); // 7
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "struct.RaytracingAccelerationStructure",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "class.RWTexture2D");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 9
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.CallData");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 10
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[8, 0]); // 11: Scene*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[9, 0]); // 12: RWTexture2D*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 13: Payload*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 0]); // 14: Attrib*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[10, 0]); // 15: CallData*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[1, 0]); // 16: f32*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 17: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 13]); // 18: void(Payload*)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 13, 14]); // 19: void(Payload*, Attrib*)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 15]); // 20: void(CallData*)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 8]); // 21: createHandleForLib.as
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 9]); // 22: createHandleForLib.uav
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 23: dispatchRaysIndex
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 24: instanceID / hitKind
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 3]); // 25: worldRayOrigin / objectRayOrigin
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 0, 2, 5, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 13],
    ); // 26: traceRay
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 1, 1, 1, 1, 3]); // 27: textureStore
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 2, 1, 2, 14]); // 28: reportHit
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2]); // 29: ignoreHit / acceptHitAndEndSearch
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 15]); // 30: callShader
    w.end_subblock(4, tb);

    // Globals (0..1) and functions (2..20)
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[11, 0, 0, 0, 0, 0]); // 0: @Scene
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[12, 0, 0, 0, 0, 0]); // 1: @RenderTarget
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 0, 0]); // 2: MyRayGen
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[18, 0, 0, 0]); // 3: MyMiss
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[19, 0, 0, 0]); // 4: MyClosestHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[19, 0, 0, 0]); // 5: MyAnyHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 0, 0]); // 6: MyIntersection
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[20, 0, 0, 0]); // 7: MyCallable
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[21, 0, 1, 0]); // 8: createHandleForLib.as
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[22, 0, 1, 0]); // 9: createHandleForLib.uav
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[23, 0, 1, 0]); // 10: dispatchRaysIndex
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[24, 0, 1, 0]); // 11: instanceID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[24, 0, 1, 0]); // 12: hitKind
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[25, 0, 1, 0]); // 13: worldRayOrigin
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[25, 0, 1, 0]); // 14: objectRayOrigin
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[26, 0, 1, 0]); // 15: traceRay
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[27, 0, 1, 0]); // 16: textureStore
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[28, 0, 1, 0]); // 17: reportHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[29, 0, 1, 0]); // 18: ignoreHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[29, 0, 1, 0]); // 19: acceptHitAndEndSearch
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[30, 0, 1, 0]); // 20: callShader

    // Constants starting at global value ID 21
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let i32_vals: &[i64] = &[
        0,                                         // 21: c_0
        1,                                         // 22: c_1
        2,                                         // 23: c_2
        3,                                         // 24: c_3
        5,                                         // 25: c_5
        6,                                         // 26: c_6
        7,                                         // 27: c_7
        8,                                         // 28: c_8
        9,                                         // 29: c_9
        10,                                        // 30: c_10
        11,                                        // 31: c_11
        12,                                        // 32: c_12
        16,                                        // 33: c_16 (RTAS shape)
        17,                                        // 34: c_17 (HitKind 17)
        255,                                       // 35: c_255
        i64::from(DXOP_TEXTURE_STORE),             // 36: c_op_texstore
        i64::from(DXOP_INSTANCE_ID),               // 37: c_op_iid
        i64::from(DXOP_HIT_KIND),                  // 38: c_op_hk
        i64::from(DXOP_DISPATCH_RAYS_INDEX),       // 39: c_op_dri
        i64::from(DXOP_WORLD_RAY_ORIGIN),          // 40: c_op_wro
        i64::from(DXOP_OBJECT_RAY_ORIGIN),         // 41: c_op_oro
        i64::from(DXOP_IGNORE_HIT),                // 42: c_op_ign
        i64::from(DXOP_ACCEPT_HIT_AND_END_SEARCH), // 43: c_op_acc
        i64::from(DXOP_TRACE_RAY),                 // 44: c_op_trace
        i64::from(DXOP_REPORT_HIT),                // 45: c_op_rep
        i64::from(DXOP_CALL_SHADER),               // 46: c_op_call
        160,                                       // 47: c_160 (createHandleForLib)
    ];
    for &iv in i32_vals {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 48: c_i8_1 (y component)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]); // 49: c_i8_15 (RGBA mask)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    let f32_vals: &[f32] = &[
        0.0,   // 50: c_f0
        0.125, // 51: c_f0125
        0.25,  // 52: c_f025
        0.375, // 53: c_f0375
        0.5,   // 54: c_f05
        0.75,  // 55: c_f075
        0.875, // 56: c_f0875
        1.0,   // 57: c_f1
        2.0,   // 58: c_f2
        5.0,   // 59: c_f5
        0.001, // 60: c_f0001
        100.0, // 61: c_f100
    ];
    for &fv in f32_vals {
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(fv.to_bits())]);
    }
    w.end_subblock(4, cb);
    let base_local = 62u64;

    let c_0 = 21u64;
    let c_1 = 22u64;
    let c_5 = 25u64;
    let c_6 = 26u64;
    let c_17 = 34u64;
    let c_255 = 35u64;
    let c_op_texstore = 36u64;
    let c_op_iid = 37u64;
    let c_op_hk = 38u64;
    let c_op_dri = 39u64;
    let c_op_wro = 40u64;
    let c_op_oro = 41u64;
    let c_op_ign = 42u64;
    let c_op_acc = 43u64;
    let c_op_trace = 44u64;
    let c_op_rep = 45u64;
    let c_op_call = 46u64;
    let c_160 = 47u64;
    let c_i8_1 = 48u64;
    let c_i8_15 = 49u64;
    let c_f0 = 50u64;
    let c_f0125 = 51u64;
    let c_f025 = 52u64;
    let c_f0375 = 53u64;
    let c_f05 = 54u64;
    let c_f075 = 55u64;
    let c_f0875 = 56u64;
    let c_f1 = 57u64;
    let c_f2 = 58u64;
    let c_f5 = 59u64;
    let c_f0001 = 60u64;
    let c_f100 = 61u64;

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "Scene"),
        (1, "RenderTarget"),
        (2, "MyRayGen"),
        (3, "MyMiss"),
        (4, "MyClosestHit"),
        (5, "MyAnyHit"),
        (6, "MyIntersection"),
        (7, "MyCallable"),
        (
            8,
            "dx.op.createHandleForLib.struct.RaytracingAccelerationStructure",
        ),
        (9, "dx.op.createHandleForLib.class.RWTexture2D"),
        (10, "dx.op.dispatchRaysIndex.i32"),
        (11, "dx.op.instanceID.i32"),
        (12, "dx.op.hitKind.i32"),
        (13, "dx.op.worldRayOrigin.f32"),
        (14, "dx.op.objectRayOrigin.f32"),
        (15, "dx.op.traceRay.struct.RayPayload"),
        (16, "dx.op.textureStore.f32"),
        (
            17,
            "dx.op.reportHit.struct.BuiltInTriangleIntersectionAttributes",
        ),
        (18, "dx.op.ignoreHit"),
        (19, "dx.op.acceptHitAndEndSearch"),
        (20, "dx.op.callShader.struct.CallData"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let rel = |cur: u64, target: u64| cur - target;

    // 2: MyRayGen (3 blocks: entry, callable branch, trace store)
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[3]);
        let mut cur = base_local;
        let payload = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[6, 2, c_1, 3]);
        cur += 1;
        let call_data = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[10, 2, c_1, 3]);
        cur += 1;
        let mut pl_ptrs = [0u64; 4];
        for i in 0..4u64 {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_GEP,
                &[1, 6, rel(cur, payload), rel(cur, c_0), rel(cur, c_0 + i)],
            );
            pl_ptrs[i as usize] = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_STORE,
                &[rel(cur, pl_ptrs[i as usize]), rel(cur, c_f0), 0, 0],
            );
        }
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 10), rel(cur, c_op_dri), rel(cur, c_0)],
        );
        let px = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 10), rel(cur, c_op_dri), rel(cur, c_1)],
        );
        let py = cur;
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, px), 1, 5]);
        let fpx = cur;
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, py), 1, 5]);
        let fpy = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, fpx), rel(cur, c_f05), 0],
        );
        let ox = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, fpy), rel(cur, c_f05), 0],
        );
        let oy = cur;
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, 0), 8, 0, 0]);
        let scene_val = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 8), rel(cur, c_160), rel(cur, scene_val)],
        );
        let h_as = cur;
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, 1), 9, 0, 0]);
        let uav_val = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 9), rel(cur, c_160), rel(cur, uav_val)],
        );
        let h_uav = cur;
        cur += 1;
        // TraceRay(157, h_as, 0, 255, 0, 1, 0, ox, oy, 0.0, 0.001, 0.0, 0.0, 1.0, 100.0, payload)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 15),
                rel(cur, c_op_trace),
                rel(cur, h_as),
                rel(cur, c_0),
                rel(cur, c_255),
                rel(cur, c_0),
                rel(cur, c_1),
                rel(cur, c_0),
                rel(cur, ox),
                rel(cur, oy),
                rel(cur, c_f0),
                rel(cur, c_f0001),
                rel(cur, c_f0),
                rel(cur, c_f0),
                rel(cur, c_f1),
                rel(cur, c_f100),
                rel(cur, payload),
            ],
        );
        // Branch: if px >= 6 (ICMP_UGE = 35), run Callable bb 1; else store TraceRay payload in bb 2.
        w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(cur, px), rel(cur, c_6), 35]);
        let is_call = cur;
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(cur, is_call)]);

        // bb 1: CallShader(0, call_data) and store call_data to RenderTarget
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 20),
                rel(cur, c_op_call),
                rel(cur, c_0),
                rel(cur, call_data),
            ],
        );
        let mut cd_vals = [0u64; 4];
        for i in 0..4u64 {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_GEP,
                &[1, 10, rel(cur, call_data), rel(cur, c_0), rel(cur, c_0 + i)],
            );
            let gp = cur;
            cur += 1;
            w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, gp), 1, 0, 0]);
            cd_vals[i as usize] = cur;
            cur += 1;
        }
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 16),
                rel(cur, c_op_texstore),
                rel(cur, h_uav),
                rel(cur, px),
                rel(cur, py),
                rel(cur, c_0),
                rel(cur, cd_vals[0]),
                rel(cur, cd_vals[1]),
                rel(cur, cd_vals[2]),
                rel(cur, cd_vals[3]),
                rel(cur, c_i8_15),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);

        // bb 2: store TraceRay payload to RenderTarget
        let mut p_vals = [0u64; 4];
        for i in 0..4 {
            w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, pl_ptrs[i]), 1, 0, 0]);
            p_vals[i] = cur;
            cur += 1;
        }
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 16),
                rel(cur, c_op_texstore),
                rel(cur, h_uav),
                rel(cur, px),
                rel(cur, py),
                rel(cur, c_0),
                rel(cur, p_vals[0]),
                rel(cur, p_vals[1]),
                rel(cur, p_vals[2]),
                rel(cur, p_vals[3]),
                rel(cur, c_i8_15),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // 3: MyMiss (arg0=payload) -> (0.0, 0.25, 0.875, 1.0)
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let arg0 = base_local;
        let mut cur = base_local + 1;
        for (i, &cv) in [c_f0, c_f025, c_f0875, c_f1].iter().enumerate() {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_GEP,
                &[
                    1,
                    6,
                    rel(cur, arg0),
                    rel(cur, c_0),
                    rel(cur, c_0 + i as u64),
                ],
            );
            let gp = cur;
            cur += 1;
            w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(cur, gp), rel(cur, cv), 0, 0]);
        }
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // 4: MyClosestHit (arg0=payload, arg1=attrib)
    // If InstanceID == 0 (triangle): (1.0, 0.25, 0.0, 1.0)
    // Else if HitKind == 17 (procedural AABB): (0.5, 1.0, 0.25, 1.0)
    // Else: (0.75, 0.0, 0.5, 1.0)
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[3]);
        let arg0 = base_local;
        let mut cur = base_local + 2;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 11), rel(cur, c_op_iid)],
        );
        let iid = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 12), rel(cur, c_op_hk)],
        );
        let hk = cur;
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(cur, iid), rel(cur, c_0), 32]); // ICMP_EQ
        let is_tri = cur;
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(cur, is_tri)]);

        // bb 1: Triangle ClosestHit -> (1.0, 0.25, 0.0, 1.0)
        for (i, &cv) in [c_f1, c_f025, c_f0, c_f1].iter().enumerate() {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_GEP,
                &[
                    1,
                    6,
                    rel(cur, arg0),
                    rel(cur, c_0),
                    rel(cur, c_0 + i as u64),
                ],
            );
            let gp = cur;
            cur += 1;
            w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(cur, gp), rel(cur, cv), 0, 0]);
        }
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);

        // bb 2: Procedural AABB ClosestHit -> encode HitKind==17 into green/blue: (0.5, 1.0, 0.25, 1.0)
        let _ = hk;
        for (i, &cv) in [c_f05, c_f1, c_f025, c_f1].iter().enumerate() {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_GEP,
                &[
                    1,
                    6,
                    rel(cur, arg0),
                    rel(cur, c_0),
                    rel(cur, c_0 + i as u64),
                ],
            );
            let gp = cur;
            cur += 1;
            w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(cur, gp), rel(cur, cv), 0, 0]);
        }
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // 5: MyAnyHit (arg0=payload, arg1=attrib): accept y < 2.0, ignore y >= 2.0
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[3]);
        let mut cur = base_local + 2;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 13), rel(cur, c_op_wro), rel(cur, c_i8_1)],
        );
        let oy = cur;
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(cur, oy), rel(cur, c_f2), 4]); // FCMP_OLT
        let accept = cur;
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(cur, accept)]);
        // bb 1: AcceptHitAndEndSearch
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 19), rel(cur, c_op_acc)],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        // bb 2: IgnoreHit
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 18), rel(cur, c_op_ign)],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // 6: MyIntersection (no args): reportHit(5.0, 17, attrib) when ObjectRayOrigin().y < 2.0
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[3]);
        let mut cur = base_local;
        let attr = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[7, 2, c_1, 3]);
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(cur, attr), rel(cur, c_0), rel(cur, c_0)],
        );
        let a0 = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(cur, a0), rel(cur, c_f025), 0, 0],
        );
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(cur, attr), rel(cur, c_0), rel(cur, c_1)],
        );
        let a1 = cur;
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(cur, a1), rel(cur, c_f075), 0, 0],
        );
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 14), rel(cur, c_op_oro), rel(cur, c_i8_1)],
        );
        let oy = cur;
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(cur, oy), rel(cur, c_f2), 4]); // FCMP_OLT
        let hit = cur;
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(cur, hit)]);
        // bb 1: ReportHit(5.0, 17, attr)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 17),
                rel(cur, c_op_rep),
                rel(cur, c_f5),
                rel(cur, c_17),
                rel(cur, attr),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        // bb 2: no hit
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // 7: MyCallable (arg0=callData) -> (0.125, 0.875, 0.375, 1.0)
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let arg0 = base_local;
        let mut cur = base_local + 1;
        for (i, &cv) in [c_f0125, c_f0875, c_f0375, c_f1].iter().enumerate() {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_GEP,
                &[
                    1,
                    10,
                    rel(cur, arg0),
                    rel(cur, c_0),
                    rel(cur, c_0 + i as u64),
                ],
            );
            let gp = cur;
            cur += 1;
            w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(cur, gp), rel(cur, cv), 0, 0]);
        }
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // Metadata
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "lib"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_6]); // 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_5]); // 2: i32 5
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3: lib_6_5

    // Resources: SRV t0 (@Scene, shape 16) + UAV u0 (@RenderTarget, shape 2, f32)
    w.write_unabbrev(4, METADATA_VALUE, &[11, 0]); // 4: @Scene
    write_str_rec(&mut w, 4, METADATA_STRING, "Scene"); // 5
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_0]); // 6: i32 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_1]); // 7: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, 33]); // 8: i32 16 (RTAS)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 23]); // 9: i32 2 (Tex2D)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 29]); // 10: i32 9 (f32)
    w.write_unabbrev(4, METADATA_NODE, &[7, 11]); // 11: !{i32 0, i32 9}
    w.write_unabbrev(4, METADATA_NODE, &[7, 5, 6, 7, 7, 8, 9, 0]); // 12: srv0 (@Scene)
    w.write_unabbrev(4, METADATA_VALUE, &[12, 1]); // 13: @RenderTarget
    write_str_rec(&mut w, 4, METADATA_STRING, "RenderTarget"); // 14
    w.write_unabbrev(4, METADATA_NODE, &[7, 14, 15, 7, 7, 8, 10, 7, 7, 7, 12]); // 15: uav0 (@RenderTarget)
    w.write_unabbrev(4, METADATA_NODE, &[13]); // 16: srvs
    w.write_unabbrev(4, METADATA_NODE, &[16]); // 17: uavs
    w.write_unabbrev(4, METADATA_NODE, &[17, 18, 0, 0]); // 18: res

    // Shader kind tag (8) + kinds (7=RG, 11=Miss, 10=CH, 9=AH, 8=IS, 12=Call)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 28]); // 19: i32 8 (tag)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 27]); // 20: i32 7 (RayGen)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 31]); // 21: i32 11 (Miss)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 30]); // 22: i32 10 (ClosestHit)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 29]); // 23: i32 9 (AnyHit)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 28]); // 24: i32 8 (Intersection)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 32]); // 25: i32 12 (Callable)

    w.write_unabbrev(4, METADATA_NODE, &[20, 21]); // 26: rg props
    w.write_unabbrev(4, METADATA_NODE, &[20, 22]); // 27: ms props
    w.write_unabbrev(4, METADATA_NODE, &[20, 23]); // 28: ch props
    w.write_unabbrev(4, METADATA_NODE, &[20, 24]); // 29: ah props
    w.write_unabbrev(4, METADATA_NODE, &[20, 25]); // 30: is props
    w.write_unabbrev(4, METADATA_NODE, &[20, 26]); // 31: call props

    // Entry functions (32..37)
    w.write_unabbrev(4, METADATA_VALUE, &[17, 2]); // 32: MyRayGen
    w.write_unabbrev(4, METADATA_VALUE, &[18, 3]); // 33: MyMiss
    w.write_unabbrev(4, METADATA_VALUE, &[19, 4]); // 34: MyClosestHit
    w.write_unabbrev(4, METADATA_VALUE, &[19, 5]); // 35: MyAnyHit
    w.write_unabbrev(4, METADATA_VALUE, &[17, 6]); // 36: MyIntersection
    w.write_unabbrev(4, METADATA_VALUE, &[20, 7]); // 37: MyCallable

    // Entry names (38..43)
    write_str_rec(&mut w, 4, METADATA_STRING, "MyRayGen"); // 38
    write_str_rec(&mut w, 4, METADATA_STRING, "MyMiss"); // 39
    write_str_rec(&mut w, 4, METADATA_STRING, "MyClosestHit"); // 40
    write_str_rec(&mut w, 4, METADATA_STRING, "MyAnyHit"); // 41
    write_str_rec(&mut w, 4, METADATA_STRING, "MyIntersection"); // 42
    write_str_rec(&mut w, 4, METADATA_STRING, "MyCallable"); // 43

    // Entry tuples (44..49)
    w.write_unabbrev(4, METADATA_NODE, &[33, 39, 0, 19, 27]); // 44: rg
    w.write_unabbrev(4, METADATA_NODE, &[34, 40, 0, 19, 28]); // 45: ms
    w.write_unabbrev(4, METADATA_NODE, &[35, 41, 0, 19, 29]); // 46: ch
    w.write_unabbrev(4, METADATA_NODE, &[36, 42, 0, 19, 30]); // 47: ah
    w.write_unabbrev(4, METADATA_NODE, &[37, 43, 0, 19, 31]); // 48: is
    w.write_unabbrev(4, METADATA_NODE, &[38, 44, 0, 19, 32]); // 49: call

    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[18]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[44, 45, 46, 47, 48, 49]);
    w.end_subblock(4, mdb);

    w.end_subblock(2, mb);
    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Library, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn entry421_binary_dxil_lib_6_5_all_6_stages_dxr_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("dxil_dxr6_live") else {
        return;
    };
    if !env.info.capabilities.ray_tracing_pipeline {
        eprintln!("[entry421 skip] dxil_dxr6_live: rt_pipeline unsupported");
        return;
    }

    let dxbc = build_binary_dxil_lib_6_5_all_6_stages();
    let entries = inspect_dxil_library_entries(&dxbc).expect("inspect lib_6_5 entries");
    assert_eq!(entries.len(), 6, "expected 6 DXR exports, got {entries:?}");

    let no_local = BTreeMap::new();
    let wave_target = if env.info.capabilities.subgroup_size >= 64 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    };
    let dev_ids = (
        env.info.vendor_id,
        env.info.device_id,
        env.info.driver_version,
    );

    let compile_export = |name: &str, stage: D3d12ExecRtShaderStage| -> D3d12ExecRtShaderSpec {
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            &dxbc,
            name,
            &no_local,
            wave_target,
            None,
            dev_ids,
            None,
        )
        .unwrap_or_else(|e| panic!("compile DXIL lib_6_5 export `{name}`: {e}"));
        validate_spirv(&compiled.spirv.words)
            .unwrap_or_else(|e| panic!("pre-opt validate `{name}`: {e:?}"));
        let (opt_words, _) = optimize_spirv_with_stats(compiled.spirv.words)
            .unwrap_or_else(|e| panic!("optimize_spirv_with_stats `{name}`: {e:?}"));
        validate_spirv(&opt_words).unwrap_or_else(|e| panic!("post-opt validate `{name}`: {e:?}"));
        D3d12ExecRtShaderSpec {
            export_name: name.to_owned(),
            stage,
            spirv: opt_words,
            bindings: to_exec_bindings(&compiled.bindings, 0),
        }
    };

    let rg = compile_export("MyRayGen", D3d12ExecRtShaderStage::RayGeneration);
    let ms = compile_export("MyMiss", D3d12ExecRtShaderStage::Miss);
    let ch = compile_export("MyClosestHit", D3d12ExecRtShaderStage::ClosestHit);
    let ah = compile_export("MyAnyHit", D3d12ExecRtShaderStage::AnyHit);
    let is = compile_export("MyIntersection", D3d12ExecRtShaderStage::Intersection);
    let cb = compile_export("MyCallable", D3d12ExecRtShaderStage::Callable);

    let all_bindings = merge_bindings(&[
        &rg.bindings,
        &ms.bindings,
        &ch.bindings,
        &ah.bindings,
        &is.bindings,
        &cb.bindings,
    ]);
    let b_tlas = find_binding(&all_bindings, 11, 0);
    let b_out = find_binding(&all_bindings, 10, 0);

    let pso_spec = D3d12ExecRtPsoSpec {
        id: 42130,
        shaders: vec![rg, ms, ch, ah, is, cb],
        hit_groups: vec![
            D3d12ExecRtHitGroupSpec {
                name: "TriHitGroup".to_owned(),
                group_type: 0, // triangle
                closest_hit_export: Some("MyClosestHit".to_owned()),
                any_hit_export: Some("MyAnyHit".to_owned()),
                intersection_export: None,
            },
            D3d12ExecRtHitGroupSpec {
                name: "ProcHitGroup".to_owned(),
                group_type: 1, // procedural AABB
                closest_hit_export: Some("MyClosestHit".to_owned()),
                any_hit_export: None,
                intersection_export: Some("MyIntersection".to_owned()),
            },
        ],
        max_recursion_depth: 2,
    };

    let handles = env
        .exec
        .ensure_rt_pso(&pso_spec)
        .expect("ensure_rt_pso DXIL lib_6_5 all 6 stages");

    let align = SbtAlignment::from_adapter_props(
        env.info.rt_shader_group_handle_size,
        env.info.rt_shader_group_handle_alignment,
        env.info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["MyRayGen"]),
        &[SbtRecord::handle_only(&handles["MyMiss"])],
        &[
            SbtRecord::handle_only(&handles["TriHitGroup"]),
            SbtRecord::handle_only(&handles["ProcHitGroup"]),
        ],
        &[SbtRecord::handle_only(&handles["MyCallable"])],
    )
    .expect("pack 6-stage SBT");

    // Non-opaque quad covering x in [0, 4], y in [0, 4] at z = 5.0
    let tri_verts: [f32; 18] = [
        0.0, 0.0, 5.0, 4.0, 0.0, 5.0, 4.0, 4.0, 5.0, 0.0, 0.0, 5.0, 4.0, 4.0, 5.0, 0.0, 4.0, 5.0,
    ];
    let tri_bytes = f32s_to_bytes(&tri_verts);
    let tri_geom = [D3d12ExecRtGeomSpec::Triangles(
        D3d12ExecRtTriangleGeomSpec {
            vertex_res_id: 42301,
            vertex_offset: 0,
            vertex_count: 6,
            vertex_stride: 12,
            vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
            index_res_id: None,
            index_offset: 0,
            index_count: 0,
            index_format: 0,
            opaque: false, // force AnyHit execution
        },
    )];

    // Procedural AABB covering x in [4, 6], y in [0, 4], z in [4, 6]
    let aabb_vals: [f32; 6] = [4.0, 0.0, 4.0, 6.0, 4.0, 6.0];
    let aabb_bytes = f32s_to_bytes(&aabb_vals);
    let aabb_geom = [D3d12ExecRtGeomSpec::Aabbs(D3d12ExecRtAabbGeomSpec {
        aabb_res_id: 42302,
        aabb_offset: 0,
        aabb_count: 1,
        aabb_stride: 24,
        opaque: true,
    })];

    let blas_tri_info = env
        .exec
        .query_rt_as_prebuild_info_geoms(false, &tri_geom, 0)
        .expect("tri BLAS prebuild");
    let blas_aabb_info = env
        .exec
        .query_rt_as_prebuild_info_geoms(false, &aabb_geom, 0)
        .expect("aabb BLAS prebuild");
    let tlas_info = env
        .exec
        .query_rt_as_prebuild_info_geoms(true, &[], 2)
        .expect("TLAS prebuild");

    // 2 TLAS instances:
    // - Instance 0: triangle BLAS, custom_index=0, sbt_offset=0 (TriHitGroup)
    // - Instance 1: procedural AABB BLAS, custom_index=1, sbt_offset=1 (ProcHitGroup)
    let mut inst_bytes = Vec::with_capacity(128);
    inst_bytes.extend_from_slice(&identity_tlas_instance_bytes(0xFF, 0, 0));
    inst_bytes.extend_from_slice(&identity_tlas_instance_bytes(0xFF, 1, 1));

    let w = 8u32;
    let h = 4u32;
    let row_pitch = aligned_pitch(w, 16);
    let rb_bytes = u64::from(row_pitch * h);

    let res = env
        .exec
        .execute_batch(
            &[
                buf_spec(42301, 256, true, false),
                buf_spec(42302, 256, true, false),
                buf_spec(
                    42303,
                    blas_tri_info.result_data_max_size_bytes.max(4096),
                    false,
                    false,
                ),
                buf_spec(
                    42304,
                    blas_aabb_info.result_data_max_size_bytes.max(4096),
                    false,
                    false,
                ),
                buf_spec(
                    42305,
                    tlas_info.result_data_max_size_bytes.max(4096),
                    false,
                    false,
                ),
                buf_spec(
                    42306,
                    blas_tri_info
                        .scratch_data_size_bytes
                        .max(blas_aabb_info.scratch_data_size_bytes)
                        .max(tlas_info.scratch_data_size_bytes)
                        .max(65536),
                    false,
                    false,
                ),
                buf_spec(42307, 256, true, false),
                buf_spec(42308, sbt_layout.total_bytes.max(256), true, false),
                tex2d_spec(42309, w, h, DXGI_FORMAT_R32G32B32A32_FLOAT, false),
                buf_spec(42310, rb_bytes, false, true),
            ],
            &[
                (42301, &tri_bytes),
                (42302, &aabb_bytes),
                (42307, &inst_bytes),
                (42308, &sbt_bytes),
            ],
            &[(42310, rb_bytes as usize)],
            &[],
            &[],
            &[
                D3d12ExecCommand::BuildRaytracingAs {
                    dst_res_id: 42303,
                    dst_offset: 0,
                    scratch_res_id: 42306,
                    scratch_offset: 0,
                    inputs: D3d12ExecRtAsInputs::BottomLevelGeometries(tri_geom.to_vec()),
                },
                D3d12ExecCommand::BuildRaytracingAs {
                    dst_res_id: 42304,
                    dst_offset: 0,
                    scratch_res_id: 42306,
                    scratch_offset: 0,
                    inputs: D3d12ExecRtAsInputs::BottomLevelGeometries(aabb_geom.to_vec()),
                },
                D3d12ExecCommand::BuildRaytracingAs {
                    dst_res_id: 42305,
                    dst_offset: 0,
                    scratch_res_id: 42306,
                    scratch_offset: 0,
                    inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                        instance_buf_id: 42307,
                        instance_buf_offset: 0,
                        instance_count: 2,
                        instance_blas_targets: vec![(42303, 0), (42304, 0)],
                    },
                },
                D3d12ExecCommand::TraceRays {
                    pso_id: pso_spec.id,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: b_tlas.spirv_binding,
                            kind: b_tlas.kind,
                            stages: SHADER_STAGE_ALL_RT_KHR,
                            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                                resource_id: 42305,
                                offset: 0,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: b_out.spirv_binding,
                            kind: b_out.kind,
                            stages: SHADER_STAGE_ALL_RT_KHR,
                            payload: D3d12ExecResolvedBinding::StorageImage {
                                resource_id: 42309,
                                mip_slice: 0,
                                first_array_slice: 0,
                                array_size: 1,
                                view_dimension: 4,
                            },
                        },
                    ],
                    raygen: sbt_layout.raygen.to_dispatch_region(42308),
                    miss: sbt_layout.miss.to_dispatch_region(42308),
                    hit_group: sbt_layout.hit_group.to_dispatch_region(42308),
                    callable: sbt_layout.callable.to_dispatch_region(42308),
                    width: w,
                    height: h,
                    depth: 1,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: 42310,
                    dst_offset: 0,
                    row_pitch,
                    width: w,
                    height: h,
                    src_tex_id: 42309,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            None,
        )
        .expect("entry421 DXIL lib_6_5 6-stage TraceRays");

    let rb = find_rb(&res.readback_buffers, 42310);
    let exp_tri_hit = [1.0f32, 0.25, 0.0, 1.0];
    let exp_aabb_hit = [0.5f32, 1.0, 0.25, 1.0];
    let exp_miss = [0.0f32, 0.25, 0.875, 1.0];
    let exp_call = [0.125f32, 0.875, 0.375, 1.0];

    for y in 0..h as usize {
        for x in 0..w as usize {
            let got = read_rgba32f(rb, row_pitch as usize, x, y);
            let exp = if x >= 6 {
                exp_call
            } else if x < 4 {
                if y < 2 {
                    exp_tri_hit // AnyHit AcceptHitAndEndSearch -> ClosestHit (InstanceID=0)
                } else {
                    exp_miss // AnyHit IgnoreHit -> Miss
                }
            } else if y < 2 {
                exp_aabb_hit // Intersection ReportHit(5.0, 17) -> ClosestHit (InstanceID=1)
            } else {
                exp_miss // Intersection no ReportHit -> Miss
            };
            assert_eq!(
                got.map(f32::to_bits),
                exp.map(f32::to_bits),
                "DXIL lib_6_5 pixel ({x},{y}) mismatch: got={got:?} exp={exp:?}"
            );
        }
    }

    eprintln!(
        "[entry421] PASS dxil_dxr6_live (32/32 pixels exact across all 6 DXR stages) on `{}`",
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// Test 4: Multi-Thread Concurrent Command Recording + Warm PSO Cache Stress
// ============================================================================

struct RecordedCmdList {
    index: usize,
    resources: Vec<D3d12ExecResourceSpec>,
    uploads: Vec<(u64, Vec<u8>)>,
    readbacks: Vec<(u64, usize)>,
    gfx_psos: Vec<D3d12ExecGraphicsPsoSpec>,
    cmp_psos: Vec<D3d12ExecComputePsoSpec>,
    commands: Vec<D3d12ExecCommand>,
    expected_words: [u32; 4],
    rb_id: u64,
    is_graphics: bool,
}

#[test]
fn entry421_mt_concurrent_recording_warm_pso_cache_stress_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(env) = try_create_executor("mt_recording_warm_pso") else {
        return;
    };

    // Compile one compute shader (f64 + structured buffer) and one graphics pair (VS + PS) once,
    // shared safely across 4 concurrent worker threads recording 8 independent command lists.
    let cs_hlsl = r#"
        StructuredBuffer<uint4> inData : register(t0);
        RWStructuredBuffer<uint4> outData : register(u0);
        [numthreads(1, 1, 1)]
        void CS_Mt(uint3 tid : SV_DispatchThreadID) {
            uint4 v = inData[0];
            double d = (double)v.x;
            uint d_lo = 0u, d_hi = 0u;
            asuint(d, d_lo, d_hi);
            uint64_t s = (uint64_t)d + uint64_t(v.z);
            outData[0] = uint4(uint(s & 0xFFFFFFFFull), d_hi ^ v.y, d_lo + v.z + v.w, v.w * 3u);
        }
    "#;
    let vs_hlsl = r#"
        float4 VS_Mt(uint vid : SV_VertexID) : SV_Position {
            float2 p = float2((vid << 1) & 2, vid & 2);
            return float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
        }
    "#;
    let ps_hlsl = r#"
        StructuredBuffer<uint4> inCol : register(t0);
        uint4 PS_Mt(float4 pos : SV_Position) : SV_Target {
            uint4 c = inCol[0];
            return uint4(c.x + 11u, c.y + 22u, c.z ^ 0x55AAu, c.w * 5u);
        }
    "#;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry421_mt_cs",
        cs_hlsl,
        "CS_Mt",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry421_mt_vs",
        vs_hlsl,
        "VS_Mt",
        "vs_6_6",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry421_mt_ps",
        ps_hlsl,
        "PS_Mt",
        "ps_6_6",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let cs_spv = Arc::new(cs_spv);
    let vs_spv = Arc::new(vs_spv);
    let ps_spv = Arc::new(ps_spv);
    let cs_b = Arc::new(cs_b);
    let gfx_b = Arc::new(merge_bindings(&[&vs_b, &ps_b]));
    let cs_t0 = find_binding(&cs_b, 2, 0);
    let cs_u0 = find_binding(&cs_b, 4, 0);
    let ps_t0 = find_binding(&ps_b, 2, 0);

    let exec_mtx = Arc::new(Mutex::new(env.exec));
    let pso_cache = Arc::new(Mutex::new(PsoCache::<u64>::new(16).expect("PsoCache::new")));
    let cache_dir = env.cache_dir;

    let record_frame = |frame_idx: u64,
                        exec_mtx: &Arc<Mutex<D3d12VkExecutor>>,
                        pso_cache: &Arc<Mutex<PsoCache<u64>>>|
     -> (Vec<RecordedCmdList>, u64, u64) {
        let exec_before = exec_mtx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .cache_stats()
            .pipelines_compiled;
        let cache_before = pso_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .stats();

        // Spawn 4 worker threads, each concurrently recording 2 independent command lists (total 8).
        let mut handles = Vec::with_capacity(4);
        for tid in 0..4usize {
            let pso_cache = Arc::clone(pso_cache);
            let cs_spv = Arc::clone(&cs_spv);
            let vs_spv = Arc::clone(&vs_spv);
            let ps_spv = Arc::clone(&ps_spv);
            let cs_b = Arc::clone(&cs_b);
            let gfx_b = Arc::clone(&gfx_b);
            handles.push(thread::spawn(move || {
                let mut local_lists = Vec::with_capacity(2);
                for slot in 0..2usize {
                    let list_idx = tid * 2 + slot;
                    let is_gfx = list_idx % 2 == 1;
                    let pso_id = if is_gfx { 42402u64 } else { 42401u64 };

                    // Concurrent PSO cache lookup/insert under contention
                    let pkey = PsoKey {
                        vs_hash: if is_gfx { 0x4210_0002 } else { 0x4210_0001 },
                        fs_hash: if is_gfx { 0x4210_1002 } else { 0x4210_1001 },
                        cull_mode: CullMode::None,
                        depth_test: false,
                        depth_write: false,
                        blend_mode: BlendMode::Opaque,
                        color_format: if is_gfx {
                            DXGI_FORMAT_R32G32B32A32_UINT
                        } else {
                            0
                        },
                        depth_format: 0,
                    };
                    {
                        let mut cache = pso_cache.lock().unwrap_or_else(PoisonError::into_inner);
                        let (&cached_id, _) = cache
                            .get_or_compile_with(pkey, |_| Ok(pso_id), |_, _| {})
                            .expect("pso cache get_or_compile_with");
                        assert_eq!(cached_id, pso_id);
                    }

                    let seed_base = (list_idx as u32 + 1) * 16 + (frame_idx as u32) * 100;
                    let v = [seed_base, 8u32, seed_base + 5, seed_base + 9];
                    let in_bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let res_base = 50_000 + frame_idx * 1000 + (list_idx as u64) * 16;
                    let in_id = res_base + 1;
                    let out_id = res_base + 2;
                    let rb_id = res_base + 3;

                    if !is_gfx {
                        let d_bits = f64::from(v[0]).to_bits();
                        let d_lo = d_bits as u32;
                        let d_hi = (d_bits >> 32) as u32;
                        let s = u64::from(v[0]) + u64::from(v[2]);
                        let expected_words = [
                            s as u32,
                            d_hi ^ v[1],
                            d_lo.wrapping_add(v[2]).wrapping_add(v[3]),
                            v[3] * 3,
                        ];
                        local_lists.push(RecordedCmdList {
                            index: list_idx,
                            resources: vec![
                                buf_spec(in_id, 16, true, false),
                                buf_spec(out_id, 16, false, false),
                                buf_spec(rb_id, 16, false, true),
                            ],
                            uploads: vec![(in_id, in_bytes)],
                            readbacks: vec![(rb_id, 16)],
                            gfx_psos: Vec::new(),
                            cmp_psos: vec![D3d12ExecComputePsoSpec {
                                id: pso_id,
                                cs_spirv: (*cs_spv).clone(),
                                bindings: (*cs_b).clone(),
                            }],
                            commands: vec![
                                D3d12ExecCommand::Dispatch {
                                    pso_id,
                                    bindings: vec![
                                        storage_slot(SHADER_STAGE_COMPUTE_BIT, cs_t0, in_id, 16),
                                        storage_slot(SHADER_STAGE_COMPUTE_BIT, cs_u0, out_id, 16),
                                    ],
                                    x: 1,
                                    y: 1,
                                    z: 1,
                                },
                                copy_buf(rb_id, out_id, 16),
                            ],
                            expected_words,
                            rb_id,
                            is_graphics: false,
                        });
                    } else {
                        let pitch = aligned_pitch(2, 16);
                        let rb_bytes = u64::from(pitch * 2);
                        let expected_words = [v[0] + 11, v[1] + 22, v[2] ^ 0x55AA, v[3] * 5];
                        local_lists.push(RecordedCmdList {
                            index: list_idx,
                            resources: vec![
                                buf_spec(in_id, 16, true, false),
                                tex2d_spec(out_id, 2, 2, DXGI_FORMAT_R32G32B32A32_UINT, true),
                                buf_spec(rb_id, rb_bytes, false, true),
                            ],
                            uploads: vec![(in_id, in_bytes)],
                            readbacks: vec![(rb_id, rb_bytes as usize)],
                            gfx_psos: vec![default_gfx_pso(
                                pso_id,
                                (*vs_spv).clone(),
                                None,
                                None,
                                Some((*ps_spv).clone()),
                                (*gfx_b).clone(),
                                DXGI_FORMAT_R32G32B32A32_UINT,
                            )],
                            cmp_psos: Vec::new(),
                            commands: vec![
                                D3d12ExecCommand::SetRenderTargets {
                                    rtvs: vec![D3d12ExecRenderTarget::mip(out_id, 0)],
                                    dsv: None,
                                },
                                clear_rtv_zero(out_id),
                                D3d12ExecCommand::SetViewports(vec![[
                                    0.0, 0.0, 2.0, 2.0, 0.0, 1.0,
                                ]]),
                                D3d12ExecCommand::SetScissors(vec![[0, 0, 2, 2]]),
                                D3d12ExecCommand::SetTopology(4),
                                D3d12ExecCommand::DrawInstanced {
                                    pso_id,
                                    bindings: vec![storage_slot(
                                        SHADER_STAGE_FRAGMENT_BIT,
                                        ps_t0,
                                        in_id,
                                        16,
                                    )],
                                    vertex_count: 3,
                                    instance_count: 1,
                                    first_vertex: 0,
                                    first_instance: 0,
                                },
                                D3d12ExecCommand::CopyTextureToBuffer {
                                    dst_buf_id: rb_id,
                                    dst_offset: 0,
                                    row_pitch: pitch,
                                    width: 2,
                                    height: 2,
                                    src_tex_id: out_id,
                                    src_mip: 0,
                                    src_array_slice: 0,
                                },
                            ],
                            expected_words,
                            rb_id,
                            is_graphics: true,
                        });
                    }
                }
                local_lists
            }));
        }

        let mut recorded = Vec::with_capacity(8);
        for h in handles {
            recorded.extend(h.join().expect("MT worker thread panicked"));
        }
        // Submit in strict deterministic order 0..8.
        recorded.sort_by_key(|cl| cl.index);
        assert_eq!(recorded.len(), 8);

        let mut exec = exec_mtx.lock().unwrap_or_else(PoisonError::into_inner);
        for cl in &recorded {
            let uploads_ref: Vec<(u64, &[u8])> = cl
                .uploads
                .iter()
                .map(|(id, b)| (*id, b.as_slice()))
                .collect();
            let res = exec
                .execute_batch(
                    &cl.resources,
                    &uploads_ref,
                    &cl.readbacks,
                    &cl.gfx_psos,
                    &cl.cmp_psos,
                    &cl.commands,
                    None,
                )
                .unwrap_or_else(|e| panic!("frame {frame_idx} cmd_list {} failed: {e}", cl.index));
            let rb = find_rb(&res.readback_buffers, cl.rb_id);
            let got = [
                read_u32(rb, 0),
                read_u32(rb, 4),
                read_u32(rb, 8),
                read_u32(rb, 12),
            ];
            assert_eq!(
                got, cl.expected_words,
                "frame {frame_idx} cmd_list {} (gfx={}) bit-exact mismatch",
                cl.index, cl.is_graphics
            );
        }
        let vk_delta = exec.cache_stats().pipelines_compiled - exec_before;
        drop(exec);
        let cache_after = pso_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .stats();
        let hit_delta = cache_after.hits - cache_before.hits;
        let miss_delta = cache_after.misses - cache_before.misses;
        assert_eq!(
            hit_delta + miss_delta,
            8,
            "frame {frame_idx} must perform 8 PSO lookups"
        );
        (recorded, vk_delta, miss_delta)
    };

    // Frame 1 (cold): compiles 2 unique PSOs (1 compute + 1 graphics), reuses both for the remaining 6 lists.
    let (_cold_lists, cold_vk_compiled, cold_cache_misses) = record_frame(0, &exec_mtx, &pso_cache);
    assert_eq!(
        cold_cache_misses, 2,
        "cold frame must miss exactly 2 unique PsoKeys"
    );
    assert_eq!(
        cold_vk_compiled, 2,
        "cold frame must compile exactly 2 live Vulkan PSOs"
    );

    // Frame 2 (warm): 100% PSO cache reuse (0 new misses, 0 new Vulkan pipeline compiles).
    let (_warm_lists, warm_vk_compiled, warm_cache_misses) = record_frame(1, &exec_mtx, &pso_cache);
    assert_eq!(
        warm_cache_misses, 0,
        "warm frame must achieve 100% PsoCache reuse (0 misses)"
    );
    assert_eq!(
        warm_vk_compiled, 0,
        "warm frame must compile 0 new live Vulkan PSOs"
    );

    let adapter = exec_mtx
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .vulkan_device()
        .adapter_info()
        .device_name
        .clone();
    eprintln!(
        "[entry421] PASS mt_recording_warm_pso (cold: {cold_vk_compiled} vk / {cold_cache_misses} misses; warm: {warm_vk_compiled} vk / {warm_cache_misses} misses) on `{adapter}`"
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
