//! Entry #360: Live Vulkan GPU E2E verification for:
//! 1. Entry #356 HLSL intrinsics end-to-end on real GPU:
//!    - `f16tof32` / `f32tof16` roundtrip (normals, subnormals, +0.0/-0.0, +Inf/-Inf, NaN bit
//!      patterns, overflow saturation, scalar and vec2/vec3/vec4).
//!    - `lit`, `dst`, `D3DCOLORtoUBYTE4`, split-exponent `ldexp` (including `ldexp(0.5, 128.0)`,
//!      `ldexp(0.25, 129.0)`, `ldexp(2.0, -127.0)`, signed zeros, Inf, and NaN).
//!    - All 6 memory and group barriers in compute shaders (`GroupMemoryBarrier`,
//!      `GroupMemoryBarrierWithGroupSync`, `DeviceMemoryBarrier`,
//!      `DeviceMemoryBarrierWithGroupSync`, `AllMemoryBarrier`, `AllMemoryBarrierWithGroupSync`)
//!      with cross-lane `groupshared` verification.
//!    - The `iced_wgpu` gradient quad VS+PS shader drawn live to an RGBA8 render target with
//!      vertex input elements and pixel readback verification (both fill and border roundtrip).
//! 2. D3D12 Sampler and Comparison Sampler hardware parity:
//!    - `SamplerComparisonState` (`SampleCmp` and `SampleCmpLevelZero` PCF shadow comparisons with
//!      `LESS_EQUAL` and `GREATER`, plus `GatherCmp`).
//!    - Dynamic/static sampler border colors (`TRANSPARENT_BLACK`, `OPAQUE_BLACK`, `OPAQUE_WHITE`,
//!      plus custom RGBA border color when supported by the adapter).
//!    - `MipLODBias` + `MinLOD` / `MaxLOD` clamping across a 4-mip pyramid.
//!    - `MaxAnisotropy = 16` vs isotropic filtering on an obliquely compressed striped mipmapped quad.
//!    - `Texture2D.Gather` / `GatherRed` / `GatherGreen` / `GatherBlue` / `GatherAlpha` 4-texel
//!      channel readback verifying HLSL component order.
//!
//! All live GPU tests skip gracefully on headless CI runners lacking a Vulkan adapter.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_GREATER: u32 = 5;

const D3D12_TEXTURE_ADDRESS_MODE_WRAP: u32 = 1;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_ADDRESS_MODE_BORDER: u32 = 4;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_FILTER_ANISOTROPIC: u32 = 0x55;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT: u32 = 0x80;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR: u32 = 0x95;

const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_VS_PS: u32 = SHADER_STAGE_VERTEX_BIT | SHADER_STAGE_FRAGMENT_BIT;

const VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK: u32 = 0;
const VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK: u32 = 2;
const VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE: u32 = 4;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry360_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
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

fn to_exec_bindings(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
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

fn find_spv_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kind: u32,
    register: u32,
) -> (u32, u32) {
    let b = bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"));
    (b.kind, b.spirv_binding)
}

fn try_create_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry360 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry360] {label}: adapter=`{}` vendor=0x{:04x} aniso={} max_aniso={:.1} max_lod_bias={:.1} custom_border={}",
        info.device_name,
        info.vendor_id,
        vk_dev.supports_sampler_anisotropy(),
        vk_dev.max_sampler_anisotropy(),
        vk_dev.max_sampler_lod_bias(),
        info.custom_border_color,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir))
}

struct CompiledStage {
    spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
}

fn compile_hlsl_stage_opt(label: &str, hlsl: &str, entry: &str, target: &str) -> CompiledStage {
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

    let vs_inputs = compiled
        .input_signature
        .iter()
        .map(|s| (s.semantic_name.clone(), s.semantic_index, s.register))
        .collect();
    CompiledStage {
        spirv: opt,
        bindings: to_exec_bindings(&compiled.bindings),
        vs_inputs,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_batch(
    exec: &mut D3d12VkExecutor,
    resources: &[D3d12ExecResourceSpec],
    uploads: &[(u64, &[u8])],
    readback_targets: &[(u64, usize)],
    gfx_psos: &[D3d12ExecGraphicsPsoSpec],
    cmp_psos: &[D3d12ExecComputePsoSpec],
    cmds: &[D3d12ExecCommand],
    label: &str,
) -> Vec<(u64, Vec<u8>)> {
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Direct,
        resources,
        uploads,
        readback_targets,
        gfx_psos,
        cmp_psos,
        cmds,
        &[],
        &[],
        true,
        None,
    )
    .unwrap_or_else(|e| panic!("{label} failed: {e:?}"))
    .readback_buffers
}

fn default_gfx_pso(
    id: u64,
    vs: CompiledStage,
    ps: CompiledStage,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: vs.spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps.spirv),
        bindings,
        vs_inputs: vs.vs_inputs,
        input_elements,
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

fn buffer_spec(
    id: u64,
    size_bytes: usize,
    is_upload: bool,
    is_readback: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: size_bytes as u64,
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

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, b)| b.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn bytes_to_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32s_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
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

#[allow(clippy::too_many_arguments)]
fn sampler_desc(
    filter: u32,
    address_mode: u32,
    mip_lod_bias: f32,
    max_anisotropy: u32,
    comparison_func: u32,
    border_color: u32,
    custom_border_rgba: Option<[f32; 4]>,
    min_lod: f32,
    max_lod: f32,
) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter,
        address_u: address_mode,
        address_v: address_mode,
        address_w: address_mode,
        mip_lod_bias,
        max_anisotropy,
        comparison_func,
        border_color,
        custom_border_rgba,
        min_lod,
        max_lod,
    }
}

/// CPU IEEE-754 half-precision (binary16) to binary32 bit-exact conversion.
fn cpu_f16_to_f32_bits(h: u16) -> u32 {
    let sign = u32::from((h >> 15) & 1) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x3FF);
    if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            let exp32 = ((e + 127) as u32) << 23;
            sign | exp32 | (m << 13)
        }
    } else if exp == 0x1F {
        if frac == 0 {
            sign | 0x7F80_0000
        } else {
            // Canonicalize quiet NaN bit while keeping payload bits.
            sign | 0x7FC0_0000 | (frac << 13)
        }
    } else {
        let exp32 = (exp + 127 - 15) << 23;
        sign | exp32 | (frac << 13)
    }
}

/// CPU IEEE-754 binary32 to binary16 round-to-nearest-even conversion.
fn cpu_f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF {
        if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00
        }
    } else {
        let unbiased = exp - 127;
        if unbiased > 15 {
            sign | 0x7C00
        } else if unbiased >= -14 {
            let mant = frac | 0x0080_0000;
            let shift = 13;
            let rounded = mant + 0x0FFF + ((mant >> shift) & 1);
            if (rounded & 0x0100_0000) != 0 {
                let new_exp = unbiased + 15 + 1;
                if new_exp > 30 {
                    sign | 0x7C00
                } else {
                    sign | ((new_exp as u16) << 10)
                }
            } else {
                sign | (((unbiased + 15) as u16) << 10) | (((rounded >> shift) & 0x3FF) as u16)
            }
        } else if unbiased >= -25 {
            let mant = frac | 0x0080_0000;
            let shift = -14 - unbiased + 13;
            let round_bit = 1u32 << (shift - 1);
            let sticky = (mant & (round_bit - 1)) != 0;
            let mut q = mant >> shift;
            let r = (mant & round_bit) != 0;
            if r && (sticky || (q & 1) != 0) {
                q += 1;
            }
            sign | (q as u16)
        } else {
            sign
        }
    }
}

fn is_f16_nan(h: u16) -> bool {
    (h & 0x7C00) == 0x7C00 && (h & 0x03FF) != 0
}

fn is_f32_nan(bits: u32) -> bool {
    (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0
}

fn pack_rgba_f16(r: f32, g: f32, b: f32, a: f32) -> [u32; 2] {
    let rg = u32::from(cpu_f32_to_f16(r)) | (u32::from(cpu_f32_to_f16(g)) << 16);
    let ba = u32::from(cpu_f32_to_f16(b)) | (u32::from(cpu_f32_to_f16(a)) << 16);
    [rg, ba]
}

fn pack_2x_f16(x: f32, y: f32) -> u32 {
    u32::from(cpu_f32_to_f16(x)) | (u32::from(cpu_f32_to_f16(y)) << 16)
}

#[test]
fn entry360_hlsl_f16_roundtrip_and_edge_cases_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("f16_roundtrip") else {
        return;
    };

    // Dispatch 1: unpack half -> float (dynamic buffer input prevents constant folding).
    let unpack_hlsl = r#"
        StructuredBuffer<uint> in_h : register(t0);
        RWStructuredBuffer<uint> out_f : register(u0);
        [numthreads(16, 1, 1)]
        void cs_main(uint3 tid : SV_DispatchThreadID) {
            uint i = tid.x;
            float f = f16tof32(in_h[i]);
            out_f[i] = asuint(f);
        }
    "#;
    // Dispatch 2: pack float -> half (separate shader so drivers cannot fold unpack(pack(x))).
    let pack_hlsl = r#"
        StructuredBuffer<uint> in_f : register(t0);
        RWStructuredBuffer<uint> out_h : register(u0);
        [numthreads(16, 1, 1)]
        void cs_main(uint3 tid : SV_DispatchThreadID) {
            uint i = tid.x;
            out_h[i] = f32tof16(asfloat(in_f[i]));
        }
    "#;
    // Dispatch 3: vector f16tof32(uint4) / f32tof16(float4) roundtrip.
    let vec_hlsl = r#"
        StructuredBuffer<uint4> in_v : register(t0);
        RWStructuredBuffer<uint4> out_v : register(u0);
        [numthreads(4, 1, 1)]
        void cs_main(uint3 tid : SV_DispatchThreadID) {
            uint i = tid.x;
            float4 f = f16tof32(in_v[i]);
            out_v[i] = f32tof16(f);
        }
    "#;

    let cs_unpack = compile_hlsl_stage_opt("e360_f16_unpack", unpack_hlsl, "cs_main", "cs_5_0");
    let cs_pack = compile_hlsl_stage_opt("e360_f16_pack", pack_hlsl, "cs_main", "cs_5_0");
    let cs_vec = compile_hlsl_stage_opt("e360_f16_vec", vec_hlsl, "cs_main", "cs_5_0");

    // 16 carefully chosen half-precision edge cases:
    let h_inputs: [u32; 16] = [
        0x3C00, // 0: +1.0 (normal)
        0xC100, // 1: -2.5 (normal)
        0x3800, // 2: +0.5 (normal)
        0x7BFF, // 3: 65504.0 (max finite normal)
        0x0400, // 4: 2^-14 (min normal)
        0x0001, // 5: 2^-24 (smallest positive subnormal)
        0x0200, // 6: 2^-15 (mid positive subnormal)
        0x03FF, // 7: max positive subnormal
        0x8001, // 8: -2^-24 (negative subnormal)
        0x0000, // 9: +0.0
        0x8000, // 10: -0.0
        0x7C00, // 11: +Inf
        0xFC00, // 12: -Inf
        0x7E00, // 13: quiet NaN
        0x7C01, // 14: payload NaN
        0x1234, // 15: arbitrary positive normal
    ];
    let f_pack_inputs: [u32; 16] = [
        1.0f32.to_bits(),
        (-2.5f32).to_bits(),
        0.5f32.to_bits(),
        65504.0f32.to_bits(),
        (2.0f32).powi(-14).to_bits(),
        (2.0f32).powi(-24).to_bits(),
        (2.0f32).powi(-15).to_bits(),
        ((1023.0f32) * (2.0f32).powi(-24)).to_bits(),
        (-(2.0f32).powi(-24)).to_bits(),
        0x0000_0000,           // +0.0
        0x8000_0000,           // -0.0
        0x7F80_0000,           // +Inf
        0xFF80_0000,           // -Inf
        0x7FC0_0000,           // qNaN
        1.0e6f32.to_bits(),    // overflow -> +Inf
        (-1.0e6f32).to_bits(), // overflow -> -Inf
    ];
    let expected_pack_h: [u16; 16] = [
        0x3C00, 0xC100, 0x3800, 0x7BFF, 0x0400, 0x0001, 0x0200, 0x03FF, 0x8001, 0x0000, 0x8000,
        0x7C00, 0xFC00, 0x7E00, 0x7C00, 0xFC00,
    ];

    let resources = vec![
        buffer_spec(1, 64, true, false), // h_inputs
        buffer_spec(2, 64, false, true), // out_f (unpack result)
        buffer_spec(3, 64, true, false), // f_pack_inputs
        buffer_spec(4, 64, false, true), // out_h (pack result)
        buffer_spec(5, 64, false, true), // out_vec_rt (vector roundtrip)
    ];
    let h_bytes = u32s_to_bytes(&h_inputs);
    let f_bytes = u32s_to_bytes(&f_pack_inputs);
    let uploads = [(1u64, h_bytes.as_slice()), (3u64, f_bytes.as_slice())];
    let readbacks_req = vec![(2, 64), (4, 64), (5, 64)];

    let pso_unpack = D3d12ExecComputePsoSpec {
        id: 360_001,
        bindings: cs_unpack.bindings.clone(),
        cs_spirv: cs_unpack.spirv,
    };
    let pso_pack = D3d12ExecComputePsoSpec {
        id: 360_002,
        bindings: cs_pack.bindings.clone(),
        cs_spirv: cs_pack.spirv,
    };
    let pso_vec = D3d12ExecComputePsoSpec {
        id: 360_003,
        bindings: cs_vec.bindings.clone(),
        cs_spirv: cs_vec.spirv,
    };

    let (u_t0_k, u_t0_b) = find_spv_binding(&cs_unpack.bindings, 2, 0);
    let (u_u0_k, u_u0_b) = find_spv_binding(&cs_unpack.bindings, 4, 0);
    let (p_t0_k, p_t0_b) = find_spv_binding(&cs_pack.bindings, 2, 0);
    let (p_u0_k, p_u0_b) = find_spv_binding(&cs_pack.bindings, 4, 0);
    let (v_t0_k, v_t0_b) = find_spv_binding(&cs_vec.bindings, 2, 0);
    let (v_u0_k, v_u0_b) = find_spv_binding(&cs_vec.bindings, 4, 0);

    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 360_001,
            bindings: vec![
                D3d12ExecBoundSlot {
                    kind: u_t0_k,
                    spirv_binding: u_t0_b,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 1,
                        offset: 0,
                        size: 64,
                    },
                },
                D3d12ExecBoundSlot {
                    kind: u_u0_k,
                    spirv_binding: u_u0_b,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 2,
                        offset: 0,
                        size: 64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 360_002,
            bindings: vec![
                D3d12ExecBoundSlot {
                    kind: p_t0_k,
                    spirv_binding: p_t0_b,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 3,
                        offset: 0,
                        size: 64,
                    },
                },
                D3d12ExecBoundSlot {
                    kind: p_u0_k,
                    spirv_binding: p_u0_b,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 4,
                        offset: 0,
                        size: 64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 360_003,
            bindings: vec![
                D3d12ExecBoundSlot {
                    kind: v_t0_k,
                    spirv_binding: v_t0_b,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 1,
                        offset: 0,
                        size: 64,
                    },
                },
                D3d12ExecBoundSlot {
                    kind: v_u0_k,
                    spirv_binding: v_u0_b,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 5,
                        offset: 0,
                        size: 64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
    ];

    let readbacks = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &readbacks_req,
        &[],
        &[pso_unpack, pso_pack, pso_vec],
        &cmds,
        "f16 roundtrip batch",
    );

    let out_f = bytes_to_u32s(find_rb(&readbacks, 2));
    let out_h = bytes_to_u32s(find_rb(&readbacks, 4));
    let out_v = bytes_to_u32s(find_rb(&readbacks, 5));

    for i in 0..16 {
        let h = h_inputs[i] as u16;
        let expected_f = cpu_f16_to_f32_bits(h);
        if is_f16_nan(h) {
            assert!(
                is_f32_nan(out_f[i]),
                "f16tof32[{i}] input=0x{h:04x} expected NaN, got 0x{:08x}",
                out_f[i]
            );
        } else {
            assert_eq!(
                out_f[i], expected_f,
                "f16tof32[{i}] input=0x{h:04x} mismatch: expected 0x{expected_f:08x}, got 0x{:08x}",
                out_f[i]
            );
        }

        // f32tof16 upper 16 bits must always be 0 (masked with 0xFFFF).
        assert_eq!(
            out_h[i] & 0xFFFF_0000,
            0,
            "f32tof16[{i}] upper 16 bits must be zero, got 0x{:08x}",
            out_h[i]
        );
        let got_h = out_h[i] as u16;
        let exp_h = expected_pack_h[i];
        if is_f16_nan(exp_h) {
            assert!(
                is_f16_nan(got_h),
                "f32tof16[{i}] input=0x{:08x} expected NaN half, got 0x{got_h:04x}",
                f_pack_inputs[i]
            );
        } else {
            assert_eq!(
                got_h, exp_h,
                "f32tof16[{i}] input=0x{:08x} mismatch: expected 0x{exp_h:04x}, got 0x{got_h:04x}",
                f_pack_inputs[i]
            );
        }

        let got_v = out_v[i] as u16;
        if is_f16_nan(h) {
            assert!(
                is_f16_nan(got_v),
                "vec roundtrip[{i}] input=0x{h:04x} expected NaN half, got 0x{got_v:04x}"
            );
        } else {
            assert_eq!(
                got_v, h,
                "vec roundtrip[{i}] input=0x{h:04x} mismatch: got 0x{got_v:04x}"
            );
        }
    }

    // Two-stage GPU roundtrip (f16 -> f32 -> f16 using separate dispatches).
    let rt_hlsl = r#"
        StructuredBuffer<uint> in_f : register(t0);
        RWStructuredBuffer<uint> out_h : register(u0);
        [numthreads(16, 1, 1)]
        void cs_main(uint3 tid : SV_DispatchThreadID) {
            uint i = tid.x;
            out_h[i] = f32tof16(asfloat(in_f[i]));
        }
    "#;
    let cs_rt = compile_hlsl_stage_opt("e360_f16_rt_pack", rt_hlsl, "cs_main", "cs_5_0");
    let (rt_t0_k, rt_t0_b) = find_spv_binding(&cs_rt.bindings, 2, 0);
    let (rt_u0_k, rt_u0_b) = find_spv_binding(&cs_rt.bindings, 4, 0);
    let pso_rt = D3d12ExecComputePsoSpec {
        id: 360_004,
        bindings: cs_rt.bindings,
        cs_spirv: cs_rt.spirv,
    };
    let rt_resources = vec![
        buffer_spec(10, 64, true, false),
        buffer_spec(11, 64, false, true),
    ];
    let out_f_bytes = u32s_to_bytes(&out_f);
    let rt_readbacks = run_batch(
        &mut exec,
        &rt_resources,
        &[(10, out_f_bytes.as_slice())],
        &[(11, 64)],
        &[],
        &[pso_rt],
        &[D3d12ExecCommand::Dispatch {
            pso_id: 360_004,
            bindings: vec![
                D3d12ExecBoundSlot {
                    kind: rt_t0_k,
                    spirv_binding: rt_t0_b,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 10,
                        offset: 0,
                        size: 64,
                    },
                },
                D3d12ExecBoundSlot {
                    kind: rt_u0_k,
                    spirv_binding: rt_u0_b,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 11,
                        offset: 0,
                        size: 64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        }],
        "two-stage f16 roundtrip",
    );
    let rt_h = bytes_to_u32s(find_rb(&rt_readbacks, 11));
    for i in 0..16 {
        let orig = h_inputs[i] as u16;
        let got = rt_h[i] as u16;
        if is_f16_nan(orig) {
            assert!(
                is_f16_nan(got),
                "2-stage RT[{i}] expected NaN, got 0x{got:04x}"
            );
        } else {
            assert_eq!(
                got, orig,
                "2-stage RT[{i}] failed: orig=0x{orig:04x} got=0x{got:04x}"
            );
        }
    }

    eprintln!("[entry360] f16tof32/f32tof16 16 edge cases + vec4 + 2-stage roundtrip PASS");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry360_hlsl_lit_dst_d3dcolor_ldexp_barriers_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("intrinsics_barriers") else {
        return;
    };

    // Part 1: lit, dst, D3DCOLORtoUBYTE4, and split-exponent ldexp via dynamic input buffers.
    let math_hlsl = r#"
        cbuffer Params : register(b0) {
            float4 lit0;
            float4 lit1;
            float4 lit2;
            float4 lit3;
            float4 dst_a;
            float4 dst_b;
            float4 col0;
            float4 col1;
        };
        StructuredBuffer<float2> ld_in : register(t0);
        RWStructuredBuffer<uint> out_buf : register(u0);

        [numthreads(1, 1, 1)]
        void cs_main(uint3 tid : SV_DispatchThreadID) {
            // 0..15: lit() x4
            float4 l0 = lit(lit0.x, lit0.y, lit0.z);
            float4 l1 = lit(lit1.x, lit1.y, lit1.z);
            float4 l2 = lit(lit2.x, lit2.y, lit2.z);
            float4 l3 = lit(lit3.x, lit3.y, lit3.z);
            out_buf[0]  = asuint(l0.x); out_buf[1]  = asuint(l0.y); out_buf[2]  = asuint(l0.z); out_buf[3]  = asuint(l0.w);
            out_buf[4]  = asuint(l1.x); out_buf[5]  = asuint(l1.y); out_buf[6]  = asuint(l1.z); out_buf[7]  = asuint(l1.w);
            out_buf[8]  = asuint(l2.x); out_buf[9]  = asuint(l2.y); out_buf[10] = asuint(l2.z); out_buf[11] = asuint(l2.w);
            out_buf[12] = asuint(l3.x); out_buf[13] = asuint(l3.y); out_buf[14] = asuint(l3.z); out_buf[15] = asuint(l3.w);

            // 16..19: dst()
            float4 d = dst(dst_a, dst_b);
            out_buf[16] = asuint(d.x);
            out_buf[17] = asuint(d.y);
            out_buf[18] = asuint(d.z);
            out_buf[19] = asuint(d.w);

            // 20..27: D3DCOLORtoUBYTE4() x2
            int4 c0 = D3DCOLORtoUBYTE4(col0);
            int4 c1 = D3DCOLORtoUBYTE4(col1);
            out_buf[20] = asuint(c0.x); out_buf[21] = asuint(c0.y); out_buf[22] = asuint(c0.z); out_buf[23] = asuint(c0.w);
            out_buf[24] = asuint(c1.x); out_buf[25] = asuint(c1.y); out_buf[26] = asuint(c1.z); out_buf[27] = asuint(c1.w);

            // 28..38: split-exponent ldexp() x11
            for (uint i = 0u; i < 11u; i = i + 1u) {
                float2 p = ld_in[i];
                out_buf[28u + i] = asuint(ldexp(p.x, p.y));
            }
        }
    "#;

    // Part 2: all 6 memory/group barriers in CS with groupshared cross-thread reversal.
    let barrier_hlsl = r#"
        RWStructuredBuffer<uint> out_bar : register(u0);
        groupshared uint s_vals[64];

        [numthreads(64, 1, 1)]
        void cs_main(uint3 tid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {
            s_vals[gidx] = gidx * 3u + 7u;
            GroupMemoryBarrier();
            GroupMemoryBarrierWithGroupSync();

            uint mirrored = s_vals[63u - gidx];
            DeviceMemoryBarrier();
            DeviceMemoryBarrierWithGroupSync();

            s_vals[gidx] = mirrored ^ 0xA5A5u;
            AllMemoryBarrier();
            AllMemoryBarrierWithGroupSync();

            // After two mirrored swaps, lane gidx reads back original (gidx * 3 + 7) ^ 0xA5A5.
            out_bar[tid.x] = s_vals[63u - gidx];
        }
    "#;

    let cs_math = compile_hlsl_stage_opt("e360_hlsl_math", math_hlsl, "cs_main", "cs_5_0");
    let cs_bar = compile_hlsl_stage_opt("e360_hlsl_barriers", barrier_hlsl, "cs_main", "cs_5_0");

    let cb_floats: [f32; 32] = [
        // lit0: normal lit
        0.5,
        0.5,
        4.0,
        0.0,
        // lit1: ndotl <= 0
        -0.3,
        0.8,
        4.0,
        0.0,
        // lit2: ndotl > 0, ndoth <= 0
        0.6,
        -0.2,
        4.0,
        0.0,
        // lit3: ndotl == 0, ndoth == 0, m == 0
        0.0,
        0.0,
        0.0,
        0.0,
        // dst_a, dst_b
        9.0,
        2.5,
        4.25,
        7.0,
        8.0,
        3.0,
        6.0,
        1.75,
        // col0: (0.0, 0.25, 0.5, 1.0)
        0.0,
        0.25,
        0.5,
        1.0,
        // col1: (64/255, 128/255, 200/255, 16/255)
        64.0 / 255.0,
        128.0 / 255.0,
        200.0 / 255.0,
        16.0 / 255.0,
    ];
    let ld_inputs: [f32; 22] = [
        0.5,
        128.0, // 0: 2^127 (would overflow naive exp2(128))
        0.25,
        129.0, // 1: 2^127 (beyond single +126 split)
        2.0,
        -127.0, // 2: 2^-126 (min normal f32)
        1.0,
        0.0, // 3: 1.0
        0.0,
        128.0, // 4: +0.0
        -0.0,
        128.0, // 5: -0.0
        1.5,
        10.0, // 6: 1536.0
        -1.5,
        -2.0, // 7: -0.375
        f32::INFINITY,
        -10.0, // 8: +Inf
        f32::NEG_INFINITY,
        -10.0, // 9: -Inf
        f32::from_bits(0x7FC0_0000),
        1.0, // 10: NaN
    ];

    let resources = vec![
        buffer_spec(1, 256, true, false), // cb
        buffer_spec(2, 88, true, false),  // ld_in
        buffer_spec(3, 256, false, true), // out_math
        buffer_spec(4, 256, false, true), // out_bar
    ];
    let mut cb_bytes = f32s_to_bytes(&cb_floats);
    cb_bytes.resize(256, 0);
    let ld_bytes = f32s_to_bytes(&ld_inputs);
    let uploads = [(1u64, cb_bytes.as_slice()), (2u64, ld_bytes.as_slice())];
    let readbacks_req = vec![(3, 256), (4, 256)];

    let pso_math = D3d12ExecComputePsoSpec {
        id: 360_010,
        bindings: cs_math.bindings.clone(),
        cs_spirv: cs_math.spirv,
    };
    let pso_bar = D3d12ExecComputePsoSpec {
        id: 360_011,
        bindings: cs_bar.bindings.clone(),
        cs_spirv: cs_bar.spirv,
    };

    let (m_b0_k, m_b0_b) = find_spv_binding(&cs_math.bindings, 0, 0);
    let (m_t0_k, m_t0_b) = find_spv_binding(&cs_math.bindings, 2, 0);
    let (m_u0_k, m_u0_b) = find_spv_binding(&cs_math.bindings, 4, 0);
    let (b_u0_k, b_u0_b) = find_spv_binding(&cs_bar.bindings, 4, 0);

    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 360_010,
            bindings: vec![
                D3d12ExecBoundSlot {
                    kind: m_b0_k,
                    spirv_binding: m_b0_b,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: 1,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    kind: m_t0_k,
                    spirv_binding: m_t0_b,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 2,
                        offset: 0,
                        size: 88,
                    },
                },
                D3d12ExecBoundSlot {
                    kind: m_u0_k,
                    spirv_binding: m_u0_b,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 3,
                        offset: 0,
                        size: 256,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 360_011,
            bindings: vec![D3d12ExecBoundSlot {
                kind: b_u0_k,
                spirv_binding: b_u0_b,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 4,
                    offset: 0,
                    size: 256,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
    ];

    let readbacks = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &readbacks_req,
        &[],
        &[pso_math, pso_bar],
        &cmds,
        "lit/dst/d3dcolor/ldexp/barriers batch",
    );

    let out_m = bytes_to_u32s(find_rb(&readbacks, 3));
    let f = |idx: usize| f32::from_bits(out_m[idx]);
    let assert_near = |idx: usize, exp: f32, tol: f32, name: &str| {
        let got = f(idx);
        assert!(
            (got - exp).abs() <= tol,
            "{name} (slot {idx}): expected {exp}, got {got} (bits 0x{:08x})",
            out_m[idx]
        );
    };

    // lit0: (1, 0.5, 0.0625, 1)
    assert_near(0, 1.0, 1e-6, "lit0.x");
    assert_near(1, 0.5, 1e-6, "lit0.y");
    assert_near(2, 0.0625, 1e-5, "lit0.z");
    assert_near(3, 1.0, 1e-6, "lit0.w");
    // lit1: (1, 0, 0, 1)
    assert_near(4, 1.0, 1e-6, "lit1.x");
    assert_near(5, 0.0, 1e-6, "lit1.y");
    assert_near(6, 0.0, 1e-6, "lit1.z");
    assert_near(7, 1.0, 1e-6, "lit1.w");
    // lit2: (1, 0.6, 0, 1)
    assert_near(8, 1.0, 1e-6, "lit2.x");
    assert_near(9, 0.6, 1e-6, "lit2.y");
    assert_near(10, 0.0, 1e-6, "lit2.z");
    assert_near(11, 1.0, 1e-6, "lit2.w");
    // lit3: (1, 0, 0, 1)
    assert_near(12, 1.0, 1e-6, "lit3.x");
    assert_near(13, 0.0, 1e-6, "lit3.y");
    assert_near(14, 0.0, 1e-6, "lit3.z");
    assert_near(15, 1.0, 1e-6, "lit3.w");

    // dst: (1, 2.5*3.0=7.5, 4.25, 1.75)
    assert_near(16, 1.0, 1e-6, "dst.x");
    assert_near(17, 7.5, 1e-6, "dst.y");
    assert_near(18, 4.25, 1e-6, "dst.z");
    assert_near(19, 1.75, 1e-6, "dst.w");

    // D3DCOLORtoUBYTE4: int4(x.zyxw * (255 + 1/512))
    let c0_exp = [
        (0.5f32 * (255.0 + 1.0 / 512.0)) as i32,
        (0.25f32 * (255.0 + 1.0 / 512.0)) as i32,
        0,
        255,
    ];
    let c0_got = [
        out_m[20] as i32,
        out_m[21] as i32,
        out_m[22] as i32,
        out_m[23] as i32,
    ];
    assert_eq!(c0_got, c0_exp, "D3DCOLORtoUBYTE4(col0) mismatch");
    let c1_exp = [200i32, 128, 64, 16];
    let c1_got = [
        out_m[24] as i32,
        out_m[25] as i32,
        out_m[26] as i32,
        out_m[27] as i32,
    ];
    assert_eq!(c1_got, c1_exp, "D3DCOLORtoUBYTE4(col1) mismatch");

    // Split-exponent ldexp checks:
    let two_127 = (2.0f32).powi(127);
    let two_m126 = (2.0f32).powi(-126);
    assert_eq!(
        out_m[28],
        two_127.to_bits(),
        "ldexp(0.5, 128) must be 2^127 (finite)"
    );
    assert_eq!(
        out_m[29],
        two_127.to_bits(),
        "ldexp(0.25, 129) must be 2^127 (finite)"
    );
    assert_eq!(
        out_m[30],
        two_m126.to_bits(),
        "ldexp(2.0, -127) must be min normal 2^-126"
    );
    assert_eq!(out_m[31], 1.0f32.to_bits(), "ldexp(1.0, 0) must be 1.0");
    assert_eq!(out_m[32], 0x0000_0000, "ldexp(+0.0, 128) must be +0.0");
    assert_eq!(out_m[33], 0x8000_0000, "ldexp(-0.0, 128) must be -0.0");
    assert_eq!(
        out_m[34],
        1536.0f32.to_bits(),
        "ldexp(1.5, 10) must be 1536.0"
    );
    assert_eq!(
        out_m[35],
        (-0.375f32).to_bits(),
        "ldexp(-1.5, -2) must be -0.375"
    );
    assert_eq!(
        out_m[36],
        f32::INFINITY.to_bits(),
        "ldexp(+Inf, -10) must be +Inf"
    );
    assert_eq!(
        out_m[37],
        f32::NEG_INFINITY.to_bits(),
        "ldexp(-Inf, -10) must be -Inf"
    );
    assert!(
        is_f32_nan(out_m[38]),
        "ldexp(NaN, 1.0) must be NaN, got 0x{:08x}",
        out_m[38]
    );

    // Barriers verification across all 64 threads:
    let out_bar = bytes_to_u32s(find_rb(&readbacks, 4));
    for gidx in 0..64u32 {
        let exp = (gidx * 3 + 7) ^ 0xA5A5;
        assert_eq!(
            out_bar[gidx as usize], exp,
            "barrier groupshared readback lane {gidx}: expected 0x{exp:08x}, got 0x{:08x}",
            out_bar[gidx as usize]
        );
    }

    eprintln!("[entry360] lit/dst/D3DCOLORtoUBYTE4/ldexp/6x barriers PASS");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry360_iced_wgpu_gradient_quad_vs_ps_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("iced_gradient_quad") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = W * 4;
    const BUF_BYTES: usize = (ROW_PITCH * H) as usize;

    // Exact Naga-emitted HLSL pattern from Entry #356 (`iced_wgpu.quad.gradient.shader`).
    let src = r#"
        cbuffer Globals : register(b0) {
            row_major float4x4 transform;
            float2 scale;
            float2 _pad;
        };

        struct VsIn {
            uint4 color_0_3 : COLOR0;
            uint4 color_4_7 : COLOR1;
            uint4 offsets_0_7 : TEXCOORD0;
            float2 direction : TEXCOORD1;
            float2 pos : POSITION0;
            float2 size : TEXCOORD2;
            float4 border_radius : TEXCOORD3;
            uint border_color : COLOR2;
            float border_width : TEXCOORD4;
            uint vid : SV_VertexID;
        };

        struct VsOut {
            float4 pos : SV_Position;
            nointerpolation uint4 color_0_3 : COLOR0;
            nointerpolation uint4 color_4_7 : COLOR1;
            nointerpolation uint4 offsets_0_7 : TEXCOORD0;
            float2 raw_pos : TEXCOORD1;
            float2 size : TEXCOORD2;
            float2 direction : TEXCOORD3;
            float4 border_radius : TEXCOORD4;
            nointerpolation float border_width : TEXCOORD5;
            nointerpolation uint border_color : COLOR2;
        };

        float2 naga_unpack2x16float(uint e) {
            return float2(f16tof32(e), f16tof32(e >> 16u));
        }

        float4 unpack_rgba_f16(uint2 packed) {
            float2 rg = naga_unpack2x16float(packed.x);
            float2 ba = naga_unpack2x16float(packed.y);
            return float4(rg.x, rg.y, ba.x, ba.y);
        }

        uint naga_pack2x16float(float2 v) {
            return f32tof16(v.x) | (f32tof16(v.y) << 16u);
        }

        VsOut vs_main(VsIn inp) {
            VsOut o;
            float2 quad_uv = float2((inp.vid & 1u) != 0u ? 1.0 : 0.0, (inp.vid & 2u) != 0u ? 1.0 : 0.0);
            float2 world = inp.pos + quad_uv * inp.size;
            o.pos = mul(transform, float4(world * scale, 0.0, 1.0));
            o.color_0_3 = inp.color_0_3;
            o.color_4_7 = inp.color_4_7;
            o.offsets_0_7 = inp.offsets_0_7;
            o.raw_pos = world;
            o.size = inp.size;
            o.direction = inp.direction;
            o.border_radius = inp.border_radius;
            o.border_width = inp.border_width;
            o.border_color = inp.border_color;
            return o;
        }

        float4 ps_main(VsOut inp) : SV_Target0 {
            float2 dir = normalize(inp.direction + float2(1e-5, 0.0));
            float2 local = (inp.raw_pos - inp.size * 0.5) / max(inp.size, float2(1.0, 1.0));
            float t = saturate(dot(local, dir) + 0.5);

            float2 off01 = naga_unpack2x16float(inp.offsets_0_7.x);
            float2 off23 = naga_unpack2x16float(inp.offsets_0_7.y);
            float4 c0 = unpack_rgba_f16(inp.color_0_3.xy);
            float4 c1 = unpack_rgba_f16(inp.color_0_3.zw);
            float4 c2 = unpack_rgba_f16(inp.color_4_7.xy);
            float4 c3 = unpack_rgba_f16(inp.color_4_7.zw);

            float s01 = saturate((t - off01.x) / max(off01.y - off01.x, 1e-4));
            float s12 = saturate((t - off01.y) / max(off23.x - off01.y, 1e-4));
            float s23 = saturate((t - off23.x) / max(off23.y - off23.x, 1e-4));

            float4 grad = lerp(c0, c1, s01);
            grad = lerp(grad, c2, s12);
            grad = lerp(grad, c3, s23);

            uint b_rg = naga_pack2x16float(grad.rg);
            float2 b_unpacked = naga_unpack2x16float(b_rg);
            float border_mix = saturate(inp.border_width * 0.25);
            float4 bc = float4(b_unpacked.x, b_unpacked.y, f16tof32(inp.border_color), 1.0);
            return lerp(grad, bc, border_mix);
        }
    "#;

    let vs = compile_hlsl_stage_opt("e360_iced_vs", src, "vs_main", "vs_5_0");
    let ps = compile_hlsl_stage_opt("e360_iced_ps", src, "ps_main", "ps_5_0");
    let pso_bindings = merge_bindings(&[&vs.bindings, &ps.bindings]);

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QuadInstance {
        color_0_3: [u32; 4],
        color_4_7: [u32; 4],
        offsets_0_7: [u32; 4],
        direction: [f32; 2],
        pos: [f32; 2],
        size: [f32; 2],
        border_radius: [f32; 4],
        border_color: u32,
        border_width: f32,
    }
    let stride = std::mem::size_of::<QuadInstance>() as u32;
    let c0 = pack_rgba_f16(1.0, 0.0, 0.0, 1.0); // t=0.0: red
    let c1 = pack_rgba_f16(0.0, 1.0, 0.0, 1.0); // t=0.333: green
    let c2 = pack_rgba_f16(0.0, 0.0, 1.0, 1.0); // t=0.666: blue
    let c3 = pack_rgba_f16(1.0, 1.0, 1.0, 1.0); // t=1.0: white

    let inst_fill = QuadInstance {
        color_0_3: [c0[0], c0[1], c1[0], c1[1]],
        color_4_7: [c2[0], c2[1], c3[0], c3[1]],
        offsets_0_7: [pack_2x_f16(0.0, 0.333), pack_2x_f16(0.666, 1.0), 0, 0],
        direction: [1.0, 0.0],
        pos: [0.0, 0.0],
        size: [W as f32, H as f32],
        border_radius: [0.0; 4],
        border_color: u32::from(cpu_f32_to_f16(1.0)),
        border_width: 0.0,
    };
    let inst_border = QuadInstance {
        border_color: u32::from(cpu_f32_to_f16(1.0)),
        border_width: 2.0, // border_mix = 0.5 -> pulls blue toward 1.0
        ..inst_fill
    };

    let mut inst_bytes = Vec::with_capacity(stride as usize * 2);
    for inst in [inst_fill, inst_border] {
        let p = (&inst as *const QuadInstance).cast::<u8>();
        let slice = unsafe { std::slice::from_raw_parts(p, stride as usize) };
        inst_bytes.extend_from_slice(slice);
    }

    let ib_bytes = u32s_to_bytes(&[0, 1, 2, 1, 3, 2]);
    // Orthographic mapping [0..64] -> NDC [-1..1]
    let mut cb_bytes = f32s_to_bytes(&[
        2.0 / W as f32,
        0.0,
        0.0,
        -1.0,
        0.0,
        2.0 / H as f32,
        0.0,
        -1.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
        0.0,
        0.0,
    ]);
    cb_bytes.resize(256, 0);

    let input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_UINT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 1,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_UINT,
            input_slot: 0,
            aligned_byte_offset: 16,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_UINT,
            input_slot: 0,
            aligned_byte_offset: 32,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 1,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 48,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 56,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 2,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 64,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 3,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 72,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 2,
            dxgi_format: DXGI_FORMAT_R32_UINT,
            input_slot: 0,
            aligned_byte_offset: 88,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 4,
            dxgi_format: DXGI_FORMAT_R32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 92,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
    ];

    let pso = default_gfx_pso(
        360_020,
        vs,
        ps,
        pso_bindings.clone(),
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let (cb_k, cb_b) = find_spv_binding(&pso_bindings, 0, 0);

    let resources = vec![
        buffer_spec(1, 256, true, false),
        buffer_spec(2, inst_bytes.len(), true, false),
        buffer_spec(3, ib_bytes.len(), true, false),
        tex2d_spec(10, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        tex2d_spec(11, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buffer_spec(20, BUF_BYTES, false, true),
        buffer_spec(21, BUF_BYTES, false, true),
    ];
    let uploads = [
        (1u64, cb_bytes.as_slice()),
        (2u64, inst_bytes.as_slice()),
        (3u64, ib_bytes.as_slice()),
    ];
    let cb_slot = vec![D3d12ExecBoundSlot {
        kind: cb_k,
        spirv_binding: cb_b,
        stages: SHADER_STAGE_VS_PS,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id: 1,
            offset: 0,
            size: 256,
        },
    }];

    let cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 7,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 8,
            src_offset: 0,
            row_pitch: 16,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(2, 0, stride)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((3, 0, DXGI_FORMAT_R32_UINT))),
        // Pass 1: border_width = 0.0
        D3d12ExecCommand::ClearRtv {
            resource_id: 10,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: 10,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: 360_020,
            bindings: cb_slot.clone(),
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        // Pass 2: border_width = 2.0 (f32tof16 -> f16tof32 roundtrip path)
        D3d12ExecCommand::ClearRtv {
            resource_id: 11,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: 11,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: 360_020,
            bindings: cb_slot,
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 20,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 10,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 21,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 11,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let readbacks = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &[(20, BUF_BYTES), (21, BUF_BYTES)],
        &[pso],
        &[],
        &cmds,
        "iced_wgpu gradient quad batch",
    );

    let fill_buf = find_rb(&readbacks, 20);
    let border_buf = find_rb(&readbacks, 21);

    let eval_expected = |x: usize, border_mix: f32| -> [u8; 4] {
        let t = ((x as f32 + 0.5) / W as f32).clamp(0.0, 1.0);
        let s01 = (t / 0.333f32).clamp(0.0, 1.0);
        let s12 = ((t - 0.333f32) / (0.666f32 - 0.333f32)).clamp(0.0, 1.0);
        let s23 = ((t - 0.666f32) / (1.0f32 - 0.666f32)).clamp(0.0, 1.0);
        let mut g = [1.0 - s01, s01, 0.0f32, 1.0];
        g = [
            g[0] * (1.0 - s12),
            g[1] * (1.0 - s12),
            g[2] * (1.0 - s12) + s12,
            1.0,
        ];
        g = [
            g[0] * (1.0 - s23) + s23,
            g[1] * (1.0 - s23) + s23,
            g[2] * (1.0 - s23) + s23,
            1.0,
        ];
        let b = g[2] * (1.0 - border_mix) + border_mix;
        [
            (g[0] * 255.0).round() as u8,
            (g[1] * 255.0).round() as u8,
            (b * 255.0).round() as u8,
            255,
        ]
    };

    for x in [1usize, 10, 21, 32, 42, 53, 62] {
        let actual = read_rgba(fill_buf, ROW_PITCH as usize, x, 32);
        let expected = eval_expected(x, 0.0);
        assert_rgba_near(actual, expected, 3, &format!("iced fill x={x}"));

        let actual_b = read_rgba(border_buf, ROW_PITCH as usize, x, 32);
        let expected_b = eval_expected(x, 0.5);
        assert_rgba_near(actual_b, expected_b, 3, &format!("iced border x={x}"));
    }

    eprintln!("[entry360] iced_wgpu gradient quad VS+PS live render & pixel readback PASS");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry360_sampler_comparison_pcf_and_border_colors_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("sampler_cmp_border") else {
        return;
    };
    let supports_custom_border = exec.vulkan_device().adapter_info().custom_border_color;

    // Part 1: SamplerComparisonState (SampleCmp + SampleCmpLevelZero + GatherCmp).
    // 4x4 R32_FLOAT shadow map: left 2 columns = 0.25, right 2 columns = 0.75.
    // D3D12 & Vulkan compare `ref_z <cmp_op> texel_depth`:
    //   LESS_EQUAL ref=0.5: left (0.5 <= 0.25) = 0.0, right (0.5 <= 0.75) = 1.0, seam PCF ~0.5
    //   GREATER    ref=0.5: left (0.5 >  0.25) = 1.0, right (0.5 >  0.75) = 0.0, seam PCF ~0.5
    let cmp_vs_hlsl = r#"
        struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
        VSOut main(uint vid : SV_VertexID) {
            VSOut o;
            float2 uv = float2((vid == 1u) ? 2.0 : 0.0, (vid == 2u) ? 2.0 : 0.0);
            o.uv = uv;
            o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
            return o;
        }
    "#;
    let cmp_ps_hlsl = r#"
        cbuffer CmpParams : register(b0) { float ref_z; float3 _pad; };
        Texture2D<float> shadow_tex : register(t0);
        SamplerComparisonState cmp_samp : register(s0);
        struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
        float4 main(PSIn inp) : SV_Target0 {
            float sc = shadow_tex.SampleCmp(cmp_samp, inp.uv, ref_z);
            float scl0 = shadow_tex.SampleCmpLevelZero(cmp_samp, inp.uv, ref_z);
            float4 gc = shadow_tex.GatherCmp(cmp_samp, float2(0.5, 0.5), ref_z);
            float g_avg = (gc.x + gc.y + gc.z + gc.w) * 0.25;
            return float4(sc, scl0, g_avg, 1.0);
        }
    "#;

    let border_vs_hlsl = cmp_vs_hlsl;
    let border_ps_hlsl = r#"
        Texture2D<float4> src_tex : register(t0);
        SamplerState samp : register(s0);
        struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
        float4 main(PSIn inp) : SV_Target0 {
            // Map [0,1] -> [-0.5, 1.5] so corners sample outside [0,1] border region.
            float2 sample_uv = inp.uv * 2.0 - 0.5;
            return src_tex.SampleLevel(samp, sample_uv, 0.0);
        }
    "#;

    let cmp_vs = compile_hlsl_stage_opt("e360_cmp_vs", cmp_vs_hlsl, "main", "vs_5_0");
    let cmp_ps = compile_hlsl_stage_opt("e360_cmp_ps", cmp_ps_hlsl, "main", "ps_5_0");
    let cmp_bindings = merge_bindings(&[&cmp_vs.bindings, &cmp_ps.bindings]);
    let pso_cmp = default_gfx_pso(
        360_030,
        cmp_vs,
        cmp_ps,
        cmp_bindings.clone(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let b_vs = compile_hlsl_stage_opt("e360_border_vs", border_vs_hlsl, "main", "vs_5_0");
    let b_ps = compile_hlsl_stage_opt("e360_border_ps", border_ps_hlsl, "main", "ps_5_0");
    let b_bindings = merge_bindings(&[&b_vs.bindings, &b_ps.bindings]);
    let pso_border = default_gfx_pso(
        360_031,
        b_vs,
        b_ps,
        b_bindings.clone(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let cmp_border_ps_hlsl = r#"
        Texture2D<float> shadow_tex : register(t0);
        SamplerComparisonState cmp_samp : register(s0);
        struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
        float4 main(PSIn inp) : SV_Target0 {
            float2 sample_uv = inp.uv * 2.0 - 0.5;
            float s = shadow_tex.SampleCmpLevelZero(cmp_samp, sample_uv, 0.5);
            return float4(s, s, s, 1.0);
        }
    "#;
    let cb_vs = compile_hlsl_stage_opt("e360_cmp_border_vs", cmp_vs_hlsl, "main", "vs_5_0");
    let cb_ps = compile_hlsl_stage_opt("e360_cmp_border_ps", cmp_border_ps_hlsl, "main", "ps_5_0");
    let cb_bindings = merge_bindings(&[&cb_vs.bindings, &cb_ps.bindings]);
    let pso_cmp_border = default_gfx_pso(
        360_032,
        cb_vs,
        cb_ps,
        cb_bindings.clone(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    const W: u32 = 16;
    const H: u32 = 16;
    const RP: u32 = W * 4;
    const RB_BYTES: usize = (RP * H) as usize;

    let mut shadow_data = Vec::with_capacity(16);
    for _y in 0..4 {
        shadow_data.extend_from_slice(&[0.25f32, 0.25, 0.75, 0.75]);
    }
    let shadow_bytes = f32s_to_bytes(&shadow_data);
    // 4x4 R32_FLOAT equality map: left 2 columns = 0.25, right 2 columns = 0.125.
    let mut eq_data = Vec::with_capacity(16);
    for _y in 0..4 {
        eq_data.extend_from_slice(&[0.25f32, 0.25, 0.125, 0.125]);
    }
    let eq_bytes = f32s_to_bytes(&eq_data);
    // 2x2 solid magenta texture for border tests.
    let magenta_bytes: Vec<u8> = [255u8, 0, 255, 255].repeat(4);

    let mut cb_05 = f32s_to_bytes(&[0.5, 0.0, 0.0, 0.0]);
    cb_05.resize(256, 0);
    let mut cb_025 = f32s_to_bytes(&[0.25, 0.0, 0.0, 0.0]);
    cb_025.resize(256, 0);

    let resources = vec![
        tex2d_spec(1, 4, 4, 1, DXGI_FORMAT_R32_FLOAT, false),
        buffer_spec(2, shadow_bytes.len(), true, false),
        tex2d_spec(3, 2, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        buffer_spec(4, magenta_bytes.len(), true, false),
        buffer_spec(5, 256, true, false), // cb ref=0.5
        buffer_spec(6, 256, true, false), // cb ref=0.25
        tex2d_spec(7, 4, 4, 1, DXGI_FORMAT_R32_FLOAT, false),
        buffer_spec(8, eq_bytes.len(), true, false),
        tex2d_spec(10, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buffer_spec(20, RB_BYTES, false, true), // cmp LESS_EQUAL linear ref=0.5
        buffer_spec(21, RB_BYTES, false, true), // cmp GREATER linear ref=0.5
        buffer_spec(22, RB_BYTES, false, true), // cmp LESS_EQUAL point ref=0.25
        buffer_spec(23, RB_BYTES, false, true), // border TRANSPARENT_BLACK
        buffer_spec(24, RB_BYTES, false, true), // border OPAQUE_BLACK
        buffer_spec(25, RB_BYTES, false, true), // border OPAQUE_WHITE
        buffer_spec(26, RB_BYTES, false, true), // border custom RGBA (if supported)
        buffer_spec(27, RB_BYTES, false, true), // cmp + border OPAQUE_WHITE
        buffer_spec(28, RB_BYTES, false, true), // cmp + border OPAQUE_BLACK
    ];

    let uploads = [
        (2u64, shadow_bytes.as_slice()),
        (4u64, magenta_bytes.as_slice()),
        (5u64, cb_05.as_slice()),
        (6u64, cb_025.as_slice()),
        (8u64, eq_bytes.as_slice()),
    ];

    let (cb_k, cb_b) = find_spv_binding(&cmp_bindings, 0, 0);
    let (st_k, st_b) = find_spv_binding(&cmp_bindings, 1, 0);
    let (cs_k, cs_b) = find_spv_binding(&cmp_bindings, 3, 0);

    let (bt_k, bt_b) = find_spv_binding(&b_bindings, 1, 0);
    let (bs_k, bs_b) = find_spv_binding(&b_bindings, 3, 0);

    let mut cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 1,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 2,
            src_offset: 0,
            row_pitch: 16,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 3,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 4,
            src_offset: 0,
            row_pitch: 8,
            width: 2,
            height: 2,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 7,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 8,
            src_offset: 0,
            row_pitch: 16,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
    ];

    let push_cmp_pass = |cmds: &mut Vec<D3d12ExecCommand>,
                         tex_id: u64,
                         cb_id: u64,
                         smp: D3d12ExecResolvedBinding,
                         rb_id: u64| {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: 10,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: 10,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 360_030,
            bindings: vec![
                D3d12ExecBoundSlot {
                    kind: cb_k,
                    spirv_binding: cb_b,
                    stages: SHADER_STAGE_VS_PS,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: cb_id,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    kind: st_k,
                    spirv_binding: st_b,
                    stages: SHADER_STAGE_VS_PS,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(tex_id, 0, 1),
                },
                D3d12ExecBoundSlot {
                    kind: cs_k,
                    spirv_binding: cs_b,
                    stages: SHADER_STAGE_VS_PS,
                    payload: smp,
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: RP,
            width: W,
            height: H,
            src_tex_id: 10,
            src_mip: 0,
            src_array_slice: 0,
        });
    };

    push_cmp_pass(
        &mut cmds,
        1,
        5,
        sampler_desc(
            D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
            D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            0.0,
            1,
            D3D12_COMPARISON_FUNC_LESS_EQUAL,
            0,
            None,
            0.0,
            1000.0,
        ),
        20,
    );
    push_cmp_pass(
        &mut cmds,
        1,
        5,
        sampler_desc(
            D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
            D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            0.0,
            1,
            D3D12_COMPARISON_FUNC_GREATER,
            0,
            None,
            0.0,
            1000.0,
        ),
        21,
    );
    push_cmp_pass(
        &mut cmds,
        7,
        6,
        sampler_desc(
            D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT,
            D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            0.0,
            1,
            D3D12_COMPARISON_FUNC_LESS_EQUAL,
            0,
            None,
            0.0,
            1000.0,
        ),
        22,
    );

    let push_border_pass =
        |cmds: &mut Vec<D3d12ExecCommand>, smp: D3d12ExecResolvedBinding, rb_id: u64| {
            cmds.push(D3d12ExecCommand::ClearRtv {
                resource_id: 10,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.5, 0.5, 0.5, 0.5],
                rects: Vec::new(),
            });
            cmds.push(D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget {
                    resource_id: 10,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                }],
                dsv: None,
            });
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: 360_031,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        kind: bt_k,
                        spirv_binding: bt_b,
                        stages: SHADER_STAGE_VS_PS,
                        payload: D3d12ExecResolvedBinding::texture_srv_2d(3, 0, 1),
                    },
                    D3d12ExecBoundSlot {
                        kind: bs_k,
                        spirv_binding: bs_b,
                        stages: SHADER_STAGE_VS_PS,
                        payload: smp,
                    },
                ],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: RP,
                width: W,
                height: H,
                src_tex_id: 10,
                src_mip: 0,
                src_array_slice: 0,
            });
        };

    push_border_pass(
        &mut cmds,
        sampler_desc(
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_TEXTURE_ADDRESS_MODE_BORDER,
            0.0,
            1,
            D3D12_COMPARISON_FUNC_NEVER,
            VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
            None,
            0.0,
            1000.0,
        ),
        23,
    );
    push_border_pass(
        &mut cmds,
        sampler_desc(
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_TEXTURE_ADDRESS_MODE_BORDER,
            0.0,
            1,
            D3D12_COMPARISON_FUNC_NEVER,
            VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
            None,
            0.0,
            1000.0,
        ),
        24,
    );
    push_border_pass(
        &mut cmds,
        sampler_desc(
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_TEXTURE_ADDRESS_MODE_BORDER,
            0.0,
            1,
            D3D12_COMPARISON_FUNC_NEVER,
            VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
            None,
            0.0,
            1000.0,
        ),
        25,
    );
    if supports_custom_border {
        push_border_pass(
            &mut cmds,
            sampler_desc(
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
                Some([0.2, 0.8, 0.4, 1.0]),
                0.0,
                1000.0,
            ),
            26,
        );
    }

    let (cbt_k, cbt_b) = find_spv_binding(&cb_bindings, 1, 0);
    let (cbs_k, cbs_b) = find_spv_binding(&cb_bindings, 3, 0);

    let mut readbacks_req = vec![
        (20, RB_BYTES),
        (21, RB_BYTES),
        (22, RB_BYTES),
        (23, RB_BYTES),
        (24, RB_BYTES),
        (25, RB_BYTES),
        (27, RB_BYTES),
        (28, RB_BYTES),
    ];
    if supports_custom_border {
        readbacks_req.push((26, RB_BYTES));
    }

    for (border_color, rb_id) in [
        (VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE, 27u64),
        (VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, 28u64),
    ] {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: 10,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.5, 0.5, 0.5, 0.5],
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: 10,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 360_032,
            bindings: vec![
                D3d12ExecBoundSlot {
                    kind: cbt_k,
                    spirv_binding: cbt_b,
                    stages: SHADER_STAGE_VS_PS,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(1, 0, 1),
                },
                D3d12ExecBoundSlot {
                    kind: cbs_k,
                    spirv_binding: cbs_b,
                    stages: SHADER_STAGE_VS_PS,
                    payload: sampler_desc(
                        D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT,
                        D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                        0.0,
                        1,
                        D3D12_COMPARISON_FUNC_LESS_EQUAL,
                        border_color,
                        None,
                        0.0,
                        1000.0,
                    ),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: RP,
            width: W,
            height: H,
            src_tex_id: 10,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let readbacks = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &readbacks_req,
        &[pso_cmp, pso_border, pso_cmp_border],
        &[],
        &cmds,
        "sampler cmp + border batch",
    );

    // Verify LESS_EQUAL ref=0.5 (Dref <= Dtex: left 0.5 <= 0.25 -> 0, right 0.5 <= 0.75 -> 255, seam PCF ~128).
    let le_buf = find_rb(&readbacks, 20);
    let le_left = read_rgba(le_buf, RP as usize, 2, 8);
    let le_right = read_rgba(le_buf, RP as usize, 13, 8);
    let le_mid_a = read_rgba(le_buf, RP as usize, 7, 8);
    let le_mid_b = read_rgba(le_buf, RP as usize, 8, 8);
    assert_rgba_near(le_left, [0, 0, 128, 255], 4, "cmp LE left");
    assert_rgba_near(le_right, [255, 255, 128, 255], 4, "cmp LE right");
    // PCF blend across the 0.25 | 0.75 seam must be strictly between 0 and 255.
    assert!(
        (le_mid_a[0] > 20 && le_mid_a[0] < 235) || (le_mid_b[0] > 20 && le_mid_b[0] < 235),
        "cmp LE PCF seam expected intermediate value, got x=7:{le_mid_a:?} x=8:{le_mid_b:?}"
    );

    // Verify GREATER ref=0.5 (Dref > Dtex: left 0.5 > 0.25 -> 255, right 0.5 > 0.75 -> 0, seam PCF intermediate).
    let gt_buf = find_rb(&readbacks, 21);
    let gt_left = read_rgba(gt_buf, RP as usize, 2, 8);
    let gt_right = read_rgba(gt_buf, RP as usize, 13, 8);
    let gt_mid_a = read_rgba(gt_buf, RP as usize, 7, 8);
    let gt_mid_b = read_rgba(gt_buf, RP as usize, 8, 8);
    assert_rgba_near(gt_left, [255, 255, 128, 255], 4, "cmp GT left");
    assert_rgba_near(gt_right, [0, 0, 128, 255], 4, "cmp GT right");
    assert!(
        (gt_mid_a[0] > 20 && gt_mid_a[0] < 235) || (gt_mid_b[0] > 20 && gt_mid_b[0] < 235),
        "cmp GT PCF seam expected intermediate value, got x=7:{gt_mid_a:?} x=8:{gt_mid_b:?}"
    );

    // Verify LESS_EQUAL point ref=0.25 against [0.25 | 0.125] (exact equality 0.25 <= 0.25 -> 255, 0.25 <= 0.125 -> 0).
    let eq_buf = find_rb(&readbacks, 22);
    assert_rgba_near(
        read_rgba(eq_buf, RP as usize, 2, 8),
        [255, 255, 128, 255],
        4,
        "cmp LE eq left",
    );
    assert_rgba_near(
        read_rgba(eq_buf, RP as usize, 13, 8),
        [0, 0, 128, 255],
        4,
        "cmp LE eq right",
    );

    // Verify border colors (outside at (1, 1) and inside at (8, 8)).
    let b_trans = find_rb(&readbacks, 23);
    assert_rgba_near(
        read_rgba(b_trans, RP as usize, 1, 1),
        [0, 0, 0, 0],
        1,
        "border TRANSPARENT_BLACK out",
    );
    assert_rgba_near(
        read_rgba(b_trans, RP as usize, 8, 8),
        [255, 0, 255, 255],
        1,
        "border TRANSPARENT_BLACK in",
    );

    let b_black = find_rb(&readbacks, 24);
    assert_rgba_near(
        read_rgba(b_black, RP as usize, 1, 1),
        [0, 0, 0, 255],
        1,
        "border OPAQUE_BLACK out",
    );
    assert_rgba_near(
        read_rgba(b_black, RP as usize, 8, 8),
        [255, 0, 255, 255],
        1,
        "border OPAQUE_BLACK in",
    );

    let b_white = find_rb(&readbacks, 25);
    assert_rgba_near(
        read_rgba(b_white, RP as usize, 1, 1),
        [255, 255, 255, 255],
        1,
        "border OPAQUE_WHITE out",
    );
    assert_rgba_near(
        read_rgba(b_white, RP as usize, 8, 8),
        [255, 0, 255, 255],
        1,
        "border OPAQUE_WHITE in",
    );

    if supports_custom_border {
        let b_cust = find_rb(&readbacks, 26);
        assert_rgba_near(
            read_rgba(b_cust, RP as usize, 1, 1),
            [51, 204, 102, 255],
            2,
            "border CUSTOM RGBA out",
        );
        assert_rgba_near(
            read_rgba(b_cust, RP as usize, 8, 8),
            [255, 0, 255, 255],
            1,
            "border CUSTOM RGBA in",
        );
    }

    // Verify comparison sampler + BORDER (ref=0.5 LESS_EQUAL border_depth):
    //   OPAQUE_WHITE (1.0): 0.5 <= 1.0 -> 255 (lit outside shadow frustum)
    //   OPAQUE_BLACK (0.0): 0.5 <= 0.0 -> 0   (shadowed outside shadow frustum)
    let cb_white = find_rb(&readbacks, 27);
    assert_rgba_near(
        read_rgba(cb_white, RP as usize, 1, 1),
        [255, 255, 255, 255],
        2,
        "cmp border WHITE out",
    );
    let cb_black = find_rb(&readbacks, 28);
    assert_rgba_near(
        read_rgba(cb_black, RP as usize, 1, 1),
        [0, 0, 0, 255],
        2,
        "cmp border BLACK out",
    );

    eprintln!(
        "[entry360] SamplerComparisonState (LE/GT PCF + point + GatherCmp) & border colors (custom={supports_custom_border}) PASS"
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry360_sampler_lod_bias_clamp_aniso_and_gather_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("sampler_lod_aniso_gather") else {
        return;
    };
    let supports_aniso = exec.vulkan_device().supports_sampler_anisotropy();

    let vs_hlsl = r#"
        struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
        VSOut main(uint vid : SV_VertexID) {
            VSOut o;
            float2 uv = float2((vid == 1u) ? 2.0 : 0.0, (vid == 2u) ? 2.0 : 0.0);
            o.uv = uv;
            o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
            return o;
        }
    "#;
    let ps_sample_hlsl = r#"
        cbuffer UvScale : register(b0) { float2 uv_scale; float2 _pad; };
        Texture2D<float4> src_tex : register(t0);
        SamplerState samp : register(s0);
        struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
        float4 main(PSIn inp) : SV_Target0 {
            return src_tex.Sample(samp, inp.uv * uv_scale);
        }
    "#;
    let ps_gather_hlsl = r#"
        Texture2D<float4> src_tex : register(t0);
        SamplerState samp : register(s0);
        RWStructuredBuffer<uint> out_g : register(u0);
        [numthreads(1, 1, 1)]
        void cs_main(uint3 tid : SV_DispatchThreadID) {
            float2 uv = float2(0.5, 0.5);
            float4 gr = src_tex.Gather(samp, uv);
            float4 gg = src_tex.GatherGreen(samp, uv);
            float4 gb = src_tex.GatherBlue(samp, uv);
            float4 ga = src_tex.GatherAlpha(samp, uv);
            out_g[0] = asuint(gr.x); out_g[1] = asuint(gr.y); out_g[2] = asuint(gr.z); out_g[3] = asuint(gr.w);
            out_g[4] = asuint(gg.x); out_g[5] = asuint(gg.y); out_g[6] = asuint(gg.z); out_g[7] = asuint(gg.w);
            out_g[8] = asuint(gb.x); out_g[9] = asuint(gb.y); out_g[10] = asuint(gb.z); out_g[11] = asuint(gb.w);
            out_g[12] = asuint(ga.x); out_g[13] = asuint(ga.y); out_g[14] = asuint(ga.z); out_g[15] = asuint(ga.w);
        }
    "#;

    let vs = compile_hlsl_stage_opt("e360_lod_vs", vs_hlsl, "main", "vs_5_0");
    let ps = compile_hlsl_stage_opt("e360_lod_ps", ps_sample_hlsl, "main", "ps_5_0");
    let pso_bindings = merge_bindings(&[&vs.bindings, &ps.bindings]);
    let pso_sample = default_gfx_pso(
        360_040,
        vs,
        ps,
        pso_bindings.clone(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let cs_gather = compile_hlsl_stage_opt("e360_gather_cs", ps_gather_hlsl, "cs_main", "cs_5_0");
    let pso_gather = D3d12ExecComputePsoSpec {
        id: 360_041,
        bindings: cs_gather.bindings.clone(),
        cs_spirv: cs_gather.spirv,
    };

    // 4-mip 8x8 color pyramid: mip0=RED, mip1=GREEN, mip2=BLUE, mip3=YELLOW.
    let mip0: Vec<u8> = [255u8, 0, 0, 255].repeat(8 * 8);
    let mip1: Vec<u8> = [0u8, 255, 0, 255].repeat(4 * 4);
    let mip2: Vec<u8> = [0u8, 0, 255, 255].repeat(2 * 2);
    let mip3: Vec<u8> = vec![255u8, 255, 0, 255];

    // 64x64 horizontal-stripe texture for anisotropy test (mip0=white/black rows, mip1..6=gray 128).
    let mut stripe_m0 = Vec::with_capacity(64 * 64 * 4);
    for y in 0..64 {
        let v = if y % 2 == 0 { 255u8 } else { 0u8 };
        for _x in 0..64 {
            stripe_m0.extend_from_slice(&[v, v, v, 255]);
        }
    }
    let gray_m1: Vec<u8> = [128u8, 128, 128, 255].repeat(32 * 32);
    let gray_m2: Vec<u8> = [128u8, 128, 128, 255].repeat(16 * 16);
    let gray_m3: Vec<u8> = [128u8, 128, 128, 255].repeat(8 * 8);
    let gray_m4: Vec<u8> = [128u8, 128, 128, 255].repeat(4 * 4);
    let gray_m5: Vec<u8> = [128u8, 128, 128, 255].repeat(2 * 2);
    let gray_m6: Vec<u8> = vec![128u8, 128, 128, 255];

    // 4x4 RGBA8 texture for Gather test: texel (x, y) has distinct R, G, B, A.
    let mut gather_tex = Vec::with_capacity(4 * 4 * 4);
    for y in 0..4u8 {
        for x in 0..4u8 {
            let r = x * 40 + y * 10;
            let g = x * 20 + y * 50;
            let b = 200u8.saturating_sub(x * 30 + y * 15);
            let a = 100 + x * 12 + y * 25;
            gather_tex.extend_from_slice(&[r, g, b, a]);
        }
    }

    let mut cb_1x1 = f32s_to_bytes(&[1.0, 1.0, 0.0, 0.0]);
    cb_1x1.resize(256, 0);
    let mut cb_4x4 = f32s_to_bytes(&[4.0, 4.0, 0.0, 0.0]);
    cb_4x4.resize(256, 0);
    // Compressed heavily in X (du/dx = 16/64) and 1:1 in Y (dv/dy = 1/64).
    let mut cb_aniso = f32s_to_bytes(&[16.0, 1.0, 0.0, 0.0]);
    cb_aniso.resize(256, 0);

    let resources = vec![
        tex2d_spec(1, 8, 8, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        buffer_spec(2, mip0.len(), true, false),
        buffer_spec(3, mip1.len(), true, false),
        buffer_spec(4, mip2.len(), true, false),
        buffer_spec(5, mip3.len(), true, false),
        tex2d_spec(6, 64, 64, 7, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        buffer_spec(7, stripe_m0.len(), true, false),
        buffer_spec(8, gray_m1.len(), true, false),
        buffer_spec(9, gray_m2.len(), true, false),
        buffer_spec(10, gray_m3.len(), true, false),
        buffer_spec(11, gray_m4.len(), true, false),
        buffer_spec(12, gray_m5.len(), true, false),
        buffer_spec(13, gray_m6.len(), true, false),
        tex2d_spec(14, 4, 4, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        buffer_spec(15, gather_tex.len(), true, false),
        buffer_spec(16, 256, true, false), // cb 1x1
        buffer_spec(17, 256, true, false), // cb aniso 16x1
        buffer_spec(18, 256, true, false), // cb 4x4 (implicit LOD = 2)
        tex2d_spec(20, 8, 8, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        tex2d_spec(21, 64, 64, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buffer_spec(30, 8 * 8 * 4, false, true),
        buffer_spec(31, 8 * 8 * 4, false, true),
        buffer_spec(32, 8 * 8 * 4, false, true),
        buffer_spec(33, 8 * 8 * 4, false, true),
        buffer_spec(34, 8 * 8 * 4, false, true),
        buffer_spec(35, 8 * 8 * 4, false, true),
        buffer_spec(36, 64 * 64 * 4, false, true), // iso
        buffer_spec(37, 64 * 64 * 4, false, true), // aniso=16
        buffer_spec(38, 64, false, true),          // gather output (16 floats)
        buffer_spec(39, 8 * 8 * 4, false, true),   // negative bias=-2 -> mip0 RED
    ];

    let uploads = [
        (2u64, mip0.as_slice()),
        (3u64, mip1.as_slice()),
        (4u64, mip2.as_slice()),
        (5u64, mip3.as_slice()),
        (7u64, stripe_m0.as_slice()),
        (8u64, gray_m1.as_slice()),
        (9u64, gray_m2.as_slice()),
        (10u64, gray_m3.as_slice()),
        (11u64, gray_m4.as_slice()),
        (12u64, gray_m5.as_slice()),
        (13u64, gray_m6.as_slice()),
        (15u64, gather_tex.as_slice()),
        (16u64, cb_1x1.as_slice()),
        (17u64, cb_aniso.as_slice()),
        (18u64, cb_4x4.as_slice()),
    ];

    let copy_mip =
        |tex_id: u64, mip: u32, buf_id: u64, dim: u32| D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex_id,
            dst_mip: mip,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: buf_id,
            src_offset: 0,
            row_pitch: dim * 4,
            width: dim,
            height: dim,
            depth: 1,
        };

    let mut cmds = vec![
        copy_mip(1, 0, 2, 8),
        copy_mip(1, 1, 3, 4),
        copy_mip(1, 2, 4, 2),
        copy_mip(1, 3, 5, 1),
        copy_mip(6, 0, 7, 64),
        copy_mip(6, 1, 8, 32),
        copy_mip(6, 2, 9, 16),
        copy_mip(6, 3, 10, 8),
        copy_mip(6, 4, 11, 4),
        copy_mip(6, 5, 12, 2),
        copy_mip(6, 6, 13, 1),
        copy_mip(14, 0, 15, 4),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 8.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 8]]),
    ];

    let (cb_k, cb_b) = find_spv_binding(&pso_bindings, 0, 0);
    let (tx_k, tx_b) = find_spv_binding(&pso_bindings, 1, 0);
    let (sm_k, sm_b) = find_spv_binding(&pso_bindings, 3, 0);

    struct LodCase {
        cb_id: u64,
        bias: f32,
        min_l: f32,
        max_l: f32,
        rb_id: u64,
        expected: [u8; 4],
        label: &'static str,
    }
    let lod_cases = [
        LodCase {
            cb_id: 16,
            bias: 0.0,
            min_l: 0.0,
            max_l: 3.0,
            rb_id: 30,
            expected: [255, 0, 0, 255],
            label: "bias=0 -> mip0 RED",
        },
        LodCase {
            cb_id: 16,
            bias: 1.0,
            min_l: 0.0,
            max_l: 3.0,
            rb_id: 31,
            expected: [0, 255, 0, 255],
            label: "bias=1 -> mip1 GREEN",
        },
        LodCase {
            cb_id: 16,
            bias: 2.0,
            min_l: 0.0,
            max_l: 3.0,
            rb_id: 32,
            expected: [0, 0, 255, 255],
            label: "bias=2 -> mip2 BLUE",
        },
        LodCase {
            cb_id: 16,
            bias: 0.0,
            min_l: 2.0,
            max_l: 3.0,
            rb_id: 33,
            expected: [0, 0, 255, 255],
            label: "minLOD=2 -> mip2 BLUE",
        },
        LodCase {
            cb_id: 16,
            bias: 3.0,
            min_l: 0.0,
            max_l: 1.0,
            rb_id: 34,
            expected: [0, 255, 0, 255],
            label: "bias=3 maxLOD=1 -> mip1 GREEN",
        },
        LodCase {
            cb_id: 16,
            bias: 3.0,
            min_l: 2.0,
            max_l: 2.0,
            rb_id: 35,
            expected: [0, 0, 255, 255],
            label: "min=max=2 -> mip2 BLUE",
        },
        LodCase {
            cb_id: 18,
            bias: -2.0,
            min_l: 0.0,
            max_l: 3.0,
            rb_id: 39,
            expected: [255, 0, 0, 255],
            label: "implicit=2 bias=-2 -> mip0 RED",
        },
    ];
    for case in &lod_cases {
        let cb_id = case.cb_id;
        let bias = case.bias;
        let min_l = case.min_l;
        let max_l = case.max_l;
        let rb_id = case.rb_id;
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: 20,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 360_040,
            bindings: vec![
                D3d12ExecBoundSlot {
                    kind: cb_k,
                    spirv_binding: cb_b,
                    stages: SHADER_STAGE_VS_PS,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: cb_id,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    kind: tx_k,
                    spirv_binding: tx_b,
                    stages: SHADER_STAGE_VS_PS,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(1, 0, 4),
                },
                D3d12ExecBoundSlot {
                    kind: sm_k,
                    spirv_binding: sm_b,
                    stages: SHADER_STAGE_VS_PS,
                    payload: sampler_desc(
                        D3D12_FILTER_MIN_MAG_MIP_POINT,
                        D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                        bias,
                        1,
                        D3D12_COMPARISON_FUNC_NEVER,
                        0,
                        None,
                        min_l,
                        max_l,
                    ),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: 32,
            width: 8,
            height: 8,
            src_tex_id: 20,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    // Anisotropy vs isotropic on 64x64 RT.
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, 64.0, 64.0, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 64, 64]]));
    for (filter, max_aniso, rb_id) in [
        (D3D12_FILTER_MIN_MAG_MIP_LINEAR, 1u32, 36u64),
        (D3D12_FILTER_ANISOTROPIC, 16u32, 37u64),
    ] {
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: 21,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 360_040,
            bindings: vec![
                D3d12ExecBoundSlot {
                    kind: cb_k,
                    spirv_binding: cb_b,
                    stages: SHADER_STAGE_VS_PS,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: 17,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    kind: tx_k,
                    spirv_binding: tx_b,
                    stages: SHADER_STAGE_VS_PS,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(6, 0, 7),
                },
                D3d12ExecBoundSlot {
                    kind: sm_k,
                    spirv_binding: sm_b,
                    stages: SHADER_STAGE_VS_PS,
                    payload: sampler_desc(
                        filter,
                        D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                        0.0,
                        max_aniso,
                        D3D12_COMPARISON_FUNC_NEVER,
                        0,
                        None,
                        0.0,
                        6.0,
                    ),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: 64 * 4,
            width: 64,
            height: 64,
            src_tex_id: 21,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    // Gather compute dispatch.
    let (gt_k, gt_b) = find_spv_binding(&cs_gather.bindings, 1, 0);
    let (gs_k, gs_b) = find_spv_binding(&cs_gather.bindings, 3, 0);
    let (gu_k, gu_b) = find_spv_binding(&cs_gather.bindings, 4, 0);
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 360_041,
        bindings: vec![
            D3d12ExecBoundSlot {
                kind: gt_k,
                spirv_binding: gt_b,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::texture_srv_2d(14, 0, 1),
            },
            D3d12ExecBoundSlot {
                kind: gs_k,
                spirv_binding: gs_b,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: sampler_desc(
                    D3D12_FILTER_MIN_MAG_MIP_POINT,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    0.0,
                    1,
                    D3D12_COMPARISON_FUNC_NEVER,
                    0,
                    None,
                    0.0,
                    0.0,
                ),
            },
            D3d12ExecBoundSlot {
                kind: gu_k,
                spirv_binding: gu_b,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 38,
                    offset: 0,
                    size: 64,
                },
            },
        ],
        x: 1,
        y: 1,
        z: 1,
    });

    let readbacks_req = vec![
        (30, 8 * 8 * 4),
        (31, 8 * 8 * 4),
        (32, 8 * 8 * 4),
        (33, 8 * 8 * 4),
        (34, 8 * 8 * 4),
        (35, 8 * 8 * 4),
        (36, 64 * 64 * 4),
        (37, 64 * 64 * 4),
        (38, 64),
        (39, 8 * 8 * 4),
    ];

    let readbacks = run_batch(
        &mut exec,
        &resources,
        &uploads,
        &readbacks_req,
        &[pso_sample],
        &[pso_gather],
        &cmds,
        "lod/aniso/gather batch",
    );

    // 1. Check MipLODBias + MinLOD/MaxLOD clamping.
    for case in &lod_cases {
        let buf = find_rb(&readbacks, case.rb_id);
        let px = read_rgba(buf, 32, 4, 4);
        assert_rgba_near(px, case.expected, 2, case.label);
    }

    // 2. Check MaxAnisotropy=16 vs isotropic stripe contrast along Y column x=32.
    let iso_buf = find_rb(&readbacks, 36);
    let aniso_buf = find_rb(&readbacks, 37);
    let range_y = |buf: &[u8]| -> u8 {
        let mut mn = 255u8;
        let mut mx = 0u8;
        for y in 4..60 {
            let v = read_rgba(buf, 64 * 4, 32, y)[0];
            mn = mn.min(v);
            mx = mx.max(v);
        }
        mx.saturating_sub(mn)
    };
    let iso_contrast = range_y(iso_buf);
    let aniso_contrast = range_y(aniso_buf);
    eprintln!(
        "[entry360] anisotropy contrast check: iso_range={iso_contrast} aniso16_range={aniso_contrast} supports_aniso={supports_aniso}"
    );
    assert!(
        iso_contrast <= 8,
        "isotropic sampler should blur to flat gray mip, got contrast={iso_contrast}"
    );
    if supports_aniso {
        assert!(
            aniso_contrast >= 100,
            "anisotropic=16 sampler should preserve horizontal stripes, got contrast={aniso_contrast}"
        );
    }

    // 3. Check Texture2D.Gather component order:
    // At UV (0.5, 0.5) on a 4x4 texture, HLSL Gather returns:
    //   x = texel(1, 2), y = texel(2, 2), z = texel(2, 1), w = texel(1, 1)
    let g_u32 = bytes_to_u32s(find_rb(&readbacks, 38));
    let texel = |x: usize, y: usize| -> [f32; 4] {
        let off = (y * 4 + x) * 4;
        [
            gather_tex[off] as f32 / 255.0,
            gather_tex[off + 1] as f32 / 255.0,
            gather_tex[off + 2] as f32 / 255.0,
            gather_tex[off + 3] as f32 / 255.0,
        ]
    };
    let quad = [texel(1, 2), texel(2, 2), texel(2, 1), texel(1, 1)];
    let chan_names = ["Gather(R)", "GatherGreen", "GatherBlue", "GatherAlpha"];
    for ch in 0..4 {
        for comp in 0..4 {
            let got = f32::from_bits(g_u32[ch * 4 + comp]);
            let exp = quad[comp][ch];
            assert!(
                (got - exp).abs() <= (1.5 / 255.0),
                "{} comp {comp}: expected {exp:.5}, got {got:.5}",
                chan_names[ch]
            );
        }
    }

    eprintln!("[entry360] MipLODBias + MinLOD/MaxLOD + MaxAnisotropy=16 + Gather(RGBA) PASS");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
