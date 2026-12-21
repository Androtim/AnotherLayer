//! Entry #504: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for Entry #502
//! matrix and math intrinsics plus rapid dynamic-PSO / multi-zone streaming eviction stress.
//!
//! Covers:
//! 1. `cs_6_6` live execution verifying exact numeric results for:
//!    - All 6 non-square float matrix dimensions (`float2x3`, `float3x2`, `float3x4`,
//!      `float4x3`, `float2x4`, `float4x2`) with `mul(M, v)`, `mul(v, M)`, `mul(M1, M2)`,
//!      `transpose()`, and `determinant()`.
//!    - Integer matrices (`int2x3`, `int2x2`) verifying Entry #502 `OpTypeArray` lowering
//!      works live on Vulkan (including `cbuffer` uniform layout, `transpose`, scalar mul,
//!      and `determinant`).
//!    - Math intrinsics: `fmod` and float `%` (negative dividends matching HLSL truncation
//!      semantics vs GLSL `mod`), `modf`, `frexp`, `ldexp`, `cross`, `reflect`, `refract`
//!      (normal + total internal reflection), and `smoothstep` (including scalar-x broadcast).
//! 2. `ps_6_6` live execution rendering 8 verification pixels into `R32G32B32A32_FLOAT` and
//!    checking exact numeric readback against CPU references.
//! 3. Rapid dynamic-PSO / multi-zone streaming resource creation, eviction, re-residency,
//!    and destruction stress test verifying exact output and zero leaked allocations.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_ALL_GFX: u32 = SHADER_STAGE_VERTEX_BIT | SHADER_STAGE_FRAGMENT_BIT;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;

const OP_F_MOD: u16 = 141;
const OP_TYPE_MATRIX: u16 = 24;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;

const FULLSCREEN_TRI_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}
"#;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry504")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry504_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf, bool)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry504 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let is_llvmpipe = info.device_name.to_ascii_lowercase().contains("llvmpipe");
    eprintln!(
        "[entry504] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} llvmpipe={is_llvmpipe}",
        info.device_name, info.vendor_id, info.device_id
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir, is_llvmpipe))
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
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt, bindings)
}

fn count_spirv_op(words: &[u32], opcode: u16) -> usize {
    let mut idx = 5usize;
    let mut count = 0usize;
    while idx < words.len() {
        let w0 = words[idx];
        let wc = (w0 >> 16) as usize;
        let op = (w0 & 0xFFFF) as u16;
        if wc == 0 || idx + wc > words.len() {
            break;
        }
        if op == opcode {
            count += 1;
        }
        idx += wc;
    }
    count
}

fn assert_all_op_type_matrix_are_float(words: &[u32], label: &str) {
    let mut float_ids = std::collections::HashSet::new();
    let mut vec_elem = std::collections::HashMap::new();
    let mut idx = 5usize;
    while idx < words.len() {
        let w0 = words[idx];
        let wc = (w0 >> 16) as usize;
        let op = (w0 & 0xFFFF) as u16;
        if wc == 0 || idx + wc > words.len() {
            break;
        }
        if op == OP_TYPE_FLOAT && wc >= 3 {
            float_ids.insert(words[idx + 1]);
        } else if op == OP_TYPE_VECTOR && wc >= 4 {
            vec_elem.insert(words[idx + 1], words[idx + 2]);
        } else if op == OP_TYPE_MATRIX && wc >= 4 {
            let col_ty = words[idx + 2];
            let elem_ty = vec_elem.get(&col_ty).copied().unwrap_or(0);
            assert!(
                float_ids.contains(&elem_ty),
                "{label}: OpTypeMatrix column {col_ty} has non-float element {elem_ty}"
            );
        }
        idx += wc;
    }
}

fn make_buffer_spec(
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

fn make_tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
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
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn assert_vec4_close(label: &str, got: [f32; 4], exp: [f32; 4], eps: f32) {
    for i in 0..4 {
        let diff = (got[i] - exp[i]).abs();
        assert!(
            got[i].is_finite() && diff <= eps,
            "{label}[{i}]: got={} exp={} diff={} (eps={eps}) full_got={got:?} full_exp={exp:?}",
            got[i],
            exp[i],
            diff
        );
    }
}

// Shared HLSL helper snippet computing all Entry #502 non-square matrix and math intrinsic checks.
// Returns `float4` for slot index `slot` (0..24 for CS, 0..8 for PS).
const SHARED_INT_MAT_CB: &str = r#"
cbuffer IntMatCB : register(b0) {
    int2x3 gI23;
    int2x2 gI22;
    float4 gFmodArgs; // (-5.5, 2.0, 5.5, -2.0)
    float4 gMiscArgs; // (-3.75, 6.0, -0.375, 0.35)
};
"#;

const SHARED_MATRIX_MATH_HELPERS: &str = r#"
float4 eval_case(uint slot) {
    // Explicit row-major construction avoids any cbuffer packing ambiguity for float matrices.
    float2x3 m23 = float2x3(
        1.0,  2.0,  3.0,
        4.0,  5.0,  6.0
    );
    float3x2 m32 = float3x2(
        7.0,  8.0,
        9.0, 10.0,
       11.0, 12.0
    );
    float3x4 m34 = float3x4(
        1.0,  2.0,  0.0, -1.0,
        0.5,  3.0,  1.0,  2.0,
       -2.0,  0.0,  4.0,  1.5
    );
    float4x3 m43 = float4x3(
        2.0,  1.0,  0.0,
       -1.0,  0.5,  3.0,
        1.0, -2.0,  1.0,
        0.5,  1.5, -1.0
    );
    float2x4 m24 = float2x4(
        1.0, -1.0,  2.0,  0.5,
        3.0,  0.0, -2.0,  4.0
    );
    float4x2 m42 = float4x2(
        1.0,  2.0,
       -1.0,  3.0,
        0.5, -2.0,
        4.0,  1.0
    );
    float4x4 m44 = float4x4(
        2.0, 0.0, 1.0, 0.0,
        0.0, 3.0, 0.0, 1.0,
        1.0, 0.0, 2.0, 0.0,
        0.0, 1.0, 0.0, 2.0
    );
    float2 v2 = float2(1.0, -2.0);
    float3 v3 = float3(2.0, -1.0, 3.0);
    float4 v4 = float4(1.0, 2.0, -1.0, 0.5);

    // mul(M, v) for all 6 non-square float matrices
    float2 m23_v = mul(m23, v3);
    float3 m32_v = mul(m32, v2);
    float3 m34_v = mul(m34, v4);
    float4 m43_v = mul(m43, v3);
    float2 m24_v = mul(m24, v4);
    float4 m42_v = mul(m42, v2);

    // mul(v, M) for all 6 non-square float matrices
    float3 v_m23 = mul(v2, m23);
    float2 v_m32 = mul(v3, m32);
    float4 v_m34 = mul(v3, m34);
    float3 v_m43 = mul(v4, m43);
    float4 v_m24 = mul(v2, m24);
    float2 v_m42 = mul(v4, m42);

    // mul(M1, M2) covering all 6 non-square float matrix dimensions
    float2x2 p22 = mul(m23, m32);
    float3x3 p33 = mul(m34, m43);
    float2x4 p24 = mul(m23, m34);
    float4x2 p42 = mul(m43, m32);
    float3x2 p32 = mul(m34, m42);
    float4x3 p43 = mul(m42, m23);

    // transpose() for all 6 non-square float matrices
    float3x2 t23 = transpose(m23);
    float2x3 t32 = transpose(m32);
    float4x3 t34 = transpose(m34);
    float3x4 t43 = transpose(m43);
    float4x2 t24 = transpose(m24);
    float2x4 t42 = transpose(m42);

    // Integer matrices from cbuffer (OpTypeArray uniform lowering)
    int3x2 it32 = transpose(gI23);
    int2x3 imul3 = gI23 * 3;
    float det_i22 = determinant(gI22);

    // Math intrinsics
    float fm_np = fmod(gFmodArgs.x, gFmodArgs.y); // -5.5, 2.0 => -1.5
    float fm_pn = fmod(gFmodArgs.z, gFmodArgs.w); //  5.5,-2.0 =>  1.5
    float fm_nn = fmod(gFmodArgs.x, gFmodArgs.w); // -5.5,-2.0 => -1.5
    float fm_pp = fmod(gFmodArgs.z, gFmodArgs.y); //  5.5, 2.0 =>  1.5
    float rem_np = gFmodArgs.x % gFmodArgs.y;    //  -1.5 (must match fmod, not GLSL mod)
    float rem_pn = gFmodArgs.z % gFmodArgs.w;    //   1.5

    float ip_neg;
    float fp_neg = modf(gMiscArgs.x, ip_neg);    // -3.75 => (-3.0, -0.75)
    float ip_pos;
    float fp_pos = modf(3.25, ip_pos);           //  3.25 => ( 3.0,  0.25)

    float e_pos;
    float m_pos = frexp(gMiscArgs.y, e_pos);     // 6.0 => (0.75, 3.0)
    float e_neg;
    float m_neg = frexp(gMiscArgs.z, e_neg);     // -0.375 => (-0.75, -1.0)
    float rt_pos = ldexp(m_pos, e_pos);          // 6.0
    float rt_neg = ldexp(m_neg, e_neg);          // -0.375

    float3 cr = cross(float3(1.0, 2.0, 3.0), float3(4.0, -5.0, 6.0));
    float3 rf = reflect(float3(1.0, -1.0, 0.0), float3(0.0, 1.0, 0.0));
    float3 rr_ok = refract(float3(0.0, -1.0, 0.0), float3(0.0, 1.0, 0.0), 0.75);
    float3 rr_tir = refract(normalize(float3(0.95, -0.1, 0.0)), float3(0.0, 1.0, 0.0), 2.0);
    float3 rr_ang = refract(normalize(float3(0.6, -0.8, 0.0)), float3(0.0, 1.0, 0.0), 0.5);
    float3 ss_vec = smoothstep(float3(0.0, 0.2, 0.5), float3(1.0, 0.8, 1.5), gMiscArgs.w);

    if (slot == 0u)  return float4(m23_v, m32_v.x, m32_v.y);
    if (slot == 1u)  return float4(m32_v.z, m34_v);
    if (slot == 2u)  return m43_v;
    if (slot == 3u)  return float4(m24_v, m42_v.x, m42_v.y);
    if (slot == 4u)  return float4(m42_v.z, m42_v.w, v_m23.x, v_m23.y);
    if (slot == 5u)  return float4(v_m23.z, v_m32, v_m43.x);
    if (slot == 6u)  return float4(v_m43.y, v_m43.z, v_m42);
    if (slot == 7u)  return v_m34;
    if (slot == 8u)  return v_m24;
    if (slot == 9u)  return float4(p22[0][0], p22[0][1], p22[1][0], p22[1][1]);
    if (slot == 10u) return float4(p24[0][0], p24[0][3], p24[1][2], p24[1][3]);
    if (slot == 11u) return float4(p42[0][0], p42[1][1], p42[2][0], p42[3][1]);
    if (slot == 12u) return float4(p32[0][0], p32[1][1], p32[2][0], p32[2][1]);
    if (slot == 13u) return float4(p43[0][2], p43[1][1], p43[2][0], p43[3][2]);
    if (slot == 14u) return float4(t23[2][1], t32[1][2], t34[3][2], t43[2][3]);
    if (slot == 15u) return float4(t24[3][1], t42[1][3], determinant(p22), determinant(p33));
    if (slot == 16u) return float4(determinant(m44), det_i22, (float)it32[2][1], (float)imul3[1][2]);
    if (slot == 17u) return float4(fm_np, fm_pn, fm_nn, fm_pp);
    if (slot == 18u) return float4(rem_np, rem_pn, ip_neg, fp_neg);
    if (slot == 19u) return float4(ip_pos, fp_pos, m_pos, e_pos);
    if (slot == 20u) return float4(m_neg, e_neg, rt_pos, rt_neg);
    if (slot == 21u) return float4(cr, rf.y);
    if (slot == 22u) return float4(rr_ok.y, rr_tir.x + rr_tir.y + rr_tir.z, rr_ang.x, rr_ang.y);
    return float4(ss_vec, p33[1][2]);
}
"#;

fn build_cb_bytes() -> Vec<u8> {
    // HLSL cbuffer layout with standard column-major matrix columns padded to 16 bytes:
    // - int2x3 gI23 (2 rows x 3 cols) -> column_major occupies 3 vec4 slots (offset 0, 16, 32)
    // - int2x2 gI22 (2 rows x 2 cols) -> column_major occupies 2 vec4 slots (offset 48, 64)
    // - float4 gFmodArgs (offset 80)
    // - float4 gMiscArgs (offset 96)
    // Total: 112 bytes -> pad to 256 bytes.
    //
    // Using column-major packing:
    //   gI23 = [[ 2, -3,  5],
    //           [ 7, 11, -13]]
    //   col0 = (2, 7), col1 = (-3, 11), col2 = (5, -13)
    //   gI22 = [[ 4, -2],
    //           [ 3,  5]] => det = 20 - (-6) = 26
    //   col0 = (4, 3), col1 = (-2, 5)
    let mut bytes = vec![0u8; 256];
    let write_i32 = |buf: &mut [u8], off: usize, v: i32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let write_f32 = |buf: &mut [u8], off: usize, v: f32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    // gI23 columns (row0, row1) at offsets 0, 16, 32
    write_i32(&mut bytes, 0, 2);
    write_i32(&mut bytes, 4, 7);
    write_i32(&mut bytes, 16, -3);
    write_i32(&mut bytes, 20, 11);
    write_i32(&mut bytes, 32, 5);
    write_i32(&mut bytes, 36, -13);
    // gI22 columns at offsets 48, 64
    write_i32(&mut bytes, 48, 4);
    write_i32(&mut bytes, 52, 3);
    write_i32(&mut bytes, 64, -2);
    write_i32(&mut bytes, 68, 5);
    // gFmodArgs at offset 80
    write_f32(&mut bytes, 80, -5.5);
    write_f32(&mut bytes, 84, 2.0);
    write_f32(&mut bytes, 88, 5.5);
    write_f32(&mut bytes, 92, -2.0);
    // gMiscArgs at offset 96
    write_f32(&mut bytes, 96, -3.75);
    write_f32(&mut bytes, 100, 6.0);
    write_f32(&mut bytes, 104, -0.375);
    write_f32(&mut bytes, 108, 0.35);
    bytes
}

fn expected_cases() -> Vec<[f32; 4]> {
    let m23 = [[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]];
    let m32 = [[7.0f32, 8.0], [9.0, 10.0], [11.0, 12.0]];
    let m34 = [
        [1.0f32, 2.0, 0.0, -1.0],
        [0.5, 3.0, 1.0, 2.0],
        [-2.0, 0.0, 4.0, 1.5],
    ];
    let m43 = [
        [2.0f32, 1.0, 0.0],
        [-1.0, 0.5, 3.0],
        [1.0, -2.0, 1.0],
        [0.5, 1.5, -1.0],
    ];
    let m24 = [[1.0f32, -1.0, 2.0, 0.5], [3.0, 0.0, -2.0, 4.0]];
    let m42 = [[1.0f32, 2.0], [-1.0, 3.0], [0.5, -2.0], [4.0, 1.0]];
    let v2 = [1.0f32, -2.0];
    let v3 = [2.0f32, -1.0, 3.0];
    let v4 = [1.0f32, 2.0, -1.0, 0.5];

    fn mv<const R: usize, const C: usize>(m: &[[f32; C]; R], v: &[f32; C]) -> [f32; R] {
        let mut out = [0.0f32; R];
        for r in 0..R {
            for c in 0..C {
                out[r] += m[r][c] * v[c];
            }
        }
        out
    }
    fn vm<const R: usize, const C: usize>(v: &[f32; R], m: &[[f32; C]; R]) -> [f32; C] {
        let mut out = [0.0f32; C];
        for c in 0..C {
            for r in 0..R {
                out[c] += v[r] * m[r][c];
            }
        }
        out
    }
    fn mm<const R: usize, const K: usize, const C: usize>(
        a: &[[f32; K]; R],
        b: &[[f32; C]; K],
    ) -> [[f32; C]; R] {
        let mut out = [[0.0f32; C]; R];
        for r in 0..R {
            for c in 0..C {
                for k in 0..K {
                    out[r][c] += a[r][k] * b[k][c];
                }
            }
        }
        out
    }
    fn det2(m: &[[f32; 2]; 2]) -> f32 {
        m[0][0] * m[1][1] - m[0][1] * m[1][0]
    }
    fn det3(m: &[[f32; 3]; 3]) -> f32 {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }
    fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    let m23_v = mv(&m23, &v3);
    let m32_v = mv(&m32, &v2);
    let m34_v = mv(&m34, &v4);
    let m43_v = mv(&m43, &v3);
    let m24_v = mv(&m24, &v4);
    let m42_v = mv(&m42, &v2);

    let v_m23 = vm(&v2, &m23);
    let v_m32 = vm(&v3, &m32);
    let v_m34 = vm(&v3, &m34);
    let v_m43 = vm(&v4, &m43);
    let v_m24 = vm(&v2, &m24);
    let v_m42 = vm(&v4, &m42);

    let p22 = mm(&m23, &m32);
    let p33 = mm(&m34, &m43);
    let p24 = mm(&m23, &m34);
    let p42 = mm(&m43, &m32);
    let p32 = mm(&m34, &m42);
    let p43 = mm(&m42, &m23);

    // m44 = block diagonal of [[2,1],[1,2]] (det 3) and [[3,1],[1,2]] (det 5) => det 15
    let det_m44 = 15.0f32;
    let det_i22 = 26.0f32;
    // it32[2][1] == gI23[1][2] == -13; imul3[1][2] == gI23[1][2] * 3 == -39
    let it32_21 = -13.0f32;
    let imul3_12 = -39.0f32;

    // refract(normalize(0.6, -0.8, 0.0), (0, 1, 0), 0.5)
    let ndoti = -0.8f32;
    let eta = 0.5f32;
    let k = 1.0 - eta * eta * (1.0 - ndoti * ndoti);
    let rr_ang_x = eta * 0.6;
    let rr_ang_y = eta * (-0.8) - (eta * ndoti + k.sqrt()) * 1.0;

    let ss_vec = [
        smoothstep(0.0, 1.0, 0.35),
        smoothstep(0.2, 0.8, 0.35),
        smoothstep(0.5, 1.5, 0.35),
    ];

    vec![
        [m23_v[0], m23_v[1], m32_v[0], m32_v[1]],
        [m32_v[2], m34_v[0], m34_v[1], m34_v[2]],
        [m43_v[0], m43_v[1], m43_v[2], m43_v[3]],
        [m24_v[0], m24_v[1], m42_v[0], m42_v[1]],
        [m42_v[2], m42_v[3], v_m23[0], v_m23[1]],
        [v_m23[2], v_m32[0], v_m32[1], v_m43[0]],
        [v_m43[1], v_m43[2], v_m42[0], v_m42[1]],
        [v_m34[0], v_m34[1], v_m34[2], v_m34[3]],
        [v_m24[0], v_m24[1], v_m24[2], v_m24[3]],
        [p22[0][0], p22[0][1], p22[1][0], p22[1][1]],
        [p24[0][0], p24[0][3], p24[1][2], p24[1][3]],
        [p42[0][0], p42[1][1], p42[2][0], p42[3][1]],
        [p32[0][0], p32[1][1], p32[2][0], p32[2][1]],
        [p43[0][2], p43[1][1], p43[2][0], p43[3][2]],
        // transpose checks
        [m23[1][2], m32[2][1], m34[2][3], m43[3][2]],
        [m24[1][3], m42[3][1], det2(&p22), det3(&p33)],
        [det_m44, det_i22, it32_21, imul3_12],
        // fmod (+,+), (-,+), (+,-), (-,-) with HLSL truncation semantics
        [-1.5, 1.5, -1.5, 1.5],
        // float %, modf negative
        [-1.5, 1.5, -3.0, -0.75],
        // modf positive, frexp positive
        [3.0, 0.25, 0.75, 3.0],
        // frexp negative, ldexp round-trip
        [-0.75, -1.0, 6.0, -0.375],
        // cross((1,2,3),(4,-5,6)) = (27, 6, -13), reflect((1,-1,0),(0,1,0)) = (1,1,0)
        [27.0, 6.0, -13.0, 1.0],
        // refract normal (straight down stays unit-length -1.0), TIR (0.0), angled
        [-1.0, 0.0, rr_ang_x, rr_ang_y],
        // smoothstep scalar-x broadcast + p33[1][2]
        [ss_vec[0], ss_vec[1], ss_vec[2], p33[1][2]],
    ]
}

#[test]
fn entry504_cs66_nonsquare_matrix_int_matrix_and_math_intrinsics_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir, _is_llvmpipe)) = open_executor("cs66_mat_math") else {
        return;
    };

    let cs_src = format!(
        r#"
{SHARED_INT_MAT_CB}
RWStructuredBuffer<float4> gOut : register(u0);
{SHARED_MATRIX_MATH_HELPERS}
[numthreads(24, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {{
    gOut[dtid.x] = eval_case(dtid.x);
}}
"#
    );

    let (cs_spv, cs_bindings) =
        compile_hlsl_opt("entry504_cs.hlsl", &cs_src, "CSMain", "cs_6_6", 0);
    assert_all_op_type_matrix_are_float(&cs_spv, "cs_6_6");
    assert_eq!(
        count_spirv_op(&cs_spv, OP_F_MOD),
        0,
        "cs_6_6 must not emit OpFMod for HLSL fmod / %"
    );

    let cb_binding = find_binding(&cs_bindings, 0, 0);
    let uav_binding = find_binding(&cs_bindings, 4, 0);

    let cb_bytes = build_cb_bytes();
    let out_bytes = 24 * 16usize;

    let resources = vec![
        make_buffer_spec(50401, 256, true, false),
        make_buffer_spec(50402, out_bytes as u64, false, false),
        make_buffer_spec(50403, out_bytes as u64, false, true),
    ];
    let pso = D3d12ExecComputePsoSpec {
        id: 50410,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };
    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 50410,
            x: 1,
            y: 1,
            z: 1,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cb_binding,
                    kind: 0,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: 50401,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: uav_binding,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 50402,
                        offset: 0,
                        size: out_bytes as u64,
                    },
                },
            ],
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 50403,
            dst_offset: 0,
            src_id: 50402,
            src_offset: 0,
            num_bytes: out_bytes as u64,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(50401, &cb_bytes)],
            &[(50403, out_bytes)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("cs_6_6 execute_batch");
    assert_eq!(res.compute_dispatches, 1);
    let rb = &res.readback_buffers[0].1;
    assert_eq!(rb.len(), out_bytes);

    let expected = expected_cases();
    for (slot, exp) in expected.iter().enumerate() {
        let base = slot * 16;
        let got = [
            f32::from_le_bytes(rb[base..base + 4].try_into().unwrap()),
            f32::from_le_bytes(rb[base + 4..base + 8].try_into().unwrap()),
            f32::from_le_bytes(rb[base + 8..base + 12].try_into().unwrap()),
            f32::from_le_bytes(rb[base + 12..base + 16].try_into().unwrap()),
        ];
        assert_vec4_close(&format!("cs_6_6_slot_{slot}"), got, *exp, 1e-4);
    }

    exec.destroy_resource(50401);
    exec.destroy_resource(50402);
    exec.destroy_resource(50403);
    let _ = exec.wait_all_pending_submissions();
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!("[entry504] cs_6_6: all 24 float4 slots (96 numeric lanes) PASSED");
}

#[test]
fn entry504_ps66_nonsquare_matrix_and_math_intrinsics_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir, _is_llvmpipe)) = open_executor("ps66_mat_math") else {
        return;
    };

    let (vs_spv, _) = compile_hlsl_opt("entry504_vs.hlsl", FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);
    let ps_src = format!(
        r#"
{SHARED_INT_MAT_CB}
{SHARED_MATRIX_MATH_HELPERS}
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {{
    uint x = (uint)pos.x;
    uint y = (uint)pos.y;
    uint slot = y * 8u + x;
    return eval_case(slot);
}}
"#
    );
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "entry504_ps.hlsl",
        &ps_src,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    assert_all_op_type_matrix_are_float(&ps_spv, "ps_6_6");
    assert_eq!(count_spirv_op(&ps_spv, OP_F_MOD), 0);

    let cb_binding = find_binding(&ps_bindings, 0, 0);
    let cb_bytes = build_cb_bytes();

    // 8x3 RGBA32F render target = 24 pixels matching all 24 test slots.
    let w = 8u32;
    let h = 3u32;
    let row_pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    let rb_size = (row_pitch * h) as usize;
    let resources = vec![
        make_buffer_spec(50421, 256, true, false),
        make_tex2d_spec(50422, w, h, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
        make_buffer_spec(50423, rb_size as u64, false, true),
    ];
    let pso = make_gfx_pso(
        50430,
        vs_spv,
        ps_spv,
        ps_bindings,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    );
    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 50422,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(50422, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 50430,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cb_binding,
                kind: 0,
                stages: SHADER_STAGE_ALL_GFX,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: 50421,
                    offset: 0,
                    size: 256,
                },
            }],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 50423,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: 50422,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(50421, &cb_bytes)],
            &[(50423, rb_size)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("ps_6_6 execute_batch");
    assert_eq!(res.draw_calls, 1);
    let rb = &res.readback_buffers[0].1;

    let expected = expected_cases();
    for (slot, exp) in expected.iter().enumerate() {
        let x = slot % (w as usize);
        let y = slot / (w as usize);
        let base = y * (row_pitch as usize) + x * 16;
        let got = [
            f32::from_le_bytes(rb[base..base + 4].try_into().unwrap()),
            f32::from_le_bytes(rb[base + 4..base + 8].try_into().unwrap()),
            f32::from_le_bytes(rb[base + 8..base + 12].try_into().unwrap()),
            f32::from_le_bytes(rb[base + 12..base + 16].try_into().unwrap()),
        ];
        assert_vec4_close(&format!("ps_6_6_slot_{slot}"), got, *exp, 1e-4);
    }

    exec.destroy_resource(50421);
    exec.destroy_resource(50422);
    exec.destroy_resource(50423);
    let _ = exec.wait_all_pending_submissions();
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!("[entry504] ps_6_6: all 24 RGBA32F pixels (96 numeric lanes) PASSED");
}

#[test]
fn entry504_dynamic_pso_multizone_streaming_eviction_stress_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir, _is_llvmpipe)) = open_executor("dyn_pso_zone_stress") else {
        return;
    };

    let (vs_spv, _) = compile_hlsl_opt("e504_zvs.hlsl", FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);

    // Build 8 distinct graphics PSOs simulating 8 streaming zones with unique tint math.
    let mut psos = Vec::with_capacity(8);
    let mut pso_bindings = Vec::with_capacity(8);
    for z in 0..8u32 {
        let ps_src = format!(
            r#"
cbuffer ZoneCB : register(b0) {{
    float4 tint;
}};
Texture2D<float4> zoneTex : register(t0);
SamplerState samp0 : register(s0);
float4 PSMain(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {{
    float4 t = zoneTex.SampleLevel(samp0, uv, 0.0);
    return float4(t.rgb * tint.rgb + float3({r:.4}, {g:.4}, {b:.4}), 1.0);
}}
"#,
            r = (z as f32) * 0.02,
            g = ((z + 1) as f32) * 0.015,
            b = ((7 - z) as f32) * 0.01,
        );
        let (ps_spv, binds) = compile_hlsl_opt(
            &format!("e504_zps_{z}.hlsl"),
            &ps_src,
            "PSMain",
            "ps_6_6",
            PS_SPIRV_BINDING_OFFSET,
        );
        let cb_b = find_binding(&binds, 0, 0);
        let srv_b = find_binding(&binds, 1, 0);
        let samp_b = find_binding(&binds, 3, 0);
        psos.push(make_gfx_pso(
            50500 + u64::from(z),
            vs_spv.clone(),
            ps_spv,
            binds,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
        pso_bindings.push((cb_b, srv_b, samp_b));
    }

    let rt_id = 50600u64;
    let rb_id = 50601u64;
    let rt_w = 16u32;
    let rt_h = 16u32;
    let row_pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    let rb_bytes = (row_pitch * rt_h) as usize;
    let tex_w = 64u32;
    let tex_h = 64u32;
    let tex_pitch = 256u32; // 64 * 4 = 256 already aligned
    let tex_bytes_len = (tex_pitch * tex_h) as usize;

    let mut resident_zones: Vec<(u64, u64, u64)> = Vec::new(); // (zone_id, cb_id, tex_id, ul_id encoded)
    for step in 0..24u32 {
        let z = step % 8;
        let cb_id = 51000 + u64::from(z) * 10;
        let ul_id = cb_id + 1;
        let tex_id = cb_id + 2;

        // Re-mark resident if previously evicted.
        exec.mark_resources_resident(&[cb_id, ul_id, tex_id]);

        let cb_val = [0.5f32, 0.5, 0.5, 1.0];
        let mut cb_bytes = vec![0u8; 256];
        for (i, v) in cb_val.iter().enumerate() {
            cb_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }

        let base_r = ((step * 23 + 40) % 180) as u8;
        let base_g = ((step * 37 + 60) % 180) as u8;
        let base_b = ((step * 53 + 20) % 180) as u8;
        let mut tex_upload = vec![0u8; tex_bytes_len];
        for px in tex_upload.chunks_exact_mut(4) {
            px[0] = base_r;
            px[1] = base_g;
            px[2] = base_b;
            px[3] = 255;
        }

        let resources = vec![
            make_tex2d_spec(rt_id, rt_w, rt_h, DXGI_FORMAT_R8G8B8A8_UNORM, true),
            make_buffer_spec(rb_id, rb_bytes as u64, false, true),
            make_buffer_spec(cb_id, 256, true, false),
            make_buffer_spec(ul_id, tex_bytes_len as u64, true, false),
            make_tex2d_spec(tex_id, tex_w, tex_h, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        ];
        let (cb_b, srv_b, samp_b) = pso_bindings[z as usize];
        let cmds = vec![
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: tex_id,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: ul_id,
                src_offset: 0,
                row_pitch: tex_pitch,
                width: tex_w,
                height: tex_h,
                depth: 1,
            },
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
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, rt_w as f32, rt_h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, rt_w as i32, rt_h as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 50500 + u64::from(z),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: cb_b,
                        kind: 0,
                        stages: SHADER_STAGE_ALL_GFX,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: cb_id,
                            offset: 0,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: srv_b,
                        kind: 1,
                        stages: SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: tex_id,
                            most_detailed_mip: 0,
                            mip_levels: 1,
                            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            first_array_slice: 0,
                            array_size: 1,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: samp_b,
                        kind: 3,
                        stages: SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::Sampler {
                            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                            address_u: 3,
                            address_v: 3,
                            address_w: 3,
                            mip_lod_bias: 0.0,
                            max_anisotropy: 1,
                            comparison_func: 1,
                            border_color: 0,
                            custom_border_rgba: None,
                            min_lod: 0.0,
                            max_lod: 0.0,
                        },
                    },
                ],
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch,
                width: rt_w,
                height: rt_h,
                src_tex_id: rt_id,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let res = exec
            .execute_batch(
                &resources,
                &[(cb_id, &cb_bytes), (ul_id, &tex_upload)],
                &[(rb_id, rb_bytes)],
                &psos[z as usize..z as usize + 1],
                &[],
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("zone step {step} (z={z}) failed: {e:?}"));
        let rb = &res.readback_buffers[0].1;
        let px_off = 4 * (row_pitch as usize) + 4 * 4;
        let got_r = rb[px_off];
        let got_g = rb[px_off + 1];
        let got_b = rb[px_off + 2];
        let exp_r = (((base_r as f32 / 255.0) * 0.5 + (z as f32) * 0.02).clamp(0.0, 1.0) * 255.0)
            .round() as i32;
        let exp_g = (((base_g as f32 / 255.0) * 0.5 + ((z + 1) as f32) * 0.015).clamp(0.0, 1.0)
            * 255.0)
            .round() as i32;
        let exp_b = (((base_b as f32 / 255.0) * 0.5 + ((7 - z) as f32) * 0.01).clamp(0.0, 1.0)
            * 255.0)
            .round() as i32;
        assert!(
            (got_r as i32 - exp_r).abs() <= 2
                && (got_g as i32 - exp_g).abs() <= 2
                && (got_b as i32 - exp_b).abs() <= 2,
            "step={step} z={z}: got=({got_r},{got_g},{got_b}) exp=({exp_r},{exp_g},{exp_b})"
        );

        // Maintain a rolling window of 3 resident zones, evicting older ones asynchronously.
        resident_zones.retain(|&(cz, _, _)| cz != cb_id);
        resident_zones.push((cb_id, ul_id, tex_id));
        if resident_zones.len() > 3 {
            let (ev_cb, ev_ul, ev_tex) = resident_zones.remove(0);
            let freed = exec.evict_resources(&[ev_cb, ev_ul, ev_tex]);
            assert!(freed > 0, "step={step}: eviction should reclaim bytes");
        }
    }

    // Tear down all resources and verify zero live device allocations remain.
    for z in 0..8u64 {
        let cb_id = 51000 + z * 10;
        exec.destroy_resource(cb_id);
        exec.destroy_resource(cb_id + 1);
        exec.destroy_resource(cb_id + 2);
    }
    exec.destroy_resource(rt_id);
    exec.destroy_resource(rb_id);
    let _ = exec.wait_all_pending_submissions();
    exec.retire_completed();

    let (live_res, _live_heaps) = exec.materialized_ids();
    assert!(
        live_res.is_empty(),
        "expected zero live resources after teardown, found {live_res:?}"
    );
    assert_eq!(
        exec.tracked_allocated_bytes(),
        0,
        "expected zero tracked allocated bytes after teardown"
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry504] dynamic PSO + multi-zone streaming/eviction stress (24 steps, 8 PSOs): PASSED (0 leaks)"
    );
}
