//! Entry #533: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. Entry #528's vector logical-operator fix (`bool2`/`bool3`/`bool4` `&&`, `||`, `!`,
//!    mixed scalar/vector logical ops, `any(b_nan || b_inf)`, and vector ternaries
//!    `boolN ? floatN : floatN`) executed across all lanes in both `cs_6_6` and `ps_6_6`
//!    against exact CPU references.
//! 2. Graphics pipeline state breadth on 4 simultaneous Multiple Render Targets (MRT-4):
//!    - `RT0: RGBA8_UNORM` (additive blend `SRC_ALPHA` + `ONE`)
//!    - `RT1: RGBA16_FLOAT` (standard alpha blend `SRC_ALPHA` + `INV_SRC_ALPHA`)
//!    - `RT2: R32_UINT` (integer pass-through, blend disabled)
//!    - `RT3: RGBA8_UNORM` (color write-mask `R | B` only, preserving cleared G/A)
//!
//!    Paired with `D24_UNORM_S8_UINT` (falling back to `D32_FLOAT_S8X24_UINT` if needed),
//!    exercising two-sided stencil masking (distinct front and back face ops with dynamic
//!    `SetStencilRef`), dynamic scissor pixel-boundary clipping, and negative depth bias
//!    on a coplanar overlay winning `CMP_LESS` without Z-fighting.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;

const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_SRC_ALPHA: u32 = 5;
const D3D12_BLEND_INV_SRC_ALPHA: u32 = 6;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_RB: u8 = 0x1 | 0x4;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_CMP_NEVER: u32 = 1;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_EQUAL: u32 = 3;
const D3D12_CMP_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;
const D3D12_CLEAR_FLAG_STENCIL: u8 = 2;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_ALL_GFX: u32 = SHADER_STAGE_VERTEX_BIT | SHADER_STAGE_FRAGMENT_BIT;

const FULLSCREEN_TRI_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}
"#;

const VEC_BOOL_CS_HLSL: &str = r#"
cbuffer VecBoolParams : register(b0) {
    uint4 gMaskA[16];
    uint4 gMaskB[16];
    float4 gFloats[16];
    float4 gValA[16];
    float4 gValB[16];
};

struct VecBoolOut {
    uint4 masks;
    float4 t4;
    float4 t_bad;
    float4 t3_t2x;
    float4 t2y_pad;
};

RWStructuredBuffer<VecBoolOut> gOut : register(u0);

[numthreads(16, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint lane = dtid.x;
    uint4 ma = gMaskA[lane];
    uint4 mb = gMaskB[lane];

    bool4 a4 = bool4(ma.x != 0u, ma.y != 0u, ma.z != 0u, ma.w != 0u);
    bool4 b4 = bool4(mb.x != 0u, mb.y != 0u, mb.z != 0u, mb.w != 0u);
    bool s_a = (lane & 1u) != 0u;
    bool s_b = (lane & 2u) != 0u;

    bool2 a2 = a4.xy;
    bool2 b2 = b4.xy;
    bool2 b2_and = a2 && b2;
    bool2 b2_or  = a2 || b2;
    bool2 b2_not = !a2;
    bool2 b2_mix = (s_a && a2) || (b2 && s_b);

    uint m2 = 0u;
    if (b2_and.x) m2 |= 1u << 0;
    if (b2_and.y) m2 |= 1u << 1;
    if (b2_or.x)  m2 |= 1u << 2;
    if (b2_or.y)  m2 |= 1u << 3;
    if (b2_not.x) m2 |= 1u << 4;
    if (b2_not.y) m2 |= 1u << 5;
    if (b2_mix.x) m2 |= 1u << 6;
    if (b2_mix.y) m2 |= 1u << 7;

    bool3 a3 = a4.xyz;
    bool3 b3 = b4.xyz;
    bool3 b3_and = a3 && b3;
    bool3 b3_or  = a3 || b3;
    bool3 b3_not = !b3;
    bool3 b3_mix = (s_a || a3) && (s_b || b3);

    uint m3 = 0u;
    if (b3_and.x) m3 |= 1u << 0;
    if (b3_and.y) m3 |= 1u << 1;
    if (b3_and.z) m3 |= 1u << 2;
    if (b3_or.x)  m3 |= 1u << 3;
    if (b3_or.y)  m3 |= 1u << 4;
    if (b3_or.z)  m3 |= 1u << 5;
    if (b3_not.x) m3 |= 1u << 6;
    if (b3_not.y) m3 |= 1u << 7;
    if (b3_not.z) m3 |= 1u << 8;
    if (b3_mix.x) m3 |= 1u << 9;
    if (b3_mix.y) m3 |= 1u << 10;
    if (b3_mix.z) m3 |= 1u << 11;

    bool4 b4_and = a4 && b4;
    bool4 b4_or  = a4 || b4;
    bool4 b4_not = !a4;
    bool4 b4_mix = (s_a && a4) || (b4 || s_b);

    uint m4 = 0u;
    if (b4_and.x) m4 |= 1u << 0;
    if (b4_and.y) m4 |= 1u << 1;
    if (b4_and.z) m4 |= 1u << 2;
    if (b4_and.w) m4 |= 1u << 3;
    if (b4_or.x)  m4 |= 1u << 4;
    if (b4_or.y)  m4 |= 1u << 5;
    if (b4_or.z)  m4 |= 1u << 6;
    if (b4_or.w)  m4 |= 1u << 7;
    if (b4_not.x) m4 |= 1u << 8;
    if (b4_not.y) m4 |= 1u << 9;
    if (b4_not.z) m4 |= 1u << 10;
    if (b4_not.w) m4 |= 1u << 11;
    if (b4_mix.x) m4 |= 1u << 12;
    if (b4_mix.y) m4 |= 1u << 13;
    if (b4_mix.z) m4 |= 1u << 14;
    if (b4_mix.w) m4 |= 1u << 15;

    float4 fv = gFloats[lane];
    bool4 b_nan = isnan(fv);
    bool4 b_inf = isinf(fv);
    bool4 b_fin = isfinite(fv);
    bool4 b_bad = b_nan || b_inf;
    bool4 b_not_bad = !(b_nan || b_inf);
    bool any_bad = any(b_nan || b_inf);
    bool all_fin = all(b_fin);
    bool eq_ok = (all_fin == !any(b_nan || b_inf));
    bool lane_eq_ok = all(b_not_bad == b_fin);

    uint ms = 0u;
    if (b_bad.x)     ms |= 1u << 0;
    if (b_bad.y)     ms |= 1u << 1;
    if (b_bad.z)     ms |= 1u << 2;
    if (b_bad.w)     ms |= 1u << 3;
    if (b_not_bad.x) ms |= 1u << 4;
    if (b_not_bad.y) ms |= 1u << 5;
    if (b_not_bad.z) ms |= 1u << 6;
    if (b_not_bad.w) ms |= 1u << 7;
    if (any_bad)     ms |= 1u << 8;
    if (all_fin)     ms |= 1u << 9;
    if (eq_ok)       ms |= 1u << 10;
    if (lane_eq_ok)  ms |= 1u << 11;

    float4 va = gValA[lane];
    float4 vb = gValB[lane];
    float4 t4 = b4_and ? va : vb;
    float3 t3 = b3_or ? va.xyz : vb.xyz;
    float2 t2 = (!b2_and) ? va.xy : vb.xy;
    float4 t_bad = b_bad ? float4(11.0, 22.0, 33.0, 44.0) : fv;

    VecBoolOut o;
    o.masks = uint4(m2, m3, m4, ms);
    o.t4 = t4;
    o.t_bad = t_bad;
    o.t3_t2x = float4(t3, t2.x);
    o.t2y_pad = float4(t2.y, 0.0, 0.0, 0.0);
    gOut[lane] = o;
}
"#;

const VEC_BOOL_PS_HLSL: &str = r#"
cbuffer VecBoolParams : register(b0) {
    uint4 gMaskA[16];
    uint4 gMaskB[16];
    float4 gFloats[16];
    float4 gValA[16];
    float4 gValB[16];
};

struct PsOut {
    uint4 masks : SV_Target0;
    float4 t4 : SV_Target1;
    float4 t_bad : SV_Target2;
    float4 t3_t2x : SV_Target3;
};

PsOut PSMain(float4 pos : SV_Position) {
    uint px = (uint)pos.x;
    uint py = (uint)pos.y;
    uint lane = (py * 4u + px) & 15u;

    uint4 ma = gMaskA[lane];
    uint4 mb = gMaskB[lane];

    bool4 a4 = bool4(ma.x != 0u, ma.y != 0u, ma.z != 0u, ma.w != 0u);
    bool4 b4 = bool4(mb.x != 0u, mb.y != 0u, mb.z != 0u, mb.w != 0u);
    bool s_a = (lane & 1u) != 0u;
    bool s_b = (lane & 2u) != 0u;

    bool2 a2 = a4.xy;
    bool2 b2 = b4.xy;
    bool2 b2_and = a2 && b2;
    bool2 b2_or  = a2 || b2;
    bool2 b2_not = !a2;
    bool2 b2_mix = (s_a && a2) || (b2 && s_b);

    uint m2 = 0u;
    if (b2_and.x) m2 |= 1u << 0;
    if (b2_and.y) m2 |= 1u << 1;
    if (b2_or.x)  m2 |= 1u << 2;
    if (b2_or.y)  m2 |= 1u << 3;
    if (b2_not.x) m2 |= 1u << 4;
    if (b2_not.y) m2 |= 1u << 5;
    if (b2_mix.x) m2 |= 1u << 6;
    if (b2_mix.y) m2 |= 1u << 7;

    bool3 a3 = a4.xyz;
    bool3 b3 = b4.xyz;
    bool3 b3_and = a3 && b3;
    bool3 b3_or  = a3 || b3;
    bool3 b3_not = !b3;
    bool3 b3_mix = (s_a || a3) && (s_b || b3);

    uint m3 = 0u;
    if (b3_and.x) m3 |= 1u << 0;
    if (b3_and.y) m3 |= 1u << 1;
    if (b3_and.z) m3 |= 1u << 2;
    if (b3_or.x)  m3 |= 1u << 3;
    if (b3_or.y)  m3 |= 1u << 4;
    if (b3_or.z)  m3 |= 1u << 5;
    if (b3_not.x) m3 |= 1u << 6;
    if (b3_not.y) m3 |= 1u << 7;
    if (b3_not.z) m3 |= 1u << 8;
    if (b3_mix.x) m3 |= 1u << 9;
    if (b3_mix.y) m3 |= 1u << 10;
    if (b3_mix.z) m3 |= 1u << 11;

    bool4 b4_and = a4 && b4;
    bool4 b4_or  = a4 || b4;
    bool4 b4_not = !a4;
    bool4 b4_mix = (s_a && a4) || (b4 || s_b);

    uint m4 = 0u;
    if (b4_and.x) m4 |= 1u << 0;
    if (b4_and.y) m4 |= 1u << 1;
    if (b4_and.z) m4 |= 1u << 2;
    if (b4_and.w) m4 |= 1u << 3;
    if (b4_or.x)  m4 |= 1u << 4;
    if (b4_or.y)  m4 |= 1u << 5;
    if (b4_or.z)  m4 |= 1u << 6;
    if (b4_or.w)  m4 |= 1u << 7;
    if (b4_not.x) m4 |= 1u << 8;
    if (b4_not.y) m4 |= 1u << 9;
    if (b4_not.z) m4 |= 1u << 10;
    if (b4_not.w) m4 |= 1u << 11;
    if (b4_mix.x) m4 |= 1u << 12;
    if (b4_mix.y) m4 |= 1u << 13;
    if (b4_mix.z) m4 |= 1u << 14;
    if (b4_mix.w) m4 |= 1u << 15;

    float4 fv = gFloats[lane];
    bool4 b_nan = isnan(fv);
    bool4 b_inf = isinf(fv);
    bool4 b_fin = isfinite(fv);
    bool4 b_bad = b_nan || b_inf;
    bool4 b_not_bad = !(b_nan || b_inf);
    bool any_bad = any(b_nan || b_inf);
    bool all_fin = all(b_fin);
    bool eq_ok = (all_fin == !any(b_nan || b_inf));
    bool lane_eq_ok = all(b_not_bad == b_fin);

    uint ms = 0u;
    if (b_bad.x)     ms |= 1u << 0;
    if (b_bad.y)     ms |= 1u << 1;
    if (b_bad.z)     ms |= 1u << 2;
    if (b_bad.w)     ms |= 1u << 3;
    if (b_not_bad.x) ms |= 1u << 4;
    if (b_not_bad.y) ms |= 1u << 5;
    if (b_not_bad.z) ms |= 1u << 6;
    if (b_not_bad.w) ms |= 1u << 7;
    if (any_bad)     ms |= 1u << 8;
    if (all_fin)     ms |= 1u << 9;
    if (eq_ok)       ms |= 1u << 10;
    if (lane_eq_ok)  ms |= 1u << 11;

    float4 va = gValA[lane];
    float4 vb = gValB[lane];
    float4 t4 = b4_and ? va : vb;
    float3 t3 = b3_or ? va.xyz : vb.xyz;
    float2 t2 = (!b2_and) ? va.xy : vb.xy;
    float4 t_bad = b_bad ? float4(11.0, 22.0, 33.0, 44.0) : fv;

    // Pack t2.y as a 1-bit sign/value check into high bits of ms to keep all lanes live.
    if (t2.y > 0.0) ms |= 1u << 16;
    if (t2.y > 5.0) ms |= 1u << 17;

    PsOut o;
    o.masks = uint4(m2, m3, m4, ms);
    o.t4 = t4;
    o.t_bad = t_bad;
    o.t3_t2x = float4(t3, t2.x);
    return o;
}
"#;

const MRT4_VS_HLSL: &str = r#"
struct VsIn {
    float4 pos : POSITION;
};

struct VsOut {
    float4 pos : SV_Position;
};

VsOut VSMain(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    return o;
}
"#;

const MRT4_PS_HLSL: &str = r#"
cbuffer MrtParams : register(b0) {
    float4 gRt0;
    float4 gRt1;
    uint4 gRt2;
    float4 gRt3;
};

struct PsOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    uint rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
};

PsOut PSMain(float4 pos : SV_Position) {
    PsOut o;
    o.rt0 = gRt0;
    o.rt1 = gRt1;
    o.rt2 = gRt2.x;
    o.rt3 = gRt3;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry533")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry533_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry533 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry533] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={}",
        info.device_name, info.vendor_id, info.device_id, info.is_discrete
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir))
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
    let (opt1, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).unwrap_or_else(|e| {
        panic!("second optimize_spirv_with_stats failed for {source_name}: {e:?}")
    });
    assert_eq!(opt1, opt2, "{source_name}: optimizer must be idempotent");
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt1, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn has_spv_op(words: &[u32], op: u16) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let code = (words[i] & 0xFFFF) as u16;
        if wc == 0 {
            break;
        }
        if code == op {
            return true;
        }
        i += wc;
    }
    false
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

fn assert_zero_leaks(exec: &mut D3d12VkExecutor, ids: &[u64]) {
    for &id in ids {
        exec.destroy_resource(id);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();

    let (standby_before_trim, _) = exec.recycled_slab_stats();
    if standby_before_trim > 0 {
        let tight_snap = MemoryBudgetSnapshot {
            used_bytes: 600 * 1024 * 1024,
            budget_bytes: 512 * 1024 * 1024,
            external_process_bytes: 0,
            timestamp_ns: 0,
        };
        let tight_act = BudgetActuators {
            pressure_level: PressureLevel::Critical,
            smoothed_utilization: 1.17,
            throttle_factor: 1.0,
            transient_aliasing_bias: 1.0,
            idle_pool_retire_aggressiveness: 1.0,
            reported_budget_clamp_ratio: 0.75,
        };
        let _ = exec.trim_pools_under_pressure(&tight_act, &tight_snap);
    }
    let _ = exec.evict_resources(ids);

    assert_eq!(exec.recycled_slab_stats(), (0, 0));
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.resident_slab_bytes, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);
}

#[derive(Clone, Copy)]
struct VecBoolCpuRef {
    masks: [u32; 4],
    t4: [f32; 4],
    t_bad: [f32; 4],
    t3_t2x: [f32; 4],
    t2y: f32,
}

fn build_vec_bool_data() -> (Vec<u8>, Vec<VecBoolCpuRef>) {
    // 16 lanes covering every combination of lane .x/.y/.z/.w booleans and special floats.
    let floats: [[f32; 4]; 16] = [
        [1.0, 2.0, 3.0, 4.0],
        [f32::NAN, 2.0, 3.0, 4.0],
        [1.0, f32::NAN, 3.0, 4.0],
        [1.0, 2.0, f32::INFINITY, 4.0],
        [1.0, 2.0, 3.0, f32::NEG_INFINITY],
        [1.0, f32::INFINITY, f32::NAN, 4.0],
        [f32::NEG_INFINITY, 0.0, -0.0, f32::NAN],
        [0.0, -0.0, 1.0e-6, 1.0e6],
        [1.0, f32::NAN, f32::NAN, 4.0],
        [f32::NAN, f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        [2.5, -3.5, 4.5, f32::INFINITY],
        [2.5, f32::NEG_INFINITY, 4.5, -5.5],
        [f32::INFINITY, f32::INFINITY, 1.0, 2.0],
        [1.0, 2.0, f32::NAN, 4.0],
        [1.0, 2.0, 3.0, f32::NAN],
        [-1.0, -2.0, -3.0, -4.0],
    ];

    let mut mask_a = [[0u32; 4]; 16];
    let mut mask_b = [[0u32; 4]; 16];
    let mut val_a = [[0.0f32; 4]; 16];
    let mut val_b = [[0.0f32; 4]; 16];
    let mut refs = Vec::with_capacity(16);

    for lane in 0..16usize {
        let mut a4 = [false; 4];
        let mut b4 = [false; 4];
        for c in 0..4usize {
            let av = ((lane >> c) & 1) != 0;
            let bv = (((lane.wrapping_mul(3).wrapping_add(1)) >> c) & 1) != 0;
            a4[c] = av;
            b4[c] = bv;
            mask_a[lane][c] = u32::from(av);
            mask_b[lane][c] = u32::from(bv);
            val_a[lane][c] = (lane * 10 + c + 1) as f32;
            val_b[lane][c] = -((lane * 10 + c + 1) as f32) - 0.5;
        }
        // Make lane 0..15 verify distinct bool values even when lane.x == false.
        let s_a = (lane & 1) != 0;
        let s_b = (lane & 2) != 0;

        let b2_and = [a4[0] && b4[0], a4[1] && b4[1]];
        let b2_or = [a4[0] || b4[0], a4[1] || b4[1]];
        let b2_not = [!a4[0], !a4[1]];
        let b2_mix = [
            (s_a && a4[0]) || (b4[0] && s_b),
            (s_a && a4[1]) || (b4[1] && s_b),
        ];
        let mut m2 = 0u32;
        if b2_and[0] {
            m2 |= 1 << 0;
        }
        if b2_and[1] {
            m2 |= 1 << 1;
        }
        if b2_or[0] {
            m2 |= 1 << 2;
        }
        if b2_or[1] {
            m2 |= 1 << 3;
        }
        if b2_not[0] {
            m2 |= 1 << 4;
        }
        if b2_not[1] {
            m2 |= 1 << 5;
        }
        if b2_mix[0] {
            m2 |= 1 << 6;
        }
        if b2_mix[1] {
            m2 |= 1 << 7;
        }

        let b3_and = [a4[0] && b4[0], a4[1] && b4[1], a4[2] && b4[2]];
        let b3_or = [a4[0] || b4[0], a4[1] || b4[1], a4[2] || b4[2]];
        let b3_not = [!b4[0], !b4[1], !b4[2]];
        let b3_mix = [
            (s_a || a4[0]) && (s_b || b4[0]),
            (s_a || a4[1]) && (s_b || b4[1]),
            (s_a || a4[2]) && (s_b || b4[2]),
        ];
        let mut m3 = 0u32;
        for c in 0..3 {
            if b3_and[c] {
                m3 |= 1 << c;
            }
            if b3_or[c] {
                m3 |= 1 << (3 + c);
            }
            if b3_not[c] {
                m3 |= 1 << (6 + c);
            }
            if b3_mix[c] {
                m3 |= 1 << (9 + c);
            }
        }

        let b4_and = [
            a4[0] && b4[0],
            a4[1] && b4[1],
            a4[2] && b4[2],
            a4[3] && b4[3],
        ];
        let b4_or = [
            a4[0] || b4[0],
            a4[1] || b4[1],
            a4[2] || b4[2],
            a4[3] || b4[3],
        ];
        let b4_not = [!a4[0], !a4[1], !a4[2], !a4[3]];
        let b4_mix = [
            (s_a && a4[0]) || (b4[0] || s_b),
            (s_a && a4[1]) || (b4[1] || s_b),
            (s_a && a4[2]) || (b4[2] || s_b),
            (s_a && a4[3]) || (b4[3] || s_b),
        ];
        let mut m4 = 0u32;
        for c in 0..4 {
            if b4_and[c] {
                m4 |= 1 << c;
            }
            if b4_or[c] {
                m4 |= 1 << (4 + c);
            }
            if b4_not[c] {
                m4 |= 1 << (8 + c);
            }
            if b4_mix[c] {
                m4 |= 1 << (12 + c);
            }
        }

        let fv = floats[lane];
        let b_nan = fv.map(f32::is_nan);
        let b_inf = fv.map(f32::is_infinite);
        let b_fin = fv.map(f32::is_finite);
        let b_bad = [
            b_nan[0] || b_inf[0],
            b_nan[1] || b_inf[1],
            b_nan[2] || b_inf[2],
            b_nan[3] || b_inf[3],
        ];
        let b_not_bad = b_bad.map(|v| !v);
        let any_bad = b_bad.iter().any(|&v| v);
        let all_fin = b_fin.iter().all(|&v| v);
        let eq_ok = all_fin == !any_bad;
        let lane_eq_ok = (0..4).all(|c| b_not_bad[c] == b_fin[c]);
        let mut ms = 0u32;
        for c in 0..4 {
            if b_bad[c] {
                ms |= 1 << c;
            }
            if b_not_bad[c] {
                ms |= 1 << (4 + c);
            }
        }
        if any_bad {
            ms |= 1 << 8;
        }
        if all_fin {
            ms |= 1 << 9;
        }
        if eq_ok {
            ms |= 1 << 10;
        }
        if lane_eq_ok {
            ms |= 1 << 11;
        }

        let t4 = [
            if b4_and[0] {
                val_a[lane][0]
            } else {
                val_b[lane][0]
            },
            if b4_and[1] {
                val_a[lane][1]
            } else {
                val_b[lane][1]
            },
            if b4_and[2] {
                val_a[lane][2]
            } else {
                val_b[lane][2]
            },
            if b4_and[3] {
                val_a[lane][3]
            } else {
                val_b[lane][3]
            },
        ];
        let t3 = [
            if b3_or[0] {
                val_a[lane][0]
            } else {
                val_b[lane][0]
            },
            if b3_or[1] {
                val_a[lane][1]
            } else {
                val_b[lane][1]
            },
            if b3_or[2] {
                val_a[lane][2]
            } else {
                val_b[lane][2]
            },
        ];
        let t2 = [
            if !b2_and[0] {
                val_a[lane][0]
            } else {
                val_b[lane][0]
            },
            if !b2_and[1] {
                val_a[lane][1]
            } else {
                val_b[lane][1]
            },
        ];
        let fallback = [11.0f32, 22.0, 33.0, 44.0];
        let t_bad = [
            if b_bad[0] { fallback[0] } else { fv[0] },
            if b_bad[1] { fallback[1] } else { fv[1] },
            if b_bad[2] { fallback[2] } else { fv[2] },
            if b_bad[3] { fallback[3] } else { fv[3] },
        ];

        refs.push(VecBoolCpuRef {
            masks: [m2, m3, m4, ms],
            t4,
            t_bad,
            t3_t2x: [t3[0], t3[1], t3[2], t2[0]],
            t2y: t2[1],
        });
    }

    // Pack cbuffer: 5 arrays of 16 x 16 bytes = 1280 bytes.
    let mut cb = Vec::with_capacity(5 * 16 * 16);
    for arr in [&mask_a, &mask_b] {
        for v in arr {
            for &w in v {
                cb.extend_from_slice(&w.to_le_bytes());
            }
        }
    }
    for arr in [&floats, &val_a, &val_b] {
        for v in arr {
            for &f in v {
                cb.extend_from_slice(&f.to_bits().to_le_bytes());
            }
        }
    }
    assert_eq!(cb.len(), 1280);
    (cb, refs)
}

#[test]
fn entry533_cs66_ps66_vec_bool_logic_and_ternary_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("vec_bool_logic_ternary") else {
        return;
    };

    let (cs_spv, cs_bindings) = compile_hlsl_opt(
        "entry533_vb_cs.hlsl",
        VEC_BOOL_CS_HLSL,
        "CSMain",
        "cs_6_6",
        0,
    );
    let (vs_spv, _) = compile_hlsl_opt(
        "entry533_vb_vs.hlsl",
        FULLSCREEN_TRI_VS,
        "main",
        "vs_6_6",
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "entry533_vb_ps.hlsl",
        VEC_BOOL_PS_HLSL,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    eprintln!(
        "[entry533] vec_bool cs_6_6 ops: any={} all={} log_and={} log_or={} log_not={} select={} isnan={} isinf={}",
        has_spv_op(&cs_spv, 154),
        has_spv_op(&cs_spv, 155),
        has_spv_op(&cs_spv, 167),
        has_spv_op(&cs_spv, 166),
        has_spv_op(&cs_spv, 168),
        has_spv_op(&cs_spv, 169),
        has_spv_op(&cs_spv, 156),
        has_spv_op(&cs_spv, 157),
    );
    eprintln!(
        "[entry533] vec_bool ps_6_6 ops: any={} all={} log_and={} log_or={} log_not={} select={} isnan={} isinf={}",
        has_spv_op(&ps_spv, 154),
        has_spv_op(&ps_spv, 155),
        has_spv_op(&ps_spv, 167),
        has_spv_op(&ps_spv, 166),
        has_spv_op(&ps_spv, 168),
        has_spv_op(&ps_spv, 169),
        has_spv_op(&ps_spv, 156),
        has_spv_op(&ps_spv, 157),
    );

    let (cb_bytes, refs) = build_vec_bool_data();
    let cs_cb_bind = find_binding(&cs_bindings, 0, 0);
    let cs_uav_bind = find_binding(&cs_bindings, 4, 0);
    let ps_cb_bind = find_binding(&ps_bindings, 0, 0);

    let struct_bytes = 80u64;
    let cs_out_bytes = 16 * struct_bytes;
    let rt_w = 4u32;
    let rt_h = 4u32;
    let row_pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    let ps_rb_bytes = (row_pitch * rt_h) as usize;

    let res_ids = [
        53301u64, 53302, 53303, 53304, 53305, 53306, 53307, 53308, 53309, 53310, 53311,
    ];
    let resources = vec![
        make_buffer_spec(res_ids[0], cb_bytes.len() as u64, true, false),
        make_buffer_spec(res_ids[1], cs_out_bytes, false, false),
        make_buffer_spec(res_ids[2], cs_out_bytes, false, true),
        make_tex2d_spec(
            res_ids[3],
            rt_w,
            rt_h,
            DXGI_FORMAT_R32G32B32A32_UINT,
            false,
            true,
        ),
        make_tex2d_spec(
            res_ids[4],
            rt_w,
            rt_h,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            res_ids[5],
            rt_w,
            rt_h,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            res_ids[6],
            rt_w,
            rt_h,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(res_ids[7], ps_rb_bytes as u64, false, true),
        make_buffer_spec(res_ids[8], ps_rb_bytes as u64, false, true),
        make_buffer_spec(res_ids[9], ps_rb_bytes as u64, false, true),
        make_buffer_spec(res_ids[10], ps_rb_bytes as u64, false, true),
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 53320,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };
    let ps_pso = D3d12ExecGraphicsPsoSpec {
        id: 53321,
        vs_spirv: vs_spv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spv),
        bindings: ps_bindings,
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
        src_blend: [D3D12_BLEND_ONE; 8],
        dst_blend: [1; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts: 4,
        rtv_formats: [
            DXGI_FORMAT_R32G32B32A32_UINT,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            0,
            0,
            0,
            0,
        ],
        dsv_format: 0,
    };

    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 53320,
            x: 1,
            y: 1,
            z: 1,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_cb_bind,
                    kind: 0,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: res_ids[0],
                        offset: 0,
                        size: cb_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_uav_bind,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: res_ids[1],
                        offset: 0,
                        size: cs_out_bytes,
                    },
                },
            ],
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: res_ids[2],
            dst_offset: 0,
            src_id: res_ids[1],
            src_offset: 0,
            num_bytes: cs_out_bytes,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(res_ids[3], 0),
                D3d12ExecRenderTarget::mip(res_ids[4], 0),
                D3d12ExecRenderTarget::mip(res_ids[5], 0),
                D3d12ExecRenderTarget::mip(res_ids[6], 0),
            ],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, rt_w as f32, rt_h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, rt_w as i32, rt_h as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 53321,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: ps_cb_bind,
                kind: 0,
                stages: SHADER_STAGE_ALL_GFX,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: res_ids[0],
                    offset: 0,
                    size: cb_bytes.len() as u64,
                },
            }],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: res_ids[7],
            dst_offset: 0,
            row_pitch,
            width: rt_w,
            height: rt_h,
            src_tex_id: res_ids[3],
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: res_ids[8],
            dst_offset: 0,
            row_pitch,
            width: rt_w,
            height: rt_h,
            src_tex_id: res_ids[4],
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: res_ids[9],
            dst_offset: 0,
            row_pitch,
            width: rt_w,
            height: rt_h,
            src_tex_id: res_ids[5],
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: res_ids[10],
            dst_offset: 0,
            row_pitch,
            width: rt_w,
            height: rt_h,
            src_tex_id: res_ids[6],
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(res_ids[0], &cb_bytes)],
            &[
                (res_ids[2], cs_out_bytes as usize),
                (res_ids[7], ps_rb_bytes),
                (res_ids[8], ps_rb_bytes),
                (res_ids[9], ps_rb_bytes),
                (res_ids[10], ps_rb_bytes),
            ],
            &[ps_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("entry533 vec_bool execute_batch");
    assert_eq!(out.compute_dispatches, 1);
    assert_eq!(out.draw_calls, 1);

    let cs_rb = &out.readback_buffers[0].1;
    let ps_m_rb = &out.readback_buffers[1].1;
    let ps_t4_rb = &out.readback_buffers[2].1;
    let ps_tbad_rb = &out.readback_buffers[3].1;
    let ps_t3_rb = &out.readback_buffers[4].1;

    let read_u32x4 = |buf: &[u8], off: usize| -> [u32; 4] {
        [
            u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()),
            u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()),
            u32::from_le_bytes(buf[off + 8..off + 12].try_into().unwrap()),
            u32::from_le_bytes(buf[off + 12..off + 16].try_into().unwrap()),
        ]
    };
    let read_f32x4 = |buf: &[u8], off: usize| -> [f32; 4] {
        [
            f32::from_le_bytes(buf[off..off + 4].try_into().unwrap()),
            f32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()),
            f32::from_le_bytes(buf[off + 8..off + 12].try_into().unwrap()),
            f32::from_le_bytes(buf[off + 12..off + 16].try_into().unwrap()),
        ]
    };
    let assert_f4 = |label: &str, lane: usize, got: [f32; 4], exp: [f32; 4]| {
        for c in 0..4 {
            assert!(
                got[c].is_finite() && (got[c] - exp[c]).abs() <= 1e-4,
                "{label} lane={lane} c={c}: got={} exp={} (all got={got:?} exp={exp:?})",
                got[c],
                exp[c]
            );
        }
    };

    for (lane, r) in refs.iter().enumerate() {
        let off = lane * (struct_bytes as usize);
        let cs_masks = read_u32x4(cs_rb, off);
        let cs_t4 = read_f32x4(cs_rb, off + 16);
        let cs_tbad = read_f32x4(cs_rb, off + 32);
        let cs_t3 = read_f32x4(cs_rb, off + 48);
        let cs_t2y = read_f32x4(cs_rb, off + 64)[0];

        assert_eq!(
            cs_masks, r.masks,
            "cs_6_6 lane={lane} masks mismatch: got={cs_masks:#x?} exp={:#x?}",
            r.masks
        );
        assert_f4("cs_6_6 t4", lane, cs_t4, r.t4);
        assert_f4("cs_6_6 t_bad", lane, cs_tbad, r.t_bad);
        assert_f4("cs_6_6 t3_t2x", lane, cs_t3, r.t3_t2x);
        assert!(
            cs_t2y.is_finite() && (cs_t2y - r.t2y).abs() <= 1e-4,
            "cs_6_6 lane={lane} t2y: got={cs_t2y} exp={}",
            r.t2y
        );

        let px = (lane as u32) & 3;
        let py = (lane as u32) >> 2;
        let poff = (py * row_pitch + px * 16) as usize;
        let ps_masks = read_u32x4(ps_m_rb, poff);
        let ps_t4 = read_f32x4(ps_t4_rb, poff);
        let ps_tbad = read_f32x4(ps_tbad_rb, poff);
        let ps_t3 = read_f32x4(ps_t3_rb, poff);

        let mut exp_ps_masks = r.masks;
        if r.t2y > 0.0 {
            exp_ps_masks[3] |= 1 << 16;
        }
        if r.t2y > 5.0 {
            exp_ps_masks[3] |= 1 << 17;
        }
        assert_eq!(
            ps_masks, exp_ps_masks,
            "ps_6_6 ({px},{py}) lane={lane} masks mismatch: got={ps_masks:#x?} exp={exp_ps_masks:#x?}"
        );
        assert_f4("ps_6_6 t4", lane, ps_t4, r.t4);
        assert_f4("ps_6_6 t_bad", lane, ps_tbad, r.t_bad);
        assert_f4("ps_6_6 t3_t2x", lane, ps_t3, r.t3_t2x);
    }

    eprintln!("[entry533] vec_bool cs_6_6 + ps_6_6: 16/16 lanes verified exact against CPU ref");
    assert_zero_leaks(&mut exec, &res_ids);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

fn push_pixel_quad(
    out: &mut Vec<f32>,
    rect: [u32; 4],
    dims: [u32; 2],
    z: f32,
    reverse_winding: bool,
) {
    let [x0, y0, x1, y1] = rect;
    let [w, h] = dims;
    let to_nx = |x: u32| (x as f32 / w as f32) * 2.0 - 1.0;
    let to_ny = |y: u32| 1.0 - (y as f32 / h as f32) * 2.0;
    let p0 = [to_nx(x0), to_ny(y0), z, 1.0];
    let p1 = [to_nx(x1), to_ny(y0), z, 1.0];
    let p2 = [to_nx(x1), to_ny(y1), z, 1.0];
    let p3 = [to_nx(x0), to_ny(y1), z, 1.0];
    // With negative Vulkan viewport height and front_ccw=false:
    // (p0, p1, p2), (p0, p2, p3) winds clockwise in screen space (front-facing).
    let verts = if reverse_winding {
        [p0, p2, p1, p0, p3, p2]
    } else {
        [p0, p1, p2, p0, p2, p3]
    };
    for v in verts {
        out.extend_from_slice(&v);
    }
}

fn pack_mrt_cb(rt0: [f32; 4], rt1: [f32; 4], rt2: u32, rt3: [f32; 4]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for c in 0..4 {
        out[c * 4..c * 4 + 4].copy_from_slice(&rt0[c].to_bits().to_le_bytes());
        out[16 + c * 4..20 + c * 4].copy_from_slice(&rt1[c].to_bits().to_le_bytes());
        out[48 + c * 4..52 + c * 4].copy_from_slice(&rt3[c].to_bits().to_le_bytes());
    }
    out[32..36].copy_from_slice(&rt2.to_le_bytes());
    out
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits((sign << 31) | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_exp = 0xFFu32 << 23;
        return f32::from_bits((sign << 31) | f_exp | (mant << 13));
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits((sign << 31) | f_exp | (mant << 13))
}

fn make_mrt4_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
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
        vs_inputs: vec![("POSITION".to_owned(), 0, 0)],
        input_elements: vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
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
        src_blend: [D3D12_BLEND_ONE; 8],
        dst_blend: [1; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts: 4,
        rtv_formats: [
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R32_UINT,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
            0,
            0,
            0,
        ],
        dsv_format,
    }
}

#[test]
fn entry533_mrt4_independent_blend_stencil_scissor_depthbias_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("mrt4_blend_stencil_scissor_depthbias") else {
        return;
    };

    let dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    let fallback_dsv = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    let chosen_dsv = if dsv_format != 0 {
        dsv_format
    } else {
        fallback_dsv
    };

    let (vs_spv, _) = compile_hlsl_opt("entry533_mrt_vs.hlsl", MRT4_VS_HLSL, "VSMain", "vs_6_6", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "entry533_mrt_ps.hlsl",
        MRT4_PS_HLSL,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let ps_cb_bind = find_binding(&ps_bindings, 0, 0);

    let w = 64u32;
    let h = 64u32;
    let row_pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    let rt1_row_pitch =
        (w * 8).div_ceil(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    let rb_bytes = (row_pitch * h) as usize;
    let rt1_rb_bytes = (rt1_row_pitch * h) as usize;

    // Vertex buffer: 5 quads (30 vertices * 16 bytes = 480 bytes)
    //   0..6:   front-facing stencil mark [16..48, 16..48] at z=0.5 (writes 0x5A)
    //   6..12:  back-facing rejected rect [0..16, 0..64] at z=0.5 (back=KEEP/NEVER in Pass 1)
    //   12..18: back-facing stencil mark [48..60, 4..16] at z=0.5 (writes 0x33 in Pass 1b)
    //   18..24: front-facing rejected rect [4..16, 4..16] at z=0.5 (front=KEEP/NEVER in Pass 1b)
    //   24..30: fullscreen quad at z=0.5 (front-facing)
    //   30..36: fullscreen quad at z=0.5 (back-facing)
    let mut verts: Vec<f32> = Vec::with_capacity(36 * 4);
    push_pixel_quad(&mut verts, [16, 16, 48, 48], [w, h], 0.5, false);
    push_pixel_quad(&mut verts, [0, 0, 16, 64], [w, h], 0.5, true);
    push_pixel_quad(&mut verts, [48, 4, 60, 16], [w, h], 0.5, true);
    push_pixel_quad(&mut verts, [4, 4, 16, 16], [w, h], 0.5, false);
    push_pixel_quad(&mut verts, [0, 0, w, h], [w, h], 0.5, false);
    push_pixel_quad(&mut verts, [0, 0, w, h], [w, h], 0.5, true);
    let mut vb_bytes = Vec::with_capacity(verts.len() * 4);
    for f in verts {
        vb_bytes.extend_from_slice(&f.to_le_bytes());
    }

    // Constant buffers:
    //   cb_pass2: MRT-4 independent blend + write-mask test
    //   cb_back:  back-face stencil pass (no blend, full write mask)
    //   cb_bias:  coplanar depth-bias overlay (no blend, full write mask)
    let rt0_clear = [0.20f32, 0.40, 0.10, 0.50];
    let rt1_clear = [0.20f32, 0.50, 0.80, 1.00];
    let rt2_clear_u32 = 7777u32;
    let rt3_clear = [0.10f32, 0.70, 0.20, 0.80];

    let rt0_src = [0.60f32, 0.20, 0.40, 0.50];
    let rt1_src = [1.00f32, 0.10, 0.00, 0.50];
    let rt2_src_u32 = 0xCAFE_BABEu32;
    let rt3_src = [0.90f32, 0.05, 0.85, 0.00];

    let rt0_back = [0.80f32, 0.20, 0.90, 1.00];
    let rt1_back = [0.00f32, 1.00, 0.25, 1.00];
    let rt2_back_u32 = 0xDEAD_BEEFu32;
    let rt3_back = [0.20f32, 0.90, 0.30, 1.00];

    let rt0_bias = [0.05f32, 0.95, 0.90, 1.00];
    let rt1_bias = [0.75f32, 0.25, 0.50, 1.00];
    let rt2_bias_u32 = 0x55AA_1234u32;
    let rt3_bias = [0.10f32, 0.20, 0.90, 1.00];

    let cb_pass2 = pack_mrt_cb(rt0_src, rt1_src, rt2_src_u32, rt3_src);
    let cb_back = pack_mrt_cb(rt0_back, rt1_back, rt2_back_u32, rt3_back);
    let cb_bias = pack_mrt_cb(rt0_bias, rt1_bias, rt2_bias_u32, rt3_bias);

    let res_ids = [
        53340u64, 53341, 53342, 53343, 53344, 53345, 53346, 53347, 53348, 53349, 53350, 53351,
        53352,
    ];
    let resources = vec![
        make_buffer_spec(res_ids[0], vb_bytes.len() as u64, true, false),
        make_buffer_spec(res_ids[1], cb_pass2.len() as u64, true, false),
        make_buffer_spec(res_ids[2], cb_back.len() as u64, true, false),
        make_buffer_spec(res_ids[3], cb_bias.len() as u64, true, false),
        make_tex2d_spec(res_ids[4], w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(
            res_ids[5],
            w,
            h,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(res_ids[6], w, h, DXGI_FORMAT_R32_UINT, false, true),
        make_tex2d_spec(res_ids[7], w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(res_ids[8], w, h, chosen_dsv, true, false),
        make_buffer_spec(res_ids[9], rb_bytes as u64, false, true),
        make_buffer_spec(res_ids[10], rt1_rb_bytes as u64, false, true),
        make_buffer_spec(res_ids[11], rb_bytes as u64, false, true),
        make_buffer_spec(res_ids[12], rb_bytes as u64, false, true),
    ];

    // PSO 1: Pass 1 front-face stencil mark (no color write, front=REPLACE/ALWAYS, back=KEEP/NEVER)
    let mut pso_mark_front = make_mrt4_pso(
        53360,
        vs_spv.clone(),
        ps_spv.clone(),
        ps_bindings.clone(),
        chosen_dsv,
    );
    pso_mark_front.write_mask = [0; 8];
    pso_mark_front.stencil_enable = true;
    pso_mark_front.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_REPLACE,
        func: D3D12_CMP_ALWAYS,
    };
    pso_mark_front.back_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_NEVER,
    };

    // PSO 2: Pass 1b back-face stencil mark (no color write, front=KEEP/NEVER, back=REPLACE/ALWAYS)
    let mut pso_mark_back = pso_mark_front.clone();
    pso_mark_back.id = 53361;
    pso_mark_back.front_stencil = pso_mark_front.back_stencil;
    pso_mark_back.back_stencil = pso_mark_front.front_stencil;

    // PSO 3: Pass 2 MRT-4 independent blend + write-mask + stencil == 0x5A + depth LESS/write
    let mut pso_mrt_blend = make_mrt4_pso(
        53362,
        vs_spv.clone(),
        ps_spv.clone(),
        ps_bindings.clone(),
        chosen_dsv,
    );
    pso_mrt_blend.depth_enable = true;
    pso_mrt_blend.depth_write = true;
    pso_mrt_blend.depth_func = D3D12_CMP_LESS;
    pso_mrt_blend.stencil_enable = true;
    pso_mrt_blend.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_EQUAL,
    };
    pso_mrt_blend.back_stencil = pso_mrt_blend.front_stencil;
    // RT0: additive (SRC_ALPHA, ONE)
    pso_mrt_blend.blend_enable[0] = true;
    pso_mrt_blend.src_blend[0] = D3D12_BLEND_SRC_ALPHA;
    pso_mrt_blend.dst_blend[0] = D3D12_BLEND_ONE;
    pso_mrt_blend.blend_op[0] = D3D12_BLEND_OP_ADD;
    pso_mrt_blend.src_blend_alpha[0] = D3D12_BLEND_SRC_ALPHA;
    pso_mrt_blend.dst_blend_alpha[0] = D3D12_BLEND_ONE;
    pso_mrt_blend.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;
    // RT1: standard alpha (SRC_ALPHA, INV_SRC_ALPHA)
    pso_mrt_blend.blend_enable[1] = true;
    pso_mrt_blend.src_blend[1] = D3D12_BLEND_SRC_ALPHA;
    pso_mrt_blend.dst_blend[1] = D3D12_BLEND_INV_SRC_ALPHA;
    pso_mrt_blend.blend_op[1] = D3D12_BLEND_OP_ADD;
    pso_mrt_blend.src_blend_alpha[1] = D3D12_BLEND_SRC_ALPHA;
    pso_mrt_blend.dst_blend_alpha[1] = D3D12_BLEND_INV_SRC_ALPHA;
    pso_mrt_blend.blend_op_alpha[1] = D3D12_BLEND_OP_ADD;
    // RT2 (R32_UINT): blend disabled (integer pass-through)
    pso_mrt_blend.blend_enable[2] = false;
    // RT3 (RGBA8_UNORM): R | B write mask only (preserves cleared G and A)
    pso_mrt_blend.blend_enable[3] = false;
    pso_mrt_blend.write_mask[3] = D3D12_COLOR_WRITE_ENABLE_RB;

    // PSO 4: Pass 2b back-face-only stencil == 0x33
    let mut pso_back_eq = make_mrt4_pso(
        53363,
        vs_spv.clone(),
        ps_spv.clone(),
        ps_bindings.clone(),
        chosen_dsv,
    );
    pso_back_eq.depth_enable = true;
    pso_back_eq.depth_write = true;
    pso_back_eq.depth_func = D3D12_CMP_LESS;
    pso_back_eq.stencil_enable = true;
    pso_back_eq.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_NEVER,
    };
    pso_back_eq.back_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_EQUAL,
    };

    // PSO 5: Pass 3 depth-bias coplanar overlay (depth LESS, stencil off, no blend)
    let mut pso_bias = make_mrt4_pso(53364, vs_spv, ps_spv, ps_bindings, chosen_dsv);
    pso_bias.depth_enable = true;
    pso_bias.depth_write = true;
    pso_bias.depth_func = D3D12_CMP_LESS;

    let slot_cb = |res_id: u64| {
        vec![D3d12ExecBoundSlot {
            spirv_binding: ps_cb_bind,
            kind: 0,
            stages: SHADER_STAGE_ALL_GFX,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: res_id,
                offset: 0,
                size: 64,
            },
        }]
    };

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: res_ids[4],
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: rt0_clear,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: res_ids[5],
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: rt1_clear,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: res_ids[6],
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [rt2_clear_u32 as f32, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: res_ids[7],
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: rt3_clear,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: res_ids[8],
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
            depth: 0.8,
            stencil: 0x00,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(res_ids[4], 0),
                D3d12ExecRenderTarget::mip(res_ids[5], 0),
                D3d12ExecRenderTarget::mip(res_ids[6], 0),
                D3d12ExecRenderTarget::mip(res_ids[7], 0),
            ],
            dsv: Some(D3d12ExecRenderTarget::mip(res_ids[8], 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(res_ids[0], 0, 16)],
        },
        // Pass 1: write stencil 0x5A on front-facing [16..48, 16..48]; reject back-facing [0..16, 0..64]
        D3d12ExecCommand::SetStencilRef(0x5A),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 53360,
            bindings: slot_cb(res_ids[1]),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 1b: write stencil 0x33 on back-facing [48..60, 4..16]; reject front-facing [4..16, 4..16]
        D3d12ExecCommand::SetStencilRef(0x33),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 53361,
            bindings: slot_cb(res_ids[1]),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        // Pass 2: MRT-4 draw with stencil == 0x5A and dynamic scissor [24..56, 10..40].
        // Effective updated region: [24..48, 16..40].
        D3d12ExecCommand::SetStencilRef(0x5A),
        D3d12ExecCommand::SetScissors(vec![[24, 10, 56, 40]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 53362,
            bindings: slot_cb(res_ids[1]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        },
        // Pass 2b: Back-face-only stencil == 0x33 over [0..64, 0..64].
        // Effective updated region: [48..60, 4..16].
        D3d12ExecCommand::SetStencilRef(0x33),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 53363,
            bindings: slot_cb(res_ids[2]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 30,
            first_instance: 0,
        },
        // Pass 3a: Coplanar overlay at z=0.5 with zero depth bias on [28..34, 20..36] (must lose CMP_LESS).
        D3d12ExecCommand::SetDepthBias {
            constant_factor: 0.0,
            clamp: 0.0,
            slope_factor: 0.0,
        },
        D3d12ExecCommand::SetScissors(vec![[28, 20, 34, 36]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 53364,
            bindings: slot_cb(res_ids[3]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        },
        // Pass 3b: Coplanar overlay at z=0.5 with negative depth bias on [34..40, 20..36] (must win CMP_LESS).
        D3d12ExecCommand::SetDepthBias {
            constant_factor: -64.0,
            clamp: 0.0,
            slope_factor: 0.0,
        },
        D3d12ExecCommand::SetScissors(vec![[34, 20, 40, 36]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 53364,
            bindings: slot_cb(res_ids[3]),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: res_ids[9],
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: res_ids[4],
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: res_ids[10],
            dst_offset: 0,
            row_pitch: rt1_row_pitch,
            width: w,
            height: h,
            src_tex_id: res_ids[5],
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: res_ids[11],
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: res_ids[6],
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: res_ids[12],
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: res_ids[7],
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[
                (res_ids[0], &vb_bytes),
                (res_ids[1], &cb_pass2),
                (res_ids[2], &cb_back),
                (res_ids[3], &cb_bias),
            ],
            &[
                (res_ids[9], rb_bytes),
                (res_ids[10], rt1_rb_bytes),
                (res_ids[11], rb_bytes),
                (res_ids[12], rb_bytes),
            ],
            &[
                pso_mark_front,
                pso_mark_back,
                pso_mrt_blend,
                pso_back_eq,
                pso_bias,
            ],
            &[],
            &cmds,
            None,
        )
        .expect("entry533 mrt4 execute_batch");
    assert_eq!(out.draw_calls, 6);

    let rt0_rb = &out.readback_buffers[0].1;
    let rt1_rb = &out.readback_buffers[1].1;
    let rt2_rb = &out.readback_buffers[2].1;
    let rt3_rb = &out.readback_buffers[3].1;

    let read_rgba8 = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let o = (y * row_pitch + x * 4) as usize;
        [buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]
    };
    let read_rgba16f = |buf: &[u8], x: u32, y: u32| -> [f32; 4] {
        let o = (y * rt1_row_pitch + x * 8) as usize;
        [
            f16_to_f32(u16::from_le_bytes([buf[o], buf[o + 1]])),
            f16_to_f32(u16::from_le_bytes([buf[o + 2], buf[o + 3]])),
            f16_to_f32(u16::from_le_bytes([buf[o + 4], buf[o + 5]])),
            f16_to_f32(u16::from_le_bytes([buf[o + 6], buf[o + 7]])),
        ]
    };
    let read_r32u = |buf: &[u8], x: u32, y: u32| -> u32 {
        let o = (y * row_pitch + x * 4) as usize;
        u32::from_le_bytes(buf[o..o + 4].try_into().unwrap())
    };
    let to_u8 = |c: [f32; 4]| c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
    let assert_rgba8 = |name: &str, x: u32, y: u32, got: [u8; 4], exp: [u8; 4]| {
        for c in 0..4 {
            assert!(
                got[c].abs_diff(exp[c]) <= 2,
                "{name} ({x},{y}) c={c}: got={got:?} exp={exp:?}"
            );
        }
    };
    let assert_rgba16f = |name: &str, x: u32, y: u32, got: [f32; 4], exp: [f32; 4]| {
        for c in 0..4 {
            assert!(
                got[c].is_finite() && (got[c] - exp[c]).abs() <= 0.01,
                "{name} ({x},{y}) c={c}: got={got:?} exp={exp:?}"
            );
        }
    };

    // Expected blended/masked values for Pass 2:
    // RT0 additive: dst + src * src.a
    let rt0_pass2 = to_u8([
        rt0_clear[0] + rt0_src[0] * rt0_src[3],
        rt0_clear[1] + rt0_src[1] * rt0_src[3],
        rt0_clear[2] + rt0_src[2] * rt0_src[3],
        rt0_clear[3] + rt0_src[3] * rt0_src[3],
    ]);
    // RT1 alpha blend: src * src.a + dst * (1 - src.a)
    let rt1_pass2 = [
        rt1_src[0] * rt1_src[3] + rt1_clear[0] * (1.0 - rt1_src[3]),
        rt1_src[1] * rt1_src[3] + rt1_clear[1] * (1.0 - rt1_src[3]),
        rt1_src[2] * rt1_src[3] + rt1_clear[2] * (1.0 - rt1_src[3]),
        rt1_src[3] * rt1_src[3] + rt1_clear[3] * (1.0 - rt1_src[3]),
    ];
    // RT3 write mask R | B: keep cleared G and A
    let rt3_pass2 = to_u8([rt3_src[0], rt3_clear[1], rt3_src[2], rt3_clear[3]]);

    let rt0_clear_u8 = to_u8(rt0_clear);
    let rt3_clear_u8 = to_u8(rt3_clear);
    let rt0_back_u8 = to_u8(rt0_back);
    let rt3_back_u8 = to_u8(rt3_back);
    let rt0_bias_u8 = to_u8(rt0_bias);
    let rt3_bias_u8 = to_u8(rt3_bias);

    let mut count_clear = 0u32;
    let mut count_pass2 = 0u32;
    let mut count_back = 0u32;
    let mut count_bias = 0u32;

    for y in 0..h {
        for x in 0..w {
            let in_bias_win = (34..40).contains(&x) && (20..36).contains(&y);
            let in_back_mark = (48..60).contains(&x) && (4..16).contains(&y);
            let in_pass2 = (24..48).contains(&x) && (16..40).contains(&y);

            let g0 = read_rgba8(rt0_rb, x, y);
            let g1 = read_rgba16f(rt1_rb, x, y);
            let g2 = read_r32u(rt2_rb, x, y);
            let g3 = read_rgba8(rt3_rb, x, y);

            if in_bias_win {
                count_bias += 1;
                assert_rgba8("bias RT0", x, y, g0, rt0_bias_u8);
                assert_rgba16f("bias RT1", x, y, g1, rt1_bias);
                assert_eq!(g2, rt2_bias_u32, "bias RT2 ({x},{y})");
                assert_rgba8("bias RT3", x, y, g3, rt3_bias_u8);
            } else if in_back_mark {
                count_back += 1;
                assert_rgba8("back RT0", x, y, g0, rt0_back_u8);
                assert_rgba16f("back RT1", x, y, g1, rt1_back);
                assert_eq!(g2, rt2_back_u32, "back RT2 ({x},{y})");
                assert_rgba8("back RT3", x, y, g3, rt3_back_u8);
            } else if in_pass2 {
                // Covers both regular Pass 2 pixels and zero-depth-bias [28..34, 20..36] losers.
                count_pass2 += 1;
                assert_rgba8("pass2 RT0", x, y, g0, rt0_pass2);
                assert_rgba16f("pass2 RT1", x, y, g1, rt1_pass2);
                assert_eq!(g2, rt2_src_u32, "pass2 RT2 ({x},{y})");
                assert_rgba8("pass2 RT3", x, y, g3, rt3_pass2);
            } else {
                // Outside stencil, scissor-clipped, and rejected front/back face regions.
                count_clear += 1;
                assert_rgba8("clear RT0", x, y, g0, rt0_clear_u8);
                assert_rgba16f("clear RT1", x, y, g1, rt1_clear);
                assert_eq!(g2, rt2_clear_u32, "clear RT2 ({x},{y})");
                assert_rgba8("clear RT3", x, y, g3, rt3_clear_u8);
            }
        }
    }

    // Sanity check exact pixel counts across all 4096 pixels of the 64x64 targets.
    assert_eq!(count_bias, 6 * 16);
    assert_eq!(count_back, 12 * 12);
    assert_eq!(count_pass2, (24 * 24) - (6 * 16));
    assert_eq!(count_clear, w * h - count_bias - count_back - count_pass2);

    eprintln!(
        "[entry533] mrt4 verified 4096/4096 pixels: pass2={count_pass2} back={count_back} bias={count_bias} clear={count_clear} (rt0_pass2={rt0_pass2:?} rt3_pass2={rt3_pass2:?})"
    );
    assert_zero_leaks(&mut exec, &res_ids);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
