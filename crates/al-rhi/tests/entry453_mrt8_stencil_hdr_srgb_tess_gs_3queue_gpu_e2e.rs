//! Entry #453: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. 8-MRT simultaneous rendering with `IndependentBlendEnable` (distinct blend ops, factors,
//!    and `ColorWriteMask` per `RT0..RT7`) + two-sided Stencil (distinct `FrontFace` vs `BackFace`
//!    `pass_op` and `depth_fail_op`, `StencilReadMask` / `StencilWriteMask`, and dynamic
//!    `SetStencilRef`).
//! 2. HDR and sRGB render targets + 4x MSAA resolve + sub-box `CopyTextureToTextureRegion` across
//!    `R16G16B16A16_FLOAT`, `R10G10B10A2_UNORM`, `R11G11B10_FLOAT`, and `R8G8B8A8_UNORM_SRGB`
//!    (verifying linear-to-sRGB hardware encoding, HDR > 1.0 preservation without clamping,
//!    linear-space sRGB MSAA resolve, and sentinel-guarded sub-box copies).
//! 3. Hardware Tessellation (`hs_5_0` + `ds_5_0` SM5 DXBC across `integer` / `fractional_odd` /
//!    `fractional_even` partitioning and `triangle` + `quad` domains with non-linear domain
//!    evaluation) + Instanced Geometry Shader (`gs_5_0` SM5 DXBC with `[instance(4)]`,
//!    `SV_GSInstanceID`, and `RestartStrip` / `cut`).
//! 4. 64-frame multi-pass async 3-queue timeline stress (alternating upload ring + `Copy` ->
//!    `Compute` -> `Direct` readback across 64 consecutive frames), proving 64/64 bit-exact
//!    frames, zero timeline deadlocks, and bounded slab/inline-UBO/retirement memory after warmup.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::dxbc::{build_dxbc_container, encode_dxbc_signature_chunk};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_spirv, validate_spirv, DxbcBindingKind,
    DxbcSpirvBinding, HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;

const D3D_TOPOLOGY_POINTLIST: u32 = 1;
const D3D_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_TOPOLOGY_3_CONTROL_POINT_PATCHLIST: u32 = 35;
const D3D_TOPOLOGY_4_CONTROL_POINT_PATCHLIST: u32 = 36;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;

const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_EQUAL: u32 = 3;
const D3D12_CMP_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;
const D3D12_STENCIL_OP_INCR_SAT: u32 = 4;
const D3D12_STENCIL_OP_INVERT: u32 = 6;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_BLEND_FACTOR: u32 = 14;
const D3D12_BLEND_INV_BLEND_FACTOR: u32 = 15;

const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_BLEND_OP_SUBTRACT: u32 = 2;
const D3D12_BLEND_OP_REV_SUBTRACT: u32 = 3;
const D3D12_BLEND_OP_MIN: u32 = 4;
const D3D12_BLEND_OP_MAX: u32 = 5;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const FULLSCREEN_TRI_VS: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    return float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
"#;

const POS_COLOR_VS: &str = r#"
struct VsIn {
    float4 pos : POSITION;
    float4 col : COLOR;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;

const PASSTHROUGH_COLOR_PS: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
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
    let dir = std::env::temp_dir().join(format!("al_entry453_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    _info: VulkanAdapterInfo,
    supports_independent_blend: bool,
    supports_tessellation: bool,
    supports_geometry: bool,
    supports_sample_rate_shading: bool,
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
            eprintln!("[entry453::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_independent_blend = vk_dev.supports_independent_blend();
    let supports_tessellation = vk_dev.supports_tessellation_shader();
    let supports_geometry = vk_dev.supports_geometry_shader();
    let supports_sample_rate_shading = vk_dev.supports_sample_rate_shading();
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!(
        "[entry453::{label}] adapter={} vendor=0x{:x} indep_blend={} tess={} geom={} sample_shading={}",
        info.device_name,
        info.vendor_id,
        supports_independent_blend,
        supports_tessellation,
        supports_geometry,
        supports_sample_rate_shading,
    );
    Some(TestEnv {
        exec,
        cache_dir,
        _info: info,
        supports_independent_blend,
        supports_tessellation,
        supports_geometry,
        supports_sample_rate_shading,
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

fn compile_hlsl_stage(
    label: &str,
    src: &str,
    entry: &str,
    target: &str,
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
    (opt_words, compiled.bindings)
}

fn compile_dxbc_stage(label: &str, dxbc: &[u8]) -> Vec<u32> {
    let (compiled, _) =
        compile_dxbc_to_spirv(dxbc, label, WaveTarget::Wave32, None, (0, 0, 0), None)
            .unwrap_or_else(|e| panic!("{label} DXBC compile failed: {e}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} DXBC SPIR-V invalid: {e}"));
    compiled.spirv.words
}

fn default_stencil_desc() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_ALWAYS,
    }
}

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings: Vec::new(),
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_CMP_LESS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil_desc(),
        back_stencil: default_stencil_desc(),
        sample_count: 1,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [D3D12_BLEND_ONE; 8],
        dst_blend: [D3D12_BLEND_ZERO; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [D3D12_BLEND_ZERO; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn find_readback(res: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    res.iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
        .1
        .as_slice()
}

fn tex_2d(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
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

fn tex_2d_dsv(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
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

fn tex_2d_msaa(
    id: u64,
    width: u32,
    height: u32,
    samples: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            sample_count: samples,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn buf_res(id: u64, size_bytes: u64, is_upload: bool, is_readback: bool) -> D3d12ExecResourceSpec {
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

fn assert_rgba8_close(label: &str, got: [u8; 4], expected: [u8; 4], tol: u8) {
    for c in 0..4 {
        let diff = got[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{label} ch={c}: got={got:?} expected={expected:?} (diff={diff} > tol={tol})"
        );
    }
}

fn pack_f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Decodes IEEE-754 binary16 bits into `f32`.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut m = mant;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Decodes an unsigned 11-bit (`mant_bits=6`) or 10-bit (`mant_bits=5`) float used by
/// `R11G11B10_FLOAT` (exponent bias `15`).
fn ufloat_to_f32(raw: u32, mant_bits: u32) -> f32 {
    let mant_mask = (1u32 << mant_bits) - 1;
    let exp = (raw >> mant_bits) & 0x1F;
    let mant = raw & mant_mask;
    if exp == 0 {
        if mant == 0 {
            return 0.0;
        }
        return (mant as f32) * 2.0f32.powi(-14 - (mant_bits as i32));
    }
    if exp == 0x1F {
        return if mant == 0 { f32::INFINITY } else { f32::NAN };
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(f_exp | (mant << (23 - mant_bits)))
}

fn decode_r11g11b10_float(packed: u32) -> [f32; 3] {
    let r = ufloat_to_f32(packed & 0x7FF, 6);
    let g = ufloat_to_f32((packed >> 11) & 0x7FF, 6);
    let b = ufloat_to_f32((packed >> 22) & 0x3FF, 5);
    [r, g, b]
}

fn decode_r10g10b10a2_unorm(packed: u32) -> [u32; 4] {
    [
        packed & 0x3FF,
        (packed >> 10) & 0x3FF,
        (packed >> 20) & 0x3FF,
        (packed >> 30) & 0x3,
    ]
}

fn linear_to_srgb(x: f32) -> f32 {
    let c = x.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn pack_shex(version_token: u32, body: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity((body.len() + 2) * 4);
    out.extend_from_slice(&version_token.to_le_bytes());
    out.extend_from_slice(&((body.len() + 2) as u32).to_le_bytes());
    for &w in body {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Builds a quad (2 triangles = 6 vertices) covering NDC `[x0..x1] x [y0..y1]` at depth `z`.
/// When `ccw_in_d3d_y_up` is true, vertices wind counter-clockwise in standard NDC (back-facing
/// when `front_ccw = false`); when false, clockwise (front-facing when `front_ccw = false`).
/// Note: `al-rhi` uses a positive-height viewport with D3D Y-up semantics or negative height;
/// the test asserts exact winding polarity dynamically rather than guessing!
fn push_ndc_quad(out: &mut Vec<f32>, rect: [f32; 4], z: f32, col: [f32; 4], reverse_winding: bool) {
    let [x0, y0, x1, y1] = rect;
    let p0 = [x0, y0, z, 1.0];
    let p1 = [x1, y0, z, 1.0];
    let p2 = [x1, y1, z, 1.0];
    let p3 = [x0, y1, z, 1.0];
    let verts = if reverse_winding {
        [p0, p2, p1, p0, p3, p2]
    } else {
        [p0, p1, p2, p0, p2, p3]
    };
    for v in verts {
        out.extend_from_slice(&v);
        out.extend_from_slice(&col);
    }
}

// ============================================================================
// Test 1: 8-MRT IndependentBlendEnable + Two-Sided Stencil
// ============================================================================

#[test]
fn entry453_mrt8_independent_blend_and_two_sided_stencil_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("mrt8_stencil") else {
        return;
    };
    assert!(
        env.supports_independent_blend,
        "adapter must support independentBlend for Test 1"
    );

    // ---- Part A: 8-MRT with distinct blend enable / op / factors / ColorWriteMask ----
    const W: u32 = 8;
    const H: u32 = 8;
    const ROW_PITCH: u32 = W * 4;
    const BUF_BYTES: u64 = (ROW_PITCH * H) as u64;

    let (vs_fs, _) = compile_hlsl_stage("e453_fs_vs", FULLSCREEN_TRI_VS, "main", "vs_5_0");
    let mrt8_ps_src = r#"
struct MrtOut {
    float4 c0 : SV_Target0;
    float4 c1 : SV_Target1;
    float4 c2 : SV_Target2;
    float4 c3 : SV_Target3;
    float4 c4 : SV_Target4;
    float4 c5 : SV_Target5;
    float4 c6 : SV_Target6;
    float4 c7 : SV_Target7;
};
MrtOut main(float4 pos : SV_Position) {
    MrtOut o;
    o.c0 = float4(0.20, 0.40, 0.60, 1.00); // overwrite
    o.c1 = float4(0.30, 0.20, 0.10, 0.40); // ADD src + dst (mask RGB=0x7, preserve A)
    o.c2 = float4(0.80, 0.70, 0.60, 0.90); // SUBTRACT src - dst
    o.c3 = float4(0.20, 0.30, 0.40, 0.10); // REV_SUBTRACT dst - src
    o.c4 = float4(0.20, 0.80, 0.30, 0.90); // MIN (mask GBA=0xE, preserve R)
    o.c5 = float4(0.20, 0.80, 0.30, 0.90); // MAX
    o.c6 = float4(0.80, 0.40, 0.60, 0.80); // BLEND_FACTOR / INV_BLEND_FACTOR
    o.c7 = float4(0.90, 0.10, 0.80, 0.20); // overwrite with mask RB=0x5 (preserve G,A)
    return o;
}
"#;
    let (ps_mrt8, _) = compile_hlsl_stage("e453_mrt8_ps", mrt8_ps_src, "main", "ps_5_0");

    let mut mrt8_pso = base_gfx_pso(453_001, vs_fs.clone(), ps_mrt8, DXGI_FORMAT_R8G8B8A8_UNORM);
    mrt8_pso.num_rts = 8;
    mrt8_pso.rtv_formats = [DXGI_FORMAT_R8G8B8A8_UNORM; 8];
    mrt8_pso.blend_enable = [false, true, true, true, true, true, true, false];
    mrt8_pso.src_blend = [
        D3D12_BLEND_ONE,
        D3D12_BLEND_ONE,
        D3D12_BLEND_ONE,
        D3D12_BLEND_ONE,
        D3D12_BLEND_ONE,
        D3D12_BLEND_ONE,
        D3D12_BLEND_BLEND_FACTOR,
        D3D12_BLEND_ONE,
    ];
    mrt8_pso.dst_blend = [
        D3D12_BLEND_ZERO,
        D3D12_BLEND_ONE,
        D3D12_BLEND_ONE,
        D3D12_BLEND_ONE,
        D3D12_BLEND_ONE,
        D3D12_BLEND_ONE,
        D3D12_BLEND_INV_BLEND_FACTOR,
        D3D12_BLEND_ZERO,
    ];
    mrt8_pso.blend_op = [
        D3D12_BLEND_OP_ADD,
        D3D12_BLEND_OP_ADD,
        D3D12_BLEND_OP_SUBTRACT,
        D3D12_BLEND_OP_REV_SUBTRACT,
        D3D12_BLEND_OP_MIN,
        D3D12_BLEND_OP_MAX,
        D3D12_BLEND_OP_ADD,
        D3D12_BLEND_OP_ADD,
    ];
    mrt8_pso.src_blend_alpha = mrt8_pso.src_blend;
    mrt8_pso.dst_blend_alpha = mrt8_pso.dst_blend;
    mrt8_pso.blend_op_alpha = mrt8_pso.blend_op;
    mrt8_pso.write_mask = [0xF, 0x7, 0xF, 0xF, 0xE, 0xF, 0xF, 0x5];

    let clears: [[f32; 4]; 8] = [
        [0.10, 0.10, 0.10, 0.10],
        [0.40, 0.50, 0.60, 0.70],
        [0.30, 0.20, 0.10, 0.40],
        [0.70, 0.80, 0.90, 0.60],
        [0.50, 0.40, 0.70, 0.30],
        [0.50, 0.40, 0.70, 0.30],
        [0.20, 0.80, 0.40, 0.20],
        [0.10, 0.60, 0.20, 0.80],
    ];
    let blend_factor = [0.50f32, 0.25f32, 0.75f32, 0.50f32];

    let mut resources = Vec::new();
    let mut cmds = Vec::new();
    let mut readbacks = Vec::new();
    let mut rtvs = Vec::new();
    for (i, &clear_col) in clears.iter().enumerate() {
        let rt_id = 453_100 + i as u64;
        let rb_id = 453_110 + i as u64;
        resources.push(tex_2d(rt_id, W, H, DXGI_FORMAT_R8G8B8A8_UNORM));
        resources.push(buf_res(rb_id, BUF_BYTES, false, true));
        readbacks.push((rb_id, BUF_BYTES as usize));
        rtvs.push(D3d12ExecRenderTarget::mip(rt_id, 0));
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_col,
            rects: Vec::new(),
        });
    }
    cmds.push(D3d12ExecCommand::SetRenderTargets { rtvs, dsv: None });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0, 0, W as i32, H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST));
    cmds.push(D3d12ExecCommand::SetBlendFactor(blend_factor));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: mrt8_pso.id,
        bindings: Vec::new(),
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    for i in 0..8 {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 453_110 + i as u64,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 453_100 + i as u64,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let res = env
        .exec
        .execute_batch(&resources, &[], &readbacks, &[mrt8_pso], &[], &cmds, None)
        .expect("MRT8 batch failed");

    let expected_mrt8: [[u8; 4]; 8] = [
        [51, 102, 153, 255],  // RT0 overwrite
        [179, 179, 179, 179], // RT1 ADD (0.7,0.7,0.7), A preserved (0.7 -> 179)
        [128, 128, 128, 128], // RT2 SUBTRACT (0.5,0.5,0.5,0.5)
        [128, 128, 128, 128], // RT3 REV_SUBTRACT (0.5,0.5,0.5,0.5)
        [128, 102, 77, 77],   // RT4 MIN with mask GBA: R preserved (0.5->128), GBA=min
        [128, 204, 179, 230], // RT5 MAX (0.5,0.8,0.7,0.9)
        [128, 179, 140, 128], // RT6 factor mix: [0.5, 0.7, 0.55, 0.5]
        [230, 153, 204, 204], // RT7 overwrite RB mask: R=0.9, G=0.6(kept), B=0.8, A=0.8(kept)
    ];
    for (i, &exp) in expected_mrt8.iter().enumerate() {
        let bytes = find_readback(&res.readback_buffers, 453_110 + i as u64);
        let center_idx = ((H / 2) * ROW_PITCH + (W / 2) * 4) as usize;
        let got = [
            bytes[center_idx],
            bytes[center_idx + 1],
            bytes[center_idx + 2],
            bytes[center_idx + 3],
        ];
        assert_rgba8_close(&format!("mrt8_rt{i}"), got, exp, 2);
    }

    // ---- Part B: Two-sided Stencil + Read/WriteMask + Dynamic SetStencilRef ----
    const SW: u32 = 32;
    const SH: u32 = 8;
    const S_PITCH: u32 = SW * 4;
    const S_BYTES: u64 = (S_PITCH * SH) as u64;

    let (vs_pc, _) = compile_hlsl_stage("e453_pc_vs", POS_COLOR_VS, "main", "vs_5_0");
    let (ps_pc, _) = compile_hlsl_stage("e453_pc_ps", PASSTHROUGH_COLOR_PS, "main", "ps_5_0");
    let vb_layout = vec![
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
    ];

    // Pass 1 PSO: depth test LESS, no depth write, no color write, two-sided stencil with
    // write_mask=0x0F preserving upper nibble 0x30.
    let mut stencil_write_pso = base_gfx_pso(
        453_002,
        vs_pc.clone(),
        ps_pc.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    stencil_write_pso.vs_inputs = vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)];
    stencil_write_pso.input_elements = vb_layout.clone();
    stencil_write_pso.front_ccw = false;
    stencil_write_pso.depth_enable = true;
    stencil_write_pso.depth_write = false;
    stencil_write_pso.depth_func = D3D12_CMP_LESS;
    stencil_write_pso.stencil_enable = true;
    stencil_write_pso.stencil_read_mask = 0xFF;
    stencil_write_pso.stencil_write_mask = 0x0F;
    stencil_write_pso.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_INVERT, // 0x30 -> 0x3F (masked by 0x0F)
        pass_op: D3D12_STENCIL_OP_REPLACE,      // 0x30 -> 0x30 | (ref & 0x0F)
        func: D3D12_CMP_ALWAYS,
    };
    stencil_write_pso.back_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_REPLACE, // 0x30 -> 0x30 | (ref & 0x0F)
        pass_op: D3D12_STENCIL_OP_INCR_SAT,      // 0x30 -> 0x31
        func: D3D12_CMP_ALWAYS,
    };
    stencil_write_pso.write_mask = [0x0; 8];
    stencil_write_pso.dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;

    // Pass 2 PSO: read lower nibble (read_mask=0x0F) with dynamic SetStencilRef.
    let mut stencil_read_low_pso = base_gfx_pso(
        453_003,
        vs_pc.clone(),
        ps_pc.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    stencil_read_low_pso.vs_inputs =
        vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)];
    stencil_read_low_pso.input_elements = vb_layout.clone();
    stencil_read_low_pso.depth_enable = false;
    stencil_read_low_pso.stencil_enable = true;
    stencil_read_low_pso.stencil_read_mask = 0x0F;
    stencil_read_low_pso.stencil_write_mask = 0x00;
    let eq_keep = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_EQUAL,
    };
    stencil_read_low_pso.front_stencil = eq_keep;
    stencil_read_low_pso.back_stencil = eq_keep;
    stencil_read_low_pso.dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;

    // Pass 3 PSO: verify upper nibble 0x30 survived write_mask=0x0F via read_mask=0xF0.
    let mut stencil_read_hi_pso = stencil_read_low_pso.clone();
    stencil_read_hi_pso.id = 453_004;
    stencil_read_hi_pso.stencil_read_mask = 0xF0;
    stencil_read_hi_pso.write_mask = [0x8; 8]; // alpha channel only

    // Build 4 column quads (write pass) + 6 fullscreen quads (read pass).
    let mut verts = Vec::<f32>::new();
    let white = [1.0, 1.0, 1.0, 1.0];
    // Col 0 [-1.0, -0.5]: face A, depth pass (z=0.25 < 0.5)
    push_ndc_quad(&mut verts, [-1.0, -1.0, -0.5, 1.0], 0.25, white, false);
    // Col 1 [-0.5, 0.0]: face B (opposite winding), depth pass (z=0.25 < 0.5)
    push_ndc_quad(&mut verts, [-0.5, -1.0, 0.0, 1.0], 0.25, white, true);
    // Col 2 [0.0, 0.5]: face A, depth fail (z=0.75 > 0.5)
    push_ndc_quad(&mut verts, [0.0, -1.0, 0.5, 1.0], 0.75, white, false);
    // Col 3 [0.5, 1.0]: face B (opposite winding), depth fail (z=0.75 > 0.5)
    push_ndc_quad(&mut verts, [0.5, -1.0, 1.0, 1.0], 0.75, white, true);

    // Fullscreen read quads (starting at vertex 24):
    // 24: ref low == 0x5 -> RED
    push_ndc_quad(
        &mut verts,
        [-1.0, -1.0, 1.0, 1.0],
        0.0,
        [1.0, 0.0, 0.0, 0.0],
        false,
    );
    // 30: ref low == 0x1 -> GREEN
    push_ndc_quad(
        &mut verts,
        [-1.0, -1.0, 1.0, 1.0],
        0.0,
        [0.0, 1.0, 0.0, 0.0],
        false,
    );
    // 36: ref low == 0xF -> BLUE
    push_ndc_quad(
        &mut verts,
        [-1.0, -1.0, 1.0, 1.0],
        0.0,
        [0.0, 0.0, 1.0, 0.0],
        false,
    );
    // 42: ref low == 0xA -> YELLOW
    push_ndc_quad(
        &mut verts,
        [-1.0, -1.0, 1.0, 1.0],
        0.0,
        [1.0, 1.0, 0.0, 0.0],
        false,
    );
    // 48: ref hi == 0x30 -> A=0.5 (128)
    push_ndc_quad(
        &mut verts,
        [-1.0, -1.0, 1.0, 1.0],
        0.0,
        [0.0, 0.0, 0.0, 0.5],
        false,
    );
    // 54: ref hi == 0x00 -> A=1.0 (must NOT pass anywhere!)
    push_ndc_quad(
        &mut verts,
        [-1.0, -1.0, 1.0, 1.0],
        0.0,
        [0.0, 0.0, 0.0, 1.0],
        false,
    );
    let vb_bytes = pack_f32_bytes(&verts);

    let s_resources = [
        tex_2d(453_200, SW, SH, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex_2d_dsv(453_201, SW, SH, DXGI_FORMAT_D24_UNORM_S8_UINT),
        buf_res(453_202, vb_bytes.len() as u64, true, false),
        buf_res(453_203, S_BYTES, false, true),
    ];
    let s_cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 453_200,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 453_201,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3, // depth + stencil
            depth: 0.5,
            stencil: 0x30,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(453_200, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(453_201, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, SW as f32, SH as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, SW as i32, SH as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(453_202, 0, 32)],
        },
        // Col 0 (face A pass): ref=0xF5 -> REPLACE=0x35 (front) or INCR_SAT=0x31 (back)
        D3d12ExecCommand::SetStencilRef(0xF5),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 453_002,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Col 1 (face B pass)
        D3d12ExecCommand::DrawInstanced {
            pso_id: 453_002,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        // Col 2 (face A depth fail): INVERT=0x3F (front) or REPLACE(0xFA)=0x3A (back)
        D3d12ExecCommand::SetStencilRef(0xFA),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 453_002,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        // Col 3 (face B depth fail)
        D3d12ExecCommand::DrawInstanced {
            pso_id: 453_002,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
        // Readback low nibble with distinct upper nibbles in SetStencilRef (tests read_mask=0x0F).
        D3d12ExecCommand::SetStencilRef(0x85),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 453_003,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(0x91),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 453_003,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 30,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(0xAF),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 453_003,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 36,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(0xBA),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 453_003,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 42,
            first_instance: 0,
        },
        // Verify upper nibble 0x30 was preserved by write_mask=0x0F.
        D3d12ExecCommand::SetStencilRef(0x37),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 453_004,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 48,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(0x07),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 453_004,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 54,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 453_203,
            dst_offset: 0,
            row_pitch: S_PITCH,
            width: SW,
            height: SH,
            src_tex_id: 453_200,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let s_res = env
        .exec
        .execute_batch(
            &s_resources,
            &[(453_202, vb_bytes.as_slice())],
            &[(453_203, S_BYTES as usize)],
            &[stencil_write_pso, stencil_read_low_pso, stencil_read_hi_pso],
            &[],
            &s_cmds,
            None,
        )
        .expect("two-sided stencil batch failed");

    let sb = find_readback(&s_res.readback_buffers, 453_203);
    let sample_col = |cx: u32| -> [u8; 4] {
        let idx = ((SH / 2) * S_PITCH + cx * 4) as usize;
        [sb[idx], sb[idx + 1], sb[idx + 2], sb[idx + 3]]
    };
    let c0 = sample_col(4);
    let c1 = sample_col(12);
    let c2 = sample_col(20);
    let c3 = sample_col(28);

    // Confirm exact upper-nibble preservation across all 4 columns (A == 128, not 0 or 255).
    for (ci, col) in [c0, c1, c2, c3].iter().enumerate() {
        assert!(
            col[3].abs_diff(128) <= 1,
            "stencil col{ci} upper-nibble mask failed: got={col:?} (expected alpha ~128)"
        );
    }
    // Check either (face A=front, face B=back) or flipped Y winding (face A=back, face B=front),
    // ensuring all 4 outcomes are distinct and match exact FrontFace vs BackFace ops.
    let rgb = |c: [u8; 4]| [c[0], c[1], c[2]];
    let a_front_set = [rgb(c0), rgb(c1), rgb(c2), rgb(c3)]
        == [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]];
    let a_back_set = [rgb(c0), rgb(c1), rgb(c2), rgb(c3)]
        == [[0, 255, 0], [255, 0, 0], [255, 255, 0], [0, 0, 255]];
    assert!(
        a_front_set || a_back_set,
        "two-sided stencil mismatch: c0={c0:?} c1={c1:?} c2={c2:?} c3={c3:?}"
    );
    eprintln!(
        "[entry453::mrt8_stencil] PASS: mrt8=ok stencil=ok faceA_front={a_front_set} cols=[{c0:?}, {c1:?}, {c2:?}, {c3:?}]"
    );
}

// ============================================================================
// Test 2: HDR + sRGB Render Targets, 4x MSAA Resolve, and Sub-Box Copies
// ============================================================================

#[test]
fn entry453_hdr_srgb_rt_msaa_resolve_and_subbox_copy_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("hdr_srgb_msaa") else {
        return;
    };
    let use_sample_shading = env.supports_sample_rate_shading;
    let (vs_fs, _) = compile_hlsl_stage("e453_hdr_vs", FULLSCREEN_TRI_VS, "main", "vs_5_0");

    const W: u32 = 16;
    const H: u32 = 16;
    const BOX_SRC: [u32; 3] = [2, 3, 0];
    const BOX_DST: [u32; 3] = [8, 9, 0];
    const BOX_EXT: [u32; 3] = [4, 4, 1];

    // Helper: run one 4x MSAA render -> ResolveSubresource -> sub-box CopyTextureToTextureRegion
    // -> CopyTextureToBuffer pipeline for a given format.
    let run_format = |env: &mut TestEnv,
                      id_base: u64,
                      dxgi_fmt: u32,
                      bpp: u32,
                      ps_src: &str,
                      clear_sentinel: [f32; 4]|
     -> Vec<u8> {
        let (ps, _) =
            compile_hlsl_stage(&format!("e453_fmt_{dxgi_fmt}_ps"), ps_src, "main", "ps_5_0");
        let mut pso = base_gfx_pso(id_base, vs_fs.clone(), ps, dxgi_fmt);
        pso.sample_count = 4;
        if use_sample_shading {
            env.exec.set_graphics_pso_ext(
                pso.id,
                D3d12ExecGraphicsPsoExt::default().with_sample_shading(true, 1.0),
            );
        }
        let pitch = W * bpp;
        let bytes = (pitch * H) as u64;
        let ms_id = id_base + 1;
        let resolved_id = id_base + 2;
        let copy_dst_id = id_base + 3;
        let rb_id = id_base + 4;
        let resources = [
            tex_2d_msaa(ms_id, W, H, 4, dxgi_fmt),
            tex_2d(resolved_id, W, H, dxgi_fmt),
            tex_2d(copy_dst_id, W, H, dxgi_fmt),
            buf_res(rb_id, bytes, false, true),
        ];
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: ms_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: copy_dst_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: clear_sentinel,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(ms_id, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: pso.id,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ResolveSubresource {
                dst_id: resolved_id,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [0, 0],
                src_id: ms_id,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [0, 0],
                extent: [W, H],
            },
            D3d12ExecCommand::CopyTextureToTextureRegion {
                dst_id: copy_dst_id,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: BOX_DST,
                src_id: resolved_id,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: BOX_SRC,
                extent: BOX_EXT,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: copy_dst_id,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let res = env
            .exec
            .execute_batch(
                &resources,
                &[],
                &[(rb_id, bytes as usize)],
                &[pso],
                &[],
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("format {dxgi_fmt} batch failed: {e}"));
        find_readback(&res.readback_buffers, rb_id).to_vec()
    };

    // 1. R16G16B16A16_FLOAT (HDR > 1.0 preserved without clamping + MSAA resolve)
    let f16_ps = if use_sample_shading {
        r#"
float4 main(float4 pos : SV_Position, uint sid : SV_SampleIndex) : SV_Target0 {
    return (sid < 2) ? float4(4.0, 0.5, 2.0, 1.0) : float4(0.0, 2.5, 0.0, 0.5);
}
"#
    } else {
        r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(2.0, 1.5, 1.0, 0.75);
}
"#
    };
    let f16_bytes = run_format(
        &mut env,
        453_300,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        8,
        f16_ps,
        [0.25, 0.0, 0.0, 1.0],
    );
    let read_f16_px = |x: u32, y: u32| -> [f32; 4] {
        let i = ((y * W + x) * 8) as usize;
        [
            f16_to_f32(u16::from_le_bytes([f16_bytes[i], f16_bytes[i + 1]])),
            f16_to_f32(u16::from_le_bytes([f16_bytes[i + 2], f16_bytes[i + 3]])),
            f16_to_f32(u16::from_le_bytes([f16_bytes[i + 4], f16_bytes[i + 5]])),
            f16_to_f32(u16::from_le_bytes([f16_bytes[i + 6], f16_bytes[i + 7]])),
        ]
    };
    let f16_in = read_f16_px(BOX_DST[0] + 1, BOX_DST[1] + 1);
    let f16_out = read_f16_px(0, 0);
    assert!(
        (f16_in[0] - 2.0).abs() < 0.01
            && (f16_in[1] - 1.5).abs() < 0.01
            && (f16_in[2] - 1.0).abs() < 0.01
            && (f16_in[3] - 0.75).abs() < 0.01,
        "R16G16B16A16_FLOAT HDR resolve mismatch: got={f16_in:?}"
    );
    assert!(
        (f16_out[0] - 0.25).abs() < 0.01 && f16_out[1] == 0.0 && f16_out[2] == 0.0,
        "R16G16B16A16_FLOAT outside sub-box clobbered: got={f16_out:?}"
    );

    // 2. R10G10B10A2_UNORM (10-bit precision beyond 8-bit)
    let r10_ps = if use_sample_shading {
        r#"
float4 main(float4 pos : SV_Position, uint sid : SV_SampleIndex) : SV_Target0 {
    return (sid < 2)
        ? float4(200.0 / 1023.0, 600.0 / 1023.0, 900.0 / 1023.0, 0.0)
        : float4(400.0 / 1023.0, 200.0 / 1023.0, 100.0 / 1023.0, 2.0 / 3.0);
}
"#
    } else {
        r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(300.0 / 1023.0, 400.0 / 1023.0, 500.0 / 1023.0, 1.0 / 3.0);
}
"#
    };
    let r10_bytes = run_format(
        &mut env,
        453_320,
        DXGI_FORMAT_R10G10B10A2_UNORM,
        4,
        r10_ps,
        [0.0, 0.0, 1.0, 1.0],
    );
    let read_u32_px = |buf: &[u8], x: u32, y: u32| -> u32 {
        let i = ((y * W + x) * 4) as usize;
        u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]])
    };
    let r10_in = decode_r10g10b10a2_unorm(read_u32_px(&r10_bytes, BOX_DST[0] + 2, BOX_DST[1] + 2));
    let r10_out = decode_r10g10b10a2_unorm(read_u32_px(&r10_bytes, 1, 1));
    assert!(
        r10_in[0].abs_diff(300) <= 2
            && r10_in[1].abs_diff(400) <= 2
            && r10_in[2].abs_diff(500) <= 2
            && r10_in[3] == 1,
        "R10G10B10A2_UNORM resolve mismatch: got={r10_in:?}"
    );
    assert_eq!(
        r10_out,
        [0, 0, 1023, 3],
        "R10G10B10A2_UNORM outside sub-box clobbered: got={r10_out:?}"
    );

    // 3. R11G11B10_FLOAT (unsigned HDR > 1.0 preserved without clamping + MSAA resolve)
    let r11_ps = if use_sample_shading {
        r#"
float4 main(float4 pos : SV_Position, uint sid : SV_SampleIndex) : SV_Target0 {
    return (sid < 2) ? float4(6.0, 3.0, 2.0, 1.0) : float4(2.0, 1.0, 0.5, 1.0);
}
"#
    } else {
        r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(4.0, 2.0, 1.25, 1.0);
}
"#
    };
    let r11_bytes = run_format(
        &mut env,
        453_340,
        DXGI_FORMAT_R11G11B10_FLOAT,
        4,
        r11_ps,
        [0.0, 0.5, 0.0, 1.0],
    );
    let r11_in = decode_r11g11b10_float(read_u32_px(&r11_bytes, BOX_DST[0] + 1, BOX_DST[1] + 2));
    let r11_out = decode_r11g11b10_float(read_u32_px(&r11_bytes, 14, 14));
    assert!(
        (r11_in[0] - 4.0).abs() < 0.02
            && (r11_in[1] - 2.0).abs() < 0.02
            && (r11_in[2] - 1.25).abs() < 0.02,
        "R11G11B10_FLOAT HDR resolve mismatch: got={r11_in:?}"
    );
    assert!(
        r11_out[0] == 0.0 && (r11_out[1] - 0.5).abs() < 0.01 && r11_out[2] == 0.0,
        "R11G11B10_FLOAT outside sub-box clobbered: got={r11_out:?}"
    );

    // 4. R8G8B8A8_UNORM_SRGB (exact hardware linear->sRGB encoding + linear-space MSAA resolve)
    let srgb_ps = if use_sample_shading {
        // Samples 0,1 = (1.0, 0.05, 0.0, 0.5), Samples 2,3 = (0.0, 0.05, 0.522522, 0.5).
        // Linear average = (0.5, 0.05, 0.261261, 0.5).
        // Hardware sRGB encoding:
        //   R = srgb(0.5) ~= 0.7354 -> 188 (vs naive sRGB-space avg 128!)
        //   G = srgb(0.05) ~= 0.2491 -> 64 (vs un-encoded linear 13!)
        //   B = srgb(0.261261) ~= 0.5480 -> 140
        //   A = linear 0.5 -> 128 (alpha is NOT gamma encoded!)
        r#"
float4 main(float4 pos : SV_Position, uint sid : SV_SampleIndex) : SV_Target0 {
    return (sid < 2) ? float4(1.0, 0.05, 0.0, 0.5) : float4(0.0, 0.05, 0.522522, 0.5);
}
"#
    } else {
        r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(0.5, 0.05, 0.261261, 0.5);
}
"#
    };
    let srgb_bytes = run_format(
        &mut env,
        453_360,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        4,
        srgb_ps,
        [0.0, 0.0, 0.0, 1.0],
    );
    let read_rgba8 = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = ((y * W + x) * 4) as usize;
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };
    let srgb_in = read_rgba8(&srgb_bytes, BOX_DST[0] + 1, BOX_DST[1] + 1);
    let srgb_out = read_rgba8(&srgb_bytes, 3, 2);
    let exp_srgb = [
        (linear_to_srgb(0.5) * 255.0).round() as u8,
        (linear_to_srgb(0.05) * 255.0).round() as u8,
        (linear_to_srgb(0.261_261) * 255.0).round() as u8,
        128u8,
    ];
    // Allow small tolerance for hardware sRGB resolve rounding.
    assert_rgba8_close("R8G8B8A8_UNORM_SRGB", srgb_in, exp_srgb, 3);
    assert_eq!(
        srgb_out,
        [0, 0, 0, 255],
        "R8G8B8A8_UNORM_SRGB outside sub-box clobbered: got={srgb_out:?}"
    );

    eprintln!(
        "[entry453::hdr_srgb_msaa] PASS: f16={f16_in:?} r10={r10_in:?} r11={r11_in:?} srgb={srgb_in:?} (exp={exp_srgb:?}) sample_shading={use_sample_shading}"
    );
}

// ============================================================================
// Test 3: Hardware Tessellation (hs_5_0 + ds_5_0) + Instanced GS (gs_5_0)
// ============================================================================

/// Builds a real SM5 `hs_5_0` DXBC container for either `tri` (`domain=2, cp=3`) or `quad`
/// (`domain=3, cp=4`) with the requested partitioning (`1=integer, 3=fractional_odd,
/// 4=fractional_even`) setting all edge and inside tessellation factors to `tess_factor`.
fn build_sm5_hs_dxbc(is_quad: bool, partitioning_raw: u32, tess_factor: f32) -> Vec<u8> {
    let cp = if is_quad { 4u32 } else { 3u32 };
    let domain_raw = if is_quad { 3u32 } else { 2u32 };
    let prim_ccw = 4u32;
    let tf_bits = tess_factor.to_bits();
    let isgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let osgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);

    let mut body = vec![
        // hs_decls
        0x0100_0071,
        // dcl_input_control_point_count cp
        0x0100_0093 | (cp << 11),
        // dcl_output_control_point_count cp
        0x0100_0094 | (cp << 11),
        // dcl_tessellator_domain
        0x0100_0095 | (domain_raw << 11),
        // dcl_tessellator_partitioning
        0x0100_0096 | (partitioning_raw << 11),
        // dcl_tessellator_output_primitive triangle_ccw
        0x0100_0097 | (prim_ccw << 11),
        // dcl_hs_max_tessfactor 16.0
        0x0200_0098,
        16.0f32.to_bits(),
        // hs_control_point_phase
        0x0100_0072,
        // dcl_input vOutputControlPointID (reg 22, 0D scalar)
        0x0200_005F,
        0x0001_6001,
        // dcl_input vicp[cp][0].xyzw
        0x0400_005F,
        0x0021_90F2,
        cp,
        0,
        // dcl_output o0.xyzw
        0x0300_0065,
        0x0010_20F2,
        0,
        // mov o0.xyzw, vicp[vOutputControlPointID + 0][0].xyzw
        // dst: o0.xyzw (2 words). src: reg=25 (vicp), 2D (dim0=imm32+rel(3), dim1=imm32(0)).
        0x0800_0036,
        0x0010_20F2,
        0,
        2 | (1 << 2) | (0xE4 << 4) | (25 << 12) | (2 << 20) | (3 << 22),
        0,
        0x0001_6001, // relative index: vOutputControlPointID
        0,           // attribute register 0
        // ret
        0x0100_003E,
        // hs_fork_phase
        0x0100_0073,
        // dcl_hs_fork_phase_instance_count 1
        0x0200_0099,
        1,
    ];
    if is_quad {
        // Quad edge factors o0..o3 (11..14), inside o4..o5 (15..16).
        for reg in 0..6u32 {
            body.extend_from_slice(&[0x0400_0067, 0x0010_2012, reg, 11 + reg]);
        }
        for reg in 0..6u32 {
            body.extend_from_slice(&[0x0500_0036, 0x0010_2012, reg, 0x0000_4001, tf_bits]);
        }
    } else {
        // Tri edge factors o0..o2 (17..19), inside o3 (20).
        for reg in 0..4u32 {
            body.extend_from_slice(&[0x0400_0067, 0x0010_2012, reg, 17 + reg]);
        }
        for reg in 0..4u32 {
            body.extend_from_slice(&[0x0500_0036, 0x0010_2012, reg, 0x0000_4001, tf_bits]);
        }
    }
    body.push(0x0100_003E); // ret

    let shex = pack_shex(0x0003_0050, &body);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

/// Builds a real SM5 `ds_5_0` DXBC container for `tri` or `quad` that interpolates control point
/// positions using `vDomain` AND computes a non-linear interior bump in `o1.xyzw` (zero at all
/// patch corners, peaking at `1.0` at the patch center) so only genuine hardware tessellation
/// produces non-zero interior output.
fn build_sm5_ds_dxbc(is_quad: bool, partitioning_raw: u32) -> Vec<u8> {
    let cp = if is_quad { 4u32 } else { 3u32 };
    let domain_raw = if is_quad { 3u32 } else { 2u32 };
    let prim_ccw = 4u32;
    let isgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let osgn = encode_dxbc_signature_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0xF),
    ]);
    let vdom_x = (28u32 << 12) | 0x0000_0006; // vDomain.xxxx
    let vdom_y = (28u32 << 12) | 0x0000_0556; // vDomain.yyyy
    let vdom_z = (28u32 << 12) | 0x0000_0AA6; // vDomain.zzzz

    let mut body = vec![
        0x0100_0095 | (domain_raw << 11),
        0x0100_0096 | (partitioning_raw << 11),
        0x0100_0097 | (prim_ccw << 11),
        0x0100_0093 | (cp << 11),
        // dcl_temps 4
        0x0200_0068,
        4,
        // dcl_input vicp[cp][0].xyzw
        0x0400_005F,
        0x0021_90F2,
        cp,
        0,
        // dcl_input vDomain.xyz
        0x0200_005F,
        0x0001_C072,
        // dcl_output_siv o0.xyzw, position
        0x0400_0067,
        0x0010_20F2,
        0,
        1,
        // dcl_output o1.xyzw
        0x0300_0065,
        0x0010_20F2,
        1,
    ];
    if is_quad {
        // Bilinear quad position:
        // r0 = vicp[0] + (vicp[1] - vicp[0]) * u
        // r1 = vicp[2] + (vicp[3] - vicp[2]) * u
        // o0 = r0 + (r1 - r0) * v
        // sub r2, vicp[1], vicp[0] (op=add with neg? use add r2, vicp[1], -vicp[0] -> neg bit 0x8000_0000)
        // add (0x00), mul (0x38), mad (0x32)
        // r2 = vicp[1] + (-vicp[0])
        let neg_ext = 0x8000_0000u32;
        let vicp_ext = 0x0021_9E46u32;
        let neg_mod = 0x0000_0041u32;
        // add r2.xyzw, vicp[1][0], -vicp[0][0] (10 words)
        body.extend_from_slice(&[
            0x0A00_0000,
            0x0010_00F2,
            2,
            vicp_ext,
            1,
            0,
            vicp_ext | neg_ext,
            neg_mod,
            0,
            0,
        ]);
        // mad r0.xyzw, r2.xyzw, vDomain.xxxx, vicp[0][0] (9 words)
        body.extend_from_slice(&[
            0x0900_0032,
            0x0010_00F2,
            0,
            0x0010_0E46,
            2,
            vdom_x,
            vicp_ext,
            0,
            0,
        ]);
        // add r3.xyzw, vicp[3][0], -vicp[2][0] (10 words)
        body.extend_from_slice(&[
            0x0A00_0000,
            0x0010_00F2,
            3,
            vicp_ext,
            3,
            0,
            vicp_ext | neg_ext,
            neg_mod,
            2,
            0,
        ]);
        // mad r1.xyzw, r3.xyzw, vDomain.xxxx, vicp[2][0] (9 words)
        body.extend_from_slice(&[
            0x0900_0032,
            0x0010_00F2,
            1,
            0x0010_0E46,
            3,
            vdom_x,
            vicp_ext,
            2,
            0,
        ]);
        // add r2.xyzw, r1.xyzw, -r0.xyzw (8 words)
        body.extend_from_slice(&[
            0x0800_0000,
            0x0010_00F2,
            2,
            0x0010_0E46,
            1,
            0x0010_0E46 | neg_ext,
            neg_mod,
            0,
        ]);
        // mad o0.xyzw, r2.xyzw, vDomain.yyyy, r0.xyzw (8 words)
        body.extend_from_slice(&[
            0x0800_0032,
            0x0010_20F2,
            0,
            0x0010_0E46,
            2,
            vdom_y,
            0x0010_0E46,
            0,
        ]);
        // Quadratic interior bump:
        // r2.x = 1.0 - vDomain.x
        body.extend_from_slice(&[
            0x0700_0000,
            0x0010_0012,
            2,
            0x0000_4001,
            1.0f32.to_bits(),
            vdom_x | neg_ext,
            neg_mod,
        ]);
        // r2.x = r2.x * vDomain.x
        body.extend_from_slice(&[0x0600_0038, 0x0010_0012, 2, 0x0010_000A, 2, vdom_x]);
        // r2.x = r2.x * 4.0  (peaks at 1.0 at u=0.5, 0.0 at u=0 or 1)
        body.extend_from_slice(&[
            0x0700_0038,
            0x0010_0012,
            2,
            0x0010_000A,
            2,
            0x0000_4001,
            4.0f32.to_bits(),
        ]);
        // r2.y = 1.0 - vDomain.y
        body.extend_from_slice(&[
            0x0700_0000,
            0x0010_0022,
            2,
            0x0000_4001,
            1.0f32.to_bits(),
            vdom_y | neg_ext,
            neg_mod,
        ]);
        // r2.y = r2.y * vDomain.y
        body.extend_from_slice(&[0x0600_0038, 0x0010_0022, 2, 0x0010_015A, 2, vdom_y]);
        // r2.y = r2.y * 4.0
        body.extend_from_slice(&[
            0x0700_0038,
            0x0010_0022,
            2,
            0x0010_015A,
            2,
            0x0000_4001,
            4.0f32.to_bits(),
        ]);
        // r2.z = r2.x * r2.y (1.0 at center, 0.0 on all 4 edges!)
        body.extend_from_slice(&[0x0700_0038, 0x0010_0042, 2, 0x0010_000A, 2, 0x0010_015A, 2]);
        // o1 = (r2.z, u, v, 1.0)
        body.extend_from_slice(&[
            0x0500_0036,
            0x0010_2012,
            1,
            0x0010_02AA,
            2,
            0x0400_0036,
            0x0010_2022,
            1,
            vdom_x,
            0x0400_0036,
            0x0010_2042,
            1,
            vdom_y,
            0x0500_0036,
            0x0010_2082,
            1,
            0x0000_4001,
            1.0f32.to_bits(),
        ]);
    } else {
        // Barycentric triangle position:
        // o0 = vicp[0]*u + vicp[1]*v + vicp[2]*w
        body.extend_from_slice(&[0x0700_0038, 0x0010_00F2, 0, 0x0021_9E46, 0, 0, vdom_x]);
        body.extend_from_slice(&[
            0x0900_0032,
            0x0010_00F2,
            0,
            0x0021_9E46,
            1,
            0,
            vdom_y,
            0x0010_0E46,
            0,
        ]);
        body.extend_from_slice(&[
            0x0900_0032,
            0x0010_20F2,
            0,
            0x0021_9E46,
            2,
            0,
            vdom_z,
            0x0010_0E46,
            0,
        ]);
        // Non-linear bump: r2.x = 27.0 * u * v * w (1.0 at centroid, 0.0 on all edges!)
        body.extend_from_slice(&[0x0500_0038, 0x0010_0012, 2, vdom_x, vdom_y]);
        body.extend_from_slice(&[0x0600_0038, 0x0010_0012, 2, 0x0010_000A, 2, vdom_z]);
        body.extend_from_slice(&[
            0x0700_0038,
            0x0010_0012,
            2,
            0x0010_000A,
            2,
            0x0000_4001,
            27.0f32.to_bits(),
        ]);
        // o1 = (r2.x, u, v, 1.0)
        body.extend_from_slice(&[
            0x0500_0036,
            0x0010_2012,
            1,
            0x0010_000A,
            2,
            0x0400_0036,
            0x0010_2022,
            1,
            vdom_x,
            0x0400_0036,
            0x0010_2042,
            1,
            vdom_y,
            0x0500_0036,
            0x0010_2082,
            1,
            0x0000_4001,
            1.0f32.to_bits(),
        ]);
    }
    body.push(0x0100_003E); // ret

    let shex = pack_shex(0x0004_0050, &body);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

/// Builds a real SM5 `gs_5_0` DXBC container with `[instance(4)]`, `SV_GSInstanceID`, and
/// `RestartStrip` (`cut`), emitting 2 separate triangle strips (each 3 vertices) per instance
/// across 4 non-overlapping horizontal columns in NDC `[-1, 1] x [-1, 1]`.
/// Gap pixels between the two strips and between columns remain black clear color, proving
/// `RestartStrip` (`OpEndPrimitive`) cleanly terminated the first strip!
fn build_sm5_instanced_gs_dxbc() -> Vec<u8> {
    let isgn = encode_dxbc_signature_chunk(&[("SV_POSITION", 0, 1, 3, 0, 0xF)]);
    let osgn = encode_dxbc_signature_chunk(&[
        ("SV_POSITION", 0, 1, 3, 0, 0xF),
        ("COLOR", 0, 0, 3, 1, 0xF),
    ]);
    let mut body = vec![
        // dcl_inputprimitive point (1)
        0x0100_085D,
        // dcl_outputtopology trianglestrip (5)
        0x0100_285C,
        // dcl_maxout 6
        0x0200_005E,
        6,
        // dcl_gs_instance_count 4
        0x0200_00CE,
        4,
        // dcl_input vGSInstanceID
        0x0200_005F,
        0x0002_5001,
        // dcl_input_siv v[1][0].xyzw, position
        0x0500_0061,
        0x0020_10F2,
        1,
        0,
        1,
        // dcl_output_siv o0.xyzw, position
        0x0400_0067,
        0x0010_20F2,
        0,
        1,
        // dcl_output o1.xyzw (color)
        0x0300_0065,
        0x0010_20F2,
        1,
        // dcl_temps 2
        0x0200_0068,
        2,
        // utof r0.x, vGSInstanceID
        0x0400_0056,
        0x0010_0012,
        0,
        0x0002_5001,
        // r0.y = -0.95 + r0.x * 0.5  (left x of instance column: -0.95, -0.45, +0.05, +0.55)
        0x0900_0032,
        0x0010_0022,
        0,
        0x0010_000A,
        0,
        0x0000_4001,
        0.5f32.to_bits(),
        0x0000_4001,
        (-0.95f32).to_bits(),
        // r0.z = r0.y + 0.40  (right x of instance column: width 0.40, gap 0.10)
        0x0700_0000,
        0x0010_0042,
        0,
        0x0010_015A,
        0,
        0x0000_4001,
        0.40f32.to_bits(),
        // r0.w = (r0.x + 1.0) * 0.25 (distinct color brightness: 0.25, 0.50, 0.75, 1.0)
        0x0700_0000,
        0x0010_0082,
        0,
        0x0010_000A,
        0,
        0x0000_4001,
        1.0f32.to_bits(),
        0x0700_0038,
        0x0010_0082,
        0,
        0x0010_03FA,
        0,
        0x0000_4001,
        0.25f32.to_bits(),
    ];

    // Helper: emit vertex (x_reg, y_imm, col_vec)
    let emit_vert = |b: &mut Vec<u32>, x_comp_swz: u32, y_val: f32, col: [u32; 4]| {
        // mov o0.x, r0.<x_comp>
        b.extend_from_slice(&[0x0500_0036, 0x0010_2012, 0, x_comp_swz, 0]);
        // mov o0.y, imm(y_val)
        b.extend_from_slice(&[0x0500_0036, 0x0010_2022, 0, 0x0000_4001, y_val.to_bits()]);
        // mov o0.z, l(0.0); mov o0.w, l(1.0)
        b.extend_from_slice(&[0x0500_0036, 0x0010_2042, 0, 0x0000_4001, 0.0f32.to_bits()]);
        b.extend_from_slice(&[0x0500_0036, 0x0010_2082, 0, 0x0000_4001, 1.0f32.to_bits()]);
        // Set color components o1.xyzw (either r0.w or 0.0/1.0 immediate).
        for (ci, &c_kind) in col.iter().enumerate() {
            let mask = 1u32 << (4 + ci);
            if c_kind == 2 {
                // r0.wwww
                b.extend_from_slice(&[0x0500_0036, 0x0010_2002 | mask, 1, 0x0010_03FA, 0]);
            } else {
                let fv = if c_kind == 1 { 1.0f32 } else { 0.0f32 };
                b.extend_from_slice(&[
                    0x0500_0036,
                    0x0010_2002 | mask,
                    1,
                    0x0000_4001,
                    fv.to_bits(),
                ]);
            }
        }
        // emit (0x13)
        b.push(0x0100_0013);
    };

    let r0_yyyy = 0x0010_015Au32;
    let r0_zzzz = 0x0010_02AAu32;

    // Strip 0 (bottom band y in [-0.90, -0.30]): RED = (r0.w, 0, 0, 1)
    emit_vert(&mut body, r0_yyyy, -0.90, [2, 0, 0, 1]);
    emit_vert(&mut body, r0_zzzz, -0.90, [2, 0, 0, 1]);
    emit_vert(&mut body, r0_yyyy, -0.30, [2, 0, 0, 1]);
    // cut / RestartStrip (0x09)
    body.push(0x0100_0009);

    // Strip 1 (top band y in [0.30, 0.90]): GREEN+BLUE = (0, r0.w, 1, 1)
    emit_vert(&mut body, r0_yyyy, 0.30, [0, 2, 1, 1]);
    emit_vert(&mut body, r0_zzzz, 0.30, [0, 2, 1, 1]);
    emit_vert(&mut body, r0_yyyy, 0.90, [0, 2, 1, 1]);
    // cut / RestartStrip (0x09)
    body.push(0x0100_0009);
    // ret
    body.push(0x0100_003E);

    let shex = pack_shex(0x0002_0050, &body);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

#[test]
fn entry453_hardware_tessellation_and_instanced_gs_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("tess_gs") else {
        return;
    };
    assert!(
        env.supports_tessellation,
        "adapter must support tessellationShader for Test 3"
    );
    assert!(
        env.supports_geometry,
        "adapter must support geometryShader for Test 3"
    );

    // ---- Part A: Hardware Tessellation (hs_5_0 + ds_5_0) across 2 domains x 3 partitionings ----
    const TW: u32 = 64;
    const TH: u32 = 64;
    const T_PITCH: u32 = TW * 4;
    const T_BYTES: u64 = (T_PITCH * TH) as u64;

    let tess_vs_src = r#"
float4 main(float4 pos : POSITION) : POSITION {
    return pos;
}
"#;
    let tess_ps_src = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 info : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target0 {
    return float4(input.info.x, input.info.y, input.info.z, 1.0);
}
"#;
    let (tess_vs, _) = compile_hlsl_stage("e453_tess_vs", tess_vs_src, "main", "vs_5_0");
    let (tess_ps, _) = compile_hlsl_stage("e453_tess_ps", tess_ps_src, "main", "ps_5_0");

    // Control points: quad [0..4] (BL, BR, TL, TR) and tri [4..7].
    let cp_data: Vec<f32> = vec![
        // Quad corners
        -1.0, -1.0, 0.0, 1.0, // 0
        1.0, -1.0, 0.0, 1.0, // 1
        -1.0, 1.0, 0.0, 1.0, // 2
        1.0, 1.0, 0.0, 1.0, // 3
        // Triangle corners
        -1.0, -1.0, 0.0, 1.0, // 4
        1.0, -1.0, 0.0, 1.0, // 5
        0.0, 1.0, 0.0, 1.0, // 6
    ];
    let cp_bytes = pack_f32_bytes(&cp_data);

    let tess_cases: [(&str, bool, u32, f32); 6] = [
        ("tri_integer", false, 1, 3.5),
        ("tri_frac_odd", false, 3, 3.5),
        ("tri_frac_even", false, 4, 3.5),
        ("quad_integer", true, 1, 3.5),
        ("quad_frac_odd", true, 3, 3.5),
        ("quad_frac_even", true, 4, 3.5),
    ];

    let mut tess_centers = Vec::new();
    for (idx, &(label, is_quad, part_raw, tf)) in tess_cases.iter().enumerate() {
        let hs_dxbc = build_sm5_hs_dxbc(is_quad, part_raw, tf);
        let ds_dxbc = build_sm5_ds_dxbc(is_quad, part_raw);
        let hs_spv = compile_dxbc_stage(&format!("e453_hs_{label}"), &hs_dxbc);
        let ds_spv = compile_dxbc_stage(&format!("e453_ds_{label}"), &ds_dxbc);

        let pso_id = 453_400 + idx as u64;
        let mut pso = base_gfx_pso(
            pso_id,
            tess_vs.clone(),
            tess_ps.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        pso.vs_inputs = vec![("POSITION".to_owned(), 0, 0)];
        pso.input_elements = vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }];
        let cp_count = if is_quad { 4 } else { 3 };
        let topo = if is_quad {
            D3D_TOPOLOGY_4_CONTROL_POINT_PATCHLIST
        } else {
            D3D_TOPOLOGY_3_CONTROL_POINT_PATCHLIST
        };
        let first_vert = if is_quad { 0 } else { 4 };
        env.exec
            .set_graphics_pso_tessellation(pso_id, hs_spv, ds_spv, cp_count);

        let resources = [
            tex_2d(453_410 + idx as u64, TW, TH, DXGI_FORMAT_R8G8B8A8_UNORM),
            buf_res(453_420, cp_bytes.len() as u64, true, false),
            buf_res(453_430 + idx as u64, T_BYTES, false, true),
        ];
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: 453_410 + idx as u64,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(453_410 + idx as u64, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, TW as f32, TH as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, TW as i32, TH as i32]]),
            D3d12ExecCommand::SetTopology(topo),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(453_420, 0, 16)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: Vec::new(),
                vertex_count: cp_count,
                instance_count: 1,
                first_vertex: first_vert,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 453_430 + idx as u64,
                dst_offset: 0,
                row_pitch: T_PITCH,
                width: TW,
                height: TH,
                src_tex_id: 453_410 + idx as u64,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let res = env
            .exec
            .execute_batch(
                &resources,
                &[(453_420, cp_bytes.as_slice())],
                &[(453_430 + idx as u64, T_BYTES as usize)],
                &[pso],
                &[],
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("tessellation case {label} failed: {e}"));
        let fb = find_readback(&res.readback_buffers, 453_430 + idx as u64);
        let cy = TH / 2;
        let cx = TW / 2;
        let px_at = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * TW + x) * 4) as usize;
            [fb[i], fb[i + 1], fb[i + 2], fb[i + 3]]
        };
        let center = px_at(cx, cy);
        // Also check a corner/edge pixel has near-zero bump R channel.
        let corner = if is_quad {
            px_at(1, 1)
        } else {
            px_at(1, TH - 2)
        };
        assert_eq!(
            center[3], 255,
            "tess {label}: center pixel not rasterized: {center:?}"
        );
        assert!(
            center[0] >= 120,
            "tess {label}: interior bump R too low (subdivision did not run?): center={center:?}"
        );
        assert!(
            corner[0] <= 40,
            "tess {label}: corner bump R unexpectedly high: corner={corner:?}"
        );
        tess_centers.push((label, center));
    }

    // ---- Part B: Instanced Geometry Shader (gs_5_0, [instance(4)], SV_GSInstanceID, cut) ----
    const GW: u32 = 64;
    const GH: u32 = 32;
    const G_PITCH: u32 = GW * 4;
    const G_BYTES: u64 = (G_PITCH * GH) as u64;

    let gs_vs_src = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    return float4(0.0, 0.0, 0.0, 1.0);
}
"#;
    let gs_ps_src = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;
    let (gs_vs, _) = compile_hlsl_stage("e453_gs_vs", gs_vs_src, "main", "vs_5_0");
    let (gs_ps, _) = compile_hlsl_stage("e453_gs_ps", gs_ps_src, "main", "ps_5_0");
    let gs_spv = compile_dxbc_stage("e453_inst_gs", &build_sm5_instanced_gs_dxbc());

    let mut gs_pso = base_gfx_pso(453_450, gs_vs, gs_ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    gs_pso.gs_spirv = Some(gs_spv);

    let gs_resources = [
        tex_2d(453_451, GW, GH, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_res(453_452, G_BYTES, false, true),
    ];
    let gs_cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 453_451,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(453_451, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, GW as f32, GH as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, GW as i32, GH as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_POINTLIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 453_450,
            bindings: Vec::new(),
            vertex_count: 1,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 453_452,
            dst_offset: 0,
            row_pitch: G_PITCH,
            width: GW,
            height: GH,
            src_tex_id: 453_451,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let gs_res = env
        .exec
        .execute_batch(
            &gs_resources,
            &[],
            &[(453_452, G_BYTES as usize)],
            &[gs_pso],
            &[],
            &gs_cmds,
            None,
        )
        .expect("instanced GS batch failed");
    let gb = find_readback(&gs_res.readback_buffers, 453_452);
    let gpx = |x: u32, y: u32| -> [u8; 4] {
        let i = ((y * GW + x) * 4) as usize;
        [gb[i], gb[i + 1], gb[i + 2], gb[i + 3]]
    };

    // Note: check both Y orientations (standard Y-up or flipped) since lower triangle is pure
    // red (R=step, G=0, B=0) and upper triangle is cyan/green (R=0, G=step, B=255).
    let y_lo = 26u32;
    let y_hi = 5u32;
    let flipped_y = gpx(4, y_lo)[2] == 255;
    let (red_y, gb_y) = if flipped_y {
        (y_hi, y_lo)
    } else {
        (y_lo, y_hi)
    };

    for inst in 0..4u32 {
        // Instance x range in NDC: [-0.95 + 0.5*i, -0.55 + 0.5*i].
        // Pick pixel inside the lower-left hypotenuse area of each emitted right triangle.
        let x_left_ndc = -0.95 + 0.5 * (inst as f32) + 0.08;
        let sx = (((x_left_ndc + 1.0) * 0.5) * (GW as f32)).round() as u32;
        let exp_step = (((inst + 1) as f32) * 0.25 * 255.0).round() as u8;
        assert_rgba8_close(
            &format!("gs_inst{inst}_strip0"),
            gpx(sx, red_y),
            [exp_step, 0, 0, 255],
            2,
        );
        assert_rgba8_close(
            &format!("gs_inst{inst}_strip1"),
            gpx(sx, gb_y),
            [0, exp_step, 255, 255],
            2,
        );
        // Middle row between the two strips must remain clear black (RestartStrip / cut worked!).
        assert_eq!(
            gpx(sx, GH / 2),
            [0, 0, 0, 255],
            "gs_inst{inst} gap row was filled (RestartStrip failed!)"
        );
    }
    eprintln!(
        "[entry453::tess_gs] PASS: tess={tess_centers:?} gs_instances=4 restart_strip=ok flipped_y={flipped_y}"
    );
}

// ============================================================================
// Test 4: 64-Frame Multi-Pass Async 3-Queue Timeline Stress & Zero-Leak Check
// ============================================================================

#[test]
fn entry453_64frame_async_timeline_stress_zero_leak_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("timeline64") else {
        return;
    };

    const TOTAL_FRAMES: u64 = 64;
    const WARMUP_FRAMES: u64 = 8;
    const RING_SLOTS: usize = 4;
    const FENCE_ID: u64 = 453_900;
    const TW: u32 = 8;
    const TH: u32 = 8;
    const PITCH: u32 = TW * 4;
    const RT_BYTES: u64 = (PITCH * TH) as u64;

    let cs_src = r#"
cbuffer FrameCb : register(b0) {
    uint4 params; // x = frame_index
};
StructuredBuffer<uint> in_buf : register(t0);
RWStructuredBuffer<uint> out_buf : register(u0);

[numthreads(4, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    uint v = in_buf[i];
    out_buf[i] = ((v ^ (params.x * 7u)) + (i + 1u) * 19u) & 0xFFu;
}
"#;
    let ps_src = r#"
StructuredBuffer<uint> transformed : register(t0);
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(
        float(transformed[0]) / 255.0,
        float(transformed[1]) / 255.0,
        float(transformed[2]) / 255.0,
        float(transformed[3]) / 255.0
    );
}
"#;

    let (cs_spv, cs_bindings) = compile_hlsl_stage("e453_t64_cs", cs_src, "main", "cs_5_0");
    let (vs_spv, _) = compile_hlsl_stage("e453_t64_vs", FULLSCREEN_TRI_VS, "main", "vs_5_0");
    let (mut ps_spv, ps_bindings_raw) = compile_hlsl_stage("e453_t64_ps", ps_src, "main", "ps_5_0");
    const PS_SHIFT: u32 = 100;
    al_shader::shift_spirv_bindings(&mut ps_spv, PS_SHIFT);
    let mut ps_bindings = convert_bindings(&ps_bindings_raw);
    for b in &mut ps_bindings {
        b.spirv_binding = b.spirv_binding.saturating_add(PS_SHIFT);
    }

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 453_600,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_bindings),
    };
    let mut gfx_pso = base_gfx_pso(453_601, vs_spv, ps_spv, DXGI_FORMAT_R8G8B8A8_UNORM);
    gfx_pso.bindings = ps_bindings.clone();

    let cs_cb_slot = cs_bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::ConstantBuffer)
        .expect("cs cbv")
        .spirv_binding;
    let cs_srv_slot = cs_bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::StructuredSrv)
        .expect("cs srv")
        .spirv_binding;
    let cs_uav_slot = cs_bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::StructuredUav)
        .expect("cs uav")
        .spirv_binding;
    let ps_srv_slot = ps_bindings
        .iter()
        .find(|b| b.kind == 2)
        .expect("ps srv")
        .spirv_binding;

    // Allocate a 4-slot ring of upload/device/uav/rt/readback resources reused across 64 frames.
    let mut slot_resources = Vec::new();
    for s in 0..RING_SLOTS {
        let base = 453_700 + (s as u64) * 10;
        slot_resources.push([
            buf_res(base, 16, true, false),      // 0: upload input
            buf_res(base + 1, 16, false, false), // 1: GPU input copy dst
            buf_res(base + 2, 16, false, false), // 2: GPU compute output
            tex_2d(base + 3, TW, TH, DXGI_FORMAT_R8G8B8A8_UNORM), // 3: RT
            buf_res(base + 4, RT_BYTES, false, true), // 4: readback
        ]);
    }

    env.exec
        .create_fence(FENCE_ID, 0)
        .expect("create timeline fence");

    let mut warmup_stats = None;
    let mut prev_seq = [0u64; 3];

    for f in 0..TOTAL_FRAMES {
        let slot = (f as usize) % RING_SLOTS;
        let base = 453_700 + (slot as u64) * 10;
        let f_val = f * 3;
        let f_u32 = f as u32;

        let in_words: [u32; 4] = [
            (f_u32.wrapping_mul(13).wrapping_add(7)) & 0xFF,
            (f_u32.wrapping_mul(29).wrapping_add(41)) & 0xFF,
            (f_u32.wrapping_mul(53).wrapping_add(97)) & 0xFF,
            (f_u32.wrapping_mul(71).wrapping_add(163)) & 0xFF,
        ];
        let expected_rgba: [u8; 4] = [
            (((in_words[0] ^ (f_u32 * 7)) + 19) & 0xFF) as u8,
            (((in_words[1] ^ (f_u32 * 7)) + 38) & 0xFF) as u8,
            (((in_words[2] ^ (f_u32 * 7)) + 57) & 0xFF) as u8,
            (((in_words[3] ^ (f_u32 * 7)) + 76) & 0xFF) as u8,
        ];
        let mut in_bytes = Vec::with_capacity(16);
        for &w in &in_words {
            in_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let wait_prev = if f >= RING_SLOTS as u64 {
            vec![(FENCE_ID, (f - RING_SLOTS as u64 + 1) * 3)]
        } else {
            Vec::new()
        };

        // Queue 1: Copy (upload staging -> GPU input buffer), signal f_val + 1
        env.exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Copy,
                &slot_resources[slot],
                &[(base, in_bytes.as_slice())],
                &[],
                &[],
                &[],
                &[D3d12ExecCommand::CopyBufferRegion {
                    dst_id: base + 1,
                    dst_offset: 0,
                    src_id: base,
                    src_offset: 0,
                    num_bytes: 16,
                }],
                &wait_prev,
                &[(FENCE_ID, f_val + 1)],
                false,
                None,
            )
            .unwrap_or_else(|e| panic!("frame {f} Copy failed: {e}"));

        // Queue 2: Compute (wait f_val + 1, inline constant frame_index, signal f_val + 2)
        env.exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Compute,
                &slot_resources[slot],
                &[],
                &[],
                &[],
                std::slice::from_ref(&cs_pso),
                &[D3d12ExecCommand::Dispatch {
                    pso_id: cs_pso.id,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: cs_cb_slot,
                            kind: 0,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::InlineConstants {
                                words: vec![f_u32, 0, 0, 0],
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: cs_srv_slot,
                            kind: 2,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: base + 1,
                                offset: 0,
                                size: 16,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: cs_uav_slot,
                            kind: 4,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: base + 2,
                                offset: 0,
                                size: 16,
                            },
                        },
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                }],
                &[(FENCE_ID, f_val + 1)],
                &[(FENCE_ID, f_val + 2)],
                false,
                None,
            )
            .unwrap_or_else(|e| panic!("frame {f} Compute failed: {e}"));

        // Queue 3: Direct (wait f_val + 2, draw -> copy to readback, signal f_val + 3, sync_wait)
        let direct_res = env
            .exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Direct,
                &slot_resources[slot],
                &[],
                &[(base + 4, RT_BYTES as usize)],
                std::slice::from_ref(&gfx_pso),
                &[],
                &[
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![D3d12ExecRenderTarget::mip(base + 3, 0)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[
                        0.0, 0.0, TW as f32, TH as f32, 0.0, 1.0,
                    ]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, TW as i32, TH as i32]]),
                    D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: gfx_pso.id,
                        bindings: vec![D3d12ExecBoundSlot {
                            spirv_binding: ps_srv_slot,
                            kind: 2,
                            stages: SHADER_STAGE_FRAGMENT_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: base + 2,
                                offset: 0,
                                size: 16,
                            },
                        }],
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: base + 4,
                        dst_offset: 0,
                        row_pitch: PITCH,
                        width: TW,
                        height: TH,
                        src_tex_id: base + 3,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ],
                &[(FENCE_ID, f_val + 2)],
                &[(FENCE_ID, f_val + 3)],
                true,
                None,
            )
            .unwrap_or_else(|e| panic!("frame {f} Direct failed: {e}"));

        let fb = find_readback(&direct_res.readback_buffers, base + 4);
        // Every single pixel in the 8x8 frame must be bit-exact.
        for p in 0..(TW * TH) as usize {
            let got = [fb[p * 4], fb[p * 4 + 1], fb[p * 4 + 2], fb[p * 4 + 3]];
            assert_eq!(
                got, expected_rgba,
                "frame {f} pixel {p} not bit-exact: got={got:?} expected={expected_rgba:?}"
            );
        }

        let stats = env.exec.ring_retirement_stats();
        for q in 0..3 {
            assert!(
                stats.exec_tracker_seqs[q] >= prev_seq[q],
                "frame {f} queue {q} tracker seq went backwards: {:?} -> {:?}",
                prev_seq,
                stats.exec_tracker_seqs
            );
        }
        prev_seq = stats.exec_tracker_seqs;

        if f + 1 == WARMUP_FRAMES {
            warmup_stats = Some(stats);
        }
    }

    let warm = warmup_stats.expect("warmup snapshot");
    let final_stats = env.exec.ring_retirement_stats();
    assert_eq!(
        final_stats.pending_submits, 0,
        "pending_submits leaked: {final_stats:?}"
    );
    assert_eq!(
        final_stats.deferred_shared_submits, 0,
        "deferred_shared_submits leaked: {final_stats:?}"
    );
    assert_eq!(
        final_stats.pending_res_destroys, 0,
        "pending_res_destroys leaked: {final_stats:?}"
    );
    assert_eq!(
        final_stats.pending_slab_retires, 0,
        "pending_slab_retires leaked: {final_stats:?}"
    );
    assert_eq!(
        final_stats.inline_ubo_active_chunks, 0,
        "inline_ubo_active_chunks leaked: {final_stats:?}"
    );
    assert!(
        final_stats.inline_ubo_free_chunks <= warm.inline_ubo_free_chunks + 1,
        "inline_ubo_free_chunks grew after warmup: warm={warm:?} final={final_stats:?}"
    );
    assert!(
        final_stats.inline_ubo_bufs <= warm.inline_ubo_bufs,
        "inline_ubo_bufs leaked after warmup: warm={warm:?} final={final_stats:?}"
    );
    assert!(
        final_stats.active_slab_count <= warm.active_slab_count,
        "active_slab_count grew after warmup: warm={warm:?} final={final_stats:?}"
    );
    assert!(
        final_stats.resident_slab_bytes <= warm.resident_slab_bytes,
        "resident_slab_bytes grew after warmup: warm={warm:?} final={final_stats:?}"
    );

    env.exec.destroy_fence(FENCE_ID);

    eprintln!(
        "[entry453::timeline64] PASS: 64/64 bit-exact frames warm_slabs={} final_slabs={} warm_slab_bytes={} final_slab_bytes={} ubo_free={}/{} seqs={:?}",
        warm.active_slab_count,
        final_stats.active_slab_count,
        warm.resident_slab_bytes,
        final_stats.resident_slab_bytes,
        final_stats.inline_ubo_free_chunks,
        warm.inline_ubo_free_chunks,
        final_stats.exec_tracker_seqs,
    );
}
