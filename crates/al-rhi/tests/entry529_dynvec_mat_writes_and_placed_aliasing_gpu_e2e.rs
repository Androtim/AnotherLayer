//! Entry #529: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. Entry #525's dynamic vector/matrix write fix in real `cs_6_6` and `ps_6_6` HLSL shaders
//!    (`v[idx] = val;`, `v[idx] += delta;`, `m[r] = row;`, `m[r][c] = val;`, `m[r].yz += ...;`),
//!    negative/positive `switch` statements, and multi-parameter helper functions, verified
//!    against a CPU reference within `1e-4` across every lane/pixel with zero leaks on teardown.
//! 2. Explicit Vulkan/D3D12 `Heap` placed-resource aliasing across 8 cycles (Phase A: placed
//!    `64x64 RGBA8_UNORM` render target + placed structured buffer + depth buffer; explicit
//!    aliasing barriers; Phase B: aliased `128x32 RGBA8_UNORM` render target + aliased structured
//!    buffer at offset 0 + aliased depth buffer), rendering 16 distinct draw calls per phase with
//!    per-draw inline root-constant and CBV updates plus depth testing, verifying exact colors
//!    and buffer markers before every overwrite, zero VRAM growth on RTX 4060 Ti, clean heap
//!    teardown with zero UAF/double-free, and zero leaked bytes/slabs/destroys.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecHeapSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::GraphicsDevice;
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
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_ALL_GFX: u32 = SHADER_STAGE_VERTEX_BIT | SHADER_STAGE_FRAGMENT_BIT;

const LANE_COUNT: usize = 16;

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

const ENTRY529_CORE_HLSL: &str = r#"
float helper_mix(float a, float b, float c, int sign_flag) {
    float s = (sign_flag < 0) ? -1.0 : 1.0;
    return a * 0.5 + b * s + c * 0.25;
}

float4 helper_eval_lane(uint lane, float4 ga, float4 gb, uint idx_base, uint row_base, uint col_base, int sw_base) {
    uint idx0 = (idx_base + lane) & 3u;
    uint idx1 = (idx_base + lane + 1u) & 3u;
    uint r0 = (row_base + lane) % 3u;
    uint r1 = (row_base + lane + 1u) % 3u;
    uint r2 = (row_base + lane + 2u) % 3u;
    uint c0 = (col_base + lane) & 3u;
    int sw = (int)(lane % 5u) - 2 + sw_base;

    float4 v = ga + float4((float)lane * 0.125, -0.5, 0.75, -0.25);
    float orig_v = v[idx0];
    float write_val = helper_mix(orig_v, gb[idx1], (float)lane * 0.1, sw);
    // Direct dynamic vector assignment and compound assignment (Entry #525 fix).
    v[idx0] = write_val;
    float delta = (float)((lane & 3u) + 1u) * 0.25;
    v[idx1] += delta;

    float3x4 m = float3x4(
        ga + float4(1.0, 2.0, 3.0, 4.0),
        gb + float4(-2.0, 0.5, 1.5, -1.0),
        float4((float)lane * 0.2, 1.25, -0.75, 2.5)
    );
    // Direct dynamic matrix row write, doubly dynamic element write, and row swizzle write.
    float4 new_row = v + gb * 0.5;
    m[r0] = new_row;
    m[r1][c0] = helper_mix(m[r1][c0], v[c0], (float)r1, -sw);
    m[r2].yz += float2(0.375 + (float)r2 * 0.125, -0.625 - (float)c0 * 0.0625);

    float sw_val = 0.0;
    switch (sw) {
        case -2:
            sw_val = m[0].x - m[1].w;
            break;
        case -1:
            sw_val = m[1].y + m[2].z;
            break;
        case 0:
            sw_val = m[2].x * 2.0 + v.w;
            break;
        case 1:
            sw_val = v.x - v.y + m[0].z;
            break;
        default:
            sw_val = m[0].w + m[1].x + m[2].y;
            break;
    }

    float vec_hash = dot(v, float4(1.0, 3.0, 7.0, 13.0));
    float mat_hash = dot(m[0], float4(1.0, 2.0, 3.0, 5.0))
        + dot(m[1], float4(7.0, 11.0, 13.0, 17.0))
        + dot(m[2], float4(19.0, 23.0, 29.0, 31.0));
    return float4(vec_hash, mat_hash, sw_val, m[r1][c0]);
}
"#;

const ALIAS_VS_HLSL: &str = r#"
cbuffer RootParams : register(b0) {
    uint4 gRoot;
};
struct VsOut {
    float4 pos : SV_Position;
};
VsOut VSMain(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    float z = asfloat(gRoot.w);
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), z, 1.0);
    return o;
}
"#;

const ALIAS_PS_HLSL: &str = r#"
cbuffer RootParams : register(b0) {
    uint4 gRoot;
};
cbuffer DrawCbv : register(b1) {
    uint4 gCbv;
};
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint r = (gRoot.x ^ gCbv.x) & 0xFFu;
    uint g = (gRoot.y + gCbv.y) & 0xFFu;
    uint b = (gRoot.z * 13u + gCbv.z * 29u + gCbv.w * 7u) & 0xFFu;
    return float4((float)r / 255.0, (float)g / 255.0, (float)b / 255.0, 1.0);
}
"#;

const ALIAS_MARKER_CS_HLSL: &str = r#"
cbuffer MarkerParams : register(b0) {
    uint gCycle;
    uint gPhase;
    uint gSeed;
    uint gPad;
};
RWStructuredBuffer<uint4> gOut : register(u0);
[numthreads(16, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    uint tag = gCycle * 257u + gPhase * 31u + i * 17u + gSeed;
    gOut[i] = uint4(gCycle, gPhase, i, tag);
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry529")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry529_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf, String, bool)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry529 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let adapter_name = info.device_name.clone();
    let is_software = adapter_name.to_ascii_lowercase().contains("llvmpipe");
    eprintln!(
        "[entry529] {label}: adapter=`{adapter_name}` vendor=0x{:04x} device=0x{:04x} software={is_software}",
        info.vendor_id, info.device_id
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir, adapter_name, is_software))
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

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn has_spirv_op(words: &[u32], op: u16) -> bool {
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

fn align_up(value: u64, alignment: u64) -> u64 {
    let a = alignment.max(1);
    value.div_ceil(a) * a
}

fn make_buffer_spec(
    id: u64,
    size_bytes: u64,
    is_upload: bool,
    is_readback: bool,
    placed_heap: Option<(u64, u64)>,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes,
            is_upload,
            is_readback,
        },
        placed_heap,
    }
}

fn make_tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
    placed_heap: Option<(u64, u64)>,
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
        placed_heap,
    }
}

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rt_format: u32,
    depth: Option<(u32, bool, u32)>,
) -> D3d12ExecGraphicsPsoSpec {
    let (dsv_format, depth_enable, depth_write, depth_func) = match depth {
        Some((fmt, write, func)) => (fmt, true, write, func),
        None => (0, false, false, D3D12_CMP_ALWAYS),
    };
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
        depth_enable,
        depth_write,
        depth_func,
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
        rtv_formats: [rt_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn helper_mix_cpu(a: f32, b: f32, c: f32, sign_flag: i32) -> f32 {
    let s = if sign_flag < 0 { -1.0 } else { 1.0 };
    a * 0.5 + b * s + c * 0.25
}

fn eval_entry529_cpu_ref(
    lane: u32,
    ga: [f32; 4],
    gb: [f32; 4],
    idx_base: u32,
    row_base: u32,
    col_base: u32,
    sw_base: i32,
) -> [f32; 4] {
    let idx0 = ((idx_base + lane) & 3) as usize;
    let idx1 = ((idx_base + lane + 1) & 3) as usize;
    let r0 = ((row_base + lane) % 3) as usize;
    let r1 = ((row_base + lane + 1) % 3) as usize;
    let r2 = ((row_base + lane + 2) % 3) as usize;
    let c0 = ((col_base + lane) & 3) as usize;
    let sw = (lane % 5) as i32 - 2 + sw_base;

    let mut v = [
        ga[0] + (lane as f32) * 0.125,
        ga[1] - 0.5,
        ga[2] + 0.75,
        ga[3] - 0.25,
    ];
    let orig_v = v[idx0];
    let write_val = helper_mix_cpu(orig_v, gb[idx1], (lane as f32) * 0.1, sw);
    v[idx0] = write_val;
    let delta = (((lane & 3) + 1) as f32) * 0.25;
    v[idx1] += delta;

    let mut m: [[f32; 4]; 3] = [
        [ga[0] + 1.0, ga[1] + 2.0, ga[2] + 3.0, ga[3] + 4.0],
        [gb[0] - 2.0, gb[1] + 0.5, gb[2] + 1.5, gb[3] - 1.0],
        [(lane as f32) * 0.2, 1.25, -0.75, 2.5],
    ];
    m[r0] = [
        v[0] + gb[0] * 0.5,
        v[1] + gb[1] * 0.5,
        v[2] + gb[2] * 0.5,
        v[3] + gb[3] * 0.5,
    ];
    m[r1][c0] = helper_mix_cpu(m[r1][c0], v[c0], r1 as f32, -sw);
    m[r2][1] += 0.375 + (r2 as f32) * 0.125;
    m[r2][2] += -0.625 - (c0 as f32) * 0.0625;

    let sw_val = match sw {
        -2 => m[0][0] - m[1][3],
        -1 => m[1][1] + m[2][2],
        0 => m[2][0] * 2.0 + v[3],
        1 => v[0] - v[1] + m[0][2],
        _ => m[0][3] + m[1][0] + m[2][1],
    };

    let vec_hash = dot4(v, [1.0, 3.0, 7.0, 13.0]);
    let mat_hash = dot4(m[0], [1.0, 2.0, 3.0, 5.0])
        + dot4(m[1], [7.0, 11.0, 13.0, 17.0])
        + dot4(m[2], [19.0, 23.0, 29.0, 31.0]);
    [vec_hash, mat_hash, sw_val, m[r1][c0]]
}

fn assert_vec4_close(label: &str, got: [f32; 4], exp: [f32; 4], tol: f32) {
    for c in 0..4 {
        let diff = (got[c] - exp[c]).abs();
        assert!(
            diff <= tol && got[c].is_finite(),
            "{label} lane {c}: got={} exp={} diff={} (tol={tol})",
            got[c],
            exp[c],
            diff
        );
    }
}

fn build_entry529_cb(
    ga: [f32; 4],
    gb: [f32; 4],
    idx_base: u32,
    row_base: u32,
    col_base: u32,
    sw_base: i32,
) -> [u8; 256] {
    let mut out = [0u8; 256];
    for (i, &f) in ga.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    for (i, &f) in gb.iter().enumerate() {
        out[16 + i * 4..16 + i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    out[32..36].copy_from_slice(&idx_base.to_le_bytes());
    out[36..40].copy_from_slice(&row_base.to_le_bytes());
    out[40..44].copy_from_slice(&col_base.to_le_bytes());
    out[44..48].copy_from_slice(&sw_base.to_le_bytes());
    out
}

fn pack_u32x4_cb(words: [u32; 4]) -> [u8; 256] {
    let mut out = [0u8; 256];
    for (i, &w) in words.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn assert_clean_teardown(exec: &D3d12VkExecutor, label: &str) {
    assert_eq!(
        exec.tracked_allocated_bytes(),
        0,
        "{label}: tracked_allocated_bytes must be 0"
    );
    let ring = exec.ring_retirement_stats();
    assert_eq!(
        ring.active_slab_count, 0,
        "{label}: active_slab_count must be 0"
    );
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident_slab_bytes must be 0"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending_res_destroys must be 0"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending_slab_retires must be 0"
    );
}

#[test]
fn entry529_cs66_ps66_dynvec_mat_writes_switch_func_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir, adapter, _is_sw)) = open_executor("dynvec_mat_switch_func")
    else {
        return;
    };

    let cs_hlsl = format!(
        r#"
cbuffer Params : register(b0) {{
    float4 gA;
    float4 gB;
    uint gIdxBase;
    uint gRowBase;
    uint gColBase;
    int gSwBase;
}};
RWStructuredBuffer<float4> gOut : register(u0);
{ENTRY529_CORE_HLSL}
[numthreads(16, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {{
    uint lane = dtid.x;
    gOut[lane] = helper_eval_lane(lane, gA, gB, gIdxBase, gRowBase, gColBase, gSwBase);
}}
"#
    );
    let ps_hlsl = format!(
        r#"
cbuffer Params : register(b0) {{
    float4 gA;
    float4 gB;
    uint gIdxBase;
    uint gRowBase;
    uint gColBase;
    int gSwBase;
}};
{ENTRY529_CORE_HLSL}
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {{
    uint lane = ((uint)pos.y) * 4u + (uint)pos.x;
    return helper_eval_lane(lane, gA, gB, gIdxBase, gRowBase, gColBase, gSwBase);
}}
"#
    );

    let (cs_spv, cs_bindings) =
        compile_hlsl_opt("entry529_cs.hlsl", &cs_hlsl, "CSMain", "cs_6_6", 0);
    let (vs_spv, _) = compile_hlsl_opt("entry529_vs.hlsl", FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "entry529_ps.hlsl",
        &ps_hlsl,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    // Ensure the compiled shaders genuinely exercise OpSelect (169) and OpSwitch (251) or structured merges.
    eprintln!(
        "[entry529] {adapter} cs_6_6 opcodes: select={} switch={} sel_merge={} fn_call={}",
        has_spirv_op(&cs_spv, 169),
        has_spirv_op(&cs_spv, 251),
        has_spirv_op(&cs_spv, 247),
        has_spirv_op(&cs_spv, 57),
    );
    eprintln!(
        "[entry529] {adapter} ps_6_6 opcodes: select={} switch={} sel_merge={} fn_call={}",
        has_spirv_op(&ps_spv, 169),
        has_spirv_op(&ps_spv, 251),
        has_spirv_op(&ps_spv, 247),
        has_spirv_op(&ps_spv, 57),
    );
    assert!(
        has_spirv_op(&cs_spv, 169),
        "cs_6_6 must contain OpSelect from dynamic vec/mat writes"
    );
    assert!(
        has_spirv_op(&ps_spv, 169),
        "ps_6_6 must contain OpSelect from dynamic vec/mat writes"
    );

    let cs_cb_bind = find_binding(&cs_bindings, 0, 0);
    let cs_uav_bind = find_binding(&cs_bindings, 4, 0);
    let ps_cb_bind = find_binding(&ps_bindings, 0, 0);

    let ga = [-0.75f32, 1.35, -0.4, 2.25];
    let gb = [0.6f32, -1.2, 0.85, 1.5];
    let idx_base = 1u32;
    let row_base = 2u32;
    let col_base = 3u32;
    let sw_base = 0i32;
    let cb_bytes = build_entry529_cb(ga, gb, idx_base, row_base, col_base, sw_base);

    let buf_bytes = (LANE_COUNT * 16) as u64;
    let rt_w = 4u32;
    let rt_h = 4u32;
    let row_pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    let ps_rb_bytes = (row_pitch * rt_h) as usize;

    let resources = vec![
        make_buffer_spec(52901, 256, true, false, None),
        make_buffer_spec(52902, buf_bytes, false, false, None),
        make_buffer_spec(52903, buf_bytes, false, true, None),
        make_tex2d_spec(
            52904,
            rt_w,
            rt_h,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
            None,
        ),
        make_buffer_spec(52905, ps_rb_bytes as u64, false, true, None),
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 52910,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };
    let gfx_pso = make_gfx_pso(
        52911,
        vs_spv,
        ps_spv,
        ps_bindings,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        None,
    );

    let cs_cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 52910,
            x: 1,
            y: 1,
            z: 1,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_cb_bind,
                    kind: 0,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: 52901,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_uav_bind,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 52902,
                        offset: 0,
                        size: buf_bytes,
                    },
                },
            ],
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 52903,
            dst_offset: 0,
            src_id: 52902,
            src_offset: 0,
            num_bytes: buf_bytes,
        },
    ];

    let cs_out = exec
        .execute_batch(
            &resources,
            &[(52901, &cb_bytes)],
            &[(52903, buf_bytes as usize)],
            &[],
            &[cs_pso],
            &cs_cmds,
            None,
        )
        .expect("cs_6_6 execute_batch");
    assert_eq!(cs_out.compute_dispatches, 1);
    let cs_rb = &cs_out.readback_buffers[0].1;

    for lane in 0..LANE_COUNT {
        let off = lane * 16;
        let got = [
            f32::from_le_bytes(cs_rb[off..off + 4].try_into().unwrap()),
            f32::from_le_bytes(cs_rb[off + 4..off + 8].try_into().unwrap()),
            f32::from_le_bytes(cs_rb[off + 8..off + 12].try_into().unwrap()),
            f32::from_le_bytes(cs_rb[off + 12..off + 16].try_into().unwrap()),
        ];
        let exp = eval_entry529_cpu_ref(lane as u32, ga, gb, idx_base, row_base, col_base, sw_base);
        assert_vec4_close(&format!("cs_6_6_lane_{lane}"), got, exp, 1e-4);
    }

    let ps_cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 52904,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(52904, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, rt_w as f32, rt_h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, rt_w as i32, rt_h as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 52911,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: ps_cb_bind,
                kind: 0,
                stages: SHADER_STAGE_ALL_GFX,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: 52901,
                    offset: 0,
                    size: 256,
                },
            }],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 52905,
            dst_offset: 0,
            row_pitch,
            width: rt_w,
            height: rt_h,
            src_tex_id: 52904,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let ps_out = exec
        .execute_batch(
            &resources,
            &[(52901, &cb_bytes)],
            &[(52905, ps_rb_bytes)],
            &[gfx_pso],
            &[],
            &ps_cmds,
            None,
        )
        .expect("ps_6_6 execute_batch");
    assert_eq!(ps_out.draw_calls, 1);
    let ps_rb = &ps_out.readback_buffers[0].1;

    for lane in 0..LANE_COUNT {
        let x = lane % (rt_w as usize);
        let y = lane / (rt_w as usize);
        let off = y * (row_pitch as usize) + x * 16;
        let got = [
            f32::from_le_bytes(ps_rb[off..off + 4].try_into().unwrap()),
            f32::from_le_bytes(ps_rb[off + 4..off + 8].try_into().unwrap()),
            f32::from_le_bytes(ps_rb[off + 8..off + 12].try_into().unwrap()),
            f32::from_le_bytes(ps_rb[off + 12..off + 16].try_into().unwrap()),
        ];
        let exp = eval_entry529_cpu_ref(lane as u32, ga, gb, idx_base, row_base, col_base, sw_base);
        assert_vec4_close(&format!("ps_6_6_lane_{lane}"), got, exp, 1e-4);
    }

    let all_ids = [52901u64, 52902, 52903, 52904, 52905];
    for rid in all_ids {
        exec.destroy_resource(rid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();
    let _ = exec.evict_resources(&all_ids);
    assert_clean_teardown(&exec, "entry529_dynvec_mat");

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!("[entry529] PASS dynvec/mat/switch/func on {adapter} (16/16 CS + 16/16 PS)");
}

#[test]
fn entry529_placed_heap_aliasing_and_16draw_root_const_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir, adapter, is_software)) = open_executor("placed_aliasing_16draw")
    else {
        return;
    };

    let (vs_spv, vs_bindings) = compile_hlsl_opt(
        "entry529_alias_vs.hlsl",
        ALIAS_VS_HLSL,
        "VSMain",
        "vs_6_6",
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "entry529_alias_ps.hlsl",
        ALIAS_PS_HLSL,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_spv, cs_bindings) = compile_hlsl_opt(
        "entry529_alias_cs.hlsl",
        ALIAS_MARKER_CS_HLSL,
        "CSMain",
        "cs_6_6",
        0,
    );

    let vs_root_bind = find_binding(&vs_bindings, 0, 0);
    let ps_root_bind = find_binding(&ps_bindings, 0, 0);
    let ps_cbv_bind = find_binding(&ps_bindings, 0, 1);
    let cs_cbv_bind = find_binding(&cs_bindings, 0, 0);
    let cs_uav_bind = find_binding(&cs_bindings, 4, 0);

    let mut gfx_bindings = vs_bindings;
    gfx_bindings.extend(ps_bindings);

    let gfx_pso = make_gfx_pso(
        52950,
        vs_spv,
        ps_spv,
        gfx_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Some((DXGI_FORMAT_D32_FLOAT, true, D3D12_CMP_LESS)),
    );
    let cs_pso = D3d12ExecComputePsoSpec {
        id: 52951,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };

    // Phase A geometry: 64x64 RGBA8 RT + 256-byte structured buffer + 64x64 D32 DSV.
    // Phase B geometry: 128x32 RGBA8 RT (different dimensions, offset 0) + 256-byte structured
    // buffer (offset 0, aliases both Phase A RT and Phase B RT) + 128x32 D32 DSV.
    const A_W: u32 = 64;
    const A_H: u32 = 64;
    const B_W: u32 = 128;
    const B_H: u32 = 32;
    const STRIP_DRAWS: u32 = 16;
    const MARKER_BYTES: u64 = (STRIP_DRAWS as u64) * 16;

    let rt_a_kind = D3d12ExecResourceKind::Texture2D {
        width: A_W,
        height: A_H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: true,
    };
    let rt_b_kind = D3d12ExecResourceKind::Texture2D {
        width: B_W,
        height: B_H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: true,
    };
    let dsv_a_kind = D3d12ExecResourceKind::Texture2D {
        width: A_W,
        height: A_H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_D32_FLOAT,
        is_depth: true,
        is_rtv: false,
    };
    let dsv_b_kind = D3d12ExecResourceKind::Texture2D {
        width: B_W,
        height: B_H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_D32_FLOAT,
        is_depth: true,
        is_rtv: false,
    };
    let buf_kind = D3d12ExecResourceKind::Buffer {
        size_bytes: MARKER_BYTES,
        is_upload: false,
        is_readback: false,
    };

    let (rt_a_sz, rt_a_al) = exec
        .query_resource_allocation_info(&rt_a_kind)
        .expect("rt_a alloc info");
    let (rt_b_sz, rt_b_al) = exec
        .query_resource_allocation_info(&rt_b_kind)
        .expect("rt_b alloc info");
    let (dsv_a_sz, dsv_a_al) = exec
        .query_resource_allocation_info(&dsv_a_kind)
        .expect("dsv_a alloc info");
    let (dsv_b_sz, dsv_b_al) = exec
        .query_resource_allocation_info(&dsv_b_kind)
        .expect("dsv_b alloc info");
    let (buf_sz, buf_al) = exec
        .query_resource_allocation_info(&buf_kind)
        .expect("buf alloc info");

    // In Phase A, rt_a (0), buf_a (after rt_a), and dsv_a (after buf_a) do not overlap each other.
    // In Phase B, both buf_b and rt_b sit at offset 0 (aliasing rt_a and each other), while dsv_b
    // aliases dsv_a's offset region.
    let buf_a_off = align_up(rt_a_sz, buf_al);
    let dsv_off = align_up(
        buf_a_off.saturating_add(buf_sz).max(rt_b_sz),
        dsv_a_al.max(dsv_b_al).max(rt_a_al).max(rt_b_al),
    );
    let heap_size = align_up(dsv_off.saturating_add(dsv_a_sz.max(dsv_b_sz)), 65_536);

    const HEAP_ID: u64 = 529_900;
    exec.create_heap(D3d12ExecHeapSpec {
        id: HEAP_ID,
        size_bytes: heap_size,
        host_visible: false,
    })
    .expect("create explicit aliasing heap");

    const RT_A_ID: u64 = 529_100;
    const BUF_A_ID: u64 = 529_101;
    const DSV_A_ID: u64 = 529_102;
    const RT_B_ID: u64 = 529_103;
    const BUF_B_ID: u64 = 529_104;
    const DSV_B_ID: u64 = 529_105;

    const CB_DRAW_UP_ID: u64 = 529_200;
    const CB_CS_A_UP_ID: u64 = 529_201;
    const CB_CS_B_UP_ID: u64 = 529_202;
    const RB_BUF_A_ID: u64 = 529_210;
    const RB_BUF_B_ID: u64 = 529_211;
    const RB_TEX_A_ID: u64 = 529_212;
    const RB_TEX_B_ID: u64 = 529_213;

    let a_pitch = (A_W * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let b_pitch = (B_W * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_tex_a_bytes = (a_pitch * A_H) as usize;
    let rb_tex_b_bytes = (b_pitch * B_H) as usize;
    let cb_draw_bytes = (STRIP_DRAWS as u64) * 256;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: RT_A_ID,
            kind: rt_a_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: BUF_A_ID,
            kind: buf_kind.clone(),
            placed_heap: Some((HEAP_ID, buf_a_off)),
        },
        D3d12ExecResourceSpec {
            id: DSV_A_ID,
            kind: dsv_a_kind,
            placed_heap: Some((HEAP_ID, dsv_off)),
        },
        D3d12ExecResourceSpec {
            id: RT_B_ID,
            kind: rt_b_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: BUF_B_ID,
            kind: buf_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: DSV_B_ID,
            kind: dsv_b_kind,
            placed_heap: Some((HEAP_ID, dsv_off)),
        },
        make_buffer_spec(CB_DRAW_UP_ID, cb_draw_bytes, true, false, None),
        make_buffer_spec(CB_CS_A_UP_ID, 256, true, false, None),
        make_buffer_spec(CB_CS_B_UP_ID, 256, true, false, None),
        make_buffer_spec(RB_BUF_A_ID, MARKER_BYTES, false, true, None),
        make_buffer_spec(RB_BUF_B_ID, MARKER_BYTES, false, true, None),
        make_buffer_spec(RB_TEX_A_ID, rb_tex_a_bytes as u64, false, true, None),
        make_buffer_spec(RB_TEX_B_ID, rb_tex_b_bytes as u64, false, true, None),
    ];

    let make_draw_bindings = |root_words: [u32; 4], cb_off: u64| {
        vec![
            D3d12ExecBoundSlot {
                spirv_binding: vs_root_bind,
                kind: 0,
                stages: SHADER_STAGE_ALL_GFX,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: root_words.to_vec(),
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: ps_root_bind,
                kind: 0,
                stages: SHADER_STAGE_ALL_GFX,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: root_words.to_vec(),
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: ps_cbv_bind,
                kind: 0,
                stages: SHADER_STAGE_ALL_GFX,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: CB_DRAW_UP_ID,
                    offset: cb_off,
                    size: 256,
                },
            },
        ]
    };

    let build_phase_draws = |rt_id: u64,
                             dsv_id: u64,
                             w: u32,
                             h: u32,
                             cycle: u32,
                             phase: u32|
     -> (Vec<D3d12ExecCommand>, Vec<[u8; 4]>, Vec<u8>) {
        let strip_w = w / STRIP_DRAWS;
        let mut cb_blob = vec![0u8; cb_draw_bytes as usize];
        let mut expected = Vec::with_capacity(STRIP_DRAWS as usize);

        let mut cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: rt_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: dsv_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: D3D12_CLEAR_FLAG_DEPTH,
                depth: 1.0,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                dsv: Some(D3d12ExecRenderTarget::mip(dsv_id, 0)),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        ];

        // Far background pass (z = 0.85): must be overwritten by all 16 closer strips.
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 52950,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            bindings: make_draw_bindings([0xFF, 0x00, 0xFF, 0.85f32.to_bits()], 0),
        });

        for i in 0..STRIP_DRAWS {
            let rx = (i * 13 + cycle * 19 + phase * 37 + 5) & 0xFF;
            let ry = (i * 23 + cycle * 11 + phase * 53 + 9) & 0xFF;
            let rz = (i * 7 + phase * 3 + 1) & 0xFF;
            let cx = (cycle * 29 + i * 5 + 0x5A) & 0xFF;
            let cy = (phase * 41 + i * 17 + 13) & 0xFF;
            let cz = cycle + phase * 3;
            let cw = i;
            let cb_off = (i as usize) * 256;
            let slice = pack_u32x4_cb([cx, cy, cz, cw]);
            cb_blob[cb_off..cb_off + 256].copy_from_slice(&slice);

            let er = ((rx ^ cx) & 0xFF) as u8;
            let eg = ((ry + cy) & 0xFF) as u8;
            let eb = ((rz * 13 + cz * 29 + cw * 7) & 0xFF) as u8;
            expected.push([er, eg, eb, 255]);

            let depth_z = 0.20f32 + ((i & 3) as f32) * 0.04;
            let x0 = (i * strip_w) as i32;
            let x1 = ((i + 1) * strip_w) as i32;
            cmds.push(D3d12ExecCommand::SetScissors(vec![[x0, 0, x1, h as i32]]));
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: 52950,
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
                bindings: make_draw_bindings([rx, ry, rz, depth_z.to_bits()], cb_off as u64),
            });
        }

        // Depth-rejected overlay (z = 0.70): must fail D3D12_CMP_LESS against z in [0.20, 0.32].
        cmds.push(D3d12ExecCommand::SetScissors(vec![[
            0, 0, w as i32, h as i32,
        ]]));
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 52950,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            bindings: make_draw_bindings([0xFF, 0xFF, 0x00, 0.70f32.to_bits()], 0),
        });

        (cmds, expected, cb_blob)
    };

    const CYCLES: u32 = 8;
    let mut vram_after_warmup = None;
    let mut vram_after_last = None;

    for cycle in 0..CYCLES {
        let seed_a = 1001u32 + cycle * 7;
        let seed_b = 5003u32 + cycle * 11;
        let cb_cs_a = pack_u32x4_cb([cycle, 0, seed_a, 0]);
        let cb_cs_b = pack_u32x4_cb([cycle, 1, seed_b, 0]);

        let (mut phase_a_cmds, exp_a, cb_draw_a) =
            build_phase_draws(RT_A_ID, DSV_A_ID, A_W, A_H, cycle, 0);
        // Phase A compute writes to non-overlapping BUF_A, then copies out both RT_A and BUF_A.
        phase_a_cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: 52951,
            x: 1,
            y: 1,
            z: 1,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_cbv_bind,
                    kind: 0,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: CB_CS_A_UP_ID,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_uav_bind,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_A_ID,
                        offset: 0,
                        size: MARKER_BYTES,
                    },
                },
            ],
        });
        phase_a_cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_BUF_A_ID,
            dst_offset: 0,
            src_id: BUF_A_ID,
            src_offset: 0,
            num_bytes: MARKER_BYTES,
        });
        phase_a_cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_TEX_A_ID,
            dst_offset: 0,
            row_pitch: a_pitch,
            width: A_W,
            height: A_H,
            src_tex_id: RT_A_ID,
            src_mip: 0,
            src_array_slice: 0,
        });

        let gfx_slice = if cycle == 0 {
            std::slice::from_ref(&gfx_pso)
        } else {
            &[]
        };
        let cs_slice = if cycle == 0 {
            std::slice::from_ref(&cs_pso)
        } else {
            &[]
        };
        let res_slice = if cycle == 0 {
            resources.as_slice()
        } else {
            &[]
        };

        let out_a = exec
            .execute_batch(
                res_slice,
                &[(CB_DRAW_UP_ID, &cb_draw_a), (CB_CS_A_UP_ID, &cb_cs_a)],
                &[
                    (RB_BUF_A_ID, MARKER_BYTES as usize),
                    (RB_TEX_A_ID, rb_tex_a_bytes),
                ],
                gfx_slice,
                cs_slice,
                &phase_a_cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("cycle {cycle} phase A failed: {e:?}"));
        assert_eq!(out_a.draw_calls, (STRIP_DRAWS + 2) as usize);
        assert_eq!(out_a.compute_dispatches, 1);

        let rb_buf_a = &out_a.readback_buffers[0].1;
        let rb_tex_a = &out_a.readback_buffers[1].1;
        for i in 0..STRIP_DRAWS {
            let off = (i as usize) * 16;
            let got = [
                u32::from_le_bytes(rb_buf_a[off..off + 4].try_into().unwrap()),
                u32::from_le_bytes(rb_buf_a[off + 4..off + 8].try_into().unwrap()),
                u32::from_le_bytes(rb_buf_a[off + 8..off + 12].try_into().unwrap()),
                u32::from_le_bytes(rb_buf_a[off + 12..off + 16].try_into().unwrap()),
            ];
            let tag = cycle * 257 + i * 17 + seed_a;
            assert_eq!(
                got,
                [cycle, 0, i, tag],
                "cycle {cycle} phase A buf marker {i}"
            );

            let sample_x = (i * (A_W / STRIP_DRAWS) + 1) as usize;
            let sample_y = (A_H / 2) as usize;
            let px_off = sample_y * (a_pitch as usize) + sample_x * 4;
            let px = [
                rb_tex_a[px_off],
                rb_tex_a[px_off + 1],
                rb_tex_a[px_off + 2],
                rb_tex_a[px_off + 3],
            ];
            let exp = exp_a[i as usize];
            assert!(
                px[0].abs_diff(exp[0]) <= 1
                    && px[1].abs_diff(exp[1]) <= 1
                    && px[2].abs_diff(exp[2]) <= 1
                    && px[3] == 255,
                "cycle {cycle} phase A strip {i}: got={px:?} exp={exp:?}"
            );
        }

        // Phase B: explicitly alias offset 0 -> BUF_B, write & copy out BEFORE aliasing BUF_B -> RT_B!
        let (phase_b_draws, exp_b, cb_draw_b) =
            build_phase_draws(RT_B_ID, DSV_B_ID, B_W, B_H, cycle, 1);
        let mut phase_b_cmds = vec![
            D3d12ExecCommand::AliasingBarrier {
                before_id: RT_A_ID,
                after_id: BUF_B_ID,
            },
            D3d12ExecCommand::Dispatch {
                pso_id: 52951,
                x: 1,
                y: 1,
                z: 1,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_cbv_bind,
                        kind: 0,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: CB_CS_B_UP_ID,
                            offset: 0,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_uav_bind,
                        kind: 4,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: BUF_B_ID,
                            offset: 0,
                            size: MARKER_BYTES,
                        },
                    },
                ],
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: RB_BUF_B_ID,
                dst_offset: 0,
                src_id: BUF_B_ID,
                src_offset: 0,
                num_bytes: MARKER_BYTES,
            },
            D3d12ExecCommand::AliasingBarrier {
                before_id: BUF_B_ID,
                after_id: RT_B_ID,
            },
            D3d12ExecCommand::AliasingBarrier {
                before_id: DSV_A_ID,
                after_id: DSV_B_ID,
            },
        ];
        phase_b_cmds.extend(phase_b_draws);
        phase_b_cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_TEX_B_ID,
            dst_offset: 0,
            row_pitch: b_pitch,
            width: B_W,
            height: B_H,
            src_tex_id: RT_B_ID,
            src_mip: 0,
            src_array_slice: 0,
        });

        let out_b = exec
            .execute_batch(
                &[],
                &[(CB_DRAW_UP_ID, &cb_draw_b), (CB_CS_B_UP_ID, &cb_cs_b)],
                &[
                    (RB_BUF_B_ID, MARKER_BYTES as usize),
                    (RB_TEX_B_ID, rb_tex_b_bytes),
                ],
                &[],
                &[],
                &phase_b_cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("cycle {cycle} phase B failed: {e:?}"));
        assert_eq!(out_b.draw_calls, (STRIP_DRAWS + 2) as usize);
        assert_eq!(out_b.compute_dispatches, 1);

        let rb_buf_b = &out_b.readback_buffers[0].1;
        let rb_tex_b = &out_b.readback_buffers[1].1;
        for i in 0..STRIP_DRAWS {
            let off = (i as usize) * 16;
            let got = [
                u32::from_le_bytes(rb_buf_b[off..off + 4].try_into().unwrap()),
                u32::from_le_bytes(rb_buf_b[off + 4..off + 8].try_into().unwrap()),
                u32::from_le_bytes(rb_buf_b[off + 8..off + 12].try_into().unwrap()),
                u32::from_le_bytes(rb_buf_b[off + 12..off + 16].try_into().unwrap()),
            ];
            let tag = cycle * 257 + 31 + i * 17 + seed_b;
            assert_eq!(
                got,
                [cycle, 1, i, tag],
                "cycle {cycle} phase B buf marker {i}"
            );

            let sample_x = (i * (B_W / STRIP_DRAWS) + 2) as usize;
            let sample_y = (B_H / 2) as usize;
            let px_off = sample_y * (b_pitch as usize) + sample_x * 4;
            let px = [
                rb_tex_b[px_off],
                rb_tex_b[px_off + 1],
                rb_tex_b[px_off + 2],
                rb_tex_b[px_off + 3],
            ];
            let exp = exp_b[i as usize];
            assert!(
                px[0].abs_diff(exp[0]) <= 1
                    && px[1].abs_diff(exp[1]) <= 1
                    && px[2].abs_diff(exp[2]) <= 1
                    && px[3] == 255,
                "cycle {cycle} phase B strip {i}: got={px:?} exp={exp:?}"
            );
        }

        // Alias Phase B back to Phase A for next cycle.
        exec.execute_batch(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[
                D3d12ExecCommand::AliasingBarrier {
                    before_id: RT_B_ID,
                    after_id: RT_A_ID,
                },
                D3d12ExecCommand::AliasingBarrier {
                    before_id: DSV_B_ID,
                    after_id: DSV_A_ID,
                },
            ],
            None,
        )
        .expect("cycle end alias B -> A");

        if let Ok(snap) = exec.vulkan_device().query_memory_budget() {
            if cycle == 1 {
                vram_after_warmup = Some(snap.used_bytes);
            } else if cycle == CYCLES - 1 {
                vram_after_last = Some(snap.used_bytes);
            }
        }
    }

    let (bound, fallback) = exec.placed_stats();
    assert_eq!(bound, 6, "all 6 placed resources must bind to the heap");
    assert_eq!(fallback, 0, "zero placed fallbacks allowed");

    if let (Some(w), Some(l)) = (vram_after_warmup, vram_after_last) {
        let growth = l.saturating_sub(w);
        eprintln!(
            "[entry529] {adapter} 8-cycle aliasing VRAM: cycle1={w} cycle7={l} growth={growth} is_software={is_software}"
        );
        if !is_software {
            assert_eq!(
                growth, 0,
                "expected 0 bytes VRAM growth across 8 aliasing cycles on hardware GPU"
            );
        }
    }

    // Destroy heap while placed resources are still tracked (tests ordered teardown with zero
    // UAF / double-free), then destroy committed resources and verify zero leaks.
    let committed_ids = [
        CB_DRAW_UP_ID,
        CB_CS_A_UP_ID,
        CB_CS_B_UP_ID,
        RB_BUF_A_ID,
        RB_BUF_B_ID,
        RB_TEX_A_ID,
        RB_TEX_B_ID,
    ];
    let placed_ids = [RT_A_ID, BUF_A_ID, DSV_A_ID, RT_B_ID, BUF_B_ID, DSV_B_ID];

    exec.destroy_heap(HEAP_ID);
    for rid in committed_ids {
        exec.destroy_resource(rid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();
    let mut all_ids = Vec::with_capacity(committed_ids.len() + placed_ids.len());
    all_ids.extend_from_slice(&committed_ids);
    all_ids.extend_from_slice(&placed_ids);
    let _ = exec.evict_resources(&all_ids);

    let (mat_res, mat_heaps) = exec.materialized_ids();
    assert!(
        mat_res.is_empty() && mat_heaps.is_empty(),
        "expected empty materialized IDs after teardown, got res={mat_res:?} heaps={mat_heaps:?}"
    );
    assert_clean_teardown(&exec, "entry529_placed_aliasing");

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry529] PASS placed aliasing 8 cycles x 32 draws/cycle on {adapter}: bound={bound} fallback={fallback}"
    );
}
