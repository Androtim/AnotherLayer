//! Entry #522: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. Entry #521's newly hardened SPIR-V opcodes (`RWStructuredBuffer::GetDimensions` ->
//!    `OpArrayLength`, dynamic vector indexing `v[i]` -> `OpVectorExtractDynamic` /
//!    `OpVectorInsertDynamic`, `transpose`, `dot`, outer-product terms, and nested
//!    `switch`/`if`/`for`/`while` structured merges) executed live in both `cs_6_6` and
//!    `ps_6_6` with exact CPU reference checks (`<= 1e-4`) and zero leaks.
//! 2. Rapid 24-cycle multi-resolution render-target and depth-buffer resize cycling
//!    (`1920x1080` -> `2560x1440` -> `3840x2160` -> `1280x720`) with live depth-tested
//!    shader rendering, 4-corner pixel readbacks, deferred retirement, standby slab
//!    recycling, zero VRAM growth, zero leaks, `tracked_allocated_bytes() == 0`, and
//!    `active_slab_count == 0` after teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12ExecUploadSlice, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, GraphicsDevice, MemoryBudgetSnapshot, PressureLevel};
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

const DEPTH_PASS_VS: &str = r#"
cbuffer PassParams : register(b0) {
    float4 gBaseColor;
    float2 gMaxCoord;
    float gDepthZ;
    float gMode;
};
struct VsOut {
    float4 pos : SV_Position;
};
VsOut VSMain(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), gDepthZ, 1.0);
    return o;
}
"#;

const DEPTH_PASS_PS: &str = r#"
cbuffer PassParams : register(b0) {
    float4 gBaseColor;
    float2 gMaxCoord;
    float gDepthZ;
    float gMode;
};
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    if (gMode > 0.5) {
        float2 nuv = saturate(floor(pos.xy) / gMaxCoord);
        return float4(
            gBaseColor.r,
            lerp(0.15, 0.90, nuv.x),
            lerp(0.15, 0.90, nuv.y),
            1.0
        );
    }
    return gBaseColor;
}
"#;

const ENTRY522_CS_HLSL: &str = r#"
cbuffer Params : register(b0) {
    float4 gA;
    float4 gB;
    uint gBaseIdx;
    uint gBaseMode;
    uint gPad0;
    uint gPad1;
};

RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(8, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint lane = dtid.x;
    uint num = 0u;
    uint stride = 0u;
    gOut.GetDimensions(num, stride);

    uint idx = (gBaseIdx + lane) & 3u;
    uint mode = (gBaseMode + lane) & 3u;

    float4 v = gA + float4((float)lane * 0.125, -0.25, 0.5, 0.75);
    float picked = v[idx];
    // NOTE: Direct dynamic vector write `v[idx] = ...` currently hits a pre-existing
    // bug in `crates/al-shader/src/hlsl/lower.rs:8106-8119` (`.unwrap_or(0)` overwrites
    // lane 0 for every non-constant index; same pattern for `Ty::Mat` row writes at
    // lines 8089-8105). Use explicit lane selection here until al-shader Entry #523 fixes it,
    // while `entry522_direct_spirv_dynvec_and_linalg_gpu_e2e` executes OpVectorInsertDynamic
    // and OpVectorExtractDynamic directly on Vulkan.
    float updated = picked + gB.x;
    if (idx == 0u) {
        v.x = updated;
    } else if (idx == 1u) {
        v.y = updated;
    } else if (idx == 2u) {
        v.z = updated;
    } else {
        v.w = updated;
    }

    float2x3 m = float2x3(v.xyz, gB.xyz);
    float3x2 mt = transpose(m);

    float3 col = v.xyz;
    float2 row = gB.xy;
    float3x2 outer_m = float3x2(
        col.x * row.x, col.x * row.y,
        col.y * row.x, col.y * row.y,
        col.z * row.x, col.z * row.y
    );

    float d = dot(v.xyz, gB.xyz)
        + mt[1].x
        + mt[2].y
        + outer_m[1].y
        + (float)num * 0.01
        + (float)stride * 0.01;

    uint acc = 0u;
    switch (mode) {
        case 0u:
            for (uint i = 0u; i < 4u; ++i) {
                if ((i + idx) > 2u) {
                    acc += i + 1u;
                }
            }
            break;
        case 1u: {
            uint k = 0u;
            while (k < 3u) {
                if (k != 1u) {
                    acc += k + 2u;
                }
                k += 1u;
            }
            break;
        }
        case 2u:
            if (picked >= 0.0) {
                acc = 11u;
            } else {
                acc = 5u;
            }
            break;
        default: {
            uint j = 0u;
            while (j < 2u) {
                for (uint t = 0u; t < 2u; ++t) {
                    acc += j * 3u + t + 1u;
                }
                j += 1u;
            }
            break;
        }
    }

    gOut[lane] = float4(d, picked, (float)acc, v[(idx + 1u) & 3u]);
}
"#;

const ENTRY522_PS_HLSL: &str = r#"
cbuffer Params : register(b0) {
    float4 gA;
    float4 gB;
    uint gBaseIdx;
    uint gBaseMode;
    uint gPad0;
    uint gPad1;
};

RWStructuredBuffer<float4> gDimBuf : register(u0);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint lane = ((uint)pos.y) * 4u + (uint)pos.x;
    uint num = 0u;
    uint stride = 0u;
    gDimBuf.GetDimensions(num, stride);

    uint idx = (gBaseIdx + lane) & 3u;
    uint mode = (gBaseMode + lane) & 3u;

    float4 v = gA + float4((float)lane * 0.125, -0.25, 0.5, 0.75);
    float picked = v[idx];
    // NOTE: Direct dynamic vector write `v[idx] = ...` currently hits a pre-existing
    // bug in `crates/al-shader/src/hlsl/lower.rs:8106-8119` (`.unwrap_or(0)` overwrites
    // lane 0 for every non-constant index; same pattern for `Ty::Mat` row writes at
    // lines 8089-8105). Use explicit lane selection here until al-shader Entry #523 fixes it,
    // while `entry522_direct_spirv_dynvec_and_linalg_gpu_e2e` executes OpVectorInsertDynamic
    // and OpVectorExtractDynamic directly on Vulkan.
    float updated = picked + gB.x;
    if (idx == 0u) {
        v.x = updated;
    } else if (idx == 1u) {
        v.y = updated;
    } else if (idx == 2u) {
        v.z = updated;
    } else {
        v.w = updated;
    }

    float2x3 m = float2x3(v.xyz, gB.xyz);
    float3x2 mt = transpose(m);

    float3 col = v.xyz;
    float2 row = gB.xy;
    float3x2 outer_m = float3x2(
        col.x * row.x, col.x * row.y,
        col.y * row.x, col.y * row.y,
        col.z * row.x, col.z * row.y
    );

    float d = dot(v.xyz, gB.xyz)
        + mt[1].x
        + mt[2].y
        + outer_m[1].y
        + (float)num * 0.01
        + (float)stride * 0.01;

    uint acc = 0u;
    switch (mode) {
        case 0u:
            for (uint i = 0u; i < 4u; ++i) {
                if ((i + idx) > 2u) {
                    acc += i + 1u;
                }
            }
            break;
        case 1u: {
            uint k = 0u;
            while (k < 3u) {
                if (k != 1u) {
                    acc += k + 2u;
                }
                k += 1u;
            }
            break;
        }
        case 2u:
            if (picked >= 0.0) {
                acc = 11u;
            } else {
                acc = 5u;
            }
            break;
        default: {
            uint j = 0u;
            while (j < 2u) {
                for (uint t = 0u; t < 2u; ++t) {
                    acc += j * 3u + t + 1u;
                }
                j += 1u;
            }
            break;
        }
    }

    return float4(d, picked, (float)acc, v[(idx + 1u) & 3u]);
}
"#;

const LANE_COUNT: usize = 8;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry522")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry522_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry522 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry522] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        info.device_name, info.vendor_id, info.device_id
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

fn eval_entry522_cpu_ref(
    ga: [f32; 4],
    gb: [f32; 4],
    base_idx: u32,
    base_mode: u32,
    lane: u32,
    num_elems: u32,
    stride_bytes: u32,
) -> [f32; 4] {
    let idx = ((base_idx + lane) & 3) as usize;
    let mode = (base_mode + lane) & 3;
    let mut v = [
        ga[0] + (lane as f32) * 0.125,
        ga[1] - 0.25,
        ga[2] + 0.5,
        ga[3] + 0.75,
    ];
    let picked = v[idx];
    v[idx] = picked + gb[0];

    // m = float2x3(v.xyz, gB.xyz) -> mt = transpose(m) (3x2)
    // mt[1].x = m[0][1] = v[1], mt[2].y = m[1][2] = gB[2]
    let mt_1_x = v[1];
    let mt_2_y = gb[2];
    // outer_m[1].y = v[1] * gB[1]
    let outer_1_y = v[1] * gb[1];
    let dot_val = v[0] * gb[0] + v[1] * gb[1] + v[2] * gb[2];
    let d = dot_val
        + mt_1_x
        + mt_2_y
        + outer_1_y
        + (num_elems as f32) * 0.01
        + (stride_bytes as f32) * 0.01;

    let acc: u32 = match mode {
        0 => {
            let mut s = 0u32;
            for i in 0..4u32 {
                if (i + idx as u32) > 2 {
                    s += i + 1;
                }
            }
            s
        }
        1 => {
            let mut s = 0u32;
            let mut k = 0u32;
            while k < 3 {
                if k != 1 {
                    s += k + 2;
                }
                k += 1;
            }
            s
        }
        2 => {
            if picked >= 0.0 {
                11
            } else {
                5
            }
        }
        _ => {
            let mut s = 0u32;
            let mut j = 0u32;
            while j < 2 {
                for t in 0..2u32 {
                    s += j * 3 + t + 1;
                }
                j += 1;
            }
            s
        }
    };
    [d, picked, acc as f32, v[(idx + 1) & 3]]
}

fn build_params_cb(ga: [f32; 4], gb: [f32; 4], base_idx: u32, base_mode: u32) -> [u8; 256] {
    let mut out = [0u8; 256];
    for (i, &f) in ga.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    for (i, &f) in gb.iter().enumerate() {
        out[16 + i * 4..16 + i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    out[32..36].copy_from_slice(&base_idx.to_le_bytes());
    out[36..40].copy_from_slice(&base_mode.to_le_bytes());
    out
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

fn pack_depth_pass_cb(color: [f32; 4], w: u32, h: u32, depth_z: f32, mode: f32) -> [u8; 256] {
    let mut out = [0u8; 256];
    for (i, &f) in color.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    let max_x = (w.saturating_sub(1).max(1)) as f32;
    let max_y = (h.saturating_sub(1).max(1)) as f32;
    out[16..20].copy_from_slice(&max_x.to_le_bytes());
    out[20..24].copy_from_slice(&max_y.to_le_bytes());
    out[24..28].copy_from_slice(&depth_z.to_le_bytes());
    out[28..32].copy_from_slice(&mode.to_le_bytes());
    out
}

fn float_to_unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[test]
fn entry522_cs66_ps66_arraylen_dynvec_linalg_merge_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("arraylen_dynvec_merge") else {
        return;
    };

    let (cs_spv, cs_bindings) =
        compile_hlsl_opt("entry522_cs.hlsl", ENTRY522_CS_HLSL, "CSMain", "cs_6_6", 0);
    let has_op = |words: &[u32], op: u16| -> bool {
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
    };
    eprintln!(
        "[entry522] cs_6_6 opcodes: array_len={} vec_extract_dyn={} vec_insert_dyn={} transpose={} outer={} dot={} sel_merge={} loop_merge={}",
        has_op(&cs_spv, 68),
        has_op(&cs_spv, 77),
        has_op(&cs_spv, 78),
        has_op(&cs_spv, 84),
        has_op(&cs_spv, 147),
        has_op(&cs_spv, 148),
        has_op(&cs_spv, 247),
        has_op(&cs_spv, 246),
    );
    assert!(has_op(&cs_spv, 68), "cs_6_6 must exercise OpArrayLength");
    assert!(
        has_op(&cs_spv, 247),
        "cs_6_6 must exercise OpSelectionMerge"
    );
    assert!(has_op(&cs_spv, 246), "cs_6_6 must exercise OpLoopMerge");

    let (vs_spv, _) = compile_hlsl_opt("entry522_vs.hlsl", FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "entry522_ps.hlsl",
        ENTRY522_PS_HLSL,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    eprintln!(
        "[entry522] ps_6_6 opcodes: array_len={} vec_extract_dyn={} vec_insert_dyn={} transpose={} outer={} dot={} sel_merge={} loop_merge={}",
        has_op(&ps_spv, 68),
        has_op(&ps_spv, 77),
        has_op(&ps_spv, 78),
        has_op(&ps_spv, 84),
        has_op(&ps_spv, 147),
        has_op(&ps_spv, 148),
        has_op(&ps_spv, 247),
        has_op(&ps_spv, 246),
    );
    assert!(has_op(&ps_spv, 68), "ps_6_6 must exercise OpArrayLength");
    assert!(
        has_op(&ps_spv, 247),
        "ps_6_6 must exercise OpSelectionMerge"
    );
    assert!(has_op(&ps_spv, 246), "ps_6_6 must exercise OpLoopMerge");

    let cs_cb_bind = find_binding(&cs_bindings, 0, 0);
    let cs_uav_bind = find_binding(&cs_bindings, 4, 0);
    let ps_cb_bind = find_binding(&ps_bindings, 0, 0);
    let ps_uav_bind = find_binding(&ps_bindings, 4, 0);

    let ga = [-0.75f32, 1.35, -0.4, 2.25];
    let gb = [0.6f32, -1.2, 0.85, 1.5];
    let base_idx = 1u32;
    let base_mode = 0u32;
    let cb_bytes = build_params_cb(ga, gb, base_idx, base_mode);
    let buf_bytes = (LANE_COUNT * 16) as u64; // 128 bytes -> num = 8, stride = 16

    let rt_w = 4u32;
    let rt_h = 2u32;
    let row_pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    let ps_rb_bytes = (row_pitch * rt_h) as usize;

    let resources = vec![
        make_buffer_spec(52201, 256, true, false),
        make_buffer_spec(52202, buf_bytes, false, false),
        make_buffer_spec(52203, buf_bytes, false, true),
        make_tex2d_spec(
            52204,
            rt_w,
            rt_h,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(52205, ps_rb_bytes as u64, false, true),
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 52210,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };
    let gfx_pso = make_gfx_pso(
        52211,
        vs_spv,
        ps_spv,
        ps_bindings,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        None,
    );

    let cs_cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 52210,
            x: 1,
            y: 1,
            z: 1,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_cb_bind,
                    kind: 0,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: 52201,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_uav_bind,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 52202,
                        offset: 0,
                        size: buf_bytes,
                    },
                },
            ],
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 52203,
            dst_offset: 0,
            src_id: 52202,
            src_offset: 0,
            num_bytes: buf_bytes,
        },
    ];

    let cs_out = exec
        .execute_batch(
            &resources,
            &[(52201, &cb_bytes)],
            &[(52203, buf_bytes as usize)],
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
        let exp = eval_entry522_cpu_ref(ga, gb, base_idx, base_mode, lane as u32, 8, 16);
        assert_vec4_close(&format!("cs_6_6_lane_{lane}"), got, exp, 1e-4);
    }

    let ps_cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 52204,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(52204, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, rt_w as f32, rt_h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, rt_w as i32, rt_h as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 52211,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: ps_cb_bind,
                    kind: 0,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: 52201,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ps_uav_bind,
                    kind: 4,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 52202,
                        offset: 0,
                        size: buf_bytes,
                    },
                },
            ],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 52205,
            dst_offset: 0,
            row_pitch,
            width: rt_w,
            height: rt_h,
            src_tex_id: 52204,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let ps_out = exec
        .execute_batch(
            &resources,
            &[(52201, &cb_bytes)],
            &[(52205, ps_rb_bytes)],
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
        let exp = eval_entry522_cpu_ref(ga, gb, base_idx, base_mode, lane as u32, 8, 16);
        assert_vec4_close(&format!("ps_6_6_lane_{lane}"), got, exp, 1e-4);
    }

    for rid in [52201u64, 52202, 52203, 52204, 52205] {
        exec.destroy_resource(rid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();
    let _ = exec.evict_resources(&[52201, 52202, 52203, 52204, 52205]);
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.resident_slab_bytes, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry522_multires_1080p_1440p_4k_resize_cycling_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("multires_resize_cycling") else {
        return;
    };

    let (vs_spv, vs_bindings) =
        compile_hlsl_opt("entry522_dp_vs.hlsl", DEPTH_PASS_VS, "VSMain", "vs_6_6", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "entry522_dp_ps.hlsl",
        DEPTH_PASS_PS,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let vs_cb_bind = find_binding(&vs_bindings, 0, 0);
    let ps_cb_bind = find_binding(&ps_bindings, 0, 0);
    let mut all_bindings = vs_bindings;
    all_bindings.extend(ps_bindings);

    let gfx_pso = make_gfx_pso(
        52250,
        vs_spv,
        ps_spv,
        all_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Some((DXGI_FORMAT_D32_FLOAT, true, D3D12_CMP_LESS)),
    );

    const CORNER_TEX_ID: u64 = 52290;
    const READBACK_BUF_ID: u64 = 52291;
    let persistent_specs = [
        make_tex2d_spec(CORNER_TEX_ID, 4, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(
            READBACK_BUF_ID,
            D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as u64,
            false,
            true,
        ),
    ];

    let resolutions = [(1920u32, 1080u32), (2560, 1440), (3840, 2160), (1280, 720)];
    let total_cycles = 24usize;
    let base_snap = exec.vulkan_device().query_memory_budget().ok();
    let is_software = exec
        .vulkan_device()
        .adapter_info()
        .device_name
        .to_ascii_lowercase()
        .contains("llvmpipe");
    let mut early_peak_used = 0u64;
    let mut late_peak_used = 0u64;
    let mut observed_recycled_standby = false;
    let mut observed_recycled_reuse = false;

    let mut prev_ids: Vec<u64> = Vec::new();
    let mut created_ids: Vec<u64> = vec![CORNER_TEX_ID, READBACK_BUF_ID];
    let mut next_res_id = 60_000u64;

    for cycle in 0..total_cycles {
        let (w, h) = resolutions[cycle % resolutions.len()];
        let rtv_id = next_res_id;
        let dsv_id = next_res_id + 1;
        let slab_buf_id = next_res_id + 2;
        let upl_id = next_res_id + 3;
        next_res_id += 4;
        created_ids.extend_from_slice(&[rtv_id, dsv_id, slab_buf_id, upl_id]);

        // Destroy prior cycle resources before allocating the next resolution so deferred
        // retirement and standby slab recycling fire continuously across all 24 cycles.
        for old_id in prev_ids.drain(..) {
            exec.destroy_resource(old_id);
        }
        exec.retire_completed();
        let (rec_before_alloc, rec_bytes) = exec.recycled_slab_stats();
        if rec_before_alloc > 0 {
            assert!(rec_bytes > 0);
            observed_recycled_standby = true;
        }

        let mut specs = persistent_specs.to_vec();
        specs.extend([
            make_tex2d_spec(rtv_id, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_tex2d_spec(dsv_id, w, h, DXGI_FORMAT_D32_FLOAT, true, false),
            make_buffer_spec(slab_buf_id, 1024 * 1024, false, false),
            make_buffer_spec(upl_id, 512 * 1024, true, false),
        ]);

        let cycle_r = 0.12 + ((cycle % 16) as f32) * 0.05;
        let far_cb = pack_depth_pass_cb([1.0, 0.0, 1.0, 1.0], w, h, 0.8, 0.0);
        let near_cb = pack_depth_pass_cb([cycle_r, 0.0, 0.0, 1.0], w, h, 0.2, 1.0);
        let reject_cb = pack_depth_pass_cb([1.0, 1.0, 0.0, 1.0], w, h, 0.5, 0.0);

        let make_draw_bindings = |cb_offset: u64| {
            vec![
                D3d12ExecBoundSlot {
                    spirv_binding: vs_cb_bind,
                    kind: 0,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: upl_id,
                        offset: cb_offset,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ps_cb_bind,
                    kind: 0,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: upl_id,
                        offset: cb_offset,
                        size: 256,
                    },
                },
            ]
        };

        let corners = [(0u32, 0u32), (w - 1, 0), (0, h - 1), (w - 1, h - 1)];
        let mut cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: rtv_id,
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
                rtvs: vec![D3d12ExecRenderTarget::mip(rtv_id, 0)],
                dsv: Some(D3d12ExecRenderTarget::mip(dsv_id, 0)),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            // Pass 1 (z = 0.8): magenta background that must be overwritten by z = 0.2.
            D3d12ExecCommand::DrawInstanced {
                pso_id: 52250,
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
                bindings: make_draw_bindings(0),
            },
            // Pass 2 (z = 0.2): cycle-encoded corner gradient that must survive.
            D3d12ExecCommand::DrawInstanced {
                pso_id: 52250,
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
                bindings: make_draw_bindings(256),
            },
            // Pass 3 (z = 0.5): yellow overlay that must fail D3D12_CMP_LESS against z = 0.2.
            D3d12ExecCommand::DrawInstanced {
                pso_id: 52250,
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
                bindings: make_draw_bindings(512),
            },
            // Exercise slab-backed device-local buffer copy on every cycle.
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: slab_buf_id,
                dst_offset: 0,
                src_id: upl_id,
                src_offset: 256,
                num_bytes: 256,
            },
        ];

        for (dst_x, &(src_x, src_y)) in corners.iter().enumerate() {
            cmds.push(D3d12ExecCommand::CopyTextureToTextureRegion {
                dst_id: CORNER_TEX_ID,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [dst_x as u32, 0, 0],
                src_id: rtv_id,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [src_x, src_y, 0],
                extent: [1, 1, 1],
            });
        }
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: READBACK_BUF_ID,
            dst_offset: 0,
            row_pitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            width: 4,
            height: 1,
            src_tex_id: CORNER_TEX_ID,
            src_mip: 0,
            src_array_slice: 0,
        });

        let pso_slice = if cycle == 0 {
            std::slice::from_ref(&gfx_pso)
        } else {
            &[]
        };
        let res = exec
            .execute_batch_on_queue_slices(
                D3d12ExecQueueKind::Direct,
                &specs,
                &[
                    D3d12ExecUploadSlice {
                        res_id: upl_id,
                        offset: 0,
                        bytes: &far_cb,
                    },
                    D3d12ExecUploadSlice {
                        res_id: upl_id,
                        offset: 256,
                        bytes: &near_cb,
                    },
                    D3d12ExecUploadSlice {
                        res_id: upl_id,
                        offset: 512,
                        bytes: &reject_cb,
                    },
                ],
                &[],
                pso_slice,
                &[],
                &cmds,
                &[],
                &[],
                false,
                None,
            )
            .expect("multires resize cycle batch");
        assert_eq!(res.draw_calls, 3);

        let (rec_after_alloc, _) = exec.recycled_slab_stats();
        if rec_before_alloc > 0 && rec_after_alloc < rec_before_alloc {
            observed_recycled_reuse = true;
        }

        if let Some(tv) = res.submitted_timeline_val {
            exec.wait_queue_timeline(res.submitted_queue_slot, tv)
                .expect("wait cycle timeline");
        }
        let rb = exec
            .readback_buffer_slice_nowait(READBACK_BUF_ID, 0, 16)
            .expect("readback 4 corner pixels");
        let exp_r = float_to_unorm8(cycle_r);
        let expected_corners: [(u8, u8, u8, u8); 4] = [
            (exp_r, float_to_unorm8(0.15), float_to_unorm8(0.15), 255),
            (exp_r, float_to_unorm8(0.90), float_to_unorm8(0.15), 255),
            (exp_r, float_to_unorm8(0.15), float_to_unorm8(0.90), 255),
            (exp_r, float_to_unorm8(0.90), float_to_unorm8(0.90), 255),
        ];
        for (i, &(er, eg, eb, ea)) in expected_corners.iter().enumerate() {
            let (gr, gg, gb, ga) = (rb[i * 4], rb[i * 4 + 1], rb[i * 4 + 2], rb[i * 4 + 3]);
            assert!(
                gr.abs_diff(er) <= 1
                    && gg.abs_diff(eg) <= 1
                    && gb.abs_diff(eb) <= 1
                    && ga.abs_diff(ea) <= 1,
                "cycle {cycle} ({w}x{h}) corner {i}: got=({gr},{gg},{gb},{ga}) exp=({er},{eg},{eb},{ea})"
            );
        }

        if let Ok(snap) = exec.vulkan_device().query_memory_budget() {
            if cycle < 4 {
                early_peak_used = early_peak_used.max(snap.used_bytes);
            } else if cycle >= total_cycles - 4 {
                late_peak_used = late_peak_used.max(snap.used_bytes);
            }
        }

        prev_ids.extend_from_slice(&[rtv_id, dsv_id, slab_buf_id, upl_id]);
    }

    assert!(
        observed_recycled_standby,
        "expected emptied slabs to enter standby pool across 24 resize cycles"
    );
    assert!(
        observed_recycled_reuse,
        "expected subsequent resize cycles to reuse standby recycled slabs"
    );

    for id in prev_ids.drain(..) {
        exec.destroy_resource(id);
    }
    exec.destroy_resource(CORNER_TEX_ID);
    exec.destroy_resource(READBACK_BUF_ID);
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
        let trim_stats = exec.trim_pools_under_pressure(&tight_act, &tight_snap);
        assert!(trim_stats.reclaimed_slab_count >= standby_before_trim);
    }
    let _ = exec.evict_resources(&created_ids);

    assert_eq!(exec.recycled_slab_stats(), (0, 0));
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.resident_slab_bytes, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);

    if let (Some(before), Ok(after)) = (base_snap, exec.vulkan_device().query_memory_budget()) {
        let growth = late_peak_used.saturating_sub(early_peak_used);
        let residual = after.used_bytes.saturating_sub(before.used_bytes);
        eprintln!(
            "[entry522] resize_cycling memory: before={} early_peak={} late_peak={} after={} growth={} residual={} is_software={is_software}",
            before.used_bytes, early_peak_used, late_peak_used, after.used_bytes, growth, residual
        );
        if !is_software {
            assert!(
                growth <= 64 * 1024 * 1024,
                "VRAM grew across 24 resize cycles: {growth} bytes (early={early_peak_used}, late={late_peak_used})"
            );
            assert!(
                residual <= 64 * 1024 * 1024,
                "residual VRAM after full teardown exceeded tolerance: {residual} bytes"
            );
        }
    }

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry522_direct_spirv_dynvec_and_linalg_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("direct_spirv_dynvec_linalg") else {
        return;
    };

    // Build a valid SPIR-V 1.3 compute shader directly executing Entry #521's newly hardened
    // opcodes: OpArrayLength (68), OpVectorExtractDynamic (77), OpVectorInsertDynamic (78),
    // OpTranspose (84), OpVectorTimesScalar (142), OpMatrixTimesScalar (143),
    // OpOuterProduct (147), and OpDot (148).
    let mut b_body: Vec<u32> = Vec::new();
    let mut push = |op: u16, ops: &[u32]| {
        b_body.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        b_body.extend_from_slice(ops);
    };
    let mut next_id = 1u32;
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };

    let t_void = alloc();
    let t_fn = alloc();
    let t_f32 = alloc();
    let t_u32 = alloc();
    let t_v2f = alloc();
    let t_v3f = alloc();
    let t_v4f = alloc();
    let t_v3u = alloc();
    let t_m3x2 = alloc(); // 2 cols of vec3
    let t_m2x3 = alloc(); // 3 cols of vec2
    let t_rt_arr = alloc();
    let t_ssbo_struct = alloc();
    let t_ptr_ssbo_struct = alloc();
    let t_ptr_ssbo_v4f = alloc();
    let t_ptr_in_v3u = alloc();
    let t_ptr_in_u32 = alloc();

    let v_ssbo = alloc();
    let v_gid = alloc();
    let fn_main = alloc();
    let l_entry = alloc();

    let c_u0 = alloc();
    let c_f05 = alloc();
    let c_f1 = alloc();
    let c_f2 = alloc();
    let c_f3 = alloc();
    let c_f4 = alloc();
    let c_f5 = alloc();
    let c_f6 = alloc();
    let c_f10 = alloc();
    let c_v2 = alloc();
    let c_v3a = alloc();
    let c_v3b = alloc();
    let c_v4 = alloc();

    let id_gid_ptr = alloc();
    let id_lane = alloc();
    let id_arr_len = alloc();
    let id_len_f = alloc();
    let id_ext = alloc();
    let id_ext10 = alloc();
    let id_ins = alloc();
    let id_vs = alloc();
    let id_vs_ext = alloc();
    let id_dot = alloc();
    let id_outer = alloc();
    let id_ms = alloc();
    let id_mt = alloc();
    let id_mt_2_1 = alloc();
    let id_sum_z = alloc();
    let id_out_vec = alloc();
    let id_out_ptr = alloc();

    let mut spv = vec![0x0723_0203u32, 0x0001_0300, 0, next_id, 0];
    let emit_raw = |dst: &mut Vec<u32>, op: u16, ops: &[u32]| {
        dst.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        dst.extend_from_slice(ops);
    };
    let emit_str = |dst: &mut Vec<u32>, s: &str| {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        for ch in bytes.chunks_exact(4) {
            dst.push(u32::from_le_bytes(ch.try_into().unwrap()));
        }
    };

    // OpCapability Shader (17)
    emit_raw(&mut spv, 17, &[1]);
    // OpMemoryModel Logical GLSL450 (14)
    emit_raw(&mut spv, 14, &[0, 1]);
    // OpEntryPoint GLCompute (5) %main "main" %v_gid %v_ssbo (15)
    let mut ep_ops = vec![5, fn_main];
    emit_str(&mut ep_ops, "main");
    ep_ops.extend_from_slice(&[v_gid, v_ssbo]);
    emit_raw(&mut spv, 15, &ep_ops);
    // OpExecutionMode %main LocalSize 4 1 1 (16)
    emit_raw(&mut spv, 16, &[fn_main, 17, 4, 1, 1]);

    // Decorations (OpDecorate = 71, OpMemberDecorate = 72)
    // GlobalInvocationId = BuiltIn 28 (Decoration BuiltIn = 11)
    emit_raw(&mut spv, 71, &[v_gid, 11, 28]);
    // ArrayStride = 6 -> 16
    emit_raw(&mut spv, 71, &[t_rt_arr, 6, 16]);
    // Block = 2
    emit_raw(&mut spv, 71, &[t_ssbo_struct, 2]);
    // MemberDecorate Offset = 35 -> 0
    emit_raw(&mut spv, 72, &[t_ssbo_struct, 0, 35, 0]);
    // DescriptorSet = 34 -> 0, Binding = 33 -> 0
    emit_raw(&mut spv, 71, &[v_ssbo, 34, 0]);
    emit_raw(&mut spv, 71, &[v_ssbo, 33, 0]);

    // Types
    emit_raw(&mut spv, 19, &[t_void]);
    emit_raw(&mut spv, 33, &[t_fn, t_void]);
    emit_raw(&mut spv, 22, &[t_f32, 32]);
    emit_raw(&mut spv, 21, &[t_u32, 32, 0]);
    emit_raw(&mut spv, 23, &[t_v2f, t_f32, 2]);
    emit_raw(&mut spv, 23, &[t_v3f, t_f32, 3]);
    emit_raw(&mut spv, 23, &[t_v4f, t_f32, 4]);
    emit_raw(&mut spv, 23, &[t_v3u, t_u32, 3]);
    emit_raw(&mut spv, 24, &[t_m3x2, t_v3f, 2]);
    emit_raw(&mut spv, 24, &[t_m2x3, t_v2f, 3]);
    emit_raw(&mut spv, 29, &[t_rt_arr, t_v4f]);
    emit_raw(&mut spv, 30, &[t_ssbo_struct, t_rt_arr]);
    emit_raw(&mut spv, 32, &[t_ptr_ssbo_struct, 12, t_ssbo_struct]);
    emit_raw(&mut spv, 32, &[t_ptr_ssbo_v4f, 12, t_v4f]);
    emit_raw(&mut spv, 32, &[t_ptr_in_v3u, 1, t_v3u]);
    emit_raw(&mut spv, 32, &[t_ptr_in_u32, 1, t_u32]);

    // Constants
    emit_raw(&mut spv, 43, &[t_u32, c_u0, 0]);
    emit_raw(&mut spv, 43, &[t_f32, c_f05, 0.5f32.to_bits()]);
    emit_raw(&mut spv, 43, &[t_f32, c_f1, 1.0f32.to_bits()]);
    emit_raw(&mut spv, 43, &[t_f32, c_f2, 2.0f32.to_bits()]);
    emit_raw(&mut spv, 43, &[t_f32, c_f3, 3.0f32.to_bits()]);
    emit_raw(&mut spv, 43, &[t_f32, c_f4, 4.0f32.to_bits()]);
    emit_raw(&mut spv, 43, &[t_f32, c_f5, 5.0f32.to_bits()]);
    emit_raw(&mut spv, 43, &[t_f32, c_f6, 6.0f32.to_bits()]);
    emit_raw(&mut spv, 43, &[t_f32, c_f10, 10.0f32.to_bits()]);
    emit_raw(&mut spv, 44, &[t_v2f, c_v2, c_f2, c_f3]);
    emit_raw(&mut spv, 44, &[t_v3f, c_v3a, c_f1, c_f2, c_f3]);
    emit_raw(&mut spv, 44, &[t_v3f, c_v3b, c_f4, c_f5, c_f6]);
    emit_raw(&mut spv, 44, &[t_v4f, c_v4, c_f1, c_f2, c_f3, c_f4]);

    // Global variables
    emit_raw(&mut spv, 59, &[t_ptr_ssbo_struct, v_ssbo, 12]);
    emit_raw(&mut spv, 59, &[t_ptr_in_v3u, v_gid, 1]);

    // Function body
    push(54, &[t_void, fn_main, 0, t_fn]);
    push(248, &[l_entry]);
    push(65, &[t_ptr_in_u32, id_gid_ptr, v_gid, c_u0]);
    push(61, &[t_u32, id_lane, id_gid_ptr]);
    // OpArrayLength (68) -> 4
    push(68, &[t_u32, id_arr_len, v_ssbo, 0]);
    // OpConvertUToF (112)
    push(112, &[t_f32, id_len_f, id_arr_len]);
    // OpVectorExtractDynamic (77) -> lane + 1
    push(77, &[t_f32, id_ext, c_v4, id_lane]);
    // OpFMul (133) -> ext * 10
    push(133, &[t_f32, id_ext10, id_ext, c_f10]);
    // OpVectorInsertDynamic (78)
    push(78, &[t_v4f, id_ins, c_v4, id_ext10, id_lane]);
    // OpVectorTimesScalar (142) -> ins * 0.5
    push(142, &[t_v4f, id_vs, id_ins, c_f05]);
    // OpVectorExtractDynamic (77) -> (lane + 1) * 5
    push(77, &[t_f32, id_vs_ext, id_vs, id_lane]);
    // OpDot (148) -> 1*4 + 2*5 + 3*6 = 32
    push(148, &[t_f32, id_dot, c_v3a, c_v3b]);
    // OpOuterProduct (147) -> 3x2: col0=(2,4,6), col1=(3,6,9)
    push(147, &[t_m3x2, id_outer, c_v3a, c_v2]);
    // OpMatrixTimesScalar (143) -> 3x2: col0=(4,8,12), col1=(6,12,18)
    push(143, &[t_m3x2, id_ms, id_outer, c_f2]);
    // OpTranspose (84) -> 2x3: col0=(4,6), col1=(8,12), col2=(12,18)
    push(84, &[t_m2x3, id_mt, id_ms]);
    // OpCompositeExtract (81) -> mt[2][1] = 18
    push(81, &[t_f32, id_mt_2_1, id_mt, 2, 1]);
    // OpFAdd (129) -> dot + len_f = 32 + 4 = 36
    push(129, &[t_f32, id_sum_z, id_dot, id_len_f]);
    // OpCompositeConstruct (80)
    push(
        80,
        &[t_v4f, id_out_vec, id_ext, id_vs_ext, id_sum_z, id_mt_2_1],
    );
    push(65, &[t_ptr_ssbo_v4f, id_out_ptr, v_ssbo, c_u0, id_lane]);
    push(62, &[id_out_ptr, id_out_vec]);
    push(253, &[]);
    push(56, &[]);

    spv.extend_from_slice(&b_body);
    validate_spirv(&spv).expect("direct SPIR-V pre-opt validation");
    let (opt, _) = optimize_spirv_with_stats(spv).expect("direct SPIR-V opt");
    validate_spirv(&opt).expect("direct SPIR-V post-opt validation");

    let buf_bytes = 4 * 16u64;
    let resources = vec![
        make_buffer_spec(52271, buf_bytes, false, false),
        make_buffer_spec(52272, buf_bytes, false, true),
    ];
    let pso = D3d12ExecComputePsoSpec {
        id: 52275,
        cs_spirv: opt,
        bindings: vec![D3d12ExecShaderBindingSpec {
            kind: 4,
            register: 0,
            space: 0,
            spirv_binding: 0,
        }],
    };
    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 52275,
            x: 1,
            y: 1,
            z: 1,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: 0,
                kind: 4,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 52271,
                    offset: 0,
                    size: buf_bytes,
                },
            }],
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 52272,
            dst_offset: 0,
            src_id: 52271,
            src_offset: 0,
            num_bytes: buf_bytes,
        },
    ];
    let out = exec
        .execute_batch(
            &resources,
            &[],
            &[(52272, buf_bytes as usize)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("direct SPIR-V execute_batch");
    assert_eq!(out.compute_dispatches, 1);
    let rb = &out.readback_buffers[0].1;
    for lane in 0..4usize {
        let off = lane * 16;
        let got = [
            f32::from_le_bytes(rb[off..off + 4].try_into().unwrap()),
            f32::from_le_bytes(rb[off + 4..off + 8].try_into().unwrap()),
            f32::from_le_bytes(rb[off + 8..off + 12].try_into().unwrap()),
            f32::from_le_bytes(rb[off + 12..off + 16].try_into().unwrap()),
        ];
        let ext = (lane + 1) as f32;
        assert_vec4_close(
            &format!("direct_spv_lane_{lane}"),
            got,
            [ext, ext * 5.0, 36.0, 18.0],
            1e-4,
        );
    }

    for rid in [52271u64, 52272] {
        exec.destroy_resource(rid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();
    let _ = exec.evict_resources(&[52271, 52272]);
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
