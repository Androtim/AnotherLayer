//! Entry #487: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. Intra-batch WAR buffer hazard tracking (64 cycles of Dispatch/Draw reading buf A ->
//!    CopyBufferRegion overwriting buf A -> Dispatch/Draw reading new buf A inside a single
//!    submitted batch with zero CPU waits and zero explicit ResourceBarriers).
//! 2. Additive `D3d12ExecCommand::SetRenderTargetFormatOverrides` for `B8G8R8A8_TYPELESS`
//!    4x MSAA rendered with a `DXGI_FORMAT_B8G8R8A8_UNORM_SRGB` RTV view and resolved directly
//!    into an sRGB swapchain target, proving hardware linear-to-sRGB (188, 137, 137, 255)
//!    (187, 137, 137, 255 on Lavapipe) and `blits=1`.
//! 3. Live GPU execution of Entry #485's 16-bit and 64-bit wave/quad shuffle intrinsics
//!    (`WaveReadLaneAt`, `WaveReadLaneFirst`, `QuadReadAcrossX`, `QuadReadAcrossY`,
//!    `QuadReadAcrossDiagonal`, `QuadReadLaneAt`) for `float16_t2`, `uint16_t2`, `uint64_t`,
//!    and `double` on both `cs_6_6` and `ps_6_6`.
//! 4. `DrawIndexedIndirect` with distinct `BaseVertexLocation`, `StartInstanceLocation`,
//!    `SV_VertexID`, `SV_InstanceID`, and GPU count buffer clamping.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::wsi_presenter::{LiveSwapchainConfig, SwapchainPresentOutcome, SwapchainSurfaceTarget};
use al_rhi::PresentMode;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_B8G8R8A8_TYPELESS: u32 = 90;
const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: u32 = 91;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "al_entry487_{label}_{}_{nanos}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    adapter_name: String,
    is_lavapipe: bool,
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
            eprintln!("[entry487::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let is_lavapipe = info.device_name.to_ascii_lowercase().contains("llvmpipe")
        || info.device_name.to_ascii_lowercase().contains("lavapipe");
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!("[entry487::{label}] adapter={}", info.device_name);
    Some(TestEnv {
        exec,
        cache_dir,
        adapter_name: info.device_name,
        is_lavapipe,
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

fn find_binding(bindings: &[DxbcSpirvBinding], kind: DxbcBindingKind, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind:?} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn compile_hlsl_stage(
    label: &str,
    source: &str,
    entry_point: &str,
    target: &str,
    binding_shift: u32,
) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| {
        panic!("[{label}] compile_hlsl_to_spirv({target}::{entry_point}) failed: {e}")
    });
    let raw_words = compiled.spirv.words;
    validate_spirv(&raw_words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv({target}) failed: {e}"));
    let (mut opt_words, _) = optimize_spirv_with_stats(raw_words)
        .unwrap_or_else(|e| panic!("[{label}] opt failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("[{label}] post-opt validate_spirv({target}) failed: {e}"));
    let mut out_bindings = compiled.bindings;
    if binding_shift != 0 {
        shift_spirv_bindings(&mut opt_words, binding_shift);
        for b in &mut out_bindings {
            b.spirv_binding = b.spirv_binding.saturating_add(binding_shift);
        }
        validate_spirv(&opt_words)
            .unwrap_or_else(|e| panic!("[{label}] shifted validate_spirv({target}) failed: {e}"));
    }
    (opt_words, out_bindings)
}

fn align_up_u32(val: u32, align: u32) -> u32 {
    val.div_ceil(align) * align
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

fn tex2d_spec(id: u64, w: u32, h: u32, fmt: u32, is_rtv: bool) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width: w,
            height: h,
            mip_levels: 1,
            dxgi_format: fmt,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn tex2d_msaa_spec(id: u64, w: u32, h: u32, sc: u32, fmt: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2DMsaa {
            width: w,
            height: h,
            mip_levels: 1,
            sample_count: sc,
            dxgi_format: fmt,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    rtv_format: u32,
    sample_count: u32,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
) -> D3d12ExecGraphicsPsoSpec {
    let keep = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_ALWAYS,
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
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_CMP_ALWAYS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: keep,
        back_stencil: keep,
        sample_count,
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

fn slot(binding: u32, res_id: u64, size: u64, is_uav: bool, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: if is_uav { 4 } else { 2 },
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn cbv_slot(binding: u32, res_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 0,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn read_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0 {
        return sign as u16;
    }
    if exp == 0xFF {
        return (sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 }) as u16;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return (sign | 0x7C00) as u16;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign as u16;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        return (sign | ((m + 0x1000) >> 13)) as u16;
    }
    let h = sign | ((new_exp as u32) << 10) | ((mant + 0x1000) >> 13);
    h as u16
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits) >> 15) & 1;
    let exp = (u32::from(bits) >> 10) & 0x1F;
    let mant = u32::from(bits) & 0x3FF;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            let norm_m = m & 0x3FF;
            (sign << 31) | (((e + 127) as u32) << 23) | (norm_m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7F80_0000 | (mant << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

// ============================================================================
// Test 1: Intra-Batch WAR Buffer Hazard (64 Cycles, Compute + Graphics)
// ============================================================================

#[test]
fn entry487_intrabatch_war_buffer_hazard_64cycle_gpu_e2e() {
    let Some(mut env) = init_env("war_64cycle") else {
        return;
    };
    const CYCLES: usize = 64;
    const BUF_A_BYTES: usize = 256;
    const READS_PER_CYCLE: usize = 2;
    const OUT_WORDS: usize = CYCLES * READS_PER_CYCLE * 4;
    const OUT_BYTES: usize = OUT_WORDS * 4;
    const SRC_SLOTS: usize = CYCLES * 2 + 2;
    const SRC_STRIDE: usize = 256;
    const SRC_BYTES: usize = SRC_SLOTS * SRC_STRIDE;

    let cs_hlsl = r#"
cbuffer Params : register(b0) {
    uint gOutBase;
    uint gPad0;
    uint gPad1;
    uint gPad2;
};
StructuredBuffer<uint> gIn : register(t0);
RWStructuredBuffer<uint> gOut : register(u0);

[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    gOut[gOutBase + i] = gIn[i];
}
"#;
    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = (vid == 0) ? float2(-1.0, -1.0)
             : (vid == 1) ? float2( 3.0, -1.0)
                          : float2(-1.0,  3.0);
    return float4(p, 0.0, 1.0);
}
"#;
    let ps_hlsl = r#"
cbuffer Params : register(b0) {
    uint gOutBase;
    uint gPad0;
    uint gPad1;
    uint gPad2;
};
StructuredBuffer<uint> gIn : register(t0);
RWStructuredBuffer<uint> gOut : register(u0);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    if ((uint)pos.x == 0u && (uint)pos.y == 0u) {
        gOut[gOutBase + 0u] = gIn[0u];
        gOut[gOutBase + 1u] = gIn[1u];
        gOut[gOutBase + 2u] = gIn[2u];
        gOut[gOutBase + 3u] = gIn[3u];
    }
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;

    let (cs_spv, cs_bind) = compile_hlsl_stage("e487_war_cs", cs_hlsl, "main", "cs_6_6", 0);
    let (vs_spv, _) = compile_hlsl_stage("e487_war_vs", vs_hlsl, "main", "vs_6_6", 0);
    let (ps_spv, ps_bind) = compile_hlsl_stage(
        "e487_war_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_b_cb = find_binding(&cs_bind, DxbcBindingKind::ConstantBuffer, 0);
    let cs_b_in = find_binding(&cs_bind, DxbcBindingKind::StructuredSrv, 0);
    let cs_b_out = find_binding(&cs_bind, DxbcBindingKind::StructuredUav, 0);
    let ps_b_cb = find_binding(&ps_bind, DxbcBindingKind::ConstantBuffer, 0);
    let ps_b_in = find_binding(&ps_bind, DxbcBindingKind::StructuredSrv, 0);
    let ps_b_out = find_binding(&ps_bind, DxbcBindingKind::StructuredUav, 0);

    let cs_pso_id = 487_001u64;
    let gfx_pso_id = 487_002u64;
    let cs_pso = D3d12ExecComputePsoSpec {
        id: cs_pso_id,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_bind),
    };
    let gfx_pso = default_gfx_pso(
        gfx_pso_id,
        vs_spv,
        ps_spv,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        convert_bindings(&ps_bind),
    );

    let src_id = 487_010u64;
    let buf_a_id = 487_011u64;
    let cs_out_id = 487_012u64;
    let cs_rb_id = 487_013u64;
    let gfx_out_id = 487_014u64;
    let gfx_rb_id = 487_015u64;
    let rt_id = 487_016u64;
    let param_base_id = 487_100u64; // 128 small CBV buffers for zero-overwrite param indexing

    let mut resources = vec![
        buf_spec(src_id, SRC_BYTES as u64, true, false),
        buf_spec(buf_a_id, BUF_A_BYTES as u64, false, false),
        buf_spec(cs_out_id, OUT_BYTES as u64, false, false),
        buf_spec(cs_rb_id, OUT_BYTES as u64, false, true),
        buf_spec(gfx_out_id, OUT_BYTES as u64, false, false),
        buf_spec(gfx_rb_id, OUT_BYTES as u64, false, true),
        tex2d_spec(rt_id, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, true),
    ];

    let mut src_data = vec![0u8; SRC_BYTES];
    let expected_slot_words = |s: usize| -> [u32; 4] {
        let base = 0x4870_0000u32 + (s as u32) * 0x10;
        [base, base ^ 0x55AA_1234, base.wrapping_mul(3), !base]
    };
    for s in 0..SRC_SLOTS {
        let off = s * SRC_STRIDE;
        let words = expected_slot_words(s);
        let bytes = u32_bytes(&words);
        src_data[off..off + 16].copy_from_slice(&bytes);
    }

    let mut uploads: Vec<(u64, Vec<u8>)> = vec![(src_id, src_data)];
    for r in 0..(CYCLES * READS_PER_CYCLE) {
        let pid = param_base_id + r as u64;
        resources.push(buf_spec(pid, 256, true, false));
        let mut pdata = vec![0u8; 256];
        let out_base = (r * 4) as u32;
        pdata[0..4].copy_from_slice(&out_base.to_le_bytes());
        uploads.push((pid, pdata));
    }

    let mut cmds: Vec<D3d12ExecCommand> = Vec::new();
    // Phase A: 64 cycles of Dispatch(read buf A) -> CopyBufferRegion(overwrite buf A) -> Dispatch(read new buf A)
    // Seed buf A from slot 1 before cycle 0 (zero explicit ResourceBarriers anywhere in this batch!).
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: buf_a_id,
        dst_offset: 0,
        src_id,
        src_offset: SRC_STRIDE as u64,
        num_bytes: BUF_A_BYTES as u64,
    });
    for c in 0..CYCLES {
        let old_read_idx = c * 2;
        let new_read_idx = c * 2 + 1;
        let new_slot = c * 2 + 2;
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: cs_pso_id,
            bindings: vec![
                cbv_slot(
                    cs_b_cb,
                    param_base_id + old_read_idx as u64,
                    256,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
                slot(
                    cs_b_in,
                    buf_a_id,
                    BUF_A_BYTES as u64,
                    false,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
                slot(
                    cs_b_out,
                    cs_out_id,
                    OUT_BYTES as u64,
                    true,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: buf_a_id,
            dst_offset: 0,
            src_id,
            src_offset: (new_slot * SRC_STRIDE) as u64,
            num_bytes: BUF_A_BYTES as u64,
        });
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: cs_pso_id,
            bindings: vec![
                cbv_slot(
                    cs_b_cb,
                    param_base_id + new_read_idx as u64,
                    256,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
                slot(
                    cs_b_in,
                    buf_a_id,
                    BUF_A_BYTES as u64,
                    false,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
                slot(
                    cs_b_out,
                    cs_out_id,
                    OUT_BYTES as u64,
                    true,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
        if c + 1 < CYCLES {
            let next_old_slot = (c + 1) * 2 + 1;
            cmds.push(D3d12ExecCommand::CopyBufferRegion {
                dst_id: buf_a_id,
                dst_offset: 0,
                src_id,
                src_offset: (next_old_slot * SRC_STRIDE) as u64,
                num_bytes: BUF_A_BYTES as u64,
            });
        }
    }
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: cs_rb_id,
        dst_offset: 0,
        src_id: cs_out_id,
        src_offset: 0,
        num_bytes: OUT_BYTES as u64,
    });

    // Phase B: 64 cycles of Draw(read buf A) -> CopyBufferRegion(overwrite buf A) -> Draw(read new buf A)
    // inside the exact same submitted batch.
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, 4.0, 4.0, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]));
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: buf_a_id,
        dst_offset: 0,
        src_id,
        src_offset: SRC_STRIDE as u64,
        num_bytes: BUF_A_BYTES as u64,
    });
    for c in 0..CYCLES {
        let old_read_idx = c * 2;
        let new_read_idx = c * 2 + 1;
        let new_slot = c * 2 + 2;
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: gfx_pso_id,
            bindings: vec![
                cbv_slot(
                    ps_b_cb,
                    param_base_id + old_read_idx as u64,
                    256,
                    SHADER_STAGE_FRAGMENT_BIT,
                ),
                slot(
                    ps_b_in,
                    buf_a_id,
                    BUF_A_BYTES as u64,
                    false,
                    SHADER_STAGE_FRAGMENT_BIT,
                ),
                slot(
                    ps_b_out,
                    gfx_out_id,
                    OUT_BYTES as u64,
                    true,
                    SHADER_STAGE_FRAGMENT_BIT,
                ),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: buf_a_id,
            dst_offset: 0,
            src_id,
            src_offset: (new_slot * SRC_STRIDE) as u64,
            num_bytes: BUF_A_BYTES as u64,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: gfx_pso_id,
            bindings: vec![
                cbv_slot(
                    ps_b_cb,
                    param_base_id + new_read_idx as u64,
                    256,
                    SHADER_STAGE_FRAGMENT_BIT,
                ),
                slot(
                    ps_b_in,
                    buf_a_id,
                    BUF_A_BYTES as u64,
                    false,
                    SHADER_STAGE_FRAGMENT_BIT,
                ),
                slot(
                    ps_b_out,
                    gfx_out_id,
                    OUT_BYTES as u64,
                    true,
                    SHADER_STAGE_FRAGMENT_BIT,
                ),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        if c + 1 < CYCLES {
            let next_old_slot = (c + 1) * 2 + 1;
            cmds.push(D3d12ExecCommand::CopyBufferRegion {
                dst_id: buf_a_id,
                dst_offset: 0,
                src_id,
                src_offset: (next_old_slot * SRC_STRIDE) as u64,
                num_bytes: BUF_A_BYTES as u64,
            });
        }
    }
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: gfx_rb_id,
        dst_offset: 0,
        src_id: gfx_out_id,
        src_offset: 0,
        num_bytes: OUT_BYTES as u64,
    });

    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, b)| (*id, b.as_slice())).collect();
    env.exec.reset_barrier_telemetry();
    env.exec
        .execute_batch(
            &resources,
            &upload_refs,
            &[(cs_rb_id, OUT_BYTES), (gfx_rb_id, OUT_BYTES)],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("execute_batch war_64cycle");

    let tel = env.exec.barrier_telemetry();
    assert!(
        tel.barriers_emitted >= (CYCLES * 4) as u64,
        "expected intra-batch WAR+RAW barriers emitted >= {}, got {}",
        CYCLES * 4,
        tel.barriers_emitted
    );

    let cs_words = read_u32s(
        &env.exec
            .readback_buffer_bytes_wait(cs_rb_id, OUT_BYTES)
            .expect("cs readback"),
    );
    let gfx_words = read_u32s(
        &env.exec
            .readback_buffer_bytes_wait(gfx_rb_id, OUT_BYTES)
            .expect("gfx readback"),
    );

    for c in 0..CYCLES {
        let old_slot = c * 2 + 1;
        let new_slot = c * 2 + 2;
        let exp_old = expected_slot_words(old_slot);
        let exp_new = expected_slot_words(new_slot);
        let old_base = c * 8;
        let new_base = c * 8 + 4;
        assert_eq!(
            &cs_words[old_base..old_base + 4],
            &exp_old,
            "CS cycle {c} old mismatch"
        );
        assert_eq!(
            &cs_words[new_base..new_base + 4],
            &exp_new,
            "CS cycle {c} new mismatch"
        );
        assert_eq!(
            &gfx_words[old_base..old_base + 4],
            &exp_old,
            "GFX cycle {c} old mismatch"
        );
        assert_eq!(
            &gfx_words[new_base..new_base + 4],
            &exp_new,
            "GFX cycle {c} new mismatch"
        );
    }

    eprintln!(
        "[entry487::war_64cycle] PASS adapter={} cs_cycles={CYCLES} gfx_cycles={CYCLES} barriers_emitted={} barrier_calls={}",
        env.adapter_name, tel.barriers_emitted, tel.pipeline_barrier_calls
    );
}

// ============================================================================
// Test 2: Typeless 4x MSAA + sRGB RTV Format Override -> Swapchain Resolve
// ============================================================================

#[test]
fn entry487_typeless_msaa_srgb_rtv_override_gpu_e2e() {
    let Some(mut env) = init_env("typeless_srgb_rtv") else {
        return;
    };
    let w = 64u32;
    let h = 64u32;
    let row_pitch = align_up_u32(w * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = (row_pitch * h) as usize;

    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = (vid == 0) ? float2(-1.0, -1.0)
             : (vid == 1) ? float2( 3.0, -1.0)
                          : float2(-1.0,  3.0);
    return float4(p, 0.0, 1.0);
}
"#;
    let ps_hlsl = r#"
float4 main() : SV_Target0 {
    return float4(0.5, 0.25, 0.25, 1.0);
}
"#;
    let (vs_spv, _) = compile_hlsl_stage("e487_srgb_vs", vs_hlsl, "main", "vs_6_6", 0);
    let (ps_spv, _) = compile_hlsl_stage(
        "e487_srgb_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let msaa_id = 487_201u64;
    let bb_id = 487_202u64;
    let rb_srgb_id = 487_203u64;
    let rb_unorm_id = 487_204u64;
    let pso_srgb_id = 487_205u64;
    let pso_unorm_id = 487_206u64;
    let sc_id = 487_207u64;

    let resources = vec![
        tex2d_msaa_spec(msaa_id, w, h, 4, DXGI_FORMAT_B8G8R8A8_TYPELESS),
        tex2d_spec(bb_id, w, h, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, true),
        buf_spec(rb_srgb_id, rb_bytes as u64, false, true),
        buf_spec(rb_unorm_id, rb_bytes as u64, false, true),
    ];
    let pso_srgb = default_gfx_pso(
        pso_srgb_id,
        vs_spv.clone(),
        ps_spv.clone(),
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        4,
        Vec::new(),
    );
    let pso_unorm = default_gfx_pso(
        pso_unorm_id,
        vs_spv,
        ps_spv,
        DXGI_FORMAT_B8G8R8A8_TYPELESS,
        4,
        Vec::new(),
    );

    let cmds = vec![
        // Pass 1: Override typeless MSAA target RTV view to DXGI_FORMAT_B8G8R8A8_UNORM_SRGB (91).
        D3d12ExecCommand::SetRenderTargetFormatOverrides {
            rtv_dxgi_formats: vec![Some(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB)],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(msaa_id, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: msaa_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_srgb_id,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: bb_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: msaa_id,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [w, h],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_srgb_id,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: bb_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    env.exec
        .execute_batch(
            &resources,
            &[],
            &[(rb_srgb_id, rb_bytes), (rb_unorm_id, rb_bytes)],
            &[pso_srgb, pso_unorm],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch srgb override");

    let raw_bb = env
        .exec
        .readback_buffer_bytes_wait(rb_srgb_id, rb_bytes)
        .expect("readback srgb bb");
    let center_off = ((h / 2) * row_pitch + (w / 2) * 4) as usize;
    let (bb_b, bb_g, bb_r, bb_a) = (
        raw_bb[center_off],
        raw_bb[center_off + 1],
        raw_bb[center_off + 2],
        raw_bb[center_off + 3],
    );
    let exp_r = linear_to_srgb_u8(0.5); // 188
    let exp_g = linear_to_srgb_u8(0.25); // 137
    let exp_b = linear_to_srgb_u8(0.25); // 137
    assert!(
        bb_r.abs_diff(exp_r) <= 1 && bb_g == exp_g && bb_b == exp_b && bb_a == 255,
        "expected hardware linear-to-sRGB RGBA=({exp_r},{exp_g},{exp_b},255) (187 on Lavapipe), got ({bb_r},{bb_g},{bb_b},{bb_a})"
    );
    if !env.is_lavapipe {
        assert_eq!(
            (bb_r, bb_g, bb_b, bb_a),
            (188, 137, 137, 255),
            "exact RTX hardware sRGB output"
        );
    }

    env.exec
        .create_swapchain_with_srgb(
            sc_id,
            &LiveSwapchainConfig {
                target: SwapchainSurfaceTarget::ManagedOsOrHeadless {
                    title: "Entry487 Typeless MSAA sRGB RTV".to_string(),
                    force_headless: true,
                },
                width: w,
                height: h,
                buffer_count: 3,
                preferred_present_mode: PresentMode::Fifo,
            },
            true,
        )
        .expect("create_swapchain_with_srgb");
    let (outcome, cap, metrics) = env
        .exec
        .present_swapchain(sc_id, bb_id, true)
        .expect("present_swapchain");
    assert_eq!(outcome, SwapchainPresentOutcome::Presented);
    assert_eq!(metrics.blit_count, 1, "expected blits=1");
    let (rgba, cw, ch) = cap.expect("captured frame");
    assert_eq!((cw, ch), (w, h));
    let cap_off = (((h / 2) * w + (w / 2)) * 4) as usize;
    let (cap_r, cap_g, cap_b, cap_a) = (
        rgba[cap_off],
        rgba[cap_off + 1],
        rgba[cap_off + 2],
        rgba[cap_off + 3],
    );
    assert!(
        cap_r.abs_diff(exp_r) <= 1 && cap_g == exp_g && cap_b == exp_b && cap_a == 255,
        "captured sRGB mismatch: expected ({exp_r},{exp_g},{exp_b},255), got ({cap_r},{cap_g},{cap_b},{cap_a})"
    );

    // Verify clearing the override reverts cleanly to raw UNORM view over the same typeless MSAA image.
    let cmds_clear_override = vec![
        D3d12ExecCommand::SetRenderTargetFormatOverrides {
            rtv_dxgi_formats: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(msaa_id, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: msaa_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_unorm_id,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: bb_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: msaa_id,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [w, h],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_unorm_id,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: bb_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    env.exec
        .execute_batch(&[], &[], &[], &[], &[], &cmds_clear_override, None)
        .expect("execute_batch cleared override");
    let raw_unorm = env
        .exec
        .readback_buffer_bytes_wait(rb_unorm_id, rb_bytes)
        .expect("readback unorm bb");
    let (ub, ug, ur, ua) = (
        raw_unorm[center_off],
        raw_unorm[center_off + 1],
        raw_unorm[center_off + 2],
        raw_unorm[center_off + 3],
    );
    assert!(
        ur.abs_diff(127) <= 1 && ug.abs_diff(64) <= 1 && ub.abs_diff(64) <= 1 && ua == 255,
        "clearing override should return raw UNORM ~(127,64,64,255), got ({ur},{ug},{ub},{ua})"
    );

    eprintln!(
        "[entry487::typeless_srgb_rtv] PASS adapter={} srgb_bb=({bb_r},{bb_g},{bb_b},{bb_a}) cap=({cap_r},{cap_g},{cap_b},{cap_a}) blits={} reverted_unorm=({ur},{ug},{ub},{ua})",
        env.adapter_name, metrics.blit_count
    );
}

// ============================================================================
// Test 3: 16-Bit & 64-Bit Wave/Quad Shuffle Live GPU E2E (cs_6_6 & ps_6_6)
// ============================================================================

#[test]
fn entry487_wave_quad_16_64bit_shuffle_live_gpu_e2e() {
    let Some(mut env) = init_env("wave_quad_16_64") else {
        return;
    };

    // Each thread/pixel writes 16 u32 words:
    //   [0]: lane_idx
    //   [1]: first_lane
    //   [2..4]: f16x2 (own, wave_at, wave_first, quad_x, quad_y, quad_diag, quad_at) packed 16-bit pairs?
    // Even cleaner: use a flat 32 u32 words per thread/pixel:
    //   0: lane_idx
    //   1: first_lane
    //   2: f16x2 own (x,y packed in low/high 16 bits via f32tof16)
    //   3: f16x2 wave_at(first_lane)
    //   4: f16x2 wave_first
    //   5: f16x2 quad_x
    //   6: f16x2 quad_y
    //   7: f16x2 quad_diag
    //   8: f16x2 quad_at(q_target)
    //   9: u16x2 own
    //  10: u16x2 wave_at(first_lane)
    //  11: u16x2 wave_first
    //  12: u16x2 quad_x
    //  13: u16x2 quad_y
    //  14: u16x2 quad_diag
    //  15: u16x2 quad_at(q_target)
    //  16..17: u64 own (lo, hi)
    //  18..19: u64 wave_at(first_lane)
    //  20..21: u64 wave_first
    //  22..23: u64 quad_x
    //  24..25: u64 quad_y
    //  26..27: u64 quad_diag
    //  28..29: u64 quad_at(q_target)
    //  30..31: reserved -> wait, let's use 48 words per element so double fits cleanly too!
    //  30..31: double own (lo, hi)
    //  32..33: double wave_at(first_lane)
    //  34..35: double wave_first
    //  36..37: double quad_x
    //  38..39: double quad_y
    //  40..41: double quad_diag
    //  42..43: double quad_at(q_target)
    //  44: q_target
    //  45: id (tid.x or py*4+px)
    const STRIDE_WORDS: usize = 48;
    const CS_COUNT: usize = 8;
    const PS_COUNT: usize = 16; // 4x4 grid = 4 complete 2x2 quads
    const CS_OUT_BYTES: usize = CS_COUNT * STRIDE_WORDS * 4;
    const PS_OUT_BYTES: usize = PS_COUNT * STRIDE_WORDS * 4;

    let helper_body = r#"
uint pack_f16x2(float16_t2 v) {
    uint lo = f32tof16((float)v.x) & 0xFFFFu;
    uint hi = f32tof16((float)v.y) & 0xFFFFu;
    return lo | (hi << 16);
}
uint pack_u16x2(uint16_t2 v) {
    return ((uint)v.x & 0xFFFFu) | (((uint)v.y & 0xFFFFu) << 16);
}
void write_u64(uint base, uint off, uint64_t v) {
    gOut[base + off] = (uint)(v & 0xFFFFFFFFULL);
    gOut[base + off + 1u] = (uint)(v >> 32);
}
void write_f64(uint base, uint off, double v) {
    uint lo = 0u;
    uint hi = 0u;
    asuint(v, lo, hi);
    gOut[base + off] = lo;
    gOut[base + off + 1u] = hi;
}
void run_wave_quad(uint id, uint q_target) {
    uint base = id * 48u;
    uint lane = WaveGetLaneIndex();
    uint first_lane = WaveReadLaneFirst(lane);
    float16_t2 fh = float16_t2((float16_t)(id + 1u), (float16_t)(id * 2u + 10u));
    uint16_t2 uh = uint16_t2((uint16_t)(id + 100u), (uint16_t)(id * 7u + 3u));
    uint64_t u64v = ((uint64_t)(id + 1u) << 33) | ((uint64_t)(id * 19u + 7u));
    double f64v = (double)(id + 1u) * 1.25 + 0.0625;

    gOut[base + 0u] = lane;
    gOut[base + 1u] = first_lane;

    gOut[base + 2u] = pack_f16x2(fh);
    gOut[base + 3u] = pack_f16x2(WaveReadLaneAt(fh, first_lane));
    gOut[base + 4u] = pack_f16x2(WaveReadLaneFirst(fh));
    gOut[base + 5u] = pack_f16x2(QuadReadAcrossX(fh));
    gOut[base + 6u] = pack_f16x2(QuadReadAcrossY(fh));
    gOut[base + 7u] = pack_f16x2(QuadReadAcrossDiagonal(fh));
    gOut[base + 8u] = pack_f16x2(QuadReadLaneAt(fh, q_target));

    gOut[base + 9u] = pack_u16x2(uh);
    gOut[base + 10u] = pack_u16x2(WaveReadLaneAt(uh, first_lane));
    gOut[base + 11u] = pack_u16x2(WaveReadLaneFirst(uh));
    gOut[base + 12u] = pack_u16x2(QuadReadAcrossX(uh));
    gOut[base + 13u] = pack_u16x2(QuadReadAcrossY(uh));
    gOut[base + 14u] = pack_u16x2(QuadReadAcrossDiagonal(uh));
    gOut[base + 15u] = pack_u16x2(QuadReadLaneAt(uh, q_target));

    write_u64(base, 16u, u64v);
    write_u64(base, 18u, WaveReadLaneAt(u64v, first_lane));
    write_u64(base, 20u, WaveReadLaneFirst(u64v));
    write_u64(base, 22u, QuadReadAcrossX(u64v));
    write_u64(base, 24u, QuadReadAcrossY(u64v));
    write_u64(base, 26u, QuadReadAcrossDiagonal(u64v));
    write_u64(base, 28u, QuadReadLaneAt(u64v, q_target));

    write_f64(base, 30u, f64v);
    write_f64(base, 32u, WaveReadLaneAt(f64v, first_lane));
    write_f64(base, 34u, WaveReadLaneFirst(f64v));
    write_f64(base, 36u, QuadReadAcrossX(f64v));
    write_f64(base, 38u, QuadReadAcrossY(f64v));
    write_f64(base, 40u, QuadReadAcrossDiagonal(f64v));
    write_f64(base, 42u, QuadReadLaneAt(f64v, q_target));

    gOut[base + 44u] = q_target;
    gOut[base + 45u] = id;
}
"#;

    let cs_hlsl = format!(
        "RWStructuredBuffer<uint> gOut : register(u0);\n{helper_body}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    uint q_target = (tid.x + 1u) & 3u;\n    run_wave_quad(tid.x, q_target);\n}}\n"
    );
    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = (vid == 0) ? float2(-1.0, -1.0)
             : (vid == 1) ? float2( 3.0, -1.0)
                          : float2(-1.0,  3.0);
    return float4(p, 0.0, 1.0);
}
"#;
    let ps_hlsl = format!(
        "RWStructuredBuffer<uint> gOut : register(u0);\n{helper_body}\nfloat4 main(float4 pos : SV_Position) : SV_Target0 {{\n    uint px = (uint)pos.x;\n    uint py = (uint)pos.y;\n    uint id = py * 4u + px;\n    uint q_target = ((py & 1u) * 2u + (px & 1u) + 1u) & 3u;\n    run_wave_quad(id, q_target);\n    return float4(0.25, 0.5, 0.75, 1.0);\n}}\n"
    );

    let (cs_spv, cs_bind) = compile_hlsl_stage("e487_wq_cs", &cs_hlsl, "main", "cs_6_6", 0);
    let (vs_spv, _) = compile_hlsl_stage("e487_wq_vs", vs_hlsl, "main", "vs_6_6", 0);
    let (ps_spv, ps_bind) = compile_hlsl_stage(
        "e487_wq_ps",
        &ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_uav_b = find_binding(&cs_bind, DxbcBindingKind::StructuredUav, 0);
    let ps_uav_b = find_binding(&ps_bind, DxbcBindingKind::StructuredUav, 0);

    let cs_pso_id = 487_301u64;
    let gfx_pso_id = 487_302u64;
    let cs_out_id = 487_310u64;
    let cs_rb_id = 487_311u64;
    let ps_out_id = 487_312u64;
    let ps_rb_id = 487_313u64;
    let rt_id = 487_314u64;

    let resources = vec![
        buf_spec(cs_out_id, CS_OUT_BYTES as u64, false, false),
        buf_spec(cs_rb_id, CS_OUT_BYTES as u64, false, true),
        buf_spec(ps_out_id, PS_OUT_BYTES as u64, false, false),
        buf_spec(ps_rb_id, PS_OUT_BYTES as u64, false, true),
        tex2d_spec(rt_id, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, true),
    ];
    let cs_pso = D3d12ExecComputePsoSpec {
        id: cs_pso_id,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_bind),
    };
    let gfx_pso = default_gfx_pso(
        gfx_pso_id,
        vs_spv,
        ps_spv,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        convert_bindings(&ps_bind),
    );
    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: cs_pso_id,
            bindings: vec![slot(
                cs_uav_b,
                cs_out_id,
                CS_OUT_BYTES as u64,
                true,
                SHADER_STAGE_COMPUTE_BIT,
            )],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: cs_rb_id,
            dst_offset: 0,
            src_id: cs_out_id,
            src_offset: 0,
            num_bytes: CS_OUT_BYTES as u64,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
        D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: gfx_pso_id,
            bindings: vec![slot(
                ps_uav_b,
                ps_out_id,
                PS_OUT_BYTES as u64,
                true,
                SHADER_STAGE_FRAGMENT_BIT,
            )],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ps_rb_id,
            dst_offset: 0,
            src_id: ps_out_id,
            src_offset: 0,
            num_bytes: PS_OUT_BYTES as u64,
        },
    ];

    env.exec
        .execute_batch(
            &resources,
            &[],
            &[(cs_rb_id, CS_OUT_BYTES), (ps_rb_id, PS_OUT_BYTES)],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("execute_batch wave_quad_16_64");

    let cs_words = read_u32s(
        &env.exec
            .readback_buffer_bytes_wait(cs_rb_id, CS_OUT_BYTES)
            .expect("cs readback"),
    );
    let ps_words = read_u32s(
        &env.exec
            .readback_buffer_bytes_wait(ps_rb_id, PS_OUT_BYTES)
            .expect("ps readback"),
    );

    let exp_f16x2 = |id: u32| -> u32 {
        let lo = u32::from(f32_to_f16_bits((id + 1) as f32));
        let hi = u32::from(f32_to_f16_bits((id * 2 + 10) as f32));
        lo | (hi << 16)
    };
    let exp_u16x2 = |id: u32| -> u32 { (id + 100) | ((id * 7 + 3) << 16) };
    let exp_u64 = |id: u32| -> u64 { ((u64::from(id) + 1) << 33) | u64::from(id * 19 + 7) };
    let exp_f64 = |id: u32| -> u64 { (f64::from(id + 1) * 1.25 + 0.0625).to_bits() };
    let read_u64 =
        |w: &[u32], idx: usize| -> u64 { u64::from(w[idx]) | (u64::from(w[idx + 1]) << 32) };

    // Verify CS (8 lanes in one wave, linear quad layout: x = id^1, y = id^2, diag = id^3).
    let mut lane_to_cs_id = std::collections::BTreeMap::new();
    for id in 0..CS_COUNT {
        let b = id * STRIDE_WORDS;
        lane_to_cs_id.insert(cs_words[b], id as u32);
    }
    for id in 0..CS_COUNT {
        let b = id * STRIDE_WORDS;
        let id_u = id as u32;
        let first_lane = cs_words[b + 1];
        let first_id = *lane_to_cs_id
            .get(&first_lane)
            .expect("first_lane must exist in cs wave");
        let q_target = cs_words[b + 44];
        let q_base = id_u & !3;
        let qx_id = id_u ^ 1;
        let qy_id = id_u ^ 2;
        let qd_id = id_u ^ 3;
        let qa_id = q_base + q_target;

        // float16_t2
        let got_f16_own = cs_words[b + 2];
        assert_eq!(got_f16_own, exp_f16x2(id_u), "cs f16x2 own id={id}");
        assert_eq!(
            cs_words[b + 3],
            exp_f16x2(first_id),
            "cs f16x2 wave_at id={id}"
        );
        assert_eq!(
            cs_words[b + 4],
            exp_f16x2(first_id),
            "cs f16x2 wave_first id={id}"
        );
        assert_eq!(cs_words[b + 5], exp_f16x2(qx_id), "cs f16x2 quad_x id={id}");
        assert_eq!(cs_words[b + 6], exp_f16x2(qy_id), "cs f16x2 quad_y id={id}");
        assert_eq!(
            cs_words[b + 7],
            exp_f16x2(qd_id),
            "cs f16x2 quad_diag id={id}"
        );
        assert_eq!(
            cs_words[b + 8],
            exp_f16x2(qa_id),
            "cs f16x2 quad_at id={id}"
        );
        // Sanity check unpacked f16 values.
        assert_eq!(
            f16_bits_to_f32((got_f16_own & 0xFFFF) as u16),
            (id_u + 1) as f32
        );

        // uint16_t2
        assert_eq!(cs_words[b + 9], exp_u16x2(id_u), "cs u16x2 own id={id}");
        assert_eq!(
            cs_words[b + 10],
            exp_u16x2(first_id),
            "cs u16x2 wave_at id={id}"
        );
        assert_eq!(
            cs_words[b + 11],
            exp_u16x2(first_id),
            "cs u16x2 wave_first id={id}"
        );
        assert_eq!(
            cs_words[b + 12],
            exp_u16x2(qx_id),
            "cs u16x2 quad_x id={id}"
        );
        assert_eq!(
            cs_words[b + 13],
            exp_u16x2(qy_id),
            "cs u16x2 quad_y id={id}"
        );
        assert_eq!(
            cs_words[b + 14],
            exp_u16x2(qd_id),
            "cs u16x2 quad_diag id={id}"
        );
        assert_eq!(
            cs_words[b + 15],
            exp_u16x2(qa_id),
            "cs u16x2 quad_at id={id}"
        );

        // uint64_t
        assert_eq!(
            read_u64(&cs_words, b + 16),
            exp_u64(id_u),
            "cs u64 own id={id}"
        );
        assert_eq!(
            read_u64(&cs_words, b + 18),
            exp_u64(first_id),
            "cs u64 wave_at id={id}"
        );
        assert_eq!(
            read_u64(&cs_words, b + 20),
            exp_u64(first_id),
            "cs u64 wave_first id={id}"
        );
        assert_eq!(
            read_u64(&cs_words, b + 22),
            exp_u64(qx_id),
            "cs u64 quad_x id={id}"
        );
        assert_eq!(
            read_u64(&cs_words, b + 24),
            exp_u64(qy_id),
            "cs u64 quad_y id={id}"
        );
        assert_eq!(
            read_u64(&cs_words, b + 26),
            exp_u64(qd_id),
            "cs u64 quad_diag id={id}"
        );
        assert_eq!(
            read_u64(&cs_words, b + 28),
            exp_u64(qa_id),
            "cs u64 quad_at id={id}"
        );

        // double
        assert_eq!(
            read_u64(&cs_words, b + 30),
            exp_f64(id_u),
            "cs f64 own id={id}"
        );
        assert_eq!(
            read_u64(&cs_words, b + 32),
            exp_f64(first_id),
            "cs f64 wave_at id={id}"
        );
        assert_eq!(
            read_u64(&cs_words, b + 34),
            exp_f64(first_id),
            "cs f64 wave_first id={id}"
        );
        assert_eq!(
            read_u64(&cs_words, b + 36),
            exp_f64(qx_id),
            "cs f64 quad_x id={id}"
        );
        assert_eq!(
            read_u64(&cs_words, b + 38),
            exp_f64(qy_id),
            "cs f64 quad_y id={id}"
        );
        assert_eq!(
            read_u64(&cs_words, b + 40),
            exp_f64(qd_id),
            "cs f64 quad_diag id={id}"
        );
        assert_eq!(
            read_u64(&cs_words, b + 42),
            exp_f64(qa_id),
            "cs f64 quad_at id={id}"
        );
    }

    // Verify PS (4x4 = 4 complete 2x2 quads). Because a pixel shader may span multiple waves
    // (for example, Lavapipe 256-bit SIMD executes several waves across 16 pixels), multiple
    // pixels can share the same `lane_idx`. Verify `WaveReadLaneFirst` matches a consistent
    // active pixel carrying `first_lane` across all four types.
    for py in 0..4u32 {
        for px in 0..4u32 {
            let id = py * 4 + px;
            let b = (id as usize) * STRIDE_WORDS;
            let first_lane = ps_words[b + 1];
            let q_target = ps_words[b + 44];
            let qx_id = py * 4 + (px ^ 1);
            let qy_id = (py ^ 1) * 4 + px;
            let qd_id = (py ^ 1) * 4 + (px ^ 1);
            let qa_id = ((py & !1) + (q_target >> 1)) * 4 + ((px & !1) + (q_target & 1));

            // Self checks + WaveReadLaneAt(v, first_lane) == WaveReadLaneFirst(v)
            assert_eq!(ps_words[b + 2], exp_f16x2(id), "ps f16x2 own ({px},{py})");
            assert_eq!(
                ps_words[b + 3],
                ps_words[b + 4],
                "ps f16x2 wave_at == wave_first ({px},{py})"
            );
            assert_eq!(ps_words[b + 9], exp_u16x2(id), "ps u16x2 own ({px},{py})");
            assert_eq!(
                ps_words[b + 10],
                ps_words[b + 11],
                "ps u16x2 wave_at == wave_first ({px},{py})"
            );
            assert_eq!(
                read_u64(&ps_words, b + 16),
                exp_u64(id),
                "ps u64 own ({px},{py})"
            );
            assert_eq!(
                read_u64(&ps_words, b + 18),
                read_u64(&ps_words, b + 20),
                "ps u64 wave_at == wave_first ({px},{py})"
            );
            assert_eq!(
                read_u64(&ps_words, b + 30),
                exp_f64(id),
                "ps f64 own ({px},{py})"
            );
            assert_eq!(
                read_u64(&ps_words, b + 32),
                read_u64(&ps_words, b + 34),
                "ps f64 wave_at == wave_first ({px},{py})"
            );

            // Identify the exact source pixel matching `first_lane` and all 4 wave_first values.
            let matched_fid = (0..PS_COUNT as u32).find(|&cand| {
                let cb = (cand as usize) * STRIDE_WORDS;
                ps_words[cb] == first_lane
                    && ps_words[b + 4] == exp_f16x2(cand)
                    && ps_words[b + 11] == exp_u16x2(cand)
                    && read_u64(&ps_words, b + 20) == exp_u64(cand)
                    && read_u64(&ps_words, b + 34) == exp_f64(cand)
            });
            assert!(
                matched_fid.is_some(),
                "ps ({px},{py}) wave_first (lane={first_lane}) did not match any active pixel across all 4 types"
            );

            // Quad neighbor checks (exact across all 4 quads)
            assert_eq!(
                ps_words[b + 5],
                exp_f16x2(qx_id),
                "ps f16x2 quad_x ({px},{py})"
            );
            assert_eq!(
                ps_words[b + 6],
                exp_f16x2(qy_id),
                "ps f16x2 quad_y ({px},{py})"
            );
            assert_eq!(
                ps_words[b + 7],
                exp_f16x2(qd_id),
                "ps f16x2 quad_diag ({px},{py})"
            );
            assert_eq!(
                ps_words[b + 8],
                exp_f16x2(qa_id),
                "ps f16x2 quad_at ({px},{py})"
            );

            assert_eq!(
                ps_words[b + 12],
                exp_u16x2(qx_id),
                "ps u16x2 quad_x ({px},{py})"
            );
            assert_eq!(
                ps_words[b + 13],
                exp_u16x2(qy_id),
                "ps u16x2 quad_y ({px},{py})"
            );
            assert_eq!(
                ps_words[b + 14],
                exp_u16x2(qd_id),
                "ps u16x2 quad_diag ({px},{py})"
            );
            assert_eq!(
                ps_words[b + 15],
                exp_u16x2(qa_id),
                "ps u16x2 quad_at ({px},{py})"
            );

            assert_eq!(
                read_u64(&ps_words, b + 22),
                exp_u64(qx_id),
                "ps u64 quad_x ({px},{py})"
            );
            assert_eq!(
                read_u64(&ps_words, b + 24),
                exp_u64(qy_id),
                "ps u64 quad_y ({px},{py})"
            );
            assert_eq!(
                read_u64(&ps_words, b + 26),
                exp_u64(qd_id),
                "ps u64 quad_diag ({px},{py})"
            );
            assert_eq!(
                read_u64(&ps_words, b + 28),
                exp_u64(qa_id),
                "ps u64 quad_at ({px},{py})"
            );

            assert_eq!(
                read_u64(&ps_words, b + 36),
                exp_f64(qx_id),
                "ps f64 quad_x ({px},{py})"
            );
            assert_eq!(
                read_u64(&ps_words, b + 38),
                exp_f64(qy_id),
                "ps f64 quad_y ({px},{py})"
            );
            assert_eq!(
                read_u64(&ps_words, b + 40),
                exp_f64(qd_id),
                "ps f64 quad_diag ({px},{py})"
            );
            assert_eq!(
                read_u64(&ps_words, b + 42),
                exp_f64(qa_id),
                "ps f64 quad_at ({px},{py})"
            );
        }
    }

    eprintln!(
        "[entry487::wave_quad_16_64] PASS adapter={} cs_lanes={CS_COUNT} ps_pixels={PS_COUNT} types=float16_t2,uint16_t2,uint64_t,double",
        env.adapter_name
    );
}

// ============================================================================
// Test 4: Counted DrawIndexedIndirect with BaseVertex & StartInstance
// ============================================================================

#[test]
fn entry487_multi_draw_indexed_indirect_counted_base_vertex_gpu_e2e() {
    let Some(mut env) = init_env("indirect_counted_bv") else {
        return;
    };
    let w = 64u32;
    let h = 64u32;
    let row_pitch = align_up_u32(w * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = (row_pitch * h) as usize;

    let vs_hlsl = r#"
struct VsIn {
    float2 pos : POSITION;
    float2 tag : TEXCOORD0;
    uint vid : SV_VertexID;
    uint iid : SV_InstanceID;
};
struct VsOut {
    float4 pos : SV_Position;
    nointerpolation float4 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 0.0, 1.0);
    // Encode BaseVertex vertex tag (R), SV_VertexID (G), SV_InstanceID (B).
    o.col = float4(
        input.tag.x / 255.0,
        (float)input.vid / 255.0,
        (float)input.iid / 255.0,
        1.0
    );
    return o;
}
"#;
    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    nointerpolation float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let (vs_spv, vs_bind) = compile_hlsl_stage("e487_ind_vs", vs_hlsl, "main", "vs_6_6", 0);
    let (ps_spv, ps_bind) = compile_hlsl_stage(
        "e487_ind_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let bindings = merge_bindings(&[convert_bindings(&vs_bind), convert_bindings(&ps_bind)]);

    let mut pso = default_gfx_pso(
        487_401,
        vs_spv,
        ps_spv,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        bindings,
    );
    pso.vs_inputs = vec![
        ("POSITION".to_string(), 0, 0),
        ("TEXCOORD".to_string(), 0, 1),
    ];
    pso.input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 8,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    // 4 disjoint quads in the vertex buffer (base vertex 0, 4, 8, 12).
    // D3D12 clip-space is +Y up (executor applies negative viewport height flip).
    let mut verts: Vec<f32> = Vec::new();
    let mut push_quad = |x0: f32, y0: f32, x1: f32, y1: f32, tag: f32| {
        for &(x, y) in &[(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
            verts.extend_from_slice(&[x, y, tag, 0.0]);
        }
    };
    push_quad(-1.0, -1.0, 0.0, 0.0, 40.0); // base_vertex = 0 (bottom-left: screen y=48)
    push_quad(0.0, -1.0, 1.0, 0.0, 120.0); // base_vertex = 4 (bottom-right: screen y=48)
    push_quad(-1.0, 0.0, 0.0, 1.0, 200.0); // base_vertex = 8 (top-left: screen y=16, clamped!)
    push_quad(0.0, 0.0, 1.0, 1.0, 240.0); // base_vertex = 12 (top-right: screen y=16, clamped!)

    let mut vb_bytes = Vec::with_capacity(verts.len() * 4);
    for &f in &verts {
        vb_bytes.extend_from_slice(&f.to_le_bytes());
    }
    let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let ib_bytes = u32_bytes(&indices);

    // D3D12_DRAW_INDEXED_ARGUMENTS: (index_count, instance_count, first_index, vertex_offset, first_instance)
    let args: [u32; 20] = [
        6, 1, 0, 0, 10, // draw 0: base_vertex=0, start_instance=10 (quadrant 0)
        6, 1, 0, 4, 20, // draw 1: base_vertex=4, start_instance=20 (quadrant 1)
        6, 1, 0, 8, 30, // draw 2: CLAMPED by count buffer = 2
        6, 1, 0, 12, 40, // draw 3: CLAMPED by count buffer = 2
    ];
    let arg_bytes = u32_bytes(&args);
    let count_bytes = u32_bytes(&[2u32, 0, 0, 0]);

    let vb_id = 487_410u64;
    let ib_id = 487_411u64;
    let arg_id = 487_412u64;
    let cnt_id = 487_413u64;
    let rt_id = 487_414u64;
    let rb_id = 487_415u64;

    let resources = vec![
        buf_spec(vb_id, vb_bytes.len() as u64, true, false),
        buf_spec(ib_id, ib_bytes.len() as u64, true, false),
        buf_spec(arg_id, arg_bytes.len() as u64, true, false),
        buf_spec(cnt_id, count_bytes.len() as u64, true, false),
        tex2d_spec(rt_id, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buf_spec(rb_id, rb_bytes as u64, false, true),
    ];
    let uploads = [
        (vb_id, vb_bytes),
        (ib_id, ib_bytes),
        (arg_id, arg_bytes),
        (cnt_id, count_bytes),
    ];
    let cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(vb_id, 0, 16)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((ib_id, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: 487_401,
            bindings: Vec::new(),
            arg_buf_id: arg_id,
            arg_offset: 0,
            count_buf_id: Some(cnt_id),
            count_offset: 0,
            max_count: 4,
            stride: 20,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, b)| (*id, b.as_slice())).collect();
    env.exec
        .execute_batch(
            &resources,
            &upload_refs,
            &[(rb_id, rb_bytes)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch indirect_counted_bv");

    let raw = env
        .exec
        .readback_buffer_bytes_wait(rb_id, rb_bytes)
        .expect("readback rt");
    let px = |x: u32, y: u32| -> (u8, u8, u8, u8) {
        let off = (y * row_pitch + x * 4) as usize;
        (raw[off], raw[off + 1], raw[off + 2], raw[off + 3])
    };

    let q0 = px(16, 48); // bottom-left
    let q1 = px(48, 48); // bottom-right
    let q2 = px(16, 16); // top-left (clamped)
    let q3 = px(48, 16); // top-right (clamped)

    // Note: in Vulkan, `nointerpolation` flat-shading uses the provoking vertex (index 2 or 3 for triangle (0,1,2)/(0,2,3)).
    // Check that tag (R) and instance ID (B) match exact values, and SV_VertexID (G) equals base_vertex + provoking_local_idx.
    assert_eq!(q0.0, 40, "q0 base_vertex tag mismatch: {q0:?}");
    assert!(
        q0.1 == 2 || q0.1 == 0 || q0.1 == 3,
        "q0 SV_VertexID expected in {{0,2,3}} (base=0), got {q0:?}"
    );
    assert_eq!(q0.2, 10, "q0 SV_InstanceID mismatch: {q0:?}");
    assert_eq!(q0.3, 255);

    assert_eq!(q1.0, 120, "q1 base_vertex tag mismatch: {q1:?}");
    assert!(
        q1.1 == 6 || q1.1 == 4 || q1.1 == 7,
        "q1 SV_VertexID expected in {{4,6,7}} (base=4), got {q1:?}"
    );
    assert_eq!(q1.2, 20, "q1 SV_InstanceID mismatch: {q1:?}");
    assert_eq!(q1.3, 255);

    // Count buffer = 2 must clamp draws 2 and 3 to exact clear color.
    assert_eq!(
        q2,
        (0, 0, 0, 255),
        "q2 must be clamped away by count=2, got {q2:?}"
    );
    assert_eq!(
        q3,
        (0, 0, 0, 255),
        "q3 must be clamped away by count=2, got {q3:?}"
    );

    eprintln!(
        "[entry487::indirect_counted_bv] PASS adapter={} q0={q0:?} q1={q1:?} q2={q2:?} q3={q3:?}",
        env.adapter_name
    );
}
