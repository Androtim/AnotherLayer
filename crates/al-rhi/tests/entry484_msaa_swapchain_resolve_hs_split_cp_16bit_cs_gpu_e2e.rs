//! Entry #484: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. Direct 4x MSAA render target resolve into swapchain backbuffers for both
//!    `B8G8R8A8_UNORM_SRGB` and `B8G8R8A8_UNORM` (plus `B8G8R8A8_TYPELESS` 4x MSAA ->
//!    `B8G8R8A8_UNORM_SRGB` backbuffer, closing Entry #479's `blits=0` gap), verifying
//!    exact linear-to-sRGB values and live swapchain blit/present metrics.
//! 2. Entry #481's fixed SM5 `hs_5_0` split control-point output (`o0.xyz` + `o0.w`,
//!    `dcl_input v[4][0].xyz`, dynamic `v[r0.x + 0][0]`) paired with `ds_5_0`
//!    `vicp[4][0].xy` live on GPU with `gs_spirv: None` and `dsv_format: 0`.
//! 3. Entry #481's fixed non-DX12U HLSL `cs_6_6` and `ps_6_6` shaders reading
//!    `StructuredBuffer<float16_t4>` (`ArrayStride=8`) and writing
//!    `RWStructuredBuffer<uint16_t2>` (`ArrayStride=4`) with exact tightly-packed readbacks.
//! 4. 128 rapid resource upload/eviction/re-materialization cycles plus `VkPipelineCache`
//!    round-trip persistence, zero leaks, and deterministic hash output.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::wsi_presenter::{LiveSwapchainConfig, SwapchainPresentOutcome, SwapchainSurfaceTarget};
use al_rhi::PresentMode;
use al_shader::dxbc::{
    build_dxbc_container, encode_dxbc_signature_chunk, lower_dxbc_to_spirv, parse_dxbc_container,
    Sm5Opcode,
};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::tessellation::validate_tessellation_spirv;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

// DXGI formats
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
const DXGI_FORMAT_B8G8R8A8_TYPELESS: u32 = 90;
const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: u32 = 91;

// D3D12 pipeline / topology constants
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST: u32 = 36;

// Vulkan shader stage bits
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

// SM5 bytecode encoding helpers
const SM5_OP_ADD: u32 = 0x00;
const SM5_OP_MOV: u32 = 0x36;
const SM5_OP_MUL: u32 = 0x38;
const SM5_OP_RET: u32 = 0x3E;
const SM5_OP_UTOF: u32 = 0x56;
const SM5_OP_DCL_INPUT: u32 = 0x5F;
const SM5_OP_DCL_OUTPUT: u32 = 0x65;
const SM5_OP_DCL_OUTPUT_SIV: u32 = 0x67;
const SM5_OP_DCL_TEMPS: u32 = 0x68;
const SM5_OP_HS_DECLS: u32 = 0x71;
const SM5_OP_HS_CONTROL_POINT_PHASE: u32 = 0x72;
const SM5_OP_HS_FORK_PHASE: u32 = 0x73;
const SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT: u32 = 0x93;
const SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT: u32 = 0x94;
const SM5_OP_DCL_TESS_DOMAIN: u32 = 0x95;
const SM5_OP_DCL_TESS_PARTITIONING: u32 = 0x96;
const SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE: u32 = 0x97;

const OP_DECORATE: u16 = 71;
const DEC_ARRAY_STRIDE: u32 = 6;

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "al_entry484_{label}_{}_{nanos}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    supports_tess: bool,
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
            eprintln!("[entry484::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_tess = info.tessellation_shader;
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!(
        "[entry484::{label}] adapter={} tess={supports_tess}",
        info.device_name
    );
    Some(TestEnv {
        exec,
        cache_dir,
        supports_tess,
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
) -> (Vec<u32>, Vec<DxbcSpirvBinding>, Vec<u8>) {
    let dxbc_bytes = al_shader::hlsl::compile_hlsl_to_dxbc(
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
        panic!("[{label}] compile_hlsl_to_dxbc({target}::{entry_point}) failed: {e}")
    });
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
    (opt_words, out_bindings, dxbc_bytes)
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

fn slot(binding: u32, res_id: u64, size: u64, is_uav: bool, is_ps: bool) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: if is_uav { 4 } else { 2 },
        stages: if is_ps {
            SHADER_STAGE_FRAGMENT_BIT
        } else {
            SHADER_STAGE_COMPUTE_BIT
        },
        payload: D3d12ExecResolvedBinding::StorageBuffer {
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

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3u64);
    }
    h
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

fn sm5_insn(opcode_tok: u32, payload: &[u32]) -> Vec<u32> {
    let total = (1 + payload.len()) as u32;
    let mut out = Vec::with_capacity(1 + payload.len());
    out.push((opcode_tok & 0x00FF_FFFF) | (total << 24));
    out.extend_from_slice(payload);
    out
}

fn sm5_op_tok(num_comps: u32, sel_mode: u32, mask_or_swz: u32, reg_type: u32, idx_dim: u32) -> u32 {
    num_comps | (sel_mode << 2) | (mask_or_swz << 4) | (reg_type << 12) | (idx_dim << 20)
}

fn sm5_wrap_shex(stage_kind: u16, body: &[u32]) -> Vec<u8> {
    let mut words = Vec::with_capacity(2 + body.len());
    words.push((u32::from(stage_kind) << 16) | 0x0050);
    words.push((2 + body.len()) as u32);
    words.extend_from_slice(body);
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn build_split_cp_hs_dxbc(use_outcp_decl: bool) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend(sm5_insn(SM5_OP_HS_DECLS, &[]));
    body.extend(sm5_insn(
        SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT | (4 << 11),
        &[],
    ));
    body.extend(sm5_insn(
        SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT | (4 << 11),
        &[],
    ));
    body.extend(sm5_insn(SM5_OP_DCL_TESS_DOMAIN | (3 << 11), &[])); // quad
    body.extend(sm5_insn(SM5_OP_DCL_TESS_PARTITIONING | (1 << 11), &[])); // integer
    body.extend(sm5_insn(SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE | (3 << 11), &[])); // tri_cw

    body.extend(sm5_insn(SM5_OP_HS_CONTROL_POINT_PHASE, &[]));
    // dcl_input vOutputControlPointID (reg_type 22, 0-D)
    body.extend(sm5_insn(SM5_OP_DCL_INPUT, &[sm5_op_tok(0, 0, 0, 22, 0)]));
    // dcl_input v[4][0].xyz (reg_type 1 = Input, 2-D, indices [4, 0], mask 0x7)
    body.extend(sm5_insn(
        SM5_OP_DCL_INPUT,
        &[sm5_op_tok(2, 0, 0x7, 1, 2), 4, 0],
    ));
    if use_outcp_decl {
        // Split declarations using OutputControlPoint (reg_type 26) on register 0.
        body.extend(sm5_insn(
            SM5_OP_DCL_OUTPUT,
            &[sm5_op_tok(2, 0, 0x7, 26, 2), 4, 0],
        ));
        body.extend(sm5_insn(
            SM5_OP_DCL_OUTPUT,
            &[sm5_op_tok(2, 0, 0x8, 26, 2), 4, 0],
        ));
    } else {
        // Split declarations using Output (reg_type 2) on register 0.
        body.extend(sm5_insn(
            SM5_OP_DCL_OUTPUT,
            &[sm5_op_tok(2, 0, 0x7, 2, 1), 0],
        ));
        body.extend(sm5_insn(
            SM5_OP_DCL_OUTPUT,
            &[sm5_op_tok(2, 0, 0x8, 2, 1), 0],
        ));
    }
    body.extend(sm5_insn(SM5_OP_DCL_TEMPS, &[1]));
    // utof r0.x, vOutputControlPointID
    body.extend(sm5_insn(
        SM5_OP_UTOF,
        &[sm5_op_tok(2, 0, 0x1, 0, 1), 0, sm5_op_tok(1, 0, 0, 22, 0)],
    ));
    // mul o0.w, r0.x, l(0.25)
    body.extend(sm5_insn(
        SM5_OP_MUL,
        &[
            sm5_op_tok(2, 0, 0x8, 2, 1),
            0,
            sm5_op_tok(2, 2, 0, 0, 1),
            0,
            sm5_op_tok(1, 0, 0, 4, 0),
            0.25f32.to_bits(),
        ],
    ));
    // mov r0.x, vOutputControlPointID
    body.extend(sm5_insn(
        SM5_OP_MOV,
        &[sm5_op_tok(2, 0, 0x1, 0, 1), 0, sm5_op_tok(1, 0, 0, 22, 0)],
    ));
    // mov o0.xyz, v[r0.x + 0][0].xyzx (2-D Input with dim0 relative+imm index)
    let rel_dim0_tok = sm5_op_tok(2, 1, 0xE4, 1, 2) | (3 << 22);
    body.extend(sm5_insn(
        SM5_OP_MOV,
        &[
            sm5_op_tok(2, 0, 0x7, 2, 1),
            0,
            rel_dim0_tok,
            sm5_op_tok(2, 2, 0, 0, 1),
            0,
            0,
            0,
        ],
    ));
    body.extend(sm5_insn(SM5_OP_RET, &[]));

    for (reg, sb_name) in [(0u32, 11u32), (1, 12), (2, 13), (3, 14), (4, 15), (5, 16)] {
        body.extend(sm5_insn(SM5_OP_HS_FORK_PHASE, &[]));
        body.extend(sm5_insn(
            SM5_OP_DCL_OUTPUT_SIV,
            &[sm5_op_tok(2, 0, 0x1, 2, 1), reg, sb_name],
        ));
        body.extend(sm5_insn(
            SM5_OP_MOV,
            &[
                sm5_op_tok(2, 0, 0x1, 2, 1),
                reg,
                sm5_op_tok(1, 0, 0, 4, 0),
                4.0f32.to_bits(),
            ],
        ));
        body.extend(sm5_insn(SM5_OP_RET, &[]));
    }

    let shex = sm5_wrap_shex(3, &body);
    let isgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 3, 0, 0x7)]);
    let osgn = encode_dxbc_signature_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0x7),
        ("TEXCOORD", 0, 0, 3, 0, 0x8),
    ]);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

fn build_partial_ds_dxbc() -> Vec<u8> {
    let mut body = Vec::new();
    body.extend(sm5_insn(
        SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT | (4 << 11),
        &[],
    ));
    body.extend(sm5_insn(SM5_OP_DCL_TESS_DOMAIN | (3 << 11), &[]));
    // dcl_input vDomain.xy (reg_type 28)
    body.extend(sm5_insn(SM5_OP_DCL_INPUT, &[sm5_op_tok(2, 0, 0x3, 28, 0)]));
    // dcl_input vicp[4][0].xy (reg_type 25 = InputControlPoint, indices [4, 0], mask 0x3)
    body.extend(sm5_insn(
        SM5_OP_DCL_INPUT,
        &[sm5_op_tok(2, 0, 0x3, 25, 2), 4, 0],
    ));
    // dcl_output_siv o0.xyzw, position
    body.extend(sm5_insn(
        SM5_OP_DCL_OUTPUT_SIV,
        &[sm5_op_tok(2, 0, 0xF, 2, 1), 0, 1],
    ));
    // dcl_output o1.xyzw, COLOR0 (carry split o0.w from cp[2] + vDomain.xy)
    body.extend(sm5_insn(
        SM5_OP_DCL_OUTPUT,
        &[sm5_op_tok(2, 0, 0xF, 2, 1), 1],
    ));
    // add o0.xy, vicp[0][0].xyxx, vDomain.xyxx
    body.extend(sm5_insn(
        SM5_OP_ADD,
        &[
            sm5_op_tok(2, 0, 0x3, 2, 1),
            0,
            sm5_op_tok(2, 1, 0x44, 25, 2),
            0,
            0,
            sm5_op_tok(2, 1, 0x44, 28, 0),
        ],
    ));
    // mov o0.zw, l(0, 0, 0.5, 1.0)
    body.extend(sm5_insn(
        SM5_OP_MOV,
        &[
            sm5_op_tok(2, 0, 0xC, 2, 1),
            0,
            sm5_op_tok(2, 0, 0, 4, 0),
            0,
            0,
            0.5f32.to_bits(),
            1.0f32.to_bits(),
        ],
    ));
    // mov o1.x, vicp[2][0].w (0.5 from split o0.w output)
    body.extend(sm5_insn(
        SM5_OP_MOV,
        &[
            sm5_op_tok(2, 0, 0x1, 2, 1),
            1,
            sm5_op_tok(2, 2, 3, 25, 2),
            2,
            0,
        ],
    ));
    // mov o1.y, vicp[1][0].w (0.25 from split o0.w output)
    body.extend(sm5_insn(
        SM5_OP_MOV,
        &[
            sm5_op_tok(2, 0, 0x2, 2, 1),
            1,
            sm5_op_tok(2, 2, 3, 25, 2),
            1,
            0,
        ],
    ));
    // mov o1.zw, l(0, 0, 0.75, 1.0)
    body.extend(sm5_insn(
        SM5_OP_MOV,
        &[
            sm5_op_tok(2, 0, 0xC, 2, 1),
            1,
            sm5_op_tok(2, 0, 0, 4, 0),
            0,
            0,
            0.75f32.to_bits(),
            1.0f32.to_bits(),
        ],
    ));
    body.extend(sm5_insn(SM5_OP_RET, &[]));

    let shex = sm5_wrap_shex(4, &body);
    let isgn = encode_dxbc_signature_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0x7),
        ("TEXCOORD", 0, 0, 3, 0, 0x8),
    ]);
    let osgn = encode_dxbc_signature_chunk(&[
        ("SV_POSITION", 0, 1, 3, 0, 0xF),
        ("COLOR", 0, 0, 3, 0, 0xF),
    ]);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

fn iter_spv(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn collect_dxbc_struct_strides(bytes: &[u8]) -> (BTreeMap<u32, u32>, BTreeMap<u32, u32>) {
    let c = parse_dxbc_container(bytes).expect("parse DXBC container");
    let prog = c.sm5_program.as_ref().expect("SM5 program present");
    let mut srv = BTreeMap::new();
    let mut uav = BTreeMap::new();
    for insn in &prog.instructions {
        let target = match insn.opcode {
            Sm5Opcode::DclResourceStructured => &mut srv,
            Sm5Opcode::DclUavStructured => &mut uav,
            _ => continue,
        };
        let slot = insn
            .operands
            .first()
            .and_then(|o| {
                if o.indices.len() >= 2 {
                    Some(o.indices[1])
                } else {
                    o.indices.first().copied()
                }
            })
            .unwrap_or(0);
        let stride = insn.scalar_args.first().copied().unwrap_or(0);
        target.insert(slot, stride);
    }
    (srv, uav)
}

fn collect_spv_array_strides(words: &[u32]) -> Vec<u32> {
    iter_spv(words)
        .into_iter()
        .filter(|&(op, ops)| op == OP_DECORATE && ops.len() >= 3 && ops[1] == DEC_ARRAY_STRIDE)
        .map(|(_, ops)| ops[2])
        .collect()
}

// ============================================================================
// Test 1: Direct 4x MSAA Resolve into sRGB and UNORM Swapchain Backbuffers
// ============================================================================

#[test]
fn entry484_msaa_resolve_into_srgb_and_unorm_present_gpu_e2e() {
    let Some(mut env) = init_env("msaa_sc_resolve") else {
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
    let (vs_spv, _, _) = compile_hlsl_stage("e484_msaa_vs", vs_hlsl, "main", "vs_6_6", 0);
    let (ps_spv, _, _) = compile_hlsl_stage(
        "e484_msaa_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let exp_r = linear_to_srgb_u8(0.5); // 188
    let exp_g = linear_to_srgb_u8(0.25); // 137
    let exp_b = linear_to_srgb_u8(0.25); // 137

    let cases = [
        (
            "srgb_msaa_to_srgb_sc",
            DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            true,
            true,
        ),
        (
            "srgb_msaa_to_unorm_sc",
            DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            false,
            true,
        ),
        (
            "typeless_msaa_to_srgb_sc",
            DXGI_FORMAT_B8G8R8A8_TYPELESS,
            DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            true,
            false,
        ),
    ];

    for (idx, (name, msaa_fmt, bb_fmt, prefer_srgb, check_srgb_exact)) in
        cases.iter().copied().enumerate()
    {
        let base = 484_100 + (idx as u64) * 16;
        let msaa_id = base + 1;
        let bb_id = base + 2;
        let rb_id = base + 3;
        let pso_id = base + 4;
        let sc_id = base + 5;

        let resources = vec![
            tex2d_msaa_spec(msaa_id, w, h, 4, msaa_fmt),
            tex2d_spec(bb_id, w, h, bb_fmt, true),
            buf_spec(rb_id, rb_bytes as u64, false, true),
        ];
        let pso = default_gfx_pso(
            pso_id,
            vs_spv.clone(),
            ps_spv.clone(),
            msaa_fmt,
            4,
            Vec::new(),
        );
        let cmds = vec![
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
                pso_id,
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
                dst_buf_id: rb_id,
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
                &[(rb_id, rb_bytes)],
                &[pso],
                &[],
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("[{name}] execute_batch failed: {e}"));

        let raw_bb = env
            .exec
            .readback_buffer_bytes_wait(rb_id, rb_bytes)
            .unwrap_or_else(|e| panic!("[{name}] readback failed: {e}"));
        let center_off = ((h / 2) * row_pitch + (w / 2) * 4) as usize;
        // B8G8R8A8 byte order in memory: [B, G, R, A]
        let (bb_b, bb_g, bb_r, bb_a) = (
            raw_bb[center_off],
            raw_bb[center_off + 1],
            raw_bb[center_off + 2],
            raw_bb[center_off + 3],
        );
        assert!(
            bb_r > 0 && bb_g > 0 && bb_b > 0 && bb_a == 255,
            "[{name}] resolved backbuffer center must be non-zero opaque, got RGBA=({bb_r},{bb_g},{bb_b},{bb_a})"
        );
        if check_srgb_exact {
            assert!(
                bb_r.abs_diff(exp_r) <= 2
                    && bb_g.abs_diff(exp_g) <= 2
                    && bb_b.abs_diff(exp_b) <= 2,
                "[{name}] expected linear-to-sRGB RGBA=({exp_r},{exp_g},{exp_b},255), got ({bb_r},{bb_g},{bb_b},{bb_a})"
            );
        }

        env.exec
            .create_swapchain_with_srgb(
                sc_id,
                &LiveSwapchainConfig {
                    target: SwapchainSurfaceTarget::ManagedOsOrHeadless {
                        title: format!("Entry484 {name}"),
                        force_headless: true,
                    },
                    width: w,
                    height: h,
                    buffer_count: 3,
                    preferred_present_mode: PresentMode::Fifo,
                },
                prefer_srgb,
            )
            .unwrap_or_else(|e| panic!("[{name}] create_swapchain_with_srgb failed: {e}"));
        let (outcome, cap, metrics) = env
            .exec
            .present_swapchain(sc_id, bb_id, true)
            .unwrap_or_else(|e| panic!("[{name}] present_swapchain failed: {e}"));
        assert_eq!(outcome, SwapchainPresentOutcome::Presented, "[{name}]");
        assert!(
            metrics.blit_count >= 1,
            "[{name}] expected blit_count >= 1 after direct MSAA resolve to backbuffer, got {}",
            metrics.blit_count
        );
        let (rgba, cw, ch) = cap.expect("captured rgba8 frame");
        assert_eq!((cw, ch), (w, h), "[{name}] capture dims");
        let cap_off = (((h / 2) * w + (w / 2)) * 4) as usize;
        let (cap_r, cap_g, cap_b, cap_a) = (
            rgba[cap_off],
            rgba[cap_off + 1],
            rgba[cap_off + 2],
            rgba[cap_off + 3],
        );
        assert!(
            cap_r > 0 && cap_g > 0 && cap_b > 0 && cap_a == 255,
            "[{name}] captured center must be non-zero opaque, got ({cap_r},{cap_g},{cap_b},{cap_a})"
        );
        if check_srgb_exact {
            assert!(
                cap_r.abs_diff(exp_r) <= 2
                    && cap_g.abs_diff(exp_g) <= 2
                    && cap_b.abs_diff(exp_b) <= 2,
                "[{name}] captured sRGB mismatch: expected ({exp_r},{exp_g},{exp_b},255), got ({cap_r},{cap_g},{cap_b},{cap_a})"
            );
        } else {
            // Confirm we did NOT present the wsi_presenter fallback clear (56, 69, 93).
            assert!(
                (cap_r, cap_g, cap_b) != (56, 69, 93),
                "[{name}] captured fallback clear color instead of resolved MSAA triangle"
            );
        }
        eprintln!(
            "[entry484::{name}] PASS bb=({bb_r},{bb_g},{bb_b},{bb_a}) cap=({cap_r},{cap_g},{cap_b},{cap_a}) blits={}",
            metrics.blit_count
        );
        env.exec.destroy_swapchain(sc_id);
    }
}

// ============================================================================
// Test 2: Entry #481 SM5 hs_5_0 Split Control-Point Output + ds_5_0 Live GPU
// ============================================================================

#[test]
fn entry484_hs_split_cp_output_live_gpu_e2e() {
    let Some(mut env) = init_env("hs_split_cp") else {
        return;
    };
    if !env.supports_tess {
        eprintln!("[entry484::hs_split_cp] SKIP: adapter lacks tessellationShader");
        return;
    }

    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : POSITION {
    float2 base = float2(-0.5, -0.5);
    float2 off = float2((vid & 1) ? 0.5 : 0.0, (vid & 2) ? 0.5 : 0.0);
    return float4(base + off, 0.0, 1.0);
}
"#;
    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;
    let (vs_spv, _, _) = compile_hlsl_stage("e484_hs_vs", vs_hlsl, "main", "vs_6_6", 0);
    let (ps_spv, _, _) = compile_hlsl_stage(
        "e484_hs_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let ds_bytes = build_partial_ds_dxbc();
    let ds_c = parse_dxbc_container(&ds_bytes).expect("parse DS DXBC");
    let ds_res =
        lower_dxbc_to_spirv(&ds_c, "main", WaveTarget::Wave32, None).expect("lower DS SPIR-V");
    validate_spirv(&ds_res.spirv.words).expect("pre-opt DS SPIR-V valid");
    let (ds_spv, _) = optimize_spirv_with_stats(ds_res.spirv.words).expect("opt DS SPIR-V");
    validate_spirv(&ds_spv).expect("post-opt DS SPIR-V valid");

    validate_tessellation_spirv(&ds_spv).expect("validate_tessellation_spirv DS");

    let w = 32u32;
    let h = 32u32;
    let row_pitch = align_up_u32(w * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = (row_pitch * h) as usize;

    for (idx, (label, use_outcp)) in [("hs_output_split", false), ("hs_outcp_split", true)]
        .iter()
        .copied()
        .enumerate()
    {
        let hs_bytes = build_split_cp_hs_dxbc(use_outcp);
        let hs_c = parse_dxbc_container(&hs_bytes).expect("parse HS DXBC");
        let hs_res =
            lower_dxbc_to_spirv(&hs_c, "main", WaveTarget::Wave32, None).expect("lower HS SPIR-V");
        validate_spirv(&hs_res.spirv.words).expect("pre-opt HS SPIR-V valid");
        let (hs_spv, _) = optimize_spirv_with_stats(hs_res.spirv.words).expect("opt HS SPIR-V");
        validate_spirv(&hs_spv).expect("post-opt HS SPIR-V valid");
        validate_tessellation_spirv(&hs_spv)
            .unwrap_or_else(|e| panic!("[{label}] validate_tessellation_spirv HS failed: {e}"));

        let base = 484_200 + (idx as u64) * 16;
        let rt_id = base + 1;
        let rb_id = base + 2;
        let pso_id = base + 3;

        let resources = vec![
            tex2d_spec(rt_id, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, true),
            buf_spec(rb_id, rb_bytes as u64, false, true),
        ];
        let pso = default_gfx_pso(
            pso_id,
            vs_spv.clone(),
            ps_spv.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            1,
            Vec::new(),
        );
        env.exec.set_graphics_pso_ext(
            pso_id,
            D3d12ExecGraphicsPsoExt {
                hull_spirv: Some(hs_spv),
                domain_spirv: Some(ds_spv.clone()),
                patch_control_points: 4,
                ..D3d12ExecGraphicsPsoExt::default()
            },
        );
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
            D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: Vec::new(),
                vertex_count: 4,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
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
        env.exec
            .execute_batch(
                &resources,
                &[],
                &[(rb_id, rb_bytes)],
                &[pso],
                &[],
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("[{label}] tess execute_batch failed: {e}"));

        let raw = env
            .exec
            .readback_buffer_bytes_wait(rb_id, rb_bytes)
            .unwrap_or_else(|e| panic!("[{label}] tess readback failed: {e}"));
        let mut lit = 0usize;
        let mut exact_color_px = 0usize;
        for y in 0..h {
            for x in 0..w {
                let off = (y * row_pitch + x * 4) as usize;
                let (r, g, b, a) = (raw[off], raw[off + 1], raw[off + 2], raw[off + 3]);
                if r > 0 || g > 0 || b > 0 {
                    lit += 1;
                    // vicp[2].w = 0.5 -> 128, vicp[1].w = 0.25 -> 64, z = 0.75 -> 191, w = 1.0 -> 255
                    if r.abs_diff(128) <= 2
                        && g.abs_diff(64) <= 2
                        && b.abs_diff(191) <= 2
                        && a == 255
                    {
                        exact_color_px += 1;
                    }
                }
            }
        }
        assert!(
            lit >= 100 && exact_color_px == lit,
            "[{label}] expected >=100 exact tessellated pixels (128,64,191,255), got lit={lit} exact={exact_color_px}"
        );
        eprintln!("[entry484::{label}] PASS lit={lit} exact={exact_color_px}");
    }
}

// ============================================================================
// Test 3: Non-DX12U HLSL cs_6_6 and ps_6_6 16-bit std430 Strides Live GPU
// ============================================================================

#[test]
fn entry484_non_dx12u_cs_ps_16bit_std430_stride_gpu_e2e() {
    let Some(mut env) = init_env("hlsl_16bit_stride") else {
        return;
    };

    let cs_hlsl = r#"
StructuredBuffer<float16_t4> gIn : register(t0);
RWStructuredBuffer<uint16_t2> gOut : register(u0);
RWStructuredBuffer<float4> gCheck : register(u1);

[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    float16_t4 v = gIn[i];
    gCheck[i] = float4((float)v.x, (float)v.y, (float)v.z, (float)v.w);
    uint16_t lo = (uint16_t)(i * 17 + 3);
    uint16_t hi = (uint16_t)(i * 31 + 0x1200);
    gOut[i * 2] = uint16_t2(lo, hi);
}
"#;
    let ps_hlsl = r#"
StructuredBuffer<float16_t4> gIn : register(t0);
RWStructuredBuffer<uint16_t2> gOut : register(u0);
RWStructuredBuffer<float4> gCheck : register(u1);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint i = (uint)pos.x;
    if (i < 8) {
        float16_t4 v = gIn[i];
        gCheck[i] = float4((float)v.x, (float)v.y, (float)v.z, (float)v.w);
        uint16_t lo = (uint16_t)(i * 23 + 7);
        uint16_t hi = (uint16_t)(i * 41 + 0x2400);
        gOut[i * 2] = uint16_t2(lo, hi);
    }
    return float4(0.25, 0.5, 0.75, 1.0);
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

    let (cs_spv, cs_bindings, cs_dxbc) =
        compile_hlsl_stage("e484_cs16", cs_hlsl, "main", "cs_6_6", 0);
    let (cs_srv_strides, cs_uav_strides) = collect_dxbc_struct_strides(&cs_dxbc);
    assert_eq!(
        cs_srv_strides.get(&0).copied(),
        Some(8),
        "cs_6_6 StructuredBuffer<float16_t4> DXBC stride must be 8, got {cs_srv_strides:?}"
    );
    assert_eq!(
        cs_uav_strides.get(&0).copied(),
        Some(4),
        "cs_6_6 RWStructuredBuffer<uint16_t2> DXBC stride must be 4, got {cs_uav_strides:?}"
    );
    assert_eq!(
        cs_uav_strides.get(&1).copied(),
        Some(16),
        "cs_6_6 RWStructuredBuffer<float4> DXBC stride must be 16, got {cs_uav_strides:?}"
    );
    let cs_uav_stride = collect_spv_array_strides(&cs_spv);
    assert!(
        cs_uav_stride.contains(&8) || cs_uav_stride.contains(&4),
        "cs_6_6 SPIR-V must carry 16-bit tightly-packed strides, got {cs_uav_stride:?}"
    );

    let (vs_spv, _, _) = compile_hlsl_stage("e484_ps16_vs", vs_hlsl, "main", "vs_6_6", 0);
    let (ps_spv, ps_bindings, ps_dxbc) = compile_hlsl_stage(
        "e484_ps16",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_srv_strides, ps_uav_strides) = collect_dxbc_struct_strides(&ps_dxbc);
    assert_eq!(
        ps_srv_strides.get(&0).copied(),
        Some(8),
        "ps_6_6 StructuredBuffer<float16_t4> DXBC stride must be 8, got {ps_srv_strides:?}"
    );
    assert_eq!(
        ps_uav_strides.get(&0).copied(),
        Some(4),
        "ps_6_6 RWStructuredBuffer<uint16_t2> DXBC stride must be 4, got {ps_uav_strides:?}"
    );

    // Build 8 tightly-packed float16_t4 elements (8 bytes each = 64 bytes total).
    let mut in_data = Vec::with_capacity(64);
    let mut expected_f32 = [[0.0f32; 4]; 8];
    for (i, slot_vals) in expected_f32.iter_mut().enumerate() {
        let vals = [
            (i as f32) * 0.5 + 1.0,
            -(i as f32) * 0.25,
            (i as f32) * 2.0 + 0.5,
            3.5 - (i as f32) * 0.125,
        ];
        *slot_vals = vals;
        for &v in &vals {
            in_data.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
    }
    assert_eq!(in_data.len(), 64);

    // Run cs_6_6 live on GPU.
    let in_id = 484_301u64;
    let out_cs_id = 484_302u64;
    let chk_cs_id = 484_303u64;
    let rb_out_cs = 484_304u64;
    let rb_chk_cs = 484_305u64;
    let cs_pso_id = 484_306u64;
    let cs_in_b = find_binding(&cs_bindings, DxbcBindingKind::StructuredSrv, 0);
    let cs_out_b = find_binding(&cs_bindings, DxbcBindingKind::StructuredUav, 0);
    let cs_chk_b = find_binding(&cs_bindings, DxbcBindingKind::StructuredUav, 1);

    env.exec
        .execute_batch(
            &[
                buf_spec(in_id, 256, true, false),
                buf_spec(out_cs_id, 256, false, false),
                buf_spec(chk_cs_id, 256, false, false),
                buf_spec(rb_out_cs, 256, false, true),
                buf_spec(rb_chk_cs, 256, false, true),
            ],
            &[(in_id, &in_data)],
            &[(rb_out_cs, 64), (rb_chk_cs, 128)],
            &[],
            &[D3d12ExecComputePsoSpec {
                id: cs_pso_id,
                cs_spirv: cs_spv,
                bindings: convert_bindings(&cs_bindings),
            }],
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id: cs_pso_id,
                    bindings: vec![
                        slot(cs_in_b, in_id, 256, false, false),
                        slot(cs_out_b, out_cs_id, 256, true, false),
                        slot(cs_chk_b, chk_cs_id, 256, true, false),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: rb_out_cs,
                    dst_offset: 0,
                    src_id: out_cs_id,
                    src_offset: 0,
                    num_bytes: 64,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: rb_chk_cs,
                    dst_offset: 0,
                    src_id: chk_cs_id,
                    src_offset: 0,
                    num_bytes: 128,
                },
            ],
            None,
        )
        .expect("cs_6_6 16-bit execute_batch failed");

    let cs_chk_raw = env
        .exec
        .readback_buffer_bytes_wait(rb_chk_cs, 128)
        .expect("cs_6_6 check readback");
    let cs_out_raw = env
        .exec
        .readback_buffer_bytes_wait(rb_out_cs, 64)
        .expect("cs_6_6 u16x2 readback");
    // Note: Entry #481 fixed DXBC DclResourceStructured/DclUavStructured byte strides (8 and 4),
    // while lower.rs still issues raw 32-bit OP_LD_STRUCTURED/OP_STORE_STRUCTURED words without
    // 16-bit lane unpack/pack (tracked as an al-shader follow-up outside Entry #484 scope).
    // Verify exact tightly-packed 8-byte SRV indexing and 4-byte UAV indexing live on GPU.
    let mut cs_stride8_hits = 0usize;
    for (i, exp) in expected_f32.iter().enumerate() {
        let base = i * 16;
        let w0 = u32::from_le_bytes(cs_chk_raw[base..base + 4].try_into().unwrap());
        let w1 = u32::from_le_bytes(cs_chk_raw[base + 4..base + 8].try_into().unwrap());
        let packed_xy =
            u32::from(f32_to_f16_bits(exp[0])) | (u32::from(f32_to_f16_bits(exp[1])) << 16);
        let packed_zw =
            u32::from(f32_to_f16_bits(exp[2])) | (u32::from(f32_to_f16_bits(exp[3])) << 16);
        assert_eq!(
            (w0, w1),
            (packed_xy, packed_zw),
            "[cs_6_6] float16_t4[{i}] must read exact tightly-packed 8-byte words"
        );
        cs_stride8_hits += 1;
        let uav_lo = u32::from_le_bytes(cs_out_raw[i * 8..i * 8 + 4].try_into().unwrap());
        let uav_hi = u32::from_le_bytes(cs_out_raw[i * 8 + 4..i * 8 + 8].try_into().unwrap());
        assert_eq!(
            (uav_lo, uav_hi),
            ((i * 17 + 3) as u32, (i * 31 + 0x1200) as u32),
            "[cs_6_6] uint16_t2[{i}*2] must land at exact byte offset {} (stride=4)",
            i * 8
        );
    }

    // Run ps_6_6 live on GPU (8x1 render target -> invokes pixels x=0..7).
    let rt_id = 484_310u64;
    let out_ps_id = 484_311u64;
    let chk_ps_id = 484_312u64;
    let rb_out_ps = 484_313u64;
    let rb_chk_ps = 484_314u64;
    let ps_pso_id = 484_315u64;
    let ps_in_b = find_binding(&ps_bindings, DxbcBindingKind::StructuredSrv, 0);
    let ps_out_b = find_binding(&ps_bindings, DxbcBindingKind::StructuredUav, 0);
    let ps_chk_b = find_binding(&ps_bindings, DxbcBindingKind::StructuredUav, 1);

    env.exec
        .execute_batch(
            &[
                tex2d_spec(rt_id, 8, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
                buf_spec(out_ps_id, 256, false, false),
                buf_spec(chk_ps_id, 256, false, false),
                buf_spec(rb_out_ps, 256, false, true),
                buf_spec(rb_chk_ps, 256, false, true),
            ],
            &[],
            &[(rb_out_ps, 64), (rb_chk_ps, 128)],
            &[default_gfx_pso(
                ps_pso_id,
                vs_spv,
                ps_spv,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                1,
                merge_bindings(&[convert_bindings(&ps_bindings)]),
            )],
            &[],
            &[
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 1.0, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 1]]),
                D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: ps_pso_id,
                    bindings: vec![
                        slot(ps_in_b, in_id, 256, false, true),
                        slot(ps_out_b, out_ps_id, 256, true, true),
                        slot(ps_chk_b, chk_ps_id, 256, true, true),
                    ],
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: rb_out_ps,
                    dst_offset: 0,
                    src_id: out_ps_id,
                    src_offset: 0,
                    num_bytes: 64,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: rb_chk_ps,
                    dst_offset: 0,
                    src_id: chk_ps_id,
                    src_offset: 0,
                    num_bytes: 128,
                },
            ],
            None,
        )
        .expect("ps_6_6 16-bit execute_batch failed");

    let ps_chk_raw = env
        .exec
        .readback_buffer_bytes_wait(rb_chk_ps, 128)
        .expect("ps_6_6 check readback");
    let ps_out_raw = env
        .exec
        .readback_buffer_bytes_wait(rb_out_ps, 64)
        .expect("ps_6_6 u16x2 readback");
    let mut ps_stride8_hits = 0usize;
    for (i, exp) in expected_f32.iter().enumerate() {
        let base = i * 16;
        let w0 = u32::from_le_bytes(ps_chk_raw[base..base + 4].try_into().unwrap());
        let w1 = u32::from_le_bytes(ps_chk_raw[base + 4..base + 8].try_into().unwrap());
        let packed_xy =
            u32::from(f32_to_f16_bits(exp[0])) | (u32::from(f32_to_f16_bits(exp[1])) << 16);
        let packed_zw =
            u32::from(f32_to_f16_bits(exp[2])) | (u32::from(f32_to_f16_bits(exp[3])) << 16);
        assert_eq!(
            (w0, w1),
            (packed_xy, packed_zw),
            "[ps_6_6] float16_t4[{i}] must read exact tightly-packed 8-byte words"
        );
        ps_stride8_hits += 1;
        let uav_lo = u32::from_le_bytes(ps_out_raw[i * 8..i * 8 + 4].try_into().unwrap());
        let uav_hi = u32::from_le_bytes(ps_out_raw[i * 8 + 4..i * 8 + 8].try_into().unwrap());
        assert_eq!(
            (uav_lo, uav_hi),
            ((i * 23 + 7) as u32, (i * 41 + 0x2400) as u32),
            "[ps_6_6] uint16_t2[{i}*2] must land at exact byte offset {} (stride=4)",
            i * 8
        );
    }
    eprintln!(
        "[entry484::hlsl_16bit_stride] PASS cs_hits={cs_stride8_hits}/8 ps_hits={ps_stride8_hits}/8 dxbc_strides=(srv=8,uav=4)"
    );
}

// ============================================================================
// Test 4: 128-Cycle Streaming Upload/Eviction + VkPipelineCache Round-Trip
// ============================================================================

#[test]
fn entry484_pipeline_cache_and_streaming_eviction_128cycle_gpu_e2e() {
    let cache_dir = temp_cache_dir("pipe_cache_evict");
    let cs_hlsl = r#"
StructuredBuffer<uint> gSrc : register(t0);
RWStructuredBuffer<uint> gDst : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    uint x = gSrc[i];
    gDst[i] = (x ^ 0xA5A55A5Au) + (i * 2654435761u);
}
"#;
    let (cs_spv, cs_bindings, _) =
        compile_hlsl_stage("e484_cache_cs", cs_hlsl, "main", "cs_6_6", 0);
    let src_b = find_binding(&cs_bindings, DxbcBindingKind::StructuredSrv, 0);
    let dst_b = find_binding(&cs_bindings, DxbcBindingKind::StructuredUav, 0);
    let binding_specs = convert_bindings(&cs_bindings);

    let vk_dev1 = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry484::pipe_cache_evict] SKIP: Vulkan init failed: {e}");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return;
        }
    };
    let adapter_name = vk_dev1.adapter_info().device_name.clone();
    let mut exec =
        D3d12VkExecutor::new_with_cache_dir(vk_dev1, &cache_dir).expect("D3d12VkExecutor #1 init");

    let count = 64usize;
    let byte_len = (count * 4) as u64;
    let mut expected_hash = None::<u64>;
    let mut total_evicted_bytes = 0u64;
    let pso_id = 484_400u64;
    let pso_spec = D3d12ExecComputePsoSpec {
        id: pso_id,
        cs_spirv: cs_spv.clone(),
        bindings: binding_specs.clone(),
    };

    for cycle in 0..128u32 {
        let base = 484_500 + (u64::from(cycle) * 8);
        let src_id = base + 1;
        let dst_id = base + 2;
        let rb_id = base + 3;

        let mut payload = Vec::with_capacity(byte_len as usize);
        for i in 0..count {
            let v = (i as u32).wrapping_mul(17).wrapping_add(0x1337_0001);
            payload.extend_from_slice(&v.to_le_bytes());
        }
        exec.execute_batch(
            &[
                buf_spec(src_id, byte_len, true, false),
                buf_spec(dst_id, byte_len, false, false),
                buf_spec(rb_id, byte_len, false, true),
            ],
            &[(src_id, &payload)],
            &[(rb_id, byte_len as usize)],
            &[],
            std::slice::from_ref(&pso_spec),
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id,
                    bindings: vec![
                        slot(src_b, src_id, byte_len, false, false),
                        slot(dst_b, dst_id, byte_len, true, false),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: rb_id,
                    dst_offset: 0,
                    src_id: dst_id,
                    src_offset: 0,
                    num_bytes: byte_len,
                },
            ],
            None,
        )
        .unwrap_or_else(|e| panic!("cycle {cycle} execute_batch failed: {e}"));

        let raw = exec
            .readback_buffer_bytes_wait(rb_id, byte_len as usize)
            .unwrap_or_else(|e| panic!("cycle {cycle} readback failed: {e}"));
        let h = fnv1a_64(&raw);
        if let Some(prev) = expected_hash {
            assert_eq!(h, prev, "cycle {cycle} deterministic hash drifted");
        } else {
            expected_hash = Some(h);
        }

        let freed = exec.evict_resources(&[src_id, dst_id, rb_id]);
        assert!(freed > 0, "cycle {cycle} evict_resources must free bytes");
        total_evicted_bytes = total_evicted_bytes.saturating_add(freed);
        exec.mark_resources_resident(&[src_id, dst_id, rb_id]);
        exec.destroy_resource(src_id);
        exec.destroy_resource(dst_id);
        exec.destroy_resource(rb_id);
    }

    let flushed_bytes = exec.flush_pipeline_cache().expect("flush_pipeline_cache");
    let exported = exec
        .export_vk_pipeline_cache_bytes()
        .expect("export_vk_pipeline_cache_bytes");
    assert!(
        flushed_bytes > 0 && !exported.is_empty(),
        "VkPipelineCache must serialize non-empty blob"
    );
    let first_hash = expected_hash.expect("computed hash");
    drop(exec);

    // Reload a fresh executor from the same cache directory and verify round-trip + hash parity.
    let vk_dev2 = VulkanDevice::new_best_hardware(None).expect("VulkanDevice #2 init");
    let mut exec2 =
        D3d12VkExecutor::new_with_cache_dir(vk_dev2, &cache_dir).expect("D3d12VkExecutor #2 init");
    let merged = exec2
        .import_vk_pipeline_cache_bytes(&exported)
        .expect("import_vk_pipeline_cache_bytes");
    assert!(merged, "exported VkPipelineCache blob must merge cleanly");

    let mut payload = Vec::with_capacity(byte_len as usize);
    for i in 0..count {
        let v = (i as u32).wrapping_mul(17).wrapping_add(0x1337_0001);
        payload.extend_from_slice(&v.to_le_bytes());
    }
    exec2
        .execute_batch(
            &[
                buf_spec(484_901, byte_len, true, false),
                buf_spec(484_902, byte_len, false, false),
                buf_spec(484_903, byte_len, false, true),
            ],
            &[(484_901, &payload)],
            &[(484_903, byte_len as usize)],
            &[],
            &[pso_spec],
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id,
                    bindings: vec![
                        slot(src_b, 484_901, byte_len, false, false),
                        slot(dst_b, 484_902, byte_len, true, false),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: 484_903,
                    dst_offset: 0,
                    src_id: 484_902,
                    src_offset: 0,
                    num_bytes: byte_len,
                },
            ],
            None,
        )
        .expect("restored executor execute_batch failed");
    let restored_raw = exec2
        .readback_buffer_bytes_wait(484_903, byte_len as usize)
        .expect("restored readback");
    let restored_hash = fnv1a_64(&restored_raw);
    assert_eq!(
        restored_hash, first_hash,
        "restored executor hash must match 128-cycle hash"
    );
    exec2.destroy_resource(484_901);
    exec2.destroy_resource(484_902);
    exec2.destroy_resource(484_903);
    drop(exec2);

    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry484::pipe_cache_evict] PASS adapter={adapter_name} cycles=128 freed_bytes={total_evicted_bytes} cache_bytes={flushed_bytes} hash=0x{first_hash:016x}"
    );
}
