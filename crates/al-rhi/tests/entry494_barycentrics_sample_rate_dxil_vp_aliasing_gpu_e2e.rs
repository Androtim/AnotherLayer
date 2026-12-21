//! Entry #494: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. Entry #492 `SV_Barycentrics` + `SV_IsFrontFace` shaders executed live on GPU with two
//!    opposite-winding triangles under `CULL_NONE` (graceful fallback to `SV_IsFrontFace`-only
//!    when an adapter lacks `VK_KHR_fragment_shader_barycentric`).
//! 2. 4x MSAA per-sample shading (`SV_SampleIndex` + `sampleRateShading`) writing unique
//!    per-sample colors, readback of all 4 individual samples via `Texture2DMS.Load(pos, idx)`,
//!    resolved average math verification, and `EvaluateAttributeAtSample` distinct sub-pixel
//!    verification.
//! 3. Entry #492 binary DXIL `vs_6_0` `SV_ViewportArrayIndex` and `SV_RenderTargetArrayIndex`
//!    shaders executed live on GPU in single `DrawInstanced(3, 4)` draws, verifying all 4
//!    quadrant viewports/scissors and all 4 layered `Texture2DArray` slices.
//! 4. Placed-resource aliasing across 16 rapid cycles of overlapping buffers and mixed-format
//!    render targets with `AliasingBarrier` transitions in one batch, verifying zero corruption
//!    via deterministic FNV-1a readback hashes plus an untouched disjoint companion target.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::dxbc::{build_dxbc_container, encode_dxbc_signature_chunk, DxbcProgramStage};
use al_shader::dxil::{compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::sync::{Mutex, MutexGuard};

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;

const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;

const D3D12_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

// SPIR-V inspection constants
const OP_EXTENSION: u16 = 10;
const OP_CAPABILITY: u16 = 17;
const OP_DECORATE: u16 = 71;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_SHADER_LAYER: u32 = 69;
const CAP_SHADER_VIEWPORT_INDEX: u32 = 70;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
const DEC_BUILTIN: u32 = 11;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;

// LLVM 3.7 bitcode constants for synthetic binary DXIL containers
const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;
const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_FUNCTION: u32 = 8;
const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_INTEGER: u32 = 7;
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
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_VSELECT: u32 = 29;
const FUNC_CODE_INST_CALL: u32 = 34;
const ICMP_EQ: u64 = 32;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn open_executor(label: &str) -> Option<D3d12VkExecutor> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry494 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry494] {label}: adapter=`{}` vendor=0x{:04x} bary={} sample_rate={} multi_vp={} vs_vp={} vs_layer={}",
        info.device_name,
        info.vendor_id,
        vk_dev.supports_fragment_shader_barycentric(),
        vk_dev.supports_sample_rate_shading(),
        vk_dev.supports_multi_viewport(),
        vk_dev.supports_shader_output_viewport_index(),
        vk_dev.supports_shader_output_layer(),
    );
    let exec = D3d12VkExecutor::new(vk_dev).expect("D3d12VkExecutor::new");
    Some(exec)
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

fn find_binding(bindings: &[DxbcSpirvBinding], kind: DxbcBindingKind, register: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register)
        .unwrap_or_else(|| panic!("missing binding kind={kind:?} reg={register}: {bindings:?}"))
        .spirv_binding
}

fn compile_hlsl_opt(
    source_name: &str,
    src: &str,
    entry_point: &str,
    target: &str,
    binding_offset: u32,
) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let opts = HlslCompileOptions {
        source_name,
        entry_point,
        target,
        defines: &[],
        flags: 0,
    };
    let compiled = compile_hlsl_to_spirv(src, &opts)
        .unwrap_or_else(|e| panic!("compile_hlsl_to_spirv({source_name}): {e:?}"));
    let mut words = compiled.spirv.words;
    if binding_offset != 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv({source_name}): {e:?}"));
    let (opt, _) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats({source_name}): {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv({source_name}): {e:?}"));
    (opt, compiled.bindings)
}

fn iter_spv(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn encode_spv_str(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn has_cap(insts: &[(u16, &[u32])], cap: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&cap))
}

fn has_ext(insts: &[(u16, &[u32])], ext: &str) -> bool {
    let enc = encode_spv_str(ext);
    insts
        .iter()
        .any(|(op, ops)| *op == OP_EXTENSION && *ops == enc.as_slice())
}

fn has_builtin(insts: &[(u16, &[u32])], builtin: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.len() >= 3 && ops[1] == DEC_BUILTIN && ops[2] == builtin
    })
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

fn rtv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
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

fn rtv_msaa_spec(
    id: u64,
    width: u32,
    height: u32,
    sample_count: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            sample_count,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn rtv_array_spec(
    id: u64,
    width: u32,
    height: u32,
    array_size: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3, // TEX2D
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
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
    bindings: Vec<D3d12ExecShaderBindingSpec>,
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

fn read_rgba(bytes: &[u8], row_pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * row_pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn assert_rgba_near(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{label}: channel {c} mismatch actual={actual:?} expected={expected:?} (diff={diff} > tol={tol})"
        );
    }
}

fn unpack_rgba8(v: u32) -> [u8; 4] {
    v.to_le_bytes()
}

fn align_up(v: u64, align: u64) -> u64 {
    if align <= 1 {
        return v;
    }
    (v + align - 1) & !(align - 1)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev_width: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    w.write_unabbrev(abbrev_width, code, &ops);
}

fn md_const_i32(w: &mut BitcodeWriter, i32_ty: u64, val_id: u64) {
    w.write_unabbrev(4, METADATA_VALUE, &[i32_ty, val_id]);
}

#[allow(clippy::too_many_arguments)]
fn build_sig_md_node(
    w: &mut BitcodeWriter,
    md_idx: &mut u64,
    sig_id_md: u64,
    sem_name: &str,
    comp_ty_md: u64,
    sem_kind_md: u64,
    zero_md: u64,
    interp_md: u64,
    one_md: u64,
    cols_md: u64,
    start_row_md: u64,
) -> u64 {
    write_str_rec(w, 4, METADATA_STRING, sem_name);
    let name_md = *md_idx;
    *md_idx += 1;
    w.write_unabbrev(4, METADATA_NODE, &[zero_md + 1]);
    let idx_list_md = *md_idx;
    *md_idx += 1;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[
            sig_id_md + 1,
            name_md + 1,
            comp_ty_md + 1,
            sem_kind_md + 1,
            idx_list_md + 1,
            interp_md + 1,
            one_md + 1,
            cols_md + 1,
            start_row_md + 1,
            zero_md + 1,
            0,
        ],
    );
    let elem_md = *md_idx;
    *md_idx += 1;
    elem_md
}

// ============================================================================
// Test 1: Entry #492 SV_Barycentrics + SV_IsFrontFace live GPU execution
// ============================================================================

#[test]
fn entry494_barycentrics_and_is_front_face_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut exec) = open_executor("barycentrics_frontface") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = 256;
    const BUF_BYTES: u64 = (ROW_PITCH * H) as u64;

    // Left triangle (vid 0..2): (-0.9,-0.8), (-0.1,-0.8), (-0.9,0.8) (CCW in NDC).
    // Right triangle (vid 3..5): (0.1,-0.8), (0.1,0.8), (0.9,-0.8) (CW in NDC).
    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p[6] = {
        float2(-0.9, -0.8),
        float2(-0.1, -0.8),
        float2(-0.9,  0.8),
        float2( 0.1, -0.8),
        float2( 0.1,  0.8),
        float2( 0.9, -0.8),
    };
    return float4(p[vid], 0.0, 1.0);
}
"#;

    let ps_bary_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    bool ff : SV_IsFrontFace;
    float3 bary : SV_Barycentrics;
};
float4 main(PSIn i) : SV_Target0 {
    float a = i.ff ? 1.0 : 0.25;
    return float4(i.bary.x, i.bary.y, i.bary.z, a);
}
"#;

    let ps_ff_only_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    bool ff : SV_IsFrontFace;
};
float4 main(PSIn i) : SV_Target0 {
    return i.ff ? float4(0.0, 1.0, 0.0, 1.0) : float4(1.0, 0.0, 0.0, 0.25);
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e494_bary_vs", vs_hlsl, "main", "vs_5_0", 0);
    // Always verify Entry #492's SV_Barycentrics + SV_IsFrontFace shader compiles cleanly.
    let (ps_bary_spv, _) = compile_hlsl_opt(
        "e494_bary_ps",
        ps_bary_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let bary_insts = iter_spv(&ps_bary_spv);
    assert!(has_cap(&bary_insts, CAP_FRAGMENT_BARYCENTRIC_KHR));
    assert!(has_ext(&bary_insts, "SPV_KHR_fragment_shader_barycentric"));
    assert!(has_builtin(&bary_insts, BUILTIN_BARY_COORD_KHR));
    assert!(has_builtin(&bary_insts, BUILTIN_FRONT_FACING));

    let has_bary = exec.vk_device().supports_fragment_shader_barycentric();
    let ps_spv = if has_bary {
        ps_bary_spv
    } else {
        eprintln!(
            "[entry494::bary_ff] adapter lacks VK_KHR_fragment_shader_barycentric; falling back to SV_IsFrontFace-only"
        );
        let (ff_spv, _) = compile_hlsl_opt(
            "e494_ff_only_ps",
            ps_ff_only_hlsl,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        ff_spv
    };

    let pso = default_gfx_pso(
        494_101,
        vs_spv,
        ps_spv,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Vec::new(),
    );
    let resources = [
        rtv_spec(494_110, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(494_111, BUF_BYTES, false, true),
    ];
    let cmds = [
        D3d12ExecCommand::ClearRtv {
            resource_id: 494_110,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(494_110, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 494_101,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 494_111,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 494_110,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    exec.execute_batch(
        &resources,
        &[],
        &[(494_111, BUF_BYTES as usize)],
        &[pso],
        &[],
        &cmds,
        None,
    )
    .expect("execute barycentrics + front-face batch");

    let img = exec
        .readback_buffer_bytes_wait(494_111, BUF_BYTES as usize)
        .expect("readback barycentrics target");
    let rp = ROW_PITCH as usize;

    // Sample interior and corner pixels of both triangles.
    // D3D12 Y-up viewport flip maps NDC y=-0.8 -> row ~57, y=+0.8 -> row ~6.
    // Left triangle: (-0.9,-0.8)->(3,57), (-0.1,-0.8)->(29,57), (-0.9,0.8)->(3,6)
    // Right triangle: (0.1,-0.8)->(35,57), (0.1,0.8)->(35,6), (0.9,-0.8)->(61,57)
    let left_inner = read_rgba(&img, rp, 11, 41);
    let right_inner = read_rgba(&img, rp, 43, 41);

    let is_front = |px: [u8; 4]| px[3].abs_diff(255) <= 2;
    let is_back = |px: [u8; 4]| px[3].abs_diff(64) <= 2;
    assert!(
        (is_front(left_inner) && is_back(right_inner))
            || (is_back(left_inner) && is_front(right_inner)),
        "opposite-winding triangles must report distinct SV_IsFrontFace alphas {{255, 64}}, got left={left_inner:?} right={right_inner:?}"
    );

    if has_bary {
        let dom = |p: [u8; 4]| -> usize {
            if p[0] > p[1] && p[0] > p[2] {
                0
            } else if p[1] > p[0] && p[1] > p[2] {
                1
            } else {
                2
            }
        };

        for (label, inner, c0, c1, c2) in [
            (
                "left_tri",
                left_inner,
                read_rgba(&img, rp, 6, 54),
                read_rgba(&img, rp, 24, 54),
                read_rgba(&img, rp, 6, 14),
            ),
            (
                "right_tri",
                right_inner,
                read_rgba(&img, rp, 38, 54),
                read_rgba(&img, rp, 38, 14),
                read_rgba(&img, rp, 56, 54),
            ),
        ] {
            let sum_inner = u16::from(inner[0]) + u16::from(inner[1]) + u16::from(inner[2]);
            assert!(
                (248..=262).contains(&sum_inner),
                "{label} interior bary sum must be ~255, got {inner:?} (sum={sum_inner})"
            );
            assert!(
                inner[0] >= 20 && inner[1] >= 20 && inner[2] >= 20,
                "{label} interior must have all 3 positive bary weights, got {inner:?}"
            );
            for (cname, cpx) in [("c0", c0), ("c1", c1), ("c2", c2)] {
                let s = u16::from(cpx[0]) + u16::from(cpx[1]) + u16::from(cpx[2]);
                assert!(
                    (248..=262).contains(&s),
                    "{label} {cname} bary sum must be ~255, got {cpx:?} (sum={s})"
                );
            }
            let d0 = dom(c0);
            let d1 = dom(c1);
            let d2 = dom(c2);
            assert!(
                d0 != d1 && d1 != d2 && d0 != d2,
                "{label} corners must have distinct dominant bary channels: c0={c0:?}({d0}) c1={c1:?}({d1}) c2={c2:?}({d2})"
            );
        }
        eprintln!(
            "[entry494::bary_ff] PASS bary=true left_inner={left_inner:?} right_inner={right_inner:?}"
        );
    } else {
        let front_rgb = if is_front(left_inner) {
            left_inner
        } else {
            right_inner
        };
        let back_rgb = if is_back(left_inner) {
            left_inner
        } else {
            right_inner
        };
        assert_rgba_near(front_rgb, [0, 255, 0, 255], 2, "front-face fallback");
        assert_rgba_near(back_rgb, [255, 0, 0, 64], 2, "back-face fallback");
        eprintln!(
            "[entry494::bary_ff] PASS fallback(SV_IsFrontFace only) left={left_inner:?} right={right_inner:?}"
        );
    }
}

// ============================================================================
// Test 2: 4x MSAA sample-rate shading + Texture2DMS.Load + EvalAtSample
// ============================================================================

#[test]
fn entry494_msaa_sample_rate_shading_and_eval_at_sample_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut exec) = open_executor("msaa_sample_rate") else {
        return;
    };

    if !exec.vk_device().supports_sample_rate_shading() {
        eprintln!("[entry494 skip] msaa_sample_rate: sampleRateShading unsupported");
        return;
    }

    const W: u32 = 16;
    const H: u32 = 16;
    const SAMPLES: u32 = 4;
    const ROW_PITCH: u32 = 256;
    const BUF_BYTES: u64 = (ROW_PITCH * H) as u64;
    const CS_WORDS_PER_PX: u32 = 8; // tw, th, num_samples, s0, s1, s2, s3, avg
    const CS_OUT_BYTES: u64 = (W * H * CS_WORDS_PER_PX * 4) as u64;

    let vs_fs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID) {
    float2 p = (vid == 0) ? float2(-1.0, -1.0)
             : (vid == 1) ? float2( 3.0, -1.0)
                          : float2(-1.0,  3.0);
    VSOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.uv = p * 0.5 + 0.5;
    return o;
}
"#;

    let ps_sample_idx_hlsl = r#"
float4 main(uint si : SV_SampleIndex) : SV_Target0 {
    uint s = si & 3u;
    if (s == 0u) return float4(1.0, 0.0, 0.0, 1.0);
    if (s == 1u) return float4(0.0, 1.0, 0.0, 1.0);
    if (s == 2u) return float4(0.0, 0.0, 1.0, 1.0);
    return float4(1.0, 1.0, 0.0, 1.0);
}
"#;

    let ps_eval_sample_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    uint si : SV_SampleIndex;
};
float4 main(PSIn i) : SV_Target0 {
    float2 e = EvaluateAttributeAtSample(i.uv, i.si);
    return float4(frac(e * 16.0), 0.0, 1.0);
}
"#;

    let cs_load_msaa_hlsl = r#"
Texture2DMS<float4, 4> g_msaa : register(t0);
RWStructuredBuffer<uint> g_out : register(u0);

uint pack_rgba8(float4 c) {
    uint r = uint(clamp(c.x, 0.0, 1.0) * 255.0 + 0.5);
    uint g = uint(clamp(c.y, 0.0, 1.0) * 255.0 + 0.5);
    uint b = uint(clamp(c.z, 0.0, 1.0) * 255.0 + 0.5);
    uint a = uint(clamp(c.w, 0.0, 1.0) * 255.0 + 0.5);
    return r | (g << 8) | (b << 16) | (a << 24);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint tw = 0u;
    uint th = 0u;
    uint num_samples = 0u;
    g_msaa.GetDimensions(tw, th, num_samples);
    uint idx = tid.y * 16u + tid.x;
    uint base = idx * 8u;
    g_out[base + 0u] = tw;
    g_out[base + 1u] = th;
    g_out[base + 2u] = num_samples;
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    for (uint s = 0u; s < num_samples; s++) {
        float4 sv = g_msaa.Load(int2(tid.xy), int(s));
        g_out[base + 3u + s] = pack_rgba8(sv);
        acc += sv;
    }
    g_out[base + 7u] = pack_rgba8(acc / float(max(num_samples, 1u)));
}
"#;

    let ps_resolve_hlsl = r#"
Texture2DMS<float4, 4> g_msaa : register(t0);
float4 main(float4 svpos : SV_Position) : SV_Target0 {
    int2 coord = int2(svpos.xy);
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    for (uint s = 0u; s < 4u; s++) {
        acc += g_msaa.Load(coord, int(s));
    }
    return acc * 0.25;
}
"#;

    let (vs_fs, _) = compile_hlsl_opt("e494_msaa_vs", vs_fs_hlsl, "main", "vs_5_0", 0);
    let (ps_si, _) = compile_hlsl_opt(
        "e494_msaa_si_ps",
        ps_sample_idx_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let si_insts = iter_spv(&ps_si);
    assert!(has_cap(&si_insts, CAP_SAMPLE_RATE_SHADING));
    assert!(has_builtin(&si_insts, BUILTIN_SAMPLE_ID));

    let (ps_eval, _) = compile_hlsl_opt(
        "e494_msaa_eval_ps",
        ps_eval_sample_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_res, ps_res_b) = compile_hlsl_opt(
        "e494_msaa_res_ps",
        ps_resolve_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_load, cs_load_b) =
        compile_hlsl_opt("e494_msaa_load_cs", cs_load_msaa_hlsl, "main", "cs_5_0", 0);

    let ps_res_msaa_slot =
        find_binding(&ps_res_b, DxbcBindingKind::TextureSrv, 0) + PS_SPIRV_BINDING_OFFSET;
    let cs_msaa_slot = find_binding(&cs_load_b, DxbcBindingKind::TextureSrv, 0);
    let cs_out_slot = find_binding(&cs_load_b, DxbcBindingKind::StructuredUav, 0);

    let mut pso_si = default_gfx_pso(
        494_201,
        vs_fs.clone(),
        ps_si,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Vec::new(),
    );
    pso_si.sample_count = SAMPLES;
    exec.set_graphics_pso_ext(
        494_201,
        D3d12ExecGraphicsPsoExt::default().with_sample_shading(true, 1.0),
    );

    let mut pso_eval = default_gfx_pso(
        494_202,
        vs_fs.clone(),
        ps_eval,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Vec::new(),
    );
    pso_eval.sample_count = SAMPLES;
    exec.set_graphics_pso_ext(
        494_202,
        D3d12ExecGraphicsPsoExt::default().with_sample_shading(true, 1.0),
    );

    let pso_res = default_gfx_pso(
        494_203,
        vs_fs,
        ps_res,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        convert_bindings(&ps_res_b, PS_SPIRV_BINDING_OFFSET),
    );
    let pso_cs = D3d12ExecComputePsoSpec {
        id: 494_210,
        cs_spirv: cs_load,
        bindings: convert_bindings(&cs_load_b, 0),
    };

    let resources = [
        rtv_msaa_spec(494_220, W, H, SAMPLES, DXGI_FORMAT_R8G8B8A8_UNORM),
        rtv_spec(494_221, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        rtv_spec(494_222, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        rtv_msaa_spec(494_223, W, H, SAMPLES, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(494_230, BUF_BYTES, false, true),
        buf_spec(494_231, BUF_BYTES, false, true),
        buf_spec(494_232, CS_OUT_BYTES, false, true),
        buf_spec(494_233, CS_OUT_BYTES, false, true),
    ];

    let msaa_srv = |res_id: u64| D3d12ExecResolvedBinding::TextureSrv {
        resource_id: res_id,
        most_detailed_mip: 0,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DMS,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        first_array_slice: 0,
        array_size: 1,
    };

    let cmds = [
        // Pass 1: 4x MSAA per-sample SV_SampleIndex colors
        D3d12ExecCommand::ClearRtv {
            resource_id: 494_220,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(494_220, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 494_201,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Hardware resolve
        D3d12ExecCommand::ResolveSubresource {
            dst_id: 494_221,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 494_220,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 494_230,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 494_221,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Custom PS Texture2DMS.Load resolve
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(494_222, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 494_203,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: ps_res_msaa_slot,
                kind: binding_kind_code(DxbcBindingKind::TextureSrv),
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: msaa_srv(494_220),
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 494_231,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 494_222,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Compute Texture2DMS.Load individual samples 0..3
        D3d12ExecCommand::Dispatch {
            pso_id: 494_210,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_msaa_slot,
                    kind: binding_kind_code(DxbcBindingKind::TextureSrv),
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: msaa_srv(494_220),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_out_slot,
                    kind: binding_kind_code(DxbcBindingKind::StructuredUav),
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 494_232,
                        offset: 0,
                        size: CS_OUT_BYTES,
                    },
                },
            ],
            x: 2,
            y: 2,
            z: 1,
        },
        // Pass 2: EvaluateAttributeAtSample into 4x MSAA RT + CS readback
        D3d12ExecCommand::ClearRtv {
            resource_id: 494_223,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(494_223, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 494_202,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 494_210,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_msaa_slot,
                    kind: binding_kind_code(DxbcBindingKind::TextureSrv),
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: msaa_srv(494_223),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_out_slot,
                    kind: binding_kind_code(DxbcBindingKind::StructuredUav),
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 494_233,
                        offset: 0,
                        size: CS_OUT_BYTES,
                    },
                },
            ],
            x: 2,
            y: 2,
            z: 1,
        },
    ];

    exec.execute_batch(
        &resources,
        &[],
        &[
            (494_230, BUF_BYTES as usize),
            (494_231, BUF_BYTES as usize),
            (494_232, CS_OUT_BYTES as usize),
            (494_233, CS_OUT_BYTES as usize),
        ],
        &[pso_si, pso_eval, pso_res],
        &[pso_cs],
        &cmds,
        None,
    )
    .expect("execute msaa sample-rate batch");

    let hw_res = exec
        .readback_buffer_bytes_wait(494_230, BUF_BYTES as usize)
        .expect("readback hw resolve");
    let ps_res_img = exec
        .readback_buffer_bytes_wait(494_231, BUF_BYTES as usize)
        .expect("readback ps resolve");
    let cs_bytes = exec
        .readback_buffer_bytes_wait(494_232, CS_OUT_BYTES as usize)
        .expect("readback cs msaa load");
    let eval_bytes = exec
        .readback_buffer_bytes_wait(494_233, CS_OUT_BYTES as usize)
        .expect("readback cs eval_at_sample");

    let read_u32 = |buf: &[u8], word_idx: usize| -> u32 {
        let off = word_idx * 4;
        u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    };

    // Exact per-sample colors: R, G, B, Y -> average [128, 128, 64, 255].
    let exp_samples: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    let exp_avg = [128, 128, 64, 255];

    for (x, y) in [(0usize, 0usize), (7, 8), (15, 15)] {
        let base = (y * W as usize + x) * CS_WORDS_PER_PX as usize;
        assert_eq!(read_u32(&cs_bytes, base), W, "GetDimensions width");
        assert_eq!(read_u32(&cs_bytes, base + 1), H, "GetDimensions height");
        assert_eq!(
            read_u32(&cs_bytes, base + 2),
            SAMPLES,
            "GetDimensions samples"
        );
        for (s, &exp) in exp_samples.iter().enumerate() {
            let got = unpack_rgba8(read_u32(&cs_bytes, base + 3 + s));
            assert_eq!(got, exp, "px({x},{y}) sample {s} mismatch");
        }
        let cs_avg = unpack_rgba8(read_u32(&cs_bytes, base + 7));
        assert_rgba_near(cs_avg, exp_avg, 1, &format!("px({x},{y}) cs average"));
        let hw_px = read_rgba(&hw_res, ROW_PITCH as usize, x, y);
        assert_rgba_near(hw_px, exp_avg, 2, &format!("px({x},{y}) hw resolve"));
        let ps_px = read_rgba(&ps_res_img, ROW_PITCH as usize, x, y);
        assert_rgba_near(ps_px, exp_avg, 2, &format!("px({x},{y}) ps resolve"));
    }

    // Verify EvaluateAttributeAtSample produced 4 distinct sub-pixel UV offsets.
    let ebase = (8usize * W as usize + 8usize) * CS_WORDS_PER_PX as usize;
    let eval_s: [[u8; 4]; 4] = [
        unpack_rgba8(read_u32(&eval_bytes, ebase + 3)),
        unpack_rgba8(read_u32(&eval_bytes, ebase + 4)),
        unpack_rgba8(read_u32(&eval_bytes, ebase + 5)),
        unpack_rgba8(read_u32(&eval_bytes, ebase + 6)),
    ];
    for i in 0..4 {
        for j in (i + 1)..4 {
            assert_ne!(
                (eval_s[i][0], eval_s[i][1]),
                (eval_s[j][0], eval_s[j][1]),
                "EvaluateAttributeAtSample({i}) and ({j}) must yield distinct sub-pixel coordinates: {eval_s:?}"
            );
        }
    }
    eprintln!(
        "[entry494::msaa_sample_rate] PASS samples=exact avg={exp_avg:?} eval_at_sample={eval_s:?}"
    );
}

// ============================================================================
// Test 3: Binary DXIL SV_ViewportArrayIndex & SV_RenderTargetArrayIndex GPU E2E
// ============================================================================

/// Builds a synthetic binary DXIL `vs_6_0` shader container that reads
/// `SV_VertexID` and `SV_InstanceID`, emits triangle positions, and writes
/// `SV_ViewportArrayIndex` and `SV_RenderTargetArrayIndex` directly from
/// `SV_InstanceID` (one of them selected by `drive_viewport`).
fn build_dxil_vs_vp_or_rt_container(drive_viewport: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void, 1: f32, 2: i32, 3: i8, 4: i1
    // 5: void(), 6: i32 loadInput.i32(i32, i32, i32, i8, i32)
    // 7: void storeOutput.f32(i32, i32, i32, i8, f32)
    // 8: void storeOutput.i32(i32, i32, i32, i8, i32)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[9]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2, 2, 3, 2]); // 6
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 2]); // 8
    w.end_subblock(4, tb);

    // Functions: 0=main, 1=loadInput.i32, 2=storeOutput.f32, 3=storeOutput.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]);

    // Constants:
    // i32: 4=0, 5=1, 6=2, 7=3, 8=4(loadInput/RT), 9=5(storeOutput/VP), 10=6(VertexID), 11=8(InstanceID), 12=9(F32)
    // i8:  13=0, 14=1, 15=2, 16=3
    // f32: 17=-1.0, 18=0.0, 19=1.0, 20=3.0, 21=-0.5, 22=0.5
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    for iv in [0i64, 1, 2, 3, 4, 5, 6, 8, 9] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    for bv in [0i64, 1, 2, 3] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(bv)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let fvals: [f32; 6] = [-1.0, 0.0, 1.0, 3.0, -0.5, 0.5];
    for fv in fvals {
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(fv.to_bits())]);
    }
    w.end_subblock(4, cb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, sname) in [
        (0u64, "main"),
        (1, "dx.op.loadInput.i32"),
        (2, "dx.op.storeOutput.f32"),
        (3, "dx.op.storeOutput.i32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(sname.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    // Function body:
    // Values 0..22 are functions & constants.
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = 23u64;
    let rel = |c: u64, id: u64| c - id;

    // vid = loadInput.i32(op=4, sig=0, row=0, col=0, gsv=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 8),
            rel(cur, 4),
            rel(cur, 4),
            rel(cur, 13),
            rel(cur, 4),
        ],
    );
    let vid = cur;
    cur += 1;

    // iid = loadInput.i32(op=4, sig=1, row=0, col=0, gsv=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 8),
            rel(cur, 5),
            rel(cur, 4),
            rel(cur, 13),
            rel(cur, 4),
        ],
    );
    let iid = cur;
    cur += 1;

    // is_v1 = (vid == 1), is_v2 = (vid == 2)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, vid), rel(cur, 5), ICMP_EQ],
    );
    let is_v1 = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, vid), rel(cur, 6), ICMP_EQ],
    );
    let is_v2 = cur;
    cur += 1;

    let (x0, x1, y2) = if drive_viewport {
        (17u64, 20u64, 20u64) // fullscreen tri: (-1,-1), (3,-1), (-1,3)
    } else {
        (21u64, 22u64, 22u64) // centered tri: (-0.5,-0.5), (0.5,-0.5), (-0.5,0.5)
    };

    // px = is_v1 ? x1 : x0
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(cur, x1), rel(cur, x0), rel(cur, is_v1)],
    );
    let px = cur;
    cur += 1;
    // py = is_v2 ? y2 : x0
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(cur, y2), rel(cur, x0), rel(cur, is_v2)],
    );
    let py = cur;
    cur += 1;

    // storeOutput.f32 SV_Position (sig=0) cols 0..3 = (px, py, 0.0, 1.0)
    // Void calls do not advance LLVM cur_val_id.
    for (col_c, val_id) in [(13u64, px), (14, py), (15, 18), (16, 19)] {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 2),
                rel(cur, 9),
                rel(cur, 4),
                rel(cur, 4),
                rel(cur, col_c),
                rel(cur, val_id),
            ],
        );
    }

    // storeOutput.i32 SV_RenderTargetArrayIndex (sig=1) and SV_ViewportArrayIndex (sig=2)
    let (rt_val, vp_val) = if drive_viewport {
        (4u64, iid)
    } else {
        (iid, 4u64)
    };
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, 9),
            rel(cur, 5),
            rel(cur, 4),
            rel(cur, 13),
            rel(cur, rt_val),
        ],
    );
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, 9),
            rel(cur, 6),
            rel(cur, 4),
            rel(cur, 13),
            rel(cur, vp_val),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    // Metadata
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = 0u64;
    write_str_rec(&mut w, 4, METADATA_STRING, "vs");
    let md_stage = md;
    md += 1;
    md_const_i32(&mut w, 2, 10); // i32 6
    let md_6 = md;
    md += 1;
    md_const_i32(&mut w, 2, 4); // i32 0
    let md_0 = md;
    md += 1;
    md_const_i32(&mut w, 2, 5); // i32 1
    let md_1 = md;
    md += 1;
    md_const_i32(&mut w, 2, 6); // i32 2
    let md_2 = md;
    md += 1;
    md_const_i32(&mut w, 2, 7); // i32 3
    let md_3 = md;
    md += 1;
    md_const_i32(&mut w, 2, 8); // i32 4 (RTArrayIndex kind)
    let md_4 = md;
    md += 1;
    md_const_i32(&mut w, 2, 9); // i32 5 (ViewportArrayIndex kind)
    let md_5 = md;
    md += 1;
    md_const_i32(&mut w, 2, 10); // i32 6 (VertexID kind)
    let md_vid_kind = md;
    md += 1;
    md_const_i32(&mut w, 2, 11); // i32 8 (InstanceID kind)
    let md_iid_kind = md;
    md += 1;
    md_const_i32(&mut w, 2, 12); // i32 9 (DXIL F32)
    let md_f32 = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage + 1, md_6 + 1, md_0 + 1]);
    let md_sm = md;
    md += 1;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    let md_main_name = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[5, 0]);
    let md_main_fn = md;
    md += 1;

    // Input sigs: SV_VertexID (kind=6), SV_InstanceID (kind=8)
    let in_vid = build_sig_md_node(
        &mut w,
        &mut md,
        md_0,
        "SV_VertexID",
        md_4,
        md_vid_kind,
        md_0,
        md_0,
        md_1,
        md_1,
        md_0,
    );
    let in_iid = build_sig_md_node(
        &mut w,
        &mut md,
        md_1,
        "SV_InstanceID",
        md_4,
        md_iid_kind,
        md_0,
        md_0,
        md_1,
        md_1,
        md_1,
    );
    w.write_unabbrev(4, METADATA_NODE, &[in_vid + 1, in_iid + 1]);
    let md_ins = md;
    md += 1;

    // Output sigs: SV_Position (kind=3), SV_RenderTargetArrayIndex (kind=4), SV_ViewportArrayIndex (kind=5)
    let out_pos = build_sig_md_node(
        &mut w,
        &mut md,
        md_0,
        "SV_Position",
        md_f32,
        md_3,
        md_0,
        md_0,
        md_1,
        md_4,
        md_0,
    );
    let out_rt = build_sig_md_node(
        &mut w,
        &mut md,
        md_1,
        "SV_RenderTargetArrayIndex",
        md_4,
        md_4,
        md_0,
        md_0,
        md_1,
        md_1,
        md_1,
    );
    let out_vp = build_sig_md_node(
        &mut w,
        &mut md,
        md_2,
        "SV_ViewportArrayIndex",
        md_4,
        md_5,
        md_0,
        md_0,
        md_1,
        md_1,
        md_2,
    );
    w.write_unabbrev(4, METADATA_NODE, &[out_pos + 1, out_rt + 1, out_vp + 1]);
    let md_outs = md;
    md += 1;

    w.write_unabbrev(4, METADATA_NODE, &[md_ins + 1, md_outs + 1, 0]);
    let md_sigs = md;
    md += 1;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_main_fn + 1, md_main_name + 1, md_sigs + 1, 0, 0],
    );
    let md_ep = md;
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);
    w.end_subblock(2, mb);

    let bc = w.finish();
    let isgn = encode_dxbc_signature_chunk(&[
        ("SV_VertexID", 0, 6, 2, 0, 0x01),
        ("SV_InstanceID", 0, 8, 2, 1, 0x01),
    ]);
    let osgn = encode_dxbc_signature_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0x0F),
        ("SV_RenderTargetArrayIndex", 0, 4, 2, 1, 0x01),
        ("SV_ViewportArrayIndex", 0, 5, 2, 2, 0x01),
    ]);
    let dxil = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Vertex, 6, 0, &bc);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"DXIL", &dxil)])
}

fn compile_dxil_vs_opt(label: &str, drive_viewport: bool) -> Vec<u32> {
    let dxbc = build_dxil_vs_vp_or_rt_container(drive_viewport);
    let (compiled, _) =
        compile_dxil_to_spirv(&dxbc, label, WaveTarget::Wave32, None, (0, 0, 0), None)
            .unwrap_or_else(|e| panic!("compile_dxil_to_spirv({label}): {e:?}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv({label}): {e:?}"));
    let (opt, _) = optimize_spirv_with_stats(compiled.spirv.words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats({label}): {e:?}"));
    validate_spirv(&opt).unwrap_or_else(|e| panic!("post-opt validate_spirv({label}): {e:?}"));
    let insts = iter_spv(&opt);
    assert!(
        has_cap(&insts, CAP_SHADER_LAYER),
        "{label}: missing ShaderLayer"
    );
    assert!(
        has_cap(&insts, CAP_SHADER_VIEWPORT_INDEX),
        "{label}: missing ShaderViewportIndex"
    );
    assert!(
        has_builtin(&insts, BUILTIN_LAYER),
        "{label}: missing BuiltIn Layer"
    );
    assert!(
        has_builtin(&insts, BUILTIN_VIEWPORT_INDEX),
        "{label}: missing BuiltIn ViewportIndex"
    );
    opt
}

#[test]
fn entry494_dxil_viewport_and_rtarray_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut exec) = open_executor("dxil_vp_rtarray") else {
        return;
    };

    let do_vp = exec.vk_device().supports_multi_viewport()
        && exec.vk_device().supports_shader_output_viewport_index()
        && exec.vk_device().supports_shader_output_layer();
    let do_rt = exec.vk_device().supports_shader_output_layer()
        && exec.vk_device().supports_shader_output_viewport_index();
    if !do_vp && !do_rt {
        eprintln!("[entry494 skip] dxil_vp_rtarray: shaderOutputViewportIndex/Layer unsupported");
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = 256;
    const BUF_BYTES: u64 = (ROW_PITCH * H) as u64;

    let vs_vp_spv = compile_dxil_vs_opt("e494_dxil_vs_vp", true);
    let vs_rt_spv = compile_dxil_vs_opt("e494_dxil_vs_rt", false);

    let ps_vp_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    uint vp : SV_ViewportArrayIndex;
};
float4 main(PSIn i) : SV_Target0 {
    uint k = i.vp & 3u;
    if (k == 0u) return float4(1.0, 0.0, 0.0, 1.0);
    if (k == 1u) return float4(0.0, 1.0, 0.0, 1.0);
    if (k == 2u) return float4(0.0, 0.0, 1.0, 1.0);
    return float4(1.0, 1.0, 0.0, 1.0);
}
"#;
    let ps_rt_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    uint rt : SV_RenderTargetArrayIndex;
};
float4 main(PSIn i) : SV_Target0 {
    uint k = i.rt & 3u;
    if (k == 0u) return float4(1.0, 0.0, 0.0, 1.0);
    if (k == 1u) return float4(0.0, 1.0, 0.0, 1.0);
    if (k == 2u) return float4(0.0, 0.0, 1.0, 1.0);
    return float4(1.0, 1.0, 0.0, 1.0);
}
"#;
    let (ps_vp_spv, _) = compile_hlsl_opt(
        "e494_dxil_ps_vp",
        ps_vp_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_rt_spv, _) = compile_hlsl_opt(
        "e494_dxil_ps_rt",
        ps_rt_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let mut gfx_psos = Vec::new();
    let mut resources = Vec::new();
    let mut readbacks = Vec::new();
    let mut cmds = Vec::new();

    if do_vp {
        gfx_psos.push(default_gfx_pso(
            494_301,
            vs_vp_spv,
            ps_vp_spv,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Vec::new(),
        ));
        resources.push(rtv_spec(494_310, W, H, DXGI_FORMAT_R8G8B8A8_UNORM));
        resources.push(buf_spec(494_311, BUF_BYTES, false, true));
        readbacks.push((494_311, BUF_BYTES as usize));
        cmds.extend_from_slice(&[
            D3d12ExecCommand::ClearRtv {
                resource_id: 494_310,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetViewports(vec![
                [0.0, 0.0, 32.0, 32.0, 0.0, 1.0],
                [32.0, 0.0, 32.0, 32.0, 0.0, 1.0],
                [0.0, 32.0, 32.0, 32.0, 0.0, 1.0],
                [32.0, 32.0, 32.0, 32.0, 0.0, 1.0],
            ]),
            D3d12ExecCommand::SetScissors(vec![
                [4, 4, 28, 28],
                [36, 4, 60, 28],
                [4, 36, 28, 60],
                [36, 36, 60, 60],
            ]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(494_310, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 494_301,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 4,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 494_311,
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: 494_310,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    if do_rt {
        gfx_psos.push(default_gfx_pso(
            494_302,
            vs_rt_spv,
            ps_rt_spv,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Vec::new(),
        ));
        resources.push(rtv_array_spec(494_320, W, H, 4, DXGI_FORMAT_R8G8B8A8_UNORM));
        for slice in 0..4u64 {
            resources.push(buf_spec(494_321 + slice, BUF_BYTES, false, true));
            readbacks.push((494_321 + slice, BUF_BYTES as usize));
        }
        let bg_colors: [[f32; 4]; 4] = [
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
            [0.5, 0.5, 0.5, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        for (slice, &bg) in bg_colors.iter().enumerate() {
            cmds.push(D3d12ExecCommand::ClearRtv {
                resource_id: 494_320,
                mip_slice: 0,
                first_array_slice: slice as u32,
                array_size: 1,
                color: bg,
                rects: Vec::new(),
            });
        }
        cmds.extend_from_slice(&[
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget {
                    resource_id: 494_320,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 4,
                }],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 494_302,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 4,
                first_vertex: 0,
                first_instance: 0,
            },
        ]);
        for slice in 0..4u32 {
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 494_321 + u64::from(slice),
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: 494_320,
                src_mip: 0,
                src_array_slice: slice,
            });
        }
    }

    exec.execute_batch(&resources, &[], &readbacks, &gfx_psos, &[], &cmds, None)
        .expect("execute binary DXIL viewport + rtarray batch");

    let rp = ROW_PITCH as usize;
    if do_vp {
        let vp_bytes = exec
            .readback_buffer_bytes_wait(494_311, BUF_BYTES as usize)
            .expect("readback dxil vp");
        assert_rgba_near(
            read_rgba(&vp_bytes, rp, 16, 16),
            [255, 0, 0, 255],
            1,
            "dxil vp0 center",
        );
        assert_rgba_near(
            read_rgba(&vp_bytes, rp, 48, 16),
            [0, 255, 0, 255],
            1,
            "dxil vp1 center",
        );
        assert_rgba_near(
            read_rgba(&vp_bytes, rp, 16, 48),
            [0, 0, 255, 255],
            1,
            "dxil vp2 center",
        );
        assert_rgba_near(
            read_rgba(&vp_bytes, rp, 48, 48),
            [255, 255, 0, 255],
            1,
            "dxil vp3 center",
        );
        assert_eq!(
            read_rgba(&vp_bytes, rp, 1, 1),
            [0, 0, 0, 255],
            "dxil vp0 scissor border"
        );
        assert_eq!(
            read_rgba(&vp_bytes, rp, 33, 1),
            [0, 0, 0, 255],
            "dxil vp1 scissor border"
        );
        assert_eq!(
            read_rgba(&vp_bytes, rp, 1, 33),
            [0, 0, 0, 255],
            "dxil vp2 scissor border"
        );
        assert_eq!(
            read_rgba(&vp_bytes, rp, 33, 33),
            [0, 0, 0, 255],
            "dxil vp3 scissor border"
        );
    }

    if do_rt {
        let exp_fg: [[u8; 4]; 4] = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ];
        let exp_bg: [[u8; 4]; 4] = [
            [0, 255, 255, 255],
            [255, 0, 255, 255],
            [128, 128, 128, 255],
            [0, 0, 0, 255],
        ];
        for slice in 0..4usize {
            let s_bytes = exec
                .readback_buffer_bytes_wait(494_321 + slice as u64, BUF_BYTES as usize)
                .expect("readback dxil rtarray slice");
            assert_rgba_near(
                read_rgba(&s_bytes, rp, 20, 32),
                exp_fg[slice],
                2,
                &format!("dxil slice {slice} inside"),
            );
            assert_rgba_near(
                read_rgba(&s_bytes, rp, 54, 32),
                exp_bg[slice],
                2,
                &format!("dxil slice {slice} outside"),
            );
        }
    }
    eprintln!("[entry494::dxil_vp_rtarray] PASS vp={do_vp} rt={do_rt} exact");
}

// ============================================================================
// Test 4: 16-cycle placed-resource aliasing with AliasingBarrier in one batch
// ============================================================================

#[test]
fn entry494_placed_resource_aliasing_16cycle_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut exec) = open_executor("aliasing_16cycle") else {
        return;
    };

    const CYCLES: usize = 16;
    const BUF_SPAN: usize = 16 * 1024;
    const TEX_C_W: u32 = 64;
    const TEX_C_H: u32 = 64;
    const TEX_C_RP: u32 = 256;
    const TEX_C_BYTES: usize = (TEX_C_RP * TEX_C_H) as usize; // 16 KiB
    const TEX_D_W: u32 = 32;
    const TEX_D_H: u32 = 32;
    const TEX_D_RP: u32 = 256;
    const TEX_D_BYTES: usize = (TEX_D_RP * TEX_D_H) as usize; // 8 KiB
    const HEAP_ID: u64 = 494_400;

    let buf_kind = D3d12ExecResourceKind::Buffer {
        size_bytes: BUF_SPAN as u64,
        is_upload: false,
        is_readback: false,
    };
    let tex_c_kind = D3d12ExecResourceKind::Texture2D {
        width: TEX_C_W,
        height: TEX_C_H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: true,
    };
    let tex_d_kind = D3d12ExecResourceKind::Texture2D {
        width: TEX_D_W,
        height: TEX_D_H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_B8G8R8A8_UNORM,
        is_depth: false,
        is_rtv: true,
    };

    let (buf_sz, buf_al) = exec
        .query_resource_allocation_info(&buf_kind)
        .expect("buf alloc info");
    let (c_sz, c_al) = exec
        .query_resource_allocation_info(&tex_c_kind)
        .expect("texC alloc info");
    let (d_sz, d_al) = exec
        .query_resource_allocation_info(&tex_d_kind)
        .expect("texD alloc info");
    let alias_span = buf_sz.max(c_sz).max(d_sz);
    let comp_offset = align_up(alias_span, buf_al.max(c_al).max(d_al));
    let heap_size = align_up(comp_offset + c_sz, 65_536);

    exec.create_heap(D3d12ExecHeapSpec {
        id: HEAP_ID,
        size_bytes: heap_size,
        host_visible: false,
    })
    .expect("create shared aliasing heap");

    const ID_BUF_A: u64 = 494_401;
    const ID_TEX_C: u64 = 494_402;
    const ID_BUF_B: u64 = 494_403;
    const ID_TEX_D: u64 = 494_404;
    const ID_TEX_E: u64 = 494_405; // disjoint companion
    const ID_UP_A: u64 = 494_410;
    const ID_UP_B: u64 = 494_411;
    const ID_RB_A: u64 = 494_420;
    const ID_RB_C: u64 = 494_421;
    const ID_RB_B: u64 = 494_422;
    const ID_RB_D: u64 = 494_423;
    const ID_RB_E: u64 = 494_424;

    let up_a_spec = buf_spec(ID_UP_A, (CYCLES * BUF_SPAN) as u64, true, false);
    let up_b_spec = buf_spec(ID_UP_B, (CYCLES * BUF_SPAN) as u64, true, false);

    let mut up_a_bytes = Vec::with_capacity(CYCLES * BUF_SPAN);
    let mut up_b_bytes = Vec::with_capacity(CYCLES * BUF_SPAN);
    let mut exp_a_hashes = [0u64; CYCLES];
    let mut exp_b_hashes = [0u64; CYCLES];
    let mut exp_c_hashes = [0u64; CYCLES];
    let mut exp_d_hashes = [0u64; CYCLES];

    for c in 0..CYCLES {
        let pat_a: Vec<u8> = (0..BUF_SPAN)
            .map(|i| ((i.wrapping_mul(37 + c * 6) + c * 19 + 13) & 0xFF) as u8)
            .collect();
        let pat_b: Vec<u8> = (0..BUF_SPAN)
            .map(|i| ((i.wrapping_mul(91 + c * 4) ^ (c * 53 + 0xA5)) & 0xFF) as u8)
            .collect();
        exp_a_hashes[c] = fnv1a_64(&pat_a);
        exp_b_hashes[c] = fnv1a_64(&pat_b);
        up_a_bytes.extend_from_slice(&pat_a);
        up_b_bytes.extend_from_slice(&pat_b);

        let cr = ((c * 17 + 11) & 0xFF) as u8;
        let cg = ((c * 31 + 73) & 0xFF) as u8;
        let cb = ((c * 47 + 151) & 0xFF) as u8;
        let mut ref_c = vec![0u8; TEX_C_BYTES];
        for y in 0..TEX_C_H as usize {
            for x in 0..TEX_C_W as usize {
                let off = y * TEX_C_RP as usize + x * 4;
                ref_c[off..off + 4].copy_from_slice(&[cr, cg, cb, 255]);
            }
        }
        exp_c_hashes[c] = fnv1a_64(&ref_c);

        let dr = ((c * 29 + 201) & 0xFF) as u8;
        let dg = ((c * 43 + 19) & 0xFF) as u8;
        let db = ((c * 59 + 83) & 0xFF) as u8;
        let mut ref_d = vec![0u8; TEX_D_BYTES];
        for y in 0..TEX_D_H as usize {
            for x in 0..TEX_D_W as usize {
                let off = y * TEX_D_RP as usize + x * 4;
                // B8G8R8A8_UNORM byte layout
                ref_d[off..off + 4].copy_from_slice(&[db, dg, dr, 255]);
            }
        }
        exp_d_hashes[c] = fnv1a_64(&ref_d);
    }

    exec.sync_resource_buffer_bytes(&up_a_spec, &up_a_bytes)
        .expect("upload A patterns");
    exec.sync_resource_buffer_bytes(&up_b_spec, &up_b_bytes)
        .expect("upload B patterns");

    let resources = [
        D3d12ExecResourceSpec {
            id: ID_BUF_A,
            kind: buf_kind.clone(),
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: ID_TEX_C,
            kind: tex_c_kind.clone(),
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: ID_BUF_B,
            kind: buf_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: ID_TEX_D,
            kind: tex_d_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: ID_TEX_E,
            kind: tex_c_kind,
            placed_heap: Some((HEAP_ID, comp_offset)),
        },
        up_a_spec,
        up_b_spec,
        buf_spec(ID_RB_A, (CYCLES * BUF_SPAN) as u64, false, true),
        buf_spec(ID_RB_C, (CYCLES * TEX_C_BYTES) as u64, false, true),
        buf_spec(ID_RB_B, (CYCLES * BUF_SPAN) as u64, false, true),
        buf_spec(ID_RB_D, (CYCLES * TEX_D_BYTES) as u64, false, true),
        buf_spec(ID_RB_E, TEX_C_BYTES as u64, false, true),
    ];

    let mut cmds = Vec::with_capacity(1 + CYCLES * 12 + 1);
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ID_TEX_E,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [10.0 / 255.0, 200.0 / 255.0, 220.0 / 255.0, 1.0],
        rects: Vec::new(),
    });

    let mut prev_id = ID_TEX_D;
    for c in 0..CYCLES {
        let cr = ((c * 17 + 11) & 0xFF) as f32 / 255.0;
        let cg = ((c * 31 + 73) & 0xFF) as f32 / 255.0;
        let cb = ((c * 47 + 151) & 0xFF) as f32 / 255.0;
        let dr = ((c * 29 + 201) & 0xFF) as f32 / 255.0;
        let dg = ((c * 43 + 19) & 0xFF) as f32 / 255.0;
        let db = ((c * 59 + 83) & 0xFF) as f32 / 255.0;

        cmds.extend_from_slice(&[
            D3d12ExecCommand::AliasingBarrier {
                before_id: prev_id,
                after_id: ID_BUF_A,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: ID_BUF_A,
                dst_offset: 0,
                src_id: ID_UP_A,
                src_offset: (c * BUF_SPAN) as u64,
                num_bytes: BUF_SPAN as u64,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: ID_RB_A,
                dst_offset: (c * BUF_SPAN) as u64,
                src_id: ID_BUF_A,
                src_offset: 0,
                num_bytes: BUF_SPAN as u64,
            },
            D3d12ExecCommand::AliasingBarrier {
                before_id: ID_BUF_A,
                after_id: ID_TEX_C,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: ID_TEX_C,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [cr, cg, cb, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: ID_RB_C,
                dst_offset: (c * TEX_C_BYTES) as u64,
                row_pitch: TEX_C_RP,
                width: TEX_C_W,
                height: TEX_C_H,
                src_tex_id: ID_TEX_C,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::AliasingBarrier {
                before_id: ID_TEX_C,
                after_id: ID_BUF_B,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: ID_BUF_B,
                dst_offset: 0,
                src_id: ID_UP_B,
                src_offset: (c * BUF_SPAN) as u64,
                num_bytes: BUF_SPAN as u64,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: ID_RB_B,
                dst_offset: (c * BUF_SPAN) as u64,
                src_id: ID_BUF_B,
                src_offset: 0,
                num_bytes: BUF_SPAN as u64,
            },
            D3d12ExecCommand::AliasingBarrier {
                before_id: ID_BUF_B,
                after_id: ID_TEX_D,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: ID_TEX_D,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [dr, dg, db, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: ID_RB_D,
                dst_offset: (c * TEX_D_BYTES) as u64,
                row_pitch: TEX_D_RP,
                width: TEX_D_W,
                height: TEX_D_H,
                src_tex_id: ID_TEX_D,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
        prev_id = ID_TEX_D;
    }

    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_E,
        dst_offset: 0,
        row_pitch: TEX_C_RP,
        width: TEX_C_W,
        height: TEX_C_H,
        src_tex_id: ID_TEX_E,
        src_mip: 0,
        src_array_slice: 0,
    });

    exec.execute_batch(
        &resources,
        &[],
        &[
            (ID_RB_A, CYCLES * BUF_SPAN),
            (ID_RB_C, CYCLES * TEX_C_BYTES),
            (ID_RB_B, CYCLES * BUF_SPAN),
            (ID_RB_D, CYCLES * TEX_D_BYTES),
            (ID_RB_E, TEX_C_BYTES),
        ],
        &[],
        &[],
        &cmds,
        None,
    )
    .expect("execute 16-cycle placed aliasing batch");

    let rb_a = exec
        .readback_buffer_bytes_wait(ID_RB_A, CYCLES * BUF_SPAN)
        .expect("readback A");
    let rb_c = exec
        .readback_buffer_bytes_wait(ID_RB_C, CYCLES * TEX_C_BYTES)
        .expect("readback C");
    let rb_b = exec
        .readback_buffer_bytes_wait(ID_RB_B, CYCLES * BUF_SPAN)
        .expect("readback B");
    let rb_d = exec
        .readback_buffer_bytes_wait(ID_RB_D, CYCLES * TEX_D_BYTES)
        .expect("readback D");
    let rb_e = exec
        .readback_buffer_bytes_wait(ID_RB_E, TEX_C_BYTES)
        .expect("readback companion E");

    for c in 0..CYCLES {
        let ha = fnv1a_64(&rb_a[c * BUF_SPAN..(c + 1) * BUF_SPAN]);
        let hb = fnv1a_64(&rb_b[c * BUF_SPAN..(c + 1) * BUF_SPAN]);
        let hc = fnv1a_64(&rb_c[c * TEX_C_BYTES..(c + 1) * TEX_C_BYTES]);
        let hd = fnv1a_64(&rb_d[c * TEX_D_BYTES..(c + 1) * TEX_D_BYTES]);
        assert_eq!(ha, exp_a_hashes[c], "cycle {c} buf A hash mismatch");
        assert_eq!(hb, exp_b_hashes[c], "cycle {c} buf B hash mismatch");
        assert_eq!(hc, exp_c_hashes[c], "cycle {c} tex C hash mismatch");
        assert_eq!(hd, exp_d_hashes[c], "cycle {c} tex D hash mismatch");
    }

    for y in 0..TEX_C_H as usize {
        for x in 0..TEX_C_W as usize {
            assert_eq!(
                read_rgba(&rb_e, TEX_C_RP as usize, x, y),
                [10, 200, 220, 255],
                "disjoint companion tex E corrupted at ({x},{y})"
            );
        }
    }
    eprintln!(
        "[entry494::aliasing_16cycle] PASS 16 cycles x 4 resources = 64 transitions verified (last hashes A=0x{:016x} C=0x{:016x} B=0x{:016x} D=0x{:016x})",
        exp_a_hashes[CYCLES - 1],
        exp_c_hashes[CYCLES - 1],
        exp_b_hashes[CYCLES - 1],
        exp_d_hashes[CYCLES - 1],
    );
}
