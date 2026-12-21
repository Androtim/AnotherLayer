//! Entry #491: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. Entry #488 SM5 16-bit `StructuredBuffer` / `RWStructuredBuffer` with 2-byte stride
//!    (`uint16_t`, `int16_t`, `float16_t`) and 6-byte stride (`float16_t3`) executed across
//!    parallel GPU threads mutating adjacent 16-bit halves inside shared 32-bit words via
//!    `OpAtomicAnd` / `OpAtomicOr` (race-free verification and bit-exact readbacks).
//! 2. `Occlusion`, `BinaryOcclusion`, `PipelineStatistics` (when supported), and `Timestamp`
//!    queries (`BeginQuery` / `EndQuery` / `ResolveQueryData`) in one batch comparing a
//!    visible 32x32 quad against a depth-occluded 32x32 quad.
//! 3. Dual-source blending (`SRC1_COLOR` / `INV_SRC1_COLOR` + `SRC1_ALPHA` / `INV_SRC1_ALPHA`),
//!    output-merger logic ops (`XOR` / `AND` on `R8G8B8A8_UNORM` and `R8G8B8A8_UINT`), and
//!    4x MSAA `AlphaToCoverageEnable` resolved color coverage.
//! 4. Single-draw multi-viewport + independent multi-scissor rendering (`SV_ViewportArrayIndex`
//!    across 4 viewports/scissors) and single-draw layered rendering into a 4-slice
//!    `Texture2DArray` (`SV_RenderTargetArrayIndex`).

use al_rhi::d3d12_vk_exec::{
    timestamp_frequency_hz, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoExt, D3d12ExecGraphicsPsoSpec, D3d12ExecLogicOp, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_PIPELINE_STATISTICS_FIELD_COUNT, D3D12_PIPELINE_STATISTICS_STRIDE_BYTES,
    D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION,
    D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_TIMESTAMP, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::dxbc::{parse_dxbc_container, Sm5Opcode};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_dxbc, compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv,
    DxbcBindingKind, DxbcSpirvBinding, HlslCompileOptions,
};
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UINT: u32 = 30;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_SRC1_COLOR: u32 = 16;
const D3D12_BLEND_INV_SRC1_COLOR: u32 = 17;
const D3D12_BLEND_SRC1_ALPHA: u32 = 18;
const D3D12_BLEND_INV_SRC1_ALPHA: u32 = 19;
const D3D12_BLEND_OP_ADD: u32 = 1;

const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_5: u32 = 0x0001_0500;
const OP_CAPABILITY: u16 = 17;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_INT16: u32 = 22;

const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const SC_OUTPUT: u32 = 3;
const DEC_LOCATION: u32 = 30;
const DEC_INDEX: u32 = 32;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn open_executor(label: &str) -> Option<D3d12VkExecutor> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry491 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry491] {label}: adapter=`{}` vendor=0x{:04x} dual_src={} logic_op={} multi_vp={} gs={} pstats={}",
        info.device_name,
        info.vendor_id,
        vk_dev.supports_dual_src_blend(),
        vk_dev.supports_logic_op(),
        vk_dev.supports_multi_viewport(),
        vk_dev.supports_geometry_shader(),
        vk_dev.supports_pipeline_statistics_query(),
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

fn collect_dxbc_struct_strides(bytes: &[u8]) -> (BTreeMap<u32, u32>, BTreeMap<u32, u32>) {
    let container = parse_dxbc_container(bytes).expect("parse_dxbc_container");
    let prog = container.sm5_program.as_ref().expect("SM5 program present");
    let mut srv = BTreeMap::new();
    let mut uav = BTreeMap::new();
    for insn in &prog.instructions {
        let target = match insn.opcode {
            Sm5Opcode::DclResourceStructured => &mut srv,
            Sm5Opcode::DclUavStructured => &mut uav,
            _ => continue,
        };
        if let (Some(op), Some(&stride)) = (insn.operands.first(), insn.scalar_args.first()) {
            let slot = if op.indices.len() >= 2 {
                op.indices[1]
            } else {
                op.indices.first().copied().unwrap_or(0)
            };
            target.insert(slot, stride);
        }
    }
    (srv, uav)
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

fn dsv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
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

fn buf_slot(spirv_binding: u32, res_id: u64, size_bytes: u64, is_uav: bool) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: if is_uav { 4 } else { 2 },
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size: size_bytes,
        },
    }
}

fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    rtv_format: u32,
    dsv_format: u32,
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
        front_ccw: true,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: dsv_format != 0,
        depth_write: dsv_format != 0,
        depth_func: if dsv_format != 0 {
            D3D12_COMPARISON_FUNC_LESS
        } else {
            D3D12_COMPARISON_FUNC_ALWAYS
        },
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
        dst_blend: [0; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [0; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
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
            "{label} channel {c}: actual={actual:?} expected={expected:?} (tol={tol})"
        );
    }
}

fn f32_to_f16_ieee(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 255 {
        return sign | if mant != 0 { 0x7E00 } else { 0x7C00 };
    }
    let half_exp = exp - 112;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - half_exp) as u32;
        let rounded = (m + (1u32 << (shift - 1))) >> shift;
        return sign | (rounded as u16);
    }
    let rounded_mant = (mant + 0x1000) >> 13;
    if rounded_mant == 0x400 {
        return sign | (((half_exp + 1) as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | (rounded_mant as u16)
}

fn pack_u16_slice(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

struct SpvBuilder {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            words: vec![SPV_MAGIC, SPV_VERSION_1_5, 0, 0, 0],
            next_id: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let out = self.next_id;
        self.next_id += 1;
        out
    }

    fn op(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn op_str(&mut self, opcode: u16, prefix: &[u32], text: &str, suffix: &[u32]) {
        let bytes = text.as_bytes();
        let str_words = (bytes.len() + 4) / 4;
        let wc = (1 + prefix.len() + str_words + suffix.len()) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(prefix);
        for chunk in 0..str_words {
            let mut word = 0u32;
            for b in 0..4 {
                let idx = chunk * 4 + b;
                if idx < bytes.len() {
                    word |= u32::from(bytes[idx]) << (b * 8);
                }
            }
            self.words.push(word);
        }
        self.words.extend_from_slice(suffix);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Dual-source fragment shader outputting `src0` at `(location=0, index=0)` and
/// `src1` at `(location=0, index=1)`.
fn build_fs_dual_source(src0: [f32; 4], src1: [f32; 4]) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v4f_ty = b.id();
    let ptr_out_v4f = b.id();
    let out_0 = b.id();
    let out_1 = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let c0 = [b.id(), b.id(), b.id(), b.id()];
    let c0_vec = b.id();
    let c1 = [b.id(), b.id(), b.id(), b.id()];
    let c1_vec = b.id();

    b.op(17, &[CAP_SHADER]);
    b.op(14, &[0, 1]);
    b.op_str(15, &[EXEC_MODEL_FRAGMENT, main_fn], "main", &[out_0, out_1]);
    b.op(16, &[main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    b.op(71, &[out_0, DEC_LOCATION, 0]);
    b.op(71, &[out_0, DEC_INDEX, 0]);
    b.op(71, &[out_1, DEC_LOCATION, 0]);
    b.op(71, &[out_1, DEC_INDEX, 1]);

    b.op(19, &[void_ty]);
    b.op(33, &[fn_ty, void_ty]);
    b.op(22, &[f32_ty, 32]);
    b.op(23, &[v4f_ty, f32_ty, 4]);
    b.op(32, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    b.op(59, &[ptr_out_v4f, out_0, SC_OUTPUT]);
    b.op(59, &[ptr_out_v4f, out_1, SC_OUTPUT]);
    for i in 0..4 {
        b.op(43, &[f32_ty, c0[i], src0[i].to_bits()]);
    }
    b.op(44, &[v4f_ty, c0_vec, c0[0], c0[1], c0[2], c0[3]]);
    for i in 0..4 {
        b.op(43, &[f32_ty, c1[i], src1[i].to_bits()]);
    }
    b.op(44, &[v4f_ty, c1_vec, c1[0], c1[1], c1[2], c1[3]]);

    b.op(54, &[void_ty, main_fn, 0, fn_ty]);
    b.op(248, &[entry_lbl]);
    b.op(62, &[out_0, c0_vec]);
    b.op(62, &[out_1, c1_vec]);
    b.op(253, &[]);
    b.op(56, &[]);
    let words = b.finish();
    validate_spirv(&words).expect("validate dual-src fragment shader");
    words
}

/// Fragment shader outputting a constant `uvec4` for `R8G8B8A8_UINT` logic op verification.
fn build_fs_const_uvec4(rgba: [u32; 4]) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let u32_ty = b.id();
    let v4u_ty = b.id();
    let ptr_out_v4u = b.id();
    let out_0 = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let c = [b.id(), b.id(), b.id(), b.id()];
    let c_vec = b.id();

    b.op(17, &[CAP_SHADER]);
    b.op(14, &[0, 1]);
    b.op_str(15, &[EXEC_MODEL_FRAGMENT, main_fn], "main", &[out_0]);
    b.op(16, &[main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    b.op(71, &[out_0, DEC_LOCATION, 0]);

    b.op(19, &[void_ty]);
    b.op(33, &[fn_ty, void_ty]);
    b.op(21, &[u32_ty, 32, 0]);
    b.op(23, &[v4u_ty, u32_ty, 4]);
    b.op(32, &[ptr_out_v4u, SC_OUTPUT, v4u_ty]);
    b.op(59, &[ptr_out_v4u, out_0, SC_OUTPUT]);
    for i in 0..4 {
        b.op(43, &[u32_ty, c[i], rgba[i]]);
    }
    b.op(44, &[v4u_ty, c_vec, c[0], c[1], c[2], c[3]]);

    b.op(54, &[void_ty, main_fn, 0, fn_ty]);
    b.op(248, &[entry_lbl]);
    b.op(62, &[out_0, c_vec]);
    b.op(253, &[]);
    b.op(56, &[]);
    let words = b.finish();
    validate_spirv(&words).expect("validate uvec4 fragment shader");
    words
}

// ============================================================================
// Test 1: Entry #488 SM5 16-bit stride=2 and stride=6 sub-word atomics on GPU
// ============================================================================

#[test]
fn entry491_sm5_16bit_stride2_and_stride6_subword_atomic_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut exec) = open_executor("sm5_16bit_stride2_6") else {
        return;
    };

    const COUNT: usize = 128;
    const GUARD_WORDS: usize = 8;

    let cs_hlsl = r#"
StructuredBuffer<uint16_t> gInU16 : register(t0);
StructuredBuffer<int16_t> gInI16 : register(t1);
StructuredBuffer<float16_t> gInF16 : register(t2);
StructuredBuffer<float16_t3> gInF16V3 : register(t3);

RWStructuredBuffer<uint16_t> gOutU16 : register(u0);
RWStructuredBuffer<int16_t> gOutI16 : register(u1);
RWStructuredBuffer<float16_t> gOutF16 : register(u2);
RWStructuredBuffer<float16_t3> gOutF16V3 : register(u3);

RWStructuredBuffer<uint> gChkU : register(u4);
RWStructuredBuffer<int> gChkI : register(u5);
RWStructuredBuffer<float> gChkF : register(u6);
RWStructuredBuffer<float4> gChkF3 : register(u7);

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;

    uint16_t u = gInU16[i];
    gChkU[i] = (uint)u;
    gOutU16[i] = (uint16_t)(u ^ uint16_t(0x00A5u));

    int16_t s = gInI16[i];
    gChkI[i] = (int)s;
    gOutI16[i] = s;

    float16_t f = gInF16[i];
    gChkF[i] = (float)f;
    gOutF16[i] = f;

    float16_t3 v3 = gInF16V3[i];
    gChkF3[i] = float4((float)v3.x, (float)v3.y, (float)v3.z, 1.0);
    gOutF16V3[i] = v3;
}
"#;

    let dxbc_opts = HlslCompileOptions {
        source_name: "e491_16bit_s2_s6",
        entry_point: "main",
        target: "cs_6_6",
        defines: &[],
        flags: 0,
    };
    let dxbc = compile_hlsl_to_dxbc(cs_hlsl, &dxbc_opts).expect("compile_hlsl_to_dxbc");
    let (srv_strides, uav_strides) = collect_dxbc_struct_strides(&dxbc);
    assert_eq!(srv_strides.get(&0).copied(), Some(2), "t0 uint16_t stride");
    assert_eq!(srv_strides.get(&1).copied(), Some(2), "t1 int16_t stride");
    assert_eq!(srv_strides.get(&2).copied(), Some(2), "t2 float16_t stride");
    assert_eq!(
        srv_strides.get(&3).copied(),
        Some(6),
        "t3 float16_t3 stride"
    );
    assert_eq!(uav_strides.get(&0).copied(), Some(2), "u0 uint16_t stride");
    assert_eq!(uav_strides.get(&1).copied(), Some(2), "u1 int16_t stride");
    assert_eq!(uav_strides.get(&2).copied(), Some(2), "u2 float16_t stride");
    assert_eq!(
        uav_strides.get(&3).copied(),
        Some(6),
        "u3 float16_t3 stride"
    );

    let (cs_spv, cs_bindings) = compile_hlsl_opt("e491_16bit_s2_s6", cs_hlsl, "main", "cs_6_6", 0);

    let mut has_f16_cap = false;
    let mut has_i16_cap = false;
    let mut atomic_and_count = 0usize;
    let mut atomic_or_count = 0usize;
    for (op, ops) in iter_spv(&cs_spv) {
        if op == OP_CAPABILITY && ops.first() == Some(&CAP_FLOAT16) {
            has_f16_cap = true;
        }
        if op == OP_CAPABILITY && ops.first() == Some(&CAP_INT16) {
            has_i16_cap = true;
        }
        if op == OP_ATOMIC_AND {
            atomic_and_count += 1;
        }
        if op == OP_ATOMIC_OR {
            atomic_or_count += 1;
        }
    }
    assert!(
        !has_f16_cap && !has_i16_cap,
        "SM5-routed 16-bit shader must not declare Float16/Int16 capability"
    );
    assert!(
        atomic_and_count >= 4 && atomic_or_count >= 4,
        "expected OpAtomicAnd/OpAtomicOr sub-word stores, got and={atomic_and_count} or={atomic_or_count}"
    );

    // Prepare 128 elements for each type, exercising edge values (-0.0, 65504.0, -32768, 32767).
    let mut in_u16 = Vec::with_capacity(COUNT);
    let mut in_i16 = Vec::with_capacity(COUNT);
    let mut in_f16_bits = Vec::with_capacity(COUNT);
    let mut exp_f32 = Vec::with_capacity(COUNT);
    let mut in_f16v3_bits = Vec::with_capacity(COUNT * 3);
    let mut exp_f32v3 = Vec::with_capacity(COUNT);

    let special_f32: [f32; 8] = [1.0, -0.0, 65504.0, -0.5, 0.0625, -3.25, 0.0, 42.5];
    let special_i16: [i16; 8] = [-32768, -1, 32767, 0, -1234, 42, -56, 17];

    for i in 0..COUNT {
        in_u16.push(((i * 0x0113 + 0x1234) & 0xFFFF) as u16);

        let sv = if i < special_i16.len() {
            special_i16[i]
        } else {
            ((i as i32) * 257 - 16384) as i16
        };
        in_i16.push(sv);

        let fv = if i < special_f32.len() {
            special_f32[i]
        } else {
            let sign = if (i & 1) == 0 { 1.0 } else { -1.0 };
            sign * (((i % 32) + 1) as f32) * 0.25
        };
        let fb = f32_to_f16_ieee(fv);
        in_f16_bits.push(fb);
        exp_f32.push(fv);

        let v3 = [
            (((i % 17) as f32) - 8.0) * 0.5,
            if (i & 1) == 0 {
                -0.0
            } else {
                ((i % 19) + 1) as f32 * 0.25
            },
            (((i % 13) as f32) - 6.0) * 1.5,
        ];
        exp_f32v3.push(v3);
        for &c in &v3 {
            in_f16v3_bits.push(f32_to_f16_ieee(c));
        }
    }

    let in_u16_bytes = pack_u16_slice(&in_u16);
    let in_i16_bytes = pack_u16_slice(&in_i16.iter().map(|&v| v as u16).collect::<Vec<_>>());
    let in_f16_bytes = pack_u16_slice(&in_f16_bits);
    let in_f16v3_bytes = pack_u16_slice(&in_f16v3_bits);

    let stride2_data_bytes = (COUNT * 2) as u64;
    let stride2_buf_bytes = stride2_data_bytes + (GUARD_WORDS * 4) as u64;
    let stride6_data_bytes = (COUNT * 6) as u64;
    let stride6_buf_bytes = stride6_data_bytes + (GUARD_WORDS * 4) as u64;
    let chk_u_bytes = (COUNT * 4) as u64;
    let chk_i_bytes = (COUNT * 4) as u64;
    let chk_f_bytes = (COUNT * 4) as u64;
    let chk_f3_bytes = (COUNT * 16) as u64;

    let guard_fill = vec![0xDEAD_BEEFu32; (stride6_buf_bytes as usize) / 4];
    let guard_bytes: Vec<u8> = guard_fill.iter().flat_map(|w| w.to_le_bytes()).collect();

    let t0_id = 491_100u64;
    let t1_id = 491_101u64;
    let t2_id = 491_102u64;
    let t3_id = 491_103u64;
    let u0_id = 491_110u64;
    let u1_id = 491_111u64;
    let u2_id = 491_112u64;
    let u3_id = 491_113u64;
    let u4_id = 491_114u64;
    let u5_id = 491_115u64;
    let u6_id = 491_116u64;
    let u7_id = 491_117u64;

    let rb_u0 = 491_120u64;
    let rb_u1 = 491_121u64;
    let rb_u2 = 491_122u64;
    let rb_u3 = 491_123u64;
    let rb_u4 = 491_124u64;
    let rb_u5 = 491_125u64;
    let rb_u6 = 491_126u64;
    let rb_u7 = 491_127u64;

    let pso_id = 491_130u64;

    let resources = vec![
        buf_spec(t0_id, stride2_buf_bytes, true, false),
        buf_spec(t1_id, stride2_buf_bytes, true, false),
        buf_spec(t2_id, stride2_buf_bytes, true, false),
        buf_spec(t3_id, stride6_buf_bytes, true, false),
        buf_spec(u0_id, stride2_buf_bytes, true, false),
        buf_spec(u1_id, stride2_buf_bytes, true, false),
        buf_spec(u2_id, stride2_buf_bytes, true, false),
        buf_spec(u3_id, stride6_buf_bytes, true, false),
        buf_spec(u4_id, chk_u_bytes, false, false),
        buf_spec(u5_id, chk_i_bytes, false, false),
        buf_spec(u6_id, chk_f_bytes, false, false),
        buf_spec(u7_id, chk_f3_bytes, false, false),
        buf_spec(rb_u0, stride2_buf_bytes, false, true),
        buf_spec(rb_u1, stride2_buf_bytes, false, true),
        buf_spec(rb_u2, stride2_buf_bytes, false, true),
        buf_spec(rb_u3, stride6_buf_bytes, false, true),
        buf_spec(rb_u4, chk_u_bytes, false, true),
        buf_spec(rb_u5, chk_i_bytes, false, true),
        buf_spec(rb_u6, chk_f_bytes, false, true),
        buf_spec(rb_u7, chk_f3_bytes, false, true),
    ];

    let s2_guard = &guard_bytes[..stride2_buf_bytes as usize];
    let s6_guard = &guard_bytes[..stride6_buf_bytes as usize];
    let uploads = [
        (t0_id, in_u16_bytes.as_slice()),
        (t1_id, in_i16_bytes.as_slice()),
        (t2_id, in_f16_bytes.as_slice()),
        (t3_id, in_f16v3_bytes.as_slice()),
        (u0_id, s2_guard),
        (u1_id, s2_guard),
        (u2_id, s2_guard),
        (u3_id, s6_guard),
    ];

    let readbacks = [
        (rb_u0, stride2_buf_bytes as usize),
        (rb_u1, stride2_buf_bytes as usize),
        (rb_u2, stride2_buf_bytes as usize),
        (rb_u3, stride6_buf_bytes as usize),
        (rb_u4, chk_u_bytes as usize),
        (rb_u5, chk_i_bytes as usize),
        (rb_u6, chk_f_bytes as usize),
        (rb_u7, chk_f3_bytes as usize),
    ];

    let b_t0 = find_binding(&cs_bindings, DxbcBindingKind::StructuredSrv, 0);
    let b_t1 = find_binding(&cs_bindings, DxbcBindingKind::StructuredSrv, 1);
    let b_t2 = find_binding(&cs_bindings, DxbcBindingKind::StructuredSrv, 2);
    let b_t3 = find_binding(&cs_bindings, DxbcBindingKind::StructuredSrv, 3);
    let b_u0 = find_binding(&cs_bindings, DxbcBindingKind::StructuredUav, 0);
    let b_u1 = find_binding(&cs_bindings, DxbcBindingKind::StructuredUav, 1);
    let b_u2 = find_binding(&cs_bindings, DxbcBindingKind::StructuredUav, 2);
    let b_u3 = find_binding(&cs_bindings, DxbcBindingKind::StructuredUav, 3);
    let b_u4 = find_binding(&cs_bindings, DxbcBindingKind::StructuredUav, 4);
    let b_u5 = find_binding(&cs_bindings, DxbcBindingKind::StructuredUav, 5);
    let b_u6 = find_binding(&cs_bindings, DxbcBindingKind::StructuredUav, 6);
    let b_u7 = find_binding(&cs_bindings, DxbcBindingKind::StructuredUav, 7);

    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id,
            bindings: vec![
                buf_slot(b_t0, t0_id, stride2_buf_bytes, false),
                buf_slot(b_t1, t1_id, stride2_buf_bytes, false),
                buf_slot(b_t2, t2_id, stride2_buf_bytes, false),
                buf_slot(b_t3, t3_id, stride6_buf_bytes, false),
                buf_slot(b_u0, u0_id, stride2_buf_bytes, true),
                buf_slot(b_u1, u1_id, stride2_buf_bytes, true),
                buf_slot(b_u2, u2_id, stride2_buf_bytes, true),
                buf_slot(b_u3, u3_id, stride6_buf_bytes, true),
                buf_slot(b_u4, u4_id, chk_u_bytes, true),
                buf_slot(b_u5, u5_id, chk_i_bytes, true),
                buf_slot(b_u6, u6_id, chk_f_bytes, true),
                buf_slot(b_u7, u7_id, chk_f3_bytes, true),
            ],
            x: 2, // 2 * 64 = 128 parallel threads sharing 32-bit words
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_u0,
            dst_offset: 0,
            src_id: u0_id,
            src_offset: 0,
            num_bytes: stride2_buf_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_u1,
            dst_offset: 0,
            src_id: u1_id,
            src_offset: 0,
            num_bytes: stride2_buf_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_u2,
            dst_offset: 0,
            src_id: u2_id,
            src_offset: 0,
            num_bytes: stride2_buf_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_u3,
            dst_offset: 0,
            src_id: u3_id,
            src_offset: 0,
            num_bytes: stride6_buf_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_u4,
            dst_offset: 0,
            src_id: u4_id,
            src_offset: 0,
            num_bytes: chk_u_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_u5,
            dst_offset: 0,
            src_id: u5_id,
            src_offset: 0,
            num_bytes: chk_i_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_u6,
            dst_offset: 0,
            src_id: u6_id,
            src_offset: 0,
            num_bytes: chk_f_bytes,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_u7,
            dst_offset: 0,
            src_id: u7_id,
            src_offset: 0,
            num_bytes: chk_f3_bytes,
        },
    ];

    exec.execute_batch(
        &resources,
        &uploads,
        &readbacks,
        &[],
        &[D3d12ExecComputePsoSpec {
            id: pso_id,
            cs_spirv: cs_spv,
            bindings: convert_bindings(&cs_bindings, 0),
        }],
        &cmds,
        None,
    )
    .expect("execute 16-bit stride2/stride6 compute batch");

    let out_u0 = exec
        .readback_buffer_bytes_wait(rb_u0, stride2_buf_bytes as usize)
        .expect("readback u0");
    let out_u1 = exec
        .readback_buffer_bytes_wait(rb_u1, stride2_buf_bytes as usize)
        .expect("readback u1");
    let out_u2 = exec
        .readback_buffer_bytes_wait(rb_u2, stride2_buf_bytes as usize)
        .expect("readback u2");
    let out_u3 = exec
        .readback_buffer_bytes_wait(rb_u3, stride6_buf_bytes as usize)
        .expect("readback u3");
    let chk_u = exec
        .readback_buffer_bytes_wait(rb_u4, chk_u_bytes as usize)
        .expect("readback u4");
    let chk_i = exec
        .readback_buffer_bytes_wait(rb_u5, chk_i_bytes as usize)
        .expect("readback u5");
    let chk_f = exec
        .readback_buffer_bytes_wait(rb_u6, chk_f_bytes as usize)
        .expect("readback u6");
    let chk_f3 = exec
        .readback_buffer_bytes_wait(rb_u7, chk_f3_bytes as usize)
        .expect("readback u7");

    for i in 0..COUNT {
        // uint16_t stride=2
        let got_chk_u = u32::from_le_bytes(chk_u[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(got_chk_u, u32::from(in_u16[i]), "uint16_t[{i}] unpack");
        let got_out_u = u16::from_le_bytes(out_u0[i * 2..i * 2 + 2].try_into().unwrap());
        assert_eq!(
            got_out_u,
            in_u16[i] ^ 0x00A5u16,
            "uint16_t[{i}] atomic sub-word write"
        );

        // int16_t stride=2 (sign extension + round-trip)
        let got_chk_i = i32::from_le_bytes(chk_i[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(got_chk_i, i32::from(in_i16[i]), "int16_t[{i}] sign extend");
        let got_out_i = i16::from_le_bytes(out_u1[i * 2..i * 2 + 2].try_into().unwrap());
        assert_eq!(
            got_out_i, in_i16[i],
            "int16_t[{i}] atomic sub-word round-trip"
        );

        // float16_t stride=2 (exact bits including -0.0)
        let got_chk_f_bits = u32::from_le_bytes(chk_f[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(
            got_chk_f_bits,
            exp_f32[i].to_bits(),
            "float16_t[{i}] unpack bits (got 0x{got_chk_f_bits:08x}, exp 0x{:08x})",
            exp_f32[i].to_bits()
        );
        let got_out_f = u16::from_le_bytes(out_u2[i * 2..i * 2 + 2].try_into().unwrap());
        assert_eq!(
            got_out_f, in_f16_bits[i],
            "float16_t[{i}] atomic sub-word round-trip"
        );

        // float16_t3 stride=6 (cross-word shared 32-bit atomic writes)
        for c in 0..3 {
            let off = i * 16 + c * 4;
            let got_bits = u32::from_le_bytes(chk_f3[off..off + 4].try_into().unwrap());
            assert_eq!(
                got_bits,
                exp_f32v3[i][c].to_bits(),
                "float16_t3[{i}].{c} unpack bits"
            );
            let h_off = (i * 3 + c) * 2;
            let got_h = u16::from_le_bytes(out_u3[h_off..h_off + 2].try_into().unwrap());
            assert_eq!(
                got_h,
                in_f16v3_bits[i * 3 + c],
                "float16_t3[{i}].{c} atomic sub-word round-trip"
            );
        }
    }

    // Verify guard words beyond the tightly packed element arrays stay untouched.
    for g in 0..GUARD_WORDS {
        let s2_off = (stride2_data_bytes as usize) + g * 4;
        let s6_off = (stride6_data_bytes as usize) + g * 4;
        assert_eq!(
            u32::from_le_bytes(out_u0[s2_off..s2_off + 4].try_into().unwrap()),
            0xDEAD_BEEF,
            "u0 guard word {g}"
        );
        assert_eq!(
            u32::from_le_bytes(out_u1[s2_off..s2_off + 4].try_into().unwrap()),
            0xDEAD_BEEF,
            "u1 guard word {g}"
        );
        assert_eq!(
            u32::from_le_bytes(out_u2[s2_off..s2_off + 4].try_into().unwrap()),
            0xDEAD_BEEF,
            "u2 guard word {g}"
        );
        assert_eq!(
            u32::from_le_bytes(out_u3[s6_off..s6_off + 4].try_into().unwrap()),
            0xDEAD_BEEF,
            "u3 guard word {g}"
        );
    }
    eprintln!(
        "[entry491::sm5_16bit_stride2_6] PASS count={COUNT} atomic_and={atomic_and_count} atomic_or={atomic_or_count}"
    );
}

// ============================================================================
// Test 2: Occlusion, BinaryOcclusion, PipelineStatistics, and Timestamps
// ============================================================================

#[test]
fn entry491_occlusion_pipeline_stats_and_timestamp_queries_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut exec) = open_executor("queries_all") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;

    let supports_pstats = exec.vk_device().supports_pipeline_statistics_query();
    let ts_period_ns = exec.vk_device().adapter_info().timestamp_period_ns();
    let ts_valid_bits = exec
        .vk_device()
        .adapter_info()
        .graphics_timestamp_valid_bits;
    let ts_freq = timestamp_frequency_hz(ts_period_ns, ts_valid_bits);

    // Three quads drawn purely from SV_VertexID (no vertex buffer needed):
    // - left  [x in -1..0, y in -1..0] -> 32x32 = 1024 pixels (occluder at z=0.2)
    // - right [x in  0..1, y in -1..0] -> 32x32 = 1024 pixels (visible at z=0.5)
    // - left  [x in -1..0, y in -1..0] -> 32x32 = 1024 pixels (occluded at z=0.5)
    let make_quad_vs = |x0: f32, x1: f32, y0: f32, y1: f32, z: f32| -> String {
        format!(
            r#"
float4 main(uint vid : SV_VertexID) : SV_Position {{
    float2 p;
    if (vid == 0) p = float2({x0}, {y0});
    else if (vid == 1) p = float2({x1}, {y0});
    else if (vid == 2) p = float2({x0}, {y1});
    else if (vid == 3) p = float2({x1}, {y0});
    else if (vid == 4) p = float2({x1}, {y1});
    else p = float2({x0}, {y1});
    return float4(p, {z}, 1.0);
}}
"#
        )
    };
    let ps_hlsl = |r: f32, g: f32, b: f32| -> String {
        format!("float4 main() : SV_Target0 {{ return float4({r}, {g}, {b}, 1.0); }}")
    };

    let (vs_occ_src, _) = compile_hlsl_opt(
        "e491_q_vs_occ",
        &make_quad_vs(-1.0, 0.0, -1.0, 0.0, 0.2),
        "main",
        "vs_5_0",
        0,
    );
    let (vs_vis_quad, _) = compile_hlsl_opt(
        "e491_q_vs_vis",
        &make_quad_vs(0.0, 1.0, -1.0, 0.0, 0.5),
        "main",
        "vs_5_0",
        0,
    );
    let (vs_hid_quad, _) = compile_hlsl_opt(
        "e491_q_vs_hid",
        &make_quad_vs(-1.0, 0.0, -1.0, 0.0, 0.5),
        "main",
        "vs_5_0",
        0,
    );
    let (ps_red, _) = compile_hlsl_opt(
        "e491_q_ps_r",
        &ps_hlsl(1.0, 0.0, 0.0),
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_grn, _) = compile_hlsl_opt(
        "e491_q_ps_g",
        &ps_hlsl(0.0, 1.0, 0.0),
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_blu, _) = compile_hlsl_opt(
        "e491_q_ps_b",
        &ps_hlsl(0.0, 0.0, 1.0),
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let pso_blocker = default_gfx_pso(
        491_201,
        vs_occ_src,
        ps_red,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    let mut pso_vis = default_gfx_pso(
        491_202,
        vs_vis_quad,
        ps_grn,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_vis.depth_write = false;
    let mut pso_hid = default_gfx_pso(
        491_203,
        vs_hid_quad,
        ps_blu,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_hid.depth_write = false;

    let rt_id = 491_210u64;
    let ds_id = 491_211u64;
    let rb_occ = 491_220u64;
    let rb_bin = 491_221u64;
    let rb_pstats = 491_222u64;
    let rb_ts = 491_223u64;

    let qh_occ = 491_230u64;
    let qh_bin = 491_231u64;
    let qh_pstats = 491_232u64;
    let qh_ts = 491_233u64;

    exec.create_query_heap(qh_occ, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 4)
        .expect("create occ heap");
    exec.create_query_heap(qh_bin, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 4)
        .expect("create bin occ heap");
    if supports_pstats {
        exec.create_query_heap(qh_pstats, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 4)
            .expect("create pstats heap");
    }
    exec.create_query_heap(qh_ts, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 4)
        .expect("create timestamp heap");

    let pstats_bytes = D3D12_PIPELINE_STATISTICS_STRIDE_BYTES * 2;
    let resources = vec![
        rtv_spec(rt_id, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        dsv_spec(ds_id, W, H, DXGI_FORMAT_D32_FLOAT),
        buf_spec(rb_occ, 16, false, true),
        buf_spec(rb_bin, 16, false, true),
        buf_spec(rb_pstats, pstats_bytes, false, true),
        buf_spec(rb_ts, 32, false, true),
    ];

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
            resource_id: ds_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ds_id, 0)),
        },
        // Draw depth blocker on left quadrant at z = 0.2.
        D3d12ExecCommand::DrawInstanced {
            pso_id: 491_201,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Timestamp 0 before visible quad.
        D3d12ExecCommand::EndQuery {
            query_heap_id: qh_ts,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 0,
        },
        D3d12ExecCommand::BeginQuery {
            query_heap_id: qh_occ,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        D3d12ExecCommand::BeginQuery {
            query_heap_id: qh_bin,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 0,
        },
    ];
    if supports_pstats {
        cmds.push(D3d12ExecCommand::BeginQuery {
            query_heap_id: qh_pstats,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        });
    }
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 491_202,
        bindings: Vec::new(),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    if supports_pstats {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: qh_pstats,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        });
    }
    cmds.extend_from_slice(&[
        D3d12ExecCommand::EndQuery {
            query_heap_id: qh_bin,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: qh_occ,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        // Timestamp 1 after visible quad / before occluded quad.
        D3d12ExecCommand::EndQuery {
            query_heap_id: qh_ts,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 1,
        },
        D3d12ExecCommand::BeginQuery {
            query_heap_id: qh_occ,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
        D3d12ExecCommand::BeginQuery {
            query_heap_id: qh_bin,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 1,
        },
    ]);
    if supports_pstats {
        cmds.push(D3d12ExecCommand::BeginQuery {
            query_heap_id: qh_pstats,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 1,
        });
    }
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 491_203,
        bindings: Vec::new(),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    if supports_pstats {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: qh_pstats,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 1,
        });
    }
    cmds.extend_from_slice(&[
        D3d12ExecCommand::EndQuery {
            query_heap_id: qh_bin,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 1,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: qh_occ,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
        // Timestamp 2 after occluded quad.
        D3d12ExecCommand::EndQuery {
            query_heap_id: qh_ts,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 2,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: qh_occ,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            start_index: 0,
            num_queries: 2,
            dst_res_id: rb_occ,
            aligned_dst_offset: 0,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: qh_bin,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            start_index: 0,
            num_queries: 2,
            dst_res_id: rb_bin,
            aligned_dst_offset: 0,
        },
    ]);
    if supports_pstats {
        cmds.push(D3d12ExecCommand::ResolveQueryData {
            query_heap_id: qh_pstats,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            start_index: 0,
            num_queries: 2,
            dst_res_id: rb_pstats,
            aligned_dst_offset: 0,
        });
    }
    cmds.push(D3d12ExecCommand::ResolveQueryData {
        query_heap_id: qh_ts,
        query_type: D3D12_QUERY_TYPE_TIMESTAMP,
        start_index: 0,
        num_queries: 3,
        dst_res_id: rb_ts,
        aligned_dst_offset: 0,
    });

    let mut readbacks = vec![(rb_occ, 16), (rb_bin, 16), (rb_ts, 24)];
    if supports_pstats {
        readbacks.push((rb_pstats, pstats_bytes as usize));
    }

    exec.execute_batch(
        &resources,
        &[],
        &readbacks,
        &[pso_blocker, pso_vis, pso_hid],
        &[],
        &cmds,
        None,
    )
    .expect("execute combined query batch");

    let occ_bytes = exec
        .readback_buffer_bytes_wait(rb_occ, 16)
        .expect("readback occ");
    let occ_vis = u64::from_le_bytes(occ_bytes[0..8].try_into().unwrap());
    let occ_hid = u64::from_le_bytes(occ_bytes[8..16].try_into().unwrap());
    assert_eq!(occ_vis, 1024, "visible 32x32 quad exact sample count");
    assert_eq!(occ_hid, 0, "depth-occluded 32x32 quad exact sample count");

    let bin_bytes = exec
        .readback_buffer_bytes_wait(rb_bin, 16)
        .expect("readback bin occ");
    let bin_vis = u64::from_le_bytes(bin_bytes[0..8].try_into().unwrap());
    let bin_hid = u64::from_le_bytes(bin_bytes[8..16].try_into().unwrap());
    assert!(bin_vis > 0, "binary occlusion visible must be > 0");
    assert_eq!(bin_hid, 0, "binary occlusion hidden must be 0");

    let ts_bytes = exec
        .readback_buffer_bytes_wait(rb_ts, 24)
        .expect("readback timestamps");
    let t0 = u64::from_le_bytes(ts_bytes[0..8].try_into().unwrap());
    let t1 = u64::from_le_bytes(ts_bytes[8..16].try_into().unwrap());
    let t2 = u64::from_le_bytes(ts_bytes[16..24].try_into().unwrap());
    assert!(t0 > 0, "timestamp t0 must be > 0");
    assert!(
        t0 <= t1 && t1 <= t2,
        "GPU timestamps must be monotonic: t0={t0} t1={t1} t2={t2}"
    );

    if supports_pstats {
        let ps_bytes = exec
            .readback_buffer_bytes_wait(rb_pstats, pstats_bytes as usize)
            .expect("readback pstats");
        let read_stats = |idx: usize| -> [u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT] {
            let mut out = [0u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT];
            let base = idx * (D3D12_PIPELINE_STATISTICS_STRIDE_BYTES as usize);
            for (i, slot) in out.iter_mut().enumerate() {
                let off = base + i * 8;
                *slot = u64::from_le_bytes(ps_bytes[off..off + 8].try_into().unwrap());
            }
            out
        };
        let s_vis = read_stats(0);
        let s_hid = read_stats(1);
        // Field layout: 0=IAVertices, 1=IAPrimitives, 2=VSInvocations, 7=PSInvocations
        assert_eq!(s_vis[0], 6, "visible IA vertices");
        assert_eq!(s_vis[1], 2, "visible IA primitives");
        assert_eq!(s_vis[2], 6, "visible VS invocations");
        assert!(
            s_vis[7] >= 1024,
            "visible PS invocations must be >= 1024, got {}",
            s_vis[7]
        );
        assert_eq!(s_hid[0], 6, "occluded IA vertices");
        assert_eq!(s_hid[1], 2, "occluded IA primitives");
        assert_eq!(s_hid[2], 6, "occluded VS invocations");
        assert!(
            s_vis[7] > s_hid[7],
            "visible PS invocations ({}) must exceed occluded ({})",
            s_vis[7],
            s_hid[7]
        );
        eprintln!(
            "[entry491::queries] PASS occ=({occ_vis},{occ_hid}) bin=({bin_vis},{bin_hid}) pstats_vis_ps={} pstats_hid_ps={} ts=({t0},{t1},{t2}) freq_hz={ts_freq}",
            s_vis[7], s_hid[7]
        );
    } else {
        eprintln!(
            "[entry491::queries] PASS occ=({occ_vis},{occ_hid}) bin=({bin_vis},{bin_hid}) pstats=unsupported ts=({t0},{t1},{t2}) freq_hz={ts_freq}"
        );
    }
}

// ============================================================================
// Test 3: Dual-source blend, Logic Ops (XOR/AND), and 4x MSAA AlphaToCoverage
// ============================================================================

#[test]
fn entry491_dual_source_blend_logic_op_and_alpha_to_coverage_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut exec) = open_executor("dualsrc_logicop_a2c") else {
        return;
    };

    const W: u32 = 16;
    const H: u32 = 16;
    const ROW_PITCH: u32 = 256;
    const BUF_BYTES: u64 = (ROW_PITCH * H) as u64;

    let vs_fullscreen_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = (vid == 0) ? float2(-1.0, -1.0)
             : (vid == 1) ? float2( 3.0, -1.0)
                          : float2(-1.0,  3.0);
    return float4(p, 0.0, 1.0);
}
"#;
    let (vs_fs, _) = compile_hlsl_opt("e491_b_vs_fs", vs_fullscreen_hlsl, "main", "vs_5_0", 0);

    // Part A: Dual-source blend (SRC1_COLOR / INV_SRC1_COLOR + SRC1_ALPHA / INV_SRC1_ALPHA).
    let do_dual_src = exec.vk_device().supports_dual_src_blend();
    let do_logic_op = exec.vk_device().supports_logic_op();

    let mut resources = Vec::new();
    let mut gfx_psos = Vec::new();
    let mut cmds = Vec::new();
    let mut readbacks = Vec::new();

    if do_dual_src {
        let src0 = [0.8f32, 0.6, 0.2, 0.8];
        let src1 = [0.5f32, 0.25, 0.75, 0.5];
        let ps_ds = build_fs_dual_source(src0, src1);
        let mut pso_ds =
            default_gfx_pso(491_301, vs_fs.clone(), ps_ds, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
        pso_ds.blend_enable[0] = true;
        pso_ds.src_blend[0] = D3D12_BLEND_SRC1_COLOR;
        pso_ds.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
        pso_ds.blend_op[0] = D3D12_BLEND_OP_ADD;
        pso_ds.src_blend_alpha[0] = D3D12_BLEND_SRC1_ALPHA;
        pso_ds.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;
        pso_ds.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;
        gfx_psos.push(pso_ds);

        resources.push(rtv_spec(491_310, W, H, DXGI_FORMAT_R8G8B8A8_UNORM));
        resources.push(buf_spec(491_311, BUF_BYTES, false, true));
        readbacks.push((491_311, BUF_BYTES as usize));
        cmds.extend_from_slice(&[
            D3d12ExecCommand::ClearRtv {
                resource_id: 491_310,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.2, 0.4, 0.8, 0.4],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(491_310, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 491_301,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 491_311,
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: 491_310,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    // Part B: Logic Ops (XOR then AND) on R8G8B8A8_UNORM and R8G8B8A8_UINT.
    if do_logic_op {
        let ps_unorm_xor_hlsl = format!(
            "float4 main() : SV_Target0 {{ return float4({:.9}, {:.9}, {:.9}, {:.9}); }}",
            0x0Fu8 as f32 / 255.0,
            0xF0u8 as f32 / 255.0,
            0x55u8 as f32 / 255.0,
            0xAAu8 as f32 / 255.0,
        );
        let ps_unorm_and_hlsl = format!(
            "float4 main() : SV_Target0 {{ return float4({:.9}, {:.9}, {:.9}, {:.9}); }}",
            0xFFu8 as f32 / 255.0,
            0x0Fu8 as f32 / 255.0,
            0xF0u8 as f32 / 255.0,
            0x3Cu8 as f32 / 255.0,
        );
        let (ps_xor_unorm, _) = compile_hlsl_opt(
            "e491_lo_xor_u",
            &ps_unorm_xor_hlsl,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let (ps_and_unorm, _) = compile_hlsl_opt(
            "e491_lo_and_u",
            &ps_unorm_and_hlsl,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );

        let pso_xor_unorm = default_gfx_pso(
            491_302,
            vs_fs.clone(),
            ps_xor_unorm,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );
        exec.set_graphics_pso_logic_op(491_302, true, D3d12ExecLogicOp::Xor);
        let pso_and_unorm = default_gfx_pso(
            491_303,
            vs_fs.clone(),
            ps_and_unorm,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );
        exec.set_graphics_pso_logic_op(491_303, true, D3d12ExecLogicOp::And);

        let ps_xor_uint = build_fs_const_uvec4([0x0F, 0xF0, 0x55, 0xAA]);
        let ps_and_uint = build_fs_const_uvec4([0xFF, 0x0F, 0xF0, 0x3C]);
        let pso_xor_uint = default_gfx_pso(
            491_304,
            vs_fs.clone(),
            ps_xor_uint,
            DXGI_FORMAT_R8G8B8A8_UINT,
            0,
        );
        exec.set_graphics_pso_logic_op(491_304, true, D3d12ExecLogicOp::Xor);
        let pso_and_uint = default_gfx_pso(
            491_305,
            vs_fs.clone(),
            ps_and_uint,
            DXGI_FORMAT_R8G8B8A8_UINT,
            0,
        );
        exec.set_graphics_pso_logic_op(491_305, true, D3d12ExecLogicOp::And);

        gfx_psos.extend_from_slice(&[pso_xor_unorm, pso_and_unorm, pso_xor_uint, pso_and_uint]);
        resources.extend_from_slice(&[
            rtv_spec(491_320, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
            buf_spec(491_321, BUF_BYTES, false, true),
            buf_spec(491_322, BUF_BYTES, false, true),
            rtv_spec(491_323, W, H, DXGI_FORMAT_R8G8B8A8_UINT),
            buf_spec(491_324, BUF_BYTES, false, true),
            buf_spec(491_325, BUF_BYTES, false, true),
        ]);
        readbacks.extend_from_slice(&[
            (491_321, BUF_BYTES as usize),
            (491_322, BUF_BYTES as usize),
            (491_324, BUF_BYTES as usize),
            (491_325, BUF_BYTES as usize),
        ]);

        cmds.extend_from_slice(&[
            // UNORM: clear [0x55, 0xAA, 0x33, 0xCC] -> XOR -> readback -> AND -> readback
            D3d12ExecCommand::ClearRtv {
                resource_id: 491_320,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [
                    0x55u8 as f32 / 255.0,
                    0xAAu8 as f32 / 255.0,
                    0x33u8 as f32 / 255.0,
                    0xCCu8 as f32 / 255.0,
                ],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(491_320, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 491_302,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 491_321,
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: 491_320,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(491_320, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 491_303,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 491_322,
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: 491_320,
                src_mip: 0,
                src_array_slice: 0,
            },
            // UINT: clear [0x55, 0xAA, 0x33, 0xCC] -> XOR -> readback -> AND -> readback
            D3d12ExecCommand::ClearRtv {
                resource_id: 491_323,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0x55u8 as f32, 0xAAu8 as f32, 0x33u8 as f32, 0xCCu8 as f32],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(491_323, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 491_304,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 491_324,
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: 491_323,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(491_323, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 491_305,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 491_325,
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: 491_323,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    // Part C: 4x MSAA AlphaToCoverageEnable across 4 horizontal bands (a = 0.0, 0.25, 0.5, 1.0).
    let ps_a2c_hlsl = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    float a;
    if (pos.x < 4.0) a = 0.0;
    else if (pos.x < 8.0) a = 0.25;
    else if (pos.x < 12.0) a = 0.5;
    else a = 1.0;
    return float4(1.0, 0.0, 0.0, a);
}
"#;
    let (ps_a2c, _) = compile_hlsl_opt(
        "e491_a2c_ps",
        ps_a2c_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let mut pso_a2c = default_gfx_pso(491_306, vs_fs, ps_a2c, DXGI_FORMAT_R8G8B8A8_UNORM, 0)
        .with_alpha_to_coverage(true);
    pso_a2c.sample_count = 4;
    gfx_psos.push(pso_a2c);

    resources.extend_from_slice(&[
        rtv_msaa_spec(491_330, W, H, 4, DXGI_FORMAT_R8G8B8A8_UNORM),
        rtv_spec(491_331, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(491_332, BUF_BYTES, false, true),
    ]);
    readbacks.push((491_332, BUF_BYTES as usize));
    cmds.extend_from_slice(&[
        D3d12ExecCommand::ClearRtv {
            resource_id: 491_330,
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
            rtvs: vec![D3d12ExecRenderTarget::mip(491_330, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 491_306,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: 491_331,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 491_330,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 491_332,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 491_331,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    exec.execute_batch(&resources, &[], &readbacks, &gfx_psos, &[], &cmds, None)
        .expect("execute dual-src / logic-op / a2c batch");

    if do_dual_src {
        let ds_bytes = exec
            .readback_buffer_bytes_wait(491_311, BUF_BYTES as usize)
            .expect("readback dual-src");
        let px = read_rgba(&ds_bytes, ROW_PITCH as usize, 8, 8);
        // R: 0.8*0.5 + 0.2*0.5 = 0.5 (128)
        // G: 0.6*0.25 + 0.4*0.75 = 0.45 (115)
        // B: 0.2*0.75 + 0.8*0.25 = 0.35 (89)
        // A: 0.8*0.5 + 0.4*0.5 = 0.6 (153)
        assert_rgba_near(px, [128, 115, 89, 153], 2, "dual-src blend SRC1/INV_SRC1");
        eprintln!("[entry491::dual_src] PASS px={px:?}");
    }

    if do_logic_op {
        let unorm_xor = exec
            .readback_buffer_bytes_wait(491_321, BUF_BYTES as usize)
            .expect("readback unorm xor");
        let unorm_and = exec
            .readback_buffer_bytes_wait(491_322, BUF_BYTES as usize)
            .expect("readback unorm and");
        let uint_xor = exec
            .readback_buffer_bytes_wait(491_324, BUF_BYTES as usize)
            .expect("readback uint xor");
        let uint_and = exec
            .readback_buffer_bytes_wait(491_325, BUF_BYTES as usize)
            .expect("readback uint and");
        assert_eq!(
            read_rgba(&unorm_xor, ROW_PITCH as usize, 8, 8),
            [0x5A, 0x5A, 0x66, 0x66],
            "UNORM logic op XOR"
        );
        assert_eq!(
            read_rgba(&unorm_and, ROW_PITCH as usize, 8, 8),
            [0x5A, 0x0A, 0x60, 0x24],
            "UNORM logic op AND"
        );
        assert_eq!(
            read_rgba(&uint_xor, ROW_PITCH as usize, 8, 8),
            [0x5A, 0x5A, 0x66, 0x66],
            "UINT logic op XOR"
        );
        assert_eq!(
            read_rgba(&uint_and, ROW_PITCH as usize, 8, 8),
            [0x5A, 0x0A, 0x60, 0x24],
            "UINT logic op AND"
        );
        eprintln!("[entry491::logic_op] PASS UNORM+UINT XOR/AND exact");
    }

    let a2c_bytes = exec
        .readback_buffer_bytes_wait(491_332, BUF_BYTES as usize)
        .expect("readback a2c");
    let r0 = read_rgba(&a2c_bytes, ROW_PITCH as usize, 2, 8)[0];
    let r1 = read_rgba(&a2c_bytes, ROW_PITCH as usize, 6, 8)[0];
    let r2 = read_rgba(&a2c_bytes, ROW_PITCH as usize, 10, 8)[0];
    let r3 = read_rgba(&a2c_bytes, ROW_PITCH as usize, 14, 8)[0];
    assert_eq!(r0, 0, "A2C alpha=0.0 must cover 0/4 samples");
    assert_eq!(r3, 255, "A2C alpha=1.0 must cover 4/4 samples");
    assert!(
        r1 > 0 && r1 < r2 && r2 < 255,
        "A2C 4x MSAA coverage must increase strictly across a=(0.0,0.25,0.5,1.0), got ({r0},{r1},{r2},{r3})"
    );
    eprintln!("[entry491::alpha_to_coverage] PASS resolved_r=({r0},{r1},{r2},{r3})");
}

// ============================================================================
// Test 4: 4-viewport + 4-scissor SV_ViewportArrayIndex and 4-slice RT array
// ============================================================================

#[test]
fn entry491_multi_viewport_scissor_and_layered_rtarray_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut exec) = open_executor("multivp_rtarray") else {
        return;
    };

    if !exec.vk_device().supports_geometry_shader() {
        eprintln!("[entry491 skip] multivp_rtarray: geometryShader unsupported");
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = 256;
    const BUF_BYTES: u64 = (ROW_PITCH * H) as u64;

    let vs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
};
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = (vid == 0) ? float2(-1.0, -1.0)
             : (vid == 1) ? float2( 3.0, -1.0)
                          : float2(-1.0,  3.0);
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;
    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : TEXCOORD0;
};
float4 main(PSIn inp) : SV_Target0 {
    return inp.col;
}
"#;
    let gs_vp_hlsl = r#"
struct GSIn {
    float4 pos : SV_Position;
};
struct GSOut {
    float4 pos : SV_Position;
    float4 col : TEXCOORD0;
    uint vp_idx : SV_ViewportArrayIndex;
};
[maxvertexcount(12)]
void main(triangle GSIn inp[3], inout TriangleStream<GSOut> stream) {
    float4 colors[4] = {
        float4(1.0, 0.0, 0.0, 1.0),
        float4(0.0, 1.0, 0.0, 1.0),
        float4(0.0, 0.0, 1.0, 1.0),
        float4(1.0, 1.0, 0.0, 1.0),
    };
    for (uint vp = 0; vp < 4; vp = vp + 1) {
        GSOut o;
        for (int i = 0; i < 3; i = i + 1) {
            o.pos = inp[i].pos;
            o.col = colors[vp];
            o.vp_idx = vp;
            stream.Append(o);
        }
        stream.RestartStrip();
    }
}
"#;
    let gs_rt_hlsl = r#"
struct GSIn {
    float4 pos : SV_Position;
};
struct GSOut {
    float4 pos : SV_Position;
    float4 col : TEXCOORD0;
    uint rt_idx : SV_RenderTargetArrayIndex;
};
[maxvertexcount(12)]
void main(triangle GSIn inp[3], inout TriangleStream<GSOut> stream) {
    float4 colors[4] = {
        float4(1.0, 0.0, 0.0, 1.0),
        float4(0.0, 1.0, 0.0, 1.0),
        float4(0.0, 0.0, 1.0, 1.0),
        float4(1.0, 1.0, 0.0, 1.0),
    };
    float2 tri[3] = {
        float2(-0.5, -0.5),
        float2( 0.5, -0.5),
        float2(-0.5,  0.5),
    };
    for (uint layer = 0; layer < 4; layer = layer + 1) {
        GSOut o;
        for (int i = 0; i < 3; i = i + 1) {
            o.pos = float4(tri[i], 0.0, 1.0);
            o.col = colors[layer];
            o.rt_idx = layer;
            stream.Append(o);
        }
        stream.RestartStrip();
    }
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e491_mv_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e491_mv_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (gs_rt_spv, _) = compile_hlsl_opt("e491_rt_gs", gs_rt_hlsl, "main", "gs_5_0", 0);

    let do_multi_vp = exec.vk_device().supports_multi_viewport();
    let mut gfx_psos = Vec::new();
    let mut resources = Vec::new();
    let mut cmds = Vec::new();
    let mut readbacks = Vec::new();

    if do_multi_vp {
        let (gs_vp_spv, _) = compile_hlsl_opt("e491_mv_gs", gs_vp_hlsl, "main", "gs_5_0", 0);
        let mut pso_vp = default_gfx_pso(
            491_401,
            vs_spv.clone(),
            ps_spv.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        );
        pso_vp.gs_spirv = Some(gs_vp_spv);
        exec.set_graphics_pso_ext(491_401, D3d12ExecGraphicsPsoExt::default());
        gfx_psos.push(pso_vp);

        resources.push(rtv_spec(491_410, W, H, DXGI_FORMAT_R8G8B8A8_UNORM));
        resources.push(buf_spec(491_411, BUF_BYTES, false, true));
        readbacks.push((491_411, BUF_BYTES as usize));

        cmds.extend_from_slice(&[
            D3d12ExecCommand::ClearRtv {
                resource_id: 491_410,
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
            // 4-pixel inset scissor border around every quadrant.
            D3d12ExecCommand::SetScissors(vec![
                [4, 4, 28, 28],
                [36, 4, 60, 28],
                [4, 36, 28, 60],
                [36, 36, 60, 60],
            ]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(491_410, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 491_401,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 491_411,
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: 491_410,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    // Layered 4-slice Texture2DArray using SV_RenderTargetArrayIndex from a single draw.
    let mut pso_rt = default_gfx_pso(491_402, vs_spv, ps_spv, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
    pso_rt.gs_spirv = Some(gs_rt_spv);
    gfx_psos.push(pso_rt);

    resources.push(rtv_array_spec(491_420, W, H, 4, DXGI_FORMAT_R8G8B8A8_UNORM));
    for slice in 0..4u64 {
        resources.push(buf_spec(491_421 + slice, BUF_BYTES, false, true));
        readbacks.push((491_421 + slice, BUF_BYTES as usize));
    }

    let bg_colors: [[f32; 4]; 4] = [
        [0.0, 1.0, 1.0, 1.0], // cyan
        [1.0, 0.0, 1.0, 1.0], // magenta
        [0.5, 0.5, 0.5, 1.0], // gray
        [0.0, 0.0, 0.0, 1.0], // black
    ];
    for (slice, &bg) in bg_colors.iter().enumerate() {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: 491_420,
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
                resource_id: 491_420,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 4,
            }],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 491_402,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ]);
    for slice in 0..4u32 {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 491_421 + u64::from(slice),
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 491_420,
            src_mip: 0,
            src_array_slice: slice,
        });
    }

    exec.execute_batch(&resources, &[], &readbacks, &gfx_psos, &[], &cmds, None)
        .expect("execute multi-viewport + layered RT array batch");

    if do_multi_vp {
        let vp_bytes = exec
            .readback_buffer_bytes_wait(491_411, BUF_BYTES as usize)
            .expect("readback multi-vp");
        let rp = ROW_PITCH as usize;
        assert_rgba_near(
            read_rgba(&vp_bytes, rp, 16, 16),
            [255, 0, 0, 255],
            1,
            "vp0 center",
        );
        assert_rgba_near(
            read_rgba(&vp_bytes, rp, 48, 16),
            [0, 255, 0, 255],
            1,
            "vp1 center",
        );
        assert_rgba_near(
            read_rgba(&vp_bytes, rp, 16, 48),
            [0, 0, 255, 255],
            1,
            "vp2 center",
        );
        assert_rgba_near(
            read_rgba(&vp_bytes, rp, 48, 48),
            [255, 255, 0, 255],
            1,
            "vp3 center",
        );
        // Verify independent scissor borders remain exact clear black.
        assert_eq!(
            read_rgba(&vp_bytes, rp, 1, 1),
            [0, 0, 0, 255],
            "vp0 scissor border"
        );
        assert_eq!(
            read_rgba(&vp_bytes, rp, 33, 1),
            [0, 0, 0, 255],
            "vp1 scissor border"
        );
        assert_eq!(
            read_rgba(&vp_bytes, rp, 1, 33),
            [0, 0, 0, 255],
            "vp2 scissor border"
        );
        assert_eq!(
            read_rgba(&vp_bytes, rp, 33, 33),
            [0, 0, 0, 255],
            "vp3 scissor border"
        );
        eprintln!("[entry491::multi_vp] PASS 4 viewports + 4 scissors exact");
    }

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
    let rp = ROW_PITCH as usize;
    for slice in 0..4usize {
        let s_bytes = exec
            .readback_buffer_bytes_wait(491_421 + slice as u64, BUF_BYTES as usize)
            .expect("readback array slice");
        // Triangle (-0.5,-0.5), (0.5,-0.5), (-0.5,0.5) covers pixel (20, 32) -> NDC (-0.375, 0)
        // and leaves pixel (54, 54) / (54, 10) untouched regardless of Y flip.
        let inside = read_rgba(&s_bytes, rp, 20, 32);
        let outside = read_rgba(&s_bytes, rp, 54, 32);
        assert_rgba_near(inside, exp_fg[slice], 2, &format!("slice {slice} inside"));
        assert_rgba_near(outside, exp_bg[slice], 2, &format!("slice {slice} outside"));
    }
    eprintln!("[entry491::layered_rtarray] PASS 4 slices distinct fg+bg exact");
}
