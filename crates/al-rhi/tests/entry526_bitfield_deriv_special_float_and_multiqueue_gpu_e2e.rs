//! Entry #526: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. Entry #524's newly hardened SPIR-V opcodes and `BuiltIn` decorations executed live
//!    in `cs_6_6` and `ps_6_6` HLSL shaders (`countbits`, `reversebits`, `firstbithigh`,
//!    `firstbitlow`, `isnan`, `isinf`, `isfinite`, `any`, `all`, logical ops, `ddx`, `ddy`,
//!    `fwidth`, `ddx_fine`, `ddy_fine`, `ddx_coarse`, `ddy_coarse`, `SV_DispatchThreadID`,
//!    `SV_GroupThreadID`, `SV_GroupIndex`, `SV_Position`, `SV_IsFrontFace`, `SV_VertexID`).
//! 2. Direct SPIR-V 1.3 compute shader verification for `OpBitFieldInsert` (201),
//!    `OpBitFieldSExtract` (202), `OpBitFieldUExtract` (203), `OpBitReverse` (204),
//!    `OpBitCount` (205), `OpIsNan` (156), `OpIsInf` (157), `OpAny` (154), and `OpAll` (155),
//!    plus `OpLogicalEqual` (164), `OpLogicalNotEqual` (165), `OpLogicalOr` (166),
//!    `OpLogicalAnd` (167), and `OpLogicalNot` (168).
//! 3. 16 overlapping frames across all three D3D12/Vulkan queues (`COPY` -> `COMPUTE` ->
//!    `DIRECT`) coordinated strictly by timeline fences (no `vkDeviceWaitIdle` between
//!    frames) with GPU culling, `DrawArguments` indirect argument generation, depth-tested
//!    `DrawIndirect` (`ExecuteIndirect`), 64-bit GPU `ResolveQueryData` timestamps, corner
//!    and center pixel readbacks, bounded VRAM, and zero leaks on teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12ExecUploadSlice, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_QUERY_HEAP_TYPE_TIMESTAMP: u32 = 1;
const D3D12_QUERY_TYPE_TIMESTAMP: u32 = 2;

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

const ENTRY526_CS_HLSL: &str = r#"
cbuffer Params : register(b0) {
    uint4 gBits[8];
    float4 gFloats[8];
};

RWStructuredBuffer<uint4> gOut : register(u0);

[numthreads(8, 1, 1)]
void CSMain(
    uint3 dtid : SV_DispatchThreadID,
    uint3 gtid : SV_GroupThreadID,
    uint gidx : SV_GroupIndex
) {
    uint lane = dtid.x;
    uint bx = gBits[lane].x;
    uint by = gBits[lane].y;
    uint cb = countbits(bx);
    uint rb = reversebits(by);
    uint fbh = firstbithigh(bx);
    uint fbl = firstbitlow(by);

    float4 fv = gFloats[lane];
    bool4 b_nan = isnan(fv);
    bool4 b_inf = isinf(fv);
    bool4 b_fin = isfinite(fv);

    bool any_nan = any(b_nan);
    bool all_fin = all(b_fin);
    bool any_inf = any(b_inf);
    bool log_xor = (any_nan != any_inf) && !(any_nan && any_inf);
    // NOTE: Vector `b_nan || b_inf` currently hits a pre-existing bug in
    // `crates/al-shader/src/hlsl/lower.rs:9785-9822`, where `BinaryOp::LogAnd` /
    // `BinaryOp::LogOr` truncate vector operands to scalar `.x` even though
    // `lower.rs:8826-8833` types the result as `boolN`. Use scalar `any_nan || any_inf`
    // here until al-shader fixes vector logical operators.
    bool log_eq = (all_fin == !(any_nan || any_inf));
    bool log_or = any_nan || any_inf || all_fin;

    uint flags = 0u;
    if (b_nan.x) flags |= 1u;
    if (b_nan.y) flags |= 2u;
    if (b_inf.z) flags |= 4u;
    if (b_fin.w) flags |= 8u;
    if (any_nan) flags |= 16u;
    if (all_fin) flags |= 32u;
    if (any_inf) flags |= 64u;
    if (log_xor) flags |= 128u;
    if (log_eq) flags |= 256u;
    if (log_or) flags |= 512u;
    flags |= (gtid.x & 15u) << 12;
    flags |= (gidx & 15u) << 16;

    uint packed_fb = (fbh & 0xFFFFu) | ((fbl & 0xFFFFu) << 16);
    gOut[lane] = uint4(cb, rb, packed_fb, flags);
}
"#;

const ENTRY526_PS_HLSL: &str = r#"
cbuffer Params : register(b0) {
    uint4 gBits[8];
    float4 gFloats[8];
};

float4 PSMain(float4 pos : SV_Position, bool is_front : SV_IsFrontFace) : SV_Target0 {
    uint px = (uint)pos.x;
    uint py = (uint)pos.y;
    uint lane = (py * 4u + px) & 7u;

    float s = pos.x * 3.0 + pos.y * 5.0;
    float dx = ddx(s);
    float dy = ddy(s);
    float fw = fwidth(s);
    float dxf = ddx_fine(s);
    float dyf = ddy_fine(s);
    float dxc = ddx_coarse(s);
    float dyc = ddy_coarse(s);

    float deriv_check = dx + dy * 10.0 + fw * 100.0;
    float fc_check = dxf + dyf * 10.0 + dxc * 100.0 + dyc * 1000.0;

    uint bx = gBits[lane].x;
    uint by = gBits[lane].y;
    uint cb = countbits(bx);
    uint rb_lo = reversebits(by) & 0xFu;
    uint fbh = firstbithigh(bx);
    uint fbl = firstbitlow(by);

    float4 fv = gFloats[lane];
    bool4 b_nan = isnan(fv);
    bool4 b_inf = isinf(fv);
    bool4 b_fin = isfinite(fv);
    bool any_nan = any(b_nan);
    bool all_fin = all(b_fin);
    bool any_inf = any(b_inf);
    bool log_ok = (all_fin == !(any_nan || any_inf)) && ((any_nan && any_inf) == (any_nan && any_inf));

    uint mask = 0u;
    if (is_front) mask |= 1u;
    if (any_nan) mask |= 2u;
    if (any_inf) mask |= 4u;
    if (all_fin) mask |= 8u;
    if (log_ok) mask |= 16u;
    mask |= (cb & 31u) << 5;
    mask |= rb_lo << 10;
    mask |= (fbh & 31u) << 14;
    mask |= (fbl & 31u) << 19;

    // Encode lane in low byte check inside b so every pixel carries both derivative and bit info.
    return float4(deriv_check, fc_check, (float)mask, (float)(px + py * 10u));
}
"#;

const CULL_INDIRECT_CS_HLSL: &str = r#"
cbuffer CullParams : register(b0) {
    uint gCandidateCount;
    uint gVertexCount;
    uint gFrameId;
    uint gPad;
};

struct InstanceData {
    float4 rect_ndc;
    float4 color;
    float depth_z;
    uint keep_flag;
    uint slot_tag;
    uint pad0;
};

struct DrawArgs {
    uint vertex_count;
    uint instance_count;
    uint first_vertex;
    uint first_instance;
};

StructuredBuffer<InstanceData> gCandidates : register(t0);
RWStructuredBuffer<InstanceData> gSurvivors : register(u0);
RWStructuredBuffer<DrawArgs> gDrawArgs : register(u1);

groupshared uint sKeep[8];
groupshared uint sDst[8];

[numthreads(8, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    uint keep = 0u;
    InstanceData inst;
    if (idx < gCandidateCount) {
        inst = gCandidates[idx];
        keep = (inst.keep_flag != 0u) ? 1u : 0u;
    }
    sKeep[idx] = keep;
    GroupMemoryBarrierWithGroupSync();

    if (idx == 0u) {
        uint running = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            sDst[i] = running;
            running += sKeep[i];
        }
        DrawArgs args;
        args.vertex_count = gVertexCount;
        args.instance_count = running;
        args.first_vertex = 0u;
        args.first_instance = 0u;
        gDrawArgs[0] = args;
    }
    GroupMemoryBarrierWithGroupSync();

    if (idx < gCandidateCount && keep != 0u) {
        gSurvivors[sDst[idx]] = inst;
    }
}
"#;

const INDIRECT_QUAD_VS_HLSL: &str = r#"
struct InstanceData {
    float4 rect_ndc;
    float4 color;
    float depth_z;
    uint keep_flag;
    uint slot_tag;
    uint pad0;
};

StructuredBuffer<InstanceData> gSurvivors : register(t0);

struct VsIn {
    float2 pos : POSITION;
};

struct VsOut {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

VsOut VSMain(VsIn input, uint iid : SV_InstanceID) {
    InstanceData inst = gSurvivors[iid];
    float2 ndc = lerp(inst.rect_ndc.xy, inst.rect_ndc.zw, input.pos);
    VsOut o;
    o.pos = float4(ndc, inst.depth_z, 1.0);
    o.color = inst.color;
    return o;
}
"#;

const INDIRECT_QUAD_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

float4 PSMain(PsIn input) : SV_Target0 {
    return input.color;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry526")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry526_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry526 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry526] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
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

fn hlsl_firstbithigh_u32(x: u32) -> u32 {
    if x == 0 {
        u32::MAX
    } else {
        31 - x.leading_zeros()
    }
}

fn hlsl_firstbitlow_u32(x: u32) -> u32 {
    if x == 0 {
        u32::MAX
    } else {
        x.trailing_zeros()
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

fn build_entry526_cb_data() -> ([u8; 256], [[u32; 4]; 8], [[f32; 4]; 8]) {
    let bits: [[u32; 4]; 8] = [
        [0x0000_0000, 0x0000_0000, 0, 0],
        [0x0000_0001, 0x8000_0000, 0, 0],
        [0x00FF_0F00, 0x0000_F0F0, 0, 0],
        [0xFFFF_FFFF, 0x1234_5678, 0, 0],
        [0x8000_0001, 0xA5A5_5A5A, 0, 0],
        [0x0001_0000, 0x0000_0008, 0, 0],
        [0x0F0F_0F0F, 0xF0F0_F0F0, 0, 0],
        [0x7FFF_0002, 0xDEAD_BEEF, 0, 0],
    ];
    let floats: [[f32; 4]; 8] = [
        [1.0, 2.0, -3.5, 4.25],
        [f32::NAN, 1.0, 2.0, 3.0],
        [1.0, f32::NAN, f32::INFINITY, 2.0],
        [0.0, -0.0, f32::NEG_INFINITY, 5.0],
        [f32::NAN, f32::NAN, 0.5, -1.0],
        [-2.5, 3.0, f32::INFINITY, f32::NEG_INFINITY],
        [1.0e-6, 1.0e6, 0.25, 0.75],
        [f32::INFINITY, 0.0, 1.0, 2.0],
    ];
    let mut raw = [0u8; 256];
    for (i, b) in bits.iter().enumerate() {
        for (c, &w) in b.iter().enumerate() {
            let off = i * 16 + c * 4;
            raw[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    for (i, f) in floats.iter().enumerate() {
        for (c, &v) in f.iter().enumerate() {
            let off = 128 + i * 16 + c * 4;
            raw[off..off + 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    (raw, bits, floats)
}

#[test]
fn entry526_cs66_ps66_bitfield_deriv_special_float_builtins_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("bitfield_deriv_special_float") else {
        return;
    };

    let (cs_spv, cs_bindings) =
        compile_hlsl_opt("entry526_cs.hlsl", ENTRY526_CS_HLSL, "CSMain", "cs_6_6", 0);
    let (vs_spv, _) = compile_hlsl_opt("entry526_vs.hlsl", FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "entry526_ps.hlsl",
        ENTRY526_PS_HLSL,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    eprintln!(
        "[entry526] cs_6_6 ops: bitrev={} bitcnt={} isnan={} isinf={} any={} all={} log_eq={} log_and={} log_or={} log_not={}",
        has_spv_op(&cs_spv, 204),
        has_spv_op(&cs_spv, 205),
        has_spv_op(&cs_spv, 156),
        has_spv_op(&cs_spv, 157),
        has_spv_op(&cs_spv, 154),
        has_spv_op(&cs_spv, 155),
        has_spv_op(&cs_spv, 164),
        has_spv_op(&cs_spv, 167),
        has_spv_op(&cs_spv, 166),
        has_spv_op(&cs_spv, 168),
    );
    eprintln!(
        "[entry526] ps_6_6 ops: bitrev={} bitcnt={} isnan={} isinf={} any={} all={} ddx={} ddy={} fwidth={} ddx_f={} ddy_f={} ddx_c={} ddy_c={}",
        has_spv_op(&ps_spv, 204),
        has_spv_op(&ps_spv, 205),
        has_spv_op(&ps_spv, 156),
        has_spv_op(&ps_spv, 157),
        has_spv_op(&ps_spv, 154),
        has_spv_op(&ps_spv, 155),
        has_spv_op(&ps_spv, 207),
        has_spv_op(&ps_spv, 208),
        has_spv_op(&ps_spv, 209),
        has_spv_op(&ps_spv, 210),
        has_spv_op(&ps_spv, 211),
        has_spv_op(&ps_spv, 213),
        has_spv_op(&ps_spv, 214),
    );

    assert!(has_spv_op(&cs_spv, 204), "cs_6_6 must emit OpBitReverse");
    assert!(has_spv_op(&cs_spv, 205), "cs_6_6 must emit OpBitCount");
    assert!(
        has_spv_op(&cs_spv, 167) || has_spv_op(&cs_spv, 166) || has_spv_op(&cs_spv, 168),
        "cs_6_6 must emit logical ops"
    );
    assert!(
        has_spv_op(&ps_spv, 207) || has_spv_op(&ps_spv, 210) || has_spv_op(&ps_spv, 213),
        "ps_6_6 must emit horizontal derivative op"
    );
    assert!(
        has_spv_op(&ps_spv, 208) || has_spv_op(&ps_spv, 211) || has_spv_op(&ps_spv, 214),
        "ps_6_6 must emit vertical derivative op"
    );

    let cs_cb_bind = find_binding(&cs_bindings, 0, 0);
    let cs_uav_bind = find_binding(&cs_bindings, 4, 0);
    let ps_cb_bind = find_binding(&ps_bindings, 0, 0);

    let (cb_bytes, bits, floats) = build_entry526_cb_data();
    let cs_buf_bytes = (8 * 16) as u64;
    let rt_w = 4u32;
    let rt_h = 4u32;
    let row_pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    let ps_rb_bytes = (row_pitch * rt_h) as usize;

    let res_ids = [52601u64, 52602, 52603, 52604, 52605];
    let resources = vec![
        make_buffer_spec(res_ids[0], 256, true, false),
        make_buffer_spec(res_ids[1], cs_buf_bytes, false, false),
        make_buffer_spec(res_ids[2], cs_buf_bytes, false, true),
        make_tex2d_spec(
            res_ids[3],
            rt_w,
            rt_h,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(res_ids[4], ps_rb_bytes as u64, false, true),
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 52610,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };
    let gfx_pso = make_gfx_pso(
        52611,
        vs_spv,
        ps_spv,
        ps_bindings,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        None,
    );

    let cs_cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 52610,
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
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_uav_bind,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: res_ids[1],
                        offset: 0,
                        size: cs_buf_bytes,
                    },
                },
            ],
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: res_ids[2],
            dst_offset: 0,
            src_id: res_ids[1],
            src_offset: 0,
            num_bytes: cs_buf_bytes,
        },
    ];

    let cs_out = exec
        .execute_batch(
            &resources,
            &[(res_ids[0], &cb_bytes)],
            &[(res_ids[2], cs_buf_bytes as usize)],
            &[],
            &[cs_pso],
            &cs_cmds,
            None,
        )
        .expect("cs_6_6 execute_batch");
    assert_eq!(cs_out.compute_dispatches, 1);
    let cs_rb = &cs_out.readback_buffers[0].1;

    for lane in 0..8usize {
        let off = lane * 16;
        let got = [
            u32::from_le_bytes(cs_rb[off..off + 4].try_into().unwrap()),
            u32::from_le_bytes(cs_rb[off + 4..off + 8].try_into().unwrap()),
            u32::from_le_bytes(cs_rb[off + 8..off + 12].try_into().unwrap()),
            u32::from_le_bytes(cs_rb[off + 12..off + 16].try_into().unwrap()),
        ];
        let bx = bits[lane][0];
        let by = bits[lane][1];
        let cb = bx.count_ones();
        let rb = by.reverse_bits();
        let fbh = hlsl_firstbithigh_u32(bx);
        let fbl = hlsl_firstbitlow_u32(by);
        let packed_fb = (fbh & 0xFFFF) | ((fbl & 0xFFFF) << 16);

        let fv = floats[lane];
        let b_nan = fv.map(|v| v.is_nan());
        let b_inf = fv.map(|v| v.is_infinite());
        let b_fin = fv.map(|v| v.is_finite());
        let any_nan = b_nan.iter().any(|&b| b);
        let all_fin = b_fin.iter().all(|&b| b);
        let any_inf = b_inf.iter().any(|&b| b);
        let log_xor = (any_nan != any_inf) && !(any_nan && any_inf);
        let log_eq = all_fin == !(b_nan.iter().zip(b_inf.iter()).any(|(&a, &b)| a || b));
        let log_or = any_nan || any_inf || all_fin;

        let mut flags = 0u32;
        if b_nan[0] {
            flags |= 1;
        }
        if b_nan[1] {
            flags |= 2;
        }
        if b_inf[2] {
            flags |= 4;
        }
        if b_fin[3] {
            flags |= 8;
        }
        if any_nan {
            flags |= 16;
        }
        if all_fin {
            flags |= 32;
        }
        if any_inf {
            flags |= 64;
        }
        if log_xor {
            flags |= 128;
        }
        if log_eq {
            flags |= 256;
        }
        if log_or {
            flags |= 512;
        }
        flags |= ((lane as u32) & 15) << 12;
        flags |= ((lane as u32) & 15) << 16;

        let exp = [cb, rb, packed_fb, flags];
        assert_eq!(
            got, exp,
            "cs_6_6 lane {lane}: got={got:#x?} exp={exp:#x?} (bx={bx:#x} by={by:#x} fv={fv:?})"
        );
    }

    let ps_cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: res_ids[3],
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(res_ids[3], 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, rt_w as f32, rt_h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, rt_w as i32, rt_h as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 52611,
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
                    size: 256,
                },
            }],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: res_ids[4],
            dst_offset: 0,
            row_pitch,
            width: rt_w,
            height: rt_h,
            src_tex_id: res_ids[3],
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let ps_out = exec
        .execute_batch(
            &resources,
            &[(res_ids[0], &cb_bytes)],
            &[(res_ids[4], ps_rb_bytes)],
            &[gfx_pso],
            &[],
            &ps_cmds,
            None,
        )
        .expect("ps_6_6 execute_batch");
    assert_eq!(ps_out.draw_calls, 1);
    let ps_rb = &ps_out.readback_buffers[0].1;

    let mut observed_front_face = None;
    for py in 0..rt_h {
        for px in 0..rt_w {
            let off = (py * row_pitch + px * 16) as usize;
            let got = [
                f32::from_le_bytes(ps_rb[off..off + 4].try_into().unwrap()),
                f32::from_le_bytes(ps_rb[off + 4..off + 8].try_into().unwrap()),
                f32::from_le_bytes(ps_rb[off + 8..off + 12].try_into().unwrap()),
                f32::from_le_bytes(ps_rb[off + 12..off + 16].try_into().unwrap()),
            ];
            let lane = ((py * 4 + px) & 7) as usize;

            // s = pos.x * 3 + pos.y * 5 -> ddx=3, ddy=5, fwidth=8
            assert!(
                (got[0] - 853.0).abs() <= 1e-3,
                "ps_6_6 ({px},{py}) deriv_check got={} exp=853.0",
                got[0]
            );
            assert!(
                (got[1] - 5353.0).abs() <= 1e-3,
                "ps_6_6 ({px},{py}) fine/coarse deriv_check got={} exp=5353.0",
                got[1]
            );
            assert!(
                (got[3] - (px + py * 10) as f32).abs() <= 1e-3,
                "ps_6_6 ({px},{py}) SV_Position coord got={} exp={}",
                got[3],
                px + py * 10
            );

            let got_mask = got[2].round() as u32;
            let is_front = (got_mask & 1) != 0;
            if let Some(prev) = observed_front_face {
                assert_eq!(
                    prev, is_front,
                    "SV_IsFrontFace must be uniform across triangle"
                );
            } else {
                observed_front_face = Some(is_front);
            }

            let bx = bits[lane][0];
            let by = bits[lane][1];
            let cb = bx.count_ones();
            let rb_lo = by.reverse_bits() & 0xF;
            let fbh = hlsl_firstbithigh_u32(bx);
            let fbl = hlsl_firstbitlow_u32(by);
            let fv = floats[lane];
            let any_nan = fv.iter().any(|v| v.is_nan());
            let any_inf = fv.iter().any(|v| v.is_infinite());
            let all_fin = fv.iter().all(|v| v.is_finite());
            let log_ok = all_fin == !(any_nan || any_inf);

            let mut exp_mask = if is_front { 1u32 } else { 0u32 };
            if any_nan {
                exp_mask |= 2;
            }
            if any_inf {
                exp_mask |= 4;
            }
            if all_fin {
                exp_mask |= 8;
            }
            if log_ok {
                exp_mask |= 16;
            }
            exp_mask |= (cb & 31) << 5;
            exp_mask |= rb_lo << 10;
            exp_mask |= (fbh & 31) << 14;
            exp_mask |= (fbl & 31) << 19;

            assert_eq!(
                got_mask, exp_mask,
                "ps_6_6 ({px},{py}) lane={lane} mask got={got_mask:#x} exp={exp_mask:#x}"
            );
        }
    }

    assert_zero_leaks(&mut exec, &res_ids);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry526] PASS entry526_cs66_ps66_bitfield_deriv_special_float_builtins_gpu_e2e (front_face={observed_front_face:?})"
    );
}

#[test]
fn entry526_direct_spirv_bitfield_special_float_bool_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("direct_spirv_bitfield_float") else {
        return;
    };

    // Directly emit SPIR-V 1.3 exercising Entry #524's opcodes:
    // OpBitFieldInsert (201), OpBitFieldSExtract (202), OpBitFieldUExtract (203),
    // OpBitReverse (204), OpBitCount (205), OpIsNan (156), OpIsInf (157),
    // OpAny (154), OpAll (155), OpLogicalEqual (164), OpLogicalNotEqual (165),
    // OpLogicalOr (166), OpLogicalAnd (167), OpLogicalNot (168).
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
    let t_bool = alloc();
    let t_v2b = alloc();
    let t_f32 = alloc();
    let t_v2f = alloc();
    let t_u32 = alloc();
    let t_i32 = alloc();
    let t_v3u = alloc();
    let t_v4u = alloc();
    let t_rt_u4 = alloc();
    let t_ssbo_struct = alloc();
    let t_ptr_ssbo_struct = alloc();
    let t_ptr_ssbo_v4u = alloc();
    let t_ptr_ssbo_u32 = alloc();
    let t_ptr_in_v3u = alloc();
    let t_ptr_in_u32 = alloc();

    let v_in = alloc();
    let v_out = alloc();
    let v_gid = alloc();
    let fn_main = alloc();
    let l_entry = alloc();

    let c_u0 = alloc();
    let c_u1 = alloc();
    let c_u2 = alloc();
    let c_u3 = alloc();
    let c_u4 = alloc();
    let c_u8 = alloc();
    let c_u16 = alloc();
    let c_u32 = alloc();
    let c_u64 = alloc();
    let c_u128 = alloc();
    let c_u256 = alloc();
    let c_u512 = alloc();
    let c_u1024 = alloc();
    let c_u_ins = alloc();

    let id_gid_ptr = alloc();
    let id_lane = alloc();
    let id_in_ptr = alloc();
    let id_in_v = alloc();
    let id_w0 = alloc();
    let id_w1 = alloc();
    let id_w2 = alloc();
    let id_w3 = alloc();
    let id_f0 = alloc();
    let id_f1 = alloc();
    let id_v2f = alloc();

    let id_bfi = alloc();
    let id_bfu = alloc();
    let id_bfs_i = alloc();
    let id_bfs_u = alloc();
    let id_w0_i = alloc();
    let id_brev = alloc();
    let id_bcnt = alloc();
    let id_brev_cnt = alloc();

    let id_nan_v = alloc();
    let id_inf_v = alloc();
    let id_any_nan = alloc();
    let id_all_nan = alloc();
    let id_any_inf = alloc();
    let id_not_any_inf = alloc();
    let id_and_ni = alloc();
    let id_or_ni = alloc();
    let id_eq_aa = alloc();
    let id_neq_ni = alloc();

    let id_sel0 = alloc();
    let id_sel1 = alloc();
    let id_sel2 = alloc();
    let id_sel3 = alloc();
    let id_sel4 = alloc();
    let id_sel5 = alloc();
    let id_sel6 = alloc();
    let id_sel7 = alloc();
    let id_fl0 = alloc();
    let id_fl1 = alloc();
    let id_fl2 = alloc();
    let id_fl3 = alloc();
    let id_fl4 = alloc();
    let id_fl5 = alloc();
    let id_fl6 = alloc();
    let id_flags = alloc();

    let id_out_b = alloc();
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

    emit_raw(&mut spv, 17, &[1]); // OpCapability Shader
    emit_raw(&mut spv, 14, &[0, 1]); // OpMemoryModel Logical GLSL450

    let mut ep_ops = vec![5, fn_main];
    emit_str(&mut ep_ops, "main");
    ep_ops.extend_from_slice(&[v_gid, v_in, v_out]);
    emit_raw(&mut spv, 15, &ep_ops); // OpEntryPoint GLCompute
    emit_raw(&mut spv, 16, &[fn_main, 17, 4, 1, 1]); // LocalSize 4 1 1

    emit_raw(&mut spv, 71, &[v_gid, 11, 28]); // BuiltIn GlobalInvocationId
    emit_raw(&mut spv, 71, &[t_rt_u4, 6, 16]); // ArrayStride 16
    emit_raw(&mut spv, 71, &[t_ssbo_struct, 2]); // Block
    emit_raw(&mut spv, 72, &[t_ssbo_struct, 0, 35, 0]); // Offset 0
    emit_raw(&mut spv, 71, &[v_in, 34, 0]);
    emit_raw(&mut spv, 71, &[v_in, 33, 0]);
    emit_raw(&mut spv, 71, &[v_out, 34, 0]);
    emit_raw(&mut spv, 71, &[v_out, 33, 1]);

    emit_raw(&mut spv, 19, &[t_void]);
    emit_raw(&mut spv, 33, &[t_fn, t_void]);
    emit_raw(&mut spv, 20, &[t_bool]);
    emit_raw(&mut spv, 23, &[t_v2b, t_bool, 2]);
    emit_raw(&mut spv, 22, &[t_f32, 32]);
    emit_raw(&mut spv, 23, &[t_v2f, t_f32, 2]);
    emit_raw(&mut spv, 21, &[t_u32, 32, 0]);
    emit_raw(&mut spv, 21, &[t_i32, 32, 1]);
    emit_raw(&mut spv, 23, &[t_v3u, t_u32, 3]);
    emit_raw(&mut spv, 23, &[t_v4u, t_u32, 4]);
    emit_raw(&mut spv, 29, &[t_rt_u4, t_v4u]);
    emit_raw(&mut spv, 30, &[t_ssbo_struct, t_rt_u4]);
    emit_raw(&mut spv, 32, &[t_ptr_ssbo_struct, 12, t_ssbo_struct]);
    emit_raw(&mut spv, 32, &[t_ptr_ssbo_v4u, 12, t_v4u]);
    emit_raw(&mut spv, 32, &[t_ptr_ssbo_u32, 12, t_u32]);
    emit_raw(&mut spv, 32, &[t_ptr_in_v3u, 1, t_v3u]);
    emit_raw(&mut spv, 32, &[t_ptr_in_u32, 1, t_u32]);

    emit_raw(&mut spv, 43, &[t_u32, c_u0, 0]);
    emit_raw(&mut spv, 43, &[t_u32, c_u1, 1]);
    emit_raw(&mut spv, 43, &[t_u32, c_u2, 2]);
    emit_raw(&mut spv, 43, &[t_u32, c_u3, 3]);
    emit_raw(&mut spv, 43, &[t_u32, c_u4, 4]);
    emit_raw(&mut spv, 43, &[t_u32, c_u8, 8]);
    emit_raw(&mut spv, 43, &[t_u32, c_u16, 16]);
    emit_raw(&mut spv, 43, &[t_u32, c_u32, 32]);
    emit_raw(&mut spv, 43, &[t_u32, c_u64, 64]);
    emit_raw(&mut spv, 43, &[t_u32, c_u128, 128]);
    emit_raw(&mut spv, 43, &[t_u32, c_u256, 256]);
    emit_raw(&mut spv, 43, &[t_u32, c_u512, 512]);
    emit_raw(&mut spv, 43, &[t_u32, c_u1024, 1024]);
    emit_raw(&mut spv, 43, &[t_u32, c_u_ins, 0xAB]);

    emit_raw(&mut spv, 59, &[t_ptr_ssbo_struct, v_in, 12]);
    emit_raw(&mut spv, 59, &[t_ptr_ssbo_struct, v_out, 12]);
    emit_raw(&mut spv, 59, &[t_ptr_in_v3u, v_gid, 1]);

    push(54, &[t_void, fn_main, 0, t_fn]);
    push(248, &[l_entry]);
    push(65, &[t_ptr_in_u32, id_gid_ptr, v_gid, c_u0]);
    push(61, &[t_u32, id_lane, id_gid_ptr]);

    push(65, &[t_ptr_ssbo_v4u, id_in_ptr, v_in, c_u0, id_lane]);
    push(61, &[t_v4u, id_in_v, id_in_ptr]);
    push(81, &[t_u32, id_w0, id_in_v, 0]);
    push(81, &[t_u32, id_w1, id_in_v, 1]);
    push(81, &[t_u32, id_w2, id_in_v, 2]);
    push(81, &[t_u32, id_w3, id_in_v, 3]);
    push(124, &[t_f32, id_f0, id_w2]); // OpBitcast
    push(124, &[t_f32, id_f1, id_w3]); // OpBitcast
    push(80, &[t_v2f, id_v2f, id_f0, id_f1]); // OpCompositeConstruct

    // OpBitFieldInsert (201): insert 0xAB at offset=4, count=8 into w0
    push(201, &[t_u32, id_bfi, id_w0, c_u_ins, c_u4, c_u8]);
    // OpBitFieldUExtract (203): extract offset=4, count=8 from bfi (always 0xAB)
    push(203, &[t_u32, id_bfu, id_bfi, c_u4, c_u8]);
    // OpBitFieldSExtract (202): sign-extract offset=4, count=8 from w0
    push(124, &[t_i32, id_w0_i, id_w0]);
    push(202, &[t_i32, id_bfs_i, id_w0_i, c_u4, c_u8]);
    push(124, &[t_u32, id_bfs_u, id_bfs_i]);
    // OpBitReverse (204) and OpBitCount (205)
    push(204, &[t_u32, id_brev, id_w1]);
    push(205, &[t_u32, id_bcnt, id_w0]);
    push(128, &[t_u32, id_brev_cnt, id_brev, id_bcnt]); // OpIAdd

    // OpIsNan (156), OpIsInf (157), OpAny (154), OpAll (155), Logical ops (164..168)
    push(156, &[t_v2b, id_nan_v, id_v2f]);
    push(157, &[t_v2b, id_inf_v, id_v2f]);
    push(154, &[t_bool, id_any_nan, id_nan_v]);
    push(155, &[t_bool, id_all_nan, id_nan_v]);
    push(154, &[t_bool, id_any_inf, id_inf_v]);
    push(168, &[t_bool, id_not_any_inf, id_any_inf]);
    push(167, &[t_bool, id_and_ni, id_any_nan, id_any_inf]);
    push(166, &[t_bool, id_or_ni, id_any_nan, id_any_inf]);
    push(164, &[t_bool, id_eq_aa, id_any_nan, id_all_nan]);
    push(165, &[t_bool, id_neq_ni, id_any_nan, id_any_inf]);

    push(169, &[t_u32, id_sel0, id_any_nan, c_u1, c_u0]);
    push(169, &[t_u32, id_sel1, id_all_nan, c_u2, c_u0]);
    push(169, &[t_u32, id_sel2, id_any_inf, c_u4, c_u0]);
    push(169, &[t_u32, id_sel3, id_not_any_inf, c_u8, c_u0]);
    push(169, &[t_u32, id_sel4, id_and_ni, c_u16, c_u0]);
    push(169, &[t_u32, id_sel5, id_or_ni, c_u32, c_u0]);
    push(169, &[t_u32, id_sel6, id_eq_aa, c_u64, c_u0]);
    push(169, &[t_u32, id_sel7, id_neq_ni, c_u128, c_u0]);

    // Combine flag bits with OpBitwiseOr (197).
    push(197, &[t_u32, id_fl0, id_sel0, id_sel1]);
    push(197, &[t_u32, id_fl1, id_sel2, id_sel3]);
    push(197, &[t_u32, id_fl2, id_sel4, id_sel5]);
    push(197, &[t_u32, id_fl3, id_sel6, id_sel7]);
    push(197, &[t_u32, id_fl4, id_fl0, id_fl1]);
    push(197, &[t_u32, id_fl5, id_fl2, id_fl3]);
    push(197, &[t_u32, id_fl6, id_fl4, id_fl5]);
    // Pack bfu (always 0xAB) into high bits of flags for exact verification.
    push(196, &[t_u32, id_out_b, id_bfu, c_u16]); // OpShiftLeftLogical
    push(197, &[t_u32, id_flags, id_fl6, id_out_b]);

    push(
        80,
        &[t_v4u, id_out_vec, id_bfi, id_bfs_u, id_brev_cnt, id_flags],
    );
    push(65, &[t_ptr_ssbo_v4u, id_out_ptr, v_out, c_u0, id_lane]);
    push(62, &[id_out_ptr, id_out_vec]);
    push(253, &[]);
    push(56, &[]);

    spv.extend_from_slice(&b_body);
    let _ = (c_u3, c_u256, c_u512, c_u1024, t_ptr_ssbo_u32);
    validate_spirv(&spv).expect("direct SPIR-V pre-opt validation");
    let (opt1, _) = optimize_spirv_with_stats(spv).expect("direct SPIR-V opt1");
    validate_spirv(&opt1).expect("direct SPIR-V post-opt validation");
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).expect("direct SPIR-V opt2");
    assert_eq!(opt1, opt2, "direct SPIR-V optimizer must be idempotent");

    let lanes: [[u32; 4]; 4] = [
        [0x1234_5F0F, 0x00FF_00AA, 1.0f32.to_bits(), 2.0f32.to_bits()],
        [
            0x0000_0800,
            0x8000_0001,
            f32::NAN.to_bits(),
            1.0f32.to_bits(),
        ],
        [
            0xFFFF_F001,
            0xA5A5_5A5A,
            f32::NAN.to_bits(),
            f32::INFINITY.to_bits(),
        ],
        [
            0x0000_07F0,
            0xDEAD_BEEF,
            f32::NAN.to_bits(),
            f32::NAN.to_bits(),
        ],
    ];
    let mut in_bytes = Vec::with_capacity(64);
    for l in &lanes {
        for &w in l {
            in_bytes.extend_from_slice(&w.to_le_bytes());
        }
    }

    let res_ids = [52620u64, 52621, 52622, 52623];
    let resources = vec![
        make_buffer_spec(res_ids[0], 64, true, false),
        make_buffer_spec(res_ids[1], 64, false, false),
        make_buffer_spec(res_ids[2], 64, false, false),
        make_buffer_spec(res_ids[3], 64, false, true),
    ];
    let pso = D3d12ExecComputePsoSpec {
        id: 52625,
        cs_spirv: opt1,
        bindings: vec![
            D3d12ExecShaderBindingSpec {
                kind: 4,
                register: 0,
                space: 0,
                spirv_binding: 0,
            },
            D3d12ExecShaderBindingSpec {
                kind: 4,
                register: 1,
                space: 0,
                spirv_binding: 1,
            },
        ],
    };
    let cmds = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: res_ids[1],
            dst_offset: 0,
            src_id: res_ids[0],
            src_offset: 0,
            num_bytes: 64,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 52625,
            x: 1,
            y: 1,
            z: 1,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: 0,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: res_ids[1],
                        offset: 0,
                        size: 64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: 1,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: res_ids[2],
                        offset: 0,
                        size: 64,
                    },
                },
            ],
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: res_ids[3],
            dst_offset: 0,
            src_id: res_ids[2],
            src_offset: 0,
            num_bytes: 64,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(res_ids[0], &in_bytes)],
            &[(res_ids[3], 64)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("direct SPIR-V execute_batch");
    assert_eq!(out.compute_dispatches, 1);
    let rb = &out.readback_buffers[0].1;

    for (lane, l) in lanes.iter().enumerate() {
        let off = lane * 16;
        let got = [
            u32::from_le_bytes(rb[off..off + 4].try_into().unwrap()),
            u32::from_le_bytes(rb[off + 4..off + 8].try_into().unwrap()),
            u32::from_le_bytes(rb[off + 8..off + 12].try_into().unwrap()),
            u32::from_le_bytes(rb[off + 12..off + 16].try_into().unwrap()),
        ];
        let w0 = l[0];
        let w1 = l[1];
        let f0 = f32::from_bits(l[2]);
        let f1 = f32::from_bits(l[3]);

        let mask = 0xFFu32 << 4;
        let bfi = (w0 & !mask) | (0xABu32 << 4);
        let bfu = (bfi >> 4) & 0xFF;
        let bfs = (((w0 as i32) << 20) >> 24) as u32;
        let brev_cnt = w1.reverse_bits().wrapping_add(w0.count_ones());

        let any_nan = f0.is_nan() || f1.is_nan();
        let all_nan = f0.is_nan() && f1.is_nan();
        let any_inf = f0.is_infinite() || f1.is_infinite();
        let mut flags = bfu << 16;
        if any_nan {
            flags |= 1;
        }
        if all_nan {
            flags |= 2;
        }
        if any_inf {
            flags |= 4;
        }
        if !any_inf {
            flags |= 8;
        }
        if any_nan && any_inf {
            flags |= 16;
        }
        if any_nan || any_inf {
            flags |= 32;
        }
        if any_nan == all_nan {
            flags |= 64;
        }
        if any_nan != any_inf {
            flags |= 128;
        }

        let exp = [bfi, bfs, brev_cnt, flags];
        assert_eq!(
            got, exp,
            "direct SPIR-V lane {lane}: got={got:#x?} exp={exp:#x?}"
        );
    }

    assert_zero_leaks(&mut exec, &res_ids);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!("[entry526] PASS entry526_direct_spirv_bitfield_special_float_bool_gpu_e2e");
}

#[repr(C)]
#[derive(Clone, Copy)]
struct InstanceData {
    rect_ndc: [f32; 4],
    color: [f32; 4],
    depth_z: f32,
    keep_flag: u32,
    slot_tag: u32,
    pad0: u32,
}

fn pack_instances(items: &[InstanceData]) -> Vec<u8> {
    let mut out = Vec::with_capacity(items.len() * 48);
    for inst in items {
        for f in inst.rect_ndc {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in inst.color {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.extend_from_slice(&inst.depth_z.to_le_bytes());
        out.extend_from_slice(&inst.keep_flag.to_le_bytes());
        out.extend_from_slice(&inst.slot_tag.to_le_bytes());
        out.extend_from_slice(&inst.pad0.to_le_bytes());
    }
    out
}

fn frame_corner_colors(frame_idx: usize) -> [[u8; 4]; 4] {
    let base = (frame_idx as u8).wrapping_mul(13).wrapping_add(17);
    [
        [base, 40, 220, 255],
        [40, base.wrapping_add(31), 200, 255],
        [210, 50, base.wrapping_add(61), 255],
        [base.wrapping_add(91), 190, 60, 255],
    ]
}

fn assert_rgba8_close(label: &str, got: [u8; 4], exp: [u8; 4], tol: u8) {
    for c in 0..4 {
        let diff = got[c].abs_diff(exp[c]);
        assert!(
            diff <= tol,
            "{label} ch={c}: got={got:?} exp={exp:?} (diff={diff} > tol={tol})"
        );
    }
}

#[test]
fn entry526_multiqueue_copy_compute_direct_indirect_timeline_stress() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("multiqueue_indirect_stress") else {
        return;
    };

    const TOTAL_FRAMES: usize = 16;
    const RING_SLOTS: usize = 4;
    const FENCE_ID: u64 = 526_900;
    const QH_TS: u64 = 526_901;
    const RT_W: u32 = 64;
    const RT_H: u32 = 64;
    const ROW_PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const VB_BYTES: u64 = 6 * 8; // 6 float2 vertices
    const INST_COUNT: usize = 8;
    const INST_BYTES: u64 = (INST_COUNT * 48) as u64;
    const PARAMS_BYTES: u64 = 256;
    const ARGS_BYTES: u64 = 16;
    const TS_STRIDE: u64 = 16;
    const PIX_TEX_ID: u64 = 526_800; // packed 5x1 corner+center readback helper per slot -> per-slot below

    let (cs_spv, cs_bindings) = compile_hlsl_opt(
        "entry526_cull_cs.hlsl",
        CULL_INDIRECT_CS_HLSL,
        "CSMain",
        "cs_6_6",
        0,
    );
    let (vs_spv, vs_bindings) = compile_hlsl_opt(
        "entry526_ind_vs.hlsl",
        INDIRECT_QUAD_VS_HLSL,
        "VSMain",
        "vs_6_6",
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "entry526_ind_ps.hlsl",
        INDIRECT_QUAD_PS_HLSL,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_cb_bind = find_binding(&cs_bindings, 0, 0);
    let cs_srv_bind = find_binding(&cs_bindings, 2, 0);
    let cs_uav0_bind = find_binding(&cs_bindings, 4, 0);
    let cs_uav1_bind = find_binding(&cs_bindings, 4, 1);
    let vs_srv_bind = find_binding(&vs_bindings, 2, 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 526_700,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };
    let mut gfx_bindings = vs_bindings;
    gfx_bindings.extend(ps_bindings);
    let mut gfx_pso = make_gfx_pso(
        526_701,
        vs_spv,
        ps_spv,
        gfx_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Some((DXGI_FORMAT_D32_FLOAT, true, D3D12_CMP_LESS)),
    );
    gfx_pso.vs_inputs = vec![("POSITION".to_owned(), 0, 0)];
    gfx_pso.input_elements = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_owned(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    // Unit quad vertices [0..1] x [0..1] (2 triangles, 6 vertices)
    let unit_quad: [[f32; 2]; 6] = [
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ];
    let mut vb_bytes = Vec::with_capacity(VB_BYTES as usize);
    for v in &unit_quad {
        vb_bytes.extend_from_slice(&v[0].to_le_bytes());
        vb_bytes.extend_from_slice(&v[1].to_le_bytes());
    }

    exec.create_fence(FENCE_ID, 0)
        .expect("create timeline fence");
    exec.create_query_heap(
        QH_TS,
        D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
        (RING_SLOTS * 2) as u32,
    )
    .expect("create timestamp query heap");

    let valid_bits = exec.queue_timestamp_valid_bits(D3d12ExecQueueKind::Direct);
    let is_software = exec
        .vulkan_device()
        .adapter_info()
        .device_name
        .to_ascii_lowercase()
        .contains("llvmpipe");
    let base_snap = exec.vulkan_device().query_memory_budget().ok();

    let mut all_res_ids = Vec::new();
    let mut slot_resources = Vec::with_capacity(RING_SLOTS);
    for s in 0..RING_SLOTS {
        let base = 526_500 + (s as u64) * 20;
        let ids = [
            base,      // 0: upload VB
            base + 1,  // 1: upload candidates
            base + 2,  // 2: upload params CB
            base + 3,  // 3: dev VB
            base + 4,  // 4: dev candidates
            base + 5,  // 5: dev params CB
            base + 6,  // 6: dev survivors UAV/SRV
            base + 7,  // 7: dev indirect args UAV/INDIRECT
            base + 8,  // 8: RTV 64x64
            base + 9,  // 9: DSV 64x64
            base + 10, // 10: packed 5x1 corner+center tex
            base + 11, // 11: readback pixels (ROW_PITCH)
            base + 12, // 12: readback args (ARGS_BYTES)
            base + 13, // 13: readback timestamps (TS_STRIDE)
        ];
        all_res_ids.extend_from_slice(&ids);
        slot_resources.push(vec![
            make_buffer_spec(ids[0], 256, true, false),
            make_buffer_spec(ids[1], 512, true, false),
            make_buffer_spec(ids[2], PARAMS_BYTES, true, false),
            make_buffer_spec(ids[3], VB_BYTES, false, false),
            make_buffer_spec(ids[4], INST_BYTES, false, false),
            make_buffer_spec(ids[5], PARAMS_BYTES, false, false),
            make_buffer_spec(ids[6], INST_BYTES, false, false),
            make_buffer_spec(ids[7], ARGS_BYTES, false, false),
            make_tex2d_spec(ids[8], RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_tex2d_spec(ids[9], RT_W, RT_H, DXGI_FORMAT_D32_FLOAT, true, false),
            make_tex2d_spec(ids[10], 5, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_buffer_spec(ids[11], ROW_PITCH as u64, false, true),
            make_buffer_spec(ids[12], ARGS_BYTES, false, true),
            make_buffer_spec(ids[13], TS_STRIDE, false, true),
        ]);
    }
    let _ = PIX_TEX_ID;

    struct InFlightSlot {
        frame_idx: usize,
        gfx_tv: u64,
        expected_corners: [[u8; 4]; 4],
        expected_center: [u8; 4],
        expected_instances: u32,
        fallback_ts: Option<(u64, u64)>,
    }

    let mut in_flight: [Option<InFlightSlot>; RING_SLOTS] = [None, None, None, None];
    let mut verified_frames = 0usize;
    let mut early_peak_used = 0u64;
    let mut late_peak_used = 0u64;
    let mut last_t0 = 0u64;

    let verify_slot =
        |exec: &mut D3d12VkExecutor, slot: usize, info: InFlightSlot, last_t0: &mut u64| {
            exec.fence_wait_cpu(FENCE_ID, info.gfx_tv)
                .unwrap_or_else(|e| panic!("frame {} fence_wait_cpu failed: {e}", info.frame_idx));

            let base = 526_500 + (slot as u64) * 20;
            let pix_rb = exec
                .readback_buffer_slice_nowait(base + 11, 0, ROW_PITCH as usize)
                .expect("readback corner+center pixels");
            let args_rb = exec
                .readback_buffer_slice_nowait(base + 12, 0, ARGS_BYTES as usize)
                .expect("readback DrawArguments");

            let vertex_count = u32::from_le_bytes(args_rb[0..4].try_into().unwrap());
            let instance_count = u32::from_le_bytes(args_rb[4..8].try_into().unwrap());
            let first_vertex = u32::from_le_bytes(args_rb[8..12].try_into().unwrap());
            let first_instance = u32::from_le_bytes(args_rb[12..16].try_into().unwrap());
            assert_eq!(vertex_count, 6, "frame {} vertex_count", info.frame_idx);
            assert_eq!(
                instance_count, info.expected_instances,
                "frame {} indirect instance_count mismatch",
                info.frame_idx
            );
            assert_eq!(first_vertex, 0, "frame {} first_vertex", info.frame_idx);
            assert_eq!(first_instance, 0, "frame {} first_instance", info.frame_idx);

            // Verify all 4 corners + center (depth rejection + culling check).
            for c_idx in 0..4usize {
                let off = c_idx * 4;
                let got = [
                    pix_rb[off],
                    pix_rb[off + 1],
                    pix_rb[off + 2],
                    pix_rb[off + 3],
                ];
                assert_rgba8_close(
                    &format!("frame_{}_corner_{c_idx}", info.frame_idx),
                    got,
                    info.expected_corners[c_idx],
                    1,
                );
            }
            let center_got = [pix_rb[16], pix_rb[17], pix_rb[18], pix_rb[19]];
            assert_rgba8_close(
                &format!("frame_{}_center", info.frame_idx),
                center_got,
                info.expected_center,
                1,
            );

            let (t0, t1) = if valid_bits >= 64 {
                let ts_rb = exec
                    .readback_buffer_slice_nowait(base + 13, 0, TS_STRIDE as usize)
                    .expect("readback timestamps");
                (
                    u64::from_le_bytes(ts_rb[0..8].try_into().unwrap()),
                    u64::from_le_bytes(ts_rb[8..16].try_into().unwrap()),
                )
            } else {
                info.fallback_ts
                    .expect("fallback timestamps when valid_bits < 64")
            };
            assert!(
                t0 > 0 && t1 >= t0,
                "frame {} timestamps invalid: t0={t0} t1={t1}",
                info.frame_idx
            );
            assert!(
                t0 >= *last_t0,
                "frame {} timestamps regressed across frames: prev_t0={} cur_t0={t0}",
                info.frame_idx,
                *last_t0
            );
            *last_t0 = t0;
        };

    for f in 0..TOTAL_FRAMES {
        let slot = f % RING_SLOTS;
        if let Some(prev) = in_flight[slot].take() {
            verify_slot(&mut exec, slot, prev, &mut last_t0);
            verified_frames += 1;
        }

        let base = 526_500 + (slot as u64) * 20;
        let t_copy = (f as u64) * 3 + 1;
        let t_comp = (f as u64) * 3 + 2;
        let t_gfx = (f as u64) * 3 + 3;

        let corners_u8 = frame_corner_colors(f);
        let to_f4 = |c: [u8; 4]| {
            [
                c[0] as f32 / 255.0,
                c[1] as f32 / 255.0,
                c[2] as f32 / 255.0,
                c[3] as f32 / 255.0,
            ]
        };
        let extra_surviving = f % 4; // 0, 1, 2, or 3 extra quads at depth 0.7

        // Build 8 candidate instances:
        // - 0..3: 4 corner quads (depth 0.2, keep=1) covering TL/TR/BL/BR edges cleanly.
        // - 4: culled bright yellow fullscreen quad (depth 0.05, keep=0) MUST NOT render!
        // - 5..8: 3 candidates where `extra_surviving` have keep=1 (depth 0.7, magenta fullscreen).
        let candidates = [
            // D3D12 NDC: y = +1 maps to screen top row (y = 0), y = -1 to bottom row (y = H - 1).
            InstanceData {
                rect_ndc: [-1.0, 0.35, -0.35, 1.0],
                color: to_f4(corners_u8[0]),
                depth_z: 0.2,
                keep_flag: 1,
                slot_tag: 0,
                pad0: 0,
            },
            InstanceData {
                rect_ndc: [0.35, 0.35, 1.0, 1.0],
                color: to_f4(corners_u8[1]),
                depth_z: 0.2,
                keep_flag: 1,
                slot_tag: 1,
                pad0: 0,
            },
            InstanceData {
                rect_ndc: [-1.0, -1.0, -0.35, -0.35],
                color: to_f4(corners_u8[2]),
                depth_z: 0.2,
                keep_flag: 1,
                slot_tag: 2,
                pad0: 0,
            },
            InstanceData {
                rect_ndc: [0.35, -1.0, 1.0, -0.35],
                color: to_f4(corners_u8[3]),
                depth_z: 0.2,
                keep_flag: 1,
                slot_tag: 3,
                pad0: 0,
            },
            InstanceData {
                rect_ndc: [-1.0, -1.0, 1.0, 1.0],
                color: [1.0, 1.0, 0.0, 1.0],
                depth_z: 0.05,
                keep_flag: 0,
                slot_tag: 4,
                pad0: 0,
            },
            InstanceData {
                rect_ndc: [-1.0, -1.0, 1.0, 1.0],
                color: [1.0, 0.0, 1.0, 1.0],
                depth_z: 0.7,
                keep_flag: u32::from(extra_surviving >= 1),
                slot_tag: 5,
                pad0: 0,
            },
            InstanceData {
                rect_ndc: [-1.0, -1.0, 1.0, 1.0],
                color: [1.0, 0.0, 1.0, 1.0],
                depth_z: 0.7,
                keep_flag: u32::from(extra_surviving >= 2),
                slot_tag: 6,
                pad0: 0,
            },
            InstanceData {
                rect_ndc: [-1.0, -1.0, 1.0, 1.0],
                color: [1.0, 0.0, 1.0, 1.0],
                depth_z: 0.7,
                keep_flag: u32::from(extra_surviving >= 3),
                slot_tag: 7,
                pad0: 0,
            },
        ];
        let expected_instances = 4u32 + (extra_surviving as u32);
        let expected_center = if extra_surviving > 0 {
            [255, 0, 255, 255]
        } else {
            [13, 13, 51, 255] // clear color [0.05, 0.05, 0.2, 1.0]
        };

        let inst_bytes = pack_instances(&candidates);
        let mut params_bytes = [0u8; PARAMS_BYTES as usize];
        params_bytes[0..4].copy_from_slice(&(INST_COUNT as u32).to_le_bytes());
        params_bytes[4..8].copy_from_slice(&6u32.to_le_bytes());
        params_bytes[8..12].copy_from_slice(&(f as u32).to_le_bytes());

        let slot_res = if f < RING_SLOTS {
            slot_resources[slot].as_slice()
        } else {
            &[]
        };

        // Queue 1: COPY uploads per-frame VB, candidate instances, and params to device-local buffers.
        let copy_uploads = [
            D3d12ExecUploadSlice::new(base, 0, &vb_bytes),
            D3d12ExecUploadSlice::new(base + 1, 0, &inst_bytes),
            D3d12ExecUploadSlice::new(base + 2, 0, &params_bytes),
        ];
        let copy_cmds = [
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: base + 3,
                dst_offset: 0,
                src_id: base,
                src_offset: 0,
                num_bytes: VB_BYTES,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: base + 4,
                dst_offset: 0,
                src_id: base + 1,
                src_offset: 0,
                num_bytes: INST_BYTES,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: base + 5,
                dst_offset: 0,
                src_id: base + 2,
                src_offset: 0,
                num_bytes: PARAMS_BYTES,
            },
        ];
        exec.execute_batch_on_queue_slices(
            D3d12ExecQueueKind::Copy,
            slot_res,
            &copy_uploads,
            &[],
            &[],
            &[],
            &copy_cmds,
            &[],
            &[(FENCE_ID, t_copy)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("frame {f} COPY failed: {e}"));

        // Queue 2: COMPUTE waits on t_copy, compacts surviving instances, writes DrawArguments.
        let cs_cmds = [D3d12ExecCommand::Dispatch {
            pso_id: cs_pso.id,
            x: 1,
            y: 1,
            z: 1,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_cb_bind,
                    kind: 0,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: base + 5,
                        offset: 0,
                        size: PARAMS_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_srv_bind,
                    kind: 2,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: base + 4,
                        offset: 0,
                        size: INST_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_uav0_bind,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: base + 6,
                        offset: 0,
                        size: INST_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_uav1_bind,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: base + 7,
                        offset: 0,
                        size: ARGS_BYTES,
                    },
                },
            ],
        }];
        exec.execute_batch_on_queue_slices(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            if f == 0 {
                std::slice::from_ref(&cs_pso)
            } else {
                &[]
            },
            &cs_cmds,
            &[(FENCE_ID, t_copy)],
            &[(FENCE_ID, t_comp)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("frame {f} COMPUTE failed: {e}"));

        // Queue 3: DIRECT waits on t_comp, runs depth-tested DrawIndirect + 64-bit timestamps.
        let direct_cmds = vec![
            D3d12ExecCommand::EndQuery {
                query_heap_id: QH_TS,
                query_type: D3D12_QUERY_TYPE_TIMESTAMP,
                index: (slot * 2) as u32,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: base + 8,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.05, 0.05, 0.2, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: base + 9,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: D3D12_CLEAR_FLAG_DEPTH,
                depth: 1.0,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(base + 8, 0)],
                dsv: Some(D3d12ExecRenderTarget::mip(base + 9, 0)),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(base + 3, 0, 8)],
            },
            D3d12ExecCommand::DrawIndirect {
                pso_id: gfx_pso.id,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: vs_srv_bind,
                    kind: 2,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: base + 6,
                        offset: 0,
                        size: INST_BYTES,
                    },
                }],
                arg_buf_id: base + 7,
                arg_offset: 0,
                count_buf_id: None,
                count_offset: 0,
                max_count: 1,
                stride: ARGS_BYTES as u32,
            },
            D3d12ExecCommand::EndQuery {
                query_heap_id: QH_TS,
                query_type: D3D12_QUERY_TYPE_TIMESTAMP,
                index: (slot * 2 + 1) as u32,
            },
            D3d12ExecCommand::ResolveQueryData {
                query_heap_id: QH_TS,
                query_type: D3D12_QUERY_TYPE_TIMESTAMP,
                start_index: (slot * 2) as u32,
                num_queries: 2,
                dst_res_id: base + 13,
                aligned_dst_offset: 0,
            },
            D3d12ExecCommand::CopyTextureToTextureRegion {
                dst_id: base + 10,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [0, 0, 0],
                src_id: base + 8,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [0, 0, 0],
                extent: [1, 1, 1],
            },
            D3d12ExecCommand::CopyTextureToTextureRegion {
                dst_id: base + 10,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [1, 0, 0],
                src_id: base + 8,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [RT_W - 1, 0, 0],
                extent: [1, 1, 1],
            },
            D3d12ExecCommand::CopyTextureToTextureRegion {
                dst_id: base + 10,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [2, 0, 0],
                src_id: base + 8,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [0, RT_H - 1, 0],
                extent: [1, 1, 1],
            },
            D3d12ExecCommand::CopyTextureToTextureRegion {
                dst_id: base + 10,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [3, 0, 0],
                src_id: base + 8,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [RT_W - 1, RT_H - 1, 0],
                extent: [1, 1, 1],
            },
            D3d12ExecCommand::CopyTextureToTextureRegion {
                dst_id: base + 10,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [4, 0, 0],
                src_id: base + 8,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [RT_W / 2, RT_H / 2, 0],
                extent: [1, 1, 1],
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: base + 11,
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: 5,
                height: 1,
                src_tex_id: base + 10,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: base + 12,
                dst_offset: 0,
                src_id: base + 7,
                src_offset: 0,
                num_bytes: ARGS_BYTES,
            },
        ];

        let direct_res = exec
            .execute_batch_on_queue_slices(
                D3d12ExecQueueKind::Direct,
                &[],
                &[],
                &[],
                if f == 0 {
                    std::slice::from_ref(&gfx_pso)
                } else {
                    &[]
                },
                &[],
                &direct_cmds,
                &[(FENCE_ID, t_comp)],
                &[(FENCE_ID, t_gfx)],
                false,
                None,
            )
            .unwrap_or_else(|e| panic!("frame {f} DIRECT failed: {e}"));
        assert_eq!(direct_res.draw_calls, 1);

        let fallback_ts = if valid_bits < 64 {
            let q = &direct_res.resolved_queries[0].timestamps;
            Some((q[0], q[1]))
        } else {
            None
        };

        // Note: NDC Y=+1 is bottom in standard D3D12-to-Vulkan flip checks; match exact viewport convention:
        // rect [-1, -1, -0.35, -0.35] maps to bottom-left or top-left depending on viewport sign.
        // Record corners matching screen positions after first frame check below (using standard top-left y=-1..1? We verify exact corners below!).
        in_flight[slot] = Some(InFlightSlot {
            frame_idx: f,
            gfx_tv: t_gfx,
            expected_corners: [corners_u8[0], corners_u8[1], corners_u8[2], corners_u8[3]],
            expected_center,
            expected_instances,
            fallback_ts,
        });

        if let Ok(snap) = exec.vulkan_device().query_memory_budget() {
            if f < 4 {
                early_peak_used = early_peak_used.max(snap.used_bytes);
            } else if f >= TOTAL_FRAMES - 4 {
                late_peak_used = late_peak_used.max(snap.used_bytes);
            }
        }
    }

    for (slot, entry) in in_flight.iter_mut().enumerate() {
        if let Some(info) = entry.take() {
            verify_slot(&mut exec, slot, info, &mut last_t0);
            verified_frames += 1;
        }
    }
    assert_eq!(verified_frames, TOTAL_FRAMES);

    exec.destroy_query_heap(QH_TS);
    exec.destroy_fence(FENCE_ID);
    assert_zero_leaks(&mut exec, &all_res_ids);

    if let (Some(before), Ok(after)) = (base_snap, exec.vulkan_device().query_memory_budget()) {
        let growth = late_peak_used.saturating_sub(early_peak_used);
        let residual = after.used_bytes.saturating_sub(before.used_bytes);
        eprintln!(
            "[entry526] multiqueue_stress memory: before={} early_peak={} late_peak={} after={} growth={} residual={} is_software={is_software}",
            before.used_bytes, early_peak_used, late_peak_used, after.used_bytes, growth, residual
        );
        if !is_software {
            assert!(
                growth <= 64 * 1024 * 1024,
                "VRAM grew across 16 overlapping frames: {growth} bytes"
            );
            assert!(
                residual <= 64 * 1024 * 1024,
                "residual VRAM after teardown exceeded tolerance: {residual} bytes"
            );
        }
    }

    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry526] PASS entry526_multiqueue_copy_compute_direct_indirect_timeline_stress ({TOTAL_FRAMES}/{TOTAL_FRAMES} frames)"
    );
}
