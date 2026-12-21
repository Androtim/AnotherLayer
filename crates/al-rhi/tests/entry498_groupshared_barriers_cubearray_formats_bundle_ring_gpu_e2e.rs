//! Entry #498: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. Entry #495 `cs_6_6` shaders with `groupshared float tile[8][8]` (8x8 transpose) and
//!    `groupshared` struct parallel tree reduction using `GroupMemoryBarrierWithGroupSync`
//!    and `AllMemoryBarrierWithGroupSync` (plus all 6 barrier intrinsics), verified bit-for-bit.
//! 2. Mipmapped `TextureCube` (6 faces x 2 mips) and `TextureCubeArray` (12 faces = 2 cubes)
//!    sampling across all 6 cardinal directions, `SampleGrad` mip selection, and
//!    `SampleCmpLevelZero` depth cube / depth cube array shadow comparison.
//! 3. Render-target round-trips (direct raw readback + shader `Load`/`SampleLevel` readback)
//!    across `R10G10B10A2_UNORM`, `R11G11B10_FLOAT`, `R16G16B16A16_SNORM`,
//!    `R16G16B16A16_SINT`, `R32G32_UINT`, and `R8G8_SNORM`.
//! 4. A single `ExecuteBundle` batch recording 64 `DrawInstanced` calls with distinct
//!    256-byte-aligned dynamic CBV ring offsets and 16-DWORD inline root constants,
//!    verifying all 64 screen tiles receive exact unique colors with zero offset clobbering.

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

const DXGI_FORMAT_R16G16B16A16_SNORM: u32 = 13;
const DXGI_FORMAT_R16G16B16A16_SINT: u32 = 14;
const DXGI_FORMAT_R32G32_UINT: u32 = 17;
const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R8G8_SNORM: u32 = 51;

const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_LESS_EQUAL: u32 = 4;
const D3D12_CMP_GREATER: u32 = 5;
const D3D12_CMP_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT: u32 = 0x80;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_ALL_GFX: u32 = SHADER_STAGE_VERTEX_BIT | SHADER_STAGE_FRAGMENT_BIT;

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
    let dir = std::env::temp_dir().join(format!("al_entry498_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry498 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry498] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        info.device_name, info.vendor_id, info.device_id,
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

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        for &b in *list {
            if !out
                .iter()
                .any(|e: &D3d12ExecShaderBindingSpec| e.spirv_binding == b.spirv_binding)
            {
                out.push(b);
            }
        }
    }
    out
}

fn find_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kind: u32,
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register}: {bindings:?}"))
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
    (opt, convert_bindings(&compiled.bindings, binding_offset))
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

#[allow(clippy::too_many_arguments)]
fn tex_spec(
    id: u64,
    dimension: u32,
    width: u32,
    height: u32,
    depth_or_array_size: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension,
            width,
            height,
            depth_or_array_size,
            mip_levels,
            sample_count: 1,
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

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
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
        max_lod: 16.0,
    }
}

fn cmp_point_clamp_sampler(comparison_func: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 16.0,
    }
}

fn aligned_pitch(row_bytes: u32) -> u32 {
    row_bytes.div_ceil(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
}

fn read_rgba8(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_i32_le(bytes: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap())
}

fn read_i16_le(bytes: &[u8], off: usize) -> i16 {
    i16::from_le_bytes(bytes[off..off + 2].try_into().unwrap())
}

fn pack_rgba8_slice(rgba: [u8; 4], width: u32, height: u32, pitch: u32) -> Vec<u8> {
    let mut out = vec![0u8; (pitch * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let off = (y * pitch + x * 4) as usize;
            out[off..off + 4].copy_from_slice(&rgba);
        }
    }
    out
}

fn pack_f32_slice(val: f32, width: u32, height: u32, pitch: u32) -> Vec<u8> {
    let mut out = vec![0u8; (pitch * height) as usize];
    let vb = val.to_le_bytes();
    for y in 0..height {
        for x in 0..width {
            let off = (y * pitch + x * 4) as usize;
            out[off..off + 4].copy_from_slice(&vb);
        }
    }
    out
}

/// Decode unsigned small float (`exponent_bits = 5`, `mantissa_bits = 6` for R/G or `5` for B).
fn decode_uf11_uf10(bits: u32, mant_bits: u32) -> f32 {
    let exp_mask = 0x1Fu32;
    let mant_mask = (1u32 << mant_bits) - 1;
    let exp = (bits >> mant_bits) & exp_mask;
    let mant = bits & mant_mask;
    if exp == 0 {
        if mant == 0 {
            0.0
        } else {
            (mant as f32) * 2.0f32.powi(-14 - (mant_bits as i32))
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        let scale = 1.0 + (mant as f32) / ((1u32 << mant_bits) as f32);
        scale * 2.0f32.powi((exp as i32) - 15)
    }
}

fn decode_r11g11b10_float(packed: u32) -> [f32; 3] {
    let r_bits = packed & 0x7FF;
    let g_bits = (packed >> 11) & 0x7FF;
    let b_bits = (packed >> 22) & 0x3FF;
    [
        decode_uf11_uf10(r_bits, 6),
        decode_uf11_uf10(g_bits, 6),
        decode_uf11_uf10(b_bits, 5),
    ]
}

// ============================================================================
// Test 1: Entry #495 cs_6_6 groupshared 2D tile transpose + struct parallel
//         tree reduction with GroupMemoryBarrierWithGroupSync and
//         AllMemoryBarrierWithGroupSync (bit-for-bit verification)
// ============================================================================

#[test]
fn entry498_groupshared_2d_tile_struct_reduction_barriers_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("groupshared_barriers") else {
        return;
    };

    // Exact Entry #495 cs_6_6 shader exercising tile[8][8], sharedBuf[16], and all 6 barriers.
    let e495_cs_src = r#"
struct MyStruct {
    uint count;
    float weight;
    float2 uv;
};

RWStructuredBuffer<float> gOut : register(u0);
groupshared float tile[8][8];
groupshared MyStruct sharedBuf[16];

[numthreads(8, 8, 1)]
void CSMain(uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) {
    tile[gtid.y][gtid.x] = (float)(gtid.y * 8u + gtid.x);
    GroupMemoryBarrier();
    GroupMemoryBarrierWithGroupSync();

    if (gidx < 16u) {
        sharedBuf[gidx].count = gidx + 1u;
        sharedBuf[gidx].weight = tile[gidx & 7u][(gidx + 1u) & 7u];
        sharedBuf[gidx].uv = float2((float)gtid.x, (float)gtid.y);
    }
    DeviceMemoryBarrier();
    DeviceMemoryBarrierWithGroupSync();

    AllMemoryBarrier();
    AllMemoryBarrierWithGroupSync();

    uint slot = gidx & 15u;
    float sum = tile[gtid.x][gtid.y] + sharedBuf[slot].weight + (float)sharedBuf[slot].count + sharedBuf[slot].uv.x;
    gOut[gidx] = sum;
}
"#;

    // 8x8 tile transpose + parallel tree reduction in groupshared struct array across 4 workgroups.
    let reduce_cs_src = r#"
struct ReduceNode {
    uint count;
    uint tag_xor;
    float sum;
    float max_val;
};

StructuredBuffer<float> gIn : register(t0);
RWStructuredBuffer<float> gTransposed : register(u0);
RWStructuredBuffer<ReduceNode> gReduced : register(u1);

groupshared float tile[8][8];
groupshared ReduceNode sharedAcc[64];

[numthreads(8, 8, 1)]
void CSMain(
    uint3 gtid : SV_GroupThreadID,
    uint3 gid : SV_GroupID,
    uint gidx : SV_GroupIndex
) {
    uint base = gid.x * 64u;
    float val = gIn[base + gidx];
    tile[gtid.y][gtid.x] = val;
    GroupMemoryBarrierWithGroupSync();

    // 8x8 transpose: read transposed cell and write back.
    float tval = tile[gtid.x][gtid.y];
    gTransposed[base + gidx] = tval;

    // Seed groupshared struct array for 64 -> 1 parallel tree reduction.
    uint tag = ((gid.x + 1u) * 131u) ^ (gidx * 17u + 3u);
    sharedAcc[gidx].count = 1u;
    sharedAcc[gidx].tag_xor = tag;
    sharedAcc[gidx].sum = tval;
    sharedAcc[gidx].max_val = tval;
    AllMemoryBarrierWithGroupSync();

    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (gidx < stride) {
            sharedAcc[gidx].count += sharedAcc[gidx + stride].count;
            sharedAcc[gidx].tag_xor ^= sharedAcc[gidx + stride].tag_xor;
            sharedAcc[gidx].sum += sharedAcc[gidx + stride].sum;
            float other_max = sharedAcc[gidx + stride].max_val;
            if (other_max > sharedAcc[gidx].max_val) {
                sharedAcc[gidx].max_val = other_max;
            }
        }
        if ((stride & 16u) != 0u) {
            AllMemoryBarrierWithGroupSync();
        } else {
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (gidx == 0u) {
        gReduced[gid.x] = sharedAcc[0];
    }
}
"#;

    let (cs_e495_spv, cs_e495_binds) =
        compile_hlsl_opt("e498_e495_cs66.hlsl", e495_cs_src, "CSMain", "cs_6_6", 0);
    let (cs_red_spv, cs_red_binds) = compile_hlsl_opt(
        "e498_transpose_reduce_cs66.hlsl",
        reduce_cs_src,
        "CSMain",
        "cs_6_6",
        0,
    );

    let e495_u0 = find_binding(&cs_e495_binds, 4, 0);
    let red_t0 = find_binding(&cs_red_binds, 2, 0);
    let red_u0 = find_binding(&cs_red_binds, 4, 0);
    let red_u1 = find_binding(&cs_red_binds, 4, 1);

    const GROUPS: usize = 4;
    const TOTAL_ELEMS: usize = GROUPS * 64;
    const IN_BYTES: u64 = (TOTAL_ELEMS * 4) as u64;
    const E495_OUT_BYTES: u64 = 64 * 4;
    const REDUCED_BYTES: u64 = (GROUPS * 16) as u64;

    let mut input_vals = Vec::with_capacity(TOTAL_ELEMS);
    let mut input_bytes = Vec::with_capacity(IN_BYTES as usize);
    for g in 0..GROUPS {
        for i in 0..64usize {
            // Exact small integers in IEEE 754 f32 so sums match bit-for-bit.
            let v = (g * 64 + i + 1) as f32;
            input_vals.push(v);
            input_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }

    let id_e495_out: u64 = 498_1001;
    let id_in: u64 = 498_1002;
    let id_transposed: u64 = 498_1003;
    let id_reduced: u64 = 498_1004;

    let resources = [
        buf_spec(id_e495_out, E495_OUT_BYTES, false, true),
        buf_spec(id_in, IN_BYTES, true, false),
        buf_spec(id_transposed, IN_BYTES, false, true),
        buf_spec(id_reduced, REDUCED_BYTES, false, true),
    ];

    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: 498_100,
            cs_spirv: cs_e495_spv,
            bindings: cs_e495_binds,
        },
        D3d12ExecComputePsoSpec {
            id: 498_101,
            cs_spirv: cs_red_spv,
            bindings: cs_red_binds,
        },
    ];

    let cmds = [
        D3d12ExecCommand::FillBuffer {
            dst_id: id_e495_out,
            dst_offset: 0,
            num_bytes: E495_OUT_BYTES,
            pattern: vec![0, 0, 0, 0],
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 498_100,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: e495_u0.spirv_binding,
                kind: e495_u0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: id_e495_out,
                    offset: 0,
                    size: E495_OUT_BYTES,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: id_transposed,
            dst_offset: 0,
            num_bytes: IN_BYTES,
            pattern: vec![0, 0, 0, 0],
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: id_reduced,
            dst_offset: 0,
            num_bytes: REDUCED_BYTES,
            pattern: vec![0, 0, 0, 0],
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 498_101,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: red_t0.spirv_binding,
                    kind: red_t0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: id_in,
                        offset: 0,
                        size: IN_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: red_u0.spirv_binding,
                    kind: red_u0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: id_transposed,
                        offset: 0,
                        size: IN_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: red_u1.spirv_binding,
                    kind: red_u1.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: id_reduced,
                        offset: 0,
                        size: REDUCED_BYTES,
                    },
                },
            ],
            x: GROUPS as u32,
            y: 1,
            z: 1,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(id_in, input_bytes.as_slice())],
            &[
                (id_e495_out, E495_OUT_BYTES as usize),
                (id_transposed, IN_BYTES as usize),
                (id_reduced, REDUCED_BYTES as usize),
            ],
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("groupshared_barriers execute_batch");

    // Verify Entry #495 shader output bit-for-bit across all 64 cells.
    let e495_bytes = find_rb(&res.readback_buffers, id_e495_out);
    let mut tile_ref = [[0.0f32; 8]; 8];
    for (y, row) in tile_ref.iter_mut().enumerate() {
        for (x, cell) in row.iter_mut().enumerate() {
            *cell = (y * 8 + x) as f32;
        }
    }
    let mut sb_count = [0u32; 16];
    let mut sb_weight = [0.0f32; 16];
    let mut sb_uvx = [0.0f32; 16];
    for gidx in 0..16usize {
        let gx = gidx % 8;
        sb_count[gidx] = (gidx + 1) as u32;
        sb_weight[gidx] = tile_ref[gidx & 7][(gidx + 1) & 7];
        sb_uvx[gidx] = gx as f32;
    }
    for gidx in 0..64usize {
        let gx = gidx % 8;
        let gy = gidx / 8;
        let slot = gidx & 15;
        let exp = tile_ref[gx][gy] + sb_weight[slot] + (sb_count[slot] as f32) + sb_uvx[slot];
        let got = read_f32_le(e495_bytes, gidx * 4);
        assert_eq!(
            got.to_bits(),
            exp.to_bits(),
            "Entry #495 cs_6_6 cell {gidx} ({gx},{gy}): got={got} (0x{:08x}) exp={exp} (0x{:08x})",
            got.to_bits(),
            exp.to_bits()
        );
    }

    // Verify 8x8 transpose and parallel tree reduction bit-for-bit across all 4 workgroups.
    let trans_bytes = find_rb(&res.readback_buffers, id_transposed);
    let red_bytes = find_rb(&res.readback_buffers, id_reduced);
    for g in 0..GROUPS {
        let base = g * 64;
        let mut exp_xor = 0u32;
        let mut exp_sum = 0.0f32;
        let mut exp_max = f32::NEG_INFINITY;
        for gy in 0..8usize {
            for gx in 0..8usize {
                let gidx = gy * 8 + gx;
                let exp_t = input_vals[base + gx * 8 + gy];
                let got_t = read_f32_le(trans_bytes, (base + gidx) * 4);
                assert_eq!(
                    got_t.to_bits(),
                    exp_t.to_bits(),
                    "transpose group={g} ({gx},{gy}): got={got_t} exp={exp_t}"
                );
                let tag = (((g + 1) as u32) * 131u32) ^ ((gidx as u32) * 17u32 + 3u32);
                exp_xor ^= tag;
                exp_sum += exp_t;
                if exp_t > exp_max {
                    exp_max = exp_t;
                }
            }
        }
        let off = g * 16;
        let got_count = read_u32_le(red_bytes, off);
        let got_xor = read_u32_le(red_bytes, off + 4);
        let got_sum = read_f32_le(red_bytes, off + 8);
        let got_max = read_f32_le(red_bytes, off + 12);
        assert_eq!(got_count, 64, "reduction group={g} count mismatch");
        assert_eq!(
            got_xor, exp_xor,
            "reduction group={g} tag_xor mismatch: got=0x{got_xor:08x} exp=0x{exp_xor:08x}"
        );
        assert_eq!(
            got_sum.to_bits(),
            exp_sum.to_bits(),
            "reduction group={g} sum mismatch: got={got_sum} exp={exp_sum}"
        );
        assert_eq!(
            got_max.to_bits(),
            exp_max.to_bits(),
            "reduction group={g} max mismatch: got={got_max} exp={exp_max}"
        );
    }

    eprintln!(
        "[entry498] test 1 PASS: e495 64 cells + 4x(8x8 transpose + struct reduction) bit-exact"
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Mipmapped TextureCube (6 faces x 2 mips) + TextureCubeArray
//         (12 faces = 2 cubes) + SampleGrad + SampleCmpLevelZero
// ============================================================================

#[test]
fn entry498_texture_cube_and_cube_array_sample_grad_cmp_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("cube_and_cubearray") else {
        return;
    };

    // 1. Mipmapped TextureCube sampling (rows: 0=mip0, 1=mip1, 2=grad small->mip0, 3=grad large->mip1).
    // Uses a single return at function exit; see Entry #498 devlog regarding an al-shader/NVIDIA
    // early-return merge-block interaction observed when all four branches returned directly.
    let cube_ps = r#"
TextureCube<float4> cubeTex : register(t0);
SamplerState samp0 : register(s0);
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target {
    int face = int(floor(input.pos.x));
    int mode = int(floor(input.pos.y));
    float3 dir = float3(1.0, 0.0, 0.0);
    float3 tx = float3(0.0, 0.0, -1.0);
    float3 ty = float3(0.0, -1.0, 0.0);
    if (face == 0)      { dir = float3( 1.0,  0.0,  0.0); tx = float3(0.0, 0.0, -1.0); ty = float3(0.0, -1.0, 0.0); }
    else if (face == 1) { dir = float3(-1.0,  0.0,  0.0); tx = float3(0.0, 0.0,  1.0); ty = float3(0.0, -1.0, 0.0); }
    else if (face == 2) { dir = float3( 0.0,  1.0,  0.0); tx = float3(1.0, 0.0,  0.0); ty = float3(0.0,  0.0, 1.0); }
    else if (face == 3) { dir = float3( 0.0, -1.0,  0.0); tx = float3(1.0, 0.0,  0.0); ty = float3(0.0,  0.0,-1.0); }
    else if (face == 4) { dir = float3( 0.0,  0.0,  1.0); tx = float3(1.0, 0.0,  0.0); ty = float3(0.0, -1.0, 0.0); }
    else                { dir = float3( 0.0,  0.0, -1.0); tx = float3(-1.0, 0.0, 0.0); ty = float3(0.0, -1.0, 0.0); }

    float4 res;
    if (mode == 0) {
        res = cubeTex.SampleLevel(samp0, dir, 0.0);
    } else if (mode == 1) {
        res = cubeTex.SampleLevel(samp0, dir, 1.0);
    } else if (mode == 2) {
        res = cubeTex.SampleGrad(samp0, dir, tx * 0.01, ty * 0.01);
    } else {
        res = cubeTex.SampleGrad(samp0, dir, tx * 0.5, ty * 0.5);
    }
    return res;
}
"#;

    // 2. TextureCubeArray color sampling (12 cols = cube*6 + face; row 0 = SampleLevel, row 1 = SampleGrad).
    // Uses a single return at function exit to match cube_ps.
    let cubearr_color_ps = r#"
TextureCubeArray<float4> cubeArr : register(t0);
SamplerState samp0 : register(s0);
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target {
    int ix = int(floor(input.pos.x));
    int iy = int(floor(input.pos.y));
    int cube = ix / 6;
    int face = ix - cube * 6;
    float3 dir = float3(1.0, 0.0, 0.0);
    float3 tx = float3(0.0, 0.0, -1.0);
    float3 ty = float3(0.0, -1.0, 0.0);
    if (face == 0)      { dir = float3( 1.0,  0.0,  0.0); tx = float3(0.0, 0.0, -1.0); ty = float3(0.0, -1.0, 0.0); }
    else if (face == 1) { dir = float3(-1.0,  0.0,  0.0); tx = float3(0.0, 0.0,  1.0); ty = float3(0.0, -1.0, 0.0); }
    else if (face == 2) { dir = float3( 0.0,  1.0,  0.0); tx = float3(1.0, 0.0,  0.0); ty = float3(0.0,  0.0, 1.0); }
    else if (face == 3) { dir = float3( 0.0, -1.0,  0.0); tx = float3(1.0, 0.0,  0.0); ty = float3(0.0,  0.0,-1.0); }
    else if (face == 4) { dir = float3( 0.0,  0.0,  1.0); tx = float3(1.0, 0.0,  0.0); ty = float3(0.0, -1.0, 0.0); }
    else                { dir = float3( 0.0,  0.0, -1.0); tx = float3(-1.0, 0.0, 0.0); ty = float3(0.0, -1.0, 0.0); }

    float4 coord = float4(dir, float(cube));
    float4 res;
    if (iy == 0) {
        res = cubeArr.SampleLevel(samp0, coord, 0.0);
    } else {
        res = cubeArr.SampleGrad(samp0, coord, tx * 0.02, ty * 0.02);
    }
    return res;
}
"#;

    // 3. Depth TextureCube + Depth TextureCubeArray SampleCmpLevelZero.
    let cube_cmp_ps = r#"
TextureCube<float> shadowCube : register(t0);
TextureCubeArray<float> shadowCubeArr : register(t1);
SamplerComparisonState cmpLe : register(s0);
SamplerComparisonState cmpGt : register(s1);
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target {
    int ix = int(floor(input.pos.x));
    int iy = int(floor(input.pos.y));
    int cube = ix / 6;
    int face = ix - cube * 6;
    float3 dir = float3(1.0, 0.0, 0.0);
    if (face == 0)      dir = float3( 1.0,  0.0,  0.0);
    else if (face == 1) dir = float3(-1.0,  0.0,  0.0);
    else if (face == 2) dir = float3( 0.0,  1.0,  0.0);
    else if (face == 3) dir = float3( 0.0, -1.0,  0.0);
    else if (face == 4) dir = float3( 0.0,  0.0,  1.0);
    else                dir = float3( 0.0,  0.0, -1.0);

    float d_arr = float(ix + 1) / 16.0;
    float v_arr = 0.0;
    if (iy == 0)      v_arr = shadowCubeArr.SampleCmpLevelZero(cmpLe, float4(dir, float(cube)), d_arr - 0.03);
    else if (iy == 1) v_arr = shadowCubeArr.SampleCmpLevelZero(cmpLe, float4(dir, float(cube)), d_arr + 0.03);
    else if (iy == 2) v_arr = shadowCubeArr.SampleCmpLevelZero(cmpGt, float4(dir, float(cube)), d_arr - 0.03);
    else              v_arr = shadowCubeArr.SampleCmpLevelZero(cmpGt, float4(dir, float(cube)), d_arr + 0.03);

    float d_single = float(face + 1) / 10.0;
    float v_single = 0.0;
    if (iy == 0)      v_single = shadowCube.SampleCmpLevelZero(cmpLe, dir, d_single - 0.03);
    else if (iy == 1) v_single = shadowCube.SampleCmpLevelZero(cmpLe, dir, d_single + 0.03);
    else if (iy == 2) v_single = shadowCube.SampleCmpLevelZero(cmpGt, dir, d_single - 0.03);
    else              v_single = shadowCube.SampleCmpLevelZero(cmpGt, dir, d_single + 0.03);

    return float4(v_arr, v_single, 0.0, 1.0);
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e498_fs_vs.hlsl", FULLSCREEN_TRI_VS, "main", "vs_5_0", 0);
    let (cube_ps_spv, cube_binds) = compile_hlsl_opt(
        "e498_cube_ps.hlsl",
        cube_ps,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ca_ps_spv, ca_binds) = compile_hlsl_opt(
        "e498_ca_ps.hlsl",
        cubearr_color_ps,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cmp_ps_spv, cmp_binds) = compile_hlsl_opt(
        "e498_cube_cmp_ps.hlsl",
        cube_cmp_ps,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cube_t0 = find_binding(&cube_binds, 1, 0);
    let cube_s0 = find_binding(&cube_binds, 3, 0);
    let ca_t0 = find_binding(&ca_binds, 1, 0);
    let ca_s0 = find_binding(&ca_binds, 3, 0);
    let cmp_t0 = find_binding(&cmp_binds, 1, 0);
    let cmp_t1 = find_binding(&cmp_binds, 1, 1);
    let cmp_s0 = find_binding(&cmp_binds, 3, 0);
    let cmp_s1 = find_binding(&cmp_binds, 3, 1);

    const CUBE_M0: u32 = 16;
    const CUBE_M1: u32 = 8;
    const CA_SZ: u32 = 8;
    const DC_SZ: u32 = 8;

    let cube_m0_pitch = aligned_pitch(CUBE_M0 * 4);
    let cube_m1_pitch = aligned_pitch(CUBE_M1 * 4);
    let ca_pitch = aligned_pitch(CA_SZ * 4);
    let dc_pitch = aligned_pitch(DC_SZ * 4);

    let mip0_colors: [[u8; 4]; 6] = [
        [240, 20, 20, 255],
        [20, 240, 20, 255],
        [20, 20, 240, 255],
        [240, 240, 20, 255],
        [20, 240, 240, 255],
        [240, 20, 240, 255],
    ];
    let mip1_colors: [[u8; 4]; 6] = [
        [120, 10, 60, 255],
        [10, 120, 80, 255],
        [40, 60, 120, 255],
        [130, 110, 30, 255],
        [30, 130, 110, 255],
        [110, 30, 130, 255],
    ];
    let mut ca_colors = [[0u8; 4]; 12];
    for (i, c) in ca_colors.iter_mut().enumerate() {
        let cube = i / 6;
        let face = i % 6;
        *c = [
            (25 + cube * 110 + face * 18) as u8,
            (230 - cube * 95 - face * 20) as u8,
            (40 + face * 35 + cube * 15) as u8,
            255,
        ];
    }

    const RT_CUBE_W: u32 = 6;
    const RT_CUBE_H: u32 = 4;
    let rt_cube_pitch = aligned_pitch(RT_CUBE_W * 4);

    const RT_CA_W: u32 = 12;
    const RT_CA_H: u32 = 2;
    let rt_ca_pitch = aligned_pitch(RT_CA_W * 4);

    const RT_CMP_W: u32 = 12;
    const RT_CMP_H: u32 = 4;
    let rt_cmp_pitch = aligned_pitch(RT_CMP_W * 4);

    let id_cube_mip: u64 = 498_2001;
    let id_cubearr: u64 = 498_2002;
    let id_depth_cube: u64 = 498_2003;
    let id_depth_ca: u64 = 498_2004;
    let id_rt_cube: u64 = 498_2010;
    let id_rb_cube: u64 = 498_2011;
    let id_rt_ca: u64 = 498_2012;
    let id_rb_ca: u64 = 498_2013;
    let id_rt_cmp: u64 = 498_2014;
    let id_rb_cmp: u64 = 498_2015;

    let mut resources = vec![
        tex_spec(
            id_cube_mip,
            3,
            CUBE_M0,
            CUBE_M0,
            6,
            2,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        tex_spec(
            id_cubearr,
            3,
            CA_SZ,
            CA_SZ,
            12,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        tex_spec(
            id_depth_cube,
            3,
            DC_SZ,
            DC_SZ,
            6,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        tex_spec(
            id_depth_ca,
            3,
            DC_SZ,
            DC_SZ,
            12,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        tex_spec(
            id_rt_cube,
            3,
            RT_CUBE_W,
            RT_CUBE_H,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        buf_spec(
            id_rb_cube,
            u64::from(rt_cube_pitch * RT_CUBE_H),
            false,
            true,
        ),
        tex_spec(
            id_rt_ca,
            3,
            RT_CA_W,
            RT_CA_H,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        buf_spec(id_rb_ca, u64::from(rt_ca_pitch * RT_CA_H), false, true),
        tex_spec(
            id_rt_cmp,
            3,
            RT_CMP_W,
            RT_CMP_H,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        buf_spec(id_rb_cmp, u64::from(rt_cmp_pitch * RT_CMP_H), false, true),
    ];

    let mut owned_uploads: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut cmds = Vec::new();
    let mut next_up: u64 = 498_2100;

    // Upload TextureCube 6 faces x 2 mips.
    for face in 0..6u32 {
        let up0 = next_up;
        next_up += 1;
        let data0 = pack_rgba8_slice(mip0_colors[face as usize], CUBE_M0, CUBE_M0, cube_m0_pitch);
        resources.push(buf_spec(up0, data0.len() as u64, true, false));
        owned_uploads.push((up0, data0));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: up0,
            src_offset: 0,
            row_pitch: cube_m0_pitch,
            dst_tex_id: id_cube_mip,
            dst_mip: 0,
            dst_array_slice: face,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: CUBE_M0,
            height: CUBE_M0,
            depth: 1,
        });

        let up1 = next_up;
        next_up += 1;
        let data1 = pack_rgba8_slice(mip1_colors[face as usize], CUBE_M1, CUBE_M1, cube_m1_pitch);
        resources.push(buf_spec(up1, data1.len() as u64, true, false));
        owned_uploads.push((up1, data1));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: up1,
            src_offset: 0,
            row_pitch: cube_m1_pitch,
            dst_tex_id: id_cube_mip,
            dst_mip: 1,
            dst_array_slice: face,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: CUBE_M1,
            height: CUBE_M1,
            depth: 1,
        });
    }

    // Upload TextureCubeArray 12 faces (2 cubes).
    for layer in 0..12u32 {
        let up = next_up;
        next_up += 1;
        let data = pack_rgba8_slice(ca_colors[layer as usize], CA_SZ, CA_SZ, ca_pitch);
        resources.push(buf_spec(up, data.len() as u64, true, false));
        owned_uploads.push((up, data));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: up,
            src_offset: 0,
            row_pitch: ca_pitch,
            dst_tex_id: id_cubearr,
            dst_mip: 0,
            dst_array_slice: layer,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: CA_SZ,
            height: CA_SZ,
            depth: 1,
        });
    }

    // Upload Depth TextureCube (6 faces).
    for face in 0..6u32 {
        let up = next_up;
        next_up += 1;
        let d = (face + 1) as f32 / 10.0;
        let data = pack_f32_slice(d, DC_SZ, DC_SZ, dc_pitch);
        resources.push(buf_spec(up, data.len() as u64, true, false));
        owned_uploads.push((up, data));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: up,
            src_offset: 0,
            row_pitch: dc_pitch,
            dst_tex_id: id_depth_cube,
            dst_mip: 0,
            dst_array_slice: face,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: DC_SZ,
            height: DC_SZ,
            depth: 1,
        });
    }

    // Upload Depth TextureCubeArray (12 faces).
    for layer in 0..12u32 {
        let up = next_up;
        next_up += 1;
        let d = (layer + 1) as f32 / 16.0;
        let data = pack_f32_slice(d, DC_SZ, DC_SZ, dc_pitch);
        resources.push(buf_spec(up, data.len() as u64, true, false));
        owned_uploads.push((up, data));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: up,
            src_offset: 0,
            row_pitch: dc_pitch,
            dst_tex_id: id_depth_ca,
            dst_mip: 0,
            dst_array_slice: layer,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: DC_SZ,
            height: DC_SZ,
            depth: 1,
        });
    }

    // Pass 1: TextureCube (SampleLevel mip 0/1 + SampleGrad small/large)
    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt_cube,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rt_cube, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[
            0.0,
            0.0,
            RT_CUBE_W as f32,
            RT_CUBE_H as f32,
            0.0,
            1.0,
        ]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_CUBE_W as i32, RT_CUBE_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 498_201,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cube_t0.spirv_binding,
                    kind: cube_t0.kind,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_cube_mip,
                        most_detailed_mip: 0,
                        mip_levels: 2,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 6,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cube_s0.spirv_binding,
                    kind: cube_s0.kind,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_cube,
            dst_offset: 0,
            row_pitch: rt_cube_pitch,
            width: RT_CUBE_W,
            height: RT_CUBE_H,
            src_tex_id: id_rt_cube,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 2: TextureCubeArray color (SampleLevel + SampleGrad)
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt_ca,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rt_ca, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_CA_W as f32, RT_CA_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_CA_W as i32, RT_CA_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 498_202,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: ca_t0.spirv_binding,
                    kind: ca_t0.kind,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_cubearr,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 12,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ca_s0.spirv_binding,
                    kind: ca_s0.kind,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_ca,
            dst_offset: 0,
            row_pitch: rt_ca_pitch,
            width: RT_CA_W,
            height: RT_CA_H,
            src_tex_id: id_rt_ca,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 3: Depth TextureCube + TextureCubeArray SampleCmpLevelZero
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt_cmp,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rt_cmp, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[
            0.0,
            0.0,
            RT_CMP_W as f32,
            RT_CMP_H as f32,
            0.0,
            1.0,
        ]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_CMP_W as i32, RT_CMP_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 498_203,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cmp_t0.spirv_binding,
                    kind: cmp_t0.kind,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_depth_cube,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_D32_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 6,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cmp_t1.spirv_binding,
                    kind: cmp_t1.kind,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: id_depth_ca,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_D32_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 12,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cmp_s0.spirv_binding,
                    kind: cmp_s0.kind,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: cmp_point_clamp_sampler(D3D12_CMP_LESS_EQUAL),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cmp_s1.spirv_binding,
                    kind: cmp_s1.kind,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: cmp_point_clamp_sampler(D3D12_CMP_GREATER),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_cmp,
            dst_offset: 0,
            row_pitch: rt_cmp_pitch,
            width: RT_CMP_W,
            height: RT_CMP_H,
            src_tex_id: id_rt_cmp,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let gfx_psos = [
        make_gfx_pso(
            498_201,
            vs_spv.clone(),
            cube_ps_spv,
            cube_binds,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_gfx_pso(
            498_202,
            vs_spv.clone(),
            ca_ps_spv,
            ca_binds,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_gfx_pso(
            498_203,
            vs_spv,
            cmp_ps_spv,
            cmp_binds,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
    ];

    let uploads: Vec<(u64, &[u8])> = owned_uploads
        .iter()
        .map(|(id, v)| (*id, v.as_slice()))
        .collect();

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &[
                (id_rb_cube, (rt_cube_pitch * RT_CUBE_H) as usize),
                (id_rb_ca, (rt_ca_pitch * RT_CA_H) as usize),
                (id_rb_cmp, (rt_cmp_pitch * RT_CMP_H) as usize),
            ],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("cube_and_cubearray execute_batch");

    // Verify mipmapped TextureCube (SampleLevel + SampleGrad).
    let cube_rb = find_rb(&res.readback_buffers, id_rb_cube);
    for face in 0..6u32 {
        assert_eq!(
            read_rgba8(cube_rb, rt_cube_pitch, face, 0),
            mip0_colors[face as usize],
            "TextureCube SampleLevel mip0 face {face}"
        );
        assert_eq!(
            read_rgba8(cube_rb, rt_cube_pitch, face, 1),
            mip1_colors[face as usize],
            "TextureCube SampleLevel mip1 face {face}"
        );
        assert_eq!(
            read_rgba8(cube_rb, rt_cube_pitch, face, 2),
            mip0_colors[face as usize],
            "TextureCube SampleGrad small->mip0 face {face}"
        );
        assert_eq!(
            read_rgba8(cube_rb, rt_cube_pitch, face, 3),
            mip1_colors[face as usize],
            "TextureCube SampleGrad large->mip1 face {face}"
        );
    }

    // Verify TextureCubeArray (2 cubes x 6 faces, SampleLevel + SampleGrad).
    let ca_rb = find_rb(&res.readback_buffers, id_rb_ca);
    for layer in 0..12u32 {
        assert_eq!(
            read_rgba8(ca_rb, rt_ca_pitch, layer, 0),
            ca_colors[layer as usize],
            "TextureCubeArray SampleLevel layer {layer}"
        );
        assert_eq!(
            read_rgba8(ca_rb, rt_ca_pitch, layer, 1),
            ca_colors[layer as usize],
            "TextureCubeArray SampleGrad layer {layer}"
        );
    }

    // Verify Depth TextureCube + Depth TextureCubeArray SampleCmpLevelZero.
    // D3D12 comparison semantics: ref <op> texel.
    // row 0: LE with ref = d - 0.03 -> true (255)
    // row 1: LE with ref = d + 0.03 -> false (0)
    // row 2: GT with ref = d - 0.03 -> false (0)
    // row 3: GT with ref = d + 0.03 -> true (255)
    let cmp_rb = find_rb(&res.readback_buffers, id_rb_cmp);
    let expected_pass = [255u8, 0u8, 0u8, 255u8];
    for layer in 0..12u32 {
        for (row, &exp_v) in expected_pass.iter().enumerate() {
            let got = read_rgba8(cmp_rb, rt_cmp_pitch, layer, row as u32);
            assert_eq!(
                got,
                [exp_v, exp_v, 0, 255],
                "SampleCmpLevelZero mismatch layer={layer} row={row}: got={got:?} exp=[{exp_v}, {exp_v}, 0, 255]"
            );
        }
    }

    eprintln!(
        "[entry498] test 2 PASS: TextureCube(6x2mip + SampleGrad + cmp) + TextureCubeArray(12 faces + SampleGrad + cmp) exact"
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Packed HDR, SNORM, SINT, and UINT Render Target Format Round-Trip
//         R10G10B10A2_UNORM, R11G11B10_FLOAT, R16G16B16A16_SNORM,
//         R16G16B16A16_SINT, R32G32_UINT, R8G8_SNORM
// ============================================================================

#[test]
fn entry498_packed_hdr_snorm_sint_uint_format_roundtrip_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("format_roundtrip") else {
        return;
    };

    const W: u32 = 8;
    const H: u32 = 4;

    let (vs_spv, _) = compile_hlsl_opt("e498_fmt_vs.hlsl", FULLSCREEN_TRI_VS, "main", "vs_5_0", 0);

    // 1. R10G10B10A2_UNORM (DXGI 24)
    let r10_ps = r#"
float4 main(float4 pos : SV_Position) : SV_Target {
    int band = int(floor(pos.x)) / 2;
    if (band == 0) return float4(0.0, 1.0, 0.0, 1.0);
    if (band == 1) return float4(1.0, 0.0, 1.0, 0.0);
    if (band == 2) return float4(511.0 / 1023.0, 256.0 / 1023.0, 768.0 / 1023.0, 2.0 / 3.0);
    return float4(100.0 / 1023.0, 900.0 / 1023.0, 1023.0 / 1023.0, 1.0 / 3.0);
}
"#;
    // 2. R11G11B10_FLOAT (DXGI 26)
    let r11_ps = r#"
float4 main(float4 pos : SV_Position) : SV_Target {
    int band = int(floor(pos.x)) / 2;
    if (band == 0) return float4(0.0, 0.5, 1.0, 1.0);
    if (band == 1) return float4(2.0, 4.5, 8.0, 1.0);
    if (band == 2) return float4(16.0, 0.25, 128.0, 1.0);
    return float4(1.5, 3.25, 0.125, 1.0);
}
"#;
    // 3. R16G16B16A16_SNORM (DXGI 13)
    let sn16_ps = r#"
float4 main(float4 pos : SV_Position) : SV_Target {
    int band = int(floor(pos.x)) / 2;
    if (band == 0) return float4(-1.0, 0.0, 1.0, -0.5);
    if (band == 1) return float4(0.5, -1.0, 0.0, 1.0);
    if (band == 2) return float4(-0.25, 0.25, 0.75, -0.75);
    return float4(1.0, 1.0, -1.0, 0.0);
}
"#;
    // 4. R16G16B16A16_SINT (DXGI 14)
    let si16_ps = r#"
int4 main(float4 pos : SV_Position) : SV_Target {
    int band = int(floor(pos.x)) / 2;
    if (band == 0) return int4(-32768, -1234, 1234, 32767);
    if (band == 1) return int4(-1, 0, 1, -20000);
    if (band == 2) return int4(15000, -15000, 42, -42);
    return int4(32767, -32768, -999, 999);
}
"#;
    // 5. R32G32_UINT (DXGI 17)
    let u32g_ps = r#"
uint2 main(float4 pos : SV_Position) : SV_Target {
    int band = int(floor(pos.x)) / 2;
    if (band == 0) return uint2(0x12345678u, 0xDEADBEEFu);
    if (band == 1) return uint2(0xFFFFFFFFu, 0x00000001u);
    if (band == 2) return uint2(0x00000000u, 0x80000000u);
    return uint2(0xCAFEBABEu, 0x0F1E2D3Cu);
}
"#;
    // 6. R8G8_SNORM (DXGI 51)
    let sn8_ps = r#"
float4 main(float4 pos : SV_Position) : SV_Target {
    int band = int(floor(pos.x)) / 2;
    if (band == 0) return float4(-1.0, 1.0, 0.0, 1.0);
    if (band == 1) return float4(0.0, -1.0, 0.0, 1.0);
    if (band == 2) return float4(0.5, -0.5, 0.0, 1.0);
    return float4(1.0, 0.0, 0.0, 1.0);
}
"#;

    // Verification compute shader that samples/loads all 6 RTV textures into structured UAVs.
    let readback_cs = r#"
Texture2D<float4> tR10 : register(t0);
Texture2D<float4> tR11 : register(t1);
Texture2D<float4> tSn16 : register(t2);
Texture2D<int4> tSi16 : register(t3);
Texture2D<uint2> tU32g : register(t4);
Texture2D<float2> tSn8 : register(t5);

RWStructuredBuffer<float4> oFloat : register(u0); // 4 bands * 4 float formats = 16 float4
RWStructuredBuffer<int4> oSint : register(u1);    // 4 bands
RWStructuredBuffer<uint2> oUint : register(u2);   // 4 bands

[numthreads(4, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint b = dtid.x;
    int3 coord = int3(int(b * 2u + 1u), 1, 0);
    oFloat[b]      = tR10.Load(coord);
    oFloat[4 + b]  = tR11.Load(coord);
    oFloat[8 + b]  = tSn16.Load(coord);
    float2 rg8     = tSn8.Load(coord);
    oFloat[12 + b] = float4(rg8.x, rg8.y, 0.0, 0.0);
    oSint[b]       = tSi16.Load(coord);
    oUint[b]       = tU32g.Load(coord);
}
"#;

    let (r10_spv, r10_b) = compile_hlsl_opt("e498_r10.hlsl", r10_ps, "main", "ps_5_0", 0);
    let (r11_spv, r11_b) = compile_hlsl_opt("e498_r11.hlsl", r11_ps, "main", "ps_5_0", 0);
    let (sn16_spv, sn16_b) = compile_hlsl_opt("e498_sn16.hlsl", sn16_ps, "main", "ps_5_0", 0);
    let (si16_spv, si16_b) = compile_hlsl_opt("e498_si16.hlsl", si16_ps, "main", "ps_5_0", 0);
    let (u32g_spv, u32g_b) = compile_hlsl_opt("e498_u32g.hlsl", u32g_ps, "main", "ps_5_0", 0);
    let (sn8_spv, sn8_b) = compile_hlsl_opt("e498_sn8.hlsl", sn8_ps, "main", "ps_5_0", 0);
    let (cs_spv, cs_b) =
        compile_hlsl_opt("e498_fmt_rb_cs.hlsl", readback_cs, "CSMain", "cs_5_0", 0);

    let pitch4 = aligned_pitch(W * 4);
    let pitch8 = aligned_pitch(W * 8);
    let pitch2 = aligned_pitch(W * 2);

    let id_rt_r10: u64 = 498_3001;
    let id_rt_r11: u64 = 498_3002;
    let id_rt_sn16: u64 = 498_3003;
    let id_rt_si16: u64 = 498_3004;
    let id_rt_u32g: u64 = 498_3005;
    let id_rt_sn8: u64 = 498_3006;

    let id_rb_r10: u64 = 498_3011;
    let id_rb_r11: u64 = 498_3012;
    let id_rb_sn16: u64 = 498_3013;
    let id_rb_si16: u64 = 498_3014;
    let id_rb_u32g: u64 = 498_3015;
    let id_rb_sn8: u64 = 498_3016;

    let id_o_float: u64 = 498_3020;
    let id_o_sint: u64 = 498_3021;
    let id_o_uint: u64 = 498_3022;

    let resources = [
        tex_spec(
            id_rt_r10,
            3,
            W,
            H,
            1,
            1,
            DXGI_FORMAT_R10G10B10A2_UNORM,
            false,
            true,
        ),
        tex_spec(
            id_rt_r11,
            3,
            W,
            H,
            1,
            1,
            DXGI_FORMAT_R11G11B10_FLOAT,
            false,
            true,
        ),
        tex_spec(
            id_rt_sn16,
            3,
            W,
            H,
            1,
            1,
            DXGI_FORMAT_R16G16B16A16_SNORM,
            false,
            true,
        ),
        tex_spec(
            id_rt_si16,
            3,
            W,
            H,
            1,
            1,
            DXGI_FORMAT_R16G16B16A16_SINT,
            false,
            true,
        ),
        tex_spec(
            id_rt_u32g,
            3,
            W,
            H,
            1,
            1,
            DXGI_FORMAT_R32G32_UINT,
            false,
            true,
        ),
        tex_spec(
            id_rt_sn8,
            3,
            W,
            H,
            1,
            1,
            DXGI_FORMAT_R8G8_SNORM,
            false,
            true,
        ),
        buf_spec(id_rb_r10, u64::from(pitch4 * H), false, true),
        buf_spec(id_rb_r11, u64::from(pitch4 * H), false, true),
        buf_spec(id_rb_sn16, u64::from(pitch8 * H), false, true),
        buf_spec(id_rb_si16, u64::from(pitch8 * H), false, true),
        buf_spec(id_rb_u32g, u64::from(pitch8 * H), false, true),
        buf_spec(id_rb_sn8, u64::from(pitch2 * H), false, true),
        buf_spec(id_o_float, 16 * 16, false, true),
        buf_spec(id_o_sint, 4 * 16, false, true),
        buf_spec(id_o_uint, 4 * 8, false, true),
    ];

    let gfx_psos = [
        make_gfx_pso(
            498_301,
            vs_spv.clone(),
            r10_spv,
            r10_b,
            DXGI_FORMAT_R10G10B10A2_UNORM,
        ),
        make_gfx_pso(
            498_302,
            vs_spv.clone(),
            r11_spv,
            r11_b,
            DXGI_FORMAT_R11G11B10_FLOAT,
        ),
        make_gfx_pso(
            498_303,
            vs_spv.clone(),
            sn16_spv,
            sn16_b,
            DXGI_FORMAT_R16G16B16A16_SNORM,
        ),
        make_gfx_pso(
            498_304,
            vs_spv.clone(),
            si16_spv,
            si16_b,
            DXGI_FORMAT_R16G16B16A16_SINT,
        ),
        make_gfx_pso(
            498_305,
            vs_spv.clone(),
            u32g_spv,
            u32g_b,
            DXGI_FORMAT_R32G32_UINT,
        ),
        make_gfx_pso(498_306, vs_spv, sn8_spv, sn8_b, DXGI_FORMAT_R8G8_SNORM),
    ];

    let t0 = find_binding(&cs_b, 1, 0);
    let t1 = find_binding(&cs_b, 1, 1);
    let t2 = find_binding(&cs_b, 1, 2);
    let t3 = find_binding(&cs_b, 1, 3);
    let t4 = find_binding(&cs_b, 1, 4);
    let t5 = find_binding(&cs_b, 1, 5);
    let u0 = find_binding(&cs_b, 4, 0);
    let u1 = find_binding(&cs_b, 4, 1);
    let u2 = find_binding(&cs_b, 4, 2);

    let cmp_psos = [D3d12ExecComputePsoSpec {
        id: 498_310,
        cs_spirv: cs_spv,
        bindings: cs_b,
    }];

    let rt_entries: [(u64, u64, u64, u32, u32); 6] = [
        (
            id_rt_r10,
            id_rb_r10,
            498_301,
            pitch4,
            DXGI_FORMAT_R10G10B10A2_UNORM,
        ),
        (
            id_rt_r11,
            id_rb_r11,
            498_302,
            pitch4,
            DXGI_FORMAT_R11G11B10_FLOAT,
        ),
        (
            id_rt_sn16,
            id_rb_sn16,
            498_303,
            pitch8,
            DXGI_FORMAT_R16G16B16A16_SNORM,
        ),
        (
            id_rt_si16,
            id_rb_si16,
            498_304,
            pitch8,
            DXGI_FORMAT_R16G16B16A16_SINT,
        ),
        (
            id_rt_u32g,
            id_rb_u32g,
            498_305,
            pitch8,
            DXGI_FORMAT_R32G32_UINT,
        ),
        (
            id_rt_sn8,
            id_rb_sn8,
            498_306,
            pitch2,
            DXGI_FORMAT_R8G8_SNORM,
        ),
    ];

    let mut cmds = Vec::new();
    for &(rt_id, rb_id, pso_id, pitch, _fmt) in &rt_entries {
        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: rt_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: rt_id,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    let make_srv_slot =
        |spec: D3d12ExecShaderBindingSpec, res_id: u64, fmt: u32| D3d12ExecBoundSlot {
            spirv_binding: spec.spirv_binding,
            kind: spec.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: res_id,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: fmt,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: 1,
            },
        };

    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 498_310,
        bindings: vec![
            make_srv_slot(t0, id_rt_r10, DXGI_FORMAT_R10G10B10A2_UNORM),
            make_srv_slot(t1, id_rt_r11, DXGI_FORMAT_R11G11B10_FLOAT),
            make_srv_slot(t2, id_rt_sn16, DXGI_FORMAT_R16G16B16A16_SNORM),
            make_srv_slot(t3, id_rt_si16, DXGI_FORMAT_R16G16B16A16_SINT),
            make_srv_slot(t4, id_rt_u32g, DXGI_FORMAT_R32G32_UINT),
            make_srv_slot(t5, id_rt_sn8, DXGI_FORMAT_R8G8_SNORM),
            D3d12ExecBoundSlot {
                spirv_binding: u0.spirv_binding,
                kind: u0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: id_o_float,
                    offset: 0,
                    size: 16 * 16,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: u1.spirv_binding,
                kind: u1.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: id_o_sint,
                    offset: 0,
                    size: 4 * 16,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: u2.spirv_binding,
                kind: u2.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: id_o_uint,
                    offset: 0,
                    size: 4 * 8,
                },
            },
        ],
        x: 1,
        y: 1,
        z: 1,
    });

    let res = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (id_rb_r10, (pitch4 * H) as usize),
                (id_rb_r11, (pitch4 * H) as usize),
                (id_rb_sn16, (pitch8 * H) as usize),
                (id_rb_si16, (pitch8 * H) as usize),
                (id_rb_u32g, (pitch8 * H) as usize),
                (id_rb_sn8, (pitch2 * H) as usize),
                (id_o_float, 16 * 16),
                (id_o_sint, 4 * 16),
                (id_o_uint, 4 * 8),
            ],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("format_roundtrip execute_batch");

    let o_float = find_rb(&res.readback_buffers, id_o_float);
    let o_sint = find_rb(&res.readback_buffers, id_o_sint);
    let o_uint = find_rb(&res.readback_buffers, id_o_uint);

    // 1. Verify R10G10B10A2_UNORM raw packed + shader Load.
    let exp_r10: [[u32; 4]; 4] = [
        [0, 1023, 0, 3],
        [1023, 0, 1023, 0],
        [511, 256, 768, 2],
        [100, 900, 1023, 1],
    ];
    let rb_r10 = find_rb(&res.readback_buffers, id_rb_r10);
    for (b, exp_px) in exp_r10.iter().enumerate() {
        let px = read_u32_le(rb_r10, (pitch4 as usize) + (b * 2) * 4);
        let got = [
            px & 0x3FF,
            (px >> 10) & 0x3FF,
            (px >> 20) & 0x3FF,
            (px >> 30) & 0x3,
        ];
        for (c, (&gv, &ev_raw)) in got.iter().zip(exp_px.iter()).enumerate() {
            assert!(
                gv.abs_diff(ev_raw) <= 1,
                "R10G10B10A2_UNORM raw band={b} ch={c}: got={gv} exp={ev_raw}"
            );
        }
        let s_off = b * 16;
        let denom = [1023.0f32, 1023.0, 1023.0, 3.0];
        for (c, (&ev_raw, &den)) in exp_px.iter().zip(denom.iter()).enumerate() {
            let sv = read_f32_le(o_float, s_off + c * 4);
            let ev = (ev_raw as f32) / den;
            assert!(
                (sv - ev).abs() <= (1.5 / den),
                "R10G10B10A2_UNORM Load band={b} ch={c}: got={sv} exp={ev}"
            );
        }
    }

    // 2. Verify R11G11B10_FLOAT raw packed + shader Load (exact representable values).
    let exp_r11: [[f32; 3]; 4] = [
        [0.0, 0.5, 1.0],
        [2.0, 4.5, 8.0],
        [16.0, 0.25, 128.0],
        [1.5, 3.25, 0.125],
    ];
    let rb_r11 = find_rb(&res.readback_buffers, id_rb_r11);
    for (b, exp_px) in exp_r11.iter().enumerate() {
        let px = read_u32_le(rb_r11, (pitch4 as usize) + (b * 2) * 4);
        let got = decode_r11g11b10_float(px);
        assert_eq!(
            got, *exp_px,
            "R11G11B10_FLOAT raw band={b}: got={got:?} exp={exp_px:?} (raw=0x{px:08x})"
        );
        let s_off = (4 + b) * 16;
        for (c, &ev) in exp_px.iter().enumerate() {
            let sv = read_f32_le(o_float, s_off + c * 4);
            assert_eq!(
                sv.to_bits(),
                ev.to_bits(),
                "R11G11B10_FLOAT Load band={b} ch={c}: got={sv} exp={ev}"
            );
        }
    }

    // 3. Verify R16G16B16A16_SNORM raw i16x4 + shader Load.
    let exp_sn16: [[f32; 4]; 4] = [
        [-1.0, 0.0, 1.0, -0.5],
        [0.5, -1.0, 0.0, 1.0],
        [-0.25, 0.25, 0.75, -0.75],
        [1.0, 1.0, -1.0, 0.0],
    ];
    let rb_sn16 = find_rb(&res.readback_buffers, id_rb_sn16);
    for (b, exp_px) in exp_sn16.iter().enumerate() {
        let off = (pitch8 as usize) + (b * 2) * 8;
        let s_off = (8 + b) * 16;
        for (c, &ev) in exp_px.iter().enumerate() {
            let gi = read_i16_le(rb_sn16, off + c * 2);
            let ei = (ev * 32767.0).round() as i16;
            assert!(
                (i32::from(gi) - i32::from(ei)).abs() <= 1,
                "R16G16B16A16_SNORM raw band={b} ch={c}: got={gi} exp={ei}"
            );
            let sv = read_f32_le(o_float, s_off + c * 4);
            assert!(
                (sv - ev).abs() <= 1e-4,
                "R16G16B16A16_SNORM Load band={b} ch={c}: got={sv} exp={ev}"
            );
        }
    }

    // 4. Verify R16G16B16A16_SINT exact raw i16x4 + shader Load<int4>.
    let exp_si16: [[i16; 4]; 4] = [
        [-32768, -1234, 1234, 32767],
        [-1, 0, 1, -20000],
        [15000, -15000, 42, -42],
        [32767, -32768, -999, 999],
    ];
    let rb_si16 = find_rb(&res.readback_buffers, id_rb_si16);
    for (b, exp_px) in exp_si16.iter().enumerate() {
        let off = (pitch8 as usize) + (b * 2) * 8;
        let s_off = b * 16;
        for (c, &ev) in exp_px.iter().enumerate() {
            let gi = read_i16_le(rb_si16, off + c * 2);
            assert_eq!(
                gi, ev,
                "R16G16B16A16_SINT raw band={b} ch={c}: got={gi} exp={ev}"
            );
            let si = read_i32_le(o_sint, s_off + c * 4);
            assert_eq!(
                si,
                i32::from(ev),
                "R16G16B16A16_SINT Load band={b} ch={c}: got={si} exp={ev}"
            );
        }
    }

    // 5. Verify R32G32_UINT exact raw u32x2 + shader Load<uint2>.
    let exp_u32g: [[u32; 2]; 4] = [
        [0x1234_5678, 0xDEAD_BEEF],
        [0xFFFF_FFFF, 0x0000_0001],
        [0x0000_0000, 0x8000_0000],
        [0xCAFE_BABE, 0x0F1E_2D3C],
    ];
    let rb_u32g = find_rb(&res.readback_buffers, id_rb_u32g);
    for (b, exp_px) in exp_u32g.iter().enumerate() {
        let off = (pitch8 as usize) + (b * 2) * 8;
        let s_off = b * 8;
        for (c, &ev) in exp_px.iter().enumerate() {
            let gu = read_u32_le(rb_u32g, off + c * 4);
            assert_eq!(
                gu, ev,
                "R32G32_UINT raw band={b} ch={c}: got=0x{gu:08x} exp=0x{ev:08x}"
            );
            let su = read_u32_le(o_uint, s_off + c * 4);
            assert_eq!(
                su, ev,
                "R32G32_UINT Load band={b} ch={c}: got=0x{su:08x} exp=0x{ev:08x}"
            );
        }
    }

    // 6. Verify R8G8_SNORM raw i8x2 + shader Load.
    let exp_sn8: [[f32; 2]; 4] = [[-1.0, 1.0], [0.0, -1.0], [0.5, -0.5], [1.0, 0.0]];
    let rb_sn8 = find_rb(&res.readback_buffers, id_rb_sn8);
    for (b, exp_px) in exp_sn8.iter().enumerate() {
        let off = (pitch2 as usize) + (b * 2) * 2;
        let s_off = (12 + b) * 16;
        for (c, &ev) in exp_px.iter().enumerate() {
            let gi = rb_sn8[off + c] as i8;
            let ei = (ev * 127.0).round() as i8;
            assert!(
                (i32::from(gi) - i32::from(ei)).abs() <= 1,
                "R8G8_SNORM raw band={b} ch={c}: got={gi} exp={ei}"
            );
            let sv = read_f32_le(o_float, s_off + c * 4);
            assert!(
                (sv - ev).abs() <= 0.01,
                "R8G8_SNORM Load band={b} ch={c}: got={sv} exp={ev}"
            );
        }
    }

    // Confirm raw R16 value read helper compiles cleanly when unused warning check runs.
    let _ = read_u16_le(rb_sn16, 0);

    eprintln!(
        "[entry498] test 3 PASS: all 6 RTV formats (R10G10B10A2_UNORM, R11G11B10_FLOAT, R16G16B16A16_SNORM, R16G16B16A16_SINT, R32G32_UINT, R8G8_SNORM) round-tripped exact"
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: ExecuteBundle with 64 draws, 256-byte-aligned dynamic CBV ring
//         offsets, and 16-DWORD inline root constants (zero offset clobbering)
// ============================================================================

#[test]
fn entry498_bundle_64draw_cbv_ring_and_root_constants_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("bundle_64draw_cbv_ring") else {
        return;
    };

    let vs_src = r#"
cbuffer TileCb : register(b0) {
    uint4 meta;      // x=tile_idx, y=tile_x, z=tile_y, w=guard
    uint4 color_cb;  // x=r, y=g, z=b, w=a
};

cbuffer RootConsts : register(b1) {
    uint4 rc0;
    uint4 rc1;
    uint4 rc2;
    uint4 rc3;
};

struct VsOut {
    float4 pos : SV_Position;
    nointerpolation uint tile_idx : TEXCOORD0;
};

VsOut main(uint vid : SV_VertexID) {
    uint tx = meta.y;
    uint ty = meta.z;
    // Two triangles covering 1/8 x 1/8 NDC tile (row-major 8x8 grid over 64x64 RTV).
    float2 corner = float2(0.0, 0.0);
    if (vid == 0u)      corner = float2(0.0, 0.0);
    else if (vid == 1u) corner = float2(1.0, 0.0);
    else if (vid == 2u) corner = float2(0.0, 1.0);
    else if (vid == 3u) corner = float2(0.0, 1.0);
    else if (vid == 4u) corner = float2(1.0, 0.0);
    else                corner = float2(1.0, 1.0);

    float px = ((float(tx) + corner.x) / 8.0) * 2.0 - 1.0;
    float py = 1.0 - ((float(ty) + corner.y) / 8.0) * 2.0;

    VsOut o;
    // If CBV index and root constant index disagree, move triangle off-screen.
    bool ok = (meta.x == rc0.x) && (meta.w == (meta.x * 2654435761u ^ 0xA5A55A5Au));
    o.pos = ok ? float4(px, py, 0.5, 1.0) : float4(-2.0, -2.0, 0.5, 1.0);
    o.tile_idx = meta.x;
    return o;
}
"#;

    let ps_src = r#"
cbuffer TileCb : register(b0) {
    uint4 meta;
    uint4 color_cb;
};

cbuffer RootConsts : register(b1) {
    uint4 rc0;
    uint4 rc1;
    uint4 rc2;
    uint4 rc3;
};

struct PsIn {
    float4 pos : SV_Position;
    nointerpolation uint tile_idx : TEXCOORD0;
};

float4 main(PsIn input) : SV_Target {
    uint i = input.tile_idx;
    bool all_ok = (i == meta.x) && (i == rc0.x);
    // Validate every single one of the 16 DWORDs in RootConsts against deterministic pattern.
    all_ok = all_ok && (rc0.x == i);
    all_ok = all_ok && (rc0.y == (i * 3u + 11u));
    all_ok = all_ok && (rc0.z == (i * 5u + 23u));
    all_ok = all_ok && (rc0.w == (i * 7u + 37u));
    all_ok = all_ok && (rc1.x == (i * 11u + 41u));
    all_ok = all_ok && (rc1.y == (i * 13u + 53u));
    all_ok = all_ok && (rc1.z == (i * 17u + 67u));
    all_ok = all_ok && (rc1.w == (i * 19u + 79u));
    all_ok = all_ok && (rc2.x == (i * 23u + 83u));
    all_ok = all_ok && (rc2.y == (i * 29u + 97u));
    all_ok = all_ok && (rc2.z == (i * 31u + 101u));
    all_ok = all_ok && (rc2.w == (i * 37u + 107u));
    all_ok = all_ok && (rc3.x == (i * 41u + 113u));
    all_ok = all_ok && (rc3.y == (i * 43u + 127u));
    all_ok = all_ok && (rc3.z == (i * 47u + 131u));
    all_ok = all_ok && (rc3.w == (i ^ 0x5A3C96E1u));

    if (!all_ok) {
        return float4(1.0, 0.0, 1.0, 1.0); // magenta error sentinel
    }

    uint r = color_cb.x;
    uint g = color_cb.y;
    uint b = rc1.y & 0xFFu;
    uint a = 255u;
    return float4(float(r) / 255.0, float(g) / 255.0, float(b) / 255.0, float(a) / 255.0);
}
"#;

    let (vs_spv, vs_binds) = compile_hlsl_opt("e498_bundle_vs.hlsl", vs_src, "main", "vs_5_0", 0);
    let (ps_spv, ps_binds) = compile_hlsl_opt(
        "e498_bundle_ps.hlsl",
        ps_src,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let vs_b0 = find_binding(&vs_binds, 0, 0);
    let vs_b1 = find_binding(&vs_binds, 0, 1);
    let ps_b0 = find_binding(&ps_binds, 0, 0);
    let ps_b1 = find_binding(&ps_binds, 0, 1);
    let merged_binds = merge_bindings(&[&vs_binds, &ps_binds]);

    const RT_W: u32 = 64;
    const RT_H: u32 = 64;
    let rt_pitch = aligned_pitch(RT_W * 4);

    const NUM_TILES: usize = 64;
    const CB_STRIDE: usize = 256;
    const RING_BYTES: usize = NUM_TILES * CB_STRIDE;

    let mut ring_data = vec![0u8; RING_BYTES];
    let mut expected_colors = [[0u8; 4]; NUM_TILES];
    let mut bundle_cmds = Vec::with_capacity(NUM_TILES);

    let id_cb_ring: u64 = 498_4001;
    let id_rt: u64 = 498_4002;
    let id_rb: u64 = 498_4003;

    let root_words_for = |i: u32| -> [u32; 16] {
        [
            i,
            i * 3 + 11,
            i * 5 + 23,
            i * 7 + 37,
            i * 11 + 41,
            i * 13 + 53,
            i * 17 + 67,
            i * 19 + 79,
            i * 23 + 83,
            i * 29 + 97,
            i * 31 + 101,
            i * 37 + 107,
            i * 41 + 113,
            i * 43 + 127,
            i * 47 + 131,
            i ^ 0x5A3C_96E1,
        ]
    };

    for (i, exp_col) in expected_colors.iter_mut().enumerate() {
        let iu = i as u32;
        let tx = iu % 8;
        let ty = iu / 8;
        let guard = iu.wrapping_mul(2_654_435_761) ^ 0xA5A5_5A5A;
        let r = (10 + iu * 3) & 0xFF;
        let g = (250 - iu * 3) & 0xFF;
        let words = root_words_for(iu);
        let b = words[5] & 0xFF;
        *exp_col = [r as u8, g as u8, b as u8, 255];

        let base = i * CB_STRIDE;
        let cb_words: [u32; 8] = [iu, tx, ty, guard, r, g, b, 255];
        for (wi, &w) in cb_words.iter().enumerate() {
            ring_data[base + wi * 4..base + wi * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }

        let offset = base as u64;
        bundle_cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 498_401,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: vs_b0.spirv_binding,
                    kind: vs_b0.kind,
                    stages: SHADER_STAGE_VERTEX_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: id_cb_ring,
                        offset,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: vs_b1.spirv_binding,
                    kind: vs_b1.kind,
                    stages: SHADER_STAGE_VERTEX_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: words.to_vec(),
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ps_b0.spirv_binding,
                    kind: ps_b0.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: id_cb_ring,
                        offset,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ps_b1.spirv_binding,
                    kind: ps_b1.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: words.to_vec(),
                    },
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    let resources = [
        buf_spec(id_cb_ring, RING_BYTES as u64, true, false),
        tex_spec(
            id_rt,
            3,
            RT_W,
            RT_H,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        buf_spec(id_rb, u64::from(rt_pitch * RT_H), false, true),
    ];

    let gfx_psos = [make_gfx_pso(
        498_401,
        vs_spv,
        ps_spv,
        merged_binds,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];

    let cmds = [
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rt, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::ExecuteBundle(bundle_cmds),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: id_rt,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(id_cb_ring, ring_data.as_slice())],
            &[(id_rb, (rt_pitch * RT_H) as usize)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("bundle_64draw_cbv_ring execute_batch");

    let rb = find_rb(&res.readback_buffers, id_rb);
    for (i, &exp) in expected_colors.iter().enumerate() {
        let tx = (i as u32) % 8;
        let ty = (i as u32) / 8;
        for py in (ty * 8)..(ty * 8 + 8) {
            for px in (tx * 8)..(tx * 8 + 8) {
                let got = read_rgba8(rb, rt_pitch, px, py);
                assert_eq!(
                    got, exp,
                    "bundle tile {i} ({tx},{ty}) px ({px},{py}): got={got:?} exp={exp:?}"
                );
            }
        }
    }

    // Double check all 64 expected tile colors are strictly unique.
    let mut unique = std::collections::BTreeSet::new();
    for c in &expected_colors {
        unique.insert(*c);
    }
    assert_eq!(unique.len(), NUM_TILES, "expected 64 distinct tile colors");

    eprintln!(
        "[entry498] test 4 PASS: ExecuteBundle 64 draws x (256B CBV ring offset + 16-DWORD root constants) = 4096/4096 px exact"
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
