//! Entry #428: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for:
//! 1. SM 6.6 8-bit pack/unpack (`unpack_s8s32`, `unpack_u8u32`, `unpack_s8s16`, `unpack_u8u16`,
//!    `pack_s8`, `pack_u8`, `pack_clamp_s8`, `pack_clamp_u8`) and bit-op intrinsics
//!    (`firstbithigh`, `firstbitlow`, `countbits`, `reversebits`) across `cs_6_6`, `ps_6_6`,
//!    `ms_6_5`, `as_6_5 -> ms_6_5`, and DXR `lib_6_5` on edge values
//!    `(-200, -128, -1, 0, 127, 255, 300, 0x80000000)`.
//! 2. Dynamic `ConstantBuffer<T>` and `cbuffer` struct array indexing (`Light lights[8]`, 16-byte
//!    HLSL packing, matrices, `packoffset`) plus passing `ConstantBuffer<T>` to chained helper
//!    functions across `cs_6_5`, `vs_6_5 -> ps_6_5`, `ms_6_5`, and DXR `lib_6_5`.
//! 3. Binary LLVM bitcode DXIL `gs_6_5` (instanced geometry expansion) and `hs_6_5` + `ds_6_5`
//!    (triangle tessellation with patch-constant control-point load) compiled through
//!    `al_shader::dxil::compile_dxil_to_spirv` + `optimize_spirv_with_stats` and executed live.
//! 4. Exact `PIPELINE_STATISTICS` invocation counts (`IAVertices`, `IAPrimitives`,
//!    `VSInvocations`, `PSInvocations`, `CSInvocations`), monotonic `TIMESTAMP` calibration, and
//!    GPU-driven `SetPredication` (skip when `== 0`, execute when `!= 0`, and inverted mode) on
//!    both `DrawInstanced` and `Dispatch`.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, ticks_to_ms, ticks_to_ns, timestamp_delta_ticks, valid_timestamp_mask,
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec,
    D3d12ExecRtShaderStage, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    SbtAlignment, SbtRecord, D3D12_PIPELINE_STATISTICS_STRIDE_BYTES,
    D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
    D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_TIMESTAMP, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    build_dxbc_container, compile_dxil_to_spirv, compile_hlsl_to_spirv, shift_spirv_bindings,
    validate_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter, DxbcBindingKind, DxbcProgramStage,
    DxbcSpirvBinding, HlslCompileOptions, ShaderStage, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TOPOLOGY_3_CONTROL_POINT_PATCHLIST: u32 = 35;

const D3D12_PREDICATION_OP_EQUAL_ZERO: u32 = 0;
const D3D12_PREDICATION_OP_NOT_EQUAL_ZERO: u32 = 1;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_TASK_EXT: u32 = 0x40;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

const AS_BINDING_OFFSET: u32 = 300;

const FULLSCREEN_TRI_VS: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    return float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
"#;

const SOLID_COLOR_PS: &str = r#"
cbuffer ColorCB : register(b0) {
    float4 gColor;
};
float4 main() : SV_Target0 {
    return gColor;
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
    let dir = std::env::temp_dir().join(format!("al_entry428_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_mesh: bool,
    supports_task: bool,
    supports_gs: bool,
    supports_tess: bool,
    supports_cond: bool,
    supports_pipeline_stats: bool,
}

impl Drop for TestEnv {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.cache_dir);
    }
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry428 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_task = vk_dev.supports_task_shader();
    let supports_gs = vk_dev.supports_geometry_shader();
    let supports_tess = vk_dev.supports_tessellation_shader();
    let supports_cond = vk_dev.supports_conditional_rendering();
    let supports_pipeline_stats = vk_dev.supports_pipeline_statistics_query();
    eprintln!(
        "[entry428] {label}: adapter=`{}` vendor=0x{:04x} mesh={} task={} gs={} tess={} cond={} stats={} rt_pipe={}",
        info.device_name,
        info.vendor_id,
        supports_mesh,
        supports_task,
        supports_gs,
        supports_tess,
        supports_cond,
        supports_pipeline_stats,
        info.capabilities.ray_tracing_pipeline,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_mesh,
        supports_task,
        supports_gs,
        supports_tess,
        supports_cond,
        supports_pipeline_stats,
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

fn to_exec_bindings(bindings: &[DxbcSpirvBinding], offset: u32) -> Vec<D3d12ExecShaderBindingSpec> {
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
        for b in *list {
            if !out.iter().any(|existing: &D3d12ExecShaderBindingSpec| {
                existing.spirv_binding == b.spirv_binding
            }) {
                out.push(*b);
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
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
}

fn compile_hlsl_stage(
    label: &str,
    source: &str,
    entry: &str,
    target: &str,
    expected_stage: ShaderStage,
    binding_offset: u32,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| {
        panic!("{label}: compile_hlsl_to_spirv failed for {entry} ({target}): {e}")
    });
    assert_eq!(
        compiled.stage, expected_stage,
        "{label}: unexpected stage for {entry} ({target})"
    );
    validate_spirv(&compiled.spirv.words).unwrap_or_else(|e| {
        panic!("{label}: pre-opt validate_spirv failed for {entry} ({target}): {e:?}")
    });
    let (mut words, _) = optimize_spirv_with_stats(compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: spv_opt failed for {entry} ({target}): {e:?}"));
    if binding_offset != 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words).unwrap_or_else(|e| {
        panic!("{label}: post-opt validate_spirv failed for {entry} ({target}): {e:?}")
    });
    let bindings = to_exec_bindings(&compiled.bindings, binding_offset);
    (words, bindings)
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

fn tex2d_rtv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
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

fn default_gfx_pso(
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

fn default_mesh_pso(
    id: u64,
    as_spirv: Option<Vec<u32>>,
    ms_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut pso = default_gfx_pso(id, Vec::new(), ps_spirv, bindings, rtv_format);
    pso.as_spirv = as_spirv;
    pso.ms_spirv = Some(ms_spirv);
    pso
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn read_u32_vec(bytes: &[u8], count: usize) -> Vec<u32> {
    assert!(
        bytes.len() >= count * 4,
        "short readback {} < {}",
        bytes.len(),
        count * 4
    );
    (0..count)
        .map(|i| {
            u32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ])
        })
        .collect()
}

fn read_u64_vec(bytes: &[u8], count: usize) -> Vec<u64> {
    assert!(
        bytes.len() >= count * 8,
        "short readback {} < {}",
        bytes.len(),
        count * 8
    );
    (0..count)
        .map(|i| {
            let mut arr = [0u8; 8];
            arr.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
            u64::from_le_bytes(arr)
        })
        .collect()
}

fn read_rgba8(bytes: &[u8], pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_u32_at_px(bytes: &[u8], pitch: usize, x: usize, y: usize) -> [u32; 4] {
    let off = y * pitch + x * 16;
    [
        u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn u32s_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn ref_unpack_s8s32(x: u32) -> [u32; 4] {
    [
        (x as i8) as i32 as u32,
        ((x >> 8) as i8) as i32 as u32,
        ((x >> 16) as i8) as i32 as u32,
        ((x >> 24) as i8) as i32 as u32,
    ]
}

fn ref_unpack_u8u32(x: u32) -> [u32; 4] {
    [
        x & 0xFF,
        (x >> 8) & 0xFF,
        (x >> 16) & 0xFF,
        (x >> 24) & 0xFF,
    ]
}

fn ref_pack_s8(v: [i32; 4]) -> u32 {
    ((v[0] as u32) & 0xFF)
        | (((v[1] as u32) & 0xFF) << 8)
        | (((v[2] as u32) & 0xFF) << 16)
        | (((v[3] as u32) & 0xFF) << 24)
}

fn ref_pack_clamp_s8(v: [i32; 4]) -> u32 {
    let c = [
        v[0].clamp(-128, 127),
        v[1].clamp(-128, 127),
        v[2].clamp(-128, 127),
        v[3].clamp(-128, 127),
    ];
    ref_pack_s8(c)
}

fn ref_pack_clamp_u8(v: [i32; 4]) -> u32 {
    let c = [
        v[0].clamp(0, 255),
        v[1].clamp(0, 255),
        v[2].clamp(0, 255),
        v[3].clamp(0, 255),
    ];
    ref_pack_s8(c)
}

fn ref_firstbitlow(x: u32) -> u32 {
    if x == 0 {
        u32::MAX
    } else {
        x.trailing_zeros()
    }
}

fn ref_firstbithigh_u32(x: u32) -> u32 {
    if x == 0 {
        u32::MAX
    } else {
        31 - x.leading_zeros()
    }
}

fn ref_firstbithigh_i32(x: i32) -> u32 {
    if x == 0 || x == -1 {
        u32::MAX
    } else if x > 0 {
        31 - (x as u32).leading_zeros()
    } else {
        31 - (!(x as u32)).leading_zeros()
    }
}

// Each edge index i in 0..8 produces 5 uint4 records (80 bytes per case, 640 bytes total):
// row 0: unpack_s8s32(packed_i)
// row 1: unpack_u8u32(packed_i)
// row 2: unpack_s8s16(packed_i) ^ unpack_u8u16(packed_i) -> packed via pack_s8, pack_u8, pack_clamp_s8, pack_clamp_u8
// row 3: (firstbithigh(u), firstbitlow(u), countbits(u), reversebits(u))
// row 4: (firstbithigh(s), firstbitlow(s), pack_s8(unpack_s8s16), pack_u8(unpack_u8u16))
fn compute_pack_bitops_ref(edge_i: [i32; 8], edge_u: [u32; 8], packed: [u32; 8]) -> Vec<[u32; 4]> {
    let mut out = Vec::with_capacity(8 * 5);
    for i in 0..8 {
        let p = packed[i];
        let s32 = ref_unpack_s8s32(p);
        let u32v = ref_unpack_u8u32(p);
        let vec_i = [
            edge_i[i],
            edge_i[(i + 1) & 7],
            edge_i[(i + 2) & 7],
            edge_i[(i + 3) & 7],
        ];
        let u = edge_u[i];
        let s = edge_i[i];
        out.push(s32);
        out.push(u32v);
        out.push([
            ref_pack_s8(vec_i),
            ref_pack_s8(vec_i),
            ref_pack_clamp_s8(vec_i),
            ref_pack_clamp_u8(vec_i),
        ]);
        out.push([
            ref_firstbithigh_u32(u),
            ref_firstbitlow(u),
            u.count_ones(),
            u.reverse_bits(),
        ]);
        out.push([
            ref_firstbithigh_i32(s),
            ref_firstbitlow(s as u32),
            ref_pack_s8(s32.map(|v| v as i32)),
            ref_pack_s8(u32v.map(|v| v as i32)),
        ]);
    }
    out
}

fn slot_ub(b: D3d12ExecShaderBindingSpec, stages: u32, id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id: id,
            offset: 0,
            size,
        },
    }
}

fn slot_sb(b: D3d12ExecShaderBindingSpec, stages: u32, id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: id,
            offset: 0,
            size,
        },
    }
}

// ============================================================================
// Test 1: SM 6.6 8-bit Pack/Unpack & Bit-Op Intrinsics Live GPU E2E
// ============================================================================

#[test]
fn entry428_sm66_pack_unpack_and_bitops_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(env_probe) = try_create_executor("pack_bitops") else {
        return;
    };
    let mut env = env_probe;
    let edge_i: [i32; 8] = [-200, -128, -1, 0, 127, 255, 300, i32::MIN];
    let edge_u: [u32; 8] = edge_i.map(|v| v as u32);
    let packed: [u32; 8] = [
        0x80_7F_FF_00,
        0x00_80_01_FE,
        0xFF_FF_FF_FF,
        0x00_00_00_00,
        0x7F_7F_7F_7F,
        0x80_80_80_80,
        0x12_34_56_78,
        0xDE_AD_BE_EF,
    ];
    let expected = compute_pack_bitops_ref(edge_i, edge_u, packed);

    // Pack CB: 8 x uint4 rows (packed, edge_u, edge_i) -> 3 * 8 * 16 = 384 bytes (padded to 512)
    let mut cb_words = Vec::<u32>::new();
    for i in 0..8 {
        cb_words.extend_from_slice(&[packed[i], edge_u[i], edge_i[i] as u32, 0]);
    }
    let cb_bytes = u32s_to_bytes(&cb_words);
    assert_eq!(cb_bytes.len(), 128);

    // Helper HLSL snippet computing all 5 uint4 rows for index `idx` in 0..8.
    let shared_decl = r#"
cbuffer EdgeCB : register(b0) {
    uint4 gRow[8]; // .x = packed, .y = edge_u, .z = asuint(edge_i)
};

uint4 evalPackRow(uint idx, uint rowKind) {
    uint p = gRow[idx].x;
    uint u = gRow[idx].y;
    int s = asint(gRow[idx].z);
    int4 vecI = int4(
        asint(gRow[idx].z),
        asint(gRow[(idx + 1u) & 7u].z),
        asint(gRow[(idx + 2u) & 7u].z),
        asint(gRow[(idx + 3u) & 7u].z)
    );
    int4 s32 = unpack_s8s32(p);
    uint4 u32v = unpack_u8u32(p);
    int4 s16 = unpack_s8s16(p);
    uint4 u16v = unpack_u8u16(p);
    uint4 outVal = uint4(
        firstbithigh(s),
        firstbitlow(s),
        pack_s8(s16),
        pack_u8(u16v)
    );
    if (rowKind == 0u) {
        outVal = uint4(s32);
    } else if (rowKind == 1u) {
        outVal = u32v;
    } else if (rowKind == 2u) {
        outVal = uint4(
            pack_s8(vecI),
            pack_u8(uint4(vecI)),
            pack_clamp_s8(vecI),
            pack_clamp_u8(vecI)
        );
    } else if (rowKind == 3u) {
        outVal = uint4(
            firstbithigh(u),
            firstbitlow(u),
            countbits(u),
            reversebits(u)
        );
    }
    return outVal;
}
"#;

    // 1. cs_6_6
    let cs_hlsl = format!(
        "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    uint idx = tid.x;\n    for (uint r = 0u; r < 5u; r = r + 1u) {{\n        gOut[idx * 5u + r] = evalPackRow(idx, r);\n    }}\n}}\n"
    );
    let (cs_spv, cs_b) = compile_hlsl_stage(
        "e428_pack_cs66",
        &cs_hlsl,
        "main",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let cs_cb = find_binding(&cs_b, 0, 0);
    let cs_uav = find_binding(&cs_b, 4, 0);
    let cs_pso = D3d12ExecComputePsoSpec {
        id: 428_101,
        cs_spirv: cs_spv,
        bindings: cs_b.clone(),
    };

    // 2. ps_6_6 (renders 8 x 5 R32G32B32A32_UINT target)
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e428_pack_vs",
        FULLSCREEN_TRI_VS,
        "main",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let ps_hlsl = format!(
        "{shared_decl}\nuint4 main(float4 pos : SV_Position) : SV_Target0 {{\n    uint idx = min(uint(pos.x), 7u);\n    uint rk = min(uint(pos.y), 4u);\n    return evalPackRow(idx, rk);\n}}\n"
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e428_pack_ps66",
        &ps_hlsl,
        "main",
        "ps_6_6",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let ps_cb = find_binding(&ps_b, 0, 0);
    let ps_pso = default_gfx_pso(
        428_102,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_b, &ps_b]),
        DXGI_FORMAT_R32G32B32A32_UINT,
    );

    const ID_CB: u64 = 428_110;
    const ID_CS_OUT: u64 = 428_111;
    const ID_PS_RT: u64 = 428_112;
    const ID_PS_RB: u64 = 428_113;
    const ID_MS_OUT: u64 = 428_114;
    const ID_MS_RT: u64 = 428_115;
    const ID_AS_OUT: u64 = 428_116;
    const ID_AS_RT: u64 = 428_117;
    const ID_RT_OUT: u64 = 428_118;
    const ID_SBT: u64 = 428_119;

    const OUT_BYTES: u64 = (8 * 5 * 16) as u64;
    const RT_PITCH: u32 = 256;
    const RT_H: u32 = 5;
    const RT_RB_BYTES: u64 = (RT_PITCH * RT_H) as u64;

    let mut resources = vec![
        buf_spec(ID_CB, 256, true, false),
        buf_spec(ID_CS_OUT, OUT_BYTES, false, true),
        tex2d_rtv_spec(ID_PS_RT, 8, RT_H, DXGI_FORMAT_R32G32B32A32_UINT),
        buf_spec(ID_PS_RB, RT_RB_BYTES, false, true),
    ];
    let mut gfx_psos = vec![ps_pso];
    let cmp_psos = vec![cs_pso];
    let mut uploads = vec![(ID_CB, cb_bytes.as_slice())];
    let mut readbacks = vec![
        (ID_CS_OUT, OUT_BYTES as usize),
        (ID_PS_RB, RT_RB_BYTES as usize),
    ];

    let mut cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 428_101,
            bindings: vec![
                slot_ub(cs_cb, SHADER_STAGE_COMPUTE_BIT, ID_CB, 256),
                slot_sb(cs_uav, SHADER_STAGE_COMPUTE_BIT, ID_CS_OUT, OUT_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 8, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_PS_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 428_102,
            bindings: vec![slot_ub(ps_cb, SHADER_STAGE_FRAGMENT_BIT, ID_CB, 256)],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_PS_RB,
            dst_offset: 0,
            row_pitch: RT_PITCH,
            width: 8,
            height: RT_H,
            src_tex_id: ID_PS_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    // 3. ms_6_5 (writes 40 uint4 rows into UAV)
    let ran_mesh = env.supports_mesh;
    if ran_mesh {
        let ms_hlsl = format!(
            "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\nstruct Vert {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(8, 1, 1)]\nvoid main(uint gtid : SV_GroupIndex, out vertices Vert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    if (gtid == 0u) {{\n        verts[0].pos = float4(-1, -1, 0, 1);\n        verts[1].pos = float4(3, -1, 0, 1);\n        verts[2].pos = float4(-1, 3, 0, 1);\n        tris[0] = uint3(0, 1, 2);\n    }}\n    for (uint r = 0u; r < 5u; r = r + 1u) {{\n        gOut[gtid * 5u + r] = evalPackRow(gtid, r);\n    }}\n}}\n"
        );
        let (ms_spv, ms_b) = compile_hlsl_stage(
            "e428_pack_ms65",
            &ms_hlsl,
            "main",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let (ms_ps_spv, _) = compile_hlsl_stage(
            "e428_pack_ms_ps",
            "uint4 main() : SV_Target0 { return uint4(1, 2, 3, 4); }",
            "main",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let ms_cb = find_binding(&ms_b, 0, 0);
        let ms_uav = find_binding(&ms_b, 4, 0);
        gfx_psos.push(default_mesh_pso(
            428_103,
            None,
            ms_spv,
            ms_ps_spv,
            ms_b.clone(),
            DXGI_FORMAT_R32G32B32A32_UINT,
        ));
        resources.push(buf_spec(ID_MS_OUT, OUT_BYTES, false, true));
        resources.push(tex2d_rtv_spec(
            ID_MS_RT,
            8,
            RT_H,
            DXGI_FORMAT_R32G32B32A32_UINT,
        ));
        readbacks.push((ID_MS_OUT, OUT_BYTES as usize));
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_MS_RT, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 428_103,
            bindings: vec![
                slot_ub(ms_cb, SHADER_STAGE_MESH_EXT, ID_CB, 256),
                slot_sb(ms_uav, SHADER_STAGE_MESH_EXT, ID_MS_OUT, OUT_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    // 4. as_6_5 -> ms_6_5 (task shader evaluates rows 0..3 into payload, mesh shader evaluates rows 3..5 and writes UAV)
    let ran_task = env.supports_mesh && env.supports_task;
    if ran_task {
        let as_hlsl = format!(
            "{shared_decl}\nstruct Payload {{ uint4 rows[8][3]; }};\ngroupshared Payload gPayload;\n[numthreads(8, 1, 1)]\nvoid main(uint gtid : SV_GroupIndex) {{\n    gPayload.rows[gtid][0] = evalPackRow(gtid, 0u);\n    gPayload.rows[gtid][1] = evalPackRow(gtid, 1u);\n    gPayload.rows[gtid][2] = evalPackRow(gtid, 2u);\n    DispatchMesh(1, 1, 1, gPayload);\n}}\n"
        );
        let ms_from_as_hlsl = format!(
            "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\nstruct Payload {{ uint4 rows[8][3]; }};\nstruct Vert {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(8, 1, 1)]\nvoid main(uint gtid : SV_GroupIndex, in payload Payload pl, out vertices Vert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    if (gtid == 0u) {{\n        verts[0].pos = float4(-1, -1, 0, 1);\n        verts[1].pos = float4(3, -1, 0, 1);\n        verts[2].pos = float4(-1, 3, 0, 1);\n        tris[0] = uint3(0, 1, 2);\n    }}\n    gOut[gtid * 5u + 0u] = pl.rows[gtid][0];\n    gOut[gtid * 5u + 1u] = pl.rows[gtid][1];\n    gOut[gtid * 5u + 2u] = pl.rows[gtid][2];\n    gOut[gtid * 5u + 3u] = evalPackRow(gtid, 3u);\n    gOut[gtid * 5u + 4u] = evalPackRow(gtid, 4u);\n}}\n"
        );
        let (as_spv, as_b) = compile_hlsl_stage(
            "e428_pack_as65",
            &as_hlsl,
            "main",
            "as_6_5",
            ShaderStage::Amplification,
            AS_BINDING_OFFSET,
        );
        let (ms2_spv, ms2_b) = compile_hlsl_stage(
            "e428_pack_asms65",
            &ms_from_as_hlsl,
            "main",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let (ms2_ps_spv, _) = compile_hlsl_stage(
            "e428_pack_asms_ps",
            "uint4 main() : SV_Target0 { return uint4(0, 0, 0, 1); }",
            "main",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let as_cb = find_binding(&as_b, 0, 0);
        let ms2_cb = find_binding(&ms2_b, 0, 0);
        let ms2_uav = find_binding(&ms2_b, 4, 0);
        gfx_psos.push(default_mesh_pso(
            428_104,
            Some(as_spv),
            ms2_spv,
            ms2_ps_spv,
            merge_bindings(&[&as_b, &ms2_b]),
            DXGI_FORMAT_R32G32B32A32_UINT,
        ));
        resources.push(buf_spec(ID_AS_OUT, OUT_BYTES, false, true));
        resources.push(tex2d_rtv_spec(
            ID_AS_RT,
            8,
            RT_H,
            DXGI_FORMAT_R32G32B32A32_UINT,
        ));
        readbacks.push((ID_AS_OUT, OUT_BYTES as usize));
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_AS_RT, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 428_104,
            bindings: vec![
                slot_ub(as_cb, SHADER_STAGE_TASK_EXT, ID_CB, 256),
                slot_ub(ms2_cb, SHADER_STAGE_MESH_EXT, ID_CB, 256),
                slot_sb(ms2_uav, SHADER_STAGE_MESH_EXT, ID_AS_OUT, OUT_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    // 5. lib_6_5 DXR raygeneration shader
    let ran_rt = env.info.capabilities.ray_tracing_pipeline;
    let sbt_bytes_holder: Vec<u8>;
    if ran_rt {
        let rt_hlsl = format!(
            "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\n[shader(\"raygeneration\")]\nvoid main() {{\n    uint idx = DispatchRaysIndex().x;\n    for (uint r = 0u; r < 5u; r = r + 1u) {{\n        gOut[idx * 5u + r] = evalPackRow(idx, r);\n    }}\n}}\n"
        );
        let (rt_spv, rt_b) = compile_hlsl_stage(
            "e428_pack_lib65",
            &rt_hlsl,
            "main",
            "lib_6_5",
            ShaderStage::RayGeneration,
            0,
        );
        let rt_cb = find_binding(&rt_b, 0, 0);
        let rt_uav = find_binding(&rt_b, 4, 0);
        let rt_pso_id = 428_105u64;
        let rt_pso = D3d12ExecRtPsoSpec {
            id: rt_pso_id,
            shaders: vec![D3d12ExecRtShaderSpec {
                export_name: "RG_Pack".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rt_spv,
                bindings: rt_b,
            }],
            hit_groups: Vec::<D3d12ExecRtHitGroupSpec>::new(),
            max_recursion_depth: 1,
        };
        let handles = env
            .exec
            .ensure_rt_pso(&rt_pso)
            .expect("ensure_rt_pso pack_bitops");
        let align = SbtAlignment::from_adapter_props(
            env.info.rt_shader_group_handle_size,
            env.info.rt_shader_group_handle_alignment,
            env.info.rt_shader_group_base_alignment,
        );
        let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
            align,
            SbtRecord::handle_only(&handles["RG_Pack"]),
            &[],
            &[],
            &[],
        )
        .expect("pack SBT pack_bitops");
        sbt_bytes_holder = sbt_bytes;
        resources.push(buf_spec(ID_SBT, sbt_bytes_holder.len() as u64, true, false));
        resources.push(buf_spec(ID_RT_OUT, OUT_BYTES, false, true));
        uploads.push((ID_SBT, sbt_bytes_holder.as_slice()));
        readbacks.push((ID_RT_OUT, OUT_BYTES as usize));
        cmds.push(D3d12ExecCommand::TraceRays {
            pso_id: rt_pso_id,
            bindings: vec![
                slot_ub(rt_cb, SHADER_STAGE_ALL_RT_KHR, ID_CB, 256),
                slot_sb(rt_uav, SHADER_STAGE_ALL_RT_KHR, ID_RT_OUT, OUT_BYTES),
            ],
            raygen: sbt_layout.raygen.to_dispatch_region(ID_SBT),
            miss: sbt_layout.miss.to_dispatch_region(ID_SBT),
            hit_group: sbt_layout.hit_group.to_dispatch_region(ID_SBT),
            callable: sbt_layout.callable.to_dispatch_region(ID_SBT),
            width: 8,
            height: 1,
            depth: 1,
        });
    } else {
        sbt_bytes_holder = Vec::new();
    }
    let _ = &sbt_bytes_holder;

    let out = env
        .exec
        .execute_batch(
            &resources, &uploads, &readbacks, &gfx_psos, &cmp_psos, &cmds, None,
        )
        .expect("entry428 test1 execute_batch");

    let check_uav = |stage: &str, rb_id: u64| {
        let words = read_u32_vec(find_rb(&out.readback_buffers, rb_id), 8 * 5 * 4);
        for (i, exp) in expected.iter().enumerate() {
            let got = [
                words[i * 4],
                words[i * 4 + 1],
                words[i * 4 + 2],
                words[i * 4 + 3],
            ];
            assert_eq!(
                got,
                *exp,
                "{stage} row {i} mismatch (edge={}, rk={})",
                i / 5,
                i % 5
            );
        }
    };
    check_uav("cs_6_6", ID_CS_OUT);

    let ps_rb = find_rb(&out.readback_buffers, ID_PS_RB);
    for edge in 0..8 {
        for rk in 0..5 {
            let got = read_u32_at_px(ps_rb, RT_PITCH as usize, edge, rk);
            let exp = expected[edge * 5 + rk];
            assert_eq!(got, exp, "ps_6_6 px=({edge},{rk}) mismatch");
        }
    }
    if ran_mesh {
        check_uav("ms_6_5", ID_MS_OUT);
    }
    if ran_task {
        check_uav("as_6_5->ms_6_5", ID_AS_OUT);
    }
    if ran_rt {
        check_uav("lib_6_5", ID_RT_OUT);
    }
    eprintln!(
        "[entry428] test1 PASS on `{}` (cs_6_6 + ps_6_6 + ms={} + as->ms={} + rt={}): 40 uint4 rows bit-exact",
        env.info.device_name, ran_mesh, ran_task, ran_rt
    );
}

// ============================================================================
// Test 2: Dynamic ConstantBuffer<T> & cbuffer Struct Array Indexing +
//         Helper Params Live GPU E2E
// ============================================================================

#[test]
fn entry428_cbuffer_struct_arrays_and_helper_params_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("cbuf_arrays") else {
        return;
    };

    // Match both HLSL cbuffer 16-byte packing and Vulkan std140 identically:
    // struct Inner { float3 b; float a; };          -> 16 bytes (b at 0, a at 12)
    // struct Light { float3 pos; float intensity;   -> 16 bytes
    //                float pad;                     -> 16 bytes (next struct aligns to 16)
    //                Inner inner; };                -> 16 bytes (total Light stride = 48 bytes)
    // cbuffer LegacyScene (b0):
    //   float4 gAmb;          @ 0   (16B)
    //   float gWeights[4];    @ 16  (4 * 16 = 64B -> ends @ 80)
    //   Light gLights[8];     @ 80  (8 * 48 = 384B -> ends @ 464)
    //   float4 gPacked : packoffset(c40); @ 640 (16B)
    // ConstantBuffer<SceneData> gScene (b1):
    //   float4 ambient;       @ 0   (16B)
    //   float weights[4];     @ 16  (64B -> ends @ 80)
    //   Light lights[8];      @ 80  (384B -> ends @ 464)
    // ConstantBuffer<float4> gTint (b2):
    //   float4 tint;          @ 0   (16B)
    let mut b0 = vec![0.0f32; 256];
    let mut b1 = vec![0.0f32; 256];
    let mut b2 = vec![0.0f32; 64];

    let amb0 = [0.25f32, 0.5, 0.75, 1.0];
    let amb1 = [1.0f32, 2.0, 3.0, 4.0];
    let weights0 = [1.25f32, 2.5, 3.75, 5.0];
    let weights1 = [0.5f32, 1.5, 2.5, 3.5];
    let packed_c40 = [10.0f32, 20.0, 30.0, 40.0];
    let tint = [0.125f32, 0.25, 0.375, 0.5];

    b0[0..4].copy_from_slice(&amb0);
    b1[0..4].copy_from_slice(&amb1);
    for k in 0..4 {
        b0[4 + k * 4] = weights0[k];
        b1[4 + k * 4] = weights1[k];
    }
    let mut exp_rows = [[0u32; 4]; 8];
    for i in 0..8 {
        let base = 20 + i * 12; // byte offset 80 + i * 48
        let l0_pos = [1.0 + i as f32 * 0.5, 2.0 + i as f32, 3.0 - i as f32 * 0.25];
        let l0_int = 4.0 + i as f32;
        let l0_pad = 0.75f32;
        let l0_ia = 0.5 + i as f32 * 0.125;
        let l0_ib = [0.25 + i as f32, 0.5 - i as f32 * 0.5, 1.0 + i as f32 * 0.25];

        b0[base..base + 3].copy_from_slice(&l0_pos);
        b0[base + 3] = l0_int;
        b0[base + 4] = l0_pad;
        b0[base + 8..base + 11].copy_from_slice(&l0_ib);
        b0[base + 11] = l0_ia;

        let l1_pos = [2.0 + i as f32 * 0.25, -1.0 + i as f32 * 0.5, 0.5 + i as f32];
        let l1_int = 8.0 - i as f32 * 0.5;
        let l1_pad = 1.25f32;
        let l1_ia = 1.0 + i as f32 * 0.25;
        let l1_ib = [
            1.5 - i as f32 * 0.25,
            0.75 + i as f32,
            -0.5 + i as f32 * 0.5,
        ];

        b1[base..base + 3].copy_from_slice(&l1_pos);
        b1[base + 3] = l1_int;
        b1[base + 4] = l1_pad;
        b1[base + 8..base + 11].copy_from_slice(&l1_ib);
        b1[base + 11] = l1_ia;

        let w0 = weights0[i & 3];
        let w1 = weights1[i & 3];
        let p0 = [
            l0_pos[0] + l0_ib[0] * w0 + l0_int + l0_ia + amb0[0],
            l0_pos[1] + l0_ib[1] * w0 + l0_pad + amb0[1],
            l0_pos[2] + l0_ib[2] * w0 + amb0[2],
        ];
        let p1 = [
            l1_pos[0] + l1_ib[0] * w1 + l1_int + l1_ia + amb1[0] + tint[0],
            l1_pos[1] + l1_ib[1] * w1 + l1_pad + amb1[1] + tint[1],
            l1_pos[2] + l1_ib[2] * w1 + amb1[2] + tint[2],
        ];
        let out_f = [
            p0[0] + p1[0] + packed_c40[0],
            p0[1] + p1[1] + packed_c40[1],
            p0[2] + p1[2] + packed_c40[2],
            amb0[3] + amb1[3] + packed_c40[3] + tint[3],
        ];
        exp_rows[i] = out_f.map(f32::to_bits);
    }
    b0[160..164].copy_from_slice(&packed_c40); // c40 * 16 = 640 bytes = 160 floats
    b2[0..4].copy_from_slice(&tint);

    let b0_bytes = f32s_to_bytes(&b0);
    let b1_bytes = f32s_to_bytes(&b1);
    let b2_bytes = f32s_to_bytes(&b2);

    let shared_decl = r#"
struct Inner {
    float3 b;
    float a;
};

struct Light {
    float3 pos;
    float intensity;
    float pad;
    Inner inner;
};

struct SceneData {
    float4 ambient;
    float weights[4];
    Light lights[8];
};

cbuffer LegacyScene : register(b0) {
    float4 gAmb;
    float gWeights[4];
    Light gLights[8];
    float4 gPacked : packoffset(c40);
};

ConstantBuffer<SceneData> gScene : register(b1);
ConstantBuffer<float4> gTint : register(b2);

float3 readLightInner(ConstantBuffer<SceneData> cb, uint i) {
    float w = cb.weights[i & 3u];
    return cb.lights[i].pos + cb.lights[i].inner.b * w
         + float3(cb.lights[i].intensity + cb.lights[i].inner.a, cb.lights[i].pad, 0.0);
}

float3 readLightOuter(ConstantBuffer<SceneData> cb, uint i) {
    return readLightInner(cb, i) + cb.ambient.xyz;
}

float3 readTint(ConstantBuffer<float4> t) {
    return t.xyz;
}

float4 evalScene(uint idx) {
    uint li = idx & 7u;
    float w0 = gWeights[li & 3u];
    float3 p0 = gLights[li].pos + gLights[li].inner.b * w0
              + float3(gLights[li].intensity + gLights[li].inner.a, gLights[li].pad, 0.0)
              + gAmb.xyz;
    float3 p1 = readLightOuter(gScene, li) + readTint(gTint);
    return float4(p0 + p1 + gPacked.xyz, gAmb.w + gScene.ambient.w + gPacked.w + gTint.w);
}
"#;

    // 1. cs_6_5
    let cs_hlsl = format!(
        "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    gOut[tid.x] = asuint(evalScene(tid.x));\n}}\n"
    );
    let (cs_spv, cs_b) = compile_hlsl_stage(
        "e428_cbuf_cs65",
        &cs_hlsl,
        "main",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let cs_cb0 = find_binding(&cs_b, 0, 0);
    let cs_cb1 = find_binding(&cs_b, 0, 1);
    let cs_cb2 = find_binding(&cs_b, 0, 2);
    let cs_uav = find_binding(&cs_b, 4, 0);

    // 2. vs_6_5 -> ps_6_5 (VS evaluates row per instance using dynamic SV_InstanceID)
    let vs_hlsl = format!(
        "{shared_decl}\nstruct VSOut {{ float4 pos : SV_Position; nointerpolation uint4 data : TEXCOORD0; }};\nVSOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {{\n    VSOut o;\n    float x0 = -1.0 + (float(iid) / 4.0);\n    float x1 = x0 + 0.25;\n    float x = (vid == 1u || vid == 2u || vid == 4u) ? x1 : x0;\n    float y = (vid == 2u || vid == 4u || vid == 5u) ? 1.0 : -1.0;\n    o.pos = float4(x, y, 0.0, 1.0);\n    o.data = asuint(evalScene(iid));\n    return o;\n}}\n"
    );
    let ps_hlsl = r#"
struct PSIn { float4 pos : SV_Position; nointerpolation uint4 data : TEXCOORD0; };
uint4 main(PSIn pin) : SV_Target0 {
    return pin.data;
}
"#;
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e428_cbuf_vs65",
        &vs_hlsl,
        "main",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e428_cbuf_ps65",
        ps_hlsl,
        "main",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let vs_cb0 = find_binding(&vs_b, 0, 0);
    let vs_cb1 = find_binding(&vs_b, 0, 1);
    let vs_cb2 = find_binding(&vs_b, 0, 2);

    const ID_B0: u64 = 428_210;
    const ID_B1: u64 = 428_211;
    const ID_B2: u64 = 428_212;
    const ID_CS_OUT: u64 = 428_213;
    const ID_VS_RT: u64 = 428_214;
    const ID_VS_RB: u64 = 428_215;
    const ID_MS_OUT: u64 = 428_216;
    const ID_MS_RT: u64 = 428_217;
    const ID_RT_OUT: u64 = 428_218;
    const ID_SBT: u64 = 428_219;

    const OUT_BYTES: u64 = (8 * 16) as u64;
    const RT_PITCH: u32 = 256;
    let mut resources = vec![
        buf_spec(ID_B0, b0_bytes.len() as u64, true, false),
        buf_spec(ID_B1, b1_bytes.len() as u64, true, false),
        buf_spec(ID_B2, b2_bytes.len() as u64, true, false),
        buf_spec(ID_CS_OUT, OUT_BYTES, false, true),
        tex2d_rtv_spec(ID_VS_RT, 8, 1, DXGI_FORMAT_R32G32B32A32_UINT),
        buf_spec(ID_VS_RB, RT_PITCH as u64, false, true),
    ];
    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 428_201,
        cs_spirv: cs_spv,
        bindings: cs_b,
    }];
    let mut gfx_psos = vec![default_gfx_pso(
        428_202,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_b, &ps_b]),
        DXGI_FORMAT_R32G32B32A32_UINT,
    )];
    let mut uploads = vec![
        (ID_B0, b0_bytes.as_slice()),
        (ID_B1, b1_bytes.as_slice()),
        (ID_B2, b2_bytes.as_slice()),
    ];
    let mut readbacks = vec![
        (ID_CS_OUT, OUT_BYTES as usize),
        (ID_VS_RB, RT_PITCH as usize),
    ];
    let mut cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 428_201,
            bindings: vec![
                slot_ub(
                    cs_cb0,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_B0,
                    b0_bytes.len() as u64,
                ),
                slot_ub(
                    cs_cb1,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_B1,
                    b1_bytes.len() as u64,
                ),
                slot_ub(
                    cs_cb2,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_B2,
                    b2_bytes.len() as u64,
                ),
                slot_sb(cs_uav, SHADER_STAGE_COMPUTE_BIT, ID_CS_OUT, OUT_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 1.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 1]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_VS_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 428_202,
            bindings: vec![
                slot_ub(
                    vs_cb0,
                    SHADER_STAGE_VERTEX_BIT,
                    ID_B0,
                    b0_bytes.len() as u64,
                ),
                slot_ub(
                    vs_cb1,
                    SHADER_STAGE_VERTEX_BIT,
                    ID_B1,
                    b1_bytes.len() as u64,
                ),
                slot_ub(
                    vs_cb2,
                    SHADER_STAGE_VERTEX_BIT,
                    ID_B2,
                    b2_bytes.len() as u64,
                ),
            ],
            vertex_count: 6,
            instance_count: 8,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_VS_RB,
            dst_offset: 0,
            row_pitch: RT_PITCH,
            width: 8,
            height: 1,
            src_tex_id: ID_VS_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    // 3. ms_6_5
    let ran_mesh = env.supports_mesh;
    if ran_mesh {
        let ms_hlsl = format!(
            "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\nstruct Vert {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(8, 1, 1)]\nvoid main(uint gtid : SV_GroupIndex, out vertices Vert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    if (gtid == 0u) {{\n        verts[0].pos = float4(-1, -1, 0, 1);\n        verts[1].pos = float4(3, -1, 0, 1);\n        verts[2].pos = float4(-1, 3, 0, 1);\n        tris[0] = uint3(0, 1, 2);\n    }}\n    gOut[gtid] = asuint(evalScene(gtid));\n}}\n"
        );
        let (ms_spv, ms_b) = compile_hlsl_stage(
            "e428_cbuf_ms65",
            &ms_hlsl,
            "main",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let (ms_ps_spv, _) = compile_hlsl_stage(
            "e428_cbuf_ms_ps",
            "uint4 main() : SV_Target0 { return uint4(0, 0, 0, 1); }",
            "main",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let ms_cb0 = find_binding(&ms_b, 0, 0);
        let ms_cb1 = find_binding(&ms_b, 0, 1);
        let ms_cb2 = find_binding(&ms_b, 0, 2);
        let ms_uav = find_binding(&ms_b, 4, 0);
        gfx_psos.push(default_mesh_pso(
            428_203,
            None,
            ms_spv,
            ms_ps_spv,
            ms_b,
            DXGI_FORMAT_R32G32B32A32_UINT,
        ));
        resources.push(buf_spec(ID_MS_OUT, OUT_BYTES, false, true));
        resources.push(tex2d_rtv_spec(
            ID_MS_RT,
            8,
            1,
            DXGI_FORMAT_R32G32B32A32_UINT,
        ));
        readbacks.push((ID_MS_OUT, OUT_BYTES as usize));
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_MS_RT, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 428_203,
            bindings: vec![
                slot_ub(ms_cb0, SHADER_STAGE_MESH_EXT, ID_B0, b0_bytes.len() as u64),
                slot_ub(ms_cb1, SHADER_STAGE_MESH_EXT, ID_B1, b1_bytes.len() as u64),
                slot_ub(ms_cb2, SHADER_STAGE_MESH_EXT, ID_B2, b2_bytes.len() as u64),
                slot_sb(ms_uav, SHADER_STAGE_MESH_EXT, ID_MS_OUT, OUT_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    // 4. lib_6_5 DXR
    let ran_rt = env.info.capabilities.ray_tracing_pipeline;
    let sbt_bytes_holder: Vec<u8>;
    if ran_rt {
        let rt_hlsl = format!(
            "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\n[shader(\"raygeneration\")]\nvoid main() {{\n    uint idx = DispatchRaysIndex().x;\n    gOut[idx] = asuint(evalScene(idx));\n}}\n"
        );
        let (rt_spv, rt_b) = compile_hlsl_stage(
            "e428_cbuf_lib65",
            &rt_hlsl,
            "main",
            "lib_6_5",
            ShaderStage::RayGeneration,
            0,
        );
        let rt_cb0 = find_binding(&rt_b, 0, 0);
        let rt_cb1 = find_binding(&rt_b, 0, 1);
        let rt_cb2 = find_binding(&rt_b, 0, 2);
        let rt_uav = find_binding(&rt_b, 4, 0);
        let rt_pso_id = 428_204u64;
        let rt_pso = D3d12ExecRtPsoSpec {
            id: rt_pso_id,
            shaders: vec![D3d12ExecRtShaderSpec {
                export_name: "RG_Cbuf".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rt_spv,
                bindings: rt_b,
            }],
            hit_groups: Vec::new(),
            max_recursion_depth: 1,
        };
        let handles = env
            .exec
            .ensure_rt_pso(&rt_pso)
            .expect("ensure_rt_pso cbuf_arrays");
        let align = SbtAlignment::from_adapter_props(
            env.info.rt_shader_group_handle_size,
            env.info.rt_shader_group_handle_alignment,
            env.info.rt_shader_group_base_alignment,
        );
        let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
            align,
            SbtRecord::handle_only(&handles["RG_Cbuf"]),
            &[],
            &[],
            &[],
        )
        .expect("pack SBT cbuf_arrays");
        sbt_bytes_holder = sbt_bytes;
        resources.push(buf_spec(ID_SBT, sbt_bytes_holder.len() as u64, true, false));
        resources.push(buf_spec(ID_RT_OUT, OUT_BYTES, false, true));
        uploads.push((ID_SBT, sbt_bytes_holder.as_slice()));
        readbacks.push((ID_RT_OUT, OUT_BYTES as usize));
        cmds.push(D3d12ExecCommand::TraceRays {
            pso_id: rt_pso_id,
            bindings: vec![
                slot_ub(
                    rt_cb0,
                    SHADER_STAGE_ALL_RT_KHR,
                    ID_B0,
                    b0_bytes.len() as u64,
                ),
                slot_ub(
                    rt_cb1,
                    SHADER_STAGE_ALL_RT_KHR,
                    ID_B1,
                    b1_bytes.len() as u64,
                ),
                slot_ub(
                    rt_cb2,
                    SHADER_STAGE_ALL_RT_KHR,
                    ID_B2,
                    b2_bytes.len() as u64,
                ),
                slot_sb(rt_uav, SHADER_STAGE_ALL_RT_KHR, ID_RT_OUT, OUT_BYTES),
            ],
            raygen: sbt_layout.raygen.to_dispatch_region(ID_SBT),
            miss: sbt_layout.miss.to_dispatch_region(ID_SBT),
            hit_group: sbt_layout.hit_group.to_dispatch_region(ID_SBT),
            callable: sbt_layout.callable.to_dispatch_region(ID_SBT),
            width: 8,
            height: 1,
            depth: 1,
        });
    } else {
        sbt_bytes_holder = Vec::new();
    }
    let _ = &sbt_bytes_holder;

    let out = env
        .exec
        .execute_batch(
            &resources, &uploads, &readbacks, &gfx_psos, &cmp_psos, &cmds, None,
        )
        .expect("entry428 test2 execute_batch");

    let check_uav = |stage: &str, rb_id: u64| {
        let w = read_u32_vec(find_rb(&out.readback_buffers, rb_id), 8 * 4);
        for (i, exp) in exp_rows.iter().enumerate() {
            let got = [w[i * 4], w[i * 4 + 1], w[i * 4 + 2], w[i * 4 + 3]];
            assert_eq!(got, *exp, "{stage} light[{i}] mismatch");
        }
    };
    check_uav("cs_6_5", ID_CS_OUT);

    let vs_rb = find_rb(&out.readback_buffers, ID_VS_RB);
    for (i, exp) in exp_rows.iter().enumerate() {
        let got = read_u32_at_px(vs_rb, RT_PITCH as usize, i, 0);
        assert_eq!(got, *exp, "vs_6_5->ps_6_5 light[{i}] mismatch");
    }
    if ran_mesh {
        check_uav("ms_6_5", ID_MS_OUT);
    }
    if ran_rt {
        check_uav("lib_6_5", ID_RT_OUT);
    }
    eprintln!(
        "[entry428] test2 PASS on `{}` (cs_6_5 + vs_6_5->ps_6_5 + ms={} + rt={}): 8 Light rows bit-exact",
        env.info.device_name, ran_mesh, ran_rt
    );
}

// ============================================================================
// Minimal LLVM Bitcode Helpers for Binary DXIL gs_6_5 / hs_6_5 / ds_6_5
// ============================================================================

const BLOCKINFO_BLOCK_ID: u32 = 0;
const MODULE_BLOCK_ID: u32 = 8;
const FUNCTION_BLOCK_ID: u32 = 12;
const CONSTANTS_BLOCK_ID: u32 = 11;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;

const BLOCKINFO_CODE_SETBID: u32 = 1;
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

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_CALL: u32 = 34;

const BINOP_ADD: u64 = 0;
const BINOP_SUB: u64 = 1;
const BINOP_MUL: u64 = 2;
const CAST_UITOFP: u64 = 5;

const DXOP_LOAD_INPUT: u32 = 4;
const DXOP_STORE_OUTPUT: u32 = 5;
const DXOP_EMIT_STREAM: u32 = 97;
const DXOP_CUT_STREAM: u32 = 98;
const DXOP_GS_INSTANCE_ID: u32 = 100;
const DXOP_OUTPUT_CONTROL_POINT_ID: u32 = 107;
const DXOP_LOAD_OUTPUT_CONTROL_POINT: u32 = 103;
const DXOP_LOAD_PATCH_CONSTANT: u32 = 104;
const DXOP_DOMAIN_LOCATION: u32 = 105;
const DXOP_STORE_PATCH_CONSTANT: u32 = 106;

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev, code, &ops);
}

fn rel(cur: usize, target: usize) -> u64 {
    (cur - target) as u64
}

fn emit_call(
    w: &mut BitcodeWriter,
    cur: &mut usize,
    has_ret: bool,
    callee: usize,
    args: &[usize],
) -> usize {
    let mut ops = vec![0u64, 0, rel(*cur, callee)];
    for &a in args {
        ops.push(rel(*cur, a));
    }
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    let id = *cur;
    if has_ret {
        *cur += 1;
    }
    id
}

#[allow(clippy::too_many_arguments)]
fn emit_sig_md(
    w: &mut BitcodeWriter,
    next_md: &mut u64,
    sig_id_val: u64,
    sem_name: &str,
    comp_ty_val: u64,
    sem_kind_val: u64,
    idx_zero_val: u64,
    interp_val: u64,
    rows_val: u64,
    cols_val: u64,
    start_row_val: u64,
    start_col_val: u64,
) -> u64 {
    let md_str = *next_md;
    write_str_rec(w, 4, METADATA_STRING, sem_name);
    *next_md += 1;
    let md_idx = *next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[2, idx_zero_val]);
    *next_md += 1;
    let md_idx_node = *next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_idx + 1]);
    *next_md += 1;
    let mk_val = |w: &mut BitcodeWriter, next_md: &mut u64, v: u64| -> u64 {
        let id = *next_md;
        w.write_unabbrev(4, METADATA_VALUE, &[2, v]);
        *next_md += 1;
        id + 1
    };
    let m_sid = mk_val(w, next_md, sig_id_val);
    let m_comp = mk_val(w, next_md, comp_ty_val);
    let m_kind = mk_val(w, next_md, sem_kind_val);
    let m_interp = mk_val(w, next_md, interp_val);
    let m_rows = mk_val(w, next_md, rows_val);
    let m_cols = mk_val(w, next_md, cols_val);
    let m_srow = mk_val(w, next_md, start_row_val);
    let m_scol = mk_val(w, next_md, start_col_val);
    let md_elem = *next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[
            m_sid,
            md_str + 1,
            m_comp,
            m_kind,
            md_idx_node + 1,
            m_interp,
            m_rows,
            m_cols,
            m_srow,
            m_scol,
        ],
    );
    *next_md += 1;
    md_elem + 1
}

/// Binary LLVM bitcode DXIL `gs_6_5`:
/// Takes 1 input triangle, runs 2 GS instances (`instanceCount = 2`):
///   - instance 0 shifts X by 0.0 -> emits left-half triangle `[-1, 0] x [-1, 1]` with red `(1, 0, 0, 1)`
///   - instance 1 shifts X by +1.0 -> emits right-half triangle `[0, 1] x [-1, 1]` with green `(0, 1, 0, 1)`
fn build_gs65_instanced_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[9]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 5: gsInstanceID
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 6: loadInput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 7: storeOutput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 3]); // 8: emitStream/cutStream
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 1
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 2
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 3
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 4
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 5

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "main"),
        (1, "dx.op.gsInstanceID"),
        (2, "dx.op.loadInput.f32"),
        (3, "dx.op.storeOutput.f32"),
        (4, "dx.op.emitStream"),
        (5, "dx.op.cutStream"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    // Value ids: 6=0, 7=1, 8=2, 9=3, 10=4, 11=5, 12=6, 13=9
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    for v in [0i64, 1, 2, 3, 4, 5, 6, 9] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
    }
    w.end_subblock(4, cb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut next_md = 0u64;
    let md_stage = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "gs");
    next_md += 1;
    let md_maj = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 6
    next_md += 1;
    let md_min = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[2, 11]); // 5
    next_md += 1;
    let md_sm = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage + 1, md_maj + 1, md_min + 1]);
    next_md += 1;
    let md_ep_name = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    next_md += 1;
    let md_ep_fn = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[4, 0]);
    next_md += 1;

    // Input: SV_Position (sig=0, sysval=3, 1x4, row=0, col=0)
    // Output: SV_Position (sig=0, sysval=3, 1x4, row=0, col=0), TEXCOORD0 (sig=1, sysval=0, 1x4, row=1, col=0)
    let in_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        6,
        "SV_Position",
        13,
        9,
        6,
        6,
        7,
        10,
        6,
        6,
    );
    let out_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        6,
        "SV_Position",
        13,
        9,
        6,
        6,
        7,
        10,
        6,
        6,
    );
    let out_col = emit_sig_md(
        &mut w,
        &mut next_md,
        7,
        "TEXCOORD",
        13,
        6,
        6,
        6,
        7,
        10,
        7,
        6,
    );
    let md_in_list = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[in_pos]);
    next_md += 1;
    let md_out_list = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[out_pos, out_col]);
    next_md += 1;
    let md_sigs = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_in_list + 1, md_out_list + 1, 0]);
    next_md += 1;

    let mk_md_i = |w: &mut BitcodeWriter, next_md: &mut u64, val_id: u64| -> u64 {
        let id = *next_md;
        w.write_unabbrev(4, METADATA_VALUE, &[2, val_id]);
        *next_md += 1;
        id + 1
    };
    let gs_tag = mk_md_i(&mut w, &mut next_md, 7); // tag 1
    let gs_in_p = mk_md_i(&mut w, &mut next_md, 9); // 3 (triangle)
    let gs_maxv = mk_md_i(&mut w, &mut next_md, 9); // 3 vertices per instance
    let gs_mask = mk_md_i(&mut w, &mut next_md, 7); // 1 (stream 0 only)
    let gs_topo = mk_md_i(&mut w, &mut next_md, 11); // 5 (triangle strip)
    let gs_inst = mk_md_i(&mut w, &mut next_md, 8); // 2 instances
    let md_gs_state = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[gs_in_p, gs_maxv, gs_mask, gs_topo, gs_inst],
    );
    next_md += 1;
    let md_props = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[gs_tag, md_gs_state + 1]);
    next_md += 1;
    let md_ep = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_ep_fn + 1, md_ep_name + 1, md_sigs + 1, 0, md_props + 1],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);

    // Function constants start at id 14
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_op_gsid = 14usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_GS_INSTANCE_ID))],
    );
    let c_op_li = 15usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_LOAD_INPUT))],
    );
    let c_op_so = 16usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_STORE_OUTPUT))],
    );
    let c_op_es = 17usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_EMIT_STREAM))],
    );
    let c_op_cs = 18usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_CUT_STREAM))],
    );
    let c_i0 = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_i2 = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let c_c0 = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_c1 = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_c2 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_c3 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // float
    let c_f0 = 26usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]);
    let c_f1 = 27usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]);
    w.end_subblock(4, fcb);

    let mut cur = 28usize;
    let gsid_i = emit_call(&mut w, &mut cur, true, 1, &[c_op_gsid]);
    // gsid_f = uitofp i32 gsid_i to float
    let gsid_f = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, gsid_i), 1, CAST_UITOFP]);
    cur += 1;
    // r = 1.0 - gsid_f, g = gsid_f
    let col_r = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, c_f1), rel(cur, gsid_f), BINOP_SUB],
    );
    cur += 1;
    let col_g = gsid_f;

    let verts = [c_i0, c_i1, c_i2];
    for &vtx in &verts {
        let px = emit_call(&mut w, &mut cur, true, 2, &[c_op_li, c_i0, c_i0, c_c0, vtx]);
        let py = emit_call(&mut w, &mut cur, true, 2, &[c_op_li, c_i0, c_i0, c_c1, vtx]);
        let pz = emit_call(&mut w, &mut cur, true, 2, &[c_op_li, c_i0, c_i0, c_c2, vtx]);
        let pw = emit_call(&mut w, &mut cur, true, 2, &[c_op_li, c_i0, c_i0, c_c3, vtx]);
        let px_shifted = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, px), rel(cur, gsid_f), BINOP_ADD],
        );
        cur += 1;
        let _ = emit_call(
            &mut w,
            &mut cur,
            false,
            3,
            &[c_op_so, c_i0, c_i0, c_c0, px_shifted],
        );
        let _ = emit_call(&mut w, &mut cur, false, 3, &[c_op_so, c_i0, c_i0, c_c1, py]);
        let _ = emit_call(&mut w, &mut cur, false, 3, &[c_op_so, c_i0, c_i0, c_c2, pz]);
        let _ = emit_call(&mut w, &mut cur, false, 3, &[c_op_so, c_i0, c_i0, c_c3, pw]);
        // Output color at sig=1 (row 1 = location 0 for PS)
        let _ = emit_call(
            &mut w,
            &mut cur,
            false,
            3,
            &[c_op_so, c_i1, c_i0, c_c0, col_r],
        );
        let _ = emit_call(
            &mut w,
            &mut cur,
            false,
            3,
            &[c_op_so, c_i1, c_i0, c_c1, col_g],
        );
        let _ = emit_call(
            &mut w,
            &mut cur,
            false,
            3,
            &[c_op_so, c_i1, c_i0, c_c2, c_f0],
        );
        let _ = emit_call(
            &mut w,
            &mut cur,
            false,
            3,
            &[c_op_so, c_i1, c_i0, c_c3, c_f1],
        );
        let _ = emit_call(&mut w, &mut cur, false, 4, &[c_op_es, c_c0]);
    }
    let _ = emit_call(&mut w, &mut cur, false, 5, &[c_op_cs, c_c0]);
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Geometry, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Binary LLVM bitcode DXIL `hs_6_5` (triangles, 3 control points, integer partitioning):
/// Passes `SV_Position` (sig=0) and `TEXCOORD0` (sig=1) from input to output control points.
/// Patch constant function loads `TEXCOORD0` from OUTPUT control point 0 (verifying Entry #426 fix!),
/// writes `SV_TessFactor[0..3] = 2.0`, `SV_InsideTessFactor = 2.0`, and writes `PATCHDATA` (sig=2).
fn build_hs65_tri_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 5: outputControlPointID
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 6: loadInput/loadOutputControlPoint
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 7: storeOutput/storePatchConstant
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 1: patch_const
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 2: outputControlPointID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 3: loadInput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 4: storeOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 5: loadOutputControlPoint.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 6: storePatchConstant.f32

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "main"),
        (1, "patch_const"),
        (2, "dx.op.outputControlPointID"),
        (3, "dx.op.loadInput.f32"),
        (4, "dx.op.storeOutput.f32"),
        (5, "dx.op.loadOutputControlPoint.f32"),
        (6, "dx.op.storePatchConstant.f32"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    // Value ids: 7=0, 8=1, 9=2, 10=3, 11=4, 12=5, 13=6, 14=9(f32), 15=25(TessFactor), 16=26(InsideTessFactor), 17=16.0f
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    for v in [0i64, 1, 2, 3, 4, 5, 6, 9, 25, 26] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(16.0f32.to_bits())]); // 17
    w.end_subblock(4, cb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut next_md = 0u64;
    let md_stage = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "hs");
    next_md += 1;
    let md_maj = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // 6
    next_md += 1;
    let md_min = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 5
    next_md += 1;
    let md_sm = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage + 1, md_maj + 1, md_min + 1]);
    next_md += 1;
    let md_ep_name = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    next_md += 1;
    let md_ep_fn = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[4, 0]);
    next_md += 1;

    let in_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        7,
        "SV_Position",
        14,
        10,
        7,
        7,
        8,
        11,
        7,
        7,
    );
    let in_tc = emit_sig_md(
        &mut w,
        &mut next_md,
        8,
        "TEXCOORD",
        14,
        7,
        7,
        7,
        8,
        11,
        8,
        7,
    );
    let out_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        7,
        "SV_Position",
        14,
        10,
        7,
        7,
        8,
        11,
        7,
        7,
    );
    let out_tc = emit_sig_md(
        &mut w,
        &mut next_md,
        8,
        "TEXCOORD",
        14,
        7,
        7,
        7,
        8,
        11,
        8,
        7,
    );
    let pc_outer = emit_sig_md(
        &mut w,
        &mut next_md,
        7,
        "SV_TessFactor",
        14,
        15,
        7,
        7,
        10,
        8,
        7,
        7,
    );
    let pc_inner = emit_sig_md(
        &mut w,
        &mut next_md,
        8,
        "SV_InsideTessFactor",
        14,
        16,
        7,
        7,
        8,
        8,
        8,
        7,
    );
    let pc_data = emit_sig_md(
        &mut w,
        &mut next_md,
        9,
        "PATCHDATA",
        14,
        7,
        7,
        7,
        8,
        11,
        9,
        7,
    );

    let md_in_list = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[in_pos, in_tc]);
    next_md += 1;
    let md_out_list = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[out_pos, out_tc]);
    next_md += 1;
    let md_pc_list = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[pc_outer, pc_inner, pc_data]);
    next_md += 1;
    let md_sigs = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_in_list + 1, md_out_list + 1, md_pc_list + 1],
    );
    next_md += 1;

    let mk_md_i = |w: &mut BitcodeWriter, next_md: &mut u64, val_id: u64| -> u64 {
        let id = *next_md;
        w.write_unabbrev(4, METADATA_VALUE, &[2, val_id]);
        *next_md += 1;
        id + 1
    };
    let md_pcf_fn = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[4, 1]);
    next_md += 1;
    let hs_tag = mk_md_i(&mut w, &mut next_md, 10); // tag 3
    let hs_in_cp = mk_md_i(&mut w, &mut next_md, 10); // 3
    let hs_out_cp = mk_md_i(&mut w, &mut next_md, 10); // 3
    let hs_dom = mk_md_i(&mut w, &mut next_md, 9); // 2 (tri)
    let hs_part = mk_md_i(&mut w, &mut next_md, 8); // 1 (integer)
    let hs_prim = mk_md_i(&mut w, &mut next_md, 10); // 3 (triangle_cw)
    let md_max_t = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[1, 17]);
    next_md += 1;
    let md_hs_state = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[
            md_pcf_fn + 1,
            hs_in_cp,
            hs_out_cp,
            hs_dom,
            hs_part,
            hs_prim,
            md_max_t + 1,
        ],
    );
    next_md += 1;
    let md_props = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[hs_tag, md_hs_state + 1]);
    next_md += 1;
    let md_ep = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_ep_fn + 1, md_ep_name + 1, md_sigs + 1, 0, md_props + 1],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);

    // Function 0: hs main (constants start at 18)
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_op_cpid = 18usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_OUTPUT_CONTROL_POINT_ID))],
    );
    let c_op_li = 19usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_LOAD_INPUT))],
    );
    let c_op_so = 20usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_STORE_OUTPUT))],
    );
    let c_i0 = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let c_cols = [23usize, 24, 25, 26];
    for c in 0..4 {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(c)]);
    }
    w.end_subblock(4, fcb);

    let mut cur = 27usize;
    let cp = emit_call(&mut w, &mut cur, true, 2, &[c_op_cpid]);
    for sig in [c_i0, c_i1] {
        for &col in &c_cols {
            let v = emit_call(&mut w, &mut cur, true, 3, &[c_op_li, sig, c_i0, col, cp]);
            let _ = emit_call(&mut w, &mut cur, false, 4, &[c_op_so, sig, c_i0, col, v]);
        }
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    // Function 1: patch_const (constants start at 18)
    let pfb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let pfcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let p_op_locp = 18usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_LOAD_OUTPUT_CONTROL_POINT))],
    );
    let p_op_spc = 19usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_STORE_PATCH_CONSTANT))],
    );
    let p_i0 = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let p_i1 = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let p_i2 = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let p_cols = [23usize, 24, 25, 26];
    for c in 0..4 {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(c)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // float
    let p_f2 = 27usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(2.0f32.to_bits())]);
    w.end_subblock(4, pfcb);

    let mut pcur = 28usize;
    for row in [p_i0, p_i1, p_i2] {
        let _ = emit_call(
            &mut w,
            &mut pcur,
            false,
            6,
            &[p_op_spc, p_i0, row, p_cols[0], p_f2],
        );
    }
    let _ = emit_call(
        &mut w,
        &mut pcur,
        false,
        6,
        &[p_op_spc, p_i1, p_i0, p_cols[0], p_f2],
    );
    for &col in &p_cols {
        let cp0_tc = emit_call(
            &mut w,
            &mut pcur,
            true,
            5,
            &[p_op_locp, p_i1, p_i0, col, p_i0],
        );
        let _ = emit_call(
            &mut w,
            &mut pcur,
            false,
            6,
            &[p_op_spc, p_i2, p_i0, col, cp0_tc],
        );
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, pfb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Hull, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Binary LLVM bitcode DXIL `ds_6_5` (triangles, 3 control points):
/// Barycentrically blends `SV_Position` from all 3 output control points, adds outward +X bulge
/// `4.0 * v * w * 0.6` along edge v1-v2 (only visible when tessFactor >= 2.0 actually subdivides),
/// and forwards `PATCHDATA` via `DXOP_LOAD_PATCH_CONSTANT` to PS at `TEXCOORD0`.
fn build_ds65_tri_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[9]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 3]); // 5: domainLocation.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 6: loadOutputControlPoint
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3]); // 7: loadPatchConstant
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 8: storeOutput.f32
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 1: domainLocation.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 2: loadOutputControlPoint.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 3: loadPatchConstant.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 4: storeOutput.f32

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "main"),
        (1, "dx.op.domainLocation.f32"),
        (2, "dx.op.loadOutputControlPoint.f32"),
        (3, "dx.op.loadPatchConstant.f32"),
        (4, "dx.op.storeOutput.f32"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    // Value ids: 5=0, 6=1, 7=2, 8=3, 9=4, 10=5, 11=6, 12=9(f32), 13=25(TessFactor)
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    for v in [0i64, 1, 2, 3, 4, 5, 6, 9, 25] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
    }
    w.end_subblock(4, cb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut next_md = 0u64;
    let md_stage = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "ds");
    next_md += 1;
    let md_maj = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[2, 11]); // 6
    next_md += 1;
    let md_min = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // 5
    next_md += 1;
    let md_sm = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage + 1, md_maj + 1, md_min + 1]);
    next_md += 1;
    let md_ep_name = next_md;
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    next_md += 1;
    let md_ep_fn = next_md;
    w.write_unabbrev(4, METADATA_VALUE, &[4, 0]);
    next_md += 1;

    let in_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        5,
        "SV_Position",
        12,
        8,
        5,
        5,
        6,
        9,
        5,
        5,
    );
    let in_tc = emit_sig_md(&mut w, &mut next_md, 6, "TEXCOORD", 12, 5, 5, 5, 6, 9, 6, 5);
    let out_pos = emit_sig_md(
        &mut w,
        &mut next_md,
        5,
        "SV_Position",
        12,
        8,
        5,
        5,
        6,
        9,
        5,
        5,
    );
    let out_col = emit_sig_md(&mut w, &mut next_md, 6, "TEXCOORD", 12, 5, 5, 5, 6, 9, 6, 5);
    let pc_outer = emit_sig_md(
        &mut w,
        &mut next_md,
        5,
        "SV_TessFactor",
        12,
        13,
        5,
        5,
        8,
        6,
        5,
        5,
    );
    let pc_data = emit_sig_md(
        &mut w,
        &mut next_md,
        6,
        "PATCHDATA",
        12,
        5,
        5,
        5,
        6,
        9,
        7,
        5,
    );

    let md_in_list = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[in_pos, in_tc]);
    next_md += 1;
    let md_out_list = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[out_pos, out_col]);
    next_md += 1;
    let md_pc_list = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[pc_outer, pc_data]);
    next_md += 1;
    let md_sigs = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_in_list + 1, md_out_list + 1, md_pc_list + 1],
    );
    next_md += 1;

    let mk_md_i = |w: &mut BitcodeWriter, next_md: &mut u64, val_id: u64| -> u64 {
        let id = *next_md;
        w.write_unabbrev(4, METADATA_VALUE, &[2, val_id]);
        *next_md += 1;
        id + 1
    };
    let ds_tag = mk_md_i(&mut w, &mut next_md, 7); // tag 2
    let ds_dom = mk_md_i(&mut w, &mut next_md, 7); // 2 (tri)
    let ds_cp = mk_md_i(&mut w, &mut next_md, 8); // 3
    let md_ds_state = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[ds_dom, ds_cp]);
    next_md += 1;
    let md_props = next_md;
    w.write_unabbrev(4, METADATA_NODE, &[ds_tag, md_ds_state + 1]);
    next_md += 1;
    let md_ep = next_md;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_ep_fn + 1, md_ep_name + 1, md_sigs + 1, 0, md_props + 1],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);

    // Function constants start at 14
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_op_dom = 14usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_DOMAIN_LOCATION))],
    );
    let c_op_locp = 15usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_LOAD_OUTPUT_CONTROL_POINT))],
    );
    let c_op_lpc = 16usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_LOAD_PATCH_CONSTANT))],
    );
    let c_op_so = 17usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_STORE_OUTPUT))],
    );
    let c_i0 = 18usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_i2 = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let c_cols = [21usize, 22, 23, 24];
    for c in 0..4 {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(c)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // float
    let c_f24 = 25usize; // 4.0 * 0.6 = 2.4
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(2.4f32.to_bits())]);
    w.end_subblock(4, fcb);

    let mut cur = 26usize;
    let u = emit_call(&mut w, &mut cur, true, 1, &[c_op_dom, c_cols[0]]);
    let v = emit_call(&mut w, &mut cur, true, 1, &[c_op_dom, c_cols[1]]);
    let w_bary = emit_call(&mut w, &mut cur, true, 1, &[c_op_dom, c_cols[2]]);
    let vw = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, v), rel(cur, w_bary), BINOP_MUL],
    );
    cur += 1;
    let bulge = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, vw), rel(cur, c_f24), BINOP_MUL],
    );
    cur += 1;

    for (ci, &col) in c_cols.iter().enumerate() {
        let p0 = emit_call(
            &mut w,
            &mut cur,
            true,
            2,
            &[c_op_locp, c_i0, c_i0, col, c_i0],
        );
        let p1 = emit_call(
            &mut w,
            &mut cur,
            true,
            2,
            &[c_op_locp, c_i0, c_i0, col, c_i1],
        );
        let p2 = emit_call(
            &mut w,
            &mut cur,
            true,
            2,
            &[c_op_locp, c_i0, c_i0, col, c_i2],
        );
        let t0 = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, p0), rel(cur, u), BINOP_MUL],
        );
        cur += 1;
        let t1 = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, p1), rel(cur, v), BINOP_MUL],
        );
        cur += 1;
        let t2 = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, p2), rel(cur, w_bary), BINOP_MUL],
        );
        cur += 1;
        let s01 = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, t0), rel(cur, t1), BINOP_ADD],
        );
        cur += 1;
        let s012 = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, s01), rel(cur, t2), BINOP_ADD],
        );
        cur += 1;
        let out_val = if ci == 0 {
            let b = cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, s012), rel(cur, bulge), BINOP_ADD],
            );
            cur += 1;
            b
        } else {
            s012
        };
        let _ = emit_call(
            &mut w,
            &mut cur,
            false,
            4,
            &[c_op_so, c_i0, c_i0, col, out_val],
        );
    }
    for &col in &c_cols {
        let pd = emit_call(&mut w, &mut cur, true, 3, &[c_op_lpc, c_i1, c_i0, col]);
        let _ = emit_call(&mut w, &mut cur, false, 4, &[c_op_so, c_i1, c_i0, col, pd]);
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Domain, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

// ============================================================================
// Test 3: Binary DXIL gs_6_5 + hs_6_5 + ds_6_5 Live GPU E2E
// ============================================================================

#[test]
fn entry428_binary_dxil_gs65_hs65_ds65_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("dxil_gs_tess") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = W * 4;
    const RB_SZ: usize = (PITCH * H) as usize;

    let mut ran_gs = false;
    let mut ran_tess = false;

    // Part A: Binary DXIL gs_6_5 instanced expansion
    if env.supports_gs {
        let gs_dxbc = build_gs65_instanced_dxbc();
        let (gs_compiled, _) = compile_dxil_to_spirv(
            &gs_dxbc,
            "e428_gs65_instanced",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile binary gs_6_5 DXIL");
        validate_spirv(&gs_compiled.spirv.words).expect("pre-opt validate gs_6_5");
        let (gs_spv, _) =
            optimize_spirv_with_stats(gs_compiled.spirv.words).expect("optimize gs_6_5");
        validate_spirv(&gs_spv).expect("post-opt validate gs_6_5");

        let gs_vs_rect = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2(-1.0, -1.0);
    if (vid == 1u) { p = float2(0.0, -1.0); }
    else if (vid == 2u) { p = float2(-1.0, 1.0); }
    return float4(p, 0.0, 1.0);
}
"#;
        let gs_ps = r#"
struct PSIn { float4 pos : SV_Position; float4 col : TEXCOORD0; };
float4 main(PSIn pin) : SV_Target0 { return pin.col; }
"#;
        let (vs_spv, vs_b) = compile_hlsl_stage(
            "e428_gs_vs",
            gs_vs_rect,
            "main",
            "vs_6_5",
            ShaderStage::Vertex,
            0,
        );
        let (ps_spv, ps_b) = compile_hlsl_stage(
            "e428_gs_ps",
            gs_ps,
            "main",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let mut pso = default_gfx_pso(
            428_301,
            vs_spv,
            ps_spv,
            merge_bindings(&[&vs_b, &ps_b]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        pso.gs_spirv = Some(gs_spv);

        let resources = vec![
            tex2d_rtv_spec(428_310, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
            buf_spec(428_311, RB_SZ as u64, false, true),
        ];
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: 428_310,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 1.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(428_310, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 428_301,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 428_311,
                dst_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                src_tex_id: 428_310,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let out = env
            .exec
            .execute_batch(
                &resources,
                &[],
                &[(428_311, RB_SZ)],
                &[pso],
                &[],
                &cmds,
                None,
            )
            .expect("entry428 gs_6_5 execute_batch");
        let rb = find_rb(&out.readback_buffers, 428_311);
        // D3D12-to-Vulkan Y-up viewport (64x64):
        // Instance 0 triangle: (-1,-1), (0,-1), (-1,1) -> bottom-left half covers pixel (8, 56) in red
        // Instance 1 triangle: (0,-1), (1,-1), (0,1) -> bottom-right half covers pixel (40, 56) in green
        // Background top-center pixel (28, 8) stays blue
        assert_eq!(
            read_rgba8(rb, PITCH as usize, 8, 56),
            [255, 0, 0, 255],
            "gs inst 0 red"
        );
        assert_eq!(
            read_rgba8(rb, PITCH as usize, 40, 56),
            [0, 255, 0, 255],
            "gs inst 1 green"
        );
        assert_eq!(
            read_rgba8(rb, PITCH as usize, 28, 8),
            [0, 0, 255, 255],
            "gs bg blue"
        );
        ran_gs = true;
    }

    // Part B: Binary DXIL hs_6_5 + ds_6_5 triangle tessellation
    if env.supports_tess {
        let hs_dxbc = build_hs65_tri_dxbc();
        let (hs_compiled, _) = compile_dxil_to_spirv(
            &hs_dxbc,
            "e428_hs65_tri",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile binary hs_6_5 DXIL");
        validate_spirv(&hs_compiled.spirv.words).expect("pre-opt validate hs_6_5");
        let (hs_spv, _) =
            optimize_spirv_with_stats(hs_compiled.spirv.words).expect("optimize hs_6_5");
        validate_spirv(&hs_spv).expect("post-opt validate hs_6_5");

        let ds_dxbc = build_ds65_tri_dxbc();
        let (ds_compiled, _) = compile_dxil_to_spirv(
            &ds_dxbc,
            "e428_ds65_tri",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile binary ds_6_5 DXIL");
        validate_spirv(&ds_compiled.spirv.words).expect("pre-opt validate ds_6_5");
        let (ds_spv, _) =
            optimize_spirv_with_stats(ds_compiled.spirv.words).expect("optimize ds_6_5");
        validate_spirv(&ds_spv).expect("post-opt validate ds_6_5");

        // Control points: v0=(-0.8,-0.8), v1=(0.0,-0.8), v2=(0.0,0.8)
        // Base triangle lies entirely in x <= 0.0.
        // With tessFactor = 2.0, midpoint on v1-v2 bulges outward to x = +0.6!
        // Color at CP0 is exact RGBA8 (64, 128, 191, 255) = (64/255, 128/255, 191/255, 1.0).
        let tess_vs = r#"
struct CP { float4 pos : SV_Position; float4 col : TEXCOORD0; };
CP main(uint vid : SV_VertexID) {
    CP o;
    float2 p = float2(-0.8, -0.8);
    if (vid == 1u) { p = float2(0.0, -0.8); }
    else if (vid == 2u) { p = float2(0.0, 0.8); }
    o.pos = float4(p, 0.0, 1.0);
    o.col = float4(64.0 / 255.0, 128.0 / 255.0, 191.0 / 255.0, 1.0);
    return o;
}
"#;
        let tess_ps = r#"
struct PSIn { float4 pos : SV_Position; float4 col : TEXCOORD0; };
float4 main(PSIn pin) : SV_Target0 { return pin.col; }
"#;
        let (vs_spv, vs_b) = compile_hlsl_stage(
            "e428_tess_vs",
            tess_vs,
            "main",
            "vs_6_5",
            ShaderStage::Vertex,
            0,
        );
        let (ps_spv, ps_b) = compile_hlsl_stage(
            "e428_tess_ps",
            tess_ps,
            "main",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let pso = default_gfx_pso(
            428_302,
            vs_spv,
            ps_spv,
            merge_bindings(&[&vs_b, &ps_b]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        env.exec
            .set_graphics_pso_tessellation(428_302, hs_spv, ds_spv, 3);

        let resources = vec![
            tex2d_rtv_spec(428_320, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
            buf_spec(428_321, RB_SZ as u64, false, true),
        ];
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: 428_320,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 1.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_3_CONTROL_POINT_PATCHLIST),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(428_320, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 428_302,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 428_321,
                dst_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                src_tex_id: 428_320,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let out = env
            .exec
            .execute_batch(
                &resources,
                &[],
                &[(428_321, RB_SZ)],
                &[pso],
                &[],
                &cmds,
                None,
            )
            .expect("entry428 hs_6_5+ds_6_5 execute_batch");
        let rb = find_rb(&out.readback_buffers, 428_321);
        // Pixel (42, 32) corresponds to NDC x = +0.328, y = 0.0 (OUTSIDE un-tessellated triangle,
        // INSIDE the tessFactor=2.0 outward bulge!).
        // Color must match PATCHDATA read from Hull output control point 0: [64, 128, 191, 255].
        let got_bulge = read_rgba8(rb, PITCH as usize, 42, 32);
        let got_bg = read_rgba8(rb, PITCH as usize, 60, 4);
        assert_eq!(got_bulge, [64, 128, 191, 255], "tess bulge PATCHDATA color");
        assert_eq!(got_bg, [0, 0, 255, 255], "tess bg blue");
        ran_tess = true;
    }

    eprintln!(
        "[entry428] test3 PASS on `{}` (gs_6_5={} + hs_6_5+ds_6_5={}): pixel-exact",
        env.info.device_name, ran_gs, ran_tess
    );
}

// ============================================================================
// Test 4: Exact PIPELINE_STATISTICS + Timestamp Calibration +
//         GPU-Driven SetPredication (Draw + Dispatch) Live GPU E2E
// ============================================================================

#[test]
fn entry428_pipeline_stats_timestamps_and_predication_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("queries_pred") else {
        return;
    };

    const W: u32 = 16;
    const H: u32 = 16;
    const PITCH: u32 = 256;
    const RB_IMG: usize = (PITCH * H) as usize;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e428_q_vs",
        FULLSCREEN_TRI_VS,
        "main",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e428_q_ps",
        SOLID_COLOR_PS,
        "main",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let ps_cb = find_binding(&ps_b, 0, 0);
    let gfx_pso = default_gfx_pso(
        428_401,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_b, &ps_b]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    // CS that writes predicate values [0, 1, 0, 1] into pred_buf (GPU-driven!)
    let pred_gen_hlsl = r#"
RWStructuredBuffer<uint> gPred : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    gPred[tid.x] = tid.x & 1u;
}
"#;
    let (pred_gen_spv, pred_gen_b) = compile_hlsl_stage(
        "e428_pred_gen",
        pred_gen_hlsl,
        "main",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let pred_gen_uav = find_binding(&pred_gen_b, 4, 0);
    let pred_gen_pso = D3d12ExecComputePsoSpec {
        id: 428_402,
        cs_spirv: pred_gen_spv,
        bindings: pred_gen_b,
    };

    // CS stats + predication target writer: 8 * 4 = 32 threads per group.
    let writer_hlsl = r#"
cbuffer WriteCB : register(b0) { uint4 gVal; };
RWStructuredBuffer<uint> gOut : register(u0);
[numthreads(8, 4, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x == 0u && tid.y == 0u) {
        gOut[0] = gVal.x;
    }
}
"#;
    let (writer_spv, writer_b) = compile_hlsl_stage(
        "e428_writer_cs",
        writer_hlsl,
        "main",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let writer_cb = find_binding(&writer_b, 0, 0);
    let writer_uav = find_binding(&writer_b, 4, 0);
    let writer_pso = D3d12ExecComputePsoSpec {
        id: 428_403,
        cs_spirv: writer_spv,
        bindings: writer_b,
    };

    const ID_RT: u64 = 428_410;
    const ID_CB_GREEN: u64 = 428_411;
    const ID_CB_YELLOW: u64 = 428_412;
    const ID_CB_VAL_A: u64 = 428_413;
    const ID_CB_VAL_B: u64 = 428_414;
    const ID_CB_VAL_C: u64 = 428_415;
    const ID_PRED_BUF: u64 = 428_416;
    const ID_STATS_RB: u64 = 428_417;
    const ID_TS_RB: u64 = 428_418;
    const ID_RB_DRAW_EQ0_SKIP: u64 = 428_420;
    const ID_RB_DRAW_EQ0_RUN: u64 = 428_421;
    const ID_RB_DRAW_NE0_SKIP: u64 = 428_422;
    const ID_RB_DRAW_NE0_RUN: u64 = 428_423;
    const ID_CS_EQ0_SKIP: u64 = 428_430;
    const ID_CS_EQ0_RUN: u64 = 428_431;
    const ID_CS_NE0_SKIP: u64 = 428_432;
    const ID_CS_NE0_RUN: u64 = 428_433;
    const ID_CS_UNPRED: u64 = 428_434;
    const ID_CS_STATS_OUT: u64 = 428_435;
    const ID_SENTINEL: u64 = 428_436;

    const QH_STATS: u64 = 428_450;
    const QH_TS: u64 = 428_451;

    let has_stats = env.supports_pipeline_stats;
    if has_stats {
        env.exec
            .create_query_heap(QH_STATS, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 2)
            .expect("create stats query heap");
    }
    let ts_bits = env
        .exec
        .queue_timestamp_valid_bits(D3d12ExecQueueKind::Direct);
    let ts_freq = env.exec.timestamp_frequency(D3d12ExecQueueKind::Direct);
    let ts_period_ns = env
        .exec
        .vulkan_device()
        .adapter_info()
        .timestamp_period_ns();
    if ts_bits > 0 {
        env.exec
            .create_query_heap(QH_TS, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 3)
            .expect("create ts query heap");
    }

    let cb_green = f32s_to_bytes(&[0.0, 1.0, 0.0, 1.0]);
    let cb_yellow = f32s_to_bytes(&[1.0, 1.0, 0.0, 1.0]);
    let cb_val_a = u32s_to_bytes(&[0xCAFE_BABE, 0, 0, 0]);
    let cb_val_b = u32s_to_bytes(&[0x1234_5678, 0, 0, 0]);
    let cb_val_c = u32s_to_bytes(&[0x8765_4321, 0, 0, 0]);
    let sentinel = u32s_to_bytes(&[0xDEAD_BEEF, 0, 0, 0]);

    let resources = vec![
        tex2d_rtv_spec(ID_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(ID_CB_GREEN, 256, true, false),
        buf_spec(ID_CB_YELLOW, 256, true, false),
        buf_spec(ID_CB_VAL_A, 256, true, false),
        buf_spec(ID_CB_VAL_B, 256, true, false),
        buf_spec(ID_CB_VAL_C, 256, true, false),
        buf_spec(ID_SENTINEL, 16, true, false),
        buf_spec(ID_PRED_BUF, 64, false, true),
        buf_spec(
            ID_STATS_RB,
            D3D12_PIPELINE_STATISTICS_STRIDE_BYTES * 2,
            false,
            true,
        ),
        buf_spec(ID_TS_RB, 32, false, true),
        buf_spec(ID_RB_DRAW_EQ0_SKIP, RB_IMG as u64, false, true),
        buf_spec(ID_RB_DRAW_EQ0_RUN, RB_IMG as u64, false, true),
        buf_spec(ID_RB_DRAW_NE0_SKIP, RB_IMG as u64, false, true),
        buf_spec(ID_RB_DRAW_NE0_RUN, RB_IMG as u64, false, true),
        buf_spec(ID_CS_EQ0_SKIP, 16, false, true),
        buf_spec(ID_CS_EQ0_RUN, 16, false, true),
        buf_spec(ID_CS_NE0_SKIP, 16, false, true),
        buf_spec(ID_CS_NE0_RUN, 16, false, true),
        buf_spec(ID_CS_UNPRED, 16, false, true),
        buf_spec(ID_CS_STATS_OUT, 16, false, true),
    ];

    let mut cmds = Vec::new();
    // Seed sentinel value into all CS predication output buffers via GPU CopyBufferRegion
    for id in [
        ID_CS_EQ0_SKIP,
        ID_CS_EQ0_RUN,
        ID_CS_NE0_SKIP,
        ID_CS_NE0_RUN,
        ID_CS_UNPRED,
    ] {
        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: id,
            dst_offset: 0,
            src_id: ID_SENTINEL,
            src_offset: 0,
            num_bytes: 16,
        });
    }
    // GPU-driven predicate generation: writes [0, 1, 0, 1] into ID_PRED_BUF
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: pred_gen_pso.id,
        bindings: vec![slot_sb(
            pred_gen_uav,
            SHADER_STAGE_COMPUTE_BIT,
            ID_PRED_BUF,
            64,
        )],
        x: 1,
        y: 1,
        z: 1,
    });

    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 0,
        });
    }

    // Graphics pipeline statistics: 16x16 fullscreen triangle (3 verts, 1 tri, 256 pixels, zero interior diagonal helpers)
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ID_RT,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 1.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0, 0, W as i32, H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST));
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
        dsv: None,
    });
    if has_stats {
        cmds.push(D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        });
    }
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: gfx_pso.id,
        bindings: vec![slot_ub(ps_cb, SHADER_STAGE_FRAGMENT_BIT, ID_CB_GREEN, 256)],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    if has_stats {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        });
    }
    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 1,
        });
    }

    // Compute pipeline statistics: Dispatch(4, 2, 1) * [numthreads(8, 4, 1)] = 256 CSInvocations
    if has_stats {
        cmds.push(D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 1,
        });
    }
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: writer_pso.id,
        bindings: vec![
            slot_ub(writer_cb, SHADER_STAGE_COMPUTE_BIT, ID_CB_VAL_A, 256),
            slot_sb(writer_uav, SHADER_STAGE_COMPUTE_BIT, ID_CS_STATS_OUT, 16),
        ],
        x: 4,
        y: 2,
        z: 1,
    });
    if has_stats {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 1,
        });
    }
    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 2,
        });
    }

    // GPU-driven SetPredication tests (if conditionalRendering supported)
    let pred_cases = [
        (
            0u64,
            D3D12_PREDICATION_OP_EQUAL_ZERO,
            ID_CB_GREEN,
            ID_RB_DRAW_EQ0_SKIP,
            ID_CB_VAL_A,
            ID_CS_EQ0_SKIP,
        ),
        (
            4u64,
            D3D12_PREDICATION_OP_EQUAL_ZERO,
            ID_CB_GREEN,
            ID_RB_DRAW_EQ0_RUN,
            ID_CB_VAL_A,
            ID_CS_EQ0_RUN,
        ),
        (
            4u64,
            D3D12_PREDICATION_OP_NOT_EQUAL_ZERO,
            ID_CB_YELLOW,
            ID_RB_DRAW_NE0_SKIP,
            ID_CB_VAL_B,
            ID_CS_NE0_SKIP,
        ),
        (
            0u64,
            D3D12_PREDICATION_OP_NOT_EQUAL_ZERO,
            ID_CB_YELLOW,
            ID_RB_DRAW_NE0_RUN,
            ID_CB_VAL_B,
            ID_CS_NE0_RUN,
        ),
    ];
    if env.supports_cond {
        for &(off, op, cb_col, rb_img_id, cb_val, cs_out_id) in &pred_cases {
            cmds.push(D3d12ExecCommand::ClearRtv {
                resource_id: ID_RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 1.0, 1.0],
                rects: Vec::new(),
            });
            cmds.push(D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
                dsv: None,
            });
            cmds.push(D3d12ExecCommand::SetPredication {
                buffer_res_id: ID_PRED_BUF,
                offset: off,
                op,
            });
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: gfx_pso.id,
                bindings: vec![slot_ub(ps_cb, SHADER_STAGE_FRAGMENT_BIT, cb_col, 256)],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
            cmds.push(D3d12ExecCommand::Dispatch {
                pso_id: writer_pso.id,
                bindings: vec![
                    slot_ub(writer_cb, SHADER_STAGE_COMPUTE_BIT, cb_val, 256),
                    slot_sb(writer_uav, SHADER_STAGE_COMPUTE_BIT, cs_out_id, 16),
                ],
                x: 1,
                y: 1,
                z: 1,
            });
            cmds.push(D3d12ExecCommand::SetPredication {
                buffer_res_id: 0,
                offset: 0,
                op: 0,
            });
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_img_id,
                dst_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                src_tex_id: ID_RT,
                src_mip: 0,
                src_array_slice: 0,
            });
        }
        // After disabling predication, dispatch must run unconditionally.
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: writer_pso.id,
            bindings: vec![
                slot_ub(writer_cb, SHADER_STAGE_COMPUTE_BIT, ID_CB_VAL_C, 256),
                slot_sb(writer_uav, SHADER_STAGE_COMPUTE_BIT, ID_CS_UNPRED, 16),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    if has_stats {
        cmds.push(D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_STATS,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            start_index: 0,
            num_queries: 2,
            dst_res_id: ID_STATS_RB,
            aligned_dst_offset: 0,
        });
    }
    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            start_index: 0,
            num_queries: 3,
            dst_res_id: ID_TS_RB,
            aligned_dst_offset: 0,
        });
    }

    let uploads = vec![
        (ID_CB_GREEN, cb_green.as_slice()),
        (ID_CB_YELLOW, cb_yellow.as_slice()),
        (ID_CB_VAL_A, cb_val_a.as_slice()),
        (ID_CB_VAL_B, cb_val_b.as_slice()),
        (ID_CB_VAL_C, cb_val_c.as_slice()),
        (ID_SENTINEL, sentinel.as_slice()),
    ];
    let readbacks = vec![
        (ID_PRED_BUF, 64usize),
        (
            ID_STATS_RB,
            (D3D12_PIPELINE_STATISTICS_STRIDE_BYTES * 2) as usize,
        ),
        (ID_TS_RB, 32usize),
        (ID_RB_DRAW_EQ0_SKIP, RB_IMG),
        (ID_RB_DRAW_EQ0_RUN, RB_IMG),
        (ID_RB_DRAW_NE0_SKIP, RB_IMG),
        (ID_RB_DRAW_NE0_RUN, RB_IMG),
        (ID_CS_EQ0_SKIP, 16usize),
        (ID_CS_EQ0_RUN, 16usize),
        (ID_CS_NE0_SKIP, 16usize),
        (ID_CS_NE0_RUN, 16usize),
        (ID_CS_UNPRED, 16usize),
    ];

    let out = env
        .exec
        .execute_batch(
            &resources,
            &uploads,
            &readbacks,
            &[gfx_pso],
            &[pred_gen_pso, writer_pso],
            &cmds,
            None,
        )
        .expect("entry428 test4 execute_batch");

    let pred_vals = read_u32_vec(find_rb(&out.readback_buffers, ID_PRED_BUF), 4);
    assert_eq!(
        pred_vals,
        vec![0, 1, 0, 1],
        "GPU-generated predicate buffer"
    );

    if has_stats {
        let stats = read_u64_vec(find_rb(&out.readback_buffers, ID_STATS_RB), 22);
        // Slot 0 (gfx draw: 3 verts, 1 tri, 16x16=256 pixels)
        assert_eq!(stats[0], 3, "IAVertices exact");
        assert_eq!(stats[1], 1, "IAPrimitives exact");
        assert_eq!(stats[2], 3, "VSInvocations exact");
        assert_eq!(stats[7], 256, "PSInvocations exact for 16x16 triangle");
        // Slot 1 (compute dispatch: 4*2*1 groups * 8*4*1 threads = 256 CSInvocations)
        assert_eq!(stats[11 + 10], 256, "CSInvocations exact");
        eprintln!(
            "[entry428] stats on `{}`: IA_V={} IA_P={} VS={} PS={} CS={}",
            env.info.device_name,
            stats[0],
            stats[1],
            stats[2],
            stats[7],
            stats[11 + 10]
        );
    }

    if ts_bits > 0 {
        let ts = read_u64_vec(find_rb(&out.readback_buffers, ID_TS_RB), 3);
        let mask = valid_timestamp_mask(ts_bits);
        assert_eq!(ts[0] & !mask, 0, "t0 fits valid_timestamp_mask");
        assert_eq!(ts[1] & !mask, 0, "t1 fits valid_timestamp_mask");
        assert_eq!(ts[2] & !mask, 0, "t2 fits valid_timestamp_mask");
        let d01 = timestamp_delta_ticks(ts[0], ts[1], ts_bits);
        let d12 = timestamp_delta_ticks(ts[1], ts[2], ts_bits);
        let d02 = timestamp_delta_ticks(ts[0], ts[2], ts_bits);
        assert_eq!(
            d02,
            d01.wrapping_add(d12) & mask,
            "timestamp deltas additive"
        );
        let ms02 = ticks_to_ms(ts[0], ts[2], ts_freq, ts_bits);
        let ns02 = ticks_to_ns(ts[0], ts[2], ts_period_ns, ts_bits);
        assert!(
            ms02 >= 0.0 && ns02 >= 0.0,
            "calibrated timestamps non-negative"
        );
        assert!(ts_freq > 0, "timestamp frequency > 0");
        eprintln!(
            "[entry428] timestamps on `{}`: bits={} freq={}Hz period={}ns d01={} d12={} total={:.4}ms",
            env.info.device_name, ts_bits, ts_freq, ts_period_ns, d01, d12, ms02
        );
    }

    if env.supports_cond {
        let px = |id: u64| read_rgba8(find_rb(&out.readback_buffers, id), PITCH as usize, 8, 8);
        let u0 = |id: u64| read_u32_vec(find_rb(&out.readback_buffers, id), 1)[0];

        assert_eq!(
            px(ID_RB_DRAW_EQ0_SKIP),
            [0, 0, 255, 255],
            "draw EQ0 val=0 must skip"
        );
        assert_eq!(
            px(ID_RB_DRAW_EQ0_RUN),
            [0, 255, 0, 255],
            "draw EQ0 val=1 must run"
        );
        assert_eq!(
            px(ID_RB_DRAW_NE0_SKIP),
            [0, 0, 255, 255],
            "draw NE0 val=1 must skip"
        );
        assert_eq!(
            px(ID_RB_DRAW_NE0_RUN),
            [255, 255, 0, 255],
            "draw NE0 val=0 must run"
        );

        assert_eq!(
            u0(ID_CS_EQ0_SKIP),
            0xDEAD_BEEF,
            "dispatch EQ0 val=0 must skip"
        );
        assert_eq!(
            u0(ID_CS_EQ0_RUN),
            0xCAFE_BABE,
            "dispatch EQ0 val=1 must run"
        );
        assert_eq!(
            u0(ID_CS_NE0_SKIP),
            0xDEAD_BEEF,
            "dispatch NE0 val=1 must skip"
        );
        assert_eq!(
            u0(ID_CS_NE0_RUN),
            0x1234_5678,
            "dispatch NE0 val=0 must run"
        );
        assert_eq!(
            u0(ID_CS_UNPRED),
            0x8765_4321,
            "unpredicated dispatch must run"
        );
    }

    eprintln!(
        "[entry428] test4 PASS on `{}` (stats={} ts_bits={} cond={})",
        env.info.device_name, has_stats, ts_bits, env.supports_cond
    );
}
