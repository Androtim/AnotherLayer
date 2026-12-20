//! Entry #373: Live Vulkan GPU E2E verification for Entry #366 and Entry #371
//! HLSL compiler features through the pure-Rust
//! HLSL -> DXBC -> SPIR-V -> `spv_opt` -> `D3d12VkExecutor` pipeline:
//! 1. `groupshared` structs and 2D/nested arrays with dynamic indexing plus all
//!    9 `Interlocked*` operations (`Add`, `Min`, `Max`, `And`, `Or`, `Xor`,
//!    `Exchange`, `CompareExchange`, `CompareStore`) across `groupshared`,
//!    `RWByteAddressBuffer`, and `RWStructuredBuffer` (including single-lane
//!    vector swizzle atomics) with exact readback.
//! 2. SM 6.x Wave and Quad intrinsics live on GPU: `WaveGetLaneCount`,
//!    `WaveGetLaneIndex`, `WaveIsFirstLane`, `WaveActiveAllTrue`,
//!    `WaveActiveAnyTrue`, `WaveActiveBallot`, `WaveActiveSum`, `WaveActiveMin`,
//!    `WaveActiveMax`, `WaveActiveBitOr`, `WavePrefixSum`, `WaveReadLaneFirst`,
//!    `QuadReadAcrossX`, `QuadReadAcrossY`, and `QuadReadAcrossDiagonal`
//!    (portable across NVIDIA 32-lane warps and Mesa Lavapipe 8-lane/4-lane
//!    subgroups).
//! 3. `Texture2DMS<float4>` 4x MSAA custom pixel and compute resolve via
//!    `Load(pos, sampleIdx)` and `GetDimensions(w, h, numSamples)`.
//! 4. `Buffer<uint>` / `RWBuffer<uint>` / `RWBuffer<int>` typed buffer loads,
//!    subscript reads/writes, `GetDimensions` (including swizzled out-arg), and
//!    `InterlockedAdd` / `InterlockedMin` / `InterlockedOr` atomics.
//! 5. `AppendStructuredBuffer` / `ConsumeStructuredBuffer` live counter
//!    roundtrip with brace initializer list `Append({ ... })`.
//! 6. SM 6.2 `ByteAddressBuffer.Load<T>` and `RWByteAddressBuffer.Load<T>` /
//!    `Store<T>` across scalar, vector, `double`, matrix, fixed array, and
//!    nested struct types with bit-exact IEEE-754 readback.
//!
//! All live GPU tests skip gracefully when no Vulkan adapter is available.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R32_SINT: u32 = 43;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry373_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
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

fn to_exec_bindings(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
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

fn try_create_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry373 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry373] {label}: adapter=`{}` vendor=0x{:04x}",
        info.device_name, info.vendor_id,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir))
}

struct CompiledStage {
    spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
}

fn compile_hlsl_stage_opt(label: &str, hlsl: &str, entry: &str, target: &str) -> CompiledStage {
    let dxbc = compile_hlsl_to_dxbc(
        hlsl,
        &HlslCompileOptions {
            source_name: &format!("{label}.hlsl"),
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed ({label} {entry} {target}): {e}\n---\n{hlsl}"));

    let (compiled, _) =
        compile_dxbc_to_spirv(&dxbc, label, WaveTarget::Wave32, None, (0, 0, 0), None)
            .unwrap_or_else(|e| panic!("DXBC->SPIR-V failed ({label}): {e:?}\n---\n{hlsl}"));

    let raw = compiled.spirv.words;
    validate_spirv(&raw).unwrap_or_else(|e| panic!("validate_spirv(raw) failed ({label}): {e:?}"));
    let (opt, _) = optimize_spirv_with_stats(raw)
        .unwrap_or_else(|e| panic!("spv_opt failed ({label}): {e:?}"));
    validate_spirv(&opt).unwrap_or_else(|e| panic!("validate_spirv(opt) failed ({label}): {e:?}"));

    let vs_inputs = compiled
        .input_signature
        .iter()
        .map(|s| (s.semantic_name.clone(), s.semantic_index, s.register))
        .collect();
    CompiledStage {
        spirv: opt,
        bindings: to_exec_bindings(&compiled.bindings),
        vs_inputs,
    }
}

fn buf_spec(id: u64, size_bytes: u64) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes,
            is_upload: true,
            is_readback: true,
        },
        placed_heap: None,
    }
}

fn storage_slot(
    stages: u32,
    b: D3d12ExecShaderBindingSpec,
    resource_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn texel_slot(
    stages: u32,
    b: D3d12ExecShaderBindingSpec,
    resource_id: u64,
    dxgi_format: u32,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::TexelBuffer {
            resource_id,
            dxgi_format,
            offset: 0,
            size,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn run_batch(
    exec: &mut D3d12VkExecutor,
    resources: &[D3d12ExecResourceSpec],
    uploads: &[(u64, &[u8])],
    readback_targets: &[(u64, usize)],
    gfx_psos: &[D3d12ExecGraphicsPsoSpec],
    cmp_psos: &[D3d12ExecComputePsoSpec],
    cmds: &[D3d12ExecCommand],
    label: &str,
) -> Vec<(u64, Vec<u8>)> {
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Direct,
        resources,
        uploads,
        readback_targets,
        gfx_psos,
        cmp_psos,
        cmds,
        &[],
        &[],
        true,
        None,
    )
    .unwrap_or_else(|e| panic!("{label} failed: {e:?}"))
    .readback_buffers
}

fn find_readback(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback for resource {id}"))
}

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "unaligned u32 readback");
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32_slice_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn find_uav_counter_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    find_binding(bindings, 9, register)
}

fn default_gfx_pso(
    id: u64,
    vs: CompiledStage,
    ps: CompiledStage,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: vs.spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps.spirv),
        bindings,
        vs_inputs: vs.vs_inputs,
        input_elements,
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

#[test]
fn entry373_groupshared_and_all_9_interlocked_ops_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("groupshared_interlocked") else {
        return;
    };

    let hlsl = r#"
struct GsBucket {
    uint counts[4];
    uint4 flags;
};

struct SbufRec {
    uint arr[2];
    uint4 vecu;
};

groupshared GsBucket g_buckets[2];
groupshared uint g_grid[2][4];
groupshared uint g_ops[12];
groupshared uint g_exch_orig;
groupshared uint g_cmpx_orig;

RWStructuredBuffer<SbufRec> g_sbuf : register(u0);
RWByteAddressBuffer g_bab : register(u1);
RWStructuredBuffer<uint> g_out : register(u2);

[numthreads(32, 1, 1)]
void CSMain(uint3 tid3 : SV_DispatchThreadID) {
    uint t = tid3.x;
    if (t == 0u) {
        g_buckets[0].counts[0] = 0u;
        g_buckets[0].counts[1] = 0u;
        g_buckets[0].counts[2] = 0u;
        g_buckets[0].counts[3] = 0u;
        g_buckets[0].flags = uint4(0u, 0u, 0u, 0u);
        g_buckets[1].counts[0] = 0u;
        g_buckets[1].counts[1] = 0u;
        g_buckets[1].counts[2] = 0u;
        g_buckets[1].counts[3] = 0u;
        g_buckets[1].flags = uint4(0u, 0u, 0u, 0u);

        g_grid[0][0] = 0u; g_grid[0][1] = 0u; g_grid[0][2] = 0u; g_grid[0][3] = 0u;
        g_grid[1][0] = 0u; g_grid[1][1] = 0u; g_grid[1][2] = 0u; g_grid[1][3] = 0u;

        g_ops[0] = 0u;          // Add
        g_ops[1] = 0xFFFFFFFFu; // Min
        g_ops[2] = 0u;          // Max
        g_ops[3] = 0xFFFFFFFFu; // And
        g_ops[4] = 0u;          // Or
        g_ops[5] = 0u;          // Xor
        g_ops[6] = 0x1111u;     // Exchange target
        g_ops[7] = 77u;         // CompareExchange target
        g_ops[8] = 88u;         // CompareStore target (matches)
        g_ops[9] = 99u;         // CompareStore target (does not match)
        g_ops[10] = 0u;
        g_ops[11] = 0u;
        g_exch_orig = 0u;
        g_cmpx_orig = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // Dynamic indexing into groupshared struct array field, 2D array, and .y swizzle
    uint bi = t & 1u;
    uint ci = (t >> 1u) & 3u;
    uint dummy = 0u;
    InterlockedAdd(g_buckets[bi].counts[ci], t + 1u, dummy);
    InterlockedAdd(g_grid[bi][ci], 1u, dummy);
    InterlockedOr(g_buckets[bi].flags.y, 1u << (t & 15u));

    // All 9 Interlocked* operations on groupshared
    InterlockedAdd(g_ops[0], t + 1u);
    InterlockedMin(g_ops[1], 1000u + (t * 7u));
    InterlockedMax(g_ops[2], 50u + (t * 3u));
    InterlockedAnd(g_ops[3], ~(1u << (t & 15u)));
    InterlockedOr(g_ops[4], 1u << (t & 15u));
    InterlockedXor(g_ops[5], 0x100u + t);

    if (t == 5u) {
        uint orig = 0u;
        InterlockedExchange(g_ops[6], 0x2222u, orig);
        g_exch_orig = orig;
        InterlockedCompareExchange(g_ops[7], 77u, 177u, orig);
        g_cmpx_orig = orig;
        InterlockedCompareStore(g_ops[8], 88u, 188u);
        InterlockedCompareStore(g_ops[9], 123u, 999u);
    }
    GroupMemoryBarrierWithGroupSync();

    // All 9 Interlocked* operations on RWStructuredBuffer (including array field and .z swizzle)
    InterlockedAdd(g_sbuf[0].arr[bi], t + 1u);
    InterlockedAdd(g_sbuf[0].vecu.z, 1u, dummy);
    InterlockedMin(g_sbuf[1].arr[0], 500u + t * 5u);
    InterlockedMax(g_sbuf[1].arr[1], 10u + t * 4u);
    InterlockedAnd(g_sbuf[1].vecu.x, ~(1u << (t & 7u)));
    InterlockedOr(g_sbuf[1].vecu.y, 1u << (t & 7u));
    InterlockedXor(g_sbuf[1].vecu.z, 0x55u + t);

    // All 9 Interlocked* operations on RWByteAddressBuffer
    g_bab.InterlockedAdd(0u, t + 1u, dummy);
    g_bab.InterlockedMin(4u, 200u + t * 9u, dummy);
    g_bab.InterlockedMax(8u, 20u + t * 2u, dummy);
    g_bab.InterlockedAnd(12u, ~(1u << (t & 7u)), dummy);
    g_bab.InterlockedOr(16u, 1u << (t & 7u), dummy);
    g_bab.InterlockedXor(20u, 0xAAu + t, dummy);

    if (t == 7u) {
        uint orig_s = 0u;
        InterlockedExchange(g_sbuf[1].vecu.w, 0x4444u, orig_s);
        InterlockedCompareExchange(g_sbuf[2].arr[0], 42u, 142u, orig_s);
        g_out[32] = orig_s;
        InterlockedCompareStore(g_sbuf[2].arr[1], 64u, 164u);
        InterlockedCompareStore(g_sbuf[2].vecu.x, 99u, 999u);

        uint orig_b = 0u;
        g_bab.InterlockedExchange(24u, 0x6666u, orig_b);
        g_out[33] = orig_b;
        g_bab.InterlockedCompareExchange(28u, 55u, 155u, orig_b);
        g_out[34] = orig_b;
        g_bab.InterlockedCompareStore(32u, 66u, 166u);
        g_bab.InterlockedCompareStore(36u, 11u, 888u);
    }

    if (t == 0u) {
        // Export groupshared results
        g_out[0] = g_buckets[0].counts[0];
        g_out[1] = g_buckets[0].counts[1];
        g_out[2] = g_buckets[0].counts[2];
        g_out[3] = g_buckets[0].counts[3];
        g_out[4] = g_buckets[1].counts[0];
        g_out[5] = g_buckets[1].counts[1];
        g_out[6] = g_buckets[1].counts[2];
        g_out[7] = g_buckets[1].counts[3];
        g_out[8] = g_buckets[0].flags.y;
        g_out[9] = g_buckets[1].flags.y;
        g_out[10] = g_grid[0][0] + g_grid[0][1] + g_grid[0][2] + g_grid[0][3];
        g_out[11] = g_grid[1][0] + g_grid[1][1] + g_grid[1][2] + g_grid[1][3];
        g_out[12] = g_ops[0];
        g_out[13] = g_ops[1];
        g_out[14] = g_ops[2];
        g_out[15] = g_ops[3];
        g_out[16] = g_ops[4];
        g_out[17] = g_ops[5];
        g_out[18] = g_ops[6];
        g_out[19] = g_exch_orig;
        g_out[20] = g_ops[7];
        g_out[21] = g_cmpx_orig;
        g_out[22] = g_ops[8];
        g_out[23] = g_ops[9];
    }
}
"#;

    let stage = compile_hlsl_stage_opt("entry373_gs_interlocked", hlsl, "CSMain", "cs_5_1");
    let b_sbuf = find_binding(&stage.bindings, 4, 0);
    let b_bab = find_binding(&stage.bindings, 4, 1);
    let b_out = find_binding(&stage.bindings, 4, 2);

    // SbufRec is 24 bytes (arr[2]=8, vecu=16). 3 elements = 72 bytes (round up to 96).
    let mut sbuf_init = vec![0u32; 24];
    sbuf_init[6] = 0xFFFFFFFF; // sbuf[1].arr[0] Min
    sbuf_init[7] = 0; // sbuf[1].arr[1] Max
    sbuf_init[8] = 0xFFFFFFFF; // sbuf[1].vecu.x And
    sbuf_init[9] = 0; // sbuf[1].vecu.y Or
    sbuf_init[10] = 0; // sbuf[1].vecu.z Xor
    sbuf_init[11] = 0x3333; // sbuf[1].vecu.w Exchange
    sbuf_init[12] = 42; // sbuf[2].arr[0] CompareExchange
    sbuf_init[13] = 64; // sbuf[2].arr[1] CompareStore (hit)
    sbuf_init[14] = 77; // sbuf[2].vecu.x CompareStore (miss)

    let bab_init = [
        0u32,       // 0: Add
        0xFFFFFFFF, // 4: Min
        0,          // 8: Max
        0xFFFFFFFF, // 12: And
        0,          // 16: Or
        0,          // 20: Xor
        0x5555,     // 24: Exchange
        55,         // 28: CompareExchange
        66,         // 32: CompareStore (hit)
        77,         // 36: CompareStore (miss)
    ];

    let sbuf_bytes = u32_slice_to_bytes(&sbuf_init);
    let bab_bytes = u32_slice_to_bytes(&bab_init);
    let out_bytes = vec![0u8; 40 * 4];

    let resources = vec![
        buf_spec(1, sbuf_bytes.len() as u64),
        buf_spec(2, bab_bytes.len() as u64),
        buf_spec(3, out_bytes.len() as u64),
    ];
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 1,
        cs_spirv: stage.spirv,
        bindings: stage.bindings,
    };
    let cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: 1,
        bindings: vec![
            storage_slot(SHADER_STAGE_COMPUTE_BIT, b_sbuf, 1, sbuf_bytes.len() as u64),
            storage_slot(SHADER_STAGE_COMPUTE_BIT, b_bab, 2, bab_bytes.len() as u64),
            storage_slot(SHADER_STAGE_COMPUTE_BIT, b_out, 3, out_bytes.len() as u64),
        ],
        x: 1,
        y: 1,
        z: 1,
    }];
    let readbacks = run_batch(
        &mut exec,
        &resources,
        &[(1, &sbuf_bytes), (2, &bab_bytes), (3, &out_bytes)],
        &[
            (1, sbuf_bytes.len()),
            (2, bab_bytes.len()),
            (3, out_bytes.len()),
        ],
        &[],
        &[cmp_pso],
        &cmds,
        "entry373_groupshared_and_all_9_interlocked_ops_gpu",
    );

    let sbuf = bytes_to_u32_vec(find_readback(&readbacks, 1));
    let bab = bytes_to_u32_vec(find_readback(&readbacks, 2));
    let out = bytes_to_u32_vec(find_readback(&readbacks, 3));

    // Compute exact CPU references across t = 0..32
    let mut exp_buckets = [[0u32; 4]; 2];
    let mut exp_flags = [0u32; 2];
    let mut exp_add = 0u32;
    let mut exp_xor_gs = 0u32;
    let mut exp_sbuf_arr = [0u32; 2];
    let mut exp_xor_sb = 0u32;
    let mut exp_xor_bab = 0u32;
    for t in 0u32..32u32 {
        let bi = (t & 1) as usize;
        let ci = ((t >> 1) & 3) as usize;
        exp_buckets[bi][ci] += t + 1;
        exp_flags[bi] |= 1u32 << (t & 15);
        exp_add += t + 1;
        exp_xor_gs ^= 0x100 + t;
        exp_sbuf_arr[bi] += t + 1;
        exp_xor_sb ^= 0x55 + t;
        exp_xor_bab ^= 0xAA + t;
    }

    // Verify groupshared struct arrays, 2D array, swizzle, and all 9 ops
    for bi in 0..2 {
        for ci in 0..4 {
            assert_eq!(
                out[bi * 4 + ci],
                exp_buckets[bi][ci],
                "g_buckets[{bi}].counts[{ci}]"
            );
        }
    }
    assert_eq!(out[8], exp_flags[0], "g_buckets[0].flags.y");
    assert_eq!(out[9], exp_flags[1], "g_buckets[1].flags.y");
    assert_eq!(out[10], 16, "g_grid[0] sum");
    assert_eq!(out[11], 16, "g_grid[1] sum");
    assert_eq!(out[12], exp_add, "groupshared InterlockedAdd");
    assert_eq!(out[13], 1000, "groupshared InterlockedMin");
    assert_eq!(out[14], 50 + 31 * 3, "groupshared InterlockedMax");
    assert_eq!(out[15], 0xFFFF_0000, "groupshared InterlockedAnd");
    assert_eq!(out[16], 0x0000_FFFF, "groupshared InterlockedOr");
    assert_eq!(out[17], exp_xor_gs, "groupshared InterlockedXor");
    assert_eq!(out[18], 0x2222, "groupshared InterlockedExchange final");
    assert_eq!(out[19], 0x1111, "groupshared InterlockedExchange orig");
    assert_eq!(out[20], 177, "groupshared InterlockedCompareExchange final");
    assert_eq!(out[21], 77, "groupshared InterlockedCompareExchange orig");
    assert_eq!(out[22], 188, "groupshared InterlockedCompareStore hit");
    assert_eq!(out[23], 99, "groupshared InterlockedCompareStore miss");

    // Verify RWStructuredBuffer all 9 ops
    assert_eq!(sbuf[0], exp_sbuf_arr[0], "sbuf[0].arr[0]");
    assert_eq!(sbuf[1], exp_sbuf_arr[1], "sbuf[0].arr[1]");
    assert_eq!(sbuf[4], 32, "sbuf[0].vecu.z");
    assert_eq!(sbuf[6], 500, "sbuf[1].arr[0] Min");
    assert_eq!(sbuf[7], 10 + 31 * 4, "sbuf[1].arr[1] Max");
    assert_eq!(sbuf[8], 0xFFFF_FF00, "sbuf[1].vecu.x And");
    assert_eq!(sbuf[9], 0x0000_00FF, "sbuf[1].vecu.y Or");
    assert_eq!(sbuf[10], exp_xor_sb, "sbuf[1].vecu.z Xor");
    assert_eq!(sbuf[11], 0x4444, "sbuf[1].vecu.w Exchange final");
    assert_eq!(sbuf[12], 142, "sbuf[2].arr[0] CompareExchange final");
    assert_eq!(out[32], 42, "sbuf[2].arr[0] CompareExchange orig");
    assert_eq!(sbuf[13], 164, "sbuf[2].arr[1] CompareStore hit");
    assert_eq!(sbuf[14], 77, "sbuf[2].vecu.x CompareStore miss");

    // Verify RWByteAddressBuffer all 9 ops
    assert_eq!(bab[0], exp_add, "bab InterlockedAdd");
    assert_eq!(bab[1], 200, "bab InterlockedMin");
    assert_eq!(bab[2], 20 + 31 * 2, "bab InterlockedMax");
    assert_eq!(bab[3], 0xFFFF_FF00, "bab InterlockedAnd");
    assert_eq!(bab[4], 0x0000_00FF, "bab InterlockedOr");
    assert_eq!(bab[5], exp_xor_bab, "bab InterlockedXor");
    assert_eq!(bab[6], 0x6666, "bab InterlockedExchange final");
    assert_eq!(out[33], 0x5555, "bab InterlockedExchange orig");
    assert_eq!(bab[7], 155, "bab InterlockedCompareExchange final");
    assert_eq!(out[34], 55, "bab InterlockedCompareExchange orig");
    assert_eq!(bab[8], 166, "bab InterlockedCompareStore hit");
    assert_eq!(bab[9], 77, "bab InterlockedCompareStore miss");

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry373_wave_and_quad_intrinsics_live_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("wave_quad_intrinsics") else {
        return;
    };

    let hlsl = r#"
struct WaveRec {
    uint lane_count;
    uint lane_index;
    uint is_first;
    uint first_tid;
    uint all_true_yes;
    uint all_true_no;
    uint any_true_yes;
    uint any_true_no;
    uint ballot_even_lo;
    uint ballot_even_hi;
    uint active_sum_u;
    uint active_sum_f_bits;
    uint active_min_u;
    uint active_max_u;
    uint active_bitor_u;
    uint prefix_sum_u;
    uint quad_x_u;
    uint quad_y_u;
    uint quad_diag_u;
    uint quad_x_f_bits;
};

RWStructuredBuffer<WaveRec> g_out : register(u0);

[numthreads(64, 1, 1)]
void CSMain(uint3 tid3 : SV_DispatchThreadID) {
    uint t = tid3.x;
    uint wcount = WaveGetLaneCount();
    uint lane = WaveGetLaneIndex();
    uint val_u = lane + 1u;
    float val_f = float(val_u);
    uint qval = 1000u + lane;
    float qval_f = float(qval) * 0.5f;

    WaveRec r;
    r.lane_count = wcount;
    r.lane_index = lane;
    r.is_first = WaveIsFirstLane() ? 1u : 0u;
    r.first_tid = WaveReadLaneFirst(t);
    r.all_true_yes = WaveActiveAllTrue(lane < wcount) ? 1u : 0u;
    r.all_true_no = WaveActiveAllTrue(lane != 0u) ? 1u : 0u;
    r.any_true_yes = WaveActiveAnyTrue(lane == 0u) ? 1u : 0u;
    r.any_true_no = WaveActiveAnyTrue(lane == 999u) ? 1u : 0u;
    uint4 b = WaveActiveBallot((lane & 1u) == 0u);
    r.ballot_even_lo = b.x;
    r.ballot_even_hi = b.y;
    r.active_sum_u = WaveActiveSum(val_u);
    r.active_sum_f_bits = asuint(WaveActiveSum(val_f));
    r.active_min_u = WaveActiveMin(100u + lane * 3u);
    r.active_max_u = WaveActiveMax(100u + lane * 3u);
    r.active_bitor_u = WaveActiveBitOr(1u << (lane & 31u));
    r.prefix_sum_u = WavePrefixSum(val_u);
    r.quad_x_u = QuadReadAcrossX(qval);
    r.quad_y_u = QuadReadAcrossY(qval);
    r.quad_diag_u = QuadReadAcrossDiagonal(qval);
    r.quad_x_f_bits = asuint(QuadReadAcrossX(qval_f));
    g_out[t] = r;
}
"#;

    let stage = compile_hlsl_stage_opt("entry373_wave_quad", hlsl, "CSMain", "cs_6_0");
    let b_out = find_binding(&stage.bindings, 4, 0);
    let rec_words = 20usize;
    let total_bytes = (64 * rec_words * 4) as u64;

    let resources = vec![buf_spec(1, total_bytes)];
    let init_bytes = vec![0u8; total_bytes as usize];
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 1,
        cs_spirv: stage.spirv,
        bindings: stage.bindings,
    };
    let cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: 1,
        bindings: vec![storage_slot(
            SHADER_STAGE_COMPUTE_BIT,
            b_out,
            1,
            total_bytes,
        )],
        x: 1,
        y: 1,
        z: 1,
    }];
    let readbacks = run_batch(
        &mut exec,
        &resources,
        &[(1, &init_bytes)],
        &[(1, total_bytes as usize)],
        &[],
        &[cmp_pso],
        &cmds,
        "entry373_wave_and_quad_intrinsics_live_gpu",
    );

    let words = bytes_to_u32_vec(find_readback(&readbacks, 1));
    assert_eq!(words.len(), 64 * rec_words);

    #[derive(Clone, Copy, Debug)]
    struct Rec {
        tid: u32,
        lane_count: u32,
        lane_index: u32,
        is_first: u32,
        first_tid: u32,
        all_true_yes: u32,
        all_true_no: u32,
        any_true_yes: u32,
        any_true_no: u32,
        ballot_even_lo: u32,
        ballot_even_hi: u32,
        active_sum_u: u32,
        active_sum_f: f32,
        active_min_u: u32,
        active_max_u: u32,
        active_bitor_u: u32,
        prefix_sum_u: u32,
        quad_x_u: u32,
        quad_y_u: u32,
        quad_diag_u: u32,
        quad_x_f: f32,
    }

    let mut groups: BTreeMap<u32, Vec<Rec>> = BTreeMap::new();
    for t in 0..64u32 {
        let base = t as usize * rec_words;
        let rec = Rec {
            tid: t,
            lane_count: words[base],
            lane_index: words[base + 1],
            is_first: words[base + 2],
            first_tid: words[base + 3],
            all_true_yes: words[base + 4],
            all_true_no: words[base + 5],
            any_true_yes: words[base + 6],
            any_true_no: words[base + 7],
            ballot_even_lo: words[base + 8],
            ballot_even_hi: words[base + 9],
            active_sum_u: words[base + 10],
            active_sum_f: f32::from_bits(words[base + 11]),
            active_min_u: words[base + 12],
            active_max_u: words[base + 13],
            active_bitor_u: words[base + 14],
            prefix_sum_u: words[base + 15],
            quad_x_u: words[base + 16],
            quad_y_u: words[base + 17],
            quad_diag_u: words[base + 18],
            quad_x_f: f32::from_bits(words[base + 19]),
        };
        assert!(rec.lane_count >= 1, "lane_count must be positive");
        assert!(rec.lane_index < rec.lane_count, "lane_index out of range");
        groups.entry(rec.first_tid).or_default().push(rec);
    }

    eprintln!(
        "[entry373] wave_quad: {} wave groups observed, lane_count={}",
        groups.len(),
        words[0],
    );
    assert!(!groups.is_empty());

    for (first_tid, members) in &groups {
        let wcount = members[0].lane_count;
        let mut seen_lanes = BTreeSet::new();
        let mut first_count = 0u32;
        let mut exp_sum_u = 0u32;
        let mut exp_sum_f = 0.0f32;
        let mut exp_min = u32::MAX;
        let mut exp_max = 0u32;
        let mut exp_or = 0u32;
        let mut exp_ballot_lo = 0u32;
        let mut exp_ballot_hi = 0u32;
        let mut has_lane_0 = false;

        for r in members {
            assert_eq!(r.lane_count, wcount, "inconsistent WaveGetLaneCount");
            assert!(
                seen_lanes.insert(r.lane_index),
                "duplicate lane {} in wave {first_tid}",
                r.lane_index
            );
            if r.is_first != 0 {
                first_count += 1;
                assert_eq!(
                    r.tid, *first_tid,
                    "WaveIsFirstLane mismatch with WaveReadLaneFirst"
                );
            }
            if r.lane_index == 0 {
                has_lane_0 = true;
            }
            exp_sum_u += r.lane_index + 1;
            exp_sum_f += (r.lane_index + 1) as f32;
            let mval = 100 + r.lane_index * 3;
            exp_min = exp_min.min(mval);
            exp_max = exp_max.max(mval);
            exp_or |= 1u32 << (r.lane_index & 31);
            if (r.lane_index & 1) == 0 {
                if r.lane_index < 32 {
                    exp_ballot_lo |= 1u32 << r.lane_index;
                } else {
                    exp_ballot_hi |= 1u32 << (r.lane_index - 32);
                }
            }
        }
        assert_eq!(
            first_count, 1,
            "wave {first_tid} must have exactly one first lane"
        );

        for r in members {
            assert_eq!(r.all_true_yes, 1, "WaveActiveAllTrue(true)");
            assert_eq!(
                r.all_true_no,
                if has_lane_0 { 0 } else { 1 },
                "WaveActiveAllTrue(lane != 0)"
            );
            assert_eq!(
                r.any_true_yes,
                if has_lane_0 { 1 } else { 0 },
                "WaveActiveAnyTrue(lane == 0)"
            );
            assert_eq!(r.any_true_no, 0, "WaveActiveAnyTrue(false)");
            assert_eq!(r.ballot_even_lo, exp_ballot_lo, "WaveActiveBallot.x");
            assert_eq!(r.ballot_even_hi, exp_ballot_hi, "WaveActiveBallot.y");
            assert_eq!(r.active_sum_u, exp_sum_u, "WaveActiveSum(uint)");
            assert_eq!(r.active_sum_f, exp_sum_f, "WaveActiveSum(float)");
            assert_eq!(r.active_min_u, exp_min, "WaveActiveMin");
            assert_eq!(r.active_max_u, exp_max, "WaveActiveMax");
            assert_eq!(r.active_bitor_u, exp_or, "WaveActiveBitOr");

            let exp_prefix: u32 = seen_lanes
                .iter()
                .filter(|&&l| l < r.lane_index)
                .map(|&l| l + 1)
                .sum();
            assert_eq!(
                r.prefix_sum_u, exp_prefix,
                "WavePrefixSum lane={}",
                r.lane_index
            );

            if wcount >= 4 {
                let lx = r.lane_index ^ 1;
                let ly = r.lane_index ^ 2;
                let ld = r.lane_index ^ 3;
                if seen_lanes.contains(&lx) {
                    assert_eq!(r.quad_x_u, 1000 + lx, "QuadReadAcrossX(uint)");
                    assert_eq!(
                        r.quad_x_f,
                        (1000 + lx) as f32 * 0.5,
                        "QuadReadAcrossX(float)"
                    );
                }
                if seen_lanes.contains(&ly) {
                    assert_eq!(r.quad_y_u, 1000 + ly, "QuadReadAcrossY(uint)");
                }
                if seen_lanes.contains(&ld) {
                    assert_eq!(r.quad_diag_u, 1000 + ld, "QuadReadAcrossDiagonal(uint)");
                }
            }
        }
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry373_texture2dms_4x_custom_resolve_ps_and_cs_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("msaa_custom_resolve") else {
        return;
    };

    let w = 8u32;
    let h = 8u32;
    let samples = 4u32;

    let vs_hlsl = r#"
struct VSIn {
    float2 pos : POSITION;
};
struct VSOut {
    float4 pos : SV_Position;
};
VSOut VSMain(VSIn i) {
    VSOut o;
    o.pos = float4(i.pos, 0.0, 1.0);
    return o;
}
"#;
    let solid_ps_hlsl = r#"
float4 PSMain() : SV_Target0 {
    return float4(1.0, 0.0, 0.0, 1.0);
}
"#;
    let resolve_ps_hlsl = r#"
Texture2DMS<float4, 4> g_msaa : register(t0);

float4 PSMain(float4 svpos : SV_Position) : SV_Target0 {
    uint tw = 0u;
    uint th = 0u;
    uint num_samples = 0u;
    g_msaa.GetDimensions(tw, th, num_samples);
    int2 coord = int2(svpos.xy);
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    for (uint s = 0u; s < num_samples; s++) {
        acc += g_msaa.Load(coord, int(s));
    }
    return acc / float(max(num_samples, 1u));
}
"#;
    let resolve_cs_hlsl = r#"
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
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint tw = 0u;
    uint th = 0u;
    uint num_samples = 0u;
    g_msaa.GetDimensions(tw, th, num_samples);
    uint idx = tid.y * 8u + tid.x;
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

    let vs_draw = compile_hlsl_stage_opt("e373_msaa_vs", vs_hlsl, "VSMain", "vs_5_1");
    let ps_draw = compile_hlsl_stage_opt("e373_msaa_ps_draw", solid_ps_hlsl, "PSMain", "ps_5_1");
    let vs_res = compile_hlsl_stage_opt("e373_msaa_res_vs", vs_hlsl, "VSMain", "vs_5_1");
    let ps_res = compile_hlsl_stage_opt("e373_msaa_res_ps", resolve_ps_hlsl, "PSMain", "ps_5_1");
    let cs_res = compile_hlsl_stage_opt("e373_msaa_res_cs", resolve_cs_hlsl, "CSMain", "cs_5_1");

    let ps_b_msaa = find_binding(&ps_res.bindings, 1, 0);
    let cs_b_msaa = find_binding(&cs_res.bindings, 1, 0);
    let cs_b_out = find_binding(&cs_res.bindings, 4, 0);

    // Split quad vertically right through pixel column 4 (NDC x = 0.125 -> pixel x = 4.5).
    let half_quad_verts: [[f32; 2]; 6] = [
        [-1.0, -1.0],
        [0.125, -1.0],
        [0.125, 1.0],
        [-1.0, -1.0],
        [0.125, 1.0],
        [-1.0, 1.0],
    ];
    let full_quad_verts: [[f32; 2]; 6] = [
        [-1.0, -1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [-1.0, -1.0],
        [1.0, 1.0],
        [-1.0, 1.0],
    ];
    let mut half_vb = Vec::with_capacity(48);
    for v in &half_quad_verts {
        half_vb.extend_from_slice(&v[0].to_le_bytes());
        half_vb.extend_from_slice(&v[1].to_le_bytes());
    }
    let mut full_vb = Vec::with_capacity(48);
    for v in &full_quad_verts {
        full_vb.extend_from_slice(&v[0].to_le_bytes());
        full_vb.extend_from_slice(&v[1].to_le_bytes());
    }

    let pos_elem = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_owned(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    let mut draw_pso = default_gfx_pso(
        1,
        vs_draw,
        ps_draw,
        Vec::new(),
        pos_elem.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    draw_pso.sample_count = samples;

    let res_bindings = merge_bindings(&[&vs_res.bindings, &ps_res.bindings]);
    let resolve_pso = default_gfx_pso(
        2,
        vs_res,
        ps_res,
        res_bindings,
        pos_elem,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let resolve_cs_pso = D3d12ExecComputePsoSpec {
        id: 1,
        cs_spirv: cs_res.spirv,
        bindings: cs_res.bindings,
    };

    let cs_out_bytes = (w * h * 8 * 4) as u64;
    let ps_out_bytes = (w * h * 4) as u64;
    let resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: w,
                height: h,
                mip_levels: 1,
                sample_count: samples,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        buf_spec(3, half_vb.len() as u64),
        buf_spec(4, full_vb.len() as u64),
        buf_spec(5, cs_out_bytes),
        buf_spec(6, ps_out_bytes),
    ];

    let msaa_srv_payload = D3d12ExecResolvedBinding::TextureSrv {
        resource_id: 1,
        most_detailed_mip: 0,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DMS,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        first_array_slice: 0,
        array_size: 1,
    };

    let cmds = vec![
        // Pass 1: Render half-width red quad into 4x MSAA RT cleared to blue
        D3d12ExecCommand::ClearRtv {
            resource_id: 1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(1, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(3, 0, 8)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 1,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Custom Pixel Shader resolve from Texture2DMS<float4, 4> -> resolved RT (id 2)
        D3d12ExecCommand::ClearRtv {
            resource_id: 2,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(2, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(4, 0, 8)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 2,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: ps_b_msaa.spirv_binding,
                kind: ps_b_msaa.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: msaa_srv_payload.clone(),
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 6,
            dst_offset: 0,
            row_pitch: w * 4,
            width: w,
            height: h,
            src_tex_id: 2,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 3: Custom Compute Shader resolve reading the exact same Texture2DMS<float4, 4>
        D3d12ExecCommand::Dispatch {
            pso_id: 1,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_b_msaa.spirv_binding,
                    kind: cs_b_msaa.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: msaa_srv_payload,
                },
                storage_slot(SHADER_STAGE_COMPUTE_BIT, cs_b_out, 5, cs_out_bytes),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
    ];

    let zeros_cs = vec![0u8; cs_out_bytes as usize];
    let zeros_ps = vec![0u8; ps_out_bytes as usize];
    let readbacks = run_batch(
        &mut exec,
        &resources,
        &[(3, &half_vb), (4, &full_vb), (5, &zeros_cs), (6, &zeros_ps)],
        &[(5, cs_out_bytes as usize), (6, ps_out_bytes as usize)],
        &[draw_pso, resolve_pso],
        &[resolve_cs_pso],
        &cmds,
        "entry373_texture2dms_4x_custom_resolve_ps_and_cs_gpu",
    );

    let cs_words = bytes_to_u32_vec(find_readback(&readbacks, 5));
    let ps_words = bytes_to_u32_vec(find_readback(&readbacks, 6));
    assert_eq!(ps_words.len(), (w * h) as usize);

    let red = 0xFF00_00FFu32;
    let blue = 0xFFFF_0000u32;
    let mut edge_partial_pixels = 0u32;

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let base = idx * 8;
            let tw = cs_words[base];
            let th = cs_words[base + 1];
            let ns = cs_words[base + 2];
            assert_eq!((tw, th, ns), (w, h, samples), "GetDimensions at ({x},{y})");

            let cs_avg = cs_words[base + 7];
            let ps_avg = ps_words[idx];
            // Compare each RGBA byte between PS custom resolve and CS custom resolve
            for shift in [0, 8, 16, 24] {
                let c_b = ((cs_avg >> shift) & 0xFF) as i32;
                let p_b = ((ps_avg >> shift) & 0xFF) as i32;
                assert!(
                    (c_b - p_b).abs() <= 1,
                    "PS vs CS resolve mismatch at ({x},{y}) shift={shift}: ps=0x{ps_avg:08x} cs=0x{cs_avg:08x}"
                );
            }

            if x < 4 {
                for s in 0..4 {
                    assert_eq!(
                        cs_words[base + 3 + s],
                        red,
                        "interior red sample {s} at ({x},{y})"
                    );
                }
            } else if x > 4 {
                for s in 0..4 {
                    assert_eq!(
                        cs_words[base + 3 + s],
                        blue,
                        "exterior blue sample {s} at ({x},{y})"
                    );
                }
            } else {
                let mut red_cnt = 0u32;
                let mut blue_cnt = 0u32;
                for s in 0..4 {
                    let sv = cs_words[base + 3 + s];
                    if sv == red {
                        red_cnt += 1;
                    } else if sv == blue {
                        blue_cnt += 1;
                    }
                }
                assert_eq!(
                    red_cnt + blue_cnt,
                    4,
                    "edge pixel ({x},{y}) unexpected sample colors"
                );
                if red_cnt > 0 && blue_cnt > 0 {
                    edge_partial_pixels += 1;
                }
            }
        }
    }
    assert!(
        edge_partial_pixels == h,
        "expected partial 4x MSAA coverage along entire column 4 ({edge_partial_pixels}/{h})"
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry373_typed_buffer_and_rwbuffer_atomics_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("typed_buffer_atomics") else {
        return;
    };

    let hlsl = r#"
Buffer<uint> g_src : register(t0);
RWBuffer<uint> g_dst_u : register(u0);
RWBuffer<int> g_dst_i : register(u1);
RWStructuredBuffer<uint> g_out : register(u2);

[numthreads(32, 1, 1)]
void CSMain(uint3 tid3 : SV_DispatchThreadID) {
    uint t = tid3.x;
    uint2 dims = uint2(0u, 0u);
    g_src.GetDimensions(dims.x);
    g_dst_u.GetDimensions(dims.y);
    uint loaded = g_src.Load(int(t));
    uint sub = g_src[t];

    uint orig_add = 0u;
    InterlockedAdd(g_dst_u[0], t + 1u, orig_add);
    InterlockedOr(g_dst_u[1].x, 1u << (t & 15u));
    g_dst_u[2u + (t & 3u)] = loaded + sub;

    int orig_i = 0;
    InterlockedAdd(g_dst_i[0], -int(t + 1u), orig_i);
    InterlockedMin(g_dst_i[1], int(t) - 20);

    g_out[t] = loaded;
    g_out[32u + t] = orig_add;
    if (t == 0u) {
        g_out[64] = dims.x;
        g_out[65] = dims.y;
    }
}
"#;

    let stage = compile_hlsl_stage_opt("entry373_typed_buf", hlsl, "CSMain", "cs_5_1");
    let b_src = find_binding(&stage.bindings, 12, 0);
    let b_dst_u = find_binding(&stage.bindings, 13, 0);
    let b_dst_i = find_binding(&stage.bindings, 13, 1);
    let b_out = find_binding(&stage.bindings, 4, 2);

    let src_vals: Vec<u32> = (0..32u32).map(|i| 100u32 + i * 3u32).collect();
    let src_bytes = u32_slice_to_bytes(&src_vals);
    let dst_u_bytes = vec![0u8; 8 * 4];
    let dst_i_bytes = vec![0u8; 4 * 4];
    let out_bytes = vec![0u8; 68 * 4];

    let resources = vec![
        buf_spec(1, src_bytes.len() as u64),
        buf_spec(2, dst_u_bytes.len() as u64),
        buf_spec(3, dst_i_bytes.len() as u64),
        buf_spec(4, out_bytes.len() as u64),
    ];
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 1,
        cs_spirv: stage.spirv,
        bindings: stage.bindings,
    };
    let cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: 1,
        bindings: vec![
            texel_slot(
                SHADER_STAGE_COMPUTE_BIT,
                b_src,
                1,
                DXGI_FORMAT_R32_UINT,
                src_bytes.len() as u64,
            ),
            texel_slot(
                SHADER_STAGE_COMPUTE_BIT,
                b_dst_u,
                2,
                DXGI_FORMAT_R32_UINT,
                dst_u_bytes.len() as u64,
            ),
            texel_slot(
                SHADER_STAGE_COMPUTE_BIT,
                b_dst_i,
                3,
                DXGI_FORMAT_R32_SINT,
                dst_i_bytes.len() as u64,
            ),
            storage_slot(SHADER_STAGE_COMPUTE_BIT, b_out, 4, out_bytes.len() as u64),
        ],
        x: 1,
        y: 1,
        z: 1,
    }];
    let readbacks = run_batch(
        &mut exec,
        &resources,
        &[
            (1, &src_bytes),
            (2, &dst_u_bytes),
            (3, &dst_i_bytes),
            (4, &out_bytes),
        ],
        &[
            (2, dst_u_bytes.len()),
            (3, dst_i_bytes.len()),
            (4, out_bytes.len()),
        ],
        &[],
        &[cmp_pso],
        &cmds,
        "entry373_typed_buffer_and_rwbuffer_atomics_gpu",
    );

    let dst_u = bytes_to_u32_vec(find_readback(&readbacks, 2));
    let dst_i = bytes_to_u32_vec(find_readback(&readbacks, 3));
    let out = bytes_to_u32_vec(find_readback(&readbacks, 4));

    let exp_sum: u32 = (1..=32).sum();
    assert_eq!(out[64], 32, "Buffer<uint>.GetDimensions(dims.x)");
    assert_eq!(out[65], 8, "RWBuffer<uint>.GetDimensions(dims.y)");
    for t in 0..32usize {
        assert_eq!(out[t], src_vals[t], "Buffer<uint>.Load({t})");
    }
    assert_eq!(dst_u[0], exp_sum, "RWBuffer<uint> InterlockedAdd");
    assert_eq!(dst_u[1], 0xFFFF, "RWBuffer<uint> InterlockedOr .x");
    assert_eq!(
        dst_i[0] as i32,
        -(exp_sum as i32),
        "RWBuffer<int> InterlockedAdd"
    );
    assert_eq!(dst_i[1] as i32, -20, "RWBuffer<int> InterlockedMin");

    // Verify all 32 previous values from InterlockedAdd partition [0, exp_sum) with zero gaps/overlaps
    let mut intervals: Vec<(u32, u32)> = (0..32u32)
        .map(|t| {
            let orig = out[32 + t as usize];
            (orig, orig + t + 1)
        })
        .collect();
    intervals.sort_unstable();
    let mut cursor = 0u32;
    for (start, end) in intervals {
        assert_eq!(
            start, cursor,
            "InterlockedAdd atomic interval gap/overlap at {cursor}"
        );
        cursor = end;
    }
    assert_eq!(cursor, exp_sum, "InterlockedAdd intervals end == exp_sum");

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry373_append_consume_structured_buffer_roundtrip_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("append_consume_roundtrip") else {
        return;
    };

    let append_hlsl = r#"
struct Item {
    uint id;
    uint value;
    float weight;
    uint tag;
};

AppendStructuredBuffer<Item> g_append : register(u0);

[numthreads(32, 1, 1)]
void CSMain(uint3 tid3 : SV_DispatchThreadID) {
    uint t = tid3.x;
    if ((t & 1u) == 0u) {
        g_append.Append({ t, t * 11u + 7u, float(t) * 0.25f, 0xA500u + t });
    }
}
"#;

    let consume_hlsl = r#"
struct Item {
    uint id;
    uint value;
    float weight;
    uint tag;
};

ConsumeStructuredBuffer<Item> g_consume : register(u0);
RWStructuredBuffer<Item> g_out : register(u1);

[numthreads(16, 1, 1)]
void CSMain(uint3 tid3 : SV_DispatchThreadID) {
    uint t = tid3.x;
    g_out[t] = g_consume.Consume();
}
"#;

    let append_stage = compile_hlsl_stage_opt("entry373_append", append_hlsl, "CSMain", "cs_5_1");
    let consume_stage =
        compile_hlsl_stage_opt("entry373_consume", consume_hlsl, "CSMain", "cs_5_1");

    let a_u0 = find_binding(&append_stage.bindings, 4, 0);
    let a_ctr = find_uav_counter_binding(&append_stage.bindings, 0);
    let c_u0 = find_binding(&consume_stage.bindings, 4, 0);
    let c_ctr = find_uav_counter_binding(&consume_stage.bindings, 0);
    let c_out = find_binding(&consume_stage.bindings, 4, 1);

    let item_bytes = 16u64;
    let queue_bytes = 32 * item_bytes;
    let ctr_bytes = 16u64;
    let out_bytes = 16 * item_bytes;

    let resources = vec![
        buf_spec(1, queue_bytes),
        buf_spec(2, ctr_bytes),
        buf_spec(3, out_bytes),
    ];
    let zeros_q = vec![0u8; queue_bytes as usize];
    let zeros_ctr = vec![0u8; ctr_bytes as usize];
    let zeros_out = vec![0u8; out_bytes as usize];

    let append_pso = D3d12ExecComputePsoSpec {
        id: 1,
        cs_spirv: append_stage.spirv,
        bindings: append_stage.bindings,
    };
    let consume_pso = D3d12ExecComputePsoSpec {
        id: 2,
        cs_spirv: consume_stage.spirv,
        bindings: consume_stage.bindings,
    };

    // Pass 1: Append 16 even-thread items, read back counter (expect 16)
    let rb1 = run_batch(
        &mut exec,
        &resources,
        &[(1, &zeros_q), (2, &zeros_ctr), (3, &zeros_out)],
        &[(2, 4)],
        &[],
        &[append_pso],
        &[D3d12ExecCommand::Dispatch {
            pso_id: 1,
            bindings: vec![
                storage_slot(SHADER_STAGE_COMPUTE_BIT, a_u0, 1, queue_bytes),
                storage_slot(SHADER_STAGE_COMPUTE_BIT, a_ctr, 2, ctr_bytes),
            ],
            x: 1,
            y: 1,
            z: 1,
        }],
        "entry373_append_pass",
    );
    let ctr_after_append = bytes_to_u32_vec(find_readback(&rb1, 2))[0];
    assert_eq!(ctr_after_append, 16, "counter after Append pass");

    // Pass 2: Consume all 16 items from the same buffer/counter (expect counter == 0)
    let rb2 = run_batch(
        &mut exec,
        &[],
        &[],
        &[(2, 4), (3, out_bytes as usize)],
        &[],
        &[consume_pso],
        &[D3d12ExecCommand::Dispatch {
            pso_id: 2,
            bindings: vec![
                storage_slot(SHADER_STAGE_COMPUTE_BIT, c_u0, 1, queue_bytes),
                storage_slot(SHADER_STAGE_COMPUTE_BIT, c_ctr, 2, ctr_bytes),
                storage_slot(SHADER_STAGE_COMPUTE_BIT, c_out, 3, out_bytes),
            ],
            x: 1,
            y: 1,
            z: 1,
        }],
        "entry373_consume_pass",
    );
    let ctr_after_consume = bytes_to_u32_vec(find_readback(&rb2, 2))[0];
    assert_eq!(ctr_after_consume, 0, "counter after Consume pass");

    let out_words = bytes_to_u32_vec(find_readback(&rb2, 3));
    let mut seen_ids = BTreeSet::new();
    for i in 0..16 {
        let id = out_words[i * 4];
        let val = out_words[i * 4 + 1];
        let weight = f32::from_bits(out_words[i * 4 + 2]);
        let tag = out_words[i * 4 + 3];
        assert_eq!(id & 1, 0, "consumed unexpected odd thread id {id}");
        assert!(id < 32, "consumed out-of-range id {id}");
        assert!(seen_ids.insert(id), "duplicate consumed id {id}");
        assert_eq!(val, id * 11 + 7, "value mismatch for id {id}");
        assert_eq!(weight, (id as f32) * 0.25, "weight mismatch for id {id}");
        assert_eq!(tag, 0xA500 + id, "tag mismatch for id {id}");
    }
    assert_eq!(seen_ids.len(), 16);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry373_sm62_templated_bab_load_store_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("templated_bab") else {
        return;
    };

    let hlsl = r#"
struct Inner {
    uint pair[2];
    float scale;
};

struct Payload {
    uint id;
    int neg;
    float fval;
    bool flag;
    float4 vec;
    row_major float2x4 mat;
    Inner inner;
};

struct MatWrap {
    row_major float2x4 m;
};

ByteAddressBuffer g_src : register(t0);
RWByteAddressBuffer g_dst : register(u0);

[numthreads(1, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint u = g_src.Load<uint>(0u);
    int si = g_src.Load<int>(4u);
    float f = g_src.Load<float>(8u);
    bool b = g_src.Load<bool>(12u);
    float4 v4 = g_src.Load<float4>(16u);
    // Default HLSL matrix packing is column_major; MatWrap tests explicit row_major packing.
    float2x4 m_col = g_src.Load<float2x4>(32u);
    MatWrap m_row = g_src.Load<MatWrap>(32u);
    Inner inn = g_src.Load<Inner>(64u);
    double d = g_src.Load<double>(80u);

    Payload p;
    p.id = u ^ 0xFFu;
    p.neg = si * 3;
    p.fval = -f;
    p.flag = !b;
    p.vec = v4 + float4(1.0, 2.0, 3.0, 4.0);
    p.mat = m_row.m * 2.0f;
    p.inner.pair[0] = inn.pair[1];
    p.inner.pair[1] = inn.pair[0];
    p.inner.scale = inn.scale * 0.5f;

    g_dst.Store<Payload>(0u, p);
    g_dst.Store<double>(96u, d);
    Payload roundtrip = g_dst.Load<Payload>(0u);
    g_dst.Store<float>(104u, roundtrip.fval + roundtrip.inner.scale);
    g_dst.Store<uint>(108u, roundtrip.inner.pair[0] + roundtrip.inner.pair[1]);
    g_dst.Store<float4>(112u, m_col[0]);
}
"#;

    let stage = compile_hlsl_stage_opt("entry373_templated_bab", hlsl, "CSMain", "cs_6_0");
    let b_src = find_binding(&stage.bindings, 2, 0);
    let b_dst = find_binding(&stage.bindings, 4, 0);

    let mut src = Vec::with_capacity(96);
    src.extend_from_slice(&0x1234_5678u32.to_le_bytes()); // 0: uint
    src.extend_from_slice(&(-17i32).to_le_bytes()); // 4: int
    src.extend_from_slice(&3.5f32.to_le_bytes()); // 8: float
    src.extend_from_slice(&1u32.to_le_bytes()); // 12: bool (true)
    for fv in [1.25f32, -2.5, 3.75, 4.5] {
        src.extend_from_slice(&fv.to_le_bytes()); // 16: float4
    }
    for mv in [1.0f32, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0] {
        src.extend_from_slice(&mv.to_le_bytes()); // 32: float2x4
    }
    src.extend_from_slice(&0x1122_3344u32.to_le_bytes()); // 64: Inner.pair[0]
    src.extend_from_slice(&0x5566_7788u32.to_le_bytes()); // 68: Inner.pair[1]
    src.extend_from_slice(&9.0f32.to_le_bytes()); // 72: Inner.scale
    src.extend_from_slice(&0u32.to_le_bytes()); // 76: pad
    let test_double = std::f64::consts::PI;
    src.extend_from_slice(&test_double.to_le_bytes()); // 80: double
    src.resize(96, 0);

    let dst_size = 128u64;
    let zeros_dst = vec![0u8; dst_size as usize];
    let resources = vec![buf_spec(1, src.len() as u64), buf_spec(2, dst_size)];
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 1,
        cs_spirv: stage.spirv,
        bindings: stage.bindings,
    };
    let readbacks = run_batch(
        &mut exec,
        &resources,
        &[(1, &src), (2, &zeros_dst)],
        &[(2, dst_size as usize)],
        &[],
        &[cmp_pso],
        &[D3d12ExecCommand::Dispatch {
            pso_id: 1,
            bindings: vec![
                storage_slot(SHADER_STAGE_COMPUTE_BIT, b_src, 1, src.len() as u64),
                storage_slot(SHADER_STAGE_COMPUTE_BIT, b_dst, 2, dst_size),
            ],
            x: 1,
            y: 1,
            z: 1,
        }],
        "entry373_sm62_templated_bab_load_store_gpu",
    );

    let dst = find_readback(&readbacks, 2);
    let read_u32 =
        |off: usize| u32::from_le_bytes([dst[off], dst[off + 1], dst[off + 2], dst[off + 3]]);
    let read_i32 =
        |off: usize| i32::from_le_bytes([dst[off], dst[off + 1], dst[off + 2], dst[off + 3]]);
    let read_f32 = |off: usize| f32::from_bits(read_u32(off));
    let read_f64 = |off: usize| {
        let mut b = [0u8; 8];
        b.copy_from_slice(&dst[off..off + 8]);
        f64::from_le_bytes(b)
    };

    assert_eq!(read_u32(0), 0x1234_5678 ^ 0xFF, "Payload.id");
    assert_eq!(read_i32(4), -51, "Payload.neg");
    assert_eq!(read_f32(8), -3.5, "Payload.fval");
    assert_eq!(read_u32(12), 0, "Payload.flag (!true)");
    assert_eq!(read_f32(16), 2.25, "Payload.vec.x");
    assert_eq!(read_f32(20), -0.5, "Payload.vec.y");
    assert_eq!(read_f32(24), 6.75, "Payload.vec.z");
    assert_eq!(read_f32(28), 8.5, "Payload.vec.w");
    let exp_mat = [2.0f32, 4.0, 6.0, 8.0, -2.0, -4.0, -6.0, -8.0];
    for (i, &ev) in exp_mat.iter().enumerate() {
        assert_eq!(read_f32(32 + i * 4), ev, "Payload.mat[{i}]");
    }
    assert_eq!(read_u32(64), 0x5566_7788, "Payload.inner.pair[0]");
    assert_eq!(read_u32(68), 0x1122_3344, "Payload.inner.pair[1]");
    assert_eq!(read_f32(72), 4.5, "Payload.inner.scale");
    assert_eq!(
        read_f64(96).to_bits(),
        test_double.to_bits(),
        "double roundtrip bit-exact"
    );
    assert_eq!(read_f32(104), 1.0, "roundtrip.fval + roundtrip.inner.scale");
    assert_eq!(
        read_u32(108),
        0x5566_7788u32.wrapping_add(0x1122_3344),
        "roundtrip.inner.pair sum"
    );
    // Verify column-major Load<float2x4> read row 0 as [1, 3, -1, -3]
    let exp_col_r0 = [1.0f32, 3.0, -1.0, -3.0];
    for (i, &ev) in exp_col_r0.iter().enumerate() {
        assert_eq!(read_f32(112 + i * 4), ev, "m_col[0][{i}]");
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}
