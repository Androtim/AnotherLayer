//! Entry #422: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for all 4 Entry #419 features:
//! 1. DX12U resource-typed helper function parameters (RWByteAddressBuffer, ByteAddressBuffer,
//!    StructuredBuffer<T>, RWStructuredBuffer<T> with IncrementCounter/Append inside helpers,
//!    Texture2D, SamplerState, and RaytracingAccelerationStructure) through nested helper calls
//!    with swapped arguments and shadowed parameter names across ms_6_5, as_6_5 -> ms_6_5, and
//!    lib_6_5 DXR.
//! 2. Cross-backend matrix row-indexing and packing parity across cs_6_5, vs_6_5 -> ps_6_5,
//!    ms_6_5 -> ps_6_5, and lib_6_5 DXR for default (column-major) and row_major float4x4 and
//!    float3x4 structs loaded via ByteAddressBuffer.Load<T>, indexed via m[row], multiplied, and
//!    stored via RWByteAddressBuffer.Store<T>.
//! 3. DX12U groupshared structs/arrays, GroupMemoryBarrierWithGroupSync(), and all Interlocked*
//!    atomics (Add, Min, Max, And, Or, Xor, Exchange, CompareExchange) on groupshared array
//!    elements and struct fields in as_6_5 -> ms_6_5 meshlet-culling and compaction shaders with
//!    bit-exact pixel and buffer readback.
//! 4. DX12U Buffer<T> and RWBuffer<T> formatted texel buffers across ms_6_5, as_6_5 -> ms_6_5,
//!    and lib_6_5 DXR using .Load(), [], .GetDimensions(), and writes across R32_UINT,
//!    R32G32B32A32_FLOAT, and R8G8B8A8_UNORM.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecGraphicsPsoSpec,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecRtAsInputs, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec,
    D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_TASK_EXT: u32 = 0x40;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

const AS_BINDING_OFFSET: u32 = 300;
const VS_BINDING_OFFSET: u32 = 0;

const OP_CAPABILITY: u16 = 17;
const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_IMAGE_BUFFER: u32 = 47;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry422_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_mesh: bool,
    supports_task: bool,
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
            eprintln!("[entry422 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_task = vk_dev.supports_task_shader();
    eprintln!(
        "[entry422] {label}: adapter=`{}` vendor=0x{:04x} mesh={} task={} rt_pipe={}",
        info.device_name,
        info.vendor_id,
        supports_mesh,
        supports_task,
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

fn has_cap(words: &[u32], cap: u32) -> bool {
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_CAPABILITY && wc == 2 && words[i + 1] == cap {
            return true;
        }
        i += wc;
    }
    false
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

fn tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn aligned_pitch(width: u32, bpp: u32) -> u32 {
    let raw = width * bpp;
    raw.div_ceil(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
}

fn storage_slot(
    stages: u32,
    binding: D3d12ExecShaderBindingSpec,
    res_id: u64,
    size_bytes: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding.spirv_binding,
        kind: binding.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size: size_bytes,
        },
    }
}

fn texel_slot(
    stages: u32,
    binding: D3d12ExecShaderBindingSpec,
    res_id: u64,
    dxgi_format: u32,
    size_bytes: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding.spirv_binding,
        kind: binding.kind,
        stages,
        payload: D3d12ExecResolvedBinding::TexelBuffer {
            resource_id: res_id,
            dxgi_format,
            offset: 0,
            size: size_bytes,
        },
    }
}

fn tex_srv_slot(
    stages: u32,
    binding: D3d12ExecShaderBindingSpec,
    res_id: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding.spirv_binding,
        kind: binding.kind,
        stages,
        payload: D3d12ExecResolvedBinding::texture_srv_2d(res_id, 0, 1),
    }
}

fn point_sampler_slot(stages: u32, binding: D3d12ExecShaderBindingSpec) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding.spirv_binding,
        kind: binding.kind,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: 0,
            address_u: 3,
            address_v: 3,
            address_w: 3,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 0.0,
        },
    }
}

fn copy_buf(dst_id: u64, src_id: u64, num_bytes: u64) -> D3d12ExecCommand {
    D3d12ExecCommand::CopyBufferRegion {
        dst_id,
        dst_offset: 0,
        src_id,
        src_offset: 0,
        num_bytes,
    }
}

fn clear_rtv_zero(resource_id: u64) -> D3d12ExecCommand {
    D3d12ExecCommand::ClearRtv {
        resource_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0; 4],
        rects: Vec::new(),
    }
}

fn read_u32(buf: &[u8], byte_off: usize) -> u32 {
    u32::from_le_bytes(buf[byte_off..byte_off + 4].try_into().unwrap())
}

fn read_i32(buf: &[u8], byte_off: usize) -> i32 {
    i32::from_le_bytes(buf[byte_off..byte_off + 4].try_into().unwrap())
}

fn read_f32(buf: &[u8], byte_off: usize) -> f32 {
    f32::from_bits(read_u32(buf, byte_off))
}

fn read_rgba32f(buf: &[u8], row_pitch: usize, x: usize, y: usize) -> [f32; 4] {
    let base = y * row_pitch + x * 16;
    [
        read_f32(buf, base),
        read_f32(buf, base + 4),
        read_f32(buf, base + 8),
        read_f32(buf, base + 12),
    ]
}

fn read_rgba32u(buf: &[u8], row_pitch: usize, x: usize, y: usize) -> [u32; 4] {
    let base = y * row_pitch + x * 16;
    [
        read_u32(buf, base),
        read_u32(buf, base + 4),
        read_u32(buf, base + 8),
        read_u32(buf, base + 12),
    ]
}

fn u32s_to_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_words(buf: &[u8], count: usize) -> Vec<u32> {
    (0..count).map(|i| read_u32(buf, i * 4)).collect()
}

fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    as_spirv: Option<Vec<u32>>,
    ms_spirv: Option<Vec<u32>>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv,
        ms_spirv,
        ps_spirv,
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
        rtv_formats: [rtv_format; 8],
        dsv_format: 0,
    }
}

fn identity_tlas_instance_bytes(mask: u32, custom_index: u32, sbt_offset: u32) -> [u8; 64] {
    let mut inst = [0u8; 64];
    for (i, val) in [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ]
    .iter()
    .enumerate()
    {
        inst[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let custom_and_mask = (custom_index & 0x00FF_FFFF) | ((mask & 0xFF) << 24);
    inst[48..52].copy_from_slice(&custom_and_mask.to_le_bytes());
    inst[52..56].copy_from_slice(&(sbt_offset & 0x00FF_FFFF).to_le_bytes());
    inst
}

fn find_rb(res_bufs: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    res_bufs
        .iter()
        .find(|(bid, _)| *bid == id)
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
        .1
        .as_slice()
}

// ============================================================================
// Test 1: DX12U Resource-Typed Helper Parameters Live GPU E2E
// ============================================================================

#[test]
fn entry422_dx12u_resource_params_nested_helpers_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("res_params") else {
        return;
    };
    assert!(
        env.supports_mesh && env.supports_task,
        "adapter `{}` must support mesh and task shaders",
        env.info.device_name
    );

    // Common 4x4 RGBA8_UNORM texture filled with exact byte quadruples (R, G, B, A).
    // Pixel (1, 2) -> (64, 128, 192, 255) -> (64/255, 128/255, 192/255, 1.0).
    let mut tex_upload = vec![0u8; 4 * 4 * 4];
    for y in 0..4usize {
        for x in 0..4usize {
            let idx = (y * 4 + x) * 4;
            tex_upload[idx] = ((x * 64) as u32).min(255) as u8;
            tex_upload[idx + 1] = ((y * 64) as u32).min(255) as u8;
            tex_upload[idx + 2] = (((x + y) * 64) as u32).min(255) as u8;
            tex_upload[idx + 3] = 255u8;
        }
    }
    let exp_sample_r = 64u32;
    let exp_sample_g = 128u32;
    let exp_sample_b = 192u32;
    let exp_sample_a = 255u32;

    let raw_in_words: Vec<u32> = vec![101, 202, 303, 404];
    let raw_in_bytes = u32s_to_bytes(&raw_in_words);

    // Struct Item (32 bytes): float4 val; uint tag; uint pad0; uint pad1; uint pad2;
    let make_item = |v: [f32; 4], tag: u32| -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, f) in v.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&f.to_le_bytes());
        }
        out[16..20].copy_from_slice(&tag.to_le_bytes());
        out
    };
    let mut sb_in_bytes = Vec::new();
    for i in 0..4u32 {
        sb_in_bytes.extend_from_slice(&make_item(
            [(i + 1) as f32 * 1.5, (i + 2) as f32 * 2.0, 3.0, 4.0],
            10 + i,
        ));
    }
    let zero_sb = vec![0u8; 128];

    // ---- Part A: ms_6_5 -> ps_6_5 ----
    let ms_hlsl = r#"
        struct Item {
            float4 val;
            uint tag;
            uint pad0;
            uint pad1;
            uint pad2;
        };

        struct OutV {
            float4 pos : SV_Position;
            float4 col : TEXCOORD0;
        };

        ByteAddressBuffer gRawIn : register(t0);
        StructuredBuffer<Item> gSbIn : register(t1);
        Texture2D<float4> gTex : register(t2);
        SamplerState gSamp : register(s0);
        RWByteAddressBuffer gRawOut : register(u0);
        RWStructuredBuffer<Item> gSbOut : register(u1);
        AppendStructuredBuffer<Item> gAppOut : register(u2);

        // Intentionally shadowed names + swapped parameter order (dst before src here,
        // then swapped back in caller).
        uint ReadAddLeaf(RWByteAddressBuffer src, ByteAddressBuffer dst, uint off, uint addVal) {
            uint v = dst.Load(off) + addVal;
            src.Store(off, v);
            return v;
        }

        uint SwapAndShadowOuter(ByteAddressBuffer gRawOut, RWByteAddressBuffer gRawIn, uint off, uint addVal) {
            return ReadAddLeaf(gRawIn, gRawOut, off, addVal);
        }

        float4 SampleTexLeaf(SamplerState s, Texture2D<float4> t, float2 uv) {
            return t.SampleLevel(s, uv, 0.0);
        }

        uint BumpCounterLeaf(RWStructuredBuffer<Item> gSbIn, uint slot, float4 v, uint tagBase) {
            uint c = gSbIn.IncrementCounter();
            Item it;
            it.val = v;
            it.tag = tagBase + c * 10u;
            it.pad0 = c;
            it.pad1 = slot;
            it.pad2 = 777u;
            gSbIn[slot] = it;
            return c;
        }

        void AppendLeaf(AppendStructuredBuffer<Item> target, Item it) {
            target.Append(it);
        }

        void RunAll(
            RWByteAddressBuffer dstRaw,
            ByteAddressBuffer srcRaw,
            StructuredBuffer<Item> srcSb,
            RWStructuredBuffer<Item> dstSb,
            AppendStructuredBuffer<Item> app,
            Texture2D<float4> tex,
            SamplerState samp,
            out float4 sampledOut
        ) {
            uint r0 = SwapAndShadowOuter(srcRaw, dstRaw, 0u, 11u);
            uint r1 = SwapAndShadowOuter(srcRaw, dstRaw, 4u, 22u);
            uint r2 = ReadAddLeaf(dstRaw, srcRaw, 8u, 33u);
            float4 tc = SampleTexLeaf(samp, tex, float2(0.375, 0.625)); // texel (1, 2)
            sampledOut = tc;

            Item baseItem = srcSb.Load(1u);
            uint ctr = BumpCounterLeaf(dstSb, 0u, baseItem.val + tc, baseItem.tag + r0 - 101u);

            Item appItem;
            appItem.val = float4(float(r1), float(r2), float(ctr), tc.a);
            appItem.tag = uint(round(tc.r * 255.0)) * 1000u + uint(round(tc.g * 255.0));
            appItem.pad0 = uint(round(tc.b * 255.0));
            appItem.pad1 = uint(round(tc.a * 255.0));
            appItem.pad2 = 555u;
            AppendLeaf(app, appItem);

            dstRaw.Store(12u, srcRaw.Load(12u) + ctr);
        }

        [numthreads(1, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(out vertices OutV verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3, 1);
            float4 c = float4(0.0, 0.0, 0.0, 1.0);
            RunAll(gRawOut, gRawIn, gSbIn, gSbOut, gAppOut, gTex, gSamp, c);

            OutV v0; v0.pos = float4(-1.0, -1.0, 0.0, 1.0); v0.col = c;
            OutV v1; v1.pos = float4( 3.0, -1.0, 0.0, 1.0); v1.col = c;
            OutV v2; v2.pos = float4(-1.0,  3.0, 0.0, 1.0); v2.col = c;
            verts[0] = v0;
            verts[1] = v1;
            verts[2] = v2;
            tris[0] = uint3(0u, 1u, 2u);
        }

        float4 PSMain(OutV inp) : SV_Target0 {
            return inp.col;
        }
    "#;

    let (ms_spv, ms_bindings) = compile_hlsl_stage(
        "e422_res_params_ms",
        ms_hlsl,
        "MSMain",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "e422_res_params_ps",
        ms_hlsl,
        "PSMain",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    // Confirm transitive UavCounter bindings were propagated from nested helpers.
    let b_raw_in = find_binding(&ms_bindings, 2, 0);
    let b_sb_in = find_binding(&ms_bindings, 2, 1);
    let b_tex = find_binding(&ms_bindings, 1, 2);
    let b_samp = find_binding(&ms_bindings, 3, 0);
    let b_raw_out = find_binding(&ms_bindings, 4, 0);
    let b_sb_out = find_binding(&ms_bindings, 4, 1);
    let b_sb_out_ctr = find_binding(&ms_bindings, 9, 1);
    let b_app_out = find_binding(&ms_bindings, 4, 2);
    let b_app_out_ctr = find_binding(&ms_bindings, 9, 2);

    let pso_ms = default_gfx_pso(
        42201,
        Vec::new(),
        None,
        Some(ms_spv),
        Some(ps_spv),
        merge_bindings(&[&ms_bindings, &ps_bindings]),
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    );

    let sb_ctr_init = 5u32.to_le_bytes();
    let app_ctr_init = 1u32.to_le_bytes();
    let rt_pitch = aligned_pitch(4, 16);

    let res_ms = env
        .exec
        .execute_batch(
            &[
                tex2d_spec(100, 4, 4, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
                tex2d_spec(101, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false),
                buf_spec(102, 256, true, false),
                buf_spec(103, 64, true, false),
                buf_spec(104, 128, true, false),
                buf_spec(105, 64, false, false),
                buf_spec(106, 128, false, false),
                buf_spec(107, 16, true, false),
                buf_spec(108, 128, false, false),
                buf_spec(109, 16, true, false),
                // Readbacks
                buf_spec(110, 64, false, true),
                buf_spec(111, 128, false, true),
                buf_spec(112, 16, false, true),
                buf_spec(113, 128, false, true),
                buf_spec(114, 16, false, true),
                buf_spec(115, u64::from(rt_pitch) * 4, false, true),
            ],
            &[
                (102, &tex_upload),
                (103, &raw_in_bytes),
                (104, &sb_in_bytes),
                (105, &[0u8; 64]),
                (106, &zero_sb),
                (107, &sb_ctr_init),
                (108, &zero_sb),
                (109, &app_ctr_init),
            ],
            &[
                (110, 16),
                (111, 128),
                (112, 4),
                (113, 128),
                (114, 4),
                (115, (rt_pitch * 4) as usize),
            ],
            &[pso_ms],
            &[],
            &[
                D3d12ExecCommand::CopyBufferToTexture {
                    dst_tex_id: 101,
                    dst_mip: 0,
                    dst_array_slice: 0,
                    dst_x: 0,
                    dst_y: 0,
                    dst_z: 0,
                    src_buf_id: 102,
                    src_offset: 0,
                    row_pitch: 16,
                    width: 4,
                    height: 4,
                    depth: 1,
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(100, 0)],
                    dsv: None,
                },
                clear_rtv_zero(100),
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                D3d12ExecCommand::DispatchMesh {
                    pso_id: 42201,
                    bindings: vec![
                        storage_slot(SHADER_STAGE_MESH_EXT, b_raw_in, 103, 64),
                        storage_slot(SHADER_STAGE_MESH_EXT, b_sb_in, 104, 128),
                        tex_srv_slot(SHADER_STAGE_MESH_EXT, b_tex, 101),
                        point_sampler_slot(SHADER_STAGE_MESH_EXT, b_samp),
                        storage_slot(SHADER_STAGE_MESH_EXT, b_raw_out, 105, 64),
                        storage_slot(SHADER_STAGE_MESH_EXT, b_sb_out, 106, 128),
                        storage_slot(SHADER_STAGE_MESH_EXT, b_sb_out_ctr, 107, 16),
                        storage_slot(SHADER_STAGE_MESH_EXT, b_app_out, 108, 128),
                        storage_slot(SHADER_STAGE_MESH_EXT, b_app_out_ctr, 109, 16),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                copy_buf(110, 105, 16),
                copy_buf(111, 106, 128),
                copy_buf(112, 107, 4),
                copy_buf(113, 108, 128),
                copy_buf(114, 109, 4),
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: 115,
                    dst_offset: 0,
                    row_pitch: rt_pitch,
                    width: 4,
                    height: 4,
                    src_tex_id: 100,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            None,
        )
        .expect("entry422 test1 ms_6_5 resource helper params");

    let raw_out = read_words(find_rb(&res_ms.readback_buffers, 110), 4);
    assert_eq!(
        raw_out,
        vec![112, 224, 336, 409],
        "ms_6_5 swapped/shadowed BAB helper output"
    );
    let sb_out_rb = find_rb(&res_ms.readback_buffers, 111);
    let sb_ctr_out = read_u32(find_rb(&res_ms.readback_buffers, 112), 0);
    let app_out_rb = find_rb(&res_ms.readback_buffers, 113);
    let app_ctr_out = read_u32(find_rb(&res_ms.readback_buffers, 114), 0);
    assert_eq!(sb_ctr_out, 6, "ms_6_5 transitive IncrementCounter final");
    assert_eq!(app_ctr_out, 2, "ms_6_5 transitive Append final");
    assert_eq!(
        read_f32(sb_out_rb, 0),
        3.0 + (exp_sample_r as f32 / 255.0),
        "ms_6_5 sb_out[0].val.x"
    );
    assert_eq!(
        read_u32(sb_out_rb, 16),
        11 + 11 + 50,
        "ms_6_5 sb_out[0].tag (base_tag + r0_delta + ctr*10)"
    );
    assert_eq!(read_u32(sb_out_rb, 20), 5, "ms_6_5 sb_out[0].pad0 (ctr)");
    assert_eq!(read_u32(sb_out_rb, 28), 777, "ms_6_5 sb_out[0].pad2");
    // Append wrote to slot 1 (byte offset 32).
    assert_eq!(read_f32(app_out_rb, 32), 224.0, "ms_6_5 app_out[1].val.x");
    assert_eq!(read_f32(app_out_rb, 36), 336.0, "ms_6_5 app_out[1].val.y");
    assert_eq!(read_f32(app_out_rb, 40), 5.0, "ms_6_5 app_out[1].val.z");
    assert_eq!(
        read_u32(app_out_rb, 48),
        exp_sample_r * 1000 + exp_sample_g,
        "ms_6_5 app_out[1].tag"
    );
    assert_eq!(
        read_u32(app_out_rb, 52),
        exp_sample_b,
        "ms_6_5 app_out[1].pad0"
    );
    assert_eq!(
        read_u32(app_out_rb, 56),
        exp_sample_a,
        "ms_6_5 app_out[1].pad1"
    );
    let px = read_rgba32f(
        find_rb(&res_ms.readback_buffers, 115),
        rt_pitch as usize,
        1,
        1,
    );
    // Non-dyadic UNORM->float conversions (e.g., 192/255) may differ by 1 ULP between
    // reciprocal multiply (Lavapipe) and divide (RTX 4060 Ti); alpha 255/255 is exact.
    for (ch, (&got_f, &exp_u8)) in px[..3]
        .iter()
        .zip([exp_sample_r, exp_sample_g, exp_sample_b].iter())
        .enumerate()
    {
        let exp_f = exp_u8 as f32 / 255.0;
        assert!(
            got_f.to_bits().abs_diff(exp_f.to_bits()) <= 1,
            "ms_6_5 sampled texture ch={ch} exceeded 1 ULP: got={got_f} (0x{:08x}) exp={exp_f} (0x{:08x})",
            got_f.to_bits(),
            exp_f.to_bits()
        );
        assert_eq!(
            (got_f * 255.0).round() as u32,
            exp_u8,
            "ms_6_5 sampled texture ch={ch} exact byte mismatch"
        );
    }
    assert_eq!(
        px[3].to_bits(),
        1.0f32.to_bits(),
        "ms_6_5 sampled texture A pixel"
    );

    // ---- Part B: as_6_5 -> ms_6_5 ----
    let as_ms_hlsl = r#"
        struct Item {
            float4 val;
            uint tag;
            uint pad0;
            uint pad1;
            uint pad2;
        };
        struct Payload {
            uint rawSum;
            uint ctrVal;
            uint texPacked;
        };
        struct OutV {
            float4 pos : SV_Position;
            uint packed : TEXCOORD0;
        };

        groupshared Payload gPayload;

        ByteAddressBuffer gRawIn : register(t0);
        StructuredBuffer<Item> gSbIn : register(t1);
        Texture2D<float4> gTex : register(t2);
        SamplerState gSamp : register(s0);
        RWByteAddressBuffer gRawOut : register(u0);
        RWStructuredBuffer<Item> gSbOut : register(u1);
        AppendStructuredBuffer<Item> gAppOut : register(u2);

        void WriteSwapped(RWByteAddressBuffer gRawIn, ByteAddressBuffer gRawOut, uint off, uint v) {
            gRawIn.Store(off, gRawOut.Load(off) + v);
        }

        uint HelperCounter(RWStructuredBuffer<Item> dst, StructuredBuffer<Item> src, uint idx, float4 tc) {
            uint c = dst.IncrementCounter();
            Item it = src.Load(idx);
            it.val = it.val + tc;
            it.tag = it.tag + c;
            dst[idx] = it;
            return c;
        }

        void HelperAppend(AppendStructuredBuffer<Item> app, uint tag) {
            Item it;
            it.val = float4(1.0, 2.0, 3.0, 4.0);
            it.tag = tag;
            it.pad0 = 0u;
            it.pad1 = 0u;
            it.pad2 = 0u;
            app.Append(it);
        }

        float4 HelperSample(Texture2D<float4> tex, SamplerState samp, float2 uv) {
            return tex.SampleLevel(samp, uv, 0.0);
        }

        [numthreads(1, 1, 1)]
        void ASMain(uint tid : SV_GroupIndex) {
            WriteSwapped(gRawOut, gRawIn, 0u, 50u);
            float4 tc = HelperSample(gTex, gSamp, float2(0.375, 0.625));
            uint c = HelperCounter(gSbOut, gSbIn, 2u, tc);
            uint packed = uint(round(tc.r * 255.0))
                | (uint(round(tc.g * 255.0)) << 8u)
                | (uint(round(tc.b * 255.0)) << 16u)
                | (uint(round(tc.a * 255.0)) << 24u);
            HelperAppend(gAppOut, packed + c);
            gPayload.rawSum = gRawIn.Load(0u) + 50u;
            gPayload.ctrVal = c;
            gPayload.texPacked = packed;
            DispatchMesh(1, 1, 1, gPayload);
        }

        void MeshStorePayload(RWByteAddressBuffer dst, uint v0, uint v1) {
            dst.Store(4u, v0);
            dst.Store(8u, v1);
        }

        [numthreads(1, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(in payload Payload p, out vertices OutV verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3, 1);
            MeshStorePayload(gRawOut, p.rawSum, p.ctrVal);
            OutV v0; v0.pos = float4(-1.0, -1.0, 0.0, 1.0); v0.packed = p.texPacked;
            OutV v1; v1.pos = float4( 3.0, -1.0, 0.0, 1.0); v1.packed = p.texPacked;
            OutV v2; v2.pos = float4(-1.0,  3.0, 0.0, 1.0); v2.packed = p.texPacked;
            verts[0] = v0; verts[1] = v1; verts[2] = v2;
            tris[0] = uint3(0u, 1u, 2u);
        }

        uint4 PSMain(OutV inp) : SV_Target0 {
            return uint4(inp.packed, 1u, 2u, 3u);
        }
    "#;

    let (as_spv, as_bindings) = compile_hlsl_stage(
        "e422_res_params_as",
        as_ms_hlsl,
        "ASMain",
        "as_6_5",
        ShaderStage::Amplification,
        AS_BINDING_OFFSET,
    );
    let (ms2_spv, ms2_bindings) = compile_hlsl_stage(
        "e422_res_params_as_ms",
        as_ms_hlsl,
        "MSMain",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (ps2_spv, ps2_bindings) = compile_hlsl_stage(
        "e422_res_params_as_ps",
        as_ms_hlsl,
        "PSMain",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let pso_as_ms = default_gfx_pso(
        42202,
        Vec::new(),
        Some(as_spv),
        Some(ms2_spv),
        Some(ps2_spv),
        merge_bindings(&[&as_bindings, &ms2_bindings, &ps2_bindings]),
        DXGI_FORMAT_R32G32B32A32_UINT,
    );

    let a_raw_in = find_binding(&as_bindings, 2, 0);
    let a_sb_in = find_binding(&as_bindings, 2, 1);
    let a_tex = find_binding(&as_bindings, 1, 2);
    let a_samp = find_binding(&as_bindings, 3, 0);
    let a_raw_out = find_binding(&as_bindings, 4, 0);
    let a_sb_out = find_binding(&as_bindings, 4, 1);
    let a_sb_out_ctr = find_binding(&as_bindings, 9, 1);
    let a_app_out = find_binding(&as_bindings, 4, 2);
    let a_app_out_ctr = find_binding(&as_bindings, 9, 2);
    let m_raw_out = find_binding(&ms2_bindings, 4, 0);

    let exp_packed =
        exp_sample_r | (exp_sample_g << 8) | (exp_sample_b << 16) | (exp_sample_a << 24);
    let as_sb_ctr_init = 2u32.to_le_bytes();
    let as_app_ctr_init = 0u32.to_le_bytes();

    let res_as = env
        .exec
        .execute_batch(
            &[
                tex2d_spec(120, 4, 4, DXGI_FORMAT_R32G32B32A32_UINT, true),
                tex2d_spec(121, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false),
                buf_spec(122, 256, true, false),
                buf_spec(123, 64, true, false),
                buf_spec(124, 128, true, false),
                buf_spec(125, 64, false, false),
                buf_spec(126, 128, false, false),
                buf_spec(127, 16, true, false),
                buf_spec(128, 128, false, false),
                buf_spec(129, 16, true, false),
                buf_spec(130, 64, false, true),
                buf_spec(131, 128, false, true),
                buf_spec(132, 16, false, true),
                buf_spec(133, 128, false, true),
                buf_spec(134, 16, false, true),
                buf_spec(135, u64::from(rt_pitch) * 4, false, true),
            ],
            &[
                (122, &tex_upload),
                (123, &raw_in_bytes),
                (124, &sb_in_bytes),
                (125, &[0u8; 64]),
                (126, &zero_sb),
                (127, &as_sb_ctr_init),
                (128, &zero_sb),
                (129, &as_app_ctr_init),
            ],
            &[
                (130, 12),
                (131, 128),
                (132, 4),
                (133, 32),
                (134, 4),
                (135, (rt_pitch * 4) as usize),
            ],
            &[pso_as_ms],
            &[],
            &[
                D3d12ExecCommand::CopyBufferToTexture {
                    dst_tex_id: 121,
                    dst_mip: 0,
                    dst_array_slice: 0,
                    dst_x: 0,
                    dst_y: 0,
                    dst_z: 0,
                    src_buf_id: 122,
                    src_offset: 0,
                    row_pitch: 16,
                    width: 4,
                    height: 4,
                    depth: 1,
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(120, 0)],
                    dsv: None,
                },
                clear_rtv_zero(120),
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                D3d12ExecCommand::DispatchMesh {
                    pso_id: 42202,
                    bindings: vec![
                        storage_slot(SHADER_STAGE_TASK_EXT, a_raw_in, 123, 64),
                        storage_slot(SHADER_STAGE_TASK_EXT, a_sb_in, 124, 128),
                        tex_srv_slot(SHADER_STAGE_TASK_EXT, a_tex, 121),
                        point_sampler_slot(SHADER_STAGE_TASK_EXT, a_samp),
                        storage_slot(SHADER_STAGE_TASK_EXT, a_raw_out, 125, 64),
                        storage_slot(SHADER_STAGE_TASK_EXT, a_sb_out, 126, 128),
                        storage_slot(SHADER_STAGE_TASK_EXT, a_sb_out_ctr, 127, 16),
                        storage_slot(SHADER_STAGE_TASK_EXT, a_app_out, 128, 128),
                        storage_slot(SHADER_STAGE_TASK_EXT, a_app_out_ctr, 129, 16),
                        storage_slot(SHADER_STAGE_MESH_EXT, m_raw_out, 125, 64),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                copy_buf(130, 125, 12),
                copy_buf(131, 126, 128),
                copy_buf(132, 127, 4),
                copy_buf(133, 128, 32),
                copy_buf(134, 129, 4),
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: 135,
                    dst_offset: 0,
                    row_pitch: rt_pitch,
                    width: 4,
                    height: 4,
                    src_tex_id: 120,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            None,
        )
        .expect("entry422 test1 as_6_5->ms_6_5 resource helper params");

    assert_eq!(
        read_words(find_rb(&res_as.readback_buffers, 130), 3),
        vec![151, 151, 2],
        "as_6_5->ms_6_5 raw output"
    );
    assert_eq!(
        read_u32(find_rb(&res_as.readback_buffers, 132), 0),
        3,
        "as_6_5 sb_out final counter"
    );
    assert_eq!(
        read_u32(find_rb(&res_as.readback_buffers, 134), 0),
        1,
        "as_6_5 app_out final counter"
    );
    let as_sb = find_rb(&res_as.readback_buffers, 131);
    assert_eq!(read_u32(as_sb, 64 + 16), 12 + 2, "as_6_5 sb_out[2].tag");
    assert_eq!(
        read_u32(find_rb(&res_as.readback_buffers, 133), 16),
        exp_packed + 2,
        "as_6_5 app_out[0].tag"
    );
    assert_eq!(
        read_rgba32u(
            find_rb(&res_as.readback_buffers, 135),
            rt_pitch as usize,
            1,
            1
        ),
        [exp_packed, 1, 2, 3],
        "as_6_5->ms_6_5 pixel packed texture sample"
    );

    // ---- Part C: lib_6_5 DXR ----
    if !env.info.capabilities.ray_tracing_pipeline {
        eprintln!("[entry422 skip] test1 lib_6_5 DXR skipped: no RT pipeline support");
        return;
    }

    let dxr_hlsl = r#"
        struct Item {
            float4 val;
            uint tag;
            uint pad0;
            uint pad1;
            uint pad2;
        };
        struct RayPayload {
            uint hitTag;
            float hitVal;
        };

        RaytracingAccelerationStructure gTlas : register(t0);
        ByteAddressBuffer gRawIn : register(t1);
        StructuredBuffer<Item> gSbIn : register(t2);
        Texture2D<float4> gTex : register(t3);
        SamplerState gSamp : register(s0);
        RWByteAddressBuffer gRawOut : register(u0);
        RWStructuredBuffer<Item> gSbOut : register(u1);
        AppendStructuredBuffer<Item> gAppOut : register(u2);

        void TraceLeaf(
            RaytracingAccelerationStructure gRawOut,
            float3 orig,
            inout RayPayload p
        ) {
            RayDesc ray;
            ray.Origin = orig;
            ray.Direction = float3(0.0, 0.0, 1.0);
            ray.TMin = 0.01;
            ray.TMax = 100.0;
            TraceRay(gRawOut, 0u, 0xFFu, 0u, 0u, 0u, ray, p);
        }

        uint NestedTraceAndRecord(
            RaytracingAccelerationStructure accel,
            ByteAddressBuffer srcRaw,
            RWByteAddressBuffer dstRaw,
            StructuredBuffer<Item> srcSb,
            RWStructuredBuffer<Item> dstSb,
            AppendStructuredBuffer<Item> app,
            Texture2D<float4> tex,
            SamplerState samp,
            uint lane
        ) {
            float3 orig = (lane == 0u) ? float3(0.0, 0.0, 0.0) : float3(50.0, 50.0, 0.0);
            RayPayload p;
            p.hitTag = 0u;
            p.hitVal = 0.0;
            TraceLeaf(accel, orig, p);

            float4 tc = tex.SampleLevel(samp, float2(0.375, 0.625), 0.0);
            uint packed = uint(round(tc.r * 255.0))
                | (uint(round(tc.g * 255.0)) << 8u)
                | (uint(round(tc.b * 255.0)) << 16u);
            uint rv = srcRaw.Load(lane * 4u);
            dstRaw.Store(lane * 4u, rv + p.hitTag + packed);

            uint c = dstSb.IncrementCounter();
            Item it = srcSb.Load(lane);
            it.val = it.val + float4(p.hitVal, tc.r, tc.g, tc.b);
            it.tag = it.tag + p.hitTag + c;
            dstSb[lane] = it;
            app.Append(it);
            return c;
        }

        [shader("raygeneration")]
        void RayGen() {
            uint3 idx = DispatchRaysIndex();
            NestedTraceAndRecord(
                gTlas, gRawIn, gRawOut, gSbIn, gSbOut, gAppOut, gTex, gSamp, idx.x
            );
        }

        [shader("closesthit")]
        void ClosestHit(inout RayPayload p, in BuiltInTriangleIntersectionAttributes a) {
            p.hitTag = 100u;
            p.hitVal = 7.0;
        }

        [shader("miss")]
        void Miss(inout RayPayload p) {
            p.hitTag = 200u;
            p.hitVal = 13.0;
        }
    "#;

    let (rg_spv, rg_bindings) = compile_hlsl_stage(
        "e422_res_params_rg",
        dxr_hlsl,
        "RayGen",
        "lib_6_5",
        ShaderStage::RayGeneration,
        0,
    );
    let (ch_spv, ch_bindings) = compile_hlsl_stage(
        "e422_res_params_ch",
        dxr_hlsl,
        "ClosestHit",
        "lib_6_5",
        ShaderStage::ClosestHit,
        0,
    );
    let (ms_rt_spv, miss_bindings) = compile_hlsl_stage(
        "e422_res_params_miss",
        dxr_hlsl,
        "Miss",
        "lib_6_5",
        ShaderStage::Miss,
        0,
    );

    let rt_pso = D3d12ExecRtPsoSpec {
        id: 42203,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RayGen".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg_spv,
                bindings: rg_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "ClosestHit".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch_spv,
                bindings: ch_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "Miss".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: ms_rt_spv,
                bindings: miss_bindings.clone(),
            },
        ],
        hit_groups: vec![D3d12ExecRtHitGroupSpec {
            name: "HG_ResParams".to_owned(),
            group_type: 0,
            closest_hit_export: Some("ClosestHit".to_owned()),
            any_hit_export: None,
            intersection_export: None,
        }],
        max_recursion_depth: 1,
    };

    let rt_handles = env
        .exec
        .ensure_rt_pso(&rt_pso)
        .expect("entry422 test1 ensure_rt_pso");
    let sbt_align = SbtAlignment::from_adapter_props(
        env.info.rt_shader_group_handle_size,
        env.info.rt_shader_group_handle_alignment,
        env.info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        sbt_align,
        SbtRecord::handle_only(&rt_handles["RayGen"]),
        &[SbtRecord::handle_only(&rt_handles["Miss"])],
        &[SbtRecord::handle_only(&rt_handles["HG_ResParams"])],
        &[],
    )
    .expect("entry422 test1 pack SBT");

    let verts: [f32; 9] = [-2.0, -2.0, 5.0, 2.0, -2.0, 5.0, 0.0, 2.0, 5.0];
    let vert_bytes = f32s_to_bytes(&verts);
    let inst_bytes = identity_tlas_instance_bytes(0xFF, 0, 0);
    let tri_geom = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: 140,
        vertex_offset: 0,
        vertex_stride: 12,
        vertex_count: 3,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];
    let blas_info = env
        .exec
        .query_rt_as_prebuild_info(false, &tri_geom, 0)
        .expect("entry422 test1 blas build sizes");
    let tlas_info = env
        .exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("entry422 test1 tlas build sizes");

    let r_tlas = find_binding(&rg_bindings, 11, 0);
    let r_raw_in = find_binding(&rg_bindings, 2, 1);
    let r_sb_in = find_binding(&rg_bindings, 2, 2);
    let r_tex = find_binding(&rg_bindings, 1, 3);
    let r_samp = find_binding(&rg_bindings, 3, 0);
    let r_raw_out = find_binding(&rg_bindings, 4, 0);
    let r_sb_out = find_binding(&rg_bindings, 4, 1);
    let r_sb_out_ctr = find_binding(&rg_bindings, 9, 1);
    let r_app_out = find_binding(&rg_bindings, 4, 2);
    let r_app_out_ctr = find_binding(&rg_bindings, 9, 2);

    let res_rt = env
        .exec
        .execute_batch(
            &[
                buf_spec(140, 256, true, false),
                buf_spec(
                    141,
                    blas_info.result_data_max_size_bytes.max(4096),
                    false,
                    false,
                ),
                buf_spec(
                    142,
                    tlas_info.result_data_max_size_bytes.max(4096),
                    false,
                    false,
                ),
                buf_spec(
                    143,
                    blas_info
                        .scratch_data_size_bytes
                        .max(tlas_info.scratch_data_size_bytes)
                        .max(65536),
                    false,
                    false,
                ),
                buf_spec(144, 256, true, false),
                buf_spec(145, sbt_layout.total_bytes.max(256), true, false),
                tex2d_spec(146, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false),
                buf_spec(147, 256, true, false),
                buf_spec(148, 64, true, false),
                buf_spec(149, 128, true, false),
                buf_spec(150, 64, false, false),
                buf_spec(151, 128, false, false),
                buf_spec(152, 16, true, false),
                buf_spec(153, 128, false, false),
                buf_spec(154, 16, true, false),
                // Readbacks
                buf_spec(155, 64, false, true),
                buf_spec(156, 128, false, true),
                buf_spec(157, 16, false, true),
                buf_spec(158, 128, false, true),
                buf_spec(159, 16, false, true),
            ],
            &[
                (140, &vert_bytes),
                (144, &inst_bytes),
                (145, &sbt_bytes),
                (147, &tex_upload),
                (148, &raw_in_bytes),
                (149, &sb_in_bytes),
                (150, &[0u8; 64]),
                (151, &zero_sb),
                (152, &[0u8; 4]),
                (153, &zero_sb),
                (154, &[0u8; 4]),
            ],
            &[(155, 8), (156, 64), (157, 4), (158, 64), (159, 4)],
            &[],
            &[],
            &[
                D3d12ExecCommand::CopyBufferToTexture {
                    dst_tex_id: 146,
                    dst_mip: 0,
                    dst_array_slice: 0,
                    dst_x: 0,
                    dst_y: 0,
                    dst_z: 0,
                    src_buf_id: 147,
                    src_offset: 0,
                    row_pitch: 16,
                    width: 4,
                    height: 4,
                    depth: 1,
                },
                D3d12ExecCommand::BuildRaytracingAs {
                    dst_res_id: 141,
                    dst_offset: 0,
                    scratch_res_id: 143,
                    scratch_offset: 0,
                    inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_geom.to_vec()),
                },
                D3d12ExecCommand::BuildRaytracingAs {
                    dst_res_id: 142,
                    dst_offset: 0,
                    scratch_res_id: 143,
                    scratch_offset: 0,
                    inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                        instance_buf_id: 144,
                        instance_buf_offset: 0,
                        instance_count: 1,
                        instance_blas_targets: vec![(141, 0)],
                    },
                },
                D3d12ExecCommand::TraceRays {
                    pso_id: rt_pso.id,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: r_tlas.spirv_binding,
                            kind: r_tlas.kind,
                            stages: SHADER_STAGE_ALL_RT_KHR,
                            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                                resource_id: 142,
                                offset: 0,
                            },
                        },
                        storage_slot(SHADER_STAGE_ALL_RT_KHR, r_raw_in, 148, 64),
                        storage_slot(SHADER_STAGE_ALL_RT_KHR, r_sb_in, 149, 128),
                        tex_srv_slot(SHADER_STAGE_ALL_RT_KHR, r_tex, 146),
                        point_sampler_slot(SHADER_STAGE_ALL_RT_KHR, r_samp),
                        storage_slot(SHADER_STAGE_ALL_RT_KHR, r_raw_out, 150, 64),
                        storage_slot(SHADER_STAGE_ALL_RT_KHR, r_sb_out, 151, 128),
                        storage_slot(SHADER_STAGE_ALL_RT_KHR, r_sb_out_ctr, 152, 16),
                        storage_slot(SHADER_STAGE_ALL_RT_KHR, r_app_out, 153, 128),
                        storage_slot(SHADER_STAGE_ALL_RT_KHR, r_app_out_ctr, 154, 16),
                    ],
                    raygen: sbt_layout.raygen.to_dispatch_region(145),
                    miss: sbt_layout.miss.to_dispatch_region(145),
                    hit_group: sbt_layout.hit_group.to_dispatch_region(145),
                    callable: sbt_layout.callable.to_dispatch_region(145),
                    width: 2,
                    height: 1,
                    depth: 1,
                },
                copy_buf(155, 150, 8),
                copy_buf(156, 151, 64),
                copy_buf(157, 152, 4),
                copy_buf(158, 153, 64),
                copy_buf(159, 154, 4),
            ],
            None,
        )
        .expect("entry422 test1 lib_6_5 DXR resource helper params");

    let exp_rgb_packed = exp_sample_r | (exp_sample_g << 8) | (exp_sample_b << 16);
    assert_eq!(
        read_words(find_rb(&res_rt.readback_buffers, 155), 2),
        vec![101 + 100 + exp_rgb_packed, 202 + 200 + exp_rgb_packed],
        "lib_6_5 TraceRay in nested helper raw output"
    );
    assert_eq!(
        read_u32(find_rb(&res_rt.readback_buffers, 157), 0),
        2,
        "lib_6_5 sb_out final counter"
    );
    assert_eq!(
        read_u32(find_rb(&res_rt.readback_buffers, 159), 0),
        2,
        "lib_6_5 app_out final counter"
    );
    let rt_sb = find_rb(&res_rt.readback_buffers, 156);
    // Lane 0 hit ClosestHit (+7.0, +100), lane 1 hit Miss (+13.0, +200). Counter values are {0, 1}.
    let c0 = read_u32(rt_sb, 16) - (10 + 100);
    let c1 = read_u32(rt_sb, 32 + 16) - (11 + 200);
    assert!(
        (c0 == 0 && c1 == 1) || (c0 == 1 && c1 == 0),
        "lib_6_5 sb_out counter tags must be permutation of {{0, 1}}, got ({c0}, {c1})"
    );
    assert_eq!(read_f32(rt_sb, 0), 1.5 + 7.0, "lib_6_5 hit val.x");
    assert_eq!(read_f32(rt_sb, 32), 3.0 + 13.0, "lib_6_5 miss val.x");
    // Append buffer must contain both items with tags (10+100+c0) and (11+200+c1).
    let rt_app = find_rb(&res_rt.readback_buffers, 158);
    let mut app_tags = [read_u32(rt_app, 16), read_u32(rt_app, 32 + 16)];
    app_tags.sort();
    let mut exp_tags = [10 + 100 + c0, 11 + 200 + c1];
    exp_tags.sort();
    assert_eq!(app_tags, exp_tags, "lib_6_5 appended items tags");
}

// ============================================================================
// Test 2: Cross-Backend Matrix Row-Indexing & Packing Parity Live GPU E2E
// ============================================================================

#[test]
fn entry422_matrix_row_indexing_packing_parity_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("mat_parity") else {
        return;
    };
    assert!(
        env.supports_mesh,
        "adapter `{}` must support mesh shaders",
        env.info.device_name
    );

    // Input layout (256 bytes = 64 u32 words):
    //   0..64:   MatPack44 { float4x4 col; }            (default column-major)
    //  64..128:  RowMatPack44 { row_major float4x4 r; } (row-major)
    // 128..176:  MatPack34 { float3x4 col; }            (default column-major, 12 floats)
    // 176..224:  RowMatPack34 { row_major float3x4 r; } (row-major, 12 floats)
    let mut in_f32 = vec![0.0f32; 56];
    // Distinct small integers/halves so all multiplies and sums are 100% bit-exact.
    for i in 0..16 {
        in_f32[i] = (i as f32) * 0.5 + 1.0; // col 4x4
        in_f32[16 + i] = (i as f32) * 0.5 + 2.0; // row 4x4
    }
    for i in 0..12 {
        in_f32[32 + i] = (i as f32) + 1.0; // col 3x4
        in_f32[44 + i] = (i as f32) + 3.0; // row 3x4
    }
    let in_bytes = f32s_to_bytes(&in_f32);

    // Compute exact CPU ground truth for all 64 output words (256 bytes):
    //   0..16:  modified col-major float4x4 (word i = col*4 + row, delta by row = i%4)
    //  16..32:  modified row_major float4x4 (word i = row*4 + col, delta by row = i/4)
    //  32..36:  mul(col44, v4) where v4 = (1, 2, 3, 4)
    //  36..40:  mul(row44, v4) where v4 = (1, 2, 3, 4)
    //  40..44:  mul(v4, col44) where v4 = (1, 2, 3, 4)
    //  44..48:  mul(col34, v4) (3 floats) + col34[1][3]
    //  48..52:  mul(row34, v4) (3 floats) + row34[1][3]
    //  52..56:  [col34[1][0], col34[0][1], row34[1][0], row34[0][1]]
    let deltas = [0.25f32, 1.0, 2.0, 4.0];
    let mut col44 = [[0.0f32; 4]; 4];
    let mut row44 = [[0.0f32; 4]; 4];
    let mut col34 = [[0.0f32; 4]; 3];
    let mut row34 = [[0.0f32; 4]; 3];
    for r in 0..4 {
        for c in 0..4 {
            col44[r][c] = in_f32[c * 4 + r] + deltas[r];
            row44[r][c] = in_f32[16 + r * 4 + c] + deltas[r];
        }
    }
    col44[1][2] = 99.0;
    row44[1][2] = 77.0;
    for r in 0..3 {
        for c in 0..4 {
            col34[r][c] = in_f32[32 + c * 3 + r];
            row34[r][c] = in_f32[44 + r * 4 + c];
        }
    }
    let v4 = [1.0f32, 2.0, 3.0, 4.0];
    let mut exp_f32 = vec![0.0f32; 56];
    for r in 0..4 {
        for c in 0..4 {
            exp_f32[c * 4 + r] = col44[r][c];
            exp_f32[16 + r * 4 + c] = row44[r][c];
        }
    }
    for r in 0..4 {
        exp_f32[32 + r] = (0..4).map(|c| col44[r][c] * v4[c]).sum();
        exp_f32[36 + r] = (0..4).map(|c| row44[r][c] * v4[c]).sum();
    }
    for c in 0..4 {
        exp_f32[40 + c] = (0..4).map(|r| v4[r] * col44[r][c]).sum();
    }
    for r in 0..3 {
        exp_f32[44 + r] = (0..4).map(|c| col34[r][c] * v4[c]).sum();
        exp_f32[48 + r] = (0..4).map(|c| row34[r][c] * v4[c]).sum();
    }
    exp_f32[47] = col34[1][3];
    exp_f32[51] = row34[1][3];
    exp_f32[52] = col34[1][0];
    exp_f32[53] = col34[0][1];
    exp_f32[54] = row34[1][0];
    exp_f32[55] = row34[0][1];
    let exp_words: Vec<u32> = exp_f32.iter().map(|v| v.to_bits()).collect();

    let mat_hlsl = r#"
        struct Col44 { float4x4 m; };
        struct Row44 { row_major float4x4 m; };
        struct Col34 { float3x4 m; };
        struct Row34 { row_major float3x4 m; };

        ByteAddressBuffer gIn : register(t0);
        RWByteAddressBuffer gOut : register(u0);

        void RunMatrixParity() {
            Col44 c44 = gIn.Load<Col44>(0u);
            Row44 r44 = gIn.Load<Row44>(64u);
            Col34 c34 = gIn.Load<Col34>(128u);
            Row34 r34 = gIn.Load<Row34>(176u);

            c44.m[0] = c44.m[0] + float4(0.25, 0.25, 0.25, 0.25);
            c44.m[1] = c44.m[1] + float4(1.0, 1.0, 1.0, 1.0);
            c44.m[2] = c44.m[2] + float4(2.0, 2.0, 2.0, 2.0);
            c44.m[3] = c44.m[3] + float4(4.0, 4.0, 4.0, 4.0);
            c44.m[1].z = 99.0;

            r44.m[0] = r44.m[0] + float4(0.25, 0.25, 0.25, 0.25);
            r44.m[1] = r44.m[1] + float4(1.0, 1.0, 1.0, 1.0);
            r44.m[2] = r44.m[2] + float4(2.0, 2.0, 2.0, 2.0);
            r44.m[3] = r44.m[3] + float4(4.0, 4.0, 4.0, 4.0);
            r44.m[1].z = 77.0;

            gOut.Store<Col44>(0u, c44);
            gOut.Store<Row44>(64u, r44);

            float4 v = float4(1.0, 2.0, 3.0, 4.0);
            float4 mvCol = mul(c44.m, v);
            float4 mvRow = mul(r44.m, v);
            float4 vmCol = mul(v, c44.m);
            gOut.Store<float4>(128u, mvCol);
            gOut.Store<float4>(144u, mvRow);
            gOut.Store<float4>(160u, vmCol);

            float3 m34Col = mul(c34.m, v);
            float3 m34Row = mul(r34.m, v);
            float4 c34r1 = c34.m[1];
            float4 r34r1 = r34.m[1];
            gOut.Store<float4>(176u, float4(m34Col, c34r1.w));
            gOut.Store<float4>(192u, float4(m34Row, r34r1.w));
            gOut.Store<float4>(
                208u,
                float4(c34.m[1][0], c34.m[0][1], r34.m[1][0], r34.m[0][1])
            );
        }

        [numthreads(1, 1, 1)]
        void CSMain() {
            RunMatrixParity();
        }

        struct VsOut { float4 pos : SV_Position; };

        VsOut VSMain(uint vid : SV_VertexID) {
            if (vid == 0u) {
                RunMatrixParity();
            }
            VsOut o;
            float2 pts[3] = {
                float2(-1.0, -1.0),
                float2( 3.0, -1.0),
                float2(-1.0,  3.0)
            };
            o.pos = float4(pts[vid], 0.0, 1.0);
            return o;
        }

        [numthreads(1, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(out vertices VsOut verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3, 1);
            RunMatrixParity();
            VsOut v0; v0.pos = float4(-1.0, -1.0, 0.0, 1.0);
            VsOut v1; v1.pos = float4( 3.0, -1.0, 0.0, 1.0);
            VsOut v2; v2.pos = float4(-1.0,  3.0, 0.0, 1.0);
            verts[0] = v0; verts[1] = v1; verts[2] = v2;
            tris[0] = uint3(0u, 1u, 2u);
        }

        float4 PSMain(VsOut inp) : SV_Target0 {
            return float4(1.0, 0.0, 0.0, 1.0);
        }

        [shader("raygeneration")]
        void RayGen() {
            RunMatrixParity();
        }
    "#;

    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "e422_mat_cs",
        mat_hlsl,
        "CSMain",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "e422_mat_vs",
        mat_hlsl,
        "VSMain",
        "vs_6_5",
        ShaderStage::Vertex,
        VS_BINDING_OFFSET,
    );
    let (ms_spv, ms_bindings) = compile_hlsl_stage(
        "e422_mat_ms",
        mat_hlsl,
        "MSMain",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "e422_mat_ps",
        mat_hlsl,
        "PSMain",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let pso_cs = al_rhi::d3d12_vk_exec::D3d12ExecComputePsoSpec {
        id: 42210,
        cs_spirv: cs_spv,
        bindings: cs_bindings.clone(),
    };
    let pso_vs = default_gfx_pso(
        42211,
        vs_spv,
        None,
        None,
        Some(ps_spv.clone()),
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    );
    let pso_ms = default_gfx_pso(
        42212,
        Vec::new(),
        None,
        Some(ms_spv),
        Some(ps_spv),
        merge_bindings(&[&ms_bindings, &ps_bindings]),
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    );

    let cs_in = find_binding(&cs_bindings, 2, 0);
    let cs_out = find_binding(&cs_bindings, 4, 0);
    let vs_in = find_binding(&vs_bindings, 2, 0);
    let vs_out = find_binding(&vs_bindings, 4, 0);
    let ms_in = find_binding(&ms_bindings, 2, 0);
    let ms_out = find_binding(&ms_bindings, 4, 0);

    let res = env
        .exec
        .execute_batch(
            &[
                tex2d_spec(200, 4, 4, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
                buf_spec(201, 256, true, false),
                buf_spec(202, 256, false, false),
                buf_spec(203, 256, false, false),
                buf_spec(204, 256, false, false),
                buf_spec(205, 256, false, true),
                buf_spec(206, 256, false, true),
                buf_spec(207, 256, false, true),
            ],
            &[
                (201, &in_bytes),
                (202, &[0u8; 256]),
                (203, &[0u8; 256]),
                (204, &[0u8; 256]),
            ],
            &[(205, 224), (206, 224), (207, 224)],
            &[pso_vs, pso_ms],
            &[pso_cs],
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id: 42210,
                    bindings: vec![
                        storage_slot(SHADER_STAGE_COMPUTE_BIT, cs_in, 201, 256),
                        storage_slot(SHADER_STAGE_COMPUTE_BIT, cs_out, 202, 256),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(200, 0)],
                    dsv: None,
                },
                clear_rtv_zero(200),
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: 42211,
                    bindings: vec![
                        storage_slot(SHADER_STAGE_VERTEX_BIT, vs_in, 201, 256),
                        storage_slot(SHADER_STAGE_VERTEX_BIT, vs_out, 203, 256),
                    ],
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                D3d12ExecCommand::DispatchMesh {
                    pso_id: 42212,
                    bindings: vec![
                        storage_slot(SHADER_STAGE_MESH_EXT, ms_in, 201, 256),
                        storage_slot(SHADER_STAGE_MESH_EXT, ms_out, 204, 256),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                copy_buf(205, 202, 224),
                copy_buf(206, 203, 224),
                copy_buf(207, 204, 224),
            ],
            None,
        )
        .expect("entry422 test2 cs/vs/ms matrix parity");

    let cs_words = read_words(find_rb(&res.readback_buffers, 205), 56);
    let vs_words = read_words(find_rb(&res.readback_buffers, 206), 56);
    let ms_words = read_words(find_rb(&res.readback_buffers, 207), 56);

    assert_eq!(
        cs_words, exp_words,
        "cs_6_5 matrix parity vs CPU ground truth"
    );
    assert_eq!(
        vs_words, exp_words,
        "vs_6_5 matrix parity vs CPU ground truth"
    );
    assert_eq!(
        ms_words, exp_words,
        "ms_6_5 matrix parity vs CPU ground truth"
    );
    assert_eq!(cs_words, vs_words, "cs_6_5 vs vs_6_5 bit-exact mismatch");
    assert_eq!(cs_words, ms_words, "cs_6_5 vs ms_6_5 bit-exact mismatch");

    if !env.info.capabilities.ray_tracing_pipeline {
        eprintln!("[entry422 skip] test2 lib_6_5 DXR skipped: no RT pipeline support");
        return;
    }

    let (rg_spv, rg_bindings) = compile_hlsl_stage(
        "e422_mat_rg",
        mat_hlsl,
        "RayGen",
        "lib_6_5",
        ShaderStage::RayGeneration,
        0,
    );
    let rt_pso = D3d12ExecRtPsoSpec {
        id: 42213,
        shaders: vec![D3d12ExecRtShaderSpec {
            export_name: "RayGen".to_owned(),
            stage: D3d12ExecRtShaderStage::RayGeneration,
            spirv: rg_spv,
            bindings: rg_bindings.clone(),
        }],
        hit_groups: Vec::new(),
        max_recursion_depth: 1,
    };
    let rt_handles = env
        .exec
        .ensure_rt_pso(&rt_pso)
        .expect("entry422 test2 ensure_rt_pso");
    let sbt_align = SbtAlignment::from_adapter_props(
        env.info.rt_shader_group_handle_size,
        env.info.rt_shader_group_handle_alignment,
        env.info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        sbt_align,
        SbtRecord::handle_only(&rt_handles["RayGen"]),
        &[],
        &[],
        &[],
    )
    .expect("entry422 test2 pack SBT");
    let rg_in = find_binding(&rg_bindings, 2, 0);
    let rg_out = find_binding(&rg_bindings, 4, 0);

    let res_rt = env
        .exec
        .execute_batch(
            &[
                buf_spec(210, 256, true, false),
                buf_spec(211, 256, false, false),
                buf_spec(212, sbt_layout.total_bytes.max(256), true, false),
                buf_spec(213, 256, false, true),
            ],
            &[(210, &in_bytes), (211, &[0u8; 256]), (212, &sbt_bytes)],
            &[(213, 224)],
            &[],
            &[],
            &[
                D3d12ExecCommand::TraceRays {
                    pso_id: rt_pso.id,
                    bindings: vec![
                        storage_slot(SHADER_STAGE_ALL_RT_KHR, rg_in, 210, 256),
                        storage_slot(SHADER_STAGE_ALL_RT_KHR, rg_out, 211, 256),
                    ],
                    raygen: sbt_layout.raygen.to_dispatch_region(212),
                    miss: sbt_layout.miss.to_dispatch_region(212),
                    hit_group: sbt_layout.hit_group.to_dispatch_region(212),
                    callable: sbt_layout.callable.to_dispatch_region(212),
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                copy_buf(213, 211, 224),
            ],
            None,
        )
        .expect("entry422 test2 lib_6_5 matrix parity");

    let rt_words = read_words(find_rb(&res_rt.readback_buffers, 213), 56);
    assert_eq!(
        rt_words, exp_words,
        "lib_6_5 matrix parity vs CPU ground truth"
    );
    assert_eq!(
        cs_words, rt_words,
        "cs_6_5 vs lib_6_5 bit-exact matrix mismatch"
    );
}

// ============================================================================
// Test 3: DX12U groupshared Structs/Arrays + Barriers + Interlocked* Atomics
//         in as_6_5 -> ms_6_5 Meshlet Culling & Compaction Live GPU E2E
// ============================================================================

#[test]
fn entry422_groupshared_structs_arrays_atomics_as_ms_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("groupshared_atomics") else {
        return;
    };
    assert!(
        env.supports_mesh && env.supports_task,
        "adapter `{}` must support mesh and task shaders",
        env.info.device_name
    );

    // 8 meshlets: flags (1 = visible, 0 = culled). Visible IDs: 0, 2, 3, 5, 7 (5 survivors).
    let meshlet_flags: [u32; 8] = [1, 0, 1, 1, 0, 1, 0, 1];
    let in_bytes = u32s_to_bytes(&meshlet_flags);

    let hlsl = r#"
        struct CullStats {
            uint visibleCount;
            uint xorAccum;
            int minSigned;
            int maxSigned;
        };

        struct Bucket {
            CullStats stats;
            uint arr[4];
        };

        struct TaskPayload {
            uint visibleCount;
            uint visibleIds[8];
            uint maskOr;
            uint maskAnd;
            uint xorVal;
            int minSigned;
            int maxSigned;
            uint casWinner;
        };

        groupshared TaskPayload gPayload;
        groupshared Bucket gAsBuckets[2];
        groupshared uint gAsScalar;
        groupshared uint gAsVisibleIds[8];
        groupshared int gAsCas;

        groupshared Bucket gMsBuckets[2];
        groupshared uint gMsArr[8];
        groupshared uint gMsPrevExch[8];
        groupshared uint gMsPrevCas[8];
        groupshared uint gMsExch;
        groupshared uint gMsCas;

        ByteAddressBuffer gFlags : register(t0);
        RWByteAddressBuffer gAsOut : register(u0);
        RWByteAddressBuffer gMsOut : register(u1);

        struct OutV {
            float4 pos : SV_Position;
            uint meshletId : TEXCOORD0;
            uint visCount : TEXCOORD1;
            uint maskOr : TEXCOORD2;
            uint xorVal : TEXCOORD3;
        };

        [numthreads(8, 1, 1)]
        void ASMain(uint tid : SV_GroupIndex) {
            if (tid == 0u) {
                gAsBuckets[0].stats.visibleCount = 0u;
                gAsBuckets[0].stats.xorAccum = 0u;
                gAsBuckets[0].stats.minSigned = 100;
                gAsBuckets[0].stats.maxSigned = -100;
                gAsBuckets[0].arr[0] = 0u;
                gAsBuckets[0].arr[1] = 0xFFu;
                gAsBuckets[1].arr[0] = 0u;
                gAsScalar = 0u;
                gAsCas = 0;
            }
            gAsVisibleIds[tid] = 99u;
            GroupMemoryBarrierWithGroupSync();

            uint vis = gFlags.Load(tid * 4u);
            uint slot = 0u;
            uint prevU = 0u;
            int prevI = 0;
            if (vis != 0u) {
                InterlockedAdd(gAsBuckets[0].stats.visibleCount, 1u, slot);
                gAsVisibleIds[slot] = tid;
                InterlockedOr(gAsBuckets[0].arr[0], 1u << tid, prevU);
                InterlockedAnd(gAsBuckets[0].arr[1], ~(1u << tid), prevU);
                InterlockedXor(gAsBuckets[0].stats.xorAccum, tid + 10u, prevU);
                InterlockedMin(gAsBuckets[0].stats.minSigned, int(tid) - 3, prevI);
                InterlockedMax(gAsBuckets[0].stats.maxSigned, int(tid) + 5, prevI);
                InterlockedCompareExchange(gAsCas, 0, int(tid) + 100, prevI);
                if (prevI == 0) {
                    InterlockedExchange(gAsScalar, tid + 100u, prevU);
                }
            }
            GroupMemoryBarrierWithGroupSync();

            uint cnt = gAsBuckets[0].stats.visibleCount;
            if (tid == 0u) {
                gPayload.visibleCount = cnt;
                gPayload.maskOr = gAsBuckets[0].arr[0];
                gPayload.maskAnd = gAsBuckets[0].arr[1];
                gPayload.xorVal = gAsBuckets[0].stats.xorAccum;
                gPayload.minSigned = gAsBuckets[0].stats.minSigned;
                gPayload.maxSigned = gAsBuckets[0].stats.maxSigned;
                gPayload.casWinner = uint(gAsCas);

                gAsOut.Store(0u, cnt);
                gAsOut.Store(4u, gPayload.maskOr);
                gAsOut.Store(8u, gPayload.maskAnd);
                gAsOut.Store(12u, gPayload.xorVal);
                gAsOut.Store(16u, uint(gPayload.minSigned));
                gAsOut.Store(20u, uint(gPayload.maxSigned));
                gAsOut.Store(24u, uint(gAsCas));
                gAsOut.Store(28u, gAsScalar);
            }
            gPayload.visibleIds[tid] = gAsVisibleIds[tid];
            gAsOut.Store(32u + tid * 4u, gAsVisibleIds[tid]);
            GroupMemoryBarrierWithGroupSync();

            DispatchMesh(cnt, 1, 1, gPayload);
        }

        [numthreads(8, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(
            uint tid : SV_GroupIndex,
            uint3 gid : SV_GroupID,
            in payload TaskPayload p,
            out vertices OutV verts[4],
            out indices uint3 tris[2]
        ) {
            SetMeshOutputCounts(4, 2);

            if (tid == 0u) {
                gMsBuckets[0].stats.visibleCount = 0u;
                gMsBuckets[0].stats.xorAccum = 0u;
                gMsBuckets[0].stats.minSigned = 500;
                gMsBuckets[0].stats.maxSigned = -500;
                gMsBuckets[0].arr[0] = 0xFFFFu;
                gMsBuckets[0].arr[1] = 0u;
                gMsBuckets[1].arr[0] = 0u;
                gMsExch = 7u;
                gMsCas = 0u;
            }
            gMsArr[tid] = tid + 1u;
            GroupMemoryBarrierWithGroupSync();

            uint prevU = 0u;
            int prevI = 0;
            InterlockedAdd(gMsBuckets[0].stats.visibleCount, tid + 1u, prevU);
            InterlockedMin(gMsBuckets[0].stats.minSigned, int(tid) * 2 - 6, prevI);
            InterlockedMax(gMsBuckets[0].stats.maxSigned, int(tid) * 3 + 1, prevI);
            InterlockedAnd(gMsBuckets[0].arr[0], ~(1u << tid), prevU);
            InterlockedOr(gMsBuckets[0].arr[1], 1u << (tid + 4u), prevU);
            InterlockedXor(gMsBuckets[0].stats.xorAccum, (tid + 1u) * 3u, prevU);
            InterlockedExchange(gMsExch, tid + 20u, gMsPrevExch[tid]);
            InterlockedCompareExchange(gMsCas, 0u, tid + 50u, gMsPrevCas[tid]);
            // Non-contended per-element exchange on groupshared array for exact readback.
            InterlockedExchange(gMsArr[tid], (tid + 1u) * 10u, prevU);
            GroupMemoryBarrierWithGroupSync();

            if (gid.x == 0u && tid == 0u) {
                uint exchSum = gMsExch;
                uint casZeroCount = 0u;
                for (uint i = 0u; i < 8u; i++) {
                    exchSum = exchSum + gMsPrevExch[i];
                    if (gMsPrevCas[i] == 0u) {
                        casZeroCount = casZeroCount + 1u;
                    }
                }
                gMsOut.Store(0u, gMsBuckets[0].stats.visibleCount);
                gMsOut.Store(4u, uint(gMsBuckets[0].stats.minSigned));
                gMsOut.Store(8u, uint(gMsBuckets[0].stats.maxSigned));
                gMsOut.Store(12u, gMsBuckets[0].arr[0]);
                gMsOut.Store(16u, gMsBuckets[0].arr[1]);
                gMsOut.Store(20u, gMsBuckets[0].stats.xorAccum);
                gMsOut.Store(24u, exchSum);
                gMsOut.Store(28u, casZeroCount);
                gMsOut.Store(32u, gMsCas);
                gMsOut.Store(36u, gMsArr[3]);
                gMsOut.Store(40u, p.visibleCount);
                gMsOut.Store(44u, p.maskOr);
            }

            // Place surviving meshlet gid.x into column gid.x of an 8x4 render target.
            uint meshletId = p.visibleIds[gid.x];
            if (tid < 4u) {
                float x0 = -1.0 + float(gid.x) * (2.0 / 8.0);
                float x1 = x0 + (2.0 / 8.0);
                float2 q[4] = {
                    float2(x0, -1.0),
                    float2(x1, -1.0),
                    float2(x0,  1.0),
                    float2(x1,  1.0)
                };
                OutV v;
                v.pos = float4(q[tid], 0.0, 1.0);
                v.meshletId = meshletId;
                v.visCount = p.visibleCount;
                v.maskOr = p.maskOr;
                v.xorVal = p.xorVal;
                verts[tid] = v;
            }
            if (tid == 0u) {
                tris[0] = uint3(0u, 1u, 2u);
                tris[1] = uint3(2u, 1u, 3u);
            }
        }

        uint4 PSMain(OutV inp) : SV_Target0 {
            return uint4(inp.meshletId, inp.visCount, inp.maskOr, inp.xorVal);
        }
    "#;

    let (as_spv, as_bindings) = compile_hlsl_stage(
        "e422_gs_as",
        hlsl,
        "ASMain",
        "as_6_5",
        ShaderStage::Amplification,
        AS_BINDING_OFFSET,
    );
    let (ms_spv, ms_bindings) =
        compile_hlsl_stage("e422_gs_ms", hlsl, "MSMain", "ms_6_5", ShaderStage::Mesh, 0);
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "e422_gs_ps",
        hlsl,
        "PSMain",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let pso = default_gfx_pso(
        42220,
        Vec::new(),
        Some(as_spv),
        Some(ms_spv),
        Some(ps_spv),
        merge_bindings(&[&as_bindings, &ms_bindings, &ps_bindings]),
        DXGI_FORMAT_R32G32B32A32_UINT,
    );

    let a_flags = find_binding(&as_bindings, 2, 0);
    let a_out = find_binding(&as_bindings, 4, 0);
    let m_out = find_binding(&ms_bindings, 4, 1);

    let rt_pitch = aligned_pitch(8, 16);
    let res = env
        .exec
        .execute_batch(
            &[
                tex2d_spec(300, 8, 4, DXGI_FORMAT_R32G32B32A32_UINT, true),
                buf_spec(301, 64, true, false),
                buf_spec(302, 128, false, false),
                buf_spec(303, 128, false, false),
                buf_spec(304, 128, false, true),
                buf_spec(305, 128, false, true),
                buf_spec(306, u64::from(rt_pitch) * 4, false, true),
            ],
            &[(301, &in_bytes), (302, &[0u8; 128]), (303, &[0u8; 128])],
            &[(304, 64), (305, 48), (306, (rt_pitch * 4) as usize)],
            &[pso],
            &[],
            &[
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(300, 0)],
                    dsv: None,
                },
                clear_rtv_zero(300),
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 4.0, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 4]]),
                D3d12ExecCommand::DispatchMesh {
                    pso_id: 42220,
                    bindings: vec![
                        storage_slot(SHADER_STAGE_TASK_EXT, a_flags, 301, 64),
                        storage_slot(SHADER_STAGE_TASK_EXT, a_out, 302, 128),
                        storage_slot(SHADER_STAGE_MESH_EXT, m_out, 303, 128),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                copy_buf(304, 302, 64),
                copy_buf(305, 303, 48),
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: 306,
                    dst_offset: 0,
                    row_pitch: rt_pitch,
                    width: 8,
                    height: 4,
                    src_tex_id: 300,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            None,
        )
        .expect("entry422 test3 groupshared structs/atomics as_6_5->ms_6_5");

    let as_rb = find_rb(&res.readback_buffers, 304);
    let ms_rb = find_rb(&res.readback_buffers, 305);
    let rt_rb = find_rb(&res.readback_buffers, 306);

    // Expected AS reductions for visible IDs {0, 2, 3, 5, 7}.
    let exp_vis: Vec<u32> = vec![0, 2, 3, 5, 7];
    let exp_or: u32 = exp_vis.iter().fold(0u32, |acc, &i| acc | (1u32 << i));
    let exp_and: u32 = 0xFFu32 & !exp_or;
    let exp_xor: u32 = exp_vis.iter().fold(0u32, |acc, &i| acc ^ (i + 10));
    let exp_min: i32 = -3; // 0 - 3
    let exp_max: i32 = 12; // 7 + 5

    assert_eq!(read_u32(as_rb, 0), 5, "AS visibleCount");
    assert_eq!(read_u32(as_rb, 4), exp_or, "AS InterlockedOr");
    assert_eq!(read_u32(as_rb, 8), exp_and, "AS InterlockedAnd");
    assert_eq!(read_u32(as_rb, 12), exp_xor, "AS InterlockedXor");
    assert_eq!(read_i32(as_rb, 16), exp_min, "AS InterlockedMin");
    assert_eq!(read_i32(as_rb, 20), exp_max, "AS InterlockedMax");
    let as_cas = read_u32(as_rb, 24);
    let as_exch = read_u32(as_rb, 28);
    assert!(
        exp_vis.contains(&(as_cas - 100)),
        "AS CompareExchange winner {as_cas} not in visible set"
    );
    assert_eq!(as_exch, as_cas, "AS InterlockedExchange matched CAS winner");

    let mut compacted = read_words(&as_rb[32..64], 8);
    assert!(
        compacted[5..8].iter().all(|&v| v == 99),
        "AS unused compacted slots must stay 99, got {:?}",
        &compacted[5..8]
    );
    let compacted_raw: Vec<u32> = compacted[0..5].to_vec();
    compacted[0..5].sort();
    assert_eq!(
        &compacted[0..5],
        &exp_vis[..],
        "AS compacted visible IDs must be exact permutation of {exp_vis:?}"
    );

    // Expected MS reductions for tid in 0..8.
    let exp_ms_add: u32 = (1..=8).sum(); // 36
    let exp_ms_min: i32 = -6;
    let exp_ms_max: i32 = 22;
    let exp_ms_and: u32 = 0xFF00;
    let exp_ms_or: u32 = 0x0FF0;
    let exp_ms_xor: u32 = (0..8u32).fold(0u32, |acc, t| acc ^ ((t + 1) * 3));
    let exp_ms_exch_sum: u32 = 7 + (20..28u32).sum::<u32>();

    assert_eq!(read_u32(ms_rb, 0), exp_ms_add, "MS InterlockedAdd");
    assert_eq!(read_i32(ms_rb, 4), exp_ms_min, "MS InterlockedMin");
    assert_eq!(read_i32(ms_rb, 8), exp_ms_max, "MS InterlockedMax");
    assert_eq!(read_u32(ms_rb, 12), exp_ms_and, "MS InterlockedAnd");
    assert_eq!(read_u32(ms_rb, 16), exp_ms_or, "MS InterlockedOr");
    assert_eq!(read_u32(ms_rb, 20), exp_ms_xor, "MS InterlockedXor");
    assert_eq!(
        read_u32(ms_rb, 24),
        exp_ms_exch_sum,
        "MS InterlockedExchange invariant sum(prev) + final"
    );
    assert_eq!(
        read_u32(ms_rb, 28),
        1,
        "MS InterlockedCompareExchange must have exactly 1 winner observing 0"
    );
    let ms_cas = read_u32(ms_rb, 32);
    assert!(
        (50..58).contains(&ms_cas),
        "MS InterlockedCompareExchange winner {ms_cas} out of range"
    );
    assert_eq!(
        read_u32(ms_rb, 36),
        40,
        "MS per-lane InterlockedExchange arr[3]"
    );
    assert_eq!(read_u32(ms_rb, 40), 5, "MS payload visibleCount");
    assert_eq!(read_u32(ms_rb, 44), exp_or, "MS payload maskOr");

    // Verify every pixel of the 8x4 RT: columns 0..5 show compacted meshletId; columns 5..8 cleared.
    for y in 0..4usize {
        for (x, &meshlet_id) in compacted_raw.iter().enumerate().take(5) {
            let px = read_rgba32u(rt_rb, rt_pitch as usize, x, y);
            assert_eq!(
                px,
                [meshlet_id, 5, exp_or, exp_xor],
                "RT pixel ({x},{y}) mismatch for compacted meshlet"
            );
        }
        for x in 5..8usize {
            let px = read_rgba32u(rt_rb, rt_pitch as usize, x, y);
            assert_eq!(px, [0, 0, 0, 0], "RT pixel ({x},{y}) should remain cleared");
        }
    }
}

// ============================================================================
// Test 4: DX12U Buffer<T> and RWBuffer<T> Formatted Texel Buffers Live GPU E2E
// ============================================================================

#[test]
fn entry422_dx12u_typed_buffer_rwbuffer_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("typed_buf") else {
        return;
    };
    assert!(
        env.supports_mesh && env.supports_task,
        "adapter `{}` must support mesh and task shaders",
        env.info.device_name
    );

    // Source buffers (4 texels each):
    //   R32_UINT:           [10, 20, 30, 40] (16 bytes)
    //   R32G32B32A32_FLOAT: 4 float4s (64 bytes)
    //   R8G8B8A8_UNORM:     4 rgba8 texels (16 bytes)
    let src_u32: [u32; 4] = [10, 20, 30, 40];
    let src_u32_bytes = u32s_to_bytes(&src_u32);

    let src_f4: [f32; 16] = [
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    ];
    let src_f4_bytes = f32s_to_bytes(&src_f4);

    let src_rgba8: [u8; 16] = [
        0, 64, 128, 255, 51, 102, 153, 204, 17, 34, 68, 136, 255, 128, 64, 0,
    ];

    // ---- Part A: ms_6_5 ----
    let ms_hlsl = r#"
        Buffer<uint> gInU : register(t0);
        Buffer<float4> gInF : register(t1);
        Buffer<float4> gInUnorm : register(t2);
        RWBuffer<uint> gOutU : register(u0);
        RWBuffer<float4> gOutF : register(u1);
        RWBuffer<float4> gOutUnorm : register(u2);

        struct OutV {
            float4 pos : SV_Position;
            uint4 data : TEXCOORD0;
        };

        [numthreads(4, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(uint tid : SV_GroupIndex, out vertices OutV verts[4], out indices uint3 tris[2]) {
            SetMeshOutputCounts(4, 2);
            uint nU = 0u;
            uint nF = 0u;
            uint nUn = 0u;
            uint nOutU = 0u;
            gInU.GetDimensions(nU);
            gInF.GetDimensions(nF);
            gInUnorm.GetDimensions(nUn);
            gOutU.GetDimensions(nOutU);

            uint uLoad = gInU.Load(int(tid));
            uint uIdx = gInU[tid];
            float4 fLoad = gInF.Load(int(tid));
            float4 fIdx = gInF[tid];
            float4 unLoad = gInUnorm.Load(int(tid));
            float4 unIdx = gInUnorm[tid];

            gOutU[tid] = uLoad + uIdx + nU + nF + nUn + nOutU;
            gOutF[tid] = fLoad + fIdx;
            // Write exact normalized bytes back (average of Load and [] equals original texel).
            gOutUnorm[tid] = 0.5 * (unLoad + unIdx);

            OutV v;
            float2 q[4] = {
                float2(-1.0, -1.0),
                float2( 1.0, -1.0),
                float2(-1.0,  1.0),
                float2( 1.0,  1.0)
            };
            v.pos = float4(q[tid], 0.0, 1.0);
            v.data = uint4(nU, nF, nUn, uLoad);
            verts[tid] = v;
            if (tid == 0u) {
                tris[0] = uint3(0u, 1u, 2u);
                tris[1] = uint3(2u, 1u, 3u);
            }
        }

        uint4 PSMain(OutV inp) : SV_Target0 {
            return inp.data;
        }
    "#;

    let (ms_spv, ms_bindings) = compile_hlsl_stage(
        "e422_tbuf_ms",
        ms_hlsl,
        "MSMain",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "e422_tbuf_ps",
        ms_hlsl,
        "PSMain",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    assert!(
        has_cap(&ms_spv, CAP_SAMPLED_BUFFER) && has_cap(&ms_spv, CAP_IMAGE_BUFFER),
        "ms_6_5 must declare SampledBuffer and ImageBuffer capabilities"
    );

    let pso_ms = default_gfx_pso(
        42230,
        Vec::new(),
        None,
        Some(ms_spv),
        Some(ps_spv),
        merge_bindings(&[&ms_bindings, &ps_bindings]),
        DXGI_FORMAT_R32G32B32A32_UINT,
    );

    let m_in_u = find_binding(&ms_bindings, 12, 0);
    let m_in_f = find_binding(&ms_bindings, 12, 1);
    let m_in_un = find_binding(&ms_bindings, 12, 2);
    let m_out_u = find_binding(&ms_bindings, 13, 0);
    let m_out_f = find_binding(&ms_bindings, 13, 1);
    let m_out_un = find_binding(&ms_bindings, 13, 2);

    let rt_pitch = aligned_pitch(4, 16);
    let res_ms = env
        .exec
        .execute_batch(
            &[
                tex2d_spec(400, 4, 4, DXGI_FORMAT_R32G32B32A32_UINT, true),
                buf_spec(401, 16, true, false),
                buf_spec(402, 64, true, false),
                buf_spec(403, 16, true, false),
                buf_spec(404, 16, false, false),
                buf_spec(405, 64, false, false),
                buf_spec(406, 16, false, false),
                buf_spec(407, 16, false, true),
                buf_spec(408, 64, false, true),
                buf_spec(409, 16, false, true),
                buf_spec(410, u64::from(rt_pitch) * 4, false, true),
            ],
            &[
                (401, &src_u32_bytes),
                (402, &src_f4_bytes),
                (403, &src_rgba8),
                (404, &[0u8; 16]),
                (405, &[0u8; 64]),
                (406, &[0u8; 16]),
            ],
            &[
                (407, 16),
                (408, 64),
                (409, 16),
                (410, (rt_pitch * 4) as usize),
            ],
            &[pso_ms],
            &[],
            &[
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(400, 0)],
                    dsv: None,
                },
                clear_rtv_zero(400),
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                D3d12ExecCommand::DispatchMesh {
                    pso_id: 42230,
                    bindings: vec![
                        texel_slot(SHADER_STAGE_MESH_EXT, m_in_u, 401, DXGI_FORMAT_R32_UINT, 16),
                        texel_slot(
                            SHADER_STAGE_MESH_EXT,
                            m_in_f,
                            402,
                            DXGI_FORMAT_R32G32B32A32_FLOAT,
                            64,
                        ),
                        texel_slot(
                            SHADER_STAGE_MESH_EXT,
                            m_in_un,
                            403,
                            DXGI_FORMAT_R8G8B8A8_UNORM,
                            16,
                        ),
                        texel_slot(
                            SHADER_STAGE_MESH_EXT,
                            m_out_u,
                            404,
                            DXGI_FORMAT_R32_UINT,
                            16,
                        ),
                        texel_slot(
                            SHADER_STAGE_MESH_EXT,
                            m_out_f,
                            405,
                            DXGI_FORMAT_R32G32B32A32_FLOAT,
                            64,
                        ),
                        texel_slot(
                            SHADER_STAGE_MESH_EXT,
                            m_out_un,
                            406,
                            DXGI_FORMAT_R8G8B8A8_UNORM,
                            16,
                        ),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                copy_buf(407, 404, 16),
                copy_buf(408, 405, 64),
                copy_buf(409, 406, 16),
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: 410,
                    dst_offset: 0,
                    row_pitch: rt_pitch,
                    width: 4,
                    height: 4,
                    src_tex_id: 400,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            None,
        )
        .expect("entry422 test4 ms_6_5 typed buffer/rwbuffer");

    let exp_u: Vec<u32> = src_u32.iter().map(|v| v * 2 + 16).collect();
    let exp_f: Vec<u32> = src_f4.iter().map(|v| (v * 2.0).to_bits()).collect();
    assert_eq!(
        read_words(find_rb(&res_ms.readback_buffers, 407), 4),
        exp_u,
        "ms_6_5 RWBuffer<uint> R32_UINT readback"
    );
    assert_eq!(
        read_words(find_rb(&res_ms.readback_buffers, 408), 16),
        exp_f,
        "ms_6_5 RWBuffer<float4> RGBA32F readback"
    );
    assert_eq!(
        find_rb(&res_ms.readback_buffers, 409),
        &src_rgba8[..],
        "ms_6_5 RWBuffer<float4> R8G8B8A8_UNORM readback"
    );

    // ---- Part B: as_6_5 -> ms_6_5 ----
    let as_hlsl = r#"
        struct Payload { uint dims; };
        groupshared Payload gP;
        Buffer<uint> gInU : register(t0);
        Buffer<float4> gInF : register(t1);
        RWBuffer<uint> gOutU : register(u0);
        RWBuffer<float4> gOutUnorm : register(u1);

        struct OutV { float4 pos : SV_Position; };

        [numthreads(4, 1, 1)]
        void ASMain(uint tid : SV_GroupIndex) {
            uint nU = 0u;
            uint nF = 0u;
            gInU.GetDimensions(nU);
            gInF.GetDimensions(nF);
            gOutU[tid] = gInU[tid] + nU * 10u + nF;
            gOutUnorm[tid] = gInF.Load(int(tid));
            if (tid == 0u) {
                gP.dims = nU + nF;
            }
            DispatchMesh(1, 1, 1, gP);
        }

        [numthreads(1, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(in payload Payload p, out vertices OutV verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3, 1);
            OutV v; v.pos = float4(0.0, 0.0, 0.0, 1.0);
            verts[0] = v; verts[1] = v; verts[2] = v;
            tris[0] = uint3(0u, 1u, 2u);
        }

        float4 PSMain(OutV inp) : SV_Target0 {
            return float4(1.0, 0.0, 0.0, 1.0);
        }
    "#;

    let (as_spv, as_bindings) = compile_hlsl_stage(
        "e422_tbuf_as",
        as_hlsl,
        "ASMain",
        "as_6_5",
        ShaderStage::Amplification,
        AS_BINDING_OFFSET,
    );
    let (ms2_spv, ms2_bindings) = compile_hlsl_stage(
        "e422_tbuf_as_ms",
        as_hlsl,
        "MSMain",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (ps2_spv, ps2_bindings) = compile_hlsl_stage(
        "e422_tbuf_as_ps",
        as_hlsl,
        "PSMain",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    assert!(
        has_cap(&as_spv, CAP_SAMPLED_BUFFER) && has_cap(&as_spv, CAP_IMAGE_BUFFER),
        "as_6_5 must declare SampledBuffer and ImageBuffer capabilities"
    );

    let pso_as = default_gfx_pso(
        42231,
        Vec::new(),
        Some(as_spv),
        Some(ms2_spv),
        Some(ps2_spv),
        merge_bindings(&[&as_bindings, &ms2_bindings, &ps2_bindings]),
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    );
    let a_in_u = find_binding(&as_bindings, 12, 0);
    let a_in_f = find_binding(&as_bindings, 12, 1);
    let a_out_u = find_binding(&as_bindings, 13, 0);
    let a_out_un = find_binding(&as_bindings, 13, 1);

    let res_as = env
        .exec
        .execute_batch(
            &[
                tex2d_spec(420, 4, 4, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
                buf_spec(421, 16, true, false),
                buf_spec(422, 16, true, false),
                buf_spec(423, 16, false, false),
                buf_spec(424, 16, false, false),
                buf_spec(425, 16, false, true),
                buf_spec(426, 16, false, true),
            ],
            &[
                (421, &src_u32_bytes),
                (422, &src_rgba8),
                (423, &[0u8; 16]),
                (424, &[0u8; 16]),
            ],
            &[(425, 16), (426, 16)],
            &[pso_as],
            &[],
            &[
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(420, 0)],
                    dsv: None,
                },
                clear_rtv_zero(420),
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                D3d12ExecCommand::DispatchMesh {
                    pso_id: 42231,
                    bindings: vec![
                        texel_slot(SHADER_STAGE_TASK_EXT, a_in_u, 421, DXGI_FORMAT_R32_UINT, 16),
                        texel_slot(
                            SHADER_STAGE_TASK_EXT,
                            a_in_f,
                            422,
                            DXGI_FORMAT_R8G8B8A8_UNORM,
                            16,
                        ),
                        texel_slot(
                            SHADER_STAGE_TASK_EXT,
                            a_out_u,
                            423,
                            DXGI_FORMAT_R32_UINT,
                            16,
                        ),
                        texel_slot(
                            SHADER_STAGE_TASK_EXT,
                            a_out_un,
                            424,
                            DXGI_FORMAT_R8G8B8A8_UNORM,
                            16,
                        ),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                copy_buf(425, 423, 16),
                copy_buf(426, 424, 16),
            ],
            None,
        )
        .expect("entry422 test4 as_6_5 typed buffer/rwbuffer");

    let exp_as_u: Vec<u32> = src_u32.iter().map(|v| v + 44).collect();
    assert_eq!(
        read_words(find_rb(&res_as.readback_buffers, 425), 4),
        exp_as_u,
        "as_6_5 RWBuffer<uint> R32_UINT readback"
    );
    assert_eq!(
        find_rb(&res_as.readback_buffers, 426),
        &src_rgba8[..],
        "as_6_5 RWBuffer<float4> R8G8B8A8_UNORM readback"
    );

    // ---- Part C: lib_6_5 DXR ----
    if !env.info.capabilities.ray_tracing_pipeline {
        eprintln!("[entry422 skip] test4 lib_6_5 DXR skipped: no RT pipeline support");
        return;
    }

    let dxr_hlsl = r#"
        struct RayPayload { float scale; uint add; };
        RaytracingAccelerationStructure gTlas : register(t0);
        Buffer<uint> gInU : register(t1);
        Buffer<float4> gInF : register(t2);
        Buffer<float4> gInUnorm : register(t3);
        RWBuffer<uint> gOutU : register(u0);
        RWBuffer<float4> gOutF : register(u1);
        RWBuffer<float4> gOutUnorm : register(u2);

        [shader("raygeneration")]
        void RayGen() {
            uint3 idx = DispatchRaysIndex();
            uint lane = idx.x;
            RayDesc ray;
            ray.Origin = (lane < 2u) ? float3(0.0, 0.0, 0.0) : float3(50.0, 50.0, 0.0);
            ray.Direction = float3(0.0, 0.0, 1.0);
            ray.TMin = 0.01;
            ray.TMax = 100.0;
            RayPayload p;
            p.scale = 1.0;
            p.add = 0u;
            TraceRay(gTlas, 0u, 0xFFu, 0u, 0u, 0u, ray, p);

            uint nU = 0u;
            uint nF = 0u;
            gInU.GetDimensions(nU);
            gInF.GetDimensions(nF);
            gOutU[lane] = gInU.Load(int(lane)) + gInU[lane] + nU + nF + p.add;
            gOutF[lane] = gInF.Load(int(lane)) * p.scale;
            gOutUnorm[lane] = gInUnorm[lane];
        }

        [shader("closesthit")]
        void ClosestHit(inout RayPayload p, in BuiltInTriangleIntersectionAttributes a) {
            p.scale = 3.0;
            p.add = 100u;
        }

        [shader("miss")]
        void Miss(inout RayPayload p) {
            p.scale = 5.0;
            p.add = 200u;
        }
    "#;

    let (rg_spv, rg_bindings) = compile_hlsl_stage(
        "e422_tbuf_rg",
        dxr_hlsl,
        "RayGen",
        "lib_6_5",
        ShaderStage::RayGeneration,
        0,
    );
    let (ch_spv, ch_bindings) = compile_hlsl_stage(
        "e422_tbuf_ch",
        dxr_hlsl,
        "ClosestHit",
        "lib_6_5",
        ShaderStage::ClosestHit,
        0,
    );
    let (miss_spv, miss_bindings) = compile_hlsl_stage(
        "e422_tbuf_miss",
        dxr_hlsl,
        "Miss",
        "lib_6_5",
        ShaderStage::Miss,
        0,
    );
    assert!(
        has_cap(&rg_spv, CAP_SAMPLED_BUFFER) && has_cap(&rg_spv, CAP_IMAGE_BUFFER),
        "lib_6_5 must declare SampledBuffer and ImageBuffer capabilities"
    );

    let rt_pso = D3d12ExecRtPsoSpec {
        id: 42232,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RayGen".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg_spv,
                bindings: rg_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "ClosestHit".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch_spv,
                bindings: ch_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "Miss".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: miss_spv,
                bindings: miss_bindings.clone(),
            },
        ],
        hit_groups: vec![D3d12ExecRtHitGroupSpec {
            name: "HG_TypedBuf".to_owned(),
            group_type: 0,
            closest_hit_export: Some("ClosestHit".to_owned()),
            any_hit_export: None,
            intersection_export: None,
        }],
        max_recursion_depth: 1,
    };

    let rt_handles = env
        .exec
        .ensure_rt_pso(&rt_pso)
        .expect("entry422 test4 ensure_rt_pso");
    let sbt_align = SbtAlignment::from_adapter_props(
        env.info.rt_shader_group_handle_size,
        env.info.rt_shader_group_handle_alignment,
        env.info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        sbt_align,
        SbtRecord::handle_only(&rt_handles["RayGen"]),
        &[SbtRecord::handle_only(&rt_handles["Miss"])],
        &[SbtRecord::handle_only(&rt_handles["HG_TypedBuf"])],
        &[],
    )
    .expect("entry422 test4 pack SBT");

    let verts: [f32; 9] = [-2.0, -2.0, 5.0, 2.0, -2.0, 5.0, 0.0, 2.0, 5.0];
    let vert_bytes = f32s_to_bytes(&verts);
    let inst_bytes = identity_tlas_instance_bytes(0xFF, 0, 0);
    let tri_geom = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: 440,
        vertex_offset: 0,
        vertex_stride: 12,
        vertex_count: 3,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];
    let blas_info = env
        .exec
        .query_rt_as_prebuild_info(false, &tri_geom, 0)
        .expect("entry422 test4 blas build sizes");
    let tlas_info = env
        .exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("entry422 test4 tlas build sizes");

    let r_tlas = find_binding(&rg_bindings, 11, 0);
    let r_in_u = find_binding(&rg_bindings, 12, 1);
    let r_in_f = find_binding(&rg_bindings, 12, 2);
    let r_in_un = find_binding(&rg_bindings, 12, 3);
    let r_out_u = find_binding(&rg_bindings, 13, 0);
    let r_out_f = find_binding(&rg_bindings, 13, 1);
    let r_out_un = find_binding(&rg_bindings, 13, 2);

    let res_rt = env
        .exec
        .execute_batch(
            &[
                buf_spec(440, 256, true, false),
                buf_spec(
                    441,
                    blas_info.result_data_max_size_bytes.max(4096),
                    false,
                    false,
                ),
                buf_spec(
                    442,
                    tlas_info.result_data_max_size_bytes.max(4096),
                    false,
                    false,
                ),
                buf_spec(
                    443,
                    blas_info
                        .scratch_data_size_bytes
                        .max(tlas_info.scratch_data_size_bytes)
                        .max(65536),
                    false,
                    false,
                ),
                buf_spec(444, 256, true, false),
                buf_spec(445, sbt_layout.total_bytes.max(256), true, false),
                buf_spec(446, 16, true, false),
                buf_spec(447, 64, true, false),
                buf_spec(448, 16, true, false),
                buf_spec(449, 16, false, false),
                buf_spec(450, 64, false, false),
                buf_spec(451, 16, false, false),
                buf_spec(452, 16, false, true),
                buf_spec(453, 64, false, true),
                buf_spec(454, 16, false, true),
            ],
            &[
                (440, &vert_bytes),
                (444, &inst_bytes),
                (445, &sbt_bytes),
                (446, &src_u32_bytes),
                (447, &src_f4_bytes),
                (448, &src_rgba8),
                (449, &[0u8; 16]),
                (450, &[0u8; 64]),
                (451, &[0u8; 16]),
            ],
            &[(452, 16), (453, 64), (454, 16)],
            &[],
            &[],
            &[
                D3d12ExecCommand::BuildRaytracingAs {
                    dst_res_id: 441,
                    dst_offset: 0,
                    scratch_res_id: 443,
                    scratch_offset: 0,
                    inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_geom.to_vec()),
                },
                D3d12ExecCommand::BuildRaytracingAs {
                    dst_res_id: 442,
                    dst_offset: 0,
                    scratch_res_id: 443,
                    scratch_offset: 0,
                    inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                        instance_buf_id: 444,
                        instance_buf_offset: 0,
                        instance_count: 1,
                        instance_blas_targets: vec![(441, 0)],
                    },
                },
                D3d12ExecCommand::TraceRays {
                    pso_id: rt_pso.id,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: r_tlas.spirv_binding,
                            kind: r_tlas.kind,
                            stages: SHADER_STAGE_ALL_RT_KHR,
                            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                                resource_id: 442,
                                offset: 0,
                            },
                        },
                        texel_slot(
                            SHADER_STAGE_ALL_RT_KHR,
                            r_in_u,
                            446,
                            DXGI_FORMAT_R32_UINT,
                            16,
                        ),
                        texel_slot(
                            SHADER_STAGE_ALL_RT_KHR,
                            r_in_f,
                            447,
                            DXGI_FORMAT_R32G32B32A32_FLOAT,
                            64,
                        ),
                        texel_slot(
                            SHADER_STAGE_ALL_RT_KHR,
                            r_in_un,
                            448,
                            DXGI_FORMAT_R8G8B8A8_UNORM,
                            16,
                        ),
                        texel_slot(
                            SHADER_STAGE_ALL_RT_KHR,
                            r_out_u,
                            449,
                            DXGI_FORMAT_R32_UINT,
                            16,
                        ),
                        texel_slot(
                            SHADER_STAGE_ALL_RT_KHR,
                            r_out_f,
                            450,
                            DXGI_FORMAT_R32G32B32A32_FLOAT,
                            64,
                        ),
                        texel_slot(
                            SHADER_STAGE_ALL_RT_KHR,
                            r_out_un,
                            451,
                            DXGI_FORMAT_R8G8B8A8_UNORM,
                            16,
                        ),
                    ],
                    raygen: sbt_layout.raygen.to_dispatch_region(445),
                    miss: sbt_layout.miss.to_dispatch_region(445),
                    hit_group: sbt_layout.hit_group.to_dispatch_region(445),
                    callable: sbt_layout.callable.to_dispatch_region(445),
                    width: 4,
                    height: 1,
                    depth: 1,
                },
                copy_buf(452, 449, 16),
                copy_buf(453, 450, 64),
                copy_buf(454, 451, 16),
            ],
            None,
        )
        .expect("entry422 test4 lib_6_5 typed buffer/rwbuffer");

    let exp_rt_u: Vec<u32> = vec![
        10 * 2 + 8 + 100,
        20 * 2 + 8 + 100,
        30 * 2 + 8 + 200,
        40 * 2 + 8 + 200,
    ];
    let exp_rt_f: Vec<u32> = src_f4
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let scale = if i < 8 { 3.0 } else { 5.0 };
            (v * scale).to_bits()
        })
        .collect();
    assert_eq!(
        read_words(find_rb(&res_rt.readback_buffers, 452), 4),
        exp_rt_u,
        "lib_6_5 RWBuffer<uint> R32_UINT readback"
    );
    assert_eq!(
        read_words(find_rb(&res_rt.readback_buffers, 453), 16),
        exp_rt_f,
        "lib_6_5 RWBuffer<float4> RGBA32F readback"
    );
    assert_eq!(
        find_rb(&res_rt.readback_buffers, 454),
        &src_rgba8[..],
        "lib_6_5 RWBuffer<float4> R8G8B8A8_UNORM readback"
    );
}
