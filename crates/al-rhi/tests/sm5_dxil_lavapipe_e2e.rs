//! End-to-end live Vulkan 1.4 (Mesa Lavapipe) shader execution tests for:
//! - Entry #269 & PR #80: SM5 HLSL Texture2D.Load/offset/GetDimensions/Gather/GatherGreen
//!   and ByteAddressBuffer.Load4 / RWByteAddressBuffer.Store / InterlockedAdd / InterlockedCompareExchange
//! - Entry #272: DXIL SM 6.4 Dot4AddI8Packed / Dot4AddU8Packed / Pack4x8 / Unpack4x8
//! - Entry #272: DXIL SM 6.5 WaveMatch / WaveMultiPrefixOp / WaveMultiPrefixBitCount
//! - Entries #272 & #274: DXIL SM 6.5 Amplification (TaskEXT) -> Mesh (MeshEXT) -> Fragment draw
//!
//! Skips gracefully only when no Vulkan device is available on the host.

use al_rhi::d3d12_vk_exec::{
    compile_shader_container_to_spirv, validate_spirv_declared_bindings, D3d12ExecBoundSlot,
    D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12ShaderContainerKind, D3d12VkExecutor,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::{
    build_dxbc_container, compile_hlsl_to_dxbc, wrap_bitcode_as_dxil_chunk, BitcodeWriter,
    DxbcBindingKind, DxbcProgramStage, DxbcSpirvBinding, HlslCompileOptions, WaveTarget,
};

// Spec: https://llvm.org/docs/BitCodeFormat.html
const BLOCKINFO_BLOCK_ID: u32 = 0;
const MODULE_BLOCK_ID: u32 = 8;
const TYPE_BLOCK_ID_NEW: u32 = 17;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;

const BLOCKINFO_CODE_SETBID: u32 = 1;
const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_FUNCTION: u32 = 8;

const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_VECTOR: u32 = 12;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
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
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_ALLOCA: u32 = 19;
const FUNC_CODE_INST_LOAD: u32 = 20;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_CALL: u32 = 34;
const FUNC_CODE_INST_GEP: u32 = 43;
const FUNC_CODE_INST_STORE: u32 = 44;

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v) as u64) << 1 | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abw: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    w.write_unabbrev(abw, code, &ops);
}

fn write_md_blockinfo(w: &mut BitcodeWriter) {
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);
}

fn write_vst_entries(w: &mut BitcodeWriter, entries: &[(u64, &str)]) {
    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for &(vid, name) in entries {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);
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

fn open_vulkan_executor(label: &str) -> Option<(D3d12VkExecutor, VulkanAdapterInfo, WaveTarget)> {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[{label}] skipped: no Vulkan device available");
        return None;
    };
    let info = vk_dev.adapter_info().clone();
    let wave_target = if info.capabilities.subgroup_size == 64 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    };
    let exec = D3d12VkExecutor::new(vk_dev).expect("D3d12VkExecutor::new");
    Some((exec, info, wave_target))
}

fn read_u32_le(buf: &[u8], byte_off: usize) -> u32 {
    u32::from_le_bytes(buf[byte_off..byte_off + 4].try_into().unwrap())
}

fn read_i32_le(buf: &[u8], byte_off: usize) -> i32 {
    i32::from_le_bytes(buf[byte_off..byte_off + 4].try_into().unwrap())
}

fn read_f32_le(buf: &[u8], byte_off: usize) -> f32 {
    f32::from_le_bytes(buf[byte_off..byte_off + 4].try_into().unwrap())
}

fn default_graphics_pso(
    id: u64,
    as_spirv: Option<Vec<u32>>,
    ms_spirv: Option<Vec<u32>>,
    ps_spirv: Option<Vec<u32>>,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: Vec::new(),
        gs_spirv: None,
        as_spirv,
        ms_spirv,
        ps_spirv,
        bindings: Vec::new(),
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: 3,
        cull_mode: 1,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: 8,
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
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

/// Test 1: SM5 HLSL `Texture2D<float4>.Load` (with & without texel offset),
/// `GetDimensions`, `Gather`, and `GatherGreen` with exact IEEE-754 float readback.
#[test]
fn e2e_sm5_hlsl_texture_load_offset_getdimensions_gather() {
    let Some((mut exec, info, wave_target)) = open_vulkan_executor("e2e_sm5_tex") else {
        return;
    };

    let cs_hlsl = r#"
        Texture2D<float4> tex : register(t0);
        SamplerState samp : register(s0);
        RWStructuredBuffer<float4> outBuf : register(u0);

        [numthreads(1, 1, 1)]
        void main() {
            uint w0 = 0u;
            uint h0 = 0u;
            uint lv0 = 0u;
            tex.GetDimensions(0u, w0, h0, lv0);

            uint w1 = 0u;
            uint h1 = 0u;
            uint lv1 = 0u;
            tex.GetDimensions(1u, w1, h1, lv1);

            outBuf[0] = tex.Load(int3(1, 2, 0));
            outBuf[1] = tex.Load(int3(1, 1, 0), int2(1, -1));
            outBuf[2] = tex.Load(int3(1, 0, 1));
            outBuf[3] = float4((float)w0, (float)h0, (float)lv0, (float)w1);
            outBuf[4] = float4((float)h1, (float)lv1, 0.0, 1.0);
            outBuf[5] = tex.Gather(samp, float2(0.5, 0.5));
            outBuf[6] = tex.GatherGreen(samp, float2(0.5, 0.5));
            outBuf[7] = tex.GatherGreen(samp, float2(0.25, 0.25), int2(1, 1));
        }
    "#;

    let dxbc = compile_hlsl_to_dxbc(
        cs_hlsl,
        &HlslCompileOptions {
            source_name: "e2e_sm5_tex.hlsl",
            entry_point: "main",
            target: "cs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile SM5 HLSL texture intrinsics");

    let (kind, cs, _) = compile_shader_container_to_spirv(
        &dxbc,
        "e2e_sm5_tex_cs",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("lower SM5 DXBC texture shader to SPIR-V");
    assert_eq!(kind, D3d12ShaderContainerKind::DxbcSm5);

    // Mip 0: 4x4 RGBA32F with exact integer-valued floats so bit-exact readback holds.
    let mip0_px = |x: u32, y: u32| -> [f32; 4] {
        [
            (10 + x + y * 10) as f32,
            (100 + x * 2 + y * 20) as f32,
            (1000 + x * 3 + y * 30) as f32,
            1.0,
        ]
    };
    // Mip 1: 2x2 RGBA32F with distinct values.
    let mip1_px = |x: u32, y: u32| -> [f32; 4] {
        [
            (500 + x + y * 10) as f32,
            (600 + x * 2 + y * 20) as f32,
            (700 + x * 3 + y * 30) as f32,
            2.0,
        ]
    };

    let mut mip0_bytes = Vec::with_capacity(4 * 4 * 16);
    for y in 0..4u32 {
        for x in 0..4u32 {
            for c in mip0_px(x, y) {
                mip0_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    let mut mip1_bytes = Vec::with_capacity(2 * 2 * 16);
    for y in 0..2u32 {
        for x in 0..2u32 {
            for c in mip1_px(x, y) {
                mip1_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    // Pad upload buffers to 256-byte rows for CopyBufferToTexture alignment.
    let mut up0 = Vec::with_capacity(256 * 4);
    for y in 0..4usize {
        up0.extend_from_slice(&mip0_bytes[y * 64..(y + 1) * 64]);
        up0.resize((y + 1) * 256, 0);
    }
    let mut up1 = Vec::with_capacity(256 * 2);
    for y in 0..2usize {
        up1.extend_from_slice(&mip1_bytes[y * 32..(y + 1) * 32]);
        up1.resize((y + 1) * 256, 0);
    }

    let uav_bytes = 8 * 16u64;
    let pso = D3d12ExecComputePsoSpec {
        id: 1,
        cs_spirv: cs.spirv.words,
        bindings: to_exec_bindings(&cs.bindings),
    };
    let resources = vec![
        D3d12ExecResourceSpec {
            id: 10,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: up0.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 11,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: up1.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 20,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 2,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 30,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: uav_bytes,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 31,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: uav_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let mut bound = Vec::new();
    for b in &cs.bindings {
        let payload = match b.kind {
            DxbcBindingKind::TextureSrv => D3d12ExecResolvedBinding::texture_srv_2d(20, 0, 2),
            DxbcBindingKind::Sampler => D3d12ExecResolvedBinding::Sampler {
                filter: 0, // point filter
                address_u: 3,
                address_v: 3,
                address_w: 3,
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison_func: 1,
                border_color: 0,
                custom_border_rgba: None,
                min_lod: 0.0,
                max_lod: 1.0,
            },
            DxbcBindingKind::StructuredUav => D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 30,
                offset: 0,
                size: uav_bytes,
            },
            other => panic!("unexpected binding kind {other:?}"),
        };
        bound.push(D3d12ExecBoundSlot {
            spirv_binding: b.spirv_binding,
            kind: binding_kind_code(b.kind),
            stages: 0x20,
            payload,
        });
    }

    let cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 20,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 10,
            src_offset: 0,
            row_pitch: 256,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 20,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 11,
            src_offset: 0,
            row_pitch: 256,
            width: 2,
            height: 2,
            depth: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 1,
            bindings: bound,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 31,
            dst_offset: 0,
            src_id: 30,
            src_offset: 0,
            num_bytes: uav_bytes,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(10, up0.as_slice()), (11, up1.as_slice())],
            &[(31, uav_bytes as usize)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute SM5 texture intrinsics batch");
    let (_, raw) = batch
        .readback_buffers
        .into_iter()
        .next()
        .expect("readback buffer");
    let slot = |i: usize| -> [f32; 4] {
        let b = i * 16;
        [
            read_f32_le(&raw, b),
            read_f32_le(&raw, b + 4),
            read_f32_le(&raw, b + 8),
            read_f32_le(&raw, b + 12),
        ]
    };

    assert_eq!(slot(0), mip0_px(1, 2), "Load(1,2,0)");
    assert_eq!(slot(1), mip0_px(2, 0), "Load(1,1,0, offset=(1,-1))");
    assert_eq!(slot(2), mip1_px(1, 0), "Load(1,0,1) mip 1");
    assert_eq!(slot(3), [4.0, 4.0, 2.0, 2.0], "GetDimensions mip 0 + w1");
    assert_eq!(slot(4), [2.0, 2.0, 0.0, 1.0], "GetDimensions mip 1");

    // Gather quad order in HLSL/Vulkan OpImageGather at uv=(0.5, 0.5) on 4x4:
    // center texel coord (1.5, 1.5) -> quad texels: (-,+)=(1,2), (+,+)=(2,2), (+,-)=(2,1), (-,-)=(1,1).
    let expected_gather_r = [
        mip0_px(1, 2)[0],
        mip0_px(2, 2)[0],
        mip0_px(2, 1)[0],
        mip0_px(1, 1)[0],
    ];
    let expected_gather_g = [
        mip0_px(1, 2)[1],
        mip0_px(2, 2)[1],
        mip0_px(2, 1)[1],
        mip0_px(1, 1)[1],
    ];
    // uv=(0.25, 0.25) -> (0.5, 0.5) + offset (1,1) -> quad around (1.5, 1.5).
    assert_eq!(slot(5), expected_gather_r, "Gather (red)");
    assert_eq!(slot(6), expected_gather_g, "GatherGreen");
    assert_eq!(slot(7), expected_gather_g, "GatherGreen offset (1,1)");

    eprintln!(
        "[e2e_sm5_tex] device=`{}` Load={:?} Offset={:?} Mip1={:?} Dims={:?} GatherR={:?} GatherG={:?} PASS",
        info.device_name, slot(0), slot(1), slot(2), slot(3), slot(5), slot(6)
    );
}

/// Test 2: SM5 HLSL `ByteAddressBuffer.Load4`, `RWByteAddressBuffer.Store`,
/// `InterlockedAdd`, and `InterlockedCompareExchange` across 64 parallel threads.
#[test]
fn e2e_sm5_hlsl_raw_byteaddress_load4_store_and_interlocked_atomics() {
    let Some((mut exec, info, wave_target)) = open_vulkan_executor("e2e_sm5_raw_atomic") else {
        return;
    };

    let cs_hlsl = r#"
        ByteAddressBuffer rawSrc : register(t0);
        RWByteAddressBuffer rawDst : register(u0);
        RWStructuredBuffer<uint> atomBuf : register(u1);

        [numthreads(64, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
            if (tid.x == 0u) {
                uint4 v0 = rawSrc.Load4(0u);
                uint4 v1 = rawSrc.Load4(16u);
                rawDst.Store4(0u, v0);
                rawDst.Store(16u, v1.x);
                rawDst.Store(20u, v1.y);
                rawDst.Store(24u, v1.z);
                rawDst.Store(28u, v1.w);
            }

            uint addOrig = 0u;
            InterlockedAdd(atomBuf[0], tid.x + 1u, addOrig);

            uint casOrig = 0u;
            InterlockedCompareExchange(atomBuf[1], 0u, tid.x + 100u, casOrig);

            InterlockedMin(atomBuf[2], 1000u - tid.x);
            InterlockedMax(atomBuf[3], tid.x * 3u);

            atomBuf[16u + tid.x] = addOrig;
            atomBuf[80u + tid.x] = casOrig;
        }
    "#;

    let dxbc = compile_hlsl_to_dxbc(
        cs_hlsl,
        &HlslCompileOptions {
            source_name: "e2e_sm5_raw_atomic.hlsl",
            entry_point: "main",
            target: "cs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile SM5 HLSL raw + atomics shader");

    let (kind, cs, _) = compile_shader_container_to_spirv(
        &dxbc,
        "e2e_sm5_raw_atomic_cs",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("lower SM5 DXBC raw + atomics shader to SPIR-V");
    assert_eq!(kind, D3d12ShaderContainerKind::DxbcSm5);
    assert_eq!(cs.workgroup_size, [64, 1, 1]);

    let src_words: [u32; 8] = [
        0xDEAD_BEEF,
        0x1234_5678,
        0xCAFE_BABE,
        0x0F1E_2D3C,
        0xAAAA_5555,
        0x0000_0042,
        0xFFFF_0001,
        0x8000_0007,
    ];
    let mut src_bytes = vec![0u8; 256];
    for (i, w) in src_words.iter().enumerate() {
        src_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }

    // Initialize atomBuf: [0]=0 (sum), [1]=0 (CAS), [2]=u32::MAX (min), [3]=0 (max).
    let atom_count = 160usize;
    let atom_bytes = (atom_count * 4) as u64;
    let mut atom_init = vec![0u8; atom_bytes as usize];
    atom_init[8..12].copy_from_slice(&u32::MAX.to_le_bytes());

    let pso = D3d12ExecComputePsoSpec {
        id: 2,
        cs_spirv: cs.spirv.words,
        bindings: to_exec_bindings(&cs.bindings),
    };
    let resources = vec![
        D3d12ExecResourceSpec {
            id: 10,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 11,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 12,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 20,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: atom_bytes,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 21,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: atom_bytes,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 22,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: atom_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let mut bound = Vec::new();
    for b in &cs.bindings {
        let payload = match (b.kind, b.register) {
            (DxbcBindingKind::StructuredSrv, 0) => D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 10,
                offset: 0,
                size: 256,
            },
            (DxbcBindingKind::StructuredUav, 0) => D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 11,
                offset: 0,
                size: 256,
            },
            (DxbcBindingKind::StructuredUav, 1) => D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 21,
                offset: 0,
                size: atom_bytes,
            },
            other => panic!("unexpected binding {other:?}"),
        };
        bound.push(D3d12ExecBoundSlot {
            spirv_binding: b.spirv_binding,
            kind: binding_kind_code(b.kind),
            stages: 0x20,
            payload,
        });
    }

    let cmds = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 21,
            dst_offset: 0,
            src_id: 20,
            src_offset: 0,
            num_bytes: atom_bytes,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 2,
            bindings: bound,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 12,
            dst_offset: 0,
            src_id: 11,
            src_offset: 0,
            num_bytes: 256,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 22,
            dst_offset: 0,
            src_id: 21,
            src_offset: 0,
            num_bytes: atom_bytes,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(10, src_bytes.as_slice()), (20, atom_init.as_slice())],
            &[(12, 256), (22, atom_bytes as usize)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute SM5 raw + atomics batch");

    let raw_rb = &batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 12)
        .unwrap()
        .1;
    let atom_rb = &batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 22)
        .unwrap()
        .1;

    for (i, &exp) in src_words.iter().enumerate() {
        assert_eq!(
            read_u32_le(raw_rb, i * 4),
            exp,
            "rawDst Load4/Store word[{i}] mismatch"
        );
    }

    let final_sum = read_u32_le(atom_rb, 0);
    let cas_winner = read_u32_le(atom_rb, 4);
    let final_min = read_u32_le(atom_rb, 8);
    let final_max = read_u32_le(atom_rb, 12);
    assert_eq!(final_sum, 64 * 65 / 2, "InterlockedAdd sum of 1..=64");
    assert!(
        (100..164).contains(&cas_winner),
        "InterlockedCompareExchange winner out of range: {cas_winner}"
    );
    assert_eq!(final_min, 1000 - 63, "InterlockedMin");
    assert_eq!(final_max, 63 * 3, "InterlockedMax");

    let mut zero_cas_count = 0usize;
    let mut winning_tid = None;
    let mut distinct_add_orig = std::collections::BTreeSet::new();
    for tid in 0..64usize {
        let add_orig = read_u32_le(atom_rb, (16 + tid) * 4);
        assert!(add_orig < final_sum, "add_orig out of range: {add_orig}");
        distinct_add_orig.insert(add_orig);

        let cas_orig = read_u32_le(atom_rb, (80 + tid) * 4);
        if cas_orig == 0 {
            zero_cas_count += 1;
            winning_tid = Some(tid as u32);
        } else {
            assert_eq!(
                cas_orig, cas_winner,
                "losing CAS thread {tid} saw {cas_orig}, expected winner {cas_winner}"
            );
        }
    }
    assert_eq!(
        distinct_add_orig.len(),
        64,
        "all 64 InterlockedAdd original values must be unique"
    );
    assert_eq!(zero_cas_count, 1, "exactly one thread must win CAS");
    assert_eq!(winning_tid.unwrap() + 100, cas_winner);

    eprintln!(
        "[e2e_sm5_raw_atomic] device=`{}` sum={final_sum} cas_winner={cas_winner} min={final_min} max={final_max} PASS",
        info.device_name
    );
}

/// Builds an SM 6.4 Compute Shader DXIL container that reads dynamic `(a, b, acc)` from `t0`
/// and runs `Dot4AddI8Packed` (163), `Dot4AddU8Packed` (164), `Pack4x8` (220, all 3 modes),
/// and `Unpack4x8` (219, U8 & S8), storing 16 `i32` outputs into `u0`.
fn build_sm64_dp4a_pack_unpack_cs_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_md_blockinfo(&mut w);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 4
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.i32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 1]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.fouri32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 6
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 0]); // 8: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 3, 1, 1, 2]); // 9: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 4, 1, 1]); // 10: rawBufferLoad.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 3]); // 11: rawBufferStore.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 1, 1]); // 12: dot4AddPacked.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 1, 1, 1, 1]); // 13: pack4x8.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 1, 1, 1]); // 14: unpack4x8.i32
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 2: rawBufferLoad.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 3: rawBufferStore.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 4: dot4AddPacked.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 5: pack4x8.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 6: unpack4x8.i32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 7: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 8: i32 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 9: i32 1
    w.end_subblock(4, mcb);

    write_vst_entries(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandle"),
            (2, "dx.op.rawBufferLoad.i32"),
            (3, "dx.op.rawBufferStore.i32"),
            (4, "dx.op.dot4AddPacked.i32"),
            (5, "dx.op.pack4x8.i32"),
            (6, "dx.op.unpack4x8.i32"),
        ],
    );

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // md 2: i32 4
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: {"cs", 6, 4}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 4
    w.write_unabbrev(4, METADATA_VALUE, &[8, 0]); // md 5: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[1, 9]); // md 6: i32 1
    w.write_unabbrev(4, METADATA_NODE, &[7, 7, 7]); // md 7: !{1, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[3, 8]); // md 8: props !{4, !{1, 1, 1}}
    w.write_unabbrev(4, METADATA_NODE, &[6, 5, 0, 0, 9]); // md 9: entry point
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[9]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 10: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(139)]); // 11: RAW_BUFFER_LOAD
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 12: RAW_BUFFER_STORE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(163)]); // 13: DOT4_ADD_I8_PACKED
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(164)]); // 14: DOT4_ADD_U8_PACKED
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(220)]); // 15: PACK_4X8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(219)]); // 16: UNPACK_4X8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 17: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 18: 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 19: 16
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 20: 32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(48)]); // 21: 48
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 22: SRV class = 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 23: UAV class = 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]); // 24: mask 0xF
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 25: false
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // 26: srv = createHandle(57, SRV=0, 0, 0, false)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(26, 1),
            rel(26, 10),
            rel(26, 22),
            rel(26, 17),
            rel(26, 17),
            rel(26, 25),
        ],
    );
    // 27: uav = createHandle(57, UAV=1, 0, 0, false)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(27, 1),
            rel(27, 10),
            rel(27, 23),
            rel(27, 17),
            rel(27, 17),
            rel(27, 25),
        ],
    );
    // 28: in0 = rawBufferLoad(srv, 0, 0) -> {acc, a_pk, b_pk, unused}
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(28, 2),
            rel(28, 11),
            rel(28, 26),
            rel(28, 17),
            rel(28, 17),
        ],
    );
    // 29: in1 = rawBufferLoad(srv, 16, 0) -> {p0, p1, p2, p3}
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(29, 2),
            rel(29, 11),
            rel(29, 26),
            rel(29, 19),
            rel(29, 17),
        ],
    );
    // 30..32: acc, a_pk, b_pk
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(30, 28), 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(31, 28), 1]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(32, 28), 2]);
    // 33..36: p0, p1, p2, p3
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(33, 29), 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(34, 29), 1]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(35, 29), 2]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(36, 29), 3]);
    // 37: d4i = dot4AddPacked(163, acc, a_pk, b_pk)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(37, 4),
            rel(37, 13),
            rel(37, 30),
            rel(37, 31),
            rel(37, 32),
        ],
    );
    // 38: d4u = dot4AddPacked(164, acc, a_pk, b_pk)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(38, 4),
            rel(38, 14),
            rel(38, 30),
            rel(38, 31),
            rel(38, 32),
        ],
    );
    // 39: pk_t = pack4x8(220, mode=0 Trunc, p0, p1, p2, p3)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(39, 5),
            rel(39, 15),
            rel(39, 17),
            rel(39, 33),
            rel(39, 34),
            rel(39, 35),
            rel(39, 36),
        ],
    );
    // 40: pk_u = pack4x8(220, mode=1 UClamp, p0, p1, p2, p3)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(40, 5),
            rel(40, 15),
            rel(40, 9),
            rel(40, 33),
            rel(40, 34),
            rel(40, 35),
            rel(40, 36),
        ],
    );
    // 41: pk_s = pack4x8(220, mode=2 SClamp, p0, p1, p2, p3)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(41, 5),
            rel(41, 15),
            rel(41, 18),
            rel(41, 33),
            rel(41, 34),
            rel(41, 35),
            rel(41, 36),
        ],
    );
    // 42: unp_u = unpack4x8(219, mode=0 U8, a_pk)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(42, 6), rel(42, 16), rel(42, 17), rel(42, 31)],
    );
    // 43: unp_s = unpack4x8(219, mode=1 S8, a_pk)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(43, 6), rel(43, 16), rel(43, 9), rel(43, 31)],
    );
    // 44..47: unp_u lanes
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(44, 42), 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(45, 42), 1]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(46, 42), 2]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(47, 42), 3]);
    // 48..51: unp_s lanes
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(48, 43), 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(49, 43), 1]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(50, 43), 2]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(51, 43), 3]);

    // Store row 0 (offset 0): {d4i, d4u, pk_t, pk_u}
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(52, 3),
            rel(52, 12),
            rel(52, 27),
            rel(52, 17),
            rel(52, 17),
            rel(52, 37),
            rel(52, 38),
            rel(52, 39),
            rel(52, 40),
            rel(52, 24),
        ],
    );
    // Store row 1 (offset 16): {pk_s, 0, 0, 0}
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(52, 3),
            rel(52, 12),
            rel(52, 27),
            rel(52, 19),
            rel(52, 17),
            rel(52, 41),
            rel(52, 17),
            rel(52, 17),
            rel(52, 17),
            rel(52, 24),
        ],
    );
    // Store row 2 (offset 32): unp_u.{0,1,2,3}
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(52, 3),
            rel(52, 12),
            rel(52, 27),
            rel(52, 20),
            rel(52, 17),
            rel(52, 44),
            rel(52, 45),
            rel(52, 46),
            rel(52, 47),
            rel(52, 24),
        ],
    );
    // Store row 3 (offset 48): unp_s.{0,1,2,3}
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(52, 3),
            rel(52, 12),
            rel(52, 27),
            rel(52, 21),
            rel(52, 17),
            rel(52, 48),
            rel(52, 49),
            rel(52, 50),
            rel(52, 51),
            rel(52, 24),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 4, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Test 3: DXIL SM 6.4 `Dot4AddI8Packed`, `Dot4AddU8Packed`, `Pack4x8`, `Unpack4x8`
/// executed live on Vulkan 1.4 Lavapipe with negative signed bytes and high unsigned bytes.
#[test]
fn e2e_dxil_sm64_dot4add_packed_and_pack_unpack_4x8() {
    let Some((mut exec, info, wave_target)) = open_vulkan_executor("e2e_dxil_dp4a") else {
        return;
    };

    let dxbc = build_sm64_dp4a_pack_unpack_cs_dxbc();
    let (kind, cs, _) = compile_shader_container_to_spirv(
        &dxbc,
        "e2e_sm64_dp4a_cs",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile SM 6.4 dp4a/pack/unpack DXIL");
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);

    // Dynamic input buffers so driver cannot constant-fold away the actual ops.
    let acc: i32 = 1000;
    let a_bytes: [u8; 4] = [0x80, 0xFF, 0x7F, 0xC0]; // signed: [-128, -1, 127, -64], unsigned: [128, 255, 127, 192]
    let b_bytes: [u8; 4] = [0xFE, 0x81, 0xF0, 0x05]; // signed: [-2, -127, -16, 5], unsigned: [254, 129, 240, 5]
    let a_pk = u32::from_le_bytes(a_bytes);
    let b_pk = u32::from_le_bytes(b_bytes);
    let p_in: [i32; 4] = [-200, 300, -5, 130];

    let mut in_bytes = vec![0u8; 256];
    in_bytes[0..4].copy_from_slice(&acc.to_le_bytes());
    in_bytes[4..8].copy_from_slice(&a_pk.to_le_bytes());
    in_bytes[8..12].copy_from_slice(&b_pk.to_le_bytes());
    for (i, &v) in p_in.iter().enumerate() {
        in_bytes[16 + i * 4..20 + i * 4].copy_from_slice(&v.to_le_bytes());
    }

    let uav_bytes = 64u64;
    let pso = D3d12ExecComputePsoSpec {
        id: 3,
        cs_spirv: cs.spirv.words,
        bindings: to_exec_bindings(&cs.bindings),
    };
    let resources = vec![
        D3d12ExecResourceSpec {
            id: 10,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 11,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: uav_bytes,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 12,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: uav_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let bound = vec![
        D3d12ExecBoundSlot {
            spirv_binding: al_shader::spirv_binding_for_srv(0),
            kind: 2,
            stages: 0x20,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 10,
                offset: 0,
                size: 256,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: al_shader::spirv_binding_for_uav(0),
            kind: 4,
            stages: 0x20,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 11,
                offset: 0,
                size: uav_bytes,
            },
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 3,
            bindings: bound,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 12,
            dst_offset: 0,
            src_id: 11,
            src_offset: 0,
            num_bytes: uav_bytes,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(10, in_bytes.as_slice())],
            &[(12, uav_bytes as usize)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute SM 6.4 dp4a/pack/unpack batch");
    let (_, raw) = batch.readback_buffers.into_iter().next().unwrap();

    let exp_d4i = a_bytes.iter().zip(b_bytes.iter()).fold(acc, |s, (&a, &b)| {
        s + i32::from(a as i8) * i32::from(b as i8)
    });
    let exp_d4u = a_bytes
        .iter()
        .zip(b_bytes.iter())
        .fold(acc as u32, |s, (&a, &b)| s + u32::from(a) * u32::from(b));
    let exp_pk_t = u32::from_le_bytes(p_in.map(|v| (v as u32 & 0xFF) as u8));
    let exp_pk_u = u32::from_le_bytes(p_in.map(|v| v.clamp(0, 255) as u8));
    let exp_pk_s = u32::from_le_bytes(p_in.map(|v| (v.clamp(-128, 127) as i8) as u8));
    let exp_unp_u = a_bytes.map(u32::from);
    let exp_unp_s = a_bytes.map(|b| i32::from(b as i8));

    let got_d4i = read_i32_le(&raw, 0);
    let got_d4u = read_u32_le(&raw, 4);
    let got_pk_t = read_u32_le(&raw, 8);
    let got_pk_u = read_u32_le(&raw, 12);
    let got_pk_s = read_u32_le(&raw, 16);
    let got_unp_u = [0, 1, 2, 3].map(|i| read_u32_le(&raw, 32 + i * 4));
    let got_unp_s = [0, 1, 2, 3].map(|i| read_i32_le(&raw, 48 + i * 4));

    assert_ne!(
        exp_d4i as u32, exp_d4u,
        "signed and unsigned dot4 must differ"
    );
    assert_eq!(got_d4i, exp_d4i, "Dot4AddI8Packed");
    assert_eq!(got_d4u, exp_d4u, "Dot4AddU8Packed");
    assert_eq!(got_pk_t, exp_pk_t, "Pack4x8 Trunc");
    assert_eq!(got_pk_u, exp_pk_u, "Pack4x8 UClamp");
    assert_eq!(got_pk_s, exp_pk_s, "Pack4x8 SClamp");
    assert_eq!(got_unp_u, exp_unp_u, "Unpack4x8 U8");
    assert_eq!(got_unp_s, exp_unp_s, "Unpack4x8 S8");

    eprintln!(
        "[e2e_dxil_dp4a] device=`{}` d4i={got_d4i} d4u={got_d4u} pk=({got_pk_t:#010x},{got_pk_u:#010x},{got_pk_s:#010x}) unp_u={got_unp_u:?} unp_s={got_unp_s:?} PASS",
        info.device_name
    );
}

/// Builds an SM 6.5 Compute Shader DXIL container (`[numthreads(32, 1, 1)]`) calling:
/// - `WaveMatch(key)` where `key = lane_idx & 1`
/// - `WaveMultiPrefixOp(Sum, val = lane_idx + 1, mask)`
/// - `WaveMultiPrefixOp(Product, factor = key + 2, mask)`
/// - `WaveMultiPrefixBitCount(pred = (lane_idx & 4) == 0, mask)`
///
/// Stores 8 `u32` values per thread into `u0` (stride 32 bytes).
fn build_sm65_wave_match_multi_prefix_cs_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_md_blockinfo(&mut w);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[16]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_VECTOR, &[4, 1]); // 4: <4 x i32>
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 5
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 7: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 8: threadId
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1]); // 9: waveGetLaneIndex / Count
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 1]); // 10: waveMatch.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 1, 1, 1, 1, 3]); // 11: waveMultiPrefixOp.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 2, 1, 1, 1, 1]); // 12: waveMultiPrefixBitCount.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 3, 1, 1, 2]); // 13: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 3]); // 14: rawBufferStore.i32
    w.write_unabbrev(4, TYPE_CODE_VECTOR, &[4, 1]); // 15 (unused)
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: threadId
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: waveGetLaneIndex
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 3: waveGetLaneCount
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 4: waveMatch.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 5: waveMultiPrefixOp.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 6: waveMultiPrefixBitCount.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 7: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 8: rawBufferStore.i32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 9: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 10: i32 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 11: i32 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 12: i32 32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 13: i32 4
    w.end_subblock(4, mcb);

    write_vst_entries(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.threadId.i32"),
            (2, "dx.op.waveGetLaneIndex"),
            (3, "dx.op.waveGetLaneCount"),
            (4, "dx.op.waveMatch.i32"),
            (5, "dx.op.waveMultiPrefixOp.i32"),
            (6, "dx.op.waveMultiPrefixBitCount.i32"),
            (7, "dx.op.createHandle"),
            (8, "dx.op.rawBufferStore.i32"),
        ],
    );

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 9]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 10]); // md 2: i32 5
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: {"cs", 6, 5}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 4
    w.write_unabbrev(4, METADATA_VALUE, &[7, 0]); // md 5: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[1, 11]); // md 6: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 12]); // md 7: i32 32
    w.write_unabbrev(4, METADATA_VALUE, &[1, 13]); // md 8: i32 4
    w.write_unabbrev(4, METADATA_NODE, &[8, 7, 7]); // md 9: !{32, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[9, 10]); // md 10: props !{4, !{32, 1, 1}}
    w.write_unabbrev(4, METADATA_NODE, &[6, 5, 0, 0, 11]); // md 11: entry point
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[11]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 14: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(93)]); // 15: THREAD_ID
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(111)]); // 16: WAVE_GET_LANE_INDEX
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(112)]); // 17: WAVE_GET_LANE_COUNT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(165)]); // 18: WAVE_MATCH
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(166)]); // 19: WAVE_MULTI_PREFIX_OP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(167)]); // 20: WAVE_MULTI_PREFIX_BIT_COUNT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 21: RAW_BUFFER_STORE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 22: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 23: 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 24: 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 25: 16
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 26: Sum = 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 27: Product = 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 28: UAV class = 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]); // 29: mask 0xF
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 30: false
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // 31: uav = createHandle(57, UAV=1, 0, 0, false)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(31, 7),
            rel(31, 14),
            rel(31, 28),
            rel(31, 22),
            rel(31, 22),
            rel(31, 30),
        ],
    );
    // 32: tid = threadId(93, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(32, 1), rel(32, 15), rel(32, 22)],
    );
    // 33: lane = waveGetLaneIndex(111)
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(33, 2), rel(33, 16)]);
    // 34: lane_cnt = waveGetLaneCount(112)
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(34, 3), rel(34, 17)]);
    // 35: key = and(lane, 1)  (LLVM 3.7 BINOP opcode 10 = And; 4 lanes/group even on Wave8)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(35, 33), rel(35, 11), 10]);
    // 36: val = add(lane, 1)  (BINOP opcode 0 = Add)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(36, 33), rel(36, 11), 0]);
    // 37: factor = add(key, 2)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(37, 35), rel(37, 23), 0]);
    // 38: bit4 = and(lane, 4)  (LLVM 3.7 BINOP opcode 10 = And)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(38, 33), rel(38, 13), 10]);
    // 39: pred = icmp eq bit4, 0  (CMP2: op=op, op=op, predicate=32 (ICMP_EQ))
    w.write_unabbrev(4, 28, &[rel(39, 38), rel(39, 22), 32]);
    // 40: mask = waveMatch(165, key)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(40, 4), rel(40, 18), rel(40, 35)],
    );
    // 41..44: m0..m3
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(41, 40), 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(42, 40), 1]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(43, 40), 2]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(44, 40), 3]);
    // 45: mp_sum = waveMultiPrefixOp(166, val, m0, m1, m2, m3, Sum=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(45, 5),
            rel(45, 19),
            rel(45, 36),
            rel(45, 41),
            rel(45, 42),
            rel(45, 43),
            rel(45, 44),
            rel(45, 26),
        ],
    );
    // 46: mp_prod = waveMultiPrefixOp(166, factor, m0, m1, m2, m3, Product=4)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(46, 5),
            rel(46, 19),
            rel(46, 37),
            rel(46, 41),
            rel(46, 42),
            rel(46, 43),
            rel(46, 44),
            rel(46, 27),
        ],
    );
    // 47: mp_bc = waveMultiPrefixBitCount(167, pred, m0, m1, m2, m3)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(47, 6),
            rel(47, 20),
            rel(47, 39),
            rel(47, 41),
            rel(47, 42),
            rel(47, 43),
            rel(47, 44),
        ],
    );
    // 48: base0 = mul(tid, 32)  (BINOP opcode 2 = Mul)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(48, 32), rel(48, 12), 2]);
    // 49: base1 = add(base0, 16)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(49, 48), rel(49, 25), 0]);
    // Store row 0: (lane, lane_cnt, m0, m1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(50, 8),
            rel(50, 21),
            rel(50, 31),
            rel(50, 48),
            rel(50, 22),
            rel(50, 33),
            rel(50, 34),
            rel(50, 41),
            rel(50, 42),
            rel(50, 29),
        ],
    );
    // Store row 1: (mp_sum, mp_prod, mp_bc, key)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(50, 8),
            rel(50, 21),
            rel(50, 31),
            rel(50, 49),
            rel(50, 22),
            rel(50, 45),
            rel(50, 46),
            rel(50, 47),
            rel(50, 35),
            rel(50, 29),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Test 4: DXIL SM 6.5 `WaveMatch`, `WaveMultiPrefixOp` (Sum & Product),
/// and `WaveMultiPrefixBitCount` executed live on Vulkan 1.4 Lavapipe.
#[test]
fn e2e_dxil_sm65_wave_match_and_multi_prefix() {
    let Some((mut exec, info, wave_target)) = open_vulkan_executor("e2e_dxil_wave_mp") else {
        return;
    };

    let dxbc = build_sm65_wave_match_multi_prefix_cs_dxbc();
    let (kind, cs, _) = compile_shader_container_to_spirv(
        &dxbc,
        "e2e_sm65_wave_mp_cs",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile SM 6.5 WaveMatch/MultiPrefix DXIL");
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);
    assert!(cs.spirv.validation.uses_subgroup_ops);

    let uav_bytes = 32 * 32u64;
    let pso = D3d12ExecComputePsoSpec {
        id: 4,
        cs_spirv: cs.spirv.words,
        bindings: to_exec_bindings(&cs.bindings),
    };
    let resources = vec![
        D3d12ExecResourceSpec {
            id: 10,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: uav_bytes,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 11,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: uav_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 4,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: al_shader::spirv_binding_for_uav(0),
                kind: 4,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 10,
                    offset: 0,
                    size: uav_bytes,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 11,
            dst_offset: 0,
            src_id: 10,
            src_offset: 0,
            num_bytes: uav_bytes,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(11, uav_bytes as usize)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute SM 6.5 WaveMatch/MultiPrefix batch");
    let (_, raw) = batch.readback_buffers.into_iter().next().unwrap();

    let lane_cnt = read_u32_le(&raw, 4);
    assert!(
        (4..=64).contains(&lane_cnt) && lane_cnt.is_power_of_two(),
        "unexpected lane_cnt={lane_cnt}"
    );
    let active_lanes = lane_cnt.min(32);

    for tid in 0..32u32 {
        let base = (tid as usize) * 32;
        let lane = read_u32_le(&raw, base);
        let lcnt = read_u32_le(&raw, base + 4);
        let m0 = read_u32_le(&raw, base + 8);
        let m1 = read_u32_le(&raw, base + 12);
        let mp_sum = read_u32_le(&raw, base + 16);
        let mp_prod = read_u32_le(&raw, base + 20);
        let mp_bc = read_u32_le(&raw, base + 24);
        let key = read_u32_le(&raw, base + 28);

        let exp_lane = tid % lane_cnt;
        let exp_key = exp_lane & 1;
        let mut exp_m0 = 0u32;
        let mut exp_sum = 0u32;
        let mut exp_prod = 1u32;
        let mut exp_bc = 0u32;
        for other in 0..active_lanes {
            let other_key = other & 1;
            if other_key == exp_key {
                exp_m0 |= 1u32 << other;
                if other < exp_lane {
                    exp_sum = exp_sum.wrapping_add(other + 1);
                    exp_prod = exp_prod.wrapping_mul(other_key + 2);
                    if (other & 4) == 0 {
                        exp_bc += 1;
                    }
                }
            }
        }

        assert_eq!(lane, exp_lane, "tid={tid} lane");
        assert_eq!(lcnt, lane_cnt, "tid={tid} lane_cnt");
        assert_eq!(key, exp_key, "tid={tid} key");
        assert_eq!(m0, exp_m0, "tid={tid} WaveMatch mask.x");
        assert_eq!(m1, 0, "tid={tid} WaveMatch mask.y");
        assert_eq!(mp_sum, exp_sum, "tid={tid} WaveMultiPrefixSum");
        assert_eq!(mp_prod, exp_prod, "tid={tid} WaveMultiPrefixProduct");
        assert_eq!(mp_bc, exp_bc, "tid={tid} WaveMultiPrefixBitCount");
    }

    eprintln!(
        "[e2e_dxil_wave_mp] device=`{}` subgroup_size={lane_cnt} lane6=(mask={:#x}, sum={}, prod={}, bc={}) lane7=(mask={:#x}, sum={}, prod={}, bc={}) PASS",
        info.device_name,
        read_u32_le(&raw, 6 * 32 + 8),
        read_u32_le(&raw, 6 * 32 + 16),
        read_u32_le(&raw, 6 * 32 + 20),
        read_u32_le(&raw, 6 * 32 + 24),
        read_u32_le(&raw, 7 * 32 + 8),
        read_u32_le(&raw, 7 * 32 + 16),
        read_u32_le(&raw, 7 * 32 + 20),
        read_u32_le(&raw, 7 * 32 + 24),
    );
}

/// Builds an SM 6.5 Amplification Shader DXIL container (`as_6_5`) that populates a
/// local 4-float payload struct `(r, g, b, a)` (promoted to `TaskPayloadWorkgroupEXT`)
/// and calls `dx.op.dispatchMesh.struct.Payload(173, 1, 1, 1, payload)`.
fn build_sm65_amplification_dxbc(rgba: [f32; 4]) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_md_blockinfo(&mut w);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[9]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 2: f32
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 2]); // 3: { f32, f32, f32, f32 }
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[3, 0]); // 4: Payload*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]); // 5: f32*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 7: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 1, 4]); // 8: dispatchMesh
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: dx.op.dispatchMesh.struct.Payload

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 2: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 3: 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 4: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(10)]); // 5: kDxilASStateTag
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 6: payloadBytes
    w.end_subblock(4, mcb);

    write_vst_entries(
        &mut w,
        &[(0, "main"), (1, "dx.op.dispatchMesh.struct.Payload")],
    );

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "as"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 2]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 3]); // md 2: i32 5
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: {"as", 6, 5}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 4
    w.write_unabbrev(4, METADATA_VALUE, &[7, 0]); // md 5: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[1, 4]); // md 6: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 5]); // md 7: i32 10
    w.write_unabbrev(4, METADATA_VALUE, &[1, 6]); // md 8: i32 16
    w.write_unabbrev(4, METADATA_NODE, &[7, 7, 7]); // md 9: !{1, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[10, 9]); // md 10: !{!{1, 1, 1}, 16}
    w.write_unabbrev(4, METADATA_NODE, &[8, 11]); // md 11: props !{10, asState}
    w.write_unabbrev(4, METADATA_NODE, &[6, 5, 0, 0, 12]); // md 12: entry point
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[12]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(173)]); // 7: DISPATCH_MESH
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 8: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 9: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 10: 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 11: 3
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // f32
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(rgba[0].to_bits())]); // 12: r
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(rgba[1].to_bits())]); // 13: g
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(rgba[2].to_bits())]); // 14: b
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(rgba[3].to_bits())]); // 15: a
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // 16: payload = alloca struct.Payload (explicit type flag bit 6 = 64)
    w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[3, 1, 9, 64]);
    // 17: gep payload, 0, 0 (backward refs omit type operands in LLVM 3.7 bitcode)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 3, rel(17, 16), rel(17, 8), rel(17, 8)],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(18, 17), rel(18, 12), 2]);
    // 18: gep payload, 0, 1
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 3, rel(18, 16), rel(18, 8), rel(18, 9)],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(19, 18), rel(19, 13), 2]);
    // 19: gep payload, 0, 2
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 3, rel(19, 16), rel(19, 8), rel(19, 10)],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(20, 19), rel(20, 14), 2]);
    // 20: gep payload, 0, 3
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 3, rel(20, 16), rel(20, 8), rel(20, 11)],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(21, 20), rel(21, 15), 2]);
    // Void: dispatchMesh(173, 1, 1, 1, payload)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(21, 1),
            rel(21, 7),
            rel(21, 9),
            rel(21, 9),
            rel(21, 9),
            rel(21, 16),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Amplification, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Builds an SM 6.5 Mesh Shader DXIL container (`ms_6_5`) that reads the 4-float color
/// payload via `dx.op.getMeshPayload`, emits a fullscreen triangle (3 verts, 1 tri),
/// and forwards the payload color to `COLOR0`.
fn build_sm65_mesh_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_md_blockinfo(&mut w);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[13]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 2: f32
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 2]); // 3
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[3, 0]); // 4: Payload*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]); // 5: f32*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 7: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1]); // 8: getMeshPayload
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1]); // 9: setMeshOutputCounts
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 1, 2, 1]); // 10: storeVertexOutput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 1, 1]); // 11: emitIndices
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 12: i8 (unused)
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: getMeshPayload
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: setMeshOutputCounts
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: storeVertexOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4: emitIndices

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 5: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 6: 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 7: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 8: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 9: 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 10: 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 11: 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 12: f32 comp_type & MSStateTag
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 13: payloadBytes
    w.end_subblock(4, mcb);

    write_vst_entries(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.getMeshPayload.struct.Payload"),
            (2, "dx.op.setMeshOutputCounts"),
            (3, "dx.op.storeVertexOutput.f32"),
            (4, "dx.op.emitIndices"),
        ],
    );

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "ms"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 5]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 6]); // md 2: i32 5
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: {"ms", 6, 5}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);

    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 4
    w.write_unabbrev(4, METADATA_VALUE, &[7, 0]); // md 5: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // md 6: i32 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // md 7: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 9]); // md 8: i32 2
    w.write_unabbrev(4, METADATA_VALUE, &[1, 10]); // md 9: i32 3
    w.write_unabbrev(4, METADATA_VALUE, &[1, 11]); // md 10: i32 4
    w.write_unabbrev(4, METADATA_VALUE, &[1, 12]); // md 11: i32 9
    w.write_unabbrev(4, METADATA_VALUE, &[1, 13]); // md 12: i32 16
    write_str_rec(&mut w, 4, METADATA_STRING, "SV_Position"); // md 13
    write_str_rec(&mut w, 4, METADATA_STRING, "COLOR"); // md 14
    w.write_unabbrev(4, METADATA_NODE, &[7]); // md 15: !{0}
                                              // md 16: out sig elem 0: SV_Position (sem_kind=3, comp=9 f32, rows=1, cols=4, start_row=0, start_col=0)
    w.write_unabbrev(4, METADATA_NODE, &[7, 14, 12, 10, 16, 9, 8, 11, 7, 7]);
    // md 17: out sig elem 1: COLOR0 (sem_kind=0, comp=9 f32, rows=1, cols=4, start_row=1, start_col=0)
    w.write_unabbrev(4, METADATA_NODE, &[8, 15, 12, 7, 16, 9, 8, 11, 8, 7]);
    w.write_unabbrev(4, METADATA_NODE, &[17, 18]); // md 18: outputs list
    w.write_unabbrev(4, METADATA_NODE, &[0, 19, 0]); // md 19: sigs tuple {in, out, prim}
    w.write_unabbrev(4, METADATA_NODE, &[8, 8, 8]); // md 20: !{1, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[21, 10, 8, 9, 13]); // md 21: msState {!{1,1,1}, 3, 1, 2(tri), 16}
    w.write_unabbrev(4, METADATA_NODE, &[12, 22]); // md 22: props !{9, msState}
    w.write_unabbrev(4, METADATA_NODE, &[6, 5, 20, 0, 23]); // md 23: entry point
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[23]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(170)]); // 14: GET_MESH_PAYLOAD
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(168)]); // 15: SET_MESH_OUTPUT_COUNTS
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(171)]); // 16: STORE_VERTEX_OUTPUT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(169)]); // 17: EMIT_INDICES
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // f32
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from((-1.0f32).to_bits())]); // 18: -1.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]); // 19: 0.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 20: 1.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(3.0f32.to_bits())]); // 21: 3.0
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // 22: payload_ptr = getMeshPayload(170)
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(22, 1), rel(22, 14)]);
    // 23..30: gep & load 4 payload floats
    let mut cur = 23usize;
    let mut color_ids = [0usize; 4];
    let col_consts = [7usize, 8, 9, 10];
    for c in 0..4 {
        let gep_id = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[
                1,
                3,
                rel(gep_id, 22),
                rel(gep_id, 7),
                rel(gep_id, col_consts[c]),
            ],
        );
        cur += 1;
        let load_id = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(load_id, gep_id), 2, 0, 0]);
        color_ids[c] = load_id;
        cur += 1;
    }

    // Void: setMeshOutputCounts(168, 3, 1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 2), rel(cur, 15), rel(cur, 10), rel(cur, 8)],
    );

    // Emit 3 fullscreen triangle vertices: (-1,-1,0,1), (3,-1,0,1), (-1,3,0,1)
    let verts = [
        (7usize, [18usize, 18, 19, 20]),
        (8usize, [21usize, 18, 19, 20]),
        (9usize, [18usize, 21, 19, 20]),
    ];
    for (v_const, pos_consts) in verts {
        for (col_idx, &p_const) in pos_consts.iter().enumerate() {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 3),
                    rel(cur, 16),
                    rel(cur, 7), // sig_id 0 (SV_Position)
                    rel(cur, 7), // row 0
                    rel(cur, col_consts[col_idx]),
                    rel(cur, p_const),
                    rel(cur, v_const),
                ],
            );
        }
        for (col_idx, &c_id) in color_ids.iter().enumerate() {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 3),
                    rel(cur, 16),
                    rel(cur, 8), // sig_id 1 (COLOR0)
                    rel(cur, 7), // row 0
                    rel(cur, col_consts[col_idx]),
                    rel(cur, c_id),
                    rel(cur, v_const),
                ],
            );
        }
    }

    // Void: emitIndices(169, 0, 0, 1, 2)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 4),
            rel(cur, 17),
            rel(cur, 7),
            rel(cur, 7),
            rel(cur, 8),
            rel(cur, 9),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Mesh, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Builds an SM 6.5 Pixel Shader DXIL container (`ps_6_5`) that reads `COLOR0` (location 1)
/// and writes it to `SV_Target0`.
fn build_sm65_ps_passthrough_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_md_blockinfo(&mut w);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 2: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 0]); // 5: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 1, 1, 3, 1]); // 6: loadInput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 3, 2]); // 7: storeOutput.f32
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 1: dx.op.loadInput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 2: dx.op.storeOutput.f32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 3: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 4: 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 5: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 6: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 7: 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 8: 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 9: f32 comp_type
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 10: SV_Target semantic kind
    w.end_subblock(4, mcb);

    write_vst_entries(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.loadInput.f32"),
            (2, "dx.op.storeOutput.f32"),
        ],
    );

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "ps"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 3]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 4]); // md 2: i32 5
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: {"ps", 6, 5}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);

    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 4
    w.write_unabbrev(4, METADATA_VALUE, &[5, 0]); // md 5: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[1, 5]); // md 6: i32 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 6]); // md 7: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // md 8: i32 2
    w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // md 9: i32 4
    w.write_unabbrev(4, METADATA_VALUE, &[1, 9]); // md 10: i32 9
    w.write_unabbrev(4, METADATA_VALUE, &[1, 10]); // md 11: i32 16
    write_str_rec(&mut w, 4, METADATA_STRING, "COLOR"); // md 12
    write_str_rec(&mut w, 4, METADATA_STRING, "SV_Target"); // md 13
    w.write_unabbrev(4, METADATA_NODE, &[7]); // md 14: !{0}
                                              // md 15: in sig elem 0: COLOR0 (start_row=1 matches MeshEXT COLOR0)
    w.write_unabbrev(4, METADATA_NODE, &[7, 13, 11, 7, 15, 9, 8, 10, 8, 7]);
    // md 16: out sig elem 0: SV_Target0 (start_row=0, sem_kind=16)
    w.write_unabbrev(4, METADATA_NODE, &[7, 14, 11, 12, 15, 7, 8, 10, 7, 7]);
    w.write_unabbrev(4, METADATA_NODE, &[16]); // md 17: inputs list
    w.write_unabbrev(4, METADATA_NODE, &[17]); // md 18: outputs list
    w.write_unabbrev(4, METADATA_NODE, &[18, 19, 0]); // md 19: sigs tuple
    w.write_unabbrev(4, METADATA_NODE, &[6, 5, 20, 0, 0]); // md 20: entry point
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[20]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 11: LOAD_INPUT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 12: STORE_OUTPUT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 13: 0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 14: col 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 15: col 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 16: col 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 17: col 3
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut cur = 18usize;
    let mut loaded = [0usize; 4];
    for (c, slot) in loaded.iter_mut().enumerate() {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 1),
                rel(cur, 11),
                rel(cur, 13), // sig_id 0 (COLOR0)
                rel(cur, 13), // row 0
                rel(cur, 14 + c),
                rel(cur, 13), // vertex_idx 0 (undef/unused)
            ],
        );
        *slot = cur;
        cur += 1;
    }
    for (c, &val_id) in loaded.iter().enumerate() {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 2),
                rel(cur, 12),
                rel(cur, 13), // sig_id 0 (SV_Target0)
                rel(cur, 13), // row 0
                rel(cur, 14 + c),
                rel(cur, val_id),
            ],
        );
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Test 5: DXIL SM 6.5 Amplification (`TaskEXT`) -> Mesh (`MeshEXT`) -> Fragment live draw
/// via `al-rhi` (`VK_EXT_mesh_shader`). Payload color travels through all 3 compiled DXIL stages.
#[test]
fn e2e_dxil_sm65_amplification_mesh_fragment_live_draw() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[e2e_dxil_as_ms_ps] skipped: no Vulkan device available");
        return;
    };
    if !vk_dev.supports_mesh_shader() {
        eprintln!("[e2e_dxil_as_ms_ps] skipped: VK_EXT_mesh_shader unsupported");
        return;
    }
    let info = vk_dev.adapter_info().clone();
    let wave_target = if info.capabilities.subgroup_size == 64 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    };
    let mut exec = D3d12VkExecutor::new(vk_dev).expect("D3d12VkExecutor::new");

    let expected_rgba: [u8; 4] = [51, 204, 102, 255];
    let payload_color = expected_rgba.map(|c| f32::from(c) / 255.0);

    let as_dxbc = build_sm65_amplification_dxbc(payload_color);
    let ms_dxbc = build_sm65_mesh_dxbc();
    let ps_dxbc = build_sm65_ps_passthrough_dxbc();

    let (as_kind, as_spv, _) = compile_shader_container_to_spirv(
        &as_dxbc,
        "e2e_sm65_as",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile DXIL AS");
    let (ms_kind, ms_spv, _) = compile_shader_container_to_spirv(
        &ms_dxbc,
        "e2e_sm65_ms",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile DXIL MS");
    let (ps_kind, ps_spv, _) = compile_shader_container_to_spirv(
        &ps_dxbc,
        "e2e_sm65_ps",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile DXIL PS");

    assert_eq!(as_kind, D3d12ShaderContainerKind::DxilContainer);
    assert_eq!(ms_kind, D3d12ShaderContainerKind::DxilContainer);
    assert_eq!(ps_kind, D3d12ShaderContainerKind::DxilContainer);

    let pso = default_graphics_pso(
        9500,
        Some(as_spv.spirv.words),
        Some(ms_spv.spirv.words),
        Some(ps_spv.spirv.words),
    );
    let rt_id = 9501u64;
    let rb_id = 9502u64;
    let resources = vec![
        D3d12ExecResourceSpec {
            id: rt_id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: rb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256 * 4,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
        D3d12ExecCommand::DispatchMesh {
            pso_id: 9500,
            bindings: Vec::new(),
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: 256,
            width: 4,
            height: 4,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(rb_id, 256 * 4)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute live DXIL AS->MS->PS DispatchMesh batch");
    let rb = &batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == rb_id)
        .unwrap()
        .1;

    for y in 0..4usize {
        for x in 0..4usize {
            let off = y * 256 + x * 4;
            let px = [rb[off], rb[off + 1], rb[off + 2], rb[off + 3]];
            assert_eq!(
                px, expected_rgba,
                "pixel ({x},{y}) expected payload color {expected_rgba:?}, got {px:?}"
            );
        }
    }

    eprintln!(
        "[e2e_dxil_as_ms_ps] device=`{}` 4x4 framebuffer all pixels={expected_rgba:?} PASS",
        info.device_name
    );
}

// Entry #277: Live Mesa Lavapipe E2E verification for Entry #271 & Entry #274.

fn point_clamp_sampler_binding() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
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
        max_lod: 4.0,
    }
}

fn default_fullscreen_vs_hlsl(uv_scale: f32) -> Vec<u8> {
    let hlsl = format!(
        r#"
        struct VsOut {{
            float4 pos : SV_Position;
            float2 uv : TEXCOORD0;
        }};
        VsOut main(uint vid : SV_VertexID) {{
            VsOut o;
            float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
            o.pos = float4(p, 0.0, 1.0);
            o.uv = float2((vid == 1u) ? {uv_scale} : 0.0, (vid == 2u) ? {uv_scale} : 0.0);
            return o;
        }}
        "#
    );
    compile_hlsl_to_dxbc(
        &hlsl,
        &HlslCompileOptions {
            source_name: "e2e_fullscreen_vs.hlsl",
            entry_point: "main",
            target: "vs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile fullscreen vs_5_0")
}

struct MdArena {
    next_id: u64,
}

impl MdArena {
    fn new() -> Self {
        Self { next_id: 1 }
    }

    fn str(&mut self, w: &mut BitcodeWriter, s: &str) -> u64 {
        write_str_rec(w, 4, METADATA_STRING, s);
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn value(&mut self, w: &mut BitcodeWriter, ty: u64, val_id: u64) -> u64 {
        w.write_unabbrev(4, METADATA_VALUE, &[ty, val_id]);
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn node(&mut self, w: &mut BitcodeWriter, items: &[u64]) -> u64 {
        w.write_unabbrev(4, METADATA_NODE, items);
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn named(&mut self, w: &mut BitcodeWriter, name: &str, items: &[u64]) {
        write_str_rec(w, 4, METADATA_NAME, name);
        let zero_based: Vec<u64> = items.iter().map(|&id| id - 1).collect();
        w.write_unabbrev(4, METADATA_NAMED_NODE, &zero_based);
    }
}

struct FnEmitter {
    cur: usize,
}

impl FnEmitter {
    fn new(start_val_id: usize) -> Self {
        Self { cur: start_val_id }
    }

    fn rel(&self, target: usize) -> u64 {
        (self.cur - target) as u64
    }

    fn call_ret(&mut self, w: &mut BitcodeWriter, fn_id: usize, args: &[usize]) -> usize {
        let mut ops = Vec::with_capacity(3 + args.len());
        ops.push(0);
        ops.push(0);
        ops.push(self.rel(fn_id));
        for &a in args {
            ops.push(self.rel(a));
        }
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
        let rid = self.cur;
        self.cur += 1;
        rid
    }

    fn call_void(&self, w: &mut BitcodeWriter, fn_id: usize, args: &[usize]) {
        let mut ops = Vec::with_capacity(3 + args.len());
        ops.push(0);
        ops.push(0);
        ops.push(self.rel(fn_id));
        for &a in args {
            ops.push(self.rel(a));
        }
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    }

    fn extractval(&mut self, w: &mut BitcodeWriter, agg: usize, idx: u64) -> usize {
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[self.rel(agg), idx]);
        let rid = self.cur;
        self.cur += 1;
        rid
    }

    fn binop(&mut self, w: &mut BitcodeWriter, lhs: usize, rhs: usize, op: u64) -> usize {
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[self.rel(lhs), self.rel(rhs), op]);
        let rid = self.cur;
        self.cur += 1;
        rid
    }

    fn cast(&mut self, w: &mut BitcodeWriter, val: usize, dst_ty: u64, cast_op: u64) -> usize {
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[self.rel(val), dst_ty, cast_op]);
        let rid = self.cur;
        self.cur += 1;
        rid
    }

    fn icmp(&mut self, w: &mut BitcodeWriter, lhs: usize, rhs: usize, pred: u64) -> usize {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CMP2,
            &[self.rel(lhs), self.rel(rhs), pred],
        );
        let rid = self.cur;
        self.cur += 1;
        rid
    }
}

/// Builds a DXIL SM 6.0 Pixel Shader (`ps_6_0`) that tests:
/// - `TextureGather` (73) with a **dynamic** offset read from CBV `b0`
/// - `CalculateLOD` (81) clamped, unclamped, and dynamic-flag from CBV `b0`
/// - `GetDimensions` (72) on mip 0 and mip 1 of `Texture2D<float4> t0`
///
/// Outputs to 4 `R32G32B32A32_FLOAT` MRT targets:
/// - `SV_Target0`: `t0.Gather(s0, uv, int2(cb_ox, cb_oy))`
/// - `SV_Target1`: `(lod_clamped, lod_unclamped, lod_dyn, 1.0)`
/// - `SV_Target2`: `GetDimensions(t0, 0)` as `(w0, h0, levels, 1.0)`
/// - `SV_Target3`: `GetDimensions(t0, 1)` as `(w1, h1, levels, 1.0)`
fn build_sm60_gather_lod_dims_ps_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_md_blockinfo(&mut w);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[19]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 4: f32
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4, 4, 4, 4, 1]); // 6
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Dimensions");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 7
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.CBufRet.i32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 9: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[9, 0]); // 10: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 3, 1, 1, 2]); // 11: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 1, 5, 1]); // 12: cbufferLoadLegacy.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 1, 1, 3, 1]); // 13: loadInput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 3, 4]); // 14: storeOutput.f32
                                                                     // 15: textureGather.f32(op, tex, smp, c0, c1, c2, c3, o0, o1, ch)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 1, 5, 5, 4, 4, 4, 4, 1, 1, 1]);
    // 16: calculateLOD(op, tex, smp, c0, c1, c2, clamped)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 5, 5, 4, 4, 4, 2]);
    // 17: getDimensions(op, handle, mip)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 1, 5, 1]);
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[16]); // 18: unused
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 2: cbufferLoadLegacy.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 3: loadInput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 4: storeOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 5: textureGather.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 6: calculateLOD
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 7: getDimensions

    // Module constants: val_id 8..16
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 8: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 9: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 10: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 11: 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 12: 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 13: 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 14: f32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 15: SV_Target / cb size
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(10)]); // 16: interp mode/dummy
    w.end_subblock(4, mcb);

    write_vst_entries(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandle"),
            (2, "dx.op.cbufferLoadLegacy.i32"),
            (3, "dx.op.loadInput.f32"),
            (4, "dx.op.storeOutput.f32"),
            (5, "dx.op.textureGather.f32"),
            (6, "dx.op.calculateLOD"),
            (7, "dx.op.getDimensions"),
        ],
    );

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = MdArena::new();
    let s_ps = md.str(&mut w, "ps");
    let v_6 = md.value(&mut w, 1, 8);
    let v_0 = md.value(&mut w, 1, 9);
    let v_1 = md.value(&mut w, 1, 10);
    let v_2 = md.value(&mut w, 1, 11);
    let v_3 = md.value(&mut w, 1, 12);
    let v_4 = md.value(&mut w, 1, 13);
    let v_9 = md.value(&mut w, 1, 14);
    let v_16 = md.value(&mut w, 1, 15);
    let sm = md.node(&mut w, &[s_ps, v_6, v_0]);
    md.named(&mut w, "dx.shaderModel", &[sm]);

    // dx.resources: t0 = Texture2D<float4>, b0 = CBV(16), s0 = Sampler
    let s_t0 = md.str(&mut w, "tex");
    let s_b0 = md.str(&mut w, "cb");
    let s_s0 = md.str(&mut w, "smp");
    let tags_f32 = md.node(&mut w, &[v_0, v_9]);
    let srv0 = md.node(&mut w, &[v_0, 0, s_t0, v_0, v_0, v_1, v_2, v_0, tags_f32]);
    let cbv0 = md.node(&mut w, &[v_0, 0, s_b0, v_0, v_0, v_1, v_16, 0]);
    let smp0 = md.node(&mut w, &[v_0, 0, s_s0, v_0, v_0, v_1, v_0, 0]);
    let srvs = md.node(&mut w, &[srv0]);
    let cbvs = md.node(&mut w, &[cbv0]);
    let smps = md.node(&mut w, &[smp0]);
    let res = md.node(&mut w, &[srvs, 0, cbvs, smps]);
    md.named(&mut w, "dx.resources", &[res]);

    // Signatures: in[0] = TEXCOORD0, out[0..3] = SV_Target0..3
    let s_tc = md.str(&mut w, "TEXCOORD");
    let s_tgt = md.str(&mut w, "SV_Target");
    let idx0 = md.node(&mut w, &[v_0]);
    let idx1 = md.node(&mut w, &[v_1]);
    let idx2 = md.node(&mut w, &[v_2]);
    let idx3 = md.node(&mut w, &[v_3]);
    let in0 = md.node(
        &mut w,
        &[v_0, s_tc, v_9, v_0, idx0, v_2, v_1, v_2, v_1, v_0],
    );
    let out0 = md.node(
        &mut w,
        &[v_0, s_tgt, v_9, v_16, idx0, v_0, v_1, v_4, v_0, v_0],
    );
    let out1 = md.node(
        &mut w,
        &[v_1, s_tgt, v_9, v_16, idx1, v_0, v_1, v_4, v_1, v_0],
    );
    let out2 = md.node(
        &mut w,
        &[v_2, s_tgt, v_9, v_16, idx2, v_0, v_1, v_4, v_2, v_0],
    );
    let out3 = md.node(
        &mut w,
        &[v_3, s_tgt, v_9, v_16, idx3, v_0, v_1, v_4, v_3, v_0],
    );
    let ins = md.node(&mut w, &[in0]);
    let outs = md.node(&mut w, &[out0, out1, out2, out3]);
    let sigs = md.node(&mut w, &[ins, outs, 0]);
    let s_main = md.str(&mut w, "main");
    let fn_main = md.value(&mut w, 10, 0);
    let ep = md.node(&mut w, &[fn_main, s_main, sigs, 0, 0]);
    md.named(&mut w, "dx.entryPoints", &[ep]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32 (17..23)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 17: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(59)]); // 18: CBUFFER_LOAD_LEGACY
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 19: LOAD_INPUT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 20: STORE_OUTPUT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(73)]); // 21: TEXTURE_GATHER
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(81)]); // 22: CALCULATE_LOD
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(72)]); // 23: GET_DIMENSIONS
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8 (24..30)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 24: SRV / col 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 25: col 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 26: CBV / col 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 27: Sampler / col 3
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i1 (28..29)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 28: false
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 29: true
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // f32 (30..32)
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]); // 30: 0.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.25f32.to_bits())]); // 31: 0.25
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 32: 1.0
    w.end_subblock(4, fcb);

    let mut e = FnEmitter::new(33);
    // Handles: t0 (SRV=0), b0 (CBV=2), s0 (Sampler=3)
    let h_t0 = e.call_ret(&mut w, 1, &[17, 24, 9, 9, 28]);
    let h_b0 = e.call_ret(&mut w, 1, &[17, 26, 9, 9, 28]);
    let h_s0 = e.call_ret(&mut w, 1, &[17, 27, 9, 9, 28]);

    // CBV row 0: {dyn_ox, dyn_oy, dyn_clamped_int, unused}
    let cb0 = e.call_ret(&mut w, 2, &[18, h_b0, 9]);
    let dyn_ox = e.extractval(&mut w, cb0, 0);
    let dyn_oy = e.extractval(&mut w, cb0, 1);
    let dyn_flag_i = e.extractval(&mut w, cb0, 2);
    let dyn_flag = e.icmp(&mut w, dyn_flag_i, 9, 33); // != 0

    // Interpolated UV (from vs_5_0)
    let uv_u = e.call_ret(&mut w, 3, &[19, 9, 9, 24, 9]);
    let uv_v = e.call_ret(&mut w, 3, &[19, 9, 9, 25, 9]);

    // TextureGather(t0, s0, (0.25, 0.25), dynamic_offset=(dyn_ox, dyn_oy), channel=0)
    let g_res = e.call_ret(
        &mut w,
        5,
        &[21, h_t0, h_s0, 31, 31, 30, 30, dyn_ox, dyn_oy, 9],
    );
    let gx = e.extractval(&mut w, g_res, 0);
    let gy = e.extractval(&mut w, g_res, 1);
    let gz = e.extractval(&mut w, g_res, 2);
    let gw = e.extractval(&mut w, g_res, 3);

    // CalculateLOD(t0, s0, uv, clamped=true/false/dyn_flag)
    let lod_c = e.call_ret(&mut w, 6, &[22, h_t0, h_s0, uv_u, uv_v, 30, 29]);
    let lod_u = e.call_ret(&mut w, 6, &[22, h_t0, h_s0, uv_u, uv_v, 30, 28]);
    let lod_d = e.call_ret(&mut w, 6, &[22, h_t0, h_s0, uv_u, uv_v, 30, dyn_flag]);

    // GetDimensions(t0, mip=0) & GetDimensions(t0, mip=1)
    let d0 = e.call_ret(&mut w, 7, &[23, h_t0, 9]);
    let d1 = e.call_ret(&mut w, 7, &[23, h_t0, 10]);
    // LLVM 3.7 bitcode CAST_UITOFP = 5
    let w0_i = e.extractval(&mut w, d0, 0);
    let h0_i = e.extractval(&mut w, d0, 1);
    let lv0_i = e.extractval(&mut w, d0, 3);
    let w1_i = e.extractval(&mut w, d1, 0);
    let h1_i = e.extractval(&mut w, d1, 1);
    let lv1_i = e.extractval(&mut w, d1, 3);
    let w0_f = e.cast(&mut w, w0_i, 4, 5);
    let h0_f = e.cast(&mut w, h0_i, 4, 5);
    let lv0_f = e.cast(&mut w, lv0_i, 4, 5);
    let w1_f = e.cast(&mut w, w1_i, 4, 5);
    let h1_f = e.cast(&mut w, h1_i, 4, 5);
    let lv1_f = e.cast(&mut w, lv1_i, 4, 5);

    // SV_Target0 = gather quad
    for (col_c, val) in [(24, gx), (25, gy), (26, gz), (27, gw)] {
        e.call_void(&mut w, 4, &[20, 9, 9, col_c, val]);
    }
    // SV_Target1 = (lod_clamped, lod_unclamped, lod_dyn, 1.0)
    for (col_c, val) in [(24, lod_c), (25, lod_u), (26, lod_d), (27, 32)] {
        e.call_void(&mut w, 4, &[20, 10, 9, col_c, val]);
    }
    // SV_Target2 = (w0, h0, levels, 1.0)
    for (col_c, val) in [(24, w0_f), (25, h0_f), (26, lv0_f), (27, 32)] {
        e.call_void(&mut w, 4, &[20, 11, 9, col_c, val]);
    }
    // SV_Target3 = (w1, h1, levels, 1.0)
    for (col_c, val) in [(24, w1_f), (25, h1_f), (26, lv1_f), (27, 32)] {
        e.call_void(&mut w, 4, &[20, 12, 9, col_c, val]);
    }

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 0, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Entry #277 Test 1: Live Lavapipe execution of DXIL SM 6.0 `TextureGather` (dynamic offset
/// from CBV requiring `ImageGatherExtended`), `CalculateLOD` (clamped/unclamped/dynamic), and
/// `GetDimensions` on a 4x4 3-mip `R32G32B32A32_FLOAT` texture.
#[test]
fn e2e_dxil_sm60_gather_dyn_offset_calc_lod_getdimensions() {
    let Some((mut exec, info, wave_target)) = open_vulkan_executor("e2e_dxil_gather_lod") else {
        return;
    };

    let vs_dxbc = default_fullscreen_vs_hlsl(1.0); // du/dx = 0.125 -> 0.5 texels/px -> log2 = -1.0
    let ps_dxbc = build_sm60_gather_lod_dims_ps_dxbc();

    let (_, vs_spv, _) = compile_shader_container_to_spirv(
        &vs_dxbc,
        "e2e_277_t1_vs",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile fullscreen vs");
    let (ps_kind, ps_spv, _) = compile_shader_container_to_spirv(
        &ps_dxbc,
        "e2e_277_t1_ps",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile SM 6.0 gather/lod/dims DXIL ps");
    assert_eq!(ps_kind, D3d12ShaderContainerKind::DxilContainer);

    // Confirm ImageGatherExtended (capability 25) is emitted for the dynamic gather offset.
    let mut has_gather_ext = false;
    let mut i = 5usize;
    while i < ps_spv.spirv.words.len() {
        let word = ps_spv.spirv.words[i];
        let op = (word & 0xFFFF) as u16;
        let len = (word >> 16) as usize;
        if op == 17 && len >= 2 && ps_spv.spirv.words[i + 1] == 25 {
            has_gather_ext = true;
        }
        i += len.max(1);
    }
    assert!(
        has_gather_ext,
        "expected OpCapability ImageGatherExtended (25) for dynamic TextureGather offset"
    );

    // 4x4 mip 0 with exact integer-valued red channel: 10 + x + y * 10
    let mip0_px = |x: u32, y: u32| -> [f32; 4] { [(10 + x + y * 10) as f32, 0.0, 0.0, 1.0] };
    let mut up0 = vec![0u8; 256 * 4];
    for y in 0..4u32 {
        for x in 0..4u32 {
            let base = (y as usize) * 256 + (x as usize) * 16;
            for (c, v) in mip0_px(x, y).into_iter().enumerate() {
                up0[base + c * 4..base + c * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }

    // CBV: dynamic offset = (1, 1), dynamic clamped flag = 0 (unclamped)
    let mut cb_bytes = vec![0u8; 256];
    cb_bytes[0..4].copy_from_slice(&1i32.to_le_bytes());
    cb_bytes[4..8].copy_from_slice(&1i32.to_le_bytes());
    cb_bytes[8..12].copy_from_slice(&0i32.to_le_bytes());

    let mut pso = default_graphics_pso(9600, None, None, Some(ps_spv.spirv.words));
    pso.vs_spirv = vs_spv.spirv.words;
    pso.bindings = to_exec_bindings(&ps_spv.bindings);
    pso.num_rts = 4;
    pso.rtv_formats = [
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        0,
        0,
        0,
        0,
    ];

    let mut resources = vec![
        D3d12ExecResourceSpec {
            id: 9601,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: up0.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9602,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9603,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 3,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
    ];
    for r in 0..4u64 {
        resources.push(D3d12ExecResourceSpec {
            id: 9610 + r,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: 9620 + r,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256 * 4,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        });
    }

    let bound: Vec<D3d12ExecBoundSlot> = ps_spv
        .bindings
        .iter()
        .map(|b| {
            let payload = match b.kind {
                DxbcBindingKind::TextureSrv => D3d12ExecResolvedBinding::texture_srv_2d(9603, 0, 3),
                DxbcBindingKind::Sampler => point_clamp_sampler_binding(),
                DxbcBindingKind::ConstantBuffer => D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: 9602,
                    offset: 0,
                    size: 256,
                },
                other => panic!("unexpected binding kind {other:?}"),
            };
            D3d12ExecBoundSlot {
                spirv_binding: b.spirv_binding,
                kind: binding_kind_code(b.kind),
                stages: 0x10,
                payload,
            }
        })
        .collect();

    let mut cmds = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 9603,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 9601,
            src_offset: 0,
            row_pitch: 256,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: (0..4)
                .map(|r| D3d12ExecRenderTarget::mip(9610 + r, 0))
                .collect(),
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 9600,
            bindings: bound,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];
    for r in 0..4u64 {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 9620 + r,
            dst_offset: 0,
            row_pitch: 256,
            width: 4,
            height: 4,
            src_tex_id: 9610 + r,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let rb_reqs: Vec<(u64, usize)> = (0..4).map(|r| (9620 + r, 256 * 4)).collect();
    let batch = exec
        .execute_batch(
            &resources,
            &[(9601, up0.as_slice()), (9602, cb_bytes.as_slice())],
            &rb_reqs,
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute SM 6.0 gather/lod/dims batch");

    let px0 = |id: u64| -> [f32; 4] {
        let buf = &batch
            .readback_buffers
            .iter()
            .find(|(bid, _)| *bid == id)
            .unwrap()
            .1;
        // Read center pixel (1,1)
        let off = 256 + 16;
        [
            read_f32_le(buf, off),
            read_f32_le(buf, off + 4),
            read_f32_le(buf, off + 8),
            read_f32_le(buf, off + 12),
        ]
    };

    let gather = px0(9620);
    let lod = px0(9621);
    let dim0 = px0(9622);
    let dim1 = px0(9623);

    // uv=(0.25, 0.25) + dyn_off=(1, 1) -> quad around (1.5, 1.5): (1,2),(2,2),(2,1),(1,1)
    let exp_gather = [
        mip0_px(1, 2)[0],
        mip0_px(2, 2)[0],
        mip0_px(2, 1)[0],
        mip0_px(1, 1)[0],
    ];
    assert_eq!(gather, exp_gather, "TextureGather dynamic offset (1,1)");
    assert_eq!(
        lod,
        [0.0, -1.0, -1.0, 1.0],
        "CalculateLOD (clamped=0, unclamped=-1, dyn=unclamped=-1)"
    );
    assert_eq!(dim0, [4.0, 4.0, 3.0, 1.0], "GetDimensions mip 0");
    assert_eq!(dim1, [2.0, 2.0, 3.0, 1.0], "GetDimensions mip 1");

    eprintln!(
        "[e2e_dxil_gather_lod] device=`{}` gather={gather:?} lod={lod:?} dim0={dim0:?} dim1={dim1:?} PASS",
        info.device_name
    );
}

/// Builds a DXIL SM 6.0 Pixel Shader (`ps_6_0`) calling:
/// - `RenderTargetGetSampleCount` (77) -> `OpSpecConstant SpecId 0`
/// - `RenderTargetGetSamplePosition` (76) with dynamic `sample_idx` from CBV `b0`
/// - `Texture2DMSGetSamplePosition` (75) on 4x MSAA `t0` with dynamic `sample_idx` from CBV `b0`
///
/// Outputs to 2 `R32G32B32A32_FLOAT` MRT targets:
/// - `SV_Target0`: `(rt_pos.x, rt_pos.y, float(rt_sample_count), 1.0)`
/// - `SV_Target1`: `(ms_pos.x, ms_pos.y, float(ms_sample_count), 1.0)`
fn build_sm60_msaa_sample_pos_ps_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_md_blockinfo(&mut w);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[18]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 4: f32
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.SamplePos");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4, 4]); // 6
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Dimensions");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 7
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.CBufRet.i32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 9: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[9, 0]); // 10: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 3, 1, 1, 2]); // 11: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 1, 5, 1]); // 12: cbufferLoadLegacy.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1]); // 13: renderTargetGetSampleCount
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 1, 1]); // 14: renderTargetGetSamplePosition
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 1, 5, 1]); // 15: texture2DMSGetSamplePosition
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 1, 5, 1]); // 16: getDimensions
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 3, 4]); // 17: storeOutput.f32
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 2: cbufferLoadLegacy.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 3: renderTargetGetSampleCount
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 4: renderTargetGetSamplePosition
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 5: texture2DMSGetSamplePosition
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 6: getDimensions
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 7: storeOutput.f32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32 (8..15)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 8: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 9: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 10: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 11: 3 (Texture2DMS)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 12: 4 (samples / cols)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 13: f32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 14: SV_Target / cb size
    w.end_subblock(4, mcb);

    write_vst_entries(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandle"),
            (2, "dx.op.cbufferLoadLegacy.i32"),
            (3, "dx.op.renderTargetGetSampleCount"),
            (4, "dx.op.renderTargetGetSamplePosition"),
            (5, "dx.op.texture2DMSGetSamplePosition"),
            (6, "dx.op.getDimensions"),
            (7, "dx.op.storeOutput.f32"),
        ],
    );

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = MdArena::new();
    let s_ps = md.str(&mut w, "ps");
    let v_6 = md.value(&mut w, 1, 8);
    let v_0 = md.value(&mut w, 1, 9);
    let v_1 = md.value(&mut w, 1, 10);
    let v_3 = md.value(&mut w, 1, 11);
    let v_4 = md.value(&mut w, 1, 12);
    let v_9 = md.value(&mut w, 1, 13);
    let v_16 = md.value(&mut w, 1, 14);
    let sm = md.node(&mut w, &[s_ps, v_6, v_0]);
    md.named(&mut w, "dx.shaderModel", &[sm]);

    // t0 = Texture2DMS (shape=3, samples=4), b0 = CBV(16)
    let s_ms = md.str(&mut w, "msTex");
    let s_cb = md.str(&mut w, "cb");
    let tags_f32 = md.node(&mut w, &[v_0, v_9]);
    let srv0 = md.node(&mut w, &[v_0, 0, s_ms, v_0, v_0, v_1, v_3, v_4, tags_f32]);
    let cbv0 = md.node(&mut w, &[v_0, 0, s_cb, v_0, v_0, v_1, v_16, 0]);
    let srvs = md.node(&mut w, &[srv0]);
    let cbvs = md.node(&mut w, &[cbv0]);
    let res = md.node(&mut w, &[srvs, 0, cbvs, 0]);
    md.named(&mut w, "dx.resources", &[res]);

    let s_tgt = md.str(&mut w, "SV_Target");
    let idx0 = md.node(&mut w, &[v_0]);
    let idx1 = md.node(&mut w, &[v_1]);
    let out0 = md.node(
        &mut w,
        &[v_0, s_tgt, v_9, v_16, idx0, v_0, v_1, v_4, v_0, v_0],
    );
    let out1 = md.node(
        &mut w,
        &[v_1, s_tgt, v_9, v_16, idx1, v_0, v_1, v_4, v_1, v_0],
    );
    let outs = md.node(&mut w, &[out0, out1]);
    let sigs = md.node(&mut w, &[0, outs, 0]);
    let s_main = md.str(&mut w, "main");
    let fn_main = md.value(&mut w, 10, 0);
    let ep = md.node(&mut w, &[fn_main, s_main, sigs, 0, 0]);
    md.named(&mut w, "dx.entryPoints", &[ep]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32 (15..21)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 15: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(59)]); // 16: CBUFFER_LOAD_LEGACY
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(77)]); // 17: RT_GET_SAMPLE_COUNT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(76)]); // 18: RT_GET_SAMPLE_POS
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(75)]); // 19: TEX2DMS_GET_SAMPLE_POS
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(72)]); // 20: GET_DIMENSIONS
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 21: STORE_OUTPUT
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8 (22..25)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 22: SRV / col 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 23: col 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 24: CBV / col 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 25: col 3
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i1 (26)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 26: false
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // f32 (27)
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 27: 1.0
    w.end_subblock(4, fcb);

    let mut e = FnEmitter::new(28);
    let h_ms = e.call_ret(&mut w, 1, &[15, 22, 9, 9, 26]);
    let h_cb = e.call_ret(&mut w, 1, &[15, 24, 9, 9, 26]);
    let cb0 = e.call_ret(&mut w, 2, &[16, h_cb, 9]);
    let sidx = e.extractval(&mut w, cb0, 0);

    let rt_sc = e.call_ret(&mut w, 3, &[17]);
    let rt_sc_f = e.cast(&mut w, rt_sc, 4, 5);
    let rt_pos = e.call_ret(&mut w, 4, &[18, sidx]);
    let rt_px = e.extractval(&mut w, rt_pos, 0);
    let rt_py = e.extractval(&mut w, rt_pos, 1);

    let ms_pos = e.call_ret(&mut w, 5, &[19, h_ms, sidx]);
    let ms_px = e.extractval(&mut w, ms_pos, 0);
    let ms_py = e.extractval(&mut w, ms_pos, 1);
    let ms_dim = e.call_ret(&mut w, 6, &[20, h_ms, 9]);
    let ms_sc = e.extractval(&mut w, ms_dim, 3);
    let ms_sc_f = e.cast(&mut w, ms_sc, 4, 5);

    for (col_c, val) in [(22, rt_px), (23, rt_py), (24, rt_sc_f), (25, 27)] {
        e.call_void(&mut w, 7, &[21, 9, 9, col_c, val]);
    }
    for (col_c, val) in [(22, ms_px), (23, ms_py), (24, ms_sc_f), (25, 27)] {
        e.call_void(&mut w, 7, &[21, 10, 9, col_c, val]);
    }

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 0, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Entry #277 Test 2: Live Lavapipe 1x and 4x MSAA PSO execution of DXIL SM 6.0
/// `RenderTargetGetSampleCount` (`SpecId 0`), `RenderTargetGetSamplePosition`, and
/// `Texture2DMSGetSamplePosition` (+ `GetDimensions` sample count on `Texture2DMS`).
#[test]
fn e2e_dxil_sm60_msaa_sample_count_and_sample_positions() {
    let Some((mut exec, info, wave_target)) = open_vulkan_executor("e2e_dxil_msaa_sp") else {
        return;
    };

    let vs_dxbc = default_fullscreen_vs_hlsl(1.0);
    let ps_dxbc = build_sm60_msaa_sample_pos_ps_dxbc();
    let (_, vs_spv, _) = compile_shader_container_to_spirv(
        &vs_dxbc,
        "e2e_277_t2_vs",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile fullscreen vs");
    let (ps_kind, ps_spv, _) = compile_shader_container_to_spirv(
        &ps_dxbc,
        "e2e_277_t2_ps",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile SM 6.0 MSAA sample pos DXIL ps");
    assert_eq!(ps_kind, D3d12ShaderContainerKind::DxilContainer);

    let make_msaa_pso = |id: u64, samples: u32| -> D3d12ExecGraphicsPsoSpec {
        let mut p = default_graphics_pso(id, None, None, Some(ps_spv.spirv.words.clone()));
        p.vs_spirv = vs_spv.spirv.words.clone();
        p.bindings = to_exec_bindings(&ps_spv.bindings);
        p.sample_count = samples;
        p.num_rts = 2;
        p.rtv_formats = [
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        p
    };
    let psos = vec![make_msaa_pso(9650, 1), make_msaa_pso(9651, 4)];

    // Expected D3D12 standard 4x sample positions.
    let d3d12_4x: [[f32; 2]; 4] = [
        [-0.125, -0.375],
        [0.375, -0.125],
        [-0.375, 0.125],
        [0.125, 0.375],
    ];

    // Run 1x (sample 0) + 4x (samples 0, 1, 2, 3) cleanly via independent batches sharing the PSOs.
    let run_case = |exec: &mut D3d12VkExecutor,
                    sample_count: u32,
                    sample_idx: u32|
     -> ([f32; 4], [f32; 4]) {
        let pso_id = if sample_count == 1 { 9650 } else { 9651 };
        let mut cb = vec![0u8; 256];
        cb[0..4].copy_from_slice(&sample_idx.to_le_bytes());

        let mut resources = vec![
            D3d12ExecResourceSpec {
                id: 9660,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            // 4x MSAA SRV texture queried by Texture2DMSGetSamplePosition & GetDimensions
            D3d12ExecResourceSpec {
                id: 9661,
                kind: D3d12ExecResourceKind::Texture2DMsaa {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    sample_count: 4,
                    dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
        ];
        let rt0_id = if sample_count == 1 { 9670 } else { 9672 };
        let rt1_id = if sample_count == 1 { 9671 } else { 9673 };
        let rt_kind = |sc: u32| {
            if sc == 1 {
                D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    is_depth: false,
                    is_rtv: true,
                }
            } else {
                D3d12ExecResourceKind::Texture2DMsaa {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    sample_count: 4,
                    dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    is_depth: false,
                    is_rtv: true,
                }
            }
        };
        resources.push(D3d12ExecResourceSpec {
            id: rt0_id,
            kind: rt_kind(sample_count),
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: rt1_id,
            kind: rt_kind(sample_count),
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: 9674,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: 9675,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: 9680,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256 * 4,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: 9681,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256 * 4,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        });

        let bound: Vec<D3d12ExecBoundSlot> = ps_spv
            .bindings
            .iter()
            .map(|b| {
                let payload = match b.kind {
                    DxbcBindingKind::TextureSrv => D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: 9661,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: 0,
                        view_dimension: 6, // Texture2DMS
                        shader_4_component_mapping: 0x1688,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                    DxbcBindingKind::ConstantBuffer => D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: 9660,
                        offset: 0,
                        size: 256,
                    },
                    other => panic!("unexpected binding kind {other:?}"),
                };
                D3d12ExecBoundSlot {
                    spirv_binding: b.spirv_binding,
                    kind: binding_kind_code(b.kind),
                    stages: 0x10,
                    payload,
                }
            })
            .collect();

        let mut cmds = vec![
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![
                    D3d12ExecRenderTarget::mip(rt0_id, 0),
                    D3d12ExecRenderTarget::mip(rt1_id, 0),
                ],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: bound,
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ];
        let (src0, src1) = if sample_count == 1 {
            (rt0_id, rt1_id)
        } else {
            cmds.push(D3d12ExecCommand::ResolveSubresource {
                dst_id: 9674,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [0, 0],
                src_id: rt0_id,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [0, 0],
                extent: [4, 4],
            });
            cmds.push(D3d12ExecCommand::ResolveSubresource {
                dst_id: 9675,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [0, 0],
                src_id: rt1_id,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [0, 0],
                extent: [4, 4],
            });
            (9674, 9675)
        };
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 9680,
            dst_offset: 0,
            row_pitch: 256,
            width: 4,
            height: 4,
            src_tex_id: src0,
            src_mip: 0,
            src_array_slice: 0,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 9681,
            dst_offset: 0,
            row_pitch: 256,
            width: 4,
            height: 4,
            src_tex_id: src1,
            src_mip: 0,
            src_array_slice: 0,
        });

        let batch = exec
            .execute_batch(
                &resources,
                &[(9660, cb.as_slice())],
                &[(9680, 256 * 4), (9681, 256 * 4)],
                &psos,
                &[],
                &cmds,
                None,
            )
            .expect("execute MSAA sample position batch");
        let read_px = |id: u64| {
            let b = &batch
                .readback_buffers
                .iter()
                .find(|(bid, _)| *bid == id)
                .unwrap()
                .1;
            [
                read_f32_le(b, 0),
                read_f32_le(b, 4),
                read_f32_le(b, 8),
                read_f32_le(b, 12),
            ]
        };
        (read_px(9680), read_px(9681))
    };

    let (rt1x, ms1x) = run_case(&mut exec, 1, 0);
    assert_eq!(rt1x, [0.0, 0.0, 1.0, 1.0], "1x RT sample count & pos");
    assert_eq!(
        ms1x,
        [d3d12_4x[0][0], d3d12_4x[0][1], 4.0, 1.0],
        "4x Texture2DMS sample 0 via 1x pass"
    );

    let mut seen_4x = Vec::new();
    for sidx in 0..4u32 {
        let (rt4, ms4) = run_case(&mut exec, 4, sidx);
        let [ex, ey] = d3d12_4x[sidx as usize];
        assert_eq!(rt4, [ex, ey, 4.0, 1.0], "4x RT sample {sidx}");
        assert_eq!(ms4, [ex, ey, 4.0, 1.0], "4x Texture2DMS sample {sidx}");
        seen_4x.push((ex, ey));
    }

    eprintln!(
        "[e2e_dxil_msaa_sp] device=`{}` 1x={rt1x:?} 4x_offsets={seen_4x:?} PASS",
        info.device_name
    );
}

/// Builds a DXIL SM 6.0 Compute Shader (`cs_6_0`, `[numthreads(64, 1, 1)]`) verifying:
/// - `AtomicCompareExchange` (79) on `RWByteAddressBuffer u0` (byte offset 0)
/// - `AtomicBinOp` (78) for ALL ops (0=Add, 1=And, 2=Or, 3=Xor, 4=IMin, 5=IMax, 6=UMin, 7=UMax) on `u0`
/// - `AtomicBinOp(Add)` & `AtomicCompareExchange` on typed `RWTexture2D<uint> u1`
fn build_sm60_atomic_cas_binops_cs_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_md_blockinfo(&mut w);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 4
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[5, 0]); // 6: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 3, 1, 1, 2]); // 7: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 8: threadId.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 4, 1, 1, 1, 1, 1, 1]); // 9: atomicBinOp.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 4, 1, 1, 1, 1, 1]); // 10: atomicCompareExchange.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 3]); // 11: rawBufferStore.i32
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 2: threadId.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 3: atomicBinOp.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 4: atomicCompareExchange.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 5: rawBufferStore.i32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32 (6..12)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 6: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 7: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 8: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 9: 2 (Tex2D)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 10: u32 elem
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]); // 11: RawBuffer
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(64)]); // 12: 64
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 13: kDxilNumThreadsTag
    w.end_subblock(4, mcb);

    write_vst_entries(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandle"),
            (2, "dx.op.threadId.i32"),
            (3, "dx.op.atomicBinOp.i32"),
            (4, "dx.op.atomicCompareExchange.i32"),
            (5, "dx.op.rawBufferStore.i32"),
        ],
    );

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = MdArena::new();
    let s_cs = md.str(&mut w, "cs");
    let v_6 = md.value(&mut w, 1, 6);
    let v_0 = md.value(&mut w, 1, 7);
    let v_1 = md.value(&mut w, 1, 8);
    let v_2 = md.value(&mut w, 1, 9);
    let v_5 = md.value(&mut w, 1, 10);
    let v_11 = md.value(&mut w, 1, 11);
    let v_64 = md.value(&mut w, 1, 12);
    let v_4 = md.value(&mut w, 1, 13);
    let sm = md.node(&mut w, &[s_cs, v_6, v_0]);
    md.named(&mut w, "dx.shaderModel", &[sm]);

    // u0 = RWByteAddressBuffer (shape=11, elem=5 u32), u1 = RWTexture2D<uint> (shape=2, elem=5 u32)
    let s_u0 = md.str(&mut w, "bufUav");
    let s_u1 = md.str(&mut w, "imgUav");
    let tags_u32 = md.node(&mut w, &[v_0, v_5]);
    let uav0 = md.node(
        &mut w,
        &[v_0, 0, s_u0, v_0, v_0, v_1, v_11, v_0, v_0, v_0, tags_u32],
    );
    let uav1 = md.node(
        &mut w,
        &[v_1, 0, s_u1, v_0, v_1, v_1, v_2, v_0, v_0, v_0, tags_u32],
    );
    let uavs = md.node(&mut w, &[uav0, uav1]);
    let res = md.node(&mut w, &[0, uavs, 0, 0]);
    md.named(&mut w, "dx.resources", &[res]);

    let s_main = md.str(&mut w, "main");
    let fn_main = md.value(&mut w, 6, 0);
    let tg = md.node(&mut w, &[v_64, v_1, v_1]);
    let props = md.node(&mut w, &[v_4, tg]);
    let ep = md.node(&mut w, &[fn_main, s_main, 0, 0, props]);
    md.named(&mut w, "dx.entryPoints", &[ep]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32 (14..32)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 14: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(93)]); // 15: THREAD_ID
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(78)]); // 16: ATOMIC_BINOP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(79)]); // 17: ATOMIC_CMP_XCHG
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 18: RAW_BUFFER_STORE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 19: 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 20: 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]); // 21: 7
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 22: 8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(12)]); // 23: 12
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 24: 16
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(20)]); // 25: 20
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(24)]); // 26: 24
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(28)]); // 27: 28
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(31)]); // 28: 31
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 29: 32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(100)]); // 30: 100
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1000)]); // 31: 1000
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(-1)]); // 32: 0xFFFF_FFFF
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1024)]); // 33: 1024 (per-thread vec4 base)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2048)]); // 34: 2048 (unused)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8 (35..36)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 35: UAV class
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]); // 36: mask 0xF
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i1 (37)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 37: false
    w.end_subblock(4, fcb);

    let mut e = FnEmitter::new(38);
    let h_u0 = e.call_ret(&mut w, 1, &[14, 35, 7, 7, 37]);
    let h_u1 = e.call_ret(&mut w, 1, &[14, 35, 8, 8, 37]);
    let tid = e.call_ret(&mut w, 2, &[15, 7]);

    // Values:
    let tid_p1 = e.binop(&mut w, tid, 8, 0); // tid + 1
    let tid_p100 = e.binop(&mut w, tid, 30, 0); // tid + 100
    let bit_idx = e.binop(&mut w, tid, 28, 10); // tid & 31 (AND=10)
    let bit_mask = e.binop(&mut w, 8, bit_idx, 7); // 1 << (tid & 31) (SHL=7)
    let inv_mask = e.binop(&mut w, bit_mask, 32, 12); // ~bit_mask (XOR=12 with -1)
    let signed_v = e.binop(&mut w, tid, 29, 1); // tid - 32 (SUB=1)
    let umin_v = e.binop(&mut w, 31, tid, 1); // 1000 - tid
    let umax_v = e.binop(&mut w, tid, 19, 2); // tid * 3 (MUL=2)

    // Buffer atomics on u0:
    // byte 0: Add (0)
    let add_orig = e.call_ret(&mut w, 3, &[16, h_u0, 7, 7, 7, 7, tid_p1]);
    // byte 4: And (1)
    let _ = e.call_ret(&mut w, 3, &[16, h_u0, 8, 13, 7, 7, inv_mask]);
    // byte 8: Or (2)
    let _ = e.call_ret(&mut w, 3, &[16, h_u0, 9, 22, 7, 7, bit_mask]);
    // byte 12: Xor (3)
    let _ = e.call_ret(&mut w, 3, &[16, h_u0, 19, 23, 7, 7, bit_mask]);
    // byte 16: IMin (4)
    let _ = e.call_ret(&mut w, 3, &[16, h_u0, 13, 24, 7, 7, signed_v]);
    // byte 20: IMax (5)
    let _ = e.call_ret(&mut w, 3, &[16, h_u0, 20, 25, 7, 7, signed_v]);
    // byte 24: UMin (6)
    let _ = e.call_ret(&mut w, 3, &[16, h_u0, 6, 26, 7, 7, umin_v]);
    // byte 28: UMax (7)
    let _ = e.call_ret(&mut w, 3, &[16, h_u0, 21, 27, 7, 7, umax_v]);
    // byte 32: CAS(0, tid + 100)
    let cas_orig = e.call_ret(&mut w, 4, &[17, h_u0, 29, 7, 7, 7, tid_p100]);

    // Typed RWTexture2D<uint> atomics on u1:
    // (0,0): Add(tid + 1)
    let _ = e.call_ret(&mut w, 3, &[16, h_u1, 7, 7, 7, 7, tid_p1]);
    // (1,0): CAS(0, tid + 100)
    let img_cas_orig = e.call_ret(&mut w, 4, &[17, h_u1, 8, 7, 7, 7, tid_p100]);

    // Store per-thread vec4 {add_orig, cas_orig, img_cas_orig, tid} at 1024 + tid * 16 (zero overlap!).
    let off_rel = e.binop(&mut w, tid, 24, 2); // tid * 16
    let row_off = e.binop(&mut w, 33, off_rel, 0);
    e.call_void(
        &mut w,
        5,
        &[
            18,
            h_u0,
            row_off,
            7,
            add_orig,
            cas_orig,
            img_cas_orig,
            tid,
            36,
        ],
    );

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Entry #277 Test 3: Live Lavapipe 64-thread execution of DXIL SM 6.0 `AtomicCompareExchange`
/// and all 8 `AtomicBinOp` operations (Add, And, Or, Xor, IMin, IMax, UMin, UMax) on raw UAV
/// plus `Add` and `CAS` on typed `RWTexture2D<uint>`.
#[test]
fn e2e_dxil_sm60_atomic_cas_and_binops_buffer_and_typed_uav() {
    let Some((mut exec, info, wave_target)) = open_vulkan_executor("e2e_dxil_atomics") else {
        return;
    };

    let dxbc = build_sm60_atomic_cas_binops_cs_dxbc();
    let (kind, cs, _) = compile_shader_container_to_spirv(
        &dxbc,
        "e2e_277_t3_cs",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile SM 6.0 atomic CAS/binops DXIL cs");
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);

    let buf_size = 2048u64;
    let mut init_buf = vec![0u8; buf_size as usize];
    init_buf[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // And start
    init_buf[12..16].copy_from_slice(&0xAAAA_5555u32.to_le_bytes()); // Xor start
    init_buf[16..20].copy_from_slice(&i32::MAX.to_le_bytes()); // IMin start
    init_buf[20..24].copy_from_slice(&i32::MIN.to_le_bytes()); // IMax start
    init_buf[24..28].copy_from_slice(&u32::MAX.to_le_bytes()); // UMin start

    // Zero-initialized 4x4 R32_UINT typed UAV image upload.
    let zero_img = vec![0u8; 256 * 4];

    let pso = D3d12ExecComputePsoSpec {
        id: 9700,
        cs_spirv: cs.spirv.words,
        bindings: to_exec_bindings(&cs.bindings),
    };
    let resources = vec![
        D3d12ExecResourceSpec {
            id: 9701,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: buf_size,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9702,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: buf_size,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9703,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: buf_size,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9710,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: zero_img.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9711,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R32_UINT,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9712,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256 * 4,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let bound: Vec<D3d12ExecBoundSlot> = cs
        .bindings
        .iter()
        .map(|b| {
            let payload = match b.kind {
                DxbcBindingKind::StructuredUav => D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 9702,
                    offset: 0,
                    size: buf_size,
                },
                DxbcBindingKind::StorageImage => D3d12ExecResolvedBinding::StorageImage {
                    resource_id: 9711,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: 4,
                },
                other => panic!("unexpected binding {other:?}"),
            };
            D3d12ExecBoundSlot {
                spirv_binding: b.spirv_binding,
                kind: binding_kind_code(b.kind),
                stages: 0x20,
                payload,
            }
        })
        .collect();

    let cmds = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 9702,
            dst_offset: 0,
            src_id: 9701,
            src_offset: 0,
            num_bytes: buf_size,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 9711,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 9710,
            src_offset: 0,
            row_pitch: 256,
            width: 4,
            height: 4,
            depth: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 9700,
            bindings: bound,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 9703,
            dst_offset: 0,
            src_id: 9702,
            src_offset: 0,
            num_bytes: buf_size,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 9712,
            dst_offset: 0,
            row_pitch: 256,
            width: 4,
            height: 4,
            src_tex_id: 9711,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(9701, init_buf.as_slice()), (9710, zero_img.as_slice())],
            &[(9703, buf_size as usize), (9712, 256 * 4)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute SM 6.0 atomic CAS/binops batch");

    let buf_rb = &batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 9703)
        .unwrap()
        .1;
    let img_rb = &batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 9712)
        .unwrap()
        .1;

    let got_sum = read_u32_le(buf_rb, 0);
    let got_and = read_u32_le(buf_rb, 4);
    let got_or = read_u32_le(buf_rb, 8);
    let got_xor = read_u32_le(buf_rb, 12);
    let got_imin = read_i32_le(buf_rb, 16);
    let got_imax = read_i32_le(buf_rb, 20);
    let got_umin = read_u32_le(buf_rb, 24);
    let got_umax = read_u32_le(buf_rb, 28);
    let got_cas = read_u32_le(buf_rb, 32);

    assert_eq!(got_sum, 2080, "AtomicBinOp Add");
    assert_eq!(got_and, 0, "AtomicBinOp And");
    assert_eq!(got_or, 0xFFFF_FFFF, "AtomicBinOp Or");
    assert_eq!(got_xor, 0xAAAA_5555, "AtomicBinOp Xor (even parity cancel)");
    assert_eq!(got_imin, -32, "AtomicBinOp IMin");
    assert_eq!(got_imax, 31, "AtomicBinOp IMax");
    assert_eq!(got_umin, 937, "AtomicBinOp UMin");
    assert_eq!(got_umax, 189, "AtomicBinOp UMax");
    assert!((100..164).contains(&got_cas), "buf CAS winner");

    let img_sum = read_u32_le(img_rb, 0);
    let img_cas = read_u32_le(img_rb, 4);
    assert_eq!(img_sum, 2080, "typed RWTexture2D<uint> AtomicAdd");
    assert!(
        (100..164).contains(&img_cas),
        "typed RWTexture2D<uint> CAS winner"
    );

    let mut buf_zeros = 0usize;
    let mut img_zeros = 0usize;
    let mut distinct_adds = std::collections::BTreeSet::new();
    for tid in 0..64usize {
        let base = 1024 + tid * 16;
        let ao = read_u32_le(buf_rb, base);
        let bc = read_u32_le(buf_rb, base + 4);
        let ic = read_u32_le(buf_rb, base + 8);
        distinct_adds.insert(ao);
        if bc == 0 {
            buf_zeros += 1;
        }
        if ic == 0 {
            img_zeros += 1;
        }
    }
    assert_eq!(
        distinct_adds.len(),
        64,
        "all 64 AtomicAdd orig values unique"
    );
    assert_eq!(buf_zeros, 1, "exactly 1 buffer CAS winner");
    assert_eq!(img_zeros, 1, "exactly 1 typed image CAS winner");

    eprintln!(
        "[e2e_dxil_atomics] device=`{}` sum={got_sum} and={got_and:#x} or={got_or:#x} xor={got_xor:#x} imin={got_imin} imax={got_imax} umin={got_umin} umax={got_umax} cas={got_cas} img_sum={img_sum} img_cas={img_cas} PASS",
        info.device_name
    );
}

/// Entry #277 Test 4: Live Indirect Mesh Draw (`vkCmdDrawMeshTasksIndirectEXT` from Entry #274)
/// executing a DXIL SM 6.5 Amplification (`TaskEXT`) -> Mesh (`MeshEXT`) -> Fragment pipeline
/// using a GPU indirect arguments buffer `(groupCountX=1, groupCountY=1, groupCountZ=1)` at a
/// non-zero offset (16 bytes) after a zeroed `(0,0,0)` slot.
#[test]
fn e2e_dxil_sm65_indirect_mesh_draw_live() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[e2e_dxil_indirect_mesh] skipped: no Vulkan device available");
        return;
    };
    if !vk_dev.supports_mesh_shader() {
        eprintln!("[e2e_dxil_indirect_mesh] skipped: VK_EXT_mesh_shader unsupported");
        return;
    }
    let info = vk_dev.adapter_info().clone();
    let wave_target = if info.capabilities.subgroup_size == 64 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    };
    let mut exec = D3d12VkExecutor::new(vk_dev).expect("D3d12VkExecutor::new");

    let expected_rgba: [u8; 4] = [230, 115, 25, 255];
    let payload_color = expected_rgba.map(|c| f32::from(c) / 255.0);

    let as_dxbc = build_sm65_amplification_dxbc(payload_color);
    let ms_dxbc = build_sm65_mesh_dxbc();
    let ps_dxbc = build_sm65_ps_passthrough_dxbc();

    let (_, as_spv, _) = compile_shader_container_to_spirv(
        &as_dxbc,
        "e2e_277_t4_as",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile DXIL AS");
    let (_, ms_spv, _) = compile_shader_container_to_spirv(
        &ms_dxbc,
        "e2e_277_t4_ms",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile DXIL MS");
    let (_, ps_spv, _) = compile_shader_container_to_spirv(
        &ps_dxbc,
        "e2e_277_t4_ps",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile DXIL PS");

    let pso = default_graphics_pso(
        9750,
        Some(as_spv.spirv.words),
        Some(ms_spv.spirv.words),
        Some(ps_spv.spirv.words),
    );

    // Indirect args buffer: slot 0 @ offset 0 = (0,0,0) (dead), slot 1 @ offset 16 = (1,1,1) (live).
    let mut arg_bytes = vec![0u8; 256];
    for (i, v) in [1u32, 1u32, 1u32].into_iter().enumerate() {
        arg_bytes[16 + i * 4..20 + i * 4].copy_from_slice(&v.to_le_bytes());
    }

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 9751,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9752,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9753,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256 * 4,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 9752,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(9752, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
        D3d12ExecCommand::DispatchMeshIndirect {
            pso_id: 9750,
            bindings: Vec::new(),
            arg_buf_id: 9751,
            arg_offset: 16,
            count_buf_id: None,
            count_offset: 0,
            draw_count: 1,
            stride: 16,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 9753,
            dst_offset: 0,
            row_pitch: 256,
            width: 4,
            height: 4,
            src_tex_id: 9752,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let batch = exec
        .execute_batch(
            &resources,
            &[(9751, arg_bytes.as_slice())],
            &[(9753, 256 * 4)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute live DispatchMeshIndirect batch");
    let rb = &batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 9753)
        .unwrap()
        .1;

    for y in 0..4usize {
        for x in 0..4usize {
            let off = y * 256 + x * 4;
            let px = [rb[off], rb[off + 1], rb[off + 2], rb[off + 3]];
            assert_eq!(
                px, expected_rgba,
                "indirect mesh pixel ({x},{y}) mismatch: got {px:?}, expected {expected_rgba:?}"
            );
        }
    }

    eprintln!(
        "[e2e_dxil_indirect_mesh] device=`{}` arg_offset=16 stride=16 4x4 RGBA={expected_rgba:?} PASS",
        info.device_name
    );
}

/// Builds a DXIL SM 6.5 Compute Shader (`cs_6_5`) executing DXR 1.1 inline `RayQuery`:
/// - `AllocateRayQuery` (178)
/// - `RayQuery_TraceRayInline` (179) with origin from CBV/tid (thread 0 hits, thread 1 misses)
/// - `RayQuery_Proceed` (180) inside a real CFG loop across basic blocks
/// - `RayQuery_CommittedStatus` (184)
/// - `RayQuery_CommittedTriangleBarycentrics` (194)
/// - `RayQuery_CommittedRayT` (200)
/// - `RayQuery_CommittedInstanceID` (208)
///
/// Writes 5 `u32`/bitcast-`f32` words per thread (stride 32 bytes) to `u0`:
/// `[status, bary_x_bits, bary_y_bits, ray_t_bits, instance_id]`.
fn build_sm65_ray_query_inline_cs_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_md_blockinfo(&mut w);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[18]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 4: f32
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 5
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 7: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 3, 1, 1, 2]); // 8: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 9: allocateRayQuery(op, flags)
                                                            // 10: traceRayInline(op, rq, as, flags, mask, ox, oy, oz, tmin, dx, dy, dz, tmax)
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 0, 1, 1, 5, 1, 1, 4, 4, 4, 4, 4, 4, 4, 4],
    );
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 1]); // 11: proceed(op, rq) -> i1
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 12: committedStatus / instanceID
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 1, 3]); // 13: committedTriangleBarycentrics(op, rq, comp)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 1]); // 14: committedRayT(op, rq)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 3]); // 15: rawBufferStore.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 5, 1, 1, 4, 4, 4, 4, 3]); // 16: rawBufferStore.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 17: unused
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: allocateRayQuery
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: traceRayInline
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4: proceed
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 5: committedStatus
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 6: committedInstanceID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 7: committedTriangleBarycentrics
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 8: committedRayT
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 9: rawBufferStore.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 10: rawBufferStore.f32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32 (11..18)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 11: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 12: 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 13: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 14: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 15: 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]); // 16: RawBuffer
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 17: AccelerationStructure
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 18: u32 elem
    w.end_subblock(4, mcb);

    write_vst_entries(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandle"),
            (2, "dx.op.allocateRayQuery"),
            (3, "dx.op.rayQuery_TraceRayInline"),
            (4, "dx.op.rayQuery_Proceed"),
            (5, "dx.op.rayQuery_CommittedStatus"),
            (6, "dx.op.rayQuery_CommittedInstanceID"),
            (7, "dx.op.rayQuery_CommittedTriangleBarycentrics"),
            (8, "dx.op.rayQuery_CommittedRayT"),
            (9, "dx.op.rawBufferStore.i32"),
            (10, "dx.op.rawBufferStore.f32"),
        ],
    );

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = MdArena::new();
    let s_cs = md.str(&mut w, "cs");
    let v_6 = md.value(&mut w, 1, 11);
    let v_5 = md.value(&mut w, 1, 12);
    let v_0 = md.value(&mut w, 1, 13);
    let v_1 = md.value(&mut w, 1, 14);
    let v_4 = md.value(&mut w, 1, 15);
    let v_11 = md.value(&mut w, 1, 16);
    let v_16 = md.value(&mut w, 1, 17);
    let v_u32 = md.value(&mut w, 1, 18);
    let sm = md.node(&mut w, &[s_cs, v_6, v_5]);
    md.named(&mut w, "dx.shaderModel", &[sm]);

    // t0 = RaytracingAccelerationStructure (shape=16), u0 = RWByteAddressBuffer (shape=11)
    let s_as = md.str(&mut w, "tlas");
    let s_u0 = md.str(&mut w, "outBuf");
    let tags_u32 = md.node(&mut w, &[v_0, v_u32]);
    let srv0 = md.node(&mut w, &[v_0, 0, s_as, v_0, v_0, v_1, v_16, v_0, 0]);
    let uav0 = md.node(
        &mut w,
        &[v_0, 0, s_u0, v_0, v_0, v_1, v_11, v_0, v_0, v_0, tags_u32],
    );
    let srvs = md.node(&mut w, &[srv0]);
    let uavs = md.node(&mut w, &[uav0]);
    let res = md.node(&mut w, &[srvs, uavs, 0, 0]);
    md.named(&mut w, "dx.resources", &[res]);

    let s_main = md.str(&mut w, "main");
    let fn_main = md.value(&mut w, 7, 0);
    let tg = md.node(&mut w, &[v_1, v_1, v_1]);
    let props = md.node(&mut w, &[v_4, tg]);
    let ep = md.node(&mut w, &[fn_main, s_main, 0, 0, props]);
    md.named(&mut w, "dx.entryPoints", &[ep]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[3]); // bb0: init, bb1: proceed loop, bb2: readback
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32 (19..28)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 19: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(178)]); // 20: ALLOCATE_RQ
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(179)]); // 21: TRACE_RAY_INLINE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(180)]); // 22: PROCEED
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(184)]); // 23: COMMITTED_STATUS
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(208)]); // 24: COMMITTED_INSTANCE_ID
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(194)]); // 25: COMMITTED_BARY
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(200)]); // 26: COMMITTED_RAY_T
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 27: RAW_BUFFER_STORE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0xFF)]); // 28: mask 0xFF
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8 (29..32)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 29: SRV / comp 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 30: UAV / comp 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]); // 31: mask 0xF
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i1 (32)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 32: false
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // f32 (33..37)
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]); // 33: 0.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 34: 0.5
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 35: 1.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.01f32.to_bits())]); // 36: tmin
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(100.0f32.to_bits())]); // 37: tmax
    w.end_subblock(4, fcb);

    let mut e = FnEmitter::new(38);
    // bb0: allocate + TraceRayInline(orig=(0.5, 0.5, 0.0), dir=(0.0, 0.0, 1.0))
    let h_as = e.call_ret(&mut w, 1, &[19, 29, 13, 13, 32]);
    let h_u0 = e.call_ret(&mut w, 1, &[19, 30, 13, 13, 32]);
    let rq = e.call_ret(&mut w, 2, &[20, 13]);
    e.call_void(
        &mut w,
        3,
        &[21, rq, h_as, 13, 28, 34, 34, 33, 36, 33, 33, 35, 37],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1]); // -> bb1

    // bb1: while (Proceed(rq)) {}
    let cont = e.call_ret(&mut w, 4, &[22, rq]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, e.rel(cont)]);

    // bb2: read committed status, instanceID, barycentrics, rayT
    let status = e.call_ret(&mut w, 5, &[23, rq]);
    let inst_id = e.call_ret(&mut w, 6, &[24, rq]);
    let bx = e.call_ret(&mut w, 7, &[25, rq, 29]);
    let by = e.call_ret(&mut w, 7, &[25, rq, 30]);
    let rt = e.call_ret(&mut w, 8, &[26, rq]);

    // Store offset 0: {status, inst_id, 0, 0}, offset 16: {bx, by, rt, 1.0}
    e.call_void(&mut w, 9, &[27, h_u0, 13, 13, status, inst_id, 13, 13, 31]);
    e.call_void(&mut w, 10, &[27, h_u0, 17, 13, bx, by, rt, 35, 31]);
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Entry #277 Test 5: DXIL SM 6.5 DXR 1.1 inline `RayQuery` live execution on Lavapipe
/// (building a real 1-triangle BLAS/TLAS with custom `instance_id = 0x42`, hitting at `t = 1.0`
/// and barycentrics `(0.25, 0.25)`), or graceful SPIR-V + binding validation fallback if a host
/// lacks `VK_KHR_ray_query` + `VK_KHR_acceleration_structure`.
#[test]
fn e2e_dxil_sm65_ray_query_inline_live() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[e2e_dxil_rayquery] skipped: no Vulkan device available");
        return;
    };
    let has_rq = vk_dev.supports_hardware_ray_query();
    let info = vk_dev.adapter_info().clone();
    let wave_target = if info.capabilities.subgroup_size == 64 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    };
    let mut exec = D3d12VkExecutor::new(vk_dev).expect("D3d12VkExecutor::new");

    let dxbc = build_sm65_ray_query_inline_cs_dxbc();
    let (kind, cs, _) = compile_shader_container_to_spirv(
        &dxbc,
        "e2e_277_t5_cs",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile SM 6.5 RayQuery DXIL cs");
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);

    let exec_bindings = to_exec_bindings(&cs.bindings);
    validate_spirv_declared_bindings("e2e_277_t5_cs", 9800, &cs.spirv.words, &exec_bindings)
        .expect("RayQuery SPIR-V declared bindings valid");

    if !has_rq {
        eprintln!(
            "[e2e_dxil_rayquery] device=`{}` lacks VK_KHR_ray_query/AS; verified DXIL->SPIR-V + bindings PASS",
            info.device_name
        );
        return;
    }

    // Triangle: (0,0,1), (2,0,1), (0,2,1). Ray origin (0.5, 0.5, 0), dir (0, 0, 1) -> t=1.0, bary=(0.25, 0.25).
    let verts: [f32; 9] = [0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 2.0, 1.0];
    let mut vb_bytes = vec![0u8; 256];
    for (i, &v) in verts.iter().enumerate() {
        vb_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: 9801,
        vertex_offset: 0,
        vertex_count: 3,
        vertex_stride: 12,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];
    let blas_info = exec
        .query_rt_as_prebuild_info(false, &tri_spec, 0)
        .expect("blas prebuild");
    let tlas_info = exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("tlas prebuild");

    // Instance transform = identity, instance_custom_index = 0x42, mask = 0xFF.
    let mut inst_bytes = [0u8; 64];
    for (i, val) in [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ]
    .iter()
    .enumerate()
    {
        inst_bytes[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let custom_idx_and_mask: u32 = 0x42u32 | (0xFFu32 << 24);
    inst_bytes[48..52].copy_from_slice(&custom_idx_and_mask.to_le_bytes());

    let pso = D3d12ExecComputePsoSpec {
        id: 9800,
        cs_spirv: cs.spirv.words,
        bindings: exec_bindings,
    };
    let resources = vec![
        D3d12ExecResourceSpec {
            id: 9801,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9802,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9803,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: tlas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9804,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info
                    .scratch_data_size_bytes
                    .max(tlas_info.scratch_data_size_bytes)
                    .max(65536),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9805,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9806,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 64,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9807,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let bound: Vec<D3d12ExecBoundSlot> = cs
        .bindings
        .iter()
        .map(|b| {
            let payload = match b.kind {
                DxbcBindingKind::AccelerationStructure => {
                    D3d12ExecResolvedBinding::AccelerationStructure {
                        resource_id: 9803,
                        offset: 0,
                    }
                }
                DxbcBindingKind::StructuredUav => D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 9806,
                    offset: 0,
                    size: 64,
                },
                other => panic!("unexpected binding {other:?}"),
            };
            D3d12ExecBoundSlot {
                spirv_binding: b.spirv_binding,
                kind: binding_kind_code(b.kind),
                stages: 0x20,
                payload,
            }
        })
        .collect();

    let cmds = vec![
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 9802,
            dst_offset: 0,
            scratch_res_id: 9804,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 9803,
            dst_offset: 0,
            scratch_res_id: 9804,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: 9805,
                instance_buf_offset: 0,
                instance_count: 1,
                instance_blas_targets: vec![(9802, 0)],
            },
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 9800,
            bindings: bound,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 9807,
            dst_offset: 0,
            src_id: 9806,
            src_offset: 0,
            num_bytes: 64,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(9801, vb_bytes.as_slice()), (9805, inst_bytes.as_slice())],
            &[(9807, 64)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute live RayQuery batch");
    let rb = &batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 9807)
        .unwrap()
        .1;

    let status = read_u32_le(rb, 0);
    let inst_id = read_u32_le(rb, 4);
    let bx = read_f32_le(rb, 16);
    let by = read_f32_le(rb, 20);
    let ray_t = read_f32_le(rb, 24);

    assert_eq!(status, 1, "COMMITTED_TRIANGLE_HIT");
    assert_eq!(inst_id, 0x42, "CommittedInstanceID");
    assert!((bx - 0.25).abs() < 1e-4, "bary.x={bx}");
    assert!((by - 0.25).abs() < 1e-4, "bary.y={by}");
    assert!((ray_t - 1.0).abs() < 1e-4, "ray_t={ray_t}");

    eprintln!(
        "[e2e_dxil_rayquery] device=`{}` status={status} instance_id={inst_id:#x} bary=({bx},{by}) ray_t={ray_t} PASS",
        info.device_name
    );
}
