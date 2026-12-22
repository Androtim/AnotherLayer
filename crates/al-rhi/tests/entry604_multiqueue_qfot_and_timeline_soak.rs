//! Entry #604: Live dual-adapter (RTX 4060 Ti + WSL Lavapipe) multi-queue
//! async compute + transfer QFOT and timeline-semaphore stress tests.
//!
//! Exercises:
//! 1. Full 3-queue producer-consumer chain:
//!    `Copy` (upload texture + buffer, signal `v1`)
//!    -> `Compute` (wait `v1`, `cs_6_0` transforms buffer + storage image, signal `v2`)
//!    -> `Direct` (wait `v2`, `vs_6_0`/`ps_6_0` samples compute image to offscreen RT, signal `v3`)
//!    -> `Copy` (wait `v3`, copy RT + buffer to readback buffers, signal `v4`).
//! 2. Out-of-order deferred wait resolution:
//!    Submit `Direct` (wait `v2`, signal `v3`) and `Compute` (wait `v1`, signal `v2`)
//!    BEFORE submitting `Copy` (signal `v1`), verifying zero deadlock and exact results.
//! 3. 32-frame consecutive multi-queue soak with dynamic per-frame payloads,
//!    verifying 100% bit-exact pixel & buffer readbacks on every frame and zero
//!    leaked allocations/slabs/pending destroys on teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};

const TEX_W: u32 = 4;
const TEX_H: u32 = 4;
const ROW_PITCH: u32 = 256;
const TEX_STAGING_BYTES: usize = (ROW_PITCH * TEX_H) as usize;
const BUF_LANES: usize = 4;
const BUF_BYTES: usize = BUF_LANES * 16; // 4 x uint4 = 64 bytes

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const RES_TEX_UPLOAD_STAGING: u64 = 604_001;
const RES_BUF_UPLOAD_STAGING: u64 = 604_002;
const RES_FRAME_CB: u64 = 604_003;
const RES_BUF_IN: u64 = 604_004;
const RES_BUF_OUT: u64 = 604_005;
const RES_TEX_SRC: u64 = 604_006;
const RES_TEX_UAV: u64 = 604_007;
const RES_RT_OUT: u64 = 604_008;
const RES_RB_TEX: u64 = 604_009;
const RES_RB_BUF: u64 = 604_010;

const ALL_RESOURCES: &[u64] = &[
    RES_TEX_UPLOAD_STAGING,
    RES_BUF_UPLOAD_STAGING,
    RES_FRAME_CB,
    RES_BUF_IN,
    RES_BUF_OUT,
    RES_TEX_SRC,
    RES_TEX_UAV,
    RES_RT_OUT,
    RES_RB_TEX,
    RES_RB_BUF,
];

const PSO_COMPUTE_ID: u64 = 604_100;
const PSO_GRAPHICS_ID: u64 = 604_101;
const FENCE_ID: u64 = 604_200;

const TRANSFORM_CS_HLSL: &str = r#"
cbuffer FrameParams : register(b0) {
    uint4 gParams;
};

StructuredBuffer<uint4> gInBuf : register(t0);
Texture2D<float4> gInTex : register(t1);
RWStructuredBuffer<uint4> gOutBuf : register(u0);
RWTexture2D<float4> gOutTex : register(u1);

[numthreads(4, 4, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint4 p = (uint4)round(gInTex.Load(int3(dtid.x, dtid.y, 0)) * 255.0);
    uint r = (p.x + gParams.x + dtid.x * 7u) & 255u;
    uint g = (p.y + gParams.y + dtid.y * 13u) & 255u;
    uint b = (p.z ^ ((gParams.x + dtid.x + dtid.y * 3u) & 255u)) & 255u;
    uint a = 255u;
    gOutTex[dtid.xy] = float4((float)r, (float)g, (float)b, (float)a) / 255.0;

    if (dtid.y == 0u) {
        uint lane = dtid.x;
        uint4 v = gInBuf[lane];
        uint4 mask = uint4(gParams.x, gParams.y, gParams.x ^ gParams.y, 0xA5A55A5Au);
        uint4 addv = uint4(
            lane * 17u + 1u,
            lane * 29u + 3u,
            lane * 43u + 5u,
            lane * 61u + 7u
        );
        gOutBuf[lane] = (v ^ mask) + addv;
    }
}
"#;

const FULLSCREEN_VS_HLSL: &str = r#"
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

const SAMPLE_TEX_PS_HLSL: &str = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gSamp : register(s0);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    float2 uv = pos.xy / float2(4.0, 4.0);
    return gTex.Sample(gSamp, uv);
}
"#;

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: 8,
    }
}

fn compile_hlsl(
    source_name: &str,
    source: &str,
    profile: &str,
    entry: &str,
    ps_shift: u32,
) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let opts = HlslCompileOptions {
        source_name,
        entry_point: entry,
        target: profile,
        defines: &[],
        flags: 0,
    };
    let compiled = compile_hlsl_to_spirv(source, &opts)
        .unwrap_or_else(|e| panic!("compile {profile}::{entry} failed: {e}"));
    let mut spirv = compiled.spirv.words;
    let mut bindings = compiled.bindings;
    if ps_shift != 0 {
        shift_spirv_bindings(&mut spirv, ps_shift);
        for b in &mut bindings {
            b.spirv_binding += ps_shift;
        }
    }
    validate_spirv(&spirv).unwrap_or_else(|e| panic!("validate {profile}::{entry} failed: {e}"));
    (spirv, bindings)
}

fn kind_to_exec(kind: DxbcBindingKind) -> u32 {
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

fn find_binding(
    bindings: &[DxbcSpirvBinding],
    kind_match: impl Fn(DxbcBindingKind) -> bool,
    reg: u32,
) -> u32 {
    bindings
        .iter()
        .find(|b| b.register == reg && kind_match(b.kind))
        .unwrap_or_else(|| panic!("missing binding reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn build_resources() -> Vec<D3d12ExecResourceSpec> {
    vec![
        D3d12ExecResourceSpec {
            id: RES_TEX_UPLOAD_STAGING,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: TEX_STAGING_BYTES as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RES_BUF_UPLOAD_STAGING,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: BUF_BYTES as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RES_FRAME_CB,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RES_BUF_IN,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: BUF_BYTES as u64,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RES_BUF_OUT,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: BUF_BYTES as u64,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RES_TEX_SRC,
            kind: D3d12ExecResourceKind::Texture2D {
                width: TEX_W,
                height: TEX_H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RES_TEX_UAV,
            kind: D3d12ExecResourceKind::Texture2D {
                width: TEX_W,
                height: TEX_H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RES_RT_OUT,
            kind: D3d12ExecResourceKind::Texture2D {
                width: TEX_W,
                height: TEX_H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RES_RB_TEX,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: TEX_STAGING_BYTES as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RES_RB_BUF,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: BUF_BYTES as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ]
}

struct PipelineBundle {
    cs_pso: D3d12ExecComputePsoSpec,
    gfx_pso: D3d12ExecGraphicsPsoSpec,
    cs_b0: u32,
    cs_t0: u32,
    cs_t1: u32,
    cs_u0: u32,
    cs_u1: u32,
    ps_t0: u32,
    ps_s0: u32,
}

fn build_pipelines() -> PipelineBundle {
    let (cs_spirv, cs_bindings) =
        compile_hlsl("entry604_cs.hlsl", TRANSFORM_CS_HLSL, "cs_6_0", "CSMain", 0);
    let (vs_spirv, _) = compile_hlsl("entry604_vs.hlsl", FULLSCREEN_VS_HLSL, "vs_6_0", "main", 0);
    let (ps_spirv, ps_bindings) = compile_hlsl(
        "entry604_ps.hlsl",
        SAMPLE_TEX_PS_HLSL,
        "ps_6_0",
        "PSMain",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_b0 = find_binding(&cs_bindings, |k| k == DxbcBindingKind::ConstantBuffer, 0);
    let cs_t0 = find_binding(&cs_bindings, |k| k == DxbcBindingKind::StructuredSrv, 0);
    let cs_t1 = find_binding(&cs_bindings, |k| k == DxbcBindingKind::TextureSrv, 1);
    let cs_u0 = find_binding(&cs_bindings, |k| k == DxbcBindingKind::StructuredUav, 0);
    let cs_u1 = find_binding(&cs_bindings, |k| k == DxbcBindingKind::StorageImage, 1);
    let ps_t0 = find_binding(&ps_bindings, |k| k == DxbcBindingKind::TextureSrv, 0);
    let ps_s0 = find_binding(&ps_bindings, |k| k == DxbcBindingKind::Sampler, 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_COMPUTE_ID,
        cs_spirv,
        bindings: cs_bindings
            .iter()
            .map(|b| D3d12ExecShaderBindingSpec {
                kind: kind_to_exec(b.kind),
                register: b.register,
                space: b.space,
                spirv_binding: b.spirv_binding,
            })
            .collect(),
    };

    let gfx_pso = D3d12ExecGraphicsPsoSpec {
        id: PSO_GRAPHICS_ID,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings: ps_bindings
            .iter()
            .map(|b| D3d12ExecShaderBindingSpec {
                kind: kind_to_exec(b.kind),
                register: b.register,
                space: b.space,
                spirv_binding: b.spirv_binding,
            })
            .collect(),
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: 3,
        cull_mode: 1,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: 2,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil(),
        back_stencil: default_stencil(),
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
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
        dsv_format: 0,
    };

    PipelineBundle {
        cs_pso,
        gfx_pso,
        cs_b0,
        cs_t0,
        cs_t1,
        cs_u0,
        cs_u1,
        ps_t0,
        ps_s0,
    }
}

struct FramePayload {
    tex_staging: Vec<u8>,
    buf_staging: Vec<u8>,
    cb_bytes: Vec<u8>,
    expected_pixels: [[u8; 4]; (TEX_W * TEX_H) as usize],
    expected_buf: [u32; BUF_LANES * 4],
}

fn make_frame_payload(frame: u32) -> FramePayload {
    let seed_x = frame.wrapping_mul(11).wrapping_add(5);
    let seed_y = frame.wrapping_mul(23).wrapping_add(13);

    let mut tex_staging = vec![0u8; TEX_STAGING_BYTES];
    let mut expected_pixels = [[0u8; 4]; (TEX_W * TEX_H) as usize];
    for y in 0..TEX_H {
        for x in 0..TEX_W {
            let r_in = ((frame * 19 + x * 31 + y * 7 + 3) & 255) as u8;
            let g_in = ((frame * 37 + x * 13 + y * 41 + 9) & 255) as u8;
            let b_in = ((frame * 53 + x * 29 + y * 17 + 15) & 255) as u8;
            let a_in = 255u8;
            let off = (y * ROW_PITCH + x * 4) as usize;
            tex_staging[off] = r_in;
            tex_staging[off + 1] = g_in;
            tex_staging[off + 2] = b_in;
            tex_staging[off + 3] = a_in;

            let r_out = (u32::from(r_in) + seed_x + x * 7) & 255;
            let g_out = (u32::from(g_in) + seed_y + y * 13) & 255;
            let b_out = (u32::from(b_in) ^ ((seed_x + x + y * 3) & 255)) & 255;
            expected_pixels[(y * TEX_W + x) as usize] =
                [r_out as u8, g_out as u8, b_out as u8, 255];
        }
    }

    let mut buf_staging = Vec::with_capacity(BUF_BYTES);
    let mut expected_buf = [0u32; BUF_LANES * 4];
    for lane in 0..BUF_LANES as u32 {
        let v = [
            0x0102_0304u32.wrapping_add(frame * 0x0011_0013 + lane * 7),
            0x1122_3344u32.wrapping_add(frame * 0x0023_0029 + lane * 13),
            0x5566_7788u32.wrapping_add(frame * 0x0037_0043 + lane * 19),
            0x99AA_BBCCu32.wrapping_add(frame * 0x0047_0053 + lane * 23),
        ];
        let mask = [seed_x, seed_y, seed_x ^ seed_y, 0xA5A5_5A5Au32];
        let addv = [lane * 17 + 1, lane * 29 + 3, lane * 43 + 5, lane * 61 + 7];
        for c in 0..4 {
            buf_staging.extend_from_slice(&v[c].to_le_bytes());
            expected_buf[(lane as usize) * 4 + c] = (v[c] ^ mask[c]).wrapping_add(addv[c]);
        }
    }

    let mut cb_bytes = vec![0u8; 256];
    cb_bytes[0..4].copy_from_slice(&seed_x.to_le_bytes());
    cb_bytes[4..8].copy_from_slice(&seed_y.to_le_bytes());

    FramePayload {
        tex_staging,
        buf_staging,
        cb_bytes,
        expected_pixels,
        expected_buf,
    }
}

fn copy_upload_commands() -> Vec<D3d12ExecCommand> {
    vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: RES_TEX_SRC,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: RES_TEX_UPLOAD_STAGING,
            src_offset: 0,
            row_pitch: ROW_PITCH,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_BUF_IN,
            dst_offset: 0,
            src_id: RES_BUF_UPLOAD_STAGING,
            src_offset: 0,
            num_bytes: BUF_BYTES as u64,
        },
    ]
}

fn compute_commands(pipe: &PipelineBundle) -> Vec<D3d12ExecCommand> {
    vec![D3d12ExecCommand::Dispatch {
        pso_id: PSO_COMPUTE_ID,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: pipe.cs_b0,
                kind: 0,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: RES_FRAME_CB,
                    offset: 0,
                    size: 256,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: pipe.cs_t0,
                kind: 2,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: RES_BUF_IN,
                    offset: 0,
                    size: BUF_BYTES as u64,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: pipe.cs_t1,
                kind: 1,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_TEX_SRC, 0, 1),
            },
            D3d12ExecBoundSlot {
                spirv_binding: pipe.cs_u0,
                kind: 4,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: RES_BUF_OUT,
                    offset: 0,
                    size: BUF_BYTES as u64,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: pipe.cs_u1,
                kind: 10,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: RES_TEX_UAV,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: 4,
                },
            },
        ],
        x: 1,
        y: 1,
        z: 1,
    }]
}

fn direct_commands(pipe: &PipelineBundle) -> Vec<D3d12ExecCommand> {
    vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RT_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RT_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GRAPHICS_ID,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: pipe.ps_t0,
                    kind: 1,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_TEX_UAV, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: pipe.ps_s0,
                    kind: 3,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: 0,    // Point
                        address_u: 3, // Clamp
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
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ]
}

fn copy_readback_commands() -> Vec<D3d12ExecCommand> {
    vec![
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_TEX,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: TEX_W,
            height: TEX_H,
            src_tex_id: RES_RT_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_RB_BUF,
            dst_offset: 0,
            src_id: RES_BUF_OUT,
            src_offset: 0,
            num_bytes: BUF_BYTES as u64,
        },
    ]
}

fn verify_readbacks(frame: u32, payload: &FramePayload, rb_tex: &[u8], rb_buf: &[u8]) {
    assert_eq!(
        rb_tex.len(),
        TEX_STAGING_BYTES,
        "frame {frame} tex readback len"
    );
    assert_eq!(rb_buf.len(), BUF_BYTES, "frame {frame} buf readback len");
    for y in 0..TEX_H {
        for x in 0..TEX_W {
            let off = (y * ROW_PITCH + x * 4) as usize;
            let got = [
                rb_tex[off],
                rb_tex[off + 1],
                rb_tex[off + 2],
                rb_tex[off + 3],
            ];
            let exp = payload.expected_pixels[(y * TEX_W + x) as usize];
            assert_eq!(
                got, exp,
                "frame {frame} pixel mismatch at ({x}, {y}): got={got:?} exp={exp:?}"
            );
        }
    }
    for i in 0..(BUF_LANES * 4) {
        let got = u32::from_le_bytes(rb_buf[i * 4..i * 4 + 4].try_into().unwrap());
        let exp = payload.expected_buf[i];
        assert_eq!(
            got, exp,
            "frame {frame} buffer word mismatch at [{i}]: got=0x{got:08x} exp=0x{exp:08x}"
        );
    }
}

fn open_executor() -> Option<(String, D3d12VkExecutor)> {
    let dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry604] skip: no Vulkan adapter available: {e}");
            return None;
        }
    };
    let name = dev.adapter_info().device_name.clone();
    let exec = D3d12VkExecutor::new(dev).expect("create D3d12VkExecutor");
    Some((name, exec))
}

fn assert_clean_teardown(exec: &mut D3d12VkExecutor, label: &str) {
    for &id in ALL_RESOURCES {
        exec.destroy_resource(id);
    }
    exec.destroy_fence(FENCE_ID);
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions on teardown");
    exec.retire_completed();
    let stats = exec.ring_retirement_stats();
    let tracked = exec.tracked_allocated_bytes();
    eprintln!(
        "[entry604] {label} teardown: tracked_bytes={tracked} active_slabs={} pending_res_destroys={} pending_submits={} deferred_shared_submits={}",
        stats.active_slab_count,
        stats.pending_res_destroys,
        stats.pending_submits,
        stats.deferred_shared_submits
    );
    assert_eq!(tracked, 0, "{label}: tracked_allocated_bytes must be 0");
    assert_eq!(
        stats.active_slab_count, 0,
        "{label}: active_slab_count must be 0"
    );
    assert_eq!(
        stats.pending_res_destroys, 0,
        "{label}: pending_res_destroys must be 0"
    );
    assert_eq!(
        stats.pending_submits, 0,
        "{label}: pending_submits must be 0"
    );
    assert_eq!(
        stats.deferred_shared_submits, 0,
        "{label}: deferred_shared_submits must be 0"
    );
}

#[test]
fn three_queue_producer_consumer_chain_bit_exact() {
    let Some((dev_name, mut exec)) = open_executor() else {
        return;
    };
    let pipe = build_pipelines();
    let resources = build_resources();
    let payload = make_frame_payload(0);

    exec.create_fence(FENCE_ID, 0).expect("create fence");

    // 1. Copy queue: upload texture + buffer, signal v1=1.
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Copy,
        &resources,
        &[
            (RES_TEX_UPLOAD_STAGING, &payload.tex_staging),
            (RES_BUF_UPLOAD_STAGING, &payload.buf_staging),
            (RES_FRAME_CB, &payload.cb_bytes),
        ],
        &[],
        std::slice::from_ref(&pipe.gfx_pso),
        std::slice::from_ref(&pipe.cs_pso),
        &copy_upload_commands(),
        &[],
        &[(FENCE_ID, 1)],
        false,
        None,
    )
    .expect("copy upload batch");

    // 2. Compute queue: wait v1=1, transform buffer + storage image, signal v2=2.
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Compute,
        &[],
        &[],
        &[],
        &[],
        &[],
        &compute_commands(&pipe),
        &[(FENCE_ID, 1)],
        &[(FENCE_ID, 2)],
        false,
        None,
    )
    .expect("compute transform batch");

    // 3. Direct queue: wait v2=2, sample compute image into offscreen RT, signal v3=3.
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Direct,
        &[],
        &[],
        &[],
        &[],
        &[],
        &direct_commands(&pipe),
        &[(FENCE_ID, 2)],
        &[(FENCE_ID, 3)],
        false,
        None,
    )
    .expect("direct sample batch");

    // 4. Copy queue: wait v3=3, copy RT + buffer to readback, signal v4=4.
    let out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            &[],
            &[],
            &[(RES_RB_TEX, TEX_STAGING_BYTES), (RES_RB_BUF, BUF_BYTES)],
            &[],
            &[],
            &copy_readback_commands(),
            &[(FENCE_ID, 3)],
            &[(FENCE_ID, 4)],
            true,
            None,
        )
        .expect("copy readback batch");

    assert_eq!(exec.fence_completed_value(FENCE_ID).unwrap(), 4);
    verify_readbacks(
        0,
        &payload,
        &out.readback_buffers[0].1,
        &out.readback_buffers[1].1,
    );
    eprintln!(
        "[entry604] three_queue_chain PASS on `{dev_name}` (16/16 pixels, 16/16 u32 words exact)"
    );
    assert_clean_teardown(&mut exec, "three_queue_chain");
}

#[test]
fn out_of_order_deferred_wait_resolution() {
    let Some((dev_name, mut exec)) = open_executor() else {
        return;
    };
    let pipe = build_pipelines();
    let resources = build_resources();
    let payload = make_frame_payload(7);

    exec.create_fence(FENCE_ID, 0).expect("create fence");

    // Pre-create resources and PSOs with a no-op Copy batch (does not signal FENCE_ID).
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Copy,
        &resources,
        &[
            (RES_TEX_UPLOAD_STAGING, &payload.tex_staging),
            (RES_BUF_UPLOAD_STAGING, &payload.buf_staging),
            (RES_FRAME_CB, &payload.cb_bytes),
        ],
        &[],
        std::slice::from_ref(&pipe.gfx_pso),
        std::slice::from_ref(&pipe.cs_pso),
        &[],
        &[],
        &[],
        false,
        None,
    )
    .expect("setup resources batch");

    // Submit out-of-order: Direct (waits 2, signals 3) and Compute (waits 1, signals 2)
    // BEFORE Copy (signals 1) is submitted!
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Direct,
        &[],
        &[],
        &[],
        &[],
        &[],
        &direct_commands(&pipe),
        &[(FENCE_ID, 2)],
        &[(FENCE_ID, 3)],
        false,
        None,
    )
    .expect("out-of-order direct batch");

    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Compute,
        &[],
        &[],
        &[],
        &[],
        &[],
        &compute_commands(&pipe),
        &[(FENCE_ID, 1)],
        &[(FENCE_ID, 2)],
        false,
        None,
    )
    .expect("out-of-order compute batch");

    // Now submit Copy (signals 1), which must unlock Compute -> Direct!
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Copy,
        &[],
        &[],
        &[],
        &[],
        &[],
        &copy_upload_commands(),
        &[],
        &[(FENCE_ID, 1)],
        false,
        None,
    )
    .expect("copy producer batch");

    // Finally Copy readback waits for 3 and signals 4.
    let out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            &[],
            &[],
            &[(RES_RB_TEX, TEX_STAGING_BYTES), (RES_RB_BUF, BUF_BYTES)],
            &[],
            &[],
            &copy_readback_commands(),
            &[(FENCE_ID, 3)],
            &[(FENCE_ID, 4)],
            true,
            None,
        )
        .expect("out-of-order readback batch");

    assert_eq!(exec.fence_completed_value(FENCE_ID).unwrap(), 4);
    verify_readbacks(
        7,
        &payload,
        &out.readback_buffers[0].1,
        &out.readback_buffers[1].1,
    );
    eprintln!("[entry604] out_of_order_deferred_wait PASS on `{dev_name}`");
    assert_clean_teardown(&mut exec, "out_of_order_deferred_wait");
}

#[test]
fn multiqueue_32_frame_soak_and_zero_leak_teardown() {
    let Some((dev_name, mut exec)) = open_executor() else {
        return;
    };
    let pipe = build_pipelines();
    let resources = build_resources();
    exec.create_fence(FENCE_ID, 0).expect("create fence");

    let frames = 32u32;
    let mut seq = 0u64;
    for frame in 0..frames {
        let payload = make_frame_payload(frame);
        let v1 = seq + 1;
        let v2 = seq + 2;
        let v3 = seq + 3;
        let v4 = seq + 4;
        seq = v4;

        let wait_prev: &[(u64, u64)] = if frame == 0 {
            &[]
        } else {
            &[(FENCE_ID, v1 - 1)]
        };
        let res_slice: &[D3d12ExecResourceSpec] = if frame == 0 { &resources } else { &[] };
        let gfx_slice: &[D3d12ExecGraphicsPsoSpec] = if frame == 0 {
            std::slice::from_ref(&pipe.gfx_pso)
        } else {
            &[]
        };
        let cmp_slice: &[D3d12ExecComputePsoSpec] = if frame == 0 {
            std::slice::from_ref(&pipe.cs_pso)
        } else {
            &[]
        };

        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            res_slice,
            &[
                (RES_TEX_UPLOAD_STAGING, &payload.tex_staging),
                (RES_BUF_UPLOAD_STAGING, &payload.buf_staging),
                (RES_FRAME_CB, &payload.cb_bytes),
            ],
            &[],
            gfx_slice,
            cmp_slice,
            &copy_upload_commands(),
            wait_prev,
            &[(FENCE_ID, v1)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("frame {frame} copy upload failed: {e}"));

        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            &[],
            &compute_commands(&pipe),
            &[(FENCE_ID, v1)],
            &[(FENCE_ID, v2)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("frame {frame} compute failed: {e}"));

        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[],
            &[],
            &[],
            &direct_commands(&pipe),
            &[(FENCE_ID, v2)],
            &[(FENCE_ID, v3)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("frame {frame} direct failed: {e}"));

        let out = exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Copy,
                &[],
                &[],
                &[(RES_RB_TEX, TEX_STAGING_BYTES), (RES_RB_BUF, BUF_BYTES)],
                &[],
                &[],
                &copy_readback_commands(),
                &[(FENCE_ID, v3)],
                &[(FENCE_ID, v4)],
                true,
                None,
            )
            .unwrap_or_else(|e| panic!("frame {frame} copy readback failed: {e}"));

        assert_eq!(exec.fence_completed_value(FENCE_ID).unwrap(), v4);
        verify_readbacks(
            frame,
            &payload,
            &out.readback_buffers[0].1,
            &out.readback_buffers[1].1,
        );
    }

    eprintln!("[entry604] 32-frame soak PASS on `{dev_name}` (final fence={seq})");
    assert_clean_teardown(&mut exec, "32_frame_soak");
}
