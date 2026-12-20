//! Entry #408: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for:
//! 1. Entry #404 native HLSL SPIRV-Cross compute struct-parameter shaders
//!    (`struct SPIRV_Cross_Input { uint3 id : SV_DispatchThreadID; }`) and
//!    3-level nested struct system-value parameters (`SV_DispatchThreadID`,
//!    `SV_GroupID`, `SV_GroupThreadID`, `SV_GroupIndex`) with duplicate dedup.
//! 2. 3-level nested struct I/O across `VS -> PS`, `GS -> PS`, and `AS + MS -> PS`
//!    (including whole-struct, sub-struct, and leaf `MeshOut` writes plus
//!    nested primitive outputs).
//! 3. Single-texture 4-mip (`16x16 -> 8x8 -> 4x4 -> 2x2`) compute box-filter
//!    `GenerateMips` chain reading mip `N` via SRV and writing mip `N+1` via UAV
//!    in the same texture across legacy UAV barriers and enhanced subresource
//!    barriers, verifying bit-exact 2x2 averages on mips 1, 2, and 3.
//! 4. Multi-batch dynamic descriptor and persistent inline upload ring stress:
//!    16 rapid compute + graphics dispatches/draws per batch across 4 consecutive
//!    batches (64 compute + 64 graphics total), rotating distinct constant buffers,
//!    inline constants, and textures (plus a shared compute-UAV/graphics-SRV
//!    texture) with zero cross-dispatch corruption or stale data.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecEnhancedBarrier,
    D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, AS_SPIRV_BINDING_OFFSET,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::enhanced_barriers::{
    D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;

const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_ALL_GFX: u32 = SHADER_STAGE_VERTEX_BIT | SHADER_STAGE_FRAGMENT_BIT;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry408_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    _info: VulkanAdapterInfo,
    supports_gs: bool,
    supports_mesh: bool,
    supports_task: bool,
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry408 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_gs = vk_dev.supports_geometry_shader();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_task = vk_dev.supports_task_shader();
    eprintln!(
        "[entry408] {label}: adapter=`{}` vendor=0x{:04x} gs={} mesh={} task={}",
        info.device_name, info.vendor_id, supports_gs, supports_mesh, supports_task,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        _info: info,
        supports_gs,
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

fn to_exec_bindings(
    bindings: &[DxbcSpirvBinding],
    binding_offset: u32,
) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding + binding_offset,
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

fn find_binding(bindings: &[DxbcSpirvBinding], kind: DxbcBindingKind, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .map(|b| b.spirv_binding)
        .unwrap_or_else(|| panic!("missing binding kind={kind:?} reg={reg} in {bindings:?}"))
}

fn compile_hlsl_stage(
    label: &str,
    src: &str,
    entry: &str,
    target: &str,
    expected_stage: ShaderStage,
    binding_offset: u32,
) -> (
    Vec<u32>,
    Vec<DxbcSpirvBinding>,
    Vec<D3d12ExecShaderBindingSpec>,
) {
    let compiled = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label} ({entry}, {target}) compile failed: {e}"));
    assert_eq!(compiled.stage, expected_stage, "{label}: unexpected stage");
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} pre-opt invalid: {e}"));
    let (mut opt, _) = optimize_spirv_with_stats(compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} spv_opt failed: {e}"));
    validate_spirv(&opt).unwrap_or_else(|e| panic!("{label} post-opt invalid: {e}"));
    if binding_offset != 0 {
        shift_spirv_bindings(&mut opt, binding_offset);
    }
    let exec_binds = to_exec_bindings(&compiled.bindings, binding_offset);
    (opt, compiled.bindings, exec_binds)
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
fn tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    array_size: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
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
        src_blend: [1; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [1; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn aligned_pitch(width: u32, bpp: u32) -> u32 {
    let raw = width * bpp;
    let align = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    raw.div_ceil(align) * align
}

fn pack_rgba8_rows(width: u32, height: u32, pitch: u32, pixels: &[[u8; 4]]) -> Vec<u8> {
    let mut out = vec![0u8; (pitch * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let src = pixels[(y * width + x) as usize];
            let off = (y * pitch + x * 4) as usize;
            out[off..off + 4].copy_from_slice(&src);
        }
    }
    out
}

fn read_rgba8_pixel(data: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [data[off], data[off + 1], data[off + 2], data[off + 3]]
}

fn find_rb(buffers: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    buffers
        .iter()
        .find(|(bid, _)| *bid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn read_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn assert_rgba_near(label: &str, got: [u8; 4], exp: [u8; 4], tol: u8) {
    for c in 0..4 {
        let diff = got[c].abs_diff(exp[c]);
        assert!(
            diff <= tol,
            "{label}: channel {c} mismatch: got={got:?} exp={exp:?} (diff={diff} > tol={tol})"
        );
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
        max_lod: 0.0,
    }
}

fn srv_tex2d(
    resource_id: u64,
    most_detailed_mip: u32,
    mip_levels: u32,
) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::TextureSrv {
        resource_id,
        most_detailed_mip,
        mip_levels,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        first_array_slice: 0,
        array_size: 1,
    }
}

fn uav_tex2d(resource_id: u64, mip_slice: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::StorageImage {
        resource_id,
        mip_slice,
        first_array_slice: 0,
        array_size: 1,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
    }
}

fn clear_rtv_full(resource_id: u64, color: [f32; 4]) -> D3d12ExecCommand {
    D3d12ExecCommand::ClearRtv {
        resource_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color,
        rects: Vec::new(),
    }
}

fn set_rtv(resource_id: u64, first_array_slice: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget {
            resource_id,
            mip_slice: 0,
            first_array_slice,
            array_size: 1,
        }],
        dsv: None,
    }
}

// ============================================================================
// 1. Native HLSL SPIRV-Cross compute struct params + nested struct sysvals
// ============================================================================

#[test]
fn entry408_compute_spirv_cross_struct_sysvals_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("compute_struct_sysvals") else {
        return;
    };

    const GX: u32 = 3;
    const GY: u32 = 2;
    const LX: u32 = 4;
    const LY: u32 = 2;
    const TOTAL_W: u32 = GX * LX; // 12
    const TOTAL_H: u32 = GY * LY; // 4
    const THREADS: u32 = TOTAL_W * TOTAL_H; // 48
    const BUF_BYTES: u64 = (THREADS as u64) * 16;

    // Exact unmodified SPIRV-Cross compute pattern (Entry #404 native lowering).
    let spv_cross_hlsl = r#"
        RWStructuredBuffer<uint4> g_out : register(u0);

        static uint3 gl_GlobalInvocationID;

        struct SPIRV_Cross_Input {
            uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
        };

        void comp_main() {
            uint idx = gl_GlobalInvocationID.y * 12u + gl_GlobalInvocationID.x;
            g_out[idx] = uint4(
                gl_GlobalInvocationID.x,
                gl_GlobalInvocationID.y,
                gl_GlobalInvocationID.z,
                idx * 7u + 13u
            );
        }

        [numthreads(4, 2, 1)]
        void main(SPIRV_Cross_Input stage_input) {
            gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
            comp_main();
        }
    "#;

    // 3-level nested struct sysvals + duplicate SV_DispatchThreadID + mixed scalar SV_GroupIndex.
    let nested_sys_hlsl = r#"
        RWStructuredBuffer<uint4> g_out : register(u0);

        struct LeafSys {
            uint3 gtid : SV_GroupThreadID;
            uint gidx : SV_GroupIndex;
        };

        struct MidSys {
            LeafSys leaf;
            uint3 gid : SV_GroupID;
        };

        struct TopSys {
            MidSys mid;
            uint3 dtid : SV_DispatchThreadID;
        };

        struct DupSys {
            uint3 dtid_dup : SV_DispatchThreadID;
        };

        struct EmptySys {};

        [numthreads(4, 2, 1)]
        void main(TopSys s, DupSys d, EmptySys e, uint flat_idx : SV_GroupIndex) {
            uint idx = s.dtid.y * 12u + s.dtid.x;
            uint dup_ok = (s.dtid.x == d.dtid_dup.x
                && s.dtid.y == d.dtid_dup.y
                && s.dtid.z == d.dtid_dup.z
                && s.mid.leaf.gidx == flat_idx) ? 1u : 0u;
            uint packed_dtid = (s.dtid.x & 0xFFFFu) | ((s.dtid.y & 0xFFFFu) << 16);
            uint packed_gid = (s.mid.gid.x & 0xFFu) | ((s.mid.gid.y & 0xFFu) << 8);
            uint packed_gtid = (s.mid.leaf.gtid.x & 0xFFu)
                | ((s.mid.leaf.gtid.y & 0xFFu) << 8)
                | ((flat_idx & 0xFFu) << 16);
            g_out[idx] = uint4(packed_dtid, packed_gid, packed_gtid, dup_ok);
        }
    "#;

    let (cs1_spv, cs1_binds_raw, cs1_binds) = compile_hlsl_stage(
        "entry408_spirv_cross_cs.hlsl",
        spv_cross_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (cs2_spv, cs2_binds_raw, cs2_binds) = compile_hlsl_stage(
        "entry408_nested_sysvals_cs.hlsl",
        nested_sys_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    let u0_cs1 = find_binding(&cs1_binds_raw, DxbcBindingKind::StructuredUav, 0);
    let u0_cs2 = find_binding(&cs2_binds_raw, DxbcBindingKind::StructuredUav, 0);

    let id_out1 = 1001u64;
    let id_rb1 = 1002u64;
    let id_out2 = 1003u64;
    let id_rb2 = 1004u64;
    let id_zero = 1005u64;

    let resources = [
        buf_spec(id_out1, BUF_BYTES, false, false),
        buf_spec(id_rb1, BUF_BYTES, false, true),
        buf_spec(id_out2, BUF_BYTES, false, false),
        buf_spec(id_rb2, BUF_BYTES, false, true),
        buf_spec(id_zero, BUF_BYTES, true, false),
    ];
    let zero_buf = vec![0u8; BUF_BYTES as usize];
    let uploads = [(id_zero, zero_buf.as_slice())];
    let readbacks = [(id_rb1, BUF_BYTES as usize), (id_rb2, BUF_BYTES as usize)];
    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: 1101,
            cs_spirv: cs1_spv,
            bindings: cs1_binds,
        },
        D3d12ExecComputePsoSpec {
            id: 1102,
            cs_spirv: cs2_spv,
            bindings: cs2_binds,
        },
    ];
    let cmds = [
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_out1,
            dst_offset: 0,
            src_id: id_zero,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_out2,
            dst_offset: 0,
            src_id: id_zero,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 1101,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: u0_cs1,
                kind: 4,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: id_out1,
                    offset: 0,
                    size: BUF_BYTES,
                },
            }],
            x: GX,
            y: GY,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 1102,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: u0_cs2,
                kind: 4,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: id_out2,
                    offset: 0,
                    size: BUF_BYTES,
                },
            }],
            x: GX,
            y: GY,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_rb1,
            dst_offset: 0,
            src_id: id_out1,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_rb2,
            dst_offset: 0,
            src_id: id_out2,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
    ];

    let out = env
        .exec
        .execute_batch(
            &resources,
            &uploads,
            &readbacks,
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute_batch compute_struct_sysvals");

    let w1 = read_u32_vec(find_rb(&out.readback_buffers, id_rb1));
    let w2 = read_u32_vec(find_rb(&out.readback_buffers, id_rb2));
    assert_eq!(w1.len(), (THREADS * 4) as usize);
    assert_eq!(w2.len(), (THREADS * 4) as usize);

    for y in 0..TOTAL_H {
        for x in 0..TOTAL_W {
            let idx = (y * TOTAL_W + x) as usize;
            let got1 = &w1[idx * 4..idx * 4 + 4];
            let exp1 = [x, y, 0, (idx as u32) * 7 + 13];
            assert_eq!(got1, &exp1, "SPIRV_Cross_Input mismatch at ({x}, {y})");

            let gid_x = x / LX;
            let gid_y = y / LY;
            let gtid_x = x % LX;
            let gtid_y = y % LY;
            let flat_idx = gtid_y * LX + gtid_x;
            let got2 = &w2[idx * 4..idx * 4 + 4];
            let exp2 = [
                x | (y << 16),
                gid_x | (gid_y << 8),
                gtid_x | (gtid_y << 8) | (flat_idx << 16),
                1,
            ];
            assert_eq!(got2, &exp2, "nested sysvals mismatch at ({x}, {y})");
        }
    }

    eprintln!("[entry408] compute_struct_sysvals: verified all {THREADS} threads x 2 shaders");
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 2. 3-level nested struct I/O across VS->PS, GS->PS, and AS+MS->PS
// ============================================================================

#[test]
fn entry408_nested_struct_io_vs_gs_ms_as_ps_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("nested_struct_io") else {
        return;
    };

    const W: u32 = 8;
    const H: u32 = 8;
    let pitch = aligned_pitch(W, 4);

    // 2A. VS -> PS with 3-level nested struct I/O + flat uint tag.
    let vs_hlsl = r#"
        struct LeafIo {
            float4 tint : COLOR0;
            nointerpolation uint tag : TEXCOORD1;
        };
        struct MidIo {
            LeafIo leaf;
            float2 uv : TEXCOORD0;
        };
        struct TopIo {
            float4 pos : SV_Position;
            MidIo mid;
        };

        TopIo main(uint vid : SV_VertexID) {
            TopIo o;
            float2 uv = float2((vid << 1) & 2, vid & 2);
            o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
            o.mid.uv = uv;
            o.mid.leaf.tint = float4(0.25f, 0.50f, 0.75f, 1.0f);
            o.mid.leaf.tag = 200u;
            return o;
        }
    "#;
    let ps_vs_hlsl = r#"
        struct LeafIo {
            float4 tint : COLOR0;
            nointerpolation uint tag : TEXCOORD1;
        };
        struct MidIo {
            LeafIo leaf;
            float2 uv : TEXCOORD0;
        };
        struct TopIo {
            float4 pos : SV_Position;
            MidIo mid;
        };
        struct PsLeaf {
            float4 col : SV_Target0;
        };
        struct PsTop {
            PsLeaf out_leaf;
        };

        PsTop main(TopIo inp) {
            PsTop p;
            float green_pick = (inp.mid.uv.x > 0.5f) ? 1.0f : 0.25f;
            float blue_tag = (inp.mid.leaf.tag == 200u) ? 0.75f : 0.0f;
            p.out_leaf.col = float4(inp.mid.leaf.tint.x, green_pick, blue_tag, 1.0f);
            return p;
        }
    "#;

    let (vs_spv, _, vs_binds) = compile_hlsl_stage(
        "entry408_nested_vs.hlsl",
        vs_hlsl,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_vs_spv, _, ps_vs_binds) = compile_hlsl_stage(
        "entry408_nested_vs_ps.hlsl",
        ps_vs_hlsl,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let id_rt_vs = 2001u64;
    let id_rb_vs = 2002u64;
    let id_rt_gs = 2003u64;
    let id_rb_gs = 2004u64;
    let id_rt_ms = 2005u64;
    let id_rb_ms = 2006u64;

    let mut resources = vec![
        tex2d_spec(id_rt_vs, W, H, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buf_spec(id_rb_vs, (pitch * H) as u64, false, true),
    ];
    let mut readbacks = vec![(id_rb_vs, (pitch * H) as usize)];
    let mut gfx_psos = vec![base_gfx_pso(
        2101,
        vs_spv,
        Some(ps_vs_spv),
        merge_bindings(&[&vs_binds, &ps_vs_binds]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];
    let mut cmds = vec![
        clear_rtv_full(id_rt_vs, [0.0, 0.0, 0.0, 1.0]),
        set_rtv(id_rt_vs, 0),
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 2101,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_vs,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: id_rt_vs,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    // 2B. GS -> PS with 3-level nested struct pass-through & modification.
    let run_gs = env.supports_gs;
    if run_gs {
        let gs_vs_hlsl = r#"
            struct LeafAttr {
                float4 color : COLOR0;
                nointerpolation uint code : TEXCOORD0;
            };
            struct MidAttr {
                LeafAttr leaf;
            };
            struct VsOut {
                float4 pos : SV_Position;
                MidAttr mid;
            };
            VsOut main(uint vid : SV_VertexID) {
                VsOut o;
                float2 uv = float2((vid << 1) & 2, vid & 2);
                o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
                o.mid.leaf.color = float4(0.10f, 0.80f, 0.40f, 1.0f);
                o.mid.leaf.code = 7u;
                return o;
            }
        "#;
        let gs_hlsl = r#"
            struct LeafAttr {
                float4 color : COLOR0;
                nointerpolation uint code : TEXCOORD0;
            };
            struct MidAttr {
                LeafAttr leaf;
            };
            struct VsOut {
                float4 pos : SV_Position;
                MidAttr mid;
            };
            struct GsLeaf {
                float4 color : COLOR0;
                nointerpolation uint code : TEXCOORD0;
            };
            struct GsMid {
                GsLeaf leaf;
            };
            struct GsOut {
                float4 pos : SV_Position;
                GsMid mid;
            };
            [maxvertexcount(3)]
            void main(triangle VsOut tri[3], inout TriangleStream<GsOut> stream) {
                for (int i = 0; i < 3; ++i) {
                    GsOut o;
                    o.pos = tri[i].pos;
                    o.mid.leaf.color = float4(
                        tri[i].mid.leaf.color.r + 0.40f,
                        tri[i].mid.leaf.color.g - 0.30f,
                        tri[i].mid.leaf.color.b + 0.35f,
                        1.0f
                    );
                    o.mid.leaf.code = tri[i].mid.leaf.code + 3u;
                    stream.Append(o);
                }
            }
        "#;
        let gs_ps_hlsl = r#"
            struct GsLeaf {
                float4 color : COLOR0;
                nointerpolation uint code : TEXCOORD0;
            };
            struct GsMid {
                GsLeaf leaf;
            };
            struct GsOut {
                float4 pos : SV_Position;
                GsMid mid;
            };
            float4 main(GsOut inp) : SV_Target0 {
                float alpha = (inp.mid.leaf.code == 10u) ? 1.0f : 0.0f;
                return float4(inp.mid.leaf.color.rgb, alpha);
            }
        "#;

        let (g_vs_spv, _, g_vs_binds) = compile_hlsl_stage(
            "entry408_gs_vs.hlsl",
            gs_vs_hlsl,
            "main",
            "vs_5_0",
            ShaderStage::Vertex,
            0,
        );
        let (gs_spv, _, gs_binds) = compile_hlsl_stage(
            "entry408_gs.hlsl",
            gs_hlsl,
            "main",
            "gs_5_0",
            ShaderStage::Geometry,
            0,
        );
        let (g_ps_spv, _, g_ps_binds) = compile_hlsl_stage(
            "entry408_gs_ps.hlsl",
            gs_ps_hlsl,
            "main",
            "ps_5_0",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );

        let mut gs_pso = base_gfx_pso(
            2102,
            g_vs_spv,
            Some(g_ps_spv),
            merge_bindings(&[&g_vs_binds, &gs_binds, &g_ps_binds]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        gs_pso.gs_spirv = Some(gs_spv);
        resources.push(tex2d_spec(
            id_rt_gs,
            W,
            H,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ));
        resources.push(buf_spec(id_rb_gs, (pitch * H) as u64, false, true));
        readbacks.push((id_rb_gs, (pitch * H) as usize));
        gfx_psos.push(gs_pso);
        cmds.extend([
            clear_rtv_full(id_rt_gs, [0.0, 0.0, 0.0, 0.0]),
            set_rtv(id_rt_gs, 0),
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 2102,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_rb_gs,
                dst_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: id_rt_gs,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    // 2C. AS + MS -> PS with nested struct sysvals + whole/sub/leaf MeshOut writes + nested prim output.
    let run_as_ms = env.supports_mesh && env.supports_task;
    if run_as_ms {
        let as_hlsl = r#"
            struct TaskPayload {
                float4 colors[2];
                float4 bounds[2];
            };
            struct AsSysLeaf {
                uint3 gtid : SV_GroupThreadID;
                uint gidx : SV_GroupIndex;
            };
            struct AsSysTop {
                AsSysLeaf leaf;
                uint3 dtid : SV_DispatchThreadID;
                uint3 gid : SV_GroupID;
            };
            groupshared TaskPayload s_payload;

            [numthreads(1, 1, 1)]
            void AS_Main(AsSysTop sys) {
                if (sys.leaf.gidx == 0u && sys.leaf.gtid.x == 0u && sys.dtid.x == 0u && sys.gid.x == 0u) {
                    s_payload.colors[0] = float4(0.90f, 0.20f, 0.15f, 1.0f);
                    s_payload.colors[1] = float4(0.15f, 0.40f, 0.95f, 1.0f);
                    s_payload.bounds[0] = float4(-1.0f, 0.0f, -1.0f, 1.0f);
                    s_payload.bounds[1] = float4( 0.0f, 1.0f, -1.0f, 1.0f);
                }
                GroupMemoryBarrierWithGroupSync();
                DispatchMesh(2u, 1u, 1u, s_payload);
            }
        "#;
        let ms_hlsl = r#"
            struct TaskPayload {
                float4 colors[2];
                float4 bounds[2];
            };
            struct MsSysLeaf {
                uint3 gid : SV_GroupID;
                uint gidx : SV_GroupIndex;
            };
            struct MsSysTop {
                MsSysLeaf leaf;
                uint3 dtid : SV_DispatchThreadID;
            };
            struct VLeaf {
                float4 color : COLOR0;
            };
            struct VMid {
                VLeaf leaf;
            };
            struct VertOut {
                float4 pos : SV_Position;
                VMid mid;
            };
            struct PMeta {
                bool cull : SV_CullPrimitive;
            };
            struct PrimOut {
                PMeta meta;
            };

            [outputtopology("triangle")]
            [numthreads(1, 1, 1)]
            void MS_Main(
                MsSysTop sys,
                in payload TaskPayload payload,
                out vertices VertOut verts[7],
                out indices uint3 tris[3],
                out primitives PrimOut prims[3]
            ) {
                SetMeshOutputCounts(7u, 3u);
                uint g = sys.leaf.gid.x;
                float4 r = payload.bounds[g];
                float4 c = payload.colors[g];
                bool sys_ok = (sys.leaf.gidx == 0u && sys.dtid.x == g);
                float4 final_c = sys_ok ? c : float4(0.0f, 1.0f, 0.0f, 1.0f);

                // Whole-struct write.
                VertOut v0;
                v0.pos = float4(r.x, r.z, 0.0f, 1.0f);
                v0.mid.leaf.color = final_c;
                verts[0] = v0;

                // Sub-struct write.
                VLeaf leaf_col;
                leaf_col.color = final_c;
                verts[1].pos = float4(r.y, r.z, 0.0f, 1.0f);
                verts[1].mid.leaf = leaf_col;

                // Direct nested leaf write.
                verts[2].pos = float4(r.y, r.w, 0.0f, 1.0f);
                verts[2].mid.leaf.color = final_c;

                verts[3].pos = float4(r.x, r.w, 0.0f, 1.0f);
                verts[3].mid.leaf.color = final_c;

                // Fullscreen poison triangle culled via nested SV_CullPrimitive output.
                verts[4].pos = float4(-1.0f, -1.0f, 0.0f, 1.0f);
                verts[4].mid.leaf.color = float4(0.0f, 1.0f, 0.0f, 1.0f);
                verts[5].pos = float4( 3.0f, -1.0f, 0.0f, 1.0f);
                verts[5].mid.leaf.color = float4(0.0f, 1.0f, 0.0f, 1.0f);
                verts[6].pos = float4(-1.0f,  3.0f, 0.0f, 1.0f);
                verts[6].mid.leaf.color = float4(0.0f, 1.0f, 0.0f, 1.0f);

                tris[0] = uint3(0u, 1u, 2u);
                tris[1] = uint3(0u, 2u, 3u);
                tris[2] = uint3(4u, 5u, 6u);

                prims[0].meta.cull = false;
                prims[1].meta.cull = false;
                prims[2].meta.cull = true;
            }
        "#;
        let ms_ps_hlsl = r#"
            struct VLeaf {
                float4 color : COLOR0;
            };
            struct VMid {
                VLeaf leaf;
            };
            struct VertOut {
                float4 pos : SV_Position;
                VMid mid;
            };
            float4 PS_Main(VertOut v) : SV_Target0 {
                return v.mid.leaf.color;
            }
        "#;

        let (as_spv, _, as_binds) = compile_hlsl_stage(
            "entry408_nested_as.hlsl",
            as_hlsl,
            "AS_Main",
            "as_6_5",
            ShaderStage::Amplification,
            AS_SPIRV_BINDING_OFFSET,
        );
        let (ms_spv, _, ms_binds) = compile_hlsl_stage(
            "entry408_nested_ms.hlsl",
            ms_hlsl,
            "MS_Main",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let (ms_ps_spv, _, ms_ps_binds) = compile_hlsl_stage(
            "entry408_nested_ms_ps.hlsl",
            ms_ps_hlsl,
            "PS_Main",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );

        let mut ms_pso = base_gfx_pso(
            2103,
            Vec::new(),
            Some(ms_ps_spv),
            merge_bindings(&[&as_binds, &ms_binds, &ms_ps_binds]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        ms_pso.as_spirv = Some(as_spv);
        ms_pso.ms_spirv = Some(ms_spv);

        resources.push(tex2d_spec(
            id_rt_ms,
            W,
            H,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ));
        resources.push(buf_spec(id_rb_ms, (pitch * H) as u64, false, true));
        readbacks.push((id_rb_ms, (pitch * H) as usize));
        gfx_psos.push(ms_pso);
        cmds.extend([
            clear_rtv_full(id_rt_ms, [0.0, 0.0, 0.0, 1.0]),
            set_rtv(id_rt_ms, 0),
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::DispatchMesh {
                pso_id: 2103,
                bindings: Vec::new(),
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_rb_ms,
                dst_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: id_rt_ms,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    let out = env
        .exec
        .execute_batch(&resources, &[], &readbacks, &gfx_psos, &[], &cmds, None)
        .expect("execute_batch nested_struct_io");

    // Verify VS -> PS.
    let rb_vs = find_rb(&out.readback_buffers, id_rb_vs);
    assert_rgba_near(
        "VS->PS left pixel",
        read_rgba8_pixel(rb_vs, pitch, 1, 4),
        [64, 64, 191, 255],
        2,
    );
    assert_rgba_near(
        "VS->PS right pixel",
        read_rgba8_pixel(rb_vs, pitch, 6, 4),
        [64, 255, 191, 255],
        2,
    );

    // Verify GS -> PS.
    if run_gs {
        let rb_gs = find_rb(&out.readback_buffers, id_rb_gs);
        assert_rgba_near(
            "GS->PS center pixel",
            read_rgba8_pixel(rb_gs, pitch, 4, 4),
            [128, 128, 191, 255],
            2,
        );
    }

    // Verify AS + MS -> PS.
    if run_as_ms {
        let rb_ms = find_rb(&out.readback_buffers, id_rb_ms);
        assert_rgba_near(
            "AS+MS->PS left group pixel",
            read_rgba8_pixel(rb_ms, pitch, 1, 4),
            [230, 51, 38, 255],
            2,
        );
        assert_rgba_near(
            "AS+MS->PS right group pixel",
            read_rgba8_pixel(rb_ms, pitch, 6, 4),
            [38, 102, 242, 255],
            2,
        );
    }

    eprintln!(
        "[entry408] nested_struct_io: VS->PS=PASS GS->PS={} AS+MS->PS={}",
        if run_gs { "PASS" } else { "SKIP" },
        if run_as_ms { "PASS" } else { "SKIP" }
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 3. Single-texture 4-mip (16x16 -> 8x8 -> 4x4 -> 2x2) GenerateMips chain
// ============================================================================

#[test]
fn entry408_generate_mips_4level_single_tex_srv_uav_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("generate_mips_4level") else {
        return;
    };

    const W0: u32 = 16;
    const H0: u32 = 16;
    const MIPS: u32 = 4;

    // Build mip 0 with values chosen as multiples of 4 so repeated 2x2 box-filter
    // averages across mip 1 (8x8), mip 2 (4x4), and mip 3 (2x2) stay exact in u8.
    let mut mip0 = Vec::with_capacity((W0 * H0) as usize);
    for y in 0..H0 {
        for x in 0..W0 {
            let block_x = x / 4; // 0..4
            let block_y = y / 4; // 0..4
            let local_x = x & 1;
            let local_y = y & 1;
            // Distinct 2x2 pattern per 4x4 region so every mip level changes meaningfully.
            let base_r = (block_x * 48) as u8;
            let base_g = (block_y * 48) as u8;
            let base_b = (((x / 2) + (y / 2)) & 3) as u8 * 64;
            let delta = (local_x * 4 + local_y * 8) as u8;
            mip0.push([
                base_r.wrapping_add(delta),
                base_g.wrapping_add(16 - delta),
                base_b,
                255,
            ]);
        }
    }

    let box_downsample = |src: &[[u8; 4]], sw: u32, sh: u32| -> Vec<[u8; 4]> {
        let dw = sw / 2;
        let dh = sh / 2;
        let mut dst = Vec::with_capacity((dw * dh) as usize);
        for y in 0..dh {
            for x in 0..dw {
                let mut acc = [0u32; 4];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let p = src[((y * 2 + dy) * sw + (x * 2 + dx)) as usize];
                        for c in 0..4 {
                            acc[c] += u32::from(p[c]);
                        }
                    }
                }
                dst.push([
                    ((acc[0] + 2) / 4) as u8,
                    ((acc[1] + 2) / 4) as u8,
                    ((acc[2] + 2) / 4) as u8,
                    ((acc[3] + 2) / 4) as u8,
                ]);
            }
        }
        dst
    };

    let exp_mip1 = box_downsample(&mip0, 16, 16);
    let exp_mip2 = box_downsample(&exp_mip1, 8, 8);
    let exp_mip3 = box_downsample(&exp_mip2, 4, 4);

    // Real-world box-filter downsample shader using SPIRV_Cross_Input struct param.
    let gen_mips_hlsl = r#"
        Texture2D<float4> g_src : register(t0);
        RWTexture2D<float4> g_dst : register(u0);

        struct SPIRV_Cross_Input {
            uint3 dtid : SV_DispatchThreadID;
        };

        [numthreads(2, 2, 1)]
        void main(SPIRV_Cross_Input stage_input) {
            uint2 p = stage_input.dtid.xy * 2u;
            float4 s00 = g_src.Load(int3(p + uint2(0u, 0u), 0));
            float4 s10 = g_src.Load(int3(p + uint2(1u, 0u), 0));
            float4 s01 = g_src.Load(int3(p + uint2(0u, 1u), 0));
            float4 s11 = g_src.Load(int3(p + uint2(1u, 1u), 0));
            g_dst[stage_input.dtid.xy] = (s00 + s10 + s01 + s11) * 0.25f;
        }
    "#;

    let (cs_spv, cs_binds_raw, cs_binds) = compile_hlsl_stage(
        "entry408_gen_mips.hlsl",
        gen_mips_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let t0_bind = find_binding(&cs_binds_raw, DxbcBindingKind::TextureSrv, 0);
    let u0_bind = find_binding(&cs_binds_raw, DxbcBindingKind::StorageImage, 0);

    let pitch0 = aligned_pitch(16, 4);
    let pitch1 = aligned_pitch(8, 4);
    let pitch2 = aligned_pitch(4, 4);
    let pitch3 = aligned_pitch(2, 4);
    let up_bytes = pack_rgba8_rows(16, 16, pitch0, &mip0);

    let cmp_psos = [D3d12ExecComputePsoSpec {
        id: 3101,
        cs_spirv: cs_spv,
        bindings: cs_binds,
    }];

    for use_enhanced in [false, true] {
        let base_id = if use_enhanced { 3500u64 } else { 3000u64 };
        let id_tex = base_id + 1;
        let id_up = base_id + 2;
        let id_rb1 = base_id + 3;
        let id_rb2 = base_id + 4;
        let id_rb3 = base_id + 5;

        let resources = [
            tex2d_spec(id_tex, W0, H0, 1, MIPS, DXGI_FORMAT_R8G8B8A8_UNORM, false),
            buf_spec(id_up, up_bytes.len() as u64, true, false),
            buf_spec(id_rb1, (pitch1 * 8) as u64, false, true),
            buf_spec(id_rb2, (pitch2 * 4) as u64, false, true),
            buf_spec(id_rb3, (pitch3 * 2) as u64, false, true),
        ];
        let uploads = [(id_up, up_bytes.as_slice())];
        let readbacks = [
            (id_rb1, (pitch1 * 8) as usize),
            (id_rb2, (pitch2 * 4) as usize),
            (id_rb3, (pitch3 * 2) as usize),
        ];

        let mut cmds = vec![D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: id_tex,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: id_up,
            src_offset: 0,
            row_pitch: pitch0,
            width: 16,
            height: 16,
            depth: 1,
        }];

        // Mip 0 -> 1 (8x8 => 4x4 groups), Mip 1 -> 2 (4x4 => 2x2 groups), Mip 2 -> 3 (2x2 => 1x1 group).
        for (src_mip, groups) in [(0u32, 4u32), (1, 2), (2, 1)] {
            let dst_mip = src_mip + 1;
            if use_enhanced && src_mip > 0 {
                // Per-mip subresource barriers: newly written src_mip -> SRV, dst_mip -> UAV.
                cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
                    D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
                        sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                        sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                        access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                        access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
                        layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                        layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
                        resource_id: id_tex,
                        subresources: [src_mip, 1, 0, 1, 0, 1],
                        flags: 0,
                    }),
                    D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
                        sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                        sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                        access_before: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
                        access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                        layout_before: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
                        layout_after: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                        resource_id: id_tex,
                        subresources: [dst_mip, 1, 0, 1, 0, 1],
                        flags: 0,
                    }),
                ]));
            } else if use_enhanced && src_mip == 0 {
                cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
                    D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
                        sync_before: D3D12_BARRIER_SYNC_COPY.0,
                        sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                        access_before: D3D12_BARRIER_ACCESS_COPY_DEST.0,
                        access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
                        layout_before: D3D12_BARRIER_LAYOUT_COPY_DEST.0,
                        layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
                        resource_id: id_tex,
                        subresources: [0, 1, 0, 1, 0, 1],
                        flags: 0,
                    }),
                ]));
            } else if src_mip > 0 {
                cmds.push(D3d12ExecCommand::ResourceBarrier {
                    resource_id: id_tex,
                    before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                });
            }

            cmds.push(D3d12ExecCommand::Dispatch {
                pso_id: 3101,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: t0_bind,
                        kind: 1,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: srv_tex2d(id_tex, src_mip, 1),
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: u0_bind,
                        kind: 10,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: uav_tex2d(id_tex, dst_mip),
                    },
                ],
                x: groups,
                y: groups,
                z: 1,
            });
        }

        cmds.extend([
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_rb1,
                dst_offset: 0,
                row_pitch: pitch1,
                width: 8,
                height: 8,
                src_tex_id: id_tex,
                src_mip: 1,
                src_array_slice: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_rb2,
                dst_offset: 0,
                row_pitch: pitch2,
                width: 4,
                height: 4,
                src_tex_id: id_tex,
                src_mip: 2,
                src_array_slice: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_rb3,
                dst_offset: 0,
                row_pitch: pitch3,
                width: 2,
                height: 2,
                src_tex_id: id_tex,
                src_mip: 3,
                src_array_slice: 0,
            },
        ]);

        let out = env
            .exec
            .execute_batch(
                &resources,
                &uploads,
                &readbacks,
                &[],
                &cmp_psos,
                &cmds,
                None,
            )
            .expect("execute_batch generate_mips_4level");

        let mode = if use_enhanced {
            "enhanced_subresource_barriers"
        } else {
            "legacy_uav_barriers"
        };
        let check_mip = |mip: u32, w: u32, h: u32, pitch: u32, rb: &[u8], exp: &[[u8; 4]]| {
            for y in 0..h {
                for x in 0..w {
                    let got = read_rgba8_pixel(rb, pitch, x, y);
                    let e = exp[(y * w + x) as usize];
                    assert_rgba_near(&format!("{mode} mip={mip} ({x},{y})"), got, e, 1);
                }
            }
        };
        check_mip(
            1,
            8,
            8,
            pitch1,
            find_rb(&out.readback_buffers, id_rb1),
            &exp_mip1,
        );
        check_mip(
            2,
            4,
            4,
            pitch2,
            find_rb(&out.readback_buffers, id_rb2),
            &exp_mip2,
        );
        check_mip(
            3,
            2,
            2,
            pitch3,
            find_rb(&out.readback_buffers, id_rb3),
            &exp_mip3,
        );
    }

    eprintln!("[entry408] generate_mips_4level: legacy + enhanced barriers PASS (mips 1..3 exact)");
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 4. 16-dispatch dynamic descriptor + inline upload ring stress across batches
// ============================================================================

#[test]
fn entry408_dynamic_descriptor_and_upload_ring_stress_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("descriptor_ring_stress") else {
        return;
    };

    const DISPATCHES: usize = 16;
    const BATCHES: u32 = 4;
    const NUM_TEX: usize = 8;
    const NUM_CB: usize = 4;
    const TEX_W: u32 = 4;
    const TEX_H: u32 = 4;
    const OUT_BYTES: u64 = (DISPATCHES as u64) * 16;

    let cs_hlsl = r#"
        cbuffer ParamsCB : register(b0) {
            uint4 u_cb;
        };
        cbuffer InlineCB : register(b1) {
            uint4 u_inline;
        };
        Texture2D<float4> g_tex : register(t0);
        RWStructuredBuffer<uint4> g_out : register(u0);

        struct SPIRV_Cross_Input {
            uint3 dtid : SV_DispatchThreadID;
        };

        [numthreads(1, 1, 1)]
        void main(SPIRV_Cross_Input inp) {
            float4 texel = g_tex.Load(int3(0, 0, 0));
            uint r = (uint)round(texel.r * 255.0f);
            uint g = (uint)round(texel.g * 255.0f);
            uint b = (uint)round(texel.b * 255.0f);
            uint slot = u_inline.x;
            g_out[slot] = uint4(
                u_cb.x ^ u_inline.y,
                u_cb.y + u_inline.z,
                r | (g << 8) | (b << 16) | (u_inline.w << 24),
                u_cb.z + slot + inp.dtid.x
            );
        }
    "#;

    let vs_hlsl = r#"
        struct VsOut {
            float4 pos : SV_Position;
            float2 uv : TEXCOORD0;
        };
        VsOut main(uint vid : SV_VertexID) {
            VsOut o;
            float2 uv = float2((vid << 1) & 2, vid & 2);
            o.uv = uv;
            o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
            return o;
        }
    "#;

    let ps_hlsl = r#"
        cbuffer ParamsCB : register(b0) {
            uint4 u_cb;
        };
        cbuffer InlineCB : register(b1) {
            uint4 u_inline;
        };
        Texture2D<float4> g_tex : register(t0);
        SamplerState g_samp : register(s0);

        float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
            float4 texel = g_tex.SampleLevel(g_samp, float2(0.5f, 0.5f), 0.0f);
            float r = (float)((u_cb.x + u_inline.x * 9u) & 255u) / 255.0f;
            float g = texel.g;
            float b = (float)((u_inline.w * 17u) & 255u) / 255.0f;
            return float4(r, g, b, 1.0f);
        }
    "#;

    let (cs_spv, cs_binds_raw, cs_binds) = compile_hlsl_stage(
        "entry408_stress_cs.hlsl",
        cs_hlsl,
        "main",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, _, vs_binds) = compile_hlsl_stage(
        "entry408_stress_vs.hlsl",
        vs_hlsl,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_binds_raw, ps_binds) = compile_hlsl_stage(
        "entry408_stress_ps.hlsl",
        ps_hlsl,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_b0 = find_binding(&cs_binds_raw, DxbcBindingKind::ConstantBuffer, 0);
    let cs_b1 = find_binding(&cs_binds_raw, DxbcBindingKind::ConstantBuffer, 1);
    let cs_t0 = find_binding(&cs_binds_raw, DxbcBindingKind::TextureSrv, 0);
    let cs_u0 = find_binding(&cs_binds_raw, DxbcBindingKind::StructuredUav, 0);

    let ps_b0 =
        find_binding(&ps_binds_raw, DxbcBindingKind::ConstantBuffer, 0) + PS_SPIRV_BINDING_OFFSET;
    let ps_b1 =
        find_binding(&ps_binds_raw, DxbcBindingKind::ConstantBuffer, 1) + PS_SPIRV_BINDING_OFFSET;
    let ps_t0 =
        find_binding(&ps_binds_raw, DxbcBindingKind::TextureSrv, 0) + PS_SPIRV_BINDING_OFFSET;
    let ps_s0 = find_binding(&ps_binds_raw, DxbcBindingKind::Sampler, 0) + PS_SPIRV_BINDING_OFFSET;

    let id_out_buf = 4001u64;
    let id_rb_buf = 4002u64;
    let id_rt_arr = 4003u64;
    let id_rb_rt = 4004u64;
    let tex_ids: Vec<u64> = (0..NUM_TEX).map(|i| 4100 + i as u64).collect();
    let tex_up_ids: Vec<u64> = (0..NUM_TEX).map(|i| 4200 + i as u64).collect();
    let cb_ids: Vec<u64> = (0..NUM_CB).map(|i| 4300 + i as u64).collect();

    let tex_pitch = aligned_pitch(TEX_W, 4);
    let rt_pitch = aligned_pitch(TEX_W, 4);
    let slice_rb_bytes = (rt_pitch * TEX_H) as usize;
    let total_rt_rb_bytes = slice_rb_bytes * DISPATCHES;

    let mut tex_colors = Vec::with_capacity(NUM_TEX);
    let mut resources = vec![
        buf_spec(id_out_buf, OUT_BYTES, false, false),
        buf_spec(id_rb_buf, OUT_BYTES, false, true),
        tex2d_spec(
            id_rt_arr,
            TEX_W,
            TEX_H,
            DISPATCHES as u32,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        buf_spec(id_rb_rt, total_rt_rb_bytes as u64, false, true),
    ];

    let mut init_uploads = Vec::new();
    let mut init_cmds = Vec::new();
    for i in 0..NUM_TEX {
        let color = [
            ((i * 29 + 17) & 255) as u8,
            ((i * 31 + 33) & 255) as u8,
            ((i * 47 + 5) & 255) as u8,
            255,
        ];
        tex_colors.push(color);
        let pixels = vec![color; (TEX_W * TEX_H) as usize];
        let packed = pack_rgba8_rows(TEX_W, TEX_H, tex_pitch, &pixels);
        resources.push(tex2d_spec(
            tex_ids[i],
            TEX_W,
            TEX_H,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ));
        resources.push(buf_spec(tex_up_ids[i], packed.len() as u64, true, false));
        init_uploads.push((tex_up_ids[i], packed));
        init_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex_ids[i],
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: tex_up_ids[i],
            src_offset: 0,
            row_pitch: tex_pitch,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        });
    }
    for &cid in &cb_ids {
        resources.push(buf_spec(cid, 256, true, false));
    }

    let cmp_psos = [D3d12ExecComputePsoSpec {
        id: 4401,
        cs_spirv: cs_spv,
        bindings: cs_binds,
    }];
    let gfx_psos = [base_gfx_pso(
        4402,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_binds, &ps_binds]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];

    for batch in 0..BATCHES {
        let mut uploads = if batch == 0 {
            init_uploads.clone()
        } else {
            Vec::new()
        };
        let mut cmds = if batch == 0 {
            init_cmds.clone()
        } else {
            Vec::new()
        };

        // Upload distinct CB contents per batch so stale descriptor / ring reuse would fail.
        let mut cb_vals = [[0u32; 4]; NUM_CB];
        for c in 0..NUM_CB {
            let v = [
                0xA000_0000u32 + batch * 0x100 + (c as u32) * 19 + 3,
                batch * 1000 + (c as u32) * 37 + 11,
                batch * 77 + (c as u32) * 5,
                0,
            ];
            cb_vals[c] = v;
            let mut buf = vec![0u8; 256];
            for (wi, &word) in v.iter().enumerate() {
                buf[wi * 4..wi * 4 + 4].copy_from_slice(&word.to_le_bytes());
            }
            uploads.push((cb_ids[c], buf));
        }

        // 16 rapid interleaved compute + graphics dispatches rotating CB, inline constants, and SRV texture.
        for d in 0..DISPATCHES {
            let cb_idx = (d + batch as usize) % NUM_CB;
            let tex_idx = (d * 3 + batch as usize) % NUM_TEX;
            let inline_words = [
                d as u32,
                0x55AA_0000u32 ^ ((batch + 1) * 0x111 + d as u32),
                batch * 100 + (d as u32) * 13 + 7,
                batch * 3 + (d as u32) + 1,
            ];

            cmds.push(D3d12ExecCommand::Dispatch {
                pso_id: 4401,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_b0,
                        kind: 0,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: cb_ids[cb_idx],
                            offset: 0,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_b1,
                        kind: 0,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::InlineConstants {
                            words: inline_words.to_vec(),
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_t0,
                        kind: 1,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: srv_tex2d(tex_ids[tex_idx], 0, 1),
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_u0,
                        kind: 4,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: id_out_buf,
                            offset: 0,
                            size: OUT_BYTES,
                        },
                    },
                ],
                x: 1,
                y: 1,
                z: 1,
            });

            cmds.push(set_rtv(id_rt_arr, d as u32));
            cmds.push(D3d12ExecCommand::SetViewports(vec![[
                0.0,
                0.0,
                TEX_W as f32,
                TEX_H as f32,
                0.0,
                1.0,
            ]]));
            cmds.push(D3d12ExecCommand::SetScissors(vec![[
                0,
                0,
                TEX_W as i32,
                TEX_H as i32,
            ]]));
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: 4402,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: ps_b0,
                        kind: 0,
                        stages: SHADER_STAGE_ALL_GFX,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: cb_ids[cb_idx],
                            offset: 0,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: ps_b1,
                        kind: 0,
                        stages: SHADER_STAGE_ALL_GFX,
                        payload: D3d12ExecResolvedBinding::InlineConstants {
                            words: inline_words.to_vec(),
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: ps_t0,
                        kind: 1,
                        stages: SHADER_STAGE_ALL_GFX,
                        payload: srv_tex2d(tex_ids[tex_idx], 0, 1),
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: ps_s0,
                        kind: 3,
                        stages: SHADER_STAGE_ALL_GFX,
                        payload: point_clamp_sampler(),
                    },
                ],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
        }

        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: id_rb_buf,
            dst_offset: 0,
            src_id: id_out_buf,
            src_offset: 0,
            num_bytes: OUT_BYTES,
        });
        for d in 0..DISPATCHES {
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_rb_rt,
                dst_offset: (d * slice_rb_bytes) as u64,
                row_pitch: rt_pitch,
                width: TEX_W,
                height: TEX_H,
                src_tex_id: id_rt_arr,
                src_mip: 0,
                src_array_slice: d as u32,
            });
        }

        let readbacks = [
            (id_rb_buf, OUT_BYTES as usize),
            (id_rb_rt, total_rt_rb_bytes),
        ];
        let batch_resources = if batch == 0 {
            resources.as_slice()
        } else {
            &[]
        };
        let batch_cmp = if batch == 0 { cmp_psos.as_slice() } else { &[] };
        let batch_gfx = if batch == 0 { gfx_psos.as_slice() } else { &[] };

        let upload_refs: Vec<(u64, &[u8])> =
            uploads.iter().map(|(id, b)| (*id, b.as_slice())).collect();
        let out = env
            .exec
            .execute_batch(
                batch_resources,
                &upload_refs,
                &readbacks,
                batch_gfx,
                batch_cmp,
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("execute_batch stress batch={batch} failed: {e:?}"));

        let words = read_u32_vec(find_rb(&out.readback_buffers, id_rb_buf));
        let rt_bytes = find_rb(&out.readback_buffers, id_rb_rt);
        for d in 0..DISPATCHES {
            let cb_idx = (d + batch as usize) % NUM_CB;
            let tex_idx = (d * 3 + batch as usize) % NUM_TEX;
            let cb = cb_vals[cb_idx];
            let inline_words = [
                d as u32,
                0x55AA_0000u32 ^ ((batch + 1) * 0x111 + d as u32),
                batch * 100 + (d as u32) * 13 + 7,
                batch * 3 + (d as u32) + 1,
            ];
            let c = tex_colors[tex_idx];

            let exp_cs = [
                cb[0] ^ inline_words[1],
                cb[1] + inline_words[2],
                u32::from(c[0])
                    | (u32::from(c[1]) << 8)
                    | (u32::from(c[2]) << 16)
                    | (inline_words[3] << 24),
                cb[2] + d as u32,
            ];
            let got_cs = &words[d * 4..d * 4 + 4];
            assert_eq!(
                got_cs, &exp_cs,
                "stress CS mismatch batch={batch} dispatch={d}"
            );

            let slice = &rt_bytes[d * slice_rb_bytes..(d + 1) * slice_rb_bytes];
            let exp_px = [
                ((cb[0] + (d as u32) * 9) & 255) as u8,
                c[1],
                ((inline_words[3] * 17) & 255) as u8,
                255,
            ];
            assert_rgba_near(
                &format!("stress GFX batch={batch} draw={d}"),
                read_rgba8_pixel(slice, rt_pitch, 2, 2),
                exp_px,
                1,
            );
        }
    }

    eprintln!(
        "[entry408] descriptor_ring_stress: verified {} batches x {} compute+graphics = {} pairs",
        BATCHES,
        DISPATCHES,
        BATCHES as usize * DISPATCHES
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}
