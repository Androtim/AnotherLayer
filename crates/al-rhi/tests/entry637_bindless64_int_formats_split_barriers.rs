//! Entry #637: Live dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. 64-texture descriptor table (`Texture2D<float4> gTex[64]` in one `CBV_SRV_UAV` heap):
//!    upload 64 distinct solid-colored `4x4` `RGBA8_UNORM` textures, render an `8x8` tile mosaic
//!    (`64x64` RT) sampling every single one of all 64 textures dynamically by tile index, read
//!    back, and verify 64/64 exact RGBA tile matches.
//! 2. Integer and signed texture formats (`R32G32B32A32_UINT`, `R16G16_SINT`, `R8G8B8A8_SNORM`):
//!    render exact bit patterns (`[0xDEAD_BEEF, 0xCAFE_BABE, 0x1234_5678, 0x9ABC_DEF0]` into
//!    `RGBA32_UINT`, `[-12345, 23456]` into `RG16_SINT`, and `[-0.5, 0.5, -1.0, 1.0]` into
//!    `RGBA8_SNORM`), load them in a second compute pass and read back directly via
//!    `CopyTextureToBuffer`, verifying zero clamping, sign corruption, or bit loss.
//! 3. Split-barrier (`BEGIN_ONLY` + `END_ONLY` via `D3D12_BARRIER_SYNC_SPLIT`) compute-to-graphics
//!    resource transition: dispatch a compute shader filling an `RWTexture2D`, issue the begin
//!    split barrier, run unrelated compute work writing marker words into a separate buffer, issue
//!    the end split barrier, sample the texture in graphics into a `64x64` RT, read back both
//!    outputs, and verify exact RGBA readback and zero teardown leaks.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecEnhancedBarrier,
    D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::enhanced_barriers::{
    D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_PIXEL_SHADING,
    D3D12_BARRIER_SYNC_SPLIT, D3D12_TEXTURE_BARRIER_FLAG_NONE,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_SNORM: u32 = 31;
const DXGI_FORMAT_R16G16_SINT: u32 = 38;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const FULLSCREEN_TRI_VS: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid << 1) & 2, vid & 2);
    return float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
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
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry637")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry637_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, String, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry637 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let name = info.device_name.clone();
    eprintln!(
        "[entry637] {label}: adapter=`{name}` vendor=0x{:04x} device=0x{:04x} discrete={}",
        info.vendor_id, info.device_id, info.is_discrete
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, name, cache_dir))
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
    let (opt, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
        .spirv_binding
}

const fn aligned_pitch(row_bytes: u32) -> u32 {
    let a = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    row_bytes.div_ceil(a) * a
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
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
    mip_levels: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels,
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
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = rtv_format;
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
        depth_func: D3D12_COMPARISON_FUNC_ALWAYS,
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
        dst_blend: [D3D12_BLEND_ZERO; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [D3D12_BLEND_ZERO; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts: 1,
        rtv_formats,
        dsv_format: 0,
    }
}

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: 0, // MIN_MAG_MIP_POINT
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

fn uav_buf_binding(spirv_binding: u32, resource_id: u64, size_bytes: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 4,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size: size_bytes,
        },
    }
}

fn uav_image_binding(spirv_binding: u32, resource_id: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 10,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: 4,
        },
    }
}

fn srv_tex_binding(spirv_binding: u32, stages: u32, resource_id: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::texture_srv_2d(resource_id, 0, 1),
    }
}

fn sample_rgba(buf: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    let _ = exec.evict_resources(ids);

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

    assert_eq!(
        exec.recycled_slab_stats(),
        (0, 0),
        "{label}: recycled slab leak"
    );
    assert_eq!(
        exec.tracked_allocated_bytes(),
        0,
        "{label}: tracked byte leak"
    );
    let ring = exec.ring_retirement_stats();
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroys remain"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires remain"
    );
    eprintln!(
        "[entry637 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
    );
}

#[test]
fn entry637_bindless_64srv_mosaic_8x8_exact_match() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("bindless64_mosaic") else {
        return;
    };

    const TEX_COUNT: usize = 64;
    const TEX_W: u32 = 4;
    const TEX_H: u32 = 4;
    const TEX_PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const TEX_BYTES: usize = (TEX_PITCH * TEX_H) as usize;

    const RT_W: u32 = 64;
    const RT_H: u32 = 64;
    const RT_PITCH: u32 = aligned_pitch(RT_W * 4);
    const RT_RB_BYTES: u64 = (RT_PITCH * RT_H) as u64;

    const RT_ID: u64 = 100;
    const RB_ID: u64 = 101;
    const UPLOAD_ID: u64 = 102;
    const TEX_BASE_ID: u64 = 1000;
    const PSO_GFX: u64 = 10;

    let tile_color = |idx: usize| -> [u8; 4] {
        [
            ((idx * 37 + 19) & 0xFF) as u8,
            ((idx * 73 + 41) & 0xFF) as u8,
            ((idx * 109 + 83) & 0xFF) as u8,
            255,
        ]
    };

    let ps_hlsl = r#"
Texture2D<float4> gTex[64] : register(t0);
SamplerState gSmp : register(s0);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint tx = min((uint)floor(pos.x) / 8u, 7u);
    uint ty = min((uint)floor(pos.y) / 8u, 7u);
    uint tile_idx = ty * 8u + tx;
    return gTex[NonUniformResourceIndex(tile_idx)].SampleLevel(gSmp, float2(0.5, 0.5), 0.0);
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e637_b64_vs", FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e637_b64_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let tex_entry = ps_b
        .iter()
        .find(|b| matches!(b.kind, 1 | 5 | 8))
        .unwrap_or_else(|| panic!("missing texture array binding in {ps_b:?}"));
    let tex_bind = tex_entry.spirv_binding;
    let tex_kind = tex_entry.kind;
    let smp_bind = find_binding(&ps_b, 3, 0);

    let gfx_psos = vec![make_gfx_pso(
        PSO_GFX,
        vs_spv,
        Some(ps_spv),
        ps_b,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];

    let mut specs = vec![
        make_tex2d_spec(
            RT_ID,
            RT_W,
            RT_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_ID, RT_RB_BYTES, false, true),
        make_buffer_spec(UPLOAD_ID, (TEX_BYTES * TEX_COUNT) as u64, true, false),
    ];
    let mut upload_bytes = vec![0u8; TEX_BYTES * TEX_COUNT];
    let mut init_cmds = Vec::with_capacity(TEX_COUNT * 3);
    let mut all_ids = vec![RT_ID, RB_ID, UPLOAD_ID];

    for i in 0..TEX_COUNT {
        let tid = TEX_BASE_ID + i as u64;
        all_ids.push(tid);
        specs.push(make_tex2d_spec(
            tid,
            TEX_W,
            TEX_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ));
        let col = tile_color(i);
        let base_off = i * TEX_BYTES;
        for y in 0..TEX_H as usize {
            for x in 0..TEX_W as usize {
                let p = base_off + y * TEX_PITCH as usize + x * 4;
                upload_bytes[p..p + 4].copy_from_slice(&col);
            }
        }
        init_cmds.push(D3d12ExecCommand::ResourceBarrier {
            resource_id: tid,
            before: 0,
            after: D3D12_RESOURCE_STATE_COPY_DEST,
        });
        init_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tid,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UPLOAD_ID,
            src_offset: base_off as u64,
            row_pitch: TEX_PITCH,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        });
        init_cmds.push(D3d12ExecCommand::ResourceBarrier {
            resource_id: tid,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        });
    }

    let tex_array = D3d12ExecResolvedBinding::DescriptorArray(
        (0..TEX_COUNT as u32)
            .map(|i| {
                (
                    i,
                    D3d12ExecResolvedBinding::texture_srv_2d(TEX_BASE_ID + i as u64, 0, 1),
                )
            })
            .collect(),
    );

    let mut draw_cmds = init_cmds;
    draw_cmds.extend([
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_ID,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: tex_bind,
                    kind: tex_kind,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: tex_array,
                },
                D3d12ExecBoundSlot {
                    spirv_binding: smp_bind,
                    kind: 3,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: RT_PITCH,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let batch = exec
        .execute_batch(
            &specs,
            &[(UPLOAD_ID, upload_bytes.as_slice())],
            &[(RB_ID, RT_RB_BYTES as usize)],
            &gfx_psos,
            &[],
            &draw_cmds,
            None,
        )
        .expect("bindless64_mosaic execute_batch");

    let rb = find_rb(&batch.readback_buffers, RB_ID);
    let mut matched_tiles = 0usize;
    for ty in 0..8u32 {
        for tx in 0..8u32 {
            let tile_idx = (ty * 8 + tx) as usize;
            let expected = tile_color(tile_idx);
            for py in 0..8u32 {
                for px in 0..8u32 {
                    let got = sample_rgba(rb, RT_PITCH, tx * 8 + px, ty * 8 + py);
                    assert_eq!(
                        got, expected,
                        "{adapter_name} tile {tile_idx} ({tx},{ty}) px ({px},{py}): got={got:?} expected={expected:?}"
                    );
                }
            }
            matched_tiles += 1;
        }
    }
    assert_eq!(matched_tiles, TEX_COUNT);
    eprintln!(
        "[entry637] {adapter_name} bindless64_mosaic PASS: {matched_tiles}/{TEX_COUNT} exact RGBA tiles (4096/4096 pixels), tex_kind={tex_kind}"
    );
    cleanup_and_check_leaks(&mut exec, &all_ids, "bindless64_mosaic");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry637_integer_and_signed_texture_formats() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("int_signed_formats") else {
        return;
    };

    const W: u32 = 16;
    const H: u32 = 16;

    const UINT_RT_ID: u64 = 200;
    const UINT_RB_ID: u64 = 201;
    const UINT_CS_OUT_ID: u64 = 202;
    const UINT_CS_RB_ID: u64 = 203;

    const SINT_RT_ID: u64 = 210;
    const SINT_RB_ID: u64 = 211;
    const SINT_CS_OUT_ID: u64 = 212;
    const SINT_CS_RB_ID: u64 = 213;

    const SNORM_RT_ID: u64 = 220;
    const SNORM_RB_ID: u64 = 221;
    const SNORM_CS_OUT_ID: u64 = 222;
    const SNORM_CS_RB_ID: u64 = 223;

    const PSO_UINT_GFX: u64 = 20;
    const PSO_UINT_CS: u64 = 21;
    const PSO_SINT_GFX: u64 = 22;
    const PSO_SINT_CS: u64 = 23;
    const PSO_SNORM_GFX: u64 = 24;
    const PSO_SNORM_CS: u64 = 25;

    let uint_pitch = aligned_pitch(W * 16);
    let sint_pitch = aligned_pitch(W * 4);
    let snorm_pitch = aligned_pitch(W * 4);

    let uint_expected: [u32; 4] = [0xDEAD_BEEF, 0xCAFE_BABE, 0x1234_5678, 0x9ABC_DEF0];
    let uint_edge: [u32; 4] = [0, 1, 0xFFFF_FFFF, 0x8000_0000];
    let sint_expected: [i16; 2] = [-12345, 23456];
    let sint_edge: [i16; 2] = [i16::MIN, i16::MAX];
    let snorm_expected: [f32; 4] = [-0.5, 0.5, -1.0, 1.0];

    let uint_ps_hlsl = r#"
uint4 main(float4 pos : SV_Position) : SV_Target0 {
    if ((uint)floor(pos.y) < 8u) {
        return uint4(0xDEADBEEFu, 0xCAFEBABEu, 0x12345678u, 0x9ABCDEF0u);
    }
    return uint4(0u, 1u, 0xFFFFFFFFu, 0x80000000u);
}
"#;
    let uint_cs_hlsl = r#"
Texture2D<uint4> gSrc : register(t0);
RWStructuredBuffer<uint> gOut : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint4 a = gSrc.Load(int3(4, 4, 0));
    uint4 b = gSrc.Load(int3(4, 12, 0));
    gOut[0] = a.x; gOut[1] = a.y; gOut[2] = a.z; gOut[3] = a.w;
    gOut[4] = b.x; gOut[5] = b.y; gOut[6] = b.z; gOut[7] = b.w;
}
"#;

    let sint_ps_hlsl = r#"
int2 main(float4 pos : SV_Position) : SV_Target0 {
    if ((uint)floor(pos.y) < 8u) {
        return int2(-12345, 23456);
    }
    return int2(-32768, 32767);
}
"#;
    let sint_cs_hlsl = r#"
Texture2D<int2> gSrc : register(t0);
RWStructuredBuffer<int> gOut : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    int2 a = gSrc.Load(int3(4, 4, 0));
    int2 b = gSrc.Load(int3(4, 12, 0));
    gOut[0] = a.x; gOut[1] = a.y;
    gOut[2] = b.x; gOut[3] = b.y;
}
"#;

    let snorm_ps_hlsl = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(-0.5, 0.5, -1.0, 1.0);
}
"#;
    let snorm_cs_hlsl = r#"
Texture2D<float4> gSrc : register(t0);
RWStructuredBuffer<float> gOut : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    float4 v = gSrc.Load(int3(4, 4, 0));
    gOut[0] = v.x; gOut[1] = v.y; gOut[2] = v.z; gOut[3] = v.w;
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e637_fmt_vs", FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);
    let (uint_ps_spv, uint_ps_b) = compile_hlsl_opt(
        "e637_uint_ps",
        uint_ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (uint_cs_spv, uint_cs_b) =
        compile_hlsl_opt("e637_uint_cs", uint_cs_hlsl, "main", "cs_6_6", 0);

    let (sint_ps_spv, sint_ps_b) = compile_hlsl_opt(
        "e637_sint_ps",
        sint_ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (sint_cs_spv, sint_cs_b) =
        compile_hlsl_opt("e637_sint_cs", sint_cs_hlsl, "main", "cs_6_6", 0);

    let (snorm_ps_spv, snorm_ps_b) = compile_hlsl_opt(
        "e637_snorm_ps",
        snorm_ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (snorm_cs_spv, snorm_cs_b) =
        compile_hlsl_opt("e637_snorm_cs", snorm_cs_hlsl, "main", "cs_6_6", 0);

    let uint_cs_src = find_binding(&uint_cs_b, 1, 0);
    let uint_cs_out = find_binding(&uint_cs_b, 4, 0);
    let sint_cs_src = find_binding(&sint_cs_b, 1, 0);
    let sint_cs_out = find_binding(&sint_cs_b, 4, 0);
    let snorm_cs_src = find_binding(&snorm_cs_b, 1, 0);
    let snorm_cs_out = find_binding(&snorm_cs_b, 4, 0);

    let specs = vec![
        make_tex2d_spec(
            UINT_RT_ID,
            W,
            H,
            1,
            DXGI_FORMAT_R32G32B32A32_UINT,
            false,
            true,
        ),
        make_buffer_spec(UINT_RB_ID, (uint_pitch * H) as u64, false, true),
        make_buffer_spec(UINT_CS_OUT_ID, 32, false, false),
        make_buffer_spec(UINT_CS_RB_ID, 32, false, true),
        make_tex2d_spec(SINT_RT_ID, W, H, 1, DXGI_FORMAT_R16G16_SINT, false, true),
        make_buffer_spec(SINT_RB_ID, (sint_pitch * H) as u64, false, true),
        make_buffer_spec(SINT_CS_OUT_ID, 16, false, false),
        make_buffer_spec(SINT_CS_RB_ID, 16, false, true),
        make_tex2d_spec(
            SNORM_RT_ID,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_SNORM,
            false,
            true,
        ),
        make_buffer_spec(SNORM_RB_ID, (snorm_pitch * H) as u64, false, true),
        make_buffer_spec(SNORM_CS_OUT_ID, 16, false, false),
        make_buffer_spec(SNORM_CS_RB_ID, 16, false, true),
    ];

    let gfx_psos = vec![
        make_gfx_pso(
            PSO_UINT_GFX,
            vs_spv.clone(),
            Some(uint_ps_spv),
            uint_ps_b,
            DXGI_FORMAT_R32G32B32A32_UINT,
        ),
        make_gfx_pso(
            PSO_SINT_GFX,
            vs_spv.clone(),
            Some(sint_ps_spv),
            sint_ps_b,
            DXGI_FORMAT_R16G16_SINT,
        ),
        make_gfx_pso(
            PSO_SNORM_GFX,
            vs_spv,
            Some(snorm_ps_spv),
            snorm_ps_b,
            DXGI_FORMAT_R8G8B8A8_SNORM,
        ),
    ];
    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_UINT_CS,
            cs_spirv: uint_cs_spv,
            bindings: uint_cs_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_SINT_CS,
            cs_spirv: sint_cs_spv,
            bindings: sint_cs_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_SNORM_CS,
            cs_spirv: snorm_cs_spv,
            bindings: snorm_cs_b,
        },
    ];

    let mut cmds = Vec::new();
    let emit_format_pass = |cmds: &mut Vec<D3d12ExecCommand>,
                            rt_id: u64,
                            rb_id: u64,
                            cs_out_id: u64,
                            cs_rb_id: u64,
                            gfx_pso: u64,
                            cs_pso: u64,
                            cs_src_bind: u32,
                            cs_out_bind: u32,
                            pitch: u32,
                            out_bytes: u64| {
        cmds.extend([
            D3d12ExecCommand::ResourceBarrier {
                resource_id: rt_id,
                before: 0,
                after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget {
                    resource_id: rt_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                }],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: gfx_pso,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: rt_id,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            },
            D3d12ExecCommand::Dispatch {
                pso_id: cs_pso,
                bindings: vec![
                    srv_tex_binding(cs_src_bind, SHADER_STAGE_COMPUTE_BIT, rt_id),
                    uav_buf_binding(cs_out_bind, cs_out_id, out_bytes),
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: rt_id,
                before: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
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
            D3d12ExecCommand::ResourceBarrier {
                resource_id: cs_out_id,
                before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: cs_rb_id,
                dst_offset: 0,
                src_id: cs_out_id,
                src_offset: 0,
                num_bytes: out_bytes,
            },
        ]);
    };

    emit_format_pass(
        &mut cmds,
        UINT_RT_ID,
        UINT_RB_ID,
        UINT_CS_OUT_ID,
        UINT_CS_RB_ID,
        PSO_UINT_GFX,
        PSO_UINT_CS,
        uint_cs_src,
        uint_cs_out,
        uint_pitch,
        32,
    );
    emit_format_pass(
        &mut cmds,
        SINT_RT_ID,
        SINT_RB_ID,
        SINT_CS_OUT_ID,
        SINT_CS_RB_ID,
        PSO_SINT_GFX,
        PSO_SINT_CS,
        sint_cs_src,
        sint_cs_out,
        sint_pitch,
        16,
    );
    emit_format_pass(
        &mut cmds,
        SNORM_RT_ID,
        SNORM_RB_ID,
        SNORM_CS_OUT_ID,
        SNORM_CS_RB_ID,
        PSO_SNORM_GFX,
        PSO_SNORM_CS,
        snorm_cs_src,
        snorm_cs_out,
        snorm_pitch,
        16,
    );

    let batch = exec
        .execute_batch(
            &specs,
            &[],
            &[
                (UINT_RB_ID, (uint_pitch * H) as usize),
                (UINT_CS_RB_ID, 32),
                (SINT_RB_ID, (sint_pitch * H) as usize),
                (SINT_CS_RB_ID, 16),
                (SNORM_RB_ID, (snorm_pitch * H) as usize),
                (SNORM_CS_RB_ID, 16),
            ],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("int_signed_formats execute_batch");

    // 1. Verify RGBA32_UINT direct readback and compute Load().
    let uint_rb = find_rb(&batch.readback_buffers, UINT_RB_ID);
    for y in 0..H {
        let exp = if y < 8 { uint_expected } else { uint_edge };
        for x in 0..W {
            let off = (y * uint_pitch + x * 16) as usize;
            let got = [
                u32::from_le_bytes(uint_rb[off..off + 4].try_into().unwrap()),
                u32::from_le_bytes(uint_rb[off + 4..off + 8].try_into().unwrap()),
                u32::from_le_bytes(uint_rb[off + 8..off + 12].try_into().unwrap()),
                u32::from_le_bytes(uint_rb[off + 12..off + 16].try_into().unwrap()),
            ];
            assert_eq!(
                got, exp,
                "{adapter_name} RGBA32_UINT direct px ({x},{y}): got={got:#x?} expected={exp:#x?}"
            );
        }
    }
    let uint_cs = find_rb(&batch.readback_buffers, UINT_CS_RB_ID);
    let uint_cs_words: Vec<u32> = uint_cs
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        &uint_cs_words[0..4],
        &uint_expected,
        "{adapter_name} RGBA32_UINT Load() mismatch"
    );
    assert_eq!(
        &uint_cs_words[4..8],
        &uint_edge,
        "{adapter_name} RGBA32_UINT Load() edge mismatch"
    );

    // 2. Verify RG16_SINT direct readback and compute Load().
    let sint_rb = find_rb(&batch.readback_buffers, SINT_RB_ID);
    for y in 0..H {
        let exp = if y < 8 { sint_expected } else { sint_edge };
        for x in 0..W {
            let off = (y * sint_pitch + x * 4) as usize;
            let got = [
                i16::from_le_bytes(sint_rb[off..off + 2].try_into().unwrap()),
                i16::from_le_bytes(sint_rb[off + 2..off + 4].try_into().unwrap()),
            ];
            assert_eq!(
                got, exp,
                "{adapter_name} RG16_SINT direct px ({x},{y}): got={got:?} expected={exp:?}"
            );
        }
    }
    let sint_cs = find_rb(&batch.readback_buffers, SINT_CS_RB_ID);
    let sint_cs_vals: Vec<i32> = sint_cs
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        sint_cs_vals,
        vec![
            sint_expected[0] as i32,
            sint_expected[1] as i32,
            sint_edge[0] as i32,
            sint_edge[1] as i32,
        ],
        "{adapter_name} RG16_SINT Load() mismatch"
    );

    // 3. Verify RGBA8_SNORM direct readback and compute Load().
    let snorm_rb = find_rb(&batch.readback_buffers, SNORM_RB_ID);
    for y in 0..H {
        for x in 0..W {
            let off = (y * snorm_pitch + x * 4) as usize;
            let got = [
                snorm_rb[off] as i8,
                snorm_rb[off + 1] as i8,
                snorm_rb[off + 2] as i8,
                snorm_rb[off + 3] as i8,
            ];
            assert!(
                (-64..=-63).contains(&got[0]),
                "{adapter_name} RGBA8_SNORM R(-0.5) px ({x},{y}): got={}",
                got[0]
            );
            assert!(
                (63..=64).contains(&got[1]),
                "{adapter_name} RGBA8_SNORM G(+0.5) px ({x},{y}): got={}",
                got[1]
            );
            assert!(
                got[2] <= -127,
                "{adapter_name} RGBA8_SNORM B(-1.0) px ({x},{y}): got={}",
                got[2]
            );
            assert_eq!(
                got[3], 127,
                "{adapter_name} RGBA8_SNORM A(+1.0) px ({x},{y}): got={}",
                got[3]
            );
        }
    }
    let snorm_cs = find_rb(&batch.readback_buffers, SNORM_CS_RB_ID);
    for (c, &exp) in snorm_expected.iter().enumerate() {
        let got = f32::from_le_bytes(snorm_cs[c * 4..c * 4 + 4].try_into().unwrap());
        let diff = (got - exp).abs();
        assert!(
            diff <= (1.0 / 127.0) + 1e-4,
            "{adapter_name} RGBA8_SNORM Load() ch {c}: got={got} expected={exp} (diff={diff})"
        );
    }

    eprintln!(
        "[entry637] {adapter_name} int_signed_formats PASS: RGBA32_UINT, RG16_SINT, RGBA8_SNORM direct+Load() exact"
    );
    cleanup_and_check_leaks(
        &mut exec,
        &[
            UINT_RT_ID,
            UINT_RB_ID,
            UINT_CS_OUT_ID,
            UINT_CS_RB_ID,
            SINT_RT_ID,
            SINT_RB_ID,
            SINT_CS_OUT_ID,
            SINT_CS_RB_ID,
            SNORM_RT_ID,
            SNORM_RB_ID,
            SNORM_CS_OUT_ID,
            SNORM_CS_RB_ID,
        ],
        "int_signed_formats",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry637_split_barrier_compute_to_graphics_handoff() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("split_barrier_cs_to_gfx") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const RT_PITCH: u32 = aligned_pitch(W * 4);
    const RT_RB_BYTES: u64 = (RT_PITCH * H) as u64;
    const SCRATCH_WORDS: usize = 64;
    const SCRATCH_BYTES: u64 = (SCRATCH_WORDS * 4) as u64;

    const TEX_ID: u64 = 300;
    const SCRATCH_ID: u64 = 301;
    const SCRATCH_RB_ID: u64 = 302;
    const RT_ID: u64 = 303;
    const RT_RB_ID: u64 = 304;

    const PSO_CS_FILL: u64 = 30;
    const PSO_CS_WORK: u64 = 31;
    const PSO_GFX_SAMPLE: u64 = 32;

    let cs_fill_hlsl = r#"
RWTexture2D<float4> gOut : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint r = (tid.x * 4u) & 255u;
    uint g = (tid.y * 4u) & 255u;
    uint b = ((tid.x ^ tid.y) * 3u + 17u) & 255u;
    gOut[tid.xy] = float4(r / 255.0, g / 255.0, b / 255.0, 1.0);
}
"#;

    let cs_work_hlsl = r#"
RWStructuredBuffer<uint> gScratch : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    gScratch[tid.x] = 0x5A000000u ^ (tid.x * 0x0101u);
}
"#;

    let ps_sample_hlsl = r#"
Texture2D<float4> gSrc : register(t0);
SamplerState gSmp : register(s0);
float4 main(float4 pos : SV_Position) : SV_Target0 {
    int2 xy = int2((int)floor(pos.x), (int)floor(pos.y));
    return gSrc.Load(int3(xy, 0));
}
"#;

    let (cs_fill_spv, cs_fill_b) =
        compile_hlsl_opt("e637_sb_fill", cs_fill_hlsl, "main", "cs_6_6", 0);
    let (cs_work_spv, cs_work_b) =
        compile_hlsl_opt("e637_sb_work", cs_work_hlsl, "main", "cs_6_6", 0);
    let (vs_spv, _) = compile_hlsl_opt("e637_sb_vs", FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e637_sb_ps",
        ps_sample_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let fill_uav_bind = find_binding(&cs_fill_b, 10, 0);
    let work_uav_bind = find_binding(&cs_work_b, 4, 0);
    let ps_srv_bind = find_binding(&ps_b, 1, 0);

    let specs = vec![
        make_tex2d_spec(TEX_ID, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(SCRATCH_ID, SCRATCH_BYTES, false, false),
        make_buffer_spec(SCRATCH_RB_ID, SCRATCH_BYTES, false, true),
        make_tex2d_spec(RT_ID, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RT_RB_ID, RT_RB_BYTES, false, true),
    ];

    let gfx_psos = vec![make_gfx_pso(
        PSO_GFX_SAMPLE,
        vs_spv,
        Some(ps_spv),
        ps_b,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];
    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_CS_FILL,
            cs_spirv: cs_fill_spv,
            bindings: cs_fill_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_CS_WORK,
            cs_spirv: cs_work_spv,
            bindings: cs_work_b,
        },
    ];

    let cmds = vec![
        // Transition TEX_ID into UNORDERED_ACCESS via EnhancedBarriers.
        D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
            D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_NONE.0,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                access_before: D3D12_BARRIER_ACCESS_NO_ACCESS.0,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                layout_before: D3D12_BARRIER_LAYOUT_UNDEFINED.0,
                layout_after: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                resource_id: TEX_ID,
                subresources: [0, 1, 0, 1, 0, 1],
                flags: D3D12_TEXTURE_BARRIER_FLAG_NONE.0,
            },
        )]),
        // Producer compute pass: fill RWTexture2D.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_FILL,
            bindings: vec![uav_image_binding(fill_uav_bind, TEX_ID)],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        // BEGIN_ONLY split barrier: release TEX_ID from compute UAV.
        D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
            D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                sync_after: D3D12_BARRIER_SYNC_SPLIT.0,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                access_after: D3D12_BARRIER_ACCESS_NO_ACCESS.0,
                layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
                resource_id: TEX_ID,
                subresources: [0, 1, 0, 1, 0, 1],
                flags: D3D12_TEXTURE_BARRIER_FLAG_NONE.0,
            },
        )]),
        // Unrelated GPU work between split-barrier begin and end.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_WORK,
            bindings: vec![uav_buf_binding(work_uav_bind, SCRATCH_ID, SCRATCH_BYTES)],
            x: 1,
            y: 1,
            z: 1,
        },
        // END_ONLY split barrier: acquire TEX_ID for pixel shader SRV.
        D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
            D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_SPLIT.0,
                sync_after: D3D12_BARRIER_SYNC_PIXEL_SHADING.0,
                access_before: D3D12_BARRIER_ACCESS_NO_ACCESS.0,
                access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
                layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
                resource_id: TEX_ID,
                subresources: [0, 1, 0, 1, 0, 1],
                flags: D3D12_TEXTURE_BARRIER_FLAG_NONE.0,
            },
        )]),
        // Consumer graphics pass: sample TEX_ID into RT_ID.
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_ID,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX_SAMPLE,
            bindings: vec![srv_tex_binding(ps_srv_bind, SHADER_STAGE_PIXEL_BIT, TEX_ID)],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RT_RB_ID,
            dst_offset: 0,
            row_pitch: RT_PITCH,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: SCRATCH_ID,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: SCRATCH_RB_ID,
            dst_offset: 0,
            src_id: SCRATCH_ID,
            src_offset: 0,
            num_bytes: SCRATCH_BYTES,
        },
    ];

    let batch = exec
        .execute_batch(
            &specs,
            &[],
            &[
                (RT_RB_ID, RT_RB_BYTES as usize),
                (SCRATCH_RB_ID, SCRATCH_BYTES as usize),
            ],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("split_barrier_cs_to_gfx execute_batch");

    let rt_rb = find_rb(&batch.readback_buffers, RT_RB_ID);
    for y in 0..H {
        for x in 0..W {
            let expected = [
                ((x * 4) & 255) as u8,
                ((y * 4) & 255) as u8,
                (((x ^ y) * 3 + 17) & 255) as u8,
                255,
            ];
            let got = sample_rgba(rt_rb, RT_PITCH, x, y);
            assert_eq!(
                got, expected,
                "{adapter_name} split_barrier px ({x},{y}): got={got:?} expected={expected:?}"
            );
        }
    }

    let scratch_rb = find_rb(&batch.readback_buffers, SCRATCH_RB_ID);
    for i in 0..SCRATCH_WORDS {
        let got = u32::from_le_bytes(scratch_rb[i * 4..i * 4 + 4].try_into().unwrap());
        let expected = 0x5A00_0000u32 ^ ((i as u32) * 0x0101u32);
        assert_eq!(
            got, expected,
            "{adapter_name} split_barrier scratch[{i}]: got={got:#x} expected={expected:#x}"
        );
    }

    eprintln!(
        "[entry637] {adapter_name} split_barrier_cs_to_gfx PASS: 4096/4096 exact RGBA pixels + {SCRATCH_WORDS}/{SCRATCH_WORDS} intervening scratch words"
    );
    cleanup_and_check_leaks(
        &mut exec,
        &[TEX_ID, SCRATCH_ID, SCRATCH_RB_ID, RT_ID, RT_RB_ID],
        "split_barrier_cs_to_gfx",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
