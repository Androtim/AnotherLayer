//! Entry #749: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Multi-Instance Transformed DXR TLAS + Inline RayQuery with InstanceMask & Barycentrics:
//!    builds one BLAS triangle shared by 4 TLAS instances with distinct 3x4 affine transforms
//!    (translate+scale, 90-deg rotation, 45-deg rotation, and X-reflection), distinct
//!    `InstanceID`s (10, 20, 30, 40), and distinct `InstanceMask` bits (0x01, 0x02, 0x04, 0x08).
//!    Traces rays with selective masks (`0x05` vs `0x0A`) and outputs `CommittedInstanceID`,
//!    `CommittedTriangleFrontFace`, and smooth `CommittedTriangleBarycentrics`, verifying exact
//!    hit/miss regions, mask isolation, opposite front-face parity on the mirrored instance, and
//!    analytical barycentric coordinates on RTX 4060 Ti (and on Lavapipe if supported, or clean
//!    `Unsupported` capability reporting otherwise).
//! 2. `Texture2D.GatherRed/Green/Blue/Alpha` (zero and non-zero compile-time texel offsets) +
//!    typed `RWTexture2D<float4>` / `RWTexture2D<uint4>` / `RWTexture2D<int4>` compute
//!    load-modify-store + padded-row-pitch `CopyBufferToTexture` / `CopyTextureToBuffer`
//!    (`RowPitch = 512 > Width * Bpp`, with poisoned padding bytes), verifying exact 4-texel
//!    gather quads and exact float/uint/sint UAV outputs on both adapters.
//! 3. Dynamic Reflection CubeMap Pipeline: creates a 6-slice `TEXTURECUBE`-compatible
//!    `Texture2DArray` (`is_rtv = true`), renders 6 distinct colored+bordered faces via per-slice
//!    RTVs, transitions to `PIXEL_SHADER_RESOURCE`, and immediately samples all 6 faces
//!    (`+X, -X, +Y, -Y, +Z, -Z`) as a `TextureCube` SRV in a second pass within the SAME command
//!    submission, verifying exact pixels for both center and border samples across all 6 faces on
//!    both adapters.
//! 4. Zero-Leak Teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecRtAsInputs, D3d12ExecRtGeomSpec, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R32G32B32A32_SINT: u32 = 4;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    ray_tracing_supported: bool,
}

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry749")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry749_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry749 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        ray_tracing_supported: vk_dev.supports_hardware_ray_query(),
    };
    eprintln!(
        "[entry749] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} ray_tracing_supported={}",
        caps.device_name, info.vendor_id, info.device_id, caps.ray_tracing_supported,
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, caps, cache_dir))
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

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, register: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
        .spirv_binding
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

const fn aligned_pitch(row_bytes: u32) -> u32 {
    let a = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    row_bytes.div_ceil(a) * a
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

fn make_tex2d_array_rtv_spec(
    id: u64,
    width: u32,
    height: u32,
    array_size: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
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

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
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
        vs_inputs,
        input_elements,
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
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn barrier_cmd(resource_id: u64, before: u32, after: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::ResourceBarrier {
        resource_id,
        before,
        after,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba32f(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [f32; 4] {
    let off = y as usize * pitch + x as usize * 16;
    [
        f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn read_rgba32u(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u32; 4] {
    let off = y as usize * pitch + x as usize * 16;
    [
        u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn read_rgba32i(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [i32; 4] {
    let off = y as usize * pitch + x as usize * 16;
    [
        i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        i32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        i32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        i32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry749 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
    );
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
    assert_eq!(tracked, 0, "{label}: tracked byte leak");
    assert_eq!(ring.active_slab_count, 0, "{label}: active_slab_count leak");
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident_slab_bytes leak"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending_res_destroys leak"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending_slab_retires leak"
    );
}

// ============================================================================
// Test 1: Multi-Instance Transformed DXR TLAS + Inline RayQuery with
//         InstanceMask, CommittedTriangleFrontFace & CommittedTriangleBarycentrics
// ============================================================================

#[derive(Clone, Copy)]
struct TlasInstanceSpec {
    mat3x4: [f32; 12],
    instance_id: u32,
    mask: u8,
    expected_flipped: bool,
}

impl TlasInstanceSpec {
    fn encode(&self) -> [u8; 64] {
        let mut desc = [0u8; 64];
        for (i, v) in self.mat3x4.iter().enumerate() {
            desc[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let id_and_mask = (self.instance_id & 0x00FF_FFFF) | (u32::from(self.mask) << 24);
        desc[48..52].copy_from_slice(&id_and_mask.to_le_bytes());
        // Bytes 52..56: instanceShaderBindingTableRecordOffset (0) | flags (0)
        // Bytes 56..64: BLAS device address patched by executor from instance_blas_targets
        desc
    }

    /// Invert the 2x2 XY affine part of `mat3x4` to map world `(wx, wy)` back to local BLAS
    /// triangle coordinates `(u, v)` where `V0=(0,0), V1=(1,0), V2=(0,1)`.
    fn world_to_local(&self, wx: f32, wy: f32) -> (f32, f32) {
        let a = self.mat3x4[0];
        let b = self.mat3x4[1];
        let tx = self.mat3x4[3];
        let c = self.mat3x4[4];
        let d = self.mat3x4[5];
        let ty = self.mat3x4[7];
        let det = a * d - b * c;
        let dx = wx - tx;
        let dy = wy - ty;
        let u = (d * dx - b * dy) / det;
        let v = (-c * dx + a * dy) / det;
        (u, v)
    }
}

#[test]
fn entry749_dxr_multi_instance_transform_mask_and_barycentrics() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("dxr_multi_inst_bary") else {
        return;
    };

    const VB_ID: u64 = 749_101;
    const BLAS_ID: u64 = 749_102;
    const TLAS_ID: u64 = 749_103;
    const SCRATCH_ID: u64 = 749_104;
    const INST_ID: u64 = 749_105;
    const OUT_MASK05_ID: u64 = 749_106;
    const OUT_MASK0A_ID: u64 = 749_107;
    const RB_MASK05_ID: u64 = 749_108;
    const RB_MASK0A_ID: u64 = 749_109;

    // Single right triangle in local space at z = 1.0: V0=(0,0,1), V1=(1,0,1), V2=(0,1,1).
    let verts: [f32; 9] = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: VB_ID,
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
    let geom_specs = [D3d12ExecRtGeomSpec::Triangles(tri_spec[0].clone())];

    let build_flags = D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE;
    let blas_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(false, &geom_specs, 0, build_flags)
        .expect("query BLAS prebuild info");
    let tlas_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(true, &[], 4, build_flags)
        .expect("query TLAS prebuild info");
    assert!(blas_info.result_data_max_size_bytes > 0);
    assert!(tlas_info.result_data_max_size_bytes > 0);

    if !caps.ray_tracing_supported {
        // Verify clean Unsupported error on adapters lacking VK_KHR_ray_query / AS support.
        let scratch_sz = blas_info
            .scratch_data_size_bytes
            .max(tlas_info.scratch_data_size_bytes)
            .max(65_536);
        let probe_res = vec![
            make_buffer_spec(VB_ID, 256, true, false),
            make_buffer_spec(
                BLAS_ID,
                blas_info.result_data_max_size_bytes.max(4096),
                false,
                false,
            ),
            make_buffer_spec(SCRATCH_ID, scratch_sz, false, false),
        ];
        let probe_cmds = vec![D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: BLAS_ID,
            dst_offset: 0,
            scratch_res_id: SCRATCH_ID,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
        }];
        let err = exec
            .execute_batch(
                &probe_res,
                &[(VB_ID, &vb_bytes)],
                &[],
                &[],
                &[],
                &probe_cmds,
                None,
            )
            .expect_err("BuildRaytracingAsEx should cleanly report Unsupported on non-RT adapter");
        assert_eq!(
            err.kind(),
            al_core::ErrorKind::Unsupported,
            "expected ErrorKind::Unsupported on {}, got {err:?}",
            caps.device_name
        );
        eprintln!(
            "[entry749] dxr_multi_inst_bary: adapter=`{}` lacks hardware ray_query; verified clean Unsupported",
            caps.device_name
        );
        cleanup_and_check_leaks(&mut exec, &[VB_ID, BLAS_ID, SCRATCH_ID], "dxr_unsupported");
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let c45 = std::f32::consts::FRAC_1_SQRT_2 * 0.25;
    let instances: [TlasInstanceSpec; 4] = [
        // Instance 0 (top-left): translate + uniform scale (tz=0.0 -> rayT=1.0), mask=0x01, det > 0
        TlasInstanceSpec {
            mat3x4: [
                0.375, 0.0, 0.0, 0.0625, 0.0, 0.375, 0.0, 0.0625, 0.0, 0.0, 1.0, 0.0,
            ],
            instance_id: 10,
            mask: 0x01,
            expected_flipped: false,
        },
        // Instance 1 (top-right): 90-deg Z-rotation + scale + translate (tz=0.5 -> rayT=1.5), mask=0x02, det > 0
        TlasInstanceSpec {
            mat3x4: [
                0.0, -0.375, 0.0, 0.9375, 0.375, 0.0, 0.0, 0.0625, 0.0, 0.0, 1.0, 0.5,
            ],
            instance_id: 20,
            mask: 0x02,
            expected_flipped: false,
        },
        // Instance 2 (bottom-left): 45-deg Z-rotation + scale + translate (tz=1.0 -> rayT=2.0), mask=0x04, det > 0
        TlasInstanceSpec {
            mat3x4: [
                c45, -c45, 0.0, 0.25, c45, c45, 0.0, 0.5625, 0.0, 0.0, 1.0, 1.0,
            ],
            instance_id: 30,
            mask: 0x04,
            expected_flipped: false,
        },
        // Instance 3 (bottom-right): 180-deg Y-rotation (sx=-0.375, sz=-1.0, tz=3.5 -> rayT=2.5), mask=0x08, flips hit side
        TlasInstanceSpec {
            mat3x4: [
                -0.375, 0.0, 0.0, 0.9375, 0.0, 0.375, 0.0, 0.5625, 0.0, 0.0, -1.0, 3.5,
            ],
            instance_id: 40,
            mask: 0x08,
            expected_flipped: true,
        },
    ];

    let mut inst_bytes = Vec::with_capacity(256);
    for inst in &instances {
        inst_bytes.extend_from_slice(&inst.encode());
    }

    let cs_hlsl = r#"
RaytracingAccelerationStructure g_scene : register(t0);
RWTexture2D<float4> g_out_mask05 : register(u0);
RWTexture2D<float4> g_out_mask0a : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 64u || dtid.y >= 64u) {
        return;
    }
    RayDesc ray;
    ray.Origin = float3(((float)dtid.x + 0.5f) / 64.0f, ((float)dtid.y + 0.5f) / 64.0f, 0.0f);
    ray.TMin = 0.001f;
    ray.Direction = float3(0.0f, 0.0f, 1.0f);
    ray.TMax = 10.0f;

    // Probe front-face winding via RAY_FLAG_CULL_BACK_FACING_TRIANGLES (0x10).
    RayQuery<RAY_FLAG_NONE> qFront;
    qFront.TraceRayInline(g_scene, 0x10u, 0xFFu, ray);
    while (qFront.Proceed()) {}
    float front_sign = (qFront.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1.0f : -1.0f;

    RayQuery<RAY_FLAG_NONE> qA;
    qA.TraceRayInline(g_scene, RAY_FLAG_NONE, 0x05u, ray);
    while (qA.Proceed()) {}
    if (qA.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float2 b = qA.CommittedTriangleBarycentrics();
        float signed_t = front_sign * qA.CommittedRayT();
        g_out_mask05[dtid.xy] = float4((float)qA.CommittedInstanceID(), signed_t, b.x, b.y);
    } else {
        g_out_mask05[dtid.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    RayQuery<RAY_FLAG_NONE> qB;
    qB.TraceRayInline(g_scene, RAY_FLAG_NONE, 0x0Au, ray);
    while (qB.Proceed()) {}
    if (qB.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float2 b = qB.CommittedTriangleBarycentrics();
        float signed_t = front_sign * qB.CommittedRayT();
        g_out_mask0a[dtid.xy] = float4((float)qB.CommittedInstanceID(), signed_t, b.x, b.y);
    } else {
        g_out_mask0a[dtid.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
"#;

    let (cs_spirv, cs_bindings) =
        compile_hlsl_opt("entry749_dxr_bary_cs", cs_hlsl, "main", "cs_6_5", 0);
    let tlas_slot = find_binding(&cs_bindings, 11, 0);
    let uav05_slot = find_binding(&cs_bindings, 10, 0);
    let uav0a_slot = find_binding(&cs_bindings, 10, 1);

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 749_001,
        cs_spirv,
        bindings: cs_bindings,
    };

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 16);
    let rb_bytes = (pitch * H) as usize;
    let scratch_sz = blas_info
        .scratch_data_size_bytes
        .max(tlas_info.scratch_data_size_bytes)
        .max(65_536);

    let resources = vec![
        make_buffer_spec(VB_ID, 256, true, false),
        make_buffer_spec(
            BLAS_ID,
            blas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buffer_spec(
            TLAS_ID,
            tlas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buffer_spec(SCRATCH_ID, scratch_sz, false, false),
        make_buffer_spec(INST_ID, 256, true, false),
        make_tex2d_spec(OUT_MASK05_ID, W, H, DXGI_FORMAT_R32G32B32A32_FLOAT, false),
        make_tex2d_spec(OUT_MASK0A_ID, W, H, DXGI_FORMAT_R32G32B32A32_FLOAT, false),
        make_buffer_spec(RB_MASK05_ID, rb_bytes as u64, false, true),
        make_buffer_spec(RB_MASK0A_ID, rb_bytes as u64, false, true),
    ];

    let trace_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: tlas_slot,
            kind: 11,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: TLAS_ID,
                offset: 0,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: uav05_slot,
            kind: 10,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageImage {
                resource_id: OUT_MASK05_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: uav0a_slot,
            kind: 10,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageImage {
                resource_id: OUT_MASK0A_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            },
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: BLAS_ID,
            dst_offset: 0,
            scratch_res_id: SCRATCH_ID,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: TLAS_ID,
            dst_offset: 0,
            scratch_res_id: SCRATCH_ID,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: INST_ID,
                instance_buf_offset: 0,
                instance_count: 4,
                instance_blas_targets: vec![(BLAS_ID, 0), (BLAS_ID, 0), (BLAS_ID, 0), (BLAS_ID, 0)],
            },
        },
        barrier_cmd(
            OUT_MASK05_ID,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            OUT_MASK0A_ID,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: cmp_pso.id,
            bindings: trace_bindings,
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            OUT_MASK05_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            OUT_MASK0A_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_MASK05_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: OUT_MASK05_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_MASK0A_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: OUT_MASK0A_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(VB_ID, &vb_bytes), (INST_ID, &inst_bytes)],
            &[(RB_MASK05_ID, rb_bytes), (RB_MASK0A_ID, rb_bytes)],
            &[],
            std::slice::from_ref(&cmp_pso),
            &cmds,
            None,
        )
        .expect("DXR multi-instance RayQuery execute_batch");

    let data05 = find_rb(&res.readback_buffers, RB_MASK05_ID);
    let data0a = find_rb(&res.readback_buffers, RB_MASK0A_ID);

    let mut inst_hits = [0u32; 4];
    let mut bg_misses = 0u32;
    let mut base_front_face: Option<f32> = None;
    let mut max_bary_err = 0.0f32;

    for y in 0..H {
        for x in 0..W {
            let wx = (x as f32 + 0.5) / W as f32;
            let wy = (y as f32 + 0.5) / H as f32;

            let p05 = read_rgba32f(data05, pitch as usize, x, y);
            let p0a = read_rgba32f(data0a, pitch as usize, x, y);

            let mut matched_interior: Option<(usize, f32, f32)> = None;
            let mut strictly_outside_all = true;
            for (idx, inst) in instances.iter().enumerate() {
                let (u, v) = inst.world_to_local(wx, wy);
                if u > 0.02 && v > 0.02 && (u + v) < 0.98 {
                    matched_interior = Some((idx, u, v));
                }
                if u >= -0.02 && v >= -0.02 && (u + v) <= 1.02 {
                    strictly_outside_all = false;
                }
            }

            if let Some((idx, exp_u, exp_v)) = matched_interior {
                let inst = &instances[idx];
                let expect_in_05 = (inst.mask & 0x05) != 0;
                let (hit_px, miss_px) = if expect_in_05 { (p05, p0a) } else { (p0a, p05) };

                assert_eq!(
                    hit_px[0], inst.instance_id as f32,
                    "pixel ({x},{y}) inst={idx} expected InstanceID={}, got {:?}",
                    inst.instance_id, hit_px
                );
                let signed_t = hit_px[1];
                let ray_t = signed_t.abs();
                let exp_t = inst.mat3x4[10] + inst.mat3x4[11];
                assert!(
                    (ray_t - exp_t).abs() < 1e-3,
                    "pixel ({x},{y}) inst={idx} expected rayT={exp_t}, got {ray_t} (signed={signed_t})"
                );
                let ff_sign = if signed_t > 0.0 { 1.0 } else { -1.0 };
                let ref_ff = *base_front_face.get_or_insert(if inst.expected_flipped {
                    -ff_sign
                } else {
                    ff_sign
                });
                let expected_ff = if inst.expected_flipped {
                    -ref_ff
                } else {
                    ref_ff
                };
                assert_eq!(
                    ff_sign, expected_ff,
                    "pixel ({x},{y}) inst={idx} (flipped={}) expected front_face={expected_ff}, got {ff_sign}",
                    inst.expected_flipped
                );

                let err_u = (hit_px[2] - exp_u).abs();
                let err_v = (hit_px[3] - exp_v).abs();
                max_bary_err = max_bary_err.max(err_u).max(err_v);
                assert!(
                    err_u < 2e-3 && err_v < 2e-3,
                    "pixel ({x},{y}) inst={idx} bary mismatch: got=({:.4},{:.4}) exp=({:.4},{:.4})",
                    hit_px[2],
                    hit_px[3],
                    exp_u,
                    exp_v
                );

                assert_eq!(
                    miss_px,
                    [0.0, 0.0, 0.0, 0.0],
                    "pixel ({x},{y}) inst={idx} mask=0x{:02x} leaked into opposite mask pass: {:?}",
                    inst.mask,
                    miss_px
                );
                inst_hits[idx] += 1;
            } else if strictly_outside_all {
                assert_eq!(
                    p05,
                    [0.0, 0.0, 0.0, 0.0],
                    "background ({x},{y}) mask 0x05 expected miss, got {:?}",
                    p05
                );
                assert_eq!(
                    p0a,
                    [0.0, 0.0, 0.0, 0.0],
                    "background ({x},{y}) mask 0x0A expected miss, got {:?}",
                    p0a
                );
                bg_misses += 1;
            }
        }
    }

    for (idx, &hits) in inst_hits.iter().enumerate() {
        assert!(
            hits >= 100,
            "instance {idx} expected >=100 interior hits, got {hits}"
        );
    }
    assert!(
        bg_misses >= 2000,
        "expected >=2000 background misses, got {bg_misses}"
    );

    eprintln!(
        "[entry749] dxr_multi_inst_bary PASS on `{}`: inst_hits={:?} bg_misses={} base_ff={} max_bary_err={:.6}",
        caps.device_name,
        inst_hits,
        bg_misses,
        base_front_face.unwrap_or(0.0),
        max_bary_err,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            VB_ID,
            BLAS_ID,
            TLAS_ID,
            SCRATCH_ID,
            INST_ID,
            OUT_MASK05_ID,
            OUT_MASK0A_ID,
            RB_MASK05_ID,
            RB_MASK0A_ID,
        ],
        "dxr_multi_inst_bary",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Texture2D.Gather* (with non-zero texel offsets) + Typed RWTexture2D
//         (float4 / uint4 / int4) Load-Modify-Store + Padded-Row-Pitch Copy
// ============================================================================

fn gather_src_texel(x: usize, y: usize) -> [u8; 4] {
    let idx = y * 6 + x;
    let r = (12 + idx * 6) as u8;
    let g = (240 - idx * 5) as u8;
    let b = (30 + (idx * 7) % 210) as u8;
    let a = (64 + idx * 4) as u8;
    [r, g, b, a]
}

fn expected_gather_quad_6x6(tex: &[[u8; 4]; 36], qx: usize, qy: usize, chan: usize) -> [f32; 4] {
    // HLSL Gather returns (x, y, z, w) = ((qx, qy+1), (qx+1, qy+1), (qx+1, qy), (qx, qy)).
    let bl = tex[(qy + 1) * 6 + qx][chan] as f32 / 255.0;
    let br = tex[(qy + 1) * 6 + (qx + 1)][chan] as f32 / 255.0;
    let tr = tex[qy * 6 + (qx + 1)][chan] as f32 / 255.0;
    let tl = tex[qy * 6 + qx][chan] as f32 / 255.0;
    [bl, br, tr, tl]
}

#[test]
fn entry749_gather_offset_typed_rwtex_and_padded_pitch_copy() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("gather_typed_rwtex") else {
        return;
    };

    const W: u32 = 6;
    const H: u32 = 6;
    // Deliberately larger than Width * Bpp (24 B for RGBA8, 96 B for RGBA32) and > 256 B alignment.
    const PADDED_PITCH: u32 = 512;

    const ID_SRC_UP: u64 = 749_201;
    const ID_SRC_TEX: u64 = 749_202;
    const ID_F4_UP: u64 = 749_203;
    const ID_U4_UP: u64 = 749_204;
    const ID_I4_UP: u64 = 749_205;
    const ID_UAV_F4: u64 = 749_206;
    const ID_UAV_U4: u64 = 749_207;
    const ID_UAV_I4: u64 = 749_208;
    const ID_GATHER_BUF: u64 = 749_209;
    const ID_RB_F4: u64 = 749_210;
    const ID_RB_U4: u64 = 749_211;
    const ID_RB_I4: u64 = 749_212;
    const ID_RB_GATHER: u64 = 749_213;

    // Build deterministic 6x6 RGBA8 source texture with poisoned row-padding bytes (0xA5).
    let mut src_table = [[0u8; 4]; 36];
    let mut src_upload = vec![0xA5u8; (PADDED_PITCH * H) as usize];
    for y in 0..H as usize {
        for x in 0..W as usize {
            let px = gather_src_texel(x, y);
            src_table[y * 6 + x] = px;
            let off = y * PADDED_PITCH as usize + x * 4;
            src_upload[off..off + 4].copy_from_slice(&px);
        }
    }

    // Build deterministic initial contents for RWTexture2D<float4>, <uint4>, <int4> with 0x5A padding.
    let mut f4_init = [[0.0f32; 4]; 36];
    let mut u4_init = [[0u32; 4]; 36];
    let mut i4_init = [[0i32; 4]; 36];
    let mut f4_upload = vec![0x5Au8; (PADDED_PITCH * H) as usize];
    let mut u4_upload = vec![0x5Au8; (PADDED_PITCH * H) as usize];
    let mut i4_upload = vec![0x5Au8; (PADDED_PITCH * H) as usize];

    for y in 0..H as usize {
        for x in 0..W as usize {
            let idx = y * 6 + x;
            let f = [
                (x as f32) * 0.25 - 1.5,
                (y as f32) * 1.5 + 0.5,
                (idx as f32) * 0.5,
                -2.0 + (x as f32),
            ];
            let u = [
                10u32 + idx as u32,
                0x1234u32 + (x as u32 * 7 + y as u32 * 13),
                5u32 + (idx as u32) * 2,
                1000u32 + (y as u32) * 100 + (x as u32),
            ];
            let s = [
                (idx as i32) * 3 - 40,
                (x as i32) - (y as i32) * 4,
                -100 + (idx as i32) * 5,
                25 - (idx as i32) * 2,
            ];
            f4_init[idx] = f;
            u4_init[idx] = u;
            i4_init[idx] = s;

            let off = y * PADDED_PITCH as usize + x * 16;
            for c in 0..4 {
                f4_upload[off + c * 4..off + c * 4 + 4].copy_from_slice(&f[c].to_le_bytes());
                u4_upload[off + c * 4..off + c * 4 + 4].copy_from_slice(&u[c].to_le_bytes());
                i4_upload[off + c * 4..off + c * 4 + 4].copy_from_slice(&s[c].to_le_bytes());
            }
        }
    }

    let cs_hlsl = r#"
Texture2D<float4> g_src : register(t0);
SamplerState g_samp : register(s0);
RWTexture2D<float4> g_uav_f : register(u0);
RWTexture2D<uint4>  g_uav_u : register(u1);
RWTexture2D<int4>   g_uav_i : register(u2);
RWStructuredBuffer<float4> g_gather_out : register(u3);

[numthreads(6, 6, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 6u || dtid.y >= 6u) {
        return;
    }

    // Typed RWTexture2D load-modify-store across float4, uint4, and int4.
    float4 fv = g_uav_f[dtid.xy];
    g_uav_f[dtid.xy] = float4(
        fv.x + 10.0f,
        fv.y * 2.0f,
        fv.z - 0.5f,
        fv.w + (float)(dtid.x + dtid.y * 6u)
    );

    uint4 uv = g_uav_u[dtid.xy];
    g_uav_u[dtid.xy] = uint4(
        uv.x + 100u,
        uv.y ^ 0x55AAu,
        uv.z * 3u,
        uv.w + dtid.x + dtid.y * 16u
    );

    int4 iv = g_uav_i[dtid.xy];
    g_uav_i[dtid.xy] = int4(
        iv.x - 50,
        iv.y * -2,
        iv.z + 17,
        iv.w - (int)(dtid.x * 3u + dtid.y)
    );

    // Thread (0, 0) executes 5 Gather* sets (zero offset + 4 distinct non-zero texel offsets).
    if (dtid.x == 0u && dtid.y == 0u) {
        float2 uv_a = float2(2.0f / 6.0f, 2.0f / 6.0f); // quad (1, 1)
        float2 uv_b = float2(3.0f / 6.0f, 3.0f / 6.0f); // quad (2, 2)

        // Set 0: offset (0, 0) -> quad (1, 1)
        g_gather_out[0] = g_src.GatherRed(g_samp, uv_a);
        g_gather_out[1] = g_src.GatherGreen(g_samp, uv_a);
        g_gather_out[2] = g_src.GatherBlue(g_samp, uv_a);
        g_gather_out[3] = g_src.GatherAlpha(g_samp, uv_a);

        // Set 1: offset (+1, 0) -> quad (2, 1)
        g_gather_out[4] = g_src.GatherRed(g_samp, uv_a, int2(1, 0));
        g_gather_out[5] = g_src.GatherGreen(g_samp, uv_a, int2(1, 0));
        g_gather_out[6] = g_src.GatherBlue(g_samp, uv_a, int2(1, 0));
        g_gather_out[7] = g_src.GatherAlpha(g_samp, uv_a, int2(1, 0));

        // Set 2: offset (0, +1) -> quad (1, 2)
        g_gather_out[8]  = g_src.GatherRed(g_samp, uv_a, int2(0, 1));
        g_gather_out[9]  = g_src.GatherGreen(g_samp, uv_a, int2(0, 1));
        g_gather_out[10] = g_src.GatherBlue(g_samp, uv_a, int2(0, 1));
        g_gather_out[11] = g_src.GatherAlpha(g_samp, uv_a, int2(0, 1));

        // Set 3: offset (-1, +1) -> quad (1, 3)
        g_gather_out[12] = g_src.GatherRed(g_samp, uv_b, int2(-1, 1));
        g_gather_out[13] = g_src.GatherGreen(g_samp, uv_b, int2(-1, 1));
        g_gather_out[14] = g_src.GatherBlue(g_samp, uv_b, int2(-1, 1));
        g_gather_out[15] = g_src.GatherAlpha(g_samp, uv_b, int2(-1, 1));

        // Set 4: offset (+1, -1) -> quad (3, 1)
        g_gather_out[16] = g_src.GatherRed(g_samp, uv_b, int2(1, -1));
        g_gather_out[17] = g_src.GatherGreen(g_samp, uv_b, int2(1, -1));
        g_gather_out[18] = g_src.GatherBlue(g_samp, uv_b, int2(1, -1));
        g_gather_out[19] = g_src.GatherAlpha(g_samp, uv_b, int2(1, -1));
    }
}
"#;

    let (cs_spirv, cs_bindings) =
        compile_hlsl_opt("entry749_gather_rwtex_cs", cs_hlsl, "main", "cs_6_0", 0);
    let srv_slot = find_binding(&cs_bindings, 1, 0);
    let samp_slot = find_binding(&cs_bindings, 3, 0);
    let uav_f_slot = find_binding(&cs_bindings, 10, 0);
    let uav_u_slot = find_binding(&cs_bindings, 10, 1);
    let uav_i_slot = find_binding(&cs_bindings, 10, 2);
    let gather_buf_slot = find_binding(&cs_bindings, 4, 3);

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 749_002,
        cs_spirv,
        bindings: cs_bindings,
    };

    const GATHER_OUT_BYTES: u64 = 20 * 16;
    let tex_buf_bytes = (PADDED_PITCH * H) as u64;

    let resources = vec![
        make_buffer_spec(ID_SRC_UP, tex_buf_bytes, true, false),
        make_tex2d_spec(ID_SRC_TEX, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        make_buffer_spec(ID_F4_UP, tex_buf_bytes, true, false),
        make_buffer_spec(ID_U4_UP, tex_buf_bytes, true, false),
        make_buffer_spec(ID_I4_UP, tex_buf_bytes, true, false),
        make_tex2d_spec(ID_UAV_F4, W, H, DXGI_FORMAT_R32G32B32A32_FLOAT, false),
        make_tex2d_spec(ID_UAV_U4, W, H, DXGI_FORMAT_R32G32B32A32_UINT, false),
        make_tex2d_spec(ID_UAV_I4, W, H, DXGI_FORMAT_R32G32B32A32_SINT, false),
        make_buffer_spec(ID_GATHER_BUF, GATHER_OUT_BYTES, false, false),
        make_buffer_spec(ID_RB_F4, tex_buf_bytes, false, true),
        make_buffer_spec(ID_RB_U4, tex_buf_bytes, false, true),
        make_buffer_spec(ID_RB_I4, tex_buf_bytes, false, true),
        make_buffer_spec(ID_RB_GATHER, GATHER_OUT_BYTES, false, true),
    ];

    let dispatch_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: srv_slot,
            kind: 1,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: ID_SRC_TEX,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D_SRV_DIMENSION_TEXTURE2D,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: 1,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: samp_slot,
            kind: 3,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::Sampler {
                filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison_func: D3D12_COMPARISON_FUNC_NEVER,
                border_color: 0,
                custom_border_rgba: None,
                min_lod: 0.0,
                max_lod: 0.0,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: uav_f_slot,
            kind: 10,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageImage {
                resource_id: ID_UAV_F4,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: uav_u_slot,
            kind: 10,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageImage {
                resource_id: ID_UAV_U4,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: uav_i_slot,
            kind: 10,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageImage {
                resource_id: ID_UAV_I4,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: gather_buf_slot,
            kind: 4,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: ID_GATHER_BUF,
                offset: 0,
                size: GATHER_OUT_BYTES,
            },
        },
    ];

    let cmds = vec![
        // Upload all 4 textures with padded RowPitch = 512 (> Width * Bpp).
        barrier_cmd(
            ID_SRC_TEX,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            ID_UAV_F4,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            ID_UAV_U4,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            ID_UAV_I4,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_SRC_TEX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_SRC_UP,
            src_offset: 0,
            row_pitch: PADDED_PITCH,
            width: W,
            height: H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_UAV_F4,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_F4_UP,
            src_offset: 0,
            row_pitch: PADDED_PITCH,
            width: W,
            height: H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_UAV_U4,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_U4_UP,
            src_offset: 0,
            row_pitch: PADDED_PITCH,
            width: W,
            height: H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_UAV_I4,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_I4_UP,
            src_offset: 0,
            row_pitch: PADDED_PITCH,
            width: W,
            height: H,
            depth: 1,
        },
        // Transition textures to SRV / UAV for compute dispatch.
        barrier_cmd(
            ID_SRC_TEX,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_UAV_F4,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            ID_UAV_U4,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            ID_UAV_I4,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: cmp_pso.id,
            bindings: dispatch_bindings,
            x: 1,
            y: 1,
            z: 1,
        },
        // Transition UAV textures and gather buffer to COPY_SOURCE for padded readback.
        barrier_cmd(
            ID_UAV_F4,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_UAV_U4,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_UAV_I4,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_GATHER_BUF,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_F4,
            dst_offset: 0,
            row_pitch: PADDED_PITCH,
            width: W,
            height: H,
            src_tex_id: ID_UAV_F4,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_U4,
            dst_offset: 0,
            row_pitch: PADDED_PITCH,
            width: W,
            height: H,
            src_tex_id: ID_UAV_U4,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_I4,
            dst_offset: 0,
            row_pitch: PADDED_PITCH,
            width: W,
            height: H,
            src_tex_id: ID_UAV_I4,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB_GATHER,
            dst_offset: 0,
            src_id: ID_GATHER_BUF,
            src_offset: 0,
            num_bytes: GATHER_OUT_BYTES,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[
                (ID_SRC_UP, &src_upload),
                (ID_F4_UP, &f4_upload),
                (ID_U4_UP, &u4_upload),
                (ID_I4_UP, &i4_upload),
            ],
            &[
                (ID_RB_F4, tex_buf_bytes as usize),
                (ID_RB_U4, tex_buf_bytes as usize),
                (ID_RB_I4, tex_buf_bytes as usize),
                (ID_RB_GATHER, GATHER_OUT_BYTES as usize),
            ],
            &[],
            std::slice::from_ref(&cmp_pso),
            &cmds,
            None,
        )
        .expect("Gather + typed RWTexture2D execute_batch");

    // 1. Verify all 20 Gather* quads (5 offset sets x 4 channels).
    let gather_bytes = find_rb(&res.readback_buffers, ID_RB_GATHER);
    let expected_quads: [(usize, usize, &str); 5] = [
        (1, 1, "offset(0,0)"),
        (2, 1, "offset(+1,0)"),
        (1, 2, "offset(0,+1)"),
        (1, 3, "offset(-1,+1)"),
        (3, 1, "offset(+1,-1)"),
    ];
    let chan_names = ["GatherRed", "GatherGreen", "GatherBlue", "GatherAlpha"];
    let eps = 1.0 / 255.0 + 1e-4;
    for (qi, &(qx, qy, label)) in expected_quads.iter().enumerate() {
        for (ci, cname) in chan_names.iter().enumerate() {
            let slot = qi * 4 + ci;
            let got = read_rgba32f(gather_bytes, 16, 0, slot as u32);
            let exp = expected_gather_quad_6x6(&src_table, qx, qy, ci);
            for k in 0..4 {
                assert!(
                    (got[k] - exp[k]).abs() <= eps,
                    "{} {cname} {label} quad=({qx},{qy}) lane {k}: got={got:?} exp={exp:?}",
                    caps.device_name
                );
            }
        }
    }

    // 2. Verify all 36 texels of RWTexture2D<float4>, <uint4>, and <int4>.
    let rb_f4 = find_rb(&res.readback_buffers, ID_RB_F4);
    let rb_u4 = find_rb(&res.readback_buffers, ID_RB_U4);
    let rb_i4 = find_rb(&res.readback_buffers, ID_RB_I4);

    for y in 0..H {
        for x in 0..W {
            let idx = (y * W + x) as usize;
            let f0 = f4_init[idx];
            let exp_f = [
                f0[0] + 10.0,
                f0[1] * 2.0,
                f0[2] - 0.5,
                f0[3] + (x + y * 6) as f32,
            ];
            let got_f = read_rgba32f(rb_f4, PADDED_PITCH as usize, x, y);
            for c in 0..4 {
                assert!(
                    (got_f[c] - exp_f[c]).abs() < 1e-5,
                    "RWTexture2D<float4> ({x},{y}) chan {c}: got={got_f:?} exp={exp_f:?}"
                );
            }

            let u0 = u4_init[idx];
            let exp_u = [
                u0[0].wrapping_add(100),
                u0[1] ^ 0x55AA,
                u0[2].wrapping_mul(3),
                u0[3].wrapping_add(x + y * 16),
            ];
            let got_u = read_rgba32u(rb_u4, PADDED_PITCH as usize, x, y);
            assert_eq!(
                got_u, exp_u,
                "RWTexture2D<uint4> ({x},{y}): got={got_u:?} exp={exp_u:?}"
            );

            let i0 = i4_init[idx];
            let exp_i = [
                i0[0] - 50,
                i0[1] * -2,
                i0[2] + 17,
                i0[3] - (x * 3 + y) as i32,
            ];
            let got_i = read_rgba32i(rb_i4, PADDED_PITCH as usize, x, y);
            assert_eq!(
                got_i, exp_i,
                "RWTexture2D<int4> ({x},{y}): got={got_i:?} exp={exp_i:?}"
            );
        }
    }

    eprintln!(
        "[entry749] gather_typed_rwtex PASS on `{}`: gather_quads=20/20 rwtex_f4=36/36 rwtex_u4=36/36 rwtex_i4=36/36 padded_pitch={}",
        caps.device_name, PADDED_PITCH,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_SRC_UP,
            ID_SRC_TEX,
            ID_F4_UP,
            ID_U4_UP,
            ID_I4_UP,
            ID_UAV_F4,
            ID_UAV_U4,
            ID_UAV_I4,
            ID_GATHER_BUF,
            ID_RB_F4,
            ID_RB_U4,
            ID_RB_I4,
            ID_RB_GATHER,
        ],
        "gather_typed_rwtex",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Dynamic Reflection CubeMap Pipeline (Render 6 Faces via Per-Slice
//         RTVs -> Barrier -> Sample TextureCube in Same Command Submission)
// ============================================================================

#[test]
fn entry749_dynamic_reflection_cubemap_render_and_sample_same_submit() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("dynamic_cubemap_render") else {
        return;
    };

    const FACE_SZ: u32 = 16;
    const TILE_W: u32 = 8;
    const OUT_W: u32 = 6 * TILE_W; // 48
    const OUT_H: u32 = 16;

    const ID_VB: u64 = 749_301;
    const ID_CUBE: u64 = 749_302;
    const ID_OUT_RT: u64 = 749_303;
    const ID_RB: u64 = 749_304;
    const PSO_FACE: u64 = 749_311;
    const PSO_SAMPLE: u64 = 749_312;

    // 6 distinct face center colors (+X, -X, +Y, -Y, +Z, -Z); border uses channel-rotated (G, B, R, 255).
    let face_colors: [[u8; 4]; 6] = [
        [240, 30, 40, 255],  // +X
        [30, 230, 50, 255],  // -X
        [40, 70, 245, 255],  // +Y
        [245, 210, 25, 255], // -Y
        [225, 35, 215, 255], // +Z
        [25, 220, 235, 255], // -Z
    ];

    // Vertex buffer: 6 fullscreen triangles (18 vertices), each vertex = (float2 pos, float4 color).
    let tri_pos: [[f32; 2]; 3] = [[-1.0, -1.0], [-1.0, 3.0], [3.0, -1.0]];
    let mut vb_bytes = Vec::with_capacity(6 * 3 * 24);
    for col in &face_colors {
        let cf = [
            col[0] as f32 / 255.0,
            col[1] as f32 / 255.0,
            col[2] as f32 / 255.0,
            col[3] as f32 / 255.0,
        ];
        for p in &tri_pos {
            vb_bytes.extend_from_slice(&p[0].to_le_bytes());
            vb_bytes.extend_from_slice(&p[1].to_le_bytes());
            for c in &cf {
                vb_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
    }

    let face_vs_hlsl = r#"
struct VsIn {
    float2 pos : POSITION;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 0.0, 1.0);
    o.col = input.col;
    return o;
}
"#;
    let face_ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target {
    uint px = (uint)input.pos.x;
    uint py = (uint)input.pos.y;
    // Inner 8x8 core gets base face color; outer 4px border gets channel-rotated (G, B, R, 1).
    bool in_core = (px >= 4u && px < 12u && py >= 4u && py < 12u);
    if (in_core) {
        return input.col;
    }
    return float4(input.col.g, input.col.b, input.col.r, 1.0);
}
"#;

    let sample_vs_hlsl = r#"
struct VsOut {
    float4 pos : SV_Position;
};
VsOut main(uint vid : SV_VertexID) {
    float2 p = float2((vid == 2u) ? 3.0 : -1.0, (vid == 1u) ? 3.0 : -1.0);
    VsOut o;
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;
    let sample_ps_hlsl = r#"
TextureCube<float4> gCube : register(t0);
SamplerState gSamp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
};
float4 main(PsIn input) : SV_Target {
    uint px = (uint)input.pos.x;
    uint py = (uint)input.pos.y;
    uint face = min(px / 8u, 5u);
    // Top half (py < 8): exact center axis; bottom half (py >= 8): tilted into outer border.
    float off = (py < 8u) ? 0.0 : 0.78;
    float3 dir;
    if (face == 0u)      dir = float3( 1.0,  off,  off); // +X
    else if (face == 1u) dir = float3(-1.0,  off,  off); // -X
    else if (face == 2u) dir = float3( off,  1.0,  off); // +Y
    else if (face == 3u) dir = float3( off, -1.0,  off); // -Y
    else if (face == 4u) dir = float3( off,  off,  1.0); // +Z
    else                 dir = float3( off,  off, -1.0); // -Z
    return gCube.SampleLevel(gSamp, dir, 0.0);
}
"#;

    let (face_vs_spv, _) = compile_hlsl_opt("entry749_face.vs", face_vs_hlsl, "main", "vs_5_0", 0);
    let (face_ps_spv, _) = compile_hlsl_opt(
        "entry749_face.ps",
        face_ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (sample_vs_spv, _) =
        compile_hlsl_opt("entry749_sample.vs", sample_vs_hlsl, "main", "vs_5_0", 0);
    let (sample_ps_spv, sample_ps_b) = compile_hlsl_opt(
        "entry749_sample.ps",
        sample_ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cube_srv_slot = find_binding(&sample_ps_b, 1, 0);
    let cube_samp_slot = find_binding(&sample_ps_b, 3, 0);

    let face_pso = base_gfx_pso(
        PSO_FACE,
        face_vs_spv,
        face_ps_spv,
        Vec::new(),
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 8,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let sample_pso = base_gfx_pso(
        PSO_SAMPLE,
        sample_vs_spv,
        sample_ps_spv,
        sample_ps_b,
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let out_pitch = aligned_pitch(OUT_W * 4);
    let rb_bytes = (out_pitch * OUT_H) as usize;

    let resources = vec![
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_array_rtv_spec(ID_CUBE, FACE_SZ, FACE_SZ, 6, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_tex2d_spec(ID_OUT_RT, OUT_W, OUT_H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(ID_RB, rb_bytes as u64, false, true),
    ];

    let sample_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: cube_srv_slot,
            kind: 1,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: ID_CUBE,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D_SRV_DIMENSION_TEXTURECUBE,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: 6,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: cube_samp_slot,
            kind: 3,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::Sampler {
                filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison_func: D3D12_COMPARISON_FUNC_NEVER,
                border_color: 0,
                custom_border_rgba: None,
                min_lod: 0.0,
                max_lod: 0.0,
            },
        },
    ];

    // Single command submission: Pass 1 renders all 6 faces via per-slice RTVs -> Barrier -> Pass 2 samples TextureCube.
    let mut cmds = vec![
        barrier_cmd(
            ID_CUBE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 24)],
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, FACE_SZ as f32, FACE_SZ as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, FACE_SZ as i32, FACE_SZ as i32]]),
    ];

    for face in 0..6u32 {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: ID_CUBE,
            mip_slice: 0,
            first_array_slice: face,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: ID_CUBE,
                mip_slice: 0,
                first_array_slice: face,
                array_size: 1,
            }],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_FACE,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: face * 3,
            first_instance: 0,
        });
    }

    // Transition cubemap from RENDER_TARGET -> PIXEL_SHADER_RESOURCE and sample in Pass 2.
    cmds.push(barrier_cmd(
        ID_CUBE,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(barrier_cmd(
        ID_OUT_RT,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    ));
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ID_OUT_RT,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(ID_OUT_RT, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        OUT_W as f32,
        OUT_H as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        OUT_W as i32,
        OUT_H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_SAMPLE,
        bindings: sample_bindings,
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(barrier_cmd(
        ID_OUT_RT,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB,
        dst_offset: 0,
        row_pitch: out_pitch,
        width: OUT_W,
        height: OUT_H,
        src_tex_id: ID_OUT_RT,
        src_mip: 0,
        src_array_slice: 0,
    });

    let res = exec
        .execute_batch(
            &resources,
            &[(ID_VB, &vb_bytes)],
            &[(ID_RB, rb_bytes)],
            &[face_pso, sample_pso],
            &[],
            &cmds,
            None,
        )
        .expect("Dynamic cubemap render + sample execute_batch");

    let out_bytes = find_rb(&res.readback_buffers, ID_RB);
    let mut core_ok = 0u32;
    let mut border_ok = 0u32;

    for y in 0..OUT_H {
        for x in 0..OUT_W {
            let face = (x / TILE_W).min(5) as usize;
            let base = face_colors[face];
            let exp = if y < 8 {
                base
            } else {
                [base[1], base[2], base[0], 255]
            };
            let got = read_rgba8(out_bytes, out_pitch as usize, x, y);
            assert_eq!(
                got,
                exp,
                "cubemap face={face} pixel=({x},{y}) ({}): got={got:?} exp={exp:?}",
                if y < 8 { "core" } else { "border" }
            );
            if y < 8 {
                core_ok += 1;
            } else {
                border_ok += 1;
            }
        }
    }

    assert_eq!(core_ok, OUT_W * 8);
    assert_eq!(border_ok, OUT_W * 8);

    eprintln!(
        "[entry749] dynamic_cubemap_render PASS on `{}`: core={core_ok}/384 border={border_ok}/384 faces=6/6",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_VB, ID_CUBE, ID_OUT_RT, ID_RB],
        "dynamic_cubemap_render",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
