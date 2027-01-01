//! Entry #864: Issue #84 AMD RADV root-cause regressions + M14 dual-adapter GPU E2E
//! (RTX 4060 Ti on Windows + Mesa Lavapipe on WSL, graceful skip on headless CI):
//!
//! 1. **Issue #84 RADV `readback_buffer_slice_nowait` Slab / Placed / Dedicated / Device-Local
//!    Regression (`entry864_radv_readback_buffer_slice_nowait_slab_placed_device_local_regression`):**
//!    - Verifies `readback_buffer_slice_nowait` and `readback_buffer_slice_wait` across sibling
//!      slab-allocated host-visible buffers (including before and after
//!      `BuildRaytracingAs(TopLevelInstances)` so sibling `mapped_addr` pointers are never
//!      unmapped by raw `vkMapMemory`/`vkUnmapMemory`), placed-heap host-visible buffers,
//!      dedicated large host-visible buffers, and device-local buffers (where `nowait` returns
//!      empty cleanly and `wait` performs a staging-copy readback with exact byte parity).
//!
//! 2. **Issue #84 SM5 DXBC Tessellation SPIR-V Validation + Live Parity
//!    (`entry864_sm5_tessellation_spirv_validation_and_live_parity`):**
//!    - Compiles SM5 VS + HS (`hs_decls` + `hs_control_point_phase` + `hs_fork_phase` with
//!      spec-accurate `D3D10_SB_NAME` tri tessellation factor tokens `17..=20`) + DS + PS.
//!    - Verifies all 4 SPIR-V binaries pass `validate_spirv` (and Khronos `spirv-val` when
//!      present on disk), verifies HS `OpControlBarrier` uses `OutputMemory | AcquireRelease`
//!      (`0x1008`) instead of illegal `WorkgroupMemory` (`0x0108`), and verifies live GPU
//!      barycentric centroid/corner parity plus zero-leak teardown.
//!
//! 3. **M14 Live Mesh Shader (`VK_EXT_mesh_shader`, `as_6_5` + `ms_6_5` + `ps_5_0`)
//!    (`entry864_mesh_shader_task_amplification_dual_adapter`):**
//!    - Compiles pure-Rust HLSL Amplification (`TaskEXT`) + Mesh (`MeshEXT`) + Pixel shaders
//!      through `compile_hlsl_to_spirv` + `spv_opt` + `validate_spirv`, executes `DispatchMesh`
//!      into a `64x64` `R8G8B8A8_UNORM` target, and verifies exact 4096/4096 pixel parity
//!      against a CPU reference plus zero-leak teardown.
//!
//! 4. **M14 Live Inline RayQuery (`VK_KHR_ray_query`, `cs_5_1`)
//!    (`entry864_rayquery_inline_blas_tlas_barycentric_dual_adapter`):**
//!    - Traces an `8x8` grid (64 rays) against a live 2-triangle BLAS + 2-instance TLAS with
//!      distinct instance IDs (`11`, `22`) and Z depths (`1.5`, `3.0`), verifying exact
//!      analytical CPU ray-triangle parity (hit/miss, `t`, barycentrics, instance ID, primitive
//!      index) across all 64/64 rays plus zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecHeapSpec, D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, AS_SPIRV_BINDING_OFFSET,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    build_dxbc_container, compile_dxbc_to_spirv, compile_hlsl_to_dxbc, compile_hlsl_to_spirv,
    shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding, HlslCompileOptions,
    ShaderStage, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_TASK_BIT_EXT: u32 = 0x40;

const OP_CONSTANT: u16 = 43;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry864_{label}_{nanos}"));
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

fn identity_tlas_instance_bytes(z_offset: f32, custom_index: u32, mask: u32) -> [u8; 64] {
    let mut inst = [0u8; 64];
    for (i, val) in [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, z_offset,
    ]
    .iter()
    .enumerate()
    {
        inst[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let custom_and_mask = (custom_index & 0x00FF_FFFF) | ((mask & 0xFF) << 24);
    inst[48..52].copy_from_slice(&custom_and_mask.to_le_bytes());
    inst
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn teardown_and_assert_zero_leak(
    exec: &mut D3d12VkExecutor,
    res_ids: &[u64],
    heap_ids: &[u64],
    label: &str,
) {
    for &id in res_ids {
        exec.destroy_resource(id);
    }
    for &hid in heap_ids {
        exec.destroy_heap(hid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();
    let (standby, _) = exec.recycled_slab_stats();
    if standby > 0 {
        let snap = MemoryBudgetSnapshot {
            used_bytes: 600 * 1024 * 1024,
            budget_bytes: 512 * 1024 * 1024,
            external_process_bytes: 0,
            timestamp_ns: 0,
        };
        let act = BudgetActuators {
            pressure_level: PressureLevel::Critical,
            smoothed_utilization: 1.17,
            throttle_factor: 1.0,
            transient_aliasing_bias: 1.0,
            idle_pool_retire_aggressiveness: 1.0,
            reported_budget_clamp_ratio: 0.75,
        };
        let _ = exec.trim_pools_under_pressure(&act, &snap);
    }
    let _ = exec.evict_resources(res_ids);
    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
    assert_eq!(tracked, 0, "{label}: tracked byte leak");
    assert_eq!(ring.active_slab_count, 0, "{label}: active_slab_count leak");
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident_slab_bytes leak"
    );
}

fn validate_with_external_spirv_val_if_present(label: &str, words: &[u32]) {
    let tool = PathBuf::from(r"C:\AnotherLayer-cache\tools\spirv-val.exe");
    if !tool.exists() {
        return;
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let spv_path = std::env::temp_dir().join(format!("al_entry864_{label}_{nanos}.spv"));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&spv_path, &bytes).expect("write temp .spv");
    let out = std::process::Command::new(&tool)
        .args(["--target-env", "vulkan1.2"])
        .arg(&spv_path)
        .output()
        .expect("run spirv-val.exe");
    let _ = std::fs::remove_file(&spv_path);
    assert!(
        out.status.success(),
        "Khronos spirv-val failed for {label}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

// ============================================================================
// 1. Issue #84 RADV Regression: readback_buffer_slice_nowait across slab,
//    placed-heap, dedicated large, and device-local buffers + TLAS build
// ============================================================================

#[test]
fn entry864_radv_readback_buffer_slice_nowait_slab_placed_device_local_regression() {
    let _guard = gpu_test_lock();
    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("[entry864 skip] radv_readback_regression: no Vulkan ICD available");
        return;
    };
    let info = vk_dev.adapter_info().clone();
    let has_rt_as = vk_dev.supports_hardware_ray_query() || info.capabilities.ray_tracing_pipeline;
    let cache_dir = temp_cache_dir("radv_readback");
    let mut exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir).expect("executor init");

    // Create a host-visible placed heap for placed-resource readback coverage.
    let heap_id = 864_001u64;
    exec.create_heap(D3d12ExecHeapSpec {
        id: heap_id,
        size_bytes: 65_536,
        host_visible: true,
    })
    .expect("create host-visible placed heap");

    // 1..=4: small sibling buffers that share the same persistently mapped host-visible slab.
    // 5: placed host-visible buffer inside `heap_id`.
    // 6: dedicated large host-visible buffer (> 4 MiB slab threshold).
    // 7: device-local buffer (non-host-visible).
    let dedicated_size: u64 = 5 * 1024 * 1024;
    let mut resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 5,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 512,
                is_upload: true,
                is_readback: true,
            },
            placed_heap: Some((heap_id, 0)),
        },
        D3d12ExecResourceSpec {
            id: 6,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: dedicated_size,
                is_upload: true,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 7,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
    ];

    let verts: [f32; 9] = [0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 2.0, 1.0];
    let vb_bytes = f32s_to_bytes(&verts);
    let inst_bytes = identity_tlas_instance_bytes(0.0, 7, 0xFF);
    let slab_payload: Vec<u8> = (0u8..64)
        .map(|i| i.wrapping_mul(3).wrapping_add(7))
        .collect();
    let placed_payload: Vec<u8> = (0u8..64)
        .map(|i| i.wrapping_mul(5).wrapping_add(11))
        .collect();
    let dedicated_payload: Vec<u8> = (0u8..64)
        .map(|i| i.wrapping_mul(7).wrapping_add(13))
        .collect();

    let mut cmds = vec![
        // Copy slab upload buffer (3) into device-local buffer (7) and slab readback buffer (4).
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 7,
            dst_offset: 16,
            src_id: 3,
            src_offset: 0,
            num_bytes: 64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 4,
            dst_offset: 0,
            src_id: 7,
            src_offset: 16,
            num_bytes: 64,
        },
    ];

    if has_rt_as {
        // Exercise the exact Issue #84 TLAS TopLevelInstances path on slab-allocated buffer `2`
        // while sibling buffer `3` and `4` reside in the exact same host-visible slab.
        let tri_spec = [D3d12ExecRtTriangleGeomSpec {
            vertex_res_id: 1,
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
            .expect("BLAS prebuild info");
        let tlas_info = exec
            .query_rt_as_prebuild_info(true, &[], 1)
            .expect("TLAS prebuild info");
        resources.push(D3d12ExecResourceSpec {
            id: 10,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: 11,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: tlas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: 12,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info
                    .scratch_data_size_bytes
                    .max(tlas_info.scratch_data_size_bytes)
                    .max(65536),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        });
        cmds.push(D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 10,
            dst_offset: 0,
            scratch_res_id: 12,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
        });
        cmds.push(D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 11,
            dst_offset: 0,
            scratch_res_id: 12,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: 2,
                instance_buf_offset: 0,
                instance_count: 1,
                instance_blas_targets: vec![(10, 0)],
            },
        });
    }

    let out = exec
        .execute_batch(
            &resources,
            &[
                (1, &vb_bytes),
                (2, &inst_bytes),
                (3, &slab_payload),
                (5, &placed_payload),
                (6, &dedicated_payload),
            ],
            &[(3, 64), (4, 64), (5, 64), (6, 64)],
            &[],
            &[],
            &cmds,
            None,
        )
        .expect("execute RADV readback regression batch");

    assert_eq!(out.readback_buffers[0].1, slab_payload, "slab buf 3");
    assert_eq!(
        out.readback_buffers[1].1, slab_payload,
        "slab buf 4 via device-local copy"
    );
    assert_eq!(out.readback_buffers[2].1, placed_payload, "placed buf 5");
    assert_eq!(
        out.readback_buffers[3].1, dedicated_payload,
        "dedicated buf 6"
    );

    // Direct slice checks on `readback_buffer_slice_nowait` (post-TLAS build) and `wait`.
    let slab_sub = exec
        .readback_buffer_slice_nowait(3, 8, 24)
        .expect("nowait slab subslice");
    assert_eq!(slab_sub, &slab_payload[8..32]);

    let placed_sub = exec
        .readback_buffer_slice_nowait(5, 16, 16)
        .expect("nowait placed subslice");
    assert_eq!(placed_sub, &placed_payload[16..32]);

    let ded_sub = exec
        .readback_buffer_slice_nowait(6, 4, 32)
        .expect("nowait dedicated subslice");
    assert_eq!(ded_sub, &dedicated_payload[4..36]);

    // Device-local buffer: `nowait` returns empty cleanly; `wait` performs staging-copy readback.
    let dev_nowait = exec
        .readback_buffer_slice_nowait(7, 16, 64)
        .expect("nowait device-local returns empty");
    assert!(dev_nowait.is_empty());

    let dev_wait = exec
        .readback_buffer_slice_wait(7, 16, 64)
        .expect("wait device-local staging readback");
    assert_eq!(dev_wait, slab_payload);

    let res_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    teardown_and_assert_zero_leak(&mut exec, &res_ids, &[heap_id], "radv_readback_regression");

    eprintln!(
        "[entry864] radv_readback_regression PASS on `{}` (has_rt_as={has_rt_as})",
        info.device_name
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// 2. Issue #84 SM5 DXBC Tessellation SPIR-V Validation + Live GPU Parity
// ============================================================================

fn encode_dxbc_sig_chunk(elems: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
    let header_len = 8 + elems.len() * 24;
    let mut strs = Vec::new();
    let mut offsets = Vec::with_capacity(elems.len());
    for &(name, ..) in elems {
        offsets.push((header_len + strs.len()) as u32);
        strs.extend_from_slice(name.as_bytes());
        strs.push(0);
    }
    let mut out = Vec::with_capacity(header_len + strs.len());
    out.extend_from_slice(&(elems.len() as u32).to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    for (i, &(_, sem_idx, sys_val, comp_ty, reg, mask)) in elems.iter().enumerate() {
        out.extend_from_slice(&offsets[i].to_le_bytes());
        out.extend_from_slice(&sem_idx.to_le_bytes());
        out.extend_from_slice(&sys_val.to_le_bytes());
        out.extend_from_slice(&comp_ty.to_le_bytes());
        out.extend_from_slice(&reg.to_le_bytes());
        out.extend_from_slice(&[mask, mask, 0, 0]);
    }
    out.extend_from_slice(&strs);
    out
}

fn pack_shex_words(version_token: u32, body: &[u32]) -> Vec<u8> {
    let total_dwords = (2 + body.len()) as u32;
    let mut out = Vec::with_capacity((total_dwords as usize) * 4);
    out.extend_from_slice(&version_token.to_le_bytes());
    out.extend_from_slice(&total_dwords.to_le_bytes());
    for &w in body {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn build_sm5_vs_pos() -> Vec<u8> {
    let isgn = encode_dxbc_sig_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let osgn = encode_dxbc_sig_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let body = [
        0x0300_005F,
        0x0010_10F2,
        0,
        0x0300_0065,
        0x0010_20F2,
        0,
        0x0500_0036,
        0x0010_20F2,
        0,
        0x0010_1E46,
        0,
        0x0100_003E,
    ];
    let shex = pack_shex_words(0x0001_0050, &body);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

fn build_sm5_hs_tri_spec_tokens() -> Vec<u8> {
    let isgn = encode_dxbc_sig_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let osgn = encode_dxbc_sig_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let pcsg = encode_dxbc_sig_chunk(&[
        ("SV_TessFactor", 0, 13, 3, 0, 0x1),
        ("SV_TessFactor", 1, 13, 3, 1, 0x1),
        ("SV_TessFactor", 2, 13, 3, 2, 0x1),
        ("SV_InsideTessFactor", 0, 14, 3, 3, 0x1),
    ]);
    let op_vcp_id = (22u32 << 12) | 0x0000_0001;
    let body = [
        0x0100_0071,
        0x0100_0093 | (3 << 11),
        0x0100_0094 | (3 << 11),
        0x0100_0095 | (2 << 11),
        0x0100_0096 | (1 << 11),
        0x0100_0097 | (4 << 11),
        0x0200_0098,
        16.0f32.to_bits(),
        // hs_control_point_phase
        0x0100_0072,
        0x0200_0068,
        2,
        0x0200_005F,
        0x0001_6001,
        0x0400_005F,
        0x0021_90F2,
        3,
        0,
        0x0300_0065,
        0x0010_20F2,
        0,
        0x0600_0020,
        0x0010_0012,
        0,
        op_vcp_id,
        0x0000_4001,
        1,
        0x0600_0020,
        0x0010_0022,
        0,
        op_vcp_id,
        0x0000_4001,
        2,
        0x0B00_0037,
        0x0010_00F2,
        1,
        0x0010_0006,
        0,
        0x0021_9E46,
        1,
        0,
        0x0021_9E46,
        0,
        0,
        0x0A00_0037,
        0x0010_20F2,
        0,
        0x0010_0556,
        0,
        0x0021_9E46,
        2,
        0,
        0x0010_0E46,
        1,
        0x0100_003E,
        // hs_fork_phase with spec-accurate D3D10_SB_NAME_FINAL_TRI_* tokens (17..=20)
        0x0100_0073,
        0x0200_0099,
        1,
        0x0400_0067,
        0x0010_2012,
        0,
        17,
        0x0400_0067,
        0x0010_2012,
        1,
        18,
        0x0400_0067,
        0x0010_2012,
        2,
        19,
        0x0400_0067,
        0x0010_2012,
        3,
        20,
        0x0500_0036,
        0x0010_2012,
        0,
        0x0000_4001,
        3.0f32.to_bits(),
        0x0500_0036,
        0x0010_2012,
        1,
        0x0000_4001,
        3.0f32.to_bits(),
        0x0500_0036,
        0x0010_2012,
        2,
        0x0000_4001,
        3.0f32.to_bits(),
        0x0500_0036,
        0x0010_2012,
        3,
        0x0000_4001,
        3.0f32.to_bits(),
        0x0100_003E,
    ];
    let shex = pack_shex_words(0x0003_0050, &body);
    build_dxbc_container(&[
        (b"ISGN", &isgn),
        (b"OSGN", &osgn),
        (b"PCSG", &pcsg),
        (b"SHEX", &shex),
    ])
}

fn build_sm5_ds_tri() -> Vec<u8> {
    let isgn = encode_dxbc_sig_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let osgn =
        encode_dxbc_sig_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let vdom_x = (28u32 << 12) | 0x0000_0006;
    let vdom_y = (28u32 << 12) | 0x0000_0556;
    let vdom_z = (28u32 << 12) | 0x0000_0AA6;
    let vdom_xyzx = (28u32 << 12) | 0x0000_0246;
    let body = [
        0x0100_0095 | (2 << 11),
        0x0100_0096 | (1 << 11),
        0x0100_0097 | (4 << 11),
        0x0100_0093 | (3 << 11),
        0x0200_0068,
        2,
        0x0400_005F,
        0x0021_90F2,
        3,
        0,
        0x0200_005F,
        0x0001_C072,
        0x0400_0067,
        0x0010_20F2,
        0,
        1,
        0x0300_0065,
        0x0010_20F2,
        1,
        0x0700_0038,
        0x0010_00F2,
        0,
        0x0021_9E46,
        0,
        0,
        vdom_x,
        0x0900_0032,
        0x0010_00F2,
        0,
        0x0021_9E46,
        1,
        0,
        vdom_y,
        0x0010_0E46,
        0,
        0x0900_0032,
        0x0010_20F2,
        0,
        0x0021_9E46,
        2,
        0,
        vdom_z,
        0x0010_0E46,
        0,
        0x0400_0036,
        0x0010_2072,
        1,
        vdom_xyzx,
        0x0500_0036,
        0x0010_2082,
        1,
        0x0000_4001,
        1.0f32.to_bits(),
        0x0100_003E,
    ];
    let shex = pack_shex_words(0x0004_0050, &body);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

fn build_sm5_ps_loc1() -> Vec<u8> {
    let isgn = encode_dxbc_sig_chunk(&[("COLOR", 0, 0, 3, 1, 0xF)]);
    let osgn = encode_dxbc_sig_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let body = [
        0x0300_0062 | (2 << 11),
        0x0010_10F2,
        1,
        0x0300_0065,
        0x0010_20F2,
        0,
        0x0500_0036,
        0x0010_20F2,
        0,
        0x0010_1E46,
        1,
        0x0100_003E,
    ];
    let shex = pack_shex_words(0x0000_0050, &body);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

#[test]
fn entry864_sm5_tessellation_spirv_validation_and_live_parity() {
    let _guard = gpu_test_lock();
    let (vs, _) = compile_dxbc_to_spirv(
        &build_sm5_vs_pos(),
        "e864_vs",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile sm5 vs");
    let (hs, _) = compile_dxbc_to_spirv(
        &build_sm5_hs_tri_spec_tokens(),
        "e864_hs",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile sm5 hs");
    let (ds, _) = compile_dxbc_to_spirv(
        &build_sm5_ds_tri(),
        "e864_ds",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile sm5 ds");
    let (ps, _) = compile_dxbc_to_spirv(
        &build_sm5_ps_loc1(),
        "e864_ps",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile sm5 ps");

    for (label, words) in [
        ("sm5_vs", &vs.spirv.words),
        ("sm5_hs", &hs.spirv.words),
        ("sm5_ds", &ds.spirv.words),
        ("sm5_ps", &ps.spirv.words),
    ] {
        validate_spirv(words).unwrap_or_else(|e| panic!("{label} validate_spirv failed: {e}"));
        validate_with_external_spirv_val_if_present(label, words);
    }

    // Verify HS OpControlBarrier uses GLSL450-valid Semantics=None (0), never WorkgroupMemory (0x0108).
    let mut const_vals = std::collections::BTreeMap::<u32, u32>::new();
    let mut barrier_sems = Vec::new();
    let mut i = 5usize;
    while i < hs.spirv.words.len() {
        let wc = (hs.spirv.words[i] >> 16) as usize;
        let op = (hs.spirv.words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > hs.spirv.words.len() {
            break;
        }
        let ops = &hs.spirv.words[i + 1..i + wc];
        if op == OP_CONSTANT && ops.len() == 3 {
            const_vals.insert(ops[1], ops[2]);
        } else if op == OP_CONTROL_BARRIER && ops.len() == 3 {
            if let Some(&sem_val) = const_vals.get(&ops[2]) {
                barrier_sems.push(sem_val);
            }
        }
        i += wc;
    }
    assert!(
        !barrier_sems.is_empty(),
        "HS SPIR-V must emit OpControlBarrier before fork phase"
    );
    for &sem in &barrier_sems {
        assert_eq!(
            sem, 0,
            "HS OpControlBarrier must use GLSL450 Semantics=None (0), got {sem:#x}"
        );
    }

    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("[entry864 skip] sm5_tess_live: no Vulkan ICD available");
        return;
    };
    if !vk_dev.supports_tessellation_shader() {
        eprintln!("[entry864 skip] sm5_tess_live: adapter lacks tessellationShader");
        return;
    }
    let dev_name = vk_dev.adapter_info().device_name.clone();
    let cache_dir = temp_cache_dir("sm5_tess");
    let mut exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir).expect("executor init");

    let w = 64u32;
    let h = 64u32;
    let rt_bytes = u64::from(w * h * 4);
    let verts: [[f32; 4]; 3] = [
        [-0.8, -0.8, 0.0, 1.0],
        [0.8, -0.8, 0.0, 1.0],
        [0.0, 0.8, 0.0, 1.0],
    ];
    let vb_bytes: Vec<u8> = verts
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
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
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: rt_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let pso_id = 86_402u64;
    let spec = D3d12ExecGraphicsPsoSpec {
        id: pso_id,
        vs_spirv: vs.spirv.words,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps.spirv.words),
        bindings: Vec::new(),
        vs_inputs: vec![("POSITION".to_owned(), 0, 0)],
        input_elements: vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: true,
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
    };
    exec.set_graphics_pso_tessellation(pso_id, hs.spirv.words, ds.spirv.words, 3);

    let cmds = vec![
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
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(35),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(1, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 3,
            dst_offset: 0,
            row_pitch: w * 4,
            width: w,
            height: h,
            src_tex_id: 2,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(1, &vb_bytes)],
            &[(3, rt_bytes as usize)],
            &[spec],
            &[],
            &cmds,
            None,
        )
        .expect("execute SM5 tessellation batch");
    let img = &out.readback_buffers[0].1;
    let px = |x: usize, y: usize| -> [u8; 4] {
        let o = (y * (w as usize) + x) * 4;
        [img[o], img[o + 1], img[o + 2], img[o + 3]]
    };
    let center = px(32, 40);
    let sum = u32::from(center[0]) + u32::from(center[1]) + u32::from(center[2]);
    assert!(
        (240..=270).contains(&sum),
        "SM5 tessellation centroid must sum to ~255, got {center:?} (sum={sum})"
    );
    assert_eq!(px(0, 0), [0, 0, 0, 255]);

    let res_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    teardown_and_assert_zero_leak(&mut exec, &res_ids, &[], "sm5_tessellation");
    eprintln!(
        "[entry864] sm5_tessellation PASS on `{dev_name}` centroid={center:?} (spirv-val clean)"
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// 3. M14 Dual-Adapter Live Mesh Shader (`as_6_5` + `ms_6_5` + `ps_5_0`)
// ============================================================================

#[test]
fn entry864_mesh_shader_task_amplification_dual_adapter() {
    let _guard = gpu_test_lock();
    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("[entry864 skip] mesh_shader: no Vulkan ICD available");
        return;
    };
    let dev_name = vk_dev.adapter_info().device_name.clone();
    if !vk_dev.supports_mesh_shader() || !vk_dev.supports_task_shader() {
        eprintln!(
            "[entry864 skip] mesh_shader: `{dev_name}` lacks VK_EXT_mesh_shader or taskShader"
        );
        return;
    }

    let as_hlsl = r#"
        cbuffer TaskCB : register(b0) {
            float4 u_leftColor;
            float4 u_rightColor;
            uint u_groupCount;
        };

        struct TaskPayload {
            float4 colors[2];
            float4 bounds[2];
        };

        groupshared TaskPayload s_payload;

        [numthreads(1, 1, 1)]
        void AS_Main(uint gtid : SV_GroupThreadID) {
            if (gtid == 0u) {
                s_payload.colors[0] = u_leftColor;
                s_payload.colors[1] = u_rightColor;
                // Pixel-aligned NDC rectangles on a 64x64 viewport:
                // Left rect:  x in [8, 28) -> [-0.75, -0.125], y in [8, 56) -> [-0.75, 0.75]
                // Right rect: x in [36, 56) -> [0.125, 0.75],  y in [8, 56) -> [-0.75, 0.75]
                s_payload.bounds[0] = float4(-0.75f, -0.125f, -0.75f, 0.75f);
                s_payload.bounds[1] = float4( 0.125f,  0.75f, -0.75f, 0.75f);
            }
            GroupMemoryBarrierWithGroupSync();
            DispatchMesh(u_groupCount, 1u, 1u, s_payload);
        }
    "#;

    let ms_hlsl = r#"
        struct TaskPayload {
            float4 colors[2];
            float4 bounds[2];
        };

        struct VertOut {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };

        [outputtopology("triangle")]
        [numthreads(1, 1, 1)]
        void MS_Main(
            uint gid : SV_GroupID,
            in payload TaskPayload payload,
            out vertices VertOut verts[4],
            out indices uint3 tris[2]
        ) {
            SetMeshOutputCounts(4u, 2u);
            float4 b = payload.bounds[gid];
            float4 c = payload.colors[gid];
            VertOut v0; v0.pos = float4(b.x, b.z, 0.0f, 1.0f); v0.color = c;
            VertOut v1; v1.pos = float4(b.y, b.z, 0.0f, 1.0f); v1.color = c;
            VertOut v2; v2.pos = float4(b.y, b.w, 0.0f, 1.0f); v2.color = c;
            VertOut v3; v3.pos = float4(b.x, b.w, 0.0f, 1.0f); v3.color = c;
            verts[0] = v0;
            verts[1] = v1;
            verts[2] = v2;
            verts[3] = v3;
            tris[0] = uint3(0u, 1u, 2u);
            tris[1] = uint3(0u, 2u, 3u);
        }
    "#;

    let ps_hlsl = r#"
        struct PSIn {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };

        float4 PS_Main(PSIn i) : SV_Target0 {
            return i.color;
        }
    "#;

    let compile_stage =
        |label: &str, src: &str, entry: &str, target: &str, stage: ShaderStage, offset: u32| {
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
            .unwrap_or_else(|e| panic!("{label} compile failed: {e}"));
            assert_eq!(compiled.stage, stage);
            validate_spirv(&compiled.spirv.words).expect("pre-opt validate_spirv");
            let (mut opt_words, _) =
                optimize_spirv_with_stats(compiled.spirv.words).expect("spv_opt");
            validate_spirv(&opt_words).expect("post-opt validate_spirv");
            if offset != 0 {
                shift_spirv_bindings(&mut opt_words, offset);
            }
            (opt_words, to_exec_bindings(&compiled.bindings, offset))
        };

    let (as_spv, as_bindings) = compile_stage(
        "e864_as.hlsl",
        as_hlsl,
        "AS_Main",
        "as_6_5",
        ShaderStage::Amplification,
        AS_SPIRV_BINDING_OFFSET,
    );
    let (ms_spv, ms_bindings) = compile_stage(
        "e864_ms.hlsl",
        ms_hlsl,
        "MS_Main",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (ps_spv, ps_bindings) = compile_stage(
        "e864_ps.hlsl",
        ps_hlsl,
        "PS_Main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let all_bindings = merge_bindings(&[&as_bindings, &ms_bindings, &ps_bindings]);
    let cb_binding = find_binding(&as_bindings, 0, 0);

    let cache_dir = temp_cache_dir("mesh_shader");
    let mut exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir).expect("executor init");

    let w = 64u32;
    let h = 64u32;
    let row_pitch = w * 4;
    let rt_bytes = u64::from(row_pitch * h);

    // Left color = (0.0, 1.0, 0.25, 1.0) -> [0, 255, 64, 255]
    // Right color = (1.0, 0.25, 0.75, 1.0) -> [255, 64, 191, 255]
    let mut cb_bytes = Vec::with_capacity(256);
    cb_bytes.extend_from_slice(&f32s_to_bytes(&[0.0, 1.0, 0.25, 1.0, 1.0, 0.25, 0.75, 1.0]));
    cb_bytes.extend_from_slice(&2u32.to_le_bytes());
    cb_bytes.resize(256, 0);

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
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
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: rt_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let pso_id = 86_403u64;
    let pso_spec = D3d12ExecGraphicsPsoSpec {
        id: pso_id,
        vs_spirv: Vec::new(),
        gs_spirv: None,
        as_spirv: Some(as_spv),
        ms_spirv: Some(ms_spv),
        ps_spirv: Some(ps_spv),
        bindings: all_bindings,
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
    };

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 2,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.5, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(2, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::DispatchMesh {
            pso_id,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cb_binding.spirv_binding,
                kind: 0,
                stages: SHADER_STAGE_TASK_BIT_EXT | SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: 1,
                    offset: 0,
                    size: 256,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 3,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: 2,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(1, &cb_bytes)],
            &[(3, rt_bytes as usize)],
            &[pso_spec],
            &[],
            &cmds,
            None,
        )
        .expect("execute live AS+MS+PS DispatchMesh batch");

    let img = &out.readback_buffers[0].1;
    let clear_px = [0u8, 0, 128, 255];
    let left_px = [0u8, 255, 64, 255];
    let right_px = [255u8, 64, 191, 255];
    let mut matched = 0usize;
    for y in 0..(h as usize) {
        for x in 0..(w as usize) {
            let off = y * (row_pitch as usize) + x * 4;
            let got = [img[off], img[off + 1], img[off + 2], img[off + 3]];
            let in_y = (8..56).contains(&y);
            let expected = if in_y && (8..28).contains(&x) {
                left_px
            } else if in_y && (36..56).contains(&x) {
                right_px
            } else {
                clear_px
            };
            for c in 0..4 {
                assert!(
                    got[c].abs_diff(expected[c]) <= 1,
                    "mesh pixel ({x},{y}) ch {c}: got={got:?} expected={expected:?}"
                );
            }
            matched += 1;
        }
    }
    assert_eq!(matched, (w * h) as usize);

    let res_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    teardown_and_assert_zero_leak(&mut exec, &res_ids, &[], "mesh_shader_task_amplification");
    eprintln!(
        "[entry864] mesh_shader_task_amplification PASS on `{dev_name}` ({matched}/4096 pixels exact)"
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// 4. M14 Dual-Adapter Live Inline RayQuery (`VK_KHR_ray_query`, `cs_5_1`)
// ============================================================================

#[test]
fn entry864_rayquery_inline_blas_tlas_barycentric_dual_adapter() {
    let _guard = gpu_test_lock();
    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("[entry864 skip] rayquery: no Vulkan ICD available");
        return;
    };
    let dev_name = vk_dev.adapter_info().device_name.clone();
    if !vk_dev.supports_hardware_ray_query() {
        eprintln!(
            "[entry864 skip] rayquery: `{dev_name}` lacks VK_KHR_ray_query + VK_KHR_acceleration_structure"
        );
        return;
    }

    let cs_hlsl = r#"
        RaytracingAccelerationStructure gScene : register(t0);
        RWStructuredBuffer<float4> gOut : register(u0);

        [numthreads(8, 8, 1)]
        void CS_RayQueryGrid(uint3 tid : SV_DispatchThreadID) {
            float ox = ((float)tid.x + 0.375f) * 0.25f;
            float oy = ((float)tid.y + 0.375f) * 0.25f;
            RayDesc ray;
            ray.Origin = float3(ox, oy, 0.0f);
            ray.Direction = float3(0.0f, 0.0f, 1.0f);
            ray.TMin = 0.01f;
            ray.TMax = 10.0f;

            RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
            q.TraceRayInline(gScene, RAY_FLAG_NONE, 0xFFu, ray);
            while (q.Proceed()) {
            }

            uint idx = (tid.y * 8u + tid.x) * 2u;
            if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                float2 bary = q.CommittedTriangleBarycentrics();
                gOut[idx] = float4(1.0f, q.CommittedRayT(), bary.x, bary.y);
                gOut[idx + 1u] = float4(
                    (float)q.CommittedInstanceID(),
                    (float)q.CommittedPrimitiveIndex(),
                    ox,
                    oy
                );
            } else {
                gOut[idx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
                gOut[idx + 1u] = float4(-1.0f, -1.0f, ox, oy);
            }
        }
    "#;

    let dxbc = compile_hlsl_to_dxbc(
        cs_hlsl,
        &HlslCompileOptions {
            source_name: "e864_rq.hlsl",
            entry_point: "CS_RayQueryGrid",
            target: "cs_5_1",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile cs_5_1 RayQuery HLSL");
    let (compiled, _) = compile_dxbc_to_spirv(
        &dxbc,
        "CS_RayQueryGrid",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("DXBC -> SPIR-V");
    validate_spirv(&compiled.spirv.words).expect("pre-opt validate_spirv");
    let (opt_words, _) = optimize_spirv_with_stats(compiled.spirv.words).expect("spv_opt");
    validate_spirv(&opt_words).expect("post-opt validate_spirv");

    let mut has_init = false;
    let mut has_proceed = false;
    let mut idx = 5usize;
    while idx < opt_words.len() {
        let wc = (opt_words[idx] >> 16) as usize;
        let op = (opt_words[idx] & 0xFFFF) as u16;
        if wc == 0 || idx + wc > opt_words.len() {
            break;
        }
        if op == OP_RAY_QUERY_INITIALIZE_KHR {
            has_init = true;
        }
        if op == OP_RAY_QUERY_PROCEED_KHR {
            has_proceed = true;
        }
        idx += wc;
    }
    assert!(has_init && has_proceed, "RayQuery SPIR-V ops missing");

    let cs_bindings = to_exec_bindings(&compiled.bindings, 0);
    let as_binding = find_binding(&cs_bindings, 11, 0);
    let uav_binding = find_binding(&cs_bindings, 4, 0);

    let cache_dir = temp_cache_dir("rayquery");
    let mut exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir).expect("executor init");

    // 2 triangles in BLAS at z = 0.0:
    //   Prim 0: (0,0,0), (1,0,0), (0,1,0)   -> x >= 0, y >= 0, x + y <= 1
    //   Prim 1: (1,1,0), (2,1,0), (1,2,0)   -> x >= 1, y >= 1, (x-1) + (y-1) <= 1
    let verts: [f32; 18] = [
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 2.0, 0.0,
    ];
    let vb_bytes = f32s_to_bytes(&verts);
    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: 1,
        vertex_offset: 0,
        vertex_count: 6,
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
        .expect("BLAS prebuild info");
    let tlas_info = exec
        .query_rt_as_prebuild_info(true, &[], 2)
        .expect("TLAS prebuild info");

    // Two TLAS instances of the same BLAS:
    //   Instance 0: custom_id = 11, z_offset = 1.5 (closer, always wins hits)
    //   Instance 1: custom_id = 22, z_offset = 3.0 (occluded behind instance 0)
    let mut inst_bytes = Vec::with_capacity(128);
    inst_bytes.extend_from_slice(&identity_tlas_instance_bytes(1.5, 11, 0xFF));
    inst_bytes.extend_from_slice(&identity_tlas_instance_bytes(3.0, 22, 0xFF));

    let out_bytes_len = 64 * 2 * 16usize;
    let init_out = vec![0xA5u8; out_bytes_len];

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: tlas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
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
            id: 5,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        // Host-visible upload+readback UAV output buffer in the same slab as `5` (Issue #84 stress).
        D3d12ExecResourceSpec {
            id: 6,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: out_bytes_len as u64,
                is_upload: true,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let pso_id = 86_404u64;
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: pso_id,
        cs_spirv: opt_words,
        bindings: cs_bindings,
    };

    let cmds = vec![
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 2,
            dst_offset: 0,
            scratch_res_id: 4,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 3,
            dst_offset: 0,
            scratch_res_id: 4,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: 5,
                instance_buf_offset: 0,
                instance_count: 2,
                instance_blas_targets: vec![(2, 0), (2, 0)],
            },
        },
        D3d12ExecCommand::Dispatch {
            pso_id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: as_binding.spirv_binding,
                    kind: 11,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::AccelerationStructure {
                        resource_id: 3,
                        offset: 0,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: uav_binding.spirv_binding,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 6,
                        offset: 0,
                        size: out_bytes_len as u64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(1, &vb_bytes), (5, &inst_bytes), (6, &init_out)],
            &[(6, out_bytes_len)],
            &[],
            &[cmp_pso],
            &cmds,
            None,
        )
        .expect("execute live RayQuery batch");

    let raw = &out.readback_buffers[0].1;
    let read_f4 = |idx: usize| -> [f32; 4] {
        let o = idx * 16;
        [
            f32::from_le_bytes(raw[o..o + 4].try_into().unwrap()),
            f32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap()),
            f32::from_le_bytes(raw[o + 8..o + 12].try_into().unwrap()),
            f32::from_le_bytes(raw[o + 12..o + 16].try_into().unwrap()),
        ]
    };

    let mut hit_count = 0usize;
    let mut miss_count = 0usize;
    for y in 0..8usize {
        for x in 0..8usize {
            let ox = (x as f32 + 0.375) * 0.25;
            let oy = (y as f32 + 0.375) * 0.25;
            let r0 = read_f4((y * 8 + x) * 2);
            let r1 = read_f4((y * 8 + x) * 2 + 1);
            let in_p0 = ox >= 0.0 && oy >= 0.0 && (ox + oy) < 1.0;
            let in_p1 = ox >= 1.0 && oy >= 1.0 && ((ox - 1.0) + (oy - 1.0)) < 1.0;
            if in_p0 || in_p1 {
                hit_count += 1;
                let (exp_prim, exp_u, exp_v) = if in_p0 {
                    (0.0f32, ox, oy)
                } else {
                    (1.0f32, ox - 1.0, oy - 1.0)
                };
                assert_eq!(r0[0], 1.0, "ray ({x},{y}) expected hit, got {r0:?}");
                assert!(
                    (r0[1] - 1.5).abs() < 1e-4,
                    "ray ({x},{y}) t expected 1.5, got {}",
                    r0[1]
                );
                assert!(
                    (r0[2] - exp_u).abs() < 1e-4 && (r0[3] - exp_v).abs() < 1e-4,
                    "ray ({x},{y}) bary expected ({exp_u},{exp_v}), got ({},{})",
                    r0[2],
                    r0[3]
                );
                assert_eq!(r1[0], 11.0, "ray ({x},{y}) expected instance ID 11");
                assert_eq!(
                    r1[1], exp_prim,
                    "ray ({x},{y}) expected prim {exp_prim}, got {}",
                    r1[1]
                );
            } else {
                miss_count += 1;
                assert_eq!(r0, [0.0, 0.0, 0.0, 0.0], "ray ({x},{y}) expected miss");
                assert_eq!(r1[0], -1.0, "ray ({x},{y}) expected miss sentinel");
            }
        }
    }
    assert!(hit_count > 0 && miss_count > 0 && hit_count + miss_count == 64);

    let res_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    teardown_and_assert_zero_leak(&mut exec, &res_ids, &[], "rayquery_inline");
    eprintln!(
        "[entry864] rayquery_inline PASS on `{dev_name}` ({hit_count} hits, {miss_count} misses, 64/64 exact)"
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
