//! Entry #511: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for
//! deferred async `ResolveQueryData` pipelining and per-interval `UPLOAD` ring
//! hazard tracking in `D3d12VkExecutor`.
//!
//! Covers:
//! 1. Triple-buffered (`FRAME_SLOTS = 3`) async `ResolveQueryData` (timestamps +
//!    occlusion queries) combined with disjoint `UPLOAD` CBV ring slices across
//!    18 pipelined frames (`sync_wait = false`, `readback_targets = &[]`), proving
//!    zero false `upload_hazard_waiters` stalls on disjoint slices, exact GPU
//!    timestamp & occlusion readbacks via `wait_queue_timeline` +
//!    `readback_buffer_slice_nowait`, zero leaks, and `tracked_allocated_bytes() == 0`.
//! 2. Overlapping `UPLOAD` slice writes (`[0..256)` overwritten across 16 back-to-back
//!    async compute dispatches without manual waits), proving per-interval hazard
//!    tracking prevents data corruption and teardown leaves `tracked_allocated_bytes() == 0`.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12ExecUploadSlice, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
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

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_RESOURCE_DIM_TEX2D: u32 = 3;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_QUERY_HEAP_TYPE_OCCLUSION: u32 = 0;
const D3D12_QUERY_HEAP_TYPE_TIMESTAMP: u32 = 1;
const D3D12_QUERY_TYPE_OCCLUSION: u32 = 0;
const D3D12_QUERY_TYPE_TIMESTAMP: u32 = 2;

const FULLSCREEN_TRI_VS: &str = r#"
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

const SOLID_CBV_PS: &str = r#"
cbuffer ColorCB : register(b0) {
    float4 g_color;
};
float4 main() : SV_Target0 {
    return g_color;
}
"#;

const WRITE_SLOT_CS: &str = r#"
cbuffer WriteParams : register(b0) {
    uint g_slot;
    uint g_value;
    uint g_pad0;
    uint g_pad1;
};
RWByteAddressBuffer g_out : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    g_out.Store(g_slot * 4u, g_value);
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
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry511")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry511_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry511 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry511] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        info.device_name, info.vendor_id, info.device_id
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

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, register: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
        .spirv_binding
}

fn compile_and_check_hlsl(
    src: &str,
    entry: &str,
    target: &str,
    binding_offset: u32,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let source_name = format!("entry511_{target}.hlsl");
    let compiled = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: &source_name,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("compile {target} failed: {e:?}"));
    let mut words = compiled.spirv.words;
    if binding_offset > 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words).unwrap_or_else(|e| panic!("pre-opt validate {target} failed: {e:?}"));
    let (opt1, _) =
        optimize_spirv_with_stats(words).unwrap_or_else(|e| panic!("opt1 {target} failed: {e:?}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("post-opt validate {target} failed: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("opt2 {target} failed: {e:?}"));
    assert_eq!(opt1, opt2, "{target}: optimizer must be idempotent");
    let specs = to_exec_bindings(&compiled.bindings, binding_offset);
    (opt1, specs)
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

fn tex_spec(
    id: u64,
    dimension: u32,
    width: u32,
    height: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: D3D12_CMP_ALWAYS,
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
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

#[test]
fn entry511_triple_buffered_async_query_resolve_and_disjoint_upload_ring_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("triple_buf_async_queries") else {
        return;
    };

    let (vs_words, _) = compile_and_check_hlsl(FULLSCREEN_TRI_VS, "main", "vs_6_6", 0);
    let (ps_words, ps_bindings) =
        compile_and_check_hlsl(SOLID_CBV_PS, "main", "ps_6_6", PS_SPIRV_BINDING_OFFSET);
    let cbv_binding_idx = find_binding(&ps_bindings, 0, 0);

    const FRAME_SLOTS: usize = 3;
    const TOTAL_FRAMES: usize = 18;
    const CB_STRIDE: u64 = 256;
    const TS_SLOT_STRIDE: u64 = 16;
    const OCC_BASE_OFF: u64 = 64;
    const OCC_SLOT_STRIDE: u64 = 8;

    const RES_CB_RING: u64 = 1001;
    const RES_QUERY_RB: u64 = 1002;
    const RES_RT: u64 = 1003;
    const QH_TS: u64 = 2001;
    const QH_OCC: u64 = 2002;
    const PSO_GFX: u64 = 3001;

    exec.create_query_heap(
        QH_TS,
        D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
        (FRAME_SLOTS * 2) as u32,
    )
    .expect("create timestamp query heap");
    exec.create_query_heap(QH_OCC, D3D12_QUERY_HEAP_TYPE_OCCLUSION, FRAME_SLOTS as u32)
        .expect("create occlusion query heap");

    let resources = [
        buf_spec(RES_CB_RING, CB_STRIDE * (FRAME_SLOTS as u64), true, false),
        buf_spec(RES_QUERY_RB, 256, false, true),
        tex_spec(
            RES_RT,
            D3D12_RESOURCE_DIM_TEX2D,
            4,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
    ];

    let gfx_pso = make_gfx_pso(
        PSO_GFX,
        vs_words,
        ps_words,
        ps_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let mut slot_timelines: [Option<(usize, u64)>; FRAME_SLOTS] = [None; FRAME_SLOTS];
    let mut verified_slots = 0usize;
    let mut async_ts_batches = 0usize;

    let verify_slot = |exec: &mut D3d12VkExecutor, slot: usize, qslot: usize, tv: u64| {
        exec.wait_queue_timeline(qslot, tv)
            .expect("wait_queue_timeline for completed slot");
        let ts_bytes = exec
            .readback_buffer_slice_nowait(
                RES_QUERY_RB,
                (slot as u64) * TS_SLOT_STRIDE,
                TS_SLOT_STRIDE as usize,
            )
            .expect("readback timestamp slice");
        assert_eq!(ts_bytes.len(), 16);
        let t0 = u64::from_le_bytes(ts_bytes[0..8].try_into().unwrap());
        let t1 = u64::from_le_bytes(ts_bytes[8..16].try_into().unwrap());
        assert!(
            t0 > 0 && t1 >= t0,
            "slot {slot} timestamps must be non-zero and monotonic: start={t0}, end={t1}"
        );

        let occ_bytes = exec
            .readback_buffer_slice_nowait(
                RES_QUERY_RB,
                OCC_BASE_OFF + (slot as u64) * OCC_SLOT_STRIDE,
                OCC_SLOT_STRIDE as usize,
            )
            .expect("readback occlusion slice");
        assert_eq!(occ_bytes.len(), 8);
        let samples = u64::from_le_bytes(occ_bytes[0..8].try_into().unwrap());
        assert_eq!(
            samples, 16,
            "slot {slot} 4x4 fullscreen triangle must pass 16 occlusion samples"
        );
    };

    for frame_idx in 0..TOTAL_FRAMES {
        let slot = frame_idx % FRAME_SLOTS;
        if let Some((qslot, tv)) = slot_timelines[slot].take() {
            verify_slot(&mut exec, slot, qslot, tv);
            verified_slots += 1;
        }

        let mut cb_bytes = [0u8; CB_STRIDE as usize];
        let r = ((frame_idx + 1) as f32) / (TOTAL_FRAMES as f32);
        let color = [r, 0.25f32, 0.75f32, 1.0f32];
        for (i, f) in color.iter().enumerate() {
            cb_bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        let cb_off = (slot as u64) * CB_STRIDE;
        let upload_slice = [D3d12ExecUploadSlice::new(RES_CB_RING, cb_off, &cb_bytes)];

        // Because slot `slot` was already awaited (or never submitted yet), frames in other
        // ring slots MUST NOT cause a false upload hazard wait.
        let waiters = exec.upload_hazard_waiters(&upload_slice);
        assert!(
            waiters.is_empty(),
            "frame {frame_idx} slot {slot}: disjoint upload ring slice must not stall on other in-flight slots"
        );

        let commands = vec![
            D3d12ExecCommand::EndQuery {
                query_heap_id: QH_TS,
                query_type: D3D12_QUERY_TYPE_TIMESTAMP,
                index: (slot * 2) as u32,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: RES_RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RES_RT, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
            D3d12ExecCommand::BeginQuery {
                query_heap_id: QH_OCC,
                query_type: D3D12_QUERY_TYPE_OCCLUSION,
                index: slot as u32,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_GFX,
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: cbv_binding_idx,
                    kind: 0,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: RES_CB_RING,
                        offset: cb_off,
                        size: CB_STRIDE,
                    },
                }],
            },
            D3d12ExecCommand::EndQuery {
                query_heap_id: QH_OCC,
                query_type: D3D12_QUERY_TYPE_OCCLUSION,
                index: slot as u32,
            },
            D3d12ExecCommand::EndQuery {
                query_heap_id: QH_TS,
                query_type: D3D12_QUERY_TYPE_TIMESTAMP,
                index: (slot * 2 + 1) as u32,
            },
            D3d12ExecCommand::ResolveQueryData {
                query_heap_id: QH_TS,
                query_type: D3D12_QUERY_TYPE_TIMESTAMP,
                start_index: (slot * 2) as u32,
                num_queries: 2,
                dst_res_id: RES_QUERY_RB,
                aligned_dst_offset: (slot as u64) * TS_SLOT_STRIDE,
            },
            D3d12ExecCommand::ResolveQueryData {
                query_heap_id: QH_OCC,
                query_type: D3D12_QUERY_TYPE_OCCLUSION,
                start_index: slot as u32,
                num_queries: 1,
                dst_res_id: RES_QUERY_RB,
                aligned_dst_offset: OCC_BASE_OFF + (slot as u64) * OCC_SLOT_STRIDE,
            },
        ];

        let res = exec
            .execute_batch_on_queue_slices(
                D3d12ExecQueueKind::Direct,
                if frame_idx == 0 { &resources } else { &[] },
                &upload_slice,
                &[],
                if frame_idx == 0 {
                    std::slice::from_ref(&gfx_pso)
                } else {
                    &[]
                },
                &[],
                &commands,
                &[],
                &[],
                false,
                None,
            )
            .expect("execute pipelined frame batch");

        assert_eq!(res.draw_calls, 1);
        assert!(res.readback_buffers.is_empty());
        let tv = res
            .submitted_timeline_val
            .expect("direct queue submit must return timeline value");
        if res.resolved_queries.is_empty() {
            async_ts_batches += 1;
        }
        slot_timelines[slot] = Some((res.submitted_queue_slot, tv));
    }

    for (slot, entry) in slot_timelines.iter_mut().enumerate() {
        if let Some((qslot, tv)) = entry.take() {
            verify_slot(&mut exec, slot, qslot, tv);
            verified_slots += 1;
        }
    }
    assert_eq!(verified_slots, TOTAL_FRAMES);
    assert_eq!(
        async_ts_batches, TOTAL_FRAMES,
        "all {TOTAL_FRAMES} frames should resolve timestamps directly on GPU without CPU fallback"
    );

    exec.destroy_query_heap(QH_TS);
    exec.destroy_query_heap(QH_OCC);
    exec.destroy_resource(RES_CB_RING);
    exec.destroy_resource(RES_QUERY_RB);
    exec.destroy_resource(RES_RT);
    exec.wait_all_pending_submissions()
        .expect("drain pending submissions on teardown");
    let (buf_ids, img_ids) = exec.materialized_ids();
    assert!(buf_ids.is_empty(), "leaked buffers: {buf_ids:?}");
    assert!(img_ids.is_empty(), "leaked images: {img_ids:?}");
    assert_eq!(
        exec.tracked_allocated_bytes(),
        0,
        "VRAM leak detected after teardown"
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry511_overlapping_upload_slice_hazard_waits_safely_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("overlapping_upload_hazard") else {
        return;
    };

    let (cs_words, cs_bindings) = compile_and_check_hlsl(WRITE_SLOT_CS, "main", "cs_6_6", 0);
    let cbv_binding = find_binding(&cs_bindings, 0, 0);
    let uav_binding = find_binding(&cs_bindings, 4, 0);

    const ITERATIONS: u32 = 16;
    const RES_UPLOAD_CB: u64 = 4001;
    const RES_OUT_UAV: u64 = 4002;
    const PSO_CS: u64 = 5001;

    let resources = [
        buf_spec(RES_UPLOAD_CB, 256, true, false),
        buf_spec(RES_OUT_UAV, u64::from(ITERATIONS) * 4, false, true),
    ];
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_words,
        bindings: cs_bindings,
    };

    for i in 0..ITERATIONS {
        let expected_val = 0xA500_0000u32 | (i + 1);
        let mut cb_bytes = [0u8; 256];
        cb_bytes[0..4].copy_from_slice(&i.to_le_bytes());
        cb_bytes[4..8].copy_from_slice(&expected_val.to_le_bytes());
        let upload_slice = [D3d12ExecUploadSlice::new(RES_UPLOAD_CB, 0, &cb_bytes)];

        let commands = vec![D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS,
            x: 1,
            y: 1,
            z: 1,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cbv_binding,
                    kind: 0,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: RES_UPLOAD_CB,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: uav_binding,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: RES_OUT_UAV,
                        offset: 0,
                        size: u64::from(ITERATIONS) * 4,
                    },
                },
            ],
        }];

        // Intentionally submit with `sync_wait = false` and overwrite the SAME `[0..256)`
        // upload slice on every iteration so per-interval hazard tracking must synchronize.
        let res = exec
            .execute_batch_on_queue_slices(
                D3d12ExecQueueKind::Direct,
                if i == 0 { &resources } else { &[] },
                &upload_slice,
                &[],
                &[],
                if i == 0 {
                    std::slice::from_ref(&cmp_pso)
                } else {
                    &[]
                },
                &commands,
                &[],
                &[],
                false,
                None,
            )
            .expect("execute overlapping upload dispatch");
        assert_eq!(res.compute_dispatches, 1);
    }

    let out_bytes = exec
        .readback_buffer_bytes_wait(RES_OUT_UAV, (ITERATIONS * 4) as usize)
        .expect("readback UAV output");
    assert_eq!(out_bytes.len(), (ITERATIONS * 4) as usize);
    for i in 0..ITERATIONS {
        let got = u32::from_le_bytes(
            out_bytes[(i * 4) as usize..(i * 4 + 4) as usize]
                .try_into()
                .unwrap(),
        );
        let expected = 0xA500_0000u32 | (i + 1);
        assert_eq!(
            got, expected,
            "iteration {i}: overlapping upload slice corrupted GPU input (got 0x{got:08X}, expected 0x{expected:08X})"
        );
    }

    exec.destroy_resource(RES_UPLOAD_CB);
    exec.destroy_resource(RES_OUT_UAV);
    exec.wait_all_pending_submissions()
        .expect("drain pending submissions");
    let (buf_ids, img_ids) = exec.materialized_ids();
    assert!(buf_ids.is_empty(), "leaked buffers: {buf_ids:?}");
    assert!(img_ids.is_empty(), "leaked images: {img_ids:?}");
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
