use al_rhi::d3d12_vk_exec::{
    compile_shader_container_to_spirv, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::{
    build_m8_dxil_compute_dxbc, build_m8_dxil_pixel_dxbc, build_m8_dxil_vertex_dxbc, WaveTarget,
};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

fn binding_kind_code(kind: al_shader::DxbcBindingKind) -> u32 {
    match kind {
        al_shader::DxbcBindingKind::ConstantBuffer => 0,
        al_shader::DxbcBindingKind::TextureSrv => 1,
        al_shader::DxbcBindingKind::StructuredSrv => 2,
        al_shader::DxbcBindingKind::Sampler => 3,
        al_shader::DxbcBindingKind::StructuredUav => 4,
        al_shader::DxbcBindingKind::BindlessTextureArray => 5,
        al_shader::DxbcBindingKind::BindlessStorageBufferArray => 6,
        al_shader::DxbcBindingKind::BindlessSamplerArray => 7,
        al_shader::DxbcBindingKind::TextureSrvArray => 8,
        al_shader::DxbcBindingKind::UavCounter => 9,
        al_shader::DxbcBindingKind::StorageImage => 10,
        al_shader::DxbcBindingKind::AccelerationStructure => 11,
    }
}

fn to_exec_bindings(bindings: &[al_shader::DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            spirv_binding: b.spirv_binding,
        })
        .collect()
}

fn make_gfx_pso_spec(
    id: u64,
    vs_words: Vec<u32>,
    ps_words: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtfs = [0u32; 8];
    rtfs[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: vs_words,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_words),
        bindings,
        vs_inputs: vec![("POSITION".to_owned(), 0, 0), ("TEXCOORD".to_owned(), 0, 1)],
        input_elements: vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        fill_mode: 3,
        cull_mode: 1,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: 2,
        depth_bounds_test_enable: false,
        blend_enable: [false; 8],
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: rtfs,
        dsv_format: 0,
    }
}

fn triangle_vb_bytes() -> Vec<u8> {
    let mut vb = Vec::new();
    for (px, py, u, v) in [
        (-0.8f32, -0.8f32, 0.25f32, 0.25f32),
        (0.8, -0.8, 0.75, 0.25),
        (0.0, 0.8, 0.5, 0.75),
    ] {
        for f in [px, py, 0.0, 1.0, u, v] {
            vb.extend_from_slice(&f.to_le_bytes());
        }
    }
    vb
}

#[test]
fn graphics_bindless_descriptor_array_transitions_uploaded_and_rendered_srvs() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        return;
    };
    let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

    let (_, vs, _) = compile_shader_container_to_spirv(
        &build_m8_dxil_vertex_dxbc(),
        "gfx_bindless_sync_vs",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile DXIL VS");
    let (_, ps, _) = compile_shader_container_to_spirv(
        &build_m8_dxil_pixel_dxbc(),
        "gfx_bindless_sync_ps",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile DXIL PS");

    let mut gfx_bindings = to_exec_bindings(&vs.bindings);
    gfx_bindings.extend(to_exec_bindings(&ps.bindings));
    gfx_bindings.push(D3d12ExecShaderBindingSpec {
        kind: 5, // BindlessTexArr
        register: 0,
        spirv_binding: 48,
    });
    gfx_bindings.sort_by_key(|b| b.spirv_binding);
    gfx_bindings.dedup_by_key(|b| b.spirv_binding);

    let gfx_pso = make_gfx_pso_spec(100, vs.spirv.words, ps.spirv.words, gfx_bindings);

    let vb = triangle_vb_bytes();
    let mut cbv = Vec::new();
    for f in [1.0f32, 0.0, 0.0, 0.0] {
        cbv.extend_from_slice(&f.to_le_bytes());
    }
    let mut tex = Vec::new();
    for _ in 0..16 {
        tex.extend_from_slice(&[220u8, 120, 48, 255]);
    }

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
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 6,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 64,
                height: 64,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 7,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 16,
                height: 16,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
    ];

    const ITERS: usize = 100;
    let mut missing_transition_iters = 0usize;
    let mut total_srv_barriers_observed = 0usize;

    for iter in 0..ITERS {
        // Batch 1: put tex 3 into TRANSFER_DST (CopyBufferToTexture) and RT 7 into TRANSFER_DST (ClearRtv)
        let initial_uploads = [
            (1u64, cbv.as_slice()),
            (2, vb.as_slice()),
            (6, tex.as_slice()),
        ];
        exec.execute_batch(
            if iter == 0 { &resources } else { &[] },
            if iter == 0 { &initial_uploads } else { &[] },
            &[],
            if iter == 0 {
                std::slice::from_ref(&gfx_pso)
            } else {
                &[]
            },
            &[],
            &[
                D3d12ExecCommand::CopyBufferToTexture {
                    dst_tex_id: 3,
                    dst_mip: 0,
                    dst_x: 0,
                    dst_y: 0,
                    src_buf_id: 6,
                    src_offset: 0,
                    row_pitch: 16,
                    width: 4,
                    height: 4,
                },
                D3d12ExecCommand::ClearRtv {
                    resource_id: 7,
                    mip_slice: 0,
                    color: [0.1, 0.2, 0.3, 1.0],
                    rects: Vec::new(),
                },
            ],
            None,
        )
        .expect("prep batch");

        // Batch 2: bind RTV 4 and draw using DescriptorArray containing BOTH tex 3 and RT 7
        let draw_res = exec
            .execute_batch(
                &[],
                &[],
                &[],
                &[],
                &[],
                &[
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![(4, 0)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 64, 64]]),
                    D3d12ExecCommand::SetTopology(4),
                    D3d12ExecCommand::SetVertexBuffers {
                        start_slot: 0,
                        views: vec![(2, 0, 24)],
                    },
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: 100,
                        bindings: vec![D3d12ExecBoundSlot {
                            spirv_binding: 48,
                            kind: 5,
                            stages: 0x10,
                            payload: D3d12ExecResolvedBinding::DescriptorArray(vec![
                                (
                                    0,
                                    D3d12ExecResolvedBinding::TextureSrv {
                                        resource_id: 3,
                                        most_detailed_mip: 0,
                                        mip_levels: 1,
                                    },
                                ),
                                (
                                    1,
                                    D3d12ExecResolvedBinding::TextureSrv {
                                        resource_id: 7,
                                        most_detailed_mip: 0,
                                        mip_levels: 1,
                                    },
                                ),
                            ]),
                        }],
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                ],
                None,
            )
            .expect("draw with bindless DescriptorArray");

        // Iter 0 also transitions RTV 4 from UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL (+1 barrier).
        let rtv_barriers = usize::from(iter == 0);
        let srv_barriers = draw_res.vk_barriers.saturating_sub(rtv_barriers);
        total_srv_barriers_observed += srv_barriers;
        if srv_barriers < 2 {
            missing_transition_iters += 1;
        }
    }

    eprintln!(
        "[bindless_gfx_srv_transitions] iters={ITERS} expected_srv_barriers={} observed_srv_barriers={total_srv_barriers_observed} missing_transition_iters={missing_transition_iters}",
        ITERS * 2
    );
    assert_eq!(
        missing_transition_iters, 0,
        "bindless graphics DescriptorArray missed SRV layout transitions in {missing_transition_iters}/{ITERS} iterations (observed {total_srv_barriers_observed}/{} SRV barriers)",
        ITERS * 2
    );
}

#[test]
fn compute_bindless_descriptor_array_transitions_uploaded_srvs() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        return;
    };
    let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

    let (_, cs, _) = compile_shader_container_to_spirv(
        &build_m8_dxil_compute_dxbc(),
        "cmp_bindless_sync_cs",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile DXIL CS");

    let mut cmp_bindings = to_exec_bindings(&cs.bindings);
    cmp_bindings.push(D3d12ExecShaderBindingSpec {
        kind: 5, // BindlessTexArr
        register: 0,
        spirv_binding: 48,
    });
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 200,
        cs_spirv: cs.spirv.words,
        bindings: cmp_bindings,
    };

    let mut cmp_cbv = Vec::new();
    for f in [3.0f32, 0.0, 0.0, 0.0] {
        cmp_cbv.extend_from_slice(&f.to_le_bytes());
    }
    let mut cmp_in = Vec::new();
    for i in 0..8u32 {
        cmp_in.extend_from_slice(&(i as f32 + 2.0).to_le_bytes());
    }
    let mut tex = Vec::new();
    for _ in 0..16 {
        tex.extend_from_slice(&[220u8, 120, 48, 255]);
    }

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
            id: 13,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 6,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
    ];

    const ITERS: usize = 100;
    let mut missing_transition_iters = 0usize;
    let mut total_srv_barriers_observed = 0usize;

    for iter in 0..ITERS {
        let initial_uploads = [
            (13u64, cmp_cbv.as_slice()),
            (10, cmp_in.as_slice()),
            (6, tex.as_slice()),
        ];
        exec.execute_batch(
            if iter == 0 { &resources } else { &[] },
            if iter == 0 { &initial_uploads } else { &[] },
            &[],
            &[],
            if iter == 0 {
                std::slice::from_ref(&cmp_pso)
            } else {
                &[]
            },
            &[D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: 3,
                dst_mip: 0,
                dst_x: 0,
                dst_y: 0,
                src_buf_id: 6,
                src_offset: 0,
                row_pitch: 16,
                width: 4,
                height: 4,
            }],
            None,
        )
        .expect("upload tex 3");

        let dispatch_res = exec
            .execute_batch(
                &[],
                &[],
                &[],
                &[],
                &[],
                &[D3d12ExecCommand::Dispatch {
                    pso_id: 200,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: 0,
                            kind: 0,
                            stages: 0x20,
                            payload: D3d12ExecResolvedBinding::UniformBuffer {
                                resource_id: 13,
                                offset: 0,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: 16,
                            kind: 2,
                            stages: 0x20,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: 10,
                                offset: 0,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: 32,
                            kind: 4,
                            stages: 0x20,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: 11,
                                offset: 0,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: 48,
                            kind: 5,
                            stages: 0x20,
                            payload: D3d12ExecResolvedBinding::DescriptorArray(vec![(
                                0,
                                D3d12ExecResolvedBinding::TextureSrv {
                                    resource_id: 3,
                                    most_detailed_mip: 0,
                                    mip_levels: 1,
                                },
                            )]),
                        },
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                }],
                None,
            )
            .expect("compute dispatch with DescriptorArray");

        // Dispatch always emits 2 global RW barriers (pre + post dispatch).
        // The image layout transition for tex 3 must add +1 (total >= 3).
        let srv_barriers = dispatch_res.vk_barriers.saturating_sub(2);
        total_srv_barriers_observed += srv_barriers;
        if srv_barriers < 1 {
            missing_transition_iters += 1;
        }
    }

    eprintln!(
        "[bindless_cmp_srv_transitions] iters={ITERS} expected_srv_barriers={ITERS} observed_srv_barriers={total_srv_barriers_observed} missing_transition_iters={missing_transition_iters}"
    );
    assert_eq!(
        missing_transition_iters, 0,
        "bindless compute DescriptorArray missed SRV layout transitions in {missing_transition_iters}/{ITERS} iterations"
    );
}

#[test]
fn graphics_bindless_multi_pass_end_to_end_pixel_parity() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        return;
    };
    let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

    let (_, vs, _) = compile_shader_container_to_spirv(
        &build_m8_dxil_vertex_dxbc(),
        "multipass_vs",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile DXIL VS");
    let (_, ps, _) = compile_shader_container_to_spirv(
        &build_m8_dxil_pixel_dxbc(),
        "multipass_ps",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile DXIL PS");

    let mut gfx_bindings = to_exec_bindings(&vs.bindings);
    gfx_bindings.extend(to_exec_bindings(&ps.bindings));
    gfx_bindings.push(D3d12ExecShaderBindingSpec {
        kind: 5, // BindlessTexArr
        register: 0,
        spirv_binding: 48,
    });
    gfx_bindings.sort_by_key(|b| b.spirv_binding);
    gfx_bindings.dedup_by_key(|b| b.spirv_binding);

    let gfx_pso = make_gfx_pso_spec(101, vs.spirv.words, ps.spirv.words, gfx_bindings);

    let vb = triangle_vb_bytes();
    let mut cbv = Vec::new();
    for f in [1.0f32, 0.0, 0.0, 0.0] {
        cbv.extend_from_slice(&f.to_le_bytes());
    }
    let mut tex = Vec::new();
    for _ in 0..16 {
        tex.extend_from_slice(&[220u8, 120, 48, 255]);
    }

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
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 6,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 64,
                height: 64,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 7,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 64,
                height: 64,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 5,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 64 * 64 * 4,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    const FRAMES: usize = 100;
    let mut missing_pass2_transitions = 0usize;
    let mut last_readback: Option<Vec<u8>> = None;

    for frame in 0..FRAMES {
        // Pass 1: upload tex 3 on frame 0 and render into RT A (id 7) -> leaves RT A in COLOR_ATTACHMENT_OPTIMAL
        let mut p1_cmds = Vec::new();
        if frame == 0 {
            p1_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: 3,
                dst_mip: 0,
                dst_x: 0,
                dst_y: 0,
                src_buf_id: 6,
                src_offset: 0,
                row_pitch: 16,
                width: 4,
                height: 4,
            });
        }
        p1_cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: 7,
                mip_slice: 0,
                color: [0.86, 0.47, 0.19, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![(7, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 64, 64]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(2, 0, 24)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 101,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: 0,
                        kind: 0,
                        stages: 0x11,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: 1,
                            offset: 0,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 16,
                        kind: 1,
                        stages: 0x10,
                        payload: D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: 3,
                            most_detailed_mip: 0,
                            mip_levels: 1,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 24,
                        kind: 3,
                        stages: 0x10,
                        payload: D3d12ExecResolvedBinding::Sampler {
                            filter: 0x15,
                            address_u: 1,
                            address_v: 1,
                            address_w: 1,
                            mip_lod_bias: 0.0,
                            max_anisotropy: 1,
                            comparison_func: 1,
                            min_lod: 0.0,
                            max_lod: 1000.0,
                        },
                    },
                ],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ]);

        let initial_uploads = [
            (1u64, cbv.as_slice()),
            (2, vb.as_slice()),
            (6, tex.as_slice()),
        ];
        exec.execute_batch(
            if frame == 0 { &resources } else { &[] },
            if frame == 0 { &initial_uploads } else { &[] },
            &[],
            if frame == 0 {
                std::slice::from_ref(&gfx_pso)
            } else {
                &[]
            },
            &[],
            &p1_cmds,
            None,
        )
        .expect("pass 1");

        // Pass 2: sample RT A (id 7, currently in COLOR_ATTACHMENT_OPTIMAL) via DescriptorArray while drawing into RT B (id 4)
        let mut p2_cmds = vec![
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![(4, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 64, 64]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(2, 0, 24)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 101,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: 0,
                        kind: 0,
                        stages: 0x11,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: 1,
                            offset: 0,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 16,
                        kind: 1,
                        stages: 0x10,
                        payload: D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: 3,
                            most_detailed_mip: 0,
                            mip_levels: 1,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 48,
                        kind: 5,
                        stages: 0x10,
                        payload: D3d12ExecResolvedBinding::DescriptorArray(vec![(
                            0,
                            D3d12ExecResolvedBinding::TextureSrv {
                                resource_id: 7,
                                most_detailed_mip: 0,
                                mip_levels: 1,
                            },
                        )]),
                    },
                ],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ];

        let rb_targets: &[(u64, usize)] = if frame + 1 == FRAMES {
            p2_cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 5,
                dst_offset: 0,
                row_pitch: 64 * 4,
                width: 64,
                height: 64,
                src_tex_id: 4,
                src_mip: 0,
            });
            &[(5, 64 * 64 * 4)]
        } else {
            &[]
        };

        let p2_res = exec
            .execute_batch(&[], &[], rb_targets, &[], &[], &p2_cmds, None)
            .expect("pass 2");
        if let Some((_, bytes)) = p2_res.readback_buffers.into_iter().next() {
            last_readback = Some(bytes);
        }

        // On frame 0: RTV 4 transitions UNDEFINED -> COLOR_ATTACHMENT (+1). On frame + 1 == FRAMES:
        // CopyTextureToBuffer adds 2 global barriers + 1 TRANSFER_SRC transition = 3 barriers.
        // So non-SRV barriers are: frame 0 -> 1, steady frames -> 0, final frame -> 3.
        let non_srv_barriers = usize::from(frame == 0) + if frame + 1 == FRAMES { 3 } else { 0 };
        let pass2_srv_barriers = p2_res.vk_barriers.saturating_sub(non_srv_barriers);
        if pass2_srv_barriers < 1 {
            missing_pass2_transitions += 1;
        }
    }

    eprintln!(
        "[bindless_multipass_rt_to_srv] frames={FRAMES} missing_pass2_transitions={missing_pass2_transitions}"
    );
    assert_eq!(
        missing_pass2_transitions, 0,
        "Pass 2 missed bindless RT-to-SRV layout transitions in {missing_pass2_transitions}/{FRAMES} frames"
    );

    let rb = last_readback.expect("final frame readback");
    let center_off = (32 * 64 + 32) * 4;
    assert_eq!(&rb[center_off..center_off + 4], &[220, 120, 48, 255]);
}
