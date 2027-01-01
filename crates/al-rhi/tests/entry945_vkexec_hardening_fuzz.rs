//! Entry #945 M13/M15 deep hardening & 1 MiB stack fuzzing suite for `al-rhi::d3d12_vk_exec`.
//!
//! Exercises >= 1,200 deterministic malformed and adversarial inputs on an explicit 1 MiB
//! worker thread stack (with `RUST_MIN_STACK` unset in CI/WSL) covering:
//! - Pipeline & SPIR-V disk cache decoders (`decode_pipeline_cache_blob`, `decode_spirv_blob`,
//!   `validate_vk_pipeline_cache_header`)
//! - SPIR-V descriptor scanning & binding validation (`extract_storage_image_kinds_into`,
//!   `validate_spirv_declared_bindings`)
//! - Sparse/reserved resource tiling & region tile index enumeration (`dxgi_format_tile_shape`,
//!   `compute_resource_tiling_for_dim`, `enumerate_region_tile_indices`)
//! - Raytracing SBT packing, region alignment, and build flags (`align_up_u64`,
//!   `pack_sbt_buffer`, `map_sbt_region_to_vk`, `map_sbt_region_to_vk_aligned`,
//!   `build_rt_shader_group_descs`, `d3d12_rt_as_build_flags_to_vk`)
//! - Indirect argument checked sizing (`D3d12ExecIndirectArg::checked_byte_size`)
//! - Timestamp & query math (`valid_timestamp_mask`, `timestamp_frequency_hz`,
//!   `timestamp_delta_ticks`, `ticks_to_seconds`, `ticks_to_ns`, `ticks_to_ms`)
//! - FFI enum translators (logic ops, patch topologies, resolve modes, shading rates)
//! - Shader container detection & compilation (`detect_shader_container_kind`,
//!   `compile_shader_container_to_spirv`)
//! - Command list validation/lowering & indirect pre-clamp (`validate_and_lower_command_list`,
//!   `preclamp_indirect_draw_args_cpu`, `preclamp_indirect_compute_args_cpu`).

use al_rhi::cmd_translate::{
    preclamp_indirect_compute_args_cpu, preclamp_indirect_draw_args_cpu,
    validate_and_lower_command_list, DispatchIndirectArgs, GuestBarrier, GuestBufferDesc,
    GuestBufferId, GuestBufferRole, GuestCommand, GuestCommandList, GuestImageDesc, GuestImageId,
    GuestImageRole, GuestPipelineDesc, GuestPipelineId, GuestPipelineKind, GuestResourceState,
    GuestResourceTarget, IndirectComputeBounds, IndirectDrawBounds,
};
use al_rhi::d3d12_vk_exec::cache::{
    decode_pipeline_cache_blob, decode_spirv_blob, encode_pipeline_cache_blob,
    validate_vk_pipeline_cache_header, PipelineCacheDeviceKey,
};
use al_rhi::d3d12_vk_exec::{
    align_up_u64, build_rt_shader_group_descs, compile_shader_container_to_spirv,
    compute_resource_tiling, compute_resource_tiling_for_dim, d3d12_logic_op_to_vk,
    d3d12_patch_topology_control_points, d3d12_resolve_mode_to_vk, d3d12_rt_as_build_flags_to_vk,
    d3d12_shading_rate_combiner_to_vk, d3d12_shading_rate_enum_to_size,
    d3d12_shading_rate_to_vk_extent, detect_shader_container_kind, dxgi_format_tile_shape,
    enumerate_region_tile_indices, extract_storage_image_kinds_into, map_sbt_region_to_vk,
    map_sbt_region_to_vk_aligned, pack_sbt_buffer, resolve_tessellation_patch_control_points,
    ticks_to_ms, ticks_to_ns, ticks_to_seconds, timestamp_delta_ticks, timestamp_frequency_hz,
    valid_timestamp_mask, validate_spirv_declared_bindings, D3d12ExecIndirectArg,
    D3d12ExecResolveMode, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec,
    D3d12ExecRtShaderStage, D3d12ExecShaderBindingSpec, D3d12ExecTileCoordinate,
    D3d12ExecTileRegion, SbtAlignment, SbtRecord, StorageImageScalarKind,
};
use al_rhi::render_graph::DrawIndexedIndirectArgs;
use al_shader::WaveTarget;
use std::collections::BTreeMap;

const ONE_MIB: usize = 1024 * 1024;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, max_exclusive: usize) -> usize {
        if max_exclusive == 0 {
            return 0;
        }
        (self.next_u64() as usize) % max_exclusive
    }

    fn next_bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.next_usize(max_len + 1);
        let mut out = vec![0u8; len];
        for chunk in out.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
        out
    }

    fn next_edge_u32(&mut self) -> u32 {
        match self.next_u32() % 12 {
            0 => 0,
            1 => 1,
            2 => 2,
            3 => 3,
            4 => 4,
            5 => 31,
            6 => 32,
            7 => 33,
            8 => 64,
            9 => u32::MAX - 1,
            10 => u32::MAX,
            _ => self.next_u32(),
        }
    }

    fn next_edge_u64(&mut self) -> u64 {
        match self.next_u32() % 10 {
            0 => 0,
            1 => 1,
            2 => 3,
            3 => 4,
            4 => 64,
            5 => 65536,
            6 => u64::from(u32::MAX),
            7 => u64::MAX - 16,
            8 => u64::MAX,
            _ => self.next_u64(),
        }
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(ONE_MIB)
        .spawn(f)
        .expect("spawn 1 MiB stack worker");
    handle
        .join()
        .expect("1 MiB stack worker completed without panic or stack overflow");
}

#[test]
fn entry945_vkexec_indirect_checked_byte_size_overflow_guard() {
    let valid = D3d12ExecIndirectArg::SetRootConstants {
        spirv_binding: 0,
        dest_offset_in_32bit_values: 0,
        num_32bit_values: 16,
    };
    assert_eq!(valid.checked_byte_size(), Some(64));
    assert_eq!(valid.byte_size(), 64);

    // Overflow boundary: 0x4000_0000 * 4 == 0x1_0000_0000 > u32::MAX.
    let overflow = D3d12ExecIndirectArg::SetRootConstants {
        spirv_binding: 0,
        dest_offset_in_32bit_values: 0,
        num_32bit_values: 0x4000_0000,
    };
    assert_eq!(overflow.checked_byte_size(), None);

    let max_overflow = D3d12ExecIndirectArg::SetRootConstants {
        spirv_binding: 1,
        dest_offset_in_32bit_values: u32::MAX,
        num_32bit_values: u32::MAX,
    };
    assert_eq!(max_overflow.checked_byte_size(), None);
    assert_eq!(
        D3d12ExecIndirectArg::DrawIndexedInstanced.checked_byte_size(),
        Some(20)
    );
    assert_eq!(D3d12ExecIndirectArg::Dispatch.checked_byte_size(), Some(12));
}

#[test]
fn entry945_vkexec_fuzz_1200_hardening_1mib_stack() {
    run_on_1mib_stack("entry945-vkexec-fuzz", || {
        let mut rng = SplitMix64::new(0x0945_D312_0001_FEED);
        let key = PipelineCacheDeviceKey {
            vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 0x0001_0002,
            pipeline_cache_uuid: [0xA5; 16],
        };
        let mut total_cases = 0usize;

        // 1) 250 cache blob + header + SPIR-V decoder mutations.
        let valid_blob = encode_pipeline_cache_blob(&key, b"vk-cache-payload-945");
        assert_eq!(
            decode_pipeline_cache_blob(&valid_blob, &key).as_deref(),
            Some(&b"vk-cache-payload-945"[..])
        );
        for i in 0..250usize {
            let mut mutated = if i % 2 == 0 {
                let mut b = valid_blob.clone();
                if !b.is_empty() {
                    let pos = rng.next_usize(b.len());
                    b[pos] ^= (rng.next_u32() as u8).max(1);
                }
                if i % 5 == 0 && b.len() > 8 {
                    let cut = rng.next_usize(b.len());
                    b.truncate(cut);
                }
                b
            } else {
                rng.next_bytes(256)
            };
            let _ = decode_pipeline_cache_blob(&mutated, &key);
            let _ = validate_vk_pipeline_cache_header(&mutated, &key);
            let spv_key = [i as u8; 32];
            let _ = decode_spirv_blob(&mutated, &spv_key, "fuzz_shader");
            if i % 7 == 0 {
                mutated.clear();
                let _ = decode_pipeline_cache_blob(&mutated, &key);
                let _ = decode_spirv_blob(&mutated, &spv_key, "empty");
            }
            total_cases += 1;
        }

        // 2) 200 malformed SPIR-V word streams into descriptor scanner & validator.
        let declared = [
            D3d12ExecShaderBindingSpec {
                kind: 0,
                register: 0,
                space: 0,
                spirv_binding: 0,
            },
            D3d12ExecShaderBindingSpec {
                kind: 10,
                register: 0,
                space: 0,
                spirv_binding: 1,
            },
        ];
        for i in 0..200usize {
            let word_len = rng.next_usize(96);
            let mut words = Vec::with_capacity(word_len);
            for w in 0..word_len {
                if w == 0 && i % 3 != 0 {
                    words.push(0x0723_0203);
                } else {
                    words.push(rng.next_u32());
                }
            }
            let mut kinds: BTreeMap<u32, StorageImageScalarKind> = BTreeMap::new();
            extract_storage_image_kinds_into(&words, &mut kinds);
            let _ = validate_spirv_declared_bindings("cs", i as u64, &words, &declared);
            total_cases += 1;
        }

        // 3) 200 adversarial sparse tiling & region enumeration cases.
        for _ in 0..200usize {
            let w = rng.next_edge_u32();
            let h = rng.next_edge_u32();
            let d = rng.next_edge_u32();
            let layers = rng.next_edge_u32();
            let mips = rng.next_edge_u32();
            let fmt = rng.next_edge_u32();
            let _ = dxgi_format_tile_shape(fmt);
            let gran = if rng.next_u32() % 2 == 0 {
                Some([
                    rng.next_edge_u32(),
                    rng.next_edge_u32(),
                    rng.next_edge_u32(),
                ])
            } else {
                None
            };
            let first_lod = if rng.next_u32() % 2 == 0 {
                Some(rng.next_edge_u32())
            } else {
                None
            };
            let tail_sz = if rng.next_u32() % 2 == 0 {
                Some(rng.next_edge_u64())
            } else {
                None
            };
            let tiling = compute_resource_tiling_for_dim(
                w, h, d, layers, mips, fmt, gran, first_lod, tail_sz,
            );
            let _ = compute_resource_tiling(w, h, mips, fmt, gran, first_lod, tail_sz);
            let coord = D3d12ExecTileCoordinate {
                x: rng.next_edge_u32(),
                y: rng.next_edge_u32(),
                z: rng.next_edge_u32(),
                subresource: rng.next_edge_u32(),
            };
            let region = D3d12ExecTileRegion {
                num_tiles: rng.next_u32() % 512,
                use_box: (rng.next_u32() & 1) != 0,
                width: rng.next_u32() % 16,
                height: (rng.next_u32() % 16) as u16,
                depth: (rng.next_u32() % 8) as u16,
            };
            let _ = enumerate_region_tile_indices(&tiling, coord, region);
            total_cases += 1;
        }

        // 4) 200 raytracing SBT packing, alignment, and shader group desc edge cases.
        for i in 0..200usize {
            let v = rng.next_edge_u64();
            let a = rng.next_edge_u64();
            let _ = align_up_u64(v, a);

            let align = SbtAlignment {
                handle_size: rng.next_edge_u32() % 128,
                handle_alignment: rng.next_edge_u32() % 128,
                base_alignment: rng.next_edge_u32() % 256,
            };
            let bda = rng.next_edge_u64();
            let off = rng.next_edge_u64();
            let sz = rng.next_edge_u64();
            let stride = rng.next_edge_u64();
            let is_rg = (i & 1) == 0;
            let _ = map_sbt_region_to_vk_aligned(bda, off, sz, stride, align, is_rg);
            let _ = map_sbt_region_to_vk(bda, off, sz, stride, align.handle_size, is_rg);

            let handle_len = rng.next_usize(48);
            let handle_buf = vec![0x5Au8; handle_len];
            let payload_buf = rng.next_bytes(32);
            let rg = SbtRecord {
                handle: &handle_buf,
                data: &payload_buf,
            };
            let miss = if i % 3 == 0 { vec![rg] } else { Vec::new() };
            let _ = pack_sbt_buffer(align, rg, &miss, &[], &[]);
            let _ = d3d12_rt_as_build_flags_to_vk(rng.next_edge_u32());

            let shaders = vec![
                D3d12ExecRtShaderSpec {
                    export_name: "rg".to_owned(),
                    stage: D3d12ExecRtShaderStage::RayGeneration,
                    spirv: vec![0x0723_0203, 0x0001_0500, 0, 1, 0],
                    bindings: Vec::new(),
                },
                D3d12ExecRtShaderSpec {
                    export_name: "ch".to_owned(),
                    stage: D3d12ExecRtShaderStage::ClosestHit,
                    spirv: vec![0x0723_0203, 0x0001_0500, 0, 1, 0],
                    bindings: Vec::new(),
                },
            ];
            let hit_groups = vec![D3d12ExecRtHitGroupSpec {
                name: format!("hg_{i}"),
                group_type: rng.next_u32() % 3,
                closest_hit_export: if i % 2 == 0 {
                    Some("ch".to_owned())
                } else {
                    Some("missing_ch".to_owned())
                },
                any_hit_export: if i % 4 == 0 {
                    Some("ah".to_owned())
                } else {
                    None
                },
                intersection_export: if i % 5 == 0 {
                    Some("isect".to_owned())
                } else {
                    None
                },
            }];
            let rt_pso = D3d12ExecRtPsoSpec {
                id: i as u64,
                shaders,
                hit_groups,
                max_recursion_depth: rng.next_edge_u32(),
            };
            let _ = build_rt_shader_group_descs(&rt_pso);
            total_cases += 1;
        }

        // 5) 200 timestamp math, FFI enum translators, and shader container parser edge cases.
        for i in 0..200usize {
            let vb = rng.next_edge_u32();
            let t0 = rng.next_edge_u64();
            let t1 = rng.next_edge_u64();
            let period = match i % 6 {
                0 => 0.0f32,
                1 => -1.0f32,
                2 => f32::NAN,
                3 => f32::INFINITY,
                4 => f32::MIN_POSITIVE,
                _ => (rng.next_u32() as f32) * 0.001,
            };
            let _ = valid_timestamp_mask(vb);
            let freq = timestamp_frequency_hz(period, vb);
            let _ = timestamp_delta_ticks(t0, t1, vb);
            let s = ticks_to_seconds(t0, t1, freq, vb);
            let ns = ticks_to_ns(t0, t1, period, vb);
            let ms = ticks_to_ms(t0, t1, freq, vb);
            assert!(!s.is_nan() && !ns.is_nan() && !ms.is_nan());

            let raw = rng.next_edge_u32();
            let _ = d3d12_logic_op_to_vk(raw);
            let _ = d3d12_patch_topology_control_points(raw);
            let _ = resolve_tessellation_patch_control_points(
                raw,
                rng.next_edge_u32(),
                rng.next_edge_u32(),
            );
            let _ = d3d12_shading_rate_combiner_to_vk(raw, (i & 1) != 0, (i & 2) != 0);
            let _ = d3d12_shading_rate_enum_to_size(raw);
            let _ = d3d12_shading_rate_to_vk_extent(
                rng.next_edge_u32(),
                rng.next_edge_u32(),
                [rng.next_edge_u32(), rng.next_edge_u32()],
            );
            let mode = match raw % 5 {
                0 => D3d12ExecResolveMode::Decompress,
                1 => D3d12ExecResolveMode::Min,
                2 => D3d12ExecResolveMode::Max,
                3 => D3d12ExecResolveMode::Average,
                _ => D3d12ExecResolveMode::SampleZero,
            };
            let _ = d3d12_resolve_mode_to_vk(mode, rng.next_edge_u32());

            let blob = rng.next_bytes(128);
            let _ = detect_shader_container_kind(&blob);
            if i % 4 == 0 {
                let _ = compile_shader_container_to_spirv(
                    &blob,
                    "fuzz",
                    WaveTarget::Wave32,
                    None,
                    (0x10DE, 0x2803, 1),
                    None,
                );
            }
            total_cases += 1;
        }

        // 6) 150 command translation & indirect pre-clamp adversarial cases.
        for i in 0..150usize {
            let draw_bounds = IndirectDrawBounds {
                max_index_count: rng.next_edge_u32(),
                max_vertex_count: rng.next_edge_u32(),
                max_instance_count: rng.next_edge_u32(),
                max_draw_count: rng.next_edge_u32(),
            };
            let draw_args = [
                DrawIndexedIndirectArgs {
                    index_count: rng.next_edge_u32(),
                    instance_count: rng.next_edge_u32(),
                    first_index: rng.next_edge_u32(),
                    vertex_offset: rng.next_edge_u32() as i32,
                    first_instance: rng.next_edge_u32(),
                },
                DrawIndexedIndirectArgs {
                    index_count: 0,
                    instance_count: 0,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance: 0,
                },
            ];
            let _ = preclamp_indirect_draw_args_cpu(&draw_args, rng.next_edge_u32(), draw_bounds);

            let comp_bounds = IndirectComputeBounds {
                max_work_group_count: [
                    rng.next_edge_u32(),
                    rng.next_edge_u32(),
                    rng.next_edge_u32(),
                ],
            };
            let comp_args = [
                DispatchIndirectArgs {
                    x: rng.next_edge_u32(),
                    y: rng.next_edge_u32(),
                    z: rng.next_edge_u32(),
                },
                DispatchIndirectArgs { x: 0, y: 0, z: 0 },
            ];
            let _ = preclamp_indirect_compute_args_cpu(&comp_args, comp_bounds);

            let mut list = GuestCommandList::new();
            list.register_buffer(
                GuestBufferId(1),
                GuestBufferDesc {
                    size_bytes: rng.next_edge_u64() % 65536,
                    element_count: rng.next_edge_u32() % 1024,
                    stride_bytes: rng.next_edge_u32() % 256,
                    role: GuestBufferRole::ComputeOutput,
                    initial_state: GuestResourceState::StorageReadWrite,
                },
            );
            list.register_image(
                GuestImageId(2),
                GuestImageDesc {
                    width: rng.next_edge_u32() % 256,
                    height: rng.next_edge_u32() % 256,
                    role: GuestImageRole::ColorTarget,
                    initial_state: GuestResourceState::Undefined,
                },
            );
            list.register_pipeline(
                GuestPipelineId(3),
                GuestPipelineDesc {
                    kind: if i % 2 == 0 {
                        GuestPipelineKind::Compute
                    } else {
                        GuestPipelineKind::Graphics
                    },
                },
            );
            list.push(GuestCommand::ResourceBarrier(vec![GuestBarrier {
                target: if i % 2 == 0 {
                    GuestResourceTarget::Buffer {
                        id: GuestBufferId(rng.next_u32() % 3),
                        offset: rng.next_edge_u64(),
                        size: rng.next_edge_u64(),
                    }
                } else {
                    GuestResourceTarget::Image {
                        id: GuestImageId(rng.next_u32() % 4),
                        is_depth: (i & 1) != 0,
                    }
                },
                before: GuestResourceState::Undefined,
                after: GuestResourceState::StorageReadWrite,
            }]));
            list.push(GuestCommand::BindComputePipeline(GuestPipelineId(
                rng.next_u32() % 5,
            )));
            list.push(GuestCommand::DispatchCompute {
                group_count_x: rng.next_edge_u32(),
                group_count_y: rng.next_edge_u32(),
                group_count_z: rng.next_edge_u32(),
            });
            let _ = validate_and_lower_command_list(&list);
            total_cases += 1;
        }

        assert!(
            total_cases >= 1200,
            "expected >= 1200 fuzz cases, ran {total_cases}"
        );
    });
}
