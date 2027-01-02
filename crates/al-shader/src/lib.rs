//! From-scratch AMD RDNA2 (GFX10.3) -> SSA IR -> SPIR-V 1.5 shader compiler (`al-shader`).
//!
//! Implements:
//! - RDNA2 machine-word instruction decoder & test encoder (`rdna2`)
//! - Typed SSA IR & RDNA2-to-IR lifter (`ir`)
//! - Stage de-merger, pre-CFG Wave64->Wave32/WWM lowering, inline RayQuery lowering, and CFG structurization (`passes`)
//! - Spec-compliant SPIR-V 1.5 binary emitter & structural validator (`spirv`)

pub mod async_pool;
pub mod cache;
pub mod dxbc;
pub mod dxil;
pub mod hlsl;
pub mod ir;
pub mod passes;
pub mod rdna2;
pub mod sm5_spirv;
pub mod spirv;
pub mod spv_opt;
pub mod tessellation;

#[cfg(test)]
mod dxbc_dxil_spec_audit_tests;

pub use async_pool::{
    build_m6_shader_pool_corpus, AsyncShaderCompilerPool, AsyncShaderPoolStats, CompilePriority,
    ShaderCompileRequest, ShaderSubmitOutcome,
};
pub use cache::{
    compress_lz_bytes, crc32_ieee, decompress_lz_bytes, CachedShaderArtifact, DecodedAlscEntry,
    LocalShaderCache, ShaderCacheBytesKeyInput, ShaderCacheKeyInput, ShaderCacheStats,
    ALSC_CODEC_LZ, ALSC_CODEC_RAW, DEFAULT_COMPILER_VERSION, MAX_ALSC_FILE_BYTES,
    MAX_ALZ1_DECOMPRESSED_BYTES, SHADER_CACHE_MAGIC, SHADER_CACHE_VERSION,
};
pub use dxbc::{
    build_dxbc_container, build_m8_3d_pixel_dxbc, build_m8_3d_vertex_dxbc,
    build_m8_compute_mad_dxbc, compile_dxbc_to_spirv, encode_dxbc_rdef_chunk,
    encode_dxbc_signature_chunk, lower_dxbc_to_spirv, parse_dxbc_container,
    parse_dxil_rdat_subobjects, parse_rdat_subobjects_payload, parse_rdef_payload,
    parse_sm5_program, CompiledDxbcShader, DxbcBindingKind, DxbcChunk, DxbcConstantBufferDesc,
    DxbcContainer, DxbcProgramStage, DxbcResourceBindingDesc, DxbcSignatureElement,
    DxbcSpirvBinding, DxilHeaderInfo, DxilRdatSubobject, DxilRdatSubobjectKind, Sm5Instruction,
    Sm5Opcode, Sm5Operand, Sm5Program, Sm5RegType, DXBC_MAGIC, DXIL_LLVM_BITCODE_MAGIC,
    DXIL_PROGRAM_MAGIC,
};
pub use dxil::{
    build_m10_dxil_raytracing_lib_dxbc, build_m8_dxil_compute_dxbc, build_m8_dxil_pixel_dxbc,
    build_m8_dxil_vertex_dxbc, compile_dxil_library_entry_to_spirv, compile_dxil_to_spirv,
    extract_dxil_spirv_bindings_and_wg, inspect_dxil_library_entries,
    lower_dxil_container_to_spirv, lower_dxil_container_to_spirv_with_options,
    wrap_bitcode_as_dxil_chunk, BitcodeWriter, DxilLibraryEntryDesc, DxilLowerOptions,
    LoweredDxilShader,
};
pub use hlsl::{
    compile_hlsl_to_dxbc, compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileError,
    HlslCompileOptions, HlslDefine,
};
pub use sm5_spirv::{
    detect_dxbc_dual_source_outputs, extract_dxbc_spirv_bindings, extract_dxbc_workgroup_size,
    lower_sm5_dxbc_to_spirv_with_options, spirv_binding_for_cbv, spirv_binding_for_sampler,
    spirv_binding_for_srv, spirv_binding_for_uav, spirv_binding_for_uav_counter, Sm5LowerOptions,
    SPIRV_BINDING_BINDLESS_BUF_ARRAY, SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY,
    SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY, SPIRV_BINDING_BINDLESS_TEX_ARRAY,
};

pub use ir::{
    infer_vs_vertex_fetch_stride_bytes, lift_rdna2_to_ir, lift_rdna2_to_ir_with_inputs,
    lift_rdna2_to_ir_with_inputs_and_vs_stride, lift_rdna2_to_ir_with_vs_stride,
    mtbuf_format_byte_size, BindingDesc, BindingKind, BlockId, IrBlock, IrInst, IrOp, IrTerminator,
    IrType, PassTelemetry, ShaderModule, ShaderStage, StageInputAttr, StageTag, ValueId,
};
pub use passes::{
    demerge_stages, lower_bvh_to_ray_query, lower_wave64_to_wave32, simulate_wave_semantics,
    structurize_cfg, RayQueryLoweringReport, WaveLoweringReport, WaveTarget,
};
pub use rdna2::{
    BvhIntersectRayDesc, ImageLoadStoreDesc, ImageSampleDesc, MemOp, MtbufDesc, MtbufOp,
    Rdna2Decoder, Rdna2Encoder, Rdna2Format, Rdna2InsnKind, Rdna2Instruction, Rdna2Operand,
    ScalarAluOp, ScalarCmpOp, ScalarCtrlOp, VectorAluOp, VectorCmpOp, VintrpOp, Vop3pDesc, Vop3pOp,
};
pub use spirv::{
    build_expanded_test_texture_rgba8, build_rdna2_3d_fragment_program,
    build_rdna2_3d_vertex_program, build_rdna2_4k_rtoff_program, build_rdna2_4k_rton_program,
    build_rdna2_compute_alu_program, build_rdna2_compute_loop_program,
    build_rdna2_expanded_tex_branch_program, build_rdna2_indirect_args_compute_program,
    build_rdna2_m6_gbuffer_fragment_program, build_rdna2_m6_gbuffer_vertex_program,
    build_rdna2_m6_lighting_fragment_program, build_rdna2_m6_lighting_vertex_program,
    build_rdna2_m6_lod_probe_program, build_rdna2_m6_visibility_compute_program,
    build_rdna2_m6_wave_ballot_program, build_rdna2_m7_bitfield_frexp_ldexp_program,
    build_rdna2_m7_depth_gather_compute_program, build_rdna2_m7_depth_gather_fragment_program,
    build_rdna2_pkrtz_program, build_rdna2_rayquery_program,
    build_rdna2_shadow_depth_vertex_program, build_rdna2_shadow_lit_fragment_program,
    build_rdna2_ubo_compute_program, build_rdna2_valu_program, compile_m4_3d_fragment_shader,
    compile_m4_3d_vertex_shader, compile_m4_4k_rtoff_shader, compile_m4_4k_rton_shader,
    compile_m4_bindless_tex_shader, compile_m4_compute_alu_shader, compile_m4_compute_loop_shader,
    compile_m4_expanded_tex_branch_shader, compile_m4_fragment_shader, compile_m4_pkrtz_shader,
    compile_m4_rayquery_shader, compile_m4_ubo_compute_shader, compile_m4_valu_shader,
    compile_m4_vertex_shader, compile_m5_indirect_args_compute_shader,
    compile_m5_shadow_depth_vertex_shader, compile_m5_shadow_lit_fragment_shader,
    compile_m6_deferred_lighting_fragment_shader, compile_m6_deferred_lighting_vertex_shader,
    compile_m6_gbuffer_fragment_shader, compile_m6_gbuffer_vertex_shader,
    compile_m6_lod_probe_compute_shader, compile_m6_visibility_compute_shader,
    compile_m6_wave_ballot_shader, compile_m7_bitfield_frexp_ldexp_shader,
    compile_m7_depth_gather_compute_shader, compile_m7_depth_gather_fragment_shader,
    compile_rdna2_to_spirv, compile_rdna2_to_spirv_with_inputs,
    compile_rdna2_to_spirv_with_vs_stride, emit_spirv, m4_ubo_compute_bindings, pkrtz_words_match,
    reference_4k_rtoff_rgba8, reference_4k_rton_rgba8, reference_compute_alu_f32,
    reference_compute_loop_f32, reference_expanded_tex_branch_rgba8, reference_f32_to_f16_rtz,
    reference_m6_visibility_med3, reference_m6_wave_ballot, reference_m7_bitfield_frexp_ldexp,
    reference_m7_depth_gather, reference_pkrtz_f16x2, reference_rayquery_triangle_rgba8,
    reference_ubo_compute_f32, reference_valu_f32, shift_spirv_bindings, transform_spirv_bindings,
    validate_spirv, CompiledRdna2Shader, M6WaveBallotReference, M7BitfieldFrexpLdexpReference,
    M7DepthGatherReference, SpirvCompileResult, SpirvValidationReport, EXEC_MODEL_ANY_HIT_KHR,
    EXEC_MODEL_CALLABLE_KHR, EXEC_MODEL_CLOSEST_HIT_KHR, EXEC_MODEL_FRAGMENT,
    EXEC_MODEL_GL_COMPUTE, EXEC_MODEL_INTERSECTION_KHR, EXEC_MODEL_MISS_KHR,
    EXEC_MODEL_RAY_GENERATION_KHR, EXEC_MODEL_VERTEX, M4_4K_RT_TRIANGLE_VERTICES,
    M4_LOOP_ITERATIONS, M4_TRIANGLE_VERTICES, M6_WAVE_BALLOT_THRESHOLD, SPIRV_MAGIC,
    SPIRV_VERSION_1_5,
};

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};

    #[test]
    fn compiles_rdna2_compute_alu_end_to_end_to_valid_spirv_1_5() {
        let compiled = compile_m4_compute_alu_shader(WaveTarget::Wave32, None)
            .expect("RDNA2 compute ALU compiles cleanly");
        assert!(compiled.rdna2_instruction_count >= 7);
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(compiled.spirv.words[1], SPIRV_VERSION_1_5);
        assert!(!compiled.spirv.validation.uses_ray_query);
        assert!(compiled.spirv.validation.instruction_count > 10);

        let ref_out = reference_compute_alu_f32(&[1.0, 2.0, 3.5]);
        assert_eq!(ref_out, vec![3.75, 5.25, 7.5]);
    }

    #[test]
    fn compiles_rdna2_bvh64_rayquery_end_to_end_to_valid_spirv_1_5() {
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "test-m4-rayquery-compile",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let compiled = compile_m4_rayquery_shader(WaveTarget::Wave32, Some(&recorder))
            .expect("RDNA2 BVH64 RayQuery compiles cleanly");
        assert!(compiled.rdna2_instruction_count >= 25);
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(compiled.spirv.words[1], SPIRV_VERSION_1_5);
        assert!(compiled.spirv.validation.uses_ray_query);
        assert!(compiled.spirv.validation.uses_subgroup_ops);
        assert_eq!(compiled.ir_module.telemetry.bvh64_ops_lowered, 1);
        assert_eq!(compiled.ir_module.telemetry.wqm_ops_lowered, 1);
        assert_eq!(compiled.ir_module.telemetry.wave64_ops_lowered, 1);

        let (ref_rgba, hits) = reference_rayquery_triangle_rgba8(64, 64);
        assert_eq!(ref_rgba.len(), 64 * 64 * 4);
        assert!(
            hits > 1000 && hits < 2500,
            "unexpected triangle hit count: {hits}"
        );

        let snap = recorder.snapshot(16);
        assert!(snap.is_lossless());
        assert!(snap
            .recent_events
            .iter()
            .any(|e| e.kind == "shader.rayquery_lower"));
        assert!(snap
            .recent_events
            .iter()
            .any(|e| e.kind == "shader.rdna2_to_spirv"));
    }

    #[test]
    fn compiles_rayquery_for_wave64_target_too() {
        let compiled = compile_m4_rayquery_shader(WaveTarget::Wave64, None)
            .expect("Wave64 target compiles cleanly");
        assert!(compiled.spirv.validation.uses_ray_query);
    }

    #[test]
    fn validator_rejects_corrupted_spirv() {
        let mut compiled = compile_m4_compute_alu_shader(WaveTarget::Wave32, None).unwrap();
        compiled.spirv.words[0] = 0xDEAD_BEEF;
        assert!(validate_spirv(&compiled.spirv.words).is_err());
    }

    #[test]
    fn compiles_4k_rtoff_and_rton_rdna2_shaders_to_valid_spirv_1_5() {
        let rtoff = compile_m4_4k_rtoff_shader(WaveTarget::Wave32, None)
            .expect("4K RT OFF shader compiles cleanly");
        assert!(!rtoff.spirv.validation.uses_ray_query);
        assert!(rtoff.spirv.validation.uses_subgroup_ops);
        assert_eq!(rtoff.ir_module.telemetry.bvh64_ops_lowered, 0);

        let rton = compile_m4_4k_rton_shader(WaveTarget::Wave32, None)
            .expect("4K RT ON shader compiles cleanly");
        assert!(rton.spirv.validation.uses_ray_query);
        assert!(rton.spirv.validation.uses_subgroup_ops);
        assert_eq!(rton.ir_module.telemetry.bvh64_ops_lowered, 1);

        let (off_rgba, off_hits) = reference_4k_rtoff_rgba8(64, 64);
        let (on_rgba, on_hits) = reference_4k_rton_rgba8(64, 64);
        assert_eq!(off_rgba.len(), 64 * 64 * 4);
        assert_eq!(on_rgba.len(), 64 * 64 * 4);
        assert!(off_hits > 900 && on_hits > 900);
        assert_ne!(off_rgba, on_rgba);
    }

    #[test]
    fn compiles_expanded_image_sample_and_if_else_branching_to_valid_spirv_1_5() {
        let compiled = compile_m4_expanded_tex_branch_shader(WaveTarget::Wave32, None)
            .expect("expanded texture sampling + if/else shader compiles cleanly");
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(compiled.spirv.words[1], SPIRV_VERSION_1_5);
        assert!(compiled.spirv.validation.uses_image_sampling);
        assert!(compiled.spirv.validation.uses_subgroup_ops);
        assert!(compiled.spirv.validation.selection_merge_count >= 1);
        assert_eq!(compiled.ir_module.telemetry.image_sample_ops, 1);
        assert!(compiled.ir_module.telemetry.cfg_merges_inserted >= 1);
        assert!(compiled.ir_module.blocks.len() >= 4);

        let tex = build_expanded_test_texture_rgba8(32, 32);
        let (out, then_px, else_px) = reference_expanded_tex_branch_rgba8(64, 64, 32, 32, &tex);
        assert_eq!(out.len(), 64 * 64 * 4);
        assert_eq!(then_px, 2048);
        assert_eq!(else_px, 2048);
    }

    #[test]
    fn lowers_rsq_sqrt_min_max_to_glsl_std_450_spirv() {
        let mut enc = Rdna2Encoder::new();
        enc.v_mov_b32(2, Rdna2Operand::InlineFloatBits(4.0f32.to_bits()));
        enc.v_rsq_f32(3, Rdna2Operand::Vgpr(2));
        enc.v_sqrt_f32(4, Rdna2Operand::Vgpr(2));
        enc.v_min_f32(5, Rdna2Operand::Vgpr(3), Rdna2Operand::Vgpr(4));
        enc.v_max_f32(6, Rdna2Operand::Vgpr(3), Rdna2Operand::Vgpr(4));
        enc.buffer_store_dword(5, 0, 0, 0);
        enc.buffer_store_dword(6, 0, 0, 4);
        enc.s_endpgm();
        let words = enc.finish();
        let bindings = vec![BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        }];
        let compiled = compile_rdna2_to_spirv(
            "valu_rsq_sqrt_minmax",
            ShaderStage::Compute,
            [64, 1, 1],
            bindings,
            &words,
            WaveTarget::Wave32,
            None,
        )
        .expect("rsq/sqrt/min/max compile");
        let ops: Vec<&IrOp> = compiled
            .ir_module
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter())
            .map(|i| &i.op)
            .collect();
        assert!(ops.iter().any(|o| matches!(o, IrOp::RsqF32(_))));
        assert!(ops.iter().any(|o| matches!(o, IrOp::SqrtF32(_))));
        assert!(ops.iter().any(|o| matches!(o, IrOp::MinF32(..))));
        assert!(ops.iter().any(|o| matches!(o, IrOp::MaxF32(..))));
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
    }

    #[test]
    fn valu_parity_program_compiles_and_reference_is_consistent() {
        let compiled = compile_m4_valu_shader(WaveTarget::Wave32, None).expect("valu compiles");
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
        let ops: Vec<&IrOp> = compiled
            .ir_module
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter())
            .map(|i| &i.op)
            .collect();
        assert!(ops.iter().any(|o| matches!(o, IrOp::RsqF32(_))));
        assert!(ops.iter().any(|o| matches!(o, IrOp::SqrtF32(_))));
        assert!(ops.iter().any(|o| matches!(o, IrOp::MinF32(..))));
        assert!(ops.iter().any(|o| matches!(o, IrOp::MaxF32(..))));

        // x = 4: rsq = 0.5, sqrt = 2.0 -> min*2 + max = 1.0 + 2.0.
        assert_eq!(reference_valu_f32(&[4.0]), vec![3.0]);
        // x = 1: rsq = sqrt = 1 -> 1*2 + 1.
        assert_eq!(reference_valu_f32(&[1.0]), vec![3.0]);
    }

    #[test]
    fn f32_to_f16_rtz_reference_truncates_toward_zero() {
        // Exactly representable.
        assert_eq!(reference_f32_to_f16_rtz(1.0), 0x3C00);
        assert_eq!(reference_f32_to_f16_rtz(-2.0), 0xC000);
        assert_eq!(reference_f32_to_f16_rtz(65504.0), 0x7BFF);
        // Above the half midpoint 1 + 1.5 * 2^-10: round-to-nearest would give 0x3C02, RTZ keeps 0x3C01.
        assert_eq!(reference_f32_to_f16_rtz(1.0015), 0x3C01);
        assert_eq!(reference_f32_to_f16_rtz(-1.0015), 0xBC01);
        // Finite overflow saturates to the largest finite half, never Inf.
        assert_eq!(reference_f32_to_f16_rtz(65535.0), 0x7BFF);
        assert_eq!(reference_f32_to_f16_rtz(1.0e9), 0x7BFF);
        // Half denormals: smallest is 2^-24, anything below underflows to zero.
        assert_eq!(reference_f32_to_f16_rtz(2f32.powi(-24)), 0x0001);
        assert_eq!(reference_f32_to_f16_rtz(2f32.powi(-24) * 1.9), 0x0001);
        assert_eq!(reference_f32_to_f16_rtz(2f32.powi(-25)), 0x0000);
        assert_eq!(reference_f32_to_f16_rtz(-0.0), 0x8000);
        // Inf and NaN.
        assert_eq!(reference_f32_to_f16_rtz(f32::INFINITY), 0x7C00);
        assert_eq!(reference_f32_to_f16_rtz(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(reference_f32_to_f16_rtz(f32::NAN) & 0x7FFF, 0x7E00);
        // Packing: low = x, high = -x.
        assert_eq!(reference_pkrtz_f16x2(&[1.0]), vec![0xBC00_3C00]);
        assert!(pkrtz_words_match(0x7E01_7C00, 0x7E00_7C00));
        assert!(!pkrtz_words_match(0x3C00_3C00, 0x3C00_3C01));
    }

    #[test]
    fn pkrtz_program_lowers_to_integer_ops_without_float16_capability() {
        let compiled = compile_m4_pkrtz_shader(WaveTarget::Wave32, None).expect("pkrtz compiles");
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
        let ops: Vec<&IrOp> = compiled
            .ir_module
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter())
            .map(|i| &i.op)
            .collect();
        // Two conversions, each with an overflow / normal / denormal / special select chain.
        assert!(
            ops.iter()
                .filter(|o| matches!(o, IrOp::Select { .. }))
                .count()
                >= 10
        );
        assert!(ops.iter().any(|o| matches!(o, IrOp::BitcastF32ToU32(_))));
    }

    #[test]
    fn lifts_scalar_scc_if_else_branch_cleanly() {
        let mut enc = Rdna2Encoder::new();
        enc.s_mov_b32(16, Rdna2Operand::InlineInt(3));
        enc.s_cmp_lt_u32(Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(10));
        let br_else = enc.s_cbranch_scc0(0);
        enc.v_mov_b32(2, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
        let br_merge = enc.s_branch(0);
        let else_off = enc.current_word_offset();
        enc.patch_sopp_branch(br_else, else_off);
        enc.v_mov_b32(2, Rdna2Operand::InlineFloatBits(2.0f32.to_bits()));
        let merge_off = enc.current_word_offset();
        enc.patch_sopp_branch(br_merge, merge_off);
        enc.buffer_store_dword(2, 0, 0, 0);
        enc.s_endpgm();

        let words = enc.finish();
        let bindings = vec![BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        }];
        let compiled = compile_rdna2_to_spirv(
            "scc_if_else",
            ShaderStage::Compute,
            [64, 1, 1],
            bindings,
            &words,
            WaveTarget::Wave32,
            None,
        )
        .expect("scalar SCC if/else compiles");
        assert_eq!(compiled.spirv.validation.selection_merge_count, 1);
    }

    #[test]
    fn compiles_counted_rdna2_loop_with_op_loop_merge_and_phi() {
        let compiled = compile_m4_compute_loop_shader(WaveTarget::Wave32, None)
            .expect("8-iteration RDNA2 FMA loop compiles cleanly");
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(compiled.spirv.words[1], SPIRV_VERSION_1_5);
        assert_eq!(
            compiled.spirv.validation.execution_model,
            EXEC_MODEL_GL_COMPUTE
        );
        assert_eq!(compiled.spirv.validation.loop_merge_count, 1);
        assert!(compiled.ir_module.telemetry.cfg_merges_inserted >= 1);
        assert!(compiled.ir_module.blocks.len() >= 4);

        let phi_count = compiled
            .ir_module
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter())
            .filter(|i| matches!(i.op, IrOp::Phi { .. }))
            .count();
        assert!(
            phi_count >= 2,
            "expected OpPhi for loop counter + accumulator"
        );

        let ref_vals = reference_compute_loop_f32(&[1.0, 2.0], M4_LOOP_ITERATIONS);
        assert_eq!(ref_vals.len(), 2);
        assert!(ref_vals[0] > 12.0 && ref_vals[1] > 24.0);
    }

    #[test]
    fn compiles_bottom_tested_dowhile_rdna2_loop_cleanly() {
        let mut enc = Rdna2Encoder::new();
        enc.buffer_load_dword(1, 0, 0, 0);
        enc.v_mov_b32(2, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
        enc.s_mov_b32(16, Rdna2Operand::InlineInt(0));

        let loop_body_off = enc.current_word_offset();
        enc.v_add_f32(2, Rdna2Operand::Vgpr(2), 1);
        enc.s_add_u32(16, Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(1));
        enc.s_cmp_lt_u32(Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(4));
        let br_back = enc.s_cbranch_scc1(0);
        enc.patch_sopp_branch(br_back, loop_body_off);

        enc.buffer_store_dword(2, 0, 4, 0);
        enc.s_endpgm();
        let words = enc.finish();

        let bindings = vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::StorageBufferF32 { readonly: true },
                name: "in_buf".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 1,
                kind: BindingKind::StorageBufferF32 { readonly: false },
                name: "out_buf".to_owned(),
            },
        ];
        let compiled = compile_rdna2_to_spirv(
            "dowhile_loop",
            ShaderStage::Compute,
            [64, 1, 1],
            bindings,
            &words,
            WaveTarget::Wave32,
            None,
        )
        .expect("bottom-tested RDNA2 do-while loop compiles cleanly");
        assert_eq!(compiled.spirv.validation.loop_merge_count, 1);
        check_dowhile_cfg(&compiled, false, 1, 0, 1);
    }

    // Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#StructuredControlFlow
    // Check the emitted edges and predecessor labels, independent of ID assignment.
    fn check_dowhile_cfg(
        compiled: &CompiledRdna2Shader,
        reversed: bool,
        loops: usize,
        selections: usize,
        conditionals: usize,
    ) {
        use std::collections::{BTreeMap, BTreeSet};

        let mut insts = &compiled.spirv.words[5..];
        let mut block = 0;
        let mut entry = None;
        let mut order = BTreeMap::new();
        let mut predecessors = BTreeMap::<_, BTreeSet<_>>::new();
        let mut phi_parents = Vec::new();
        let mut merges = BTreeSet::new();
        let mut back_edges = Vec::new();
        let mut branches = BTreeMap::new();
        let mut jumps = BTreeMap::new();
        let mut conditions = BTreeMap::new();
        let mut compares = BTreeMap::new();
        let mut phi_values = BTreeMap::new();
        while !insts.is_empty() {
            let (inst, rest) = insts.split_at((insts[0] >> 16) as usize);
            insts = rest;
            match inst[0] as u16 {
                248 => {
                    // OpLabel
                    block = inst[1];
                    entry.get_or_insert(block);
                    order.insert(block, order.len());
                }
                245 => {
                    // OpPhi
                    let parents: BTreeSet<_> = inst[4..].iter().step_by(2).copied().collect();
                    assert_eq!(parents.len() * 2 + 3, inst.len());
                    phi_parents.push((block, parents));
                    phi_values.insert(
                        inst[2],
                        inst[3..]
                            .chunks_exact(2)
                            .map(|pair| (pair[1], pair[0]))
                            .collect::<BTreeMap<_, _>>(),
                    );
                }
                170 | 176 => {
                    // OpIEqual / OpULessThan
                    compares.insert(block, inst[2]);
                }
                246 | 247 => {
                    // OpLoopMerge / OpSelectionMerge
                    assert!(merges.insert(inst[1]), "duplicate merge target {}", inst[1]);
                    if inst[0] as u16 == 246 {
                        back_edges.push((block, inst[1], inst[2]));
                    }
                }
                249 => {
                    // OpBranch
                    jumps.insert(block, inst[1]);
                    predecessors.entry(inst[1]).or_default().insert(block);
                }
                250 => {
                    // OpBranchConditional
                    conditions.insert(block, inst[1]);
                    branches.insert(block, (inst[2], inst[3]));
                    for target in &inst[2..4] {
                        predecessors.entry(*target).or_default().insert(block);
                    }
                }
                _ => {}
            }
        }

        let entry = entry.unwrap();
        assert!(
            !predecessors.contains_key(&entry),
            "branch to function entry"
        );
        assert_eq!(back_edges.len(), loops);
        assert_eq!(merges.len(), loops + selections);
        assert_eq!(branches.len(), conditionals);
        for (header, exit, cont) in back_edges {
            assert_ne!(exit, cont);
            assert_eq!(jumps[&cont], header);
            let preds = &predecessors[&cont];
            assert_eq!(preds.len(), 1);
            let latch = preds.first().unwrap();
            assert!(
                order[latch] < order[&cont],
                "latch must precede continue block"
            );
            assert_eq!(
                branches[latch],
                if reversed { (exit, cont) } else { (cont, exit) }
            );
            match compiled.name.as_str() {
                "early_exit" => {
                    // SCC0 exits when i < 2 is false. True must reach the add.
                    assert_eq!(branches[&jumps[&header]], (*latch, exit));
                }
                "scc_join" | "vcc_join" | "scc_changed" | "vcc_changed" => {
                    let body = jumps[&header];
                    let (join, local) = branches[&body];
                    assert_eq!(join, *latch);
                    assert_eq!(jumps[&local], join);
                    assert_eq!(conditions[&body], compares[&body]);
                    if compiled.name.ends_with("_changed") {
                        assert_eq!(phi_values.get(&conditions[latch]), Some(&compares));
                    } else {
                        assert_eq!(conditions[latch], conditions[&body]);
                    }
                }
                "scc_carry" | "vcc_carry" => {
                    let body = jumps[&header];
                    assert_eq!(branches[&body].0, *latch);
                    assert_eq!(conditions[latch], compares[latch]);
                    let incoming =
                        BTreeMap::from([(entry, compares[&entry]), (cont, compares[latch])]);
                    assert_eq!(phi_values.get(&conditions[&body]), Some(&incoming));
                }
                "double_guard" => {
                    let (inner, outer_merge) = branches[&entry];
                    let (entered, inner_merge) = branches[&inner];
                    assert_eq!(entered, header);
                    assert_eq!(jumps[&exit], inner_merge);
                    assert_eq!(jumps[&inner_merge], outer_merge);
                }
                "guarded" => {
                    let (entered, skipped) = branches[&entry];
                    assert_eq!(entered, header);
                    assert_eq!(jumps[&exit], skipped);
                    assert!(phi_parents.iter().any(|(id, _)| *id == skipped));
                }
                "forward_guards" | "forward_many" | "inside_one" | "inside_two" | "inside_many" => {
                    let (mut guard, mut next, count) = if compiled.name.starts_with("inside_") {
                        // The outermost guard rejoins at the latch itself.
                        let (join, fallthrough) = branches[&jumps[&header]];
                        assert_eq!(join, *latch);
                        assert!(phi_parents.iter().any(|(id, _)| *id == join));
                        (fallthrough, join, selections - 1)
                    } else {
                        (entry, header, selections)
                    };
                    for _ in 0..count {
                        let (join, fallthrough) = branches[&guard];
                        assert_eq!(jumps[&join], next);
                        assert!(phi_parents.iter().any(|(id, _)| *id == join));
                        guard = fallthrough;
                        next = join;
                    }
                    assert_eq!(jumps[&guard], next);
                }
                "forward_join" => {
                    let (assigned, preheader) = branches[&entry];
                    assert_eq!(jumps[&assigned], preheader);
                    assert_eq!(jumps[&preheader], header);
                    assert!(phi_parents.iter().any(|(id, _)| *id == preheader));
                }
                "entry_loop" => {
                    assert_eq!(jumps[&entry], header);
                    continue; // s16 is reset on each iteration.
                }
                "entry_input" => {
                    assert_eq!(jumps[&entry], header);
                    assert!(phi_parents
                        .iter()
                        .any(|(b, parents)| *b == header && parents.contains(&entry)));
                }
                _ => {}
            }
            assert!(phi_parents
                .iter()
                .any(|(b, parents)| *b == header && parents.contains(&cont)));
        }
        match compiled.name.as_str() {
            "entry_loop" => assert!(phi_parents.is_empty()),
            "entry_input" | "scc_join" | "vcc_join" => assert_eq!(phi_parents.len(), 1),
            _ => assert!(phi_parents.len() >= 2),
        }
        for (id, parents) in phi_parents {
            assert_eq!(
                parents, predecessors[&id],
                "wrong Phi parents in block {id}"
            );
        }
    }

    fn check_scalar_dowhile(
        name: &str,
        mut enc: Rdna2Encoder,
        header: usize,
        guard: Option<usize>,
        selections: usize,
    ) {
        enc.s_add_u32(16, Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(1));
        enc.s_cmp_lt_u32(Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(4));
        let back = enc.s_cbranch_scc1(0);
        enc.patch_sopp_branch(back, header);
        if let Some(branch) = guard {
            enc.patch_sopp_branch(branch, enc.current_word_offset());
        }
        enc.s_endpgm();
        let compiled = compile_rdna2_to_spirv(
            name,
            ShaderStage::Compute,
            [64, 1, 1],
            vec![],
            &enc.finish(),
            WaveTarget::Wave32,
            None,
        )
        .unwrap();
        check_dowhile_cfg(&compiled, false, 1, selections, 1 + selections);
    }

    #[test]
    fn dowhile_guard_skips_loop_without_sharing_its_merge() {
        let mut enc = Rdna2Encoder::new();
        enc.s_mov_b32(16, Rdna2Operand::InlineInt(0));
        enc.s_cmp_lt_u32(Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(2));
        let guard = enc.s_cbranch_scc0(0);
        let header = enc.current_word_offset();
        check_scalar_dowhile("guarded", enc, header, Some(guard), 1);
    }

    fn check_dowhile_output(name: &str, mut enc: Rdna2Encoder, selections: usize, output: u8) {
        enc.v_mov_b32(2, Rdna2Operand::Sgpr(output));
        enc.buffer_store_dword(2, 0, 0, 0);
        enc.s_endpgm();
        let compiled = compile_rdna2_to_spirv(
            name,
            ShaderStage::Compute,
            [64, 1, 1],
            vec![BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::StorageBufferU32 { readonly: false },
                name: "output".to_owned(),
            }],
            &enc.finish(),
            WaveTarget::Wave32,
            None,
        )
        .unwrap();
        check_dowhile_cfg(&compiled, false, 1, selections, 1 + selections);
    }

    #[test]
    fn dowhile_guards_skip_the_same_payload() {
        use Rdna2Operand::{InlineInt, Sgpr};
        for (name, count) in [("inside_one", 1), ("inside_two", 2), ("inside_many", 4)] {
            let mut enc = Rdna2Encoder::new();
            enc.s_mov_b32(16, InlineInt(0));
            enc.s_mov_b32(17, InlineInt(0));
            let header = enc.current_word_offset();
            let mut guards = Vec::new();
            for limit in 1..=count {
                enc.s_cmp_lt_u32(Sgpr(16), InlineInt(limit));
                guards.push(enc.s_cbranch_scc1(0));
            }
            // Only iterations with s16 >= count increment the output.
            enc.s_add_u32(17, Sgpr(17), InlineInt(1));
            for guard in guards {
                enc.patch_sopp_branch(guard, enc.current_word_offset());
            }
            enc.s_add_u32(16, Sgpr(16), InlineInt(1));
            enc.s_cmp_lt_u32(Sgpr(16), InlineInt(5));
            let back = enc.s_cbranch_scc1(0);
            enc.patch_sopp_branch(back, header);
            check_dowhile_output(name, enc, count as usize, 17);
        }
    }

    #[test]
    fn dowhile_two_guards_skipping_the_same_loop() {
        use Rdna2Operand::{InlineInt, Sgpr};
        let mut enc = Rdna2Encoder::new();
        enc.s_mov_b32(16, InlineInt(0));
        enc.s_cmp_lt_u32(Sgpr(16), InlineInt(1));
        let outer = enc.s_cbranch_scc0(0);
        enc.s_cmp_lt_u32(Sgpr(16), InlineInt(2));
        let inner = enc.s_cbranch_scc0(0);
        let header = enc.current_word_offset();
        enc.s_add_u32(16, Sgpr(16), InlineInt(1));
        enc.s_cmp_lt_u32(Sgpr(16), InlineInt(4));
        let back = enc.s_cbranch_scc1(0);
        enc.patch_sopp_branch(back, header);
        enc.patch_sopp_branch(inner, enc.current_word_offset());
        enc.patch_sopp_branch(outer, enc.current_word_offset());
        check_dowhile_output("double_guard", enc, 2, 16);
    }

    fn check_dowhile_flag(name: &str, vcc: bool, changed: bool) {
        use Rdna2Operand::{InlineInt, Sgpr};
        let mut enc = Rdna2Encoder::new();
        enc.s_mov_b32(16, InlineInt(0));
        if vcc {
            enc.v_mov_b32(1, InlineInt(4));
        }
        let header = enc.current_word_offset();
        enc.s_add_u32(16, Sgpr(16), InlineInt(1));
        let skip = if vcc {
            enc.v_cmp_lt_u32(Sgpr(16), 1);
            enc.s_cbranch_vccnz(0)
        } else {
            enc.s_cmp_lt_u32(Sgpr(16), InlineInt(4));
            enc.s_cbranch_scc1(0)
        };
        // Preserve the predicate (four iterations) or extend the loop to five.
        if !changed {
            enc.s_mov_b32(17, InlineInt(7));
        } else if vcc {
            enc.v_cmp_eq_u32(Sgpr(16), 1);
        } else {
            enc.s_cmp_lt_u32(Sgpr(16), InlineInt(5));
        }
        enc.patch_sopp_branch(skip, enc.current_word_offset());
        let back = if vcc {
            enc.s_cbranch_vccnz(0)
        } else {
            enc.s_cbranch_scc1(0)
        };
        enc.patch_sopp_branch(back, header);
        check_dowhile_output(name, enc, 1, 16);
    }

    #[test]
    fn dowhile_scc_preserved_at_latch() {
        check_dowhile_flag("scc_join", false, false);
    }

    #[test]
    fn dowhile_vcc_preserved_at_latch() {
        check_dowhile_flag("vcc_join", true, false);
    }

    #[test]
    fn dowhile_scc_changed_at_latch() {
        check_dowhile_flag("scc_changed", false, true);
    }

    #[test]
    fn dowhile_vcc_changed_at_latch() {
        check_dowhile_flag("vcc_changed", true, true);
    }

    fn check_dowhile_carried_flag(name: &str, vcc: bool) {
        use Rdna2Operand::{InlineInt, Sgpr};
        let mut enc = Rdna2Encoder::new();
        enc.s_mov_b32(16, InlineInt(0));
        if vcc {
            enc.v_mov_b32(1, InlineInt(5));
            enc.v_cmp_eq_u32(Sgpr(16), 1);
        } else {
            enc.s_cmp_lt_u32(Sgpr(16), InlineInt(0));
        }
        // False on entry, true on every back edge. Count 2, 3, 4, 5.
        let header = enc.current_word_offset();
        let skip = if vcc {
            enc.s_cbranch_vccnz(0)
        } else {
            enc.s_cbranch_scc1(0)
        };
        enc.s_add_u32(16, Sgpr(16), InlineInt(1));
        enc.patch_sopp_branch(skip, enc.current_word_offset());
        enc.s_add_u32(16, Sgpr(16), InlineInt(1));
        let back = if vcc {
            enc.v_cmp_lt_u32(Sgpr(16), 1);
            enc.s_cbranch_vccnz(0)
        } else {
            enc.s_cmp_lt_u32(Sgpr(16), InlineInt(5));
            enc.s_cbranch_scc1(0)
        };
        enc.patch_sopp_branch(back, header);
        check_dowhile_output(name, enc, 1, 16);
    }

    #[test]
    fn dowhile_scc_carried_to_header() {
        check_dowhile_carried_flag("scc_carry", false);
    }

    #[test]
    fn dowhile_vcc_carried_to_header() {
        check_dowhile_carried_flag("vcc_carry", true);
    }

    #[test]
    fn dowhile_joins_forward_values_before_loop_carried_phi() {
        let mut enc = Rdna2Encoder::new();
        enc.s_mov_b32(16, Rdna2Operand::InlineInt(0));
        enc.s_cmp_lt_u32(Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(2));
        let skip = enc.s_cbranch_scc0(0);
        enc.s_mov_b32(16, Rdna2Operand::InlineInt(2));
        let header = enc.current_word_offset();
        enc.patch_sopp_branch(skip, header);
        check_scalar_dowhile("forward_join", enc, header, None, 1);
    }

    #[test]
    fn dowhile_multiple_guards_enter_the_same_header() {
        use Rdna2Operand::{InlineInt, Sgpr};
        for (name, count) in [("forward_guards", 2), ("forward_many", 6)] {
            let mut enc = Rdna2Encoder::new();
            enc.s_mov_b32(16, InlineInt(0));
            let mut guards = Vec::new();
            for _ in 0..count {
                enc.s_cmp_lt_u32(Sgpr(16), InlineInt(2));
                guards.push(enc.s_cbranch_scc1(0));
            }
            enc.s_mov_b32(16, InlineInt(2));
            let header = enc.current_word_offset();
            for guard in guards {
                enc.patch_sopp_branch(guard, header);
            }
            check_scalar_dowhile(name, enc, header, None, count);
        }
    }

    #[test]
    fn dowhile_nested_loops_share_the_first_instruction() {
        use Rdna2Operand::{InlineInt, Sgpr};
        let mut enc = Rdna2Encoder::new();
        enc.s_mov_b32(16, InlineInt(0));
        enc.s_mov_b32(17, InlineInt(0));
        let header = enc.current_word_offset();
        for (reg, limit) in [(16, 4), (17, 2)] {
            enc.s_add_u32(reg, Sgpr(reg), InlineInt(1));
            enc.s_cmp_lt_u32(Sgpr(reg), InlineInt(limit));
            let back = enc.s_cbranch_scc1(0);
            enc.patch_sopp_branch(back, header);
        }
        enc.s_endpgm();
        let compiled = compile_rdna2_to_spirv(
            "shared_start",
            ShaderStage::Compute,
            [64, 1, 1],
            vec![],
            &enc.finish(),
            WaveTarget::Wave32,
            None,
        )
        .unwrap();
        check_dowhile_cfg(&compiled, false, 2, 0, 2);
    }

    #[test]
    fn dowhile_first_instruction_has_a_separate_entry() {
        let mut enc = Rdna2Encoder::new();
        enc.s_mov_b32(16, Rdna2Operand::InlineInt(5));
        check_scalar_dowhile("entry_loop", enc, 0, None, 0);

        // Invocation input v0 must also be carried on the back edge when written.
        let mut enc = Rdna2Encoder::new();
        enc.v_add_nc_u32(0, Rdna2Operand::InlineInt(1), 0);
        enc.s_mov_b32(16, Rdna2Operand::InlineInt(5));
        check_scalar_dowhile("entry_input", enc, 0, None, 0);
    }

    #[test]
    fn dowhile_reversed() {
        check_dowhile_variant("reversed", 1, 0, 1);
    }

    #[test]
    fn dowhile_nested() {
        check_dowhile_variant("nested", 2, 0, 2);
    }

    #[test]
    fn dowhile_early_exit() {
        check_dowhile_variant("early_exit", 1, 0, 2);
    }

    #[test]
    fn dowhile_skip_body() {
        check_dowhile_variant("skip_body", 1, 1, 2);
    }

    // Spec: https://gpuopen.com/download/rdna2-shader-instruction-set-architecture.pdf (SOPP)
    fn check_dowhile_variant(variant: &str, loops: usize, selections: usize, conditionals: usize) {
        let mut enc = Rdna2Encoder::new();
        enc.buffer_load_dword(1, 0, 0, 0);
        enc.v_mov_b32(2, Rdna2Operand::InlineFloatBits(0));
        enc.s_mov_b32(16, Rdna2Operand::InlineInt(0));
        let outer = enc.current_word_offset();
        let reversed = variant == "reversed";
        let mut exit = None;
        let mut skip = None;
        match variant {
            "early_exit" => {
                enc.s_cmp_lt_u32(Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(2));
                exit = Some(enc.s_cbranch_scc0(0));
            }
            "skip_body" => {
                enc.s_cmp_lt_u32(Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(1));
                skip = Some(enc.s_cbranch_scc1(0));
            }
            "nested" => enc.s_mov_b32(17, Rdna2Operand::InlineInt(0)),
            _ => {}
        }
        let inner = enc.current_word_offset();
        enc.v_add_f32(2, Rdna2Operand::Vgpr(2), 1);
        if variant == "nested" {
            enc.s_add_u32(17, Rdna2Operand::Sgpr(17), Rdna2Operand::InlineInt(1));
            enc.s_cmp_lt_u32(Rdna2Operand::Sgpr(17), Rdna2Operand::InlineInt(2));
            let branch = enc.s_cbranch_scc1(0);
            enc.patch_sopp_branch(branch, inner);
        }
        if let Some(branch) = skip {
            enc.patch_sopp_branch(branch, enc.current_word_offset());
        }
        enc.s_add_u32(16, Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(1));
        let branch = if reversed {
            enc.s_cmp_ge_i32(Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(4));
            enc.s_cbranch_scc0(0)
        } else {
            enc.s_cmp_lt_u32(Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(4));
            enc.s_cbranch_scc1(0)
        };
        enc.patch_sopp_branch(branch, outer);
        if let Some(branch) = exit {
            enc.patch_sopp_branch(branch, enc.current_word_offset());
        }
        enc.buffer_store_dword(2, 0, 4, 0);
        enc.s_endpgm();
        let bindings = (0..2)
            .map(|binding| BindingDesc {
                set: 0,
                binding,
                kind: BindingKind::StorageBufferF32 {
                    readonly: binding == 0,
                },
                name: format!("buf{binding}"),
            })
            .collect();
        let compiled = compile_rdna2_to_spirv(
            variant,
            ShaderStage::Compute,
            [64, 1, 1],
            bindings,
            &enc.finish(),
            WaveTarget::Wave32,
            None,
        )
        .unwrap();
        check_dowhile_cfg(&compiled, reversed, loops, selections, conditionals);
    }

    #[test]
    fn compiles_vertex_and_fragment_stages_to_valid_spirv_1_5() {
        let vs = compile_m4_vertex_shader(WaveTarget::Wave32, None)
            .expect("RDNA2 vertex shader compiles cleanly");
        assert_eq!(vs.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(vs.spirv.words[1], SPIRV_VERSION_1_5);
        assert_eq!(vs.spirv.validation.execution_model, EXEC_MODEL_VERTEX);
        assert!(vs.spirv.validation.instruction_count > 10);

        let fs = compile_m4_fragment_shader(WaveTarget::Wave32, None)
            .expect("RDNA2 fragment shader compiles cleanly");
        assert_eq!(fs.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(fs.spirv.words[1], SPIRV_VERSION_1_5);
        assert_eq!(fs.spirv.validation.execution_model, EXEC_MODEL_FRAGMENT);
        assert!(fs.spirv.validation.instruction_count > 10);
    }

    #[test]
    fn compiles_3d_vertex_and_textured_fragment_shaders_to_valid_spirv_1_5() {
        let vs3d = compile_m4_3d_vertex_shader(WaveTarget::Wave32, None)
            .expect("RDNA2 3D vertex shader compiles cleanly");
        assert_eq!(vs3d.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(vs3d.spirv.words[1], SPIRV_VERSION_1_5);
        assert_eq!(vs3d.spirv.validation.execution_model, EXEC_MODEL_VERTEX);
        assert_eq!(vs3d.rdna2_instruction_count, 4);

        let fs3d = compile_m4_3d_fragment_shader(WaveTarget::Wave32, None)
            .expect("RDNA2 3D fragment shader compiles cleanly");
        assert_eq!(fs3d.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(fs3d.spirv.words[1], SPIRV_VERSION_1_5);
        assert_eq!(fs3d.spirv.validation.execution_model, EXEC_MODEL_FRAGMENT);
        assert!(fs3d.spirv.validation.uses_image_sampling);
        assert_eq!(fs3d.ir_module.telemetry.image_sample_ops, 1);
    }

    #[test]
    fn compiles_m6_extended_ops_with_explicit_lod_and_atomics() {
        let lod = compile_m6_lod_probe_compute_shader(WaveTarget::Wave32, None)
            .expect("lod probe compiles");
        assert!(lod.ir_module.blocks[0]
            .ops
            .iter()
            .any(|i| matches!(i.op, IrOp::SampleTexture2d { .. })));

        let gbuf_fs = compile_m6_gbuffer_fragment_shader(WaveTarget::Wave32, None)
            .expect("gbuffer fs compiles");
        let outs: Vec<u32> = gbuf_fs.ir_module.blocks[0]
            .ops
            .iter()
            .filter_map(|i| match i.op {
                IrOp::StoreOutput { location, .. } => Some(location),
                _ => None,
            })
            .collect();
        assert_eq!(outs, vec![0, 1]);

        let vis = compile_m6_visibility_compute_shader(WaveTarget::Wave32, None)
            .expect("visibility compute compiles");
        assert!(vis.ir_module.blocks[0]
            .ops
            .iter()
            .any(|i| matches!(i.op, IrOp::Med3F32(..))));
        assert!(vis.ir_module.blocks[0]
            .ops
            .iter()
            .any(|i| matches!(i.op, IrOp::AtomicAddStorageU32 { .. })));
    }

    #[test]
    fn compiles_gfx103_ps_with_vnop_vintrp_vop3p_and_extended_valu_to_valid_spirv_1_5() {
        let mut enc = Rdna2Encoder::new();
        // Leading VOP3 V_NOP with src2 == 255 marker bits (must not consume a literal word)
        enc.v_nop_e64(0x0001, (255u32 << 18) | 0x1234);
        // Interpolate attr0.x/y/z via P1+P2 and attr1.w via MOV
        enc.v_interp_p1_f32(2, 0, 0, 0);
        enc.v_interp_p2_f32(2, 1, 0, 0);
        enc.v_interp_p1_f32(3, 0, 0, 1);
        enc.v_interp_p2_f32(3, 1, 0, 1);
        enc.v_interp_p1_f32(4, 0, 0, 2);
        enc.v_interp_p2_f32(4, 1, 0, 2);
        enc.v_interp_mov_f32(5, 2, 1, 3);
        // VOP2 extended ops (subrev, madak, fmamk, fmaak, fmaak_f16)
        enc.v_subrev_f32(6, Rdna2Operand::Vgpr(2), 3);
        enc.v_madak_f32(7, Rdna2Operand::Vgpr(6), 4, 0.25);
        enc.v_fmamk_f32(8, Rdna2Operand::Vgpr(7), 5, 1.5);
        enc.v_fmaak_f32(9, Rdna2Operand::Vgpr(8), 2, 0.125);
        // VOP1 exp/log
        enc.v_exp_f32(10, Rdna2Operand::Vgpr(9));
        enc.v_log_f32(11, Rdna2Operand::Vgpr(10));
        // VOP3P packed f16 + dot2 + fma_mix_f32
        enc.v_cvt_pkrtz_f16_f32(12, Rdna2Operand::Vgpr(2), 3);
        enc.v_cvt_pkrtz_f16_f32(13, Rdna2Operand::Vgpr(4), 5);
        enc.vop3p(
            0x0F,
            14,
            Rdna2Operand::Vgpr(12),
            Rdna2Operand::Vgpr(13),
            None,
            0,
            0b011,
            0,
            0,
            false,
        ); // v_pk_add_f16
        enc.vop3p(
            0x10,
            15,
            Rdna2Operand::Vgpr(14),
            Rdna2Operand::Vgpr(12),
            None,
            0,
            0b011,
            0,
            0,
            false,
        ); // v_pk_mul_f16
        enc.vop3p(
            0x0E,
            16,
            Rdna2Operand::Vgpr(15),
            Rdna2Operand::Vgpr(13),
            Some(Rdna2Operand::Vgpr(12)),
            0,
            0b111,
            0,
            0,
            true,
        ); // v_pk_fma_f16 clamp
        enc.v_fmaak_f16(17, Rdna2Operand::Vgpr(16), 12, 0x3C00);
        enc.vop3p(
            0x13,
            18,
            Rdna2Operand::Vgpr(16),
            Rdna2Operand::Vgpr(17),
            Some(Rdna2Operand::Vgpr(11)),
            0,
            0b111,
            0,
            0,
            false,
        ); // v_dot2_f32_f16
        enc.vop3p(
            0x20,
            19,
            Rdna2Operand::Vgpr(18),
            Rdna2Operand::Vgpr(16),
            Some(Rdna2Operand::Vgpr(5)),
            0,
            0b010,
            0,
            0,
            true,
        ); // v_fma_mix_f32
           // Internal VOP3 V_NOP + MRT0 export
        enc.v_nop_e64(0, 0);
        enc.exp(0, 0xF, false, true, [19, 18, 11, 5]);
        enc.s_endpgm();

        let compiled = compile_rdna2_to_spirv(
            "gfx103_ps_vintrp_vop3p",
            ShaderStage::Fragment,
            [1, 1, 1],
            Vec::new(),
            &enc.finish(),
            WaveTarget::Wave32,
            None,
        )
        .expect("GFX10.3 PS with VINTRP + VOP3P + VOP3 V_NOP compiles to valid SPIR-V 1.5");
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(compiled.spirv.words[1], SPIRV_VERSION_1_5);
        assert_eq!(
            compiled.spirv.validation.execution_model,
            EXEC_MODEL_FRAGMENT
        );
        let ops: Vec<&IrOp> = compiled
            .ir_module
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter())
            .map(|i| &i.op)
            .collect();
        assert!(ops
            .iter()
            .any(|o| matches!(o, IrOp::LoadInput { location: 1 })));
        assert!(ops.iter().any(|o| matches!(o, IrOp::PackHalf2x16(_))));
        assert!(ops.iter().any(|o| matches!(o, IrOp::UnpackHalf2x16(_))));
        assert!(ops.iter().any(|o| matches!(o, IrOp::Exp2F32(_))));
        assert!(ops.iter().any(|o| matches!(o, IrOp::Log2F32(_))));
    }

    #[test]
    fn compiles_gfx103_vs_with_mtbuf_smem_x16_vop3_lshl_add_and_vopc_neq_to_valid_spirv_1_5() {
        let mut enc = Rdna2Encoder::new();
        enc.v_nop_e64(0, 255u32 << 18);
        // SMEM 0x0C: s_buffer_load_dwordx16 s[16:31], s[0:3], 0
        enc.s_buffer_load_dwordx16(16, 0, 0);
        // MTBUF tbuffer_load_format_xyzw (op=3) from storage buffer binding 1 (srsrc=s[4:7])
        enc.mtbuf(0x3, 0x2B, 4, 0, 4, 128, 0, false, true);
        // MTBUF tbuffer_load_format_xyz (op=2) from unbound vertex buffer (srsrc=s[8:11] -> Location 2)
        enc.mtbuf(0x2, 0x2A, 8, 0, 8, 128, 0, false, true);
        // VOP3 0x346 v_lshl_add_u32 + VOP2 0x29 v_sub_co_ci_u32 + VOP3 VOPC 0x00D v_cmp_neq_f32
        enc.v_lshl_add_u32(
            12,
            Rdna2Operand::Vgpr(0),
            Rdna2Operand::InlineInt(2),
            Rdna2Operand::InlineInt(1),
        );
        enc.v_sub_co_ci_u32(13, Rdna2Operand::Vgpr(12), 0);
        enc.v_cmp_e64(0x0D, 32, Rdna2Operand::Vgpr(4), Rdna2Operand::Sgpr(16));
        enc.v_cndmask_b32(14, Rdna2Operand::Vgpr(4), 8);
        // Export POS0 (target=12) and PARAM0 (target=32)
        enc.exp(12, 0xF, false, false, [14, 5, 6, 7]);
        enc.exp(32, 0xF, false, true, [8, 9, 10, 7]);
        enc.s_endpgm();

        let bindings = vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::UniformBuffer { vec4_count: 8 },
                name: "cb0".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 1,
                kind: BindingKind::StorageBufferF32 { readonly: true },
                name: "vb0".to_owned(),
            },
        ];
        let compiled = compile_rdna2_to_spirv(
            "gfx103_vs_mtbuf",
            ShaderStage::Vertex,
            [1, 1, 1],
            bindings,
            &enc.finish(),
            WaveTarget::Wave32,
            None,
        )
        .expect("GFX10.3 VS with MTBUF + SMEM x16 + VOP3 lshl_add compiles to valid SPIR-V 1.5");
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(compiled.spirv.words[1], SPIRV_VERSION_1_5);
        assert_eq!(compiled.spirv.validation.execution_model, EXEC_MODEL_VERTEX);
        let ops: Vec<&IrOp> = compiled
            .ir_module
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter())
            .map(|i| &i.op)
            .collect();
        assert!(ops
            .iter()
            .any(|o| matches!(o, IrOp::UniformLoadVec4 { vec4_index: 3, .. })));
        assert!(ops
            .iter()
            .any(|o| matches!(o, IrOp::LoadStorageF32 { binding: 1, .. })));
        assert!(ops
            .iter()
            .any(|o| matches!(o, IrOp::LoadInput { location: 2 })));
        assert!(ops.iter().any(|o| matches!(o, IrOp::CmpNeF32(..))));
    }

    #[test]
    fn compiles_gfx103_cs_with_mimg_load_store_and_vop3p_int_dot_to_valid_spirv_1_5() {
        let mut enc = Rdna2Encoder::new();
        enc.image_load(4, 0, 0, 0xF);
        enc.vop3p(
            0x0A,
            8,
            Rdna2Operand::Vgpr(0),
            Rdna2Operand::InlineInt(0x0001_0001),
            None,
            0,
            0b011,
            0,
            0,
            false,
        ); // v_pk_add_u16
        enc.vop3p(
            0x16,
            9,
            Rdna2Operand::Vgpr(8),
            Rdna2Operand::InlineInt(1),
            Some(Rdna2Operand::InlineInt(0)),
            0,
            0b111,
            0,
            0,
            false,
        ); // v_dot4_i32_i8
        enc.vop3p(
            0x21,
            10,
            Rdna2Operand::Vgpr(4),
            Rdna2Operand::Vgpr(5),
            Some(Rdna2Operand::Vgpr(6)),
            0,
            0,
            0,
            0,
            false,
        ); // v_fma_mixlo_f16
        enc.vop3p(
            0x22,
            10,
            Rdna2Operand::Vgpr(5),
            Rdna2Operand::Vgpr(6),
            Some(Rdna2Operand::Vgpr(7)),
            0,
            0,
            0,
            0,
            false,
        ); // v_fma_mixhi_f16
        enc.image_store(4, 0, 4, 0xF);
        enc.s_endpgm();

        let bindings = vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::SampledImage2d,
                name: "tex0".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 1,
                kind: BindingKind::StorageBufferF32 { readonly: false },
                name: "out_buf".to_owned(),
            },
        ];
        let compiled = compile_rdna2_to_spirv(
            "gfx103_cs_mimg_vop3p",
            ShaderStage::Compute,
            [8, 8, 1],
            bindings,
            &enc.finish(),
            WaveTarget::Wave64,
            None,
        )
        .expect("GFX10.3 CS with MIMG load/store + VOP3P int/dot compiles to valid SPIR-V 1.5");
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(compiled.spirv.words[1], SPIRV_VERSION_1_5);
        assert_eq!(
            compiled.spirv.validation.execution_model,
            EXEC_MODEL_GL_COMPUTE
        );
        let ops: Vec<&IrOp> = compiled
            .ir_module
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter())
            .map(|i| &i.op)
            .collect();
        assert!(ops.iter().any(|o| matches!(o, IrOp::FetchTexture2d { .. })));
        assert!(ops
            .iter()
            .any(|o| matches!(o, IrOp::StoreStorageF32 { binding: 1, .. })));
    }

    #[test]
    fn rdna2_mubuf_x2_x3_loads_and_stores_lower_to_valid_spirv15() {
        let mut enc = Rdna2Encoder::new();
        // Load 2 dwords into v[2:3] (MUBUF 0x0D) and 3 dwords into v[4:6] (MUBUF 0x0F).
        enc.buffer_load_dwordx2(2, 0, 0, 0);
        enc.buffer_load_dwordx3(4, 0, 0, 8);
        // Combine loaded components and store back via x2 (0x1D) and x3 (0x1F).
        enc.v_add_f32(2, Rdna2Operand::Vgpr(2), 4);
        enc.v_add_f32(3, Rdna2Operand::Vgpr(3), 5);
        enc.buffer_store_dwordx2(2, 0, 4, 0);
        enc.buffer_store_dwordx3(4, 0, 4, 8);
        enc.s_endpgm();

        let words = enc.finish();
        let decoded = Rdna2Decoder::decode(&words).expect("decode MUBUF x2/x3");
        assert!(decoded.iter().any(|i| matches!(
            i.kind,
            Rdna2InsnKind::Memory {
                op: MemOp::BufferLoadDwordx2,
                data_reg: 2,
                ..
            }
        )));
        assert!(decoded.iter().any(|i| matches!(
            i.kind,
            Rdna2InsnKind::Memory {
                op: MemOp::BufferLoadDwordx3,
                data_reg: 4,
                ..
            }
        )));

        let bindings = vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::StorageBufferF32 { readonly: true },
                name: "in_buf".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 1,
                kind: BindingKind::StorageBufferF32 { readonly: false },
                name: "out_buf".to_owned(),
            },
        ];
        let compiled = compile_rdna2_to_spirv(
            "mubuf_x2_x3_cs",
            ShaderStage::Compute,
            [64, 1, 1],
            bindings,
            &words,
            WaveTarget::Wave32,
            None,
        )
        .expect("MUBUF 0x0D/0x0F/0x1D/0x1F compile to valid SPIR-V 1.5");
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(compiled.spirv.words[1], SPIRV_VERSION_1_5);
        let ops: Vec<&IrOp> = compiled
            .ir_module
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter())
            .map(|i| &i.op)
            .collect();
        let load_count = ops
            .iter()
            .filter(|o| matches!(o, IrOp::LoadStorageF32 { binding: 0, .. }))
            .count();
        let store_count = ops
            .iter()
            .filter(|o| matches!(o, IrOp::StoreStorageF32 { binding: 1, .. }))
            .count();
        assert_eq!(load_count, 5, "x2 + x3 should emit 5 storage loads");
        assert_eq!(store_count, 5, "x2 + x3 should emit 5 storage stores");
    }

    #[test]
    fn rdna2_uniform_load_vec4_supports_large_ubo_and_storage_buffers() {
        // Test 1: UniformBuffer with declared vec4_count smaller than max accessed vec4_index
        // (s_buffer_load_dwordx16 at byte offset 320 -> vec4_index 20..23 -> requires >= 24 vec4s).
        let mut enc_ubo = Rdna2Encoder::new();
        enc_ubo.s_buffer_load_dwordx16(16, 0, 320);
        enc_ubo.v_mov_b32(1, Rdna2Operand::Sgpr(31));
        enc_ubo.buffer_store_dword(1, 0, 4, 0);
        enc_ubo.s_endpgm();

        let compiled_ubo = compile_rdna2_to_spirv(
            "large_ubo_vec4_cs",
            ShaderStage::Compute,
            [64, 1, 1],
            vec![
                BindingDesc {
                    set: 0,
                    binding: 0,
                    kind: BindingKind::UniformBuffer { vec4_count: 16 },
                    name: "cb0".to_owned(),
                },
                BindingDesc {
                    set: 0,
                    binding: 1,
                    kind: BindingKind::StorageBufferF32 { readonly: false },
                    name: "out0".to_owned(),
                },
            ],
            &enc_ubo.finish(),
            WaveTarget::Wave32,
            None,
        )
        .expect("UniformLoadVec4 auto-grows UniformBuffer vec4_count cleanly");
        assert_eq!(compiled_ubo.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(compiled_ubo.spirv.words[1], SPIRV_VERSION_1_5);

        // Test 2: UniformLoadVec4 reading from StorageBufferF32 (and StorageBufferU32).
        for kind in [
            BindingKind::StorageBufferF32 { readonly: true },
            BindingKind::StorageBufferU32 { readonly: true },
        ] {
            let mut enc_ssbo = Rdna2Encoder::new();
            enc_ssbo.s_buffer_load_dwordx16(16, 0, 64);
            enc_ssbo.v_mov_b32(1, Rdna2Operand::Sgpr(19));
            enc_ssbo.buffer_store_dword(1, 0, 4, 0);
            enc_ssbo.s_endpgm();

            let compiled_ssbo = compile_rdna2_to_spirv(
                "ssbo_uniform_vec4_cs",
                ShaderStage::Compute,
                [64, 1, 1],
                vec![
                    BindingDesc {
                        set: 0,
                        binding: 0,
                        kind,
                        name: "ssbo_cb0".to_owned(),
                    },
                    BindingDesc {
                        set: 0,
                        binding: 1,
                        kind: BindingKind::StorageBufferF32 { readonly: false },
                        name: "out0".to_owned(),
                    },
                ],
                &enc_ssbo.finish(),
                WaveTarget::Wave32,
                None,
            )
            .expect("UniformLoadVec4 reads from StorageBuffer bindings cleanly");
            assert_eq!(compiled_ssbo.spirv.words[0], SPIRV_MAGIC);
            assert_eq!(compiled_ssbo.spirv.words[1], SPIRV_VERSION_1_5);
        }
    }

    #[test]
    fn rdna2_storage_image2d_load_and_store_compile_to_valid_spirv15() {
        let mut enc = Rdna2Encoder::new();
        enc.image_load(4, 0, 0, 0xF);
        enc.image_store(4, 0, 4, 0xF);
        enc.s_endpgm();

        let compiled = compile_rdna2_to_spirv(
            "storage_image_rw_cs",
            ShaderStage::Compute,
            [8, 8, 1],
            vec![
                BindingDesc {
                    set: 0,
                    binding: 0,
                    kind: BindingKind::StorageImage2d,
                    name: "src_img".to_owned(),
                },
                BindingDesc {
                    set: 0,
                    binding: 1,
                    kind: BindingKind::StorageImage2d,
                    name: "dst_img".to_owned(),
                },
            ],
            &enc.finish(),
            WaveTarget::Wave64,
            None,
        )
        .expect("StorageImage2d image_load + image_store compiles to valid SPIR-V 1.5");
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(compiled.spirv.words[1], SPIRV_VERSION_1_5);
        let ops: Vec<&IrOp> = compiled
            .ir_module
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter())
            .map(|i| &i.op)
            .collect();
        assert!(ops.iter().any(|o| matches!(
            o,
            IrOp::LoadStorageImage2d {
                image_binding: 0,
                ..
            }
        )));
        assert!(ops.iter().any(|o| matches!(
            o,
            IrOp::StoreStorageImage2d {
                image_binding: 1,
                ..
            }
        )));
    }

    #[test]
    fn rdna2_disambiguates_reused_sgpr_quad_between_storage_image_and_buffer() {
        // Phase 1: s[4:7] (slot 1) used as a buffer descriptor for SMEM + MUBUF.
        // Phase 2: s[4:7] (slot 1) reused as a T# image descriptor for image_load + image_store.
        let mut enc = Rdna2Encoder::new();
        enc.s_buffer_load_dwordx16(16, 4, 64);
        enc.buffer_load_dword(2, 0, 4, 0);
        enc.v_add_f32(2, Rdna2Operand::Sgpr(16), 2);
        enc.image_load(4, 0, 4, 0xF);
        enc.v_add_f32(4, Rdna2Operand::Vgpr(2), 4);
        enc.image_store(4, 0, 4, 0xF);
        enc.s_endpgm();
        let words = enc.finish();

        // Test with slot 1 initially declared as StorageImage2d (and slot 0 as Sampler)
        // to prove SMEM, MUBUF, and MIMG disambiguate cleanly onto distinct bindings.
        let bindings = vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::Sampler,
                name: "s0".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 4,
                kind: BindingKind::StorageImage2d,
                name: "img4".to_owned(),
            },
        ];

        let compiled = compile_rdna2_to_spirv(
            "reused_sgpr_disambig_cs",
            ShaderStage::Compute,
            [8, 8, 1],
            bindings,
            &words,
            WaveTarget::Wave64,
            None,
        )
        .expect("reused SGPR quad between StorageImage2d and SMEM/MUBUF compiles cleanly");
        assert_eq!(compiled.spirv.words[0], SPIRV_MAGIC);
        assert_eq!(compiled.spirv.words[1], SPIRV_VERSION_1_5);

        // Verify all emitted bindings have strictly unique binding numbers.
        let unique: std::collections::BTreeSet<u32> = compiled
            .ir_module
            .bindings
            .iter()
            .map(|b| b.binding)
            .collect();
        assert_eq!(unique.len(), compiled.ir_module.bindings.len());
        assert!(compiled
            .ir_module
            .bindings
            .iter()
            .any(|b| b.binding == 4 && matches!(b.kind, BindingKind::StorageImage2d)));
        assert!(compiled.ir_module.bindings.iter().any(|b| {
            b.binding != 4
                && matches!(
                    b.kind,
                    BindingKind::UniformBuffer { .. } | BindingKind::StorageBufferF32 { .. }
                )
        }));
    }

    fn collect_spirv_merge_targets(words: &[u32]) -> Vec<(u16, u32)> {
        const OP_LOOP_MERGE: u16 = 246;
        const OP_SELECTION_MERGE: u16 = 247;
        let mut out = Vec::new();
        let mut idx = 5usize;
        while idx < words.len() {
            let wc = (words[idx] >> 16) as usize;
            let op = (words[idx] & 0xFFFF) as u16;
            if wc == 0 || idx + wc > words.len() {
                break;
            }
            if matches!(op, OP_SELECTION_MERGE | OP_LOOP_MERGE) && wc >= 2 {
                out.push((op, words[idx + 1]));
            }
            idx += wc;
        }
        out
    }

    #[test]
    fn rdna2_nested_and_cascade_branches_emit_unique_selection_merge_targets() {
        let bindings = || {
            vec![
                BindingDesc {
                    set: 0,
                    binding: 0,
                    kind: BindingKind::StorageBufferF32 { readonly: true },
                    name: "src".to_owned(),
                },
                BindingDesc {
                    set: 0,
                    binding: 1,
                    kind: BindingKind::StorageBufferF32 { readonly: false },
                    name: "dst".to_owned(),
                },
            ]
        };

        // 1. Nested sequential guards (SCC + VCC) converging on the same target block
        //    with VGPR mutations on every path so OpPhi splitting is exercised.
        let mut nested = Rdna2Encoder::new();
        nested.buffer_load_dword(1, 0, 0, 0);
        nested.v_mov_b32(2, Rdna2Operand::InlineFloatBits(0x3F80_0000)); // 1.0
        nested.s_cmp_eq_i32(Rdna2Operand::Sgpr(0), Rdna2Operand::InlineInt(0));
        let br_outer = nested.s_cbranch_scc1(0);
        nested.v_add_f32(2, Rdna2Operand::Vgpr(2), 1);
        nested.v_cmp_gt_f32(Rdna2Operand::InlineFloatBits(0), 1);
        let br_inner = nested.s_cbranch_vccz(0);
        nested.v_add_f32(2, Rdna2Operand::Vgpr(2), 1);
        let merge_nested = nested.current_word_offset();
        nested.patch_sopp_branch(br_outer, merge_nested);
        nested.patch_sopp_branch(br_inner, merge_nested);
        nested.buffer_store_dword(2, 0, 4, 0);
        nested.s_endpgm();

        let compiled_nested = compile_rdna2_to_spirv(
            "nested_shared_merge_cs",
            ShaderStage::Compute,
            [64, 1, 1],
            bindings(),
            &nested.finish(),
            WaveTarget::Wave64,
            None,
        )
        .expect("nested branches sharing a merge target must compile to valid SPIR-V 1.5");
        assert!(compiled_nested.spirv.validation.selection_merge_count >= 2);
        let nested_targets = collect_spirv_merge_targets(&compiled_nested.spirv.words);
        let unique_nested: std::collections::BTreeSet<u32> =
            nested_targets.iter().map(|&(_, t)| t).collect();
        assert_eq!(unique_nested.len(), nested_targets.len());

        // 2. Multi-branch if / else-if / else cascade + early branch to function epilogue.
        let mut cascade = Rdna2Encoder::new();
        cascade.buffer_load_dword(1, 0, 0, 0);
        cascade.v_mov_b32(2, Rdna2Operand::InlineFloatBits(0x3F80_0000));
        cascade.s_cmp_eq_i32(Rdna2Operand::Sgpr(0), Rdna2Operand::InlineInt(0));
        let br_early_exit = cascade.s_cbranch_scc1(0);
        cascade.s_cmp_eq_i32(Rdna2Operand::Sgpr(0), Rdna2Operand::InlineInt(1));
        let br_elif1 = cascade.s_cbranch_scc0(0);
        cascade.v_add_f32(2, Rdna2Operand::Vgpr(2), 1);
        let jmp_end1 = cascade.s_branch(0);
        let elif1_off = cascade.current_word_offset();
        cascade.patch_sopp_branch(br_elif1, elif1_off);
        cascade.s_cmp_eq_i32(Rdna2Operand::Sgpr(0), Rdna2Operand::InlineInt(2));
        let br_elif2 = cascade.s_cbranch_scc0(0);
        cascade.v_mul_f32(2, Rdna2Operand::Vgpr(2), 1);
        let jmp_end2 = cascade.s_branch(0);
        let else_off = cascade.current_word_offset();
        cascade.patch_sopp_branch(br_elif2, else_off);
        cascade.v_sub_f32(2, Rdna2Operand::Vgpr(2), 1);
        let epilogue = cascade.current_word_offset();
        cascade.patch_sopp_branch(br_early_exit, epilogue);
        cascade.patch_sopp_branch(jmp_end1, epilogue);
        cascade.patch_sopp_branch(jmp_end2, epilogue);
        cascade.buffer_store_dword(2, 0, 4, 0);
        cascade.s_endpgm();

        let compiled_cascade = compile_rdna2_to_spirv(
            "cascade_epilogue_merge_cs",
            ShaderStage::Compute,
            [64, 1, 1],
            bindings(),
            &cascade.finish(),
            WaveTarget::Wave32,
            None,
        )
        .expect("if/else-if/else cascade + early epilogue branch must compile cleanly");
        assert!(compiled_cascade.spirv.validation.selection_merge_count >= 3);
        let cascade_targets = collect_spirv_merge_targets(&compiled_cascade.spirv.words);
        let unique_cascade: std::collections::BTreeSet<u32> =
            cascade_targets.iter().map(|&(_, t)| t).collect();
        assert_eq!(unique_cascade.len(), cascade_targets.len());
    }

    #[test]
    fn rdna2_while_loop_with_guard_and_early_break_has_unique_merge_targets() {
        let mut enc = Rdna2Encoder::new();
        enc.buffer_load_dword(1, 0, 0, 0);
        enc.v_mov_b32(2, Rdna2Operand::InlineFloatBits(0));
        enc.s_mov_b32(16, Rdna2Operand::InlineInt(0));
        // Outer guard skips directly to loop exit.
        enc.s_cmp_eq_i32(Rdna2Operand::Sgpr(0), Rdna2Operand::InlineInt(0));
        let br_guard = enc.s_cbranch_scc1(0);
        // While-loop header branching to exit when s16 >= 4.
        let loop_hdr = enc.current_word_offset();
        enc.s_cmp_lt_u32(Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(4));
        let br_loop_exit = enc.s_cbranch_scc0(0);
        // Early break inside loop body also targeting the same exit block.
        enc.v_cmp_gt_f32(Rdna2Operand::InlineFloatBits(0), 1);
        let br_early_break = enc.s_cbranch_vccz(0);
        enc.v_add_f32(2, Rdna2Operand::Vgpr(2), 1);
        enc.s_add_u32(16, Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(1));
        let back = enc.s_branch(0);
        enc.patch_sopp_branch(back, loop_hdr);
        let exit_off = enc.current_word_offset();
        enc.patch_sopp_branch(br_guard, exit_off);
        enc.patch_sopp_branch(br_loop_exit, exit_off);
        enc.patch_sopp_branch(br_early_break, exit_off);
        enc.buffer_store_dword(2, 0, 4, 0);
        enc.s_endpgm();

        let bindings = vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::StorageBufferF32 { readonly: true },
                name: "src".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 1,
                kind: BindingKind::StorageBufferF32 { readonly: false },
                name: "dst".to_owned(),
            },
        ];

        let compiled = compile_rdna2_to_spirv(
            "while_guard_break_cs",
            ShaderStage::Compute,
            [64, 1, 1],
            bindings,
            &enc.finish(),
            WaveTarget::Wave64,
            None,
        )
        .expect("while loop with guard + early break sharing exit must compile cleanly");
        assert!(compiled.spirv.validation.loop_merge_count >= 1);
        assert!(compiled.spirv.validation.selection_merge_count >= 2);
        let targets = collect_spirv_merge_targets(&compiled.spirv.words);
        let unique: std::collections::BTreeSet<u32> = targets.iter().map(|&(_, t)| t).collect();
        assert_eq!(unique.len(), targets.len());
    }

    #[test]
    fn rdna2_vs_empty_inputs_emits_vertex_index_and_scales_vertex_fetch_stride() {
        let mut enc = Rdna2Encoder::new();
        // Load vertex attributes from s[8:11] indexed by v0:
        // offset 0 (vec4 = 16 bytes) + offset 16 (vec2 = 8 bytes) -> stride = 24 bytes (6 dwords).
        enc.buffer_load_dwordx4(1, 0, 8, 0);
        enc.buffer_load_dwordx2(5, 0, 8, 16);
        enc.exp(12, 0xF, false, false, [1, 2, 3, 4]);
        enc.exp(32, 0x3, false, true, [5, 6, 0, 0]);
        enc.s_endpgm();
        let words = enc.finish();

        let bindings = vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::UniformBuffer { vec4_count: 16 },
                name: "alr2_s0_r0_b0".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 1,
                kind: BindingKind::StorageBufferF32 { readonly: true },
                name: "alr2_auto_b1".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 2,
                kind: BindingKind::StorageBufferF32 { readonly: true },
                name: "alr2_auto_b2".to_owned(),
            },
        ];

        let compiled = compile_rdna2_to_spirv(
            "vs_vertex_fetch_v0",
            ShaderStage::Vertex,
            [1, 1, 1],
            bindings,
            &words,
            WaveTarget::Wave32,
            None,
        )
        .expect("vertex-fetch VS must compile to valid SPIR-V 1.5");

        let all_ops: Vec<&IrOp> = compiled
            .ir_module
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter().map(|i| &i.op))
            .collect();
        assert!(
            all_ops.iter().any(|op| matches!(op, IrOp::VertexIndex)),
            "VS with empty stage_inputs must emit IrOp::VertexIndex for v0"
        );
        assert!(
            all_ops.iter().any(|op| matches!(op, IrOp::ConstU32(6))),
            "VS vertex fetch must infer 6-dword (24-byte) stride"
        );
        assert!(
            all_ops.iter().any(|op| matches!(op, IrOp::MulU32(_, _))),
            "VS vertex fetch must scale VertexIndex by inferred stride"
        );

        // Verify SPIR-V emits OpDecorate %id BuiltIn 42 (VertexIndex).
        let spv = &compiled.spirv.words;
        let mut idx = 5;
        let mut found_vertex_index_builtin = false;
        while idx < spv.len() {
            let word = spv[idx];
            let op = word & 0xFFFF;
            let len = (word >> 16) as usize;
            if op == 71 && len >= 4 && spv[idx + 2] == 11 && spv[idx + 3] == 42 {
                found_vertex_index_builtin = true;
            }
            idx += len.max(1);
        }
        assert!(
            found_vertex_index_builtin,
            "emitted SPIR-V must decorate an Input variable with BuiltIn VertexIndex (42)"
        );
        assert_eq!(compiled.spirv.validation.execution_model, EXEC_MODEL_VERTEX);
    }

    #[test]
    fn rdna2_smem_descriptor_table_indirection_resolves_root_bindings() {
        let mut enc = Rdna2Encoder::new();
        // Load CBV descriptor from root table s[8:9]+0x0 -> s[12:15], then S_BUFFER_LOAD s12+0x20.
        enc.s_load_dwordx4(12, 8, 0);
        enc.s_buffer_load_dwordx4(16, 12, 32);
        // Load SRV image descriptor from s[8:9]+0x20 -> s[20:27] and sampler from s[8:9]+0x0 -> s[28:31].
        enc.s_load_dwordx8(20, 8, 32);
        enc.s_load_dwordx4(28, 8, 0);
        enc.image_sample_lz(4, 0, 20, 28, 0xF);
        // Load UAV image descriptor from s[10:11]+0x40 -> s[40:47], then image_store.
        enc.s_load_dwordx8(40, 10, 64);
        enc.v_add_f32(4, Rdna2Operand::Sgpr(16), 4);
        enc.image_store(4, 0, 40, 0xF);
        enc.s_endpgm();

        let bindings = vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::UniformBuffer { vec4_count: 16 },
                name: "alr2_s0_r0_b0".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 32,
                kind: BindingKind::StorageBufferU32 { readonly: true },
                name: "alr2_s0_r0_b32".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 64,
                kind: BindingKind::StorageBufferU32 { readonly: false },
                name: "alr2_s0_r0_b64".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 96,
                kind: BindingKind::Sampler,
                name: "alr2_s0_r0_b96".to_owned(),
            },
        ];

        let compiled = compile_rdna2_to_spirv(
            "smem_table_indirection_cs",
            ShaderStage::Compute,
            [8, 8, 1],
            bindings,
            &enc.finish(),
            WaveTarget::Wave64,
            None,
        )
        .expect("SMEM descriptor-table indirection shader must compile cleanly");

        let b32 = compiled
            .ir_module
            .bindings
            .iter()
            .find(|b| b.binding == 32)
            .expect("SRV t0 binding 32");
        assert_eq!(b32.kind, BindingKind::SampledImage2d);

        let b64 = compiled
            .ir_module
            .bindings
            .iter()
            .find(|b| b.binding == 64)
            .expect("UAV u0 binding 64");
        assert_eq!(b64.kind, BindingKind::StorageImage2d);

        let all_ops: Vec<&IrOp> = compiled
            .ir_module
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter().map(|i| &i.op))
            .collect();
        assert!(all_ops.iter().any(|op| matches!(
            op,
            IrOp::SampleTexture2d {
                image_binding: 32,
                sampler_binding: 96,
                ..
            }
        )));
        assert!(all_ops.iter().any(|op| matches!(
            op,
            IrOp::StoreStorageImage2d {
                image_binding: 64,
                ..
            }
        )));
    }

    fn eval_vertex_ir_on_ssbo(
        module: &ShaderModule,
        vertex_index: u32,
        ssbo_words: &[u32],
    ) -> ([f32; 4], [f32; 4]) {
        use std::collections::BTreeMap;
        #[derive(Clone, Copy)]
        enum Val {
            F(f32),
            U(u32),
            B(bool),
            V4([f32; 4]),
        }
        let as_u = |v: Val| match v {
            Val::U(u) => u,
            Val::F(f) => f.to_bits(),
            _ => panic!("expected u32"),
        };
        let as_f = |v: Val| match v {
            Val::F(f) => f,
            Val::U(u) => f32::from_bits(u),
            _ => panic!("expected f32"),
        };
        let mut vals = BTreeMap::<ValueId, Val>::new();
        let mut pos_out = [0.0f32; 4];
        let mut param0_out = [0.0f32; 4];
        for blk in &module.blocks {
            for inst in &blk.ops {
                match &inst.op {
                    IrOp::StoreBuiltInPosition(v) => {
                        if let Val::V4(arr) = vals[v] {
                            pos_out = arr;
                        }
                    }
                    IrOp::StoreOutput { location: 0, value } => {
                        if let Val::V4(arr) = vals[value] {
                            param0_out = arr;
                        }
                    }
                    op => {
                        let Some(res_id) = inst.result else {
                            continue;
                        };
                        let val = match op {
                            IrOp::VertexIndex => Val::U(vertex_index),
                            IrOp::ConstU32(c) => Val::U(*c),
                            IrOp::ConstF32(c) => Val::F(*c),
                            IrOp::AddU32(a, b) => Val::U(as_u(vals[a]).wrapping_add(as_u(vals[b]))),
                            IrOp::SubU32(a, b) => Val::U(as_u(vals[a]).wrapping_sub(as_u(vals[b]))),
                            IrOp::MulU32(a, b) => Val::U(as_u(vals[a]).wrapping_mul(as_u(vals[b]))),
                            IrOp::AndU32(a, b) => Val::U(as_u(vals[a]) & as_u(vals[b])),
                            IrOp::OrU32(a, b) => Val::U(as_u(vals[a]) | as_u(vals[b])),
                            IrOp::ShlU32(a, b) => Val::U(as_u(vals[a]) << (as_u(vals[b]) & 31)),
                            IrOp::ShrU32(a, b) => Val::U(as_u(vals[a]) >> (as_u(vals[b]) & 31)),
                            IrOp::CmpEqU32(a, b) => Val::B(as_u(vals[a]) == as_u(vals[b])),
                            IrOp::Select {
                                cond,
                                if_true,
                                if_false,
                            } => {
                                let c = match vals[cond] {
                                    Val::B(b) => b,
                                    _ => panic!("expected bool"),
                                };
                                if c {
                                    vals[if_true]
                                } else {
                                    vals[if_false]
                                }
                            }
                            IrOp::LoadStorageF32 { index, .. } => {
                                let idx = as_u(vals[index]) as usize;
                                Val::F(f32::from_bits(ssbo_words[idx]))
                            }
                            IrOp::LoadStorageU32 { index, .. } => {
                                let idx = as_u(vals[index]) as usize;
                                Val::U(ssbo_words[idx])
                            }
                            IrOp::BitcastF32ToU32(a) => Val::U(as_f(vals[a]).to_bits()),
                            IrOp::BitcastU32ToF32(a) => Val::F(f32::from_bits(as_u(vals[a]))),
                            IrOp::CvtU32ToF32(a) => Val::F(as_u(vals[a]) as f32),
                            IrOp::MulF32(a, b) => Val::F(as_f(vals[a]) * as_f(vals[b])),
                            IrOp::MakeVec4F32(x, y, z, w) => Val::V4([
                                as_f(vals[x]),
                                as_f(vals[y]),
                                as_f(vals[z]),
                                as_f(vals[w]),
                            ]),
                            _ => continue,
                        };
                        vals.insert(res_id, val);
                    }
                }
            }
        }
        (pos_out, param0_out)
    }

    #[test]
    fn rdna2_mtbuf_packed_unorm_byte_size_and_subdword_unpacking() {
        assert_eq!(mtbuf_format_byte_size(0x01, 4), 1); // 8_UNORM
        assert_eq!(mtbuf_format_byte_size(0x0E, 4), 2); // 8_8_UNORM
        assert_eq!(mtbuf_format_byte_size(0x38, 4), 4); // 8_8_8_8_UNORM
        assert_eq!(mtbuf_format_byte_size(0x2B, 4), 4); // 11_11_10_FLOAT
        assert_eq!(mtbuf_format_byte_size(0x2C, 4), 4); // 10_10_10_2_UNORM
        assert_eq!(mtbuf_format_byte_size(0x40, 2), 8); // 32_32_FLOAT
        assert_eq!(mtbuf_format_byte_size(0x41, 4), 8); // 16_16_16_16_UNORM
        assert_eq!(mtbuf_format_byte_size(0x4A, 3), 12); // 32_32_32_FLOAT
        assert_eq!(mtbuf_format_byte_size(0x4D, 4), 16); // 32_32_32_32_FLOAT

        // Vertex shader fetching:
        // - +0x0: 4B 8_8_8_8_UNORM (fmt=0x38) -> v[4:7]
        // - +0x6: 2B 8_8_UNORM     (fmt=0x0e) -> v[8:9]
        // - +0x7: 1B 8_UNORM       (fmt=0x01) -> v[10]
        // Max end = 8 bytes (NOT 16+ bytes!).
        let mut enc = Rdna2Encoder::new();
        enc.mtbuf(0x3, 0x38, 4, 0, 0, 128, 0, false, true);
        enc.mtbuf(0x1, 0x0E, 8, 0, 0, 128, 6, false, true);
        enc.mtbuf(0x0, 0x01, 10, 0, 0, 128, 7, false, true);
        enc.exp(12, 0xF, false, false, [4, 5, 6, 7]);
        enc.exp(32, 0xF, false, true, [8, 9, 10, 4]);
        enc.s_endpgm();
        let words = enc.finish();
        let decoded = Rdna2Decoder::decode(&words).expect("decode");
        assert_eq!(infer_vs_vertex_fetch_stride_bytes(&decoded), 8);

        let bindings = vec![BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "vb0".to_owned(),
        }];
        let compiled = compile_rdna2_to_spirv(
            "mtbuf_packed_unorm_vs",
            ShaderStage::Vertex,
            [1, 1, 1],
            bindings,
            &words,
            WaveTarget::Wave32,
            None,
        )
        .expect("MTBUF packed-UNORM shader must compile to valid SPIR-V 1.5");

        // Vertex 0: dword0 = 0xFFFF_FFFF (RGBA = [1,1,1,1]), dword1 = 0xFF80_0000 (byte6=0x80, byte7=0xFF)
        let vb_words = [0xFFFF_FFFFu32, 0xFF80_0000u32];
        let (rgba, sub) = eval_vertex_ir_on_ssbo(&compiled.ir_module, 0, &vb_words);
        for c in rgba {
            assert!(!c.is_nan(), "UNORM unpack must never produce NaN");
            assert!((c - 1.0).abs() < 1e-6, "0xFF must unpack to 1.0, got {c}");
        }
        assert!(
            (sub[0] - (128.0 / 255.0)).abs() < 1e-6,
            "+0x6 low byte must unpack to 128/255, got {}",
            sub[0]
        );
        assert!(
            (sub[1] - 1.0).abs() < 1e-6,
            "+0x6 high byte must unpack to 1.0, got {}",
            sub[1]
        );
        assert!(
            (sub[2] - 1.0).abs() < 1e-6,
            "+0x7 byte must unpack to 1.0, got {}",
            sub[2]
        );
    }

    #[test]
    fn rdna2_vs_runtime_vb0_stride_override_fetches_exact_24b_fullscreen_triangle() {
        // VS reads only pos (+0x0, 12B) and color (+0xc, 4B 8_8_8_8_UNORM), skipping a trailing
        // 8-byte UV in a 24-byte-stride VB.
        let mut enc = Rdna2Encoder::new();
        enc.buffer_load_dwordx3(1, 0, 0, 0);
        enc.mtbuf(0x3, 0x38, 4, 0, 0, 128, 12, false, true);
        enc.v_mov_b32(8, Rdna2Operand::InlineFloatBits(0x3F80_0000));
        enc.exp(12, 0xF, false, false, [1, 2, 3, 8]);
        enc.exp(32, 0xF, false, true, [4, 5, 6, 7]);
        enc.s_endpgm();
        let words = enc.finish();
        let decoded = Rdna2Decoder::decode(&words).expect("decode");
        // From ISA alone, max_end = 12 + 4 = 16 bytes (NOT 28 bytes!).
        assert_eq!(infer_vs_vertex_fetch_stride_bytes(&decoded), 16);

        let bindings = vec![BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "vb0".to_owned(),
        }];
        // Override with live draw-time active_vb_views[0].stride = 24 bytes (6 dwords).
        let compiled = compile_rdna2_to_spirv_with_vs_stride(
            "fullscreen_tri_24b_vs",
            ShaderStage::Vertex,
            [1, 1, 1],
            bindings,
            Some(24),
            &words,
            WaveTarget::Wave32,
            None,
        )
        .expect("24-byte-stride VS must compile to valid SPIR-V 1.5");

        let vb_words = [
            // v0: [-1.0,  1.0, 0.0], 0xffffffff, uv=[0.0, 0.0]
            (-1.0f32).to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0xFFFF_FFFFu32,
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            // v1: [-1.0, -1.0, 0.0], 0xffffffff, uv=[0.0, 1.0]
            (-1.0f32).to_bits(),
            (-1.0f32).to_bits(),
            0.0f32.to_bits(),
            0xFFFF_FFFFu32,
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            // v2: [ 1.0, -1.0, 0.0], 0xffffffff, uv=[1.0, 1.0]
            1.0f32.to_bits(),
            (-1.0f32).to_bits(),
            0.0f32.to_bits(),
            0xFFFF_FFFFu32,
            1.0f32.to_bits(),
            1.0f32.to_bits(),
        ];

        let expected_pos = [
            [-1.0f32, 1.0, 0.0, 1.0],
            [-1.0, -1.0, 0.0, 1.0],
            [1.0, -1.0, 0.0, 1.0],
        ];
        for (vi, exp) in expected_pos.iter().enumerate() {
            let (pos, col) = eval_vertex_ir_on_ssbo(&compiled.ir_module, vi as u32, &vb_words);
            assert_eq!(pos, *exp, "vertex {vi} position mismatch");
            for c in col {
                assert!(!c.is_nan(), "vertex {vi} color must not be NaN");
                assert!(
                    (c - 1.0).abs() < 1e-6,
                    "vertex {vi} color must be 1.0, got {c}"
                );
            }
        }
    }

    #[test]
    fn rdna2_vs_vertex_fetch_uses_dedicated_alr2_vs_vb0_without_colliding_with_binding_0() {
        // VS loads BOTH a 4x4 transform matrix via S_BUFFER_LOAD_DWORDX16 (desc_idx=0 -> binding 0)
        // AND vertex attributes via MUBUF + MTBUF indexed by v0 (VertexIndex).
        let mut enc = Rdna2Encoder::new();
        // Load descriptor for 4x4 matrix from table base s[4:5] + 0x0 -> s[8:11]
        enc.s_load_dwordx4(8, 4, 0);
        // Load 4x4 matrix (16 dwords) into s[16:31]
        enc.s_buffer_load_dwordx16(16, 8, 0);
        // Load descriptor for VB from table base s[6:7] + 0x0 -> s[12:15]
        enc.s_load_dwordx4(12, 6, 0);
        // Fetch position (3 floats) via MUBUF indexed by v0
        enc.buffer_load_dwordx3(1, 0, 12, 0);
        // Fetch packed RGBA8_UNORM color via MTBUF indexed by v0 (idxen=true)
        enc.mtbuf(0x3, 0x38, 4, 0, 12, 128, 12, false, true);
        // Multiply pos.x by matrix[0][0] (s16) so the uniform load is live
        enc.v_mul_f32(1, Rdna2Operand::Sgpr(16), 1);
        enc.v_mov_b32(8, Rdna2Operand::InlineFloatBits(0x3F80_0000));
        enc.exp(12, 0xF, false, false, [1, 2, 3, 8]);
        enc.exp(32, 0xF, false, true, [4, 5, 6, 7]);
        enc.s_endpgm();
        let words = enc.finish();

        // Root-signature bindings: binding 0 is SRV StorageBuffer, binding 1 is CBV UniformBuffer.
        let bindings = vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::StorageBufferF32 { readonly: true },
                name: "alr2_s0_r0_b0".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 1,
                kind: BindingKind::UniformBuffer { vec4_count: 16 },
                name: "alr2_s0_r0_b1".to_owned(),
            },
        ];

        let compiled = compile_rdna2_to_spirv(
            "vs_matrix_and_vb0_no_collision",
            ShaderStage::Vertex,
            [1, 1, 1],
            bindings,
            &words,
            WaveTarget::Wave32,
            None,
        )
        .expect("VS with both matrix S_BUFFER_LOAD_DWORDX16 and VB0 fetch must compile");

        let vb0_desc = compiled
            .ir_module
            .bindings
            .iter()
            .find(|b| b.name == "alr2_vs_vb0")
            .expect("VS vertex fetch must emit dedicated alr2_vs_vb0 binding");
        assert_ne!(
            vb0_desc.binding, 0,
            "alr2_vs_vb0 must never collide with root-signature binding 0"
        );
        assert_eq!(vb0_desc.binding, 2);
        assert!(matches!(
            vb0_desc.kind,
            BindingKind::StorageBufferF32 { readonly: true }
        ));

        let mut uniform_bindings = Vec::new();
        let mut storage_bindings = Vec::new();
        for blk in &compiled.ir_module.blocks {
            for inst in &blk.ops {
                match inst.op {
                    IrOp::UniformLoadVec4 { binding, .. }
                    | IrOp::UniformLoadScalar { binding, .. } => uniform_bindings.push(binding),
                    IrOp::LoadStorageF32 { binding, .. } | IrOp::LoadStorageU32 { binding, .. } => {
                        storage_bindings.push(binding)
                    }
                    _ => {}
                }
            }
        }
        assert!(
            !uniform_bindings.is_empty() && uniform_bindings.iter().all(|&b| b == 0),
            "S_BUFFER_LOAD_DWORDX16 must read from binding 0, got {uniform_bindings:?}"
        );
        assert!(
            !storage_bindings.is_empty()
                && storage_bindings.iter().all(|&b| b == vb0_desc.binding),
            "MUBUF/MTBUF vertex fetches must read from dedicated alr2_vs_vb0 ({}), got {storage_bindings:?}",
            vb0_desc.binding
        );
    }

    #[test]
    fn rdna2_vs_vertex_index_propagates_across_v_add_nc_u32_both_orders() {
        // Test BOTH operand orders for BaseVertex addition before vertex fetches:
        // - VOP2 `V_ADD_NC_U32 v0, s2, v0` (src0=s2, src1=v0)
        // - VOP3 `V_ADD_NC_U32 v0, v0, s2` (src0=v0, src1=s2)
        for v0_first in [false, true] {
            let mut enc = Rdna2Encoder::new();
            // Load 4x4 matrix descriptor + 16 dwords from binding 0
            enc.s_load_dwordx4(8, 4, 0);
            enc.s_buffer_load_dwordx16(16, 8, 0);
            // Add uninitialized BaseVertex SGPR s2 to VertexIndex v0
            let mut words = enc.finish();
            if v0_first {
                // VOP3 V_ADD_NC_U32 (opcode 0x125): vdst=v0, src0=v0 (256), src1=s2 (2)
                words.push((0b110101u32 << 26) | (0x125u32 << 16));
                words.push((2u32 << 9) | 256u32);
            } else {
                // VOP2 V_ADD_NC_U32 (opcode 0x25): vdst=v0, src0=s2 (2), vsrc1=v0 (0)
                let mut add_enc = Rdna2Encoder::new();
                add_enc.v_add_nc_u32(0, Rdna2Operand::Sgpr(2), 0);
                words.extend_from_slice(&add_enc.finish());
            }
            let mut tail = Rdna2Encoder::new();
            tail.s_load_dwordx4(12, 6, 0);
            // Fetch position (3 floats, offset 0) via MUBUF indexed by derived v0
            tail.buffer_load_dwordx3(1, 0, 12, 0);
            // Fetch packed RGBA8_UNORM color (4 bytes, offset 12 -> 16B stride) via MTBUF indexed by derived v0
            tail.mtbuf(0x3, 0x38, 4, 0, 12, 128, 12, false, true);
            tail.v_mul_f32(1, Rdna2Operand::Sgpr(16), 1);
            tail.v_mov_b32(8, Rdna2Operand::InlineFloatBits(0x3F80_0000));
            tail.exp(12, 0xF, false, false, [1, 2, 3, 8]);
            tail.exp(32, 0xF, false, true, [4, 5, 6, 7]);
            tail.s_endpgm();
            words.extend_from_slice(&tail.finish());

            let bindings = vec![
                BindingDesc {
                    set: 0,
                    binding: 0,
                    kind: BindingKind::StorageBufferF32 { readonly: true },
                    name: "alr2_s0_r0_b0".to_owned(),
                },
                BindingDesc {
                    set: 0,
                    binding: 1,
                    kind: BindingKind::UniformBuffer { vec4_count: 16 },
                    name: "alr2_s0_r0_b1".to_owned(),
                },
            ];

            let compiled = compile_rdna2_to_spirv(
                if v0_first {
                    "vs_vadd_v0_s2_vb0"
                } else {
                    "vs_vadd_s2_v0_vb0"
                },
                ShaderStage::Vertex,
                [1, 1, 1],
                bindings,
                &words,
                WaveTarget::Wave32,
                None,
            )
            .expect(
                "VS with V_ADD_NC_U32(s2, v0) + MUBUF/MTBUF + S_BUFFER_LOAD_DWORDX16 must compile",
            );

            let vb0_desc = compiled
                .ir_module
                .bindings
                .iter()
                .find(|b| b.name == "alr2_vs_vb0")
                .expect(
                    "VS vertex fetch after V_ADD_NC_U32 must emit dedicated alr2_vs_vb0 binding",
                );
            assert_ne!(
                vb0_desc.binding, 0,
                "alr2_vs_vb0 must be distinct from binding 0"
            );

            // Verify VertexIndex -> AddU32 -> MulU32(stride_dwords=4) feeds alr2_vs_vb0 loads,
            // and S_BUFFER_LOAD_DWORDX16 reads from binding 0.
            let mut vertex_index_id = None;
            let mut derived_vidx_id = None;
            let mut stride_mul_ids = Vec::new();
            let mut uniform_bindings = Vec::new();
            let mut storage_bindings = Vec::new();
            let mut const_u32s = std::collections::HashMap::new();
            for blk in &compiled.ir_module.blocks {
                for inst in &blk.ops {
                    match inst.op {
                        IrOp::VertexIndex => vertex_index_id = inst.result,
                        IrOp::ConstU32(c) => {
                            if let Some(res) = inst.result {
                                const_u32s.insert(res, c);
                            }
                        }
                        IrOp::AddU32(a, b) => {
                            if Some(a) == vertex_index_id || Some(b) == vertex_index_id {
                                // Uninitialized s2 must resolve to ConstU32(0).
                                let other = if Some(a) == vertex_index_id { b } else { a };
                                assert_eq!(
                                    const_u32s.get(&other).copied(),
                                    Some(0),
                                    "uninitialized BaseVertex SGPR s2 must default to 0"
                                );
                                derived_vidx_id = inst.result;
                            }
                        }
                        IrOp::MulU32(a, b) => {
                            if Some(a) == derived_vidx_id && const_u32s.get(&b).copied() == Some(4)
                            {
                                if let Some(res) = inst.result {
                                    stride_mul_ids.push(res);
                                }
                            }
                        }
                        IrOp::UniformLoadVec4 { binding, .. }
                        | IrOp::UniformLoadScalar { binding, .. } => uniform_bindings.push(binding),
                        IrOp::LoadStorageF32 { binding, .. }
                        | IrOp::LoadStorageU32 { binding, .. } => storage_bindings.push(binding),
                        _ => {}
                    }
                }
            }
            assert!(
                vertex_index_id.is_some() && derived_vidx_id.is_some(),
                "VertexIndex and derived AddU32 must exist in IR (v0_first={v0_first})"
            );
            assert!(
                !stride_mul_ids.is_empty(),
                "derived VertexIndex must be multiplied by 16B stride (4 dwords) for alr2_vs_vb0 (v0_first={v0_first})"
            );
            assert!(
                !uniform_bindings.is_empty() && uniform_bindings.iter().all(|&b| b == 0),
                "S_BUFFER_LOAD_DWORDX16 must read from binding 0, got {uniform_bindings:?}"
            );
            assert!(
                !storage_bindings.is_empty()
                    && storage_bindings.iter().all(|&b| b == vb0_desc.binding),
                "MUBUF/MTBUF vertex fetches must read from alr2_vs_vb0 ({}), got {storage_bindings:?}",
                vb0_desc.binding
            );

            // Confirm SpvBuiltInVertexIndex (BuiltIn=42) is emitted in SPIR-V OpDecorate (opcode 71).
            let has_spv_vertex_index = compiled.spirv.words[5..]
                .windows(4)
                .any(|w| (w[0] & 0xFFFF) == 71 && w[2] == 11 && w[3] == 42);
            assert!(
                has_spv_vertex_index,
                "SPIR-V must decorate a BuiltIn VertexIndex (42) variable (v0_first={v0_first})"
            );
        }
    }
}
