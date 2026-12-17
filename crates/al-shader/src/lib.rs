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
pub mod tessellation;

pub use async_pool::{
    build_m6_shader_pool_corpus, AsyncShaderCompilerPool, AsyncShaderPoolStats, CompilePriority,
    ShaderCompileRequest, ShaderSubmitOutcome,
};
pub use cache::{
    compress_lz_bytes, crc32_ieee, decompress_lz_bytes, CachedShaderArtifact, LocalShaderCache,
    ShaderCacheBytesKeyInput, ShaderCacheKeyInput, ShaderCacheStats, ALSC_CODEC_LZ, ALSC_CODEC_RAW,
    DEFAULT_COMPILER_VERSION, SHADER_CACHE_MAGIC, SHADER_CACHE_VERSION,
};
pub use dxbc::{
    build_dxbc_container, build_m8_3d_pixel_dxbc, build_m8_3d_vertex_dxbc,
    build_m8_compute_mad_dxbc, compile_dxbc_to_spirv, encode_dxbc_rdef_chunk,
    encode_dxbc_signature_chunk, lower_dxbc_to_spirv, parse_dxbc_container,
    parse_dxil_rdat_subobjects, parse_rdat_subobjects_payload, parse_sm5_program,
    CompiledDxbcShader, DxbcBindingKind, DxbcChunk, DxbcConstantBufferDesc, DxbcContainer,
    DxbcProgramStage, DxbcResourceBindingDesc, DxbcSignatureElement, DxbcSpirvBinding,
    DxilHeaderInfo, DxilRdatSubobject, DxilRdatSubobjectKind, Sm5Instruction, Sm5Opcode,
    Sm5Operand, Sm5Program, Sm5RegType, DXBC_MAGIC, DXIL_LLVM_BITCODE_MAGIC, DXIL_PROGRAM_MAGIC,
};
pub use dxil::{
    build_m10_dxil_raytracing_lib_dxbc, build_m8_dxil_compute_dxbc, build_m8_dxil_pixel_dxbc,
    build_m8_dxil_vertex_dxbc, compile_dxil_library_entry_to_spirv, compile_dxil_to_spirv,
    extract_dxil_spirv_bindings_and_wg, inspect_dxil_library_entries,
    lower_dxil_container_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter, DxilLibraryEntryDesc,
    LoweredDxilShader,
};
pub use hlsl::{compile_hlsl_to_dxbc, HlslCompileError, HlslCompileOptions, HlslDefine};
pub use sm5_spirv::{
    extract_dxbc_spirv_bindings, extract_dxbc_workgroup_size, spirv_binding_for_cbv,
    spirv_binding_for_sampler, spirv_binding_for_srv, spirv_binding_for_uav,
    spirv_binding_for_uav_counter, SPIRV_BINDING_BINDLESS_BUF_ARRAY,
    SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY, SPIRV_BINDING_BINDLESS_TEX_ARRAY,
};

pub use ir::{
    lift_rdna2_to_ir, lift_rdna2_to_ir_with_inputs, BindingDesc, BindingKind, BlockId, IrBlock,
    IrInst, IrOp, IrTerminator, IrType, PassTelemetry, ShaderModule, ShaderStage, StageInputAttr,
    StageTag, ValueId,
};
pub use passes::{
    demerge_stages, lower_bvh_to_ray_query, lower_wave64_to_wave32, simulate_wave_semantics,
    structurize_cfg, RayQueryLoweringReport, WaveLoweringReport, WaveTarget,
};
pub use rdna2::{
    BvhIntersectRayDesc, ImageSampleDesc, MemOp, Rdna2Decoder, Rdna2Encoder, Rdna2Format,
    Rdna2InsnKind, Rdna2Instruction, Rdna2Operand, ScalarAluOp, ScalarCmpOp, ScalarCtrlOp,
    VectorAluOp, VectorCmpOp,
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
    compile_rdna2_to_spirv, compile_rdna2_to_spirv_with_inputs, emit_spirv,
    m4_ubo_compute_bindings, pkrtz_words_match, reference_4k_rtoff_rgba8, reference_4k_rton_rgba8,
    reference_compute_alu_f32, reference_compute_loop_f32, reference_expanded_tex_branch_rgba8,
    reference_f32_to_f16_rtz, reference_m6_visibility_med3, reference_m6_wave_ballot,
    reference_m7_bitfield_frexp_ldexp, reference_m7_depth_gather, reference_pkrtz_f16x2,
    reference_rayquery_triangle_rgba8, reference_ubo_compute_f32, reference_valu_f32,
    shift_spirv_bindings, transform_spirv_bindings, validate_spirv, CompiledRdna2Shader,
    M6WaveBallotReference, M7BitfieldFrexpLdexpReference, M7DepthGatherReference,
    SpirvCompileResult, SpirvValidationReport, EXEC_MODEL_ANY_HIT_KHR, EXEC_MODEL_CALLABLE_KHR,
    EXEC_MODEL_CLOSEST_HIT_KHR, EXEC_MODEL_FRAGMENT, EXEC_MODEL_GL_COMPUTE,
    EXEC_MODEL_INTERSECTION_KHR, EXEC_MODEL_MISS_KHR, EXEC_MODEL_RAY_GENERATION_KHR,
    EXEC_MODEL_VERTEX, M4_4K_RT_TRIANGLE_VERTICES, M4_LOOP_ITERATIONS, M4_TRIANGLE_VERTICES,
    M6_WAVE_BALLOT_THRESHOLD, SPIRV_MAGIC, SPIRV_VERSION_1_5,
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
}
