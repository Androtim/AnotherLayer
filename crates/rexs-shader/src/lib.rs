//! Clean-room AMD RDNA2 (GFX10.3) -> SSA IR -> SPIR-V 1.5 shader compiler (`rexs-shader`).
//!
//! Implements:
//! - RDNA2 machine-word instruction decoder & test encoder (`rdna2`)
//! - Typed SSA IR & RDNA2-to-IR lifter (`ir`)
//! - Stage de-merger, pre-CFG Wave64->Wave32/WWM lowering, inline RayQuery lowering, and CFG structurization (`passes`)
//! - Spec-compliant SPIR-V 1.5 binary emitter & structural validator (`spirv`)

pub mod ir;
pub mod passes;
pub mod rdna2;
pub mod spirv;

pub use ir::{
    lift_rdna2_to_ir, BindingDesc, BindingKind, BlockId, IrBlock, IrInst, IrOp, IrTerminator,
    IrType, PassTelemetry, ShaderModule, ShaderStage, StageTag, ValueId,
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
    build_expanded_test_texture_rgba8, build_rdna2_4k_rtoff_program, build_rdna2_4k_rton_program,
    build_rdna2_compute_alu_program, build_rdna2_expanded_tex_branch_program,
    build_rdna2_rayquery_program, compile_m4_4k_rtoff_shader, compile_m4_4k_rton_shader,
    compile_m4_compute_alu_shader, compile_m4_expanded_tex_branch_shader,
    compile_m4_rayquery_shader, compile_rdna2_to_spirv, emit_spirv, reference_4k_rtoff_rgba8,
    reference_4k_rton_rgba8, reference_compute_alu_f32, reference_expanded_tex_branch_rgba8,
    reference_rayquery_triangle_rgba8, validate_spirv, CompiledRdna2Shader, SpirvCompileResult,
    SpirvValidationReport, M4_4K_RT_TRIANGLE_VERTICES, M4_TRIANGLE_VERTICES, SPIRV_MAGIC,
    SPIRV_VERSION_1_5,
};

#[cfg(test)]
mod tests {
    use super::*;
    use rexs_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};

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
            "ReXS",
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
}
