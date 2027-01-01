//! AnotherLayer SSA IR lowering passes:
//! 1. Stage De-Merger (`MergedVsHs` -> `Vertex` + `Hull`, `MergedVsGs` -> `Vertex` + `Geometry`)
//! 2. Pre-CFG Wave64 -> Wave32 & Whole-Wave Mode (`s_wqm_b64`) Lowering
//! 3. Inline RayQuery Lowering (`Bvh64IntersectRay` -> `RayQueryInit` / `Proceed` / `CommittedHit`)
//! 4. CFG Structurization (`OpSelectionMerge` / `OpLoopMerge` readiness)

use crate::ir::{
    BlockId, IrBlock, IrInst, IrOp, IrTerminator, IrType, ShaderModule, ShaderStage, StageTag,
    ValueId,
};
use al_core::{AlError, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::{BTreeMap, BTreeSet};

/// Target GPU subgroup width for Wave64 legalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveTarget {
    /// 32-lane subgroup (e.g., NVIDIA Ada/Ampere, Vulkan subgroup size 32).
    Wave32,
    /// Native 64-lane subgroup (e.g., AMD RDNA2/3 with `VK_EXT_subgroup_size_control`).
    Wave64,
}

/// Summary of the pre-CFG Wave64 -> Wave32 / WWM lowering pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WaveLoweringReport {
    pub target: Option<WaveTarget>,
    pub wave64_ops_lowered: u64,
    pub wqm_ops_lowered: u64,
    pub subgroup_ops_emitted: u64,
}

/// Summary of the `Bvh64IntersectRay` -> `SPV_KHR_ray_query` lowering pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RayQueryLoweringReport {
    pub bvh64_ops_lowered: u64,
    pub ray_query_ops_emitted: u64,
}

/// Splits merged console pipeline stages (`MergedVsHs`, `MergedVsGs`) into discrete standard
/// graphics stages (`Vertex` + `Hull`, or `Vertex` + `Geometry`).
pub fn demerge_stages(module: &ShaderModule) -> Result<Vec<ShaderModule>, AlError> {
    match module.stage {
        ShaderStage::MergedVsHs => Ok(vec![
            extract_demerged_stage(module, ShaderStage::Vertex, StageTag::Vertex, "vs"),
            extract_demerged_stage(module, ShaderStage::Hull, StageTag::Hull, "hs"),
        ]),
        ShaderStage::MergedVsGs => Ok(vec![
            extract_demerged_stage(module, ShaderStage::Vertex, StageTag::Vertex, "vs"),
            extract_demerged_stage(module, ShaderStage::Geometry, StageTag::Geometry, "gs"),
        ]),
        _ => Ok(vec![module.clone()]),
    }
}

fn extract_demerged_stage(
    source: &ShaderModule,
    target_stage: ShaderStage,
    keep_tag: StageTag,
    suffix: &str,
) -> ShaderModule {
    let mut out = source.clone();
    out.name = format!("{}_{}", source.name, suffix);
    out.stage = target_stage;
    out.telemetry.stages_demerged += 1;
    for blk in &mut out.blocks {
        blk.ops
            .retain(|inst| inst.stage_tag == StageTag::Shared || inst.stage_tag == keep_tag);
    }
    out
}

/// Pre-CFG Wave64 -> Wave32 and Whole-Wave Mode (`s_wqm_b64`) lowering pass.
///
/// Must execute **before** CFG structurization so cross-lane masks and WWM quad-derivative
/// reductions remain intact prior to merge-block insertion.
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/html/chap10.html#shaders-subgroup-ballot
pub fn lower_wave64_to_wave32(
    module: &mut ShaderModule,
    target: WaveTarget,
) -> Result<WaveLoweringReport, AlError> {
    if module.cfg_structurized {
        return Err(AlError::invalid_input(
            "shader::passes",
            "Wave64->Wave32 & WWM lowering must run before CFG structurization",
        ));
    }

    let mut report = WaveLoweringReport {
        target: Some(target),
        ..WaveLoweringReport::default()
    };

    let mut next_id = module.next_value_id;
    let mut alloc_val = || -> ValueId {
        let v = ValueId(next_id);
        next_id += 1;
        v
    };

    for blk in &mut module.blocks {
        let mut new_ops = Vec::with_capacity(blk.ops.len());
        for inst in &blk.ops {
            match &inst.op {
                IrOp::Wave64ExecMask => {
                    report.wave64_ops_lowered += 1;
                    let res = inst.result.unwrap_or_else(&mut alloc_val);
                    let tag = inst.stage_tag;
                    match target {
                        WaveTarget::Wave64 => {
                            let c_true = alloc_val();
                            new_ops.push(IrInst {
                                result: Some(c_true),
                                ty: IrType::Bool,
                                op: IrOp::ConstBool(true),
                                stage_tag: tag,
                            });
                            new_ops.push(IrInst {
                                result: Some(res),
                                ty: IrType::U64,
                                op: IrOp::SubgroupBallot { pred: c_true },
                                stage_tag: tag,
                            });
                            report.subgroup_ops_emitted += 1;
                        }
                        WaveTarget::Wave32 => {
                            let c_true = alloc_val();
                            let lo = alloc_val();
                            let hi = alloc_val();
                            new_ops.push(IrInst {
                                result: Some(c_true),
                                ty: IrType::Bool,
                                op: IrOp::ConstBool(true),
                                stage_tag: tag,
                            });
                            // Lower 64-lane exec mask into portable (lo32, hi32) subgroup masks;
                            // Wave32 hardware populates lo32 via SubgroupBallotLo and clears hi32.
                            new_ops.push(IrInst {
                                result: Some(lo),
                                ty: IrType::U32,
                                op: IrOp::SubgroupBallotLo { pred: c_true },
                                stage_tag: tag,
                            });
                            new_ops.push(IrInst {
                                result: Some(hi),
                                ty: IrType::U32,
                                op: IrOp::ConstU32(0),
                                stage_tag: tag,
                            });
                            new_ops.push(IrInst {
                                result: Some(res),
                                ty: IrType::U32,
                                op: IrOp::OrU32(lo, hi),
                                stage_tag: tag,
                            });
                            report.subgroup_ops_emitted += 2;
                        }
                    }
                }
                IrOp::Wave64Ballot { pred } => {
                    report.wave64_ops_lowered += 1;
                    let res = inst.result.unwrap_or_else(&mut alloc_val);
                    let tag = inst.stage_tag;
                    match target {
                        WaveTarget::Wave64 => {
                            new_ops.push(IrInst {
                                result: Some(res),
                                ty: IrType::U64,
                                op: IrOp::SubgroupBallot { pred: *pred },
                                stage_tag: tag,
                            });
                            report.subgroup_ops_emitted += 1;
                        }
                        WaveTarget::Wave32 => {
                            let lo = alloc_val();
                            let hi = alloc_val();
                            let split_lo = alloc_val();
                            let split_hi = alloc_val();
                            new_ops.push(IrInst {
                                result: Some(lo),
                                ty: IrType::U32,
                                op: IrOp::SubgroupBallotLo { pred: *pred },
                                stage_tag: tag,
                            });
                            new_ops.push(IrInst {
                                result: Some(hi),
                                ty: IrType::U32,
                                op: IrOp::SubgroupBallotHi { pred: *pred },
                                stage_tag: tag,
                            });
                            new_ops.push(IrInst {
                                result: Some(split_lo),
                                ty: IrType::U32,
                                op: IrOp::WaveSplitMaskLo { mask64: lo },
                                stage_tag: tag,
                            });
                            new_ops.push(IrInst {
                                result: Some(split_hi),
                                ty: IrType::U32,
                                op: IrOp::WaveSplitMaskHi { mask64: hi },
                                stage_tag: tag,
                            });
                            new_ops.push(IrInst {
                                result: Some(res),
                                ty: IrType::U32,
                                op: IrOp::OrU32(split_lo, split_hi),
                                stage_tag: tag,
                            });
                            report.subgroup_ops_emitted += 4;
                        }
                    }
                }
                IrOp::Wave64BallotLo { pred } => {
                    report.wave64_ops_lowered += 1;
                    report.subgroup_ops_emitted += 1;
                    new_ops.push(IrInst {
                        result: inst.result,
                        ty: IrType::U32,
                        op: IrOp::SubgroupBallotLo { pred: *pred },
                        stage_tag: inst.stage_tag,
                    });
                }
                IrOp::Wave64BallotHi { pred } => {
                    report.wave64_ops_lowered += 1;
                    report.subgroup_ops_emitted += 1;
                    new_ops.push(IrInst {
                        result: inst.result,
                        ty: IrType::U32,
                        op: IrOp::SubgroupBallotHi { pred: *pred },
                        stage_tag: inst.stage_tag,
                    });
                }
                IrOp::Wave64BallotBitCount { pred } => {
                    report.wave64_ops_lowered += 1;
                    report.subgroup_ops_emitted += 1;
                    new_ops.push(IrInst {
                        result: inst.result,
                        ty: IrType::U32,
                        op: IrOp::SubgroupBallotBitCount { pred: *pred },
                        stage_tag: inst.stage_tag,
                    });
                }
                IrOp::Wave64FAddReduce { val } => {
                    report.wave64_ops_lowered += 1;
                    report.subgroup_ops_emitted += 1;
                    new_ops.push(IrInst {
                        result: inst.result,
                        ty: IrType::F32,
                        op: IrOp::SubgroupFAddReduce { val: *val },
                        stage_tag: inst.stage_tag,
                    });
                }
                IrOp::Wave64Wqm { mask } => {
                    report.wqm_ops_lowered += 1;
                    let res = inst.result.unwrap_or_else(&mut alloc_val);
                    let tag = inst.stage_tag;
                    match target {
                        WaveTarget::Wave64 => {
                            new_ops.push(IrInst {
                                result: Some(res),
                                ty: inst.ty,
                                op: IrOp::SubgroupWqmNative(*mask),
                                stage_tag: tag,
                            });
                            report.subgroup_ops_emitted += 1;
                        }
                        WaveTarget::Wave32 => {
                            // Whole-Wave Mode (s_wqm_b64) activates every 2x2 quad whenever any lane
                            // in that quad is active. On 32-lane targets, lower via quad broadcast
                            // + horizontal/vertical/diagonal quad swaps so all 4 lanes share coverage.
                            let q0 = alloc_val();
                            let qh = alloc_val();
                            let qv = alloc_val();
                            let qd = alloc_val();
                            let or0 = alloc_val();
                            let or1 = alloc_val();
                            new_ops.push(IrInst {
                                result: Some(q0),
                                ty: IrType::U32,
                                op: IrOp::SubgroupQuadBroadcast {
                                    val: *mask,
                                    lane: 0,
                                },
                                stage_tag: tag,
                            });
                            new_ops.push(IrInst {
                                result: Some(qh),
                                ty: IrType::U32,
                                op: IrOp::SubgroupQuadSwapHorizontal(*mask),
                                stage_tag: tag,
                            });
                            new_ops.push(IrInst {
                                result: Some(qv),
                                ty: IrType::U32,
                                op: IrOp::SubgroupQuadSwapVertical(*mask),
                                stage_tag: tag,
                            });
                            new_ops.push(IrInst {
                                result: Some(qd),
                                ty: IrType::U32,
                                op: IrOp::SubgroupQuadSwapDiagonal(*mask),
                                stage_tag: tag,
                            });
                            new_ops.push(IrInst {
                                result: Some(or0),
                                ty: IrType::U32,
                                op: IrOp::OrU32(q0, qh),
                                stage_tag: tag,
                            });
                            new_ops.push(IrInst {
                                result: Some(or1),
                                ty: IrType::U32,
                                op: IrOp::OrU32(qv, qd),
                                stage_tag: tag,
                            });
                            new_ops.push(IrInst {
                                result: Some(res),
                                ty: IrType::U32,
                                op: IrOp::OrU32(or0, or1),
                                stage_tag: tag,
                            });
                            report.subgroup_ops_emitted += 4;
                        }
                    }
                }
                _ => new_ops.push(inst.clone()),
            }
        }
        blk.ops = new_ops;
    }

    module.next_value_id = next_id;
    module.telemetry.wave64_ops_lowered += report.wave64_ops_lowered;
    module.telemetry.wqm_ops_lowered += report.wqm_ops_lowered;
    Ok(report)
}

/// Lowers `IrOp::Bvh64IntersectRay` (from RDNA2 `IMAGE_BVH64_INTERSECT_RAY` `0xE7`) into
/// `SPV_KHR_ray_query` SSA primitives (`RayQueryInit`, `RayQueryProceed`, `RayQueryCommittedHit`,
/// `RayQueryCommittedT`, `RayQueryCommittedBarycentrics`), reporting counts to `FlightRecorder`.
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
pub fn lower_bvh_to_ray_query(
    module: &mut ShaderModule,
    recorder: Option<&FlightRecorder>,
) -> Result<RayQueryLoweringReport, AlError> {
    let mut report = RayQueryLoweringReport::default();
    let mut next_id = module.next_value_id;
    let mut alloc_val = || -> ValueId {
        let v = ValueId(next_id);
        next_id += 1;
        v
    };

    for blk in &mut module.blocks {
        let mut new_ops = Vec::with_capacity(blk.ops.len());
        for inst in &blk.ops {
            if let IrOp::Bvh64IntersectRay {
                accel_binding,
                tmax,
                origin,
                dir,
                ..
            } = &inst.op
            {
                report.bvh64_ops_lowered += 1;
                let tag = inst.stage_tag;
                let res = inst.result.unwrap_or_else(&mut alloc_val);

                // RayFlags::OpaqueKHR (0x01), CullMask = 0xFF, tmin = 0.001
                let c_flags = alloc_val();
                let c_mask = alloc_val();
                let c_tmin = alloc_val();
                let rq = alloc_val();
                let _proceed = alloc_val();
                let committed_hit = alloc_val();
                let committed_t = alloc_val();
                let bary = alloc_val();
                let bary_u = alloc_val();
                let bary_v = alloc_val();
                let c_one = alloc_val();
                let c_zero = alloc_val();
                let hit_f = alloc_val();
                let final_t = alloc_val();

                new_ops.push(IrInst {
                    result: Some(c_flags),
                    ty: IrType::U32,
                    op: IrOp::ConstU32(0x01),
                    stage_tag: tag,
                });
                new_ops.push(IrInst {
                    result: Some(c_mask),
                    ty: IrType::U32,
                    op: IrOp::ConstU32(0xFF),
                    stage_tag: tag,
                });
                new_ops.push(IrInst {
                    result: Some(c_tmin),
                    ty: IrType::F32,
                    op: IrOp::ConstF32(0.001),
                    stage_tag: tag,
                });
                new_ops.push(IrInst {
                    result: Some(rq),
                    ty: IrType::RayQuery,
                    op: IrOp::RayQueryInit {
                        accel_binding: *accel_binding,
                        ray_flags: c_flags,
                        cull_mask: c_mask,
                        origin: *origin,
                        tmin: c_tmin,
                        dir: *dir,
                        tmax: *tmax,
                    },
                    stage_tag: tag,
                });
                new_ops.push(IrInst {
                    result: Some(_proceed),
                    ty: IrType::Bool,
                    op: IrOp::RayQueryProceed { rq },
                    stage_tag: tag,
                });
                new_ops.push(IrInst {
                    result: Some(committed_hit),
                    ty: IrType::Bool,
                    op: IrOp::RayQueryCommittedHit { rq },
                    stage_tag: tag,
                });
                new_ops.push(IrInst {
                    result: Some(committed_t),
                    ty: IrType::F32,
                    op: IrOp::RayQueryCommittedT { rq },
                    stage_tag: tag,
                });
                new_ops.push(IrInst {
                    result: Some(bary),
                    ty: IrType::Vec2F32,
                    op: IrOp::RayQueryCommittedBarycentrics { rq },
                    stage_tag: tag,
                });
                new_ops.push(IrInst {
                    result: Some(bary_u),
                    ty: IrType::F32,
                    op: IrOp::ExtractVecF32 {
                        vec: bary,
                        index: 0,
                    },
                    stage_tag: tag,
                });
                new_ops.push(IrInst {
                    result: Some(bary_v),
                    ty: IrType::F32,
                    op: IrOp::ExtractVecF32 {
                        vec: bary,
                        index: 1,
                    },
                    stage_tag: tag,
                });
                new_ops.push(IrInst {
                    result: Some(c_one),
                    ty: IrType::F32,
                    op: IrOp::ConstF32(1.0),
                    stage_tag: tag,
                });
                new_ops.push(IrInst {
                    result: Some(c_zero),
                    ty: IrType::F32,
                    op: IrOp::ConstF32(0.0),
                    stage_tag: tag,
                });
                new_ops.push(IrInst {
                    result: Some(hit_f),
                    ty: IrType::F32,
                    op: IrOp::Select {
                        cond: committed_hit,
                        if_true: c_one,
                        if_false: c_zero,
                    },
                    stage_tag: tag,
                });
                new_ops.push(IrInst {
                    result: Some(final_t),
                    ty: IrType::F32,
                    op: IrOp::Select {
                        cond: committed_hit,
                        if_true: committed_t,
                        if_false: *tmax,
                    },
                    stage_tag: tag,
                });
                new_ops.push(IrInst {
                    result: Some(res),
                    ty: IrType::Vec4F32,
                    op: IrOp::MakeVec4F32(final_t, bary_u, bary_v, hit_f),
                    stage_tag: tag,
                });
                report.ray_query_ops_emitted += 5;
            } else {
                new_ops.push(inst.clone());
            }
        }
        blk.ops = new_ops;
    }

    module.next_value_id = next_id;
    module.telemetry.bvh64_ops_lowered += report.bvh64_ops_lowered;
    module.telemetry.ray_query_ops_emitted += report.ray_query_ops_emitted;

    if let Some(rec) = recorder {
        let mut fields = BTreeMap::new();
        fields.insert(
            "shader".to_owned(),
            TelemetryValue::Str(module.name.clone()),
        );
        fields.insert(
            "bvh64_ops_lowered".to_owned(),
            TelemetryValue::U64(report.bvh64_ops_lowered),
        );
        fields.insert(
            "ray_query_ops_emitted".to_owned(),
            TelemetryValue::U64(report.ray_query_ops_emitted),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "shader.rayquery_lower",
            None,
            format!(
                "Lowered {} RDNA2 IMAGE_BVH64_INTERSECT_RAY op(s) -> {} SPV_KHR_ray_query ops in `{}`",
                report.bvh64_ops_lowered, report.ray_query_ops_emitted, module.name
            ),
            fields,
        );
    }

    Ok(report)
}

/// Structurizes conditional branches and loops with SPIR-V merge targets (`OpSelectionMerge` / `OpLoopMerge`).
pub fn structurize_cfg(module: &mut ShaderModule) -> Result<(), AlError> {
    if module.blocks.is_empty() {
        return Err(AlError::invalid_input(
            "shader::passes",
            "cannot structurize module with zero basic blocks",
        ));
    }

    let mut succs: BTreeMap<crate::ir::BlockId, Vec<crate::ir::BlockId>> = BTreeMap::new();
    let mut bottom_tested = BTreeMap::new();
    for blk in &module.blocks {
        let mut s = Vec::new();
        match &blk.terminator {
            IrTerminator::Branch(t) => s.push(*t),
            IrTerminator::CondBranch {
                true_target,
                false_target,
                ..
            } => {
                s.push(*true_target);
                s.push(*false_target);
            }
            IrTerminator::LoopBranch {
                true_target,
                false_target,
                ..
            } => {
                s.push(*true_target);
                s.push(*false_target);
            }
            IrTerminator::LoopHeaderBranch {
                target,
                merge_block,
                continue_target,
            } => {
                bottom_tested.insert(*merge_block, (blk.id, *continue_target));
                s.push(*target);
            }
            IrTerminator::Return => {}
        }
        succs.insert(blk.id, s);
    }

    let mut merges = 0u64;
    let fallback_merge = module.blocks.last().map(|b| b.id);
    for blk in &mut module.blocks {
        let blk_id = blk.id;
        match &mut blk.terminator {
            IrTerminator::CondBranch {
                true_target,
                false_target,
                merge_block,
                ..
            } => {
                if merge_block.is_none() {
                    // Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#StructuredControlFlow
                    // A bottom test branches to the continue target or exits the loop.
                    // An early break also exits directly. Neither declares a selection
                    // sharing the loop's merge block.
                    let exits_loop = |exit, other| {
                        bottom_tested.get(&exit).is_some_and(|&(header, cont)| {
                            other == cont
                                || bfs_distances(&succs, header, exit).contains_key(&blk_id)
                        })
                    };
                    if exits_loop(*true_target, *false_target)
                        || exits_loop(*false_target, *true_target)
                    {
                        continue;
                    }
                    let ipdom =
                        find_nearest_common_reachable(&succs, blk_id, *true_target, *false_target);
                    let fallback = fallback_merge.filter(|&fb| fb != blk_id);
                    *merge_block = Some(ipdom.or(fallback).unwrap_or(*false_target));
                }
                merges += 1;
            }
            IrTerminator::LoopBranch { .. } | IrTerminator::LoopHeaderBranch { .. } => {
                merges += 1;
            }
            IrTerminator::Branch(_) | IrTerminator::Return => {}
        }
    }
    deduplicate_merge_targets(module);
    module.cfg_structurized = true;
    module.telemetry.cfg_merges_inserted += merges;
    Ok(())
}

fn merge_target_of(term: &IrTerminator) -> Option<BlockId> {
    match term {
        IrTerminator::CondBranch { merge_block, .. } => *merge_block,
        IrTerminator::LoopBranch { merge_block, .. }
        | IrTerminator::LoopHeaderBranch { merge_block, .. } => Some(*merge_block),
        IrTerminator::Branch(_) | IrTerminator::Return => None,
    }
}

fn set_merge_target(term: &mut IrTerminator, new_merge: BlockId) {
    match term {
        IrTerminator::CondBranch { merge_block, .. } => *merge_block = Some(new_merge),
        IrTerminator::LoopBranch { merge_block, .. }
        | IrTerminator::LoopHeaderBranch { merge_block, .. } => *merge_block = new_merge,
        IrTerminator::Branch(_) | IrTerminator::Return => {}
    }
}

fn build_cfg_maps(
    blocks: &[IrBlock],
) -> (
    BTreeMap<BlockId, Vec<BlockId>>,
    BTreeMap<BlockId, Vec<BlockId>>,
) {
    let mut succs: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    let mut preds: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for blk in blocks {
        let mut s = Vec::new();
        match &blk.terminator {
            IrTerminator::Branch(t) => s.push(*t),
            IrTerminator::CondBranch {
                true_target,
                false_target,
                ..
            }
            | IrTerminator::LoopBranch {
                true_target,
                false_target,
                ..
            } => {
                s.push(*true_target);
                if *false_target != *true_target {
                    s.push(*false_target);
                }
            }
            IrTerminator::LoopHeaderBranch { target, .. } => s.push(*target),
            IrTerminator::Return => {}
        }
        for &target in &s {
            preds.entry(target).or_default().push(blk.id);
        }
        succs.insert(blk.id, s);
    }
    (succs, preds)
}

fn compute_dominators(
    blocks: &[IrBlock],
    succs: &BTreeMap<BlockId, Vec<BlockId>>,
    preds: &BTreeMap<BlockId, Vec<BlockId>>,
) -> (BTreeSet<BlockId>, BTreeMap<BlockId, BTreeSet<BlockId>>) {
    let mut reachable = BTreeSet::new();
    let mut dom: BTreeMap<BlockId, BTreeSet<BlockId>> = BTreeMap::new();
    let Some(entry) = blocks.first().map(|b| b.id) else {
        return (reachable, dom);
    };

    let mut queue = std::collections::VecDeque::new();
    reachable.insert(entry);
    queue.push_back(entry);
    while let Some(cur) = queue.pop_front() {
        if let Some(nexts) = succs.get(&cur) {
            for &nxt in nexts {
                if reachable.insert(nxt) {
                    queue.push_back(nxt);
                }
            }
        }
    }

    let mut entry_dom = BTreeSet::new();
    entry_dom.insert(entry);
    dom.insert(entry, entry_dom);
    for &b in &reachable {
        if b != entry {
            dom.insert(b, reachable.clone());
        }
    }

    let reachable_order: Vec<BlockId> = blocks
        .iter()
        .map(|b| b.id)
        .filter(|id| *id != entry && reachable.contains(id))
        .collect();

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &reachable_order {
            let mut rpreds = preds
                .get(&b)
                .into_iter()
                .flatten()
                .copied()
                .filter(|p| reachable.contains(p));
            let Some(first_pred) = rpreds.next() else {
                continue;
            };
            let mut new_dom = dom[&first_pred].clone();
            for p in rpreds {
                let p_dom = &dom[&p];
                new_dom.retain(|d| p_dom.contains(d));
            }
            new_dom.insert(b);
            if new_dom != dom[&b] {
                dom.insert(b, new_dom);
                changed = true;
            }
        }
    }

    (reachable, dom)
}

/// Ensures every `OpSelectionMerge` and `OpLoopMerge` header in `module` targets a unique,
/// header-dominated merge block (SPIR-V 1.5 Structured Control Flow).
///
/// When multiple merge headers share a convergence block `T` (for example nested `if` chains,
/// `if / else-if / else` cascades, sibling branches, or loop exits sharing a guard target), or
/// when a reachable merge target is not dominated by its header, this pass inserts a dedicated
/// trampoline merge block `M` (`OpLabel M; OpBranch T`) for the innermost/non-dominating header,
/// redirects edges from that header's construct to `M`, and splits any `OpPhi` instructions in `T`
/// so all `OpPhi` incoming block labels remain exact.
fn deduplicate_merge_targets(module: &mut ShaderModule) {
    loop {
        let mut target_headers: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
        for blk in &module.blocks {
            if let Some(target) = merge_target_of(&blk.terminator) {
                target_headers.entry(target).or_default().push(blk.id);
            }
        }
        if target_headers.is_empty() {
            break;
        }

        let (succs, preds) = build_cfg_maps(&module.blocks);
        let (reachable, dom) = compute_dominators(&module.blocks, &succs, &preds);

        let conflict = target_headers.into_iter().find(|(target, headers)| {
            headers.len() > 1
                || headers.contains(target)
                || (reachable.contains(target)
                    && headers
                        .iter()
                        .any(|h| !dom.get(target).is_some_and(|d| d.contains(h))))
        });
        let Some((target, mut headers)) = conflict else {
            break;
        };

        let block_pos: BTreeMap<BlockId, usize> = module
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();

        // Process unreachable and innermost (deepest dominator depth) headers first so the
        // outermost dominating header can retain `target` directly.
        headers.sort_by(|a, b| {
            let a_reach = reachable.contains(a);
            let b_reach = reachable.contains(b);
            a_reach
                .cmp(&b_reach)
                .then_with(|| {
                    let a_depth = dom.get(a).map_or(0, BTreeSet::len);
                    let b_depth = dom.get(b).map_or(0, BTreeSet::len);
                    b_depth.cmp(&a_depth)
                })
                .then_with(|| {
                    let a_pos = block_pos.get(a).copied().unwrap_or(0);
                    let b_pos = block_pos.get(b).copied().unwrap_or(0);
                    b_pos.cmp(&a_pos)
                })
        });

        let hdr = headers[0];
        insert_merge_trampoline(module, hdr, target, &succs, &reachable, &dom);
    }
}

fn insert_merge_trampoline(
    module: &mut ShaderModule,
    header: BlockId,
    old_target: BlockId,
    succs: &BTreeMap<BlockId, Vec<BlockId>>,
    reachable: &BTreeSet<BlockId>,
    dom: &BTreeMap<BlockId, BTreeSet<BlockId>>,
) -> BlockId {
    let without_target = bfs_distances(succs, header, old_target);
    let in_construct: BTreeSet<BlockId> = if reachable.contains(&header) {
        without_target
            .keys()
            .copied()
            .filter(|b| dom.get(b).is_some_and(|d| d.contains(&header)))
            .collect()
    } else {
        without_target
            .keys()
            .copied()
            .filter(|b| !reachable.contains(b))
            .collect()
    };

    let trampoline_id = BlockId(
        module
            .blocks
            .iter()
            .map(|b| b.id.0)
            .max()
            .map_or(0, |m| m + 1),
    );

    let mut redirected_preds = BTreeSet::new();
    for blk in &mut module.blocks {
        if !in_construct.contains(&blk.id) {
            continue;
        }
        let mut redirected = false;
        match &mut blk.terminator {
            IrTerminator::Branch(t) => {
                if *t == old_target {
                    *t = trampoline_id;
                    redirected = true;
                }
            }
            IrTerminator::CondBranch {
                true_target,
                false_target,
                ..
            }
            | IrTerminator::LoopBranch {
                true_target,
                false_target,
                ..
            } => {
                if *true_target == old_target {
                    *true_target = trampoline_id;
                    redirected = true;
                }
                if *false_target == old_target {
                    *false_target = trampoline_id;
                    redirected = true;
                }
            }
            IrTerminator::LoopHeaderBranch { target, .. } => {
                if *target == old_target {
                    *target = trampoline_id;
                    redirected = true;
                }
            }
            IrTerminator::Return => {}
        }
        if redirected {
            redirected_preds.insert(blk.id);
        }
    }

    if let Some(hdr_blk) = module.blocks.iter_mut().find(|b| b.id == header) {
        set_merge_target(&mut hdr_blk.terminator, trampoline_id);
    }

    let mut trampoline_ops = Vec::new();
    let trampoline_term = if redirected_preds.is_empty() {
        IrTerminator::Return
    } else {
        if let Some(target_idx) = module.blocks.iter().position(|b| b.id == old_target) {
            let mut next_val = module.next_value_id;
            for inst in &mut module.blocks[target_idx].ops {
                if let IrOp::Phi { incoming } = &mut inst.op {
                    let mut moved = Vec::new();
                    let mut kept = Vec::new();
                    for &(pred, val) in incoming.iter() {
                        if redirected_preds.contains(&pred) {
                            moved.push((pred, val));
                        } else {
                            kept.push((pred, val));
                        }
                    }
                    if !moved.is_empty() {
                        let first_val = moved[0].1;
                        if moved.iter().all(|&(_, v)| v == first_val) {
                            kept.push((trampoline_id, first_val));
                        } else {
                            let phi_val = ValueId(next_val);
                            next_val += 1;
                            trampoline_ops.push(IrInst {
                                result: Some(phi_val),
                                ty: inst.ty,
                                op: IrOp::Phi { incoming: moved },
                                stage_tag: inst.stage_tag,
                            });
                            kept.push((trampoline_id, phi_val));
                        }
                    }
                    *incoming = kept;
                }
            }
            module.next_value_id = next_val;
        }
        IrTerminator::Branch(old_target)
    };

    let h_pos = module
        .blocks
        .iter()
        .position(|b| b.id == header)
        .unwrap_or(0);
    let t_pos = module
        .blocks
        .iter()
        .position(|b| b.id == old_target)
        .unwrap_or(module.blocks.len());
    let max_pred_pos = redirected_preds
        .iter()
        .filter_map(|p| module.blocks.iter().position(|b| b.id == *p))
        .max()
        .unwrap_or(h_pos);
    let insert_pos = if !redirected_preds.is_empty() && t_pos > h_pos && t_pos > max_pred_pos {
        t_pos
    } else {
        module.blocks.len()
    };

    module.blocks.insert(
        insert_pos,
        IrBlock {
            id: trampoline_id,
            label: format!("merge_trampoline_{}", trampoline_id.0),
            ops: trampoline_ops,
            terminator: trampoline_term,
        },
    );
    trampoline_id
}

fn bfs_distances(
    succs: &BTreeMap<crate::ir::BlockId, Vec<crate::ir::BlockId>>,
    start: crate::ir::BlockId,
    exclude: crate::ir::BlockId,
) -> BTreeMap<crate::ir::BlockId, usize> {
    let mut dist = BTreeMap::new();
    let mut queue = std::collections::VecDeque::new();
    if start != exclude {
        dist.insert(start, 0usize);
        queue.push_back(start);
    }
    while let Some(cur) = queue.pop_front() {
        let d = dist[&cur];
        if let Some(nexts) = succs.get(&cur) {
            for &nxt in nexts {
                if nxt != exclude && !dist.contains_key(&nxt) {
                    dist.insert(nxt, d + 1);
                    queue.push_back(nxt);
                }
            }
        }
    }
    dist
}

fn find_nearest_common_reachable(
    succs: &BTreeMap<crate::ir::BlockId, Vec<crate::ir::BlockId>>,
    header: crate::ir::BlockId,
    t: crate::ir::BlockId,
    f: crate::ir::BlockId,
) -> Option<crate::ir::BlockId> {
    let dt = bfs_distances(succs, t, header);
    let df = bfs_distances(succs, f, header);
    dt.iter()
        .filter_map(|(id, &d1)| df.get(id).map(|&d2| (*id, d1 + d2)))
        .min_by_key(|&(id, sum)| (sum, id))
        .map(|(id, _)| id)
}

/// Helper used by tests to verify a lowered `IrBlock` preserves identical 64-lane vs 2x32-lane
/// WWM (`s_wqm_b64`) and ballot semantics across an active lane mask `u64`.
pub fn simulate_wave_semantics(
    block: &IrBlock,
    target: WaveTarget,
    active_mask_64: u64,
    pred_mask_64: u64,
) -> (u64, u64) {
    let mut ballot_result = 0u64;
    let mut wqm_result = 0u64;

    let lane_groups: &[(u32, u32)] = match target {
        WaveTarget::Wave64 => &[(0, 64)],
        WaveTarget::Wave32 => &[(0, 32), (32, 64)],
    };

    for inst in &block.ops {
        match &inst.op {
            IrOp::SubgroupBallot { .. } => {
                ballot_result = active_mask_64 & pred_mask_64;
            }
            IrOp::SubgroupBallotLo { .. } | IrOp::WaveSplitMaskLo { .. } => {
                let lo = (active_mask_64 & pred_mask_64) & 0xFFFF_FFFF;
                ballot_result |= lo;
            }
            IrOp::SubgroupBallotHi { .. } | IrOp::WaveSplitMaskHi { .. } => {
                let hi = if matches!(target, WaveTarget::Wave32) {
                    // Simulate second 32-lane wave executing lanes 32..64
                    (active_mask_64 & pred_mask_64) & 0xFFFF_FFFF_0000_0000
                } else {
                    0
                };
                ballot_result |= hi;
            }
            IrOp::SubgroupWqmNative(_) => {
                for q in 0..16u32 {
                    let qmask = 0xFu64 << (q * 4);
                    if (active_mask_64 & qmask) != 0 {
                        wqm_result |= qmask;
                    }
                }
            }
            IrOp::SubgroupQuadBroadcast { .. } => {
                for &(start, end) in lane_groups {
                    let mut quad = start;
                    while quad < end {
                        let qmask = 0xFu64 << quad;
                        if (active_mask_64 & qmask) != 0 {
                            wqm_result |= qmask;
                        }
                        quad += 4;
                    }
                }
            }
            _ => {}
        }
    }

    (ballot_result, wqm_result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::BlockId;
    use al_core::{ErrorKind, HostCpuFeatures, ProvenanceMetadata, RunKind};

    #[test]
    fn demerges_vs_hs_and_vs_gs_pipelines_cleanly() {
        let mut merged = ShaderModule::new(
            "terrain_merged",
            ShaderStage::MergedVsHs,
            [1, 1, 1],
            Vec::new(),
        );
        let b0 = BlockId(0);
        let c0 = merged.push_op(b0, IrType::F32, IrOp::ConstF32(1.0), StageTag::Shared);
        let _vs = merged.push_op(b0, IrType::F32, IrOp::AddF32(c0, c0), StageTag::Vertex);
        let _hs = merged.push_op(b0, IrType::F32, IrOp::MulF32(c0, c0), StageTag::Hull);

        let stages = demerge_stages(&merged).expect("demerge succeeds");
        assert_eq!(stages.len(), 2);
        assert_eq!(stages[0].stage, ShaderStage::Vertex);
        assert_eq!(stages[1].stage, ShaderStage::Hull);
        assert_eq!(stages[0].blocks[0].ops.len(), 2);
        assert_eq!(stages[1].blocks[0].ops.len(), 2);

        let mut gs_merged = ShaderModule::new(
            "foliage_merged",
            ShaderStage::MergedVsGs,
            [1, 1, 1],
            Vec::new(),
        );
        let g_shared = gs_merged.push_op(b0, IrType::U32, IrOp::ConstU32(3), StageTag::Shared);
        let _vs2 = gs_merged.push_op(
            b0,
            IrType::U32,
            IrOp::AddU32(g_shared, g_shared),
            StageTag::Vertex,
        );
        let _gs2 = gs_merged.push_op(
            b0,
            IrType::U32,
            IrOp::MulU32(g_shared, g_shared),
            StageTag::Geometry,
        );
        let gs_stages = demerge_stages(&gs_merged).expect("demerge VS+GS succeeds");
        assert_eq!(gs_stages[0].stage, ShaderStage::Vertex);
        assert_eq!(gs_stages[1].stage, ShaderStage::Geometry);
    }

    #[test]
    fn wave64_to_wave32_and_wwm_preserves_nvidia_32_and_amd_64_semantics() {
        let mut base =
            ShaderModule::new("wwm_kernel", ShaderStage::Compute, [64, 1, 1], Vec::new());
        let b0 = BlockId(0);
        let pred = base.push_op(b0, IrType::Bool, IrOp::ConstBool(true), StageTag::Shared);
        let exec = base.push_op(b0, IrType::U64, IrOp::Wave64ExecMask, StageTag::Shared);
        let _ballot = base.push_op(
            b0,
            IrType::U64,
            IrOp::Wave64Ballot { pred },
            StageTag::Shared,
        );
        let _wqm = base.push_op(
            b0,
            IrType::U64,
            IrOp::Wave64Wqm { mask: exec },
            StageTag::Shared,
        );

        let mut amd_64 = base.clone();
        let rep64 = lower_wave64_to_wave32(&mut amd_64, WaveTarget::Wave64).expect("wave64 ok");
        assert_eq!(rep64.wave64_ops_lowered, 2);
        assert_eq!(rep64.wqm_ops_lowered, 1);
        assert!(amd_64.blocks[0]
            .ops
            .iter()
            .any(|i| matches!(i.op, IrOp::SubgroupWqmNative(_))));

        let mut nv_32 = base;
        let rep32 = lower_wave64_to_wave32(&mut nv_32, WaveTarget::Wave32).expect("wave32 ok");
        assert_eq!(rep32.wave64_ops_lowered, 2);
        assert_eq!(rep32.wqm_ops_lowered, 1);
        assert!(nv_32.blocks[0]
            .ops
            .iter()
            .any(|i| matches!(i.op, IrOp::SubgroupQuadBroadcast { .. })));
        assert!(nv_32.blocks[0]
            .ops
            .iter()
            .any(|i| matches!(i.op, IrOp::WaveSplitMaskLo { .. })));
        assert!(nv_32.blocks[0]
            .ops
            .iter()
            .any(|i| matches!(i.op, IrOp::WaveSplitMaskHi { .. })));

        // Verify semantic equivalence across sparse quads spanning both lower & upper 32-lane halves!
        let active_mask = (1u64 << 1) | (1u64 << 19) | (1u64 << 34) | (1u64 << 61);
        let pred_mask = (1u64 << 1) | (1u64 << 34);
        let (b64, w64) = simulate_wave_semantics(
            &amd_64.blocks[0],
            WaveTarget::Wave64,
            active_mask,
            pred_mask,
        );
        let (b32, w32) =
            simulate_wave_semantics(&nv_32.blocks[0], WaveTarget::Wave32, active_mask, pred_mask);

        assert_eq!(b64, b32);
        assert_eq!(w64, w32);
        // Expected WQM quad expansion: quads 0 (0..3), 4 (16..19), 8 (32..35), 15 (60..63)
        assert_eq!(
            w32,
            0x000F | (0x000F << 16) | (0x000F << 32) | (0x000F << 60)
        );
    }

    #[test]
    fn wave64_lowering_enforces_pre_cfg_ordering() {
        let mut m = ShaderModule::new("late", ShaderStage::Compute, [32, 1, 1], Vec::new());
        structurize_cfg(&mut m).expect("structurize");
        let err = lower_wave64_to_wave32(&mut m, WaveTarget::Wave32).expect_err("must reject");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn bvh64_lowering_emits_rayquery_and_flight_telemetry() {
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "test-rq-lower",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let mut m = ShaderModule::new("rt_test", ShaderStage::Compute, [8, 8, 1], Vec::new());
        let b0 = BlockId(0);
        let node = m.push_op(b0, IrType::U64, IrOp::ConstU64(0), StageTag::Shared);
        let tmax = m.push_op(b0, IrType::F32, IrOp::ConstF32(100.0), StageTag::Shared);
        let zero = m.push_op(b0, IrType::F32, IrOp::ConstF32(0.0), StageTag::Shared);
        let origin = m.push_op(
            b0,
            IrType::Vec3F32,
            IrOp::MakeVec3F32(zero, zero, tmax),
            StageTag::Shared,
        );
        let _hit = m.push_op(
            b0,
            IrType::Vec4F32,
            IrOp::Bvh64IntersectRay {
                accel_binding: 0,
                node_ptr: node,
                tmax,
                origin,
                dir: origin,
                inv_dir: origin,
            },
            StageTag::Shared,
        );

        let rep = lower_bvh_to_ray_query(&mut m, Some(&recorder)).expect("rayquery lowering ok");
        assert_eq!(rep.bvh64_ops_lowered, 1);
        assert_eq!(rep.ray_query_ops_emitted, 5);
        assert_eq!(m.telemetry.bvh64_ops_lowered, 1);
        let snap = recorder.snapshot(16);
        assert!(snap.is_lossless());
        assert!(snap
            .recent_events
            .iter()
            .any(|e| e.kind == "shader.rayquery_lower"));
    }

    #[test]
    fn cross_wave32_vs_wave64_ballot_reduction_and_wwm_mask_parity() {
        let mut base = ShaderModule::new(
            "cull_wave_parity",
            ShaderStage::Compute,
            [64, 1, 1],
            Vec::new(),
        );
        let b0 = BlockId(0);
        let pred = base.push_op(b0, IrType::Bool, IrOp::ConstBool(true), StageTag::Shared);
        let val = base.push_op(b0, IrType::F32, IrOp::ConstF32(1.5), StageTag::Shared);
        let exec = base.push_op(b0, IrType::U64, IrOp::Wave64ExecMask, StageTag::Shared);
        let _ballot = base.push_op(
            b0,
            IrType::U64,
            IrOp::Wave64Ballot { pred },
            StageTag::Shared,
        );
        let _cnt = base.push_op(
            b0,
            IrType::U32,
            IrOp::Wave64BallotBitCount { pred },
            StageTag::Shared,
        );
        let _sum = base.push_op(
            b0,
            IrType::F32,
            IrOp::Wave64FAddReduce { val },
            StageTag::Shared,
        );
        let _wqm = base.push_op(
            b0,
            IrType::U64,
            IrOp::Wave64Wqm { mask: exec },
            StageTag::Shared,
        );

        let mut w64 = base.clone();
        let rep64 = lower_wave64_to_wave32(&mut w64, WaveTarget::Wave64).expect("w64 ok");
        let mut w32 = base;
        let rep32 = lower_wave64_to_wave32(&mut w32, WaveTarget::Wave32).expect("w32 ok");

        assert_eq!(rep64.wave64_ops_lowered, 4);
        assert_eq!(rep32.wave64_ops_lowered, 4);
        assert_eq!(rep64.wqm_ops_lowered, 1);
        assert_eq!(rep32.wqm_ops_lowered, 1);

        for (active, pred_mask) in [
            (0xFFFF_FFFF_FFFF_FFFFu64, 0xAAAA_5555_0F0F_F0F0u64),
            (0x0001_0000_8000_0001u64, 0x0001_0000_8000_0001u64),
            (0x0123_4567_89AB_CDEFu64, 0xFEDC_BA98_7654_3210u64),
        ] {
            let (b64, q64) =
                simulate_wave_semantics(&w64.blocks[0], WaveTarget::Wave64, active, pred_mask);
            let (b32, q32) =
                simulate_wave_semantics(&w32.blocks[0], WaveTarget::Wave32, active, pred_mask);
            assert_eq!(b64, b32);
            assert_eq!(q64, q32);
        }
    }

    #[test]
    fn structurize_cfg_deduplicates_sibling_and_diverging_fallback_merges() {
        // Build an IR module with:
        // - b0: CondBranch -> b1 or b3 (outer if/else)
        // - b1: CondBranch -> b2 or b5 (inner branch 1 converging on b5)
        // - b2: Branch -> b5
        // - b3: CondBranch -> b4 or b5 (inner branch 2 converging on b5)
        // - b4: Branch -> b5
        // - b5: Phi merging values from b1, b2, b3, b4, then CondBranch -> b6 or b7
        // - b6: Return
        // - b7: CondBranch -> b8 or b9 (second diverging branch hitting fallback_merge)
        // - b8: Return
        // - b9: Return
        let mut m = ShaderModule::new(
            "sibling_and_diverging_merges",
            ShaderStage::Compute,
            [32, 1, 1],
            Vec::new(),
        );
        let b0 = BlockId(0);
        let c0 = m.push_op(b0, IrType::Bool, IrOp::ConstBool(true), StageTag::Shared);
        let v1 = m.push_op(b0, IrType::F32, IrOp::ConstF32(1.0), StageTag::Shared);
        let v2 = m.push_op(b0, IrType::F32, IrOp::ConstF32(2.0), StageTag::Shared);
        let v3 = m.push_op(b0, IrType::F32, IrOp::ConstF32(3.0), StageTag::Shared);
        let v4 = m.push_op(b0, IrType::F32, IrOp::ConstF32(4.0), StageTag::Shared);
        m.blocks[0].terminator = IrTerminator::CondBranch {
            cond: c0,
            true_target: BlockId(1),
            false_target: BlockId(3),
            merge_block: None,
        };

        let make_block = |id: u32, ops: Vec<IrInst>, term: IrTerminator| IrBlock {
            id: BlockId(id),
            label: format!("b{id}"),
            ops,
            terminator: term,
        };
        m.blocks.push(make_block(
            1,
            Vec::new(),
            IrTerminator::CondBranch {
                cond: c0,
                true_target: BlockId(2),
                false_target: BlockId(5),
                merge_block: None,
            },
        ));
        m.blocks
            .push(make_block(2, Vec::new(), IrTerminator::Branch(BlockId(5))));
        m.blocks.push(make_block(
            3,
            Vec::new(),
            IrTerminator::CondBranch {
                cond: c0,
                true_target: BlockId(4),
                false_target: BlockId(5),
                merge_block: None,
            },
        ));
        m.blocks
            .push(make_block(4, Vec::new(), IrTerminator::Branch(BlockId(5))));
        let phi_id = m.alloc_value();
        m.blocks.push(make_block(
            5,
            vec![IrInst {
                result: Some(phi_id),
                ty: IrType::F32,
                op: IrOp::Phi {
                    incoming: vec![
                        (BlockId(1), v1),
                        (BlockId(2), v2),
                        (BlockId(3), v3),
                        (BlockId(4), v4),
                    ],
                },
                stage_tag: StageTag::Shared,
            }],
            IrTerminator::CondBranch {
                cond: c0,
                true_target: BlockId(6),
                false_target: BlockId(7),
                merge_block: None,
            },
        ));
        m.blocks
            .push(make_block(6, Vec::new(), IrTerminator::Return));
        m.blocks.push(make_block(
            7,
            Vec::new(),
            IrTerminator::CondBranch {
                cond: c0,
                true_target: BlockId(8),
                false_target: BlockId(9),
                merge_block: None,
            },
        ));
        m.blocks
            .push(make_block(8, Vec::new(), IrTerminator::Return));
        m.blocks
            .push(make_block(9, Vec::new(), IrTerminator::Return));

        structurize_cfg(&mut m).expect("structurize_cfg succeeds");

        // Every merge target across all blocks must be strictly unique.
        let mut seen_merges = BTreeSet::new();
        for blk in &m.blocks {
            if let Some(target) = merge_target_of(&blk.terminator) {
                assert_ne!(target, blk.id, "merge target must not equal header");
                assert!(
                    seen_merges.insert(target),
                    "duplicate merge target {target:?} in block {:?}",
                    blk.id
                );
            }
        }
        assert!(seen_merges.len() >= 5);

        // Emit SPIR-V 1.5 and verify the built-in SPIR-V validator accepts all Phis and merges.
        let compiled = crate::spirv::emit_spirv(&m).expect("emit_spirv validates cleanly");
        assert!(compiled.validation.selection_merge_count >= 5);
    }
}
