//! Modular IR-level inliner for user-defined `[noinline]` helper functions in DXIL modules.
//!
//! DXIL libraries (`lib_6_x`) can contain internal helper functions (for example `[noinline]`
//! helpers passing structs and `out`/`inout` pointer parameters) called from exported entry
//! points. Inlining those calls on the parsed DXIL IR before CFG structuring and SPIR-V emission
//! maps `FuncArg` pointer parameters directly to caller `Alloca`/`Gep` values and lets all
//! resource handles, `Alloca`s, and control flow lower through the standard entry-point pipeline.

use al_core::AlError;
use std::collections::BTreeMap;

use super::dxil_consts::{MAX_BASIC_BLOCKS, MAX_TOTAL_FN_VALUES};
use super::dxil_parse::{IrInstruction, LlvmValueKind, ParsedFunction};

const MAX_INLINE_STEPS: usize = 64;

fn remap_val(v: usize, map: &[usize]) -> usize {
    map.get(v).copied().unwrap_or(v)
}

fn remap_inst(
    inst: &IrInstruction,
    val_map: &[usize],
    bb_base: usize,
    cont_bb: usize,
    cur_bb: usize,
    ret_incoming: &mut Vec<(usize, usize)>,
) -> IrInstruction {
    match inst {
        IrInstruction::BinOp {
            res_id,
            ty,
            op,
            lhs,
            rhs,
        } => IrInstruction::BinOp {
            res_id: remap_val(*res_id, val_map),
            ty: *ty,
            op: *op,
            lhs: remap_val(*lhs, val_map),
            rhs: remap_val(*rhs, val_map),
        },
        IrInstruction::Cast {
            res_id,
            dst_ty,
            op,
            val,
        } => IrInstruction::Cast {
            res_id: remap_val(*res_id, val_map),
            dst_ty: *dst_ty,
            op: *op,
            val: remap_val(*val, val_map),
        },
        IrInstruction::Cmp {
            res_id,
            ty,
            lhs,
            rhs,
            pred,
        } => IrInstruction::Cmp {
            res_id: remap_val(*res_id, val_map),
            ty: *ty,
            lhs: remap_val(*lhs, val_map),
            rhs: remap_val(*rhs, val_map),
            pred: *pred,
        },
        IrInstruction::Select {
            res_id,
            ty,
            cond,
            t_val,
            f_val,
        } => IrInstruction::Select {
            res_id: remap_val(*res_id, val_map),
            ty: *ty,
            cond: remap_val(*cond, val_map),
            t_val: remap_val(*t_val, val_map),
            f_val: remap_val(*f_val, val_map),
        },
        IrInstruction::ExtractVal {
            res_id,
            ty,
            agg,
            indices,
        } => IrInstruction::ExtractVal {
            res_id: remap_val(*res_id, val_map),
            ty: *ty,
            agg: remap_val(*agg, val_map),
            indices: indices.clone(),
        },
        IrInstruction::InsertVal {
            res_id,
            ty,
            agg,
            val,
            indices,
        } => IrInstruction::InsertVal {
            res_id: remap_val(*res_id, val_map),
            ty: *ty,
            agg: remap_val(*agg, val_map),
            val: remap_val(*val, val_map),
            indices: indices.clone(),
        },
        IrInstruction::ExtractElt {
            res_id,
            ty,
            vec,
            idx,
        } => IrInstruction::ExtractElt {
            res_id: remap_val(*res_id, val_map),
            ty: *ty,
            vec: remap_val(*vec, val_map),
            idx: remap_val(*idx, val_map),
        },
        IrInstruction::InsertElt {
            res_id,
            ty,
            vec,
            elt,
            idx,
        } => IrInstruction::InsertElt {
            res_id: remap_val(*res_id, val_map),
            ty: *ty,
            vec: remap_val(*vec, val_map),
            elt: remap_val(*elt, val_map),
            idx: remap_val(*idx, val_map),
        },
        IrInstruction::ShuffleVec {
            res_id,
            ty,
            v1,
            v2,
            mask,
        } => IrInstruction::ShuffleVec {
            res_id: remap_val(*res_id, val_map),
            ty: *ty,
            v1: remap_val(*v1, val_map),
            v2: remap_val(*v2, val_map),
            mask: remap_val(*mask, val_map),
        },
        IrInstruction::Alloca {
            res_id,
            elem_ty,
            ptr_ty,
        } => IrInstruction::Alloca {
            res_id: remap_val(*res_id, val_map),
            elem_ty: *elem_ty,
            ptr_ty: *ptr_ty,
        },
        IrInstruction::Load { res_id, ty, ptr } => IrInstruction::Load {
            res_id: remap_val(*res_id, val_map),
            ty: *ty,
            ptr: remap_val(*ptr, val_map),
        },
        IrInstruction::Store { ptr, val } => IrInstruction::Store {
            ptr: remap_val(*ptr, val_map),
            val: remap_val(*val, val_map),
        },
        IrInstruction::AtomicRmw {
            res_id,
            ty,
            op,
            ptr,
            val,
        } => IrInstruction::AtomicRmw {
            res_id: remap_val(*res_id, val_map),
            ty: *ty,
            op: *op,
            ptr: remap_val(*ptr, val_map),
            val: remap_val(*val, val_map),
        },
        IrInstruction::AtomicCmpXchg {
            res_id,
            elem_ty,
            ptr,
            cmp,
            val,
        } => IrInstruction::AtomicCmpXchg {
            res_id: remap_val(*res_id, val_map),
            elem_ty: *elem_ty,
            ptr: remap_val(*ptr, val_map),
            cmp: remap_val(*cmp, val_map),
            val: remap_val(*val, val_map),
        },
        IrInstruction::Gep {
            res_id,
            ptr_ty,
            base,
            indices,
        } => IrInstruction::Gep {
            res_id: remap_val(*res_id, val_map),
            ptr_ty: *ptr_ty,
            base: remap_val(*base, val_map),
            indices: indices.iter().map(|&i| remap_val(i, val_map)).collect(),
        },
        IrInstruction::Phi {
            res_id,
            ty,
            incoming,
        } => IrInstruction::Phi {
            res_id: remap_val(*res_id, val_map),
            ty: *ty,
            incoming: incoming
                .iter()
                .map(|&(v, pred_bb)| (remap_val(v, val_map), pred_bb + bb_base))
                .collect(),
        },
        IrInstruction::Call {
            res_id,
            ret_ty,
            callee_id,
            callee_name,
            args,
        } => IrInstruction::Call {
            res_id: res_id.map(|r| remap_val(r, val_map)),
            ret_ty: *ret_ty,
            callee_id: *callee_id,
            callee_name: callee_name.clone(),
            args: args.iter().map(|&a| remap_val(a, val_map)).collect(),
        },
        IrInstruction::Ret { val } => {
            if let Some(v) = val {
                ret_incoming.push((remap_val(*v, val_map), cur_bb));
            }
            IrInstruction::Br { target_bb: cont_bb }
        }
        IrInstruction::Br { target_bb } => IrInstruction::Br {
            target_bb: target_bb + bb_base,
        },
        IrInstruction::CondBr {
            true_bb,
            false_bb,
            cond,
        } => IrInstruction::CondBr {
            true_bb: true_bb + bb_base,
            false_bb: false_bb + bb_base,
            cond: remap_val(*cond, val_map),
        },
        IrInstruction::Switch {
            cond,
            default_bb,
            cases,
        } => IrInstruction::Switch {
            cond: remap_val(*cond, val_map),
            default_bb: default_bb + bb_base,
            cases: cases.iter().map(|&(k, bb)| (k, bb + bb_base)).collect(),
        },
        IrInstruction::Unreachable => IrInstruction::Unreachable,
    }
}

fn replace_val_in_inst(inst: &mut IrInstruction, old_id: usize, new_id: usize) {
    let sub = |v: &mut usize| {
        if *v == old_id {
            *v = new_id;
        }
    };
    match inst {
        IrInstruction::BinOp { lhs, rhs, .. } => {
            sub(lhs);
            sub(rhs);
        }
        IrInstruction::Cast { val, .. } => sub(val),
        IrInstruction::Cmp { lhs, rhs, .. } => {
            sub(lhs);
            sub(rhs);
        }
        IrInstruction::Select {
            cond, t_val, f_val, ..
        } => {
            sub(cond);
            sub(t_val);
            sub(f_val);
        }
        IrInstruction::ExtractVal { agg, .. } => sub(agg),
        IrInstruction::InsertVal { agg, val, .. } => {
            sub(agg);
            sub(val);
        }
        IrInstruction::ExtractElt { vec, idx, .. } => {
            sub(vec);
            sub(idx);
        }
        IrInstruction::InsertElt { vec, elt, idx, .. } => {
            sub(vec);
            sub(elt);
            sub(idx);
        }
        IrInstruction::ShuffleVec { v1, v2, mask, .. } => {
            sub(v1);
            sub(v2);
            sub(mask);
        }
        IrInstruction::Load { ptr, .. } => sub(ptr),
        IrInstruction::Store { ptr, val } => {
            sub(ptr);
            sub(val);
        }
        IrInstruction::AtomicRmw { ptr, val, .. } => {
            sub(ptr);
            sub(val);
        }
        IrInstruction::AtomicCmpXchg { ptr, cmp, val, .. } => {
            sub(ptr);
            sub(cmp);
            sub(val);
        }
        IrInstruction::Gep { base, indices, .. } => {
            sub(base);
            for i in indices {
                sub(i);
            }
        }
        IrInstruction::Phi { incoming, .. } => {
            for (v, _) in incoming {
                sub(v);
            }
        }
        IrInstruction::Call { args, .. } => {
            for a in args {
                sub(a);
            }
        }
        IrInstruction::Ret { val } => {
            if let Some(v) = val {
                sub(v);
            }
        }
        IrInstruction::CondBr { cond, .. } => sub(cond),
        IrInstruction::Switch { cond, .. } => sub(cond),
        IrInstruction::Alloca { .. } | IrInstruction::Br { .. } | IrInstruction::Unreachable => {}
    }
}

/// Inlines all calls from `entry` to internal helper functions in `helpers` (including nested
/// multi-level helper call graphs) with strict block, value, and iteration caps.
pub(super) fn inline_helper_calls(
    entry: &mut ParsedFunction,
    helpers: &[ParsedFunction],
    module_values_len: usize,
) -> Result<(), AlError> {
    if helpers.is_empty() {
        return Ok(());
    }
    let helper_map: BTreeMap<usize, &ParsedFunction> = helpers
        .iter()
        .filter(|h| h.fn_val_id != entry.fn_val_id && !h.blocks.is_empty())
        .map(|h| (h.fn_val_id, h))
        .collect();
    if helper_map.is_empty() {
        return Ok(());
    }

    for _step in 0..MAX_INLINE_STEPS {
        let mut found: Option<(usize, usize, usize)> = None;
        'search: for (bb_idx, bb) in entry.blocks.iter().enumerate() {
            for (inst_idx, inst) in bb.iter().enumerate() {
                if let IrInstruction::Call { callee_id, .. } = inst {
                    if helper_map.contains_key(callee_id) {
                        found = Some((bb_idx, inst_idx, *callee_id));
                        break 'search;
                    }
                }
            }
        }
        let Some((bb_idx, inst_idx, callee_id)) = found else {
            return Ok(());
        };

        let callee = helper_map[&callee_id];
        if entry
            .blocks
            .len()
            .saturating_add(callee.blocks.len())
            .saturating_add(1)
            > MAX_BASIC_BLOCKS
        {
            return Err(AlError::parse(
                "shader::dxil",
                "DXIL helper inlining exceeded basic block safety limit",
            ));
        }
        if entry.values.len().saturating_add(callee.values.len()) > MAX_TOTAL_FN_VALUES {
            return Err(AlError::parse(
                "shader::dxil",
                "DXIL helper inlining exceeded value table safety limit",
            ));
        }

        let after = entry.blocks[bb_idx].split_off(inst_idx + 1);
        let call_inst = entry.blocks[bb_idx].pop().ok_or_else(|| {
            AlError::parse("shader::dxil", "internal error: missing call instruction")
        })?;
        let IrInstruction::Call {
            res_id: call_res_id,
            ret_ty: call_ret_ty,
            args: call_args,
            ..
        } = call_inst
        else {
            return Ok(());
        };

        let mut val_map = Vec::with_capacity(callee.values.len());
        for (v_idx, lv) in callee.values.iter().enumerate() {
            if v_idx < module_values_len {
                val_map.push(v_idx);
            } else if let LlvmValueKind::FuncArg { arg_index, .. } = lv.kind {
                if let Some(&arg_val) = call_args.get(arg_index as usize) {
                    val_map.push(arg_val);
                } else {
                    let new_id = entry.values.len();
                    entry.values.push(lv.clone());
                    val_map.push(new_id);
                }
            } else {
                let new_id = entry.values.len();
                entry.values.push(lv.clone());
                val_map.push(new_id);
            }
        }

        let cont_bb = entry.blocks.len();
        entry.blocks.push(after);

        // Any Phi in existing blocks that listed `bb_idx` as predecessor now comes from `cont_bb`.
        for bb in &mut entry.blocks {
            for inst in bb {
                if let IrInstruction::Phi { incoming, .. } = inst {
                    for (_, pred_bb) in incoming {
                        if *pred_bb == bb_idx {
                            *pred_bb = cont_bb;
                        }
                    }
                }
            }
        }

        let callee_bb_base = entry.blocks.len();
        entry.blocks[bb_idx].push(IrInstruction::Br {
            target_bb: callee_bb_base,
        });

        let mut ret_incoming: Vec<(usize, usize)> = Vec::new();
        for (cbb_off, cbb) in callee.blocks.iter().enumerate() {
            let cur_bb = callee_bb_base + cbb_off;
            let mut remapped_bb = Vec::with_capacity(cbb.len());
            for cinst in cbb {
                remapped_bb.push(remap_inst(
                    cinst,
                    &val_map,
                    callee_bb_base,
                    cont_bb,
                    cur_bb,
                    &mut ret_incoming,
                ));
            }
            entry.blocks.push(remapped_bb);
        }

        if let Some(res_id) = call_res_id {
            if ret_incoming.len() == 1 {
                let ret_val = ret_incoming[0].0;
                for bb in &mut entry.blocks {
                    for inst in bb {
                        replace_val_in_inst(inst, res_id, ret_val);
                    }
                }
            } else if ret_incoming.len() > 1 {
                entry.blocks[cont_bb].insert(
                    0,
                    IrInstruction::Phi {
                        res_id,
                        ty: call_ret_ty,
                        incoming: ret_incoming,
                    },
                );
            }
        }
    }

    Err(AlError::parse(
        "shader::dxil",
        "DXIL helper inlining exceeded call depth / step limit (possible recursion)",
    ))
}
