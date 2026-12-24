//! Reducible control-flow structurization for DXIL -> SPIR-V 1.5 lowering.
//!
//! Converts reducible LLVM/DXIL CFGs into structured SPIR-V `OpSelectionMerge` and
//! `OpLoopMerge` constructs while preserving SSA dominance across blocks. Overlapping
//! acyclic sub-DAGs (such as short-circuit `a || b`) are emitted as loop-free forward
//! selection chains. Cross-block values are spilled to Function `OpVariable` slots only
//! when their defining SPIR-V block does not dominate a using block.

use super::*;
use std::collections::{BTreeMap, BTreeSet};

/// Dominance and natural-loop summary for a DXIL function CFG.
pub(super) struct CfgAnalysis {
    pub(super) n: usize,
    pub(super) rpo_pos: Vec<Option<usize>>,
    pub(super) succs: Vec<Vec<usize>>,
    dom_in: Vec<u32>,
    dom_out: Vec<u32>,
    pub(super) loops: BTreeMap<usize, NaturalLoop>,
}

/// Natural loop keyed by its dominating header block.
pub(super) struct NaturalLoop {
    pub(super) body: BTreeSet<usize>,
    /// Sorted unique blocks outside `body` targeted by loop-exit edges.
    pub(super) exits: Vec<usize>,
}

impl CfgAnalysis {
    /// Analyzes `blocks` from entry block `0`. Returns `None` if the CFG is irreducible
    /// or empty so the caller can fall back to the state-machine dispatcher.
    pub(super) fn analyze(blocks: &[Vec<IrInstruction>]) -> Option<Self> {
        let n = blocks.len();
        if n == 0 {
            return None;
        }
        let mut succs = vec![Vec::new(); n];
        for (i, blk) in blocks.iter().enumerate() {
            for s in block_successors(blk) {
                if s >= n {
                    return None;
                }
                if !succs[i].contains(&s) {
                    succs[i].push(s);
                }
            }
        }
        let (rpo_order, _reachable) = compute_block_rpo(blocks);
        let mut rpo_pos = vec![None; n];
        for (pos, &bb) in rpo_order.iter().enumerate() {
            rpo_pos[bb] = Some(pos);
        }
        let mut preds = vec![Vec::new(); n];
        for &u in &rpo_order {
            for &v in &succs[u] {
                if !preds[v].contains(&u) {
                    preds[v].push(u);
                }
            }
        }

        // Cooper-Harvey-Kennedy iterative dominator algorithm on RPO.
        let mut idom: Vec<Option<usize>> = vec![None; n];
        idom[0] = Some(0);
        let intersect = |mut b1: usize, mut b2: usize, idom: &[Option<usize>]| -> usize {
            while b1 != b2 {
                while rpo_pos[b1].unwrap_or(usize::MAX) > rpo_pos[b2].unwrap_or(usize::MAX) {
                    b1 = idom[b1].unwrap_or(0);
                }
                while rpo_pos[b2].unwrap_or(usize::MAX) > rpo_pos[b1].unwrap_or(usize::MAX) {
                    b2 = idom[b2].unwrap_or(0);
                }
            }
            b1
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &rpo_order {
                if b == 0 {
                    continue;
                }
                let mut new_idom: Option<usize> = None;
                for &p in &preds[b] {
                    if idom[p].is_some() {
                        new_idom = Some(match new_idom {
                            None => p,
                            Some(cur) => intersect(p, cur, &idom),
                        });
                    }
                }
                if new_idom.is_some() && new_idom != idom[b] {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }

        // Dominator tree Euler tour for O(1) dominance queries.
        let mut dom_children = vec![Vec::new(); n];
        for &b in &rpo_order {
            if b != 0 {
                if let Some(p) = idom[b] {
                    if p != b {
                        dom_children[p].push(b);
                    }
                }
            }
        }
        let mut dom_in = vec![0u32; n];
        let mut dom_out = vec![0u32; n];
        let mut timer = 1u32;
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        dom_in[0] = timer;
        timer += 1;
        while let Some((node, cursor)) = stack.last_mut() {
            if *cursor < dom_children[*node].len() {
                let ch = dom_children[*node][*cursor];
                *cursor += 1;
                dom_in[ch] = timer;
                timer += 1;
                stack.push((ch, 0));
            } else {
                dom_out[*node] = timer;
                timer += 1;
                stack.pop();
            }
        }

        let dominates = |a: usize, b: usize| -> bool {
            a < n && b < n && dom_in[a] > 0 && dom_in[a] <= dom_in[b] && dom_out[b] <= dom_out[a]
        };

        // Collect back-edges (u -> h where h dominates u) and natural loop bodies.
        let mut loop_latches: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &u in &rpo_order {
            for &h in &succs[u] {
                if dominates(h, u) {
                    loop_latches.entry(h).or_default().push(u);
                }
            }
        }

        let mut loops: BTreeMap<usize, NaturalLoop> = BTreeMap::new();
        for (h, latches) in loop_latches {
            let mut body = BTreeSet::new();
            body.insert(h);
            let mut work = Vec::new();
            for l in latches {
                if body.insert(l) {
                    work.push(l);
                }
            }
            while let Some(x) = work.pop() {
                for &p in &preds[x] {
                    if body.insert(p) {
                        work.push(p);
                    }
                }
            }
            // Check single-entry reducibility for this loop body.
            for &x in &body {
                if x == h {
                    continue;
                }
                for &p in &preds[x] {
                    if !body.contains(&p) {
                        return None;
                    }
                }
            }
            let mut exits_set = BTreeSet::new();
            for &u in &body {
                for &v in &succs[u] {
                    if !body.contains(&v) {
                        exits_set.insert(v);
                    }
                }
            }
            loops.insert(
                h,
                NaturalLoop {
                    body,
                    exits: exits_set.into_iter().collect(),
                },
            );
        }

        // Verify that removing dominating back-edges yields an acyclic graph (reducible CFG).
        let mut state = vec![0u8; n];
        let mut dfs: Vec<(usize, usize)> = vec![(0, 0)];
        state[0] = 1;
        while let Some((u, cursor)) = dfs.last_mut() {
            let cur_u = *u;
            if *cursor < succs[cur_u].len() {
                let v = succs[cur_u][*cursor];
                *cursor += 1;
                let is_back_edge =
                    dominates(v, cur_u) && loops.get(&v).is_some_and(|lp| lp.body.contains(&cur_u));
                if is_back_edge {
                    continue;
                }
                if state[v] == 1 {
                    return None;
                }
                if state[v] == 0 {
                    state[v] = 1;
                    dfs.push((v, 0));
                }
            } else {
                state[cur_u] = 2;
                dfs.pop();
            }
        }

        Some(Self {
            n,
            rpo_pos,
            succs,
            dom_in,
            dom_out,
            loops,
        })
    }

    pub(super) fn dominates(&self, a: usize, b: usize) -> bool {
        a < self.n
            && b < self.n
            && self.dom_in[a] > 0
            && self.dom_in[a] <= self.dom_in[b]
            && self.dom_out[b] <= self.dom_out[a]
    }
}

#[derive(Debug, Clone)]
pub(super) struct CfgRegion {
    pub(super) nodes: Vec<CfgNode>,
}

#[derive(Debug, Clone)]
pub(super) enum CfgNode {
    Block {
        bb: usize,
        end: CfgBlockEnd,
    },
    Loop {
        header: usize,
        /// When `Some`, the header ends in `CondBr` with one exit arm and one body arm.
        header_exit_cond: Option<HeaderLoopCond>,
        body: CfgRegion,
        exits: Vec<usize>,
        /// Edge actions executed after `loop_merge_lbl` when dispatching out of a multi-exit loop,
        /// or when a single-exit loop leaves via an enclosing exit.
        post_exit: LoopPostExit,
    },
    ForwardDag {
        entry: usize,
        items: Vec<ForwardItem>,
        merge_bb: Option<usize>,
        after_end: RegionEdge,
    },
}

#[derive(Debug, Clone)]
pub(super) struct HeaderLoopCond {
    pub(super) cond_val: usize,
    pub(super) body_target: usize,
    pub(super) exit_target: usize,
    pub(super) true_is_body: bool,
}

#[derive(Debug, Clone)]
pub(super) enum LoopPostExit {
    Return,
    SingleEdge(RegionEdge),
    MultiToExits(Vec<(usize, RegionEdge)>),
    MultiToForwardDag {
        exits: Vec<usize>,
        items: Vec<ForwardItem>,
        merge_bb: Option<usize>,
        after_end: RegionEdge,
    },
}

#[derive(Debug, Clone)]
pub(super) enum ForwardItem {
    Block {
        bb: usize,
        term: ForwardBlockTerm,
    },
    Loop {
        header: usize,
        header_exit_cond: Option<HeaderLoopCond>,
        body: CfgRegion,
        exits: Vec<usize>,
        exit_targets: Vec<(usize, ForwardTarget)>,
    },
}

#[derive(Debug, Clone)]
pub(super) enum ForwardBlockTerm {
    Return,
    Unreachable,
    Branch(ForwardTarget),
    CondBr {
        cond_val: usize,
        true_target: ForwardTarget,
        false_target: ForwardTarget,
    },
    Switch {
        cond_val: usize,
        default_target: ForwardTarget,
        cases: Vec<(u64, ForwardTarget)>,
    },
}

#[derive(Debug, Clone)]
pub(super) enum ForwardTarget {
    Item {
        from_bb: usize,
        to_bb: usize,
        item_idx: usize,
    },
    Done {
        from_bb: usize,
        to_bb: usize,
    },
    DirectRegionExit(RegionEdge),
}

#[derive(Debug, Clone)]
pub(super) enum CfgBlockEnd {
    Return,
    Unreachable,
    Fallthrough {
        from_bb: usize,
        to_bb: usize,
    },
    ExitEdge(RegionEdge),
    Selection {
        cond_val: usize,
        arms: Vec<SelectionArm>,
        cases: Option<(usize, Vec<(u64, usize)>)>, // None = CondBr(arm 0 = true, arm 1 = false); Some((default_arm_idx, vec![(lit, arm_idx)]))
        merge_bb: Option<usize>,
    },
    EarlyExitSelection {
        cond_val: usize,
        exit_is_true: bool,
        exit_arm: CfgRegion,
        cont_from_bb: usize,
        cont_bb: usize,
    },
}

#[derive(Debug, Clone)]
pub(super) struct SelectionArm {
    pub(super) from_bb: usize,
    pub(super) entry_bb: usize,
    pub(super) body: Option<CfgRegion>,
    pub(super) direct_exit: Option<RegionEdge>,
}

#[derive(Debug, Clone)]
pub(super) enum RegionEdge {
    ToStop {
        from_bb: usize,
        to_bb: usize,
    },
    LoopContinue {
        from_bb: usize,
        loop_header: usize,
    },
    LoopBreak {
        from_bb: usize,
        loop_header: usize,
        exit_bb: usize,
    },
    FallthroughToNext {
        from_bb: usize,
        to_bb: usize,
    },
}

const MAX_CFG_REGION_DEPTH: usize = 128;

struct RegionBuilder<'a> {
    analysis: &'a CfgAnalysis,
    blocks: &'a [Vec<IrInstruction>],
    depth_exceeded: std::cell::Cell<bool>,
}

impl<'a> RegionBuilder<'a> {
    fn classify_edge(
        &self,
        from_bb: usize,
        target_bb: usize,
        stop_bb: Option<usize>,
        active_loop: Option<usize>,
    ) -> Option<RegionEdge> {
        if let Some(h) = active_loop {
            if target_bb == h {
                return Some(RegionEdge::LoopContinue {
                    from_bb,
                    loop_header: h,
                });
            }
            if !self.analysis.loops[&h].body.contains(&target_bb) {
                return Some(RegionEdge::LoopBreak {
                    from_bb,
                    loop_header: h,
                    exit_bb: target_bb,
                });
            }
        }
        if Some(target_bb) == stop_bb {
            return Some(RegionEdge::ToStop {
                from_bb,
                to_bb: target_bb,
            });
        }
        None
    }

    fn is_outside(
        &self,
        target_bb: usize,
        stop_bb: Option<usize>,
        active_loop: Option<usize>,
    ) -> bool {
        if target_bb >= self.analysis.n || Some(target_bb) == stop_bb {
            return true;
        }
        if let Some(h) = active_loop {
            if target_bb == h || !self.analysis.loops[&h].body.contains(&target_bb) {
                return true;
            }
        }
        false
    }

    /// Collects DAG nodes reachable from `seeds` within the current region (stopping at `stop_bb`
    /// and loop boundaries), treating nested loops as single atomic nodes.
    fn collect_sub_dag(
        &self,
        seeds: &[usize],
        stop_bb: Option<usize>,
        active_loop: Option<usize>,
        skip_header_loop: Option<usize>,
    ) -> (Vec<usize>, BTreeSet<usize>) {
        let mut sub_set = BTreeSet::new();
        let mut stack = Vec::new();
        for &s in seeds {
            if s < self.analysis.n
                && (!self.is_outside(s, stop_bb, active_loop) || Some(s) == skip_header_loop)
                && sub_set.insert(s)
            {
                stack.push(s);
            }
        }
        while let Some(u) = stack.pop() {
            let is_inner_loop = self.analysis.loops.contains_key(&u)
                && Some(u) != active_loop
                && Some(u) != skip_header_loop;
            let nexts: &[usize] = if is_inner_loop {
                &self.analysis.loops[&u].exits
            } else {
                &self.analysis.succs[u]
            };
            for &v in nexts {
                if !self.is_outside(v, stop_bb, active_loop) && sub_set.insert(v) {
                    stack.push(v);
                }
            }
        }
        let mut topo: Vec<usize> = sub_set.iter().copied().collect();
        topo.sort_by_key(|&bb| self.analysis.rpo_pos[bb].unwrap_or(usize::MAX));
        (topo, sub_set)
    }

    /// Computes the immediate post-dominator of `entry` inside `topo` (stopping at exits / `stop_bb`).
    /// Returns `None` if paths diverge straight to `Ret` / `stop_bb` / loop exits without an earlier internal join.
    fn compute_dag_ipdom(
        &self,
        entry: usize,
        topo: &[usize],
        sub_set: &BTreeSet<usize>,
        active_loop: Option<usize>,
    ) -> Option<usize> {
        let v_exit = self.analysis.n;
        let mut pos_map: BTreeMap<usize, usize> = BTreeMap::new();
        // Reverse topological order positions: v_exit = 0, last in topo = 1, ..., entry = topo.len()
        pos_map.insert(v_exit, 0);
        for (idx, &bb) in topo.iter().rev().enumerate() {
            pos_map.insert(bb, idx + 1);
        }

        let mut ipdom: BTreeMap<usize, usize> = BTreeMap::new();
        ipdom.insert(v_exit, v_exit);

        let intersect = |mut a: usize, mut b: usize, ipdom: &BTreeMap<usize, usize>| -> usize {
            while a != b {
                while pos_map[&a] > pos_map[&b] {
                    a = ipdom[&a];
                }
                while pos_map[&b] > pos_map[&a] {
                    b = ipdom[&b];
                }
            }
            a
        };

        for &u in topo.iter().rev() {
            let is_inner_loop =
                self.analysis.loops.contains_key(&u) && Some(u) != active_loop && u != entry;
            let raw_succs: &[usize] = if is_inner_loop {
                &self.analysis.loops[&u].exits
            } else {
                &self.analysis.succs[u]
            };
            let mut mapped = Vec::new();
            for &v in raw_succs {
                let dst = if sub_set.contains(&v) { v } else { v_exit };
                if !mapped.contains(&dst) {
                    mapped.push(dst);
                }
            }
            if mapped.is_empty() {
                mapped.push(v_exit);
            }
            let mut cur_pdom: Option<usize> = None;
            for dst in mapped {
                if ipdom.contains_key(&dst) {
                    cur_pdom = Some(match cur_pdom {
                        None => dst,
                        Some(acc) => intersect(dst, acc, &ipdom),
                    });
                }
            }
            ipdom.insert(u, cur_pdom.unwrap_or(v_exit));
        }

        let res = ipdom.get(&entry).copied().unwrap_or(v_exit);
        if res == v_exit || res == entry {
            None
        } else {
            Some(res)
        }
    }

    fn collect_arm_until(
        &self,
        start: usize,
        stop_bb: Option<usize>,
        merge_bb: Option<usize>,
        active_loop: Option<usize>,
    ) -> BTreeSet<usize> {
        let mut set = BTreeSet::new();
        if Some(start) == merge_bb || self.is_outside(start, stop_bb, active_loop) {
            return set;
        }
        let mut stack = vec![start];
        set.insert(start);
        while let Some(u) = stack.pop() {
            let is_inner_loop = self.analysis.loops.contains_key(&u) && Some(u) != active_loop;
            let nexts: &[usize] = if is_inner_loop {
                &self.analysis.loops[&u].exits
            } else {
                &self.analysis.succs[u]
            };
            for &v in nexts {
                if Some(v) != merge_bb && !self.is_outside(v, stop_bb, active_loop) && set.insert(v)
                {
                    stack.push(v);
                }
            }
        }
        set
    }

    fn arm_can_reach_stop(
        &self,
        arm: &BTreeSet<usize>,
        entry: usize,
        stop_bb: Option<usize>,
        active_loop: Option<usize>,
    ) -> bool {
        let Some(s) = stop_bb else {
            return false;
        };
        if entry == s {
            return true;
        }
        for &u in arm {
            let is_inner_loop = self.analysis.loops.contains_key(&u) && Some(u) != active_loop;
            let nexts: &[usize] = if is_inner_loop {
                &self.analysis.loops[&u].exits
            } else {
                &self.analysis.succs[u]
            };
            if nexts.contains(&s) {
                return true;
            }
        }
        false
    }

    fn build_region(
        &self,
        entry: usize,
        stop_bb: Option<usize>,
        active_loop: Option<usize>,
        enter_loop_header_body: bool,
    ) -> CfgRegion {
        self.build_region_depth(entry, stop_bb, active_loop, enter_loop_header_body, 0)
    }

    fn build_region_depth(
        &self,
        entry: usize,
        stop_bb: Option<usize>,
        active_loop: Option<usize>,
        enter_loop_header_body: bool,
        depth: usize,
    ) -> CfgRegion {
        if depth >= MAX_CFG_REGION_DEPTH {
            self.depth_exceeded.set(true);
            return CfgRegion { nodes: Vec::new() };
        }
        let mut nodes = Vec::new();
        let mut cur_opt = Some(entry);
        let mut first_iter = true;

        while let Some(cur) = cur_opt {
            if self.depth_exceeded.get() {
                break;
            }
            if self.is_outside(cur, stop_bb, active_loop)
                && !(first_iter && enter_loop_header_body && Some(cur) == active_loop)
            {
                break;
            }
            let skip_loop_check = first_iter && enter_loop_header_body && Some(cur) == active_loop;
            first_iter = false;

            if !skip_loop_check
                && self.analysis.loops.contains_key(&cur)
                && Some(cur) != active_loop
            {
                let (loop_node, next_cur) =
                    self.build_loop_node(cur, stop_bb, active_loop, depth + 1);
                nodes.push(loop_node);
                cur_opt = next_cur;
                continue;
            }

            let term = self.blocks[cur].last();
            match term {
                None | Some(IrInstruction::Ret { .. }) => {
                    nodes.push(CfgNode::Block {
                        bb: cur,
                        end: CfgBlockEnd::Return,
                    });
                    cur_opt = None;
                }
                Some(IrInstruction::Unreachable) => {
                    nodes.push(CfgNode::Block {
                        bb: cur,
                        end: CfgBlockEnd::Unreachable,
                    });
                    cur_opt = None;
                }
                Some(IrInstruction::Br { target_bb }) => {
                    let target = *target_bb;
                    if let Some(edge) = self.classify_edge(cur, target, stop_bb, active_loop) {
                        nodes.push(CfgNode::Block {
                            bb: cur,
                            end: CfgBlockEnd::ExitEdge(edge),
                        });
                        cur_opt = None;
                    } else if self.analysis.dominates(cur, target) {
                        nodes.push(CfgNode::Block {
                            bb: cur,
                            end: CfgBlockEnd::Fallthrough {
                                from_bb: cur,
                                to_bb: target,
                            },
                        });
                        cur_opt = Some(target);
                    } else {
                        // Non-dominated intra-region branch: route as DAG from `cur`.
                        let (topo, sub_set) = self.collect_sub_dag(
                            &[cur],
                            stop_bb,
                            active_loop,
                            if skip_loop_check { active_loop } else { None },
                        );
                        let (fwd, next_cur) = self.build_forward_dag(
                            cur,
                            &topo,
                            &sub_set,
                            None,
                            stop_bb,
                            active_loop,
                            depth + 1,
                        );
                        nodes.push(fwd);
                        cur_opt = next_cur;
                    }
                }
                Some(IrInstruction::CondBr {
                    cond,
                    true_bb,
                    false_bb,
                }) => {
                    let t = *true_bb;
                    let f = *false_bb;
                    if t == f {
                        if let Some(edge) = self.classify_edge(cur, t, stop_bb, active_loop) {
                            nodes.push(CfgNode::Block {
                                bb: cur,
                                end: CfgBlockEnd::ExitEdge(edge),
                            });
                            cur_opt = None;
                        } else {
                            nodes.push(CfgNode::Block {
                                bb: cur,
                                end: CfgBlockEnd::Fallthrough {
                                    from_bb: cur,
                                    to_bb: t,
                                },
                            });
                            cur_opt = Some(t);
                        }
                        continue;
                    }

                    let (topo, sub_set) = self.collect_sub_dag(
                        &[cur],
                        stop_bb,
                        active_loop,
                        if skip_loop_check { active_loop } else { None },
                    );
                    let merge_bb = self.compute_dag_ipdom(cur, &topo, &sub_set, active_loop);
                    let arm_t = self.collect_arm_until(t, stop_bb, merge_bb, active_loop);
                    let arm_f = self.collect_arm_until(f, stop_bb, merge_bb, active_loop);
                    let disjoint = arm_t.is_disjoint(&arm_f);

                    if disjoint {
                        // Early-exit optimization when one arm never reaches `stop_bb` and the other stays in-region.
                        if merge_bb.is_none() {
                            let t_reaches_stop =
                                self.arm_can_reach_stop(&arm_t, t, stop_bb, active_loop);
                            let f_reaches_stop =
                                self.arm_can_reach_stop(&arm_f, f, stop_bb, active_loop);
                            let t_in_region = !self.is_outside(t, stop_bb, active_loop);
                            let f_in_region = !self.is_outside(f, stop_bb, active_loop);

                            if !t_reaches_stop && f_in_region {
                                let exit_arm = if t_in_region {
                                    self.build_region_depth(
                                        t,
                                        stop_bb,
                                        active_loop,
                                        false,
                                        depth + 1,
                                    )
                                } else {
                                    let Some(e) = self.classify_edge(cur, t, stop_bb, active_loop)
                                    else {
                                        self.depth_exceeded.set(true);
                                        break;
                                    };
                                    CfgRegion {
                                        nodes: vec![CfgNode::Block {
                                            bb: usize::MAX,
                                            end: CfgBlockEnd::ExitEdge(e),
                                        }],
                                    }
                                };
                                nodes.push(CfgNode::Block {
                                    bb: cur,
                                    end: CfgBlockEnd::EarlyExitSelection {
                                        cond_val: *cond,
                                        exit_is_true: true,
                                        exit_arm,
                                        cont_from_bb: cur,
                                        cont_bb: f,
                                    },
                                });
                                cur_opt = Some(f);
                                continue;
                            }
                            if !f_reaches_stop && t_in_region {
                                let exit_arm = if f_in_region {
                                    self.build_region_depth(
                                        f,
                                        stop_bb,
                                        active_loop,
                                        false,
                                        depth + 1,
                                    )
                                } else {
                                    let Some(e) = self.classify_edge(cur, f, stop_bb, active_loop)
                                    else {
                                        self.depth_exceeded.set(true);
                                        break;
                                    };
                                    CfgRegion {
                                        nodes: vec![CfgNode::Block {
                                            bb: usize::MAX,
                                            end: CfgBlockEnd::ExitEdge(e),
                                        }],
                                    }
                                };
                                nodes.push(CfgNode::Block {
                                    bb: cur,
                                    end: CfgBlockEnd::EarlyExitSelection {
                                        cond_val: *cond,
                                        exit_is_true: false,
                                        exit_arm,
                                        cont_from_bb: cur,
                                        cont_bb: t,
                                    },
                                });
                                cur_opt = Some(t);
                                continue;
                            }
                        }

                        let arm_stop = merge_bb.or(stop_bb);
                        let make_arm = |target_bb: usize| -> SelectionArm {
                            if Some(target_bb) == merge_bb {
                                SelectionArm {
                                    from_bb: cur,
                                    entry_bb: target_bb,
                                    body: None,
                                    direct_exit: Some(RegionEdge::ToStop {
                                        from_bb: cur,
                                        to_bb: target_bb,
                                    }),
                                }
                            } else if let Some(edge) =
                                self.classify_edge(cur, target_bb, stop_bb, active_loop)
                            {
                                SelectionArm {
                                    from_bb: cur,
                                    entry_bb: target_bb,
                                    body: None,
                                    direct_exit: Some(edge),
                                }
                            } else {
                                let reg = self.build_region_depth(
                                    target_bb,
                                    arm_stop,
                                    active_loop,
                                    false,
                                    depth + 1,
                                );
                                SelectionArm {
                                    from_bb: cur,
                                    entry_bb: target_bb,
                                    body: Some(reg),
                                    direct_exit: None,
                                }
                            }
                        };
                        let arms = vec![make_arm(t), make_arm(f)];
                        nodes.push(CfgNode::Block {
                            bb: cur,
                            end: CfgBlockEnd::Selection {
                                cond_val: *cond,
                                arms,
                                cases: None,
                                merge_bb,
                            },
                        });
                        cur_opt = merge_bb;
                    } else {
                        let (fwd, next_cur) = self.build_forward_dag(
                            cur,
                            &topo,
                            &sub_set,
                            merge_bb,
                            stop_bb,
                            active_loop,
                            depth + 1,
                        );
                        nodes.push(fwd);
                        cur_opt = next_cur;
                    }
                }
                Some(IrInstruction::Switch {
                    cond,
                    default_bb,
                    cases,
                }) => {
                    let def_bb = *default_bb;
                    let mut unique_targets = vec![def_bb];
                    for &(_, tb) in cases {
                        if !unique_targets.contains(&tb) {
                            unique_targets.push(tb);
                        }
                    }
                    if unique_targets.len() == 1 {
                        if let Some(edge) = self.classify_edge(cur, def_bb, stop_bb, active_loop) {
                            nodes.push(CfgNode::Block {
                                bb: cur,
                                end: CfgBlockEnd::ExitEdge(edge),
                            });
                            cur_opt = None;
                        } else {
                            nodes.push(CfgNode::Block {
                                bb: cur,
                                end: CfgBlockEnd::Fallthrough {
                                    from_bb: cur,
                                    to_bb: def_bb,
                                },
                            });
                            cur_opt = Some(def_bb);
                        }
                        continue;
                    }

                    let (topo, sub_set) = self.collect_sub_dag(
                        &[cur],
                        stop_bb,
                        active_loop,
                        if skip_loop_check { active_loop } else { None },
                    );
                    let merge_bb = self.compute_dag_ipdom(cur, &topo, &sub_set, active_loop);
                    let arm_sets: Vec<BTreeSet<usize>> = unique_targets
                        .iter()
                        .map(|&s| self.collect_arm_until(s, stop_bb, merge_bb, active_loop))
                        .collect();
                    let mut disjoint = true;
                    for i in 0..arm_sets.len() {
                        for j in (i + 1)..arm_sets.len() {
                            if !arm_sets[i].is_disjoint(&arm_sets[j]) {
                                disjoint = false;
                                break;
                            }
                        }
                    }
                    if disjoint {
                        let arm_stop = merge_bb.or(stop_bb);
                        let arms: Vec<SelectionArm> = unique_targets
                            .iter()
                            .map(|&target_bb| {
                                if Some(target_bb) == merge_bb {
                                    SelectionArm {
                                        from_bb: cur,
                                        entry_bb: target_bb,
                                        body: None,
                                        direct_exit: Some(RegionEdge::ToStop {
                                            from_bb: cur,
                                            to_bb: target_bb,
                                        }),
                                    }
                                } else if let Some(edge) =
                                    self.classify_edge(cur, target_bb, stop_bb, active_loop)
                                {
                                    SelectionArm {
                                        from_bb: cur,
                                        entry_bb: target_bb,
                                        body: None,
                                        direct_exit: Some(edge),
                                    }
                                } else {
                                    let reg = self.build_region_depth(
                                        target_bb,
                                        arm_stop,
                                        active_loop,
                                        false,
                                        depth + 1,
                                    );
                                    SelectionArm {
                                        from_bb: cur,
                                        entry_bb: target_bb,
                                        body: Some(reg),
                                        direct_exit: None,
                                    }
                                }
                            })
                            .collect();
                        let mapped_cases: Vec<(u64, usize)> = cases
                            .iter()
                            .map(|&(lit, tb)| {
                                let idx = unique_targets.iter().position(|&x| x == tb).unwrap_or(0);
                                (lit, idx)
                            })
                            .collect();
                        nodes.push(CfgNode::Block {
                            bb: cur,
                            end: CfgBlockEnd::Selection {
                                cond_val: *cond,
                                arms,
                                cases: Some((0, mapped_cases)),
                                merge_bb,
                            },
                        });
                        cur_opt = merge_bb;
                    } else {
                        let (fwd, next_cur) = self.build_forward_dag(
                            cur,
                            &topo,
                            &sub_set,
                            merge_bb,
                            stop_bb,
                            active_loop,
                            depth + 1,
                        );
                        nodes.push(fwd);
                        cur_opt = next_cur;
                    }
                }
                _ => {
                    nodes.push(CfgNode::Block {
                        bb: cur,
                        end: CfgBlockEnd::Return,
                    });
                    cur_opt = None;
                }
            }
        }

        CfgRegion { nodes }
    }

    fn build_loop_core(
        &self,
        header: usize,
        depth: usize,
    ) -> (Option<HeaderLoopCond>, CfgRegion, Vec<usize>) {
        let lp = &self.analysis.loops[&header];
        let header_exit_cond = match self.blocks[header].last() {
            Some(IrInstruction::CondBr {
                cond,
                true_bb,
                false_bb,
            }) => {
                let t_in = lp.body.contains(true_bb);
                let f_in = lp.body.contains(false_bb);
                if t_in && !f_in {
                    Some(HeaderLoopCond {
                        cond_val: *cond,
                        body_target: *true_bb,
                        exit_target: *false_bb,
                        true_is_body: true,
                    })
                } else if f_in && !t_in {
                    Some(HeaderLoopCond {
                        cond_val: *cond,
                        body_target: *false_bb,
                        exit_target: *true_bb,
                        true_is_body: false,
                    })
                } else {
                    None
                }
            }
            _ => None,
        };

        let body = if let Some(ref hcond) = header_exit_cond {
            if hcond.body_target == header {
                CfgRegion {
                    nodes: vec![CfgNode::Block {
                        bb: usize::MAX,
                        end: CfgBlockEnd::ExitEdge(RegionEdge::LoopContinue {
                            from_bb: header,
                            loop_header: header,
                        }),
                    }],
                }
            } else {
                self.build_region_depth(hcond.body_target, None, Some(header), false, depth + 1)
            }
        } else {
            self.build_region_depth(header, None, Some(header), true, depth + 1)
        };

        (header_exit_cond, body, lp.exits.clone())
    }

    fn build_loop_node(
        &self,
        header: usize,
        stop_bb: Option<usize>,
        active_loop: Option<usize>,
        depth: usize,
    ) -> (CfgNode, Option<usize>) {
        let (header_exit_cond, body, exits) = self.build_loop_core(header, depth);

        let (post_exit, next_cur) = if exits.is_empty() {
            (LoopPostExit::Return, None)
        } else if exits.len() == 1 {
            let e = exits[0];
            if let Some(edge) = self.classify_edge(usize::MAX, e, stop_bb, active_loop) {
                (LoopPostExit::SingleEdge(edge), None)
            } else {
                (
                    LoopPostExit::SingleEdge(RegionEdge::FallthroughToNext {
                        from_bb: usize::MAX,
                        to_bb: e,
                    }),
                    Some(e),
                )
            }
        } else {
            let all_outside = exits
                .iter()
                .all(|&e| self.is_outside(e, stop_bb, active_loop));
            if all_outside {
                let edges = exits
                    .iter()
                    .filter_map(|&e| {
                        let edge = self.classify_edge(usize::MAX, e, stop_bb, active_loop)?;
                        Some((e, edge))
                    })
                    .collect();
                (LoopPostExit::MultiToExits(edges), None)
            } else {
                let in_seeds: Vec<usize> = exits
                    .iter()
                    .copied()
                    .filter(|&e| !self.is_outside(e, stop_bb, active_loop))
                    .collect();
                let (topo, sub_set) = self.collect_sub_dag(&in_seeds, stop_bb, active_loop, None);
                let merge_bb = self.find_common_post_dom(&in_seeds, &topo, &sub_set, active_loop);
                let dag_items =
                    self.collect_forward_items(&topo, merge_bb, stop_bb, active_loop, depth + 1);
                let after_end = if let Some(m) = merge_bb {
                    RegionEdge::FallthroughToNext {
                        from_bb: usize::MAX,
                        to_bb: m,
                    }
                } else if let Some(s) = stop_bb {
                    RegionEdge::ToStop {
                        from_bb: usize::MAX,
                        to_bb: s,
                    }
                } else {
                    RegionEdge::FallthroughToNext {
                        from_bb: usize::MAX,
                        to_bb: usize::MAX,
                    }
                };
                (
                    LoopPostExit::MultiToForwardDag {
                        exits: exits.clone(),
                        items: dag_items,
                        merge_bb,
                        after_end,
                    },
                    merge_bb,
                )
            }
        };

        (
            CfgNode::Loop {
                header,
                header_exit_cond,
                body,
                exits,
                post_exit,
            },
            next_cur,
        )
    }

    fn find_common_post_dom(
        &self,
        seeds: &[usize],
        topo: &[usize],
        sub_set: &BTreeSet<usize>,
        active_loop: Option<usize>,
    ) -> Option<usize> {
        if seeds.is_empty() {
            return None;
        }
        let v_exit = self.analysis.n;
        let mut pos_map: BTreeMap<usize, usize> = BTreeMap::new();
        pos_map.insert(v_exit, 0);
        for (idx, &bb) in topo.iter().rev().enumerate() {
            pos_map.insert(bb, idx + 1);
        }
        let mut ipdom: BTreeMap<usize, usize> = BTreeMap::new();
        ipdom.insert(v_exit, v_exit);
        let intersect = |mut a: usize, mut b: usize, ipdom: &BTreeMap<usize, usize>| -> usize {
            while a != b {
                while pos_map[&a] > pos_map[&b] {
                    a = ipdom[&a];
                }
                while pos_map[&b] > pos_map[&a] {
                    b = ipdom[&b];
                }
            }
            a
        };
        for &u in topo.iter().rev() {
            let is_inner_loop = self.analysis.loops.contains_key(&u) && Some(u) != active_loop;
            let raw_succs: &[usize] = if is_inner_loop {
                &self.analysis.loops[&u].exits
            } else {
                &self.analysis.succs[u]
            };
            let mut mapped = Vec::new();
            for &v in raw_succs {
                let dst = if sub_set.contains(&v) { v } else { v_exit };
                if !mapped.contains(&dst) {
                    mapped.push(dst);
                }
            }
            if mapped.is_empty() {
                mapped.push(v_exit);
            }
            let mut cur_pdom: Option<usize> = None;
            for dst in mapped {
                if ipdom.contains_key(&dst) {
                    cur_pdom = Some(match cur_pdom {
                        None => dst,
                        Some(acc) => intersect(dst, acc, &ipdom),
                    });
                }
            }
            ipdom.insert(u, cur_pdom.unwrap_or(v_exit));
        }
        let mut common = None;
        for &s in seeds {
            let p = ipdom.get(&s).copied().unwrap_or(v_exit);
            common = Some(match common {
                None => p,
                Some(acc) => intersect(p, acc, &ipdom),
            });
        }
        match common {
            Some(v) if v < v_exit => Some(v),
            _ => None,
        }
    }

    fn collect_forward_items(
        &self,
        topo: &[usize],
        merge_bb: Option<usize>,
        stop_bb: Option<usize>,
        active_loop: Option<usize>,
        depth: usize,
    ) -> Vec<ForwardItem> {
        if depth >= MAX_CFG_REGION_DEPTH {
            self.depth_exceeded.set(true);
            return Vec::new();
        }
        // Keep only blocks in `topo` that appear before `merge_bb` (cannot be dominated by `merge_bb`).
        let mut item_bbs: Vec<usize> = Vec::new();
        for &bb in topo {
            if Some(bb) == merge_bb {
                continue;
            }
            if let Some(m) = merge_bb {
                if self.analysis.dominates(m, bb) {
                    continue;
                }
            }
            item_bbs.push(bb);
        }
        let mut bb_to_idx: BTreeMap<usize, usize> = BTreeMap::new();
        for (idx, &bb) in item_bbs.iter().enumerate() {
            bb_to_idx.insert(bb, idx);
        }
        let map_target = |from_bb: usize, to_bb: usize| -> ForwardTarget {
            if let Some(&item_idx) = bb_to_idx.get(&to_bb) {
                ForwardTarget::Item {
                    from_bb,
                    to_bb,
                    item_idx,
                }
            } else if Some(to_bb) == merge_bb || Some(to_bb) == stop_bb {
                ForwardTarget::Done { from_bb, to_bb }
            } else if let Some(edge) = self.classify_edge(from_bb, to_bb, stop_bb, active_loop) {
                ForwardTarget::DirectRegionExit(edge)
            } else {
                ForwardTarget::Done { from_bb, to_bb }
            }
        };

        let mut items = Vec::with_capacity(item_bbs.len());
        for &bb in &item_bbs {
            if self.analysis.loops.contains_key(&bb) && Some(bb) != active_loop {
                let (hcond, body, exits) = self.build_loop_core(bb, depth + 1);
                let exit_targets = exits
                    .iter()
                    .map(|&e| (e, map_target(usize::MAX, e)))
                    .collect();
                items.push(ForwardItem::Loop {
                    header: bb,
                    header_exit_cond: hcond,
                    body,
                    exits,
                    exit_targets,
                });
            } else {
                let term = match self.blocks[bb].last() {
                    None | Some(IrInstruction::Ret { .. }) => ForwardBlockTerm::Return,
                    Some(IrInstruction::Unreachable) => ForwardBlockTerm::Unreachable,
                    Some(IrInstruction::Br { target_bb }) => {
                        ForwardBlockTerm::Branch(map_target(bb, *target_bb))
                    }
                    Some(IrInstruction::CondBr {
                        cond,
                        true_bb,
                        false_bb,
                    }) => ForwardBlockTerm::CondBr {
                        cond_val: *cond,
                        true_target: map_target(bb, *true_bb),
                        false_target: map_target(bb, *false_bb),
                    },
                    Some(IrInstruction::Switch {
                        cond,
                        default_bb,
                        cases,
                    }) => ForwardBlockTerm::Switch {
                        cond_val: *cond,
                        default_target: map_target(bb, *default_bb),
                        cases: cases
                            .iter()
                            .map(|&(lit, tb)| (lit, map_target(bb, tb)))
                            .collect(),
                    },
                    _ => ForwardBlockTerm::Return,
                };
                items.push(ForwardItem::Block { bb, term });
            }
        }
        items
    }

    #[allow(clippy::too_many_arguments)]
    fn build_forward_dag(
        &self,
        entry: usize,
        topo: &[usize],
        sub_set: &BTreeSet<usize>,
        merge_bb: Option<usize>,
        stop_bb: Option<usize>,
        active_loop: Option<usize>,
        depth: usize,
    ) -> (CfgNode, Option<usize>) {
        let _ = sub_set;
        let items = self.collect_forward_items(topo, merge_bb, stop_bb, active_loop, depth);
        let after_end = if let Some(m) = merge_bb {
            RegionEdge::FallthroughToNext {
                from_bb: entry,
                to_bb: m,
            }
        } else if let Some(s) = stop_bb {
            RegionEdge::ToStop {
                from_bb: entry,
                to_bb: s,
            }
        } else {
            RegionEdge::FallthroughToNext {
                from_bb: entry,
                to_bb: usize::MAX,
            }
        };
        (
            CfgNode::ForwardDag {
                entry,
                items,
                merge_bb,
                after_end,
            },
            merge_bb,
        )
    }
}

/// Computes the exact set of SSA values that cross a non-dominating boundary in `region`
/// and therefore must be spilled to Function `OpVariable` slots.
struct SpillCollector<'a> {
    blocks: &'a [Vec<IrInstruction>],
    phi_stores: &'a PhiEdgeMap,
    def_bb: BTreeMap<usize, usize>,
    gep_defs: BTreeMap<usize, (usize, Vec<usize>)>,
    handle_deps: BTreeMap<usize, Vec<usize>>,
    needed_spills: BTreeSet<usize>,
}

impl<'a> SpillCollector<'a> {
    fn new(blocks: &'a [Vec<IrInstruction>], phi_stores: &'a PhiEdgeMap) -> Self {
        let mut def_bb = BTreeMap::new();
        let mut gep_defs = BTreeMap::new();
        let mut handle_deps = BTreeMap::new();
        for (bb_idx, blk) in blocks.iter().enumerate() {
            for inst in blk {
                if let Some(res_id) = ir_inst_def_id(inst) {
                    def_bb.insert(res_id, bb_idx);
                }
                match inst {
                    IrInstruction::Gep {
                        res_id,
                        base,
                        indices,
                        ..
                    } => {
                        gep_defs.insert(*res_id, (*base, indices.clone()));
                    }
                    IrInstruction::Call {
                        res_id: Some(rid),
                        callee_name,
                        args,
                        ..
                    } if callee_name.starts_with("dx.op.createHandle")
                        || callee_name.starts_with("dx.op.annotateHandle") =>
                    {
                        handle_deps.insert(*rid, args.clone());
                    }
                    _ => {}
                }
            }
        }
        Self {
            blocks,
            phi_stores,
            def_bb,
            gep_defs,
            handle_deps,
            needed_spills: BTreeSet::new(),
        }
    }

    fn mark_use(&mut self, val_id: usize, cur_bb: usize, dom_set: &BTreeSet<usize>) {
        let mut stack = vec![val_id];
        let mut seen = BTreeSet::new();
        while let Some(vid) = stack.pop() {
            if !seen.insert(vid) {
                continue;
            }
            let Some(&dbb) = self.def_bb.get(&vid) else {
                continue;
            };
            if dbb == cur_bb || dom_set.contains(&dbb) {
                continue;
            }
            if let Some((base, indices)) = self.gep_defs.get(&vid) {
                stack.push(*base);
                stack.extend_from_slice(indices);
            }
            if let Some(deps) = self.handle_deps.get(&vid) {
                for &d in deps {
                    stack.push(d);
                }
            }
            if !self.handle_deps.contains_key(&vid) {
                self.needed_spills.insert(vid);
            }
        }
    }

    fn check_block_body(&mut self, bb: usize, dom_set: &BTreeSet<usize>) {
        if bb >= self.blocks.len() {
            return;
        }
        let mut ops = Vec::new();
        for inst in &self.blocks[bb] {
            if matches!(
                inst,
                IrInstruction::Phi { .. }
                    | IrInstruction::Br { .. }
                    | IrInstruction::CondBr { .. }
                    | IrInstruction::Switch { .. }
                    | IrInstruction::Ret { .. }
                    | IrInstruction::Unreachable
            ) {
                continue;
            }
            ops.clear();
            ir_inst_operand_ids(inst, &mut ops);
            for &op in &ops {
                self.mark_use(op, bb, dom_set);
            }
        }
        // Check terminator operands too.
        if let Some(term) = self.blocks[bb].last() {
            ops.clear();
            ir_inst_operand_ids(term, &mut ops);
            for &op in &ops {
                self.mark_use(op, bb, dom_set);
            }
        }
    }

    fn check_edge(&mut self, from_bb: usize, to_bb: usize, dom_set: &BTreeSet<usize>) {
        if let Some(entries) = self.phi_stores.get(&(from_bb, to_bb)) {
            for &(_, _, val_id) in entries {
                self.mark_use(val_id, from_bb, dom_set);
            }
        }
    }

    fn check_region_edge(&mut self, edge: &RegionEdge, dom_set: &BTreeSet<usize>) {
        match edge {
            RegionEdge::ToStop { from_bb, to_bb }
            | RegionEdge::FallthroughToNext { from_bb, to_bb } => {
                self.check_edge(*from_bb, *to_bb, dom_set);
            }
            RegionEdge::LoopContinue {
                from_bb,
                loop_header,
            } => {
                self.check_edge(*from_bb, *loop_header, dom_set);
            }
            RegionEdge::LoopBreak {
                from_bb, exit_bb, ..
            } => {
                self.check_edge(*from_bb, *exit_bb, dom_set);
            }
        }
    }

    fn visit_region(&mut self, reg: &CfgRegion, dom_set: &mut BTreeSet<usize>) {
        for node in &reg.nodes {
            match node {
                CfgNode::Block { bb, end } => {
                    if *bb < self.blocks.len() {
                        self.check_block_body(*bb, dom_set);
                    }
                    let mut dom_with_bb = dom_set.clone();
                    if *bb < self.blocks.len() {
                        dom_with_bb.insert(*bb);
                    }
                    match end {
                        CfgBlockEnd::Return | CfgBlockEnd::Unreachable => {}
                        CfgBlockEnd::Fallthrough { from_bb, to_bb } => {
                            self.check_edge(*from_bb, *to_bb, &dom_with_bb);
                            if *bb < self.blocks.len() {
                                dom_set.insert(*bb);
                            }
                        }
                        CfgBlockEnd::ExitEdge(edge) => {
                            self.check_region_edge(edge, &dom_with_bb);
                        }
                        CfgBlockEnd::Selection { arms, .. } => {
                            for arm in arms {
                                self.check_edge(arm.from_bb, arm.entry_bb, &dom_with_bb);
                                if let Some(ref body) = arm.body {
                                    let mut arm_dom = dom_with_bb.clone();
                                    self.visit_region(body, &mut arm_dom);
                                }
                                if let Some(ref edge) = arm.direct_exit {
                                    self.check_region_edge(edge, &dom_with_bb);
                                }
                            }
                            if *bb < self.blocks.len() {
                                dom_set.insert(*bb);
                            }
                        }
                        CfgBlockEnd::EarlyExitSelection {
                            exit_arm,
                            cont_from_bb,
                            cont_bb,
                            ..
                        } => {
                            let mut arm_dom = dom_with_bb.clone();
                            self.visit_region(exit_arm, &mut arm_dom);
                            self.check_edge(*cont_from_bb, *cont_bb, &dom_with_bb);
                            if *bb < self.blocks.len() {
                                dom_set.insert(*bb);
                            }
                        }
                    }
                }
                CfgNode::Loop {
                    header,
                    header_exit_cond,
                    body,
                    post_exit,
                    ..
                } => {
                    self.check_block_body(*header, dom_set);
                    dom_set.insert(*header);
                    if let Some(hcond) = header_exit_cond {
                        self.check_edge(*header, hcond.body_target, dom_set);
                        self.check_edge(*header, hcond.exit_target, dom_set);
                    }
                    let mut body_dom = dom_set.clone();
                    self.visit_region(body, &mut body_dom);
                    match post_exit {
                        LoopPostExit::Return => {}
                        LoopPostExit::SingleEdge(edge) => self.check_region_edge(edge, dom_set),
                        LoopPostExit::MultiToExits(edges) => {
                            for (_, edge) in edges {
                                self.check_region_edge(edge, dom_set);
                            }
                        }
                        LoopPostExit::MultiToForwardDag { items, .. } => {
                            self.visit_forward_items(items, dom_set, false);
                        }
                    }
                }
                CfgNode::ForwardDag { items, .. } => {
                    self.visit_forward_items(items, dom_set, true);
                }
            }
        }
    }

    fn visit_forward_items(
        &mut self,
        items: &[ForwardItem],
        dom_set: &mut BTreeSet<usize>,
        entry_dominates: bool,
    ) {
        for (idx, item) in items.iter().enumerate() {
            let mut local_dom = dom_set.clone();
            match item {
                ForwardItem::Block { bb, term } => {
                    self.check_block_body(*bb, &local_dom);
                    local_dom.insert(*bb);
                    let mut check_ft = |ft: &ForwardTarget| match ft {
                        ForwardTarget::Item { from_bb, to_bb, .. }
                        | ForwardTarget::Done { from_bb, to_bb } => {
                            self.check_edge(*from_bb, *to_bb, &local_dom);
                        }
                        ForwardTarget::DirectRegionExit(edge) => {
                            self.check_region_edge(edge, &local_dom);
                        }
                    };
                    match term {
                        ForwardBlockTerm::Return | ForwardBlockTerm::Unreachable => {}
                        ForwardBlockTerm::Branch(t) => check_ft(t),
                        ForwardBlockTerm::CondBr {
                            true_target,
                            false_target,
                            ..
                        } => {
                            check_ft(true_target);
                            check_ft(false_target);
                        }
                        ForwardBlockTerm::Switch {
                            default_target,
                            cases,
                            ..
                        } => {
                            check_ft(default_target);
                            for (_, t) in cases {
                                check_ft(t);
                            }
                        }
                    }
                    if idx == 0 && entry_dominates {
                        dom_set.insert(*bb);
                    }
                }
                ForwardItem::Loop {
                    header,
                    header_exit_cond,
                    body,
                    ..
                } => {
                    self.check_block_body(*header, &local_dom);
                    local_dom.insert(*header);
                    if let Some(hcond) = header_exit_cond {
                        self.check_edge(*header, hcond.body_target, &local_dom);
                        self.check_edge(*header, hcond.exit_target, &local_dom);
                    }
                    let mut body_dom = local_dom.clone();
                    self.visit_region(body, &mut body_dom);
                    if idx == 0 && entry_dominates {
                        dom_set.insert(*header);
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct LoopEmitCtx {
    cont_lbl: u32,
    merge_lbl: u32,
    exit_var: Option<u32>,
    exits_len: usize,
}

impl<'a> DxilSpirvCtx<'a> {
    /// Attempts to emit a reducible multi-block DXIL function using structured
    /// `OpSelectionMerge` and `OpLoopMerge` constructs. Returns `Ok(false)` when
    /// the CFG is irreducible so the caller can fall back to the state machine.
    pub(super) fn try_emit_structured_cfg(
        &mut self,
        blocks: &[Vec<IrInstruction>],
        func_values: &[LlvmValue],
        phi_stores: &PhiEdgeMap,
    ) -> Result<bool, AlError> {
        let Some(analysis) = CfgAnalysis::analyze(blocks) else {
            return Ok(false);
        };
        let builder = RegionBuilder {
            analysis: &analysis,
            blocks,
            depth_exceeded: std::cell::Cell::new(false),
        };
        let root = builder.build_region(0, None, None, false);
        if builder.depth_exceeded.get() {
            return Ok(false);
        }

        let mut collector = SpillCollector::new(blocks, phi_stores);
        let mut init_dom = BTreeSet::new();
        collector.visit_region(&root, &mut init_dom);

        self.active_spill_set = collector.needed_spills;
        self.active_gep_defs = collector.gep_defs;
        self.active_spilled_slots.clear();
        self.cur_def_blocks.clear();
        self.cur_block_reloads.clear();

        let mut loop_stack: Vec<(usize, LoopEmitCtx)> = Vec::new();
        self.emit_cfg_region(
            &analysis,
            blocks,
            func_values,
            phi_stores,
            &root,
            None,
            &mut loop_stack,
        )?;
        self.active_spill_set.clear();
        self.active_gep_defs.clear();
        self.active_spilled_slots.clear();
        self.cur_block_reloads.clear();
        Ok(true)
    }

    fn emit_block_non_terminators(
        &mut self,
        bb_idx: usize,
        blk: &[IrInstruction],
        func_values: &[LlvmValue],
    ) -> Result<(), AlError> {
        self.cur_bb = bb_idx;
        self.cur_block_reloads.clear();
        self.block_terminated = false;
        for inst in blk {
            match inst {
                IrInstruction::Phi { res_id, .. } => {
                    let (var_id, spv_ty) = self.phi_vars[res_id];
                    let loaded = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[spv_ty, loaded, var_id]);
                    self.val_map.insert(
                        *res_id,
                        DxilLoweredVal::Scalar {
                            spv_id: loaded,
                            spv_ty,
                        },
                    );
                    self.cur_def_blocks.insert(*res_id, bb_idx);
                }
                IrInstruction::Br { .. }
                | IrInstruction::CondBr { .. }
                | IrInstruction::Switch { .. }
                | IrInstruction::Ret { .. }
                | IrInstruction::Unreachable => {}
                other => {
                    self.emit_non_terminator_inst(other, func_values)?;
                }
            }
            if let Some(res_id) = ir_inst_def_id(inst) {
                self.cur_def_blocks.insert(res_id, bb_idx);
                if self.active_spill_set.contains(&res_id) {
                    if let Some(val) = self.val_map.get(&res_id).cloned() {
                        let gep_def = self.active_gep_defs.get(&res_id).cloned();
                        let slot = self.spill_val_to_slot(&val, gep_def);
                        self.active_spilled_slots.insert(res_id, slot);
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_region_edge_jump(
        &mut self,
        edge: &RegionEdge,
        func_values: &[LlvmValue],
        phi_stores: &PhiEdgeMap,
        stop_lbl: Option<u32>,
        loop_stack: &[(usize, LoopEmitCtx)],
    ) {
        match edge {
            RegionEdge::ToStop { from_bb, to_bb } => {
                if *from_bb < self.bb_labels.len() && *to_bb < self.bb_labels.len() {
                    self.emit_phi_stores_for_edge(*from_bb, *to_bb, func_values, phi_stores);
                }
                if let Some(lbl) = stop_lbl {
                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[lbl]);
                } else if *to_bb < self.bb_labels.len() {
                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[self.bb_labels[*to_bb]]);
                }
            }
            RegionEdge::LoopContinue {
                from_bb,
                loop_header,
            } => {
                if *from_bb < self.bb_labels.len() {
                    self.emit_phi_stores_for_edge(*from_bb, *loop_header, func_values, phi_stores);
                }
                let cont_lbl = loop_stack
                    .iter()
                    .rev()
                    .find(|(h, _)| *h == *loop_header)
                    .map(|(_, c)| c.cont_lbl)
                    .unwrap_or(self.bb_labels[*loop_header]);
                SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[cont_lbl]);
            }
            RegionEdge::LoopBreak {
                from_bb,
                loop_header,
                exit_bb,
            } => {
                if *from_bb < self.bb_labels.len() {
                    self.emit_phi_stores_for_edge(*from_bb, *exit_bb, func_values, phi_stores);
                }
                if let Some((_, ctx)) = loop_stack.iter().rev().find(|(h, _)| *h == *loop_header) {
                    if let Some(ev) = ctx.exit_var {
                        let _ = ctx.exits_len;
                        // Exit index resolved via loop's exit list stored in exit_var_map at loop emission.
                        if let Some(&idx) = self.loop_exit_indices.get(&(*loop_header, *exit_bb)) {
                            let c_idx = self.const_u32(idx as u32);
                            SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[ev, c_idx]);
                        }
                    }
                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[ctx.merge_lbl]);
                }
            }
            RegionEdge::FallthroughToNext { from_bb, to_bb } => {
                if *from_bb < self.bb_labels.len() && *to_bb < self.bb_labels.len() {
                    self.emit_phi_stores_for_edge(*from_bb, *to_bb, func_values, phi_stores);
                }
                if *to_bb < self.bb_labels.len() {
                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[self.bb_labels[*to_bb]]);
                }
            }
        }
    }

    fn emit_return_seq(&mut self) {
        if !matches!(self.module.stage, ShaderStage::Geometry | ShaderStage::Mesh) {
            self.flush_output_shadows();
        }
        SpvEmitter::inst(&mut self.spv.body, OP_RETURN, &[]);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_cfg_region(
        &mut self,
        analysis: &CfgAnalysis,
        blocks: &[Vec<IrInstruction>],
        func_values: &[LlvmValue],
        phi_stores: &PhiEdgeMap,
        region: &CfgRegion,
        stop_lbl: Option<u32>,
        loop_stack: &mut Vec<(usize, LoopEmitCtx)>,
    ) -> Result<(), AlError> {
        for node in &region.nodes {
            match node {
                CfgNode::Block { bb, end } => {
                    if *bb < blocks.len() {
                        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[self.bb_labels[*bb]]);
                        self.emit_block_non_terminators(*bb, &blocks[*bb], func_values)?;
                    }
                    if self.block_terminated {
                        continue;
                    }
                    match end {
                        CfgBlockEnd::Return | CfgBlockEnd::Unreachable => {
                            self.emit_return_seq();
                        }
                        CfgBlockEnd::Fallthrough { from_bb, to_bb } => {
                            self.emit_phi_stores_for_edge(
                                *from_bb,
                                *to_bb,
                                func_values,
                                phi_stores,
                            );
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_BRANCH,
                                &[self.bb_labels[*to_bb]],
                            );
                        }
                        CfgBlockEnd::ExitEdge(edge) => {
                            self.emit_region_edge_jump(
                                edge,
                                func_values,
                                phi_stores,
                                stop_lbl,
                                loop_stack,
                            );
                        }
                        CfgBlockEnd::Selection {
                            cond_val,
                            arms,
                            cases,
                            merge_bb,
                        } => {
                            let merge_lbl = match merge_bb {
                                Some(m) => self.bb_labels[*m],
                                None => self.spv.alloc(),
                            };
                            let mut arm_entry_lbls = Vec::with_capacity(arms.len());
                            for arm in arms {
                                if arm.body.is_some() {
                                    let needs_phi = phi_stores
                                        .get(&(arm.from_bb, arm.entry_bb))
                                        .is_some_and(|v| !v.is_empty());
                                    if needs_phi {
                                        arm_entry_lbls.push((self.spv.alloc(), true));
                                    } else {
                                        arm_entry_lbls.push((self.bb_labels[arm.entry_bb], false));
                                    }
                                } else if let Some(ref edge) = arm.direct_exit {
                                    match edge {
                                        RegionEdge::ToStop { from_bb, to_bb } => {
                                            let needs_phi = phi_stores
                                                .get(&(*from_bb, *to_bb))
                                                .is_some_and(|v| !v.is_empty());
                                            if needs_phi {
                                                arm_entry_lbls.push((self.spv.alloc(), false));
                                            } else {
                                                arm_entry_lbls.push((merge_lbl, false));
                                            }
                                        }
                                        _ => {
                                            arm_entry_lbls.push((self.spv.alloc(), false));
                                        }
                                    }
                                } else {
                                    arm_entry_lbls.push((merge_lbl, false));
                                }
                            }

                            if let Some((def_arm, mapped_cases)) = cases {
                                let (cond_id, _) = self.resolve_val_scalar(
                                    *cond_val,
                                    func_values,
                                    Some(self.t_u32),
                                );
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_SELECTION_MERGE,
                                    &[merge_lbl, 0],
                                );
                                let mut sw_ops = vec![cond_id, arm_entry_lbls[*def_arm].0];
                                for &(lit, aidx) in mapped_cases {
                                    sw_ops.push(lit as u32);
                                    sw_ops.push(arm_entry_lbls[aidx].0);
                                }
                                SpvEmitter::inst(&mut self.spv.body, OP_SWITCH, &sw_ops);
                            } else {
                                let (cond_id, _) = self.resolve_val_scalar(
                                    *cond_val,
                                    func_values,
                                    Some(self.t_bool),
                                );
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_SELECTION_MERGE,
                                    &[merge_lbl, 0],
                                );
                                SpvEmitter::inst(
                                    &mut self.spv.body,
                                    OP_BRANCH_CONDITIONAL,
                                    &[cond_id, arm_entry_lbls[0].0, arm_entry_lbls[1].0],
                                );
                            }

                            let saved_cf = self.non_uniform_cf_depth;
                            self.non_uniform_cf_depth += 1;
                            let arms_res = (|| -> Result<(), AlError> {
                                for (arm, (lbl, need_edge_wrap)) in
                                    arms.iter().zip(arm_entry_lbls.iter().copied())
                                {
                                    if let Some(ref body) = arm.body {
                                        if need_edge_wrap {
                                            SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[lbl]);
                                            self.cur_bb = arm.from_bb;
                                            self.cur_block_reloads.clear();
                                            self.emit_phi_stores_for_edge(
                                                arm.from_bb,
                                                arm.entry_bb,
                                                func_values,
                                                phi_stores,
                                            );
                                            SpvEmitter::inst(
                                                &mut self.spv.body,
                                                OP_BRANCH,
                                                &[self.bb_labels[arm.entry_bb]],
                                            );
                                        }
                                        self.emit_cfg_region(
                                            analysis,
                                            blocks,
                                            func_values,
                                            phi_stores,
                                            body,
                                            Some(merge_lbl),
                                            loop_stack,
                                        )?;
                                    } else if let Some(ref edge) = arm.direct_exit {
                                        if lbl != merge_lbl {
                                            SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[lbl]);
                                            self.cur_bb = arm.from_bb;
                                            self.cur_block_reloads.clear();
                                            self.emit_region_edge_jump(
                                                edge,
                                                func_values,
                                                phi_stores,
                                                Some(merge_lbl),
                                                loop_stack,
                                            );
                                        }
                                    }
                                }
                                Ok(())
                            })();
                            self.non_uniform_cf_depth = saved_cf;
                            arms_res?;

                            if merge_bb.is_none() {
                                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[merge_lbl]);
                                if let Some(s_lbl) = stop_lbl {
                                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[s_lbl]);
                                } else {
                                    self.emit_return_seq();
                                }
                            }
                        }
                        CfgBlockEnd::EarlyExitSelection {
                            cond_val,
                            exit_is_true,
                            exit_arm,
                            cont_from_bb,
                            cont_bb,
                        } => {
                            let cont_lbl = self.spv.alloc();
                            let exit_lbl = self.spv.alloc();
                            let (cond_id, _) =
                                self.resolve_val_scalar(*cond_val, func_values, Some(self.t_bool));
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_SELECTION_MERGE,
                                &[cont_lbl, 0],
                            );
                            let (t_lbl, f_lbl) = if *exit_is_true {
                                (exit_lbl, cont_lbl)
                            } else {
                                (cont_lbl, exit_lbl)
                            };
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_BRANCH_CONDITIONAL,
                                &[cond_id, t_lbl, f_lbl],
                            );

                            let exit_entry_bb = if *exit_is_true {
                                match blocks[*cont_from_bb].last() {
                                    Some(IrInstruction::CondBr { true_bb, .. }) => *true_bb,
                                    _ => usize::MAX,
                                }
                            } else {
                                match blocks[*cont_from_bb].last() {
                                    Some(IrInstruction::CondBr { false_bb, .. }) => *false_bb,
                                    _ => usize::MAX,
                                }
                            };
                            SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[exit_lbl]);
                            self.cur_bb = *cont_from_bb;
                            self.cur_block_reloads.clear();
                            if exit_entry_bb < blocks.len() {
                                let synthetic_exit = matches!(
                                    exit_arm.nodes.first(),
                                    Some(CfgNode::Block { bb, .. }) if *bb >= blocks.len()
                                );
                                if !synthetic_exit {
                                    self.emit_phi_stores_for_edge(
                                        *cont_from_bb,
                                        exit_entry_bb,
                                        func_values,
                                        phi_stores,
                                    );
                                }
                                match exit_arm.nodes.first() {
                                    Some(CfgNode::Block { bb, .. }) if *bb < blocks.len() => {
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_BRANCH,
                                            &[self.bb_labels[*bb]],
                                        );
                                    }
                                    Some(CfgNode::Loop { header, .. }) => {
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_BRANCH,
                                            &[self.bb_labels[*header]],
                                        );
                                    }
                                    Some(CfgNode::ForwardDag { items, .. }) => {
                                        if let Some(first) = items.first() {
                                            let tgt = match first {
                                                ForwardItem::Block { bb, .. } => {
                                                    self.bb_labels[*bb]
                                                }
                                                ForwardItem::Loop { header, .. } => {
                                                    self.bb_labels[*header]
                                                }
                                            };
                                            SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[tgt]);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            let saved_cf = self.non_uniform_cf_depth;
                            self.non_uniform_cf_depth += 1;
                            let exit_res = self.emit_cfg_region(
                                analysis,
                                blocks,
                                func_values,
                                phi_stores,
                                exit_arm,
                                None,
                                loop_stack,
                            );
                            self.non_uniform_cf_depth = saved_cf;
                            exit_res?;

                            SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[cont_lbl]);
                            self.cur_bb = *cont_from_bb;
                            self.cur_block_reloads.clear();
                            self.emit_phi_stores_for_edge(
                                *cont_from_bb,
                                *cont_bb,
                                func_values,
                                phi_stores,
                            );
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_BRANCH,
                                &[self.bb_labels[*cont_bb]],
                            );
                        }
                    }
                }
                CfgNode::Loop {
                    header,
                    header_exit_cond,
                    body,
                    exits,
                    post_exit,
                } => {
                    self.emit_loop_construct(
                        analysis,
                        blocks,
                        func_values,
                        phi_stores,
                        *header,
                        header_exit_cond,
                        body,
                        exits,
                        loop_stack,
                    )?;
                    match post_exit {
                        LoopPostExit::Return => self.emit_return_seq(),
                        LoopPostExit::SingleEdge(edge) => {
                            self.emit_region_edge_jump(
                                edge,
                                func_values,
                                phi_stores,
                                stop_lbl,
                                loop_stack,
                            );
                        }
                        LoopPostExit::MultiToExits(edges) => {
                            let ev = self
                                .loop_exit_vars
                                .get(header)
                                .copied()
                                .expect("multi-exit loop var");
                            let merge_lbl = self.spv.alloc();
                            let ev_val = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_LOAD,
                                &[self.t_u32, ev_val, ev],
                            );
                            let mut case_lbls = Vec::with_capacity(edges.len());
                            for _ in edges {
                                case_lbls.push(self.spv.alloc());
                            }
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_SELECTION_MERGE,
                                &[merge_lbl, 0],
                            );
                            let mut sw_ops = vec![ev_val, case_lbls[0]];
                            for (idx, &lbl) in case_lbls.iter().enumerate() {
                                sw_ops.push(idx as u32);
                                sw_ops.push(lbl);
                            }
                            SpvEmitter::inst(&mut self.spv.body, OP_SWITCH, &sw_ops);
                            for ((_, edge), lbl) in edges.iter().zip(case_lbls) {
                                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[lbl]);
                                self.cur_bb = usize::MAX;
                                self.cur_block_reloads.clear();
                                self.emit_region_edge_jump(
                                    edge,
                                    func_values,
                                    phi_stores,
                                    stop_lbl,
                                    loop_stack,
                                );
                            }
                            SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[merge_lbl]);
                            if let Some(s_lbl) = stop_lbl {
                                SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[s_lbl]);
                            } else {
                                self.emit_return_seq();
                            }
                        }
                        LoopPostExit::MultiToForwardDag {
                            exits,
                            items,
                            merge_bb,
                            after_end,
                        } => {
                            let ev = self
                                .loop_exit_vars
                                .get(header)
                                .copied()
                                .expect("multi-exit loop var");
                            let ptr_fn_u32 = self.ptr_type(SC_FUNCTION, self.t_u32);
                            let dag_var = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.func_vars_buf,
                                OP_VARIABLE,
                                &[ptr_fn_u32, dag_var, SC_FUNCTION],
                            );
                            let sw_merge = self.spv.alloc();
                            let ev_val = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_LOAD,
                                &[self.t_u32, ev_val, ev],
                            );
                            let mut case_lbls = Vec::with_capacity(exits.len());
                            for _ in exits {
                                case_lbls.push(self.spv.alloc());
                            }
                            SpvEmitter::inst(
                                &mut self.spv.body,
                                OP_SELECTION_MERGE,
                                &[sw_merge, 0],
                            );
                            let mut sw_ops = vec![ev_val, case_lbls[0]];
                            for (idx, &lbl) in case_lbls.iter().enumerate() {
                                sw_ops.push(idx as u32);
                                sw_ops.push(lbl);
                            }
                            SpvEmitter::inst(&mut self.spv.body, OP_SWITCH, &sw_ops);
                            for (&ex, lbl) in exits.iter().zip(case_lbls) {
                                SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[lbl]);
                                if let Some(item_idx) = items.iter().position(|it| match it {
                                    ForwardItem::Block { bb, .. } => *bb == ex,
                                    ForwardItem::Loop { header, .. } => *header == ex,
                                }) {
                                    let c = self.const_u32(item_idx as u32);
                                    SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[dag_var, c]);
                                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[sw_merge]);
                                } else if Some(ex) == *merge_bb || stop_lbl.is_some() {
                                    let c = self.const_u32(u32::MAX);
                                    SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[dag_var, c]);
                                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[sw_merge]);
                                } else if let Some((outer_h, outer_ctx)) =
                                    loop_stack.last().copied()
                                {
                                    let c = self.const_u32(u32::MAX);
                                    SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[dag_var, c]);
                                    if ex == outer_h {
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_BRANCH,
                                            &[outer_ctx.cont_lbl],
                                        );
                                    } else {
                                        if let Some(oev) = outer_ctx.exit_var {
                                            if let Some(&idx) =
                                                self.loop_exit_indices.get(&(outer_h, ex))
                                            {
                                                let ci = self.const_u32(idx as u32);
                                                SpvEmitter::inst(
                                                    &mut self.spv.body,
                                                    OP_STORE,
                                                    &[oev, ci],
                                                );
                                            }
                                        }
                                        SpvEmitter::inst(
                                            &mut self.spv.body,
                                            OP_BRANCH,
                                            &[outer_ctx.merge_lbl],
                                        );
                                    }
                                } else {
                                    let c = self.const_u32(u32::MAX);
                                    SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[dag_var, c]);
                                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[sw_merge]);
                                }
                            }
                            SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[sw_merge]);
                            self.emit_forward_items_chain(
                                analysis,
                                blocks,
                                func_values,
                                phi_stores,
                                dag_var,
                                items,
                                0,
                                *merge_bb,
                                after_end,
                                stop_lbl,
                                loop_stack,
                            )?;
                        }
                    }
                }
                CfgNode::ForwardDag {
                    entry,
                    items,
                    merge_bb,
                    after_end,
                } => {
                    let _ = entry;
                    let ptr_fn_u32 = self.ptr_type(SC_FUNCTION, self.t_u32);
                    let dag_var = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.func_vars_buf,
                        OP_VARIABLE,
                        &[ptr_fn_u32, dag_var, SC_FUNCTION],
                    );
                    if let Some(first) = items.first() {
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_LABEL,
                            &[match first {
                                ForwardItem::Block { bb, .. } => self.bb_labels[*bb],
                                ForwardItem::Loop { header, .. } => self.bb_labels[*header],
                            }],
                        );
                        let check1_lbl = self.spv.alloc();
                        self.emit_single_forward_item_body(
                            analysis,
                            blocks,
                            func_values,
                            phi_stores,
                            dag_var,
                            first,
                            check1_lbl,
                            stop_lbl,
                            loop_stack,
                            true,
                        )?;
                        self.emit_forward_items_chain_with_first_label(
                            analysis,
                            blocks,
                            func_values,
                            phi_stores,
                            dag_var,
                            items,
                            1,
                            check1_lbl,
                            *merge_bb,
                            after_end,
                            stop_lbl,
                            loop_stack,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_loop_construct(
        &mut self,
        analysis: &CfgAnalysis,
        blocks: &[Vec<IrInstruction>],
        func_values: &[LlvmValue],
        phi_stores: &PhiEdgeMap,
        header: usize,
        header_exit_cond: &Option<HeaderLoopCond>,
        body: &CfgRegion,
        exits: &[usize],
        loop_stack: &mut Vec<(usize, LoopEmitCtx)>,
    ) -> Result<(), AlError> {
        let loop_merge_lbl = self.spv.alloc();
        let loop_cont_lbl = self.spv.alloc();
        let exit_var = if exits.len() > 1 {
            let ptr_fn_u32 = self.ptr_type(SC_FUNCTION, self.t_u32);
            let ev = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.func_vars_buf,
                OP_VARIABLE,
                &[ptr_fn_u32, ev, SC_FUNCTION],
            );
            self.loop_exit_vars.insert(header, ev);
            for (idx, &ex) in exits.iter().enumerate() {
                self.loop_exit_indices.insert((header, ex), idx);
            }
            Some(ev)
        } else {
            None
        };

        let ctx = LoopEmitCtx {
            cont_lbl: loop_cont_lbl,
            merge_lbl: loop_merge_lbl,
            exit_var,
            exits_len: exits.len(),
        };
        loop_stack.push((header, ctx));
        let saved_cf = self.non_uniform_cf_depth;
        self.non_uniform_cf_depth += 1;

        let loop_res = (|| -> Result<(), AlError> {
            SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[self.bb_labels[header]]);
            self.emit_block_non_terminators(header, &blocks[header], func_values)?;
            let hcond_id = header_exit_cond.as_ref().map(|hcond| {
                self.resolve_val_scalar(hcond.cond_val, func_values, Some(self.t_bool))
                    .0
            });
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_LOOP_MERGE,
                &[loop_merge_lbl, loop_cont_lbl, 0],
            );

            if let Some(hcond) = header_exit_cond {
                let cond_id = hcond_id.expect("resolved loop header cond");
                let body_needs_phi = phi_stores
                    .get(&(header, hcond.body_target))
                    .is_some_and(|v| !v.is_empty());
                let exit_needs_wrap = exit_var.is_some()
                    || phi_stores
                        .get(&(header, hcond.exit_target))
                        .is_some_and(|v| !v.is_empty());
                if exit_needs_wrap {
                    // SPIR-V structured CFG requires a loop header ending in OpBranchConditional
                    // to target the loop merge block or continue target directly. When the exit
                    // edge needs a wrapper block (for exit phi stores or multi-exit dispatch),
                    // branch unconditionally from the loop header into an inner selection block
                    // whose exit arm breaks to `loop_merge_lbl` and whose body arm merges into
                    // `sel_merge_lbl`.
                    let dispatch_lbl = self.spv.alloc();
                    let exit_lbl = self.spv.alloc();
                    let sel_merge_lbl = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[dispatch_lbl]);

                    SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[dispatch_lbl]);
                    SpvEmitter::inst(&mut self.spv.body, OP_SELECTION_MERGE, &[sel_merge_lbl, 0]);
                    let (t_lbl, f_lbl) = if hcond.true_is_body {
                        (sel_merge_lbl, exit_lbl)
                    } else {
                        (exit_lbl, sel_merge_lbl)
                    };
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_BRANCH_CONDITIONAL,
                        &[cond_id, t_lbl, f_lbl],
                    );

                    SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[exit_lbl]);
                    self.cur_bb = header;
                    self.cur_block_reloads.clear();
                    self.emit_phi_stores_for_edge(
                        header,
                        hcond.exit_target,
                        func_values,
                        phi_stores,
                    );
                    if let Some(ev) = exit_var {
                        if let Some(&idx) = self.loop_exit_indices.get(&(header, hcond.exit_target))
                        {
                            let c_idx = self.const_u32(idx as u32);
                            SpvEmitter::inst(&mut self.spv.body, OP_STORE, &[ev, c_idx]);
                        }
                    }
                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[loop_merge_lbl]);

                    SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[sel_merge_lbl]);
                    if body_needs_phi {
                        self.cur_bb = header;
                        self.cur_block_reloads.clear();
                        self.emit_phi_stores_for_edge(
                            header,
                            hcond.body_target,
                            func_values,
                            phi_stores,
                        );
                    }
                    let target = if hcond.body_target == header {
                        loop_cont_lbl
                    } else {
                        self.bb_labels[hcond.body_target]
                    };
                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[target]);
                } else {
                    let body_lbl = if hcond.body_target == header && !body_needs_phi {
                        loop_cont_lbl
                    } else if body_needs_phi {
                        self.spv.alloc()
                    } else {
                        self.bb_labels[hcond.body_target]
                    };
                    let exit_lbl = loop_merge_lbl;
                    let (t_lbl, f_lbl) = if hcond.true_is_body {
                        (body_lbl, exit_lbl)
                    } else {
                        (exit_lbl, body_lbl)
                    };
                    SpvEmitter::inst(
                        &mut self.spv.body,
                        OP_BRANCH_CONDITIONAL,
                        &[cond_id, t_lbl, f_lbl],
                    );
                    if body_needs_phi {
                        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[body_lbl]);
                        self.cur_bb = header;
                        self.cur_block_reloads.clear();
                        self.emit_phi_stores_for_edge(
                            header,
                            hcond.body_target,
                            func_values,
                            phi_stores,
                        );
                        let target = if hcond.body_target == header {
                            loop_cont_lbl
                        } else {
                            self.bb_labels[hcond.body_target]
                        };
                        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[target]);
                    }
                }
                if hcond.body_target != header {
                    self.emit_cfg_region(
                        analysis,
                        blocks,
                        func_values,
                        phi_stores,
                        body,
                        None,
                        loop_stack,
                    )?;
                }
            } else {
                let inner_hdr_lbl = self.spv.alloc();
                SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[inner_hdr_lbl]);
                // Emit the header terminator inside `inner_hdr_lbl` by substituting `inner_hdr_lbl`
                // for `bb_labels[header]` on the first node of `body`.
                let saved_lbl = self.bb_labels[header];
                self.bb_labels[header] = inner_hdr_lbl;
                // Temporarily emit header terminator only (non-terminators already emitted above!).
                let term_res = self.emit_header_terminator_only_region(
                    analysis,
                    blocks,
                    func_values,
                    phi_stores,
                    header,
                    body,
                    loop_stack,
                );
                self.bb_labels[header] = saved_lbl;
                term_res?;
            }
            Ok(())
        })();

        self.non_uniform_cf_depth = saved_cf;
        loop_stack.pop();
        loop_res?;
        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[loop_cont_lbl]);
        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[self.bb_labels[header]]);
        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[loop_merge_lbl]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_header_terminator_only_region(
        &mut self,
        analysis: &CfgAnalysis,
        blocks: &[Vec<IrInstruction>],
        func_values: &[LlvmValue],
        phi_stores: &PhiEdgeMap,
        header: usize,
        body: &CfgRegion,
        loop_stack: &mut Vec<(usize, LoopEmitCtx)>,
    ) -> Result<(), AlError> {
        let mut rest_nodes = Vec::new();
        let mut first_done = false;
        for node in &body.nodes {
            if !first_done {
                if let CfgNode::Block { bb, end } = node {
                    if *bb == header {
                        first_done = true;
                        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[self.bb_labels[header]]);
                        // Create a synthetic block node with bb = usize::MAX so instructions aren't re-emitted.
                        let synth = CfgRegion {
                            nodes: vec![CfgNode::Block {
                                bb: usize::MAX,
                                end: end.clone(),
                            }],
                        };
                        self.emit_cfg_region_no_label_for_max(
                            analysis,
                            blocks,
                            func_values,
                            phi_stores,
                            &synth,
                            None,
                            loop_stack,
                        )?;
                        continue;
                    }
                }
            }
            rest_nodes.push(node.clone());
        }
        if !rest_nodes.is_empty() {
            let rest = CfgRegion { nodes: rest_nodes };
            self.emit_cfg_region(
                analysis,
                blocks,
                func_values,
                phi_stores,
                &rest,
                None,
                loop_stack,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_cfg_region_no_label_for_max(
        &mut self,
        analysis: &CfgAnalysis,
        blocks: &[Vec<IrInstruction>],
        func_values: &[LlvmValue],
        phi_stores: &PhiEdgeMap,
        region: &CfgRegion,
        stop_lbl: Option<u32>,
        loop_stack: &mut Vec<(usize, LoopEmitCtx)>,
    ) -> Result<(), AlError> {
        self.emit_cfg_region(
            analysis,
            blocks,
            func_values,
            phi_stores,
            region,
            stop_lbl,
            loop_stack,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_forward_items_chain(
        &mut self,
        analysis: &CfgAnalysis,
        blocks: &[Vec<IrInstruction>],
        func_values: &[LlvmValue],
        phi_stores: &PhiEdgeMap,
        dag_var: u32,
        items: &[ForwardItem],
        start_idx: usize,
        merge_bb: Option<usize>,
        after_end: &RegionEdge,
        stop_lbl: Option<u32>,
        loop_stack: &mut Vec<(usize, LoopEmitCtx)>,
    ) -> Result<(), AlError> {
        let first_lbl = self.spv.alloc();
        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[first_lbl]);
        self.emit_forward_items_chain_with_first_label(
            analysis,
            blocks,
            func_values,
            phi_stores,
            dag_var,
            items,
            start_idx,
            first_lbl,
            merge_bb,
            after_end,
            stop_lbl,
            loop_stack,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_forward_items_chain_with_first_label(
        &mut self,
        analysis: &CfgAnalysis,
        blocks: &[Vec<IrInstruction>],
        func_values: &[LlvmValue],
        phi_stores: &PhiEdgeMap,
        dag_var: u32,
        items: &[ForwardItem],
        start_idx: usize,
        first_check_lbl: u32,
        merge_bb: Option<usize>,
        after_end: &RegionEdge,
        stop_lbl: Option<u32>,
        loop_stack: &mut Vec<(usize, LoopEmitCtx)>,
    ) -> Result<(), AlError> {
        let mut cur_check_lbl = first_check_lbl;
        for (offset, item) in items[start_idx..].iter().enumerate() {
            let idx = start_idx + offset;
            let next_check_lbl = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[cur_check_lbl]);
            let st_val = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, st_val, dag_var]);
            let c_idx = self.const_u32(idx as u32);
            let is_me = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_I_EQUAL,
                &[self.t_bool, is_me, st_val, c_idx],
            );
            let item_lbl = match item {
                ForwardItem::Block { bb, .. } => self.bb_labels[*bb],
                ForwardItem::Loop { header, .. } => self.bb_labels[*header],
            };
            SpvEmitter::inst(&mut self.spv.body, OP_SELECTION_MERGE, &[next_check_lbl, 0]);
            SpvEmitter::inst(
                &mut self.spv.body,
                OP_BRANCH_CONDITIONAL,
                &[is_me, item_lbl, next_check_lbl],
            );

            self.emit_single_forward_item_body(
                analysis,
                blocks,
                func_values,
                phi_stores,
                dag_var,
                item,
                next_check_lbl,
                stop_lbl,
                loop_stack,
                false,
            )?;
            cur_check_lbl = next_check_lbl;
        }

        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[cur_check_lbl]);
        if let Some(m) = merge_bb {
            SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[self.bb_labels[m]]);
        } else if let Some(s_lbl) = stop_lbl {
            let _ = after_end;
            SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[s_lbl]);
        } else {
            self.emit_return_seq();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_single_forward_item_body(
        &mut self,
        analysis: &CfgAnalysis,
        blocks: &[Vec<IrInstruction>],
        func_values: &[LlvmValue],
        phi_stores: &PhiEdgeMap,
        dag_var: u32,
        item: &ForwardItem,
        next_check_lbl: u32,
        stop_lbl: Option<u32>,
        loop_stack: &mut Vec<(usize, LoopEmitCtx)>,
        label_already_emitted: bool,
    ) -> Result<(), AlError> {
        let emit_ft = |this: &mut Self,
                       lstack: &[(usize, LoopEmitCtx)],
                       ft: &ForwardTarget,
                       after_lbl: u32| match ft {
            ForwardTarget::Item {
                from_bb,
                to_bb,
                item_idx,
            } => {
                if *from_bb < this.bb_labels.len() && *to_bb < this.bb_labels.len() {
                    this.emit_phi_stores_for_edge(*from_bb, *to_bb, func_values, phi_stores);
                }
                let c = this.const_u32(*item_idx as u32);
                SpvEmitter::inst(&mut this.spv.body, OP_STORE, &[dag_var, c]);
                SpvEmitter::inst(&mut this.spv.body, OP_BRANCH, &[after_lbl]);
            }
            ForwardTarget::Done { from_bb, to_bb } => {
                if *from_bb < this.bb_labels.len() && *to_bb < this.bb_labels.len() {
                    this.emit_phi_stores_for_edge(*from_bb, *to_bb, func_values, phi_stores);
                }
                let c = this.const_u32(u32::MAX);
                SpvEmitter::inst(&mut this.spv.body, OP_STORE, &[dag_var, c]);
                SpvEmitter::inst(&mut this.spv.body, OP_BRANCH, &[after_lbl]);
            }
            ForwardTarget::DirectRegionExit(edge) => {
                this.emit_region_edge_jump(edge, func_values, phi_stores, stop_lbl, lstack);
            }
        };

        match item {
            ForwardItem::Block { bb, term } => {
                if !label_already_emitted {
                    SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[self.bb_labels[*bb]]);
                }
                self.emit_block_non_terminators(*bb, &blocks[*bb], func_values)?;
                if self.block_terminated {
                    return Ok(());
                }
                match term {
                    ForwardBlockTerm::Return | ForwardBlockTerm::Unreachable => {
                        self.emit_return_seq();
                    }
                    ForwardBlockTerm::Branch(t) => emit_ft(self, loop_stack, t, next_check_lbl),
                    ForwardBlockTerm::CondBr {
                        cond_val,
                        true_target,
                        false_target,
                    } => {
                        let (cond_id, _) =
                            self.resolve_val_scalar(*cond_val, func_values, Some(self.t_bool));
                        let tl = self.spv.alloc();
                        let fl = self.spv.alloc();
                        let ml = self.spv.alloc();
                        SpvEmitter::inst(&mut self.spv.body, OP_SELECTION_MERGE, &[ml, 0]);
                        SpvEmitter::inst(
                            &mut self.spv.body,
                            OP_BRANCH_CONDITIONAL,
                            &[cond_id, tl, fl],
                        );
                        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[tl]);
                        self.cur_bb = *bb;
                        self.cur_block_reloads.clear();
                        emit_ft(self, loop_stack, true_target, ml);
                        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[fl]);
                        self.cur_bb = *bb;
                        self.cur_block_reloads.clear();
                        emit_ft(self, loop_stack, false_target, ml);
                        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[ml]);
                        self.cur_block_reloads.clear();
                        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[next_check_lbl]);
                    }
                    ForwardBlockTerm::Switch {
                        cond_val,
                        default_target,
                        cases,
                    } => {
                        let (cond_id, _) =
                            self.resolve_val_scalar(*cond_val, func_values, Some(self.t_u32));
                        let def_lbl = self.spv.alloc();
                        let ml = self.spv.alloc();
                        let mut case_lbls = Vec::with_capacity(cases.len());
                        let mut sw_ops = vec![cond_id, def_lbl];
                        for &(lit, _) in cases {
                            let lbl = self.spv.alloc();
                            sw_ops.push(lit as u32);
                            sw_ops.push(lbl);
                            case_lbls.push(lbl);
                        }
                        SpvEmitter::inst(&mut self.spv.body, OP_SELECTION_MERGE, &[ml, 0]);
                        SpvEmitter::inst(&mut self.spv.body, OP_SWITCH, &sw_ops);
                        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[def_lbl]);
                        self.cur_bb = *bb;
                        self.cur_block_reloads.clear();
                        emit_ft(self, loop_stack, default_target, ml);
                        for ((_, t), lbl) in cases.iter().zip(case_lbls) {
                            SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[lbl]);
                            self.cur_bb = *bb;
                            self.cur_block_reloads.clear();
                            emit_ft(self, loop_stack, t, ml);
                        }
                        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[ml]);
                        self.cur_block_reloads.clear();
                        SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[next_check_lbl]);
                    }
                }
            }
            ForwardItem::Loop {
                header,
                header_exit_cond,
                body,
                exits,
                exit_targets,
            } => {
                // `emit_loop_construct` emits `OP_LABEL(bb_labels[header])`. If `label_already_emitted`
                // was true (entry item of ForwardDag), branch from it into the loop header?
                // Actually `items[0]` cannot be a Loop if `label_already_emitted` was handled cleanly,
                // because `ForwardDag` is only entered on an acyclic CondBr/Switch block!
                let _ = label_already_emitted;
                self.emit_loop_construct(
                    analysis,
                    blocks,
                    func_values,
                    phi_stores,
                    *header,
                    header_exit_cond,
                    body,
                    exits,
                    loop_stack,
                )?;
                if exit_targets.is_empty() {
                    self.emit_return_seq();
                } else if exit_targets.len() == 1 {
                    emit_ft(self, loop_stack, &exit_targets[0].1, next_check_lbl);
                } else {
                    let ev = self
                        .loop_exit_vars
                        .get(header)
                        .copied()
                        .expect("multi-exit loop var");
                    let ev_val = self.spv.alloc();
                    SpvEmitter::inst(&mut self.spv.body, OP_LOAD, &[self.t_u32, ev_val, ev]);
                    let ml = self.spv.alloc();
                    let mut case_lbls = Vec::with_capacity(exit_targets.len());
                    for _ in exit_targets {
                        case_lbls.push(self.spv.alloc());
                    }
                    SpvEmitter::inst(&mut self.spv.body, OP_SELECTION_MERGE, &[ml, 0]);
                    let mut sw_ops = vec![ev_val, case_lbls[0]];
                    for (idx, &lbl) in case_lbls.iter().enumerate() {
                        sw_ops.push(idx as u32);
                        sw_ops.push(lbl);
                    }
                    SpvEmitter::inst(&mut self.spv.body, OP_SWITCH, &sw_ops);
                    for ((_, ft), lbl) in exit_targets.iter().zip(case_lbls) {
                        SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[lbl]);
                        self.cur_bb = usize::MAX;
                        self.cur_block_reloads.clear();
                        emit_ft(self, loop_stack, ft, ml);
                    }
                    SpvEmitter::inst(&mut self.spv.body, OP_LABEL, &[ml]);
                    self.cur_block_reloads.clear();
                    SpvEmitter::inst(&mut self.spv.body, OP_BRANCH, &[next_check_lbl]);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestCfgBuilder {
        types: Vec<LlvmType>,
        values: Vec<LlvmValue>,
    }

    impl TestCfgBuilder {
        fn new() -> Self {
            // 0: void, 1: i32, 2: i1, 3: void()
            let types = vec![
                LlvmType::Void,
                LlvmType::Integer(32),
                LlvmType::Integer(1),
                LlvmType::Function {
                    ret: 0,
                    params: vec![],
                    is_vararg: false,
                },
            ];
            let values = vec![LlvmValue {
                ty: 3,
                name: Some("cs_main".into()),
                kind: LlvmValueKind::FunctionDecl {
                    fn_ty: 3,
                    is_proto: false,
                },
            }];
            Self { types, values }
        }

        fn const_i32(&mut self, v: i64) -> usize {
            let id = self.values.len();
            self.values.push(LlvmValue {
                ty: 1,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 1,
                    val: LlvmConstant::Int(v as u64),
                },
            });
            id
        }

        fn const_i1(&mut self, v: bool) -> usize {
            let id = self.values.len();
            self.values.push(LlvmValue {
                ty: 2,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 2,
                    val: LlvmConstant::Int(u64::from(v)),
                },
            });
            id
        }

        fn inst(&mut self, ty: usize) -> usize {
            let id = self.values.len();
            self.values.push(LlvmValue {
                ty,
                name: None,
                kind: LlvmValueKind::Inst { ty },
            });
            id
        }

        fn compile(self, blocks: Vec<Vec<IrInstruction>>) -> Vec<u32> {
            let module = ParsedDxilModule {
                stage: ShaderStage::Compute,
                sm_major: 6,
                sm_minor: 0,
                shader_flags: 0,
                workgroup_size: [1, 1, 1],
                gs_state: None,
                hs_state: None,
                ds_state: None,
                ms_state: None,
                as_state: None,
                types: self.types,
                module_values: Vec::new(),
                metadata: Vec::new(),
                named_metadata: BTreeMap::new(),
                inputs: Vec::new(),
                outputs: Vec::new(),
                prim_outputs: Vec::new(),
                resources: Vec::new(),
                patch_constant_function: None,
                entry_function: Some(ParsedFunction {
                    fn_val_id: 0,
                    name: "cs_main".into(),
                    fn_ty: 3,
                    values: self.values,
                    blocks,
                }),
            };
            let entry = module.entry_function.as_ref().unwrap();
            let mut ctx = DxilSpirvCtx::new(&module);
            ctx.lower_function(entry).expect("lower CFG");
            let words = ctx.spv.finish();
            validate_spirv(&words).expect("valid SPIR-V 1.5");
            words
        }
    }

    fn count_op(words: &[u32], opcode: u16) -> usize {
        let mut i = 5usize;
        let mut count = 0usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            if (words[i] & 0xFFFF) as u16 == opcode {
                count += 1;
            }
            i += wc.max(1);
        }
        count
    }

    #[test]
    fn cfg_nested_if_else_diamond_structured_no_switch() {
        let mut b = TestCfgBuilder::new();
        let c0 = b.const_i32(0);
        let c1 = b.const_i32(1);
        let c2 = b.const_i32(2);
        let sum = b.inst(1);
        let cond1 = b.inst(2);
        let cond2 = b.inst(2);
        let a_val = b.inst(1);
        let b_val = b.inst(1);
        let inner_phi = b.inst(1);
        let outer_phi = b.inst(1);
        let tail = b.inst(1);

        let blocks = vec![
            // bb0: CondBr(cond1, bb1, bb4)
            vec![
                IrInstruction::BinOp {
                    res_id: sum,
                    ty: 1,
                    op: 0,
                    lhs: c1,
                    rhs: c2,
                },
                IrInstruction::Cmp {
                    res_id: cond1,
                    ty: 2,
                    lhs: sum,
                    rhs: c0,
                    pred: 32,
                },
                IrInstruction::CondBr {
                    cond: cond1,
                    true_bb: 1,
                    false_bb: 4,
                },
            ],
            // bb1: nested CondBr(cond2, bb2, bb3)
            vec![
                IrInstruction::Cmp {
                    res_id: cond2,
                    ty: 2,
                    lhs: sum,
                    rhs: c1,
                    pred: 32,
                },
                IrInstruction::CondBr {
                    cond: cond2,
                    true_bb: 2,
                    false_bb: 3,
                },
            ],
            // bb2: uses sum from bb0
            vec![
                IrInstruction::BinOp {
                    res_id: a_val,
                    ty: 1,
                    op: 0,
                    lhs: sum,
                    rhs: c1,
                },
                IrInstruction::Br { target_bb: 4 },
            ],
            // bb3: uses sum from bb0
            vec![
                IrInstruction::BinOp {
                    res_id: b_val,
                    ty: 1,
                    op: 0,
                    lhs: sum,
                    rhs: c2,
                },
                IrInstruction::Br { target_bb: 4 },
            ],
            // bb4: outer merge with phi + jump to tail bb5
            vec![
                IrInstruction::Phi {
                    res_id: inner_phi,
                    ty: 1,
                    incoming: vec![(c0, 0), (a_val, 2), (b_val, 3)],
                },
                IrInstruction::Phi {
                    res_id: outer_phi,
                    ty: 1,
                    incoming: vec![(c1, 0), (a_val, 2), (c2, 3)],
                },
                IrInstruction::Br { target_bb: 5 },
            ],
            // bb5: tail
            vec![
                IrInstruction::BinOp {
                    res_id: tail,
                    ty: 1,
                    op: 0,
                    lhs: inner_phi,
                    rhs: outer_phi,
                },
                IrInstruction::Ret { val: None },
            ],
        ];
        let words = b.compile(blocks);
        assert_eq!(count_op(&words, OP_SWITCH), 0);
        assert!(count_op(&words, OP_SELECTION_MERGE) >= 1);
    }

    #[test]
    fn cfg_early_return_inside_if_structured() {
        let mut b = TestCfgBuilder::new();
        let c0 = b.const_i32(0);
        let c1 = b.const_i32(1);
        let x = b.inst(1);
        let cond = b.inst(2);
        let y = b.inst(1);

        let blocks = vec![
            // bb0: if (cond) goto early_ret (bb1) else cont (bb2)
            vec![
                IrInstruction::BinOp {
                    res_id: x,
                    ty: 1,
                    op: 0,
                    lhs: c0,
                    rhs: c1,
                },
                IrInstruction::Cmp {
                    res_id: cond,
                    ty: 2,
                    lhs: x,
                    rhs: c0,
                    pred: 32,
                },
                IrInstruction::CondBr {
                    cond,
                    true_bb: 1,
                    false_bb: 2,
                },
            ],
            // bb1: early return
            vec![IrInstruction::Ret { val: None }],
            // bb2: continuation using x
            vec![
                IrInstruction::BinOp {
                    res_id: y,
                    ty: 1,
                    op: 0,
                    lhs: x,
                    rhs: c1,
                },
                IrInstruction::Ret { val: None },
            ],
        ];
        let words = b.compile(blocks);
        assert_eq!(count_op(&words, OP_SWITCH), 0);
        assert!(count_op(&words, OP_SELECTION_MERGE) >= 1);
    }

    #[test]
    fn cfg_short_circuit_forward_dag_no_loop_merge() {
        let mut b = TestCfgBuilder::new();
        let c0 = b.const_i32(0);
        let c1 = b.const_i32(1);
        let c2 = b.const_i32(2);
        let x = b.inst(1);
        let cond_a = b.inst(2);
        let cond_b = b.inst(2);
        let t_val = b.inst(1);
        let f_val = b.inst(1);
        let phi_m = b.inst(1);

        // Short-circuit (a || b): bb0 -> (cond_a ? bb2 : bb1), bb1 -> (cond_b ? bb2 : bb3),
        // bb2 -> bb4, bb3 -> bb4, bb4: ret
        let blocks = vec![
            vec![
                IrInstruction::BinOp {
                    res_id: x,
                    ty: 1,
                    op: 0,
                    lhs: c1,
                    rhs: c2,
                },
                IrInstruction::Cmp {
                    res_id: cond_a,
                    ty: 2,
                    lhs: x,
                    rhs: c0,
                    pred: 32,
                },
                IrInstruction::CondBr {
                    cond: cond_a,
                    true_bb: 2,
                    false_bb: 1,
                },
            ],
            vec![
                IrInstruction::Cmp {
                    res_id: cond_b,
                    ty: 2,
                    lhs: x,
                    rhs: c1,
                    pred: 32,
                },
                IrInstruction::CondBr {
                    cond: cond_b,
                    true_bb: 2,
                    false_bb: 3,
                },
            ],
            vec![
                IrInstruction::BinOp {
                    res_id: t_val,
                    ty: 1,
                    op: 0,
                    lhs: x,
                    rhs: c1,
                },
                IrInstruction::Br { target_bb: 4 },
            ],
            vec![
                IrInstruction::BinOp {
                    res_id: f_val,
                    ty: 1,
                    op: 0,
                    lhs: x,
                    rhs: c2,
                },
                IrInstruction::Br { target_bb: 4 },
            ],
            vec![
                IrInstruction::Phi {
                    res_id: phi_m,
                    ty: 1,
                    incoming: vec![(t_val, 2), (f_val, 3)],
                },
                IrInstruction::Ret { val: None },
            ],
        ];
        let words = b.compile(blocks);
        assert_eq!(count_op(&words, OP_LOOP_MERGE), 0);
        assert_eq!(count_op(&words, OP_SWITCH), 0);
        assert!(count_op(&words, OP_SELECTION_MERGE) >= 1);
    }

    #[test]
    fn cfg_natural_loop_with_break_and_continue() {
        let mut b = TestCfgBuilder::new();
        let c0 = b.const_i32(0);
        let c1 = b.const_i32(1);
        let c10 = b.const_i32(10);
        let c5 = b.const_i32(5);
        let i_phi = b.inst(1);
        let cond_exit = b.inst(2);
        let cond_brk = b.inst(2);
        let cond_cont = b.inst(2);
        let i_next = b.inst(1);
        let out_phi = b.inst(1);

        // bb0 -> bb1 (loop header)
        // bb1: i = phi(c0 from 0, i_next from 4); if (i < 10) -> bb2 else -> bb5
        // bb2: if (i == 5) -> break bb5 else -> bb3
        // bb3: if (i == 1) -> continue bb4 else -> bb4
        // bb4 (latch): i_next = i + 1; br bb1
        // bb5 (exit): out_phi = phi(i from 1, c1 from 2); ret
        let blocks = vec![
            vec![IrInstruction::Br { target_bb: 1 }],
            vec![
                IrInstruction::Phi {
                    res_id: i_phi,
                    ty: 1,
                    incoming: vec![(c0, 0), (i_next, 4)],
                },
                IrInstruction::Cmp {
                    res_id: cond_exit,
                    ty: 2,
                    lhs: i_phi,
                    rhs: c10,
                    pred: 40,
                },
                IrInstruction::CondBr {
                    cond: cond_exit,
                    true_bb: 2,
                    false_bb: 5,
                },
            ],
            vec![
                IrInstruction::Cmp {
                    res_id: cond_brk,
                    ty: 2,
                    lhs: i_phi,
                    rhs: c5,
                    pred: 32,
                },
                IrInstruction::CondBr {
                    cond: cond_brk,
                    true_bb: 5,
                    false_bb: 3,
                },
            ],
            vec![
                IrInstruction::Cmp {
                    res_id: cond_cont,
                    ty: 2,
                    lhs: i_phi,
                    rhs: c1,
                    pred: 32,
                },
                IrInstruction::CondBr {
                    cond: cond_cont,
                    true_bb: 4,
                    false_bb: 4,
                },
            ],
            vec![
                IrInstruction::BinOp {
                    res_id: i_next,
                    ty: 1,
                    op: 0,
                    lhs: i_phi,
                    rhs: c1,
                },
                IrInstruction::Br { target_bb: 1 },
            ],
            vec![
                IrInstruction::Phi {
                    res_id: out_phi,
                    ty: 1,
                    incoming: vec![(i_phi, 1), (c1, 2)],
                },
                IrInstruction::Ret { val: None },
            ],
        ];
        let words = b.compile(blocks);
        assert!(count_op(&words, OP_LOOP_MERGE) >= 1);
        assert_eq!(count_op(&words, OP_SWITCH), 0);
    }

    #[test]
    fn cfg_nested_loops_and_multi_exit_loop() {
        let mut b = TestCfgBuilder::new();
        let c0 = b.const_i32(0);
        let c1 = b.const_i32(1);
        let c2 = b.const_i32(2);
        let c3 = b.const_i32(3);
        let cond_outer = b.inst(2);
        let cond_inner = b.inst(2);
        let cond_multi = b.inst(2);
        let i_phi = b.inst(1);
        let j_phi = b.inst(1);
        let j_next = b.inst(1);
        let i_next = b.inst(1);
        let e1_phi = b.inst(1);
        let e2_phi = b.inst(1);

        // Outer loop header bb1, inner loop header bb2 with two exits (bb3, bb5),
        // multi-level break to bb6 (outside outer loop).
        // bb0 -> bb1
        // bb1: i_phi = phi(0 from 0, i_next from 4); cond_outer = i < 3; br bb2 else bb5
        // bb2: j_phi = phi(0 from 1, j_next from 3); cond_inner = j < 2; br bb3 else bb4
        // bb3 (inner latch + multi-exit): j_next = j + 1; if (j == 1) -> bb6 else bb2
        // bb4 (outer latch): i_next = i + 1; br bb1
        // bb5 (exit A): e1_phi = phi(i_phi from 1); ret
        // bb6 (exit B): e2_phi = phi(j_phi from 3); br bb5 (merges multi-exit)
        let blocks = vec![
            vec![IrInstruction::Br { target_bb: 1 }],
            vec![
                IrInstruction::Phi {
                    res_id: i_phi,
                    ty: 1,
                    incoming: vec![(c0, 0), (i_next, 4)],
                },
                IrInstruction::Cmp {
                    res_id: cond_outer,
                    ty: 2,
                    lhs: i_phi,
                    rhs: c3,
                    pred: 40,
                },
                IrInstruction::CondBr {
                    cond: cond_outer,
                    true_bb: 2,
                    false_bb: 5,
                },
            ],
            vec![
                IrInstruction::Phi {
                    res_id: j_phi,
                    ty: 1,
                    incoming: vec![(c0, 1), (j_next, 3)],
                },
                IrInstruction::Cmp {
                    res_id: cond_inner,
                    ty: 2,
                    lhs: j_phi,
                    rhs: c2,
                    pred: 40,
                },
                IrInstruction::CondBr {
                    cond: cond_inner,
                    true_bb: 3,
                    false_bb: 4,
                },
            ],
            vec![
                IrInstruction::BinOp {
                    res_id: j_next,
                    ty: 1,
                    op: 0,
                    lhs: j_phi,
                    rhs: c1,
                },
                IrInstruction::Cmp {
                    res_id: cond_multi,
                    ty: 2,
                    lhs: j_phi,
                    rhs: c1,
                    pred: 32,
                },
                IrInstruction::CondBr {
                    cond: cond_multi,
                    true_bb: 6,
                    false_bb: 2,
                },
            ],
            vec![
                IrInstruction::BinOp {
                    res_id: i_next,
                    ty: 1,
                    op: 0,
                    lhs: i_phi,
                    rhs: c1,
                },
                IrInstruction::Br { target_bb: 1 },
            ],
            vec![
                IrInstruction::Phi {
                    res_id: e1_phi,
                    ty: 1,
                    incoming: vec![(i_phi, 1), (e2_phi, 6)],
                },
                IrInstruction::Ret { val: None },
            ],
            vec![
                IrInstruction::Phi {
                    res_id: e2_phi,
                    ty: 1,
                    incoming: vec![(j_phi, 3)],
                },
                IrInstruction::Br { target_bb: 5 },
            ],
        ];
        let words = b.compile(blocks);
        assert!(count_op(&words, OP_LOOP_MERGE) >= 2);
    }

    #[test]
    fn cfg_multi_exit_loop_distinct_phi_stores() {
        let mut b = TestCfgBuilder::new();
        let c0 = b.const_i32(0);
        let c1 = b.const_i32(1);
        let c2 = b.const_i32(2);
        let cond0 = b.const_i1(true);
        let x = b.inst(1);
        let loop_phi = b.inst(1);
        let x_next = b.inst(1);
        let exit_a_phi = b.inst(1);
        let exit_b_phi = b.inst(1);

        // Single loop bb1 with two distinct non-merging exits (bb3 and bb4).
        let blocks = vec![
            vec![
                IrInstruction::BinOp {
                    res_id: x,
                    ty: 1,
                    op: 0,
                    lhs: c0,
                    rhs: c1,
                },
                IrInstruction::Br { target_bb: 1 },
            ],
            vec![
                IrInstruction::Phi {
                    res_id: loop_phi,
                    ty: 1,
                    incoming: vec![(x, 0), (x_next, 2)],
                },
                IrInstruction::CondBr {
                    cond: cond0,
                    true_bb: 2,
                    false_bb: 3,
                },
            ],
            vec![
                IrInstruction::BinOp {
                    res_id: x_next,
                    ty: 1,
                    op: 0,
                    lhs: loop_phi,
                    rhs: c2,
                },
                IrInstruction::CondBr {
                    cond: cond0,
                    true_bb: 4,
                    false_bb: 1,
                },
            ],
            vec![
                IrInstruction::Phi {
                    res_id: exit_a_phi,
                    ty: 1,
                    incoming: vec![(loop_phi, 1)],
                },
                IrInstruction::Ret { val: None },
            ],
            vec![
                IrInstruction::Phi {
                    res_id: exit_b_phi,
                    ty: 1,
                    incoming: vec![(x_next, 2)],
                },
                IrInstruction::Ret { val: None },
            ],
        ];
        let words = b.compile(blocks);
        assert!(count_op(&words, OP_LOOP_MERGE) >= 1);
    }

    #[test]
    fn cfg_loop_header_internal_condbr_preserves_body_and_labels() {
        let mut b = TestCfgBuilder::new();
        let c1 = b.const_i32(1);
        let c2 = b.const_i32(2);
        let cond_if = b.const_i1(true);
        let cond_exit = b.const_i1(false);
        let acc_init = b.inst(1);
        let acc_phi = b.inst(1);
        let if_val = b.inst(1);
        let merged_phi = b.inst(1);
        let next_acc = b.inst(1);

        // Mirrors D3D12Multithreading shaders_PSMain.cso:
        // bb0 -> bb1 (header)
        // bb1: CondBr(true -> bb2, false -> bb3)  // both targets stay inside loop {1, 2, 3}
        // bb2: Br(bb3)
        // bb3: CondBr(true -> bb4, false -> bb1)  // latch
        // bb4: Ret
        let blocks = vec![
            vec![
                IrInstruction::BinOp {
                    res_id: acc_init,
                    ty: 1,
                    op: 0,
                    lhs: c1,
                    rhs: c2,
                },
                IrInstruction::Br { target_bb: 1 },
            ],
            vec![
                IrInstruction::Phi {
                    res_id: acc_phi,
                    ty: 1,
                    incoming: vec![(acc_init, 0), (next_acc, 3)],
                },
                IrInstruction::CondBr {
                    cond: cond_if,
                    true_bb: 2,
                    false_bb: 3,
                },
            ],
            vec![
                IrInstruction::BinOp {
                    res_id: if_val,
                    ty: 1,
                    op: 0,
                    lhs: acc_phi,
                    rhs: c1,
                },
                IrInstruction::Br { target_bb: 3 },
            ],
            vec![
                IrInstruction::Phi {
                    res_id: merged_phi,
                    ty: 1,
                    incoming: vec![(acc_phi, 1), (if_val, 2)],
                },
                IrInstruction::BinOp {
                    res_id: next_acc,
                    ty: 1,
                    op: 0,
                    lhs: merged_phi,
                    rhs: c2,
                },
                IrInstruction::CondBr {
                    cond: cond_exit,
                    true_bb: 4,
                    false_bb: 1,
                },
            ],
            vec![IrInstruction::Ret { val: None }],
        ];
        let words = b.compile(blocks);
        assert_eq!(count_op(&words, OP_LOOP_MERGE), 1);
        assert!(count_op(&words, OP_SELECTION_MERGE) >= 1);
        assert_eq!(count_op(&words, OP_SWITCH), 0);
        let rep = crate::spirv::validate_spirv(&words)
            .expect("pre-opt loop-header CondBr must have valid labels");
        assert_eq!(rep.loop_merge_count, 1);

        let opt = crate::spv_opt::optimize_spirv(words).expect("optimize_spirv");
        let opt_rep = crate::spirv::validate_spirv(&opt)
            .expect("post-opt loop-header CondBr must have valid labels");
        assert_eq!(opt_rep.loop_merge_count, 1);
        assert!(count_op(&opt, OP_BRANCH) >= 1);
    }

    #[test]
    fn cfg_irreducible_two_entry_loop_returns_none() {
        let mut b = TestCfgBuilder::new();
        let cond = b.const_i1(true);
        let blocks = vec![
            vec![IrInstruction::CondBr {
                cond,
                true_bb: 1,
                false_bb: 2,
            }],
            vec![IrInstruction::CondBr {
                cond,
                true_bb: 2,
                false_bb: 3,
            }],
            vec![IrInstruction::CondBr {
                cond,
                true_bb: 1,
                false_bb: 3,
            }],
            vec![IrInstruction::Ret { val: None }],
        ];
        assert!(CfgAnalysis::analyze(&blocks).is_none());
    }
}
