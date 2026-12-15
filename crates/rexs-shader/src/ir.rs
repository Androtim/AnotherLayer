//! Typed SSA intermediate representation and RDNA2-to-IR lifter for `rexs-shader`.
//!
//! Pipeline order (CHARTER §5):
//! `Decode (RDNA2) -> Stage De-Merge -> Typed SSA IR -> Pre-CFG Wave64->32 & WWM Lowering -> Inline RayQuery Lowering -> CFG Structurization -> SPIR-V 1.5 Emit`.

use crate::rdna2::{
    MemOp, Rdna2InsnKind, Rdna2Instruction, Rdna2Operand, ScalarAluOp, ScalarCtrlOp, VectorAluOp,
    VectorCmpOp,
};
use rexs_core::{ErrorKind, RexsError};
use std::collections::BTreeMap;

/// Logical shader stage, including merged console pipeline stages prior to de-merging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderStage {
    Compute,
    Vertex,
    Hull,
    Domain,
    Geometry,
    Fragment,
    MergedVsHs,
    MergedVsGs,
}

/// Tag annotating which de-merged stage owns an IR instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageTag {
    Shared,
    Vertex,
    Hull,
    Geometry,
}

/// SSA value identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId(pub u32);

/// Basic block identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId(pub u32);

/// IR value types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrType {
    Void,
    Bool,
    U32,
    I32,
    F32,
    U64,
    Vec2F32,
    Vec3F32,
    Vec4F32,
    Vec4U32,
    RayQuery,
}

/// Descriptor binding category exposed to SPIR-V codegen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingKind {
    StorageBufferF32 { readonly: bool },
    StorageBufferU32 { readonly: bool },
    AccelerationStructure,
}

/// Resource descriptor binding in descriptor set 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingDesc {
    pub set: u32,
    pub binding: u32,
    pub kind: BindingKind,
    pub name: String,
}

/// Compiler pass counters attached to `ShaderModule` for telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PassTelemetry {
    pub stages_demerged: u64,
    pub wave64_ops_lowered: u64,
    pub wqm_ops_lowered: u64,
    pub bvh64_ops_lowered: u64,
    pub ray_query_ops_emitted: u64,
    pub cfg_merges_inserted: u64,
}

/// Single SSA instruction in a basic block.
#[derive(Debug, Clone, PartialEq)]
pub struct IrInst {
    pub result: Option<ValueId>,
    pub ty: IrType,
    pub op: IrOp,
    pub stage_tag: StageTag,
}

/// Typed SSA IR operations.
#[derive(Debug, Clone, PartialEq)]
pub enum IrOp {
    ConstBool(bool),
    ConstU32(u32),
    ConstF32(f32),
    ConstU64(u64),

    GlobalInvocationIdX,
    GlobalInvocationIdY,
    SubgroupLocalInvocationId,

    AddF32(ValueId, ValueId),
    SubF32(ValueId, ValueId),
    MulF32(ValueId, ValueId),
    FmaF32(ValueId, ValueId, ValueId),
    RcpF32(ValueId),
    MinF32(ValueId, ValueId),
    MaxF32(ValueId, ValueId),

    AddU32(ValueId, ValueId),
    SubU32(ValueId, ValueId),
    MulU32(ValueId, ValueId),
    AndU32(ValueId, ValueId),
    OrU32(ValueId, ValueId),
    ShlU32(ValueId, ValueId),
    ShrU32(ValueId, ValueId),

    CvtU32ToF32(ValueId),
    CvtF32ToU32(ValueId),
    BitcastU32ToF32(ValueId),
    BitcastF32ToU32(ValueId),

    CmpLtF32(ValueId, ValueId),
    CmpLeF32(ValueId, ValueId),
    CmpGtF32(ValueId, ValueId),
    CmpGeF32(ValueId, ValueId),
    CmpEqF32(ValueId, ValueId),
    CmpLtU32(ValueId, ValueId),
    CmpEqU32(ValueId, ValueId),
    Select {
        cond: ValueId,
        if_true: ValueId,
        if_false: ValueId,
    },

    MakeVec3F32(ValueId, ValueId, ValueId),
    MakeVec4F32(ValueId, ValueId, ValueId, ValueId),
    ExtractVecF32 {
        vec: ValueId,
        index: u32,
    },

    LoadStorageF32 {
        binding: u32,
        index: ValueId,
    },
    LoadStorageU32 {
        binding: u32,
        index: ValueId,
    },
    StoreStorageF32 {
        binding: u32,
        index: ValueId,
        value: ValueId,
    },
    StoreStorageU32 {
        binding: u32,
        index: ValueId,
        value: ValueId,
    },

    // Pre-lowering Wave64 / WWM operations
    Wave64ExecMask,
    Wave64Ballot {
        pred: ValueId,
    },
    Wave64Wqm {
        mask: ValueId,
    },

    // Lowered portable subgroup operations (Wave32 & Wave64 targets)
    SubgroupBallot {
        pred: ValueId,
    },
    SubgroupBallotLo {
        pred: ValueId,
    },
    SubgroupBallotHi {
        pred: ValueId,
    },
    WaveSplitMaskLo {
        mask64: ValueId,
    },
    WaveSplitMaskHi {
        mask64: ValueId,
    },
    SubgroupQuadBroadcast {
        val: ValueId,
        lane: u32,
    },
    SubgroupQuadSwapHorizontal(ValueId),
    SubgroupQuadSwapVertical(ValueId),
    SubgroupQuadSwapDiagonal(ValueId),
    SubgroupWqmNative(ValueId),

    // Pre-lowering hardware RT op (from RDNA2 IMAGE_BVH64_INTERSECT_RAY 0xE6)
    Bvh64IntersectRay {
        accel_binding: u32,
        node_ptr: ValueId,
        tmax: ValueId,
        origin: ValueId,
        dir: ValueId,
        inv_dir: ValueId,
    },

    // Lowered SPV_KHR_ray_query ops
    RayQueryInit {
        accel_binding: u32,
        ray_flags: ValueId,
        cull_mask: ValueId,
        origin: ValueId,
        tmin: ValueId,
        dir: ValueId,
        tmax: ValueId,
    },
    RayQueryProceed {
        rq: ValueId,
    },
    RayQueryCommittedHit {
        rq: ValueId,
    },
    RayQueryCommittedT {
        rq: ValueId,
    },
    RayQueryCommittedBarycentrics {
        rq: ValueId,
    },
    RayQueryCommittedFrontFace {
        rq: ValueId,
    },
}

/// Basic block control-flow terminator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrTerminator {
    Branch(BlockId),
    CondBranch {
        cond: ValueId,
        true_target: BlockId,
        false_target: BlockId,
        merge_block: Option<BlockId>,
    },
    LoopBranch {
        cond: ValueId,
        body_target: BlockId,
        exit_target: BlockId,
        continue_target: BlockId,
    },
    Return,
}

/// Structured SSA basic block.
#[derive(Debug, Clone, PartialEq)]
pub struct IrBlock {
    pub id: BlockId,
    pub label: String,
    pub ops: Vec<IrInst>,
    pub terminator: IrTerminator,
}

/// Complete shader module in ReXS SSA IR.
#[derive(Debug, Clone, PartialEq)]
pub struct ShaderModule {
    pub name: String,
    pub stage: ShaderStage,
    pub workgroup_size: [u32; 3],
    pub bindings: Vec<BindingDesc>,
    pub blocks: Vec<IrBlock>,
    pub next_value_id: u32,
    pub cfg_structurized: bool,
    pub telemetry: PassTelemetry,
}

impl ShaderModule {
    /// Creates an empty `ShaderModule` with a single `entry` block.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        stage: ShaderStage,
        workgroup_size: [u32; 3],
        bindings: Vec<BindingDesc>,
    ) -> Self {
        Self {
            name: name.into(),
            stage,
            workgroup_size,
            bindings,
            blocks: vec![IrBlock {
                id: BlockId(0),
                label: "entry".to_owned(),
                ops: Vec::new(),
                terminator: IrTerminator::Return,
            }],
            next_value_id: 1,
            cfg_structurized: false,
            telemetry: PassTelemetry::default(),
        }
    }

    pub fn alloc_value(&mut self) -> ValueId {
        let id = ValueId(self.next_value_id);
        self.next_value_id += 1;
        id
    }

    pub fn push_op(
        &mut self,
        block: BlockId,
        ty: IrType,
        op: IrOp,
        stage_tag: StageTag,
    ) -> ValueId {
        let res = self.alloc_value();
        if let Some(blk) = self.blocks.iter_mut().find(|b| b.id == block) {
            blk.ops.push(IrInst {
                result: Some(res),
                ty,
                op,
                stage_tag,
            });
        }
        res
    }

    pub fn push_void_op(&mut self, block: BlockId, op: IrOp, stage_tag: StageTag) {
        if let Some(blk) = self.blocks.iter_mut().find(|b| b.id == block) {
            blk.ops.push(IrInst {
                result: None,
                ty: IrType::Void,
                op,
                stage_tag,
            });
        }
    }

    /// Maps `(sbase_or_srsrc / 4)` to the matching descriptor binding index.
    #[must_use]
    pub fn binding_for_srsrc(&self, srsrc_sgpr: u8) -> u32 {
        let slot = u32::from(srsrc_sgpr / 4);
        self.bindings.get(slot as usize).map_or(slot, |b| b.binding)
    }
}

/// Lifts a decoded RDNA2 instruction stream into typed ReXS SSA IR.
///
/// ABI convention for lifted compute kernels:
/// - `v0`: `GlobalInvocationId.x` (`u32`)
/// - `v1` (when `workgroup_size[1] > 1`): `GlobalInvocationId.y` (`u32`)
/// - `s[0..3]`, `s[4..7]`, `s[8..11]`: descriptor bindings `0`, `1`, `2`
pub fn lift_rdna2_to_ir(
    name: impl Into<String>,
    stage: ShaderStage,
    workgroup_size: [u32; 3],
    bindings: Vec<BindingDesc>,
    insns: &[Rdna2Instruction],
) -> Result<ShaderModule, RexsError> {
    if insns.is_empty() {
        return Err(RexsError::invalid_input(
            "shader::ir",
            "cannot lift empty RDNA2 instruction slice",
        ));
    }

    let mut module = ShaderModule::new(name, stage, workgroup_size, bindings);
    let entry = BlockId(0);

    let mut vgpr_val: BTreeMap<u8, (ValueId, IrType)> = BTreeMap::new();
    let mut sgpr_val: BTreeMap<u8, (ValueId, IrType)> = BTreeMap::new();
    let mut vcc_cond: Option<ValueId> = None;

    let gid_x = module.push_op(
        entry,
        IrType::U32,
        IrOp::GlobalInvocationIdX,
        StageTag::Shared,
    );
    vgpr_val.insert(0, (gid_x, IrType::U32));
    if workgroup_size[1] > 1 {
        let gid_y = module.push_op(
            entry,
            IrType::U32,
            IrOp::GlobalInvocationIdY,
            StageTag::Shared,
        );
        vgpr_val.insert(1, (gid_y, IrType::U32));
    }

    for insn in insns {
        match &insn.kind {
            Rdna2InsnKind::ScalarAlu { op, sdst, src0, .. } => match op {
                ScalarAluOp::SWqmB64 => {
                    let exec_mask =
                        module.push_op(entry, IrType::U64, IrOp::Wave64ExecMask, StageTag::Shared);
                    let wqm = module.push_op(
                        entry,
                        IrType::U64,
                        IrOp::Wave64Wqm { mask: exec_mask },
                        StageTag::Shared,
                    );
                    if let Rdna2Operand::Sgpr(s) = sdst {
                        sgpr_val.insert(*s, (wqm, IrType::U64));
                    }
                }
                ScalarAluOp::SMovB32 => {
                    if let Rdna2Operand::Sgpr(s) = sdst {
                        let v =
                            resolve_operand_u32(&mut module, entry, *src0, &vgpr_val, &sgpr_val);
                        sgpr_val.insert(*s, (v, IrType::U32));
                    }
                }
                _ => {}
            },
            Rdna2InsnKind::VectorAlu {
                op,
                vdst,
                src0,
                src1,
                src2,
            } => {
                lift_vector_alu(
                    &mut module,
                    entry,
                    *op,
                    *vdst,
                    *src0,
                    *src1,
                    *src2,
                    vcc_cond,
                    &mut vgpr_val,
                    &sgpr_val,
                )?;
            }
            Rdna2InsnKind::VectorCmp { op, src0, src1, .. } => {
                let a = resolve_operand_f32(&mut module, entry, *src0, &vgpr_val, &sgpr_val);
                let b = resolve_operand_f32(&mut module, entry, *src1, &vgpr_val, &sgpr_val);
                let cmp_op = match op {
                    VectorCmpOp::VCmpLtF32 => IrOp::CmpLtF32(a, b),
                    VectorCmpOp::VCmpLeF32 => IrOp::CmpLeF32(a, b),
                    VectorCmpOp::VCmpGtF32 => IrOp::CmpGtF32(a, b),
                    VectorCmpOp::VCmpGeF32 => IrOp::CmpGeF32(a, b),
                    VectorCmpOp::VCmpEqF32 => IrOp::CmpEqF32(a, b),
                    VectorCmpOp::VCmpLtU32 => {
                        let ua =
                            resolve_operand_u32(&mut module, entry, *src0, &vgpr_val, &sgpr_val);
                        let ub =
                            resolve_operand_u32(&mut module, entry, *src1, &vgpr_val, &sgpr_val);
                        IrOp::CmpLtU32(ua, ub)
                    }
                    _ => IrOp::CmpLtF32(a, b),
                };
                vcc_cond = Some(module.push_op(entry, IrType::Bool, cmp_op, StageTag::Shared));
            }
            Rdna2InsnKind::Memory {
                op,
                data_reg,
                addr_reg,
                sbase_or_srsrc,
                ..
            } => {
                let binding = module.binding_for_srsrc(*sbase_or_srsrc);
                let idx_val = vgpr_val.get(addr_reg).map(|(v, _)| *v).unwrap_or_else(|| {
                    module.push_op(entry, IrType::U32, IrOp::ConstU32(0), StageTag::Shared)
                });
                let is_u32_buf = module
                    .bindings
                    .iter()
                    .find(|b| b.binding == binding)
                    .is_some_and(|b| matches!(b.kind, BindingKind::StorageBufferU32 { .. }));

                match op {
                    MemOp::BufferLoadDword | MemOp::GlobalLoadDword => {
                        if is_u32_buf {
                            let loaded = module.push_op(
                                entry,
                                IrType::U32,
                                IrOp::LoadStorageU32 {
                                    binding,
                                    index: idx_val,
                                },
                                StageTag::Shared,
                            );
                            vgpr_val.insert(*data_reg, (loaded, IrType::U32));
                        } else {
                            let loaded = module.push_op(
                                entry,
                                IrType::F32,
                                IrOp::LoadStorageF32 {
                                    binding,
                                    index: idx_val,
                                },
                                StageTag::Shared,
                            );
                            vgpr_val.insert(*data_reg, (loaded, IrType::F32));
                        }
                    }
                    MemOp::BufferStoreDword | MemOp::GlobalStoreDword => {
                        if is_u32_buf {
                            let val = resolve_operand_u32(
                                &mut module,
                                entry,
                                Rdna2Operand::Vgpr(*data_reg),
                                &vgpr_val,
                                &sgpr_val,
                            );
                            module.push_void_op(
                                entry,
                                IrOp::StoreStorageU32 {
                                    binding,
                                    index: idx_val,
                                    value: val,
                                },
                                StageTag::Shared,
                            );
                        } else {
                            let val = resolve_operand_f32(
                                &mut module,
                                entry,
                                Rdna2Operand::Vgpr(*data_reg),
                                &vgpr_val,
                                &sgpr_val,
                            );
                            module.push_void_op(
                                entry,
                                IrOp::StoreStorageF32 {
                                    binding,
                                    index: idx_val,
                                    value: val,
                                },
                                StageTag::Shared,
                            );
                        }
                    }
                    _ => {}
                }
            }
            Rdna2InsnKind::Bvh64IntersectRay(desc) => {
                let accel_binding = module.binding_for_srsrc(desc.srsrc_sgpr);
                let node_ptr =
                    module.push_op(entry, IrType::U64, IrOp::ConstU64(0), StageTag::Shared);
                let tmax = resolve_vgpr_f32(&mut module, entry, desc.tmax_vgpr, &vgpr_val);
                let ox = resolve_vgpr_f32(&mut module, entry, desc.origin_vgpr_xyz.0, &vgpr_val);
                let oy = resolve_vgpr_f32(&mut module, entry, desc.origin_vgpr_xyz.1, &vgpr_val);
                let oz = resolve_vgpr_f32(&mut module, entry, desc.origin_vgpr_xyz.2, &vgpr_val);
                let origin = module.push_op(
                    entry,
                    IrType::Vec3F32,
                    IrOp::MakeVec3F32(ox, oy, oz),
                    StageTag::Shared,
                );

                let dx = resolve_vgpr_f32(&mut module, entry, desc.dir_vgpr_xyz.0, &vgpr_val);
                let dy = resolve_vgpr_f32(&mut module, entry, desc.dir_vgpr_xyz.1, &vgpr_val);
                let dz = resolve_vgpr_f32(&mut module, entry, desc.dir_vgpr_xyz.2, &vgpr_val);
                let dir = module.push_op(
                    entry,
                    IrType::Vec3F32,
                    IrOp::MakeVec3F32(dx, dy, dz),
                    StageTag::Shared,
                );

                let ix = resolve_vgpr_f32(&mut module, entry, desc.inv_dir_vgpr_xyz.0, &vgpr_val);
                let iy = resolve_vgpr_f32(&mut module, entry, desc.inv_dir_vgpr_xyz.1, &vgpr_val);
                let iz = resolve_vgpr_f32(&mut module, entry, desc.inv_dir_vgpr_xyz.2, &vgpr_val);
                let inv_dir = module.push_op(
                    entry,
                    IrType::Vec3F32,
                    IrOp::MakeVec3F32(ix, iy, iz),
                    StageTag::Shared,
                );

                let hit_vec = module.push_op(
                    entry,
                    IrType::Vec4F32,
                    IrOp::Bvh64IntersectRay {
                        accel_binding,
                        node_ptr,
                        tmax,
                        origin,
                        dir,
                        inv_dir,
                    },
                    StageTag::Shared,
                );

                // Extract (t_hit, bary_u, bary_v, hit_flag) into v[vdst..vdst+3].
                for lane in 0..4u32 {
                    let comp = module.push_op(
                        entry,
                        IrType::F32,
                        IrOp::ExtractVecF32 {
                            vec: hit_vec,
                            index: lane,
                        },
                        StageTag::Shared,
                    );
                    vgpr_val.insert(
                        desc.vdst_vgpr.saturating_add(lane as u8),
                        (comp, IrType::F32),
                    );
                }
            }
            Rdna2InsnKind::ScalarCtrl {
                op: ScalarCtrlOp::SEndpgm,
                ..
            } => break,
            _ => {}
        }
    }

    Ok(module)
}

#[allow(clippy::too_many_arguments)]
fn lift_vector_alu(
    module: &mut ShaderModule,
    entry: BlockId,
    op: VectorAluOp,
    vdst: u8,
    src0: Rdna2Operand,
    src1: Option<Rdna2Operand>,
    src2: Option<Rdna2Operand>,
    vcc_cond: Option<ValueId>,
    vgpr_val: &mut BTreeMap<u8, (ValueId, IrType)>,
    sgpr_val: &BTreeMap<u8, (ValueId, IrType)>,
) -> Result<(), RexsError> {
    match op {
        VectorAluOp::VNop => {}
        VectorAluOp::VMovB32 => {
            if let Some((val, ty)) = try_existing_operand(src0, vgpr_val, sgpr_val) {
                vgpr_val.insert(vdst, (val, ty));
            } else if matches!(
                src0,
                Rdna2Operand::InlineFloatBits(_) | Rdna2Operand::Literal32(_)
            ) {
                let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
                vgpr_val.insert(vdst, (f, IrType::F32));
            } else {
                let u = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
                vgpr_val.insert(vdst, (u, IrType::U32));
            }
        }
        VectorAluOp::VAddF32 => {
            let a = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_f32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineFloatBits(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(entry, IrType::F32, IrOp::AddF32(a, b), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VSubF32 => {
            let a = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_f32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineFloatBits(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(entry, IrType::F32, IrOp::SubF32(a, b), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VMulF32 => {
            let a = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_f32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineFloatBits(1.0f32.to_bits())),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(entry, IrType::F32, IrOp::MulF32(a, b), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VFmaF32 => {
            let a = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_f32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineFloatBits(1.0f32.to_bits())),
                vgpr_val,
                sgpr_val,
            );
            let c = resolve_operand_f32(
                module,
                entry,
                src2.unwrap_or(Rdna2Operand::InlineFloatBits(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(entry, IrType::F32, IrOp::FmaF32(a, b, c), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VFmacF32 => {
            let a = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_f32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineFloatBits(1.0f32.to_bits())),
                vgpr_val,
                sgpr_val,
            );
            let c = resolve_vgpr_f32(module, entry, vdst, vgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::FmaF32(a, b, c), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VCvtF32U32 => {
            let u = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::CvtU32ToF32(u), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VCvtU32F32 => {
            let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::U32, IrOp::CvtF32ToU32(f), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VRcpF32 => {
            let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::RcpF32(f), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VMinF32 => {
            let a = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_f32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineFloatBits(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(entry, IrType::F32, IrOp::MinF32(a, b), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VMaxF32 => {
            let a = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_f32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineFloatBits(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(entry, IrType::F32, IrOp::MaxF32(a, b), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VAddNcU32 => {
            let a = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(entry, IrType::U32, IrOp::AddU32(a, b), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VLshlrevB32 => {
            // RDNA2 v_lshlrev_b32 vdst, shift(src0), val(src1) => src1 << src0
            let shift = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let val = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(
                entry,
                IrType::U32,
                IrOp::ShlU32(val, shift),
                StageTag::Shared,
            );
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VAndB32 => {
            let a = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(entry, IrType::U32, IrOp::AndU32(a, b), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VOrB32 => {
            let a = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(entry, IrType::U32, IrOp::OrU32(a, b), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VCndmaskB32 => {
            let cond = vcc_cond.unwrap_or_else(|| {
                module.push_op(
                    entry,
                    IrType::Bool,
                    IrOp::ConstBool(false),
                    StageTag::Shared,
                )
            });
            let (if_false, ty_false) = resolve_operand_any(module, entry, src0, vgpr_val, sgpr_val);
            let (if_true, ty_true) = resolve_operand_any(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let out_ty = if ty_true == IrType::F32 || ty_false == IrType::F32 {
                IrType::F32
            } else {
                IrType::U32
            };
            let if_true_cast = coerce_type(module, entry, if_true, ty_true, out_ty);
            let if_false_cast = coerce_type(module, entry, if_false, ty_false, out_ty);
            let r = module.push_op(
                entry,
                out_ty,
                IrOp::Select {
                    cond,
                    if_true: if_true_cast,
                    if_false: if_false_cast,
                },
                StageTag::Shared,
            );
            vgpr_val.insert(vdst, (r, out_ty));
        }
        other => {
            return Err(RexsError::new(
                ErrorKind::Unsupported,
                "shader::ir",
                format!("unsupported RDNA2 vector ALU op in lifter: {other:?}"),
            ));
        }
    }
    Ok(())
}

fn try_existing_operand(
    op: Rdna2Operand,
    vgpr_val: &BTreeMap<u8, (ValueId, IrType)>,
    sgpr_val: &BTreeMap<u8, (ValueId, IrType)>,
) -> Option<(ValueId, IrType)> {
    match op {
        Rdna2Operand::Vgpr(v) => vgpr_val.get(&v).copied(),
        Rdna2Operand::Sgpr(s) => sgpr_val.get(&s).copied(),
        _ => None,
    }
}

fn resolve_operand_any(
    module: &mut ShaderModule,
    entry: BlockId,
    op: Rdna2Operand,
    vgpr_val: &BTreeMap<u8, (ValueId, IrType)>,
    sgpr_val: &BTreeMap<u8, (ValueId, IrType)>,
) -> (ValueId, IrType) {
    if let Some(found) = try_existing_operand(op, vgpr_val, sgpr_val) {
        return found;
    }
    match op {
        Rdna2Operand::InlineFloatBits(bits) | Rdna2Operand::Literal32(bits) => {
            let v = module.push_op(
                entry,
                IrType::F32,
                IrOp::ConstF32(f32::from_bits(bits)),
                StageTag::Shared,
            );
            (v, IrType::F32)
        }
        Rdna2Operand::InlineInt(i) => {
            let v = module.push_op(
                entry,
                IrType::U32,
                IrOp::ConstU32(i as u32),
                StageTag::Shared,
            );
            (v, IrType::U32)
        }
        _ => {
            let v = module.push_op(entry, IrType::U32, IrOp::ConstU32(0), StageTag::Shared);
            (v, IrType::U32)
        }
    }
}

fn coerce_type(
    module: &mut ShaderModule,
    entry: BlockId,
    val: ValueId,
    from: IrType,
    to: IrType,
) -> ValueId {
    if from == to {
        return val;
    }
    match (from, to) {
        (IrType::U32, IrType::F32) => module.push_op(
            entry,
            IrType::F32,
            IrOp::BitcastU32ToF32(val),
            StageTag::Shared,
        ),
        (IrType::F32, IrType::U32) => module.push_op(
            entry,
            IrType::U32,
            IrOp::BitcastF32ToU32(val),
            StageTag::Shared,
        ),
        _ => val,
    }
}

fn resolve_vgpr_f32(
    module: &mut ShaderModule,
    entry: BlockId,
    vgpr: u8,
    vgpr_val: &BTreeMap<u8, (ValueId, IrType)>,
) -> ValueId {
    resolve_operand_f32(
        module,
        entry,
        Rdna2Operand::Vgpr(vgpr),
        vgpr_val,
        &BTreeMap::new(),
    )
}

fn resolve_operand_f32(
    module: &mut ShaderModule,
    entry: BlockId,
    op: Rdna2Operand,
    vgpr_val: &BTreeMap<u8, (ValueId, IrType)>,
    sgpr_val: &BTreeMap<u8, (ValueId, IrType)>,
) -> ValueId {
    match op {
        Rdna2Operand::Vgpr(v) => match vgpr_val.get(&v).copied() {
            Some((id, IrType::F32)) => id,
            Some((id, IrType::U32)) => module.push_op(
                entry,
                IrType::F32,
                IrOp::BitcastU32ToF32(id),
                StageTag::Shared,
            ),
            Some((id, _)) => id,
            None => module.push_op(entry, IrType::F32, IrOp::ConstF32(0.0), StageTag::Shared),
        },
        Rdna2Operand::Sgpr(s) => match sgpr_val.get(&s).copied() {
            Some((id, IrType::F32)) => id,
            Some((id, IrType::U32)) => module.push_op(
                entry,
                IrType::F32,
                IrOp::BitcastU32ToF32(id),
                StageTag::Shared,
            ),
            Some((id, _)) => id,
            None => module.push_op(entry, IrType::F32, IrOp::ConstF32(0.0), StageTag::Shared),
        },
        Rdna2Operand::InlineFloatBits(bits) | Rdna2Operand::Literal32(bits) => module.push_op(
            entry,
            IrType::F32,
            IrOp::ConstF32(f32::from_bits(bits)),
            StageTag::Shared,
        ),
        Rdna2Operand::InlineInt(0) => {
            module.push_op(entry, IrType::F32, IrOp::ConstF32(0.0), StageTag::Shared)
        }
        Rdna2Operand::InlineInt(i) => module.push_op(
            entry,
            IrType::F32,
            IrOp::ConstF32(i as f32),
            StageTag::Shared,
        ),
        _ => module.push_op(entry, IrType::F32, IrOp::ConstF32(0.0), StageTag::Shared),
    }
}

fn resolve_operand_u32(
    module: &mut ShaderModule,
    entry: BlockId,
    op: Rdna2Operand,
    vgpr_val: &BTreeMap<u8, (ValueId, IrType)>,
    sgpr_val: &BTreeMap<u8, (ValueId, IrType)>,
) -> ValueId {
    match op {
        Rdna2Operand::Vgpr(v) => match vgpr_val.get(&v).copied() {
            Some((id, IrType::U32)) => id,
            Some((id, IrType::F32)) => module.push_op(
                entry,
                IrType::U32,
                IrOp::BitcastF32ToU32(id),
                StageTag::Shared,
            ),
            Some((id, _)) => id,
            None => module.push_op(entry, IrType::U32, IrOp::ConstU32(0), StageTag::Shared),
        },
        Rdna2Operand::Sgpr(s) => match sgpr_val.get(&s).copied() {
            Some((id, IrType::U32)) => id,
            Some((id, IrType::F32)) => module.push_op(
                entry,
                IrType::U32,
                IrOp::BitcastF32ToU32(id),
                StageTag::Shared,
            ),
            Some((id, _)) => id,
            None => module.push_op(entry, IrType::U32, IrOp::ConstU32(0), StageTag::Shared),
        },
        Rdna2Operand::InlineInt(i) => module.push_op(
            entry,
            IrType::U32,
            IrOp::ConstU32(i as u32),
            StageTag::Shared,
        ),
        Rdna2Operand::Literal32(bits) | Rdna2Operand::InlineFloatBits(bits) => {
            module.push_op(entry, IrType::U32, IrOp::ConstU32(bits), StageTag::Shared)
        }
        _ => module.push_op(entry, IrType::U32, IrOp::ConstU32(0), StageTag::Shared),
    }
}
