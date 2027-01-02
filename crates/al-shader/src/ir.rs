//! Typed SSA intermediate representation and RDNA2-to-IR lifter for `al-shader`.
//!
//! Pipeline order (CHARTER §5):
//! `Decode (RDNA2) -> Stage De-Merge -> Typed SSA IR -> Pre-CFG Wave64->32 & WWM Lowering -> Inline RayQuery Lowering -> CFG Structurization -> SPIR-V 1.5 Emit`.

use crate::rdna2::{
    BvhIntersectRayDesc, ImageSampleDesc, MemOp, MtbufDesc, Rdna2InsnKind, Rdna2Instruction,
    Rdna2Operand, ScalarAluOp, ScalarCmpOp, ScalarCtrlOp, VectorAluOp, VectorCmpOp, VintrpOp,
    Vop3pDesc, Vop3pOp,
};
use al_core::{AlError, ErrorKind};
use std::collections::{BTreeMap, HashSet};

/// Logical shader stage, including merged console pipeline stages prior to de-merging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderStage {
    Compute,
    Vertex,
    Hull,
    Domain,
    Geometry,
    Fragment,
    Amplification,
    Mesh,
    MergedVsHs,
    MergedVsGs,
    RayGeneration,
    Intersection,
    AnyHit,
    ClosestHit,
    Miss,
    Callable,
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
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
    UniformBuffer { vec4_count: u32 },
    AccelerationStructure,
    SampledImage2d,
    SampledDepthImage2d,
    SampledImage2dArray,
    StorageImage2d,
    Sampler,
    BindlessStorageBufferArray { readonly: bool },
    BindlessSamplerArray,
}

/// Wave/subgroup collective or scan operation kind mapped to SPIR-V `GroupNonUniform` ops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubgroupOpKind {
    AddF32,
    AddI32,
    AddU32,
    MulF32,
    MulI32,
    MinF32,
    MinI32,
    MinU32,
    MaxF32,
    MaxI32,
    MaxU32,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
}

/// `GroupOperation` mode for SPIR-V `GroupNonUniform` arithmetic and bitwise instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubgroupScanMode {
    Reduce,
    InclusiveScan,
    ExclusiveScan,
}

/// Resource descriptor binding in descriptor set 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingDesc {
    pub set: u32,
    pub binding: u32,
    pub kind: BindingKind,
    pub name: String,
}

/// Graphics stage input attribute / interpolant mapped into initial RDNA2 VGPRs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageInputAttr {
    pub location: u32,
    pub ty: IrType,
    pub base_vgpr: u8,
}

/// Compiler pass counters attached to `ShaderModule` for telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PassTelemetry {
    pub stages_demerged: u64,
    pub wave64_ops_lowered: u64,
    pub wqm_ops_lowered: u64,
    pub bvh64_ops_lowered: u64,
    pub ray_query_ops_emitted: u64,
    pub image_sample_ops: u64,
    pub bindless_image_samples: u64,
    pub uniform_loads: u64,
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
    VertexIndex,
    InstanceIndex,

    // Graphics stage I/O
    LoadInput {
        location: u32,
    },
    StoreBuiltInPosition(ValueId),
    StoreOutput {
        location: u32,
        value: ValueId,
    },

    AddF32(ValueId, ValueId),
    SubF32(ValueId, ValueId),
    MulF32(ValueId, ValueId),
    FmaF32(ValueId, ValueId, ValueId),
    NegF32(ValueId),
    AbsF32(ValueId),
    Exp2F32(ValueId),
    Log2F32(ValueId),
    SinF32(ValueId),
    CosF32(ValueId),
    FloorF32(ValueId),
    CeilF32(ValueId),
    TruncF32(ValueId),
    FractF32(ValueId),
    RoundEvenF32(ValueId),
    RcpF32(ValueId),
    RsqF32(ValueId),
    SqrtF32(ValueId),
    MinF32(ValueId, ValueId),
    MaxF32(ValueId, ValueId),
    Med3F32(ValueId, ValueId, ValueId),

    AddU32(ValueId, ValueId),
    SubU32(ValueId, ValueId),
    MulU32(ValueId, ValueId),
    AndU32(ValueId, ValueId),
    OrU32(ValueId, ValueId),
    XorU32(ValueId, ValueId),
    ShlU32(ValueId, ValueId),
    ShrU32(ValueId, ValueId),
    AshrI32(ValueId, ValueId),
    PackHalf2x16(ValueId),
    UnpackHalf2x16(ValueId),
    BfeU32 {
        base: ValueId,
        offset: ValueId,
        width: ValueId,
    },
    BfeI32 {
        base: ValueId,
        offset: ValueId,
        width: ValueId,
    },
    BfiB32 {
        mask: ValueId,
        insert: ValueId,
        base: ValueId,
    },
    FrexpMantF32(ValueId),
    LdexpF32 {
        mant: ValueId,
        exp_bits: ValueId,
    },

    CvtU32ToF32(ValueId),
    CvtF32ToU32(ValueId),
    CvtI32ToF32(ValueId),
    CvtF32ToI32(ValueId),
    BitcastU32ToF32(ValueId),
    BitcastF32ToU32(ValueId),

    CmpLtF32(ValueId, ValueId),
    CmpLeF32(ValueId, ValueId),
    CmpGtF32(ValueId, ValueId),
    CmpGeF32(ValueId, ValueId),
    CmpEqF32(ValueId, ValueId),
    CmpNeF32(ValueId, ValueId),
    CmpLtU32(ValueId, ValueId),
    CmpLeU32(ValueId, ValueId),
    CmpGtU32(ValueId, ValueId),
    CmpGeU32(ValueId, ValueId),
    CmpEqU32(ValueId, ValueId),
    CmpNeU32(ValueId, ValueId),
    CmpLtI32(ValueId, ValueId),
    CmpLeI32(ValueId, ValueId),
    CmpGtI32(ValueId, ValueId),
    CmpGeI32(ValueId, ValueId),
    Select {
        cond: ValueId,
        if_true: ValueId,
        if_false: ValueId,
    },
    Phi {
        incoming: Vec<(BlockId, ValueId)>,
    },

    MakeVec2F32(ValueId, ValueId),
    MakeVec3F32(ValueId, ValueId, ValueId),
    MakeVec4F32(ValueId, ValueId, ValueId, ValueId),
    ExtractVecF32 {
        vec: ValueId,
        index: u32,
    },

    SampleTexture2d {
        image_binding: u32,
        sampler_binding: u32,
        uv: ValueId,
        lod: Option<ValueId>,
    },
    SampleTexture2dArray {
        image_array_binding: u32,
        image_index: ValueId,
        sampler_binding: u32,
        uv: ValueId,
        lod: Option<ValueId>,
    },
    SampleTexture2dDref {
        image_binding: u32,
        sampler_binding: u32,
        uv: ValueId,
        dref: ValueId,
        explicit_lod_zero: bool,
    },
    GatherTexture2d {
        image_binding: u32,
        sampler_binding: u32,
        uv: ValueId,
        component: u32,
    },
    FetchTexture2d {
        image_binding: u32,
        x: ValueId,
        y: ValueId,
    },
    LoadStorageImage2d {
        image_binding: u32,
        x: ValueId,
        y: ValueId,
    },
    StoreStorageImage2d {
        image_binding: u32,
        x: ValueId,
        y: ValueId,
        value: ValueId,
    },

    UniformLoadScalar {
        binding: u32,
        dword_index: u32,
    },
    UniformLoadVec4 {
        binding: u32,
        vec4_index: u32,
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
    AtomicAddStorageU32 {
        binding: u32,
        index: ValueId,
        value: ValueId,
    },

    // Pre-lowering Wave64 / WWM operations
    Wave64ExecMask,
    Wave64Ballot {
        pred: ValueId,
    },
    Wave64BallotLo {
        pred: ValueId,
    },
    Wave64BallotHi {
        pred: ValueId,
    },
    Wave64BallotBitCount {
        pred: ValueId,
    },
    Wave64FAddReduce {
        val: ValueId,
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
    SubgroupBallotBitCount {
        pred: ValueId,
    },
    SubgroupFAddReduce {
        val: ValueId,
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

    // Pre-lowering hardware RT op (from RDNA2 IMAGE_BVH64_INTERSECT_RAY 0xE7)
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

    // SM 6.0-6.6 portable subgroup & bindless descriptor heap ops
    SubgroupSize,
    SubgroupElect,
    SubgroupAll {
        pred: ValueId,
    },
    SubgroupAny {
        pred: ValueId,
    },
    SubgroupBroadcastFirst {
        val: ValueId,
    },
    SubgroupShuffle {
        val: ValueId,
        lane: ValueId,
    },
    SubgroupGroupOp {
        kind: SubgroupOpKind,
        mode: SubgroupScanMode,
        val: ValueId,
    },
    SampleBindlessTexture2d {
        image_array_binding: u32,
        image_index: ValueId,
        image_non_uniform: bool,
        sampler_array_binding: u32,
        sampler_index: ValueId,
        sampler_non_uniform: bool,
        uv: ValueId,
        lod: Option<ValueId>,
    },
    LoadBindlessStorageU32 {
        buffer_array_binding: u32,
        buffer_index: ValueId,
        non_uniform: bool,
        element_index: ValueId,
    },
    StoreBindlessStorageU32 {
        buffer_array_binding: u32,
        buffer_index: ValueId,
        non_uniform: bool,
        element_index: ValueId,
        value: ValueId,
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
        true_target: BlockId,
        false_target: BlockId,
        merge_block: BlockId,
        continue_target: BlockId,
    },
    LoopHeaderBranch {
        target: BlockId,
        merge_block: BlockId,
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

/// Complete shader module in AnotherLayer SSA IR.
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

/// Resource class required by an RDNA2 instruction accessing an SGPR descriptor quad.
/// Used to disambiguate SGPR reuse across lifetimes in large shaders where the same
/// SGPR quad holds e.g. a buffer descriptor in one phase and an image descriptor in another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SrsrcAccessClass {
    /// SMEM scalar/buffer loads (`UniformLoadScalar` / `UniformLoadVec4`).
    UniformOrStorageBuffer,
    /// MUBUF / MTBUF / FLAT loads and stores (`LoadStorage*` / `StoreStorage*`).
    StorageBuffer,
    /// MUBUF atomic U32 operations (`AtomicAddStorageU32`).
    StorageBufferU32,
    /// MIMG `image_sample` / `image_gather4` / `image_sample_c`.
    SampledImage,
    /// MIMG sampler descriptor (`ssamp_sgpr`).
    Sampler,
    /// MIMG `image_load` / `image_store`.
    StorageImage,
    /// BVH64 ray intersection (`Bvh64IntersectRay`).
    AccelerationStructure,
}

fn binding_kind_matches_access(
    kind: BindingKind,
    access: SrsrcAccessClass,
    needs_write: bool,
) -> bool {
    match access {
        SrsrcAccessClass::UniformOrStorageBuffer => matches!(
            kind,
            BindingKind::UniformBuffer { .. }
                | BindingKind::StorageBufferF32 { .. }
                | BindingKind::StorageBufferU32 { .. }
        ),
        SrsrcAccessClass::StorageBuffer => matches!(
            kind,
            BindingKind::StorageBufferF32 { .. } | BindingKind::StorageBufferU32 { .. }
        ),
        SrsrcAccessClass::StorageBufferU32 => matches!(kind, BindingKind::StorageBufferU32 { .. }),
        SrsrcAccessClass::SampledImage => matches!(
            kind,
            BindingKind::SampledImage2d
                | BindingKind::SampledDepthImage2d
                | BindingKind::SampledImage2dArray
        ),
        SrsrcAccessClass::Sampler => matches!(kind, BindingKind::Sampler),
        SrsrcAccessClass::StorageImage => {
            if needs_write {
                matches!(
                    kind,
                    BindingKind::StorageImage2d
                        | BindingKind::StorageBufferF32 { .. }
                        | BindingKind::StorageBufferU32 { .. }
                )
            } else {
                matches!(
                    kind,
                    BindingKind::StorageImage2d | BindingKind::SampledImage2d
                )
            }
        }
        SrsrcAccessClass::AccelerationStructure => {
            matches!(kind, BindingKind::AccelerationStructure)
        }
    }
}

fn update_binding_for_access(kind: &mut BindingKind, needs_write: bool, min_ubo_vec4s: u32) {
    match kind {
        BindingKind::UniformBuffer { vec4_count } if min_ubo_vec4s > *vec4_count => {
            *vec4_count = min_ubo_vec4s;
        }
        BindingKind::StorageBufferF32 { readonly } | BindingKind::StorageBufferU32 { readonly }
            if needs_write =>
        {
            *readonly = false;
        }
        _ => {}
    }
}

/// Dedicated readonly `StorageBuffer` binding name emitted for vertex-shader
/// vertex-buffer fetches (`is_vs_vertex_fetch`) so they never collide with
/// root-signature `alr2_s*` bindings (such as `binding 0` CBVs/SRVs).
pub const ALR2_VS_VB0_BINDING_NAME: &str = "alr2_vs_vb0";

struct SrsrcBindingCtx {
    initial_bindings_empty: bool,
    disambig_bindings: BTreeMap<(u8, SrsrcAccessClass), u32>,
    dt_fallback_bindings: BTreeMap<(u8, u32, SrsrcAccessClass), u32>,
    vs_vb0_binding: Option<u32>,
    used_bindings: std::collections::BTreeSet<u32>,
    used_as_buffer: std::collections::BTreeSet<u32>,
    used_as_image: std::collections::BTreeSet<u32>,
}

impl SrsrcBindingCtx {
    fn new(initial_bindings_empty: bool) -> Self {
        Self {
            initial_bindings_empty,
            disambig_bindings: BTreeMap::new(),
            dt_fallback_bindings: BTreeMap::new(),
            vs_vb0_binding: None,
            used_bindings: std::collections::BTreeSet::new(),
            used_as_buffer: std::collections::BTreeSet::new(),
            used_as_image: std::collections::BTreeSet::new(),
        }
    }

    fn record_use(&mut self, binding: u32, access: SrsrcAccessClass) {
        self.used_bindings.insert(binding);
        match access {
            SrsrcAccessClass::UniformOrStorageBuffer
            | SrsrcAccessClass::StorageBuffer
            | SrsrcAccessClass::StorageBufferU32 => {
                self.used_as_buffer.insert(binding);
            }
            SrsrcAccessClass::SampledImage
            | SrsrcAccessClass::StorageImage
            | SrsrcAccessClass::AccelerationStructure => {
                self.used_as_image.insert(binding);
            }
            SrsrcAccessClass::Sampler => {}
        }
    }
}

fn is_root_sig_binding(b: &BindingDesc) -> bool {
    b.name.starts_with("alr2_s")
}

fn has_alr2_bindings(module: &ShaderModule) -> bool {
    module.bindings.iter().any(|b| b.name.starts_with("alr2_"))
}

/// Allocates (once per module) and reuses a dedicated readonly `StorageBuffer`
/// binding named `ALR2_VS_VB0_BINDING_NAME` (`"alr2_vs_vb0"`), appended after all
/// declared/root-signature bindings so VS vertex-buffer fetches never collide with
/// root-signature `alr2_s*` bindings (such as `binding 0` transform-matrix CBVs/SRVs).
fn resolve_vs_vb0_binding(module: &mut ShaderModule, ctx: &mut SrsrcBindingCtx) -> u32 {
    if let Some(binding) = ctx.vs_vb0_binding {
        return binding;
    }
    let mut next_binding = module
        .bindings
        .iter()
        .map(|b| b.binding)
        .max()
        .map_or(0, |m| m.saturating_add(1));
    while module.bindings.iter().any(|b| b.binding == next_binding) {
        next_binding = next_binding.saturating_add(1);
    }
    module.bindings.push(BindingDesc {
        set: 0,
        binding: next_binding,
        kind: BindingKind::StorageBufferF32 { readonly: true },
        name: ALR2_VS_VB0_BINDING_NAME.to_owned(),
    });
    ctx.vs_vb0_binding = Some(next_binding);
    ctx.record_use(next_binding, SrsrcAccessClass::StorageBuffer);
    next_binding
}

fn can_refine_root_binding(
    b: &BindingDesc,
    ctx: &SrsrcBindingCtx,
    access: SrsrcAccessClass,
    needs_write: bool,
) -> Option<BindingKind> {
    if !is_root_sig_binding(b) || ctx.used_as_buffer.contains(&b.binding) {
        return None;
    }
    match (access, b.kind) {
        (
            SrsrcAccessClass::SampledImage,
            BindingKind::StorageBufferU32 { readonly: true }
            | BindingKind::StorageBufferF32 { readonly: true },
        ) => Some(BindingKind::SampledImage2d),
        (
            SrsrcAccessClass::StorageImage,
            BindingKind::StorageBufferU32 { readonly: true }
            | BindingKind::StorageBufferF32 { readonly: true },
        ) if !needs_write => Some(BindingKind::SampledImage2d),
        (
            SrsrcAccessClass::StorageImage,
            BindingKind::StorageBufferU32 { readonly: false }
            | BindingKind::StorageBufferF32 { readonly: false },
        ) => Some(BindingKind::StorageImage2d),
        (
            SrsrcAccessClass::AccelerationStructure,
            BindingKind::StorageBufferU32 { readonly: true }
            | BindingKind::StorageBufferF32 { readonly: true },
        ) => Some(BindingKind::AccelerationStructure),
        _ => None,
    }
}

fn try_bind_root_entry(
    module: &mut ShaderModule,
    ctx: &mut SrsrcBindingCtx,
    idx: usize,
    access: SrsrcAccessClass,
    needs_write: bool,
    min_ubo_vec4s: u32,
) -> Option<u32> {
    let b = module.bindings.get_mut(idx)?;
    if !is_root_sig_binding(b) {
        return None;
    }
    if let Some(refined) = can_refine_root_binding(b, ctx, access, needs_write) {
        b.kind = refined;
        let binding = b.binding;
        ctx.record_use(binding, access);
        return Some(binding);
    }
    if binding_kind_matches_access(b.kind, access, needs_write) {
        if matches!(
            access,
            SrsrcAccessClass::UniformOrStorageBuffer
                | SrsrcAccessClass::StorageBuffer
                | SrsrcAccessClass::StorageBufferU32
        ) && ctx.used_as_image.contains(&b.binding)
        {
            return None;
        }
        update_binding_for_access(&mut b.kind, needs_write, min_ubo_vec4s);
        let binding = b.binding;
        ctx.record_use(binding, access);
        return Some(binding);
    }
    None
}

/// Resolves an SGPR descriptor quad to a descriptor binding whose `BindingKind` is
/// compatible with `access`. Supports `SMEM` descriptor-table indirection (where
/// `S_LOAD_DWORDX4`/`X8` loaded a descriptor from a root-table SGPR base into a
/// temporary SGPR quad) and disambiguates SGPR reuse across lifetimes onto fresh
/// non-colliding bindings appended to `module.bindings`.
fn resolve_srsrc_binding(
    module: &mut ShaderModule,
    ctx: &mut SrsrcBindingCtx,
    sgpr_desc_table: &BTreeMap<u8, (u8, u32)>,
    srsrc_sgpr: u8,
    access: SrsrcAccessClass,
    needs_write: bool,
    min_ubo_vec4s: u32,
) -> u32 {
    let slot = srsrc_sgpr / 4;
    if ctx.initial_bindings_empty {
        return u32::from(slot);
    }

    // 1. SMEM descriptor-table indirection: if `srsrc_sgpr` was loaded via
    //    `S_LOAD_DWORDX4`/`X8` from a descriptor-table base SGPR at `desc_idx = offset / 32`,
    //    resolve directly against the root-signature entries in `module.bindings`.
    if let Some(&(table_sbase, desc_idx)) = sgpr_desc_table.get(&srsrc_sgpr) {
        if access == SrsrcAccessClass::Sampler {
            let sampler_indices: Vec<usize> = module
                .bindings
                .iter()
                .enumerate()
                .filter(|(_, b)| is_root_sig_binding(b) && matches!(b.kind, BindingKind::Sampler))
                .map(|(i, _)| i)
                .collect();
            if let Some(&idx) = sampler_indices
                .get(desc_idx as usize)
                .or_else(|| sampler_indices.first())
            {
                let binding = module.bindings[idx].binding;
                ctx.record_use(binding, access);
                return binding;
            }
        } else {
            if let Some(binding) = try_bind_root_entry(
                module,
                ctx,
                desc_idx as usize,
                access,
                needs_write,
                min_ubo_vec4s,
            ) {
                return binding;
            }
            let matching_indices: Vec<usize> = module
                .bindings
                .iter()
                .enumerate()
                .filter(|(_, b)| {
                    if !is_root_sig_binding(b) {
                        return false;
                    }
                    let matches = binding_kind_matches_access(b.kind, access, needs_write)
                        && !(matches!(
                            access,
                            SrsrcAccessClass::UniformOrStorageBuffer
                                | SrsrcAccessClass::StorageBuffer
                                | SrsrcAccessClass::StorageBufferU32
                        ) && ctx.used_as_image.contains(&b.binding));
                    matches || can_refine_root_binding(b, ctx, access, needs_write).is_some()
                })
                .map(|(i, _)| i)
                .collect();
            if let Some(&idx) = matching_indices.get(desc_idx as usize) {
                if let Some(binding) =
                    try_bind_root_entry(module, ctx, idx, access, needs_write, min_ubo_vec4s)
                {
                    return binding;
                }
            }
        }

        // `desc_idx` lies outside the declared root-signature ranges (e.g. a shader
        // indexing past a declared `n=1` CBV range into an adjacent SRV/Sampler slot).
        // Preserve `(table_sbase, desc_idx)` in the emitted binding name so the runtime
        // can resolve `table_cpu_base + desc_idx * 32` with heap bounds checking.
        if let Some(&existing_binding) =
            ctx.dt_fallback_bindings
                .get(&(table_sbase, desc_idx, access))
        {
            if let Some(desc) = module
                .bindings
                .iter_mut()
                .find(|b| b.binding == existing_binding)
            {
                update_binding_for_access(&mut desc.kind, needs_write, min_ubo_vec4s);
            }
            ctx.record_use(existing_binding, access);
            return existing_binding;
        }
        let mut next_binding = module
            .bindings
            .iter()
            .map(|b| b.binding)
            .max()
            .map_or(0, |m| m.saturating_add(1));
        while module.bindings.iter().any(|b| b.binding == next_binding) {
            next_binding = next_binding.saturating_add(1);
        }
        let kind = match access {
            SrsrcAccessClass::UniformOrStorageBuffer => BindingKind::UniformBuffer {
                vec4_count: min_ubo_vec4s.max(16),
            },
            SrsrcAccessClass::StorageBuffer => BindingKind::StorageBufferF32 {
                readonly: !needs_write,
            },
            SrsrcAccessClass::StorageBufferU32 => BindingKind::StorageBufferU32 {
                readonly: !needs_write,
            },
            SrsrcAccessClass::SampledImage => BindingKind::SampledImage2d,
            SrsrcAccessClass::Sampler => BindingKind::Sampler,
            SrsrcAccessClass::StorageImage => BindingKind::StorageImage2d,
            SrsrcAccessClass::AccelerationStructure => BindingKind::AccelerationStructure,
        };
        module.bindings.push(BindingDesc {
            set: 0,
            binding: next_binding,
            kind,
            name: format!("alr2_dt_s{table_sbase}_i{desc_idx}_b{next_binding}"),
        });
        ctx.dt_fallback_bindings
            .insert((table_sbase, desc_idx, access), next_binding);
        ctx.record_use(next_binding, access);
        return next_binding;
    }

    if let Some(primary) = module.bindings.get_mut(usize::from(slot)) {
        if let Some(refined) = can_refine_root_binding(primary, ctx, access, needs_write) {
            primary.kind = refined;
            let binding = primary.binding;
            ctx.record_use(binding, access);
            return binding;
        }
        if binding_kind_matches_access(primary.kind, access, needs_write) {
            update_binding_for_access(&mut primary.kind, needs_write, min_ubo_vec4s);
            let binding = primary.binding;
            ctx.record_use(binding, access);
            return binding;
        }
    }

    if access == SrsrcAccessClass::Sampler {
        if let Some(b) = module
            .bindings
            .iter()
            .find(|b| is_root_sig_binding(b) && matches!(b.kind, BindingKind::Sampler))
        {
            let binding = b.binding;
            ctx.record_use(binding, access);
            return binding;
        }
    }

    if let Some(&existing_binding) = ctx.disambig_bindings.get(&(slot, access)) {
        if let Some(desc) = module
            .bindings
            .iter_mut()
            .find(|b| b.binding == existing_binding)
        {
            update_binding_for_access(&mut desc.kind, needs_write, min_ubo_vec4s);
        }
        ctx.record_use(existing_binding, access);
        return existing_binding;
    }

    let mut next_binding = module
        .bindings
        .iter()
        .map(|b| b.binding)
        .max()
        .map_or(0, |m| m.saturating_add(1));
    while module.bindings.iter().any(|b| b.binding == next_binding) {
        next_binding = next_binding.saturating_add(1);
    }
    let kind = match access {
        SrsrcAccessClass::UniformOrStorageBuffer => BindingKind::UniformBuffer {
            vec4_count: min_ubo_vec4s.max(16),
        },
        SrsrcAccessClass::StorageBuffer => BindingKind::StorageBufferF32 {
            readonly: !needs_write,
        },
        SrsrcAccessClass::StorageBufferU32 => BindingKind::StorageBufferU32 {
            readonly: !needs_write,
        },
        SrsrcAccessClass::SampledImage => BindingKind::SampledImage2d,
        SrsrcAccessClass::Sampler => BindingKind::Sampler,
        SrsrcAccessClass::StorageImage => BindingKind::StorageImage2d,
        SrsrcAccessClass::AccelerationStructure => BindingKind::AccelerationStructure,
    };
    module.bindings.push(BindingDesc {
        set: 0,
        binding: next_binding,
        kind,
        name: format!("alr2_disambig_s{slot}_b{next_binding}"),
    });
    ctx.disambig_bindings.insert((slot, access), next_binding);
    ctx.record_use(next_binding, access);
    next_binding
}

#[derive(Clone, Default)]
struct LifterRegState {
    vgpr_val: BTreeMap<u8, (ValueId, IrType)>,
    sgpr_val: BTreeMap<u8, (ValueId, IrType)>,
    sgpr_ballot_pred: BTreeMap<u8, ValueId>,
    /// Tracks SGPR descriptors loaded from a root descriptor table via
    /// `S_LOAD_DWORDX4` / `S_LOAD_DWORDX8`: `dst_sgpr -> (table_sbase, byte_offset / 32)`.
    sgpr_desc_table: BTreeMap<u8, (u8, u32)>,
    vcc_cond: Option<ValueId>,
    scc_cond: Option<ValueId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MtbufNumKind {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MtbufPacking {
    Bits8 { channels: u8 },
    Bits16 { channels: u8 },
    Bits32 { channels: u8 },
    Bits10_11_11,
    Bits11_11_10,
    Bits10_10_10_2,
    Bits2_10_10_10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MtbufFormatInfo {
    byte_size: u32,
    packing: MtbufPacking,
    num_kind: MtbufNumKind,
}

/// Decodes an AMD GFX10.3 (RDNA2) unified 7-bit `MTBUF` `FORMAT` field (word 0 bits `25:19`).
// Spec: AMD RDNA 2 Instruction Set Architecture Reference Guide (MTBUF Unified Format table).
fn mtbuf_format_info(format: u8) -> Option<MtbufFormatInfo> {
    let f = format & 0x7F;
    let info = match f {
        0x01 => MtbufFormatInfo {
            byte_size: 1,
            packing: MtbufPacking::Bits8 { channels: 1 },
            num_kind: MtbufNumKind::Unorm,
        },
        0x02 => MtbufFormatInfo {
            byte_size: 1,
            packing: MtbufPacking::Bits8 { channels: 1 },
            num_kind: MtbufNumKind::Snorm,
        },
        0x03 => MtbufFormatInfo {
            byte_size: 1,
            packing: MtbufPacking::Bits8 { channels: 1 },
            num_kind: MtbufNumKind::Uscaled,
        },
        0x04 => MtbufFormatInfo {
            byte_size: 1,
            packing: MtbufPacking::Bits8 { channels: 1 },
            num_kind: MtbufNumKind::Sscaled,
        },
        0x05 => MtbufFormatInfo {
            byte_size: 1,
            packing: MtbufPacking::Bits8 { channels: 1 },
            num_kind: MtbufNumKind::Uint,
        },
        0x06 => MtbufFormatInfo {
            byte_size: 1,
            packing: MtbufPacking::Bits8 { channels: 1 },
            num_kind: MtbufNumKind::Sint,
        },

        0x07 => MtbufFormatInfo {
            byte_size: 2,
            packing: MtbufPacking::Bits16 { channels: 1 },
            num_kind: MtbufNumKind::Unorm,
        },
        0x08 => MtbufFormatInfo {
            byte_size: 2,
            packing: MtbufPacking::Bits16 { channels: 1 },
            num_kind: MtbufNumKind::Snorm,
        },
        0x09 => MtbufFormatInfo {
            byte_size: 2,
            packing: MtbufPacking::Bits16 { channels: 1 },
            num_kind: MtbufNumKind::Uscaled,
        },
        0x0A => MtbufFormatInfo {
            byte_size: 2,
            packing: MtbufPacking::Bits16 { channels: 1 },
            num_kind: MtbufNumKind::Sscaled,
        },
        0x0B => MtbufFormatInfo {
            byte_size: 2,
            packing: MtbufPacking::Bits16 { channels: 1 },
            num_kind: MtbufNumKind::Uint,
        },
        0x0C => MtbufFormatInfo {
            byte_size: 2,
            packing: MtbufPacking::Bits16 { channels: 1 },
            num_kind: MtbufNumKind::Sint,
        },
        0x0D => MtbufFormatInfo {
            byte_size: 2,
            packing: MtbufPacking::Bits16 { channels: 1 },
            num_kind: MtbufNumKind::Float,
        },

        0x0E => MtbufFormatInfo {
            byte_size: 2,
            packing: MtbufPacking::Bits8 { channels: 2 },
            num_kind: MtbufNumKind::Unorm,
        },
        0x0F => MtbufFormatInfo {
            byte_size: 2,
            packing: MtbufPacking::Bits8 { channels: 2 },
            num_kind: MtbufNumKind::Snorm,
        },
        0x10 => MtbufFormatInfo {
            byte_size: 2,
            packing: MtbufPacking::Bits8 { channels: 2 },
            num_kind: MtbufNumKind::Uscaled,
        },
        0x11 => MtbufFormatInfo {
            byte_size: 2,
            packing: MtbufPacking::Bits8 { channels: 2 },
            num_kind: MtbufNumKind::Sscaled,
        },
        0x12 => MtbufFormatInfo {
            byte_size: 2,
            packing: MtbufPacking::Bits8 { channels: 2 },
            num_kind: MtbufNumKind::Uint,
        },
        0x13 => MtbufFormatInfo {
            byte_size: 2,
            packing: MtbufPacking::Bits8 { channels: 2 },
            num_kind: MtbufNumKind::Sint,
        },

        0x14 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits32 { channels: 1 },
            num_kind: MtbufNumKind::Uint,
        },
        0x15 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits32 { channels: 1 },
            num_kind: MtbufNumKind::Sint,
        },
        0x16 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits32 { channels: 1 },
            num_kind: MtbufNumKind::Float,
        },

        0x17 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits16 { channels: 2 },
            num_kind: MtbufNumKind::Unorm,
        },
        0x18 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits16 { channels: 2 },
            num_kind: MtbufNumKind::Snorm,
        },
        0x19 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits16 { channels: 2 },
            num_kind: MtbufNumKind::Uscaled,
        },
        0x1A => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits16 { channels: 2 },
            num_kind: MtbufNumKind::Sscaled,
        },
        0x1B => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits16 { channels: 2 },
            num_kind: MtbufNumKind::Uint,
        },
        0x1C => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits16 { channels: 2 },
            num_kind: MtbufNumKind::Sint,
        },
        0x1D => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits16 { channels: 2 },
            num_kind: MtbufNumKind::Float,
        },

        0x1E => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits10_11_11,
            num_kind: MtbufNumKind::Unorm,
        },
        0x1F => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits10_11_11,
            num_kind: MtbufNumKind::Snorm,
        },
        0x20 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits10_11_11,
            num_kind: MtbufNumKind::Uscaled,
        },
        0x21 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits10_11_11,
            num_kind: MtbufNumKind::Sscaled,
        },
        0x22 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits10_11_11,
            num_kind: MtbufNumKind::Uint,
        },
        0x23 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits10_11_11,
            num_kind: MtbufNumKind::Sint,
        },
        0x24 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits10_11_11,
            num_kind: MtbufNumKind::Float,
        },

        0x25 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits11_11_10,
            num_kind: MtbufNumKind::Unorm,
        },
        0x26 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits11_11_10,
            num_kind: MtbufNumKind::Snorm,
        },
        0x27 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits11_11_10,
            num_kind: MtbufNumKind::Uscaled,
        },
        0x28 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits11_11_10,
            num_kind: MtbufNumKind::Sscaled,
        },
        0x29 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits11_11_10,
            num_kind: MtbufNumKind::Uint,
        },
        0x2A => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits11_11_10,
            num_kind: MtbufNumKind::Sint,
        },
        0x2B => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits11_11_10,
            num_kind: MtbufNumKind::Float,
        },

        0x2C => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits10_10_10_2,
            num_kind: MtbufNumKind::Unorm,
        },
        0x2D => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits10_10_10_2,
            num_kind: MtbufNumKind::Snorm,
        },
        0x2E => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits10_10_10_2,
            num_kind: MtbufNumKind::Uscaled,
        },
        0x2F => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits10_10_10_2,
            num_kind: MtbufNumKind::Sscaled,
        },
        0x30 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits10_10_10_2,
            num_kind: MtbufNumKind::Uint,
        },
        0x31 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits10_10_10_2,
            num_kind: MtbufNumKind::Sint,
        },

        0x32 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits2_10_10_10,
            num_kind: MtbufNumKind::Unorm,
        },
        0x33 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits2_10_10_10,
            num_kind: MtbufNumKind::Snorm,
        },
        0x34 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits2_10_10_10,
            num_kind: MtbufNumKind::Uscaled,
        },
        0x35 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits2_10_10_10,
            num_kind: MtbufNumKind::Sscaled,
        },
        0x36 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits2_10_10_10,
            num_kind: MtbufNumKind::Uint,
        },
        0x37 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits2_10_10_10,
            num_kind: MtbufNumKind::Sint,
        },

        0x38 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits8 { channels: 4 },
            num_kind: MtbufNumKind::Unorm,
        },
        0x39 => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits8 { channels: 4 },
            num_kind: MtbufNumKind::Snorm,
        },
        0x3A => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits8 { channels: 4 },
            num_kind: MtbufNumKind::Uscaled,
        },
        0x3B => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits8 { channels: 4 },
            num_kind: MtbufNumKind::Sscaled,
        },
        0x3C => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits8 { channels: 4 },
            num_kind: MtbufNumKind::Uint,
        },
        0x3D => MtbufFormatInfo {
            byte_size: 4,
            packing: MtbufPacking::Bits8 { channels: 4 },
            num_kind: MtbufNumKind::Sint,
        },

        0x3E => MtbufFormatInfo {
            byte_size: 8,
            packing: MtbufPacking::Bits32 { channels: 2 },
            num_kind: MtbufNumKind::Uint,
        },
        0x3F => MtbufFormatInfo {
            byte_size: 8,
            packing: MtbufPacking::Bits32 { channels: 2 },
            num_kind: MtbufNumKind::Sint,
        },
        0x40 => MtbufFormatInfo {
            byte_size: 8,
            packing: MtbufPacking::Bits32 { channels: 2 },
            num_kind: MtbufNumKind::Float,
        },

        0x41 => MtbufFormatInfo {
            byte_size: 8,
            packing: MtbufPacking::Bits16 { channels: 4 },
            num_kind: MtbufNumKind::Unorm,
        },
        0x42 => MtbufFormatInfo {
            byte_size: 8,
            packing: MtbufPacking::Bits16 { channels: 4 },
            num_kind: MtbufNumKind::Snorm,
        },
        0x43 => MtbufFormatInfo {
            byte_size: 8,
            packing: MtbufPacking::Bits16 { channels: 4 },
            num_kind: MtbufNumKind::Uscaled,
        },
        0x44 => MtbufFormatInfo {
            byte_size: 8,
            packing: MtbufPacking::Bits16 { channels: 4 },
            num_kind: MtbufNumKind::Sscaled,
        },
        0x45 => MtbufFormatInfo {
            byte_size: 8,
            packing: MtbufPacking::Bits16 { channels: 4 },
            num_kind: MtbufNumKind::Uint,
        },
        0x46 => MtbufFormatInfo {
            byte_size: 8,
            packing: MtbufPacking::Bits16 { channels: 4 },
            num_kind: MtbufNumKind::Sint,
        },
        0x47 => MtbufFormatInfo {
            byte_size: 8,
            packing: MtbufPacking::Bits16 { channels: 4 },
            num_kind: MtbufNumKind::Float,
        },

        0x48 => MtbufFormatInfo {
            byte_size: 12,
            packing: MtbufPacking::Bits32 { channels: 3 },
            num_kind: MtbufNumKind::Uint,
        },
        0x49 => MtbufFormatInfo {
            byte_size: 12,
            packing: MtbufPacking::Bits32 { channels: 3 },
            num_kind: MtbufNumKind::Sint,
        },
        0x4A => MtbufFormatInfo {
            byte_size: 12,
            packing: MtbufPacking::Bits32 { channels: 3 },
            num_kind: MtbufNumKind::Float,
        },

        0x4B => MtbufFormatInfo {
            byte_size: 16,
            packing: MtbufPacking::Bits32 { channels: 4 },
            num_kind: MtbufNumKind::Uint,
        },
        0x4C => MtbufFormatInfo {
            byte_size: 16,
            packing: MtbufPacking::Bits32 { channels: 4 },
            num_kind: MtbufNumKind::Sint,
        },
        0x4D => MtbufFormatInfo {
            byte_size: 16,
            packing: MtbufPacking::Bits32 { channels: 4 },
            num_kind: MtbufNumKind::Float,
        },

        _ => return None,
    };
    Some(info)
}

/// Returns the memory footprint in bytes of an AMD GFX10.3 unified 7-bit `MTBUF` format.
/// Falls back to `fallback_comp_count * 4` for `0x00` or unrecognized format codes.
pub fn mtbuf_format_byte_size(format: u8, fallback_comp_count: u8) -> u32 {
    mtbuf_format_info(format)
        .map(|info| info.byte_size)
        .unwrap_or_else(|| u32::from(fallback_comp_count) * 4)
}

fn is_scalar_or_const_operand(op: Rdna2Operand) -> bool {
    matches!(
        op,
        Rdna2Operand::Sgpr(_)
            | Rdna2Operand::InlineInt(_)
            | Rdna2Operand::InlineFloatBits(_)
            | Rdna2Operand::Literal32(_)
    )
}

/// Infers the minimum vertex-buffer stride in bytes (rounded up to a multiple of 4,
/// minimum 4 bytes) from `v0`-indexed (or `v0`-derived via `V_MOV_B32`/`V_ADD_*_U32`)
/// `MUBUF` / `MTBUF` / `GLOBAL` loads in a vertex shader.
pub fn infer_vs_vertex_fetch_stride_bytes(insns: &[Rdna2Instruction]) -> u32 {
    let mut vidx_vgprs = [false; 256];
    vidx_vgprs[0] = true;
    let mut max_end_bytes = 0u32;
    for insn in insns {
        match &insn.kind {
            Rdna2InsnKind::VectorAlu {
                op,
                vdst,
                src0,
                src1,
                ..
            } => {
                let is_vidx = |operand: Rdna2Operand| matches!(operand, Rdna2Operand::Vgpr(v) if vidx_vgprs[usize::from(v)]);
                let propagates = match op {
                    VectorAluOp::VMovB32 => is_vidx(*src0),
                    VectorAluOp::VAddNcU32 | VectorAluOp::VAddCoCiU32 => {
                        let s1 = src1.unwrap_or(Rdna2Operand::InlineInt(0));
                        (is_vidx(*src0) && is_scalar_or_const_operand(s1))
                            || (is_vidx(s1) && is_scalar_or_const_operand(*src0))
                    }
                    _ => false,
                };
                vidx_vgprs[usize::from(*vdst)] = propagates;
            }
            Rdna2InsnKind::Memory {
                op,
                addr_reg,
                offset,
                is_scalar: false,
                offen,
                idxen,
                ..
            } if vidx_vgprs[usize::from(*addr_reg)] && !(*offen && !*idxen) => {
                let bytes = match op {
                    MemOp::BufferLoadDword | MemOp::GlobalLoadDword => 4,
                    MemOp::BufferLoadDwordx2 => 8,
                    MemOp::BufferLoadDwordx3 => 12,
                    MemOp::BufferLoadDwordx4 | MemOp::GlobalLoadDwordx4 => 16,
                    _ => 0,
                };
                if bytes > 0 {
                    let end = ((*offset).max(0) as u32).saturating_add(bytes);
                    max_end_bytes = max_end_bytes.max(end);
                }
            }
            Rdna2InsnKind::Mtbuf(desc)
                if !desc.op.is_store() && vidx_vgprs[usize::from(desc.vaddr)] =>
            {
                let bytes = mtbuf_format_byte_size(desc.format, desc.op.component_count());
                let end = u32::from(desc.offset).saturating_add(bytes);
                max_end_bytes = max_end_bytes.max(end);
            }
            _ => {}
        }
    }
    max_end_bytes.div_ceil(4).max(1) * 4
}

fn is_vertex_fetch_shader(insns: &[Rdna2Instruction]) -> bool {
    insns.iter().any(|insn| {
        matches!(
            &insn.kind,
            Rdna2InsnKind::Memory {
                op: MemOp::BufferLoadDword
                    | MemOp::BufferLoadDwordx2
                    | MemOp::BufferLoadDwordx3
                    | MemOp::BufferLoadDwordx4
                    | MemOp::GlobalLoadDword
                    | MemOp::GlobalLoadDwordx4,
                is_scalar: false,
                ..
            } | Rdna2InsnKind::Mtbuf(_)
        )
    })
}

fn is_sgpr_used_as_descriptor_after(
    insns: &[Rdna2Instruction],
    after_idx: usize,
    dst_sgpr: u8,
) -> bool {
    let mut tracked = std::collections::BTreeSet::new();
    tracked.insert(dst_sgpr);
    for insn in insns.iter().skip(after_idx + 1) {
        match &insn.kind {
            Rdna2InsnKind::ScalarAlu {
                op: ScalarAluOp::SMovB32,
                sdst: Rdna2Operand::Sgpr(sdst),
                src0,
                ..
            } => {
                if let Rdna2Operand::Sgpr(src_s) = *src0 {
                    if tracked.contains(&src_s) {
                        tracked.insert(*sdst);
                        continue;
                    }
                }
                tracked.remove(sdst);
                if tracked.is_empty() {
                    return false;
                }
            }
            Rdna2InsnKind::Memory {
                op,
                sbase_or_srsrc,
                data_reg,
                ..
            } => {
                let uses_desc = !matches!(
                    op,
                    MemOp::SLoadDword
                        | MemOp::SLoadDwordx2
                        | MemOp::SLoadDwordx4
                        | MemOp::SLoadDwordx8
                        | MemOp::SLoadDwordx16
                );
                if uses_desc && tracked.contains(sbase_or_srsrc) {
                    return true;
                }
                if matches!(
                    op,
                    MemOp::SLoadDword
                        | MemOp::SLoadDwordx2
                        | MemOp::SLoadDwordx4
                        | MemOp::SLoadDwordx8
                        | MemOp::SLoadDwordx16
                        | MemOp::SBufferLoadDword
                        | MemOp::SBufferLoadDwordx2
                        | MemOp::SBufferLoadDwordx4
                        | MemOp::SBufferLoadDwordx8
                        | MemOp::SBufferLoadDwordx16
                ) && tracked.remove(data_reg)
                    && tracked.is_empty()
                {
                    return false;
                }
            }
            Rdna2InsnKind::Mtbuf(desc) if tracked.contains(&desc.srsrc) => return true,
            Rdna2InsnKind::ImageSample(desc)
                if tracked.contains(&desc.srsrc_sgpr) || tracked.contains(&desc.ssamp_sgpr) =>
            {
                return true;
            }
            Rdna2InsnKind::ImageLoadStore(desc) if tracked.contains(&desc.srsrc_sgpr) => {
                return true;
            }
            Rdna2InsnKind::Bvh64IntersectRay(desc) if tracked.contains(&desc.srsrc_sgpr) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn vgpr_read_before_written(insns: &[Rdna2Instruction], target_vgpr: u8) -> bool {
    let op_reads = |op: Rdna2Operand| matches!(op, Rdna2Operand::Vgpr(v) if v == target_vgpr);
    for insn in insns {
        match &insn.kind {
            Rdna2InsnKind::VectorAlu {
                vdst,
                src0,
                src1,
                src2,
                ..
            } => {
                if op_reads(*src0) || src1.is_some_and(op_reads) || src2.is_some_and(op_reads) {
                    return true;
                }
                if *vdst == target_vgpr {
                    return false;
                }
            }
            Rdna2InsnKind::VectorCmp { src0, src1, .. } => {
                if op_reads(*src0) || op_reads(*src1) {
                    return true;
                }
            }
            Rdna2InsnKind::Memory {
                data_reg,
                addr_reg,
                is_scalar: false,
                ..
            } => {
                if *addr_reg == target_vgpr {
                    return true;
                }
                if *data_reg == target_vgpr {
                    return false;
                }
            }
            Rdna2InsnKind::Mtbuf(desc) => {
                if desc.vaddr == target_vgpr {
                    return true;
                }
                if !desc.op.is_store() && desc.vdata == target_vgpr {
                    return false;
                }
            }
            Rdna2InsnKind::Export { vsrcs, .. } if vsrcs.contains(&target_vgpr) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn resolve_branch_target(
    insn: &Rdna2Instruction,
    simm16: i16,
    word_to_idx: &BTreeMap<usize, usize>,
    start_idx_to_block: &BTreeMap<usize, BlockId>,
) -> Result<BlockId, AlError> {
    let next_word = insn.word_offset.saturating_add(insn.word_len);
    let Some(target_word) = next_word.checked_add_signed(isize::from(simm16)) else {
        return Err(AlError::parse(
            "shader::ir",
            format!(
                "out-of-range RDNA2 branch target from word {}",
                insn.word_offset
            ),
        ));
    };
    let target_idx = word_to_idx.get(&target_word).copied().ok_or_else(|| {
        AlError::parse(
            "shader::ir",
            format!("branch target word {target_word} does not align to an RDNA2 instruction"),
        )
    })?;
    start_idx_to_block.get(&target_idx).copied().ok_or_else(|| {
        AlError::parse(
            "shader::ir",
            format!("branch target instruction {target_idx} missing block"),
        )
    })
}

/// Lifts a decoded RDNA2 instruction stream into typed AnotherLayer SSA IR.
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
) -> Result<ShaderModule, AlError> {
    lift_rdna2_to_ir_with_vs_stride(name, stage, workgroup_size, bindings, None, insns)
}

/// Lifts a decoded RDNA2 instruction stream into typed SSA IR with an optional explicit
/// runtime vertex-buffer-0 byte stride override for vertex-fetch shaders.
pub fn lift_rdna2_to_ir_with_vs_stride(
    name: impl Into<String>,
    stage: ShaderStage,
    workgroup_size: [u32; 3],
    bindings: Vec<BindingDesc>,
    vs_vertex_stride_bytes: Option<u32>,
    insns: &[Rdna2Instruction],
) -> Result<ShaderModule, AlError> {
    let default_inputs: Vec<StageInputAttr> = match stage {
        ShaderStage::Vertex if is_vertex_fetch_shader(insns) => Vec::new(),
        ShaderStage::Vertex => vec![
            StageInputAttr {
                location: 0,
                ty: IrType::Vec2F32,
                base_vgpr: 0,
            },
            StageInputAttr {
                location: 1,
                ty: IrType::Vec4F32,
                base_vgpr: 4,
            },
        ],
        ShaderStage::Fragment => vec![StageInputAttr {
            location: 0,
            ty: IrType::Vec4F32,
            base_vgpr: 0,
        }],
        _ => Vec::new(),
    };
    lift_rdna2_to_ir_with_inputs_and_vs_stride(
        name,
        stage,
        workgroup_size,
        bindings,
        &default_inputs,
        vs_vertex_stride_bytes,
        insns,
    )
}

/// Lifts decoded RDNA2 instructions into typed SSA IR with explicit graphics stage input
/// attribute / interpolant VGPR mappings (`StageInputAttr`).
pub fn lift_rdna2_to_ir_with_inputs(
    name: impl Into<String>,
    stage: ShaderStage,
    workgroup_size: [u32; 3],
    bindings: Vec<BindingDesc>,
    stage_inputs: &[StageInputAttr],
    insns: &[Rdna2Instruction],
) -> Result<ShaderModule, AlError> {
    lift_rdna2_to_ir_with_inputs_and_vs_stride(
        name,
        stage,
        workgroup_size,
        bindings,
        stage_inputs,
        None,
        insns,
    )
}

/// Lifts decoded RDNA2 instructions into typed SSA IR with explicit graphics stage input
/// mappings and an optional runtime vertex-buffer-0 byte stride override.
pub fn lift_rdna2_to_ir_with_inputs_and_vs_stride(
    name: impl Into<String>,
    stage: ShaderStage,
    workgroup_size: [u32; 3],
    bindings: Vec<BindingDesc>,
    stage_inputs: &[StageInputAttr],
    vs_vertex_stride_bytes: Option<u32>,
    insns: &[Rdna2Instruction],
) -> Result<ShaderModule, AlError> {
    if insns.is_empty() {
        return Err(AlError::invalid_input(
            "shader::ir",
            "cannot lift empty RDNA2 instruction slice",
        ));
    }

    let mut word_to_idx = BTreeMap::new();
    for (idx, insn) in insns.iter().enumerate() {
        word_to_idx.insert(insn.word_offset, idx);
    }

    let mut entry_is_target = false;
    let mut bottom_latches = BTreeMap::<usize, Vec<usize>>::new();
    let mut leaders = std::collections::BTreeSet::new();
    leaders.insert(0usize);
    for (idx, insn) in insns.iter().enumerate() {
        if let Rdna2InsnKind::ScalarCtrl { op, simm16 } = insn.kind {
            match op {
                ScalarCtrlOp::SBranch
                | ScalarCtrlOp::SCbranchScc0
                | ScalarCtrlOp::SCbranchScc1
                | ScalarCtrlOp::SCbranchVccz
                | ScalarCtrlOp::SCbranchVccnz => {
                    if let Some(target_word) = insn
                        .word_offset
                        .saturating_add(insn.word_len)
                        .checked_add_signed(isize::from(simm16))
                    {
                        if let Some(&target_idx) = word_to_idx.get(&target_word) {
                            entry_is_target |= target_idx == 0;
                            if target_idx <= idx && op != ScalarCtrlOp::SBranch {
                                bottom_latches
                                    .entry(target_idx)
                                    .or_default()
                                    .push(insn.word_offset);
                            }
                            leaders.insert(target_idx);
                        }
                    }
                    if idx + 1 < insns.len() {
                        leaders.insert(idx + 1);
                    }
                }
                ScalarCtrlOp::SEndpgm if idx + 1 < insns.len() => {
                    leaders.insert(idx + 1);
                }
                _ => {}
            }
        }
    }

    let leader_vec: Vec<usize> = leaders.into_iter().collect();
    let mut ranges = Vec::with_capacity(leader_vec.len());
    // Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpFunction
    // A branch cannot target the function entry. Keep invocation inputs in
    // their own fall-through block when the first instruction starts a loop.
    if entry_is_target {
        ranges.push((0, 0));
    }
    let mut start_idx_to_block = BTreeMap::new();
    let mut inner_targets = BTreeMap::new();
    for (b_idx, &start) in leader_vec.iter().enumerate() {
        let end = leader_vec.get(b_idx + 1).copied().unwrap_or(insns.len());
        start_idx_to_block.insert(start, BlockId(ranges.len() as u32));
        // Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#StructuredControlFlow
        // Nested bottom tests can jump to the same instruction. Give each
        // outer loop an empty header before lifting its loop-carried values.
        if let Some(latches) = bottom_latches.get(&start) {
            for &offset in latches.iter().rev().skip(1) {
                ranges.push((start, start));
                inner_targets.insert(offset, BlockId(ranges.len() as u32));
            }
        }
        ranges.push((start, end));
    }
    let target_block = |insn: &Rdna2Instruction, simm16| {
        if let Some(&inner) = inner_targets.get(&insn.word_offset) {
            return Ok(inner);
        }
        resolve_branch_target(insn, simm16, &word_to_idx, &start_idx_to_block)
    };

    let mut srsrc_ctx = SrsrcBindingCtx::new(bindings.is_empty());
    let vs_vertex_stride_bytes = if stage == ShaderStage::Vertex {
        vs_vertex_stride_bytes
            .filter(|&s| s > 0)
            .unwrap_or_else(|| infer_vs_vertex_fetch_stride_bytes(insns))
    } else {
        4
    };
    let mut vs_vertex_index_vals: HashSet<ValueId> = HashSet::new();
    let mut module = ShaderModule::new(name, stage, workgroup_size, bindings);
    module.blocks.clear();
    for b_idx in 0..ranges.len() {
        let id = BlockId(b_idx as u32);
        module.blocks.push(IrBlock {
            id,
            label: if b_idx == 0 {
                "entry".to_owned()
            } else {
                format!("bb{b_idx}")
            },
            ops: Vec::new(),
            terminator: IrTerminator::Return,
        });
    }

    // Compute predecessor lists for Phi insertion across structured branches.
    let mut preds: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for (b_idx, &(start, end)) in ranges.iter().enumerate() {
        let cur = BlockId(b_idx as u32);
        if start == end {
            preds.entry(BlockId(cur.0 + 1)).or_default().push(cur);
            continue;
        }
        let last = &insns[end - 1];
        let next_blk = (b_idx + 1 < ranges.len()).then(|| BlockId((b_idx + 1) as u32));
        match last.kind {
            Rdna2InsnKind::ScalarCtrl {
                op: ScalarCtrlOp::SEndpgm,
                ..
            } => {}
            Rdna2InsnKind::ScalarCtrl {
                op: ScalarCtrlOp::SBranch,
                simm16,
            } => {
                let target = target_block(last, simm16)?;
                preds.entry(target).or_default().push(cur);
            }
            Rdna2InsnKind::ScalarCtrl {
                op:
                    ScalarCtrlOp::SCbranchScc0
                    | ScalarCtrlOp::SCbranchScc1
                    | ScalarCtrlOp::SCbranchVccz
                    | ScalarCtrlOp::SCbranchVccnz,
                simm16,
            } => {
                let target = target_block(last, simm16)?;
                preds.entry(target).or_default().push(cur);
                if let Some(fall) = next_blk {
                    preds.entry(fall).or_default().push(cur);
                }
            }
            _ => {
                if let Some(fall) = next_blk {
                    preds.entry(fall).or_default().push(cur);
                }
            }
        }
    }

    let mut exit_states: BTreeMap<BlockId, LifterRegState> = BTreeMap::new();
    let mut input_loc_types: BTreeMap<u32, IrType> = stage_inputs
        .iter()
        .map(|attr| (attr.location, attr.ty))
        .collect();

    // Detect natural back-edges (latch -> hdr where hdr <= latch) before lifting blocks
    // so loop headers pre-allocate OpPhi nodes for loop-carried VGPRs/SGPRs.
    let mut while_loops: Vec<(BlockId, BlockId)> = Vec::new();
    let mut dowhile_loops: Vec<(BlockId, BlockId)> = Vec::new();
    let mut loop_header_latches: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for (b_idx, &(start, end)) in ranges.iter().enumerate() {
        let cur = BlockId(b_idx as u32);
        if start == end {
            continue;
        }
        let last = &insns[end - 1];
        match last.kind {
            Rdna2InsnKind::ScalarCtrl {
                op: ScalarCtrlOp::SBranch,
                simm16,
            } => {
                let target = target_block(last, simm16)?;
                if target.0 <= cur.0 {
                    while_loops.push((target, cur));
                    loop_header_latches.entry(target).or_default().push(cur);
                }
            }
            Rdna2InsnKind::ScalarCtrl {
                op:
                    ScalarCtrlOp::SCbranchScc0
                    | ScalarCtrlOp::SCbranchScc1
                    | ScalarCtrlOp::SCbranchVccz
                    | ScalarCtrlOp::SCbranchVccnz,
                simm16,
            } => {
                let target = target_block(last, simm16)?;
                if target.0 <= cur.0 {
                    dowhile_loops.push((target, cur));
                    loop_header_latches.entry(target).or_default().push(cur);
                }
            }
            _ => {}
        }
    }

    let bottom_exits: BTreeMap<_, _> = dowhile_loops
        .iter()
        .map(|&(header, latch)| (BlockId(latch.0 + 1), header))
        .collect();

    enum LoopValue {
        Vgpr(u8),
        Sgpr(u8),
        Scc,
        Vcc,
    }
    type PendingLoopPhi = (BlockId, ValueId, LoopValue);
    let mut pending_loop_phis: BTreeMap<BlockId, Vec<PendingLoopPhi>> = BTreeMap::new();

    for (b_idx, &(start, end)) in ranges.iter().enumerate() {
        let cur_blk = BlockId(b_idx as u32);
        let mut blk_preds = preds.remove(&cur_blk).unwrap_or_default();
        blk_preds.dedup();
        // Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#StructuredControlFlow
        // Guards may enter a loop, skip part of its body or bypass it entirely.
        // Direct breaks share the loop's exit, so group them before any guards.
        let is_header = loop_header_latches.contains_key(&cur_blk);
        let mut join_guards = is_header;
        if let Some(&header) = bottom_exits.get(&cur_blk) {
            if blk_preds.iter().any(|&p| p < header) {
                let (exits, mut outside): (Vec<_>, Vec<_>) = blk_preds
                    .into_iter()
                    .partition(|&p| p >= header && p < cur_blk);
                if !exits.is_empty() {
                    outside.push(join_forward_edges(
                        &mut module,
                        cur_blk,
                        &exits,
                        &mut exit_states,
                    )?);
                }
                blk_preds = outside;
                join_guards = true;
            }
        } else if blk_preds.len() > 2 {
            join_guards |= dowhile_loops
                .iter()
                .any(|&(head, latch)| head < cur_blk && cur_blk <= latch);
        }

        if join_guards {
            // Merge innermost guards first. The target can merge the outermost
            // pair unless it is a loop header, which needs one forward input.
            blk_preds.retain(|p| exit_states.contains_key(p));
            let keep = if is_header { 1 } else { 2 };
            while blk_preds.len() > keep {
                let split = blk_preds.len() - 2;
                let join = join_forward_edges(
                    &mut module,
                    cur_blk,
                    &blk_preds[split..],
                    &mut exit_states,
                )?;
                blk_preds.truncate(split);
                blk_preds.push(join);
            }
        }

        let mut state = if b_idx == 0 {
            let mut s = LifterRegState::default();
            match stage {
                ShaderStage::Vertex | ShaderStage::Fragment => {
                    let st_tag = if stage == ShaderStage::Vertex {
                        StageTag::Vertex
                    } else {
                        StageTag::Shared
                    };
                    if stage == ShaderStage::Vertex && stage_inputs.is_empty() {
                        let vid = module.push_op(
                            cur_blk,
                            IrType::U32,
                            IrOp::VertexIndex,
                            StageTag::Vertex,
                        );
                        s.vgpr_val.insert(0, (vid, IrType::U32));
                        vs_vertex_index_vals.insert(vid);
                        if vgpr_read_before_written(insns, 3) {
                            let iid = module.push_op(
                                cur_blk,
                                IrType::U32,
                                IrOp::InstanceIndex,
                                StageTag::Vertex,
                            );
                            s.vgpr_val.insert(3, (iid, IrType::U32));
                        } else if vgpr_read_before_written(insns, 1) {
                            let iid = module.push_op(
                                cur_blk,
                                IrType::U32,
                                IrOp::InstanceIndex,
                                StageTag::Vertex,
                            );
                            s.vgpr_val.insert(1, (iid, IrType::U32));
                        }
                    }
                    for attr in stage_inputs {
                        let loaded = module.push_op(
                            cur_blk,
                            attr.ty,
                            IrOp::LoadInput {
                                location: attr.location,
                            },
                            st_tag,
                        );
                        let lanes = match attr.ty {
                            IrType::F32 => 1u32,
                            IrType::Vec2F32 => 2,
                            IrType::Vec3F32 => 3,
                            IrType::Vec4F32 => 4,
                            _ => {
                                s.vgpr_val.insert(attr.base_vgpr, (loaded, attr.ty));
                                0
                            }
                        };
                        if lanes == 1 {
                            s.vgpr_val.insert(attr.base_vgpr, (loaded, IrType::F32));
                        } else {
                            for lane in 0..lanes {
                                let comp = module.push_op(
                                    cur_blk,
                                    IrType::F32,
                                    IrOp::ExtractVecF32 {
                                        vec: loaded,
                                        index: lane,
                                    },
                                    st_tag,
                                );
                                s.vgpr_val.insert(
                                    attr.base_vgpr.saturating_add(lane as u8),
                                    (comp, IrType::F32),
                                );
                            }
                        }
                    }
                }
                _ => {
                    let gid_x = module.push_op(
                        cur_blk,
                        IrType::U32,
                        IrOp::GlobalInvocationIdX,
                        StageTag::Shared,
                    );
                    s.vgpr_val.insert(0, (gid_x, IrType::U32));
                    if workgroup_size[1] > 1 {
                        let gid_y = module.push_op(
                            cur_blk,
                            IrType::U32,
                            IrOp::GlobalInvocationIdY,
                            StageTag::Shared,
                        );
                        s.vgpr_val.insert(1, (gid_y, IrType::U32));
                    }
                }
            }
            s
        } else if let Some(latches) = loop_header_latches.get(&cur_blk) {
            let pre_pred = blk_preds.first().copied();
            let mut loop_state = pre_pred
                .and_then(|id| exit_states.get(&id))
                .cloned()
                .unwrap_or_default();
            if let Some(pre_pred) = pre_pred {
                let max_latch_idx = latches.iter().map(|l| l.0 as usize).max().unwrap_or(b_idx);
                let body = &insns[start..ranges[max_latch_idx].1];
                let (written_vgprs, written_sgprs) = collect_written_regs(body);
                let mut carry = |source, initial, ty| {
                    let phi = module.push_op(
                        cur_blk,
                        ty,
                        IrOp::Phi {
                            incoming: vec![(pre_pred, initial)],
                        },
                        StageTag::Shared,
                    );
                    pending_loop_phis
                        .entry(latches[0])
                        .or_default()
                        .push((cur_blk, phi, source));
                    phi
                };
                for (&reg, (value, ty)) in &mut loop_state.vgpr_val {
                    if written_vgprs.contains(&reg) {
                        *value = carry(LoopValue::Vgpr(reg), *value, *ty);
                    }
                }
                for (&reg, (value, ty)) in &mut loop_state.sgpr_val {
                    if written_sgprs.contains(&reg) {
                        *value = carry(LoopValue::Sgpr(reg), *value, *ty);
                    }
                }
                // A branch can read the previous iteration's predicate before
                // the next comparison overwrites it.
                if let Some(value) = &mut loop_state.scc_cond {
                    if body
                        .iter()
                        .any(|i| matches!(i.kind, Rdna2InsnKind::ScalarCmp { .. }))
                    {
                        *value = carry(LoopValue::Scc, *value, IrType::Bool);
                    }
                }
                if let Some(value) = &mut loop_state.vcc_cond {
                    if body
                        .iter()
                        .any(|i| matches!(i.kind, Rdna2InsnKind::VectorCmp { .. }))
                    {
                        *value = carry(LoopValue::Vcc, *value, IrType::Bool);
                    }
                }
            }
            loop_state
        } else if blk_preds.len() == 1 {
            exit_states.get(&blk_preds[0]).cloned().unwrap_or_default()
        } else if blk_preds.len() > 1 {
            merge_predecessor_states(&mut module, cur_blk, &blk_preds, &exit_states)
        } else {
            LifterRegState::default()
        };

        let mut term = if b_idx + 1 < ranges.len() {
            IrTerminator::Branch(BlockId((b_idx + 1) as u32))
        } else {
            IrTerminator::Return
        };

        let mut insn_idx = start;
        while insn_idx < end {
            let cur_insn_idx = insn_idx;
            insn_idx += 1;
            let insn = &insns[cur_insn_idx];
            match &insn.kind {
                Rdna2InsnKind::ScalarAlu {
                    op,
                    sdst,
                    src0,
                    src1,
                } => match op {
                    ScalarAluOp::SWqmB64 => {
                        let exec_mask = module.push_op(
                            cur_blk,
                            IrType::U64,
                            IrOp::Wave64ExecMask,
                            StageTag::Shared,
                        );
                        let wqm = module.push_op(
                            cur_blk,
                            IrType::U64,
                            IrOp::Wave64Wqm { mask: exec_mask },
                            StageTag::Shared,
                        );
                        if let Rdna2Operand::Sgpr(s) = sdst {
                            state.sgpr_val.insert(*s, (wqm, IrType::U64));
                        }
                    }
                    ScalarAluOp::SMovB32 => {
                        if let Rdna2Operand::Sgpr(s) = sdst {
                            let v = resolve_operand_u32(
                                &mut module,
                                cur_blk,
                                *src0,
                                &state.vgpr_val,
                                &state.sgpr_val,
                            );
                            state.sgpr_val.insert(*s, (v, IrType::U32));
                            if let Rdna2Operand::Sgpr(src_s) = *src0 {
                                if let Some(&entry) = state.sgpr_desc_table.get(&src_s) {
                                    state.sgpr_desc_table.insert(*s, entry);
                                } else {
                                    state.sgpr_desc_table.remove(s);
                                }
                            } else {
                                state.sgpr_desc_table.remove(s);
                            }
                        }
                    }
                    ScalarAluOp::SMovB64 => {
                        if let Rdna2Operand::Sgpr(s) = sdst {
                            if matches!(src0, Rdna2Operand::VccLo | Rdna2Operand::VccHi) {
                                let pred = state.vcc_cond.unwrap_or_else(|| {
                                    module.push_op(
                                        cur_blk,
                                        IrType::Bool,
                                        IrOp::ConstBool(true),
                                        StageTag::Shared,
                                    )
                                });
                                let lo = module.push_op(
                                    cur_blk,
                                    IrType::U32,
                                    IrOp::Wave64BallotLo { pred },
                                    StageTag::Shared,
                                );
                                let hi = module.push_op(
                                    cur_blk,
                                    IrType::U32,
                                    IrOp::Wave64BallotHi { pred },
                                    StageTag::Shared,
                                );
                                state.sgpr_val.insert(*s, (lo, IrType::U32));
                                state
                                    .sgpr_val
                                    .insert(s.saturating_add(1), (hi, IrType::U32));
                                state.sgpr_ballot_pred.insert(*s, pred);
                            }
                        }
                    }
                    ScalarAluOp::SBcnt1I32B64 | ScalarAluOp::SBcnt1I32B32 => {
                        if let Rdna2Operand::Sgpr(s) = sdst {
                            let pred = match src0 {
                                Rdna2Operand::Sgpr(ss) => state.sgpr_ballot_pred.get(ss).copied(),
                                Rdna2Operand::VccLo | Rdna2Operand::VccHi => state.vcc_cond,
                                _ => None,
                            }
                            .unwrap_or_else(|| {
                                module.push_op(
                                    cur_blk,
                                    IrType::Bool,
                                    IrOp::ConstBool(true),
                                    StageTag::Shared,
                                )
                            });
                            let cnt = module.push_op(
                                cur_blk,
                                IrType::U32,
                                IrOp::Wave64BallotBitCount { pred },
                                StageTag::Shared,
                            );
                            state.sgpr_val.insert(*s, (cnt, IrType::U32));
                        }
                    }
                    ScalarAluOp::SAddU32
                    | ScalarAluOp::SAddI32
                    | ScalarAluOp::SSubU32
                    | ScalarAluOp::SMulI32 => {
                        if let Rdna2Operand::Sgpr(s) = sdst {
                            let a = resolve_operand_u32(
                                &mut module,
                                cur_blk,
                                *src0,
                                &state.vgpr_val,
                                &state.sgpr_val,
                            );
                            let b = resolve_operand_u32(
                                &mut module,
                                cur_blk,
                                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                                &state.vgpr_val,
                                &state.sgpr_val,
                            );
                            let ir_op = match op {
                                ScalarAluOp::SSubU32 => IrOp::SubU32(a, b),
                                ScalarAluOp::SMulI32 => IrOp::MulU32(a, b),
                                _ => IrOp::AddU32(a, b),
                            };
                            let v = module.push_op(cur_blk, IrType::U32, ir_op, StageTag::Shared);
                            state.sgpr_val.insert(*s, (v, IrType::U32));
                            state.sgpr_desc_table.remove(s);
                        }
                    }
                    _ => {}
                },
                Rdna2InsnKind::ScalarCmp { op, src0, src1 } => {
                    let ua = resolve_operand_u32(
                        &mut module,
                        cur_blk,
                        *src0,
                        &state.vgpr_val,
                        &state.sgpr_val,
                    );
                    let ub = resolve_operand_u32(
                        &mut module,
                        cur_blk,
                        *src1,
                        &state.vgpr_val,
                        &state.sgpr_val,
                    );
                    let cmp_op = match op {
                        ScalarCmpOp::SCmpEqI32 | ScalarCmpOp::SCmpEqU32 => IrOp::CmpEqU32(ua, ub),
                        ScalarCmpOp::SCmpLgI32 | ScalarCmpOp::SCmpLgU32 => IrOp::CmpNeU32(ua, ub),
                        ScalarCmpOp::SCmpGtI32 => IrOp::CmpGtI32(ua, ub),
                        ScalarCmpOp::SCmpGeI32 => IrOp::CmpGeI32(ua, ub),
                        ScalarCmpOp::SCmpLtI32 => IrOp::CmpLtI32(ua, ub),
                        ScalarCmpOp::SCmpLeI32 => IrOp::CmpLeI32(ua, ub),
                        ScalarCmpOp::SCmpGtU32 => IrOp::CmpGtU32(ua, ub),
                        ScalarCmpOp::SCmpGeU32 => IrOp::CmpGeU32(ua, ub),
                        ScalarCmpOp::SCmpLtU32 => IrOp::CmpLtU32(ua, ub),
                        ScalarCmpOp::SCmpLeU32 => IrOp::CmpLeU32(ua, ub),
                        ScalarCmpOp::Unknown(_) => IrOp::CmpLtU32(ua, ub),
                    };
                    state.scc_cond =
                        Some(module.push_op(cur_blk, IrType::Bool, cmp_op, StageTag::Shared));
                }
                Rdna2InsnKind::VectorAlu {
                    op,
                    vdst,
                    src0,
                    src1,
                    src2,
                } => {
                    let propagates_vs_vidx = !vs_vertex_index_vals.is_empty() && {
                        let is_vidx = |operand: Rdna2Operand| {
                            matches!(
                                operand,
                                Rdna2Operand::Vgpr(v)
                                    if state
                                        .vgpr_val
                                        .get(&v)
                                        .is_some_and(|&(id, _)| vs_vertex_index_vals.contains(&id))
                            )
                        };
                        match op {
                            VectorAluOp::VMovB32 => is_vidx(*src0),
                            VectorAluOp::VAddNcU32 | VectorAluOp::VAddCoCiU32 => {
                                let s1 = src1.unwrap_or(Rdna2Operand::InlineInt(0));
                                (is_vidx(*src0) && is_scalar_or_const_operand(s1))
                                    || (is_vidx(s1) && is_scalar_or_const_operand(*src0))
                            }
                            _ => false,
                        }
                    };
                    lift_vector_alu(
                        &mut module,
                        cur_blk,
                        *op,
                        *vdst,
                        *src0,
                        *src1,
                        *src2,
                        state.vcc_cond,
                        &mut state.vgpr_val,
                        &mut state.sgpr_val,
                    )?;
                    if propagates_vs_vidx {
                        if let Some(&(vid, _)) = state.vgpr_val.get(vdst) {
                            vs_vertex_index_vals.insert(vid);
                        }
                    }
                }
                Rdna2InsnKind::VectorDpp {
                    op,
                    vdst,
                    vsrc0,
                    vsrc1,
                    dpp_ctrl,
                    row_mask,
                    bank_mask,
                    bound_ctrl,
                } => {
                    if let Some((reduce_vdst, input_vgpr, steps)) =
                        match_wave64_fadd_dpp_reduction(insns, cur_insn_idx, end)
                    {
                        let input_val =
                            resolve_vgpr_f32(&mut module, cur_blk, input_vgpr, &state.vgpr_val);
                        let reduced = module.push_op(
                            cur_blk,
                            IrType::F32,
                            IrOp::Wave64FAddReduce { val: input_val },
                            StageTag::Shared,
                        );
                        state.vgpr_val.insert(reduce_vdst, (reduced, IrType::F32));
                        insn_idx += steps - 1;
                    } else {
                        return Err(AlError::new(
                            ErrorKind::Unsupported,
                            "shader::ir",
                            format!(
                                "unsupported RDNA2 DPP instruction in lifter: op={op:?}, vdst=v{vdst}, vsrc0=v{vsrc0}, vsrc1=v{vsrc1}, dpp_ctrl=0x{dpp_ctrl:03X}, row_mask=0x{row_mask:X}, bank_mask=0x{bank_mask:X}, bound_ctrl={bound_ctrl}"
                            ),
                        ));
                    }
                }
                Rdna2InsnKind::VectorCmp { op, src0, src1, .. } => {
                    let cmp_op = match op {
                        VectorCmpOp::VCmpFF32 => IrOp::ConstBool(false),
                        VectorCmpOp::VCmpTruF32 => IrOp::ConstBool(true),
                        VectorCmpOp::VCmpLtI32
                        | VectorCmpOp::VCmpEqI32
                        | VectorCmpOp::VCmpLeI32
                        | VectorCmpOp::VCmpGtI32
                        | VectorCmpOp::VCmpLgI32
                        | VectorCmpOp::VCmpGeI32
                        | VectorCmpOp::VCmpLtU32
                        | VectorCmpOp::VCmpEqU32
                        | VectorCmpOp::VCmpLeU32
                        | VectorCmpOp::VCmpGtU32
                        | VectorCmpOp::VCmpLgU32
                        | VectorCmpOp::VCmpGeU32 => {
                            let ua = resolve_operand_u32(
                                &mut module,
                                cur_blk,
                                *src0,
                                &state.vgpr_val,
                                &state.sgpr_val,
                            );
                            let ub = resolve_operand_u32(
                                &mut module,
                                cur_blk,
                                *src1,
                                &state.vgpr_val,
                                &state.sgpr_val,
                            );
                            match op {
                                VectorCmpOp::VCmpEqI32 | VectorCmpOp::VCmpEqU32 => {
                                    IrOp::CmpEqU32(ua, ub)
                                }
                                VectorCmpOp::VCmpLgI32 | VectorCmpOp::VCmpLgU32 => {
                                    IrOp::CmpNeU32(ua, ub)
                                }
                                VectorCmpOp::VCmpLtI32 => IrOp::CmpLtI32(ua, ub),
                                VectorCmpOp::VCmpLeI32 => IrOp::CmpLeI32(ua, ub),
                                VectorCmpOp::VCmpGtI32 => IrOp::CmpGtI32(ua, ub),
                                VectorCmpOp::VCmpGeI32 => IrOp::CmpGeI32(ua, ub),
                                VectorCmpOp::VCmpLtU32 => IrOp::CmpLtU32(ua, ub),
                                VectorCmpOp::VCmpLeU32 => IrOp::CmpLeU32(ua, ub),
                                VectorCmpOp::VCmpGtU32 => IrOp::CmpGtU32(ua, ub),
                                VectorCmpOp::VCmpGeU32 => IrOp::CmpGeU32(ua, ub),
                                _ => unreachable!(),
                            }
                        }
                        _ => {
                            let a = resolve_operand_f32(
                                &mut module,
                                cur_blk,
                                *src0,
                                &state.vgpr_val,
                                &state.sgpr_val,
                            );
                            let b = resolve_operand_f32(
                                &mut module,
                                cur_blk,
                                *src1,
                                &state.vgpr_val,
                                &state.sgpr_val,
                            );
                            match op {
                                VectorCmpOp::VCmpLeF32 | VectorCmpOp::VCmpNgtF32 => {
                                    IrOp::CmpLeF32(a, b)
                                }
                                VectorCmpOp::VCmpGtF32 | VectorCmpOp::VCmpNleF32 => {
                                    IrOp::CmpGtF32(a, b)
                                }
                                VectorCmpOp::VCmpGeF32 | VectorCmpOp::VCmpNltF32 => {
                                    IrOp::CmpGeF32(a, b)
                                }
                                VectorCmpOp::VCmpEqF32
                                | VectorCmpOp::VCmpNlgF32
                                | VectorCmpOp::VCmpOF32 => IrOp::CmpEqF32(a, b),
                                VectorCmpOp::VCmpLgF32
                                | VectorCmpOp::VCmpNeqF32
                                | VectorCmpOp::VCmpUF32 => IrOp::CmpNeF32(a, b),
                                _ => IrOp::CmpLtF32(a, b),
                            }
                        }
                    };
                    state.vcc_cond =
                        Some(module.push_op(cur_blk, IrType::Bool, cmp_op, StageTag::Shared));
                }
                Rdna2InsnKind::Vintrp {
                    op,
                    vdst,
                    attr,
                    attrchan,
                    ..
                } => {
                    if !matches!(op, VintrpOp::Unknown(_)) {
                        let loc = u32::from(*attr);
                        let loc_ty = *input_loc_types.entry(loc).or_insert(IrType::Vec4F32);
                        let loaded = module.push_op(
                            cur_blk,
                            loc_ty,
                            IrOp::LoadInput { location: loc },
                            StageTag::Shared,
                        );
                        let comp = match loc_ty {
                            IrType::F32 => loaded,
                            IrType::Vec2F32 if *attrchan < 2 => module.push_op(
                                cur_blk,
                                IrType::F32,
                                IrOp::ExtractVecF32 {
                                    vec: loaded,
                                    index: u32::from(*attrchan),
                                },
                                StageTag::Shared,
                            ),
                            IrType::Vec3F32 if *attrchan < 3 => module.push_op(
                                cur_blk,
                                IrType::F32,
                                IrOp::ExtractVecF32 {
                                    vec: loaded,
                                    index: u32::from(*attrchan),
                                },
                                StageTag::Shared,
                            ),
                            IrType::Vec4F32 => module.push_op(
                                cur_blk,
                                IrType::F32,
                                IrOp::ExtractVecF32 {
                                    vec: loaded,
                                    index: u32::from(*attrchan & 0x3),
                                },
                                StageTag::Shared,
                            ),
                            _ => module.push_op(
                                cur_blk,
                                IrType::F32,
                                IrOp::ConstF32(0.0),
                                StageTag::Shared,
                            ),
                        };
                        state.vgpr_val.insert(*vdst, (comp, IrType::F32));
                    }
                }
                Rdna2InsnKind::Vop3p(desc) => {
                    lift_vop3p(
                        &mut module,
                        cur_blk,
                        *desc,
                        &mut state.vgpr_val,
                        &state.sgpr_val,
                    )?;
                }
                Rdna2InsnKind::Mtbuf(desc) => {
                    lift_mtbuf(
                        &mut module,
                        &mut srsrc_ctx,
                        &state.sgpr_desc_table,
                        cur_blk,
                        *desc,
                        &vs_vertex_index_vals,
                        vs_vertex_stride_bytes,
                        &mut input_loc_types,
                        &mut state.vgpr_val,
                        &state.sgpr_val,
                    );
                }
                Rdna2InsnKind::Memory {
                    op,
                    data_reg,
                    addr_reg,
                    sbase_or_srsrc,
                    offset,
                    offen,
                    idxen,
                    soffset,
                    ..
                } => {
                    if matches!(op, MemOp::SLoadDwordx4 | MemOp::SLoadDwordx8)
                        && is_sgpr_used_as_descriptor_after(insns, cur_insn_idx, *data_reg)
                    {
                        let desc_idx = ((*offset).max(0) as u32) / 32;
                        state
                            .sgpr_desc_table
                            .insert(*data_reg, (*sbase_or_srsrc, desc_idx));
                        continue;
                    }
                    let off_bytes = (*offset).max(0) as u32;
                    let (access_class, needs_write, min_ubo_vec4s) = match op {
                        MemOp::SLoadDword | MemOp::SBufferLoadDword => (
                            SrsrcAccessClass::UniformOrStorageBuffer,
                            false,
                            (off_bytes / 16).saturating_add(1),
                        ),
                        MemOp::SLoadDwordx2 | MemOp::SBufferLoadDwordx2 => (
                            SrsrcAccessClass::UniformOrStorageBuffer,
                            false,
                            ((off_bytes / 4).saturating_add(1) / 4).saturating_add(1),
                        ),
                        MemOp::SLoadDwordx4 | MemOp::SBufferLoadDwordx4 => (
                            SrsrcAccessClass::UniformOrStorageBuffer,
                            false,
                            ((off_bytes / 4).saturating_add(3) / 4).saturating_add(1),
                        ),
                        MemOp::SLoadDwordx8 | MemOp::SBufferLoadDwordx8 => (
                            SrsrcAccessClass::UniformOrStorageBuffer,
                            false,
                            ((off_bytes / 4).saturating_add(7) / 4).saturating_add(1),
                        ),
                        MemOp::SLoadDwordx16 | MemOp::SBufferLoadDwordx16 => (
                            SrsrcAccessClass::UniformOrStorageBuffer,
                            false,
                            ((off_bytes / 4).saturating_add(15) / 4).saturating_add(1),
                        ),
                        MemOp::BufferAtomicAdd => (SrsrcAccessClass::StorageBufferU32, true, 0),
                        MemOp::BufferStoreDword
                        | MemOp::BufferStoreDwordx2
                        | MemOp::BufferStoreDwordx3
                        | MemOp::BufferStoreDwordx4
                        | MemOp::GlobalStoreDword
                        | MemOp::GlobalStoreDwordx4 => (SrsrcAccessClass::StorageBuffer, true, 0),
                        _ => (SrsrcAccessClass::StorageBuffer, false, 0),
                    };
                    let is_byte_offset_mubuf = *offen && !*idxen;
                    let is_vs_vertex_fetch_mem = module.stage == ShaderStage::Vertex
                        && !is_byte_offset_mubuf
                        && matches!(
                            op,
                            MemOp::BufferLoadDword
                                | MemOp::BufferLoadDwordx2
                                | MemOp::BufferLoadDwordx3
                                | MemOp::BufferLoadDwordx4
                                | MemOp::GlobalLoadDword
                                | MemOp::GlobalLoadDwordx4
                        )
                        && !vs_vertex_index_vals.is_empty()
                        && state
                            .vgpr_val
                            .get(addr_reg)
                            .is_some_and(|&(v, _)| vs_vertex_index_vals.contains(&v));
                    let binding = if is_vs_vertex_fetch_mem && has_alr2_bindings(&module) {
                        resolve_vs_vb0_binding(&mut module, &mut srsrc_ctx)
                    } else {
                        resolve_srsrc_binding(
                            &mut module,
                            &mut srsrc_ctx,
                            &state.sgpr_desc_table,
                            *sbase_or_srsrc,
                            access_class,
                            needs_write,
                            min_ubo_vec4s,
                        )
                    };
                    if matches!(op, MemOp::SLoadDwordx4 | MemOp::SLoadDwordx8) {
                        let desc_idx = ((*offset).max(0) as u32) / 32;
                        state
                            .sgpr_desc_table
                            .insert(*data_reg, (*sbase_or_srsrc, desc_idx));
                    } else if matches!(
                        op,
                        MemOp::SLoadDword
                            | MemOp::SLoadDwordx2
                            | MemOp::SLoadDwordx16
                            | MemOp::SBufferLoadDword
                            | MemOp::SBufferLoadDwordx2
                            | MemOp::SBufferLoadDwordx4
                            | MemOp::SBufferLoadDwordx8
                            | MemOp::SBufferLoadDwordx16
                    ) {
                        state.sgpr_desc_table.remove(data_reg);
                    }
                    match op {
                        MemOp::SLoadDword | MemOp::SBufferLoadDword => {
                            let dword_index = (*offset).max(0) as u32 / 4;
                            let loaded = module.push_op(
                                cur_blk,
                                IrType::F32,
                                IrOp::UniformLoadScalar {
                                    binding,
                                    dword_index,
                                },
                                StageTag::Shared,
                            );
                            module.telemetry.uniform_loads += 1;
                            state.sgpr_val.insert(*data_reg, (loaded, IrType::F32));
                        }
                        MemOp::SLoadDwordx2 | MemOp::SBufferLoadDwordx2 => {
                            let base_dword = (*offset).max(0) as u32 / 4;
                            for lane in 0..2u32 {
                                let loaded = module.push_op(
                                    cur_blk,
                                    IrType::F32,
                                    IrOp::UniformLoadScalar {
                                        binding,
                                        dword_index: base_dword + lane,
                                    },
                                    StageTag::Shared,
                                );
                                state.sgpr_val.insert(
                                    data_reg.saturating_add(lane as u8),
                                    (loaded, IrType::F32),
                                );
                            }
                            module.telemetry.uniform_loads += 1;
                        }
                        MemOp::SLoadDwordx4 | MemOp::SBufferLoadDwordx4 => {
                            if off_bytes % 16 == 0 {
                                let vec4_index = off_bytes / 16;
                                let loaded_vec4 = module.push_op(
                                    cur_blk,
                                    IrType::Vec4F32,
                                    IrOp::UniformLoadVec4 {
                                        binding,
                                        vec4_index,
                                    },
                                    StageTag::Shared,
                                );
                                module.telemetry.uniform_loads += 1;
                                for lane in 0..4u32 {
                                    let comp = module.push_op(
                                        cur_blk,
                                        IrType::F32,
                                        IrOp::ExtractVecF32 {
                                            vec: loaded_vec4,
                                            index: lane,
                                        },
                                        StageTag::Shared,
                                    );
                                    state.sgpr_val.insert(
                                        data_reg.saturating_add(lane as u8),
                                        (comp, IrType::F32),
                                    );
                                }
                            } else {
                                let base_dword = off_bytes / 4;
                                for lane in 0..4u32 {
                                    let loaded = module.push_op(
                                        cur_blk,
                                        IrType::F32,
                                        IrOp::UniformLoadScalar {
                                            binding,
                                            dword_index: base_dword + lane,
                                        },
                                        StageTag::Shared,
                                    );
                                    state.sgpr_val.insert(
                                        data_reg.saturating_add(lane as u8),
                                        (loaded, IrType::F32),
                                    );
                                }
                                module.telemetry.uniform_loads += 1;
                            }
                        }
                        MemOp::SLoadDwordx8 | MemOp::SBufferLoadDwordx8 => {
                            if off_bytes % 16 == 0 {
                                let base_vec4 = off_bytes / 16;
                                for block in 0..2u32 {
                                    let loaded_vec4 = module.push_op(
                                        cur_blk,
                                        IrType::Vec4F32,
                                        IrOp::UniformLoadVec4 {
                                            binding,
                                            vec4_index: base_vec4 + block,
                                        },
                                        StageTag::Shared,
                                    );
                                    module.telemetry.uniform_loads += 1;
                                    for lane in 0..4u32 {
                                        let comp = module.push_op(
                                            cur_blk,
                                            IrType::F32,
                                            IrOp::ExtractVecF32 {
                                                vec: loaded_vec4,
                                                index: lane,
                                            },
                                            StageTag::Shared,
                                        );
                                        state.sgpr_val.insert(
                                            data_reg.saturating_add((block * 4 + lane) as u8),
                                            (comp, IrType::F32),
                                        );
                                    }
                                }
                            } else {
                                let base_dword = off_bytes / 4;
                                for lane in 0..8u32 {
                                    let loaded = module.push_op(
                                        cur_blk,
                                        IrType::F32,
                                        IrOp::UniformLoadScalar {
                                            binding,
                                            dword_index: base_dword + lane,
                                        },
                                        StageTag::Shared,
                                    );
                                    state.sgpr_val.insert(
                                        data_reg.saturating_add(lane as u8),
                                        (loaded, IrType::F32),
                                    );
                                }
                                module.telemetry.uniform_loads += 2;
                            }
                        }
                        MemOp::SLoadDwordx16 | MemOp::SBufferLoadDwordx16 => {
                            if off_bytes % 16 == 0 {
                                let base_vec4 = off_bytes / 16;
                                for block in 0..4u32 {
                                    let loaded_vec4 = module.push_op(
                                        cur_blk,
                                        IrType::Vec4F32,
                                        IrOp::UniformLoadVec4 {
                                            binding,
                                            vec4_index: base_vec4 + block,
                                        },
                                        StageTag::Shared,
                                    );
                                    module.telemetry.uniform_loads += 1;
                                    for lane in 0..4u32 {
                                        let comp = module.push_op(
                                            cur_blk,
                                            IrType::F32,
                                            IrOp::ExtractVecF32 {
                                                vec: loaded_vec4,
                                                index: lane,
                                            },
                                            StageTag::Shared,
                                        );
                                        state.sgpr_val.insert(
                                            data_reg.saturating_add((block * 4 + lane) as u8),
                                            (comp, IrType::F32),
                                        );
                                    }
                                }
                            } else {
                                let base_dword = off_bytes / 4;
                                for lane in 0..16u32 {
                                    let loaded = module.push_op(
                                        cur_blk,
                                        IrType::F32,
                                        IrOp::UniformLoadScalar {
                                            binding,
                                            dword_index: base_dword + lane,
                                        },
                                        StageTag::Shared,
                                    );
                                    state.sgpr_val.insert(
                                        data_reg.saturating_add(lane as u8),
                                        (loaded, IrType::F32),
                                    );
                                }
                                module.telemetry.uniform_loads += 4;
                            }
                        }
                        MemOp::BufferAtomicAdd => {
                            let idx_val = resolve_operand_u32(
                                &mut module,
                                cur_blk,
                                Rdna2Operand::Vgpr(*addr_reg),
                                &state.vgpr_val,
                                &state.sgpr_val,
                            );
                            let val = resolve_operand_u32(
                                &mut module,
                                cur_blk,
                                Rdna2Operand::Vgpr(*data_reg),
                                &state.vgpr_val,
                                &state.sgpr_val,
                            );
                            let old_val = module.push_op(
                                cur_blk,
                                IrType::U32,
                                IrOp::AtomicAddStorageU32 {
                                    binding,
                                    index: idx_val,
                                    value: val,
                                },
                                StageTag::Shared,
                            );
                            state.vgpr_val.insert(*data_reg, (old_val, IrType::U32));
                        }
                        MemOp::BufferLoadDword
                        | MemOp::BufferLoadDwordx2
                        | MemOp::BufferLoadDwordx3
                        | MemOp::BufferLoadDwordx4
                        | MemOp::GlobalLoadDword
                        | MemOp::GlobalLoadDwordx4
                        | MemOp::BufferStoreDword
                        | MemOp::BufferStoreDwordx2
                        | MemOp::BufferStoreDwordx3
                        | MemOp::BufferStoreDwordx4
                        | MemOp::GlobalStoreDword
                        | MemOp::GlobalStoreDwordx4 => {
                            let is_store = matches!(
                                op,
                                MemOp::BufferStoreDword
                                    | MemOp::BufferStoreDwordx2
                                    | MemOp::BufferStoreDwordx3
                                    | MemOp::BufferStoreDwordx4
                                    | MemOp::GlobalStoreDword
                                    | MemOp::GlobalStoreDwordx4
                            );
                            let raw_idx_val = resolve_operand_u32(
                                &mut module,
                                cur_blk,
                                Rdna2Operand::Vgpr(*addr_reg),
                                &state.vgpr_val,
                                &state.sgpr_val,
                            );
                            let base_off_bytes = (*offset).max(0) as u32;
                            let is_vs_vertex_fetch = !is_store
                                && !is_byte_offset_mubuf
                                && module.stage == ShaderStage::Vertex
                                && vs_vertex_index_vals.contains(&raw_idx_val);
                            let vs_stride_dwords = vs_vertex_stride_bytes / 4;
                            let is_unaligned_vs_fetch = is_vs_vertex_fetch
                                && (vs_vertex_stride_bytes % 4 != 0 || base_off_bytes % 4 != 0);
                            let const_soffset_bytes = if (129..=192).contains(soffset) {
                                u32::from(*soffset - 128)
                            } else {
                                0
                            };
                            let dyn_soffset_bytes = if *soffset <= 105
                                && state.sgpr_val.contains_key(soffset)
                                && !state.sgpr_desc_table.contains_key(soffset)
                            {
                                Some(resolve_operand_u32(
                                    &mut module,
                                    cur_blk,
                                    Rdna2Operand::Sgpr(*soffset),
                                    &state.vgpr_val,
                                    &state.sgpr_val,
                                ))
                            } else {
                                None
                            };
                            let total_const_off_bytes =
                                base_off_bytes.saturating_add(const_soffset_bytes);
                            let is_unaligned_offen_load =
                                is_byte_offset_mubuf && !is_store && total_const_off_bytes % 4 != 0;
                            let idx_val = if is_vs_vertex_fetch
                                && !is_unaligned_vs_fetch
                                && vs_stride_dwords > 1
                            {
                                let stride_c = module.push_op(
                                    cur_blk,
                                    IrType::U32,
                                    IrOp::ConstU32(vs_stride_dwords),
                                    StageTag::Vertex,
                                );
                                module.push_op(
                                    cur_blk,
                                    IrType::U32,
                                    IrOp::MulU32(raw_idx_val, stride_c),
                                    StageTag::Vertex,
                                )
                            } else if is_byte_offset_mubuf && !is_unaligned_offen_load {
                                let byte_base = if let Some(soff_val) = dyn_soffset_bytes {
                                    module.push_op(
                                        cur_blk,
                                        IrType::U32,
                                        IrOp::AddU32(raw_idx_val, soff_val),
                                        StageTag::Shared,
                                    )
                                } else {
                                    raw_idx_val
                                };
                                let two_c = module.push_op(
                                    cur_blk,
                                    IrType::U32,
                                    IrOp::ConstU32(2),
                                    StageTag::Shared,
                                );
                                module.push_op(
                                    cur_blk,
                                    IrType::U32,
                                    IrOp::ShrU32(byte_base, two_c),
                                    StageTag::Shared,
                                )
                            } else if let Some(soff_val) = dyn_soffset_bytes {
                                let two_c = module.push_op(
                                    cur_blk,
                                    IrType::U32,
                                    IrOp::ConstU32(2),
                                    StageTag::Shared,
                                );
                                let soff_dwords = module.push_op(
                                    cur_blk,
                                    IrType::U32,
                                    IrOp::ShrU32(soff_val, two_c),
                                    StageTag::Shared,
                                );
                                module.push_op(
                                    cur_blk,
                                    IrType::U32,
                                    IrOp::AddU32(raw_idx_val, soff_dwords),
                                    StageTag::Shared,
                                )
                            } else {
                                raw_idx_val
                            };
                            let is_u32_buf = module
                                .bindings
                                .iter()
                                .find(|b| b.binding == binding)
                                .is_some_and(|b| {
                                    matches!(b.kind, BindingKind::StorageBufferU32 { .. })
                                });
                            let dword_count: u32 = match op {
                                MemOp::BufferLoadDword
                                | MemOp::GlobalLoadDword
                                | MemOp::BufferStoreDword
                                | MemOp::GlobalStoreDword => 1,
                                MemOp::BufferLoadDwordx2 | MemOp::BufferStoreDwordx2 => 2,
                                MemOp::BufferLoadDwordx3 | MemOp::BufferStoreDwordx3 => 3,
                                MemOp::BufferLoadDwordx4
                                | MemOp::GlobalLoadDwordx4
                                | MemOp::BufferStoreDwordx4
                                | MemOp::GlobalStoreDwordx4 => 4,
                                _ => 1,
                            };
                            if is_unaligned_vs_fetch {
                                let stride_c = module.push_op(
                                    cur_blk,
                                    IrType::U32,
                                    IrOp::ConstU32(vs_vertex_stride_bytes),
                                    StageTag::Vertex,
                                );
                                let vert_byte_base = module.push_op(
                                    cur_blk,
                                    IrType::U32,
                                    IrOp::MulU32(raw_idx_val, stride_c),
                                    StageTag::Vertex,
                                );
                                for lane in 0..dword_count {
                                    let lane_off_bytes = base_off_bytes.saturating_add(lane * 4);
                                    let byte_addr = if lane_off_bytes == 0 {
                                        vert_byte_base
                                    } else {
                                        let off_c = module.push_op(
                                            cur_blk,
                                            IrType::U32,
                                            IrOp::ConstU32(lane_off_bytes),
                                            StageTag::Vertex,
                                        );
                                        module.push_op(
                                            cur_blk,
                                            IrType::U32,
                                            IrOp::AddU32(vert_byte_base, off_c),
                                            StageTag::Vertex,
                                        )
                                    };
                                    let word_u32 = emit_load_unaligned_u32_at_byte_addr(
                                        &mut module,
                                        cur_blk,
                                        binding,
                                        is_u32_buf,
                                        byte_addr,
                                    );
                                    let reg = data_reg.saturating_add(lane as u8);
                                    if is_u32_buf {
                                        state.vgpr_val.insert(reg, (word_u32, IrType::U32));
                                    } else {
                                        let fval = module.push_op(
                                            cur_blk,
                                            IrType::F32,
                                            IrOp::BitcastU32ToF32(word_u32),
                                            StageTag::Shared,
                                        );
                                        state.vgpr_val.insert(reg, (fval, IrType::F32));
                                    }
                                }
                                continue;
                            }
                            if is_unaligned_offen_load {
                                let byte_base = if let Some(soff_val) = dyn_soffset_bytes {
                                    module.push_op(
                                        cur_blk,
                                        IrType::U32,
                                        IrOp::AddU32(raw_idx_val, soff_val),
                                        StageTag::Shared,
                                    )
                                } else {
                                    raw_idx_val
                                };
                                for lane in 0..dword_count {
                                    let lane_off_bytes =
                                        total_const_off_bytes.saturating_add(lane * 4);
                                    let off_c = module.push_op(
                                        cur_blk,
                                        IrType::U32,
                                        IrOp::ConstU32(lane_off_bytes),
                                        StageTag::Shared,
                                    );
                                    let byte_addr = module.push_op(
                                        cur_blk,
                                        IrType::U32,
                                        IrOp::AddU32(byte_base, off_c),
                                        StageTag::Shared,
                                    );
                                    let word_u32 = emit_load_unaligned_u32_at_byte_addr(
                                        &mut module,
                                        cur_blk,
                                        binding,
                                        is_u32_buf,
                                        byte_addr,
                                    );
                                    let reg = data_reg.saturating_add(lane as u8);
                                    if is_u32_buf {
                                        state.vgpr_val.insert(reg, (word_u32, IrType::U32));
                                    } else {
                                        let fval = module.push_op(
                                            cur_blk,
                                            IrType::F32,
                                            IrOp::BitcastU32ToF32(word_u32),
                                            StageTag::Shared,
                                        );
                                        state.vgpr_val.insert(reg, (fval, IrType::F32));
                                    }
                                }
                                continue;
                            }
                            let base_off_dwords = total_const_off_bytes / 4;

                            for lane in 0..dword_count {
                                let off_dwords = base_off_dwords.saturating_add(lane);
                                let elem_idx = if off_dwords == 0 {
                                    idx_val
                                } else {
                                    let off_c = module.push_op(
                                        cur_blk,
                                        IrType::U32,
                                        IrOp::ConstU32(off_dwords),
                                        StageTag::Shared,
                                    );
                                    module.push_op(
                                        cur_blk,
                                        IrType::U32,
                                        IrOp::AddU32(idx_val, off_c),
                                        StageTag::Shared,
                                    )
                                };
                                let reg = data_reg.saturating_add(lane as u8);
                                if is_store {
                                    if is_u32_buf {
                                        let val = resolve_operand_u32(
                                            &mut module,
                                            cur_blk,
                                            Rdna2Operand::Vgpr(reg),
                                            &state.vgpr_val,
                                            &state.sgpr_val,
                                        );
                                        module.push_void_op(
                                            cur_blk,
                                            IrOp::StoreStorageU32 {
                                                binding,
                                                index: elem_idx,
                                                value: val,
                                            },
                                            StageTag::Shared,
                                        );
                                    } else {
                                        let val = resolve_operand_f32(
                                            &mut module,
                                            cur_blk,
                                            Rdna2Operand::Vgpr(reg),
                                            &state.vgpr_val,
                                            &state.sgpr_val,
                                        );
                                        module.push_void_op(
                                            cur_blk,
                                            IrOp::StoreStorageF32 {
                                                binding,
                                                index: elem_idx,
                                                value: val,
                                            },
                                            StageTag::Shared,
                                        );
                                    }
                                } else if is_u32_buf {
                                    let loaded = module.push_op(
                                        cur_blk,
                                        IrType::U32,
                                        IrOp::LoadStorageU32 {
                                            binding,
                                            index: elem_idx,
                                        },
                                        StageTag::Shared,
                                    );
                                    state.vgpr_val.insert(reg, (loaded, IrType::U32));
                                } else {
                                    let loaded = module.push_op(
                                        cur_blk,
                                        IrType::F32,
                                        IrOp::LoadStorageF32 {
                                            binding,
                                            index: elem_idx,
                                        },
                                        StageTag::Shared,
                                    );
                                    state.vgpr_val.insert(reg, (loaded, IrType::F32));
                                }
                            }
                        }
                        _ => {}
                    }
                }
                // Spec: https://gpuopen.com/machine-readable-isa/ (ENC_MIMG)
                // A16=1: address components are 16-bit, so reading each VGPR as f32 is wrong.
                Rdna2InsnKind::Bvh64IntersectRay(BvhIntersectRayDesc { a16: true, .. })
                | Rdna2InsnKind::ImageSample(ImageSampleDesc { a16: true, .. }) => {
                    return Err(AlError::new(
                        ErrorKind::Unsupported,
                        "shader::ir",
                        format!(
                            "MIMG with 16-bit addresses (A16) at word {} is not supported",
                            insn.word_offset
                        ),
                    ));
                }
                Rdna2InsnKind::Bvh64IntersectRay(desc) => {
                    let accel_binding = resolve_srsrc_binding(
                        &mut module,
                        &mut srsrc_ctx,
                        &state.sgpr_desc_table,
                        desc.srsrc_sgpr,
                        SrsrcAccessClass::AccelerationStructure,
                        false,
                        0,
                    );
                    let node_ptr =
                        module.push_op(cur_blk, IrType::U64, IrOp::ConstU64(0), StageTag::Shared);
                    let tmax =
                        resolve_vgpr_f32(&mut module, cur_blk, desc.tmax_vgpr, &state.vgpr_val);
                    let ox = resolve_vgpr_f32(
                        &mut module,
                        cur_blk,
                        desc.origin_vgpr_xyz.0,
                        &state.vgpr_val,
                    );
                    let oy = resolve_vgpr_f32(
                        &mut module,
                        cur_blk,
                        desc.origin_vgpr_xyz.1,
                        &state.vgpr_val,
                    );
                    let oz = resolve_vgpr_f32(
                        &mut module,
                        cur_blk,
                        desc.origin_vgpr_xyz.2,
                        &state.vgpr_val,
                    );
                    let origin = module.push_op(
                        cur_blk,
                        IrType::Vec3F32,
                        IrOp::MakeVec3F32(ox, oy, oz),
                        StageTag::Shared,
                    );

                    let dx = resolve_vgpr_f32(
                        &mut module,
                        cur_blk,
                        desc.dir_vgpr_xyz.0,
                        &state.vgpr_val,
                    );
                    let dy = resolve_vgpr_f32(
                        &mut module,
                        cur_blk,
                        desc.dir_vgpr_xyz.1,
                        &state.vgpr_val,
                    );
                    let dz = resolve_vgpr_f32(
                        &mut module,
                        cur_blk,
                        desc.dir_vgpr_xyz.2,
                        &state.vgpr_val,
                    );
                    let dir = module.push_op(
                        cur_blk,
                        IrType::Vec3F32,
                        IrOp::MakeVec3F32(dx, dy, dz),
                        StageTag::Shared,
                    );

                    let ix = resolve_vgpr_f32(
                        &mut module,
                        cur_blk,
                        desc.inv_dir_vgpr_xyz.0,
                        &state.vgpr_val,
                    );
                    let iy = resolve_vgpr_f32(
                        &mut module,
                        cur_blk,
                        desc.inv_dir_vgpr_xyz.1,
                        &state.vgpr_val,
                    );
                    let iz = resolve_vgpr_f32(
                        &mut module,
                        cur_blk,
                        desc.inv_dir_vgpr_xyz.2,
                        &state.vgpr_val,
                    );
                    let inv_dir = module.push_op(
                        cur_blk,
                        IrType::Vec3F32,
                        IrOp::MakeVec3F32(ix, iy, iz),
                        StageTag::Shared,
                    );

                    let hit_vec = module.push_op(
                        cur_blk,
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
                            cur_blk,
                            IrType::F32,
                            IrOp::ExtractVecF32 {
                                vec: hit_vec,
                                index: lane,
                            },
                            StageTag::Shared,
                        );
                        state.vgpr_val.insert(
                            desc.vdst_vgpr.saturating_add(lane as u8),
                            (comp, IrType::F32),
                        );
                    }
                }
                Rdna2InsnKind::ImageSample(desc) => {
                    let image_binding = resolve_srsrc_binding(
                        &mut module,
                        &mut srsrc_ctx,
                        &state.sgpr_desc_table,
                        desc.srsrc_sgpr,
                        SrsrcAccessClass::SampledImage,
                        false,
                        0,
                    );
                    let sampler_binding = resolve_srsrc_binding(
                        &mut module,
                        &mut srsrc_ctx,
                        &state.sgpr_desc_table,
                        desc.ssamp_sgpr,
                        SrsrcAccessClass::Sampler,
                        false,
                        0,
                    );
                    if desc.depth_compare {
                        let dref_reg = desc.vaddr_base_vgpr;
                        let u_reg = desc.extra_vaddr_vgprs[0]
                            .unwrap_or_else(|| desc.vaddr_base_vgpr.saturating_add(1));
                        let v_reg = desc.extra_vaddr_vgprs[1]
                            .unwrap_or_else(|| desc.vaddr_base_vgpr.saturating_add(2));
                        let dref =
                            resolve_vgpr_f32(&mut module, cur_blk, dref_reg, &state.vgpr_val);
                        let u = resolve_vgpr_f32(&mut module, cur_blk, u_reg, &state.vgpr_val);
                        let v = resolve_vgpr_f32(&mut module, cur_blk, v_reg, &state.vgpr_val);
                        let uv = module.push_op(
                            cur_blk,
                            IrType::Vec2F32,
                            IrOp::MakeVec2F32(u, v),
                            StageTag::Shared,
                        );
                        let dref_val = module.push_op(
                            cur_blk,
                            IrType::F32,
                            IrOp::SampleTexture2dDref {
                                image_binding,
                                sampler_binding,
                                uv,
                                dref,
                                explicit_lod_zero: desc.lod_zero,
                            },
                            StageTag::Shared,
                        );
                        module.telemetry.image_sample_ops += 1;
                        state
                            .vgpr_val
                            .insert(desc.vdst_vgpr, (dref_val, IrType::F32));
                    } else if desc.gather4 {
                        let u_reg = desc.vaddr_base_vgpr;
                        let v_reg = desc.extra_vaddr_vgprs[0]
                            .unwrap_or_else(|| desc.vaddr_base_vgpr.saturating_add(1));
                        let u = resolve_vgpr_f32(&mut module, cur_blk, u_reg, &state.vgpr_val);
                        let v = resolve_vgpr_f32(&mut module, cur_blk, v_reg, &state.vgpr_val);
                        let uv = module.push_op(
                            cur_blk,
                            IrType::Vec2F32,
                            IrOp::MakeVec2F32(u, v),
                            StageTag::Shared,
                        );
                        let component = match desc.dmask & 0xF {
                            0x2 => 1,
                            0x4 => 2,
                            0x8 => 3,
                            _ => 0,
                        };
                        let gathered = module.push_op(
                            cur_blk,
                            IrType::Vec4F32,
                            IrOp::GatherTexture2d {
                                image_binding,
                                sampler_binding,
                                uv,
                                component,
                            },
                            StageTag::Shared,
                        );
                        module.telemetry.image_sample_ops += 1;
                        for lane in 0..4u32 {
                            let comp = module.push_op(
                                cur_blk,
                                IrType::F32,
                                IrOp::ExtractVecF32 {
                                    vec: gathered,
                                    index: lane,
                                },
                                StageTag::Shared,
                            );
                            state.vgpr_val.insert(
                                desc.vdst_vgpr.saturating_add(lane as u8),
                                (comp, IrType::F32),
                            );
                        }
                    } else {
                        let u_reg = desc.vaddr_base_vgpr;
                        let v_reg = desc.extra_vaddr_vgprs[0]
                            .unwrap_or_else(|| desc.vaddr_base_vgpr.saturating_add(1));
                        let u = resolve_vgpr_f32(&mut module, cur_blk, u_reg, &state.vgpr_val);
                        let v = resolve_vgpr_f32(&mut module, cur_blk, v_reg, &state.vgpr_val);
                        let uv = module.push_op(
                            cur_blk,
                            IrType::Vec2F32,
                            IrOp::MakeVec2F32(u, v),
                            StageTag::Shared,
                        );
                        let lod = if desc.explicit_lod {
                            let lod_reg = desc.extra_vaddr_vgprs[1]
                                .unwrap_or_else(|| desc.vaddr_base_vgpr.saturating_add(2));
                            Some(resolve_vgpr_f32(
                                &mut module,
                                cur_blk,
                                lod_reg,
                                &state.vgpr_val,
                            ))
                        } else if !desc.lod_zero && module.stage == ShaderStage::Fragment {
                            None
                        } else {
                            Some(module.push_op(
                                cur_blk,
                                IrType::F32,
                                IrOp::ConstF32(0.0),
                                StageTag::Shared,
                            ))
                        };
                        let is_bindless = module
                            .bindings
                            .iter()
                            .find(|b| b.binding == image_binding)
                            .is_some_and(|b| matches!(b.kind, BindingKind::SampledImage2dArray));
                        let texel = if is_bindless {
                            let image_index = resolve_operand_u32(
                                &mut module,
                                cur_blk,
                                Rdna2Operand::Sgpr(desc.srsrc_sgpr),
                                &state.vgpr_val,
                                &state.sgpr_val,
                            );
                            module.telemetry.bindless_image_samples += 1;
                            module.push_op(
                                cur_blk,
                                IrType::Vec4F32,
                                IrOp::SampleTexture2dArray {
                                    image_array_binding: image_binding,
                                    image_index,
                                    sampler_binding,
                                    uv,
                                    lod,
                                },
                                StageTag::Shared,
                            )
                        } else {
                            module.push_op(
                                cur_blk,
                                IrType::Vec4F32,
                                IrOp::SampleTexture2d {
                                    image_binding,
                                    sampler_binding,
                                    uv,
                                    lod,
                                },
                                StageTag::Shared,
                            )
                        };
                        module.telemetry.image_sample_ops += 1;

                        let mask = if desc.dmask == 0 { 0xF } else { desc.dmask };
                        let mut dst_reg = desc.vdst_vgpr;
                        for lane in 0..4u32 {
                            if (mask & (1 << lane)) != 0 {
                                let comp = module.push_op(
                                    cur_blk,
                                    IrType::F32,
                                    IrOp::ExtractVecF32 {
                                        vec: texel,
                                        index: lane,
                                    },
                                    StageTag::Shared,
                                );
                                state.vgpr_val.insert(dst_reg, (comp, IrType::F32));
                                dst_reg = dst_reg.saturating_add(1);
                            }
                        }
                    }
                }
                Rdna2InsnKind::ImageLoadStore(desc) => {
                    let image_binding = resolve_srsrc_binding(
                        &mut module,
                        &mut srsrc_ctx,
                        &state.sgpr_desc_table,
                        desc.srsrc_sgpr,
                        SrsrcAccessClass::StorageImage,
                        desc.is_store,
                        0,
                    );
                    let x_reg = desc.vaddr_base_vgpr;
                    let y_reg = desc.extra_vaddr_vgprs[0]
                        .unwrap_or_else(|| desc.vaddr_base_vgpr.saturating_add(1));
                    let x = resolve_operand_u32(
                        &mut module,
                        cur_blk,
                        Rdna2Operand::Vgpr(x_reg),
                        &state.vgpr_val,
                        &state.sgpr_val,
                    );
                    let y = resolve_operand_u32(
                        &mut module,
                        cur_blk,
                        Rdna2Operand::Vgpr(y_reg),
                        &state.vgpr_val,
                        &state.sgpr_val,
                    );
                    let binding_kind = module
                        .bindings
                        .iter()
                        .find(|b| b.binding == image_binding)
                        .map(|b| b.kind);
                    let mask = if desc.dmask == 0 { 0xF } else { desc.dmask };
                    if desc.is_store {
                        if matches!(binding_kind, Some(BindingKind::StorageImage2d)) {
                            let mut src_reg = desc.vdata_vgpr;
                            let mut comps = [ValueId(0); 4];
                            for (lane, comp) in comps.iter_mut().enumerate() {
                                if (mask & (1 << lane)) != 0 {
                                    *comp = resolve_vgpr_f32(
                                        &mut module,
                                        cur_blk,
                                        src_reg,
                                        &state.vgpr_val,
                                    );
                                    src_reg = src_reg.saturating_add(1);
                                } else {
                                    *comp = module.push_op(
                                        cur_blk,
                                        IrType::F32,
                                        IrOp::ConstF32(0.0),
                                        StageTag::Shared,
                                    );
                                }
                            }
                            let val_vec = module.push_op(
                                cur_blk,
                                IrType::Vec4F32,
                                IrOp::MakeVec4F32(comps[0], comps[1], comps[2], comps[3]),
                                StageTag::Shared,
                            );
                            module.push_void_op(
                                cur_blk,
                                IrOp::StoreStorageImage2d {
                                    image_binding,
                                    x,
                                    y,
                                    value: val_vec,
                                },
                                StageTag::Shared,
                            );
                            module.telemetry.image_sample_ops += 1;
                        } else if let Some(
                            BindingKind::StorageBufferF32 { .. }
                            | BindingKind::StorageBufferU32 { .. },
                        ) = binding_kind
                        {
                            let is_u32_buf =
                                matches!(binding_kind, Some(BindingKind::StorageBufferU32 { .. }));
                            let mut src_reg = desc.vdata_vgpr;
                            for lane in 0..4u32 {
                                if (mask & (1 << lane)) != 0 {
                                    let lane_c = module.push_op(
                                        cur_blk,
                                        IrType::U32,
                                        IrOp::ConstU32(lane),
                                        StageTag::Shared,
                                    );
                                    let elem_idx = module.push_op(
                                        cur_blk,
                                        IrType::U32,
                                        IrOp::AddU32(x, lane_c),
                                        StageTag::Shared,
                                    );
                                    if is_u32_buf {
                                        let val = resolve_operand_u32(
                                            &mut module,
                                            cur_blk,
                                            Rdna2Operand::Vgpr(src_reg),
                                            &state.vgpr_val,
                                            &state.sgpr_val,
                                        );
                                        module.push_void_op(
                                            cur_blk,
                                            IrOp::StoreStorageU32 {
                                                binding: image_binding,
                                                index: elem_idx,
                                                value: val,
                                            },
                                            StageTag::Shared,
                                        );
                                    } else {
                                        let val = resolve_vgpr_f32(
                                            &mut module,
                                            cur_blk,
                                            src_reg,
                                            &state.vgpr_val,
                                        );
                                        module.push_void_op(
                                            cur_blk,
                                            IrOp::StoreStorageF32 {
                                                binding: image_binding,
                                                index: elem_idx,
                                                value: val,
                                            },
                                            StageTag::Shared,
                                        );
                                    }
                                    src_reg = src_reg.saturating_add(1);
                                }
                            }
                        }
                    } else if matches!(
                        binding_kind,
                        Some(BindingKind::StorageImage2d | BindingKind::SampledImage2d)
                    ) {
                        let op = if matches!(binding_kind, Some(BindingKind::StorageImage2d)) {
                            IrOp::LoadStorageImage2d {
                                image_binding,
                                x,
                                y,
                            }
                        } else {
                            IrOp::FetchTexture2d {
                                image_binding,
                                x,
                                y,
                            }
                        };
                        let texel = module.push_op(cur_blk, IrType::Vec4F32, op, StageTag::Shared);
                        module.telemetry.image_sample_ops += 1;
                        let mut dst_reg = desc.vdata_vgpr;
                        for lane in 0..4u32 {
                            if (mask & (1 << lane)) != 0 {
                                let comp = module.push_op(
                                    cur_blk,
                                    IrType::F32,
                                    IrOp::ExtractVecF32 {
                                        vec: texel,
                                        index: lane,
                                    },
                                    StageTag::Shared,
                                );
                                state.vgpr_val.insert(dst_reg, (comp, IrType::F32));
                                dst_reg = dst_reg.saturating_add(1);
                            }
                        }
                    } else {
                        let mut dst_reg = desc.vdata_vgpr;
                        for lane in 0..4u32 {
                            if (mask & (1 << lane)) != 0 {
                                let zero = module.push_op(
                                    cur_blk,
                                    IrType::F32,
                                    IrOp::ConstF32(0.0),
                                    StageTag::Shared,
                                );
                                state.vgpr_val.insert(dst_reg, (zero, IrType::F32));
                                dst_reg = dst_reg.saturating_add(1);
                            }
                        }
                    }
                }
                Rdna2InsnKind::Export {
                    target,
                    en_mask,
                    compr,
                    vsrcs,
                    ..
                } => {
                    if *compr && *target < 8 {
                        let rg_u32 = resolve_operand_u32(
                            &mut module,
                            cur_blk,
                            Rdna2Operand::Vgpr(vsrcs[0]),
                            &state.vgpr_val,
                            &state.sgpr_val,
                        );
                        let ba_u32 = resolve_operand_u32(
                            &mut module,
                            cur_blk,
                            Rdna2Operand::Vgpr(vsrcs[1]),
                            &state.vgpr_val,
                            &state.sgpr_val,
                        );
                        let rg = module.push_op(
                            cur_blk,
                            IrType::Vec2F32,
                            IrOp::UnpackHalf2x16(rg_u32),
                            StageTag::Shared,
                        );
                        let ba = module.push_op(
                            cur_blk,
                            IrType::Vec2F32,
                            IrOp::UnpackHalf2x16(ba_u32),
                            StageTag::Shared,
                        );
                        let c0 = module.push_op(
                            cur_blk,
                            IrType::F32,
                            IrOp::ExtractVecF32 { vec: rg, index: 0 },
                            StageTag::Shared,
                        );
                        let c1 = module.push_op(
                            cur_blk,
                            IrType::F32,
                            IrOp::ExtractVecF32 { vec: rg, index: 1 },
                            StageTag::Shared,
                        );
                        let c2 = module.push_op(
                            cur_blk,
                            IrType::F32,
                            IrOp::ExtractVecF32 { vec: ba, index: 0 },
                            StageTag::Shared,
                        );
                        let c3 = module.push_op(
                            cur_blk,
                            IrType::F32,
                            IrOp::ExtractVecF32 { vec: ba, index: 1 },
                            StageTag::Shared,
                        );
                        let exported = module.push_op(
                            cur_blk,
                            IrType::Vec4F32,
                            IrOp::MakeVec4F32(c0, c1, c2, c3),
                            StageTag::Shared,
                        );
                        module.push_void_op(
                            cur_blk,
                            IrOp::StoreOutput {
                                location: u32::from(*target),
                                value: exported,
                            },
                            StageTag::Shared,
                        );
                        continue;
                    }
                    let c0 = resolve_vgpr_f32(&mut module, cur_blk, vsrcs[0], &state.vgpr_val);
                    let c1 = resolve_vgpr_f32(&mut module, cur_blk, vsrcs[1], &state.vgpr_val);
                    if *target == 12 {
                        let c2 = resolve_vgpr_f32(&mut module, cur_blk, vsrcs[2], &state.vgpr_val);
                        let c3 = resolve_vgpr_f32(&mut module, cur_blk, vsrcs[3], &state.vgpr_val);
                        let vec4 = module.push_op(
                            cur_blk,
                            IrType::Vec4F32,
                            IrOp::MakeVec4F32(c0, c1, c2, c3),
                            StageTag::Shared,
                        );
                        module.push_void_op(
                            cur_blk,
                            IrOp::StoreBuiltInPosition(vec4),
                            StageTag::Vertex,
                        );
                    } else {
                        let loc = if *target >= 32 {
                            u32::from(*target - 32)
                        } else {
                            u32::from(*target)
                        };
                        let exported = if *target >= 32 && *en_mask == 0x3 {
                            module.push_op(
                                cur_blk,
                                IrType::Vec2F32,
                                IrOp::MakeVec2F32(c0, c1),
                                StageTag::Shared,
                            )
                        } else if *target >= 32 && *en_mask == 0x7 {
                            let c2 =
                                resolve_vgpr_f32(&mut module, cur_blk, vsrcs[2], &state.vgpr_val);
                            module.push_op(
                                cur_blk,
                                IrType::Vec3F32,
                                IrOp::MakeVec3F32(c0, c1, c2),
                                StageTag::Shared,
                            )
                        } else {
                            let c2 =
                                resolve_vgpr_f32(&mut module, cur_blk, vsrcs[2], &state.vgpr_val);
                            let c3 =
                                resolve_vgpr_f32(&mut module, cur_blk, vsrcs[3], &state.vgpr_val);
                            module.push_op(
                                cur_blk,
                                IrType::Vec4F32,
                                IrOp::MakeVec4F32(c0, c1, c2, c3),
                                StageTag::Shared,
                            )
                        };
                        module.push_void_op(
                            cur_blk,
                            IrOp::StoreOutput {
                                location: loc,
                                value: exported,
                            },
                            StageTag::Shared,
                        );
                    }
                }
                Rdna2InsnKind::ScalarCtrl { op, simm16 } => match op {
                    ScalarCtrlOp::SEndpgm => {
                        term = IrTerminator::Return;
                        break;
                    }
                    ScalarCtrlOp::SBranch => {
                        let target = target_block(insn, *simm16)?;
                        term = IrTerminator::Branch(target);
                        break;
                    }
                    ScalarCtrlOp::SCbranchVccz | ScalarCtrlOp::SCbranchVccnz => {
                        let target = target_block(insn, *simm16)?;
                        if b_idx + 1 >= ranges.len() {
                            return Err(AlError::parse(
                                "shader::ir",
                                format!(
                                    "conditional branch at word {} has no fallthrough block",
                                    insn.word_offset
                                ),
                            ));
                        }
                        let fall = BlockId((b_idx + 1) as u32);
                        let cond = state.vcc_cond.unwrap_or_else(|| {
                            module.push_op(
                                cur_blk,
                                IrType::Bool,
                                IrOp::ConstBool(false),
                                StageTag::Shared,
                            )
                        });
                        let (true_target, false_target) =
                            if matches!(op, ScalarCtrlOp::SCbranchVccz) {
                                (fall, target)
                            } else {
                                (target, fall)
                            };
                        term = IrTerminator::CondBranch {
                            cond,
                            true_target,
                            false_target,
                            merge_block: None,
                        };
                        break;
                    }
                    ScalarCtrlOp::SCbranchScc0 | ScalarCtrlOp::SCbranchScc1 => {
                        let target = target_block(insn, *simm16)?;
                        if b_idx + 1 >= ranges.len() {
                            return Err(AlError::parse(
                                "shader::ir",
                                format!(
                                    "conditional branch at word {} has no fallthrough block",
                                    insn.word_offset
                                ),
                            ));
                        }
                        let fall = BlockId((b_idx + 1) as u32);
                        let cond = state.scc_cond.unwrap_or_else(|| {
                            module.push_op(
                                cur_blk,
                                IrType::Bool,
                                IrOp::ConstBool(false),
                                StageTag::Shared,
                            )
                        });
                        let (true_target, false_target) =
                            if matches!(op, ScalarCtrlOp::SCbranchScc0) {
                                (fall, target)
                            } else {
                                (target, fall)
                            };
                        term = IrTerminator::CondBranch {
                            cond,
                            true_target,
                            false_target,
                            merge_block: None,
                        };
                        break;
                    }
                    _ => {}
                },
                _ => {}
            }
        }

        if let Some(blk) = module.blocks.iter_mut().find(|b| b.id == cur_blk) {
            blk.terminator = term;
        }
        if let Some(pending) = pending_loop_phis.remove(&cur_blk) {
            for (hdr_blk, phi_id, source) in pending {
                let latch_val = match source {
                    LoopValue::Vgpr(reg) => state.vgpr_val.get(&reg).map(|(v, _)| *v),
                    LoopValue::Sgpr(reg) => state.sgpr_val.get(&reg).map(|(v, _)| *v),
                    LoopValue::Scc => state.scc_cond,
                    LoopValue::Vcc => state.vcc_cond,
                };
                if let Some(val) = latch_val {
                    if let Some(hdr) = module.blocks.iter_mut().find(|b| b.id == hdr_blk) {
                        for inst in &mut hdr.ops {
                            if inst.result == Some(phi_id) {
                                if let IrOp::Phi { incoming } = &mut inst.op {
                                    incoming.push((cur_blk, val));
                                }
                            }
                        }
                    }
                }
            }
        }
        exit_states.insert(cur_blk, state);
    }

    // Structurize detected natural loops into explicit LoopBranch / LoopHeaderBranch terminators.
    for (hdr_blk, latch_blk) in while_loops {
        if let Some(hdr) = module.blocks.iter_mut().find(|b| b.id == hdr_blk) {
            if let IrTerminator::CondBranch {
                cond,
                true_target,
                false_target,
                ..
            } = hdr.terminator
            {
                let true_in_loop = true_target.0 >= hdr_blk.0 && true_target.0 <= latch_blk.0;
                let merge_block = if true_in_loop {
                    false_target
                } else {
                    true_target
                };
                hdr.terminator = IrTerminator::LoopBranch {
                    cond,
                    true_target,
                    false_target,
                    merge_block,
                    continue_target: latch_blk,
                };
            }
        }
    }

    let mut split_headers = BTreeMap::new();
    for (hdr_blk, latch_blk) in dowhile_loops {
        let Some(latch_idx) = module.blocks.iter().position(|b| b.id == latch_blk) else {
            continue;
        };
        let IrTerminator::CondBranch {
            cond,
            true_target,
            false_target,
            ..
        } = module.blocks[latch_idx].terminator
        else {
            continue;
        };
        let exit_blk = if true_target == hdr_blk {
            false_target
        } else {
            true_target
        };
        let cont_id = BlockId(module.blocks.len() as u32);
        let new_true = if true_target == hdr_blk {
            cont_id
        } else {
            true_target
        };
        let new_false = if false_target == hdr_blk {
            cont_id
        } else {
            false_target
        };
        module.blocks[latch_idx].terminator = IrTerminator::CondBranch {
            cond,
            true_target: new_true,
            false_target: new_false,
            merge_block: None,
        };

        let Some(hdr_idx) = module.blocks.iter().position(|b| b.id == hdr_blk) else {
            continue;
        };
        if hdr_idx > latch_idx {
            continue;
        }
        for inst in &mut module.blocks[hdr_idx].ops {
            if let IrOp::Phi { incoming } = &mut inst.op {
                for (pred, _) in incoming.iter_mut() {
                    if *pred == latch_blk {
                        *pred = cont_id;
                    }
                }
            }
        }

        let body_id = BlockId((module.blocks.len() + 1) as u32);
        let mut phi_ops = Vec::new();
        let mut body_ops = Vec::new();
        for inst in module.blocks[hdr_idx].ops.drain(..) {
            if matches!(inst.op, IrOp::Phi { .. }) {
                phi_ops.push(inst);
            } else {
                body_ops.push(inst);
            }
        }
        let body_term = module.blocks[hdr_idx].terminator.clone();
        module.blocks[hdr_idx].ops = phi_ops;
        module.blocks[hdr_idx].terminator = IrTerminator::LoopHeaderBranch {
            target: body_id,
            merge_block: exit_blk,
            continue_target: cont_id,
        };

        split_headers.insert(hdr_blk, body_id);
        module.blocks.insert(
            hdr_idx + 1,
            IrBlock {
                id: body_id,
                label: format!("loop_body_{}", hdr_blk.0),
                ops: body_ops,
                terminator: body_term,
            },
        );
        // The latch dominates the continue block, including in multi-block loops.
        module.blocks.insert(
            latch_idx + 2,
            IrBlock {
                id: cont_id,
                label: format!("loop_cont_{}", hdr_blk.0),
                ops: Vec::new(),
                terminator: IrTerminator::Branch(hdr_blk),
            },
        );
    }

    // Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpPhi
    // Original outgoing edges now start in the split bodies. Update their
    // successors, including any nested loop headers, in one pass.
    if !split_headers.is_empty() {
        for block in &mut module.blocks {
            for inst in &mut block.ops {
                if let IrOp::Phi { incoming } = &mut inst.op {
                    for (pred, _) in incoming {
                        if let Some(&body) = split_headers.get(pred) {
                            *pred = body;
                        }
                    }
                }
            }
        }
    }

    // Prune unused auto-inferred `alr2_auto_b*` placeholder bindings that were superseded
    // by SMEM descriptor-table indirection (`alr2_s*` / `alr2_dt_*`) during lifting.
    if !srsrc_ctx.initial_bindings_empty {
        module.bindings.retain(|b| {
            !b.name.starts_with("alr2_auto_b") || srsrc_ctx.used_bindings.contains(&b.binding)
        });
    }

    Ok(module)
}

/// Canonical 6-step RDNA2 DPP16 wave64 butterfly sum reduction control sequence:
/// `row_shr:1`, `row_shr:2`, `row_shr:4`, `row_shr:8`, `row_bcast:15`, `row_bcast:31`.
const WAVE64_FADD_DPP_REDUCE_CTRLS: [u16; 6] = [0x111, 0x112, 0x114, 0x118, 0x142, 0x143];

/// Recognizes a complete 6-step `v_add_f32` DPP16 wave64 butterfly reduction chain starting at
/// `start` within the basic-block slice `[start, end)`.
fn match_wave64_fadd_dpp_reduction(
    insns: &[Rdna2Instruction],
    start: usize,
    end: usize,
) -> Option<(u8, u8, usize)> {
    let steps = WAVE64_FADD_DPP_REDUCE_CTRLS.len();
    if start + steps > end {
        return None;
    }
    let Rdna2InsnKind::VectorDpp {
        op: VectorAluOp::VAddF32,
        vdst,
        vsrc0: input_vgpr,
        vsrc1,
        dpp_ctrl,
        row_mask: 0xF,
        bank_mask: 0xF,
        bound_ctrl: true,
    } = insns[start].kind
    else {
        return None;
    };
    if input_vgpr != vsrc1 || dpp_ctrl != WAVE64_FADD_DPP_REDUCE_CTRLS[0] {
        return None;
    }
    for (offset, &expected_ctrl) in WAVE64_FADD_DPP_REDUCE_CTRLS.iter().enumerate().skip(1) {
        let Rdna2InsnKind::VectorDpp {
            op: VectorAluOp::VAddF32,
            vdst: step_vdst,
            vsrc0: step_vsrc0,
            vsrc1: step_vsrc1,
            dpp_ctrl: step_ctrl,
            row_mask: 0xF,
            bank_mask: 0xF,
            bound_ctrl: true,
        } = insns[start + offset].kind
        else {
            return None;
        };
        if step_vdst != vdst
            || step_vsrc0 != vdst
            || step_vsrc1 != vdst
            || step_ctrl != expected_ctrl
        {
            return None;
        }
    }
    Some((vdst, input_vgpr, steps))
}

fn collect_written_regs(
    insns: &[Rdna2Instruction],
) -> (
    std::collections::BTreeSet<u8>,
    std::collections::BTreeSet<u8>,
) {
    let mut vgprs = std::collections::BTreeSet::new();
    let mut sgprs = std::collections::BTreeSet::new();
    for insn in insns {
        match &insn.kind {
            Rdna2InsnKind::ScalarAlu {
                sdst: Rdna2Operand::Sgpr(s),
                ..
            } => {
                sgprs.insert(*s);
            }
            Rdna2InsnKind::VectorAlu { vdst, .. }
            | Rdna2InsnKind::VectorDpp { vdst, .. }
            | Rdna2InsnKind::Vintrp { vdst, .. } => {
                vgprs.insert(*vdst);
            }
            Rdna2InsnKind::Vop3p(desc) => {
                vgprs.insert(desc.vdst);
            }
            Rdna2InsnKind::Mtbuf(desc) if !desc.op.is_store() => {
                for lane in 0..desc.op.component_count() {
                    vgprs.insert(desc.vdata.saturating_add(lane));
                }
            }
            Rdna2InsnKind::ImageLoadStore(desc) if !desc.is_store => {
                let count = if desc.dmask == 0 {
                    4
                } else {
                    desc.dmask.count_ones() as u8
                };
                for lane in 0..count {
                    vgprs.insert(desc.vdata_vgpr.saturating_add(lane));
                }
            }
            Rdna2InsnKind::VectorCmp { sdst: Some(s), .. } => {
                sgprs.insert(*s);
            }
            Rdna2InsnKind::Memory {
                op,
                data_reg,
                is_scalar,
                ..
            } => {
                if matches!(op, MemOp::SLoadDwordx16 | MemOp::SBufferLoadDwordx16) {
                    for lane in 0..16u8 {
                        sgprs.insert(data_reg.saturating_add(lane));
                    }
                } else if matches!(op, MemOp::SLoadDwordx8 | MemOp::SBufferLoadDwordx8) {
                    for lane in 0..8u8 {
                        sgprs.insert(data_reg.saturating_add(lane));
                    }
                } else if matches!(op, MemOp::SLoadDwordx4 | MemOp::SBufferLoadDwordx4) {
                    for lane in 0..4u8 {
                        sgprs.insert(data_reg.saturating_add(lane));
                    }
                } else if matches!(op, MemOp::SLoadDwordx2 | MemOp::SBufferLoadDwordx2) {
                    for lane in 0..2u8 {
                        sgprs.insert(data_reg.saturating_add(lane));
                    }
                } else if matches!(op, MemOp::BufferLoadDwordx4 | MemOp::GlobalLoadDwordx4) {
                    for lane in 0..4u8 {
                        vgprs.insert(data_reg.saturating_add(lane));
                    }
                } else if matches!(op, MemOp::BufferLoadDwordx3) {
                    for lane in 0..3u8 {
                        vgprs.insert(data_reg.saturating_add(lane));
                    }
                } else if matches!(op, MemOp::BufferLoadDwordx2) {
                    for lane in 0..2u8 {
                        vgprs.insert(data_reg.saturating_add(lane));
                    }
                } else if matches!(
                    op,
                    MemOp::SLoadDword
                        | MemOp::SBufferLoadDword
                        | MemOp::BufferLoadDword
                        | MemOp::GlobalLoadDword
                ) {
                    if *is_scalar {
                        sgprs.insert(*data_reg);
                    } else {
                        vgprs.insert(*data_reg);
                    }
                }
            }
            _ => {}
        }
    }
    (vgprs, sgprs)
}

// Split a set of already lifted incoming edges and merge their SSA values
// before the target. No loop terminators have been introduced at this stage.
fn join_forward_edges(
    module: &mut ShaderModule,
    target: BlockId,
    preds: &[BlockId],
    exit_states: &mut BTreeMap<BlockId, LifterRegState>,
) -> Result<BlockId, AlError> {
    let join = BlockId(module.blocks.len() as u32);
    let sources: std::collections::BTreeSet<_> = preds.iter().copied().collect();
    let redirect = |edge: &mut BlockId| {
        if *edge == target {
            *edge = join;
        }
    };
    for block in &mut module.blocks {
        if sources.contains(&block.id) {
            match &mut block.terminator {
                IrTerminator::Branch(edge) => redirect(edge),
                IrTerminator::CondBranch {
                    true_target,
                    false_target,
                    ..
                } => {
                    redirect(true_target);
                    redirect(false_target);
                }
                _ => {}
            }
        }
    }
    let index = module
        .blocks
        .iter()
        .position(|b| b.id == target)
        .ok_or_else(|| AlError::invalid_input("shader::ir", "missing loop join target"))?;
    module.blocks.insert(
        index,
        IrBlock {
            id: join,
            label: format!("loop_join_{}", join.0),
            ops: Vec::new(),
            terminator: IrTerminator::Branch(target),
        },
    );
    let state = if let [pred] = preds {
        exit_states
            .get(pred)
            .cloned()
            .ok_or_else(|| AlError::invalid_input("shader::ir", "missing loop exit state"))?
    } else {
        merge_predecessor_states(module, join, preds, exit_states)
    };
    exit_states.insert(join, state);
    Ok(join)
}

fn merge_predecessor_states(
    module: &mut ShaderModule,
    cur_blk: BlockId,
    preds: &[BlockId],
    exit_states: &BTreeMap<BlockId, LifterRegState>,
) -> LifterRegState {
    let mut merged = LifterRegState::default();
    let ready_preds: Vec<BlockId> = preds
        .iter()
        .copied()
        .filter(|p| exit_states.contains_key(p))
        .collect();
    if ready_preds.is_empty() {
        return merged;
    }

    let first_state = &exit_states[&ready_preds[0]];
    // SCC and VCC can be live through a conditional join into the latch.
    // Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpPhi
    let mut merge_flag = |flag: fn(&LifterRegState) -> Option<ValueId>| {
        let first = flag(first_state)?;
        let mut incoming = Vec::with_capacity(ready_preds.len());
        for &pred in &ready_preds {
            incoming.push((pred, flag(&exit_states[&pred])?));
        }
        if incoming.iter().all(|&(_, value)| value == first) {
            Some(first)
        } else {
            Some(module.push_op(
                cur_blk,
                IrType::Bool,
                IrOp::Phi { incoming },
                StageTag::Shared,
            ))
        }
    };
    merged.scc_cond = merge_flag(|s| s.scc_cond);
    merged.vcc_cond = merge_flag(|s| s.vcc_cond);

    for (&reg, &(first_val, first_ty)) in &first_state.vgpr_val {
        let mut incoming = Vec::with_capacity(ready_preds.len());
        let mut all_present = true;
        let mut all_same = true;
        for &p in &ready_preds {
            if let Some(&(val, ty)) = exit_states[&p].vgpr_val.get(&reg) {
                if ty != first_ty {
                    all_present = false;
                    break;
                }
                if val != first_val {
                    all_same = false;
                }
                incoming.push((p, val));
            } else {
                all_present = false;
                break;
            }
        }
        if all_present {
            if all_same {
                merged.vgpr_val.insert(reg, (first_val, first_ty));
            } else {
                let phi =
                    module.push_op(cur_blk, first_ty, IrOp::Phi { incoming }, StageTag::Shared);
                merged.vgpr_val.insert(reg, (phi, first_ty));
            }
        }
    }

    for (&reg, &entry) in &first_state.sgpr_desc_table {
        if ready_preds
            .iter()
            .all(|p| exit_states[p].sgpr_desc_table.get(&reg) == Some(&entry))
        {
            merged.sgpr_desc_table.insert(reg, entry);
        }
    }

    for (&reg, &(first_val, first_ty)) in &first_state.sgpr_val {
        let mut incoming = Vec::with_capacity(ready_preds.len());
        let mut all_present = true;
        let mut all_same = true;
        for &p in &ready_preds {
            if let Some(&(val, ty)) = exit_states[&p].sgpr_val.get(&reg) {
                if ty != first_ty {
                    all_present = false;
                    break;
                }
                if val != first_val {
                    all_same = false;
                }
                incoming.push((p, val));
            } else {
                all_present = false;
                break;
            }
        }
        if all_present {
            if all_same {
                merged.sgpr_val.insert(reg, (first_val, first_ty));
            } else {
                let phi =
                    module.push_op(cur_blk, first_ty, IrOp::Phi { incoming }, StageTag::Shared);
                merged.sgpr_val.insert(reg, (phi, first_ty));
            }
        }
    }

    merged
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
    sgpr_val: &mut BTreeMap<u8, (ValueId, IrType)>,
) -> Result<(), AlError> {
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
        VectorAluOp::VSubrevF32 => {
            let a = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_f32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineFloatBits(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(entry, IrType::F32, IrOp::SubF32(b, a), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VMulF32 | VectorAluOp::VMulLegacyF32 => {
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
        VectorAluOp::VFmaF32 | VectorAluOp::VMadakF32 | VectorAluOp::VFmaakF32 => {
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
        VectorAluOp::VMadmkF32 | VectorAluOp::VFmamkF32 => {
            // dst = src0 * K(src2) + src1
            let a = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_f32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineFloatBits(0)),
                vgpr_val,
                sgpr_val,
            );
            let k = resolve_operand_f32(
                module,
                entry,
                src2.unwrap_or(Rdna2Operand::InlineFloatBits(1.0f32.to_bits())),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(entry, IrType::F32, IrOp::FmaF32(a, k, b), StageTag::Shared);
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
        VectorAluOp::VAddF16
        | VectorAluOp::VSubF16
        | VectorAluOp::VSubrevF16
        | VectorAluOp::VMulF16
        | VectorAluOp::VFmacF16
        | VectorAluOp::VFmamkF16
        | VectorAluOp::VFmaakF16
        | VectorAluOp::VMaxF16
        | VectorAluOp::VMinF16 => {
            let s0_u = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let s1_u = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let a_v2 = module.push_op(
                entry,
                IrType::Vec2F32,
                IrOp::UnpackHalf2x16(s0_u),
                StageTag::Shared,
            );
            let a = module.push_op(
                entry,
                IrType::F32,
                IrOp::ExtractVecF32 {
                    vec: a_v2,
                    index: 0,
                },
                StageTag::Shared,
            );
            let b_v2 = module.push_op(
                entry,
                IrType::Vec2F32,
                IrOp::UnpackHalf2x16(s1_u),
                StageTag::Shared,
            );
            let b = module.push_op(
                entry,
                IrType::F32,
                IrOp::ExtractVecF32 {
                    vec: b_v2,
                    index: 0,
                },
                StageTag::Shared,
            );
            let res_f = match op {
                VectorAluOp::VAddF16 => {
                    module.push_op(entry, IrType::F32, IrOp::AddF32(a, b), StageTag::Shared)
                }
                VectorAluOp::VSubF16 => {
                    module.push_op(entry, IrType::F32, IrOp::SubF32(a, b), StageTag::Shared)
                }
                VectorAluOp::VSubrevF16 => {
                    module.push_op(entry, IrType::F32, IrOp::SubF32(b, a), StageTag::Shared)
                }
                VectorAluOp::VMulF16 => {
                    module.push_op(entry, IrType::F32, IrOp::MulF32(a, b), StageTag::Shared)
                }
                VectorAluOp::VMaxF16 => {
                    module.push_op(entry, IrType::F32, IrOp::MaxF32(a, b), StageTag::Shared)
                }
                VectorAluOp::VMinF16 => {
                    module.push_op(entry, IrType::F32, IrOp::MinF32(a, b), StageTag::Shared)
                }
                VectorAluOp::VFmacF16 => {
                    let dst_u = resolve_operand_u32(
                        module,
                        entry,
                        Rdna2Operand::Vgpr(vdst),
                        vgpr_val,
                        sgpr_val,
                    );
                    let dst_v2 = module.push_op(
                        entry,
                        IrType::Vec2F32,
                        IrOp::UnpackHalf2x16(dst_u),
                        StageTag::Shared,
                    );
                    let c = module.push_op(
                        entry,
                        IrType::F32,
                        IrOp::ExtractVecF32 {
                            vec: dst_v2,
                            index: 0,
                        },
                        StageTag::Shared,
                    );
                    module.push_op(entry, IrType::F32, IrOp::FmaF32(a, b, c), StageTag::Shared)
                }
                VectorAluOp::VFmamkF16 | VectorAluOp::VFmaakF16 => {
                    let k_u = resolve_operand_u32(
                        module,
                        entry,
                        src2.unwrap_or(Rdna2Operand::InlineInt(0)),
                        vgpr_val,
                        sgpr_val,
                    );
                    let k_v2 = module.push_op(
                        entry,
                        IrType::Vec2F32,
                        IrOp::UnpackHalf2x16(k_u),
                        StageTag::Shared,
                    );
                    let k = module.push_op(
                        entry,
                        IrType::F32,
                        IrOp::ExtractVecF32 {
                            vec: k_v2,
                            index: 0,
                        },
                        StageTag::Shared,
                    );
                    if matches!(op, VectorAluOp::VFmamkF16) {
                        module.push_op(entry, IrType::F32, IrOp::FmaF32(a, k, b), StageTag::Shared)
                    } else {
                        module.push_op(entry, IrType::F32, IrOp::FmaF32(a, b, k), StageTag::Shared)
                    }
                }
                _ => unreachable!(),
            };
            let zero = module.push_op(entry, IrType::F32, IrOp::ConstF32(0.0), StageTag::Shared);
            let pair = module.push_op(
                entry,
                IrType::Vec2F32,
                IrOp::MakeVec2F32(res_f, zero),
                StageTag::Shared,
            );
            let packed = module.push_op(
                entry,
                IrType::U32,
                IrOp::PackHalf2x16(pair),
                StageTag::Shared,
            );
            vgpr_val.insert(vdst, (packed, IrType::U32));
        }
        VectorAluOp::VPkFmacF16 => {
            let s0_u = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let s1_u = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let d_u =
                resolve_operand_u32(module, entry, Rdna2Operand::Vgpr(vdst), vgpr_val, sgpr_val);
            let a = module.push_op(
                entry,
                IrType::Vec2F32,
                IrOp::UnpackHalf2x16(s0_u),
                StageTag::Shared,
            );
            let b = module.push_op(
                entry,
                IrType::Vec2F32,
                IrOp::UnpackHalf2x16(s1_u),
                StageTag::Shared,
            );
            let c = module.push_op(
                entry,
                IrType::Vec2F32,
                IrOp::UnpackHalf2x16(d_u),
                StageTag::Shared,
            );
            let a0 = module.push_op(
                entry,
                IrType::F32,
                IrOp::ExtractVecF32 { vec: a, index: 0 },
                StageTag::Shared,
            );
            let a1 = module.push_op(
                entry,
                IrType::F32,
                IrOp::ExtractVecF32 { vec: a, index: 1 },
                StageTag::Shared,
            );
            let b0 = module.push_op(
                entry,
                IrType::F32,
                IrOp::ExtractVecF32 { vec: b, index: 0 },
                StageTag::Shared,
            );
            let b1 = module.push_op(
                entry,
                IrType::F32,
                IrOp::ExtractVecF32 { vec: b, index: 1 },
                StageTag::Shared,
            );
            let c0 = module.push_op(
                entry,
                IrType::F32,
                IrOp::ExtractVecF32 { vec: c, index: 0 },
                StageTag::Shared,
            );
            let c1 = module.push_op(
                entry,
                IrType::F32,
                IrOp::ExtractVecF32 { vec: c, index: 1 },
                StageTag::Shared,
            );
            let r0 = module.push_op(
                entry,
                IrType::F32,
                IrOp::FmaF32(a0, b0, c0),
                StageTag::Shared,
            );
            let r1 = module.push_op(
                entry,
                IrType::F32,
                IrOp::FmaF32(a1, b1, c1),
                StageTag::Shared,
            );
            let pair = module.push_op(
                entry,
                IrType::Vec2F32,
                IrOp::MakeVec2F32(r0, r1),
                StageTag::Shared,
            );
            let packed = module.push_op(
                entry,
                IrType::U32,
                IrOp::PackHalf2x16(pair),
                StageTag::Shared,
            );
            vgpr_val.insert(vdst, (packed, IrType::U32));
        }
        VectorAluOp::VCvtF32I32 => {
            let u = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::CvtI32ToF32(u), StageTag::Shared);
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
        VectorAluOp::VCvtI32F32 => {
            let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::U32, IrOp::CvtF32ToI32(f), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VCvtF16F32 => {
            let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let zero = module.push_op(entry, IrType::F32, IrOp::ConstF32(0.0), StageTag::Shared);
            let pair = module.push_op(
                entry,
                IrType::Vec2F32,
                IrOp::MakeVec2F32(f, zero),
                StageTag::Shared,
            );
            let r = module.push_op(
                entry,
                IrType::U32,
                IrOp::PackHalf2x16(pair),
                StageTag::Shared,
            );
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VCvtF32F16 => {
            let u = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let pair = module.push_op(
                entry,
                IrType::Vec2F32,
                IrOp::UnpackHalf2x16(u),
                StageTag::Shared,
            );
            let r = module.push_op(
                entry,
                IrType::F32,
                IrOp::ExtractVecF32 {
                    vec: pair,
                    index: 0,
                },
                StageTag::Shared,
            );
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VFractF32 => {
            let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::FractF32(f), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VTruncF32 => {
            let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::TruncF32(f), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VCeilF32 => {
            let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::CeilF32(f), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VRndneF32 => {
            let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::RoundEvenF32(f), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VFloorF32 => {
            let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::FloorF32(f), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VExpF32 => {
            let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::Exp2F32(f), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VLogF32 => {
            let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::Log2F32(f), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VRcpF32 => {
            let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::RcpF32(f), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VRsqF32 => {
            let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::RsqF32(f), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VSqrtF32 => {
            let f = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::SqrtF32(f), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VSinF32 => {
            // AMD GFX10.3 V_SIN_F32 takes turns: sin(src0 * 2 * pi).
            let turns = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let tau = module.push_op(
                entry,
                IrType::F32,
                IrOp::ConstF32(std::f32::consts::TAU),
                StageTag::Shared,
            );
            let rad = module.push_op(
                entry,
                IrType::F32,
                IrOp::MulF32(turns, tau),
                StageTag::Shared,
            );
            let r = module.push_op(entry, IrType::F32, IrOp::SinF32(rad), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VCosF32 => {
            // AMD GFX10.3 V_COS_F32 takes turns: cos(src0 * 2 * pi).
            let turns = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let tau = module.push_op(
                entry,
                IrType::F32,
                IrOp::ConstF32(std::f32::consts::TAU),
                StageTag::Shared,
            );
            let rad = module.push_op(
                entry,
                IrType::F32,
                IrOp::MulF32(turns, tau),
                StageTag::Shared,
            );
            let r = module.push_op(entry, IrType::F32, IrOp::CosF32(rad), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VDot2cF32F16 => {
            // AMD GFX10.3 V_DOT2C_F32_F16: vdst = s0.f16[0]*s1.f16[0] + s0.f16[1]*s1.f16[1] + vdst.
            let s0_u = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let s1_u = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let acc = resolve_vgpr_f32(module, entry, vdst, vgpr_val);
            let a = module.push_op(
                entry,
                IrType::Vec2F32,
                IrOp::UnpackHalf2x16(s0_u),
                StageTag::Shared,
            );
            let b = module.push_op(
                entry,
                IrType::Vec2F32,
                IrOp::UnpackHalf2x16(s1_u),
                StageTag::Shared,
            );
            let a0 = module.push_op(
                entry,
                IrType::F32,
                IrOp::ExtractVecF32 { vec: a, index: 0 },
                StageTag::Shared,
            );
            let a1 = module.push_op(
                entry,
                IrType::F32,
                IrOp::ExtractVecF32 { vec: a, index: 1 },
                StageTag::Shared,
            );
            let b0 = module.push_op(
                entry,
                IrType::F32,
                IrOp::ExtractVecF32 { vec: b, index: 0 },
                StageTag::Shared,
            );
            let b1 = module.push_op(
                entry,
                IrType::F32,
                IrOp::ExtractVecF32 { vec: b, index: 1 },
                StageTag::Shared,
            );
            let p0 = module.push_op(
                entry,
                IrType::F32,
                IrOp::FmaF32(a0, b0, acc),
                StageTag::Shared,
            );
            let r = module.push_op(
                entry,
                IrType::F32,
                IrOp::FmaF32(a1, b1, p0),
                StageTag::Shared,
            );
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VReadfirstlaneB32 => {
            // AMD GFX10.3 V_READFIRSTLANE_B32: broadcast first active lane of src0 to scalar sdst.
            let (val, ty) = resolve_operand_any(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(
                entry,
                ty,
                IrOp::SubgroupBroadcastFirst { val },
                StageTag::Shared,
            );
            sgpr_val.insert(vdst & 0x7F, (r, ty));
        }
        VectorAluOp::VAndOrB32 => {
            // AMD GFX10.3 V_AND_OR_B32: (src0 & src1) | src2.
            let a = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let c = resolve_operand_u32(
                module,
                entry,
                src2.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let and_v = module.push_op(entry, IrType::U32, IrOp::AndU32(a, b), StageTag::Shared);
            let r = module.push_op(entry, IrType::U32, IrOp::OrU32(and_v, c), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VCvtPkrtzF16F32 => {
            let a = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_f32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineFloatBits(0)),
                vgpr_val,
                sgpr_val,
            );
            let lo = lower_f32_to_f16_rtz(module, entry, a);
            let hi = lower_f32_to_f16_rtz(module, entry, b);
            let sixteen = module.push_op(entry, IrType::U32, IrOp::ConstU32(16), StageTag::Shared);
            let hi_shifted = module.push_op(
                entry,
                IrType::U32,
                IrOp::ShlU32(hi, sixteen),
                StageTag::Shared,
            );
            let r = module.push_op(
                entry,
                IrType::U32,
                IrOp::OrU32(lo, hi_shifted),
                StageTag::Shared,
            );
            vgpr_val.insert(vdst, (r, IrType::U32));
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
        VectorAluOp::VMed3F32 => {
            let a = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_f32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineFloatBits(0)),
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
            let r = module.push_op(entry, IrType::F32, IrOp::Med3F32(a, b, c), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VBfeU32 => {
            let base = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let offset = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let width = resolve_operand_u32(
                module,
                entry,
                src2.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(
                entry,
                IrType::U32,
                IrOp::BfeU32 {
                    base,
                    offset,
                    width,
                },
                StageTag::Shared,
            );
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VBfeI32 => {
            let base = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let offset = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let width = resolve_operand_u32(
                module,
                entry,
                src2.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(
                entry,
                IrType::U32,
                IrOp::BfeI32 {
                    base,
                    offset,
                    width,
                },
                StageTag::Shared,
            );
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VBfiB32 => {
            let mask = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let insert = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let base = resolve_operand_u32(
                module,
                entry,
                src2.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(
                entry,
                IrType::U32,
                IrOp::BfiB32 { mask, insert, base },
                StageTag::Shared,
            );
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VFrexpMantF32 => {
            let x = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let r = module.push_op(entry, IrType::F32, IrOp::FrexpMantF32(x), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VLdexpF32 => {
            let mant = resolve_operand_f32(module, entry, src0, vgpr_val, sgpr_val);
            let exp_bits = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(
                entry,
                IrType::F32,
                IrOp::LdexpF32 { mant, exp_bits },
                StageTag::Shared,
            );
            vgpr_val.insert(vdst, (r, IrType::F32));
        }
        VectorAluOp::VAddNcU32 | VectorAluOp::VAddCoCiU32 => {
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
        VectorAluOp::VSubNcU32 | VectorAluOp::VSubCoCiU32 => {
            let a = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(entry, IrType::U32, IrOp::SubU32(a, b), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VSubrevNcU32 | VectorAluOp::VSubrevCoCiU32 => {
            let a = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(entry, IrType::U32, IrOp::SubU32(b, a), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VLshlAddU32 => {
            // V_LSHL_ADD_U32: (src0 << (src1 & 31)) + src2
            let a = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let shift = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let addend = resolve_operand_u32(
                module,
                entry,
                src2.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let shifted =
                module.push_op(entry, IrType::U32, IrOp::ShlU32(a, shift), StageTag::Shared);
            let r = module.push_op(
                entry,
                IrType::U32,
                IrOp::AddU32(shifted, addend),
                StageTag::Shared,
            );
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
        VectorAluOp::VLshrrevB32 => {
            // RDNA2 v_lshrrev_b32 vdst, shift(src0), val(src1) => src1 >> src0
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
                IrOp::ShrU32(val, shift),
                StageTag::Shared,
            );
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VAshrrevI32 => {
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
                IrOp::AshrI32(val, shift),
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
        VectorAluOp::VXorB32 => {
            let a = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let r = module.push_op(entry, IrType::U32, IrOp::XorU32(a, b), StageTag::Shared);
            vgpr_val.insert(vdst, (r, IrType::U32));
        }
        VectorAluOp::VXnorB32 => {
            let a = resolve_operand_u32(module, entry, src0, vgpr_val, sgpr_val);
            let b = resolve_operand_u32(
                module,
                entry,
                src1.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let x = module.push_op(entry, IrType::U32, IrOp::XorU32(a, b), StageTag::Shared);
            let all_ones = module.push_op(
                entry,
                IrType::U32,
                IrOp::ConstU32(u32::MAX),
                StageTag::Shared,
            );
            let r = module.push_op(
                entry,
                IrType::U32,
                IrOp::XorU32(x, all_ones),
                StageTag::Shared,
            );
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
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "shader::ir",
                format!("unsupported RDNA2 vector ALU op in lifter: {other:?}"),
            ));
        }
    }
    Ok(())
}

fn clamp_0_1_f32(module: &mut ShaderModule, blk: BlockId, v: ValueId) -> ValueId {
    let zero = module.push_op(blk, IrType::F32, IrOp::ConstF32(0.0), StageTag::Shared);
    let one = module.push_op(blk, IrType::F32, IrOp::ConstF32(1.0), StageTag::Shared);
    let lo = module.push_op(blk, IrType::F32, IrOp::MaxF32(v, zero), StageTag::Shared);
    module.push_op(blk, IrType::F32, IrOp::MinF32(lo, one), StageTag::Shared)
}

fn lift_vop3p(
    module: &mut ShaderModule,
    blk: BlockId,
    desc: Vop3pDesc,
    vgpr_val: &mut BTreeMap<u8, (ValueId, IrType)>,
    sgpr_val: &BTreeMap<u8, (ValueId, IrType)>,
) -> Result<(), AlError> {
    match desc.op {
        Vop3pOp::VPkFmaF16
        | Vop3pOp::VPkAddF16
        | Vop3pOp::VPkMulF16
        | Vop3pOp::VPkMinF16
        | Vop3pOp::VPkMaxF16 => {
            let unpack_lanes =
                |m: &mut ShaderModule, op: Rdna2Operand, idx: u8| -> (ValueId, ValueId) {
                    let raw = resolve_operand_u32(m, blk, op, vgpr_val, sgpr_val);
                    let v2 = m.push_op(
                        blk,
                        IrType::Vec2F32,
                        IrOp::UnpackHalf2x16(raw),
                        StageTag::Shared,
                    );
                    let lo_sel = u32::from((desc.op_sel >> idx) & 1);
                    let hi_sel = u32::from((desc.op_sel_hi >> idx) & 1);
                    let mut lo = m.push_op(
                        blk,
                        IrType::F32,
                        IrOp::ExtractVecF32 {
                            vec: v2,
                            index: lo_sel,
                        },
                        StageTag::Shared,
                    );
                    let mut hi = m.push_op(
                        blk,
                        IrType::F32,
                        IrOp::ExtractVecF32 {
                            vec: v2,
                            index: hi_sel,
                        },
                        StageTag::Shared,
                    );
                    if ((desc.neg >> idx) & 1) != 0 {
                        lo = m.push_op(blk, IrType::F32, IrOp::NegF32(lo), StageTag::Shared);
                    }
                    if ((desc.neg_hi >> idx) & 1) != 0 {
                        hi = m.push_op(blk, IrType::F32, IrOp::NegF32(hi), StageTag::Shared);
                    }
                    (lo, hi)
                };
            let (a0, a1) = unpack_lanes(module, desc.src0, 0);
            let (b0, b1) = unpack_lanes(module, desc.src1, 1);
            let (mut r0, mut r1) = match desc.op {
                Vop3pOp::VPkFmaF16 => {
                    let (c0, c1) =
                        unpack_lanes(module, desc.src2.unwrap_or(Rdna2Operand::InlineInt(0)), 2);
                    (
                        module.push_op(
                            blk,
                            IrType::F32,
                            IrOp::FmaF32(a0, b0, c0),
                            StageTag::Shared,
                        ),
                        module.push_op(
                            blk,
                            IrType::F32,
                            IrOp::FmaF32(a1, b1, c1),
                            StageTag::Shared,
                        ),
                    )
                }
                Vop3pOp::VPkAddF16 => (
                    module.push_op(blk, IrType::F32, IrOp::AddF32(a0, b0), StageTag::Shared),
                    module.push_op(blk, IrType::F32, IrOp::AddF32(a1, b1), StageTag::Shared),
                ),
                Vop3pOp::VPkMulF16 => (
                    module.push_op(blk, IrType::F32, IrOp::MulF32(a0, b0), StageTag::Shared),
                    module.push_op(blk, IrType::F32, IrOp::MulF32(a1, b1), StageTag::Shared),
                ),
                Vop3pOp::VPkMinF16 => (
                    module.push_op(blk, IrType::F32, IrOp::MinF32(a0, b0), StageTag::Shared),
                    module.push_op(blk, IrType::F32, IrOp::MinF32(a1, b1), StageTag::Shared),
                ),
                Vop3pOp::VPkMaxF16 => (
                    module.push_op(blk, IrType::F32, IrOp::MaxF32(a0, b0), StageTag::Shared),
                    module.push_op(blk, IrType::F32, IrOp::MaxF32(a1, b1), StageTag::Shared),
                ),
                _ => unreachable!(),
            };
            if desc.clamp {
                r0 = clamp_0_1_f32(module, blk, r0);
                r1 = clamp_0_1_f32(module, blk, r1);
            }
            let pair = module.push_op(
                blk,
                IrType::Vec2F32,
                IrOp::MakeVec2F32(r0, r1),
                StageTag::Shared,
            );
            let packed =
                module.push_op(blk, IrType::U32, IrOp::PackHalf2x16(pair), StageTag::Shared);
            vgpr_val.insert(desc.vdst, (packed, IrType::U32));
        }
        Vop3pOp::VFmaMixF32 | Vop3pOp::VFmaMixloF16 | Vop3pOp::VFmaMixhiF16 => {
            // For v_fma_mix_*: op_sel_hi[i] selects f16 (1) vs f32 (0); op_sel[i] selects
            // hi/lo half when f16; neg_hi[i] is abs; neg[i] is negate.
            let resolve_mix = |m: &mut ShaderModule, op: Rdna2Operand, idx: u8| -> ValueId {
                let mut v = if ((desc.op_sel_hi >> idx) & 1) != 0 {
                    let raw = resolve_operand_u32(m, blk, op, vgpr_val, sgpr_val);
                    let v2 = m.push_op(
                        blk,
                        IrType::Vec2F32,
                        IrOp::UnpackHalf2x16(raw),
                        StageTag::Shared,
                    );
                    let half_idx = u32::from((desc.op_sel >> idx) & 1);
                    m.push_op(
                        blk,
                        IrType::F32,
                        IrOp::ExtractVecF32 {
                            vec: v2,
                            index: half_idx,
                        },
                        StageTag::Shared,
                    )
                } else {
                    resolve_operand_f32(m, blk, op, vgpr_val, sgpr_val)
                };
                if ((desc.neg_hi >> idx) & 1) != 0 {
                    v = m.push_op(blk, IrType::F32, IrOp::AbsF32(v), StageTag::Shared);
                }
                if ((desc.neg >> idx) & 1) != 0 {
                    v = m.push_op(blk, IrType::F32, IrOp::NegF32(v), StageTag::Shared);
                }
                v
            };
            let s0 = resolve_mix(module, desc.src0, 0);
            let s1 = resolve_mix(module, desc.src1, 1);
            let s2 = resolve_mix(module, desc.src2.unwrap_or(Rdna2Operand::InlineInt(0)), 2);
            let mut r =
                module.push_op(blk, IrType::F32, IrOp::FmaF32(s0, s1, s2), StageTag::Shared);
            if desc.clamp {
                r = clamp_0_1_f32(module, blk, r);
            }
            match desc.op {
                Vop3pOp::VFmaMixF32 => {
                    vgpr_val.insert(desc.vdst, (r, IrType::F32));
                }
                Vop3pOp::VFmaMixloF16 | Vop3pOp::VFmaMixhiF16 => {
                    let prev_u = resolve_operand_u32(
                        module,
                        blk,
                        Rdna2Operand::Vgpr(desc.vdst),
                        vgpr_val,
                        sgpr_val,
                    );
                    let prev_v2 = module.push_op(
                        blk,
                        IrType::Vec2F32,
                        IrOp::UnpackHalf2x16(prev_u),
                        StageTag::Shared,
                    );
                    let pair = if matches!(desc.op, Vop3pOp::VFmaMixloF16) {
                        let hi = module.push_op(
                            blk,
                            IrType::F32,
                            IrOp::ExtractVecF32 {
                                vec: prev_v2,
                                index: 1,
                            },
                            StageTag::Shared,
                        );
                        module.push_op(
                            blk,
                            IrType::Vec2F32,
                            IrOp::MakeVec2F32(r, hi),
                            StageTag::Shared,
                        )
                    } else {
                        let lo = module.push_op(
                            blk,
                            IrType::F32,
                            IrOp::ExtractVecF32 {
                                vec: prev_v2,
                                index: 0,
                            },
                            StageTag::Shared,
                        );
                        module.push_op(
                            blk,
                            IrType::Vec2F32,
                            IrOp::MakeVec2F32(lo, r),
                            StageTag::Shared,
                        )
                    };
                    let packed = module.push_op(
                        blk,
                        IrType::U32,
                        IrOp::PackHalf2x16(pair),
                        StageTag::Shared,
                    );
                    vgpr_val.insert(desc.vdst, (packed, IrType::U32));
                }
                _ => unreachable!(),
            }
        }
        Vop3pOp::VDot2F32F16 => {
            let s0_u = resolve_operand_u32(module, blk, desc.src0, vgpr_val, sgpr_val);
            let s1_u = resolve_operand_u32(module, blk, desc.src1, vgpr_val, sgpr_val);
            let acc = resolve_operand_f32(
                module,
                blk,
                desc.src2.unwrap_or(Rdna2Operand::InlineFloatBits(0)),
                vgpr_val,
                sgpr_val,
            );
            let a = module.push_op(
                blk,
                IrType::Vec2F32,
                IrOp::UnpackHalf2x16(s0_u),
                StageTag::Shared,
            );
            let b = module.push_op(
                blk,
                IrType::Vec2F32,
                IrOp::UnpackHalf2x16(s1_u),
                StageTag::Shared,
            );
            let a0 = module.push_op(
                blk,
                IrType::F32,
                IrOp::ExtractVecF32 { vec: a, index: 0 },
                StageTag::Shared,
            );
            let a1 = module.push_op(
                blk,
                IrType::F32,
                IrOp::ExtractVecF32 { vec: a, index: 1 },
                StageTag::Shared,
            );
            let b0 = module.push_op(
                blk,
                IrType::F32,
                IrOp::ExtractVecF32 { vec: b, index: 0 },
                StageTag::Shared,
            );
            let b1 = module.push_op(
                blk,
                IrType::F32,
                IrOp::ExtractVecF32 { vec: b, index: 1 },
                StageTag::Shared,
            );
            let p0 = module.push_op(
                blk,
                IrType::F32,
                IrOp::FmaF32(a0, b0, acc),
                StageTag::Shared,
            );
            let mut r =
                module.push_op(blk, IrType::F32, IrOp::FmaF32(a1, b1, p0), StageTag::Shared);
            if desc.clamp {
                r = clamp_0_1_f32(module, blk, r);
            }
            vgpr_val.insert(desc.vdst, (r, IrType::F32));
        }
        Vop3pOp::VPkMadI16
        | Vop3pOp::VPkMulLoU16
        | Vop3pOp::VPkAddI16
        | Vop3pOp::VPkSubI16
        | Vop3pOp::VPkLshlrevB16
        | Vop3pOp::VPkLshrrevB16
        | Vop3pOp::VPkAshrrevI16
        | Vop3pOp::VPkMaxI16
        | Vop3pOp::VPkMinI16
        | Vop3pOp::VPkMadU16
        | Vop3pOp::VPkAddU16
        | Vop3pOp::VPkSubU16
        | Vop3pOp::VPkMaxU16
        | Vop3pOp::VPkMinU16 => {
            let mask16 = module.push_op(blk, IrType::U32, IrOp::ConstU32(0xFFFF), StageTag::Shared);
            let c16 = module.push_op(blk, IrType::U32, IrOp::ConstU32(16), StageTag::Shared);
            let unpack_u16 =
                |m: &mut ShaderModule, op: Rdna2Operand, idx: u8| -> (ValueId, ValueId) {
                    let raw = resolve_operand_u32(m, blk, op, vgpr_val, sgpr_val);
                    let raw_lo = m.push_op(
                        blk,
                        IrType::U32,
                        IrOp::AndU32(raw, mask16),
                        StageTag::Shared,
                    );
                    let raw_hi =
                        m.push_op(blk, IrType::U32, IrOp::ShrU32(raw, c16), StageTag::Shared);
                    let lo = if ((desc.op_sel >> idx) & 1) != 0 {
                        raw_hi
                    } else {
                        raw_lo
                    };
                    let hi = if ((desc.op_sel_hi >> idx) & 1) != 0 {
                        raw_hi
                    } else {
                        raw_lo
                    };
                    (lo, hi)
                };
            let (a0, a1) = unpack_u16(module, desc.src0, 0);
            let (b0, b1) = unpack_u16(module, desc.src1, 1);
            let apply_lane =
                |m: &mut ShaderModule, x: ValueId, y: ValueId, z: Option<ValueId>| match desc.op {
                    Vop3pOp::VPkAddI16 | Vop3pOp::VPkAddU16 => {
                        m.push_op(blk, IrType::U32, IrOp::AddU32(x, y), StageTag::Shared)
                    }
                    Vop3pOp::VPkSubI16 | Vop3pOp::VPkSubU16 => {
                        m.push_op(blk, IrType::U32, IrOp::SubU32(x, y), StageTag::Shared)
                    }
                    Vop3pOp::VPkMulLoU16 => {
                        m.push_op(blk, IrType::U32, IrOp::MulU32(x, y), StageTag::Shared)
                    }
                    Vop3pOp::VPkMadI16 | Vop3pOp::VPkMadU16 => {
                        let p = m.push_op(blk, IrType::U32, IrOp::MulU32(x, y), StageTag::Shared);
                        let c = z.unwrap_or_else(|| {
                            m.push_op(blk, IrType::U32, IrOp::ConstU32(0), StageTag::Shared)
                        });
                        m.push_op(blk, IrType::U32, IrOp::AddU32(p, c), StageTag::Shared)
                    }
                    Vop3pOp::VPkLshlrevB16 => {
                        m.push_op(blk, IrType::U32, IrOp::ShlU32(y, x), StageTag::Shared)
                    }
                    Vop3pOp::VPkLshrrevB16 => {
                        m.push_op(blk, IrType::U32, IrOp::ShrU32(y, x), StageTag::Shared)
                    }
                    Vop3pOp::VPkAshrrevI16 => {
                        m.push_op(blk, IrType::U32, IrOp::AshrI32(y, x), StageTag::Shared)
                    }
                    Vop3pOp::VPkMinU16 | Vop3pOp::VPkMinI16 => {
                        let cmp =
                            m.push_op(blk, IrType::Bool, IrOp::CmpLtU32(x, y), StageTag::Shared);
                        m.push_op(
                            blk,
                            IrType::U32,
                            IrOp::Select {
                                cond: cmp,
                                if_true: x,
                                if_false: y,
                            },
                            StageTag::Shared,
                        )
                    }
                    Vop3pOp::VPkMaxU16 | Vop3pOp::VPkMaxI16 => {
                        let cmp =
                            m.push_op(blk, IrType::Bool, IrOp::CmpGtU32(x, y), StageTag::Shared);
                        m.push_op(
                            blk,
                            IrType::U32,
                            IrOp::Select {
                                cond: cmp,
                                if_true: x,
                                if_false: y,
                            },
                            StageTag::Shared,
                        )
                    }
                    _ => unreachable!(),
                };
            let (z0, z1) = if let Some(s2) = desc.src2 {
                let (c0, c1) = unpack_u16(module, s2, 2);
                (Some(c0), Some(c1))
            } else {
                (None, None)
            };
            let r0 = apply_lane(module, a0, b0, z0);
            let r1 = apply_lane(module, a1, b1, z1);
            let lo = module.push_op(blk, IrType::U32, IrOp::AndU32(r0, mask16), StageTag::Shared);
            let hi = module.push_op(blk, IrType::U32, IrOp::ShlU32(r1, c16), StageTag::Shared);
            let packed = module.push_op(blk, IrType::U32, IrOp::OrU32(lo, hi), StageTag::Shared);
            vgpr_val.insert(desc.vdst, (packed, IrType::U32));
        }
        Vop3pOp::VDot2I32I16
        | Vop3pOp::VDot2U32U16
        | Vop3pOp::VDot4I32I8
        | Vop3pOp::VDot4U32U8
        | Vop3pOp::VDot8I32I4
        | Vop3pOp::VDot8U32U4 => {
            let a = resolve_operand_u32(module, blk, desc.src0, vgpr_val, sgpr_val);
            let b = resolve_operand_u32(module, blk, desc.src1, vgpr_val, sgpr_val);
            let mut acc = resolve_operand_u32(
                module,
                blk,
                desc.src2.unwrap_or(Rdna2Operand::InlineInt(0)),
                vgpr_val,
                sgpr_val,
            );
            let (lanes, bits) = match desc.op {
                Vop3pOp::VDot2I32I16 | Vop3pOp::VDot2U32U16 => (2u32, 16u32),
                Vop3pOp::VDot4I32I8 | Vop3pOp::VDot4U32U8 => (4u32, 8u32),
                _ => (8u32, 4u32),
            };
            let is_signed = matches!(
                desc.op,
                Vop3pOp::VDot2I32I16 | Vop3pOp::VDot4I32I8 | Vop3pOp::VDot8I32I4
            );
            let width_c = module.push_op(blk, IrType::U32, IrOp::ConstU32(bits), StageTag::Shared);
            for lane in 0..lanes {
                let off_c = module.push_op(
                    blk,
                    IrType::U32,
                    IrOp::ConstU32(lane * bits),
                    StageTag::Shared,
                );
                let (ea, eb) = if is_signed {
                    (
                        module.push_op(
                            blk,
                            IrType::U32,
                            IrOp::BfeI32 {
                                base: a,
                                offset: off_c,
                                width: width_c,
                            },
                            StageTag::Shared,
                        ),
                        module.push_op(
                            blk,
                            IrType::U32,
                            IrOp::BfeI32 {
                                base: b,
                                offset: off_c,
                                width: width_c,
                            },
                            StageTag::Shared,
                        ),
                    )
                } else {
                    (
                        module.push_op(
                            blk,
                            IrType::U32,
                            IrOp::BfeU32 {
                                base: a,
                                offset: off_c,
                                width: width_c,
                            },
                            StageTag::Shared,
                        ),
                        module.push_op(
                            blk,
                            IrType::U32,
                            IrOp::BfeU32 {
                                base: b,
                                offset: off_c,
                                width: width_c,
                            },
                            StageTag::Shared,
                        ),
                    )
                };
                let prod = module.push_op(blk, IrType::U32, IrOp::MulU32(ea, eb), StageTag::Shared);
                acc = module.push_op(blk, IrType::U32, IrOp::AddU32(acc, prod), StageTag::Shared);
            }
            vgpr_val.insert(desc.vdst, (acc, IrType::U32));
        }
        Vop3pOp::Unknown(raw) => {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "shader::ir",
                format!("unsupported RDNA2 VOP3P op 0x{raw:02X} in lifter"),
            ));
        }
    }
    Ok(())
}

fn emit_load_storage_raw_u32(
    module: &mut ShaderModule,
    blk: BlockId,
    binding: u32,
    is_u32_buf: bool,
    dword_idx: ValueId,
) -> ValueId {
    if is_u32_buf {
        module.push_op(
            blk,
            IrType::U32,
            IrOp::LoadStorageU32 {
                binding,
                index: dword_idx,
            },
            StageTag::Shared,
        )
    } else {
        let f = module.push_op(
            blk,
            IrType::F32,
            IrOp::LoadStorageF32 {
                binding,
                index: dword_idx,
            },
            StageTag::Shared,
        );
        module.push_op(blk, IrType::U32, IrOp::BitcastF32ToU32(f), StageTag::Shared)
    }
}

fn emit_load_unaligned_u32_at_byte_addr(
    module: &mut ShaderModule,
    blk: BlockId,
    binding: u32,
    is_u32_buf: bool,
    byte_addr: ValueId,
) -> ValueId {
    let two_c = module.push_op(blk, IrType::U32, IrOp::ConstU32(2), StageTag::Shared);
    let three_c = module.push_op(blk, IrType::U32, IrOp::ConstU32(3), StageTag::Shared);
    let dword_idx = module.push_op(
        blk,
        IrType::U32,
        IrOp::ShrU32(byte_addr, two_c),
        StageTag::Shared,
    );
    let byte_rem = module.push_op(
        blk,
        IrType::U32,
        IrOp::AndU32(byte_addr, three_c),
        StageTag::Shared,
    );
    let bit_shift = module.push_op(
        blk,
        IrType::U32,
        IrOp::ShlU32(byte_rem, three_c),
        StageTag::Shared,
    );
    let w0 = emit_load_storage_raw_u32(module, blk, binding, is_u32_buf, dword_idx);
    let one_c = module.push_op(blk, IrType::U32, IrOp::ConstU32(1), StageTag::Shared);
    let next_dword = module.push_op(
        blk,
        IrType::U32,
        IrOp::AddU32(dword_idx, one_c),
        StageTag::Shared,
    );
    let w1 = emit_load_storage_raw_u32(module, blk, binding, is_u32_buf, next_dword);
    let lo = module.push_op(
        blk,
        IrType::U32,
        IrOp::ShrU32(w0, bit_shift),
        StageTag::Shared,
    );
    let c32 = module.push_op(blk, IrType::U32, IrOp::ConstU32(32), StageTag::Shared);
    let c31 = module.push_op(blk, IrType::U32, IrOp::ConstU32(31), StageTag::Shared);
    let raw_inv = module.push_op(
        blk,
        IrType::U32,
        IrOp::SubU32(c32, bit_shift),
        StageTag::Shared,
    );
    let inv_shift = module.push_op(
        blk,
        IrType::U32,
        IrOp::AndU32(raw_inv, c31),
        StageTag::Shared,
    );
    let hi = module.push_op(
        blk,
        IrType::U32,
        IrOp::ShlU32(w1, inv_shift),
        StageTag::Shared,
    );
    let combined = module.push_op(blk, IrType::U32, IrOp::OrU32(lo, hi), StageTag::Shared);
    let zero_c = module.push_op(blk, IrType::U32, IrOp::ConstU32(0), StageTag::Shared);
    let is_aligned = module.push_op(
        blk,
        IrType::Bool,
        IrOp::CmpEqU32(bit_shift, zero_c),
        StageTag::Shared,
    );
    module.push_op(
        blk,
        IrType::U32,
        IrOp::Select {
            cond: is_aligned,
            if_true: w0,
            if_false: combined,
        },
        StageTag::Shared,
    )
}

fn emit_extract_and_convert_field(
    module: &mut ShaderModule,
    blk: BlockId,
    word: ValueId,
    bit_offset: u32,
    bit_width: u32,
    num_kind: MtbufNumKind,
) -> (ValueId, IrType) {
    let is_signed = matches!(
        num_kind,
        MtbufNumKind::Snorm | MtbufNumKind::Sscaled | MtbufNumKind::Sint
    );
    let extracted = if is_signed {
        let off_c = module.push_op(
            blk,
            IrType::U32,
            IrOp::ConstU32(bit_offset),
            StageTag::Shared,
        );
        let width_c = module.push_op(
            blk,
            IrType::U32,
            IrOp::ConstU32(bit_width),
            StageTag::Shared,
        );
        module.push_op(
            blk,
            IrType::U32,
            IrOp::BfeI32 {
                base: word,
                offset: off_c,
                width: width_c,
            },
            StageTag::Shared,
        )
    } else {
        let shifted = if bit_offset == 0 {
            word
        } else {
            let sh_c = module.push_op(
                blk,
                IrType::U32,
                IrOp::ConstU32(bit_offset),
                StageTag::Shared,
            );
            module.push_op(blk, IrType::U32, IrOp::ShrU32(word, sh_c), StageTag::Shared)
        };
        if bit_width >= 32 {
            shifted
        } else {
            let mask_c = module.push_op(
                blk,
                IrType::U32,
                IrOp::ConstU32((1u32 << bit_width) - 1),
                StageTag::Shared,
            );
            module.push_op(
                blk,
                IrType::U32,
                IrOp::AndU32(shifted, mask_c),
                StageTag::Shared,
            )
        }
    };

    match num_kind {
        MtbufNumKind::Uint | MtbufNumKind::Sint => (extracted, IrType::U32),
        MtbufNumKind::Uscaled => {
            let f = module.push_op(
                blk,
                IrType::F32,
                IrOp::CvtU32ToF32(extracted),
                StageTag::Shared,
            );
            (f, IrType::F32)
        }
        MtbufNumKind::Sscaled => {
            let f = module.push_op(
                blk,
                IrType::F32,
                IrOp::CvtI32ToF32(extracted),
                StageTag::Shared,
            );
            (f, IrType::F32)
        }
        MtbufNumKind::Unorm => {
            let f = module.push_op(
                blk,
                IrType::F32,
                IrOp::CvtU32ToF32(extracted),
                StageTag::Shared,
            );
            let max_u = ((1u64 << bit_width) - 1) as f32;
            let scale = module.push_op(
                blk,
                IrType::F32,
                IrOp::ConstF32(1.0 / max_u),
                StageTag::Shared,
            );
            let norm = module.push_op(blk, IrType::F32, IrOp::MulF32(f, scale), StageTag::Shared);
            (norm, IrType::F32)
        }
        MtbufNumKind::Snorm => {
            let f = module.push_op(
                blk,
                IrType::F32,
                IrOp::CvtI32ToF32(extracted),
                StageTag::Shared,
            );
            let max_s = ((1u64 << (bit_width - 1)) - 1).max(1) as f32;
            let scale = module.push_op(
                blk,
                IrType::F32,
                IrOp::ConstF32(1.0 / max_s),
                StageTag::Shared,
            );
            let scaled = module.push_op(blk, IrType::F32, IrOp::MulF32(f, scale), StageTag::Shared);
            let neg_one = module.push_op(blk, IrType::F32, IrOp::ConstF32(-1.0), StageTag::Shared);
            let clamped = module.push_op(
                blk,
                IrType::F32,
                IrOp::MaxF32(scaled, neg_one),
                StageTag::Shared,
            );
            (clamped, IrType::F32)
        }
        MtbufNumKind::Float => {
            let f = module.push_op(
                blk,
                IrType::F32,
                IrOp::BitcastU32ToF32(extracted),
                StageTag::Shared,
            );
            (f, IrType::F32)
        }
    }
}

fn emit_mtbuf_default_lane(
    module: &mut ShaderModule,
    blk: BlockId,
    lane: u32,
    is_int_format: bool,
) -> (ValueId, IrType) {
    if is_int_format {
        let v = module.push_op(
            blk,
            IrType::U32,
            IrOp::ConstU32(u32::from(lane == 3)),
            StageTag::Shared,
        );
        (v, IrType::U32)
    } else {
        let v = module.push_op(
            blk,
            IrType::F32,
            IrOp::ConstF32(if lane == 3 { 1.0 } else { 0.0 }),
            StageTag::Shared,
        );
        (v, IrType::F32)
    }
}

#[allow(clippy::too_many_arguments)]
fn lift_mtbuf(
    module: &mut ShaderModule,
    srsrc_ctx: &mut SrsrcBindingCtx,
    sgpr_desc_table: &BTreeMap<u8, (u8, u32)>,
    blk: BlockId,
    desc: MtbufDesc,
    vs_vertex_index_vals: &HashSet<ValueId>,
    vs_vertex_stride_bytes: u32,
    input_loc_types: &mut BTreeMap<u32, IrType>,
    vgpr_val: &mut BTreeMap<u8, (ValueId, IrType)>,
    sgpr_val: &BTreeMap<u8, (ValueId, IrType)>,
) {
    let offset_bytes = u32::from(desc.offset);
    let offset_dwords = offset_bytes / 4;
    let sub_byte_offset = offset_bytes % 4;
    let vs_stride_dwords = vs_vertex_stride_bytes / 4;

    let raw_addr_opt = if desc.idxen || desc.offen {
        Some(resolve_operand_u32(
            module,
            blk,
            Rdna2Operand::Vgpr(desc.vaddr),
            vgpr_val,
            sgpr_val,
        ))
    } else {
        None
    };
    let is_vs_vertex_fetch = !desc.op.is_store()
        && desc.idxen
        && module.stage == ShaderStage::Vertex
        && raw_addr_opt.is_some_and(|v| vs_vertex_index_vals.contains(&v));
    let is_dyn_unaligned_stride = is_vs_vertex_fetch && (vs_vertex_stride_bytes % 4 != 0);

    let is_undeclared_vs_fetch = module.stage == ShaderStage::Vertex
        && !desc.op.is_store()
        && !sgpr_desc_table.contains_key(&desc.srsrc)
        && usize::from(desc.srsrc / 4) >= module.bindings.len();
    let binding = if is_vs_vertex_fetch && has_alr2_bindings(module) {
        resolve_vs_vb0_binding(module, srsrc_ctx)
    } else if is_undeclared_vs_fetch {
        module.binding_for_srsrc(desc.srsrc)
    } else {
        resolve_srsrc_binding(
            module,
            srsrc_ctx,
            sgpr_desc_table,
            desc.srsrc,
            SrsrcAccessClass::StorageBuffer,
            desc.op.is_store(),
            0,
        )
    };
    let comp_count = u32::from(desc.op.component_count());
    let binding_kind = module
        .bindings
        .iter()
        .find(|b| b.binding == binding)
        .map(|b| b.kind);

    let base_idx = if let Some(raw_addr) = raw_addr_opt {
        let addr = if is_vs_vertex_fetch && !is_dyn_unaligned_stride && vs_stride_dwords > 1 {
            let stride_c = module.push_op(
                blk,
                IrType::U32,
                IrOp::ConstU32(vs_stride_dwords),
                StageTag::Vertex,
            );
            module.push_op(
                blk,
                IrType::U32,
                IrOp::MulU32(raw_addr, stride_c),
                StageTag::Vertex,
            )
        } else if desc.offen && !desc.idxen {
            let two_c = module.push_op(blk, IrType::U32, IrOp::ConstU32(2), StageTag::Shared);
            module.push_op(
                blk,
                IrType::U32,
                IrOp::ShrU32(raw_addr, two_c),
                StageTag::Shared,
            )
        } else {
            raw_addr
        };
        if offset_dwords != 0 {
            let off_c = module.push_op(
                blk,
                IrType::U32,
                IrOp::ConstU32(offset_dwords),
                StageTag::Shared,
            );
            module.push_op(
                blk,
                IrType::U32,
                IrOp::AddU32(addr, off_c),
                StageTag::Shared,
            )
        } else {
            addr
        }
    } else {
        module.push_op(
            blk,
            IrType::U32,
            IrOp::ConstU32(offset_dwords),
            StageTag::Shared,
        )
    };

    if desc.op.is_store() {
        if let Some(BindingKind::StorageBufferF32 { .. } | BindingKind::StorageBufferU32 { .. }) =
            binding_kind
        {
            let is_u32_buf = matches!(binding_kind, Some(BindingKind::StorageBufferU32 { .. }));
            for lane in 0..comp_count {
                let elem_idx = if lane == 0 {
                    base_idx
                } else {
                    let lane_c =
                        module.push_op(blk, IrType::U32, IrOp::ConstU32(lane), StageTag::Shared);
                    module.push_op(
                        blk,
                        IrType::U32,
                        IrOp::AddU32(base_idx, lane_c),
                        StageTag::Shared,
                    )
                };
                let reg = desc.vdata.saturating_add(lane as u8);
                if is_u32_buf {
                    let val = resolve_operand_u32(
                        module,
                        blk,
                        Rdna2Operand::Vgpr(reg),
                        vgpr_val,
                        sgpr_val,
                    );
                    module.push_void_op(
                        blk,
                        IrOp::StoreStorageU32 {
                            binding,
                            index: elem_idx,
                            value: val,
                        },
                        StageTag::Shared,
                    );
                } else {
                    let val = resolve_vgpr_f32(module, blk, reg, vgpr_val);
                    module.push_void_op(
                        blk,
                        IrOp::StoreStorageF32 {
                            binding,
                            index: elem_idx,
                            value: val,
                        },
                        StageTag::Shared,
                    );
                }
            }
        }
        return;
    }

    // Typed buffer load: use declared storage buffer if present, else vertex Input location
    // in Vertex shaders (matching vertex-fetch tbuffer_load_format_* lowering).
    match binding_kind {
        Some(BindingKind::StorageBufferF32 { .. } | BindingKind::StorageBufferU32 { .. }) => {
            let is_u32_buf = matches!(binding_kind, Some(BindingKind::StorageBufferU32 { .. }));
            let fmt_info = mtbuf_format_info(desc.format);

            // Helper closure to load a 32-bit word starting at `word_offset_bytes` relative
            // to this MTBUF instruction's byte offset.
            let load_word_at = |module: &mut ShaderModule,
                                word_offset_bytes: u32,
                                need_bytes: u32|
             -> ValueId {
                if is_dyn_unaligned_stride {
                    let raw_idx = raw_addr_opt.unwrap();
                    let stride_c = module.push_op(
                        blk,
                        IrType::U32,
                        IrOp::ConstU32(vs_vertex_stride_bytes),
                        StageTag::Vertex,
                    );
                    let vert_bytes = module.push_op(
                        blk,
                        IrType::U32,
                        IrOp::MulU32(raw_idx, stride_c),
                        StageTag::Vertex,
                    );
                    let total_off = offset_bytes.saturating_add(word_offset_bytes);
                    let byte_addr = if total_off == 0 {
                        vert_bytes
                    } else {
                        let off_c = module.push_op(
                            blk,
                            IrType::U32,
                            IrOp::ConstU32(total_off),
                            StageTag::Vertex,
                        );
                        module.push_op(
                            blk,
                            IrType::U32,
                            IrOp::AddU32(vert_bytes, off_c),
                            StageTag::Vertex,
                        )
                    };
                    return emit_load_unaligned_u32_at_byte_addr(
                        module, blk, binding, is_u32_buf, byte_addr,
                    );
                }

                let rel_dwords = (sub_byte_offset + word_offset_bytes) / 4;
                let rem_bytes = (sub_byte_offset + word_offset_bytes) % 4;
                let dword_idx = if rel_dwords == 0 {
                    base_idx
                } else {
                    let d_c = module.push_op(
                        blk,
                        IrType::U32,
                        IrOp::ConstU32(rel_dwords),
                        StageTag::Shared,
                    );
                    module.push_op(
                        blk,
                        IrType::U32,
                        IrOp::AddU32(base_idx, d_c),
                        StageTag::Shared,
                    )
                };
                let w0 = emit_load_storage_raw_u32(module, blk, binding, is_u32_buf, dword_idx);
                if rem_bytes == 0 {
                    w0
                } else {
                    let sh_c = module.push_op(
                        blk,
                        IrType::U32,
                        IrOp::ConstU32(rem_bytes * 8),
                        StageTag::Shared,
                    );
                    let lo =
                        module.push_op(blk, IrType::U32, IrOp::ShrU32(w0, sh_c), StageTag::Shared);
                    if rem_bytes + need_bytes <= 4 {
                        lo
                    } else {
                        let one_c =
                            module.push_op(blk, IrType::U32, IrOp::ConstU32(1), StageTag::Shared);
                        let next_idx = module.push_op(
                            blk,
                            IrType::U32,
                            IrOp::AddU32(dword_idx, one_c),
                            StageTag::Shared,
                        );
                        let w1 =
                            emit_load_storage_raw_u32(module, blk, binding, is_u32_buf, next_idx);
                        let inv_c = module.push_op(
                            blk,
                            IrType::U32,
                            IrOp::ConstU32((4 - rem_bytes) * 8),
                            StageTag::Shared,
                        );
                        let hi = module.push_op(
                            blk,
                            IrType::U32,
                            IrOp::ShlU32(w1, inv_c),
                            StageTag::Shared,
                        );
                        module.push_op(blk, IrType::U32, IrOp::OrU32(lo, hi), StageTag::Shared)
                    }
                }
            };

            match fmt_info {
                Some(MtbufFormatInfo {
                    byte_size,
                    packing: MtbufPacking::Bits8 { channels },
                    num_kind,
                }) => {
                    let word = load_word_at(module, 0, byte_size);
                    let is_int = matches!(num_kind, MtbufNumKind::Uint | MtbufNumKind::Sint);
                    for lane in 0..comp_count {
                        let (val, ty) = if lane < u32::from(channels) {
                            emit_extract_and_convert_field(module, blk, word, lane * 8, 8, num_kind)
                        } else {
                            emit_mtbuf_default_lane(module, blk, lane, is_int)
                        };
                        vgpr_val.insert(desc.vdata.saturating_add(lane as u8), (val, ty));
                    }
                }
                Some(MtbufFormatInfo {
                    byte_size,
                    packing: MtbufPacking::Bits16 { channels },
                    num_kind,
                }) => {
                    let w0 = load_word_at(module, 0, byte_size.min(4));
                    let w1 = if channels > 2 && comp_count > 2 {
                        Some(load_word_at(module, 4, 4))
                    } else {
                        None
                    };
                    let is_int = matches!(num_kind, MtbufNumKind::Uint | MtbufNumKind::Sint);
                    if num_kind == MtbufNumKind::Float {
                        let pair0 = module.push_op(
                            blk,
                            IrType::Vec2F32,
                            IrOp::UnpackHalf2x16(w0),
                            StageTag::Shared,
                        );
                        let pair1 = w1.map(|w| {
                            module.push_op(
                                blk,
                                IrType::Vec2F32,
                                IrOp::UnpackHalf2x16(w),
                                StageTag::Shared,
                            )
                        });
                        for lane in 0..comp_count {
                            let (val, ty) = if lane < u32::from(channels) {
                                let vec = if lane < 2 { pair0 } else { pair1.unwrap() };
                                let f = module.push_op(
                                    blk,
                                    IrType::F32,
                                    IrOp::ExtractVecF32 {
                                        vec,
                                        index: lane % 2,
                                    },
                                    StageTag::Shared,
                                );
                                (f, IrType::F32)
                            } else {
                                emit_mtbuf_default_lane(module, blk, lane, false)
                            };
                            vgpr_val.insert(desc.vdata.saturating_add(lane as u8), (val, ty));
                        }
                    } else {
                        for lane in 0..comp_count {
                            let (val, ty) = if lane < u32::from(channels) {
                                let word = if lane < 2 { w0 } else { w1.unwrap() };
                                emit_extract_and_convert_field(
                                    module,
                                    blk,
                                    word,
                                    (lane % 2) * 16,
                                    16,
                                    num_kind,
                                )
                            } else {
                                emit_mtbuf_default_lane(module, blk, lane, is_int)
                            };
                            vgpr_val.insert(desc.vdata.saturating_add(lane as u8), (val, ty));
                        }
                    }
                }
                Some(MtbufFormatInfo {
                    packing: MtbufPacking::Bits10_10_10_2,
                    num_kind,
                    ..
                }) => {
                    let word = load_word_at(module, 0, 4);
                    let specs = [(0u32, 10u32), (10, 10), (20, 10), (30, 2)];
                    for lane in 0..comp_count.min(4) {
                        let (boff, bw) = specs[lane as usize];
                        let (val, ty) =
                            emit_extract_and_convert_field(module, blk, word, boff, bw, num_kind);
                        vgpr_val.insert(desc.vdata.saturating_add(lane as u8), (val, ty));
                    }
                }
                Some(MtbufFormatInfo {
                    packing: MtbufPacking::Bits2_10_10_10,
                    num_kind,
                    ..
                }) => {
                    let word = load_word_at(module, 0, 4);
                    let specs = [(0u32, 10u32), (10, 10), (20, 10), (30, 2)];
                    for lane in 0..comp_count.min(4) {
                        let (boff, bw) = specs[lane as usize];
                        let (val, ty) =
                            emit_extract_and_convert_field(module, blk, word, boff, bw, num_kind);
                        vgpr_val.insert(desc.vdata.saturating_add(lane as u8), (val, ty));
                    }
                }
                Some(MtbufFormatInfo {
                    packing: packing @ (MtbufPacking::Bits11_11_10 | MtbufPacking::Bits10_11_11),
                    num_kind,
                    ..
                }) => {
                    let word = load_word_at(module, 0, 4);
                    let specs = if packing == MtbufPacking::Bits11_11_10 {
                        [(0u32, 11u32), (11, 11), (22, 10)]
                    } else {
                        [(0u32, 10u32), (10, 11), (21, 11)]
                    };
                    if num_kind == MtbufNumKind::Float {
                        // Unsigned minifloat (e5m6 for 11-bit, e5m5 for 10-bit) shifted into
                        // IEEE-754 f16 bit layout and unpacked with UnpackHalf2x16.
                        for lane in 0..comp_count {
                            let (val, ty) = if (lane as usize) < specs.len() {
                                let (boff, bw) = specs[lane as usize];
                                let sh = if boff == 0 {
                                    word
                                } else {
                                    let c = module.push_op(
                                        blk,
                                        IrType::U32,
                                        IrOp::ConstU32(boff),
                                        StageTag::Shared,
                                    );
                                    module.push_op(
                                        blk,
                                        IrType::U32,
                                        IrOp::ShrU32(word, c),
                                        StageTag::Shared,
                                    )
                                };
                                let mask = module.push_op(
                                    blk,
                                    IrType::U32,
                                    IrOp::ConstU32((1u32 << bw) - 1),
                                    StageTag::Shared,
                                );
                                let bits = module.push_op(
                                    blk,
                                    IrType::U32,
                                    IrOp::AndU32(sh, mask),
                                    StageTag::Shared,
                                );
                                let f16_shift = module.push_op(
                                    blk,
                                    IrType::U32,
                                    IrOp::ConstU32(15 - bw),
                                    StageTag::Shared,
                                );
                                let f16_word = module.push_op(
                                    blk,
                                    IrType::U32,
                                    IrOp::ShlU32(bits, f16_shift),
                                    StageTag::Shared,
                                );
                                let pair = module.push_op(
                                    blk,
                                    IrType::Vec2F32,
                                    IrOp::UnpackHalf2x16(f16_word),
                                    StageTag::Shared,
                                );
                                let f = module.push_op(
                                    blk,
                                    IrType::F32,
                                    IrOp::ExtractVecF32 {
                                        vec: pair,
                                        index: 0,
                                    },
                                    StageTag::Shared,
                                );
                                (f, IrType::F32)
                            } else {
                                emit_mtbuf_default_lane(module, blk, lane, false)
                            };
                            vgpr_val.insert(desc.vdata.saturating_add(lane as u8), (val, ty));
                        }
                    } else {
                        let is_int = matches!(num_kind, MtbufNumKind::Uint | MtbufNumKind::Sint);
                        for lane in 0..comp_count {
                            let (val, ty) = if (lane as usize) < specs.len() {
                                let (boff, bw) = specs[lane as usize];
                                emit_extract_and_convert_field(
                                    module, blk, word, boff, bw, num_kind,
                                )
                            } else {
                                emit_mtbuf_default_lane(module, blk, lane, is_int)
                            };
                            vgpr_val.insert(desc.vdata.saturating_add(lane as u8), (val, ty));
                        }
                    }
                }
                Some(MtbufFormatInfo {
                    packing: MtbufPacking::Bits32 { channels },
                    num_kind,
                    ..
                }) => {
                    let is_int = matches!(num_kind, MtbufNumKind::Uint | MtbufNumKind::Sint);
                    for lane in 0..comp_count {
                        let (val, ty) = if lane < u32::from(channels) {
                            let word = load_word_at(module, lane * 4, 4);
                            if is_int {
                                (word, IrType::U32)
                            } else {
                                let f = module.push_op(
                                    blk,
                                    IrType::F32,
                                    IrOp::BitcastU32ToF32(word),
                                    StageTag::Shared,
                                );
                                (f, IrType::F32)
                            }
                        } else {
                            emit_mtbuf_default_lane(module, blk, lane, is_int)
                        };
                        vgpr_val.insert(desc.vdata.saturating_add(lane as u8), (val, ty));
                    }
                }
                None => {
                    for lane in 0..comp_count {
                        let word = load_word_at(module, lane * 4, 4);
                        let (val, ty) = if is_u32_buf {
                            (word, IrType::U32)
                        } else {
                            let f = module.push_op(
                                blk,
                                IrType::F32,
                                IrOp::BitcastU32ToF32(word),
                                StageTag::Shared,
                            );
                            (f, IrType::F32)
                        };
                        vgpr_val.insert(desc.vdata.saturating_add(lane as u8), (val, ty));
                    }
                }
            }
        }
        _ if module.stage == ShaderStage::Vertex => {
            let loc = u32::from(desc.srsrc / 4);
            let loc_ty = *input_loc_types.entry(loc).or_insert(IrType::Vec4F32);
            let loaded = module.push_op(
                blk,
                loc_ty,
                IrOp::LoadInput { location: loc },
                StageTag::Vertex,
            );
            let max_lanes = match loc_ty {
                IrType::F32 => 1u32,
                IrType::Vec2F32 => 2,
                IrType::Vec3F32 => 3,
                IrType::Vec4F32 => 4,
                _ => 0,
            };
            for lane in 0..comp_count {
                let val = if max_lanes == 1 && lane == 0 {
                    loaded
                } else if lane < max_lanes {
                    module.push_op(
                        blk,
                        IrType::F32,
                        IrOp::ExtractVecF32 {
                            vec: loaded,
                            index: lane,
                        },
                        StageTag::Vertex,
                    )
                } else {
                    let default_f = if lane == 3 { 1.0 } else { 0.0 };
                    module.push_op(
                        blk,
                        IrType::F32,
                        IrOp::ConstF32(default_f),
                        StageTag::Vertex,
                    )
                };
                vgpr_val.insert(desc.vdata.saturating_add(lane as u8), (val, IrType::F32));
            }
        }
        _ => {
            for lane in 0..comp_count {
                let zero = module.push_op(blk, IrType::F32, IrOp::ConstF32(0.0), StageTag::Shared);
                vgpr_val.insert(desc.vdata.saturating_add(lane as u8), (zero, IrType::F32));
            }
        }
    }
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
            _ => module.push_op(entry, IrType::F32, IrOp::ConstF32(0.0), StageTag::Shared),
        },
        Rdna2Operand::Sgpr(s) => match sgpr_val.get(&s).copied() {
            Some((id, IrType::F32)) => id,
            Some((id, IrType::U32)) => module.push_op(
                entry,
                IrType::F32,
                IrOp::BitcastU32ToF32(id),
                StageTag::Shared,
            ),
            _ => module.push_op(entry, IrType::F32, IrOp::ConstF32(0.0), StageTag::Shared),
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

/// Lowers one `f32 -> f16` conversion with round-toward-zero to integer IR ops and returns the
/// 16 result bits in the low half of a `U32`. Done with integer math (instead of
/// `OpFConvert` + `FPRoundingMode RTZ`) so it needs no `Float16` / float-controls device
/// support and gives identical results on every vendor.
///
/// Cases (`exp` is the biased f32 exponent): `exp == 255` -> Inf / quiet NaN; `exp >= 143`
/// (finite, too large) -> largest finite half `0x7BFF` (round toward zero never reaches Inf);
/// `exp >= 113` -> normal half, mantissa truncated; otherwise a half denormal (or zero),
/// `(1.mant) >> (126 - exp)`, which is `0` for f32 zero / denormals.
// Spec: IEEE 754-2019 binary16 (5 exponent bits, bias 15, 10 mantissa bits); AMD RDNA2 ISA
// V_CVT_PKRTZ_F16_F32 (round toward zero, ignores the current rounding mode).
fn lower_f32_to_f16_rtz(module: &mut ShaderModule, entry: BlockId, x: ValueId) -> ValueId {
    let c = |m: &mut ShaderModule, v: u32| {
        m.push_op(entry, IrType::U32, IrOp::ConstU32(v), StageTag::Shared)
    };
    let u = |m: &mut ShaderModule, op: IrOp| m.push_op(entry, IrType::U32, op, StageTag::Shared);
    let b = |m: &mut ShaderModule, op: IrOp| m.push_op(entry, IrType::Bool, op, StageTag::Shared);

    let bits = u(module, IrOp::BitcastF32ToU32(x));
    let c16 = c(module, 16);
    let c_sign = c(module, 0x8000);
    let c_abs = c(module, 0x7FFF_FFFF);
    let c23 = c(module, 23);
    let c_mant = c(module, 0x7F_FFFF);
    let c13 = c(module, 13);

    let sign_shifted = u(module, IrOp::ShrU32(bits, c16));
    let sign = u(module, IrOp::AndU32(sign_shifted, c_sign));
    let abs = u(module, IrOp::AndU32(bits, c_abs));
    let exp = u(module, IrOp::ShrU32(abs, c23));
    let mant = u(module, IrOp::AndU32(abs, c_mant));

    // Normal range: ((exp - 112) << 10) | (mant >> 13).
    let c112 = c(module, 112);
    let c10 = c(module, 10);
    let e_half = u(module, IrOp::SubU32(exp, c112));
    let e_shift = u(module, IrOp::ShlU32(e_half, c10));
    let m_trunc = u(module, IrOp::ShrU32(mant, c13));
    let normal = u(module, IrOp::OrU32(e_shift, m_trunc));

    // Denormal range: (0x800000 | mant) >> (126 - exp), zero once the shift reaches 32.
    let c_implicit = c(module, 0x80_0000);
    let c126 = c(module, 126);
    let c32 = c(module, 32);
    let c0 = c(module, 0);
    let full_mant = u(module, IrOp::OrU32(mant, c_implicit));
    let shift = u(module, IrOp::SubU32(c126, exp));
    let shift_ok = b(module, IrOp::CmpLtU32(shift, c32));
    let safe_shift = u(
        module,
        IrOp::Select {
            cond: shift_ok,
            if_true: shift,
            if_false: c0,
        },
    );
    let shifted = u(module, IrOp::ShrU32(full_mant, safe_shift));
    let denormal = u(
        module,
        IrOp::Select {
            cond: shift_ok,
            if_true: shifted,
            if_false: c0,
        },
    );

    // Inf / NaN: Inf -> 0x7C00, NaN -> quiet NaN keeping the top mantissa bits.
    let c_inf = c(module, 0x7C00);
    let c_qnan = c(module, 0x7E00);
    let nan_payload = u(module, IrOp::OrU32(c_qnan, m_trunc));
    let mant_zero = b(module, IrOp::CmpEqU32(mant, c0));
    let special = u(
        module,
        IrOp::Select {
            cond: mant_zero,
            if_true: c_inf,
            if_false: nan_payload,
        },
    );

    let c113 = c(module, 113);
    let c143 = c(module, 143);
    let c255 = c(module, 255);
    let c_max = c(module, 0x7BFF);
    let ge_normal = b(module, IrOp::CmpGeU32(exp, c113));
    let ge_overflow = b(module, IrOp::CmpGeU32(exp, c143));
    let is_special = b(module, IrOp::CmpEqU32(exp, c255));
    let r1 = u(
        module,
        IrOp::Select {
            cond: ge_normal,
            if_true: normal,
            if_false: denormal,
        },
    );
    let r2 = u(
        module,
        IrOp::Select {
            cond: ge_overflow,
            if_true: c_max,
            if_false: r1,
        },
    );
    let r3 = u(
        module,
        IrOp::Select {
            cond: is_special,
            if_true: special,
            if_false: r2,
        },
    );
    u(module, IrOp::OrU32(r3, sign))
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
            _ => module.push_op(entry, IrType::U32, IrOp::ConstU32(0), StageTag::Shared),
        },
        Rdna2Operand::Sgpr(s) => match sgpr_val.get(&s).copied() {
            Some((id, IrType::U32)) => id,
            Some((id, IrType::F32)) => module.push_op(
                entry,
                IrType::U32,
                IrOp::BitcastF32ToU32(id),
                StageTag::Shared,
            ),
            _ => module.push_op(entry, IrType::U32, IrOp::ConstU32(0), StageTag::Shared),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdna2::{Rdna2Decoder, Rdna2Encoder};

    /// Lifts `mimg` after setting each `v[reg]` to the constant `reg as f32`, so every address
    /// operand reveals which register it was read from.
    fn lift_with_tagged_vgprs(regs: &[u8], mimg: &[u32]) -> Result<ShaderModule, AlError> {
        let mut enc = Rdna2Encoder::new();
        for &reg in regs {
            enc.v_mov_b32(reg, Rdna2Operand::Literal32(f32::from(reg).to_bits()));
        }
        let mut words = enc.finish();
        words.extend_from_slice(mimg);
        words.push(0xBF81_0000); // s_endpgm
        let insns = Rdna2Decoder::decode(&words)?;
        lift_rdna2_to_ir("mimg", ShaderStage::Compute, [1, 1, 1], Vec::new(), &insns)
    }

    fn op(module: &ShaderModule, id: ValueId) -> &IrOp {
        let ops = module.blocks.iter().flat_map(|b| &b.ops);
        &ops.into_iter().find(|i| i.result == Some(id)).unwrap().op
    }

    /// Registers behind a tagged scalar or vector operand.
    fn source_regs(module: &ShaderModule, id: ValueId) -> Vec<f32> {
        match op(module, id) {
            IrOp::ConstF32(f) => vec![*f],
            IrOp::MakeVec2F32(a, b) => [*a, *b]
                .iter()
                .flat_map(|v| source_regs(module, *v))
                .collect(),
            IrOp::MakeVec3F32(a, b, c) => [*a, *b, *c]
                .iter()
                .flat_map(|v| source_regs(module, *v))
                .collect(),
            other => panic!("unexpected address operand {other:?}"),
        }
    }

    // Raw words are assembled by hand from AMD's machine-readable RDNA2 ISA (MIMG_NSA1..3).
    // Spec: https://gpuopen.com/machine-readable-isa/

    #[test]
    fn bvh64_nsa_ray_operands_come_from_the_listed_vgprs() {
        let regs = [30, 12, 45, 3, 60, 7, 22, 51, 18, 33, 9, 41];
        let mimg = [
            0xF19C_0F07,
            0x0002_141E,
            u32::from_le_bytes([12, 45, 3, 60]),
            u32::from_le_bytes([7, 22, 51, 18]),
            u32::from_le_bytes([33, 9, 41, 0]),
        ];
        let module = lift_with_tagged_vgprs(&regs, &mimg).unwrap();
        let ray = module.blocks.iter().flat_map(|b| &b.ops).find_map(|i| {
            if let IrOp::Bvh64IntersectRay {
                tmax,
                origin,
                dir,
                inv_dir,
                ..
            } = i.op
            {
                return Some([tmax, origin, dir, inv_dir]);
            }
            None
        });
        let got = ray.unwrap().map(|v| source_regs(&module, v));
        assert_eq!(got[0], [45.0]);
        assert_eq!(got[1], [3.0, 60.0, 7.0]);
        assert_eq!(got[2], [22.0, 51.0, 18.0]);
        assert_eq!(got[3], [33.0, 9.0, 41.0]);
    }

    #[test]
    fn image_sample_nsa_coordinates_come_from_the_listed_vgprs() {
        // image_sample_l v20, [v30, v12, v45]: u, v, lod
        let nsa = u32::from_le_bytes([12, 45, 0, 0]);
        let module =
            lift_with_tagged_vgprs(&[30, 12, 45], &[0xF090_0F0A, 0x0002_141E, nsa]).unwrap();
        let sample = module.blocks.iter().flat_map(|b| &b.ops).find_map(|i| {
            if let IrOp::SampleTexture2d { uv, lod, .. } = i.op {
                return Some((uv, lod));
            }
            None
        });
        let (uv, lod) = sample.unwrap();
        assert_eq!(source_regs(&module, uv), [30.0, 12.0]);
        assert_eq!(
            source_regs(&module, lod.expect("image_sample_l provides explicit lod")),
            [45.0]
        );

        // image_sample_c v20, [v30, v12, v45]: depth reference, u, v
        let module =
            lift_with_tagged_vgprs(&[30, 12, 45], &[0xF0A0_0F0A, 0x0002_141E, nsa]).unwrap();
        let sample = module.blocks.iter().flat_map(|b| &b.ops).find_map(|i| {
            if let IrOp::SampleTexture2dDref { uv, dref, .. } = i.op {
                return Some((uv, dref));
            }
            None
        });
        let (uv, dref) = sample.unwrap();
        assert_eq!(source_regs(&module, dref), [30.0]);
        assert_eq!(source_regs(&module, uv), [12.0, 45.0]);
    }

    #[test]
    fn a16_packed_addresses_are_rejected_instead_of_read_as_f32() {
        for w0 in [0xF19C_0F01, 0xF080_0F08] {
            let lift = |w1| lift_with_tagged_vgprs(&[30], &[w0, w1]);
            assert!(lift(0x0002_141E).is_ok());
            let err = lift(0x4002_141E).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Unsupported);
        }
    }

    #[test]
    fn lifts_signed_and_unsigned_integer_comparisons_distinctly() {
        let mut enc = Rdna2Encoder::new();
        enc.s_cmp_lt_i32(Rdna2Operand::InlineInt(-1), Rdna2Operand::InlineInt(1));
        enc.s_cmp_le_i32(Rdna2Operand::InlineInt(-5), Rdna2Operand::InlineInt(-2));
        enc.s_cmp_gt_i32(Rdna2Operand::InlineInt(-2), Rdna2Operand::InlineInt(-5));
        enc.s_cmp_ge_i32(Rdna2Operand::InlineInt(-1), Rdna2Operand::InlineInt(-1));
        enc.s_cmp_eq_i32(Rdna2Operand::InlineInt(-1), Rdna2Operand::InlineInt(-1));
        enc.s_cmp_lg_i32(Rdna2Operand::InlineInt(-1), Rdna2Operand::InlineInt(1));
        enc.s_cmp_lt_u32(Rdna2Operand::InlineInt(1), Rdna2Operand::InlineInt(2));
        enc.v_mov_b32(1, Rdna2Operand::InlineInt(1));
        enc.v_cmp_lt_i32(Rdna2Operand::InlineInt(-1), 1);
        enc.v_cmp_le_i32(Rdna2Operand::InlineInt(-5), 1);
        enc.v_cmp_gt_i32(Rdna2Operand::InlineInt(-2), 1);
        enc.v_cmp_ge_i32(Rdna2Operand::InlineInt(-1), 1);
        enc.v_cmp_eq_i32(Rdna2Operand::InlineInt(-1), 1);
        enc.v_cmp_lg_i32(Rdna2Operand::InlineInt(-1), 1);
        enc.v_cmp_lt_u32(Rdna2Operand::InlineInt(1), 1);
        enc.v_cmp_eq_u32(Rdna2Operand::InlineInt(1), 1);
        enc.s_endpgm();

        let words = enc.finish();
        let insns = Rdna2Decoder::decode(&words).unwrap();
        let module = lift_rdna2_to_ir(
            "cmp_i32",
            ShaderStage::Compute,
            [1, 1, 1],
            Vec::new(),
            &insns,
        )
        .unwrap();

        let cmps: Vec<&IrOp> = module
            .blocks
            .iter()
            .flat_map(|b| &b.ops)
            .map(|inst| &inst.op)
            .filter(|op| {
                matches!(
                    op,
                    IrOp::CmpLtI32(..)
                        | IrOp::CmpLeI32(..)
                        | IrOp::CmpGtI32(..)
                        | IrOp::CmpGeI32(..)
                        | IrOp::CmpLtU32(..)
                        | IrOp::CmpLeU32(..)
                        | IrOp::CmpGtU32(..)
                        | IrOp::CmpGeU32(..)
                        | IrOp::CmpEqU32(..)
                        | IrOp::CmpNeU32(..)
                )
            })
            .collect();

        assert_eq!(cmps.len(), 15);
        assert!(matches!(cmps[0], IrOp::CmpLtI32(..)));
        assert!(matches!(cmps[1], IrOp::CmpLeI32(..)));
        assert!(matches!(cmps[2], IrOp::CmpGtI32(..)));
        assert!(matches!(cmps[3], IrOp::CmpGeI32(..)));
        assert!(matches!(cmps[4], IrOp::CmpEqU32(..)));
        assert!(matches!(cmps[5], IrOp::CmpNeU32(..)));
        assert!(matches!(cmps[6], IrOp::CmpLtU32(..)));
        assert!(matches!(cmps[7], IrOp::CmpLtI32(..)));
        assert!(matches!(cmps[8], IrOp::CmpLeI32(..)));
        assert!(matches!(cmps[9], IrOp::CmpGtI32(..)));
        assert!(matches!(cmps[10], IrOp::CmpGeI32(..)));
        assert!(matches!(cmps[11], IrOp::CmpEqU32(..)));
        assert!(matches!(cmps[12], IrOp::CmpNeU32(..)));
        assert!(matches!(cmps[13], IrOp::CmpLtU32(..)));
        assert!(matches!(cmps[14], IrOp::CmpEqU32(..)));
    }

    #[test]
    fn lifts_image_sample_lod_by_stage_and_opcode() {
        let bindings_2d = vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::SampledImage2d,
                name: "tex".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 1,
                kind: BindingKind::Sampler,
                name: "samp".to_owned(),
            },
        ];
        let bindings_array = vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::SampledImage2dArray,
                name: "tex_arr".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 1,
                kind: BindingKind::Sampler,
                name: "samp".to_owned(),
            },
        ];

        // 1. Fragment IMAGE_SAMPLE (0x20) -> lod: None (regular & bindless)
        let mut enc = Rdna2Encoder::new();
        enc.v_mov_b32(0, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
        enc.v_mov_b32(1, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
        enc.image_sample(12, 0, 0, 4, 0xF);
        enc.s_endpgm();
        let implicit_words = enc.finish();
        let implicit_insns = Rdna2Decoder::decode(&implicit_words).unwrap();

        let frag_implicit = lift_rdna2_to_ir(
            "frag_implicit",
            ShaderStage::Fragment,
            [1, 1, 1],
            bindings_2d.clone(),
            &implicit_insns,
        )
        .unwrap();
        assert!(frag_implicit.blocks[0]
            .ops
            .iter()
            .any(|i| matches!(i.op, IrOp::SampleTexture2d { lod: None, .. })));

        let frag_array_implicit = lift_rdna2_to_ir(
            "frag_arr_implicit",
            ShaderStage::Fragment,
            [1, 1, 1],
            bindings_array,
            &implicit_insns,
        )
        .unwrap();
        assert!(frag_array_implicit.blocks[0]
            .ops
            .iter()
            .any(|i| matches!(i.op, IrOp::SampleTexture2dArray { lod: None, .. })));

        // 2. Compute IMAGE_SAMPLE (0x20) -> lod: Some(ConstF32(0.0))
        let comp_implicit = lift_rdna2_to_ir(
            "comp_implicit",
            ShaderStage::Compute,
            [64, 1, 1],
            bindings_2d.clone(),
            &implicit_insns,
        )
        .unwrap();
        let comp_lod = comp_implicit.blocks[0]
            .ops
            .iter()
            .find_map(|i| match i.op {
                IrOp::SampleTexture2d { lod, .. } => lod,
                _ => None,
            })
            .expect("compute IMAGE_SAMPLE must materialize explicit lod 0.0");
        assert!(matches!(op(&comp_implicit, comp_lod), IrOp::ConstF32(v) if *v == 0.0));

        // 3. Fragment IMAGE_SAMPLE_LZ (0x27) -> lod: Some(ConstF32(0.0))
        let mut enc_lz = Rdna2Encoder::new();
        enc_lz.v_mov_b32(0, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
        enc_lz.v_mov_b32(1, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
        enc_lz.image_sample_lz(12, 0, 0, 4, 0xF);
        enc_lz.s_endpgm();
        let lz_words = enc_lz.finish();
        let lz_insns = Rdna2Decoder::decode(&lz_words).unwrap();
        let frag_lz = lift_rdna2_to_ir(
            "frag_lz",
            ShaderStage::Fragment,
            [1, 1, 1],
            bindings_2d.clone(),
            &lz_insns,
        )
        .unwrap();
        let lz_lod = frag_lz.blocks[0]
            .ops
            .iter()
            .find_map(|i| match i.op {
                IrOp::SampleTexture2d { lod, .. } => lod,
                _ => None,
            })
            .expect("fragment IMAGE_SAMPLE_LZ must keep explicit lod 0.0");
        assert!(matches!(op(&frag_lz, lz_lod), IrOp::ConstF32(v) if *v == 0.0));

        // 4. Fragment IMAGE_SAMPLE_L (0x24) -> lod: Some(explicit vgpr)
        let mut enc_l = Rdna2Encoder::new();
        enc_l.v_mov_b32(0, Rdna2Operand::InlineFloatBits(0.25f32.to_bits()));
        enc_l.v_mov_b32(1, Rdna2Operand::InlineFloatBits(0.25f32.to_bits()));
        enc_l.v_mov_b32(2, Rdna2Operand::InlineFloatBits(2.0f32.to_bits()));
        enc_l.image_sample_l(12, 0, 0, 4, 0xF);
        enc_l.s_endpgm();
        let l_words = enc_l.finish();
        let l_insns = Rdna2Decoder::decode(&l_words).unwrap();
        let frag_l = lift_rdna2_to_ir(
            "frag_l",
            ShaderStage::Fragment,
            [1, 1, 1],
            bindings_2d,
            &l_insns,
        )
        .unwrap();
        let explicit_lod = frag_l.blocks[0]
            .ops
            .iter()
            .find_map(|i| match i.op {
                IrOp::SampleTexture2d { lod, .. } => lod,
                _ => None,
            })
            .expect("fragment IMAGE_SAMPLE_L must keep explicit lod");
        assert!(matches!(op(&frag_l, explicit_lod), IrOp::ConstF32(v) if *v == 2.0));
    }

    fn lift_words(name: &str, words: &[u32]) -> Result<ShaderModule, AlError> {
        let insns = Rdna2Decoder::decode(words)?;
        lift_rdna2_to_ir(name, ShaderStage::Compute, [1, 1, 1], Vec::new(), &insns)
    }

    #[test]
    fn dpp_butterfly_reduction_chain_lowers_to_wave64_fadd_reduce() {
        // In-place 6-step butterfly reduction on v2.
        let mut enc = Rdna2Encoder::new();
        enc.v_mov_b32(2, Rdna2Operand::Literal32(3.5f32.to_bits()));
        for dpp_ctrl in [0x111u16, 0x112, 0x114, 0x118, 0x142, 0x143] {
            enc.v_add_f32_dpp(2, 2, 2, dpp_ctrl, 0xF, 0xF, true);
        }
        enc.s_endpgm();
        let module = lift_words("dpp_reduce_inplace", &enc.finish())
            .expect("canonical in-place DPP butterfly chain lowers cleanly");
        let reduces: Vec<ValueId> = module
            .blocks
            .iter()
            .flat_map(|b| &b.ops)
            .filter_map(|inst| match inst.op {
                IrOp::Wave64FAddReduce { val } => Some(val),
                _ => None,
            })
            .collect();
        assert_eq!(reduces.len(), 1);
        assert!(matches!(op(&module, reduces[0]), IrOp::ConstF32(v) if *v == 3.5));

        // Separate source-to-dest initial step: v1 -> v2, then v2 accumulates remaining 5 steps.
        let mut enc = Rdna2Encoder::new();
        enc.v_mov_b32(1, Rdna2Operand::Literal32(7.0f32.to_bits()));
        enc.v_add_f32_dpp(2, 1, 1, 0x111, 0xF, 0xF, true);
        for dpp_ctrl in [0x112u16, 0x114, 0x118, 0x142, 0x143] {
            enc.v_add_f32_dpp(2, 2, 2, dpp_ctrl, 0xF, 0xF, true);
        }
        enc.s_endpgm();
        let module = lift_words("dpp_reduce_src_to_dst", &enc.finish())
            .expect("source-to-dest DPP butterfly chain lowers cleanly");
        let reduces: Vec<ValueId> = module
            .blocks
            .iter()
            .flat_map(|b| &b.ops)
            .filter_map(|inst| match inst.op {
                IrOp::Wave64FAddReduce { val } => Some(val),
                _ => None,
            })
            .collect();
        assert_eq!(reduces.len(), 1);
        assert!(matches!(op(&module, reduces[0]), IrOp::ConstF32(v) if *v == 7.0));
    }

    #[test]
    fn standalone_dpp_vadd_returns_unsupported() {
        for dpp_ctrl in [0x101u16, 0x111, 0x142] {
            let mut enc = Rdna2Encoder::new();
            enc.v_mov_b32(2, Rdna2Operand::Literal32(1.0f32.to_bits()));
            enc.v_add_f32_dpp(2, 2, 2, dpp_ctrl, 0xF, 0xF, true);
            enc.s_endpgm();
            let err = lift_words("standalone_dpp", &enc.finish())
                .expect_err("standalone DPP v_add_f32 must not lower to Wave64FAddReduce");
            assert_eq!(err.kind(), ErrorKind::Unsupported);
        }
    }

    #[test]
    fn non_reduction_dpp_sequences_return_unsupported() {
        let canonical = [0x111u16, 0x112, 0x114, 0x118, 0x142, 0x143];

        // 1. Partial chain (first 4 steps only).
        let mut enc = Rdna2Encoder::new();
        enc.v_mov_b32(2, Rdna2Operand::Literal32(1.0f32.to_bits()));
        for dpp_ctrl in [0x111u16, 0x112, 0x114, 0x118] {
            enc.v_add_f32_dpp(2, 2, 2, dpp_ctrl, 0xF, 0xF, true);
        }
        enc.s_endpgm();
        assert_eq!(
            lift_words("partial_dpp", &enc.finish()).unwrap_err().kind(),
            ErrorKind::Unsupported
        );

        // 2. Wrong control sequence (6 steps all 0x111).
        let mut enc = Rdna2Encoder::new();
        enc.v_mov_b32(2, Rdna2Operand::Literal32(1.0f32.to_bits()));
        for _ in 0..6 {
            enc.v_add_f32_dpp(2, 2, 2, 0x111, 0xF, 0xF, true);
        }
        enc.s_endpgm();
        assert_eq!(
            lift_words("wrong_ctrl_seq", &enc.finish())
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );

        // 3. Mismatched vsrc0 != vsrc1 on step 0.
        let mut enc = Rdna2Encoder::new();
        enc.v_mov_b32(2, Rdna2Operand::Literal32(1.0f32.to_bits()));
        enc.v_add_f32_dpp(2, 2, 3, 0x111, 0xF, 0xF, true);
        for &dpp_ctrl in &canonical[1..] {
            enc.v_add_f32_dpp(2, 2, 2, dpp_ctrl, 0xF, 0xF, true);
        }
        enc.s_endpgm();
        assert_eq!(
            lift_words("mismatched_vsrc1_step0", &enc.finish())
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );

        // 4. Mismatched accumulator on step 1 (vsrc0 = 3 instead of 2).
        let mut enc = Rdna2Encoder::new();
        enc.v_mov_b32(2, Rdna2Operand::Literal32(1.0f32.to_bits()));
        enc.v_add_f32_dpp(2, 2, 2, canonical[0], 0xF, 0xF, true);
        enc.v_add_f32_dpp(2, 3, 2, canonical[1], 0xF, 0xF, true);
        for &dpp_ctrl in &canonical[2..] {
            enc.v_add_f32_dpp(2, 2, 2, dpp_ctrl, 0xF, 0xF, true);
        }
        enc.s_endpgm();
        assert_eq!(
            lift_words("mismatched_acc_step1", &enc.finish())
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );

        // 5. Partial row_mask (0x5).
        let mut enc = Rdna2Encoder::new();
        enc.v_mov_b32(2, Rdna2Operand::Literal32(1.0f32.to_bits()));
        for (i, &dpp_ctrl) in canonical.iter().enumerate() {
            let row_mask = if i == 2 { 0x5 } else { 0xF };
            enc.v_add_f32_dpp(2, 2, 2, dpp_ctrl, row_mask, 0xF, true);
        }
        enc.s_endpgm();
        assert_eq!(
            lift_words("partial_row_mask", &enc.finish())
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );

        // 6. Partial bank_mask (0x3).
        let mut enc = Rdna2Encoder::new();
        enc.v_mov_b32(2, Rdna2Operand::Literal32(1.0f32.to_bits()));
        for (i, &dpp_ctrl) in canonical.iter().enumerate() {
            let bank_mask = if i == 3 { 0x3 } else { 0xF };
            enc.v_add_f32_dpp(2, 2, 2, dpp_ctrl, 0xF, bank_mask, true);
        }
        enc.s_endpgm();
        assert_eq!(
            lift_words("partial_bank_mask", &enc.finish())
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );

        // 7. bound_ctrl == false.
        let mut enc = Rdna2Encoder::new();
        enc.v_mov_b32(2, Rdna2Operand::Literal32(1.0f32.to_bits()));
        for (i, &dpp_ctrl) in canonical.iter().enumerate() {
            let bound_ctrl = i != 4;
            enc.v_add_f32_dpp(2, 2, 2, dpp_ctrl, 0xF, 0xF, bound_ctrl);
        }
        enc.s_endpgm();
        assert_eq!(
            lift_words("bound_ctrl_false", &enc.finish())
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );

        // 8. Non-VAddF32 DPP instruction (VOP2 v_mul_f32 op_raw = 8, SRC0 = 250).
        let mul_w0 = (8u32 << 25) | (2u32 << 17) | (2u32 << 9) | 250u32;
        let mul_dpp_word = 2u32 | (0x111u32 << 8) | (1u32 << 19) | (0xFu32 << 24) | (0xFu32 << 28);
        let words = [mul_w0, mul_dpp_word, 0xBF81_0000];
        assert_eq!(
            lift_words("non_vadd_dpp", &words).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
    }

    #[test]
    fn mubuf_offen_byte_offset_shifts_to_dword_indices() {
        let mut enc = Rdna2Encoder::new();
        // Byte offsets 0, 16, 32, 48 for 4 vec4 rows of a 4x4 matrix.
        enc.v_mov_b32(8, Rdna2Operand::InlineInt(0));
        enc.v_mov_b32(9, Rdna2Operand::InlineInt(16));
        enc.v_mov_b32(10, Rdna2Operand::InlineInt(32));
        enc.v_mov_b32(2, Rdna2Operand::InlineInt(48));
        // 4 MUBUF BUFFER_LOAD_DWORDX4 loads with idxen=false, offen=true from s[4:7].
        enc.mubuf(0x0E, 12, 8, 4, 0x80, 0, true, false);
        enc.mubuf(0x0E, 16, 9, 4, 0x80, 0, true, false);
        enc.mubuf(0x0E, 20, 10, 4, 0x80, 0, true, false);
        enc.mubuf(0x0E, 24, 2, 4, 0x80, 0, true, false);
        // Export row 3 (v24..v27) as gl_Position (target=12).
        enc.exp(12, 0xF, false, true, [24, 25, 26, 27]);
        enc.s_endpgm();

        let words = enc.finish();
        let insns = Rdna2Decoder::decode(&words).expect("decode MUBUF offen VS");
        // Byte-offset loads must not inflate vertex-fetch stride inference.
        assert_eq!(infer_vs_vertex_fetch_stride_bytes(&insns), 4);

        let bindings = vec![
            BindingDesc {
                set: 0,
                binding: 0,
                kind: BindingKind::StorageBufferF32 { readonly: true },
                name: "vb0".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 1,
                kind: BindingKind::StorageBufferF32 { readonly: true },
                name: "cbv_ssbo".to_owned(),
            },
        ];
        let mut ir = lift_rdna2_to_ir(
            "mubuf_offen_vs",
            ShaderStage::Vertex,
            [1, 1, 1],
            bindings,
            &insns,
        )
        .expect("lift MUBUF offen VS");

        let shr_count = ir
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter())
            .filter(|op| matches!(op.op, IrOp::ShrU32(_, _)))
            .count();
        assert_eq!(
            shr_count, 4,
            "all 4 offen=1, idxen=0 MUBUF loads must shift byte offsets >> 2 to dword indices"
        );

        let load_count = ir
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter())
            .filter(|op| matches!(op.op, IrOp::LoadStorageF32 { binding: 1, .. }))
            .count();
        assert_eq!(
            load_count, 16,
            "4x DWORDX4 loads must emit 16 scalar LoadStorageF32 ops on binding 1"
        );

        crate::passes::structurize_cfg(&mut ir).expect("structurize MUBUF offen VS");
        let spirv = crate::spirv::emit_spirv(&ir).expect("emit SPIR-V");
        crate::spirv::validate_spirv(&spirv.words).expect("SPIR-V validates");
    }

    #[test]
    fn s_buffer_load_dwordx16_vs_exp_param_to_ps_vintrp_and_compr_mrt0() {
        // 1. VS: S_BUFFER_LOAD_DWORDX16 from StorageBufferF32 (64B CBV) -> s16..s31,
        // compute gl_Position (target=12) and export param0 (target=32).
        let mut vs_enc = Rdna2Encoder::new();
        vs_enc.s_buffer_load_dwordx16(16, 0, 0);
        // v4 = s16, v5 = s21, v6 = s26, v7 = s31 (diagonal of 4x4 matrix from s16..s31)
        vs_enc.v_mov_b32(4, Rdna2Operand::Sgpr(16));
        vs_enc.v_mov_b32(5, Rdna2Operand::Sgpr(21));
        vs_enc.v_mov_b32(6, Rdna2Operand::Sgpr(26));
        vs_enc.v_mov_b32(7, Rdna2Operand::Sgpr(31));
        // v8..v11 = row 1 color (s20..s23)
        vs_enc.v_mov_b32(8, Rdna2Operand::Sgpr(20));
        vs_enc.v_mov_b32(9, Rdna2Operand::Sgpr(21));
        vs_enc.v_mov_b32(10, Rdna2Operand::Sgpr(22));
        vs_enc.v_mov_b32(11, Rdna2Operand::Sgpr(23));
        vs_enc.exp(12, 0xF, false, false, [4, 5, 6, 7]);
        vs_enc.exp(32, 0xF, false, true, [8, 9, 10, 11]);
        vs_enc.s_endpgm();

        let vs_insns = Rdna2Decoder::decode(&vs_enc.finish()).expect("decode VS");
        let vs_bindings = vec![BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "cbv_64b".to_owned(),
        }];
        let mut vs_ir = lift_rdna2_to_ir(
            "sbuf_x16_vs",
            ShaderStage::Vertex,
            [1, 1, 1],
            vs_bindings,
            &vs_insns,
        )
        .expect("lift VS");

        let vec4_loads: Vec<u32> = vs_ir
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter())
            .filter_map(|op| match op.op {
                IrOp::UniformLoadVec4 {
                    binding: 0,
                    vec4_index,
                } => Some(vec4_index),
                _ => None,
            })
            .collect();
        assert_eq!(
            vec4_loads,
            vec![0, 1, 2, 3],
            "S_BUFFER_LOAD_DWORDX16 must emit 4 consecutive UniformLoadVec4 ops"
        );
        assert!(
            vs_ir
                .blocks
                .iter()
                .flat_map(|b| b.ops.iter())
                .any(|op| matches!(op.op, IrOp::StoreBuiltInPosition(_))),
            "VS must emit StoreBuiltInPosition for EXP pos0 (target=12)"
        );
        assert!(
            vs_ir
                .blocks
                .iter()
                .flat_map(|b| b.ops.iter())
                .any(|op| matches!(op.op, IrOp::StoreOutput { location: 0, .. })),
            "VS must map EXP param0 (target=32) to output Location 0"
        );
        crate::passes::structurize_cfg(&mut vs_ir).expect("structurize VS");
        let vs_spv = crate::spirv::emit_spirv(&vs_ir).expect("emit VS SPIR-V");
        crate::spirv::validate_spirv(&vs_spv.words).expect("VS SPIR-V validates");

        // 2. PS: VINTRP attr=0 channels 0..3 -> pack f16x2 via v_cvt_pkrtz_f16_f32 ->
        // EXP mrt0 with compr=true.
        let mut ps_enc = Rdna2Encoder::new();
        for ch in 0..4u8 {
            ps_enc.v_interp_p2_f32(ch, 0, 0, ch);
        }
        // VOP2 v_cvt_pkrtz_f16_f32 (op 0x2F): pack (v0, v1) -> v4 and (v2, v3) -> v5.
        let pk_rg = (0x2Fu32 << 25) | (4u32 << 17) | (1u32 << 9) | 256u32;
        let pk_ba = (0x2Fu32 << 25) | (5u32 << 17) | (3u32 << 9) | (256u32 + 2);
        let mut ps_words = ps_enc.finish();
        ps_words.push(pk_rg);
        ps_words.push(pk_ba);
        let mut tail = Rdna2Encoder::new();
        tail.exp(0, 0xF, true, true, [4, 5, 0, 0]);
        tail.s_endpgm();
        ps_words.extend_from_slice(&tail.finish());

        let ps_insns = Rdna2Decoder::decode(&ps_words).expect("decode PS");
        let mut ps_ir = lift_rdna2_to_ir(
            "vintrp_compr_ps",
            ShaderStage::Fragment,
            [1, 1, 1],
            vec![],
            &ps_insns,
        )
        .expect("lift PS");
        let unpack_count = ps_ir
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter())
            .filter(|op| matches!(op.op, IrOp::UnpackHalf2x16(_)))
            .count();
        assert_eq!(
            unpack_count, 2,
            "compressed EXP mrt0 (compr=true) must unpack vsrcs[0] (R,G) and vsrcs[1] (B,A)"
        );
        assert!(
            ps_ir
                .blocks
                .iter()
                .flat_map(|b| b.ops.iter())
                .any(|op| matches!(op.op, IrOp::LoadInput { location: 0 })),
            "PS VINTRP attr=0 must read Location 0 matching VS EXP param0"
        );
        assert!(
            ps_ir
                .blocks
                .iter()
                .flat_map(|b| b.ops.iter())
                .any(|op| matches!(op.op, IrOp::StoreOutput { location: 0, .. })),
            "PS EXP mrt0 must write output Location 0"
        );
        crate::passes::structurize_cfg(&mut ps_ir).expect("structurize PS");
        let ps_spv = crate::spirv::emit_spirv(&ps_ir).expect("emit PS SPIR-V");
        crate::spirv::validate_spirv(&ps_spv.words).expect("PS SPIR-V validates");
    }

    #[test]
    fn ps_smem_dt_cbv_resolves_declared_binding_without_auto_placeholders() {
        let mut enc = Rdna2Encoder::new();
        // S_LOAD_DWORDX4 s12, s[8:9], 0x0 -> load CBV descriptor at desc_idx=0 from s8
        enc.s_load_dwordx4(12, 8, 0x0);
        // S_BUFFER_LOAD_DWORDX4 s8, s[12:15], 0x20 -> read vec4 at byte offset 0x20
        enc.s_buffer_load_dwordx4(8, 12, 0x20);
        enc.v_mov_b32(0, Rdna2Operand::Sgpr(8));
        enc.v_mov_b32(1, Rdna2Operand::Sgpr(9));
        enc.v_mov_b32(2, Rdna2Operand::Sgpr(10));
        enc.v_mov_b32(3, Rdna2Operand::Sgpr(11));
        enc.exp(0, 0xF, true, false, [0, 1, 2, 3]);
        enc.s_endpgm();
        let words = enc.finish();
        let insns = Rdna2Decoder::decode(&words).expect("decode PS");

        let initial_bindings = vec![
            BindingDesc {
                set: 0,
                binding: 27,
                kind: BindingKind::UniformBuffer { vec4_count: 16 },
                name: "alr2_s1_r27_b27".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 2,
                kind: BindingKind::UniformBuffer { vec4_count: 16 },
                name: "alr2_auto_b2".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 3,
                kind: BindingKind::UniformBuffer { vec4_count: 16 },
                name: "alr2_auto_b3".to_owned(),
            },
        ];

        let mut ir = lift_rdna2_to_ir(
            "ps_smem_dt_cbv",
            ShaderStage::Fragment,
            [1, 1, 1],
            initial_bindings,
            &insns,
        )
        .expect("lift PS");

        let uniform_bindings: Vec<u32> =
            ir.blocks
                .iter()
                .flat_map(|b| b.ops.iter())
                .filter_map(|inst| match inst.op {
                    IrOp::UniformLoadScalar { binding, .. }
                    | IrOp::UniformLoadVec4 { binding, .. } => Some(binding),
                    _ => None,
                })
                .collect();
        assert!(
            !uniform_bindings.is_empty() && uniform_bindings.iter().all(|&b| b == 27),
            "S_BUFFER_LOAD_DWORDX4 via s12 must resolve to declared binding 27, got {uniform_bindings:?}"
        );
        assert!(
            ir.bindings
                .iter()
                .all(|b| !b.name.starts_with("alr2_auto_b")),
            "unused alr2_auto_b* bindings must be pruned, got {:?}",
            ir.bindings
        );
        assert_eq!(ir.bindings.len(), 1);
        assert_eq!(ir.bindings[0].binding, 27);

        crate::passes::structurize_cfg(&mut ir).expect("structurize");
        let spv = crate::spirv::emit_spirv(&ir).expect("emit SPIR-V");
        crate::spirv::validate_spirv(&spv.words).expect("SPIR-V validates");
    }

    #[test]
    fn ps_smem_dt_image_sample_resolves_dt_fallback_without_auto_placeholders() {
        let mut enc = Rdna2Encoder::new();
        // S_LOAD_DWORDX8 s16, s[8:9], 0x20 -> load image descriptor at desc_idx=1 from s8
        enc.s_load_dwordx8(16, 8, 0x20);
        // IMAGE_SAMPLE v[0:3], v[0:1], s[16:23], s[24:27]
        enc.image_sample(0, 0, 16, 24, 0xF);
        enc.exp(0, 0xF, true, false, [0, 1, 2, 3]);
        enc.s_endpgm();
        let words = enc.finish();
        let insns = Rdna2Decoder::decode(&words).expect("decode PS");

        let initial_bindings = vec![
            BindingDesc {
                set: 0,
                binding: 27,
                kind: BindingKind::UniformBuffer { vec4_count: 16 },
                name: "alr2_s1_r27_b27".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 6,
                kind: BindingKind::Sampler,
                name: "alr2_s0_r6_b6".to_owned(),
            },
            BindingDesc {
                set: 0,
                binding: 4,
                kind: BindingKind::SampledImage2d,
                name: "alr2_auto_b4".to_owned(),
            },
        ];

        let mut ir = lift_rdna2_to_ir(
            "ps_smem_dt_img",
            ShaderStage::Fragment,
            [1, 1, 1],
            initial_bindings,
            &insns,
        )
        .expect("lift PS");

        let sample_pairs: Vec<(u32, u32)> = ir
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter())
            .filter_map(|inst| match inst.op {
                IrOp::SampleTexture2d {
                    image_binding,
                    sampler_binding,
                    ..
                } => Some((image_binding, sampler_binding)),
                _ => None,
            })
            .collect();
        assert_eq!(
            sample_pairs,
            vec![(28, 6)],
            "IMAGE_SAMPLE must bind alr2_dt_s8_i1_b28 (28) and declared Sampler (6)"
        );
        assert!(
            ir.bindings
                .iter()
                .all(|b| !b.name.starts_with("alr2_auto_b")),
            "unused alr2_auto_b4 must be pruned, got {:?}",
            ir.bindings
        );
        assert!(
            ir.bindings
                .iter()
                .any(|b| b.binding == 28 && b.name == "alr2_dt_s8_i1_b28"),
            "expected alr2_dt_s8_i1_b28 binding, got {:?}",
            ir.bindings
        );

        crate::passes::structurize_cfg(&mut ir).expect("structurize");
        let spv = crate::spirv::emit_spirv(&ir).expect("emit SPIR-V");
        crate::spirv::validate_spirv(&spv.words).expect("SPIR-V validates");
    }

    #[test]
    fn rdna2_v_cos_and_v_sin_vop1_and_vop3_lift_with_tau_scale_and_validate() {
        let mut enc = Rdna2Encoder::new();
        // VOP1 V_COS_F32 (0x36) and VOP3 V_COS_F32 (0x1B6), plus VOP1/VOP3 V_SIN_F32 (0x35 / 0x1B5)
        enc.v_mov_b32(0, Rdna2Operand::InlineFloatBits(0.25f32.to_bits()));
        enc.v_cos_f32(1, Rdna2Operand::Vgpr(0));
        enc.v_cos_f32_e64(2, Rdna2Operand::Vgpr(0));
        enc.v_sin_f32(3, Rdna2Operand::Vgpr(0));
        enc.v_sin_f32_e64(4, Rdna2Operand::Vgpr(0));
        enc.v_add_f32(1, Rdna2Operand::Vgpr(1), 2);
        enc.v_add_f32(3, Rdna2Operand::Vgpr(3), 4);
        enc.v_add_f32(0, Rdna2Operand::Vgpr(1), 3);
        enc.buffer_store_dword(0, 0, 0, 0);
        enc.s_endpgm();

        let words = enc.finish();
        let insns = Rdna2Decoder::decode(&words).expect("decode RDNA2 trig shader");
        let ops: Vec<VectorAluOp> = insns
            .iter()
            .filter_map(|i| match i.kind {
                Rdna2InsnKind::VectorAlu { op, .. } => Some(op),
                _ => None,
            })
            .collect();
        assert_eq!(
            ops.iter().filter(|&&o| o == VectorAluOp::VCosF32).count(),
            2,
            "expected VOP1 + VOP3 V_COS_F32 decoded, got {ops:?}"
        );
        assert_eq!(
            ops.iter().filter(|&&o| o == VectorAluOp::VSinF32).count(),
            2,
            "expected VOP1 + VOP3 V_SIN_F32 decoded, got {ops:?}"
        );

        let bindings = vec![BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        }];
        let mut ir = lift_rdna2_to_ir(
            "cs_trig",
            ShaderStage::Compute,
            [64, 1, 1],
            bindings,
            &insns,
        )
        .expect("lift RDNA2 trig shader");

        let ir_ops: Vec<&IrOp> = ir
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter().map(|i| &i.op))
            .collect();
        assert_eq!(
            ir_ops
                .iter()
                .filter(|o| matches!(o, IrOp::CosF32(_)))
                .count(),
            2
        );
        assert_eq!(
            ir_ops
                .iter()
                .filter(|o| matches!(o, IrOp::SinF32(_)))
                .count(),
            2
        );
        assert!(
            ir_ops.iter().any(
                |o| matches!(o, IrOp::ConstF32(v) if (*v - std::f32::consts::TAU).abs() < 1e-6)
            ),
            "expected TAU (2*pi) turns-to-radians scale constant"
        );

        crate::passes::structurize_cfg(&mut ir).expect("structurize");
        let spv = crate::spirv::emit_spirv(&ir).expect("emit SPIR-V");
        crate::spirv::validate_spirv(&spv.words).expect("SPIR-V validates");
    }

    #[test]
    fn rdna2_v_dot2c_readfirstlane_and_and_or_lift_and_validate() {
        let mut enc = Rdna2Encoder::new();
        // VOP2 V_DOT2C_F32_F16 (0x02): v2 += dot2(v0.f16x2, v1.f16x2)
        enc.v_mov_b32(0, Rdna2Operand::Literal32(0x3C00_3C00)); // (1.0h, 1.0h)
        enc.v_mov_b32(1, Rdna2Operand::Literal32(0x4000_3C00)); // (1.0h, 2.0h)
        enc.v_mov_b32(2, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
        enc.v_dot2c_f32_f16(2, Rdna2Operand::Vgpr(0), 1);
        // VOP1 V_READFIRSTLANE_B32 (0x02): s4 = first_active_lane(v2)
        enc.v_readfirstlane_b32(4, Rdna2Operand::Vgpr(2));
        // VOP3 V_AND_OR_B32 (0x371): v3 = (v0 & 0xFFFF) | s4
        enc.v_and_or_b32(
            3,
            Rdna2Operand::Vgpr(0),
            Rdna2Operand::Literal32(0x0000_FFFF),
            Rdna2Operand::Sgpr(4),
        );
        enc.exp(0, 0xF, true, false, [2, 3, 2, 3]);
        enc.s_endpgm();

        let words = enc.finish();
        let insns =
            Rdna2Decoder::decode(&words).expect("decode PS with dot2c/readfirstlane/and_or");
        let ops: Vec<VectorAluOp> = insns
            .iter()
            .filter_map(|i| match i.kind {
                Rdna2InsnKind::VectorAlu { op, .. } => Some(op),
                _ => None,
            })
            .collect();
        assert!(ops.contains(&VectorAluOp::VDot2cF32F16), "ops={ops:?}");
        assert!(ops.contains(&VectorAluOp::VReadfirstlaneB32), "ops={ops:?}");
        assert!(ops.contains(&VectorAluOp::VAndOrB32), "ops={ops:?}");

        let mut ir = lift_rdna2_to_ir(
            "ps_dot2c_readfirstlane",
            ShaderStage::Fragment,
            [1, 1, 1],
            Vec::new(),
            &insns,
        )
        .expect("lift PS");

        let ir_ops: Vec<&IrOp> = ir
            .blocks
            .iter()
            .flat_map(|b| b.ops.iter().map(|i| &i.op))
            .collect();
        assert!(
            ir_ops
                .iter()
                .filter(|o| matches!(o, IrOp::UnpackHalf2x16(_)))
                .count()
                >= 2
        );
        assert!(ir_ops
            .iter()
            .any(|o| matches!(o, IrOp::SubgroupBroadcastFirst { .. })));
        assert!(ir_ops.iter().any(|o| matches!(o, IrOp::AndU32(_, _))));
        assert!(ir_ops.iter().any(|o| matches!(o, IrOp::OrU32(_, _))));

        crate::passes::structurize_cfg(&mut ir).expect("structurize");
        let spv = crate::spirv::emit_spirv(&ir).expect("emit SPIR-V");
        crate::spirv::validate_spirv(&spv.words).expect("SPIR-V validates");
    }
}
