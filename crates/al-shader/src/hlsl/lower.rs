//! Semantic analysis, reachability pruning, HLSL->SM5 lowering, and DXBC emission.

use super::ast::*;
use super::intrinsics::{eval_builtin_call, eval_method_call, eval_templated_method_call};
use super::parser::eval_const_i64;
use super::sm5_emit::*;
use super::{HlslCompileError, ShaderTarget};
use crate::dxbc::{
    build_dxbc_container, encode_dxbc_rdef_chunk, encode_dxbc_rdef_chunk_sm51,
    encode_dxbc_signature_chunk, DxbcConstantBufferDesc, DxbcResourceBindingDesc, SM5_OP_DADD,
    SM5_OP_DDIV, SM5_OP_DEQ, SM5_OP_DGE, SM5_OP_DGT, SM5_OP_DLE, SM5_OP_DLT, SM5_OP_DMUL,
    SM5_OP_DNE, SM5_OP_DNEG, SM5_OP_DREM, SM5_OP_DSUB, SM5_OP_F32_TO_F64, SM5_OP_F32_TO_I64,
    SM5_OP_F32_TO_U64, SM5_OP_F64_NE_ZERO, SM5_OP_F64_TO_F32, SM5_OP_F64_TO_I32, SM5_OP_F64_TO_I64,
    SM5_OP_F64_TO_U32, SM5_OP_F64_TO_U64, SM5_OP_I32_TO_F64, SM5_OP_I64_TO_F32, SM5_OP_I64_TO_F64,
    SM5_OP_U32_TO_F64, SM5_OP_U64_TO_F32, SM5_OP_U64_TO_F64,
};
use std::collections::{BTreeMap, BTreeSet};

struct InitCursor<'a> {
    elems: &'a [Expr],
    idx: usize,
    pending_lanes: Vec<(u32, u8, ScalarTy)>,
    lane_pos: usize,
}

impl InitCursor<'_> {
    fn has_pending_lanes(&self) -> bool {
        self.lane_pos < self.pending_lanes.len()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CBufferField {
    pub ty: Ty,
    pub vec4_idx: u32,
    pub comp: u8,
}

#[derive(Debug, Clone)]
pub(crate) struct CBufferInfo {
    pub name: String,
    pub slot: u32,
    pub space: u32,
    pub array_len: Option<usize>,
    pub unbounded: bool,
    pub sym_id: u32,
    pub vec4_count: u32,
    pub fields: BTreeMap<String, CBufferField>,
}

#[derive(Debug, Clone)]
pub(crate) struct StructFieldLayout {
    pub ty: Ty,
    pub byte_offset: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct StructLayout {
    pub stride_bytes: u32,
    pub fields: BTreeMap<String, StructFieldLayout>,
    pub field_order: Vec<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct ResourceInfo {
    pub ty: Ty,
    pub name: String,
    pub array_len: Option<usize>,
    pub unbounded: bool,
    pub slot: u32,
    pub space: u32,
    pub sym_id: u32,
    pub globally_coherent: bool,
    pub elem_norm: NormKind,
}

#[derive(Debug, Clone)]
pub(crate) struct TgsmInfo {
    #[allow(dead_code)]
    pub name: String,
    pub slot: u32,
    pub elem_ty: Ty,
    pub stride_bytes: u32,
    pub count: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct Val {
    pub ty: Ty,
    pub regs: Vec<u32>,
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedResource {
    pub ty: Ty,
    pub sym_id: u32,
    pub slot: u32,
    pub rel_reg: Option<u32>,
    pub tmp_val: Option<Val>,
    #[allow(dead_code)]
    pub non_uniform: bool,
}

#[derive(Debug, Clone)]
pub(crate) enum LValue {
    Regs {
        ty: Ty,
        regs: Vec<u32>,
        mask: Option<Vec<u8>>, // swizzle indices when writing subset of 1 reg
    },
    DynVecElem {
        elem: ScalarTy,
        len: u8,
        vec_reg: u32,
        idx_reg: u32,
    },
    DynMatRow {
        elem: ScalarTy,
        rows: u8,
        cols: u8,
        row_regs: Vec<u32>,
        row_idx_reg: u32,
        mask: Option<Vec<u8>>,
    },
    DynMatElem {
        elem: ScalarTy,
        rows: u8,
        cols: u8,
        row_regs: Vec<u32>,
        row_idx_reg: u32,
        col_idx_reg: u32,
    },
    StructBuf {
        is_uav: bool,
        is_tgsm: bool,
        sym_id: u32,
        slot: u32,
        rel_reg: Option<u32>,
        idx_reg: u32,
        byte_off: u32,
        dyn_byte_off: Option<u32>,
        ty: Ty,
        mask: Option<Vec<u8>>,
    },
    DynArray {
        elem_ty: Ty,
        elem_regs: usize,
        all_regs: Vec<u32>,
        idx_reg: u32,
    },
    TgsmArray {
        slot: u32,
        elem_ty: Ty,
        count: u32,
    },
    UavTyped {
        sym_id: u32,
        slot: u32,
        rel_reg: Option<u32>,
        coord_reg: u32,
        coord_comps: u8,
        elem_ty: Ty,
        mask: Option<Vec<u8>>,
    },
}

fn rw_tex_info(ty: &Ty) -> Option<(&Ty, u8, u32, u32)> {
    // Returns (elem_ty, coord_comps, sm5_dim_code, rdef_dim_code)
    match ty {
        Ty::RwTexture1D(elem) => Some((elem, 1, 2, 2)),
        Ty::RwTexture1DArray(elem) => Some((elem, 2, 7, 3)),
        Ty::RwTexture2D(elem) => Some((elem, 2, 3, 4)),
        Ty::RwTexture2DArray(elem) => Some((elem, 3, 8, 5)),
        Ty::RwTexture3D(elem) => Some((elem, 3, 5, 8)),
        _ => None,
    }
}

const fn uav_coord_swz(coord_comps: u8) -> [u8; 4] {
    match coord_comps {
        1 => [0, 0, 0, 0],
        2 => [0, 1, 0, 0],
        _ => [0, 1, 2, 0],
    }
}

pub(crate) fn sm5_res_ret_info(elem_ty: &Ty, norm: NormKind) -> (u32, u32) {
    let code = match (norm, elem_ty.scalar_kind().unwrap_or(ScalarTy::Float)) {
        (NormKind::Unorm, ScalarTy::Float) => 1u32, // D3D10_RETURN_TYPE_UNORM
        (NormKind::Snorm, ScalarTy::Float) => 2u32, // D3D10_RETURN_TYPE_SNORM
        (_, ScalarTy::Int | ScalarTy::Int16 | ScalarTy::Int64) => 3u32,
        (_, ScalarTy::Uint | ScalarTy::Uint16 | ScalarTy::Uint64) => 4u32,
        _ => 5u32,
    };
    let word = code | (code << 4) | (code << 8) | (code << 12);
    (code, word)
}

#[derive(Debug, Clone)]
pub(crate) struct EntryOutParam {
    pub name: String,
    #[allow(dead_code)]
    pub ty: Ty,
    pub fields: Vec<SigField>,
}

#[derive(Debug, Clone)]
pub(crate) struct SigField {
    ty: Ty,
    semantic: Semantic,
    interp: InterpMode,
    is_per_primitive: bool,
    reg: u32,
    mask: u8,
    comp_type: u32,
    sysval: u32,
    path: Vec<String>,
}

struct InlineFnCtx {
    ret_val: Option<Val>,
    did_ret_reg: Option<u32>,
    in_loop_depth: usize,
    in_switch_depth: usize,
    this_scope_idx: Option<usize>,
    this_struct: Option<String>,
    this_is_const: bool,
}

#[derive(Clone)]
enum LoopContinueAction {
    Direct,
    ForStep(Option<Expr>),
}

pub(crate) struct Lowerer<'a> {
    pub source_name: &'a str,
    #[allow(dead_code)]
    pub target: ShaderTarget,
    pub structs: BTreeMap<String, StructDecl>,
    pub struct_parents: BTreeMap<String, String>,
    pub struct_methods: BTreeMap<String, BTreeMap<String, Vec<FunctionDecl>>>,
    pub struct_layouts: BTreeMap<String, StructLayout>,
    pub cbuffers: Vec<CBufferInfo>,
    pub cb_field_map: BTreeMap<String, (usize, CBufferField)>,
    pub cb_var_map: BTreeMap<String, (usize, Ty)>,
    pub resources: BTreeMap<String, ResourceInfo>,
    /// Maps canonical legacy sampler resource name (`sampler1D`/`2D`/`3D`/`CUBE`)
    /// to its synthesized paired `SamplerState` resource name.
    pub legacy_sampler_pairs: BTreeMap<String, String>,
    pub tgsms: BTreeMap<String, TgsmInfo>,
    pub static_globals: Vec<GlobalVarDecl>,
    pub functions: BTreeMap<String, Vec<FunctionDecl>>,

    // Reachable resource tracking
    pub used_cbs: BTreeSet<usize>,
    pub used_resources: BTreeSet<String>,
    pub used_tgsms: BTreeSet<String>,
    pub used_static_globals: BTreeSet<String>,

    // SM5 builder & register pool
    pub sm5: Sm5Builder,
    pub next_temp: u32,
    pub free_temps: Vec<u32>,
    pub next_ray_query_id: u32,

    // Scoped variables
    scopes: Vec<BTreeMap<String, Val>>,
    resource_scopes: Vec<BTreeMap<String, String>>,
    pub entry_outputs: Vec<SigField>,
    pub entry_out_params: Vec<EntryOutParam>,
    pub entry_ret_ty: Ty,
    /// Maps `(param_name, field_path)` of entry-point PS inputs to `(v_reg, mask, ty)` for `EvaluateAttribute*`.
    pub entry_input_regs: BTreeMap<(String, Vec<String>), (u32, u8, Ty)>,
    pub compute_sys_regs: BTreeMap<String, (Reg, Ty)>,
    pub sampler_dyn_sources: BTreeMap<u32, (String, u32, u32)>,
    pub bindless_res_sources: BTreeMap<u32, (String, u32, u32, Ty, bool)>,
    pub bindless_cb_sources: BTreeMap<u32, (usize, Ty, bool)>,
    bindless_type_to_res: BTreeMap<String, String>,
    bindless_type_to_cb: BTreeMap<String, usize>,
    next_bindless_space: u32,
    pub gs_stream_var: Option<(String, Ty)>,
    inline_stack: Vec<InlineFnCtx>,
    loop_continue_stack: Vec<LoopContinueAction>,
    eval_depth: usize,
}

const MAX_LOWER_DEPTH: usize = 24;

pub(crate) fn is_64bit_scalar(s: ScalarTy) -> bool {
    matches!(s, ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64)
}

/// Write mask for register `reg_idx` of a 64-bit scalar or vector value (`xy` per component).
pub(crate) fn f64_reg_mask(ty: &Ty, reg_idx: usize) -> u8 {
    match ty {
        Ty::Scalar(_) => 0x3,
        Ty::Vec(_, n) => {
            let rem = (*n as usize).saturating_sub(reg_idx * 2);
            if rem >= 2 {
                0xF
            } else if rem == 1 {
                0x3
            } else {
                0
            }
        }
        _ => 0xF,
    }
}

pub(crate) fn scalar_comp_type(s: ScalarTy) -> u32 {
    match s {
        ScalarTy::Uint
        | ScalarTy::Uint16
        | ScalarTy::Bool
        | ScalarTy::Double
        | ScalarTy::Uint64 => 1,
        ScalarTy::Int | ScalarTy::Int16 | ScalarTy::Int64 => 2,
        ScalarTy::Float | ScalarTy::Float16 | ScalarTy::Void => 3,
    }
}

pub(crate) fn ty_mask(ty: &Ty) -> u8 {
    match ty {
        Ty::Scalar(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) => 0x3,
        Ty::Scalar(_) => 0x1,
        Ty::Vec(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64, n) => {
            ((1u32 << (u32::from(*n).min(2) * 2)) - 1) as u8
        }
        Ty::Vec(_, n) => ((1u32 << (*n as u32)) - 1) as u8,
        _ => 0xF,
    }
}

pub(crate) fn ty_lanes(ty: &Ty) -> u8 {
    match ty {
        Ty::Scalar(ScalarTy::Void) => 0,
        Ty::Scalar(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) => 2,
        Ty::Scalar(_) => 1,
        Ty::Vec(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64, n) => (*n).saturating_mul(2),
        Ty::Vec(_, n) => *n,
        _ => 4,
    }
}

pub(crate) fn peel_non_uniform(mut expr: &Expr) -> (&Expr, bool) {
    let mut nu = false;
    loop {
        match &expr.kind {
            ExprKind::Call(name, args) if name == "NonUniformResourceIndex" && args.len() == 1 => {
                nu = true;
                expr = &args[0];
            }
            _ => return (expr, nu),
        }
    }
}

pub(crate) fn peel_descriptor_heap_index(expr: &Expr) -> Option<(&'static str, &Expr, bool)> {
    let (inner, outer_nu) = peel_non_uniform(expr);
    if let ExprKind::Index(base, idx_expr) = &inner.kind {
        let (base_inner, base_nu) = peel_non_uniform(base);
        if let ExprKind::Ident(hname) = &base_inner.kind {
            let heap = match hname.as_str() {
                "ResourceDescriptorHeap" => "ResourceDescriptorHeap",
                "SamplerDescriptorHeap" => "SamplerDescriptorHeap",
                _ => return None,
            };
            let (idx_inner, idx_nu) = peel_non_uniform(idx_expr);
            return Some((heap, idx_inner, outer_nu || base_nu || idx_nu));
        }
    }
    None
}

pub(crate) fn peel_typed_descriptor_heap(expr: &Expr) -> Option<(&Ty, &'static str, &Expr, bool)> {
    let (inner, outer_nu) = peel_non_uniform(expr);
    if let ExprKind::Cast(ty, target) = &inner.kind {
        if ty.is_handle_resource() {
            if let Some((heap, idx_inner, inner_nu)) = peel_descriptor_heap_index(target) {
                return Some((ty, heap, idx_inner, outer_nu || inner_nu));
            }
        }
    }
    None
}

fn bindless_ty_suffix(ty: &Ty) -> String {
    match ty {
        Ty::Scalar(ScalarTy::Float | ScalarTy::Float16) => "f".to_owned(),
        Ty::Scalar(ScalarTy::Int | ScalarTy::Int16) => "i".to_owned(),
        Ty::Scalar(ScalarTy::Uint | ScalarTy::Uint16) => "u".to_owned(),
        Ty::Scalar(ScalarTy::Bool) => "b".to_owned(),
        Ty::Scalar(ScalarTy::Double) => "d".to_owned(),
        Ty::Scalar(ScalarTy::Void) => "v".to_owned(),
        Ty::Vec(s, n) => format!("{}{n}", bindless_ty_suffix(&Ty::Scalar(*s))),
        Ty::Mat {
            elem, rows, cols, ..
        } => {
            format!("m{}{rows}x{cols}", bindless_ty_suffix(&Ty::Scalar(*elem)))
        }
        Ty::Struct(name) => format!("st_{name}"),
        Ty::Array(elem, len) => format!("arr{len}_{}", bindless_ty_suffix(elem)),
        _ => "x".to_owned(),
    }
}

fn bindless_type_key(ty: &Ty) -> Option<String> {
    match ty {
        Ty::Texture1D(e) => Some(format!("t_tex1d_{}", bindless_ty_suffix(e))),
        Ty::Texture1DArray(e) => Some(format!("t_tex1darr_{}", bindless_ty_suffix(e))),
        Ty::Texture2D(e) => Some(format!("t_tex2d_{}", bindless_ty_suffix(e))),
        Ty::Texture2DArray(e) => Some(format!("t_tex2darr_{}", bindless_ty_suffix(e))),
        Ty::Texture3D(e) => Some(format!("t_tex3d_{}", bindless_ty_suffix(e))),
        Ty::TextureCube(e) => Some(format!("t_texcube_{}", bindless_ty_suffix(e))),
        Ty::TextureCubeArray(e) => Some(format!("t_texcubearr_{}", bindless_ty_suffix(e))),
        Ty::Texture2DMS(e) => Some(format!("t_tex2dms_{}", bindless_ty_suffix(e))),
        Ty::Texture2DMSArray(e) => Some(format!("t_tex2dmsarr_{}", bindless_ty_suffix(e))),
        Ty::RwTexture1D(e) => Some(format!("u_rwtex1d_{}", bindless_ty_suffix(e))),
        Ty::RwTexture1DArray(e) => Some(format!("u_rwtex1darr_{}", bindless_ty_suffix(e))),
        Ty::RwTexture2D(e) => Some(format!("u_rwtex2d_{}", bindless_ty_suffix(e))),
        Ty::RwTexture2DArray(e) => Some(format!("u_rwtex2darr_{}", bindless_ty_suffix(e))),
        Ty::RwTexture3D(e) => Some(format!("u_rwtex3d_{}", bindless_ty_suffix(e))),
        Ty::Buffer(e) => Some(format!("t_buf_{}", bindless_ty_suffix(e))),
        Ty::RwBuffer(e) => Some(format!("u_rwbuf_{}", bindless_ty_suffix(e))),
        Ty::StructuredBuffer(e) => Some(format!("t_sbuf_{}", bindless_ty_suffix(e))),
        Ty::RwStructuredBuffer(e) => Some(format!("u_rwsbuf_{}", bindless_ty_suffix(e))),
        Ty::AppendStructuredBuffer(e) => Some(format!("u_appsbuf_{}", bindless_ty_suffix(e))),
        Ty::ConsumeStructuredBuffer(e) => Some(format!("u_consbuf_{}", bindless_ty_suffix(e))),
        Ty::ByteAddressBuffer { rw: false } => Some("t_bab".to_owned()),
        Ty::ByteAddressBuffer { rw: true } => Some("u_rwbab".to_owned()),
        Ty::ConstantBuffer(e) => Some(format!("b_cb_{}", bindless_ty_suffix(e))),
        Ty::SamplerState { comparison: false } => Some("s_samp".to_owned()),
        Ty::SamplerState { comparison: true } => Some("s_cmp".to_owned()),
        Ty::RaytracingAccelerationStructure => Some("t_tlas".to_owned()),
        _ => None,
    }
}

pub(crate) fn parse_swizzle_str(s: &str) -> Option<Vec<u8>> {
    if s.is_empty() || s.len() > 4 {
        return None;
    }
    let bytes = s.as_bytes();
    let is_xyzw = bytes.iter().all(|b| matches!(b, b'w'..=b'z'));
    let is_rgba = bytes.iter().all(|b| matches!(b, b'r' | b'g' | b'b' | b'a'));
    if !is_xyzw && !is_rgba {
        return None;
    }
    Some(
        bytes
            .iter()
            .map(|&b| match b {
                b'x' | b'r' => 0,
                b'y' | b'g' => 1,
                b'z' | b'b' => 2,
                _ => 3,
            })
            .collect(),
    )
}

pub(crate) fn swizzle_4(lanes: &[u8]) -> [u8; 4] {
    match lanes.len() {
        0 => [0, 0, 0, 0],
        1 => [lanes[0]; 4],
        2 => [lanes[0], lanes[1], lanes[1], lanes[1]],
        3 => [lanes[0], lanes[1], lanes[2], lanes[2]],
        _ => [lanes[0], lanes[1], lanes[2], lanes[3]],
    }
}

fn sysval_from_semantic(sem: &Semantic, is_vs_in: bool) -> (u32, &'static str) {
    let upper = sem.name.to_ascii_uppercase();
    match upper.as_str() {
        "SV_POSITION" => (1, "SV_Position"),
        "SV_CLIPDISTANCE" => (2, "SV_ClipDistance"),
        "SV_CULLDISTANCE" => (3, "SV_CullDistance"),
        "SV_RENDERTARGETARRAYINDEX" => (4, "SV_RenderTargetArrayIndex"),
        "SV_VIEWPORTARRAYINDEX" => (5, "SV_ViewportArrayIndex"),
        "SV_VERTEXID" if is_vs_in => (6, "SV_VertexID"),
        "SV_PRIMITIVEID" => (7, "SV_PrimitiveID"),
        "SV_INSTANCEID" if is_vs_in => (8, "SV_InstanceID"),
        "SV_ISFRONTFACE" if !is_vs_in => (9, "SV_IsFrontFace"),
        "SV_SAMPLEINDEX" if !is_vs_in => (10, "SV_SampleIndex"),
        "SV_BARYCENTRICS" if !is_vs_in => (23, "SV_Barycentrics"),
        // Matches DXIL SemanticKind::ViewID = 27 (SPIR-V BuiltIn ViewIndex = 4440).
        "SV_VIEWID" => (27, "SV_ViewID"),
        // Spec: d3dcommon.h D3D_NAME_TARGET = 64, DEPTH = 65, COVERAGE = 66,
        // DEPTH_GREATER_EQUAL = 67, DEPTH_LESS_EQUAL = 68, STENCIL_REF = 69.
        "SV_TARGET" => (64, "SV_Target"),
        "SV_DEPTH" => (65, "SV_Depth"),
        "SV_COVERAGE" if !is_vs_in => (66, "SV_Coverage"),
        "SV_DEPTHGREATEREQUAL" if !is_vs_in => (67, "SV_DepthGreaterEqual"),
        "SV_DEPTHLESSEQUAL" if !is_vs_in => (68, "SV_DepthLessEqual"),
        "SV_STENCILREF" if !is_vs_in => (69, "SV_StencilRef"),
        _ => (0, ""),
    }
}

fn tess_domain_from_str(s: &str) -> Option<u32> {
    match s.to_ascii_lowercase().as_str() {
        "isoline" => Some(1),
        "tri" => Some(2),
        "quad" => Some(3),
        _ => None,
    }
}

fn tess_partitioning_from_str(s: &str) -> Option<u32> {
    match s.to_ascii_lowercase().as_str() {
        "integer" => Some(1),
        "pow2" => Some(2),
        "fractional_odd" => Some(3),
        "fractional_even" => Some(4),
        _ => None,
    }
}

fn tess_output_prim_from_str(s: &str) -> Option<u32> {
    match s.to_ascii_lowercase().as_str() {
        "point" => Some(1),
        "line" => Some(2),
        "triangle_cw" => Some(3),
        "triangle_ccw" => Some(4),
        _ => None,
    }
}

fn tess_factor_siv_code(domain: u32, is_inside: bool, idx: usize) -> Option<u32> {
    // Spec: D3D12TokenizedProgramFormat.hpp D3D10_SB_NAME (SHEX tokens):
    // Quad outer: 11..=14, Quad inside: 15..=16
    // Tri outer: 17..=19, Tri inside: 20
    // Line detail/density: 21..=22
    match (domain, is_inside) {
        (3, false) if idx < 4 => Some(11 + idx as u32),
        (3, true) if idx < 2 => Some(15 + idx as u32),
        (2, false) if idx < 3 => Some(17 + idx as u32),
        (2, true) if idx < 1 => Some(20),
        (1, false) if idx < 2 => Some(21 + idx as u32),
        _ => None,
    }
}

fn ps_output_dst_op(sysval: u32, reg: u32, mask: u8) -> Op {
    match sysval {
        65 => Op::dst_o_depth(),
        66 => Op::dst_o_mask(),
        67 => Op::dst_o_depth_ge(),
        68 => Op::dst_o_depth_le(),
        69 => Op::dst_o_stencil_ref(),
        _ => Op::dst_o(reg, mask),
    }
}

impl<'a> Lowerer<'a> {
    pub fn err(&self, span: Span, code: &'static str, msg: impl Into<String>) -> HlslCompileError {
        HlslCompileError::new(self.source_name, span.line, span.col, code, msg)
    }

    pub fn alloc_temp(&mut self) -> u32 {
        if let Some(r) = self.free_temps.pop() {
            r
        } else {
            let r = self.next_temp;
            self.next_temp += 1;
            r
        }
    }

    pub fn alloc_temps_for(&mut self, ty: &Ty) -> Vec<u32> {
        let cnt = self.reg_count_for(ty);
        (0..cnt).map(|_| self.alloc_temp()).collect()
    }

    pub fn free_val(&mut self, v: &Val) {
        if matches!(v.ty, Ty::RayQuery(_) | Ty::RaytracingAccelerationStructure) {
            return;
        }
        if matches!(v.ty, Ty::SamplerState { .. }) {
            for &r in &v.regs {
                self.sampler_dyn_sources.remove(&r);
            }
        }
        if v.ty.is_handle_resource() {
            for &r in &v.regs {
                self.bindless_res_sources.remove(&r);
                self.bindless_cb_sources.remove(&r);
            }
        }
        for &r in &v.regs {
            self.free_temps.push(r);
        }
    }

    pub fn free_regs(&mut self, regs: &[u32]) {
        for &r in regs {
            self.free_temps.push(r);
        }
    }

    pub fn reg_count_for(&self, ty: &Ty) -> usize {
        self.reg_count_for_depth(ty, 0)
    }

    fn reg_count_for_depth(&self, ty: &Ty, depth: usize) -> usize {
        if depth >= 64 {
            return 0;
        }
        match ty {
            Ty::Scalar(ScalarTy::Void) => 0,
            Ty::Vec(s, n) if is_64bit_scalar(*s) && *n > 2 => 2,
            Ty::Scalar(_) | Ty::Vec(_, _) | Ty::SamplerState { .. } => 1,
            Ty::Mat { rows, .. } => usize::from(*rows),
            Ty::Struct(name) => self.structs.get(name).map_or(1, |st| {
                st.fields.iter().fold(0usize, |acc, f| {
                    let base = self.reg_count_for_depth(&f.ty, depth + 1);
                    acc.saturating_add(base.saturating_mul(f.array_len.unwrap_or(1)))
                })
            }),
            Ty::Array(elem, len) => self
                .reg_count_for_depth(elem, depth + 1)
                .saturating_mul(*len),
            other if other.is_handle_resource() => 1,
            _ => 0,
        }
    }

    pub fn byte_size_for(&self, ty: &Ty) -> u32 {
        match ty {
            Ty::Scalar(ScalarTy::Void) => 0,
            Ty::Scalar(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) => 8,
            Ty::Scalar(ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16) => 2,
            Ty::Scalar(_) => 4,
            Ty::Vec(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64, n) => u32::from(*n) * 8,
            Ty::Vec(ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16, n) => u32::from(*n) * 2,
            Ty::Vec(_, n) => u32::from(*n) * 4,
            Ty::Mat { rows, cols, .. } => u32::from(*rows) * u32::from(*cols) * 4,
            Ty::Struct(name) => self.struct_layouts.get(name).map_or(4, |l| l.stride_bytes),
            Ty::Array(elem, len) => {
                let es = self.byte_size_for(elem);
                let ea = compute_scalar_align(elem, &self.struct_layouts).max(1);
                let stride = es.saturating_add(ea - 1) & !(ea - 1);
                stride.saturating_mul(u32::try_from(*len).unwrap_or(u32::MAX))
            }
            _ => 4,
        }
    }

    fn build_from_tu(
        tu: TranslationUnit,
        source_name: &'a str,
        target: ShaderTarget,
    ) -> Result<Self, HlslCompileError> {
        let mut structs = BTreeMap::new();
        let mut struct_parents = BTreeMap::new();
        let mut struct_methods: BTreeMap<String, BTreeMap<String, Vec<FunctionDecl>>> =
            BTreeMap::new();
        let mut struct_order = Vec::new();
        let mut cb_decls = Vec::new();
        let mut res_decls = Vec::new();
        let mut global_vars = Vec::new();
        let mut functions: BTreeMap<String, Vec<FunctionDecl>> = BTreeMap::new();

        for d in tu.decls {
            match d {
                TopDecl::Struct(mut s) => {
                    if let Some(ref p) = s.parent {
                        struct_parents.insert(s.name.clone(), p.clone());
                    }
                    let methods = std::mem::take(&mut s.methods);
                    if !methods.is_empty() {
                        let m_map = struct_methods.entry(s.name.clone()).or_default();
                        for m in methods {
                            let overloads = m_map.entry(m.name.clone()).or_default();
                            if let Some(pos) = overloads.iter().position(|existing| {
                                existing.params.len() == m.params.len()
                                    && existing.params.iter().zip(m.params.iter()).all(|(a, b)| {
                                        a.dir == b.dir && tys_match_overload(&a.ty, &b.ty)
                                    })
                            }) {
                                overloads[pos] = m;
                            } else {
                                overloads.push(m);
                            }
                        }
                    }
                    struct_order.push(s.name.clone());
                    structs.insert(s.name.clone(), s);
                }
                TopDecl::CBuffer(c) => cb_decls.push(c),
                TopDecl::Resource(r) => res_decls.push(r),
                TopDecl::GlobalVar(g) => global_vars.push(g),
                TopDecl::Function(f) => {
                    let overloads = functions.entry(f.name.clone()).or_default();
                    if let Some(pos) =
                        overloads.iter().position(|existing| {
                            existing.params.len() == f.params.len()
                                && existing.params.iter().zip(f.params.iter()).all(|(a, b)| {
                                    a.dir == b.dir && tys_match_overload(&a.ty, &b.ty)
                                })
                        })
                    {
                        overloads[pos] = f;
                    } else {
                        overloads.push(f);
                    }
                }
            }
        }

        // Seed built-in DXR 1.1 RayDesc struct unless user code defines its own.
        if !structs.contains_key("RayDesc") {
            let zero_span = Span::new(1, 1);
            let mk_field = |ty: Ty, name: &str| FieldDecl {
                ty,
                name: name.to_owned(),
                array_len: None,
                semantic: None,
                packoffset: None,
                interp: InterpMode::Linear,
                is_per_primitive: false,
                _span: zero_span,
            };
            structs.insert(
                "RayDesc".to_owned(),
                StructDecl {
                    name: "RayDesc".to_owned(),
                    parent: None,
                    fields: vec![
                        mk_field(Ty::Vec(ScalarTy::Float, 3), "Origin"),
                        mk_field(Ty::Scalar(ScalarTy::Float), "TMin"),
                        mk_field(Ty::Vec(ScalarTy::Float, 3), "Direction"),
                        mk_field(Ty::Scalar(ScalarTy::Float), "TMax"),
                    ],
                    methods: Vec::new(),
                    span: zero_span,
                },
            );
            struct_order.push("RayDesc".to_owned());
        }

        // Resolve struct layouts iteratively so forward-referenced nested structs
        // and inherited base structs (struct Child : Base) get exact byte offsets and stride.
        let mut struct_layouts = BTreeMap::new();
        let mut flattened_fields: BTreeMap<String, Vec<FieldDecl>> = BTreeMap::new();
        let mut remaining: Vec<String> = struct_order.clone();
        while !remaining.is_empty() {
            let mut next_remaining = Vec::new();
            let mut progressed = false;
            for name in remaining {
                let Some(sd) = structs.get(&name) else {
                    progressed = true;
                    continue;
                };
                if let Some(ref parent_name) = sd.parent {
                    if !structs.contains_key(parent_name) {
                        return Err(HlslCompileError::new(
                            source_name,
                            sd.span.line,
                            sd.span.col,
                            "X3000",
                            format!("unknown base struct `{parent_name}` for `{name}`"),
                        ));
                    }
                    if !struct_layouts.contains_key(parent_name) {
                        next_remaining.push(name);
                        continue;
                    }
                }
                let all_deps_ready = sd.fields.iter().all(|f| {
                    fn deps_ready(ty: &Ty, layouts: &BTreeMap<String, StructLayout>) -> bool {
                        match ty {
                            Ty::Struct(s) => layouts.contains_key(s),
                            Ty::Array(elem, _) => deps_ready(elem, layouts),
                            _ => true,
                        }
                    }
                    deps_ready(&f.ty, &struct_layouts)
                });
                if !all_deps_ready {
                    next_remaining.push(name);
                    continue;
                }
                let mut combined_fields = Vec::new();
                if let Some(ref parent_name) = sd.parent {
                    if let Some(pfields) = flattened_fields.get(parent_name) {
                        combined_fields.extend(pfields.iter().cloned());
                    }
                }
                combined_fields.extend(sd.fields.iter().cloned());
                let mut fields = BTreeMap::new();
                let mut field_order = Vec::new();
                let mut off = 0u32;
                let mut max_end = 0u32;
                let mut struct_align = 2u32;
                for f in &combined_fields {
                    let field_ty = if let Some(len) = f.array_len {
                        Ty::Array(Box::new(f.ty.clone()), len)
                    } else {
                        f.ty.clone()
                    };
                    let fa = compute_scalar_align(&field_ty, &struct_layouts);
                    struct_align = struct_align.max(fa);
                    let field_off = if let Some((reg, comp)) = f.packoffset {
                        reg * 16 + u32::from(comp) * 4
                    } else {
                        (off + (fa - 1)) & !(fa - 1)
                    };
                    let sz = compute_byte_size(&field_ty, &struct_layouts);
                    fields.insert(
                        f.name.clone(),
                        StructFieldLayout {
                            ty: field_ty,
                            byte_offset: field_off,
                        },
                    );
                    field_order.push(f.name.clone());
                    off = field_off + sz;
                    max_end = max_end.max(off);
                }
                let stride_bytes = if combined_fields.is_empty() {
                    4
                } else {
                    ((max_end.max(2) + (struct_align - 1)) & !(struct_align - 1)).max(2)
                };
                flattened_fields.insert(name.clone(), combined_fields);
                struct_layouts.insert(
                    name,
                    StructLayout {
                        stride_bytes,
                        fields,
                        field_order,
                    },
                );
                progressed = true;
            }
            if !progressed {
                let first = &next_remaining[0];
                let sp = structs.get(first).map_or(Span::new(1, 1), |s| s.span);
                return Err(HlslCompileError::new(
                    source_name,
                    sp.line,
                    sp.col,
                    "X3000",
                    format!("cyclic or unresolved struct layout involving `{first}`"),
                ));
            }
            remaining = next_remaining;
        }
        for (sname, flat) in flattened_fields {
            if let Some(sd) = structs.get_mut(&sname) {
                sd.fields = flat;
            }
        }

        // Partition ConstantBuffer<T> declarations from other resources
        let mut cb_var_decls = Vec::new();
        let mut non_cb_res_decls = Vec::new();
        for r in res_decls {
            if matches!(r.ty, Ty::ConstantBuffer(_)) {
                cb_var_decls.push(r);
            } else {
                non_cb_res_decls.push(r);
            }
        }

        // Assign cbuffer registers & field layouts (HLSL 16-byte register packing)
        let mut used_b = BTreeSet::new();
        for c in &cb_decls {
            if let Some(r) = &c.register {
                if r.kind != 'b' {
                    return Err(HlslCompileError::new(
                        source_name,
                        c.span.line,
                        c.span.col,
                        "X3000",
                        "cbuffer requires register(bN)",
                    ));
                }
                used_b.insert(r.slot);
            }
        }
        for r in &cb_var_decls {
            if let Some(reg) = &r.register {
                if reg.kind != 'b' {
                    return Err(HlslCompileError::new(
                        source_name,
                        r.span.line,
                        r.span.col,
                        "X3000",
                        "ConstantBuffer requires register(bN)",
                    ));
                }
                used_b.insert(reg.slot);
            }
        }
        let mut next_b = 0u32;
        let mut cbuffers = Vec::new();
        let mut cb_field_map = BTreeMap::new();
        let mut cb_var_map = BTreeMap::new();
        for c in cb_decls {
            let (slot, space) = if let Some(r) = &c.register {
                (r.slot, r.space)
            } else {
                while used_b.contains(&next_b) {
                    next_b += 1;
                }
                used_b.insert(next_b);
                (next_b, 0)
            };
            let (fields, vec4_count) =
                pack_cbuffer_field_decls(&c.fields, &structs, &struct_layouts);
            for (fname, info) in &fields {
                cb_field_map.insert(fname.clone(), (cbuffers.len(), info.clone()));
            }
            cbuffers.push(CBufferInfo {
                name: c.name,
                slot,
                space,
                array_len: None,
                unbounded: false,
                sym_id: 0,
                vec4_count,
                fields,
            });
        }
        for r in cb_var_decls {
            let Ty::ConstantBuffer(elem_ty) = r.ty else {
                unreachable!();
            };
            let count = r.array_len.unwrap_or(1).max(1) as u32;
            let (slot, space) = if let Some(reg) = &r.register {
                (reg.slot, reg.space)
            } else {
                while (next_b..next_b.saturating_add(count)).any(|s| used_b.contains(&s)) {
                    next_b += 1;
                }
                for s in next_b..next_b.saturating_add(count) {
                    used_b.insert(s);
                }
                let base = next_b;
                next_b = next_b.saturating_add(count);
                (base, 0)
            };
            let (fields, vec4_count) = match elem_ty.as_ref() {
                Ty::Struct(sname) => {
                    let sd = structs.get(sname).ok_or_else(|| {
                        HlslCompileError::new(
                            source_name,
                            r.span.line,
                            r.span.col,
                            "X3000",
                            format!("unknown struct `{sname}` in ConstantBuffer"),
                        )
                    })?;
                    pack_cbuffer_field_decls(&sd.fields, &structs, &struct_layouts)
                }
                other => {
                    let (_, _, nv, nc) = pack_cbuffer_ty(other, &structs, &struct_layouts, 0, 0);
                    let vc = if nc > 0 { nv + 1 } else { nv }.max(1);
                    (BTreeMap::new(), vc)
                }
            };
            let cb_idx = cbuffers.len();
            cbuffers.push(CBufferInfo {
                name: r.name.clone(),
                slot,
                space,
                array_len: r.array_len,
                unbounded: false,
                sym_id: 0,
                vec4_count,
                fields,
            });
            cb_var_map.insert(r.name, (cb_idx, *elem_ty));
        }

        // Assign t#/s#/u# slots
        let mut used_t = BTreeSet::new();
        let mut used_s = BTreeSet::new();
        let mut used_u = BTreeSet::new();
        let mut reserved_names: BTreeSet<String> =
            non_cb_res_decls.iter().map(|r| r.name.clone()).collect();
        for r in &non_cb_res_decls {
            if let Some(reg) = &r.register {
                let count = r.array_len.unwrap_or(1).max(1) as u32;
                match reg.kind {
                    't' => {
                        for s in reg.slot..reg.slot.saturating_add(count) {
                            used_t.insert(s);
                        }
                    }
                    's' => {
                        for s in reg.slot..reg.slot.saturating_add(count) {
                            used_s.insert(s);
                        }
                    }
                    'u' => {
                        for s in reg.slot..reg.slot.saturating_add(count) {
                            used_u.insert(s);
                        }
                    }
                    _ => {
                        return Err(HlslCompileError::new(
                            source_name,
                            r.span.line,
                            r.span.col,
                            "X3000",
                            format!(
                                "invalid register type `{}` for resource `{}`",
                                reg.kind, r.name
                            ),
                        ));
                    }
                }
            }
        }
        let mut next_t = 0u32;
        let mut next_s = 0u32;
        let mut next_u = 0u32;
        let mut resources = BTreeMap::new();
        let mut legacy_sampler_pairs = BTreeMap::new();
        for r in non_cb_res_decls {
            if let Ty::LegacySampler(dim) = r.ty {
                let count = r.array_len.unwrap_or(1).max(1) as u32;
                let space = r.register.as_ref().map_or(0, |reg| reg.space);
                let t_slot = match &r.register {
                    Some(reg) if reg.kind == 't' => reg.slot,
                    _ => {
                        while (next_t..next_t.saturating_add(count)).any(|s| used_t.contains(&s)) {
                            next_t += 1;
                        }
                        for s in next_t..next_t.saturating_add(count) {
                            used_t.insert(s);
                        }
                        let base = next_t;
                        next_t = next_t.saturating_add(count);
                        base
                    }
                };
                let s_slot = match &r.register {
                    Some(reg) if reg.kind == 's' => reg.slot,
                    _ => {
                        while (next_s..next_s.saturating_add(count)).any(|s| used_s.contains(&s)) {
                            next_s += 1;
                        }
                        for s in next_s..next_s.saturating_add(count) {
                            used_s.insert(s);
                        }
                        let base = next_s;
                        next_s = next_s.saturating_add(count);
                        base
                    }
                };
                let tex_elem = Box::new(Ty::Vec(ScalarTy::Float, 4));
                let tex_ty = match dim {
                    LegacySamplerDim::D1 => Ty::Texture1D(tex_elem),
                    LegacySamplerDim::D2 => Ty::Texture2D(tex_elem),
                    LegacySamplerDim::D3 => Ty::Texture3D(tex_elem),
                    LegacySamplerDim::Cube => Ty::TextureCube(tex_elem),
                };
                let base_samp_name = format!("__al_legacy_samp_{}", r.name);
                let mut samp_name = base_samp_name.clone();
                let mut disambig = 0u32;
                while reserved_names.contains(&samp_name) || resources.contains_key(&samp_name) {
                    disambig += 1;
                    samp_name = format!("{base_samp_name}_{disambig}");
                }
                reserved_names.insert(samp_name.clone());
                resources.insert(
                    r.name.clone(),
                    ResourceInfo {
                        ty: tex_ty,
                        name: r.name.clone(),
                        array_len: r.array_len,
                        unbounded: false,
                        slot: t_slot,
                        space,
                        sym_id: 0,
                        globally_coherent: r.globally_coherent,
                        elem_norm: r.elem_norm,
                    },
                );
                resources.insert(
                    samp_name.clone(),
                    ResourceInfo {
                        ty: Ty::SamplerState { comparison: false },
                        name: samp_name.clone(),
                        array_len: r.array_len,
                        unbounded: false,
                        slot: s_slot,
                        space,
                        sym_id: 0,
                        globally_coherent: false,
                        elem_norm: NormKind::None,
                    },
                );
                legacy_sampler_pairs.insert(r.name, samp_name);
                continue;
            }
            let (slot, space) = match (&r.ty, &r.register) {
                (_, Some(reg)) => (reg.slot, reg.space),
                (
                    Ty::Texture1D(_)
                    | Ty::Texture1DArray(_)
                    | Ty::Texture2D(_)
                    | Ty::Texture2DArray(_)
                    | Ty::Texture3D(_)
                    | Ty::TextureCube(_)
                    | Ty::TextureCubeArray(_)
                    | Ty::Texture2DMS(_)
                    | Ty::Texture2DMSArray(_)
                    | Ty::Buffer(_)
                    | Ty::StructuredBuffer(_)
                    | Ty::ByteAddressBuffer { rw: false }
                    | Ty::RaytracingAccelerationStructure,
                    None,
                ) => {
                    let count = r.array_len.unwrap_or(1).max(1) as u32;
                    while (next_t..next_t.saturating_add(count)).any(|s| used_t.contains(&s)) {
                        next_t += 1;
                    }
                    for s in next_t..next_t.saturating_add(count) {
                        used_t.insert(s);
                    }
                    let base = next_t;
                    next_t = next_t.saturating_add(count);
                    (base, 0)
                }
                (Ty::SamplerState { .. }, None) => {
                    let count = r.array_len.unwrap_or(1).max(1) as u32;
                    while (next_s..next_s.saturating_add(count)).any(|s| used_s.contains(&s)) {
                        next_s += 1;
                    }
                    for s in next_s..next_s.saturating_add(count) {
                        used_s.insert(s);
                    }
                    let base = next_s;
                    next_s = next_s.saturating_add(count);
                    (base, 0)
                }
                (
                    Ty::RwTexture1D(_)
                    | Ty::RwTexture1DArray(_)
                    | Ty::RwTexture2D(_)
                    | Ty::RwTexture2DArray(_)
                    | Ty::RwTexture3D(_)
                    | Ty::RwBuffer(_)
                    | Ty::RwStructuredBuffer(_)
                    | Ty::AppendStructuredBuffer(_)
                    | Ty::ConsumeStructuredBuffer(_)
                    | Ty::ByteAddressBuffer { rw: true },
                    None,
                ) => {
                    let count = r.array_len.unwrap_or(1).max(1) as u32;
                    while (next_u..next_u.saturating_add(count)).any(|s| used_u.contains(&s)) {
                        next_u += 1;
                    }
                    for s in next_u..next_u.saturating_add(count) {
                        used_u.insert(s);
                    }
                    let base = next_u;
                    next_u = next_u.saturating_add(count);
                    (base, 0)
                }
                _ => (0, 0),
            };
            resources.insert(
                r.name.clone(),
                ResourceInfo {
                    ty: r.ty,
                    name: r.name,
                    array_len: r.array_len,
                    unbounded: false,
                    slot,
                    space,
                    sym_id: 0,
                    globally_coherent: r.globally_coherent,
                    elem_norm: r.elem_norm,
                },
            );
        }

        // Collect groupshared & static globals
        let mut tgsms = BTreeMap::new();
        let mut static_globals = Vec::new();
        let mut next_g = 0u32;
        for g in global_vars {
            if g.groupshared {
                let stride = compute_byte_size(&g.ty, &struct_layouts).max(4);
                let count = g.array_len.unwrap_or(1) as u32;
                tgsms.insert(
                    g.name.clone(),
                    TgsmInfo {
                        name: g.name,
                        slot: next_g,
                        elem_ty: g.ty,
                        stride_bytes: stride,
                        count,
                    },
                );
                next_g += 1;
            } else {
                static_globals.push(g);
            }
        }

        Ok(Self {
            source_name,
            target,
            structs,
            struct_parents,
            struct_methods,
            struct_layouts,
            cbuffers,
            cb_field_map,
            cb_var_map,
            resources,
            legacy_sampler_pairs,
            tgsms,
            static_globals,
            functions,
            used_cbs: BTreeSet::new(),
            used_resources: BTreeSet::new(),
            used_tgsms: BTreeSet::new(),
            used_static_globals: BTreeSet::new(),
            sm5: Sm5Builder::new(),
            next_temp: 0,
            free_temps: Vec::new(),
            next_ray_query_id: 0,
            scopes: vec![BTreeMap::new()],
            resource_scopes: vec![BTreeMap::new()],
            entry_outputs: Vec::new(),
            entry_out_params: Vec::new(),
            entry_ret_ty: Ty::Scalar(ScalarTy::Void),
            entry_input_regs: BTreeMap::new(),
            compute_sys_regs: BTreeMap::new(),
            sampler_dyn_sources: BTreeMap::new(),
            bindless_res_sources: BTreeMap::new(),
            bindless_cb_sources: BTreeMap::new(),
            bindless_type_to_res: BTreeMap::new(),
            bindless_type_to_cb: BTreeMap::new(),
            next_bindless_space: 100,
            gs_stream_var: None,
            inline_stack: Vec::new(),
            loop_continue_stack: Vec::new(),
            eval_depth: 0,
        })
    }

    fn collect_reachability(&mut self, entry: &FunctionDecl) {
        let mut visited_fns: BTreeSet<(Option<String>, String, usize)> = BTreeSet::new();
        let mut queue: Vec<(Option<String>, FunctionDecl)> = vec![(None, entry.clone())];
        let mut referenced_idents = BTreeSet::new();
        let mut called_sites: Vec<(String, usize)> = Vec::new();

        while let Some((owner_struct, f)) = queue.pop() {
            let sig_idx = if let Some(ref sname) = owner_struct {
                self.struct_methods
                    .get(sname)
                    .and_then(|m| m.get(&f.name))
                    .and_then(|ov| {
                        ov.iter().position(|existing| {
                            existing.params.len() == f.params.len()
                                && existing.params.iter().zip(f.params.iter()).all(|(a, b)| {
                                    a.dir == b.dir && tys_match_overload(&a.ty, &b.ty)
                                })
                        })
                    })
                    .unwrap_or(0)
            } else {
                self.functions
                    .get(&f.name)
                    .and_then(|ov| {
                        ov.iter().position(|existing| {
                            existing.params.len() == f.params.len()
                                && existing.params.iter().zip(f.params.iter()).all(|(a, b)| {
                                    a.dir == b.dir && tys_match_overload(&a.ty, &b.ty)
                                })
                        })
                    })
                    .unwrap_or(0)
            };
            if !visited_fns.insert((owner_struct, f.name.clone(), sig_idx)) {
                continue;
            }
            let site_start = called_sites.len();
            for stmt in &f.body {
                collect_stmt_idents_and_calls(stmt, &mut referenced_idents, &mut called_sites);
            }
            let mut local_handle_tys: BTreeMap<String, Ty> = BTreeMap::new();
            for p in &f.params {
                if p.ty.is_handle_resource() {
                    local_handle_tys.insert(p.name.clone(), p.ty.clone());
                }
            }
            for stmt in &f.body {
                self.collect_bindless_decls_stmt(stmt, &mut local_handle_tys);
            }
            for (cname, arity) in called_sites[site_start..].iter().cloned() {
                if let Some(ov) = self.functions.get(&cname) {
                    for (oi, cand) in ov.iter().enumerate() {
                        if cand.params.len() == arity
                            && !visited_fns.contains(&(None, cname.clone(), oi))
                        {
                            queue.push((None, cand.clone()));
                        }
                    }
                }
                for (sname, mmap) in &self.struct_methods {
                    if let Some(ov) = mmap.get(&cname) {
                        for (oi, cand) in ov.iter().enumerate() {
                            if cand.params.len() == arity
                                && !visited_fns.contains(&(Some(sname.clone()), cname.clone(), oi))
                            {
                                queue.push((Some(sname.clone()), cand.clone()));
                            }
                        }
                    }
                }
            }
        }
        loop {
            let mut added = false;
            for g in &self.static_globals {
                if referenced_idents.contains(&g.name)
                    && self.used_static_globals.insert(g.name.clone())
                {
                    added = true;
                    if let Some(init) = &g.init {
                        collect_expr_idents(init, &mut referenced_idents);
                    }
                }
            }
            if !added {
                break;
            }
        }
        for id in &referenced_idents {
            if let Some(&(cb_idx, _)) = self.cb_field_map.get(id) {
                self.used_cbs.insert(cb_idx);
            }
            if let Some(&(cb_idx, _)) = self.cb_var_map.get(id) {
                self.used_cbs.insert(cb_idx);
            }
            if self.resources.contains_key(id) {
                self.used_resources.insert(id.clone());
                if let Some(samp_name) = self.legacy_sampler_pairs.get(id).cloned() {
                    self.used_resources.insert(samp_name);
                }
            }
            if self.tgsms.contains_key(id) {
                self.used_tgsms.insert(id.clone());
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn flatten_sig_type(
        &self,
        ty: &Ty,
        sem: Option<&Semantic>,
        interp: InterpMode,
        is_per_primitive: bool,
        path: Vec<String>,
        is_vs_in: bool,
        next_reg: &mut u32,
        out: &mut Vec<SigField>,
        span: Span,
    ) -> Result<(), HlslCompileError> {
        match ty {
            Ty::Scalar(ScalarTy::Void) => Ok(()),
            Ty::Struct(sname) => {
                let st = self
                    .structs
                    .get(sname)
                    .ok_or_else(|| self.err(span, "X3000", format!("unknown struct `{sname}`")))?;
                for f in &st.fields {
                    let mut p = path.clone();
                    p.push(f.name.clone());
                    let f_ty = if let Some(len) = f.array_len {
                        Ty::Array(Box::new(f.ty.clone()), len)
                    } else {
                        f.ty.clone()
                    };
                    self.flatten_sig_type(
                        &f_ty,
                        f.semantic.as_ref(),
                        f.interp,
                        is_per_primitive || f.is_per_primitive,
                        p,
                        is_vs_in,
                        next_reg,
                        out,
                        span,
                    )?;
                }
                Ok(())
            }
            Ty::Array(elem_ty, len) => {
                let is_indexed_sv = sem.is_some_and(|s| {
                    s.name.eq_ignore_ascii_case("SV_ClipDistance")
                        || s.name.eq_ignore_ascii_case("SV_CullDistance")
                        || s.name.eq_ignore_ascii_case("SV_Target")
                });
                for i in 0..*len {
                    let mut p = path.clone();
                    p.push(i.to_string());
                    let elem_sem = if is_indexed_sv {
                        sem.map(|s| Semantic {
                            name: s.name.clone(),
                            index: s.index.saturating_add(i as u32),
                        })
                    } else {
                        sem.cloned()
                    };
                    self.flatten_sig_type(
                        elem_ty,
                        elem_sem.as_ref(),
                        interp,
                        is_per_primitive,
                        p,
                        is_vs_in,
                        next_reg,
                        out,
                        span,
                    )?;
                }
                Ok(())
            }
            Ty::Scalar(s) | Ty::Vec(s, _) => {
                let sem = sem.ok_or_else(|| {
                    self.err(
                        span,
                        "X3502",
                        "shader input/output field missing semantic binding",
                    )
                })?;
                let (sysval, _) = sysval_from_semantic(sem, is_vs_in);
                let sem_upper = sem.name.to_ascii_uppercase();
                let eff_per_prim = sysval == 0
                    && (is_per_primitive
                        || (self.target.is_sm6()
                            && interp == InterpMode::NoInterpolation
                            && (sem_upper.starts_with("PRIM")
                                || sem_upper.starts_with("PERPRIM"))));
                let is_regless_sv = matches!(sysval, 65..=69);
                let reg = if is_regless_sv {
                    u32::MAX
                } else if sysval == 64 {
                    let r = sem.index;
                    *next_reg = (*next_reg).max(r + 1);
                    r
                } else {
                    let r = *next_reg;
                    *next_reg += 1;
                    r
                };
                out.push(SigField {
                    ty: ty.clone(),
                    semantic: sem.clone(),
                    interp: if eff_per_prim {
                        InterpMode::NoInterpolation
                    } else {
                        interp
                    },
                    is_per_primitive: eff_per_prim,
                    reg,
                    mask: if sysval == 1 || sysval == 64 {
                        0xF
                    } else {
                        ty_mask(ty)
                    },
                    comp_type: scalar_comp_type(*s),
                    sysval,
                    path,
                });
                Ok(())
            }
            _ => Err(self.err(span, "X3000", "unsupported shader signature type")),
        }
    }

    pub fn op_cb(&self, sym_id: u32, slot: u32, vec_idx: u32, swizzle: [u8; 4]) -> Op {
        if self.sm5.is_sm51 {
            Op::src_cb_sm51(sym_id, slot, vec_idx, swizzle)
        } else {
            Op::src_cb(slot, vec_idx, swizzle)
        }
    }

    pub fn op_t_rel(&self, sym_id: u32, slot: u32, swizzle: [u8; 4], rel_reg: Option<u32>) -> Op {
        if let Some(r) = rel_reg {
            Op::res_t_sm51_rel(sym_id, slot, swizzle, r, 0)
        } else if self.sm5.is_sm51 {
            Op::res_t_sm51(sym_id, slot, swizzle)
        } else {
            Op::res_t(slot, swizzle)
        }
    }

    pub fn op_s_rel(&self, sym_id: u32, slot: u32, rel_reg: Option<u32>) -> Op {
        if let Some(r) = rel_reg {
            Op::sampler_sm51_rel(sym_id, slot, r, 0)
        } else if self.sm5.is_sm51 {
            Op::sampler_sm51(sym_id, slot)
        } else {
            Op::sampler(slot)
        }
    }

    pub fn op_u_src_rel(
        &self,
        sym_id: u32,
        slot: u32,
        swizzle: [u8; 4],
        rel_reg: Option<u32>,
    ) -> Op {
        if let Some(r) = rel_reg {
            Op::res_u_src_sm51_rel(sym_id, slot, swizzle, r, 0)
        } else if self.sm5.is_sm51 {
            Op::res_u_src_sm51(sym_id, slot, swizzle)
        } else {
            Op::res_u_src(slot, swizzle)
        }
    }

    pub fn op_u_dst_rel(&self, sym_id: u32, slot: u32, mask: u8, rel_reg: Option<u32>) -> Op {
        if let Some(r) = rel_reg {
            Op::res_u_dst_sm51_rel(sym_id, slot, mask, r, 0)
        } else if self.sm5.is_sm51 {
            Op::res_u_dst_sm51(sym_id, slot, mask)
        } else {
            Op::res_u_dst(slot, mask)
        }
    }

    pub fn ensure_bindless_decl(&mut self, ty: &Ty) {
        let Some(key) = bindless_type_key(ty) else {
            return;
        };
        if let Ty::ConstantBuffer(elem_ty) = ty {
            if let Some(&cb_idx) = self.bindless_type_to_cb.get(&key) {
                self.used_cbs.insert(cb_idx);
                return;
            }
            let (fields, vec4_count) = match elem_ty.as_ref() {
                Ty::Struct(sname) => {
                    if let Some(sd) = self.structs.get(sname) {
                        pack_cbuffer_field_decls(&sd.fields, &self.structs, &self.struct_layouts)
                    } else {
                        (BTreeMap::new(), 1)
                    }
                }
                other => {
                    let (_, _, nv, nc) =
                        pack_cbuffer_ty(other, &self.structs, &self.struct_layouts, 0, 0);
                    let vc = if nc > 0 { nv + 1 } else { nv }.max(1);
                    (BTreeMap::new(), vc)
                }
            };
            let space = self.next_bindless_space;
            self.next_bindless_space = self.next_bindless_space.saturating_add(1);
            let cb_idx = self.cbuffers.len();
            let name = format!("__bindless_{key}");
            self.cbuffers.push(CBufferInfo {
                name,
                slot: 0,
                space,
                array_len: None,
                unbounded: true,
                sym_id: 0,
                vec4_count,
                fields,
            });
            self.bindless_type_to_cb.insert(key, cb_idx);
            self.used_cbs.insert(cb_idx);
            return;
        }
        if let Some(rname) = self.bindless_type_to_res.get(&key).cloned() {
            self.used_resources.insert(rname);
            return;
        }
        let space = self.next_bindless_space;
        self.next_bindless_space = self.next_bindless_space.saturating_add(1);
        let name = format!("__bindless_{key}");
        self.resources.insert(
            name.clone(),
            ResourceInfo {
                ty: ty.clone(),
                name: name.clone(),
                array_len: None,
                unbounded: true,
                slot: 0,
                space,
                sym_id: 0,
                globally_coherent: false,
                elem_norm: NormKind::None,
            },
        );
        self.bindless_type_to_res.insert(key, name.clone());
        self.used_resources.insert(name);
    }

    fn collect_bindless_decls_stmt(
        &mut self,
        stmt: &Stmt,
        local_handles: &mut BTreeMap<String, Ty>,
    ) {
        match stmt {
            Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Discard(_) => {}
            Stmt::Block(stmts) => {
                for s in stmts {
                    self.collect_bindless_decls_stmt(s, local_handles);
                }
            }
            Stmt::VarDecl { ty, items } => {
                for item in items {
                    if ty.is_handle_resource() {
                        local_handles.insert(item.name.clone(), ty.clone());
                    }
                    if let Some(init) = &item.init {
                        if ty.is_handle_resource()
                            && (peel_descriptor_heap_index(init).is_some()
                                || peel_typed_descriptor_heap(init).is_some())
                        {
                            self.ensure_bindless_decl(ty);
                        }
                        self.collect_bindless_decls_expr(init, local_handles);
                    }
                }
            }
            Stmt::Expr(e) => self.collect_bindless_decls_expr(e, local_handles),
            Stmt::Return(Some(e), _) => self.collect_bindless_decls_expr(e, local_handles),
            Stmt::Return(None, _) => {}
            Stmt::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                self.collect_bindless_decls_expr(cond, local_handles);
                self.collect_bindless_decls_stmt(then_br, local_handles);
                if let Some(eb) = else_br {
                    self.collect_bindless_decls_stmt(eb, local_handles);
                }
            }
            Stmt::While { cond, body, .. } | Stmt::DoWhile { body, cond, .. } => {
                self.collect_bindless_decls_expr(cond, local_handles);
                self.collect_bindless_decls_stmt(body, local_handles);
            }
            Stmt::For {
                init,
                cond,
                step,
                body,
                ..
            } => {
                match init {
                    ForInit::Empty => {}
                    ForInit::VarDecl { ty, items } => {
                        for item in items {
                            if let Some(e) = &item.init {
                                self.collect_bindless_decls_expr(e, local_handles);
                            }
                        }
                        if ty.is_handle_resource() {
                            for item in items {
                                local_handles.insert(item.name.clone(), ty.clone());
                                if item.init.as_ref().is_some_and(|e| {
                                    peel_descriptor_heap_index(e).is_some()
                                        || peel_typed_descriptor_heap(e).is_some()
                                }) {
                                    self.ensure_bindless_decl(ty);
                                }
                            }
                        }
                    }
                    ForInit::Expr(e) => self.collect_bindless_decls_expr(e, local_handles),
                }
                if let Some(c) = cond {
                    self.collect_bindless_decls_expr(c, local_handles);
                }
                if let Some(s) = step {
                    self.collect_bindless_decls_expr(s, local_handles);
                }
                self.collect_bindless_decls_stmt(body, local_handles);
            }
            Stmt::Switch { expr, cases, .. } => {
                self.collect_bindless_decls_expr(expr, local_handles);
                for (_, body) in cases {
                    for s in body {
                        self.collect_bindless_decls_stmt(s, local_handles);
                    }
                }
            }
        }
    }

    fn collect_bindless_decls_expr(&mut self, expr: &Expr, local_handles: &BTreeMap<String, Ty>) {
        if let Some((ty, _, idx_e, _)) = peel_typed_descriptor_heap(expr) {
            self.ensure_bindless_decl(ty);
            self.collect_bindless_decls_expr(idx_e, local_handles);
            return;
        }
        match &expr.kind {
            ExprKind::Assign(_, lhs, rhs) => {
                if let ExprKind::Ident(name) = &lhs.kind {
                    if let Some(ht) = local_handles.get(name) {
                        if peel_descriptor_heap_index(rhs).is_some()
                            || peel_typed_descriptor_heap(rhs).is_some()
                        {
                            self.ensure_bindless_decl(ht);
                        }
                    }
                }
                self.collect_bindless_decls_expr(lhs, local_handles);
                self.collect_bindless_decls_expr(rhs, local_handles);
            }
            ExprKind::Cast(_, inner) | ExprKind::Unary(_, inner) | ExprKind::Member(inner, _) => {
                self.collect_bindless_decls_expr(inner, local_handles);
            }
            ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) => {
                self.collect_bindless_decls_expr(a, local_handles);
                self.collect_bindless_decls_expr(b, local_handles);
            }
            ExprKind::Ternary(a, b, c) => {
                self.collect_bindless_decls_expr(a, local_handles);
                self.collect_bindless_decls_expr(b, local_handles);
                self.collect_bindless_decls_expr(c, local_handles);
            }
            ExprKind::Construct(_, args)
            | ExprKind::Call(_, args)
            | ExprKind::InitList(args)
            | ExprKind::Comma(args) => {
                for a in args {
                    self.collect_bindless_decls_expr(a, local_handles);
                }
            }
            ExprKind::MethodCall(obj, method, args)
            | ExprKind::TemplatedMethodCall(obj, method, _, args) => {
                self.collect_bindless_decls_expr(obj, local_handles);
                if matches!(
                    method.as_str(),
                    "Sample"
                        | "SampleLevel"
                        | "SampleBias"
                        | "SampleGrad"
                        | "SampleCmp"
                        | "SampleCmpLevelZero"
                        | "Gather"
                        | "GatherRed"
                        | "GatherGreen"
                        | "GatherBlue"
                        | "GatherAlpha"
                        | "GatherCmp"
                        | "GatherCmpRed"
                        | "GatherCmpGreen"
                        | "GatherCmpBlue"
                        | "GatherCmpAlpha"
                        | "CalculateLevelOfDetail"
                        | "CalculateLevelOfDetailUnclamped"
                ) {
                    if let Some(a0) = args.first() {
                        if let Some(("SamplerDescriptorHeap", idx_e, _)) =
                            peel_descriptor_heap_index(a0)
                        {
                            let is_cmp = matches!(
                                method.as_str(),
                                "SampleCmp"
                                    | "SampleCmpLevelZero"
                                    | "GatherCmp"
                                    | "GatherCmpRed"
                                    | "GatherCmpGreen"
                                    | "GatherCmpBlue"
                                    | "GatherCmpAlpha"
                            );
                            self.ensure_bindless_decl(&Ty::SamplerState { comparison: is_cmp });
                            self.collect_bindless_decls_expr(idx_e, local_handles);
                            for a in args.iter().skip(1) {
                                self.collect_bindless_decls_expr(a, local_handles);
                            }
                            return;
                        }
                    }
                }
                for a in args {
                    self.collect_bindless_decls_expr(a, local_handles);
                }
            }
            _ => {}
        }
    }

    pub fn eval_bindless_handle(
        &mut self,
        res_ty: &Ty,
        idx_expr: &Expr,
        non_uniform: bool,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        let Some(key) = bindless_type_key(res_ty) else {
            return Err(self.err(
                span,
                "X3000",
                "unsupported SM 6.6 descriptor heap target type",
            ));
        };
        let iv = self.eval_expr(idx_expr)?;
        let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), idx_expr.span)?;
        self.free_val(&iv);
        let idx_reg = iu.regs[0];
        if let Ty::ConstantBuffer(elem_ty) = res_ty {
            let cb_idx = *self.bindless_type_to_cb.get(&key).ok_or_else(|| {
                self.err(
                    span,
                    "X3000",
                    format!(
                        "internal error: missing bindless ConstantBuffer declaration for `{key}`"
                    ),
                )
            })?;
            self.used_cbs.insert(cb_idx);
            self.bindless_cb_sources
                .insert(idx_reg, (cb_idx, (**elem_ty).clone(), non_uniform));
            return Ok(Val {
                ty: res_ty.clone(),
                regs: vec![idx_reg],
            });
        }
        let rname = self
            .bindless_type_to_res
            .get(&key)
            .cloned()
            .ok_or_else(|| {
                self.err(
                    span,
                    "X3000",
                    format!("internal error: missing bindless resource declaration for `{key}`"),
                )
            })?;
        let res = self.resources[&rname].clone();
        self.used_resources.insert(rname.clone());
        if matches!(res_ty, Ty::SamplerState { .. }) {
            self.sampler_dyn_sources
                .insert(idx_reg, (rname, res.sym_id, res.slot));
        } else {
            self.bindless_res_sources.insert(
                idx_reg,
                (rname, res.sym_id, res.slot, res_ty.clone(), non_uniform),
            );
        }
        Ok(Val {
            ty: res_ty.clone(),
            regs: vec![idx_reg],
        })
    }

    pub fn is_uint_lvalue_expr(&mut self, expr: &Expr) -> bool {
        if self.infer_expr_ty(expr) != Some(Ty::Scalar(ScalarTy::Uint)) {
            return false;
        }
        match &expr.kind {
            ExprKind::Ident(name) => self.lookup_var(name).is_some(),
            ExprKind::Member(base, field) => {
                if let ExprKind::Ident(name) = &base.kind {
                    self.lookup_var(name).is_some()
                        && (parse_swizzle_str(field).is_some_and(|s| s.len() == 1)
                            || self.try_infer_struct_ty(base).is_some())
                } else {
                    false
                }
            }
            ExprKind::Index(base, _) => match &base.kind {
                ExprKind::Ident(name) => self.lookup_var(name).is_some(),
                _ => false,
            },
            _ => false,
        }
    }

    pub fn resolve_resource_target(
        &mut self,
        expr: &Expr,
        span: Span,
    ) -> Result<ResolvedResource, HlslCompileError> {
        let (inner, outer_nu) = peel_non_uniform(expr);
        if let Some((ty, heap, idx_inner, inner_nu)) = peel_typed_descriptor_heap(inner) {
            if heap == "SamplerDescriptorHeap" && !matches!(ty, Ty::SamplerState { .. }) {
                return Err(self.err(
                    span,
                    "X3000",
                    "SamplerDescriptorHeap can only be cast to SamplerState or SamplerComparisonState",
                ));
            }
            let hval = self.eval_bindless_handle(ty, idx_inner, outer_nu || inner_nu, span)?;
            let r0 = hval.regs[0];
            if let Some((rname, sym_id, slot, rty, nu)) =
                self.bindless_res_sources.get(&r0).cloned()
            {
                self.used_resources.insert(rname);
                return Ok(ResolvedResource {
                    ty: rty,
                    sym_id,
                    slot,
                    rel_reg: Some(r0),
                    tmp_val: Some(hval),
                    non_uniform: outer_nu || nu,
                });
            }
            self.free_val(&hval);
        }
        if let ExprKind::Ident(name) = &inner.kind {
            if let Some(v) = self.lookup_var(name).cloned() {
                if let Some(&r0) = v.regs.first() {
                    if let Some((rname, sym_id, slot, rty, nu)) =
                        self.bindless_res_sources.get(&r0).cloned()
                    {
                        self.used_resources.insert(rname);
                        return Ok(ResolvedResource {
                            ty: rty,
                            sym_id,
                            slot,
                            rel_reg: Some(r0),
                            tmp_val: None,
                            non_uniform: outer_nu || nu,
                        });
                    }
                }
            }
            if let Some(res) = self.lookup_resource(name) {
                self.used_resources.insert(res.name.clone());
                return Ok(ResolvedResource {
                    ty: res.ty,
                    sym_id: res.sym_id,
                    slot: res.slot,
                    rel_reg: None,
                    tmp_val: None,
                    non_uniform: outer_nu,
                });
            }
        } else if let ExprKind::Index(base, idx_expr) = &inner.kind {
            if let ExprKind::Ident(name) = &base.kind {
                if let Some(res) = self.lookup_resource(name) {
                    if let Some(len) = res.array_len {
                        self.used_resources.insert(res.name.clone());
                        let (idx_inner, idx_nu) = peel_non_uniform(idx_expr);
                        if let Some(ci) = eval_const_i64(idx_inner) {
                            if ci < 0 || (ci as usize) >= len {
                                return Err(self.err(
                                    idx_expr.span,
                                    "X3504",
                                    format!(
                                        "resource array index {ci} out of bounds for `{}`[{len}]",
                                        res.name
                                    ),
                                ));
                            }
                            return Ok(ResolvedResource {
                                ty: res.ty,
                                sym_id: res.sym_id,
                                slot: res.slot.saturating_add(ci as u32),
                                rel_reg: None,
                                tmp_val: None,
                                non_uniform: outer_nu || idx_nu,
                            });
                        }
                        let iv = self.eval_expr(idx_inner)?;
                        let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), idx_expr.span)?;
                        self.free_val(&iv);
                        let rel_reg = iu.regs[0];
                        return Ok(ResolvedResource {
                            ty: res.ty,
                            sym_id: res.sym_id,
                            slot: res.slot,
                            rel_reg: Some(rel_reg),
                            tmp_val: Some(iu),
                            non_uniform: outer_nu || idx_nu,
                        });
                    }
                    return Err(self.err(
                        span,
                        "X3000",
                        format!("resource `{}` is not an array", res.name),
                    ));
                }
            }
        }
        Err(self.err(
            span,
            "X3000",
            "method call target must be a declared resource",
        ))
    }

    pub fn try_resolve_resource_array_elem(
        &mut self,
        expr: &Expr,
    ) -> Result<Option<ResolvedResource>, HlslCompileError> {
        let (inner, outer_nu) = peel_non_uniform(expr);
        if let Some((ty, heap, idx_inner, inner_nu)) = peel_typed_descriptor_heap(inner) {
            if heap == "SamplerDescriptorHeap" {
                return Ok(None);
            }
            if matches!(ty, Ty::ConstantBuffer(_)) {
                return Ok(None);
            }
            let hval =
                self.eval_bindless_handle(ty, idx_inner, outer_nu || inner_nu, inner.span)?;
            let r0 = hval.regs[0];
            if let Some((rname, sym_id, slot, rty, nu)) =
                self.bindless_res_sources.get(&r0).cloned()
            {
                self.used_resources.insert(rname);
                return Ok(Some(ResolvedResource {
                    ty: rty,
                    sym_id,
                    slot,
                    rel_reg: Some(r0),
                    tmp_val: Some(hval),
                    non_uniform: outer_nu || nu,
                }));
            }
            self.free_val(&hval);
            return Ok(None);
        }
        match &inner.kind {
            ExprKind::Ident(name) => {
                if let Some(v) = self.lookup_var(name).cloned() {
                    if let Some(&r0) = v.regs.first() {
                        if let Some((rname, sym_id, slot, rty, nu)) =
                            self.bindless_res_sources.get(&r0).cloned()
                        {
                            self.used_resources.insert(rname);
                            return Ok(Some(ResolvedResource {
                                ty: rty,
                                sym_id,
                                slot,
                                rel_reg: Some(r0),
                                tmp_val: None,
                                non_uniform: outer_nu || nu,
                            }));
                        }
                    }
                }
                if let Some(res) = self.lookup_resource(name) {
                    if res.array_len.is_none() {
                        self.used_resources.insert(res.name.clone());
                        return Ok(Some(ResolvedResource {
                            ty: res.ty,
                            sym_id: res.sym_id,
                            slot: res.slot,
                            rel_reg: None,
                            tmp_val: None,
                            non_uniform: outer_nu,
                        }));
                    }
                }
                Ok(None)
            }
            ExprKind::Index(base, idx_expr) => {
                if let ExprKind::Ident(name) = &base.kind {
                    if let Some(res) = self.lookup_resource(name) {
                        if res.array_len.is_some() {
                            return self.resolve_resource_target(expr, idx_expr.span).map(Some);
                        }
                    }
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    fn assign_sm51_sym_ids_and_mode(&mut self) {
        let mut any_nonzero_space = false;
        for (next_cb, &cb_idx) in self.used_cbs.iter().enumerate() {
            let cb = &mut self.cbuffers[cb_idx];
            cb.sym_id = next_cb as u32;
            if cb.space != 0 || cb.array_len.is_some() || cb.unbounded {
                any_nonzero_space = true;
            }
        }
        let mut next_t = 0u32;
        let mut next_s = 0u32;
        let mut next_u = 0u32;
        let res_names: Vec<String> = self.used_resources.iter().cloned().collect();
        for rname in res_names {
            if let Some(res) = self.resources.get_mut(&rname) {
                if res.space != 0 || res.array_len.is_some() || res.unbounded {
                    any_nonzero_space = true;
                }
                match &res.ty {
                    Ty::Texture1D(_)
                    | Ty::Texture1DArray(_)
                    | Ty::Texture2D(_)
                    | Ty::Texture2DArray(_)
                    | Ty::Texture3D(_)
                    | Ty::TextureCube(_)
                    | Ty::TextureCubeArray(_)
                    | Ty::Texture2DMS(_)
                    | Ty::Texture2DMSArray(_)
                    | Ty::Buffer(_)
                    | Ty::StructuredBuffer(_)
                    | Ty::ByteAddressBuffer { rw: false }
                    | Ty::RaytracingAccelerationStructure => {
                        res.sym_id = next_t;
                        next_t += 1;
                    }
                    Ty::SamplerState { .. } => {
                        res.sym_id = next_s;
                        next_s += 1;
                    }
                    Ty::RwTexture1D(_)
                    | Ty::RwTexture1DArray(_)
                    | Ty::RwTexture2D(_)
                    | Ty::RwTexture2DArray(_)
                    | Ty::RwTexture3D(_)
                    | Ty::RwBuffer(_)
                    | Ty::RwStructuredBuffer(_)
                    | Ty::AppendStructuredBuffer(_)
                    | Ty::ConsumeStructuredBuffer(_)
                    | Ty::ByteAddressBuffer { rw: true } => {
                        res.sym_id = next_u;
                        next_u += 1;
                    }
                    _ => {}
                }
            }
        }
        self.sm5.is_sm51 = self.target.is_sm51() || any_nonzero_space;
    }

    fn emit_resource_decls(&mut self) {
        let is_sm51 = self.sm5.is_sm51;
        for &cb_idx in &self.used_cbs.clone() {
            let cb = &self.cbuffers[cb_idx];
            let hi = if cb.unbounded {
                u32::MAX
            } else {
                cb.slot
                    .saturating_add(cb.array_len.unwrap_or(1).max(1) as u32 - 1)
            };
            if is_sm51 {
                self.sm5.emit_decl_words(
                    u32::from(OP_DCL_CONSTANT_BUFFER),
                    &[Op::sm51_decl_range(
                        Reg::ConstantBuffer,
                        cb.sym_id,
                        cb.slot,
                        hi,
                    )],
                    &[cb.vec4_count, cb.space],
                );
            } else {
                self.sm5.emit_decl_words(
                    u32::from(OP_DCL_CONSTANT_BUFFER),
                    &[Op::src_cb(cb.slot, cb.vec4_count, [0, 1, 2, 3])],
                    &[],
                );
            }
        }
        let res_names: Vec<String> = self.used_resources.iter().cloned().collect();
        for rname in res_names {
            let res = self.resources[&rname].clone();
            let hi = if res.unbounded {
                u32::MAX
            } else {
                res.slot
                    .saturating_add(res.array_len.unwrap_or(1).max(1) as u32 - 1)
            };
            match &res.ty {
                Ty::Texture1D(elem)
                | Ty::Texture1DArray(elem)
                | Ty::Texture2D(elem)
                | Ty::Texture2DArray(elem)
                | Ty::Texture3D(elem)
                | Ty::TextureCube(elem)
                | Ty::TextureCubeArray(elem)
                | Ty::Texture2DMS(elem)
                | Ty::Texture2DMSArray(elem)
                | Ty::Buffer(elem) => {
                    let dim_code = match &res.ty {
                        Ty::Buffer(_) => 1u32,
                        Ty::Texture1D(_) => 2,
                        Ty::Texture2D(_) => 3,
                        Ty::Texture2DMS(_) => 4,
                        Ty::Texture3D(_) => 5,
                        Ty::TextureCube(_) => 6,
                        Ty::Texture1DArray(_) => 7,
                        Ty::Texture2DArray(_) => 8,
                        Ty::Texture2DMSArray(_) => 9,
                        Ty::TextureCubeArray(_) => 10,
                        _ => 3,
                    };
                    let (_, ret_word) = sm5_res_ret_info(elem, res.elem_norm);
                    if is_sm51 {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_RESOURCE) | (dim_code << 11),
                            &[Op::sm51_decl_range(Reg::Resource, res.sym_id, res.slot, hi)],
                            &[ret_word, res.space],
                        );
                    } else {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_RESOURCE) | (dim_code << 11),
                            &[Op::res_t(res.slot, [0, 0, 0, 0]).with_swizzle_raw_0()],
                            &[ret_word],
                        );
                    }
                }
                Ty::RaytracingAccelerationStructure => {
                    let dim_code = crate::dxbc::SM5_RES_DIM_ACCELERATION_STRUCTURE;
                    if is_sm51 {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_RESOURCE) | (dim_code << 11),
                            &[Op::sm51_decl_range(Reg::Resource, res.sym_id, res.slot, hi)],
                            &[0, res.space],
                        );
                    } else {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_RESOURCE) | (dim_code << 11),
                            &[Op::res_t(res.slot, [0, 0, 0, 0]).with_swizzle_raw_0()],
                            &[0],
                        );
                    }
                }
                Ty::RwTexture1D(elem)
                | Ty::RwTexture1DArray(elem)
                | Ty::RwTexture2D(elem)
                | Ty::RwTexture2DArray(elem)
                | Ty::RwTexture3D(elem)
                | Ty::RwBuffer(elem) => {
                    let dim_code = rw_tex_info(&res.ty).map(|(_, _, d, _)| d).unwrap_or(1);
                    let (_, ret_word) = sm5_res_ret_info(elem, res.elem_norm);
                    // D3D11_SB_GLOBALLY_COHERENT_ACCESS = (1 << 16)
                    let coh_flag = if res.globally_coherent { 1u32 << 16 } else { 0 };
                    if is_sm51 {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_UAV_TYPED) | (dim_code << 11) | coh_flag,
                            &[Op::sm51_decl_range(Reg::Uav, res.sym_id, res.slot, hi)],
                            &[ret_word, res.space],
                        );
                    } else {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_UAV_TYPED) | (dim_code << 11) | coh_flag,
                            &[Op::res_u_dst(res.slot, 0)],
                            &[ret_word],
                        );
                    }
                }
                Ty::SamplerState { comparison } => {
                    let extra = if *comparison { 1 << 11 } else { 0 };
                    if is_sm51 {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_SAMPLER) | extra,
                            &[Op::sm51_decl_range(Reg::Sampler, res.sym_id, res.slot, hi)],
                            &[res.space],
                        );
                    } else {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_SAMPLER) | extra,
                            &[Op::sampler(res.slot)],
                            &[],
                        );
                    }
                }
                Ty::StructuredBuffer(elem_ty) => {
                    let stride = self.byte_size_for(elem_ty).max(2);
                    if is_sm51 {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_RESOURCE_STRUCTURED),
                            &[Op::sm51_decl_range(Reg::Resource, res.sym_id, res.slot, hi)],
                            &[stride, res.space],
                        );
                    } else {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_RESOURCE_STRUCTURED),
                            &[Op::res_t(res.slot, [0, 0, 0, 0]).with_swizzle_raw_0()],
                            &[stride],
                        );
                    }
                }
                Ty::RwStructuredBuffer(elem_ty)
                | Ty::AppendStructuredBuffer(elem_ty)
                | Ty::ConsumeStructuredBuffer(elem_ty) => {
                    let stride = self.byte_size_for(elem_ty).max(2);
                    let coh_flag = if res.globally_coherent { 1u32 << 16 } else { 0 };
                    if is_sm51 {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_UAV_STRUCTURED) | coh_flag,
                            &[Op::sm51_decl_range(Reg::Uav, res.sym_id, res.slot, hi)],
                            &[stride, res.space],
                        );
                    } else {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_UAV_STRUCTURED) | coh_flag,
                            &[Op::res_u_dst(res.slot, 0)],
                            &[stride],
                        );
                    }
                }
                Ty::ByteAddressBuffer { rw: false } => {
                    if is_sm51 {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_RESOURCE_RAW),
                            &[Op::sm51_decl_range(Reg::Resource, res.sym_id, res.slot, hi)],
                            &[res.space],
                        );
                    } else {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_RESOURCE_RAW),
                            &[Op::res_t(res.slot, [0, 0, 0, 0]).with_swizzle_raw_0()],
                            &[],
                        );
                    }
                }
                Ty::ByteAddressBuffer { rw: true } => {
                    let coh_flag = if res.globally_coherent { 1u32 << 16 } else { 0 };
                    if is_sm51 {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_UAV_RAW) | coh_flag,
                            &[Op::sm51_decl_range(Reg::Uav, res.sym_id, res.slot, hi)],
                            &[res.space],
                        );
                    } else {
                        self.sm5.emit_decl_words(
                            u32::from(OP_DCL_UAV_RAW) | coh_flag,
                            &[Op::res_u_dst(res.slot, 0)],
                            &[],
                        );
                    }
                }
                _ => {}
            }
        }
        let tgsm_names: Vec<String> = self.used_tgsms.iter().cloned().collect();
        for gname in tgsm_names {
            let tg = &self.tgsms[&gname];
            self.sm5.emit_decl_words(
                u32::from(OP_DCL_TGSM_STRUCTURED),
                &[Op::res_g_dst(tg.slot, 0)],
                &[tg.stride_bytes, tg.count],
            );
        }
    }

    pub fn lookup_var(&self, name: &str) -> Option<&Val> {
        for sc in self.scopes.iter().rev() {
            if let Some(v) = sc.get(name) {
                return Some(v);
            }
        }
        None
    }

    fn active_this_ctx(&self) -> Option<(usize, &str, bool)> {
        let ctx = self.inline_stack.last()?;
        Some((
            ctx.this_scope_idx?,
            ctx.this_struct.as_deref()?,
            ctx.this_is_const,
        ))
    }

    fn lookup_var_in_current_scope(&self, name: &str) -> Option<&Val> {
        if let Some((scope_idx, _, _)) = self.active_this_ctx() {
            for sc in self.scopes[scope_idx..].iter().rev() {
                if let Some(v) = sc.get(name) {
                    return Some(v);
                }
            }
            return None;
        }
        self.lookup_var(name)
    }

    fn lookup_this_field(&self, name: &str) -> Option<(Val, bool)> {
        let ctx = self.inline_stack.last()?;
        let this_struct = ctx.this_struct.as_deref()?;
        let scope_idx = ctx.this_scope_idx?;
        for sc in self.scopes[scope_idx..].iter().rev() {
            if sc.contains_key(name) {
                return None;
            }
        }
        let this_val = self.scopes.get(scope_idx)?.get("this")?;
        let ranges = self.struct_field_reg_ranges(this_struct);
        let (fty, sr, er) = ranges.get(name)?.clone();
        Some((
            Val {
                ty: fty,
                regs: this_val.regs[sr..er].to_vec(),
            },
            ctx.this_is_const,
        ))
    }

    fn resolve_struct_method_exact(
        &self,
        struct_name: &str,
        method: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<Option<(String, FunctionDecl)>, HlslCompileError> {
        let mut cur = Some(struct_name);
        let mut saw_name = false;
        let mut depth = 0usize;
        while let Some(sname) = cur {
            depth += 1;
            if depth > 64 {
                break;
            }
            if let Some(overloads) = self.struct_methods.get(sname).and_then(|m| m.get(method)) {
                saw_name = true;
                let arity_matches: Vec<&FunctionDecl> = overloads
                    .iter()
                    .filter(|f| f.params.len() == args.len())
                    .collect();
                if !arity_matches.is_empty() {
                    if arity_matches.len() == 1 {
                        return Ok(Some((sname.to_owned(), arity_matches[0].clone())));
                    }
                    let arg_tys: Vec<Option<Ty>> =
                        args.iter().map(|a| self.infer_expr_ty(a)).collect();
                    let mut best: Option<(u32, usize)> = None;
                    for (idx, cand) in arity_matches.iter().enumerate() {
                        let mut total = 0u32;
                        let mut compatible = true;
                        for (p, aty) in cand.params.iter().zip(arg_tys.iter()) {
                            match aty {
                                Some(t) => match score_overload_arg(t, &p.ty, p.dir) {
                                    Some(s) => total = total.saturating_add(s),
                                    None => {
                                        compatible = false;
                                        break;
                                    }
                                },
                                None => total = total.saturating_add(6),
                            }
                        }
                        if compatible && best.map_or(true, |(best_s, _)| total < best_s) {
                            best = Some((total, idx));
                        }
                    }
                    if let Some((_, idx)) = best {
                        return Ok(Some((sname.to_owned(), arity_matches[idx].clone())));
                    }
                    return Err(self.err(
                        span,
                        "X3017",
                        format!("no matching overload found for method `{struct_name}.{method}`"),
                    ));
                }
            }
            cur = self.struct_parents.get(sname).map(String::as_str);
        }
        if saw_name {
            return Err(self.err(
                span,
                "X3013",
                format!(
                    "no overload of `{struct_name}.{method}` takes {} argument(s)",
                    args.len()
                ),
            ));
        }
        Ok(None)
    }

    fn find_struct_method_any(
        &self,
        struct_name: &str,
        method: &str,
        arity: usize,
    ) -> Option<(String, FunctionDecl)> {
        let mut cur = Some(struct_name);
        let mut depth = 0usize;
        while let Some(sname) = cur {
            depth += 1;
            if depth > 64 {
                break;
            }
            if let Some(overloads) = self.struct_methods.get(sname).and_then(|m| m.get(method)) {
                if let Some(f) = overloads.iter().find(|f| f.params.len() == arity) {
                    return Some((sname.to_owned(), f.clone()));
                }
            }
            cur = self.struct_parents.get(sname).map(String::as_str);
        }
        None
    }

    pub(crate) fn try_infer_struct_ty(&self, expr: &Expr) -> Option<String> {
        match self.infer_expr_ty(expr)? {
            Ty::Struct(sname) => Some(sname),
            _ => None,
        }
    }

    fn struct_has_field(&self, struct_name: &str, field: &str) -> bool {
        self.structs
            .get(struct_name)
            .is_some_and(|sd| sd.fields.iter().any(|f| f.name == field))
    }

    fn method_mutates_this(
        &self,
        struct_name: &str,
        func: &FunctionDecl,
        visited: &mut BTreeSet<(String, String, usize)>,
    ) -> bool {
        if func.is_const_method || func.is_static_method {
            return false;
        }
        if !visited.insert((struct_name.to_owned(), func.name.clone(), func.params.len())) {
            return false;
        }
        let mut shadowed: BTreeSet<String> = func.params.iter().map(|p| p.name.clone()).collect();
        self.stmts_mutate_this(struct_name, &func.body, &mut shadowed, visited)
    }

    fn stmts_mutate_this(
        &self,
        struct_name: &str,
        stmts: &[Stmt],
        shadowed: &mut BTreeSet<String>,
        visited: &mut BTreeSet<(String, String, usize)>,
    ) -> bool {
        for s in stmts {
            if self.stmt_mutates_this(struct_name, s, shadowed, visited) {
                return true;
            }
        }
        false
    }

    fn stmt_mutates_this(
        &self,
        struct_name: &str,
        stmt: &Stmt,
        shadowed: &mut BTreeSet<String>,
        visited: &mut BTreeSet<(String, String, usize)>,
    ) -> bool {
        match stmt {
            Stmt::Block(body) => {
                let mut inner = shadowed.clone();
                self.stmts_mutate_this(struct_name, body, &mut inner, visited)
            }
            Stmt::VarDecl { items, .. } => {
                for it in items {
                    if let Some(init) = &it.init {
                        if self.expr_mutates_this(struct_name, init, shadowed, visited) {
                            return true;
                        }
                    }
                    shadowed.insert(it.name.clone());
                }
                false
            }
            Stmt::Expr(e) | Stmt::Return(Some(e), _) => {
                self.expr_mutates_this(struct_name, e, shadowed, visited)
            }
            Stmt::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                self.expr_mutates_this(struct_name, cond, shadowed, visited)
                    || self.stmt_mutates_this(struct_name, then_br, shadowed, visited)
                    || else_br.as_ref().is_some_and(|eb| {
                        self.stmt_mutates_this(struct_name, eb, shadowed, visited)
                    })
            }
            Stmt::For {
                init,
                cond,
                step,
                body,
                ..
            } => {
                let mut inner = shadowed.clone();
                let init_m = match init {
                    ForInit::Empty => false,
                    ForInit::Expr(e) => self.expr_mutates_this(struct_name, e, &inner, visited),
                    ForInit::VarDecl { items, .. } => {
                        let mut m = false;
                        for it in items {
                            if let Some(ie) = &it.init {
                                if self.expr_mutates_this(struct_name, ie, &inner, visited) {
                                    m = true;
                                }
                            }
                            inner.insert(it.name.clone());
                        }
                        m
                    }
                };
                init_m
                    || cond
                        .as_ref()
                        .is_some_and(|c| self.expr_mutates_this(struct_name, c, &inner, visited))
                    || step
                        .as_ref()
                        .is_some_and(|st| self.expr_mutates_this(struct_name, st, &inner, visited))
                    || self.stmt_mutates_this(struct_name, body, &mut inner, visited)
            }
            Stmt::While { cond, body, .. } | Stmt::DoWhile { body, cond, .. } => {
                self.expr_mutates_this(struct_name, cond, shadowed, visited)
                    || self.stmt_mutates_this(struct_name, body, shadowed, visited)
            }
            Stmt::Switch { expr, cases, .. } => {
                self.expr_mutates_this(struct_name, expr, shadowed, visited)
                    || cases.iter().any(|(_, stmts)| {
                        let mut inner = shadowed.clone();
                        self.stmts_mutate_this(struct_name, stmts, &mut inner, visited)
                    })
            }
            Stmt::Return(None, _)
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Discard(_)
            | Stmt::Empty => false,
        }
    }

    fn lvalue_targets_this(
        &self,
        struct_name: &str,
        expr: &Expr,
        shadowed: &BTreeSet<String>,
    ) -> bool {
        match &expr.kind {
            ExprKind::Ident(n) => {
                n == "this" || (!shadowed.contains(n) && self.struct_has_field(struct_name, n))
            }
            ExprKind::Member(base, _) | ExprKind::Index(base, _) => {
                self.lvalue_targets_this(struct_name, base, shadowed)
            }
            _ => false,
        }
    }

    fn expr_mutates_this(
        &self,
        struct_name: &str,
        expr: &Expr,
        shadowed: &BTreeSet<String>,
        visited: &mut BTreeSet<(String, String, usize)>,
    ) -> bool {
        match &expr.kind {
            ExprKind::Assign(_, lhs, rhs) => {
                self.lvalue_targets_this(struct_name, lhs, shadowed)
                    || self.expr_mutates_this(struct_name, rhs, shadowed, visited)
            }
            ExprKind::Unary(
                UnaryOp::PreInc | UnaryOp::PreDec | UnaryOp::PostInc | UnaryOp::PostDec,
                inner,
            ) => {
                self.lvalue_targets_this(struct_name, inner, shadowed)
                    || self.expr_mutates_this(struct_name, inner, shadowed, visited)
            }
            ExprKind::Unary(_, inner) | ExprKind::Cast(_, inner) | ExprKind::Member(inner, _) => {
                self.expr_mutates_this(struct_name, inner, shadowed, visited)
            }
            ExprKind::Binary(_, a, b) | ExprKind::Index(a, b) => {
                self.expr_mutates_this(struct_name, a, shadowed, visited)
                    || self.expr_mutates_this(struct_name, b, shadowed, visited)
            }
            ExprKind::Ternary(a, b, c) => {
                self.expr_mutates_this(struct_name, a, shadowed, visited)
                    || self.expr_mutates_this(struct_name, b, shadowed, visited)
                    || self.expr_mutates_this(struct_name, c, shadowed, visited)
            }
            ExprKind::Construct(_, args) | ExprKind::InitList(args) | ExprKind::Comma(args) => args
                .iter()
                .any(|a| self.expr_mutates_this(struct_name, a, shadowed, visited)),
            ExprKind::Call(name, args) => {
                if let Some((owner, m)) = self.find_struct_method_any(struct_name, name, args.len())
                {
                    if self.method_mutates_this(&owner, &m, visited) {
                        return true;
                    }
                    if m.params.iter().zip(args.iter()).any(|(p, a)| {
                        matches!(p.dir, ParamDir::Out | ParamDir::InOut)
                            && self.lvalue_targets_this(struct_name, a, shadowed)
                    }) {
                        return true;
                    }
                } else if let Some(ov) = self.functions.get(name) {
                    if ov.iter().any(|f| {
                        f.params.len() == args.len()
                            && f.params.iter().zip(args.iter()).any(|(p, a)| {
                                matches!(p.dir, ParamDir::Out | ParamDir::InOut)
                                    && self.lvalue_targets_this(struct_name, a, shadowed)
                            })
                    }) {
                        return true;
                    }
                }
                args.iter()
                    .any(|a| self.expr_mutates_this(struct_name, a, shadowed, visited))
            }
            ExprKind::MethodCall(obj, method, args) => {
                if self.lvalue_targets_this(struct_name, obj, shadowed) {
                    if matches!(&obj.kind, ExprKind::Ident(n) if n == "this") {
                        if let Some((owner, m)) =
                            self.find_struct_method_any(struct_name, method, args.len())
                        {
                            if self.method_mutates_this(&owner, &m, visited) {
                                return true;
                            }
                        }
                    } else if let Some(Ty::Struct(fsn)) = self.infer_expr_ty(obj) {
                        if let Some((owner, m)) =
                            self.find_struct_method_any(&fsn, method, args.len())
                        {
                            if self.method_mutates_this(&owner, &m, visited) {
                                return true;
                            }
                        }
                    }
                }
                self.expr_mutates_this(struct_name, obj, shadowed, visited)
                    || args
                        .iter()
                        .any(|a| self.expr_mutates_this(struct_name, a, shadowed, visited))
            }
            ExprKind::TemplatedMethodCall(obj, _, _, args) => {
                self.expr_mutates_this(struct_name, obj, shadowed, visited)
                    || args
                        .iter()
                        .any(|a| self.expr_mutates_this(struct_name, a, shadowed, visited))
            }
            _ => false,
        }
    }

    pub fn insert_var(&mut self, name: String, val: Val) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name, val);
        }
    }

    pub fn replace_var(&mut self, name: &str, val: Val) {
        let mut old = None;
        for sc in self.scopes.iter_mut().rev() {
            if let Some(slot) = sc.get_mut(name) {
                old = Some(std::mem::replace(slot, val));
                break;
            }
        }
        if let Some(prev) = old {
            self.free_val(&prev);
        }
    }

    fn eval_swizzle_or_field(
        &mut self,
        val: &Val,
        field: &str,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        let lanes = parse_swizzle_str(field).ok_or_else(|| {
            self.err(
                span,
                "X3018",
                format!("invalid swizzle or field `{field}` on non-struct ConstantBuffer"),
            )
        })?;
        let s = val.ty.scalar_kind().ok_or_else(|| {
            self.err(
                span,
                "X3018",
                format!("cannot swizzle field `{field}` on this ConstantBuffer type"),
            )
        })?;
        let out_ty = if lanes.len() == 1 {
            Ty::Scalar(s)
        } else {
            Ty::Vec(s, lanes.len() as u8)
        };
        let dst = self.alloc_temp();
        let swz = swizzle_4(&lanes);
        self.sm5.emit_body(
            OP_MOV,
            false,
            false,
            &[
                Op::dst_r(dst, ty_mask(&out_ty)),
                Op::src_r(val.regs[0], swz),
            ],
        );
        Ok(Val {
            ty: out_ty,
            regs: vec![dst],
        })
    }

    pub fn lookup_resource(&self, name: &str) -> Option<ResourceInfo> {
        for sc in self.resource_scopes.iter().rev() {
            if let Some(canon) = sc.get(name) {
                return self.resources.get(canon).cloned();
            }
        }
        self.resources.get(name).cloned()
    }

    pub fn insert_resource_alias(&mut self, name: String, canonical_name: String) {
        if let Some(top) = self.resource_scopes.last_mut() {
            top.insert(name, canonical_name);
        }
    }

    pub fn push_scope(&mut self) {
        self.scopes.push(BTreeMap::new());
        self.resource_scopes.push(BTreeMap::new());
    }

    pub fn pop_scope(&mut self) {
        self.resource_scopes.pop();
        if let Some(top) = self.scopes.pop() {
            for (_, v) in top {
                self.free_val(&v);
            }
        }
    }

    pub fn copy_val(&mut self, src: &Val) -> Val {
        if matches!(
            src.ty,
            Ty::RayQuery(_) | Ty::RaytracingAccelerationStructure
        ) {
            return src.clone();
        }
        let regs = self.alloc_temps_for(&src.ty);
        for (&d, &s) in regs.iter().zip(src.regs.iter()) {
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(d, 0xF), Op::src_r(s, [0, 1, 2, 3])],
            );
        }
        if matches!(src.ty, Ty::SamplerState { .. }) {
            if let (Some(&s0), Some(&d0)) = (src.regs.first(), regs.first()) {
                if let Some(info) = self.sampler_dyn_sources.get(&s0).cloned() {
                    self.sampler_dyn_sources.insert(d0, info);
                }
            }
        }
        if src.ty.is_handle_resource() {
            if let (Some(&s0), Some(&d0)) = (src.regs.first(), regs.first()) {
                if let Some(info) = self.bindless_res_sources.get(&s0).cloned() {
                    self.bindless_res_sources.insert(d0, info);
                }
                if let Some(info) = self.bindless_cb_sources.get(&s0).cloned() {
                    self.bindless_cb_sources.insert(d0, info);
                }
            }
        }
        Val {
            ty: src.ty.clone(),
            regs,
        }
    }

    pub fn make_zero_val(&mut self, ty: &Ty) -> Val {
        let regs = self.alloc_temps_for(ty);
        for &r in &regs {
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(r, 0xF), Op::imm4([0, 0, 0, 0])],
            );
        }
        Val {
            ty: ty.clone(),
            regs,
        }
    }

    pub fn cast_val(
        &mut self,
        val: &Val,
        target_ty: &Ty,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        if &val.ty == target_ty {
            return Ok(self.copy_val(val));
        }
        match (&val.ty, target_ty) {
            // Matrix <-> Matrix (possibly differing row_major flag or larger -> smaller truncation)
            (
                Ty::Mat {
                    elem: es,
                    rows: er,
                    cols: ec,
                    ..
                },
                Ty::Mat {
                    elem: ts,
                    rows: tr,
                    cols: tc,
                    ..
                },
            ) if er >= tr && ec >= tc => {
                let mut out_regs = Vec::with_capacity(usize::from(*tr));
                for r in 0..usize::from(*tr) {
                    let dst = self.alloc_temp();
                    self.convert_reg_vec(*es, val.regs[r], *ts, dst, *tc, span)?;
                    out_regs.push(dst);
                }
                Ok(Val {
                    ty: Ty::Mat {
                        elem: *ts,
                        rows: *tr,
                        cols: *tc,
                        row_major: true,
                    },
                    regs: out_regs,
                })
            }
            // Scalar -> Matrix broadcast (HLSL fills every element with the scalar)
            (
                Ty::Scalar(es),
                Ty::Mat {
                    elem: ts,
                    rows: tr,
                    cols: tc,
                    row_major,
                },
            ) => {
                let tmp = self.alloc_temp();
                self.convert_reg_vec(*es, val.regs[0], *ts, tmp, 1, span)?;
                let mask = ((1u32 << u32::from(*tc)) - 1) as u8;
                let mut out_regs = Vec::with_capacity(usize::from(*tr));
                for _ in 0..usize::from(*tr) {
                    let dst = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(dst, mask), Op::src_r(tmp, [0, 0, 0, 0])],
                    );
                    out_regs.push(dst);
                }
                self.free_regs(&[tmp]);
                Ok(Val {
                    ty: Ty::Mat {
                        elem: *ts,
                        rows: *tr,
                        cols: *tc,
                        row_major: *row_major,
                    },
                    regs: out_regs,
                })
            }
            // Scalar -> Vector broadcast
            (Ty::Scalar(es), Ty::Vec(ts, n)) if is_64bit_scalar(*es) || is_64bit_scalar(*ts) => {
                let tmp = self.alloc_temp();
                self.convert_scalar_to_temp(*es, val.regs[0], 0, *ts, tmp, 0, span)?;
                let out_regs = self.alloc_temps_for(target_ty);
                for lane in 0..*n {
                    let dr = out_regs[usize::from(lane / 2)];
                    let dl = (lane % 2) * if is_64bit_scalar(*ts) { 2 } else { 0 };
                    if is_64bit_scalar(*ts) {
                        self.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[Op::dst_r(dr, 0x3 << dl), Op::src_r(tmp, [0, 1, 0, 1])],
                        );
                    } else {
                        self.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[
                                Op::dst_r(out_regs[0], 1 << lane),
                                Op::src_r(tmp, [0, 0, 0, 0]),
                            ],
                        );
                    }
                }
                self.free_regs(&[tmp]);
                Ok(Val {
                    ty: target_ty.clone(),
                    regs: out_regs,
                })
            }
            (Ty::Scalar(es), Ty::Vec(ts, n)) => {
                let dst = self.alloc_temp();
                let tmp = self.alloc_temp();
                self.convert_reg_vec(*es, val.regs[0], *ts, tmp, 1, span)?;
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, ((1u32 << (*n as u32)) - 1) as u8),
                        Op::src_r(tmp, [0, 0, 0, 0]),
                    ],
                );
                self.free_regs(&[tmp]);
                Ok(Val {
                    ty: target_ty.clone(),
                    regs: vec![dst],
                })
            }
            // Vector -> Scalar or narrower/equal Vector (64-bit aware)
            (Ty::Vec(es, _), Ty::Scalar(ts)) if is_64bit_scalar(*es) || is_64bit_scalar(*ts) => {
                let dst = self.alloc_temp();
                self.convert_scalar_to_temp(*es, val.regs[0], 0, *ts, dst, 0, span)?;
                Ok(Val {
                    ty: target_ty.clone(),
                    regs: vec![dst],
                })
            }
            (Ty::Vec(es, en), Ty::Scalar(ts)) => {
                let dst = self.alloc_temp();
                let _ = en;
                self.convert_reg_vec(*es, val.regs[0], *ts, dst, 1, span)?;
                Ok(Val {
                    ty: target_ty.clone(),
                    regs: vec![dst],
                })
            }
            (Ty::Vec(es, en), Ty::Vec(ts, tn))
                if en >= tn && (is_64bit_scalar(*es) || is_64bit_scalar(*ts)) =>
            {
                let out_regs = self.alloc_temps_for(target_ty);
                for lane in 0..*tn {
                    let sr = if is_64bit_scalar(*es) {
                        val.regs[usize::from(lane / 2)]
                    } else {
                        val.regs[0]
                    };
                    let sl = if is_64bit_scalar(*es) { lane % 2 } else { lane };
                    let dr = if is_64bit_scalar(*ts) {
                        out_regs[usize::from(lane / 2)]
                    } else {
                        out_regs[0]
                    };
                    let dl = if is_64bit_scalar(*ts) { lane % 2 } else { lane };
                    self.convert_scalar_to_temp(*es, sr, sl, *ts, dr, dl, span)?;
                }
                Ok(Val {
                    ty: target_ty.clone(),
                    regs: out_regs,
                })
            }
            (Ty::Vec(es, en), Ty::Vec(ts, tn)) if en >= tn => {
                let dst = self.alloc_temp();
                self.convert_reg_vec(*es, val.regs[0], *ts, dst, *tn, span)?;
                Ok(Val {
                    ty: target_ty.clone(),
                    regs: vec![dst],
                })
            }
            (Ty::Scalar(es), Ty::Scalar(ts)) if is_64bit_scalar(*es) || is_64bit_scalar(*ts) => {
                let dst = self.alloc_temp();
                self.convert_scalar_to_temp(*es, val.regs[0], 0, *ts, dst, 0, span)?;
                Ok(Val {
                    ty: target_ty.clone(),
                    regs: vec![dst],
                })
            }
            (Ty::Scalar(es), Ty::Scalar(ts)) => {
                let dst = self.alloc_temp();
                self.convert_reg_vec(*es, val.regs[0], *ts, dst, 1, span)?;
                Ok(Val {
                    ty: target_ty.clone(),
                    regs: vec![dst],
                })
            }
            (Ty::Struct(a), Ty::Struct(b)) if a == b => Ok(self.copy_val(val)),
            _ => Err(self.err(
                span,
                "X3017",
                format!("cannot convert {:?} to {:?}", val.ty, target_ty),
            )),
        }
    }

    /// Converts a single scalar lane (32-bit or 64-bit) from `(src_r, src_lane)` into
    /// `(dst_r, dst_lane)`. For 64-bit types, lane 0 occupies `.xy` and lane 1 occupies `.zw`.
    #[allow(clippy::too_many_arguments)]
    fn convert_scalar_to_temp(
        &mut self,
        from_s: ScalarTy,
        src_r: u32,
        src_lane: u8,
        to_s: ScalarTy,
        dst_r: u32,
        dst_lane: u8,
        span: Span,
    ) -> Result<(), HlslCompileError> {
        let from_64 = is_64bit_scalar(from_s);
        let to_64 = is_64bit_scalar(to_s);
        let src_base = if from_64 { src_lane * 2 } else { src_lane };
        let dst_mask = if to_64 {
            0x3u8 << (dst_lane * 2)
        } else {
            1u8 << dst_lane
        };
        let src_swz64 = [src_base, src_base + 1, 0, 1];
        let src_swz32 = [src_base; 4];

        if from_s == to_s {
            let swz = if from_64 {
                if dst_lane == 1 {
                    [0, 1, src_base, src_base + 1]
                } else {
                    src_swz64
                }
            } else {
                src_swz32
            };
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst_r, dst_mask), Op::src_r(src_r, swz)],
            );
            return Ok(());
        }

        if !from_64 && !to_64 {
            let s_tmp = self.alloc_temp();
            let d_tmp = self.alloc_temp();
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(s_tmp, 0x1), Op::src_r(src_r, src_swz32)],
            );
            self.convert_reg_vec(from_s, s_tmp, to_s, d_tmp, 1, span)?;
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst_r, dst_mask), Op::src_r(d_tmp, [0; 4])],
            );
            self.free_regs(&[s_tmp, d_tmp]);
            return Ok(());
        }

        // Normalize into lane 0 of temporary registers so 64-bit extension opcodes always
        // use `.x`/`.xy` cleanly for both input and output regardless of `src_lane`/`dst_lane`.
        let s_tmp = self.alloc_temp();
        if from_64 {
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(s_tmp, 0x3), Op::src_r(src_r, src_swz64)],
            );
        } else {
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(s_tmp, 0x1), Op::src_r(src_r, src_swz32)],
            );
        }
        let d_tmp = self.alloc_temp();
        let emit_u2 = |sm5: &mut Sm5Builder, op: u16, d: u32, dmask: u8, s: u32| {
            sm5.emit_body(
                op,
                false,
                false,
                &[Op::dst_r(d, dmask), Op::src_r(s, [0, 1, 2, 3])],
            );
        };

        let eff_from = match from_s {
            ScalarTy::Int16 => ScalarTy::Int,
            ScalarTy::Uint16 => ScalarTy::Uint,
            ScalarTy::Float16 => ScalarTy::Float,
            other => other,
        };
        let eff_to = match to_s {
            ScalarTy::Int16 => ScalarTy::Int,
            ScalarTy::Uint16 => ScalarTy::Uint,
            ScalarTy::Float16 => ScalarTy::Float,
            other => other,
        };
        match (eff_from, eff_to) {
            // 64-bit integer <-> 64-bit integer (same width bit-preserving)
            (ScalarTy::Int64, ScalarTy::Uint64) | (ScalarTy::Uint64, ScalarTy::Int64) => {
                emit_u2(&mut self.sm5, OP_MOV, d_tmp, 0x3, s_tmp);
            }
            // 32-bit -> 64-bit float
            (ScalarTy::Float, ScalarTy::Double) => {
                emit_u2(&mut self.sm5, SM5_OP_F32_TO_F64, d_tmp, 0x3, s_tmp);
            }
            (ScalarTy::Int, ScalarTy::Double) => {
                emit_u2(&mut self.sm5, SM5_OP_I32_TO_F64, d_tmp, 0x3, s_tmp);
            }
            (ScalarTy::Uint, ScalarTy::Double) => {
                emit_u2(&mut self.sm5, SM5_OP_U32_TO_F64, d_tmp, 0x3, s_tmp);
            }
            (ScalarTy::Bool, ScalarTy::Double) => {
                let u_tmp = self.alloc_temp();
                self.sm5.emit_body(
                    OP_MOVC,
                    false,
                    false,
                    &[
                        Op::dst_r(u_tmp, 0x1),
                        Op::src_r(s_tmp, [0; 4]),
                        Op::imm1(1),
                        Op::imm1(0),
                    ],
                );
                emit_u2(&mut self.sm5, SM5_OP_U32_TO_F64, d_tmp, 0x3, u_tmp);
                self.free_regs(&[u_tmp]);
            }
            // 64-bit float -> 32-bit
            (ScalarTy::Double, ScalarTy::Float) => {
                emit_u2(&mut self.sm5, SM5_OP_F64_TO_F32, d_tmp, 0x1, s_tmp);
            }
            (ScalarTy::Double, ScalarTy::Int) => {
                emit_u2(&mut self.sm5, SM5_OP_F64_TO_I32, d_tmp, 0x1, s_tmp);
            }
            (ScalarTy::Double, ScalarTy::Uint) => {
                emit_u2(&mut self.sm5, SM5_OP_F64_TO_U32, d_tmp, 0x1, s_tmp);
            }
            (ScalarTy::Double, ScalarTy::Bool) => {
                emit_u2(&mut self.sm5, SM5_OP_F64_NE_ZERO, d_tmp, 0x1, s_tmp);
            }
            // 64-bit float <-> 64-bit integer
            (ScalarTy::Double, ScalarTy::Int64) => {
                emit_u2(&mut self.sm5, SM5_OP_F64_TO_I64, d_tmp, 0x3, s_tmp);
            }
            (ScalarTy::Double, ScalarTy::Uint64) => {
                emit_u2(&mut self.sm5, SM5_OP_F64_TO_U64, d_tmp, 0x3, s_tmp);
            }
            (ScalarTy::Int64, ScalarTy::Double) => {
                emit_u2(&mut self.sm5, SM5_OP_I64_TO_F64, d_tmp, 0x3, s_tmp);
            }
            (ScalarTy::Uint64, ScalarTy::Double) => {
                emit_u2(&mut self.sm5, SM5_OP_U64_TO_F64, d_tmp, 0x3, s_tmp);
            }
            // 32-bit <-> 64-bit integer
            (ScalarTy::Int, ScalarTy::Int64 | ScalarTy::Uint64) => {
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(d_tmp, 0x1), Op::src_r(s_tmp, [0; 4])],
                );
                self.sm5.emit_body(
                    OP_ISHR,
                    false,
                    false,
                    &[
                        Op::dst_r(d_tmp, 0x2),
                        Op::src_r(s_tmp, [0; 4]),
                        Op::imm1(31),
                    ],
                );
            }
            (ScalarTy::Uint, ScalarTy::Int64 | ScalarTy::Uint64) => {
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(d_tmp, 0x1), Op::src_r(s_tmp, [0; 4])],
                );
                self.sm5
                    .emit_body(OP_MOV, false, false, &[Op::dst_r(d_tmp, 0x2), Op::imm1(0)]);
            }
            (ScalarTy::Bool, ScalarTy::Int64 | ScalarTy::Uint64) => {
                self.sm5.emit_body(
                    OP_MOVC,
                    false,
                    false,
                    &[
                        Op::dst_r(d_tmp, 0x1),
                        Op::src_r(s_tmp, [0; 4]),
                        Op::imm1(1),
                        Op::imm1(0),
                    ],
                );
                self.sm5
                    .emit_body(OP_MOV, false, false, &[Op::dst_r(d_tmp, 0x2), Op::imm1(0)]);
            }
            (ScalarTy::Float, ScalarTy::Int64) => {
                emit_u2(&mut self.sm5, SM5_OP_F32_TO_I64, d_tmp, 0x3, s_tmp);
            }
            (ScalarTy::Float, ScalarTy::Uint64) => {
                emit_u2(&mut self.sm5, SM5_OP_F32_TO_U64, d_tmp, 0x3, s_tmp);
            }
            (ScalarTy::Int64 | ScalarTy::Uint64, ScalarTy::Int | ScalarTy::Uint) => {
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(d_tmp, 0x1), Op::src_r(s_tmp, [0; 4])],
                );
            }
            (ScalarTy::Int64 | ScalarTy::Uint64, ScalarTy::Bool) => {
                let or_t = self.alloc_temp();
                self.sm5.emit_body(
                    OP_OR,
                    false,
                    false,
                    &[
                        Op::dst_r(or_t, 0x1),
                        Op::src_r(s_tmp, [0; 4]),
                        Op::src_r(s_tmp, [1; 4]),
                    ],
                );
                self.sm5.emit_body(
                    OP_INE,
                    false,
                    false,
                    &[Op::dst_r(d_tmp, 0x1), Op::src_r(or_t, [0; 4]), Op::imm1(0)],
                );
                self.free_regs(&[or_t]);
            }
            (ScalarTy::Int64, ScalarTy::Float) => {
                emit_u2(&mut self.sm5, SM5_OP_I64_TO_F32, d_tmp, 0x1, s_tmp);
            }
            (ScalarTy::Uint64, ScalarTy::Float) => {
                emit_u2(&mut self.sm5, SM5_OP_U64_TO_F32, d_tmp, 0x1, s_tmp);
            }
            _ => {
                self.free_regs(&[s_tmp, d_tmp]);
                return Err(self.err(
                    span,
                    "X3017",
                    format!("cannot convert {from_s:?} to {to_s:?}"),
                ));
            }
        }

        if to_64 {
            let swz = if dst_lane == 1 {
                [0, 1, 0, 1]
            } else {
                [0, 1, 2, 3]
            };
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst_r, dst_mask), Op::src_r(d_tmp, swz)],
            );
        } else {
            if to_s == ScalarTy::Uint16 {
                self.sm5.emit_body(
                    OP_AND,
                    false,
                    false,
                    &[
                        Op::dst_r(d_tmp, 0x1),
                        Op::src_r(d_tmp, [0; 4]),
                        Op::imm1(0xFFFF),
                    ],
                );
            } else if to_s == ScalarTy::Int16 {
                self.sm5.emit_body(
                    OP_ISHL,
                    false,
                    false,
                    &[
                        Op::dst_r(d_tmp, 0x1),
                        Op::src_r(d_tmp, [0; 4]),
                        Op::imm1(16),
                    ],
                );
                self.sm5.emit_body(
                    OP_ISHR,
                    false,
                    false,
                    &[
                        Op::dst_r(d_tmp, 0x1),
                        Op::src_r(d_tmp, [0; 4]),
                        Op::imm1(16),
                    ],
                );
            } else if to_s == ScalarTy::Float16 {
                let p = self.alloc_temp();
                self.sm5.emit_body(
                    OP_F32TOF16,
                    false,
                    false,
                    &[Op::dst_r(p, 0x1), Op::src_r(d_tmp, [0; 4])],
                );
                self.sm5.emit_body(
                    OP_F16TOF32,
                    false,
                    false,
                    &[Op::dst_r(d_tmp, 0x1), Op::src_r(p, [0; 4])],
                );
                self.free_regs(&[p]);
            }
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst_r, dst_mask), Op::src_r(d_tmp, [0; 4])],
            );
        }
        self.free_regs(&[s_tmp, d_tmp]);
        Ok(())
    }

    pub fn convert_reg_vec(
        &mut self,
        from_s: ScalarTy,
        src_r: u32,
        to_s: ScalarTy,
        dst_r: u32,
        lanes: u8,
        span: Span,
    ) -> Result<(), HlslCompileError> {
        let mask = ((1u32 << u32::from(lanes.max(1))) - 1) as u8;
        if from_s == to_s {
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst_r, mask), Op::src_r(src_r, [0, 1, 2, 3])],
            );
            return Ok(());
        }
        let eff_from = match from_s {
            ScalarTy::Int16 => ScalarTy::Int,
            ScalarTy::Uint16 => ScalarTy::Uint,
            ScalarTy::Float16 => ScalarTy::Float,
            other => other,
        };
        let eff_to = match to_s {
            ScalarTy::Int16 => ScalarTy::Int,
            ScalarTy::Uint16 => ScalarTy::Uint,
            ScalarTy::Float16 => ScalarTy::Float,
            other => other,
        };
        match (eff_from, eff_to) {
            (ScalarTy::Int | ScalarTy::Uint, ScalarTy::Int | ScalarTy::Uint)
            | (ScalarTy::Float, ScalarTy::Float) => {
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(dst_r, mask), Op::src_r(src_r, [0, 1, 2, 3])],
                );
            }
            (ScalarTy::Int, ScalarTy::Float) => {
                self.sm5.emit_body(
                    OP_ITOF,
                    false,
                    false,
                    &[Op::dst_r(dst_r, mask), Op::src_r(src_r, [0, 1, 2, 3])],
                );
            }
            (ScalarTy::Uint, ScalarTy::Float) => {
                self.sm5.emit_body(
                    OP_UTOF,
                    false,
                    false,
                    &[Op::dst_r(dst_r, mask), Op::src_r(src_r, [0, 1, 2, 3])],
                );
            }
            (ScalarTy::Float, ScalarTy::Int) => {
                self.sm5.emit_body(
                    OP_FTOI,
                    false,
                    false,
                    &[Op::dst_r(dst_r, mask), Op::src_r(src_r, [0, 1, 2, 3])],
                );
            }
            (ScalarTy::Float, ScalarTy::Uint) => {
                self.sm5.emit_body(
                    OP_FTOU,
                    false,
                    false,
                    &[Op::dst_r(dst_r, mask), Op::src_r(src_r, [0, 1, 2, 3])],
                );
            }
            (ScalarTy::Int | ScalarTy::Uint, ScalarTy::Bool) => {
                self.sm5.emit_body(
                    OP_INE,
                    false,
                    false,
                    &[
                        Op::dst_r(dst_r, mask),
                        Op::src_r(src_r, [0, 1, 2, 3]),
                        Op::imm1(0),
                    ],
                );
            }
            (ScalarTy::Float, ScalarTy::Bool) => {
                self.sm5.emit_body(
                    OP_NE,
                    false,
                    false,
                    &[
                        Op::dst_r(dst_r, mask),
                        Op::src_r(src_r, [0, 1, 2, 3]),
                        Op::imm_f(0.0),
                    ],
                );
            }
            (ScalarTy::Bool, ScalarTy::Int | ScalarTy::Uint) => {
                self.sm5.emit_body(
                    OP_MOVC,
                    false,
                    false,
                    &[
                        Op::dst_r(dst_r, mask),
                        Op::src_r(src_r, [0, 1, 2, 3]),
                        Op::imm1(1),
                        Op::imm1(0),
                    ],
                );
            }
            (ScalarTy::Bool, ScalarTy::Float) => {
                self.sm5.emit_body(
                    OP_MOVC,
                    false,
                    false,
                    &[
                        Op::dst_r(dst_r, mask),
                        Op::src_r(src_r, [0, 1, 2, 3]),
                        Op::imm_f(1.0),
                        Op::imm_f(0.0),
                    ],
                );
            }
            _ => {
                return Err(self.err(
                    span,
                    "X3017",
                    format!("cannot convert {from_s:?} to {to_s:?}"),
                ));
            }
        }
        // Apply exact 16-bit wrap/sign-extension in 32-bit SM5 registers.
        if to_s == ScalarTy::Uint16 {
            self.sm5.emit_body(
                OP_AND,
                false,
                false,
                &[
                    Op::dst_r(dst_r, mask),
                    Op::src_r(dst_r, [0, 1, 2, 3]),
                    Op::imm1(0xFFFF),
                ],
            );
        } else if to_s == ScalarTy::Int16 {
            self.sm5.emit_body(
                OP_ISHL,
                false,
                false,
                &[
                    Op::dst_r(dst_r, mask),
                    Op::src_r(dst_r, [0, 1, 2, 3]),
                    Op::imm1(16),
                ],
            );
            self.sm5.emit_body(
                OP_ISHR,
                false,
                false,
                &[
                    Op::dst_r(dst_r, mask),
                    Op::src_r(dst_r, [0, 1, 2, 3]),
                    Op::imm1(16),
                ],
            );
        } else if to_s == ScalarTy::Float16 {
            let p = self.alloc_temp();
            self.sm5.emit_body(
                OP_F32TOF16,
                false,
                false,
                &[Op::dst_r(p, mask), Op::src_r(dst_r, [0, 1, 2, 3])],
            );
            self.sm5.emit_body(
                OP_F16TOF32,
                false,
                false,
                &[Op::dst_r(dst_r, mask), Op::src_r(p, [0, 1, 2, 3])],
            );
        }
        Ok(())
    }

    pub fn unify_binary_types(&self, a: &Ty, b: &Ty, span: Span) -> Result<Ty, HlslCompileError> {
        let sa = a
            .scalar_kind()
            .ok_or_else(|| self.err(span, "X3017", format!("invalid operand type {a:?}")))?;
        let sb = b
            .scalar_kind()
            .ok_or_else(|| self.err(span, "X3017", format!("invalid operand type {b:?}")))?;
        let s = match (sa, sb) {
            (ScalarTy::Double, _) | (_, ScalarTy::Double) => ScalarTy::Double,
            (ScalarTy::Float, _) | (_, ScalarTy::Float) => ScalarTy::Float,
            (ScalarTy::Float16, _) | (_, ScalarTy::Float16) => ScalarTy::Float16,
            (ScalarTy::Uint64, _) | (_, ScalarTy::Uint64) => ScalarTy::Uint64,
            (ScalarTy::Int64, _) | (_, ScalarTy::Int64) => ScalarTy::Int64,
            (ScalarTy::Uint, _) | (_, ScalarTy::Uint) => ScalarTy::Uint,
            (ScalarTy::Int, _) | (_, ScalarTy::Int) => ScalarTy::Int,
            (ScalarTy::Uint16, _) | (_, ScalarTy::Uint16) => ScalarTy::Uint16,
            (ScalarTy::Int16, _) | (_, ScalarTy::Int16) => ScalarTy::Int16,
            (ScalarTy::Bool, ScalarTy::Bool) => ScalarTy::Bool,
            _ => ScalarTy::Float,
        };
        match (a, b) {
            (Ty::Scalar(_), Ty::Scalar(_)) => Ok(Ty::Scalar(s)),
            (Ty::Scalar(_), Ty::Vec(_, n)) | (Ty::Vec(_, n), Ty::Scalar(_)) => Ok(Ty::Vec(s, *n)),
            (Ty::Vec(_, n1), Ty::Vec(_, n2)) if n1 == n2 => Ok(Ty::Vec(s, *n1)),
            (
                Ty::Mat {
                    rows,
                    cols,
                    row_major,
                    ..
                },
                Ty::Scalar(_),
            )
            | (
                Ty::Scalar(_),
                Ty::Mat {
                    rows,
                    cols,
                    row_major,
                    ..
                },
            ) => Ok(Ty::Mat {
                elem: s,
                rows: *rows,
                cols: *cols,
                row_major: *row_major,
            }),
            (
                Ty::Mat {
                    rows: r1,
                    cols: c1,
                    row_major,
                    ..
                },
                Ty::Mat {
                    rows: r2, cols: c2, ..
                },
            ) if r1 == r2 && c1 == c2 => Ok(Ty::Mat {
                elem: s,
                rows: *r1,
                cols: *c1,
                row_major: *row_major,
            }),
            _ => Err(self.err(
                span,
                "X3017",
                format!("incompatible binary operand types {a:?} and {b:?}"),
            )),
        }
    }

    pub(super) fn narrow_int16_reg(&mut self, scalar: ScalarTy, reg: u32, mask: u8) {
        match scalar {
            ScalarTy::Uint16 => {
                self.sm5.emit_body(
                    OP_AND,
                    false,
                    false,
                    &[
                        Op::dst_r(reg, mask),
                        Op::src_r(reg, [0, 1, 2, 3]),
                        Op::imm1(0xFFFF),
                    ],
                );
            }
            ScalarTy::Int16 => {
                self.sm5.emit_body(
                    OP_ISHL,
                    false,
                    false,
                    &[
                        Op::dst_r(reg, mask),
                        Op::src_r(reg, [0, 1, 2, 3]),
                        Op::imm1(16),
                    ],
                );
                self.sm5.emit_body(
                    OP_ISHR,
                    false,
                    false,
                    &[
                        Op::dst_r(reg, mask),
                        Op::src_r(reg, [0, 1, 2, 3]),
                        Op::imm1(16),
                    ],
                );
            }
            ScalarTy::Float16 => {
                let p = self.alloc_temp();
                self.sm5.emit_body(
                    OP_F32TOF16,
                    false,
                    false,
                    &[Op::dst_r(p, mask), Op::src_r(reg, [0, 1, 2, 3])],
                );
                self.sm5.emit_body(
                    OP_F16TOF32,
                    false,
                    false,
                    &[Op::dst_r(reg, mask), Op::src_r(p, [0, 1, 2, 3])],
                );
                self.free_regs(&[p]);
            }
            _ => {}
        }
    }

    fn emit_inline_exit_break_if_returned(&mut self, stmt_may_return: impl FnOnce() -> bool) {
        let Some(did_ret) = self.inline_stack.last().and_then(|ctx| {
            if ctx.in_loop_depth > 0 || ctx.in_switch_depth > 0 {
                ctx.did_ret_reg
            } else {
                None
            }
        }) else {
            return;
        };
        if !stmt_may_return() {
            return;
        }
        self.sm5
            .emit_body(OP_IF, false, true, &[Op::src_r(did_ret, [0, 0, 0, 0])]);
        self.sm5.emit_body(OP_BREAK, false, false, &[]);
        self.sm5.emit_body(OP_ENDIF, false, false, &[]);
    }

    pub fn lower_stmt_list(&mut self, stmts: &[Stmt]) -> Result<(), HlslCompileError> {
        let mut guard_depth = 0usize;
        for (idx, s) in stmts.iter().enumerate() {
            self.lower_stmt(s)?;
            if !self.inline_stack.is_empty() && idx + 1 < stmts.len() && stmt_contains_return(s) {
                if let Some(did_ret) = self.inline_stack.last().and_then(|c| c.did_ret_reg) {
                    self.sm5
                        .emit_body(OP_IF, false, false, &[Op::src_r(did_ret, [0, 0, 0, 0])]);
                    guard_depth += 1;
                }
            }
        }
        for _ in 0..guard_depth {
            self.sm5.emit_body(OP_ENDIF, false, false, &[]);
        }
        Ok(())
    }

    pub fn lower_stmt(&mut self, stmt: &Stmt) -> Result<(), HlslCompileError> {
        if self.eval_depth >= MAX_LOWER_DEPTH {
            return Err(self.err(
                Span::new(1, 1),
                "X3000",
                format!("HLSL lowering nesting depth exceeds maximum limit ({MAX_LOWER_DEPTH})"),
            ));
        }
        self.eval_depth += 1;
        let res = self.lower_stmt_inner(stmt);
        self.eval_depth -= 1;
        res
    }

    fn lower_stmt_inner(&mut self, stmt: &Stmt) -> Result<(), HlslCompileError> {
        match stmt {
            Stmt::Empty => Ok(()),
            Stmt::Block(stmts) => {
                self.push_scope();
                self.lower_stmt_list(stmts)?;
                self.pop_scope();
                Ok(())
            }
            Stmt::VarDecl { ty, items } => {
                for item in items {
                    let mut full_ty = ty.clone();
                    for &len in item.inner_dims.iter().rev() {
                        full_ty = Ty::Array(Box::new(full_ty), len);
                    }
                    if let Some(len) = item.array_len {
                        full_ty = Ty::Array(Box::new(full_ty), len);
                    }
                    if matches!(full_ty, Ty::RayQuery(_)) {
                        let rq_id = self.next_ray_query_id;
                        self.next_ray_query_id = self.next_ray_query_id.saturating_add(1);
                        self.insert_var(
                            item.name.clone(),
                            Val {
                                ty: full_ty,
                                regs: vec![rq_id],
                            },
                        );
                        continue;
                    }
                    if full_ty.is_handle_resource() {
                        if let Some(init_expr) = &item.init {
                            if let Some((_, heap, idx_inner, nu)) =
                                peel_typed_descriptor_heap(init_expr)
                            {
                                if heap == "SamplerDescriptorHeap"
                                    && !matches!(full_ty, Ty::SamplerState { .. })
                                {
                                    return Err(self.err(
                                        init_expr.span,
                                        "X3000",
                                        "SamplerDescriptorHeap can only be assigned to SamplerState or SamplerComparisonState",
                                    ));
                                }
                                let hval = self.eval_bindless_handle(
                                    &full_ty,
                                    idx_inner,
                                    nu,
                                    init_expr.span,
                                )?;
                                self.insert_var(item.name.clone(), hval);
                                continue;
                            }
                            if let Some((heap, idx_inner, nu)) =
                                peel_descriptor_heap_index(init_expr)
                            {
                                if heap == "SamplerDescriptorHeap"
                                    && !matches!(full_ty, Ty::SamplerState { .. })
                                {
                                    return Err(self.err(
                                        init_expr.span,
                                        "X3000",
                                        "SamplerDescriptorHeap can only be assigned to SamplerState or SamplerComparisonState",
                                    ));
                                }
                                let hval = self.eval_bindless_handle(
                                    &full_ty,
                                    idx_inner,
                                    nu,
                                    init_expr.span,
                                )?;
                                self.insert_var(item.name.clone(), hval);
                                continue;
                            }
                            if let ExprKind::Ident(rname) = &init_expr.kind {
                                let is_dyn_samp = matches!(full_ty, Ty::SamplerState { .. })
                                    && self.lookup_var(rname).is_some();
                                let is_dyn_res = self
                                    .lookup_var(rname)
                                    .and_then(|v| v.regs.first())
                                    .is_some_and(|r0| {
                                        self.bindless_res_sources.contains_key(r0)
                                            || self.bindless_cb_sources.contains_key(r0)
                                    });
                                if !is_dyn_samp && !is_dyn_res {
                                    if let Some(res) = self.lookup_resource(rname) {
                                        self.used_resources.insert(res.name.clone());
                                        self.insert_resource_alias(item.name.clone(), res.name);
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    let val = if let Some(init_expr) = &item.init {
                        self.eval_init(&full_ty, init_expr)?
                    } else {
                        self.make_zero_val(&full_ty)
                    };
                    self.insert_var(item.name.clone(), val);
                }
                Ok(())
            }
            Stmt::Expr(e) => {
                let v = self.eval_expr(e)?;
                self.free_val(&v);
                Ok(())
            }
            Stmt::If {
                cond,
                then_br,
                else_br,
                span,
            } => {
                let cv = self.eval_expr(cond)?;
                let b_ty = Ty::Scalar(ScalarTy::Bool);
                let cb = self.cast_val(&cv, &b_ty, *span)?;
                self.free_val(&cv);
                self.sm5
                    .emit_body(OP_IF, false, true, &[Op::src_r(cb.regs[0], [0, 0, 0, 0])]);
                self.free_val(&cb);
                self.lower_stmt(then_br)?;
                if let Some(eb) = else_br {
                    self.sm5.emit_body(OP_ELSE, false, false, &[]);
                    self.lower_stmt(eb)?;
                }
                self.sm5.emit_body(OP_ENDIF, false, false, &[]);
                Ok(())
            }
            Stmt::For {
                unroll,
                init,
                cond,
                step,
                body,
                span,
            } => {
                if *unroll {
                    if let Some(unrolled) = try_unroll_for(init, cond.as_ref(), step.as_ref(), body)
                    {
                        self.push_scope();
                        self.lower_stmt_list(&unrolled)?;
                        self.pop_scope();
                        return Ok(());
                    }
                }
                self.push_scope();
                match init {
                    ForInit::Empty => {}
                    ForInit::Expr(e) => {
                        let v = self.eval_expr(e)?;
                        self.free_val(&v);
                    }
                    ForInit::VarDecl { ty, items } => {
                        for item in items {
                            let mut full_ty = ty.clone();
                            for &len in item.inner_dims.iter().rev() {
                                full_ty = Ty::Array(Box::new(full_ty), len);
                            }
                            if let Some(len) = item.array_len {
                                full_ty = Ty::Array(Box::new(full_ty), len);
                            }
                            let val = if let Some(init_e) = &item.init {
                                self.eval_init(&full_ty, init_e)?
                            } else {
                                self.make_zero_val(&full_ty)
                            };
                            self.insert_var(item.name.clone(), val);
                        }
                    }
                }
                if let Some(ctx) = self.inline_stack.last_mut() {
                    ctx.in_loop_depth += 1;
                }
                self.sm5.emit_body(OP_LOOP, false, false, &[]);
                if let Some(ce) = cond {
                    let cv = self.eval_expr(ce)?;
                    let cb = self.cast_val(&cv, &Ty::Scalar(ScalarTy::Bool), *span)?;
                    self.free_val(&cv);
                    // breakc_z cb.x
                    self.sm5.emit_body(
                        OP_BREAKC,
                        false,
                        false,
                        &[Op::src_r(cb.regs[0], [0, 0, 0, 0])],
                    );
                    self.free_val(&cb);
                }
                self.loop_continue_stack
                    .push(LoopContinueAction::ForStep(step.clone()));
                let body_res = self.lower_stmt(body);
                self.loop_continue_stack.pop();
                body_res?;
                if let Some(se) = step {
                    let sv = self.eval_expr(se)?;
                    self.free_val(&sv);
                }
                self.sm5.emit_body(OP_ENDLOOP, false, false, &[]);
                if let Some(ctx) = self.inline_stack.last_mut() {
                    ctx.in_loop_depth = ctx.in_loop_depth.saturating_sub(1);
                }
                self.emit_inline_exit_break_if_returned(|| stmt_contains_return(body));
                self.pop_scope();
                Ok(())
            }
            Stmt::While {
                cond, body, span, ..
            } => {
                if let Some(ctx) = self.inline_stack.last_mut() {
                    ctx.in_loop_depth += 1;
                }
                self.sm5.emit_body(OP_LOOP, false, false, &[]);
                let cv = self.eval_expr(cond)?;
                let cb = self.cast_val(&cv, &Ty::Scalar(ScalarTy::Bool), *span)?;
                self.free_val(&cv);
                self.sm5.emit_body(
                    OP_BREAKC,
                    false,
                    false,
                    &[Op::src_r(cb.regs[0], [0, 0, 0, 0])],
                );
                self.free_val(&cb);
                self.loop_continue_stack.push(LoopContinueAction::Direct);
                let body_res = self.lower_stmt(body);
                self.loop_continue_stack.pop();
                body_res?;
                self.sm5.emit_body(OP_ENDLOOP, false, false, &[]);
                if let Some(ctx) = self.inline_stack.last_mut() {
                    ctx.in_loop_depth = ctx.in_loop_depth.saturating_sub(1);
                }
                self.emit_inline_exit_break_if_returned(|| stmt_contains_return(body));
                Ok(())
            }
            Stmt::DoWhile { body, cond, span } => {
                if let Some(ctx) = self.inline_stack.last_mut() {
                    ctx.in_loop_depth += 1;
                }
                // Guard the loop condition behind a `first_iter` flag so `continue`
                // (even from inside a nested `switch`) jumps cleanly back to the loop
                // header, evaluates `cond` exactly once, and exits the loop (not the
                // switch) when `cond` is false.
                let first_iter = self.alloc_temp();
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(first_iter, 0x1), Op::imm1(1)],
                );
                self.sm5.emit_body(OP_LOOP, false, false, &[]);
                self.sm5
                    .emit_body(OP_IF, false, false, &[Op::src_r(first_iter, [0, 0, 0, 0])]);
                let cv = self.eval_expr(cond)?;
                let cb = self.cast_val(&cv, &Ty::Scalar(ScalarTy::Bool), *span)?;
                self.free_val(&cv);
                self.sm5.emit_body(
                    OP_BREAKC,
                    false,
                    false,
                    &[Op::src_r(cb.regs[0], [0, 0, 0, 0])],
                );
                self.free_val(&cb);
                self.sm5.emit_body(OP_ENDIF, false, false, &[]);
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(first_iter, 0x1), Op::imm1(0)],
                );
                self.loop_continue_stack.push(LoopContinueAction::Direct);
                let body_res = self.lower_stmt(body);
                self.loop_continue_stack.pop();
                body_res?;
                self.sm5.emit_body(OP_ENDLOOP, false, false, &[]);
                self.free_regs(&[first_iter]);
                if let Some(ctx) = self.inline_stack.last_mut() {
                    ctx.in_loop_depth = ctx.in_loop_depth.saturating_sub(1);
                }
                self.emit_inline_exit_break_if_returned(|| stmt_contains_return(body));
                Ok(())
            }
            Stmt::Switch { expr, cases, span } => {
                let mut seen_cases = BTreeSet::new();
                for (label, _) in cases {
                    if let Some(cval) = label {
                        let bits = *cval as i32 as u32;
                        if !seen_cases.insert(bits) {
                            return Err(self.err(
                                *span,
                                "X3532",
                                format!("duplicate case value {cval} in switch statement"),
                            ));
                        }
                    }
                }
                let sv = self.eval_expr(expr)?;
                let si = self.cast_val(&sv, &Ty::Scalar(ScalarTy::Int), *span)?;
                self.free_val(&sv);
                // Emit native SM5 switch/case/default/endswitch so fallthrough and `continue`
                // inside an enclosing loop behave accurately.
                if let Some(ctx) = self.inline_stack.last_mut() {
                    ctx.in_switch_depth += 1;
                }
                self.sm5.emit_body(
                    OP_SWITCH,
                    false,
                    false,
                    &[Op::src_r(si.regs[0], [0, 0, 0, 0])],
                );
                self.free_val(&si);
                let mut switch_res = Ok(());
                for (label, stmts) in cases {
                    if let Some(cval) = label {
                        self.sm5
                            .emit_body(OP_CASE, false, false, &[Op::imm1(*cval as i32 as u32)]);
                    } else {
                        self.sm5.emit_body(OP_DEFAULT, false, false, &[]);
                    }
                    if let Err(e) = self.lower_stmt_list(stmts) {
                        switch_res = Err(e);
                        break;
                    }
                }
                self.sm5.emit_body(OP_ENDSWITCH, false, false, &[]);
                if let Some(ctx) = self.inline_stack.last_mut() {
                    ctx.in_switch_depth = ctx.in_switch_depth.saturating_sub(1);
                }
                switch_res?;
                self.emit_inline_exit_break_if_returned(|| {
                    cases
                        .iter()
                        .any(|(_, stmts)| stmts.iter().any(stmt_contains_return))
                });
                Ok(())
            }
            Stmt::Break(_) => {
                self.sm5.emit_body(OP_BREAK, false, false, &[]);
                Ok(())
            }
            Stmt::Continue(_) => {
                // Spec: HLSL `continue` in `for` executes the loop increment expression before
                // jumping to the next iteration (otherwise SM5 `OP_CONTINUE` jumps straight to
                // `OP_LOOP` and skips it). `do-while` evaluates its condition at loop header via
                // its `first_iter` guard so `continue` works even inside nested `switch` blocks.
                if let Some(LoopContinueAction::ForStep(Some(se))) =
                    self.loop_continue_stack.last().cloned()
                {
                    let sv = self.eval_expr(&se)?;
                    self.free_val(&sv);
                }
                self.sm5.emit_body(OP_CONTINUE, false, false, &[]);
                Ok(())
            }
            Stmt::Discard(span) => {
                if self.target.stage != super::ShaderStageKind::Pixel {
                    return Err(self.err(*span, "X3020", "discard is only valid in pixel shaders"));
                }
                self.sm5
                    .emit_body(OP_DISCARD, false, true, &[Op::imm1(0xFFFF_FFFF)]);
                Ok(())
            }
            Stmt::Return(opt_expr, span) => {
                if let Some(ctx) = self.inline_stack.last() {
                    let expected_ty = ctx.ret_val.as_ref().map(|v| v.ty.clone());
                    let did_ret_reg = ctx.did_ret_reg;
                    let ret_regs = ctx.ret_val.as_ref().map(|v| v.regs.clone());
                    let in_ctrl = ctx.in_loop_depth > 0 || ctx.in_switch_depth > 0;
                    if let (Some(e), Some(exp_ty), Some(dst_regs)) =
                        (opt_expr, expected_ty, ret_regs)
                    {
                        let cv = self.eval_init(&exp_ty, e)?;
                        for (&d, &s) in dst_regs.iter().zip(cv.regs.iter()) {
                            self.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[Op::dst_r(d, 0xF), Op::src_r(s, [0, 1, 2, 3])],
                            );
                        }
                        self.free_val(&cv);
                    }
                    if let Some(dr) = did_ret_reg {
                        self.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[Op::dst_r(dr, 0x1), Op::imm1(0xFFFF_FFFF)],
                        );
                    }
                    if in_ctrl {
                        self.sm5.emit_body(OP_BREAK, false, false, &[]);
                    }
                    return Ok(());
                }

                // Entry point return
                if let Some(e) = opt_expr {
                    let outputs = self.entry_outputs.clone();
                    let ev = if outputs.len() == 1 && outputs[0].path.is_empty() {
                        self.eval_init(&outputs[0].ty, e)?
                    } else if matches!(&self.entry_ret_ty, Ty::Struct(_)) {
                        let ret_ty = self.entry_ret_ty.clone();
                        self.eval_init(&ret_ty, e)?
                    } else {
                        self.eval_expr(e)?
                    };
                    self.emit_return_value_writes(&ev, *span)?;
                    self.free_val(&ev);
                }
                self.emit_entry_out_param_writes(*span)?;
                self.sm5.emit_body(OP_RET, false, false, &[]);
                Ok(())
            }
        }
    }

    fn resolve_sig_path_reg(&self, root_ty: &Ty, path: &[String]) -> Option<(Ty, usize)> {
        let mut cur_ty = root_ty.clone();
        let mut cur_reg = 0usize;
        for seg in path {
            match cur_ty {
                Ty::Struct(sname) => {
                    let ranges = self.struct_field_reg_ranges(&sname);
                    let (fty, sr, _er) = ranges.get(seg)?;
                    cur_reg += *sr;
                    cur_ty = fty.clone();
                }
                Ty::Array(elem_ty, len) => {
                    let ai = seg.parse::<usize>().ok()?;
                    if ai >= len {
                        return None;
                    }
                    let step = self.reg_count_for(&elem_ty);
                    cur_reg += ai * step;
                    cur_ty = (*elem_ty).clone();
                }
                _ => return None,
            }
        }
        Some((cur_ty, cur_reg))
    }

    fn emit_val_to_sig_fields(
        &mut self,
        ev: &Val,
        outputs: &[SigField],
        span: Span,
    ) -> Result<(), HlslCompileError> {
        if outputs.len() == 1 && outputs[0].path.is_empty() {
            let out_f = &outputs[0];
            let cv = self.cast_val(ev, &out_f.ty, span)?;
            let dst = ps_output_dst_op(out_f.sysval, out_f.reg, out_f.mask);
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[dst, Op::src_r(cv.regs[0], [0, 1, 2, 3])],
            );
            self.free_val(&cv);
            return Ok(());
        }
        if matches!(&ev.ty, Ty::Struct(_) | Ty::Array(_, _)) {
            for out_f in outputs {
                if out_f.path.is_empty() {
                    continue;
                }
                if let Some((elem_ty, reg_idx)) = self.resolve_sig_path_reg(&ev.ty, &out_f.path) {
                    if reg_idx < ev.regs.len() {
                        let fval = Val {
                            ty: elem_ty,
                            regs: vec![ev.regs[reg_idx]],
                        };
                        let cv = self.cast_val(&fval, &out_f.ty, span)?;
                        let dst = ps_output_dst_op(out_f.sysval, out_f.reg, out_f.mask);
                        self.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[dst, Op::src_r(cv.regs[0], [0, 1, 2, 3])],
                        );
                        self.free_val(&cv);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn emit_entry_out_param_writes(&mut self, span: Span) -> Result<(), HlslCompileError> {
        if self.entry_out_params.is_empty() {
            return Ok(());
        }
        let out_params = self.entry_out_params.clone();
        for op in &out_params {
            if let Some(val) = self.lookup_var(&op.name).cloned() {
                self.emit_val_to_sig_fields(&val, &op.fields, span)?;
            }
        }
        Ok(())
    }

    pub fn emit_return_value_writes(
        &mut self,
        ev: &Val,
        span: Span,
    ) -> Result<(), HlslCompileError> {
        let outputs = self.entry_outputs.clone();
        self.emit_val_to_sig_fields(ev, &outputs, span)
    }

    pub fn eval_init(&mut self, ty: &Ty, expr: &Expr) -> Result<Val, HlslCompileError> {
        if let ExprKind::Ternary(cond, t, f) = &expr.kind {
            if matches!(t.kind, ExprKind::InitList(_)) || matches!(f.kind, ExprKind::InitList(_)) {
                return self.eval_ternary_typed(cond, t, f, ty, expr.span);
            }
        }
        if let ExprKind::InitList(elems) = &expr.kind {
            if elems.is_empty() {
                return Ok(self.make_zero_val(ty));
            }
            let mut cursor = InitCursor {
                elems,
                idx: 0,
                pending_lanes: Vec::new(),
                lane_pos: 0,
            };
            let res = self.eval_init_from_cursor(ty, &mut cursor, false, expr.span);
            // Free any unused pending lane regs cleanly on both success and error.
            let mut freed = BTreeSet::new();
            for (r, _, _) in cursor.pending_lanes {
                if freed.insert(r) {
                    self.free_regs(&[r]);
                }
            }
            return res;
        }
        let v = self.eval_expr(expr)?;
        let c = self.cast_val(&v, ty, expr.span)?;
        self.free_val(&v);
        Ok(c)
    }

    fn ty_init_scalar_count(&self, ty: &Ty) -> usize {
        match ty {
            Ty::Scalar(_) => 1,
            Ty::Vec(_, n) => usize::from(*n),
            Ty::Mat { rows, cols, .. } => usize::from(*rows) * usize::from(*cols),
            Ty::Array(elem, len) => self.ty_init_scalar_count(elem).saturating_mul(*len),
            Ty::Struct(sname) => self
                .structs
                .get(sname)
                .map(|s| {
                    s.fields
                        .iter()
                        .map(|f| {
                            let base = self.ty_init_scalar_count(&f.ty);
                            f.array_len.map_or(base, |n| base.saturating_mul(n))
                        })
                        .sum()
                })
                .unwrap_or(0),
            _ => 0,
        }
    }

    fn eval_init_from_cursor(
        &mut self,
        ty: &Ty,
        cursor: &mut InitCursor<'_>,
        allow_unwrap_nested: bool,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        // Check if next unconsumed item is a nested InitList matching a composite child directly.
        // Only allow unwrapping when invoked recursively for a child element/row/field; the
        // top-level call from `eval_init` already stripped the outer braces of `ty`.
        if allow_unwrap_nested && !cursor.has_pending_lanes() {
            if let Some(next_expr) = cursor.elems.get(cursor.idx) {
                if let ExprKind::InitList(sub) = &next_expr.kind {
                    if !matches!(ty, Ty::Scalar(_)) {
                        let unwrap_as_whole = match ty {
                            Ty::Array(elem_ty, len)
                                if !matches!(elem_ty.as_ref(), Ty::Scalar(_)) =>
                            {
                                if sub.iter().any(|e| matches!(e.kind, ExprKind::InitList(_)))
                                    || *len <= 1
                                {
                                    true
                                } else {
                                    let next_is_init = cursor
                                        .elems
                                        .get(cursor.idx + 1)
                                        .is_some_and(|e| matches!(e.kind, ExprKind::InitList(_)));
                                    !next_is_init || sub.len() > self.ty_init_scalar_count(elem_ty)
                                }
                            }
                            _ => true,
                        };
                        if unwrap_as_whole {
                            cursor.idx += 1;
                            if sub.is_empty() {
                                return Ok(self.make_zero_val(ty));
                            }
                            let mut sub_cursor = InitCursor {
                                elems: sub,
                                idx: 0,
                                pending_lanes: Vec::new(),
                                lane_pos: 0,
                            };
                            let res = self.eval_init_from_cursor(
                                ty,
                                &mut sub_cursor,
                                false,
                                next_expr.span,
                            );
                            let mut freed = BTreeSet::new();
                            for (r, _, _) in sub_cursor.pending_lanes {
                                if freed.insert(r) {
                                    self.free_regs(&[r]);
                                }
                            }
                            return res;
                        }
                    }
                }
            }
        }

        match ty {
            Ty::Scalar(ts) => {
                let dst = self.alloc_temp();
                if let Some((sr, sc, es)) = self.init_cursor_next_lane(cursor)? {
                    let src_v = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(src_v, 0x1), Op::src_r(sr, [sc; 4])],
                    );
                    self.convert_reg_vec(es, src_v, *ts, dst, 1, span)?;
                    self.free_regs(&[src_v]);
                } else {
                    self.sm5
                        .emit_body(OP_MOV, false, false, &[Op::dst_r(dst, 0x1), Op::imm1(0)]);
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs: vec![dst],
                })
            }
            Ty::Vec(ts, n) => {
                let dst = self.alloc_temp();
                for lane in 0..*n {
                    if let Some((sr, sc, es)) = self.init_cursor_next_lane(cursor)? {
                        let tmp_in = self.alloc_temp();
                        let tmp_out = self.alloc_temp();
                        self.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[Op::dst_r(tmp_in, 0x1), Op::src_r(sr, [sc; 4])],
                        );
                        self.convert_reg_vec(es, tmp_in, *ts, tmp_out, 1, span)?;
                        self.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[Op::dst_r(dst, 1 << lane), Op::src_r(tmp_out, [0; 4])],
                        );
                        self.free_regs(&[tmp_in, tmp_out]);
                    } else {
                        self.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[Op::dst_r(dst, 1 << lane), Op::imm1(0)],
                        );
                    }
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs: vec![dst],
                })
            }
            Ty::Mat {
                elem: ts,
                rows,
                cols,
                ..
            } => {
                // If single element is a matching or larger Mat value, cast it directly.
                if !cursor.has_pending_lanes() && cursor.idx == 0 && cursor.elems.len() == 1 {
                    if let Some(el_e) = cursor.elems.get(cursor.idx) {
                        if !matches!(el_e.kind, ExprKind::InitList(_)) {
                            let v = self.eval_expr(el_e)?;
                            cursor.idx += 1;
                            if let Ty::Mat {
                                rows: er, cols: ec, ..
                            } = &v.ty
                            {
                                if er >= rows && ec >= cols {
                                    let c = self.cast_val(&v, ty, el_e.span)?;
                                    self.free_val(&v);
                                    return Ok(c);
                                }
                            }
                            self.push_val_lanes_to_cursor(&v, cursor);
                            self.free_val(&v);
                        }
                    }
                }
                let mut regs = Vec::with_capacity(usize::from(*rows));
                let row_ty = Ty::Vec(*ts, *cols);
                for _ in 0..*rows {
                    let rv = self.eval_init_from_cursor(&row_ty, cursor, true, span)?;
                    regs.extend_from_slice(&rv.regs);
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs,
                })
            }
            Ty::Array(elem_ty, len) => {
                let mut regs = Vec::new();
                for _ in 0..*len {
                    if !cursor.has_pending_lanes() {
                        if let Some(el_e) = cursor.elems.get(cursor.idx) {
                            if !matches!(el_e.kind, ExprKind::InitList(_)) {
                                let v = self.eval_expr(el_e)?;
                                cursor.idx += 1;
                                if &v.ty == elem_ty.as_ref()
                                    || matches!(
                                        (&v.ty, elem_ty.as_ref()),
                                        (Ty::Struct(_), Ty::Struct(_))
                                            | (Ty::Array(_, _), Ty::Array(_, _))
                                            | (Ty::Mat { .. }, Ty::Mat { .. })
                                    )
                                {
                                    let c = self.cast_val(&v, elem_ty, el_e.span)?;
                                    self.free_val(&v);
                                    regs.extend_from_slice(&c.regs);
                                    continue;
                                }
                                self.push_val_lanes_to_cursor(&v, cursor);
                                self.free_val(&v);
                            }
                        }
                    }
                    let ev = self.eval_init_from_cursor(elem_ty, cursor, true, span)?;
                    regs.extend_from_slice(&ev.regs);
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs,
                })
            }
            Ty::Struct(sname) => {
                if !cursor.has_pending_lanes() {
                    if let Some(el_e) = cursor.elems.get(cursor.idx) {
                        if !matches!(el_e.kind, ExprKind::InitList(_)) {
                            let v = self.eval_expr(el_e)?;
                            cursor.idx += 1;
                            if let Ty::Struct(vs) = &v.ty {
                                if vs == sname {
                                    return Ok(v);
                                }
                            }
                            self.push_val_lanes_to_cursor(&v, cursor);
                            self.free_val(&v);
                        }
                    }
                }
                let fields = self
                    .structs
                    .get(sname)
                    .ok_or_else(|| self.err(span, "X3000", "unknown struct"))?
                    .fields
                    .clone();
                let mut regs = Vec::new();
                for f in &fields {
                    let fty = if let Some(n) = f.array_len {
                        Ty::Array(Box::new(f.ty.clone()), n)
                    } else {
                        f.ty.clone()
                    };
                    let fv = self.eval_init_from_cursor(&fty, cursor, true, span)?;
                    regs.extend_from_slice(&fv.regs);
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs,
                })
            }
            _ => Ok(self.make_zero_val(ty)),
        }
    }

    fn push_val_lanes_to_cursor(&mut self, v: &Val, cursor: &mut InitCursor<'_>) {
        // Clone values into fresh temps owned by the cursor so caller can safely free `v`.
        let copy_reg = |this: &mut Self, sr: u32, mask: u8| -> u32 {
            let tr = this.alloc_temp();
            this.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(tr, mask), Op::src_r(sr, [0, 1, 2, 3])],
            );
            tr
        };
        match &v.ty {
            Ty::Scalar(s) => {
                let tr = copy_reg(self, v.regs[0], 0x1);
                cursor.pending_lanes.push((tr, 0, *s));
            }
            Ty::Vec(s, n) => {
                let tr = copy_reg(self, v.regs[0], ((1u32 << u32::from(*n)) - 1) as u8);
                for c in 0..*n {
                    cursor.pending_lanes.push((tr, c, *s));
                }
            }
            Ty::Mat {
                elem: s,
                rows,
                cols,
                ..
            } => {
                let mask = ((1u32 << u32::from(*cols)) - 1) as u8;
                for &vr in v.regs.iter().take(usize::from(*rows)) {
                    let tr = copy_reg(self, vr, mask);
                    for c in 0..*cols {
                        cursor.pending_lanes.push((tr, c, *s));
                    }
                }
            }
            _ => {}
        }
    }

    fn init_cursor_next_lane(
        &mut self,
        cursor: &mut InitCursor<'_>,
    ) -> Result<Option<(u32, u8, ScalarTy)>, HlslCompileError> {
        loop {
            if cursor.lane_pos < cursor.pending_lanes.len() {
                let item = cursor.pending_lanes[cursor.lane_pos];
                cursor.lane_pos += 1;
                return Ok(Some(item));
            }
            if !cursor.pending_lanes.is_empty() {
                let mut freed = BTreeSet::new();
                for (r, _, _) in cursor.pending_lanes.drain(..) {
                    if freed.insert(r) {
                        self.free_regs(&[r]);
                    }
                }
                cursor.lane_pos = 0;
            }
            let Some(next_expr) = cursor.elems.get(cursor.idx) else {
                return Ok(None);
            };
            cursor.idx += 1;
            if let ExprKind::InitList(sub) = &next_expr.kind {
                // Flatten nested braces when encountered in scalar/vector stream position.
                let mut sub_cursor = InitCursor {
                    elems: sub,
                    idx: 0,
                    pending_lanes: Vec::new(),
                    lane_pos: 0,
                };
                while let Some(lane) = self.init_cursor_next_lane(&mut sub_cursor)? {
                    let tr = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(tr, 0x1), Op::src_r(lane.0, [lane.1; 4])],
                    );
                    cursor.pending_lanes.push((tr, 0, lane.2));
                }
                let mut freed = BTreeSet::new();
                for (r, _, _) in sub_cursor.pending_lanes {
                    if freed.insert(r) {
                        self.free_regs(&[r]);
                    }
                }
                continue;
            }
            let v = self.eval_expr(next_expr)?;
            self.push_val_lanes_to_cursor(&v, cursor);
            self.free_val(&v);
        }
    }

    pub fn eval_expr(&mut self, expr: &Expr) -> Result<Val, HlslCompileError> {
        if self.eval_depth >= MAX_LOWER_DEPTH {
            return Err(self.err(
                expr.span,
                "X3000",
                format!("HLSL lowering nesting depth exceeds maximum limit ({MAX_LOWER_DEPTH})"),
            ));
        }
        self.eval_depth += 1;
        let res = self.eval_expr_inner(expr);
        self.eval_depth -= 1;
        res
    }

    fn eval_expr_inner(&mut self, expr: &Expr) -> Result<Val, HlslCompileError> {
        match &expr.kind {
            ExprKind::BoolLit(b) => {
                let r = self.alloc_temp();
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[
                        Op::dst_r(r, 0x1),
                        Op::imm1(if *b { 0xFFFF_FFFF } else { 0 }),
                    ],
                );
                Ok(Val {
                    ty: Ty::Scalar(ScalarTy::Bool),
                    regs: vec![r],
                })
            }
            ExprKind::IntLit(v) => {
                let r = self.alloc_temp();
                if *v < i64::from(i32::MIN) || *v > i64::from(i32::MAX) {
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(r, 0x1), Op::imm1((*v as u64) as u32)],
                    );
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(r, 0x2), Op::imm1(((*v as u64) >> 32) as u32)],
                    );
                    Ok(Val {
                        ty: Ty::Scalar(ScalarTy::Int64),
                        regs: vec![r],
                    })
                } else {
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(r, 0x1), Op::imm1((*v as i32) as u32)],
                    );
                    Ok(Val {
                        ty: Ty::Scalar(ScalarTy::Int),
                        regs: vec![r],
                    })
                }
            }
            ExprKind::UintLit(v) => {
                let r = self.alloc_temp();
                if *v > u64::from(u32::MAX) {
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(r, 0x1), Op::imm1(*v as u32)],
                    );
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(r, 0x2), Op::imm1((*v >> 32) as u32)],
                    );
                    Ok(Val {
                        ty: Ty::Scalar(ScalarTy::Uint64),
                        regs: vec![r],
                    })
                } else {
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(r, 0x1), Op::imm1(*v as u32)],
                    );
                    Ok(Val {
                        ty: Ty::Scalar(ScalarTy::Uint),
                        regs: vec![r],
                    })
                }
            }
            ExprKind::Int64Lit(v) => {
                let r = self.alloc_temp();
                let bits = *v as u64;
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(r, 0x1), Op::imm1(bits as u32)],
                );
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(r, 0x2), Op::imm1((bits >> 32) as u32)],
                );
                Ok(Val {
                    ty: Ty::Scalar(ScalarTy::Int64),
                    regs: vec![r],
                })
            }
            ExprKind::Uint64Lit(v) => {
                let r = self.alloc_temp();
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(r, 0x1), Op::imm1(*v as u32)],
                );
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(r, 0x2), Op::imm1((*v >> 32) as u32)],
                );
                Ok(Val {
                    ty: Ty::Scalar(ScalarTy::Uint64),
                    regs: vec![r],
                })
            }
            ExprKind::FloatLit(v) => {
                let r = self.alloc_temp();
                self.sm5
                    .emit_body(OP_MOV, false, false, &[Op::dst_r(r, 0x1), Op::imm_f(*v)]);
                Ok(Val {
                    ty: Ty::Scalar(ScalarTy::Float),
                    regs: vec![r],
                })
            }
            ExprKind::Ident(name) => {
                if let Some(v) = self.lookup_var_in_current_scope(name).cloned() {
                    return Ok(self.copy_val(&v));
                }
                if let Some((fv, _)) = self.lookup_this_field(name) {
                    return Ok(self.copy_val(&fv));
                }
                if self.active_this_ctx().is_some() {
                    if let Some(gv) = self.scopes.first().and_then(|s| s.get(name)).cloned() {
                        return Ok(self.copy_val(&gv));
                    }
                }
                if let Some((sys_reg, sys_ty)) = self.compute_sys_regs.get(name).cloned() {
                    let r = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[
                            Op::dst_r(r, ty_mask(&sys_ty)),
                            Op::sys_compute(sys_reg, [0, 1, 2, 3]),
                        ],
                    );
                    return Ok(Val {
                        ty: sys_ty,
                        regs: vec![r],
                    });
                }
                if let Some(dxr_val) = super::parser::dxr_builtin_const_u32(name) {
                    let r = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(r, 0x1), Op::imm1(dxr_val)],
                    );
                    return Ok(Val {
                        ty: Ty::Scalar(ScalarTy::Uint),
                        regs: vec![r],
                    });
                }
                if let Some((cb_idx, field)) = self.cb_field_map.get(name).cloned() {
                    let (sym_id, slot) = (self.cbuffers[cb_idx].sym_id, self.cbuffers[cb_idx].slot);
                    return self.load_from_cb(
                        sym_id,
                        slot,
                        field.vec4_idx,
                        field.comp,
                        &field.ty,
                        expr.span,
                    );
                }
                if let Some((cb_idx, elem_ty)) = self.cb_var_map.get(name).cloned() {
                    if self.cbuffers[cb_idx].array_len.is_some() {
                        return Err(self.err(
                            expr.span,
                            "X3000",
                            format!("ConstantBuffer array `{name}` must be indexed before use"),
                        ));
                    }
                    let (sym_id, slot) = (self.cbuffers[cb_idx].sym_id, self.cbuffers[cb_idx].slot);
                    return self.load_from_cb(sym_id, slot, 0, 0, &elem_ty, expr.span);
                }
                if let Some(tg) = self.tgsms.get(name).cloned() {
                    if tg.count > 1 {
                        let mut regs = Vec::new();
                        let i_reg = self.alloc_temp();
                        for i in 0..tg.count {
                            self.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[Op::dst_r(i_reg, 0x1), Op::imm1(i)],
                            );
                            let elem = self.load_from_structured(
                                false,
                                true,
                                0,
                                tg.slot,
                                i_reg,
                                0,
                                &tg.elem_ty,
                                expr.span,
                            )?;
                            regs.extend_from_slice(&elem.regs);
                        }
                        self.free_regs(&[i_reg]);
                        return Ok(Val {
                            ty: Ty::Array(Box::new(tg.elem_ty), tg.count as usize),
                            regs,
                        });
                    }
                    let z = self.alloc_temp();
                    self.sm5
                        .emit_body(OP_MOV, false, false, &[Op::dst_r(z, 0x1), Op::imm1(0)]);
                    let out = self.load_from_structured(
                        false,
                        true,
                        0,
                        tg.slot,
                        z,
                        0,
                        &tg.elem_ty,
                        expr.span,
                    )?;
                    self.free_regs(&[z]);
                    return Ok(out);
                }
                Err(self.err(
                    expr.span,
                    "X3004",
                    format!("undeclared identifier `{name}`"),
                ))
            }
            ExprKind::Cast(ty, inner) => {
                if ty.is_handle_resource() {
                    if let Some((heap, idx_inner, nu)) = peel_descriptor_heap_index(inner) {
                        if heap == "SamplerDescriptorHeap" && !matches!(ty, Ty::SamplerState { .. })
                        {
                            return Err(self.err(
                                expr.span,
                                "X3000",
                                "SamplerDescriptorHeap can only be cast to SamplerState or SamplerComparisonState",
                            ));
                        }
                        return self.eval_bindless_handle(ty, idx_inner, nu, expr.span);
                    }
                }
                if matches!(inner.kind, ExprKind::InitList(_)) {
                    return self.eval_init(ty, inner);
                }
                let is_zero_lit = match &inner.kind {
                    ExprKind::IntLit(0)
                    | ExprKind::UintLit(0)
                    | ExprKind::Int64Lit(0)
                    | ExprKind::Uint64Lit(0)
                    | ExprKind::BoolLit(false) => true,
                    ExprKind::FloatLit(f) => *f == 0.0,
                    _ => false,
                };
                if is_zero_lit {
                    return Ok(self.make_zero_val(ty));
                }
                let v = self.eval_expr(inner)?;
                let c = self.cast_val(&v, ty, expr.span)?;
                self.free_val(&v);
                Ok(c)
            }
            ExprKind::Construct(ty, args) => self.eval_construct(ty, args, expr.span),
            ExprKind::Member(base, field) => self.eval_member(base, field, expr.span),
            ExprKind::Index(base, idx_expr) => self.eval_index(base, idx_expr, expr.span),
            ExprKind::Call(name, args) => {
                if let Some((scope_idx, cur_struct, this_is_const)) = self.active_this_ctx() {
                    let cur_struct = cur_struct.to_owned();
                    if let Some((_, method_fn)) =
                        self.resolve_struct_method_exact(&cur_struct, name, args, expr.span)?
                    {
                        let this_expr = Expr::new(ExprKind::Ident("this".to_owned()), expr.span);
                        let mut visited = BTreeSet::new();
                        let mutates =
                            self.method_mutates_this(&cur_struct, &method_fn, &mut visited);
                        if mutates && this_is_const {
                            return Err(self.err(
                                expr.span,
                                "X3020",
                                format!(
                                    "cannot call mutating method `{cur_struct}.{name}` inside const method"
                                ),
                            ));
                        }
                        let _ = scope_idx;
                        return self.eval_struct_method_impl(
                            &this_expr,
                            &cur_struct,
                            &method_fn,
                            args,
                            expr.span,
                        );
                    }
                }
                if let Some(func) = self.resolve_user_overload(name, args, expr.span)? {
                    self.eval_user_call(&func, args, expr.span)
                } else {
                    eval_builtin_call(self, name, args, expr.span)
                }
            }
            ExprKind::MethodCall(obj, method, args) => {
                eval_method_call(self, obj, method, args, expr.span)
            }
            ExprKind::TemplatedMethodCall(obj, method, ty_arg, args) => {
                eval_templated_method_call(self, obj, method, ty_arg, args, expr.span)
            }
            ExprKind::Unary(op, inner) => self.eval_unary(*op, inner, expr.span),
            ExprKind::Binary(op, lhs, rhs) => self.eval_binary(*op, lhs, rhs, expr.span),
            ExprKind::Ternary(cond, t, f) => self.eval_ternary(cond, t, f, expr.span),
            ExprKind::Assign(op, lhs, rhs) => self.eval_assign(*op, lhs, rhs, expr.span),
            ExprKind::Comma(exprs) => {
                let mut last = self.make_zero_val(&Ty::Scalar(ScalarTy::Void));
                for (i, sub) in exprs.iter().enumerate() {
                    let v = self.eval_expr(sub)?;
                    if i + 1 < exprs.len() {
                        self.free_val(&v);
                    } else {
                        last = v;
                    }
                }
                Ok(last)
            }
            ExprKind::InitList(_) => Err(self.err(
                expr.span,
                "X3000",
                "initializer list only valid in variable declaration",
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_from_cb_dyn(
        &mut self,
        sym_id: u32,
        slot: u32,
        vec4_idx: u32,
        comp: u8,
        ty: &Ty,
        rel_reg: u32,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        match ty {
            Ty::Scalar(_) | Ty::Vec(_, _) => {
                let r = self.alloc_temp();
                let swz = [comp, comp + 1, comp + 2, comp + 3].map(|c| c.min(3));
                let cb_op = Op::src_cb_sm51_arr_rel(sym_id, slot, vec4_idx, rel_reg, 0, swz);
                self.sm5
                    .emit_body(OP_MOV, false, false, &[Op::dst_r(r, ty_mask(ty)), cb_op]);
                Ok(Val {
                    ty: ty.clone(),
                    regs: vec![r],
                })
            }
            Ty::Mat {
                elem,
                rows,
                cols,
                row_major,
            } => {
                let mut regs = Vec::with_capacity(usize::from(*rows));
                if *row_major {
                    for r_i in 0..u32::from(*rows) {
                        let r = self.alloc_temp();
                        let cb_op = Op::src_cb_sm51_arr_rel(
                            sym_id,
                            slot,
                            vec4_idx + r_i,
                            rel_reg,
                            0,
                            [0, 1, 2, 3],
                        );
                        self.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[Op::dst_r(r, ((1u32 << u32::from(*cols)) - 1) as u8), cb_op],
                        );
                        regs.push(r);
                    }
                } else {
                    let mut tmp_cols = Vec::with_capacity(usize::from(*cols));
                    for c_i in 0..u32::from(*cols) {
                        let tc = self.alloc_temp();
                        let cb_op = Op::src_cb_sm51_arr_rel(
                            sym_id,
                            slot,
                            vec4_idx + c_i,
                            rel_reg,
                            0,
                            [0, 1, 2, 3],
                        );
                        self.sm5
                            .emit_body(OP_MOV, false, false, &[Op::dst_r(tc, 0xF), cb_op]);
                        tmp_cols.push(tc);
                    }
                    for r_i in 0..*rows {
                        let dst = self.alloc_temp();
                        for c_i in 0..*cols {
                            self.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[
                                    Op::dst_r(dst, 1 << c_i),
                                    Op::src_r(tmp_cols[usize::from(c_i)], [r_i; 4]),
                                ],
                            );
                        }
                        regs.push(dst);
                    }
                    self.free_regs(&tmp_cols);
                }
                Ok(Val {
                    ty: Ty::Mat {
                        elem: *elem,
                        rows: *rows,
                        cols: *cols,
                        row_major: true,
                    },
                    regs,
                })
            }
            Ty::Struct(sname) => {
                let st =
                    self.structs.get(sname).cloned().ok_or_else(|| {
                        self.err(span, "X3000", format!("unknown struct `{sname}`"))
                    })?;
                let base_v = if comp > 0 { vec4_idx + 1 } else { vec4_idx };
                let (fields, _) =
                    pack_cbuffer_field_decls(&st.fields, &self.structs, &self.struct_layouts);
                let mut regs = Vec::new();
                for f in &st.fields {
                    if let Some(info) = fields.get(&f.name) {
                        let fv = self.load_from_cb_dyn(
                            sym_id,
                            slot,
                            base_v + info.vec4_idx,
                            info.comp,
                            &info.ty,
                            rel_reg,
                            span,
                        )?;
                        regs.extend_from_slice(&fv.regs);
                    }
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs,
                })
            }
            Ty::Array(elem, len) => {
                let mut regs = Vec::new();
                let mut cur_v = if comp > 0 { vec4_idx + 1 } else { vec4_idx };
                for _ in 0..*len {
                    let (_, _, nv, nc) =
                        pack_cbuffer_ty(elem, &self.structs, &self.struct_layouts, cur_v, 0);
                    let ev = self.load_from_cb_dyn(sym_id, slot, cur_v, 0, elem, rel_reg, span)?;
                    regs.extend_from_slice(&ev.regs);
                    cur_v = if nc > 0 { nv + 1 } else { nv };
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs,
                })
            }
            _ => Err(self.err(
                span,
                "X3000",
                "unsupported field type in dynamic ConstantBuffer load",
            )),
        }
    }

    pub fn load_from_cb(
        &mut self,
        sym_id: u32,
        slot: u32,
        vec4_idx: u32,
        comp: u8,
        ty: &Ty,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        match ty {
            Ty::Scalar(_) | Ty::Vec(_, _) => {
                let lanes = ty_lanes(ty);
                let r = self.alloc_temp();
                let swz = [comp, comp + 1, comp + 2, comp + 3].map(|c| c.min(3));
                let cb_op = self.op_cb(sym_id, slot, vec4_idx, swz);
                self.sm5
                    .emit_body(OP_MOV, false, false, &[Op::dst_r(r, ty_mask(ty)), cb_op]);
                let _ = lanes;
                Ok(Val {
                    ty: ty.clone(),
                    regs: vec![r],
                })
            }
            Ty::Mat {
                elem,
                rows,
                cols,
                row_major,
            } => {
                let mut regs = Vec::with_capacity(usize::from(*rows));
                if *row_major {
                    for r_i in 0..u32::from(*rows) {
                        let r = self.alloc_temp();
                        let cb_op = self.op_cb(sym_id, slot, vec4_idx + r_i, [0, 1, 2, 3]);
                        self.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[Op::dst_r(r, ((1u32 << u32::from(*cols)) - 1) as u8), cb_op],
                        );
                        regs.push(r);
                    }
                } else {
                    // column_major in CB -> transpose columns into rows
                    let mut tmp_cols = Vec::with_capacity(usize::from(*cols));
                    for c_i in 0..u32::from(*cols) {
                        let tc = self.alloc_temp();
                        let cb_op = self.op_cb(sym_id, slot, vec4_idx + c_i, [0, 1, 2, 3]);
                        self.sm5
                            .emit_body(OP_MOV, false, false, &[Op::dst_r(tc, 0xF), cb_op]);
                        tmp_cols.push(tc);
                    }
                    for r_i in 0..*rows {
                        let dst = self.alloc_temp();
                        for c_i in 0..*cols {
                            self.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[
                                    Op::dst_r(dst, 1 << c_i),
                                    Op::src_r(tmp_cols[usize::from(c_i)], [r_i; 4]),
                                ],
                            );
                        }
                        regs.push(dst);
                    }
                    self.free_regs(&tmp_cols);
                }
                Ok(Val {
                    ty: Ty::Mat {
                        elem: *elem,
                        rows: *rows,
                        cols: *cols,
                        row_major: true,
                    },
                    regs,
                })
            }
            Ty::Struct(sname) => {
                let st = self.structs.get(sname).cloned().ok_or_else(|| {
                    self.err(
                        span,
                        "X3000",
                        format!("unknown struct `{sname}` in cbuffer"),
                    )
                })?;
                let base_v = if comp > 0 { vec4_idx + 1 } else { vec4_idx };
                let mut cur_v = base_v;
                let mut cur_c = 0u8;
                let mut regs = Vec::new();
                for f in &st.fields {
                    let f_ty = if let Some(len) = f.array_len {
                        Ty::Array(Box::new(f.ty.clone()), len)
                    } else {
                        f.ty.clone()
                    };
                    let (start_v, start_c) = f
                        .packoffset
                        .map_or((cur_v, cur_c), |(rv, rc)| (base_v + rv, rc));
                    let (fv, fc, nv, nc) = pack_cbuffer_ty(
                        &f_ty,
                        &self.structs,
                        &self.struct_layouts,
                        start_v,
                        start_c,
                    );
                    cur_v = nv;
                    cur_c = nc;
                    let sub = self.load_from_cb(sym_id, slot, fv, fc, &f_ty, span)?;
                    regs.extend(sub.regs);
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs,
                })
            }
            Ty::Array(elem_ty, len) => {
                let mut cur_v = if comp > 0 { vec4_idx + 1 } else { vec4_idx };
                let mut regs = Vec::new();
                for _ in 0..*len {
                    let (_, _, nv, nc) =
                        pack_cbuffer_ty(elem_ty, &self.structs, &self.struct_layouts, cur_v, 0);
                    let sub = self.load_from_cb(sym_id, slot, cur_v, 0, elem_ty, span)?;
                    regs.extend(sub.regs);
                    cur_v = if nc > 0 { nv + 1 } else { nv };
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs,
                })
            }
            _ => Err(self.err(span, "X3000", "unsupported cbuffer field type")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_from_structured(
        &mut self,
        is_uav: bool,
        is_tgsm: bool,
        sym_id: u32,
        slot: u32,
        idx_reg: u32,
        byte_off: u32,
        ty: &Ty,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        self.load_from_structured_rel(
            is_uav, is_tgsm, sym_id, slot, None, idx_reg, byte_off, ty, span,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_from_structured_rel(
        &mut self,
        is_uav: bool,
        is_tgsm: bool,
        sym_id: u32,
        slot: u32,
        rel_reg: Option<u32>,
        idx_reg: u32,
        byte_off: u32,
        ty: &Ty,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        self.load_from_structured_rel_dyn(
            is_uav, is_tgsm, sym_id, slot, rel_reg, idx_reg, byte_off, None, ty, span,
        )
    }

    fn structured_off_op(&mut self, dyn_off: Option<u32>, byte_off: u32) -> (Op, Option<u32>) {
        if let Some(dreg) = dyn_off {
            if byte_off == 0 {
                (Op::src_r(dreg, [0, 0, 0, 0]), None)
            } else {
                let tmp = self.alloc_temp();
                self.sm5.emit_body(
                    OP_IADD,
                    false,
                    false,
                    &[
                        Op::dst_r(tmp, 0x1),
                        Op::src_r(dreg, [0, 0, 0, 0]),
                        Op::imm1(byte_off),
                    ],
                );
                (Op::src_r(tmp, [0, 0, 0, 0]), Some(tmp))
            }
        } else {
            (Op::imm1(byte_off), None)
        }
    }

    fn structured_elem_stride_bytes(
        &self,
        is_uav: bool,
        is_tgsm: bool,
        sym_id: u32,
        slot: u32,
    ) -> u32 {
        if is_tgsm {
            return self
                .tgsms
                .values()
                .find(|t| t.slot == slot)
                .map_or(4, |t| t.stride_bytes);
        }
        let res_match = self.resources.values().find(|r| {
            let res_is_uav = matches!(
                r.ty,
                Ty::RwStructuredBuffer(_)
                    | Ty::AppendStructuredBuffer(_)
                    | Ty::ConsumeStructuredBuffer(_)
            );
            let res_is_srv = matches!(r.ty, Ty::StructuredBuffer(_));
            if is_uav && !res_is_uav {
                return false;
            }
            if !is_uav && !res_is_srv {
                return false;
            }
            if sym_id != 0 && r.sym_id != 0 {
                r.sym_id == sym_id
            } else {
                r.slot == slot
            }
        });
        if let Some(res) = res_match {
            match &res.ty {
                Ty::StructuredBuffer(elem)
                | Ty::RwStructuredBuffer(elem)
                | Ty::AppendStructuredBuffer(elem)
                | Ty::ConsumeStructuredBuffer(elem) => self.byte_size_for(elem).max(2),
                _ => 4,
            }
        } else {
            4
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_unpack_16bit_half(
        &mut self,
        scalar: ScalarTy,
        dst_reg: u32,
        dst_lane: u8,
        word_reg: u32,
        word_lane: u8,
        const_shift: u32,
        shift_reg: Option<u32>,
    ) {
        let mask = 1u8 << dst_lane;
        let wl = [word_lane; 4];
        match (scalar, shift_reg, const_shift) {
            (ScalarTy::Float16, None, 0) => {
                self.sm5.emit_body(
                    OP_F16TOF32,
                    false,
                    false,
                    &[Op::dst_r(dst_reg, mask), Op::src_r(word_reg, wl)],
                );
            }
            (ScalarTy::Float16, None, 16) => {
                let tmp = self.alloc_temp();
                self.sm5.emit_body(
                    OP_USHR,
                    false,
                    false,
                    &[Op::dst_r(tmp, 0x1), Op::src_r(word_reg, wl), Op::imm1(16)],
                );
                self.sm5.emit_body(
                    OP_F16TOF32,
                    false,
                    false,
                    &[Op::dst_r(dst_reg, mask), Op::src_r(tmp, [0; 4])],
                );
                self.free_regs(&[tmp]);
            }
            (ScalarTy::Float16, Some(sh), _) => {
                let tmp = self.alloc_temp();
                self.sm5.emit_body(
                    OP_USHR,
                    false,
                    false,
                    &[
                        Op::dst_r(tmp, 0x1),
                        Op::src_r(word_reg, wl),
                        Op::src_r(sh, [0; 4]),
                    ],
                );
                self.sm5.emit_body(
                    OP_F16TOF32,
                    false,
                    false,
                    &[Op::dst_r(dst_reg, mask), Op::src_r(tmp, [0; 4])],
                );
                self.free_regs(&[tmp]);
            }
            (ScalarTy::Uint16, None, 0) => {
                self.sm5.emit_body(
                    OP_AND,
                    false,
                    false,
                    &[
                        Op::dst_r(dst_reg, mask),
                        Op::src_r(word_reg, wl),
                        Op::imm1(0xFFFF),
                    ],
                );
            }
            (ScalarTy::Uint16, None, 16) => {
                self.sm5.emit_body(
                    OP_USHR,
                    false,
                    false,
                    &[
                        Op::dst_r(dst_reg, mask),
                        Op::src_r(word_reg, wl),
                        Op::imm1(16),
                    ],
                );
            }
            (ScalarTy::Uint16, Some(sh), _) => {
                let tmp = self.alloc_temp();
                self.sm5.emit_body(
                    OP_USHR,
                    false,
                    false,
                    &[
                        Op::dst_r(tmp, 0x1),
                        Op::src_r(word_reg, wl),
                        Op::src_r(sh, [0; 4]),
                    ],
                );
                self.sm5.emit_body(
                    OP_AND,
                    false,
                    false,
                    &[
                        Op::dst_r(dst_reg, mask),
                        Op::src_r(tmp, [0; 4]),
                        Op::imm1(0xFFFF),
                    ],
                );
                self.free_regs(&[tmp]);
            }
            (ScalarTy::Int16, None, 0) => {
                let tmp = self.alloc_temp();
                self.sm5.emit_body(
                    OP_ISHL,
                    false,
                    false,
                    &[Op::dst_r(tmp, 0x1), Op::src_r(word_reg, wl), Op::imm1(16)],
                );
                self.sm5.emit_body(
                    OP_ISHR,
                    false,
                    false,
                    &[
                        Op::dst_r(dst_reg, mask),
                        Op::src_r(tmp, [0; 4]),
                        Op::imm1(16),
                    ],
                );
                self.free_regs(&[tmp]);
            }
            (ScalarTy::Int16, None, 16) => {
                self.sm5.emit_body(
                    OP_ISHR,
                    false,
                    false,
                    &[
                        Op::dst_r(dst_reg, mask),
                        Op::src_r(word_reg, wl),
                        Op::imm1(16),
                    ],
                );
            }
            (ScalarTy::Int16, Some(sh), _) => {
                let tmp = self.alloc_temp();
                self.sm5.emit_body(
                    OP_USHR,
                    false,
                    false,
                    &[
                        Op::dst_r(tmp, 0x1),
                        Op::src_r(word_reg, wl),
                        Op::src_r(sh, [0; 4]),
                    ],
                );
                self.sm5.emit_body(
                    OP_ISHL,
                    false,
                    false,
                    &[Op::dst_r(tmp, 0x1), Op::src_r(tmp, [0; 4]), Op::imm1(16)],
                );
                self.sm5.emit_body(
                    OP_ISHR,
                    false,
                    false,
                    &[
                        Op::dst_r(dst_reg, mask),
                        Op::src_r(tmp, [0; 4]),
                        Op::imm1(16),
                    ],
                );
                self.free_regs(&[tmp]);
            }
            _ => {}
        }
    }

    fn emit_pack_16bit_half(&mut self, scalar: ScalarTy, src_reg: u32, src_lane: u8) -> u32 {
        let dst = self.alloc_temp();
        match scalar {
            ScalarTy::Float16 => {
                self.sm5.emit_body(
                    OP_F32TOF16,
                    false,
                    false,
                    &[Op::dst_r(dst, 0x1), Op::src_r(src_reg, [src_lane; 4])],
                );
                self.sm5.emit_body(
                    OP_AND,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0x1),
                        Op::src_r(dst, [0; 4]),
                        Op::imm1(0xFFFF),
                    ],
                );
            }
            ScalarTy::Uint16 | ScalarTy::Int16 => {
                self.sm5.emit_body(
                    OP_AND,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0x1),
                        Op::src_r(src_reg, [src_lane; 4]),
                        Op::imm1(0xFFFF),
                    ],
                );
            }
            _ => {}
        }
        dst
    }

    fn emit_pack_16bit_pair(
        &mut self,
        scalar: ScalarTy,
        dst_reg: u32,
        dst_lane: u8,
        src_reg: u32,
        lo_lane: u8,
        hi_lane: u8,
    ) {
        let lo = self.emit_pack_16bit_half(scalar, src_reg, lo_lane);
        let hi = self.emit_pack_16bit_half(scalar, src_reg, hi_lane);
        self.sm5.emit_body(
            OP_ISHL,
            false,
            false,
            &[Op::dst_r(hi, 0x1), Op::src_r(hi, [0; 4]), Op::imm1(16)],
        );
        self.sm5.emit_body(
            OP_OR,
            false,
            false,
            &[
                Op::dst_r(dst_reg, 1 << dst_lane),
                Op::src_r(lo, [0; 4]),
                Op::src_r(hi, [0; 4]),
            ],
        );
        self.free_regs(&[lo, hi]);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_store_16bit_half_atomic(
        &mut self,
        is_tgsm: bool,
        sym_id: u32,
        slot: u32,
        rel_reg: Option<u32>,
        idx_reg: u32,
        off_op: Op,
        val16_reg: u32,
        const_shift: u32,
        shift_reg: Option<u32>,
    ) {
        let addr_pair = self.alloc_temp();
        self.sm5.emit_body(
            OP_MOV,
            false,
            false,
            &[Op::dst_r(addr_pair, 0x1), Op::src_r(idx_reg, [0; 4])],
        );
        self.sm5
            .emit_body(OP_MOV, false, false, &[Op::dst_r(addr_pair, 0x2), off_op]);
        let clear_reg = self.alloc_temp();
        let set_reg = self.alloc_temp();
        if let Some(sh) = shift_reg {
            let mask16 = self.alloc_temp();
            self.sm5.emit_body(
                OP_ISHL,
                false,
                false,
                &[
                    Op::dst_r(mask16, 0x1),
                    Op::imm1(0xFFFF),
                    Op::src_r(sh, [0; 4]),
                ],
            );
            self.sm5.emit_body(
                OP_XOR,
                false,
                false,
                &[
                    Op::dst_r(clear_reg, 0x1),
                    Op::src_r(mask16, [0; 4]),
                    Op::imm1(0xFFFF_FFFF),
                ],
            );
            self.sm5.emit_body(
                OP_ISHL,
                false,
                false,
                &[
                    Op::dst_r(set_reg, 0x1),
                    Op::src_r(val16_reg, [0; 4]),
                    Op::src_r(sh, [0; 4]),
                ],
            );
            self.free_regs(&[mask16]);
        } else {
            let clear_mask = !(0xFFFFu32 << const_shift);
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(clear_reg, 0x1), Op::imm1(clear_mask)],
            );
            if const_shift == 0 {
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(set_reg, 0x1), Op::src_r(val16_reg, [0; 4])],
                );
            } else {
                self.sm5.emit_body(
                    OP_ISHL,
                    false,
                    false,
                    &[
                        Op::dst_r(set_reg, 0x1),
                        Op::src_r(val16_reg, [0; 4]),
                        Op::imm1(const_shift),
                    ],
                );
            }
        }
        let res_and = if is_tgsm {
            Op::res_g_dst(slot, 0)
        } else {
            self.op_u_dst_rel(sym_id, slot, 0, rel_reg)
        };
        self.sm5.emit_body(
            OP_ATOMIC_AND,
            false,
            false,
            &[
                res_and,
                Op::src_r(addr_pair, [0, 1, 2, 3]),
                Op::src_r(clear_reg, [0; 4]),
            ],
        );
        let res_or = if is_tgsm {
            Op::res_g_dst(slot, 0)
        } else {
            self.op_u_dst_rel(sym_id, slot, 0, rel_reg)
        };
        self.sm5.emit_body(
            OP_ATOMIC_OR,
            false,
            false,
            &[
                res_or,
                Op::src_r(addr_pair, [0, 1, 2, 3]),
                Op::src_r(set_reg, [0; 4]),
            ],
        );
        self.free_regs(&[addr_pair, clear_reg, set_reg]);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_16bit_byte_addr_and_shift(
        &mut self,
        idx_reg: u32,
        stride_bytes: u32,
        dyn_off: Option<u32>,
        lane_byte_off: u32,
    ) -> (u32, u32) {
        let addr_tmp = self.alloc_temp();
        if stride_bytes % 4 != 0 {
            self.sm5.emit_body(
                OP_UMUL,
                false,
                false,
                &[
                    Op::null(),
                    Op::dst_r(addr_tmp, 0x1),
                    Op::src_r(idx_reg, [0; 4]),
                    Op::imm1(stride_bytes),
                ],
            );
        } else {
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(addr_tmp, 0x1), Op::imm1(0)],
            );
        }
        if let Some(dreg) = dyn_off {
            self.sm5.emit_body(
                OP_IADD,
                false,
                false,
                &[
                    Op::dst_r(addr_tmp, 0x1),
                    Op::src_r(addr_tmp, [0; 4]),
                    Op::src_r(dreg, [0; 4]),
                ],
            );
        }
        if lane_byte_off != 0 {
            self.sm5.emit_body(
                OP_IADD,
                false,
                false,
                &[
                    Op::dst_r(addr_tmp, 0x1),
                    Op::src_r(addr_tmp, [0; 4]),
                    Op::imm1(lane_byte_off),
                ],
            );
        }
        let sh_reg = self.alloc_temp();
        self.sm5.emit_body(
            OP_AND,
            false,
            false,
            &[
                Op::dst_r(sh_reg, 0x1),
                Op::src_r(addr_tmp, [0; 4]),
                Op::imm1(2),
            ],
        );
        self.sm5.emit_body(
            OP_ISHL,
            false,
            false,
            &[
                Op::dst_r(sh_reg, 0x1),
                Op::src_r(sh_reg, [0; 4]),
                Op::imm1(3),
            ],
        );
        (addr_tmp, sh_reg)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_from_structured_rel_dyn(
        &mut self,
        is_uav: bool,
        is_tgsm: bool,
        sym_id: u32,
        slot: u32,
        rel_reg: Option<u32>,
        idx_reg: u32,
        byte_off: u32,
        dyn_off: Option<u32>,
        ty: &Ty,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        let src_op = if is_tgsm {
            Op::res_g_src(slot, [0, 1, 2, 3])
        } else if is_uav {
            self.op_u_src_rel(sym_id, slot, [0, 1, 2, 3], rel_reg)
        } else {
            self.op_t_rel(sym_id, slot, [0, 1, 2, 3], rel_reg)
        };
        match ty {
            Ty::Scalar(s) | Ty::Vec(s, _)
                if matches!(s, ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16) =>
            {
                let scalar = *s;
                let n = match ty {
                    Ty::Scalar(_) => 1u32,
                    Ty::Vec(_, k) => u32::from(*k),
                    _ => unreachable!(),
                };
                let stride_bytes = self.structured_elem_stride_bytes(is_uav, is_tgsm, sym_id, slot);
                let out_reg = self.alloc_temp();
                if stride_bytes % 4 == 0 && dyn_off.is_none() && (byte_off & 3) == 0 && n >= 2 {
                    let word_mask = if n <= 2 { 0x1 } else { 0x3 };
                    let raw = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_LD_STRUCTURED,
                        false,
                        false,
                        &[
                            Op::dst_r(raw, word_mask),
                            Op::src_r(idx_reg, [0, 0, 0, 0]),
                            Op::imm1(byte_off),
                            src_op,
                        ],
                    );
                    for k in 0..n {
                        let w_lane = (k / 2) as u8;
                        let shift = (k & 1) * 16;
                        self.emit_unpack_16bit_half(
                            scalar, out_reg, k as u8, raw, w_lane, shift, None,
                        );
                    }
                    self.free_regs(&[raw]);
                } else {
                    for k in 0..n {
                        let lane_byte_off = byte_off + k * 2;
                        let raw = self.alloc_temp();
                        if stride_bytes % 4 == 0 && dyn_off.is_none() {
                            let aligned_off = lane_byte_off & !3;
                            let const_shift = (lane_byte_off & 2) * 8;
                            self.sm5.emit_body(
                                OP_LD_STRUCTURED,
                                false,
                                false,
                                &[
                                    Op::dst_r(raw, 0x1),
                                    Op::src_r(idx_reg, [0, 0, 0, 0]),
                                    Op::imm1(aligned_off),
                                    src_op,
                                ],
                            );
                            self.emit_unpack_16bit_half(
                                scalar,
                                out_reg,
                                k as u8,
                                raw,
                                0,
                                const_shift,
                                None,
                            );
                        } else {
                            let (addr_tmp, sh_reg) = self.emit_16bit_byte_addr_and_shift(
                                idx_reg,
                                stride_bytes,
                                dyn_off,
                                lane_byte_off,
                            );
                            let (off_op, tmp_off) = if stride_bytes % 4 == 0 {
                                let aligned = self.alloc_temp();
                                let (raw_off, ro_tmp) =
                                    self.structured_off_op(dyn_off, lane_byte_off);
                                self.sm5.emit_body(
                                    OP_AND,
                                    false,
                                    false,
                                    &[Op::dst_r(aligned, 0x1), raw_off, Op::imm1(!3u32)],
                                );
                                if let Some(t) = ro_tmp {
                                    self.free_regs(&[t]);
                                }
                                (Op::src_r(aligned, [0; 4]), Some(aligned))
                            } else {
                                self.structured_off_op(dyn_off, lane_byte_off)
                            };
                            self.sm5.emit_body(
                                OP_LD_STRUCTURED,
                                false,
                                false,
                                &[
                                    Op::dst_r(raw, 0x1),
                                    Op::src_r(idx_reg, [0, 0, 0, 0]),
                                    off_op,
                                    src_op,
                                ],
                            );
                            if let Some(t) = tmp_off {
                                self.free_regs(&[t]);
                            }
                            self.emit_unpack_16bit_half(
                                scalar,
                                out_reg,
                                k as u8,
                                raw,
                                0,
                                0,
                                Some(sh_reg),
                            );
                            self.free_regs(&[addr_tmp, sh_reg]);
                        }
                        self.free_regs(&[raw]);
                    }
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs: vec![out_reg],
                })
            }
            Ty::Scalar(_) | Ty::Vec(_, _) => {
                let r = self.alloc_temp();
                let mask = ty_mask(ty);
                let (off_op, tmp_off) = self.structured_off_op(dyn_off, byte_off);
                self.sm5.emit_body(
                    OP_LD_STRUCTURED,
                    false,
                    false,
                    &[
                        Op::dst_r(r, mask),
                        Op::src_r(idx_reg, [0, 0, 0, 0]),
                        off_op,
                        src_op,
                    ],
                );
                if let Some(t) = tmp_off {
                    self.free_regs(&[t]);
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs: vec![r],
                })
            }
            Ty::Mat {
                elem,
                rows,
                cols,
                row_major,
            } => {
                let mut regs = Vec::with_capacity(usize::from(*rows));
                let row_mask = ((1u32 << u32::from(*cols)) - 1) as u8;
                if *row_major {
                    for r_i in 0..u32::from(*rows) {
                        let r = self.alloc_temp();
                        let (off_op, tmp_off) =
                            self.structured_off_op(dyn_off, byte_off + r_i * u32::from(*cols) * 4);
                        self.sm5.emit_body(
                            OP_LD_STRUCTURED,
                            false,
                            false,
                            &[
                                Op::dst_r(r, row_mask),
                                Op::src_r(idx_reg, [0, 0, 0, 0]),
                                off_op,
                                src_op,
                            ],
                        );
                        if let Some(t) = tmp_off {
                            self.free_regs(&[t]);
                        }
                        regs.push(r);
                    }
                } else {
                    let mut tmp_cols = Vec::with_capacity(usize::from(*cols));
                    let col_mask = ((1u32 << u32::from(*rows)) - 1) as u8;
                    for c_i in 0..u32::from(*cols) {
                        let tc = self.alloc_temp();
                        let (off_op, tmp_off) =
                            self.structured_off_op(dyn_off, byte_off + c_i * u32::from(*rows) * 4);
                        self.sm5.emit_body(
                            OP_LD_STRUCTURED,
                            false,
                            false,
                            &[
                                Op::dst_r(tc, col_mask),
                                Op::src_r(idx_reg, [0, 0, 0, 0]),
                                off_op,
                                src_op,
                            ],
                        );
                        if let Some(t) = tmp_off {
                            self.free_regs(&[t]);
                        }
                        tmp_cols.push(tc);
                    }
                    for r_i in 0..*rows {
                        let dst = self.alloc_temp();
                        for c_i in 0..*cols {
                            self.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[
                                    Op::dst_r(dst, 1 << c_i),
                                    Op::src_r(tmp_cols[usize::from(c_i)], [r_i; 4]),
                                ],
                            );
                        }
                        regs.push(dst);
                    }
                    self.free_regs(&tmp_cols);
                }
                Ok(Val {
                    ty: Ty::Mat {
                        elem: *elem,
                        rows: *rows,
                        cols: *cols,
                        row_major: true,
                    },
                    regs,
                })
            }
            Ty::Struct(sname) => {
                let layout = self
                    .struct_layouts
                    .get(sname)
                    .ok_or_else(|| self.err(span, "X3000", "unknown struct"))?
                    .clone();
                let mut regs = Vec::new();
                for fname in &layout.field_order {
                    let fl = &layout.fields[fname];
                    let fv = self.load_from_structured_rel_dyn(
                        is_uav,
                        is_tgsm,
                        sym_id,
                        slot,
                        rel_reg,
                        idx_reg,
                        byte_off + fl.byte_offset,
                        dyn_off,
                        &fl.ty,
                        span,
                    )?;
                    regs.extend_from_slice(&fv.regs);
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs,
                })
            }
            Ty::Array(elem_ty, len) => {
                let elem_stride = self.byte_size_for(elem_ty);
                let mut regs = Vec::new();
                for i in 0..*len {
                    let ev = self.load_from_structured_rel_dyn(
                        is_uav,
                        is_tgsm,
                        sym_id,
                        slot,
                        rel_reg,
                        idx_reg,
                        byte_off + (i as u32) * elem_stride,
                        dyn_off,
                        elem_ty,
                        span,
                    )?;
                    regs.extend_from_slice(&ev.regs);
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs,
                })
            }
            _ => Err(self.err(span, "X3000", "unsupported structured buffer element type")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn store_to_structured(
        &mut self,
        is_tgsm: bool,
        sym_id: u32,
        slot: u32,
        idx_reg: u32,
        byte_off: u32,
        val: &Val,
        span: Span,
    ) -> Result<(), HlslCompileError> {
        self.store_to_structured_typed(is_tgsm, sym_id, slot, idx_reg, byte_off, val, &val.ty, span)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn store_to_structured_typed(
        &mut self,
        is_tgsm: bool,
        sym_id: u32,
        slot: u32,
        idx_reg: u32,
        byte_off: u32,
        val: &Val,
        dst_ty: &Ty,
        span: Span,
    ) -> Result<(), HlslCompileError> {
        self.store_to_structured_typed_rel(
            is_tgsm, sym_id, slot, None, idx_reg, byte_off, val, dst_ty, span,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn store_to_structured_typed_rel(
        &mut self,
        is_tgsm: bool,
        sym_id: u32,
        slot: u32,
        rel_reg: Option<u32>,
        idx_reg: u32,
        byte_off: u32,
        val: &Val,
        dst_ty: &Ty,
        span: Span,
    ) -> Result<(), HlslCompileError> {
        self.store_to_structured_typed_rel_dyn(
            is_tgsm, sym_id, slot, rel_reg, idx_reg, byte_off, None, val, dst_ty, span,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn store_to_structured_typed_rel_dyn(
        &mut self,
        is_tgsm: bool,
        sym_id: u32,
        slot: u32,
        rel_reg: Option<u32>,
        idx_reg: u32,
        byte_off: u32,
        dyn_off: Option<u32>,
        val: &Val,
        dst_ty: &Ty,
        span: Span,
    ) -> Result<(), HlslCompileError> {
        match dst_ty {
            Ty::Scalar(s) | Ty::Vec(s, _)
                if matches!(s, ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16) =>
            {
                let scalar = *s;
                let n = match dst_ty {
                    Ty::Scalar(_) => 1u32,
                    Ty::Vec(_, k) => u32::from(*k),
                    _ => unreachable!(),
                };
                let stride_bytes = self.structured_elem_stride_bytes(true, is_tgsm, sym_id, slot);
                if stride_bytes % 4 == 0 && dyn_off.is_none() && (byte_off & 3) == 0 {
                    if n >= 2 {
                        let packed = self.alloc_temp();
                        let pair_count = n / 2;
                        for p in 0..pair_count {
                            self.emit_pack_16bit_pair(
                                scalar,
                                packed,
                                p as u8,
                                val.regs[0],
                                (p * 2) as u8,
                                (p * 2 + 1) as u8,
                            );
                        }
                        let mask = if pair_count == 1 { 0x1 } else { 0x3 };
                        let dst_op = if is_tgsm {
                            Op::res_g_dst(slot, mask)
                        } else {
                            self.op_u_dst_rel(sym_id, slot, mask, rel_reg)
                        };
                        self.sm5.emit_body(
                            OP_STORE_STRUCTURED,
                            false,
                            false,
                            &[
                                dst_op,
                                Op::src_r(idx_reg, [0, 0, 0, 0]),
                                Op::imm1(byte_off),
                                Op::src_r(packed, [0, 1, 2, 3]),
                            ],
                        );
                        self.free_regs(&[packed]);
                    }
                    if (n & 1) != 0 {
                        let tail_lane = (n - 1) as u8;
                        let tail_off = byte_off + (n - 1) * 2;
                        let v16 = self.emit_pack_16bit_half(scalar, val.regs[0], tail_lane);
                        self.emit_store_16bit_half_atomic(
                            is_tgsm,
                            sym_id,
                            slot,
                            rel_reg,
                            idx_reg,
                            Op::imm1(tail_off),
                            v16,
                            0,
                            None,
                        );
                        self.free_regs(&[v16]);
                    }
                } else {
                    for k in 0..n {
                        let lane_byte_off = byte_off + k * 2;
                        let v16 = self.emit_pack_16bit_half(scalar, val.regs[0], k as u8);
                        if stride_bytes % 4 == 0 && dyn_off.is_none() {
                            let aligned_off = lane_byte_off & !3;
                            let const_shift = (lane_byte_off & 2) * 8;
                            self.emit_store_16bit_half_atomic(
                                is_tgsm,
                                sym_id,
                                slot,
                                rel_reg,
                                idx_reg,
                                Op::imm1(aligned_off),
                                v16,
                                const_shift,
                                None,
                            );
                        } else {
                            let (addr_tmp, sh_reg) = self.emit_16bit_byte_addr_and_shift(
                                idx_reg,
                                stride_bytes,
                                dyn_off,
                                lane_byte_off,
                            );
                            let (off_op, tmp_off) = if stride_bytes % 4 == 0 {
                                let aligned = self.alloc_temp();
                                let (raw_off, ro_tmp) =
                                    self.structured_off_op(dyn_off, lane_byte_off);
                                self.sm5.emit_body(
                                    OP_AND,
                                    false,
                                    false,
                                    &[Op::dst_r(aligned, 0x1), raw_off, Op::imm1(!3u32)],
                                );
                                if let Some(t) = ro_tmp {
                                    self.free_regs(&[t]);
                                }
                                (Op::src_r(aligned, [0; 4]), Some(aligned))
                            } else {
                                self.structured_off_op(dyn_off, lane_byte_off)
                            };
                            self.emit_store_16bit_half_atomic(
                                is_tgsm,
                                sym_id,
                                slot,
                                rel_reg,
                                idx_reg,
                                off_op,
                                v16,
                                0,
                                Some(sh_reg),
                            );
                            if let Some(t) = tmp_off {
                                self.free_regs(&[t]);
                            }
                            self.free_regs(&[addr_tmp, sh_reg]);
                        }
                        self.free_regs(&[v16]);
                    }
                }
                Ok(())
            }
            Ty::Scalar(_) | Ty::Vec(_, _) => {
                let mask = ty_mask(dst_ty);
                let dst_op = if is_tgsm {
                    Op::res_g_dst(slot, mask)
                } else {
                    self.op_u_dst_rel(sym_id, slot, mask, rel_reg)
                };
                let (off_op, tmp_off) = self.structured_off_op(dyn_off, byte_off);
                self.sm5.emit_body(
                    OP_STORE_STRUCTURED,
                    false,
                    false,
                    &[
                        dst_op,
                        Op::src_r(idx_reg, [0, 0, 0, 0]),
                        off_op,
                        Op::src_r(val.regs[0], [0, 1, 2, 3]),
                    ],
                );
                if let Some(t) = tmp_off {
                    self.free_regs(&[t]);
                }
                Ok(())
            }
            Ty::Mat {
                rows,
                cols,
                row_major,
                ..
            } => {
                let row_mask = ((1u32 << u32::from(*cols)) - 1) as u8;
                let col_mask = ((1u32 << u32::from(*rows)) - 1) as u8;
                if *row_major {
                    for r_i in 0..u32::from(*rows) {
                        let dst_op = if is_tgsm {
                            Op::res_g_dst(slot, row_mask)
                        } else {
                            self.op_u_dst_rel(sym_id, slot, row_mask, rel_reg)
                        };
                        let (off_op, tmp_off) =
                            self.structured_off_op(dyn_off, byte_off + r_i * u32::from(*cols) * 4);
                        self.sm5.emit_body(
                            OP_STORE_STRUCTURED,
                            false,
                            false,
                            &[
                                dst_op,
                                Op::src_r(idx_reg, [0, 0, 0, 0]),
                                off_op,
                                Op::src_r(val.regs[r_i as usize], [0, 1, 2, 3]),
                            ],
                        );
                        if let Some(t) = tmp_off {
                            self.free_regs(&[t]);
                        }
                    }
                } else {
                    for c_i in 0..*cols {
                        let tc = self.alloc_temp();
                        for r_i in 0..*rows {
                            self.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[
                                    Op::dst_r(tc, 1 << r_i),
                                    Op::src_r(val.regs[usize::from(r_i)], [c_i; 4]),
                                ],
                            );
                        }
                        let dst_op = if is_tgsm {
                            Op::res_g_dst(slot, col_mask)
                        } else {
                            self.op_u_dst_rel(sym_id, slot, col_mask, rel_reg)
                        };
                        let (off_op, tmp_off) = self.structured_off_op(
                            dyn_off,
                            byte_off + u32::from(c_i) * u32::from(*rows) * 4,
                        );
                        self.sm5.emit_body(
                            OP_STORE_STRUCTURED,
                            false,
                            false,
                            &[
                                dst_op,
                                Op::src_r(idx_reg, [0, 0, 0, 0]),
                                off_op,
                                Op::src_r(tc, [0, 1, 2, 3]),
                            ],
                        );
                        if let Some(t) = tmp_off {
                            self.free_regs(&[t]);
                        }
                        self.free_regs(&[tc]);
                    }
                }
                Ok(())
            }
            Ty::Struct(sname) => {
                let layout = self
                    .struct_layouts
                    .get(sname)
                    .ok_or_else(|| self.err(span, "X3000", "unknown struct"))?
                    .clone();
                let ranges = self.struct_field_reg_ranges(sname);
                for fname in &layout.field_order {
                    let fl = &layout.fields[fname];
                    let (f_ty, sr, er) = &ranges[fname];
                    let sub = Val {
                        ty: f_ty.clone(),
                        regs: val.regs[*sr..*er].to_vec(),
                    };
                    self.store_to_structured_typed_rel_dyn(
                        is_tgsm,
                        sym_id,
                        slot,
                        rel_reg,
                        idx_reg,
                        byte_off + fl.byte_offset,
                        dyn_off,
                        &sub,
                        &fl.ty,
                        span,
                    )?;
                }
                Ok(())
            }
            Ty::Array(elem_ty, len) => {
                let elem_stride = self.byte_size_for(elem_ty);
                let elem_regs = self.reg_count_for(elem_ty);
                for i in 0..*len {
                    let sub = Val {
                        ty: (**elem_ty).clone(),
                        regs: val.regs[i * elem_regs..(i + 1) * elem_regs].to_vec(),
                    };
                    self.store_to_structured_typed_rel_dyn(
                        is_tgsm,
                        sym_id,
                        slot,
                        rel_reg,
                        idx_reg,
                        byte_off + (i as u32) * elem_stride,
                        dyn_off,
                        &sub,
                        elem_ty,
                        span,
                    )?;
                }
                Ok(())
            }
            _ => Err(self.err(span, "X3000", "unsupported structured store type")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_from_raw_typed(
        &mut self,
        is_uav: bool,
        sym_id: u32,
        slot: u32,
        rel_reg: Option<u32>,
        base_addr_reg: u32,
        byte_off: u32,
        ty: &Ty,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        let emit_ld = |l: &mut Self, off: u32, mask: u8| -> u32 {
            let dst = l.alloc_temp();
            let (addr_op, tmp_addr) = if off == 0 {
                (Op::src_r(base_addr_reg, [0, 0, 0, 0]), None)
            } else {
                let t = l.alloc_temp();
                l.sm5.emit_body(
                    OP_IADD,
                    false,
                    false,
                    &[
                        Op::dst_r(t, 0x1),
                        Op::src_r(base_addr_reg, [0, 0, 0, 0]),
                        Op::imm1(off),
                    ],
                );
                (Op::src_r(t, [0, 0, 0, 0]), Some(t))
            };
            let res_op = if is_uav {
                l.op_u_src_rel(sym_id, slot, [0, 1, 2, 3], rel_reg)
            } else {
                l.op_t_rel(sym_id, slot, [0, 1, 2, 3], rel_reg)
            };
            l.sm5.emit_body(
                OP_LD_RAW,
                false,
                false,
                &[Op::dst_r(dst, mask), addr_op, res_op],
            );
            if let Some(t) = tmp_addr {
                l.free_regs(&[t]);
            }
            dst
        };
        match ty {
            Ty::Scalar(s) => {
                if *s == ScalarTy::Void {
                    return Err(self.err(span, "X3017", "ByteAddressBuffer.Load<void> is invalid"));
                }
                let mask = if matches!(s, ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) {
                    0x3
                } else {
                    0x1
                };
                let dst = emit_ld(self, byte_off, mask);
                if *s == ScalarTy::Bool {
                    self.sm5.emit_body(
                        OP_INE,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, 0x1),
                            Op::src_r(dst, [0, 0, 0, 0]),
                            Op::imm1(0),
                        ],
                    );
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs: vec![dst],
                })
            }
            Ty::Vec(s, n) => {
                if matches!(s, ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) {
                    if *n > 2 {
                        return Err(self.err(
                            span,
                            "X3017",
                            format!(
                                "ByteAddressBuffer.Load<double{n}> is not supported (max double2)"
                            ),
                        ));
                    }
                    let mask = ((1u32 << u32::from(*n * 2)) - 1) as u8;
                    let dst = emit_ld(self, byte_off, mask);
                    return Ok(Val {
                        ty: ty.clone(),
                        regs: vec![dst],
                    });
                }
                let mask = ((1u32 << u32::from(*n)) - 1) as u8;
                let dst = emit_ld(self, byte_off, mask);
                if *s == ScalarTy::Bool {
                    self.sm5.emit_body(
                        OP_INE,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, mask),
                            Op::src_r(dst, [0, 1, 2, 3]),
                            Op::imm1(0),
                        ],
                    );
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs: vec![dst],
                })
            }
            Ty::Mat {
                elem,
                rows,
                cols,
                row_major,
            } => {
                let mut regs = Vec::with_capacity(usize::from(*rows));
                if *row_major {
                    let row_mask = ((1u32 << u32::from(*cols)) - 1) as u8;
                    for r_i in 0..u32::from(*rows) {
                        let dst = emit_ld(self, byte_off + r_i * u32::from(*cols) * 4, row_mask);
                        regs.push(dst);
                    }
                } else {
                    let col_mask = ((1u32 << u32::from(*rows)) - 1) as u8;
                    let mut tmp_cols = Vec::with_capacity(usize::from(*cols));
                    for c_i in 0..u32::from(*cols) {
                        let tc = emit_ld(self, byte_off + c_i * u32::from(*rows) * 4, col_mask);
                        tmp_cols.push(tc);
                    }
                    for r_i in 0..*rows {
                        let dst = self.alloc_temp();
                        for c_i in 0..*cols {
                            self.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[
                                    Op::dst_r(dst, 1 << c_i),
                                    Op::src_r(tmp_cols[usize::from(c_i)], [r_i; 4]),
                                ],
                            );
                        }
                        regs.push(dst);
                    }
                    self.free_regs(&tmp_cols);
                }
                Ok(Val {
                    ty: Ty::Mat {
                        elem: *elem,
                        rows: *rows,
                        cols: *cols,
                        row_major: true,
                    },
                    regs,
                })
            }
            Ty::Struct(sname) => {
                let layout = self
                    .struct_layouts
                    .get(sname)
                    .ok_or_else(|| self.err(span, "X3000", format!("unknown struct `{sname}`")))?
                    .clone();
                let mut regs = Vec::new();
                for fname in &layout.field_order {
                    let fl = &layout.fields[fname];
                    let fv = self.load_from_raw_typed(
                        is_uav,
                        sym_id,
                        slot,
                        rel_reg,
                        base_addr_reg,
                        byte_off + fl.byte_offset,
                        &fl.ty,
                        span,
                    )?;
                    regs.extend_from_slice(&fv.regs);
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs,
                })
            }
            Ty::Array(elem_ty, len) => {
                let elem_stride = self.byte_size_for(elem_ty);
                let mut regs = Vec::new();
                for i in 0..*len {
                    let ev = self.load_from_raw_typed(
                        is_uav,
                        sym_id,
                        slot,
                        rel_reg,
                        base_addr_reg,
                        byte_off + (i as u32) * elem_stride,
                        elem_ty,
                        span,
                    )?;
                    regs.extend_from_slice(&ev.regs);
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs,
                })
            }
            _ => Err(self.err(
                span,
                "X3017",
                format!("unsupported ByteAddressBuffer.Load<T> type `{ty:?}`"),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn store_to_raw_typed(
        &mut self,
        sym_id: u32,
        slot: u32,
        rel_reg: Option<u32>,
        base_addr_reg: u32,
        byte_off: u32,
        val: &Val,
        dst_ty: &Ty,
        span: Span,
    ) -> Result<(), HlslCompileError> {
        let emit_st = |l: &mut Self, off: u32, mask: u8, src_reg: u32| {
            let (addr_op, tmp_addr) = if off == 0 {
                (Op::src_r(base_addr_reg, [0, 0, 0, 0]), None)
            } else {
                let t = l.alloc_temp();
                l.sm5.emit_body(
                    OP_IADD,
                    false,
                    false,
                    &[
                        Op::dst_r(t, 0x1),
                        Op::src_r(base_addr_reg, [0, 0, 0, 0]),
                        Op::imm1(off),
                    ],
                );
                (Op::src_r(t, [0, 0, 0, 0]), Some(t))
            };
            l.sm5.emit_body(
                OP_STORE_RAW,
                false,
                false,
                &[
                    l.op_u_dst_rel(sym_id, slot, mask, rel_reg),
                    addr_op,
                    Op::src_r(src_reg, [0, 1, 2, 3]),
                ],
            );
            if let Some(t) = tmp_addr {
                l.free_regs(&[t]);
            }
        };
        match dst_ty {
            Ty::Scalar(s) => {
                if *s == ScalarTy::Void {
                    return Err(self.err(
                        span,
                        "X3017",
                        "RWByteAddressBuffer.Store<void> is invalid",
                    ));
                }
                let mask = if matches!(s, ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) {
                    0x3
                } else {
                    0x1
                };
                if *s == ScalarTy::Bool {
                    let norm = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_AND,
                        false,
                        false,
                        &[
                            Op::dst_r(norm, 0x1),
                            Op::src_r(val.regs[0], [0, 0, 0, 0]),
                            Op::imm1(1),
                        ],
                    );
                    emit_st(self, byte_off, mask, norm);
                    self.free_regs(&[norm]);
                } else {
                    emit_st(self, byte_off, mask, val.regs[0]);
                }
                Ok(())
            }
            Ty::Vec(s, n) => {
                if matches!(s, ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) && *n > 2 {
                    return Err(self.err(
                        span,
                        "X3017",
                        format!(
                            "RWByteAddressBuffer.Store<64-bit vec{n}> is not supported (max 2)"
                        ),
                    ));
                }
                let mask = if matches!(s, ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) {
                    ((1u32 << u32::from(*n * 2)) - 1) as u8
                } else {
                    ((1u32 << u32::from(*n)) - 1) as u8
                };
                if *s == ScalarTy::Bool {
                    let norm = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_AND,
                        false,
                        false,
                        &[
                            Op::dst_r(norm, mask),
                            Op::src_r(val.regs[0], [0, 1, 2, 3]),
                            Op::imm1(1),
                        ],
                    );
                    emit_st(self, byte_off, mask, norm);
                    self.free_regs(&[norm]);
                } else {
                    emit_st(self, byte_off, mask, val.regs[0]);
                }
                Ok(())
            }
            Ty::Mat {
                rows,
                cols,
                row_major,
                ..
            } => {
                if *row_major {
                    let row_mask = ((1u32 << u32::from(*cols)) - 1) as u8;
                    for r_i in 0..u32::from(*rows) {
                        emit_st(
                            self,
                            byte_off + r_i * u32::from(*cols) * 4,
                            row_mask,
                            val.regs[r_i as usize],
                        );
                    }
                } else {
                    let col_mask = ((1u32 << u32::from(*rows)) - 1) as u8;
                    for c_i in 0..*cols {
                        let tc = self.alloc_temp();
                        for r_i in 0..*rows {
                            self.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[
                                    Op::dst_r(tc, 1 << r_i),
                                    Op::src_r(val.regs[usize::from(r_i)], [c_i; 4]),
                                ],
                            );
                        }
                        emit_st(
                            self,
                            byte_off + u32::from(c_i) * u32::from(*rows) * 4,
                            col_mask,
                            tc,
                        );
                        self.free_regs(&[tc]);
                    }
                }
                Ok(())
            }
            Ty::Struct(sname) => {
                let layout = self
                    .struct_layouts
                    .get(sname)
                    .ok_or_else(|| self.err(span, "X3000", format!("unknown struct `{sname}`")))?
                    .clone();
                let ranges = self.struct_field_reg_ranges(sname);
                for fname in &layout.field_order {
                    let fl = &layout.fields[fname];
                    let (f_ty, sr, er) = &ranges[fname];
                    let sub = Val {
                        ty: f_ty.clone(),
                        regs: val.regs[*sr..*er].to_vec(),
                    };
                    self.store_to_raw_typed(
                        sym_id,
                        slot,
                        rel_reg,
                        base_addr_reg,
                        byte_off + fl.byte_offset,
                        &sub,
                        &fl.ty,
                        span,
                    )?;
                }
                Ok(())
            }
            Ty::Array(elem_ty, len) => {
                let elem_stride = self.byte_size_for(elem_ty);
                let elem_regs = self.reg_count_for(elem_ty);
                for i in 0..*len {
                    let sub = Val {
                        ty: (**elem_ty).clone(),
                        regs: val.regs[i * elem_regs..(i + 1) * elem_regs].to_vec(),
                    };
                    self.store_to_raw_typed(
                        sym_id,
                        slot,
                        rel_reg,
                        base_addr_reg,
                        byte_off + (i as u32) * elem_stride,
                        &sub,
                        elem_ty,
                        span,
                    )?;
                }
                Ok(())
            }
            _ => Err(self.err(
                span,
                "X3017",
                format!("unsupported RWByteAddressBuffer.Store<T> type `{dst_ty:?}`"),
            )),
        }
    }

    pub fn struct_field_reg_ranges(&self, sname: &str) -> BTreeMap<String, (Ty, usize, usize)> {
        let mut out = BTreeMap::new();
        if let Some(st) = self.structs.get(sname) {
            let mut cur = 0usize;
            for f in &st.fields {
                let fty = if let Some(n) = f.array_len {
                    Ty::Array(Box::new(f.ty.clone()), n)
                } else {
                    f.ty.clone()
                };
                let cnt = self.reg_count_for(&fty);
                out.insert(f.name.clone(), (fty, cur, cur + cnt));
                cur += cnt;
            }
        }
        out
    }

    fn eval_construct(
        &mut self,
        ty: &Ty,
        args: &[Expr],
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        let target_s = ty.scalar_kind().unwrap_or(ScalarTy::Float);
        let needed = match ty {
            Ty::Scalar(_) => 1usize,
            Ty::Vec(_, n) => usize::from(*n),
            Ty::Mat { rows, cols, .. } => usize::from(*rows) * usize::from(*cols),
            _ => return Err(self.err(span, "X3000", "cannot construct non-numeric type")),
        };
        let mut flat_regs = Vec::new();
        let mut evaluated = Vec::with_capacity(args.len());
        for a in args {
            evaluated.push(self.eval_expr(a)?);
        }
        // Single-scalar conversion constructor (e.g. `uint64_t(x)`, `int64_t(x)`, `uint(x64)`).
        if matches!(ty, Ty::Scalar(_)) && evaluated.len() == 1 {
            let res = self.cast_val(&evaluated[0], ty, span);
            self.free_val(&evaluated[0]);
            return res;
        }
        // Single-scalar broadcast: `float3(0.0)`, `double4(1.0)`
        if evaluated.len() == 1 && matches!(evaluated[0].ty, Ty::Scalar(_)) && needed > 1 {
            if matches!(ty, Ty::Vec(s, _) if is_64bit_scalar(*s))
                || matches!(evaluated[0].ty, Ty::Scalar(s) if is_64bit_scalar(s))
            {
                let res = self.cast_val(&evaluated[0], ty, span);
                self.free_val(&evaluated[0]);
                return res;
            }
            let tmp = self.alloc_temp();
            let es = evaluated[0].ty.scalar_kind().unwrap_or(ScalarTy::Float);
            self.convert_reg_vec(es, evaluated[0].regs[0], target_s, tmp, 1, span)?;
            self.free_val(&evaluated[0]);
            if let Ty::Mat { rows, cols, .. } = ty {
                let mut mregs = Vec::new();
                for _ in 0..*rows {
                    let mr = self.alloc_temp();
                    let mask = ((1u32 << u32::from(*cols)) - 1) as u8;
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(mr, mask), Op::src_r(tmp, [0, 0, 0, 0])],
                    );
                    mregs.push(mr);
                }
                self.free_regs(&[tmp]);
                return Ok(Val {
                    ty: ty.clone(),
                    regs: mregs,
                });
            }
            let dst = self.alloc_temp();
            let mask = ((1u32 << needed) - 1) as u8;
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst, mask), Op::src_r(tmp, [0, 0, 0, 0])],
            );
            self.free_regs(&[tmp]);
            return Ok(Val {
                ty: ty.clone(),
                regs: vec![dst],
            });
        }

        // 64-bit vector construction (e.g. `double2(a, b)`, `double3(a, b, c)`, `double4(d2, e, f)`).
        if matches!(ty, Ty::Vec(s, _) if is_64bit_scalar(*s)) {
            let mut lanes64: Vec<u32> = Vec::new();
            for v in &evaluated {
                let es = v.ty.scalar_kind().ok_or_else(|| {
                    self.err(span, "X3017", "non-numeric argument in constructor")
                })?;
                match &v.ty {
                    Ty::Scalar(_) => {
                        let tr = self.alloc_temp();
                        self.convert_scalar_to_temp(es, v.regs[0], 0, target_s, tr, 0, span)?;
                        lanes64.push(tr);
                    }
                    Ty::Vec(_, n) => {
                        for c in 0..*n {
                            let sr = if is_64bit_scalar(es) {
                                v.regs[usize::from(c / 2)]
                            } else {
                                v.regs[0]
                            };
                            let sl = if is_64bit_scalar(es) { c % 2 } else { c };
                            let tr = self.alloc_temp();
                            self.convert_scalar_to_temp(es, sr, sl, target_s, tr, 0, span)?;
                            lanes64.push(tr);
                        }
                    }
                    _ => {}
                }
            }
            for v in &evaluated {
                self.free_val(v);
            }
            if lanes64.len() < needed {
                self.free_regs(&lanes64);
                return Err(self.err(
                    span,
                    "X3014",
                    format!(
                        "constructor needs {needed} components, got {}",
                        lanes64.len()
                    ),
                ));
            }
            let out_regs = self.alloc_temps_for(ty);
            for lane in 0..needed {
                let dr = out_regs[lane / 2];
                let slot = (lane % 2) as u8;
                let swz = if slot == 1 {
                    [0, 1, 0, 1]
                } else {
                    [0, 1, 2, 3]
                };
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[
                        Op::dst_r(dr, 0x3u8 << (slot * 2)),
                        Op::src_r(lanes64[lane], swz),
                    ],
                );
            }
            self.free_regs(&lanes64);
            return Ok(Val {
                ty: ty.clone(),
                regs: out_regs,
            });
        }

        // Flatten all arguments into scalar regs converted to target_s
        for v in &evaluated {
            let es = v
                .ty
                .scalar_kind()
                .ok_or_else(|| self.err(span, "X3017", "non-numeric argument in constructor"))?;
            match &v.ty {
                Ty::Scalar(_) if is_64bit_scalar(es) => {
                    let tr = self.alloc_temp();
                    self.convert_scalar_to_temp(es, v.regs[0], 0, target_s, tr, 0, span)?;
                    flat_regs.push((tr, 0u8));
                }
                Ty::Scalar(_) => {
                    let tr = self.alloc_temp();
                    self.convert_reg_vec(es, v.regs[0], target_s, tr, 1, span)?;
                    flat_regs.push((tr, 0u8));
                }
                Ty::Vec(_, n) if is_64bit_scalar(es) => {
                    let tr = self.alloc_temp();
                    for c in 0..*n {
                        let sr = v.regs[usize::from(c / 2)];
                        self.convert_scalar_to_temp(es, sr, c % 2, target_s, tr, c, span)?;
                        flat_regs.push((tr, c));
                    }
                }
                Ty::Vec(_, n) => {
                    let tr = self.alloc_temp();
                    self.convert_reg_vec(es, v.regs[0], target_s, tr, *n, span)?;
                    for c in 0..*n {
                        flat_regs.push((tr, c));
                    }
                }
                Ty::Mat { rows, cols, .. } => {
                    for &v_reg in v.regs.iter().take(usize::from(*rows)) {
                        let tr = self.alloc_temp();
                        self.convert_reg_vec(es, v_reg, target_s, tr, *cols, span)?;
                        for c in 0..*cols {
                            flat_regs.push((tr, c));
                        }
                    }
                }
                _ => {}
            }
        }
        for v in &evaluated {
            self.free_val(v);
        }

        if !flat_regs.is_empty() && matches!(ty, Ty::Scalar(_)) {
            let dst = self.alloc_temp();
            let (sr, sc) = flat_regs[0];
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst, 0x1), Op::src_r(sr, [sc; 4])],
            );
            let mut freed = BTreeSet::new();
            for (r, _) in flat_regs {
                if freed.insert(r) {
                    self.free_regs(&[r]);
                }
            }
            return Ok(Val {
                ty: ty.clone(),
                regs: vec![dst],
            });
        }
        if flat_regs.len() < needed {
            return Err(self.err(
                span,
                "X3014",
                format!(
                    "constructor needs {needed} components, got {}",
                    flat_regs.len()
                ),
            ));
        }

        match ty {
            Ty::Vec(_, n) => {
                let dst = self.alloc_temp();
                for lane in 0..*n {
                    let (sr, sc) = flat_regs[usize::from(lane)];
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(dst, 1 << lane), Op::src_r(sr, [sc; 4])],
                    );
                }
                let mut freed = BTreeSet::new();
                for (r, _) in flat_regs {
                    if freed.insert(r) {
                        self.free_regs(&[r]);
                    }
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs: vec![dst],
                })
            }
            Ty::Mat { rows, cols, .. } => {
                let mut out_regs = Vec::with_capacity(usize::from(*rows));
                let mut k = 0usize;
                for _ in 0..*rows {
                    let dst = self.alloc_temp();
                    for c in 0..*cols {
                        let (sr, sc) = flat_regs[k];
                        k += 1;
                        self.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[Op::dst_r(dst, 1 << c), Op::src_r(sr, [sc; 4])],
                        );
                    }
                    out_regs.push(dst);
                }
                let mut freed = BTreeSet::new();
                for (r, _) in flat_regs {
                    if freed.insert(r) {
                        self.free_regs(&[r]);
                    }
                }
                Ok(Val {
                    ty: ty.clone(),
                    regs: out_regs,
                })
            }
            _ => unreachable!(),
        }
    }

    fn eval_member(
        &mut self,
        base: &Expr,
        field: &str,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        if let Some((ty, heap, idx_inner, nu)) = peel_typed_descriptor_heap(base) {
            if let Ty::ConstantBuffer(elem_ty) = ty {
                if heap == "SamplerDescriptorHeap" {
                    return Err(self.err(
                        span,
                        "X3000",
                        "SamplerDescriptorHeap cannot be cast to ConstantBuffer",
                    ));
                }
                let hval = self.eval_bindless_handle(ty, idx_inner, nu, span)?;
                let r0 = hval.regs[0];
                let res = if let Some((cb_idx, _, _)) = self.bindless_cb_sources.get(&r0).cloned() {
                    let (sym_id, slot) = (self.cbuffers[cb_idx].sym_id, self.cbuffers[cb_idx].slot);
                    if let Some(info) = self.cbuffers[cb_idx].fields.get(field).cloned() {
                        self.load_from_cb_dyn(
                            sym_id,
                            slot,
                            info.vec4_idx,
                            info.comp,
                            &info.ty,
                            r0,
                            span,
                        )
                    } else if !matches!(elem_ty.as_ref(), Ty::Struct(_)) {
                        let cb_val =
                            self.load_from_cb_dyn(sym_id, slot, 0, 0, elem_ty, r0, span)?;
                        let swz = self.eval_swizzle_or_field(&cb_val, field, span);
                        self.free_val(&cb_val);
                        swz
                    } else {
                        Err(self.err(
                            span,
                            "X3018",
                            format!("bindless ConstantBuffer has no field `{field}`"),
                        ))
                    }
                } else {
                    Err(self.err(span, "X3000", "failed to resolve bindless ConstantBuffer"))
                };
                self.free_val(&hval);
                return res;
            }
        }
        if let ExprKind::Ident(cb_var) = &base.kind {
            if let Some(v) = self.lookup_var(cb_var).cloned() {
                if let Some(&r0) = v.regs.first() {
                    if let Some((cb_idx, elem_ty, _)) = self.bindless_cb_sources.get(&r0).cloned() {
                        let (sym_id, slot) =
                            (self.cbuffers[cb_idx].sym_id, self.cbuffers[cb_idx].slot);
                        if let Some(info) = self.cbuffers[cb_idx].fields.get(field).cloned() {
                            return self.load_from_cb_dyn(
                                sym_id,
                                slot,
                                info.vec4_idx,
                                info.comp,
                                &info.ty,
                                r0,
                                span,
                            );
                        }
                        if !matches!(elem_ty, Ty::Struct(_)) {
                            let cb_val =
                                self.load_from_cb_dyn(sym_id, slot, 0, 0, &elem_ty, r0, span)?;
                            let swz = self.eval_swizzle_or_field(&cb_val, field, span);
                            self.free_val(&cb_val);
                            return swz;
                        }
                        return Err(self.err(
                            span,
                            "X3018",
                            format!("ConstantBuffer `{cb_var}` has no field `{field}`"),
                        ));
                    }
                }
            }
            if let Some((cb_idx, elem_ty)) = self.cb_var_map.get(cb_var).cloned() {
                if self.cbuffers[cb_idx].array_len.is_some() {
                    return Err(self.err(
                        span,
                        "X3000",
                        format!(
                            "ConstantBuffer array `{cb_var}` must be indexed before member access"
                        ),
                    ));
                }
                let (sym_id, slot) = (self.cbuffers[cb_idx].sym_id, self.cbuffers[cb_idx].slot);
                if let Some(info) = self.cbuffers[cb_idx].fields.get(field).cloned() {
                    return self.load_from_cb(
                        sym_id,
                        slot,
                        info.vec4_idx,
                        info.comp,
                        &info.ty,
                        span,
                    );
                }
                if !matches!(elem_ty, Ty::Struct(_)) {
                    // Fall through to scalar/vec swizzle on `elem_ty`
                } else {
                    return Err(self.err(
                        span,
                        "X3018",
                        format!("ConstantBuffer `{cb_var}` has no field `{field}`"),
                    ));
                }
            }
        }
        // ConstantBuffer<T> array element member access: `cbs[k].field`
        if let ExprKind::Index(arr_expr, idx_expr) = &base.kind {
            if let ExprKind::Ident(cb_var) = &arr_expr.kind {
                if let Some((cb_idx, elem_ty)) = self.cb_var_map.get(cb_var).cloned() {
                    let cb = &self.cbuffers[cb_idx];
                    if let Some(len) = cb.array_len {
                        let ci = eval_const_i64(idx_expr).ok_or_else(|| {
                            self.err(
                                idx_expr.span,
                                "X3000",
                                format!("dynamic index into ConstantBuffer array `{cb_var}` is unsupported"),
                            )
                        })?;
                        if ci < 0 || (ci as usize) >= len {
                            return Err(self.err(
                                idx_expr.span,
                                "X3504",
                                format!("ConstantBuffer array index {ci} out of bounds for `{cb_var}`[{len}]"),
                            ));
                        }
                        let sym_id = cb.sym_id;
                        let slot = cb.slot.saturating_add(ci as u32);
                        if let Some(info) = cb.fields.get(field).cloned() {
                            return self.load_from_cb(
                                sym_id,
                                slot,
                                info.vec4_idx,
                                info.comp,
                                &info.ty,
                                span,
                            );
                        }
                        if matches!(elem_ty, Ty::Struct(_)) {
                            return Err(self.err(
                                span,
                                "X3018",
                                format!("ConstantBuffer `{cb_var}` has no field `{field}`"),
                            ));
                        }
                    }
                }
            }
        }

        // Fast path: `buf[idx].field` or `bufs[k][idx].field` avoids loading unused fields of `Struct`
        if let ExprKind::Index(arr_expr, idx_expr) = &base.kind {
            if let Some(res) = self.try_resolve_resource_array_elem(arr_expr)? {
                if let Ty::StructuredBuffer(elem) | Ty::RwStructuredBuffer(elem) = &res.ty {
                    if let Ty::Struct(sname) = elem.as_ref() {
                        if let Some(fl) = self
                            .struct_layouts
                            .get(sname)
                            .and_then(|l| l.fields.get(field))
                            .cloned()
                        {
                            let iv = self.eval_expr(idx_expr)?;
                            let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), span)?;
                            self.free_val(&iv);
                            let loaded = self.load_from_structured_rel(
                                matches!(res.ty, Ty::RwStructuredBuffer(_)),
                                false,
                                res.sym_id,
                                res.slot,
                                res.rel_reg,
                                iu.regs[0],
                                fl.byte_offset,
                                &fl.ty,
                                span,
                            )?;
                            self.free_val(&iu);
                            if let Some(tv) = &res.tmp_val {
                                self.free_val(tv);
                            }
                            return Ok(loaded);
                        }
                    }
                }
                if let Some(tv) = &res.tmp_val {
                    self.free_val(tv);
                }
            }
        }

        let bv = self.eval_expr(base)?;
        match &bv.ty {
            Ty::Struct(sname) => {
                let ranges = self.struct_field_reg_ranges(sname);
                let (fty, sr, er) = ranges.get(field).cloned().ok_or_else(|| {
                    self.err(
                        span,
                        "X3018",
                        format!("struct `{sname}` has no field `{field}`"),
                    )
                })?;
                let sub = Val {
                    ty: fty,
                    regs: bv.regs[sr..er].to_vec(),
                };
                let res = self.copy_val(&sub);
                self.free_val(&bv);
                Ok(res)
            }
            Ty::Scalar(s) | Ty::Vec(s, _) => {
                let lanes = parse_swizzle_str(field).ok_or_else(|| {
                    self.err(span, "X3018", format!("invalid swizzle `.{field}`"))
                })?;
                let max_lane = match &bv.ty {
                    Ty::Scalar(_) => 0,
                    Ty::Vec(_, n) => n - 1,
                    _ => 3,
                };
                if lanes.iter().any(|&l| l > max_lane) {
                    return Err(self.err(
                        span,
                        "X3018",
                        format!("swizzle `.{field}` component out of bounds"),
                    ));
                }
                let out_ty = if lanes.len() == 1 {
                    Ty::Scalar(*s)
                } else {
                    Ty::Vec(*s, lanes.len() as u8)
                };
                if is_64bit_scalar(*s) {
                    let out_regs = self.alloc_temps_for(&out_ty);
                    for (dst_idx, &src_lane) in lanes.iter().enumerate() {
                        let sr = bv.regs[usize::from(src_lane / 2)];
                        let sb = (src_lane % 2) * 2;
                        let dr = out_regs[dst_idx / 2];
                        let db = ((dst_idx % 2) * 2) as u8;
                        let swz = if db == 2 {
                            [0, 1, sb, sb + 1]
                        } else {
                            [sb, sb + 1, 0, 1]
                        };
                        self.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[Op::dst_r(dr, 0x3u8 << db), Op::src_r(sr, swz)],
                        );
                    }
                    self.free_val(&bv);
                    return Ok(Val {
                        ty: out_ty,
                        regs: out_regs,
                    });
                }
                let dst = self.alloc_temp();
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, ty_mask(&out_ty)),
                        Op::src_r(bv.regs[0], swizzle_4(&lanes)),
                    ],
                );
                self.free_val(&bv);
                Ok(Val {
                    ty: out_ty,
                    regs: vec![dst],
                })
            }
            _ => Err(self.err(
                span,
                "X3018",
                format!("cannot access member `.{field}` on {:?}", bv.ty),
            )),
        }
    }

    fn eval_index(
        &mut self,
        base: &Expr,
        idx_expr: &Expr,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        if let Some(res) = self.try_resolve_resource_array_elem(base)? {
            if let Some((elem, coord_comps, _, _)) = rw_tex_info(&res.ty) {
                let cv = self.eval_expr(idx_expr)?;
                let coord_ty = if coord_comps == 1 {
                    Ty::Scalar(ScalarTy::Int)
                } else {
                    Ty::Vec(ScalarTy::Int, coord_comps)
                };
                let ci = self.cast_val(&cv, &coord_ty, span)?;
                self.free_val(&cv);
                let dst = self.alloc_temp();
                self.sm5.emit_body(
                    OP_LD_UAV_TYPED,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0xF),
                        Op::src_r(ci.regs[0], uav_coord_swz(coord_comps)),
                        self.op_u_src_rel(res.sym_id, res.slot, [0, 1, 2, 3], res.rel_reg),
                    ],
                );
                self.free_val(&ci);
                if let Some(tv) = &res.tmp_val {
                    self.free_val(tv);
                }
                return Ok(Val {
                    ty: elem.clone(),
                    regs: vec![dst],
                });
            }
            let iv = self.eval_expr(idx_expr)?;
            let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), span)?;
            self.free_val(&iv);
            let out = match &res.ty {
                Ty::StructuredBuffer(elem) => self.load_from_structured_rel(
                    false,
                    false,
                    res.sym_id,
                    res.slot,
                    res.rel_reg,
                    iu.regs[0],
                    0,
                    elem,
                    span,
                )?,
                Ty::RwStructuredBuffer(elem) => self.load_from_structured_rel(
                    true,
                    false,
                    res.sym_id,
                    res.slot,
                    res.rel_reg,
                    iu.regs[0],
                    0,
                    elem,
                    span,
                )?,
                Ty::Buffer(elem) => {
                    let dst = self.alloc_temp();
                    self.sm5.emit_body(
                        crate::dxbc::SM5_OP_LD,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, 0xF),
                            Op::src_r(iu.regs[0], [0, 0, 0, 0]),
                            self.op_t_rel(res.sym_id, res.slot, [0, 1, 2, 3], res.rel_reg),
                        ],
                    );
                    Val {
                        ty: (**elem).clone(),
                        regs: vec![dst],
                    }
                }
                Ty::RwBuffer(elem) => {
                    let dst = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_LD_UAV_TYPED,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, 0xF),
                            Op::src_r(iu.regs[0], [0, 0, 0, 0]),
                            self.op_u_src_rel(res.sym_id, res.slot, [0, 1, 2, 3], res.rel_reg),
                        ],
                    );
                    Val {
                        ty: (**elem).clone(),
                        regs: vec![dst],
                    }
                }
                _ => {
                    self.free_val(&iu);
                    if let Some(tv) = &res.tmp_val {
                        self.free_val(tv);
                    }
                    return Err(self.err(span, "X3000", "resource is not indexable"));
                }
            };
            self.free_val(&iu);
            if let Some(tv) = &res.tmp_val {
                self.free_val(tv);
            }
            return Ok(out);
        }
        if let ExprKind::Ident(name) = &base.kind {
            if let Some((cb_idx, elem_ty)) = self.cb_var_map.get(name).cloned() {
                let cb = &self.cbuffers[cb_idx];
                if let Some(len) = cb.array_len {
                    let ci = eval_const_i64(idx_expr).ok_or_else(|| {
                        self.err(
                            idx_expr.span,
                            "X3000",
                            format!(
                                "dynamic index into ConstantBuffer array `{name}` is unsupported"
                            ),
                        )
                    })?;
                    if ci < 0 || (ci as usize) >= len {
                        return Err(self.err(
                            idx_expr.span,
                            "X3504",
                            format!(
                                "ConstantBuffer array index {ci} out of bounds for `{name}`[{len}]"
                            ),
                        ));
                    }
                    let sym_id = cb.sym_id;
                    let slot = cb.slot.saturating_add(ci as u32);
                    return self.load_from_cb(sym_id, slot, 0, 0, &elem_ty, span);
                }
            }
            if let Some(res) = self.lookup_resource(name) {
                if matches!(res.ty, Ty::SamplerState { .. }) {
                    let (idx_inner, _) = peel_non_uniform(idx_expr);
                    let iv = self.eval_expr(idx_inner)?;
                    let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), span)?;
                    self.free_val(&iv);
                    let idx_reg = iu.regs[0];
                    self.sampler_dyn_sources
                        .insert(idx_reg, (res.name.clone(), res.sym_id, res.slot));
                    return Ok(Val {
                        ty: res.ty.clone(),
                        regs: vec![idx_reg],
                    });
                }
                return Err(self.err(span, "X3000", "resource is not indexable"));
            }
            if let Some(tg) = self.tgsms.get(name).cloned() {
                let iv = self.eval_expr(idx_expr)?;
                let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), span)?;
                self.free_val(&iv);
                let out = self.load_from_structured(
                    false,
                    true,
                    0,
                    tg.slot,
                    iu.regs[0],
                    0,
                    &tg.elem_ty,
                    span,
                )?;
                self.free_val(&iu);
                return Ok(out);
            }
        }

        let bv = self.eval_expr(base)?;
        match &bv.ty {
            Ty::Array(elem_ty, len) => {
                let elem_regs = self.reg_count_for(elem_ty);
                if let Some(const_i) = eval_const_i64(idx_expr) {
                    let i = const_i.clamp(0, (*len as i64) - 1) as usize;
                    let sub = Val {
                        ty: (**elem_ty).clone(),
                        regs: bv.regs[i * elem_regs..(i + 1) * elem_regs].to_vec(),
                    };
                    let copied = self.copy_val(&sub);
                    self.free_val(&bv);
                    return Ok(copied);
                }
                let iv = self.eval_expr(idx_expr)?;
                let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), span)?;
                self.free_val(&iv);
                let res = self.make_zero_val(elem_ty);
                let movc_mask = match elem_ty.as_ref() {
                    Ty::Scalar(_) | Ty::Vec(_, _) => ty_mask(elem_ty),
                    _ => 0xF,
                };
                for i in 0..*len {
                    let cond = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_IEQ,
                        false,
                        false,
                        &[
                            Op::dst_r(cond, 0x1),
                            Op::src_r(iu.regs[0], [0, 0, 0, 0]),
                            Op::imm1(i as u32),
                        ],
                    );
                    for (j, &dst_r) in res.regs.iter().enumerate() {
                        let src_r = bv.regs[i * elem_regs + j];
                        self.sm5.emit_body(
                            OP_MOVC,
                            false,
                            false,
                            &[
                                Op::dst_r(dst_r, movc_mask),
                                Op::src_r(cond, [0, 0, 0, 0]),
                                Op::src_r(src_r, [0, 1, 2, 3]),
                                Op::src_r(dst_r, [0, 1, 2, 3]),
                            ],
                        );
                    }
                    self.free_regs(&[cond]);
                }
                self.free_val(&iu);
                self.free_val(&bv);
                Ok(res)
            }
            Ty::Mat {
                elem, rows, cols, ..
            } => {
                let row_ty = Ty::Vec(*elem, *cols);
                if let Some(const_i) = eval_const_i64(idx_expr) {
                    let i = const_i.clamp(0, i64::from(*rows) - 1) as usize;
                    let sub = Val {
                        ty: row_ty,
                        regs: vec![bv.regs[i]],
                    };
                    let copied = self.copy_val(&sub);
                    self.free_val(&bv);
                    return Ok(copied);
                }
                let iv = self.eval_expr(idx_expr)?;
                let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), span)?;
                self.free_val(&iv);
                let mask = ty_mask(&row_ty);
                let dst = self.alloc_temp();
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(dst, mask), Op::imm4([0, 0, 0, 0])],
                );
                for (r_i, &row_reg) in bv.regs.iter().enumerate().take(usize::from(*rows)) {
                    let cond = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_IEQ,
                        false,
                        false,
                        &[
                            Op::dst_r(cond, 0x1),
                            Op::src_r(iu.regs[0], [0, 0, 0, 0]),
                            Op::imm1(r_i as u32),
                        ],
                    );
                    self.sm5.emit_body(
                        OP_MOVC,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, mask),
                            Op::src_r(cond, [0, 0, 0, 0]),
                            Op::src_r(row_reg, [0, 1, 2, 3]),
                            Op::src_r(dst, [0, 1, 2, 3]),
                        ],
                    );
                    self.free_regs(&[cond]);
                }
                self.free_val(&iu);
                self.free_val(&bv);
                Ok(Val {
                    ty: row_ty,
                    regs: vec![dst],
                })
            }
            Ty::Vec(elem, n) => {
                let lane_ty = Ty::Scalar(*elem);
                if let Some(const_i) = eval_const_i64(idx_expr) {
                    let lane = const_i.clamp(0, i64::from(*n) - 1) as u8;
                    let dst = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, 0x1),
                            Op::src_r(bv.regs[0], [lane, lane, lane, lane]),
                        ],
                    );
                    self.free_val(&bv);
                    return Ok(Val {
                        ty: lane_ty,
                        regs: vec![dst],
                    });
                }
                let iv = self.eval_expr(idx_expr)?;
                let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), span)?;
                self.free_val(&iv);
                let dst = self.alloc_temp();
                self.sm5
                    .emit_body(OP_MOV, false, false, &[Op::dst_r(dst, 0x1), Op::imm1(0)]);
                for lane in 0..*n {
                    let cond = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_IEQ,
                        false,
                        false,
                        &[
                            Op::dst_r(cond, 0x1),
                            Op::src_r(iu.regs[0], [0, 0, 0, 0]),
                            Op::imm1(u32::from(lane)),
                        ],
                    );
                    self.sm5.emit_body(
                        OP_MOVC,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, 0x1),
                            Op::src_r(cond, [0, 0, 0, 0]),
                            Op::src_r(bv.regs[0], [lane, lane, lane, lane]),
                            Op::src_r(dst, [0, 0, 0, 0]),
                        ],
                    );
                    self.free_regs(&[cond]);
                }
                self.free_val(&iu);
                self.free_val(&bv);
                Ok(Val {
                    ty: lane_ty,
                    regs: vec![dst],
                })
            }
            _ => Err(self.err(span, "X3000", format!("cannot index into {:?}", bv.ty))),
        }
    }

    pub fn resolve_lvalue(&mut self, expr: &Expr) -> Result<LValue, HlslCompileError> {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if let Some((_scope_idx, _cur_struct, this_is_const)) = self.active_this_ctx() {
                    if let Some(v) = self.lookup_var_in_current_scope(name).cloned() {
                        if this_is_const && name == "this" {
                            return Err(self.err(
                                expr.span,
                                "X3020",
                                "cannot modify `this` inside const method",
                            ));
                        }
                        return Ok(LValue::Regs {
                            ty: v.ty,
                            regs: v.regs,
                            mask: None,
                        });
                    }
                    if let Some((fv, is_const)) = self.lookup_this_field(name) {
                        if is_const {
                            return Err(self.err(
                                expr.span,
                                "X3020",
                                format!("cannot modify member `{name}` inside const method"),
                            ));
                        }
                        return Ok(LValue::Regs {
                            ty: fv.ty,
                            regs: fv.regs,
                            mask: None,
                        });
                    }
                    if let Some(gv) = self.scopes.first().and_then(|s| s.get(name)).cloned() {
                        return Ok(LValue::Regs {
                            ty: gv.ty,
                            regs: gv.regs,
                            mask: None,
                        });
                    }
                } else if let Some(v) = self.lookup_var(name).cloned() {
                    return Ok(LValue::Regs {
                        ty: v.ty,
                        regs: v.regs,
                        mask: None,
                    });
                }
                if let Some(tg) = self.tgsms.get(name).cloned() {
                    if tg.count > 1 {
                        return Ok(LValue::TgsmArray {
                            slot: tg.slot,
                            elem_ty: tg.elem_ty,
                            count: tg.count,
                        });
                    }
                    let z = self.alloc_temp();
                    self.sm5
                        .emit_body(OP_MOV, false, false, &[Op::dst_r(z, 0x1), Op::imm1(0)]);
                    return Ok(LValue::StructBuf {
                        is_uav: false,
                        is_tgsm: true,
                        sym_id: 0,
                        slot: tg.slot,
                        rel_reg: None,
                        idx_reg: z,
                        byte_off: 0,
                        dyn_byte_off: None,
                        ty: tg.elem_ty,
                        mask: None,
                    });
                }
                Err(self.err(
                    expr.span,
                    "X3025",
                    format!("lvalue `{name}` not found or read-only"),
                ))
            }
            ExprKind::Member(base, field) => {
                if let ExprKind::Index(arr_expr, idx_expr) = &base.kind {
                    if let Some(res) = self.try_resolve_resource_array_elem(arr_expr)? {
                        if let Ty::RwStructuredBuffer(elem) = &res.ty {
                            if let Ty::Struct(sname) = elem.as_ref() {
                                if let Some(fl) = self
                                    .struct_layouts
                                    .get(sname)
                                    .and_then(|l| l.fields.get(field))
                                    .cloned()
                                {
                                    let iv = self.eval_expr(idx_expr)?;
                                    let iu =
                                        self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), expr.span)?;
                                    self.free_val(&iv);
                                    return Ok(LValue::StructBuf {
                                        is_uav: true,
                                        is_tgsm: false,
                                        sym_id: res.sym_id,
                                        slot: res.slot,
                                        rel_reg: res.rel_reg,
                                        idx_reg: iu.regs[0],
                                        byte_off: fl.byte_offset,
                                        dyn_byte_off: None,
                                        ty: fl.ty,
                                        mask: None,
                                    });
                                }
                            }
                        }
                        if let Some(tv) = &res.tmp_val {
                            self.free_val(tv);
                        }
                    }
                }
                match self.resolve_lvalue(base)? {
                    LValue::Regs {
                        ty,
                        regs,
                        mask: None,
                    } => match &ty {
                        Ty::Struct(sname) => {
                            let ranges = self.struct_field_reg_ranges(sname);
                            let (fty, sr, er) = ranges.get(field).cloned().ok_or_else(|| {
                                self.err(expr.span, "X3018", format!("unknown field `{field}`"))
                            })?;
                            Ok(LValue::Regs {
                                ty: fty,
                                regs: regs[sr..er].to_vec(),
                                mask: None,
                            })
                        }
                        Ty::Vec(s, _) | Ty::Scalar(s) => {
                            let lanes = parse_swizzle_str(field).ok_or_else(|| {
                                self.err(
                                    expr.span,
                                    "X3018",
                                    format!("invalid write swizzle `.{field}`"),
                                )
                            })?;
                            let sub_ty = if lanes.len() == 1 {
                                Ty::Scalar(*s)
                            } else {
                                Ty::Vec(*s, lanes.len() as u8)
                            };
                            Ok(LValue::Regs {
                                ty: sub_ty,
                                regs,
                                mask: Some(lanes),
                            })
                        }
                        _ => Err(self.err(expr.span, "X3025", "invalid member lvalue")),
                    },
                    LValue::DynMatRow {
                        elem,
                        rows,
                        cols,
                        row_regs,
                        row_idx_reg,
                        mask: None,
                    } => {
                        let lanes = parse_swizzle_str(field).ok_or_else(|| {
                            self.err(
                                expr.span,
                                "X3018",
                                format!("invalid write swizzle `.{field}`"),
                            )
                        })?;
                        Ok(LValue::DynMatRow {
                            elem,
                            rows,
                            cols,
                            row_regs,
                            row_idx_reg,
                            mask: Some(lanes),
                        })
                    }
                    LValue::StructBuf {
                        is_uav,
                        is_tgsm,
                        sym_id,
                        slot,
                        rel_reg,
                        idx_reg,
                        byte_off,
                        dyn_byte_off,
                        ty,
                        mask: None,
                    } => match &ty {
                        Ty::Struct(sname) => {
                            let fl = self
                                .struct_layouts
                                .get(sname)
                                .and_then(|l| l.fields.get(field))
                                .cloned()
                                .ok_or_else(|| {
                                    self.err(expr.span, "X3018", format!("unknown field `{field}`"))
                                })?;
                            Ok(LValue::StructBuf {
                                is_uav,
                                is_tgsm,
                                sym_id,
                                slot,
                                rel_reg,
                                idx_reg,
                                byte_off: byte_off + fl.byte_offset,
                                dyn_byte_off,
                                ty: fl.ty,
                                mask: None,
                            })
                        }
                        Ty::Vec(_, _) | Ty::Scalar(_) => {
                            let lanes = parse_swizzle_str(field).ok_or_else(|| {
                                self.err(
                                    expr.span,
                                    "X3018",
                                    format!("invalid write swizzle `.{field}`"),
                                )
                            })?;
                            Ok(LValue::StructBuf {
                                is_uav,
                                is_tgsm,
                                sym_id,
                                slot,
                                rel_reg,
                                idx_reg,
                                byte_off,
                                dyn_byte_off,
                                ty,
                                mask: Some(lanes),
                            })
                        }
                        _ => Err(self.err(expr.span, "X3025", "invalid member lvalue")),
                    },
                    LValue::UavTyped {
                        sym_id,
                        slot,
                        rel_reg,
                        coord_reg,
                        coord_comps,
                        elem_ty,
                        mask: None,
                    } => match &elem_ty {
                        Ty::Vec(_, _) | Ty::Scalar(_) => {
                            let lanes = parse_swizzle_str(field).ok_or_else(|| {
                                self.err(
                                    expr.span,
                                    "X3018",
                                    format!("invalid write swizzle `.{field}`"),
                                )
                            })?;
                            Ok(LValue::UavTyped {
                                sym_id,
                                slot,
                                rel_reg,
                                coord_reg,
                                coord_comps,
                                elem_ty,
                                mask: Some(lanes),
                            })
                        }
                        _ => Err(self.err(expr.span, "X3025", "invalid member lvalue")),
                    },
                    _ => Err(self.err(expr.span, "X3025", "nested write swizzle unsupported")),
                }
            }
            ExprKind::Index(base, idx_expr) => {
                if let Some(res) = self.try_resolve_resource_array_elem(base)? {
                    if let Ty::RwStructuredBuffer(elem) = &res.ty {
                        let iv = self.eval_expr(idx_expr)?;
                        let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), expr.span)?;
                        self.free_val(&iv);
                        return Ok(LValue::StructBuf {
                            is_uav: true,
                            is_tgsm: false,
                            sym_id: res.sym_id,
                            slot: res.slot,
                            rel_reg: res.rel_reg,
                            idx_reg: iu.regs[0],
                            byte_off: 0,
                            dyn_byte_off: None,
                            ty: (**elem).clone(),
                            mask: None,
                        });
                    }
                    if let Some((elem, coord_comps, _, _)) = rw_tex_info(&res.ty) {
                        let cv = self.eval_expr(idx_expr)?;
                        let coord_ty = if coord_comps == 1 {
                            Ty::Scalar(ScalarTy::Int)
                        } else {
                            Ty::Vec(ScalarTy::Int, coord_comps)
                        };
                        let ci = self.cast_val(&cv, &coord_ty, expr.span)?;
                        self.free_val(&cv);
                        return Ok(LValue::UavTyped {
                            sym_id: res.sym_id,
                            slot: res.slot,
                            rel_reg: res.rel_reg,
                            coord_reg: ci.regs[0],
                            coord_comps,
                            elem_ty: elem.clone(),
                            mask: None,
                        });
                    }
                    if let Ty::RwBuffer(elem) = &res.ty {
                        let iv = self.eval_expr(idx_expr)?;
                        let ii = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Int), expr.span)?;
                        self.free_val(&iv);
                        return Ok(LValue::UavTyped {
                            sym_id: res.sym_id,
                            slot: res.slot,
                            rel_reg: res.rel_reg,
                            coord_reg: ii.regs[0],
                            coord_comps: 1,
                            elem_ty: (**elem).clone(),
                            mask: None,
                        });
                    }
                    if let Some(tv) = &res.tmp_val {
                        self.free_val(tv);
                    }
                }
                if let ExprKind::Ident(rname) = &base.kind {
                    if let Some(tg) = self.tgsms.get(rname).cloned() {
                        let iv = self.eval_expr(idx_expr)?;
                        let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), expr.span)?;
                        self.free_val(&iv);
                        return Ok(LValue::StructBuf {
                            is_uav: false,
                            is_tgsm: true,
                            sym_id: 0,
                            slot: tg.slot,
                            rel_reg: None,
                            idx_reg: iu.regs[0],
                            byte_off: 0,
                            dyn_byte_off: None,
                            ty: tg.elem_ty,
                            mask: None,
                        });
                    }
                }
                match self.resolve_lvalue(base)? {
                    LValue::Regs {
                        ty: Ty::Array(elem_ty, len),
                        regs,
                        mask: None,
                    } => {
                        let elem_regs = self.reg_count_for(&elem_ty);
                        if let Some(ci) = eval_const_i64(idx_expr) {
                            let i = ci.clamp(0, (len as i64) - 1) as usize;
                            Ok(LValue::Regs {
                                ty: (*elem_ty).clone(),
                                regs: regs[i * elem_regs..(i + 1) * elem_regs].to_vec(),
                                mask: None,
                            })
                        } else {
                            let iv = self.eval_expr(idx_expr)?;
                            let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), expr.span)?;
                            self.free_val(&iv);
                            Ok(LValue::DynArray {
                                elem_ty: (*elem_ty).clone(),
                                elem_regs,
                                all_regs: regs,
                                idx_reg: iu.regs[0],
                            })
                        }
                    }
                    LValue::Regs {
                        ty:
                            Ty::Mat {
                                elem, rows, cols, ..
                            },
                        regs,
                        mask: None,
                    } => {
                        if let Some(ci) = eval_const_i64(idx_expr) {
                            let i = ci.clamp(0, i64::from(rows) - 1) as usize;
                            Ok(LValue::Regs {
                                ty: Ty::Vec(elem, cols),
                                regs: vec![regs[i]],
                                mask: None,
                            })
                        } else {
                            let iv = self.eval_expr(idx_expr)?;
                            let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), expr.span)?;
                            self.free_val(&iv);
                            Ok(LValue::DynMatRow {
                                elem,
                                rows,
                                cols,
                                row_regs: regs.into_iter().take(usize::from(rows)).collect(),
                                row_idx_reg: iu.regs[0],
                                mask: None,
                            })
                        }
                    }
                    LValue::DynMatRow {
                        elem,
                        rows,
                        cols,
                        row_regs,
                        row_idx_reg,
                        mask: None,
                    } => {
                        if let Some(ci) = eval_const_i64(idx_expr) {
                            let c = ci.clamp(0, i64::from(cols) - 1) as u8;
                            Ok(LValue::DynMatRow {
                                elem,
                                rows,
                                cols,
                                row_regs,
                                row_idx_reg,
                                mask: Some(vec![c]),
                            })
                        } else {
                            let iv = self.eval_expr(idx_expr)?;
                            let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), expr.span)?;
                            self.free_val(&iv);
                            Ok(LValue::DynMatElem {
                                elem,
                                rows,
                                cols,
                                row_regs,
                                row_idx_reg,
                                col_idx_reg: iu.regs[0],
                            })
                        }
                    }
                    LValue::Regs {
                        ty: Ty::Vec(elem, n),
                        regs,
                        mask: None,
                    } => {
                        if let Some(ci) = eval_const_i64(idx_expr) {
                            let i = ci.clamp(0, i64::from(n) - 1) as u8;
                            Ok(LValue::Regs {
                                ty: Ty::Scalar(elem),
                                regs,
                                mask: Some(vec![i]),
                            })
                        } else {
                            let iv = self.eval_expr(idx_expr)?;
                            let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), expr.span)?;
                            self.free_val(&iv);
                            Ok(LValue::DynVecElem {
                                elem,
                                len: n,
                                vec_reg: regs[0],
                                idx_reg: iu.regs[0],
                            })
                        }
                    }
                    LValue::StructBuf {
                        is_uav,
                        is_tgsm,
                        sym_id,
                        slot,
                        rel_reg,
                        idx_reg,
                        byte_off,
                        dyn_byte_off,
                        ty: Ty::Array(elem_ty, len),
                        mask: None,
                    } => {
                        let elem_stride = self.byte_size_for(&elem_ty);
                        if let Some(ci) = eval_const_i64(idx_expr) {
                            let i = ci.clamp(0, (len as i64) - 1) as u32;
                            Ok(LValue::StructBuf {
                                is_uav,
                                is_tgsm,
                                sym_id,
                                slot,
                                rel_reg,
                                idx_reg,
                                byte_off: byte_off + i * elem_stride,
                                dyn_byte_off,
                                ty: (*elem_ty).clone(),
                                mask: None,
                            })
                        } else {
                            let iv = self.eval_expr(idx_expr)?;
                            let iu = self.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), expr.span)?;
                            self.free_val(&iv);
                            let clamped = self.alloc_temp();
                            self.sm5.emit_body(
                                OP_UMIN,
                                false,
                                false,
                                &[
                                    Op::dst_r(clamped, 0x1),
                                    Op::src_r(iu.regs[0], [0, 0, 0, 0]),
                                    Op::imm1((len.saturating_sub(1)) as u32),
                                ],
                            );
                            self.free_val(&iu);
                            let scaled = self.alloc_temp();
                            self.sm5.emit_body(
                                OP_UMUL,
                                false,
                                false,
                                &[
                                    Op::null(),
                                    Op::dst_r(scaled, 0x1),
                                    Op::src_r(clamped, [0, 0, 0, 0]),
                                    Op::imm1(elem_stride),
                                ],
                            );
                            self.free_regs(&[clamped]);
                            let new_dyn = if let Some(prev) = dyn_byte_off {
                                self.sm5.emit_body(
                                    OP_IADD,
                                    false,
                                    false,
                                    &[
                                        Op::dst_r(scaled, 0x1),
                                        Op::src_r(prev, [0, 0, 0, 0]),
                                        Op::src_r(scaled, [0, 0, 0, 0]),
                                    ],
                                );
                                self.free_regs(&[prev]);
                                scaled
                            } else {
                                scaled
                            };
                            Ok(LValue::StructBuf {
                                is_uav,
                                is_tgsm,
                                sym_id,
                                slot,
                                rel_reg,
                                idx_reg,
                                byte_off,
                                dyn_byte_off: Some(new_dyn),
                                ty: (*elem_ty).clone(),
                                mask: None,
                            })
                        }
                    }
                    _ => Err(self.err(expr.span, "X3025", "invalid indexed lvalue")),
                }
            }
            _ => Err(self.err(expr.span, "X3025", "expression is not assignable")),
        }
    }

    pub fn read_lvalue(&mut self, lv: &LValue, span: Span) -> Result<Val, HlslCompileError> {
        match lv {
            LValue::Regs {
                ty,
                regs,
                mask: None,
            } => Ok(self.copy_val(&Val {
                ty: ty.clone(),
                regs: regs.clone(),
            })),
            LValue::Regs {
                ty,
                regs,
                mask: Some(lanes),
            } => {
                let dst = self.alloc_temp();
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, ty_mask(ty)),
                        Op::src_r(regs[0], swizzle_4(lanes)),
                    ],
                );
                Ok(Val {
                    ty: ty.clone(),
                    regs: vec![dst],
                })
            }
            LValue::DynVecElem {
                elem,
                len,
                vec_reg,
                idx_reg,
            } => {
                let dst = self.alloc_temp();
                self.sm5
                    .emit_body(OP_MOV, false, false, &[Op::dst_r(dst, 0x1), Op::imm1(0)]);
                for lane in 0..*len {
                    let cond = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_IEQ,
                        false,
                        false,
                        &[
                            Op::dst_r(cond, 0x1),
                            Op::src_r(*idx_reg, [0, 0, 0, 0]),
                            Op::imm1(u32::from(lane)),
                        ],
                    );
                    self.sm5.emit_body(
                        OP_MOVC,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, 0x1),
                            Op::src_r(cond, [0, 0, 0, 0]),
                            Op::src_r(*vec_reg, [lane, lane, lane, lane]),
                            Op::src_r(dst, [0, 0, 0, 0]),
                        ],
                    );
                    self.free_regs(&[cond]);
                }
                Ok(Val {
                    ty: Ty::Scalar(*elem),
                    regs: vec![dst],
                })
            }
            LValue::DynMatRow {
                elem,
                rows,
                cols,
                row_regs,
                row_idx_reg,
                mask,
            } => {
                let row_ty = Ty::Vec(*elem, *cols);
                let rmask = ty_mask(&row_ty);
                let row_tmp = self.alloc_temp();
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(row_tmp, rmask), Op::imm4([0, 0, 0, 0])],
                );
                for (r_i, &src_r) in row_regs.iter().enumerate().take(usize::from(*rows)) {
                    let cond = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_IEQ,
                        false,
                        false,
                        &[
                            Op::dst_r(cond, 0x1),
                            Op::src_r(*row_idx_reg, [0, 0, 0, 0]),
                            Op::imm1(r_i as u32),
                        ],
                    );
                    self.sm5.emit_body(
                        OP_MOVC,
                        false,
                        false,
                        &[
                            Op::dst_r(row_tmp, rmask),
                            Op::src_r(cond, [0, 0, 0, 0]),
                            Op::src_r(src_r, [0, 1, 2, 3]),
                            Op::src_r(row_tmp, [0, 1, 2, 3]),
                        ],
                    );
                    self.free_regs(&[cond]);
                }
                if let Some(lanes) = mask {
                    let sub_ty = if lanes.len() == 1 {
                        Ty::Scalar(*elem)
                    } else {
                        Ty::Vec(*elem, lanes.len() as u8)
                    };
                    let dst = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, ty_mask(&sub_ty)),
                            Op::src_r(row_tmp, swizzle_4(lanes)),
                        ],
                    );
                    self.free_regs(&[row_tmp]);
                    Ok(Val {
                        ty: sub_ty,
                        regs: vec![dst],
                    })
                } else {
                    Ok(Val {
                        ty: row_ty,
                        regs: vec![row_tmp],
                    })
                }
            }
            LValue::DynMatElem {
                elem,
                rows,
                cols,
                row_regs,
                row_idx_reg,
                col_idx_reg,
            } => {
                let row_ty = Ty::Vec(*elem, *cols);
                let rmask = ty_mask(&row_ty);
                let row_tmp = self.alloc_temp();
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(row_tmp, rmask), Op::imm4([0, 0, 0, 0])],
                );
                for (r_i, &src_r) in row_regs.iter().enumerate().take(usize::from(*rows)) {
                    let cond = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_IEQ,
                        false,
                        false,
                        &[
                            Op::dst_r(cond, 0x1),
                            Op::src_r(*row_idx_reg, [0, 0, 0, 0]),
                            Op::imm1(r_i as u32),
                        ],
                    );
                    self.sm5.emit_body(
                        OP_MOVC,
                        false,
                        false,
                        &[
                            Op::dst_r(row_tmp, rmask),
                            Op::src_r(cond, [0, 0, 0, 0]),
                            Op::src_r(src_r, [0, 1, 2, 3]),
                            Op::src_r(row_tmp, [0, 1, 2, 3]),
                        ],
                    );
                    self.free_regs(&[cond]);
                }
                let dst = self.alloc_temp();
                self.sm5
                    .emit_body(OP_MOV, false, false, &[Op::dst_r(dst, 0x1), Op::imm1(0)]);
                for col in 0..*cols {
                    let cond = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_IEQ,
                        false,
                        false,
                        &[
                            Op::dst_r(cond, 0x1),
                            Op::src_r(*col_idx_reg, [0, 0, 0, 0]),
                            Op::imm1(u32::from(col)),
                        ],
                    );
                    self.sm5.emit_body(
                        OP_MOVC,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, 0x1),
                            Op::src_r(cond, [0, 0, 0, 0]),
                            Op::src_r(row_tmp, [col, col, col, col]),
                            Op::src_r(dst, [0, 0, 0, 0]),
                        ],
                    );
                    self.free_regs(&[cond]);
                }
                self.free_regs(&[row_tmp]);
                Ok(Val {
                    ty: Ty::Scalar(*elem),
                    regs: vec![dst],
                })
            }
            LValue::StructBuf {
                is_uav,
                is_tgsm,
                sym_id,
                slot,
                rel_reg,
                idx_reg,
                byte_off,
                dyn_byte_off,
                ty,
                mask,
            } => {
                let full = self.load_from_structured_rel_dyn(
                    *is_uav,
                    *is_tgsm,
                    *sym_id,
                    *slot,
                    *rel_reg,
                    *idx_reg,
                    *byte_off,
                    *dyn_byte_off,
                    ty,
                    span,
                )?;
                if let Some(lanes) = mask {
                    let s = ty.scalar_kind().unwrap_or(ScalarTy::Float);
                    let sub_ty = if lanes.len() == 1 {
                        Ty::Scalar(s)
                    } else {
                        Ty::Vec(s, lanes.len() as u8)
                    };
                    let dst = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, ty_mask(&sub_ty)),
                            Op::src_r(full.regs[0], swizzle_4(lanes)),
                        ],
                    );
                    self.free_val(&full);
                    Ok(Val {
                        ty: sub_ty,
                        regs: vec![dst],
                    })
                } else {
                    Ok(full)
                }
            }
            LValue::DynArray {
                elem_ty,
                elem_regs,
                all_regs,
                idx_reg,
            } => {
                let res = self.make_zero_val(elem_ty);
                let len = all_regs.len() / (*elem_regs).max(1);
                for i in 0..len {
                    let cond = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_IEQ,
                        false,
                        false,
                        &[
                            Op::dst_r(cond, 0x1),
                            Op::src_r(*idx_reg, [0, 0, 0, 0]),
                            Op::imm1(i as u32),
                        ],
                    );
                    for (j, &dst_r) in res.regs.iter().enumerate() {
                        let src_r = all_regs[i * elem_regs + j];
                        self.sm5.emit_body(
                            OP_MOVC,
                            false,
                            false,
                            &[
                                Op::dst_r(dst_r, 0xF),
                                Op::src_r(cond, [0, 0, 0, 0]),
                                Op::src_r(src_r, [0, 1, 2, 3]),
                                Op::src_r(dst_r, [0, 1, 2, 3]),
                            ],
                        );
                    }
                    self.free_regs(&[cond]);
                }
                Ok(res)
            }
            LValue::TgsmArray {
                slot,
                elem_ty,
                count,
            } => {
                let mut regs = Vec::new();
                let i_reg = self.alloc_temp();
                for i in 0..*count {
                    self.sm5
                        .emit_body(OP_MOV, false, false, &[Op::dst_r(i_reg, 0x1), Op::imm1(i)]);
                    let elem =
                        self.load_from_structured(false, true, 0, *slot, i_reg, 0, elem_ty, span)?;
                    regs.extend_from_slice(&elem.regs);
                }
                self.free_regs(&[i_reg]);
                Ok(Val {
                    ty: Ty::Array(Box::new(elem_ty.clone()), *count as usize),
                    regs,
                })
            }
            LValue::UavTyped {
                sym_id,
                slot,
                rel_reg,
                coord_reg,
                coord_comps,
                elem_ty,
                mask,
            } => {
                let full = self.alloc_temp();
                self.sm5.emit_body(
                    OP_LD_UAV_TYPED,
                    false,
                    false,
                    &[
                        Op::dst_r(full, 0xF),
                        Op::src_r(*coord_reg, uav_coord_swz(*coord_comps)),
                        self.op_u_src_rel(*sym_id, *slot, [0, 1, 2, 3], *rel_reg),
                    ],
                );
                if let Some(lanes) = mask {
                    let s = elem_ty.scalar_kind().unwrap_or(ScalarTy::Float);
                    let sub_ty = if lanes.len() == 1 {
                        Ty::Scalar(s)
                    } else {
                        Ty::Vec(s, lanes.len() as u8)
                    };
                    let dst = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, ty_mask(&sub_ty)),
                            Op::src_r(full, swizzle_4(lanes)),
                        ],
                    );
                    self.free_regs(&[full]);
                    Ok(Val {
                        ty: sub_ty,
                        regs: vec![dst],
                    })
                } else {
                    Ok(Val {
                        ty: elem_ty.clone(),
                        regs: vec![full],
                    })
                }
            }
        }
    }

    pub fn write_lvalue(
        &mut self,
        lv: LValue,
        val: &Val,
        span: Span,
    ) -> Result<(), HlslCompileError> {
        match lv {
            LValue::Regs {
                ty,
                regs,
                mask: None,
            } => {
                let cv = self.cast_val(val, &ty, span)?;
                for (&d, &s) in regs.iter().zip(cv.regs.iter()) {
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(d, 0xF), Op::src_r(s, [0, 1, 2, 3])],
                    );
                }
                self.free_val(&cv);
                Ok(())
            }
            LValue::Regs {
                ty,
                regs,
                mask: Some(lanes),
            } => {
                let cv = self.cast_val(val, &ty, span)?;
                let dst_r = regs[0];
                let src_r = cv.regs[0];
                for (src_lane, &dst_lane) in lanes.iter().enumerate() {
                    self.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[
                            Op::dst_r(dst_r, 1 << dst_lane),
                            Op::src_r(src_r, [src_lane as u8; 4]),
                        ],
                    );
                }
                self.free_val(&cv);
                Ok(())
            }
            LValue::DynVecElem {
                elem,
                len,
                vec_reg,
                idx_reg,
            } => {
                let cv = self.cast_val(val, &Ty::Scalar(elem), span)?;
                let cond = self.alloc_temp();
                for lane in 0..len {
                    self.sm5.emit_body(
                        OP_IEQ,
                        false,
                        false,
                        &[
                            Op::dst_r(cond, 0x1),
                            Op::src_r(idx_reg, [0, 0, 0, 0]),
                            Op::imm1(u32::from(lane)),
                        ],
                    );
                    self.sm5.emit_body(
                        OP_MOVC,
                        false,
                        false,
                        &[
                            Op::dst_r(vec_reg, 1 << lane),
                            Op::src_r(cond, [0, 0, 0, 0]),
                            Op::src_r(cv.regs[0], [0, 0, 0, 0]),
                            Op::src_r(vec_reg, [lane, lane, lane, lane]),
                        ],
                    );
                }
                self.free_regs(&[cond]);
                self.free_val(&cv);
                self.free_regs(&[idx_reg]);
                Ok(())
            }
            LValue::DynMatRow {
                elem,
                rows,
                cols,
                row_regs,
                row_idx_reg,
                mask,
            } => {
                let row_ty = Ty::Vec(elem, cols);
                let target_ty = match &mask {
                    Some(lanes) if lanes.len() == 1 => Ty::Scalar(elem),
                    Some(lanes) => Ty::Vec(elem, lanes.len() as u8),
                    None => row_ty.clone(),
                };
                let cv = self.cast_val(val, &target_ty, span)?;
                let rmask = ty_mask(&row_ty);
                let cond = self.alloc_temp();
                for (r_i, &dst_r) in row_regs.iter().enumerate().take(usize::from(rows)) {
                    self.sm5.emit_body(
                        OP_IEQ,
                        false,
                        false,
                        &[
                            Op::dst_r(cond, 0x1),
                            Op::src_r(row_idx_reg, [0, 0, 0, 0]),
                            Op::imm1(r_i as u32),
                        ],
                    );
                    if let Some(lanes) = &mask {
                        for (src_lane, &dst_lane) in lanes.iter().enumerate() {
                            self.sm5.emit_body(
                                OP_MOVC,
                                false,
                                false,
                                &[
                                    Op::dst_r(dst_r, 1 << dst_lane),
                                    Op::src_r(cond, [0, 0, 0, 0]),
                                    Op::src_r(cv.regs[0], [src_lane as u8; 4]),
                                    Op::src_r(dst_r, [dst_lane; 4]),
                                ],
                            );
                        }
                    } else {
                        self.sm5.emit_body(
                            OP_MOVC,
                            false,
                            false,
                            &[
                                Op::dst_r(dst_r, rmask),
                                Op::src_r(cond, [0, 0, 0, 0]),
                                Op::src_r(cv.regs[0], [0, 1, 2, 3]),
                                Op::src_r(dst_r, [0, 1, 2, 3]),
                            ],
                        );
                    }
                }
                self.free_regs(&[cond]);
                self.free_val(&cv);
                self.free_regs(&[row_idx_reg]);
                Ok(())
            }
            LValue::DynMatElem {
                elem,
                rows,
                cols,
                row_regs,
                row_idx_reg,
                col_idx_reg,
            } => {
                let cv = self.cast_val(val, &Ty::Scalar(elem), span)?;
                let r_cond = self.alloc_temp();
                let c_cond = self.alloc_temp();
                let cond = self.alloc_temp();
                for (r_i, &dst_r) in row_regs.iter().enumerate().take(usize::from(rows)) {
                    self.sm5.emit_body(
                        OP_IEQ,
                        false,
                        false,
                        &[
                            Op::dst_r(r_cond, 0x1),
                            Op::src_r(row_idx_reg, [0, 0, 0, 0]),
                            Op::imm1(r_i as u32),
                        ],
                    );
                    for col in 0..cols {
                        self.sm5.emit_body(
                            OP_IEQ,
                            false,
                            false,
                            &[
                                Op::dst_r(c_cond, 0x1),
                                Op::src_r(col_idx_reg, [0, 0, 0, 0]),
                                Op::imm1(u32::from(col)),
                            ],
                        );
                        self.sm5.emit_body(
                            OP_AND,
                            false,
                            false,
                            &[
                                Op::dst_r(cond, 0x1),
                                Op::src_r(r_cond, [0, 0, 0, 0]),
                                Op::src_r(c_cond, [0, 0, 0, 0]),
                            ],
                        );
                        self.sm5.emit_body(
                            OP_MOVC,
                            false,
                            false,
                            &[
                                Op::dst_r(dst_r, 1 << col),
                                Op::src_r(cond, [0, 0, 0, 0]),
                                Op::src_r(cv.regs[0], [0, 0, 0, 0]),
                                Op::src_r(dst_r, [col; 4]),
                            ],
                        );
                    }
                }
                self.free_regs(&[r_cond, c_cond, cond]);
                self.free_val(&cv);
                self.free_regs(&[row_idx_reg, col_idx_reg]);
                Ok(())
            }
            LValue::StructBuf {
                is_uav,
                is_tgsm,
                sym_id,
                slot,
                rel_reg,
                idx_reg,
                byte_off,
                dyn_byte_off,
                ty,
                mask,
            } => {
                let cv = if let Some(lanes) = mask {
                    let s = ty.scalar_kind().unwrap_or(ScalarTy::Float);
                    let sub_ty = if lanes.len() == 1 {
                        Ty::Scalar(s)
                    } else {
                        Ty::Vec(s, lanes.len() as u8)
                    };
                    let merged = self.load_from_structured_rel_dyn(
                        is_uav,
                        is_tgsm,
                        sym_id,
                        slot,
                        rel_reg,
                        idx_reg,
                        byte_off,
                        dyn_byte_off,
                        &ty,
                        span,
                    )?;
                    let sv = self.cast_val(val, &sub_ty, span)?;
                    for (src_lane, &dst_lane) in lanes.iter().enumerate() {
                        self.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[
                                Op::dst_r(merged.regs[0], 1 << dst_lane),
                                Op::src_r(sv.regs[0], [src_lane as u8; 4]),
                            ],
                        );
                    }
                    self.free_val(&sv);
                    merged
                } else {
                    self.cast_val(val, &ty, span)?
                };
                self.store_to_structured_typed_rel_dyn(
                    is_tgsm,
                    sym_id,
                    slot,
                    rel_reg,
                    idx_reg,
                    byte_off,
                    dyn_byte_off,
                    &cv,
                    &ty,
                    span,
                )?;
                self.free_val(&cv);
                self.free_regs(&[idx_reg]);
                if let Some(dreg) = dyn_byte_off {
                    self.free_regs(&[dreg]);
                }
                if let Some(rr) = rel_reg {
                    self.free_regs(&[rr]);
                }
                Ok(())
            }
            LValue::TgsmArray {
                slot,
                elem_ty,
                count,
            } => {
                let arr_ty = Ty::Array(Box::new(elem_ty.clone()), count as usize);
                let cv = self.cast_val(val, &arr_ty, span)?;
                let elem_regs = self.reg_count_for(&elem_ty);
                let i_reg = self.alloc_temp();
                for i in 0..count {
                    self.sm5
                        .emit_body(OP_MOV, false, false, &[Op::dst_r(i_reg, 0x1), Op::imm1(i)]);
                    let sub = Val {
                        ty: elem_ty.clone(),
                        regs: cv.regs[(i as usize) * elem_regs..((i as usize) + 1) * elem_regs]
                            .to_vec(),
                    };
                    self.store_to_structured(true, 0, slot, i_reg, 0, &sub, span)?;
                }
                self.free_regs(&[i_reg]);
                self.free_val(&cv);
                Ok(())
            }
            LValue::UavTyped {
                sym_id,
                slot,
                rel_reg,
                coord_reg,
                coord_comps,
                elem_ty,
                mask,
            } => {
                let cswz = uav_coord_swz(coord_comps);
                let cv = if let Some(lanes) = mask {
                    let s = elem_ty.scalar_kind().unwrap_or(ScalarTy::Float);
                    let sub_ty = if lanes.len() == 1 {
                        Ty::Scalar(s)
                    } else {
                        Ty::Vec(s, lanes.len() as u8)
                    };
                    let full = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_LD_UAV_TYPED,
                        false,
                        false,
                        &[
                            Op::dst_r(full, 0xF),
                            Op::src_r(coord_reg, cswz),
                            self.op_u_src_rel(sym_id, slot, [0, 1, 2, 3], rel_reg),
                        ],
                    );
                    let sv = self.cast_val(val, &sub_ty, span)?;
                    for (src_lane, &dst_lane) in lanes.iter().enumerate() {
                        self.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[
                                Op::dst_r(full, 1 << dst_lane),
                                Op::src_r(sv.regs[0], [src_lane as u8; 4]),
                            ],
                        );
                    }
                    self.free_val(&sv);
                    Val {
                        ty: elem_ty,
                        regs: vec![full],
                    }
                } else {
                    self.cast_val(val, &elem_ty, span)?
                };
                self.sm5.emit_body(
                    OP_STORE_UAV_TYPED,
                    false,
                    false,
                    &[
                        self.op_u_dst_rel(sym_id, slot, 0xF, rel_reg),
                        Op::src_r(coord_reg, cswz),
                        Op::src_r(cv.regs[0], [0, 1, 2, 3]),
                    ],
                );
                self.free_val(&cv);
                self.free_regs(&[coord_reg]);
                if let Some(rr) = rel_reg {
                    self.free_regs(&[rr]);
                }
                Ok(())
            }
            LValue::DynArray {
                elem_ty,
                elem_regs,
                all_regs,
                idx_reg,
            } => {
                let cv = self.cast_val(val, &elem_ty, span)?;
                let len = all_regs.len() / elem_regs.max(1);
                for i in 0..len {
                    let cond = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_IEQ,
                        false,
                        false,
                        &[
                            Op::dst_r(cond, 0x1),
                            Op::src_r(idx_reg, [0, 0, 0, 0]),
                            Op::imm1(i as u32),
                        ],
                    );
                    for (j, &src_r) in cv.regs.iter().enumerate() {
                        let dst_r = all_regs[i * elem_regs + j];
                        self.sm5.emit_body(
                            OP_MOVC,
                            false,
                            false,
                            &[
                                Op::dst_r(dst_r, 0xF),
                                Op::src_r(cond, [0, 0, 0, 0]),
                                Op::src_r(src_r, [0, 1, 2, 3]),
                                Op::src_r(dst_r, [0, 1, 2, 3]),
                            ],
                        );
                    }
                    self.free_regs(&[cond]);
                }
                self.free_val(&cv);
                self.free_regs(&[idx_reg]);
                Ok(())
            }
        }
    }

    fn resolve_user_overload(
        &self,
        name: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<Option<FunctionDecl>, HlslCompileError> {
        let Some(overloads) = self.functions.get(name) else {
            return Ok(None);
        };
        let arity_matches: Vec<&FunctionDecl> = overloads
            .iter()
            .filter(|f| f.params.len() == args.len())
            .collect();
        if arity_matches.is_empty() {
            return Err(self.err(
                span,
                "X3013",
                format!("no overload of `{name}` takes {} argument(s)", args.len()),
            ));
        }
        if arity_matches.len() == 1 {
            return Ok(Some(arity_matches[0].clone()));
        }
        let arg_tys: Vec<Option<Ty>> = args.iter().map(|a| self.infer_expr_ty(a)).collect();
        let mut best: Option<(u32, usize)> = None;
        for (idx, cand) in arity_matches.iter().enumerate() {
            let mut total = 0u32;
            let mut compatible = true;
            for (p, aty) in cand.params.iter().zip(arg_tys.iter()) {
                match aty {
                    Some(t) => match score_overload_arg(t, &p.ty, p.dir) {
                        Some(s) => total = total.saturating_add(s),
                        None => {
                            compatible = false;
                            break;
                        }
                    },
                    None => total = total.saturating_add(6),
                }
            }
            if compatible && best.map_or(true, |(best_s, _)| total < best_s) {
                best = Some((total, idx));
            }
        }
        if let Some((_, idx)) = best {
            return Ok(Some(arity_matches[idx].clone()));
        }
        Err(self.err(
            span,
            "X3017",
            format!("no matching overload found for call to `{name}`"),
        ))
    }

    pub(super) fn infer_expr_ty(&self, expr: &Expr) -> Option<Ty> {
        match &expr.kind {
            ExprKind::BoolLit(_) => Some(Ty::Scalar(ScalarTy::Bool)),
            ExprKind::IntLit(v) => Some(Ty::Scalar(
                if *v < i64::from(i32::MIN) || *v > i64::from(i32::MAX) {
                    ScalarTy::Int64
                } else {
                    ScalarTy::Int
                },
            )),
            ExprKind::UintLit(v) => Some(Ty::Scalar(if *v > u64::from(u32::MAX) {
                ScalarTy::Uint64
            } else {
                ScalarTy::Uint
            })),
            ExprKind::Int64Lit(_) => Some(Ty::Scalar(ScalarTy::Int64)),
            ExprKind::Uint64Lit(_) => Some(Ty::Scalar(ScalarTy::Uint64)),
            ExprKind::FloatLit(_) => Some(Ty::Scalar(ScalarTy::Float)),
            ExprKind::Ident(name) => {
                if let Some(v) = self.lookup_var_in_current_scope(name) {
                    return Some(v.ty.clone());
                }
                if let Some((fv, _)) = self.lookup_this_field(name) {
                    return Some(fv.ty);
                }
                if self.active_this_ctx().is_some() {
                    if let Some(gv) = self.scopes.first().and_then(|s| s.get(name)) {
                        return Some(gv.ty.clone());
                    }
                }
                if let Some((_, sys_ty)) = self.compute_sys_regs.get(name) {
                    return Some(sys_ty.clone());
                }
                if super::parser::dxr_builtin_const_u32(name).is_some() {
                    return Some(Ty::Scalar(ScalarTy::Uint));
                }
                if let Some((_, field)) = self.cb_field_map.get(name) {
                    return Some(field.ty.clone());
                }
                if let Some((_, elem_ty)) = self.cb_var_map.get(name) {
                    return Some(elem_ty.clone());
                }
                if let Some(res) = self.lookup_resource(name) {
                    return Some(res.ty.clone());
                }
                if let Some(tg) = self.tgsms.get(name) {
                    return Some(if tg.count > 1 {
                        Ty::Array(Box::new(tg.elem_ty.clone()), tg.count as usize)
                    } else {
                        tg.elem_ty.clone()
                    });
                }
                None
            }
            ExprKind::Cast(ty, _) | ExprKind::Construct(ty, _) => Some(ty.clone()),
            ExprKind::Member(base, field) => {
                if let ExprKind::Ident(cb_var) = &base.kind {
                    if let Some((cb_idx, elem_ty)) = self.cb_var_map.get(cb_var) {
                        if let Some(info) = self.cbuffers[*cb_idx].fields.get(field) {
                            return Some(info.ty.clone());
                        }
                        if !matches!(elem_ty, Ty::Struct(_)) {
                            return infer_member_ty(elem_ty, field, &self.structs);
                        }
                        return None;
                    }
                }
                let bt = self.infer_expr_ty(base)?;
                if let Ty::ConstantBuffer(elem_ty) = &bt {
                    return infer_member_ty(elem_ty, field, &self.structs);
                }
                infer_member_ty(&bt, field, &self.structs)
            }
            ExprKind::Index(base, _) => {
                if let ExprKind::Ident(name) = &base.kind {
                    if let Some((cb_idx, elem_ty)) = self.cb_var_map.get(name) {
                        if self.cbuffers[*cb_idx].array_len.is_some() {
                            return Some(elem_ty.clone());
                        }
                    }
                    if let Some(res) = self.lookup_resource(name) {
                        if res.array_len.is_some() {
                            return Some(res.ty.clone());
                        }
                    }
                }
                match self.infer_expr_ty(base)? {
                    Ty::Array(elem, _)
                    | Ty::StructuredBuffer(elem)
                    | Ty::RwStructuredBuffer(elem)
                    | Ty::Buffer(elem)
                    | Ty::RwBuffer(elem)
                    | Ty::RwTexture1D(elem)
                    | Ty::RwTexture1DArray(elem)
                    | Ty::RwTexture2D(elem)
                    | Ty::RwTexture2DArray(elem)
                    | Ty::RwTexture3D(elem) => Some(*elem),
                    Ty::Mat { elem, cols, .. } => Some(Ty::Vec(elem, cols)),
                    Ty::Vec(elem, _) => Some(Ty::Scalar(elem)),
                    Ty::SamplerState { comparison } => Some(Ty::SamplerState { comparison }),
                    _ => None,
                }
            }
            ExprKind::Unary(op, inner) => {
                if matches!(op, UnaryOp::LogNot) {
                    let it = self.infer_expr_ty(inner)?;
                    return Some(match it {
                        Ty::Vec(_, n) => Ty::Vec(ScalarTy::Bool, n),
                        _ => Ty::Scalar(ScalarTy::Bool),
                    });
                }
                self.infer_expr_ty(inner)
            }
            ExprKind::Binary(op, lhs, rhs) => {
                let lt = self.infer_expr_ty(lhs)?;
                let rt = self.infer_expr_ty(rhs)?;
                if matches!(
                    op,
                    BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                        | BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::LogAnd
                        | BinaryOp::LogOr
                ) {
                    return Some(match (lt, rt) {
                        (Ty::Vec(_, n), _) | (_, Ty::Vec(_, n)) => Ty::Vec(ScalarTy::Bool, n),
                        _ => Ty::Scalar(ScalarTy::Bool),
                    });
                }
                let promo_s = |a: ScalarTy, b: ScalarTy| -> ScalarTy {
                    if a == ScalarTy::Double || b == ScalarTy::Double {
                        ScalarTy::Double
                    } else if a == ScalarTy::Float || b == ScalarTy::Float {
                        ScalarTy::Float
                    } else if a == ScalarTy::Uint64 || b == ScalarTy::Uint64 {
                        ScalarTy::Uint64
                    } else if a == ScalarTy::Int64 || b == ScalarTy::Int64 {
                        ScalarTy::Int64
                    } else if a == ScalarTy::Uint || b == ScalarTy::Uint {
                        ScalarTy::Uint
                    } else {
                        ScalarTy::Int
                    }
                };
                match (&lt, &rt) {
                    (Ty::Scalar(a), Ty::Scalar(b)) => Some(Ty::Scalar(promo_s(*a, *b))),
                    (Ty::Vec(a, n), Ty::Scalar(b)) | (Ty::Scalar(b), Ty::Vec(a, n)) => {
                        Some(Ty::Vec(promo_s(*a, *b), *n))
                    }
                    (Ty::Vec(a, n1), Ty::Vec(b, n2)) => {
                        Some(Ty::Vec(promo_s(*a, *b), (*n1).min(*n2)))
                    }
                    (
                        Ty::Mat {
                            elem: a,
                            rows,
                            cols,
                            row_major,
                        },
                        Ty::Scalar(b),
                    )
                    | (
                        Ty::Scalar(b),
                        Ty::Mat {
                            elem: a,
                            rows,
                            cols,
                            row_major,
                        },
                    ) => Some(Ty::Mat {
                        elem: promo_s(*a, *b),
                        rows: *rows,
                        cols: *cols,
                        row_major: *row_major,
                    }),
                    _ => Some(lt),
                }
            }
            ExprKind::Ternary(_, t, f) => match (self.infer_expr_ty(t), self.infer_expr_ty(f)) {
                (Some(tt), Some(ft)) if tt == ft => Some(tt),
                (Some(tt), Some(ft)) => self
                    .unify_binary_types(&tt, &ft, expr.span)
                    .ok()
                    .or(Some(tt)),
                (Some(tt), None) => Some(tt),
                (None, Some(ft)) => Some(ft),
                (None, None) => None,
            },
            ExprKind::Assign(_, lhs, _) => self.infer_expr_ty(lhs),
            ExprKind::Comma(es) => es.last().and_then(|e| self.infer_expr_ty(e)),
            ExprKind::Call(name, args) => {
                if let Some((_, cur_struct, _)) = self.active_this_ctx() {
                    if let Some((_, m)) = self.find_struct_method_any(cur_struct, name, args.len())
                    {
                        return Some(m.ret_ty);
                    }
                }
                if let Some(ov) = self.functions.get(name) {
                    let arity_matches: Vec<&FunctionDecl> =
                        ov.iter().filter(|f| f.params.len() == args.len()).collect();
                    if arity_matches.len() == 1 {
                        return Some(arity_matches[0].ret_ty.clone());
                    }
                    let arg_tys: Vec<Option<Ty>> =
                        args.iter().map(|a| self.infer_expr_ty(a)).collect();
                    let best = arity_matches
                        .iter()
                        .filter_map(|cand| {
                            let mut total = 0u32;
                            for (p, aty) in cand.params.iter().zip(arg_tys.iter()) {
                                match aty {
                                    Some(t) => {
                                        total = total
                                            .saturating_add(score_overload_arg(t, &p.ty, p.dir)?)
                                    }
                                    None => total = total.saturating_add(6),
                                }
                            }
                            Some((total, cand))
                        })
                        .min_by_key(|(s, _)| *s);
                    if let Some((_, cand)) = best {
                        return Some(cand.ret_ty.clone());
                    }
                }
                match name.as_str() {
                    // Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-any
                    // Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-all
                    "any" | "all" if args.len() == 1 => Some(Ty::Scalar(ScalarTy::Bool)),
                    "dot" | "length" | "distance" => Some(Ty::Scalar(ScalarTy::Float)),
                    "cross" => Some(Ty::Vec(ScalarTy::Float, 3)),
                    "asfloat" => args.first().and_then(|a| {
                        self.infer_expr_ty(a).map(|t| match t {
                            Ty::Vec(_, n) => Ty::Vec(ScalarTy::Float, n),
                            _ => Ty::Scalar(ScalarTy::Float),
                        })
                    }),
                    "asint" => args.first().and_then(|a| {
                        self.infer_expr_ty(a).map(|t| match t {
                            Ty::Vec(_, n) => Ty::Vec(ScalarTy::Int, n),
                            _ => Ty::Scalar(ScalarTy::Int),
                        })
                    }),
                    "asuint" => args.first().and_then(|a| {
                        self.infer_expr_ty(a).map(|t| match t {
                            Ty::Vec(_, n) => Ty::Vec(ScalarTy::Uint, n),
                            _ => Ty::Scalar(ScalarTy::Uint),
                        })
                    }),
                    "asdouble" => Some(Ty::Scalar(ScalarTy::Double)),
                    "WaveGetLaneCount"
                    | "WaveGetLaneIndex"
                    | "WaveActiveCountBits"
                    | "WavePrefixCountBits" => Some(Ty::Scalar(ScalarTy::Uint)),
                    "WaveActiveAllEqual" => args.first().and_then(|a| {
                        self.infer_expr_ty(a).map(|t| match t {
                            Ty::Vec(_, n) => Ty::Vec(ScalarTy::Bool, n),
                            _ => Ty::Scalar(ScalarTy::Bool),
                        })
                    }),
                    "WaveIsFirstLane"
                    | "WaveActiveAllTrue"
                    | "WaveActiveAnyTrue"
                    | "CheckAccessFullyMapped" => Some(Ty::Scalar(ScalarTy::Bool)),
                    "WaveActiveBallot" => Some(Ty::Vec(ScalarTy::Uint, 4)),
                    "GetRenderTargetSampleCount" => Some(Ty::Scalar(ScalarTy::Uint)),
                    "GetRenderTargetSamplePosition" => Some(Ty::Vec(ScalarTy::Float, 2)),
                    "EvaluateAttributeAtCentroid"
                    | "EvaluateAttributeAtSample"
                    | "EvaluateAttributeSnapped" => {
                        args.first().and_then(|a| self.infer_expr_ty(a))
                    }
                    "dot4add_u8packed" => Some(Ty::Scalar(ScalarTy::Uint)),
                    "dot4add_i8packed" => Some(Ty::Scalar(ScalarTy::Int)),
                    "unpack_s8s32" | "unpack_s8s16" => Some(Ty::Vec(ScalarTy::Int, 4)),
                    "unpack_u8u32" | "unpack_u8u16" => Some(Ty::Vec(ScalarTy::Uint, 4)),
                    "pack_s8" | "pack_u8" | "pack_clamp_s8" | "pack_clamp_u8" => {
                        Some(Ty::Scalar(ScalarTy::Uint))
                    }
                    "countbits" | "reversebits" | "firstbitlow" | "firstbithigh" | "ubfe"
                    | "bfi" => args.first().and_then(|a| {
                        self.infer_expr_ty(a).map(|t| match t {
                            Ty::Vec(_, n) => Ty::Vec(ScalarTy::Uint, n),
                            _ => Ty::Scalar(ScalarTy::Uint),
                        })
                    }),
                    "ibfe" => args.first().and_then(|a| {
                        self.infer_expr_ty(a).map(|t| match t {
                            Ty::Vec(_, n) => Ty::Vec(ScalarTy::Int, n),
                            _ => Ty::Scalar(ScalarTy::Int),
                        })
                    }),
                    "f16tof32" => args.first().and_then(|a| {
                        self.infer_expr_ty(a).map(|t| match t {
                            Ty::Vec(_, n) => Ty::Vec(ScalarTy::Float, n),
                            _ => Ty::Scalar(ScalarTy::Float),
                        })
                    }),
                    "f32tof16" => args.first().and_then(|a| {
                        self.infer_expr_ty(a).map(|t| match t {
                            Ty::Vec(_, n) => Ty::Vec(ScalarTy::Uint, n),
                            _ => Ty::Scalar(ScalarTy::Uint),
                        })
                    }),
                    "modf" | "frexp" | "ldexp" => args.first().and_then(|a| self.infer_expr_ty(a)),
                    "WaveActiveSum"
                    | "WaveActiveProduct"
                    | "WaveActiveMin"
                    | "WaveActiveMax"
                    | "WaveActiveBitAnd"
                    | "WaveActiveBitOr"
                    | "WaveActiveBitXor"
                    | "WavePrefixSum"
                    | "WavePrefixProduct"
                    | "WaveReadLaneAt"
                    | "WaveReadLaneFirst"
                    | "QuadReadLaneAt"
                    | "QuadReadAcrossX"
                    | "QuadReadAcrossY"
                    | "QuadReadAcrossDiagonal"
                    | "QuadSwapX"
                    | "QuadSwapY"
                    | "QuadSwapDiagonal" => args.first().and_then(|a| self.infer_expr_ty(a)),
                    "abs" | "min" | "max" | "clamp" | "lerp" | "saturate" | "normalize"
                    | "sqrt" | "rsqrt" | "sin" | "cos" | "tan" | "exp" | "exp2" | "log"
                    | "log2" | "pow" | "floor" | "ceil" | "round" | "trunc" | "frac" | "rcp"
                    | "sign" | "step" | "smoothstep" | "fma" | "mad" | "ddx" | "ddy"
                    | "ddx_coarse" | "ddy_coarse" | "ddx_fine" | "ddy_fine" | "fwidth" => {
                        args.first().and_then(|a| self.infer_expr_ty(a))
                    }
                    "determinant" if args.len() == 1 => Some(Ty::Scalar(ScalarTy::Float)),
                    "transpose" if args.len() == 1 => match self.infer_expr_ty(&args[0])? {
                        Ty::Mat {
                            elem, rows, cols, ..
                        } => Some(Ty::Mat {
                            elem,
                            rows: cols,
                            cols: rows,
                            row_major: true,
                        }),
                        other => Some(other),
                    },
                    "tex2Dproj" | "tex3Dproj" | "texCUBEproj" => Some(Ty::Vec(ScalarTy::Float, 4)),
                    "mul" if args.len() == 2 => {
                        let a = self.infer_expr_ty(&args[0])?;
                        let b = self.infer_expr_ty(&args[1])?;
                        let promote = |s1: ScalarTy, s2: ScalarTy| {
                            if s1 == ScalarTy::Double || s2 == ScalarTy::Double {
                                ScalarTy::Double
                            } else if s1 == ScalarTy::Float || s2 == ScalarTy::Float {
                                ScalarTy::Float
                            } else if s1 == ScalarTy::Uint || s2 == ScalarTy::Uint {
                                ScalarTy::Uint
                            } else {
                                ScalarTy::Int
                            }
                        };
                        match (a, b) {
                            (
                                Ty::Vec(vs, vn),
                                Ty::Mat {
                                    elem: ms,
                                    rows,
                                    cols,
                                    ..
                                },
                            ) if vn == rows => Some(Ty::Vec(promote(vs, ms), cols)),
                            (
                                Ty::Mat {
                                    elem: ms,
                                    rows,
                                    cols,
                                    ..
                                },
                                Ty::Vec(vs, vn),
                            ) if cols == vn => Some(Ty::Vec(promote(vs, ms), rows)),
                            (
                                Ty::Mat {
                                    elem: s1,
                                    rows: r1,
                                    cols: c1,
                                    ..
                                },
                                Ty::Mat {
                                    elem: s2,
                                    rows: r2,
                                    cols: c2,
                                    ..
                                },
                            ) if c1 == r2 => Some(Ty::Mat {
                                elem: promote(s1, s2),
                                rows: r1,
                                cols: c2,
                                row_major: true,
                            }),
                            _ => None,
                        }
                    }
                    _ => None,
                }
            }
            ExprKind::TemplatedMethodCall(_, method, ty_arg, _) => match method.as_str() {
                "Load" => Some(ty_arg.clone()),
                "Store" => Some(Ty::Scalar(ScalarTy::Void)),
                _ => None,
            },
            ExprKind::MethodCall(obj, method, args) => {
                let obj_ty = self.infer_expr_ty(obj)?;
                if let Ty::Struct(sname) = &obj_ty {
                    if let Some((_, m)) = self.find_struct_method_any(sname, method, args.len()) {
                        return Some(m.ret_ty);
                    }
                }
                match (obj_ty, method.as_str()) {
                    (Ty::RayQuery(_), "Proceed") => Some(Ty::Scalar(ScalarTy::Bool)),
                    (
                        Ty::RayQuery(_),
                        "TraceRayInline" | "Abort" | "CommitNonOpaqueTriangleHit",
                    ) => Some(Ty::Scalar(ScalarTy::Void)),
                    (
                        Ty::RayQuery(_),
                        "CommittedStatus"
                        | "CommittedInstanceID"
                        | "CommittedPrimitiveIndex"
                        | "CommittedGeometryIndex"
                        | "CandidateType",
                    ) => Some(Ty::Scalar(ScalarTy::Uint)),
                    (Ty::RayQuery(_), "CommittedRayT" | "CandidateTriangleRayT") => {
                        Some(Ty::Scalar(ScalarTy::Float))
                    }
                    (Ty::RayQuery(_), "CommittedTriangleBarycentrics") => {
                        Some(Ty::Vec(ScalarTy::Float, 2))
                    }
                    (Ty::Texture2DMS(e) | Ty::Texture2DMSArray(e), "Load") => Some(*e),
                    (Ty::Texture2DMS(_) | Ty::Texture2DMSArray(_), "GetSamplePosition") => {
                        Some(Ty::Vec(ScalarTy::Float, 2))
                    }
                    (
                        Ty::Texture1D(e)
                        | Ty::Texture1DArray(e)
                        | Ty::Texture2D(e)
                        | Ty::Texture2DArray(e)
                        | Ty::Texture3D(e)
                        | Ty::TextureCube(e)
                        | Ty::TextureCubeArray(e),
                        "Sample" | "SampleLevel" | "SampleBias" | "SampleGrad" | "Load",
                    ) => Some(*e),
                    (
                        Ty::Texture2D(e)
                        | Ty::Texture2DArray(e)
                        | Ty::TextureCube(e)
                        | Ty::TextureCubeArray(e),
                        "Gather" | "GatherRed" | "GatherGreen" | "GatherBlue" | "GatherAlpha",
                    ) => Some(Ty::Vec(e.scalar_kind().unwrap_or(ScalarTy::Float), 4)),
                    (
                        Ty::Texture2D(_)
                        | Ty::Texture2DArray(_)
                        | Ty::TextureCube(_)
                        | Ty::TextureCubeArray(_),
                        "GatherCmp" | "GatherCmpRed" | "GatherCmpGreen" | "GatherCmpBlue"
                        | "GatherCmpAlpha",
                    ) => Some(Ty::Vec(ScalarTy::Float, 4)),
                    (
                        Ty::Texture1D(_)
                        | Ty::Texture1DArray(_)
                        | Ty::Texture2D(_)
                        | Ty::Texture2DArray(_)
                        | Ty::Texture3D(_)
                        | Ty::TextureCube(_)
                        | Ty::TextureCubeArray(_),
                        "SampleCmp"
                        | "SampleCmpLevelZero"
                        | "CalculateLevelOfDetail"
                        | "CalculateLevelOfDetailUnclamped",
                    ) => Some(Ty::Scalar(ScalarTy::Float)),
                    (
                        Ty::Buffer(e)
                        | Ty::RwBuffer(e)
                        | Ty::RwTexture1D(e)
                        | Ty::RwTexture1DArray(e)
                        | Ty::RwTexture2D(e)
                        | Ty::RwTexture2DArray(e)
                        | Ty::RwTexture3D(e)
                        | Ty::StructuredBuffer(e)
                        | Ty::RwStructuredBuffer(e),
                        "Load",
                    ) => Some(*e),
                    (Ty::ConsumeStructuredBuffer(e), "Consume") => Some(*e),
                    (Ty::AppendStructuredBuffer(_), "Append") => Some(Ty::Scalar(ScalarTy::Void)),
                    (Ty::RwStructuredBuffer(_), "IncrementCounter" | "DecrementCounter") => {
                        Some(Ty::Scalar(ScalarTy::Uint))
                    }
                    (Ty::ByteAddressBuffer { .. }, "Load") => Some(Ty::Scalar(ScalarTy::Uint)),
                    (Ty::ByteAddressBuffer { .. }, "Load2") => Some(Ty::Vec(ScalarTy::Uint, 2)),
                    (Ty::ByteAddressBuffer { .. }, "Load3") => Some(Ty::Vec(ScalarTy::Uint, 3)),
                    (Ty::ByteAddressBuffer { .. }, "Load4") => Some(Ty::Vec(ScalarTy::Uint, 4)),
                    (_, "GetDimensions") => Some(Ty::Scalar(ScalarTy::Void)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn eval_user_call(
        &mut self,
        func: &FunctionDecl,
        args: &[Expr],
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        if self.inline_stack.len() >= 8 {
            return Err(self.err(
                span,
                "X3020",
                format!("inline call depth exceeded while calling `{}`", func.name),
            ));
        }
        if args.len() != func.params.len() {
            return Err(self.err(
                span,
                "X3013",
                format!(
                    "`{}` expects {} argument(s), got {}",
                    func.name,
                    func.params.len(),
                    args.len()
                ),
            ));
        }

        let mut arg_vals = Vec::with_capacity(args.len());
        let mut res_bindings: Vec<(String, String)> = Vec::new();
        let mut cb_bindings: Vec<(String, (usize, Ty))> = Vec::new();
        let mut out_bindings: Vec<(LValue, String)> = Vec::new();
        for (p, a) in func.params.iter().zip(args.iter()) {
            if p.ty.is_handle_resource() {
                if !matches!(p.dir, ParamDir::In) {
                    return Err(self.err(
                        a.span,
                        "X3000",
                        format!("resource parameter `{}` must be passed by `in`", p.name),
                    ));
                }
                if let ExprKind::Ident(arg_name) = &a.kind {
                    if matches!(p.ty, Ty::ConstantBuffer(_)) {
                        if let Some(cb_entry) = self.cb_var_map.get(arg_name).cloned() {
                            self.used_cbs.insert(cb_entry.0);
                            cb_bindings.push((p.name.clone(), cb_entry));
                            continue;
                        }
                    }
                    let is_dyn_samp = matches!(p.ty, Ty::SamplerState { .. })
                        && self.lookup_var(arg_name).is_some();
                    if !is_dyn_samp {
                        if let Some(res) = self.lookup_resource(arg_name) {
                            self.used_resources.insert(res.name.clone());
                            res_bindings.push((p.name.clone(), res.name));
                            continue;
                        }
                    }
                }
                if matches!(p.ty, Ty::SamplerState { .. }) {
                    let av = self.eval_expr(a)?;
                    let cv = self.cast_val(&av, &p.ty, a.span)?;
                    self.free_val(&av);
                    arg_vals.push((p.name.clone(), cv));
                    continue;
                }
                return Err(self.err(
                    a.span,
                    "X3000",
                    format!(
                        "resource argument for `{}` must be a declared resource",
                        p.name
                    ),
                ));
            }
            match p.dir {
                ParamDir::In => {
                    let cv = self.eval_init(&p.ty, a)?;
                    arg_vals.push((p.name.clone(), cv));
                }
                ParamDir::InOut => {
                    let lv = self.resolve_lvalue(a)?;
                    let av = self.read_lvalue(&lv, a.span)?;
                    let cv = self.cast_val(&av, &p.ty, a.span)?;
                    self.free_val(&av);
                    arg_vals.push((p.name.clone(), cv));
                    out_bindings.push((lv, p.name.clone()));
                }
                ParamDir::Out => {
                    let lv = self.resolve_lvalue(a)?;
                    let zv = self.make_zero_val(&p.ty);
                    arg_vals.push((p.name.clone(), zv));
                    out_bindings.push((lv, p.name.clone()));
                }
            }
        }

        let has_early = has_early_return_in_fn(&func.body);
        let did_ret_reg = if has_early {
            let r = self.alloc_temp();
            self.sm5
                .emit_body(OP_MOV, false, false, &[Op::dst_r(r, 0x1), Op::imm1(0)]);
            Some(r)
        } else {
            None
        };
        let ret_val = if func.ret_ty.is_void() {
            None
        } else {
            Some(self.make_zero_val(&func.ret_ty))
        };

        self.push_scope();
        for (pname, canon_res) in res_bindings {
            self.insert_resource_alias(pname, canon_res);
        }
        let mut saved_cb_vars: Vec<(String, Option<(usize, Ty)>)> =
            Vec::with_capacity(cb_bindings.len());
        for (pname, cb_entry) in cb_bindings {
            let prev = self.cb_var_map.insert(pname.clone(), cb_entry);
            saved_cb_vars.push((pname, prev));
        }
        for (name, val) in arg_vals {
            self.insert_var(name, val);
        }
        self.inline_stack.push(InlineFnCtx {
            ret_val,
            did_ret_reg,
            in_loop_depth: 0,
            in_switch_depth: 0,
            this_scope_idx: None,
            this_struct: None,
            this_is_const: false,
        });
        let lower_res = self.lower_stmt_list(&func.body);
        let ctx = self.inline_stack.pop().unwrap();
        for (pname, prev) in saved_cb_vars.into_iter().rev() {
            if let Some(entry) = prev {
                self.cb_var_map.insert(pname, entry);
            } else {
                self.cb_var_map.remove(&pname);
            }
        }
        lower_res?;

        // Store out/inout parameters back before popping scope
        for (lv, pname) in out_bindings {
            if let Some(pval) = self.lookup_var(&pname).cloned() {
                self.write_lvalue(lv, &pval, span)?;
            }
        }
        self.pop_scope();
        if let Some(dr) = ctx.did_ret_reg {
            self.free_regs(&[dr]);
        }
        Ok(ctx.ret_val.unwrap_or(Val {
            ty: Ty::Scalar(ScalarTy::Void),
            regs: Vec::new(),
        }))
    }

    pub(crate) fn eval_struct_method_call(
        &mut self,
        obj: &Expr,
        struct_name: &str,
        method: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        let Some((_, func)) = self.resolve_struct_method_exact(struct_name, method, args, span)?
        else {
            return Err(self.err(
                span,
                "X3020",
                format!("struct `{struct_name}` has no method `{method}`"),
            ));
        };
        self.eval_struct_method_impl(obj, struct_name, &func, args, span)
    }

    fn eval_struct_method_impl(
        &mut self,
        obj: &Expr,
        struct_name: &str,
        func: &FunctionDecl,
        args: &[Expr],
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        if self.inline_stack.len() >= 8 {
            return Err(self.err(
                span,
                "X3020",
                format!(
                    "inline call depth exceeded while calling `{struct_name}.{}`",
                    func.name
                ),
            ));
        }
        if args.len() != func.params.len() {
            return Err(self.err(
                span,
                "X3013",
                format!(
                    "`{struct_name}.{}` expects {} argument(s), got {}",
                    func.name,
                    func.params.len(),
                    args.len()
                ),
            ));
        }

        let mut visited = BTreeSet::new();
        let mutates_this = self.method_mutates_this(struct_name, func, &mut visited);

        let (recv_lv, this_val_opt) = if func.is_static_method {
            (None, None)
        } else if mutates_this {
            let lv = self.resolve_lvalue(obj)?;
            let rv = self.read_lvalue(&lv, obj.span)?;
            let copied = self.copy_val(&rv);
            self.free_val(&rv);
            (Some(lv), Some(copied))
        } else {
            let rv = self.eval_expr(obj)?;
            (None, Some(rv))
        };

        let mut arg_vals = Vec::with_capacity(args.len());
        let mut res_bindings: Vec<(String, String)> = Vec::new();
        let mut cb_bindings: Vec<(String, (usize, Ty))> = Vec::new();
        let mut out_bindings: Vec<(LValue, String)> = Vec::new();
        for (p, a) in func.params.iter().zip(args.iter()) {
            if p.ty.is_handle_resource() {
                if !matches!(p.dir, ParamDir::In) {
                    if let Some(ref tv) = this_val_opt {
                        self.free_val(tv);
                    }
                    return Err(self.err(
                        a.span,
                        "X3000",
                        format!("resource parameter `{}` must be passed by `in`", p.name),
                    ));
                }
                if let ExprKind::Ident(arg_name) = &a.kind {
                    if matches!(p.ty, Ty::ConstantBuffer(_)) {
                        if let Some(cb_entry) = self.cb_var_map.get(arg_name).cloned() {
                            self.used_cbs.insert(cb_entry.0);
                            cb_bindings.push((p.name.clone(), cb_entry));
                            continue;
                        }
                    }
                    let is_dyn_samp = matches!(p.ty, Ty::SamplerState { .. })
                        && self.lookup_var(arg_name).is_some();
                    if !is_dyn_samp {
                        if let Some(res) = self.lookup_resource(arg_name) {
                            self.used_resources.insert(res.name.clone());
                            res_bindings.push((p.name.clone(), res.name));
                            continue;
                        }
                    }
                }
                if matches!(p.ty, Ty::SamplerState { .. }) {
                    let av = self.eval_expr(a)?;
                    let cv = self.cast_val(&av, &p.ty, a.span)?;
                    self.free_val(&av);
                    arg_vals.push((p.name.clone(), cv));
                    continue;
                }
                if let Some(ref tv) = this_val_opt {
                    self.free_val(tv);
                }
                return Err(self.err(
                    a.span,
                    "X3000",
                    format!(
                        "resource argument for `{}` must be a declared resource",
                        p.name
                    ),
                ));
            }
            match p.dir {
                ParamDir::In => {
                    let cv = self.eval_init(&p.ty, a)?;
                    arg_vals.push((p.name.clone(), cv));
                }
                ParamDir::InOut => {
                    let lv = self.resolve_lvalue(a)?;
                    let av = self.read_lvalue(&lv, a.span)?;
                    let cv = self.cast_val(&av, &p.ty, a.span)?;
                    self.free_val(&av);
                    arg_vals.push((p.name.clone(), cv));
                    out_bindings.push((lv, p.name.clone()));
                }
                ParamDir::Out => {
                    let lv = self.resolve_lvalue(a)?;
                    let zv = self.make_zero_val(&p.ty);
                    arg_vals.push((p.name.clone(), zv));
                    out_bindings.push((lv, p.name.clone()));
                }
            }
        }

        let has_early = has_early_return_in_fn(&func.body);
        let did_ret_reg = if has_early {
            let r = self.alloc_temp();
            self.sm5
                .emit_body(OP_MOV, false, false, &[Op::dst_r(r, 0x1), Op::imm1(0)]);
            Some(r)
        } else {
            None
        };
        let ret_val = if func.ret_ty.is_void() {
            None
        } else {
            Some(self.make_zero_val(&func.ret_ty))
        };

        let this_scope_idx = self.scopes.len();
        self.push_scope();
        for (pname, canon_res) in res_bindings {
            self.insert_resource_alias(pname, canon_res);
        }
        let mut saved_cb_vars: Vec<(String, Option<(usize, Ty)>)> =
            Vec::with_capacity(cb_bindings.len());
        for (pname, cb_entry) in cb_bindings {
            let prev = self.cb_var_map.insert(pname.clone(), cb_entry);
            saved_cb_vars.push((pname, prev));
        }
        if let Some(ref tv) = this_val_opt {
            self.insert_var("this".to_owned(), tv.clone());
        }
        for (name, val) in arg_vals {
            self.insert_var(name, val);
        }
        self.inline_stack.push(InlineFnCtx {
            ret_val,
            did_ret_reg,
            in_loop_depth: 0,
            in_switch_depth: 0,
            this_scope_idx: if func.is_static_method {
                None
            } else {
                Some(this_scope_idx)
            },
            this_struct: if func.is_static_method {
                None
            } else {
                Some(struct_name.to_owned())
            },
            this_is_const: func.is_const_method,
        });
        let lower_res = self.lower_stmt_list(&func.body);
        let ctx = self.inline_stack.pop().unwrap();
        for (pname, prev) in saved_cb_vars.into_iter().rev() {
            if let Some(entry) = prev {
                self.cb_var_map.insert(pname, entry);
            } else {
                self.cb_var_map.remove(&pname);
            }
        }
        lower_res?;

        for (lv, pname) in out_bindings {
            if let Some(pval) = self.scopes[this_scope_idx].get(&pname).cloned() {
                self.write_lvalue(lv, &pval, span)?;
            }
        }
        let updated_this = self.scopes[this_scope_idx].get("this").cloned();
        self.pop_scope();
        if let Some(lv) = recv_lv {
            if let Some(ref ut) = updated_this {
                self.write_lvalue(lv, ut, span)?;
            }
        }
        if let Some(ref tv) = updated_this {
            self.free_val(tv);
        }
        if let Some(dr) = ctx.did_ret_reg {
            self.free_regs(&[dr]);
        }
        Ok(ctx.ret_val.unwrap_or(Val {
            ty: Ty::Scalar(ScalarTy::Void),
            regs: Vec::new(),
        }))
    }

    fn eval_unary(
        &mut self,
        op: UnaryOp,
        inner: &Expr,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        match op {
            UnaryOp::PreInc | UnaryOp::PreDec | UnaryOp::PostInc | UnaryOp::PostDec => {
                let lv = self.resolve_lvalue(inner)?;
                let old = self.read_lvalue(&lv, span)?;
                let s = old.ty.scalar_kind().unwrap_or(ScalarTy::Int);
                let delta: i32 = if matches!(op, UnaryOp::PreInc | UnaryOp::PostInc) {
                    1
                } else {
                    -1
                };
                let next_regs = self.alloc_temps_for(&old.ty);
                let mask = ty_mask(&old.ty);
                for (i, &next) in next_regs.iter().enumerate() {
                    match s {
                        ScalarTy::Float => {
                            self.sm5.emit_body(
                                OP_ADD,
                                false,
                                false,
                                &[
                                    Op::dst_r(next, mask),
                                    Op::src_r(old.regs[i], [0, 1, 2, 3]),
                                    Op::imm_f(delta as f32),
                                ],
                            );
                        }
                        ScalarTy::Double => {
                            let rmask = f64_reg_mask(&old.ty, i);
                            let bits = 1.0f64.to_bits();
                            let lo = bits as u32;
                            let hi = (bits >> 32) as u32;
                            let one = self.alloc_temp();
                            self.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[Op::dst_r(one, rmask), Op::imm4([lo, hi, lo, hi])],
                            );
                            let fop = if delta > 0 { SM5_OP_DADD } else { SM5_OP_DSUB };
                            self.sm5.emit_body(
                                fop,
                                false,
                                false,
                                &[
                                    Op::dst_r(next, rmask),
                                    Op::src_r(old.regs[i], [0, 1, 2, 3]),
                                    Op::src_r(one, [0, 1, 2, 3]),
                                ],
                            );
                            self.free_regs(&[one]);
                        }
                        ScalarTy::Int64 | ScalarTy::Uint64 => {
                            let one = self.alloc_temp();
                            self.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[Op::dst_r(one, 0x1), Op::imm1(1)],
                            );
                            self.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[Op::dst_r(one, 0x2), Op::imm1(0)],
                            );
                            if delta > 0 {
                                self.emit_add_i64(next, old.regs[i], one);
                            } else {
                                self.emit_sub_i64(next, old.regs[i], one);
                            }
                            self.free_regs(&[one]);
                        }
                        _ => {
                            self.sm5.emit_body(
                                OP_IADD,
                                false,
                                false,
                                &[
                                    Op::dst_r(next, mask),
                                    Op::src_r(old.regs[i], [0, 1, 2, 3]),
                                    Op::imm1(delta as u32),
                                ],
                            );
                            self.narrow_int16_reg(s, next, mask);
                        }
                    }
                }
                let next_val = Val {
                    ty: old.ty.clone(),
                    regs: next_regs,
                };
                self.write_lvalue(lv, &next_val, span)?;
                if matches!(op, UnaryOp::PreInc | UnaryOp::PreDec) {
                    self.free_val(&old);
                    Ok(next_val)
                } else {
                    self.free_val(&next_val);
                    Ok(old)
                }
            }
            UnaryOp::Pos => self.eval_expr(inner),
            UnaryOp::Neg => {
                let v = self.eval_expr(inner)?;
                let s = v.ty.scalar_kind().unwrap_or(ScalarTy::Float);
                let out_regs = self.alloc_temps_for(&v.ty);
                let mask = ty_mask(&v.ty);
                for (i, (&d, &sr)) in out_regs.iter().zip(v.regs.iter()).enumerate() {
                    match s {
                        ScalarTy::Float | ScalarTy::Float16 => self.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[Op::dst_r(d, mask), Op::src_r(sr, [0, 1, 2, 3]).with_neg()],
                        ),
                        ScalarTy::Double => self.sm5.emit_body(
                            SM5_OP_DNEG,
                            false,
                            false,
                            &[
                                Op::dst_r(d, f64_reg_mask(&v.ty, i)),
                                Op::src_r(sr, [0, 1, 2, 3]),
                            ],
                        ),
                        ScalarTy::Int64 | ScalarTy::Uint64 => self.emit_neg_i64(d, sr),
                        _ => {
                            self.sm5.emit_body(
                                OP_INEG,
                                false,
                                false,
                                &[Op::dst_r(d, mask), Op::src_r(sr, [0, 1, 2, 3])],
                            );
                            self.narrow_int16_reg(s, d, mask);
                        }
                    }
                }
                let ty = v.ty.clone();
                self.free_val(&v);
                Ok(Val { ty, regs: out_regs })
            }
            UnaryOp::BitNot => {
                let v = self.eval_expr(inner)?;
                let s = v.ty.scalar_kind();
                let is_64 = s.is_some_and(is_64bit_scalar);
                let out_regs = self.alloc_temps_for(&v.ty);
                let mask = ty_mask(&v.ty);
                for (i, (&dst, &src)) in out_regs.iter().zip(v.regs.iter()).enumerate() {
                    let rmask = if is_64 { f64_reg_mask(&v.ty, i) } else { mask };
                    self.sm5.emit_body(
                        OP_NOT,
                        false,
                        false,
                        &[Op::dst_r(dst, rmask), Op::src_r(src, [0, 1, 2, 3])],
                    );
                    if let Some(sk) = s {
                        self.narrow_int16_reg(sk, dst, rmask);
                    }
                }
                let ty = v.ty.clone();
                self.free_val(&v);
                Ok(Val { ty, regs: out_regs })
            }
            UnaryOp::LogNot => {
                let v = self.eval_expr(inner)?;
                let bty = match &v.ty {
                    Ty::Vec(_, n) => Ty::Vec(ScalarTy::Bool, *n),
                    _ => Ty::Scalar(ScalarTy::Bool),
                };
                let cb = self.cast_val(&v, &bty, span)?;
                self.free_val(&v);
                let dst = self.alloc_temp();
                self.sm5.emit_body(
                    OP_IEQ,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, ty_mask(&bty)),
                        Op::src_r(cb.regs[0], [0, 1, 2, 3]),
                        Op::imm1(0),
                    ],
                );
                self.free_val(&cb);
                Ok(Val {
                    ty: bty,
                    regs: vec![dst],
                })
            }
        }
    }

    pub fn eval_binary(
        &mut self,
        op: BinaryOp,
        lhs: &Expr,
        rhs: &Expr,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        if matches!(op, BinaryOp::LogAnd | BinaryOp::LogOr) {
            let lv = self.eval_expr(lhs)?;
            let lhs_vec_n = match &lv.ty {
                Ty::Vec(_, n) if *n >= 2 => Some(*n),
                _ => None,
            };
            let rhs_vec_n = match self.infer_expr_ty(rhs) {
                Some(Ty::Vec(_, n)) if n >= 2 => Some(n),
                _ => None,
            };
            if lhs_vec_n.is_some() || rhs_vec_n.is_some() {
                // HLSL vector logical operators evaluate component-wise across all lanes
                // without short-circuiting. Scalar operands broadcast to the vector width.
                let rv = self.eval_expr(rhs)?;
                let out_n = match (lhs_vec_n, &rv.ty) {
                    (Some(ln), Ty::Vec(_, rn)) if ln == *rn => ln,
                    (Some(ln), Ty::Vec(_, rn)) => {
                        self.free_val(&lv);
                        self.free_val(&rv);
                        return Err(self.err(
                            span,
                            "X3017",
                            format!("mismatched vector widths ({ln} vs {rn}) in logical operator"),
                        ));
                    }
                    (Some(ln), _) => ln,
                    (None, Ty::Vec(_, rn)) => *rn,
                    (None, _) => rhs_vec_n.unwrap_or(1),
                };
                let b_ty = if out_n >= 2 {
                    Ty::Vec(ScalarTy::Bool, out_n)
                } else {
                    Ty::Scalar(ScalarTy::Bool)
                };
                let lb = self.cast_val(&lv, &b_ty, span)?;
                let rb = self.cast_val(&rv, &b_ty, span)?;
                self.free_val(&lv);
                self.free_val(&rv);
                let res = self.alloc_temp();
                let bit_op = if op == BinaryOp::LogAnd {
                    OP_AND
                } else {
                    OP_OR
                };
                self.sm5.emit_body(
                    bit_op,
                    false,
                    false,
                    &[
                        Op::dst_r(res, ty_mask(&b_ty)),
                        Op::src_r(lb.regs[0], [0, 1, 2, 3]),
                        Op::src_r(rb.regs[0], [0, 1, 2, 3]),
                    ],
                );
                self.free_val(&lb);
                self.free_val(&rb);
                return Ok(Val {
                    ty: b_ty,
                    regs: vec![res],
                });
            }
            let b_ty = Ty::Scalar(ScalarTy::Bool);
            let lb = self.cast_val(&lv, &b_ty, span)?;
            self.free_val(&lv);
            let res = self.alloc_temp();
            if op == BinaryOp::LogAnd {
                self.sm5
                    .emit_body(OP_MOV, false, false, &[Op::dst_r(res, 0x1), Op::imm1(0)]);
                self.sm5
                    .emit_body(OP_IF, false, true, &[Op::src_r(lb.regs[0], [0, 0, 0, 0])]);
            } else {
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(res, 0x1), Op::imm1(0xFFFF_FFFF)],
                );
                self.sm5
                    .emit_body(OP_IF, false, false, &[Op::src_r(lb.regs[0], [0, 0, 0, 0])]);
            }
            self.free_val(&lb);
            let rv = self.eval_expr(rhs)?;
            let rb = self.cast_val(&rv, &b_ty, span)?;
            self.free_val(&rv);
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(res, 0x1), Op::src_r(rb.regs[0], [0, 0, 0, 0])],
            );
            self.free_val(&rb);
            self.sm5.emit_body(OP_ENDIF, false, false, &[]);
            return Ok(Val {
                ty: b_ty,
                regs: vec![res],
            });
        }

        let lv = self.eval_expr(lhs)?;
        let rv = self.eval_expr(rhs)?;
        let is_shift = matches!(op, BinaryOp::Shl | BinaryOp::Shr);
        let unified = if is_shift {
            lv.ty.clone()
        } else {
            self.unify_binary_types(&lv.ty, &rv.ty, span)?
        };
        let scalar = unified.scalar_kind().unwrap_or(ScalarTy::Float);
        let is_i64 = matches!(scalar, ScalarTy::Int64 | ScalarTy::Uint64);
        let a = self.cast_val(&lv, &unified, span)?;
        let b = if is_shift && is_i64 {
            let sh_ty = match &unified {
                Ty::Vec(_, n) => Ty::Vec(ScalarTy::Uint, *n),
                _ => Ty::Scalar(ScalarTy::Uint),
            };
            self.cast_val(&rv, &sh_ty, span)?
        } else {
            self.cast_val(&rv, &unified, span)?
        };
        self.free_val(&lv);
        self.free_val(&rv);

        let is_cmp = matches!(
            op,
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge | BinaryOp::Eq | BinaryOp::Ne
        );
        let out_ty = if is_cmp {
            match &unified {
                Ty::Vec(_, n) => Ty::Vec(ScalarTy::Bool, *n),
                _ => Ty::Scalar(ScalarTy::Bool),
            }
        } else {
            unified.clone()
        };
        let mask = ty_mask(&out_ty);
        let out_regs = self.alloc_temps_for(&out_ty);

        if scalar == ScalarTy::Double && is_cmp {
            let cmp_op = match op {
                BinaryOp::Eq => SM5_OP_DEQ,
                BinaryOp::Ne => SM5_OP_DNE,
                BinaryOp::Lt => SM5_OP_DLT,
                BinaryOp::Le => SM5_OP_DLE,
                BinaryOp::Ge => SM5_OP_DGE,
                BinaryOp::Gt => SM5_OP_DGT,
                _ => unreachable!(),
            };
            let lanes = match &unified {
                Ty::Vec(_, n) => usize::from(*n).max(1),
                _ => 1,
            };
            let r0_mask = if lanes >= 2 { 0x3 } else { 0x1 };
            self.sm5.emit_body(
                cmp_op,
                false,
                false,
                &[
                    Op::dst_r(out_regs[0], r0_mask),
                    Op::src_r(a.regs[0], [0, 1, 2, 3]),
                    Op::src_r(b.regs[0], [0, 1, 2, 3]),
                ],
            );
            if lanes > 2 {
                let r1_lanes = lanes - 2;
                let r1_mask = if r1_lanes >= 2 { 0x3 } else { 0x1 };
                let dst_hi_mask = if r1_lanes >= 2 { 0xC } else { 0x4 };
                let tmp = self.alloc_temp();
                self.sm5.emit_body(
                    cmp_op,
                    false,
                    false,
                    &[
                        Op::dst_r(tmp, r1_mask),
                        Op::src_r(a.regs[1], [0, 1, 2, 3]),
                        Op::src_r(b.regs[1], [0, 1, 2, 3]),
                    ],
                );
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[
                        Op::dst_r(out_regs[0], dst_hi_mask),
                        Op::src_r(tmp, [0, 0, 0, 1]),
                    ],
                );
                self.free_regs(&[tmp]);
            }
            self.free_val(&a);
            self.free_val(&b);
            return Ok(Val {
                ty: out_ty,
                regs: out_regs,
            });
        }

        for (idx, &d) in out_regs.iter().enumerate() {
            let ra = a.regs[idx];
            let rb = b.regs[idx];
            let sa = Op::src_r(ra, [0, 1, 2, 3]);
            let sb = Op::src_r(rb, [0, 1, 2, 3]);
            let dst = Op::dst_r(d, mask);

            if is_i64 {
                self.emit_binary_i64(op, scalar == ScalarTy::Int64, d, ra, rb, span)?;
                continue;
            }

            if scalar == ScalarTy::Double {
                self.emit_binary_f64(op, f64_reg_mask(&unified, idx), d, ra, rb, span)?;
                continue;
            }

            match (op, scalar) {
                (BinaryOp::Add, ScalarTy::Float | ScalarTy::Float16) => {
                    self.sm5.emit_body(OP_ADD, false, false, &[dst, sa, sb])
                }
                (BinaryOp::Add, _) => self.sm5.emit_body(OP_IADD, false, false, &[dst, sa, sb]),
                (BinaryOp::Sub, ScalarTy::Float | ScalarTy::Float16) => {
                    self.sm5
                        .emit_body(OP_ADD, false, false, &[dst, sa, sb.with_neg()]);
                }
                (BinaryOp::Sub, _) => {
                    let nb = self.alloc_temp();
                    self.sm5
                        .emit_body(OP_INEG, false, false, &[Op::dst_r(nb, mask), sb]);
                    self.sm5.emit_body(
                        OP_IADD,
                        false,
                        false,
                        &[dst, sa, Op::src_r(nb, [0, 1, 2, 3])],
                    );
                    self.free_regs(&[nb]);
                }
                (BinaryOp::Mul, ScalarTy::Float | ScalarTy::Float16) => {
                    self.sm5.emit_body(OP_MUL, false, false, &[dst, sa, sb])
                }
                (BinaryOp::Mul, ScalarTy::Int | ScalarTy::Int16) => {
                    self.sm5
                        .emit_body(OP_IMUL, false, false, &[Op::null(), dst, sa, sb]);
                }
                (BinaryOp::Mul, _) => {
                    self.sm5
                        .emit_body(OP_UMUL, false, false, &[Op::null(), dst, sa, sb]);
                }
                (BinaryOp::Div, ScalarTy::Float | ScalarTy::Float16) => {
                    self.sm5.emit_body(OP_DIV, false, false, &[dst, sa, sb])
                }
                (BinaryOp::Div, ScalarTy::Uint | ScalarTy::Uint16) => {
                    self.sm5
                        .emit_body(OP_UDIV, false, false, &[dst, Op::null(), sa, sb]);
                }
                (BinaryOp::Rem, ScalarTy::Uint | ScalarTy::Uint16) => {
                    self.sm5
                        .emit_body(OP_UDIV, false, false, &[Op::null(), dst, sa, sb]);
                }
                (BinaryOp::Div | BinaryOp::Rem, ScalarTy::Int | ScalarTy::Int16) => {
                    self.emit_signed_idiv_irem(op == BinaryOp::Div, mask, d, ra, rb);
                }
                (BinaryOp::Rem, ScalarTy::Float | ScalarTy::Float16) => {
                    // a - b * trunc(a / b)
                    let q = self.alloc_temp();
                    self.sm5
                        .emit_body(OP_DIV, false, false, &[Op::dst_r(q, mask), sa, sb]);
                    self.sm5.emit_body(
                        OP_ROUND_Z,
                        false,
                        false,
                        &[Op::dst_r(q, mask), Op::src_r(q, [0, 1, 2, 3])],
                    );
                    self.sm5.emit_body(
                        OP_MAD,
                        false,
                        false,
                        &[dst, Op::src_r(q, [0, 1, 2, 3]).with_neg(), sb, sa],
                    );
                    self.free_regs(&[q]);
                }
                (BinaryOp::Shl, _) => self.sm5.emit_body(OP_ISHL, false, false, &[dst, sa, sb]),
                (BinaryOp::Shr, ScalarTy::Int | ScalarTy::Int16) => {
                    self.sm5.emit_body(OP_ISHR, false, false, &[dst, sa, sb])
                }
                (BinaryOp::Shr, _) => self.sm5.emit_body(OP_USHR, false, false, &[dst, sa, sb]),
                (BinaryOp::BitAnd, _) => self.sm5.emit_body(OP_AND, false, false, &[dst, sa, sb]),
                (BinaryOp::BitOr, _) => self.sm5.emit_body(OP_OR, false, false, &[dst, sa, sb]),
                (BinaryOp::BitXor, _) => self.sm5.emit_body(OP_XOR, false, false, &[dst, sa, sb]),
                (BinaryOp::Lt, ScalarTy::Float | ScalarTy::Float16) => {
                    self.sm5.emit_body(OP_LT, false, false, &[dst, sa, sb])
                }
                (BinaryOp::Gt, ScalarTy::Float | ScalarTy::Float16) => {
                    self.sm5.emit_body(OP_LT, false, false, &[dst, sb, sa])
                }
                (BinaryOp::Ge, ScalarTy::Float | ScalarTy::Float16) => {
                    self.sm5.emit_body(OP_GE, false, false, &[dst, sa, sb])
                }
                (BinaryOp::Le, ScalarTy::Float | ScalarTy::Float16) => {
                    self.sm5.emit_body(OP_GE, false, false, &[dst, sb, sa])
                }
                (BinaryOp::Eq, ScalarTy::Float | ScalarTy::Float16) => {
                    self.sm5.emit_body(OP_EQ, false, false, &[dst, sa, sb])
                }
                (BinaryOp::Ne, ScalarTy::Float | ScalarTy::Float16) => {
                    self.sm5.emit_body(OP_NE, false, false, &[dst, sa, sb])
                }
                (BinaryOp::Lt, ScalarTy::Int | ScalarTy::Int16) => {
                    self.sm5.emit_body(OP_ILT, false, false, &[dst, sa, sb])
                }
                (BinaryOp::Gt, ScalarTy::Int | ScalarTy::Int16) => {
                    self.sm5.emit_body(OP_ILT, false, false, &[dst, sb, sa])
                }
                (BinaryOp::Ge, ScalarTy::Int | ScalarTy::Int16) => {
                    self.sm5.emit_body(OP_IGE, false, false, &[dst, sa, sb])
                }
                (BinaryOp::Le, ScalarTy::Int | ScalarTy::Int16) => {
                    self.sm5.emit_body(OP_IGE, false, false, &[dst, sb, sa])
                }
                (BinaryOp::Lt, _) => self.sm5.emit_body(OP_ULT, false, false, &[dst, sa, sb]),
                (BinaryOp::Gt, _) => self.sm5.emit_body(OP_ULT, false, false, &[dst, sb, sa]),
                (BinaryOp::Ge, _) => self.sm5.emit_body(OP_UGE, false, false, &[dst, sa, sb]),
                (BinaryOp::Le, _) => self.sm5.emit_body(OP_UGE, false, false, &[dst, sb, sa]),
                (BinaryOp::Eq, _) => self.sm5.emit_body(OP_IEQ, false, false, &[dst, sa, sb]),
                (BinaryOp::Ne, _) => self.sm5.emit_body(OP_INE, false, false, &[dst, sa, sb]),
                _ => {
                    return Err(self.err(
                        span,
                        "X3000",
                        format!("unsupported binary op {op:?} on {scalar:?}"),
                    ));
                }
            }
            if matches!(
                op,
                BinaryOp::Add
                    | BinaryOp::Sub
                    | BinaryOp::Mul
                    | BinaryOp::Div
                    | BinaryOp::Rem
                    | BinaryOp::Shl
                    | BinaryOp::Shr
            ) {
                self.narrow_int16_reg(scalar, d, mask);
            }
        }

        self.free_val(&a);
        self.free_val(&b);
        Ok(Val {
            ty: out_ty,
            regs: out_regs,
        })
    }

    fn emit_binary_f64(
        &mut self,
        op: BinaryOp,
        rmask: u8,
        dst: u32,
        a: u32,
        b: u32,
        span: Span,
    ) -> Result<(), HlslCompileError> {
        let fop = match op {
            BinaryOp::Add => SM5_OP_DADD,
            BinaryOp::Sub => SM5_OP_DSUB,
            BinaryOp::Mul => SM5_OP_DMUL,
            BinaryOp::Div => SM5_OP_DDIV,
            BinaryOp::Rem => SM5_OP_DREM,
            _ => {
                return Err(self.err(
                    span,
                    "X3000",
                    format!("unsupported binary op {op:?} on ScalarTy::Double"),
                ));
            }
        };
        self.sm5.emit_body(
            fop,
            false,
            false,
            &[
                Op::dst_r(dst, rmask),
                Op::src_r(a, [0, 1, 2, 3]),
                Op::src_r(b, [0, 1, 2, 3]),
            ],
        );
        Ok(())
    }

    fn emit_neg_i64(&mut self, dst: u32, src: u32) {
        // Two's complement 64-bit negation: 0 - (lo, hi) with borrow from lo to hi.
        let neg_lo = self.alloc_temp();
        let borrow = self.alloc_temp();
        let neg_hi = self.alloc_temp();
        self.sm5.emit_body(
            OP_USUBB,
            false,
            false,
            &[
                Op::dst_r(neg_lo, 0x1),
                Op::dst_r(borrow, 0x1),
                Op::imm1(0),
                Op::src_r(src, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_USUBB,
            false,
            false,
            &[
                Op::dst_r(neg_hi, 0x1),
                Op::null(),
                Op::imm1(0),
                Op::src_r(src, [1, 1, 1, 1]),
            ],
        );
        self.sm5.emit_body(
            OP_USUBB,
            false,
            false,
            &[
                Op::dst_r(dst, 0x2),
                Op::null(),
                Op::src_r(neg_hi, [0, 0, 0, 0]),
                Op::src_r(borrow, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_MOV,
            false,
            false,
            &[Op::dst_r(dst, 0x1), Op::src_r(neg_lo, [0, 0, 0, 0])],
        );
        self.free_regs(&[neg_lo, borrow, neg_hi]);
    }

    fn emit_add_i64(&mut self, dst: u32, a: u32, b: u32) {
        let sum_lo = self.alloc_temp();
        let carry = self.alloc_temp();
        let sum_hi = self.alloc_temp();
        self.sm5.emit_body(
            OP_UADDC,
            false,
            false,
            &[
                Op::dst_r(sum_lo, 0x1),
                Op::dst_r(carry, 0x1),
                Op::src_r(a, [0, 0, 0, 0]),
                Op::src_r(b, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_IADD,
            false,
            false,
            &[
                Op::dst_r(sum_hi, 0x1),
                Op::src_r(a, [1, 1, 1, 1]),
                Op::src_r(b, [1, 1, 1, 1]),
            ],
        );
        self.sm5.emit_body(
            OP_IADD,
            false,
            false,
            &[
                Op::dst_r(dst, 0x2),
                Op::src_r(sum_hi, [0, 0, 0, 0]),
                Op::src_r(carry, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_MOV,
            false,
            false,
            &[Op::dst_r(dst, 0x1), Op::src_r(sum_lo, [0, 0, 0, 0])],
        );
        self.free_regs(&[sum_lo, carry, sum_hi]);
    }

    fn emit_sub_i64(&mut self, dst: u32, a: u32, b: u32) {
        let diff_lo = self.alloc_temp();
        let borrow = self.alloc_temp();
        let diff_hi = self.alloc_temp();
        self.sm5.emit_body(
            OP_USUBB,
            false,
            false,
            &[
                Op::dst_r(diff_lo, 0x1),
                Op::dst_r(borrow, 0x1),
                Op::src_r(a, [0, 0, 0, 0]),
                Op::src_r(b, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_USUBB,
            false,
            false,
            &[
                Op::dst_r(diff_hi, 0x1),
                Op::null(),
                Op::src_r(a, [1, 1, 1, 1]),
                Op::src_r(b, [1, 1, 1, 1]),
            ],
        );
        self.sm5.emit_body(
            OP_USUBB,
            false,
            false,
            &[
                Op::dst_r(dst, 0x2),
                Op::null(),
                Op::src_r(diff_hi, [0, 0, 0, 0]),
                Op::src_r(borrow, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_MOV,
            false,
            false,
            &[Op::dst_r(dst, 0x1), Op::src_r(diff_lo, [0, 0, 0, 0])],
        );
        self.free_regs(&[diff_lo, borrow, diff_hi]);
    }

    fn emit_mul_i64(&mut self, dst: u32, a: u32, b: u32) {
        let prod_hi = self.alloc_temp();
        let prod_lo = self.alloc_temp();
        let t1 = self.alloc_temp();
        let t2 = self.alloc_temp();
        self.sm5.emit_body(
            OP_UMUL,
            false,
            false,
            &[
                Op::dst_r(prod_hi, 0x1),
                Op::dst_r(prod_lo, 0x1),
                Op::src_r(a, [0, 0, 0, 0]),
                Op::src_r(b, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_UMUL,
            false,
            false,
            &[
                Op::null(),
                Op::dst_r(t1, 0x1),
                Op::src_r(a, [0, 0, 0, 0]),
                Op::src_r(b, [1, 1, 1, 1]),
            ],
        );
        self.sm5.emit_body(
            OP_UMUL,
            false,
            false,
            &[
                Op::null(),
                Op::dst_r(t2, 0x1),
                Op::src_r(a, [1, 1, 1, 1]),
                Op::src_r(b, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_IADD,
            false,
            false,
            &[
                Op::dst_r(t1, 0x1),
                Op::src_r(prod_hi, [0, 0, 0, 0]),
                Op::src_r(t1, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_IADD,
            false,
            false,
            &[
                Op::dst_r(dst, 0x2),
                Op::src_r(t1, [0, 0, 0, 0]),
                Op::src_r(t2, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_MOV,
            false,
            false,
            &[Op::dst_r(dst, 0x1), Op::src_r(prod_lo, [0, 0, 0, 0])],
        );
        self.free_regs(&[prod_hi, prod_lo, t1, t2]);
    }

    fn emit_shl_i64(&mut self, dst: u32, a: u32, shift_reg: u32) {
        let s = self.alloc_temp();
        let is_big = self.alloc_temp();
        let is_zero = self.alloc_temp();
        let s_sub = self.alloc_temp();
        let neg_s = self.alloc_temp();
        let inv_s = self.alloc_temp();
        let lo_small = self.alloc_temp();
        let hi_small_a = self.alloc_temp();
        let hi_small_b = self.alloc_temp();
        let hi_small = self.alloc_temp();
        let hi_big = self.alloc_temp();
        let res_lo = self.alloc_temp();
        let res_hi = self.alloc_temp();

        self.sm5.emit_body(
            OP_AND,
            false,
            false,
            &[
                Op::dst_r(s, 0x1),
                Op::src_r(shift_reg, [0, 0, 0, 0]),
                Op::imm1(63),
            ],
        );
        self.sm5.emit_body(
            OP_UGE,
            false,
            false,
            &[
                Op::dst_r(is_big, 0x1),
                Op::src_r(s, [0, 0, 0, 0]),
                Op::imm1(32),
            ],
        );
        self.sm5.emit_body(
            OP_IEQ,
            false,
            false,
            &[
                Op::dst_r(is_zero, 0x1),
                Op::src_r(s, [0, 0, 0, 0]),
                Op::imm1(0),
            ],
        );
        self.sm5.emit_body(
            OP_IADD,
            false,
            false,
            &[
                Op::dst_r(s_sub, 0x1),
                Op::src_r(s, [0, 0, 0, 0]),
                Op::imm1((-32i32) as u32),
            ],
        );
        self.sm5.emit_body(
            OP_INEG,
            false,
            false,
            &[Op::dst_r(neg_s, 0x1), Op::src_r(s, [0, 0, 0, 0])],
        );
        self.sm5.emit_body(
            OP_IADD,
            false,
            false,
            &[
                Op::dst_r(inv_s, 0x1),
                Op::imm1(32),
                Op::src_r(neg_s, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_ISHL,
            false,
            false,
            &[
                Op::dst_r(lo_small, 0x1),
                Op::src_r(a, [0, 0, 0, 0]),
                Op::src_r(s, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_ISHL,
            false,
            false,
            &[
                Op::dst_r(hi_small_a, 0x1),
                Op::src_r(a, [1, 1, 1, 1]),
                Op::src_r(s, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_USHR,
            false,
            false,
            &[
                Op::dst_r(hi_small_b, 0x1),
                Op::src_r(a, [0, 0, 0, 0]),
                Op::src_r(inv_s, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_OR,
            false,
            false,
            &[
                Op::dst_r(hi_small, 0x1),
                Op::src_r(hi_small_a, [0, 0, 0, 0]),
                Op::src_r(hi_small_b, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_ISHL,
            false,
            false,
            &[
                Op::dst_r(hi_big, 0x1),
                Op::src_r(a, [0, 0, 0, 0]),
                Op::src_r(s_sub, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_MOVC,
            false,
            false,
            &[
                Op::dst_r(res_lo, 0x1),
                Op::src_r(is_big, [0, 0, 0, 0]),
                Op::imm1(0),
                Op::src_r(lo_small, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_MOVC,
            false,
            false,
            &[
                Op::dst_r(res_hi, 0x1),
                Op::src_r(is_big, [0, 0, 0, 0]),
                Op::src_r(hi_big, [0, 0, 0, 0]),
                Op::src_r(hi_small, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_MOVC,
            false,
            false,
            &[
                Op::dst_r(dst, 0x1),
                Op::src_r(is_zero, [0, 0, 0, 0]),
                Op::src_r(a, [0, 0, 0, 0]),
                Op::src_r(res_lo, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_MOVC,
            false,
            false,
            &[
                Op::dst_r(dst, 0x2),
                Op::src_r(is_zero, [0, 0, 0, 0]),
                Op::src_r(a, [1, 1, 1, 1]),
                Op::src_r(res_hi, [0, 0, 0, 0]),
            ],
        );
        self.free_regs(&[
            s, is_big, is_zero, s_sub, neg_s, inv_s, lo_small, hi_small_a, hi_small_b, hi_small,
            hi_big, res_lo, res_hi,
        ]);
    }

    fn emit_shr_i64(&mut self, dst: u32, a: u32, shift_reg: u32, is_signed: bool) {
        let s = self.alloc_temp();
        let is_big = self.alloc_temp();
        let is_zero = self.alloc_temp();
        let s_sub = self.alloc_temp();
        let neg_s = self.alloc_temp();
        let inv_s = self.alloc_temp();
        let lo_small_a = self.alloc_temp();
        let lo_small_b = self.alloc_temp();
        let lo_small = self.alloc_temp();
        let hi_small = self.alloc_temp();
        let lo_big = self.alloc_temp();
        let hi_big = self.alloc_temp();
        let res_lo = self.alloc_temp();
        let res_hi = self.alloc_temp();
        let hi_shr_op = if is_signed { OP_ISHR } else { OP_USHR };

        self.sm5.emit_body(
            OP_AND,
            false,
            false,
            &[
                Op::dst_r(s, 0x1),
                Op::src_r(shift_reg, [0, 0, 0, 0]),
                Op::imm1(63),
            ],
        );
        self.sm5.emit_body(
            OP_UGE,
            false,
            false,
            &[
                Op::dst_r(is_big, 0x1),
                Op::src_r(s, [0, 0, 0, 0]),
                Op::imm1(32),
            ],
        );
        self.sm5.emit_body(
            OP_IEQ,
            false,
            false,
            &[
                Op::dst_r(is_zero, 0x1),
                Op::src_r(s, [0, 0, 0, 0]),
                Op::imm1(0),
            ],
        );
        self.sm5.emit_body(
            OP_IADD,
            false,
            false,
            &[
                Op::dst_r(s_sub, 0x1),
                Op::src_r(s, [0, 0, 0, 0]),
                Op::imm1((-32i32) as u32),
            ],
        );
        self.sm5.emit_body(
            OP_INEG,
            false,
            false,
            &[Op::dst_r(neg_s, 0x1), Op::src_r(s, [0, 0, 0, 0])],
        );
        self.sm5.emit_body(
            OP_IADD,
            false,
            false,
            &[
                Op::dst_r(inv_s, 0x1),
                Op::imm1(32),
                Op::src_r(neg_s, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_USHR,
            false,
            false,
            &[
                Op::dst_r(lo_small_a, 0x1),
                Op::src_r(a, [0, 0, 0, 0]),
                Op::src_r(s, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_ISHL,
            false,
            false,
            &[
                Op::dst_r(lo_small_b, 0x1),
                Op::src_r(a, [1, 1, 1, 1]),
                Op::src_r(inv_s, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_OR,
            false,
            false,
            &[
                Op::dst_r(lo_small, 0x1),
                Op::src_r(lo_small_a, [0, 0, 0, 0]),
                Op::src_r(lo_small_b, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            hi_shr_op,
            false,
            false,
            &[
                Op::dst_r(hi_small, 0x1),
                Op::src_r(a, [1, 1, 1, 1]),
                Op::src_r(s, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            hi_shr_op,
            false,
            false,
            &[
                Op::dst_r(lo_big, 0x1),
                Op::src_r(a, [1, 1, 1, 1]),
                Op::src_r(s_sub, [0, 0, 0, 0]),
            ],
        );
        if is_signed {
            self.sm5.emit_body(
                OP_ISHR,
                false,
                false,
                &[
                    Op::dst_r(hi_big, 0x1),
                    Op::src_r(a, [1, 1, 1, 1]),
                    Op::imm1(31),
                ],
            );
        } else {
            self.sm5
                .emit_body(OP_MOV, false, false, &[Op::dst_r(hi_big, 0x1), Op::imm1(0)]);
        }
        self.sm5.emit_body(
            OP_MOVC,
            false,
            false,
            &[
                Op::dst_r(res_lo, 0x1),
                Op::src_r(is_big, [0, 0, 0, 0]),
                Op::src_r(lo_big, [0, 0, 0, 0]),
                Op::src_r(lo_small, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_MOVC,
            false,
            false,
            &[
                Op::dst_r(res_hi, 0x1),
                Op::src_r(is_big, [0, 0, 0, 0]),
                Op::src_r(hi_big, [0, 0, 0, 0]),
                Op::src_r(hi_small, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_MOVC,
            false,
            false,
            &[
                Op::dst_r(dst, 0x1),
                Op::src_r(is_zero, [0, 0, 0, 0]),
                Op::src_r(a, [0, 0, 0, 0]),
                Op::src_r(res_lo, [0, 0, 0, 0]),
            ],
        );
        self.sm5.emit_body(
            OP_MOVC,
            false,
            false,
            &[
                Op::dst_r(dst, 0x2),
                Op::src_r(is_zero, [0, 0, 0, 0]),
                Op::src_r(a, [1, 1, 1, 1]),
                Op::src_r(res_hi, [0, 0, 0, 0]),
            ],
        );
        self.free_regs(&[
            s, is_big, is_zero, s_sub, neg_s, inv_s, lo_small_a, lo_small_b, lo_small, hi_small,
            lo_big, hi_big, res_lo, res_hi,
        ]);
    }

    fn emit_cmp_i64(&mut self, dst: u32, op: BinaryOp, a: u32, b: u32, is_signed: bool) {
        let hi_eq = self.alloc_temp();
        match op {
            BinaryOp::Eq | BinaryOp::Ne => {
                let lo_eq = self.alloc_temp();
                self.sm5.emit_body(
                    OP_IEQ,
                    false,
                    false,
                    &[
                        Op::dst_r(hi_eq, 0x1),
                        Op::src_r(a, [1, 1, 1, 1]),
                        Op::src_r(b, [1, 1, 1, 1]),
                    ],
                );
                self.sm5.emit_body(
                    OP_IEQ,
                    false,
                    false,
                    &[
                        Op::dst_r(lo_eq, 0x1),
                        Op::src_r(a, [0, 0, 0, 0]),
                        Op::src_r(b, [0, 0, 0, 0]),
                    ],
                );
                if op == BinaryOp::Eq {
                    self.sm5.emit_body(
                        OP_AND,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, 0x1),
                            Op::src_r(hi_eq, [0, 0, 0, 0]),
                            Op::src_r(lo_eq, [0, 0, 0, 0]),
                        ],
                    );
                } else {
                    let both_eq = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_AND,
                        false,
                        false,
                        &[
                            Op::dst_r(both_eq, 0x1),
                            Op::src_r(hi_eq, [0, 0, 0, 0]),
                            Op::src_r(lo_eq, [0, 0, 0, 0]),
                        ],
                    );
                    self.sm5.emit_body(
                        OP_NOT,
                        false,
                        false,
                        &[Op::dst_r(dst, 0x1), Op::src_r(both_eq, [0, 0, 0, 0])],
                    );
                    self.free_regs(&[both_eq]);
                }
                self.free_regs(&[lo_eq]);
            }
            BinaryOp::Lt | BinaryOp::Gt | BinaryOp::Le | BinaryOp::Ge => {
                // Compare high words with signed/unsigned op; low words are always unsigned.
                let (lhs, rhs, negate) = match op {
                    BinaryOp::Lt => (a, b, false),
                    BinaryOp::Gt => (b, a, false),
                    BinaryOp::Ge => (a, b, true),
                    BinaryOp::Le => (b, a, true),
                    _ => unreachable!(),
                };
                let hi_lt = self.alloc_temp();
                let lo_lt = self.alloc_temp();
                let tie_lt = self.alloc_temp();
                let lt_op = if is_signed { OP_ILT } else { OP_ULT };
                self.sm5.emit_body(
                    lt_op,
                    false,
                    false,
                    &[
                        Op::dst_r(hi_lt, 0x1),
                        Op::src_r(lhs, [1, 1, 1, 1]),
                        Op::src_r(rhs, [1, 1, 1, 1]),
                    ],
                );
                self.sm5.emit_body(
                    OP_IEQ,
                    false,
                    false,
                    &[
                        Op::dst_r(hi_eq, 0x1),
                        Op::src_r(lhs, [1, 1, 1, 1]),
                        Op::src_r(rhs, [1, 1, 1, 1]),
                    ],
                );
                self.sm5.emit_body(
                    OP_ULT,
                    false,
                    false,
                    &[
                        Op::dst_r(lo_lt, 0x1),
                        Op::src_r(lhs, [0, 0, 0, 0]),
                        Op::src_r(rhs, [0, 0, 0, 0]),
                    ],
                );
                self.sm5.emit_body(
                    OP_AND,
                    false,
                    false,
                    &[
                        Op::dst_r(tie_lt, 0x1),
                        Op::src_r(hi_eq, [0, 0, 0, 0]),
                        Op::src_r(lo_lt, [0, 0, 0, 0]),
                    ],
                );
                if negate {
                    let is_lt = self.alloc_temp();
                    self.sm5.emit_body(
                        OP_OR,
                        false,
                        false,
                        &[
                            Op::dst_r(is_lt, 0x1),
                            Op::src_r(hi_lt, [0, 0, 0, 0]),
                            Op::src_r(tie_lt, [0, 0, 0, 0]),
                        ],
                    );
                    self.sm5.emit_body(
                        OP_NOT,
                        false,
                        false,
                        &[Op::dst_r(dst, 0x1), Op::src_r(is_lt, [0, 0, 0, 0])],
                    );
                    self.free_regs(&[is_lt]);
                } else {
                    self.sm5.emit_body(
                        OP_OR,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, 0x1),
                            Op::src_r(hi_lt, [0, 0, 0, 0]),
                            Op::src_r(tie_lt, [0, 0, 0, 0]),
                        ],
                    );
                }
                self.free_regs(&[hi_lt, lo_lt, tie_lt]);
            }
            _ => unreachable!(),
        }
        self.free_regs(&[hi_eq]);
    }

    fn emit_binary_i64(
        &mut self,
        op: BinaryOp,
        is_signed: bool,
        dst: u32,
        a: u32,
        b: u32,
        span: Span,
    ) -> Result<(), HlslCompileError> {
        let sa = Op::src_r(a, [0, 1, 2, 3]);
        let sb = Op::src_r(b, [0, 1, 2, 3]);
        let d64 = Op::dst_r(dst, 0x3);
        match op {
            BinaryOp::Add => self.emit_add_i64(dst, a, b),
            BinaryOp::Sub => self.emit_sub_i64(dst, a, b),
            BinaryOp::Mul => self.emit_mul_i64(dst, a, b),
            BinaryOp::Shl => self.emit_shl_i64(dst, a, b),
            BinaryOp::Shr => self.emit_shr_i64(dst, a, b, is_signed),
            BinaryOp::BitAnd => self.sm5.emit_body(OP_AND, false, false, &[d64, sa, sb]),
            BinaryOp::BitOr => self.sm5.emit_body(OP_OR, false, false, &[d64, sa, sb]),
            BinaryOp::BitXor => self.sm5.emit_body(OP_XOR, false, false, &[d64, sa, sb]),
            BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Eq
            | BinaryOp::Ne => self.emit_cmp_i64(dst, op, a, b, is_signed),
            _ => {
                return Err(self.err(
                    span,
                    "X3000",
                    format!("unsupported binary op {op:?} on 64-bit integer"),
                ));
            }
        }
        Ok(())
    }

    fn emit_signed_idiv_irem(&mut self, is_div: bool, mask: u8, dst_r: u32, a_r: u32, b_r: u32) {
        let neg_a = self.alloc_temp();
        let neg_b = self.alloc_temp();
        let lt_a = self.alloc_temp();
        let lt_b = self.alloc_temp();
        let abs_a = self.alloc_temp();
        let abs_b = self.alloc_temp();
        let q = self.alloc_temp();
        let rem = self.alloc_temp();
        let neg_res = self.alloc_temp();
        let sign_chk = self.alloc_temp();

        let sa = Op::src_r(a_r, [0, 1, 2, 3]);
        let sb = Op::src_r(b_r, [0, 1, 2, 3]);
        self.sm5
            .emit_body(OP_INEG, false, false, &[Op::dst_r(neg_a, mask), sa]);
        self.sm5
            .emit_body(OP_INEG, false, false, &[Op::dst_r(neg_b, mask), sb]);
        self.sm5.emit_body(
            OP_ILT,
            false,
            false,
            &[Op::dst_r(lt_a, mask), sa, Op::imm1(0)],
        );
        self.sm5.emit_body(
            OP_ILT,
            false,
            false,
            &[Op::dst_r(lt_b, mask), sb, Op::imm1(0)],
        );
        self.sm5.emit_body(
            OP_MOVC,
            false,
            false,
            &[
                Op::dst_r(abs_a, mask),
                Op::src_r(lt_a, [0, 1, 2, 3]),
                Op::src_r(neg_a, [0, 1, 2, 3]),
                sa,
            ],
        );
        self.sm5.emit_body(
            OP_MOVC,
            false,
            false,
            &[
                Op::dst_r(abs_b, mask),
                Op::src_r(lt_b, [0, 1, 2, 3]),
                Op::src_r(neg_b, [0, 1, 2, 3]),
                sb,
            ],
        );
        self.sm5.emit_body(
            OP_UDIV,
            false,
            false,
            &[
                Op::dst_r(q, mask),
                Op::dst_r(rem, mask),
                Op::src_r(abs_a, [0, 1, 2, 3]),
                Op::src_r(abs_b, [0, 1, 2, 3]),
            ],
        );
        let raw_r = if is_div {
            self.sm5.emit_body(
                OP_XOR,
                false,
                false,
                &[
                    Op::dst_r(sign_chk, mask),
                    Op::src_r(lt_a, [0, 1, 2, 3]),
                    Op::src_r(lt_b, [0, 1, 2, 3]),
                ],
            );
            q
        } else {
            self.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(sign_chk, mask), Op::src_r(lt_a, [0, 1, 2, 3])],
            );
            rem
        };
        self.sm5.emit_body(
            OP_INEG,
            false,
            false,
            &[Op::dst_r(neg_res, mask), Op::src_r(raw_r, [0, 1, 2, 3])],
        );
        self.sm5.emit_body(
            OP_MOVC,
            false,
            false,
            &[
                Op::dst_r(dst_r, mask),
                Op::src_r(sign_chk, [0, 1, 2, 3]),
                Op::src_r(neg_res, [0, 1, 2, 3]),
                Op::src_r(raw_r, [0, 1, 2, 3]),
            ],
        );
        self.free_regs(&[
            neg_a, neg_b, lt_a, lt_b, abs_a, abs_b, q, rem, neg_res, sign_chk,
        ]);
    }

    fn eval_ternary(
        &mut self,
        cond: &Expr,
        t: &Expr,
        f: &Expr,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        let cv = self.eval_expr(cond)?;
        let vec_cond_lanes = match &cv.ty {
            Ty::Vec(_, n) if *n >= 2 => Some(*n),
            _ => None,
        };
        let cond_target_ty = match vec_cond_lanes {
            Some(n) => Ty::Vec(ScalarTy::Bool, n),
            None => Ty::Scalar(ScalarTy::Bool),
        };
        let cb = self.cast_val(&cv, &cond_target_ty, span)?;
        self.free_val(&cv);

        // Short-circuit via SM5 `if_nz` / `else` / `endif` for scalar conditions whenever
        // either branch has calls, buffer/texture ops, or matrices/structs (handles `out`
        // params & OOB-safe selection). Vector conditions always lower to per-lane `movc`.
        let use_branch =
            vec_cond_lanes.is_none() && (expr_has_call_or_mem(t) || expr_has_call_or_mem(f));
        if use_branch {
            let flip_for_init =
                matches!(t.kind, ExprKind::InitList(_)) && !matches!(f.kind, ExprKind::InitList(_));
            let (first_e, second_e, if_nz) = if flip_for_init {
                (f, t, false)
            } else {
                (t, f, true)
            };
            self.sm5
                .emit_body(OP_IF, false, if_nz, &[Op::src_r(cb.regs[0], [0, 0, 0, 0])]);
            self.free_val(&cb);
            let tv_raw = self.eval_expr(first_e)?;
            let out_ty = if matches!(second_e.kind, ExprKind::InitList(_)) {
                tv_raw.ty.clone()
            } else if let Some(st) = self.infer_expr_ty(second_e) {
                if st == tv_raw.ty {
                    tv_raw.ty.clone()
                } else {
                    self.unify_binary_types(&tv_raw.ty, &st, span)
                        .unwrap_or_else(|_| tv_raw.ty.clone())
                }
            } else {
                tv_raw.ty.clone()
            };
            let tv = if tv_raw.ty == out_ty {
                tv_raw
            } else {
                let c = self.cast_val(&tv_raw, &out_ty, span)?;
                self.free_val(&tv_raw);
                c
            };
            let out_regs = self.alloc_temps_for(&out_ty);
            for (&d, &s) in out_regs.iter().zip(tv.regs.iter()) {
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(d, 0xF), Op::src_r(s, [0, 1, 2, 3])],
                );
            }
            self.free_val(&tv);
            self.sm5.emit_body(OP_ELSE, false, false, &[]);
            let f_cast = self.eval_init(&out_ty, second_e)?;
            for (&d, &s) in out_regs.iter().zip(f_cast.regs.iter()) {
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(d, 0xF), Op::src_r(s, [0, 1, 2, 3])],
                );
            }
            self.free_val(&f_cast);
            self.sm5.emit_body(OP_ENDIF, false, false, &[]);
            return Ok(Val {
                ty: out_ty,
                regs: out_regs,
            });
        }

        let (tv, fv) = if matches!(t.kind, ExprKind::InitList(_))
            && !matches!(f.kind, ExprKind::InitList(_))
        {
            let fv = self.eval_expr(f)?;
            let target_ty = fv.ty.clone();
            let tv = self.eval_init(&target_ty, t)?;
            (tv, fv)
        } else if matches!(f.kind, ExprKind::InitList(_))
            && !matches!(t.kind, ExprKind::InitList(_))
        {
            let tv = self.eval_expr(t)?;
            let target_ty = tv.ty.clone();
            let fv = self.eval_init(&target_ty, f)?;
            (tv, fv)
        } else {
            (self.eval_expr(t)?, self.eval_expr(f)?)
        };
        let mut out_ty = if tv.ty == fv.ty {
            tv.ty.clone()
        } else {
            self.unify_binary_types(&tv.ty, &fv.ty, span)?
        };
        if let Some(n) = vec_cond_lanes {
            out_ty = match out_ty {
                Ty::Scalar(s) => Ty::Vec(s, n),
                Ty::Vec(s, vn) if vn == n => Ty::Vec(s, n),
                other => {
                    return Err(self.err(
                        span,
                        "X3017",
                        format!(
                            "vector ternary condition of width {n} incompatible with branch type {other:?}"
                        ),
                    ));
                }
            };
        }
        let tc = self.cast_val(&tv, &out_ty, span)?;
        let fc = self.cast_val(&fv, &out_ty, span)?;
        self.free_val(&tv);
        self.free_val(&fv);
        let out_regs = self.alloc_temps_for(&out_ty);
        let mask = ty_mask(&out_ty);
        let cond_swz = if vec_cond_lanes.is_some() {
            [0, 1, 2, 3]
        } else {
            [0, 0, 0, 0]
        };
        let is_64 = out_ty.scalar_kind().is_some_and(is_64bit_scalar);
        for (i, &d) in out_regs.iter().enumerate() {
            let (rmask, cswz) = if is_64 {
                let swz = if vec_cond_lanes.is_some() {
                    if i == 0 {
                        [0, 0, 1, 1]
                    } else {
                        [2, 2, 3, 3]
                    }
                } else {
                    [0, 0, 0, 0]
                };
                (f64_reg_mask(&out_ty, i), swz)
            } else {
                (mask, cond_swz)
            };
            self.sm5.emit_body(
                OP_MOVC,
                false,
                false,
                &[
                    Op::dst_r(d, rmask),
                    Op::src_r(cb.regs[0], cswz),
                    Op::src_r(tc.regs[i], [0, 1, 2, 3]),
                    Op::src_r(fc.regs[i], [0, 1, 2, 3]),
                ],
            );
        }
        self.free_val(&cb);
        self.free_val(&tc);
        self.free_val(&fc);
        Ok(Val {
            ty: out_ty,
            regs: out_regs,
        })
    }

    fn eval_ternary_typed(
        &mut self,
        cond: &Expr,
        t: &Expr,
        f: &Expr,
        target_ty: &Ty,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        let cv = self.eval_expr(cond)?;
        let vec_cond_lanes = match &cv.ty {
            Ty::Vec(_, n) if *n >= 2 => Some(*n),
            _ => None,
        };
        let cond_target_ty = match vec_cond_lanes {
            Some(n) => Ty::Vec(ScalarTy::Bool, n),
            None => Ty::Scalar(ScalarTy::Bool),
        };
        let cb = self.cast_val(&cv, &cond_target_ty, span)?;
        self.free_val(&cv);

        let use_branch =
            vec_cond_lanes.is_none() && (expr_has_call_or_mem(t) || expr_has_call_or_mem(f));
        if use_branch {
            self.sm5
                .emit_body(OP_IF, false, true, &[Op::src_r(cb.regs[0], [0, 0, 0, 0])]);
            self.free_val(&cb);
            let out_regs = self.alloc_temps_for(target_ty);
            let tv = self.eval_init(target_ty, t)?;
            for (&d, &s) in out_regs.iter().zip(tv.regs.iter()) {
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(d, 0xF), Op::src_r(s, [0, 1, 2, 3])],
                );
            }
            self.free_val(&tv);
            self.sm5.emit_body(OP_ELSE, false, false, &[]);
            let fv = self.eval_init(target_ty, f)?;
            for (&d, &s) in out_regs.iter().zip(fv.regs.iter()) {
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(d, 0xF), Op::src_r(s, [0, 1, 2, 3])],
                );
            }
            self.free_val(&fv);
            self.sm5.emit_body(OP_ENDIF, false, false, &[]);
            return Ok(Val {
                ty: target_ty.clone(),
                regs: out_regs,
            });
        }

        let tc = self.eval_init(target_ty, t)?;
        let fc = self.eval_init(target_ty, f)?;
        let out_regs = self.alloc_temps_for(target_ty);
        let mask = ty_mask(target_ty);
        let cond_swz = if vec_cond_lanes.is_some() {
            [0, 1, 2, 3]
        } else {
            [0, 0, 0, 0]
        };
        let is_64 = target_ty.scalar_kind().is_some_and(is_64bit_scalar);
        for (i, &d) in out_regs.iter().enumerate() {
            let (rmask, cswz) = if is_64 {
                let swz = if vec_cond_lanes.is_some() {
                    if i == 0 {
                        [0, 0, 1, 1]
                    } else {
                        [2, 2, 3, 3]
                    }
                } else {
                    [0, 0, 0, 0]
                };
                (f64_reg_mask(target_ty, i), swz)
            } else {
                (mask, cond_swz)
            };
            self.sm5.emit_body(
                OP_MOVC,
                false,
                false,
                &[
                    Op::dst_r(d, rmask),
                    Op::src_r(cb.regs[0], cswz),
                    Op::src_r(tc.regs[i], [0, 1, 2, 3]),
                    Op::src_r(fc.regs[i], [0, 1, 2, 3]),
                ],
            );
        }
        self.free_val(&cb);
        self.free_val(&tc);
        self.free_val(&fc);
        Ok(Val {
            ty: target_ty.clone(),
            regs: out_regs,
        })
    }

    pub(crate) fn lvalue_target_ty(&self, lv: &LValue) -> Ty {
        match lv {
            LValue::Regs { ty, .. } => ty.clone(),
            LValue::DynVecElem { elem, .. } => Ty::Scalar(*elem),
            LValue::DynMatRow {
                elem, cols, mask, ..
            } => {
                if let Some(lanes) = mask {
                    if lanes.len() == 1 {
                        Ty::Scalar(*elem)
                    } else {
                        Ty::Vec(*elem, lanes.len() as u8)
                    }
                } else {
                    Ty::Vec(*elem, *cols)
                }
            }
            LValue::DynMatElem { elem, .. } => Ty::Scalar(*elem),
            LValue::StructBuf { ty, mask, .. } => {
                if let Some(lanes) = mask {
                    let s = ty.scalar_kind().unwrap_or(ScalarTy::Float);
                    if lanes.len() == 1 {
                        Ty::Scalar(s)
                    } else {
                        Ty::Vec(s, lanes.len() as u8)
                    }
                } else {
                    ty.clone()
                }
            }
            LValue::UavTyped { elem_ty, mask, .. } => {
                if let Some(lanes) = mask {
                    let s = elem_ty.scalar_kind().unwrap_or(ScalarTy::Float);
                    if lanes.len() == 1 {
                        Ty::Scalar(s)
                    } else {
                        Ty::Vec(s, lanes.len() as u8)
                    }
                } else {
                    elem_ty.clone()
                }
            }
            LValue::DynArray { elem_ty, .. } => elem_ty.clone(),
            LValue::TgsmArray { elem_ty, count, .. } => {
                Ty::Array(Box::new(elem_ty.clone()), *count as usize)
            }
        }
    }

    fn emit_tgsm_zero_loop(
        &mut self,
        slot: u32,
        elem_ty: &Ty,
        count: u32,
        span: Span,
    ) -> Result<(), HlslCompileError> {
        let i_reg = self.alloc_temp();
        let done_reg = self.alloc_temp();
        let zero = self.make_zero_val(elem_ty);
        self.sm5
            .emit_body(OP_MOV, false, false, &[Op::dst_r(i_reg, 0x1), Op::imm1(0)]);
        self.sm5.emit_body(OP_LOOP, false, false, &[]);
        self.sm5.emit_body(
            OP_UGE,
            false,
            false,
            &[
                Op::dst_r(done_reg, 0x1),
                Op::src_r(i_reg, [0, 0, 0, 0]),
                Op::imm1(count),
            ],
        );
        self.sm5
            .emit_body(OP_BREAKC, false, true, &[Op::src_r(done_reg, [0, 0, 0, 0])]);
        self.store_to_structured(true, 0, slot, i_reg, 0, &zero, span)?;
        self.sm5.emit_body(
            OP_IADD,
            false,
            false,
            &[
                Op::dst_r(i_reg, 0x1),
                Op::src_r(i_reg, [0, 0, 0, 0]),
                Op::imm1(1),
            ],
        );
        self.sm5.emit_body(OP_ENDLOOP, false, false, &[]);
        self.free_val(&zero);
        self.free_regs(&[i_reg, done_reg]);
        Ok(())
    }

    fn eval_assign(
        &mut self,
        op: AssignOp,
        lhs: &Expr,
        rhs: &Expr,
        span: Span,
    ) -> Result<Val, HlslCompileError> {
        if op == AssignOp::Set {
            if let ExprKind::Ident(name) = &lhs.kind {
                if let Some(existing) = self.lookup_var(name).cloned() {
                    if existing.ty.is_handle_resource() {
                        if let Some((_, heap, idx_inner, nu)) = peel_typed_descriptor_heap(rhs) {
                            if heap == "SamplerDescriptorHeap"
                                && !matches!(existing.ty, Ty::SamplerState { .. })
                            {
                                return Err(self.err(
                                    span,
                                    "X3000",
                                    "SamplerDescriptorHeap can only be assigned to SamplerState or SamplerComparisonState",
                                ));
                            }
                            let hval =
                                self.eval_bindless_handle(&existing.ty, idx_inner, nu, span)?;
                            self.replace_var(name, hval);
                            return Ok(Val {
                                ty: Ty::Scalar(ScalarTy::Void),
                                regs: Vec::new(),
                            });
                        }
                        if let Some((heap, idx_inner, nu)) = peel_descriptor_heap_index(rhs) {
                            if heap == "SamplerDescriptorHeap"
                                && !matches!(existing.ty, Ty::SamplerState { .. })
                            {
                                return Err(self.err(
                                    span,
                                    "X3000",
                                    "SamplerDescriptorHeap can only be assigned to SamplerState or SamplerComparisonState",
                                ));
                            }
                            let hval =
                                self.eval_bindless_handle(&existing.ty, idx_inner, nu, span)?;
                            self.replace_var(name, hval);
                            return Ok(Val {
                                ty: Ty::Scalar(ScalarTy::Void),
                                regs: Vec::new(),
                            });
                        }
                    }
                }
            }
        }
        let lv = self.resolve_lvalue(lhs)?;
        if op == AssignOp::Set {
            if let LValue::TgsmArray {
                slot,
                ref elem_ty,
                count,
            } = lv
            {
                if is_zero_init_expr(rhs) {
                    self.emit_tgsm_zero_loop(slot, elem_ty, count, span)?;
                    return Ok(Val {
                        ty: Ty::Scalar(ScalarTy::Void),
                        regs: Vec::new(),
                    });
                }
            }
            let target_ty = self.lvalue_target_ty(&lv);
            let rv = if matches!(rhs.kind, ExprKind::InitList(_))
                || matches!(
                    &rhs.kind,
                    ExprKind::Ternary(_, t, f)
                        if matches!(t.kind, ExprKind::InitList(_))
                            || matches!(f.kind, ExprKind::InitList(_))
                ) {
                self.eval_init(&target_ty, rhs)?
            } else {
                self.eval_expr(rhs)?
            };
            self.write_lvalue(lv, &rv, span)?;
            return Ok(rv);
        }
        let bin_op = match op {
            AssignOp::Add => BinaryOp::Add,
            AssignOp::Sub => BinaryOp::Sub,
            AssignOp::Mul => BinaryOp::Mul,
            AssignOp::Div => BinaryOp::Div,
            AssignOp::Rem => BinaryOp::Rem,
            AssignOp::And => BinaryOp::BitAnd,
            AssignOp::Or => BinaryOp::BitOr,
            AssignOp::Xor => BinaryOp::BitXor,
            AssignOp::Shl => BinaryOp::Shl,
            AssignOp::Shr => BinaryOp::Shr,
            AssignOp::Set => unreachable!(),
        };
        let old = self.read_lvalue(&lv, span)?;
        let rv = self.eval_expr(rhs)?;
        let is_shift = matches!(bin_op, BinaryOp::Shl | BinaryOp::Shr);
        let unified = if is_shift {
            old.ty.clone()
        } else {
            self.unify_binary_types(&old.ty, &rv.ty, span)?
        };
        let scalar = unified.scalar_kind().unwrap_or(ScalarTy::Float);
        let is_i64 = matches!(scalar, ScalarTy::Int64 | ScalarTy::Uint64);
        let a = self.cast_val(&old, &unified, span)?;
        let b = if is_shift && is_i64 {
            let sh_ty = match &unified {
                Ty::Vec(_, n) => Ty::Vec(ScalarTy::Uint, *n),
                _ => Ty::Scalar(ScalarTy::Uint),
            };
            self.cast_val(&rv, &sh_ty, span)?
        } else {
            self.cast_val(&rv, &unified, span)?
        };
        self.free_val(&old);
        self.free_val(&rv);
        let mask = ty_mask(&unified);
        let res_regs = self.alloc_temps_for(&unified);
        for (i, &res_reg) in res_regs.iter().enumerate() {
            if is_i64 {
                self.emit_binary_i64(
                    bin_op,
                    scalar == ScalarTy::Int64,
                    res_reg,
                    a.regs[i],
                    b.regs[i],
                    span,
                )?;
                continue;
            }
            if scalar == ScalarTy::Double {
                self.emit_binary_f64(
                    bin_op,
                    f64_reg_mask(&unified, i),
                    res_reg,
                    a.regs[i],
                    b.regs[i],
                    span,
                )?;
                continue;
            }
            let dst = Op::dst_r(res_reg, mask);
            let sa = Op::src_r(a.regs[i], [0, 1, 2, 3]);
            let sb = Op::src_r(b.regs[i], [0, 1, 2, 3]);
            match (bin_op, scalar) {
                (BinaryOp::Add, ScalarTy::Float | ScalarTy::Float16) => {
                    self.sm5.emit_body(OP_ADD, false, false, &[dst, sa, sb])
                }
                (BinaryOp::Add, _) => self.sm5.emit_body(OP_IADD, false, false, &[dst, sa, sb]),
                (BinaryOp::Sub, ScalarTy::Float | ScalarTy::Float16) => {
                    self.sm5
                        .emit_body(OP_ADD, false, false, &[dst, sa, sb.with_neg()]);
                }
                (BinaryOp::Sub, _) => {
                    let nb = self.alloc_temp();
                    self.sm5
                        .emit_body(OP_INEG, false, false, &[Op::dst_r(nb, mask), sb]);
                    self.sm5.emit_body(
                        OP_IADD,
                        false,
                        false,
                        &[dst, sa, Op::src_r(nb, [0, 1, 2, 3])],
                    );
                    self.free_regs(&[nb]);
                }
                (BinaryOp::Mul, ScalarTy::Float | ScalarTy::Float16) => {
                    self.sm5.emit_body(OP_MUL, false, false, &[dst, sa, sb])
                }
                (BinaryOp::Mul, ScalarTy::Int | ScalarTy::Int16) => {
                    self.sm5
                        .emit_body(OP_IMUL, false, false, &[Op::null(), dst, sa, sb]);
                }
                (BinaryOp::Mul, _) => {
                    self.sm5
                        .emit_body(OP_UMUL, false, false, &[Op::null(), dst, sa, sb]);
                }
                (BinaryOp::Div, ScalarTy::Float | ScalarTy::Float16) => {
                    self.sm5.emit_body(OP_DIV, false, false, &[dst, sa, sb])
                }
                (BinaryOp::Div, ScalarTy::Uint | ScalarTy::Uint16) => {
                    self.sm5
                        .emit_body(OP_UDIV, false, false, &[dst, Op::null(), sa, sb]);
                }
                (BinaryOp::Rem, ScalarTy::Uint | ScalarTy::Uint16) => {
                    self.sm5
                        .emit_body(OP_UDIV, false, false, &[Op::null(), dst, sa, sb]);
                }
                (BinaryOp::Rem, ScalarTy::Float | ScalarTy::Float16) => {
                    // Spec: HLSL floating-point `%` / `%=` computes `a - b * trunc(a / b)`.
                    let q = self.alloc_temp();
                    self.sm5
                        .emit_body(OP_DIV, false, false, &[Op::dst_r(q, mask), sa, sb]);
                    self.sm5.emit_body(
                        OP_ROUND_Z,
                        false,
                        false,
                        &[Op::dst_r(q, mask), Op::src_r(q, [0, 1, 2, 3])],
                    );
                    self.sm5.emit_body(
                        OP_MAD,
                        false,
                        false,
                        &[dst, Op::src_r(q, [0, 1, 2, 3]).with_neg(), sb, sa],
                    );
                    self.free_regs(&[q]);
                }
                (BinaryOp::BitAnd, _) => self.sm5.emit_body(OP_AND, false, false, &[dst, sa, sb]),
                (BinaryOp::BitOr, _) => self.sm5.emit_body(OP_OR, false, false, &[dst, sa, sb]),
                (BinaryOp::BitXor, _) => self.sm5.emit_body(OP_XOR, false, false, &[dst, sa, sb]),
                (BinaryOp::Shl, _) => self.sm5.emit_body(OP_ISHL, false, false, &[dst, sa, sb]),
                (BinaryOp::Shr, ScalarTy::Int | ScalarTy::Int16) => {
                    self.sm5.emit_body(OP_ISHR, false, false, &[dst, sa, sb])
                }
                (BinaryOp::Shr, _) => self.sm5.emit_body(OP_USHR, false, false, &[dst, sa, sb]),
                _ => {
                    self.emit_signed_idiv_irem(
                        bin_op == BinaryOp::Div,
                        mask,
                        res_reg,
                        a.regs[i],
                        b.regs[i],
                    );
                }
            }
            if matches!(
                bin_op,
                BinaryOp::Add
                    | BinaryOp::Sub
                    | BinaryOp::Mul
                    | BinaryOp::Div
                    | BinaryOp::Rem
                    | BinaryOp::Shl
                    | BinaryOp::Shr
            ) {
                self.narrow_int16_reg(scalar, res_reg, mask);
            }
        }
        self.free_val(&a);
        self.free_val(&b);
        let new_val = Val {
            ty: unified,
            regs: res_regs,
        };
        self.write_lvalue(lv, &new_val, span)?;
        Ok(new_val)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_compute_sysval_type(
        &mut self,
        ty: &Ty,
        sem: Option<&Semantic>,
        path: &str,
        is_struct_field: bool,
        span: Span,
        declared: &mut BTreeSet<u8>,
        regs_out: &mut Vec<u32>,
    ) -> Result<(), HlslCompileError> {
        match ty {
            Ty::Scalar(ScalarTy::Void) => Ok(()),
            Ty::Struct(sname) => {
                let fields = self
                    .structs
                    .get(sname)
                    .map(|s| s.fields.clone())
                    .ok_or_else(|| self.err(span, "X3000", format!("unknown struct `{sname}`")))?;
                for f in &fields {
                    let fpath = if path.is_empty() {
                        f.name.clone()
                    } else {
                        format!("{path}.{}", f.name)
                    };
                    let f_ty = if let Some(len) = f.array_len {
                        Ty::Array(Box::new(f.ty.clone()), len)
                    } else {
                        f.ty.clone()
                    };
                    self.lower_compute_sysval_type(
                        &f_ty,
                        f.semantic.as_ref(),
                        &fpath,
                        true,
                        f._span,
                        declared,
                        regs_out,
                    )?;
                }
                Ok(())
            }
            Ty::Scalar(_) | Ty::Vec(_, _) => {
                let Some(sem) = sem else {
                    let msg = if is_struct_field {
                        format!("compute struct field `{path}` missing semantic")
                    } else {
                        "compute parameter missing semantic".to_owned()
                    };
                    return Err(self.err(span, "X3502", msg));
                };
                let upper = sem.name.to_ascii_uppercase();
                let (sys_reg, mask) = match upper.as_str() {
                    "SV_DISPATCHTHREADID" => (Reg::ThreadId, 0x7),
                    "SV_GROUPTHREADID" => (Reg::ThreadIdInGroup, 0x7),
                    "SV_GROUPID" => (Reg::ThreadGroupId, 0x7),
                    "SV_GROUPINDEX" => (Reg::ThreadIdInGroupFlattened, 0x1),
                    _ => {
                        let msg = if is_struct_field {
                            format!("unsupported compute semantic `{}` on `{path}`", sem.name)
                        } else {
                            format!("unsupported compute semantic `{}`", sem.name)
                        };
                        return Err(self.err(span, "X3502", msg));
                    }
                };
                if declared.insert(sys_reg as u8) {
                    let mut dcl_op = Op::sys_compute(sys_reg, [0, 1, 2, 3]);
                    if !matches!(sys_reg, Reg::ThreadIdInGroupFlattened) {
                        dcl_op.sel_mode = 0;
                        dcl_op.mask = mask;
                    }
                    self.sm5
                        .emit_decl_words(u32::from(OP_DCL_INPUT), &[dcl_op], &[]);
                }
                let r = self.alloc_temp();
                self.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[
                        Op::dst_r(r, ty_mask(ty)),
                        Op::sys_compute(sys_reg, [0, 1, 2, 3]),
                    ],
                );
                regs_out.push(r);
                Ok(())
            }
            _ => {
                let msg = if is_struct_field {
                    format!("unsupported compute struct field type for `{path}`")
                } else {
                    format!("unsupported compute parameter type for `{path}`")
                };
                Err(self.err(span, "X3502", msg))
            }
        }
    }

    pub fn compile_entry(
        tu: TranslationUnit,
        source_name: &'a str,
        entry_point: &str,
        target: ShaderTarget,
    ) -> Result<Vec<u8>, HlslCompileError> {
        let mut l = Self::build_from_tu(tu, source_name, target)?;
        let entry = l
            .functions
            .get(entry_point)
            .and_then(|ov| ov.last())
            .cloned()
            .ok_or_else(|| {
                HlslCompileError::new(
                    source_name,
                    1,
                    1,
                    "X3501",
                    format!("entrypoint `{entry_point}` not found"),
                )
            })?;
        l.entry_ret_ty = entry.ret_ty.clone();
        l.collect_reachability(&entry);
        // For Hull Shaders, also collect resources/globals reachable from patchconstantfunc.
        let hs_pcf_name = if target.stage_code() == 3 {
            entry
                .attrs
                .iter()
                .find(|a| a.name == "patchconstantfunc")
                .and_then(|a| a.str_args.first())
                .cloned()
        } else {
            None
        };
        if let Some(ref pcf_name) = hs_pcf_name {
            if let Some(pcf) = l.functions.get(pcf_name).and_then(|ov| ov.last()).cloned() {
                l.collect_reachability(&pcf);
            }
        }
        l.assign_sm51_sym_ids_and_mode();
        l.emit_resource_decls();

        let mut isgn_elems: Vec<SigField> = Vec::new();
        let mut osgn_elems: Vec<SigField> = Vec::new();

        match target.stage_code() {
            2 => {
                // Geometry Shader (gs_5_0)
                let mvc_attr = entry
                    .attrs
                    .iter()
                    .find(|a| a.name == "maxvertexcount")
                    .ok_or_else(|| {
                        l.err(
                            entry.span,
                            "X3000",
                            "geometry shader requires [maxvertexcount(N)] attribute",
                        )
                    })?;
                let max_verts = mvc_attr.args.first().copied().unwrap_or(0);
                if !(1..=1024).contains(&max_verts) {
                    return Err(l.err(
                        entry.span,
                        "X3000",
                        "geometry shader maxvertexcount must be in 1..=1024",
                    ));
                }
                let gs_inst = entry
                    .attrs
                    .iter()
                    .find(|a| a.name == "instance")
                    .and_then(|a| a.args.first().copied());
                if let Some(inst) = gs_inst {
                    if !(1..=32).contains(&inst) || max_verts > 1024 / inst {
                        return Err(l.err(
                            entry.span,
                            "X3000",
                            "geometry shader instance count must be in 1..=32 with maxvertexcount <= 1024/instances",
                        ));
                    }
                    l.sm5
                        .emit_decl_words(u32::from(OP_DCL_GS_INSTANCE_COUNT), &[], &[inst as u32]);
                }

                // Find GS input primitive param, stream output param, and optional SV_PrimitiveID/SV_GSInstanceID params.
                let mut gs_prim = GsInputPrim::Triangle;
                let mut in_arr_param: Option<(&ParamDecl, Ty, usize)> = None;
                let mut stream_param: Option<(&ParamDecl, Ty, u32)> = None;
                let mut prim_id_param: Option<&ParamDecl> = None;
                let mut inst_id_param: Option<&ParamDecl> = None;
                let mut view_id_param: Option<&ParamDecl> = None;

                for p in &entry.params {
                    if let Some(pr) = p.gs_prim {
                        gs_prim = pr;
                    }
                    match &p.ty {
                        Ty::PointStream(elem) => {
                            stream_param = Some((p, (**elem).clone(), 1));
                        }
                        Ty::LineStream(elem) => {
                            stream_param = Some((p, (**elem).clone(), 3));
                        }
                        Ty::TriangleStream(elem) => {
                            stream_param = Some((p, (**elem).clone(), 5));
                        }
                        Ty::Array(elem, len) => {
                            in_arr_param = Some((p, (**elem).clone(), *len));
                        }
                        _ => {
                            if let Some(sem) = &p.semantic {
                                let up = sem.name.to_ascii_uppercase();
                                if up == "SV_PRIMITIVEID" {
                                    prim_id_param = Some(p);
                                } else if up == "SV_GSINSTANCEID" {
                                    inst_id_param = Some(p);
                                } else if up == "SV_VIEWID" {
                                    view_id_param = Some(p);
                                }
                            }
                        }
                    }
                }
                let (stream_p, stream_elem_ty, out_topo) = stream_param.ok_or_else(|| {
                    l.err(
                        entry.span,
                        "X3000",
                        "geometry shader requires PointStream<T>, LineStream<T>, or TriangleStream<T> parameter",
                    )
                })?;

                l.sm5.emit_decl_words(
                    u32::from(OP_DCL_INPUT_PRIMITIVE) | ((gs_prim as u32) << 11),
                    &[],
                    &[],
                );
                l.sm5.emit_decl_words(
                    u32::from(OP_DCL_OUTPUT_TOPOLOGY) | (out_topo << 11),
                    &[],
                    &[],
                );
                l.sm5.emit_decl_words(
                    u32::from(OP_DCL_MAX_OUTPUT_VERTEX_COUNT),
                    &[],
                    &[max_verts as u32],
                );

                // Input declarations & copies into local array var
                if let Some((inp, elem_ty, arr_len)) = in_arr_param {
                    let verts = arr_len.min(gs_prim.vertex_count()).max(1);
                    let mut in_reg = 0u32;
                    let mut fields = Vec::new();
                    l.flatten_sig_type(
                        &elem_ty,
                        inp.semantic.as_ref(),
                        inp.interp,
                        inp.is_per_primitive,
                        Vec::new(),
                        false,
                        &mut in_reg,
                        &mut fields,
                        inp.span,
                    )?;
                    for f in &fields {
                        if matches!(f.sysval, 1..=3) {
                            l.sm5.emit_decl_words(
                                u32::from(OP_DCL_INPUT_SIV),
                                &[Op::dcl_v2d(Reg::Input, verts as u32, f.reg, f.mask)],
                                &[f.sysval],
                            );
                        } else {
                            l.sm5.emit_decl_words(
                                u32::from(OP_DCL_INPUT),
                                &[Op::dcl_v2d(Reg::Input, verts as u32, f.reg, f.mask)],
                                &[],
                            );
                        }
                    }
                    let mut all_regs = Vec::with_capacity(arr_len * fields.len().max(1));
                    for vi in 0..arr_len {
                        let v_idx = vi.min(verts - 1) as u32;
                        for f in &fields {
                            let r = l.alloc_temp();
                            l.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[
                                    Op::dst_r(r, f.mask),
                                    Op::src_v2d(Reg::Input, v_idx, f.reg, [0, 1, 2, 3]),
                                ],
                            );
                            all_regs.push(r);
                        }
                    }
                    l.insert_var(
                        inp.name.clone(),
                        Val {
                            ty: inp.ty.clone(),
                            regs: all_regs,
                        },
                    );
                    isgn_elems.extend(fields);
                }
                if let Some(pid_p) = prim_id_param {
                    l.sm5.emit_decl_words(
                        u32::from(OP_DCL_INPUT),
                        &[Op::scalar_sys(Reg::InputPrimitiveId)],
                        &[],
                    );
                    let r = l.alloc_temp();
                    l.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(r, 0x1), Op::scalar_sys(Reg::InputPrimitiveId)],
                    );
                    l.insert_var(
                        pid_p.name.clone(),
                        Val {
                            ty: pid_p.ty.clone(),
                            regs: vec![r],
                        },
                    );
                }
                if let Some(iid_p) = inst_id_param {
                    l.sm5.emit_decl_words(
                        u32::from(OP_DCL_INPUT),
                        &[Op::scalar_sys(Reg::GsInstanceId)],
                        &[],
                    );
                    let r = l.alloc_temp();
                    l.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(r, 0x1), Op::scalar_sys(Reg::GsInstanceId)],
                    );
                    l.insert_var(
                        iid_p.name.clone(),
                        Val {
                            ty: iid_p.ty.clone(),
                            regs: vec![r],
                        },
                    );
                }
                if let Some(vid_p) = view_id_param {
                    let vid_reg = isgn_elems.iter().map(|f| f.reg + 1).max().unwrap_or(0);
                    l.sm5.emit_decl_words(
                        u32::from(OP_DCL_INPUT_SGV),
                        &[Op::dcl_v(vid_reg, 0x1)],
                        &[27],
                    );
                    let r = l.alloc_temp();
                    l.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(r, 0x1), Op::src_v(vid_reg, [0, 0, 0, 0])],
                    );
                    l.insert_var(
                        vid_p.name.clone(),
                        Val {
                            ty: vid_p.ty.clone(),
                            regs: vec![r],
                        },
                    );
                }

                // Output declarations from stream element type and any non-stream out/inout params
                let mut out_reg = 0u32;
                l.flatten_sig_type(
                    &stream_elem_ty,
                    None,
                    InterpMode::Linear,
                    false,
                    Vec::new(),
                    false,
                    &mut out_reg,
                    &mut osgn_elems,
                    stream_p.span,
                )?;
                let mut gs_extra_out_fields: Vec<SigField> = Vec::new();
                for p in &entry.params {
                    if matches!(
                        p.ty,
                        Ty::PointStream(_)
                            | Ty::LineStream(_)
                            | Ty::TriangleStream(_)
                            | Ty::Array(_, _)
                    ) {
                        continue;
                    }
                    if matches!(p.dir, ParamDir::Out | ParamDir::InOut) {
                        let mut fields = Vec::new();
                        l.flatten_sig_type(
                            &p.ty,
                            p.semantic.as_ref(),
                            p.interp,
                            p.is_per_primitive,
                            Vec::new(),
                            false,
                            &mut out_reg,
                            &mut fields,
                            p.span,
                        )?;
                        if p.dir == ParamDir::Out {
                            let zv = l.make_zero_val(&p.ty);
                            l.insert_var(p.name.clone(), zv);
                        }
                        gs_extra_out_fields.extend(fields.clone());
                        osgn_elems.extend(fields.clone());
                        l.entry_out_params.push(EntryOutParam {
                            name: p.name.clone(),
                            ty: p.ty.clone(),
                            fields,
                        });
                    }
                }
                for f in &osgn_elems {
                    if matches!(f.sysval, 65..=69) {
                        l.sm5.emit_decl_words(
                            u32::from(OP_DCL_OUTPUT),
                            &[ps_output_dst_op(f.sysval, f.reg, f.mask)],
                            &[],
                        );
                    } else if matches!(f.sysval, 1..=5 | 7) {
                        l.sm5.emit_decl_words(
                            u32::from(OP_DCL_OUTPUT_SIV),
                            &[Op::dst_o(f.reg, f.mask)],
                            &[f.sysval],
                        );
                    } else {
                        l.sm5.emit_decl_words(
                            u32::from(OP_DCL_OUTPUT),
                            &[Op::dst_o(f.reg, f.mask)],
                            &[],
                        );
                    }
                }
                l.entry_outputs =
                    osgn_elems[..osgn_elems.len() - gs_extra_out_fields.len()].to_vec();
                l.gs_stream_var = Some((stream_p.name.clone(), stream_elem_ty));
            }
            3 => {
                // Hull Shader (hs_5_0)
                let domain_str = entry
                    .attrs
                    .iter()
                    .find(|a| a.name == "domain")
                    .and_then(|a| a.str_args.first())
                    .map(String::as_str)
                    .unwrap_or("tri");
                let part_str = entry
                    .attrs
                    .iter()
                    .find(|a| a.name == "partitioning")
                    .and_then(|a| a.str_args.first())
                    .map(String::as_str)
                    .unwrap_or("integer");
                let topo_str = entry
                    .attrs
                    .iter()
                    .find(|a| a.name == "outputtopology")
                    .and_then(|a| a.str_args.first())
                    .map(String::as_str)
                    .unwrap_or("triangle_cw");
                let domain = tess_domain_from_str(domain_str).ok_or_else(|| {
                    l.err(
                        entry.span,
                        "X3000",
                        format!("unsupported hull shader domain `{domain_str}`"),
                    )
                })?;
                let part = tess_partitioning_from_str(part_str).ok_or_else(|| {
                    l.err(
                        entry.span,
                        "X3000",
                        format!("unsupported hull shader partitioning `{part_str}`"),
                    )
                })?;
                let out_prim = tess_output_prim_from_str(topo_str).ok_or_else(|| {
                    l.err(
                        entry.span,
                        "X3000",
                        format!("unsupported hull shader outputtopology `{topo_str}`"),
                    )
                })?;
                let out_cp = entry
                    .attrs
                    .iter()
                    .find(|a| a.name == "outputcontrolpoints")
                    .and_then(|a| a.args.first().copied())
                    .unwrap_or(3)
                    .clamp(1, 32) as u32;
                let max_tess = entry
                    .attrs
                    .iter()
                    .find(|a| a.name == "maxtessfactor")
                    .and_then(|a| {
                        a.float_args
                            .first()
                            .copied()
                            .or_else(|| a.args.first().map(|&v| v as f32))
                    })
                    .unwrap_or(64.0)
                    .clamp(1.0, 64.0);
                let pcf_name = hs_pcf_name.ok_or_else(|| {
                    l.err(
                        entry.span,
                        "X3000",
                        "hull shader requires [patchconstantfunc(\"...\")] attribute",
                    )
                })?;
                let pcf = l
                    .functions
                    .get(&pcf_name)
                    .and_then(|ov| ov.last())
                    .cloned()
                    .ok_or_else(|| {
                        l.err(
                            entry.span,
                            "X3501",
                            format!("patchconstantfunc `{pcf_name}` not found"),
                        )
                    })?;

                let mut in_cp = out_cp;
                let mut cp_in_patch: Option<(&ParamDecl, Ty, usize)> = None;
                let mut cp_id_param: Option<&ParamDecl> = None;
                let mut cp_prim_param: Option<&ParamDecl> = None;
                let mut cp_view_param: Option<&ParamDecl> = None;
                for p in &entry.params {
                    if let Ty::InputPatch(elem, n) = &p.ty {
                        in_cp = (*n as u32).clamp(1, 32);
                        cp_in_patch = Some((p, (**elem).clone(), *n));
                    } else if let Some(sem) = &p.semantic {
                        let up = sem.name.to_ascii_uppercase();
                        if up == "SV_OUTPUTCONTROLPOINTID" {
                            cp_id_param = Some(p);
                        } else if up == "SV_PRIMITIVEID" {
                            cp_prim_param = Some(p);
                        } else if up == "SV_VIEWID" {
                            cp_view_param = Some(p);
                        }
                    }
                }

                // Emit hs_decls section (stored in decls buffer)
                l.sm5.emit_decl_words(u32::from(OP_HS_DECLS), &[], &[]);
                l.sm5.emit_decl_words(
                    u32::from(OP_DCL_INPUT_CONTROL_POINT_COUNT) | (in_cp << 11),
                    &[],
                    &[],
                );
                l.sm5.emit_decl_words(
                    u32::from(OP_DCL_OUTPUT_CONTROL_POINT_COUNT) | (out_cp << 11),
                    &[],
                    &[],
                );
                l.sm5
                    .emit_decl_words(u32::from(OP_DCL_TESS_DOMAIN) | (domain << 11), &[], &[]);
                l.sm5
                    .emit_decl_words(u32::from(OP_DCL_TESS_PARTITIONING) | (part << 11), &[], &[]);
                l.sm5.emit_decl_words(
                    u32::from(OP_DCL_TESS_OUTPUT_PRIMITIVE) | (out_prim << 11),
                    &[],
                    &[],
                );
                l.sm5.emit_decl_words(
                    u32::from(OP_DCL_HS_MAX_TESSFACTOR),
                    &[],
                    &[max_tess.to_bits()],
                );

                // Control point phase
                l.sm5
                    .emit_body(OP_HS_CONTROL_POINT_PHASE, false, false, &[]);
                let mut cp_in_fields = Vec::new();
                if let Some((inp, elem_ty, n)) = cp_in_patch {
                    let mut in_reg = 0u32;
                    l.flatten_sig_type(
                        &elem_ty,
                        inp.semantic.as_ref(),
                        inp.interp,
                        inp.is_per_primitive,
                        Vec::new(),
                        false,
                        &mut in_reg,
                        &mut cp_in_fields,
                        inp.span,
                    )?;
                    for f in &cp_in_fields {
                        if f.sysval == 1 {
                            l.sm5.emit_body_ext(
                                OP_DCL_INPUT_SIV,
                                0,
                                false,
                                false,
                                None,
                                &[Op::dcl_v2d(Reg::InputControlPoint, in_cp, f.reg, f.mask)],
                            );
                            l.sm5.body.push(1);
                            let last = l.sm5.body.len() - 5;
                            let len_old = (l.sm5.body[last] >> 24) & 0x7F;
                            l.sm5.body[last] =
                                (l.sm5.body[last] & 0x80FF_FFFF) | ((len_old + 1) << 24);
                        } else {
                            l.sm5.emit_body(
                                OP_DCL_INPUT,
                                false,
                                false,
                                &[Op::dcl_v2d(Reg::InputControlPoint, in_cp, f.reg, f.mask)],
                            );
                        }
                    }
                    let mut all_regs = Vec::with_capacity(n * cp_in_fields.len().max(1));
                    for ci in 0..n {
                        for f in &cp_in_fields {
                            let r = l.alloc_temp();
                            l.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[
                                    Op::dst_r(r, f.mask),
                                    Op::src_v2d(
                                        Reg::InputControlPoint,
                                        ci as u32,
                                        f.reg,
                                        [0, 1, 2, 3],
                                    ),
                                ],
                            );
                            all_regs.push(r);
                        }
                    }
                    l.insert_var(
                        inp.name.clone(),
                        Val {
                            ty: Ty::Array(Box::new(elem_ty), n),
                            regs: all_regs,
                        },
                    );
                    isgn_elems.extend(cp_in_fields.clone());
                }
                if let Some(cpid_p) = cp_id_param {
                    l.sm5.emit_body(
                        OP_DCL_INPUT,
                        false,
                        false,
                        &[Op::scalar_sys(Reg::OutputControlPointId)],
                    );
                    let r = l.alloc_temp();
                    l.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(r, 0x1), Op::scalar_sys(Reg::OutputControlPointId)],
                    );
                    l.insert_var(
                        cpid_p.name.clone(),
                        Val {
                            ty: cpid_p.ty.clone(),
                            regs: vec![r],
                        },
                    );
                }
                if let Some(pid_p) = cp_prim_param {
                    l.sm5.emit_body(
                        OP_DCL_INPUT,
                        false,
                        false,
                        &[Op::scalar_sys(Reg::InputPrimitiveId)],
                    );
                    let r = l.alloc_temp();
                    l.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(r, 0x1), Op::scalar_sys(Reg::InputPrimitiveId)],
                    );
                    l.insert_var(
                        pid_p.name.clone(),
                        Val {
                            ty: pid_p.ty.clone(),
                            regs: vec![r],
                        },
                    );
                }
                let mut hs_view_id_reg: Option<u32> = None;
                if let Some(vid_p) = cp_view_param {
                    let vid_reg = isgn_elems.iter().map(|f| f.reg + 1).max().unwrap_or(0);
                    hs_view_id_reg = Some(vid_reg);
                    let start = l.sm5.body.len();
                    l.sm5
                        .emit_body(OP_DCL_INPUT_SGV, false, false, &[Op::dcl_v(vid_reg, 0x1)]);
                    l.sm5.body.push(27);
                    let new_len = (l.sm5.body.len() - start) as u32;
                    l.sm5.body[start] = (l.sm5.body[start] & 0x80FF_FFFF) | (new_len << 24);
                    let r = l.alloc_temp();
                    l.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(r, 0x1), Op::src_v(vid_reg, [0, 0, 0, 0])],
                    );
                    l.insert_var(
                        vid_p.name.clone(),
                        Val {
                            ty: vid_p.ty.clone(),
                            regs: vec![r],
                        },
                    );
                }

                let mut out_reg = 0u32;
                let mut ret_osgn = Vec::new();
                l.flatten_sig_type(
                    &entry.ret_ty,
                    entry.ret_semantic.as_ref(),
                    InterpMode::Linear,
                    false,
                    Vec::new(),
                    false,
                    &mut out_reg,
                    &mut ret_osgn,
                    entry.span,
                )?;
                osgn_elems.extend(ret_osgn.clone());
                for p in &entry.params {
                    if matches!(p.ty, Ty::InputPatch(_, _) | Ty::OutputPatch(_, _)) {
                        continue;
                    }
                    if matches!(p.dir, ParamDir::Out | ParamDir::InOut) {
                        let mut fields = Vec::new();
                        l.flatten_sig_type(
                            &p.ty,
                            p.semantic.as_ref(),
                            p.interp,
                            p.is_per_primitive,
                            Vec::new(),
                            false,
                            &mut out_reg,
                            &mut fields,
                            p.span,
                        )?;
                        if p.dir == ParamDir::Out {
                            let zv = l.make_zero_val(&p.ty);
                            l.insert_var(p.name.clone(), zv);
                        }
                        osgn_elems.extend(fields.clone());
                        l.entry_out_params.push(EntryOutParam {
                            name: p.name.clone(),
                            ty: p.ty.clone(),
                            fields,
                        });
                    }
                }
                for f in &osgn_elems {
                    if matches!(f.sysval, 1..=5 | 7) {
                        l.sm5.emit_body(
                            OP_DCL_OUTPUT_SIV,
                            false,
                            false,
                            &[Op::dst_o(f.reg, f.mask)],
                        );
                        l.sm5.body.push(f.sysval);
                        let last = l.sm5.body.len() - 4;
                        let len_old = (l.sm5.body[last] >> 24) & 0x7F;
                        l.sm5.body[last] = (l.sm5.body[last] & 0x80FF_FFFF) | ((len_old + 1) << 24);
                    } else {
                        l.sm5
                            .emit_body(OP_DCL_OUTPUT, false, false, &[Op::dst_o(f.reg, f.mask)]);
                    }
                }
                l.entry_outputs = ret_osgn;
                l.lower_stmt_list(&entry.body)?;
                let ret_tok = u32::from(OP_RET) | (1 << 24);
                if l.sm5.body.last().copied() != Some(ret_tok) {
                    l.emit_entry_out_param_writes(entry.span)?;
                    l.sm5.emit_body(OP_RET, false, false, &[]);
                }
                l.entry_out_params.clear();

                // Fork phase: patch constant function
                l.sm5.emit_body(OP_HS_FORK_PHASE, false, false, &[]);
                l.push_scope();
                let mut pc_fields = Vec::new();
                let mut pc_reg = 0u32;
                l.flatten_sig_type(
                    &pcf.ret_ty,
                    pcf.ret_semantic.as_ref(),
                    InterpMode::Linear,
                    false,
                    Vec::new(),
                    false,
                    &mut pc_reg,
                    &mut pc_fields,
                    pcf.span,
                )?;
                let mut pcf_ret_fields = pc_fields.clone();
                let mut pcf_out_params: Vec<EntryOutParam> = Vec::new();
                for p in &pcf.params {
                    if matches!(p.ty, Ty::InputPatch(_, _) | Ty::OutputPatch(_, _)) {
                        continue;
                    }
                    if matches!(p.dir, ParamDir::Out | ParamDir::InOut) {
                        let mut fields = Vec::new();
                        l.flatten_sig_type(
                            &p.ty,
                            p.semantic.as_ref(),
                            p.interp,
                            p.is_per_primitive,
                            Vec::new(),
                            false,
                            &mut pc_reg,
                            &mut fields,
                            p.span,
                        )?;
                        if p.dir == ParamDir::Out {
                            let zv = l.make_zero_val(&p.ty);
                            l.insert_var(p.name.clone(), zv);
                        }
                        pc_fields.extend(fields.clone());
                        pcf_out_params.push(EntryOutParam {
                            name: p.name.clone(),
                            ty: p.ty.clone(),
                            fields,
                        });
                    }
                }
                let mut outer_idx = 0usize;
                let mut inner_idx = 0usize;
                for f in &mut pc_fields {
                    let up = f.semantic.name.to_ascii_uppercase();
                    if up == "SV_TESSFACTOR" {
                        if let Some(siv) = tess_factor_siv_code(domain, false, outer_idx) {
                            f.sysval = siv;
                            outer_idx += 1;
                            l.sm5.emit_body(
                                OP_DCL_OUTPUT_SIV,
                                false,
                                false,
                                &[Op::dst_o(f.reg, f.mask)],
                            );
                            l.sm5.body.push(siv);
                            let last = l.sm5.body.len() - 4;
                            let len_old = (l.sm5.body[last] >> 24) & 0x7F;
                            l.sm5.body[last] =
                                (l.sm5.body[last] & 0x80FF_FFFF) | ((len_old + 1) << 24);
                            continue;
                        }
                    } else if up == "SV_INSIDETESSFACTOR" {
                        if let Some(siv) = tess_factor_siv_code(domain, true, inner_idx) {
                            f.sysval = siv;
                            inner_idx += 1;
                            l.sm5.emit_body(
                                OP_DCL_OUTPUT_SIV,
                                false,
                                false,
                                &[Op::dst_o(f.reg, f.mask)],
                            );
                            l.sm5.body.push(siv);
                            let last = l.sm5.body.len() - 4;
                            let len_old = (l.sm5.body[last] >> 24) & 0x7F;
                            l.sm5.body[last] =
                                (l.sm5.body[last] & 0x80FF_FFFF) | ((len_old + 1) << 24);
                            continue;
                        }
                    }
                    l.sm5
                        .emit_body(OP_DCL_OUTPUT, false, false, &[Op::dst_o(f.reg, f.mask)]);
                }
                // Update ret/out_param field sysvals after tess factor SIV assignment.
                let ret_cnt = pcf_ret_fields.len();
                pcf_ret_fields = pc_fields[..ret_cnt].to_vec();
                let mut cursor = ret_cnt;
                for op in &mut pcf_out_params {
                    let n = op.fields.len();
                    op.fields = pc_fields[cursor..cursor + n].to_vec();
                    cursor += n;
                }

                for p in &pcf.params {
                    match &p.ty {
                        Ty::InputPatch(elem, n) => {
                            let mut all_regs = Vec::with_capacity(n * cp_in_fields.len().max(1));
                            for ci in 0..*n {
                                for f in &cp_in_fields {
                                    let r = l.alloc_temp();
                                    l.sm5.emit_body(
                                        OP_MOV,
                                        false,
                                        false,
                                        &[
                                            Op::dst_r(r, f.mask),
                                            Op::src_v2d(
                                                Reg::InputControlPoint,
                                                ci as u32,
                                                f.reg,
                                                [0, 1, 2, 3],
                                            ),
                                        ],
                                    );
                                    all_regs.push(r);
                                }
                            }
                            l.insert_var(
                                p.name.clone(),
                                Val {
                                    ty: Ty::Array(Box::new((**elem).clone()), *n),
                                    regs: all_regs,
                                },
                            );
                        }
                        Ty::OutputPatch(elem, n) => {
                            let mut all_regs = Vec::with_capacity(n * osgn_elems.len().max(1));
                            for ci in 0..*n {
                                for f in &osgn_elems {
                                    let r = l.alloc_temp();
                                    l.sm5.emit_body(
                                        OP_MOV,
                                        false,
                                        false,
                                        &[
                                            Op::dst_r(r, f.mask),
                                            Op::src_v2d(
                                                Reg::OutputControlPoint,
                                                ci as u32,
                                                f.reg,
                                                [0, 1, 2, 3],
                                            ),
                                        ],
                                    );
                                    all_regs.push(r);
                                }
                            }
                            l.insert_var(
                                p.name.clone(),
                                Val {
                                    ty: Ty::Array(Box::new((**elem).clone()), *n),
                                    regs: all_regs,
                                },
                            );
                        }
                        _ => {
                            if let Some(sem) = &p.semantic {
                                if sem.name.eq_ignore_ascii_case("SV_PRIMITIVEID") {
                                    l.sm5.emit_body(
                                        OP_DCL_INPUT,
                                        false,
                                        false,
                                        &[Op::scalar_sys(Reg::InputPrimitiveId)],
                                    );
                                    let r = l.alloc_temp();
                                    l.sm5.emit_body(
                                        OP_MOV,
                                        false,
                                        false,
                                        &[Op::dst_r(r, 0x1), Op::scalar_sys(Reg::InputPrimitiveId)],
                                    );
                                    l.insert_var(
                                        p.name.clone(),
                                        Val {
                                            ty: p.ty.clone(),
                                            regs: vec![r],
                                        },
                                    );
                                } else if sem.name.eq_ignore_ascii_case("SV_VIEWID") {
                                    let vid_reg = hs_view_id_reg.unwrap_or_else(|| {
                                        let vr =
                                            isgn_elems.iter().map(|f| f.reg + 1).max().unwrap_or(0);
                                        hs_view_id_reg = Some(vr);
                                        let start = l.sm5.body.len();
                                        l.sm5.emit_body(
                                            OP_DCL_INPUT_SGV,
                                            false,
                                            false,
                                            &[Op::dcl_v(vr, 0x1)],
                                        );
                                        l.sm5.body.push(27);
                                        let new_len = (l.sm5.body.len() - start) as u32;
                                        l.sm5.body[start] =
                                            (l.sm5.body[start] & 0x80FF_FFFF) | (new_len << 24);
                                        vr
                                    });
                                    let r = l.alloc_temp();
                                    l.sm5.emit_body(
                                        OP_MOV,
                                        false,
                                        false,
                                        &[Op::dst_r(r, 0x1), Op::src_v(vid_reg, [0, 0, 0, 0])],
                                    );
                                    l.insert_var(
                                        p.name.clone(),
                                        Val {
                                            ty: p.ty.clone(),
                                            regs: vec![r],
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
                l.entry_ret_ty = pcf.ret_ty.clone();
                l.entry_outputs = pcf_ret_fields;
                l.entry_out_params = pcf_out_params;
                l.lower_stmt_list(&pcf.body)?;
                if l.sm5.body.last().copied() != Some(ret_tok) {
                    l.emit_entry_out_param_writes(pcf.span)?;
                    l.sm5.emit_body(OP_RET, false, false, &[]);
                }
                l.entry_out_params.clear();
                l.pop_scope();

                // Skip trailing entry-body lowering below by finishing container directly.
                let is_sm51 = l.sm5.is_sm51;
                let num_temps = l.next_temp;
                let (rdef, isgn, osgn) =
                    l.build_rdef_and_sigs(is_sm51, 3, &isgn_elems, &osgn_elems);
                let shex = l.sm5.finish_shex(3, num_temps);
                return Ok(build_dxbc_container(&[
                    (b"RDEF", &rdef),
                    (b"ISGN", &isgn),
                    (b"OSGN", &osgn),
                    (b"SHEX", &shex),
                ]));
            }
            4 => {
                // Domain Shader (ds_5_0)
                let domain_str = entry
                    .attrs
                    .iter()
                    .find(|a| a.name == "domain")
                    .and_then(|a| a.str_args.first())
                    .map(String::as_str)
                    .unwrap_or("tri");
                let domain = tess_domain_from_str(domain_str).ok_or_else(|| {
                    l.err(
                        entry.span,
                        "X3000",
                        format!("unsupported domain shader domain `{domain_str}`"),
                    )
                })?;
                l.sm5
                    .emit_decl_words(u32::from(OP_DCL_TESS_DOMAIN) | (domain << 11), &[], &[]);

                let mut pc_reg = 0u32;
                let mut cp_reg = 0u32;
                let mut out_reg = 0u32;
                let mut ds_out_params: Vec<EntryOutParam> = Vec::new();
                for p in &entry.params {
                    if p.dir == ParamDir::Out && !matches!(p.ty, Ty::OutputPatch(_, _)) {
                        let mut fields = Vec::new();
                        l.flatten_sig_type(
                            &p.ty,
                            p.semantic.as_ref(),
                            p.interp,
                            p.is_per_primitive,
                            Vec::new(),
                            false,
                            &mut out_reg,
                            &mut fields,
                            p.span,
                        )?;
                        let zv = l.make_zero_val(&p.ty);
                        l.insert_var(p.name.clone(), zv);
                        ds_out_params.push(EntryOutParam {
                            name: p.name.clone(),
                            ty: p.ty.clone(),
                            fields,
                        });
                        continue;
                    }
                    if let Ty::OutputPatch(elem, n) = &p.ty {
                        let in_cp = (*n as u32).clamp(1, 32);
                        l.sm5.emit_decl_words(
                            u32::from(OP_DCL_INPUT_CONTROL_POINT_COUNT) | (in_cp << 11),
                            &[],
                            &[],
                        );
                        let mut fields = Vec::new();
                        l.flatten_sig_type(
                            elem,
                            p.semantic.as_ref(),
                            p.interp,
                            p.is_per_primitive,
                            Vec::new(),
                            false,
                            &mut cp_reg,
                            &mut fields,
                            p.span,
                        )?;
                        for f in &fields {
                            if f.sysval == 1 {
                                l.sm5.emit_decl_words(
                                    u32::from(OP_DCL_INPUT_SIV),
                                    &[Op::dcl_v2d(Reg::InputControlPoint, in_cp, f.reg, f.mask)],
                                    &[1],
                                );
                            } else {
                                l.sm5.emit_decl_words(
                                    u32::from(OP_DCL_INPUT),
                                    &[Op::dcl_v2d(Reg::InputControlPoint, in_cp, f.reg, f.mask)],
                                    &[],
                                );
                            }
                        }
                        let mut all_regs = Vec::with_capacity(n * fields.len().max(1));
                        for ci in 0..*n {
                            for f in &fields {
                                let r = l.alloc_temp();
                                l.sm5.emit_body(
                                    OP_MOV,
                                    false,
                                    false,
                                    &[
                                        Op::dst_r(r, f.mask),
                                        Op::src_v2d(
                                            Reg::InputControlPoint,
                                            ci as u32,
                                            f.reg,
                                            [0, 1, 2, 3],
                                        ),
                                    ],
                                );
                                all_regs.push(r);
                            }
                        }
                        l.insert_var(
                            p.name.clone(),
                            Val {
                                ty: Ty::Array(Box::new((**elem).clone()), *n),
                                regs: all_regs,
                            },
                        );
                        isgn_elems.extend(fields);
                    } else if let Some(sem) = &p.semantic {
                        let up = sem.name.to_ascii_uppercase();
                        if up == "SV_DOMAINLOCATION" {
                            let mask = ty_mask(&p.ty);
                            l.sm5.emit_decl_words(
                                u32::from(OP_DCL_INPUT),
                                &[Op::dcl_domain_point(mask)],
                                &[],
                            );
                            let r = l.alloc_temp();
                            l.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[Op::dst_r(r, mask), Op::src_domain_point([0, 1, 2, 3])],
                            );
                            l.insert_var(
                                p.name.clone(),
                                Val {
                                    ty: p.ty.clone(),
                                    regs: vec![r],
                                },
                            );
                        } else if up == "SV_PRIMITIVEID" {
                            l.sm5.emit_decl_words(
                                u32::from(OP_DCL_INPUT),
                                &[Op::scalar_sys(Reg::InputPrimitiveId)],
                                &[],
                            );
                            let r = l.alloc_temp();
                            l.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[Op::dst_r(r, 0x1), Op::scalar_sys(Reg::InputPrimitiveId)],
                            );
                            l.insert_var(
                                p.name.clone(),
                                Val {
                                    ty: p.ty.clone(),
                                    regs: vec![r],
                                },
                            );
                        } else if up == "SV_VIEWID" {
                            let vid_reg = isgn_elems
                                .iter()
                                .map(|f| f.reg + 1)
                                .max()
                                .unwrap_or(0)
                                .max(cp_reg);
                            l.sm5.emit_decl_words(
                                u32::from(OP_DCL_INPUT_SGV),
                                &[Op::dcl_v(vid_reg, 0x1)],
                                &[27],
                            );
                            let r = l.alloc_temp();
                            l.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[Op::dst_r(r, 0x1), Op::src_v(vid_reg, [0, 0, 0, 0])],
                            );
                            l.insert_var(
                                p.name.clone(),
                                Val {
                                    ty: p.ty.clone(),
                                    regs: vec![r],
                                },
                            );
                        }
                    } else if matches!(p.ty, Ty::Struct(_)) {
                        // Patch constant struct parameter
                        let mut fields = Vec::new();
                        l.flatten_sig_type(
                            &p.ty,
                            None,
                            p.interp,
                            p.is_per_primitive,
                            Vec::new(),
                            false,
                            &mut pc_reg,
                            &mut fields,
                            p.span,
                        )?;
                        let mut outer_idx = 0usize;
                        let mut inner_idx = 0usize;
                        let mut regs = Vec::with_capacity(fields.len());
                        for f in &mut fields {
                            let up = f.semantic.name.to_ascii_uppercase();
                            let siv = if up == "SV_TESSFACTOR" {
                                let s = tess_factor_siv_code(domain, false, outer_idx);
                                outer_idx += 1;
                                s
                            } else if up == "SV_INSIDETESSFACTOR" {
                                let s = tess_factor_siv_code(domain, true, inner_idx);
                                inner_idx += 1;
                                s
                            } else {
                                None
                            };
                            if let Some(sv) = siv {
                                f.sysval = sv;
                                l.sm5.emit_decl_words(
                                    u32::from(OP_DCL_INPUT_SIV),
                                    &[Op::dcl_vpc(f.reg, f.mask)],
                                    &[sv],
                                );
                            } else {
                                l.sm5.emit_decl_words(
                                    u32::from(OP_DCL_INPUT),
                                    &[Op::dcl_vpc(f.reg, f.mask)],
                                    &[],
                                );
                            }
                            let r = l.alloc_temp();
                            l.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[Op::dst_r(r, f.mask), Op::src_vpc(f.reg, [0, 1, 2, 3])],
                            );
                            regs.push(r);
                        }
                        l.insert_var(
                            p.name.clone(),
                            Val {
                                ty: p.ty.clone(),
                                regs,
                            },
                        );
                    }
                    if p.dir == ParamDir::InOut && !matches!(p.ty, Ty::OutputPatch(_, _)) {
                        let mut fields = Vec::new();
                        l.flatten_sig_type(
                            &p.ty,
                            p.semantic.as_ref(),
                            p.interp,
                            p.is_per_primitive,
                            Vec::new(),
                            false,
                            &mut out_reg,
                            &mut fields,
                            p.span,
                        )?;
                        ds_out_params.push(EntryOutParam {
                            name: p.name.clone(),
                            ty: p.ty.clone(),
                            fields,
                        });
                    }
                }

                let mut ret_osgn = Vec::new();
                l.flatten_sig_type(
                    &entry.ret_ty,
                    entry.ret_semantic.as_ref(),
                    InterpMode::Linear,
                    false,
                    Vec::new(),
                    false,
                    &mut out_reg,
                    &mut ret_osgn,
                    entry.span,
                )?;
                osgn_elems.extend(ret_osgn.clone());
                for op in &ds_out_params {
                    osgn_elems.extend(op.fields.clone());
                }
                for f in &osgn_elems {
                    if matches!(f.sysval, 1..=5 | 7) {
                        l.sm5.emit_decl_words(
                            u32::from(OP_DCL_OUTPUT_SIV),
                            &[Op::dst_o(f.reg, f.mask)],
                            &[f.sysval],
                        );
                    } else {
                        l.sm5.emit_decl_words(
                            u32::from(OP_DCL_OUTPUT),
                            &[Op::dst_o(f.reg, f.mask)],
                            &[],
                        );
                    }
                }
                l.entry_outputs = ret_osgn;
                l.entry_out_params = ds_out_params;
            }
            5 => {
                // Compute
                let mut wg = [1u32, 1, 1];
                if let Some(attr) = entry.attrs.iter().find(|a| a.name == "numthreads") {
                    wg[0] = attr.args.first().copied().unwrap_or(1).max(1) as u32;
                    wg[1] = attr.args.get(1).copied().unwrap_or(1).max(1) as u32;
                    wg[2] = attr.args.get(2).copied().unwrap_or(1).max(1) as u32;
                }
                l.sm5
                    .emit_decl_words(u32::from(OP_DCL_THREAD_GROUP), &[], &[wg[0], wg[1], wg[2]]);
                let mut declared_sys_regs = BTreeSet::new();
                for p in &entry.params {
                    let mut regs = Vec::new();
                    l.lower_compute_sysval_type(
                        &p.ty,
                        p.semantic.as_ref(),
                        &p.name,
                        false,
                        p.span,
                        &mut declared_sys_regs,
                        &mut regs,
                    )?;
                    l.insert_var(
                        p.name.clone(),
                        Val {
                            ty: p.ty.clone(),
                            regs,
                        },
                    );
                }
            }
            prog_stage => {
                let is_vs = prog_stage == 1;
                let mut in_reg = 0u32;
                let mut out_reg = 0u32;
                let mut param_in_sigs: Vec<(&ParamDecl, Vec<SigField>)> = Vec::new();
                let mut param_out_only: Vec<&ParamDecl> = Vec::new();

                // Flatten return value first so explicit SV_Target0 return claims o0 before out params.
                let mut ret_osgn = Vec::new();
                l.flatten_sig_type(
                    &entry.ret_ty,
                    entry.ret_semantic.as_ref(),
                    InterpMode::Linear,
                    false,
                    Vec::new(),
                    false,
                    &mut out_reg,
                    &mut ret_osgn,
                    entry.span,
                )?;
                osgn_elems.extend(ret_osgn.clone());
                l.entry_outputs = ret_osgn;

                for p in &entry.params {
                    if matches!(p.dir, ParamDir::In | ParamDir::InOut) {
                        let mut fields = Vec::new();
                        l.flatten_sig_type(
                            &p.ty,
                            p.semantic.as_ref(),
                            p.interp,
                            p.is_per_primitive,
                            Vec::new(),
                            is_vs,
                            &mut in_reg,
                            &mut fields,
                            p.span,
                        )?;
                        param_in_sigs.push((p, fields.clone()));
                        isgn_elems.extend(fields);
                    }
                    if matches!(p.dir, ParamDir::Out | ParamDir::InOut) {
                        let mut fields = Vec::new();
                        l.flatten_sig_type(
                            &p.ty,
                            p.semantic.as_ref(),
                            p.interp,
                            false,
                            Vec::new(),
                            false,
                            &mut out_reg,
                            &mut fields,
                            p.span,
                        )?;
                        osgn_elems.extend(fields.clone());
                        l.entry_out_params.push(EntryOutParam {
                            name: p.name.clone(),
                            ty: p.ty.clone(),
                            fields,
                        });
                        if p.dir == ParamDir::Out {
                            param_out_only.push(p);
                        }
                    }
                }

                // Pixel shader [earlydepthstencil] attribute (D3D11_SB_GLOBAL_FLAG_FORCE_EARLY_DEPTH_STENCIL = 1 << 13).
                if !is_vs
                    && entry
                        .attrs
                        .iter()
                        .any(|a| a.name.eq_ignore_ascii_case("earlydepthstencil"))
                {
                    if osgn_elems.iter().any(|f| matches!(f.sysval, 65 | 67 | 68)) {
                        return Err(l.err(
                            entry.span,
                            "X3692",
                            "[earlydepthstencil] cannot be combined with SV_Depth output",
                        ));
                    }
                    l.sm5.global_flags |= 1 << 13;
                }

                // Emit input declarations and copy into local parameter registers
                for f in &isgn_elems {
                    if is_vs {
                        if matches!(f.sysval, 6 | 8 | 27) {
                            l.sm5.emit_decl_words(
                                u32::from(OP_DCL_INPUT_SGV),
                                &[Op::dcl_v(f.reg, f.mask)],
                                &[f.sysval],
                            );
                        } else {
                            l.sm5.emit_decl_words(
                                u32::from(OP_DCL_INPUT),
                                &[Op::dcl_v(f.reg, f.mask)],
                                &[],
                            );
                        }
                    } else {
                        let interp_tok = if f.is_per_primitive {
                            // Internal SM6 PS PerPrimitiveEXT + Flat marker token in bits 14:11.
                            8u32
                        } else if f.comp_type != 3 {
                            InterpMode::NoInterpolation.to_sm5_interp_token()
                        } else {
                            f.interp.to_sm5_interp_token()
                        };
                        let interp = interp_tok << 11;
                        if f.sysval == 66 {
                            l.sm5.emit_decl_words(
                                u32::from(OP_DCL_INPUT),
                                &[Op::src_v_coverage()],
                                &[],
                            );
                        } else if matches!(f.sysval, 4 | 5 | 7 | 9 | 10 | 27) {
                            l.sm5.emit_decl_words(
                                u32::from(OP_DCL_INPUT_PS_SGV),
                                &[Op::dcl_v(f.reg, f.mask)],
                                &[f.sysval],
                            );
                        } else if matches!(f.sysval, 1 | 2 | 3 | 23) {
                            l.sm5.emit_decl_words(
                                u32::from(OP_DCL_INPUT_PS_SIV) | interp,
                                &[Op::dcl_v(f.reg, f.mask)],
                                &[f.sysval],
                            );
                        } else {
                            l.sm5.emit_decl_words(
                                u32::from(OP_DCL_INPUT_PS) | interp,
                                &[Op::dcl_v(f.reg, f.mask)],
                                &[],
                            );
                        }
                    }
                }
                for f in &osgn_elems {
                    if matches!(f.sysval, 65..=69) {
                        l.sm5.emit_decl_words(
                            u32::from(OP_DCL_OUTPUT),
                            &[ps_output_dst_op(f.sysval, f.reg, f.mask)],
                            &[],
                        );
                    } else if matches!(f.sysval, 1..=5) {
                        l.sm5.emit_decl_words(
                            u32::from(OP_DCL_OUTPUT_SIV),
                            &[Op::dst_o(f.reg, f.mask)],
                            &[f.sysval],
                        );
                    } else {
                        l.sm5.emit_decl_words(
                            u32::from(OP_DCL_OUTPUT),
                            &[Op::dst_o(f.reg, f.mask)],
                            &[],
                        );
                    }
                }

                for (p, fields) in param_in_sigs {
                    let regs: Vec<u32> = fields
                        .iter()
                        .map(|f| {
                            if !is_vs {
                                l.entry_input_regs.insert(
                                    (p.name.clone(), f.path.clone()),
                                    (f.reg, f.mask, f.ty.clone()),
                                );
                            }
                            let r = l.alloc_temp();
                            let src = if !is_vs && f.sysval == 66 {
                                Op::src_v_coverage()
                            } else {
                                Op::src_v(f.reg, [0, 1, 2, 3])
                            };
                            l.sm5
                                .emit_body(OP_MOV, false, false, &[Op::dst_r(r, f.mask), src]);
                            r
                        })
                        .collect();
                    l.insert_var(
                        p.name.clone(),
                        Val {
                            ty: p.ty.clone(),
                            regs,
                        },
                    );
                }
                for p in param_out_only {
                    let zv = l.make_zero_val(&p.ty);
                    l.insert_var(p.name.clone(), zv);
                }
            }
        }

        // Spec: HLSL `static` / `static const` global variables have shader-local storage
        // initialized before entry-point execution.
        let reachable_statics: Vec<GlobalVarDecl> = l
            .static_globals
            .iter()
            .filter(|g| l.used_static_globals.contains(&g.name))
            .cloned()
            .collect();
        for g in reachable_statics {
            let full_ty = if let Some(len) = g.array_len {
                Ty::Array(Box::new(g.ty.clone()), len)
            } else {
                g.ty.clone()
            };
            if full_ty.is_handle_resource() {
                if let Some(init_e) = &g.init {
                    if let ExprKind::Ident(rname) = &init_e.kind {
                        let is_dyn_samp = matches!(full_ty, Ty::SamplerState { .. })
                            && l.lookup_var(rname).is_some();
                        if !is_dyn_samp {
                            if let Some(res) = l.lookup_resource(rname) {
                                l.used_resources.insert(res.name.clone());
                                l.insert_resource_alias(g.name, res.name);
                                continue;
                            }
                        }
                    }
                }
            }
            let val = if let Some(init_e) = &g.init {
                l.eval_init(&full_ty, init_e)?
            } else {
                l.make_zero_val(&full_ty)
            };
            l.insert_var(g.name, val);
        }

        l.lower_stmt_list(&entry.body)?;
        // Always ensure a terminating `ret` instruction (e.g. void fallthrough or if/else returns)
        let ret_tok = u32::from(OP_RET) | (1 << 24);
        if l.sm5.body.last().copied() != Some(ret_tok) {
            l.emit_entry_out_param_writes(entry.span)?;
            l.sm5.emit_body(OP_RET, false, false, &[]);
        }

        let is_sm51 = l.sm5.is_sm51;
        let num_temps = l.next_temp;
        let prog_type = target.stage_code();
        let (rdef, isgn, osgn) =
            l.build_rdef_and_sigs(is_sm51, prog_type, &isgn_elems, &osgn_elems);
        let shex = l.sm5.finish_shex(prog_type, num_temps);

        if prog_type == 5 {
            Ok(build_dxbc_container(&[(b"RDEF", &rdef), (b"SHEX", &shex)]))
        } else {
            Ok(build_dxbc_container(&[
                (b"RDEF", &rdef),
                (b"ISGN", &isgn),
                (b"OSGN", &osgn),
                (b"SHEX", &shex),
            ]))
        }
    }

    fn build_rdef_and_sigs(
        &self,
        is_sm51: bool,
        prog_type: u16,
        isgn_elems: &[SigField],
        osgn_elems: &[SigField],
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        // Build RDEF chunk
        let mut rdef_cbs = Vec::new();
        for &cb_idx in &self.used_cbs {
            let cb = &self.cbuffers[cb_idx];
            rdef_cbs.push(DxbcConstantBufferDesc {
                name: cb.name.clone(),
                buffer_type: 0,
                variables: cb.fields.len() as u32,
                size_bytes: cb.vec4_count * 16,
                flags: 0,
            });
        }
        let mut rdef_rbs_with_space = Vec::new();
        for &cb_idx in &self.used_cbs {
            let cb = &self.cbuffers[cb_idx];
            rdef_rbs_with_space.push((
                DxbcResourceBindingDesc {
                    name: cb.name.clone(),
                    shader_input_type: 0,
                    return_type: 0,
                    dimension: 0,
                    num_samples: 0,
                    bind_point: cb.slot,
                    bind_count: if cb.unbounded {
                        u32::MAX
                    } else {
                        cb.array_len.unwrap_or(1) as u32
                    },
                    flags: 0,
                },
                cb.space,
                cb.sym_id,
            ));
        }
        for rname in &self.used_resources {
            let res = &self.resources[rname];
            let (sit, ret, dim) = match &res.ty {
                Ty::Buffer(elem) => (2, sm5_res_ret_info(elem, res.elem_norm).0, 1),
                Ty::Texture1D(elem) => (2, sm5_res_ret_info(elem, res.elem_norm).0, 2),
                Ty::Texture1DArray(elem) => (2, sm5_res_ret_info(elem, res.elem_norm).0, 3),
                Ty::Texture2D(elem) => (2, sm5_res_ret_info(elem, res.elem_norm).0, 4),
                Ty::Texture2DMS(elem) => (2, sm5_res_ret_info(elem, res.elem_norm).0, 6),
                Ty::Texture2DMSArray(elem) => (2, sm5_res_ret_info(elem, res.elem_norm).0, 7),
                Ty::Texture2DArray(elem) => (2, sm5_res_ret_info(elem, res.elem_norm).0, 5),
                Ty::Texture3D(elem) => (2, sm5_res_ret_info(elem, res.elem_norm).0, 8),
                Ty::TextureCube(elem) => (2, sm5_res_ret_info(elem, res.elem_norm).0, 9),
                Ty::TextureCubeArray(elem) => (2, sm5_res_ret_info(elem, res.elem_norm).0, 10),
                Ty::RwTexture1D(elem) => (4, sm5_res_ret_info(elem, res.elem_norm).0, 2),
                Ty::RwTexture1DArray(elem) => (4, sm5_res_ret_info(elem, res.elem_norm).0, 3),
                Ty::RwTexture2D(elem) => (4, sm5_res_ret_info(elem, res.elem_norm).0, 4),
                Ty::RwTexture2DArray(elem) => (4, sm5_res_ret_info(elem, res.elem_norm).0, 5),
                Ty::RwTexture3D(elem) => (4, sm5_res_ret_info(elem, res.elem_norm).0, 8),
                Ty::RwBuffer(elem) => (4, sm5_res_ret_info(elem, res.elem_norm).0, 1),
                Ty::SamplerState { .. } => (3, 0, 0),
                // Spec: d3dcommon.h D3D_SRV_DIMENSION_BUFFER = 1 (9 is TEXTURECUBE).
                Ty::StructuredBuffer(_) => (5, 0, 1),
                Ty::ByteAddressBuffer { rw: false } => (7, 0, 11),
                Ty::RwStructuredBuffer(_)
                | Ty::AppendStructuredBuffer(_)
                | Ty::ConsumeStructuredBuffer(_) => (6, 0, 1),
                Ty::ByteAddressBuffer { rw: true } => (8, 0, 11),
                // Spec: d3dcommon.h D3D_SIT_RTACCELERATIONSTRUCTURE = 12
                Ty::RaytracingAccelerationStructure => (12, 0, 0),
                _ => (2, 5, 4),
            };
            rdef_rbs_with_space.push((
                DxbcResourceBindingDesc {
                    name: res.name.clone(),
                    shader_input_type: sit,
                    return_type: ret,
                    dimension: dim,
                    num_samples: 0,
                    bind_point: res.slot,
                    bind_count: if res.unbounded {
                        u32::MAX
                    } else {
                        res.array_len.unwrap_or(1) as u32
                    },
                    flags: 0,
                },
                res.space,
                res.sym_id,
            ));
        }
        let rdef = if is_sm51 {
            encode_dxbc_rdef_chunk_sm51(
                &rdef_cbs,
                &rdef_rbs_with_space,
                prog_type,
                "AnotherLayer HLSL 5.1",
            )
        } else {
            let rdef_rbs: Vec<DxbcResourceBindingDesc> = rdef_rbs_with_space
                .into_iter()
                .map(|(rb, _, _)| rb)
                .collect();
            encode_dxbc_rdef_chunk(&rdef_cbs, &rdef_rbs, prog_type, "AnotherLayer HLSL 5.0")
        };

        let isgn_tuples: Vec<(&str, u32, u32, u32, u32, u8)> = isgn_elems
            .iter()
            .map(|f| {
                let (_, canon_sv) = sysval_from_semantic(&f.semantic, prog_type == 1);
                let name = if !canon_sv.is_empty() {
                    canon_sv
                } else {
                    f.semantic.name.as_str()
                };
                (name, f.semantic.index, f.sysval, f.comp_type, f.reg, f.mask)
            })
            .collect();
        let osgn_tuples: Vec<(&str, u32, u32, u32, u32, u8)> = osgn_elems
            .iter()
            .map(|f| {
                let (_, canon_sv) = sysval_from_semantic(&f.semantic, false);
                let name = if !canon_sv.is_empty() {
                    canon_sv
                } else {
                    f.semantic.name.as_str()
                };
                (name, f.semantic.index, f.sysval, f.comp_type, f.reg, f.mask)
            })
            .collect();

        let isgn = encode_dxbc_signature_chunk(&isgn_tuples);
        let osgn = encode_dxbc_signature_chunk(&osgn_tuples);
        (rdef, isgn, osgn)
    }
}

impl Op {
    pub const fn with_swizzle_raw_0(mut self) -> Self {
        self.swizzle = [0, 0, 0, 0];
        self.sel_mode = 1;
        self
    }
}

fn compute_scalar_align(ty: &Ty, layouts: &BTreeMap<String, StructLayout>) -> u32 {
    match ty {
        Ty::Scalar(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64)
        | Ty::Vec(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64, _) => 8,
        Ty::Scalar(ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16) => 2,
        Ty::Vec(ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16, 2) => 4,
        Ty::Vec(ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16, _) => 8,
        Ty::Struct(s) => layouts.get(s).map_or(4, |l| {
            l.fields
                .values()
                .map(|f| compute_scalar_align(&f.ty, layouts))
                .max()
                .unwrap_or(4)
        }),
        Ty::Array(elem, _) => compute_scalar_align(elem, layouts),
        _ => 4,
    }
}

fn compute_byte_size(ty: &Ty, layouts: &BTreeMap<String, StructLayout>) -> u32 {
    match ty {
        Ty::Scalar(ScalarTy::Void) => 0,
        Ty::Scalar(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) => 8,
        Ty::Scalar(ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16) => 2,
        Ty::Scalar(_) => 4,
        Ty::Vec(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64, n) => u32::from(*n) * 8,
        Ty::Vec(ScalarTy::Float16 | ScalarTy::Int16 | ScalarTy::Uint16, n) => u32::from(*n) * 2,
        Ty::Vec(_, n) => u32::from(*n) * 4,
        Ty::Mat { rows, cols, .. } => u32::from(*rows) * u32::from(*cols) * 4,
        Ty::Struct(s) => layouts.get(s).map_or(4, |l| l.stride_bytes),
        Ty::Array(elem, len) => {
            let es = compute_byte_size(elem, layouts);
            let ea = compute_scalar_align(elem, layouts);
            let stride = (es + (ea - 1)) & !(ea - 1);
            stride * (*len as u32)
        }
        _ => 4,
    }
}

fn pack_cbuffer_field_decls(
    field_decls: &[FieldDecl],
    structs: &BTreeMap<String, StructDecl>,
    struct_layouts: &BTreeMap<String, StructLayout>,
) -> (BTreeMap<String, CBufferField>, u32) {
    let mut vec4_idx = 0u32;
    let mut comp = 0u8;
    let mut max_vec4 = 0u32;
    let mut fields = BTreeMap::new();
    for f in field_decls {
        let f_ty = if let Some(len) = f.array_len {
            Ty::Array(Box::new(f.ty.clone()), len)
        } else {
            f.ty.clone()
        };
        let (start_v, start_c) = f.packoffset.unwrap_or((vec4_idx, comp));
        let (fv, fc, next_v, next_c) =
            pack_cbuffer_ty(&f_ty, structs, struct_layouts, start_v, start_c);
        vec4_idx = next_v;
        comp = next_c;
        let end_v = if next_c > 0 { next_v + 1 } else { next_v };
        max_vec4 = max_vec4.max(end_v);
        fields.insert(
            f.name.clone(),
            CBufferField {
                ty: f_ty,
                vec4_idx: fv,
                comp: fc,
            },
        );
    }
    let vec4_count = max_vec4.max(1);
    (fields, vec4_count)
}

fn pack_cbuffer_ty(
    ty: &Ty,
    structs: &BTreeMap<String, StructDecl>,
    layouts: &BTreeMap<String, StructLayout>,
    mut v: u32,
    mut c: u8,
) -> (u32, u8, u32, u8) {
    match ty {
        Ty::Scalar(ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64) => {
            if c + 2 > 4 {
                v += 1;
                c = 0;
            }
            (v, c, v, c + 2)
        }
        Ty::Scalar(_) => {
            if c > 3 {
                v += 1;
                c = 0;
            }
            (v, c, v, c + 1)
        }
        Ty::Vec(_, n) => {
            if c + n > 4 {
                v += 1;
                c = 0;
            }
            (v, c, v, c + *n)
        }
        Ty::Mat {
            rows,
            cols,
            row_major,
            ..
        } => {
            if c > 0 {
                v += 1;
            }
            let slots = if *row_major {
                u32::from(*rows)
            } else {
                u32::from(*cols)
            };
            (v, 0, v + slots, 0)
        }
        Ty::Array(elem, len) => {
            if c > 0 {
                v += 1;
            }
            let start_v = v;
            let mut cur_v = v;
            for _ in 0..*len {
                let (_, _, nv, nc) = pack_cbuffer_ty(elem, structs, layouts, cur_v, 0);
                cur_v = if nc > 0 { nv + 1 } else { nv };
            }
            (start_v, 0, cur_v, 0)
        }
        Ty::Struct(s) => {
            if c > 0 {
                v += 1;
            }
            let base_v = v;
            if let Some(st) = structs.get(s) {
                let mut cur_v = base_v;
                let mut cur_c = 0u8;
                let mut max_end = base_v;
                for f in &st.fields {
                    let f_ty = if let Some(len) = f.array_len {
                        Ty::Array(Box::new(f.ty.clone()), len)
                    } else {
                        f.ty.clone()
                    };
                    let (sv, sc) = f
                        .packoffset
                        .map_or((cur_v, cur_c), |(rv, rc)| (base_v + rv, rc));
                    let (_, _, nv, nc) = pack_cbuffer_ty(&f_ty, structs, layouts, sv, sc);
                    cur_v = nv;
                    cur_c = nc;
                    let end_v = if nc > 0 { nv + 1 } else { nv };
                    max_end = max_end.max(end_v);
                }
                let next_v = max_end.max(base_v + 1);
                (base_v, 0, next_v, 0)
            } else {
                let sz_vecs = layouts.get(s).map_or(1, |l| l.stride_bytes.div_ceil(16));
                (base_v, 0, base_v + sz_vecs, 0)
            }
        }
        _ => (v, c, v + 1, 0),
    }
}

fn stmt_contains_return(s: &Stmt) -> bool {
    match s {
        Stmt::Return(_, _) => true,
        Stmt::Block(v) => v.iter().any(stmt_contains_return),
        Stmt::If {
            then_br, else_br, ..
        } => stmt_contains_return(then_br) || else_br.as_deref().is_some_and(stmt_contains_return),
        Stmt::For { body, .. } | Stmt::While { body, .. } | Stmt::DoWhile { body, .. } => {
            stmt_contains_return(body)
        }
        Stmt::Switch { cases, .. } => cases
            .iter()
            .any(|(_, v)| v.iter().any(stmt_contains_return)),
        _ => false,
    }
}

fn has_early_return_in_fn(body: &[Stmt]) -> bool {
    for (i, s) in body.iter().enumerate() {
        let is_last = i + 1 == body.len();
        match s {
            Stmt::Return(_, _) if !is_last => return true,
            Stmt::Return(_, _) => {}
            other if stmt_contains_return(other) => return true,
            _ => {}
        }
    }
    false
}

fn is_zero_init_expr(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::InitList(elems) => elems.is_empty(),
        ExprKind::Cast(_, inner) => match &inner.kind {
            ExprKind::IntLit(0)
            | ExprKind::UintLit(0)
            | ExprKind::Int64Lit(0)
            | ExprKind::Uint64Lit(0)
            | ExprKind::BoolLit(false) => true,
            ExprKind::FloatLit(f) => *f == 0.0,
            ExprKind::InitList(elems) => elems.is_empty(),
            _ => false,
        },
        _ => false,
    }
}

fn expr_has_call_or_mem(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Call(_, _)
        | ExprKind::MethodCall(_, _, _)
        | ExprKind::TemplatedMethodCall(_, _, _, _)
        | ExprKind::Index(_, _) => true,
        ExprKind::Cast(_, x) | ExprKind::Unary(_, x) | ExprKind::Member(x, _) => {
            expr_has_call_or_mem(x)
        }
        ExprKind::Construct(_, args) | ExprKind::InitList(args) | ExprKind::Comma(args) => {
            args.iter().any(expr_has_call_or_mem)
        }
        ExprKind::Binary(_, a, b) | ExprKind::Assign(_, a, b) => {
            expr_has_call_or_mem(a) || expr_has_call_or_mem(b)
        }
        ExprKind::Ternary(a, b, c) => {
            expr_has_call_or_mem(a) || expr_has_call_or_mem(b) || expr_has_call_or_mem(c)
        }
        _ => false,
    }
}

fn tys_match_overload(a: &Ty, b: &Ty) -> bool {
    match (a, b) {
        (
            Ty::Mat {
                elem: e1,
                rows: r1,
                cols: c1,
                ..
            },
            Ty::Mat {
                elem: e2,
                rows: r2,
                cols: c2,
                ..
            },
        ) => e1 == e2 && r1 == r2 && c1 == c2,
        (Ty::Array(ea, la), Ty::Array(eb, lb)) => la == lb && tys_match_overload(ea, eb),
        _ => a == b,
    }
}

fn score_overload_arg(arg_ty: &Ty, param_ty: &Ty, dir: ParamDir) -> Option<u32> {
    if tys_match_overload(arg_ty, param_ty) {
        return Some(0);
    }
    if !matches!(dir, ParamDir::In) {
        // Prefer exact matches for out/inout; allow same-shape scalar casts only as fallback.
        return match (arg_ty, param_ty) {
            (Ty::Scalar(a), Ty::Scalar(b)) if a != b => Some(4),
            (Ty::Vec(a, na), Ty::Vec(b, nb)) if na == nb && a != b => Some(4),
            _ => None,
        };
    }
    let scalar_cost = |from: ScalarTy, to: ScalarTy| -> u32 {
        if from == to {
            0
        } else if matches!(
            (from, to),
            (ScalarTy::Int | ScalarTy::Uint, ScalarTy::Float)
        ) {
            1
        } else {
            2
        }
    };
    match (arg_ty, param_ty) {
        (Ty::Scalar(a), Ty::Scalar(b)) => Some(scalar_cost(*a, *b)),
        (Ty::Vec(a, na), Ty::Vec(b, nb)) if na == nb => Some(scalar_cost(*a, *b)),
        (Ty::Scalar(a), Ty::Vec(b, _)) => Some(3 + scalar_cost(*a, *b)),
        (Ty::Scalar(a), Ty::Mat { elem: b, .. }) => Some(3 + scalar_cost(*a, *b)),
        (Ty::Vec(a, na), Ty::Vec(b, nb)) if na > nb => Some(5 + scalar_cost(*a, *b)),
        (Ty::Vec(a, _), Ty::Scalar(b)) => Some(5 + scalar_cost(*a, *b)),
        (
            Ty::Mat {
                elem: a,
                rows: ra,
                cols: ca,
                ..
            },
            Ty::Mat {
                elem: b,
                rows: rb,
                cols: cb,
                ..
            },
        ) if ra >= rb && ca >= cb => Some(5 + scalar_cost(*a, *b)),
        _ => None,
    }
}

fn infer_member_ty(
    base_ty: &Ty,
    field: &str,
    structs: &BTreeMap<String, StructDecl>,
) -> Option<Ty> {
    match base_ty {
        Ty::Struct(sname) => {
            let st = structs.get(sname)?;
            let f = st.fields.iter().find(|f| f.name == field)?;
            Some(if let Some(len) = f.array_len {
                Ty::Array(Box::new(f.ty.clone()), len)
            } else {
                f.ty.clone()
            })
        }
        Ty::Scalar(s) | Ty::Vec(s, _) => {
            let lanes = parse_swizzle_str(field)?;
            Some(if lanes.len() == 1 {
                Ty::Scalar(*s)
            } else {
                Ty::Vec(*s, lanes.len() as u8)
            })
        }
        _ => None,
    }
}

fn collect_expr_idents(e: &Expr, out: &mut BTreeSet<String>) {
    let mut unused_calls = Vec::new();
    collect_expr_idents_and_calls(e, out, &mut unused_calls);
}

fn collect_expr_idents_and_calls(
    e: &Expr,
    out: &mut BTreeSet<String>,
    calls: &mut Vec<(String, usize)>,
) {
    match &e.kind {
        ExprKind::Ident(s) => {
            out.insert(s.clone());
        }
        ExprKind::Call(name, args) => {
            out.insert(name.clone());
            calls.push((name.clone(), args.len()));
            for a in args {
                collect_expr_idents_and_calls(a, out, calls);
            }
        }
        ExprKind::MethodCall(obj, method, args) => {
            calls.push((method.clone(), args.len()));
            collect_expr_idents_and_calls(obj, out, calls);
            for a in args {
                collect_expr_idents_and_calls(a, out, calls);
            }
        }
        ExprKind::TemplatedMethodCall(obj, _, _, args) => {
            collect_expr_idents_and_calls(obj, out, calls);
            for a in args {
                collect_expr_idents_and_calls(a, out, calls);
            }
        }
        ExprKind::Member(b, _) | ExprKind::Cast(_, b) | ExprKind::Unary(_, b) => {
            collect_expr_idents_and_calls(b, out, calls)
        }
        ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) | ExprKind::Assign(_, a, b) => {
            collect_expr_idents_and_calls(a, out, calls);
            collect_expr_idents_and_calls(b, out, calls);
        }
        ExprKind::Ternary(a, b, c) => {
            collect_expr_idents_and_calls(a, out, calls);
            collect_expr_idents_and_calls(b, out, calls);
            collect_expr_idents_and_calls(c, out, calls);
        }
        ExprKind::Construct(_, args) | ExprKind::InitList(args) | ExprKind::Comma(args) => {
            for a in args {
                collect_expr_idents_and_calls(a, out, calls);
            }
        }
        _ => {}
    }
}

fn collect_stmt_idents_and_calls(
    s: &Stmt,
    out: &mut BTreeSet<String>,
    calls: &mut Vec<(String, usize)>,
) {
    match s {
        Stmt::Block(v) => v
            .iter()
            .for_each(|x| collect_stmt_idents_and_calls(x, out, calls)),
        Stmt::VarDecl { items, .. } => {
            for it in items {
                if let Some(init) = &it.init {
                    collect_expr_idents_and_calls(init, out, calls);
                }
            }
        }
        Stmt::Expr(e) | Stmt::Return(Some(e), _) => collect_expr_idents_and_calls(e, out, calls),
        Stmt::If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            collect_expr_idents_and_calls(cond, out, calls);
            collect_stmt_idents_and_calls(then_br, out, calls);
            if let Some(eb) = else_br {
                collect_stmt_idents_and_calls(eb, out, calls);
            }
        }
        Stmt::For {
            init,
            cond,
            step,
            body,
            ..
        } => {
            match init {
                ForInit::VarDecl { items, .. } => {
                    for it in items {
                        if let Some(i) = &it.init {
                            collect_expr_idents_and_calls(i, out, calls);
                        }
                    }
                }
                ForInit::Expr(e) => collect_expr_idents_and_calls(e, out, calls),
                ForInit::Empty => {}
            }
            if let Some(c) = cond {
                collect_expr_idents_and_calls(c, out, calls);
            }
            if let Some(st) = step {
                collect_expr_idents_and_calls(st, out, calls);
            }
            collect_stmt_idents_and_calls(body, out, calls);
        }
        Stmt::While { cond, body, .. } | Stmt::DoWhile { body, cond, .. } => {
            collect_expr_idents_and_calls(cond, out, calls);
            collect_stmt_idents_and_calls(body, out, calls);
        }
        Stmt::Switch { expr, cases, .. } => {
            collect_expr_idents_and_calls(expr, out, calls);
            for (_, v) in cases {
                v.iter()
                    .for_each(|x| collect_stmt_idents_and_calls(x, out, calls));
            }
        }
        _ => {}
    }
}

fn try_unroll_for(
    init: &ForInit,
    cond: Option<&Expr>,
    step: Option<&Expr>,
    body: &Stmt,
) -> Option<Vec<Stmt>> {
    let (var_name, start_val) = match init {
        ForInit::VarDecl { items, .. } if items.len() == 1 => {
            let init_v = eval_const_i64(items[0].init.as_ref()?)?;
            (items[0].name.clone(), init_v)
        }
        _ => return None,
    };
    let cond = cond?;
    let step = step?;
    let step_delta: i64 = match &step.kind {
        ExprKind::Unary(UnaryOp::PostInc | UnaryOp::PreInc, inner) => match &inner.kind {
            ExprKind::Ident(n) if n == &var_name => 1,
            _ => return None,
        },
        ExprKind::Unary(UnaryOp::PostDec | UnaryOp::PreDec, inner) => match &inner.kind {
            ExprKind::Ident(n) if n == &var_name => -1,
            _ => return None,
        },
        ExprKind::Assign(AssignOp::Add, lhs, rhs) => match &lhs.kind {
            ExprKind::Ident(n) if n == &var_name => eval_const_i64(rhs)?,
            _ => return None,
        },
        ExprKind::Assign(AssignOp::Sub, lhs, rhs) => match &lhs.kind {
            ExprKind::Ident(n) if n == &var_name => -eval_const_i64(rhs)?,
            _ => return None,
        },
        _ => return None,
    };
    if step_delta == 0 {
        return None;
    }
    let (cmp_op, end_val) = match &cond.kind {
        ExprKind::Binary(op, l, r) => match &l.kind {
            ExprKind::Ident(n) if n == &var_name => (*op, eval_const_i64(r)?),
            _ => return None,
        },
        _ => return None,
    };

    if stmt_blocks_unroll(body, &var_name, false, false) {
        return None;
    }

    let mut out = Vec::new();
    let mut cur = start_val;
    let mut iters = 0usize;
    loop {
        let keep = match cmp_op {
            BinaryOp::Lt => cur < end_val,
            BinaryOp::Le => cur <= end_val,
            BinaryOp::Gt => cur > end_val,
            BinaryOp::Ge => cur >= end_val,
            BinaryOp::Ne => cur != end_val,
            _ => return None,
        };
        if !keep {
            break;
        }
        if iters >= 128 {
            return None;
        }
        out.push(subst_ident_stmt(body, &var_name, cur));
        cur = cur.checked_add(step_delta)?;
        iters += 1;
    }
    Some(out)
}

/// Returns true if `body` cannot be safely unrolled by naive iteration-variable
/// substitution: e.g. `break`/`continue` targeting the enclosing `for` loop,
/// or any mutation/shadowing of the induction variable `var_name`.
fn stmt_blocks_unroll(
    s: &Stmt,
    var_name: &str,
    in_nested_loop: bool,
    in_nested_switch: bool,
) -> bool {
    match s {
        Stmt::Break(_) => !in_nested_loop && !in_nested_switch,
        Stmt::Continue(_) => !in_nested_loop,
        Stmt::Block(ss) => ss
            .iter()
            .any(|x| stmt_blocks_unroll(x, var_name, in_nested_loop, in_nested_switch)),
        Stmt::VarDecl { items, .. } => items.iter().any(|it| {
            it.name == var_name
                || it
                    .init
                    .as_ref()
                    .is_some_and(|e| expr_mutates_var(e, var_name))
        }),
        Stmt::Expr(e) => expr_mutates_var(e, var_name),
        Stmt::If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            expr_mutates_var(cond, var_name)
                || stmt_blocks_unroll(then_br, var_name, in_nested_loop, in_nested_switch)
                || else_br.as_deref().is_some_and(|eb| {
                    stmt_blocks_unroll(eb, var_name, in_nested_loop, in_nested_switch)
                })
        }
        Stmt::For {
            init,
            cond,
            step,
            body,
            ..
        } => {
            let init_blocks = match init {
                ForInit::Empty => false,
                ForInit::Expr(e) => expr_mutates_var(e, var_name),
                ForInit::VarDecl { items, .. } => items.iter().any(|it| {
                    it.name == var_name
                        || it
                            .init
                            .as_ref()
                            .is_some_and(|e| expr_mutates_var(e, var_name))
                }),
            };
            init_blocks
                || cond.as_ref().is_some_and(|e| expr_mutates_var(e, var_name))
                || step.as_ref().is_some_and(|e| expr_mutates_var(e, var_name))
                || stmt_blocks_unroll(body, var_name, true, in_nested_switch)
        }
        Stmt::While { cond, body, .. } | Stmt::DoWhile { body, cond, .. } => {
            expr_mutates_var(cond, var_name)
                || stmt_blocks_unroll(body, var_name, true, in_nested_switch)
        }
        Stmt::Switch { expr, cases, .. } => {
            expr_mutates_var(expr, var_name)
                || cases.iter().any(|(_, stmts)| {
                    stmts
                        .iter()
                        .any(|x| stmt_blocks_unroll(x, var_name, in_nested_loop, true))
                })
        }
        Stmt::Return(e, _) => e.as_ref().is_some_and(|x| expr_mutates_var(x, var_name)),
        Stmt::Discard(_) | Stmt::Empty => false,
    }
}

fn expr_mutates_var(e: &Expr, var_name: &str) -> bool {
    match &e.kind {
        ExprKind::Assign(_, lhs, rhs) => {
            expr_lvalue_base_is(lhs, var_name)
                || expr_mutates_var(lhs, var_name)
                || expr_mutates_var(rhs, var_name)
        }
        ExprKind::Unary(
            UnaryOp::PreInc | UnaryOp::PostInc | UnaryOp::PreDec | UnaryOp::PostDec,
            inner,
        ) => expr_lvalue_base_is(inner, var_name) || expr_mutates_var(inner, var_name),
        ExprKind::Unary(_, inner) | ExprKind::Cast(_, inner) | ExprKind::Member(inner, _) => {
            expr_mutates_var(inner, var_name)
        }
        ExprKind::Binary(_, a, b) | ExprKind::Index(a, b) => {
            expr_mutates_var(a, var_name) || expr_mutates_var(b, var_name)
        }
        ExprKind::Ternary(c, t, f) => {
            expr_mutates_var(c, var_name)
                || expr_mutates_var(t, var_name)
                || expr_mutates_var(f, var_name)
        }
        ExprKind::Construct(_, args)
        | ExprKind::InitList(args)
        | ExprKind::Call(_, args)
        | ExprKind::Comma(args) => args.iter().any(|a| expr_mutates_var(a, var_name)),
        ExprKind::MethodCall(obj, _, args) | ExprKind::TemplatedMethodCall(obj, _, _, args) => {
            expr_mutates_var(obj, var_name) || args.iter().any(|a| expr_mutates_var(a, var_name))
        }
        ExprKind::BoolLit(_)
        | ExprKind::IntLit(_)
        | ExprKind::UintLit(_)
        | ExprKind::Int64Lit(_)
        | ExprKind::Uint64Lit(_)
        | ExprKind::FloatLit(_)
        | ExprKind::Ident(_) => false,
    }
}

fn expr_lvalue_base_is(e: &Expr, var_name: &str) -> bool {
    match &e.kind {
        ExprKind::Ident(n) => n == var_name,
        ExprKind::Member(inner, _) | ExprKind::Index(inner, _) => {
            expr_lvalue_base_is(inner, var_name)
        }
        _ => false,
    }
}

fn subst_ident_expr(e: &Expr, name: &str, val: i64) -> Expr {
    let kind = match &e.kind {
        ExprKind::Ident(s) if s == name => ExprKind::IntLit(val),
        ExprKind::Cast(t, x) => ExprKind::Cast(t.clone(), Box::new(subst_ident_expr(x, name, val))),
        ExprKind::Construct(t, args) => ExprKind::Construct(
            t.clone(),
            args.iter()
                .map(|a| subst_ident_expr(a, name, val))
                .collect(),
        ),
        ExprKind::InitList(args) => ExprKind::InitList(
            args.iter()
                .map(|a| subst_ident_expr(a, name, val))
                .collect(),
        ),
        ExprKind::Comma(args) => ExprKind::Comma(
            args.iter()
                .map(|a| subst_ident_expr(a, name, val))
                .collect(),
        ),
        ExprKind::Call(c, args) => ExprKind::Call(
            c.clone(),
            args.iter()
                .map(|a| subst_ident_expr(a, name, val))
                .collect(),
        ),
        ExprKind::MethodCall(obj, m, args) => ExprKind::MethodCall(
            Box::new(subst_ident_expr(obj, name, val)),
            m.clone(),
            args.iter()
                .map(|a| subst_ident_expr(a, name, val))
                .collect(),
        ),
        ExprKind::TemplatedMethodCall(obj, m, ty_arg, args) => ExprKind::TemplatedMethodCall(
            Box::new(subst_ident_expr(obj, name, val)),
            m.clone(),
            ty_arg.clone(),
            args.iter()
                .map(|a| subst_ident_expr(a, name, val))
                .collect(),
        ),
        ExprKind::Member(b, m) => {
            ExprKind::Member(Box::new(subst_ident_expr(b, name, val)), m.clone())
        }
        ExprKind::Index(a, b) => ExprKind::Index(
            Box::new(subst_ident_expr(a, name, val)),
            Box::new(subst_ident_expr(b, name, val)),
        ),
        ExprKind::Unary(op, x) => ExprKind::Unary(*op, Box::new(subst_ident_expr(x, name, val))),
        ExprKind::Binary(op, a, b) => ExprKind::Binary(
            *op,
            Box::new(subst_ident_expr(a, name, val)),
            Box::new(subst_ident_expr(b, name, val)),
        ),
        ExprKind::Ternary(a, b, c) => ExprKind::Ternary(
            Box::new(subst_ident_expr(a, name, val)),
            Box::new(subst_ident_expr(b, name, val)),
            Box::new(subst_ident_expr(c, name, val)),
        ),
        ExprKind::Assign(op, a, b) => ExprKind::Assign(
            *op,
            Box::new(subst_ident_expr(a, name, val)),
            Box::new(subst_ident_expr(b, name, val)),
        ),
        other => other.clone(),
    };
    Expr::new(kind, e.span)
}

fn subst_ident_stmt(s: &Stmt, name: &str, val: i64) -> Stmt {
    match s {
        Stmt::Block(v) => Stmt::Block(v.iter().map(|x| subst_ident_stmt(x, name, val)).collect()),
        Stmt::VarDecl { ty, items } => Stmt::VarDecl {
            ty: ty.clone(),
            items: items
                .iter()
                .map(|it| VarInitItem {
                    name: it.name.clone(),
                    array_len: it.array_len,
                    inner_dims: it.inner_dims.clone(),
                    init: it.init.as_ref().map(|e| subst_ident_expr(e, name, val)),
                    span: it.span,
                })
                .collect(),
        },
        Stmt::Expr(e) => Stmt::Expr(subst_ident_expr(e, name, val)),
        Stmt::If {
            cond,
            then_br,
            else_br,
            span,
        } => Stmt::If {
            cond: subst_ident_expr(cond, name, val),
            then_br: Box::new(subst_ident_stmt(then_br, name, val)),
            else_br: else_br
                .as_deref()
                .map(|eb| Box::new(subst_ident_stmt(eb, name, val))),
            span: *span,
        },
        Stmt::For {
            unroll,
            init,
            cond,
            step,
            body,
            span,
        } => Stmt::For {
            unroll: *unroll,
            init: match init {
                ForInit::Empty => ForInit::Empty,
                ForInit::Expr(e) => ForInit::Expr(subst_ident_expr(e, name, val)),
                ForInit::VarDecl { ty, items } => ForInit::VarDecl {
                    ty: ty.clone(),
                    items: items
                        .iter()
                        .map(|it| VarInitItem {
                            name: it.name.clone(),
                            array_len: it.array_len,
                            inner_dims: it.inner_dims.clone(),
                            init: it.init.as_ref().map(|e| subst_ident_expr(e, name, val)),
                            span: it.span,
                        })
                        .collect(),
                },
            },
            cond: cond.as_ref().map(|c| subst_ident_expr(c, name, val)),
            step: step.as_ref().map(|st| subst_ident_expr(st, name, val)),
            body: Box::new(subst_ident_stmt(body, name, val)),
            span: *span,
        },
        Stmt::While {
            unroll,
            cond,
            body,
            span,
        } => Stmt::While {
            unroll: *unroll,
            cond: subst_ident_expr(cond, name, val),
            body: Box::new(subst_ident_stmt(body, name, val)),
            span: *span,
        },
        Stmt::DoWhile { body, cond, span } => Stmt::DoWhile {
            body: Box::new(subst_ident_stmt(body, name, val)),
            cond: subst_ident_expr(cond, name, val),
            span: *span,
        },
        Stmt::Switch { expr, cases, span } => Stmt::Switch {
            expr: subst_ident_expr(expr, name, val),
            cases: cases
                .iter()
                .map(|(k, stmts)| {
                    (
                        *k,
                        stmts
                            .iter()
                            .map(|st| subst_ident_stmt(st, name, val))
                            .collect(),
                    )
                })
                .collect(),
            span: *span,
        },
        Stmt::Return(e, sp) => {
            Stmt::Return(e.as_ref().map(|x| subst_ident_expr(x, name, val)), *sp)
        }
        other => other.clone(),
    }
}
