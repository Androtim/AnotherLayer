//! Abstract syntax tree & type model for the pure-Rust SM5 HLSL compiler.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Span {
    pub line: usize,
    pub col: usize,
}

impl Span {
    pub const fn new(line: usize, col: usize) -> Self {
        Self { line, col }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScalarTy {
    Void,
    Bool,
    Int16,
    Uint16,
    Float16,
    Int,
    Uint,
    Int64,
    Uint64,
    Float,
    Double,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LegacySamplerDim {
    D1,
    D2,
    D3,
    Cube,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Ty {
    Scalar(ScalarTy),
    Vec(ScalarTy, u8),
    Mat {
        elem: ScalarTy,
        rows: u8,
        cols: u8,
        row_major: bool,
    },
    Struct(String),
    Array(Box<Ty>, usize),
    Texture1D(Box<Ty>),
    Texture1DArray(Box<Ty>),
    Texture2D(Box<Ty>),
    Texture2DArray(Box<Ty>),
    Texture3D(Box<Ty>),
    TextureCube(Box<Ty>),
    TextureCubeArray(Box<Ty>),
    Texture2DMS(Box<Ty>),
    Texture2DMSArray(Box<Ty>),
    RwTexture1D(Box<Ty>),
    RwTexture1DArray(Box<Ty>),
    RwTexture2D(Box<Ty>),
    RwTexture2DArray(Box<Ty>),
    RwTexture3D(Box<Ty>),
    Buffer(Box<Ty>),
    RwBuffer(Box<Ty>),
    SamplerState {
        comparison: bool,
    },
    LegacySampler(LegacySamplerDim),
    StructuredBuffer(Box<Ty>),
    RwStructuredBuffer(Box<Ty>),
    AppendStructuredBuffer(Box<Ty>),
    ConsumeStructuredBuffer(Box<Ty>),
    ConstantBuffer(Box<Ty>),
    ByteAddressBuffer {
        rw: bool,
    },
    PointStream(Box<Ty>),
    LineStream(Box<Ty>),
    TriangleStream(Box<Ty>),
    InputPatch(Box<Ty>, usize),
    OutputPatch(Box<Ty>, usize),
    RaytracingAccelerationStructure,
    RayQuery(u32),
}

impl Ty {
    pub fn with_row_major(self, row_major: bool) -> Self {
        match self {
            Self::Mat {
                elem, rows, cols, ..
            } => Self::Mat {
                elem,
                rows,
                cols,
                row_major,
            },
            other => other,
        }
    }

    pub const fn is_void(&self) -> bool {
        matches!(self, Self::Scalar(ScalarTy::Void))
    }

    pub const fn scalar_kind(&self) -> Option<ScalarTy> {
        match self {
            Self::Scalar(s) | Self::Vec(s, _) | Self::Mat { elem: s, .. } => Some(*s),
            _ => None,
        }
    }

    pub const fn is_handle_resource(&self) -> bool {
        matches!(
            self,
            Self::Texture1D(_)
                | Self::Texture1DArray(_)
                | Self::Texture2D(_)
                | Self::Texture2DArray(_)
                | Self::Texture3D(_)
                | Self::TextureCube(_)
                | Self::TextureCubeArray(_)
                | Self::Texture2DMS(_)
                | Self::Texture2DMSArray(_)
                | Self::RwTexture1D(_)
                | Self::RwTexture1DArray(_)
                | Self::RwTexture2D(_)
                | Self::RwTexture2DArray(_)
                | Self::RwTexture3D(_)
                | Self::Buffer(_)
                | Self::RwBuffer(_)
                | Self::SamplerState { .. }
                | Self::LegacySampler(_)
                | Self::StructuredBuffer(_)
                | Self::RwStructuredBuffer(_)
                | Self::AppendStructuredBuffer(_)
                | Self::ConsumeStructuredBuffer(_)
                | Self::ByteAddressBuffer { .. }
                | Self::ConstantBuffer(_)
                | Self::RaytracingAccelerationStructure
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GsInputPrim {
    Point = 1,
    Line = 2,
    Triangle = 3,
    LineAdj = 6,
    TriangleAdj = 7,
}

impl GsInputPrim {
    pub(crate) const fn vertex_count(self) -> usize {
        match self {
            Self::Point => 1,
            Self::Line => 2,
            Self::Triangle => 3,
            Self::LineAdj => 4,
            Self::TriangleAdj => 6,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InterpMode {
    Linear,
    NoInterpolation,
    LinearCentroid,
    LinearNoPerspective,
    LinearNoPerspectiveCentroid,
    LinearSample,
    LinearNoPerspectiveSample,
}

impl InterpMode {
    /// Converts to the D3D10/D3D11 SM5 `D3D10_SB_INTERPOLATION_MODE` token (bits 14:11).
    pub(crate) const fn to_sm5_interp_token(self) -> u32 {
        match self {
            Self::NoInterpolation => 1,
            Self::Linear => 2,
            Self::LinearCentroid => 3,
            Self::LinearNoPerspective => 4,
            Self::LinearNoPerspectiveCentroid => 5,
            Self::LinearSample => 6,
            Self::LinearNoPerspectiveSample => 7,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParamDir {
    In,
    Out,
    InOut,
}

#[derive(Debug, Clone)]
pub(crate) struct Semantic {
    pub name: String,
    pub index: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct RegisterBind {
    pub kind: char, // 'b', 't', 's', 'u'
    pub slot: u32,
    pub space: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct FieldDecl {
    pub ty: Ty,
    pub name: String,
    pub array_len: Option<usize>,
    pub semantic: Option<Semantic>,
    pub packoffset: Option<(u32, u8)>,
    pub interp: InterpMode,
    pub is_per_primitive: bool,
    pub _span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum NormKind {
    #[default]
    None,
    Unorm,
    Snorm,
}

#[derive(Debug, Clone)]
pub(crate) struct StructDecl {
    pub name: String,
    pub parent: Option<String>,
    pub fields: Vec<FieldDecl>,
    pub methods: Vec<FunctionDecl>,
    #[allow(dead_code)]
    pub span: Span,
}

#[derive(Debug, Clone)]
pub(crate) struct CBufferDecl {
    pub name: String,
    pub register: Option<RegisterBind>,
    pub fields: Vec<FieldDecl>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub(crate) struct ResourceDecl {
    pub ty: Ty,
    pub name: String,
    pub array_len: Option<usize>,
    pub register: Option<RegisterBind>,
    pub globally_coherent: bool,
    pub elem_norm: NormKind,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub(crate) struct GlobalVarDecl {
    pub ty: Ty,
    pub name: String,
    pub array_len: Option<usize>,
    pub groupshared: bool,
    #[allow(dead_code)]
    pub is_static: bool,
    #[allow(dead_code)]
    pub is_const: bool,
    pub init: Option<Expr>,
    #[allow(dead_code)]
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum MeshParamKind {
    #[default]
    None,
    Payload,
    Vertices,
    Indices,
    Primitives,
}

#[derive(Debug, Clone)]
pub(crate) struct ParamDecl {
    pub dir: ParamDir,
    pub interp: InterpMode,
    pub is_per_primitive: bool,
    pub gs_prim: Option<GsInputPrim>,
    pub mesh_kind: MeshParamKind,
    pub ty: Ty,
    pub name: String,
    pub semantic: Option<Semantic>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub(crate) struct Attr {
    pub name: String,
    pub args: Vec<i64>,
    pub str_args: Vec<String>,
    pub float_args: Vec<f32>,
    pub _span: Span,
}

#[derive(Debug, Clone)]
pub(crate) struct FunctionDecl {
    pub attrs: Vec<Attr>,
    pub ret_ty: Ty,
    pub name: String,
    pub params: Vec<ParamDecl>,
    pub ret_semantic: Option<Semantic>,
    pub body: Vec<Stmt>,
    pub is_const_method: bool,
    pub is_static_method: bool,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub(crate) enum TopDecl {
    Struct(StructDecl),
    CBuffer(CBufferDecl),
    Resource(ResourceDecl),
    GlobalVar(GlobalVarDecl),
    Function(FunctionDecl),
}

#[derive(Debug, Clone)]
pub(crate) struct TranslationUnit {
    pub decls: Vec<TopDecl>,
}

#[derive(Debug, Clone)]
pub(crate) struct VarInitItem {
    pub name: String,
    pub array_len: Option<usize>,
    pub inner_dims: Vec<usize>,
    pub init: Option<Expr>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub(crate) enum ForInit {
    VarDecl { ty: Ty, items: Vec<VarInitItem> },
    Expr(Expr),
    Empty,
}

#[derive(Debug, Clone)]
pub(crate) enum Stmt {
    Block(Vec<Stmt>),
    VarDecl {
        ty: Ty,
        items: Vec<VarInitItem>,
    },
    Expr(Expr),
    If {
        cond: Expr,
        then_br: Box<Stmt>,
        else_br: Option<Box<Stmt>>,
        span: Span,
    },
    For {
        unroll: bool,
        init: ForInit,
        cond: Option<Expr>,
        step: Option<Expr>,
        body: Box<Stmt>,
        span: Span,
    },
    While {
        unroll: bool,
        cond: Expr,
        body: Box<Stmt>,
        span: Span,
    },
    DoWhile {
        body: Box<Stmt>,
        cond: Expr,
        span: Span,
    },
    Switch {
        expr: Expr,
        cases: Vec<(Option<i64>, Vec<Stmt>)>,
        span: Span,
    },
    Break(#[allow(dead_code)] Span),
    Continue(#[allow(dead_code)] Span),
    Discard(#[allow(dead_code)] Span),
    Return(Option<Expr>, Span),
    Empty,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnaryOp {
    Neg,
    Pos,
    LogNot,
    BitNot,
    PreInc,
    PreDec,
    PostInc,
    PostDec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BinaryOp {
    Mul,
    Div,
    Rem,
    Add,
    Sub,
    Shl,
    Shr,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    BitAnd,
    BitXor,
    BitOr,
    LogAnd,
    LogOr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    And,
    Or,
    Xor,
    Shl,
    Shr,
}

#[derive(Debug, Clone)]
pub(crate) enum ExprKind {
    BoolLit(bool),
    IntLit(i64),
    UintLit(u64),
    Int64Lit(i64),
    Uint64Lit(u64),
    FloatLit(f32),
    Ident(String),
    InitList(Vec<Expr>),
    Cast(Ty, Box<Expr>),
    Construct(Ty, Vec<Expr>),
    Call(String, Vec<Expr>),
    MethodCall(Box<Expr>, String, Vec<Expr>),
    TemplatedMethodCall(Box<Expr>, String, Ty, Vec<Expr>),
    Member(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Assign(AssignOp, Box<Expr>, Box<Expr>),
    Comma(Vec<Expr>),
}

#[derive(Debug, Clone)]
pub(crate) struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

impl Expr {
    pub const fn new(kind: ExprKind, span: Span) -> Self {
        Self { kind, span }
    }
}
