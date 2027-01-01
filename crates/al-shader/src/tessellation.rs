//! Pure-Rust SM5 Hull (`hs_5_0`) & Domain (`ds_5_0`) tessellation metadata parser,
//! SPIR-V `ExecutionMode` lowering, and pass-through HS/DS SPIR-V 1.5 generator.
//!
//! Covers:
//! - SM5 `dcl_tessellator_domain` (`isoline`, `tri`, `quad`)
//! - SM5 `dcl_tessellator_partitioning` (`integer`, `pow2`, `fractional_odd`, `fractional_even`)
//! - SM5 `dcl_tessellator_output_primitive` (`point`, `line`, `triangle_cw`, `triangle_ccw`)
//! - SM5 `dcl_input_control_point_count` & `dcl_output_control_point_count` (`1..=32`)
//! - SM5 `dcl_hs_max_tessfactor` (clamped to hardware `[1.0, 64.0]`)
//! - SM5 `dcl_hs_fork_phase_instance_count` / `dcl_hs_join_phase_instance_count`
//! - SM5 `hs_decls` / `hs_control_point_phase` / `hs_fork_phase` / `hs_join_phase` phase scanning
//! - SPIR-V 1.5 `Capability Tessellation`, `TessellationControl` / `TessellationEvaluation`
//!   `ExecutionModel`, `ExecutionMode` mapping, built-ins, `Decoration Patch`, and pass-through
//!   module generation validated by `crate::spirv::validate_spirv`.

use crate::dxbc::{
    build_dxbc_container, encode_dxbc_signature_chunk, parse_dxbc_container, parse_sm5_program,
    DxbcContainer, DxbcProgramStage, Sm5Instruction, Sm5Opcode, Sm5Program, Sm5RegType,
};
use crate::spirv::{validate_spirv, SpirvCompileResult, SPIRV_MAGIC, SPIRV_VERSION_1_5};
use al_core::AlError;
use std::collections::{BTreeMap, BTreeSet};

/// Minimum control points allowed per SM5 / Vulkan tessellation patch.
pub const MIN_CONTROL_POINT_COUNT: u32 = 1;
/// Maximum control points allowed per SM5 / Vulkan tessellation patch.
pub const MAX_CONTROL_POINT_COUNT: u32 = 32;
/// Minimum declared hardware tessellation factor.
pub const MIN_TESS_FACTOR: f32 = 1.0;
/// Maximum hardware tessellation factor in SM5 / Vulkan (`64.0`).
pub const MAX_TESS_FACTOR: f32 = 64.0;
/// Maximum pass-through vertex attribute locations supported in generated HS/DS SPIR-V.
pub const MAX_PASSTHROUGH_VERTEX_ATTR_LOCATIONS: u32 = 32;

// SM5 bytecode opcode numbers (`d3d11TokenizedProgramFormat.hpp`).
const SM5_RAW_HS_DECLS: u16 = 0x71;
const SM5_RAW_HS_CONTROL_POINT_PHASE: u16 = 0x72;
const SM5_RAW_HS_FORK_PHASE: u16 = 0x73;
const SM5_RAW_HS_JOIN_PHASE: u16 = 0x74;
const SM5_RAW_DCL_INPUT_CONTROL_POINT_COUNT: u16 = 0x93;
const SM5_RAW_DCL_OUTPUT_CONTROL_POINT_COUNT: u16 = 0x94;
const SM5_RAW_DCL_TESS_DOMAIN: u16 = 0x95;
const SM5_RAW_DCL_TESS_PARTITIONING: u16 = 0x96;
const SM5_RAW_DCL_TESS_OUTPUT_PRIMITIVE: u16 = 0x97;
const SM5_RAW_DCL_HS_MAX_TESSFACTOR: u16 = 0x98;
const SM5_RAW_DCL_HS_FORK_PHASE_INSTANCE_COUNT: u16 = 0x99;
const SM5_RAW_DCL_HS_JOIN_PHASE_INSTANCE_COUNT: u16 = 0x9A;

// SM5 `OpcodeToken0` packed declaration bitfields.
const SM5_CONTROL_POINT_COUNT_SHIFT: u32 = 11;
const SM5_CONTROL_POINT_COUNT_MASK: u32 = 0x3F;
const SM5_TESS_DOMAIN_SHIFT: u32 = 11;
const SM5_TESS_DOMAIN_MASK: u32 = 0x3;
const SM5_TESS_PARTITIONING_SHIFT: u32 = 11;
const SM5_TESS_PARTITIONING_MASK: u32 = 0x7;
const SM5_TESS_OUTPUT_PRIMITIVE_SHIFT: u32 = 11;
const SM5_TESS_OUTPUT_PRIMITIVE_MASK: u32 = 0x7;

// ISGN/OSGN `D3D_NAME` values (d3dcommon.h) for tessellation factor semantics.
const D3D_NAME_FINAL_QUAD_EDGE_TESSFACTOR: u32 = 11;
const D3D_NAME_FINAL_QUAD_INSIDE_TESSFACTOR: u32 = 12;
const D3D_NAME_FINAL_TRI_EDGE_TESSFACTOR: u32 = 13;
const D3D_NAME_FINAL_TRI_INSIDE_TESSFACTOR: u32 = 14;
const D3D_NAME_FINAL_LINE_DETAIL_TESSFACTOR: u32 = 15;
const D3D_NAME_FINAL_LINE_DENSITY_TESSFACTOR: u32 = 16;

// SHEX `D3D10_SB_NAME` values (D3D12TokenizedProgramFormat.hpp) for `dcl_input_siv`/`dcl_output_siv`.
const D3D11_SB_NAME_FINAL_QUAD_U_EQ_0_EDGE_TESSFACTOR: u32 = 11;
const D3D11_SB_NAME_FINAL_QUAD_V_EQ_0_EDGE_TESSFACTOR: u32 = 12;
const D3D11_SB_NAME_FINAL_QUAD_U_EQ_1_EDGE_TESSFACTOR: u32 = 13;
const D3D11_SB_NAME_FINAL_QUAD_V_EQ_1_EDGE_TESSFACTOR: u32 = 14;
const D3D11_SB_NAME_FINAL_QUAD_U_INSIDE_TESSFACTOR: u32 = 15;
const D3D11_SB_NAME_FINAL_QUAD_V_INSIDE_TESSFACTOR: u32 = 16;
const D3D11_SB_NAME_FINAL_TRI_U_EQ_0_EDGE_TESSFACTOR: u32 = 17;
const D3D11_SB_NAME_FINAL_TRI_V_EQ_0_EDGE_TESSFACTOR: u32 = 18;
const D3D11_SB_NAME_FINAL_TRI_W_EQ_0_EDGE_TESSFACTOR: u32 = 19;
const D3D11_SB_NAME_FINAL_TRI_INSIDE_TESSFACTOR: u32 = 20;
const D3D11_SB_NAME_FINAL_LINE_DETAIL_TESSFACTOR: u32 = 21;
const D3D11_SB_NAME_FINAL_LINE_DENSITY_TESSFACTOR: u32 = 22;

// SM5 `D3D11_SB_OPERAND_TYPE` register file numbers.
const SM5_REG_INPUT_PRIMITIVE_ID: u8 = 11;
const SM5_REG_OUTPUT_CONTROL_POINT_ID: u8 = 22;
const SM5_REG_INPUT_FORK_INSTANCE_ID: u8 = 23;
const SM5_REG_INPUT_JOIN_INSTANCE_ID: u8 = 24;
const SM5_REG_INPUT_CONTROL_POINT: u8 = 25;
const SM5_REG_INPUT_PATCH_CONSTANT: u8 = 27;
const SM5_REG_INPUT_DOMAIN_POINT: u8 = 28;

// SPIR-V 1.5 opcodes (`spirv.core.grammar.json`).
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_F_ADD: u16 = 129;
const OP_F_SUB: u16 = 131;
const OP_F_MUL: u16 = 133;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_U_LESS_THAN: u16 = 176;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

// SPIR-V capabilities, execution models, execution modes, storage classes, decorations, built-ins.
/// SPIR-V `OpCapability Shader` (`1`).
pub const CAP_SHADER: u32 = 1;
/// SPIR-V `OpCapability Tessellation` (`3`).
pub const CAP_TESSELLATION: u32 = 3;

/// SPIR-V `ExecutionModel TessellationControl` (`1`), corresponding to SM5 Hull Shader.
pub const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
/// SPIR-V `ExecutionModel TessellationEvaluation` (`2`), corresponding to SM5 Domain Shader.
pub const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;

/// SPIR-V `ExecutionMode SpacingEqual` (`1`).
pub const EXEC_MODE_SPACING_EQUAL: u32 = 1;
/// SPIR-V `ExecutionMode SpacingFractionalEven` (`2`).
pub const EXEC_MODE_SPACING_FRACTIONAL_EVEN: u32 = 2;
/// SPIR-V `ExecutionMode SpacingFractionalOdd` (`3`).
pub const EXEC_MODE_SPACING_FRACTIONAL_ODD: u32 = 3;
/// SPIR-V `ExecutionMode VertexOrderCw` (`4`).
pub const EXEC_MODE_VERTEX_ORDER_CW: u32 = 4;
/// SPIR-V `ExecutionMode VertexOrderCcw` (`5`).
pub const EXEC_MODE_VERTEX_ORDER_CCW: u32 = 5;
/// SPIR-V `ExecutionMode PointMode` (`10`).
pub const EXEC_MODE_POINT_MODE: u32 = 10;
/// SPIR-V `ExecutionMode Triangles` (`22`).
pub const EXEC_MODE_TRIANGLES: u32 = 22;
/// SPIR-V `ExecutionMode Quads` (`24`).
pub const EXEC_MODE_QUADS: u32 = 24;
/// SPIR-V `ExecutionMode Isolines` (`25`).
pub const EXEC_MODE_ISOLINES: u32 = 25;
/// SPIR-V `ExecutionMode OutputVertices` (`26`).
pub const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;

/// SPIR-V `Decoration Block` (`2`).
pub const DEC_BLOCK: u32 = 2;
/// SPIR-V `Decoration BuiltIn` (`11`).
pub const DEC_BUILTIN: u32 = 11;
/// SPIR-V `Decoration Patch` (`15`).
pub const DEC_PATCH: u32 = 15;
/// SPIR-V `Decoration Location` (`30`).
pub const DEC_LOCATION: u32 = 30;

/// SPIR-V `BuiltIn Position` (`0`).
pub const BUILTIN_POSITION: u32 = 0;
/// SPIR-V `BuiltIn PrimitiveId` (`7`).
pub const BUILTIN_PRIMITIVE_ID: u32 = 7;
/// SPIR-V `BuiltIn InvocationId` (`8`).
pub const BUILTIN_INVOCATION_ID: u32 = 8;
/// SPIR-V `BuiltIn TessLevelOuter` (`11`).
pub const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
/// SPIR-V `BuiltIn TessLevelInner` (`12`).
pub const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
/// SPIR-V `BuiltIn TessCoord` (`13`).
pub const BUILTIN_TESS_COORD: u32 = 13;
/// SPIR-V `BuiltIn PatchVertices` (`14`).
pub const BUILTIN_PATCH_VERTICES: u32 = 14;

const GENERATOR_ID_AL_SHADER: u32 = 0x5258_5331;
// Encodes SPIR-V AddressingModel::Logical (0) for OpMemoryModel.
const MEMORY_MODEL_LOGICAL: u32 = 0;
const MEMORY_MODEL_GLSL450: u32 = 1;

/// SM5 tessellator domain (`dcl_tessellator_domain`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TessellatorDomain {
    Isoline,
    Tri,
    Quad,
}

impl TessellatorDomain {
    /// Decodes a raw `D3D11_SB_TESSELLATOR_DOMAIN` value (`1..=3`).
    pub fn from_sm5_raw(raw: u32) -> Result<Self, AlError> {
        match raw {
            1 => Ok(Self::Isoline),
            2 => Ok(Self::Tri),
            3 => Ok(Self::Quad),
            other => Err(AlError::parse(
                "shader::tessellation",
                format!("unsupported SM5 tessellator domain {other}"),
            )),
        }
    }

    /// Encodes the raw `D3D11_SB_TESSELLATOR_DOMAIN` value.
    #[must_use]
    pub const fn to_sm5_raw(self) -> u32 {
        match self {
            Self::Isoline => 1,
            Self::Tri => 2,
            Self::Quad => 3,
        }
    }

    /// Returns the active number of outer tessellation factors for this domain.
    #[must_use]
    pub const fn outer_tess_factor_count(self) -> usize {
        match self {
            Self::Isoline => 2,
            Self::Tri => 3,
            Self::Quad => 4,
        }
    }

    /// Returns the active number of inner tessellation factors for this domain.
    #[must_use]
    pub const fn inner_tess_factor_count(self) -> usize {
        match self {
            Self::Isoline => 0,
            Self::Tri => 1,
            Self::Quad => 2,
        }
    }

    /// Default patch control point count when an input count is not explicitly overridden.
    #[must_use]
    pub const fn default_control_point_count(self) -> u32 {
        match self {
            Self::Isoline => 2,
            Self::Tri => 3,
            Self::Quad => 4,
        }
    }

    /// Maps the domain to its SPIR-V `OpExecutionMode`.
    #[must_use]
    pub const fn to_spirv_mode(self) -> SpirvTessExecutionMode {
        match self {
            Self::Isoline => SpirvTessExecutionMode::Isolines,
            Self::Tri => SpirvTessExecutionMode::Triangles,
            Self::Quad => SpirvTessExecutionMode::Quads,
        }
    }
}

/// SM5 tessellator partitioning scheme (`dcl_tessellator_partitioning`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TessellatorPartitioning {
    Integer,
    Pow2,
    FractionalOdd,
    FractionalEven,
}

impl TessellatorPartitioning {
    /// Decodes a raw `D3D11_SB_TESSELLATOR_PARTITIONING` value (`1..=4`).
    pub fn from_sm5_raw(raw: u32) -> Result<Self, AlError> {
        match raw {
            1 => Ok(Self::Integer),
            2 => Ok(Self::Pow2),
            3 => Ok(Self::FractionalOdd),
            4 => Ok(Self::FractionalEven),
            other => Err(AlError::parse(
                "shader::tessellation",
                format!("unsupported SM5 tessellator partitioning {other}"),
            )),
        }
    }

    /// Encodes the raw `D3D11_SB_TESSELLATOR_PARTITIONING` value.
    #[must_use]
    pub const fn to_sm5_raw(self) -> u32 {
        match self {
            Self::Integer => 1,
            Self::Pow2 => 2,
            Self::FractionalOdd => 3,
            Self::FractionalEven => 4,
        }
    }

    /// Maps SM5 partitioning to its SPIR-V spacing `OpExecutionMode`.
    ///
    /// Note: SPIR-V has no separate power-of-two spacing mode; `Pow2` lowers to `SpacingEqual`.
    #[must_use]
    pub const fn to_spirv_mode(self) -> SpirvTessExecutionMode {
        match self {
            Self::Integer | Self::Pow2 => SpirvTessExecutionMode::SpacingEqual,
            Self::FractionalOdd => SpirvTessExecutionMode::SpacingFractionalOdd,
            Self::FractionalEven => SpirvTessExecutionMode::SpacingFractionalEven,
        }
    }
}

/// SM5 tessellator output primitive (`dcl_tessellator_output_primitive`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TessellatorOutputPrimitive {
    Point,
    Line,
    TriangleCw,
    TriangleCcw,
}

impl TessellatorOutputPrimitive {
    /// Decodes a raw `D3D11_SB_TESSELLATOR_OUTPUT_PRIMITIVE` value (`1..=4`).
    pub fn from_sm5_raw(raw: u32) -> Result<Self, AlError> {
        match raw {
            1 => Ok(Self::Point),
            2 => Ok(Self::Line),
            3 => Ok(Self::TriangleCw),
            4 => Ok(Self::TriangleCcw),
            other => Err(AlError::parse(
                "shader::tessellation",
                format!("unsupported SM5 tessellator output primitive {other}"),
            )),
        }
    }

    /// Encodes the raw `D3D11_SB_TESSELLATOR_OUTPUT_PRIMITIVE` value.
    #[must_use]
    pub const fn to_sm5_raw(self) -> u32 {
        match self {
            Self::Point => 1,
            Self::Line => 2,
            Self::TriangleCw => 3,
            Self::TriangleCcw => 4,
        }
    }

    /// Returns whether `self` is valid for the given `domain` under SM5 / Vulkan rules.
    #[must_use]
    pub const fn is_compatible_with(self, domain: TessellatorDomain) -> bool {
        match domain {
            TessellatorDomain::Isoline => matches!(self, Self::Point | Self::Line),
            TessellatorDomain::Tri | TessellatorDomain::Quad => {
                matches!(self, Self::Point | Self::TriangleCw | Self::TriangleCcw)
            }
        }
    }

    /// Maps output primitive to SPIR-V `OpExecutionMode` (`None` for `Line` on `Isolines`).
    #[must_use]
    pub const fn to_spirv_mode(self) -> Option<SpirvTessExecutionMode> {
        match self {
            Self::Point => Some(SpirvTessExecutionMode::PointMode),
            Self::Line => None,
            Self::TriangleCw => Some(SpirvTessExecutionMode::VertexOrderCw),
            Self::TriangleCcw => Some(SpirvTessExecutionMode::VertexOrderCcw),
        }
    }
}

/// SM5 system-value semantic kinds used for hull-to-tessellator tessellation factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sm5TessFactorSemantic {
    FinalQuadEdge,
    FinalQuadInside,
    FinalTriEdge,
    FinalTriInside,
    FinalLineDetail,
    FinalLineDensity,
}

impl Sm5TessFactorSemantic {
    /// Decodes a `D3D_NAME` / `D3D10_SB_NAME` scalar argument if it is a tessellation factor.
    #[must_use]
    pub const fn from_d3d_name(raw: u32) -> Option<Self> {
        match raw {
            D3D_NAME_FINAL_QUAD_EDGE_TESSFACTOR => Some(Self::FinalQuadEdge),
            D3D_NAME_FINAL_QUAD_INSIDE_TESSFACTOR => Some(Self::FinalQuadInside),
            D3D_NAME_FINAL_TRI_EDGE_TESSFACTOR => Some(Self::FinalTriEdge),
            D3D_NAME_FINAL_TRI_INSIDE_TESSFACTOR => Some(Self::FinalTriInside),
            D3D_NAME_FINAL_LINE_DETAIL_TESSFACTOR => Some(Self::FinalLineDetail),
            D3D_NAME_FINAL_LINE_DENSITY_TESSFACTOR => Some(Self::FinalLineDensity),
            _ => None,
        }
    }

    /// Encodes back into `D3D_NAME` / `D3D10_SB_NAME`.
    #[must_use]
    pub const fn to_d3d_name(self) -> u32 {
        match self {
            Self::FinalQuadEdge => D3D_NAME_FINAL_QUAD_EDGE_TESSFACTOR,
            Self::FinalQuadInside => D3D_NAME_FINAL_QUAD_INSIDE_TESSFACTOR,
            Self::FinalTriEdge => D3D_NAME_FINAL_TRI_EDGE_TESSFACTOR,
            Self::FinalTriInside => D3D_NAME_FINAL_TRI_INSIDE_TESSFACTOR,
            Self::FinalLineDetail => D3D_NAME_FINAL_LINE_DETAIL_TESSFACTOR,
            Self::FinalLineDensity => D3D_NAME_FINAL_LINE_DENSITY_TESSFACTOR,
        }
    }

    /// Parses a `SHEX` `D3D10_SB_NAME` token (`11..=22`) into a tessellation factor semantic.
    #[must_use]
    pub const fn from_sb_name(raw: u32) -> Option<Self> {
        match raw {
            D3D11_SB_NAME_FINAL_QUAD_U_EQ_0_EDGE_TESSFACTOR
            | D3D11_SB_NAME_FINAL_QUAD_V_EQ_0_EDGE_TESSFACTOR
            | D3D11_SB_NAME_FINAL_QUAD_U_EQ_1_EDGE_TESSFACTOR
            | D3D11_SB_NAME_FINAL_QUAD_V_EQ_1_EDGE_TESSFACTOR => Some(Self::FinalQuadEdge),
            D3D11_SB_NAME_FINAL_QUAD_U_INSIDE_TESSFACTOR
            | D3D11_SB_NAME_FINAL_QUAD_V_INSIDE_TESSFACTOR => Some(Self::FinalQuadInside),
            D3D11_SB_NAME_FINAL_TRI_U_EQ_0_EDGE_TESSFACTOR
            | D3D11_SB_NAME_FINAL_TRI_V_EQ_0_EDGE_TESSFACTOR
            | D3D11_SB_NAME_FINAL_TRI_W_EQ_0_EDGE_TESSFACTOR => Some(Self::FinalTriEdge),
            D3D11_SB_NAME_FINAL_TRI_INSIDE_TESSFACTOR => Some(Self::FinalTriInside),
            D3D11_SB_NAME_FINAL_LINE_DETAIL_TESSFACTOR => Some(Self::FinalLineDetail),
            D3D11_SB_NAME_FINAL_LINE_DENSITY_TESSFACTOR => Some(Self::FinalLineDensity),
            _ => None,
        }
    }

    /// Encodes the representative `SHEX` `D3D10_SB_NAME` token for `dcl_input_siv`/`dcl_output_siv`.
    #[must_use]
    pub const fn to_sb_name(self) -> u32 {
        match self {
            Self::FinalQuadEdge => D3D11_SB_NAME_FINAL_QUAD_U_EQ_0_EDGE_TESSFACTOR,
            Self::FinalQuadInside => D3D11_SB_NAME_FINAL_QUAD_U_INSIDE_TESSFACTOR,
            Self::FinalTriEdge => D3D11_SB_NAME_FINAL_TRI_U_EQ_0_EDGE_TESSFACTOR,
            Self::FinalTriInside => D3D11_SB_NAME_FINAL_TRI_INSIDE_TESSFACTOR,
            Self::FinalLineDetail => D3D11_SB_NAME_FINAL_LINE_DETAIL_TESSFACTOR,
            Self::FinalLineDensity => D3D11_SB_NAME_FINAL_LINE_DENSITY_TESSFACTOR,
        }
    }
}

/// SM5 Hull Shader phase section marker kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HsPhaseKind {
    Decls,
    ControlPoint,
    Fork,
    Join,
}

/// Scanned Hull Shader phase span inside an SM5 `hs_5_0` instruction stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HsPhaseInfo {
    pub kind: HsPhaseKind,
    pub marker_instruction_index: usize,
    pub instruction_start: usize,
    pub instruction_end: usize,
    pub instance_count: Option<u32>,
    pub has_ret: bool,
}

/// Parsed metadata for an SM5 Hull Shader (`hs_5_0`).
#[derive(Debug, Clone, PartialEq)]
pub struct HullShaderMetadata {
    pub input_control_point_count: u32,
    pub output_control_point_count: u32,
    pub domain: TessellatorDomain,
    pub partitioning: TessellatorPartitioning,
    pub output_primitive: TessellatorOutputPrimitive,
    pub raw_max_tessfactor: Option<f32>,
    pub max_tessfactor: f32,
    pub phases: Vec<HsPhaseInfo>,
    pub fork_phase_instance_counts: Vec<u32>,
    pub join_phase_instance_counts: Vec<u32>,
    pub output_tess_factor_semantics: Vec<Sm5TessFactorSemantic>,
    pub reads_output_control_point_id: bool,
    pub reads_fork_instance_id: bool,
    pub reads_join_instance_id: bool,
}

/// Parsed metadata for an SM5 Domain Shader (`ds_5_0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DomainShaderMetadata {
    pub domain: TessellatorDomain,
    pub input_control_point_count: Option<u32>,
    pub partitioning_override: Option<TessellatorPartitioning>,
    pub output_primitive_override: Option<TessellatorOutputPrimitive>,
    pub input_tess_factor_semantics: Vec<Sm5TessFactorSemantic>,
    pub reads_domain_point: bool,
    pub reads_primitive_id: bool,
    pub reads_patch_constants: bool,
}

/// SPIR-V `OpExecutionMode` value lowered from SM5 tessellation metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpirvTessExecutionMode {
    OutputVertices(u32),
    Triangles,
    Quads,
    Isolines,
    SpacingEqual,
    SpacingFractionalEven,
    SpacingFractionalOdd,
    VertexOrderCw,
    VertexOrderCcw,
    PointMode,
}

impl SpirvTessExecutionMode {
    /// Returns the SPIR-V `ExecutionMode` numeric enumerant.
    #[must_use]
    pub const fn spirv_mode_word(self) -> u32 {
        match self {
            Self::OutputVertices(_) => EXEC_MODE_OUTPUT_VERTICES,
            Self::Triangles => EXEC_MODE_TRIANGLES,
            Self::Quads => EXEC_MODE_QUADS,
            Self::Isolines => EXEC_MODE_ISOLINES,
            Self::SpacingEqual => EXEC_MODE_SPACING_EQUAL,
            Self::SpacingFractionalEven => EXEC_MODE_SPACING_FRACTIONAL_EVEN,
            Self::SpacingFractionalOdd => EXEC_MODE_SPACING_FRACTIONAL_ODD,
            Self::VertexOrderCw => EXEC_MODE_VERTEX_ORDER_CW,
            Self::VertexOrderCcw => EXEC_MODE_VERTEX_ORDER_CCW,
            Self::PointMode => EXEC_MODE_POINT_MODE,
        }
    }

    /// Encodes a complete SPIR-V `OpExecutionMode` instruction word sequence for `entry_point_id`.
    #[must_use]
    pub fn encode_op_execution_mode(self, entry_point_id: u32) -> Vec<u32> {
        match self {
            Self::OutputVertices(count) => vec![
                (4u32 << 16) | u32::from(OP_EXECUTION_MODE),
                entry_point_id,
                EXEC_MODE_OUTPUT_VERTICES,
                count,
            ],
            _ => vec![
                (3u32 << 16) | u32::from(OP_EXECUTION_MODE),
                entry_point_id,
                self.spirv_mode_word(),
            ],
        }
    }
}

/// Configuration for generating paired pass-through HS & DS SPIR-V 1.5 shaders.
#[derive(Debug, Clone, PartialEq)]
pub struct TessellationPassthroughConfig {
    pub domain: TessellatorDomain,
    pub partitioning: TessellatorPartitioning,
    pub output_primitive: TessellatorOutputPrimitive,
    pub input_control_point_count: u32,
    pub output_control_point_count: u32,
    pub max_tessfactor: f32,
    pub default_outer_tess_level: [f32; 4],
    pub default_inner_tess_level: [f32; 2],
    pub passthrough_vertex_attr_locations: u32,
    pub emit_patch_constant_user_output: bool,
}

impl TessellationPassthroughConfig {
    /// Builds a validated configuration from parsed HS metadata and optional paired DS metadata.
    pub fn from_metadata(
        hs: &HullShaderMetadata,
        ds: Option<&DomainShaderMetadata>,
    ) -> Result<Self, AlError> {
        validate_hs_metadata_fields(hs)?;
        if let Some(domain_meta) = ds {
            validate_hs_ds_pair(hs, domain_meta)?;
        }
        let max_tf = clamp_max_tessfactor(hs.max_tessfactor);
        Ok(Self {
            domain: hs.domain,
            partitioning: hs.partitioning,
            output_primitive: hs.output_primitive,
            input_control_point_count: hs.input_control_point_count,
            output_control_point_count: hs.output_control_point_count,
            max_tessfactor: max_tf,
            default_outer_tess_level: [1.0; 4],
            default_inner_tess_level: [1.0; 2],
            passthrough_vertex_attr_locations: 0,
            emit_patch_constant_user_output: false,
        })
    }

    /// Validates domain, control point counts, tessellation factor clamping, and compatibility.
    pub fn validate(&self) -> Result<(), AlError> {
        validate_control_point_count(self.input_control_point_count, "input")?;
        validate_control_point_count(self.output_control_point_count, "output")?;
        if !self.output_primitive.is_compatible_with(self.domain) {
            return Err(AlError::invalid_input(
                "shader::tessellation",
                format!(
                    "output primitive {:?} is incompatible with domain {:?}",
                    self.output_primitive, self.domain
                ),
            ));
        }
        if !self.max_tessfactor.is_finite()
            || self.max_tessfactor < MIN_TESS_FACTOR
            || self.max_tessfactor > MAX_TESS_FACTOR
        {
            return Err(AlError::invalid_input(
                "shader::tessellation",
                format!(
                    "clamped max_tessfactor {} out of [{MIN_TESS_FACTOR}, {MAX_TESS_FACTOR}]",
                    self.max_tessfactor
                ),
            ));
        }
        if self.passthrough_vertex_attr_locations > MAX_PASSTHROUGH_VERTEX_ATTR_LOCATIONS {
            return Err(AlError::invalid_input(
                "shader::tessellation",
                format!(
                    "passthrough_vertex_attr_locations {} exceeds limit {MAX_PASSTHROUGH_VERTEX_ATTR_LOCATIONS}",
                    self.passthrough_vertex_attr_locations
                ),
            ));
        }
        Ok(())
    }
}

/// Structural tessellation validation report produced by [`validate_tessellation_spirv`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TessellationSpirvReport {
    pub execution_model: u32,
    pub has_tessellation_capability: bool,
    pub execution_modes: Vec<SpirvTessExecutionMode>,
    pub output_vertices: Option<u32>,
    pub domain_mode: Option<SpirvTessExecutionMode>,
    pub spacing_mode: Option<SpirvTessExecutionMode>,
    pub primitive_mode: Option<SpirvTessExecutionMode>,
    pub builtins_used: BTreeSet<u32>,
    pub patched_var_ids: BTreeSet<u32>,
}

/// Synthetic SM5 Hull Shader specification for building test/reference `hs_5_0` bytecode.
#[derive(Debug, Clone, PartialEq)]
pub struct Sm5HullSpec {
    pub input_control_point_count: u32,
    pub output_control_point_count: u32,
    pub domain: TessellatorDomain,
    pub partitioning: TessellatorPartitioning,
    pub output_primitive: TessellatorOutputPrimitive,
    pub max_tessfactor: Option<f32>,
    pub include_control_point_phase: bool,
    pub fork_phase_instance_counts: Vec<Option<u32>>,
    pub join_phase_instance_counts: Vec<Option<u32>>,
}

/// Synthetic SM5 Domain Shader specification for building test/reference `ds_5_0` bytecode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sm5DomainSpec {
    pub domain: TessellatorDomain,
    pub input_control_point_count: Option<u32>,
    pub emit_tess_factor_siv_input: bool,
}

/// Clamps an SM5 `dcl_hs_max_tessfactor` float to the hardware range `[1.0, 64.0]`.
#[must_use]
pub fn clamp_max_tessfactor(raw: f32) -> f32 {
    if raw.is_nan() {
        return MIN_TESS_FACTOR;
    }
    if raw == f32::INFINITY {
        return MAX_TESS_FACTOR;
    }
    if raw == f32::NEG_INFINITY {
        return MIN_TESS_FACTOR;
    }
    raw.clamp(MIN_TESS_FACTOR, MAX_TESS_FACTOR)
}

/// Validates that a patch control-point count is within `[1, 32]`.
pub fn validate_control_point_count(count: u32, role: &str) -> Result<u32, AlError> {
    if (MIN_CONTROL_POINT_COUNT..=MAX_CONTROL_POINT_COUNT).contains(&count) {
        Ok(count)
    } else {
        Err(AlError::parse(
            "shader::tessellation",
            format!(
                "{role} control point count {count} out of range [{MIN_CONTROL_POINT_COUNT}, {MAX_CONTROL_POINT_COUNT}]"
            ),
        ))
    }
}

fn raw_opcode_of(insn: &Sm5Instruction) -> u16 {
    let tok = insn.raw_words.first().copied().unwrap_or(0);
    (tok & 0x7FF) as u16
}

fn hs_phase_kind(insn: &Sm5Instruction) -> Option<HsPhaseKind> {
    match insn.opcode {
        Sm5Opcode::HsDecls => Some(HsPhaseKind::Decls),
        Sm5Opcode::HsControlPointPhase => Some(HsPhaseKind::ControlPoint),
        Sm5Opcode::HsForkPhase => Some(HsPhaseKind::Fork),
        Sm5Opcode::HsJoinPhase => Some(HsPhaseKind::Join),
        _ => match raw_opcode_of(insn) {
            SM5_RAW_HS_DECLS => Some(HsPhaseKind::Decls),
            SM5_RAW_HS_CONTROL_POINT_PHASE => Some(HsPhaseKind::ControlPoint),
            SM5_RAW_HS_FORK_PHASE => Some(HsPhaseKind::Fork),
            SM5_RAW_HS_JOIN_PHASE => Some(HsPhaseKind::Join),
            _ => None,
        },
    }
}

fn is_fork_instance_count_insn(insn: &Sm5Instruction) -> bool {
    insn.opcode == Sm5Opcode::DclHsForkPhaseInstanceCount
        || raw_opcode_of(insn) == SM5_RAW_DCL_HS_FORK_PHASE_INSTANCE_COUNT
}

fn is_join_instance_count_insn(insn: &Sm5Instruction) -> bool {
    insn.opcode == Sm5Opcode::DclHsJoinPhaseInstanceCount
        || raw_opcode_of(insn) == SM5_RAW_DCL_HS_JOIN_PHASE_INSTANCE_COUNT
}

fn extract_scalar_arg_u32(insn: &Sm5Instruction) -> Option<u32> {
    insn.scalar_args
        .first()
        .copied()
        .or_else(|| insn.raw_words.get(1).copied())
}

fn reg_raw_of(reg_type: Sm5RegType) -> u8 {
    match reg_type {
        Sm5RegType::InputPrimitiveId => SM5_REG_INPUT_PRIMITIVE_ID,
        Sm5RegType::OutputControlPointId => SM5_REG_OUTPUT_CONTROL_POINT_ID,
        Sm5RegType::InputForkInstanceId => SM5_REG_INPUT_FORK_INSTANCE_ID,
        Sm5RegType::InputJoinInstanceId => SM5_REG_INPUT_JOIN_INSTANCE_ID,
        Sm5RegType::InputControlPoint => SM5_REG_INPUT_CONTROL_POINT,
        Sm5RegType::InputPatchConstant => SM5_REG_INPUT_PATCH_CONSTANT,
        Sm5RegType::InputDomainPoint => SM5_REG_INPUT_DOMAIN_POINT,
        Sm5RegType::Other(raw) => raw,
        _ => 0xFF,
    }
}

/// Scans SM5 Hull Shader (`hs_5_0`) phase markers (`hs_decls`, `hs_control_point_phase`,
/// `hs_fork_phase`, `hs_join_phase`) and validates ordering and phase-local instance counts.
pub fn scan_hs_phases(program: &Sm5Program) -> Result<Vec<HsPhaseInfo>, AlError> {
    if program.stage != DxbcProgramStage::Hull {
        return Err(AlError::invalid_input(
            "shader::tessellation",
            format!(
                "scan_hs_phases requires Hull stage, got {:?}",
                program.stage
            ),
        ));
    }

    let markers: Vec<(usize, HsPhaseKind)> = program
        .instructions
        .iter()
        .enumerate()
        .filter_map(|(idx, insn)| hs_phase_kind(insn).map(|k| (idx, k)))
        .collect();

    if markers.is_empty() {
        return Err(AlError::parse(
            "shader::tessellation",
            "hs_5_0 program has no HS phase marker instructions",
        ));
    }

    let mut seen_decls = false;
    let mut seen_cp = false;
    let mut seen_fork_or_join = false;
    let mut seen_join = false;
    let mut phases = Vec::with_capacity(markers.len());

    for (pos, &(marker_idx, kind)) in markers.iter().enumerate() {
        match kind {
            HsPhaseKind::Decls => {
                if seen_decls || seen_cp || seen_fork_or_join || pos != 0 {
                    return Err(AlError::parse(
                        "shader::tessellation",
                        "hs_decls must appear at most once before all execution phases",
                    ));
                }
                seen_decls = true;
            }
            HsPhaseKind::ControlPoint => {
                if seen_cp || seen_fork_or_join {
                    return Err(AlError::parse(
                        "shader::tessellation",
                        "hs_control_point_phase must appear at most once before fork/join phases",
                    ));
                }
                seen_cp = true;
            }
            HsPhaseKind::Fork => {
                if seen_join {
                    return Err(AlError::parse(
                        "shader::tessellation",
                        "hs_fork_phase cannot follow hs_join_phase",
                    ));
                }
                seen_fork_or_join = true;
            }
            HsPhaseKind::Join => {
                seen_fork_or_join = true;
                seen_join = true;
            }
        }

        let start = marker_idx + 1;
        let end = markers
            .get(pos + 1)
            .map_or(program.instructions.len(), |&(next_idx, _)| next_idx);

        let mut instance_count = None;
        let mut has_ret = false;
        for insn in &program.instructions[start..end] {
            if is_fork_instance_count_insn(insn) {
                if kind != HsPhaseKind::Fork {
                    return Err(AlError::parse(
                        "shader::tessellation",
                        "dcl_hs_fork_phase_instance_count found outside hs_fork_phase",
                    ));
                }
                let val = extract_scalar_arg_u32(insn).ok_or_else(|| {
                    AlError::parse(
                        "shader::tessellation",
                        "dcl_hs_fork_phase_instance_count missing instance count scalar word",
                    )
                })?;
                if val == 0 {
                    return Err(AlError::parse(
                        "shader::tessellation",
                        "dcl_hs_fork_phase_instance_count must be >= 1",
                    ));
                }
                instance_count = Some(val);
            } else if is_join_instance_count_insn(insn) {
                if kind != HsPhaseKind::Join {
                    return Err(AlError::parse(
                        "shader::tessellation",
                        "dcl_hs_join_phase_instance_count found outside hs_join_phase",
                    ));
                }
                let val = extract_scalar_arg_u32(insn).ok_or_else(|| {
                    AlError::parse(
                        "shader::tessellation",
                        "dcl_hs_join_phase_instance_count missing instance count scalar word",
                    )
                })?;
                if val == 0 {
                    return Err(AlError::parse(
                        "shader::tessellation",
                        "dcl_hs_join_phase_instance_count must be >= 1",
                    ));
                }
                instance_count = Some(val);
            } else if insn.opcode == Sm5Opcode::Ret || raw_opcode_of(insn) == 0x3E {
                has_ret = true;
            }
        }

        phases.push(HsPhaseInfo {
            kind,
            marker_instruction_index: marker_idx,
            instruction_start: start,
            instruction_end: end,
            instance_count,
            has_ret,
        });
    }

    Ok(phases)
}

/// Parses SM5 Hull Shader (`hs_5_0`) declarations, phases, and tessellation metadata.
pub fn parse_sm5_hull_metadata(program: &Sm5Program) -> Result<HullShaderMetadata, AlError> {
    if program.stage != DxbcProgramStage::Hull {
        return Err(AlError::invalid_input(
            "shader::tessellation",
            format!("expected Hull shader stage, got {:?}", program.stage),
        ));
    }

    let phases = scan_hs_phases(program)?;
    let mut input_cp: Option<u32> = None;
    let mut output_cp: Option<u32> = None;
    let mut domain: Option<TessellatorDomain> = None;
    let mut partitioning: Option<TessellatorPartitioning> = None;
    let mut output_primitive: Option<TessellatorOutputPrimitive> = None;
    let mut raw_max_tessfactor: Option<f32> = None;
    let mut output_tess_factor_semantics = Vec::new();
    let mut reads_output_control_point_id = false;
    let mut reads_fork_instance_id = false;
    let mut reads_join_instance_id = false;

    for insn in &program.instructions {
        let tok = insn.raw_words.first().copied().unwrap_or(0);
        let raw_op = (tok & 0x7FF) as u16;
        match (insn.opcode, raw_op) {
            (Sm5Opcode::DclInputControlPointCount, _)
            | (_, SM5_RAW_DCL_INPUT_CONTROL_POINT_COUNT) => {
                let raw = (tok >> SM5_CONTROL_POINT_COUNT_SHIFT) & SM5_CONTROL_POINT_COUNT_MASK;
                input_cp = Some(validate_control_point_count(raw, "input")?);
            }
            (Sm5Opcode::DclOutputControlPointCount, _)
            | (_, SM5_RAW_DCL_OUTPUT_CONTROL_POINT_COUNT) => {
                let raw = (tok >> SM5_CONTROL_POINT_COUNT_SHIFT) & SM5_CONTROL_POINT_COUNT_MASK;
                output_cp = Some(validate_control_point_count(raw, "output")?);
            }
            (Sm5Opcode::DclTessellatorDomain, _) | (_, SM5_RAW_DCL_TESS_DOMAIN) => {
                let raw = (tok >> SM5_TESS_DOMAIN_SHIFT) & SM5_TESS_DOMAIN_MASK;
                domain = Some(TessellatorDomain::from_sm5_raw(raw)?);
            }
            (Sm5Opcode::DclTessellatorPartitioning, _) | (_, SM5_RAW_DCL_TESS_PARTITIONING) => {
                let raw = (tok >> SM5_TESS_PARTITIONING_SHIFT) & SM5_TESS_PARTITIONING_MASK;
                partitioning = Some(TessellatorPartitioning::from_sm5_raw(raw)?);
            }
            (Sm5Opcode::DclTessellatorOutputPrimitive, _)
            | (_, SM5_RAW_DCL_TESS_OUTPUT_PRIMITIVE) => {
                let raw = (tok >> SM5_TESS_OUTPUT_PRIMITIVE_SHIFT) & SM5_TESS_OUTPUT_PRIMITIVE_MASK;
                output_primitive = Some(TessellatorOutputPrimitive::from_sm5_raw(raw)?);
            }
            (Sm5Opcode::DclHsMaxTessfactor, _) | (_, SM5_RAW_DCL_HS_MAX_TESSFACTOR) => {
                let bits = extract_scalar_arg_u32(insn).ok_or_else(|| {
                    AlError::parse(
                        "shader::tessellation",
                        "dcl_hs_max_tessfactor missing float32 scalar argument",
                    )
                })?;
                raw_max_tessfactor = Some(f32::from_bits(bits));
            }
            (Sm5Opcode::DclOutputSiv, _) => {
                if let Some(&sv) = insn.scalar_args.first() {
                    if let Some(sem) = Sm5TessFactorSemantic::from_sb_name(sv) {
                        output_tess_factor_semantics.push(sem);
                    }
                }
            }
            _ => {}
        }

        for op in &insn.operands {
            let mut cur = Some(op);
            while let Some(o) = cur {
                match reg_raw_of(o.reg_type) {
                    SM5_REG_OUTPUT_CONTROL_POINT_ID => reads_output_control_point_id = true,
                    SM5_REG_INPUT_FORK_INSTANCE_ID => reads_fork_instance_id = true,
                    SM5_REG_INPUT_JOIN_INSTANCE_ID => reads_join_instance_id = true,
                    _ => {}
                }
                cur = o.rel_index.as_deref();
            }
        }
    }

    let domain = domain.ok_or_else(|| {
        AlError::parse(
            "shader::tessellation",
            "hs_5_0 missing required dcl_tessellator_domain",
        )
    })?;
    let partitioning = partitioning.ok_or_else(|| {
        AlError::parse(
            "shader::tessellation",
            "hs_5_0 missing required dcl_tessellator_partitioning",
        )
    })?;
    let output_primitive = output_primitive.ok_or_else(|| {
        AlError::parse(
            "shader::tessellation",
            "hs_5_0 missing required dcl_tessellator_output_primitive",
        )
    })?;
    let input_control_point_count = input_cp.ok_or_else(|| {
        AlError::parse(
            "shader::tessellation",
            "hs_5_0 missing required dcl_input_control_point_count",
        )
    })?;
    let output_control_point_count = output_cp.ok_or_else(|| {
        AlError::parse(
            "shader::tessellation",
            "hs_5_0 missing required dcl_output_control_point_count",
        )
    })?;

    let fork_phase_instance_counts = phases
        .iter()
        .filter(|p| p.kind == HsPhaseKind::Fork)
        .map(|p| p.instance_count.unwrap_or(1))
        .collect();
    let join_phase_instance_counts = phases
        .iter()
        .filter(|p| p.kind == HsPhaseKind::Join)
        .map(|p| p.instance_count.unwrap_or(1))
        .collect();
    let max_tessfactor = raw_max_tessfactor.map_or(MAX_TESS_FACTOR, clamp_max_tessfactor);

    let meta = HullShaderMetadata {
        input_control_point_count,
        output_control_point_count,
        domain,
        partitioning,
        output_primitive,
        raw_max_tessfactor,
        max_tessfactor,
        phases,
        fork_phase_instance_counts,
        join_phase_instance_counts,
        output_tess_factor_semantics,
        reads_output_control_point_id,
        reads_fork_instance_id,
        reads_join_instance_id,
    };
    validate_hs_metadata_fields(&meta)?;
    Ok(meta)
}

/// Parses SM5 Domain Shader (`ds_5_0`) declarations and tessellation metadata.
pub fn parse_sm5_domain_metadata(program: &Sm5Program) -> Result<DomainShaderMetadata, AlError> {
    if program.stage != DxbcProgramStage::Domain {
        return Err(AlError::invalid_input(
            "shader::tessellation",
            format!("expected Domain shader stage, got {:?}", program.stage),
        ));
    }

    let mut domain: Option<TessellatorDomain> = None;
    let mut input_control_point_count: Option<u32> = None;
    let mut partitioning_override: Option<TessellatorPartitioning> = None;
    let mut output_primitive_override: Option<TessellatorOutputPrimitive> = None;
    let mut input_tess_factor_semantics = Vec::new();
    let mut reads_domain_point = false;
    let mut reads_primitive_id = false;
    let mut reads_patch_constants = false;

    for insn in &program.instructions {
        if hs_phase_kind(insn).is_some() {
            return Err(AlError::parse(
                "shader::tessellation",
                "HS phase marker found inside ds_5_0 domain shader",
            ));
        }
        let tok = insn.raw_words.first().copied().unwrap_or(0);
        let raw_op = (tok & 0x7FF) as u16;
        match (insn.opcode, raw_op) {
            (Sm5Opcode::DclInputControlPointCount, _)
            | (_, SM5_RAW_DCL_INPUT_CONTROL_POINT_COUNT) => {
                let raw = (tok >> SM5_CONTROL_POINT_COUNT_SHIFT) & SM5_CONTROL_POINT_COUNT_MASK;
                input_control_point_count = Some(validate_control_point_count(raw, "input")?);
            }
            (Sm5Opcode::DclTessellatorDomain, _) | (_, SM5_RAW_DCL_TESS_DOMAIN) => {
                let raw = (tok >> SM5_TESS_DOMAIN_SHIFT) & SM5_TESS_DOMAIN_MASK;
                domain = Some(TessellatorDomain::from_sm5_raw(raw)?);
            }
            (Sm5Opcode::DclTessellatorPartitioning, _) | (_, SM5_RAW_DCL_TESS_PARTITIONING) => {
                let raw = (tok >> SM5_TESS_PARTITIONING_SHIFT) & SM5_TESS_PARTITIONING_MASK;
                partitioning_override = Some(TessellatorPartitioning::from_sm5_raw(raw)?);
            }
            (Sm5Opcode::DclTessellatorOutputPrimitive, _)
            | (_, SM5_RAW_DCL_TESS_OUTPUT_PRIMITIVE) => {
                let raw = (tok >> SM5_TESS_OUTPUT_PRIMITIVE_SHIFT) & SM5_TESS_OUTPUT_PRIMITIVE_MASK;
                output_primitive_override = Some(TessellatorOutputPrimitive::from_sm5_raw(raw)?);
            }
            (Sm5Opcode::DclInputSiv, _) => {
                if let Some(&sv) = insn.scalar_args.first() {
                    if let Some(sem) = Sm5TessFactorSemantic::from_sb_name(sv) {
                        input_tess_factor_semantics.push(sem);
                    }
                }
            }
            _ => {}
        }

        for op in &insn.operands {
            let mut cur = Some(op);
            while let Some(o) = cur {
                match reg_raw_of(o.reg_type) {
                    SM5_REG_INPUT_DOMAIN_POINT => reads_domain_point = true,
                    SM5_REG_INPUT_PRIMITIVE_ID => reads_primitive_id = true,
                    SM5_REG_INPUT_PATCH_CONSTANT => reads_patch_constants = true,
                    _ => {}
                }
                cur = o.rel_index.as_deref();
            }
        }
    }

    let domain = domain.ok_or_else(|| {
        AlError::parse(
            "shader::tessellation",
            "ds_5_0 missing required dcl_tessellator_domain",
        )
    })?;

    Ok(DomainShaderMetadata {
        domain,
        input_control_point_count,
        partitioning_override,
        output_primitive_override,
        input_tess_factor_semantics,
        reads_domain_point,
        reads_primitive_id,
        reads_patch_constants,
    })
}

/// Parses Hull Shader metadata from a decoded [`DxbcContainer`].
pub fn parse_dxbc_hull_metadata(container: &DxbcContainer) -> Result<HullShaderMetadata, AlError> {
    let prog = container.sm5_program.as_ref().ok_or_else(|| {
        AlError::parse(
            "shader::tessellation",
            "DXBC container has no SM5 SHEX/SHDR program",
        )
    })?;
    parse_sm5_hull_metadata(prog)
}

/// Parses Domain Shader metadata from a decoded [`DxbcContainer`].
pub fn parse_dxbc_domain_metadata(
    container: &DxbcContainer,
) -> Result<DomainShaderMetadata, AlError> {
    let prog = container.sm5_program.as_ref().ok_or_else(|| {
        AlError::parse(
            "shader::tessellation",
            "DXBC container has no SM5 SHEX/SHDR program",
        )
    })?;
    parse_sm5_domain_metadata(prog)
}

/// Parses Hull Shader metadata directly from raw `SHEX`/`SHDR` chunk bytes.
pub fn parse_shex_hull_metadata(shex_bytes: &[u8]) -> Result<HullShaderMetadata, AlError> {
    let prog = parse_sm5_program(shex_bytes)?;
    parse_sm5_hull_metadata(&prog)
}

/// Parses Domain Shader metadata directly from raw `SHEX`/`SHDR` chunk bytes.
pub fn parse_shex_domain_metadata(shex_bytes: &[u8]) -> Result<DomainShaderMetadata, AlError> {
    let prog = parse_sm5_program(shex_bytes)?;
    parse_sm5_domain_metadata(&prog)
}

fn validate_hs_metadata_fields(hs: &HullShaderMetadata) -> Result<(), AlError> {
    validate_control_point_count(hs.input_control_point_count, "input")?;
    validate_control_point_count(hs.output_control_point_count, "output")?;
    if !hs.output_primitive.is_compatible_with(hs.domain) {
        return Err(AlError::invalid_input(
            "shader::tessellation",
            format!(
                "HS output primitive {:?} is incompatible with domain {:?}",
                hs.output_primitive, hs.domain
            ),
        ));
    }
    if !hs.max_tessfactor.is_finite()
        || hs.max_tessfactor < MIN_TESS_FACTOR
        || hs.max_tessfactor > MAX_TESS_FACTOR
    {
        return Err(AlError::invalid_input(
            "shader::tessellation",
            format!(
                "HS max_tessfactor {} out of [{MIN_TESS_FACTOR}, {MAX_TESS_FACTOR}]",
                hs.max_tessfactor
            ),
        ));
    }
    Ok(())
}

fn validate_hs_ds_pair(hs: &HullShaderMetadata, ds: &DomainShaderMetadata) -> Result<(), AlError> {
    if hs.domain != ds.domain {
        return Err(AlError::invalid_input(
            "shader::tessellation",
            format!(
                "HS domain {:?} does not match DS domain {:?}",
                hs.domain, ds.domain
            ),
        ));
    }
    if let Some(ds_cp) = ds.input_control_point_count {
        validate_control_point_count(ds_cp, "DS input")?;
        if ds_cp != hs.output_control_point_count {
            return Err(AlError::invalid_input(
                "shader::tessellation",
                format!(
                    "HS output control point count {} does not match DS input control point count {ds_cp}",
                    hs.output_control_point_count
                ),
            ));
        }
    }
    Ok(())
}

/// Lowers SM5 Hull Shader metadata into SPIR-V `ExecutionMode`s for `TessellationControl`.
///
/// In SPIR-V / Vulkan, `TessellationControl` takes `OutputVertices(N)`; domain, spacing,
/// and winding/point modes live on the paired `TessellationEvaluation` shader.
pub fn lower_hs_metadata_to_spirv_modes(
    hs: &HullShaderMetadata,
) -> Result<Vec<SpirvTessExecutionMode>, AlError> {
    validate_hs_metadata_fields(hs)?;
    Ok(vec![SpirvTessExecutionMode::OutputVertices(
        hs.output_control_point_count,
    )])
}

/// Lowers SM5 Hull Shader tessellator properties into SPIR-V `ExecutionMode`s for a paired
/// `TessellationEvaluation` entry point (`Triangles`/`Quads`/`Isolines`, spacing, winding/point).
pub fn lower_hs_tessellator_modes_for_ds(
    hs: &HullShaderMetadata,
) -> Result<Vec<SpirvTessExecutionMode>, AlError> {
    validate_hs_metadata_fields(hs)?;
    let mut modes = vec![hs.domain.to_spirv_mode(), hs.partitioning.to_spirv_mode()];
    if let Some(prim) = hs.output_primitive.to_spirv_mode() {
        modes.push(prim);
    }
    Ok(modes)
}

/// Lowers SM5 Domain Shader metadata (paired optionally with Hull Shader metadata) into
/// SPIR-V `ExecutionMode`s for `TessellationEvaluation`.
pub fn lower_ds_metadata_to_spirv_modes(
    ds: &DomainShaderMetadata,
    paired_hs: Option<&HullShaderMetadata>,
) -> Result<Vec<SpirvTessExecutionMode>, AlError> {
    if let Some(ds_cp) = ds.input_control_point_count {
        validate_control_point_count(ds_cp, "DS input")?;
    }
    if let Some(hs) = paired_hs {
        validate_hs_metadata_fields(hs)?;
        validate_hs_ds_pair(hs, ds)?;
        return lower_hs_tessellator_modes_for_ds(hs);
    }

    let partitioning = ds
        .partitioning_override
        .unwrap_or(TessellatorPartitioning::Integer);
    let output_primitive = ds.output_primitive_override.unwrap_or(match ds.domain {
        TessellatorDomain::Isoline => TessellatorOutputPrimitive::Line,
        TessellatorDomain::Tri | TessellatorDomain::Quad => TessellatorOutputPrimitive::TriangleCw,
    });
    if !output_primitive.is_compatible_with(ds.domain) {
        return Err(AlError::invalid_input(
            "shader::tessellation",
            format!(
                "DS output primitive {:?} is incompatible with domain {:?}",
                output_primitive, ds.domain
            ),
        ));
    }

    let mut modes = vec![ds.domain.to_spirv_mode(), partitioning.to_spirv_mode()];
    if let Some(prim) = output_primitive.to_spirv_mode() {
        modes.push(prim);
    }
    Ok(modes)
}

// ---- SPIR-V 1.5 Pass-Through HS & DS Generator ----

fn encode_spirv_string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn push_spv_inst(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let wc = (operands.len() + 1) as u32;
    buf.push((wc << 16) | u32::from(opcode));
    buf.extend_from_slice(operands);
}

struct TessSpirvEmitter {
    next_id: u32,
    caps: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    annotations: Vec<u32>,
    types_consts: Vec<u32>,
    globals: Vec<u32>,
    body: Vec<u32>,
    ptrs: BTreeMap<(u32, u32), u32>,
    u32_consts: BTreeMap<u32, u32>,
    f32_consts: BTreeMap<u32, u32>,
    t_void: u32,
    t_bool: u32,
    t_u32: u32,
    t_f32: u32,
    t_v3f32: u32,
    t_v4f32: u32,
    t_fn_void: u32,
}

impl TessSpirvEmitter {
    fn new() -> Self {
        let mut e = Self {
            next_id: 1,
            caps: Vec::new(),
            memory_model: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            annotations: Vec::new(),
            types_consts: Vec::new(),
            globals: Vec::new(),
            body: Vec::new(),
            ptrs: BTreeMap::new(),
            u32_consts: BTreeMap::new(),
            f32_consts: BTreeMap::new(),
            t_void: 0,
            t_bool: 0,
            t_u32: 0,
            t_f32: 0,
            t_v3f32: 0,
            t_v4f32: 0,
            t_fn_void: 0,
        };
        push_spv_inst(&mut e.caps, OP_CAPABILITY, &[CAP_SHADER]);
        push_spv_inst(&mut e.caps, OP_CAPABILITY, &[CAP_TESSELLATION]);
        push_spv_inst(
            &mut e.memory_model,
            OP_MEMORY_MODEL,
            &[MEMORY_MODEL_LOGICAL, MEMORY_MODEL_GLSL450],
        );

        e.t_void = e.alloc_id();
        push_spv_inst(&mut e.types_consts, OP_TYPE_VOID, &[e.t_void]);
        e.t_bool = e.alloc_id();
        push_spv_inst(&mut e.types_consts, OP_TYPE_BOOL, &[e.t_bool]);
        e.t_u32 = e.alloc_id();
        push_spv_inst(&mut e.types_consts, OP_TYPE_INT, &[e.t_u32, 32, 0]);
        e.t_f32 = e.alloc_id();
        push_spv_inst(&mut e.types_consts, OP_TYPE_FLOAT, &[e.t_f32, 32]);
        e.t_v3f32 = e.alloc_id();
        push_spv_inst(
            &mut e.types_consts,
            OP_TYPE_VECTOR,
            &[e.t_v3f32, e.t_f32, 3],
        );
        e.t_v4f32 = e.alloc_id();
        push_spv_inst(
            &mut e.types_consts,
            OP_TYPE_VECTOR,
            &[e.t_v4f32, e.t_f32, 4],
        );
        e.t_fn_void = e.alloc_id();
        push_spv_inst(
            &mut e.types_consts,
            OP_TYPE_FUNCTION,
            &[e.t_fn_void, e.t_void],
        );
        e
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            return id;
        }
        let id = self.alloc_id();
        push_spv_inst(&mut self.types_consts, OP_CONSTANT, &[self.t_u32, id, val]);
        self.u32_consts.insert(val, id);
        id
    }

    fn const_f32(&mut self, val: f32) -> u32 {
        let bits = val.to_bits();
        if let Some(&id) = self.f32_consts.get(&bits) {
            return id;
        }
        let id = self.alloc_id();
        push_spv_inst(&mut self.types_consts, OP_CONSTANT, &[self.t_f32, id, bits]);
        self.f32_consts.insert(bits, id);
        id
    }

    fn type_array(&mut self, elem_ty: u32, len: u32) -> u32 {
        let len_id = self.const_u32(len);
        let id = self.alloc_id();
        push_spv_inst(
            &mut self.types_consts,
            OP_TYPE_ARRAY,
            &[id, elem_ty, len_id],
        );
        id
    }

    fn type_position_block_struct(&mut self) -> u32 {
        let id = self.alloc_id();
        push_spv_inst(&mut self.types_consts, OP_TYPE_STRUCT, &[id, self.t_v4f32]);
        push_spv_inst(&mut self.annotations, OP_DECORATE, &[id, DEC_BLOCK]);
        push_spv_inst(
            &mut self.annotations,
            OP_MEMBER_DECORATE,
            &[id, 0, DEC_BUILTIN, BUILTIN_POSITION],
        );
        id
    }

    fn ptr_type(&mut self, storage_class: u32, pointee_ty: u32) -> u32 {
        if let Some(&id) = self.ptrs.get(&(storage_class, pointee_ty)) {
            return id;
        }
        let id = self.alloc_id();
        push_spv_inst(
            &mut self.types_consts,
            OP_TYPE_POINTER,
            &[id, storage_class, pointee_ty],
        );
        self.ptrs.insert((storage_class, pointee_ty), id);
        id
    }

    fn global_var(&mut self, storage_class: u32, pointee_ty: u32) -> u32 {
        let ptr_ty = self.ptr_type(storage_class, pointee_ty);
        let id = self.alloc_id();
        push_spv_inst(&mut self.globals, OP_VARIABLE, &[ptr_ty, id, storage_class]);
        id
    }

    fn decorate_builtin(&mut self, target: u32, builtin: u32) {
        push_spv_inst(
            &mut self.annotations,
            OP_DECORATE,
            &[target, DEC_BUILTIN, builtin],
        );
    }

    fn decorate_patch(&mut self, target: u32) {
        push_spv_inst(&mut self.annotations, OP_DECORATE, &[target, DEC_PATCH]);
    }

    fn decorate_location(&mut self, target: u32, loc: u32) {
        push_spv_inst(
            &mut self.annotations,
            OP_DECORATE,
            &[target, DEC_LOCATION, loc],
        );
    }

    fn emit_body(&mut self, opcode: u16, res_ty: u32, operands: &[u32]) -> u32 {
        let id = self.alloc_id();
        let mut args = Vec::with_capacity(2 + operands.len());
        args.push(res_ty);
        args.push(id);
        args.extend_from_slice(operands);
        push_spv_inst(&mut self.body, opcode, &args);
        id
    }

    fn splat_v4(&mut self, scalar: u32) -> u32 {
        self.emit_body(
            OP_COMPOSITE_CONSTRUCT,
            self.t_v4f32,
            &[scalar, scalar, scalar, scalar],
        )
    }

    fn finish(self) -> Vec<u32> {
        let total = 5
            + self.caps.len()
            + self.memory_model.len()
            + self.entry_points.len()
            + self.exec_modes.len()
            + self.annotations.len()
            + self.types_consts.len()
            + self.globals.len()
            + self.body.len();
        let mut words = Vec::with_capacity(total);
        words.push(SPIRV_MAGIC);
        words.push(SPIRV_VERSION_1_5);
        words.push(GENERATOR_ID_AL_SHADER);
        words.push(self.next_id);
        words.push(0);
        words.extend_from_slice(&self.caps);
        words.extend_from_slice(&self.memory_model);
        words.extend_from_slice(&self.entry_points);
        words.extend_from_slice(&self.exec_modes);
        words.extend_from_slice(&self.annotations);
        words.extend_from_slice(&self.types_consts);
        words.extend_from_slice(&self.globals);
        words.extend_from_slice(&self.body);
        words
    }
}

fn clamp_tess_level_for_config(val: f32, max_tf: f32) -> f32 {
    if val.is_nan() || val <= 0.0 {
        return 1.0;
    }
    val.min(max_tf).max(1.0)
}

/// Generates a minimal, spec-compliant SPIR-V 1.5 pass-through Hull Shader
/// (`ExecutionModel TessellationControl`) with patch-constant tessellation factors and
/// per-vertex control-point pass-through, verified by `validate_spirv` and
/// [`validate_tessellation_spirv`].
pub fn build_passthrough_hs_spirv(
    config: &TessellationPassthroughConfig,
) -> Result<SpirvCompileResult, AlError> {
    config.validate()?;

    let mut e = TessSpirvEmitter::new();
    let main_id = e.alloc_id();

    let c0 = e.const_u32(0);
    let c_in_cp = e.const_u32(config.input_control_point_count);

    let st_in = e.type_position_block_struct();
    let st_out = e.type_position_block_struct();
    let arr_in_verts = e.type_array(st_in, config.input_control_point_count);
    let arr_out_verts = e.type_array(st_out, config.output_control_point_count);
    let arr_tess_outer = e.type_array(e.t_f32, 4);
    let arr_tess_inner = e.type_array(e.t_f32, 2);

    let var_in_verts = e.global_var(SC_INPUT, arr_in_verts);
    let var_out_verts = e.global_var(SC_OUTPUT, arr_out_verts);
    let var_inv_id = e.global_var(SC_INPUT, e.t_u32);
    e.decorate_builtin(var_inv_id, BUILTIN_INVOCATION_ID);
    let var_patch_verts = e.global_var(SC_INPUT, e.t_u32);
    e.decorate_builtin(var_patch_verts, BUILTIN_PATCH_VERTICES);

    let var_tess_outer = e.global_var(SC_OUTPUT, arr_tess_outer);
    e.decorate_patch(var_tess_outer);
    e.decorate_builtin(var_tess_outer, BUILTIN_TESS_LEVEL_OUTER);

    let var_tess_inner = e.global_var(SC_OUTPUT, arr_tess_inner);
    e.decorate_patch(var_tess_inner);
    e.decorate_builtin(var_tess_inner, BUILTIN_TESS_LEVEL_INNER);

    let mut iface_vars = vec![
        var_in_verts,
        var_out_verts,
        var_inv_id,
        var_patch_verts,
        var_tess_outer,
        var_tess_inner,
    ];

    let mut attr_vars = Vec::with_capacity(config.passthrough_vertex_attr_locations as usize);
    if config.passthrough_vertex_attr_locations > 0 {
        let arr_v4_in = e.type_array(e.t_v4f32, config.input_control_point_count);
        let arr_v4_out = e.type_array(e.t_v4f32, config.output_control_point_count);
        for loc in 0..config.passthrough_vertex_attr_locations {
            let vin = e.global_var(SC_INPUT, arr_v4_in);
            e.decorate_location(vin, loc);
            let vout = e.global_var(SC_OUTPUT, arr_v4_out);
            e.decorate_location(vout, loc);
            iface_vars.push(vin);
            iface_vars.push(vout);
            attr_vars.push((vin, vout));
        }
    }

    let var_patch_user = if config.emit_patch_constant_user_output {
        let v = e.global_var(SC_OUTPUT, e.t_v4f32);
        e.decorate_patch(v);
        e.decorate_location(v, config.passthrough_vertex_attr_locations);
        iface_vars.push(v);
        Some(v)
    } else {
        None
    };

    // EntryPoint & ExecutionMode
    let mut ep = vec![EXEC_MODEL_TESSELLATION_CONTROL, main_id];
    ep.extend_from_slice(&encode_spirv_string("main"));
    ep.extend_from_slice(&iface_vars);
    push_spv_inst(&mut e.entry_points, OP_ENTRY_POINT, &ep);
    e.exec_modes.extend_from_slice(
        &SpirvTessExecutionMode::OutputVertices(config.output_control_point_count)
            .encode_op_execution_mode(main_id),
    );

    let ptr_in_v4 = e.ptr_type(SC_INPUT, e.t_v4f32);
    let ptr_out_v4 = e.ptr_type(SC_OUTPUT, e.t_v4f32);
    let ptr_out_f32 = e.ptr_type(SC_OUTPUT, e.t_f32);

    // Pre-materialize constants before starting function body
    let outer_cids: Vec<u32> = (0..4)
        .map(|i| {
            let v = clamp_tess_level_for_config(
                config.default_outer_tess_level[i],
                config.max_tessfactor,
            );
            e.const_f32(v)
        })
        .collect();
    let inner_cids: Vec<u32> = (0..2)
        .map(|i| {
            let v = clamp_tess_level_for_config(
                config.default_inner_tess_level[i],
                config.max_tessfactor,
            );
            e.const_f32(v)
        })
        .collect();
    let idx_cids: Vec<u32> = (0..4).map(|i| e.const_u32(i)).collect();
    let c_f32_1 = e.const_f32(1.0);

    // Function body
    push_spv_inst(
        &mut e.body,
        OP_FUNCTION,
        &[e.t_void, main_id, 0, e.t_fn_void],
    );
    let entry_lbl = e.alloc_id();
    let tess_lbl = e.alloc_id();
    let merge_lbl = e.alloc_id();
    push_spv_inst(&mut e.body, OP_LABEL, &[entry_lbl]);

    let inv_id = e.emit_body(OP_LOAD, e.t_u32, &[var_inv_id]);
    let patch_verts = e.emit_body(OP_LOAD, e.t_u32, &[var_patch_verts]);

    // Guard input index against both static in_cp_count and runtime PatchVertices.
    let cond_static = e.emit_body(OP_U_LESS_THAN, e.t_bool, &[inv_id, c_in_cp]);
    let clamped_static = e.emit_body(OP_SELECT, e.t_u32, &[cond_static, inv_id, c0]);
    let cond_dyn = e.emit_body(OP_U_LESS_THAN, e.t_bool, &[clamped_static, patch_verts]);
    let safe_idx = e.emit_body(OP_SELECT, e.t_u32, &[cond_dyn, clamped_static, c0]);

    let ptr_in_pos = e.emit_body(OP_ACCESS_CHAIN, ptr_in_v4, &[var_in_verts, safe_idx, c0]);
    let pos_val = e.emit_body(OP_LOAD, e.t_v4f32, &[ptr_in_pos]);
    let ptr_out_pos = e.emit_body(OP_ACCESS_CHAIN, ptr_out_v4, &[var_out_verts, inv_id, c0]);
    push_spv_inst(&mut e.body, OP_STORE, &[ptr_out_pos, pos_val]);

    for (vin, vout) in attr_vars {
        let p_in = e.emit_body(OP_ACCESS_CHAIN, ptr_in_v4, &[vin, safe_idx]);
        let val = e.emit_body(OP_LOAD, e.t_v4f32, &[p_in]);
        let p_out = e.emit_body(OP_ACCESS_CHAIN, ptr_out_v4, &[vout, inv_id]);
        push_spv_inst(&mut e.body, OP_STORE, &[p_out, val]);
    }

    let is_inv0 = e.emit_body(OP_I_EQUAL, e.t_bool, &[inv_id, c0]);
    push_spv_inst(&mut e.body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
    push_spv_inst(
        &mut e.body,
        OP_BRANCH_CONDITIONAL,
        &[is_inv0, tess_lbl, merge_lbl],
    );

    push_spv_inst(&mut e.body, OP_LABEL, &[tess_lbl]);
    for i in 0..4 {
        let p_outer = e.emit_body(OP_ACCESS_CHAIN, ptr_out_f32, &[var_tess_outer, idx_cids[i]]);
        push_spv_inst(&mut e.body, OP_STORE, &[p_outer, outer_cids[i]]);
    }
    for i in 0..2 {
        let p_inner = e.emit_body(OP_ACCESS_CHAIN, ptr_out_f32, &[var_tess_inner, idx_cids[i]]);
        push_spv_inst(&mut e.body, OP_STORE, &[p_inner, inner_cids[i]]);
    }
    if let Some(puser) = var_patch_user {
        let pc_vec = e.emit_body(
            OP_COMPOSITE_CONSTRUCT,
            e.t_v4f32,
            &[outer_cids[0], outer_cids[1], inner_cids[0], c_f32_1],
        );
        push_spv_inst(&mut e.body, OP_STORE, &[puser, pc_vec]);
    }
    push_spv_inst(&mut e.body, OP_BRANCH, &[merge_lbl]);

    push_spv_inst(&mut e.body, OP_LABEL, &[merge_lbl]);
    push_spv_inst(&mut e.body, OP_RETURN, &[]);
    push_spv_inst(&mut e.body, OP_FUNCTION_END, &[]);

    let words = e.finish();
    let validation = validate_spirv(&words)?;
    let _ = validate_tessellation_spirv(&words)?;
    Ok(SpirvCompileResult { words, validation })
}

struct DsEvalInput {
    domain: TessellatorDomain,
    cp_count: u32,
    var_in_arr: u32,
    is_block_struct: bool,
    ptr_in_v4: u32,
    tess_coords: [u32; 3],
}

fn emit_ds_interpolate_v4(e: &mut TessSpirvEmitter, input: DsEvalInput) -> u32 {
    let [u, v, w] = input.tess_coords;
    let c0 = e.const_u32(0);
    let c1 = e.const_u32(1);
    let c2 = e.const_u32(2);
    let c3 = e.const_u32(3);
    let c_f32_1 = e.const_f32(1.0);

    let mut load_cp = |idx_cid: u32| -> u32 {
        let ptr = if input.is_block_struct {
            e.emit_body(
                OP_ACCESS_CHAIN,
                input.ptr_in_v4,
                &[input.var_in_arr, idx_cid, c0],
            )
        } else {
            e.emit_body(
                OP_ACCESS_CHAIN,
                input.ptr_in_v4,
                &[input.var_in_arr, idx_cid],
            )
        };
        e.emit_body(OP_LOAD, e.t_v4f32, &[ptr])
    };

    let p0 = load_cp(c0);
    match input.domain {
        TessellatorDomain::Tri if input.cp_count >= 3 => {
            let p1 = load_cp(c1);
            let p2 = load_cp(c2);
            let su = e.splat_v4(u);
            let sv = e.splat_v4(v);
            let sw = e.splat_v4(w);
            let t0 = e.emit_body(OP_F_MUL, e.t_v4f32, &[su, p0]);
            let t1 = e.emit_body(OP_F_MUL, e.t_v4f32, &[sv, p1]);
            let t2 = e.emit_body(OP_F_MUL, e.t_v4f32, &[sw, p2]);
            let sum01 = e.emit_body(OP_F_ADD, e.t_v4f32, &[t0, t1]);
            e.emit_body(OP_F_ADD, e.t_v4f32, &[sum01, t2])
        }
        TessellatorDomain::Quad if input.cp_count >= 4 => {
            let p1 = load_cp(c1);
            let p2 = load_cp(c2);
            let p3 = load_cp(c3);
            let inv_u = e.emit_body(OP_F_SUB, e.t_f32, &[c_f32_1, u]);
            let inv_v = e.emit_body(OP_F_SUB, e.t_f32, &[c_f32_1, v]);
            let s_iu = e.splat_v4(inv_u);
            let s_u = e.splat_v4(u);
            let s_iv = e.splat_v4(inv_v);
            let s_v = e.splat_v4(v);
            let top_a = e.emit_body(OP_F_MUL, e.t_v4f32, &[s_iu, p0]);
            let top_b = e.emit_body(OP_F_MUL, e.t_v4f32, &[s_u, p1]);
            let top = e.emit_body(OP_F_ADD, e.t_v4f32, &[top_a, top_b]);
            let bot_a = e.emit_body(OP_F_MUL, e.t_v4f32, &[s_iu, p3]);
            let bot_b = e.emit_body(OP_F_MUL, e.t_v4f32, &[s_u, p2]);
            let bot = e.emit_body(OP_F_ADD, e.t_v4f32, &[bot_a, bot_b]);
            let vy0 = e.emit_body(OP_F_MUL, e.t_v4f32, &[s_iv, top]);
            let vy1 = e.emit_body(OP_F_MUL, e.t_v4f32, &[s_v, bot]);
            e.emit_body(OP_F_ADD, e.t_v4f32, &[vy0, vy1])
        }
        _ if input.cp_count >= 2 => {
            let p1 = load_cp(c1);
            let inv_u = e.emit_body(OP_F_SUB, e.t_f32, &[c_f32_1, u]);
            let s_iu = e.splat_v4(inv_u);
            let s_u = e.splat_v4(u);
            let a = e.emit_body(OP_F_MUL, e.t_v4f32, &[s_iu, p0]);
            let b = e.emit_body(OP_F_MUL, e.t_v4f32, &[s_u, p1]);
            e.emit_body(OP_F_ADD, e.t_v4f32, &[a, b])
        }
        _ => p0,
    }
}

/// Generates a minimal, spec-compliant SPIR-V 1.5 pass-through Domain Shader
/// (`ExecutionModel TessellationEvaluation`) evaluating `TessCoord` over the patch control
/// points, verified by `validate_spirv` and [`validate_tessellation_spirv`].
pub fn build_passthrough_ds_spirv(
    config: &TessellationPassthroughConfig,
) -> Result<SpirvCompileResult, AlError> {
    config.validate()?;

    let mut e = TessSpirvEmitter::new();
    let main_id = e.alloc_id();

    let c0 = e.const_u32(0);

    let ds_cp_count = config.output_control_point_count;
    let st_in = e.type_position_block_struct();
    let st_out = e.type_position_block_struct();
    let arr_in_verts = e.type_array(st_in, ds_cp_count);
    let arr_tess_outer = e.type_array(e.t_f32, 4);
    let arr_tess_inner = e.type_array(e.t_f32, 2);

    let var_in_verts = e.global_var(SC_INPUT, arr_in_verts);
    let var_out_vert = e.global_var(SC_OUTPUT, st_out);
    let var_tess_coord = e.global_var(SC_INPUT, e.t_v3f32);
    e.decorate_builtin(var_tess_coord, BUILTIN_TESS_COORD);
    let var_patch_verts = e.global_var(SC_INPUT, e.t_u32);
    e.decorate_builtin(var_patch_verts, BUILTIN_PATCH_VERTICES);

    let var_tess_outer = e.global_var(SC_INPUT, arr_tess_outer);
    e.decorate_patch(var_tess_outer);
    e.decorate_builtin(var_tess_outer, BUILTIN_TESS_LEVEL_OUTER);

    let var_tess_inner = e.global_var(SC_INPUT, arr_tess_inner);
    e.decorate_patch(var_tess_inner);
    e.decorate_builtin(var_tess_inner, BUILTIN_TESS_LEVEL_INNER);

    let mut iface_vars = vec![
        var_in_verts,
        var_out_vert,
        var_tess_coord,
        var_patch_verts,
        var_tess_outer,
        var_tess_inner,
    ];

    let mut attr_vars = Vec::with_capacity(config.passthrough_vertex_attr_locations as usize);
    if config.passthrough_vertex_attr_locations > 0 {
        let arr_v4_in = e.type_array(e.t_v4f32, ds_cp_count);
        for loc in 0..config.passthrough_vertex_attr_locations {
            let vin = e.global_var(SC_INPUT, arr_v4_in);
            e.decorate_location(vin, loc);
            let vout = e.global_var(SC_OUTPUT, e.t_v4f32);
            e.decorate_location(vout, loc);
            iface_vars.push(vin);
            iface_vars.push(vout);
            attr_vars.push((vin, vout));
        }
    }

    let var_patch_user = if config.emit_patch_constant_user_output {
        let v = e.global_var(SC_INPUT, e.t_v4f32);
        e.decorate_patch(v);
        e.decorate_location(v, config.passthrough_vertex_attr_locations);
        iface_vars.push(v);
        Some(v)
    } else {
        None
    };

    let mut ep = vec![EXEC_MODEL_TESSELLATION_EVALUATION, main_id];
    ep.extend_from_slice(&encode_spirv_string("main"));
    ep.extend_from_slice(&iface_vars);
    push_spv_inst(&mut e.entry_points, OP_ENTRY_POINT, &ep);

    let mut ds_modes = vec![
        config.domain.to_spirv_mode(),
        config.partitioning.to_spirv_mode(),
    ];
    if let Some(prim) = config.output_primitive.to_spirv_mode() {
        ds_modes.push(prim);
    }
    for mode in ds_modes {
        e.exec_modes
            .extend_from_slice(&mode.encode_op_execution_mode(main_id));
    }

    let ptr_in_v4 = e.ptr_type(SC_INPUT, e.t_v4f32);
    let ptr_out_v4 = e.ptr_type(SC_OUTPUT, e.t_v4f32);
    let ptr_in_f32 = e.ptr_type(SC_INPUT, e.t_f32);

    push_spv_inst(
        &mut e.body,
        OP_FUNCTION,
        &[e.t_void, main_id, 0, e.t_fn_void],
    );
    let entry_lbl = e.alloc_id();
    push_spv_inst(&mut e.body, OP_LABEL, &[entry_lbl]);

    let tess_coord = e.emit_body(OP_LOAD, e.t_v3f32, &[var_tess_coord]);
    let u = e.emit_body(OP_COMPOSITE_EXTRACT, e.t_f32, &[tess_coord, 0]);
    let v = e.emit_body(OP_COMPOSITE_EXTRACT, e.t_f32, &[tess_coord, 1]);
    let w = e.emit_body(OP_COMPOSITE_EXTRACT, e.t_f32, &[tess_coord, 2]);
    let _patch_verts = e.emit_body(OP_LOAD, e.t_u32, &[var_patch_verts]);
    let p_outer0 = e.emit_body(OP_ACCESS_CHAIN, ptr_in_f32, &[var_tess_outer, c0]);
    let _outer0 = e.emit_body(OP_LOAD, e.t_f32, &[p_outer0]);
    let p_inner0 = e.emit_body(OP_ACCESS_CHAIN, ptr_in_f32, &[var_tess_inner, c0]);
    let _inner0 = e.emit_body(OP_LOAD, e.t_f32, &[p_inner0]);
    if let Some(puser) = var_patch_user {
        let _pc = e.emit_body(OP_LOAD, e.t_v4f32, &[puser]);
    }

    let pos = emit_ds_interpolate_v4(
        &mut e,
        DsEvalInput {
            domain: config.domain,
            cp_count: ds_cp_count,
            var_in_arr: var_in_verts,
            is_block_struct: true,
            ptr_in_v4,
            tess_coords: [u, v, w],
        },
    );
    let ptr_out_pos = e.emit_body(OP_ACCESS_CHAIN, ptr_out_v4, &[var_out_vert, c0]);
    push_spv_inst(&mut e.body, OP_STORE, &[ptr_out_pos, pos]);

    for (vin, vout) in attr_vars {
        let val = emit_ds_interpolate_v4(
            &mut e,
            DsEvalInput {
                domain: config.domain,
                cp_count: ds_cp_count,
                var_in_arr: vin,
                is_block_struct: false,
                ptr_in_v4,
                tess_coords: [u, v, w],
            },
        );
        push_spv_inst(&mut e.body, OP_STORE, &[vout, val]);
    }

    push_spv_inst(&mut e.body, OP_RETURN, &[]);
    push_spv_inst(&mut e.body, OP_FUNCTION_END, &[]);

    let words = e.finish();
    let validation = validate_spirv(&words)?;
    let _ = validate_tessellation_spirv(&words)?;
    Ok(SpirvCompileResult { words, validation })
}

/// Generates a paired pass-through HS & DS SPIR-V 1.5 shader tuple from parsed SM5 metadata.
pub fn build_passthrough_hs_ds_pair_spirv(
    hs: &HullShaderMetadata,
    ds: &DomainShaderMetadata,
) -> Result<(SpirvCompileResult, SpirvCompileResult), AlError> {
    let cfg = TessellationPassthroughConfig::from_metadata(hs, Some(ds))?;
    let hs_spv = build_passthrough_hs_spirv(&cfg)?;
    let ds_spv = build_passthrough_ds_spirv(&cfg)?;
    Ok((hs_spv, ds_spv))
}

#[derive(Debug, Clone, Copy)]
enum SpvTypeInfo {
    Int { width: u32 },
    Float { width: u32 },
    Vector { elem_ty: u32, count: u32 },
    Array { elem_ty: u32, len_id: u32 },
    Pointer { pointee_ty: u32 },
}

/// Validates tessellation-specific SPIR-V structure, capability, execution modes,
/// built-in types, and `Patch` decorations on top of `crate::spirv::validate_spirv`.
pub fn validate_tessellation_spirv(words: &[u32]) -> Result<TessellationSpirvReport, AlError> {
    let base = validate_spirv(words)?;
    if !matches!(
        base.execution_model,
        EXEC_MODEL_TESSELLATION_CONTROL | EXEC_MODEL_TESSELLATION_EVALUATION
    ) {
        return Err(AlError::parse(
            "shader::tessellation",
            format!(
                "expected TessellationControl (1) or TessellationEvaluation (2) execution model, got {}",
                base.execution_model
            ),
        ));
    }

    let mut has_tessellation_capability = false;
    let mut entry_point_id = None;
    let mut execution_modes = Vec::new();
    let mut output_vertices = None;
    let mut domain_mode = None;
    let mut spacing_mode = None;
    let mut primitive_mode = None;

    let mut builtins_used = BTreeSet::new();
    let mut var_builtins: Vec<(u32, u32)> = Vec::new();
    let mut patched_var_ids = BTreeSet::new();
    let mut types: BTreeMap<u32, SpvTypeInfo> = BTreeMap::new();
    let mut u32_consts: BTreeMap<u32, u32> = BTreeMap::new();
    let mut vars: BTreeMap<u32, (u32, u32)> = BTreeMap::new();

    let mut idx = 5usize;
    while idx < words.len() {
        let word0 = words[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        let ops = &words[idx + 1..idx + wc];
        match op {
            OP_CAPABILITY => {
                if ops.first().copied() == Some(CAP_TESSELLATION) {
                    has_tessellation_capability = true;
                }
            }
            OP_ENTRY_POINT => {
                if ops.len() >= 2 {
                    entry_point_id = Some(ops[1]);
                }
            }
            OP_EXECUTION_MODE => {
                if ops.len() >= 2 {
                    if let Some(ep_id) = entry_point_id {
                        if ops[0] != ep_id {
                            return Err(AlError::parse(
                                "shader::tessellation",
                                "OpExecutionMode targets unknown entry point ID",
                            ));
                        }
                    }
                    let mode_word = ops[1];
                    let parsed = match mode_word {
                        EXEC_MODE_OUTPUT_VERTICES => {
                            let count = ops.get(2).copied().ok_or_else(|| {
                                AlError::parse(
                                    "shader::tessellation",
                                    "OpExecutionMode OutputVertices missing vertex count",
                                )
                            })?;
                            validate_control_point_count(count, "SPIR-V OutputVertices")?;
                            output_vertices = Some(count);
                            SpirvTessExecutionMode::OutputVertices(count)
                        }
                        EXEC_MODE_TRIANGLES => {
                            if domain_mode.is_some() {
                                return Err(AlError::parse(
                                    "shader::tessellation",
                                    "duplicate tessellation domain ExecutionMode",
                                ));
                            }
                            let m = SpirvTessExecutionMode::Triangles;
                            domain_mode = Some(m);
                            m
                        }
                        EXEC_MODE_QUADS => {
                            if domain_mode.is_some() {
                                return Err(AlError::parse(
                                    "shader::tessellation",
                                    "duplicate tessellation domain ExecutionMode",
                                ));
                            }
                            let m = SpirvTessExecutionMode::Quads;
                            domain_mode = Some(m);
                            m
                        }
                        EXEC_MODE_ISOLINES => {
                            if domain_mode.is_some() {
                                return Err(AlError::parse(
                                    "shader::tessellation",
                                    "duplicate tessellation domain ExecutionMode",
                                ));
                            }
                            let m = SpirvTessExecutionMode::Isolines;
                            domain_mode = Some(m);
                            m
                        }
                        EXEC_MODE_SPACING_EQUAL => {
                            if spacing_mode.is_some() {
                                return Err(AlError::parse(
                                    "shader::tessellation",
                                    "duplicate tessellation spacing ExecutionMode",
                                ));
                            }
                            let m = SpirvTessExecutionMode::SpacingEqual;
                            spacing_mode = Some(m);
                            m
                        }
                        EXEC_MODE_SPACING_FRACTIONAL_EVEN => {
                            if spacing_mode.is_some() {
                                return Err(AlError::parse(
                                    "shader::tessellation",
                                    "duplicate tessellation spacing ExecutionMode",
                                ));
                            }
                            let m = SpirvTessExecutionMode::SpacingFractionalEven;
                            spacing_mode = Some(m);
                            m
                        }
                        EXEC_MODE_SPACING_FRACTIONAL_ODD => {
                            if spacing_mode.is_some() {
                                return Err(AlError::parse(
                                    "shader::tessellation",
                                    "duplicate tessellation spacing ExecutionMode",
                                ));
                            }
                            let m = SpirvTessExecutionMode::SpacingFractionalOdd;
                            spacing_mode = Some(m);
                            m
                        }
                        EXEC_MODE_VERTEX_ORDER_CW => {
                            if primitive_mode.is_some() {
                                return Err(AlError::parse(
                                    "shader::tessellation",
                                    "conflicting tessellation primitive/winding ExecutionMode",
                                ));
                            }
                            let m = SpirvTessExecutionMode::VertexOrderCw;
                            primitive_mode = Some(m);
                            m
                        }
                        EXEC_MODE_VERTEX_ORDER_CCW => {
                            if primitive_mode.is_some() {
                                return Err(AlError::parse(
                                    "shader::tessellation",
                                    "conflicting tessellation primitive/winding ExecutionMode",
                                ));
                            }
                            let m = SpirvTessExecutionMode::VertexOrderCcw;
                            primitive_mode = Some(m);
                            m
                        }
                        EXEC_MODE_POINT_MODE => {
                            if primitive_mode.is_some() {
                                return Err(AlError::parse(
                                    "shader::tessellation",
                                    "conflicting tessellation primitive/winding ExecutionMode",
                                ));
                            }
                            let m = SpirvTessExecutionMode::PointMode;
                            primitive_mode = Some(m);
                            m
                        }
                        other => {
                            return Err(AlError::parse(
                                "shader::tessellation",
                                format!("unexpected tessellation OpExecutionMode {other}"),
                            ));
                        }
                    };
                    execution_modes.push(parsed);
                }
            }
            OP_DECORATE => {
                if ops.len() >= 2 {
                    let target = ops[0];
                    match ops[1] {
                        DEC_PATCH => {
                            patched_var_ids.insert(target);
                        }
                        DEC_BUILTIN => {
                            if let Some(&bi) = ops.get(2) {
                                builtins_used.insert(bi);
                                var_builtins.push((target, bi));
                            }
                        }
                        _ => {}
                    }
                }
            }
            OP_MEMBER_DECORATE => {
                if ops.len() >= 4 && ops[2] == DEC_BUILTIN {
                    builtins_used.insert(ops[3]);
                }
            }
            OP_TYPE_INT => {
                if ops.len() >= 2 {
                    types.insert(ops[0], SpvTypeInfo::Int { width: ops[1] });
                }
            }
            OP_TYPE_FLOAT => {
                if ops.len() >= 2 {
                    types.insert(ops[0], SpvTypeInfo::Float { width: ops[1] });
                }
            }
            OP_TYPE_VECTOR => {
                if ops.len() >= 3 {
                    types.insert(
                        ops[0],
                        SpvTypeInfo::Vector {
                            elem_ty: ops[1],
                            count: ops[2],
                        },
                    );
                }
            }
            OP_TYPE_ARRAY => {
                if ops.len() >= 3 {
                    types.insert(
                        ops[0],
                        SpvTypeInfo::Array {
                            elem_ty: ops[1],
                            len_id: ops[2],
                        },
                    );
                }
            }
            OP_TYPE_POINTER => {
                if ops.len() >= 3 {
                    types.insert(ops[0], SpvTypeInfo::Pointer { pointee_ty: ops[2] });
                }
            }
            OP_CONSTANT => {
                if ops.len() >= 3 {
                    if let Some(SpvTypeInfo::Int { width: 32 }) = types.get(&ops[0]) {
                        u32_consts.insert(ops[1], ops[2]);
                    }
                }
            }
            OP_VARIABLE if ops.len() >= 3 => {
                vars.insert(ops[1], (ops[0], ops[2]));
            }
            _ => {}
        }
        idx += wc;
    }

    if !has_tessellation_capability {
        return Err(AlError::parse(
            "shader::tessellation",
            "tessellation SPIR-V shader missing OpCapability Tessellation",
        ));
    }

    match base.execution_model {
        EXEC_MODEL_TESSELLATION_CONTROL => {
            if output_vertices.is_none() {
                return Err(AlError::parse(
                    "shader::tessellation",
                    "TessellationControl shader missing OpExecutionMode OutputVertices",
                ));
            }
            if domain_mode.is_some() || spacing_mode.is_some() || primitive_mode.is_some() {
                return Err(AlError::parse(
                    "shader::tessellation",
                    "TessellationEvaluation-only OpExecutionMode emitted on TessellationControl",
                ));
            }
        }
        EXEC_MODEL_TESSELLATION_EVALUATION => {
            if output_vertices.is_some() {
                return Err(AlError::parse(
                    "shader::tessellation",
                    "OutputVertices OpExecutionMode is invalid on TessellationEvaluation",
                ));
            }
            if domain_mode.is_none() {
                return Err(AlError::parse(
                    "shader::tessellation",
                    "TessellationEvaluation shader missing domain OpExecutionMode",
                ));
            }
            if domain_mode == Some(SpirvTessExecutionMode::Isolines)
                && matches!(
                    primitive_mode,
                    Some(
                        SpirvTessExecutionMode::VertexOrderCw
                            | SpirvTessExecutionMode::VertexOrderCcw
                    )
                )
            {
                return Err(AlError::parse(
                    "shader::tessellation",
                    "VertexOrderCw/VertexOrderCcw is invalid with Isolines domain",
                ));
            }
        }
        _ => {}
    }

    for (var_id, bi) in var_builtins {
        let Some(&(ptr_ty, storage_class)) = vars.get(&var_id) else {
            continue;
        };
        let Some(&SpvTypeInfo::Pointer { pointee_ty, .. }) = types.get(&ptr_ty) else {
            continue;
        };
        match bi {
            BUILTIN_TESS_LEVEL_OUTER | BUILTIN_TESS_LEVEL_INNER => {
                if !patched_var_ids.contains(&var_id) {
                    return Err(AlError::parse(
                        "shader::tessellation",
                        "TessLevelOuter/TessLevelInner variable missing OpDecorate Patch",
                    ));
                }
                let expected_len = if bi == BUILTIN_TESS_LEVEL_OUTER { 4 } else { 2 };
                let valid_arr = match types.get(&pointee_ty) {
                    Some(&SpvTypeInfo::Array { elem_ty, len_id }) => {
                        matches!(types.get(&elem_ty), Some(&SpvTypeInfo::Float { width: 32 }))
                            && u32_consts.get(&len_id).copied() == Some(expected_len)
                    }
                    _ => false,
                };
                if !valid_arr {
                    return Err(AlError::parse(
                        "shader::tessellation",
                        format!("BuiltIn tess level {bi} must have type float[{expected_len}]"),
                    ));
                }
                let expected_sc = if base.execution_model == EXEC_MODEL_TESSELLATION_CONTROL {
                    SC_OUTPUT
                } else {
                    SC_INPUT
                };
                if storage_class != expected_sc {
                    return Err(AlError::parse(
                        "shader::tessellation",
                        "BuiltIn tess level has invalid storage class for stage",
                    ));
                }
            }
            BUILTIN_TESS_COORD => {
                if base.execution_model != EXEC_MODEL_TESSELLATION_EVALUATION {
                    return Err(AlError::parse(
                        "shader::tessellation",
                        "BuiltIn TessCoord is only valid in TessellationEvaluation",
                    ));
                }
                let is_vec3_f32 = matches!(
                    types.get(&pointee_ty),
                    Some(&SpvTypeInfo::Vector { elem_ty, count: 3 })
                        if matches!(types.get(&elem_ty), Some(&SpvTypeInfo::Float { width: 32 }))
                );
                if storage_class != SC_INPUT || !is_vec3_f32 {
                    return Err(AlError::parse(
                        "shader::tessellation",
                        "BuiltIn TessCoord must be Input vec3<f32>",
                    ));
                }
            }
            BUILTIN_INVOCATION_ID => {
                if base.execution_model != EXEC_MODEL_TESSELLATION_CONTROL {
                    return Err(AlError::parse(
                        "shader::tessellation",
                        "BuiltIn InvocationId in tessellation requires TessellationControl",
                    ));
                }
                if storage_class != SC_INPUT
                    || !matches!(
                        types.get(&pointee_ty),
                        Some(&SpvTypeInfo::Int { width: 32 })
                    )
                {
                    return Err(AlError::parse(
                        "shader::tessellation",
                        "BuiltIn InvocationId must be Input 32-bit integer",
                    ));
                }
            }
            BUILTIN_PATCH_VERTICES
                if storage_class != SC_INPUT
                    || !matches!(
                        types.get(&pointee_ty),
                        Some(&SpvTypeInfo::Int { width: 32 })
                    ) =>
            {
                return Err(AlError::parse(
                    "shader::tessellation",
                    "BuiltIn PatchVertices must be Input 32-bit integer",
                ));
            }
            _ => {}
        }
    }

    Ok(TessellationSpirvReport {
        execution_model: base.execution_model,
        has_tessellation_capability,
        execution_modes,
        output_vertices,
        domain_mode,
        spacing_mode,
        primitive_mode,
        builtins_used,
        patched_var_ids,
    })
}

// ---- SM5 `hs_5_0` & `ds_5_0` Synthetic Bytecode & DXBC Builders ----

fn pack_shex_words(ver_word: u32, body_words: &[u32]) -> Vec<u8> {
    let total_dwords = (2 + body_words.len()) as u32;
    let mut out = Vec::with_capacity((total_dwords as usize) * 4);
    out.extend_from_slice(&ver_word.to_le_bytes());
    out.extend_from_slice(&total_dwords.to_le_bytes());
    for &w in body_words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

const fn encode_sm5_op_1word(opcode: u16, extra_bits_shifted11: u32) -> u32 {
    (1u32 << 24) | (extra_bits_shifted11 << 11) | (opcode as u32)
}

const fn encode_sm5_op_nwords(opcode: u16, dword_len: u32) -> u32 {
    (dword_len << 24) | (opcode as u32)
}

const fn encode_sm5_0d_scalar_op(reg_type: u8) -> u32 {
    1u32 | ((reg_type as u32) << 12)
}

const fn encode_sm5_1d_vec4_mask_op(reg_type: u8, write_mask: u8) -> u32 {
    2u32 | (((write_mask as u32) & 0xF) << 4) | ((reg_type as u32) << 12) | (1u32 << 20)
}

const fn encode_sm5_2d_vec4_mask_op(reg_type: u8, write_mask: u8) -> u32 {
    2u32 | (((write_mask as u32) & 0xF) << 4) | ((reg_type as u32) << 12) | (2u32 << 20)
}

const fn encode_sm5_0d_vec4_mask_op(reg_type: u8, write_mask: u8) -> u32 {
    2u32 | (((write_mask as u32) & 0xF) << 4) | ((reg_type as u32) << 12)
}

/// Builds raw SM5 `hs_5_0` `SHEX` bytecode for the given [`Sm5HullSpec`].
#[must_use]
pub fn build_sm5_hull_shex(spec: &Sm5HullSpec) -> Vec<u8> {
    let mut w = vec![
        // hs_decls
        encode_sm5_op_1word(SM5_RAW_HS_DECLS, 0),
        encode_sm5_op_1word(
            SM5_RAW_DCL_INPUT_CONTROL_POINT_COUNT,
            spec.input_control_point_count,
        ),
        encode_sm5_op_1word(
            SM5_RAW_DCL_OUTPUT_CONTROL_POINT_COUNT,
            spec.output_control_point_count,
        ),
        encode_sm5_op_1word(SM5_RAW_DCL_TESS_DOMAIN, spec.domain.to_sm5_raw()),
        encode_sm5_op_1word(
            SM5_RAW_DCL_TESS_PARTITIONING,
            spec.partitioning.to_sm5_raw(),
        ),
        encode_sm5_op_1word(
            SM5_RAW_DCL_TESS_OUTPUT_PRIMITIVE,
            spec.output_primitive.to_sm5_raw(),
        ),
    ];
    if let Some(max_tf) = spec.max_tessfactor {
        w.push(encode_sm5_op_nwords(SM5_RAW_DCL_HS_MAX_TESSFACTOR, 2));
        w.push(max_tf.to_bits());
    }

    if spec.include_control_point_phase {
        w.push(encode_sm5_op_1word(SM5_RAW_HS_CONTROL_POINT_PHASE, 0));
        // dcl_input vOutputControlPointID
        w.push(encode_sm5_op_nwords(0x5F, 2));
        w.push(encode_sm5_0d_scalar_op(SM5_REG_OUTPUT_CONTROL_POINT_ID));
        // dcl_input vicp[in_cp][0].xyzw
        w.push(encode_sm5_op_nwords(0x5F, 4));
        w.push(encode_sm5_2d_vec4_mask_op(SM5_REG_INPUT_CONTROL_POINT, 0xF));
        w.push(spec.input_control_point_count);
        w.push(0);
        // dcl_output o0.xyzw
        w.push(encode_sm5_op_nwords(0x65, 3));
        w.push(encode_sm5_1d_vec4_mask_op(2, 0xF));
        w.push(0);
        // ret
        w.push(encode_sm5_op_1word(0x3E, 0));
    }

    for &inst_count in &spec.fork_phase_instance_counts {
        w.push(encode_sm5_op_1word(SM5_RAW_HS_FORK_PHASE, 0));
        if let Some(cnt) = inst_count {
            w.push(encode_sm5_op_nwords(
                SM5_RAW_DCL_HS_FORK_PHASE_INSTANCE_COUNT,
                2,
            ));
            w.push(cnt);
        }
        // dcl_input vForkInstanceID
        w.push(encode_sm5_op_nwords(0x5F, 2));
        w.push(encode_sm5_0d_scalar_op(SM5_REG_INPUT_FORK_INSTANCE_ID));
        // dcl_output_siv o0.x, final*EdgeTessFactor
        let edge_sem = match spec.domain {
            TessellatorDomain::Isoline => Sm5TessFactorSemantic::FinalLineDetail,
            TessellatorDomain::Tri => Sm5TessFactorSemantic::FinalTriEdge,
            TessellatorDomain::Quad => Sm5TessFactorSemantic::FinalQuadEdge,
        };
        w.push(encode_sm5_op_nwords(0x67, 4));
        w.push(encode_sm5_1d_vec4_mask_op(2, 0x1));
        w.push(0);
        w.push(edge_sem.to_sb_name());
        w.push(encode_sm5_op_1word(0x3E, 0));
    }

    for &inst_count in &spec.join_phase_instance_counts {
        w.push(encode_sm5_op_1word(SM5_RAW_HS_JOIN_PHASE, 0));
        if let Some(cnt) = inst_count {
            w.push(encode_sm5_op_nwords(
                SM5_RAW_DCL_HS_JOIN_PHASE_INSTANCE_COUNT,
                2,
            ));
            w.push(cnt);
        }
        // dcl_input vJoinInstanceID
        w.push(encode_sm5_op_nwords(0x5F, 2));
        w.push(encode_sm5_0d_scalar_op(SM5_REG_INPUT_JOIN_INSTANCE_ID));
        w.push(encode_sm5_op_1word(0x3E, 0));
    }

    pack_shex_words(0x0003_0050, &w)
}

/// Builds raw SM5 `ds_5_0` `SHEX` bytecode for the given [`Sm5DomainSpec`].
#[must_use]
pub fn build_sm5_domain_shex(spec: &Sm5DomainSpec) -> Vec<u8> {
    let mut w = Vec::new();
    if let Some(in_cp) = spec.input_control_point_count {
        w.push(encode_sm5_op_1word(
            SM5_RAW_DCL_INPUT_CONTROL_POINT_COUNT,
            in_cp,
        ));
    }
    w.push(encode_sm5_op_1word(
        SM5_RAW_DCL_TESS_DOMAIN,
        spec.domain.to_sm5_raw(),
    ));
    // dcl_input vDomain.xyz
    w.push(encode_sm5_op_nwords(0x5F, 2));
    w.push(encode_sm5_0d_vec4_mask_op(SM5_REG_INPUT_DOMAIN_POINT, 0x7));
    // dcl_input vpc[0].xyzw
    w.push(encode_sm5_op_nwords(0x5F, 3));
    w.push(encode_sm5_1d_vec4_mask_op(
        SM5_REG_INPUT_PATCH_CONSTANT,
        0xF,
    ));
    w.push(0);
    if spec.emit_tess_factor_siv_input {
        let edge_sem = match spec.domain {
            TessellatorDomain::Isoline => Sm5TessFactorSemantic::FinalLineDensity,
            TessellatorDomain::Tri => Sm5TessFactorSemantic::FinalTriEdge,
            TessellatorDomain::Quad => Sm5TessFactorSemantic::FinalQuadEdge,
        };
        w.push(encode_sm5_op_nwords(0x61, 4));
        w.push(encode_sm5_1d_vec4_mask_op(
            SM5_REG_INPUT_PATCH_CONSTANT,
            0x1,
        ));
        w.push(1);
        w.push(edge_sem.to_sb_name());
    }
    if let Some(in_cp) = spec.input_control_point_count {
        // dcl_input vicp[in_cp][0].xyzw
        w.push(encode_sm5_op_nwords(0x5F, 4));
        w.push(encode_sm5_2d_vec4_mask_op(SM5_REG_INPUT_CONTROL_POINT, 0xF));
        w.push(in_cp);
        w.push(0);
    }
    // dcl_output_siv o0.xyzw, position
    w.push(encode_sm5_op_nwords(0x67, 4));
    w.push(encode_sm5_1d_vec4_mask_op(2, 0xF));
    w.push(0);
    w.push(1);
    w.push(encode_sm5_op_1word(0x3E, 0));

    pack_shex_words(0x0004_0050, &w)
}

/// Builds a complete synthetic `hs_5_0` `DXBC` container.
#[must_use]
pub fn build_sm5_hull_dxbc(spec: &Sm5HullSpec) -> Vec<u8> {
    let isgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let osgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let shex = build_sm5_hull_shex(spec);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

/// Builds a complete synthetic `ds_5_0` `DXBC` container.
#[must_use]
pub fn build_sm5_domain_dxbc(spec: &Sm5DomainSpec) -> Vec<u8> {
    let isgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let osgn = encode_dxbc_signature_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    let shex = build_sm5_domain_shex(spec);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

/// Convenience helper parsing an HS DXBC container and returning its parsed metadata.
pub fn parse_hs_dxbc_bytes(dxbc_bytes: &[u8]) -> Result<HullShaderMetadata, AlError> {
    let container = parse_dxbc_container(dxbc_bytes)?;
    parse_dxbc_hull_metadata(&container)
}

/// Convenience helper parsing a DS DXBC container and returning its parsed metadata.
pub fn parse_ds_dxbc_bytes(dxbc_bytes: &[u8]) -> Result<DomainShaderMetadata, AlError> {
    let container = parse_dxbc_container(dxbc_bytes)?;
    parse_dxbc_domain_metadata(&container)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_hs_spec(
        domain: TessellatorDomain,
        partitioning: TessellatorPartitioning,
        output_primitive: TessellatorOutputPrimitive,
        in_cp: u32,
        out_cp: u32,
    ) -> Sm5HullSpec {
        Sm5HullSpec {
            input_control_point_count: in_cp,
            output_control_point_count: out_cp,
            domain,
            partitioning,
            output_primitive,
            max_tessfactor: Some(32.0),
            include_control_point_phase: true,
            fork_phase_instance_counts: vec![Some(3)],
            join_phase_instance_counts: vec![],
        }
    }

    #[test]
    fn parses_all_sm5_domains_partitionings_and_output_primitives() {
        let domains = [
            TessellatorDomain::Isoline,
            TessellatorDomain::Tri,
            TessellatorDomain::Quad,
        ];
        let partitionings = [
            TessellatorPartitioning::Integer,
            TessellatorPartitioning::Pow2,
            TessellatorPartitioning::FractionalOdd,
            TessellatorPartitioning::FractionalEven,
        ];

        for domain in domains {
            let valid_prims: &[TessellatorOutputPrimitive] = match domain {
                TessellatorDomain::Isoline => &[
                    TessellatorOutputPrimitive::Point,
                    TessellatorOutputPrimitive::Line,
                ],
                TessellatorDomain::Tri | TessellatorDomain::Quad => &[
                    TessellatorOutputPrimitive::Point,
                    TessellatorOutputPrimitive::TriangleCw,
                    TessellatorOutputPrimitive::TriangleCcw,
                ],
            };
            let cp = domain.default_control_point_count();
            for partitioning in partitionings {
                for &prim in valid_prims {
                    let hs_dxbc =
                        build_sm5_hull_dxbc(&sample_hs_spec(domain, partitioning, prim, cp, cp));
                    let hs_meta = parse_hs_dxbc_bytes(&hs_dxbc).expect("parse HS DXBC");
                    assert_eq!(hs_meta.domain, domain);
                    assert_eq!(hs_meta.partitioning, partitioning);
                    assert_eq!(hs_meta.output_primitive, prim);
                    assert_eq!(hs_meta.input_control_point_count, cp);
                    assert_eq!(hs_meta.output_control_point_count, cp);
                    assert_eq!(hs_meta.max_tessfactor, 32.0);
                    assert_eq!(hs_meta.fork_phase_instance_counts, vec![3]);
                    assert!(hs_meta.reads_output_control_point_id);
                    assert!(hs_meta.reads_fork_instance_id);

                    let ds_dxbc = build_sm5_domain_dxbc(&Sm5DomainSpec {
                        domain,
                        input_control_point_count: Some(cp),
                        emit_tess_factor_siv_input: true,
                    });
                    let ds_meta = parse_ds_dxbc_bytes(&ds_dxbc).expect("parse DS DXBC");
                    assert_eq!(ds_meta.domain, domain);
                    assert_eq!(ds_meta.input_control_point_count, Some(cp));
                    assert!(ds_meta.reads_domain_point);
                    assert!(ds_meta.reads_patch_constants);
                    assert_eq!(ds_meta.input_tess_factor_semantics.len(), 1);

                    let hs_modes =
                        lower_hs_metadata_to_spirv_modes(&hs_meta).expect("lower HS modes");
                    assert_eq!(hs_modes, vec![SpirvTessExecutionMode::OutputVertices(cp)]);

                    let ds_modes = lower_ds_metadata_to_spirv_modes(&ds_meta, Some(&hs_meta))
                        .expect("lower DS modes");
                    assert_eq!(ds_modes[0], domain.to_spirv_mode());
                    assert_eq!(ds_modes[1], partitioning.to_spirv_mode());
                    assert_eq!(ds_modes.get(2).copied(), prim.to_spirv_mode());

                    let (hs_spv, ds_spv) = build_passthrough_hs_ds_pair_spirv(&hs_meta, &ds_meta)
                        .expect("build valid HS/DS SPIR-V pair");
                    let hs_rep =
                        validate_tessellation_spirv(&hs_spv.words).expect("validate HS SPIR-V");
                    let ds_rep =
                        validate_tessellation_spirv(&ds_spv.words).expect("validate DS SPIR-V");
                    assert_eq!(hs_rep.execution_model, EXEC_MODEL_TESSELLATION_CONTROL);
                    assert_eq!(hs_rep.output_vertices, Some(cp));
                    assert_eq!(ds_rep.execution_model, EXEC_MODEL_TESSELLATION_EVALUATION);
                    assert_eq!(ds_rep.domain_mode, Some(domain.to_spirv_mode()));
                    assert_eq!(ds_rep.spacing_mode, Some(partitioning.to_spirv_mode()));
                    assert_eq!(ds_rep.primitive_mode, prim.to_spirv_mode());
                }
            }
        }
    }

    #[test]
    fn supports_all_control_point_counts_1_through_32_and_rejects_invalid() {
        for cp in 1..=32u32 {
            let hs_dxbc = build_sm5_hull_dxbc(&sample_hs_spec(
                TessellatorDomain::Quad,
                TessellatorPartitioning::FractionalEven,
                TessellatorOutputPrimitive::TriangleCcw,
                cp,
                cp,
            ));
            let hs_meta = parse_hs_dxbc_bytes(&hs_dxbc).expect("valid control point count");
            assert_eq!(hs_meta.input_control_point_count, cp);
            assert_eq!(hs_meta.output_control_point_count, cp);
            let modes = lower_hs_metadata_to_spirv_modes(&hs_meta).unwrap();
            assert_eq!(modes, vec![SpirvTessExecutionMode::OutputVertices(cp)]);

            if matches!(cp, 1 | 2 | 3 | 4 | 16 | 32) {
                let ds_dxbc = build_sm5_domain_dxbc(&Sm5DomainSpec {
                    domain: TessellatorDomain::Quad,
                    input_control_point_count: Some(cp),
                    emit_tess_factor_siv_input: false,
                });
                let ds_meta = parse_ds_dxbc_bytes(&ds_dxbc).unwrap();
                let (hs_spv, ds_spv) =
                    build_passthrough_hs_ds_pair_spirv(&hs_meta, &ds_meta).unwrap();
                let hs_rep = validate_tessellation_spirv(&hs_spv.words).unwrap();
                let ds_rep = validate_tessellation_spirv(&ds_spv.words).unwrap();
                assert_eq!(hs_rep.output_vertices, Some(cp));
                assert!(ds_rep.builtins_used.contains(&BUILTIN_TESS_COORD));
            }
        }

        // Control point counts 0 and 33 must be rejected for both input and output.
        for bad_cp in [0u32, 33u32] {
            let bad_in = build_sm5_hull_shex(&sample_hs_spec(
                TessellatorDomain::Tri,
                TessellatorPartitioning::Integer,
                TessellatorOutputPrimitive::TriangleCw,
                bad_cp,
                3,
            ));
            assert!(parse_shex_hull_metadata(&bad_in).is_err());

            let bad_out = build_sm5_hull_shex(&sample_hs_spec(
                TessellatorDomain::Tri,
                TessellatorPartitioning::Integer,
                TessellatorOutputPrimitive::TriangleCw,
                3,
                bad_cp,
            ));
            assert!(parse_shex_hull_metadata(&bad_out).is_err());

            let bad_ds = build_sm5_domain_shex(&Sm5DomainSpec {
                domain: TessellatorDomain::Tri,
                input_control_point_count: Some(bad_cp),
                emit_tess_factor_siv_input: false,
            });
            assert!(parse_shex_domain_metadata(&bad_ds).is_err());
        }
    }

    #[test]
    fn clamps_max_tessfactor_across_edge_cases() {
        assert_eq!(clamp_max_tessfactor(-10.0), 1.0);
        assert_eq!(clamp_max_tessfactor(0.0), 1.0);
        assert_eq!(clamp_max_tessfactor(0.25), 1.0);
        assert_eq!(clamp_max_tessfactor(1.0), 1.0);
        assert_eq!(clamp_max_tessfactor(15.5), 15.5);
        assert_eq!(clamp_max_tessfactor(64.0), 64.0);
        assert_eq!(clamp_max_tessfactor(128.0), 64.0);
        assert_eq!(clamp_max_tessfactor(f32::INFINITY), 64.0);
        assert_eq!(clamp_max_tessfactor(f32::NEG_INFINITY), 1.0);
        assert_eq!(clamp_max_tessfactor(f32::NAN), 1.0);

        let over = build_sm5_hull_shex(&Sm5HullSpec {
            max_tessfactor: Some(256.0),
            ..sample_hs_spec(
                TessellatorDomain::Tri,
                TessellatorPartitioning::Pow2,
                TessellatorOutputPrimitive::TriangleCw,
                3,
                3,
            )
        });
        let over_meta = parse_shex_hull_metadata(&over).unwrap();
        assert_eq!(over_meta.raw_max_tessfactor, Some(256.0));
        assert_eq!(over_meta.max_tessfactor, 64.0);

        let under = build_sm5_hull_shex(&Sm5HullSpec {
            max_tessfactor: Some(0.0),
            ..sample_hs_spec(
                TessellatorDomain::Tri,
                TessellatorPartitioning::Pow2,
                TessellatorOutputPrimitive::TriangleCw,
                3,
                3,
            )
        });
        let under_meta = parse_shex_hull_metadata(&under).unwrap();
        assert_eq!(under_meta.raw_max_tessfactor, Some(0.0));
        assert_eq!(under_meta.max_tessfactor, 1.0);

        let omitted = build_sm5_hull_shex(&Sm5HullSpec {
            max_tessfactor: None,
            ..sample_hs_spec(
                TessellatorDomain::Tri,
                TessellatorPartitioning::Integer,
                TessellatorOutputPrimitive::TriangleCw,
                3,
                3,
            )
        });
        let omitted_meta = parse_shex_hull_metadata(&omitted).unwrap();
        assert_eq!(omitted_meta.raw_max_tessfactor, None);
        assert_eq!(omitted_meta.max_tessfactor, 64.0);
    }

    #[test]
    fn scans_hs_phases_with_multiple_forks_and_join_and_rejects_bad_orders() {
        let shex = build_sm5_hull_shex(&Sm5HullSpec {
            input_control_point_count: 4,
            output_control_point_count: 4,
            domain: TessellatorDomain::Quad,
            partitioning: TessellatorPartitioning::FractionalOdd,
            output_primitive: TessellatorOutputPrimitive::TriangleCw,
            max_tessfactor: Some(64.0),
            include_control_point_phase: true,
            fork_phase_instance_counts: vec![Some(4), None, Some(2)],
            join_phase_instance_counts: vec![Some(2)],
        });
        let meta = parse_shex_hull_metadata(&shex).expect("parse multi-phase HS");
        assert_eq!(meta.phases.len(), 6);
        assert_eq!(meta.phases[0].kind, HsPhaseKind::Decls);
        assert_eq!(meta.phases[1].kind, HsPhaseKind::ControlPoint);
        assert_eq!(meta.phases[2].kind, HsPhaseKind::Fork);
        assert_eq!(meta.phases[2].instance_count, Some(4));
        assert_eq!(meta.phases[3].kind, HsPhaseKind::Fork);
        assert_eq!(meta.phases[3].instance_count, None);
        assert_eq!(meta.phases[4].kind, HsPhaseKind::Fork);
        assert_eq!(meta.phases[4].instance_count, Some(2));
        assert_eq!(meta.phases[5].kind, HsPhaseKind::Join);
        assert_eq!(meta.phases[5].instance_count, Some(2));
        assert_eq!(meta.fork_phase_instance_counts, vec![4, 1, 2]);
        assert_eq!(meta.join_phase_instance_counts, vec![2]);
        assert!(meta.reads_join_instance_id);
        assert!(meta.phases[1..].iter().all(|p| p.has_ret));

        // Reject join before fork.
        let bad_order = pack_shex_words(
            0x0003_0050,
            &[
                encode_sm5_op_1word(SM5_RAW_HS_DECLS, 0),
                encode_sm5_op_1word(SM5_RAW_DCL_INPUT_CONTROL_POINT_COUNT, 3),
                encode_sm5_op_1word(SM5_RAW_DCL_OUTPUT_CONTROL_POINT_COUNT, 3),
                encode_sm5_op_1word(SM5_RAW_DCL_TESS_DOMAIN, 2),
                encode_sm5_op_1word(SM5_RAW_DCL_TESS_PARTITIONING, 1),
                encode_sm5_op_1word(SM5_RAW_DCL_TESS_OUTPUT_PRIMITIVE, 3),
                encode_sm5_op_1word(SM5_RAW_HS_JOIN_PHASE, 0),
                encode_sm5_op_1word(0x3E, 0),
                encode_sm5_op_1word(SM5_RAW_HS_FORK_PHASE, 0),
                encode_sm5_op_1word(0x3E, 0),
            ],
        );
        assert!(parse_shex_hull_metadata(&bad_order).is_err());

        // Reject fork instance count placed inside hs_decls.
        let misplaced_inst = pack_shex_words(
            0x0003_0050,
            &[
                encode_sm5_op_1word(SM5_RAW_HS_DECLS, 0),
                encode_sm5_op_1word(SM5_RAW_DCL_INPUT_CONTROL_POINT_COUNT, 3),
                encode_sm5_op_1word(SM5_RAW_DCL_OUTPUT_CONTROL_POINT_COUNT, 3),
                encode_sm5_op_1word(SM5_RAW_DCL_TESS_DOMAIN, 2),
                encode_sm5_op_1word(SM5_RAW_DCL_TESS_PARTITIONING, 1),
                encode_sm5_op_1word(SM5_RAW_DCL_TESS_OUTPUT_PRIMITIVE, 3),
                encode_sm5_op_nwords(SM5_RAW_DCL_HS_FORK_PHASE_INSTANCE_COUNT, 2),
                3,
            ],
        );
        assert!(parse_shex_hull_metadata(&misplaced_inst).is_err());
    }

    #[test]
    fn spirv_passthrough_includes_all_required_builtins_patch_decorations_and_modes() {
        let cfg = TessellationPassthroughConfig {
            domain: TessellatorDomain::Tri,
            partitioning: TessellatorPartitioning::FractionalOdd,
            output_primitive: TessellatorOutputPrimitive::TriangleCcw,
            input_control_point_count: 3,
            output_control_point_count: 4,
            max_tessfactor: 16.0,
            default_outer_tess_level: [4.0, 4.0, 4.0, 1.0],
            default_inner_tess_level: [3.0, 1.0],
            passthrough_vertex_attr_locations: 2,
            emit_patch_constant_user_output: true,
        };
        let hs_spv = build_passthrough_hs_spirv(&cfg).expect("build HS SPIR-V");
        let ds_spv = build_passthrough_ds_spirv(&cfg).expect("build DS SPIR-V");

        assert_eq!(hs_spv.words[0], SPIRV_MAGIC);
        assert_eq!(hs_spv.words[1], SPIRV_VERSION_1_5);
        assert!(hs_spv.validation.selection_merge_count >= 1);
        assert_eq!(
            hs_spv.validation.execution_model,
            EXEC_MODEL_TESSELLATION_CONTROL
        );
        assert_eq!(
            ds_spv.validation.execution_model,
            EXEC_MODEL_TESSELLATION_EVALUATION
        );

        let hs_rep = validate_tessellation_spirv(&hs_spv.words).unwrap();
        assert!(hs_rep.has_tessellation_capability);
        assert_eq!(hs_rep.output_vertices, Some(4));
        assert!(hs_rep.builtins_used.contains(&BUILTIN_POSITION));
        assert!(hs_rep.builtins_used.contains(&BUILTIN_INVOCATION_ID));
        assert!(hs_rep.builtins_used.contains(&BUILTIN_PATCH_VERTICES));
        assert!(hs_rep.builtins_used.contains(&BUILTIN_TESS_LEVEL_OUTER));
        assert!(hs_rep.builtins_used.contains(&BUILTIN_TESS_LEVEL_INNER));
        assert_eq!(hs_rep.patched_var_ids.len(), 3);

        let ds_rep = validate_tessellation_spirv(&ds_spv.words).unwrap();
        assert!(ds_rep.has_tessellation_capability);
        assert_eq!(ds_rep.domain_mode, Some(SpirvTessExecutionMode::Triangles));
        assert_eq!(
            ds_rep.spacing_mode,
            Some(SpirvTessExecutionMode::SpacingFractionalOdd)
        );
        assert_eq!(
            ds_rep.primitive_mode,
            Some(SpirvTessExecutionMode::VertexOrderCcw)
        );
        assert!(ds_rep.builtins_used.contains(&BUILTIN_POSITION));
        assert!(ds_rep.builtins_used.contains(&BUILTIN_TESS_COORD));
        assert!(ds_rep.builtins_used.contains(&BUILTIN_PATCH_VERTICES));
        assert!(ds_rep.builtins_used.contains(&BUILTIN_TESS_LEVEL_OUTER));
        assert!(ds_rep.builtins_used.contains(&BUILTIN_TESS_LEVEL_INNER));
        assert_eq!(ds_rep.patched_var_ids.len(), 3);
    }

    #[test]
    fn validator_rejects_missing_patch_decoration_or_incompatible_pair() {
        let cfg = TessellationPassthroughConfig {
            domain: TessellatorDomain::Quad,
            partitioning: TessellatorPartitioning::Integer,
            output_primitive: TessellatorOutputPrimitive::TriangleCw,
            input_control_point_count: 4,
            output_control_point_count: 4,
            max_tessfactor: 64.0,
            default_outer_tess_level: [2.0; 4],
            default_inner_tess_level: [2.0; 2],
            passthrough_vertex_attr_locations: 0,
            emit_patch_constant_user_output: false,
        };
        let mut hs_words = build_passthrough_hs_spirv(&cfg).unwrap().words;
        // Strip OpDecorate <id> Patch (replace with OpDecorate <id> 0/RelaxedPrecision)
        let mut idx = 5usize;
        let mut stripped = false;
        while idx < hs_words.len() {
            let wc = (hs_words[idx] >> 16) as usize;
            let op = (hs_words[idx] & 0xFFFF) as u16;
            if op == OP_DECORATE && wc >= 3 && hs_words[idx + 2] == DEC_PATCH {
                hs_words[idx + 2] = 0;
                stripped = true;
                break;
            }
            idx += wc;
        }
        assert!(stripped);
        assert!(validate_tessellation_spirv(&hs_words).is_err());

        // Incompatible domain/output_primitive combinations must fail cleanly.
        let bad_iso = build_sm5_hull_shex(&sample_hs_spec(
            TessellatorDomain::Isoline,
            TessellatorPartitioning::Integer,
            TessellatorOutputPrimitive::TriangleCw,
            2,
            2,
        ));
        assert!(parse_shex_hull_metadata(&bad_iso).is_err());

        let bad_tri = build_sm5_hull_shex(&sample_hs_spec(
            TessellatorDomain::Tri,
            TessellatorPartitioning::Integer,
            TessellatorOutputPrimitive::Line,
            3,
            3,
        ));
        assert!(parse_shex_hull_metadata(&bad_tri).is_err());

        // Mismatched HS/DS pair must fail lowering.
        let hs_meta = parse_shex_hull_metadata(&build_sm5_hull_shex(&sample_hs_spec(
            TessellatorDomain::Tri,
            TessellatorPartitioning::Integer,
            TessellatorOutputPrimitive::TriangleCw,
            3,
            3,
        )))
        .unwrap();
        let ds_wrong_domain = parse_shex_domain_metadata(&build_sm5_domain_shex(&Sm5DomainSpec {
            domain: TessellatorDomain::Quad,
            input_control_point_count: Some(3),
            emit_tess_factor_siv_input: false,
        }))
        .unwrap();
        assert!(lower_ds_metadata_to_spirv_modes(&ds_wrong_domain, Some(&hs_meta)).is_err());

        let ds_wrong_cp = parse_shex_domain_metadata(&build_sm5_domain_shex(&Sm5DomainSpec {
            domain: TessellatorDomain::Tri,
            input_control_point_count: Some(4),
            emit_tess_factor_siv_input: false,
        }))
        .unwrap();
        assert!(lower_ds_metadata_to_spirv_modes(&ds_wrong_cp, Some(&hs_meta)).is_err());
    }

    #[test]
    fn ds_without_paired_hs_uses_clean_defaults_and_respects_overrides() {
        let mut ds = parse_shex_domain_metadata(&build_sm5_domain_shex(&Sm5DomainSpec {
            domain: TessellatorDomain::Isoline,
            input_control_point_count: None,
            emit_tess_factor_siv_input: false,
        }))
        .expect("parse minimal DS without explicit input CP count");
        assert_eq!(ds.input_control_point_count, None);
        let iso_modes = lower_ds_metadata_to_spirv_modes(&ds, None).unwrap();
        assert_eq!(
            iso_modes,
            vec![
                SpirvTessExecutionMode::Isolines,
                SpirvTessExecutionMode::SpacingEqual,
            ]
        );

        ds.partitioning_override = Some(TessellatorPartitioning::FractionalEven);
        ds.output_primitive_override = Some(TessellatorOutputPrimitive::Point);
        let override_modes = lower_ds_metadata_to_spirv_modes(&ds, None).unwrap();
        assert_eq!(
            override_modes,
            vec![
                SpirvTessExecutionMode::Isolines,
                SpirvTessExecutionMode::SpacingFractionalEven,
                SpirvTessExecutionMode::PointMode,
            ]
        );
    }

    #[test]
    fn encodes_exact_spirv_execution_modes_and_handles_dcl_indexrange() {
        assert_eq!(
            SpirvTessExecutionMode::OutputVertices(16).encode_op_execution_mode(7),
            vec![(4 << 16) | 16, 7, 26, 16]
        );
        assert_eq!(
            SpirvTessExecutionMode::Triangles.encode_op_execution_mode(7),
            vec![(3 << 16) | 16, 7, 22]
        );
        assert_eq!(
            SpirvTessExecutionMode::Quads.encode_op_execution_mode(7),
            vec![(3 << 16) | 16, 7, 24]
        );
        assert_eq!(
            SpirvTessExecutionMode::Isolines.encode_op_execution_mode(7),
            vec![(3 << 16) | 16, 7, 25]
        );
        assert_eq!(
            SpirvTessExecutionMode::SpacingEqual.encode_op_execution_mode(7),
            vec![(3 << 16) | 16, 7, 1]
        );
        assert_eq!(
            SpirvTessExecutionMode::SpacingFractionalEven.encode_op_execution_mode(7),
            vec![(3 << 16) | 16, 7, 2]
        );
        assert_eq!(
            SpirvTessExecutionMode::SpacingFractionalOdd.encode_op_execution_mode(7),
            vec![(3 << 16) | 16, 7, 3]
        );
        assert_eq!(
            SpirvTessExecutionMode::VertexOrderCw.encode_op_execution_mode(7),
            vec![(3 << 16) | 16, 7, 4]
        );
        assert_eq!(
            SpirvTessExecutionMode::VertexOrderCcw.encode_op_execution_mode(7),
            vec![(3 << 16) | 16, 7, 5]
        );
        assert_eq!(
            SpirvTessExecutionMode::PointMode.encode_op_execution_mode(7),
            vec![(3 << 16) | 16, 7, 10]
        );

        // Verify dcl_indexrange (0x69) with scalar range=3 does not break SM5 parsing.
        let shex = pack_shex_words(
            0x0003_0050,
            &[
                encode_sm5_op_1word(SM5_RAW_HS_DECLS, 0),
                encode_sm5_op_1word(SM5_RAW_DCL_INPUT_CONTROL_POINT_COUNT, 3),
                encode_sm5_op_1word(SM5_RAW_DCL_OUTPUT_CONTROL_POINT_COUNT, 3),
                encode_sm5_op_1word(SM5_RAW_DCL_TESS_DOMAIN, 2),
                encode_sm5_op_1word(SM5_RAW_DCL_TESS_PARTITIONING, 1),
                encode_sm5_op_1word(SM5_RAW_DCL_TESS_OUTPUT_PRIMITIVE, 3),
                encode_sm5_op_1word(SM5_RAW_HS_CONTROL_POINT_PHASE, 0),
                encode_sm5_op_nwords(0x69, 4),
                encode_sm5_1d_vec4_mask_op(2, 0xF),
                0,
                3,
                encode_sm5_op_1word(0x3E, 0),
            ],
        );
        let meta = parse_shex_hull_metadata(&shex).expect("dcl_indexrange HS parses cleanly");
        assert_eq!(meta.output_control_point_count, 3);
        assert_eq!(
            lower_hs_tessellator_modes_for_ds(&meta).unwrap(),
            vec![
                SpirvTessExecutionMode::Triangles,
                SpirvTessExecutionMode::SpacingEqual,
                SpirvTessExecutionMode::VertexOrderCw,
            ]
        );
    }

    #[test]
    fn validator_rejects_invalid_tessellation_spirv_modes_and_builtins() {
        let cfg = TessellationPassthroughConfig {
            domain: TessellatorDomain::Tri,
            partitioning: TessellatorPartitioning::Integer,
            output_primitive: TessellatorOutputPrimitive::TriangleCw,
            input_control_point_count: 3,
            output_control_point_count: 3,
            max_tessfactor: 64.0,
            default_outer_tess_level: [1.0; 4],
            default_inner_tess_level: [1.0; 2],
            passthrough_vertex_attr_locations: 0,
            emit_patch_constant_user_output: false,
        };

        // 1. Replace OpCapability Tessellation (3) with OpCapability Shader (1).
        let mut no_tess_cap = build_passthrough_hs_spirv(&cfg).unwrap().words;
        let mut idx = 5usize;
        while idx < no_tess_cap.len() {
            let wc = (no_tess_cap[idx] >> 16) as usize;
            let op = (no_tess_cap[idx] & 0xFFFF) as u16;
            if op == OP_CAPABILITY && no_tess_cap.get(idx + 1) == Some(&CAP_TESSELLATION) {
                no_tess_cap[idx + 1] = CAP_SHADER;
                break;
            }
            idx += wc;
        }
        assert!(validate_tessellation_spirv(&no_tess_cap).is_err());

        // 2. Replace OutputVertices mode on HS with Triangles mode (invalid on TessellationControl).
        let mut bad_hs_mode = build_passthrough_hs_spirv(&cfg).unwrap().words;
        let mut idx = 5usize;
        while idx < bad_hs_mode.len() {
            let wc = (bad_hs_mode[idx] >> 16) as usize;
            let op = (bad_hs_mode[idx] & 0xFFFF) as u16;
            if op == OP_EXECUTION_MODE
                && bad_hs_mode.get(idx + 2) == Some(&EXEC_MODE_OUTPUT_VERTICES)
            {
                bad_hs_mode[idx + 2] = EXEC_MODE_TRIANGLES;
                break;
            }
            idx += wc;
        }
        assert!(validate_tessellation_spirv(&bad_hs_mode).is_err());

        // 3. Reject Isolines + VertexOrderCw in DS SPIR-V.
        let iso_cfg = TessellationPassthroughConfig {
            domain: TessellatorDomain::Isoline,
            output_primitive: TessellatorOutputPrimitive::Line,
            input_control_point_count: 2,
            output_control_point_count: 2,
            ..cfg
        };
        let mut bad_iso_ds = build_passthrough_ds_spirv(&iso_cfg).unwrap().words;
        let mut idx = 5usize;
        while idx < bad_iso_ds.len() {
            let wc = (bad_iso_ds[idx] >> 16) as usize;
            let op = (bad_iso_ds[idx] & 0xFFFF) as u16;
            if op == OP_EXECUTION_MODE && bad_iso_ds.get(idx + 2) == Some(&EXEC_MODE_SPACING_EQUAL)
            {
                bad_iso_ds[idx + 2] = EXEC_MODE_VERTEX_ORDER_CW;
                break;
            }
            idx += wc;
        }
        assert!(validate_tessellation_spirv(&bad_iso_ds).is_err());
    }
}

#[cfg(test)]
mod spv16_spec_audit_tests {
    use super::*;

    /// Locks down all SPIR-V 1.6 opcodes, enums, and GLSL.std.450 IDs against
    /// official Khronos SPIRV-Headers unified1 grammar JSONs.
    #[test]
    fn tessellation_constants_match_khronos_spv16_spec() {
        assert_eq!(OP_MEMORY_MODEL, 14, "Opcode::OpMemoryModel");
        assert_eq!(OP_ENTRY_POINT, 15, "Opcode::OpEntryPoint");
        assert_eq!(OP_EXECUTION_MODE, 16, "Opcode::OpExecutionMode");
        assert_eq!(OP_CAPABILITY, 17, "Opcode::OpCapability");
        assert_eq!(OP_TYPE_VOID, 19, "Opcode::OpTypeVoid");
        assert_eq!(OP_TYPE_BOOL, 20, "Opcode::OpTypeBool");
        assert_eq!(OP_TYPE_INT, 21, "Opcode::OpTypeInt");
        assert_eq!(OP_TYPE_FLOAT, 22, "Opcode::OpTypeFloat");
        assert_eq!(OP_TYPE_VECTOR, 23, "Opcode::OpTypeVector");
        assert_eq!(OP_TYPE_ARRAY, 28, "Opcode::OpTypeArray");
        assert_eq!(OP_TYPE_STRUCT, 30, "Opcode::OpTypeStruct");
        assert_eq!(OP_TYPE_POINTER, 32, "Opcode::OpTypePointer");
        assert_eq!(OP_TYPE_FUNCTION, 33, "Opcode::OpTypeFunction");
        assert_eq!(OP_CONSTANT, 43, "Opcode::OpConstant");
        assert_eq!(OP_FUNCTION, 54, "Opcode::OpFunction");
        assert_eq!(OP_FUNCTION_END, 56, "Opcode::OpFunctionEnd");
        assert_eq!(OP_VARIABLE, 59, "Opcode::OpVariable");
        assert_eq!(OP_LOAD, 61, "Opcode::OpLoad");
        assert_eq!(OP_STORE, 62, "Opcode::OpStore");
        assert_eq!(OP_ACCESS_CHAIN, 65, "Opcode::OpAccessChain");
        assert_eq!(OP_DECORATE, 71, "Opcode::OpDecorate");
        assert_eq!(OP_MEMBER_DECORATE, 72, "Opcode::OpMemberDecorate");
        assert_eq!(OP_COMPOSITE_CONSTRUCT, 80, "Opcode::OpCompositeConstruct");
        assert_eq!(OP_COMPOSITE_EXTRACT, 81, "Opcode::OpCompositeExtract");
        assert_eq!(OP_F_ADD, 129, "Opcode::OpFAdd");
        assert_eq!(OP_F_SUB, 131, "Opcode::OpFSub");
        assert_eq!(OP_F_MUL, 133, "Opcode::OpFMul");
        assert_eq!(OP_SELECT, 169, "Opcode::OpSelect");
        assert_eq!(OP_I_EQUAL, 170, "Opcode::OpIEqual");
        assert_eq!(OP_U_LESS_THAN, 176, "Opcode::OpULessThan");
        assert_eq!(OP_SELECTION_MERGE, 247, "Opcode::OpSelectionMerge");
        assert_eq!(OP_LABEL, 248, "Opcode::OpLabel");
        assert_eq!(OP_BRANCH, 249, "Opcode::OpBranch");
        assert_eq!(OP_BRANCH_CONDITIONAL, 250, "Opcode::OpBranchConditional");
        assert_eq!(OP_RETURN, 253, "Opcode::OpReturn");
        assert_eq!(CAP_SHADER, 1, "Capability::Shader");
        assert_eq!(CAP_TESSELLATION, 3, "Capability::Tessellation");
        assert_eq!(
            EXEC_MODEL_TESSELLATION_CONTROL, 1,
            "ExecutionModel::TessellationControl"
        );
        assert_eq!(
            EXEC_MODEL_TESSELLATION_EVALUATION, 2,
            "ExecutionModel::TessellationEvaluation"
        );
        assert_eq!(EXEC_MODE_SPACING_EQUAL, 1, "ExecutionMode::SpacingEqual");
        assert_eq!(
            EXEC_MODE_SPACING_FRACTIONAL_EVEN, 2,
            "ExecutionMode::SpacingFractionalEven"
        );
        assert_eq!(
            EXEC_MODE_SPACING_FRACTIONAL_ODD, 3,
            "ExecutionMode::SpacingFractionalOdd"
        );
        assert_eq!(EXEC_MODE_VERTEX_ORDER_CW, 4, "ExecutionMode::VertexOrderCw");
        assert_eq!(
            EXEC_MODE_VERTEX_ORDER_CCW, 5,
            "ExecutionMode::VertexOrderCcw"
        );
        assert_eq!(EXEC_MODE_POINT_MODE, 10, "ExecutionMode::PointMode");
        assert_eq!(EXEC_MODE_TRIANGLES, 22, "ExecutionMode::Triangles");
        assert_eq!(EXEC_MODE_QUADS, 24, "ExecutionMode::Quads");
        assert_eq!(EXEC_MODE_ISOLINES, 25, "ExecutionMode::Isolines");
        assert_eq!(
            EXEC_MODE_OUTPUT_VERTICES, 26,
            "ExecutionMode::OutputVertices"
        );
        assert_eq!(SC_INPUT, 1, "StorageClass::Input");
        assert_eq!(SC_OUTPUT, 3, "StorageClass::Output");
        assert_eq!(DEC_BLOCK, 2, "Decoration::Block");
        assert_eq!(DEC_BUILTIN, 11, "Decoration::BuiltIn");
        assert_eq!(DEC_PATCH, 15, "Decoration::Patch");
        assert_eq!(DEC_LOCATION, 30, "Decoration::Location");
        assert_eq!(BUILTIN_POSITION, 0, "BuiltIn::Position");
        assert_eq!(BUILTIN_PRIMITIVE_ID, 7, "BuiltIn::PrimitiveId");
        assert_eq!(BUILTIN_INVOCATION_ID, 8, "BuiltIn::InvocationId");
        assert_eq!(BUILTIN_TESS_LEVEL_OUTER, 11, "BuiltIn::TessLevelOuter");
        assert_eq!(BUILTIN_TESS_LEVEL_INNER, 12, "BuiltIn::TessLevelInner");
        assert_eq!(BUILTIN_TESS_COORD, 13, "BuiltIn::TessCoord");
        assert_eq!(BUILTIN_PATCH_VERTICES, 14, "BuiltIn::PatchVertices");
        assert_eq!(MEMORY_MODEL_LOGICAL, 0, "AddressingModel::Logical");
        assert_eq!(MEMORY_MODEL_GLSL450, 1, "MemoryModel::GLSL450");
    }
}
