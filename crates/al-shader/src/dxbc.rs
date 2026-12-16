//! Pure-Rust zero-dependency DXBC/DXIL container parser & SPIR-V 1.5 lowering bridge.
//!
//! Parses standard Microsoft `DXBC` shader containers (`ISGN`/`OSGN`/`RDEF`/`SHEX`/`SHDR`/`DXIL`)
//! with strict bounds validation, decodes Shader Model 4.0/5.0/5.1 bytecode (`dcl_input`,
//! `dcl_output`, `dcl_constantbuffer`, `dcl_resource`, `dcl_sampler`, `mov`, `add`, `mul`,
//! `mad`, `dp3`, `dp4`, `min`, `max`, `rsq`, `sample`, `ld_structured`, `store_structured`,
//! `ret`), detects `DXIL` LLVM bitcode headers, lowers parsed programs into `al-shader` SSA IR
//! -> valid SPIR-V 1.5, and caches compiled artifacts in [`LocalShaderCache`] (`ALSC v2`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-sm5

use crate::cache::{
    CachedShaderArtifact, LocalShaderCache, ShaderCacheBytesKeyInput, DEFAULT_COMPILER_VERSION,
};
use crate::ir::{
    BindingDesc, BindingKind, BlockId, IrType, ShaderModule, ShaderStage, StageTag, ValueId,
};
use crate::passes::{structurize_cfg, WaveTarget};
use crate::spirv::{emit_spirv, validate_spirv, SpirvCompileResult};
use al_core::{AlError, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;

/// FourCC container magic (`"DXBC"` = `0x4342_5844` LE).
pub const DXBC_MAGIC: [u8; 4] = *b"DXBC";
/// FourCC magic inside a `DXIL` program header (`"DXIL"` = `0x4C49_5844` LE).
pub const DXIL_PROGRAM_MAGIC: u32 = 0x4C49_5844;
/// LLVM bitcode magic bytes (`'B', 'C', 0xC0, 0xDE` = `0xDEC0_4342` LE).
pub const DXIL_LLVM_BITCODE_MAGIC: u32 = 0xDEC0_4342;

const DXBC_HEADER_BYTES: usize = 32;
const MAX_CHUNK_COUNT: usize = 64;
const MAX_CONTAINER_BYTES: usize = 16 * 1024 * 1024;
const MAX_SM5_INSTRUCTIONS: usize = 65_536;

// SM4/SM5 (`d3d10TokenizedProgramFormat` / `d3d11TokenizedProgramFormat`) opcode numbers.
const SM5_OP_ADD: u16 = 0x00;
const SM5_OP_DP2: u16 = 0x0F;
const SM5_OP_DP3: u16 = 0x10;
const SM5_OP_DP4: u16 = 0x11;
const SM5_OP_MAD: u16 = 0x32;
const SM5_OP_MAX: u16 = 0x34;
const SM5_OP_MIN: u16 = 0x33;
const SM5_OP_MOV: u16 = 0x36;
const SM5_OP_MUL: u16 = 0x38;
const SM5_OP_RET: u16 = 0x3E;
const SM5_OP_RSQ: u16 = 0x44;
const SM5_OP_SAMPLE: u16 = 0x45;
const SM5_OP_UTOF: u16 = 0x56;
const SM5_OP_DCL_RESOURCE: u16 = 0x58;
const SM5_OP_DCL_CONSTANT_BUFFER: u16 = 0x59;
const SM5_OP_DCL_SAMPLER: u16 = 0x5A;
const SM5_OP_DCL_INPUT: u16 = 0x5F;
const SM5_OP_DCL_INPUT_SGV: u16 = 0x60;
const SM5_OP_DCL_INPUT_SIV: u16 = 0x61;
const SM5_OP_DCL_INPUT_PS: u16 = 0x62;
const SM5_OP_DCL_INPUT_PS_SGV: u16 = 0x63;
const SM5_OP_DCL_INPUT_PS_SIV: u16 = 0x64;
const SM5_OP_DCL_OUTPUT: u16 = 0x65;
const SM5_OP_DCL_OUTPUT_SGV: u16 = 0x66;
const SM5_OP_DCL_OUTPUT_SIV: u16 = 0x67;
const SM5_OP_DCL_TEMPS: u16 = 0x68;
const SM5_OP_DCL_GLOBAL_FLAGS: u16 = 0x6A;
const SM5_OP_DCL_THREAD_GROUP: u16 = 0x9B;
const SM5_OP_DCL_UAV_STRUCTURED: u16 = 0x9E;
const SM5_OP_DCL_RESOURCE_STRUCTURED: u16 = 0xA2;
const SM5_OP_LD_STRUCTURED: u16 = 0xA7;
const SM5_OP_STORE_STRUCTURED: u16 = 0xA8;

// SM4/SM5 operand register file types (`D3D10_SB_OPERAND_TYPE`).
const REG_TEMP: u8 = 0;
const REG_INPUT: u8 = 1;
const REG_OUTPUT: u8 = 2;
const REG_IMMEDIATE32: u8 = 4;
const REG_SAMPLER: u8 = 6;
const REG_RESOURCE: u8 = 7;
const REG_CONSTANT_BUFFER: u8 = 8;
const REG_UNORDERED_ACCESS_VIEW: u8 = 30;
const REG_THREAD_ID: u8 = 32;

/// DXBC shader program stage encoded in `SHEX`/`SHDR`/`DXIL` version headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DxbcProgramStage {
    Pixel,
    Vertex,
    Geometry,
    Hull,
    Domain,
    Compute,
}

impl DxbcProgramStage {
    fn from_raw(raw: u16) -> Result<Self, AlError> {
        match raw {
            0 => Ok(Self::Pixel),
            1 => Ok(Self::Vertex),
            2 => Ok(Self::Geometry),
            3 => Ok(Self::Hull),
            4 => Ok(Self::Domain),
            5 => Ok(Self::Compute),
            other => Err(AlError::parse(
                "shader::dxbc",
                format!("unsupported DXBC shader program type {other}"),
            )),
        }
    }

    /// Maps DXBC program stage into `al-shader`'s [`ShaderStage`].
    pub const fn to_shader_stage(self) -> Result<ShaderStage, &'static str> {
        match self {
            Self::Vertex => Ok(ShaderStage::Vertex),
            Self::Pixel => Ok(ShaderStage::Fragment),
            Self::Compute => Ok(ShaderStage::Compute),
            Self::Geometry => Ok(ShaderStage::Geometry),
            Self::Hull => Ok(ShaderStage::Hull),
            Self::Domain => Ok(ShaderStage::Domain),
        }
    }
}

/// Raw chunk extracted from a validated `DXBC` container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcChunk {
    pub fourcc: [u8; 4],
    pub offset: u32,
    pub payload: Vec<u8>,
}

/// Element parsed from an `ISGN`/`OSGN`/`ISG1`/`OSG1`/`OSG5` signature chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcSignatureElement {
    pub semantic_name: String,
    pub semantic_index: u32,
    pub system_value_type: u32,
    pub component_type: u32,
    pub register: u32,
    pub mask: u8,
    pub rw_mask: u8,
}

/// Constant buffer metadata parsed from `RDEF`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcConstantBufferDesc {
    pub name: String,
    pub buffer_type: u32,
    pub variables: u32,
    pub size_bytes: u32,
    pub flags: u32,
}

/// Resource binding metadata parsed from `RDEF`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcResourceBindingDesc {
    pub name: String,
    pub shader_input_type: u32,
    pub return_type: u32,
    pub dimension: u32,
    pub num_samples: u32,
    pub bind_point: u32,
    pub bind_count: u32,
    pub flags: u32,
}

/// Metadata extracted from a `DXIL` chunk header and LLVM bitcode magic check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxilHeaderInfo {
    pub program_stage: DxbcProgramStage,
    pub sm_major: u8,
    pub sm_minor: u8,
    pub dxil_version_major: u8,
    pub dxil_version_minor: u8,
    pub bitcode_offset: u32,
    pub bitcode_size: u32,
    pub has_llvm_bitcode_magic: bool,
}

/// Parsed `DXBC` shader container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcContainer {
    pub md5_digest: [u8; 16],
    pub version_major: u16,
    pub version_minor: u16,
    pub total_size: u32,
    pub chunks: Vec<DxbcChunk>,
    pub input_signature: Vec<DxbcSignatureElement>,
    pub output_signature: Vec<DxbcSignatureElement>,
    pub constant_buffers: Vec<DxbcConstantBufferDesc>,
    pub resource_bindings: Vec<DxbcResourceBindingDesc>,
    pub creator: Option<String>,
    pub dxil_info: Option<DxilHeaderInfo>,
    pub sm5_program: Option<Sm5Program>,
}

/// Decoded SM4/SM5 register file kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sm5RegType {
    Temp,
    Input,
    Output,
    Immediate32,
    Sampler,
    Resource,
    ConstantBuffer,
    UnorderedAccessView,
    ThreadId,
    Other(u8),
}

impl Sm5RegType {
    const fn from_raw(raw: u8) -> Self {
        match raw {
            REG_TEMP => Self::Temp,
            REG_INPUT => Self::Input,
            REG_OUTPUT => Self::Output,
            REG_IMMEDIATE32 => Self::Immediate32,
            REG_SAMPLER => Self::Sampler,
            REG_RESOURCE => Self::Resource,
            REG_CONSTANT_BUFFER => Self::ConstantBuffer,
            REG_UNORDERED_ACCESS_VIEW => Self::UnorderedAccessView,
            REG_THREAD_ID => Self::ThreadId,
            other => Self::Other(other),
        }
    }
}

/// Source or destination operand decoded from a SM4/SM5 instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sm5Operand {
    pub reg_type: Sm5RegType,
    pub num_components: u8,
    pub write_mask: u8,
    pub swizzle: [u8; 4],
    pub indices: Vec<u32>,
    pub imm32: [u32; 4],
    pub negate: bool,
    pub abs: bool,
}

/// Decoded SM4/SM5 opcode kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sm5Opcode {
    DclGlobalFlags,
    DclConstantBuffer,
    DclResource,
    DclResourceStructured,
    DclUavStructured,
    DclSampler,
    DclInput,
    DclInputSgv,
    DclInputSiv,
    DclInputPs,
    DclInputPsSgv,
    DclInputPsSiv,
    DclOutput,
    DclOutputSgv,
    DclOutputSiv,
    DclTemps,
    DclThreadGroup,
    Mov,
    Add,
    Mul,
    Mad,
    Dp2,
    Dp3,
    Dp4,
    Min,
    Max,
    Rsq,
    Sample,
    LdStructured,
    StoreStructured,
    Utof,
    Ret,
    Unknown(u16),
}

/// Single decoded SM4/SM5 instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sm5Instruction {
    pub opcode: Sm5Opcode,
    pub saturate: bool,
    pub raw_words: Vec<u32>,
    pub operands: Vec<Sm5Operand>,
    pub scalar_args: Vec<u32>,
}

/// Decoded `SHEX`/`SHDR` Shader Model 4.0/5.0/5.1 program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sm5Program {
    pub stage: DxbcProgramStage,
    pub sm_major: u8,
    pub sm_minor: u8,
    pub dword_count: u32,
    pub instructions: Vec<Sm5Instruction>,
}

/// Compiled DXBC -> SPIR-V 1.5 artifact + lowering diagnostics.
#[derive(Debug, Clone)]
pub struct CompiledDxbcShader {
    pub name: String,
    pub stage: ShaderStage,
    pub wave_target: WaveTarget,
    pub decoded_instruction_count: usize,
    pub lowered_ir_ops: usize,
    pub has_dxil: bool,
    pub spirv: SpirvCompileResult,
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, AlError> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| AlError::parse("shader::dxbc", "truncated u16 in DXBC container"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, AlError> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| AlError::parse("shader::dxbc", "truncated u32 in DXBC container"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_c_str(bytes: &[u8], off: usize) -> Result<String, AlError> {
    if off >= bytes.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            format!(
                "DXBC string offset {off} exceeds chunk length {}",
                bytes.len()
            ),
        ));
    }
    let tail = &bytes[off..];
    let nul = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| AlError::parse("shader::dxbc", "unterminated string in DXBC chunk"))?;
    Ok(String::from_utf8_lossy(&tail[..nul]).into_owned())
}

/// Parses a standard Microsoft `DXBC` container and extracts `ISGN`/`OSGN`/`RDEF`/`SHEX`/`SHDR`/`DXIL`.
pub fn parse_dxbc_container(bytes: &[u8]) -> Result<DxbcContainer, AlError> {
    if bytes.len() < DXBC_HEADER_BYTES {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("DXBC container too short ({} < 32 bytes)", bytes.len()),
        ));
    }
    if bytes.len() > MAX_CONTAINER_BYTES {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("DXBC container exceeds 16 MiB cap ({} bytes)", bytes.len()),
        ));
    }
    if bytes[0..4] != DXBC_MAGIC {
        return Err(AlError::parse(
            "shader::dxbc",
            "invalid DXBC magic (expected 'DXBC')",
        ));
    }

    let mut md5_digest = [0u8; 16];
    md5_digest.copy_from_slice(&bytes[4..20]);
    let version_major = read_u16_le(bytes, 20)?;
    let version_minor = read_u16_le(bytes, 22)?;
    let total_size = read_u32_le(bytes, 24)?;
    let chunk_count = read_u32_le(bytes, 28)? as usize;

    let total_usize = total_size as usize;
    if total_usize < DXBC_HEADER_BYTES || total_usize > bytes.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            format!(
                "invalid DXBC total_size {total_size} for {} byte buffer",
                bytes.len()
            ),
        ));
    }
    if chunk_count == 0 || chunk_count > MAX_CHUNK_COUNT {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("invalid DXBC chunk count {chunk_count}"),
        ));
    }
    let table_end =
        DXBC_HEADER_BYTES
            .checked_add(chunk_count.checked_mul(4).ok_or_else(|| {
                AlError::parse("shader::dxbc", "DXBC chunk table length overflow")
            })?)
            .ok_or_else(|| AlError::parse("shader::dxbc", "DXBC chunk table offset overflow"))?;
    if table_end > total_usize {
        return Err(AlError::parse(
            "shader::dxbc",
            "DXBC chunk offset table extends past total_size",
        ));
    }

    let bounded = &bytes[..total_usize];
    let mut chunks = Vec::with_capacity(chunk_count);
    for idx in 0..chunk_count {
        let offset = read_u32_le(bounded, DXBC_HEADER_BYTES + idx * 4)?;
        let off_usize = offset as usize;
        let hdr_end = off_usize
            .checked_add(8)
            .ok_or_else(|| AlError::parse("shader::dxbc", "DXBC chunk header offset overflow"))?;
        if off_usize < table_end || hdr_end > total_usize {
            return Err(AlError::parse(
                "shader::dxbc",
                format!("DXBC chunk[{idx}] header at 0x{offset:x} out of bounds"),
            ));
        }
        let fourcc = [
            bounded[off_usize],
            bounded[off_usize + 1],
            bounded[off_usize + 2],
            bounded[off_usize + 3],
        ];
        let chunk_size = read_u32_le(bounded, off_usize + 4)? as usize;
        let payload_end = hdr_end
            .checked_add(chunk_size)
            .ok_or_else(|| AlError::parse("shader::dxbc", "DXBC chunk payload size overflow"))?;
        if payload_end > total_usize {
            return Err(AlError::parse(
                "shader::dxbc",
                format!(
                    "DXBC chunk `{}` payload [{}..{}] exceeds total_size {}",
                    String::from_utf8_lossy(&fourcc),
                    hdr_end,
                    payload_end,
                    total_usize
                ),
            ));
        }
        chunks.push(DxbcChunk {
            fourcc,
            offset,
            payload: bounded[hdr_end..payload_end].to_vec(),
        });
    }

    let mut input_signature = Vec::new();
    let mut output_signature = Vec::new();
    let mut constant_buffers = Vec::new();
    let mut resource_bindings = Vec::new();
    let mut creator = None;
    let mut dxil_info = None;
    let mut sm5_program = None;

    for chunk in &chunks {
        match &chunk.fourcc {
            b"ISGN" | b"ISG1" => {
                let stride = if &chunk.fourcc == b"ISG1" { 32 } else { 24 };
                input_signature = parse_signature_chunk(&chunk.payload, stride)?;
            }
            b"OSGN" | b"OSG5" | b"OSG1" => {
                let stride = match &chunk.fourcc {
                    b"OSG5" => 28,
                    b"OSG1" => 32,
                    _ => 24,
                };
                output_signature = parse_signature_chunk(&chunk.payload, stride)?;
            }
            b"RDEF" => {
                let (cbs, rbs, cr) = parse_rdef_chunk(&chunk.payload)?;
                constant_buffers = cbs;
                resource_bindings = rbs;
                creator = cr;
            }
            b"SHEX" | b"SHDR" => {
                sm5_program = Some(parse_sm5_program(&chunk.payload)?);
            }
            b"DXIL" => {
                dxil_info = Some(parse_dxil_chunk(&chunk.payload)?);
            }
            _ => {}
        }
    }

    Ok(DxbcContainer {
        md5_digest,
        version_major,
        version_minor,
        total_size,
        chunks,
        input_signature,
        output_signature,
        constant_buffers,
        resource_bindings,
        creator,
        dxil_info,
        sm5_program,
    })
}

fn parse_signature_chunk(
    payload: &[u8],
    default_stride: usize,
) -> Result<Vec<DxbcSignatureElement>, AlError> {
    if payload.len() < 8 {
        return Err(AlError::parse(
            "shader::dxbc",
            "ISGN/OSGN chunk shorter than 8-byte header",
        ));
    }
    let elem_count = read_u32_le(payload, 0)? as usize;
    let header_off = read_u32_le(payload, 4)? as usize;
    if elem_count == 0 {
        return Ok(Vec::new());
    }
    if header_off < 8 || header_off > payload.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            "ISGN/OSGN element offset out of bounds",
        ));
    }
    let extra_prefix = match default_stride {
        28 => 4, // OSG5 prefixes 4-byte stream index
        32 => 8, // ISG1/OSG1 prefixes stream + min_precision
        _ => 0,
    };
    let table_bytes = elem_count
        .checked_mul(default_stride)
        .and_then(|v| header_off.checked_add(v))
        .ok_or_else(|| AlError::parse("shader::dxbc", "ISGN/OSGN size overflow"))?;
    if table_bytes > payload.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            "ISGN/OSGN element table exceeds chunk bounds",
        ));
    }

    let mut out = Vec::with_capacity(elem_count);
    for idx in 0..elem_count {
        let base = header_off + idx * default_stride + extra_prefix;
        let name_off = read_u32_le(payload, base)? as usize;
        let semantic_name = read_c_str(payload, name_off)?;
        let semantic_index = read_u32_le(payload, base + 4)?;
        let system_value_type = read_u32_le(payload, base + 8)?;
        let component_type = read_u32_le(payload, base + 12)?;
        let register = read_u32_le(payload, base + 16)?;
        let mask = payload[base + 20];
        let rw_mask = payload[base + 21];
        out.push(DxbcSignatureElement {
            semantic_name,
            semantic_index,
            system_value_type,
            component_type,
            register,
            mask,
            rw_mask,
        });
    }
    Ok(out)
}

type ParsedRdefData = (
    Vec<DxbcConstantBufferDesc>,
    Vec<DxbcResourceBindingDesc>,
    Option<String>,
);

fn parse_rdef_chunk(payload: &[u8]) -> Result<ParsedRdefData, AlError> {
    if payload.len() < 28 {
        return Err(AlError::parse(
            "shader::dxbc",
            "RDEF chunk shorter than 28-byte header",
        ));
    }
    let cb_count = read_u32_le(payload, 0)? as usize;
    let cb_offset = read_u32_le(payload, 4)? as usize;
    let rb_count = read_u32_le(payload, 8)? as usize;
    let rb_offset = read_u32_le(payload, 12)? as usize;
    let creator_offset = read_u32_le(payload, 24)? as usize;

    let creator = if creator_offset > 0 && creator_offset < payload.len() {
        read_c_str(payload, creator_offset).ok()
    } else {
        None
    };

    let mut cbs = Vec::with_capacity(cb_count.min(256));
    if cb_count > 0 {
        let cb_end = cb_count
            .checked_mul(24)
            .and_then(|v| cb_offset.checked_add(v))
            .ok_or_else(|| AlError::parse("shader::dxbc", "RDEF constant buffer table overflow"))?;
        if cb_end > payload.len() {
            return Err(AlError::parse(
                "shader::dxbc",
                "RDEF constant buffer table out of bounds",
            ));
        }
        for i in 0..cb_count {
            let base = cb_offset + i * 24;
            let name_off = read_u32_le(payload, base)? as usize;
            cbs.push(DxbcConstantBufferDesc {
                name: read_c_str(payload, name_off)?,
                buffer_type: read_u32_le(payload, base + 4)?,
                variables: read_u32_le(payload, base + 8)?,
                size_bytes: read_u32_le(payload, base + 16)?,
                flags: read_u32_le(payload, base + 20)?,
            });
        }
    }

    let mut rbs = Vec::with_capacity(rb_count.min(256));
    if rb_count > 0 {
        let rb_end = rb_count
            .checked_mul(32)
            .and_then(|v| rb_offset.checked_add(v))
            .ok_or_else(|| {
                AlError::parse("shader::dxbc", "RDEF resource binding table overflow")
            })?;
        if rb_end > payload.len() {
            return Err(AlError::parse(
                "shader::dxbc",
                "RDEF resource binding table out of bounds",
            ));
        }
        for i in 0..rb_count {
            let base = rb_offset + i * 32;
            let name_off = read_u32_le(payload, base)? as usize;
            rbs.push(DxbcResourceBindingDesc {
                name: read_c_str(payload, name_off)?,
                shader_input_type: read_u32_le(payload, base + 4)?,
                return_type: read_u32_le(payload, base + 8)?,
                dimension: read_u32_le(payload, base + 12)?,
                num_samples: read_u32_le(payload, base + 16)?,
                bind_point: read_u32_le(payload, base + 20)?,
                bind_count: read_u32_le(payload, base + 24)?,
                flags: read_u32_le(payload, base + 28)?,
            });
        }
    }

    Ok((cbs, rbs, creator))
}

fn parse_dxil_chunk(payload: &[u8]) -> Result<DxilHeaderInfo, AlError> {
    if payload.len() < 24 {
        return Err(AlError::parse(
            "shader::dxbc",
            "DXIL chunk shorter than 24-byte program header",
        ));
    }
    let ver = read_u32_le(payload, 0)?;
    let size_u32 = read_u32_le(payload, 4)?;
    let dxil_magic = read_u32_le(payload, 8)?;
    let dxil_ver = read_u32_le(payload, 12)?;
    let bitcode_offset = read_u32_le(payload, 16)?;
    let bitcode_size = read_u32_le(payload, 20)?;

    if dxil_magic != DXIL_PROGRAM_MAGIC {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("invalid DXIL program header magic 0x{dxil_magic:08x}"),
        ));
    }
    let declared_bytes = (size_u32 as usize)
        .checked_mul(4)
        .ok_or_else(|| AlError::parse("shader::dxbc", "DXIL size_in_uint32 overflow"))?;
    if declared_bytes > payload.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            "DXIL header size_in_uint32 exceeds chunk bounds",
        ));
    }
    let bc_start = 8usize
        .checked_add(bitcode_offset as usize)
        .ok_or_else(|| AlError::parse("shader::dxbc", "DXIL bitcode offset overflow"))?;
    let bc_end = bc_start
        .checked_add(bitcode_size as usize)
        .ok_or_else(|| AlError::parse("shader::dxbc", "DXIL bitcode size overflow"))?;
    if bc_end > payload.len() || bitcode_size < 4 {
        return Err(AlError::parse(
            "shader::dxbc",
            "DXIL LLVM bitcode span out of chunk bounds",
        ));
    }
    let bc_magic = read_u32_le(payload, bc_start)?;
    let has_llvm_bitcode_magic = bc_magic == DXIL_LLVM_BITCODE_MAGIC;
    if !has_llvm_bitcode_magic {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("invalid DXIL LLVM bitcode magic 0x{bc_magic:08x}"),
        ));
    }

    let program_stage = DxbcProgramStage::from_raw((ver >> 16) as u16)?;
    Ok(DxilHeaderInfo {
        program_stage,
        sm_major: ((ver >> 4) & 0xF) as u8,
        sm_minor: (ver & 0xF) as u8,
        dxil_version_major: ((dxil_ver >> 8) & 0xFF) as u8,
        dxil_version_minor: (dxil_ver & 0xFF) as u8,
        bitcode_offset,
        bitcode_size,
        has_llvm_bitcode_magic,
    })
}

fn decode_opcode(raw: u16) -> Sm5Opcode {
    match raw {
        SM5_OP_ADD => Sm5Opcode::Add,
        SM5_OP_DP2 => Sm5Opcode::Dp2,
        SM5_OP_DP3 => Sm5Opcode::Dp3,
        SM5_OP_DP4 => Sm5Opcode::Dp4,
        SM5_OP_MAD => Sm5Opcode::Mad,
        SM5_OP_MIN => Sm5Opcode::Min,
        SM5_OP_MAX => Sm5Opcode::Max,
        SM5_OP_MOV => Sm5Opcode::Mov,
        SM5_OP_MUL => Sm5Opcode::Mul,
        SM5_OP_RET => Sm5Opcode::Ret,
        SM5_OP_RSQ => Sm5Opcode::Rsq,
        SM5_OP_SAMPLE => Sm5Opcode::Sample,
        SM5_OP_UTOF => Sm5Opcode::Utof,
        SM5_OP_DCL_RESOURCE => Sm5Opcode::DclResource,
        SM5_OP_DCL_CONSTANT_BUFFER => Sm5Opcode::DclConstantBuffer,
        SM5_OP_DCL_SAMPLER => Sm5Opcode::DclSampler,
        SM5_OP_DCL_INPUT => Sm5Opcode::DclInput,
        SM5_OP_DCL_INPUT_SGV => Sm5Opcode::DclInputSgv,
        SM5_OP_DCL_INPUT_SIV => Sm5Opcode::DclInputSiv,
        SM5_OP_DCL_INPUT_PS => Sm5Opcode::DclInputPs,
        SM5_OP_DCL_INPUT_PS_SGV => Sm5Opcode::DclInputPsSgv,
        SM5_OP_DCL_INPUT_PS_SIV => Sm5Opcode::DclInputPsSiv,
        SM5_OP_DCL_OUTPUT => Sm5Opcode::DclOutput,
        SM5_OP_DCL_OUTPUT_SGV => Sm5Opcode::DclOutputSgv,
        SM5_OP_DCL_OUTPUT_SIV => Sm5Opcode::DclOutputSiv,
        SM5_OP_DCL_TEMPS => Sm5Opcode::DclTemps,
        SM5_OP_DCL_GLOBAL_FLAGS => Sm5Opcode::DclGlobalFlags,
        SM5_OP_DCL_THREAD_GROUP => Sm5Opcode::DclThreadGroup,
        SM5_OP_DCL_UAV_STRUCTURED => Sm5Opcode::DclUavStructured,
        SM5_OP_DCL_RESOURCE_STRUCTURED => Sm5Opcode::DclResourceStructured,
        SM5_OP_LD_STRUCTURED => Sm5Opcode::LdStructured,
        SM5_OP_STORE_STRUCTURED => Sm5Opcode::StoreStructured,
        other => Sm5Opcode::Unknown(other),
    }
}

fn parse_operand(words: &[u32], cursor: &mut usize) -> Result<Sm5Operand, AlError> {
    let token = *words
        .get(*cursor)
        .ok_or_else(|| AlError::parse("shader::dxbc", "truncated SM5 operand token"))?;
    *cursor += 1;

    let num_components = match token & 0x3 {
        0 => 0,
        1 => 1,
        2 => 4,
        _ => {
            return Err(AlError::parse(
                "shader::dxbc",
                "unsupported SM5 N-component operand",
            ));
        }
    };
    let sel_mode = (token >> 2) & 0x3;
    let mut write_mask = 0xFu8;
    let mut swizzle = [0u8, 1, 2, 3];
    if num_components == 4 {
        match sel_mode {
            0 => {
                write_mask = ((token >> 4) & 0xF) as u8;
            }
            1 => {
                let s = (token >> 4) & 0xFF;
                swizzle = [
                    (s & 0x3) as u8,
                    ((s >> 2) & 0x3) as u8,
                    ((s >> 4) & 0x3) as u8,
                    ((s >> 6) & 0x3) as u8,
                ];
            }
            2 => {
                let c = ((token >> 4) & 0x3) as u8;
                swizzle = [c, c, c, c];
                write_mask = 1u8 << c;
            }
            _ => {}
        }
    }

    let reg_raw = ((token >> 12) & 0xFF) as u8;
    let reg_type = Sm5RegType::from_raw(reg_raw);
    let index_dim = ((token >> 20) & 0x3) as usize;
    let ext = (token >> 31) != 0;

    let mut negate = false;
    let mut abs = false;
    if ext {
        let mut more = true;
        while more {
            let ext_tok = *words
                .get(*cursor)
                .ok_or_else(|| AlError::parse("shader::dxbc", "truncated SM5 extended operand"))?;
            *cursor += 1;
            let ext_type = ext_tok & 0x3F;
            if ext_type == 1 {
                let mods = (ext_tok >> 6) & 0xFF;
                negate = (mods & 0x1) != 0;
                abs = (mods & 0x2) != 0;
            }
            more = (ext_tok >> 31) != 0;
        }
    }

    let mut indices = Vec::with_capacity(index_dim);
    for dim in 0..index_dim {
        let rep = (token >> (22 + dim * 3)) & 0x7;
        match rep {
            0 => {
                let idx = *words
                    .get(*cursor)
                    .ok_or_else(|| AlError::parse("shader::dxbc", "truncated SM5 imm32 index"))?;
                *cursor += 1;
                indices.push(idx);
            }
            2 | 3 => {
                // Relative indexing `[reg + imm]`
                let _rel = parse_operand(words, cursor)?;
                if rep == 3 {
                    let idx = *words.get(*cursor).ok_or_else(|| {
                        AlError::parse("shader::dxbc", "truncated SM5 relative offset")
                    })?;
                    *cursor += 1;
                    indices.push(idx);
                } else {
                    indices.push(0);
                }
            }
            _ => {
                return Err(AlError::parse(
                    "shader::dxbc",
                    format!("unsupported SM5 operand index representation {rep}"),
                ));
            }
        }
    }

    let mut imm32 = [0u32; 4];
    if reg_type == Sm5RegType::Immediate32 {
        let count = usize::from(num_components.max(1));
        for slot in imm32.iter_mut().take(count) {
            *slot = *words.get(*cursor).ok_or_else(|| {
                AlError::parse("shader::dxbc", "truncated SM5 immediate32 literal")
            })?;
            *cursor += 1;
        }
        if count == 1 {
            imm32 = [imm32[0]; 4];
        }
    }

    Ok(Sm5Operand {
        reg_type,
        num_components,
        write_mask,
        swizzle,
        indices,
        imm32,
        negate,
        abs,
    })
}

/// Decodes an SM4/SM5 (`SHEX`/`SHDR`) chunk payload into a structured [`Sm5Program`].
pub fn parse_sm5_program(payload: &[u8]) -> Result<Sm5Program, AlError> {
    if payload.len() < 8 || (payload.len() % 4) != 0 {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("invalid SHEX/SHDR byte length {}", payload.len()),
        ));
    }
    let word_count = payload.len() / 4;
    let mut words = Vec::with_capacity(word_count);
    for chunk in payload.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    let ver = words[0];
    let declared_len = words[1] as usize;
    if declared_len < 2 || declared_len > words.len() {
        return Err(AlError::parse(
            "shader::dxbc",
            format!(
                "SHEX/SHDR declared dword length {} out of bounds ({} available)",
                declared_len,
                words.len()
            ),
        ));
    }
    let stage = DxbcProgramStage::from_raw((ver >> 16) as u16)?;
    let sm_major = ((ver >> 4) & 0xF) as u8;
    let sm_minor = (ver & 0xF) as u8;

    let mut instructions = Vec::new();
    let mut pc = 2usize;
    while pc < declared_len {
        if instructions.len() >= MAX_SM5_INSTRUCTIONS {
            return Err(AlError::parse(
                "shader::dxbc",
                "SM5 instruction count exceeds safety limit",
            ));
        }
        let op_tok = words[pc];
        let raw_opcode = (op_tok & 0x7FF) as u16;
        let opcode = decode_opcode(raw_opcode);
        let saturate = ((op_tok >> 13) & 0x1) != 0;
        let inst_len = ((op_tok >> 24) & 0x7F) as usize;
        if inst_len == 0 || pc + inst_len > declared_len {
            return Err(AlError::parse(
                "shader::dxbc",
                format!(
                    "SM5 instruction at dword {pc} has invalid length {inst_len} (program len {declared_len})"
                ),
            ));
        }
        let raw_words = words[pc..pc + inst_len].to_vec();
        let mut cursor = pc + 1;
        let mut ext_more = (op_tok >> 31) != 0;
        while ext_more {
            let ext = *words
                .get(cursor)
                .filter(|_| cursor < pc + inst_len)
                .ok_or_else(|| AlError::parse("shader::dxbc", "truncated SM5 extended opcode"))?;
            cursor += 1;
            ext_more = (ext >> 31) != 0;
        }

        let inst_end = pc + inst_len;
        let mut operands = Vec::new();
        let mut scalar_args = Vec::new();
        match opcode {
            Sm5Opcode::DclGlobalFlags | Sm5Opcode::Ret => {}
            Sm5Opcode::DclTemps | Sm5Opcode::DclThreadGroup => {
                while cursor < inst_end {
                    scalar_args.push(words[cursor]);
                    cursor += 1;
                }
            }
            Sm5Opcode::DclConstantBuffer | Sm5Opcode::DclSampler => {
                if cursor < inst_end {
                    operands.push(parse_operand(&words[..inst_end], &mut cursor)?);
                }
            }
            Sm5Opcode::DclResource => {
                if cursor < inst_end {
                    operands.push(parse_operand(&words[..inst_end], &mut cursor)?);
                }
                while cursor < inst_end {
                    scalar_args.push(words[cursor]);
                    cursor += 1;
                }
            }
            Sm5Opcode::DclResourceStructured | Sm5Opcode::DclUavStructured => {
                if cursor < inst_end {
                    operands.push(parse_operand(&words[..inst_end], &mut cursor)?);
                }
                while cursor < inst_end {
                    scalar_args.push(words[cursor]);
                    cursor += 1;
                }
            }
            Sm5Opcode::DclInput | Sm5Opcode::DclInputPs | Sm5Opcode::DclOutput => {
                if cursor < inst_end {
                    operands.push(parse_operand(&words[..inst_end], &mut cursor)?);
                }
            }
            Sm5Opcode::DclInputSgv
            | Sm5Opcode::DclInputSiv
            | Sm5Opcode::DclInputPsSgv
            | Sm5Opcode::DclInputPsSiv
            | Sm5Opcode::DclOutputSgv
            | Sm5Opcode::DclOutputSiv => {
                if cursor < inst_end {
                    operands.push(parse_operand(&words[..inst_end], &mut cursor)?);
                }
                while cursor < inst_end {
                    scalar_args.push(words[cursor]);
                    cursor += 1;
                }
            }
            _ => {
                while cursor < inst_end {
                    operands.push(parse_operand(&words[..inst_end], &mut cursor)?);
                }
            }
        }

        instructions.push(Sm5Instruction {
            opcode,
            saturate,
            raw_words,
            operands,
            scalar_args,
        });
        pc = inst_end;
    }

    Ok(Sm5Program {
        stage,
        sm_major,
        sm_minor,
        dword_count: declared_len as u32,
        instructions,
    })
}

/// Lowers a parsed [`DxbcContainer`] (with `SHEX`/`SHDR`) into `al-shader` SSA IR and emits
/// a validated SPIR-V 1.5 binary for `wave_target`.
pub fn lower_dxbc_to_spirv(
    container: &DxbcContainer,
    name: &str,
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledDxbcShader, AlError> {
    let prog = container.sm5_program.as_ref().ok_or_else(|| {
        if container.dxil_info.is_some() {
            AlError::new(
                al_core::ErrorKind::Unsupported,
                "shader::dxbc",
                "DXIL bitcode lowering requires SM5 SHEX/SHDR fallback or DXIL IR decoder",
            )
        } else {
            AlError::parse("shader::dxbc", "DXBC container missing SHEX/SHDR chunk")
        }
    })?;

    let stage = prog.stage.to_shader_stage().map_err(|msg| {
        AlError::new(
            al_core::ErrorKind::Unsupported,
            "shader::dxbc",
            format!("DXBC stage `{msg}` not supported for SPIR-V lowering"),
        )
    })?;

    let mut workgroup_size = [1u32, 1, 1];
    let mut cb_slots: BTreeMap<u32, u32> = BTreeMap::new();
    let mut srv_textures: BTreeMap<u32, bool> = BTreeMap::new(); // reg -> structured
    let mut sampler_slots: Vec<u32> = Vec::new();
    let mut uav_slots: Vec<u32> = Vec::new();

    for insn in &prog.instructions {
        match insn.opcode {
            Sm5Opcode::DclThreadGroup if insn.scalar_args.len() >= 3 => {
                workgroup_size = [
                    insn.scalar_args[0].max(1),
                    insn.scalar_args[1].max(1),
                    insn.scalar_args[2].max(1),
                ];
            }
            Sm5Opcode::DclConstantBuffer => {
                if let Some(op) = insn.operands.first() {
                    let slot = op.indices.first().copied().unwrap_or(0);
                    let vec4s = op.indices.get(1).copied().unwrap_or(1).max(1);
                    let entry = cb_slots.entry(slot).or_insert(1);
                    *entry = (*entry).max(vec4s);
                }
            }
            Sm5Opcode::DclResource => {
                if let Some(op) = insn.operands.first() {
                    let slot = op.indices.first().copied().unwrap_or(0);
                    srv_textures.insert(slot, false);
                }
            }
            Sm5Opcode::DclResourceStructured => {
                if let Some(op) = insn.operands.first() {
                    let slot = op.indices.first().copied().unwrap_or(0);
                    srv_textures.insert(slot, true);
                }
            }
            Sm5Opcode::DclUavStructured => {
                if let Some(op) = insn.operands.first() {
                    let slot = op.indices.first().copied().unwrap_or(0);
                    if !uav_slots.contains(&slot) {
                        uav_slots.push(slot);
                    }
                }
            }
            Sm5Opcode::DclSampler => {
                if let Some(op) = insn.operands.first() {
                    let slot = op.indices.first().copied().unwrap_or(0);
                    if !sampler_slots.contains(&slot) {
                        sampler_slots.push(slot);
                    }
                }
            }
            _ => {}
        }
    }

    // Build deterministic descriptor bindings matching `al-rhi`'s graphics/compute layouts:
    // - Graphics: SampledImage2d at t# (0), Sampler at s# (1), plus UniformBuffers after.
    // - Compute: UniformBuffer cb0 at binding 0, structured SRVs at 1.., UAVs after.
    let mut bindings = Vec::new();
    let mut cb_bindings: BTreeMap<u32, u32> = BTreeMap::new();
    let mut tex_bindings: BTreeMap<u32, u32> = BTreeMap::new();
    let mut samp_bindings: BTreeMap<u32, u32> = BTreeMap::new();
    let mut uav_bindings: BTreeMap<u32, u32> = BTreeMap::new();

    if stage == ShaderStage::Compute {
        let mut next_b = 0u32;
        for (&slot, &vec4_count) in &cb_slots {
            cb_bindings.insert(slot, next_b);
            bindings.push(BindingDesc {
                set: 0,
                binding: next_b,
                kind: BindingKind::UniformBuffer { vec4_count },
                name: format!("cb{slot}"),
            });
            next_b += 1;
        }
        for (&slot, &structured) in &srv_textures {
            if structured {
                tex_bindings.insert(slot, next_b);
                bindings.push(BindingDesc {
                    set: 0,
                    binding: next_b,
                    kind: BindingKind::StorageBufferF32 { readonly: true },
                    name: format!("t{slot}"),
                });
                next_b += 1;
            }
        }
        for &slot in &uav_slots {
            uav_bindings.insert(slot, next_b);
            bindings.push(BindingDesc {
                set: 0,
                binding: next_b,
                kind: BindingKind::StorageBufferF32 { readonly: false },
                name: format!("u{slot}"),
            });
            next_b += 1;
        }
    } else {
        let mut next_b = 0u32;
        for (&slot, &structured) in &srv_textures {
            if !structured {
                tex_bindings.insert(slot, next_b);
                bindings.push(BindingDesc {
                    set: 0,
                    binding: next_b,
                    kind: BindingKind::SampledImage2d,
                    name: format!("t{slot}"),
                });
                next_b += 1;
            }
        }
        for &slot in &sampler_slots {
            samp_bindings.insert(slot, next_b);
            bindings.push(BindingDesc {
                set: 0,
                binding: next_b,
                kind: BindingKind::Sampler,
                name: format!("s{slot}"),
            });
            next_b += 1;
        }
        for (&slot, &vec4_count) in &cb_slots {
            cb_bindings.insert(slot, next_b);
            bindings.push(BindingDesc {
                set: 0,
                binding: next_b,
                kind: BindingKind::UniformBuffer { vec4_count },
                name: format!("cb{slot}"),
            });
            next_b += 1;
        }
    }

    let mut module = ShaderModule::new(name, stage, workgroup_size, bindings);
    let entry = BlockId(0);
    let zero_f32 = module.push_op(
        entry,
        IrType::F32,
        crate::ir::IrOp::ConstF32(0.0),
        StageTag::Shared,
    );
    let one_f32 = module.push_op(
        entry,
        IrType::F32,
        crate::ir::IrOp::ConstF32(1.0),
        StageTag::Shared,
    );

    // Map DXBC input registers -> SPIR-V interface locations using container signatures.
    let mut input_loc_map: BTreeMap<u32, (u32, IrType)> = BTreeMap::new();
    let mut next_in_loc = 0u32;
    if !container.input_signature.is_empty() {
        for sig in &container.input_signature {
            if sig.system_value_type != 0 {
                continue;
            }
            let ty = ir_type_for_mask(sig.mask);
            input_loc_map.insert(sig.register, (next_in_loc, ty));
            next_in_loc += 1;
        }
    }

    // Track output register semantics (e.g. `o0` with `SV_Position` -> BuiltIn Position).
    let mut pos_output_reg: Option<u32> = None;
    let mut output_loc_map: BTreeMap<u32, (u32, IrType)> = BTreeMap::new();
    let mut next_out_loc = 0u32;
    if !container.output_signature.is_empty() {
        for sig in &container.output_signature {
            if sig.system_value_type == 1 && stage == ShaderStage::Vertex {
                pos_output_reg = Some(sig.register);
            } else {
                let ty = ir_type_for_mask(sig.mask);
                output_loc_map.insert(sig.register, (next_out_loc, ty));
                next_out_loc += 1;
            }
        }
    }

    // Also inspect declared SM5 inputs/outputs in case a synthetic container omitted signatures.
    for insn in &prog.instructions {
        match insn.opcode {
            Sm5Opcode::DclInput | Sm5Opcode::DclInputPs => {
                if let Some(op) = insn.operands.first() {
                    if op.reg_type == Sm5RegType::Input {
                        let reg = op.indices.first().copied().unwrap_or(0);
                        if let std::collections::btree_map::Entry::Vacant(e) =
                            input_loc_map.entry(reg)
                        {
                            let ty = ir_type_for_mask(op.write_mask);
                            e.insert((next_in_loc, ty));
                            next_in_loc += 1;
                        }
                    }
                }
            }
            Sm5Opcode::DclOutputSiv => {
                if let Some(op) = insn.operands.first() {
                    let reg = op.indices.first().copied().unwrap_or(0);
                    let sysval = insn.scalar_args.first().copied().unwrap_or(0);
                    if sysval == 1 && stage == ShaderStage::Vertex {
                        pos_output_reg = Some(reg);
                    }
                }
            }
            Sm5Opcode::DclOutput => {
                if let Some(op) = insn.operands.first() {
                    let reg = op.indices.first().copied().unwrap_or(0);
                    if Some(reg) != pos_output_reg && !output_loc_map.contains_key(&reg) {
                        let ty = ir_type_for_mask(op.write_mask);
                        output_loc_map.insert(reg, (next_out_loc, ty));
                        next_out_loc += 1;
                    }
                }
            }
            _ => {}
        }
    }

    // Per-register scalar ValueIds `[x, y, z, w]`.
    let mut temps: BTreeMap<u32, [ValueId; 4]> = BTreeMap::new();
    let mut inputs: BTreeMap<u32, [ValueId; 4]> = BTreeMap::new();
    let mut outputs: BTreeMap<u32, [ValueId; 4]> = BTreeMap::new();
    let mut gid_x_cache: Option<ValueId> = None;

    for (&reg, &(loc, ty)) in &input_loc_map {
        let loaded = module.push_op(
            entry,
            ty,
            crate::ir::IrOp::LoadInput { location: loc },
            StageTag::Shared,
        );
        let comps = unpack_to_4_f32(&mut module, entry, loaded, ty, zero_f32, one_f32);
        inputs.insert(reg, comps);
    }

    for insn in &prog.instructions {
        match insn.opcode {
            Sm5Opcode::DclGlobalFlags
            | Sm5Opcode::DclConstantBuffer
            | Sm5Opcode::DclResource
            | Sm5Opcode::DclResourceStructured
            | Sm5Opcode::DclUavStructured
            | Sm5Opcode::DclSampler
            | Sm5Opcode::DclInput
            | Sm5Opcode::DclInputSgv
            | Sm5Opcode::DclInputSiv
            | Sm5Opcode::DclInputPs
            | Sm5Opcode::DclInputPsSgv
            | Sm5Opcode::DclInputPsSiv
            | Sm5Opcode::DclOutput
            | Sm5Opcode::DclOutputSgv
            | Sm5Opcode::DclOutputSiv
            | Sm5Opcode::DclTemps
            | Sm5Opcode::DclThreadGroup => {}
            Sm5Opcode::Mov => {
                let (dst, src) = expect_ops_2(insn, "mov")?;
                let sv = read_src_4(
                    &mut module,
                    entry,
                    src,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let out = apply_saturate(&mut module, entry, sv, insn.saturate, zero_f32, one_f32);
                write_dst_4(&mut temps, &mut outputs, dst, out, zero_f32);
            }
            Sm5Opcode::Add => {
                let (dst, a, b) = expect_ops_3(insn, "add")?;
                let va = read_src_4(
                    &mut module,
                    entry,
                    a,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let vb = read_src_4(
                    &mut module,
                    entry,
                    b,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let mut res = [zero_f32; 4];
                for c in 0..4 {
                    if (dst.write_mask & (1 << c)) != 0 {
                        res[c] = module.push_op(
                            entry,
                            IrType::F32,
                            crate::ir::IrOp::AddF32(va[c], vb[c]),
                            StageTag::Shared,
                        );
                    }
                }
                let out = apply_saturate(&mut module, entry, res, insn.saturate, zero_f32, one_f32);
                write_dst_4(&mut temps, &mut outputs, dst, out, zero_f32);
            }
            Sm5Opcode::Mul => {
                let (dst, a, b) = expect_ops_3(insn, "mul")?;
                let va = read_src_4(
                    &mut module,
                    entry,
                    a,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let vb = read_src_4(
                    &mut module,
                    entry,
                    b,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let mut res = [zero_f32; 4];
                for c in 0..4 {
                    if (dst.write_mask & (1 << c)) != 0 {
                        res[c] = module.push_op(
                            entry,
                            IrType::F32,
                            crate::ir::IrOp::MulF32(va[c], vb[c]),
                            StageTag::Shared,
                        );
                    }
                }
                let out = apply_saturate(&mut module, entry, res, insn.saturate, zero_f32, one_f32);
                write_dst_4(&mut temps, &mut outputs, dst, out, zero_f32);
            }
            Sm5Opcode::Mad => {
                let (dst, a, b, c_op) = expect_ops_4(insn, "mad")?;
                let va = read_src_4(
                    &mut module,
                    entry,
                    a,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let vb = read_src_4(
                    &mut module,
                    entry,
                    b,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let vc = read_src_4(
                    &mut module,
                    entry,
                    c_op,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let mut res = [zero_f32; 4];
                for comp in 0..4 {
                    if (dst.write_mask & (1 << comp)) != 0 {
                        res[comp] = module.push_op(
                            entry,
                            IrType::F32,
                            crate::ir::IrOp::FmaF32(va[comp], vb[comp], vc[comp]),
                            StageTag::Shared,
                        );
                    }
                }
                let out = apply_saturate(&mut module, entry, res, insn.saturate, zero_f32, one_f32);
                write_dst_4(&mut temps, &mut outputs, dst, out, zero_f32);
            }
            Sm5Opcode::Dp2 | Sm5Opcode::Dp3 | Sm5Opcode::Dp4 => {
                let (dst, a, b) = expect_ops_3(insn, "dp")?;
                let n = match insn.opcode {
                    Sm5Opcode::Dp2 => 2,
                    Sm5Opcode::Dp3 => 3,
                    _ => 4,
                };
                let va = read_src_4(
                    &mut module,
                    entry,
                    a,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let vb = read_src_4(
                    &mut module,
                    entry,
                    b,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let mut sum = module.push_op(
                    entry,
                    IrType::F32,
                    crate::ir::IrOp::MulF32(va[0], vb[0]),
                    StageTag::Shared,
                );
                for k in 1..n {
                    sum = module.push_op(
                        entry,
                        IrType::F32,
                        crate::ir::IrOp::FmaF32(va[k], vb[k], sum),
                        StageTag::Shared,
                    );
                }
                let out = apply_saturate(
                    &mut module,
                    entry,
                    [sum; 4],
                    insn.saturate,
                    zero_f32,
                    one_f32,
                );
                write_dst_4(&mut temps, &mut outputs, dst, out, zero_f32);
            }
            Sm5Opcode::Min => {
                let (dst, a, b) = expect_ops_3(insn, "min")?;
                let va = read_src_4(
                    &mut module,
                    entry,
                    a,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let vb = read_src_4(
                    &mut module,
                    entry,
                    b,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let mut res = [zero_f32; 4];
                for c in 0..4 {
                    if (dst.write_mask & (1 << c)) != 0 {
                        res[c] = module.push_op(
                            entry,
                            IrType::F32,
                            crate::ir::IrOp::MinF32(va[c], vb[c]),
                            StageTag::Shared,
                        );
                    }
                }
                let out = apply_saturate(&mut module, entry, res, insn.saturate, zero_f32, one_f32);
                write_dst_4(&mut temps, &mut outputs, dst, out, zero_f32);
            }
            Sm5Opcode::Max => {
                let (dst, a, b) = expect_ops_3(insn, "max")?;
                let va = read_src_4(
                    &mut module,
                    entry,
                    a,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let vb = read_src_4(
                    &mut module,
                    entry,
                    b,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let mut res = [zero_f32; 4];
                for c in 0..4 {
                    if (dst.write_mask & (1 << c)) != 0 {
                        res[c] = module.push_op(
                            entry,
                            IrType::F32,
                            crate::ir::IrOp::MaxF32(va[c], vb[c]),
                            StageTag::Shared,
                        );
                    }
                }
                let out = apply_saturate(&mut module, entry, res, insn.saturate, zero_f32, one_f32);
                write_dst_4(&mut temps, &mut outputs, dst, out, zero_f32);
            }
            Sm5Opcode::Rsq => {
                let (dst, src) = expect_ops_2(insn, "rsq")?;
                let sv = read_src_4(
                    &mut module,
                    entry,
                    src,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let mut res = [zero_f32; 4];
                for c in 0..4 {
                    if (dst.write_mask & (1 << c)) != 0 {
                        res[c] = module.push_op(
                            entry,
                            IrType::F32,
                            crate::ir::IrOp::RsqF32(sv[c]),
                            StageTag::Shared,
                        );
                    }
                }
                let out = apply_saturate(&mut module, entry, res, insn.saturate, zero_f32, one_f32);
                write_dst_4(&mut temps, &mut outputs, dst, out, zero_f32);
            }
            Sm5Opcode::Sample => {
                let (dst, coord_op, tex_op, samp_op) = expect_ops_4(insn, "sample")?;
                let coord = read_src_4(
                    &mut module,
                    entry,
                    coord_op,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                let uv = module.push_op(
                    entry,
                    IrType::Vec2F32,
                    crate::ir::IrOp::MakeVec2F32(coord[0], coord[1]),
                    StageTag::Shared,
                );
                let t_slot = tex_op.indices.first().copied().unwrap_or(0);
                let s_slot = samp_op.indices.first().copied().unwrap_or(0);
                let img_b = *tex_bindings.get(&t_slot).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxbc",
                        format!("sample references undeclared t{t_slot}"),
                    )
                })?;
                let samp_b = *samp_bindings.get(&s_slot).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxbc",
                        format!("sample references undeclared s{s_slot}"),
                    )
                })?;
                let texel = module.push_op(
                    entry,
                    IrType::Vec4F32,
                    crate::ir::IrOp::SampleTexture2d {
                        image_binding: img_b,
                        sampler_binding: samp_b,
                        uv,
                        lod: zero_f32,
                    },
                    StageTag::Shared,
                );
                let mut extracted = [zero_f32; 4];
                for (c, slot) in extracted.iter_mut().enumerate() {
                    *slot = module.push_op(
                        entry,
                        IrType::F32,
                        crate::ir::IrOp::ExtractVecF32 {
                            vec: texel,
                            index: c as u32,
                        },
                        StageTag::Shared,
                    );
                }
                let swizzled = [
                    extracted[tex_op.swizzle[0] as usize],
                    extracted[tex_op.swizzle[1] as usize],
                    extracted[tex_op.swizzle[2] as usize],
                    extracted[tex_op.swizzle[3] as usize],
                ];
                let out = apply_saturate(
                    &mut module,
                    entry,
                    swizzled,
                    insn.saturate,
                    zero_f32,
                    one_f32,
                );
                write_dst_4(&mut temps, &mut outputs, dst, out, zero_f32);
            }
            Sm5Opcode::LdStructured => {
                // ld_structured dst, idx, byte_offset, t#
                let (dst, idx_op, _off_op, tex_op) = expect_ops_4(insn, "ld_structured")?;
                let gid_x = ensure_gid_x(&mut module, entry, &mut gid_x_cache, idx_op)?;
                let t_slot = tex_op.indices.first().copied().unwrap_or(0);
                let binding = *tex_bindings.get(&t_slot).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxbc",
                        format!("ld_structured references undeclared t{t_slot}"),
                    )
                })?;
                let val = module.push_op(
                    entry,
                    IrType::F32,
                    crate::ir::IrOp::LoadStorageF32 {
                        binding,
                        index: gid_x,
                    },
                    StageTag::Shared,
                );
                write_dst_4(&mut temps, &mut outputs, dst, [val; 4], zero_f32);
            }
            Sm5Opcode::StoreStructured => {
                // store_structured u#, idx, byte_offset, src
                let (uav_op, idx_op, _off_op, src_op) = expect_ops_4(insn, "store_structured")?;
                let gid_x = ensure_gid_x(&mut module, entry, &mut gid_x_cache, idx_op)?;
                let u_slot = uav_op.indices.first().copied().unwrap_or(0);
                let binding = *uav_bindings.get(&u_slot).ok_or_else(|| {
                    AlError::parse(
                        "shader::dxbc",
                        format!("store_structured references undeclared u{u_slot}"),
                    )
                })?;
                let sv = read_src_4(
                    &mut module,
                    entry,
                    src_op,
                    &temps,
                    &inputs,
                    &cb_bindings,
                    zero_f32,
                )?;
                module.push_void_op(
                    entry,
                    crate::ir::IrOp::StoreStorageF32 {
                        binding,
                        index: gid_x,
                        value: sv[0],
                    },
                    StageTag::Shared,
                );
            }
            Sm5Opcode::Utof => {
                let (dst, src) = expect_ops_2(insn, "utof")?;
                let u_val = match src.reg_type {
                    Sm5RegType::ThreadId => {
                        ensure_gid_x(&mut module, entry, &mut gid_x_cache, src)?
                    }
                    _ => module.push_op(
                        entry,
                        IrType::U32,
                        crate::ir::IrOp::ConstU32(src.imm32[0]),
                        StageTag::Shared,
                    ),
                };
                let f_val = module.push_op(
                    entry,
                    IrType::F32,
                    crate::ir::IrOp::CvtU32ToF32(u_val),
                    StageTag::Shared,
                );
                write_dst_4(&mut temps, &mut outputs, dst, [f_val; 4], zero_f32);
            }
            Sm5Opcode::Ret => break,
            Sm5Opcode::Unknown(op) => {
                return Err(AlError::new(
                    al_core::ErrorKind::Unsupported,
                    "shader::dxbc",
                    format!("unsupported SM5 opcode 0x{op:03x} in DXBC lowering"),
                ));
            }
        }
    }

    // Flush written output registers into SPIR-V `StoreBuiltInPosition` / `StoreOutput`.
    if let Some(pos_reg) = pos_output_reg {
        if let Some(comps) = outputs.get(&pos_reg) {
            let v4 = module.push_op(
                entry,
                IrType::Vec4F32,
                crate::ir::IrOp::MakeVec4F32(comps[0], comps[1], comps[2], comps[3]),
                StageTag::Shared,
            );
            module.push_void_op(
                entry,
                crate::ir::IrOp::StoreBuiltInPosition(v4),
                StageTag::Shared,
            );
        }
    }
    for (&reg, &(loc, ty)) in &output_loc_map {
        if let Some(comps) = outputs.get(&reg) {
            let packed = pack_from_4_f32(&mut module, entry, comps, ty);
            module.push_void_op(
                entry,
                crate::ir::IrOp::StoreOutput {
                    location: loc,
                    value: packed,
                },
                StageTag::Shared,
            );
        }
    }

    let lowered_ir_ops = module.blocks.iter().map(|b| b.ops.len()).sum::<usize>();
    structurize_cfg(&mut module)?;
    let spirv = emit_spirv(&module)?;

    if let Some(rec) = recorder {
        let mut fields = BTreeMap::new();
        fields.insert("shader".to_owned(), TelemetryValue::Str(name.to_owned()));
        fields.insert(
            "decoded_insns".to_owned(),
            TelemetryValue::U64(prog.instructions.len() as u64),
        );
        fields.insert(
            "spirv_words".to_owned(),
            TelemetryValue::U64(spirv.words.len() as u64),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "shader.dxbc_to_spirv",
            None,
            format!(
                "Lowered DXBC `{name}` ({:?} SM{}.{}, {} SM5 insns -> {} SPIR-V 1.5 words, {:?})",
                stage,
                prog.sm_major,
                prog.sm_minor,
                prog.instructions.len(),
                spirv.words.len(),
                wave_target
            ),
            fields,
        );
    }

    Ok(CompiledDxbcShader {
        name: name.to_owned(),
        stage,
        wave_target,
        decoded_instruction_count: prog.instructions.len(),
        lowered_ir_ops,
        has_dxil: container.dxil_info.is_some(),
        spirv,
    })
}

/// Parses raw DXBC container bytes, lowers to SPIR-V 1.5, and caches/reloads the
/// validated binary seamlessly through [`LocalShaderCache`] (`ALSC v2`) when provided.
pub fn compile_dxbc_to_spirv(
    dxbc_bytes: &[u8],
    shader_name: &str,
    wave_target: WaveTarget,
    cache: Option<&LocalShaderCache>,
    device_ids: (u32, u32, u32),
    recorder: Option<&FlightRecorder>,
) -> Result<(CompiledDxbcShader, Option<CachedShaderArtifact>), AlError> {
    let container = parse_dxbc_container(dxbc_bytes)?;
    let decoded_instruction_count = container
        .sm5_program
        .as_ref()
        .map_or(0, |p| p.instructions.len());
    let has_dxil = container.dxil_info.is_some();
    let stage = container
        .sm5_program
        .as_ref()
        .map(|p| p.stage.to_shader_stage())
        .transpose()
        .map_err(|msg| {
            AlError::new(
                al_core::ErrorKind::Unsupported,
                "shader::dxbc",
                format!("unsupported DXBC stage `{msg}`"),
            )
        })?
        .ok_or_else(|| AlError::parse("shader::dxbc", "DXBC container missing SHEX/SHDR chunk"))?;

    if let Some(cache_ref) = cache {
        let key_in = ShaderCacheBytesKeyInput {
            source_tag: "DXBC-SM5",
            source_bytes: dxbc_bytes,
            wave_target,
            compiler_version: DEFAULT_COMPILER_VERSION,
            device_vendor_id: device_ids.0,
            device_id: device_ids.1,
            driver_version: device_ids.2,
        };
        let mut lowered_ir_ops = 0usize;
        let artifact = cache_ref.load_or_compile_bytes(shader_name, &key_in, recorder, || {
            let compiled = lower_dxbc_to_spirv(&container, shader_name, wave_target, recorder)?;
            lowered_ir_ops = compiled.lowered_ir_ops;
            Ok((
                compiled.decoded_instruction_count,
                compiled.spirv.words,
                compiled.spirv.validation,
            ))
        })?;
        let validation = validate_spirv(&artifact.spirv_words)?;
        let compiled = CompiledDxbcShader {
            name: shader_name.to_owned(),
            stage,
            wave_target,
            decoded_instruction_count,
            lowered_ir_ops,
            has_dxil,
            spirv: SpirvCompileResult {
                words: artifact.spirv_words.clone(),
                validation,
            },
        };
        return Ok((compiled, Some(artifact)));
    }

    let compiled = lower_dxbc_to_spirv(&container, shader_name, wave_target, recorder)?;
    Ok((compiled, None))
}

fn ir_type_for_mask(mask: u8) -> IrType {
    match mask & 0xF {
        0x1 => IrType::F32,
        0x3 => IrType::Vec2F32,
        0x7 => IrType::Vec3F32,
        _ => IrType::Vec4F32,
    }
}

fn unpack_to_4_f32(
    module: &mut ShaderModule,
    block: BlockId,
    val: ValueId,
    ty: IrType,
    zero: ValueId,
    one: ValueId,
) -> [ValueId; 4] {
    let lanes = match ty {
        IrType::F32 => return [val, zero, zero, one],
        IrType::Vec2F32 => 2,
        IrType::Vec3F32 => 3,
        _ => 4,
    };
    let mut out = [zero, zero, zero, one];
    for (idx, slot) in out.iter_mut().enumerate().take(lanes) {
        *slot = module.push_op(
            block,
            IrType::F32,
            crate::ir::IrOp::ExtractVecF32 {
                vec: val,
                index: idx as u32,
            },
            StageTag::Shared,
        );
    }
    out
}

fn pack_from_4_f32(
    module: &mut ShaderModule,
    block: BlockId,
    comps: &[ValueId; 4],
    ty: IrType,
) -> ValueId {
    match ty {
        IrType::F32 => comps[0],
        IrType::Vec2F32 => module.push_op(
            block,
            IrType::Vec2F32,
            crate::ir::IrOp::MakeVec2F32(comps[0], comps[1]),
            StageTag::Shared,
        ),
        IrType::Vec3F32 => module.push_op(
            block,
            IrType::Vec3F32,
            crate::ir::IrOp::MakeVec3F32(comps[0], comps[1], comps[2]),
            StageTag::Shared,
        ),
        _ => module.push_op(
            block,
            IrType::Vec4F32,
            crate::ir::IrOp::MakeVec4F32(comps[0], comps[1], comps[2], comps[3]),
            StageTag::Shared,
        ),
    }
}

fn ensure_gid_x(
    module: &mut ShaderModule,
    block: BlockId,
    cache: &mut Option<ValueId>,
    op: &Sm5Operand,
) -> Result<ValueId, AlError> {
    if op.reg_type != Sm5RegType::ThreadId {
        return Err(AlError::new(
            al_core::ErrorKind::Unsupported,
            "shader::dxbc",
            format!("compute index expected vThreadID, got {:?}", op.reg_type),
        ));
    }
    if let Some(v) = *cache {
        return Ok(v);
    }
    let gid = module.push_op(
        block,
        IrType::U32,
        crate::ir::IrOp::GlobalInvocationIdX,
        StageTag::Shared,
    );
    *cache = Some(gid);
    Ok(gid)
}

fn read_src_4(
    module: &mut ShaderModule,
    block: BlockId,
    op: &Sm5Operand,
    temps: &BTreeMap<u32, [ValueId; 4]>,
    inputs: &BTreeMap<u32, [ValueId; 4]>,
    cb_bindings: &BTreeMap<u32, u32>,
    zero: ValueId,
) -> Result<[ValueId; 4], AlError> {
    let base = match op.reg_type {
        Sm5RegType::Temp => {
            let reg = op.indices.first().copied().unwrap_or(0);
            temps.get(&reg).copied().unwrap_or([zero; 4])
        }
        Sm5RegType::Input => {
            let reg = op.indices.first().copied().unwrap_or(0);
            inputs.get(&reg).copied().unwrap_or([zero; 4])
        }
        Sm5RegType::Immediate32 => {
            let mut vals = [zero; 4];
            for (slot, bits) in vals.iter_mut().zip(op.imm32) {
                *slot = module.push_op(
                    block,
                    IrType::F32,
                    crate::ir::IrOp::ConstF32(f32::from_bits(bits)),
                    StageTag::Shared,
                );
            }
            vals
        }
        Sm5RegType::ConstantBuffer => {
            let slot = op.indices.first().copied().unwrap_or(0);
            let vec4_idx = op.indices.get(1).copied().unwrap_or(0);
            let binding = *cb_bindings.get(&slot).ok_or_else(|| {
                AlError::parse(
                    "shader::dxbc",
                    format!("constant buffer cb{slot} used without dcl_constantbuffer"),
                )
            })?;
            let vec_val = module.push_op(
                block,
                IrType::Vec4F32,
                crate::ir::IrOp::UniformLoadVec4 {
                    binding,
                    vec4_index: vec4_idx,
                },
                StageTag::Shared,
            );
            let mut vals = [zero; 4];
            for (c, dst) in vals.iter_mut().enumerate() {
                *dst = module.push_op(
                    block,
                    IrType::F32,
                    crate::ir::IrOp::ExtractVecF32 {
                        vec: vec_val,
                        index: c as u32,
                    },
                    StageTag::Shared,
                );
            }
            vals
        }
        other => {
            return Err(AlError::new(
                al_core::ErrorKind::Unsupported,
                "shader::dxbc",
                format!("unsupported SM5 source operand register type {other:?}"),
            ));
        }
    };

    let mut swizzled = [
        base[(op.swizzle[0] & 3) as usize],
        base[(op.swizzle[1] & 3) as usize],
        base[(op.swizzle[2] & 3) as usize],
        base[(op.swizzle[3] & 3) as usize],
    ];

    if op.abs {
        for slot in &mut swizzled {
            let neg_s = module.push_op(
                block,
                IrType::F32,
                crate::ir::IrOp::SubF32(zero, *slot),
                StageTag::Shared,
            );
            *slot = module.push_op(
                block,
                IrType::F32,
                crate::ir::IrOp::MaxF32(*slot, neg_s),
                StageTag::Shared,
            );
        }
    }
    if op.negate {
        for slot in &mut swizzled {
            *slot = module.push_op(
                block,
                IrType::F32,
                crate::ir::IrOp::SubF32(zero, *slot),
                StageTag::Shared,
            );
        }
    }

    Ok(swizzled)
}

fn apply_saturate(
    module: &mut ShaderModule,
    block: BlockId,
    vals: [ValueId; 4],
    saturate: bool,
    zero: ValueId,
    one: ValueId,
) -> [ValueId; 4] {
    if !saturate {
        return vals;
    }
    let mut out = vals;
    for slot in &mut out {
        let lo = module.push_op(
            block,
            IrType::F32,
            crate::ir::IrOp::MaxF32(*slot, zero),
            StageTag::Shared,
        );
        *slot = module.push_op(
            block,
            IrType::F32,
            crate::ir::IrOp::MinF32(lo, one),
            StageTag::Shared,
        );
    }
    out
}

fn write_dst_4(
    temps: &mut BTreeMap<u32, [ValueId; 4]>,
    outputs: &mut BTreeMap<u32, [ValueId; 4]>,
    dst: &Sm5Operand,
    vals: [ValueId; 4],
    zero: ValueId,
) {
    let reg = dst.indices.first().copied().unwrap_or(0);
    let target = match dst.reg_type {
        Sm5RegType::Temp => temps.entry(reg).or_insert([zero; 4]),
        Sm5RegType::Output => outputs.entry(reg).or_insert([zero; 4]),
        _ => return,
    };
    for c in 0..4 {
        if (dst.write_mask & (1 << c)) != 0 {
            target[c] = vals[c];
        }
    }
}

fn expect_ops_2<'a>(
    insn: &'a Sm5Instruction,
    op: &str,
) -> Result<(&'a Sm5Operand, &'a Sm5Operand), AlError> {
    if insn.operands.len() < 2 {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("SM5 `{op}` requires 2 operands"),
        ));
    }
    Ok((&insn.operands[0], &insn.operands[1]))
}

fn expect_ops_3<'a>(
    insn: &'a Sm5Instruction,
    op: &str,
) -> Result<(&'a Sm5Operand, &'a Sm5Operand, &'a Sm5Operand), AlError> {
    if insn.operands.len() < 3 {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("SM5 `{op}` requires 3 operands"),
        ));
    }
    Ok((&insn.operands[0], &insn.operands[1], &insn.operands[2]))
}

fn expect_ops_4<'a>(
    insn: &'a Sm5Instruction,
    op: &str,
) -> Result<
    (
        &'a Sm5Operand,
        &'a Sm5Operand,
        &'a Sm5Operand,
        &'a Sm5Operand,
    ),
    AlError,
> {
    if insn.operands.len() < 4 {
        return Err(AlError::parse(
            "shader::dxbc",
            format!("SM5 `{op}` requires 4 operands"),
        ));
    }
    Ok((
        &insn.operands[0],
        &insn.operands[1],
        &insn.operands[2],
        &insn.operands[3],
    ))
}

// ---- Pure-Rust DXBC Container & SM5.0 Synthetic Program Builders ----

/// Packs arbitrary named chunks into a standard Microsoft `DXBC` container.
#[must_use]
pub fn build_dxbc_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_and_offsets = DXBC_HEADER_BYTES + chunks.len() * 4;
    let mut offsets = Vec::with_capacity(chunks.len());
    let mut cursor = header_and_offsets;
    for &(_fourcc, payload) in chunks {
        offsets.push(cursor as u32);
        cursor += 8 + payload.len();
    }
    let total_size = cursor as u32;
    let mut out = Vec::with_capacity(cursor);
    out.extend_from_slice(&DXBC_MAGIC);
    // Deterministic 128-bit digest tag over container body (parsed cleanly as MD5 field)
    let mut body = Vec::with_capacity(cursor.saturating_sub(20));
    body.extend_from_slice(&1u16.to_le_bytes());
    body.extend_from_slice(&0u16.to_le_bytes());
    body.extend_from_slice(&total_size.to_le_bytes());
    body.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in &offsets {
        body.extend_from_slice(&off.to_le_bytes());
    }
    for &(fourcc, payload) in chunks {
        body.extend_from_slice(fourcc);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
    }
    let digest = al_core::sha256(&body);
    out.extend_from_slice(&digest[..16]);
    out.extend_from_slice(&body);
    out
}

/// Encodes an `ISGN` or `OSGN` chunk payload from `(semantic_name, index, sysval, comp_type, reg, mask)`.
#[must_use]
pub fn encode_dxbc_signature_chunk(elements: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
    let header_off = 8usize;
    let table_len = elements.len() * 24;
    let mut strings = Vec::new();
    let mut name_offsets = Vec::with_capacity(elements.len());
    for &(name, _, _, _, _, _) in elements {
        name_offsets.push((header_off + table_len + strings.len()) as u32);
        strings.extend_from_slice(name.as_bytes());
        strings.push(0);
    }
    while (header_off + table_len + strings.len()) % 4 != 0 {
        strings.push(0);
    }
    let mut out = Vec::with_capacity(header_off + table_len + strings.len());
    out.extend_from_slice(&(elements.len() as u32).to_le_bytes());
    out.extend_from_slice(&(header_off as u32).to_le_bytes());
    for (i, &(_, sem_idx, sysval, comp_ty, reg, mask)) in elements.iter().enumerate() {
        out.extend_from_slice(&name_offsets[i].to_le_bytes());
        out.extend_from_slice(&sem_idx.to_le_bytes());
        out.extend_from_slice(&sysval.to_le_bytes());
        out.extend_from_slice(&comp_ty.to_le_bytes());
        out.extend_from_slice(&reg.to_le_bytes());
        out.push(mask);
        out.push(mask);
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out.extend_from_slice(&strings);
    out
}

/// Builds a canonical SM5.0 Vertex Shader `DXBC` container matching `al-rhi`'s
/// 3D vertex interface (`POSITION` loc 0, `TEXCOORD0` loc 1, `COLOR0` loc 2 -> `SV_Position`,
/// `TEXCOORD0`, `COLOR0`) using real `dcl_input`, `dcl_output_siv`, `dcl_output`, `mov`, `min`, `max`, `ret`.
#[must_use]
pub fn build_m8_3d_vertex_dxbc() -> Vec<u8> {
    let isgn = encode_dxbc_signature_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0x0F),
        ("TEXCOORD", 0, 0, 3, 1, 0x03),
        ("COLOR", 0, 0, 3, 2, 0x0F),
    ]);
    let osgn = encode_dxbc_signature_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0x0F),
        ("TEXCOORD", 0, 0, 3, 1, 0x03),
        ("COLOR", 0, 0, 3, 2, 0x0F),
    ]);

    // Exact SM5.0 vs_5_0 words:
    // dcl_globalFlags refactoringAllowed
    // dcl_input v0.xyzw; dcl_input v1.xy; dcl_input v2.xyzw
    // dcl_output_siv o0.xyzw, position; dcl_output o1.xy; dcl_output o2.xyzw
    // mov o0.xyzw, v0.xyzw
    // mov o1.xy, v1.xyxx
    // mov_sat o2.xyzw, v2.xyzw
    // ret
    let shex_words: Vec<u32> = vec![
        0x0001_0050,
        0, // length placeholder
        0x0100_086A,
        0x0300_005F,
        0x0010_10F2,
        0,
        0x0300_005F,
        0x0010_1032,
        1,
        0x0300_005F,
        0x0010_10F2,
        2,
        0x0400_0067,
        0x0010_20F2,
        0,
        1,
        0x0300_0065,
        0x0010_2032,
        1,
        0x0300_0065,
        0x0010_20F2,
        2,
        0x0500_0036,
        0x0010_20F2,
        0,
        0x0010_1E46,
        0,
        0x0500_0036,
        0x0010_2032,
        1,
        0x0010_1046,
        1,
        0x0500_2036,
        0x0010_20F2,
        2,
        0x0010_1E46,
        2,
        0x0100_003E,
    ];
    let shex = finalize_shex_words(shex_words);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

/// Builds a canonical SM5.0 Pixel Shader `DXBC` container matching `al-rhi`'s
/// 3D textured+lit fragment interface (`TEXCOORD0` loc 0, `COLOR0` loc 1, `t0`, `s0` -> `SV_Target`)
/// using real `dcl_sampler`, `dcl_resource`, `dcl_input_ps`, `dcl_output`, `dcl_temps`, `sample`, `mul_sat`, `ret`.
#[must_use]
pub fn build_m8_3d_pixel_dxbc() -> Vec<u8> {
    let isgn = encode_dxbc_signature_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0x0F),
        ("TEXCOORD", 0, 0, 3, 1, 0x03),
        ("COLOR", 0, 0, 3, 2, 0x0F),
    ]);
    let osgn = encode_dxbc_signature_chunk(&[("SV_Target", 0, 68, 3, 0, 0x0F)]);

    let shex_words: Vec<u32> = vec![
        0x0000_0050,
        0,
        0x0100_086A,
        0x0300_005A,
        0x0010_6000,
        0, // dcl_sampler s0
        0x0400_1858,
        0x0010_7000,
        0,
        0x0000_5555, // dcl_resource_texture2d (float4) t0
        0x0300_1062,
        0x0010_1032,
        1, // dcl_input_ps linear v1.xy
        0x0300_1062,
        0x0010_10F2,
        2, // dcl_input_ps linear v2.xyzw
        0x0300_0065,
        0x0010_20F2,
        0, // dcl_output o0.xyzw
        0x0200_0068,
        1, // dcl_temps 1
        // sample r0.xyzw, v1.xyxx, t0.xyzw, s0
        0x0900_0045,
        0x0010_00F2,
        0,
        0x0010_1046,
        1,
        0x0010_7E46,
        0,
        0x0010_6000,
        0,
        // mul_sat o0.xyzw, r0.xyzw, v2.xyzw
        0x0700_2038,
        0x0010_20F2,
        0,
        0x0010_0E46,
        0,
        0x0010_1E46,
        2,
        0x0100_003E,
    ];
    let shex = finalize_shex_words(shex_words);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

/// Builds a canonical SM5.0 Compute Shader `DXBC` container (`cb0`, `t0`, `u0`, `vThreadID.x`,
/// `ld_structured`, `mad`, `store_structured`, `ret`) matching `cs_5_0` bytecode layout.
#[must_use]
pub fn build_m8_compute_mad_dxbc() -> Vec<u8> {
    let shex_words: Vec<u32> = vec![
        0x0005_0050,
        0,
        0x0100_086A,
        0x0400_0059,
        0x0020_8E46,
        0,
        1, // dcl_constantbuffer CB0[1]
        0x0400_00A2,
        0x0010_7000,
        0,
        4, // dcl_resource_structured t0, 4
        0x0400_009E,
        0x0011_E000,
        0,
        4, // dcl_uav_structured u0, 4
        0x0200_005F,
        0x0002_0012, // dcl_input vThreadID.x
        0x0200_0068,
        1, // dcl_temps 1
        0x0400_009B,
        64,
        1,
        1, // dcl_thread_group 64, 1, 1
        // ld_structured r0.x, vThreadID.x, l(0), t0.xxxx
        0x0800_00A7,
        0x0010_0012,
        0,
        0x0002_000A,
        0x0000_4001,
        0,
        0x0010_7006,
        0,
        // mad r0.x, r0.x, cb0[0].x, cb0[0].y
        0x0B00_0032,
        0x0010_0012,
        0,
        0x0010_000A,
        0,
        0x0020_800A,
        0,
        0,
        0x0020_801A,
        0,
        0,
        // store_structured u0.x, vThreadID.x, l(0), r0.x
        0x0800_00A8,
        0x0011_E012,
        0,
        0x0002_000A,
        0x0000_4001,
        0,
        0x0010_000A,
        0,
        0x0100_003E,
    ];
    let shex = finalize_shex_words(shex_words);
    build_dxbc_container(&[(b"SHEX", &shex)])
}

fn finalize_shex_words(mut words: Vec<u32>) -> Vec<u8> {
    words[1] = words.len() as u32;
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn parses_and_lowers_dxbc_vertex_pixel_and_compute_containers_to_spirv_1_5() {
        let vs_dxbc = build_m8_3d_vertex_dxbc();
        let vs_parsed = parse_dxbc_container(&vs_dxbc).expect("parse VS DXBC");
        assert_eq!(vs_parsed.input_signature.len(), 3);
        assert_eq!(vs_parsed.output_signature.len(), 3);
        let vs_prog = vs_parsed.sm5_program.as_ref().unwrap();
        assert_eq!(vs_prog.stage, DxbcProgramStage::Vertex);
        let vs_spv = lower_dxbc_to_spirv(&vs_parsed, "test_dxbc_vs", WaveTarget::Wave32, None)
            .expect("lower VS DXBC");
        assert_eq!(vs_spv.spirv.words[0], crate::SPIRV_MAGIC);
        assert_eq!(vs_spv.spirv.words[1], crate::SPIRV_VERSION_1_5);

        let ps_dxbc = build_m8_3d_pixel_dxbc();
        let ps_parsed = parse_dxbc_container(&ps_dxbc).expect("parse PS DXBC");
        assert_eq!(ps_parsed.input_signature.len(), 3);
        assert_eq!(ps_parsed.output_signature.len(), 1);
        let ps_spv = lower_dxbc_to_spirv(&ps_parsed, "test_dxbc_ps", WaveTarget::Wave32, None)
            .expect("lower PS DXBC");
        assert!(ps_spv.spirv.validation.uses_image_sampling);

        let cs_dxbc = build_m8_compute_mad_dxbc();
        let cs_parsed = parse_dxbc_container(&cs_dxbc).expect("parse CS DXBC");
        let cs_spv = lower_dxbc_to_spirv(&cs_parsed, "test_dxbc_cs", WaveTarget::Wave64, None)
            .expect("lower CS DXBC");
        assert_eq!(cs_spv.stage, ShaderStage::Compute);
        assert!(cs_spv.spirv.validation.uses_uniform_buffers);
    }

    #[test]
    fn lowers_dp3_dp4_add_mul_mad_min_max_rsq_in_vertex_dxbc() {
        let isgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 3, 0, 0x0F)]);
        let osgn = encode_dxbc_signature_chunk(&[("SV_Position", 0, 1, 3, 0, 0x0F)]);
        // vs_5_0 exercising cb0[0], dp3, dp4, rsq, add, mul, mad, min, max, ret
        let shex_words: Vec<u32> = vec![
            0x0001_0050,
            0,
            0x0400_0059,
            0x0020_8E46,
            0,
            2, // dcl_constantbuffer CB0[2]
            0x0300_005F,
            0x0010_10F2,
            0, // dcl_input v0.xyzw
            0x0400_0067,
            0x0010_20F2,
            0,
            1, // dcl_output_siv o0.xyzw, position
            0x0200_0068,
            1, // dcl_temps 1
            // dp3 r0.x, v0.xyzx, cb0[0].xyzx
            0x0800_0010,
            0x0010_0012,
            0,
            0x0010_1246,
            0,
            0x0020_8246,
            0,
            0,
            // max r0.x, r0.x, l(0.001)
            0x0700_0034,
            0x0010_0012,
            0,
            0x0010_000A,
            0,
            0x0000_4001,
            0x3A83_126F,
            // rsq r0.x, r0.x
            0x0500_0044,
            0x0010_0012,
            0,
            0x0010_000A,
            0,
            // dp4 r0.y, v0.xyzw, cb0[1].xyzw
            0x0800_0011,
            0x0010_0022,
            0,
            0x0010_1E46,
            0,
            0x0020_8E46,
            0,
            1,
            // min r0.z, r0.x, r0.y
            0x0700_0033,
            0x0010_0042,
            0,
            0x0010_000A,
            0,
            0x0010_001A,
            0,
            // add r0.x, v0.x, cb0[0].x
            0x0800_0000,
            0x0010_0012,
            0,
            0x0010_100A,
            0,
            0x0020_800A,
            0,
            0,
            // mul r0.y, v0.y, cb0[1].y
            0x0800_0038,
            0x0010_0022,
            0,
            0x0010_101A,
            0,
            0x0020_801A,
            0,
            1,
            // mad o0.xyzw, r0.xyzw, l(1.0,1.0,1.0,1.0), l(0.0,0.0,0.0,1.0)
            0x0F00_0032,
            0x0010_20F2,
            0,
            0x0010_0E46,
            0,
            0x0000_4002,
            0x3F80_0000,
            0x3F80_0000,
            0x3F80_0000,
            0x3F80_0000,
            0x0000_4002,
            0,
            0,
            0,
            0x3F80_0000,
            0x0100_003E,
        ];
        let shex = finalize_shex_words(shex_words);
        let dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)]);
        let parsed = parse_dxbc_container(&dxbc).expect("parse math VS");
        let compiled = lower_dxbc_to_spirv(&parsed, "math_vs", WaveTarget::Wave32, None)
            .expect("lower math VS");
        assert!(compiled.spirv.validation.uses_uniform_buffers);
        assert!(compiled.lowered_ir_ops >= 15);
    }

    #[test]
    fn dxbc_caches_seamlessly_in_alsc_v2_and_detects_dxil_and_rejects_malformed() {
        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let cache_dir = std::env::temp_dir().join(format!("al_dxbc_cache_test_{uniq}"));
        let cache = LocalShaderCache::new(&cache_dir).expect("create ALSC v2 cache");
        let recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "test-dxbc-cache",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));

        let vs_dxbc = build_m8_3d_vertex_dxbc();
        let (cold, art_cold) = compile_dxbc_to_spirv(
            &vs_dxbc,
            "m8_vs_dxbc",
            WaveTarget::Wave32,
            Some(&cache),
            (0x10de, 0x2803, 1),
            Some(&recorder),
        )
        .expect("cold compile");
        assert!(!art_cold.as_ref().unwrap().cache_hit);

        let (warm, art_warm) = compile_dxbc_to_spirv(
            &vs_dxbc,
            "m8_vs_dxbc",
            WaveTarget::Wave32,
            Some(&cache),
            (0x10de, 0x2803, 1),
            Some(&recorder),
        )
        .expect("warm reload");
        assert!(art_warm.as_ref().unwrap().cache_hit);
        assert_eq!(cold.spirv.words, warm.spirv.words);
        let _ = std::fs::remove_dir_all(&cache_dir);

        // Valid DXIL container header + LLVM bitcode magic detection
        let mut dxil_payload = Vec::new();
        dxil_payload.extend_from_slice(&0x0001_0060u32.to_le_bytes()); // VS 6.0
        dxil_payload.extend_from_slice(&7u32.to_le_bytes()); // 7 uint32s = 28B
        dxil_payload.extend_from_slice(&DXIL_PROGRAM_MAGIC.to_le_bytes());
        dxil_payload.extend_from_slice(&0x0000_0100u32.to_le_bytes());
        dxil_payload.extend_from_slice(&16u32.to_le_bytes()); // bitcode offset from magic
        dxil_payload.extend_from_slice(&4u32.to_le_bytes());
        dxil_payload.extend_from_slice(&DXIL_LLVM_BITCODE_MAGIC.to_le_bytes());
        let dxil_container = build_dxbc_container(&[(b"DXIL", &dxil_payload)]);
        let dxil_parsed = parse_dxbc_container(&dxil_container).expect("parse DXIL header");
        let info = dxil_parsed.dxil_info.expect("dxil_info populated");
        assert_eq!(info.program_stage, DxbcProgramStage::Vertex);
        assert_eq!(info.sm_major, 6);
        assert!(info.has_llvm_bitcode_magic);

        // Malformed / truncated DXBC containers must fail safely
        assert!(parse_dxbc_container(&[]).is_err());
        assert!(parse_dxbc_container(b"NOPE012345678901234567890123456789").is_err());
        assert!(parse_dxbc_container(&vs_dxbc[..24]).is_err());

        let mut bad_offset = vs_dxbc.clone();
        bad_offset[32..36].copy_from_slice(&0x0FFF_FFFFu32.to_le_bytes());
        assert!(parse_dxbc_container(&bad_offset).is_err());

        let mut truncated = vs_dxbc;
        truncated.truncate(truncated.len() - 8);
        assert!(parse_dxbc_container(&truncated).is_err());
    }
}
