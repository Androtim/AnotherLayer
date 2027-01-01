//! LLVM 3.7 bitcode and DXIL module parser (types, constants, metadata, signatures, resources, functions).

use super::*;

// ---- LLVM 3.7 IR Representation ----

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum LlvmType {
    Void,
    Half,
    Float,
    Double,
    Label,
    Opaque,
    Metadata,
    Integer(u32),
    Pointer {
        pointee: usize,
        addr_space: u32,
    },
    Array {
        len: u64,
        elem: usize,
    },
    Vector {
        len: u32,
        elem: usize,
    },
    Function {
        is_vararg: bool,
        ret: usize,
        params: Vec<usize>,
    },
    Struct {
        name: Option<String>,
        is_packed: bool,
        fields: Vec<usize>,
    },
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(super) enum LlvmConstant {
    Null,
    Undef,
    Int(u64),
    HalfBits(u16),
    FloatBits(u32),
    DoubleBits(u64),
    Aggregate(Vec<usize>),
    Bytes(Vec<u8>),
    Data(Vec<u64>),
    ConstExprGep { base: usize, indices: Vec<usize> },
    ConstExprCast { val: usize },
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(super) enum LlvmValueKind {
    GlobalVar { ty: usize, init: Option<usize> },
    FunctionDecl { fn_ty: usize, is_proto: bool },
    FuncArg { ty: usize, arg_index: u32 },
    Constant { ty: usize, val: LlvmConstant },
    Inst { ty: usize },
    ForwardRef { ty: usize },
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(super) struct LlvmValue {
    pub(super) ty: usize,
    pub(super) name: Option<String>,
    pub(super) kind: LlvmValueKind,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(super) enum MetadataItem {
    String(String),
    Value { ty: usize, val_id: usize },
    Node(Vec<Option<usize>>),
    Location,
    Null,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(super) enum IrInstruction {
    BinOp {
        res_id: usize,
        ty: usize,
        op: u32,
        lhs: usize,
        rhs: usize,
    },
    Cast {
        res_id: usize,
        dst_ty: usize,
        op: u32,
        val: usize,
    },
    Cmp {
        res_id: usize,
        ty: usize,
        lhs: usize,
        rhs: usize,
        pred: u32,
    },
    Select {
        res_id: usize,
        ty: usize,
        cond: usize,
        t_val: usize,
        f_val: usize,
    },
    ExtractVal {
        res_id: usize,
        ty: usize,
        agg: usize,
        indices: Vec<u32>,
    },
    InsertVal {
        res_id: usize,
        ty: usize,
        agg: usize,
        val: usize,
        indices: Vec<u32>,
    },
    ExtractElt {
        res_id: usize,
        ty: usize,
        vec: usize,
        idx: usize,
    },
    InsertElt {
        res_id: usize,
        ty: usize,
        vec: usize,
        elt: usize,
        idx: usize,
    },
    ShuffleVec {
        res_id: usize,
        ty: usize,
        v1: usize,
        v2: usize,
        mask: usize,
    },
    Alloca {
        res_id: usize,
        elem_ty: usize,
        ptr_ty: usize,
    },
    Load {
        res_id: usize,
        ty: usize,
        ptr: usize,
    },
    Store {
        ptr: usize,
        val: usize,
    },
    AtomicRmw {
        res_id: usize,
        ty: usize,
        op: u32,
        ptr: usize,
        val: usize,
    },
    AtomicCmpXchg {
        res_id: usize,
        elem_ty: usize,
        ptr: usize,
        cmp: usize,
        val: usize,
    },
    Gep {
        res_id: usize,
        ptr_ty: usize,
        base: usize,
        indices: Vec<usize>,
    },
    Phi {
        res_id: usize,
        ty: usize,
        incoming: Vec<(usize, usize)>, // (val_id, pred_bb)
    },
    Call {
        res_id: Option<usize>,
        ret_ty: usize,
        callee_id: usize,
        callee_name: String,
        args: Vec<usize>,
    },
    Ret {
        val: Option<usize>,
    },
    Br {
        target_bb: usize,
    },
    CondBr {
        true_bb: usize,
        false_bb: usize,
        cond: usize,
    },
    Switch {
        cond: usize,
        default_bb: usize,
        cases: Vec<(u64, usize)>,
    },
    Unreachable,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(super) struct ParsedFunction {
    pub(super) fn_val_id: usize,
    pub(super) name: String,
    pub(super) fn_ty: usize,
    pub(super) values: Vec<LlvmValue>,
    pub(super) blocks: Vec<Vec<IrInstruction>>,
}

// ---- DXIL Metadata Structures ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DxilResClass {
    Srv,
    Uav,
    Cbv,
    Sampler,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(super) struct DxilResDesc {
    pub(super) class: DxilResClass,
    pub(super) range_id: u32,
    pub(super) global_val_id: Option<usize>,
    pub(super) reg: u32,
    pub(super) space: u32,
    pub(super) range_size: u32,
    pub(super) shape: u32, // 1=1D, 2=2D, 3=2DMS, 4=3D, 5=Cube, 6=1DArray, 7=2DArray, 8=2DMSArray, 9=CubeArray, 10=TypedBuffer, 11=RawBuffer, 12=StructuredBuffer, 16=RTAccelerationStructure
    pub(super) elem_type: u32, // 4=I32, 5=U32, 9=F32
    pub(super) stride_bytes: u32,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(super) struct DxilSigElem {
    pub(super) sig_id: u32,
    pub(super) semantic_name: String,
    pub(super) semantic_index: u32,
    pub(super) sys_val_kind: u32,
    pub(super) comp_type: u32, // 1=u32, 2=i32, 3=f32
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) start_row: u32,
    pub(super) start_col: u32,
    /// DXIL InterpolationMode (metadata field 5): 1=const, 2=linear, 3=centroid,
    /// 4=nopersp, 5=nopersp centroid, 6=sample, 7=nopersp sample.
    pub(super) interp_mode: u32,
    /// DXIL output stream index (metadata field 10 tag 0) for multi-stream GS.
    pub(super) stream: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DxilGsState {
    pub(super) input_primitive: u32,
    pub(super) max_vertex_count: u32,
    pub(super) active_stream_mask: u32,
    pub(super) output_topology: u32,
    pub(super) instance_count: u32,
}

impl Default for DxilGsState {
    fn default() -> Self {
        Self {
            input_primitive: 1,
            max_vertex_count: 4,
            active_stream_mask: 1,
            output_topology: 5,
            instance_count: 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DxilMsState {
    pub(super) max_vertex_count: u32,
    pub(super) max_primitive_count: u32,
    pub(super) output_topology: u32, // 1=line, 2=triangle
    pub(super) payload_size_bytes: u32,
}

impl Default for DxilMsState {
    fn default() -> Self {
        Self {
            max_vertex_count: 128,
            max_primitive_count: 128,
            output_topology: 2,
            payload_size_bytes: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct DxilAsState {
    pub(super) payload_size_bytes: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct DxilHsState {
    pub(super) patch_const_fn_val_id: Option<usize>,
    pub(super) input_cp_count: u32,
    pub(super) output_cp_count: u32,
    pub(super) domain: u32,           // 1=isoline, 2=tri, 3=quad
    pub(super) partitioning: u32,     // 1=integer, 2=pow2, 3=frac_odd, 4=frac_even
    pub(super) output_primitive: u32, // 1=point, 2=line, 3=tri_cw, 4=tri_ccw
    pub(super) max_tess_factor: f32,
}

impl Default for DxilHsState {
    fn default() -> Self {
        Self {
            patch_const_fn_val_id: None,
            input_cp_count: 3,
            output_cp_count: 3,
            domain: 2,
            partitioning: 1,
            output_primitive: 3,
            max_tess_factor: 64.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DxilDsState {
    pub(super) domain: u32, // 1=isoline, 2=tri, 3=quad
    pub(super) input_cp_count: u32,
}

impl Default for DxilDsState {
    fn default() -> Self {
        Self {
            domain: 2,
            input_cp_count: 3,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(super) struct ParsedDxilModule {
    pub(super) stage: ShaderStage,
    pub(super) sm_major: u8,
    pub(super) sm_minor: u8,
    pub(super) shader_flags: u64,
    pub(super) workgroup_size: [u32; 3],
    pub(super) gs_state: Option<DxilGsState>,
    pub(super) hs_state: Option<DxilHsState>,
    pub(super) ds_state: Option<DxilDsState>,
    pub(super) ms_state: Option<DxilMsState>,
    pub(super) as_state: Option<DxilAsState>,
    pub(super) types: Vec<LlvmType>,
    pub(super) module_values: Vec<LlvmValue>,
    pub(super) metadata: Vec<MetadataItem>,
    pub(super) named_metadata: BTreeMap<String, Vec<usize>>,
    pub(super) inputs: Vec<DxilSigElem>,
    pub(super) outputs: Vec<DxilSigElem>,
    pub(super) prim_outputs: Vec<DxilSigElem>,
    pub(super) resources: Vec<DxilResDesc>,
    pub(super) entry_function: Option<ParsedFunction>,
    pub(super) patch_constant_function: Option<ParsedFunction>,
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/lib/Bitcode/Reader/BitcodeReader.cpp
pub(super) fn decode_sign_rotated_vbr(v: u64) -> i64 {
    if v == 1 {
        return i64::MIN;
    }
    let mag = (v >> 1) as i64;
    if (v & 1) != 0 {
        mag.wrapping_neg()
    } else {
        mag
    }
}

pub(super) fn record_string(ops: &[u64], blob: &[u8]) -> String {
    if !blob.is_empty() {
        return String::from_utf8_lossy(blob).into_owned();
    }
    let bytes: Vec<u8> = ops.iter().map(|&v| (v & 0xFF) as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

pub(super) fn parse_types_block(
    blk: &BitcodeBlock,
    types: &mut Vec<LlvmType>,
) -> Result<(), AlError> {
    let mut struct_name_pending: Option<String> = None;
    for item in &blk.items {
        let BitcodeItem::Record(rec) = item else {
            continue;
        };
        if types.len() >= MAX_TYPES {
            return Err(AlError::parse(
                "shader::dxil",
                "DXIL type table exceeds safety limit",
            ));
        }
        match rec.code {
            TYPE_CODE_NUMENTRY => {
                let n = rec.ops.first().copied().unwrap_or(0) as usize;
                if n > MAX_TYPES {
                    return Err(AlError::parse(
                        "shader::dxil",
                        "NUMENTRY exceeds type safety cap",
                    ));
                }
                types.reserve(n.min(1024));
            }
            TYPE_CODE_VOID => types.push(LlvmType::Void),
            TYPE_CODE_HALF => types.push(LlvmType::Half),
            TYPE_CODE_FLOAT => types.push(LlvmType::Float),
            TYPE_CODE_DOUBLE => types.push(LlvmType::Double),
            TYPE_CODE_LABEL => types.push(LlvmType::Label),
            TYPE_CODE_OPAQUE => {
                types.push(LlvmType::Opaque);
                struct_name_pending = None;
            }
            TYPE_CODE_METADATA => types.push(LlvmType::Metadata),
            TYPE_CODE_INTEGER => {
                let width = rec.ops.first().copied().unwrap_or(32) as u32;
                types.push(LlvmType::Integer(width));
            }
            TYPE_CODE_POINTER => {
                let pointee = rec.ops.first().copied().unwrap_or(0) as usize;
                let addr_space = rec.ops.get(1).copied().unwrap_or(0) as u32;
                types.push(LlvmType::Pointer {
                    pointee,
                    addr_space,
                });
            }
            TYPE_CODE_ARRAY => {
                let len = rec.ops.first().copied().unwrap_or(1);
                let elem = rec.ops.get(1).copied().unwrap_or(0) as usize;
                types.push(LlvmType::Array { len, elem });
            }
            TYPE_CODE_VECTOR => {
                let len = rec.ops.first().copied().unwrap_or(4) as u32;
                let elem = rec.ops.get(1).copied().unwrap_or(0) as usize;
                types.push(LlvmType::Vector { len, elem });
            }
            TYPE_CODE_FUNCTION_OLD => {
                let is_vararg = rec.ops.first().copied().unwrap_or(0) != 0;
                let ret = rec.ops.get(2).copied().unwrap_or(0) as usize;
                let params = rec
                    .ops
                    .get(3..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                types.push(LlvmType::Function {
                    is_vararg,
                    ret,
                    params,
                });
            }
            TYPE_CODE_FUNCTION => {
                let is_vararg = rec.ops.first().copied().unwrap_or(0) != 0;
                let ret = rec.ops.get(1).copied().unwrap_or(0) as usize;
                let params = rec
                    .ops
                    .get(2..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                types.push(LlvmType::Function {
                    is_vararg,
                    ret,
                    params,
                });
            }
            TYPE_CODE_STRUCT_NAME => {
                struct_name_pending = Some(record_string(&rec.ops, &rec.blob));
            }
            TYPE_CODE_STRUCT_ANON => {
                let is_packed = rec.ops.first().copied().unwrap_or(0) != 0;
                let fields = rec
                    .ops
                    .get(1..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                types.push(LlvmType::Struct {
                    name: None,
                    is_packed,
                    fields,
                });
            }
            TYPE_CODE_STRUCT_NAMED => {
                let is_packed = rec.ops.first().copied().unwrap_or(0) != 0;
                let fields = rec
                    .ops
                    .get(1..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                types.push(LlvmType::Struct {
                    name: struct_name_pending.take(),
                    is_packed,
                    fields,
                });
            }
            _ => {
                types.push(LlvmType::Opaque);
            }
        }
    }
    Ok(())
}

pub(super) fn parse_constants_block(
    blk: &BitcodeBlock,
    types: &[LlvmType],
    values: &mut Vec<LlvmValue>,
) -> Result<(), AlError> {
    let mut cur_ty = 0usize;
    for item in &blk.items {
        let BitcodeItem::Record(rec) = item else {
            continue;
        };
        if values.len() >= MAX_VALUES {
            return Err(AlError::parse(
                "shader::dxil",
                "DXIL value table exceeds safety limit",
            ));
        }
        match rec.code {
            CST_CODE_SETTYPE => {
                cur_ty = rec.ops.first().copied().unwrap_or(0) as usize;
            }
            CST_CODE_NULL => {
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Null,
                    },
                });
            }
            CST_CODE_UNDEF => {
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Undef,
                    },
                });
            }
            CST_CODE_INTEGER => {
                let raw = rec.ops.first().copied().unwrap_or(0);
                let signed = decode_sign_rotated_vbr(raw);
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Int(signed as u64),
                    },
                });
            }
            CST_CODE_WIDE_INTEGER => {
                let raw = rec.ops.first().copied().unwrap_or(0);
                let signed = decode_sign_rotated_vbr(raw);
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Int(signed as u64),
                    },
                });
            }
            CST_CODE_FLOAT => {
                let raw = rec.ops.first().copied().unwrap_or(0);
                let val = match types.get(cur_ty) {
                    Some(LlvmType::Half) => LlvmConstant::HalfBits(raw as u16),
                    Some(LlvmType::Double) => LlvmConstant::DoubleBits(raw),
                    _ => LlvmConstant::FloatBits(raw as u32),
                };
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant { ty: cur_ty, val },
                });
            }
            CST_CODE_AGGREGATE => {
                let elems = rec.ops.iter().map(|&v| v as usize).collect();
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Aggregate(elems),
                    },
                });
            }
            CST_CODE_STRING | CST_CODE_CSTRING => {
                let mut bytes: Vec<u8> = rec.ops.iter().map(|&v| (v & 0xFF) as u8).collect();
                if rec.code == CST_CODE_CSTRING {
                    bytes.push(0);
                }
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Bytes(bytes),
                    },
                });
            }
            CST_CODE_DATA => {
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Data(rec.ops.clone()),
                    },
                });
            }
            CST_CODE_CE_CAST => {
                let val = rec.ops.get(2).copied().unwrap_or(0) as usize;
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::ConstExprCast { val },
                    },
                });
            }
            CST_CODE_CE_GEP | CST_CODE_CE_INBOUNDS_GEP | CST_CODE_CE_GEP_32 => {
                // LLVM 3.7: optional explicit pointee type if ops.len() is odd, followed by (op_ty, op_val) pairs.
                // Modern LLVM CST_CODE_CE_GEP(32): [pointee_ty, flags, (op_ty, op_val)...] when len >= 4 and rec.code == 32.
                let start = if rec.code == CST_CODE_CE_GEP_32 && rec.ops.len() >= 4 {
                    2
                } else if (rec.ops.len() % 2) == 1 {
                    1
                } else {
                    0
                };
                let mut pair_vals = Vec::new();
                let mut i = start;
                while i + 1 < rec.ops.len() {
                    pair_vals.push(rec.ops[i + 1] as usize);
                    i += 2;
                }
                let base = pair_vals.first().copied().unwrap_or(0);
                let indices = if pair_vals.len() > 1 {
                    pair_vals[1..].to_vec()
                } else {
                    Vec::new()
                };
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::ConstExprGep { base, indices },
                    },
                });
            }
            _ => {
                values.push(LlvmValue {
                    ty: cur_ty,
                    name: None,
                    kind: LlvmValueKind::Constant {
                        ty: cur_ty,
                        val: LlvmConstant::Null,
                    },
                });
            }
        }
    }
    Ok(())
}

pub(super) fn parse_value_symtab_block(blk: &BitcodeBlock, values: &mut [LlvmValue]) {
    for item in &blk.items {
        let BitcodeItem::Record(rec) = item else {
            continue;
        };
        if rec.code == VST_CODE_ENTRY && !rec.ops.is_empty() {
            let val_id = rec.ops[0] as usize;
            let name = record_string(&rec.ops[1..], &rec.blob);
            if let Some(slot) = values.get_mut(val_id) {
                slot.name = Some(name);
            }
        }
    }
}

pub(super) fn parse_metadata_block(
    blk: &BitcodeBlock,
    metadata: &mut Vec<MetadataItem>,
    named_metadata: &mut BTreeMap<String, Vec<usize>>,
) -> Result<(), AlError> {
    let mut pending_name: Option<String> = None;
    for item in &blk.items {
        let BitcodeItem::Record(rec) = item else {
            continue;
        };
        if metadata.len() >= MAX_METADATA {
            return Err(AlError::parse(
                "shader::dxil",
                "DXIL metadata exceeds safety limit",
            ));
        }
        match rec.code {
            METADATA_STRING => {
                metadata.push(MetadataItem::String(record_string(&rec.ops, &rec.blob)));
            }
            METADATA_VALUE => {
                let ty = rec.ops.first().copied().unwrap_or(0) as usize;
                let val_id = rec.ops.get(1).copied().unwrap_or(0) as usize;
                metadata.push(MetadataItem::Value { ty, val_id });
            }
            METADATA_NODE | METADATA_DISTINCT_NODE => {
                let elems = rec
                    .ops
                    .iter()
                    .map(|&v| if v == 0 { None } else { Some((v - 1) as usize) })
                    .collect();
                metadata.push(MetadataItem::Node(elems));
            }
            METADATA_NAME => {
                pending_name = Some(record_string(&rec.ops, &rec.blob));
            }
            METADATA_NAMED_NODE => {
                if let Some(name) = pending_name.take() {
                    let ids: Vec<usize> = rec.ops.iter().map(|&v| v as usize).collect();
                    named_metadata.insert(name, ids);
                }
            }
            METADATA_KIND => {}
            METADATA_LOCATION => {
                metadata.push(MetadataItem::Location);
            }
            METADATA_OLD_NODE | METADATA_OLD_FN_NODE => {
                metadata.push(MetadataItem::Null);
            }
            11..=30 => {
                metadata.push(MetadataItem::Null);
            }
            _ => {}
        }
    }
    Ok(())
}

pub(super) fn md_as_node(metadata: &[MetadataItem], id: Option<usize>) -> Option<&[Option<usize>]> {
    match metadata.get(id?)? {
        MetadataItem::Node(items) => Some(items.as_slice()),
        _ => None,
    }
}

pub(super) fn md_as_str(metadata: &[MetadataItem], id: Option<usize>) -> Option<&str> {
    match metadata.get(id?)? {
        MetadataItem::String(s) => Some(s.as_str()),
        _ => None,
    }
}

pub(super) fn md_as_int(
    metadata: &[MetadataItem],
    values: &[LlvmValue],
    id: Option<usize>,
) -> Option<i64> {
    let MetadataItem::Value { val_id, .. } = metadata.get(id?)? else {
        return None;
    };
    let val = values.get(*val_id)?;
    match &val.kind {
        LlvmValueKind::Constant {
            val: LlvmConstant::Int(v),
            ..
        } => Some(*v as i64),
        LlvmValueKind::Constant {
            val: LlvmConstant::Null,
            ..
        } => Some(0),
        _ => None,
    }
}

pub(super) fn md_as_func_val_id(metadata: &[MetadataItem], id: Option<usize>) -> Option<usize> {
    let MetadataItem::Value { val_id, .. } = metadata.get(id?)? else {
        return None;
    };
    Some(*val_id)
}

/// Entry point metadata discovered inside a DXIL `lib_6_*` library container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxilLibraryEntryDesc {
    pub export_name: String,
    pub raw_name: String,
    pub stage: ShaderStage,
}

#[derive(Debug, Clone)]
pub(super) struct DxilLibraryEntryMeta {
    pub(super) fn_val_id: usize,
    pub(super) export_name: String,
    pub(super) raw_name: String,
    pub(super) stage: ShaderStage,
}

pub(super) struct ExtractedDxilMeta {
    pub(super) stage: ShaderStage,
    pub(super) sm_major: u8,
    pub(super) sm_minor: u8,
    pub(super) shader_flags: u64,
    pub(super) workgroup_size: [u32; 3],
    pub(super) gs_state: Option<DxilGsState>,
    pub(super) hs_state: Option<DxilHsState>,
    pub(super) ds_state: Option<DxilDsState>,
    pub(super) ms_state: Option<DxilMsState>,
    pub(super) as_state: Option<DxilAsState>,
    pub(super) entry_fn_val_id: Option<usize>,
    pub(super) lib_entries: Vec<DxilLibraryEntryMeta>,
    pub(super) inputs: Vec<DxilSigElem>,
    pub(super) outputs: Vec<DxilSigElem>,
    pub(super) prim_outputs: Vec<DxilSigElem>,
    pub(super) resources: Vec<DxilResDesc>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn extract_dxil_metadata(
    header_hint: Option<(ShaderStage, u8, u8)>,
    container_inputs: &[DxbcSignatureElement],
    container_outputs: &[DxbcSignatureElement],
    types: &[LlvmType],
    values: &[LlvmValue],
    metadata: &[MetadataItem],
    named_metadata: &BTreeMap<String, Vec<usize>>,
    target_export: Option<&str>,
) -> ExtractedDxilMeta {
    let mut stage = header_hint.map_or(ShaderStage::Fragment, |h| h.0);
    let mut sm_major = header_hint.map_or(6, |h| h.1);
    let mut shader_flags = 0u64;
    let mut sm_minor = header_hint.map_or(0, |h| h.2);

    if let Some(sm_nodes) = named_metadata.get("dx.shaderModel") {
        if let Some(elems) = md_as_node(metadata, sm_nodes.first().copied()) {
            if let Some(s) = md_as_str(metadata, elems.first().copied().flatten()) {
                stage = match s {
                    "vs" => ShaderStage::Vertex,
                    "ps" => ShaderStage::Fragment,
                    "cs" => ShaderStage::Compute,
                    "gs" => ShaderStage::Geometry,
                    "hs" => ShaderStage::Hull,
                    "ds" => ShaderStage::Domain,
                    "as" => ShaderStage::Amplification,
                    "ms" => ShaderStage::Mesh,
                    _ => stage,
                };
            }
            if let Some(maj) = md_as_int(metadata, values, elems.get(1).copied().flatten()) {
                sm_major = maj as u8;
            }
            if let Some(min) = md_as_int(metadata, values, elems.get(2).copied().flatten()) {
                sm_minor = min as u8;
            }
        }
    }

    let mut workgroup_size = [1u32, 1, 1];
    let mut gs_state: Option<DxilGsState> = None;
    let mut hs_state: Option<DxilHsState> = None;
    let mut ds_state: Option<DxilDsState> = None;
    let mut ms_state: Option<DxilMsState> = None;
    let mut as_state: Option<DxilAsState> = None;
    let mut entry_fn_val_id = None;
    let mut lib_entries = Vec::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut prim_outputs = Vec::new();
    let mut resources = Vec::new();

    if let Some(eps) = named_metadata.get("dx.entryPoints") {
        for &ep_md_id in eps {
            let Some(ep) = md_as_node(metadata, Some(ep_md_id)) else {
                continue;
            };
            let ep_fn_id = md_as_func_val_id(metadata, ep.first().copied().flatten());
            let ep_names = ep_fn_id.map(|fn_vid| {
                let raw_name = values
                    .get(fn_vid)
                    .and_then(|v| v.name.clone())
                    .unwrap_or_else(|| format!("entry_{fn_vid}"));
                let raw_export = md_as_str(metadata, ep.get(1).copied().flatten())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&raw_name);
                let export_name = demangle_dxil_export_name(raw_export);
                (fn_vid, raw_name, export_name)
            });
            let matches_target = match target_export {
                Some(target) => ep_names.as_ref().is_some_and(|(_, raw_name, export_name)| {
                    export_name == target || raw_name == target
                }),
                None => true,
            };
            if matches_target && (target_export.is_some() || entry_fn_val_id.is_none()) {
                entry_fn_val_id = ep_fn_id;
            }
            if matches_target
                && (target_export.is_some() || (inputs.is_empty() && outputs.is_empty()))
            {
                if target_export.is_some() {
                    inputs.clear();
                    outputs.clear();
                    prim_outputs.clear();
                }
                if let Some(sigs) = md_as_node(metadata, ep.get(2).copied().flatten()) {
                    if let Some(in_list) = md_as_node(metadata, sigs.first().copied().flatten()) {
                        for &item in in_list {
                            if let Some(se) = parse_dxil_sig_elem(metadata, values, item) {
                                inputs.push(se);
                            }
                        }
                    }
                    if let Some(out_list) = md_as_node(metadata, sigs.get(1).copied().flatten()) {
                        for &item in out_list {
                            if let Some(se) = parse_dxil_sig_elem(metadata, values, item) {
                                outputs.push(se);
                            }
                        }
                    }
                    if let Some(prim_list) = md_as_node(metadata, sigs.get(2).copied().flatten()) {
                        for &item in prim_list {
                            if let Some(se) = parse_dxil_sig_elem(metadata, values, item) {
                                prim_outputs.push(se);
                            }
                        }
                    }
                }
            }
            if resources.is_empty() {
                if let Some(res_node) = md_as_node(metadata, ep.get(3).copied().flatten()) {
                    parse_dxil_resources_node(types, metadata, values, res_node, &mut resources);
                }
            }
            let mut ep_shader_kind: Option<ShaderStage> = None;
            if let Some(props) = md_as_node(metadata, ep.get(4).copied().flatten()) {
                let mut i = 0usize;
                while i + 1 < props.len() {
                    let tag = md_as_int(metadata, values, props[i]);
                    if tag == Some(8) {
                        // DXIL kDxilShaderKindTag (always parsed so lib_entries has accurate stage)
                        if let Some(sk) = md_as_int(metadata, values, props[i + 1]) {
                            ep_shader_kind = match sk {
                                0 => Some(ShaderStage::Fragment),
                                1 => Some(ShaderStage::Vertex),
                                2 => Some(ShaderStage::Geometry),
                                3 => Some(ShaderStage::Hull),
                                4 => Some(ShaderStage::Domain),
                                5 => Some(ShaderStage::Compute),
                                7 => Some(ShaderStage::RayGeneration),
                                8 => Some(ShaderStage::Intersection),
                                9 => Some(ShaderStage::AnyHit),
                                10 => Some(ShaderStage::ClosestHit),
                                11 => Some(ShaderStage::Miss),
                                12 => Some(ShaderStage::Callable),
                                13 => Some(ShaderStage::Mesh),
                                14 => Some(ShaderStage::Amplification),
                                _ => None,
                            };
                        }
                    } else if !matches_target {
                        i += 2;
                        continue;
                    } else if tag == Some(0) {
                        // DXIL kDxilShaderFlagsTag (64-bit bitmask; bit 3 = 0x8 is EarlyDepthStencil)
                        if let Some(flags) = md_as_int(metadata, values, props[i + 1]) {
                            shader_flags |= flags as u64;
                        }
                    } else if tag == Some(4) {
                        if let Some(nt) = md_as_node(metadata, props[i + 1]) {
                            let x = md_as_int(metadata, values, nt.first().copied().flatten())
                                .unwrap_or(1)
                                .max(1) as u32;
                            let y = md_as_int(metadata, values, nt.get(1).copied().flatten())
                                .unwrap_or(1)
                                .max(1) as u32;
                            let z = md_as_int(metadata, values, nt.get(2).copied().flatten())
                                .unwrap_or(1)
                                .max(1) as u32;
                            workgroup_size = [x, y, z];
                        }
                    } else if tag == Some(2) {
                        // DXIL kDxilDSStateTag: !{tessellatorDomain, inputControlPoints}
                        if let Some(ds) = md_as_node(metadata, props[i + 1]) {
                            let domain = md_as_int(metadata, values, ds.first().copied().flatten())
                                .unwrap_or(2)
                                .clamp(1, 3) as u32;
                            let input_cp_count =
                                md_as_int(metadata, values, ds.get(1).copied().flatten())
                                    .unwrap_or(if domain == 3 {
                                        4
                                    } else if domain == 1 {
                                        2
                                    } else {
                                        3
                                    })
                                    .clamp(1, 32) as u32;
                            ds_state = Some(DxilDsState {
                                domain,
                                input_cp_count,
                            });
                        }
                    } else if tag == Some(3) {
                        // DXIL kDxilHSStateTag: !{pcfFn, inCP, outCP, domain, part, outPrim, maxTess}
                        if let Some(hs) = md_as_node(metadata, props[i + 1]) {
                            let patch_const_fn_val_id =
                                md_as_func_val_id(metadata, hs.first().copied().flatten());
                            let input_cp_count =
                                md_as_int(metadata, values, hs.get(1).copied().flatten())
                                    .unwrap_or(3)
                                    .clamp(1, 32) as u32;
                            let output_cp_count =
                                md_as_int(metadata, values, hs.get(2).copied().flatten())
                                    .unwrap_or(input_cp_count as i64)
                                    .clamp(1, 32) as u32;
                            let domain = md_as_int(metadata, values, hs.get(3).copied().flatten())
                                .unwrap_or(2)
                                .clamp(1, 3) as u32;
                            let partitioning =
                                md_as_int(metadata, values, hs.get(4).copied().flatten())
                                    .unwrap_or(1)
                                    .clamp(1, 4) as u32;
                            let output_primitive =
                                md_as_int(metadata, values, hs.get(5).copied().flatten())
                                    .unwrap_or(if domain == 1 { 2 } else { 3 })
                                    .clamp(1, 4) as u32;
                            let max_tess_factor = hs
                                .get(6)
                                .copied()
                                .flatten()
                                .and_then(|mid| match metadata.get(mid) {
                                    Some(MetadataItem::Value { val_id, .. }) => {
                                        values.get(*val_id).and_then(|v| match &v.kind {
                                            LlvmValueKind::Constant {
                                                val: LlvmConstant::FloatBits(bits),
                                                ..
                                            } => Some(f32::from_bits(*bits)),
                                            _ => None,
                                        })
                                    }
                                    _ => None,
                                })
                                .map(|v| if v.is_nan() { 1.0 } else { v.clamp(1.0, 64.0) })
                                .unwrap_or(64.0);
                            hs_state = Some(DxilHsState {
                                patch_const_fn_val_id,
                                input_cp_count,
                                output_cp_count,
                                domain,
                                partitioning,
                                output_primitive,
                                max_tess_factor,
                            });
                        }
                    } else if tag == Some(1) {
                        // DXIL kDxilGSStateTag: !{inputPrimitive, maxVertexCount, activeStreamMask, outputTopology, instanceCount}
                        if let Some(gs) = md_as_node(metadata, props[i + 1]) {
                            let input_primitive =
                                md_as_int(metadata, values, gs.first().copied().flatten())
                                    .unwrap_or(1) as u32;
                            let max_vertex_count =
                                md_as_int(metadata, values, gs.get(1).copied().flatten())
                                    .unwrap_or(4)
                                    .max(1) as u32;
                            let active_stream_mask =
                                md_as_int(metadata, values, gs.get(2).copied().flatten())
                                    .unwrap_or(1) as u32;
                            let output_topology =
                                md_as_int(metadata, values, gs.get(3).copied().flatten())
                                    .unwrap_or(5) as u32;
                            let instance_count =
                                md_as_int(metadata, values, gs.get(4).copied().flatten())
                                    .unwrap_or(1)
                                    .max(1) as u32;
                            gs_state = Some(DxilGsState {
                                input_primitive,
                                max_vertex_count,
                                active_stream_mask,
                                output_topology,
                                instance_count,
                            });
                        }
                    } else if tag == Some(9) {
                        // DXIL kDxilMSStateTag: !{!{wg_x, wg_y, wg_z}, maxVerts, maxPrims, outTopology, payloadBytes}
                        if let Some(ms) = md_as_node(metadata, props[i + 1]) {
                            if let Some(nt) = md_as_node(metadata, ms.first().copied().flatten()) {
                                let x = md_as_int(metadata, values, nt.first().copied().flatten())
                                    .unwrap_or(1)
                                    .max(1) as u32;
                                let y = md_as_int(metadata, values, nt.get(1).copied().flatten())
                                    .unwrap_or(1)
                                    .max(1) as u32;
                                let z = md_as_int(metadata, values, nt.get(2).copied().flatten())
                                    .unwrap_or(1)
                                    .max(1) as u32;
                                workgroup_size = [x, y, z];
                            }
                            let max_vertex_count =
                                md_as_int(metadata, values, ms.get(1).copied().flatten())
                                    .unwrap_or(128)
                                    .max(1) as u32;
                            let max_primitive_count =
                                md_as_int(metadata, values, ms.get(2).copied().flatten())
                                    .unwrap_or(128)
                                    .max(1) as u32;
                            let output_topology =
                                md_as_int(metadata, values, ms.get(3).copied().flatten())
                                    .unwrap_or(2) as u32;
                            let payload_size_bytes =
                                md_as_int(metadata, values, ms.get(4).copied().flatten())
                                    .unwrap_or(0)
                                    .max(0) as u32;
                            ms_state = Some(DxilMsState {
                                max_vertex_count,
                                max_primitive_count,
                                output_topology,
                                payload_size_bytes,
                            });
                        }
                    } else if tag == Some(10) {
                        // DXIL kDxilASStateTag: !{!{wg_x, wg_y, wg_z}, payloadBytes}
                        if let Some(as_node) = md_as_node(metadata, props[i + 1]) {
                            if let Some(nt) =
                                md_as_node(metadata, as_node.first().copied().flatten())
                            {
                                let x = md_as_int(metadata, values, nt.first().copied().flatten())
                                    .unwrap_or(1)
                                    .max(1) as u32;
                                let y = md_as_int(metadata, values, nt.get(1).copied().flatten())
                                    .unwrap_or(1)
                                    .max(1) as u32;
                                let z = md_as_int(metadata, values, nt.get(2).copied().flatten())
                                    .unwrap_or(1)
                                    .max(1) as u32;
                                workgroup_size = [x, y, z];
                            }
                            let payload_size_bytes =
                                md_as_int(metadata, values, as_node.get(1).copied().flatten())
                                    .unwrap_or(0)
                                    .max(0) as u32;
                            as_state = Some(DxilAsState { payload_size_bytes });
                        }
                    }
                    i += 2;
                }
            }
            if let Some((fn_vid, raw_name, export_name)) = ep_names {
                let ep_stage = ep_shader_kind.unwrap_or(stage);
                lib_entries.push(DxilLibraryEntryMeta {
                    fn_val_id: fn_vid,
                    export_name,
                    raw_name,
                    stage: ep_stage,
                });
            }
        }
    }

    if resources.is_empty() {
        if let Some(res_nodes) = named_metadata.get("dx.resources") {
            if let Some(res_node) = md_as_node(metadata, res_nodes.first().copied()) {
                parse_dxil_resources_node(types, metadata, values, res_node, &mut resources);
            }
        }
    }

    if inputs.is_empty() && !container_inputs.is_empty() {
        for (idx, s) in container_inputs.iter().enumerate() {
            inputs.push(DxilSigElem {
                sig_id: idx as u32,
                semantic_name: s.semantic_name.clone(),
                semantic_index: s.semantic_index,
                sys_val_kind: s.system_value_type,
                comp_type: s.component_type,
                rows: 1,
                cols: 4,
                start_row: s.register,
                start_col: 0,
                interp_mode: 0,
                stream: 0,
            });
        }
    }
    if outputs.is_empty() && !container_outputs.is_empty() {
        for (idx, s) in container_outputs.iter().enumerate() {
            outputs.push(DxilSigElem {
                sig_id: idx as u32,
                semantic_name: s.semantic_name.clone(),
                semantic_index: s.semantic_index,
                sys_val_kind: s.system_value_type,
                comp_type: s.component_type,
                rows: 1,
                cols: 4,
                start_row: s.register,
                start_col: 0,
                interp_mode: 0,
                stream: 0,
            });
        }
    }

    ExtractedDxilMeta {
        stage,
        sm_major,
        sm_minor,
        shader_flags,
        workgroup_size,
        gs_state,
        hs_state,
        ds_state,
        ms_state,
        as_state,
        entry_fn_val_id,
        lib_entries,
        inputs,
        outputs,
        prim_outputs,
        resources,
    }
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#signature-element
// Maps DXIL::SemanticKind to D3D_NAME (d3dcommon.h).
// Note: SemanticKind::OutputControlPointID (8) and DomainLocation (9) have no D3D_NAME
// equivalent (D3D_NAME 8 = INSTANCE_ID, 9 = IS_FRONT_FACE), so they return 0.
// SemanticKind::ViewID (27) has no D3D_NAME equivalent; SemanticKind::Barycentrics (28)
// maps to D3D_NAME_BARYCENTRICS (23).
pub(super) fn normalize_dxil_semantic_kind_to_d3d_name(semantic_kind: u32) -> u32 {
    match semantic_kind {
        1 => 6,   // VertexID -> D3D_NAME_VERTEX_ID
        2 => 8,   // InstanceID -> D3D_NAME_INSTANCE_ID
        3 => 1,   // Position -> D3D_NAME_POSITION
        4 => 4,   // RenderTargetArrayIndex -> D3D_NAME_RENDER_TARGET_ARRAY_INDEX
        5 => 5,   // ViewPortArrayIndex -> D3D_NAME_VIEWPORT_ARRAY_INDEX
        6 => 2,   // ClipDistance -> D3D_NAME_CLIP_DISTANCE
        7 => 3,   // CullDistance -> D3D_NAME_CULL_DISTANCE
        10 => 7,  // PrimitiveID -> D3D_NAME_PRIMITIVE_ID
        12 => 10, // SampleIndex -> D3D_NAME_SAMPLE_INDEX
        13 => 9,  // IsFrontFace -> D3D_NAME_IS_FRONT_FACE
        14 => 66, // Coverage -> D3D_NAME_COVERAGE
        15 => 70, // InnerCoverage -> D3D_NAME_INNER_COVERAGE
        16 => 64, // Target -> D3D_NAME_TARGET
        17 => 65, // Depth -> D3D_NAME_DEPTH
        18 => 68, // DepthLessEqual -> D3D_NAME_DEPTH_LESS_EQUAL
        19 => 67, // DepthGreaterEqual -> D3D_NAME_DEPTH_GREATER_EQUAL
        20 => 69, // StencilRef -> D3D_NAME_STENCIL_REF
        25 => 13, // TessFactor -> FinalTriEdge (domain-agnostic marker)
        26 => 14, // InsideTessFactor -> FinalTriInside
        28 => 23, // Barycentrics -> D3D_NAME_BARYCENTRICS
        29 => 24, // ShadingRate -> D3D_NAME_SHADINGRATE
        30 => 25, // CullPrimitive -> D3D_NAME_CULLPRIMITIVE
        _ => 0,
    }
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/include/dxc/DXIL/DxilConstants.h
pub(super) fn normalize_dxil_comp_type_to_dxbc(comp_type: u32) -> u32 {
    match comp_type {
        4 => 2, // DXIL I32 -> DXBC SINT32 (2)
        5 => 1, // DXIL U32 -> DXBC UINT32 (1)
        9 => 3, // DXIL F32 -> DXBC FLOAT32 (3)
        other => other,
    }
}

pub(super) fn parse_dxil_sig_elem(
    metadata: &[MetadataItem],
    values: &[LlvmValue],
    id: Option<usize>,
) -> Option<DxilSigElem> {
    let fields = md_as_node(metadata, id)?;
    let sig_id = md_as_int(metadata, values, fields.first().copied().flatten())? as u32;
    let semantic_name = md_as_str(metadata, fields.get(1).copied().flatten())
        .unwrap_or("TEXCOORD")
        .to_owned();
    let raw_comp_type =
        md_as_int(metadata, values, fields.get(2).copied().flatten()).unwrap_or(9) as u32;
    let comp_type = normalize_dxil_comp_type_to_dxbc(raw_comp_type);
    // Field 3 is DXIL SemanticKind (field 5 is InterpolationMode).
    let raw_sem_kind =
        md_as_int(metadata, values, fields.get(3).copied().flatten()).unwrap_or(0) as u32;
    let sys_val_kind = normalize_dxil_semantic_kind_to_d3d_name(raw_sem_kind);
    let semantic_index = md_as_node(metadata, fields.get(4).copied().flatten())
        .and_then(|n| md_as_int(metadata, values, n.first().copied().flatten()))
        .unwrap_or(0) as u32;
    let interp_mode =
        md_as_int(metadata, values, fields.get(5).copied().flatten()).unwrap_or(0) as u32;
    let rows = md_as_int(metadata, values, fields.get(6).copied().flatten()).unwrap_or(1) as u32;
    let cols = md_as_int(metadata, values, fields.get(7).copied().flatten()).unwrap_or(4) as u32;
    let start_row = md_as_int(metadata, values, fields.get(8).copied().flatten())
        .unwrap_or(sig_id as i64) as u32;
    let start_col =
        md_as_int(metadata, values, fields.get(9).copied().flatten()).unwrap_or(0) as u32;
    let mut stream = 0u32;
    if let Some(tags) = md_as_node(metadata, fields.get(10).copied().flatten()) {
        let mut ti = 0usize;
        while ti + 1 < tags.len() {
            if md_as_int(metadata, values, tags[ti]) == Some(0) {
                stream = md_as_int(metadata, values, tags[ti + 1]).unwrap_or(0) as u32;
            }
            ti += 2;
        }
    }
    Some(DxilSigElem {
        sig_id,
        semantic_name,
        semantic_index,
        sys_val_kind,
        comp_type,
        rows,
        cols,
        start_row,
        start_col,
        interp_mode,
        stream,
    })
}

pub(super) fn typed_buffer_stride_bytes(types: &[LlvmType], mut ty_id: usize) -> Option<u32> {
    for _ in 0..8 {
        match types.get(ty_id)? {
            LlvmType::Pointer { pointee, .. } => ty_id = *pointee,
            LlvmType::Array { elem, .. } => ty_id = *elem,
            _ => break,
        }
    }
    let inner = match types.get(ty_id)? {
        LlvmType::Struct { fields, .. } if fields.len() == 1 => fields[0],
        _ => ty_id,
    };
    let scalar_bytes = |tid: usize| -> u32 {
        match types.get(tid) {
            Some(LlvmType::Half) => 2,
            Some(LlvmType::Float) => 4,
            Some(LlvmType::Double) => 8,
            Some(LlvmType::Integer(bits)) => (*bits).div_ceil(8).max(1),
            _ => 4,
        }
    };
    match types.get(inner)? {
        LlvmType::Vector { len, elem } => Some(len.saturating_mul(scalar_bytes(*elem)).max(4)),
        LlvmType::Half | LlvmType::Float | LlvmType::Double | LlvmType::Integer(_) => {
            Some(scalar_bytes(inner).max(4))
        }
        _ => None,
    }
}

pub(super) fn parse_dxil_resources_node(
    types: &[LlvmType],
    metadata: &[MetadataItem],
    values: &[LlvmValue],
    res_node: &[Option<usize>],
    out: &mut Vec<DxilResDesc>,
) {
    let classes = [
        (0usize, DxilResClass::Srv),
        (1usize, DxilResClass::Uav),
        (2usize, DxilResClass::Cbv),
        (3usize, DxilResClass::Sampler),
    ];
    for (slot_idx, class) in classes {
        let Some(list) = md_as_node(metadata, res_node.get(slot_idx).copied().flatten()) else {
            continue;
        };
        for &entry_id in list {
            let Some(fields) = md_as_node(metadata, entry_id) else {
                continue;
            };
            let range_id =
                md_as_int(metadata, values, fields.first().copied().flatten()).unwrap_or(0) as u32;
            let mut global_val_id = md_as_func_val_id(metadata, fields.get(1).copied().flatten());
            // SM6.6 lib_6_* wraps %dx.types.Handle resource globals in a constant bitcast inside !dx.resources.
            if let Some(mut vid) = global_val_id {
                for _ in 0..8 {
                    match values.get(vid).map(|v| &v.kind) {
                        Some(LlvmValueKind::Constant {
                            val: LlvmConstant::ConstExprCast { val },
                            ..
                        }) => {
                            vid = *val;
                        }
                        Some(LlvmValueKind::Constant {
                            val: LlvmConstant::ConstExprGep { base, .. },
                            ..
                        }) => {
                            vid = *base;
                        }
                        _ => break,
                    }
                }
                global_val_id = Some(vid);
            }
            let space =
                md_as_int(metadata, values, fields.get(3).copied().flatten()).unwrap_or(0) as u32;
            let reg =
                md_as_int(metadata, values, fields.get(4).copied().flatten()).unwrap_or(0) as u32;
            let range_size =
                md_as_int(metadata, values, fields.get(5).copied().flatten()).unwrap_or(1) as u32;
            let shape =
                md_as_int(metadata, values, fields.get(6).copied().flatten()).unwrap_or(2) as u32;
            let mut stride_bytes = if class == DxilResClass::Cbv {
                // For CBV entries in !dx.resources, field 6 is the cbuffer size in bytes.
                shape.max(4)
            } else {
                4u32
            };
            let mut elem_type = 9u32;
            if matches!(class, DxilResClass::Srv | DxilResClass::Uav) {
                let tags_idx = if class == DxilResClass::Uav { 10 } else { 8 };
                if let Some(tags) = md_as_node(metadata, fields.get(tags_idx).copied().flatten()) {
                    let mut ti = 0usize;
                    while ti + 1 < tags.len() {
                        match md_as_int(metadata, values, tags[ti]) {
                            Some(0) => {
                                if let Some(et) = md_as_int(metadata, values, tags[ti + 1]) {
                                    elem_type = et as u32;
                                }
                            }
                            Some(1) => {
                                if let Some(sb) = md_as_int(metadata, values, tags[ti + 1]) {
                                    stride_bytes = (sb as u32).max(4);
                                }
                            }
                            _ => {}
                        }
                        ti += 2;
                    }
                }
            }
            if matches!(class, DxilResClass::Srv | DxilResClass::Uav)
                && shape == 10
                && stride_bytes == 4
            {
                let res_ty_id = fields
                    .get(1)
                    .copied()
                    .flatten()
                    .and_then(|mid| match metadata.get(mid) {
                        Some(MetadataItem::Value { ty, .. }) => Some(*ty),
                        _ => None,
                    })
                    .or_else(|| global_val_id.and_then(|vid| values.get(vid).map(|v| v.ty)));
                if let Some(sb) = res_ty_id.and_then(|tid| typed_buffer_stride_bytes(types, tid)) {
                    stride_bytes = sb;
                }
            }
            out.push(DxilResDesc {
                class,
                range_id,
                global_val_id,
                reg,
                space,
                range_size,
                shape,
                elem_type,
                stride_bytes,
            });
        }
    }
}

pub(super) type UavSlotSet = std::collections::BTreeSet<(u32, u32)>;

impl ParsedDxilModule {
    /// Extracts `(rov_uavs, globally_coherent_uavs)` as `(space, reg)` sets from DXIL
    /// `!dx.resources` / `!dx.entryPoints` UAV metadata (field 7 = GloballyCoherent,
    /// field 9 = IsROV).
    pub(super) fn uav_rov_and_coherent_slots(&self) -> (UavSlotSet, UavSlotSet) {
        let mut rov = std::collections::BTreeSet::new();
        let mut coherent = std::collections::BTreeSet::new();
        let mut scan_res_node = |res_node: &[Option<usize>]| {
            let Some(uav_list) = md_as_node(&self.metadata, res_node.get(1).copied().flatten())
            else {
                return;
            };
            for &entry_id in uav_list {
                let Some(fields) = md_as_node(&self.metadata, entry_id) else {
                    continue;
                };
                let space = md_as_int(
                    &self.metadata,
                    &self.module_values,
                    fields.get(3).copied().flatten(),
                )
                .unwrap_or(0) as u32;
                let reg = md_as_int(
                    &self.metadata,
                    &self.module_values,
                    fields.get(4).copied().flatten(),
                )
                .unwrap_or(0) as u32;
                let range_size = md_as_int(
                    &self.metadata,
                    &self.module_values,
                    fields.get(5).copied().flatten(),
                )
                .unwrap_or(1)
                .clamp(1, 64) as u32;
                let is_globally_coherent = md_as_int(
                    &self.metadata,
                    &self.module_values,
                    fields.get(7).copied().flatten(),
                )
                .unwrap_or(0)
                    != 0;
                let is_rov = md_as_int(
                    &self.metadata,
                    &self.module_values,
                    fields.get(9).copied().flatten(),
                )
                .unwrap_or(0)
                    != 0;
                for offset in 0..range_size {
                    let key = (space, reg.saturating_add(offset));
                    if is_rov {
                        rov.insert(key);
                        coherent.insert(key);
                    } else if is_globally_coherent {
                        coherent.insert(key);
                    }
                }
            }
        };
        if let Some(res_nodes) = self.named_metadata.get("dx.resources") {
            if let Some(res_node) = md_as_node(&self.metadata, res_nodes.first().copied()) {
                scan_res_node(res_node);
            }
        }
        if let Some(ep_nodes) = self.named_metadata.get("dx.entryPoints") {
            for &ep_id in ep_nodes {
                if let Some(ep) = md_as_node(&self.metadata, Some(ep_id)) {
                    if let Some(res_node) = md_as_node(&self.metadata, ep.get(3).copied().flatten())
                    {
                        scan_res_node(res_node);
                    }
                }
            }
        }
        (rov, coherent)
    }

    /// Extracts the SM 6.6+ `[WaveSize(N)]` attribute from DXIL `!dx.entryPoints`
    /// extended property tag 11 (`kDxilWaveSizeTag`), if declared.
    pub(super) fn declared_wave_size(&self) -> Option<u32> {
        let ep_nodes = self.named_metadata.get("dx.entryPoints")?;
        for &ep_id in ep_nodes {
            let Some(ep) = md_as_node(&self.metadata, Some(ep_id)) else {
                continue;
            };
            let Some(props) = md_as_node(&self.metadata, ep.get(4).copied().flatten()) else {
                continue;
            };
            let mut i = 0usize;
            while i + 1 < props.len() {
                if md_as_int(&self.metadata, &self.module_values, props[i]) == Some(11) {
                    if let Some(ws_node) = md_as_node(&self.metadata, props[i + 1]) {
                        if let Some(ws) = md_as_int(
                            &self.metadata,
                            &self.module_values,
                            ws_node.first().copied().flatten(),
                        ) {
                            if ws > 0 {
                                return Some(ws as u32);
                            }
                        }
                    }
                }
                i += 2;
            }
        }
        None
    }
}

pub(super) fn read_val_id_rel(
    raw_op: u64,
    cur_val_id: usize,
    use_relative: bool,
    values: &[LlvmValue],
) -> Result<usize, AlError> {
    if !use_relative {
        let idx = usize::try_from(raw_op)
            .map_err(|_| AlError::parse("shader::dxil", "value ID overflows usize"))?;
        if idx >= MAX_VALUES {
            return Err(AlError::parse(
                "shader::dxil",
                format!("out-of-range value ID {idx} (limit {MAX_VALUES})"),
            ));
        }
        return Ok(idx);
    }
    let delta = raw_op as usize;
    if delta <= cur_val_id {
        let idx = cur_val_id - delta;
        if idx < values.len() {
            return Ok(idx);
        }
    }
    // Two's complement forward reference fallback (32-bit wrap in BitcodeWriter)
    let wrapped = (cur_val_id as u32).wrapping_sub(raw_op as u32) as usize;
    if wrapped < MAX_VALUES {
        return Ok(wrapped);
    }
    Err(AlError::parse(
        "shader::dxil",
        format!("out-of-range relative value ID {raw_op} at cursor {cur_val_id}"),
    ))
}

pub(super) fn read_val_type_pair(
    ops: &[u64],
    cursor: &mut usize,
    cur_val_id: usize,
    use_relative: bool,
    values: &mut Vec<LlvmValue>,
) -> Result<(usize, usize), AlError> {
    let raw = *ops
        .get(*cursor)
        .ok_or_else(|| AlError::parse("shader::dxil", "truncated value-type pair operand"))?;
    *cursor += 1;
    let val_id = read_val_id_rel(raw, cur_val_id, use_relative, values)?;
    if let Some(v) = values.get(val_id) {
        return Ok((val_id, v.ty));
    }
    let explicit_ty = *ops
        .get(*cursor)
        .ok_or_else(|| AlError::parse("shader::dxil", "missing forward-ref type ID"))?
        as usize;
    *cursor += 1;
    while values.len() <= val_id {
        values.push(LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::ForwardRef { ty: 0 },
        });
    }
    values[val_id] = LlvmValue {
        ty: explicit_ty,
        name: None,
        kind: LlvmValueKind::ForwardRef { ty: explicit_ty },
    };
    Ok((val_id, explicit_ty))
}

pub(super) fn read_plain_val(
    ops: &[u64],
    cursor: &mut usize,
    cur_val_id: usize,
    use_relative: bool,
    fallback_ty: usize,
    values: &mut Vec<LlvmValue>,
) -> Result<usize, AlError> {
    let raw = *ops
        .get(*cursor)
        .ok_or_else(|| AlError::parse("shader::dxil", "truncated value operand"))?;
    *cursor += 1;
    let val_id = read_val_id_rel(raw, cur_val_id, use_relative, values)?;
    if val_id >= values.len() {
        while values.len() <= val_id {
            values.push(LlvmValue {
                ty: fallback_ty,
                name: None,
                kind: LlvmValueKind::ForwardRef { ty: fallback_ty },
            });
        }
    }
    Ok(val_id)
}

pub(super) fn push_inst_value(
    values: &mut Vec<LlvmValue>,
    slot_id: usize,
    ty: usize,
) -> Result<(), AlError> {
    if slot_id >= MAX_VALUES {
        return Err(AlError::parse(
            "shader::dxil",
            "DXIL instruction value ID exceeds safety limit",
        ));
    }
    while values.len() <= slot_id {
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Inst { ty },
        });
    }
    values[slot_id].ty = ty;
    values[slot_id].kind = LlvmValueKind::Inst { ty };
    Ok(())
}

pub(super) fn find_or_insert_ptr_type(
    types: &mut Vec<LlvmType>,
    pointee: usize,
    addr_space: u32,
) -> Result<usize, AlError> {
    if let Some(pos) = types.iter().position(|t| {
        matches!(
            t,
            LlvmType::Pointer {
                pointee: p,
                addr_space: a
            } if *p == pointee && *a == addr_space
        )
    }) {
        return Ok(pos);
    }
    if types.len() >= MAX_TYPES {
        return Err(AlError::parse(
            "shader::dxil",
            "DXIL type table exceeds safety limit",
        ));
    }
    let idx = types.len();
    types.push(LlvmType::Pointer {
        pointee,
        addr_space,
    });
    Ok(idx)
}

pub(super) fn parse_function_block(
    blk: &BitcodeBlock,
    fn_val_id: usize,
    fn_name: String,
    fn_ty: usize,
    types: &mut Vec<LlvmType>,
    module_values: &[LlvmValue],
    use_relative: bool,
) -> Result<ParsedFunction, AlError> {
    let mut values = module_values.to_vec();
    let param_tys = match types.get(fn_ty) {
        Some(LlvmType::Function { params, .. }) => params.clone(),
        _ => Vec::new(),
    };
    for (idx, &pty) in param_tys.iter().enumerate() {
        if values.len() >= MAX_VALUES {
            return Err(AlError::parse(
                "shader::dxil",
                "DXIL function parameter list exceeds value safety limit",
            ));
        }
        values.push(LlvmValue {
            ty: pty,
            name: None,
            kind: LlvmValueKind::FuncArg {
                ty: pty,
                arg_index: idx as u32,
            },
        });
    }
    let mut cur_val_id = values.len();
    let mut blocks: Vec<Vec<IrInstruction>> = vec![Vec::new()];
    let mut cur_bb = 0usize;

    for item in &blk.items {
        match item {
            BitcodeItem::Block(sub) if sub.id == CONSTANTS_BLOCK_ID => {
                let start = values.len();
                parse_constants_block(sub, types, &mut values)?;
                cur_val_id += values.len() - start;
            }
            BitcodeItem::Block(sub) if sub.id == VALUE_SYMTAB_BLOCK_ID => {
                parse_value_symtab_block(sub, &mut values);
            }
            BitcodeItem::Block(_) => {}
            BitcodeItem::Record(rec) => {
                if cur_bb >= MAX_BASIC_BLOCKS {
                    return Err(AlError::parse(
                        "shader::dxil",
                        "DXIL basic block count exceeds safety limit",
                    ));
                }
                while cur_bb >= blocks.len() {
                    blocks.push(Vec::new());
                }
                match rec.code {
                    FUNC_CODE_DECLAREBLOCKS => {
                        let n = rec.ops.first().copied().unwrap_or(1).max(1) as usize;
                        if n > MAX_BASIC_BLOCKS {
                            return Err(AlError::parse("shader::dxil", "too many basic blocks"));
                        }
                        if blocks.len() < n {
                            blocks.resize_with(n, Vec::new);
                        }
                    }
                    FUNC_CODE_INST_BINOP => {
                        let mut c = 0usize;
                        let (lhs, ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let rhs = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            ty,
                            &mut values,
                        )?;
                        let op = *rec.ops.get(c).unwrap_or(&0) as u32;
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, ty)?;
                        blocks[cur_bb].push(IrInstruction::BinOp {
                            res_id,
                            ty,
                            op,
                            lhs,
                            rhs,
                        });
                    }
                    FUNC_CODE_INST_CAST => {
                        let mut c = 0usize;
                        let (val, _) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let dst_ty = *rec.ops.get(c).unwrap_or(&0) as usize;
                        let op = *rec.ops.get(c + 1).unwrap_or(&0) as u32;
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, dst_ty)?;
                        blocks[cur_bb].push(IrInstruction::Cast {
                            res_id,
                            dst_ty,
                            op,
                            val,
                        });
                    }
                    FUNC_CODE_INST_CMP2 => {
                        let mut c = 0usize;
                        let (lhs, op_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let rhs = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            op_ty,
                            &mut values,
                        )?;
                        let pred = *rec.ops.get(c).unwrap_or(&0) as u32;
                        let bool_ty = types
                            .iter()
                            .position(|t| *t == LlvmType::Integer(1))
                            .unwrap_or(op_ty);
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, bool_ty)?;
                        blocks[cur_bb].push(IrInstruction::Cmp {
                            res_id,
                            ty: bool_ty,
                            lhs,
                            rhs,
                            pred,
                        });
                    }
                    FUNC_CODE_INST_VSELECT => {
                        let mut c = 0usize;
                        let (t_val, ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let f_val = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            ty,
                            &mut values,
                        )?;
                        let cond = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            0,
                            &mut values,
                        )?;
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, ty)?;
                        blocks[cur_bb].push(IrInstruction::Select {
                            res_id,
                            ty,
                            cond,
                            t_val,
                            f_val,
                        });
                    }
                    FUNC_CODE_INST_EXTRACTVAL => {
                        let mut c = 0usize;
                        let (agg, agg_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let indices: Vec<u32> = rec.ops[c..].iter().map(|&v| v as u32).collect();
                        let mut ty = agg_ty;
                        for &idx in &indices {
                            ty = match types.get(ty) {
                                Some(LlvmType::Struct { fields, .. }) => {
                                    fields.get(idx as usize).copied().unwrap_or(0)
                                }
                                Some(LlvmType::Array { elem, .. }) => *elem,
                                _ => 0,
                            };
                        }
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, ty)?;
                        blocks[cur_bb].push(IrInstruction::ExtractVal {
                            res_id,
                            ty,
                            agg,
                            indices,
                        });
                    }
                    FUNC_CODE_INST_INSERTVAL => {
                        let mut c = 0usize;
                        let (agg, agg_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let (val, _) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let indices: Vec<u32> = rec.ops[c..].iter().map(|&v| v as u32).collect();
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, agg_ty)?;
                        blocks[cur_bb].push(IrInstruction::InsertVal {
                            res_id,
                            ty: agg_ty,
                            agg,
                            val,
                            indices,
                        });
                    }
                    FUNC_CODE_INST_EXTRACTELT => {
                        let mut c = 0usize;
                        let (vec, vec_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let (idx, _) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let elem_ty = match types.get(vec_ty) {
                            Some(LlvmType::Vector { elem, .. }) => *elem,
                            _ => 0,
                        };
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, elem_ty)?;
                        blocks[cur_bb].push(IrInstruction::ExtractElt {
                            res_id,
                            ty: elem_ty,
                            vec,
                            idx,
                        });
                    }
                    FUNC_CODE_INST_INSERTELT => {
                        let mut c = 0usize;
                        let (vec, vec_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let elt = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            0,
                            &mut values,
                        )?;
                        let (idx, _) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, vec_ty)?;
                        blocks[cur_bb].push(IrInstruction::InsertElt {
                            res_id,
                            ty: vec_ty,
                            vec,
                            elt,
                            idx,
                        });
                    }
                    FUNC_CODE_INST_SHUFFLEVEC => {
                        let mut c = 0usize;
                        let (v1, v1_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let v2 = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            v1_ty,
                            &mut values,
                        )?;
                        let (mask, mask_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let res_ty = match (types.get(v1_ty).cloned(), types.get(mask_ty).cloned())
                        {
                            (
                                Some(LlvmType::Vector { elem, .. }),
                                Some(LlvmType::Vector { len: mask_len, .. }),
                            ) => {
                                if let Some(idx) = types.iter().position(|t| {
                                    matches!(t, LlvmType::Vector { len, elem: e } if *len == mask_len && *e == elem)
                                }) {
                                    idx
                                } else {
                                    if types.len() >= MAX_TYPES {
                                        return Err(AlError::parse(
                                            "shader::dxil",
                                            "DXIL type table exceeds safety limit",
                                        ));
                                    }
                                    let idx = types.len();
                                    types.push(LlvmType::Vector {
                                        len: mask_len,
                                        elem,
                                    });
                                    idx
                                }
                            }
                            _ => v1_ty,
                        };
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, res_ty)?;
                        blocks[cur_bb].push(IrInstruction::ShuffleVec {
                            res_id,
                            ty: res_ty,
                            v1,
                            v2,
                            mask,
                        });
                    }
                    FUNC_CODE_INST_ALLOCA => {
                        let ty0 = *rec.ops.first().unwrap_or(&0) as usize;
                        let align_and_flags = rec.ops.get(3).copied().unwrap_or(0);
                        let explicit_type = (align_and_flags & (1 << 6)) != 0;
                        let (elem_ty, ptr_ty) = if explicit_type
                            || !matches!(types.get(ty0), Some(LlvmType::Pointer { .. }))
                        {
                            let pty = find_or_insert_ptr_type(types, ty0, 0)?;
                            (ty0, pty)
                        } else {
                            let elem = match types.get(ty0) {
                                Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                                _ => ty0,
                            };
                            (elem, ty0)
                        };
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, ptr_ty)?;
                        blocks[cur_bb].push(IrInstruction::Alloca {
                            res_id,
                            elem_ty,
                            ptr_ty,
                        });
                    }
                    FUNC_CODE_INST_LOAD => {
                        let mut c = 0usize;
                        let (ptr, ptr_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let elem_ty = if rec.ops.len().saturating_sub(c) >= 3 {
                            rec.ops[c] as usize
                        } else {
                            match types.get(ptr_ty) {
                                Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                                _ => 0,
                            }
                        };
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, elem_ty)?;
                        blocks[cur_bb].push(IrInstruction::Load {
                            res_id,
                            ty: elem_ty,
                            ptr,
                        });
                    }
                    FUNC_CODE_INST_STORE | FUNC_CODE_INST_STORE_OLD => {
                        let mut c = 0usize;
                        let (ptr, _) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let (val, _) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        blocks[cur_bb].push(IrInstruction::Store { ptr, val });
                    }
                    FUNC_CODE_INST_CMPXCHG | FUNC_CODE_INST_CMPXCHG_OLD => {
                        let mut c = 0usize;
                        let (ptr, ptr_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let elem_ty = match types.get(ptr_ty) {
                            Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                            _ => 0,
                        };
                        let cmp = if rec.code == FUNC_CODE_INST_CMPXCHG {
                            read_val_type_pair(
                                &rec.ops,
                                &mut c,
                                cur_val_id,
                                use_relative,
                                &mut values,
                            )?
                            .0
                        } else {
                            read_plain_val(
                                &rec.ops,
                                &mut c,
                                cur_val_id,
                                use_relative,
                                elem_ty,
                                &mut values,
                            )?
                        };
                        let val = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            elem_ty,
                            &mut values,
                        )?;
                        let res_ty = types
                            .iter()
                            .position(|t| match t {
                                LlvmType::Struct { fields, .. } if fields.len() == 2 => {
                                    fields[0] == elem_ty
                                        && matches!(
                                            types.get(fields[1]),
                                            Some(LlvmType::Integer(1))
                                        )
                                }
                                _ => false,
                            })
                            .unwrap_or(0);
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, res_ty)?;
                        blocks[cur_bb].push(IrInstruction::AtomicCmpXchg {
                            res_id,
                            elem_ty,
                            ptr,
                            cmp,
                            val,
                        });
                    }
                    FUNC_CODE_INST_ATOMICRMW => {
                        let mut c = 0usize;
                        let (ptr, ptr_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let elem_ty = match types.get(ptr_ty) {
                            Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                            _ => 0,
                        };
                        let val = read_plain_val(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            elem_ty,
                            &mut values,
                        )?;
                        let op = *rec.ops.get(c).unwrap_or(&0) as u32;
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, elem_ty)?;
                        blocks[cur_bb].push(IrInstruction::AtomicRmw {
                            res_id,
                            ty: elem_ty,
                            op,
                            ptr,
                            val,
                        });
                    }
                    FUNC_CODE_INST_FENCE => {
                        // Memory ordering + sync scope only (void instruction; does not allocate a value ID).
                    }
                    FUNC_CODE_INST_GEP
                    | FUNC_CODE_INST_GEP_OLD
                    | FUNC_CODE_INST_INBOUNDS_GEP_OLD => {
                        let mut c = if rec.code == FUNC_CODE_INST_GEP { 2 } else { 0 };
                        if rec.code == FUNC_CODE_INST_GEP && rec.ops.len() >= 2 {
                            // [inbounds, elem_ty, ptr_pair, indices...]
                        } else {
                            c = 0;
                        }
                        let (base, ptr_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let mut indices = Vec::new();
                        while c < rec.ops.len() {
                            let (idx, _) = read_val_type_pair(
                                &rec.ops,
                                &mut c,
                                cur_val_id,
                                use_relative,
                                &mut values,
                            )?;
                            indices.push(idx);
                        }
                        let base_addr_space = match types.get(ptr_ty) {
                            Some(LlvmType::Pointer { addr_space, .. }) => *addr_space,
                            _ => 0,
                        };
                        let mut walked_elem_ty: Option<usize> =
                            if rec.code == FUNC_CODE_INST_GEP && rec.ops.len() >= 2 {
                                Some(rec.ops[1] as usize)
                            } else {
                                match types.get(ptr_ty) {
                                    Some(LlvmType::Pointer { pointee, .. }) => Some(*pointee),
                                    _ => None,
                                }
                            };
                        if let Some(ref mut cur_ty) = walked_elem_ty {
                            for &idx_val in indices.iter().skip(1) {
                                *cur_ty = match types.get(*cur_ty) {
                                    Some(LlvmType::Array { elem, .. })
                                    | Some(LlvmType::Vector { elem, .. }) => *elem,
                                    Some(LlvmType::Struct { fields, .. }) => {
                                        let ci = resolve_const_u32_in_values(idx_val, &values)
                                            .unwrap_or(0)
                                            as usize;
                                        fields.get(ci).copied().unwrap_or(*cur_ty)
                                    }
                                    _ => break,
                                };
                            }
                        }
                        let res_ptr_ty = if let Some(elem_ty) = walked_elem_ty {
                            find_or_insert_ptr_type(types, elem_ty, base_addr_space)?
                        } else {
                            ptr_ty
                        };
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, res_ptr_ty)?;
                        blocks[cur_bb].push(IrInstruction::Gep {
                            res_id,
                            ptr_ty: res_ptr_ty,
                            base,
                            indices,
                        });
                    }
                    FUNC_CODE_INST_PHI => {
                        let ty = *rec.ops.first().unwrap_or(&0) as usize;
                        let mut incoming = Vec::new();
                        let mut c = 1usize;
                        while c + 1 < rec.ops.len() {
                            let raw_v = rec.ops[c];
                            let bb = rec.ops[c + 1] as usize;
                            let val_id = if use_relative {
                                let delta = decode_sign_rotated_vbr(raw_v);
                                let computed = (cur_val_id as i64).wrapping_sub(delta);
                                if computed < 0 || computed as usize >= MAX_VALUES {
                                    return Err(AlError::parse(
                                        "shader::dxil",
                                        "PHI incoming value ID out of bounds",
                                    ));
                                }
                                computed as usize
                            } else {
                                let id = usize::try_from(raw_v).map_err(|_| {
                                    AlError::parse(
                                        "shader::dxil",
                                        "PHI incoming value ID out of bounds",
                                    )
                                })?;
                                if id >= MAX_VALUES {
                                    return Err(AlError::parse(
                                        "shader::dxil",
                                        "PHI incoming value ID out of bounds",
                                    ));
                                }
                                id
                            };
                            while values.len() <= val_id {
                                values.push(LlvmValue {
                                    ty,
                                    name: None,
                                    kind: LlvmValueKind::ForwardRef { ty },
                                });
                            }
                            incoming.push((val_id, bb));
                            c += 2;
                        }
                        let res_id = cur_val_id;
                        cur_val_id += 1;
                        push_inst_value(&mut values, res_id, ty)?;
                        blocks[cur_bb].push(IrInstruction::Phi {
                            res_id,
                            ty,
                            incoming,
                        });
                    }
                    FUNC_CODE_INST_CALL => {
                        let cc_info = rec.ops.get(1).copied().unwrap_or(0);
                        let mut c = 2usize;
                        // Spec: LLVM 3.7 BitcodeReader.cpp Ã¢â‚¬â€ CALL_FMF (bit 17) precedes explicit fn type & callee.
                        if (cc_info & (1 << 17)) != 0 {
                            c += 1;
                        }
                        let explicit_fn_ty = if (cc_info & (1 << 15)) != 0 {
                            let fty = *rec.ops.get(c).unwrap_or(&0) as usize;
                            c += 1;
                            Some(fty)
                        } else {
                            None
                        };
                        let (callee_id, callee_val_ty) = read_val_type_pair(
                            &rec.ops,
                            &mut c,
                            cur_val_id,
                            use_relative,
                            &mut values,
                        )?;
                        let fty_idx =
                            explicit_fn_ty.unwrap_or_else(|| match types.get(callee_val_ty) {
                                Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                                _ => callee_val_ty,
                            });
                        let (ret_ty, param_tys_fn, is_vararg) = match types.get(fty_idx) {
                            Some(LlvmType::Function {
                                is_vararg,
                                ret,
                                params,
                            }) => (*ret, params.clone(), *is_vararg),
                            _ => (0, Vec::new(), false),
                        };
                        let mut args = Vec::new();
                        let mut arg_idx = 0usize;
                        while c < rec.ops.len() {
                            if let Some(&pty) = param_tys_fn.get(arg_idx) {
                                if matches!(types.get(pty), Some(LlvmType::Metadata)) {
                                    c += 1;
                                    arg_idx += 1;
                                    continue;
                                }
                                let v = read_plain_val(
                                    &rec.ops,
                                    &mut c,
                                    cur_val_id,
                                    use_relative,
                                    pty,
                                    &mut values,
                                )?;
                                args.push(v);
                            } else if is_vararg {
                                let (v, _) = read_val_type_pair(
                                    &rec.ops,
                                    &mut c,
                                    cur_val_id,
                                    use_relative,
                                    &mut values,
                                )?;
                                args.push(v);
                            } else {
                                let v = read_plain_val(
                                    &rec.ops,
                                    &mut c,
                                    cur_val_id,
                                    use_relative,
                                    0,
                                    &mut values,
                                )?;
                                args.push(v);
                            }
                            arg_idx += 1;
                        }
                        let callee_name = values
                            .get(callee_id)
                            .and_then(|v| v.name.clone())
                            .unwrap_or_default();
                        let is_void = matches!(types.get(ret_ty), Some(LlvmType::Void) | None);
                        let res_id = if is_void {
                            None
                        } else {
                            let id = cur_val_id;
                            cur_val_id += 1;
                            push_inst_value(&mut values, id, ret_ty)?;
                            Some(id)
                        };
                        blocks[cur_bb].push(IrInstruction::Call {
                            res_id,
                            ret_ty,
                            callee_id,
                            callee_name,
                            args,
                        });
                    }
                    FUNC_CODE_INST_RET => {
                        let val = if rec.ops.is_empty() {
                            None
                        } else {
                            let mut c = 0usize;
                            let (v, _) = read_val_type_pair(
                                &rec.ops,
                                &mut c,
                                cur_val_id,
                                use_relative,
                                &mut values,
                            )?;
                            Some(v)
                        };
                        blocks[cur_bb].push(IrInstruction::Ret { val });
                        cur_bb += 1;
                    }
                    FUNC_CODE_INST_BR => {
                        if rec.ops.len() == 1 {
                            blocks[cur_bb].push(IrInstruction::Br {
                                target_bb: rec.ops[0] as usize,
                            });
                        } else if rec.ops.len() >= 3 {
                            let true_bb = rec.ops[0] as usize;
                            let false_bb = rec.ops[1] as usize;
                            let mut c = 2usize;
                            let cond = read_plain_val(
                                &rec.ops,
                                &mut c,
                                cur_val_id,
                                use_relative,
                                0,
                                &mut values,
                            )?;
                            blocks[cur_bb].push(IrInstruction::CondBr {
                                true_bb,
                                false_bb,
                                cond,
                            });
                        }
                        cur_bb += 1;
                    }
                    FUNC_CODE_INST_SWITCH => {
                        let cond = rec
                            .ops
                            .get(1)
                            .map(|&raw| read_val_id_rel(raw, cur_val_id, use_relative, &values))
                            .transpose()?
                            .unwrap_or(0);
                        let default_bb = rec.ops.get(2).copied().unwrap_or(0) as usize;
                        let mut cases = Vec::new();
                        let mut c = 3usize;
                        while c + 1 < rec.ops.len() {
                            // In LLVM 3.7 bitcode, FUNC_CODE_INST_SWITCH encodes the condition operand
                            // relative to cur_val_id when use_relative is set, whereas case constants
                            // are always stored as absolute ValueList indices.
                            let case_val_id = rec.ops[c] as usize;
                            let case_val = match values.get(case_val_id).map(|v| &v.kind) {
                                Some(LlvmValueKind::Constant {
                                    val: LlvmConstant::Int(v),
                                    ..
                                }) => *v,
                                _ => 0,
                            };
                            let bb = rec.ops[c + 1] as usize;
                            cases.push((case_val, bb));
                            c += 2;
                        }
                        blocks[cur_bb].push(IrInstruction::Switch {
                            cond,
                            default_bb,
                            cases,
                        });
                        cur_bb += 1;
                    }
                    FUNC_CODE_INST_UNREACHABLE => {
                        blocks[cur_bb].push(IrInstruction::Unreachable);
                        cur_bb += 1;
                    }
                    _ => {}
                }
            }
        }
    }

    // Drop trailing empty placeholder block if any
    while blocks.len() > 1 && blocks.last().is_some_and(Vec::is_empty) {
        blocks.pop();
    }

    Ok(ParsedFunction {
        fn_val_id,
        name: fn_name,
        fn_ty,
        values,
        blocks,
    })
}

pub(super) fn parse_dxil_module(
    bitcode: &[u8],
    header_hint: Option<(ShaderStage, u8, u8)>,
    container_inputs: &[DxbcSignatureElement],
    container_outputs: &[DxbcSignatureElement],
) -> Result<ParsedDxilModule, AlError> {
    parse_dxil_module_for_entry(
        bitcode,
        header_hint,
        container_inputs,
        container_outputs,
        None,
    )
    .map(|(m, _)| m)
}

pub(super) fn parse_dxil_module_for_entry(
    bitcode: &[u8],
    header_hint: Option<(ShaderStage, u8, u8)>,
    container_inputs: &[DxbcSignatureElement],
    container_outputs: &[DxbcSignatureElement],
    target_export: Option<&str>,
) -> Result<(ParsedDxilModule, Vec<DxilLibraryEntryMeta>), AlError> {
    let top_blocks = parse_bitcode_stream(bitcode)?;
    let module_blk = top_blocks
        .iter()
        .find(|b| b.id == MODULE_BLOCK_ID)
        .ok_or_else(|| AlError::parse("shader::dxil", "missing LLVM MODULE_BLOCK"))?;

    let mut use_relative = false;
    let mut types = Vec::new();
    let mut values = Vec::new();
    let mut metadata = Vec::new();
    let mut named_metadata = BTreeMap::new();
    let mut defined_fn_queue: Vec<(usize, usize)> = Vec::new();
    let mut fn_blocks: Vec<&BitcodeBlock> = Vec::new();

    for item in &module_blk.items {
        match item {
            BitcodeItem::Record(rec) => match rec.code {
                MODULE_CODE_VERSION => {
                    let ver = rec.ops.first().copied().unwrap_or(0);
                    use_relative = ver >= 1;
                }
                MODULE_CODE_GLOBALVAR => {
                    if values.len() >= MAX_VALUES {
                        return Err(AlError::parse("shader::dxil", "value limit exceeded"));
                    }
                    let raw_ty = rec.ops.first().copied().unwrap_or(0) as usize;
                    let flags = rec.ops.get(1).copied().unwrap_or(0);
                    // Spec: LLVM 3.7 BitcodeReader.cpp Ã¢â‚¬â€ `(flags & 2) != 0` means `raw_ty` is the explicit
                    // value/pointee type and must be wrapped in a Pointer; `(flags & 2) == 0` is already Pointer.
                    let explicit_ty = (flags & 2) != 0;
                    let ptr_ty = if explicit_ty {
                        if types.len() >= MAX_TYPES {
                            return Err(AlError::parse(
                                "shader::dxil",
                                "DXIL type table exceeds safety limit",
                            ));
                        }
                        let aspace = (flags >> 2) as u32;
                        let new_idx = types.len();
                        types.push(LlvmType::Pointer {
                            pointee: raw_ty,
                            addr_space: aspace,
                        });
                        new_idx
                    } else {
                        raw_ty
                    };
                    let init = rec.ops.get(2).copied().and_then(|v| {
                        if v == 0 {
                            None
                        } else {
                            Some((v - 1) as usize)
                        }
                    });
                    values.push(LlvmValue {
                        ty: ptr_ty,
                        name: None,
                        kind: LlvmValueKind::GlobalVar { ty: ptr_ty, init },
                    });
                }
                MODULE_CODE_FUNCTION => {
                    if values.len() >= MAX_VALUES {
                        return Err(AlError::parse("shader::dxil", "value limit exceeded"));
                    }
                    let raw_ty = rec.ops.first().copied().unwrap_or(0) as usize;
                    let is_proto = rec.ops.get(2).copied().unwrap_or(0) != 0;
                    let fn_ty = match types.get(raw_ty) {
                        Some(LlvmType::Pointer { pointee, .. }) => *pointee,
                        _ => raw_ty,
                    };
                    let val_id = values.len();
                    values.push(LlvmValue {
                        ty: raw_ty,
                        name: None,
                        kind: LlvmValueKind::FunctionDecl { fn_ty, is_proto },
                    });
                    if !is_proto {
                        defined_fn_queue.push((val_id, fn_ty));
                    }
                }
                MODULE_CODE_ALIAS | MODULE_CODE_ALIAS_NEW => {
                    if values.len() >= MAX_VALUES {
                        return Err(AlError::parse("shader::dxil", "value limit exceeded"));
                    }
                    let ty = rec.ops.first().copied().unwrap_or(0) as usize;
                    values.push(LlvmValue {
                        ty,
                        name: None,
                        kind: LlvmValueKind::GlobalVar { ty, init: None },
                    });
                }
                _ => {}
            },
            BitcodeItem::Block(sub) => match sub.id {
                TYPE_BLOCK_ID_NEW => parse_types_block(sub, &mut types)?,
                CONSTANTS_BLOCK_ID => parse_constants_block(sub, &types, &mut values)?,
                VALUE_SYMTAB_BLOCK_ID => parse_value_symtab_block(sub, &mut values),
                METADATA_BLOCK_ID => {
                    parse_metadata_block(sub, &mut metadata, &mut named_metadata)?;
                }
                FUNCTION_BLOCK_ID => fn_blocks.push(sub),
                PARAMATTR_BLOCK_ID
                | PARAMATTR_GROUP_BLOCK_ID
                | METADATA_ATTACHMENT_ID
                | USELIST_BLOCK_ID => {}
                _ => {}
            },
        }
    }

    let ExtractedDxilMeta {
        mut stage,
        sm_major,
        sm_minor,
        shader_flags,
        workgroup_size,
        gs_state,
        hs_state,
        ds_state,
        ms_state,
        as_state,
        mut entry_fn_val_id,
        lib_entries,
        inputs,
        outputs,
        prim_outputs,
        resources,
    } = extract_dxil_metadata(
        header_hint,
        container_inputs,
        container_outputs,
        &types,
        &values,
        &metadata,
        &named_metadata,
        target_export,
    );

    if let Some(target_name) = target_export {
        if let Some(matched) = lib_entries
            .iter()
            .find(|e| e.export_name == target_name || e.raw_name == target_name)
        {
            stage = matched.stage;
            entry_fn_val_id = Some(matched.fn_val_id);
        } else {
            return Err(AlError::parse(
                "shader::dxil",
                format!("DXIL library export `{target_name}` not found"),
            ));
        }
    }

    if fn_blocks.len() > MAX_FUNCTIONS {
        return Err(AlError::parse(
            "shader::dxil",
            format!(
                "DXIL function block count {} exceeds {MAX_FUNCTIONS} limit",
                fn_blocks.len()
            ),
        ));
    }
    let other_export_fn_ids: std::collections::BTreeSet<usize> = if target_export.is_some() {
        lib_entries
            .iter()
            .filter(|e| Some(e.fn_val_id) != entry_fn_val_id)
            .map(|e| e.fn_val_id)
            .collect()
    } else {
        std::collections::BTreeSet::new()
    };
    let mut parsed_fns = Vec::new();
    let mut total_fn_values = 0usize;
    for (idx, blk) in fn_blocks.into_iter().enumerate() {
        let Some(&(fn_val_id, fn_ty)) = defined_fn_queue.get(idx) else {
            return Err(AlError::parse(
                "shader::dxil",
                "FUNCTION_BLOCK has no matching defined MODULE_CODE_FUNCTION",
            ));
        };
        let fn_name = values
            .get(fn_val_id)
            .and_then(|v| v.name.clone())
            .unwrap_or_else(|| format!("fn_{idx}"));
        if other_export_fn_ids.contains(&fn_val_id) {
            continue;
        }
        let pf = parse_function_block(
            blk,
            fn_val_id,
            fn_name,
            fn_ty,
            &mut types,
            &values,
            use_relative,
        )?;
        total_fn_values = total_fn_values.saturating_add(pf.values.len());
        if total_fn_values > MAX_TOTAL_FN_VALUES {
            return Err(AlError::parse(
                "shader::dxil",
                "DXIL cumulative function value table exceeds safety limit",
            ));
        }
        parsed_fns.push(pf);
    }

    let mut patch_constant_function = hs_state
        .and_then(|hs| hs.patch_const_fn_val_id)
        .and_then(|pcf_id| parsed_fns.iter().find(|f| f.fn_val_id == pcf_id).cloned());
    let mut entry_function = if let Some(target_id) = entry_fn_val_id {
        parsed_fns
            .iter()
            .find(|f| f.fn_val_id == target_id)
            .cloned()
            .or_else(|| parsed_fns.first().cloned())
    } else {
        parsed_fns.first().cloned()
    };

    let pcf_val_id = patch_constant_function.as_ref().map(|f| f.fn_val_id);
    let entry_val_id = entry_function.as_ref().map(|f| f.fn_val_id);
    let helpers: Vec<ParsedFunction> = parsed_fns
        .into_iter()
        .filter(|f| Some(f.fn_val_id) != entry_val_id && Some(f.fn_val_id) != pcf_val_id)
        .collect();
    if !helpers.is_empty() {
        let mod_vals_len = values.len();
        if let Some(ref mut ef) = entry_function {
            super::dxil_inline::inline_helper_calls(ef, &helpers, mod_vals_len)?;
        }
        if let Some(ref mut pcf) = patch_constant_function {
            super::dxil_inline::inline_helper_calls(pcf, &helpers, mod_vals_len)?;
        }
    }

    if entry_function.is_none() && target_export.is_some() {
        return Err(AlError::parse(
            "shader::dxil",
            "DXIL module contains no matching library entry function body",
        ));
    }
    if entry_function.is_none() && target_export.is_none() && lib_entries.is_empty() {
        return Err(AlError::parse(
            "shader::dxil",
            "DXIL module contains no entry function body",
        ));
    }

    Ok((
        ParsedDxilModule {
            stage,
            sm_major,
            sm_minor,
            shader_flags,
            workgroup_size,
            gs_state,
            hs_state,
            ds_state,
            ms_state,
            as_state,
            types,
            module_values: values,
            metadata,
            named_metadata,
            inputs,
            outputs,
            prim_outputs,
            resources,
            entry_function,
            patch_constant_function,
        },
        lib_entries,
    ))
}
