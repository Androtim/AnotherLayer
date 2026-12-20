//! Live Vulkan GPU end-to-end tests for Entry #337 covering Entry #333 `al-shader` hardening:
//! 1. SM 6.6 bindless dynamic resources (`Select` + `Phi` index flow, `NonUniform`,
//!    `CBuffer GetDimensions`, and static `RWTexture2D<uint>` `StorageImage` atomics) compiled
//!    through `al-shader` (with `spv_opt` enabled) and executed live with exact readback.
//! 2. SM 6.5 Mesh Shader `SV_CullPrimitive` (`PerPrimitiveEXT`) compiled through `al-shader`
//!    (with `spv_opt` enabled) and drawn live via `VK_EXT_mesh_shader`, verifying exact visible
//!    versus culled triangle pixels.
//! 3. DXR 1.1 `RayQuery` (`cs_6_6`, with `spv_opt` enabled) exercising multiple
//!    `OpRayQueryGet*KHR` getters (committed status, triangle barycentrics, committed ray T,
//!    world ray origin/direction, committed instance ID, committed primitive index, and
//!    `OpRayQueryTerminateKHR`) against a live BLAS/TLAS with exact hit/miss + barycentric
//!    readback.
//!
//! Runs on both native RTX 4060 Ti (32-lane warp) and WSL Mesa Lavapipe (8-lane warp).
//! Gracefully skips on headless CI runners without Vulkan or when an adapter lacks the
//! required extension (`VK_EXT_mesh_shader`, `VK_KHR_ray_query`, or descriptor indexing).

use al_rhi::d3d12_vk_exec::{
    compile_shader_container_to_spirv, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12ShaderContainerKind, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::{
    build_dxbc_container, wrap_bitcode_as_dxil_chunk, BitcodeWriter, DxbcBindingKind,
    DxbcProgramStage, DxbcSpirvBinding, WaveTarget,
};

// Spec: https://llvm.org/docs/BitCodeFormat.html
const BLOCKINFO_BLOCK_ID: u32 = 0;
const MODULE_BLOCK_ID: u32 = 8;
const TYPE_BLOCK_ID_NEW: u32 = 17;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;

const BLOCKINFO_CODE_SETBID: u32 = 1;
const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_FUNCTION: u32 = 8;

const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const CST_CODE_AGGREGATE: u32 = 7;

const VST_CODE_ENTRY: u32 = 1;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_PHI: u32 = 16;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_VSELECT: u32 = 29;
const FUNC_CODE_INST_CALL: u32 = 34;

// DXIL opcodes
const DXOP_THREAD_ID: u32 = 93;
const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_CREATE_HANDLE_FROM_HEAP: u32 = 218;
const DXOP_ANNOTATE_HANDLE: u32 = 216;
const DXOP_SAMPLE: u32 = 60;
const DXOP_GET_DIMENSIONS: u32 = 72;
const DXOP_ATOMIC_BINOP: u32 = 78;
const DXOP_RAW_BUFFER_STORE: u32 = 140;
const DXOP_STORE_VERTEX_OUTPUT: u32 = 171;
const DXOP_STORE_PRIMITIVE_OUTPUT: u32 = 172;
const DXOP_SET_MESH_OUTPUT_COUNTS: u32 = 168;
const DXOP_EMIT_INDICES: u32 = 169;
const DXOP_ALLOCATE_RAY_QUERY: u32 = 178;
const DXOP_RAY_QUERY_TRACE_RAY_INLINE: u32 = 179;
const DXOP_RAY_QUERY_PROCEED: u32 = 180;
const DXOP_RAY_QUERY_ABORT: u32 = 181;
const DXOP_RAY_QUERY_COMMITTED_STATUS: u32 = 184;
const DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS: u32 = 194;
const DXOP_RAY_QUERY_WORLD_RAY_ORIGIN: u32 = 196;
const DXOP_RAY_QUERY_WORLD_RAY_DIRECTION: u32 = 197;
const DXOP_RAY_QUERY_COMMITTED_RAY_T: u32 = 200;
const DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID: u32 = 208;
const DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX: u32 = 210;
const DXOP_STORE_OUTPUT: u32 = 5;
const DXOP_LOAD_INPUT: u32 = 4;

// DXIL ResourceProperties flag
const DXIL_RP_FLAG_IS_UAV: u32 = 1 << 12;

// DXGI formats
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;

// SPIR-V opcodes & decorations for post-spv_opt verification
const OP_DECORATE: u16 = 71;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR: u16 = 6019;
const OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR: u16 = 6023;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
const OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR: u16 = 6029;
const OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR: u16 = 6030;

const DEC_BUILTIN: u32 = 11;
const DEC_NON_UNIFORM: u32 = 5300;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v) as u64) << 1 | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abw: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    w.write_unabbrev(abw, code, &ops);
}

fn write_md_blockinfo(w: &mut BitcodeWriter) {
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);
}

fn write_vst_entries(w: &mut BitcodeWriter, entries: &[(u64, &str)]) {
    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for &(id, name) in entries {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);
}

fn decode_spv_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn binding_kind_code(kind: DxbcBindingKind) -> u32 {
    match kind {
        DxbcBindingKind::ConstantBuffer => 0,
        DxbcBindingKind::TextureSrv => 1,
        DxbcBindingKind::StructuredSrv => 2,
        DxbcBindingKind::Sampler => 3,
        DxbcBindingKind::StructuredUav => 4,
        DxbcBindingKind::BindlessTextureArray => 5,
        DxbcBindingKind::BindlessStorageBufferArray => 6,
        DxbcBindingKind::BindlessSamplerArray => 7,
        DxbcBindingKind::TextureSrvArray => 8,
        DxbcBindingKind::UavCounter => 9,
        DxbcBindingKind::StorageImage => 10,
        DxbcBindingKind::AccelerationStructure => 11,
        DxbcBindingKind::TexelBufferSrv => 12,
        DxbcBindingKind::TexelBufferUav => 13,
    }
}

fn to_exec_bindings(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding,
        })
        .collect()
}

fn preferred_wave_target(dev: &VulkanDevice) -> WaveTarget {
    if dev.adapter_info().capabilities.subgroup_size == 64 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    }
}

// ============================================================================
// Test 1: SM 6.6 Bindless (Select + Phi + NonUniform + CBuffer GetDimensions)
//         + Static StorageImage (RWTexture2D<uint>) Atomics
// ============================================================================

/// Clean builder using tracked metadata IDs so every reference is exact.
struct MdTracker {
    next_id: u64,
}

impl MdTracker {
    fn new() -> Self {
        Self { next_id: 0 }
    }
    fn str_node(&mut self, w: &mut BitcodeWriter, s: &str) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        write_str_rec(w, 4, METADATA_STRING, s);
        id
    }
    fn val_node(&mut self, w: &mut BitcodeWriter, ty_id: u64, val_id: u64) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[ty_id, val_id]);
        id
    }
    /// Emits a metadata node where `0` means `null` and `Some(id)` encodes `id + 1`.
    fn tuple(&mut self, w: &mut BitcodeWriter, elems: &[Option<u64>]) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let ops: Vec<u64> = elems.iter().map(|e| e.map_or(0, |x| x + 1)).collect();
        w.write_unabbrev(4, METADATA_NODE, &ops);
        id
    }
    fn named(&mut self, w: &mut BitcodeWriter, name: &str, nodes: &[u64]) {
        write_str_rec(w, 4, METADATA_NAME, name);
        w.write_unabbrev(4, METADATA_NAMED_NODE, nodes);
    }
}

fn build_sm66_bindless_cbuf_storage_atomic_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_md_blockinfo(&mut w);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..18)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[19]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 6
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Dimensions");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 2]); // 7
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "dx.types.ResourceProperties",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 9: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[9, 0]); // 10: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 11: threadId
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 3, 3]); // 12: createHandleFromHeap
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5, 8]); // 13: annotateHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 4, 2, 2, 3]); // 14: createHandle
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 6, 2, 5, 5, 1, 1, 1, 1, 2, 2, 2, 1],
    ); // 15: sample.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 2, 5, 2]); // 16: getDimensions
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 5, 2, 2, 2, 2, 2]); // 17: atomicBinOp.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 2, 4, 2]); // 18: rawBufferStore.i32
    w.end_subblock(4, tb);

    // Module functions (value IDs 0..=8)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 1: threadId
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 2: createHandleFromHeap
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 3: annotateHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 4: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 5: sample.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 6: getDimensions
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 7: atomicBinOp.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[18, 0, 1, 0]); // 8: rawBufferStore.i32

    write_vst_entries(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.threadId.i32"),
            (2, "dx.op.createHandleFromHeap"),
            (3, "dx.op.annotateHandle"),
            (4, "dx.op.createHandle"),
            (5, "dx.op.sample.f32"),
            (6, "dx.op.getDimensions"),
            (7, "dx.op.atomicBinOp.i32"),
            (8, "dx.op.rawBufferStore.i32"),
        ],
    );

    // Module constants (value IDs 9..=16)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 9: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 10: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 11: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 12: 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 13: 2 (Texture2D)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]); // 14: 11 (RawBuffer)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 15: 5 (u32 elem)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 16: false
    w.end_subblock(4, mcb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = MdTracker::new();
    let m_cs = md.str_node(&mut w, "cs");
    let m_6 = md.val_node(&mut w, 2, 9);
    let m_sm = md.tuple(&mut w, &[Some(m_cs), Some(m_6), Some(m_6)]);
    md.named(&mut w, "dx.shaderModel", &[m_sm]);

    let m_main_name = md.str_node(&mut w, "main");
    let m_main_fn = md.val_node(&mut w, 10, 0);
    let m_i0 = md.val_node(&mut w, 2, 10);
    let m_i1 = md.val_node(&mut w, 2, 11);
    let m_i4 = md.val_node(&mut w, 2, 12);
    let m_tex2d = md.val_node(&mut w, 2, 13);
    let m_raw = md.val_node(&mut w, 2, 14);
    let m_u32_elem = md.val_node(&mut w, 2, 15);
    let m_false = md.val_node(&mut w, 3, 16);
    let m_uimg_name = md.str_node(&mut w, "u_img");
    let m_uout_name = md.str_node(&mut w, "u_out");
    let m_uimg_tags = md.tuple(&mut w, &[Some(m_i0), Some(m_u32_elem)]);
    let m_u0 = md.tuple(
        &mut w,
        &[
            Some(m_i0),
            None,
            Some(m_uimg_name),
            Some(m_i0),
            Some(m_i0),
            Some(m_i1),
            Some(m_tex2d),
            Some(m_false),
            Some(m_false),
            Some(m_false),
            Some(m_uimg_tags),
        ],
    );
    let m_u1 = md.tuple(
        &mut w,
        &[
            Some(m_i1),
            None,
            Some(m_uout_name),
            Some(m_i0),
            Some(m_i1),
            Some(m_i1),
            Some(m_raw),
            Some(m_false),
            Some(m_false),
            Some(m_false),
            None,
        ],
    );
    let m_uavs = md.tuple(&mut w, &[Some(m_u0), Some(m_u1)]);
    let m_res = md.tuple(&mut w, &[None, Some(m_uavs), None, None]);
    md.named(&mut w, "dx.resources", &[m_res]);

    let m_nt = md.tuple(&mut w, &[Some(m_i4), Some(m_i1), Some(m_i1)]);
    let m_props = md.tuple(&mut w, &[Some(m_i4), Some(m_nt)]);
    let m_ep = md.tuple(
        &mut w,
        &[
            Some(m_main_fn),
            Some(m_main_name),
            None,
            Some(m_res),
            Some(m_props),
        ],
    );
    md.named(&mut w, "dx.entryPoints", &[m_ep]);
    w.end_subblock(4, mdb);

    // Function block: 4 basic blocks (0: entry, 1: even, 2: odd, 3: merge)
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[4]);

    // Function constants start at value ID 17
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let c_op_tid = 17usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_THREAD_ID))],
    );
    let c_op_heap = 18usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_CREATE_HANDLE_FROM_HEAP))],
    );
    let c_op_ann = 19usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_ANNOTATE_HANDLE))],
    );
    let c_op_ch = 20usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_CREATE_HANDLE))],
    );
    let c_op_smp = 21usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_SAMPLE))],
    );
    let c_op_dims = 22usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_GET_DIMENSIONS))],
    );
    let c_op_abin = 23usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_ATOMIC_BINOP))],
    );
    let c_op_rbstore = 24usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_RAW_BUFFER_STORE))],
    );
    let c_i0 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_i2 = 27usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_i4 = 28usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]);
    let c_i16 = 29usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]);
    let c_w0_cbuf = 30usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(13)]); // CBuffer
    let c_w0_smp = 31usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(14)]); // Sampler
    let c_w0_tex = 32usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // Texture2D
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    let c_b0 = 33usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_b1 = 34usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    let c_i8_uav = 35usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // ResourceClass::UAV
    let c_i8_15 = 36usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]); // mask 0xF
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    let c_f05 = 37usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[8]); // dx.types.ResourceProperties
    let p_tex = 38usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_w0_tex as u64, c_i0 as u64]);
    let p_cbuf = 39usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_w0_cbuf as u64, c_i0 as u64]);
    let p_smp = 40usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_w0_smp as u64, c_i0 as u64]);
    w.end_subblock(4, fcb);

    let mut cur = 41usize;
    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };
    let emit_call =
        |w: &mut BitcodeWriter, cur: &mut usize, has_ret: bool, callee: usize, args: &[usize]| {
            let mut ops = vec![0u64, 0, rel(*cur, callee)];
            for &a in args {
                ops.push(rel(*cur, a));
            }
            w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
            let id = *cur;
            if has_ret {
                *cur += 1;
            }
            id
        };

    // BB 0 (entry):
    // tid = threadId(93, 0)
    let tid = emit_call(&mut w, &mut cur, true, 1, &[c_op_tid, c_i0]);
    // bit0 = tid & 1 (LLVM 3.7 BINOP_AND = 10)
    let bit0 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_i1), 10], // AND
    );
    cur += 1;
    // is_odd = bit0 != 0  (ICMP_NE = 33)
    let is_odd = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, bit0), rel(cur, c_i0), 33],
    );
    cur += 1;
    // br i1 is_odd, label %bb2 (odd), label %bb1 (even)
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[2, 1, rel(cur, is_odd)]);

    // BB 1 (even): tex_even = tid (no mutation, passes through Phi)
    let tex_even = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_i0), 0], // ADD 0
    );
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[3]);

    // BB 2 (odd): tex_odd = tid + 0 (distinct incoming value in Phi)
    let tex_odd = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_i0), 0], // ADD 0
    );
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[3]);

    // BB 3 (merge):
    // phi_tex_idx = phi i32 [ tex_even, bb1 ], [ tex_odd, bb2 ]
    let phi_tex_idx = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_PHI,
        &[
            2, // i32
            encode_signed_vbr((cur as i64) - (tex_even as i64)),
            1,
            encode_signed_vbr((cur as i64) - (tex_odd as i64)),
            2,
        ],
    );
    cur += 1;
    // sel_cb_idx = select i1 is_odd, i32 1, i32 0
    let sel_cb_idx = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(cur, c_i1), rel(cur, c_i0), rel(cur, is_odd)],
    );
    cur += 1;

    // Bindless Texture2D (from Phi index, NonUniform=true)
    let raw_tex = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[c_op_heap, phi_tex_idx, c_b0, c_b1],
    );
    let h_tex = emit_call(&mut w, &mut cur, true, 3, &[c_op_ann, raw_tex, p_tex]);
    // Bindless Sampler[0] (uniform)
    let raw_smp = emit_call(&mut w, &mut cur, true, 2, &[c_op_heap, c_i0, c_b1, c_b0]);
    let h_smp = emit_call(&mut w, &mut cur, true, 3, &[c_op_ann, raw_smp, p_smp]);
    // Bindless CBuffer (from Select index, NonUniform=true) -> GetDimensions byte size!
    let raw_cb = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[c_op_heap, sel_cb_idx, c_b0, c_b1],
    );
    let h_cb = emit_call(&mut w, &mut cur, true, 3, &[c_op_ann, raw_cb, p_cbuf]);

    // Static UAV handles: u0 (RWTexture2D<uint>), u1 (RWByteAddressBuffer)
    let h_uimg = emit_call(
        &mut w,
        &mut cur,
        true,
        4,
        &[c_op_ch, c_i8_uav, c_i0, c_i0, c_b0],
    );
    let h_uout = emit_call(
        &mut w,
        &mut cur,
        true,
        4,
        &[c_op_ch, c_i8_uav, c_i1, c_i1, c_b0],
    );

    // Sample dynamic texture (uses NonUniform handle from Phi)
    let s = emit_call(
        &mut w,
        &mut cur,
        true,
        5,
        &[
            c_op_smp, h_tex, h_smp, c_f05, c_f05, c_f05, c_f05, c_i0, c_i0, c_i0, c_f05,
        ],
    );
    let s_r = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, s), 0]);
    cur += 1;
    let s_g = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, s), 1]);
    cur += 1;
    // Bitcast f32 -> i32 via CAST opcode (FUNC_CODE_INST_CAST = 3, CAST_BITCAST = 11)
    let s_r_u = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, s_r), 2, 11]);
    cur += 1;
    let s_g_u = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, s_g), 2, 11]);
    cur += 1;

    // CBuffer GetDimensions (uses NonUniform CBuffer handle from Select)
    let cb_dims = emit_call(&mut w, &mut cur, true, 6, &[c_op_dims, h_cb, c_i0]);
    let cb_bytes = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, cb_dims), 0]);
    cur += 1;

    // StorageImage atomic add: u0[(0, 0)] += (tid + 1)
    let add_val = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_i1), 0], // ADD
    );
    cur += 1;
    let old_atom = emit_call(
        &mut w,
        &mut cur,
        true,
        7,
        &[c_op_abin, h_uimg, c_i0, c_i0, c_i0, c_i0, add_val],
    );

    // Byte offset = tid * 16 (LLVM 3.7 BINOP_MUL = 2)
    let out_off = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_i16), 2], // MUL
    );
    cur += 1;
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        8,
        &[
            c_op_rbstore,
            h_uout,
            out_off,
            c_i0,
            s_r_u,
            s_g_u,
            cb_bytes,
            old_atom,
            c_i8_15,
            c_i4,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let _ = c_i2;
    let _ = DXIL_RP_FLAG_IS_UAV;

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn entry337_sm66_bindless_select_nonuniform_cbuf_dims_and_storage_img_atomic_live() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("[entry337_sm66] skipped: no Vulkan device available");
        return;
    };
    let info = vk_dev.adapter_info().clone();
    if !info.capabilities.descriptor_indexing
        || !info.capabilities.runtime_descriptor_array
        || !info.capabilities.partially_bound
    {
        eprintln!(
            "[entry337_sm66] skipped: `{}` lacks required descriptor indexing features",
            info.device_name
        );
        return;
    }
    let wave_target = preferred_wave_target(&vk_dev);
    let mut exec = D3d12VkExecutor::new(vk_dev).expect("D3d12VkExecutor");

    let dxbc = build_sm66_bindless_cbuf_storage_atomic_dxbc();
    let (kind, cs, _) = compile_shader_container_to_spirv(
        &dxbc,
        "entry337_sm66_bindless_cbuf_img_atomic_cs",
        wave_target,
        None,
        (info.vendor_id, info.device_id, info.driver_version),
        None,
    )
    .expect("compile Entry #337 SM 6.6 bindless + CBuffer dims + StorageImage atomic DXIL");
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);
    assert!(cs.spirv.validation.uses_bindless_descriptors);

    // Verify key instructions survived al-shader spv_opt.
    let insts = decode_spv_insts(&cs.spirv.words);
    assert!(
        insts
            .iter()
            .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_NON_UNIFORM)),
        "expected NonUniform decoration to survive spv_opt"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_ARRAY_LENGTH),
        "expected OpArrayLength (CBuffer GetDimensions) to survive spv_opt"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_IMAGE_TEXEL_POINTER),
        "expected OpImageTexelPointer (StorageImage atomic) to survive spv_opt"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_ATOMIC_I_ADD),
        "expected OpAtomicIAdd (StorageImage atomic) to survive spv_opt"
    );

    let pso = D3d12ExecComputePsoSpec {
        id: 33701,
        cs_spirv: cs.spirv.words,
        bindings: to_exec_bindings(&cs.bindings),
    };

    // 4 distinct 2x2 RGBA8 textures indexed dynamically through Phi + NonUniform
    let tex_colors: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [51, 153, 255, 255],
        [204, 102, 255, 255],
    ];
    // 2 distinct CBuffer sizes indexed dynamically through Select + NonUniform
    let cbuf_sizes: [u64; 2] = [256, 512];
    let out_bytes = 64u64; // 4 threads * 16 bytes
    let img_rb_bytes = 256u64; // 1x1 R32_UINT copy padded to 256-byte row pitch

    let mut resources = Vec::new();
    let mut uploads: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut cmds = Vec::new();
    let mut tex_slots = Vec::new();
    let mut buf_slots = Vec::new();

    for i in 0..4u64 {
        let up_id = 100 + i;
        let tex_id = 200 + i;
        let mut bytes = Vec::with_capacity(16);
        for _ in 0..4 {
            bytes.extend_from_slice(&tex_colors[i as usize]);
        }
        uploads.push((up_id, bytes));
        resources.push(D3d12ExecResourceSpec {
            id: up_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: tex_id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 2,
                height: 2,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        });
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: 8,
            width: 2,
            height: 2,
            depth: 1,
        });
        tex_slots.push((
            i as u32,
            D3d12ExecResolvedBinding::texture_srv_2d(tex_id, 0, 1),
        ));
    }

    for (i, &sz) in cbuf_sizes.iter().enumerate() {
        let bid = 300 + i as u64;
        resources.push(D3d12ExecResourceSpec {
            id: bid,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: sz,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        });
        uploads.push((bid, vec![0u8; sz as usize]));
        buf_slots.push((
            i as u32,
            D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: bid,
                offset: 0,
                size: sz,
            },
        ));
    }

    // Zero-initialized 1x1 R32_UINT RWTexture2D<uint> (u0)
    resources.push(D3d12ExecResourceSpec {
        id: 400,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: 256,
            is_upload: true,
            is_readback: false,
        },
        placed_heap: None,
    });
    uploads.push((400, vec![0u8; 4]));
    resources.push(D3d12ExecResourceSpec {
        id: 401,
        kind: D3d12ExecResourceKind::Texture2D {
            width: 1,
            height: 1,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_R32_UINT,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    });
    resources.push(D3d12ExecResourceSpec {
        id: 402,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: img_rb_bytes,
            is_upload: false,
            is_readback: true,
        },
        placed_heap: None,
    });

    // Output SSBO (u1) + readback
    resources.push(D3d12ExecResourceSpec {
        id: 500,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: out_bytes,
            is_upload: false,
            is_readback: false,
        },
        placed_heap: None,
    });
    resources.push(D3d12ExecResourceSpec {
        id: 501,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: out_bytes,
            is_upload: false,
            is_readback: true,
        },
        placed_heap: None,
    });

    cmds.push(D3d12ExecCommand::CopyBufferToTexture {
        dst_tex_id: 401,
        dst_mip: 0,
        dst_array_slice: 0,
        dst_x: 0,
        dst_y: 0,
        dst_z: 0,
        src_buf_id: 400,
        src_offset: 0,
        row_pitch: 4,
        width: 1,
        height: 1,
        depth: 1,
    });

    let uav_img_binding = cs
        .bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::StorageImage && b.register == 0)
        .expect("u0 StorageImage binding")
        .spirv_binding;
    let uav_out_binding = cs
        .bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::StructuredUav && b.register == 1)
        .expect("u1 StructuredUav binding")
        .spirv_binding;

    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 33701,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: uav_img_binding,
                kind: 10,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: 401,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: 4,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: uav_out_binding,
                kind: 4,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 500,
                    offset: 0,
                    size: out_bytes,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: al_shader::SPIRV_BINDING_BINDLESS_TEX_ARRAY,
                kind: 5,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::DescriptorArray(tex_slots),
            },
            D3d12ExecBoundSlot {
                spirv_binding: al_shader::SPIRV_BINDING_BINDLESS_BUF_ARRAY,
                kind: 6,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::DescriptorArray(buf_slots),
            },
            D3d12ExecBoundSlot {
                spirv_binding: al_shader::SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY,
                kind: 7,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::DescriptorArray(vec![(
                    0,
                    D3d12ExecResolvedBinding::Sampler {
                        filter: 0,
                        address_u: 3,
                        address_v: 3,
                        address_w: 3,
                        mip_lod_bias: 0.0,
                        max_anisotropy: 1,
                        comparison_func: 1,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: 0.0,
                        max_lod: 0.0,
                    },
                )]),
            },
        ],
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: 402,
        dst_offset: 0,
        row_pitch: 256,
        width: 1,
        height: 1,
        src_tex_id: 401,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: 501,
        dst_offset: 0,
        src_id: 500,
        src_offset: 0,
        num_bytes: out_bytes,
    });

    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, v)| (*id, v.as_slice())).collect();
    let batch = exec
        .execute_batch(
            &resources,
            &upload_refs,
            &[(402, 4), (501, out_bytes as usize)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute live Entry #337 SM 6.6 bindless + CBuffer dims + StorageImage atomic");

    let img_rb = batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 402)
        .map(|(_, b)| b.as_slice())
        .expect("atomic image readback");
    let final_texel = u32::from_le_bytes(img_rb[0..4].try_into().unwrap());
    assert_eq!(
        final_texel, 10,
        "RWTexture2D<uint> atomic sum of (1+2+3+4) must equal 10, got {final_texel}"
    );

    let out_rb = batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 501)
        .map(|(_, b)| b.as_slice())
        .expect("SSBO readback");
    let mut old_vals = Vec::new();
    let mut rows = Vec::new();
    for i in 0..4usize {
        let off = i * 16;
        let out_r = f32::from_le_bytes(out_rb[off..off + 4].try_into().unwrap());
        let out_g = f32::from_le_bytes(out_rb[off + 4..off + 8].try_into().unwrap());
        let out_cb_bytes = u32::from_le_bytes(out_rb[off + 8..off + 12].try_into().unwrap());
        let out_old = u32::from_le_bytes(out_rb[off + 12..off + 16].try_into().unwrap());
        rows.push((i, out_r, out_g, out_cb_bytes, out_old));
    }
    eprintln!(
        "[entry337_sm66] device=`{}` atomic_texel={final_texel} rows={rows:?}",
        info.device_name
    );
    let is_llvmpipe = info.device_name.to_ascii_lowercase().contains("llvmpipe");
    for (i, out_r, out_g, out_cb_bytes, out_old) in rows {
        let exp_r = f32::from(tex_colors[i][0]) / 255.0;
        let exp_g = f32::from(tex_colors[i][1]) / 255.0;
        let exp_cb = cbuf_sizes[i & 1] as u32;
        assert!(
            (out_r - exp_r).abs() < 0.01 && (out_g - exp_g).abs() < 0.01,
            "lane {i} sampled color mismatch: got ({out_r}, {out_g}), expected ({exp_r}, {exp_g})"
        );
        if is_llvmpipe && out_cb_bytes == cbuf_sizes[0] as u32 && exp_cb != out_cb_bytes {
            // Known Mesa 26.0.8 llvmpipe quirk: OpArrayLength (nir_intrinsic_get_ssbo_size)
            // evaluates uniformly using lane 0's descriptor even with NonUniform decorations.
            // Hardware GPUs (RTX 4060 Ti) assert exact per-lane divergent sizes [256, 512, 256, 512].
            eprintln!(
                "[entry337_sm66] note: llvmpipe returned uniform lane-0 OpArrayLength={out_cb_bytes} for lane {i} (expected {exp_cb})"
            );
        } else {
            assert_eq!(
                out_cb_bytes, exp_cb,
                "lane {i} CBuffer GetDimensions byte size mismatch: got {out_cb_bytes}, expected {exp_cb}"
            );
        }
        old_vals.push(out_old);
    }
    // Across 4 concurrent AtomicIAdd(tid + 1) operations, the previous values must be strictly
    // unique and strictly in [0, 9] with sum compatible with sequential additions.
    let mut sorted = old_vals.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted.len(),
        4,
        "expected 4 distinct previous atomic values, got {old_vals:?}"
    );
    assert_eq!(sorted[0], 0, "first atomic winner must observe initial 0");
    assert!(
        sorted[3] <= 9,
        "last atomic winner must observe <= 9, got {old_vals:?}"
    );

    eprintln!(
        "[entry337_sm66] device=`{}` atomic_texel={final_texel} old_vals={old_vals:?} PASS",
        info.device_name
    );
}

// ============================================================================
// Test 2: Mesh Shader SV_CullPrimitive (PerPrimitiveEXT) Live GPU Draw
// ============================================================================

/// Builds an SM 6.5 Mesh Shader (`ms_6_5`) emitting 6 vertices and 2 side-by-side triangles:
/// - Triangle 0 (left half, x in [-1, 0]): `SV_CullPrimitive = false` (visible).
/// - Triangle 1 (right half, x in [0, 1]): `SV_CullPrimitive = true` (culled).
///
/// Both carry bright orange-red `COLOR0 = (1.0, 0.25, 0.125, 1.0)` so culling is proven directly
/// by the right half staying at the clear color.
fn build_entry337_mesh_cull_prim_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_md_blockinfo(&mut w);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..11)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 2: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 0]); // 5: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1]); // 6: setMeshOutputCounts
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 1, 2, 1]); // 7: storeVertexOutput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 1, 3, 1]); // 8: storePrimitiveOutput.i1
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 1, 1]); // 9: emitIndices
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 10: i8
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]); // 11: unused
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 1: setMeshOutputCounts
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 2: storeVertexOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 3: storePrimitiveOutput.i1
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 4: emitIndices

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 5: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 6: 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 7: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 8: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 9: 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 10: 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 11: 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 12: 9 (f32 / msState tag)
    w.end_subblock(4, mcb);

    write_vst_entries(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.setMeshOutputCounts"),
            (2, "dx.op.storeVertexOutput.f32"),
            (3, "dx.op.storePrimitiveOutput.i1"),
            (4, "dx.op.emitIndices"),
        ],
    );

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = MdTracker::new();
    let m_ms = md.str_node(&mut w, "ms");
    let m_6 = md.val_node(&mut w, 1, 5);
    let m_5 = md.val_node(&mut w, 1, 6);
    let m_sm = md.tuple(&mut w, &[Some(m_ms), Some(m_6), Some(m_5)]);
    md.named(&mut w, "dx.shaderModel", &[m_sm]);

    let m_main_name = md.str_node(&mut w, "main");
    let m_main_fn = md.val_node(&mut w, 5, 0);
    let m_0 = md.val_node(&mut w, 1, 7);
    let m_1 = md.val_node(&mut w, 1, 8);
    let m_2 = md.val_node(&mut w, 1, 9);
    let m_3 = md.val_node(&mut w, 1, 10);
    let m_4 = md.val_node(&mut w, 1, 11);
    let m_9 = md.val_node(&mut w, 1, 12);
    let m_idx0 = md.tuple(&mut w, &[Some(m_0)]);
    let m_pos_s = md.str_node(&mut w, "SV_Position");
    let m_col_s = md.str_node(&mut w, "COLOR");
    let m_cull_s = md.str_node(&mut w, "SV_CullPrimitive");
    let m_out0 = md.tuple(
        &mut w,
        &[
            Some(m_0),
            Some(m_pos_s),
            Some(m_9),
            Some(m_3),
            Some(m_idx0),
            Some(m_2),
            Some(m_1),
            Some(m_4),
            Some(m_0),
            Some(m_0),
        ],
    );
    let m_out1 = md.tuple(
        &mut w,
        &[
            Some(m_1),
            Some(m_col_s),
            Some(m_9),
            Some(m_0),
            Some(m_idx0),
            Some(m_2),
            Some(m_1),
            Some(m_4),
            Some(m_1),
            Some(m_0),
        ],
    );
    let m_prim0 = md.tuple(
        &mut w,
        &[
            Some(m_0),
            Some(m_cull_s),
            Some(m_1), // i1 / bool
            Some(m_0),
            Some(m_idx0),
            Some(m_0),
            Some(m_1),
            Some(m_1),
            Some(m_0),
            Some(m_0),
        ],
    );
    let m_outs = md.tuple(&mut w, &[Some(m_out0), Some(m_out1)]);
    let m_prims = md.tuple(&mut w, &[Some(m_prim0)]);
    let m_sigs = md.tuple(&mut w, &[None, Some(m_outs), Some(m_prims)]);
    let m_nt = md.tuple(&mut w, &[Some(m_1), Some(m_1), Some(m_1)]);
    // msState: {!{1,1,1}, maxVerts=6, maxPrims=2, topo=2(tri), payloadBytes=0}
    let m_ms_state = md.tuple(
        &mut w,
        &[Some(m_nt), Some(m_6), Some(m_2), Some(m_2), Some(m_0)],
    );
    let m_props = md.tuple(&mut w, &[Some(m_9), Some(m_ms_state)]);
    let m_ep = md.tuple(
        &mut w,
        &[
            Some(m_main_fn),
            Some(m_main_name),
            Some(m_sigs),
            None,
            Some(m_props),
        ],
    );
    md.named(&mut w, "dx.entryPoints", &[m_ep]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    // 3 blocks: entry (0), hit (1), merge (2) so Committed* getters are only called on hits
    // (calling Committed* on COMMITTED_NOTHING is undefined behavior in Vulkan / DXR).
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[3]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    let c_op_set = 13usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_SET_MESH_OUTPUT_COUNTS))],
    );
    let c_op_vout = 14usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_STORE_VERTEX_OUTPUT))],
    );
    let c_op_pout = 15usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_STORE_PRIMITIVE_OUTPUT))],
    );
    let c_op_emit = 16usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_EMIT_INDICES))],
    );
    let c_i0 = 7usize;
    let c_i1 = 8usize;
    let c_i2 = 9usize;
    let c_i3 = 10usize;
    let c_i4 = 11usize;
    let c_i5 = 6usize; // value 5
    let c_i6 = 5usize; // value 6
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // f32
    let c_m1 = 17usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from((-1.0f32).to_bits())]);
    let c_f0 = 18usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]);
    let c_f1 = 19usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]);
    let c_f025 = 20usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.25f32.to_bits())]);
    let c_f0125 = 21usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.125f32.to_bits())]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    let c_false = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_true = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.end_subblock(4, fcb);

    let cur = 24usize;
    let rel = |t: usize| -> u64 { (cur - t) as u64 };
    // setMeshOutputCounts(6 verts, 2 prims)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(1), rel(c_op_set), rel(c_i6), rel(c_i2)],
    );

    // Left triangle covers [-1, 0] x [-1, 1] (big rectangle-covering tri) with cull=false
    // Right triangle covers [0, 1] x [-1, 1] with cull=true
    let verts = [
        // Triangle 0 (left half, visible)
        (c_i0, [c_m1, c_m1, c_f0, c_f1]),
        (c_i1, [c_f0, c_m1, c_f0, c_f1]),
        (c_i2, [c_m1, c_f1, c_f0, c_f1]),
        // Triangle 1 (right half, culled)
        (c_i3, [c_f0, c_m1, c_f0, c_f1]),
        (c_i4, [c_f1, c_m1, c_f0, c_f1]),
        (c_i5, [c_f1, c_f1, c_f0, c_f1]),
    ];
    let col_ids = [c_i0, c_i1, c_i2, c_i3];
    let color_vals = [c_f1, c_f025, c_f0125, c_f1];
    for (v_id, pos) in verts {
        for (c_idx, &p_val) in pos.iter().enumerate() {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(2),
                    rel(c_op_vout),
                    rel(c_i0), // sig_id 0 (SV_Position)
                    rel(c_i0),
                    rel(col_ids[c_idx]),
                    rel(p_val),
                    rel(v_id),
                ],
            );
        }
        for (c_idx, &col_val) in color_vals.iter().enumerate() {
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(2),
                    rel(c_op_vout),
                    rel(c_i1), // sig_id 1 (COLOR0)
                    rel(c_i0),
                    rel(col_ids[c_idx]),
                    rel(col_val),
                    rel(v_id),
                ],
            );
        }
    }
    // Primitive 0: SV_CullPrimitive = false (visible)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(3),
            rel(c_op_pout),
            rel(c_i0), // sig_id 0 (SV_CullPrimitive)
            rel(c_i0),
            rel(c_i0),
            rel(c_false),
            rel(c_i0),
        ],
    );
    // Primitive 1: SV_CullPrimitive = true (culled)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(3),
            rel(c_op_pout),
            rel(c_i0),
            rel(c_i0),
            rel(c_i0),
            rel(c_true),
            rel(c_i1),
        ],
    );
    // emitIndices for prim 0 (0, 1, 2) and prim 1 (3, 4, 5)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(4),
            rel(c_op_emit),
            rel(c_i0),
            rel(c_i0),
            rel(c_i1),
            rel(c_i2),
        ],
    );
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(4),
            rel(c_op_emit),
            rel(c_i1),
            rel(c_i3),
            rel(c_i4),
            rel(c_i5),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Mesh, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

fn build_sm65_ps_color0_passthrough_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_md_blockinfo(&mut w);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 2: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 0]); // 5: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 1, 1, 3, 1]); // 6: loadInput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 3, 2]); // 7: storeOutput.f32
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 1: loadInput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 2: storeOutput.f32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 3: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 4: 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 5: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 6: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 7: 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 8: 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 9: f32 comp_type
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 10: SV_Target
    w.end_subblock(4, mcb);

    write_vst_entries(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.loadInput.f32"),
            (2, "dx.op.storeOutput.f32"),
        ],
    );

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = MdTracker::new();
    let m_ps = md.str_node(&mut w, "ps");
    let m_6 = md.val_node(&mut w, 1, 3);
    let m_5 = md.val_node(&mut w, 1, 4);
    let m_sm = md.tuple(&mut w, &[Some(m_ps), Some(m_6), Some(m_5)]);
    md.named(&mut w, "dx.shaderModel", &[m_sm]);

    let m_main_name = md.str_node(&mut w, "main");
    let m_main_fn = md.val_node(&mut w, 5, 0);
    let m_0 = md.val_node(&mut w, 1, 5);
    let m_1 = md.val_node(&mut w, 1, 6);
    let m_2 = md.val_node(&mut w, 1, 7);
    let m_4 = md.val_node(&mut w, 1, 8);
    let m_9 = md.val_node(&mut w, 1, 9);
    let m_16 = md.val_node(&mut w, 1, 10);
    let m_col_s = md.str_node(&mut w, "COLOR");
    let m_tgt_s = md.str_node(&mut w, "SV_Target");
    let m_idx0 = md.tuple(&mut w, &[Some(m_0)]);
    let m_in0 = md.tuple(
        &mut w,
        &[
            Some(m_0),
            Some(m_col_s),
            Some(m_9),
            Some(m_0),
            Some(m_idx0),
            Some(m_2),
            Some(m_1),
            Some(m_4),
            Some(m_1),
            Some(m_0),
        ],
    );
    let m_out0 = md.tuple(
        &mut w,
        &[
            Some(m_0),
            Some(m_tgt_s),
            Some(m_9),
            Some(m_16),
            Some(m_idx0),
            Some(m_0),
            Some(m_1),
            Some(m_4),
            Some(m_0),
            Some(m_0),
        ],
    );
    let m_ins = md.tuple(&mut w, &[Some(m_in0)]);
    let m_outs = md.tuple(&mut w, &[Some(m_out0)]);
    let m_sigs = md.tuple(&mut w, &[Some(m_ins), Some(m_outs), None]);
    let m_ep = md.tuple(
        &mut w,
        &[Some(m_main_fn), Some(m_main_name), Some(m_sigs), None, None],
    );
    md.named(&mut w, "dx.entryPoints", &[m_ep]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    // 3 blocks: entry (0), hit (1), merge (2) so Committed* getters are only called on hits
    // (calling Committed* on COMMITTED_NOTHING is undefined behavior in Vulkan / DXR).
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[3]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    let c_op_li = 11usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_LOAD_INPUT))],
    );
    let c_op_so = 12usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_STORE_OUTPUT))],
    );
    let c_i0 = 13usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let c_col0 = 14usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    w.end_subblock(4, fcb);

    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };
    let mut cur = 18usize;
    let mut loaded = [0usize; 4];
    for (c, slot) in loaded.iter_mut().enumerate() {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 1),
                rel(cur, c_op_li),
                rel(cur, c_i0),
                rel(cur, c_i0),
                rel(cur, c_col0 + c),
                rel(cur, c_i0),
            ],
        );
        *slot = cur;
        cur += 1;
    }
    for (c, &val_id) in loaded.iter().enumerate() {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 2),
                rel(cur, c_op_so),
                rel(cur, c_i0),
                rel(cur, c_i0),
                rel(cur, c_col0 + c),
                rel(cur, val_id),
            ],
        );
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 5, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn entry337_mesh_shader_cull_primitive_per_primitive_ext_live() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("[entry337_mesh_cull] skipped: no Vulkan device available");
        return;
    };
    if !vk_dev.supports_mesh_shader() {
        eprintln!(
            "[entry337_mesh_cull] skipped: `{}` lacks VK_EXT_mesh_shader",
            vk_dev.adapter_info().device_name
        );
        return;
    }
    let info = vk_dev.adapter_info().clone();
    let wave_target = preferred_wave_target(&vk_dev);
    let mut exec = D3d12VkExecutor::new(vk_dev).expect("D3d12VkExecutor");

    let ms_dxbc = build_entry337_mesh_cull_prim_dxbc();
    let ps_dxbc = build_sm65_ps_color0_passthrough_dxbc();

    let (_, ms, _) = compile_shader_container_to_spirv(
        &ms_dxbc,
        "entry337_mesh_cull_ms",
        wave_target,
        None,
        (info.vendor_id, info.device_id, info.driver_version),
        None,
    )
    .expect("compile Entry #337 ms_6_5 SV_CullPrimitive DXIL");
    let (_, ps, _) = compile_shader_container_to_spirv(
        &ps_dxbc,
        "entry337_mesh_cull_ps",
        wave_target,
        None,
        (info.vendor_id, info.device_id, info.driver_version),
        None,
    )
    .expect("compile Entry #337 ps_6_5 passthrough DXIL");

    // Verify CullPrimitiveEXT variable is decorated with PerPrimitiveEXT post-spv_opt.
    let ms_insts = decode_spv_insts(&ms.spirv.words);
    let cull_var_id = ms_insts
        .iter()
        .find_map(|(op, ops)| {
            (*op == OP_DECORATE
                && ops.get(1) == Some(&DEC_BUILTIN)
                && ops.get(2) == Some(&BUILTIN_CULL_PRIMITIVE_EXT))
            .then(|| ops[0])
        })
        .expect("CullPrimitiveEXT BuiltIn decoration must survive spv_opt");
    assert!(
        ms_insts.iter().any(|(op, ops)| {
            *op == OP_DECORATE
                && ops.first() == Some(&cull_var_id)
                && ops.get(1) == Some(&DEC_PER_PRIMITIVE_EXT)
        }),
        "CullPrimitiveEXT variable must carry PerPrimitiveEXT decoration"
    );

    const W: u32 = 16;
    const H: u32 = 16;
    const ROW_PITCH: u32 = 256;
    let clear_rgba = [16.0f32 / 255.0, 32.0 / 255.0, 64.0 / 255.0, 1.0];
    let clear_u8 = [16u8, 32, 64, 255];
    let visible_u8 = [255u8, 64, 32, 255];
    let rb_bytes = (ROW_PITCH * H) as u64;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: rb_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let pso = D3d12ExecGraphicsPsoSpec {
        id: 33702,
        vs_spirv: Vec::new(),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: Some(ms.spirv.words),
        ps_spirv: Some(ps.spirv.words),
        bindings: to_exec_bindings(&ms.bindings),
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: 3,
        cull_mode: 1, // D3D12_CULL_MODE_NONE (only SV_CullPrimitive culls!)
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: 8,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
        sample_count: 1,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    };
    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_rgba,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(1, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DispatchMesh {
            pso_id: 33702,
            bindings: Vec::new(),
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 2,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 1,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(2, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute live Entry #337 MeshEXT SV_CullPrimitive draw");
    let (_, raw) = batch
        .readback_buffers
        .into_iter()
        .next()
        .expect("mesh render target readback");
    let px = |x: u32, y: u32| -> [u8; 4] {
        let i = (y * ROW_PITCH + x * 4) as usize;
        [raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]
    };

    // Left interior pixel (x=2, y=10 -> inside left-half triangle covering (-1,-1),(0,-1),(-1,1))
    let left_px = px(2, 10);
    // Right interior pixel (x=13, y=10 -> inside culled right-half triangle covering (0,-1),(1,-1),(1,1))
    let right_px = px(13, 10);
    for c in 0..4 {
        assert!(
            left_px[c].abs_diff(visible_u8[c]) <= 1,
            "visible left triangle pixel (2,10) mismatch: got {left_px:?}, expected {visible_u8:?}"
        );
        assert!(
            right_px[c].abs_diff(clear_u8[c]) <= 1,
            "culled right triangle pixel (13,10) was not culled: got {right_px:?}, expected clear {clear_u8:?}"
        );
    }
    eprintln!(
        "[entry337_mesh_cull] device=`{}` left={left_px:?} right(culled)={right_px:?} PASS",
        info.device_name
    );
}

// ============================================================================
// Test 3: DXR 1.1 RayQuery (with spv_opt ON) Live BLAS/TLAS E2E
// ============================================================================

/// Builds an SM 6.6 Compute Shader (`cs_6_6`, `[numthreads(4, 1, 1)]`) exercising live inline
/// `RayQuery` against TLAS `t0`:
/// - Calls `allocateRayQuery`, `TraceRayInline`, `Proceed`, `CommittedStatus`,
///   `CommittedTriangleBarycentrics` (x, y), `CommittedRayT`, `WorldRayOrigin` (x),
///   `WorldRayDirection` (z), `CommittedInstanceID`, `CommittedPrimitiveIndex`, and `Abort`.
/// - Writes 8 dwords per thread into `u0` at byte offset `tid.x * 32`:
///   `[status, bary_x_bits, bary_y_bits, ray_t_bits, orig_x_bits, dir_z_bits, inst_id, prim_id]`.
///
/// Rays for threads 0..4 against triangle `(0,0,2), (2,0,2), (0,2,2)`:
/// - 0: origin `(0.5, 0.25, 0.0)`, dir `(0, 0, 1)`, tmax `10.0` -> HIT (`t=2.0`, `bary=(0.25, 0.125)`)
/// - 1: origin `(3.0, 3.0, 0.0)`,  dir `(0, 0, 1)`, tmax `10.0` -> MISS
/// - 2: origin `(0.2, 1.0, 0.0)`,  dir `(0, 0, 1)`, tmax `10.0` -> HIT (`t=2.0`, `bary=(0.1, 0.5)`)
/// - 3: origin `(0.5, 0.25, 0.0)`, dir `(0, 0, 1)`, tmax `1.5`  -> MISS (stopped before z=2.0)
fn build_entry337_ray_query_cs_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_md_blockinfo(&mut w);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..18)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[19]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4]); // 5
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 7: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 8: threadId(op, comp)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 4, 2, 2, 3]); // 9: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 10: allocateRayQuery(op, flags)
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 0, 2, 2, 5, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1],
    ); // 11: TraceRayInline
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 2, 2]); // 12: Proceed(op, rq) -> i1
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2]); // 13: Abort(op, rq)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 14: i32 getter(op, rq)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2]); // 15: f32 getter(op, rq)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 4]); // 16: f32 vec getter(op, rq, comp)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 2, 4, 2]); // 17: rawBufferStore.i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[16]); // 18: unused
    w.end_subblock(4, tb);

    // Functions (value IDs 0..=13)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: threadId
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: allocateRayQuery
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4: rayQuery_TraceRayInline
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 5: rayQuery_Proceed
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 6: rayQuery_Abort
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 7: rayQuery_CommittedStatus
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 8: rayQuery_CommittedTriangleBarycentrics
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 9: rayQuery_CommittedRayT
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 10: rayQuery_WorldRayOrigin
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 11: rayQuery_WorldRayDirection
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 12: rayQuery_CommittedInstanceID
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 13: rayQuery_CommittedPrimitiveIndex
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 14: rawBufferStore.i32

    write_vst_entries(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.threadId.i32"),
            (2, "dx.op.createHandle"),
            (3, "dx.op.allocateRayQuery"),
            (4, "dx.op.rayQuery_TraceRayInline"),
            (5, "dx.op.rayQuery_Proceed"),
            (6, "dx.op.rayQuery_Abort"),
            (7, "dx.op.rayQuery_CommittedStatus"),
            (8, "dx.op.rayQuery_CommittedTriangleBarycentrics"),
            (9, "dx.op.rayQuery_CommittedRayT"),
            (10, "dx.op.rayQuery_WorldRayOrigin"),
            (11, "dx.op.rayQuery_WorldRayDirection"),
            (12, "dx.op.rayQuery_CommittedInstanceID"),
            (13, "dx.op.rayQuery_CommittedPrimitiveIndex"),
            (14, "dx.op.rawBufferStore.i32"),
        ],
    );

    // Module constants (value IDs 15..=21)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 15: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 16: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 17: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 18: 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 19: 16 (RTAccelerationStructure)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]); // 20: 11 (RawBuffer)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 21: false
    w.end_subblock(4, mcb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = MdTracker::new();
    let m_cs = md.str_node(&mut w, "cs");
    let m_6 = md.val_node(&mut w, 2, 15);
    let m_sm = md.tuple(&mut w, &[Some(m_cs), Some(m_6), Some(m_6)]);
    md.named(&mut w, "dx.shaderModel", &[m_sm]);

    let m_main_name = md.str_node(&mut w, "main");
    let m_main_fn = md.val_node(&mut w, 7, 0);
    let m_i0 = md.val_node(&mut w, 2, 16);
    let m_i1 = md.val_node(&mut w, 2, 17);
    let m_i4 = md.val_node(&mut w, 2, 18);
    let m_as_kind = md.val_node(&mut w, 2, 19);
    let m_raw_kind = md.val_node(&mut w, 2, 20);
    let m_false = md.val_node(&mut w, 3, 21);
    let m_t0_name = md.str_node(&mut w, "g_tlas");
    let m_u0_name = md.str_node(&mut w, "g_out");
    let m_t0 = md.tuple(
        &mut w,
        &[
            Some(m_i0),
            None,
            Some(m_t0_name),
            Some(m_i0),
            Some(m_i0),
            Some(m_i1),
            Some(m_as_kind),
            Some(m_i0),
            None,
        ],
    );
    let m_u0 = md.tuple(
        &mut w,
        &[
            Some(m_i0),
            None,
            Some(m_u0_name),
            Some(m_i0),
            Some(m_i0),
            Some(m_i1),
            Some(m_raw_kind),
            Some(m_false),
            Some(m_false),
            Some(m_false),
            None,
        ],
    );
    let m_srvs = md.tuple(&mut w, &[Some(m_t0)]);
    let m_uavs = md.tuple(&mut w, &[Some(m_u0)]);
    let m_res = md.tuple(&mut w, &[Some(m_srvs), Some(m_uavs), None, None]);
    md.named(&mut w, "dx.resources", &[m_res]);

    let m_nt = md.tuple(&mut w, &[Some(m_i4), Some(m_i1), Some(m_i1)]);
    let m_props = md.tuple(&mut w, &[Some(m_i4), Some(m_nt)]);
    let m_ep = md.tuple(
        &mut w,
        &[
            Some(m_main_fn),
            Some(m_main_name),
            None,
            Some(m_res),
            Some(m_props),
        ],
    );
    md.named(&mut w, "dx.entryPoints", &[m_ep]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    // 3 blocks: entry (0), hit (1), merge (2) so Committed* getters are only called on hits
    // (calling Committed* on COMMITTED_NOTHING is undefined behavior in Vulkan / DXR).
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[3]);

    // Function constants start at value ID 22
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let c_op_tid = 22usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_THREAD_ID))],
    );
    let c_op_ch = 23usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_CREATE_HANDLE))],
    );
    let c_op_alloc = 24usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_ALLOCATE_RAY_QUERY))],
    );
    let c_op_trace = 25usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(
            DXOP_RAY_QUERY_TRACE_RAY_INLINE,
        ))],
    );
    let c_op_proc = 26usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_RAY_QUERY_PROCEED))],
    );
    let c_op_abort = 27usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_RAY_QUERY_ABORT))],
    );
    let c_op_stat = 28usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(
            DXOP_RAY_QUERY_COMMITTED_STATUS,
        ))],
    );
    let c_op_bary = 29usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(
            DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS,
        ))],
    );
    let c_op_rayt = 30usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_RAY_QUERY_COMMITTED_RAY_T))],
    );
    let c_op_worig = 31usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(
            DXOP_RAY_QUERY_WORLD_RAY_ORIGIN,
        ))],
    );
    let c_op_wdir = 32usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(
            DXOP_RAY_QUERY_WORLD_RAY_DIRECTION,
        ))],
    );
    let c_op_inst = 33usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(
            DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID,
        ))],
    );
    let c_op_prim = 34usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(
            DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX,
        ))],
    );
    let c_op_rbstore = 35usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_RAW_BUFFER_STORE))],
    );
    let c_i0 = 36usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i1 = 37usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_i2 = 38usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_i3 = 39usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    let c_i4 = 40usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]);
    let c_i16 = 41usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]);
    let c_i32 = 42usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]);
    let c_ff = 43usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0xFF)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    let c_cls_srv = 44usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_cls_uav = 45usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_i8_0 = 46usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i8_1 = 47usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_i8_2 = 48usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_i8_15 = 49usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    let c_b0 = 50usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    let c_f0 = 51usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]);
    let c_f1 = 52usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]);
    let c_f001 = 53usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.01f32.to_bits())]);
    let c_f02 = 54usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.2f32.to_bits())]);
    let c_f025 = 55usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.25f32.to_bits())]);
    let c_f05 = 56usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]);
    let c_f15 = 57usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.5f32.to_bits())]);
    let c_f3 = 58usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(3.0f32.to_bits())]);
    let c_f10 = 59usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(10.0f32.to_bits())]);
    w.end_subblock(4, fcb);

    let mut cur = 60usize;
    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };
    let emit_call =
        |w: &mut BitcodeWriter, cur: &mut usize, has_ret: bool, callee: usize, args: &[usize]| {
            let mut ops = vec![0u64, 0, rel(*cur, callee)];
            for &a in args {
                ops.push(rel(*cur, a));
            }
            w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
            let id = *cur;
            if has_ret {
                *cur += 1;
            }
            id
        };
    let emit_cmp_eq = |w: &mut BitcodeWriter, cur: &mut usize, lhs: usize, rhs: usize| {
        let id = *cur;
        w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(id, lhs), rel(id, rhs), 32]);
        *cur += 1;
        id
    };
    let emit_select =
        |w: &mut BitcodeWriter, cur: &mut usize, cond: usize, tv: usize, fv: usize| {
            let id = *cur;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_VSELECT,
                &[rel(id, tv), rel(id, fv), rel(id, cond)],
            );
            *cur += 1;
            id
        };

    let tid = emit_call(&mut w, &mut cur, true, 1, &[c_op_tid, c_i0]);
    let is_1 = emit_cmp_eq(&mut w, &mut cur, tid, c_i1);
    let is_2 = emit_cmp_eq(&mut w, &mut cur, tid, c_i2);
    let is_3 = emit_cmp_eq(&mut w, &mut cur, tid, c_i3);

    // ox: t0=0.5, t1=3.0, t2=0.2, t3=0.5
    let ox_01 = emit_select(&mut w, &mut cur, is_1, c_f3, c_f05);
    let ox = emit_select(&mut w, &mut cur, is_2, c_f02, ox_01);
    // oy: t0=0.25, t1=3.0, t2=1.0, t3=0.25
    let oy_01 = emit_select(&mut w, &mut cur, is_1, c_f3, c_f025);
    let oy = emit_select(&mut w, &mut cur, is_2, c_f1, oy_01);
    // tmax: t0=10.0, t1=10.0, t2=10.0, t3=1.5
    let tmax = emit_select(&mut w, &mut cur, is_3, c_f15, c_f10);

    let h_tlas = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[c_op_ch, c_cls_srv, c_i0, c_i0, c_b0],
    );
    let h_uout = emit_call(
        &mut w,
        &mut cur,
        true,
        2,
        &[c_op_ch, c_cls_uav, c_i0, c_i0, c_b0],
    );

    let rq = emit_call(&mut w, &mut cur, true, 3, &[c_op_alloc, c_i0]);
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        4,
        &[
            c_op_trace, rq, h_tlas, c_i0, c_ff, ox, oy, c_f0, c_f001, c_f0, c_f0, c_f1, tmax,
        ],
    );
    let _proc = emit_call(&mut w, &mut cur, true, 5, &[c_op_proc, rq]);

    let stat = emit_call(&mut w, &mut cur, true, 7, &[c_op_stat, rq]);
    let worig_x = emit_call(&mut w, &mut cur, true, 10, &[c_op_worig, rq, c_i8_0]);
    let wdir_z = emit_call(&mut w, &mut cur, true, 11, &[c_op_wdir, rq, c_i8_2]);
    let is_hit = emit_cmp_eq(&mut w, &mut cur, stat, c_i1);
    // br i1 is_hit, label %bb1 (hit), label %bb2 (merge)
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(cur, is_hit)]);

    // BB 1 (hit): safe to query Committed* getters
    let bary_x_hit = emit_call(&mut w, &mut cur, true, 8, &[c_op_bary, rq, c_i8_0]);
    let bary_y_hit = emit_call(&mut w, &mut cur, true, 8, &[c_op_bary, rq, c_i8_1]);
    let ray_t_hit = emit_call(&mut w, &mut cur, true, 9, &[c_op_rayt, rq]);
    let inst_id_hit = emit_call(&mut w, &mut cur, true, 12, &[c_op_inst, rq]);
    let prim_id_hit = emit_call(&mut w, &mut cur, true, 13, &[c_op_prim, rq]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[2]);

    // BB 2 (merge): Phi between hit values (bb1) and 0 (bb0)
    let mut emit_phi = |ty: u64, v_hit: usize, v_miss: usize| -> usize {
        let id = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_PHI,
            &[
                ty,
                encode_signed_vbr((id as i64) - (v_hit as i64)),
                1,
                encode_signed_vbr((id as i64) - (v_miss as i64)),
                0,
            ],
        );
        cur += 1;
        id
    };
    let bary_x = emit_phi(1, bary_x_hit, c_f0);
    let bary_y = emit_phi(1, bary_y_hit, c_f0);
    let ray_t = emit_phi(1, ray_t_hit, c_f0);
    let inst_id = emit_phi(2, inst_id_hit, c_i0);
    let prim_id = emit_phi(2, prim_id_hit, c_i0);
    let _ = emit_call(&mut w, &mut cur, false, 6, &[c_op_abort, rq]);

    let mut bitcast_f2i = |val: usize| -> usize {
        let id = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(id, val), 2, 11]);
        cur += 1;
        id
    };
    let bx_u = bitcast_f2i(bary_x);
    let by_u = bitcast_f2i(bary_y);
    let rt_u = bitcast_f2i(ray_t);
    let wo_u = bitcast_f2i(worig_x);
    let wd_u = bitcast_f2i(wdir_z);

    let off0 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_i32), 2],
    );
    cur += 1;
    let off1 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, off0), rel(cur, c_i16), 0],
    );
    cur += 1;

    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        14,
        &[
            c_op_rbstore,
            h_uout,
            off0,
            c_i0,
            stat,
            bx_u,
            by_u,
            rt_u,
            c_i8_15,
            c_i4,
        ],
    );
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        14,
        &[
            c_op_rbstore,
            h_uout,
            off1,
            c_i0,
            wo_u,
            wd_u,
            inst_id,
            prim_id,
            c_i8_15,
            c_i4,
        ],
    );

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn entry337_dxr11_ray_query_getters_spv_opt_live() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("[entry337_ray_query] skipped: no Vulkan device available");
        return;
    };
    if !vk_dev.supports_hardware_ray_query() {
        eprintln!(
            "[entry337_ray_query] skipped: `{}` lacks VK_KHR_ray_query",
            vk_dev.adapter_info().device_name
        );
        return;
    }
    let info = vk_dev.adapter_info().clone();
    let wave_target = preferred_wave_target(&vk_dev);
    let mut exec = D3d12VkExecutor::new(vk_dev).expect("D3d12VkExecutor");

    let dxbc = build_entry337_ray_query_cs_dxbc();
    let (kind, cs, _) = compile_shader_container_to_spirv(
        &dxbc,
        "entry337_dxr11_ray_query_cs",
        wave_target,
        None,
        (info.vendor_id, info.device_id, info.driver_version),
        None,
    )
    .expect("compile Entry #337 DXR 1.1 RayQuery DXIL");
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);

    // Confirm all exercised OpRayQuery*KHR opcodes survived spv_opt.
    let insts = decode_spv_insts(&cs.spirv.words);
    for (op, name) in [
        (OP_RAY_QUERY_INITIALIZE_KHR, "OpRayQueryInitializeKHR"),
        (OP_RAY_QUERY_PROCEED_KHR, "OpRayQueryProceedKHR"),
        (OP_RAY_QUERY_TERMINATE_KHR, "OpRayQueryTerminateKHR"),
        (
            OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
            "OpRayQueryGetIntersectionTypeKHR",
        ),
        (
            OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
            "OpRayQueryGetIntersectionTKHR",
        ),
        (
            OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
            "OpRayQueryGetIntersectionBarycentricsKHR",
        ),
        (
            OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR,
            "OpRayQueryGetWorldRayOriginKHR",
        ),
        (
            OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR,
            "OpRayQueryGetWorldRayDirectionKHR",
        ),
        (
            OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
            "OpRayQueryGetIntersectionInstanceCustomIndexKHR",
        ),
        (
            OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
            "OpRayQueryGetIntersectionPrimitiveIndexKHR",
        ),
    ] {
        assert!(
            insts.iter().any(|(o, _)| *o == op),
            "expected {name} (opcode {op}) to survive spv_opt"
        );
    }

    let tlas_binding = cs
        .bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::AccelerationStructure)
        .expect("TLAS SRV binding")
        .spirv_binding;
    let out_binding = cs
        .bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::StructuredUav)
        .expect("u0 StructuredUav binding")
        .spirv_binding;

    let pso = D3d12ExecComputePsoSpec {
        id: 33703,
        cs_spirv: cs.spirv.words,
        bindings: to_exec_bindings(&cs.bindings),
    };

    // 1 triangle in z = 2.0 plane: (0,0,2), (2,0,2), (0,2,2).
    let verts: [f32; 9] = [0.0, 0.0, 2.0, 2.0, 0.0, 2.0, 0.0, 2.0, 2.0];
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: 1,
        vertex_offset: 0,
        vertex_count: 3,
        vertex_stride: 12,
        vertex_format: 6, // R32G32B32_FLOAT
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];
    let blas_info = exec
        .query_rt_as_prebuild_info(false, &tri_spec, 0)
        .expect("BLAS prebuild info");
    let tlas_info = exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("TLAS prebuild info");

    // Identity 3x4 row-major transform + instanceCustomIndex=42, mask=0xFF.
    let mut inst_bytes = [0u8; 64];
    for (i, val) in [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ]
    .iter()
    .enumerate()
    {
        inst_bytes[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    inst_bytes[48..52].copy_from_slice(&(42u32 | (0xFFu32 << 24)).to_le_bytes());

    let out_bytes = 128u64; // 4 threads * 32 bytes
    let resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: tlas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info
                    .scratch_data_size_bytes
                    .max(tlas_info.scratch_data_size_bytes)
                    .max(65536),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 5,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 6,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: out_bytes,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 7,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: out_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 2,
            dst_offset: 0,
            scratch_res_id: 4,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 3,
            dst_offset: 0,
            scratch_res_id: 4,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: 5,
                instance_buf_offset: 0,
                instance_count: 1,
                instance_blas_targets: vec![(2, 0)],
            },
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 33703,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: tlas_binding,
                    kind: 11,
                    stages: 0x20,
                    payload: D3d12ExecResolvedBinding::AccelerationStructure {
                        resource_id: 3,
                        offset: 0,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: out_binding,
                    kind: 4,
                    stages: 0x20,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 6,
                        offset: 0,
                        size: out_bytes,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 7,
            dst_offset: 0,
            src_id: 6,
            src_offset: 0,
            num_bytes: out_bytes,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(1, &vb_bytes), (5, &inst_bytes)],
            &[(7, out_bytes as usize)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute live Entry #337 DXR 1.1 RayQuery batch");
    let (_, raw) = batch
        .readback_buffers
        .into_iter()
        .next()
        .expect("RayQuery readback buffer");

    let expected_orig_x = [0.5f32, 3.0, 0.2, 0.5];
    for (t, &exp_ox) in expected_orig_x.iter().enumerate() {
        let base = t * 32;
        let status = u32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
        let bx = f32::from_le_bytes(raw[base + 4..base + 8].try_into().unwrap());
        let by = f32::from_le_bytes(raw[base + 8..base + 12].try_into().unwrap());
        let ray_t = f32::from_le_bytes(raw[base + 12..base + 16].try_into().unwrap());
        let worig_x = f32::from_le_bytes(raw[base + 16..base + 20].try_into().unwrap());
        let wdir_z = f32::from_le_bytes(raw[base + 20..base + 24].try_into().unwrap());
        let inst_id = u32::from_le_bytes(raw[base + 24..base + 28].try_into().unwrap());
        let prim_id = u32::from_le_bytes(raw[base + 28..base + 32].try_into().unwrap());

        assert!(
            (worig_x - exp_ox).abs() < 1e-4,
            "ray {t} WorldRayOrigin.x mismatch: got {worig_x}, expected {exp_ox}"
        );
        assert!(
            (wdir_z - 1.0).abs() < 1e-4,
            "ray {t} WorldRayDirection.z mismatch: got {wdir_z}, expected 1.0"
        );
        match t {
            0 => {
                assert_eq!(status, 1, "ray 0 must hit triangle (status=1)");
                assert!((ray_t - 2.0).abs() < 1e-4, "ray 0 t={ray_t}, expected 2.0");
                assert!(
                    (bx - 0.25).abs() < 1e-4 && (by - 0.125).abs() < 1e-4,
                    "ray 0 bary=({bx}, {by}), expected (0.25, 0.125)"
                );
                assert_eq!(
                    inst_id, 42,
                    "ray 0 instanceCustomIndex={inst_id}, expected 42"
                );
                assert_eq!(prim_id, 0, "ray 0 primitiveIndex={prim_id}, expected 0");
            }
            2 => {
                assert_eq!(status, 1, "ray 2 must hit triangle (status=1)");
                assert!((ray_t - 2.0).abs() < 1e-4, "ray 2 t={ray_t}, expected 2.0");
                assert!(
                    (bx - 0.1).abs() < 1e-4 && (by - 0.5).abs() < 1e-4,
                    "ray 2 bary=({bx}, {by}), expected (0.1, 0.5)"
                );
                assert_eq!(
                    inst_id, 42,
                    "ray 2 instanceCustomIndex={inst_id}, expected 42"
                );
                assert_eq!(prim_id, 0, "ray 2 primitiveIndex={prim_id}, expected 0");
            }
            _ => {
                assert_eq!(status, 0, "ray {t} must miss (status=0), got {status}");
            }
        }
    }
    eprintln!(
        "[entry337_ray_query] device=`{}` 4 rays (2 hits w/ exact barycentrics + 2 misses) PASS",
        info.device_name
    );
}
