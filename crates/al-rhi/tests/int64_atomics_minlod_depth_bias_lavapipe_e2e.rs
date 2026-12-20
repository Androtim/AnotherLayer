//! Live Mesa Lavapipe E2E verification for Entry #305:
//! 1. Vulkan 1.2 64-bit integer atomic features (`shaderBufferInt64Atomics`,
//!    `shaderSharedInt64Atomics`) and core `VkPhysicalDeviceFeatures` (`shaderInt64`,
//!    `shaderResourceMinLod`, `depthBiasClamp`, `wideLines`) capability queries on `VulkanDevice`
//! 2. Real DXIL SM 6.6 64-bit atomic compute shader (`AtomicBinOp IAdd/UMax` and
//!    `AtomicCompareExchange` matching/non-matching on values > 2^32, compiled through `al-shader`)
//!    executing live on Lavapipe with exact 64-bit readback across a 32-bit carry boundary
//! 3. Real DXIL SM 6.6 pixel shader calling `dx.op.sample.f32` with `MinLod` clamp (0.0, 1.0, 2.0,
//!    compiled through `al-shader`) selecting exact mip level (red / green / blue) on Lavapipe
//! 4. Dynamic `SetDepthBias` (`vkCmdSetDepthBias`) lifting a coplanar polygon cleanly in front of
//!    an identical-depth background polygon on Lavapipe even when the PSO starts with `depth_bias = 0`
//! 5. `CopyBufferRegion` zero-size, identical self-copy, and forward/backward overlapping self-copy
//!    `memmove` verification on Lavapipe
//!
//! Every live Vulkan test gracefully skips when no Vulkan ICD is present or when the active
//! adapter lacks an optional feature (so headless CI stays green).

use al_rhi::d3d12_vk_exec::{
    compile_shader_container_to_spirv, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecQueueKind,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12ShaderContainerKind, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::{
    build_dxbc_container, wrap_bitcode_as_dxil_chunk, BitcodeWriter, DxbcBindingKind,
    DxbcProgramStage, DxbcSpirvBinding, WaveTarget,
};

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

// LLVM bitcode / DXIL constants.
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
const TYPE_CODE_STRUCT_ANON: u32 = 18;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_UNDEF: u32 = 2;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;

const VST_CODE_ENTRY: u32 = 1;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CALL: u32 = 34;

// SPIR-V constants for validating compiled output and minimal graphics passes.
const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_5: u32 = 0x0001_0500;
const OP_CAPABILITY: u16 = 17;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_MIN_LOD: u32 = 42;
const IMAGE_OPERAND_MIN_LOD: u32 = 0x80;

const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const BUILTIN_POSITION: u32 = 0;

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v) as u64) << 1 | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev_w: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev_w, code, &ops);
}

fn rel(cur: u64, target: u64) -> u64 {
    cur - target
}

struct MdBuilder {
    next_id: u64,
}

impl MdBuilder {
    const fn new() -> Self {
        Self { next_id: 1 }
    }

    fn str(&mut self, w: &mut BitcodeWriter, s: &str) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        write_str_rec(w, 4, METADATA_STRING, s);
        id
    }

    fn value(&mut self, w: &mut BitcodeWriter, ty: u64, val_id: u64) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[ty, val_id]);
        id
    }

    fn node(&mut self, w: &mut BitcodeWriter, ops: &[u64]) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        w.write_unabbrev(4, METADATA_NODE, ops);
        id
    }

    fn named(&self, w: &mut BitcodeWriter, name: &str, nodes: &[u64]) {
        write_str_rec(w, 4, METADATA_NAME, name);
        let ops: Vec<u64> = nodes.iter().map(|&n| n - 1).collect();
        w.write_unabbrev(4, METADATA_NAMED_NODE, &ops);
    }
}

fn decode_spv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push((op, words[i + 1..i + wc].to_vec()));
        i += wc;
    }
    out
}

fn open_exec_or_skip() -> Option<D3d12VkExecutor> {
    let dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("SKIP: no Vulkan ICD available ({})", e.message());
            return None;
        }
    };
    match D3d12VkExecutor::new(dev) {
        Ok(exec) => Some(exec),
        Err(e) => {
            eprintln!("SKIP: D3d12VkExecutor init failed ({})", e.message());
            None
        }
    }
}

/// Builds a real DXIL SM 6.6 Compute Shader (`[numthreads(16, 1, 1)]`) exercising 64-bit atomics
/// on RWByteAddressBuffer `u0`:
/// - Offset 0: `atomicBinOp.i64(Add, 0x0000_0001_0000_0005)` (16 threads -> carries across 2^32!)
/// - Offset 8: `atomicBinOp.i64(UMax, 0x0000_0005_DEAD_BEEF)`
/// - Offset 16: `atomicCompareExchange.i64(cmp=0x0000_0002_1111_2222, new=0x0000_0009_CAFE_BABE)` (matches!)
/// - Offset 24: `atomicCompareExchange.i64(cmp=0x0000_0001_0000_0000, new=0x0000_000F_FFFF_FFFF)` (misses!)
fn build_sm66_int64_atomics_cs_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void
    // 1: i32
    // 2: i64
    // 3: i1
    // 4: i8
    // 5: %dx.types.Handle
    // 6: void ()
    // 7: void ()*
    // 8: Handle (i32, i8, i32, i32, i1)                       [createHandle]
    // 9: i64 (i32, Handle, i32, i32, i32, i32, i64)           [atomicBinOp.i64]
    // 10: i64 (i32, Handle, i32, i32, i32, i64, i64)          [atomicCompareExchange.i64]
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[11]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]); // 2: i64
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 5: Handle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6: void ()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 7: void ()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 4, 1, 1, 3]); // 8: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 5, 1, 1, 1, 1, 2]); // 9: atomicBinOp.i64
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 5, 1, 1, 1, 2, 2]); // 10: atomicCmpXchg.i64
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: dx.op.createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: dx.op.atomicBinOp.i64
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: dx.op.atomicCompareExchange.i64

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 4: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 5: i32 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 6: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 7: i32 16
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 8: i32 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]); // 9: i32 11 (RawBuffer)
    w.end_subblock(4, mcb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.atomicBinOp.i64"),
        (3, "dx.op.atomicCompareExchange.i64"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = MdBuilder::new();
    let s_cs = md.str(&mut w, "cs");
    let v_0 = md.value(&mut w, 1, 4);
    let v_1 = md.value(&mut w, 1, 5);
    let v_6 = md.value(&mut w, 1, 6);
    let v_16 = md.value(&mut w, 1, 7);
    let v_4 = md.value(&mut w, 1, 8);
    let v_11 = md.value(&mut w, 1, 9);
    let sm = md.node(&mut w, &[s_cs, v_6, v_6]);
    md.named(&mut w, "dx.shaderModel", &[sm]);

    // dx.resources: u0 = RWByteAddressBuffer (shape=11)
    let s_u0 = md.str(&mut w, "uav0");
    let uav0 = md.node(&mut w, &[v_0, 0, s_u0, v_0, v_0, v_1, v_11, 0, 0]);
    let uavs = md.node(&mut w, &[uav0]);
    let res = md.node(&mut w, &[0, uavs, 0, 0]);
    md.named(&mut w, "dx.resources", &[res]);

    let s_main = md.str(&mut w, "main");
    let f_main = md.value(&mut w, 7, 0);
    let tg = md.node(&mut w, &[v_16, v_1, v_1]);
    let props = md.node(&mut w, &[v_4, tg]);
    let ep = md.node(&mut w, &[f_main, s_main, 0, 0, props]);
    md.named(&mut w, "dx.entryPoints", &[ep]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 10: undef i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 11: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(78)]); // 12: ATOMIC_BINOP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(79)]); // 13: ATOMIC_CMP_XCHG
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]); // 14: UMax
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 15: byte offset 8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 16: byte offset 16
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(24)]); // 17: byte offset 24
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 18: i8 1 (UAV class)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 19: i1 false
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i64
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(0x0000_0001_0000_0005)],
    ); // 20: add delta
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(0x0000_0005_DEAD_BEEF)],
    ); // 21: umax candidate
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(0x0000_0002_1111_2222)],
    ); // 22: cas match cmp
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(0x0000_0009_CAFE_BABE)],
    ); // 23: cas match new
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(0x0000_0001_0000_0000)],
    ); // 24: cas miss cmp
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(0x0000_000F_FFFF_FFFF)],
    ); // 25: cas miss new
    w.end_subblock(4, fcb);

    // 26: h_u0 = createHandle(57, class=1, range=0, idx=0, nonUniform=false)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(26, 1),
            rel(26, 11),
            rel(26, 18),
            rel(26, 4),
            rel(26, 4),
            rel(26, 19),
        ],
    );
    // 27: atomicBinOp.i64(78, h_u0, Add=0, offset=0, undef, undef, 0x1_0000_0005)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(27, 2),
            rel(27, 12),
            rel(27, 26),
            rel(27, 4),
            rel(27, 4),
            rel(27, 10),
            rel(27, 10),
            rel(27, 20),
        ],
    );
    // 28: atomicBinOp.i64(78, h_u0, UMax=7, offset=8, undef, undef, 0x5_DEAD_BEEF)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(28, 2),
            rel(28, 12),
            rel(28, 26),
            rel(28, 14),
            rel(28, 15),
            rel(28, 10),
            rel(28, 10),
            rel(28, 21),
        ],
    );
    // 29: atomicCompareExchange.i64(79, h_u0, offset=16, undef, undef, cmp_match, new_match)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(29, 3),
            rel(29, 13),
            rel(29, 26),
            rel(29, 16),
            rel(29, 10),
            rel(29, 10),
            rel(29, 22),
            rel(29, 23),
        ],
    );
    // 30: atomicCompareExchange.i64(79, h_u0, offset=24, undef, undef, cmp_miss, new_miss)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(30, 3),
            rel(30, 13),
            rel(30, 26),
            rel(30, 17),
            rel(30, 10),
            rel(30, 10),
            rel(30, 24),
            rel(30, 25),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Builds a real DXIL SM 6.6 Pixel Shader sampling `t0` with `s0` at UV `(0.5, 0.5)` and the
/// given `MinLod` clamp operand, writing RGBA to `SV_Target0`.
fn build_sm66_minlod_sample_ps_dxbc(min_lod_clamp: f32) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void
    // 1: i32
    // 2: i8
    // 3: i1
    // 4: f32
    // 5: %dx.types.Handle
    // 6: %dx.types.ResRet.f32 = { f32, f32, f32, f32, i32 }
    // 7: void ()
    // 8: void ()*
    // 9: Handle (i32, i8, i32, i32, i1)                                    [createHandle]
    // 10: ResRet.f32 (i32, Handle, Handle, f32, f32, f32, f32, i32, i32, i32, f32) [sample.f32]
    // 11: void (i32, i32, i32, i8, f32)                                    [storeOutput.f32]
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 2: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 4: f32
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 5: Handle
    w.write_unabbrev(4, TYPE_CODE_STRUCT_ANON, &[0, 4, 4, 4, 4, 1]); // 6: ResRet.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: void ()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 0]); // 8: void ()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 2, 1, 1, 3]); // 9: createHandle
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 6, 1, 5, 5, 4, 4, 4, 4, 1, 1, 1, 4],
    ); // 10: sample.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 2, 4]); // 11: storeOutput.f32
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 1: dx.op.createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 2: dx.op.sample.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 3: dx.op.storeOutput.f32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 4: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 5: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 6: 2 (Texture2D)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 7: 4 (cols)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 8: 6 (SM major)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 9: 9 (f32 elem)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 10: 16 (SV_Target)
    w.end_subblock(4, mcb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.sample.f32"),
        (3, "dx.op.storeOutput.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = MdBuilder::new();
    let s_ps = md.str(&mut w, "ps");
    let v_0 = md.value(&mut w, 1, 4);
    let v_1 = md.value(&mut w, 1, 5);
    let v_2 = md.value(&mut w, 1, 6);
    let v_4 = md.value(&mut w, 1, 7);
    let v_6 = md.value(&mut w, 1, 8);
    let v_9 = md.value(&mut w, 1, 9);
    let v_16 = md.value(&mut w, 1, 10);
    let sm = md.node(&mut w, &[s_ps, v_6, v_6]);
    md.named(&mut w, "dx.shaderModel", &[sm]);

    // dx.resources: t0 = Texture2D<float4>, s0 = Sampler
    let s_t0 = md.str(&mut w, "tex");
    let s_s0 = md.str(&mut w, "smp");
    let tags_f32 = md.node(&mut w, &[v_0, v_9]);
    let srv0 = md.node(&mut w, &[v_0, 0, s_t0, v_0, v_0, v_1, v_2, v_0, tags_f32]);
    let smp0 = md.node(&mut w, &[v_0, 0, s_s0, v_0, v_0, v_1, v_0, 0]);
    let srvs = md.node(&mut w, &[srv0]);
    let smps = md.node(&mut w, &[smp0]);
    let res = md.node(&mut w, &[srvs, 0, 0, smps]);
    md.named(&mut w, "dx.resources", &[res]);

    // Output signature: out[0] = SV_Target0
    let s_tgt = md.str(&mut w, "SV_Target");
    let idx0 = md.node(&mut w, &[v_0]);
    let out0 = md.node(
        &mut w,
        &[v_0, s_tgt, v_9, v_16, idx0, v_0, v_1, v_4, v_0, v_0],
    );
    let out_list = md.node(&mut w, &[out0]);
    let sigs = md.node(&mut w, &[0, out_list, 0]);

    let s_main = md.str(&mut w, "main");
    let f_main = md.value(&mut w, 8, 0);
    let ep = md.node(&mut w, &[f_main, s_main, sigs, res, 0]);
    md.named(&mut w, "dx.entryPoints", &[ep]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 11: undef i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 12: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(60)]); // 13: SAMPLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 14: STORE_OUTPUT
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 15: i8 0 (SRV / col 0)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 16: i8 1 (col 1)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 17: i8 2 (col 2)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 18: i8 3 (Sampler / col 3)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 19: i1 false
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // f32
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 20: undef f32
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 21: 0.5f
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(min_lod_clamp.to_bits())]); // 22: clamp
    w.end_subblock(4, fcb);

    // 23: h_tex = createHandle(57, class=0(SRV), range=0, idx=0, false)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(23, 1),
            rel(23, 12),
            rel(23, 15),
            rel(23, 4),
            rel(23, 4),
            rel(23, 19),
        ],
    );
    // 24: h_smp = createHandle(57, class=3(Sampler), range=0, idx=0, false)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(24, 1),
            rel(24, 12),
            rel(24, 18),
            rel(24, 4),
            rel(24, 4),
            rel(24, 19),
        ],
    );
    // 25: res = sample.f32(60, h_tex, h_smp, 0.5, 0.5, undef, undef, undef_i, undef_i, undef_i, clamp)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(25, 2),
            rel(25, 13),
            rel(25, 23),
            rel(25, 24),
            rel(25, 21),
            rel(25, 21),
            rel(25, 20),
            rel(25, 20),
            rel(25, 11),
            rel(25, 11),
            rel(25, 11),
            rel(25, 22),
        ],
    );
    // 26..29: extractval r, g, b, a
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(26, 25), 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(27, 25), 1]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(28, 25), 2]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(29, 25), 3]);
    // storeOutput.f32(5, outSig=0, row=0, col=0..3, val)
    for (col_val, comp_val) in [(15u64, 26u64), (16, 27), (17, 28), (18, 29)] {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(30, 3),
                rel(30, 14),
                rel(30, 4),
                rel(30, 4),
                rel(30, col_val),
                rel(30, comp_val),
            ],
        );
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 6, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

struct SpvBuilder {
    bound: u32,
    caps: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    decorations: Vec<u32>,
    types: Vec<u32>,
    globals: Vec<u32>,
    body: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            bound: 1,
            caps: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            decorations: Vec::new(),
            types: Vec::new(),
            globals: Vec::new(),
            body: Vec::new(),
        }
    }

    fn alloc(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    fn emit(dst: &mut Vec<u32>, op: u16, operands: &[u32]) {
        dst.push((((operands.len() + 1) as u32) << 16) | u32::from(op));
        dst.extend_from_slice(operands);
    }

    fn finish(self) -> Vec<u32> {
        let mut out = vec![SPV_MAGIC, SPV_VERSION_1_5, 0, self.bound, 0];
        out.extend(self.caps);
        Self::emit(&mut out, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
        out.extend(self.entry_points);
        out.extend(self.exec_modes);
        out.extend(self.decorations);
        out.extend(self.types);
        out.extend(self.globals);
        out.extend(self.body);
        out
    }
}

fn build_fullscreen_pos_vs_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
    let t_void = b.alloc();
    let t_fn = b.alloc();
    let t_f32 = b.alloc();
    let t_v4f = b.alloc();
    let t_p_in_v4f = b.alloc();
    let t_p_out_v4f = b.alloc();
    let v_in = b.alloc();
    let v_out = b.alloc();
    let fn_main = b.alloc();
    let lbl = b.alloc();
    let loaded = b.alloc();
    let c_main = 0x6E69_616D_u32;

    SpvBuilder::emit(
        &mut b.entry_points,
        15,
        &[EXEC_MODEL_VERTEX, fn_main, c_main, 0, v_in, v_out],
    );
    SpvBuilder::emit(&mut b.decorations, 71, &[v_in, DEC_LOCATION, 0]);
    SpvBuilder::emit(
        &mut b.decorations,
        71,
        &[v_out, DEC_BUILTIN, BUILTIN_POSITION],
    );
    SpvBuilder::emit(&mut b.types, 19, &[t_void]);
    SpvBuilder::emit(&mut b.types, 33, &[t_fn, t_void]);
    SpvBuilder::emit(&mut b.types, 22, &[t_f32, 32]);
    SpvBuilder::emit(&mut b.types, 23, &[t_v4f, t_f32, 4]);
    SpvBuilder::emit(&mut b.types, 32, &[t_p_in_v4f, SC_INPUT, t_v4f]);
    SpvBuilder::emit(&mut b.types, 32, &[t_p_out_v4f, SC_OUTPUT, t_v4f]);
    SpvBuilder::emit(&mut b.globals, 59, &[t_p_in_v4f, v_in, SC_INPUT]);
    SpvBuilder::emit(&mut b.globals, 59, &[t_p_out_v4f, v_out, SC_OUTPUT]);
    SpvBuilder::emit(&mut b.body, 54, &[t_void, fn_main, 0, t_fn]);
    SpvBuilder::emit(&mut b.body, 248, &[lbl]);
    SpvBuilder::emit(&mut b.body, 61, &[t_v4f, loaded, v_in]);
    SpvBuilder::emit(&mut b.body, 62, &[v_out, loaded]);
    SpvBuilder::emit(&mut b.body, 253, &[]);
    SpvBuilder::emit(&mut b.body, 56, &[]);
    b.finish()
}

fn build_solid_color_ps_spirv(rgba: [f32; 4]) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
    let t_void = b.alloc();
    let t_fn = b.alloc();
    let t_f32 = b.alloc();
    let t_v4f = b.alloc();
    let t_p_out_v4f = b.alloc();
    let c_r = b.alloc();
    let c_g = b.alloc();
    let c_b = b.alloc();
    let c_a = b.alloc();
    let c_col = b.alloc();
    let v_out = b.alloc();
    let fn_main = b.alloc();
    let lbl = b.alloc();
    let c_main = 0x6E69_616D_u32;

    SpvBuilder::emit(
        &mut b.entry_points,
        15,
        &[EXEC_MODEL_FRAGMENT, fn_main, c_main, 0, v_out],
    );
    SpvBuilder::emit(
        &mut b.exec_modes,
        16,
        &[fn_main, EXEC_MODE_ORIGIN_UPPER_LEFT],
    );
    SpvBuilder::emit(&mut b.decorations, 71, &[v_out, DEC_LOCATION, 0]);
    SpvBuilder::emit(&mut b.types, 19, &[t_void]);
    SpvBuilder::emit(&mut b.types, 33, &[t_fn, t_void]);
    SpvBuilder::emit(&mut b.types, 22, &[t_f32, 32]);
    SpvBuilder::emit(&mut b.types, 23, &[t_v4f, t_f32, 4]);
    SpvBuilder::emit(&mut b.types, 32, &[t_p_out_v4f, SC_OUTPUT, t_v4f]);
    SpvBuilder::emit(&mut b.types, 43, &[t_f32, c_r, rgba[0].to_bits()]);
    SpvBuilder::emit(&mut b.types, 43, &[t_f32, c_g, rgba[1].to_bits()]);
    SpvBuilder::emit(&mut b.types, 43, &[t_f32, c_b, rgba[2].to_bits()]);
    SpvBuilder::emit(&mut b.types, 43, &[t_f32, c_a, rgba[3].to_bits()]);
    SpvBuilder::emit(&mut b.types, 44, &[t_v4f, c_col, c_r, c_g, c_b, c_a]);
    SpvBuilder::emit(&mut b.globals, 59, &[t_p_out_v4f, v_out, SC_OUTPUT]);
    SpvBuilder::emit(&mut b.body, 54, &[t_void, fn_main, 0, t_fn]);
    SpvBuilder::emit(&mut b.body, 248, &[lbl]);
    SpvBuilder::emit(&mut b.body, 62, &[v_out, c_col]);
    SpvBuilder::emit(&mut b.body, 253, &[]);
    SpvBuilder::emit(&mut b.body, 56, &[]);
    b.finish()
}

fn fullscreen_quad_pos_bytes(z: f32) -> Vec<u8> {
    let verts: [[f32; 3]; 6] = [
        [-1.0, -1.0, z],
        [1.0, -1.0, z],
        [1.0, 1.0, z],
        [-1.0, -1.0, z],
        [1.0, 1.0, z],
        [-1.0, 1.0, z],
    ];
    let mut out = Vec::with_capacity(verts.len() * 12);
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn basic_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        vs_inputs: vec![("POSITION".to_owned(), 0, 0)],
        input_elements: vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        fill_mode: 3, // SOLID
        cull_mode: 1, // NONE
        front_ccw: true,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable,
        depth_write,
        depth_func,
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
        dsv_format,
    }
}

#[test]
fn live_lavapipe_caps_int64_atomics_minlod_and_depth_bias_query() {
    let Some(exec) = open_exec_or_skip() else {
        return;
    };
    let dev = exec.vulkan_device();
    let info = dev.adapter_info();
    let i64 = dev.supports_shader_int64();
    let buf_atom64 = dev.supports_shader_buffer_int64_atomics();
    let shared_atom64 = dev.supports_shader_shared_int64_atomics();
    let min_lod = dev.supports_shader_resource_min_lod();
    let db_clamp = dev.supports_depth_bias_clamp();
    let wide_lines = dev.supports_wide_lines();

    eprintln!(
        "[entry305] adapter=`{}` api={} shaderInt64={} bufInt64Atomics={} sharedInt64Atomics={} shaderResourceMinLod={} depthBiasClamp={} wideLines={}",
        info.device_name,
        info.api_version_string(),
        i64,
        buf_atom64,
        shared_atom64,
        min_lod,
        db_clamp,
        wide_lines,
    );

    if buf_atom64 || shared_atom64 {
        assert!(
            i64,
            "shaderInt64 must be enabled whenever 64-bit integer atomics are enabled"
        );
    }
}

#[test]
fn live_lavapipe_dxil_sm66_int64_atomics_compute_exact_readback() {
    let Some(mut exec) = open_exec_or_skip() else {
        return;
    };
    let dev = exec.vulkan_device();
    if !dev.supports_shader_int64() || !dev.supports_shader_buffer_int64_atomics() {
        eprintln!("SKIP: adapter lacks shaderInt64 or shaderBufferInt64Atomics");
        return;
    }

    let dxbc = build_sm66_int64_atomics_cs_dxbc();
    let (kind, compiled, _) = compile_shader_container_to_spirv(
        &dxbc,
        "entry305_int64_atomics_cs",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile DXIL SM 6.6 int64 atomics CS");
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);

    let insts = decode_spv_insts(&compiled.spirv.words);
    assert!(
        insts
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&CAP_INT64)),
        "expected OpCapability Int64 in compiled SPIR-V"
    );
    assert!(
        insts
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&CAP_INT64_ATOMICS)),
        "expected OpCapability Int64Atomics in compiled SPIR-V"
    );

    let uav_init: [u64; 4] = [
        0x0000_0002_FFFF_FFFE, // offset 0: IAdd x16 carries across 2^32
        0x0000_0001_0000_0000, // offset 8: UMax replaced by 0x0000_0005_DEAD_BEEF
        0x0000_0002_1111_2222, // offset 16: CAS matches -> 0x0000_0009_CAFE_BABE
        0x0000_0007_8765_4321, // offset 24: CAS misses -> unchanged
    ];
    let mut init_bytes = Vec::with_capacity(64);
    for v in uav_init {
        init_bytes.extend_from_slice(&v.to_le_bytes());
    }
    init_bytes.resize(64, 0);

    let bindings = to_exec_bindings(&compiled.bindings);
    let uav_spv = compiled
        .bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::StructuredUav && b.register == 0)
        .expect("u0 binding")
        .spirv_binding;

    let res_specs = vec![D3d12ExecResourceSpec {
        id: 1,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: 64,
            is_upload: true,
            is_readback: true,
        },
        placed_heap: None,
    }];
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 1,
        cs_spirv: compiled.spirv.words,
        bindings,
    };
    let cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: 1,
        bindings: vec![D3d12ExecBoundSlot {
            spirv_binding: uav_spv,
            kind: 4,
            stages: 0x20, // VK_SHADER_STAGE_COMPUTE_BIT
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 1,
                offset: 0,
                size: 64,
            },
        }],
        x: 1,
        y: 1,
        z: 1,
    }];

    let out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &res_specs,
            &[(1, init_bytes.as_slice())],
            &[(1, 64)],
            &[],
            &[cmp_pso],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("execute live int64 atomics batch");
    let data = &out
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 1)
        .expect("readback uav")
        .1;
    let q = |idx: usize| -> u64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&data[idx * 8..idx * 8 + 8]);
        u64::from_le_bytes(b)
    };
    let expected_add = 0x0000_0002_FFFF_FFFE_u64.wrapping_add(16 * 0x0000_0001_0000_0005_u64);
    assert_eq!(q(0), expected_add, "64-bit IAdd carry mismatch");
    assert_eq!(q(1), 0x0000_0005_DEAD_BEEF, "64-bit UMax mismatch");
    assert_eq!(q(2), 0x0000_0009_CAFE_BABE, "64-bit CAS match mismatch");
    assert_eq!(q(3), 0x0000_0007_8765_4321, "64-bit CAS miss mismatch");
    eprintln!(
        "[entry305] int64 atomics E2E PASS: add={:#018x} umax={:#018x} cas_hit={:#018x} cas_miss={:#018x}",
        q(0),
        q(1),
        q(2),
        q(3),
    );
}

#[test]
fn live_lavapipe_dxil_sm66_minlod_sample_exact_mip_selection() {
    let Some(mut exec) = open_exec_or_skip() else {
        return;
    };
    if !exec.vulkan_device().supports_shader_resource_min_lod() {
        eprintln!("SKIP: adapter lacks shaderResourceMinLod");
        return;
    }

    let vs_spirv = build_fullscreen_pos_vs_spirv();
    let quad_bytes = fullscreen_quad_pos_bytes(0.5);

    // 4x4 texture with 3 explicit mip levels: mip0=RED, mip1=GREEN, mip2=BLUE.
    let mip0: Vec<u8> = [255u8, 0, 0, 255].repeat(4 * 4);
    let mip1: Vec<u8> = [0u8, 255, 0, 255].repeat(2 * 2);
    let mip2: Vec<u8> = [0u8, 0, 255, 255].to_vec();

    let res_specs = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: quad_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: mip0.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: mip1.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: mip2.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 10,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 3,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 20,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 30,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 4 * 4 * 4,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let sampler = D3d12ExecResolvedBinding::Sampler {
        filter: 0,    // MIN_MAG_MIP_POINT
        address_u: 3, // CLAMP
        address_v: 3,
        address_w: 3,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 4.0,
    };

    for (min_lod_val, expected_rgb, label) in [
        (0.0f32, [255u8, 0, 0], "mip0_red"),
        (1.0f32, [0u8, 255, 0], "mip1_green"),
        (2.0f32, [0u8, 0, 255], "mip2_blue"),
    ] {
        let ps_dxbc = build_sm66_minlod_sample_ps_dxbc(min_lod_val);
        let (kind, compiled_ps, _) = compile_shader_container_to_spirv(
            &ps_dxbc,
            &format!("entry305_minlod_{label}"),
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile DXIL SM 6.6 MinLod PS");
        assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);

        let insts = decode_spv_insts(&compiled_ps.spirv.words);
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&CAP_MIN_LOD)),
            "expected OpCapability MinLod in {label}"
        );
        assert!(
            insts.iter().any(|(op, ops)| {
                *op == OP_IMAGE_SAMPLE_IMPLICIT_LOD
                    && ops.len() >= 5
                    && (ops[4] & IMAGE_OPERAND_MIN_LOD) != 0
            }),
            "expected ImageOperands::MinLod (0x80) in {label}"
        );

        let ps_bindings = to_exec_bindings(&compiled_ps.bindings);
        let tex_spv = compiled_ps
            .bindings
            .iter()
            .find(|b| b.kind == DxbcBindingKind::TextureSrv && b.register == 0)
            .expect("t0 binding")
            .spirv_binding;
        let smp_spv = compiled_ps
            .bindings
            .iter()
            .find(|b| b.kind == DxbcBindingKind::Sampler && b.register == 0)
            .expect("s0 binding")
            .spirv_binding;

        let pso_id = 100 + min_lod_val as u64;
        let pso = basic_gfx_pso(
            pso_id,
            vs_spirv.clone(),
            compiled_ps.spirv.words,
            ps_bindings,
            false,
            false,
            8, // ALWAYS
            0,
        );

        let cmds = vec![
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: 10,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: 2,
                src_offset: 0,
                row_pitch: 16,
                width: 4,
                height: 4,
                depth: 1,
            },
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: 10,
                dst_mip: 1,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: 3,
                src_offset: 0,
                row_pitch: 8,
                width: 2,
                height: 2,
                depth: 1,
            },
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: 10,
                dst_mip: 2,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: 4,
                src_offset: 0,
                row_pitch: 4,
                width: 1,
                height: 1,
                depth: 1,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 20,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget {
                    resource_id: 20,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                }],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(1, 0, 12)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: tex_spv,
                        kind: 1,
                        stages: 0x10, // VK_SHADER_STAGE_FRAGMENT_BIT
                        payload: D3d12ExecResolvedBinding::texture_srv_2d(10, 0, 3),
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: smp_spv,
                        kind: 3,
                        stages: 0x10,
                        payload: sampler.clone(),
                    },
                ],
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 30,
                dst_offset: 0,
                row_pitch: 16,
                width: 4,
                height: 4,
                src_tex_id: 20,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let out = exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Direct,
                &res_specs,
                &[
                    (1, quad_bytes.as_slice()),
                    (2, mip0.as_slice()),
                    (3, mip1.as_slice()),
                    (4, mip2.as_slice()),
                ],
                &[(30, 4 * 4 * 4)],
                &[pso],
                &[],
                &cmds,
                &[],
                &[],
                true,
                None,
            )
            .expect("execute MinLod batch");
        let px = &out
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 30)
            .expect("readback")
            .1;
        assert_eq!(
            &px[0..3],
            &expected_rgb,
            "MinLod={min_lod_val} ({label}) expected {expected_rgb:?}, got {:?}",
            &px[0..4]
        );
        eprintln!(
            "[entry305] MinLod={min_lod_val:.1} ({label}) PASS: rgba={:?}",
            &px[0..4]
        );
    }
}

#[test]
fn live_lavapipe_dynamic_depth_bias_lifts_coplanar_polygon() {
    let Some(mut exec) = open_exec_or_skip() else {
        return;
    };

    let vs_spirv = build_fullscreen_pos_vs_spirv();
    let quad_bytes = fullscreen_quad_pos_bytes(0.5);

    let res_specs = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: quad_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_D32_FLOAT,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 4 * 4 * 4,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    // All three PSOs have static depth_bias=0 and depth_func=LESS (2).
    let pso_green = basic_gfx_pso(
        1,
        vs_spirv.clone(),
        build_solid_color_ps_spirv([0.0, 1.0, 0.0, 1.0]),
        Vec::new(),
        true,
        true,
        2, // LESS
        DXGI_FORMAT_D32_FLOAT,
    );
    let pso_red = basic_gfx_pso(
        2,
        vs_spirv.clone(),
        build_solid_color_ps_spirv([1.0, 0.0, 0.0, 1.0]),
        Vec::new(),
        true,
        true,
        2, // LESS
        DXGI_FORMAT_D32_FLOAT,
    );
    let pso_blue = basic_gfx_pso(
        3,
        vs_spirv,
        build_solid_color_ps_spirv([0.0, 0.0, 1.0, 1.0]),
        Vec::new(),
        true,
        true,
        2, // LESS
        DXGI_FORMAT_D32_FLOAT,
    );

    let run_case = |exec: &mut D3d12VkExecutor, use_negative_bias: bool| -> [u8; 4] {
        let mut cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: 2,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: 3,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 1.0,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget {
                    resource_id: 2,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                }],
                dsv: Some(D3d12ExecRenderTarget {
                    resource_id: 3,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                }),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(1, 0, 12)],
            },
            // Background green quad at z=0.5 with zero depth bias.
            D3d12ExecCommand::SetDepthBias {
                constant_factor: 0.0,
                clamp: 0.0,
                slope_factor: 0.0,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 1,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Control coplanar red quad at z=0.5 with zero depth bias (fails LESS).
            D3d12ExecCommand::DrawInstanced {
                pso_id: 2,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ];
        if use_negative_bias {
            // Biased coplanar blue quad lifted in front of background (passes LESS).
            cmds.push(D3d12ExecCommand::SetDepthBias {
                constant_factor: -16.0,
                clamp: 0.0,
                slope_factor: 0.0,
            });
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: 3,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
        }
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 4,
            dst_offset: 0,
            row_pitch: 16,
            width: 4,
            height: 4,
            src_tex_id: 2,
            src_mip: 0,
            src_array_slice: 0,
        });
        let out = exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Direct,
                &res_specs,
                &[(1, quad_bytes.as_slice())],
                &[(4, 4 * 4 * 4)],
                &[pso_green.clone(), pso_red.clone(), pso_blue.clone()],
                &[],
                &cmds,
                &[],
                &[],
                true,
                None,
            )
            .expect("execute depth bias batch");
        let px = &out
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 4)
            .expect("readback")
            .1;
        [px[0], px[1], px[2], px[3]]
    };

    let unbiased = run_case(&mut exec, false);
    assert_eq!(
        &unbiased[0..3],
        &[0, 255, 0],
        "unbiased coplanar red quad must fail LESS against green background, got {unbiased:?}"
    );
    let biased = run_case(&mut exec, true);
    assert_eq!(
        &biased[0..3],
        &[0, 0, 255],
        "negative dynamic depth bias (-16.0) must lift coplanar blue quad in front, got {biased:?}"
    );
    eprintln!("[entry305] dynamic depth bias E2E PASS: unbiased={unbiased:?} biased={biased:?}");
}

#[test]
fn live_lavapipe_copy_buffer_region_zero_and_overlap_memmove() {
    let Some(mut exec) = open_exec_or_skip() else {
        return;
    };

    let init: Vec<u8> = (0u8..=255).collect();
    let mut expected = init.clone();
    // Forward overlap: [0..64] -> [16..80]
    expected.copy_within(0..64, 16);
    // Backward overlap: [80..144] -> [64..128]
    expected.copy_within(80..144, 64);

    let res_specs = vec![D3d12ExecResourceSpec {
        id: 1,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: 256,
            is_upload: true,
            is_readback: true,
        },
        placed_heap: None,
    }];
    let cmds = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 1,
            dst_offset: 32,
            src_id: 1,
            src_offset: 0,
            num_bytes: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 1,
            dst_offset: 16,
            src_id: 1,
            src_offset: 16,
            num_bytes: 64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 1,
            dst_offset: 16,
            src_id: 1,
            src_offset: 0,
            num_bytes: 64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 1,
            dst_offset: 64,
            src_id: 1,
            src_offset: 80,
            num_bytes: 64,
        },
    ];
    let out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            &res_specs,
            &[(1, init.as_slice())],
            &[(1, 256)],
            &[],
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("execute CopyBufferRegion overlap batch");
    let got = &out
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 1)
        .expect("readback")
        .1;
    assert_eq!(
        got, &expected,
        "overlapping CopyBufferRegion memmove mismatch"
    );
    eprintln!("[entry305] CopyBufferRegion zero/self/overlap memmove E2E PASS (256 bytes)");
}
