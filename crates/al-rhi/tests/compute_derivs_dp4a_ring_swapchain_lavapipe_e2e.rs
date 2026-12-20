//! Live Mesa Lavapipe E2E verification for Entry #311:
//! 1. Real DXIL SM 6.6 `Dot4AddI8Packed`, `Dot4AddU8Packed`, `Dot2AddHalf`, `Pack4x8`, and
//!    `Unpack4x8` (32-bit and 16-bit struct return types, signed negative i16 constants, Trunc /
//!    UClamp / SClamp modes) compiled through `al-shader` and verified bit-exact on Lavapipe.
//! 2. `VK_KHR_compute_shader_derivatives` capability detection/enablement on `VulkanDevice` and
//!    live DXIL SM 6.6 compute shader derivative (`DDX`/`DDY` in `cs_6_6`) execution when the
//!    adapter advertises `computeDerivativeGroupQuads` (gracefully skipping otherwise).
//! 3. 60-frame rapid multi-frame-in-flight ring stress (3-slot timeline fence ring, inline UBO
//!    chunk recycling, secondary bundle retirement, dynamic buffer create/destroy retirement)
//!    with zero leaked pending submits, resource destroys, slab retires, or inline UBO buffers.
//! 4. Rapid `LiveVkSwapchain` resize storm including `0x0` minimize/restore survival and clean
//!    recovery on live Lavapipe headless fallback.
//!
//! Every live Vulkan test gracefully skips when no Vulkan ICD is present (so headless CI stays
//! green).

use al_rhi::d3d12_vk_exec::{
    compile_shader_container_to_spirv, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecQueueKind,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12ShaderContainerKind, D3d12VkExecutor,
};
use al_rhi::swapchain::PresentMode;
use al_rhi::vulkan::VulkanDevice;
use al_rhi::wsi_presenter::{
    LiveSwapchainConfig, LiveVkSwapchain, SwapchainPresentOutcome, SwapchainSurfaceTarget,
};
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
const TYPE_CODE_HALF: u32 = 10;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;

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
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CALL: u32 = 34;

// DXIL opcodes
const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_DERIV_COARSE_X: u32 = 83;
const DXOP_DERIV_COARSE_Y: u32 = 84;
const DXOP_DERIV_FINE_X: u32 = 85;
const DXOP_DERIV_FINE_Y: u32 = 86;
const DXOP_THREAD_ID: u32 = 93;
const DXOP_RAW_BUFFER_STORE: u32 = 140;
const DXOP_DOT2_ADD_HALF: u32 = 162;
const DXOP_DOT4_ADD_I8_PACKED: u32 = 163;
const DXOP_DOT4_ADD_U8_PACKED: u32 = 164;
const DXOP_UNPACK_4X8: u32 = 219;
const DXOP_PACK_4X8: u32 = 220;

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

// Minimal SPIR-V constants for graphics stress test
const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_5: u32 = 0x0001_0500;
const OP_CAPABILITY: u16 = 17;
const CAP_SHADER: u32 = 1;
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const BUILTIN_POSITION: u32 = 0;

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

fn open_exec_or_skip() -> Option<D3d12VkExecutor> {
    let dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("SKIP: VulkanDevice unavailable ({e})");
            return None;
        }
    };
    let tmp_dir = std::env::temp_dir().join(format!(
        "al-rhi-entry311-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    match D3d12VkExecutor::new_with_cache_dir(dev, &tmp_dir) {
        Ok(exec) => Some(exec),
        Err(e) => {
            eprintln!("SKIP: D3d12VkExecutor unavailable ({e})");
            None
        }
    }
}

fn read_u32_le(bytes: &[u8], word_idx: usize) -> u32 {
    let off = word_idx * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_f32_le(bytes: &[u8], word_idx: usize) -> f32 {
    f32::from_bits(read_u32_le(bytes, word_idx))
}

/// Builds a genuine DXIL SM 6.6 `cs_6_6` compute shader exercising all 5 Entry #309 ops:
/// - `dx.op.dot4AddPacked.i32` (`Dot4AddI8Packed` = 163, `Dot4AddU8Packed` = 164)
/// - `dx.op.dot2AddHalf.f32` (`Dot2AddHalf` = 162) with `half` constants
/// - `dx.op.pack4x8.i32` (`Pack4x8` = 220) in Trunc/UClamp/SClamp modes on signed `i16` inputs
/// - `dx.op.unpack4x8.i32` (`Unpack4x8` = 219) returning both `dx.types.fouri32` and `dx.types.fouri16`
///
/// Writes 16 `u32` words (64 bytes) to raw UAV `u0`.
fn build_sm66_dp4a_pack4x8_cs_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    //  0: void
    //  1: i32
    //  2: i16
    //  3: i8
    //  4: i1
    //  5: f32
    //  6: half (f16)
    //  7: dx.types.Handle { i8* } (modeled as { i32 } matching existing test helper)
    //  8: dx.types.fouri32 { i32, i32, i32, i32 }
    //  9: dx.types.fouri16 { i16, i16, i16, i16 }
    // 10: void()
    // 11: void()*
    // 12: handle createHandle(i32, i8, i32, i32, i1)
    // 13: i32 dot4AddPacked(i32, i32, i32, i32)
    // 14: f32 dot2AddHalf(i32, f32, half, half, half, half)
    // 15: i32 pack4x8(i32, i8, i16, i16, i16, i16)
    // 16: fouri32 unpack4x8_i32(i32, i8, i32)
    // 17: fouri16 unpack4x8_i16(i32, i8, i32)
    // 18: void rawBufferStore_i32(i32, handle, i32, i32, i32, i32, i32, i32, i8)
    // 19: void rawBufferStore_f32(i32, handle, i32, i32, f32, f32, f32, f32, i8)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[20]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[16]); // 2: i16
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 5: f32
    w.write_unabbrev(4, TYPE_CODE_HALF, &[]); // 6: half
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 7
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.fouri32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.fouri16");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 2]); // 9
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 10: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[10, 0]); // 11: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 1, 3, 1, 1, 4]); // 12
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 1, 1]); // 13
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 5, 6, 6, 6, 6]); // 14
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 3, 2, 2, 2, 2]); // 15
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 1, 3, 1]); // 16
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 9, 1, 3, 1]); // 17
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 7, 1, 1, 1, 1, 1, 1, 3]); // 18
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 7, 1, 1, 5, 5, 5, 5, 3]); // 19
    w.end_subblock(4, tb);

    // Functions (value IDs 0..=8)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 1: dx.op.createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 2: dx.op.dot4AddPacked.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 3: dx.op.dot2AddHalf.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 4: dx.op.pack4x8.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 5: dx.op.unpack4x8.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 6: dx.op.unpack4x8.i16
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[18, 0, 1, 0]); // 7: dx.op.rawBufferStore.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[19, 0, 1, 0]); // 8: dx.op.rawBufferStore.f32

    // Module constants (value IDs 9..=12)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 9: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 10: i32 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 11: i32 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 12: i32 0
    w.end_subblock(4, mcb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.dot4AddPacked.i32"),
        (3, "dx.op.dot2AddHalf.f32"),
        (4, "dx.op.pack4x8.i32"),
        (5, "dx.op.unpack4x8.i32"),
        (6, "dx.op.unpack4x8.i16"),
        (7, "dx.op.rawBufferStore.i32"),
        (8, "dx.op.rawBufferStore.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 9]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // md 2: {"cs", 6, 6}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 3
    w.write_unabbrev(4, METADATA_VALUE, &[11, 0]); // md 4: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[1, 10]); // md 5: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 11]); // md 6: i32 4
    w.write_unabbrev(4, METADATA_NODE, &[6, 6, 6]); // md 7: !{1, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[7, 8]); // md 8: props !{4, !{1, 1, 1}}
    w.write_unabbrev(4, METADATA_NODE, &[5, 4, 0, 0, 9]); // md 9: entry point tuple
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[9]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);

    // Function constants (starting at value ID 13)
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    let c_op_handle = 13usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_CREATE_HANDLE))],
    );
    let c_op_d4i = 14usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_DOT4_ADD_I8_PACKED))],
    );
    let c_op_d4u = 15usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_DOT4_ADD_U8_PACKED))],
    );
    let c_op_d2h = 16usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_DOT2_ADD_HALF))],
    );
    let c_op_pack = 17usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_PACK_4X8))],
    );
    let c_op_unpack = 18usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_UNPACK_4X8))],
    );
    let c_op_store = 19usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_RAW_BUFFER_STORE))],
    );
    let c_acc = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(-10)]); // 0xFFFF_FFF6
    let c_pa = 21usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(0x80_FF_7F_01_u32 as i32 as i64)],
    );
    let c_pb = 22usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(0x01_FE_02_80_u32 as i32 as i64)],
    );
    let c_off16 = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]);
    let c_off32 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]);
    let c_off48 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(48)]);
    let c_off64 = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(64)]);
    let c_off80 = 27usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(80)]);
    let c_off96 = 28usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(96)]);

    // Signed i16 constants: -16, 300, -200, 127
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i16
    let c_h_neg16 = 29usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(-16)]);
    let c_h_300 = 30usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(300)]);
    let c_h_neg200 = 31usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(-200)]);
    let c_h_127 = 32usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(127)]);

    // i8 constants
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let c_uav = 33usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_mode0 = 34usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_mode1 = 35usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_mode2 = 36usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_mask15 = 37usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]);

    // i1 constant
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i1
    let c_false = 38usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);

    // f32 constants
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[5]); // f32
    let c_facc = 39usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.25f32.to_bits())]);
    let c_fzero = 40usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]);

    // half constants: 1.5h (0x3E00), -2.0h (0xC000), 1.0h (0x3C00), 1.5h
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]); // half
    let c_h1p5 = 41usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0x3E00]);
    let c_hn2p0 = 42usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0xC000]);
    let c_h1p0 = 43usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0x3C00]);
    w.end_subblock(4, fcb);

    let mut cur = 44usize;
    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };

    // uav = createHandle(57, UAV=1, 0, 0, false)
    let v_uav = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, c_op_handle),
            rel(cur, c_uav),
            rel(cur, 12),
            rel(cur, 12),
            rel(cur, c_false),
        ],
    );
    cur += 1;

    // r_d4i = dot4AddPacked(163, -10, pa, pb)
    let v_d4i = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, c_op_d4i),
            rel(cur, c_acc),
            rel(cur, c_pa),
            rel(cur, c_pb),
        ],
    );
    cur += 1;

    // r_d4u = dot4AddPacked(164, -10, pa, pb)
    let v_d4u = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, c_op_d4u),
            rel(cur, c_acc),
            rel(cur, c_pa),
            rel(cur, c_pb),
        ],
    );
    cur += 1;

    // r_d2h = dot2AddHalf(162, 0.25f, 1.5h, -2.0h, 1.0h, 1.5h)
    let v_d2h = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, c_op_d2h),
            rel(cur, c_facc),
            rel(cur, c_h1p5),
            rel(cur, c_hn2p0),
            rel(cur, c_h1p0),
            rel(cur, c_h1p5),
        ],
    );
    cur += 1;

    // r_pk_t = pack4x8(220, mode=0 Trunc, -16, 300, -200, 127)
    let v_pk_t = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 4),
            rel(cur, c_op_pack),
            rel(cur, c_mode0),
            rel(cur, c_h_neg16),
            rel(cur, c_h_300),
            rel(cur, c_h_neg200),
            rel(cur, c_h_127),
        ],
    );
    cur += 1;

    // r_pk_u = pack4x8(220, mode=1 UClamp, -16, 300, -200, 127)
    let v_pk_u = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 4),
            rel(cur, c_op_pack),
            rel(cur, c_mode1),
            rel(cur, c_h_neg16),
            rel(cur, c_h_300),
            rel(cur, c_h_neg200),
            rel(cur, c_h_127),
        ],
    );
    cur += 1;

    // r_pk_s = pack4x8(220, mode=2 SClamp, -16, 300, -200, 127)
    let v_pk_s = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 4),
            rel(cur, c_op_pack),
            rel(cur, c_mode2),
            rel(cur, c_h_neg16),
            rel(cur, c_h_300),
            rel(cur, c_h_neg200),
            rel(cur, c_h_127),
        ],
    );
    cur += 1;

    // r_unp_s32 = unpack4x8_i32(219, mode=1 Signed, r_pk_s)
    let v_unp_s32 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 5),
            rel(cur, c_op_unpack),
            rel(cur, c_mode1),
            rel(cur, v_pk_s),
        ],
    );
    cur += 1;

    // r_unp_u32 = unpack4x8_i32(219, mode=0 Unsigned, r_pk_s)
    let v_unp_u32 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 5),
            rel(cur, c_op_unpack),
            rel(cur, c_mode0),
            rel(cur, v_pk_s),
        ],
    );
    cur += 1;

    // r_unp_s16 = unpack4x8_i16(219, mode=1 Signed, r_pk_s)
    let v_unp_s16 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 6),
            rel(cur, c_op_unpack),
            rel(cur, c_mode1),
            rel(cur, v_pk_s),
        ],
    );
    cur += 1;

    // r_unp_u16 = unpack4x8_i16(219, mode=0 Unsigned, r_pk_s)
    let v_unp_u16 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 6),
            rel(cur, c_op_unpack),
            rel(cur, c_mode0),
            rel(cur, v_pk_s),
        ],
    );
    cur += 1;

    // Extract fouri32 signed lanes
    let mut s32_lanes = [0usize; 4];
    for (i, slot) in s32_lanes.iter_mut().enumerate() {
        *slot = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_EXTRACTVAL,
            &[rel(cur, v_unp_s32), i as u64],
        );
        cur += 1;
    }
    // Extract fouri32 unsigned lanes
    let mut u32_lanes = [0usize; 4];
    for (i, slot) in u32_lanes.iter_mut().enumerate() {
        *slot = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_EXTRACTVAL,
            &[rel(cur, v_unp_u32), i as u64],
        );
        cur += 1;
    }
    // Extract fouri16 signed lanes and SExt (cast op = 2) to i32
    let mut s16_ext = [0usize; 4];
    for (i, slot) in s16_ext.iter_mut().enumerate() {
        let lane = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_EXTRACTVAL,
            &[rel(cur, v_unp_s16), i as u64],
        );
        cur += 1;
        *slot = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, lane), 1, 2]); // SExt -> i32
        cur += 1;
    }
    // Extract fouri16 unsigned lanes and ZExt (cast op = 1) to i32
    let mut u16_ext = [0usize; 4];
    for (i, slot) in u16_ext.iter_mut().enumerate() {
        let lane = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_EXTRACTVAL,
            &[rel(cur, v_unp_u16), i as u64],
        );
        cur += 1;
        *slot = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, lane), 1, 1]); // ZExt -> i32
        cur += 1;
    }

    // Store words 0..3: (r_d4i, r_d4u, r_pk_t, r_pk_u) at offset 0
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 7),
            rel(cur, c_op_store),
            rel(cur, v_uav),
            rel(cur, 12),
            rel(cur, 12),
            rel(cur, v_d4i),
            rel(cur, v_d4u),
            rel(cur, v_pk_t),
            rel(cur, v_pk_u),
            rel(cur, c_mask15),
        ],
    );
    // Void calls do not advance cur in LLVM bitcode value numbering.
    // Store words 4..7: (r_pk_s, 0, 0, 0) at offset 16
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 7),
            rel(cur, c_op_store),
            rel(cur, v_uav),
            rel(cur, c_off16),
            rel(cur, 12),
            rel(cur, v_pk_s),
            rel(cur, 12),
            rel(cur, 12),
            rel(cur, 12),
            rel(cur, c_mask15),
        ],
    );
    // Store words 8..11: signed fouri32 unpack at offset 32
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 7),
            rel(cur, c_op_store),
            rel(cur, v_uav),
            rel(cur, c_off32),
            rel(cur, 12),
            rel(cur, s32_lanes[0]),
            rel(cur, s32_lanes[1]),
            rel(cur, s32_lanes[2]),
            rel(cur, s32_lanes[3]),
            rel(cur, c_mask15),
        ],
    );
    // Store words 12..15: unsigned fouri32 unpack at offset 48
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 7),
            rel(cur, c_op_store),
            rel(cur, v_uav),
            rel(cur, c_off48),
            rel(cur, 12),
            rel(cur, u32_lanes[0]),
            rel(cur, u32_lanes[1]),
            rel(cur, u32_lanes[2]),
            rel(cur, u32_lanes[3]),
            rel(cur, c_mask15),
        ],
    );
    // Store words 16..19: signed fouri16 unpack (sext -> i32) at offset 64
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 7),
            rel(cur, c_op_store),
            rel(cur, v_uav),
            rel(cur, c_off64),
            rel(cur, 12),
            rel(cur, s16_ext[0]),
            rel(cur, s16_ext[1]),
            rel(cur, s16_ext[2]),
            rel(cur, s16_ext[3]),
            rel(cur, c_mask15),
        ],
    );
    // Store words 20..23: unsigned fouri16 unpack (zext -> i32) at offset 80
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 7),
            rel(cur, c_op_store),
            rel(cur, v_uav),
            rel(cur, c_off80),
            rel(cur, 12),
            rel(cur, u16_ext[0]),
            rel(cur, u16_ext[1]),
            rel(cur, u16_ext[2]),
            rel(cur, u16_ext[3]),
            rel(cur, c_mask15),
        ],
    );
    // Store word 24 (byte offset 96, 16-byte aligned) as r_d2h using rawBufferStore.f32
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 8),
            rel(cur, c_op_store),
            rel(cur, v_uav),
            rel(cur, c_off96),
            rel(cur, 12), // elem_off=0 -> byte 96 (word 24)
            rel(cur, v_d2h),
            rel(cur, c_fzero),
            rel(cur, c_fzero),
            rel(cur, c_fzero),
            rel(cur, c_mode1), // mask = 1 (x lane only)
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Builds a genuine DXIL SM 6.6 `cs_6_6` (`[numthreads(8, 8, 1)]`) compute shader evaluating
/// `derivCoarseX`, `derivCoarseY`, `derivFineX`, and `derivFineY` on the non-linear quad field:
/// `f(x, y) = 3.0 * x + 7.0 * y + 0.5 * ((x & 1) * (y & 1))`.
/// Writes `(dx_c, dy_c, dx_f, dy_f)` per thread to raw UAV `u0` at `(y * 8 + x) * 16`.
fn build_sm66_compute_derivs_cs_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void, 1: i32, 2: f32, 3: i8, 4: i1, 5: dx.types.Handle { i32 }
    // 6: void(), 7: void()*
    // 8: handle createHandle(i32, i8, i32, i32, i1)
    // 9: i32 threadId(i32, i32)
    // 10: f32 deriv(i32, f32)
    // 11: void rawBufferStore.f32(i32, handle, i32, i32, f32, f32, f32, f32, i8)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 2: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 5
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 3, 1, 1, 4]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 9
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 2]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 5, 1, 1, 2, 2, 2, 2, 3]); // 11
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: dx.op.createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: dx.op.threadId.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: dx.op.derivCoarseX.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 4: dx.op.derivCoarseY.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 5: dx.op.derivFineX.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 6: dx.op.derivFineY.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 7: dx.op.rawBufferStore.f32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 9
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 10
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 11
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 12
    w.end_subblock(4, mcb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.threadId.i32"),
        (3, "dx.op.derivCoarseX.f32"),
        (4, "dx.op.derivCoarseY.f32"),
        (5, "dx.op.derivFineX.f32"),
        (6, "dx.op.derivFineY.f32"),
        (7, "dx.op.rawBufferStore.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // md 2: {"cs", 6, 6}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 3
    w.write_unabbrev(4, METADATA_VALUE, &[7, 0]); // md 4: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[1, 9]); // md 5: i32 8
    w.write_unabbrev(4, METADATA_VALUE, &[1, 10]); // md 6: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 11]); // md 7: i32 4
    w.write_unabbrev(4, METADATA_NODE, &[6, 6, 7]); // md 8: !{8, 8, 1}
    w.write_unabbrev(4, METADATA_NODE, &[8, 9]); // md 9: props !{4, !{8, 8, 1}}
    w.write_unabbrev(4, METADATA_NODE, &[5, 4, 0, 0, 10]); // md 10: entry point tuple
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[10]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);

    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    let c_op_handle = 13usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_CREATE_HANDLE))],
    );
    let c_op_tid = 14usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_THREAD_ID))],
    );
    let c_op_dcx = 15usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_DERIV_COARSE_X))],
    );
    let c_op_dcy = 16usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_DERIV_COARSE_Y))],
    );
    let c_op_dfx = 17usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_DERIV_FINE_X))],
    );
    let c_op_dfy = 18usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_DERIV_FINE_Y))],
    );
    let c_op_store = 19usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_RAW_BUFFER_STORE))],
    );
    let c_stride16 = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // f32
    let c_f3 = 21usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(3.0f32.to_bits())]);
    let c_f7 = 22usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(7.0f32.to_bits())]);
    let c_f05 = 23usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let c_uav = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_mask15 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i1
    let c_false = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.end_subblock(4, fcb);

    let mut cur = 27usize;
    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };

    let v_uav = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, c_op_handle),
            rel(cur, c_uav),
            rel(cur, 12),
            rel(cur, 12),
            rel(cur, c_false),
        ],
    );
    cur += 1;

    // tx = threadId(93, 0), ty = threadId(93, 1)
    let v_tx = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 2), rel(cur, c_op_tid), rel(cur, 12)],
    );
    cur += 1;
    let v_ty = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 2), rel(cur, c_op_tid), rel(cur, 10)],
    );
    cur += 1;

    // fx = uitofp tx, fy = uitofp ty
    let v_fx = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, v_tx), 2, 5]);
    cur += 1;
    let v_fy = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, v_ty), 2, 5]);
    cur += 1;

    // xy_odd = (tx & 1) & (ty & 1) -> fxy_odd
    let v_xo = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, v_tx), rel(cur, 10), 10]); // And
    cur += 1;
    let v_yo = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, v_ty), rel(cur, 10), 10]); // And
    cur += 1;
    let v_xyo = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, v_xo), rel(cur, v_yo), 10], // And
    );
    cur += 1;
    let v_fxyo = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, v_xyo), 2, 5]); // UIToFP
    cur += 1;

    // val = 3.0 * fx + 7.0 * fy + 0.5 * fxy_odd
    let v_t1 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, v_fx), rel(cur, c_f3), 2], // FMul
    );
    cur += 1;
    let v_t2 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, v_fy), rel(cur, c_f7), 2], // FMul
    );
    cur += 1;
    let v_t3 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, v_fxyo), rel(cur, c_f05), 2], // FMul
    );
    cur += 1;
    let v_s1 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, v_t1), rel(cur, v_t2), 0], // FAdd
    );
    cur += 1;
    let v_val = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, v_s1), rel(cur, v_t3), 0], // FAdd
    );
    cur += 1;

    let v_dcx = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 3), rel(cur, c_op_dcx), rel(cur, v_val)],
    );
    cur += 1;
    let v_dcy = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 4), rel(cur, c_op_dcy), rel(cur, v_val)],
    );
    cur += 1;
    let v_dfx = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 5), rel(cur, c_op_dfx), rel(cur, v_val)],
    );
    cur += 1;
    let v_dfy = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 6), rel(cur, c_op_dfy), rel(cur, v_val)],
    );
    cur += 1;

    // byte_off = (ty * 8 + tx) * 16
    let v_row = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, v_ty), rel(cur, 9), 2]); // Mul
    cur += 1;
    let v_idx = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, v_row), rel(cur, v_tx), 0], // Add
    );
    cur += 1;
    let v_off = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, v_idx), rel(cur, c_stride16), 2], // Mul
    );
    cur += 1;

    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 7),
            rel(cur, c_op_store),
            rel(cur, v_uav),
            rel(cur, v_off),
            rel(cur, 12),
            rel(cur, v_dcx),
            rel(cur, v_dcy),
            rel(cur, v_dfx),
            rel(cur, v_dfy),
            rel(cur, c_mask15),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Simple compute shader reading a constant from CBV `b0` (fed via inline constants chunk)
/// and writing `(frame_tag, tid, frame_tag ^ 0x5A5A_0000, tid * 3)` to raw UAV `u0`.
fn build_sm66_ring_stress_cs_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // 0: void, 1: i32, 2: i8, 3: i1, 4: Handle{i32}, 5: CBufRet.i32{i32,i32,i32,i32}
    // 6: void(), 7: void()*
    // 8: createHandle, 9: threadId, 10: cbufferLoadLegacy, 11: rawBufferStore
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 4
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.CBufRet.i32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 5
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 2, 1, 1, 3]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 9
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 4, 1]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 2]); // 11
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: threadId
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: cbufferLoadLegacy
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4: rawBufferStore

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 7
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 8
    w.end_subblock(4, mcb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.threadId.i32"),
        (3, "dx.op.cbufferLoadLegacy.i32"),
        (4, "dx.op.rawBufferStore.i32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 5]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // md 2
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 3
    w.write_unabbrev(4, METADATA_VALUE, &[7, 0]); // md 4
    w.write_unabbrev(4, METADATA_VALUE, &[1, 6]); // md 5: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // md 6: i32 4
    w.write_unabbrev(4, METADATA_NODE, &[7, 6, 6]); // md 7: !{4, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[7, 8]); // md 8
    w.write_unabbrev(4, METADATA_NODE, &[5, 4, 0, 0, 9]); // md 9
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[9]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);

    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    let c_op_handle = 9usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_CREATE_HANDLE))],
    );
    let c_op_tid = 10usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_THREAD_ID))],
    );
    let c_op_cb = 11usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(59)]); // CBufferLoadLegacy
    let c_op_store = 12usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(DXOP_RAW_BUFFER_STORE))],
    );
    let c_stride16 = 13usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]);
    let c_xor_k = 14usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0x5A5A_0000)]);
    let c_mul3 = 15usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i8
    let c_uav = 16usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_cbv = 17usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_mask15 = 18usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    let c_false = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.end_subblock(4, fcb);

    let mut cur = 20usize;
    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };

    let v_uav = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, c_op_handle),
            rel(cur, c_uav),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, c_false),
        ],
    );
    cur += 1;
    let v_cbv = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, c_op_handle),
            rel(cur, c_cbv),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, c_false),
        ],
    );
    cur += 1;
    let v_tid = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 2), rel(cur, c_op_tid), rel(cur, 8)],
    );
    cur += 1;
    let v_cb = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, c_op_cb),
            rel(cur, v_cbv),
            rel(cur, 8),
        ],
    );
    cur += 1;
    let v_tag = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, v_cb), 0]);
    cur += 1;
    let v_xor = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, v_tag), rel(cur, c_xor_k), 12], // Xor
    );
    cur += 1;
    let v_t3 = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, v_tid), rel(cur, c_mul3), 2], // Mul
    );
    cur += 1;
    let v_off = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, v_tid), rel(cur, c_stride16), 2], // Mul
    );
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 4),
            rel(cur, c_op_store),
            rel(cur, v_uav),
            rel(cur, v_off),
            rel(cur, 8),
            rel(cur, v_tag),
            rel(cur, v_tid),
            rel(cur, v_xor),
            rel(cur, v_t3),
            rel(cur, c_mask15),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

struct SpvBuilder {
    next_id: u32,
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
            next_id: 1,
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
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(buf: &mut Vec<u32>, op: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        buf.push((wc << 16) | u32::from(op));
        buf.extend_from_slice(operands);
    }

    fn finish(self) -> Vec<u32> {
        let mut out = vec![SPV_MAGIC, SPV_VERSION_1_5, 0, self.next_id, 0];
        out.extend_from_slice(&self.caps);
        Self::emit(&mut out, 14, &[0, 1]); // Logical GLSL450
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.exec_modes);
        out.extend_from_slice(&self.decorations);
        out.extend_from_slice(&self.types);
        out.extend_from_slice(&self.globals);
        out.extend_from_slice(&self.body);
        out
    }
}

fn build_fullscreen_pos_vs_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
    let t_void = b.alloc();
    let t_fn = b.alloc();
    let t_f32 = b.alloc();
    let t_v3f = b.alloc();
    let t_v4f = b.alloc();
    let t_p_in_v3f = b.alloc();
    let t_p_out_v4f = b.alloc();
    let c_one = b.alloc();
    let v_in = b.alloc();
    let v_out = b.alloc();
    let fn_main = b.alloc();
    let lbl = b.alloc();
    let loaded = b.alloc();
    let x = b.alloc();
    let y = b.alloc();
    let z = b.alloc();
    let pos4 = b.alloc();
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
    SpvBuilder::emit(&mut b.types, 23, &[t_v3f, t_f32, 3]);
    SpvBuilder::emit(&mut b.types, 23, &[t_v4f, t_f32, 4]);
    SpvBuilder::emit(&mut b.types, 32, &[t_p_in_v3f, SC_INPUT, t_v3f]);
    SpvBuilder::emit(&mut b.types, 32, &[t_p_out_v4f, SC_OUTPUT, t_v4f]);
    SpvBuilder::emit(&mut b.types, 43, &[t_f32, c_one, 1.0f32.to_bits()]);
    SpvBuilder::emit(&mut b.globals, 59, &[t_p_in_v3f, v_in, SC_INPUT]);
    SpvBuilder::emit(&mut b.globals, 59, &[t_p_out_v4f, v_out, SC_OUTPUT]);
    SpvBuilder::emit(&mut b.body, 54, &[t_void, fn_main, 0, t_fn]);
    SpvBuilder::emit(&mut b.body, 248, &[lbl]);
    SpvBuilder::emit(&mut b.body, 61, &[t_v3f, loaded, v_in]);
    SpvBuilder::emit(&mut b.body, 81, &[t_f32, x, loaded, 0]);
    SpvBuilder::emit(&mut b.body, 81, &[t_f32, y, loaded, 1]);
    SpvBuilder::emit(&mut b.body, 81, &[t_f32, z, loaded, 2]);
    SpvBuilder::emit(&mut b.body, 80, &[t_v4f, pos4, x, y, z, c_one]);
    SpvBuilder::emit(&mut b.body, 62, &[v_out, pos4]);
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
    let t_p_out = b.alloc();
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
    SpvBuilder::emit(&mut b.types, 32, &[t_p_out, SC_OUTPUT, t_v4f]);
    SpvBuilder::emit(&mut b.types, 43, &[t_f32, c_r, rgba[0].to_bits()]);
    SpvBuilder::emit(&mut b.types, 43, &[t_f32, c_g, rgba[1].to_bits()]);
    SpvBuilder::emit(&mut b.types, 43, &[t_f32, c_b, rgba[2].to_bits()]);
    SpvBuilder::emit(&mut b.types, 43, &[t_f32, c_a, rgba[3].to_bits()]);
    SpvBuilder::emit(&mut b.types, 44, &[t_v4f, c_col, c_r, c_g, c_b, c_a]);
    SpvBuilder::emit(&mut b.globals, 59, &[t_p_out, v_out, SC_OUTPUT]);
    SpvBuilder::emit(&mut b.body, 54, &[t_void, fn_main, 0, t_fn]);
    SpvBuilder::emit(&mut b.body, 248, &[lbl]);
    SpvBuilder::emit(&mut b.body, 62, &[v_out, c_col]);
    SpvBuilder::emit(&mut b.body, 253, &[]);
    SpvBuilder::emit(&mut b.body, 56, &[]);
    b.finish()
}

fn basic_gfx_pso(id: u64, vs_spirv: Vec<u32>, ps_spirv: Vec<u32>) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings: Vec::new(),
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
        fill_mode: 3,
        cull_mode: 1,
        front_ccw: true,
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
    }
}

#[test]
fn live_lavapipe_dp4a_dot2_half_pack4x8_unpack4x8_dxil_sm66_bit_exact() {
    let Some(mut exec) = open_exec_or_skip() else {
        return;
    };
    let dxbc = build_sm66_dp4a_pack4x8_cs_dxbc();
    let (kind, compiled, _) = compile_shader_container_to_spirv(
        &dxbc,
        "entry311_dp4a_cs",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile SM 6.6 dp4a/pack4x8 DXIL");
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);
    let words = compiled.spirv.words;
    let bindings = compiled.bindings;
    let wg = compiled.workgroup_size;
    assert_eq!(wg, [1, 1, 1]);
    assert!(bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::StructuredUav && b.register == 0));

    let uav_slot = bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::StructuredUav && b.register == 0)
        .expect("u0 binding")
        .spirv_binding;
    let out_bytes = 112usize; // 28 u32 words
    let res = vec![D3d12ExecResourceSpec {
        id: 1,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: out_bytes as u64,
            is_upload: false,
            is_readback: true,
        },
        placed_heap: None,
    }];
    let pso = D3d12ExecComputePsoSpec {
        id: 1,
        cs_spirv: words,
        bindings: to_exec_bindings(&bindings),
    };
    let cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: 1,
        bindings: vec![D3d12ExecBoundSlot {
            spirv_binding: uav_slot,
            kind: 4,
            stages: 0x20,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 1,
                offset: 0,
                size: out_bytes as u64,
            },
        }],
        x: 1,
        y: 1,
        z: 1,
    }];
    let out = exec
        .execute_batch(&res, &[], &[(1, out_bytes)], &[], &[pso], &cmds, None)
        .expect("execute SM 6.6 dp4a/pack4x8 on Lavapipe");
    let data = &out.readback_buffers[0].1;

    // Dot4AddI8Packed(-10, 0x80FF7F01, 0x01FE0280):
    //  -10 + (1*-128) + (127*2) + (-1*-2) + (-128*1) = -10 (0xFFFF_FFF6)
    assert_eq!(read_u32_le(data, 0), (-10i32) as u32, "Dot4AddI8Packed");
    // Dot4AddU8Packed(-10u32, 0x80FF7F01, 0x01FE0280):
    //  0xFFFF_FFF6 + (1*128 + 127*2 + 255*254 + 128*1) = 0xFFFF_FFF6 + 65280 = 65270
    assert_eq!(read_u32_le(data, 1), 65_270u32, "Dot4AddU8Packed");
    // Pack4x8 Trunc(-16, 300, -200, 127) -> bytes F0, 2C, 38, 7F
    assert_eq!(read_u32_le(data, 2), 0x7F38_2CF0u32, "Pack4x8 Trunc");
    // Pack4x8 UClamp(-16, 300, -200, 127) -> [0, 255, 0, 127]
    assert_eq!(read_u32_le(data, 3), 0x7F00_FF00u32, "Pack4x8 UClamp");
    // Pack4x8 SClamp(-16, 300, -200, 127) -> [-16 (F0), 127 (7F), -128 (80), 127 (7F)]
    assert_eq!(read_u32_le(data, 4), 0x7F80_7FF0u32, "Pack4x8 SClamp");
    // Dot2AddHalf(0.25f, 1.5h, -2.0h, 1.0h, 1.5h) = 0.25 + 1.5 - 3.0 = -1.25f
    assert_eq!(
        read_u32_le(data, 24),
        (-1.25f32).to_bits(),
        "Dot2AddHalf bit-exact"
    );
    // Unpack4x8 Signed fouri32(0x7F80_7FF0) = [-16, 127, -128, 127]
    assert_eq!(read_u32_le(data, 8), (-16i32) as u32, "Unpack4x8 S32.x");
    assert_eq!(read_u32_le(data, 9), 127u32, "Unpack4x8 S32.y");
    assert_eq!(read_u32_le(data, 10), (-128i32) as u32, "Unpack4x8 S32.z");
    assert_eq!(read_u32_le(data, 11), 127u32, "Unpack4x8 S32.w");
    // Unpack4x8 Unsigned fouri32(0x7F80_7FF0) = [240, 127, 128, 127]
    assert_eq!(read_u32_le(data, 12), 240u32, "Unpack4x8 U32.x");
    assert_eq!(read_u32_le(data, 13), 127u32, "Unpack4x8 U32.y");
    assert_eq!(read_u32_le(data, 14), 128u32, "Unpack4x8 U32.z");
    assert_eq!(read_u32_le(data, 15), 127u32, "Unpack4x8 U32.w");
    // Unpack4x8 Signed fouri16(0x7F80_7FF0) sext->i32 = [-16, 127, -128, 127]
    assert_eq!(read_u32_le(data, 16), (-16i32) as u32, "Unpack4x8 S16.x");
    assert_eq!(read_u32_le(data, 17), 127u32, "Unpack4x8 S16.y");
    assert_eq!(read_u32_le(data, 18), (-128i32) as u32, "Unpack4x8 S16.z");
    assert_eq!(read_u32_le(data, 19), 127u32, "Unpack4x8 S16.w");
    // Unpack4x8 Unsigned fouri16(0x7F80_7FF0) zext->i32 = [240, 127, 128, 127]
    assert_eq!(read_u32_le(data, 20), 240u32, "Unpack4x8 U16.x");
    assert_eq!(read_u32_le(data, 21), 127u32, "Unpack4x8 U16.y");
    assert_eq!(read_u32_le(data, 22), 128u32, "Unpack4x8 U16.z");
    assert_eq!(read_u32_le(data, 23), 127u32, "Unpack4x8 U16.w");
}

#[test]
fn live_lavapipe_compute_shader_derivatives_dxil_sm66() {
    let Some(mut exec) = open_exec_or_skip() else {
        return;
    };
    let quads = exec.vk_device().supports_compute_shader_derivatives_quads();
    let linear = exec
        .vk_device()
        .supports_compute_shader_derivatives_linear();
    eprintln!(
        "adapter={} compute_derivs_quads={quads} compute_derivs_linear={linear}",
        exec.vk_device().adapter_info().device_name
    );
    if !quads {
        eprintln!(
            "SKIP: adapter `{}` does not advertise VK_KHR_compute_shader_derivatives (computeDerivativeGroupQuads)",
            exec.vk_device().adapter_info().device_name
        );
        return;
    }

    let dxbc = build_sm66_compute_derivs_cs_dxbc();
    let (kind, compiled, _) = compile_shader_container_to_spirv(
        &dxbc,
        "entry311_compute_derivs_cs",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile SM 6.6 compute derivatives DXIL");
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);
    let words = compiled.spirv.words;
    let bindings = compiled.bindings;
    let wg = compiled.workgroup_size;
    assert_eq!(wg, [8, 8, 1]);

    let uav_slot = bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::StructuredUav && b.register == 0)
        .expect("u0 binding")
        .spirv_binding;
    let out_bytes = 64 * 16;
    let res = vec![D3d12ExecResourceSpec {
        id: 10,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: out_bytes as u64,
            is_upload: false,
            is_readback: true,
        },
        placed_heap: None,
    }];
    let pso = D3d12ExecComputePsoSpec {
        id: 10,
        cs_spirv: words,
        bindings: to_exec_bindings(&bindings),
    };
    let cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: 10,
        bindings: vec![D3d12ExecBoundSlot {
            spirv_binding: uav_slot,
            kind: 4,
            stages: 0x20,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 10,
                offset: 0,
                size: out_bytes as u64,
            },
        }],
        x: 1,
        y: 1,
        z: 1,
    }];
    let out = exec
        .execute_batch(&res, &[], &[(10, out_bytes)], &[], &[pso], &cmds, None)
        .expect("execute SM 6.6 compute shader derivatives on Lavapipe");
    let data = &out.readback_buffers[0].1;

    // f(x, y) = 3*x + 7*y + 0.5*(x&1)*(y&1)
    // On every 2x2 quad:
    //  - top row dFdx = 3.0, bottom row dFdx_fine = 3.5 / dFdx_coarse = 3.0
    //  - left col dFdy = 7.0, right col dFdy_fine = 7.5 / dFdy_coarse = 7.0
    for y in 0..8usize {
        for x in 0..8usize {
            let base = (y * 8 + x) * 4;
            let dcx = read_f32_le(data, base);
            let dcy = read_f32_le(data, base + 1);
            let dfx = read_f32_le(data, base + 2);
            let dfy = read_f32_le(data, base + 3);
            if (y & 1) == 0 {
                assert_eq!(dcx, 3.0, "({x},{y}) dcx");
                assert_eq!(dfx, 3.0, "({x},{y}) dfx");
            } else {
                assert!(dcx == 3.0 || dcx == 3.5, "({x},{y}) unexpected dcx={dcx}");
                assert!(dfx == 3.0 || dfx == 3.5, "({x},{y}) unexpected dfx={dfx}");
            }
            if (x & 1) == 0 {
                assert_eq!(dcy, 7.0, "({x},{y}) dcy");
                assert_eq!(dfy, 7.0, "({x},{y}) dfy");
            } else {
                assert!(dcy == 7.0 || dcy == 7.5, "({x},{y}) unexpected dcy={dcy}");
                assert!(dfy == 7.0 || dfy == 7.5, "({x},{y}) unexpected dfy={dfy}");
            }
        }
    }
}

#[test]
fn live_lavapipe_multi_frame_ring_60_frame_stress_zero_leaks() {
    let Some(mut exec) = open_exec_or_skip() else {
        return;
    };
    const FRAMES: u64 = 60;
    const IN_FLIGHT: u64 = 3;
    const FENCE_ID: u64 = 9001;
    const W: usize = 32;
    const H: usize = 32;

    exec.create_fence(FENCE_ID, 0).expect("create ring fence");

    let dxbc = build_sm66_ring_stress_cs_dxbc();
    let (_, compiled, _) = compile_shader_container_to_spirv(
        &dxbc,
        "entry311_ring_cs",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile ring stress CS");
    let cs_words = compiled.spirv.words;
    let cs_bindings = compiled.bindings;
    let cbv_slot = cs_bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::ConstantBuffer && b.register == 0)
        .expect("b0 binding")
        .spirv_binding;
    let uav_slot = cs_bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::StructuredUav && b.register == 0)
        .expect("u0 binding")
        .spirv_binding;
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 50,
        cs_spirv: cs_words,
        bindings: to_exec_bindings(&cs_bindings),
    };

    let verts: [[f32; 3]; 6] = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let mut vb_bytes = Vec::with_capacity(6 * 12);
    for v in &verts {
        for c in v {
            vb_bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    let gfx_pso = basic_gfx_pso(
        51,
        build_fullscreen_pos_vs_spirv(),
        build_solid_color_ps_spirv([0.2, 0.6, 0.9, 1.0]),
    );

    let persistent_res = vec![
        D3d12ExecResourceSpec {
            id: 100,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 101,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W as u32,
                height: H as u32,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
    ];
    exec.execute_batch(
        &persistent_res,
        &[(100, &vb_bytes)],
        &[],
        &[gfx_pso],
        &[cmp_pso],
        &[],
        None,
    )
    .expect("bootstrap persistent stress resources");

    let mut sentinel_bufs = [0u64; 3];
    for frame in 1..=FRAMES {
        if frame > IN_FLIGHT {
            exec.fence_wait_cpu(FENCE_ID, frame - IN_FLIGHT)
                .expect("wait ring slot fence");
        }
        let uav_id = 1000 + frame;
        let frame_tag = (0x1000_u32).wrapping_add(frame as u32);
        let frame_res = vec![D3d12ExecResourceSpec {
            id: uav_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        }];
        let cmds = vec![
            D3d12ExecCommand::Dispatch {
                pso_id: 50,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: cbv_slot,
                        kind: 0,
                        stages: 0x20,
                        payload: D3d12ExecResolvedBinding::InlineConstants {
                            words: vec![frame_tag, 0, 0, 0],
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: uav_slot,
                        kind: 4,
                        stages: 0x20,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: uav_id,
                            offset: 0,
                            size: 64,
                        },
                    },
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 101,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(101, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(100, 0, 12)],
            },
            D3d12ExecCommand::ExecuteBundle(vec![D3d12ExecCommand::DrawInstanced {
                pso_id: 51,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }]),
        ];
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &frame_res,
            &[],
            &[],
            &[],
            &[],
            &cmds,
            &[],
            &[(FENCE_ID, frame)],
            false,
            None,
        )
        .expect("submit ring frame");

        if frame == 1 {
            sentinel_bufs[0] = uav_id;
        } else if frame == 30 {
            sentinel_bufs[1] = uav_id;
        } else if frame == FRAMES {
            sentinel_bufs[2] = uav_id;
        } else {
            // Exercise deferred in-flight resource retirement while frame is still queued.
            exec.destroy_resource(uav_id);
        }
    }

    exec.fence_wait_cpu(FENCE_ID, FRAMES)
        .expect("wait final ring frame");
    exec.wait_all_pending_submissions()
        .expect("drain pending submissions");

    // Verify sentinel frames were not clobbered across ring reuse.
    for (idx, (frame, res_id)) in [
        (1u32, sentinel_bufs[0]),
        (30, sentinel_bufs[1]),
        (60, sentinel_bufs[2]),
    ]
    .into_iter()
    .enumerate()
    {
        let rb = exec
            .execute_batch(&[], &[], &[(res_id, 64)], &[], &[], &[], None)
            .expect("readback sentinel");
        let data = &rb.readback_buffers[0].1;
        let expected_tag = 0x1000_u32 + frame;
        for tid in 0..4u32 {
            let base = (tid as usize) * 4;
            assert_eq!(
                read_u32_le(data, base),
                expected_tag,
                "sentinel {idx} frame={frame} tid={tid} tag"
            );
            assert_eq!(read_u32_le(data, base + 1), tid, "tid");
            assert_eq!(
                read_u32_le(data, base + 2),
                expected_tag ^ 0x5A5A_0000,
                "xor"
            );
            assert_eq!(read_u32_le(data, base + 3), tid * 3, "tid*3");
        }
        exec.destroy_resource(res_id);
    }
    exec.destroy_resource(100);
    exec.destroy_resource(101);
    exec.wait_all_pending_submissions()
        .expect("drain after destroying sentinels");
    exec.destroy_fence(FENCE_ID);

    let st = exec.ring_retirement_stats();
    assert_eq!(st.pending_submits, 0, "pending_submits leak: {st:?}");
    assert_eq!(
        st.deferred_shared_submits, 0,
        "deferred_shared_submits leak: {st:?}"
    );
    assert_eq!(
        st.pending_res_destroys, 0,
        "pending_res_destroys leak: {st:?}"
    );
    assert_eq!(
        st.pending_slab_retires, 0,
        "pending_slab_retires leak: {st:?}"
    );
    assert_eq!(
        st.inline_ubo_active_chunks, 0,
        "inline_ubo_active_chunks leak: {st:?}"
    );
    assert!(
        st.inline_ubo_free_chunks <= 16,
        "inline_ubo_free_chunks unbounded: {st:?}"
    );
    assert_eq!(st.inline_ubo_bufs, 0, "inline_ubo_bufs leak: {st:?}");
    assert_eq!(st.active_slab_count, 0, "active_slab_count leak: {st:?}");
    assert_eq!(
        st.resident_slab_bytes, 0,
        "resident_slab_bytes leak: {st:?}"
    );
}

#[test]
fn live_lavapipe_rapid_swapchain_resize_and_0x0_recovery() {
    let dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("SKIP: VulkanDevice unavailable ({e})");
            return;
        }
    };
    let mut sc = LiveVkSwapchain::create(
        &dev,
        &LiveSwapchainConfig {
            target: SwapchainSurfaceTarget::ManagedOsOrHeadless {
                title: "entry311-swapchain-stress".to_owned(),
                force_headless: true,
            },
            width: 320,
            height: 240,
            buffer_count: 3,
            preferred_present_mode: PresentMode::Fifo,
        },
    )
    .expect("create headless LiveVkSwapchain");

    let sequence = [
        (640, 480),
        (0, 0),
        (0, 0),
        (1280, 720),
        (1, 1),
        (800, 600),
        (0, 0),
        (256, 256),
        (512, 384),
    ];
    for &(w, h) in &sequence {
        let _ = sc.resize(&dev, w, h).expect("swapchain resize");
        let (outcome, cap) = sc
            .present_vk_image(&dev, None, w > 0 && h > 0)
            .expect("present after resize");
        if w == 0 || h == 0 {
            assert_eq!(outcome, SwapchainPresentOutcome::Minimized);
            assert!(cap.is_none());
            assert!(sc.metrics().is_minimized);
        } else {
            assert_eq!(outcome, SwapchainPresentOutcome::Presented);
            let (_, cw, ch) = cap.expect("captured rgba8 frame");
            assert_eq!((cw, ch), (w, h));
            assert!(!sc.metrics().is_minimized);
        }
    }
    let m = sc.metrics();
    assert_eq!((m.width, m.height), (512, 384));
    assert_eq!(m.zero_extent_resize_survivals, 3);
    assert!(m.swapchain_recreate_count >= 6);
    sc.destroy();
}
