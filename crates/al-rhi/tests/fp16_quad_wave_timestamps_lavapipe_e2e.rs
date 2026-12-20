//! Live Mesa Lavapipe E2E verification for Entry #302:
//! 1. Vulkan 1.1/1.2 16-bit arithmetic & storage capabilities (`shaderFloat16`, `shaderInt16`,
//!    `storageBuffer16BitAccess`, `uniformAndStorageBuffer16BitAccess`) and subgroup capabilities
//!    (`subgroupSize`, `supportedStages`, `supportedOperations`, quad + arithmetic bits)
//! 2. Real DXIL SM 6.2 `f16`/`i16` compute shader compiled through `al-shader` executing live on
//!    Lavapipe with exact 16-bit rounding and wraparound readback
//! 3. Real DXIL SM 6.6 quad & wave compute shader (`QuadReadAcrossX/Y/Diagonal`,
//!    `WaveActiveAllEqual`, `WavePrefixSum`) compiled through `al-shader` executing live on
//!    Lavapipe with exact per-lane readback
//! 4. Hardware `VK_QUERY_TYPE_TIMESTAMP` (`vkCmdWriteTimestamp` / `vkCmdWriteTimestamp2` +
//!    `ResolveQueryData` + `timestampPeriod` / `GetTimestampFrequency`) bracketing live compute
//!    and graphics dispatches (both host-resolved and GPU device-local `vkCmdCopyQueryPoolResults`)
//!
//! Every live Vulkan test gracefully skips when no Vulkan ICD is present or when the active
//! adapter lacks an optional feature (so headless CI stays green).

use al_rhi::d3d12_vk_exec::{
    compile_shader_container_to_spirv, ticks_to_ms, ticks_to_ns, D3d12ExecBoundSlot,
    D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12ShaderContainerKind, D3d12VkExecutor, D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
    D3D12_QUERY_TYPE_TIMESTAMP,
};
use al_rhi::vulkan::{
    VulkanDevice, VK_SUBGROUP_FEATURE_ARITHMETIC_BIT, VK_SUBGROUP_FEATURE_QUAD_BIT,
};
use al_shader::{
    build_dxbc_container, wrap_bitcode_as_dxil_chunk, BitcodeWriter, DxbcBindingKind,
    DxbcProgramStage, DxbcSpirvBinding, WaveTarget,
};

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
const TYPE_CODE_HALF: u32 = 10;
const TYPE_CODE_STRUCT_ANON: u32 = 18;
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
const FUNC_CODE_INST_SELECT: u32 = 29;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CALL: u32 = 34;

// SPIR-V capability constants for validating compiled output.
const OP_CAPABILITY: u16 = 17;
const CAP_FLOAT16: u32 = 9;
const CAP_INT16: u32 = 22;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;

// Minimal SPIR-V builder for the graphics timestamp pass.
const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_5: u32 = 0x0001_0500;
const CAP_SHADER: u32 = 1;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4434;
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2;
const SC_OUTPUT: u32 = 3;
const SC_STORAGE_BUFFER: u32 = 12;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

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

fn spirv_has_capability(words: &[u32], cap: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_CAPABILITY && wc >= 2 && words[i + 1] == cap {
            return true;
        }
        i += wc;
    }
    false
}

/// Software IEEE-754 binary32 -> binary16 (round-to-nearest-even) reference helper.
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = 14 - half_exp;
        let round_bit = 1u32 << (shift - 1);
        let sticky = (mant & (round_bit - 1)) != 0;
        let mut h_mant = mant >> shift;
        if (mant & round_bit) != 0 && (sticky || (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | (h_mant as u16);
    }
    let round_bit = 0x0000_1000u32;
    let sticky = (frac & (round_bit - 1)) != 0;
    let mut h_mant = frac >> 13;
    let mut h_exp = half_exp as u16;
    if (frac & round_bit) != 0 && (sticky || (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | (h_exp << 10) | (h_mant as u16)
}

/// Software IEEE-754 binary16 -> binary32 reference helper.
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = (u32::from(h) & 0x8000) << 16;
    let exp = (u32::from(h) >> 10) & 0x1F;
    let frac = u32::from(h) & 0x03FF;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    let f_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | f_exp | (frac << 13))
}

/// Builds a real DXIL SM 6.2 Compute Shader (`[numthreads(8, 1, 1)]`) exercising native `f16`
/// (`half`) and `i16` arithmetic, casts, and bitcasts with live buffer I/O:
/// - Reads 4 `u32`s per thread from SRV `t0` (`a_f32_bits, b_f32_bits, x_i32, y_i32`)
/// - Computes in native `f16`: `hf = (half(a) + half(b)) * 1.5h`, outputs `fpext(hf)` bits and
///   `zext(bitcast(hf -> i16))`
/// - Computes in native `i16`: `sum16 = trunc(x) + trunc(y)`, `q16 = udiv(sum16, 3u16)`,
///   outputs `sext(sum16)` and `zext(q16)`
/// - Stores `(hf_f32_bits, hf_raw_u16, sum16_sext, q16_zext)` into UAV `u0`
fn build_sm62_f16_i16_cs_dxbc() -> Vec<u8> {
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
    // 2: i1
    // 3: i8
    // 4: f32
    // 5: half (f16)
    // 6: i16
    // 7: %dx.types.Handle
    // 8: %dx.types.ResRet.i32 = { i32, i32, i32, i32, i32 }
    // 9: void ()
    // 10: void ()*
    // 11: i32 (i32, i32)                                  [threadId]
    // 12: Handle (i32, i8, i32, i32, i1)                  [createHandle]
    // 13: ResRet.i32 (i32, Handle, i32, i32, i8, i32)     [rawBufferLoad.i32]
    // 14: void (i32, Handle, i32, i32, i32, i32, i32, i32, i8) [rawBufferStore.i32]
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 4: f32
    w.write_unabbrev(4, TYPE_CODE_HALF, &[]); // 5: half (f16)
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[16]); // 6: i16
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 7
    w.write_unabbrev(4, TYPE_CODE_STRUCT_ANON, &[0, 1, 1, 1, 1, 1]); // 8: ResRet.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 9
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[9, 0]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 11
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 1, 3, 1, 1, 2]); // 12
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 1, 7, 1, 1, 3, 1]); // 13
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 7, 1, 1, 1, 1, 1, 1, 3]); // 14
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 1: dx.op.threadId.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 2: dx.op.createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 3: dx.op.rawBufferLoad.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 4: dx.op.rawBufferStore.i32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 5: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 6: i32 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 7: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 8: i32 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 9: i32 8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 10: i32 4
    w.end_subblock(4, mcb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.threadId.i32"),
        (2, "dx.op.createHandle"),
        (3, "dx.op.rawBufferLoad.i32"),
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
    w.write_unabbrev(4, METADATA_VALUE, &[1, 6]); // md 2: i32 2
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: {"cs", 6, 2}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 4
    w.write_unabbrev(4, METADATA_VALUE, &[10, 0]); // md 5: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // md 6: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 9]); // md 7: i32 8
    w.write_unabbrev(4, METADATA_VALUE, &[1, 10]); // md 8: i32 4
    w.write_unabbrev(4, METADATA_NODE, &[8, 7, 7]); // md 9: !{8, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[9, 10]); // md 10: props !{4, !{8, 1, 1}}
    w.write_unabbrev(4, METADATA_NODE, &[6, 5, 0, 0, 11]); // md 11: entry point tuple
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[11]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 11: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(93)]); // 12: THREAD_ID
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(139)]); // 13: RAW_BUFFER_LOAD
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 14: RAW_BUFFER_STORE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 15: stride 16 bytes
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 16: i8 0 (SRV class)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 17: i8 1 (UAV class)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]); // 18: i8 15 (mask 0xF)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 19: i1 0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[5]); // half (f16)
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0x3E00]); // 20: 1.5h
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]); // i16
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 21: i16 3
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // 22: srv = createHandle(57, SRV=0, 0, 0, false)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(22, 2),
            rel(22, 11),
            rel(22, 16),
            rel(22, 7),
            rel(22, 7),
            rel(22, 19),
        ],
    );
    // 23: uav = createHandle(57, UAV=1, 0, 0, false)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(23, 2),
            rel(23, 11),
            rel(23, 17),
            rel(23, 7),
            rel(23, 7),
            rel(23, 19),
        ],
    );
    // 24: tid = threadId(93, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(24, 1), rel(24, 12), rel(24, 7)],
    );
    // 25: byte_off = mul(tid, 16)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(25, 24), rel(25, 15), 2]);
    // 26: ret = rawBufferLoad.i32(139, srv, byte_off, 0, mask=15, align=4)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(26, 3),
            rel(26, 13),
            rel(26, 22),
            rel(26, 25),
            rel(26, 7),
            rel(26, 18),
            rel(26, 10),
        ],
    );
    // 27..30: extractval a_bits, b_bits, x_i32, y_i32
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(27, 26), 0]); // 27: a_bits
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(28, 26), 1]); // 28: b_bits
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(29, 26), 2]); // 29: x_i32
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(30, 26), 3]); // 30: y_i32

    // Cast op codes (LLVM 3.7): 0=trunc, 1=zext, 2=sext, 7=fptrunc, 8=fpext, 11=bitcast
    // 31: a_f32 = bitcast i32(27) -> f32(4)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(31, 27), 4, 11]);
    // 32: b_f32 = bitcast i32(28) -> f32(4)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(32, 28), 4, 11]);
    // 33: a_h = fptrunc f32(31) -> half(5)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(33, 31), 5, 7]);
    // 34: b_h = fptrunc f32(32) -> half(5)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(34, 32), 5, 7]);
    // 35: sum_h = fadd half(33), half(34)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(35, 33), rel(35, 34), 0]);
    // 36: out_h = fmul half(35), half(20=1.5h)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(36, 35), rel(36, 20), 2]);
    // 37: out_f32 = fpext half(36) -> f32(4)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(37, 36), 4, 8]);
    // 38: out_f32_bits = bitcast f32(37) -> i32(1)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(38, 37), 1, 11]);
    // 39: out_h_i16 = bitcast half(36) -> i16(6)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(39, 36), 6, 11]);
    // 40: out_h_raw_u16 = zext i16(39) -> i32(1)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(40, 39), 1, 1]);

    // 41: x_16 = trunc i32(29) -> i16(6)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(41, 29), 6, 0]);
    // 42: y_16 = trunc i32(30) -> i16(6)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(42, 30), 6, 0]);
    // 43: sum_16 = add i16(41), i16(42) (wraps at 16 bits!)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(43, 41), rel(43, 42), 0]);
    // 44: q_16 = udiv i16(43), i16(21=3) (unsigned 16-bit divide!)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(44, 43), rel(44, 21), 3]);
    // 45: sum_sext = sext i16(43) -> i32(1)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(45, 43), 1, 2]);
    // 46: q_zext = zext i16(44) -> i32(1)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(46, 44), 1, 1]);

    // Void Inst: rawBufferStore.i32(140, uav, byte_off, 0, out_f32_bits, out_h_raw_u16, sum_sext, q_zext, mask=15)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(47, 4),
            rel(47, 14),
            rel(47, 23),
            rel(47, 25),
            rel(47, 7),
            rel(47, 38),
            rel(47, 40),
            rel(47, 45),
            rel(47, 46),
            rel(47, 18),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 2, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Builds a real DXIL SM 6.6 Compute Shader (`[numthreads(32, 1, 1)]`) calling:
/// - `dx.op.quadOp.i32` (`QuadReadAcrossX` = 0, `QuadReadAcrossY` = 1, `QuadReadAcrossDiagonal` = 2)
/// - `dx.op.waveActiveAllEqual.i32` (both uniform constant and lane-varying `lane_idx`)
/// - `dx.op.wavePrefixOp.i32` (`Sum`)
/// - `dx.op.waveGetLaneIndex` / `dx.op.waveGetLaneCount`
///
/// Writes 8 `u32` words (32 bytes) per thread to UAV `u0`:
/// `[quad_x, quad_y, quad_d, prefix_sum, all_eq_const, all_eq_lane, lane_idx, lane_cnt]`
fn build_sm66_quad_wave_cs_dxbc() -> Vec<u8> {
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
    // 2: i1
    // 3: i8
    // 4: %dx.types.Handle
    // 5: void ()
    // 6: void ()*
    // 7: i32 (i32, i32)                                  [threadId]
    // 8: i32 (i32)                                       [waveGetLaneIndex / waveGetLaneCount]
    // 9: i32 (i32, i32, i8, i8)                          [wavePrefixOp]
    // 10: i1 (i32, i32)                                  [waveActiveAllEqual]
    // 11: i32 (i32, i32, i8)                             [quadOp]
    // 12: Handle (i32, i8, i32, i32, i1)                 [createHandle]
    // 13: void (i32, Handle, i32, i32, i32, i32, i32, i32, i8) [rawBufferStore.i32]
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[14]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 4
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[5, 0]); // 6
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 3, 3]); // 9
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 1]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 3]); // 11
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 3, 1, 1, 2]); // 12
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 3]); // 13
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 1: dx.op.threadId.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 2: dx.op.waveGetLaneIndex
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 3: dx.op.waveGetLaneCount
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 4: dx.op.wavePrefixOp.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 5: dx.op.waveActiveAllEqual.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 6: dx.op.quadOp.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 7: dx.op.createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 8: dx.op.rawBufferStore.i32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 9: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 10: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 11: i32 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 12: i32 32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 13: i32 4
    w.end_subblock(4, mcb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.threadId.i32"),
        (2, "dx.op.waveGetLaneIndex"),
        (3, "dx.op.waveGetLaneCount"),
        (4, "dx.op.wavePrefixOp.i32"),
        (5, "dx.op.waveActiveAllEqual.i32"),
        (6, "dx.op.quadOp.i32"),
        (7, "dx.op.createHandle"),
        (8, "dx.op.rawBufferStore.i32"),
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
    w.write_unabbrev(4, METADATA_VALUE, &[6, 0]); // md 4: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[1, 11]); // md 5: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 12]); // md 6: i32 32
    w.write_unabbrev(4, METADATA_VALUE, &[1, 13]); // md 7: i32 4
    w.write_unabbrev(4, METADATA_NODE, &[7, 6, 6]); // md 8: !{32, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[8, 9]); // md 9: props !{4, !{32, 1, 1}}
    w.write_unabbrev(4, METADATA_NODE, &[5, 4, 0, 0, 10]); // md 10: entry point tuple
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[10]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 14: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(93)]); // 15: THREAD_ID
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(111)]); // 16: WAVE_GET_LANE_INDEX
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(112)]); // 17: WAVE_GET_LANE_COUNT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(115)]); // 18: WAVE_ACTIVE_ALL_EQUAL
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(121)]); // 19: WAVE_PREFIX_OP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(123)]); // 20: QUAD_OP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 21: RAW_BUFFER_STORE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 22: stride 32 bytes
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 23: second vec4 offset 16
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(42)]); // 24: uniform value 42
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 25: i8 0 (Sum / AcrossX)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 26: i8 1 (UAV / AcrossY)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 27: i8 2 (AcrossDiagonal)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]); // 28: i8 15 (mask 0xF)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 29: i1 0
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // 30: uav = createHandle(57, UAV=1, 0, 0, false)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(30, 7),
            rel(30, 14),
            rel(30, 26),
            rel(30, 10),
            rel(30, 10),
            rel(30, 29),
        ],
    );
    // 31: tid = threadId(93, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(31, 1), rel(31, 15), rel(31, 10)],
    );
    // 32: lane_idx = waveGetLaneIndex(111)
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(32, 2), rel(32, 16)]);
    // 33: lane_cnt = waveGetLaneCount(112)
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(33, 3), rel(33, 17)]);
    // 34: quad_x = quadOp(123, lane_idx, AcrossX=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(34, 6), rel(34, 20), rel(34, 32), rel(34, 25)],
    );
    // 35: quad_y = quadOp(123, lane_idx, AcrossY=1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(35, 6), rel(35, 20), rel(35, 32), rel(35, 26)],
    );
    // 36: quad_d = quadOp(123, lane_idx, AcrossDiagonal=2)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(36, 6), rel(36, 20), rel(36, 32), rel(36, 27)],
    );
    // 37: prefix_sum = wavePrefixOp(121, lane_idx, Sum=0, Signed=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(37, 4),
            rel(37, 19),
            rel(37, 32),
            rel(37, 25),
            rel(37, 25),
        ],
    );
    // 38: eq_const_b = waveActiveAllEqual.i32(115, 42)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(38, 5), rel(38, 18), rel(38, 24)],
    );
    // 39: eq_lane_b = waveActiveAllEqual.i32(115, lane_idx)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(39, 5), rel(39, 18), rel(39, 32)],
    );
    // 40: eq_const_u32 = select i1(38), i32(11=1), i32(10=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_SELECT,
        &[rel(40, 11), rel(40, 10), rel(40, 38)],
    );
    // 41: eq_lane_u32 = select i1(39), i32(11=1), i32(10=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_SELECT,
        &[rel(41, 11), rel(41, 10), rel(41, 39)],
    );
    // 42: byte_off0 = mul(tid, 32)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(42, 31), rel(42, 22), 2]);
    // 43: byte_off1 = add(byte_off0, 16)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(43, 42), rel(43, 23), 0]);
    // Store 0: (quad_x, quad_y, quad_d, prefix_sum)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(44, 8),
            rel(44, 21),
            rel(44, 30),
            rel(44, 42),
            rel(44, 10),
            rel(44, 34),
            rel(44, 35),
            rel(44, 36),
            rel(44, 37),
            rel(44, 28),
        ],
    );
    // Store 1 (void inst, does not advance value numbering if emitted last? LLVM void calls do NOT consume a value ID):
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(44, 8),
            rel(44, 21),
            rel(44, 30),
            rel(44, 43),
            rel(44, 10),
            rel(44, 40),
            rel(44, 41),
            rel(44, 32),
            rel(44, 33),
            rel(44, 28),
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
    words: Vec<u32>,
    next_id: u32,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            words: vec![SPV_MAGIC, SPV_VERSION_1_5, 0, 0, 0],
            next_id: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let out = self.next_id;
        self.next_id += 1;
        out
    }

    fn op(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn op_str(&mut self, opcode: u16, prefix: &[u32], text: &str, suffix: &[u32]) {
        let bytes = text.as_bytes();
        let str_words = (bytes.len() + 4) / 4;
        let wc = (1 + prefix.len() + str_words + suffix.len()) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(prefix);
        for chunk in 0..str_words {
            let mut word = 0u32;
            for b in 0..4 {
                let idx = chunk * 4 + b;
                if idx < bytes.len() {
                    word |= u32::from(bytes[idx]) << (b * 8);
                }
            }
            self.words.push(word);
        }
        self.words.extend_from_slice(suffix);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

fn build_vs_pos() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v4f_ty = b.id();
    let in_ptr_ty = b.id();
    let out_ptr_ty = b.id();
    let in_pos = b.id();
    let out_pos = b.id();
    let main_fn = b.id();
    let entry_bb = b.id();
    let loaded = b.id();

    b.op(17, &[CAP_SHADER]);
    b.op(14, &[0, 1]);
    b.op_str(
        15,
        &[EXEC_MODEL_VERTEX, main_fn],
        "main",
        &[in_pos, out_pos],
    );
    b.op(71, &[in_pos, DEC_LOCATION, 0]);
    b.op(71, &[out_pos, DEC_BUILTIN, BUILTIN_POSITION]);
    b.op(19, &[void_ty]);
    b.op(33, &[fn_ty, void_ty]);
    b.op(22, &[f32_ty, 32]);
    b.op(23, &[v4f_ty, f32_ty, 4]);
    b.op(32, &[in_ptr_ty, SC_INPUT, v4f_ty]);
    b.op(32, &[out_ptr_ty, SC_OUTPUT, v4f_ty]);
    b.op(59, &[in_ptr_ty, in_pos, SC_INPUT]);
    b.op(59, &[out_ptr_ty, out_pos, SC_OUTPUT]);
    b.op(54, &[void_ty, main_fn, 0, fn_ty]);
    b.op(248, &[entry_bb]);
    b.op(61, &[v4f_ty, loaded, in_pos]);
    b.op(62, &[out_pos, loaded]);
    b.op(253, &[]);
    b.op(56, &[]);
    b.finish()
}

fn build_ps_solid(r: f32, g: f32, bl: f32, a: f32) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v4f_ty = b.id();
    let out_ptr_ty = b.id();
    let out_col = b.id();
    let cr = b.id();
    let cg = b.id();
    let cb = b.id();
    let ca = b.id();
    let cvec = b.id();
    let main_fn = b.id();
    let entry_bb = b.id();

    b.op(17, &[CAP_SHADER]);
    b.op(14, &[0, 1]);
    b.op_str(15, &[EXEC_MODEL_FRAGMENT, main_fn], "main", &[out_col]);
    b.op(16, &[main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    b.op(71, &[out_col, DEC_LOCATION, 0]);
    b.op(19, &[void_ty]);
    b.op(33, &[fn_ty, void_ty]);
    b.op(22, &[f32_ty, 32]);
    b.op(23, &[v4f_ty, f32_ty, 4]);
    b.op(32, &[out_ptr_ty, SC_OUTPUT, v4f_ty]);
    b.op(59, &[out_ptr_ty, out_col, SC_OUTPUT]);
    b.op(43, &[f32_ty, cr, r.to_bits()]);
    b.op(43, &[f32_ty, cg, g.to_bits()]);
    b.op(43, &[f32_ty, cb, bl.to_bits()]);
    b.op(43, &[f32_ty, ca, a.to_bits()]);
    b.op(44, &[v4f_ty, cvec, cr, cg, cb, ca]);
    b.op(54, &[void_ty, main_fn, 0, fn_ty]);
    b.op(248, &[entry_bb]);
    b.op(62, &[out_col, cvec]);
    b.op(253, &[]);
    b.op(56, &[]);
    b.finish()
}

fn open_vulkan_executor() -> Option<D3d12VkExecutor> {
    let vk_dev = match VulkanDevice::new_best_hardware_wsi(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping live Vulkan test: no compatible Vulkan ICD ({e})");
            return None;
        }
    };
    Some(D3d12VkExecutor::new(vk_dev).expect("create D3d12VkExecutor"))
}

#[test]
fn live_lavapipe_caps_16bit_and_subgroup_quad_query() {
    let Some(exec) = open_vulkan_executor() else {
        return;
    };
    let dev = exec.vk_device();
    let info = dev.adapter_info();
    eprintln!(
        "[entry302] adapter=`{}` api={} f16={} i16={} sb16={} ubo_sb16={} sg_ext={} sg_size={} sg_stages=0x{:x} sg_ops=0x{:x} sg_arith={} sg_quad={} quad_all_stages={} ts_wt2={} ts_period_ns={} ts_bits_gfx={}",
        info.device_name,
        info.api_version_string(),
        dev.supports_shader_float16(),
        dev.supports_shader_int16(),
        dev.supports_storage_buffer_16bit_access(),
        dev.supports_uniform_and_storage_buffer_16bit_access(),
        dev.supports_shader_subgroup_extended_types(),
        dev.subgroup_size(),
        dev.subgroup_supported_stages(),
        dev.subgroup_supported_operations(),
        dev.supports_subgroup_arithmetic(),
        dev.supports_subgroup_quad(),
        dev.subgroup_quad_operations_in_all_stages(),
        exec.has_cmd_write_timestamp2(),
        info.timestamp_period_ns(),
        info.graphics_timestamp_valid_bits,
    );

    assert_eq!(dev.supports_shader_float16(), info.shader_float16);
    assert_eq!(dev.supports_shader_int16(), info.shader_int16);
    assert_eq!(
        dev.supports_storage_buffer_16bit_access(),
        info.storage_buffer_16bit_access
    );
    assert_eq!(
        dev.supports_uniform_and_storage_buffer_16bit_access(),
        info.uniform_and_storage_buffer_16bit_access
    );
    assert_eq!(
        dev.supports_shader_subgroup_extended_types(),
        info.shader_subgroup_extended_types
    );
    assert_eq!(dev.subgroup_size(), info.capabilities.subgroup_size);
    assert_eq!(
        dev.subgroup_supported_stages(),
        info.subgroup_supported_stages
    );
    assert_eq!(
        dev.subgroup_supported_operations(),
        info.subgroup_supported_operations
    );
    assert_eq!(
        dev.supports_subgroup_arithmetic(),
        (info.subgroup_supported_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0
    );
    assert_eq!(
        dev.supports_subgroup_quad(),
        (info.subgroup_supported_operations & VK_SUBGROUP_FEATURE_QUAD_BIT) != 0
    );
    assert_eq!(
        dev.subgroup_quad_operations_in_all_stages(),
        info.subgroup_quad_operations_in_all_stages
    );
}

#[test]
fn live_lavapipe_dxil_sm62_f16_i16_compute_exact_readback() {
    let Some(mut exec) = open_vulkan_executor() else {
        return;
    };
    let dev = exec.vk_device();
    if !dev.supports_shader_float16() || !dev.supports_shader_int16() {
        eprintln!(
            "skipping SM 6.2 f16/i16 live test: adapter lacks shaderFloat16={} or shaderInt16={}",
            dev.supports_shader_float16(),
            dev.supports_shader_int16()
        );
        return;
    }

    let dxbc = build_sm62_f16_i16_cs_dxbc();
    let (kind, cs, _) = compile_shader_container_to_spirv(
        &dxbc,
        "entry302_sm62_f16_i16",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile SM 6.2 DXIL f16/i16 compute shader");
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);
    assert!(
        spirv_has_capability(&cs.spirv.words, CAP_FLOAT16),
        "expected OpCapability Float16 in compiled SM 6.2 SPIR-V"
    );
    assert!(
        spirv_has_capability(&cs.spirv.words, CAP_INT16),
        "expected OpCapability Int16 in compiled SM 6.2 SPIR-V"
    );

    // Carefully selected inputs where f16 rounding and i16 wraparound differ from f32/i32!
    let cases: [(f32, f32, i32, i32); 8] = [
        (1.0, 1.0 / 2048.0, 0x7FFF, 2), // 1.0 + 2^-11 rounds to 1.0h; i16 wraps to 0x8001 (-32767)
        (1.0, 3.0 / 2048.0, 0x10002, 5), // 1.0 + 3*2^-11 rounds to 1.001953125h; truncs 0x10002->2
        (100.0, 0.05, 30000, 10000), // f16 coarse precision + i16 signed overflow (40000 -> -25536)
        (-2.5, 0.75, 0, 9),          // exact negative half + clean udiv 9/3 = 3
        (0.1, 0.2, 65535, 1),        // non-dyadic f16 rounding + i16 wrap 65536 -> 0
        (2048.0, 0.5, 100, 200),     // 2048.0 + 0.5 rounds to 2048.0h (ULP=2.0 in f16!)
        (3.25, -1.75, 0x7FFE, 0x0002), // exact half + i16 wraps to 0x8000 (-32768, udiv=10922)
        (0.0, 0.0, 7, 11),           // zero half + udiv 18/3 = 6
    ];

    let mut in_bytes = Vec::with_capacity(cases.len() * 16);
    for &(a, b, x, y) in &cases {
        in_bytes.extend_from_slice(&a.to_bits().to_le_bytes());
        in_bytes.extend_from_slice(&b.to_bits().to_le_bytes());
        in_bytes.extend_from_slice(&(x as u32).to_le_bytes());
        in_bytes.extend_from_slice(&(y as u32).to_le_bytes());
    }
    let buf_bytes = in_bytes.len() as u64;

    let exec_bindings = to_exec_bindings(&cs.bindings);
    let srv_binding = cs
        .bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::StructuredSrv)
        .expect("SRV binding")
        .spirv_binding;
    let uav_binding = cs
        .bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::StructuredUav)
        .expect("UAV binding")
        .spirv_binding;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: buf_bytes,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: buf_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let pso = D3d12ExecComputePsoSpec {
        id: 100,
        cs_spirv: cs.spirv.words,
        bindings: exec_bindings,
    };
    let cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: 100,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: srv_binding,
                kind: 2,
                stages: 0x20, // VK_SHADER_STAGE_COMPUTE_BIT
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 1,
                    offset: 0,
                    size: buf_bytes,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: uav_binding,
                kind: 4,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 2,
                    offset: 0,
                    size: buf_bytes,
                },
            },
        ],
        x: 1,
        y: 1,
        z: 1,
    }];

    let out = exec
        .execute_batch(
            &resources,
            &[(1, &in_bytes)],
            &[(2, buf_bytes as usize)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute SM 6.2 f16/i16 compute shader live");

    let rb = &out.readback_buffers[0].1;
    assert_eq!(rb.len(), cases.len() * 16);
    for (i, &(a, b, x, y)) in cases.iter().enumerate() {
        let off = i * 16;
        let got_f32_bits = u32::from_le_bytes(rb[off..off + 4].try_into().unwrap());
        let got_h_bits = u32::from_le_bytes(rb[off + 4..off + 8].try_into().unwrap());
        let got_sum_sext = i32::from_le_bytes(rb[off + 8..off + 12].try_into().unwrap());
        let got_q_zext = u32::from_le_bytes(rb[off + 12..off + 16].try_into().unwrap());

        let ah = f16_bits_to_f32(f32_to_f16_bits(a));
        let bh = f16_bits_to_f32(f32_to_f16_bits(b));
        let sum_h = f32_to_f16_bits(ah + bh);
        let out_h = f32_to_f16_bits(f16_bits_to_f32(sum_h) * 1.5);
        let exp_f32_bits = f16_bits_to_f32(out_h).to_bits();

        let sum16 = (x as u16).wrapping_add(y as u16);
        let exp_sum_sext = i32::from(sum16 as i16);
        let exp_q_zext = u32::from(sum16 / 3);

        assert_eq!(
            got_h_bits,
            u32::from(out_h),
            "lane {i} f16 raw bits mismatch for ({a}, {b}): got 0x{got_h_bits:04x} expected 0x{out_h:04x}"
        );
        assert_eq!(
            got_f32_bits, exp_f32_bits,
            "lane {i} fpext(f16) bits mismatch for ({a}, {b}): got 0x{got_f32_bits:08x} expected 0x{exp_f32_bits:08x}"
        );
        assert_eq!(
            got_sum_sext, exp_sum_sext,
            "lane {i} i16 sext(add) mismatch for ({x}, {y})"
        );
        assert_eq!(
            got_q_zext, exp_q_zext,
            "lane {i} i16 zext(udiv) mismatch for ({x}, {y})"
        );
    }

    // Confirm case 0 genuinely rounded 1.0 + 2^-11 to 1.0h (proving native 16-bit math, not f32!).
    let lane0_f32 = f32::from_bits(u32::from_le_bytes(rb[0..4].try_into().unwrap()));
    assert_eq!(
        lane0_f32, 1.5,
        "1.0 + 2^-11 must round to 1.0h before * 1.5h"
    );
    eprintln!("[entry302] SM 6.2 f16/i16 live Lavapipe readback verified exact across all 8 lanes");
}

#[test]
fn live_lavapipe_dxil_sm66_quad_and_wave_exact_lane_readback() {
    let Some(mut exec) = open_vulkan_executor() else {
        return;
    };
    let dev = exec.vk_device();
    if !dev.supports_subgroup_quad() || !dev.supports_subgroup_arithmetic() {
        eprintln!(
            "skipping SM 6.6 quad/wave live test: adapter lacks quad={} or arithmetic={}",
            dev.supports_subgroup_quad(),
            dev.supports_subgroup_arithmetic()
        );
        return;
    }

    let dxbc = build_sm66_quad_wave_cs_dxbc();
    let (kind, cs, _) = compile_shader_container_to_spirv(
        &dxbc,
        "entry302_sm66_quad_wave",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile SM 6.6 DXIL quad/wave compute shader");
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);
    assert!(
        spirv_has_capability(&cs.spirv.words, CAP_GROUP_NON_UNIFORM_QUAD),
        "expected GroupNonUniformQuad capability"
    );
    assert!(
        spirv_has_capability(&cs.spirv.words, CAP_GROUP_NON_UNIFORM_VOTE),
        "expected GroupNonUniformVote capability"
    );
    assert!(
        spirv_has_capability(&cs.spirv.words, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
        "expected GroupNonUniformArithmetic capability"
    );

    let threads = 32usize;
    let buf_bytes = (threads * 32) as u64;
    let exec_bindings = to_exec_bindings(&cs.bindings);
    let uav_binding = cs
        .bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::StructuredUav)
        .expect("UAV binding")
        .spirv_binding;

    let resources = vec![D3d12ExecResourceSpec {
        id: 10,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: buf_bytes,
            is_upload: false,
            is_readback: true,
        },
        placed_heap: None,
    }];
    let pso = D3d12ExecComputePsoSpec {
        id: 200,
        cs_spirv: cs.spirv.words,
        bindings: exec_bindings,
    };
    let cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: 200,
        bindings: vec![D3d12ExecBoundSlot {
            spirv_binding: uav_binding,
            kind: 4,
            stages: 0x20,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 10,
                offset: 0,
                size: buf_bytes,
            },
        }],
        x: 1,
        y: 1,
        z: 1,
    }];

    let out = exec
        .execute_batch(
            &resources,
            &[],
            &[(10, buf_bytes as usize)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute SM 6.6 quad/wave compute shader live");

    let rb = &out.readback_buffers[0].1;
    assert_eq!(rb.len(), threads * 32);
    for tid in 0..threads {
        let off = tid * 32;
        let qx = u32::from_le_bytes(rb[off..off + 4].try_into().unwrap());
        let qy = u32::from_le_bytes(rb[off + 4..off + 8].try_into().unwrap());
        let qd = u32::from_le_bytes(rb[off + 8..off + 12].try_into().unwrap());
        let prefix = u32::from_le_bytes(rb[off + 12..off + 16].try_into().unwrap());
        let eq_const = u32::from_le_bytes(rb[off + 16..off + 20].try_into().unwrap());
        let eq_lane = u32::from_le_bytes(rb[off + 20..off + 24].try_into().unwrap());
        let lane = u32::from_le_bytes(rb[off + 24..off + 28].try_into().unwrap());
        let lane_cnt = u32::from_le_bytes(rb[off + 28..off + 32].try_into().unwrap());

        assert!(
            lane < lane_cnt,
            "tid {tid}: lane {lane} >= count {lane_cnt}"
        );
        let exp_qx = lane ^ 1;
        let exp_qy = lane ^ 2;
        let exp_qd = lane ^ 3;
        let exp_prefix = lane * (lane.saturating_sub(1)) / 2;
        let exp_eq_lane = u32::from(lane_cnt == 1);

        assert_eq!(
            qx, exp_qx,
            "tid {tid} (lane {lane}): QuadReadAcrossX mismatch"
        );
        assert_eq!(
            qy, exp_qy,
            "tid {tid} (lane {lane}): QuadReadAcrossY mismatch"
        );
        assert_eq!(
            qd, exp_qd,
            "tid {tid} (lane {lane}): QuadReadAcrossDiagonal mismatch"
        );
        assert_eq!(
            prefix, exp_prefix,
            "tid {tid} (lane {lane}): WavePrefixSum mismatch"
        );
        assert_eq!(
            eq_const, 1,
            "tid {tid} (lane {lane}): WaveActiveAllEqual(42) must be true"
        );
        assert_eq!(
            eq_lane, exp_eq_lane,
            "tid {tid} (lane {lane}): WaveActiveAllEqual(lane_idx) mismatch (lane_cnt={lane_cnt})"
        );
    }
    let lane_cnt_0 = u32::from_le_bytes(rb[28..32].try_into().unwrap());
    eprintln!(
        "[entry302] SM 6.6 quad/wave live Lavapipe readback verified exact across {threads} threads (runtime lane_count={lane_cnt_0})"
    );
}

#[test]
fn live_lavapipe_timestamps_compute_and_graphics_monotonic_readback() {
    let Some(mut exec) = open_vulkan_executor() else {
        return;
    };
    let freq = exec.timestamp_frequency(D3d12ExecQueueKind::Direct);
    let valid_bits = exec.queue_timestamp_valid_bits(D3d12ExecQueueKind::Direct);
    let period_ns = exec.vk_device().adapter_info().timestamp_period_ns();
    assert!(freq > 0);
    if valid_bits == 0 {
        eprintln!("skipping timestamp live test: adapter reports valid_bits == 0");
        return;
    }

    let (_, cs, _) = compile_shader_container_to_spirv(
        &build_sm66_quad_wave_cs_dxbc(),
        "entry302_ts_cs",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("compile compute shader for timestamp test");
    let uav_binding = cs
        .bindings
        .iter()
        .find(|b| b.kind == DxbcBindingKind::StructuredUav)
        .expect("UAV binding")
        .spirv_binding;
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 300,
        cs_spirv: cs.spirv.words,
        bindings: to_exec_bindings(&cs.bindings),
    };

    let vtx_data: [[f32; 4]; 3] = [
        [-1.0, -1.0, 0.0, 1.0],
        [3.0, -1.0, 0.0, 1.0],
        [-1.0, 3.0, 0.0, 1.0],
    ];
    let mut vb_bytes = Vec::with_capacity(48);
    for v in &vtx_data {
        for &c in v {
            vb_bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    let gfx_pso = D3d12ExecGraphicsPsoSpec {
        id: 301,
        vs_spirv: build_vs_pos(),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(build_ps_solid(0.25, 0.5, 0.75, 1.0)),
        bindings: Vec::new(),
        vs_inputs: vec![("POSITION".to_owned(), 0, 0)],
        input_elements: vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: 2, // DXGI_FORMAT_R32G32B32A32_FLOAT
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
        depth_enable: false,
        depth_write: false,
        depth_func: 2,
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

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 20,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 1024,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 21,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 22,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 64,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 23,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 24,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 64,
                height: 64,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
    ];

    exec.create_query_heap(90, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 8)
        .expect("create timestamp query heap");

    let dispatch_slot = vec![D3d12ExecBoundSlot {
        spirv_binding: uav_binding,
        kind: 4,
        stages: 0x20,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: 20,
            offset: 0,
            size: 1024,
        },
    }];

    // Batch 1: compute dispatch timestamps (host-resolved + device-local copy path) + graphics draw timestamps.
    let mut cmds = vec![D3d12ExecCommand::EndQuery {
        query_heap_id: 90,
        query_type: D3D12_QUERY_TYPE_TIMESTAMP,
        index: 0,
    }];
    for _ in 0..16 {
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: 300,
            bindings: dispatch_slot.clone(),
            x: 1,
            y: 1,
            z: 1,
        });
    }
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: 90,
        query_type: D3D12_QUERY_TYPE_TIMESTAMP,
        index: 1,
    });
    // Host-resolved timestamps into readback buffer offset 0..16
    cmds.push(D3d12ExecCommand::ResolveQueryData {
        query_heap_id: 90,
        query_type: D3D12_QUERY_TYPE_TIMESTAMP,
        start_index: 0,
        num_queries: 2,
        dst_res_id: 21,
        aligned_dst_offset: 0,
    });
    // GPU device-local resolve via vkCmdCopyQueryPoolResults into resource 22, copied to readback offset 16..32
    cmds.push(D3d12ExecCommand::ResolveQueryData {
        query_heap_id: 90,
        query_type: D3D12_QUERY_TYPE_TIMESTAMP,
        start_index: 0,
        num_queries: 2,
        dst_res_id: 22,
        aligned_dst_offset: 0,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: 21,
        dst_offset: 16,
        src_id: 22,
        src_offset: 0,
        num_bytes: 16,
    });
    // Graphics draw bracketed by timestamps 2 and 3
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: 90,
        query_type: D3D12_QUERY_TYPE_TIMESTAMP,
        index: 2,
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(24, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: 24,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetTopology(4));
    cmds.push(D3d12ExecCommand::SetVertexBuffers {
        start_slot: 0,
        views: vec![(23, 0, 16)],
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, 64.0, 64.0, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 64, 64]]));
    for _ in 0..16 {
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 301,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: 90,
        query_type: D3D12_QUERY_TYPE_TIMESTAMP,
        index: 3,
    });
    cmds.push(D3d12ExecCommand::ResolveQueryData {
        query_heap_id: 90,
        query_type: D3D12_QUERY_TYPE_TIMESTAMP,
        start_index: 2,
        num_queries: 2,
        dst_res_id: 21,
        aligned_dst_offset: 32,
    });

    let out = exec
        .execute_batch(
            &resources,
            &[(23, &vb_bytes)],
            &[(21, 48)],
            &[gfx_pso],
            &[cmp_pso],
            &cmds,
            None,
        )
        .expect("execute live timestamp compute + graphics batch");

    assert_eq!(out.resolved_queries.len(), 2);
    let cmp_ts = &out.resolved_queries[0].timestamps;
    let gfx_ts = &out.resolved_queries[1].timestamps;
    assert_eq!(cmp_ts.len(), 2);
    assert_eq!(gfx_ts.len(), 2);

    assert!(
        cmp_ts[1] > 0 && cmp_ts[1] >= cmp_ts[0],
        "compute ts invalid: {cmp_ts:?}"
    );
    assert!(
        gfx_ts[1] > 0 && gfx_ts[1] >= gfx_ts[0],
        "graphics ts invalid: {gfx_ts:?}"
    );

    let rb = &out.readback_buffers[0].1;
    let host_c0 = u64::from_le_bytes(rb[0..8].try_into().unwrap());
    let host_c1 = u64::from_le_bytes(rb[8..16].try_into().unwrap());
    let gpu_c0 = u64::from_le_bytes(rb[16..24].try_into().unwrap());
    let gpu_c1 = u64::from_le_bytes(rb[24..32].try_into().unwrap());
    let host_g0 = u64::from_le_bytes(rb[32..40].try_into().unwrap());
    let host_g1 = u64::from_le_bytes(rb[40..48].try_into().unwrap());

    assert_eq!((host_c0, host_c1), (cmp_ts[0], cmp_ts[1]));
    assert_eq!((gpu_c0, gpu_c1), (cmp_ts[0], cmp_ts[1]));
    assert_eq!((host_g0, host_g1), (gfx_ts[0], gfx_ts[1]));

    let cmp_ns = ticks_to_ns(cmp_ts[0], cmp_ts[1], period_ns, valid_bits);
    let gfx_ns = ticks_to_ns(gfx_ts[0], gfx_ts[1], period_ns, valid_bits);
    let cmp_ms = ticks_to_ms(cmp_ts[0], cmp_ts[1], freq, valid_bits);
    let gfx_ms = ticks_to_ms(gfx_ts[0], gfx_ts[1], freq, valid_bits);
    assert!(cmp_ns.is_finite() && cmp_ns >= 0.0 && cmp_ms.is_finite());
    assert!(gfx_ns.is_finite() && gfx_ns >= 0.0 && gfx_ms.is_finite());

    eprintln!(
        "[entry302] live timestamps (wt2={}): freq={freq}Hz period={period_ns}ns valid_bits={valid_bits} compute=[{}, {}] ({cmp_ns:.1} ns) graphics=[{}, {}] ({gfx_ns:.1} ns)",
        exec.has_cmd_write_timestamp2(),
        cmp_ts[0],
        cmp_ts[1],
        gfx_ts[0],
        gfx_ts[1],
    );
    exec.destroy_query_heap(90);
}

/// Builds a SPIR-V 1.5 compute shader requiring `Float16`, `Int16`, `StorageBuffer16BitAccess`,
/// and `UniformAndStorageBuffer16BitAccess` to prove `VkPhysicalDeviceVulkan11Features` and
/// `VkPhysicalDeviceVulkan12Features` are genuinely enabled on the live logical `VkDevice`.
///
/// For each lane `i = GlobalInvocationID.x`:
///   dst_u16[i] = src_u16[i] + ubo_u16_bias
///   dst_f16[i] = src_f16[i] + ubo_f16_bias
fn build_cs_16bit_storage_and_uniform() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let u32_ty = b.id();
    let v3u_ty = b.id();
    let u16_ty = b.id();
    let f16_ty = b.id();
    let ptr_in_v3u = b.id();
    let ptr_in_u32 = b.id();
    let rt_u16 = b.id();
    let rt_f16 = b.id();
    let ssbo_u16_ty = b.id();
    let ssbo_f16_ty = b.id();
    let ubo_ty = b.id();
    let ptr_ssbo_u16_s = b.id();
    let ptr_ssbo_f16_s = b.id();
    let ptr_ubo_s = b.id();
    let ptr_ssbo_u16 = b.id();
    let ptr_ssbo_f16 = b.id();
    let ptr_ubo_u16 = b.id();
    let ptr_ubo_f16 = b.id();
    let v_gid = b.id();
    let v_ubo = b.id();
    let v_src_u16 = b.id();
    let v_src_f16 = b.id();
    let v_dst_u16 = b.id();
    let v_dst_f16 = b.id();
    let c0 = b.id();
    let c1 = b.id();
    let main_fn = b.id();
    let entry_bb = b.id();
    let p_gid_x = b.id();
    let gid_x = b.id();
    let p_su = b.id();
    let p_sf = b.id();
    let p_uu = b.id();
    let p_uf = b.id();
    let val_su = b.id();
    let val_sf = b.id();
    let val_uu = b.id();
    let val_uf = b.id();
    let sum_u = b.id();
    let sum_f = b.id();
    let p_du = b.id();
    let p_df = b.id();

    b.op(17, &[CAP_SHADER]);
    b.op(17, &[CAP_FLOAT16]);
    b.op(17, &[CAP_INT16]);
    b.op(17, &[CAP_STORAGE_BUFFER_16BIT_ACCESS]);
    b.op(17, &[CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS]);
    b.op(14, &[0, 1]);
    b.op_str(
        15,
        &[EXEC_MODEL_GL_COMPUTE, main_fn],
        "main",
        &[v_gid, v_ubo, v_src_u16, v_src_f16, v_dst_u16, v_dst_f16],
    );
    b.op(16, &[main_fn, EXEC_MODE_LOCAL_SIZE, 8, 1, 1]);
    b.op(71, &[v_gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    b.op(71, &[rt_u16, DEC_ARRAY_STRIDE, 2]);
    b.op(71, &[rt_f16, DEC_ARRAY_STRIDE, 2]);
    b.op(71, &[ssbo_u16_ty, DEC_BLOCK]);
    b.op(72, &[ssbo_u16_ty, 0, DEC_OFFSET, 0]);
    b.op(71, &[ssbo_f16_ty, DEC_BLOCK]);
    b.op(72, &[ssbo_f16_ty, 0, DEC_OFFSET, 0]);
    b.op(71, &[ubo_ty, DEC_BLOCK]);
    b.op(72, &[ubo_ty, 0, DEC_OFFSET, 0]);
    b.op(72, &[ubo_ty, 1, DEC_OFFSET, 2]);
    b.op(71, &[v_ubo, DEC_DESCRIPTOR_SET, 0]);
    b.op(71, &[v_ubo, DEC_BINDING, 0]);
    b.op(71, &[v_src_u16, DEC_DESCRIPTOR_SET, 0]);
    b.op(71, &[v_src_u16, DEC_BINDING, 1]);
    b.op(71, &[v_src_f16, DEC_DESCRIPTOR_SET, 0]);
    b.op(71, &[v_src_f16, DEC_BINDING, 2]);
    b.op(71, &[v_dst_u16, DEC_DESCRIPTOR_SET, 0]);
    b.op(71, &[v_dst_u16, DEC_BINDING, 3]);
    b.op(71, &[v_dst_f16, DEC_DESCRIPTOR_SET, 0]);
    b.op(71, &[v_dst_f16, DEC_BINDING, 4]);

    b.op(19, &[void_ty]);
    b.op(33, &[fn_ty, void_ty]);
    b.op(21, &[u32_ty, 32, 0]);
    b.op(23, &[v3u_ty, u32_ty, 3]);
    b.op(21, &[u16_ty, 16, 0]);
    b.op(22, &[f16_ty, 16]);
    b.op(32, &[ptr_in_v3u, SC_INPUT, v3u_ty]);
    b.op(32, &[ptr_in_u32, SC_INPUT, u32_ty]);
    b.op(29, &[rt_u16, u16_ty]);
    b.op(29, &[rt_f16, f16_ty]);
    b.op(30, &[ssbo_u16_ty, rt_u16]);
    b.op(30, &[ssbo_f16_ty, rt_f16]);
    b.op(30, &[ubo_ty, u16_ty, f16_ty]);
    b.op(32, &[ptr_ssbo_u16_s, SC_STORAGE_BUFFER, ssbo_u16_ty]);
    b.op(32, &[ptr_ssbo_f16_s, SC_STORAGE_BUFFER, ssbo_f16_ty]);
    b.op(32, &[ptr_ubo_s, SC_UNIFORM, ubo_ty]);
    b.op(32, &[ptr_ssbo_u16, SC_STORAGE_BUFFER, u16_ty]);
    b.op(32, &[ptr_ssbo_f16, SC_STORAGE_BUFFER, f16_ty]);
    b.op(32, &[ptr_ubo_u16, SC_UNIFORM, u16_ty]);
    b.op(32, &[ptr_ubo_f16, SC_UNIFORM, f16_ty]);

    b.op(59, &[ptr_in_v3u, v_gid, SC_INPUT]);
    b.op(59, &[ptr_ubo_s, v_ubo, SC_UNIFORM]);
    b.op(59, &[ptr_ssbo_u16_s, v_src_u16, SC_STORAGE_BUFFER]);
    b.op(59, &[ptr_ssbo_f16_s, v_src_f16, SC_STORAGE_BUFFER]);
    b.op(59, &[ptr_ssbo_u16_s, v_dst_u16, SC_STORAGE_BUFFER]);
    b.op(59, &[ptr_ssbo_f16_s, v_dst_f16, SC_STORAGE_BUFFER]);

    b.op(43, &[u32_ty, c0, 0]);
    b.op(43, &[u32_ty, c1, 1]);

    b.op(54, &[void_ty, main_fn, 0, fn_ty]);
    b.op(248, &[entry_bb]);
    b.op(65, &[ptr_in_u32, p_gid_x, v_gid, c0]);
    b.op(61, &[u32_ty, gid_x, p_gid_x]);
    b.op(65, &[ptr_ssbo_u16, p_su, v_src_u16, c0, gid_x]);
    b.op(65, &[ptr_ssbo_f16, p_sf, v_src_f16, c0, gid_x]);
    b.op(65, &[ptr_ubo_u16, p_uu, v_ubo, c0]);
    b.op(65, &[ptr_ubo_f16, p_uf, v_ubo, c1]);
    b.op(61, &[u16_ty, val_su, p_su]);
    b.op(61, &[f16_ty, val_sf, p_sf]);
    b.op(61, &[u16_ty, val_uu, p_uu]);
    b.op(61, &[f16_ty, val_uf, p_uf]);
    b.op(128, &[u16_ty, sum_u, val_su, val_uu]); // OpIAdd
    b.op(129, &[f16_ty, sum_f, val_sf, val_uf]); // OpFAdd
    b.op(65, &[ptr_ssbo_u16, p_du, v_dst_u16, c0, gid_x]);
    b.op(65, &[ptr_ssbo_f16, p_df, v_dst_f16, c0, gid_x]);
    b.op(62, &[p_du, sum_u]);
    b.op(62, &[p_df, sum_f]);
    b.op(253, &[]);
    b.op(56, &[]);
    b.finish()
}

#[test]
fn live_lavapipe_16bit_storage_buffer_and_uniform_access_readback() {
    let Some(mut exec) = open_vulkan_executor() else {
        return;
    };
    let dev = exec.vk_device();
    if !dev.supports_shader_float16()
        || !dev.supports_shader_int16()
        || !dev.supports_storage_buffer_16bit_access()
        || !dev.supports_uniform_and_storage_buffer_16bit_access()
    {
        eprintln!(
            "skipping 16-bit storage/uniform live test: adapter lacks f16={} i16={} sb16={} ubo_sb16={}",
            dev.supports_shader_float16(),
            dev.supports_shader_int16(),
            dev.supports_storage_buffer_16bit_access(),
            dev.supports_uniform_and_storage_buffer_16bit_access(),
        );
        return;
    }

    let u16_bias: u16 = 0x1234;
    let f16_bias_val: f32 = 0.5;
    let f16_bias_bits = f32_to_f16_bits(f16_bias_val);
    let mut ubo_bytes = vec![0u8; 256];
    ubo_bytes[0..2].copy_from_slice(&u16_bias.to_le_bytes());
    ubo_bytes[2..4].copy_from_slice(&f16_bias_bits.to_le_bytes());

    let src_u16: [u16; 8] = [0, 1, 0x7FFF, 0xF000, 100, 2000, 0xFFFE, 42];
    let src_f16_in: [f32; 8] = [0.0, 1.0, 2.5, -3.25, 10.0, 0.25, 64.0, -0.5];
    let mut src_u_bytes = Vec::with_capacity(16);
    let mut src_f_bytes = Vec::with_capacity(16);
    for i in 0..8 {
        src_u_bytes.extend_from_slice(&src_u16[i].to_le_bytes());
        src_f_bytes.extend_from_slice(&f32_to_f16_bits(src_f16_in[i]).to_le_bytes());
    }

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 40,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 41,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 16,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 42,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 16,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 43,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 16,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 44,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 16,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let pso = D3d12ExecComputePsoSpec {
        id: 400,
        cs_spirv: build_cs_16bit_storage_and_uniform(),
        bindings: vec![
            D3d12ExecShaderBindingSpec {
                kind: 0,
                register: 0,
                space: 0,
                spirv_binding: 0,
            },
            D3d12ExecShaderBindingSpec {
                kind: 2,
                register: 0,
                space: 0,
                spirv_binding: 1,
            },
            D3d12ExecShaderBindingSpec {
                kind: 2,
                register: 1,
                space: 0,
                spirv_binding: 2,
            },
            D3d12ExecShaderBindingSpec {
                kind: 4,
                register: 0,
                space: 0,
                spirv_binding: 3,
            },
            D3d12ExecShaderBindingSpec {
                kind: 4,
                register: 1,
                space: 0,
                spirv_binding: 4,
            },
        ],
    };
    let cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: 400,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: 0,
                kind: 0,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: 40,
                    offset: 0,
                    size: 256,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: 1,
                kind: 2,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 41,
                    offset: 0,
                    size: 16,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: 2,
                kind: 2,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 42,
                    offset: 0,
                    size: 16,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: 3,
                kind: 4,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 43,
                    offset: 0,
                    size: 16,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: 4,
                kind: 4,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 44,
                    offset: 0,
                    size: 16,
                },
            },
        ],
        x: 1,
        y: 1,
        z: 1,
    }];

    let out = exec
        .execute_batch(
            &resources,
            &[(40, &ubo_bytes), (41, &src_u_bytes), (42, &src_f_bytes)],
            &[(43, 16), (44, 16)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute 16-bit storage/uniform compute shader live");

    let dst_u = &out.readback_buffers[0].1;
    let dst_f = &out.readback_buffers[1].1;
    for i in 0..8 {
        let got_u = u16::from_le_bytes(dst_u[i * 2..i * 2 + 2].try_into().unwrap());
        let exp_u = src_u16[i].wrapping_add(u16_bias);
        assert_eq!(got_u, exp_u, "lane {i} u16 storage+uniform mismatch");

        let got_f = u16::from_le_bytes(dst_f[i * 2..i * 2 + 2].try_into().unwrap());
        let exp_f = f32_to_f16_bits(
            f16_bits_to_f32(f32_to_f16_bits(src_f16_in[i])) + f16_bits_to_f32(f16_bias_bits),
        );
        assert_eq!(
            got_f, exp_f,
            "lane {i} f16 storage+uniform mismatch: got 0x{got_f:04x} expected 0x{exp_f:04x}"
        );
    }
    eprintln!("[entry302] StorageBuffer16BitAccess + UniformAndStorageBuffer16BitAccess live Lavapipe readback verified exact");
}
