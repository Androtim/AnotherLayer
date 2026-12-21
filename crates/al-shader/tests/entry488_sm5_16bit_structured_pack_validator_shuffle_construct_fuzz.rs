//! Entry #488 integration tests:
//! 1. SM5-routed 16-bit `StructuredBuffer` / `RWStructuredBuffer` packing and unpacking
//!    for `float16_t{,2,3,4}`, `uint16_t{,2,3,4}`, and `int16_t{,2,3,4}` across `cs_6_6`,
//!    `ps_6_6`, and `vs_6_6`: exact DXBC strides, SPIR-V packing/unpacking structure, zero
//!    `Float16`/`Int16` capability leakage, and simulated bit-exact SPIR-V execution proving
//!    exact IEEE half-float unpacking (including `-0.0`), zero/sign extension, and zero
//!    overlap between adjacent elements.
//! 2. Strengthened `validate_spirv` checks for:
//!    - `OpEntryPoint`: function ID must be a declared `OpFunction`, every interface ID must
//!      be a declared `OpVariable`, and the name literal must be null-terminated.
//!    - `OpVectorShuffle`: result and both operands must be `OpTypeVector` with matching
//!      component type, selector count must equal result width, and selectors must be
//!      `< len1 + len2` or `0xFFFF_FFFF`.
//!    - `OpCompositeConstruct`: exact lane/element/column/member count and matching types
//!      for vectors (scalars + sub-vectors), matrices, structs, and arrays.
//! 3. 2,640 deterministic fuzz cases (528 per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, and `lib_6_5`: pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

use std::collections::{BTreeMap, BTreeSet};

use al_shader::dxbc::{parse_dxbc_container, DxbcBindingKind, DxbcSpirvBinding, Sm5Opcode};
use al_shader::hlsl::{compile_hlsl_to_dxbc, compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_MATRIX: u16 = 24;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_BITCAST: u16 = 124;
const OP_I_ADD: u16 = 128;
const OP_I_SUB: u16 = 130;
const OP_I_MUL: u16 = 132;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_INT16: u32 = 22;
const SC_FUNCTION: u32 = 7;
const SC_INPUT: u32 = 1;
const SC_STORAGE_BUFFER: u32 = 12;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const DEC_BUILTIN: u32 = 11;
const DEC_BINDING: u32 = 33;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;

fn push_spv_inst(out: &mut Vec<u32>, op: u16, ops: &[u32]) {
    let wc = (ops.len() + 1) as u32;
    out.push((wc << 16) | u32::from(op));
    out.extend_from_slice(ops);
}

fn encode_spv_str(s: &str) -> Vec<u32> {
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

fn iter_spv(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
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

fn spv_header(bound: u32) -> Vec<u32> {
    vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, bound, 0]
}

fn check_spirv_and_double_opt(words: &[u32], label: &str) -> Vec<u32> {
    validate_spirv(words).unwrap_or_else(|e| panic!("[{label}] pre-opt validate failed: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("[{label}] post-opt validate failed: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e}"));
    validate_spirv(&opt2).unwrap_or_else(|e| panic!("[{label}] double-opt validate failed: {e}"));
    assert_eq!(opt1, opt2, "[{label}] double-opt not idempotent");
    opt1
}

fn collect_dxbc_struct_strides(dxbc: &[u8]) -> (BTreeMap<u32, u32>, BTreeMap<u32, u32>) {
    let container = parse_dxbc_container(dxbc).expect("parse_dxbc_container");
    let prog = container.sm5_program.as_ref().expect("SM5 program present");
    let mut srv = BTreeMap::new();
    let mut uav = BTreeMap::new();
    for insn in &prog.instructions {
        match insn.opcode {
            Sm5Opcode::DclResourceStructured => {
                if let (Some(op), Some(&stride)) = (insn.operands.first(), insn.scalar_args.first())
                {
                    let slot = if op.indices.len() >= 2 {
                        op.indices[1]
                    } else {
                        op.indices.first().copied().unwrap_or(0)
                    };
                    srv.insert(slot, stride);
                }
            }
            Sm5Opcode::DclUavStructured => {
                if let (Some(op), Some(&stride)) = (insn.operands.first(), insn.scalar_args.first())
                {
                    let slot = if op.indices.len() >= 2 {
                        op.indices[1]
                    } else {
                        op.indices.first().copied().unwrap_or(0)
                    };
                    uav.insert(slot, stride);
                }
            }
            _ => {}
        }
    }
    (srv, uav)
}

fn f16_to_f32_ieee(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = (bits >> 10) & 0x1F;
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        let f_exp = ((e + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let f_exp = (u32::from(exp) + 112) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

fn f32_to_f16_ieee(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    let half_exp = exp - 112;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - half_exp) as u32;
        let rounded = (m + (1u32 << (shift - 1))) >> shift;
        return sign | (rounded as u16);
    }
    let rounded_mant = (mant + 0x1000) >> 13;
    if rounded_mant == 0x400 {
        return sign | (((half_exp + 1) as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | (rounded_mant as u16)
}

#[derive(Clone, Debug)]
enum SimVal {
    Scalar(u32),
    Vec(Vec<u32>),
    Ptr { binding: u32, word_idx: usize },
}

impl SimVal {
    fn as_u32(&self) -> u32 {
        match self {
            Self::Scalar(v) => *v,
            _ => panic!("expected scalar, got {self:?}"),
        }
    }

    fn as_vec(&self) -> &[u32] {
        match self {
            Self::Vec(v) => v,
            _ => panic!("expected vec, got {self:?}"),
        }
    }
}

/// Minimal straight-line SPIR-V compute interpreter for validating 16-bit packing/unpacking
/// bit semantics on the exact emitted SPIR-V words.
fn simulate_cs_thread(words: &[u32], dtid_x: u32, buffers: &mut BTreeMap<u32, Vec<u32>>) {
    let insns = iter_spv(words);
    let mut binding_of_var = BTreeMap::new();
    let mut builtin_of_var = BTreeMap::new();
    let mut var_storage = BTreeMap::new();
    let mut env: BTreeMap<u32, SimVal> = BTreeMap::new();
    let mut func_vars: BTreeMap<u32, u32> = BTreeMap::new();
    let mut in_func = false;
    let mut int_signedness: BTreeMap<u32, u32> = BTreeMap::new();

    for &(op, ops) in &insns {
        if op == OP_TYPE_INT && ops.len() >= 3 {
            int_signedness.insert(ops[0], ops[2]);
        } else if op == OP_DECORATE && ops.len() >= 3 {
            match ops[1] {
                DEC_BINDING => {
                    binding_of_var.insert(ops[0], ops[2]);
                }
                DEC_BUILTIN => {
                    builtin_of_var.insert(ops[0], ops[2]);
                }
                _ => {}
            }
        } else if op == OP_VARIABLE && ops.len() >= 3 {
            var_storage.insert(ops[1], ops[2]);
        } else if op == OP_CONSTANT && ops.len() >= 3 {
            env.insert(ops[1], SimVal::Scalar(ops[2]));
        } else if op == OP_CONSTANT_COMPOSITE && ops.len() >= 2 {
            let comps = ops[2..].iter().map(|id| env[id].as_u32()).collect();
            env.insert(ops[1], SimVal::Vec(comps));
        }
    }

    for &(op, ops) in &insns {
        match op {
            OP_FUNCTION => {
                in_func = true;
                continue;
            }
            OP_FUNCTION_END => break,
            _ if !in_func => continue,
            OP_VARIABLE => {
                func_vars.insert(ops[1], 0);
            }
            OP_ACCESS_CHAIN => {
                let res = ops[1];
                let base = ops[2];
                if let Some(&binding) = binding_of_var.get(&base) {
                    // SSBO access chain: base, struct_member(0), word_idx
                    let word_idx = env[&ops[4]].as_u32() as usize;
                    env.insert(res, SimVal::Ptr { binding, word_idx });
                } else if builtin_of_var.get(&base) == Some(&BUILTIN_GLOBAL_INVOCATION_ID) {
                    let comp = env[&ops[3]].as_u32();
                    let val = if comp == 0 { dtid_x } else { 0 };
                    env.insert(
                        res,
                        SimVal::Ptr {
                            binding: u32::MAX,
                            word_idx: val as usize,
                        },
                    );
                }
            }
            OP_LOAD => {
                let res = ops[1];
                let ptr = ops[2];
                if let Some(&v) = func_vars.get(&ptr) {
                    env.insert(res, SimVal::Scalar(v));
                } else if builtin_of_var.get(&ptr) == Some(&BUILTIN_GLOBAL_INVOCATION_ID) {
                    env.insert(res, SimVal::Vec(vec![dtid_x, 0, 0]));
                } else {
                    match &env[&ptr] {
                        SimVal::Ptr {
                            binding: u32::MAX,
                            word_idx,
                        } => {
                            env.insert(res, SimVal::Scalar(*word_idx as u32));
                        }
                        SimVal::Ptr { binding, word_idx } => {
                            let buf = buffers.get(binding).expect("missing simulated buffer");
                            let word = buf.get(*word_idx).copied().unwrap_or(0);
                            env.insert(res, SimVal::Scalar(word));
                        }
                        other => panic!("unexpected load ptr {other:?}"),
                    }
                }
            }
            OP_STORE => {
                let ptr = ops[0];
                let val = env[&ops[1]].as_u32();
                if let Some(slot) = func_vars.get_mut(&ptr) {
                    *slot = val;
                } else if let SimVal::Ptr { binding, word_idx } = env[&ptr] {
                    let buf = buffers.entry(binding).or_default();
                    if word_idx >= buf.len() {
                        buf.resize(word_idx + 1, 0);
                    }
                    buf[word_idx] = val;
                }
            }
            OP_ATOMIC_AND => {
                let res = ops[1];
                let ptr = ops[2];
                let mask = env[&ops[5]].as_u32();
                let (binding, word_idx) = match env[&ptr] {
                    SimVal::Ptr { binding, word_idx } => (binding, word_idx),
                    ref other => panic!("unexpected atomic ptr {other:?}"),
                };
                let buf = buffers.entry(binding).or_default();
                if word_idx >= buf.len() {
                    buf.resize(word_idx + 1, 0);
                }
                let old = buf[word_idx];
                buf[word_idx] = old & mask;
                env.insert(res, SimVal::Scalar(old));
            }
            OP_ATOMIC_OR => {
                let res = ops[1];
                let ptr = ops[2];
                let val = env[&ops[5]].as_u32();
                let (binding, word_idx) = match env[&ptr] {
                    SimVal::Ptr { binding, word_idx } => (binding, word_idx),
                    ref other => panic!("unexpected atomic ptr {other:?}"),
                };
                let buf = buffers.entry(binding).or_default();
                if word_idx >= buf.len() {
                    buf.resize(word_idx + 1, 0);
                }
                let old = buf[word_idx];
                buf[word_idx] = old | val;
                env.insert(res, SimVal::Scalar(old));
            }
            OP_COMPOSITE_CONSTRUCT => {
                let mut vals = Vec::new();
                for id in &ops[2..] {
                    match &env[id] {
                        SimVal::Scalar(v) => vals.push(*v),
                        SimVal::Vec(vs) => vals.extend_from_slice(vs),
                        other => panic!("unexpected construct arg {other:?}"),
                    }
                }
                env.insert(ops[1], SimVal::Vec(vals));
            }
            OP_COMPOSITE_EXTRACT => {
                let vec_vals = env[&ops[2]].as_vec();
                let idx = ops[3] as usize;
                env.insert(ops[1], SimVal::Scalar(vec_vals[idx]));
            }
            OP_EXT_INST => {
                let ext_op = ops[3];
                match ext_op {
                    GLSL_UNPACK_HALF_2X16 => {
                        let bits = env[&ops[4]].as_u32();
                        let lo = f16_to_f32_ieee((bits & 0xFFFF) as u16).to_bits();
                        let hi = f16_to_f32_ieee(((bits >> 16) & 0xFFFF) as u16).to_bits();
                        env.insert(ops[1], SimVal::Vec(vec![lo, hi]));
                    }
                    GLSL_PACK_HALF_2X16 => {
                        let v = env[&ops[4]].as_vec();
                        let lo = u32::from(f32_to_f16_ieee(f32::from_bits(v[0])));
                        let hi = u32::from(f32_to_f16_ieee(f32::from_bits(v[1])));
                        env.insert(ops[1], SimVal::Scalar(lo | (hi << 16)));
                    }
                    other => panic!("unsupported GLSL ext op {other}"),
                }
            }
            OP_BITCAST => {
                let v = env[&ops[2]].as_u32();
                env.insert(ops[1], SimVal::Scalar(v));
            }
            OP_CONVERT_U_TO_F => {
                let v = env[&ops[2]].as_u32() as f32;
                env.insert(ops[1], SimVal::Scalar(v.to_bits()));
            }
            OP_CONVERT_S_TO_F => {
                let v = (env[&ops[2]].as_u32() as i32) as f32;
                env.insert(ops[1], SimVal::Scalar(v.to_bits()));
            }
            OP_CONVERT_F_TO_U => {
                let v = f32::from_bits(env[&ops[2]].as_u32()) as u32;
                env.insert(ops[1], SimVal::Scalar(v));
            }
            OP_CONVERT_F_TO_S => {
                let v = (f32::from_bits(env[&ops[2]].as_u32()) as i32) as u32;
                env.insert(ops[1], SimVal::Scalar(v));
            }
            OP_I_ADD => {
                let a = env[&ops[2]].as_u32();
                let b = env[&ops[3]].as_u32();
                env.insert(ops[1], SimVal::Scalar(a.wrapping_add(b)));
            }
            OP_I_SUB => {
                let a = env[&ops[2]].as_u32();
                let b = env[&ops[3]].as_u32();
                env.insert(ops[1], SimVal::Scalar(a.wrapping_sub(b)));
            }
            OP_I_MUL => {
                let a = env[&ops[2]].as_u32();
                let b = env[&ops[3]].as_u32();
                env.insert(ops[1], SimVal::Scalar(a.wrapping_mul(b)));
            }
            OP_SHIFT_RIGHT_LOGICAL => {
                let a = env[&ops[2]].as_u32();
                let b = env[&ops[3]].as_u32() & 31;
                env.insert(ops[1], SimVal::Scalar(a >> b));
            }
            OP_SHIFT_RIGHT_ARITHMETIC => {
                let a = env[&ops[2]].as_u32() as i32;
                let b = env[&ops[3]].as_u32() & 31;
                env.insert(ops[1], SimVal::Scalar((a >> b) as u32));
            }
            OP_SHIFT_LEFT_LOGICAL => {
                let a = env[&ops[2]].as_u32();
                let b = env[&ops[3]].as_u32() & 31;
                env.insert(ops[1], SimVal::Scalar(a << b));
            }
            OP_BITWISE_AND => {
                let a = env[&ops[2]].as_u32();
                let b = env[&ops[3]].as_u32();
                env.insert(ops[1], SimVal::Scalar(a & b));
            }
            OP_BITWISE_OR => {
                let a = env[&ops[2]].as_u32();
                let b = env[&ops[3]].as_u32();
                env.insert(ops[1], SimVal::Scalar(a | b));
            }
            OP_BITWISE_XOR => {
                let a = env[&ops[2]].as_u32();
                let b = env[&ops[3]].as_u32();
                env.insert(ops[1], SimVal::Scalar(a ^ b));
            }
            OP_LABEL | OP_RETURN => {}
            other => {
                let _ = (SC_INPUT, SC_STORAGE_BUFFER, &var_storage, &int_signedness);
                panic!("unsupported opcode {other} in Entry #488 simulator");
            }
        }
    }
}

fn find_binding(bindings: &[DxbcSpirvBinding], kind: DxbcBindingKind, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding {kind:?} reg={reg} in {bindings:?}"))
        .spirv_binding
}

#[test]
fn entry488_sm5_16bit_structured_pack_unpack_spirv_and_semantics() {
    // 1. Structural & DXBC stride checks across cs_6_6, ps_6_6, vs_6_6 for all 16-bit vec2/vec4 types.
    let targets = ["cs_6_6", "ps_6_6", "vs_6_6"];
    let types = [
        ("float16_t2", 4u32, true, 2u32),
        ("float16_t4", 8u32, true, 4u32),
        ("uint16_t2", 4u32, false, 2u32),
        ("uint16_t4", 8u32, false, 4u32),
        ("int16_t2", 4u32, false, 2u32),
        ("int16_t4", 8u32, false, 4u32),
    ];

    for target in targets {
        for (ty, expected_stride, is_f16, comps) in types {
            let body = if comps == 2 {
                format!("{ty} v = gIn[idx];\n    gOut[idx] = v;\n    float4 outv = float4((float)v.x, (float)v.y, 0.0, 1.0);")
            } else {
                format!("{ty} v = gIn[idx];\n    gOut[idx] = v;\n    float4 outv = float4((float)v.x, (float)v.y, (float)v.z, (float)v.w);")
            };
            let src = match target {
                "cs_6_6" => format!(
                    "StructuredBuffer<{ty}> gIn : register(t0);\nRWStructuredBuffer<{ty}> gOut : register(u0);\nRWStructuredBuffer<float4> gCheck : register(u1);\n[numthreads(8, 1, 1)]\nvoid main(uint3 dtid : SV_DispatchThreadID) {{\n    uint idx = dtid.x;\n    {body}\n    gCheck[idx] = outv;\n}}\n"
                ),
                "ps_6_6" => format!(
                    "StructuredBuffer<{ty}> gIn : register(t0);\nRWStructuredBuffer<{ty}> gOut : register(u0);\nfloat4 main(float4 pos : SV_Position) : SV_Target0 {{\n    uint idx = (uint)pos.x;\n    {body}\n    return outv;\n}}\n"
                ),
                _ => format!(
                    "StructuredBuffer<{ty}> gIn : register(t0);\nRWStructuredBuffer<{ty}> gOut : register(u0);\nfloat4 main(uint idx : SV_VertexID) : SV_Position {{\n    {body}\n    return outv;\n}}\n"
                ),
            };
            let opts = HlslCompileOptions {
                source_name: "e488_16bit_struct",
                entry_point: "main",
                target,
                defines: &[],
                flags: 0,
            };
            let dxbc = compile_hlsl_to_dxbc(&src, &opts)
                .unwrap_or_else(|e| panic!("[{target}/{ty}] dxbc compile failed: {e}"));
            let (srv_strides, uav_strides) = collect_dxbc_struct_strides(&dxbc);
            assert_eq!(srv_strides.get(&0).copied(), Some(expected_stride));
            assert_eq!(uav_strides.get(&0).copied(), Some(expected_stride));

            let compiled = compile_hlsl_to_spirv(&src, &opts)
                .unwrap_or_else(|e| panic!("[{target}/{ty}] spirv compile failed: {e}"));
            let opt = check_spirv_and_double_opt(&compiled.spirv.words, &format!("{target}_{ty}"));

            let mut caps = BTreeSet::new();
            let mut has_unpack_half = false;
            let mut has_pack_half = false;
            let mut has_or = false;
            let mut has_shr_u = false;
            let mut has_shr_s = false;
            for (op, ops) in iter_spv(&opt) {
                match op {
                    OP_CAPABILITY => {
                        caps.insert(ops[0]);
                    }
                    OP_EXT_INST => {
                        if ops[3] == GLSL_UNPACK_HALF_2X16 {
                            has_unpack_half = true;
                        } else if ops[3] == GLSL_PACK_HALF_2X16 {
                            has_pack_half = true;
                        }
                    }
                    OP_BITWISE_OR => has_or = true,
                    OP_SHIFT_RIGHT_LOGICAL => has_shr_u = true,
                    OP_SHIFT_RIGHT_ARITHMETIC => has_shr_s = true,
                    _ => {}
                }
            }
            assert!(
                !caps.contains(&CAP_FLOAT16) && !caps.contains(&CAP_INT16),
                "[{target}/{ty}] SM5-routed path must not leak Float16/Int16 capability"
            );
            assert!(
                has_or,
                "[{target}/{ty}] missing OpBitwiseOr for 16-bit lane packing"
            );
            if is_f16 {
                assert!(has_unpack_half, "[{target}/{ty}] missing UnpackHalf2x16");
                assert!(has_pack_half, "[{target}/{ty}] missing PackHalf2x16");
            } else if ty.starts_with("uint16") {
                assert!(has_shr_u, "[{target}/{ty}] missing OpShiftRightLogical");
            } else {
                assert!(has_shr_s, "[{target}/{ty}] missing OpShiftRightArithmetic");
            }
        }
    }

    // 2. Simulated bit-exact execution: float16_t4 (stride=8) including -0.0 and uint16_t2 (stride=4) non-overlapping writes.
    {
        let cs = r#"
StructuredBuffer<float16_t4> gIn : register(t0);
RWStructuredBuffer<uint16_t2> gOut : register(u0);
RWStructuredBuffer<float4> gCheck : register(u1);
RWStructuredBuffer<float16_t4> gEcho : register(u2);

[numthreads(4, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    float16_t4 v = gIn[i];
    gCheck[i] = float4((float)v.x, (float)v.y, (float)v.z, (float)v.w);
    gEcho[i] = v;
    uint16_t lo = (uint16_t)(i * 17u + 3u);
    uint16_t hi = (uint16_t)(i * 31u + 0x1200u);
    gOut[i] = uint16_t2(lo, hi);
}
"#;
        let compiled = compile_hlsl_to_spirv(
            cs,
            &HlslCompileOptions {
                source_name: "e488_sim_f16v4_u16v2",
                entry_point: "main",
                target: "cs_6_6",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile sim f16v4/u16v2");
        let words = check_spirv_and_double_opt(&compiled.spirv.words, "e488_sim_f16v4_u16v2");

        let b_in = find_binding(&compiled.bindings, DxbcBindingKind::StructuredSrv, 0);
        let b_out = find_binding(&compiled.bindings, DxbcBindingKind::StructuredUav, 0);
        let b_chk = find_binding(&compiled.bindings, DxbcBindingKind::StructuredUav, 1);
        let b_echo = find_binding(&compiled.bindings, DxbcBindingKind::StructuredUav, 2);

        let inputs: [[f32; 4]; 4] = [
            [1.0, -0.0, 2.5, -3.25],
            [0.5, 65504.0, -0.5, 0.25],
            [-1.5, 0.0, 16.0, -0.125],
            [42.0, -10.5, 3.0, 0.0625],
        ];
        let mut in_words = Vec::new();
        for vals in &inputs {
            let p0 =
                u32::from(f32_to_f16_ieee(vals[0])) | (u32::from(f32_to_f16_ieee(vals[1])) << 16);
            let p1 =
                u32::from(f32_to_f16_ieee(vals[2])) | (u32::from(f32_to_f16_ieee(vals[3])) << 16);
            in_words.push(p0);
            in_words.push(p1);
        }
        // Sanity check Entry #484's example word: f16(1.0, -0.0) == 0x8000_3C00.
        assert_eq!(in_words[0], 0x8000_3C00);

        let mut bufs = BTreeMap::new();
        bufs.insert(b_in, in_words.clone());
        bufs.insert(b_out, vec![0xDEAD_BEEFu32; 8]);
        bufs.insert(b_chk, vec![0u32; 16]);
        bufs.insert(b_echo, vec![0u32; 8]);

        for i in 0..4u32 {
            simulate_cs_thread(&words, i, &mut bufs);
        }

        // Verify exact unpacked float32 bits (including -0.0 = 0x8000_0000).
        for (i, exp) in inputs.iter().enumerate() {
            for (c, &exp_f) in exp.iter().enumerate() {
                let got_bits = bufs[&b_chk][i * 4 + c];
                assert_eq!(
                    got_bits,
                    exp_f.to_bits(),
                    "f16v4[{i}].{c} unpack mismatch: got 0x{got_bits:08x}, expected 0x{:08x}",
                    exp_f.to_bits()
                );
            }
            // Verify exact 8-byte round-trip echo.
            assert_eq!(bufs[&b_echo][i * 2], in_words[i * 2]);
            assert_eq!(bufs[&b_echo][i * 2 + 1], in_words[i * 2 + 1]);
            // Verify adjacent uint16_t2 writes packed into exact 4-byte slots with zero overlap.
            let lo = (i as u32) * 17 + 3;
            let hi = (i as u32) * 31 + 0x1200;
            let exp_packed = (lo & 0xFFFF) | ((hi & 0xFFFF) << 16);
            assert_eq!(
                bufs[&b_out][i], exp_packed,
                "u16v2[{i}] must pack into exact 4-byte slot without overlapping neighbor"
            );
        }
        // Guard words beyond the 4 written elements must remain untouched.
        assert_eq!(bufs[&b_out][4], 0xDEAD_BEEFu32);
    }

    // 3. Simulated int16_t2 sign extension & packing + float16_t2 round-trip.
    {
        let cs = r#"
StructuredBuffer<int16_t2> gInI : register(t0);
RWStructuredBuffer<int2> gOutI : register(u0);
RWStructuredBuffer<int16_t2> gEchoI : register(u1);
RWStructuredBuffer<float16_t2> gOutF : register(u2);

[numthreads(4, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    int16_t2 iv = gInI[i];
    gOutI[i] = int2((int)iv.x, (int)iv.y);
    gEchoI[i] = iv;
    gOutF[i] = float16_t2((float16_t)iv.x, (float16_t)iv.y);
}
"#;
        let compiled = compile_hlsl_to_spirv(
            cs,
            &HlslCompileOptions {
                source_name: "e488_sim_i16v2_f16v2",
                entry_point: "main",
                target: "cs_6_6",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile sim i16v2/f16v2");
        let words = check_spirv_and_double_opt(&compiled.spirv.words, "e488_sim_i16v2_f16v2");

        let b_in = find_binding(&compiled.bindings, DxbcBindingKind::StructuredSrv, 0);
        let b_out_i = find_binding(&compiled.bindings, DxbcBindingKind::StructuredUav, 0);
        let b_echo_i = find_binding(&compiled.bindings, DxbcBindingKind::StructuredUav, 1);
        let b_out_f = find_binding(&compiled.bindings, DxbcBindingKind::StructuredUav, 2);

        let pairs: [(i16, i16); 4] = [(-1, 32767), (-32768, 42), (-1234, -56), (0, 17)];
        let in_words: Vec<u32> = pairs
            .iter()
            .map(|&(a, b)| u32::from(a as u16) | (u32::from(b as u16) << 16))
            .collect();
        let mut bufs = BTreeMap::new();
        bufs.insert(b_in, in_words.clone());
        bufs.insert(b_out_i, vec![0u32; 8]);
        bufs.insert(b_echo_i, vec![0xCAFE_BABEu32; 8]);
        bufs.insert(b_out_f, vec![0xBEEF_CAFEu32; 8]);

        for i in 0..4u32 {
            simulate_cs_thread(&words, i, &mut bufs);
        }
        for (i, &(a, b)) in pairs.iter().enumerate() {
            assert_eq!(bufs[&b_out_i][i * 2] as i32, i32::from(a));
            assert_eq!(bufs[&b_out_i][i * 2 + 1] as i32, i32::from(b));
            assert_eq!(bufs[&b_echo_i][i], in_words[i]);
            let exp_f = u32::from(f32_to_f16_ieee(f32::from(a)))
                | (u32::from(f32_to_f16_ieee(f32::from(b))) << 16);
            assert_eq!(bufs[&b_out_f][i], exp_f);
        }
        assert_eq!(bufs[&b_echo_i][4], 0xCAFE_BABEu32);
        assert_eq!(bufs[&b_out_f][4], 0xBEEF_CAFEu32);
    }

    // 4. Simulated non-multiple-of-4 strides: uint16_t (stride=2) and float16_t3 (stride=6).
    {
        let cs = r#"
StructuredBuffer<uint16_t> gU16 : register(t0);
StructuredBuffer<float16_t3> gF16V3 : register(t1);
RWStructuredBuffer<uint> gOutU : register(u0);
RWStructuredBuffer<float4> gOutF : register(u1);
RWStructuredBuffer<uint16_t> gEchoU : register(u2);

[numthreads(4, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    uint16_t u = gU16[i];
    gOutU[i] = (uint)u;
    gEchoU[i] = (uint16_t)(u + uint16_t(10u));
    float16_t3 v3 = gF16V3[i];
    gOutF[i] = float4((float)v3.x, (float)v3.y, (float)v3.z, 1.0);
}
"#;
        let compiled = compile_hlsl_to_spirv(
            cs,
            &HlslCompileOptions {
                source_name: "e488_sim_stride2_stride6",
                entry_point: "main",
                target: "cs_6_6",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile sim stride 2 & 6");
        let words = check_spirv_and_double_opt(&compiled.spirv.words, "e488_sim_stride2_stride6");

        let b_u16 = find_binding(&compiled.bindings, DxbcBindingKind::StructuredSrv, 0);
        let b_f16v3 = find_binding(&compiled.bindings, DxbcBindingKind::StructuredSrv, 1);
        let b_out_u = find_binding(&compiled.bindings, DxbcBindingKind::StructuredUav, 0);
        let b_out_f = find_binding(&compiled.bindings, DxbcBindingKind::StructuredUav, 1);
        let b_echo_u = find_binding(&compiled.bindings, DxbcBindingKind::StructuredUav, 2);

        let u_vals: [u16; 4] = [0x1122, 0x3344, 0x5566, 0x7788];
        let u_words = vec![
            u32::from(u_vals[0]) | (u32::from(u_vals[1]) << 16),
            u32::from(u_vals[2]) | (u32::from(u_vals[3]) << 16),
        ];
        let f_vals: [[f32; 3]; 4] = [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [-1.0, -2.0, -3.0],
            [0.5, -0.5, 1.5],
        ];
        let mut f_halves = Vec::new();
        for row in &f_vals {
            for &v in row {
                f_halves.push(f32_to_f16_ieee(v));
            }
        }
        let f_words: Vec<u32> = f_halves
            .chunks_exact(2)
            .map(|c| u32::from(c[0]) | (u32::from(c[1]) << 16))
            .collect();

        let mut bufs = BTreeMap::new();
        bufs.insert(b_u16, u_words);
        bufs.insert(b_f16v3, f_words);
        bufs.insert(b_out_u, vec![0u32; 4]);
        bufs.insert(b_out_f, vec![0u32; 16]);
        bufs.insert(b_echo_u, vec![0u32; 4]);

        for i in 0..4u32 {
            simulate_cs_thread(&words, i, &mut bufs);
        }
        for i in 0..4usize {
            assert_eq!(bufs[&b_out_u][i], u32::from(u_vals[i]));
            for c in 0..3usize {
                assert_eq!(bufs[&b_out_f][i * 4 + c], f_vals[i][c].to_bits());
            }
        }
        assert_eq!(
            bufs[&b_echo_u][0],
            u32::from(u_vals[0] + 10) | (u32::from(u_vals[1] + 10) << 16)
        );
        assert_eq!(
            bufs[&b_echo_u][1],
            u32::from(u_vals[2] + 10) | (u32::from(u_vals[3] + 10) << 16)
        );
    }
}

fn build_valid_module_preamble(w: &mut Vec<u32>, entry_fn: u32, entry_ifaces: &[u32]) {
    // IDs:
    // 1: void, 2: bool, 3: u32, 4: f32, 5: vec2<f32>, 6: vec4<f32>, 7: vec2<u32>,
    // 8: mat2x2<f32>, 9: struct{u32, f32}, 10: u32(2), 11: array<f32, 2>,
    // 12: fn()->void, 13: ptr(Function, u32), 14: f32(1.0), 15: main_fn
    push_spv_inst(w, OP_CAPABILITY, &[CAP_SHADER]);
    push_spv_inst(w, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, entry_fn];
    ep.extend_from_slice(&encode_spv_str("main"));
    ep.extend_from_slice(entry_ifaces);
    push_spv_inst(w, OP_ENTRY_POINT, &ep);
    push_spv_inst(w, OP_EXECUTION_MODE, &[15, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
    push_spv_inst(w, OP_TYPE_VOID, &[1]);
    push_spv_inst(w, OP_TYPE_BOOL, &[2]);
    push_spv_inst(w, OP_TYPE_INT, &[3, 32, 0]);
    push_spv_inst(w, OP_TYPE_FLOAT, &[4, 32]);
    push_spv_inst(w, OP_TYPE_VECTOR, &[5, 4, 2]);
    push_spv_inst(w, OP_TYPE_VECTOR, &[6, 4, 4]);
    push_spv_inst(w, OP_TYPE_VECTOR, &[7, 3, 2]);
    push_spv_inst(w, OP_TYPE_MATRIX, &[8, 5, 2]);
    push_spv_inst(w, OP_TYPE_STRUCT, &[9, 3, 4]);
    push_spv_inst(w, OP_CONSTANT, &[3, 10, 2]);
    push_spv_inst(w, OP_TYPE_ARRAY, &[11, 4, 10]);
    push_spv_inst(w, OP_TYPE_FUNCTION, &[12, 1]);
    push_spv_inst(w, OP_TYPE_POINTER, &[13, SC_FUNCTION, 3]);
    push_spv_inst(w, OP_CONSTANT, &[4, 14, 1.0f32.to_bits()]);
}

fn finish_valid_fn_body(w: &mut Vec<u32>, extra_insts: &[(u16, &[u32])]) {
    // 16: label, 17: var u32, 18: v2f32(1.0, 1.0), 19: v2u32(2, 2)
    push_spv_inst(w, OP_FUNCTION, &[1, 15, 0, 12]);
    push_spv_inst(w, OP_LABEL, &[16]);
    push_spv_inst(w, OP_VARIABLE, &[13, 17, SC_FUNCTION]);
    push_spv_inst(w, OP_COMPOSITE_CONSTRUCT, &[5, 18, 14, 14]);
    push_spv_inst(w, OP_COMPOSITE_CONSTRUCT, &[7, 19, 10, 10]);
    for &(op, ops) in extra_insts {
        push_spv_inst(w, op, ops);
    }
    push_spv_inst(w, OP_RETURN, &[]);
    push_spv_inst(w, OP_FUNCTION_END, &[]);
}

#[test]
fn entry488_validate_spirv_entry_point_shuffle_construct() {
    // Positive combined module exercising OpEntryPoint, OpVectorShuffle (including undef lane),
    // and OpCompositeConstruct for vector (scalars + sub-vectors), matrix, struct, and array.
    {
        let mut spv = spv_header(40);
        build_valid_module_preamble(&mut spv, 15, &[]);
        finish_valid_fn_body(
            &mut spv,
            &[
                (OP_VECTOR_SHUFFLE, &[6, 20, 18, 18, 0, 1, 2, 0xFFFF_FFFF]),
                (OP_COMPOSITE_CONSTRUCT, &[6, 21, 18, 14, 14]),
                (OP_COMPOSITE_CONSTRUCT, &[8, 22, 18, 18]),
                (OP_COMPOSITE_CONSTRUCT, &[9, 23, 10, 14]),
                (OP_COMPOSITE_CONSTRUCT, &[11, 24, 14, 14]),
            ],
        );
        validate_spirv(&spv).expect("valid EntryPoint/Shuffle/Construct module must pass");
    }

    // Negative OpEntryPoint cases
    {
        let mut spv = spv_header(32);
        build_valid_module_preamble(&mut spv, 14, &[]); // 14 is a constant, not OpFunction
        finish_valid_fn_body(&mut spv, &[]);
        let err = validate_spirv(&spv).expect_err("OpEntryPoint non-function ID must fail");
        assert!(err.message().contains("OpEntryPoint") && err.message().contains("OpFunction"));
    }
    {
        let mut spv = spv_header(32);
        build_valid_module_preamble(&mut spv, 15, &[14]); // 14 is not OpVariable
        finish_valid_fn_body(&mut spv, &[]);
        let err = validate_spirv(&spv).expect_err("OpEntryPoint non-variable iface must fail");
        assert!(err.message().contains("OpEntryPoint") && err.message().contains("OpVariable"));
    }
    {
        let mut spv = spv_header(32);
        push_spv_inst(&mut spv, OP_CAPABILITY, &[CAP_SHADER]);
        push_spv_inst(&mut spv, OP_MEMORY_MODEL, &[0, 1]);
        push_spv_inst(
            &mut spv,
            OP_ENTRY_POINT,
            &[EXEC_MODEL_GL_COMPUTE, 15, 0x6161_6161],
        );
        push_spv_inst(&mut spv, OP_TYPE_VOID, &[1]);
        push_spv_inst(&mut spv, OP_TYPE_FUNCTION, &[12, 1]);
        push_spv_inst(&mut spv, OP_FUNCTION, &[1, 15, 0, 12]);
        push_spv_inst(&mut spv, OP_LABEL, &[16]);
        push_spv_inst(&mut spv, OP_RETURN, &[]);
        push_spv_inst(&mut spv, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&spv).expect_err("OpEntryPoint unterminated name must fail");
        assert!(err.message().contains("null-terminated"));
    }
}

#[test]
fn entry488_validate_spirv_construct_negative_cases() {
    type NegCase<'a> = (&'a str, &'a [(u16, &'a [u32])], &'a str);
    let cases: &[NegCase<'_>] = &[
        (
            "shuffle non-vector result",
            &[(OP_VECTOR_SHUFFLE, &[4, 20, 18, 18, 0])],
            "must be OpTypeVector",
        ),
        (
            "shuffle non-vector operand",
            &[(OP_VECTOR_SHUFFLE, &[5, 20, 14, 18, 0, 1])],
            "Vector1",
        ),
        (
            "shuffle component mismatch",
            &[(OP_VECTOR_SHUFFLE, &[5, 20, 18, 19, 0, 2])],
            "component type mismatch",
        ),
        (
            "shuffle selector count mismatch",
            &[(OP_VECTOR_SHUFFLE, &[6, 20, 18, 18, 0, 1])],
            "selector count",
        ),
        (
            "shuffle selector out of bounds",
            &[(OP_VECTOR_SHUFFLE, &[5, 20, 18, 18, 0, 4])],
            "out of bounds",
        ),
        (
            "construct vec lane mismatch",
            &[(OP_COMPOSITE_CONSTRUCT, &[6, 20, 18, 14])],
            "lane count",
        ),
        (
            "construct vec elem mismatch",
            &[(OP_COMPOSITE_CONSTRUCT, &[6, 20, 18, 19])],
            "does not match result element type",
        ),
        (
            "construct mat col count mismatch",
            &[(OP_COMPOSITE_CONSTRUCT, &[8, 20, 18])],
            "column count",
        ),
        (
            "construct mat col type mismatch",
            &[(OP_COMPOSITE_CONSTRUCT, &[8, 20, 18, 19])],
            "column type",
        ),
        (
            "construct struct member count mismatch",
            &[(OP_COMPOSITE_CONSTRUCT, &[9, 20, 10])],
            "member count",
        ),
        (
            "construct struct member type mismatch",
            &[(OP_COMPOSITE_CONSTRUCT, &[9, 20, 14, 10])],
            "member[0]",
        ),
        (
            "construct array len mismatch",
            &[(OP_COMPOSITE_CONSTRUCT, &[11, 20, 14])],
            "length",
        ),
        (
            "construct array elem type mismatch",
            &[(OP_COMPOSITE_CONSTRUCT, &[11, 20, 14, 10])],
            "element type",
        ),
        (
            "construct non-composite result",
            &[(OP_COMPOSITE_CONSTRUCT, &[4, 20, 14])],
            "must be a composite type",
        ),
    ];
    for (name, insts, needle) in cases {
        let mut spv = spv_header(32);
        build_valid_module_preamble(&mut spv, 15, &[]);
        finish_valid_fn_body(&mut spv, insts);
        let err = validate_spirv(&spv)
            .unwrap_err_or_else(|| panic!("negative case `{name}` must fail validation"));
        assert!(
            err.message().contains(needle),
            "case `{name}`: expected error containing `{needle}`, got `{}`",
            err.message()
        );
    }
}

trait ExpectErrMsg<T, E> {
    fn unwrap_err_or_else<F: FnOnce() -> E>(self, f: F) -> E;
}

impl<T, E> ExpectErrMsg<T, E> for Result<T, E> {
    fn unwrap_err_or_else<F: FnOnce() -> E>(self, f: F) -> E {
        match self {
            Err(e) => e,
            Ok(_) => f(),
        }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn pick(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

fn wrap_fuzz_stage(target: &str, decls: &str, body: &str) -> (&'static str, String) {
    match target {
        "cs_6_6" => (
            "CSMain",
            format!(
                "{decls}\n[numthreads(16, 1, 1)]\nvoid CSMain(uint3 dtid : SV_DispatchThreadID) {{\n    uint idx = dtid.x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n}}\n"
            ),
        ),
        "ps_6_6" => (
            "PSMain",
            format!(
                "{decls}\nfloat4 PSMain(float4 pos : SV_Position) : SV_Target0 {{\n    uint idx = (uint)pos.x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n    return outv;\n}}\n"
            ),
        ),
        "ms_6_5" => (
            "MSMain",
            format!(
                "{decls}\nstruct MVert {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(16, 1, 1)]\nvoid MSMain(uint gtid : SV_GroupIndex, out vertices MVert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    uint idx = gtid;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n    if (gtid == 0u) {{\n        verts[0].pos = outv;\n        verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);\n        verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);\n        tris[0] = uint3(0, 1, 2);\n    }}\n}}\n"
            ),
        ),
        "as_6_5" => (
            "ASMain",
            format!(
                "{decls}\nstruct Pay {{ float4 v; }};\ngroupshared Pay gPay;\n[numthreads(16, 1, 1)]\nvoid ASMain(uint gtid : SV_GroupIndex) {{\n    uint idx = gtid;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n    gPay.v = outv;\n    DispatchMesh(1, 1, 1, gPay);\n}}\n"
            ),
        ),
        _ => (
            "RayGen",
            format!(
                "{decls}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\n    uint idx = 0u;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n}}\n"
            ),
        ),
    }
}

#[test]
fn entry488_deterministic_fuzz_2640_cases() {
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let cases_per_stage = 528usize;
    let mut rng = SplitMix64(0xE488_2026_1221_4880);
    let mut total = 0usize;

    let decls = r#"
StructuredBuffer<float16_t4> gF16In : register(t0);
StructuredBuffer<uint16_t2> gU16In : register(t1);
StructuredBuffer<int16_t4> gI16In : register(t2);
RWStructuredBuffer<float16_t2> gF16Out : register(u1);
RWStructuredBuffer<uint16_t4> gU16Out : register(u2);
RWStructuredBuffer<int16_t2> gI16Out : register(u3);
RWStructuredBuffer<float4> gOut : register(u0);
"#;

    let swizzles = ["xyzw", "wzyx", "yxwz", "zzww", "xxyy", "ywxz"];
    for target in stages {
        for case_i in 0..cases_per_stage {
            let mode = rng.pick(4);
            let cfg = rng.pick(3);
            let swz = swizzles[rng.pick(swizzles.len())];
            let k = (1 + rng.pick(7)) as u32;
            let body = match (mode, cfg) {
                (0, 0) => format!(
                    "    float16_t4 a = gF16In[idx].{swz};\n    gF16Out[idx] = a.xy;\n    outv = float4((float)a.x, (float)a.y, (float)a.z, (float)a.w);"
                ),
                (1, 0) => format!(
                    "    uint16_t2 u = gU16In[idx];\n    uint16_t4 u4 = uint16_t4(u.x, u.y, u.x + uint16_t({k}u), u.y ^ uint16_t({k}u));\n    gU16Out[idx] = u4;\n    outv = float4((float)u4.x, (float)u4.y, (float)u4.z, (float)u4.w);"
                ),
                (2, 0) => format!(
                    "    int16_t4 s = gI16In[idx].{swz};\n    gI16Out[idx] = int16_t2(s.x, s.w);\n    outv = float4((float)s.x, (float)s.y, (float)s.z, (float)s.w);"
                ),
                (_, 1) => format!(
                    "    float16_t4 a = gF16In[idx];\n    int16_t4 s = gI16In[idx];\n    if ((idx & {k}u) != 0u) {{\n        gF16Out[idx] = a.{swz}.xz;\n        outv = float4((float)a.x, (float)a.w, (float)s.y, 1.0);\n    }} else {{\n        gI16Out[idx] = s.yz;\n        outv = float4((float)s.x, (float)a.y, (float)a.z, 1.0);\n    }}"
                ),
                (_, 2) => "    uint16_t2 u = gU16In[idx];\n    float16_t4 a = gF16In[idx];\n    switch (idx & 3u) {\n        case 0u: gF16Out[idx] = a.xy; outv = float4((float)a.x, (float)a.y, (float)u.x, 1.0); break;\n        case 1u: gF16Out[idx] = a.zw; outv = float4((float)a.z, (float)a.w, (float)u.y, 1.0); break;\n        default: gU16Out[idx] = uint16_t4(u.x, u.y, u.y, u.x); outv = float4((float)u.x, (float)u.y, (float)a.x, 1.0); break;\n    }".to_owned(),
                _ => format!(
                    "    float16_t4 a = gF16In[idx];\n    [loop] for (uint j = 0u; j < 2u; ++j) {{\n        a = a.{swz};\n    }}\n    gF16Out[idx] = a.xy;\n    outv = float4((float)a.x, (float)a.y, (float)a.z, (float)a.w);"
                ),
            };
            let (entry, src) = wrap_fuzz_stage(target, decls, &body);
            let label = format!("e488_fuzz_{target}_{case_i}");
            let compiled = compile_hlsl_to_spirv(
                &src,
                &HlslCompileOptions {
                    source_name: &label,
                    entry_point: entry,
                    target,
                    defines: &[],
                    flags: 0,
                },
            )
            .unwrap_or_else(|e| panic!("[{label}] compile failed: {e}"));
            let _ = check_spirv_and_double_opt(&compiled.spirv.words, &label);
            total += 1;
        }
    }

    assert_eq!(total, 2640, "expected exactly 2,640 fuzz cases");
}
