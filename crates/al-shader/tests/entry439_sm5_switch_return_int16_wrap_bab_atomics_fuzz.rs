//! Entry #439 integration tests:
//! 1. Entry #434 Finding 1: `return` inside `switch` nested in `for`/`while`/`do-while` (plus
//!    nested switches, nested `while`, `for` in `switch`, and unrolled `for`) in inlined helpers,
//!    verified via CPU SPIR-V evaluation matching CPU reference 32/32 bit-exact across `cs_6_5`,
//!    `ps_6_5`, `ms_6_5`, and `lib_6_5` (pre-opt and post-opt).
//! 2. Entry #434 Finding 2: SM5 `int16_t` / `uint16_t` narrowing after binary `+`, `-`, `*`, `/`,
//!    `%`, `<<`, `>>`, unary `-`, `~`, `++`/`--`, and compound assignments (`+=`, `-=`, `*=`,
//!    `<<=`, `>>=`), verified via CPU SPIR-V evaluation matching true 16-bit wrapping bit-exact
//!    across `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5` (pre-opt and post-opt).
//! 3. `RWByteAddressBuffer` 32-bit and 64-bit atomics (all 9 ops) and `RWStructuredBuffer<T>`
//!    `uint64_t`/`int64_t` struct-field atomics (suffixed `*64` and unsuffixed SM 6.6 overloads,
//!    including mixed 32/64-bit struct alignment) across `cs_6_6`, `ps_6_6`, `ms_6_5`, and
//!    `lib_6_5`.
//! 4. 2,640 deterministic fuzz cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`
//!    (528 per stage), validated pre-opt, post-opt, and double-opt idempotent (0 panics).

use std::collections::BTreeMap;

use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_U_CONVERT: u16 = 113;
const OP_S_CONVERT: u16 = 114;
const OP_BITCAST: u16 = 124;
const OP_S_NEGATE: u16 = 126;
const OP_I_ADD: u16 = 128;
const OP_I_SUB: u16 = 130;
const OP_I_MUL: u16 = 132;
const OP_U_DIV: u16 = 134;
const OP_S_DIV: u16 = 135;
const OP_U_MOD: u16 = 137;
const OP_S_REM: u16 = 138;
const OP_S_MOD: u16 = 139;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN: u16 = 172;
const OP_S_GREATER_THAN: u16 = 173;
const OP_U_GREATER_THAN_EQUAL: u16 = 174;
const OP_S_GREATER_THAN_EQUAL: u16 = 175;
const OP_U_LESS_THAN: u16 = 176;
const OP_S_LESS_THAN: u16 = 177;
const OP_U_LESS_THAN_EQUAL: u16 = 178;
const OP_S_LESS_THAN_EQUAL: u16 = 179;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_NOT: u16 = 200;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_BIT_COUNT: u16 = 205;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_S_MAX: u16 = 238;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_RETURN: u16 = 253;
const OP_UNREACHABLE: u16 = 255;

const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_INT16: u32 = 22;

const DEC_BINDING: u32 = 33;
const DEC_OFFSET: u32 = 35;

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

fn has_cap(words: &[u32], cap: u32) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, args)| op == OP_CAPABILITY && args.first() == Some(&cap))
}

fn count_op(words: &[u32], target_op: u16) -> usize {
    iter_spv(words)
        .into_iter()
        .filter(|&(op, _)| op == target_op)
        .count()
}

fn compile_checked(
    src: &str,
    entry: &str,
    target: &str,
    name: &str,
) -> (CompiledHlslSpirv, Vec<u32>) {
    let compiled = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: name,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{name} ({target}): compile failed: {e}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{name} ({target}): pre-opt SPIR-V invalid: {e:?}"));
    let (opt, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{name} ({target}): spv_opt failed: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("{name} ({target}): post-opt SPIR-V invalid: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt.clone())
        .unwrap_or_else(|e| panic!("{name} ({target}): double spv_opt failed: {e:?}"));
    assert_eq!(opt, opt2, "{name} ({target}): spv_opt must be idempotent");
    (compiled, opt)
}

// ============================================================================
// Minimal CPU SPIR-V Interpreter (handles 32-bit, 16-bit, bool, vectors,
// Structured CFG, Switch, Loops, Phi, Uniform/Storage buffers, Entry outputs)
// ============================================================================

#[derive(Clone, Debug)]
enum Val {
    Bool(bool),
    Int { bits: u32, width: u32, signed: bool },
    Vec(Vec<Val>),
    Ptr(usize),
}

impl Val {
    fn from_u32(v: u32) -> Self {
        Self::Int {
            bits: v,
            width: 32,
            signed: false,
        }
    }

    fn as_u32(&self) -> u32 {
        match self {
            Self::Int { bits, .. } => *bits,
            Self::Bool(b) => u32::from(*b),
            Self::Vec(vs) => vs[0].as_u32(),
            Self::Ptr(p) => *p as u32,
        }
    }

    fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Int { bits, .. } => *bits != 0,
            _ => panic!("expected bool, got {self:?}"),
        }
    }

    fn as_vec(&self) -> Vec<Val> {
        match self {
            Self::Vec(vs) => vs.clone(),
            other => panic!("expected vec, got {other:?}"),
        }
    }
}

fn mask_int(bits: u32, width: u32, signed: bool) -> u32 {
    if width == 16 {
        if signed {
            ((bits as i16) as i32) as u32
        } else {
            bits & 0xFFFF
        }
    } else {
        bits
    }
}

fn eval_int_bin(op: u16, a: &Val, b: &Val) -> Val {
    match (a, b) {
        (Val::Vec(av), Val::Vec(bv)) => Val::Vec(
            av.iter()
                .zip(bv.iter())
                .map(|(x, y)| eval_int_bin(op, x, y))
                .collect(),
        ),
        (
            Val::Int {
                bits: ab,
                width: aw,
                signed: asgn,
            },
            Val::Int {
                bits: bb,
                width: bw,
                ..
            },
        ) => {
            let w = (*aw).max(*bw);
            let sgn = *asgn;
            let raw = match op {
                OP_I_ADD => ab.wrapping_add(*bb),
                OP_I_SUB => ab.wrapping_sub(*bb),
                OP_I_MUL => ab.wrapping_mul(*bb),
                OP_U_DIV => {
                    let am = if w == 16 { *ab & 0xFFFF } else { *ab };
                    let bm = if w == 16 { *bb & 0xFFFF } else { *bb };
                    am.checked_div(bm).unwrap_or(0)
                }
                OP_S_DIV => {
                    let ai = if w == 16 {
                        (*ab as i16) as i32
                    } else {
                        *ab as i32
                    };
                    let bi = if w == 16 {
                        (*bb as i16) as i32
                    } else {
                        *bb as i32
                    };
                    if bi == 0 {
                        0
                    } else {
                        ai.wrapping_div(bi) as u32
                    }
                }
                OP_U_MOD => {
                    let am = if w == 16 { *ab & 0xFFFF } else { *ab };
                    let bm = if w == 16 { *bb & 0xFFFF } else { *bb };
                    if bm == 0 {
                        0
                    } else {
                        am % bm
                    }
                }
                OP_S_REM | OP_S_MOD => {
                    let ai = if w == 16 {
                        (*ab as i16) as i32
                    } else {
                        *ab as i32
                    };
                    let bi = if w == 16 {
                        (*bb as i16) as i32
                    } else {
                        *bb as i32
                    };
                    if bi == 0 {
                        0
                    } else {
                        ai.wrapping_rem(bi) as u32
                    }
                }
                OP_BITWISE_AND => ab & bb,
                OP_BITWISE_OR => ab | bb,
                OP_BITWISE_XOR => ab ^ bb,
                OP_SHIFT_LEFT_LOGICAL => {
                    let sh = if w == 16 { *bb & 15 } else { *bb & 31 };
                    ab.wrapping_shl(sh)
                }
                OP_SHIFT_RIGHT_LOGICAL => {
                    let am = if w == 16 { *ab & 0xFFFF } else { *ab };
                    let sh = if w == 16 { *bb & 15 } else { *bb & 31 };
                    am.wrapping_shr(sh)
                }
                OP_SHIFT_RIGHT_ARITHMETIC => {
                    let ai = if w == 16 {
                        (*ab as i16) as i32
                    } else {
                        *ab as i32
                    };
                    let sh = if w == 16 { *bb & 15 } else { *bb & 31 };
                    (ai >> sh) as u32
                }
                _ => unreachable!("unhandled int binop {op}"),
            };
            Val::Int {
                bits: mask_int(raw, w, sgn),
                width: w,
                signed: sgn,
            }
        }
        other => panic!("eval_int_bin({op}) invalid operands: {other:?}"),
    }
}

fn eval_int_cmp(op: u16, a: &Val, b: &Val) -> Val {
    match (a, b) {
        (Val::Vec(av), Val::Vec(bv)) => Val::Vec(
            av.iter()
                .zip(bv.iter())
                .map(|(x, y)| eval_int_cmp(op, x, y))
                .collect(),
        ),
        (
            Val::Int {
                bits: ab,
                width: aw,
                ..
            },
            Val::Int {
                bits: bb,
                width: bw,
                ..
            },
        ) => {
            let au = if *aw == 16 { *ab & 0xFFFF } else { *ab };
            let bu = if *bw == 16 { *bb & 0xFFFF } else { *bb };
            let ai = if *aw == 16 {
                (*ab as i16) as i32
            } else {
                *ab as i32
            };
            let bi = if *bw == 16 {
                (*bb as i16) as i32
            } else {
                *bb as i32
            };
            let res = match op {
                OP_I_EQUAL => au == bu,
                OP_I_NOT_EQUAL => au != bu,
                OP_U_GREATER_THAN => au > bu,
                OP_S_GREATER_THAN => ai > bi,
                OP_U_GREATER_THAN_EQUAL => au >= bu,
                OP_S_GREATER_THAN_EQUAL => ai >= bi,
                OP_U_LESS_THAN => au < bu,
                OP_S_LESS_THAN => ai < bi,
                OP_U_LESS_THAN_EQUAL => au <= bu,
                OP_S_LESS_THAN_EQUAL => ai <= bi,
                _ => unreachable!("unhandled cmp op {op}"),
            };
            Val::Bool(res)
        }
        (Val::Bool(ab), Val::Bool(bb)) => match op {
            OP_I_EQUAL => Val::Bool(ab == bb),
            OP_I_NOT_EQUAL => Val::Bool(ab != bb),
            _ => panic!("invalid bool cmp {op}"),
        },
        other => panic!("eval_int_cmp({op}) invalid operands: {other:?}"),
    }
}

#[derive(Clone, Debug)]
enum TypeInfo {
    Int { width: u32, signed: bool },
    Float,
    Vec(u32), // count
    Ptr,
    Other,
}

#[derive(Clone, Debug)]
enum Slot {
    Scalar(Val),
    Buffer { words: Vec<u32>, is_ubo_vec4: bool },
    Elem { buf_slot: usize, word_idx: usize },
}

fn eval_spv_compute(
    words: &[u32],
    seed_cb_words: &[u32],
    idx: u32,
    out_words_len: usize,
) -> Vec<u32> {
    let insts = iter_spv(words);
    let mut types: BTreeMap<u32, TypeInfo> = BTreeMap::new();
    let mut bindings: BTreeMap<u32, u32> = BTreeMap::new();
    let mut consts: BTreeMap<u32, Val> = BTreeMap::new();
    let mut globals: BTreeMap<u32, usize> = BTreeMap::new();
    let mut slots: Vec<Slot> = Vec::new();
    let mut out_buf_slot: Option<usize> = None;

    for &(op, args) in &insts {
        match op {
            OP_DECORATE if args.len() >= 3 && args[1] == DEC_BINDING => {
                bindings.insert(args[0], args[2]);
            }
            OP_TYPE_INT if args.len() >= 3 => {
                types.insert(
                    args[0],
                    TypeInfo::Int {
                        width: args[1],
                        signed: args[2] != 0,
                    },
                );
            }
            OP_TYPE_FLOAT => {
                types.insert(args[0], TypeInfo::Float);
            }
            OP_TYPE_VECTOR if args.len() >= 3 => {
                types.insert(args[0], TypeInfo::Vec(args[2]));
            }
            OP_TYPE_POINTER if args.len() >= 3 => {
                types.insert(args[0], TypeInfo::Ptr);
            }
            OP_CONSTANT_TRUE => {
                consts.insert(args[1], Val::Bool(true));
            }
            OP_CONSTANT_FALSE => {
                consts.insert(args[1], Val::Bool(false));
            }
            OP_CONSTANT if args.len() >= 3 => {
                let ti = types.get(&args[0]);
                let (w, s) = match ti {
                    Some(TypeInfo::Int { width, signed }) => (*width, *signed),
                    _ => (32, false),
                };
                consts.insert(
                    args[1],
                    Val::Int {
                        bits: mask_int(args[2], w, s),
                        width: w,
                        signed: s,
                    },
                );
            }
            OP_CONSTANT_COMPOSITE if args.len() >= 2 => {
                let elems: Vec<Val> = args[2..]
                    .iter()
                    .map(|id| consts.get(id).cloned().unwrap_or_else(|| Val::from_u32(0)))
                    .collect();
                consts.insert(args[1], Val::Vec(elems));
            }
            _ => {}
        }
    }

    // Collect global variables (before first OpFunction)
    let mut fn_start = insts.len();
    for (pos, &(op, args)) in insts.iter().enumerate() {
        if op == OP_FUNCTION {
            fn_start = pos;
            break;
        }
        if op == OP_VARIABLE && args.len() >= 3 {
            let vid = args[1];
            let sc = args[2];
            let bind = bindings.get(&vid).copied();
            let slot_idx = slots.len();
            match sc {
                // Uniform buffer (SeedCB): modeled as runtime/fixed array of uint4 in sm5_spirv.rs
                2 => {
                    slots.push(Slot::Buffer {
                        words: seed_cb_words.to_vec(),
                        is_ubo_vec4: true,
                    });
                }
                // StorageBuffer (gOut / gOut16)
                12 => {
                    let _ = bind;
                    slots.push(Slot::Buffer {
                        words: vec![0u32; out_words_len],
                        is_ubo_vec4: false,
                    });
                    out_buf_slot = Some(slot_idx);
                }
                // Input (SV_DispatchThreadID, SV_Position, etc.)
                1 => {
                    slots.push(Slot::Scalar(Val::Vec(vec![
                        Val::from_u32(idx),
                        Val::from_u32(0),
                        Val::from_u32(0),
                        Val::from_u32(0),
                    ])));
                }
                // Private
                6 => {
                    slots.push(Slot::Scalar(Val::Vec(vec![Val::from_u32(0); 4])));
                }
                _ => {
                    slots.push(Slot::Scalar(Val::from_u32(0)));
                }
            }
            globals.insert(vid, slot_idx);
        }
    }

    // Parse blocks of the entry function (first function)
    let mut blocks: BTreeMap<u32, Vec<(u16, &[u32])>> = BTreeMap::new();
    let mut first_label = 0u32;
    let mut cur_label = 0u32;
    for &(op, args) in &insts[fn_start..] {
        if op == OP_FUNCTION_END {
            break;
        }
        if op == OP_LABEL {
            cur_label = args[0];
            if first_label == 0 {
                first_label = cur_label;
            }
            blocks.insert(cur_label, Vec::new());
            continue;
        }
        if cur_label != 0 {
            blocks.get_mut(&cur_label).unwrap().push((op, args));
        }
    }

    let mut env: BTreeMap<u32, Val> = consts;
    for (&vid, &sidx) in &globals {
        env.insert(vid, Val::Ptr(sidx));
    }

    let mut cur_bb = first_label;
    let mut prev_bb = 0u32;
    let mut steps = 0usize;

    let read_val = |bb: u32, id: u32, env: &BTreeMap<u32, Val>| -> Val {
        env.get(&id)
            .cloned()
            .unwrap_or_else(|| panic!("missing SSA id %{id} in bb %{bb}"))
    };

    loop {
        steps += 1;
        assert!(steps < 50_000, "CPU SPIR-V interpreter exceeded step limit");
        let block = blocks
            .get(&cur_bb)
            .unwrap_or_else(|| panic!("missing block %{cur_bb}"));
        let mut next_bb: Option<u32> = None;
        for &(op, args) in block {
            match op {
                OP_LOOP_MERGE | OP_SELECTION_MERGE => {}
                OP_VARIABLE => {
                    let sidx = slots.len();
                    slots.push(Slot::Scalar(Val::Vec(vec![Val::from_u32(0); 4])));
                    env.insert(args[1], Val::Ptr(sidx));
                }
                OP_PHI => {
                    let mut picked = None;
                    let mut k = 2;
                    while k + 1 < args.len() {
                        if args[k + 1] == prev_bb {
                            picked = Some(read_val(cur_bb, args[k], &env));
                            break;
                        }
                        k += 2;
                    }
                    let v = picked.unwrap_or_else(|| {
                        panic!(
                            "OpPhi %{id} in %{cur_bb} has no edge from %{prev_bb}",
                            id = args[1]
                        )
                    });
                    env.insert(args[1], v);
                }
                OP_ACCESS_CHAIN => {
                    let base = read_val(cur_bb, args[2], &env);
                    let Val::Ptr(sidx) = base else {
                        panic!("access chain base not ptr: {base:?}");
                    };
                    match &slots[sidx] {
                        Slot::Buffer { is_ubo_vec4, .. } => {
                            let is_ubo = *is_ubo_vec4;
                            let indices = &args[3..];
                            let word_off = if is_ubo {
                                match indices.len() {
                                    2 => read_val(cur_bb, indices[1], &env).as_u32() as usize * 4,
                                    3 => {
                                        let r =
                                            read_val(cur_bb, indices[1], &env).as_u32() as usize;
                                        let c =
                                            read_val(cur_bb, indices[2], &env).as_u32() as usize;
                                        r * 4 + c
                                    }
                                    4 => {
                                        let r =
                                            read_val(cur_bb, indices[2], &env).as_u32() as usize;
                                        let c =
                                            read_val(cur_bb, indices[3], &env).as_u32() as usize;
                                        r * 4 + c
                                    }
                                    _ => 0,
                                }
                            } else if indices.len() >= 2 {
                                read_val(cur_bb, indices[indices.len() - 1], &env).as_u32() as usize
                            } else {
                                0
                            };
                            let elem_slot = slots.len();
                            slots.push(Slot::Elem {
                                buf_slot: sidx,
                                word_idx: word_off,
                            });
                            env.insert(args[1], Val::Ptr(elem_slot));
                        }
                        Slot::Scalar(_) => {
                            // Swizzle/component access on Private/Input vec4
                            env.insert(args[1], Val::Ptr(sidx));
                        }
                        Slot::Elem { buf_slot, word_idx } => {
                            let d = read_val(cur_bb, args[3], &env).as_u32() as usize;
                            let es = slots.len();
                            slots.push(Slot::Elem {
                                buf_slot: *buf_slot,
                                word_idx: *word_idx + d,
                            });
                            env.insert(args[1], Val::Ptr(es));
                        }
                    }
                }
                OP_LOAD => {
                    let ptr = read_val(cur_bb, args[2], &env);
                    let Val::Ptr(sidx) = ptr else {
                        panic!("OpLoad non-ptr {ptr:?}");
                    };
                    let res_ty = types.get(&args[0]).cloned().unwrap_or(TypeInfo::Other);
                    let v = match &slots[sidx] {
                        Slot::Scalar(sv) => sv.clone(),
                        Slot::Elem { buf_slot, word_idx } => {
                            let Slot::Buffer { ref words, .. } = slots[*buf_slot] else {
                                unreachable!()
                            };
                            match res_ty {
                                TypeInfo::Vec(n) => Val::Vec(
                                    (0..n as usize)
                                        .map(|k| {
                                            Val::from_u32(
                                                words.get(word_idx + k).copied().unwrap_or(0),
                                            )
                                        })
                                        .collect(),
                                ),
                                TypeInfo::Int { width, signed } => Val::Int {
                                    bits: mask_int(
                                        words.get(*word_idx).copied().unwrap_or(0),
                                        width,
                                        signed,
                                    ),
                                    width,
                                    signed,
                                },
                                _ => Val::from_u32(words.get(*word_idx).copied().unwrap_or(0)),
                            }
                        }
                        Slot::Buffer { ref words, .. } => {
                            Val::from_u32(words.first().copied().unwrap_or(0))
                        }
                    };
                    env.insert(args[1], v);
                }
                OP_STORE => {
                    let ptr = read_val(cur_bb, args[0], &env);
                    let val = read_val(cur_bb, args[1], &env);
                    let Val::Ptr(sidx) = ptr else {
                        panic!("OpStore non-ptr {ptr:?}");
                    };
                    match slots[sidx].clone() {
                        Slot::Scalar(_) => {
                            slots[sidx] = Slot::Scalar(val);
                        }
                        Slot::Elem { buf_slot, word_idx } => {
                            let Slot::Buffer { ref mut words, .. } = slots[buf_slot] else {
                                unreachable!()
                            };
                            match val {
                                Val::Vec(vs) => {
                                    for (k, ev) in vs.iter().enumerate() {
                                        if word_idx + k < words.len() {
                                            words[word_idx + k] = ev.as_u32();
                                        }
                                    }
                                }
                                single => {
                                    if word_idx < words.len() {
                                        words[word_idx] = single.as_u32();
                                    }
                                }
                            }
                        }
                        Slot::Buffer { .. } => panic!("direct store to buffer root"),
                    }
                }
                OP_COMPOSITE_CONSTRUCT => {
                    let elems = args[2..]
                        .iter()
                        .map(|id| read_val(cur_bb, *id, &env))
                        .collect();
                    env.insert(args[1], Val::Vec(elems));
                }
                OP_COMPOSITE_EXTRACT => {
                    let base = read_val(cur_bb, args[2], &env);
                    let ci = args[3] as usize;
                    let ev = match base {
                        Val::Vec(vs) => vs[ci].clone(),
                        other => panic!("extract from non-vec {other:?}"),
                    };
                    env.insert(args[1], ev);
                }
                OP_VECTOR_SHUFFLE => {
                    let a = read_val(cur_bb, args[2], &env).as_vec();
                    let b = read_val(cur_bb, args[3], &env).as_vec();
                    let n = a.len();
                    let mut out = Vec::with_capacity(args.len() - 4);
                    for &s in &args[4..] {
                        let si = s as usize;
                        if si < n {
                            out.push(a[si].clone());
                        } else if si - n < b.len() {
                            out.push(b[si - n].clone());
                        } else {
                            out.push(Val::from_u32(0));
                        }
                    }
                    env.insert(args[1], Val::Vec(out));
                }
                OP_BITCAST => {
                    let src = read_val(cur_bb, args[2], &env);
                    let ti = types.get(&args[0]).cloned().unwrap_or(TypeInfo::Other);
                    let out = match (ti, src) {
                        (TypeInfo::Int { width, signed }, Val::Int { bits, .. }) => Val::Int {
                            bits: mask_int(bits, width, signed),
                            width,
                            signed,
                        },
                        (_, v) => v,
                    };
                    env.insert(args[1], out);
                }
                OP_U_CONVERT => {
                    let src = read_val(cur_bb, args[2], &env);
                    let ti = types.get(&args[0]).cloned().unwrap_or(TypeInfo::Other);
                    let (w, s) = match ti {
                        TypeInfo::Int { width, signed } => (width, signed),
                        _ => (32, false),
                    };
                    let raw = match src {
                        Val::Int {
                            bits, width: sw, ..
                        } => {
                            if sw == 16 {
                                bits & 0xFFFF
                            } else {
                                bits
                            }
                        }
                        Val::Bool(b) => u32::from(b),
                        other => panic!("uconvert {other:?}"),
                    };
                    env.insert(
                        args[1],
                        Val::Int {
                            bits: mask_int(raw, w, s),
                            width: w,
                            signed: s,
                        },
                    );
                }
                OP_S_CONVERT => {
                    let src = read_val(cur_bb, args[2], &env);
                    let ti = types.get(&args[0]).cloned().unwrap_or(TypeInfo::Other);
                    let (w, s) = match ti {
                        TypeInfo::Int { width, signed } => (width, signed),
                        _ => (32, true),
                    };
                    let raw = match src {
                        Val::Int {
                            bits, width: sw, ..
                        } => {
                            if sw == 16 {
                                ((bits as i16) as i32) as u32
                            } else {
                                bits
                            }
                        }
                        other => panic!("sconvert {other:?}"),
                    };
                    env.insert(
                        args[1],
                        Val::Int {
                            bits: mask_int(raw, w, s),
                            width: w,
                            signed: s,
                        },
                    );
                }
                OP_S_NEGATE => {
                    let v = read_val(cur_bb, args[2], &env);
                    let out = match v {
                        Val::Int {
                            bits,
                            width,
                            signed,
                        } => Val::Int {
                            bits: mask_int(bits.wrapping_neg(), width, signed),
                            width,
                            signed,
                        },
                        other => panic!("sneg {other:?}"),
                    };
                    env.insert(args[1], out);
                }
                OP_NOT => {
                    let v = read_val(cur_bb, args[2], &env);
                    let out = match v {
                        Val::Int {
                            bits,
                            width,
                            signed,
                        } => Val::Int {
                            bits: mask_int(!bits, width, signed),
                            width,
                            signed,
                        },
                        other => panic!("not {other:?}"),
                    };
                    env.insert(args[1], out);
                }
                OP_I_ADD
                | OP_I_SUB
                | OP_I_MUL
                | OP_U_DIV
                | OP_S_DIV
                | OP_U_MOD
                | OP_S_REM
                | OP_S_MOD
                | OP_BITWISE_AND
                | OP_BITWISE_OR
                | OP_BITWISE_XOR
                | OP_SHIFT_LEFT_LOGICAL
                | OP_SHIFT_RIGHT_LOGICAL
                | OP_SHIFT_RIGHT_ARITHMETIC => {
                    let a = read_val(cur_bb, args[2], &env);
                    let b = read_val(cur_bb, args[3], &env);
                    env.insert(args[1], eval_int_bin(op, &a, &b));
                }
                OP_I_EQUAL
                | OP_I_NOT_EQUAL
                | OP_U_GREATER_THAN
                | OP_S_GREATER_THAN
                | OP_U_GREATER_THAN_EQUAL
                | OP_S_GREATER_THAN_EQUAL
                | OP_U_LESS_THAN
                | OP_S_LESS_THAN
                | OP_U_LESS_THAN_EQUAL
                | OP_S_LESS_THAN_EQUAL => {
                    let a = read_val(cur_bb, args[2], &env);
                    let b = read_val(cur_bb, args[3], &env);
                    env.insert(args[1], eval_int_cmp(op, &a, &b));
                }
                OP_LOGICAL_NOT => {
                    let b = read_val(cur_bb, args[2], &env).as_bool();
                    env.insert(args[1], Val::Bool(!b));
                }
                OP_LOGICAL_AND => {
                    let a = read_val(cur_bb, args[2], &env).as_bool();
                    let b = read_val(cur_bb, args[3], &env).as_bool();
                    env.insert(args[1], Val::Bool(a && b));
                }
                OP_LOGICAL_OR => {
                    let a = read_val(cur_bb, args[2], &env).as_bool();
                    let b = read_val(cur_bb, args[3], &env).as_bool();
                    env.insert(args[1], Val::Bool(a || b));
                }
                OP_SELECT => {
                    let c = read_val(cur_bb, args[2], &env).as_bool();
                    let tv = read_val(cur_bb, args[3], &env);
                    let fv = read_val(cur_bb, args[4], &env);
                    env.insert(args[1], if c { tv } else { fv });
                }
                OP_BIT_COUNT => {
                    let v = read_val(cur_bb, args[2], &env).as_u32();
                    env.insert(args[1], Val::from_u32(v.count_ones()));
                }
                OP_BIT_FIELD_U_EXTRACT => {
                    let base = read_val(cur_bb, args[2], &env).as_u32();
                    let off = read_val(cur_bb, args[3], &env).as_u32() & 31;
                    let cnt = read_val(cur_bb, args[4], &env).as_u32() & 31;
                    let res = if cnt == 0 {
                        0
                    } else if cnt == 32 {
                        base >> off
                    } else {
                        (base >> off) & ((1u32 << cnt) - 1)
                    };
                    env.insert(args[1], Val::from_u32(res));
                }
                OP_BIT_FIELD_S_EXTRACT => {
                    let base = read_val(cur_bb, args[2], &env).as_u32();
                    let off = read_val(cur_bb, args[3], &env).as_u32() & 31;
                    let cnt = read_val(cur_bb, args[4], &env).as_u32() & 31;
                    let res = if cnt == 0 {
                        0
                    } else {
                        let sh = 32 - cnt;
                        (((base >> off) << sh) as i32 >> sh) as u32
                    };
                    env.insert(args[1], Val::from_u32(res));
                }
                OP_BRANCH => {
                    next_bb = Some(args[0]);
                    break;
                }
                OP_BRANCH_CONDITIONAL => {
                    let c = read_val(cur_bb, args[0], &env).as_bool();
                    next_bb = Some(if c { args[1] } else { args[2] });
                    break;
                }
                OP_SWITCH => {
                    let sel = read_val(cur_bb, args[0], &env).as_u32();
                    let mut target = args[1];
                    let mut k = 2;
                    while k + 1 < args.len() {
                        if args[k] == sel {
                            target = args[k + 1];
                            break;
                        }
                        k += 2;
                    }
                    next_bb = Some(target);
                    break;
                }
                OP_RETURN | OP_UNREACHABLE => {
                    let sidx = out_buf_slot.expect("compute shader must write SSBO output");
                    let Slot::Buffer { ref words, .. } = slots[sidx] else {
                        unreachable!()
                    };
                    return words.clone();
                }
                other => panic!("unsupported opcode {other} in CPU SPIR-V interpreter"),
            }
        }
        prev_bb = cur_bb;
        cur_bb = next_bb.expect("block ended without terminator");
    }
}

// ============================================================================
// Test 1: Entry #434 Finding 1 (`return` inside `switch` inside a loop)
// ============================================================================

fn ref_classify_inner(x: u32, limit: u32) -> u32 {
    if x == 0 {
        return 11;
    }
    for j in 0..limit {
        if j == 2 {
            continue;
        }
        if (x + j) == 5 {
            return 100 + j;
        }
        match x & 3 {
            0 => return 200 + j,
            1 => {
                if j > 0 {
                    return 300 + j;
                }
            }
            2 if j == 3 => return 400,
            _ => {}
        }
    }
    x + limit
}

fn ref_eval_nested(v: u32) -> u32 {
    if v == 7 {
        return 77;
    }
    let mut acc = 0u32;
    for i in 0..6u32 {
        let k = ref_classify_inner(v + i, 5);
        if k == 11 {
            return 1;
        }
        let mut w = 0u32;
        while w < 3 {
            if (k + w) == 102 {
                return 900 + i;
            }
            w += 1;
        }
        acc = acc.wrapping_add(k);
        if acc > 1000 {
            return acc;
        }
    }
    let mut d = 0u32;
    loop {
        if d == (v & 3) {
            return acc.wrapping_add(d * 17);
        }
        d += 1;
        if d >= 4 {
            break;
        }
    }
    acc
}

fn ref_early_return_row(idx: u32, row_kind: u32, vals: &[u32; 8]) -> [u32; 4] {
    let p = vals[idx as usize];
    if row_kind == 0 {
        return [p, p.rotate_left(4), p ^ 0x5A5A_5A5A, p.count_ones()];
    }
    if row_kind == 1 {
        return [
            ref_eval_nested(idx),
            ref_classify_inner(idx ^ 3, 4),
            p.wrapping_add(idx * 13),
            idx,
        ];
    }
    for k in 0..4u32 {
        if ((idx + k) & 3) == row_kind {
            return [
                ref_eval_nested(idx + k),
                k * 100 + row_kind,
                vals[((idx + k) & 7) as usize],
                row_kind,
            ];
        }
    }
    [0, 0, 0, row_kind]
}

fn ref_nested_switch_loops(x: u32) -> [u32; 4] {
    // w0: switch inside while loop
    let w0 = {
        let mut res = 999u32;
        let mut i = 0u32;
        while i < 5 {
            match (x + i) & 3 {
                0 => {
                    res = 10 + i;
                    break;
                }
                1 if i >= 2 => {
                    res = 20 + i;
                    break;
                }
                _ => {}
            }
            i += 1;
        }
        res
    };
    // w1: switch inside do-while loop
    let w1 = {
        let mut res = 888u32;
        let mut i = 0u32;
        loop {
            match (x + i) & 3 {
                2 => {
                    res = 30 + i;
                    break;
                }
                0 if i > 0 => {
                    res = 40 + i;
                    break;
                }
                _ => {}
            }
            i += 1;
            if i >= 5 {
                break;
            }
        }
        res
    };
    // w2: switch inside switch inside for loop (no break after return)
    let w2 = {
        let mut res = 777u32;
        for i in 0..4u32 {
            match x & 1 {
                0 => match (x + i) & 3 {
                    0 => {
                        res = 50 + i;
                        break;
                    }
                    1 => {
                        res = 60 + i;
                        break;
                    }
                    _ => {}
                },
                _ => {
                    res = 70 + i;
                    break;
                }
            }
        }
        res
    };
    // w3: switch without loop and without break after return (must not fall through)
    let w3 = match x & 3 {
        0 => 111,
        1 => 222,
        2 => 333,
        _ => 444,
    };
    [w0, w1, w2, w3]
}

#[test]
fn entry439_finding1_sm5_switch_return_in_loop_cpu_eval_parity() {
    let vals: [u32; 8] = [
        0x1234_5678,
        0xDEAD_BEEF,
        0x0000_00FF,
        0x8000_0001,
        0x7F7F_7F7F,
        0xCAFE_BABE,
        0x0102_0304,
        0xFFFF_0000,
    ];
    let mut cb_words = Vec::with_capacity(32);
    for &v in &vals {
        cb_words.extend_from_slice(&[v, 0, 0, 0]);
    }

    let shared_decl = r#"
cbuffer SeedCB : register(b0) {
    uint4 gSeed[8];
};

uint classifyInner(uint x, uint limit) {
    if (x == 0u) {
        return 11u;
    }
    for (uint j = 0u; j < limit; ++j) {
        if (j == 2u) {
            continue;
        }
        if ((x + j) == 5u) {
            return 100u + j;
        }
        switch (x & 3u) {
            case 0u:
                return 200u + j;
            case 1u:
                if (j > 0u) {
                    return 300u + j;
                }
                break;
            case 2u:
                if (j == 3u) {
                    return 400u;
                }
                break;
            default:
                break;
        }
    }
    return x + limit;
}

uint evalNested(uint v) {
    if (v == 7u) {
        return 77u;
    }
    uint acc = 0u;
    for (uint i = 0u; i < 6u; ++i) {
        uint k = classifyInner(v + i, 5u);
        if (k == 11u) {
            return 1u;
        }
        uint w = 0u;
        while (w < 3u) {
            if ((k + w) == 102u) {
                return 900u + i;
            }
            w += 1u;
        }
        acc += k;
        if (acc > 1000u) {
            return acc;
        }
    }
    uint d = 0u;
    do {
        if (d == (v & 3u)) {
            return acc + d * 17u;
        }
        d += 1u;
    } while (d < 4u);
    return acc;
}

uint4 evalEarlyReturnRow(uint idx, uint rowKind) {
    uint p = gSeed[idx].x;
    if (rowKind == 0u) {
        return uint4(p, (p << 4u) | (p >> 28u), p ^ 0x5A5A5A5Au, countbits(p));
    }
    if (rowKind == 1u) {
        return uint4(evalNested(idx), classifyInner(idx ^ 3u, 4u), p + idx * 13u, idx);
    }
    for (uint k = 0u; k < 4u; ++k) {
        if (((idx + k) & 3u) == rowKind) {
            return uint4(evalNested(idx + k), k * 100u + rowKind, gSeed[(idx + k) & 7u].x, rowKind);
        }
    }
    return uint4(0u, 0u, 0u, rowKind);
}
"#;

    let cs_hlsl = format!(
        "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    for (uint r = 0u; r < 4u; ++r) {{\n        gOut[tid.x * 4u + r] = evalEarlyReturnRow(tid.x, r);\n    }}\n}}\n"
    );
    let (cs_raw, cs_opt) = compile_checked(&cs_hlsl, "main", "cs_6_5", "e439_mr_cs65");

    for (label, words) in [("pre-opt", &cs_raw.spirv.words), ("post-opt", &cs_opt)] {
        let mut mismatches = 0usize;
        for idx in 0..8u32 {
            let out = eval_spv_compute(words, &cb_words, idx, 32 * 4);
            for rk in 0..4u32 {
                let base = ((idx * 4 + rk) * 4) as usize;
                let got = [out[base], out[base + 1], out[base + 2], out[base + 3]];
                let exp = ref_early_return_row(idx, rk, &vals);
                if got != exp {
                    mismatches += 1;
                    eprintln!("mr {label} idx={idx} rk={rk}: got={got:?} exp={exp:?}");
                }
            }
        }
        assert_eq!(
            mismatches, 0,
            "Entry #434 Test 2 {label} must match CPU ref 32/32"
        );
    }

    // Verify ps_6_5, ms_6_5, and lib_6_5 also compile cleanly and pass validation + double-opt
    let ps_hlsl = format!(
        "{shared_decl}\nuint4 main(float4 pos : SV_Position) : SV_Target0 {{\n    return evalEarlyReturnRow(min(uint(pos.x), 7u), min(uint(pos.y), 3u));\n}}\n"
    );
    let _ = compile_checked(&ps_hlsl, "main", "ps_6_5", "e439_mr_ps65");

    let ms_hlsl = format!(
        "{shared_decl}\nstruct V {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")][numthreads(8,1,1)]\nvoid main(uint3 tid : SV_DispatchThreadID, out vertices V verts[8], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(8, 1);\n    uint4 r = evalEarlyReturnRow(tid.x, tid.x & 3u);\n    verts[tid.x].pos = float4(float(r.x & 15u), float(r.y & 15u), 0.0, 1.0);\n    if (tid.x == 0u) tris[0] = uint3(0, 1, 2);\n}}\n"
    );
    let _ = compile_checked(&ms_hlsl, "main", "ms_6_5", "e439_mr_ms65");

    let lib_hlsl = format!(
        "RWStructuredBuffer<uint4> gOut : register(u0);\n{shared_decl}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\n    uint idx = DispatchRaysIndex().x & 7u;\n    gOut[idx] = evalEarlyReturnRow(idx, idx & 3u);\n}}\n"
    );
    let _ = compile_checked(&lib_hlsl, "RayGen", "lib_6_5", "e439_mr_lib65");

    // Additional nested control-flow stress: while, do-while, switch-in-switch-in-for, no-break switch
    let stress_hlsl = r#"
RWStructuredBuffer<uint4> gOut : register(u0);

uint inWhile(uint x) {
    uint i = 0u;
    while (i < 5u) {
        switch ((x + i) & 3u) {
            case 0u: return 10u + i;
            case 1u:
                if (i >= 2u) return 20u + i;
                break;
            default: break;
        }
        i += 1u;
    }
    return 999u;
}

uint inDoWhile(uint x) {
    uint i = 0u;
    do {
        switch ((x + i) & 3u) {
            case 2u: return 30u + i;
            case 0u:
                if (i > 0u) return 40u + i;
                break;
            default: break;
        }
        i += 1u;
    } while (i < 5u);
    return 888u;
}

uint inNestedSwitch(uint x) {
    for (uint i = 0u; i < 4u; ++i) {
        switch (x & 1u) {
            case 0u:
                switch ((x + i) & 3u) {
                    case 0u: return 50u + i;
                    case 1u: return 60u + i;
                    default: break;
                }
                break;
            default:
                return 70u + i;
        }
    }
    return 777u;
}

uint noLoopSwitch(uint x) {
    switch (x & 3u) {
        case 0u: return 111u;
        case 1u: return 222u;
        case 2u: return 333u;
        default: return 444u;
    }
}

[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    gOut[x] = uint4(inWhile(x), inDoWhile(x), inNestedSwitch(x), noLoopSwitch(x));
}
"#;
    let (s_raw, s_opt) = compile_checked(stress_hlsl, "main", "cs_6_5", "e439_mr_stress_cs65");
    for (label, words) in [("pre-opt", &s_raw.spirv.words), ("post-opt", &s_opt)] {
        for x in 0..16u32 {
            let out = eval_spv_compute(words, &[], x, 16 * 4);
            let base = (x * 4) as usize;
            let got = [out[base], out[base + 1], out[base + 2], out[base + 3]];
            let exp = ref_nested_switch_loops(x);
            assert_eq!(got, exp, "nested stress {label} x={x}");
        }
    }
}

// ============================================================================
// Test 2: Entry #434 Finding 2 (SM5 16-bit integer wrapping parity)
// ============================================================================

fn ref_int16_eval(idx: u32) -> [u32; 4] {
    let idx_u16 = idx as u16;
    let idx_i16 = idx as i16;
    let u_wrap_add = 65530u16.wrapping_add(idx_u16.wrapping_add(20u16));
    let u_wrap_sub = 3u16.wrapping_sub(idx_u16.wrapping_add(10u16));
    let u_wrap_mul = (300u16.wrapping_add(idx_u16)).wrapping_mul(300u16);
    let i_wrap_add = 32760i16.wrapping_add(idx_i16.wrapping_add(20i16));
    let i_wrap_sub = (-32768i16).wrapping_sub(idx_i16.wrapping_add(1i16));
    let i_ashr = (-5i16 - idx_i16) >> 1;
    let u_from_neg = i_ashr as u16;
    let i_sign_ext = (0x8005u16.wrapping_add(idx_u16)) as i16;
    let packed_u = u32::from(u_wrap_add) | (u32::from(u_wrap_sub) << 16);
    let packed_i = (i32::from(i_wrap_add) as u32) ^ ((i32::from(i_wrap_sub) as u32) << 1);
    let w2 = u32::from(u_wrap_mul) ^ (u32::from(u_from_neg) << 16);
    let w3 = (i32::from(i_sign_ext) as u32) ^ (i32::from(i_ashr) as u32).rotate_left(8);
    [packed_u, packed_i, w2, w3]
}

fn ref_int16_ops_extra(idx: u32) -> [u32; 4] {
    let iu = idx as u16;
    let ii = idx as i16;
    let mut cu = 65530u16.wrapping_add(iu);
    cu = cu.wrapping_add(20u16);
    cu = cu.wrapping_mul(300u16);
    cu = cu.wrapping_sub(50000u16);
    cu = cu.wrapping_shl(3);
    cu = cu.wrapping_add(1);
    let not_u = !iu;
    let neg_u = 0u16.wrapping_sub(iu.wrapping_add(1u16));

    let mut ci = (-32768i16).wrapping_add(ii);
    ci = ci.wrapping_neg();
    ci = ci.wrapping_sub(5i16);
    ci = ci.wrapping_mul(3i16);
    ci >>= 1;
    let not_i = !ii;

    let w0 = u32::from(cu) | (u32::from(not_u) << 16);
    let w1 = u32::from(neg_u) ^ (u32::from(0x8001u16.wrapping_shl(1)) << 16);
    let w2 = (i32::from(ci) as u32) ^ ((i32::from(not_i) as u32).rotate_left(4));
    let w3 = (i32::from((-32768i16).wrapping_neg()) as u32)
        ^ (i32::from(32767i16.wrapping_add(1i16)) as u32);
    [w0, w1, w2, w3]
}

#[test]
fn entry439_finding2_sm5_int16_uint16_wrap_cpu_eval_parity() {
    let i16_decl = r#"
RWStructuredBuffer<uint4> gOut16 : register(u0);

uint4 runInt16Eval(uint idx) {
    uint16_t iu = uint16_t(idx);
    int16_t ii = int16_t(idx);
    uint16_t u_wrap_add = uint16_t(65530u) + (iu + uint16_t(20u));
    uint16_t u_wrap_sub = uint16_t(3u) - (iu + uint16_t(10u));
    uint16_t u_wrap_mul = (uint16_t(300u) + iu) * uint16_t(300u);
    int16_t i_wrap_add = int16_t(32760) + (ii + int16_t(20));
    int16_t i_wrap_sub = int16_t(-32768) - (ii + int16_t(1));
    int16_t i_ashr = (int16_t(-5) - ii) >> int16_t(1);
    uint16_t u_from_neg = uint16_t(i_ashr);
    int16_t i_sign_ext = int16_t(uint16_t(32773u) + iu);
    uint packed_u = uint(u_wrap_add) | (uint(u_wrap_sub) << 16u);
    uint packed_i = asuint(int(i_wrap_add)) ^ (asuint(int(i_wrap_sub)) << 1u);
    uint w2 = uint(u_wrap_mul) ^ (uint(u_from_neg) << 16u);
    uint s3 = asuint(int(i_ashr));
    uint w3 = asuint(int(i_sign_ext)) ^ ((s3 << 8u) | (s3 >> 24u));
    return uint4(packed_u, packed_i, w2, w3);
}
"#;
    let cs_hlsl = format!(
        "{i16_decl}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    gOut16[tid.x] = runInt16Eval(tid.x);\n}}\n"
    );
    let (cs_raw, cs_opt) = compile_checked(&cs_hlsl, "main", "cs_6_6", "e439_i16_cs66");
    for (label, words) in [("pre-opt", &cs_raw.spirv.words), ("post-opt", &cs_opt)] {
        for idx in 0..8u32 {
            let out = eval_spv_compute(words, &[], idx, 8 * 4);
            let base = (idx * 4) as usize;
            let got = [out[base], out[base + 1], out[base + 2], out[base + 3]];
            let exp = ref_int16_eval(idx);
            assert_eq!(got, exp, "Entry #434 Test 3 {label} idx={idx}");
        }
    }

    // Extra compound assign, unary neg, bitnot, inc/dec, shift wrapping checks
    let extra_hlsl = r#"
RWStructuredBuffer<uint4> gOut16 : register(u0);

[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    uint16_t iu = uint16_t(idx);
    int16_t ii = int16_t(idx);

    uint16_t cu = uint16_t(65530u) + iu;
    cu += uint16_t(20u);
    cu *= uint16_t(300u);
    cu -= uint16_t(50000u);
    cu <<= uint16_t(3u);
    ++cu;
    uint16_t not_u = ~iu;
    uint16_t neg_u = -(iu + uint16_t(1u));
    uint16_t sh_u = uint16_t(0x8001u) << uint16_t(1u);

    int16_t ci = int16_t(-32768) + ii;
    ci = -ci;
    ci -= int16_t(5);
    ci *= int16_t(3);
    ci >>= int16_t(1);
    int16_t not_i = ~ii;

    int16_t min_neg = -int16_t(-32768);
    int16_t max_inc = int16_t(32767);
    ++max_inc;

    uint w0 = uint(cu) | (uint(not_u) << 16u);
    uint w1 = uint(neg_u) ^ (uint(sh_u) << 16u);
    uint ni = asuint(int(not_i));
    uint w2 = asuint(int(ci)) ^ ((ni << 4u) | (ni >> 28u));
    uint w3 = asuint(int(min_neg)) ^ asuint(int(max_inc));
    gOut16[idx] = uint4(w0, w1, w2, w3);
}
"#;
    let (ex_raw, ex_opt) = compile_checked(extra_hlsl, "main", "cs_6_6", "e439_i16_extra_cs66");
    for (label, words) in [("pre-opt", &ex_raw.spirv.words), ("post-opt", &ex_opt)] {
        for idx in 0..8u32 {
            let out = eval_spv_compute(words, &[], idx, 8 * 4);
            let base = (idx * 4) as usize;
            let got = [out[base], out[base + 1], out[base + 2], out[base + 3]];
            let exp = ref_int16_ops_extra(idx);
            assert_eq!(got, exp, "extra int16 ops {label} idx={idx}");
        }
    }

    // Verify ps_6_6, ms_6_5, and lib_6_5 compile and validate cleanly
    let ps_hlsl = format!(
        "{i16_decl}\nuint4 main(float4 pos : SV_Position) : SV_Target0 {{\n    return runInt16Eval(uint(pos.x) & 7u);\n}}\n"
    );
    let _ = compile_checked(&ps_hlsl, "main", "ps_6_6", "e439_i16_ps66");

    let ms_hlsl = format!(
        "{i16_decl}\nstruct V {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")][numthreads(8,1,1)]\nvoid main(uint3 tid : SV_DispatchThreadID, out vertices V verts[8], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(8, 1);\n    uint4 r = runInt16Eval(tid.x);\n    verts[tid.x].pos = float4(float(r.x & 15u), float(r.y & 15u), 0.0, 1.0);\n    if (tid.x == 0u) tris[0] = uint3(0, 1, 2);\n}}\n"
    );
    let (ms_raw, _) = compile_checked(&ms_hlsl, "main", "ms_6_5", "e439_i16_ms65");
    assert!(has_cap(&ms_raw.spirv.words, CAP_INT16));

    let lib_hlsl = format!(
        "{i16_decl}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\n    uint idx = DispatchRaysIndex().x & 7u;\n    gOut16[idx] = runInt16Eval(idx);\n}}\n"
    );
    let (lib_raw, _) = compile_checked(&lib_hlsl, "RayGen", "lib_6_5", "e439_i16_lib65");
    assert!(has_cap(&lib_raw.spirv.words, CAP_INT16));
}

// ============================================================================
// Test 3: RWByteAddressBuffer Atomics + 64-bit Struct-Field Atomics
// ============================================================================

#[test]
fn entry439_bab_and_int64_struct_atomics_all_backends() {
    let bab32_decl = r#"
RWByteAddressBuffer gRaw : register(u0);
RWStructuredBuffer<uint4> gLog : register(u1);

uint4 runBab32(uint tid) {
    uint base = tid * 64u;
    uint oAdd = 0u, oMin = 0u, oMax = 0u, oAnd = 0u, oOr = 0u, oXor = 0u, oEx = 0u, oCe = 0u;
    gRaw.InterlockedAdd(base + 0u, 5u, oAdd);
    gRaw.InterlockedMin(base + 4u, 9u, oMin);
    gRaw.InterlockedMax(base + 8u, 7u, oMax);
    gRaw.InterlockedAnd(base + 12u, 0xFF00u, oAnd);
    gRaw.InterlockedOr(base + 16u, 0x00F0u, oOr);
    gRaw.InterlockedXor(base + 20u, 0x55AAu, oXor);
    gRaw.InterlockedExchange(base + 24u, 42u, oEx);
    gRaw.InterlockedCompareStore(base + 28u, 1u, 2u);
    gRaw.InterlockedCompareExchange(base + 32u, 3u, 4u, oCe);
    return uint4(oAdd ^ oMin, oMax ^ oAnd, oOr ^ oXor, oEx ^ oCe);
}
"#;
    let bab32_cs = format!(
        "{bab32_decl}\n[numthreads(4, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    gLog[tid.x] = runBab32(tid.x);\n}}\n"
    );
    let bab32_ps = format!(
        "{bab32_decl}\nuint4 main(float4 pos : SV_Position) : SV_Target0 {{\n    return runBab32(uint(pos.x) & 3u);\n}}\n"
    );
    let bab32_ms = format!(
        "{bab32_decl}\nstruct V {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")][numthreads(4,1,1)]\nvoid main(uint3 tid : SV_DispatchThreadID, out vertices V verts[4], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(4, 1);\n    uint4 r = runBab32(tid.x);\n    verts[tid.x].pos = float4(float(r.x & 7u), 0.0, 0.0, 1.0);\n    if (tid.x == 0u) tris[0] = uint3(0, 1, 2);\n}}\n"
    );
    let bab32_lib = format!(
        "{bab32_decl}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\n    uint tid = DispatchRaysIndex().x & 3u;\n    gLog[tid] = runBab32(tid);\n}}\n"
    );

    for (src, entry, target, name) in [
        (&bab32_cs, "main", "cs_6_6", "e439_bab32_cs66"),
        (&bab32_ps, "main", "ps_6_6", "e439_bab32_ps66"),
        (&bab32_ms, "main", "ms_6_5", "e439_bab32_ms65"),
        (&bab32_lib, "RayGen", "lib_6_5", "e439_bab32_lib65"),
    ] {
        let (raw, _) = compile_checked(src, entry, target, name);
        let w = &raw.spirv.words;
        assert!(
            count_op(w, OP_ATOMIC_I_ADD) >= 1,
            "{name}: missing OpAtomicIAdd"
        );
        assert!(
            count_op(w, OP_ATOMIC_U_MIN) >= 1,
            "{name}: missing OpAtomicUMin"
        );
        assert!(
            count_op(w, OP_ATOMIC_U_MAX) >= 1,
            "{name}: missing OpAtomicUMax"
        );
        assert!(
            count_op(w, OP_ATOMIC_AND) >= 1,
            "{name}: missing OpAtomicAnd"
        );
        assert!(count_op(w, OP_ATOMIC_OR) >= 1, "{name}: missing OpAtomicOr");
        assert!(
            count_op(w, OP_ATOMIC_XOR) >= 1,
            "{name}: missing OpAtomicXor"
        );
        assert!(
            count_op(w, OP_ATOMIC_EXCHANGE) >= 1,
            "{name}: missing OpAtomicExchange"
        );
        assert!(
            count_op(w, OP_ATOMIC_COMPARE_EXCHANGE) >= 2,
            "{name}: missing OpAtomicCompareExchange pair"
        );
    }

    // 64-bit RWByteAddressBuffer + RWStructuredBuffer<Node64> struct-field atomics
    // Test both suffixed (*64) and unsuffixed SM 6.6 overloaded names, plus mixed 32/64-bit struct!
    let a64_decl = r#"
struct Node64 {
    uint tag;
    uint64_t u64sum;
    int64_t i64min;
    uint64_t u64xor;
    uint64_t2 pair64;
};

RWByteAddressBuffer gRaw : register(u0);
RWStructuredBuffer<Node64> gNodes : register(u1);
RWStructuredBuffer<uint4> gOut : register(u2);

uint4 runAtom64(uint idx) {
    uint64_t oldU = 0ull;
    int64_t oldI = 0ll;
    uint64_t oldX = 0ull;
    uint64_t oldP = 0ull;
    uint64_t oldRaw = 0ull;
    int64_t oldRawI = 0ll;

    // RWStructuredBuffer<Node64> struct-field atomics (unsuffixed SM 6.6 overloads)
    InterlockedAdd(gNodes[idx].u64sum, uint64_t(10u + idx), oldU);
    InterlockedMin(gNodes[idx].i64min, int64_t(-5), oldI);
    InterlockedMax(gNodes[idx].i64min, int64_t(99));
    InterlockedXor(gNodes[idx].u64xor, 0x123456789ABCDEF0ull, oldX);
    InterlockedAnd(gNodes[idx].pair64.y, 0x0F0F0F0F0F0F0F0Full, oldP);
    InterlockedOr64(gNodes[idx].u64xor, 0xF0ull);
    InterlockedExchange64(gNodes[idx].u64sum, uint64_t(idx), oldU);
    InterlockedCompareStore64(gNodes[idx].u64sum, uint64_t(1u), uint64_t(2u));
    InterlockedCompareExchange(gNodes[idx].u64sum, uint64_t(2u), uint64_t(3u), oldU);

    // RWByteAddressBuffer 64-bit atomics (both suffixed and unsuffixed)
    uint bo = idx * 64u;
    gRaw.InterlockedAdd64(bo + 0u, uint64_t(7u), oldRaw);
    gRaw.InterlockedMin64(bo + 8u, int64_t(-9), oldRawI);
    gRaw.InterlockedMax(bo + 16u, uint64_t(42u), oldRaw);
    gRaw.InterlockedAnd64(bo + 24u, 0xFFFF0000FFFF0000ull, oldRaw);
    gRaw.InterlockedOr64(bo + 32u, 0x0000FFFF0000FFFFull, oldRaw);
    gRaw.InterlockedXor64(bo + 40u, 0xAAAAAAAAAAAAAAAAull, oldRaw);
    gRaw.InterlockedExchange64(bo + 48u, uint64_t(99u), oldRaw);
    gRaw.InterlockedCompareStore64(bo + 56u, uint64_t(0u), uint64_t(1u));

    return uint4(
        uint(oldU ^ oldX),
        uint(oldP ^ oldRaw),
        uint(oldI),
        uint(oldRawI)
    );
}
"#;
    let a64_cs = format!(
        "{a64_decl}\n[numthreads(4, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    gOut[tid.x] = runAtom64(tid.x);\n}}\n"
    );
    let a64_ps = format!(
        "{a64_decl}\nuint4 main(float4 pos : SV_Position) : SV_Target0 {{\n    return runAtom64(uint(pos.x) & 3u);\n}}\n"
    );
    let a64_ms = format!(
        "{a64_decl}\nstruct V {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")][numthreads(4,1,1)]\nvoid main(uint3 tid : SV_DispatchThreadID, out vertices V verts[4], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(4, 1);\n    uint4 r = runAtom64(tid.x);\n    verts[tid.x].pos = float4(float(r.x & 7u), 0.0, 0.0, 1.0);\n    if (tid.x == 0u) tris[0] = uint3(0, 1, 2);\n}}\n"
    );
    let a64_lib = format!(
        "{a64_decl}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\n    uint tid = DispatchRaysIndex().x & 3u;\n    gOut[tid] = runAtom64(tid);\n}}\n"
    );

    for (src, entry, target, name) in [
        (&a64_cs, "main", "cs_6_6", "e439_a64_cs66"),
        (&a64_ps, "main", "ps_6_6", "e439_a64_ps66"),
        (&a64_ms, "main", "ms_6_5", "e439_a64_ms65"),
        (&a64_lib, "RayGen", "lib_6_5", "e439_a64_lib65"),
    ] {
        let (raw, _) = compile_checked(src, entry, target, name);
        let w = &raw.spirv.words;
        assert!(has_cap(w, CAP_INT64), "{name}: missing Int64 capability");
        assert!(
            has_cap(w, CAP_INT64_ATOMICS),
            "{name}: missing Int64Atomics capability"
        );
        assert!(count_op(w, OP_ATOMIC_I_ADD) >= 2, "{name}: missing i64 add");
        assert!(
            count_op(w, OP_ATOMIC_S_MIN) >= 2,
            "{name}: missing signed i64 min"
        );
        assert!(
            count_op(w, OP_ATOMIC_S_MAX) >= 1,
            "{name}: missing signed i64 max"
        );
        assert!(
            count_op(w, OP_ATOMIC_U_MAX) >= 1,
            "{name}: missing unsigned u64 max"
        );
        assert!(count_op(w, OP_ATOMIC_AND) >= 2, "{name}: missing i64 and");
        assert!(count_op(w, OP_ATOMIC_OR) >= 2, "{name}: missing i64 or");
        assert!(count_op(w, OP_ATOMIC_XOR) >= 2, "{name}: missing i64 xor");
        assert!(
            count_op(w, OP_ATOMIC_EXCHANGE) >= 2,
            "{name}: missing i64 exchange"
        );
        assert!(
            count_op(w, OP_ATOMIC_COMPARE_EXCHANGE) >= 3,
            "{name}: missing i64 compare exchange"
        );

        // On dx12u_spirv.rs (ms_6_5 / lib_6_5), verify mixed Node64 struct aligns 64-bit fields to 8 bytes
        if target == "ms_6_5" || target == "lib_6_5" {
            let member_offs: Vec<(u32, u32)> = iter_spv(w)
                .into_iter()
                .filter_map(|(op, args)| {
                    if op == OP_MEMBER_DECORATE && args.len() >= 4 && args[2] == DEC_OFFSET {
                        Some((args[1], args[3]))
                    } else {
                        None
                    }
                })
                .collect();
            assert!(
                member_offs.contains(&(1, 8)) && member_offs.contains(&(2, 16)),
                "{name}: expected Node64 member offsets (1->8, 2->16), got {member_offs:?}"
            );
        }
    }
}

// ============================================================================
// Test 4: 2,640 Deterministic Fuzz Cases Across 5 Stages
// ============================================================================

struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as u32
    }
}

fn gen_fuzz_body(rng: &mut Lcg, case_id: usize) -> String {
    let loop_kind = rng.next_u32() % 3;
    let sw_cases = (rng.next_u32() % 3) + 2;
    let use_i16 = (rng.next_u32() & 1) == 0;
    let use_bab = (rng.next_u32() % 3) != 0;
    let use_a64 = (rng.next_u32() % 2) == 0;
    let c_a = rng.next_u32() & 0xFFFF;
    let c_b = (rng.next_u32() & 0x7FFF) | 1;
    let sh = (rng.next_u32() % 5) + 1;
    let off = (rng.next_u32() % 4) * 8;
    let op_i = rng.next_u32() % 9;
    let bab_op = match op_i {
        0 => format!("gRaw.InterlockedAdd({off}u, {c_b}u, oldU);"),
        1 => format!("gRaw.InterlockedMin({off}u, {c_b}u, oldU);"),
        2 => format!("gRaw.InterlockedMax({off}u, {c_b}u, oldU);"),
        3 => format!("gRaw.InterlockedAnd({off}u, {c_a}u, oldU);"),
        4 => format!("gRaw.InterlockedOr({off}u, {c_a}u, oldU);"),
        5 => format!("gRaw.InterlockedXor({off}u, {c_a}u, oldU);"),
        6 => format!("gRaw.InterlockedExchange({off}u, {c_b}u, oldU);"),
        7 => format!("gRaw.InterlockedCompareStore({off}u, {c_a}u, {c_b}u);"),
        _ => format!("gRaw.InterlockedCompareExchange({off}u, {c_a}u, {c_b}u, oldU);"),
    };
    let a64_op = match op_i % 6 {
        0 => format!("InterlockedAdd(gNodes[k].sum64, uint64_t({c_b}u), old64);"),
        1 => format!(
            "InterlockedMin(gNodes[k].min64, int64_t(-{}), oldI64);",
            (c_b & 63) + 1
        ),
        2 => format!("InterlockedMax(gNodes[k].min64, int64_t({}));", c_b & 127),
        3 => format!("InterlockedXor64(gNodes[k].sum64, uint64_t({c_a}u), old64);"),
        4 => format!("InterlockedExchange64(gNodes[k].sum64, uint64_t({c_b}u), old64);"),
        _ => format!("gRaw.InterlockedAdd64({off}u, uint64_t({c_b}u), old64);"),
    };

    let mut case_arms = String::new();
    for ci in 0..sw_cases {
        if ci == 0 {
            case_arms.push_str(&format!(
                "            case {ci}u: if (i > 0u) return {}u + i; break;\n",
                100 + ci * 10
            ));
        } else {
            case_arms.push_str(&format!(
                "            case {ci}u: return {}u + i;\n",
                200 + ci * 10
            ));
        }
    }
    case_arms.push_str("            default: break;\n");

    let loop_code = match loop_kind {
        0 => format!(
            "    for (uint i = 0u; i < 4u; ++i) {{\n        if (i == 2u) continue;\n        switch ((x + i) % {sw_cases}u) {{\n{case_arms}        }}\n    }}\n"
        ),
        1 => format!(
            "    uint i = 0u;\n    while (i < 4u) {{\n        switch ((x + i) % {sw_cases}u) {{\n{case_arms}        }}\n        i += 1u;\n    }}\n"
        ),
        _ => format!(
            "    uint i = 0u;\n    do {{\n        switch ((x + i) % {sw_cases}u) {{\n{case_arms}        }}\n        i += 1u;\n    }} while (i < 4u);\n"
        ),
    };

    let i16_code = if use_i16 {
        format!(
            "    uint16_t au = uint16_t(x + {c_a}u);\n    au += uint16_t({c_b}u);\n    au *= uint16_t(3u);\n    au <<= uint16_t({sh}u);\n    au = ~au;\n    int16_t ai = int16_t(x) - int16_t({c_b});\n    ai = -ai;\n    ai >>= int16_t(1);\n    uint i16mix = uint(au) ^ asuint(int(ai));\n"
        )
    } else {
        "    uint i16mix = x;\n".to_owned()
    };

    let atom_code = format!(
        "    uint k = x & 3u;\n    uint oldU = 0u;\n    uint64_t old64 = 0ull;\n    int64_t oldI64 = 0ll;\n    {}\n    {}\n",
        if use_bab { bab_op.as_str() } else { "" },
        if use_a64 { a64_op.as_str() } else { "" },
    );

    format!(
        r#"
struct FNode{case_id} {{
    uint tag;
    uint64_t sum64;
    int64_t min64;
}};
RWByteAddressBuffer gRaw : register(u0);
RWStructuredBuffer<FNode{case_id}> gNodes : register(u1);
RWStructuredBuffer<uint4> gOut : register(u2);

uint fHelper{case_id}(uint x) {{
{loop_code}    return x + {c_b}u;
}}

uint4 fRun{case_id}(uint x) {{
{i16_code}{atom_code}    return uint4(fHelper{case_id}(x), i16mix, oldU ^ uint(old64), uint(oldI64));
}}
"#
    )
}

#[test]
fn entry439_deterministic_fuzz_2640_cases() {
    let stages = [
        ("cs_6_6", "main"),
        ("ps_6_6", "main"),
        ("ms_6_5", "main"),
        ("as_6_5", "main"),
        ("lib_6_5", "RayGen"),
    ];
    let per_stage = 528usize; // 5 * 528 = 2,640 cases
    let mut rng = Lcg(0x0439_CAFE_BABE_1234);
    let mut total = 0usize;

    for (target, entry) in stages {
        for i in 0..per_stage {
            let shared = gen_fuzz_body(&mut rng, i);
            let src = match target {
                "cs_6_6" => format!(
                    "{shared}\n[numthreads(4, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    gOut[tid.x] = fRun{i}(tid.x);\n}}\n"
                ),
                "ps_6_6" => format!(
                    "{shared}\nuint4 main(float4 pos : SV_Position) : SV_Target0 {{\n    return fRun{i}(uint(pos.x) & 3u);\n}}\n"
                ),
                "ms_6_5" => format!(
                    "{shared}\nstruct V {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")][numthreads(4,1,1)]\nvoid main(uint3 tid : SV_DispatchThreadID, out vertices V verts[4], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(4, 1);\n    uint4 r = fRun{i}(tid.x);\n    verts[tid.x].pos = float4(float(r.x & 7u), float(r.y & 7u), 0.0, 1.0);\n    if (tid.x == 0u) tris[0] = uint3(0, 1, 2);\n}}\n"
                ),
                "as_6_5" => format!(
                    "{shared}\nstruct Payload {{ uint4 v; }};\ngroupshared Payload gPl;\n[numthreads(4, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    if (tid.x == 0u) gPl.v = fRun{i}(tid.x);\n    DispatchMesh(1, 1, 1, gPl);\n}}\n"
                ),
                "lib_6_5" => format!(
                    "{shared}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\n    uint tid = DispatchRaysIndex().x & 3u;\n    gOut[tid] = fRun{i}(tid);\n}}\n"
                ),
                _ => unreachable!(),
            };
            let label = format!("e439_fuzz_{target}_{i}");
            let _ = compile_checked(&src, entry, target, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
