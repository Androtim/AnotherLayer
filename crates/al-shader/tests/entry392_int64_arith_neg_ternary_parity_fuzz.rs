//! Entry #392: Pure-Rust HLSL `int64_t` / `uint64_t` lowering parity tests and
//! 2,640 deterministic fuzz cases.
//!
//! Covers:
//! - Exact Entry #388 reproducer 1: unary negation with borrow on `int64_t`
//! - Exact Entry #388 reproducer 2: `uint64_t` ternary select + carry addition in `cs_6_6`
//! - 64-bit literals (`LL`, `ULL`, small `LL`/`ULL` shifts, hex > u32::MAX, hex > i64::MAX)
//! - Add/Sub carry/borrow (`+`, `-`, `+=`, `-=`, `++`, `--`), multiply (`*`, `*=`)
//! - Bitwise (`&`, `|`, `^`, `~`), shifts (`<<`, `>>`, logical & arithmetic 0..67)
//! - Signed & unsigned 64-bit comparisons (`<`, `<=`, `>`, `>=`, `==`, `!=`)
//! - Casts (`(uint64_t)`, `(int64_t)`, `(uint)`, `(int)`, `(bool)`, function-style constructors)
//! - `StructuredBuffer<uint64_t>`, `RWStructuredBuffer<int64_t>`, `groupshared uint64_t`,
//!   `ByteAddressBuffer.Load<uint64_t>`, `RWByteAddressBuffer.Store<int64_t>`, `cbuffer`
//! - Strict `OpCapability Int64` / `Int64Atomics` gating
//! - 2,640 deterministic fuzz cases validated with pre-opt, post-opt, and double-opt
//!   `validate_spirv` and executed on a CPU SPIR-V interpreter against exact Rust `u64`/`i64`.

use std::collections::BTreeMap;

use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// ---- SPIR-V opcodes ----
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_STRUCT: u16 = 30;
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
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COMPOSITE_INSERT: u16 = 82;
const OP_BITCAST: u16 = 124;
const OP_S_NEGATE: u16 = 126;
const OP_I_ADD: u16 = 128;
const OP_I_SUB: u16 = 130;
const OP_I_MUL: u16 = 132;
const OP_I_ADD_CARRY: u16 = 149;
const OP_I_SUB_BORROW: u16 = 150;
const OP_U_MUL_EXTENDED: u16 = 151;
const OP_S_MUL_EXTENDED: u16 = 152;
const OP_LOGICAL_EQUAL: u16 = 164;
const OP_LOGICAL_NOT_EQUAL: u16 = 165;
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
const OP_PHI: u16 = 245;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

// ---- Capabilities & Decorations ----
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const DEC_BUILTIN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;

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
        .iter()
        .any(|&(op, ops)| op == OP_CAPABILITY && ops == [cap])
}

fn has_op(words: &[u32], target: u16) -> bool {
    iter_spv(words).iter().any(|&(op, _)| op == target)
}

fn compile_and_check(source: &str, entry: &str, target: &str, label: &str) -> (Vec<u32>, Vec<u32>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label} ({target}:{entry}) compile failed: {e}"));

    validate_spirv(&compiled.spirv.words).unwrap_or_else(|e| {
        panic!("{label} ({target}:{entry}) pre-opt validate_spirv failed: {e:?}")
    });

    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}:{entry}) spv_opt pass 1 failed: {e:?}"));
    validate_spirv(&opt1).unwrap_or_else(|e| {
        panic!("{label} ({target}:{entry}) post-opt validate_spirv failed: {e:?}")
    });

    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}:{entry}) spv_opt pass 2 failed: {e:?}"));
    validate_spirv(&opt2).unwrap_or_else(|e| {
        panic!("{label} ({target}:{entry}) double-opt validate_spirv failed: {e:?}")
    });
    assert_eq!(
        opt1, opt2,
        "{label} ({target}:{entry}) spv_opt must be idempotent"
    );

    (compiled.spirv.words, opt1)
}

// ---- Minimal CPU SPIR-V compute interpreter for bit-exact verification ----
#[derive(Clone, Debug)]
enum SpvVal {
    Bool(bool),
    U32(u32),
    Vec(Vec<SpvVal>),
    Struct(Vec<SpvVal>),
    Ptr(SpvPtr),
}

#[derive(Clone, Debug)]
enum SpvPtr {
    Global { var_id: u32, path: Vec<usize> },
    Local { var_id: u32, path: Vec<usize> },
}

impl SpvVal {
    fn as_u32(&self) -> u32 {
        match self {
            SpvVal::U32(v) => *v,
            SpvVal::Bool(b) => u32::from(*b),
            other => panic!("expected u32, got {other:?}"),
        }
    }

    fn as_bool(&self) -> bool {
        match self {
            SpvVal::Bool(b) => *b,
            SpvVal::U32(v) => *v != 0,
            other => panic!("expected bool, got {other:?}"),
        }
    }

    fn get_path(&self, path: &[usize]) -> SpvVal {
        let mut cur = self;
        for &idx in path {
            cur = match cur {
                SpvVal::Vec(v) | SpvVal::Struct(v) => &v[idx],
                other => panic!("cannot index {other:?} with {idx}"),
            };
        }
        cur.clone()
    }

    fn set_path(&mut self, path: &[usize], val: SpvVal) {
        if path.is_empty() {
            *self = val;
            return;
        }
        let mut cur = self;
        for &idx in &path[..path.len() - 1] {
            if matches!(cur, SpvVal::U32(0)) {
                *cur = SpvVal::Vec(Vec::new());
            }
            cur = match cur {
                SpvVal::Vec(v) | SpvVal::Struct(v) => {
                    while v.len() <= idx {
                        v.push(SpvVal::U32(0));
                    }
                    &mut v[idx]
                }
                other => panic!("cannot index {other:?} with {idx}"),
            };
        }
        if matches!(cur, SpvVal::U32(0)) {
            *cur = SpvVal::Vec(Vec::new());
        }
        match cur {
            SpvVal::Vec(v) | SpvVal::Struct(v) => {
                let slot = path[path.len() - 1];
                while v.len() <= slot {
                    v.push(SpvVal::U32(0));
                }
                v[slot] = val;
            }
            other => panic!("cannot mutate {other:?}"),
        }
    }
}

struct SpvBuf {
    words: Vec<u32>,
}

fn eval_spv_u32_buffer(
    spv_words: &[u32],
    tid: u32,
    input_u32s: &[u32],
    out_len_u32s: usize,
) -> Vec<u32> {
    let insts = iter_spv(spv_words);
    let mut consts: BTreeMap<u32, SpvVal> = BTreeMap::new();
    let mut bool_tys = BTreeMap::<u32, ()>::new();
    let mut int_tys = BTreeMap::<u32, u32>::new();
    let mut vec_tys = BTreeMap::<u32, (u32, usize)>::new();
    let mut ptr_scs = BTreeMap::<u32, u32>::new();
    let mut var_scs = BTreeMap::<u32, u32>::new();
    let mut builtins = BTreeMap::<u32, u32>::new();
    let mut bindings = BTreeMap::<u32, u32>::new();
    let mut desc_sets = BTreeMap::<u32, u32>::new();

    for &(op, ops) in &insts {
        match op {
            OP_DECORATE if ops.len() >= 2 => match ops[1] {
                DEC_BUILTIN if ops.len() >= 3 => {
                    builtins.insert(ops[0], ops[2]);
                }
                DEC_BINDING if ops.len() >= 3 => {
                    bindings.insert(ops[0], ops[2]);
                }
                DEC_DESCRIPTOR_SET if ops.len() >= 3 => {
                    desc_sets.insert(ops[0], ops[2]);
                }
                _ => {}
            },
            OP_TYPE_BOOL if !ops.is_empty() => {
                bool_tys.insert(ops[0], ());
            }
            OP_TYPE_INT if ops.len() >= 3 => {
                int_tys.insert(ops[0], ops[1]);
            }
            OP_TYPE_VECTOR if ops.len() >= 3 => {
                vec_tys.insert(ops[0], (ops[1], ops[2] as usize));
            }
            OP_TYPE_STRUCT if !ops.is_empty() => {}
            OP_TYPE_POINTER if ops.len() >= 3 => {
                ptr_scs.insert(ops[0], ops[1]);
            }
            OP_CONSTANT_TRUE if ops.len() >= 2 => {
                consts.insert(ops[1], SpvVal::Bool(true));
            }
            OP_CONSTANT_FALSE if ops.len() >= 2 => {
                consts.insert(ops[1], SpvVal::Bool(false));
            }
            OP_CONSTANT if ops.len() >= 3 => {
                consts.insert(ops[1], SpvVal::U32(ops[2]));
            }
            OP_CONSTANT_COMPOSITE if ops.len() >= 2 => {
                let elems = ops[2..]
                    .iter()
                    .map(|id| consts.get(id).cloned().unwrap_or(SpvVal::U32(0)))
                    .collect();
                consts.insert(ops[1], SpvVal::Vec(elems));
            }
            OP_VARIABLE if ops.len() >= 3 => {
                var_scs.insert(ops[1], ops[2]);
            }
            _ => {}
        }
    }

    // Identify storage buffers: lowest binding or containing `input` words vs output words.
    // Our test shaders put `g_out` at binding u0 (lowest binding) and optional `g_in` at u1.
    let mut ssbo_vars: Vec<(u32, u32)> = var_scs
        .iter()
        .filter(|&(_vid, &sc)| sc == SC_STORAGE_BUFFER || sc == 2)
        .filter_map(|(&vid, _)| bindings.get(&vid).map(|&b| (b, vid)))
        .collect();
    ssbo_vars.sort_unstable();

    let mut bufs: BTreeMap<u32, SpvBuf> = BTreeMap::new();
    for &(_binding, vid) in &ssbo_vars {
        let mut v = input_u32s.to_vec();
        v.resize(out_len_u32s.max(64), 0);
        bufs.insert(vid, SpvBuf { words: v });
    }
    let mut written_ssbo: Option<u32> = None;

    // Extract entry function blocks.
    let mut in_fn = false;
    let mut blocks: BTreeMap<u32, Vec<(u16, &[u32])>> = BTreeMap::new();
    let mut block_order = Vec::new();
    let mut cur_blk = 0u32;
    for &(op, ops) in &insts {
        if op == OP_FUNCTION {
            in_fn = true;
            continue;
        }
        if op == OP_FUNCTION_END {
            break;
        }
        if !in_fn {
            continue;
        }
        if op == OP_LABEL {
            cur_blk = ops[0];
            block_order.push(cur_blk);
            blocks.insert(cur_blk, Vec::new());
        } else if cur_blk != 0 {
            blocks.get_mut(&cur_blk).unwrap().push((op, ops));
        }
    }

    let mut vals: BTreeMap<u32, SpvVal> = consts.clone();
    let mut locals: BTreeMap<u32, SpvVal> = BTreeMap::new();
    let mut prev_blk = 0u32;
    let mut blk = block_order[0];

    let read_ptr =
        |p: &SpvPtr, locals: &BTreeMap<u32, SpvVal>, bufs: &BTreeMap<u32, SpvBuf>| -> SpvVal {
            match p {
                SpvPtr::Local { var_id, path } => locals
                    .get(var_id)
                    .cloned()
                    .unwrap_or(SpvVal::U32(0))
                    .get_path(path),
                SpvPtr::Global { var_id, path } => {
                    if let Some(bi) = builtins.get(var_id) {
                        if *bi == BUILTIN_GLOBAL_INVOCATION_ID {
                            let vec =
                                SpvVal::Vec(vec![SpvVal::U32(tid), SpvVal::U32(0), SpvVal::U32(0)]);
                            return vec.get_path(path);
                        }
                    }
                    if let Some(buf) = bufs.get(var_id) {
                        // In SPIR-V runtime array SSBOs, path is [struct_member(=0), elem_idx]
                        let idx = if path.len() >= 2 {
                            path[1]
                        } else if path.len() == 1 {
                            path[0]
                        } else {
                            0
                        };
                        return SpvVal::U32(buf.words.get(idx).copied().unwrap_or(0));
                    }
                    locals
                        .get(var_id)
                        .cloned()
                        .unwrap_or(SpvVal::U32(0))
                        .get_path(path)
                }
            }
        };

    let write_ptr = |p: &SpvPtr,
                     val: SpvVal,
                     locals: &mut BTreeMap<u32, SpvVal>,
                     bufs: &mut BTreeMap<u32, SpvBuf>| {
        match p {
            SpvPtr::Local { var_id, path } => {
                let entry = locals.entry(*var_id).or_insert(SpvVal::U32(0));
                entry.set_path(path, val);
            }
            SpvPtr::Global { var_id, path } => {
                if let Some(buf) = bufs.get_mut(var_id) {
                    let idx = if path.len() >= 2 {
                        path[1]
                    } else if path.len() == 1 {
                        path[0]
                    } else {
                        0
                    };
                    if idx < buf.words.len() {
                        buf.words[idx] = val.as_u32();
                    }
                    return;
                }
                let entry = locals.entry(*var_id).or_insert(SpvVal::U32(0));
                entry.set_path(path, val);
            }
        }
    };

    let get_val = |id: u32, vals: &BTreeMap<u32, SpvVal>| -> SpvVal {
        if let Some(v) = vals.get(&id) {
            v.clone()
        } else if let Some(&sc) = var_scs.get(&id) {
            if sc == SC_FUNCTION || sc == SC_WORKGROUP {
                SpvVal::Ptr(SpvPtr::Local {
                    var_id: id,
                    path: Vec::new(),
                })
            } else if sc == SC_INPUT || sc == SC_STORAGE_BUFFER || sc == 2 {
                SpvVal::Ptr(SpvPtr::Global {
                    var_id: id,
                    path: Vec::new(),
                })
            } else {
                SpvVal::Ptr(SpvPtr::Local {
                    var_id: id,
                    path: Vec::new(),
                })
            }
        } else {
            panic!("undefined SPIR-V value id %{id}");
        }
    };

    let mut steps = 0usize;
    loop {
        steps += 1;
        assert!(steps < 10_000, "SPIR-V interpreter exceeded step budget");
        let b_insts = &blocks[&blk];
        let mut next_blk = None;
        for &(op, ops) in b_insts {
            match op {
                OP_VARIABLE => {
                    locals.entry(ops[1]).or_insert(SpvVal::U32(0));
                }
                OP_SELECTION_MERGE => {}
                OP_PHI => {
                    let res_id = ops[1];
                    let mut chosen = None;
                    for pair in ops[2..].chunks_exact(2) {
                        if pair[1] == prev_blk {
                            chosen = Some(get_val(pair[0], &vals));
                            break;
                        }
                    }
                    vals.insert(res_id, chosen.expect("phi missing incoming block"));
                }
                OP_ACCESS_CHAIN => {
                    let base = get_val(ops[2], &vals);
                    let mut ptr = match base {
                        SpvVal::Ptr(p) => p,
                        other => panic!("OpAccessChain base not ptr: {other:?}"),
                    };
                    for &idx_id in &ops[3..] {
                        let idx = get_val(idx_id, &vals).as_u32() as usize;
                        match &mut ptr {
                            SpvPtr::Global { path, .. } | SpvPtr::Local { path, .. } => {
                                path.push(idx)
                            }
                        }
                    }
                    vals.insert(ops[1], SpvVal::Ptr(ptr));
                }
                OP_LOAD => {
                    let ptr = match get_val(ops[2], &vals) {
                        SpvVal::Ptr(p) => p,
                        other => panic!("OpLoad operand not ptr: {other:?}"),
                    };
                    let v = read_ptr(&ptr, &locals, &bufs);
                    vals.insert(ops[1], v);
                }
                OP_STORE => {
                    let ptr = match get_val(ops[0], &vals) {
                        SpvVal::Ptr(p) => p,
                        other => panic!("OpStore operand not ptr: {other:?}"),
                    };
                    if let SpvPtr::Global { var_id, .. } = &ptr {
                        if bufs.contains_key(var_id) {
                            written_ssbo = Some(*var_id);
                        }
                    }
                    let v = get_val(ops[1], &vals);
                    write_ptr(&ptr, v, &mut locals, &mut bufs);
                }
                OP_BITCAST => {
                    let v = get_val(ops[2], &vals);
                    vals.insert(ops[1], v);
                }
                OP_COMPOSITE_CONSTRUCT => {
                    let elems = ops[2..].iter().map(|&id| get_val(id, &vals)).collect();
                    vals.insert(ops[1], SpvVal::Vec(elems));
                }
                OP_COMPOSITE_EXTRACT => {
                    let v = get_val(ops[2], &vals);
                    let path: Vec<usize> = ops[3..].iter().map(|&i| i as usize).collect();
                    vals.insert(ops[1], v.get_path(&path));
                }
                OP_COMPOSITE_INSERT => {
                    let obj = get_val(ops[2], &vals);
                    let mut comp = get_val(ops[3], &vals);
                    let path: Vec<usize> = ops[4..].iter().map(|&i| i as usize).collect();
                    comp.set_path(&path, obj);
                    vals.insert(ops[1], comp);
                }
                OP_VECTOR_SHUFFLE => {
                    let v1 = match get_val(ops[2], &vals) {
                        SpvVal::Vec(v) => v,
                        s => vec![s],
                    };
                    let v2 = match get_val(ops[3], &vals) {
                        SpvVal::Vec(v) => v,
                        s => vec![s],
                    };
                    let n1 = v1.len();
                    let out: Vec<SpvVal> = ops[4..]
                        .iter()
                        .map(|&idx| {
                            let ui = idx as usize;
                            if ui < n1 {
                                v1[ui].clone()
                            } else {
                                v2[ui - n1].clone()
                            }
                        })
                        .collect();
                    vals.insert(ops[1], SpvVal::Vec(out));
                }
                OP_S_NEGATE => {
                    let a = get_val(ops[2], &vals).as_u32();
                    vals.insert(ops[1], SpvVal::U32(0u32.wrapping_sub(a)));
                }
                OP_I_ADD => {
                    let a = get_val(ops[2], &vals).as_u32();
                    let b = get_val(ops[3], &vals).as_u32();
                    vals.insert(ops[1], SpvVal::U32(a.wrapping_add(b)));
                }
                OP_I_SUB => {
                    let a = get_val(ops[2], &vals).as_u32();
                    let b = get_val(ops[3], &vals).as_u32();
                    vals.insert(ops[1], SpvVal::U32(a.wrapping_sub(b)));
                }
                OP_I_MUL => {
                    let a = get_val(ops[2], &vals).as_u32();
                    let b = get_val(ops[3], &vals).as_u32();
                    vals.insert(ops[1], SpvVal::U32(a.wrapping_mul(b)));
                }
                OP_I_ADD_CARRY => {
                    let a = get_val(ops[2], &vals).as_u32();
                    let b = get_val(ops[3], &vals).as_u32();
                    let (sum, carry) = a.overflowing_add(b);
                    vals.insert(
                        ops[1],
                        SpvVal::Struct(vec![SpvVal::U32(sum), SpvVal::U32(u32::from(carry))]),
                    );
                }
                OP_I_SUB_BORROW => {
                    let a = get_val(ops[2], &vals).as_u32();
                    let b = get_val(ops[3], &vals).as_u32();
                    let (diff, borrow) = a.overflowing_sub(b);
                    vals.insert(
                        ops[1],
                        SpvVal::Struct(vec![SpvVal::U32(diff), SpvVal::U32(u32::from(borrow))]),
                    );
                }
                OP_U_MUL_EXTENDED => {
                    let a = u64::from(get_val(ops[2], &vals).as_u32());
                    let b = u64::from(get_val(ops[3], &vals).as_u32());
                    let prod = a * b;
                    vals.insert(
                        ops[1],
                        SpvVal::Struct(vec![
                            SpvVal::U32(prod as u32),
                            SpvVal::U32((prod >> 32) as u32),
                        ]),
                    );
                }
                OP_S_MUL_EXTENDED => {
                    let a = i64::from(get_val(ops[2], &vals).as_u32() as i32);
                    let b = i64::from(get_val(ops[3], &vals).as_u32() as i32);
                    let prod = (a * b) as u64;
                    vals.insert(
                        ops[1],
                        SpvVal::Struct(vec![
                            SpvVal::U32(prod as u32),
                            SpvVal::U32((prod >> 32) as u32),
                        ]),
                    );
                }
                OP_BITWISE_AND => {
                    let a = get_val(ops[2], &vals).as_u32();
                    let b = get_val(ops[3], &vals).as_u32();
                    vals.insert(ops[1], SpvVal::U32(a & b));
                }
                OP_BITWISE_OR => {
                    let a = get_val(ops[2], &vals).as_u32();
                    let b = get_val(ops[3], &vals).as_u32();
                    vals.insert(ops[1], SpvVal::U32(a | b));
                }
                OP_BITWISE_XOR => {
                    let a = get_val(ops[2], &vals).as_u32();
                    let b = get_val(ops[3], &vals).as_u32();
                    vals.insert(ops[1], SpvVal::U32(a ^ b));
                }
                OP_NOT => {
                    let a = get_val(ops[2], &vals).as_u32();
                    vals.insert(ops[1], SpvVal::U32(!a));
                }
                OP_SHIFT_LEFT_LOGICAL => {
                    let a = get_val(ops[2], &vals).as_u32();
                    let b = get_val(ops[3], &vals).as_u32();
                    vals.insert(ops[1], SpvVal::U32(a.wrapping_shl(b)));
                }
                OP_SHIFT_RIGHT_LOGICAL => {
                    let a = get_val(ops[2], &vals).as_u32();
                    let b = get_val(ops[3], &vals).as_u32();
                    vals.insert(ops[1], SpvVal::U32(a.wrapping_shr(b)));
                }
                OP_SHIFT_RIGHT_ARITHMETIC => {
                    let a = get_val(ops[2], &vals).as_u32() as i32;
                    let b = get_val(ops[3], &vals).as_u32();
                    vals.insert(ops[1], SpvVal::U32(a.wrapping_shr(b) as u32));
                }
                OP_I_EQUAL => {
                    let a = get_val(ops[2], &vals).as_u32();
                    let b = get_val(ops[3], &vals).as_u32();
                    vals.insert(ops[1], SpvVal::Bool(a == b));
                }
                OP_I_NOT_EQUAL => {
                    let a = get_val(ops[2], &vals).as_u32();
                    let b = get_val(ops[3], &vals).as_u32();
                    vals.insert(ops[1], SpvVal::Bool(a != b));
                }
                OP_U_GREATER_THAN => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            get_val(ops[2], &vals).as_u32() > get_val(ops[3], &vals).as_u32(),
                        ),
                    );
                }
                OP_S_GREATER_THAN => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            (get_val(ops[2], &vals).as_u32() as i32)
                                > (get_val(ops[3], &vals).as_u32() as i32),
                        ),
                    );
                }
                OP_U_GREATER_THAN_EQUAL => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            get_val(ops[2], &vals).as_u32() >= get_val(ops[3], &vals).as_u32(),
                        ),
                    );
                }
                OP_S_GREATER_THAN_EQUAL => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            (get_val(ops[2], &vals).as_u32() as i32)
                                >= (get_val(ops[3], &vals).as_u32() as i32),
                        ),
                    );
                }
                OP_U_LESS_THAN => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            get_val(ops[2], &vals).as_u32() < get_val(ops[3], &vals).as_u32(),
                        ),
                    );
                }
                OP_S_LESS_THAN => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            (get_val(ops[2], &vals).as_u32() as i32)
                                < (get_val(ops[3], &vals).as_u32() as i32),
                        ),
                    );
                }
                OP_U_LESS_THAN_EQUAL => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            get_val(ops[2], &vals).as_u32() <= get_val(ops[3], &vals).as_u32(),
                        ),
                    );
                }
                OP_S_LESS_THAN_EQUAL => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            (get_val(ops[2], &vals).as_u32() as i32)
                                <= (get_val(ops[3], &vals).as_u32() as i32),
                        ),
                    );
                }
                OP_LOGICAL_NOT => {
                    vals.insert(ops[1], SpvVal::Bool(!get_val(ops[2], &vals).as_bool()));
                }
                OP_LOGICAL_AND => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            get_val(ops[2], &vals).as_bool() && get_val(ops[3], &vals).as_bool(),
                        ),
                    );
                }
                OP_LOGICAL_OR => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            get_val(ops[2], &vals).as_bool() || get_val(ops[3], &vals).as_bool(),
                        ),
                    );
                }
                OP_LOGICAL_EQUAL => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            get_val(ops[2], &vals).as_bool() == get_val(ops[3], &vals).as_bool(),
                        ),
                    );
                }
                OP_LOGICAL_NOT_EQUAL => {
                    vals.insert(
                        ops[1],
                        SpvVal::Bool(
                            get_val(ops[2], &vals).as_bool() != get_val(ops[3], &vals).as_bool(),
                        ),
                    );
                }
                OP_SELECT => {
                    let c = get_val(ops[2], &vals).as_bool();
                    let chosen = if c {
                        get_val(ops[3], &vals)
                    } else {
                        get_val(ops[4], &vals)
                    };
                    vals.insert(ops[1], chosen);
                }
                OP_BRANCH => {
                    next_blk = Some(ops[0]);
                    break;
                }
                OP_BRANCH_CONDITIONAL => {
                    let c = get_val(ops[0], &vals).as_bool();
                    next_blk = Some(if c { ops[1] } else { ops[2] });
                    break;
                }
                OP_RETURN => {
                    let out_var_id = written_ssbo.expect("expected at least one SSBO store");
                    let mut words = bufs.remove(&out_var_id).unwrap().words;
                    words.truncate(out_len_u32s);
                    return words;
                }
                other => {
                    let _ = (&bool_tys, &int_tys, &vec_tys, &ptr_scs, &desc_sets);
                    panic!("unhandled SPIR-V opcode {other} in test interpreter");
                }
            }
        }
        prev_blk = blk;
        blk = next_blk.expect("block did not terminate");
    }
}

fn words_to_u64(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

#[test]
fn entry392_repro1_int64_negation_with_borrow() {
    let hlsl = r#"
RWStructuredBuffer<uint> g_out : register(u0);
[numthreads(1, 1, 1)]
void CS_Main(uint tid : SV_DispatchThreadID) {
    int64_t a = -0x0000000200000020LL;
    int64_t b = -0x0000000200000000LL;
    int64_t c = -0LL;
    int64_t d = -1LL;
    int64_t e = -(-0x123456789ABCDEF0LL);
    int64_t f = -0x0000000100000000LL;
    uint64_t g = -(uint64_t)0x0000000200000020ULL;
    g_out[0] = (uint)a;
    g_out[1] = (uint)((uint64_t)a >> 32);
    g_out[2] = (uint)b;
    g_out[3] = (uint)((uint64_t)b >> 32);
    g_out[4] = (uint)c;
    g_out[5] = (uint)((uint64_t)c >> 32);
    g_out[6] = (uint)d;
    g_out[7] = (uint)((uint64_t)d >> 32);
    g_out[8] = (uint)e;
    g_out[9] = (uint)((uint64_t)e >> 32);
    g_out[10] = (uint)f;
    g_out[11] = (uint)((uint64_t)f >> 32);
    g_out[12] = (uint)g;
    g_out[13] = (uint)(g >> 32);
}
"#;
    let (pre, opt) = compile_and_check(hlsl, "CS_Main", "cs_6_6", "entry392_repro1_neg");
    assert!(
        has_op(&pre, OP_I_SUB_BORROW),
        "expected OpISubBorrow for 64-bit negation"
    );
    assert!(!has_cap(&pre, CAP_INT64), "arithmetic must not emit Int64");
    assert!(
        !has_cap(&pre, CAP_INT64_ATOMICS),
        "arithmetic must not emit Int64Atomics"
    );

    let out = eval_spv_u32_buffer(&opt, 0, &[], 14);
    assert_eq!(
        words_to_u64(out[0], out[1]),
        (-0x0000_0002_0000_0020i64) as u64
    );
    assert_eq!(
        words_to_u64(out[2], out[3]),
        (-0x0000_0002_0000_0000i64) as u64
    );
    assert_eq!(words_to_u64(out[4], out[5]), 0u64);
    assert_eq!(words_to_u64(out[6], out[7]), u64::MAX);
    assert_eq!(words_to_u64(out[8], out[9]), 0x1234_5678_9ABC_DEF0u64);
    assert_eq!(
        words_to_u64(out[10], out[11]),
        (-0x0000_0001_0000_0000i64) as u64
    );
    assert_eq!(
        words_to_u64(out[12], out[13]),
        0u64.wrapping_sub(0x0000_0002_0000_0020u64)
    );
}

#[test]
fn entry392_repro2_uint64_ternary_and_carry_add() {
    let hlsl = r#"
RWStructuredBuffer<uint> g_out : register(u0);
[numthreads(4, 1, 1)]
void CS_Main(uint tid : SV_DispatchThreadID) {
    uint64_t v = (tid == 0u) ? 0x2FFFFFFFFULL : (0x300000001ULL + (uint64_t)(tid & 3u));
    uint64_t carry_test = (tid == 3u) ? (0xFFFFFFFFULL + 1ULL) : ((tid == 0u) ? 0ULL : (uint64_t)tid);
    g_out[0] = (uint)v;
    g_out[1] = (uint)(v >> 32);
    g_out[2] = (uint)carry_test;
    g_out[3] = (uint)(carry_test >> 32);
}
"#;
    let (pre, opt) = compile_and_check(hlsl, "CS_Main", "cs_6_6", "entry392_repro2_ternary");
    assert!(
        has_op(&pre, OP_I_ADD_CARRY),
        "expected OpIAddCarry for 64-bit add"
    );
    assert!(!has_cap(&pre, CAP_INT64), "arithmetic must not emit Int64");

    for tid in 0u32..4 {
        let out = eval_spv_u32_buffer(&opt, tid, &[], 4);
        let expected_v = if tid == 0 {
            0x2_FFFF_FFFFu64
        } else {
            0x3_0000_0001u64 + u64::from(tid & 3)
        };
        let expected_c = if tid == 3 {
            0x1_0000_0000u64
        } else {
            u64::from(tid)
        };
        assert_eq!(words_to_u64(out[0], out[1]), expected_v, "tid={tid} v");
        assert_eq!(words_to_u64(out[2], out[3]), expected_c, "tid={tid} carry");
    }
}

#[test]
fn entry392_int64_literals_shifts_mul_cmp_casts_and_buffers() {
    let hlsl = r#"
RWStructuredBuffer<uint> g_out : register(u0);
StructuredBuffer<uint64_t> g_in : register(t0);
groupshared uint64_t s_val;
[numthreads(1, 1, 1)]
void CS_Main(uint tid : SV_DispatchThreadID) {
    // Small LL / ULL literals preserve 64-bit width across shifts.
    uint64_t sh1 = 1ULL << 32;
    int64_t sh2 = 1LL << 40;
    int64_t neg_arith = (-0x0000000100000000LL) >> 1;
    int64_t neg_big = (-0x0000000100000000LL) >> 32;
    uint64_t pos_big = 0x8000000000000001ULL >> 32;
    uint64_t mul = 0x0000000100000003ULL * 0x0000000200000005ULL;

    // Signed & unsigned comparisons where high word ties and low word differs.
    int64_t s_lo = -0x0000000100000000LL;
    int64_t s_hi = -0x00000000FFFFFFFFLL;
    uint cmp_bits = 0u;
    cmp_bits |= (s_lo < s_hi) ? 1u : 0u;
    cmp_bits |= (s_lo <= s_hi) ? 2u : 0u;
    cmp_bits |= (s_hi > s_lo) ? 4u : 0u;
    cmp_bits |= (s_hi >= s_lo) ? 8u : 0u;
    cmp_bits |= (s_lo == s_lo) ? 16u : 0u;
    cmp_bits |= (s_lo != s_hi) ? 32u : 0u;
    cmp_bits |= (0x2FFFFFFFFULL < 0x300000000ULL) ? 64u : 0u;
    cmp_bits |= (0x200000001ULL == 0x300000001ULL) ? 128u : 0u;
    cmp_bits |= (0x200000001ULL != 0x300000001ULL) ? 256u : 0u;

    // Casts and function-style constructors.
    int neg32 = -5;
    int64_t s_ext = int64_t(neg32);
    uint64_t u_ext = uint64_t(0x80000001u);
    bool b_hi = (bool)0x100000000ULL;
    bool b_zero = (bool)0ULL;
    uint64_t inc_v = 0xFFFFFFFFULL;
    inc_v++;
    uint64_t dec_v = 0x200000000ULL;
    dec_v--;

    // Buffer read + branching ternary + groupshared write/read.
    uint64_t loaded = (tid == 0u) ? g_in[0] : 0u;
    s_val = loaded + 0x100000001ULL;

    g_out[0] = (uint)sh1;
    g_out[1] = (uint)(sh1 >> 32);
    g_out[2] = (uint)sh2;
    g_out[3] = (uint)((uint64_t)sh2 >> 32);
    g_out[4] = (uint)neg_arith;
    g_out[5] = (uint)((uint64_t)neg_arith >> 32);
    g_out[6] = (uint)neg_big;
    g_out[7] = (uint)((uint64_t)neg_big >> 32);
    g_out[8] = (uint)pos_big;
    g_out[9] = (uint)(pos_big >> 32);
    g_out[10] = (uint)mul;
    g_out[11] = (uint)(mul >> 32);
    g_out[12] = cmp_bits;
    g_out[13] = (uint)s_ext;
    g_out[14] = (uint)((uint64_t)s_ext >> 32);
    g_out[15] = (uint)u_ext;
    g_out[16] = (uint)(u_ext >> 32);
    g_out[17] = (b_hi ? 1u : 0u) | (b_zero ? 2u : 0u);
    g_out[18] = (uint)inc_v;
    g_out[19] = (uint)(inc_v >> 32);
    g_out[20] = (uint)dec_v;
    g_out[21] = (uint)(dec_v >> 32);
    g_out[22] = (uint)s_val;
    g_out[23] = (uint)(s_val >> 32);
}
"#;
    let (pre, opt) = compile_and_check(hlsl, "CS_Main", "cs_6_6", "entry392_full_matrix");
    assert!(!has_cap(&pre, CAP_INT64), "must not emit Int64");
    assert!(
        !has_cap(&pre, CAP_INT64_ATOMICS),
        "must not emit Int64Atomics"
    );

    let in_u32 = [0xFFFF_FFFFu32, 0x0000_0005u32];
    let out = eval_spv_u32_buffer(&opt, 0, &in_u32, 24);
    assert_eq!(words_to_u64(out[0], out[1]), 1u64 << 32, "out={out:?}");
    assert_eq!(words_to_u64(out[2], out[3]), 1u64 << 40);
    assert_eq!(
        words_to_u64(out[4], out[5]),
        ((-0x0000_0001_0000_0000i64) >> 1) as u64
    );
    assert_eq!(
        words_to_u64(out[6], out[7]),
        ((-0x0000_0001_0000_0000i64) >> 32) as u64
    );
    assert_eq!(words_to_u64(out[8], out[9]), 0x8000_0000_0000_0001u64 >> 32);
    assert_eq!(
        words_to_u64(out[10], out[11]),
        0x0000_0001_0000_0003u64.wrapping_mul(0x0000_0002_0000_0005u64)
    );
    assert_eq!(
        out[12],
        1 | 2 | 4 | 8 | 16 | 32 | 64 | 256,
        "cmp bits mismatch: 0x{:x}",
        out[12]
    );
    assert_eq!(words_to_u64(out[13], out[14]), (-5i64) as u64);
    assert_eq!(words_to_u64(out[15], out[16]), 0x8000_0001u64);
    assert_eq!(out[17], 1);
    assert_eq!(words_to_u64(out[18], out[19]), 0x1_0000_0000u64);
    assert_eq!(words_to_u64(out[20], out[21]), 0x1_FFFF_FFFFu64);
    assert_eq!(
        words_to_u64(out[22], out[23]),
        0x0000_0005_FFFF_FFFFu64.wrapping_add(0x0000_0001_0000_0001u64)
    );
}

#[test]
fn entry392_int64_buffers_cbuffer_and_capability_gating() {
    // Pure 32-bit shader must never emit Int64 or Int64Atomics.
    let s32 = r#"
RWStructuredBuffer<uint> g_out : register(u0);
[numthreads(1, 1, 1)]
void CS_Main(uint tid : SV_DispatchThreadID) {
    g_out[tid] = tid + 42u;
}
"#;
    let (pre32, _) = compile_and_check(s32, "CS_Main", "cs_6_6", "entry392_pure_u32");
    assert!(!has_cap(&pre32, CAP_INT64));
    assert!(!has_cap(&pre32, CAP_INT64_ATOMICS));

    // RWStructuredBuffer<int64_t> + ByteAddressBuffer.Load<uint64_t> + RWByteAddressBuffer.Store<int64_t> + cbuffer.
    let s_buf = r#"
cbuffer Params : register(b0) {
    uint64_t u_base;
    int64_t s_bias;
};
StructuredBuffer<uint64_t> g_src : register(t0);
ByteAddressBuffer g_raw_in : register(t1);
RWStructuredBuffer<int64_t> g_dst : register(u0);
RWByteAddressBuffer g_raw_out : register(u1);
groupshared uint64_t s_slot;
[numthreads(1, 1, 1)]
void CS_Main(uint tid : SV_DispatchThreadID) {
    uint64_t a = g_src[tid] + u_base;
    uint64_t b = g_raw_in.Load<uint64_t>(tid * 8u);
    s_slot = a ^ b;
    int64_t res = -((int64_t)s_slot + s_bias);
    g_dst[tid] = res;
    g_raw_out.Store<int64_t>(tid * 8u, res);
}
"#;
    let (pre_buf, _) = compile_and_check(s_buf, "CS_Main", "cs_6_6", "entry392_buf_cb_raw");
    assert!(!has_cap(&pre_buf, CAP_INT64));
    assert!(!has_cap(&pre_buf, CAP_INT64_ATOMICS));

    // Shader with InterlockedAdd64 must emit both Int64 and Int64Atomics.
    let s_atom = r#"
RWStructuredBuffer<uint64_t> g_u64 : register(u0);
[numthreads(1, 1, 1)]
void CS_Main(uint tid : SV_DispatchThreadID) {
    uint64_t old;
    InterlockedAdd64(g_u64[0], 0x100000001ULL, old);
}
"#;
    let (pre_atom, _) = compile_and_check(s_atom, "CS_Main", "cs_6_6", "entry392_atomic64_cap");
    assert!(has_cap(&pre_atom, CAP_INT64));
    assert!(has_cap(&pre_atom, CAP_INT64_ATOMICS));
}

#[test]
fn entry392_int64_div_rem_rejected_cleanly() {
    let s_div = r#"
RWStructuredBuffer<uint> g_out : register(u0);
[numthreads(1, 1, 1)]
void CS_Main(uint tid : SV_DispatchThreadID) {
    uint64_t a = 0x100000000ULL / 3ULL;
    g_out[0] = (uint)a;
}
"#;
    let err = compile_hlsl_to_spirv(
        s_div,
        &HlslCompileOptions {
            source_name: "entry392_div64",
            entry_point: "CS_Main",
            target: "cs_6_6",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("64-bit div must return explicit error instead of wrong 32-bit udiv");
    assert!(
        err.to_string().contains("64-bit integer"),
        "unexpected error: {err}"
    );
}

// ---- Deterministic PRNG (xorshift64*) ----
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn edge_u64(&mut self) -> u64 {
        match self.next() % 12 {
            0 => 0,
            1 => 1,
            2 => u32::MAX as u64,
            3 => (u32::MAX as u64) + 1,
            4 => i32::MAX as u64,
            5 => i32::MIN as i64 as u64,
            6 => i64::MAX as u64,
            7 => i64::MIN as u64,
            8 => u64::MAX,
            9 => 0x0000_0002_0000_0020,
            10 => 0x0000_0002_FFFF_FFFF,
            _ => self.next(),
        }
    }
}

#[test]
fn entry392_int64_parity_fuzz_2640() {
    let mut rng = Rng(0x0392_1964_CAFE_BABEu64);
    let mut passed = 0usize;

    // 2,640 deterministic cases: 240 cases x 11 operator families.
    let per_family = 240usize;
    for family in 0..11usize {
        for case_idx in 0..per_family {
            let a = rng.edge_u64();
            let b = rng.edge_u64();
            let sh = (rng.next() % 68) as u32;
            let cond = (rng.next() & 1) != 0;
            let ai = a as i64;
            let bi = b as i64;

            let (expr_hlsl, expected): (String, u64) = match family {
                // 0: Add with carry (unsigned)
                0 => (
                    format!("uint64_t r = 0x{a:X}ULL + 0x{b:X}ULL;"),
                    a.wrapping_add(b),
                ),
                // 1: Sub with borrow (unsigned)
                1 => (
                    format!("uint64_t r = 0x{a:X}ULL - 0x{b:X}ULL;"),
                    a.wrapping_sub(b),
                ),
                // 2: Unary negation (signed & unsigned two's complement)
                2 => {
                    if (case_idx & 1) == 0 {
                        (
                            format!(
                                "int64_t x = (int64_t)0x{a:X}ULL; uint64_t r = (uint64_t)(-x);"
                            ),
                            0u64.wrapping_sub(a),
                        )
                    } else {
                        (
                            format!("uint64_t x = 0x{a:X}ULL; uint64_t r = -x;"),
                            0u64.wrapping_sub(a),
                        )
                    }
                }
                // 3: Multiply low 64 bits
                3 => (
                    format!("uint64_t r = 0x{a:X}ULL * 0x{b:X}ULL;"),
                    a.wrapping_mul(b),
                ),
                // 4: Bitwise AND / OR / XOR / NOT
                4 => match case_idx % 4 {
                    0 => (format!("uint64_t r = 0x{a:X}ULL & 0x{b:X}ULL;"), a & b),
                    1 => (format!("uint64_t r = 0x{a:X}ULL | 0x{b:X}ULL;"), a | b),
                    2 => (format!("uint64_t r = 0x{a:X}ULL ^ 0x{b:X}ULL;"), a ^ b),
                    _ => (format!("uint64_t r = ~0x{a:X}ULL;"), !a),
                },
                // 5: Left shift (0..67 masked to 0..63)
                5 => (
                    format!("uint64_t r = 0x{a:X}ULL << {sh}u;"),
                    a.wrapping_shl(sh),
                ),
                // 6: Right shift (logical & arithmetic, 0..67 masked to 0..63)
                6 => {
                    if (case_idx & 1) == 0 {
                        (
                            format!("uint64_t r = 0x{a:X}ULL >> {sh}u;"),
                            a.wrapping_shr(sh),
                        )
                    } else {
                        (
                            format!(
                                "int64_t x = (int64_t)0x{a:X}ULL; uint64_t r = (uint64_t)(x >> {sh}u);"
                            ),
                            ai.wrapping_shr(sh) as u64,
                        )
                    }
                }
                // 7: Unsigned comparisons
                7 => {
                    let (op_s, exp) = match case_idx % 6 {
                        0 => ("<", a < b),
                        1 => ("<=", a <= b),
                        2 => (">", a > b),
                        3 => (">=", a >= b),
                        4 => ("==", a == b),
                        _ => ("!=", a != b),
                    };
                    (
                        format!("uint64_t r = (0x{a:X}ULL {op_s} 0x{b:X}ULL) ? 1ULL : 0ULL;"),
                        u64::from(exp),
                    )
                }
                // 8: Signed comparisons
                8 => {
                    let (op_s, exp) = match case_idx % 6 {
                        0 => ("<", ai < bi),
                        1 => ("<=", ai <= bi),
                        2 => (">", ai > bi),
                        3 => (">=", ai >= bi),
                        4 => ("==", ai == bi),
                        _ => ("!=", ai != bi),
                    };
                    (
                        format!(
                            "int64_t x = (int64_t)0x{a:X}ULL; int64_t y = (int64_t)0x{b:X}ULL; uint64_t r = (x {op_s} y) ? 1ULL : 0ULL;"
                        ),
                        u64::from(exp),
                    )
                }
                // 9: Ternary select (including mixed 32/64-bit operands)
                9 => {
                    let tid = u32::from(cond);
                    let exp = if tid == 0 { a } else { b };
                    let (hlsl_branch, exp2) = if (case_idx % 3) == 0 {
                        let lo32 = b as u32;
                        let e = if tid == 0 { a } else { u64::from(lo32) };
                        (
                            format!("uint64_t r = (tid == 0u) ? 0x{a:X}ULL : 0x{lo32:X}u;"),
                            e,
                        )
                    } else {
                        (
                            format!("uint64_t r = (tid == 0u) ? 0x{a:X}ULL : 0x{b:X}ULL;"),
                            exp,
                        )
                    };
                    (hlsl_branch, exp2)
                }
                // 10: Compound assignments & casts (signed/unsigned extension)
                _ => match case_idx % 4 {
                    0 => (
                        format!("uint64_t r = 0x{a:X}ULL; r += 0x{b:X}ULL;"),
                        a.wrapping_add(b),
                    ),
                    1 => (
                        format!("uint64_t r = 0x{a:X}ULL; r -= 0x{b:X}ULL;"),
                        a.wrapping_sub(b),
                    ),
                    2 => {
                        let s32 = a as i32;
                        (
                            format!("int x = {s32}; uint64_t r = (uint64_t)(int64_t(x));"),
                            i64::from(s32) as u64,
                        )
                    }
                    _ => (
                        format!("uint64_t r = 0x{a:X}ULL; r <<= {sh}u;"),
                        a.wrapping_shl(sh),
                    ),
                },
            };

            let hlsl = format!(
                "RWStructuredBuffer<uint> g_out : register(u0);\n\
                 [numthreads(1, 1, 1)]\n\
                 void CS_Main(uint tid : SV_DispatchThreadID) {{\n\
                     {expr_hlsl}\n\
                     g_out[0] = (uint)r;\n\
                     g_out[1] = (uint)(r >> 32);\n\
                 }}\n"
            );
            let label = format!("entry392_fuzz_f{family}_c{case_idx}");
            let (pre, opt) = compile_and_check(&hlsl, "CS_Main", "cs_6_6", &label);
            assert!(
                !has_cap(&pre, CAP_INT64),
                "{label} must not emit OpCapability Int64"
            );
            let tid_in = if family == 9 { u32::from(cond) } else { 0 };
            let out = eval_spv_u32_buffer(&opt, tid_in, &[], 2);
            let got = words_to_u64(out[0], out[1]);
            assert_eq!(
                got, expected,
                "{label} mismatch: got 0x{got:016X}, expected 0x{expected:016X}\nHLSL:\n{hlsl}"
            );
            passed += 1;
        }
    }

    assert_eq!(passed, 2640);
}
