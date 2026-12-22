//! Entry #563 integration tests:
//! 1. Tightened `validate_spirv` Rule A (`OpAtomic*` storage class, type, scope, semantics):
//!    - Pointer must be `OpTypePointer` in an atomic-eligible storage class (`Workgroup`,
//!      `CrossWorkgroup`, `Generic`, `Uniform`, `Image`, `StorageBuffer`, `PhysicalStorageBuffer`).
//!    - Scope must be a 32-bit scalar integer `OpConstant` in `0..=6`.
//!    - Memory Semantics (and `Unequal` on `OpAtomicCompareExchange`) must be a 32-bit scalar
//!      integer `OpConstant` with valid non-conflicting ordering bits (`OpAtomicLoad` and
//!      `Unequal` cannot set `Release`/`AcquireRelease`; `OpAtomicStore` cannot set
//!      `Acquire`/`AcquireRelease`).
//! 2. Tightened `validate_spirv` Rule B (`OpGroupNonUniform*` scope and capability hygiene):
//!    - Adds `OpGroupNonUniformLogicalAnd`/`Or`/`Xor` (362..=364) and `GroupNonUniformClustered` (67).
//!    - Enforces `Scope::Subgroup` (3), capability presence (61..=68), and bool/int/float typing.
//! 3. Tightened `validate_spirv` Rule C (`OpImage*` image-operand mask hygiene):
//!    - Extends mask validation to `OpImageFetch`, `OpImageRead`, and `OpImageWrite`.
//!    - Rejects mutually exclusive mask bits (`Bias`+`Lod`, `Bias`+`Grad`, `Grad`+`Lod`,
//!      `ConstOffset`+`Offset`, `MinLod`+`Lod`).
//!    - Rejects truncated trailing operand IDs and checks operand types.
//! 4. 2,640-case deterministic multi-stage fuzz suite (528 each across `cs_6_6`, `ps_6_6`,
//!    `ms_6_5`, `as_6_5`, `lib_6_5`) exercising atomics, subgroup ops, and image operands.

use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header and opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_ATOMIC_LOAD: u16 = 227;
const OP_ATOMIC_STORE: u16 = 228;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_LOGICAL_AND: u16 = 362;
const OP_GROUP_NON_UNIFORM_LOGICAL_OR: u16 = 363;
const OP_GROUP_NON_UNIFORM_LOGICAL_XOR: u16 = 364;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_MIN_LOD: u32 = 42;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u32 = 66;
const CAP_GROUP_NON_UNIFORM_CLUSTERED: u32 = 67;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;

// Execution models & modes
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// Storage classes
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_WORKGROUP: u32 = 4;
const SC_PRIVATE: u32 = 6;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;

// Decorations
const DEC_BLOCK: u32 = 2;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

// Scopes
const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;

// Memory semantics
const SEM_NONE: u32 = 0x0000;
const SEM_ACQUIRE: u32 = 0x0002;
const SEM_RELEASE: u32 = 0x0004;
const SEM_ACQ_REL: u32 = 0x0008;
const SEM_SEQ_CST: u32 = 0x0010;

fn encode_str(s: &str) -> Vec<u32> {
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

struct SpvBuilder {
    bound: u32,
    caps: Vec<Vec<u32>>,
    decos: Vec<Vec<u32>>,
    types: Vec<Vec<u32>>,
    body: Vec<Vec<u32>>,
    fn_vars: Vec<Vec<u32>>,
    exec_model: u32,
}

impl SpvBuilder {
    fn new(exec_model: u32) -> Self {
        Self {
            bound: 1,
            caps: Vec::new(),
            decos: Vec::new(),
            types: Vec::new(),
            body: Vec::new(),
            fn_vars: Vec::new(),
            exec_model,
        }
    }

    fn id(&mut self) -> u32 {
        let i = self.bound;
        self.bound += 1;
        i
    }

    fn inst(op: u16, ops: &[u32]) -> Vec<u32> {
        let wc = (ops.len() + 1) as u32;
        let mut v = Vec::with_capacity(wc as usize);
        v.push((wc << 16) | u32::from(op));
        v.extend_from_slice(ops);
        v
    }

    fn cap(&mut self, c: u32) {
        self.caps.push(Self::inst(OP_CAPABILITY, &[c]));
    }

    fn deco(&mut self, ops: &[u32]) {
        self.decos.push(Self::inst(OP_DECORATE, ops));
    }

    fn mdeco(&mut self, ops: &[u32]) {
        self.decos.push(Self::inst(OP_MEMBER_DECORATE, ops));
    }

    fn ty(&mut self, op: u16, ops: &[u32]) {
        self.types.push(Self::inst(op, ops));
    }

    fn var(&mut self, op: u16, ops: &[u32]) {
        self.fn_vars.push(Self::inst(op, ops));
    }

    fn emit(&mut self, op: u16, ops: &[u32]) {
        self.body.push(Self::inst(op, ops));
    }

    fn finish(self, main_id: u32, t_void: u32, t_fn: u32, entry_label: u32) -> Vec<u32> {
        let mut words = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, self.bound, 0];
        for c in self.caps {
            words.extend(c);
        }
        words.extend(Self::inst(OP_MEMORY_MODEL, &[0, 1]));
        let mut ep = vec![self.exec_model, main_id];
        ep.extend(encode_str("main"));
        words.extend(Self::inst(OP_ENTRY_POINT, &ep));
        if self.exec_model == EXEC_MODEL_FRAGMENT {
            words.extend(Self::inst(
                OP_EXECUTION_MODE,
                &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
            ));
        } else {
            words.extend(Self::inst(
                OP_EXECUTION_MODE,
                &[main_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
            ));
        }
        for d in self.decos {
            words.extend(d);
        }
        for t in self.types {
            words.extend(t);
        }
        words.extend(Self::inst(OP_FUNCTION, &[t_void, main_id, 0, t_fn]));
        words.extend(Self::inst(OP_LABEL, &[entry_label]));
        for v in self.fn_vars {
            words.extend(v);
        }
        for b in self.body {
            words.extend(b);
        }
        words.extend(Self::inst(OP_RETURN, &[]));
        words.extend(Self::inst(OP_FUNCTION_END, &[]));
        words
    }
}

#[allow(clippy::too_many_arguments)]
fn build_atomic_module(
    sc: u32,
    scope_width: u32,
    scope_val: u64,
    sem_width: u32,
    sem_val: u64,
    atomic_op: u16,
    unequal_sem: Option<u32>,
    data_width: u32,
    declare_int64_atomics: bool,
) -> Vec<u32> {
    let mut b = SpvBuilder::new(EXEC_MODEL_GL_COMPUTE);
    b.cap(CAP_SHADER);
    if scope_width == 64 || sem_width == 64 || data_width == 64 {
        b.cap(CAP_INT64);
    }
    if declare_int64_atomics {
        b.cap(CAP_INT64_ATOMICS);
    }

    let t_void = b.id();
    let t_fn = b.id();
    let t_u32 = b.id();
    let t_data = if data_width == 32 { t_u32 } else { b.id() };
    let t_scope = if scope_width == 32 { t_u32 } else { b.id() };
    let t_sem = if sem_width == 32 { t_u32 } else { b.id() };
    let t_ptr = b.id();
    let main_id = b.id();
    let entry_label = b.id();

    b.ty(OP_TYPE_VOID, &[t_void]);
    b.ty(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.ty(OP_TYPE_INT, &[t_u32, 32, 0]);
    if t_data != t_u32 {
        b.ty(OP_TYPE_INT, &[t_data, data_width, 0]);
    }
    if t_scope != t_u32 && t_scope != t_data {
        b.ty(OP_TYPE_INT, &[t_scope, scope_width, 0]);
    }
    if t_sem != t_u32 && t_sem != t_data && t_sem != t_scope {
        b.ty(OP_TYPE_INT, &[t_sem, sem_width, 0]);
    }

    let c_scope = b.id();
    if scope_width == 64 {
        b.ty(
            OP_CONSTANT,
            &[t_scope, c_scope, scope_val as u32, (scope_val >> 32) as u32],
        );
    } else {
        b.ty(OP_CONSTANT, &[t_scope, c_scope, scope_val as u32]);
    }
    let c_sem = b.id();
    if sem_width == 64 {
        b.ty(
            OP_CONSTANT,
            &[t_sem, c_sem, sem_val as u32, (sem_val >> 32) as u32],
        );
    } else {
        b.ty(OP_CONSTANT, &[t_sem, c_sem, sem_val as u32]);
    }
    let c_val = b.id();
    if data_width == 64 {
        b.ty(OP_CONSTANT, &[t_data, c_val, 1, 0]);
    } else {
        b.ty(OP_CONSTANT, &[t_data, c_val, 1]);
    }
    let c_uneq = unequal_sem.map(|u| {
        let id = b.id();
        b.ty(OP_CONSTANT, &[t_u32, id, u]);
        id
    });

    let v_ptr = b.id();
    if sc == SC_STORAGE_BUFFER {
        let t_struct = b.id();
        let t_ptr_s = b.id();
        b.ty(OP_TYPE_STRUCT, &[t_struct, t_data]);
        b.deco(&[t_struct, DEC_BLOCK]);
        b.mdeco(&[t_struct, 0, DEC_OFFSET, 0]);
        b.ty(OP_TYPE_POINTER, &[t_ptr_s, SC_STORAGE_BUFFER, t_struct]);
        b.ty(OP_TYPE_POINTER, &[t_ptr, SC_STORAGE_BUFFER, t_data]);
        b.deco(&[v_ptr, DEC_DESCRIPTOR_SET, 0]);
        b.deco(&[v_ptr, DEC_BINDING, 0]);
        b.ty(OP_VARIABLE, &[t_ptr_s, v_ptr, SC_STORAGE_BUFFER]);
        let r_ptr = b.id();
        let c_zero = b.id();
        b.ty(OP_CONSTANT, &[t_u32, c_zero, 0]);
        b.emit(65 /* OpAccessChain */, &[t_ptr, r_ptr, v_ptr, c_zero]);
        let res = b.id();
        match atomic_op {
            OP_ATOMIC_LOAD => b.emit(OP_ATOMIC_LOAD, &[t_data, res, r_ptr, c_scope, c_sem]),
            OP_ATOMIC_STORE => b.emit(OP_ATOMIC_STORE, &[r_ptr, c_scope, c_sem, c_val]),
            OP_ATOMIC_COMPARE_EXCHANGE => b.emit(
                OP_ATOMIC_COMPARE_EXCHANGE,
                &[
                    t_data,
                    res,
                    r_ptr,
                    c_scope,
                    c_sem,
                    c_uneq.unwrap_or(c_sem),
                    c_val,
                    c_val,
                ],
            ),
            _ => b.emit(atomic_op, &[t_data, res, r_ptr, c_scope, c_sem, c_val]),
        }
    } else if sc == SC_FUNCTION {
        b.ty(OP_TYPE_POINTER, &[t_ptr, SC_FUNCTION, t_data]);
        b.var(OP_VARIABLE, &[t_ptr, v_ptr, SC_FUNCTION]);
        let res = b.id();
        b.emit(atomic_op, &[t_data, res, v_ptr, c_scope, c_sem, c_val]);
    } else {
        b.ty(OP_TYPE_POINTER, &[t_ptr, sc, t_data]);
        b.ty(OP_VARIABLE, &[t_ptr, v_ptr, sc]);
        let res = b.id();
        match atomic_op {
            OP_ATOMIC_LOAD => b.emit(OP_ATOMIC_LOAD, &[t_data, res, v_ptr, c_scope, c_sem]),
            OP_ATOMIC_STORE => b.emit(OP_ATOMIC_STORE, &[v_ptr, c_scope, c_sem, c_val]),
            OP_ATOMIC_COMPARE_EXCHANGE => b.emit(
                OP_ATOMIC_COMPARE_EXCHANGE,
                &[
                    t_data,
                    res,
                    v_ptr,
                    c_scope,
                    c_sem,
                    c_uneq.unwrap_or(c_sem),
                    c_val,
                    c_val,
                ],
            ),
            _ => b.emit(atomic_op, &[t_data, res, v_ptr, c_scope, c_sem, c_val]),
        }
    }

    b.finish(main_id, t_void, t_fn, entry_label)
}

#[test]
fn rule_a_atomics_positive_and_negative() {
    // Valid cases
    let ok_ssbo_add = build_atomic_module(
        SC_STORAGE_BUFFER,
        32,
        u64::from(SCOPE_DEVICE),
        32,
        u64::from(SEM_ACQ_REL),
        OP_ATOMIC_I_ADD,
        None,
        32,
        false,
    );
    assert!(validate_spirv(&ok_ssbo_add).is_ok());

    let ok_wg_load = build_atomic_module(
        SC_WORKGROUP,
        32,
        u64::from(SCOPE_WORKGROUP),
        32,
        u64::from(SEM_ACQUIRE),
        OP_ATOMIC_LOAD,
        None,
        32,
        false,
    );
    assert!(validate_spirv(&ok_wg_load).is_ok());

    let ok_wg_store = build_atomic_module(
        SC_WORKGROUP,
        32,
        u64::from(SCOPE_WORKGROUP),
        32,
        u64::from(SEM_RELEASE),
        OP_ATOMIC_STORE,
        None,
        32,
        false,
    );
    assert!(validate_spirv(&ok_wg_store).is_ok());

    let ok_cas = build_atomic_module(
        SC_WORKGROUP,
        32,
        u64::from(SCOPE_DEVICE),
        32,
        u64::from(SEM_ACQ_REL),
        OP_ATOMIC_COMPARE_EXCHANGE,
        Some(SEM_ACQUIRE),
        32,
        false,
    );
    assert!(validate_spirv(&ok_cas).is_ok());

    let ok_i64 = build_atomic_module(
        SC_STORAGE_BUFFER,
        32,
        u64::from(SCOPE_DEVICE),
        32,
        u64::from(SEM_SEQ_CST),
        OP_ATOMIC_I_ADD,
        None,
        64,
        true,
    );
    assert!(validate_spirv(&ok_i64).is_ok());

    // Negative: ineligible storage class (Function, Private)
    for bad_sc in [SC_FUNCTION, SC_PRIVATE] {
        let spv = build_atomic_module(
            bad_sc,
            32,
            u64::from(SCOPE_WORKGROUP),
            32,
            u64::from(SEM_NONE),
            OP_ATOMIC_I_ADD,
            None,
            32,
            false,
        );
        assert!(
            validate_spirv(&spv).is_err(),
            "expected error for storage class {bad_sc}"
        );
    }

    // Negative: invalid scope value (> 6)
    let bad_scope = build_atomic_module(
        SC_WORKGROUP,
        32,
        7,
        32,
        u64::from(SEM_NONE),
        OP_ATOMIC_I_ADD,
        None,
        32,
        false,
    );
    assert!(validate_spirv(&bad_scope).is_err());

    // Negative: 64-bit scope constant
    let bad_scope_64 = build_atomic_module(
        SC_WORKGROUP,
        64,
        u64::from(SCOPE_WORKGROUP),
        32,
        u64::from(SEM_NONE),
        OP_ATOMIC_I_ADD,
        None,
        32,
        false,
    );
    assert!(validate_spirv(&bad_scope_64).is_err());

    // Negative: conflicting ordering bits (Acquire | Release)
    let bad_sem_conflict = build_atomic_module(
        SC_WORKGROUP,
        32,
        u64::from(SCOPE_WORKGROUP),
        32,
        u64::from(SEM_ACQUIRE | SEM_RELEASE),
        OP_ATOMIC_I_ADD,
        None,
        32,
        false,
    );
    assert!(validate_spirv(&bad_sem_conflict).is_err());

    // Negative: unknown/reserved semantics bit (0x0020)
    let bad_sem_bits = build_atomic_module(
        SC_WORKGROUP,
        32,
        u64::from(SCOPE_WORKGROUP),
        32,
        0x0020,
        OP_ATOMIC_I_ADD,
        None,
        32,
        false,
    );
    assert!(validate_spirv(&bad_sem_bits).is_err());

    // Negative: 64-bit semantics constant
    let bad_sem_64 = build_atomic_module(
        SC_WORKGROUP,
        32,
        u64::from(SCOPE_WORKGROUP),
        64,
        u64::from(SEM_NONE),
        OP_ATOMIC_I_ADD,
        None,
        32,
        false,
    );
    assert!(validate_spirv(&bad_sem_64).is_err());

    // Negative: OpAtomicLoad with Release or AcquireRelease
    for sem in [SEM_RELEASE, SEM_ACQ_REL] {
        let spv = build_atomic_module(
            SC_WORKGROUP,
            32,
            u64::from(SCOPE_WORKGROUP),
            32,
            u64::from(sem),
            OP_ATOMIC_LOAD,
            None,
            32,
            false,
        );
        assert!(
            validate_spirv(&spv).is_err(),
            "expected error for OpAtomicLoad sem 0x{sem:x}"
        );
    }

    // Negative: OpAtomicStore with Acquire or AcquireRelease
    for sem in [SEM_ACQUIRE, SEM_ACQ_REL] {
        let spv = build_atomic_module(
            SC_WORKGROUP,
            32,
            u64::from(SCOPE_WORKGROUP),
            32,
            u64::from(sem),
            OP_ATOMIC_STORE,
            None,
            32,
            false,
        );
        assert!(
            validate_spirv(&spv).is_err(),
            "expected error for OpAtomicStore sem 0x{sem:x}"
        );
    }

    // Negative: OpAtomicCompareExchange Unequal semantics with Release
    let bad_uneq = build_atomic_module(
        SC_WORKGROUP,
        32,
        u64::from(SCOPE_WORKGROUP),
        32,
        u64::from(SEM_ACQ_REL),
        OP_ATOMIC_COMPARE_EXCHANGE,
        Some(SEM_RELEASE),
        32,
        false,
    );
    assert!(validate_spirv(&bad_uneq).is_err());

    // Negative: 64-bit atomic missing Int64Atomics
    let missing_i64a = build_atomic_module(
        SC_STORAGE_BUFFER,
        32,
        u64::from(SCOPE_DEVICE),
        32,
        u64::from(SEM_NONE),
        OP_ATOMIC_I_ADD,
        None,
        64,
        false,
    );
    assert!(validate_spirv(&missing_i64a).is_err());
}

fn build_gnu_module(caps: &[u32], scope_val: u32, op: u16, clustered: bool) -> Vec<u32> {
    let mut b = SpvBuilder::new(EXEC_MODEL_GL_COMPUTE);
    b.cap(CAP_SHADER);
    for &c in caps {
        b.cap(c);
    }
    let t_void = b.id();
    let t_fn = b.id();
    let t_bool = b.id();
    let t_u32 = b.id();
    let t_uvec4 = b.id();
    let c_scope = b.id();
    let c_true = b.id();
    let c_one = b.id();
    let c_four = b.id();
    let main_id = b.id();
    let entry_label = b.id();
    let res = b.id();

    b.ty(OP_TYPE_VOID, &[t_void]);
    b.ty(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.ty(OP_TYPE_BOOL, &[t_bool]);
    b.ty(OP_TYPE_INT, &[t_u32, 32, 0]);
    b.ty(OP_TYPE_VECTOR, &[t_uvec4, t_u32, 4]);
    b.ty(OP_CONSTANT, &[t_u32, c_scope, scope_val]);
    b.ty(OP_CONSTANT_TRUE, &[t_bool, c_true]);
    b.ty(OP_CONSTANT, &[t_u32, c_one, 1]);
    b.ty(OP_CONSTANT, &[t_u32, c_four, 4]);

    match op {
        OP_GROUP_NON_UNIFORM_ELECT => b.emit(op, &[t_bool, res, c_scope]),
        OP_GROUP_NON_UNIFORM_BALLOT => b.emit(op, &[t_uvec4, res, c_scope, c_true]),
        OP_GROUP_NON_UNIFORM_SHUFFLE_UP => b.emit(op, &[t_u32, res, c_scope, c_one, c_one]),
        OP_GROUP_NON_UNIFORM_QUAD_SWAP => b.emit(op, &[t_u32, res, c_scope, c_one, c_one]),
        OP_GROUP_NON_UNIFORM_LOGICAL_AND
        | OP_GROUP_NON_UNIFORM_LOGICAL_OR
        | OP_GROUP_NON_UNIFORM_LOGICAL_XOR => {
            if clustered {
                b.emit(op, &[t_bool, res, c_scope, 3, c_true, c_four]);
            } else {
                b.emit(op, &[t_bool, res, c_scope, 0, c_true]);
            }
        }
        OP_GROUP_NON_UNIFORM_I_ADD => {
            if clustered {
                b.emit(op, &[t_u32, res, c_scope, 3, c_one, c_four]);
            } else {
                b.emit(op, &[t_u32, res, c_scope, 0, c_one]);
            }
        }
        _ => unreachable!(),
    }

    b.finish(main_id, t_void, t_fn, entry_label)
}

#[test]
fn rule_b_group_non_uniform_positive_and_negative() {
    // Valid logical ops
    for op in [
        OP_GROUP_NON_UNIFORM_LOGICAL_AND,
        OP_GROUP_NON_UNIFORM_LOGICAL_OR,
        OP_GROUP_NON_UNIFORM_LOGICAL_XOR,
    ] {
        let ok = build_gnu_module(
            &[CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_ARITHMETIC],
            SCOPE_SUBGROUP,
            op,
            false,
        );
        assert!(validate_spirv(&ok).is_ok());

        let missing_arith = build_gnu_module(&[CAP_GROUP_NON_UNIFORM], SCOPE_SUBGROUP, op, false);
        assert!(validate_spirv(&missing_arith).is_err());

        let bad_scope = build_gnu_module(
            &[CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_ARITHMETIC],
            SCOPE_WORKGROUP,
            op,
            false,
        );
        assert!(validate_spirv(&bad_scope).is_err());
    }

    // Valid & invalid clustered ops
    let ok_clustered = build_gnu_module(
        &[
            CAP_GROUP_NON_UNIFORM,
            CAP_GROUP_NON_UNIFORM_ARITHMETIC,
            CAP_GROUP_NON_UNIFORM_CLUSTERED,
        ],
        SCOPE_SUBGROUP,
        OP_GROUP_NON_UNIFORM_I_ADD,
        true,
    );
    assert!(validate_spirv(&ok_clustered).is_ok());

    let missing_clustered = build_gnu_module(
        &[CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_ARITHMETIC],
        SCOPE_SUBGROUP,
        OP_GROUP_NON_UNIFORM_I_ADD,
        true,
    );
    assert!(validate_spirv(&missing_clustered).is_err());

    // Missing capabilities for other GroupNonUniform families
    assert!(validate_spirv(&build_gnu_module(
        &[],
        SCOPE_SUBGROUP,
        OP_GROUP_NON_UNIFORM_ELECT,
        false
    ))
    .is_err());
    assert!(validate_spirv(&build_gnu_module(
        &[CAP_GROUP_NON_UNIFORM],
        SCOPE_SUBGROUP,
        OP_GROUP_NON_UNIFORM_BALLOT,
        false
    ))
    .is_err());
    assert!(validate_spirv(&build_gnu_module(
        &[CAP_GROUP_NON_UNIFORM],
        SCOPE_SUBGROUP,
        OP_GROUP_NON_UNIFORM_SHUFFLE_UP,
        false
    ))
    .is_err());
    assert!(validate_spirv(&build_gnu_module(
        &[CAP_GROUP_NON_UNIFORM],
        SCOPE_SUBGROUP,
        OP_GROUP_NON_UNIFORM_QUAD_SWAP,
        false
    ))
    .is_err());

    // Valid ShuffleUp / QuadSwap / Ballot / Elect
    assert!(validate_spirv(&build_gnu_module(
        &[CAP_GROUP_NON_UNIFORM],
        SCOPE_SUBGROUP,
        OP_GROUP_NON_UNIFORM_ELECT,
        false
    ))
    .is_ok());
    assert!(validate_spirv(&build_gnu_module(
        &[CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_BALLOT],
        SCOPE_SUBGROUP,
        OP_GROUP_NON_UNIFORM_BALLOT,
        false
    ))
    .is_ok());
    assert!(validate_spirv(&build_gnu_module(
        &[
            CAP_GROUP_NON_UNIFORM,
            CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE,
        ],
        SCOPE_SUBGROUP,
        OP_GROUP_NON_UNIFORM_SHUFFLE_UP,
        false
    ))
    .is_ok());
    assert!(validate_spirv(&build_gnu_module(
        &[CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_QUAD],
        SCOPE_SUBGROUP,
        OP_GROUP_NON_UNIFORM_QUAD_SWAP,
        false
    ))
    .is_ok());
}

fn build_image_module(op: u16, mask_and_extra: Option<(u32, &[u8])>) -> Vec<u32> {
    // Extra byte tags: b'f' = f32, b'v' = vec2 f32, b'i' = i32, b'c' = ivec2 const, b'o' = ivec2 var/const
    let mut b = SpvBuilder::new(EXEC_MODEL_FRAGMENT);
    b.cap(CAP_SHADER);
    b.cap(CAP_MIN_LOD);
    let t_void = b.id();
    let t_fn = b.id();
    let t_f32 = b.id();
    let t_i32 = b.id();
    let t_v2f = b.id();
    let t_v2i = b.id();
    let t_v4f = b.id();
    let t_img = b.id();
    let t_samp = b.id();
    let t_simg = b.id();
    let t_ptr_img = b.id();
    let t_ptr_samp = b.id();
    let c_f0 = b.id();
    let c_i0 = b.id();
    let c_v2f = b.id();
    let c_v2i = b.id();
    let c_v4f = b.id();
    let v_img = b.id();
    let v_samp = b.id();
    let main_id = b.id();
    let entry_label = b.id();

    let sampled_flag = if op == OP_IMAGE_WRITE { 2 } else { 1 };
    b.ty(OP_TYPE_VOID, &[t_void]);
    b.ty(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.ty(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.ty(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.ty(OP_TYPE_VECTOR, &[t_v2f, t_f32, 2]);
    b.ty(OP_TYPE_VECTOR, &[t_v2i, t_i32, 2]);
    b.ty(OP_TYPE_VECTOR, &[t_v4f, t_f32, 4]);
    b.ty(
        OP_TYPE_IMAGE,
        &[t_img, t_f32, 1 /* 2D */, 0, 0, 0, sampled_flag, 0],
    );
    b.ty(OP_TYPE_SAMPLER, &[t_samp]);
    b.ty(OP_TYPE_SAMPLED_IMAGE, &[t_simg, t_img]);
    b.ty(OP_TYPE_POINTER, &[t_ptr_img, SC_UNIFORM_CONSTANT, t_img]);
    b.ty(OP_TYPE_POINTER, &[t_ptr_samp, SC_UNIFORM_CONSTANT, t_samp]);
    b.ty(OP_CONSTANT, &[t_f32, c_f0, 0]);
    b.ty(OP_CONSTANT, &[t_i32, c_i0, 0]);
    b.ty(OP_CONSTANT_COMPOSITE, &[t_v2f, c_v2f, c_f0, c_f0]);
    b.ty(OP_CONSTANT_COMPOSITE, &[t_v2i, c_v2i, c_i0, c_i0]);
    b.ty(
        OP_CONSTANT_COMPOSITE,
        &[t_v4f, c_v4f, c_f0, c_f0, c_f0, c_f0],
    );
    b.deco(&[v_img, DEC_DESCRIPTOR_SET, 0]);
    b.deco(&[v_img, DEC_BINDING, 0]);
    b.ty(OP_VARIABLE, &[t_ptr_img, v_img, SC_UNIFORM_CONSTANT]);
    b.deco(&[v_samp, DEC_DESCRIPTOR_SET, 0]);
    b.deco(&[v_samp, DEC_BINDING, 1]);
    b.ty(OP_VARIABLE, &[t_ptr_samp, v_samp, SC_UNIFORM_CONSTANT]);

    let img_val = b.id();
    b.emit(OP_LOAD, &[t_img, img_val, v_img]);
    let mut ops = match op {
        OP_IMAGE_SAMPLE_IMPLICIT_LOD | OP_IMAGE_SAMPLE_EXPLICIT_LOD => {
            let samp_val = b.id();
            let simg_val = b.id();
            let res = b.id();
            b.emit(OP_LOAD, &[t_samp, samp_val, v_samp]);
            b.emit(OP_SAMPLED_IMAGE, &[t_simg, simg_val, img_val, samp_val]);
            vec![t_v4f, res, simg_val, c_v2f]
        }
        OP_IMAGE_FETCH | OP_IMAGE_READ => {
            let res = b.id();
            vec![t_v4f, res, img_val, c_v2i]
        }
        OP_IMAGE_WRITE => {
            vec![img_val, c_v2i, c_v4f]
        }
        _ => unreachable!(),
    };

    if let Some((mask, extra)) = mask_and_extra {
        ops.push(mask);
        for &tag in extra {
            ops.push(match tag {
                b'f' => c_f0,
                b'v' => c_v2f,
                b'i' => c_i0,
                b'c' => c_v2i,
                _ => unreachable!(),
            });
        }
    }
    b.emit(op, &ops);
    b.finish(main_id, t_void, t_fn, entry_label)
}

#[test]
fn rule_c_image_operands_positive_and_negative() {
    // Valid cases
    assert!(validate_spirv(&build_image_module(
        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
        Some((0x02, b"f"))
    ))
    .is_ok());
    assert!(validate_spirv(&build_image_module(
        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
        Some((0x04, b"vv"))
    ))
    .is_ok());
    assert!(validate_spirv(&build_image_module(
        OP_IMAGE_SAMPLE_IMPLICIT_LOD,
        Some((0x01 | 0x08, b"fc"))
    ))
    .is_ok());
    assert!(validate_spirv(&build_image_module(OP_IMAGE_FETCH, Some((0x02, b"i")))).is_ok());
    assert!(validate_spirv(&build_image_module(OP_IMAGE_WRITE, Some((0x02, b"f")))).is_ok());

    // Mutually exclusive mask bits
    for (op, mask, extra) in [
        (OP_IMAGE_SAMPLE_IMPLICIT_LOD, 0x01 | 0x02, &b"ff"[..]),
        (OP_IMAGE_SAMPLE_IMPLICIT_LOD, 0x01 | 0x04, &b"fvv"[..]),
        (OP_IMAGE_SAMPLE_EXPLICIT_LOD, 0x04 | 0x02, &b"fvv"[..]),
        (OP_IMAGE_SAMPLE_IMPLICIT_LOD, 0x08 | 0x10, &b"cc"[..]),
        (OP_IMAGE_SAMPLE_IMPLICIT_LOD, 0x80 | 0x02, &b"ff"[..]),
        (OP_IMAGE_FETCH, 0x08 | 0x10, &b"cc"[..]),
        (OP_IMAGE_WRITE, 0x01 | 0x02, &b"ff"[..]),
    ] {
        assert!(
            validate_spirv(&build_image_module(op, Some((mask, extra)))).is_err(),
            "expected conflict error for op {op} mask 0x{mask:x}"
        );
    }

    // Truncated trailing operands
    for (op, mask, extra) in [
        (OP_IMAGE_SAMPLE_IMPLICIT_LOD, 0x01, &b""[..]),
        (OP_IMAGE_SAMPLE_EXPLICIT_LOD, 0x02, &b""[..]),
        (OP_IMAGE_SAMPLE_EXPLICIT_LOD, 0x04, &b"v"[..]),
        (OP_IMAGE_SAMPLE_IMPLICIT_LOD, 0x08, &b""[..]),
        (OP_IMAGE_SAMPLE_IMPLICIT_LOD, 0x10, &b""[..]),
        (OP_IMAGE_SAMPLE_IMPLICIT_LOD, 0x40, &b""[..]),
        (OP_IMAGE_SAMPLE_IMPLICIT_LOD, 0x80, &b""[..]),
        (OP_IMAGE_FETCH, 0x02, &b""[..]),
        (OP_IMAGE_READ, 0x40, &b""[..]),
        (OP_IMAGE_WRITE, 0x02, &b""[..]),
    ] {
        assert!(
            validate_spirv(&build_image_module(op, Some((mask, extra)))).is_err(),
            "expected truncation error for op {op} mask 0x{mask:x}"
        );
    }

    // Wrong operand types
    for (op, mask, extra) in [
        (OP_IMAGE_SAMPLE_IMPLICIT_LOD, 0x01, &b"i"[..]), // Bias must be float
        (OP_IMAGE_SAMPLE_EXPLICIT_LOD, 0x04, &b"fv"[..]), // Grad dx/dy mismatch
        (OP_IMAGE_SAMPLE_IMPLICIT_LOD, 0x10, &b"v"[..]), // Offset must be int
        (OP_IMAGE_SAMPLE_IMPLICIT_LOD, 0x40, &b"f"[..]), // Sample must be int
        (OP_IMAGE_FETCH, 0x02, &b"f"[..]),               // OpImageFetch Lod must be int
    ] {
        assert!(
            validate_spirv(&build_image_module(op, Some((mask, extra)))).is_err(),
            "expected type error for op {op} mask 0x{mask:x}"
        );
    }
}

fn compile_and_check(hlsl: &str, entry: &str, profile: &str, label: &str) {
    let opts = HlslCompileOptions {
        entry_point: entry,
        target: profile,
        source_name: label,
        defines: &[],
        flags: 0,
    };
    let compiled = compile_hlsl_to_spirv(hlsl, &opts)
        .unwrap_or_else(|e| panic!("[{label}] compile failed ({profile}): {e}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv failed ({profile}): {e}"));
    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed ({profile}): {e}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("[{label}] post-opt validate_spirv failed ({profile}): {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed ({profile}): {e}"));
    assert_eq!(opt1, opt2, "[{label}] optimizer not idempotent ({profile})");
}

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn gen_fuzz_hlsl(profile: &str, seed: u64) -> String {
    let mut rng = XorShift64(seed.max(1));
    let atomic_ops = [
        "InterlockedAdd",
        "InterlockedAnd",
        "InterlockedOr",
        "InterlockedXor",
        "InterlockedMin",
        "InterlockedMax",
        "InterlockedExchange",
    ];
    let aop = atomic_ops[rng.pick(atomic_ops.len())];
    let val = (rng.next() & 0x1f) + 1;
    let wave_kind = rng.pick(6);
    let wave_expr = match wave_kind {
        0 => "WaveActiveSum(v)".to_string(),
        1 => "WaveActiveMax(v)".to_string(),
        2 => "WaveActiveBitOr(v)".to_string(),
        3 => "WavePrefixSum(v)".to_string(),
        4 => "WaveReadLaneFirst(v)".to_string(),
        _ => "WaveActiveCountBits(v > 3u)".to_string(),
    };
    let sample_kind = rng.pick(4);
    let tex_expr = match sample_kind {
        0 => "gTex.SampleLevel(gSamp, uv, 0.0)".to_string(),
        1 => "gTex.SampleGrad(gSamp, uv, float2(0.01, 0.0), float2(0.0, 0.01))".to_string(),
        2 => "gTex.Load(int3(int(idx & 7u), 0, 0))".to_string(),
        _ => {
            if profile == "ps_6_6" {
                "gTex.SampleBias(gSamp, uv, 0.25)".to_string()
            } else {
                "gTex.SampleLevel(gSamp, uv, 1.0)".to_string()
            }
        }
    };
    let base_decls = r#"
RWStructuredBuffer<uint> gOut : register(u0);
Texture2D<float4> gTex : register(t0);
SamplerState gSamp : register(s0);
"#;

    match profile {
        "cs_6_6" => format!(
            "{base_decls}
groupshared uint gShared;
[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {{
    uint idx = dtid.x;
    uint v = idx + {val}u;
    uint prev = 0u;
    if (gidx == 0u) {{ gShared = 0u; }}
    GroupMemoryBarrierWithGroupSync();
    {aop}(gShared, v, prev);
    uint w = {wave_expr};
    float2 uv = float2((idx & 7u) * 0.125, 0.25);
    float4 tex = {tex_expr};
    gOut[idx] = prev + w + (uint)(tex.x * 255.0);
}}"
        ),
        "ps_6_6" => format!(
            "{base_decls}
struct PSIn {{ float4 pos : SV_Position; float2 uv : TEXCOORD0; }};
float4 main(PSIn pin) : SV_Target {{
    uint idx = (uint)(pin.pos.x) & 7u;
    uint v = idx + {val}u;
    uint prev = 0u;
    {aop}(gOut[idx], v, prev);
    uint w = {wave_expr};
    float2 uv = pin.uv;
    float4 tex = {tex_expr};
    return tex + float4((float)(prev + w) * 0.001, 0.0, 0.0, 1.0);
}}"
        ),
        "ms_6_5" => format!(
            "{base_decls}
struct VOut {{ float4 pos : SV_Position; }};
[outputtopology(\"triangle\")]
[numthreads(4, 1, 1)]
void main(uint gtid : SV_GroupThreadID, out vertices VOut verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
    uint idx = gtid;
    uint v = idx + {val}u;
    uint prev = 0u;
    {aop}(gOut[idx], v, prev);
    uint w = {wave_expr};
    float2 uv = float2((idx & 3u) * 0.25, 0.5);
    float4 tex = {tex_expr};
    if (gtid < 3u) {{
        verts[gtid].pos = float4(tex.x + (float)(prev + w) * 0.001, 0.0, 0.0, 1.0);
    }}
    if (gtid == 0u) {{
        tris[0] = uint3(0, 1, 2);
    }}
}}"
        ),
        "as_6_5" => format!(
            "{base_decls}
struct Payload {{ uint val; }};
groupshared Payload gPayload;
[numthreads(4, 1, 1)]
void main(uint gtid : SV_GroupThreadID) {{
    uint idx = gtid;
    uint v = idx + {val}u;
    uint prev = 0u;
    {aop}(gOut[idx], v, prev);
    uint w = {wave_expr};
    float2 uv = float2((idx & 3u) * 0.25, 0.5);
    float4 tex = {tex_expr};
    gPayload.val = prev + w + (uint)(tex.x * 16.0);
    DispatchMesh(1, 1, 1, gPayload);
}}"
        ),
        "lib_6_5" => format!(
            "{base_decls}
uint helper(uint idx) {{
    uint v = idx + {val}u;
    uint prev = 0u;
    {aop}(gOut[idx], v, prev);
    uint w = {wave_expr};
    float2 uv = float2((idx & 7u) * 0.125, 0.25);
    float4 tex = {tex_expr};
    return prev + w + (uint)(tex.x * 32.0);
}}
[shader(\"raygeneration\")]
void main() {{
    uint idx = DispatchRaysIndex().x & 7u;
    gOut[idx] = helper(idx);
}}"
        ),
        _ => unreachable!(),
    }
}

#[test]
fn entry563_fuzz_2640_cases_atomics_group_image_operands() {
    let profiles = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let mut total = 0usize;
    for (p_idx, &profile) in profiles.iter().enumerate() {
        for case_idx in 0..528usize {
            let seed = 0x5630_0000_0000_u64
                .wrapping_add((p_idx as u64) * 10_000)
                .wrapping_add(case_idx as u64);
            let hlsl = gen_fuzz_hlsl(profile, seed);
            let label = format!("entry563_{profile}_{case_idx}");
            compile_and_check(&hlsl, "main", profile, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
