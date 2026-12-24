//! DXIL resource binding plan, slot resolution, and SM6.6 bindless descriptor-heap usage analysis.

use super::*;

/// Extracts reflection bindings and compute workgroup size from a `DXIL` chunk payload.
pub fn extract_dxil_spirv_bindings_and_wg(
    container: &DxbcContainer,
) -> Result<(ShaderStage, [u32; 3], Vec<DxbcSpirvBinding>), AlError> {
    let bitcode = extract_dxil_bitcode_slice(container)?;
    let hint = container.dxil_info.as_ref().and_then(|i| {
        i.program_stage
            .to_shader_stage()
            .ok()
            .map(|st| (st, i.sm_major, i.sm_minor))
    });
    let module = parse_dxil_module(
        bitcode,
        hint,
        &container.input_signature,
        &container.output_signature,
    )?;
    let bindings = collect_dxil_bindings(&module)?;
    Ok((module.stage, module.workgroup_size, bindings))
}

/// Extracts the SM 6.6+ `[WaveSize(N)]` attribute (DXIL `!dx.entryPoints` tag 11), if declared.
pub fn extract_dxil_wave_size(container: &DxbcContainer) -> Result<Option<u32>, AlError> {
    let bitcode = extract_dxil_bitcode_slice(container)?;
    let hint = container.dxil_info.as_ref().and_then(|i| {
        i.program_stage
            .to_shader_stage()
            .ok()
            .map(|st| (st, i.sm_major, i.sm_minor))
    });
    let module = parse_dxil_module(
        bitcode,
        hint,
        &container.input_signature,
        &container.output_signature,
    )?;
    Ok(module.declared_wave_size())
}

pub(super) fn resolve_const_u32_in_values(val_id: usize, func_values: &[LlvmValue]) -> Option<u32> {
    let v = func_values.get(val_id)?;
    match &v.kind {
        LlvmValueKind::Constant {
            val: LlvmConstant::Int(n),
            ..
        } => Some(*n as u32),
        LlvmValueKind::Constant {
            val: LlvmConstant::Null,
            ..
        } => Some(0),
        _ => None,
    }
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#bufferupdatecounter
pub(super) fn decode_counter_update(
    args: &[usize],
    values: &[LlvmValue],
) -> Result<(usize, u32), AlError> {
    let &[_, handle, increment] = args else {
        return Err(AlError::parse(
            "shader::dxil",
            "invalid bufferUpdateCounter operands",
        ));
    };
    let delta = match resolve_const_u32_in_values(increment, values) {
        Some(1) => 1,
        Some(255 | u32::MAX) => u32::MAX, // i8 -1, with or without sign extension
        _ => {
            return Err(AlError::parse(
                "shader::dxil",
                "expected counter increment +1 or -1",
            ))
        }
    };
    Ok((handle, delta))
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#createhandlefrombinding
// Reflection and lowering must agree on both the absolute index and the NonUniform flag.
pub(super) fn decode_register_handle(
    opcode: u32,
    args: &[usize],
    values: &[LlvmValue],
    resources: &[DxilResDesc],
) -> Result<DxilLoweredVal, AlError> {
    decode_register_handle_and_resource(opcode, args, values, resources).map(|(handle, _)| handle)
}

pub(super) fn decode_register_handle_and_resource<'a>(
    opcode: u32,
    args: &[usize],
    values: &[LlvmValue],
    resources: &'a [DxilResDesc],
) -> Result<(DxilLoweredVal, Option<&'a DxilResDesc>), AlError> {
    let constant = |id| resolve_const_u32_in_values(id, values);
    let class_of = |raw| match raw {
        0 => Ok(DxilResClass::Srv),
        1 => Ok(DxilResClass::Uav),
        2 => Ok(DxilResClass::Cbv),
        3 => Ok(DxilResClass::Sampler),
        _ => Err(AlError::parse(
            "shader::dxil",
            format!("invalid resource class {raw}"),
        )),
    };
    let (class, resource, index_val_id, flag, space, base) = match (opcode, args) {
        (DXOP_CREATE_HANDLE_FROM_BINDING, &[_, binding, index, flag]) => {
            let (lower, upper, space, cls) = decode_dxil_res_bind(binding, values)?;
            let class = class_of(cls)?;
            // ResBind uses an inclusive upper bound. An unbounded declaration has
            // UINT_MAX for both the size in metadata and the upper bound in ResBind.
            let resource = resources.iter().find(|r| {
                r.class == class
                    && r.reg == lower
                    && r.space == space
                    && if r.range_size == u32::MAX {
                        upper == u32::MAX
                    } else {
                        r.range_size.checked_sub(1) == upper.checked_sub(lower)
                    }
            });
            // With no metadata we can infer a single register, but not the descriptor
            // array type. Treating the range as a scalar would silently lose its index.
            if resource.is_none() && (lower != upper || !resources.is_empty()) {
                let message = format!(
                    "ResBind {class:?} space {space} [{lower}, {upper}] does not match dx.resources"
                );
                return Err(AlError::parse("shader::dxil", message));
            }
            (class, resource, index, flag, space, lower)
        }
        // Older synthetic createHandleFromBinding fixtures use the five-argument createHandle layout.
        (DXOP_CREATE_HANDLE | DXOP_CREATE_HANDLE_FROM_BINDING, &[_, cls, range, index, flag]) => {
            let class = class_of(constant(cls).ok_or_else(|| {
                AlError::parse("shader::dxil", "expected constant resource class")
            })?)?;
            let range_id = constant(range)
                .ok_or_else(|| AlError::parse("shader::dxil", "expected constant range ID"))?;
            let resource = resources
                .iter()
                .find(|r| r.class == class && r.range_id == range_id);
            let space = resource.map_or(0, |r| r.space);
            let base = resource.map_or(0, |r| r.reg);
            (class, resource, index, flag, space, base)
        }
        _ => {
            return Err(AlError::parse(
                "shader::dxil",
                "invalid register handle operands",
            ))
        }
    };
    let non_uniform = match constant(flag) {
        Some(0) => false,
        Some(1 | u32::MAX) => true, // LLVM i1 true can be sign-extended.
        _ => {
            return Err(AlError::parse(
                "shader::dxil",
                "expected constant i1 NonUniform flag",
            ))
        }
    };
    let mut reg = constant(index_val_id).unwrap_or(base);
    if let Some(r) = resource {
        if class == DxilResClass::Srv && !matches!(r.shape, 10..=12 | 16) && r.range_size > 1 {
            return Ok((
                DxilLoweredVal::TextureArrayHandle {
                    space,
                    base_reg: r.reg,
                    index_val_id,
                    non_uniform,
                    is_uav: false,
                },
                resource,
            ));
        }
        if r.range_size > 1 && (constant(index_val_id).is_none() || non_uniform) {
            if class == DxilResClass::Uav && matches!(r.shape, 1..=9) {
                return Ok((
                    DxilLoweredVal::TextureArrayHandle {
                        space,
                        base_reg: r.reg,
                        index_val_id,
                        non_uniform,
                        is_uav: true,
                    },
                    resource,
                ));
            }
            if class == DxilResClass::Cbv {
                return Ok((
                    DxilLoweredVal::CbvArrayHandle {
                        space,
                        base_reg: r.reg,
                        index_val_id,
                        non_uniform,
                    },
                    resource,
                ));
            }
            if matches!(class, DxilResClass::Srv | DxilResClass::Uav) && matches!(r.shape, 10..=12)
            {
                return Ok((
                    DxilLoweredVal::BufferArrayHandle {
                        class,
                        space,
                        base_reg: r.reg,
                        index_val_id,
                        non_uniform,
                    },
                    resource,
                ));
            }
            if class == DxilResClass::Sampler {
                return Ok((
                    DxilLoweredVal::SamplerArrayHandle {
                        space,
                        base_reg: r.reg,
                        index_val_id,
                        non_uniform,
                    },
                    resource,
                ));
            }
        }
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_descriptor_range
        // An unbounded buffer SRV includes the last register even when starting at t0.
        let unbounded_buffer_srv =
            class == DxilResClass::Srv && matches!(r.shape, 10..=12) && r.range_size == u32::MAX;
        if reg < r.reg || (!unbounded_buffer_srv && reg - r.reg >= r.range_size.max(1)) {
            reg = r.reg;
        }
    }
    Ok((DxilLoweredVal::Handle { class, space, reg }, resource))
}

#[derive(Default)]
pub(super) struct ResolvedDxilResourceSlots {
    pub(super) cb_slots: BTreeMap<(u32, u32), u32>,
    pub(super) cb_array_slots: BTreeMap<(u32, u32), u32>,
    pub(super) cb_array_non_uniform: BTreeSet<(u32, u32)>,
    pub(super) local_cbv_slots: BTreeMap<u32, (u32, u32)>,
    pub(super) tex_slots: BTreeMap<(u32, u32), (u32, u32)>, // (space, reg) -> (shape, elem_type)
    pub(super) tex_array_slots: BTreeMap<(u32, u32), (u32, u32)>, // (space, reg) -> (shape, elem_type)
    pub(super) tex_array_non_uniform: BTreeSet<(u32, u32)>,
    pub(super) accel_slots: BTreeSet<(u32, u32)>,
    pub(super) samp_slots: BTreeSet<(u32, u32)>,
    pub(super) samp_array_slots: BTreeSet<(u32, u32)>,
    pub(super) samp_array_non_uniform: BTreeSet<(u32, u32)>,
    // A buffer inferred from a call without dx.resources has no declared shape.
    pub(super) srv_buf_slots: BTreeMap<(u32, u32), (u32, Option<u32>)>, // (space, reg) -> (stride_bytes, shape)
    pub(super) srv_buf_array_slots: BTreeMap<(u32, u32), (u32, Option<u32>)>,
    pub(super) srv_buf_array_non_uniform: BTreeSet<(u32, u32)>,
    pub(super) uav_buf_slots: BTreeMap<(u32, u32), (u32, Option<u32>)>, // (space, reg) -> (stride_bytes, shape)
    pub(super) uav_buf_array_slots: BTreeMap<(u32, u32), (u32, Option<u32>)>,
    pub(super) uav_buf_array_non_uniform: BTreeSet<(u32, u32)>,
    pub(super) uav_img_slots: BTreeMap<(u32, u32), (u32, u32)>, // (space, reg) -> (shape, elem_type)
    pub(super) uav_img_array_slots: BTreeMap<(u32, u32), (u32, u32)>,
    pub(super) uav_img_array_non_uniform: BTreeSet<(u32, u32)>,
    pub(super) uav_counter_slots: BTreeSet<(u32, u32)>,
}

/// Unifies `!dx.resources` metadata and instruction-level handle scans (`createHandle`,
/// `bufferLoad`/`rawBufferLoad`, `bufferStore`/`rawBufferStore`) so reflection bindings and
/// SPIR-V interface variables never diverge on standalone DXIL modules or `lib_6_3` exports.
pub(super) fn resolve_dxil_resource_slots_scoped(
    resources: &[DxilResDesc],
    func: Option<&ParsedFunction>,
    is_library_entry: bool,
    local_cbv_byte_offsets: &BTreeMap<u32, u32>,
) -> Result<ResolvedDxilResourceSlots, AlError> {
    let mut slots = ResolvedDxilResourceSlots::default();
    let mut tex_array_ranges: Vec<(u32, u32, u32)> = Vec::new();
    let used_res_indices: Option<BTreeSet<usize>> = if is_library_entry {
        let mut used = BTreeSet::new();
        if let Some(f) = func {
            for blk in &f.blocks {
                for inst in blk {
                    if let IrInstruction::Load { ptr, .. } = inst {
                        if let Some((idx, _)) = resources
                            .iter()
                            .enumerate()
                            .find(|(_, r)| r.global_val_id == Some(*ptr))
                        {
                            used.insert(idx);
                        }
                    }
                }
            }
        }
        Some(used)
    } else {
        None
    };

    for (idx, res) in resources.iter().enumerate() {
        if let Some(used) = used_res_indices.as_ref() {
            if !used.contains(&idx) {
                continue;
            }
        }
        let key = (res.space, res.reg);
        match res.class {
            DxilResClass::Cbv => {
                let vec4s = res
                    .stride_bytes
                    .div_ceil(16)
                    .max(if is_library_entry { 1 } else { 4 });
                if res.space == 0 {
                    if let Some(&byte_off) = local_cbv_byte_offsets.get(&res.reg) {
                        slots.local_cbv_slots.insert(res.reg, (byte_off, vec4s));
                        continue;
                    }
                }
                slots.cb_slots.insert(key, vec4s);
            }
            DxilResClass::Srv => {
                if res.shape == 16 {
                    slots.accel_slots.insert(key);
                } else if matches!(res.shape, 10..=12) {
                    slots
                        .srv_buf_slots
                        .insert(key, (res.stride_bytes, Some(res.shape)));
                } else if res.range_size > 1 {
                    slots
                        .tex_array_slots
                        .insert(key, (res.shape, res.elem_type));
                    tex_array_ranges.push((res.space, res.reg, res.range_size));
                } else {
                    slots.tex_slots.insert(key, (res.shape, res.elem_type));
                }
            }
            DxilResClass::Sampler => {
                slots.samp_slots.insert(key);
            }
            DxilResClass::Uav => {
                if matches!(res.shape, 1..=9) {
                    slots.uav_img_slots.insert(key, (res.shape, res.elem_type));
                } else {
                    slots
                        .uav_buf_slots
                        .insert(key, (res.stride_bytes, Some(res.shape)));
                }
            }
        }
    }

    let in_tex_array = |sp: u32, r: u32| {
        tex_array_ranges
            .iter()
            .any(|&(s, base, sz)| s == sp && r >= base && (sz == u32::MAX || r - base < sz))
    };

    if let Some(func) = func {
        // Index definitions once, independent of block order, instead of rescanning for each use.
        let mut handles = BTreeMap::new();
        let mut annotations = BTreeMap::new();
        let mut image_members = BTreeSet::new();
        for inst in func.blocks.iter().flatten() {
            let IrInstruction::Call {
                res_id: Some(id),
                callee_name,
                args,
                ..
            } = inst
            else {
                continue;
            };
            if !callee_name.starts_with("dx.op.createHandle")
                && !callee_name.starts_with("dx.op.annotateHandle")
            {
                continue;
            }
            let opcode = args
                .first()
                .and_then(|&id| resolve_const_u32_in_values(id, &func.values))
                .unwrap_or_else(|| infer_dxop_from_name(callee_name));
            // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#operations-via-external-functions
            // An annotation adds properties without changing the source binding.
            if opcode == DXOP_ANNOTATE_HANDLE {
                if let &[_, source, _] = args.as_slice() {
                    annotations.insert(*id, source);
                }
                continue;
            }
            if !matches!(opcode, DXOP_CREATE_HANDLE | DXOP_CREATE_HANDLE_FROM_BINDING) {
                continue;
            }
            let (handle, resource) =
                decode_register_handle_and_resource(opcode, args, &func.values, resources)?;
            match handle {
                DxilLoweredVal::TextureArrayHandle {
                    space,
                    base_reg,
                    non_uniform,
                    is_uav,
                    ..
                } => {
                    let key = (space, base_reg);
                    if is_uav {
                        let meta = resource
                            .map(|r| (r.shape, r.elem_type))
                            .or_else(|| slots.uav_img_slots.get(&key).copied())
                            .unwrap_or((2, 9));
                        slots.uav_img_slots.remove(&key);
                        slots.uav_img_array_slots.insert(key, meta);
                        if non_uniform {
                            slots.uav_img_array_non_uniform.insert(key);
                        }
                    } else if non_uniform {
                        slots.tex_array_non_uniform.insert(key);
                    }
                }
                DxilLoweredVal::CbvArrayHandle {
                    space,
                    base_reg,
                    non_uniform,
                    ..
                } => {
                    let key = (space, base_reg);
                    let vec4s = slots.cb_slots.remove(&key).unwrap_or_else(|| {
                        resource
                            .map(|r| r.stride_bytes.div_ceil(16).max(4))
                            .unwrap_or(4)
                    });
                    slots.cb_array_slots.insert(key, vec4s);
                    if non_uniform {
                        slots.cb_array_non_uniform.insert(key);
                    }
                }
                DxilLoweredVal::SamplerArrayHandle {
                    space,
                    base_reg,
                    non_uniform,
                    ..
                } => {
                    let key = (space, base_reg);
                    slots.samp_slots.remove(&key);
                    slots.samp_array_slots.insert(key);
                    if non_uniform {
                        slots.samp_array_non_uniform.insert(key);
                    }
                }
                DxilLoweredVal::BufferArrayHandle {
                    class,
                    space,
                    base_reg,
                    non_uniform,
                    ..
                } => {
                    let key = (space, base_reg);
                    if class == DxilResClass::Uav {
                        let layout = resource
                            .map(|r| (r.stride_bytes, Some(r.shape)))
                            .or_else(|| slots.uav_buf_slots.get(&key).copied())
                            .unwrap_or((4, Some(11)));
                        slots.uav_buf_slots.remove(&key);
                        slots.uav_buf_array_slots.insert(key, layout);
                        if non_uniform {
                            slots.uav_buf_array_non_uniform.insert(key);
                        }
                    } else {
                        let layout = resource
                            .map(|r| (r.stride_bytes, Some(r.shape)))
                            .or_else(|| slots.srv_buf_slots.get(&key).copied())
                            .unwrap_or((4, Some(11)));
                        slots.srv_buf_slots.remove(&key);
                        slots.srv_buf_array_slots.insert(key, layout);
                        if non_uniform {
                            slots.srv_buf_array_non_uniform.insert(key);
                        }
                    }
                }
                DxilLoweredVal::Handle { class, space, reg } => {
                    let key = (space, reg);
                    handles.insert(*id, (class, space, reg));
                    // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#shader-resources
                    // Shape and stride describe the entire range. Materialize only
                    // referenced registers, even for an unbounded declaration.
                    if let Some(res) = resource.filter(|r| r.class == DxilResClass::Srv) {
                        if res.shape == 16 {
                            slots.accel_slots.insert(key);
                        } else if matches!(res.shape, 10..=12) {
                            slots
                                .srv_buf_slots
                                .insert(key, (res.stride_bytes, Some(res.shape)));
                        }
                    }
                    match class {
                        DxilResClass::Srv
                            if !slots.srv_buf_slots.contains_key(&key)
                                && !slots.accel_slots.contains(&key)
                                && !in_tex_array(space, reg) =>
                        {
                            slots.tex_slots.entry(key).or_insert((2, 9));
                        }
                        DxilResClass::Uav if !slots.uav_img_slots.contains_key(&key) => {
                            // Only the base image slot is materialized. Keep its declared
                            // kind for counter validation on other members of the range.
                            if resource.is_some_and(|r| matches!(r.shape, 1..=9)) {
                                image_members.insert(key);
                            }
                            // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#rawbufferstore
                            // An append index counts elements of the declared buffer, even
                            // when this handle selects a non-base register in the range.
                            let layout = resource
                                .filter(|r| matches!(r.shape, 10..=12))
                                .map_or((4, None), |r| (r.stride_bytes, Some(r.shape)));
                            slots.uav_buf_slots.entry(key).or_insert(layout);
                        }
                        DxilResClass::Cbv
                            if space != 0 || !local_cbv_byte_offsets.contains_key(&reg) =>
                        {
                            slots.cb_slots.entry(key).or_insert(4);
                        }
                        DxilResClass::Sampler => {
                            slots.samp_slots.insert(key);
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        for inst in func.blocks.iter().flatten() {
            let IrInstruction::Call {
                callee_name, args, ..
            } = inst
            else {
                continue;
            };
            if callee_name.starts_with("dx.op.bufferUpdateCounter") {
                let (operand, _) = decode_counter_update(args, &func.values)?;
                let mut source = operand;
                // Consume each edge once, so cycles end at an unresolved handle.
                // Cache resolved aliases for other updates sharing the same chain.
                let mut aliases = Vec::new();
                while let Some(parent) = annotations.remove(&source) {
                    aliases.push(source);
                    source = parent;
                }
                let Some(&(class, space, reg)) = handles.get(&source) else {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("bufferUpdateCounter: unresolved handle %{operand}"),
                    ));
                };
                if class != DxilResClass::Uav {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("bufferUpdateCounter: expected UAV, got {class:?} space {space} register {reg}"),
                    ));
                }
                if image_members.contains(&(space, reg))
                    || !slots.uav_buf_slots.contains_key(&(space, reg))
                {
                    return Err(AlError::parse(
                        "shader::dxil",
                        format!("expected buffer UAV for bufferUpdateCounter at space {space} register u{reg}"),
                    ));
                }
                for alias in aliases {
                    handles.insert(alias, (DxilResClass::Uav, space, reg));
                }
                slots.uav_counter_slots.insert((space, reg));
            } else if callee_name.starts_with("dx.op.bufferLoad")
                || callee_name.starts_with("dx.op.rawBufferLoad")
            {
                if let Some(&(DxilResClass::Srv, space, reg)) =
                    args.get(1).and_then(|id| handles.get(id))
                {
                    let key = (space, reg);
                    slots.tex_slots.remove(&key);
                    slots.srv_buf_slots.entry(key).or_insert((4, None));
                }
            }
        }
    }

    Ok(slots)
}

#[derive(Default)]
pub(super) struct DxilBindingPlan {
    pub(super) cb: BTreeMap<(u32, u32), u32>,
    pub(super) cb_array: BTreeMap<(u32, u32), u32>,
    pub(super) accel: BTreeMap<(u32, u32), u32>,
    pub(super) tex: BTreeMap<(u32, u32), u32>,
    pub(super) tex_array: BTreeMap<(u32, u32), u32>,
    pub(super) srv_buf: BTreeMap<(u32, u32), u32>,
    pub(super) srv_buf_array: BTreeMap<(u32, u32), u32>,
    pub(super) samp: BTreeMap<(u32, u32), u32>,
    pub(super) samp_array: BTreeMap<(u32, u32), u32>,
    pub(super) uav_buf: BTreeMap<(u32, u32), u32>,
    pub(super) uav_buf_array: BTreeMap<(u32, u32), u32>,
    pub(super) uav_img: BTreeMap<(u32, u32), u32>,
    pub(super) uav_img_array: BTreeMap<(u32, u32), u32>,
    pub(super) uav_counter: BTreeMap<(u32, u32), u32>,
    pub(super) bindings: Vec<DxbcSpirvBinding>,
}

pub(super) fn build_dxil_binding_plan(
    slots: &ResolvedDxilResourceSlots,
    bindless: &BindlessUsageInfo,
) -> DxilBindingPlan {
    let mut plan = DxilBindingPlan::default();
    let mut ext_seq = 0u32;
    let mut assign = |space: u32, reg: u32, limit: u32, std_fn: fn(u32) -> u32| -> u32 {
        if space == 0 && reg < limit {
            std_fn(reg)
        } else {
            ext_seq += 1;
            ext_seq * 1000
        }
    };

    for (&(space, reg), &vec4s) in &slots.cb_slots {
        let spv_b = assign(space, reg, 16, spirv_binding_for_cbv);
        plan.cb.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::ConstantBuffer,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: vec4s,
        });
    }
    for (&(space, reg), &vec4s) in &slots.cb_array_slots {
        let spv_b = assign(space, reg, 16, spirv_binding_for_cbv);
        plan.cb_array.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::ConstantBuffer,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: vec4s,
        });
    }
    for &(space, reg) in &slots.accel_slots {
        let spv_b = assign(space, reg, 32, spirv_binding_for_srv);
        plan.accel.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::AccelerationStructure,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for &(space, reg) in slots.tex_slots.keys() {
        let spv_b = assign(space, reg, 32, spirv_binding_for_srv);
        plan.tex.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::TextureSrv,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for &(space, reg) in slots.tex_array_slots.keys() {
        let spv_b = assign(space, reg, 32, spirv_binding_for_srv);
        plan.tex_array.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::TextureSrvArray,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for (&(space, reg), &(stride, _)) in &slots.srv_buf_slots {
        let spv_b = assign(space, reg, 32, spirv_binding_for_srv);
        plan.srv_buf.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StructuredSrv,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: stride.max(4),
        });
    }
    for (&(space, reg), &(stride, _)) in &slots.srv_buf_array_slots {
        let spv_b = assign(space, reg, 32, spirv_binding_for_srv);
        plan.srv_buf_array.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StructuredSrv,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: stride.max(4),
        });
    }
    for &(space, reg) in &slots.samp_slots {
        let spv_b = assign(space, reg, 16, spirv_binding_for_sampler);
        plan.samp.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::Sampler,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for &(space, reg) in &slots.samp_array_slots {
        let spv_b = assign(space, reg, 16, spirv_binding_for_sampler);
        plan.samp_array.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::Sampler,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for (&(space, reg), &(stride, _)) in &slots.uav_buf_slots {
        let spv_b = assign(space, reg, 16, spirv_binding_for_uav);
        plan.uav_buf.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StructuredUav,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: stride.max(4),
        });
    }
    for (&(space, reg), &(stride, _)) in &slots.uav_buf_array_slots {
        let spv_b = assign(space, reg, 16, spirv_binding_for_uav);
        plan.uav_buf_array.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StructuredUav,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: stride.max(4),
        });
    }
    for &(space, reg) in slots.uav_img_slots.keys() {
        let spv_b = assign(space, reg, 16, spirv_binding_for_uav);
        plan.uav_img.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StorageImage,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for &(space, reg) in slots.uav_img_array_slots.keys() {
        let spv_b = assign(space, reg, 16, spirv_binding_for_uav);
        plan.uav_img_array.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StorageImage,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 0,
        });
    }
    for &(space, reg) in &slots.uav_counter_slots {
        let spv_b = assign(space, reg, 16, spirv_binding_for_uav_counter);
        plan.uav_counter.insert((space, reg), spv_b);
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::UavCounter,
            register: reg,
            space,
            spirv_binding: spv_b,
            vec4_count_or_stride: 4,
        });
    }
    if bindless.uses_tex {
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::BindlessTextureArray,
            register: 0,
            space: 0,
            spirv_binding: SPIRV_BINDING_BINDLESS_TEX_ARRAY,
            vec4_count_or_stride: 0,
        });
    }
    if bindless.uses_buf {
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::BindlessStorageBufferArray,
            register: 0,
            space: 0,
            spirv_binding: SPIRV_BINDING_BINDLESS_BUF_ARRAY,
            vec4_count_or_stride: 4,
        });
    }
    if bindless.uses_sampler {
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::BindlessSamplerArray,
            register: 0,
            space: 0,
            spirv_binding: SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY,
            vec4_count_or_stride: 0,
        });
    }
    if bindless.uses_storage_img {
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::StorageImage,
            register: 0,
            space: 0,
            spirv_binding: SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY,
            vec4_count_or_stride: 0,
        });
    }
    if bindless.uses_accel {
        plan.bindings.push(DxbcSpirvBinding {
            kind: DxbcBindingKind::AccelerationStructure,
            register: 0,
            space: 0,
            spirv_binding: SPIRV_BINDING_BINDLESS_ACCEL_ARRAY,
            vec4_count_or_stride: 0,
        });
    }
    plan.bindings.sort_by_key(|b| b.spirv_binding);
    plan.bindings.dedup_by_key(|b| b.spirv_binding);
    plan
}

pub(super) fn collect_dxil_bindings(
    module: &ParsedDxilModule,
) -> Result<Vec<DxbcSpirvBinding>, AlError> {
    collect_dxil_bindings_scoped(module, false, &BTreeMap::new())
}

pub(super) fn collect_dxil_bindings_scoped(
    module: &ParsedDxilModule,
    is_library_entry: bool,
    local_cbv_byte_offsets: &BTreeMap<u32, u32>,
) -> Result<Vec<DxbcSpirvBinding>, AlError> {
    let slots = resolve_dxil_resource_slots_scoped(
        &module.resources,
        module.entry_function.as_ref(),
        is_library_entry,
        local_cbv_byte_offsets,
    )?;
    let bindless = detect_module_bindless_usage(module);
    Ok(build_dxil_binding_plan(&slots, &bindless).bindings)
}

// DXIL ResourceProperties.RawDword0 IsUAV flag (bit 12).
pub(super) const DXIL_RP_FLAG_IS_UAV: u32 = 1 << 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BindlessHeapResKind {
    Unknown,
    Texture,
    StorageImage,
    Buffer,
    CBuffer,
    Sampler,
    AccelerationStructure,
}

impl BindlessHeapResKind {
    pub(super) fn from_resource_properties_word0(w0: u32) -> Self {
        let is_uav = (w0 & DXIL_RP_FLAG_IS_UAV) != 0;
        match w0 & 0xFF {
            1..=9 if is_uav => Self::StorageImage,
            1..=9 => Self::Texture,
            10..=12 | 15 => Self::Buffer,
            13 => Self::CBuffer,
            14 => Self::Sampler,
            16 => Self::AccelerationStructure,
            _ => Self::Unknown,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct BindlessUsageInfo {
    pub(super) uses_tex: bool,
    pub(super) uses_storage_img: bool,
    pub(super) uses_buf: bool,
    pub(super) uses_cbuf: bool,
    pub(super) uses_sampler: bool,
    pub(super) uses_accel: bool,
    pub(super) non_uniform_tex_or_smp: bool,
    pub(super) non_uniform_storage_img: bool,
    pub(super) non_uniform_buf: bool,
    pub(super) non_uniform_cbuf: bool,
    pub(super) non_uniform_accel: bool,
    /// Bitmask of DXIL texture resource kinds (`1..=9`) used for sampled bindless images.
    pub(super) tex_shapes: u16,
    /// Bitmask of DXIL texture resource kinds (`1..=9`) used for UAV bindless storage images.
    pub(super) storage_img_shapes: u16,
}

impl BindlessUsageInfo {
    pub(super) fn uses_any(self) -> bool {
        self.uses_tex
            || self.uses_storage_img
            || self.uses_buf
            || self.uses_cbuf
            || self.uses_sampler
            || self.uses_accel
    }
}

pub(super) fn resolve_func_const_u32(val_id: usize, values: &[LlvmValue]) -> Option<u32> {
    match &values.get(val_id)?.kind {
        LlvmValueKind::Constant {
            val: LlvmConstant::Int(n),
            ..
        } => Some(*n as u32),
        LlvmValueKind::Constant {
            val: LlvmConstant::Null,
            ..
        } => Some(0),
        _ => None,
    }
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#resource-properties
pub(super) fn decode_dxil_resource_properties(
    val_id: usize,
    values: &[LlvmValue],
) -> Option<(u32, u32)> {
    match &values.get(val_id)?.kind {
        LlvmValueKind::Constant {
            val: LlvmConstant::Aggregate(elems),
            ..
        } => {
            let w0 = elems
                .first()
                .and_then(|&id| resolve_func_const_u32(id, values))?;
            let w1 = elems
                .get(1)
                .and_then(|&id| resolve_func_const_u32(id, values))
                .unwrap_or(0);
            Some((w0, w1))
        }
        LlvmValueKind::Constant {
            val: LlvmConstant::Int(w0),
            ..
        } => Some((*w0 as u32, 0)),
        _ => None,
    }
}

pub(super) fn decode_dxil_resource_properties_word0(
    val_id: usize,
    values: &[LlvmValue],
) -> Option<u32> {
    decode_dxil_resource_properties(val_id, values).map(|(w0, _)| w0)
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#createhandlefrombinding
// `%dx.types.ResBind = type { i32 lowerBound, i32 upperBound, i32 spaceID, i8 resClass }`
pub(super) fn decode_dxil_res_bind(
    val_id: usize,
    values: &[LlvmValue],
) -> Result<(u32, u32, u32, u32), AlError> {
    let field = |id, name| {
        resolve_func_const_u32(id, values).ok_or_else(|| {
            AlError::parse("shader::dxil", format!("expected constant ResBind {name}"))
        })
    };
    match values.get(val_id).map(|v| &v.kind) {
        // A zero-initialized ResBind represents the single SRV t0 in space 0.
        Some(LlvmValueKind::Constant {
            val: LlvmConstant::Null,
            ..
        }) => Ok((0, 0, 0, 0)),
        Some(LlvmValueKind::Constant {
            val: LlvmConstant::Aggregate(elems),
            ..
        }) => {
            let &[lo, hi, space, class] = elems.as_slice() else {
                return Err(AlError::parse(
                    "shader::dxil",
                    "ResBind expects four fields",
                ));
            };
            let lower = field(lo, "lower bound")?;
            let upper = field(hi, "upper bound")?;
            if lower > upper {
                return Err(AlError::parse("shader::dxil", "reversed ResBind bounds"));
            }
            Ok((lower, upper, field(space, "space")?, field(class, "class")?))
        }
        _ => Err(AlError::parse("shader::dxil", "expected constant ResBind")),
    }
}

/// Scans DXIL entry function calls for SM 6.6 `createHandleFromHeap` and `annotateHandle`
/// instructions, tracking heap kind, `ResourceProperties`, and `NonUniformResourceIndex`.
pub(super) fn detect_module_bindless_usage(module: &ParsedDxilModule) -> BindlessUsageInfo {
    detect_bindless_usage_in_func(module.entry_function.as_ref())
}

pub(super) fn detect_bindless_usage_in_func(entry: Option<&ParsedFunction>) -> BindlessUsageInfo {
    let Some(entry) = entry else {
        return BindlessUsageInfo::default();
    };
    // res_id -> (is_sampler_heap, non_uniform, annotated_kind, raw_kind)
    let mut heap_handles: BTreeMap<usize, (bool, bool, BindlessHeapResKind, u32)> = BTreeMap::new();
    let mut annotated_sources: BTreeSet<usize> = BTreeSet::new();
    let mut info = BindlessUsageInfo::default();

    // Fixed-point scan handles out-of-order annotateHandle chains and Phi/Select handle merges.
    for _ in 0..8 {
        let mut changed = false;
        for blk in &entry.blocks {
            for inst in blk {
                match inst {
                    IrInstruction::Call {
                        res_id: Some(rid),
                        callee_name,
                        args,
                        ..
                    } => {
                        let opcode = args
                            .first()
                            .and_then(|&a| resolve_func_const_u32(a, &entry.values))
                            .unwrap_or_else(|| infer_dxop_from_name(callee_name));
                        if opcode == DXOP_CREATE_HANDLE_FROM_HEAP {
                            let is_sampler = args
                                .get(2)
                                .and_then(|&a| resolve_func_const_u32(a, &entry.values))
                                .is_some_and(|v| v != 0);
                            let non_uniform = args
                                .get(3)
                                .and_then(|&a| resolve_func_const_u32(a, &entry.values))
                                .unwrap_or(1)
                                != 0;
                            let kind = if is_sampler {
                                BindlessHeapResKind::Sampler
                            } else {
                                BindlessHeapResKind::Unknown
                            };
                            let raw_kind = if is_sampler { 14 } else { 0 };
                            let entry_val = (is_sampler, non_uniform, kind, raw_kind);
                            if heap_handles.get(rid).copied() != Some(entry_val) {
                                heap_handles.insert(*rid, entry_val);
                                changed = true;
                            }
                        } else if opcode == DXOP_ANNOTATE_HANDLE {
                            if let Some(&src) = args.get(1) {
                                annotated_sources.insert(src);
                                if let Some(&(mut is_smp, nu, mut kind, mut raw_kind)) =
                                    heap_handles.get(&src)
                                {
                                    if let Some(w0) = args.get(2).and_then(|&p| {
                                        decode_dxil_resource_properties_word0(p, &entry.values)
                                    }) {
                                        let rk = w0 & 0xFF;
                                        if rk != 0 {
                                            raw_kind = rk;
                                        }
                                        let decoded =
                                            BindlessHeapResKind::from_resource_properties_word0(w0);
                                        if decoded != BindlessHeapResKind::Unknown {
                                            kind = decoded;
                                            if kind == BindlessHeapResKind::Sampler {
                                                is_smp = true;
                                            }
                                        }
                                    }
                                    let entry_val = (is_smp, nu, kind, raw_kind);
                                    if heap_handles.get(rid).copied() != Some(entry_val) {
                                        heap_handles.insert(*rid, entry_val);
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    IrInstruction::Select {
                        res_id,
                        t_val,
                        f_val,
                        ..
                    } => {
                        let mut merged: Option<(bool, bool, BindlessHeapResKind, u32)> = None;
                        for &cand in [t_val, f_val].iter() {
                            if let Some(&(is_smp, nu, kind, raw_kind)) = heap_handles.get(cand) {
                                merged = Some(match merged {
                                    None => (is_smp, nu, kind, raw_kind),
                                    Some((ps, pnu, pk, prk)) => (
                                        ps || is_smp,
                                        pnu || nu,
                                        if pk != BindlessHeapResKind::Unknown {
                                            pk
                                        } else {
                                            kind
                                        },
                                        if prk != 0 { prk } else { raw_kind },
                                    ),
                                });
                            }
                        }
                        if let Some(entry_val) = merged {
                            if heap_handles.get(res_id).copied() != Some(entry_val) {
                                heap_handles.insert(*res_id, entry_val);
                                changed = true;
                            }
                        }
                    }
                    IrInstruction::Phi {
                        res_id, incoming, ..
                    } => {
                        let mut merged: Option<(bool, bool, BindlessHeapResKind, u32)> = None;
                        for &(val_id, _) in incoming {
                            if let Some(&(is_smp, nu, kind, raw_kind)) = heap_handles.get(&val_id) {
                                merged = Some(match merged {
                                    None => (is_smp, nu, kind, raw_kind),
                                    Some((ps, pnu, pk, prk)) => (
                                        ps || is_smp,
                                        pnu || nu,
                                        if pk != BindlessHeapResKind::Unknown {
                                            pk
                                        } else {
                                            kind
                                        },
                                        if prk != 0 { prk } else { raw_kind },
                                    ),
                                });
                            }
                        }
                        if let Some(entry_val) = merged {
                            if heap_handles.get(res_id).copied() != Some(entry_val) {
                                heap_handles.insert(*res_id, entry_val);
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }
    if heap_handles.is_empty() {
        return BindlessUsageInfo::default();
    }

    for &(is_smp, nu, kind, raw_kind) in heap_handles.values() {
        match kind {
            BindlessHeapResKind::Texture => {
                info.uses_tex = true;
                let shape = if (1..=9).contains(&raw_kind) {
                    raw_kind
                } else {
                    2
                };
                info.tex_shapes |= 1u16 << shape;
                if nu {
                    info.non_uniform_tex_or_smp = true;
                }
            }
            BindlessHeapResKind::StorageImage => {
                info.uses_storage_img = true;
                let shape = if (1..=9).contains(&raw_kind) {
                    raw_kind
                } else {
                    2
                };
                info.storage_img_shapes |= 1u16 << shape;
                if nu {
                    info.non_uniform_storage_img = true;
                }
            }
            BindlessHeapResKind::Buffer => {
                info.uses_buf = true;
                if nu {
                    info.non_uniform_buf = true;
                }
            }
            BindlessHeapResKind::CBuffer => {
                info.uses_buf = true;
                info.uses_cbuf = true;
                if nu {
                    info.non_uniform_buf = true;
                    info.non_uniform_cbuf = true;
                }
            }
            BindlessHeapResKind::Sampler => {
                info.uses_sampler = true;
                if nu {
                    info.non_uniform_tex_or_smp = true;
                }
            }
            BindlessHeapResKind::AccelerationStructure => {
                info.uses_accel = true;
                if nu {
                    info.non_uniform_accel = true;
                }
            }
            BindlessHeapResKind::Unknown => {}
        }
        if is_smp {
            info.uses_sampler = true;
            if nu {
                info.non_uniform_tex_or_smp = true;
            }
        }
    }

    for blk in &entry.blocks {
        for inst in blk {
            if let IrInstruction::Call {
                callee_name, args, ..
            } = inst
            {
                let opcode = args
                    .first()
                    .and_then(|&a| resolve_func_const_u32(a, &entry.values))
                    .unwrap_or_else(|| infer_dxop_from_name(callee_name));
                match opcode {
                    DXOP_SAMPLE
                    | DXOP_SAMPLE_BIAS
                    | DXOP_SAMPLE_LEVEL
                    | DXOP_SAMPLE_GRAD
                    | DXOP_SAMPLE_CMP
                    | DXOP_SAMPLE_CMP_LZ
                    | DXOP_TEXTURE_GATHER
                    | DXOP_TEXTURE_GATHER_CMP
                    | DXOP_CALCULATE_LOD => {
                        if let Some(&tex_arg) = args.get(1) {
                            if let Some(&(false, nu, _, raw_kind)) = heap_handles.get(&tex_arg) {
                                info.uses_tex = true;
                                let shape = if (1..=9).contains(&raw_kind) {
                                    raw_kind
                                } else {
                                    2
                                };
                                info.tex_shapes |= 1u16 << shape;
                                if nu {
                                    info.non_uniform_tex_or_smp = true;
                                }
                            }
                        }
                        if let Some(&smp_arg) = args.get(2) {
                            if let Some(&(true, nu, _, _)) = heap_handles.get(&smp_arg) {
                                info.uses_sampler = true;
                                if nu {
                                    info.non_uniform_tex_or_smp = true;
                                }
                            }
                        }
                    }
                    DXOP_TEXTURE_LOAD | DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION => {
                        if let Some(&tex_arg) = args.get(1) {
                            if let Some(&(false, nu, kind, raw_kind)) = heap_handles.get(&tex_arg) {
                                let shape = if (1..=9).contains(&raw_kind) {
                                    raw_kind
                                } else {
                                    2
                                };
                                if kind == BindlessHeapResKind::StorageImage {
                                    info.uses_storage_img = true;
                                    info.storage_img_shapes |= 1u16 << shape;
                                    if nu {
                                        info.non_uniform_storage_img = true;
                                    }
                                } else {
                                    info.uses_tex = true;
                                    info.tex_shapes |= 1u16 << shape;
                                    if nu {
                                        info.non_uniform_tex_or_smp = true;
                                    }
                                }
                            }
                        }
                    }
                    DXOP_TEXTURE_STORE | DXOP_TEXTURE_STORE_SAMPLE => {
                        if let Some(&tex_arg) = args.get(1) {
                            if let Some(&(false, nu, _, raw_kind)) = heap_handles.get(&tex_arg) {
                                info.uses_storage_img = true;
                                let shape = if (1..=9).contains(&raw_kind) {
                                    raw_kind
                                } else {
                                    2
                                };
                                info.storage_img_shapes |= 1u16 << shape;
                                if nu {
                                    info.non_uniform_storage_img = true;
                                }
                            }
                        }
                    }
                    DXOP_GET_DIMENSIONS => {
                        if let Some(&res_arg) = args.get(1) {
                            if let Some(&(false, nu, kind, raw_kind)) = heap_handles.get(&res_arg) {
                                match kind {
                                    BindlessHeapResKind::Buffer | BindlessHeapResKind::CBuffer => {
                                        info.uses_buf = true;
                                        if nu {
                                            info.non_uniform_buf = true;
                                        }
                                        if kind == BindlessHeapResKind::CBuffer {
                                            info.uses_cbuf = true;
                                            if nu {
                                                info.non_uniform_cbuf = true;
                                            }
                                        }
                                    }
                                    BindlessHeapResKind::StorageImage => {
                                        info.uses_storage_img = true;
                                        let shape = if (1..=9).contains(&raw_kind) {
                                            raw_kind
                                        } else {
                                            2
                                        };
                                        info.storage_img_shapes |= 1u16 << shape;
                                        if nu {
                                            info.non_uniform_storage_img = true;
                                        }
                                    }
                                    BindlessHeapResKind::AccelerationStructure
                                    | BindlessHeapResKind::Sampler => {}
                                    BindlessHeapResKind::Texture | BindlessHeapResKind::Unknown => {
                                        info.uses_tex = true;
                                        let shape = if (1..=9).contains(&raw_kind) {
                                            raw_kind
                                        } else {
                                            2
                                        };
                                        info.tex_shapes |= 1u16 << shape;
                                        if nu {
                                            info.non_uniform_tex_or_smp = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    DXOP_BUFFER_LOAD
                    | DXOP_RAW_BUFFER_LOAD
                    | DXOP_BUFFER_STORE
                    | DXOP_RAW_BUFFER_STORE => {
                        if let Some(&buf_arg) = args.get(1) {
                            if let Some(&(false, nu, _, _)) = heap_handles.get(&buf_arg) {
                                info.uses_buf = true;
                                if nu {
                                    info.non_uniform_buf = true;
                                }
                            }
                        }
                    }
                    DXOP_ATOMIC_BINOP | DXOP_ATOMIC_CMP_XCHG => {
                        if let Some(&res_arg) = args.get(1) {
                            if let Some(&(false, nu, kind, raw_kind)) = heap_handles.get(&res_arg) {
                                if kind == BindlessHeapResKind::StorageImage {
                                    info.uses_storage_img = true;
                                    let shape = if (1..=9).contains(&raw_kind) {
                                        raw_kind
                                    } else {
                                        2
                                    };
                                    info.storage_img_shapes |= 1u16 << shape;
                                    if nu {
                                        info.non_uniform_storage_img = true;
                                    }
                                } else {
                                    info.uses_buf = true;
                                    if nu {
                                        info.non_uniform_buf = true;
                                    }
                                }
                            }
                        }
                    }
                    DXOP_CBUFFER_LOAD | DXOP_CBUFFER_LOAD_LEGACY => {
                        if let Some(&buf_arg) = args.get(1) {
                            if let Some(&(false, nu, _, _)) = heap_handles.get(&buf_arg) {
                                info.uses_buf = true;
                                info.uses_cbuf = true;
                                if nu {
                                    info.non_uniform_buf = true;
                                    info.non_uniform_cbuf = true;
                                }
                            }
                        }
                    }
                    DXOP_RAY_QUERY_TRACE_RAY_INLINE => {
                        if let Some(&as_arg) = args.get(2) {
                            if let Some(&(false, nu, _, _)) = heap_handles.get(&as_arg) {
                                info.uses_accel = true;
                                if nu {
                                    info.non_uniform_accel = true;
                                }
                            }
                        }
                    }
                    DXOP_TRACE_RAY => {
                        if let Some(&as_arg) = args.get(1) {
                            if let Some(&(false, nu, _, _)) = heap_handles.get(&as_arg) {
                                info.uses_accel = true;
                                if nu {
                                    info.non_uniform_accel = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let has_unannotated_non_as_resource = heap_handles.iter().any(|(id, &(s, _, k, _))| {
        !s && !annotated_sources.contains(id) && k != BindlessHeapResKind::AccelerationStructure
    });
    if has_unannotated_non_as_resource
        && !info.uses_tex
        && !info.uses_storage_img
        && !info.uses_buf
        && !info.uses_accel
    {
        info.uses_tex = true;
        info.tex_shapes |= 1u16 << 2;
        if heap_handles.iter().any(|(id, &(s, nu, k, _))| {
            !s && nu
                && !annotated_sources.contains(id)
                && k != BindlessHeapResKind::AccelerationStructure
        }) {
            info.non_uniform_tex_or_smp = true;
        }
    }
    info
}

pub(crate) fn extract_dxil_bitcode_slice(container: &DxbcContainer) -> Result<&[u8], AlError> {
    let chunk = container
        .chunks
        .iter()
        .find(|c| &c.fourcc == b"DXIL")
        .ok_or_else(|| AlError::parse("shader::dxil", "DXBC container missing DXIL chunk"))?;
    let info = container
        .dxil_info
        .as_ref()
        .ok_or_else(|| AlError::parse("shader::dxil", "DXIL header metadata missing"))?;
    let start = 8usize + info.bitcode_offset as usize;
    let end = start + info.bitcode_size as usize;
    chunk
        .payload
        .get(start..end)
        .ok_or_else(|| AlError::parse("shader::dxil", "DXIL bitcode span out of chunk bounds"))
}
