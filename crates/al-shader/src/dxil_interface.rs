//! DXIL -> SPIR-V interface variables, resource descriptors, and stage I/O setup.

use super::*;

impl<'a> DxilSpirvCtx<'a> {
    pub(super) fn setup_interface_and_resources(
        &mut self,
        func: &ParsedFunction,
    ) -> Result<DxilInterfaceSetup, AlError> {
        let mut iface_vars = Vec::new();
        let mut slots = resolve_dxil_resource_slots_scoped(
            &self.module.resources,
            Some(func),
            self.is_library_entry,
            &self.local_cbv_byte_offsets,
        )?;
        let bindless = detect_bindless_usage_in_func(Some(func));
        let plan = build_dxil_binding_plan(&slots, &bindless);
        let local_cbv_slots = std::mem::take(&mut slots.local_cbv_slots);
        let cb_slots = std::mem::take(&mut slots.cb_slots);
        let cb_array_slots = std::mem::take(&mut slots.cb_array_slots);
        let cb_array_non_uniform = std::mem::take(&mut slots.cb_array_non_uniform);
        let tex_slots = std::mem::take(&mut slots.tex_slots);
        let tex_array_slots = std::mem::take(&mut slots.tex_array_slots);
        let tex_array_non_uniform = std::mem::take(&mut slots.tex_array_non_uniform);
        let accel_slots = std::mem::take(&mut slots.accel_slots);
        let samp_slots = std::mem::take(&mut slots.samp_slots);
        let samp_array_slots = std::mem::take(&mut slots.samp_array_slots);
        let samp_array_non_uniform = std::mem::take(&mut slots.samp_array_non_uniform);
        let srv_buf_slots = std::mem::take(&mut slots.srv_buf_slots);
        let srv_buf_array_slots = std::mem::take(&mut slots.srv_buf_array_slots);
        let srv_buf_array_non_uniform = std::mem::take(&mut slots.srv_buf_array_non_uniform);
        let uav_buf_slots = std::mem::take(&mut slots.uav_buf_slots);
        let uav_buf_array_slots = std::mem::take(&mut slots.uav_buf_array_slots);
        let uav_buf_array_non_uniform = std::mem::take(&mut slots.uav_buf_array_non_uniform);
        let uav_img_slots = std::mem::take(&mut slots.uav_img_slots);
        let uav_img_array_slots = std::mem::take(&mut slots.uav_img_array_slots);
        let uav_img_array_non_uniform = std::mem::take(&mut slots.uav_img_array_non_uniform);
        let uav_counter_slots = std::mem::take(&mut slots.uav_counter_slots);
        let (rov_uavs, coherent_uavs) = self.module.uav_rov_and_coherent_slots();
        // DXIL kDxilShaderFlagsTag bit 18 (0x4_0000) is Raster Ordered UAVs (ROVs).
        // (Bit 4 / 0x10 is EnableRawAndStructuredBuffers, which must NOT trigger pixel interlock.)
        let uses_rov_interlock = self.module.stage == ShaderStage::Fragment
            && (!rov_uavs.is_empty() || (self.module.shader_flags & 0x4_0000) != 0);
        self.uses_rov_interlock = uses_rov_interlock;
        let mut scan_handles: BTreeMap<usize, (DxilResClass, u32, u32)> = BTreeMap::new();
        let mut atomic_uav_imgs: BTreeMap<(u32, u32), bool> = BTreeMap::new();

        let mut uses_tid = false;
        let mut uses_gid = false;
        let mut uses_gtid = false;
        let mut uses_flat_tid = false;
        let mut uses_view_id = false;
        let mut uses_wave_lane_idx = false;
        let mut uses_wave_lane_count = false;
        let mut uses_sample_mask = false;
        let mut uses_inner_coverage = false;
        let mut uses_sample_id = false;
        let mut uses_eval_ops = false;
        let mut uses_sample_rate_shading = false;
        let mut uses_out_sample_mask = false;
        let mut uses_out_stencil_ref = false;
        let mut uses_barycentrics = false;
        if self.module.stage == ShaderStage::Fragment {
            for inp in &self.module.inputs {
                let is_prim_id = inp.semantic_name.eq_ignore_ascii_case("SV_PRIMITIVEID");
                if !is_prim_id
                    && (inp.sys_val_kind == 10
                        || inp.sys_val_kind == 12
                        || inp.semantic_name.eq_ignore_ascii_case("SV_SAMPLEINDEX"))
                {
                    uses_sample_id = true;
                    uses_sample_rate_shading = true;
                }
                if inp.sys_val_kind == 66 || inp.semantic_name.eq_ignore_ascii_case("SV_COVERAGE") {
                    uses_sample_mask = true;
                }
                if inp.sys_val_kind == 70
                    || inp.semantic_name.eq_ignore_ascii_case("SV_INNERCOVERAGE")
                {
                    uses_inner_coverage = true;
                }
                if inp.sys_val_kind == 23
                    || inp.semantic_name.eq_ignore_ascii_case("SV_BARYCENTRICS")
                {
                    uses_barycentrics = true;
                }
                if matches!(inp.interp_mode, 6 | 7) {
                    uses_sample_rate_shading = true;
                }
            }
            for outp in &self.module.outputs {
                if outp.sys_val_kind == 66 || outp.semantic_name.eq_ignore_ascii_case("SV_COVERAGE")
                {
                    uses_out_sample_mask = true;
                }
                if outp.sys_val_kind == 69
                    || outp.semantic_name.eq_ignore_ascii_case("SV_STENCILREF")
                {
                    uses_out_stencil_ref = true;
                }
            }
        }
        let mut uses_launch_id = false;
        let mut uses_launch_size = false;
        let mut uses_world_origin = false;
        let mut uses_world_dir = false;
        let mut uses_object_origin = false;
        let mut uses_object_dir = false;
        let mut uses_object_to_world = false;
        let mut uses_world_to_object = false;
        let mut uses_ray_tmin = false;
        let mut uses_ray_tmax = false;
        let mut uses_prim_id = false;
        let mut uses_gs_instance_id = false;
        let mut uses_multi_stream_gs = self.module.stage == ShaderStage::Geometry
            && self
                .module
                .gs_state
                .is_some_and(|g| (g.active_stream_mask & !1) != 0);
        let mut uses_ray_flags = false;
        let mut uses_hit_kind = false;
        let mut uses_instance_id_custom = false;
        let mut uses_rt_instance_index = false;
        let mut uses_geometry_index = false;
        let mut uses_trace_ray = false;
        let mut uses_ray_query = false;
        let mut uses_tex_store = false;
        let mut uses_compute_derivs = false;
        let mut uses_is_helper_lane = false;
        let mut uses_quad_or_deriv = false;
        let mut sparse_status_calls: BTreeSet<usize> = BTreeSet::new();
        let mut payload_alloca_ids: BTreeSet<usize> = BTreeSet::new();
        let mut callable_data_alloca_ids: BTreeSet<usize> = BTreeSet::new();
        let mut hit_attr_pointee: Option<usize> = None;
        let mut task_payload_globals: BTreeSet<usize> = BTreeSet::new();
        let mut mesh_payload_pointee: Option<usize> = None;
        let mut gep_roots: BTreeMap<usize, usize> = BTreeMap::new();
        for blk in &func.blocks {
            for inst in blk {
                match inst {
                    IrInstruction::ExtractVal { agg, indices, .. } => {
                        if indices.first() == Some(&4) {
                            sparse_status_calls.insert(*agg);
                        }
                    }
                    IrInstruction::Gep { res_id, base, .. } => {
                        gep_roots.insert(*res_id, *base);
                    }
                    IrInstruction::Cast {
                        res_id,
                        op: 11 | 12,
                        val,
                        ..
                    } => {
                        gep_roots.insert(*res_id, *val);
                    }
                    _ => {}
                }
            }
        }
        // Fixed-point handle propagation so out-of-order or chained dx.op.annotateHandle
        // calls still resolve handles (e.g. for atomic_uav_imgs detection).
        for _ in 0..8 {
            let mut changed = false;
            for blk in &func.blocks {
                for inst in blk {
                    if let IrInstruction::Load { res_id, ptr, .. } = inst {
                        if let Some(res) = self
                            .module
                            .resources
                            .iter()
                            .find(|r| r.global_val_id == Some(*ptr))
                        {
                            let val = (res.class, res.space, res.reg);
                            if scan_handles.insert(*res_id, val) != Some(val) {
                                changed = true;
                            }
                        }
                        continue;
                    }
                    if let IrInstruction::Call {
                        res_id: Some(rid),
                        callee_name,
                        args,
                        ..
                    } = inst
                    {
                        let op_scan = args
                            .first()
                            .and_then(|&id| self.resolve_const_u32(id, &func.values))
                            .unwrap_or_else(|| infer_dxop_from_name(callee_name));
                        if matches!(
                            op_scan,
                            DXOP_CREATE_HANDLE | DXOP_CREATE_HANDLE_FROM_BINDING
                        ) {
                            if let Ok(DxilLoweredVal::Handle { class, space, reg }) =
                                decode_register_handle(
                                    op_scan,
                                    args,
                                    &func.values,
                                    &self.module.resources,
                                )
                            {
                                let val = (class, space, reg);
                                if scan_handles.insert(*rid, val) != Some(val) {
                                    changed = true;
                                }
                            }
                        } else if op_scan == DXOP_ANNOTATE_HANDLE {
                            if let Some(&src) = args.get(1) {
                                if let Some(&h) = scan_handles.get(&src) {
                                    if scan_handles.insert(*rid, h) != Some(h) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    } else if let IrInstruction::Select {
                        res_id,
                        t_val,
                        f_val,
                        ..
                    } = inst
                    {
                        if let Some(&h) =
                            scan_handles.get(t_val).or_else(|| scan_handles.get(f_val))
                        {
                            if scan_handles.insert(*res_id, h) != Some(h) {
                                changed = true;
                            }
                        }
                    } else if let IrInstruction::Phi {
                        res_id, incoming, ..
                    } = inst
                    {
                        if let Some(&h) = incoming.iter().find_map(|(v, _)| scan_handles.get(v)) {
                            if scan_handles.insert(*res_id, h) != Some(h) {
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for blk in &func.blocks {
            for inst in blk {
                if let IrInstruction::Call {
                    res_id: _,
                    callee_name,
                    args,
                    ret_ty,
                    ..
                } = inst
                {
                    let op_scan = args
                        .first()
                        .and_then(|&id| self.resolve_const_u32(id, &func.values))
                        .unwrap_or_else(|| infer_dxop_from_name(callee_name));
                    if matches!(op_scan, DXOP_ATOMIC_BINOP | DXOP_ATOMIC_CMP_XCHG) {
                        if let Some(&(DxilResClass::Uav, space, reg)) =
                            args.get(1).and_then(|id| scan_handles.get(id))
                        {
                            let is_i64 = self.is_int64_llvm_ty(*ret_ty);
                            let entry = atomic_uav_imgs.entry((space, reg)).or_insert(false);
                            *entry |= is_i64;
                        }
                    }
                    if matches!(
                        op_scan,
                        DXOP_ALLOCATE_RAY_QUERY
                            ..=DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_DIRECTION
                                | DXOP_RAY_QUERY_CANDIDATE_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX
                                | DXOP_RAY_QUERY_COMMITTED_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX
                    ) {
                        uses_ray_query = true;
                    }
                    if matches!(
                        op_scan,
                        DXOP_WAVE_GET_LANE_INDEX
                            | DXOP_WAVE_MULTI_PREFIX_OP
                            | DXOP_WAVE_MULTI_PREFIX_BIT_COUNT
                    ) {
                        uses_wave_lane_idx = true;
                    } else if op_scan == DXOP_WAVE_GET_LANE_COUNT {
                        uses_wave_lane_count = true;
                    } else if op_scan == DXOP_COVERAGE {
                        uses_sample_mask = true;
                    } else if op_scan == DXOP_INNER_COVERAGE {
                        uses_inner_coverage = true;
                    } else if op_scan == DXOP_SAMPLE_INDEX {
                        uses_sample_id = true;
                        uses_sample_rate_shading = true;
                    } else if matches!(
                        op_scan,
                        DXOP_EVAL_SNAPPED | DXOP_EVAL_SAMPLE_INDEX | DXOP_EVAL_CENTROID
                    ) {
                        uses_eval_ops = true;
                        uses_sample_rate_shading = true;
                    } else if op_scan == DXOP_DISPATCH_RAYS_INDEX {
                        uses_launch_id = true;
                    } else if op_scan == DXOP_DISPATCH_RAYS_DIMENSIONS {
                        uses_launch_size = true;
                    } else if op_scan == DXOP_WORLD_RAY_ORIGIN {
                        uses_world_origin = true;
                    } else if op_scan == DXOP_WORLD_RAY_DIRECTION {
                        uses_world_dir = true;
                    } else if op_scan == DXOP_OBJECT_RAY_ORIGIN {
                        uses_object_origin = true;
                    } else if op_scan == DXOP_OBJECT_RAY_DIRECTION {
                        uses_object_dir = true;
                    } else if op_scan == DXOP_OBJECT_TO_WORLD {
                        uses_object_to_world = true;
                    } else if op_scan == DXOP_WORLD_TO_OBJECT {
                        uses_world_to_object = true;
                    } else if op_scan == DXOP_RAY_TMIN {
                        uses_ray_tmin = true;
                    } else if op_scan == DXOP_RAY_TCURRENT {
                        uses_ray_tmax = true;
                    } else if op_scan == DXOP_PRIMITIVE_INDEX {
                        uses_prim_id = true;
                    } else if op_scan == DXOP_RAY_FLAGS {
                        uses_ray_flags = true;
                    } else if op_scan == DXOP_HIT_KIND {
                        uses_hit_kind = true;
                    } else if op_scan == DXOP_INSTANCE_ID {
                        uses_instance_id_custom = true;
                    } else if op_scan == DXOP_INSTANCE_INDEX {
                        uses_rt_instance_index = true;
                    } else if op_scan == DXOP_GEOMETRY_INDEX {
                        uses_geometry_index = true;
                    } else if op_scan == DXOP_CALL_SHADER {
                        if let Some(&c_arg) = args.get(2) {
                            let mut cur = c_arg;
                            let mut visited = BTreeSet::new();
                            while visited.insert(cur) {
                                if let Some(&parent) = gep_roots.get(&cur) {
                                    cur = parent;
                                } else {
                                    break;
                                }
                            }
                            callable_data_alloca_ids.insert(cur);
                        }
                    } else if op_scan == DXOP_REPORT_HIT {
                        if hit_attr_pointee.is_none() {
                            if let Some(&attr_arg) = args.get(3) {
                                let mut cur = attr_arg;
                                let mut visited = BTreeSet::new();
                                while visited.insert(cur) {
                                    if let Some(&parent) = gep_roots.get(&cur) {
                                        cur = parent;
                                    } else {
                                        break;
                                    }
                                }
                                let chosen = if func
                                    .values
                                    .get(attr_arg)
                                    .and_then(|v| self.module.types.get(v.ty))
                                    .is_some_and(|t| {
                                        matches!(t, LlvmType::Pointer { pointee, .. } if matches!(self.module.types.get(*pointee), Some(LlvmType::Struct { .. })))
                                    }) {
                                    attr_arg
                                } else {
                                    cur
                                };
                                if let Some(val) = func.values.get(chosen) {
                                    if let Some(LlvmType::Pointer { pointee, .. }) =
                                        self.module.types.get(val.ty)
                                    {
                                        hit_attr_pointee = Some(*pointee);
                                    }
                                }
                            }
                        }
                    } else if op_scan == DXOP_TEXTURE_STORE || op_scan == DXOP_TEXTURE_STORE_SAMPLE
                    {
                        uses_tex_store = true;
                    } else if op_scan == DXOP_DISPATCH_MESH {
                        if let Some(&p_arg) = args.get(4) {
                            let mut cur = p_arg;
                            let mut visited = BTreeSet::new();
                            while visited.insert(cur) {
                                if let Some(&parent) = gep_roots.get(&cur) {
                                    cur = parent;
                                } else {
                                    break;
                                }
                            }
                            task_payload_globals.insert(cur);
                        }
                    } else if op_scan == DXOP_GET_MESH_PAYLOAD && mesh_payload_pointee.is_none() {
                        if let Some(LlvmType::Pointer { pointee, .. }) =
                            self.module.types.get(*ret_ty)
                        {
                            mesh_payload_pointee = Some(*pointee);
                        }
                    } else if op_scan == DXOP_TRACE_RAY {
                        uses_trace_ray = true;
                        if let Some(&p_arg) = args.get(15) {
                            let mut cur = p_arg;
                            let mut visited = BTreeSet::new();
                            while visited.insert(cur) {
                                if let Some(&parent) = gep_roots.get(&cur) {
                                    cur = parent;
                                } else {
                                    break;
                                }
                            }
                            payload_alloca_ids.insert(cur);
                        }
                    } else if op_scan == DXOP_THREAD_ID_IN_GROUP
                        || callee_name.starts_with("dx.op.threadIdInGroup")
                    {
                        uses_gtid = true;
                    } else if op_scan == DXOP_THREAD_ID || callee_name.starts_with("dx.op.threadId")
                    {
                        uses_tid = true;
                    } else if op_scan == DXOP_GROUP_ID || callee_name.starts_with("dx.op.groupId") {
                        uses_gid = true;
                    } else if op_scan == DXOP_FLATTENED_THREAD_ID_IN_GROUP
                        || callee_name.starts_with("dx.op.flattenedThreadIdInGroup")
                    {
                        uses_flat_tid = true;
                    } else if op_scan == DXOP_VIEW_ID
                        || callee_name.starts_with("dx.op.viewID")
                        || callee_name.starts_with("dx.op.viewId")
                    {
                        uses_view_id = true;
                    } else if op_scan == DXOP_GS_INSTANCE_ID
                        || callee_name.starts_with("dx.op.gsInstanceID")
                    {
                        uses_gs_instance_id = true;
                    } else if op_scan == DXOP_PRIMITIVE_ID
                        && matches!(
                            self.module.stage,
                            ShaderStage::Geometry | ShaderStage::Fragment
                        )
                    {
                        uses_prim_id = true;
                    } else if self.module.stage == ShaderStage::Geometry
                        && matches!(
                            op_scan,
                            DXOP_EMIT_STREAM | DXOP_CUT_STREAM | DXOP_EMIT_THEN_CUT_STREAM
                        )
                    {
                        if let Some(stream_id) = args
                            .get(1)
                            .and_then(|&a| self.resolve_const_u32(a, &func.values))
                        {
                            if stream_id > 0 {
                                uses_multi_stream_gs = true;
                            }
                        }
                    } else if op_scan == DXOP_IS_HELPER_LANE
                        || callee_name.starts_with("dx.op.isHelperLane")
                    {
                        uses_is_helper_lane = true;
                    } else if op_scan == DXOP_ATTRIBUTE_AT_VERTEX
                        || callee_name.starts_with("dx.op.attributeAtVertex")
                    {
                        uses_barycentrics = true;
                        if let Some(sig_id) = args
                            .get(1)
                            .and_then(|&a| self.resolve_const_u32(a, &func.values))
                        {
                            let sig = self
                                .module
                                .inputs
                                .iter()
                                .find(|s| s.sig_id == sig_id)
                                .or_else(|| self.module.inputs.get(sig_id as usize));
                            if let Some(inp) = sig {
                                if inp.start_row != u32::MAX {
                                    for row_off in 0..inp.rows.max(1) {
                                        self.in_per_vertex_locs
                                            .insert(inp.start_row.saturating_add(row_off));
                                    }
                                }
                            } else {
                                self.in_per_vertex_locs.insert(sig_id);
                            }
                        }
                    } else if matches!(
                        op_scan,
                        DXOP_SAMPLE | DXOP_SAMPLE_BIAS | DXOP_SAMPLE_CMP | DXOP_CALCULATE_LOD
                    ) && matches!(
                        self.module.stage,
                        ShaderStage::Compute | ShaderStage::Mesh | ShaderStage::Amplification
                    ) && (self.module.workgroup_size[0] & 1) == 0
                        && (self.module.workgroup_size[1] & 1) == 0
                    {
                        uses_compute_derivs = true;
                    } else if matches!(
                        op_scan,
                        DXOP_QUAD_READ_LANE_AT
                            | DXOP_QUAD_OP
                            | DXOP_QUAD_VOTE
                            | DXOP_DERIV_COARSE_X
                            | DXOP_DERIV_COARSE_Y
                            | DXOP_DERIV_FINE_X
                            | DXOP_DERIV_FINE_Y
                    ) {
                        uses_quad_or_deriv = true;
                        if matches!(
                            op_scan,
                            DXOP_DERIV_COARSE_X
                                | DXOP_DERIV_COARSE_Y
                                | DXOP_DERIV_FINE_X
                                | DXOP_DERIV_FINE_Y
                        ) && matches!(
                            self.module.stage,
                            ShaderStage::Compute | ShaderStage::Mesh | ShaderStage::Amplification
                        ) {
                            uses_compute_derivs = true;
                        }
                    }
                }
            }
        }
        self.sparse_status_calls = sparse_status_calls;
        self.uses_demote_for_discard = self.module.stage == ShaderStage::Fragment
            && (uses_is_helper_lane || uses_quad_or_deriv);

        let is_rt_stage = matches!(
            self.module.stage,
            ShaderStage::RayGeneration
                | ShaderStage::Intersection
                | ShaderStage::AnyHit
                | ShaderStage::ClosestHit
                | ShaderStage::Miss
                | ShaderStage::Callable
        );
        if is_rt_stage || uses_trace_ray {
            self.spv.cap(CAP_RAY_TRACING_KHR);
            self.spv.ext("SPV_KHR_ray_tracing");
        }
        if uses_ray_query {
            self.spv.cap(CAP_RAY_QUERY_KHR);
            self.spv.ext("SPV_KHR_ray_query");
            let t_rq = self.spv.alloc();
            SpvEmitter::inst(&mut self.spv.types_globals, OP_TYPE_RAY_QUERY_KHR, &[t_rq]);
            self.t_ray_query = Some(t_rq);
        }
        if matches!(
            self.module.stage,
            ShaderStage::Amplification | ShaderStage::Mesh
        ) {
            self.spv.cap(CAP_MESH_SHADING_EXT);
            self.spv.ext("SPV_EXT_mesh_shader");
        }
        if uses_compute_derivs {
            self.uses_compute_derivs = true;
            self.spv.ext("SPV_KHR_compute_shader_derivatives");
            self.spv.cap(CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR);
        }
        if self.module.stage == ShaderStage::Fragment {
            if uses_sample_rate_shading || uses_sample_id || uses_eval_ops {
                self.spv.cap(CAP_SAMPLE_RATE_SHADING);
            }
            if uses_eval_ops {
                self.spv.cap(CAP_INTERPOLATION_FUNCTION);
            }
            if uses_out_stencil_ref {
                self.spv.ext("SPV_EXT_shader_stencil_export");
                self.spv.cap(CAP_STENCIL_EXPORT_EXT);
            }
            if uses_barycentrics {
                self.spv.ext("SPV_KHR_fragment_shader_barycentric");
                self.spv.cap(CAP_FRAGMENT_BARYCENTRIC_KHR);
            }
            if uses_rov_interlock {
                self.spv.ext("SPV_EXT_fragment_shader_interlock");
                self.spv.cap(CAP_FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT);
            }
        }

        // Local Root Signature CBVs mapped to ShaderRecordBufferKHR
        if !local_cbv_slots.is_empty() {
            let max_vec4s = local_cbv_slots
                .values()
                .map(|&(byte_off, vec4s)| (byte_off / 16) + vec4s)
                .max()
                .unwrap_or(1)
                .max(1);
            let len_id = self.const_u32(max_vec4s);
            let t_arr = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_ARRAY,
                &[t_arr, self.t_v4u32, len_id],
            );
            self.spv.dec(t_arr, DEC_ARRAY_STRIDE, &[16]);
            let t_struct = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_STRUCT,
                &[t_struct, t_arr],
            );
            self.spv.dec(t_struct, DEC_BLOCK, &[]);
            self.spv.member_dec(t_struct, 0, DEC_OFFSET, &[0]);

            let ptr_struct = self.ptr_type(SC_SHADER_RECORD_BUFFER_KHR, t_struct);
            let ptr_elem = self.ptr_type(SC_SHADER_RECORD_BUFFER_KHR, self.t_v4u32);
            let var_id = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_struct, var_id, SC_SHADER_RECORD_BUFFER_KHR],
            );
            let offsets: BTreeMap<u32, u32> = local_cbv_slots
                .into_iter()
                .map(|(reg, (byte_off, _))| (reg, byte_off))
                .collect();
            self.shader_record_var = Some((var_id, ptr_elem, offsets));
            iface_vars.push(var_id);
        }

        // CBVs (b#)
        for key in cb_slots.keys().copied() {
            let len_id = self.const_u32(4096);
            let t_arr = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_ARRAY,
                &[t_arr, self.t_v4u32, len_id],
            );
            self.spv.dec(t_arr, DEC_ARRAY_STRIDE, &[16]);
            let t_struct = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_STRUCT,
                &[t_struct, t_arr],
            );
            self.spv.dec(t_struct, DEC_BLOCK, &[]);
            self.spv.member_dec(t_struct, 0, DEC_OFFSET, &[0]);

            let ptr_struct = self.ptr_type(SC_UNIFORM, t_struct);
            let ptr_elem = self.ptr_type(SC_UNIFORM, self.t_v4u32);
            let var_id = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_struct, var_id, SC_UNIFORM],
            );
            self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            let spv_b = plan.cb.get(&key).copied().unwrap_or(0);
            self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
            self.cb_vars.insert(key, (var_id, ptr_elem));
            iface_vars.push(var_id);
        }

        // CBV descriptor arrays (ConstantBuffer<T> gCbs[])
        for key in cb_array_slots.keys().copied() {
            let len_id = self.const_u32(4096);
            let t_arr = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_ARRAY,
                &[t_arr, self.t_v4u32, len_id],
            );
            self.spv.dec(t_arr, DEC_ARRAY_STRIDE, &[16]);
            let t_struct = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_STRUCT,
                &[t_struct, t_arr],
            );
            self.spv.dec(t_struct, DEC_BLOCK, &[]);
            self.spv.member_dec(t_struct, 0, DEC_OFFSET, &[0]);

            let t_rt_cb = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_RUNTIME_ARRAY,
                &[t_rt_cb, t_struct],
            );
            let ptr_rt_cb = self.ptr_type(SC_UNIFORM, t_rt_cb);
            let ptr_elem = self.ptr_type(SC_UNIFORM, self.t_v4u32);
            let var_id = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_rt_cb, var_id, SC_UNIFORM],
            );
            self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            let spv_b = plan.cb_array.get(&key).copied().unwrap_or(0);
            self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
            self.cb_array_vars.insert(key, (var_id, ptr_elem));
            iface_vars.push(var_id);
        }

        // Texture SRVs (t#)
        for (key, (shape, elem_type)) in tex_slots {
            let t_img = self.get_image_type(elem_type, shape, false, 0);
            let ptr_img = self.ptr_type(SC_UNIFORM_CONSTANT, t_img);
            let var_id = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_img, var_id, SC_UNIFORM_CONSTANT],
            );
            self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            let spv_b = plan.tex.get(&key).copied().unwrap_or(16);
            self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
            self.tex_vars.insert(key, (var_id, shape, elem_type, t_img));
            iface_vars.push(var_id);
        }

        // Acceleration Structures (t# AS and SM 6.6 bindless TLAS heap)
        if !accel_slots.is_empty() || bindless.uses_accel {
            let t_accel = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_ACCELERATION_STRUCTURE_KHR,
                &[t_accel],
            );
            self.t_accel = Some(t_accel);
            let ptr_accel = self.ptr_type(SC_UNIFORM_CONSTANT, t_accel);
            for key in accel_slots {
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_accel, var_id, SC_UNIFORM_CONSTANT],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                let spv_b = plan.accel.get(&key).copied().unwrap_or(16);
                self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
                self.accel_vars.insert(key, var_id);
                iface_vars.push(var_id);
            }
        }

        // Storage Image UAVs (u# RWTexture*)
        let _ = uses_tex_store;
        for (key, (shape, elem_type)) in uav_img_slots {
            let (eff_elem, img_fmt) = if let Some(&has_i64_atom) = atomic_uav_imgs.get(&key) {
                match elem_type {
                    6 => (6, IMAGE_FORMAT_R64I),
                    7 => (7, IMAGE_FORMAT_R64UI),
                    _ if has_i64_atom => (7, IMAGE_FORMAT_R64UI),
                    4 => (4, IMAGE_FORMAT_R32I),
                    _ => (5, IMAGE_FORMAT_R32UI),
                }
            } else {
                (elem_type, 0)
            };
            let t_simg = self.get_image_type(eff_elem, shape, true, img_fmt);
            let ptr_simg = self.ptr_type(SC_UNIFORM_CONSTANT, t_simg);
            let var_id = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_simg, var_id, SC_UNIFORM_CONSTANT],
            );
            self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            let spv_b = plan.uav_img.get(&key).copied().unwrap_or(64);
            self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
            if coherent_uavs.contains(&key) {
                self.spv.dec(var_id, DEC_COHERENT, &[]);
            }
            self.uav_img_vars
                .insert(key, (var_id, shape, eff_elem, t_simg));
            iface_vars.push(var_id);
        }

        // Samplers (s#)
        let ptr_samp = self.ptr_type(SC_UNIFORM_CONSTANT, self.t_sampler);
        for key in samp_slots {
            let var_id = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_samp, var_id, SC_UNIFORM_CONSTANT],
            );
            self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            let spv_b = plan.samp.get(&key).copied().unwrap_or(48);
            self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
            self.sampler_vars.insert(key, var_id);
            iface_vars.push(var_id);
        }

        // SM 6.6 dynamic bindless descriptor arrays & descriptor-table Texture[] arrays
        let uses_bindless_tex = bindless.uses_tex;
        let uses_bindless_storage_img = bindless.uses_storage_img;
        let uses_bindless_buf = bindless.uses_buf;
        let uses_bindless_cbuf = bindless.uses_cbuf;
        let uses_bindless_sampler = bindless.uses_sampler;
        let uses_bindless_accel = bindless.uses_accel;
        let uses_tex_arrays = !tex_array_slots.is_empty();
        let non_uniform_tex_arrays = !tex_array_non_uniform.is_empty();
        let uses_cb_arrays = !cb_array_slots.is_empty();
        let non_uniform_cb_arrays = !cb_array_non_uniform.is_empty();
        let uses_buf_arrays = !srv_buf_array_slots.is_empty() || !uav_buf_array_slots.is_empty();
        let non_uniform_buf_arrays =
            !srv_buf_array_non_uniform.is_empty() || !uav_buf_array_non_uniform.is_empty();
        let uses_uav_img_arrays = !uav_img_array_slots.is_empty();
        let non_uniform_uav_img_arrays = !uav_img_array_non_uniform.is_empty();
        let uses_samp_arrays = !samp_array_slots.is_empty();
        let non_uniform_samp_arrays = !samp_array_non_uniform.is_empty();
        if bindless.uses_any()
            || uses_tex_arrays
            || uses_cb_arrays
            || uses_buf_arrays
            || uses_uav_img_arrays
            || uses_samp_arrays
        {
            self.spv.ext("SPV_EXT_descriptor_indexing");
            if bindless.non_uniform_tex_or_smp
                || bindless.non_uniform_storage_img
                || bindless.non_uniform_buf
                || bindless.non_uniform_cbuf
                || bindless.non_uniform_accel
                || non_uniform_tex_arrays
                || non_uniform_cb_arrays
                || non_uniform_buf_arrays
                || non_uniform_uav_img_arrays
                || non_uniform_samp_arrays
            {
                self.spv.cap(CAP_SHADER_NON_UNIFORM);
            }
            self.spv.cap(CAP_RUNTIME_DESCRIPTOR_ARRAY);
            if uses_bindless_tex || uses_bindless_sampler || uses_tex_arrays || uses_samp_arrays {
                self.spv.cap(CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING);
                if bindless.non_uniform_tex_or_smp
                    || non_uniform_tex_arrays
                    || non_uniform_samp_arrays
                {
                    self.spv.cap(CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
                }
            }
            if uses_bindless_storage_img || uses_uav_img_arrays {
                self.spv.cap(CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING);
                if bindless.non_uniform_storage_img || non_uniform_uav_img_arrays {
                    self.spv.cap(CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
                }
            }
            if uses_bindless_buf || uses_buf_arrays {
                self.spv.cap(CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING);
                if bindless.non_uniform_buf || non_uniform_buf_arrays {
                    self.spv.cap(CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
                }
            }
            if uses_bindless_cbuf || uses_cb_arrays {
                self.spv.cap(CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING);
                if bindless.non_uniform_cbuf || non_uniform_cb_arrays {
                    self.spv.cap(CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
                }
            }
        }
        if uses_bindless_tex || uses_tex_arrays {
            let mut rt_ptr_cache: BTreeMap<u32, u32> = BTreeMap::new();
            let mut get_rt_ptr = |spv: &mut SpvEmitter,
                                  ptr_types: &mut BTreeMap<(u32, u32), u32>,
                                  elem_ty: u32|
             -> u32 {
                if let Some(&p) = rt_ptr_cache.get(&elem_ty) {
                    return p;
                }
                let t_rt = spv.alloc();
                SpvEmitter::inst(
                    &mut spv.types_globals,
                    OP_TYPE_RUNTIME_ARRAY,
                    &[t_rt, elem_ty],
                );
                let p = if let Some(&cached) = ptr_types.get(&(SC_UNIFORM_CONSTANT, t_rt)) {
                    cached
                } else {
                    let id = spv.alloc();
                    SpvEmitter::inst(
                        &mut spv.types_globals,
                        OP_TYPE_POINTER,
                        &[id, SC_UNIFORM_CONSTANT, t_rt],
                    );
                    ptr_types.insert((SC_UNIFORM_CONSTANT, t_rt), id);
                    id
                };
                rt_ptr_cache.insert(elem_ty, p);
                p
            };
            for (key, (shape, elem_type)) in tex_array_slots {
                let t_img = self.get_image_type(elem_type, shape, false, 0);
                let ptr_rt_img = get_rt_ptr(&mut self.spv, &mut self.ptr_types, t_img);
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_rt_img, var_id, SC_UNIFORM_CONSTANT],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                let spv_b = plan.tex_array.get(&key).copied().unwrap_or(16);
                self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
                self.tex_array_vars
                    .insert(key, (var_id, shape, elem_type, t_img));
                iface_vars.push(var_id);
            }
            if uses_bindless_tex {
                let shapes_mask = if bindless.tex_shapes != 0 {
                    bindless.tex_shapes
                } else {
                    1u16 << 2
                };
                for shape in 1u32..=9u32 {
                    if (shapes_mask & (1u16 << shape)) == 0 {
                        continue;
                    }
                    let t_img = if shape == 2 {
                        self.t_img2d
                    } else {
                        self.get_image_type(9, shape, false, 0)
                    };
                    let ptr_rt_img = get_rt_ptr(&mut self.spv, &mut self.ptr_types, t_img);
                    let var_id = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_rt_img, var_id, SC_UNIFORM_CONSTANT],
                    );
                    self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                    self.spv
                        .dec(var_id, DEC_BINDING, &[SPIRV_BINDING_BINDLESS_TEX_ARRAY]);
                    self.bindless_tex_shape_vars.insert(shape, (var_id, t_img));
                    if shape == 2 || self.bindless_tex_var.is_none() {
                        self.bindless_tex_var = Some(var_id);
                    }
                    iface_vars.push(var_id);
                }
            }
        }
        if uses_bindless_sampler || uses_samp_arrays {
            let t_rt_smp = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_RUNTIME_ARRAY,
                &[t_rt_smp, self.t_sampler],
            );
            let ptr_rt_smp = self.ptr_type(SC_UNIFORM_CONSTANT, t_rt_smp);
            for key in samp_array_slots {
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_rt_smp, var_id, SC_UNIFORM_CONSTANT],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                let spv_b = plan.samp_array.get(&key).copied().unwrap_or(48);
                self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
                self.sampler_array_vars.insert(key, var_id);
                iface_vars.push(var_id);
            }
            if uses_bindless_sampler {
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_rt_smp, var_id, SC_UNIFORM_CONSTANT],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                self.spv
                    .dec(var_id, DEC_BINDING, &[SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY]);
                self.bindless_sampler_var = Some(var_id);
                iface_vars.push(var_id);
            }
        }
        for (key, (shape, elem_type)) in uav_img_array_slots {
            let t_simg = self.get_image_type(elem_type, shape, true, 0);
            let t_rt_simg = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_RUNTIME_ARRAY,
                &[t_rt_simg, t_simg],
            );
            let ptr_rt_simg = self.ptr_type(SC_UNIFORM_CONSTANT, t_rt_simg);
            let var_id = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_rt_simg, var_id, SC_UNIFORM_CONSTANT],
            );
            self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
            let spv_b = plan.uav_img_array.get(&key).copied().unwrap_or(64);
            self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
            self.uav_img_array_vars
                .insert(key, (var_id, shape, elem_type, t_simg));
            iface_vars.push(var_id);
        }
        if uses_bindless_storage_img {
            let shapes_mask = if bindless.storage_img_shapes != 0 {
                bindless.storage_img_shapes
            } else {
                1u16 << 2
            };
            for shape in 1u32..=9u32 {
                if (shapes_mask & (1u16 << shape)) == 0 {
                    continue;
                }
                let t_simg = self.get_image_type(9, shape, true, 1);
                let t_rt_simg = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_TYPE_RUNTIME_ARRAY,
                    &[t_rt_simg, t_simg],
                );
                let ptr_rt_simg = self.ptr_type(SC_UNIFORM_CONSTANT, t_rt_simg);
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_rt_simg, var_id, SC_UNIFORM_CONSTANT],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                self.spv.dec(
                    var_id,
                    DEC_BINDING,
                    &[SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY],
                );
                self.bindless_storage_img_shape_vars
                    .insert(shape, (var_id, t_simg));
                if shape == 2 || self.bindless_storage_img_var.is_none() {
                    self.bindless_storage_img_var = Some(var_id);
                }
                iface_vars.push(var_id);
            }
        }
        if uses_bindless_accel {
            if let Some(t_accel) = self.t_accel {
                let t_rt_accel = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_TYPE_RUNTIME_ARRAY,
                    &[t_rt_accel, t_accel],
                );
                let ptr_rt_accel = self.ptr_type(SC_UNIFORM_CONSTANT, t_rt_accel);
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_rt_accel, var_id, SC_UNIFORM_CONSTANT],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                self.spv
                    .dec(var_id, DEC_BINDING, &[SPIRV_BINDING_BINDLESS_ACCEL_ARRAY]);
                self.bindless_accel_var = Some(var_id);
                iface_vars.push(var_id);
            }
        }

        // Structured/Raw SRVs, UAVs, UAV counters & bindless SSBO heap
        if !srv_buf_slots.is_empty()
            || !uav_buf_slots.is_empty()
            || !uav_counter_slots.is_empty()
            || uses_buf_arrays
            || uses_bindless_buf
        {
            let t_rt_arr = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_RUNTIME_ARRAY,
                &[t_rt_arr, self.t_u32],
            );
            self.spv.dec(t_rt_arr, DEC_ARRAY_STRIDE, &[4]);
            let t_ssbo = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_TYPE_STRUCT,
                &[t_ssbo, t_rt_arr],
            );
            self.spv.dec(t_ssbo, DEC_BLOCK, &[]);
            self.spv.member_dec(t_ssbo, 0, DEC_OFFSET, &[0]);
            self.t_ssbo = Some(t_ssbo);
            let ptr_ssbo = self.ptr_type(SC_STORAGE_BUFFER, t_ssbo);

            for (key, (stride, shape)) in srv_buf_slots {
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ssbo, var_id, SC_STORAGE_BUFFER],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                let spv_b = plan.srv_buf.get(&key).copied().unwrap_or(16);
                self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
                self.srv_buf_vars
                    .insert(key, (var_id, (stride / 4).max(1), shape));
                iface_vars.push(var_id);
            }
            for (key, (stride, shape)) in uav_buf_slots {
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ssbo, var_id, SC_STORAGE_BUFFER],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                let spv_b = plan.uav_buf.get(&key).copied().unwrap_or(64);
                self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
                if coherent_uavs.contains(&key) {
                    self.spv.dec(var_id, DEC_COHERENT, &[]);
                }
                self.uav_buf_vars
                    .insert(key, (var_id, (stride / 4).max(1), shape));
                self.uav_buf_bindings.insert(key, spv_b);
                iface_vars.push(var_id);
            }
            for key in uav_counter_slots {
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ssbo, var_id, SC_STORAGE_BUFFER],
                );
                self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                let spv_b = plan.uav_counter.get(&key).copied().unwrap_or(84);
                self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
                self.uav_counter_vars.insert(key, var_id);
                iface_vars.push(var_id);
            }
            if uses_buf_arrays || uses_bindless_buf {
                let t_rt_ssbo = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_TYPE_RUNTIME_ARRAY,
                    &[t_rt_ssbo, t_ssbo],
                );
                let ptr_rt_ssbo = self.ptr_type(SC_STORAGE_BUFFER, t_rt_ssbo);
                for (key, (stride, shape)) in srv_buf_array_slots {
                    let var_id = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_rt_ssbo, var_id, SC_STORAGE_BUFFER],
                    );
                    self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                    let spv_b = plan.srv_buf_array.get(&key).copied().unwrap_or(16);
                    self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
                    self.srv_buf_array_vars
                        .insert(key, (var_id, (stride / 4).max(1), shape));
                    iface_vars.push(var_id);
                }
                for (key, (stride, shape)) in uav_buf_array_slots {
                    let var_id = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_rt_ssbo, var_id, SC_STORAGE_BUFFER],
                    );
                    self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                    let spv_b = plan.uav_buf_array.get(&key).copied().unwrap_or(64);
                    self.spv.dec(var_id, DEC_BINDING, &[spv_b]);
                    self.uav_buf_array_vars
                        .insert(key, (var_id, (stride / 4).max(1), shape));
                    iface_vars.push(var_id);
                }
                if uses_bindless_buf {
                    let var_id = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_rt_ssbo, var_id, SC_STORAGE_BUFFER],
                    );
                    self.spv.dec(var_id, DEC_DESCRIPTOR_SET, &[0]);
                    self.spv
                        .dec(var_id, DEC_BINDING, &[SPIRV_BINDING_BINDLESS_BUF_ARRAY]);
                    self.bindless_buf_var = Some(var_id);
                    iface_vars.push(var_id);
                }
            }
        }

        // Compute Builtins
        let ptr_in_u32 = self.ptr_type(SC_INPUT, self.t_u32);
        let ptr_in_v3u32 = self.ptr_type(SC_INPUT, self.t_v3u32);
        let ptr_in_v3f32 = self.ptr_type(SC_INPUT, self.t_v3f32);
        let ptr_in_f32 = self.ptr_type(SC_INPUT, self.t_f32);
        let ptr_in_v4f32 = self.ptr_type(SC_INPUT, self.t_v4f32);
        let ptr_out_v4f32 = self.ptr_type(SC_OUTPUT, self.t_v4f32);
        let ptr_out_f32 = self.ptr_type(SC_OUTPUT, self.t_f32);

        if is_rt_stage {
            if uses_launch_id {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3u32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_LAUNCH_ID_KHR]);
                self.in_launch_id = Some(v);
                iface_vars.push(v);
            }
            if uses_launch_size {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3u32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_LAUNCH_SIZE_KHR]);
                self.in_launch_size = Some(v);
                iface_vars.push(v);
            }
            if uses_world_origin {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3f32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_WORLD_RAY_ORIGIN_KHR]);
                self.in_world_ray_origin = Some(v);
                iface_vars.push(v);
            }
            if uses_world_dir {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3f32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_WORLD_RAY_DIRECTION_KHR]);
                self.in_world_ray_direction = Some(v);
                iface_vars.push(v);
            }
            if uses_ray_tmin {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_f32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_RAY_TMIN_KHR]);
                self.in_ray_tmin = Some(v);
                iface_vars.push(v);
            }
            if uses_ray_tmax {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_f32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_RAY_TMAX_KHR]);
                // VUID-StandaloneSpirv-VulkanMemoryModel-04678: RayTmaxKHR in IntersectionKHR must be Volatile.
                if self.module.stage == ShaderStage::Intersection {
                    self.spv.dec(v, DEC_VOLATILE, &[]);
                }
                self.in_ray_tmax = Some(v);
                iface_vars.push(v);
            }
            if uses_prim_id {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
                self.in_primitive_id = Some(v);
                iface_vars.push(v);
            }
            if uses_object_origin {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3f32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_OBJECT_RAY_ORIGIN_KHR]);
                self.in_object_ray_origin = Some(v);
                iface_vars.push(v);
            }
            if uses_object_dir {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3f32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_OBJECT_RAY_DIRECTION_KHR]);
                self.in_object_ray_direction = Some(v);
                iface_vars.push(v);
            }
            if uses_object_to_world || uses_world_to_object {
                let t_mat = self.ensure_mat4x3f32();
                let ptr_in_mat = self.ptr_type(SC_INPUT, t_mat);
                if uses_object_to_world {
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_mat, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_OBJECT_TO_WORLD_KHR]);
                    self.in_object_to_world = Some(v);
                    iface_vars.push(v);
                }
                if uses_world_to_object {
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_mat, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_WORLD_TO_OBJECT_KHR]);
                    self.in_world_to_object = Some(v);
                    iface_vars.push(v);
                }
            }
            if uses_ray_flags {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_INCOMING_RAY_FLAGS_KHR]);
                self.in_ray_flags = Some(v);
                iface_vars.push(v);
            }
            if uses_hit_kind {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_HIT_KIND_KHR]);
                self.in_hit_kind = Some(v);
                iface_vars.push(v);
            }
            if uses_instance_id_custom {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_INSTANCE_CUSTOM_INDEX_KHR]);
                self.in_instance_id_custom = Some(v);
                iface_vars.push(v);
            }
            if uses_rt_instance_index {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_INSTANCE_ID]);
                self.in_rt_instance_index = Some(v);
                iface_vars.push(v);
            }
            if uses_geometry_index {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_RAY_GEOMETRY_INDEX_KHR]);
                self.in_geometry_index = Some(v);
                iface_vars.push(v);
            }
            if let Some(attr_pt_ty) = hit_attr_pointee {
                let attr_spv_ty = self.materialize_spv_type(attr_pt_ty);
                let ptr_ty = self.ptr_type(SC_HIT_ATTRIBUTE_KHR, attr_spv_ty);
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ty, var_id, SC_HIT_ATTRIBUTE_KHR],
                );
                iface_vars.push(var_id);
                self.out_hit_attr_var = Some((var_id, attr_spv_ty));
            }
        }

        if matches!(
            self.module.stage,
            ShaderStage::Compute | ShaderStage::Amplification | ShaderStage::Mesh
        ) {
            if uses_tid {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3u32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_GLOBAL_INVOCATION_ID]);
                self.in_global_id = Some(v);
                iface_vars.push(v);
            }
            if uses_gid {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3u32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_WORKGROUP_ID]);
                self.in_group_id = Some(v);
                iface_vars.push(v);
            }
            if uses_gtid {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_v3u32, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_LOCAL_INVOCATION_ID]);
                self.in_local_id = Some(v);
                iface_vars.push(v);
            }
            if uses_flat_tid {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v, SC_INPUT],
                );
                self.spv
                    .dec(v, DEC_BUILTIN, &[BUILTIN_LOCAL_INVOCATION_INDEX]);
                self.in_local_index = Some(v);
                iface_vars.push(v);
            }
        }

        // Cross-stage SM 6.0+ Wave BuiltIns
        if uses_wave_lane_idx {
            self.spv.cap(CAP_GROUP_NON_UNIFORM);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v, SC_INPUT],
            );
            self.spv
                .dec(v, DEC_BUILTIN, &[BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID]);
            if self.module.stage == ShaderStage::Fragment {
                self.spv.dec(v, DEC_FLAT, &[]);
            }
            self.in_subgroup_local_id = Some(v);
            iface_vars.push(v);
        }
        if uses_wave_lane_count {
            self.spv.cap(CAP_GROUP_NON_UNIFORM);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v, SC_INPUT],
            );
            self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_SUBGROUP_SIZE]);
            if self.module.stage == ShaderStage::Fragment {
                self.spv.dec(v, DEC_FLAT, &[]);
            }
            self.in_subgroup_size = Some(v);
            iface_vars.push(v);
        }
        if uses_view_id {
            self.spv.cap(CAP_MULTI_VIEW);
            let ptr_in_i32 = self.ptr_type(SC_INPUT, self.t_i32);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_i32, v, SC_INPUT],
            );
            self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_VIEW_INDEX]);
            if self.module.stage == ShaderStage::Fragment {
                self.spv.dec(v, DEC_FLAT, &[]);
            }
            self.in_view_id = Some(v);
            iface_vars.push(v);
        }
        if uses_sample_mask && self.module.stage == ShaderStage::Fragment {
            let arr_u32_1 = self.array_type(self.t_u32, 1);
            let ptr_in_mask = self.ptr_type(SC_INPUT, arr_u32_1);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_mask, v, SC_INPUT],
            );
            self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_SAMPLE_MASK]);
            self.in_sample_mask = Some(v);
            iface_vars.push(v);
        }
        if uses_sample_id && self.module.stage == ShaderStage::Fragment {
            let ptr_in_u32 = self.ptr_type(SC_INPUT, self.t_u32);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v, SC_INPUT],
            );
            self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_SAMPLE_ID]);
            self.spv.dec(v, DEC_FLAT, &[]);
            self.in_sample_id = Some(v);
            iface_vars.push(v);
        }
        if uses_inner_coverage && self.module.stage == ShaderStage::Fragment {
            self.spv.cap(CAP_FRAGMENT_FULLY_COVERED_EXT);
            self.spv.ext("SPV_EXT_fragment_fully_covered");
            let ptr_in_bool = self.ptr_type(SC_INPUT, self.t_bool);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_bool, v, SC_INPUT],
            );
            self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_FULLY_COVERED_EXT]);
            self.in_fully_covered = Some(v);
            iface_vars.push(v);
        }
        if uses_out_sample_mask && self.module.stage == ShaderStage::Fragment {
            let arr_u32_1 = self.array_type(self.t_u32, 1);
            let ptr_out_mask = self.ptr_type(SC_OUTPUT, arr_u32_1);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_out_mask, v, SC_OUTPUT],
            );
            self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_SAMPLE_MASK]);
            self.out_sample_mask = Some(v);
            iface_vars.push(v);
        }
        if uses_out_stencil_ref && self.module.stage == ShaderStage::Fragment {
            let ptr_out_u32 = self.ptr_type(SC_OUTPUT, self.t_u32);
            let v = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_out_u32, v, SC_OUTPUT],
            );
            self.spv
                .dec(v, DEC_BUILTIN, &[BUILTIN_FRAG_STENCIL_REF_EXT]);
            self.out_stencil_ref = Some(v);
            iface_vars.push(v);
        }

        // Global variables (`addrspace(3)` workgroup shared memory & initialized constant arrays)
        let mut promoted_task_payload_global = false;
        for (vid, val) in func.values.iter().enumerate() {
            let LlvmValueKind::GlobalVar { ty, init } = val.kind else {
                continue;
            };
            let Some(LlvmType::Pointer {
                pointee,
                addr_space,
            }) = self.module.types.get(ty).cloned()
            else {
                continue;
            };
            if addr_space == 3 {
                let sc = if self.module.stage == ShaderStage::Amplification
                    && task_payload_globals.contains(&vid)
                    && !promoted_task_payload_global
                {
                    promoted_task_payload_global = true;
                    SC_TASK_PAYLOAD_WORKGROUP_EXT
                } else {
                    SC_WORKGROUP
                };
                let pointee_spv = self.materialize_spv_type(pointee);
                let ptr_ty = self.ptr_type(sc, pointee_spv);
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ty, var_id, sc],
                );
                if sc == SC_TASK_PAYLOAD_WORKGROUP_EXT {
                    self.rt_var_roots.insert(var_id, var_id);
                }
                self.val_map.insert(
                    vid,
                    DxilLoweredVal::Ptr {
                        var_id,
                        elem_spv_ty: pointee_spv,
                        storage_class: sc,
                    },
                );
                iface_vars.push(var_id);
            } else if addr_space == 0 {
                if let Some(init_id) = init {
                    let pointee_spv = self.materialize_spv_type(pointee);
                    let init_const =
                        self.materialize_spv_const(init_id, Some(pointee), &func.values);
                    let ptr_ty = self.ptr_type(SC_PRIVATE, pointee_spv);
                    let var_id = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_ty, var_id, SC_PRIVATE, init_const],
                    );
                    self.val_map.insert(
                        vid,
                        DxilLoweredVal::Ptr {
                            var_id,
                            elem_spv_ty: pointee_spv,
                            storage_class: SC_PRIVATE,
                        },
                    );
                    iface_vars.push(var_id);
                }
            }
        }

        // Stage Inputs
        let mut created_in_locs = BTreeSet::new();
        let is_gs = self.module.stage == ShaderStage::Geometry;
        let is_hs = self.module.stage == ShaderStage::Hull;
        let is_ds = self.module.stage == ShaderStage::Domain;
        let is_tess = is_hs || is_ds;
        if is_hs {
            let hs = self.module.hs_state.unwrap_or_default();
            self.in_cp_arr_len = hs.input_cp_count.clamp(1, 32);
            self.out_cp_arr_len = hs.output_cp_count.clamp(1, 32);
            let v_inv = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v_inv, SC_INPUT],
            );
            self.spv.dec(v_inv, DEC_BUILTIN, &[BUILTIN_INVOCATION_ID]);
            self.in_invocation_id = Some(v_inv);
            iface_vars.push(v_inv);
            let v_pid = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v_pid, SC_INPUT],
            );
            self.spv.dec(v_pid, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
            self.in_prim_id = Some(v_pid);
            iface_vars.push(v_pid);
            let t_arr4 = self.array_type(self.t_f32, 4);
            let p_out_arr4 = self.ptr_type(SC_OUTPUT, t_arr4);
            let v_outer = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[p_out_arr4, v_outer, SC_OUTPUT],
            );
            self.spv
                .dec(v_outer, DEC_BUILTIN, &[BUILTIN_TESS_LEVEL_OUTER]);
            self.spv.dec(v_outer, DEC_PATCH, &[]);
            self.tess_level_outer_var = Some(v_outer);
            iface_vars.push(v_outer);
            if hs.domain != 1 {
                let t_arr2 = self.array_type(self.t_f32, 2);
                let p_out_arr2 = self.ptr_type(SC_OUTPUT, t_arr2);
                let v_inner = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[p_out_arr2, v_inner, SC_OUTPUT],
                );
                self.spv
                    .dec(v_inner, DEC_BUILTIN, &[BUILTIN_TESS_LEVEL_INNER]);
                self.spv.dec(v_inner, DEC_PATCH, &[]);
                self.tess_level_inner_var = Some(v_inner);
                iface_vars.push(v_inner);
            }
            let mut created_pc = BTreeSet::new();
            for pc in &self.module.prim_outputs {
                let is_tf = pc.sys_val_kind == 13
                    || pc.sys_val_kind == 14
                    || pc.semantic_name.eq_ignore_ascii_case("SV_TESSFACTOR")
                    || pc.semantic_name.eq_ignore_ascii_case("SV_INSIDETESSFACTOR");
                if !is_tf {
                    for r in 0..pc.rows.max(1) {
                        let loc = pc.start_row.saturating_add(r);
                        if created_pc.insert(loc) {
                            let v = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.types_globals,
                                OP_VARIABLE,
                                &[ptr_out_v4f32, v, SC_OUTPUT],
                            );
                            self.spv.dec(v, DEC_LOCATION, &[loc]);
                            self.spv.dec(v, DEC_PATCH, &[]);
                            self.hs_out_patch_vars.insert(loc, v);
                            iface_vars.push(v);
                        }
                    }
                }
            }
        } else if is_ds {
            let ds = self.module.ds_state.unwrap_or_default();
            self.in_cp_arr_len = ds.input_cp_count.clamp(1, 32);
            let ptr_in_v3f32 = self.ptr_type(SC_INPUT, self.t_v3f32);
            let v_tc = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_v3f32, v_tc, SC_INPUT],
            );
            self.spv.dec(v_tc, DEC_BUILTIN, &[BUILTIN_TESS_COORD]);
            self.in_tess_coord = Some(v_tc);
            iface_vars.push(v_tc);
            let v_pid = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[ptr_in_u32, v_pid, SC_INPUT],
            );
            self.spv.dec(v_pid, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
            self.in_prim_id = Some(v_pid);
            iface_vars.push(v_pid);
            let t_arr4 = self.array_type(self.t_f32, 4);
            let p_in_arr4 = self.ptr_type(SC_INPUT, t_arr4);
            let v_outer = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[p_in_arr4, v_outer, SC_INPUT],
            );
            self.spv
                .dec(v_outer, DEC_BUILTIN, &[BUILTIN_TESS_LEVEL_OUTER]);
            self.spv.dec(v_outer, DEC_PATCH, &[]);
            self.tess_level_outer_var = Some(v_outer);
            iface_vars.push(v_outer);
            if ds.domain != 1 {
                let t_arr2 = self.array_type(self.t_f32, 2);
                let p_in_arr2 = self.ptr_type(SC_INPUT, t_arr2);
                let v_inner = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[p_in_arr2, v_inner, SC_INPUT],
                );
                self.spv
                    .dec(v_inner, DEC_BUILTIN, &[BUILTIN_TESS_LEVEL_INNER]);
                self.spv.dec(v_inner, DEC_PATCH, &[]);
                self.tess_level_inner_var = Some(v_inner);
                iface_vars.push(v_inner);
            }
            let mut created_pc = BTreeSet::new();
            for pc in &self.module.prim_outputs {
                let is_tf = pc.sys_val_kind == 13
                    || pc.sys_val_kind == 14
                    || pc.semantic_name.eq_ignore_ascii_case("SV_TESSFACTOR")
                    || pc.semantic_name.eq_ignore_ascii_case("SV_INSIDETESSFACTOR");
                if !is_tf {
                    for r in 0..pc.rows.max(1) {
                        let loc = pc.start_row.saturating_add(r);
                        if created_pc.insert(loc) {
                            let v = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.types_globals,
                                OP_VARIABLE,
                                &[ptr_in_v4f32, v, SC_INPUT],
                            );
                            self.spv.dec(v, DEC_LOCATION, &[loc]);
                            self.spv.dec(v, DEC_PATCH, &[]);
                            self.ds_in_patch_vars.insert(loc, v);
                            iface_vars.push(v);
                        }
                    }
                }
            }
        }
        let in_arr_verts = if is_gs {
            if uses_multi_stream_gs {
                self.spv.cap(CAP_GEOMETRY_STREAMS);
                self.gs_use_streams = true;
            }
            let gs_sig_uses_inv = self.module.inputs.iter().any(|s| {
                s.sys_val_kind == 8 || s.semantic_name.eq_ignore_ascii_case("SV_GSINSTANCEID")
            });
            let gs_sig_uses_pid = self.module.inputs.iter().any(|s| {
                s.sys_val_kind == 7 || s.semantic_name.eq_ignore_ascii_case("SV_PRIMITIVEID")
            });
            if (uses_gs_instance_id
                || gs_sig_uses_inv
                || self.module.gs_state.is_some_and(|g| g.instance_count > 1))
                && self.in_invocation_id.is_none()
            {
                let v_inv = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v_inv, SC_INPUT],
                );
                self.spv.dec(v_inv, DEC_BUILTIN, &[BUILTIN_INVOCATION_ID]);
                self.in_invocation_id = Some(v_inv);
                iface_vars.push(v_inv);
            }
            if (uses_prim_id || gs_sig_uses_pid) && self.in_primitive_id.is_none() {
                let v_pid = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v_pid, SC_INPUT],
                );
                self.spv.dec(v_pid, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
                self.in_primitive_id = Some(v_pid);
                iface_vars.push(v_pid);
            }
            self.gs_input_vertex_count()
        } else if is_tess {
            self.in_cp_arr_len
        } else {
            let ps_sig_uses_pid = self.module.stage == ShaderStage::Fragment
                && self.module.inputs.iter().any(|s| {
                    s.sys_val_kind == 7 || s.semantic_name.eq_ignore_ascii_case("SV_PRIMITIVEID")
                });
            if (uses_prim_id || ps_sig_uses_pid)
                && self.module.stage == ShaderStage::Fragment
                && self.in_primitive_id.is_none()
            {
                self.spv.cap(CAP_GEOMETRY);
                let v_pid = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_in_u32, v_pid, SC_INPUT],
                );
                self.spv.dec(v_pid, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
                self.spv.dec(v_pid, DEC_FLAT, &[]);
                self.in_primitive_id = Some(v_pid);
                iface_vars.push(v_pid);
            }
            1
        };
        let gs_in_arr_ty = if is_gs || is_tess {
            Some(self.array_type(self.t_v4f32, in_arr_verts))
        } else {
            None
        };
        let gs_ptr_in_arr = gs_in_arr_ty.map(|at| self.ptr_type(SC_INPUT, at));
        let ptr_in_bool = self.ptr_type(SC_INPUT, self.t_bool);
        for inp in &self.module.inputs {
            let is_pos =
                inp.sys_val_kind == 1 || inp.semantic_name.eq_ignore_ascii_case("SV_POSITION");
            let is_vid =
                inp.sys_val_kind == 6 || inp.semantic_name.eq_ignore_ascii_case("SV_VERTEXID");
            let is_iid =
                inp.sys_val_kind == 8 || inp.semantic_name.eq_ignore_ascii_case("SV_INSTANCEID");
            let is_front_face =
                inp.sys_val_kind == 9 || inp.semantic_name.eq_ignore_ascii_case("SV_ISFRONTFACE");
            let is_prim_id =
                inp.sys_val_kind == 7 || inp.semantic_name.eq_ignore_ascii_case("SV_PRIMITIVEID");
            let is_sample_index = !is_prim_id
                && (inp.sys_val_kind == 10
                    || inp.sys_val_kind == 12
                    || inp.semantic_name.eq_ignore_ascii_case("SV_SAMPLEINDEX"));
            let is_coverage =
                inp.sys_val_kind == 66 || inp.semantic_name.eq_ignore_ascii_case("SV_COVERAGE");
            let is_bary =
                inp.sys_val_kind == 23 || inp.semantic_name.eq_ignore_ascii_case("SV_BARYCENTRICS");
            let is_layer = inp.sys_val_kind == 4
                || inp
                    .semantic_name
                    .eq_ignore_ascii_case("SV_RENDERTARGETARRAYINDEX");
            let is_viewport_index = inp.sys_val_kind == 5
                || inp
                    .semantic_name
                    .eq_ignore_ascii_case("SV_VIEWPORTARRAYINDEX");
            let is_shading_rate =
                inp.sys_val_kind == 24 || inp.semantic_name.eq_ignore_ascii_case("SV_SHADINGRATE");
            let is_clip_dist =
                inp.sys_val_kind == 2 || inp.semantic_name.eq_ignore_ascii_case("SV_CLIPDISTANCE");
            let is_cull_dist =
                inp.sys_val_kind == 3 || inp.semantic_name.eq_ignore_ascii_case("SV_CULLDISTANCE");
            if self.module.stage == ShaderStage::Vertex && is_vid {
                if self.in_vertex_id.is_none() {
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_u32, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_VERTEX_INDEX]);
                    self.in_vertex_id = Some(v);
                    iface_vars.push(v);
                }
            } else if self.module.stage == ShaderStage::Vertex && is_iid {
                if self.in_instance_id.is_none() {
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_u32, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_INSTANCE_INDEX]);
                    self.in_instance_id = Some(v);
                    iface_vars.push(v);
                }
            } else if self.module.stage == ShaderStage::Fragment && is_pos {
                if self.in_pos_var.is_none() {
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_v4f32, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_FRAG_COORD]);
                    self.in_pos_var = Some(v);
                    iface_vars.push(v);
                }
            } else if self.module.stage == ShaderStage::Fragment && is_front_face {
                if self.in_front_facing.is_none() {
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_bool, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_FRONT_FACING]);
                    self.in_front_facing = Some(v);
                    iface_vars.push(v);
                }
            } else if self.module.stage == ShaderStage::Fragment && is_prim_id {
                // Already declared as `self.in_primitive_id` above.
            } else if self.module.stage == ShaderStage::Fragment && is_sample_index {
                // Already declared as `self.in_sample_id` above.
            } else if self.module.stage == ShaderStage::Fragment && is_coverage {
                // Already declared as `self.in_sample_mask` (u32[1] array) above.
            } else if self.module.stage == ShaderStage::Fragment && is_bary {
                if self.in_barycentrics.is_none() {
                    let ptr_in_v3f32 = self.ptr_type(SC_INPUT, self.t_v3f32);
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_v3f32, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_BARY_COORD_KHR]);
                    match inp.interp_mode {
                        4 => self.spv.dec(v, DEC_NO_PERSPECTIVE, &[]),
                        3 => self.spv.dec(v, DEC_CENTROID, &[]),
                        5 => {
                            self.spv.dec(v, DEC_NO_PERSPECTIVE, &[]);
                            self.spv.dec(v, DEC_CENTROID, &[]);
                        }
                        6 => self.spv.dec(v, DEC_SAMPLE, &[]),
                        7 => {
                            self.spv.dec(v, DEC_NO_PERSPECTIVE, &[]);
                            self.spv.dec(v, DEC_SAMPLE, &[]);
                        }
                        _ => {}
                    }
                    self.in_barycentrics = Some(v);
                    iface_vars.push(v);
                }
            } else if self.module.stage == ShaderStage::Fragment && is_layer {
                if self.in_layer_var.is_none() {
                    self.spv.cap(CAP_GEOMETRY);
                    let ptr_in_i32 = self.ptr_type(SC_INPUT, self.t_i32);
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_i32, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_LAYER]);
                    self.spv.dec(v, DEC_FLAT, &[]);
                    self.in_layer_var = Some(v);
                    iface_vars.push(v);
                }
            } else if self.module.stage == ShaderStage::Fragment && is_viewport_index {
                if self.in_viewport_index_var.is_none() {
                    self.spv.cap(CAP_MULTI_VIEWPORT);
                    let ptr_in_i32 = self.ptr_type(SC_INPUT, self.t_i32);
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_i32, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_VIEWPORT_INDEX]);
                    self.spv.dec(v, DEC_FLAT, &[]);
                    self.in_viewport_index_var = Some(v);
                    iface_vars.push(v);
                }
            } else if self.module.stage == ShaderStage::Fragment && is_shading_rate {
                if self.in_shading_rate_var.is_none() {
                    self.spv.cap(CAP_FRAGMENT_SHADING_RATE_KHR);
                    self.spv.ext("SPV_KHR_fragment_shading_rate");
                    let ptr_in_i32 = self.ptr_type(SC_INPUT, self.t_i32);
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_in_i32, v, SC_INPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_SHADING_RATE_KHR]);
                    self.spv.dec(v, DEC_FLAT, &[]);
                    self.in_shading_rate_var = Some(v);
                    iface_vars.push(v);
                }
            } else if matches!(
                self.module.stage,
                ShaderStage::Fragment
                    | ShaderStage::Hull
                    | ShaderStage::Domain
                    | ShaderStage::Geometry
            ) && is_clip_dist
            {
                let off = self.in_clip_dist_count;
                self.in_clip_dist_offsets.insert(inp.sig_id, off);
                let elems = inp.rows.max(1).saturating_mul(inp.cols.max(1));
                self.in_clip_dist_count = self.in_clip_dist_count.saturating_add(elems).min(8);
            } else if matches!(
                self.module.stage,
                ShaderStage::Fragment
                    | ShaderStage::Hull
                    | ShaderStage::Domain
                    | ShaderStage::Geometry
            ) && is_cull_dist
            {
                let off = self.in_cull_dist_count;
                self.in_cull_dist_offsets.insert(inp.sig_id, off);
                let elems = inp.rows.max(1).saturating_mul(inp.cols.max(1));
                self.in_cull_dist_count = self.in_cull_dist_count.saturating_add(elems).min(8);
            } else if (is_gs || is_tess) && is_pos {
                if self.in_pos_var.is_none() {
                    // Spec: Vulkan requires arrayed Input BuiltIn Position to be a member of a
                    // Block-decorated OpTypeStruct (`gl_PerVertex`).
                    let t_per_vtx = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_TYPE_STRUCT,
                        &[t_per_vtx, self.t_v4f32],
                    );
                    self.spv.dec(t_per_vtx, DEC_BLOCK, &[]);
                    self.spv
                        .member_dec(t_per_vtx, 0, DEC_BUILTIN, &[BUILTIN_POSITION]);
                    let arr_ty = self.array_type(t_per_vtx, in_arr_verts);
                    let ptr_ty = self.ptr_type(SC_INPUT, arr_ty);
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_ty, v, SC_INPUT],
                    );
                    self.in_pos_var = Some(v);
                    iface_vars.push(v);
                }
            } else if inp.start_row == u32::MAX {
                // Special system-value inputs (SV_PrimitiveID, SV_GSInstanceID, SV_InnerCoverage,
                // etc.) use sentinel start_row = -1 and are lowered via dedicated BuiltIn globals.
            } else {
                let row_count = inp.rows.max(1);
                for row_off in 0..row_count {
                    let row_loc = inp.start_row.saturating_add(row_off);
                    if created_in_locs.insert(row_loc) {
                        let is_per_vertex = self.module.stage == ShaderStage::Fragment
                            && self.in_per_vertex_locs.contains(&row_loc);
                        let ptr_ty = if is_per_vertex {
                            let arr_v4 = self.array_type(self.t_v4f32, 3);
                            self.ptr_type(SC_INPUT, arr_v4)
                        } else {
                            gs_ptr_in_arr.unwrap_or(ptr_in_v4f32)
                        };
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_INPUT],
                        );
                        self.spv.dec(v, DEC_LOCATION, &[row_loc]);
                        if is_per_vertex {
                            self.spv.dec(v, DEC_PER_VERTEX_KHR, &[]);
                        } else if self.module.stage == ShaderStage::Fragment {
                            match inp.interp_mode {
                                1 => self.spv.dec(v, DEC_FLAT, &[]),
                                3 => self.spv.dec(v, DEC_CENTROID, &[]),
                                4 => self.spv.dec(v, DEC_NO_PERSPECTIVE, &[]),
                                5 => {
                                    self.spv.dec(v, DEC_NO_PERSPECTIVE, &[]);
                                    self.spv.dec(v, DEC_CENTROID, &[]);
                                }
                                6 => self.spv.dec(v, DEC_SAMPLE, &[]),
                                7 => {
                                    self.spv.dec(v, DEC_NO_PERSPECTIVE, &[]);
                                    self.spv.dec(v, DEC_SAMPLE, &[]);
                                }
                                _ if matches!(inp.comp_type, 1 | 2) => {
                                    self.spv.dec(v, DEC_FLAT, &[]);
                                }
                                _ => {}
                            }
                        }
                        self.in_loc_vars.insert(row_loc, v);
                        iface_vars.push(v);
                    }
                }
            }
        }
        if self.in_clip_dist_count > 0 && self.in_clip_dist_var.is_none() {
            self.spv.cap(CAP_CLIP_DISTANCE);
            let arr_ty = self.array_type(self.t_f32, self.in_clip_dist_count);
            let v = self.spv.alloc();
            if is_gs || is_tess {
                // Vulkan requires arrayed Input BuiltIn ClipDistance to be inside a Block struct.
                let t_blk = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_TYPE_STRUCT,
                    &[t_blk, arr_ty],
                );
                self.spv.dec(t_blk, DEC_BLOCK, &[]);
                self.spv
                    .member_dec(t_blk, 0, DEC_BUILTIN, &[BUILTIN_CLIP_DISTANCE]);
                let outer_arr = self.array_type(t_blk, in_arr_verts);
                let ptr_ty = self.ptr_type(SC_INPUT, outer_arr);
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ty, v, SC_INPUT],
                );
            } else {
                let ptr_ty = self.ptr_type(SC_INPUT, arr_ty);
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ty, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_CLIP_DISTANCE]);
            }
            self.in_clip_dist_var = Some(v);
            iface_vars.push(v);
        }
        if self.in_cull_dist_count > 0 && self.in_cull_dist_var.is_none() {
            self.spv.cap(CAP_CULL_DISTANCE);
            let arr_ty = self.array_type(self.t_f32, self.in_cull_dist_count);
            let v = self.spv.alloc();
            if is_gs || is_tess {
                let t_blk = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_TYPE_STRUCT,
                    &[t_blk, arr_ty],
                );
                self.spv.dec(t_blk, DEC_BLOCK, &[]);
                self.spv
                    .member_dec(t_blk, 0, DEC_BUILTIN, &[BUILTIN_CULL_DISTANCE]);
                let outer_arr = self.array_type(t_blk, in_arr_verts);
                let ptr_ty = self.ptr_type(SC_INPUT, outer_arr);
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ty, v, SC_INPUT],
                );
            } else {
                let ptr_ty = self.ptr_type(SC_INPUT, arr_ty);
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ty, v, SC_INPUT],
                );
                self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_CULL_DISTANCE]);
            }
            self.in_cull_dist_var = Some(v);
            iface_vars.push(v);
        }

        // Incoming TaskPayloadWorkgroupEXT variable for Mesh shaders
        if self.module.stage == ShaderStage::Mesh {
            if let Some(pointee_llvm) = mesh_payload_pointee {
                let pointee_spv = self.materialize_spv_type(pointee_llvm);
                let ptr_ty = self.ptr_type(SC_TASK_PAYLOAD_WORKGROUP_EXT, pointee_spv);
                let var_id = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ty, var_id, SC_TASK_PAYLOAD_WORKGROUP_EXT],
                );
                self.mesh_payload_var = Some((var_id, pointee_spv));
                self.rt_var_roots.insert(var_id, var_id);
                iface_vars.push(var_id);
            }
        }

        // Stage Outputs
        if self.module.stage == ShaderStage::Mesh {
            let ms = self.module.ms_state.unwrap_or_default();
            let max_verts = ms.max_vertex_count.max(1);
            let max_prims = ms.max_primitive_count.max(1);
            let mut created_out_locs = BTreeSet::new();
            for outp in &self.module.outputs {
                let is_pos = outp.sys_val_kind == 1
                    || outp.semantic_name.eq_ignore_ascii_case("SV_POSITION");
                let is_clip_out = outp.sys_val_kind == 2
                    || outp.semantic_name.eq_ignore_ascii_case("SV_CLIPDISTANCE");
                let is_cull_out = outp.sys_val_kind == 3
                    || outp.semantic_name.eq_ignore_ascii_case("SV_CULLDISTANCE");
                if is_pos {
                    if self.out_pos_var.is_none() {
                        let t_per_vtx = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_TYPE_STRUCT,
                            &[t_per_vtx, self.t_v4f32],
                        );
                        self.spv.dec(t_per_vtx, DEC_BLOCK, &[]);
                        self.spv
                            .member_dec(t_per_vtx, 0, DEC_BUILTIN, &[BUILTIN_POSITION]);
                        let arr_ty = self.array_type(t_per_vtx, max_verts);
                        let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_INVARIANT, &[]);
                        self.out_pos_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if is_clip_out {
                    let off = self.out_clip_dist_count;
                    self.out_clip_dist_offsets.insert(outp.sig_id, off);
                    let elems = outp.rows.max(1).saturating_mul(outp.cols.max(1));
                    self.out_clip_dist_count =
                        self.out_clip_dist_count.saturating_add(elems).min(8);
                } else if is_cull_out {
                    let off = self.out_cull_dist_count;
                    self.out_cull_dist_offsets.insert(outp.sig_id, off);
                    let elems = outp.rows.max(1).saturating_mul(outp.cols.max(1));
                    self.out_cull_dist_count =
                        self.out_cull_dist_count.saturating_add(elems).min(8);
                } else {
                    for r in 0..outp.rows.max(1) {
                        let loc = outp.start_row.saturating_add(r);
                        if created_out_locs.insert(loc) {
                            let arr_ty = self.array_type(self.t_v4f32, max_verts);
                            let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                            let v = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.types_globals,
                                OP_VARIABLE,
                                &[ptr_ty, v, SC_OUTPUT],
                            );
                            self.spv.dec(v, DEC_LOCATION, &[loc]);
                            if matches!(outp.comp_type, 1 | 2) {
                                self.spv.dec(v, DEC_FLAT, &[]);
                            }
                            self.out_loc_vars.insert(loc, v);
                            iface_vars.push(v);
                        }
                    }
                }
            }
            if self.out_clip_dist_count > 0 && self.out_clip_dist_var.is_none() {
                self.spv.cap(CAP_CLIP_DISTANCE);
                let arr_ty = self.array_type(self.t_f32, self.out_clip_dist_count);
                let t_blk = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_TYPE_STRUCT,
                    &[t_blk, arr_ty],
                );
                self.spv.dec(t_blk, DEC_BLOCK, &[]);
                self.spv
                    .member_dec(t_blk, 0, DEC_BUILTIN, &[BUILTIN_CLIP_DISTANCE]);
                let outer_arr = self.array_type(t_blk, max_verts);
                let ptr_ty = self.ptr_type(SC_OUTPUT, outer_arr);
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ty, v, SC_OUTPUT],
                );
                self.out_clip_dist_var = Some(v);
                iface_vars.push(v);
            }
            if self.out_cull_dist_count > 0 && self.out_cull_dist_var.is_none() {
                self.spv.cap(CAP_CULL_DISTANCE);
                let arr_ty = self.array_type(self.t_f32, self.out_cull_dist_count);
                let t_blk = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_TYPE_STRUCT,
                    &[t_blk, arr_ty],
                );
                self.spv.dec(t_blk, DEC_BLOCK, &[]);
                self.spv
                    .member_dec(t_blk, 0, DEC_BUILTIN, &[BUILTIN_CULL_DISTANCE]);
                let outer_arr = self.array_type(t_blk, max_verts);
                let ptr_ty = self.ptr_type(SC_OUTPUT, outer_arr);
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_ty, v, SC_OUTPUT],
                );
                self.out_cull_dist_var = Some(v);
                iface_vars.push(v);
            }
            let mut created_prim_locs = BTreeSet::new();
            let mut used_vert_locs = BTreeSet::new();
            let mut max_vert_end = 0u32;
            for outp in &self.module.outputs {
                let is_pos = outp.sys_val_kind == 1
                    || outp.semantic_name.eq_ignore_ascii_case("SV_POSITION");
                let is_clip_out = outp.sys_val_kind == 2
                    || outp.semantic_name.eq_ignore_ascii_case("SV_CLIPDISTANCE");
                let is_cull_out = outp.sys_val_kind == 3
                    || outp.semantic_name.eq_ignore_ascii_case("SV_CULLDISTANCE");
                if !is_pos && !is_clip_out && !is_cull_out {
                    for r in 0..outp.rows.max(1) {
                        let l = outp.start_row.saturating_add(r);
                        used_vert_locs.insert(l);
                        max_vert_end = max_vert_end.max(l.saturating_add(1));
                    }
                }
            }
            let prim_collides = self.module.prim_outputs.iter().any(|po| {
                let is_cull = matches!(po.sys_val_kind, 25 | 30)
                    || po.semantic_name.eq_ignore_ascii_case("SV_CULLPRIMITIVE");
                let is_pid =
                    po.sys_val_kind == 7 || po.semantic_name.eq_ignore_ascii_case("SV_PRIMITIVEID");
                let is_layer = po.sys_val_kind == 4
                    || po
                        .semantic_name
                        .eq_ignore_ascii_case("SV_RENDERTARGETARRAYINDEX");
                let is_vp = po.sys_val_kind == 5
                    || po
                        .semantic_name
                        .eq_ignore_ascii_case("SV_VIEWPORTARRAYINDEX");
                let is_vrs = po.sys_val_kind == 24
                    || po.semantic_name.eq_ignore_ascii_case("SV_SHADINGRATE");
                !is_cull
                    && !is_pid
                    && !is_layer
                    && !is_vp
                    && !is_vrs
                    && (0..po.rows.max(1))
                        .any(|r| used_vert_locs.contains(&po.start_row.saturating_add(r)))
            });
            let mut next_prim_loc = max_vert_end;
            for prim_out in &self.module.prim_outputs {
                let is_cull = matches!(prim_out.sys_val_kind, 25 | 30)
                    || prim_out
                        .semantic_name
                        .eq_ignore_ascii_case("SV_CULLPRIMITIVE");
                let is_pid = prim_out.sys_val_kind == 7
                    || prim_out
                        .semantic_name
                        .eq_ignore_ascii_case("SV_PRIMITIVEID");
                let is_layer = prim_out.sys_val_kind == 4
                    || prim_out
                        .semantic_name
                        .eq_ignore_ascii_case("SV_RENDERTARGETARRAYINDEX");
                let is_vp = prim_out.sys_val_kind == 5
                    || prim_out
                        .semantic_name
                        .eq_ignore_ascii_case("SV_VIEWPORTARRAYINDEX");
                let is_vrs = prim_out.sys_val_kind == 24
                    || prim_out
                        .semantic_name
                        .eq_ignore_ascii_case("SV_SHADINGRATE");
                if is_cull {
                    if self.out_cull_prim_var.is_none() {
                        let arr_ty = self.array_type(self.t_bool, max_prims);
                        let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_CULL_PRIMITIVE_EXT]);
                        // VUID-CullPrimitiveEXT-CullPrimitiveEXT-07038: must also carry PerPrimitiveEXT.
                        self.spv.dec(v, DEC_PER_PRIMITIVE_EXT, &[]);
                        self.out_cull_prim_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if is_pid {
                    if self.out_prim_id_var.is_none() {
                        let arr_ty = self.array_type(self.t_u32, max_prims);
                        let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
                        self.spv.dec(v, DEC_PER_PRIMITIVE_EXT, &[]);
                        self.out_prim_id_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if is_layer {
                    if self.out_prim_layer_var.is_none() {
                        self.spv.cap(CAP_SHADER_LAYER);
                        let arr_ty = self.array_type(self.t_i32, max_prims);
                        let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_LAYER]);
                        self.spv.dec(v, DEC_PER_PRIMITIVE_EXT, &[]);
                        self.out_prim_layer_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if is_vp {
                    if self.out_prim_viewport_index_var.is_none() {
                        self.spv.cap(CAP_SHADER_VIEWPORT_INDEX);
                        let arr_ty = self.array_type(self.t_i32, max_prims);
                        let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_VIEWPORT_INDEX]);
                        self.spv.dec(v, DEC_PER_PRIMITIVE_EXT, &[]);
                        self.out_prim_viewport_index_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if is_vrs {
                    if self.out_prim_shading_rate_var.is_none() {
                        self.spv.cap(CAP_FRAGMENT_SHADING_RATE_KHR);
                        self.spv.ext("SPV_KHR_fragment_shading_rate");
                        let arr_ty = self.array_type(self.t_i32, max_prims);
                        let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_OUTPUT],
                        );
                        self.spv
                            .dec(v, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_SHADING_RATE_KHR]);
                        self.spv.dec(v, DEC_PER_PRIMITIVE_EXT, &[]);
                        self.out_prim_shading_rate_var = Some(v);
                        iface_vars.push(v);
                    }
                } else {
                    let loc = if prim_collides {
                        let assigned = next_prim_loc;
                        next_prim_loc = next_prim_loc.saturating_add(prim_out.rows.max(1));
                        assigned
                    } else {
                        prim_out.start_row
                    };
                    self.prim_loc_map.insert(prim_out.sig_id, loc);
                    for r in 0..prim_out.rows.max(1) {
                        let rloc = loc.saturating_add(r);
                        if created_prim_locs.insert(rloc) {
                            let arr_ty = self.array_type(self.t_v4f32, max_prims);
                            let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                            let v = self.spv.alloc();
                            SpvEmitter::inst(
                                &mut self.spv.types_globals,
                                OP_VARIABLE,
                                &[ptr_ty, v, SC_OUTPUT],
                            );
                            self.spv.dec(v, DEC_LOCATION, &[rloc]);
                            self.spv.dec(v, DEC_PER_PRIMITIVE_EXT, &[]);
                            if matches!(prim_out.comp_type, 1 | 2) {
                                self.spv.dec(v, DEC_FLAT, &[]);
                            }
                            self.out_prim_loc_vars.insert(rloc, v);
                            iface_vars.push(v);
                        }
                    }
                }
            }
            let (idx_elem_ty, idx_builtin) = match ms.output_topology {
                1 => (self.t_v2u32, BUILTIN_PRIMITIVE_LINE_INDICES_EXT),
                3 => (self.t_u32, BUILTIN_PRIMITIVE_POINT_INDICES_EXT),
                _ => (self.t_v3u32, BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT),
            };
            let idx_arr_ty = self.array_type(idx_elem_ty, max_prims);
            let idx_ptr_ty = self.ptr_type(SC_OUTPUT, idx_arr_ty);
            let idx_var = self.spv.alloc();
            SpvEmitter::inst(
                &mut self.spv.types_globals,
                OP_VARIABLE,
                &[idx_ptr_ty, idx_var, SC_OUTPUT],
            );
            self.spv.dec(idx_var, DEC_BUILTIN, &[idx_builtin]);
            self.out_prim_indices_var = Some(idx_var);
            iface_vars.push(idx_var);
        } else {
            let mut created_out_locs = BTreeSet::new();
            for outp in &self.module.outputs {
                let is_pos = outp.sys_val_kind == 1
                    || outp.semantic_name.eq_ignore_ascii_case("SV_POSITION");
                let is_depth_eq =
                    outp.sys_val_kind == 65 || outp.semantic_name.eq_ignore_ascii_case("SV_DEPTH");
                let is_depth_ge = outp.sys_val_kind == 67
                    || outp
                        .semantic_name
                        .eq_ignore_ascii_case("SV_DEPTHGREATEREQUAL");
                let is_depth_le = outp.sys_val_kind == 68
                    || outp.semantic_name.eq_ignore_ascii_case("SV_DEPTHLESSEQUAL");
                let is_depth = is_depth_eq || is_depth_ge || is_depth_le;
                let is_coverage_out = outp.sys_val_kind == 66
                    || outp.semantic_name.eq_ignore_ascii_case("SV_COVERAGE");
                let is_stencil_out = outp.sys_val_kind == 69
                    || outp.semantic_name.eq_ignore_ascii_case("SV_STENCILREF");
                let is_layer_out = outp.sys_val_kind == 4
                    || outp
                        .semantic_name
                        .eq_ignore_ascii_case("SV_RENDERTARGETARRAYINDEX");
                let is_vp_out = outp.sys_val_kind == 5
                    || outp
                        .semantic_name
                        .eq_ignore_ascii_case("SV_VIEWPORTARRAYINDEX");
                let is_prim_id_out = outp.sys_val_kind == 7
                    || outp.semantic_name.eq_ignore_ascii_case("SV_PRIMITIVEID");
                let is_clip_out = outp.sys_val_kind == 2
                    || outp.semantic_name.eq_ignore_ascii_case("SV_CLIPDISTANCE");
                let is_cull_out = outp.sys_val_kind == 3
                    || outp.semantic_name.eq_ignore_ascii_case("SV_CULLDISTANCE");
                let is_vrs_out = outp.sys_val_kind == 24
                    || outp.semantic_name.eq_ignore_ascii_case("SV_SHADINGRATE");
                if is_hs && is_pos {
                    if self.hs_out_pos_arr_var.is_none() {
                        let t_per_vtx = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_TYPE_STRUCT,
                            &[t_per_vtx, self.t_v4f32],
                        );
                        self.spv.dec(t_per_vtx, DEC_BLOCK, &[]);
                        self.spv
                            .member_dec(t_per_vtx, 0, DEC_BUILTIN, &[BUILTIN_POSITION]);
                        let arr_ty = self.array_type(t_per_vtx, self.out_cp_arr_len);
                        let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_ty, v, SC_OUTPUT],
                        );
                        self.hs_out_pos_arr_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if is_hs && is_clip_out {
                    let off = self.out_clip_dist_count;
                    self.out_clip_dist_offsets.insert(outp.sig_id, off);
                    let elems = outp.rows.max(1).saturating_mul(outp.cols.max(1));
                    self.out_clip_dist_count =
                        self.out_clip_dist_count.saturating_add(elems).min(8);
                } else if is_hs && is_cull_out {
                    let off = self.out_cull_dist_count;
                    self.out_cull_dist_offsets.insert(outp.sig_id, off);
                    let elems = outp.rows.max(1).saturating_mul(outp.cols.max(1));
                    self.out_cull_dist_count =
                        self.out_cull_dist_count.saturating_add(elems).min(8);
                } else if is_hs && created_out_locs.insert(outp.start_row) {
                    let arr_ty = self.array_type(self.t_v4f32, self.out_cp_arr_len);
                    let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                    let v = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_ty, v, SC_OUTPUT],
                    );
                    self.spv.dec(v, DEC_LOCATION, &[outp.start_row]);
                    self.out_loc_vars.insert(outp.start_row, v);
                    iface_vars.push(v);
                } else if matches!(
                    self.module.stage,
                    ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
                ) && is_pos
                {
                    if self.out_pos_var.is_none() {
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_out_v4f32, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_POSITION]);
                        self.spv.dec(v, DEC_INVARIANT, &[]);
                        self.out_pos_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if self.module.stage == ShaderStage::Fragment && is_depth {
                    if is_depth_ge {
                        self.depth_out_mode = 2;
                    } else if is_depth_le {
                        self.depth_out_mode = 3;
                    } else if self.depth_out_mode == 0 {
                        self.depth_out_mode = 1;
                    }
                    if self.out_depth_var.is_none() {
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_out_f32, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_FRAG_DEPTH]);
                        self.out_depth_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if self.module.stage == ShaderStage::Fragment
                    && (is_coverage_out || is_stencil_out)
                {
                    // Declared as `out_sample_mask` / `out_stencil_ref` above.
                } else if matches!(
                    self.module.stage,
                    ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
                ) && is_layer_out
                {
                    if self.out_layer_var.is_none() {
                        if matches!(self.module.stage, ShaderStage::Vertex | ShaderStage::Domain) {
                            self.spv.cap(CAP_SHADER_LAYER);
                            self.spv.cap(CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT);
                            self.spv.ext("SPV_EXT_shader_viewport_index_layer");
                        } else {
                            self.spv.cap(CAP_GEOMETRY);
                        }
                        let ptr_out_i32 = self.ptr_type(SC_OUTPUT, self.t_i32);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_out_i32, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_LAYER]);
                        self.out_layer_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if matches!(
                    self.module.stage,
                    ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
                ) && is_vp_out
                {
                    if self.out_viewport_index_var.is_none() {
                        if matches!(self.module.stage, ShaderStage::Vertex | ShaderStage::Domain) {
                            self.spv.cap(CAP_SHADER_VIEWPORT_INDEX);
                            self.spv.cap(CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT);
                            self.spv.ext("SPV_EXT_shader_viewport_index_layer");
                        } else {
                            self.spv.cap(CAP_MULTI_VIEWPORT);
                        }
                        let ptr_out_i32 = self.ptr_type(SC_OUTPUT, self.t_i32);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_out_i32, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_VIEWPORT_INDEX]);
                        self.out_viewport_index_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if self.module.stage == ShaderStage::Geometry && is_prim_id_out {
                    if self.out_gs_prim_id_var.is_none() {
                        let ptr_out_i32 = self.ptr_type(SC_OUTPUT, self.t_i32);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_out_i32, v, SC_OUTPUT],
                        );
                        self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_ID]);
                        self.out_gs_prim_id_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if matches!(
                    self.module.stage,
                    ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
                ) && is_vrs_out
                {
                    if self.out_prim_shading_rate_var.is_none() {
                        self.spv.cap(CAP_FRAGMENT_SHADING_RATE_KHR);
                        self.spv.ext("SPV_KHR_fragment_shading_rate");
                        let ptr_out_i32 = self.ptr_type(SC_OUTPUT, self.t_i32);
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_out_i32, v, SC_OUTPUT],
                        );
                        self.spv
                            .dec(v, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_SHADING_RATE_KHR]);
                        self.out_prim_shading_rate_var = Some(v);
                        iface_vars.push(v);
                    }
                } else if matches!(
                    self.module.stage,
                    ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
                ) && is_clip_out
                {
                    let off = self.out_clip_dist_count;
                    self.out_clip_dist_offsets.insert(outp.sig_id, off);
                    let elems = outp.rows.max(1).saturating_mul(outp.cols.max(1));
                    self.out_clip_dist_count =
                        self.out_clip_dist_count.saturating_add(elems).min(8);
                } else if matches!(
                    self.module.stage,
                    ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain
                ) && is_cull_out
                {
                    let off = self.out_cull_dist_count;
                    self.out_cull_dist_offsets.insert(outp.sig_id, off);
                    let elems = outp.rows.max(1).saturating_mul(outp.cols.max(1));
                    self.out_cull_dist_count =
                        self.out_cull_dist_count.saturating_add(elems).min(8);
                } else {
                    let loc_key = if self.gs_use_streams && outp.stream > 0 {
                        (outp.stream << 16) | (outp.start_row & 0xFFFF)
                    } else {
                        outp.start_row
                    };
                    if created_out_locs.insert(loc_key) {
                        let v = self.spv.alloc();
                        SpvEmitter::inst(
                            &mut self.spv.types_globals,
                            OP_VARIABLE,
                            &[ptr_out_v4f32, v, SC_OUTPUT],
                        );
                        if self.module.stage == ShaderStage::Fragment
                            && self.lower_options.dual_source_blending
                        {
                            let has_row0 = self.module.outputs.iter().any(|o| o.start_row == 0);
                            if outp.start_row == 0 {
                                self.spv.dec(v, DEC_LOCATION, &[0]);
                                self.spv.dec(v, DEC_INDEX, &[0]);
                            } else if outp.start_row == 1 && has_row0 {
                                self.spv.dec(v, DEC_LOCATION, &[0]);
                                self.spv.dec(v, DEC_INDEX, &[1]);
                            } else {
                                self.spv.dec(v, DEC_LOCATION, &[outp.start_row]);
                            }
                        } else {
                            self.spv.dec(v, DEC_LOCATION, &[outp.start_row]);
                        }
                        if self.gs_use_streams && outp.stream > 0 {
                            self.spv.dec(v, DEC_STREAM, &[outp.stream]);
                        }
                        self.out_loc_vars.insert(loc_key, v);
                        iface_vars.push(v);
                    }
                }
            }
            if self.out_clip_dist_count > 0 && self.out_clip_dist_var.is_none() {
                self.spv.cap(CAP_CLIP_DISTANCE);
                let arr_ty = self.array_type(self.t_f32, self.out_clip_dist_count);
                let v = self.spv.alloc();
                if is_hs {
                    let t_blk = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_TYPE_STRUCT,
                        &[t_blk, arr_ty],
                    );
                    self.spv.dec(t_blk, DEC_BLOCK, &[]);
                    self.spv
                        .member_dec(t_blk, 0, DEC_BUILTIN, &[BUILTIN_CLIP_DISTANCE]);
                    let outer_arr = self.array_type(t_blk, self.out_cp_arr_len);
                    let ptr_ty = self.ptr_type(SC_OUTPUT, outer_arr);
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_ty, v, SC_OUTPUT],
                    );
                } else {
                    let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_ty, v, SC_OUTPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_CLIP_DISTANCE]);
                }
                self.out_clip_dist_var = Some(v);
                iface_vars.push(v);
            }
            if self.out_cull_dist_count > 0 && self.out_cull_dist_var.is_none() {
                self.spv.cap(CAP_CULL_DISTANCE);
                let arr_ty = self.array_type(self.t_f32, self.out_cull_dist_count);
                let v = self.spv.alloc();
                if is_hs {
                    let t_blk = self.spv.alloc();
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_TYPE_STRUCT,
                        &[t_blk, arr_ty],
                    );
                    self.spv.dec(t_blk, DEC_BLOCK, &[]);
                    self.spv
                        .member_dec(t_blk, 0, DEC_BUILTIN, &[BUILTIN_CULL_DISTANCE]);
                    let outer_arr = self.array_type(t_blk, self.out_cp_arr_len);
                    let ptr_ty = self.ptr_type(SC_OUTPUT, outer_arr);
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_ty, v, SC_OUTPUT],
                    );
                } else {
                    let ptr_ty = self.ptr_type(SC_OUTPUT, arr_ty);
                    SpvEmitter::inst(
                        &mut self.spv.types_globals,
                        OP_VARIABLE,
                        &[ptr_ty, v, SC_OUTPUT],
                    );
                    self.spv.dec(v, DEC_BUILTIN, &[BUILTIN_CULL_DISTANCE]);
                }
                self.out_cull_dist_var = Some(v);
                iface_vars.push(v);
            }

            // Ensure at least output 0 exists if Fragment/Vertex stores outputs without explicit signature metadata
            if self.module.stage == ShaderStage::Fragment && self.out_loc_vars.is_empty() {
                let v = self.spv.alloc();
                SpvEmitter::inst(
                    &mut self.spv.types_globals,
                    OP_VARIABLE,
                    &[ptr_out_v4f32, v, SC_OUTPUT],
                );
                self.spv.dec(v, DEC_LOCATION, &[0]);
                self.out_loc_vars.insert(0, v);
                iface_vars.push(v);
            }
        }

        let task_payload_alloca_ids =
            if self.module.stage == ShaderStage::Amplification && !promoted_task_payload_global {
                task_payload_globals
            } else {
                BTreeSet::new()
            };
        Ok(DxilInterfaceSetup {
            iface_vars,
            payload_alloca_ids,
            callable_data_alloca_ids,
            task_payload_alloca_ids,
        })
    }
}
