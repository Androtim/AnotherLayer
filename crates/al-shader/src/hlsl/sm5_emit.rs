//! Low-level SM5.0 (`SHEX`) token and operand encoder generating valid DXBC bytecode
//! compatible with `dxbc.rs` and `sm5_spirv.rs`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Reg {
    Temp = 0,
    Input = 1,
    Output = 2,
    Immediate32 = 4,
    Sampler = 6,
    Resource = 7,
    ConstantBuffer = 8,
    InputPrimitiveId = 11,
    OutputDepth = 12,
    Null = 13,
    Rasterizer = 14,
    OutputCoverageMask = 15,
    OutputControlPointId = 22,
    InputControlPoint = 25,
    OutputControlPoint = 26,
    InputPatchConstant = 27,
    InputDomainPoint = 28,
    Uav = 30,
    Tgsm = 31,
    ThreadId = 32,
    ThreadGroupId = 33,
    ThreadIdInGroup = 34,
    InputCoverageMask = 35,
    ThreadIdInGroupFlattened = 36,
    GsInstanceId = 37,
    OutputDepthGE = 38,
    OutputDepthLE = 39,
    OutputStencilRef = 41,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Op {
    pub reg: Reg,
    pub num_components: u8, // 0, 1, 4
    pub sel_mode: u8,       // 0 = mask, 1 = swizzle
    pub mask: u8,
    pub swizzle: [u8; 4],
    pub indices: [u32; 3],
    pub index_dim: u8,
    pub imm32: [u32; 4],
    pub neg: bool,
    pub abs: bool,
    pub rel_index: Option<(u32, u8)>,
    pub rel_dim: Option<u8>,
}

impl Op {
    pub const fn dst_r(idx: u32, mask: u8) -> Self {
        Self {
            reg: Reg::Temp,
            num_components: 4,
            sel_mode: 0,
            mask,
            swizzle: [0, 1, 2, 3],
            indices: [idx, 0, 0],
            index_dim: 1,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn src_r(idx: u32, swizzle: [u8; 4]) -> Self {
        Self {
            reg: Reg::Temp,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [idx, 0, 0],
            index_dim: 1,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn dst_o(idx: u32, mask: u8) -> Self {
        Self {
            reg: Reg::Output,
            num_components: 4,
            sel_mode: 0,
            mask,
            swizzle: [0, 1, 2, 3],
            indices: [idx, 0, 0],
            index_dim: 1,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn dst_o_depth() -> Self {
        Self {
            reg: Reg::OutputDepth,
            num_components: 1,
            sel_mode: 0,
            mask: 0x1,
            swizzle: [0, 0, 0, 0],
            indices: [0, 0, 0],
            index_dim: 0,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn dst_o_depth_ge() -> Self {
        Self {
            reg: Reg::OutputDepthGE,
            num_components: 1,
            sel_mode: 0,
            mask: 0x1,
            swizzle: [0, 0, 0, 0],
            indices: [0, 0, 0],
            index_dim: 0,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn dst_o_depth_le() -> Self {
        Self {
            reg: Reg::OutputDepthLE,
            num_components: 1,
            sel_mode: 0,
            mask: 0x1,
            swizzle: [0, 0, 0, 0],
            indices: [0, 0, 0],
            index_dim: 0,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn dst_o_mask() -> Self {
        Self {
            reg: Reg::OutputCoverageMask,
            num_components: 1,
            sel_mode: 0,
            mask: 0x1,
            swizzle: [0, 0, 0, 0],
            indices: [0, 0, 0],
            index_dim: 0,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn dst_o_stencil_ref() -> Self {
        Self {
            reg: Reg::OutputStencilRef,
            num_components: 1,
            sel_mode: 0,
            mask: 0x1,
            swizzle: [0, 0, 0, 0],
            indices: [0, 0, 0],
            index_dim: 0,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn src_v_coverage() -> Self {
        Self {
            reg: Reg::InputCoverageMask,
            num_components: 1,
            sel_mode: 0,
            mask: 0x1,
            swizzle: [0, 0, 0, 0],
            indices: [0, 0, 0],
            index_dim: 0,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn src_v(idx: u32, swizzle: [u8; 4]) -> Self {
        Self {
            reg: Reg::Input,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [idx, 0, 0],
            index_dim: 1,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn dcl_v(idx: u32, mask: u8) -> Self {
        Self {
            reg: Reg::Input,
            num_components: 4,
            sel_mode: 0,
            mask,
            swizzle: [0, 1, 2, 3],
            indices: [idx, 0, 0],
            index_dim: 1,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn dcl_v2d(reg: Reg, dim0: u32, dim1: u32, mask: u8) -> Self {
        Self {
            reg,
            num_components: 4,
            sel_mode: 0,
            mask,
            swizzle: [0, 1, 2, 3],
            indices: [dim0, dim1, 0],
            index_dim: 2,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn src_v2d(reg: Reg, dim0: u32, dim1: u32, swizzle: [u8; 4]) -> Self {
        Self {
            reg,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [dim0, dim1, 0],
            index_dim: 2,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn dcl_vpc(reg_idx: u32, mask: u8) -> Self {
        Self {
            reg: Reg::InputPatchConstant,
            num_components: 4,
            sel_mode: 0,
            mask,
            swizzle: [0, 1, 2, 3],
            indices: [reg_idx, 0, 0],
            index_dim: 1,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn src_vpc(reg_idx: u32, swizzle: [u8; 4]) -> Self {
        Self {
            reg: Reg::InputPatchConstant,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [reg_idx, 0, 0],
            index_dim: 1,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn scalar_sys(reg: Reg) -> Self {
        Self {
            reg,
            num_components: 1,
            sel_mode: 0,
            mask: 0x1,
            swizzle: [0, 0, 0, 0],
            indices: [0, 0, 0],
            index_dim: 0,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn dcl_domain_point(mask: u8) -> Self {
        Self {
            reg: Reg::InputDomainPoint,
            num_components: 4,
            sel_mode: 0,
            mask,
            swizzle: [0, 1, 2, 3],
            indices: [0, 0, 0],
            index_dim: 0,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn src_domain_point(swizzle: [u8; 4]) -> Self {
        Self {
            reg: Reg::InputDomainPoint,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [0, 0, 0],
            index_dim: 0,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn src_cb(slot: u32, vec_idx: u32, swizzle: [u8; 4]) -> Self {
        Self {
            reg: Reg::ConstantBuffer,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [slot, vec_idx, 0],
            index_dim: 2,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn src_cb_sm51(sym_id: u32, slot: u32, vec_idx: u32, swizzle: [u8; 4]) -> Self {
        Self {
            reg: Reg::ConstantBuffer,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [sym_id, slot, vec_idx],
            index_dim: 3,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn src_cb_sm51_arr_rel(
        sym_id: u32,
        slot: u32,
        vec_idx: u32,
        rel_reg: u32,
        rel_comp: u8,
        swizzle: [u8; 4],
    ) -> Self {
        Self {
            reg: Reg::ConstantBuffer,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [sym_id, slot, vec_idx],
            index_dim: 3,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: Some((rel_reg, rel_comp)),
            rel_dim: Some(1),
        }
    }

    pub const fn imm1(v: u32) -> Self {
        Self {
            reg: Reg::Immediate32,
            num_components: 1,
            sel_mode: 0,
            mask: 0xF,
            swizzle: [0, 0, 0, 0],
            indices: [0, 0, 0],
            index_dim: 0,
            imm32: [v, v, v, v],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn imm4(vals: [u32; 4]) -> Self {
        Self {
            reg: Reg::Immediate32,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle: [0, 1, 2, 3],
            indices: [0, 0, 0],
            index_dim: 0,
            imm32: vals,
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub fn imm_f(v: f32) -> Self {
        Self::imm1(v.to_bits())
    }

    pub const fn null() -> Self {
        Self {
            reg: Reg::Null,
            num_components: 0,
            sel_mode: 0,
            mask: 0,
            swizzle: [0; 4],
            indices: [0, 0, 0],
            index_dim: 0,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn rasterizer() -> Self {
        Self {
            reg: Reg::Rasterizer,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle: [0, 1, 2, 3],
            indices: [0, 0, 0],
            index_dim: 0,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn res_t(slot: u32, swizzle: [u8; 4]) -> Self {
        Self {
            reg: Reg::Resource,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [slot, 0, 0],
            index_dim: 1,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn res_t_sm51(sym_id: u32, slot: u32, swizzle: [u8; 4]) -> Self {
        Self {
            reg: Reg::Resource,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [sym_id, slot, 0],
            index_dim: 2,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn res_t_sm51_rel(
        sym_id: u32,
        slot: u32,
        swizzle: [u8; 4],
        rel_reg: u32,
        comp: u8,
    ) -> Self {
        Self {
            reg: Reg::Resource,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [sym_id, slot, 0],
            index_dim: 2,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: Some((rel_reg, comp)),
            rel_dim: None,
        }
    }

    pub const fn res_u_src(slot: u32, swizzle: [u8; 4]) -> Self {
        Self {
            reg: Reg::Uav,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [slot, 0, 0],
            index_dim: 1,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn res_u_src_sm51(sym_id: u32, slot: u32, swizzle: [u8; 4]) -> Self {
        Self {
            reg: Reg::Uav,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [sym_id, slot, 0],
            index_dim: 2,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn res_u_src_sm51_rel(
        sym_id: u32,
        slot: u32,
        swizzle: [u8; 4],
        rel_reg: u32,
        comp: u8,
    ) -> Self {
        Self {
            reg: Reg::Uav,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [sym_id, slot, 0],
            index_dim: 2,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: Some((rel_reg, comp)),
            rel_dim: None,
        }
    }

    pub const fn res_u_dst(slot: u32, mask: u8) -> Self {
        Self {
            reg: Reg::Uav,
            num_components: 4,
            sel_mode: 0,
            mask,
            swizzle: [0, 1, 2, 3],
            indices: [slot, 0, 0],
            index_dim: 1,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn res_u_dst_sm51(sym_id: u32, slot: u32, mask: u8) -> Self {
        Self {
            reg: Reg::Uav,
            num_components: 4,
            sel_mode: 0,
            mask,
            swizzle: [0, 1, 2, 3],
            indices: [sym_id, slot, 0],
            index_dim: 2,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn res_u_dst_sm51_rel(
        sym_id: u32,
        slot: u32,
        mask: u8,
        rel_reg: u32,
        comp: u8,
    ) -> Self {
        Self {
            reg: Reg::Uav,
            num_components: 4,
            sel_mode: 0,
            mask,
            swizzle: [0, 1, 2, 3],
            indices: [sym_id, slot, 0],
            index_dim: 2,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: Some((rel_reg, comp)),
            rel_dim: None,
        }
    }

    pub const fn res_g_src(slot: u32, swizzle: [u8; 4]) -> Self {
        Self {
            reg: Reg::Tgsm,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle,
            indices: [slot, 0, 0],
            index_dim: 1,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn res_g_dst(slot: u32, mask: u8) -> Self {
        Self {
            reg: Reg::Tgsm,
            num_components: 4,
            sel_mode: 0,
            mask,
            swizzle: [0, 1, 2, 3],
            indices: [slot, 0, 0],
            index_dim: 1,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn sampler(slot: u32) -> Self {
        Self {
            reg: Reg::Sampler,
            num_components: 0,
            sel_mode: 0,
            mask: 0,
            swizzle: [0; 4],
            indices: [slot, 0, 0],
            index_dim: 1,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn sampler_sm51(sym_id: u32, slot: u32) -> Self {
        Self {
            reg: Reg::Sampler,
            num_components: 0,
            sel_mode: 0,
            mask: 0,
            swizzle: [0; 4],
            indices: [sym_id, slot, 0],
            index_dim: 2,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn sampler_sm51_rel(sym_id: u32, slot: u32, rel_reg: u32, comp: u8) -> Self {
        Self {
            reg: Reg::Sampler,
            num_components: 0,
            sel_mode: 0,
            mask: 0,
            swizzle: [0; 4],
            indices: [sym_id, slot, 0],
            index_dim: 2,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: Some((rel_reg, comp)),
            rel_dim: None,
        }
    }

    pub const fn sm51_decl_range(reg: Reg, sym_id: u32, lo: u32, hi: u32) -> Self {
        Self {
            reg,
            num_components: 4,
            sel_mode: 1,
            mask: 0xF,
            swizzle: [0, 1, 2, 3],
            indices: [sym_id, lo, hi],
            index_dim: 3,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn sys_compute(reg: Reg, swizzle: [u8; 4]) -> Self {
        let is_scalar = matches!(reg, Reg::ThreadIdInGroupFlattened);
        Self {
            reg,
            num_components: if is_scalar { 1 } else { 4 },
            sel_mode: if is_scalar { 0 } else { 1 },
            mask: 0xF,
            swizzle,
            indices: [0, 0, 0],
            index_dim: 0,
            imm32: [0; 4],
            neg: false,
            abs: false,
            rel_index: None,
            rel_dim: None,
        }
    }

    pub const fn with_neg(mut self) -> Self {
        self.neg = !self.neg;
        self
    }

    pub const fn with_abs(mut self) -> Self {
        self.abs = true;
        self.neg = false;
        self
    }

    #[allow(dead_code)]
    pub const fn with_swizzle(mut self, swizzle: [u8; 4]) -> Self {
        self.swizzle = swizzle;
        self.sel_mode = 1;
        self
    }

    pub fn encode(&self, out: &mut Vec<u32>) {
        let nc = match self.num_components {
            0 => 0u32,
            1 => 1u32,
            _ => 2u32,
        };
        let sel_part = if self.num_components == 4 {
            match self.sel_mode {
                0 => (u32::from(self.mask) & 0xF) << 4,
                1 => {
                    let s = (u32::from(self.swizzle[0]) & 3)
                        | ((u32::from(self.swizzle[1]) & 3) << 2)
                        | ((u32::from(self.swizzle[2]) & 3) << 4)
                        | ((u32::from(self.swizzle[3]) & 3) << 6);
                    (1 << 2) | (s << 4)
                }
                _ => 0,
            }
        } else {
            0
        };
        let ext = self.neg || self.abs;
        let rel_target_dim = if self.rel_index.is_some() && self.index_dim > 0 {
            Some(self.rel_dim.unwrap_or(self.index_dim - 1))
        } else {
            None
        };
        let rel_bits = if let Some(d) = rel_target_dim {
            3u32 << (22 + u32::from(d) * 3)
        } else {
            0
        };
        let tok = nc
            | sel_part
            | (u32::from(self.reg as u8) << 12)
            | (u32::from(self.index_dim) << 20)
            | rel_bits
            | (if ext { 1u32 << 31 } else { 0 });
        out.push(tok);
        if ext {
            let mut mods = 0u32;
            if self.neg {
                mods |= 0x1;
            }
            if self.abs {
                mods |= 0x2;
            }
            out.push(1 | (mods << 6));
        }
        for dim in 0..usize::from(self.index_dim) {
            out.push(self.indices[dim]);
            if rel_target_dim == Some(dim as u8) {
                if let Some((rel_reg, comp)) = self.rel_index {
                    let c = comp & 3;
                    Self::src_r(rel_reg, [c, c, c, c]).encode(out);
                }
            }
        }
        if self.reg == Reg::Immediate32 {
            let cnt = usize::from(self.num_components.max(1));
            for &imm in self.imm32.iter().take(cnt) {
                out.push(imm);
            }
        }
    }
}

pub(crate) struct Sm5Builder {
    pub is_sm51: bool,
    pub global_flags: u32,
    pub decls: Vec<u32>,
    pub body: Vec<u32>,
}

impl Sm5Builder {
    pub fn new() -> Self {
        Self {
            is_sm51: false,
            global_flags: 0x0800, // D3D10_SB_GLOBAL_FLAG_REFACTORING_ALLOWED
            decls: Vec::new(),
            body: Vec::new(),
        }
    }

    pub fn emit_decl_words(&mut self, op_base: u32, ops: &[Op], scalars: &[u32]) {
        let mut buf = vec![0u32];
        for o in ops {
            o.encode(&mut buf);
        }
        buf.extend_from_slice(scalars);
        let len = buf.len() as u32;
        buf[0] = op_base | (len << 24);
        self.decls.extend_from_slice(&buf);
    }

    pub fn emit_body(&mut self, raw_op: u16, saturate: bool, test_nz: bool, ops: &[Op]) {
        self.emit_body_ext(raw_op, 0, saturate, test_nz, None, ops);
    }

    /// Emits a body instruction with optional opcode control bits (bits `[11..23]`)
    /// and optional `aoffimmi(u, v, w)` extended opcode token.
    pub fn emit_body_ext(
        &mut self,
        raw_op: u16,
        ctrl_bits: u32,
        saturate: bool,
        test_nz: bool,
        aoffimmi: Option<[i32; 3]>,
        ops: &[Op],
    ) {
        let mut buf = vec![0u32];
        let ext_tok = aoffimmi.map(|[u, v, w]| {
            let enc = |c: i32| ((c.clamp(-8, 7)) as u32) & 0xF;
            1u32 | (enc(u) << 9) | (enc(v) << 13) | (enc(w) << 17)
        });
        if let Some(et) = ext_tok {
            buf.push(et);
        }
        for o in ops {
            o.encode(&mut buf);
        }
        let len = buf.len() as u32;
        let mut op_tok = u32::from(raw_op) | (ctrl_bits & 0x00FF_F800) | (len << 24);
        if saturate {
            op_tok |= 1 << 13;
        }
        if test_nz {
            op_tok |= 1 << 18;
        }
        if ext_tok.is_some() {
            op_tok |= 1 << 31;
        }
        buf[0] = op_tok;
        self.body.extend_from_slice(&buf);
    }

    // Spec: d3d11TokenizedProgramFormat.hpp `D3D11_SB_OPCODE_SYNC = 0xBE`
    pub fn emit_sync(&mut self, flags: u32) {
        self.body.push(0x0100_00BE | (flags & 0x00FF_F800));
    }

    pub fn finish_shex(self, program_type: u16, num_temps: u32) -> Vec<u8> {
        let mut words = Vec::with_capacity(2 + self.decls.len() + self.body.len() + 4);
        let ver = if self.is_sm51 { 0x0051 } else { 0x0050 };
        words.push((u32::from(program_type) << 16) | ver);
        words.push(0); // length placeholder
        words.push(0x0100_006A | (self.global_flags & 0x00FF_F800)); // dcl_globalFlags
        words.extend_from_slice(&self.decls);
        if num_temps > 0 {
            words.push(0x0200_0068);
            words.push(num_temps);
        }
        words.extend_from_slice(&self.body);
        words[1] = words.len() as u32;
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }
}

// SM5 opcode constants matching dxbc.rs
pub(crate) const OP_ADD: u16 = 0x00;
pub(crate) const OP_AND: u16 = 0x01;
pub(crate) const OP_BREAK: u16 = 0x02;
pub(crate) const OP_BREAKC: u16 = 0x03;
pub(crate) const OP_CASE: u16 = 0x06;
pub(crate) const OP_CONTINUE: u16 = 0x07;
#[allow(dead_code)]
pub(crate) const OP_CONTINUEC: u16 = 0x08;
pub(crate) const OP_CUT: u16 = 0x09;
pub(crate) const OP_DEFAULT: u16 = 0x0A;
pub(crate) const OP_DISCARD: u16 = 0x0D;
pub(crate) const OP_DIV: u16 = 0x0E;
pub(crate) const OP_DP2: u16 = 0x0F;
pub(crate) const OP_DP3: u16 = 0x10;
pub(crate) const OP_DP4: u16 = 0x11;
pub(crate) const OP_ELSE: u16 = 0x12;
pub(crate) const OP_EMIT: u16 = 0x13;
// Spec: d3d10TokenizedProgramFormat.hpp (`D3D10_SB_OPCODE_EQ = 0x18`)
pub(crate) const OP_EQ: u16 = 0x18;
pub(crate) const OP_ENDIF: u16 = 0x15;
pub(crate) const OP_ENDLOOP: u16 = 0x16;
pub(crate) const OP_ENDSWITCH: u16 = 0x17;
pub(crate) const OP_EXP: u16 = 0x19;
pub(crate) const OP_FRC: u16 = 0x1A;
pub(crate) const OP_FTOI: u16 = 0x1B;
pub(crate) const OP_FTOU: u16 = 0x1C;
pub(crate) const OP_GE: u16 = 0x1D;
pub(crate) const OP_IADD: u16 = 0x1E;
pub(crate) const OP_IF: u16 = 0x1F;
pub(crate) const OP_IEQ: u16 = 0x20;
pub(crate) const OP_IGE: u16 = 0x21;
pub(crate) const OP_ILT: u16 = 0x22;
pub(crate) const OP_IMAD: u16 = 0x23;
pub(crate) const OP_IMAX: u16 = 0x24;
pub(crate) const OP_IMIN: u16 = 0x25;
pub(crate) const OP_IMUL: u16 = 0x26;
pub(crate) const OP_INE: u16 = 0x27;
pub(crate) const OP_INEG: u16 = 0x28;
pub(crate) const OP_ISHL: u16 = 0x29;
pub(crate) const OP_ISHR: u16 = 0x2A;
pub(crate) const OP_ITOF: u16 = 0x2B;
pub(crate) const OP_LD_MS: u16 = 0x2E;
pub(crate) const OP_LOG: u16 = 0x2F;
pub(crate) const OP_LOOP: u16 = 0x30;
pub(crate) const OP_LT: u16 = 0x31;
pub(crate) const OP_MAD: u16 = 0x32;
pub(crate) const OP_MIN: u16 = 0x33;
pub(crate) const OP_MAX: u16 = 0x34;
pub(crate) const OP_MOV: u16 = 0x36;
pub(crate) const OP_MOVC: u16 = 0x37;
pub(crate) const OP_MUL: u16 = 0x38;
pub(crate) const OP_NE: u16 = 0x39;
pub(crate) const OP_NOT: u16 = 0x3B;
pub(crate) const OP_OR: u16 = 0x3C;
pub(crate) const OP_RESINFO: u16 = 0x3D;
pub(crate) const OP_RET: u16 = 0x3E;
pub(crate) const OP_ROUND_NE: u16 = 0x40;
pub(crate) const OP_ROUND_NI: u16 = 0x41;
pub(crate) const OP_ROUND_PI: u16 = 0x42;
pub(crate) const OP_ROUND_Z: u16 = 0x43;
pub(crate) const OP_RSQ: u16 = 0x44;
pub(crate) const OP_SAMPLE: u16 = 0x45;
pub(crate) const OP_SAMPLE_C: u16 = 0x46;
pub(crate) const OP_SAMPLE_C_LZ: u16 = 0x47;
pub(crate) const OP_SAMPLE_L: u16 = 0x48;
pub(crate) const OP_SAMPLE_D: u16 = 0x49;
pub(crate) const OP_SAMPLE_B: u16 = 0x4A;
pub(crate) const OP_SQRT: u16 = 0x4B;
pub(crate) const OP_SWITCH: u16 = 0x4C;
pub(crate) const OP_SINCOS: u16 = 0x4D;
pub(crate) const OP_UDIV: u16 = 0x4E;
pub(crate) const OP_ULT: u16 = 0x4F;
pub(crate) const OP_UGE: u16 = 0x50;
pub(crate) const OP_UMUL: u16 = 0x51;
pub(crate) const OP_UMAD: u16 = 0x52;
pub(crate) const OP_UMAX: u16 = 0x53;
pub(crate) const OP_UMIN: u16 = 0x54;
pub(crate) const OP_USHR: u16 = 0x55;
pub(crate) const OP_UTOF: u16 = 0x56;
pub(crate) const OP_XOR: u16 = 0x57;
pub(crate) const OP_DCL_RESOURCE: u16 = 0x58;
pub(crate) const OP_DCL_CONSTANT_BUFFER: u16 = 0x59;
pub(crate) const OP_DCL_SAMPLER: u16 = 0x5A;
pub(crate) const OP_DCL_OUTPUT_TOPOLOGY: u16 = 0x5C;
pub(crate) const OP_DCL_INPUT_PRIMITIVE: u16 = 0x5D;
pub(crate) const OP_DCL_MAX_OUTPUT_VERTEX_COUNT: u16 = 0x5E;
pub(crate) const OP_DCL_INPUT: u16 = 0x5F;
pub(crate) const OP_DCL_INPUT_SGV: u16 = 0x60;
pub(crate) const OP_DCL_INPUT_SIV: u16 = 0x61;
pub(crate) const OP_DCL_INPUT_PS: u16 = 0x62;
pub(crate) const OP_DCL_INPUT_PS_SGV: u16 = 0x63;
pub(crate) const OP_DCL_INPUT_PS_SIV: u16 = 0x64;
pub(crate) const OP_DCL_OUTPUT: u16 = 0x65;
pub(crate) const OP_DCL_OUTPUT_SIV: u16 = 0x67;
pub(crate) const OP_LOD: u16 = 0x6C;
pub(crate) const OP_GATHER4: u16 = 0x6D;
pub(crate) const OP_SAMPLE_POS: u16 = 0x6E;
pub(crate) const OP_SAMPLE_INFO: u16 = 0x6F;
pub(crate) const OP_HS_DECLS: u16 = 0x71;
pub(crate) const OP_HS_CONTROL_POINT_PHASE: u16 = 0x72;
pub(crate) const OP_HS_FORK_PHASE: u16 = 0x73;
pub(crate) const OP_BUFINFO: u16 = 0x79;
pub(crate) const OP_DERIV_RTX_COARSE: u16 = 0x7A;
pub(crate) const OP_DERIV_RTX_FINE: u16 = 0x7B;
pub(crate) const OP_DERIV_RTY_COARSE: u16 = 0x7C;
pub(crate) const OP_DERIV_RTY_FINE: u16 = 0x7D;
pub(crate) const OP_GATHER4_C: u16 = 0x7E;
pub(crate) const OP_GATHER4_PO: u16 = 0x7F;
pub(crate) const OP_GATHER4_PO_C: u16 = 0x80;
pub(crate) const OP_RCP: u16 = 0x81;
pub(crate) const OP_F32TOF16: u16 = 0x82;
pub(crate) const OP_F16TOF32: u16 = 0x83;
pub(crate) const OP_UADDC: u16 = 0x84;
pub(crate) const OP_USUBB: u16 = 0x85;
pub(crate) const OP_COUNTBITS: u16 = 0x86;
pub(crate) const OP_FIRSTBIT_HI: u16 = 0x87;
pub(crate) const OP_FIRSTBIT_LO: u16 = 0x88;
pub(crate) const OP_FIRSTBIT_SHI: u16 = 0x89;
#[allow(dead_code)]
pub(crate) const OP_UBFE: u16 = 0x8A;
#[allow(dead_code)]
pub(crate) const OP_IBFE: u16 = 0x8B;
#[allow(dead_code)]
pub(crate) const OP_BFI: u16 = 0x8C;
pub(crate) const OP_BFREV: u16 = 0x8D;
pub(crate) const OP_DCL_INPUT_CONTROL_POINT_COUNT: u16 = 0x93;
pub(crate) const OP_DCL_OUTPUT_CONTROL_POINT_COUNT: u16 = 0x94;
pub(crate) const OP_DCL_TESS_DOMAIN: u16 = 0x95;
pub(crate) const OP_DCL_TESS_PARTITIONING: u16 = 0x96;
pub(crate) const OP_DCL_TESS_OUTPUT_PRIMITIVE: u16 = 0x97;
pub(crate) const OP_DCL_HS_MAX_TESSFACTOR: u16 = 0x98;
pub(crate) const OP_DCL_THREAD_GROUP: u16 = 0x9B;
pub(crate) const OP_DCL_UAV_TYPED: u16 = 0x9C;
pub(crate) const OP_DCL_UAV_RAW: u16 = 0x9D;
pub(crate) const OP_DCL_UAV_STRUCTURED: u16 = 0x9E;
pub(crate) const OP_DCL_TGSM_STRUCTURED: u16 = 0xA0;
pub(crate) const OP_DCL_RESOURCE_RAW: u16 = 0xA1;
pub(crate) const OP_DCL_RESOURCE_STRUCTURED: u16 = 0xA2;
pub(crate) const OP_LD_UAV_TYPED: u16 = 0xA3;
pub(crate) const OP_STORE_UAV_TYPED: u16 = 0xA4;
pub(crate) const OP_LD_RAW: u16 = 0xA5;
pub(crate) const OP_STORE_RAW: u16 = 0xA6;
pub(crate) const OP_LD_STRUCTURED: u16 = 0xA7;
pub(crate) const OP_STORE_STRUCTURED: u16 = 0xA8;
pub(crate) const OP_ATOMIC_AND: u16 = 0xA9;
pub(crate) const OP_ATOMIC_OR: u16 = 0xAA;
pub(crate) const OP_ATOMIC_XOR: u16 = 0xAB;
pub(crate) const OP_ATOMIC_CMP_STORE: u16 = 0xAC;
pub(crate) const OP_ATOMIC_IADD: u16 = 0xAD;
pub(crate) const OP_ATOMIC_IMAX: u16 = 0xAE;
pub(crate) const OP_ATOMIC_IMIN: u16 = 0xAF;
pub(crate) const OP_ATOMIC_UMAX: u16 = 0xB0;
pub(crate) const OP_ATOMIC_UMIN: u16 = 0xB1;
pub(crate) const OP_IMM_ATOMIC_ALLOC: u16 = 0xB2;
pub(crate) const OP_IMM_ATOMIC_CONSUME: u16 = 0xB3;
pub(crate) const OP_IMM_ATOMIC_IADD: u16 = 0xB4;
pub(crate) const OP_IMM_ATOMIC_AND: u16 = 0xB5;
pub(crate) const OP_IMM_ATOMIC_OR: u16 = 0xB6;
pub(crate) const OP_IMM_ATOMIC_XOR: u16 = 0xB7;
pub(crate) const OP_IMM_ATOMIC_EXCH: u16 = 0xB8;
pub(crate) const OP_IMM_ATOMIC_CMP_EXCH: u16 = 0xB9;
pub(crate) const OP_IMM_ATOMIC_IMAX: u16 = 0xBA;
pub(crate) const OP_IMM_ATOMIC_IMIN: u16 = 0xBB;
pub(crate) const OP_IMM_ATOMIC_UMAX: u16 = 0xBC;
pub(crate) const OP_IMM_ATOMIC_UMIN: u16 = 0xBD;
pub(crate) const OP_EVAL_SNAPPED: u16 = 0xCB;
pub(crate) const OP_EVAL_SAMPLE_INDEX: u16 = 0xCC;
pub(crate) const OP_EVAL_CENTROID: u16 = 0xCD;
pub(crate) const OP_DCL_GS_INSTANCE_COUNT: u16 = 0xCE;
// Internal SM5.1/6.x extension opcodes matching `dxbc.rs`.
pub(crate) const OP_WAVE_GET_LANE_COUNT: u16 = 0x300;
pub(crate) const OP_WAVE_GET_LANE_INDEX: u16 = 0x301;
pub(crate) const OP_WAVE_IS_FIRST_LANE: u16 = 0x302;
pub(crate) const OP_WAVE_ACTIVE_ALL_TRUE: u16 = 0x303;
pub(crate) const OP_WAVE_ACTIVE_ANY_TRUE: u16 = 0x304;
pub(crate) const OP_WAVE_ACTIVE_BALLOT: u16 = 0x305;
pub(crate) const OP_WAVE_ACTIVE_ISUM: u16 = 0x306;
pub(crate) const OP_WAVE_ACTIVE_FSUM: u16 = 0x307;
pub(crate) const OP_WAVE_ACTIVE_IMUL: u16 = 0x308;
pub(crate) const OP_WAVE_ACTIVE_FMUL: u16 = 0x309;
pub(crate) const OP_WAVE_ACTIVE_SMIN: u16 = 0x30A;
pub(crate) const OP_WAVE_ACTIVE_UMIN: u16 = 0x30B;
pub(crate) const OP_WAVE_ACTIVE_FMIN: u16 = 0x30C;
pub(crate) const OP_WAVE_ACTIVE_SMAX: u16 = 0x30D;
pub(crate) const OP_WAVE_ACTIVE_UMAX: u16 = 0x30E;
pub(crate) const OP_WAVE_ACTIVE_FMAX: u16 = 0x30F;
pub(crate) const OP_WAVE_ACTIVE_AND: u16 = 0x310;
pub(crate) const OP_WAVE_ACTIVE_OR: u16 = 0x311;
pub(crate) const OP_WAVE_ACTIVE_XOR: u16 = 0x312;
pub(crate) const OP_WAVE_PREFIX_ISUM: u16 = 0x313;
pub(crate) const OP_WAVE_PREFIX_FSUM: u16 = 0x314;
pub(crate) const OP_WAVE_PREFIX_COUNT_BITS: u16 = 0x315;
pub(crate) const OP_WAVE_READ_LANE_AT: u16 = 0x316;
pub(crate) const OP_WAVE_READ_LANE_FIRST: u16 = 0x317;
pub(crate) const OP_QUAD_READ_ACROSS_X: u16 = 0x318;
pub(crate) const OP_QUAD_READ_ACROSS_Y: u16 = 0x319;
pub(crate) const OP_QUAD_READ_ACROSS_DIAG: u16 = 0x31A;
pub(crate) const OP_QUAD_READ_LANE_AT: u16 = crate::dxbc::SM5_OP_QUAD_READ_LANE_AT;
pub(crate) const OP_WAVE_ACTIVE_ALL_EQUAL: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_ALL_EQUAL;
pub(crate) const OP_WAVE_ACTIVE_COUNT_BITS: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_COUNT_BITS;
pub(crate) const OP_WAVE_PREFIX_IMUL: u16 = crate::dxbc::SM5_OP_WAVE_PREFIX_IMUL;
pub(crate) const OP_WAVE_PREFIX_FMUL: u16 = crate::dxbc::SM5_OP_WAVE_PREFIX_FMUL;
pub(crate) const OP_WAVE_MULTI_PREFIX_ISUM: u16 = crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_ISUM;
pub(crate) const OP_WAVE_MULTI_PREFIX_FSUM: u16 = crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_FSUM;
pub(crate) const OP_WAVE_MULTI_PREFIX_IMUL: u16 = crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_IMUL;
pub(crate) const OP_WAVE_MULTI_PREFIX_FMUL: u16 = crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_FMUL;
pub(crate) const OP_WAVE_MULTI_PREFIX_AND: u16 = crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_AND;
pub(crate) const OP_WAVE_MULTI_PREFIX_OR: u16 = crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_OR;
pub(crate) const OP_WAVE_MULTI_PREFIX_XOR: u16 = crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_XOR;
pub(crate) const OP_WAVE_MULTI_PREFIX_COUNT_BITS: u16 =
    crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_COUNT_BITS;
pub(crate) const OP_WAVE_MULTI_PREFIX_I64SUM: u16 = crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_I64SUM;
pub(crate) const OP_WAVE_MULTI_PREFIX_DSUM: u16 = crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_DSUM;
pub(crate) const OP_WAVE_MULTI_PREFIX_I64MUL: u16 = crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_I64MUL;
pub(crate) const OP_WAVE_MULTI_PREFIX_DMUL: u16 = crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_DMUL;
pub(crate) const OP_WAVE_MULTI_PREFIX_I64AND: u16 = crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_I64AND;
pub(crate) const OP_WAVE_MULTI_PREFIX_I64OR: u16 = crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_I64OR;
pub(crate) const OP_WAVE_MULTI_PREFIX_I64XOR: u16 = crate::dxbc::SM5_OP_WAVE_MULTI_PREFIX_I64XOR;
pub(crate) const OP_WAVE_ACTIVE_I64SUM: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_I64SUM;
pub(crate) const OP_WAVE_ACTIVE_DSUM: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_DSUM;
pub(crate) const OP_WAVE_ACTIVE_I64MUL: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_I64MUL;
pub(crate) const OP_WAVE_ACTIVE_DMUL: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_DMUL;
pub(crate) const OP_WAVE_ACTIVE_I64SMIN: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_I64SMIN;
pub(crate) const OP_WAVE_ACTIVE_U64MIN: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_U64MIN;
pub(crate) const OP_WAVE_ACTIVE_DMIN: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_DMIN;
pub(crate) const OP_WAVE_ACTIVE_I64SMAX: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_I64SMAX;
pub(crate) const OP_WAVE_ACTIVE_U64MAX: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_U64MAX;
pub(crate) const OP_WAVE_ACTIVE_DMAX: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_DMAX;
pub(crate) const OP_WAVE_ACTIVE_I64AND: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_I64AND;
pub(crate) const OP_WAVE_ACTIVE_I64OR: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_I64OR;
pub(crate) const OP_WAVE_ACTIVE_I64XOR: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_I64XOR;
pub(crate) const OP_WAVE_PREFIX_I64SUM: u16 = crate::dxbc::SM5_OP_WAVE_PREFIX_I64SUM;
pub(crate) const OP_WAVE_PREFIX_DSUM: u16 = crate::dxbc::SM5_OP_WAVE_PREFIX_DSUM;
pub(crate) const OP_WAVE_PREFIX_I64MUL: u16 = crate::dxbc::SM5_OP_WAVE_PREFIX_I64MUL;
pub(crate) const OP_WAVE_PREFIX_DMUL: u16 = crate::dxbc::SM5_OP_WAVE_PREFIX_DMUL;
pub(crate) const OP_WAVE_READ_LANE_AT_64: u16 = crate::dxbc::SM5_OP_WAVE_READ_LANE_AT_64;
pub(crate) const OP_WAVE_READ_LANE_AT_F64: u16 = crate::dxbc::SM5_OP_WAVE_READ_LANE_AT_F64;
pub(crate) const OP_WAVE_READ_LANE_FIRST_64: u16 = crate::dxbc::SM5_OP_WAVE_READ_LANE_FIRST_64;
pub(crate) const OP_WAVE_READ_LANE_FIRST_F64: u16 = crate::dxbc::SM5_OP_WAVE_READ_LANE_FIRST_F64;
pub(crate) const OP_WAVE_ACTIVE_I16SUM: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_I16SUM;
pub(crate) const OP_WAVE_ACTIVE_F16SUM: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_F16SUM;
pub(crate) const OP_WAVE_ACTIVE_I16MUL: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_I16MUL;
pub(crate) const OP_WAVE_ACTIVE_F16MUL: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_F16MUL;
pub(crate) const OP_WAVE_ACTIVE_I16SMIN: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_I16SMIN;
pub(crate) const OP_WAVE_ACTIVE_U16MIN: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_U16MIN;
pub(crate) const OP_WAVE_ACTIVE_F16MIN: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_F16MIN;
pub(crate) const OP_WAVE_ACTIVE_I16SMAX: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_I16SMAX;
pub(crate) const OP_WAVE_ACTIVE_U16MAX: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_U16MAX;
pub(crate) const OP_WAVE_ACTIVE_F16MAX: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_F16MAX;
pub(crate) const OP_WAVE_ACTIVE_I16AND: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_I16AND;
pub(crate) const OP_WAVE_ACTIVE_I16OR: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_I16OR;
pub(crate) const OP_WAVE_ACTIVE_I16XOR: u16 = crate::dxbc::SM5_OP_WAVE_ACTIVE_I16XOR;
pub(crate) const OP_WAVE_PREFIX_I16SUM: u16 = crate::dxbc::SM5_OP_WAVE_PREFIX_I16SUM;
pub(crate) const OP_WAVE_PREFIX_F16SUM: u16 = crate::dxbc::SM5_OP_WAVE_PREFIX_F16SUM;
pub(crate) const OP_WAVE_PREFIX_I16MUL: u16 = crate::dxbc::SM5_OP_WAVE_PREFIX_I16MUL;
pub(crate) const OP_WAVE_PREFIX_F16MUL: u16 = crate::dxbc::SM5_OP_WAVE_PREFIX_F16MUL;
pub(crate) const OP_WAVE_READ_LANE_AT_I16: u16 = crate::dxbc::SM5_OP_WAVE_READ_LANE_AT_I16;
pub(crate) const OP_WAVE_READ_LANE_AT_U16: u16 = crate::dxbc::SM5_OP_WAVE_READ_LANE_AT_U16;
pub(crate) const OP_WAVE_READ_LANE_AT_F16: u16 = crate::dxbc::SM5_OP_WAVE_READ_LANE_AT_F16;
pub(crate) const OP_WAVE_READ_LANE_FIRST_I16: u16 = crate::dxbc::SM5_OP_WAVE_READ_LANE_FIRST_I16;
pub(crate) const OP_WAVE_READ_LANE_FIRST_U16: u16 = crate::dxbc::SM5_OP_WAVE_READ_LANE_FIRST_U16;
pub(crate) const OP_WAVE_READ_LANE_FIRST_F16: u16 = crate::dxbc::SM5_OP_WAVE_READ_LANE_FIRST_F16;
pub(crate) const OP_WAVE_MATCH: u16 = crate::dxbc::SM5_OP_WAVE_MATCH;
pub(crate) const OP_QUAD_READ_ACROSS_X_64: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_X_64;
pub(crate) const OP_QUAD_READ_ACROSS_X_F64: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_X_F64;
pub(crate) const OP_QUAD_READ_ACROSS_Y_64: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_Y_64;
pub(crate) const OP_QUAD_READ_ACROSS_Y_F64: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_Y_F64;
pub(crate) const OP_QUAD_READ_ACROSS_DIAG_64: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_DIAG_64;
pub(crate) const OP_QUAD_READ_ACROSS_DIAG_F64: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_DIAG_F64;
pub(crate) const OP_QUAD_READ_LANE_AT_64: u16 = crate::dxbc::SM5_OP_QUAD_READ_LANE_AT_64;
pub(crate) const OP_QUAD_READ_LANE_AT_F64: u16 = crate::dxbc::SM5_OP_QUAD_READ_LANE_AT_F64;
pub(crate) const OP_QUAD_READ_ACROSS_X_I16: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_X_I16;
pub(crate) const OP_QUAD_READ_ACROSS_X_U16: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_X_U16;
pub(crate) const OP_QUAD_READ_ACROSS_X_F16: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_X_F16;
pub(crate) const OP_QUAD_READ_ACROSS_Y_I16: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_Y_I16;
pub(crate) const OP_QUAD_READ_ACROSS_Y_U16: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_Y_U16;
pub(crate) const OP_QUAD_READ_ACROSS_Y_F16: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_Y_F16;
pub(crate) const OP_QUAD_READ_ACROSS_DIAG_I16: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_DIAG_I16;
pub(crate) const OP_QUAD_READ_ACROSS_DIAG_U16: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_DIAG_U16;
pub(crate) const OP_QUAD_READ_ACROSS_DIAG_F16: u16 = crate::dxbc::SM5_OP_QUAD_READ_ACROSS_DIAG_F16;
pub(crate) const OP_QUAD_READ_LANE_AT_I16: u16 = crate::dxbc::SM5_OP_QUAD_READ_LANE_AT_I16;
pub(crate) const OP_QUAD_READ_LANE_AT_U16: u16 = crate::dxbc::SM5_OP_QUAD_READ_LANE_AT_U16;
pub(crate) const OP_QUAD_READ_LANE_AT_F16: u16 = crate::dxbc::SM5_OP_QUAD_READ_LANE_AT_F16;
pub(crate) const OP_ATOMIC64_IADD: u16 = crate::dxbc::SM5_OP_ATOMIC64_IADD;
pub(crate) const OP_ATOMIC64_AND: u16 = crate::dxbc::SM5_OP_ATOMIC64_AND;
pub(crate) const OP_ATOMIC64_OR: u16 = crate::dxbc::SM5_OP_ATOMIC64_OR;
pub(crate) const OP_ATOMIC64_XOR: u16 = crate::dxbc::SM5_OP_ATOMIC64_XOR;
pub(crate) const OP_ATOMIC64_IMIN: u16 = crate::dxbc::SM5_OP_ATOMIC64_IMIN;
pub(crate) const OP_ATOMIC64_UMIN: u16 = crate::dxbc::SM5_OP_ATOMIC64_UMIN;
pub(crate) const OP_ATOMIC64_IMAX: u16 = crate::dxbc::SM5_OP_ATOMIC64_IMAX;
pub(crate) const OP_ATOMIC64_UMAX: u16 = crate::dxbc::SM5_OP_ATOMIC64_UMAX;
pub(crate) const OP_ATOMIC64_CMP_STORE: u16 = crate::dxbc::SM5_OP_ATOMIC64_CMP_STORE;
pub(crate) const OP_IMM_ATOMIC64_IADD: u16 = crate::dxbc::SM5_OP_IMM_ATOMIC64_IADD;
pub(crate) const OP_IMM_ATOMIC64_AND: u16 = crate::dxbc::SM5_OP_IMM_ATOMIC64_AND;
pub(crate) const OP_IMM_ATOMIC64_OR: u16 = crate::dxbc::SM5_OP_IMM_ATOMIC64_OR;
pub(crate) const OP_IMM_ATOMIC64_XOR: u16 = crate::dxbc::SM5_OP_IMM_ATOMIC64_XOR;
pub(crate) const OP_IMM_ATOMIC64_EXCH: u16 = crate::dxbc::SM5_OP_IMM_ATOMIC64_EXCH;
pub(crate) const OP_IMM_ATOMIC64_CMP_EXCH: u16 = crate::dxbc::SM5_OP_IMM_ATOMIC64_CMP_EXCH;
pub(crate) const OP_IMM_ATOMIC64_IMIN: u16 = crate::dxbc::SM5_OP_IMM_ATOMIC64_IMIN;
pub(crate) const OP_IMM_ATOMIC64_UMIN: u16 = crate::dxbc::SM5_OP_IMM_ATOMIC64_UMIN;
pub(crate) const OP_IMM_ATOMIC64_IMAX: u16 = crate::dxbc::SM5_OP_IMM_ATOMIC64_IMAX;
pub(crate) const OP_IMM_ATOMIC64_UMAX: u16 = crate::dxbc::SM5_OP_IMM_ATOMIC64_UMAX;
pub(crate) const OP_CHECK_ACCESS_FULLY_MAPPED: u16 = crate::dxbc::SM5_OP_CHECK_ACCESS_FULLY_MAPPED;
pub(crate) const OP_SPARSE_SAMPLE: u16 = crate::dxbc::SM5_OP_SPARSE_SAMPLE;
pub(crate) const OP_SPARSE_SAMPLE_L: u16 = crate::dxbc::SM5_OP_SPARSE_SAMPLE_L;
pub(crate) const OP_SPARSE_SAMPLE_B: u16 = crate::dxbc::SM5_OP_SPARSE_SAMPLE_B;
pub(crate) const OP_SPARSE_SAMPLE_D: u16 = crate::dxbc::SM5_OP_SPARSE_SAMPLE_D;
pub(crate) const OP_SPARSE_SAMPLE_C: u16 = crate::dxbc::SM5_OP_SPARSE_SAMPLE_C;
pub(crate) const OP_SPARSE_SAMPLE_C_LZ: u16 = crate::dxbc::SM5_OP_SPARSE_SAMPLE_C_LZ;
pub(crate) const OP_SPARSE_LD: u16 = crate::dxbc::SM5_OP_SPARSE_LD;
pub(crate) const OP_SPARSE_GATHER4: u16 = crate::dxbc::SM5_OP_SPARSE_GATHER4;
pub(crate) const OP_SPARSE_GATHER4_C: u16 = crate::dxbc::SM5_OP_SPARSE_GATHER4_C;
pub(crate) const OP_SPARSE_GATHER4_PO: u16 = crate::dxbc::SM5_OP_SPARSE_GATHER4_PO;
pub(crate) const OP_SPARSE_GATHER4_PO_C: u16 = crate::dxbc::SM5_OP_SPARSE_GATHER4_PO_C;
pub(crate) const OP_GATHER4_CONST_OFFSETS: u16 = crate::dxbc::SM5_OP_GATHER4_CONST_OFFSETS;
pub(crate) const OP_GATHER4_CONST_OFFSETS_C: u16 = crate::dxbc::SM5_OP_GATHER4_CONST_OFFSETS_C;
pub(crate) const OP_SPARSE_GATHER4_CONST_OFFSETS: u16 =
    crate::dxbc::SM5_OP_SPARSE_GATHER4_CONST_OFFSETS;
pub(crate) const OP_SPARSE_GATHER4_CONST_OFFSETS_C: u16 =
    crate::dxbc::SM5_OP_SPARSE_GATHER4_CONST_OFFSETS_C;
