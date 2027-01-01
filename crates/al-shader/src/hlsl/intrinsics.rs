//! Built-in HLSL intrinsics and texture/buffer object methods -> SM5 lowering.

use super::ast::*;
use super::lower::{f64_reg_mask, parse_swizzle_str, ty_lanes, ty_mask, Lowerer, Val};
use super::sm5_emit::*;
use super::HlslCompileError;
use crate::dxbc::{
    SM5_OP_DABS, SM5_OP_DCEIL, SM5_OP_DFLOOR, SM5_OP_DFMA, SM5_OP_DFRAC, SM5_OP_DMAX, SM5_OP_DMIN,
    SM5_OP_DRCP, SM5_OP_DSQRT, SM5_OP_DTRUNC, SM5_SAMPLE_CTRL_MIN_LOD,
};

fn emit_unary_f64_op(l: &mut Lowerer<'_>, op: u16, v: &Val) -> Val {
    let mut regs = Vec::with_capacity(v.regs.len());
    for (i, &r) in v.regs.iter().enumerate() {
        let dst = l.alloc_temp();
        l.sm5.emit_body(
            op,
            false,
            false,
            &[
                Op::dst_r(dst, f64_reg_mask(&v.ty, i)),
                Op::src_r(r, [0, 1, 2, 3]),
            ],
        );
        regs.push(dst);
    }
    Val {
        ty: v.ty.clone(),
        regs,
    }
}

fn float_or_vec_ty(val: &Val) -> Option<(Ty, u8)> {
    match &val.ty {
        Ty::Scalar(ScalarTy::Void) => None,
        Ty::Scalar(_) => Some((Ty::Scalar(ScalarTy::Float), 1)),
        Ty::Vec(_, n) => Some((Ty::Vec(ScalarTy::Float, *n), *n)),
        _ => None,
    }
}

fn matching_scalar_ty(val: &Val, scalar: ScalarTy) -> Ty {
    match &val.ty {
        Ty::Vec(_, n) => Ty::Vec(scalar, *n),
        Ty::Mat {
            rows,
            cols,
            row_major,
            ..
        } => Ty::Mat {
            elem: scalar,
            rows: *rows,
            cols: *cols,
            row_major: *row_major,
        },
        _ => Ty::Scalar(scalar),
    }
}

fn expect_arg_count(
    l: &Lowerer<'_>,
    name: &str,
    args: &[Expr],
    expected: usize,
    span: Span,
) -> Result<(), HlslCompileError> {
    if args.len() != expected {
        return Err(l.err(
            span,
            "X3013",
            format!(
                "`{name}` expects {expected} argument(s), got {}",
                args.len()
            ),
        ));
    }
    Ok(())
}

fn emit_unary_f32_op(
    l: &mut Lowerer<'_>,
    op: u16,
    saturate: bool,
    v: &Val,
    span: Span,
) -> Result<Val, HlslCompileError> {
    let (ft, _) = float_or_vec_ty(v)
        .ok_or_else(|| l.err(span, "X3017", "expected float or vector operand"))?;
    let fv = l.cast_val(v, &ft, span)?;
    let mask = ty_mask(&ft);
    let dst = l.alloc_temp();
    l.sm5.emit_body(
        op,
        saturate,
        false,
        &[Op::dst_r(dst, mask), Op::src_r(fv.regs[0], [0, 1, 2, 3])],
    );
    l.free_val(&fv);
    Ok(Val {
        ty: ft,
        regs: vec![dst],
    })
}

fn emit_scale_f32(l: &mut Lowerer<'_>, fv: &Val, factor: f32) -> Val {
    let mask = ty_mask(&fv.ty);
    let dst = l.alloc_temp();
    l.sm5.emit_body(
        OP_MUL,
        false,
        false,
        &[
            Op::dst_r(dst, mask),
            Op::src_r(fv.regs[0], [0, 1, 2, 3]),
            Op::imm_f(factor),
        ],
    );
    Val {
        ty: fv.ty.clone(),
        regs: vec![dst],
    }
}

fn emit_acos_approx(l: &mut Lowerer<'_>, x: &Val, span: Span) -> Result<Val, HlslCompileError> {
    // Abramowitz & Stegun / Eberly minimax: acos(x) = neg ? (PI - r) : r
    let (ft, _) =
        float_or_vec_ty(x).ok_or_else(|| l.err(span, "X3017", "acos expects float/vector"))?;
    let fx = l.cast_val(x, &ft, span)?;
    let mask = ty_mask(&ft);
    let xr = fx.regs[0];

    let neg = l.alloc_temp();
    l.sm5.emit_body(
        OP_LT,
        false,
        false,
        &[
            Op::dst_r(neg, mask),
            Op::src_r(xr, [0, 1, 2, 3]),
            Op::imm_f(0.0),
        ],
    );

    let ax = l.alloc_temp();
    l.sm5.emit_body(
        OP_MOV,
        false,
        false,
        &[Op::dst_r(ax, mask), Op::src_r(xr, [0, 1, 2, 3]).with_abs()],
    );
    l.free_val(&fx);

    let one_m_ax = l.alloc_temp();
    l.sm5.emit_body(
        OP_ADD,
        false,
        false,
        &[
            Op::dst_r(one_m_ax, mask),
            Op::imm_f(1.0),
            Op::src_r(ax, [0, 1, 2, 3]).with_neg(),
        ],
    );
    l.sm5.emit_body(
        OP_MAX,
        false,
        false,
        &[
            Op::dst_r(one_m_ax, mask),
            Op::src_r(one_m_ax, [0, 1, 2, 3]),
            Op::imm_f(0.0),
        ],
    );
    let root = l.alloc_temp();
    l.sm5.emit_body(
        OP_SQRT,
        false,
        false,
        &[Op::dst_r(root, mask), Op::src_r(one_m_ax, [0, 1, 2, 3])],
    );

    let p = l.alloc_temp();
    l.sm5.emit_body(
        OP_MAD,
        false,
        false,
        &[
            Op::dst_r(p, mask),
            Op::imm_f(-0.0187293),
            Op::src_r(ax, [0, 1, 2, 3]),
            Op::imm_f(0.0742610),
        ],
    );
    l.sm5.emit_body(
        OP_MAD,
        false,
        false,
        &[
            Op::dst_r(p, mask),
            Op::src_r(p, [0, 1, 2, 3]),
            Op::src_r(ax, [0, 1, 2, 3]),
            Op::imm_f(-0.2121144),
        ],
    );
    l.sm5.emit_body(
        OP_MAD,
        false,
        false,
        &[
            Op::dst_r(p, mask),
            Op::src_r(p, [0, 1, 2, 3]),
            Op::src_r(ax, [0, 1, 2, 3]),
            Op::imm_f(1.5707288),
        ],
    );
    l.sm5.emit_body(
        OP_MUL,
        false,
        false,
        &[
            Op::dst_r(p, mask),
            Op::src_r(p, [0, 1, 2, 3]),
            Op::src_r(root, [0, 1, 2, 3]),
        ],
    );

    let pi_m_p = l.alloc_temp();
    l.sm5.emit_body(
        OP_ADD,
        false,
        false,
        &[
            Op::dst_r(pi_m_p, mask),
            Op::imm_f(std::f32::consts::PI),
            Op::src_r(p, [0, 1, 2, 3]).with_neg(),
        ],
    );
    let res = l.alloc_temp();
    l.sm5.emit_body(
        OP_MOVC,
        false,
        false,
        &[
            Op::dst_r(res, mask),
            Op::src_r(neg, [0, 1, 2, 3]),
            Op::src_r(pi_m_p, [0, 1, 2, 3]),
            Op::src_r(p, [0, 1, 2, 3]),
        ],
    );
    l.free_regs(&[neg, ax, one_m_ax, root, p, pi_m_p]);
    Ok(Val {
        ty: ft,
        regs: vec![res],
    })
}

fn emit_atan2_approx(
    l: &mut Lowerer<'_>,
    y: &Val,
    x: &Val,
    span: Span,
) -> Result<Val, HlslCompileError> {
    let uty = l.unify_binary_types(&y.ty, &x.ty, span)?;
    let (ft, _) = float_or_vec_ty(&Val {
        ty: uty,
        regs: Vec::new(),
    })
    .ok_or_else(|| l.err(span, "X3017", "atan2 expects float/vector"))?;
    let fy = l.cast_val(y, &ft, span)?;
    let fx = l.cast_val(x, &ft, span)?;
    let mask = ty_mask(&ft);
    let yr = fy.regs[0];
    let xr = fx.regs[0];

    let ax = l.alloc_temp();
    let ay = l.alloc_temp();
    let t0 = l.alloc_temp();
    let t1 = l.alloc_temp();
    let t2 = l.alloc_temp();
    l.sm5.emit_body(
        OP_MOV,
        false,
        false,
        &[Op::dst_r(ax, mask), Op::src_r(xr, [0, 1, 2, 3]).with_abs()],
    );
    l.sm5.emit_body(
        OP_MOV,
        false,
        false,
        &[Op::dst_r(ay, mask), Op::src_r(yr, [0, 1, 2, 3]).with_abs()],
    );
    l.sm5.emit_body(
        OP_MIN,
        false,
        false,
        &[
            Op::dst_r(t0, mask),
            Op::src_r(ax, [0, 1, 2, 3]),
            Op::src_r(ay, [0, 1, 2, 3]),
        ],
    );
    l.sm5.emit_body(
        OP_MAX,
        false,
        false,
        &[
            Op::dst_r(t1, mask),
            Op::src_r(ax, [0, 1, 2, 3]),
            Op::src_r(ay, [0, 1, 2, 3]),
        ],
    );
    // Avoid 0/0 when x == 0 && y == 0
    l.sm5.emit_body(
        OP_MAX,
        false,
        false,
        &[
            Op::dst_r(t1, mask),
            Op::src_r(t1, [0, 1, 2, 3]),
            Op::imm_f(1.0e-30),
        ],
    );
    l.sm5.emit_body(
        OP_DIV,
        false,
        false,
        &[
            Op::dst_r(t0, mask),
            Op::src_r(t0, [0, 1, 2, 3]),
            Op::src_r(t1, [0, 1, 2, 3]),
        ],
    );
    l.sm5.emit_body(
        OP_MUL,
        false,
        false,
        &[
            Op::dst_r(t2, mask),
            Op::src_r(t0, [0, 1, 2, 3]),
            Op::src_r(t0, [0, 1, 2, 3]),
        ],
    );
    // Mini-max polynomial on [0, 1]
    l.sm5.emit_body(
        OP_MAD,
        false,
        false,
        &[
            Op::dst_r(t1, mask),
            Op::imm_f(-0.046496474),
            Op::src_r(t2, [0, 1, 2, 3]),
            Op::imm_f(0.15931422),
        ],
    );
    l.sm5.emit_body(
        OP_MAD,
        false,
        false,
        &[
            Op::dst_r(t1, mask),
            Op::src_r(t1, [0, 1, 2, 3]),
            Op::src_r(t2, [0, 1, 2, 3]),
            Op::imm_f(-0.32762277),
        ],
    );
    l.sm5.emit_body(
        OP_MAD,
        false,
        false,
        &[
            Op::dst_r(t1, mask),
            Op::src_r(t1, [0, 1, 2, 3]),
            Op::src_r(t2, [0, 1, 2, 3]),
            Op::imm_f(1.0),
        ],
    );
    l.sm5.emit_body(
        OP_MUL,
        false,
        false,
        &[
            Op::dst_r(t1, mask),
            Op::src_r(t1, [0, 1, 2, 3]),
            Op::src_r(t0, [0, 1, 2, 3]),
        ],
    );

    // If |y| > |x|: PI/2 - r
    let swap_cond = l.alloc_temp();
    l.sm5.emit_body(
        OP_LT,
        false,
        false,
        &[
            Op::dst_r(swap_cond, mask),
            Op::src_r(ax, [0, 1, 2, 3]),
            Op::src_r(ay, [0, 1, 2, 3]),
        ],
    );
    l.sm5.emit_body(
        OP_ADD,
        false,
        false,
        &[
            Op::dst_r(t2, mask),
            Op::imm_f(std::f32::consts::FRAC_PI_2),
            Op::src_r(t1, [0, 1, 2, 3]).with_neg(),
        ],
    );
    l.sm5.emit_body(
        OP_MOVC,
        false,
        false,
        &[
            Op::dst_r(t1, mask),
            Op::src_r(swap_cond, [0, 1, 2, 3]),
            Op::src_r(t2, [0, 1, 2, 3]),
            Op::src_r(t1, [0, 1, 2, 3]),
        ],
    );

    // If x < 0: PI - r
    l.sm5.emit_body(
        OP_LT,
        false,
        false,
        &[
            Op::dst_r(swap_cond, mask),
            Op::src_r(xr, [0, 1, 2, 3]),
            Op::imm_f(0.0),
        ],
    );
    l.sm5.emit_body(
        OP_ADD,
        false,
        false,
        &[
            Op::dst_r(t2, mask),
            Op::imm_f(std::f32::consts::PI),
            Op::src_r(t1, [0, 1, 2, 3]).with_neg(),
        ],
    );
    l.sm5.emit_body(
        OP_MOVC,
        false,
        false,
        &[
            Op::dst_r(t1, mask),
            Op::src_r(swap_cond, [0, 1, 2, 3]),
            Op::src_r(t2, [0, 1, 2, 3]),
            Op::src_r(t1, [0, 1, 2, 3]),
        ],
    );

    // If y < 0: negate result
    l.sm5.emit_body(
        OP_LT,
        false,
        false,
        &[
            Op::dst_r(swap_cond, mask),
            Op::src_r(yr, [0, 1, 2, 3]),
            Op::imm_f(0.0),
        ],
    );
    let res = l.alloc_temp();
    l.sm5.emit_body(
        OP_MOVC,
        false,
        false,
        &[
            Op::dst_r(res, mask),
            Op::src_r(swap_cond, [0, 1, 2, 3]),
            Op::src_r(t1, [0, 1, 2, 3]).with_neg(),
            Op::src_r(t1, [0, 1, 2, 3]),
        ],
    );
    l.free_val(&fy);
    l.free_val(&fx);
    l.free_regs(&[ax, ay, t0, t1, t2, swap_cond]);
    Ok(Val {
        ty: ft,
        regs: vec![res],
    })
}

fn const_nonneg_float_expr(expr: &Expr) -> Option<f32> {
    match &expr.kind {
        ExprKind::FloatLit(v) if v.is_finite() && *v >= 0.0 => Some(*v),
        ExprKind::IntLit(v) | ExprKind::Int64Lit(v) if *v >= 0 => Some(*v as f32),
        ExprKind::UintLit(v) | ExprKind::Uint64Lit(v) => Some(*v as f32),
        ExprKind::Cast(Ty::Scalar(ScalarTy::Float), inner) => const_nonneg_float_expr(inner),
        _ => None,
    }
}

fn emit_pow_const_uint(
    l: &mut Lowerer<'_>,
    x: &Val,
    exp: u32,
    span: Span,
) -> Result<Val, HlslCompileError> {
    let (ft, _) =
        float_or_vec_ty(x).ok_or_else(|| l.err(span, "X3017", "pow expects float/vector"))?;
    let fx = l.cast_val(x, &ft, span)?;
    let mask = ty_mask(&ft);
    let ax = l.alloc_temp();
    l.sm5.emit_body(
        OP_MAX,
        false,
        false,
        &[
            Op::dst_r(ax, mask),
            Op::src_r(fx.regs[0], [0, 1, 2, 3]),
            Op::imm_f(0.0),
        ],
    );
    l.free_val(&fx);

    if exp == 1 {
        return Ok(Val {
            ty: ft,
            regs: vec![ax],
        });
    }

    // Exponentiation by squaring on clamped non-negative base (matches `emit_pow_safe` domain).
    let base = ax;
    let mut acc: Option<u32> = None;
    let mut cur_pow = base;
    let mut n = exp;
    while n > 0 {
        if (n & 1) != 0 {
            acc = Some(match acc {
                None => cur_pow,
                Some(prev) => {
                    let next = l.alloc_temp();
                    l.sm5.emit_body(
                        OP_MUL,
                        false,
                        false,
                        &[
                            Op::dst_r(next, mask),
                            Op::src_r(prev, [0, 1, 2, 3]),
                            Op::src_r(cur_pow, [0, 1, 2, 3]),
                        ],
                    );
                    if prev != base {
                        l.free_regs(&[prev]);
                    }
                    next
                }
            });
        }
        n >>= 1;
        if n > 0 {
            let sq = l.alloc_temp();
            l.sm5.emit_body(
                OP_MUL,
                false,
                false,
                &[
                    Op::dst_r(sq, mask),
                    Op::src_r(cur_pow, [0, 1, 2, 3]),
                    Op::src_r(cur_pow, [0, 1, 2, 3]),
                ],
            );
            if cur_pow != base && acc != Some(cur_pow) {
                l.free_regs(&[cur_pow]);
            }
            cur_pow = sq;
        }
    }
    let res = acc.unwrap_or(base);
    if cur_pow != base && cur_pow != res {
        l.free_regs(&[cur_pow]);
    }
    if base != res {
        l.free_regs(&[base]);
    }
    Ok(Val {
        ty: ft,
        regs: vec![res],
    })
}

fn emit_pow_safe(
    l: &mut Lowerer<'_>,
    x: &Val,
    y: &Val,
    span: Span,
) -> Result<Val, HlslCompileError> {
    let uty = l.unify_binary_types(&x.ty, &y.ty, span)?;
    let (ft, _) = float_or_vec_ty(&Val {
        ty: uty,
        regs: Vec::new(),
    })
    .ok_or_else(|| l.err(span, "X3017", "pow expects float/vector"))?;
    let fx = l.cast_val(x, &ft, span)?;
    let fy = l.cast_val(y, &ft, span)?;
    let mask = ty_mask(&ft);

    let ax = l.alloc_temp();
    let is_zero_x = l.alloc_temp();
    let is_zero_y = l.alloc_temp();
    let safe_x = l.alloc_temp();
    let log_x = l.alloc_temp();
    let res = l.alloc_temp();

    l.sm5.emit_body(
        OP_MAX,
        false,
        false,
        &[
            Op::dst_r(ax, mask),
            Op::src_r(fx.regs[0], [0, 1, 2, 3]),
            Op::imm_f(0.0),
        ],
    );
    l.sm5.emit_body(
        OP_EQ,
        false,
        false,
        &[
            Op::dst_r(is_zero_x, mask),
            Op::src_r(ax, [0, 1, 2, 3]),
            Op::imm_f(0.0),
        ],
    );
    l.sm5.emit_body(
        OP_EQ,
        false,
        false,
        &[
            Op::dst_r(is_zero_y, mask),
            Op::src_r(fy.regs[0], [0, 1, 2, 3]),
            Op::imm_f(0.0),
        ],
    );
    l.sm5.emit_body(
        OP_MOVC,
        false,
        false,
        &[
            Op::dst_r(safe_x, mask),
            Op::src_r(is_zero_x, [0, 1, 2, 3]),
            Op::imm_f(1.0),
            Op::src_r(ax, [0, 1, 2, 3]),
        ],
    );
    l.sm5.emit_body(
        OP_LOG,
        false,
        false,
        &[Op::dst_r(log_x, mask), Op::src_r(safe_x, [0, 1, 2, 3])],
    );
    l.sm5.emit_body(
        OP_MUL,
        false,
        false,
        &[
            Op::dst_r(log_x, mask),
            Op::src_r(log_x, [0, 1, 2, 3]),
            Op::src_r(fy.regs[0], [0, 1, 2, 3]),
        ],
    );
    l.sm5.emit_body(
        OP_EXP,
        false,
        false,
        &[Op::dst_r(res, mask), Op::src_r(log_x, [0, 1, 2, 3])],
    );
    l.sm5.emit_body(
        OP_MOVC,
        false,
        false,
        &[
            Op::dst_r(res, mask),
            Op::src_r(is_zero_x, [0, 1, 2, 3]),
            Op::imm_f(0.0),
            Op::src_r(res, [0, 1, 2, 3]),
        ],
    );
    l.sm5.emit_body(
        OP_MOVC,
        false,
        false,
        &[
            Op::dst_r(res, mask),
            Op::src_r(is_zero_y, [0, 1, 2, 3]),
            Op::imm_f(1.0),
            Op::src_r(res, [0, 1, 2, 3]),
        ],
    );

    l.free_val(&fx);
    l.free_val(&fy);
    l.free_regs(&[ax, is_zero_x, is_zero_y, safe_x, log_x]);
    Ok(Val {
        ty: ft,
        regs: vec![res],
    })
}

fn emit_dot(l: &mut Lowerer<'_>, a: &Val, b: &Val, span: Span) -> Result<Val, HlslCompileError> {
    let uty = l.unify_binary_types(&a.ty, &b.ty, span)?;
    let ca = l.cast_val(a, &uty, span)?;
    let cb = l.cast_val(b, &uty, span)?;
    let scalar = uty.scalar_kind().unwrap_or(ScalarTy::Float);
    let lanes = ty_lanes(&uty);

    if matches!(scalar, ScalarTy::Float | ScalarTy::Float16) {
        let dst = l.alloc_temp();
        match lanes {
            1 => l.sm5.emit_body(
                OP_MUL,
                false,
                false,
                &[
                    Op::dst_r(dst, 0x1),
                    Op::src_r(ca.regs[0], [0, 0, 0, 0]),
                    Op::src_r(cb.regs[0], [0, 0, 0, 0]),
                ],
            ),
            2 => l.sm5.emit_body(
                OP_DP2,
                false,
                false,
                &[
                    Op::dst_r(dst, 0x1),
                    Op::src_r(ca.regs[0], [0, 1, 2, 3]),
                    Op::src_r(cb.regs[0], [0, 1, 2, 3]),
                ],
            ),
            3 => l.sm5.emit_body(
                OP_DP3,
                false,
                false,
                &[
                    Op::dst_r(dst, 0x1),
                    Op::src_r(ca.regs[0], [0, 1, 2, 3]),
                    Op::src_r(cb.regs[0], [0, 1, 2, 3]),
                ],
            ),
            _ => l.sm5.emit_body(
                OP_DP4,
                false,
                false,
                &[
                    Op::dst_r(dst, 0x1),
                    Op::src_r(ca.regs[0], [0, 1, 2, 3]),
                    Op::src_r(cb.regs[0], [0, 1, 2, 3]),
                ],
            ),
        }
        l.free_val(&ca);
        l.free_val(&cb);
        Ok(Val {
            ty: Ty::Scalar(ScalarTy::Float),
            regs: vec![dst],
        })
    } else {
        // Int/Uint dot product via componentwise imul/umul + iadd
        let acc = l.alloc_temp();
        let prod = l.alloc_temp();
        let mask = ty_mask(&uty);
        l.sm5.emit_body(
            OP_IMUL,
            false,
            false,
            &[
                Op::null(),
                Op::dst_r(prod, mask),
                Op::src_r(ca.regs[0], [0, 1, 2, 3]),
                Op::src_r(cb.regs[0], [0, 1, 2, 3]),
            ],
        );
        l.sm5.emit_body(
            OP_MOV,
            false,
            false,
            &[Op::dst_r(acc, 0x1), Op::src_r(prod, [0, 0, 0, 0])],
        );
        for k in 1..lanes {
            l.sm5.emit_body(
                OP_IADD,
                false,
                false,
                &[
                    Op::dst_r(acc, 0x1),
                    Op::src_r(acc, [0, 0, 0, 0]),
                    Op::src_r(prod, [k; 4]),
                ],
            );
        }
        l.free_val(&ca);
        l.free_val(&cb);
        l.free_regs(&[prod]);
        Ok(Val {
            ty: Ty::Scalar(scalar),
            regs: vec![acc],
        })
    }
}

fn emit_mul_intrinsic(
    l: &mut Lowerer<'_>,
    a: &Val,
    b: &Val,
    span: Span,
) -> Result<Val, HlslCompileError> {
    match (&a.ty, &b.ty) {
        // Row vector * Matrix => Vector(cols)
        (
            Ty::Vec(vs, vn),
            Ty::Mat {
                elem: ms,
                rows,
                cols,
                ..
            },
        ) if vn == rows => {
            let elem = if *vs == ScalarTy::Float || *ms == ScalarTy::Float {
                ScalarTy::Float
            } else if *vs == ScalarTy::Uint || *ms == ScalarTy::Uint {
                ScalarTy::Uint
            } else {
                ScalarTy::Int
            };
            let vty = Ty::Vec(elem, *vn);
            let mty = Ty::Mat {
                elem,
                rows: *rows,
                cols: *cols,
                row_major: true,
            };
            let cv = l.cast_val(a, &vty, span)?;
            let cm = l.cast_val(b, &mty, span)?;
            let out_ty = Ty::Vec(elem, *cols);
            let mask = ty_mask(&out_ty);
            let acc = l.alloc_temp();
            let mul_op = if elem == ScalarTy::Float {
                OP_MUL
            } else {
                OP_IMUL
            };
            let mad_op = if elem == ScalarTy::Float {
                OP_MAD
            } else {
                OP_IMAD
            };
            if mul_op == OP_MUL {
                l.sm5.emit_body(
                    OP_MUL,
                    false,
                    false,
                    &[
                        Op::dst_r(acc, mask),
                        Op::src_r(cv.regs[0], [0, 0, 0, 0]),
                        Op::src_r(cm.regs[0], [0, 1, 2, 3]),
                    ],
                );
            } else {
                l.sm5.emit_body(
                    OP_IMUL,
                    false,
                    false,
                    &[
                        Op::null(),
                        Op::dst_r(acc, mask),
                        Op::src_r(cv.regs[0], [0, 0, 0, 0]),
                        Op::src_r(cm.regs[0], [0, 1, 2, 3]),
                    ],
                );
            }
            for (r, &cm_reg) in cm.regs.iter().enumerate().take(usize::from(*rows)).skip(1) {
                let ru = r as u8;
                l.sm5.emit_body(
                    mad_op,
                    false,
                    false,
                    &[
                        Op::dst_r(acc, mask),
                        Op::src_r(cv.regs[0], [ru, ru, ru, ru]),
                        Op::src_r(cm_reg, [0, 1, 2, 3]),
                        Op::src_r(acc, [0, 1, 2, 3]),
                    ],
                );
            }
            l.free_val(&cv);
            l.free_val(&cm);
            Ok(Val {
                ty: out_ty,
                regs: vec![acc],
            })
        }
        // Matrix * Column vector => Vector(rows)
        (
            Ty::Mat {
                elem: ms,
                rows,
                cols,
                ..
            },
            Ty::Vec(vs, vn),
        ) if cols == vn => {
            let elem = if *vs == ScalarTy::Float || *ms == ScalarTy::Float {
                ScalarTy::Float
            } else if *vs == ScalarTy::Uint || *ms == ScalarTy::Uint {
                ScalarTy::Uint
            } else {
                ScalarTy::Int
            };
            let vty = Ty::Vec(elem, *vn);
            let mty = Ty::Mat {
                elem,
                rows: *rows,
                cols: *cols,
                row_major: true,
            };
            let cm = l.cast_val(a, &mty, span)?;
            let cv = l.cast_val(b, &vty, span)?;
            let out_ty = Ty::Vec(elem, *rows);
            let dst = l.alloc_temp();
            for (r, &cm_reg) in cm.regs.iter().enumerate().take(usize::from(*rows)) {
                let row_v = Val {
                    ty: vty.clone(),
                    regs: vec![cm_reg],
                };
                let d = emit_dot(l, &row_v, &cv, span)?;
                l.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(dst, 1 << r), Op::src_r(d.regs[0], [0, 0, 0, 0])],
                );
                l.free_val(&d);
            }
            l.free_val(&cm);
            l.free_val(&cv);
            Ok(Val {
                ty: out_ty,
                regs: vec![dst],
            })
        }
        // Matrix * Matrix => Matrix(r1, c2)
        (
            Ty::Mat {
                elem: s1,
                rows: r1,
                cols: c1,
                ..
            },
            Ty::Mat {
                elem: s2,
                rows: r2,
                cols: c2,
                ..
            },
        ) if c1 == r2 => {
            let elem = if *s1 == ScalarTy::Float || *s2 == ScalarTy::Float {
                ScalarTy::Float
            } else if *s1 == ScalarTy::Uint || *s2 == ScalarTy::Uint {
                ScalarTy::Uint
            } else {
                ScalarTy::Int
            };
            let mty1 = Ty::Mat {
                elem,
                rows: *r1,
                cols: *c1,
                row_major: true,
            };
            let mty2 = Ty::Mat {
                elem,
                rows: *r2,
                cols: *c2,
                row_major: true,
            };
            let ca = l.cast_val(a, &mty1, span)?;
            let cb = l.cast_val(b, &mty2, span)?;
            let out_ty = Ty::Mat {
                elem,
                rows: *r1,
                cols: *c2,
                row_major: true,
            };
            let mut out_regs = Vec::with_capacity(usize::from(*r1));
            let row_ty = Ty::Vec(elem, *c1);
            for &a_reg in ca.regs.iter().take(usize::from(*r1)) {
                let row_val = Val {
                    ty: row_ty.clone(),
                    regs: vec![a_reg],
                };
                let res_row = emit_mul_intrinsic(l, &row_val, &cb, span)?;
                out_regs.push(res_row.regs[0]);
            }
            l.free_val(&ca);
            l.free_val(&cb);
            Ok(Val {
                ty: out_ty,
                regs: out_regs,
            })
        }
        // Scalar/Vec componentwise
        _ => {
            let uty = l.unify_binary_types(&a.ty, &b.ty, span)?;
            let ca = l.cast_val(a, &uty, span)?;
            let cb = l.cast_val(b, &uty, span)?;
            let scalar = uty.scalar_kind().unwrap_or(ScalarTy::Float);
            let mask = match &uty {
                Ty::Mat { cols, .. } => ((1u32 << u32::from(*cols)) - 1) as u8,
                _ => ty_mask(&uty),
            };
            let mut regs = Vec::with_capacity(ca.regs.len());
            for (ra, rb) in ca.regs.iter().zip(cb.regs.iter()) {
                let dst = l.alloc_temp();
                if matches!(scalar, ScalarTy::Float | ScalarTy::Float16) {
                    l.sm5.emit_body(
                        OP_MUL,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, mask),
                            Op::src_r(*ra, [0, 1, 2, 3]),
                            Op::src_r(*rb, [0, 1, 2, 3]),
                        ],
                    );
                } else {
                    l.sm5.emit_body(
                        OP_IMUL,
                        false,
                        false,
                        &[
                            Op::null(),
                            Op::dst_r(dst, mask),
                            Op::src_r(*ra, [0, 1, 2, 3]),
                            Op::src_r(*rb, [0, 1, 2, 3]),
                        ],
                    );
                }
                regs.push(dst);
            }
            l.free_val(&ca);
            l.free_val(&cb);
            Ok(Val { ty: uty, regs })
        }
    }
}

fn emit_frexp_ieee(
    l: &mut Lowerer<'_>,
    val_expr: &Expr,
    exp_expr: &Expr,
    span: Span,
) -> Result<Val, HlslCompileError> {
    let x = l.eval_expr(val_expr)?;
    let (ft, _) = float_or_vec_ty(&x)
        .ok_or_else(|| l.err(span, "X3017", "frexp expects float or float vector"))?;
    let fx = l.cast_val(&x, &ft, span)?;
    l.free_val(&x);

    let lv = l.resolve_lvalue(exp_expr)?;
    let exp_target_ty = match &lv {
        super::lower::LValue::Regs { .. }
        | super::lower::LValue::DynVecElem { .. }
        | super::lower::LValue::DynMatRow { .. }
        | super::lower::LValue::DynMatElem { .. }
        | super::lower::LValue::StructBuf { .. }
        | super::lower::LValue::DynArray { .. } => l.lvalue_target_ty(&lv),
        super::lower::LValue::UavTyped { .. } | super::lower::LValue::TgsmArray { .. } => {
            return Err(l.err(
                span,
                "X3025",
                "frexp output cannot be a UAV texel or groupshared array",
            ));
        }
    };
    let mask = ty_mask(&ft);
    let xr = fx.regs[0];

    let abs_b = l.alloc_temp();
    let is_zero = l.alloc_temp();
    let is_nfin = l.alloc_temp();
    let is_special = l.alloc_temp();
    let is_sub = l.alloc_temp();
    let not_zero = l.alloc_temp();
    let scaled = l.alloc_temp();
    let work_b = l.alloc_temp();
    let raw_exp = l.alloc_temp();
    let sub_exp = l.alloc_temp();
    let norm_exp = l.alloc_temp();
    let adj_exp = l.alloc_temp();
    let exp_i = l.alloc_temp();
    let mant_b = l.alloc_temp();
    let mant_out = l.alloc_temp();

    // abs_b = bits & 0x7FFF_FFFF
    l.sm5.emit_body(
        OP_AND,
        false,
        false,
        &[
            Op::dst_r(abs_b, mask),
            Op::src_r(xr, [0, 1, 2, 3]),
            Op::imm1(0x7FFF_FFFF),
        ],
    );
    l.sm5.emit_body(
        OP_IEQ,
        false,
        false,
        &[
            Op::dst_r(is_zero, mask),
            Op::src_r(abs_b, [0, 1, 2, 3]),
            Op::imm1(0),
        ],
    );
    l.sm5.emit_body(
        OP_UGE,
        false,
        false,
        &[
            Op::dst_r(is_nfin, mask),
            Op::src_r(abs_b, [0, 1, 2, 3]),
            Op::imm1(0x7F80_0000),
        ],
    );
    l.sm5.emit_body(
        OP_OR,
        false,
        false,
        &[
            Op::dst_r(is_special, mask),
            Op::src_r(is_zero, [0, 1, 2, 3]),
            Op::src_r(is_nfin, [0, 1, 2, 3]),
        ],
    );
    // is_sub = (abs_b > 0) & (abs_b < 0x0080_0000)
    l.sm5.emit_body(
        OP_INE,
        false,
        false,
        &[
            Op::dst_r(not_zero, mask),
            Op::src_r(abs_b, [0, 1, 2, 3]),
            Op::imm1(0),
        ],
    );
    l.sm5.emit_body(
        OP_ULT,
        false,
        false,
        &[
            Op::dst_r(is_sub, mask),
            Op::src_r(abs_b, [0, 1, 2, 3]),
            Op::imm1(0x0080_0000),
        ],
    );
    l.sm5.emit_body(
        OP_AND,
        false,
        false,
        &[
            Op::dst_r(is_sub, mask),
            Op::src_r(is_sub, [0, 1, 2, 3]),
            Op::src_r(not_zero, [0, 1, 2, 3]),
        ],
    );

    // scaled = x * 2^24 for subnormal normalization
    l.sm5.emit_body(
        OP_MUL,
        false,
        false,
        &[
            Op::dst_r(scaled, mask),
            Op::src_r(xr, [0, 1, 2, 3]),
            Op::imm_f(16_777_216.0),
        ],
    );
    l.sm5.emit_body(
        OP_MOVC,
        false,
        false,
        &[
            Op::dst_r(work_b, mask),
            Op::src_r(is_sub, [0, 1, 2, 3]),
            Op::src_r(scaled, [0, 1, 2, 3]),
            Op::src_r(xr, [0, 1, 2, 3]),
        ],
    );

    // raw_exp = (work_b >> 23) & 0xFF
    l.sm5.emit_body(
        OP_USHR,
        false,
        false,
        &[
            Op::dst_r(raw_exp, mask),
            Op::src_r(work_b, [0, 1, 2, 3]),
            Op::imm1(23),
        ],
    );
    l.sm5.emit_body(
        OP_AND,
        false,
        false,
        &[
            Op::dst_r(raw_exp, mask),
            Op::src_r(raw_exp, [0, 1, 2, 3]),
            Op::imm1(0xFF),
        ],
    );
    l.sm5.emit_body(
        OP_IADD,
        false,
        false,
        &[
            Op::dst_r(sub_exp, mask),
            Op::src_r(raw_exp, [0, 1, 2, 3]),
            Op::imm1((-150i32) as u32),
        ],
    );
    l.sm5.emit_body(
        OP_IADD,
        false,
        false,
        &[
            Op::dst_r(norm_exp, mask),
            Op::src_r(raw_exp, [0, 1, 2, 3]),
            Op::imm1((-126i32) as u32),
        ],
    );
    l.sm5.emit_body(
        OP_MOVC,
        false,
        false,
        &[
            Op::dst_r(adj_exp, mask),
            Op::src_r(is_sub, [0, 1, 2, 3]),
            Op::src_r(sub_exp, [0, 1, 2, 3]),
            Op::src_r(norm_exp, [0, 1, 2, 3]),
        ],
    );
    l.sm5.emit_body(
        OP_MOVC,
        false,
        false,
        &[
            Op::dst_r(exp_i, mask),
            Op::src_r(is_special, [0, 1, 2, 3]),
            Op::imm1(0),
            Op::src_r(adj_exp, [0, 1, 2, 3]),
        ],
    );

    // mant_b = (work_b & 0x807F_FFFF) | 0x3F00_0000
    l.sm5.emit_body(
        OP_AND,
        false,
        false,
        &[
            Op::dst_r(mant_b, mask),
            Op::src_r(work_b, [0, 1, 2, 3]),
            Op::imm1(0x807F_FFFF),
        ],
    );
    l.sm5.emit_body(
        OP_OR,
        false,
        false,
        &[
            Op::dst_r(mant_b, mask),
            Op::src_r(mant_b, [0, 1, 2, 3]),
            Op::imm1(0x3F00_0000),
        ],
    );
    l.sm5.emit_body(
        OP_MOVC,
        false,
        false,
        &[
            Op::dst_r(mant_out, mask),
            Op::src_r(is_special, [0, 1, 2, 3]),
            Op::src_r(xr, [0, 1, 2, 3]),
            Op::src_r(mant_b, [0, 1, 2, 3]),
        ],
    );

    let raw_exp_val = Val {
        ty: matching_scalar_ty(&fx, ScalarTy::Int),
        regs: vec![exp_i],
    };
    let cast_exp = l.cast_val(&raw_exp_val, &exp_target_ty, span)?;
    l.write_lvalue(lv, &cast_exp, span)?;
    l.free_val(&cast_exp);
    l.free_val(&fx);
    l.free_regs(&[
        abs_b, is_zero, is_nfin, is_special, is_sub, not_zero, scaled, work_b, raw_exp, sub_exp,
        norm_exp, adj_exp, exp_i, mant_b,
    ]);

    Ok(Val {
        ty: ft,
        regs: vec![mant_out],
    })
}

pub(crate) fn eval_builtin_call(
    l: &mut Lowerer<'_>,
    name: &str,
    args: &[Expr],
    span: Span,
) -> Result<Val, HlslCompileError> {
    match name {
        "GetRenderTargetSampleCount" => {
            expect_arg_count(l, name, args, 0, span)?;
            let dst = l.alloc_temp();
            // D3D10_1_SB_OPCODE_SAMPLE_INFO with bit 11 set encodes `_uint` return type.
            l.sm5.emit_body_ext(
                OP_SAMPLE_INFO,
                1 << 11,
                false,
                false,
                None,
                &[Op::dst_r(dst, 0x1), Op::rasterizer()],
            );
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Uint),
                regs: vec![dst],
            })
        }
        "GetRenderTargetSamplePosition" => {
            expect_arg_count(l, name, args, 1, span)?;
            let sv = l.eval_expr(&args[0])?;
            let sample_idx = l.cast_val(&sv, &Ty::Scalar(ScalarTy::Int), args[0].span)?;
            l.free_val(&sv);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_SAMPLE_POS,
                false,
                false,
                &[
                    Op::dst_r(dst, 0x3),
                    Op::rasterizer(),
                    Op::src_r(sample_idx.regs[0], [0, 0, 0, 0]),
                ],
            );
            l.free_val(&sample_idx);
            Ok(Val {
                ty: Ty::Vec(ScalarTy::Float, 2),
                regs: vec![dst],
            })
        }
        "EvaluateAttributeAtCentroid"
        | "EvaluateAttributeAtSample"
        | "EvaluateAttributeSnapped" => {
            if l.target.stage != super::ShaderStageKind::Pixel {
                return Err(l.err(
                    span,
                    "X3500",
                    format!("`{name}` is only valid in pixel shaders"),
                ));
            }
            let expected_args = if name == "EvaluateAttributeAtCentroid" {
                1
            } else {
                2
            };
            expect_arg_count(l, name, args, expected_args, span)?;
            // Peel member chain and optional trailing swizzle to find the PS input `v#` register.
            let mut chain = Vec::new();
            let mut cur = &args[0];
            while let ExprKind::Member(base, field) = &cur.kind {
                chain.push(field.clone());
                cur = base;
            }
            let ExprKind::Ident(root) = &cur.kind else {
                return Err(l.err(
                    span,
                    "X3086",
                    format!("`{name}` first argument must be a pixel shader input attribute"),
                ));
            };
            chain.reverse();
            let (entry, swizzle, out_ty) = if let Some(info) = l
                .entry_input_regs
                .get(&(root.clone(), chain.clone()))
                .cloned()
            {
                (info, [0u8, 1, 2, 3], None)
            } else if let Some(last) = chain.last().cloned() {
                if let Some(swz) = parse_swizzle_str(&last) {
                    let base_path = chain[..chain.len() - 1].to_vec();
                    let Some(info) = l.entry_input_regs.get(&(root.clone(), base_path)).cloned()
                    else {
                        return Err(l.err(
                            span,
                            "X3086",
                            format!(
                                "`{name}` argument `{root}` does not refer to a pixel shader input register"
                            ),
                        ));
                    };
                    let scalar = info.2.scalar_kind().unwrap_or(ScalarTy::Float);
                    let out_ty = if swz.len() == 1 {
                        Ty::Scalar(scalar)
                    } else {
                        Ty::Vec(scalar, swz.len() as u8)
                    };
                    let mut swz4 = [0u8; 4];
                    for (i, &c) in swz.iter().enumerate().take(4) {
                        swz4[i] = c;
                    }
                    (info, swz4, Some(out_ty))
                } else {
                    return Err(l.err(
                        span,
                        "X3086",
                        format!(
                            "`{name}` argument `{root}` does not refer to a pixel shader input register"
                        ),
                    ));
                }
            } else {
                return Err(l.err(
                    span,
                    "X3086",
                    format!(
                        "`{name}` argument `{root}` does not refer to a pixel shader input register"
                    ),
                ));
            };
            let (v_reg, _v_mask, base_ty) = entry;
            if v_reg == u32::MAX {
                return Err(l.err(
                    span,
                    "X3086",
                    format!("`{name}` cannot evaluate a register-less system value"),
                ));
            }
            let ret_ty = out_ty.unwrap_or(base_ty);
            let dst_mask = ty_mask(&ret_ty);
            let dst = l.alloc_temp();
            let v_src = Op::src_v(v_reg, swizzle);
            match name {
                "EvaluateAttributeAtCentroid" => {
                    l.sm5.emit_body(
                        OP_EVAL_CENTROID,
                        false,
                        false,
                        &[Op::dst_r(dst, dst_mask), v_src],
                    );
                }
                "EvaluateAttributeAtSample" => {
                    let s_raw = l.eval_expr(&args[1])?;
                    let s_u = l.cast_val(&s_raw, &Ty::Scalar(ScalarTy::Uint), span)?;
                    l.free_val(&s_raw);
                    l.sm5.emit_body(
                        OP_EVAL_SAMPLE_INDEX,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, dst_mask),
                            v_src,
                            Op::src_r(s_u.regs[0], [0, 0, 0, 0]),
                        ],
                    );
                    l.free_val(&s_u);
                }
                "EvaluateAttributeSnapped" => {
                    let o_raw = l.eval_expr(&args[1])?;
                    let o_i2 = l.cast_val(&o_raw, &Ty::Vec(ScalarTy::Int, 2), span)?;
                    l.free_val(&o_raw);
                    l.sm5.emit_body(
                        OP_EVAL_SNAPPED,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, dst_mask),
                            v_src,
                            Op::src_r(o_i2.regs[0], [0, 1, 0, 0]),
                        ],
                    );
                    l.free_val(&o_i2);
                }
                _ => unreachable!(),
            }
            Ok(Val {
                ty: ret_ty,
                regs: vec![dst],
            })
        }
        "GroupMemoryBarrierWithGroupSync"
        | "AllMemoryBarrierWithGroupSync"
        | "DeviceMemoryBarrierWithGroupSync"
        | "GroupMemoryBarrier"
        | "AllMemoryBarrier"
        | "DeviceMemoryBarrier" => {
            expect_arg_count(l, name, args, 0, span)?;
            // Spec: d3d11TokenizedProgramFormat.hpp `D3D11_SB_OPCODE_SYNC` (0xBE) flags:
            //   bit 11 (0x0800): THREADS_IN_GROUP (sync)
            //   bit 12 (0x1000): THREAD_GROUP_SHARED_MEMORY (TGSM)
            //   bit 14 (0x4000): UNORDERED_ACCESS_VIEW_MEMORY_GLOBAL (UAV)
            let flags: u32 = match name {
                "GroupMemoryBarrierWithGroupSync" => (1 << 11) | (1 << 12),
                "AllMemoryBarrierWithGroupSync" => (1 << 11) | (1 << 12) | (1 << 14),
                "DeviceMemoryBarrierWithGroupSync" => (1 << 11) | (1 << 14),
                "GroupMemoryBarrier" => 1 << 12,
                "AllMemoryBarrier" => (1 << 12) | (1 << 14),
                "DeviceMemoryBarrier" => 1 << 14,
                _ => (1 << 11) | (1 << 12),
            };
            l.sm5.emit_sync(flags);
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Void),
                regs: Vec::new(),
            })
        }
        "InterlockedAdd"
        | "InterlockedAnd"
        | "InterlockedOr"
        | "InterlockedXor"
        | "InterlockedMin"
        | "InterlockedMax"
        | "InterlockedExchange"
        | "InterlockedCompareStore"
        | "InterlockedCompareExchange"
        | "InterlockedAdd64"
        | "InterlockedAnd64"
        | "InterlockedOr64"
        | "InterlockedXor64"
        | "InterlockedMin64"
        | "InterlockedMax64"
        | "InterlockedExchange64"
        | "InterlockedCompareStore64"
        | "InterlockedCompareExchange64" => emit_interlocked(l, name, args, span),
        "dot4add_u8packed" | "dot4add_i8packed" => {
            expect_arg_count(l, name, args, 3, span)?;
            let is_signed = name == "dot4add_i8packed";
            let a_raw = l.eval_expr(&args[0])?;
            let a = l.cast_val(&a_raw, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
            l.free_val(&a_raw);
            let b_raw = l.eval_expr(&args[1])?;
            let b = l.cast_val(&b_raw, &Ty::Scalar(ScalarTy::Uint), args[1].span)?;
            l.free_val(&b_raw);
            let acc_ty = if is_signed {
                Ty::Scalar(ScalarTy::Int)
            } else {
                Ty::Scalar(ScalarTy::Uint)
            };
            let acc_raw = l.eval_expr(&args[2])?;
            let acc = l.cast_val(&acc_raw, &acc_ty, args[2].span)?;
            l.free_val(&acc_raw);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst, 0x1), Op::src_r(acc.regs[0], [0, 0, 0, 0])],
            );
            let la = l.alloc_temp();
            let lb = l.alloc_temp();
            for lane in 0u32..4u32 {
                if is_signed {
                    let left = (3 - lane) * 8;
                    if left == 0 {
                        l.sm5.emit_body(
                            OP_ISHR,
                            false,
                            false,
                            &[
                                Op::dst_r(la, 0x1),
                                Op::src_r(a.regs[0], [0, 0, 0, 0]),
                                Op::imm1(24),
                            ],
                        );
                        l.sm5.emit_body(
                            OP_ISHR,
                            false,
                            false,
                            &[
                                Op::dst_r(lb, 0x1),
                                Op::src_r(b.regs[0], [0, 0, 0, 0]),
                                Op::imm1(24),
                            ],
                        );
                    } else {
                        l.sm5.emit_body(
                            OP_ISHL,
                            false,
                            false,
                            &[
                                Op::dst_r(la, 0x1),
                                Op::src_r(a.regs[0], [0, 0, 0, 0]),
                                Op::imm1(left),
                            ],
                        );
                        l.sm5.emit_body(
                            OP_ISHR,
                            false,
                            false,
                            &[
                                Op::dst_r(la, 0x1),
                                Op::src_r(la, [0, 0, 0, 0]),
                                Op::imm1(24),
                            ],
                        );
                        l.sm5.emit_body(
                            OP_ISHL,
                            false,
                            false,
                            &[
                                Op::dst_r(lb, 0x1),
                                Op::src_r(b.regs[0], [0, 0, 0, 0]),
                                Op::imm1(left),
                            ],
                        );
                        l.sm5.emit_body(
                            OP_ISHR,
                            false,
                            false,
                            &[
                                Op::dst_r(lb, 0x1),
                                Op::src_r(lb, [0, 0, 0, 0]),
                                Op::imm1(24),
                            ],
                        );
                    }
                    l.sm5.emit_body(
                        OP_IMAD,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, 0x1),
                            Op::src_r(la, [0, 0, 0, 0]),
                            Op::src_r(lb, [0, 0, 0, 0]),
                            Op::src_r(dst, [0, 0, 0, 0]),
                        ],
                    );
                } else {
                    let shift = lane * 8;
                    if shift == 0 {
                        l.sm5.emit_body(
                            OP_AND,
                            false,
                            false,
                            &[
                                Op::dst_r(la, 0x1),
                                Op::src_r(a.regs[0], [0, 0, 0, 0]),
                                Op::imm1(0xFF),
                            ],
                        );
                        l.sm5.emit_body(
                            OP_AND,
                            false,
                            false,
                            &[
                                Op::dst_r(lb, 0x1),
                                Op::src_r(b.regs[0], [0, 0, 0, 0]),
                                Op::imm1(0xFF),
                            ],
                        );
                    } else {
                        l.sm5.emit_body(
                            OP_USHR,
                            false,
                            false,
                            &[
                                Op::dst_r(la, 0x1),
                                Op::src_r(a.regs[0], [0, 0, 0, 0]),
                                Op::imm1(shift),
                            ],
                        );
                        l.sm5.emit_body(
                            OP_AND,
                            false,
                            false,
                            &[
                                Op::dst_r(la, 0x1),
                                Op::src_r(la, [0, 0, 0, 0]),
                                Op::imm1(0xFF),
                            ],
                        );
                        l.sm5.emit_body(
                            OP_USHR,
                            false,
                            false,
                            &[
                                Op::dst_r(lb, 0x1),
                                Op::src_r(b.regs[0], [0, 0, 0, 0]),
                                Op::imm1(shift),
                            ],
                        );
                        l.sm5.emit_body(
                            OP_AND,
                            false,
                            false,
                            &[
                                Op::dst_r(lb, 0x1),
                                Op::src_r(lb, [0, 0, 0, 0]),
                                Op::imm1(0xFF),
                            ],
                        );
                    }
                    l.sm5.emit_body(
                        OP_UMAD,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, 0x1),
                            Op::src_r(la, [0, 0, 0, 0]),
                            Op::src_r(lb, [0, 0, 0, 0]),
                            Op::src_r(dst, [0, 0, 0, 0]),
                        ],
                    );
                }
            }
            l.free_regs(&[la, lb]);
            l.free_val(&a);
            l.free_val(&b);
            l.free_val(&acc);
            Ok(Val {
                ty: acc_ty,
                regs: vec![dst],
            })
        }
        "unpack_s8s32" | "unpack_s8s16" => {
            expect_arg_count(l, name, args, 1, span)?;
            let a_raw = l.eval_expr(&args[0])?;
            let a = l.cast_val(&a_raw, &Ty::Scalar(ScalarTy::Int), args[0].span)?;
            l.free_val(&a_raw);
            let dst = l.alloc_temp();
            let tmp = l.alloc_temp();
            for lane in 0u32..4u32 {
                let left = (3 - lane) * 8;
                let wmask = 1u8 << lane;
                if left == 0 {
                    l.sm5.emit_body(
                        OP_ISHR,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, wmask),
                            Op::src_r(a.regs[0], [0, 0, 0, 0]),
                            Op::imm1(24),
                        ],
                    );
                } else {
                    l.sm5.emit_body(
                        OP_ISHL,
                        false,
                        false,
                        &[
                            Op::dst_r(tmp, 0x1),
                            Op::src_r(a.regs[0], [0, 0, 0, 0]),
                            Op::imm1(left),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_ISHR,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, wmask),
                            Op::src_r(tmp, [0, 0, 0, 0]),
                            Op::imm1(24),
                        ],
                    );
                }
            }
            l.free_regs(&[tmp]);
            l.free_val(&a);
            Ok(Val {
                ty: Ty::Vec(ScalarTy::Int, 4),
                regs: vec![dst],
            })
        }
        "unpack_u8u32" | "unpack_u8u16" => {
            expect_arg_count(l, name, args, 1, span)?;
            let a_raw = l.eval_expr(&args[0])?;
            let a = l.cast_val(&a_raw, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
            l.free_val(&a_raw);
            let dst = l.alloc_temp();
            let tmp = l.alloc_temp();
            for lane in 0u32..4u32 {
                let shift = lane * 8;
                let wmask = 1u8 << lane;
                if shift == 0 {
                    l.sm5.emit_body(
                        OP_AND,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, wmask),
                            Op::src_r(a.regs[0], [0, 0, 0, 0]),
                            Op::imm1(0xFF),
                        ],
                    );
                } else {
                    l.sm5.emit_body(
                        OP_USHR,
                        false,
                        false,
                        &[
                            Op::dst_r(tmp, 0x1),
                            Op::src_r(a.regs[0], [0, 0, 0, 0]),
                            Op::imm1(shift),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_AND,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, wmask),
                            Op::src_r(tmp, [0, 0, 0, 0]),
                            Op::imm1(0xFF),
                        ],
                    );
                }
            }
            l.free_regs(&[tmp]);
            l.free_val(&a);
            Ok(Val {
                ty: Ty::Vec(ScalarTy::Uint, 4),
                regs: vec![dst],
            })
        }
        "pack_s8" | "pack_u8" | "pack_clamp_s8" | "pack_clamp_u8" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v_raw = l.eval_expr(&args[0])?;
            let v = l.cast_val(&v_raw, &Ty::Vec(ScalarTy::Int, 4), args[0].span)?;
            l.free_val(&v_raw);
            let bytes = l.alloc_temp();
            let tmp = l.alloc_temp();
            match name {
                "pack_clamp_s8" => {
                    l.sm5.emit_body(
                        OP_IMAX,
                        false,
                        false,
                        &[
                            Op::dst_r(tmp, 0xF),
                            Op::src_r(v.regs[0], [0, 1, 2, 3]),
                            Op::imm1((-128i32) as u32),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_IMIN,
                        false,
                        false,
                        &[
                            Op::dst_r(tmp, 0xF),
                            Op::src_r(tmp, [0, 1, 2, 3]),
                            Op::imm1(127),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_AND,
                        false,
                        false,
                        &[
                            Op::dst_r(bytes, 0xF),
                            Op::src_r(tmp, [0, 1, 2, 3]),
                            Op::imm1(0xFF),
                        ],
                    );
                }
                "pack_clamp_u8" => {
                    l.sm5.emit_body(
                        OP_IMAX,
                        false,
                        false,
                        &[
                            Op::dst_r(tmp, 0xF),
                            Op::src_r(v.regs[0], [0, 1, 2, 3]),
                            Op::imm1(0),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_IMIN,
                        false,
                        false,
                        &[
                            Op::dst_r(bytes, 0xF),
                            Op::src_r(tmp, [0, 1, 2, 3]),
                            Op::imm1(255),
                        ],
                    );
                }
                _ => {
                    l.sm5.emit_body(
                        OP_AND,
                        false,
                        false,
                        &[
                            Op::dst_r(bytes, 0xF),
                            Op::src_r(v.regs[0], [0, 1, 2, 3]),
                            Op::imm1(0xFF),
                        ],
                    );
                }
            }
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst, 0x1), Op::src_r(bytes, [0, 0, 0, 0])],
            );
            for lane in 1u8..4u8 {
                l.sm5.emit_body(
                    OP_ISHL,
                    false,
                    false,
                    &[
                        Op::dst_r(tmp, 0x1),
                        Op::src_r(bytes, [lane, lane, lane, lane]),
                        Op::imm1(u32::from(lane) * 8),
                    ],
                );
                l.sm5.emit_body(
                    OP_OR,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0x1),
                        Op::src_r(dst, [0, 0, 0, 0]),
                        Op::src_r(tmp, [0, 0, 0, 0]),
                    ],
                );
            }
            l.free_regs(&[bytes, tmp]);
            l.free_val(&v);
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Uint),
                regs: vec![dst],
            })
        }
        "WaveGetLaneCount"
        | "WaveGetLaneIndex"
        | "WaveIsFirstLane"
        | "WaveActiveAllTrue"
        | "WaveActiveAnyTrue"
        | "WaveActiveAllEqual"
        | "WaveActiveBallot"
        | "WaveMatch"
        | "WaveActiveCountBits"
        | "WaveActiveSum"
        | "WaveActiveProduct"
        | "WaveActiveMin"
        | "WaveActiveMax"
        | "WaveActiveBitAnd"
        | "WaveActiveBitOr"
        | "WaveActiveBitXor"
        | "WavePrefixSum"
        | "WavePrefixProduct"
        | "WavePrefixCountBits"
        | "WaveMultiPrefixSum"
        | "WaveMultiPrefixProduct"
        | "WaveMultiPrefixCountBits"
        | "WaveMultiPrefixBitAnd"
        | "WaveMultiPrefixBitOr"
        | "WaveMultiPrefixBitXor"
        | "WaveReadLaneAt"
        | "WaveReadLaneFirst"
        | "QuadReadLaneAt"
        | "QuadReadAcrossX"
        | "QuadReadAcrossY"
        | "QuadReadAcrossDiagonal"
        | "QuadSwapX"
        | "QuadSwapY"
        | "QuadSwapDiagonal" => emit_wave_intrinsic(l, name, args, span),
        "abs" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let sk = v.ty.scalar_kind().unwrap_or(ScalarTy::Float);
            let mask = ty_mask(&v.ty);
            let mut regs = Vec::with_capacity(v.regs.len());
            for (i, &r) in v.regs.iter().enumerate() {
                let dst = l.alloc_temp();
                match sk {
                    ScalarTy::Float | ScalarTy::Float16 => {
                        l.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[Op::dst_r(dst, mask), Op::src_r(r, [0, 1, 2, 3]).with_abs()],
                        );
                    }
                    ScalarTy::Double => {
                        l.sm5.emit_body(
                            SM5_OP_DABS,
                            false,
                            false,
                            &[
                                Op::dst_r(dst, f64_reg_mask(&v.ty, i)),
                                Op::src_r(r, [0, 1, 2, 3]),
                            ],
                        );
                    }
                    ScalarTy::Int | ScalarTy::Int16 => {
                        let nr = l.alloc_temp();
                        l.sm5.emit_body(
                            OP_INEG,
                            false,
                            false,
                            &[Op::dst_r(nr, mask), Op::src_r(r, [0, 1, 2, 3])],
                        );
                        l.sm5.emit_body(
                            OP_IMAX,
                            false,
                            false,
                            &[
                                Op::dst_r(dst, mask),
                                Op::src_r(r, [0, 1, 2, 3]),
                                Op::src_r(nr, [0, 1, 2, 3]),
                            ],
                        );
                        l.free_regs(&[nr]);
                    }
                    _ => {
                        l.sm5.emit_body(
                            OP_MOV,
                            false,
                            false,
                            &[Op::dst_r(dst, mask), Op::src_r(r, [0, 1, 2, 3])],
                        );
                    }
                }
                regs.push(dst);
            }
            let out_ty = v.ty.clone();
            l.free_val(&v);
            Ok(Val { ty: out_ty, regs })
        }
        "saturate" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let res = emit_unary_f32_op(l, OP_MOV, true, &v, span)?;
            l.free_val(&v);
            Ok(res)
        }
        "sqrt" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let res = if v.ty.scalar_kind() == Some(ScalarTy::Double) {
                emit_unary_f64_op(l, SM5_OP_DSQRT, &v)
            } else {
                emit_unary_f32_op(l, OP_SQRT, false, &v, span)?
            };
            l.free_val(&v);
            Ok(res)
        }
        "rsqrt" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let res = emit_unary_f32_op(l, OP_RSQ, false, &v, span)?;
            l.free_val(&v);
            Ok(res)
        }
        "rcp" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let res = if v.ty.scalar_kind() == Some(ScalarTy::Double) {
                emit_unary_f64_op(l, SM5_OP_DRCP, &v)
            } else {
                emit_unary_f32_op(l, OP_RCP, false, &v, span)?
            };
            l.free_val(&v);
            Ok(res)
        }
        "exp2" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let res = emit_unary_f32_op(l, OP_EXP, false, &v, span)?;
            l.free_val(&v);
            Ok(res)
        }
        "exp" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let (ft, _) = float_or_vec_ty(&v)
                .ok_or_else(|| l.err(span, "X3017", "exp expects float/vector"))?;
            let fv = l.cast_val(&v, &ft, span)?;
            l.free_val(&v);
            let scaled = emit_scale_f32(l, &fv, std::f32::consts::LOG2_E);
            l.free_val(&fv);
            let res = emit_unary_f32_op(l, OP_EXP, false, &scaled, span)?;
            l.free_val(&scaled);
            Ok(res)
        }
        "log2" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let res = emit_unary_f32_op(l, OP_LOG, false, &v, span)?;
            l.free_val(&v);
            Ok(res)
        }
        "log" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let lg2 = emit_unary_f32_op(l, OP_LOG, false, &v, span)?;
            l.free_val(&v);
            let res = emit_scale_f32(l, &lg2, std::f32::consts::LN_2);
            l.free_val(&lg2);
            Ok(res)
        }
        "log10" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let lg2 = emit_unary_f32_op(l, OP_LOG, false, &v, span)?;
            l.free_val(&v);
            let res = emit_scale_f32(l, &lg2, std::f32::consts::LOG10_2);
            l.free_val(&lg2);
            Ok(res)
        }
        "frac" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let res = if v.ty.scalar_kind() == Some(ScalarTy::Double) {
                emit_unary_f64_op(l, SM5_OP_DFRAC, &v)
            } else {
                emit_unary_f32_op(l, OP_FRC, false, &v, span)?
            };
            l.free_val(&v);
            Ok(res)
        }
        "floor" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let res = if v.ty.scalar_kind() == Some(ScalarTy::Double) {
                emit_unary_f64_op(l, SM5_OP_DFLOOR, &v)
            } else {
                emit_unary_f32_op(l, OP_ROUND_NI, false, &v, span)?
            };
            l.free_val(&v);
            Ok(res)
        }
        "ceil" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let res = if v.ty.scalar_kind() == Some(ScalarTy::Double) {
                emit_unary_f64_op(l, SM5_OP_DCEIL, &v)
            } else {
                emit_unary_f32_op(l, OP_ROUND_PI, false, &v, span)?
            };
            l.free_val(&v);
            Ok(res)
        }
        "round" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let res = emit_unary_f32_op(l, OP_ROUND_NE, false, &v, span)?;
            l.free_val(&v);
            Ok(res)
        }
        "trunc" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let res = if v.ty.scalar_kind() == Some(ScalarTy::Double) {
                emit_unary_f64_op(l, SM5_OP_DTRUNC, &v)
            } else {
                emit_unary_f32_op(l, OP_ROUND_Z, false, &v, span)?
            };
            l.free_val(&v);
            Ok(res)
        }
        "degrees" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let (ft, _) = float_or_vec_ty(&v)
                .ok_or_else(|| l.err(span, "X3017", "degrees expects float/vector"))?;
            let fv = l.cast_val(&v, &ft, span)?;
            l.free_val(&v);
            let res = emit_scale_f32(l, &fv, 180.0 / std::f32::consts::PI);
            l.free_val(&fv);
            Ok(res)
        }
        "radians" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let (ft, _) = float_or_vec_ty(&v)
                .ok_or_else(|| l.err(span, "X3017", "radians expects float/vector"))?;
            let fv = l.cast_val(&v, &ft, span)?;
            l.free_val(&v);
            let res = emit_scale_f32(l, &fv, std::f32::consts::PI / 180.0);
            l.free_val(&fv);
            Ok(res)
        }
        "sin" | "cos" | "tan" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let (ft, _) = float_or_vec_ty(&v)
                .ok_or_else(|| l.err(span, "X3017", "trig expects float/vector"))?;
            let fv = l.cast_val(&v, &ft, span)?;
            l.free_val(&v);
            let mask = ty_mask(&ft);
            let res = match name {
                "sin" => {
                    let s = l.alloc_temp();
                    l.sm5.emit_body(
                        OP_SINCOS,
                        false,
                        false,
                        &[
                            Op::dst_r(s, mask),
                            Op::null(),
                            Op::src_r(fv.regs[0], [0, 1, 2, 3]),
                        ],
                    );
                    s
                }
                "cos" => {
                    let c = l.alloc_temp();
                    l.sm5.emit_body(
                        OP_SINCOS,
                        false,
                        false,
                        &[
                            Op::null(),
                            Op::dst_r(c, mask),
                            Op::src_r(fv.regs[0], [0, 1, 2, 3]),
                        ],
                    );
                    c
                }
                _ => {
                    let s = l.alloc_temp();
                    let c = l.alloc_temp();
                    let q = l.alloc_temp();
                    l.sm5.emit_body(
                        OP_SINCOS,
                        false,
                        false,
                        &[
                            Op::dst_r(s, mask),
                            Op::dst_r(c, mask),
                            Op::src_r(fv.regs[0], [0, 1, 2, 3]),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_DIV,
                        false,
                        false,
                        &[
                            Op::dst_r(q, mask),
                            Op::src_r(s, [0, 1, 2, 3]),
                            Op::src_r(c, [0, 1, 2, 3]),
                        ],
                    );
                    l.free_regs(&[s, c]);
                    q
                }
            };
            l.free_val(&fv);
            Ok(Val {
                ty: ft,
                regs: vec![res],
            })
        }
        "sincos" => {
            expect_arg_count(l, name, args, 3, span)?;
            let v = l.eval_expr(&args[0])?;
            let (ft, _) = float_or_vec_ty(&v)
                .ok_or_else(|| l.err(span, "X3017", "sincos expects float/vector"))?;
            let fv = l.cast_val(&v, &ft, span)?;
            l.free_val(&v);
            let mask = ty_mask(&ft);
            let s = l.alloc_temp();
            let c = l.alloc_temp();
            l.sm5.emit_body(
                OP_SINCOS,
                false,
                false,
                &[
                    Op::dst_r(s, mask),
                    Op::dst_r(c, mask),
                    Op::src_r(fv.regs[0], [0, 1, 2, 3]),
                ],
            );
            l.free_val(&fv);
            let sv = Val {
                ty: ft.clone(),
                regs: vec![s],
            };
            let cv = Val {
                ty: ft,
                regs: vec![c],
            };
            let lv_s = l.resolve_lvalue(&args[1])?;
            l.write_lvalue(lv_s, &sv, span)?;
            let lv_c = l.resolve_lvalue(&args[2])?;
            l.write_lvalue(lv_c, &cv, span)?;
            l.free_val(&sv);
            l.free_val(&cv);
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Void),
                regs: Vec::new(),
            })
        }
        "acos" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let r = emit_acos_approx(l, &v, span)?;
            l.free_val(&v);
            Ok(r)
        }
        "asin" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let ac = emit_acos_approx(l, &v, span)?;
            l.free_val(&v);
            let mask = ty_mask(&ac.ty);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_ADD,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::imm_f(std::f32::consts::FRAC_PI_2),
                    Op::src_r(ac.regs[0], [0, 1, 2, 3]).with_neg(),
                ],
            );
            let out_ty = ac.ty.clone();
            l.free_val(&ac);
            Ok(Val {
                ty: out_ty,
                regs: vec![dst],
            })
        }
        "atan" => {
            expect_arg_count(l, name, args, 1, span)?;
            let y = l.eval_expr(&args[0])?;
            let one_r = l.alloc_temp();
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(one_r, 0x1), Op::imm_f(1.0)],
            );
            let one = Val {
                ty: Ty::Scalar(ScalarTy::Float),
                regs: vec![one_r],
            };
            let res = emit_atan2_approx(l, &y, &one, span)?;
            l.free_val(&y);
            l.free_val(&one);
            Ok(res)
        }
        "atan2" => {
            expect_arg_count(l, name, args, 2, span)?;
            let y = l.eval_expr(&args[0])?;
            let x = l.eval_expr(&args[1])?;
            let res = emit_atan2_approx(l, &y, &x, span)?;
            l.free_val(&y);
            l.free_val(&x);
            Ok(res)
        }
        "sinh" | "cosh" | "tanh" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let (ft, _) = float_or_vec_ty(&v)
                .ok_or_else(|| l.err(span, "X3017", "hyperbolic trig expects float/vector"))?;
            let fv = l.cast_val(&v, &ft, span)?;
            l.free_val(&v);
            let mask = ty_mask(&ft);
            let cl = l.alloc_temp();
            l.sm5.emit_body(
                OP_MAX,
                false,
                false,
                &[
                    Op::dst_r(cl, mask),
                    Op::src_r(fv.regs[0], [0, 1, 2, 3]),
                    Op::imm_f(-20.0),
                ],
            );
            l.sm5.emit_body(
                OP_MIN,
                false,
                false,
                &[
                    Op::dst_r(cl, mask),
                    Op::src_r(cl, [0, 1, 2, 3]),
                    Op::imm_f(20.0),
                ],
            );
            let t0 = l.alloc_temp();
            let ep = l.alloc_temp();
            let em = l.alloc_temp();
            l.sm5.emit_body(
                OP_MUL,
                false,
                false,
                &[
                    Op::dst_r(t0, mask),
                    Op::src_r(cl, [0, 1, 2, 3]),
                    Op::imm_f(std::f32::consts::LOG2_E),
                ],
            );
            l.sm5.emit_body(
                OP_EXP,
                false,
                false,
                &[Op::dst_r(ep, mask), Op::src_r(t0, [0, 1, 2, 3])],
            );
            l.sm5.emit_body(
                OP_EXP,
                false,
                false,
                &[Op::dst_r(em, mask), Op::src_r(t0, [0, 1, 2, 3]).with_neg()],
            );
            let num = l.alloc_temp();
            let den = l.alloc_temp();
            let res = l.alloc_temp();
            match name {
                "sinh" => {
                    l.sm5.emit_body(
                        OP_ADD,
                        false,
                        false,
                        &[
                            Op::dst_r(num, mask),
                            Op::src_r(ep, [0, 1, 2, 3]),
                            Op::src_r(em, [0, 1, 2, 3]).with_neg(),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_MUL,
                        false,
                        false,
                        &[
                            Op::dst_r(res, mask),
                            Op::src_r(num, [0, 1, 2, 3]),
                            Op::imm_f(0.5),
                        ],
                    );
                }
                "cosh" => {
                    l.sm5.emit_body(
                        OP_ADD,
                        false,
                        false,
                        &[
                            Op::dst_r(num, mask),
                            Op::src_r(ep, [0, 1, 2, 3]),
                            Op::src_r(em, [0, 1, 2, 3]),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_MUL,
                        false,
                        false,
                        &[
                            Op::dst_r(res, mask),
                            Op::src_r(num, [0, 1, 2, 3]),
                            Op::imm_f(0.5),
                        ],
                    );
                }
                _ => {
                    l.sm5.emit_body(
                        OP_ADD,
                        false,
                        false,
                        &[
                            Op::dst_r(num, mask),
                            Op::src_r(ep, [0, 1, 2, 3]),
                            Op::src_r(em, [0, 1, 2, 3]).with_neg(),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_ADD,
                        false,
                        false,
                        &[
                            Op::dst_r(den, mask),
                            Op::src_r(ep, [0, 1, 2, 3]),
                            Op::src_r(em, [0, 1, 2, 3]),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_DIV,
                        false,
                        false,
                        &[
                            Op::dst_r(res, mask),
                            Op::src_r(num, [0, 1, 2, 3]),
                            Op::src_r(den, [0, 1, 2, 3]),
                        ],
                    );
                }
            }
            l.free_val(&fv);
            l.free_regs(&[cl, t0, ep, em, num, den]);
            Ok(Val {
                ty: ft,
                regs: vec![res],
            })
        }
        "sign" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let sk = v.ty.scalar_kind().unwrap_or(ScalarTy::Float);
            let out_ty = matching_scalar_ty(&v, ScalarTy::Int);
            let mask = ty_mask(&v.ty);
            let dst = l.alloc_temp();
            let pos_c = l.alloc_temp();
            let neg_c = l.alloc_temp();
            match sk {
                ScalarTy::Float | ScalarTy::Float16 => {
                    l.sm5.emit_body(
                        OP_LT,
                        false,
                        false,
                        &[
                            Op::dst_r(pos_c, mask),
                            Op::imm_f(0.0),
                            Op::src_r(v.regs[0], [0, 1, 2, 3]),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_LT,
                        false,
                        false,
                        &[
                            Op::dst_r(neg_c, mask),
                            Op::src_r(v.regs[0], [0, 1, 2, 3]),
                            Op::imm_f(0.0),
                        ],
                    );
                }
                ScalarTy::Int | ScalarTy::Int16 => {
                    l.sm5.emit_body(
                        OP_ILT,
                        false,
                        false,
                        &[
                            Op::dst_r(pos_c, mask),
                            Op::imm1(0),
                            Op::src_r(v.regs[0], [0, 1, 2, 3]),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_ILT,
                        false,
                        false,
                        &[
                            Op::dst_r(neg_c, mask),
                            Op::src_r(v.regs[0], [0, 1, 2, 3]),
                            Op::imm1(0),
                        ],
                    );
                }
                ScalarTy::Uint | ScalarTy::Uint16 | ScalarTy::Bool => {
                    l.sm5.emit_body(
                        OP_INE,
                        false,
                        false,
                        &[
                            Op::dst_r(pos_c, mask),
                            Op::src_r(v.regs[0], [0, 1, 2, 3]),
                            Op::imm1(0),
                        ],
                    );
                    l.sm5
                        .emit_body(OP_MOV, false, false, &[Op::dst_r(neg_c, mask), Op::imm1(0)]);
                }
                ScalarTy::Void | ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64 => {}
            }
            l.sm5.emit_body(
                OP_MOVC,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(neg_c, [0, 1, 2, 3]),
                    Op::imm1((-1i32) as u32),
                    Op::imm1(0),
                ],
            );
            l.sm5.emit_body(
                OP_MOVC,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(pos_c, [0, 1, 2, 3]),
                    Op::imm1(1),
                    Op::src_r(dst, [0, 1, 2, 3]),
                ],
            );
            l.free_val(&v);
            l.free_regs(&[pos_c, neg_c]);
            Ok(Val {
                ty: out_ty,
                regs: vec![dst],
            })
        }
        "min" | "max" => {
            expect_arg_count(l, name, args, 2, span)?;
            let a = l.eval_expr(&args[0])?;
            let b = l.eval_expr(&args[1])?;
            let uty = l.unify_binary_types(&a.ty, &b.ty, span)?;
            let ca = l.cast_val(&a, &uty, span)?;
            let cb = l.cast_val(&b, &uty, span)?;
            l.free_val(&a);
            l.free_val(&b);
            let sk = uty.scalar_kind().unwrap_or(ScalarTy::Float);
            let opcode = match (name, sk) {
                ("min", ScalarTy::Float | ScalarTy::Float16) => OP_MIN,
                ("max", ScalarTy::Float | ScalarTy::Float16) => OP_MAX,
                ("min", ScalarTy::Double) => SM5_OP_DMIN,
                ("max", ScalarTy::Double) => SM5_OP_DMAX,
                ("min", ScalarTy::Int | ScalarTy::Int16) => OP_IMIN,
                ("max", ScalarTy::Int | ScalarTy::Int16) => OP_IMAX,
                ("min", _) => OP_UMIN,
                ("max", _) => OP_UMAX,
                _ => OP_MIN,
            };
            let mask = ty_mask(&uty);
            let mut regs = Vec::with_capacity(ca.regs.len());
            for (i, (ra, rb)) in ca.regs.iter().zip(cb.regs.iter()).enumerate() {
                let dst = l.alloc_temp();
                let rmask = if sk == ScalarTy::Double {
                    f64_reg_mask(&uty, i)
                } else {
                    mask
                };
                l.sm5.emit_body(
                    opcode,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, rmask),
                        Op::src_r(*ra, [0, 1, 2, 3]),
                        Op::src_r(*rb, [0, 1, 2, 3]),
                    ],
                );
                regs.push(dst);
            }
            l.free_val(&ca);
            l.free_val(&cb);
            Ok(Val { ty: uty, regs })
        }
        "clamp" => {
            expect_arg_count(l, name, args, 3, span)?;
            let x = l.eval_expr(&args[0])?;
            let lo = l.eval_expr(&args[1])?;
            let hi = l.eval_expr(&args[2])?;
            let u1 = l.unify_binary_types(&x.ty, &lo.ty, span)?;
            let uty = l.unify_binary_types(&u1, &hi.ty, span)?;
            let cx = l.cast_val(&x, &uty, span)?;
            let clo = l.cast_val(&lo, &uty, span)?;
            let chi = l.cast_val(&hi, &uty, span)?;
            l.free_val(&x);
            l.free_val(&lo);
            l.free_val(&hi);
            let sk = uty.scalar_kind().unwrap_or(ScalarTy::Float);
            let (max_op, min_op) = match sk {
                ScalarTy::Float | ScalarTy::Float16 => (OP_MAX, OP_MIN),
                ScalarTy::Double => (SM5_OP_DMAX, SM5_OP_DMIN),
                ScalarTy::Int | ScalarTy::Int16 => (OP_IMAX, OP_IMIN),
                _ => (OP_UMAX, OP_UMIN),
            };
            let mask = ty_mask(&uty);
            let mut regs = Vec::with_capacity(cx.regs.len());
            for i in 0..cx.regs.len() {
                let t = l.alloc_temp();
                let dst = l.alloc_temp();
                let rmask = if sk == ScalarTy::Double {
                    f64_reg_mask(&uty, i)
                } else {
                    mask
                };
                l.sm5.emit_body(
                    max_op,
                    false,
                    false,
                    &[
                        Op::dst_r(t, rmask),
                        Op::src_r(cx.regs[i], [0, 1, 2, 3]),
                        Op::src_r(clo.regs[i], [0, 1, 2, 3]),
                    ],
                );
                l.sm5.emit_body(
                    min_op,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, rmask),
                        Op::src_r(t, [0, 1, 2, 3]),
                        Op::src_r(chi.regs[i], [0, 1, 2, 3]),
                    ],
                );
                l.free_regs(&[t]);
                regs.push(dst);
            }
            l.free_val(&cx);
            l.free_val(&clo);
            l.free_val(&chi);
            Ok(Val { ty: uty, regs })
        }
        "lerp" => {
            expect_arg_count(l, name, args, 3, span)?;
            let a = l.eval_expr(&args[0])?;
            let b = l.eval_expr(&args[1])?;
            let t = l.eval_expr(&args[2])?;
            let u1 = l.unify_binary_types(&a.ty, &b.ty, span)?;
            let u2 = l.unify_binary_types(&u1, &t.ty, span)?;
            let (ft, _) = float_or_vec_ty(&Val {
                ty: u2,
                regs: Vec::new(),
            })
            .ok_or_else(|| l.err(span, "X3017", "lerp expects float/vector"))?;
            let ca = l.cast_val(&a, &ft, span)?;
            let cb = l.cast_val(&b, &ft, span)?;
            let ct = l.cast_val(&t, &ft, span)?;
            l.free_val(&a);
            l.free_val(&b);
            l.free_val(&t);
            let mask = ty_mask(&ft);
            let diff = l.alloc_temp();
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_ADD,
                false,
                false,
                &[
                    Op::dst_r(diff, mask),
                    Op::src_r(cb.regs[0], [0, 1, 2, 3]),
                    Op::src_r(ca.regs[0], [0, 1, 2, 3]).with_neg(),
                ],
            );
            l.sm5.emit_body(
                OP_MAD,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(diff, [0, 1, 2, 3]),
                    Op::src_r(ct.regs[0], [0, 1, 2, 3]),
                    Op::src_r(ca.regs[0], [0, 1, 2, 3]),
                ],
            );
            l.free_val(&ca);
            l.free_val(&cb);
            l.free_val(&ct);
            l.free_regs(&[diff]);
            Ok(Val {
                ty: ft,
                regs: vec![dst],
            })
        }
        "mad" | "fma" => {
            expect_arg_count(l, name, args, 3, span)?;
            let a = l.eval_expr(&args[0])?;
            let b = l.eval_expr(&args[1])?;
            let c = l.eval_expr(&args[2])?;
            let u1 = l.unify_binary_types(&a.ty, &b.ty, span)?;
            let uty = l.unify_binary_types(&u1, &c.ty, span)?;
            let ca = l.cast_val(&a, &uty, span)?;
            let cb = l.cast_val(&b, &uty, span)?;
            let cc = l.cast_val(&c, &uty, span)?;
            l.free_val(&a);
            l.free_val(&b);
            l.free_val(&c);
            let sk = uty.scalar_kind().unwrap_or(ScalarTy::Float);
            let mad_op = match sk {
                ScalarTy::Float | ScalarTy::Float16 => OP_MAD,
                ScalarTy::Double => SM5_OP_DFMA,
                ScalarTy::Int | ScalarTy::Int16 => OP_IMAD,
                _ => OP_UMAD,
            };
            let mask = ty_mask(&uty);
            let mut regs = Vec::with_capacity(ca.regs.len());
            for i in 0..ca.regs.len() {
                let dst = l.alloc_temp();
                let rmask = if sk == ScalarTy::Double {
                    f64_reg_mask(&uty, i)
                } else {
                    mask
                };
                l.sm5.emit_body(
                    mad_op,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, rmask),
                        Op::src_r(ca.regs[i], [0, 1, 2, 3]),
                        Op::src_r(cb.regs[i], [0, 1, 2, 3]),
                        Op::src_r(cc.regs[i], [0, 1, 2, 3]),
                    ],
                );
                regs.push(dst);
            }
            l.free_val(&ca);
            l.free_val(&cb);
            l.free_val(&cc);
            Ok(Val { ty: uty, regs })
        }
        "pow" => {
            expect_arg_count(l, name, args, 2, span)?;
            let x = l.eval_expr(&args[0])?;
            if let Some(c) = const_nonneg_float_expr(&args[1]) {
                let rounded = c.round();
                if (1.0..=16.0).contains(&rounded) && (c - rounded).abs() < 1e-6 {
                    let res = emit_pow_const_uint(l, &x, rounded as u32, span)?;
                    l.free_val(&x);
                    return Ok(res);
                }
            }
            let y = l.eval_expr(&args[1])?;
            let res = emit_pow_safe(l, &x, &y, span)?;
            l.free_val(&x);
            l.free_val(&y);
            Ok(res)
        }
        "fmod" => {
            expect_arg_count(l, name, args, 2, span)?;
            let x = l.eval_expr(&args[0])?;
            let y = l.eval_expr(&args[1])?;
            let uty = l.unify_binary_types(&x.ty, &y.ty, span)?;
            let (ft, _) = float_or_vec_ty(&Val {
                ty: uty,
                regs: Vec::new(),
            })
            .ok_or_else(|| l.err(span, "X3017", "fmod expects float/vector"))?;
            let fx = l.cast_val(&x, &ft, span)?;
            let fy = l.cast_val(&y, &ft, span)?;
            l.free_val(&x);
            l.free_val(&y);
            let mask = ty_mask(&ft);
            let q = l.alloc_temp();
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_DIV,
                false,
                false,
                &[
                    Op::dst_r(q, mask),
                    Op::src_r(fx.regs[0], [0, 1, 2, 3]),
                    Op::src_r(fy.regs[0], [0, 1, 2, 3]),
                ],
            );
            l.sm5.emit_body(
                OP_ROUND_Z,
                false,
                false,
                &[Op::dst_r(q, mask), Op::src_r(q, [0, 1, 2, 3])],
            );
            l.sm5.emit_body(
                OP_MAD,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(q, [0, 1, 2, 3]),
                    Op::src_r(fy.regs[0], [0, 1, 2, 3]).with_neg(),
                    Op::src_r(fx.regs[0], [0, 1, 2, 3]),
                ],
            );
            l.free_val(&fx);
            l.free_val(&fy);
            l.free_regs(&[q]);
            Ok(Val {
                ty: ft,
                regs: vec![dst],
            })
        }
        "step" => {
            expect_arg_count(l, name, args, 2, span)?;
            let edge = l.eval_expr(&args[0])?;
            let x = l.eval_expr(&args[1])?;
            let uty = l.unify_binary_types(&edge.ty, &x.ty, span)?;
            let (ft, _) = float_or_vec_ty(&Val {
                ty: uty,
                regs: Vec::new(),
            })
            .ok_or_else(|| l.err(span, "X3017", "step expects float/vector"))?;
            let fe = l.cast_val(&edge, &ft, span)?;
            let fx = l.cast_val(&x, &ft, span)?;
            l.free_val(&edge);
            l.free_val(&x);
            let mask = ty_mask(&ft);
            let cond = l.alloc_temp();
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_GE,
                false,
                false,
                &[
                    Op::dst_r(cond, mask),
                    Op::src_r(fx.regs[0], [0, 1, 2, 3]),
                    Op::src_r(fe.regs[0], [0, 1, 2, 3]),
                ],
            );
            l.sm5.emit_body(
                OP_MOVC,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(cond, [0, 1, 2, 3]),
                    Op::imm_f(1.0),
                    Op::imm_f(0.0),
                ],
            );
            l.free_val(&fe);
            l.free_val(&fx);
            l.free_regs(&[cond]);
            Ok(Val {
                ty: ft,
                regs: vec![dst],
            })
        }
        "smoothstep" => {
            expect_arg_count(l, name, args, 3, span)?;
            let e0 = l.eval_expr(&args[0])?;
            let e1 = l.eval_expr(&args[1])?;
            let x = l.eval_expr(&args[2])?;
            let u1 = l.unify_binary_types(&e0.ty, &e1.ty, span)?;
            let u2 = l.unify_binary_types(&u1, &x.ty, span)?;
            let (ft, _) = float_or_vec_ty(&Val {
                ty: u2,
                regs: Vec::new(),
            })
            .ok_or_else(|| l.err(span, "X3017", "smoothstep expects float/vector"))?;
            let f0 = l.cast_val(&e0, &ft, span)?;
            let f1 = l.cast_val(&e1, &ft, span)?;
            let fx = l.cast_val(&x, &ft, span)?;
            l.free_val(&e0);
            l.free_val(&e1);
            l.free_val(&x);
            let mask = ty_mask(&ft);
            let num = l.alloc_temp();
            let den = l.alloc_temp();
            let t = l.alloc_temp();
            let t2 = l.alloc_temp();
            let poly = l.alloc_temp();
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_ADD,
                false,
                false,
                &[
                    Op::dst_r(num, mask),
                    Op::src_r(fx.regs[0], [0, 1, 2, 3]),
                    Op::src_r(f0.regs[0], [0, 1, 2, 3]).with_neg(),
                ],
            );
            l.sm5.emit_body(
                OP_ADD,
                false,
                false,
                &[
                    Op::dst_r(den, mask),
                    Op::src_r(f1.regs[0], [0, 1, 2, 3]),
                    Op::src_r(f0.regs[0], [0, 1, 2, 3]).with_neg(),
                ],
            );
            l.sm5.emit_body(
                OP_DIV,
                true,
                false,
                &[
                    Op::dst_r(t, mask),
                    Op::src_r(num, [0, 1, 2, 3]),
                    Op::src_r(den, [0, 1, 2, 3]),
                ],
            );
            l.sm5.emit_body(
                OP_MUL,
                false,
                false,
                &[
                    Op::dst_r(t2, mask),
                    Op::src_r(t, [0, 1, 2, 3]),
                    Op::src_r(t, [0, 1, 2, 3]),
                ],
            );
            l.sm5.emit_body(
                OP_MAD,
                false,
                false,
                &[
                    Op::dst_r(poly, mask),
                    Op::src_r(t, [0, 1, 2, 3]).with_neg(),
                    Op::imm_f(2.0),
                    Op::imm_f(3.0),
                ],
            );
            l.sm5.emit_body(
                OP_MUL,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(t2, [0, 1, 2, 3]),
                    Op::src_r(poly, [0, 1, 2, 3]),
                ],
            );
            l.free_val(&f0);
            l.free_val(&f1);
            l.free_val(&fx);
            l.free_regs(&[num, den, t, t2, poly]);
            Ok(Val {
                ty: ft,
                regs: vec![dst],
            })
        }
        "dot" => {
            expect_arg_count(l, name, args, 2, span)?;
            let a = l.eval_expr(&args[0])?;
            let b = l.eval_expr(&args[1])?;
            let r = emit_dot(l, &a, &b, span)?;
            l.free_val(&a);
            l.free_val(&b);
            Ok(r)
        }
        "cross" => {
            expect_arg_count(l, name, args, 2, span)?;
            let a = l.eval_expr(&args[0])?;
            let b = l.eval_expr(&args[1])?;
            let v3 = Ty::Vec(ScalarTy::Float, 3);
            let ca = l.cast_val(&a, &v3, span)?;
            let cb = l.cast_val(&b, &v3, span)?;
            l.free_val(&a);
            l.free_val(&b);
            let p = l.alloc_temp();
            let dst = l.alloc_temp();
            // a.zxy * b.yzx then mad a.yzx, b.zxy, -p
            l.sm5.emit_body(
                OP_MUL,
                false,
                false,
                &[
                    Op::dst_r(p, 0x7),
                    Op::src_r(ca.regs[0], [2, 0, 1, 1]),
                    Op::src_r(cb.regs[0], [1, 2, 0, 0]),
                ],
            );
            l.sm5.emit_body(
                OP_MAD,
                false,
                false,
                &[
                    Op::dst_r(dst, 0x7),
                    Op::src_r(ca.regs[0], [1, 2, 0, 0]),
                    Op::src_r(cb.regs[0], [2, 0, 1, 1]),
                    Op::src_r(p, [0, 1, 2, 3]).with_neg(),
                ],
            );
            l.free_val(&ca);
            l.free_val(&cb);
            l.free_regs(&[p]);
            Ok(Val {
                ty: v3,
                regs: vec![dst],
            })
        }
        "length" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let (ft, lanes) = float_or_vec_ty(&v)
                .ok_or_else(|| l.err(span, "X3017", "length expects float/vector"))?;
            let fv = l.cast_val(&v, &ft, span)?;
            l.free_val(&v);
            let dst = l.alloc_temp();
            if lanes == 1 {
                l.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0x1),
                        Op::src_r(fv.regs[0], [0, 0, 0, 0]).with_abs(),
                    ],
                );
            } else {
                let d = emit_dot(l, &fv, &fv, span)?;
                l.sm5.emit_body(
                    OP_SQRT,
                    false,
                    false,
                    &[Op::dst_r(dst, 0x1), Op::src_r(d.regs[0], [0, 0, 0, 0])],
                );
                l.free_val(&d);
            }
            l.free_val(&fv);
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Float),
                regs: vec![dst],
            })
        }
        "distance" => {
            expect_arg_count(l, name, args, 2, span)?;
            let a = l.eval_expr(&args[0])?;
            let b = l.eval_expr(&args[1])?;
            let uty = l.unify_binary_types(&a.ty, &b.ty, span)?;
            let (ft, lanes) = float_or_vec_ty(&Val {
                ty: uty,
                regs: Vec::new(),
            })
            .ok_or_else(|| l.err(span, "X3017", "distance expects float/vector"))?;
            let fa = l.cast_val(&a, &ft, span)?;
            let fb = l.cast_val(&b, &ft, span)?;
            l.free_val(&a);
            l.free_val(&b);
            let mask = ty_mask(&ft);
            let diff_r = l.alloc_temp();
            l.sm5.emit_body(
                OP_ADD,
                false,
                false,
                &[
                    Op::dst_r(diff_r, mask),
                    Op::src_r(fa.regs[0], [0, 1, 2, 3]),
                    Op::src_r(fb.regs[0], [0, 1, 2, 3]).with_neg(),
                ],
            );
            l.free_val(&fa);
            l.free_val(&fb);
            let dv = Val {
                ty: ft,
                regs: vec![diff_r],
            };
            let dst = l.alloc_temp();
            if lanes == 1 {
                l.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0x1),
                        Op::src_r(diff_r, [0, 0, 0, 0]).with_abs(),
                    ],
                );
            } else {
                let d = emit_dot(l, &dv, &dv, span)?;
                l.sm5.emit_body(
                    OP_SQRT,
                    false,
                    false,
                    &[Op::dst_r(dst, 0x1), Op::src_r(d.regs[0], [0, 0, 0, 0])],
                );
                l.free_val(&d);
            }
            l.free_val(&dv);
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Float),
                regs: vec![dst],
            })
        }
        "normalize" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let (ft, _) = float_or_vec_ty(&v)
                .ok_or_else(|| l.err(span, "X3017", "normalize expects float/vector"))?;
            let fv = l.cast_val(&v, &ft, span)?;
            l.free_val(&v);
            let mask = ty_mask(&ft);
            let d = emit_dot(l, &fv, &fv, span)?;
            let inv = l.alloc_temp();
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_RSQ,
                false,
                false,
                &[Op::dst_r(inv, 0x1), Op::src_r(d.regs[0], [0, 0, 0, 0])],
            );
            l.sm5.emit_body(
                OP_MUL,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(fv.regs[0], [0, 1, 2, 3]),
                    Op::src_r(inv, [0, 0, 0, 0]),
                ],
            );
            l.free_val(&fv);
            l.free_val(&d);
            l.free_regs(&[inv]);
            Ok(Val {
                ty: ft,
                regs: vec![dst],
            })
        }
        "reflect" => {
            expect_arg_count(l, name, args, 2, span)?;
            let i = l.eval_expr(&args[0])?;
            let n = l.eval_expr(&args[1])?;
            let uty = l.unify_binary_types(&i.ty, &n.ty, span)?;
            let (ft, _) = float_or_vec_ty(&Val {
                ty: uty,
                regs: Vec::new(),
            })
            .ok_or_else(|| l.err(span, "X3017", "reflect expects float/vector"))?;
            let fi = l.cast_val(&i, &ft, span)?;
            let fnv = l.cast_val(&n, &ft, span)?;
            l.free_val(&i);
            l.free_val(&n);
            let mask = ty_mask(&ft);
            let dp = emit_dot(l, &fi, &fnv, span)?;
            let k = l.alloc_temp();
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_MUL,
                false,
                false,
                &[
                    Op::dst_r(k, 0x1),
                    Op::src_r(dp.regs[0], [0, 0, 0, 0]).with_neg(),
                    Op::imm_f(2.0),
                ],
            );
            l.sm5.emit_body(
                OP_MAD,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(fnv.regs[0], [0, 1, 2, 3]),
                    Op::src_r(k, [0, 0, 0, 0]),
                    Op::src_r(fi.regs[0], [0, 1, 2, 3]),
                ],
            );
            l.free_val(&fi);
            l.free_val(&fnv);
            l.free_val(&dp);
            l.free_regs(&[k]);
            Ok(Val {
                ty: ft,
                regs: vec![dst],
            })
        }
        "refract" => {
            expect_arg_count(l, name, args, 3, span)?;
            let i = l.eval_expr(&args[0])?;
            let n = l.eval_expr(&args[1])?;
            let eta = l.eval_expr(&args[2])?;
            let uty = l.unify_binary_types(&i.ty, &n.ty, span)?;
            let (ft, _) = float_or_vec_ty(&Val {
                ty: uty,
                regs: Vec::new(),
            })
            .ok_or_else(|| l.err(span, "X3017", "refract expects float/vector"))?;
            let fi = l.cast_val(&i, &ft, span)?;
            let fnv = l.cast_val(&n, &ft, span)?;
            let feta = l.cast_val(&eta, &Ty::Scalar(ScalarTy::Float), span)?;
            l.free_val(&i);
            l.free_val(&n);
            l.free_val(&eta);
            let mask = ty_mask(&ft);
            let ni = emit_dot(l, &fnv, &fi, span)?;
            let eta2 = l.alloc_temp();
            let one_m_ni2 = l.alloc_temp();
            let k = l.alloc_temp();
            let k_lt0 = l.alloc_temp();
            let sk = l.alloc_temp();
            let scale_n = l.alloc_temp();
            let ei = l.alloc_temp();
            let raw = l.alloc_temp();
            let dst = l.alloc_temp();

            l.sm5.emit_body(
                OP_MUL,
                false,
                false,
                &[
                    Op::dst_r(eta2, 0x1),
                    Op::src_r(feta.regs[0], [0, 0, 0, 0]),
                    Op::src_r(feta.regs[0], [0, 0, 0, 0]),
                ],
            );
            l.sm5.emit_body(
                OP_MAD,
                false,
                false,
                &[
                    Op::dst_r(one_m_ni2, 0x1),
                    Op::src_r(ni.regs[0], [0, 0, 0, 0]).with_neg(),
                    Op::src_r(ni.regs[0], [0, 0, 0, 0]),
                    Op::imm_f(1.0),
                ],
            );
            l.sm5.emit_body(
                OP_MAD,
                false,
                false,
                &[
                    Op::dst_r(k, 0x1),
                    Op::src_r(eta2, [0, 0, 0, 0]).with_neg(),
                    Op::src_r(one_m_ni2, [0, 0, 0, 0]),
                    Op::imm_f(1.0),
                ],
            );
            l.sm5.emit_body(
                OP_LT,
                false,
                false,
                &[
                    Op::dst_r(k_lt0, 0x1),
                    Op::src_r(k, [0, 0, 0, 0]),
                    Op::imm_f(0.0),
                ],
            );
            l.sm5.emit_body(
                OP_MAX,
                false,
                false,
                &[
                    Op::dst_r(sk, 0x1),
                    Op::src_r(k, [0, 0, 0, 0]),
                    Op::imm_f(0.0),
                ],
            );
            l.sm5.emit_body(
                OP_SQRT,
                false,
                false,
                &[Op::dst_r(sk, 0x1), Op::src_r(sk, [0, 0, 0, 0])],
            );
            l.sm5.emit_body(
                OP_MAD,
                false,
                false,
                &[
                    Op::dst_r(scale_n, 0x1),
                    Op::src_r(feta.regs[0], [0, 0, 0, 0]),
                    Op::src_r(ni.regs[0], [0, 0, 0, 0]),
                    Op::src_r(sk, [0, 0, 0, 0]),
                ],
            );
            l.sm5.emit_body(
                OP_MUL,
                false,
                false,
                &[
                    Op::dst_r(ei, mask),
                    Op::src_r(fi.regs[0], [0, 1, 2, 3]),
                    Op::src_r(feta.regs[0], [0, 0, 0, 0]),
                ],
            );
            l.sm5.emit_body(
                OP_MAD,
                false,
                false,
                &[
                    Op::dst_r(raw, mask),
                    Op::src_r(fnv.regs[0], [0, 1, 2, 3]).with_neg(),
                    Op::src_r(scale_n, [0, 0, 0, 0]),
                    Op::src_r(ei, [0, 1, 2, 3]),
                ],
            );
            l.sm5.emit_body(
                OP_MOVC,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(k_lt0, [0, 0, 0, 0]),
                    Op::imm4([0, 0, 0, 0]),
                    Op::src_r(raw, [0, 1, 2, 3]),
                ],
            );
            l.free_val(&fi);
            l.free_val(&fnv);
            l.free_val(&feta);
            l.free_val(&ni);
            l.free_regs(&[eta2, one_m_ni2, k, k_lt0, sk, scale_n, ei, raw]);
            Ok(Val {
                ty: ft,
                regs: vec![dst],
            })
        }
        "faceforward" => {
            expect_arg_count(l, name, args, 3, span)?;
            let n = l.eval_expr(&args[0])?;
            let i = l.eval_expr(&args[1])?;
            let ng = l.eval_expr(&args[2])?;
            let uty = l.unify_binary_types(&n.ty, &i.ty, span)?;
            let uty2 = l.unify_binary_types(&uty, &ng.ty, span)?;
            let (ft, _lanes) = float_or_vec_ty(&Val {
                ty: uty2,
                regs: Vec::new(),
            })
            .ok_or_else(|| l.err(span, "X3017", "faceforward expects float/vector"))?;
            let fnv = l.cast_val(&n, &ft, span)?;
            let fi = l.cast_val(&i, &ft, span)?;
            let fng = l.cast_val(&ng, &ft, span)?;
            l.free_val(&n);
            l.free_val(&i);
            l.free_val(&ng);
            let d = emit_dot(l, &fi, &fng, span)?;
            let lt0 = l.alloc_temp();
            let dst = l.alloc_temp();
            let mask = ty_mask(&ft);
            l.sm5.emit_body(
                OP_LT,
                false,
                false,
                &[
                    Op::dst_r(lt0, 0x1),
                    Op::src_r(d.regs[0], [0, 0, 0, 0]),
                    Op::imm_f(0.0),
                ],
            );
            l.sm5.emit_body(
                OP_MOVC,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(lt0, [0, 0, 0, 0]),
                    Op::src_r(fnv.regs[0], [0, 1, 2, 3]),
                    Op::src_r(fnv.regs[0], [0, 1, 2, 3]).with_neg(),
                ],
            );
            l.free_val(&fnv);
            l.free_val(&fi);
            l.free_val(&fng);
            l.free_val(&d);
            l.free_regs(&[lt0]);
            Ok(Val {
                ty: ft,
                regs: vec![dst],
            })
        }
        "determinant" => {
            expect_arg_count(l, name, args, 1, span)?;
            let m = l.eval_expr(&args[0])?;
            let (rows, cols) = match &m.ty {
                Ty::Mat { rows, cols, .. } if rows == cols => (*rows, *cols),
                Ty::Scalar(_) => {
                    let fv = l.cast_val(&m, &Ty::Scalar(ScalarTy::Float), span)?;
                    l.free_val(&m);
                    return Ok(fv);
                }
                _ => {
                    l.free_val(&m);
                    return Err(l.err(span, "X3017", "determinant expects square matrix"));
                }
            };
            let fm_ty = Ty::Mat {
                elem: ScalarTy::Float,
                rows,
                cols,
                row_major: true,
            };
            let fm = l.cast_val(&m, &fm_ty, span)?;
            l.free_val(&m);
            let det2 = |l: &mut Lowerer<'_>, r0: u32, c0: u8, r1: u32, c1: u8| -> u32 {
                let p0 = l.alloc_temp();
                let p1 = l.alloc_temp();
                let d = l.alloc_temp();
                l.sm5.emit_body(
                    OP_MUL,
                    false,
                    false,
                    &[
                        Op::dst_r(p0, 0x1),
                        Op::src_r(r0, [c0; 4]),
                        Op::src_r(r1, [c1; 4]),
                    ],
                );
                l.sm5.emit_body(
                    OP_MUL,
                    false,
                    false,
                    &[
                        Op::dst_r(p1, 0x1),
                        Op::src_r(r0, [c1; 4]),
                        Op::src_r(r1, [c0; 4]),
                    ],
                );
                l.sm5.emit_body(
                    OP_ADD,
                    false,
                    false,
                    &[
                        Op::dst_r(d, 0x1),
                        Op::src_r(p0, [0; 4]),
                        Op::src_r(p1, [0; 4]).with_neg(),
                    ],
                );
                l.free_regs(&[p0, p1]);
                d
            };
            let det3 =
                |l: &mut Lowerer<'_>, r0: u32, r1: u32, r2: u32, c0: u8, c1: u8, c2: u8| -> u32 {
                    let m0 = det2(l, r1, c1, r2, c2);
                    let m1 = det2(l, r1, c0, r2, c2);
                    let m2 = det2(l, r1, c0, r2, c1);
                    let t0 = l.alloc_temp();
                    let t1 = l.alloc_temp();
                    let t2 = l.alloc_temp();
                    l.sm5.emit_body(
                        OP_MUL,
                        false,
                        false,
                        &[
                            Op::dst_r(t0, 0x1),
                            Op::src_r(r0, [c0; 4]),
                            Op::src_r(m0, [0; 4]),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_MAD,
                        false,
                        false,
                        &[
                            Op::dst_r(t1, 0x1),
                            Op::src_r(r0, [c1; 4]).with_neg(),
                            Op::src_r(m1, [0; 4]),
                            Op::src_r(t0, [0; 4]),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_MAD,
                        false,
                        false,
                        &[
                            Op::dst_r(t2, 0x1),
                            Op::src_r(r0, [c2; 4]),
                            Op::src_r(m2, [0; 4]),
                            Op::src_r(t1, [0; 4]),
                        ],
                    );
                    l.free_regs(&[m0, m1, m2, t0, t1]);
                    t2
                };
            let dst = match rows {
                2 => det2(l, fm.regs[0], 0, fm.regs[1], 1),
                3 => det3(l, fm.regs[0], fm.regs[1], fm.regs[2], 0, 1, 2),
                4 => {
                    let r0 = fm.regs[0];
                    let r1 = fm.regs[1];
                    let r2 = fm.regs[2];
                    let r3 = fm.regs[3];
                    let m0 = det3(l, r1, r2, r3, 1, 2, 3);
                    let m1 = det3(l, r1, r2, r3, 0, 2, 3);
                    let m2 = det3(l, r1, r2, r3, 0, 1, 3);
                    let m3 = det3(l, r1, r2, r3, 0, 1, 2);
                    let t0 = l.alloc_temp();
                    let t1 = l.alloc_temp();
                    let t2 = l.alloc_temp();
                    let t3 = l.alloc_temp();
                    l.sm5.emit_body(
                        OP_MUL,
                        false,
                        false,
                        &[
                            Op::dst_r(t0, 0x1),
                            Op::src_r(r0, [0; 4]),
                            Op::src_r(m0, [0; 4]),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_MAD,
                        false,
                        false,
                        &[
                            Op::dst_r(t1, 0x1),
                            Op::src_r(r0, [1; 4]).with_neg(),
                            Op::src_r(m1, [0; 4]),
                            Op::src_r(t0, [0; 4]),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_MAD,
                        false,
                        false,
                        &[
                            Op::dst_r(t2, 0x1),
                            Op::src_r(r0, [2; 4]),
                            Op::src_r(m2, [0; 4]),
                            Op::src_r(t1, [0; 4]),
                        ],
                    );
                    l.sm5.emit_body(
                        OP_MAD,
                        false,
                        false,
                        &[
                            Op::dst_r(t3, 0x1),
                            Op::src_r(r0, [3; 4]).with_neg(),
                            Op::src_r(m3, [0; 4]),
                            Op::src_r(t2, [0; 4]),
                        ],
                    );
                    l.free_regs(&[m0, m1, m2, m3, t0, t1, t2]);
                    t3
                }
                _ => unreachable!(),
            };
            l.free_val(&fm);
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Float),
                regs: vec![dst],
            })
        }
        "mul" => {
            expect_arg_count(l, name, args, 2, span)?;
            let a = l.eval_expr(&args[0])?;
            let b = l.eval_expr(&args[1])?;
            let r = emit_mul_intrinsic(l, &a, &b, span)?;
            l.free_val(&a);
            l.free_val(&b);
            Ok(r)
        }
        "transpose" => {
            expect_arg_count(l, name, args, 1, span)?;
            let m = l.eval_expr(&args[0])?;
            match &m.ty {
                Ty::Mat {
                    elem, rows, cols, ..
                } => {
                    let mut regs = Vec::with_capacity(usize::from(*cols));
                    for c in 0..*cols {
                        let dst = l.alloc_temp();
                        for r in 0..*rows {
                            l.sm5.emit_body(
                                OP_MOV,
                                false,
                                false,
                                &[
                                    Op::dst_r(dst, 1 << r),
                                    Op::src_r(m.regs[usize::from(r)], [c; 4]),
                                ],
                            );
                        }
                        regs.push(dst);
                    }
                    let out_ty = Ty::Mat {
                        elem: *elem,
                        rows: *cols,
                        cols: *rows,
                        row_major: true,
                    };
                    l.free_val(&m);
                    Ok(Val { ty: out_ty, regs })
                }
                _ => Ok(m),
            }
        }
        "asfloat" | "asint" | "asuint" => {
            if name == "asuint" && args.len() == 3 {
                let v = l.eval_expr(&args[0])?;
                if v.ty != Ty::Scalar(ScalarTy::Double) {
                    l.free_val(&v);
                    return Err(l.err(
                        args[0].span,
                        "X3017",
                        "3-argument `asuint(value, out lowbits, out highbits)` requires `double`",
                    ));
                }
                let lo_reg = l.alloc_temp();
                let hi_reg = l.alloc_temp();
                l.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(lo_reg, 0x1), Op::src_r(v.regs[0], [0, 0, 0, 0])],
                );
                l.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(hi_reg, 0x1), Op::src_r(v.regs[0], [1, 1, 1, 1])],
                );
                l.free_val(&v);
                let lo_lv = l.resolve_lvalue(&args[1])?;
                let lo_val = Val {
                    ty: Ty::Scalar(ScalarTy::Uint),
                    regs: vec![lo_reg],
                };
                l.write_lvalue(lo_lv, &lo_val, args[1].span)?;
                l.free_val(&lo_val);
                let hi_lv = l.resolve_lvalue(&args[2])?;
                let hi_val = Val {
                    ty: Ty::Scalar(ScalarTy::Uint),
                    regs: vec![hi_reg],
                };
                l.write_lvalue(hi_lv, &hi_val, args[2].span)?;
                l.free_val(&hi_val);
                return Ok(Val {
                    ty: Ty::Scalar(ScalarTy::Void),
                    regs: Vec::new(),
                });
            }
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            if v.ty.scalar_kind() == Some(ScalarTy::Double) {
                l.free_val(&v);
                return Err(l.err(
                    span,
                    "X3013",
                    "cannot 1-argument bitcast `double`; use `asuint(d, out lo, out hi)`",
                ));
            }
            let target_s = match name {
                "asfloat" => ScalarTy::Float,
                "asint" => ScalarTy::Int,
                _ => ScalarTy::Uint,
            };
            let out_ty = matching_scalar_ty(&v, target_s);
            Ok(Val {
                ty: out_ty,
                regs: v.regs,
            })
        }
        "asdouble" => {
            expect_arg_count(l, name, args, 2, span)?;
            let lo = l.eval_expr(&args[0])?;
            let hi = l.eval_expr(&args[1])?;
            if lo.ty.scalar_kind() == Some(ScalarTy::Double)
                || hi.ty.scalar_kind() == Some(ScalarTy::Double)
            {
                l.free_val(&lo);
                l.free_val(&hi);
                return Err(l.err(
                    span,
                    "X3017",
                    "`asdouble(lowbits, highbits)` expects 32-bit scalar operands",
                ));
            }
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst, 0x1), Op::src_r(lo.regs[0], [0, 0, 0, 0])],
            );
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst, 0x2), Op::src_r(hi.regs[0], [0, 0, 0, 0])],
            );
            l.free_val(&lo);
            l.free_val(&hi);
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Double),
                regs: vec![dst],
            })
        }
        "isnan" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let (ft, _) = float_or_vec_ty(&v)
                .ok_or_else(|| l.err(span, "X3017", "isnan expects float/vector"))?;
            let fv = l.cast_val(&v, &ft, span)?;
            l.free_val(&v);
            let out_ty = matching_scalar_ty(&fv, ScalarTy::Bool);
            let mask = ty_mask(&ft);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_NE,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(fv.regs[0], [0, 1, 2, 3]),
                    Op::src_r(fv.regs[0], [0, 1, 2, 3]),
                ],
            );
            l.free_val(&fv);
            Ok(Val {
                ty: out_ty,
                regs: vec![dst],
            })
        }
        "isinf" | "isfinite" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let (ft, _) = float_or_vec_ty(&v)
                .ok_or_else(|| l.err(span, "X3017", "isinf/isfinite expects float/vector"))?;
            let fv = l.cast_val(&v, &ft, span)?;
            l.free_val(&v);
            let out_ty = matching_scalar_ty(&fv, ScalarTy::Bool);
            let mask = ty_mask(&ft);
            let abs_b = l.alloc_temp();
            let dst = l.alloc_temp();
            let (bitmask, cmp_op) = if name == "isinf" {
                (0x7FFF_FFFFu32, OP_IEQ)
            } else {
                (0x7F80_0000u32, OP_INE)
            };
            l.sm5.emit_body(
                OP_AND,
                false,
                false,
                &[
                    Op::dst_r(abs_b, mask),
                    Op::src_r(fv.regs[0], [0, 1, 2, 3]),
                    Op::imm1(bitmask),
                ],
            );
            l.sm5.emit_body(
                cmp_op,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(abs_b, [0, 1, 2, 3]),
                    Op::imm1(0x7F80_0000),
                ],
            );
            l.free_val(&fv);
            l.free_regs(&[abs_b]);
            Ok(Val {
                ty: out_ty,
                regs: vec![dst],
            })
        }
        "f16tof32" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            if float_or_vec_ty(&v).is_none() {
                l.free_val(&v);
                return Err(l.err(span, "X3017", "f16tof32 expects scalar or vector operand"));
            }
            let ut = matching_scalar_ty(&v, ScalarTy::Uint);
            let ft = matching_scalar_ty(&v, ScalarTy::Float);
            let cv = l.cast_val(&v, &ut, span)?;
            l.free_val(&v);
            let mask = ty_mask(&ft);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_F16TOF32,
                false,
                false,
                &[Op::dst_r(dst, mask), Op::src_r(cv.regs[0], [0, 1, 2, 3])],
            );
            l.free_val(&cv);
            Ok(Val {
                ty: ft,
                regs: vec![dst],
            })
        }
        "f32tof16" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let Some((ft, _)) = float_or_vec_ty(&v) else {
                l.free_val(&v);
                return Err(l.err(span, "X3017", "f32tof16 expects scalar or vector operand"));
            };
            let ut = matching_scalar_ty(&v, ScalarTy::Uint);
            let fv = l.cast_val(&v, &ft, span)?;
            l.free_val(&v);
            let mask = ty_mask(&ut);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_F32TOF16,
                false,
                false,
                &[Op::dst_r(dst, mask), Op::src_r(fv.regs[0], [0, 1, 2, 3])],
            );
            l.free_val(&fv);
            Ok(Val {
                ty: ut,
                regs: vec![dst],
            })
        }
        "lit" => {
            expect_arg_count(l, name, args, 3, span)?;
            let ndotl_raw = l.eval_expr(&args[0])?;
            let ndoth_raw = l.eval_expr(&args[1])?;
            let m_raw = l.eval_expr(&args[2])?;
            let f1_ty = Ty::Scalar(ScalarTy::Float);
            let ndotl = l.cast_val(&ndotl_raw, &f1_ty, span)?;
            let ndoth = l.cast_val(&ndoth_raw, &f1_ty, span)?;
            let m = l.cast_val(&m_raw, &f1_ty, span)?;
            l.free_val(&ndotl_raw);
            l.free_val(&ndoth_raw);
            l.free_val(&m_raw);
            let p = emit_pow_safe(l, &ndoth, &m, span)?;
            let y = l.alloc_temp();
            let c_l = l.alloc_temp();
            let c_h = l.alloc_temp();
            let c_both = l.alloc_temp();
            let z = l.alloc_temp();
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_MAX,
                false,
                false,
                &[
                    Op::dst_r(y, 0x1),
                    Op::src_r(ndotl.regs[0], [0, 0, 0, 0]),
                    Op::imm_f(0.0),
                ],
            );
            l.sm5.emit_body(
                OP_LT,
                false,
                false,
                &[
                    Op::dst_r(c_l, 0x1),
                    Op::imm_f(0.0),
                    Op::src_r(ndotl.regs[0], [0, 0, 0, 0]),
                ],
            );
            l.sm5.emit_body(
                OP_LT,
                false,
                false,
                &[
                    Op::dst_r(c_h, 0x1),
                    Op::imm_f(0.0),
                    Op::src_r(ndoth.regs[0], [0, 0, 0, 0]),
                ],
            );
            l.sm5.emit_body(
                OP_AND,
                false,
                false,
                &[
                    Op::dst_r(c_both, 0x1),
                    Op::src_r(c_l, [0, 0, 0, 0]),
                    Op::src_r(c_h, [0, 0, 0, 0]),
                ],
            );
            l.sm5.emit_body(
                OP_MOVC,
                false,
                false,
                &[
                    Op::dst_r(z, 0x1),
                    Op::src_r(c_both, [0, 0, 0, 0]),
                    Op::src_r(p.regs[0], [0, 0, 0, 0]),
                    Op::imm_f(0.0),
                ],
            );
            // float4(1.0, y, z, 1.0)
            l.sm5
                .emit_body(OP_MOV, false, false, &[Op::dst_r(dst, 0x9), Op::imm_f(1.0)]);
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst, 0x2), Op::src_r(y, [0, 0, 0, 0])],
            );
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst, 0x4), Op::src_r(z, [0, 0, 0, 0])],
            );
            l.free_val(&ndotl);
            l.free_val(&ndoth);
            l.free_val(&m);
            l.free_val(&p);
            l.free_regs(&[y, c_l, c_h, c_both, z]);
            Ok(Val {
                ty: Ty::Vec(ScalarTy::Float, 4),
                regs: vec![dst],
            })
        }
        "dst" => {
            expect_arg_count(l, name, args, 2, span)?;
            let s0_raw = l.eval_expr(&args[0])?;
            let s1_raw = l.eval_expr(&args[1])?;
            let v4_ty = Ty::Vec(ScalarTy::Float, 4);
            let s0 = l.cast_val(&s0_raw, &v4_ty, span)?;
            let s1 = l.cast_val(&s1_raw, &v4_ty, span)?;
            l.free_val(&s0_raw);
            l.free_val(&s1_raw);
            let dst = l.alloc_temp();
            // float4(1.0, src0.y * src1.y, src0.z, src1.w)
            l.sm5
                .emit_body(OP_MOV, false, false, &[Op::dst_r(dst, 0x1), Op::imm_f(1.0)]);
            l.sm5.emit_body(
                OP_MUL,
                false,
                false,
                &[
                    Op::dst_r(dst, 0x2),
                    Op::src_r(s0.regs[0], [1, 1, 1, 1]),
                    Op::src_r(s1.regs[0], [1, 1, 1, 1]),
                ],
            );
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst, 0x4), Op::src_r(s0.regs[0], [2, 2, 2, 2])],
            );
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(dst, 0x8), Op::src_r(s1.regs[0], [3, 3, 3, 3])],
            );
            l.free_val(&s0);
            l.free_val(&s1);
            Ok(Val {
                ty: v4_ty,
                regs: vec![dst],
            })
        }
        "D3DCOLORtoUBYTE4" => {
            expect_arg_count(l, name, args, 1, span)?;
            let x_raw = l.eval_expr(&args[0])?;
            let v4_ty = Ty::Vec(ScalarTy::Float, 4);
            let fx = l.cast_val(&x_raw, &v4_ty, span)?;
            l.free_val(&x_raw);
            let scaled = l.alloc_temp();
            let dst = l.alloc_temp();
            // Spec: int4(x.zyxw * 255.001953f) (exact f32 value 255 + 1/512)
            l.sm5.emit_body(
                OP_MUL,
                false,
                false,
                &[
                    Op::dst_r(scaled, 0xF),
                    Op::src_r(fx.regs[0], [2, 1, 0, 3]),
                    Op::imm_f(255.0 + 1.0 / 512.0),
                ],
            );
            l.sm5.emit_body(
                OP_FTOI,
                false,
                false,
                &[Op::dst_r(dst, 0xF), Op::src_r(scaled, [0, 1, 2, 3])],
            );
            l.free_val(&fx);
            l.free_regs(&[scaled]);
            Ok(Val {
                ty: Ty::Vec(ScalarTy::Int, 4),
                regs: vec![dst],
            })
        }
        "countbits" | "reversebits" | "firstbitlow" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let ut = matching_scalar_ty(&v, ScalarTy::Uint);
            let cv = l.cast_val(&v, &ut, span)?;
            l.free_val(&v);
            let op = match name {
                "countbits" => OP_COUNTBITS,
                "reversebits" => OP_BFREV,
                _ => OP_FIRSTBIT_LO,
            };
            let mask = ty_mask(&ut);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                op,
                false,
                false,
                &[Op::dst_r(dst, mask), Op::src_r(cv.regs[0], [0, 1, 2, 3])],
            );
            l.free_val(&cv);
            Ok(Val {
                ty: ut,
                regs: vec![dst],
            })
        }
        "firstbithigh" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let is_signed = v.ty.scalar_kind() == Some(ScalarTy::Int);
            let input_ty = matching_scalar_ty(
                &v,
                if is_signed {
                    ScalarTy::Int
                } else {
                    ScalarTy::Uint
                },
            );
            let ut = matching_scalar_ty(&v, ScalarTy::Uint);
            let cv = l.cast_val(&v, &input_ty, span)?;
            l.free_val(&v);
            let mask = ty_mask(&ut);
            let raw = l.alloc_temp();
            let is_none = l.alloc_temp();
            let sub = l.alloc_temp();
            let dst = l.alloc_temp();
            let op = if is_signed {
                OP_FIRSTBIT_SHI
            } else {
                OP_FIRSTBIT_HI
            };
            l.sm5.emit_body(
                op,
                false,
                false,
                &[Op::dst_r(raw, mask), Op::src_r(cv.regs[0], [0, 1, 2, 3])],
            );
            l.sm5.emit_body(
                OP_IEQ,
                false,
                false,
                &[
                    Op::dst_r(is_none, mask),
                    Op::src_r(raw, [0, 1, 2, 3]),
                    Op::imm1(0xFFFF_FFFF),
                ],
            );
            l.sm5.emit_body(
                OP_IADD,
                false,
                false,
                &[
                    Op::dst_r(sub, mask),
                    Op::imm1(31),
                    Op::src_r(raw, [0, 1, 2, 3]).with_neg(),
                ],
            );
            l.sm5.emit_body(
                OP_MOVC,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(is_none, [0, 1, 2, 3]),
                    Op::imm1(0xFFFF_FFFF),
                    Op::src_r(sub, [0, 1, 2, 3]),
                ],
            );
            l.free_val(&cv);
            l.free_regs(&[raw, is_none, sub]);
            Ok(Val {
                ty: ut,
                regs: vec![dst],
            })
        }
        "bfi" => {
            expect_arg_count(l, name, args, 4, span)?;
            let w_v = l.eval_expr(&args[0])?;
            let o_v = l.eval_expr(&args[1])?;
            let ins_v = l.eval_expr(&args[2])?;
            let base_v = l.eval_expr(&args[3])?;
            let u0 = l.unify_binary_types(&w_v.ty, &o_v.ty, span)?;
            let u1 = l.unify_binary_types(&u0, &ins_v.ty, span)?;
            let uty = l.unify_binary_types(&u1, &base_v.ty, span)?;
            let ut = matching_scalar_ty(
                &Val {
                    ty: uty,
                    regs: Vec::new(),
                },
                ScalarTy::Uint,
            );
            let cw = l.cast_val(&w_v, &ut, span)?;
            let co = l.cast_val(&o_v, &ut, span)?;
            let ci = l.cast_val(&ins_v, &ut, span)?;
            let cb = l.cast_val(&base_v, &ut, span)?;
            l.free_val(&w_v);
            l.free_val(&o_v);
            l.free_val(&ins_v);
            l.free_val(&base_v);
            let mask = ty_mask(&ut);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_BFI,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(cw.regs[0], [0, 1, 2, 3]),
                    Op::src_r(co.regs[0], [0, 1, 2, 3]),
                    Op::src_r(ci.regs[0], [0, 1, 2, 3]),
                    Op::src_r(cb.regs[0], [0, 1, 2, 3]),
                ],
            );
            l.free_val(&cw);
            l.free_val(&co);
            l.free_val(&ci);
            l.free_val(&cb);
            Ok(Val {
                ty: ut,
                regs: vec![dst],
            })
        }
        "ibfe" | "ubfe" => {
            expect_arg_count(l, name, args, 3, span)?;
            let w_v = l.eval_expr(&args[0])?;
            let o_v = l.eval_expr(&args[1])?;
            let base_v = l.eval_expr(&args[2])?;
            let u0 = l.unify_binary_types(&w_v.ty, &o_v.ty, span)?;
            let uty = l.unify_binary_types(&u0, &base_v.ty, span)?;
            let signed = name == "ibfe";
            let wt = matching_scalar_ty(
                &Val {
                    ty: uty.clone(),
                    regs: Vec::new(),
                },
                ScalarTy::Uint,
            );
            let rt = matching_scalar_ty(
                &Val {
                    ty: uty,
                    regs: Vec::new(),
                },
                if signed {
                    ScalarTy::Int
                } else {
                    ScalarTy::Uint
                },
            );
            let cw = l.cast_val(&w_v, &wt, span)?;
            let co = l.cast_val(&o_v, &wt, span)?;
            let cb = l.cast_val(&base_v, &rt, span)?;
            l.free_val(&w_v);
            l.free_val(&o_v);
            l.free_val(&base_v);
            let mask = ty_mask(&rt);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                if signed { OP_IBFE } else { OP_UBFE },
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(cw.regs[0], [0, 1, 2, 3]),
                    Op::src_r(co.regs[0], [0, 1, 2, 3]),
                    Op::src_r(cb.regs[0], [0, 1, 2, 3]),
                ],
            );
            l.free_val(&cw);
            l.free_val(&co);
            l.free_val(&cb);
            Ok(Val {
                ty: rt,
                regs: vec![dst],
            })
        }
        "modf" => {
            expect_arg_count(l, name, args, 2, span)?;
            let x = l.eval_expr(&args[0])?;
            let (ft, _) = float_or_vec_ty(&x)
                .ok_or_else(|| l.err(span, "X3017", "modf expects float/vector"))?;
            let fx = l.cast_val(&x, &ft, span)?;
            l.free_val(&x);
            let mask = ty_mask(&ft);
            let ip_r = l.alloc_temp();
            let frac_r = l.alloc_temp();
            l.sm5.emit_body(
                OP_ROUND_Z,
                false,
                false,
                &[Op::dst_r(ip_r, mask), Op::src_r(fx.regs[0], [0, 1, 2, 3])],
            );
            l.sm5.emit_body(
                OP_ADD,
                false,
                false,
                &[
                    Op::dst_r(frac_r, mask),
                    Op::src_r(fx.regs[0], [0, 1, 2, 3]),
                    Op::src_r(ip_r, [0, 1, 2, 3]).with_neg(),
                ],
            );
            l.free_val(&fx);
            let lv_ip = l.resolve_lvalue(&args[1])?;
            let ip_target_ty = match &lv_ip {
                super::lower::LValue::Regs { .. }
                | super::lower::LValue::DynVecElem { .. }
                | super::lower::LValue::DynMatRow { .. }
                | super::lower::LValue::DynMatElem { .. }
                | super::lower::LValue::StructBuf { .. }
                | super::lower::LValue::DynArray { .. } => l.lvalue_target_ty(&lv_ip),
                super::lower::LValue::UavTyped { .. } | super::lower::LValue::TgsmArray { .. } => {
                    l.free_regs(&[ip_r, frac_r]);
                    return Err(l.err(
                        span,
                        "X3025",
                        "modf output cannot be a UAV texel or groupshared array",
                    ));
                }
            };
            let ip_val = Val {
                ty: ft.clone(),
                regs: vec![ip_r],
            };
            let cast_ip = l.cast_val(&ip_val, &ip_target_ty, span)?;
            l.write_lvalue(lv_ip, &cast_ip, span)?;
            l.free_val(&ip_val);
            l.free_val(&cast_ip);
            Ok(Val {
                ty: ft,
                regs: vec![frac_r],
            })
        }
        "frexp" => {
            expect_arg_count(l, name, args, 2, span)?;
            emit_frexp_ieee(l, &args[0], &args[1], span)
        }
        "ldexp" => {
            expect_arg_count(l, name, args, 2, span)?;
            let m = l.eval_expr(&args[0])?;
            let e = l.eval_expr(&args[1])?;
            let uty = l.unify_binary_types(&m.ty, &e.ty, span)?;
            let (ft, _) = float_or_vec_ty(&Val {
                ty: uty,
                regs: Vec::new(),
            })
            .ok_or_else(|| l.err(span, "X3017", "ldexp expects float/vector"))?;
            let fm = l.cast_val(&m, &ft, span)?;
            let fe = l.cast_val(&e, &ft, span)?;
            l.free_val(&m);
            l.free_val(&e);
            let mask = ty_mask(&ft);
            let abs_m = l.alloc_temp();
            let is_z = l.alloc_temp();
            let is_nf = l.alloc_temp();
            let is_sp = l.alloc_temp();
            let e1 = l.alloc_temp();
            let e2 = l.alloc_temp();
            let p1 = l.alloc_temp();
            let p2 = l.alloc_temp();
            let prod = l.alloc_temp();
            let dst = l.alloc_temp();

            l.sm5.emit_body(
                OP_AND,
                false,
                false,
                &[
                    Op::dst_r(abs_m, mask),
                    Op::src_r(fm.regs[0], [0, 1, 2, 3]),
                    Op::imm1(0x7FFF_FFFF),
                ],
            );
            l.sm5.emit_body(
                OP_IEQ,
                false,
                false,
                &[
                    Op::dst_r(is_z, mask),
                    Op::src_r(abs_m, [0, 1, 2, 3]),
                    Op::imm1(0),
                ],
            );
            l.sm5.emit_body(
                OP_UGE,
                false,
                false,
                &[
                    Op::dst_r(is_nf, mask),
                    Op::src_r(abs_m, [0, 1, 2, 3]),
                    Op::imm1(0x7F80_0000),
                ],
            );
            l.sm5.emit_body(
                OP_OR,
                false,
                false,
                &[
                    Op::dst_r(is_sp, mask),
                    Op::src_r(is_z, [0, 1, 2, 3]),
                    Op::src_r(is_nf, [0, 1, 2, 3]),
                ],
            );
            // Split exponent into e1 = clamp(fe, -126, 126) and e2 = fe - e1 so valid
            // boundary cases like ldexp(0.5, 128) or ldexp(2^120, -140) do not overflow
            // or underflow exp2(fe) prematurely.
            l.sm5.emit_body(
                OP_MAX,
                false,
                false,
                &[
                    Op::dst_r(e1, mask),
                    Op::src_r(fe.regs[0], [0, 1, 2, 3]),
                    Op::imm_f(-126.0),
                ],
            );
            l.sm5.emit_body(
                OP_MIN,
                false,
                false,
                &[
                    Op::dst_r(e1, mask),
                    Op::src_r(e1, [0, 1, 2, 3]),
                    Op::imm_f(126.0),
                ],
            );
            l.sm5.emit_body(
                OP_ADD,
                false,
                false,
                &[
                    Op::dst_r(e2, mask),
                    Op::src_r(fe.regs[0], [0, 1, 2, 3]),
                    Op::src_r(e1, [0, 1, 2, 3]).with_neg(),
                ],
            );
            l.sm5.emit_body(
                OP_EXP,
                false,
                false,
                &[Op::dst_r(p1, mask), Op::src_r(e1, [0, 1, 2, 3])],
            );
            l.sm5.emit_body(
                OP_EXP,
                false,
                false,
                &[Op::dst_r(p2, mask), Op::src_r(e2, [0, 1, 2, 3])],
            );
            l.sm5.emit_body(
                OP_MUL,
                false,
                false,
                &[
                    Op::dst_r(prod, mask),
                    Op::src_r(fm.regs[0], [0, 1, 2, 3]),
                    Op::src_r(p1, [0, 1, 2, 3]),
                ],
            );
            l.sm5.emit_body(
                OP_MUL,
                false,
                false,
                &[
                    Op::dst_r(prod, mask),
                    Op::src_r(prod, [0, 1, 2, 3]),
                    Op::src_r(p2, [0, 1, 2, 3]),
                ],
            );
            l.sm5.emit_body(
                OP_MOVC,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(is_sp, [0, 1, 2, 3]),
                    Op::src_r(fm.regs[0], [0, 1, 2, 3]),
                    Op::src_r(prod, [0, 1, 2, 3]),
                ],
            );
            l.free_val(&fm);
            l.free_val(&fe);
            l.free_regs(&[abs_m, is_z, is_nf, is_sp, e1, e2, p1, p2, prod]);
            Ok(Val {
                ty: ft,
                regs: vec![dst],
            })
        }
        // Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-any
        // Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-all
        "any" | "all" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let bt = matching_scalar_ty(&v, ScalarTy::Bool);
            // A matrix uses one register per row, with only its column lanes occupied.
            let lanes = match &bt {
                Ty::Mat { cols, .. } => *cols,
                _ => ty_lanes(&bt),
            };
            let cb = if v.ty == bt {
                // Bool loads may hold raw nonzero words. Compare each lane with
                // zero so the bitwise fold uses the same true mask as comparisons.
                // Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/ine--sm4---asm-
                let regs = l.alloc_temps_for(&bt);
                for (&src, &dst) in v.regs.iter().zip(&regs) {
                    l.convert_reg_vec(ScalarTy::Uint, src, ScalarTy::Bool, dst, lanes, span)?;
                }
                Val { ty: bt, regs }
            } else {
                l.cast_val(&v, &bt, span)?
            };
            l.free_val(&v);
            let acc = l.alloc_temp();
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(acc, 0x1), Op::src_r(cb.regs[0], [0, 0, 0, 0])],
            );
            let combine_op = if name == "any" { OP_OR } else { OP_AND };
            for (row, &reg) in cb.regs.iter().enumerate() {
                let first_lane = u8::from(row == 0);
                for lane in first_lane..lanes {
                    l.sm5.emit_body(
                        combine_op,
                        false,
                        false,
                        &[
                            Op::dst_r(acc, 0x1),
                            Op::src_r(acc, [0, 0, 0, 0]),
                            Op::src_r(reg, [lane; 4]),
                        ],
                    );
                }
            }
            l.free_val(&cb);
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Bool),
                regs: vec![acc],
            })
        }
        "clip" => {
            expect_arg_count(l, name, args, 1, span)?;
            if l.target.stage != super::ShaderStageKind::Pixel {
                return Err(l.err(span, "X3020", "clip() is only valid in pixel shaders"));
            }
            let v = l.eval_expr(&args[0])?;
            let (ft, lanes) = float_or_vec_ty(&v)
                .ok_or_else(|| l.err(span, "X3017", "clip expects float/vector"))?;
            let fv = l.cast_val(&v, &ft, span)?;
            l.free_val(&v);
            let mask = ty_mask(&ft);
            let lt = l.alloc_temp();
            l.sm5.emit_body(
                OP_LT,
                false,
                false,
                &[
                    Op::dst_r(lt, mask),
                    Op::src_r(fv.regs[0], [0, 1, 2, 3]),
                    Op::imm_f(0.0),
                ],
            );
            let any_lt = l.alloc_temp();
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(any_lt, 0x1), Op::src_r(lt, [0, 0, 0, 0])],
            );
            for lane in 1..lanes {
                l.sm5.emit_body(
                    OP_OR,
                    false,
                    false,
                    &[
                        Op::dst_r(any_lt, 0x1),
                        Op::src_r(any_lt, [0, 0, 0, 0]),
                        Op::src_r(lt, [lane; 4]),
                    ],
                );
            }
            l.sm5
                .emit_body(OP_DISCARD, false, true, &[Op::src_r(any_lt, [0, 0, 0, 0])]);
            l.free_val(&fv);
            l.free_regs(&[lt, any_lt]);
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Void),
                regs: Vec::new(),
            })
        }
        "ddx" | "ddy" | "ddx_coarse" | "ddy_coarse" | "ddx_fine" | "ddy_fine" | "fwidth" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let (ft, _) = float_or_vec_ty(&v)
                .ok_or_else(|| l.err(span, "X3017", "derivative intrinsic expects float/vector"))?;
            let allows_derivs = l.target.stage == super::ShaderStageKind::Pixel
                || (l.target.stage == super::ShaderStageKind::Compute && l.target.is_sm6());
            if !allows_derivs {
                l.free_val(&v);
                return Ok(l.make_zero_val(&ft));
            }
            let out = match name {
                "ddx" | "ddx_coarse" => emit_unary_f32_op(l, OP_DERIV_RTX_COARSE, false, &v, span)?,
                "ddx_fine" => emit_unary_f32_op(l, OP_DERIV_RTX_FINE, false, &v, span)?,
                "ddy" | "ddy_coarse" => emit_unary_f32_op(l, OP_DERIV_RTY_COARSE, false, &v, span)?,
                "ddy_fine" => emit_unary_f32_op(l, OP_DERIV_RTY_FINE, false, &v, span)?,
                "fwidth" => {
                    let dx = emit_unary_f32_op(l, OP_DERIV_RTX_COARSE, false, &v, span)?;
                    let dy = emit_unary_f32_op(l, OP_DERIV_RTY_COARSE, false, &v, span)?;
                    let mask = ty_mask(&ft);
                    let dst = l.alloc_temp();
                    l.sm5.emit_body(
                        OP_ADD,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, mask),
                            Op::src_r(dx.regs[0], [0, 1, 2, 3]).with_abs(),
                            Op::src_r(dy.regs[0], [0, 1, 2, 3]).with_abs(),
                        ],
                    );
                    l.free_val(&dx);
                    l.free_val(&dy);
                    Val {
                        ty: ft,
                        regs: vec![dst],
                    }
                }
                _ => unreachable!(),
            };
            l.free_val(&v);
            Ok(out)
        }
        "CheckAccessFullyMapped" => {
            expect_arg_count(l, name, args, 1, span)?;
            let sv = l.eval_expr(&args[0])?;
            let su = l.cast_val(&sv, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
            l.free_val(&sv);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_CHECK_ACCESS_FULLY_MAPPED,
                false,
                false,
                &[Op::dst_r(dst, 0x1), Op::src_r(su.regs[0], [0, 0, 0, 0])],
            );
            l.free_val(&su);
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Bool),
                regs: vec![dst],
            })
        }
        "tex1D" | "tex1Dlod" | "tex1Dbias" | "tex1Dgrad" | "tex2D" | "tex2Dlod" | "tex2Dbias"
        | "tex2Dgrad" | "tex2Dproj" | "tex3D" | "tex3Dlod" | "tex3Dbias" | "tex3Dgrad"
        | "tex3Dproj" | "texCUBE" | "texCUBElod" | "texCUBEbias" | "texCUBEgrad"
        | "texCUBEproj" => eval_legacy_tex_sample(l, name, args, span),
        "NonUniformResourceIndex" => {
            expect_arg_count(l, name, args, 1, span)?;
            let v = l.eval_expr(&args[0])?;
            let out_ty = match v.ty {
                Ty::Scalar(ScalarTy::Int) => Ty::Scalar(ScalarTy::Int),
                Ty::Scalar(ScalarTy::Uint) => Ty::Scalar(ScalarTy::Uint),
                _ => {
                    let c = l.cast_val(&v, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                    l.free_val(&v);
                    return Ok(c);
                }
            };
            let _ = out_ty;
            Ok(v)
        }
        _ => Err(l.err(
            span,
            "X3004",
            format!("undeclared identifier or unsupported intrinsic `{name}`"),
        )),
    }
}

fn eval_legacy_tex_sample(
    l: &mut Lowerer<'_>,
    name: &str,
    args: &[Expr],
    span: Span,
) -> Result<Val, HlslCompileError> {
    #[derive(Clone, Copy)]
    enum Mode {
        AutoOrGrad,
        Lod,
        Bias,
        Grad,
        Proj,
    }
    let (dim, mode, coord_comps): (LegacySamplerDim, Mode, u8) = match name {
        "tex1D" => (LegacySamplerDim::D1, Mode::AutoOrGrad, 1),
        "tex1Dlod" => (LegacySamplerDim::D1, Mode::Lod, 1),
        "tex1Dbias" => (LegacySamplerDim::D1, Mode::Bias, 1),
        "tex1Dgrad" => (LegacySamplerDim::D1, Mode::Grad, 1),
        "tex2D" => (LegacySamplerDim::D2, Mode::AutoOrGrad, 2),
        "tex2Dlod" => (LegacySamplerDim::D2, Mode::Lod, 2),
        "tex2Dbias" => (LegacySamplerDim::D2, Mode::Bias, 2),
        "tex2Dgrad" => (LegacySamplerDim::D2, Mode::Grad, 2),
        "tex2Dproj" => (LegacySamplerDim::D2, Mode::Proj, 2),
        "tex3D" => (LegacySamplerDim::D3, Mode::AutoOrGrad, 3),
        "tex3Dlod" => (LegacySamplerDim::D3, Mode::Lod, 3),
        "tex3Dbias" => (LegacySamplerDim::D3, Mode::Bias, 3),
        "tex3Dgrad" => (LegacySamplerDim::D3, Mode::Grad, 3),
        "tex3Dproj" => (LegacySamplerDim::D3, Mode::Proj, 3),
        "texCUBE" => (LegacySamplerDim::Cube, Mode::AutoOrGrad, 3),
        "texCUBElod" => (LegacySamplerDim::Cube, Mode::Lod, 3),
        "texCUBEbias" => (LegacySamplerDim::Cube, Mode::Bias, 3),
        "texCUBEgrad" => (LegacySamplerDim::Cube, Mode::Grad, 3),
        "texCUBEproj" => (LegacySamplerDim::Cube, Mode::Proj, 3),
        _ => unreachable!(),
    };
    let use_grad = match mode {
        Mode::AutoOrGrad => {
            if args.len() != 2 && args.len() != 4 {
                return Err(l.err(
                    span,
                    "X3013",
                    format!("`{name}` expects 2 or 4 argument(s), got {}", args.len()),
                ));
            }
            args.len() == 4
        }
        Mode::Lod | Mode::Bias | Mode::Proj => {
            expect_arg_count(l, name, args, 2, span)?;
            false
        }
        Mode::Grad => {
            expect_arg_count(l, name, args, 4, span)?;
            true
        }
    };

    let (inner, _) = super::lower::peel_non_uniform(&args[0]);
    let (tex_res, samp_res, idx_expr_opt) = match &inner.kind {
        ExprKind::Ident(s_name) => {
            let tex = l.lookup_resource(s_name).ok_or_else(|| {
                l.err(
                    args[0].span,
                    "X3000",
                    format!(
                        "`{name}` sampler argument `{s_name}` must be a declared legacy sampler"
                    ),
                )
            })?;
            let samp_name = l
                .legacy_sampler_pairs
                .get(&tex.name)
                .cloned()
                .ok_or_else(|| {
                    l.err(
                        args[0].span,
                        "X3017",
                        format!("`{name}` expects a legacy sampler1D/2D/3D/CUBE resource"),
                    )
                })?;
            let samp = l.resources.get(&samp_name).cloned().ok_or_else(|| {
                l.err(
                    args[0].span,
                    "X3000",
                    format!("internal error: missing paired sampler for `{s_name}`"),
                )
            })?;
            (tex, samp, None)
        }
        ExprKind::Index(base, idx_expr) => {
            let ExprKind::Ident(s_name) = &base.kind else {
                return Err(l.err(
                    args[0].span,
                    "X3000",
                    format!("`{name}` sampler argument must be a declared legacy sampler or indexed array"),
                ));
            };
            let tex = l.lookup_resource(s_name).ok_or_else(|| {
                l.err(
                    args[0].span,
                    "X3000",
                    format!(
                        "`{name}` sampler argument `{s_name}` must be a declared legacy sampler"
                    ),
                )
            })?;
            let samp_name = l
                .legacy_sampler_pairs
                .get(&tex.name)
                .cloned()
                .ok_or_else(|| {
                    l.err(
                        args[0].span,
                        "X3017",
                        format!("`{name}` expects a legacy sampler1D/2D/3D/CUBE resource"),
                    )
                })?;
            let samp = l.resources.get(&samp_name).cloned().ok_or_else(|| {
                l.err(
                    args[0].span,
                    "X3000",
                    format!("internal error: missing paired sampler for `{s_name}`"),
                )
            })?;
            (tex, samp, Some(idx_expr.as_ref()))
        }
        _ => {
            return Err(l.err(
                args[0].span,
                "X3000",
                format!("`{name}` sampler argument must be a declared legacy sampler"),
            ));
        }
    };

    let dim_ok = matches!(
        (dim, &tex_res.ty),
        (LegacySamplerDim::D1, Ty::Texture1D(_))
            | (LegacySamplerDim::D2, Ty::Texture2D(_))
            | (LegacySamplerDim::D3, Ty::Texture3D(_))
            | (LegacySamplerDim::Cube, Ty::TextureCube(_))
    );
    if !dim_ok {
        return Err(l.err(
            args[0].span,
            "X3017",
            format!(
                "`{name}` sampler dimension does not match declaration of `{}`",
                tex_res.name
            ),
        ));
    }

    l.used_resources.insert(tex_res.name.clone());
    l.used_resources.insert(samp_res.name.clone());

    let (t_slot, s_slot, rel_reg, rel_val) = if let Some(idx_expr) = idx_expr_opt {
        let (idx_inner, _) = super::lower::peel_non_uniform(idx_expr);
        if let Some(ci) = eval_const_i32_scalar(idx_inner) {
            if let Some(len) = tex_res.array_len {
                if ci < 0 || (ci as usize) >= len {
                    return Err(l.err(
                        idx_expr.span,
                        "X3504",
                        format!(
                            "legacy sampler array index {ci} out of bounds for `{}`[{len}]",
                            tex_res.name
                        ),
                    ));
                }
            }
            (
                tex_res.slot.saturating_add(ci.max(0) as u32),
                samp_res.slot.saturating_add(ci.max(0) as u32),
                None,
                None,
            )
        } else {
            let iv = l.eval_expr(idx_inner)?;
            let iu = l.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), idx_expr.span)?;
            l.free_val(&iv);
            let r0 = iu.regs[0];
            (tex_res.slot, samp_res.slot, Some(r0), Some(iu))
        }
    } else {
        (tex_res.slot, samp_res.slot, None, None)
    };

    let coord_swz = match coord_comps {
        1 => [0, 0, 0, 0],
        2 => [0, 1, 0, 0],
        _ => [0, 1, 2, 3],
    };
    let dst = l.alloc_temp();
    let res = match mode {
        Mode::Proj => {
            let uv_v = l.eval_expr(&args[1])?;
            let uv4 = l.cast_val(&uv_v, &Ty::Vec(ScalarTy::Float, 4), args[1].span)?;
            l.free_val(&uv_v);
            let proj_coord = l.alloc_temp();
            let coord_mask = ((1u32 << u32::from(coord_comps)) - 1) as u8;
            l.sm5.emit_body(
                OP_DIV,
                false,
                false,
                &[
                    Op::dst_r(proj_coord, coord_mask),
                    Op::src_r(uv4.regs[0], coord_swz),
                    Op::src_r(uv4.regs[0], [3, 3, 3, 3]),
                ],
            );
            l.free_val(&uv4);
            l.sm5.emit_body_ext(
                OP_SAMPLE,
                0,
                false,
                false,
                None,
                &[
                    Op::dst_r(dst, 0xF),
                    Op::src_r(proj_coord, coord_swz),
                    l.op_t_rel(tex_res.sym_id, t_slot, [0, 1, 2, 3], rel_reg),
                    l.op_s_rel(samp_res.sym_id, s_slot, rel_reg),
                ],
            );
            l.free_regs(&[proj_coord]);
            Ok(Val {
                ty: Ty::Vec(ScalarTy::Float, 4),
                regs: vec![dst],
            })
        }
        Mode::Lod | Mode::Bias => {
            let uv_v = l.eval_expr(&args[1])?;
            let uv4 = l.cast_val(&uv_v, &Ty::Vec(ScalarTy::Float, 4), args[1].span)?;
            l.free_val(&uv_v);
            let op = if matches!(mode, Mode::Lod) {
                OP_SAMPLE_L
            } else {
                OP_SAMPLE_B
            };
            l.sm5.emit_body_ext(
                op,
                0,
                false,
                false,
                None,
                &[
                    Op::dst_r(dst, 0xF),
                    Op::src_r(uv4.regs[0], coord_swz),
                    l.op_t_rel(tex_res.sym_id, t_slot, [0, 1, 2, 3], rel_reg),
                    l.op_s_rel(samp_res.sym_id, s_slot, rel_reg),
                    Op::src_r(uv4.regs[0], [3, 3, 3, 3]),
                ],
            );
            l.free_val(&uv4);
            Ok(Val {
                ty: Ty::Vec(ScalarTy::Float, 4),
                regs: vec![dst],
            })
        }
        _ => {
            let coord_ty = if coord_comps == 1 {
                Ty::Scalar(ScalarTy::Float)
            } else {
                Ty::Vec(ScalarTy::Float, coord_comps)
            };
            let uv_v = l.eval_expr(&args[1])?;
            let uv = l.cast_val(&uv_v, &coord_ty, args[1].span)?;
            l.free_val(&uv_v);
            if use_grad {
                let ddx_v = l.eval_expr(&args[2])?;
                let ddx = l.cast_val(&ddx_v, &coord_ty, args[2].span)?;
                l.free_val(&ddx_v);
                let ddy_v = l.eval_expr(&args[3])?;
                let ddy = l.cast_val(&ddy_v, &coord_ty, args[3].span)?;
                l.free_val(&ddy_v);
                l.sm5.emit_body_ext(
                    OP_SAMPLE_D,
                    0,
                    false,
                    false,
                    None,
                    &[
                        Op::dst_r(dst, 0xF),
                        Op::src_r(uv.regs[0], coord_swz),
                        l.op_t_rel(tex_res.sym_id, t_slot, [0, 1, 2, 3], rel_reg),
                        l.op_s_rel(samp_res.sym_id, s_slot, rel_reg),
                        Op::src_r(ddx.regs[0], coord_swz),
                        Op::src_r(ddy.regs[0], coord_swz),
                    ],
                );
                l.free_val(&ddx);
                l.free_val(&ddy);
            } else {
                l.sm5.emit_body_ext(
                    OP_SAMPLE,
                    0,
                    false,
                    false,
                    None,
                    &[
                        Op::dst_r(dst, 0xF),
                        Op::src_r(uv.regs[0], coord_swz),
                        l.op_t_rel(tex_res.sym_id, t_slot, [0, 1, 2, 3], rel_reg),
                        l.op_s_rel(samp_res.sym_id, s_slot, rel_reg),
                    ],
                );
            }
            l.free_val(&uv);
            Ok(Val {
                ty: Ty::Vec(ScalarTy::Float, 4),
                regs: vec![dst],
            })
        }
    };
    if let Some(rv) = &rel_val {
        l.free_val(rv);
    }
    res
}

fn resolve_resource_by_expr(
    l: &mut Lowerer<'_>,
    expr: &Expr,
    span: Span,
) -> Result<super::lower::ResolvedResource, HlslCompileError> {
    l.resolve_resource_target(expr, span)
}

fn resolve_sampler_by_expr(
    l: &mut Lowerer<'_>,
    expr: &Expr,
    is_cmp_ctx: bool,
    span: Span,
) -> Result<(u32, u32, Option<u32>, Option<Val>), HlslCompileError> {
    let (inner, _) = super::lower::peel_non_uniform(expr);
    if let Some((ty, heap, idx_inner, nu)) = super::lower::peel_typed_descriptor_heap(inner) {
        if !matches!(ty, Ty::SamplerState { .. }) {
            return Err(l.err(
                span,
                "X3000",
                format!("{heap} cast target in sampler position must be SamplerState or SamplerComparisonState"),
            ));
        }
        let sval = l.eval_bindless_handle(ty, idx_inner, nu, span)?;
        let r0 = sval.regs[0];
        if let Some((rname, sym_id, slot)) = l.sampler_dyn_sources.get(&r0).cloned() {
            l.used_resources.insert(rname);
            return Ok((slot, sym_id, Some(r0), Some(sval)));
        }
        l.free_val(&sval);
    }
    if let Some(("SamplerDescriptorHeap", idx_inner, nu)) =
        super::lower::peel_descriptor_heap_index(inner)
    {
        let sty = Ty::SamplerState {
            comparison: is_cmp_ctx,
        };
        let sval = l.eval_bindless_handle(&sty, idx_inner, nu, span)?;
        let r0 = sval.regs[0];
        if let Some((rname, sym_id, slot)) = l.sampler_dyn_sources.get(&r0).cloned() {
            l.used_resources.insert(rname);
            return Ok((slot, sym_id, Some(r0), Some(sval)));
        }
        l.free_val(&sval);
    }
    if let ExprKind::Ident(name) = &inner.kind {
        if let Some(v) = l.lookup_var(name).cloned() {
            if matches!(v.ty, Ty::SamplerState { .. }) {
                if let Some(&r0) = v.regs.first() {
                    if let Some((rname, sym_id, slot)) = l.sampler_dyn_sources.get(&r0).cloned() {
                        l.used_resources.insert(rname);
                        return Ok((slot, sym_id, Some(r0), None));
                    }
                }
            }
        }
        if let Some(res) = l.lookup_resource(name) {
            if matches!(res.ty, Ty::SamplerState { .. }) {
                l.used_resources.insert(res.name);
                return Ok((res.slot, res.sym_id, None, None));
            }
            if let Some(samp_name) = l.legacy_sampler_pairs.get(&res.name).cloned() {
                if let Some(samp) = l.resources.get(&samp_name).cloned() {
                    l.used_resources.insert(samp.name);
                    return Ok((samp.slot, samp.sym_id, None, None));
                }
            }
        }
    } else if let ExprKind::Index(base, idx_expr) = &inner.kind {
        if let ExprKind::Ident(name) = &base.kind {
            if let Some(res) = l.lookup_resource(name) {
                let samp_opt = if matches!(res.ty, Ty::SamplerState { .. }) {
                    Some(res)
                } else {
                    l.legacy_sampler_pairs
                        .get(&res.name)
                        .and_then(|sn| l.resources.get(sn).cloned())
                };
                if let Some(res) = samp_opt {
                    l.used_resources.insert(res.name);
                    let (idx_inner, _) = super::lower::peel_non_uniform(idx_expr);
                    if let Some(ci) = eval_const_i32_scalar(idx_inner) {
                        if let Some(len) = res.array_len {
                            if ci < 0 || (ci as usize) >= len {
                                return Err(l.err(
                                    idx_expr.span,
                                    "X3504",
                                    format!(
                                        "sampler array index {ci} out of bounds for `{name}`[{len}]"
                                    ),
                                ));
                            }
                            return Ok((
                                res.slot.saturating_add(ci as u32),
                                res.sym_id,
                                None,
                                None,
                            ));
                        }
                    }
                    let iv = l.eval_expr(idx_inner)?;
                    let iu = l.cast_val(&iv, &Ty::Scalar(ScalarTy::Uint), span)?;
                    l.free_val(&iv);
                    let r0 = iu.regs[0];
                    return Ok((res.slot, res.sym_id, Some(r0), Some(iu)));
                }
            }
        }
    }
    Err(l.err(
        span,
        "X3000",
        "sampler argument must be a declared SamplerState or indexed sampler array",
    ))
}

fn eval_const_i32_scalar(expr: &Expr) -> Option<i32> {
    match &expr.kind {
        ExprKind::IntLit(v) | ExprKind::Int64Lit(v) => Some(*v as i32),
        ExprKind::UintLit(v) | ExprKind::Uint64Lit(v) => Some(*v as i32),
        ExprKind::Unary(UnaryOp::Neg, inner) => {
            eval_const_i32_scalar(inner).map(|v| v.wrapping_neg())
        }
        ExprKind::Unary(UnaryOp::Pos, inner) => eval_const_i32_scalar(inner),
        ExprKind::Cast(Ty::Scalar(ScalarTy::Int | ScalarTy::Uint), inner) => {
            eval_const_i32_scalar(inner)
        }
        _ => None,
    }
}

fn try_const_ivec_offset(expr: &Expr, comps: usize) -> Option<[i32; 3]> {
    match &expr.kind {
        ExprKind::Construct(Ty::Vec(ScalarTy::Int | ScalarTy::Uint, _), elems) => {
            let mut out = [0i32; 3];
            let mut vals = Vec::new();
            for e in elems {
                match &e.kind {
                    ExprKind::Construct(Ty::Vec(ScalarTy::Int | ScalarTy::Uint, _), sub) => {
                        for s in sub {
                            vals.push(eval_const_i32_scalar(s)?);
                        }
                    }
                    _ => vals.push(eval_const_i32_scalar(e)?),
                }
            }
            if vals.len() == 1 {
                for slot in out.iter_mut().take(comps) {
                    *slot = vals[0];
                }
                return Some(out);
            }
            if vals.len() < comps {
                return None;
            }
            out[..comps].copy_from_slice(&vals[..comps]);
            Some(out)
        }
        ExprKind::IntLit(_)
        | ExprKind::UintLit(_)
        | ExprKind::Int64Lit(_)
        | ExprKind::Uint64Lit(_)
        | ExprKind::Unary(_, _) => {
            let v = eval_const_i32_scalar(expr)?;
            let mut out = [0i32; 3];
            for slot in out.iter_mut().take(comps) {
                *slot = v;
            }
            Some(out)
        }
        _ => None,
    }
}

fn validate_tex_elem_ty(
    l: &Lowerer<'_>,
    elem: &Ty,
    ctx: &str,
    span: Span,
) -> Result<(), HlslCompileError> {
    match elem {
        Ty::Scalar(ScalarTy::Float | ScalarTy::Int | ScalarTy::Uint)
        | Ty::Vec(ScalarTy::Float | ScalarTy::Int | ScalarTy::Uint, 1..=4) => Ok(()),
        _ => Err(l.err(
            span,
            "X3017",
            format!("{ctx} only supports scalar/vector float, int, or uint elements"),
        )),
    }
}

fn write_u32_out_arg(
    l: &mut Lowerer<'_>,
    arg: &Expr,
    src_reg: u32,
    src_lane: u8,
    span: Span,
) -> Result<(), HlslCompileError> {
    let lv = l.resolve_lvalue(arg)?;
    if matches!(lv, super::lower::LValue::TgsmArray { .. }) {
        return Err(l.err(span, "X3025", "output cannot be a groupshared array"));
    }
    let target_ty = l.lvalue_target_ty(&lv);
    let tmp = l.alloc_temp();
    l.sm5.emit_body(
        OP_MOV,
        false,
        false,
        &[Op::dst_r(tmp, 0x1), Op::src_r(src_reg, [src_lane; 4])],
    );
    let raw_val = Val {
        ty: Ty::Scalar(ScalarTy::Uint),
        regs: vec![tmp],
    };
    let cast_val = l.cast_val(&raw_val, &target_ty, span)?;
    l.free_val(&raw_val);
    l.write_lvalue(lv, &cast_val, span)?;
    l.free_val(&cast_val);
    Ok(())
}

fn emit_wave_intrinsic(
    l: &mut Lowerer<'_>,
    name: &str,
    args: &[Expr],
    span: Span,
) -> Result<Val, HlslCompileError> {
    match name {
        "WaveGetLaneCount" | "WaveGetLaneIndex" | "WaveIsFirstLane" => {
            expect_arg_count(l, name, args, 0, span)?;
            let (op, ty) = match name {
                "WaveGetLaneCount" => (OP_WAVE_GET_LANE_COUNT, Ty::Scalar(ScalarTy::Uint)),
                "WaveGetLaneIndex" => (OP_WAVE_GET_LANE_INDEX, Ty::Scalar(ScalarTy::Uint)),
                _ => (OP_WAVE_IS_FIRST_LANE, Ty::Scalar(ScalarTy::Bool)),
            };
            let dst = l.alloc_temp();
            l.sm5.emit_body(op, false, false, &[Op::dst_r(dst, 0x1)]);
            Ok(Val {
                ty,
                regs: vec![dst],
            })
        }
        "WaveActiveAllTrue"
        | "WaveActiveAnyTrue"
        | "WaveActiveCountBits"
        | "WavePrefixCountBits" => {
            expect_arg_count(l, name, args, 1, span)?;
            let raw = l.eval_expr(&args[0])?;
            let b = l.cast_val(&raw, &Ty::Scalar(ScalarTy::Bool), args[0].span)?;
            l.free_val(&raw);
            let (op, ty) = match name {
                "WaveActiveAllTrue" => (OP_WAVE_ACTIVE_ALL_TRUE, Ty::Scalar(ScalarTy::Bool)),
                "WaveActiveAnyTrue" => (OP_WAVE_ACTIVE_ANY_TRUE, Ty::Scalar(ScalarTy::Bool)),
                "WaveActiveCountBits" => (OP_WAVE_ACTIVE_COUNT_BITS, Ty::Scalar(ScalarTy::Uint)),
                _ => (OP_WAVE_PREFIX_COUNT_BITS, Ty::Scalar(ScalarTy::Uint)),
            };
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                op,
                false,
                false,
                &[Op::dst_r(dst, 0x1), Op::src_r(b.regs[0], [0, 0, 0, 0])],
            );
            l.free_val(&b);
            Ok(Val {
                ty,
                regs: vec![dst],
            })
        }
        "WaveActiveBallot" => {
            expect_arg_count(l, name, args, 1, span)?;
            let raw = l.eval_expr(&args[0])?;
            let b = l.cast_val(&raw, &Ty::Scalar(ScalarTy::Bool), args[0].span)?;
            l.free_val(&raw);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_WAVE_ACTIVE_BALLOT,
                false,
                false,
                &[Op::dst_r(dst, 0xF), Op::src_r(b.regs[0], [0, 0, 0, 0])],
            );
            l.free_val(&b);
            Ok(Val {
                ty: Ty::Vec(ScalarTy::Uint, 4),
                regs: vec![dst],
            })
        }
        "WaveMatch" => {
            expect_arg_count(l, name, args, 1, span)?;
            let raw = l.eval_expr(&args[0])?;
            let n = match raw.ty {
                Ty::Scalar(_) => 1usize,
                Ty::Vec(_, c) => usize::from(c),
                _ => {
                    l.free_val(&raw);
                    return Err(l.err(
                        span,
                        "X3017",
                        "`WaveMatch` expects a scalar or vector argument",
                    ));
                }
            };
            let sk = match raw.ty.scalar_kind() {
                Some(s) => s,
                None => {
                    l.free_val(&raw);
                    return Err(l.err(
                        span,
                        "X3017",
                        "`WaveMatch` expects a scalar or vector argument",
                    ));
                }
            };
            let is_64 = matches!(sk, ScalarTy::Int64 | ScalarTy::Uint64 | ScalarTy::Double);
            let is_16 = matches!(sk, ScalarTy::Int16 | ScalarTy::Uint16 | ScalarTy::Float16);
            if is_64 && n > 2 {
                l.free_val(&raw);
                return Err(l.err(
                    span,
                    "X3017",
                    "`WaveMatch` supports up to 2-component 64-bit vectors in SM5 lowering",
                ));
            }
            let val = if sk == ScalarTy::Bool {
                let bool_ty = if n == 1 {
                    Ty::Scalar(ScalarTy::Bool)
                } else {
                    Ty::Vec(ScalarTy::Bool, n as u8)
                };
                let b = l.cast_val(&raw, &bool_ty, args[0].span)?;
                l.free_val(&raw);
                b
            } else {
                raw
            };
            let word_count = if is_64 { n * 2 } else { n } as u32;
            let meta = word_count | if is_16 { 0x100 } else { 0 };
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_WAVE_MATCH,
                false,
                false,
                &[
                    Op::dst_r(dst, 0xF),
                    Op::src_r(val.regs[0], [0, 1, 2, 3]),
                    Op::imm1(meta),
                ],
            );
            l.free_val(&val);
            Ok(Val {
                ty: Ty::Vec(ScalarTy::Uint, 4),
                regs: vec![dst],
            })
        }
        "WaveReadLaneAt" | "QuadReadLaneAt" => {
            expect_arg_count(l, name, args, 2, span)?;
            let val = l.eval_expr(&args[0])?;
            let sk = val.ty.scalar_kind().unwrap_or(ScalarTy::Uint);
            let is_64 = matches!(sk, ScalarTy::Int64 | ScalarTy::Uint64 | ScalarTy::Double);
            let lane_raw = l.eval_expr(&args[1])?;
            let lane = l.cast_val(&lane_raw, &Ty::Scalar(ScalarTy::Uint), args[1].span)?;
            l.free_val(&lane_raw);
            let mask = ty_mask(&val.ty);
            let op = if name == "QuadReadLaneAt" {
                match sk {
                    ScalarTy::Int64 | ScalarTy::Uint64 => OP_QUAD_READ_LANE_AT_64,
                    ScalarTy::Double => OP_QUAD_READ_LANE_AT_F64,
                    ScalarTy::Int16 => OP_QUAD_READ_LANE_AT_I16,
                    ScalarTy::Uint16 => OP_QUAD_READ_LANE_AT_U16,
                    ScalarTy::Float16 => OP_QUAD_READ_LANE_AT_F16,
                    _ => OP_QUAD_READ_LANE_AT,
                }
            } else {
                match sk {
                    ScalarTy::Int64 | ScalarTy::Uint64 => OP_WAVE_READ_LANE_AT_64,
                    ScalarTy::Double => OP_WAVE_READ_LANE_AT_F64,
                    ScalarTy::Int16 => OP_WAVE_READ_LANE_AT_I16,
                    ScalarTy::Uint16 => OP_WAVE_READ_LANE_AT_U16,
                    ScalarTy::Float16 => OP_WAVE_READ_LANE_AT_F16,
                    _ => OP_WAVE_READ_LANE_AT,
                }
            };
            let mut regs = Vec::with_capacity(val.regs.len());
            for (i, &src_reg) in val.regs.iter().enumerate() {
                let dst = l.alloc_temp();
                let rmask = if is_64 {
                    f64_reg_mask(&val.ty, i)
                } else {
                    mask
                };
                l.sm5.emit_body(
                    op,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, rmask),
                        Op::src_r(src_reg, [0, 1, 2, 3]),
                        Op::src_r(lane.regs[0], [0, 0, 0, 0]),
                    ],
                );
                regs.push(dst);
            }
            let out_ty = val.ty.clone();
            l.free_val(&val);
            l.free_val(&lane);
            Ok(Val { ty: out_ty, regs })
        }
        "WaveReadLaneFirst"
        | "QuadReadAcrossX"
        | "QuadReadAcrossY"
        | "QuadReadAcrossDiagonal"
        | "QuadSwapX"
        | "QuadSwapY"
        | "QuadSwapDiagonal" => {
            expect_arg_count(l, name, args, 1, span)?;
            let val = l.eval_expr(&args[0])?;
            let sk = val.ty.scalar_kind().unwrap_or(ScalarTy::Uint);
            let is_64 = matches!(sk, ScalarTy::Int64 | ScalarTy::Uint64 | ScalarTy::Double);
            let op = match name {
                "WaveReadLaneFirst" => match sk {
                    ScalarTy::Int64 | ScalarTy::Uint64 => OP_WAVE_READ_LANE_FIRST_64,
                    ScalarTy::Double => OP_WAVE_READ_LANE_FIRST_F64,
                    ScalarTy::Int16 => OP_WAVE_READ_LANE_FIRST_I16,
                    ScalarTy::Uint16 => OP_WAVE_READ_LANE_FIRST_U16,
                    ScalarTy::Float16 => OP_WAVE_READ_LANE_FIRST_F16,
                    _ => OP_WAVE_READ_LANE_FIRST,
                },
                "QuadReadAcrossX" | "QuadSwapX" => match sk {
                    ScalarTy::Int64 | ScalarTy::Uint64 => OP_QUAD_READ_ACROSS_X_64,
                    ScalarTy::Double => OP_QUAD_READ_ACROSS_X_F64,
                    ScalarTy::Int16 => OP_QUAD_READ_ACROSS_X_I16,
                    ScalarTy::Uint16 => OP_QUAD_READ_ACROSS_X_U16,
                    ScalarTy::Float16 => OP_QUAD_READ_ACROSS_X_F16,
                    _ => OP_QUAD_READ_ACROSS_X,
                },
                "QuadReadAcrossY" | "QuadSwapY" => match sk {
                    ScalarTy::Int64 | ScalarTy::Uint64 => OP_QUAD_READ_ACROSS_Y_64,
                    ScalarTy::Double => OP_QUAD_READ_ACROSS_Y_F64,
                    ScalarTy::Int16 => OP_QUAD_READ_ACROSS_Y_I16,
                    ScalarTy::Uint16 => OP_QUAD_READ_ACROSS_Y_U16,
                    ScalarTy::Float16 => OP_QUAD_READ_ACROSS_Y_F16,
                    _ => OP_QUAD_READ_ACROSS_Y,
                },
                _ => match sk {
                    ScalarTy::Int64 | ScalarTy::Uint64 => OP_QUAD_READ_ACROSS_DIAG_64,
                    ScalarTy::Double => OP_QUAD_READ_ACROSS_DIAG_F64,
                    ScalarTy::Int16 => OP_QUAD_READ_ACROSS_DIAG_I16,
                    ScalarTy::Uint16 => OP_QUAD_READ_ACROSS_DIAG_U16,
                    ScalarTy::Float16 => OP_QUAD_READ_ACROSS_DIAG_F16,
                    _ => OP_QUAD_READ_ACROSS_DIAG,
                },
            };
            let mask = ty_mask(&val.ty);
            let mut regs = Vec::with_capacity(val.regs.len());
            for (i, &src_reg) in val.regs.iter().enumerate() {
                let dst = l.alloc_temp();
                let rmask = if is_64 {
                    f64_reg_mask(&val.ty, i)
                } else {
                    mask
                };
                l.sm5.emit_body(
                    op,
                    false,
                    false,
                    &[Op::dst_r(dst, rmask), Op::src_r(src_reg, [0, 1, 2, 3])],
                );
                regs.push(dst);
            }
            let out_ty = val.ty.clone();
            l.free_val(&val);
            Ok(Val { ty: out_ty, regs })
        }
        "WaveActiveAllEqual" => {
            expect_arg_count(l, name, args, 1, span)?;
            let val = l.eval_expr(&args[0])?;
            let out_ty = match val.ty {
                Ty::Vec(_, n) => Ty::Vec(ScalarTy::Bool, n),
                _ => Ty::Scalar(ScalarTy::Bool),
            };
            let mask = ty_mask(&val.ty);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_WAVE_ACTIVE_ALL_EQUAL,
                false,
                false,
                &[Op::dst_r(dst, mask), Op::src_r(val.regs[0], [0, 1, 2, 3])],
            );
            l.free_val(&val);
            Ok(Val {
                ty: out_ty,
                regs: vec![dst],
            })
        }
        "WaveActiveSum" | "WaveActiveProduct" | "WaveActiveMin" | "WaveActiveMax"
        | "WavePrefixSum" | "WavePrefixProduct" => {
            expect_arg_count(l, name, args, 1, span)?;
            let val = l.eval_expr(&args[0])?;
            let sk = match val.ty.scalar_kind() {
                Some(
                    s @ (ScalarTy::Float16
                    | ScalarTy::Float
                    | ScalarTy::Double
                    | ScalarTy::Int16
                    | ScalarTy::Uint16
                    | ScalarTy::Int
                    | ScalarTy::Uint
                    | ScalarTy::Int64
                    | ScalarTy::Uint64),
                ) => s,
                _ => {
                    l.free_val(&val);
                    return Err(l.err(
                        span,
                        "X3017",
                        format!("`{name}` expects numeric scalar/vector"),
                    ));
                }
            };
            let is_64 = matches!(sk, ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64);
            if is_64 && matches!(val.ty, Ty::Vec(_, n) if n > 2) {
                l.free_val(&val);
                return Err(l.err(
                    span,
                    "X3017",
                    format!("`{name}` supports up to 2-component 64-bit vectors in SM5 lowering"),
                ));
            }
            let op = match (name, sk) {
                ("WaveActiveSum", ScalarTy::Float16) => OP_WAVE_ACTIVE_F16SUM,
                ("WaveActiveSum", ScalarTy::Float) => OP_WAVE_ACTIVE_FSUM,
                ("WaveActiveSum", ScalarTy::Double) => OP_WAVE_ACTIVE_DSUM,
                ("WaveActiveSum", ScalarTy::Int16 | ScalarTy::Uint16) => OP_WAVE_ACTIVE_I16SUM,
                ("WaveActiveSum", ScalarTy::Int64 | ScalarTy::Uint64) => OP_WAVE_ACTIVE_I64SUM,
                ("WaveActiveSum", _) => OP_WAVE_ACTIVE_ISUM,
                ("WaveActiveProduct", ScalarTy::Float16) => OP_WAVE_ACTIVE_F16MUL,
                ("WaveActiveProduct", ScalarTy::Float) => OP_WAVE_ACTIVE_FMUL,
                ("WaveActiveProduct", ScalarTy::Double) => OP_WAVE_ACTIVE_DMUL,
                ("WaveActiveProduct", ScalarTy::Int16 | ScalarTy::Uint16) => OP_WAVE_ACTIVE_I16MUL,
                ("WaveActiveProduct", ScalarTy::Int64 | ScalarTy::Uint64) => OP_WAVE_ACTIVE_I64MUL,
                ("WaveActiveProduct", _) => OP_WAVE_ACTIVE_IMUL,
                ("WaveActiveMin", ScalarTy::Float16) => OP_WAVE_ACTIVE_F16MIN,
                ("WaveActiveMin", ScalarTy::Float) => OP_WAVE_ACTIVE_FMIN,
                ("WaveActiveMin", ScalarTy::Double) => OP_WAVE_ACTIVE_DMIN,
                ("WaveActiveMin", ScalarTy::Int16) => OP_WAVE_ACTIVE_I16SMIN,
                ("WaveActiveMin", ScalarTy::Uint16) => OP_WAVE_ACTIVE_U16MIN,
                ("WaveActiveMin", ScalarTy::Int64) => OP_WAVE_ACTIVE_I64SMIN,
                ("WaveActiveMin", ScalarTy::Uint64) => OP_WAVE_ACTIVE_U64MIN,
                ("WaveActiveMin", ScalarTy::Int) => OP_WAVE_ACTIVE_SMIN,
                ("WaveActiveMin", _) => OP_WAVE_ACTIVE_UMIN,
                ("WaveActiveMax", ScalarTy::Float16) => OP_WAVE_ACTIVE_F16MAX,
                ("WaveActiveMax", ScalarTy::Float) => OP_WAVE_ACTIVE_FMAX,
                ("WaveActiveMax", ScalarTy::Double) => OP_WAVE_ACTIVE_DMAX,
                ("WaveActiveMax", ScalarTy::Int16) => OP_WAVE_ACTIVE_I16SMAX,
                ("WaveActiveMax", ScalarTy::Uint16) => OP_WAVE_ACTIVE_U16MAX,
                ("WaveActiveMax", ScalarTy::Int64) => OP_WAVE_ACTIVE_I64SMAX,
                ("WaveActiveMax", ScalarTy::Uint64) => OP_WAVE_ACTIVE_U64MAX,
                ("WaveActiveMax", ScalarTy::Int) => OP_WAVE_ACTIVE_SMAX,
                ("WaveActiveMax", _) => OP_WAVE_ACTIVE_UMAX,
                ("WavePrefixSum", ScalarTy::Float16) => OP_WAVE_PREFIX_F16SUM,
                ("WavePrefixSum", ScalarTy::Float) => OP_WAVE_PREFIX_FSUM,
                ("WavePrefixSum", ScalarTy::Double) => OP_WAVE_PREFIX_DSUM,
                ("WavePrefixSum", ScalarTy::Int16 | ScalarTy::Uint16) => OP_WAVE_PREFIX_I16SUM,
                ("WavePrefixSum", ScalarTy::Int64 | ScalarTy::Uint64) => OP_WAVE_PREFIX_I64SUM,
                ("WavePrefixSum", _) => OP_WAVE_PREFIX_ISUM,
                ("WavePrefixProduct", ScalarTy::Float16) => OP_WAVE_PREFIX_F16MUL,
                ("WavePrefixProduct", ScalarTy::Float) => OP_WAVE_PREFIX_FMUL,
                ("WavePrefixProduct", ScalarTy::Double) => OP_WAVE_PREFIX_DMUL,
                ("WavePrefixProduct", ScalarTy::Int16 | ScalarTy::Uint16) => OP_WAVE_PREFIX_I16MUL,
                ("WavePrefixProduct", ScalarTy::Int64 | ScalarTy::Uint64) => OP_WAVE_PREFIX_I64MUL,
                ("WavePrefixProduct", _) => OP_WAVE_PREFIX_IMUL,
                _ => unreachable!(),
            };
            let mask = ty_mask(&val.ty);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                op,
                false,
                false,
                &[Op::dst_r(dst, mask), Op::src_r(val.regs[0], [0, 1, 2, 3])],
            );
            let out_ty = val.ty.clone();
            l.free_val(&val);
            Ok(Val {
                ty: out_ty,
                regs: vec![dst],
            })
        }
        "WaveActiveBitAnd" | "WaveActiveBitOr" | "WaveActiveBitXor" => {
            expect_arg_count(l, name, args, 1, span)?;
            let val = l.eval_expr(&args[0])?;
            let sk = match val.ty.scalar_kind() {
                Some(
                    s @ (ScalarTy::Int16
                    | ScalarTy::Uint16
                    | ScalarTy::Int
                    | ScalarTy::Uint
                    | ScalarTy::Int64
                    | ScalarTy::Uint64),
                ) => s,
                _ => {
                    l.free_val(&val);
                    return Err(l.err(
                        span,
                        "X3017",
                        format!("`{name}` expects integer scalar/vector"),
                    ));
                }
            };
            let is_64 = matches!(sk, ScalarTy::Int64 | ScalarTy::Uint64);
            if is_64 && matches!(val.ty, Ty::Vec(_, n) if n > 2) {
                l.free_val(&val);
                return Err(l.err(
                    span,
                    "X3017",
                    format!("`{name}` supports up to 2-component 64-bit vectors in SM5 lowering"),
                ));
            }
            let op = match (name, sk) {
                ("WaveActiveBitAnd", ScalarTy::Int16 | ScalarTy::Uint16) => OP_WAVE_ACTIVE_I16AND,
                ("WaveActiveBitAnd", ScalarTy::Int64 | ScalarTy::Uint64) => OP_WAVE_ACTIVE_I64AND,
                ("WaveActiveBitAnd", _) => OP_WAVE_ACTIVE_AND,
                ("WaveActiveBitOr", ScalarTy::Int16 | ScalarTy::Uint16) => OP_WAVE_ACTIVE_I16OR,
                ("WaveActiveBitOr", ScalarTy::Int64 | ScalarTy::Uint64) => OP_WAVE_ACTIVE_I64OR,
                ("WaveActiveBitOr", _) => OP_WAVE_ACTIVE_OR,
                ("WaveActiveBitXor", ScalarTy::Int16 | ScalarTy::Uint16) => OP_WAVE_ACTIVE_I16XOR,
                ("WaveActiveBitXor", ScalarTy::Int64 | ScalarTy::Uint64) => OP_WAVE_ACTIVE_I64XOR,
                _ => OP_WAVE_ACTIVE_XOR,
            };
            let mask = ty_mask(&val.ty);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                op,
                false,
                false,
                &[Op::dst_r(dst, mask), Op::src_r(val.regs[0], [0, 1, 2, 3])],
            );
            let out_ty = val.ty.clone();
            l.free_val(&val);
            Ok(Val {
                ty: out_ty,
                regs: vec![dst],
            })
        }
        "WaveMultiPrefixCountBits" => {
            expect_arg_count(l, name, args, 2, span)?;
            let raw = l.eval_expr(&args[0])?;
            let b = l.cast_val(&raw, &Ty::Scalar(ScalarTy::Bool), args[0].span)?;
            l.free_val(&raw);
            let mask_raw = l.eval_expr(&args[1])?;
            let mask_u4 = l.cast_val(&mask_raw, &Ty::Vec(ScalarTy::Uint, 4), args[1].span)?;
            l.free_val(&mask_raw);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                OP_WAVE_MULTI_PREFIX_COUNT_BITS,
                false,
                false,
                &[
                    Op::dst_r(dst, 0x1),
                    Op::src_r(b.regs[0], [0, 0, 0, 0]),
                    Op::src_r(mask_u4.regs[0], [0, 1, 2, 3]),
                ],
            );
            l.free_val(&b);
            l.free_val(&mask_u4);
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Uint),
                regs: vec![dst],
            })
        }
        "WaveMultiPrefixSum"
        | "WaveMultiPrefixProduct"
        | "WaveMultiPrefixBitAnd"
        | "WaveMultiPrefixBitOr"
        | "WaveMultiPrefixBitXor" => {
            expect_arg_count(l, name, args, 2, span)?;
            let val = l.eval_expr(&args[0])?;
            let is_bit_op = matches!(
                name,
                "WaveMultiPrefixBitAnd" | "WaveMultiPrefixBitOr" | "WaveMultiPrefixBitXor"
            );
            let sk = match val.ty.scalar_kind() {
                Some(
                    s @ (ScalarTy::Int
                    | ScalarTy::Uint
                    | ScalarTy::Int16
                    | ScalarTy::Uint16
                    | ScalarTy::Int64
                    | ScalarTy::Uint64),
                ) => s,
                Some(s @ (ScalarTy::Float16 | ScalarTy::Float | ScalarTy::Double))
                    if !is_bit_op =>
                {
                    s
                }
                _ => {
                    l.free_val(&val);
                    let kind_desc = if is_bit_op {
                        "int, uint, min16int/int16_t, min16uint/uint16_t, int64_t, or uint64_t"
                    } else {
                        "float16_t, float, double, int, uint, int16_t, uint16_t, int64_t, or uint64_t"
                    };
                    return Err(l.err(
                        span,
                        "X3017",
                        format!("`{name}` expects {kind_desc} scalar/vector"),
                    ));
                }
            };
            let is_64 = matches!(sk, ScalarTy::Double | ScalarTy::Int64 | ScalarTy::Uint64);
            if is_64 && matches!(val.ty, Ty::Vec(_, n) if n > 2) {
                l.free_val(&val);
                return Err(l.err(
                    span,
                    "X3017",
                    format!("`{name}` supports up to 2-component 64-bit vectors in SM5 lowering"),
                ));
            }
            let mask_raw = l.eval_expr(&args[1])?;
            let mask_u4 = l.cast_val(&mask_raw, &Ty::Vec(ScalarTy::Uint, 4), args[1].span)?;
            l.free_val(&mask_raw);
            let op = match (name, sk) {
                ("WaveMultiPrefixSum", ScalarTy::Float | ScalarTy::Float16) => {
                    OP_WAVE_MULTI_PREFIX_FSUM
                }
                ("WaveMultiPrefixSum", ScalarTy::Double) => OP_WAVE_MULTI_PREFIX_DSUM,
                ("WaveMultiPrefixSum", ScalarTy::Int64 | ScalarTy::Uint64) => {
                    OP_WAVE_MULTI_PREFIX_I64SUM
                }
                ("WaveMultiPrefixSum", _) => OP_WAVE_MULTI_PREFIX_ISUM,
                ("WaveMultiPrefixProduct", ScalarTy::Float | ScalarTy::Float16) => {
                    OP_WAVE_MULTI_PREFIX_FMUL
                }
                ("WaveMultiPrefixProduct", ScalarTy::Double) => OP_WAVE_MULTI_PREFIX_DMUL,
                ("WaveMultiPrefixProduct", ScalarTy::Int64 | ScalarTy::Uint64) => {
                    OP_WAVE_MULTI_PREFIX_I64MUL
                }
                ("WaveMultiPrefixProduct", _) => OP_WAVE_MULTI_PREFIX_IMUL,
                ("WaveMultiPrefixBitAnd", ScalarTy::Int64 | ScalarTy::Uint64) => {
                    OP_WAVE_MULTI_PREFIX_I64AND
                }
                ("WaveMultiPrefixBitAnd", _) => OP_WAVE_MULTI_PREFIX_AND,
                ("WaveMultiPrefixBitOr", ScalarTy::Int64 | ScalarTy::Uint64) => {
                    OP_WAVE_MULTI_PREFIX_I64OR
                }
                ("WaveMultiPrefixBitOr", _) => OP_WAVE_MULTI_PREFIX_OR,
                ("WaveMultiPrefixBitXor", ScalarTy::Int64 | ScalarTy::Uint64) => {
                    OP_WAVE_MULTI_PREFIX_I64XOR
                }
                ("WaveMultiPrefixBitXor", _) => OP_WAVE_MULTI_PREFIX_XOR,
                _ => unreachable!(),
            };
            let wmask = ty_mask(&val.ty);
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                op,
                false,
                false,
                &[
                    Op::dst_r(dst, wmask),
                    Op::src_r(val.regs[0], [0, 1, 2, 3]),
                    Op::src_r(mask_u4.regs[0], [0, 1, 2, 3]),
                ],
            );
            l.narrow_int16_reg(sk, dst, wmask);
            let out_ty = val.ty.clone();
            l.free_val(&val);
            l.free_val(&mask_u4);
            Ok(Val {
                ty: out_ty,
                regs: vec![dst],
            })
        }
        _ => unreachable!(),
    }
}

fn emit_interlocked(
    l: &mut Lowerer<'_>,
    name: &str,
    args: &[Expr],
    span: Span,
) -> Result<Val, HlslCompileError> {
    if args.is_empty() {
        return Err(l.err(
            span,
            "X3013",
            format!("`{name}` expects destination argument"),
        ));
    }
    let dest_lv = l.resolve_lvalue(&args[0])?;
    let (res_op, rel_reg, addr_reg, free_addr, elem_ty) = match dest_lv {
        super::lower::LValue::StructBuf {
            is_uav: _,
            is_tgsm,
            sym_id,
            slot,
            rel_reg,
            idx_reg,
            byte_off,
            dyn_byte_off,
            ty,
            mask,
        } => {
            let (eff_byte_off, eff_ty) = match mask {
                None => (byte_off, ty),
                Some(ref lanes) if lanes.len() == 1 => {
                    let s = ty.scalar_kind().unwrap_or(ScalarTy::Uint);
                    let elem_bytes = if super::lower::is_64bit_scalar(s) {
                        8u32
                    } else {
                        4u32
                    };
                    (byte_off + u32::from(lanes[0]) * elem_bytes, Ty::Scalar(s))
                }
                Some(_) => {
                    return Err(l.err(
                        args[0].span,
                        "X3025",
                        format!(
                            "`{name}` destination swizzle must select a single scalar component"
                        ),
                    ));
                }
            };
            let addr = l.alloc_temp();
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[Op::dst_r(addr, 0x1), Op::src_r(idx_reg, [0, 0, 0, 0])],
            );
            if let Some(dreg) = dyn_byte_off {
                if eff_byte_off == 0 {
                    l.sm5.emit_body(
                        OP_MOV,
                        false,
                        false,
                        &[Op::dst_r(addr, 0x2), Op::src_r(dreg, [0, 0, 0, 0])],
                    );
                } else {
                    l.sm5.emit_body(
                        OP_IADD,
                        false,
                        false,
                        &[
                            Op::dst_r(addr, 0x2),
                            Op::src_r(dreg, [0, 0, 0, 0]),
                            Op::imm1(eff_byte_off),
                        ],
                    );
                }
                l.free_regs(&[dreg]);
            } else {
                l.sm5.emit_body(
                    OP_MOV,
                    false,
                    false,
                    &[Op::dst_r(addr, 0x2), Op::imm1(eff_byte_off)],
                );
            }
            l.free_regs(&[idx_reg]);
            let op = if is_tgsm {
                Op::res_g_dst(slot, 0x1)
            } else {
                l.op_u_dst_rel(sym_id, slot, 0x1, rel_reg)
            };
            (op, rel_reg, addr, true, eff_ty)
        }
        super::lower::LValue::UavTyped {
            sym_id,
            slot,
            rel_reg,
            coord_reg,
            coord_comps: _,
            elem_ty,
            mask,
        } => {
            if let Some(ref lanes) = mask {
                if lanes.len() != 1 || lanes[0] != 0 {
                    return Err(l.err(
                        args[0].span,
                        "X3025",
                        format!("`{name}` destination swizzle on typed UAV must select `.x`"),
                    ));
                }
            }
            if !matches!(
                elem_ty,
                Ty::Scalar(ScalarTy::Int | ScalarTy::Uint | ScalarTy::Int64 | ScalarTy::Uint64)
            ) {
                return Err(l.err(
                    args[0].span,
                    "X3025",
                    format!(
                        "`{name}` on typed UAV requires scalar int, uint, int64_t, or uint64_t element type"
                    ),
                ));
            }
            (
                l.op_u_dst_rel(sym_id, slot, 0x1, rel_reg),
                rel_reg,
                coord_reg,
                true,
                elem_ty,
            )
        }
        _ => {
            return Err(l.err(
                args[0].span,
                "X3025",
                format!("`{name}` destination must be a RWStructuredBuffer, groupshared array, RWBuffer, or RWTexture element"),
            ));
        }
    };
    let out = emit_interlocked_op(
        l,
        name,
        res_op,
        addr_reg,
        free_addr,
        elem_ty,
        &args[1..],
        span,
    );
    if let Some(rr) = rel_reg {
        l.free_regs(&[rr]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn emit_interlocked_op(
    l: &mut Lowerer<'_>,
    name: &str,
    res_op: Op,
    addr_reg: u32,
    free_addr: bool,
    elem_ty: Ty,
    args: &[Expr],
    span: Span,
) -> Result<Val, HlslCompileError> {
    let elem_is_64 = matches!(
        elem_ty.scalar_kind(),
        Some(ScalarTy::Int64 | ScalarTy::Uint64)
    );
    if name.ends_with("64") && !elem_is_64 {
        return Err(l.err(
            span,
            "X3025",
            format!("`{name}` requires a 64-bit integer (int64_t or uint64_t) target"),
        ));
    }
    let is_64 = elem_is_64;
    let base_name = name.strip_suffix("64").unwrap_or(name);
    let is_cmp_store = base_name == "InterlockedCompareStore";
    let is_cmp_exch = base_name == "InterlockedCompareExchange";
    let is_exch = base_name == "InterlockedExchange";
    let has_orig = if is_cmp_store {
        expect_arg_count(l, name, args, 2, span)?;
        false
    } else if is_cmp_exch {
        expect_arg_count(l, name, args, 3, span)?;
        true
    } else if is_exch {
        expect_arg_count(l, name, args, 2, span)?;
        true
    } else {
        if args.len() != 1 && args.len() != 2 {
            return Err(l.err(
                span,
                "X3013",
                format!(
                    "`{name}` expects 2 or 3 argument(s), got {}",
                    args.len() + 1
                ),
            ));
        }
        args.len() == 2
    };

    let is_float = elem_ty.scalar_kind() == Some(ScalarTy::Float);
    let is_signed = matches!(
        elem_ty.scalar_kind(),
        Some(ScalarTy::Int | ScalarTy::Int64 | ScalarTy::Int16)
    );
    let val_ty = if is_64 {
        if is_signed {
            Ty::Scalar(ScalarTy::Int64)
        } else {
            Ty::Scalar(ScalarTy::Uint64)
        }
    } else if is_signed {
        Ty::Scalar(ScalarTy::Int)
    } else {
        Ty::Scalar(ScalarTy::Uint)
    };
    let val_mask = if is_64 { 0x3 } else { 0x1 };
    let val_swiz = if is_64 { [0, 1, 0, 1] } else { [0, 0, 0, 0] };
    // For float targets in HLSL Interlocked* ops, reinterpret float bits as uint (asuint/asfloat)
    // rather than performing a numeric float-to-uint conversion.
    let coerce_ty = if is_float && !is_64 {
        Ty::Scalar(ScalarTy::Float)
    } else {
        val_ty.clone()
    };
    let v0_raw = l.eval_expr(&args[0])?;
    let mut v0 = l.cast_val(&v0_raw, &coerce_ty, args[0].span)?;
    l.free_val(&v0_raw);
    if is_float && !is_64 {
        v0.ty = val_ty.clone();
    }

    let v1_opt = if is_cmp_store || is_cmp_exch {
        let v1_raw = l.eval_expr(&args[1])?;
        let mut v1 = l.cast_val(&v1_raw, &coerce_ty, args[1].span)?;
        l.free_val(&v1_raw);
        if is_float && !is_64 {
            v1.ty = val_ty.clone();
        }
        Some(v1)
    } else {
        None
    };

    if has_orig {
        let op = if is_64 {
            match (base_name, is_signed) {
                ("InterlockedAdd", _) => OP_IMM_ATOMIC64_IADD,
                ("InterlockedAnd", _) => OP_IMM_ATOMIC64_AND,
                ("InterlockedOr", _) => OP_IMM_ATOMIC64_OR,
                ("InterlockedXor", _) => OP_IMM_ATOMIC64_XOR,
                ("InterlockedExchange", _) => OP_IMM_ATOMIC64_EXCH,
                ("InterlockedCompareExchange", _) => OP_IMM_ATOMIC64_CMP_EXCH,
                ("InterlockedMin", true) => OP_IMM_ATOMIC64_IMIN,
                ("InterlockedMin", false) => OP_IMM_ATOMIC64_UMIN,
                ("InterlockedMax", true) => OP_IMM_ATOMIC64_IMAX,
                ("InterlockedMax", false) => OP_IMM_ATOMIC64_UMAX,
                _ => unreachable!(),
            }
        } else {
            match (base_name, is_signed) {
                ("InterlockedAdd", _) => OP_IMM_ATOMIC_IADD,
                ("InterlockedAnd", _) => OP_IMM_ATOMIC_AND,
                ("InterlockedOr", _) => OP_IMM_ATOMIC_OR,
                ("InterlockedXor", _) => OP_IMM_ATOMIC_XOR,
                ("InterlockedExchange", _) => OP_IMM_ATOMIC_EXCH,
                ("InterlockedCompareExchange", _) => OP_IMM_ATOMIC_CMP_EXCH,
                ("InterlockedMin", true) => OP_IMM_ATOMIC_IMIN,
                ("InterlockedMin", false) => OP_IMM_ATOMIC_UMIN,
                ("InterlockedMax", true) => OP_IMM_ATOMIC_IMAX,
                ("InterlockedMax", false) => OP_IMM_ATOMIC_UMAX,
                _ => unreachable!(),
            }
        };
        let orig_tmp = l.alloc_temp();
        if let Some(ref v1) = v1_opt {
            l.sm5.emit_body(
                op,
                false,
                false,
                &[
                    Op::dst_r(orig_tmp, val_mask),
                    res_op,
                    Op::src_r(addr_reg, [0, 1, 2, 3]),
                    Op::src_r(v0.regs[0], val_swiz),
                    Op::src_r(v1.regs[0], val_swiz),
                ],
            );
        } else {
            l.sm5.emit_body(
                op,
                false,
                false,
                &[
                    Op::dst_r(orig_tmp, val_mask),
                    res_op,
                    Op::src_r(addr_reg, [0, 1, 2, 3]),
                    Op::src_r(v0.regs[0], val_swiz),
                ],
            );
        }
        let orig_idx = if is_cmp_exch { 2 } else { 1 };
        let orig_lv = l.resolve_lvalue(&args[orig_idx])?;
        let orig_val = Val {
            ty: if is_float && !is_64 {
                Ty::Scalar(ScalarTy::Float)
            } else {
                val_ty
            },
            regs: vec![orig_tmp],
        };
        l.write_lvalue(orig_lv, &orig_val, args[orig_idx].span)?;
        l.free_val(&orig_val);
    } else {
        let op = if is_64 {
            match (base_name, is_signed) {
                ("InterlockedAdd", _) => OP_ATOMIC64_IADD,
                ("InterlockedAnd", _) => OP_ATOMIC64_AND,
                ("InterlockedOr", _) => OP_ATOMIC64_OR,
                ("InterlockedXor", _) => OP_ATOMIC64_XOR,
                ("InterlockedCompareStore", _) => OP_ATOMIC64_CMP_STORE,
                ("InterlockedMin", true) => OP_ATOMIC64_IMIN,
                ("InterlockedMin", false) => OP_ATOMIC64_UMIN,
                ("InterlockedMax", true) => OP_ATOMIC64_IMAX,
                ("InterlockedMax", false) => OP_ATOMIC64_UMAX,
                _ => unreachable!(),
            }
        } else {
            match (base_name, is_signed) {
                ("InterlockedAdd", _) => OP_ATOMIC_IADD,
                ("InterlockedAnd", _) => OP_ATOMIC_AND,
                ("InterlockedOr", _) => OP_ATOMIC_OR,
                ("InterlockedXor", _) => OP_ATOMIC_XOR,
                ("InterlockedCompareStore", _) => OP_ATOMIC_CMP_STORE,
                ("InterlockedMin", true) => OP_ATOMIC_IMIN,
                ("InterlockedMin", false) => OP_ATOMIC_UMIN,
                ("InterlockedMax", true) => OP_ATOMIC_IMAX,
                ("InterlockedMax", false) => OP_ATOMIC_UMAX,
                _ => unreachable!(),
            }
        };
        if let Some(ref v1) = v1_opt {
            l.sm5.emit_body(
                op,
                false,
                false,
                &[
                    res_op,
                    Op::src_r(addr_reg, [0, 1, 2, 3]),
                    Op::src_r(v0.regs[0], val_swiz),
                    Op::src_r(v1.regs[0], val_swiz),
                ],
            );
        } else {
            l.sm5.emit_body(
                op,
                false,
                false,
                &[
                    res_op,
                    Op::src_r(addr_reg, [0, 1, 2, 3]),
                    Op::src_r(v0.regs[0], val_swiz),
                ],
            );
        }
    }

    l.free_val(&v0);
    if let Some(v1) = v1_opt {
        l.free_val(&v1);
    }
    if free_addr {
        l.free_regs(&[addr_reg]);
    }
    Ok(Val {
        ty: Ty::Scalar(ScalarTy::Void),
        regs: Vec::new(),
    })
}

struct ResTarget<'a> {
    label: &'a str,
    sym_id: u32,
    slot: u32,
    rel_reg: Option<u32>,
    coord_comps: u8,
    is_uav: bool,
}

fn try_split_status_arg<'a>(
    l: &mut Lowerer<'_>,
    args: &'a [Expr],
    min_status_len: usize,
    force_status_len: Option<usize>,
) -> (&'a [Expr], Option<&'a Expr>) {
    if let Some(fl) = force_status_len {
        if args.len() == fl {
            return (&args[..args.len() - 1], args.last());
        }
    }
    if args.len() >= min_status_len {
        if let Some(last) = args.last() {
            if l.is_uint_lvalue_expr(last) {
                return (&args[..args.len() - 1], Some(last));
            }
        }
    }
    (args, None)
}

fn emit_texture_sample(
    l: &mut Lowerer<'_>,
    tgt: &ResTarget<'_>,
    method: &str,
    supports_cmp: bool,
    args: &[Expr],
    span: Span,
) -> Result<Val, HlslCompileError> {
    let res_label = tgt.label;
    let coord_comps = tgt.coord_comps;
    let t_sym_id = tgt.sym_id;
    let t_slot = tgt.slot;
    let t_rel = tgt.rel_reg;
    let is_cmp = matches!(method, "SampleCmp" | "SampleCmpLevelZero");
    if is_cmp && !supports_cmp {
        return Err(l.err(
            span,
            "X3020",
            format!("`{res_label}.{method}` is not supported"),
        ));
    }
    if args.len() < 2 {
        return Err(l.err(
            span,
            "X3013",
            format!("`{res_label}.{method}` requires >= 2 args"),
        ));
    }
    let off_comps = match res_label {
        "Texture1D" | "Texture1DArray" => 1usize,
        "Texture2D" | "Texture2DArray" => 2usize,
        "Texture3D" => 3usize,
        _ => 0usize,
    };
    let (min_status_len, force_status_len) = match method {
        "Sample" => {
            if off_comps > 0 {
                (3, Some(5))
            } else {
                (3, Some(4))
            }
        }
        "SampleLevel" => {
            if off_comps > 0 {
                (4, Some(5))
            } else {
                (4, Some(4))
            }
        }
        "SampleBias" | "SampleCmp" | "SampleCmpLevelZero" => {
            if off_comps > 0 {
                (4, Some(6))
            } else {
                (4, Some(5))
            }
        }
        "SampleGrad" => {
            if off_comps > 0 {
                (5, Some(7))
            } else {
                (5, Some(6))
            }
        }
        _ => unreachable!(),
    };
    let (args, status_expr) = try_split_status_arg(l, args, min_status_len, force_status_len);
    let (s_slot, s_sym_id, s_rel_reg, s_tmp_val) =
        resolve_sampler_by_expr(l, &args[0], is_cmp, span)?;
    let uv_v = l.eval_expr(&args[1])?;
    let uv_ty = if coord_comps == 1 {
        Ty::Scalar(ScalarTy::Float)
    } else {
        Ty::Vec(ScalarTy::Float, coord_comps)
    };
    let uv = l.cast_val(&uv_v, &uv_ty, span)?;
    l.free_val(&uv_v);
    let dst = l.alloc_temp();
    let status_reg = status_expr.map(|_| l.alloc_temp());
    let coord_swz = match coord_comps {
        1 => [0, 0, 0, 0],
        2 => [0, 1, 0, 0],
        _ => [0, 1, 2, 3],
    };
    let parse_opt_offset =
        |l: &Lowerer<'_>, off_expr: Option<&Expr>| -> Result<Option<[i32; 3]>, HlslCompileError> {
            let Some(oe) = off_expr else {
                return Ok(None);
            };
            if off_comps == 0 {
                return Ok(None);
            }
            if let Some(off) = try_const_ivec_offset(oe, off_comps) {
                return Ok(Some(off));
            }
            Err(l.err(
                oe.span,
                "X3017",
                format!("{res_label}.{method} offset must be a constant int{off_comps}"),
            ))
        };

    match method {
        "Sample" => {
            let aoffimmi = parse_opt_offset(l, args.get(2))?;
            let clamp_idx = if off_comps > 0 { 3 } else { 2 };
            let min_lod_val = if let Some(clamp_expr) = args.get(clamp_idx) {
                let cv = l.eval_expr(clamp_expr)?;
                let cf = l.cast_val(&cv, &Ty::Scalar(ScalarTy::Float), clamp_expr.span)?;
                l.free_val(&cv);
                Some(cf)
            } else {
                None
            };
            let ctrl_bits = if min_lod_val.is_some() {
                SM5_SAMPLE_CTRL_MIN_LOD
            } else {
                0
            };
            if let Some(sr) = status_reg {
                let mut ops = vec![
                    Op::dst_r(dst, 0xF),
                    Op::dst_r(sr, 0x1),
                    Op::src_r(uv.regs[0], coord_swz),
                    l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                    l.op_s_rel(s_sym_id, s_slot, s_rel_reg),
                ];
                if let Some(cf) = &min_lod_val {
                    ops.push(Op::src_r(cf.regs[0], [0, 0, 0, 0]));
                }
                l.sm5
                    .emit_body_ext(OP_SPARSE_SAMPLE, ctrl_bits, false, false, aoffimmi, &ops);
            } else {
                let mut ops = vec![
                    Op::dst_r(dst, 0xF),
                    Op::src_r(uv.regs[0], coord_swz),
                    l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                    l.op_s_rel(s_sym_id, s_slot, s_rel_reg),
                ];
                if let Some(cf) = &min_lod_val {
                    ops.push(Op::src_r(cf.regs[0], [0, 0, 0, 0]));
                }
                l.sm5
                    .emit_body_ext(OP_SAMPLE, ctrl_bits, false, false, aoffimmi, &ops);
            }
            if let Some(cf) = &min_lod_val {
                l.free_val(cf);
            }
        }
        "SampleGrad" => {
            if args.len() < 4 {
                if let Some(sv) = &s_tmp_val {
                    l.free_val(sv);
                }
                l.free_val(&uv);
                l.free_regs(&[dst]);
                if let Some(sr) = status_reg {
                    l.free_regs(&[sr]);
                }
                return Err(l.err(
                    span,
                    "X3013",
                    format!("`{res_label}.SampleGrad` requires 4 args"),
                ));
            }
            let grad_comps = if res_label == "Texture1DArray" {
                1
            } else if res_label == "Texture2DArray" {
                2
            } else if res_label == "TextureCubeArray" {
                3
            } else {
                coord_comps
            };
            let grad_ty = if grad_comps == 1 {
                Ty::Scalar(ScalarTy::Float)
            } else {
                Ty::Vec(ScalarTy::Float, grad_comps)
            };
            let grad_swz = match grad_comps {
                1 => [0, 0, 0, 0],
                2 => [0, 1, 0, 0],
                _ => [0, 1, 2, 3],
            };
            let ddx_v = l.eval_expr(&args[2])?;
            let ddx_f = l.cast_val(&ddx_v, &grad_ty, span)?;
            l.free_val(&ddx_v);
            let ddy_v = l.eval_expr(&args[3])?;
            let ddy_f = l.cast_val(&ddy_v, &grad_ty, span)?;
            l.free_val(&ddy_v);
            let aoffimmi = if off_comps > 0 {
                if let Some(off_expr) = args.get(4) {
                    Some(try_const_ivec_offset(off_expr, off_comps).ok_or_else(|| {
                        l.err(
                            off_expr.span,
                            "X3017",
                            format!(
                                "{res_label}.SampleGrad offset must be a constant int{off_comps}"
                            ),
                        )
                    })?)
                } else {
                    None
                }
            } else {
                None
            };
            let clamp_idx = if off_comps > 0 { 5 } else { 4 };
            let min_lod_val = if let Some(clamp_expr) = args.get(clamp_idx) {
                let cv = l.eval_expr(clamp_expr)?;
                let cf = l.cast_val(&cv, &Ty::Scalar(ScalarTy::Float), clamp_expr.span)?;
                l.free_val(&cv);
                Some(cf)
            } else {
                None
            };
            let ctrl_bits = if min_lod_val.is_some() {
                SM5_SAMPLE_CTRL_MIN_LOD
            } else {
                0
            };
            if let Some(sr) = status_reg {
                let mut ops = vec![
                    Op::dst_r(dst, 0xF),
                    Op::dst_r(sr, 0x1),
                    Op::src_r(uv.regs[0], coord_swz),
                    l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                    l.op_s_rel(s_sym_id, s_slot, s_rel_reg),
                    Op::src_r(ddx_f.regs[0], grad_swz),
                    Op::src_r(ddy_f.regs[0], grad_swz),
                ];
                if let Some(cf) = &min_lod_val {
                    ops.push(Op::src_r(cf.regs[0], [0, 0, 0, 0]));
                }
                l.sm5
                    .emit_body_ext(OP_SPARSE_SAMPLE_D, ctrl_bits, false, false, aoffimmi, &ops);
            } else {
                let mut ops = vec![
                    Op::dst_r(dst, 0xF),
                    Op::src_r(uv.regs[0], coord_swz),
                    l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                    l.op_s_rel(s_sym_id, s_slot, s_rel_reg),
                    Op::src_r(ddx_f.regs[0], grad_swz),
                    Op::src_r(ddy_f.regs[0], grad_swz),
                ];
                if let Some(cf) = &min_lod_val {
                    ops.push(Op::src_r(cf.regs[0], [0, 0, 0, 0]));
                }
                l.sm5
                    .emit_body_ext(OP_SAMPLE_D, ctrl_bits, false, false, aoffimmi, &ops);
            }
            if let Some(cf) = &min_lod_val {
                l.free_val(cf);
            }
            l.free_val(&ddx_f);
            l.free_val(&ddy_f);
        }
        "SampleLevel" | "SampleBias" | "SampleCmp" | "SampleCmpLevelZero" => {
            if args.len() < 3 {
                if let Some(sv) = &s_tmp_val {
                    l.free_val(sv);
                }
                l.free_val(&uv);
                l.free_regs(&[dst]);
                if let Some(sr) = status_reg {
                    l.free_regs(&[sr]);
                }
                return Err(l.err(
                    span,
                    "X3013",
                    format!("`{res_label}.{method}` requires 3 args"),
                ));
            }
            let third_v = l.eval_expr(&args[2])?;
            let f1 = l.cast_val(&third_v, &Ty::Scalar(ScalarTy::Float), span)?;
            l.free_val(&third_v);
            let aoffimmi = parse_opt_offset(l, args.get(3))?;
            let min_lod_val = if matches!(method, "SampleBias" | "SampleCmp") {
                let clamp_idx = if off_comps > 0 { 4 } else { 3 };
                if let Some(clamp_expr) = args.get(clamp_idx) {
                    let cv = l.eval_expr(clamp_expr)?;
                    let cf = l.cast_val(&cv, &Ty::Scalar(ScalarTy::Float), clamp_expr.span)?;
                    l.free_val(&cv);
                    Some(cf)
                } else {
                    None
                }
            } else {
                None
            };
            let ctrl_bits = if min_lod_val.is_some() {
                SM5_SAMPLE_CTRL_MIN_LOD
            } else {
                0
            };
            let (op, mask) = match (method, status_reg.is_some()) {
                ("SampleLevel", false) => (OP_SAMPLE_L, 0xF),
                ("SampleLevel", true) => (OP_SPARSE_SAMPLE_L, 0xF),
                ("SampleBias", false) => (OP_SAMPLE_B, 0xF),
                ("SampleBias", true) => (OP_SPARSE_SAMPLE_B, 0xF),
                ("SampleCmp", false) => (OP_SAMPLE_C, 0x1),
                ("SampleCmp", true) => (OP_SPARSE_SAMPLE_C, 0x1),
                (_, false) => (OP_SAMPLE_C_LZ, 0x1),
                (_, true) => (OP_SPARSE_SAMPLE_C_LZ, 0x1),
            };
            if let Some(sr) = status_reg {
                let mut ops = vec![
                    Op::dst_r(dst, mask),
                    Op::dst_r(sr, 0x1),
                    Op::src_r(uv.regs[0], coord_swz),
                    l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                    l.op_s_rel(s_sym_id, s_slot, s_rel_reg),
                    Op::src_r(f1.regs[0], [0, 0, 0, 0]),
                ];
                if let Some(cf) = &min_lod_val {
                    ops.push(Op::src_r(cf.regs[0], [0, 0, 0, 0]));
                }
                l.sm5
                    .emit_body_ext(op, ctrl_bits, false, false, aoffimmi, &ops);
            } else {
                let mut ops = vec![
                    Op::dst_r(dst, mask),
                    Op::src_r(uv.regs[0], coord_swz),
                    l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                    l.op_s_rel(s_sym_id, s_slot, s_rel_reg),
                    Op::src_r(f1.regs[0], [0, 0, 0, 0]),
                ];
                if let Some(cf) = &min_lod_val {
                    ops.push(Op::src_r(cf.regs[0], [0, 0, 0, 0]));
                }
                l.sm5
                    .emit_body_ext(op, ctrl_bits, false, false, aoffimmi, &ops);
            }
            if let Some(cf) = &min_lod_val {
                l.free_val(cf);
            }
            l.free_val(&f1);
            if let (Some(se), Some(sr)) = (status_expr, status_reg) {
                write_u32_out_arg(l, se, sr, 0, se.span)?;
                l.free_regs(&[sr]);
            }
            if is_cmp {
                if let Some(sv) = &s_tmp_val {
                    l.free_val(sv);
                }
                l.free_val(&uv);
                return Ok(Val {
                    ty: Ty::Scalar(ScalarTy::Float),
                    regs: vec![dst],
                });
            }
            if let Some(sv) = &s_tmp_val {
                l.free_val(sv);
            }
            l.free_val(&uv);
            return Ok(Val {
                ty: Ty::Vec(ScalarTy::Float, 4),
                regs: vec![dst],
            });
        }
        _ => unreachable!(),
    }
    if let (Some(se), Some(sr)) = (status_expr, status_reg) {
        write_u32_out_arg(l, se, sr, 0, se.span)?;
        l.free_regs(&[sr]);
    }
    if let Some(sv) = &s_tmp_val {
        l.free_val(sv);
    }
    l.free_val(&uv);
    Ok(Val {
        ty: Ty::Vec(ScalarTy::Float, 4),
        regs: vec![dst],
    })
}

fn emit_texture_gather(
    l: &mut Lowerer<'_>,
    tgt: &ResTarget<'_>,
    method: &str,
    elem: &Ty,
    args: &[Expr],
    span: Span,
) -> Result<Val, HlslCompileError> {
    let res_label = tgt.label;
    let coord_comps = tgt.coord_comps;
    let t_sym_id = tgt.sym_id;
    let t_slot = tgt.slot;
    let t_rel = tgt.rel_reg;
    let is_cmp = matches!(
        method,
        "GatherCmp" | "GatherCmpRed" | "GatherCmpGreen" | "GatherCmpBlue" | "GatherCmpAlpha"
    );
    if is_cmp && !matches!(elem.scalar_kind(), Some(ScalarTy::Float) | None) {
        return Err(l.err(
            span,
            "X3020",
            format!("`{res_label}.{method}` requires a floating-point texture element type"),
        ));
    }
    let comp = match method {
        "Gather" | "GatherRed" | "GatherCmp" | "GatherCmpRed" => 0u8,
        "GatherGreen" | "GatherCmpGreen" => 1,
        "GatherBlue" | "GatherCmpBlue" => 2,
        "GatherAlpha" | "GatherCmpAlpha" => 3,
        _ => unreachable!(),
    };
    let has_off = matches!(res_label, "Texture2D" | "Texture2DArray");
    let min_args = if is_cmp { 3 } else { 2 };
    let (args, status_expr) = if has_off && args.len() == min_args + 5 {
        (&args[..args.len() - 1], args.last())
    } else if has_off && args.len() == min_args + 4 {
        (args, None)
    } else {
        try_split_status_arg(
            l,
            args,
            min_args + 1,
            Some(min_args + if has_off { 2 } else { 1 }),
        )
    };
    let is_off4 = has_off && args.len() == min_args + 4;
    let max_args = min_args + if has_off { 4 } else { 0 };
    if args.len() < min_args || (args.len() > min_args + usize::from(has_off) && !is_off4) {
        return Err(l.err(
            span,
            "X3013",
            format!(
                "`{res_label}.{method}` expects {min_args}..={max_args} argument(s), got {}",
                args.len()
            ),
        ));
    }
    let (s_slot, s_sym_id, s_rel_reg, s_tmp_val) =
        resolve_sampler_by_expr(l, &args[0], is_cmp, span)?;
    let uv_v = l.eval_expr(&args[1])?;
    let uv_ty = Ty::Vec(ScalarTy::Float, coord_comps);
    let uv = l.cast_val(&uv_v, &uv_ty, args[1].span)?;
    l.free_val(&uv_v);
    let coord_swz = if coord_comps == 2 {
        [0, 1, 0, 0]
    } else {
        [0, 1, 2, 3]
    };

    let ref_val = if is_cmp {
        let rv = l.eval_expr(&args[2])?;
        let rf = l.cast_val(&rv, &Ty::Scalar(ScalarTy::Float), args[2].span)?;
        l.free_val(&rv);
        Some(rf)
    } else {
        None
    };

    let off4_vals = if is_off4 {
        let mut arr = [[0i32; 2]; 4];
        for (i, slot) in arr.iter_mut().enumerate() {
            let oe = &args[min_args + i];
            let Some(ov) = try_const_ivec_offset(oe, 2) else {
                return Err(l.err(
                    oe.span,
                    "X3017",
                    format!(
                        "`{res_label}.{method}` 4-offset overload requires constant int2 offsets"
                    ),
                ));
            };
            *slot = [ov[0], ov[1]];
        }
        Some(arr)
    } else {
        None
    };
    let off_arg = if is_off4 { None } else { args.get(min_args) };
    let const_off = off_arg.and_then(|e| try_const_ivec_offset(e, 2));
    let dyn_off = if let Some(oe) = off_arg {
        if const_off.is_none() {
            let ov = l.eval_expr(oe)?;
            let oi2 = l.cast_val(&ov, &Ty::Vec(ScalarTy::Int, 2), oe.span)?;
            l.free_val(&ov);
            Some(oi2)
        } else {
            None
        }
    } else {
        None
    };

    let dst = l.alloc_temp();
    let status_reg = status_expr.map(|_| l.alloc_temp());
    let t_op = l.op_t_rel(t_sym_id, t_slot, [comp, comp, comp, comp], t_rel);
    let s_op = l.op_s_rel(s_sym_id, s_slot, s_rel_reg);
    if let Some(offs) = off4_vals {
        let imm_01 = Op::imm4([
            offs[0][0] as u32,
            offs[0][1] as u32,
            offs[1][0] as u32,
            offs[1][1] as u32,
        ]);
        let imm_23 = Op::imm4([
            offs[2][0] as u32,
            offs[2][1] as u32,
            offs[3][0] as u32,
            offs[3][1] as u32,
        ]);
        if let Some(sr) = status_reg {
            if let Some(ref rv) = ref_val {
                l.sm5.emit_body(
                    OP_SPARSE_GATHER4_CONST_OFFSETS_C,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0xF),
                        Op::dst_r(sr, 0x1),
                        Op::src_r(uv.regs[0], coord_swz),
                        imm_01,
                        imm_23,
                        t_op,
                        s_op,
                        Op::src_r(rv.regs[0], [0, 0, 0, 0]),
                    ],
                );
            } else {
                l.sm5.emit_body(
                    OP_SPARSE_GATHER4_CONST_OFFSETS,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0xF),
                        Op::dst_r(sr, 0x1),
                        Op::src_r(uv.regs[0], coord_swz),
                        imm_01,
                        imm_23,
                        t_op,
                        s_op,
                    ],
                );
            }
        } else if let Some(ref rv) = ref_val {
            l.sm5.emit_body(
                OP_GATHER4_CONST_OFFSETS_C,
                false,
                false,
                &[
                    Op::dst_r(dst, 0xF),
                    Op::src_r(uv.regs[0], coord_swz),
                    imm_01,
                    imm_23,
                    t_op,
                    s_op,
                    Op::src_r(rv.regs[0], [0, 0, 0, 0]),
                ],
            );
        } else {
            l.sm5.emit_body(
                OP_GATHER4_CONST_OFFSETS,
                false,
                false,
                &[
                    Op::dst_r(dst, 0xF),
                    Op::src_r(uv.regs[0], coord_swz),
                    imm_01,
                    imm_23,
                    t_op,
                    s_op,
                ],
            );
        }
    } else if let Some(sr) = status_reg {
        if let Some(ref dv) = dyn_off {
            if let Some(ref rv) = ref_val {
                l.sm5.emit_body(
                    OP_SPARSE_GATHER4_PO_C,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0xF),
                        Op::dst_r(sr, 0x1),
                        Op::src_r(uv.regs[0], coord_swz),
                        Op::src_r(dv.regs[0], [0, 1, 0, 0]),
                        t_op,
                        s_op,
                        Op::src_r(rv.regs[0], [0, 0, 0, 0]),
                    ],
                );
            } else {
                l.sm5.emit_body(
                    OP_SPARSE_GATHER4_PO,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0xF),
                        Op::dst_r(sr, 0x1),
                        Op::src_r(uv.regs[0], coord_swz),
                        Op::src_r(dv.regs[0], [0, 1, 0, 0]),
                        t_op,
                        s_op,
                    ],
                );
            }
        } else if let Some(ref rv) = ref_val {
            l.sm5.emit_body_ext(
                OP_SPARSE_GATHER4_C,
                0,
                false,
                false,
                const_off,
                &[
                    Op::dst_r(dst, 0xF),
                    Op::dst_r(sr, 0x1),
                    Op::src_r(uv.regs[0], coord_swz),
                    t_op,
                    s_op,
                    Op::src_r(rv.regs[0], [0, 0, 0, 0]),
                ],
            );
        } else {
            l.sm5.emit_body_ext(
                OP_SPARSE_GATHER4,
                0,
                false,
                false,
                const_off,
                &[
                    Op::dst_r(dst, 0xF),
                    Op::dst_r(sr, 0x1),
                    Op::src_r(uv.regs[0], coord_swz),
                    t_op,
                    s_op,
                ],
            );
        }
    } else if let Some(ref dv) = dyn_off {
        if let Some(ref rv) = ref_val {
            l.sm5.emit_body(
                OP_GATHER4_PO_C,
                false,
                false,
                &[
                    Op::dst_r(dst, 0xF),
                    Op::src_r(uv.regs[0], coord_swz),
                    Op::src_r(dv.regs[0], [0, 1, 0, 0]),
                    t_op,
                    s_op,
                    Op::src_r(rv.regs[0], [0, 0, 0, 0]),
                ],
            );
        } else {
            l.sm5.emit_body(
                OP_GATHER4_PO,
                false,
                false,
                &[
                    Op::dst_r(dst, 0xF),
                    Op::src_r(uv.regs[0], coord_swz),
                    Op::src_r(dv.regs[0], [0, 1, 0, 0]),
                    t_op,
                    s_op,
                ],
            );
        }
    } else if let Some(ref rv) = ref_val {
        l.sm5.emit_body_ext(
            OP_GATHER4_C,
            0,
            false,
            false,
            const_off,
            &[
                Op::dst_r(dst, 0xF),
                Op::src_r(uv.regs[0], coord_swz),
                t_op,
                s_op,
                Op::src_r(rv.regs[0], [0, 0, 0, 0]),
            ],
        );
    } else {
        l.sm5.emit_body_ext(
            OP_GATHER4,
            0,
            false,
            false,
            const_off,
            &[
                Op::dst_r(dst, 0xF),
                Op::src_r(uv.regs[0], coord_swz),
                t_op,
                s_op,
            ],
        );
    }

    if let (Some(se), Some(sr)) = (status_expr, status_reg) {
        write_u32_out_arg(l, se, sr, 0, se.span)?;
        l.free_regs(&[sr]);
    }

    if let Some(sv) = &s_tmp_val {
        l.free_val(sv);
    }
    if let Some(rv) = &ref_val {
        l.free_val(rv);
    }
    if let Some(dv) = &dyn_off {
        l.free_val(dv);
    }
    l.free_val(&uv);
    let out_scalar = if is_cmp {
        ScalarTy::Float
    } else {
        elem.scalar_kind().unwrap_or(ScalarTy::Float)
    };
    Ok(Val {
        ty: Ty::Vec(out_scalar, 4),
        regs: vec![dst],
    })
}

fn emit_texture_lod(
    l: &mut Lowerer<'_>,
    tgt: &ResTarget<'_>,
    method: &str,
    args: &[Expr],
    span: Span,
) -> Result<Val, HlslCompileError> {
    let res_label = tgt.label;
    // Per HLSL/SPIR-V spec, OpImageQueryLod coordinates exclude the array layer component.
    let coord_comps: u8 = match res_label {
        "Texture1D" | "Texture1DArray" => 1,
        "Texture2D" | "Texture2DArray" => 2,
        "Texture3D" | "TextureCube" | "TextureCubeArray" => 3,
        _ => tgt.coord_comps,
    };
    let t_sym_id = tgt.sym_id;
    let t_slot = tgt.slot;
    let t_rel = tgt.rel_reg;
    expect_arg_count(l, &format!("{res_label}.{method}"), args, 2, span)?;
    if l.target.stage != super::ShaderStageKind::Pixel {
        return Err(l.err(
            span,
            "X3020",
            format!("`{res_label}.{method}` is only valid in pixel shaders"),
        ));
    }
    let (s_slot, s_sym_id, s_rel_reg, s_tmp_val) =
        resolve_sampler_by_expr(l, &args[0], false, span)?;
    let uv_v = l.eval_expr(&args[1])?;
    let uv_ty = if coord_comps == 1 {
        Ty::Scalar(ScalarTy::Float)
    } else {
        Ty::Vec(ScalarTy::Float, coord_comps)
    };
    let uv = l.cast_val(&uv_v, &uv_ty, args[1].span)?;
    l.free_val(&uv_v);
    let coord_swz = match coord_comps {
        1 => [0, 0, 0, 0],
        2 => [0, 1, 0, 0],
        _ => [0, 1, 2, 3],
    };
    let lane = if method == "CalculateLevelOfDetail" {
        0u8
    } else {
        1u8
    };
    let dst = l.alloc_temp();
    l.sm5.emit_body(
        OP_LOD,
        false,
        false,
        &[
            Op::dst_r(dst, 0x1),
            Op::src_r(uv.regs[0], coord_swz),
            l.op_t_rel(t_sym_id, t_slot, [lane; 4], t_rel),
            l.op_s_rel(s_sym_id, s_slot, s_rel_reg),
        ],
    );
    if let Some(sv) = &s_tmp_val {
        l.free_val(sv);
    }
    l.free_val(&uv);
    Ok(Val {
        ty: Ty::Scalar(ScalarTy::Float),
        regs: vec![dst],
    })
}

fn emit_resinfo_get_dimensions(
    l: &mut Lowerer<'_>,
    tgt: &ResTarget<'_>,
    args: &[Expr],
    output_lanes: &[u8],
    allow_mip_overload: bool,
    span: Span,
) -> Result<Val, HlslCompileError> {
    let res_label = tgt.label;
    let is_uav = tgt.is_uav;
    let t_sym_id = tgt.sym_id;
    let t_slot = tgt.slot;
    let basic_arity = output_lanes.len();
    let mip_arity = basic_arity + 2; // (mipLevel, outputs..., numberOfLevels)
    let has_mip = if args.len() == basic_arity {
        false
    } else if allow_mip_overload && args.len() == mip_arity {
        true
    } else {
        return Err(l.err(
            span,
            "X3013",
            if allow_mip_overload {
                format!(
                    "`{res_label}.GetDimensions` expects {basic_arity} or {mip_arity} argument(s), got {}",
                    args.len()
                )
            } else {
                format!(
                    "`{res_label}.GetDimensions` expects {basic_arity} argument(s), got {}",
                    args.len()
                )
            },
        ));
    };

    let mip_reg_opt = if has_mip {
        let mv = l.eval_expr(&args[0])?;
        let mu = l.cast_val(&mv, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
        l.free_val(&mv);
        Some(mu)
    } else {
        None
    };

    let info_r = l.alloc_temp();
    let res_op = if is_uav {
        l.op_u_src_rel(t_sym_id, t_slot, [0, 1, 2, 3], tgt.rel_reg)
    } else {
        l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], tgt.rel_reg)
    };
    let mip_op = match &mip_reg_opt {
        Some(mu) => Op::src_r(mu.regs[0], [0, 0, 0, 0]),
        None => Op::imm1(0),
    };
    // resinfo_uint control bits: 2 << 11 = 0x1000
    l.sm5.emit_body_ext(
        OP_RESINFO,
        2 << 11,
        false,
        false,
        None,
        &[Op::dst_r(info_r, 0xF), mip_op, res_op],
    );
    if let Some(mu) = mip_reg_opt {
        l.free_val(&mu);
    }

    let arg_offset = usize::from(has_mip);
    for (i, &lane) in output_lanes.iter().enumerate() {
        write_u32_out_arg(
            l,
            &args[arg_offset + i],
            info_r,
            lane,
            args[arg_offset + i].span,
        )?;
    }
    if has_mip {
        let lv_idx = arg_offset + basic_arity;
        write_u32_out_arg(l, &args[lv_idx], info_r, 3, args[lv_idx].span)?;
    }
    l.free_regs(&[info_r]);
    Ok(Val {
        ty: Ty::Scalar(ScalarTy::Void),
        regs: Vec::new(),
    })
}

fn emit_bufinfo_get_dimensions(
    l: &mut Lowerer<'_>,
    tgt: &ResTarget<'_>,
    stride_opt: Option<u32>,
    args: &[Expr],
    span: Span,
) -> Result<Val, HlslCompileError> {
    let res_label = tgt.label;
    let is_uav = tgt.is_uav;
    let t_sym_id = tgt.sym_id;
    let t_slot = tgt.slot;
    let expected = if stride_opt.is_some() { 2 } else { 1 };
    expect_arg_count(
        l,
        &format!("{res_label}.GetDimensions"),
        args,
        expected,
        span,
    )?;
    let count_r = l.alloc_temp();
    let res_op = if is_uav {
        l.op_u_src_rel(t_sym_id, t_slot, [0, 1, 2, 3], tgt.rel_reg)
    } else {
        l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], tgt.rel_reg)
    };
    l.sm5
        .emit_body(OP_BUFINFO, false, false, &[Op::dst_r(count_r, 0x1), res_op]);
    write_u32_out_arg(l, &args[0], count_r, 0, args[0].span)?;
    l.free_regs(&[count_r]);
    if let Some(stride_bytes) = stride_opt {
        let stride_r = l.alloc_temp();
        l.sm5.emit_body(
            OP_MOV,
            false,
            false,
            &[Op::dst_r(stride_r, 0x1), Op::imm1(stride_bytes)],
        );
        write_u32_out_arg(l, &args[1], stride_r, 0, args[1].span)?;
        l.free_regs(&[stride_r]);
    }
    Ok(Val {
        ty: Ty::Scalar(ScalarTy::Void),
        regs: Vec::new(),
    })
}

pub(crate) fn eval_method_call(
    l: &mut Lowerer<'_>,
    obj: &Expr,
    method: &str,
    args: &[Expr],
    span: Span,
) -> Result<Val, HlslCompileError> {
    if let ExprKind::Ident(sname) = &obj.kind {
        if let Some(stream_ty) =
            l.gs_stream_var.as_ref().and_then(
                |(n, ty)| {
                    if n == sname {
                        Some(ty.clone())
                    } else {
                        None
                    }
                },
            )
        {
            return match method {
                "Append" => {
                    expect_arg_count(l, "Stream.Append", args, 1, span)?;
                    let v = l.eval_expr(&args[0])?;
                    let cv = l.cast_val(&v, &stream_ty, args[0].span)?;
                    l.free_val(&v);
                    l.emit_return_value_writes(&cv, span)?;
                    l.free_val(&cv);
                    l.sm5.emit_body(OP_EMIT, false, false, &[]);
                    Ok(Val {
                        ty: Ty::Scalar(ScalarTy::Void),
                        regs: Vec::new(),
                    })
                }
                "RestartStrip" => {
                    expect_arg_count(l, "Stream.RestartStrip", args, 0, span)?;
                    l.sm5.emit_body(OP_CUT, false, false, &[]);
                    Ok(Val {
                        ty: Ty::Scalar(ScalarTy::Void),
                        regs: Vec::new(),
                    })
                }
                _ => Err(l.err(
                    span,
                    "X3020",
                    format!("unsupported geometry stream method `{method}`"),
                )),
            };
        }
    }
    if let ExprKind::Ident(qname) = &obj.kind {
        if let Some(Val {
            ty: Ty::RayQuery(static_flags),
            regs,
        }) = l.lookup_var(qname).cloned()
        {
            if let Some(&rq_id) = regs.first() {
                return eval_ray_query_method(l, rq_id, static_flags, method, args, span);
            }
        }
    }
    if let Some(sname) = l.try_infer_struct_ty(obj) {
        return l.eval_struct_method_call(obj, &sname, method, args, span);
    }
    let res = resolve_resource_by_expr(l, obj, span)?;
    let res_ty = res.ty;
    let t_slot = res.slot;
    let t_sym_id = res.sym_id;
    let t_rel = res.rel_reg;
    let t_tmp_val = res.tmp_val;
    let result = match res_ty {
        Ty::Texture1D(elem) => {
            let tgt = ResTarget {
                label: "Texture1D",
                sym_id: t_sym_id,
                slot: t_slot,
                rel_reg: t_rel,
                coord_comps: 1,
                is_uav: false,
            };
            match method {
                "Sample" | "SampleLevel" | "SampleBias" | "SampleGrad" | "SampleCmp"
                | "SampleCmpLevelZero" => emit_texture_sample(l, &tgt, method, true, args, span),
                "CalculateLevelOfDetail" | "CalculateLevelOfDetailUnclamped" => {
                    emit_texture_lod(l, &tgt, method, args, span)
                }
                "GetDimensions" => emit_resinfo_get_dimensions(l, &tgt, args, &[0], true, span),
                "Load" => {
                    expect_arg_count(l, "Texture1D.Load", args, 1, span)?;
                    validate_tex_elem_ty(l, &elem, "Texture1D.Load", span)?;
                    let loc_v = l.eval_expr(&args[0])?;
                    let loc = l.cast_val(&loc_v, &Ty::Vec(ScalarTy::Int, 2), args[0].span)?;
                    l.free_val(&loc_v);
                    let dst = l.alloc_temp();
                    let mask = ty_mask(&elem);
                    l.sm5.emit_body_ext(
                        crate::dxbc::SM5_OP_LD,
                        0,
                        false,
                        false,
                        None,
                        &[
                            Op::dst_r(dst, mask),
                            Op::src_r(loc.regs[0], [0, 1, 1, 1]),
                            l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                        ],
                    );
                    l.free_val(&loc);
                    Ok(Val {
                        ty: *elem,
                        regs: vec![dst],
                    })
                }
                _ => Err(l.err(
                    span,
                    "X3020",
                    format!("unsupported Texture1D method `{method}`"),
                )),
            }
        }
        Ty::Texture1DArray(elem) => {
            let tgt = ResTarget {
                label: "Texture1DArray",
                sym_id: t_sym_id,
                slot: t_slot,
                rel_reg: t_rel,
                coord_comps: 2,
                is_uav: false,
            };
            match method {
                "Sample" | "SampleLevel" | "SampleBias" | "SampleGrad" | "SampleCmp"
                | "SampleCmpLevelZero" => emit_texture_sample(l, &tgt, method, true, args, span),
                "CalculateLevelOfDetail" | "CalculateLevelOfDetailUnclamped" => {
                    emit_texture_lod(l, &tgt, method, args, span)
                }
                "GetDimensions" => emit_resinfo_get_dimensions(l, &tgt, args, &[0, 1], true, span),
                "Load" => {
                    let (args, status_expr) = try_split_status_arg(l, args, 2, Some(3));
                    if args.is_empty() || args.len() > 2 {
                        return Err(l.err(
                            span,
                            "X3013",
                            format!(
                                "`Texture1DArray.Load` expects 1..=3 argument(s), got {}",
                                args.len() + usize::from(status_expr.is_some())
                            ),
                        ));
                    }
                    validate_tex_elem_ty(l, &elem, "Texture1DArray.Load", span)?;
                    let loc_v = l.eval_expr(&args[0])?;
                    let loc = l.cast_val(&loc_v, &Ty::Vec(ScalarTy::Int, 3), args[0].span)?;
                    l.free_val(&loc_v);
                    let aoffimmi = if let Some(off_expr) = args.get(1) {
                        Some(try_const_ivec_offset(off_expr, 1).ok_or_else(|| {
                            l.err(
                                off_expr.span,
                                "X3017",
                                "Texture1DArray.Load offset must be a constant int",
                            )
                        })?)
                    } else {
                        None
                    };
                    let dst = l.alloc_temp();
                    let mask = ty_mask(&elem);
                    if let Some(se) = status_expr {
                        let sr = l.alloc_temp();
                        l.sm5.emit_body_ext(
                            OP_SPARSE_LD,
                            0,
                            false,
                            false,
                            aoffimmi,
                            &[
                                Op::dst_r(dst, mask),
                                Op::dst_r(sr, 0x1),
                                Op::src_r(loc.regs[0], [0, 1, 2, 2]),
                                l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                            ],
                        );
                        write_u32_out_arg(l, se, sr, 0, se.span)?;
                        l.free_regs(&[sr]);
                    } else {
                        l.sm5.emit_body_ext(
                            crate::dxbc::SM5_OP_LD,
                            0,
                            false,
                            false,
                            aoffimmi,
                            &[
                                Op::dst_r(dst, mask),
                                Op::src_r(loc.regs[0], [0, 1, 2, 2]),
                                l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                            ],
                        );
                    }
                    l.free_val(&loc);
                    Ok(Val {
                        ty: *elem,
                        regs: vec![dst],
                    })
                }
                _ => Err(l.err(
                    span,
                    "X3020",
                    format!("unsupported Texture1DArray method `{method}`"),
                )),
            }
        }
        Ty::Texture2D(elem) => {
            let tgt = ResTarget {
                label: "Texture2D",
                sym_id: t_sym_id,
                slot: t_slot,
                rel_reg: t_rel,
                coord_comps: 2,
                is_uav: false,
            };
            match method {
                "Sample" | "SampleLevel" | "SampleBias" | "SampleGrad" | "SampleCmp"
                | "SampleCmpLevelZero" => emit_texture_sample(l, &tgt, method, true, args, span),
                "Gather" | "GatherRed" | "GatherGreen" | "GatherBlue" | "GatherAlpha"
                | "GatherCmp" | "GatherCmpRed" | "GatherCmpGreen" | "GatherCmpBlue"
                | "GatherCmpAlpha" => emit_texture_gather(l, &tgt, method, &elem, args, span),
                "CalculateLevelOfDetail" | "CalculateLevelOfDetailUnclamped" => {
                    emit_texture_lod(l, &tgt, method, args, span)
                }
                "GetDimensions" => emit_resinfo_get_dimensions(l, &tgt, args, &[0, 1], true, span),
                "Load" => {
                    let (args, status_expr) = try_split_status_arg(l, args, 2, Some(3));
                    if args.is_empty() || args.len() > 2 {
                        return Err(l.err(
                            span,
                            "X3013",
                            format!(
                                "`Texture2D.Load` expects 1..=3 argument(s), got {}",
                                args.len() + usize::from(status_expr.is_some())
                            ),
                        ));
                    }
                    validate_tex_elem_ty(l, &elem, "Texture2D.Load", span)?;
                    let location = l.eval_expr(&args[0])?;
                    let int3 = Ty::Vec(ScalarTy::Int, 3);
                    let coord = if location.ty == int3 {
                        location
                    } else {
                        let converted = l.cast_val(&location, &int3, args[0].span);
                        l.free_val(&location);
                        converted.map_err(|_| {
                            l.err(
                                args[0].span,
                                "X3017",
                                "Texture2D.Load expects int3(x, y, mip)",
                            )
                        })?
                    };
                    let aoffimmi = if let Some(off_expr) = args.get(1) {
                        Some(try_const_ivec_offset(off_expr, 2).ok_or_else(|| {
                            l.err(
                                off_expr.span,
                                "X3017",
                                "Texture2D.Load offset must be a constant int2",
                            )
                        })?)
                    } else {
                        None
                    };
                    let dst = l.alloc_temp();
                    let mask = ty_mask(&elem);
                    if let Some(se) = status_expr {
                        let sr = l.alloc_temp();
                        l.sm5.emit_body_ext(
                            OP_SPARSE_LD,
                            0,
                            false,
                            false,
                            aoffimmi,
                            &[
                                Op::dst_r(dst, mask),
                                Op::dst_r(sr, 0x1),
                                Op::src_r(coord.regs[0], [0, 1, 2, 2]),
                                l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                            ],
                        );
                        write_u32_out_arg(l, se, sr, 0, se.span)?;
                        l.free_regs(&[sr]);
                    } else {
                        l.sm5.emit_body_ext(
                            crate::dxbc::SM5_OP_LD,
                            0,
                            false,
                            false,
                            aoffimmi,
                            &[
                                Op::dst_r(dst, mask),
                                Op::src_r(coord.regs[0], [0, 1, 2, 2]),
                                l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                            ],
                        );
                    }
                    l.free_val(&coord);
                    Ok(Val {
                        ty: *elem,
                        regs: vec![dst],
                    })
                }
                _ => Err(l.err(
                    span,
                    "X3020",
                    format!("unsupported Texture2D method `{method}`"),
                )),
            }
        }
        Ty::Texture2DArray(elem) => {
            let tgt = ResTarget {
                label: "Texture2DArray",
                sym_id: t_sym_id,
                slot: t_slot,
                rel_reg: t_rel,
                coord_comps: 3,
                is_uav: false,
            };
            match method {
                "Sample" | "SampleLevel" | "SampleBias" | "SampleGrad" | "SampleCmp"
                | "SampleCmpLevelZero" => emit_texture_sample(l, &tgt, method, true, args, span),
                "Gather" | "GatherRed" | "GatherGreen" | "GatherBlue" | "GatherAlpha"
                | "GatherCmp" | "GatherCmpRed" | "GatherCmpGreen" | "GatherCmpBlue"
                | "GatherCmpAlpha" => emit_texture_gather(l, &tgt, method, &elem, args, span),
                "CalculateLevelOfDetail" | "CalculateLevelOfDetailUnclamped" => {
                    emit_texture_lod(l, &tgt, method, args, span)
                }
                "GetDimensions" => {
                    emit_resinfo_get_dimensions(l, &tgt, args, &[0, 1, 2], true, span)
                }
                "Load" => {
                    let (args, status_expr) = try_split_status_arg(l, args, 2, Some(3));
                    if args.is_empty() || args.len() > 2 {
                        return Err(l.err(
                            span,
                            "X3013",
                            format!(
                                "`Texture2DArray.Load` expects 1..=3 argument(s), got {}",
                                args.len() + usize::from(status_expr.is_some())
                            ),
                        ));
                    }
                    validate_tex_elem_ty(l, &elem, "Texture2DArray.Load", span)?;
                    let location = l.eval_expr(&args[0])?;
                    let int4 = Ty::Vec(ScalarTy::Int, 4);
                    let coord = if location.ty == int4 {
                        location
                    } else {
                        let converted = l.cast_val(&location, &int4, args[0].span);
                        l.free_val(&location);
                        converted.map_err(|_| {
                            l.err(
                                args[0].span,
                                "X3017",
                                "Texture2DArray.Load expects int4(x, y, slice, mip)",
                            )
                        })?
                    };
                    let aoffimmi = if let Some(off_expr) = args.get(1) {
                        Some(try_const_ivec_offset(off_expr, 2).ok_or_else(|| {
                            l.err(
                                off_expr.span,
                                "X3017",
                                "Texture2DArray.Load offset must be a constant int2",
                            )
                        })?)
                    } else {
                        None
                    };
                    let dst = l.alloc_temp();
                    if let Some(se) = status_expr {
                        let sr = l.alloc_temp();
                        l.sm5.emit_body_ext(
                            OP_SPARSE_LD,
                            0,
                            false,
                            false,
                            aoffimmi,
                            &[
                                Op::dst_r(dst, ty_mask(&elem)),
                                Op::dst_r(sr, 0x1),
                                Op::src_r(coord.regs[0], [0, 1, 2, 3]),
                                l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                            ],
                        );
                        write_u32_out_arg(l, se, sr, 0, se.span)?;
                        l.free_regs(&[sr]);
                    } else {
                        l.sm5.emit_body_ext(
                            crate::dxbc::SM5_OP_LD,
                            0,
                            false,
                            false,
                            aoffimmi,
                            &[
                                Op::dst_r(dst, ty_mask(&elem)),
                                Op::src_r(coord.regs[0], [0, 1, 2, 3]),
                                l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                            ],
                        );
                    }
                    l.free_val(&coord);
                    Ok(Val {
                        ty: *elem,
                        regs: vec![dst],
                    })
                }
                _ => Err(l.err(
                    span,
                    "X3020",
                    format!("unsupported Texture2DArray method `{method}`"),
                )),
            }
        }
        Ty::Texture3D(elem) => {
            let tgt = ResTarget {
                label: "Texture3D",
                sym_id: t_sym_id,
                slot: t_slot,
                rel_reg: t_rel,
                coord_comps: 3,
                is_uav: false,
            };
            match method {
                "Sample" | "SampleLevel" | "SampleBias" | "SampleGrad" => {
                    emit_texture_sample(l, &tgt, method, false, args, span)
                }
                "CalculateLevelOfDetail" | "CalculateLevelOfDetailUnclamped" => {
                    emit_texture_lod(l, &tgt, method, args, span)
                }
                "GetDimensions" => {
                    emit_resinfo_get_dimensions(l, &tgt, args, &[0, 1, 2], true, span)
                }
                "Gather" | "GatherRed" | "GatherGreen" | "GatherBlue" | "GatherAlpha"
                | "GatherCmp" | "GatherCmpRed" | "GatherCmpGreen" | "GatherCmpBlue"
                | "GatherCmpAlpha" => Err(l.err(
                    span,
                    "X3020",
                    format!(
                        "`Texture3D.{method}` is not supported by HLSL or SPIR-V 1.5 (OpImageGather only supports 2D, 2DArray, Cube, and CubeArray)"
                    ),
                )),
                "Load" => {
                    let (args, status_expr) = try_split_status_arg(l, args, 2, Some(3));
                    if args.is_empty() || args.len() > 2 {
                        return Err(l.err(
                            span,
                            "X3013",
                            format!(
                                "`Texture3D.Load` expects 1..=3 argument(s), got {}",
                                args.len() + usize::from(status_expr.is_some())
                            ),
                        ));
                    }
                    validate_tex_elem_ty(l, &elem, "Texture3D.Load", span)?;
                    let location = l.eval_expr(&args[0])?;
                    let int4 = Ty::Vec(ScalarTy::Int, 4);
                    let coord = if location.ty == int4 {
                        location
                    } else {
                        let converted = l.cast_val(&location, &int4, args[0].span);
                        l.free_val(&location);
                        converted.map_err(|_| {
                            l.err(
                                args[0].span,
                                "X3017",
                                "Texture3D.Load expects int4(x, y, z, mip)",
                            )
                        })?
                    };
                    let aoffimmi = if let Some(off_expr) = args.get(1) {
                        Some(try_const_ivec_offset(off_expr, 3).ok_or_else(|| {
                            l.err(
                                off_expr.span,
                                "X3017",
                                "Texture3D.Load offset must be a constant int3",
                            )
                        })?)
                    } else {
                        None
                    };
                    let dst = l.alloc_temp();
                    if let Some(se) = status_expr {
                        let sr = l.alloc_temp();
                        l.sm5.emit_body_ext(
                            OP_SPARSE_LD,
                            0,
                            false,
                            false,
                            aoffimmi,
                            &[
                                Op::dst_r(dst, ty_mask(&elem)),
                                Op::dst_r(sr, 0x1),
                                Op::src_r(coord.regs[0], [0, 1, 2, 3]),
                                l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                            ],
                        );
                        write_u32_out_arg(l, se, sr, 0, se.span)?;
                        l.free_regs(&[sr]);
                    } else {
                        l.sm5.emit_body_ext(
                            crate::dxbc::SM5_OP_LD,
                            0,
                            false,
                            false,
                            aoffimmi,
                            &[
                                Op::dst_r(dst, ty_mask(&elem)),
                                Op::src_r(coord.regs[0], [0, 1, 2, 3]),
                                l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                            ],
                        );
                    }
                    l.free_val(&coord);
                    Ok(Val {
                        ty: *elem,
                        regs: vec![dst],
                    })
                }
                _ => Err(l.err(
                    span,
                    "X3020",
                    format!("unsupported Texture3D method `{method}`"),
                )),
            }
        }
        Ty::TextureCube(elem) => {
            let tgt = ResTarget {
                label: "TextureCube",
                sym_id: t_sym_id,
                slot: t_slot,
                rel_reg: t_rel,
                coord_comps: 3,
                is_uav: false,
            };
            match method {
                "Sample" | "SampleLevel" | "SampleBias" | "SampleGrad" | "SampleCmp"
                | "SampleCmpLevelZero" => emit_texture_sample(l, &tgt, method, true, args, span),
                "Gather" | "GatherRed" | "GatherGreen" | "GatherBlue" | "GatherAlpha"
                | "GatherCmp" | "GatherCmpRed" | "GatherCmpGreen" | "GatherCmpBlue"
                | "GatherCmpAlpha" => emit_texture_gather(l, &tgt, method, &elem, args, span),
                "CalculateLevelOfDetail" | "CalculateLevelOfDetailUnclamped" => {
                    emit_texture_lod(l, &tgt, method, args, span)
                }
                "GetDimensions" => emit_resinfo_get_dimensions(l, &tgt, args, &[0, 1], true, span),
                _ => Err(l.err(
                    span,
                    "X3020",
                    format!("unsupported TextureCube method `{method}`"),
                )),
            }
        }
        Ty::TextureCubeArray(elem) => {
            let tgt = ResTarget {
                label: "TextureCubeArray",
                sym_id: t_sym_id,
                slot: t_slot,
                rel_reg: t_rel,
                coord_comps: 4,
                is_uav: false,
            };
            match method {
                "Sample" | "SampleLevel" | "SampleBias" | "SampleGrad" | "SampleCmp"
                | "SampleCmpLevelZero" => emit_texture_sample(l, &tgt, method, true, args, span),
                "Gather" | "GatherRed" | "GatherGreen" | "GatherBlue" | "GatherAlpha"
                | "GatherCmp" | "GatherCmpRed" | "GatherCmpGreen" | "GatherCmpBlue"
                | "GatherCmpAlpha" => emit_texture_gather(l, &tgt, method, &elem, args, span),
                "CalculateLevelOfDetail" | "CalculateLevelOfDetailUnclamped" => {
                    emit_texture_lod(l, &tgt, method, args, span)
                }
                "GetDimensions" => {
                    emit_resinfo_get_dimensions(l, &tgt, args, &[0, 1, 2], true, span)
                }
                _ => Err(l.err(
                    span,
                    "X3020",
                    format!("unsupported TextureCubeArray method `{method}`"),
                )),
            }
        }
        Ty::Texture2DMS(elem) => match method {
            "Load" => {
                if args.len() < 2 || args.len() > 3 {
                    return Err(l.err(
                        span,
                        "X3013",
                        format!(
                            "`Texture2DMS.Load` expects 2 or 3 argument(s), got {}",
                            args.len()
                        ),
                    ));
                }
                validate_tex_elem_ty(l, &elem, "Texture2DMS.Load", span)?;
                let cv = l.eval_expr(&args[0])?;
                let coord = l.cast_val(&cv, &Ty::Vec(ScalarTy::Int, 2), args[0].span)?;
                l.free_val(&cv);
                let sv = l.eval_expr(&args[1])?;
                let sample_idx = l.cast_val(&sv, &Ty::Scalar(ScalarTy::Int), args[1].span)?;
                l.free_val(&sv);
                let aoffimmi = if let Some(off_expr) = args.get(2) {
                    Some(try_const_ivec_offset(off_expr, 2).ok_or_else(|| {
                        l.err(
                            off_expr.span,
                            "X3017",
                            "Texture2DMS.Load offset must be a constant int2",
                        )
                    })?)
                } else {
                    None
                };
                let dst = l.alloc_temp();
                l.sm5.emit_body_ext(
                    OP_LD_MS,
                    0,
                    false,
                    false,
                    aoffimmi,
                    &[
                        Op::dst_r(dst, ty_mask(&elem)),
                        Op::src_r(coord.regs[0], [0, 1, 0, 0]),
                        l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                        Op::src_r(sample_idx.regs[0], [0, 0, 0, 0]),
                    ],
                );
                l.free_val(&coord);
                l.free_val(&sample_idx);
                Ok(Val {
                    ty: *elem,
                    regs: vec![dst],
                })
            }
            "GetDimensions" => emit_resinfo_get_dimensions(
                l,
                &ResTarget {
                    label: "Texture2DMS",
                    sym_id: t_sym_id,
                    slot: t_slot,
                    rel_reg: t_rel,
                    coord_comps: 2,
                    is_uav: false,
                },
                args,
                &[0, 1, 3],
                false,
                span,
            ),
            "GetSamplePosition" => {
                expect_arg_count(l, "Texture2DMS.GetSamplePosition", args, 1, span)?;
                let sv = l.eval_expr(&args[0])?;
                let sample_idx = l.cast_val(&sv, &Ty::Scalar(ScalarTy::Int), args[0].span)?;
                l.free_val(&sv);
                let dst = l.alloc_temp();
                l.sm5.emit_body(
                    OP_SAMPLE_POS,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0x3),
                        l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                        Op::src_r(sample_idx.regs[0], [0, 0, 0, 0]),
                    ],
                );
                l.free_val(&sample_idx);
                Ok(Val {
                    ty: Ty::Vec(ScalarTy::Float, 2),
                    regs: vec![dst],
                })
            }
            _ => Err(l.err(
                span,
                "X3020",
                format!("unsupported Texture2DMS method `{method}`"),
            )),
        },
        Ty::Texture2DMSArray(elem) => match method {
            "Load" => {
                if args.len() < 2 || args.len() > 3 {
                    return Err(l.err(
                        span,
                        "X3013",
                        format!(
                            "`Texture2DMSArray.Load` expects 2 or 3 argument(s), got {}",
                            args.len()
                        ),
                    ));
                }
                validate_tex_elem_ty(l, &elem, "Texture2DMSArray.Load", span)?;
                let cv = l.eval_expr(&args[0])?;
                let coord = l.cast_val(&cv, &Ty::Vec(ScalarTy::Int, 3), args[0].span)?;
                l.free_val(&cv);
                let sv = l.eval_expr(&args[1])?;
                let sample_idx = l.cast_val(&sv, &Ty::Scalar(ScalarTy::Int), args[1].span)?;
                l.free_val(&sv);
                let aoffimmi = if let Some(off_expr) = args.get(2) {
                    Some(try_const_ivec_offset(off_expr, 2).ok_or_else(|| {
                        l.err(
                            off_expr.span,
                            "X3017",
                            "Texture2DMSArray.Load offset must be a constant int2",
                        )
                    })?)
                } else {
                    None
                };
                let dst = l.alloc_temp();
                l.sm5.emit_body_ext(
                    OP_LD_MS,
                    0,
                    false,
                    false,
                    aoffimmi,
                    &[
                        Op::dst_r(dst, ty_mask(&elem)),
                        Op::src_r(coord.regs[0], [0, 1, 2, 0]),
                        l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                        Op::src_r(sample_idx.regs[0], [0, 0, 0, 0]),
                    ],
                );
                l.free_val(&coord);
                l.free_val(&sample_idx);
                Ok(Val {
                    ty: *elem,
                    regs: vec![dst],
                })
            }
            "GetDimensions" => emit_resinfo_get_dimensions(
                l,
                &ResTarget {
                    label: "Texture2DMSArray",
                    sym_id: t_sym_id,
                    slot: t_slot,
                    rel_reg: t_rel,
                    coord_comps: 3,
                    is_uav: false,
                },
                args,
                &[0, 1, 2, 3],
                false,
                span,
            ),
            "GetSamplePosition" => {
                expect_arg_count(l, "Texture2DMSArray.GetSamplePosition", args, 1, span)?;
                let sv = l.eval_expr(&args[0])?;
                let sample_idx = l.cast_val(&sv, &Ty::Scalar(ScalarTy::Int), args[0].span)?;
                l.free_val(&sv);
                let dst = l.alloc_temp();
                l.sm5.emit_body(
                    OP_SAMPLE_POS,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0x3),
                        l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                        Op::src_r(sample_idx.regs[0], [0, 0, 0, 0]),
                    ],
                );
                l.free_val(&sample_idx);
                Ok(Val {
                    ty: Ty::Vec(ScalarTy::Float, 2),
                    regs: vec![dst],
                })
            }
            _ => Err(l.err(
                span,
                "X3020",
                format!("unsupported Texture2DMSArray method `{method}`"),
            )),
        },
        Ty::RwTexture1D(ref elem)
        | Ty::RwTexture1DArray(ref elem)
        | Ty::RwTexture2D(ref elem)
        | Ty::RwTexture2DArray(ref elem)
        | Ty::RwTexture3D(ref elem) => {
            let (label, coord_comps, out_lanes): (&'static str, u8, &[u8]) = match &res_ty {
                Ty::RwTexture1D(_) => ("RWTexture1D", 1, &[0]),
                Ty::RwTexture1DArray(_) => ("RWTexture1DArray", 2, &[0, 1]),
                Ty::RwTexture2D(_) => ("RWTexture2D", 2, &[0, 1]),
                Ty::RwTexture2DArray(_) => ("RWTexture2DArray", 3, &[0, 1, 2]),
                _ => ("RWTexture3D", 3, &[0, 1, 2]),
            };
            let coord_swz = match coord_comps {
                1 => [0, 0, 0, 0],
                2 => [0, 1, 0, 0],
                _ => [0, 1, 2, 0],
            };
            let coord_ty = if coord_comps == 1 {
                Ty::Scalar(ScalarTy::Int)
            } else {
                Ty::Vec(ScalarTy::Int, coord_comps)
            };
            match method {
                "Load" => {
                    expect_arg_count(l, &format!("{label}.Load"), args, 1, span)?;
                    validate_tex_elem_ty(l, elem, &format!("{label}.Load"), span)?;
                    let cv = l.eval_expr(&args[0])?;
                    let coord = l.cast_val(&cv, &coord_ty, args[0].span)?;
                    l.free_val(&cv);
                    let dst = l.alloc_temp();
                    l.sm5.emit_body(
                        OP_LD_UAV_TYPED,
                        false,
                        false,
                        &[
                            Op::dst_r(dst, ty_mask(elem)),
                            Op::src_r(coord.regs[0], coord_swz),
                            l.op_u_src_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                        ],
                    );
                    l.free_val(&coord);
                    Ok(Val {
                        ty: (**elem).clone(),
                        regs: vec![dst],
                    })
                }
                "GetDimensions" => emit_resinfo_get_dimensions(
                    l,
                    &ResTarget {
                        label,
                        sym_id: t_sym_id,
                        slot: t_slot,
                        rel_reg: t_rel,
                        coord_comps,
                        is_uav: true,
                    },
                    args,
                    out_lanes,
                    false,
                    span,
                ),
                _ => Err(l.err(
                    span,
                    "X3020",
                    format!("unsupported {label} method `{method}`"),
                )),
            }
        }
        Ty::Buffer(elem) => match method {
            "Load" => {
                expect_arg_count(l, "Buffer.Load", args, 1, span)?;
                validate_tex_elem_ty(l, &elem, "Buffer.Load", span)?;
                let idx_v = l.eval_expr(&args[0])?;
                let idx_i = l.cast_val(&idx_v, &Ty::Scalar(ScalarTy::Int), args[0].span)?;
                l.free_val(&idx_v);
                let dst = l.alloc_temp();
                l.sm5.emit_body(
                    crate::dxbc::SM5_OP_LD,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, ty_mask(&elem)),
                        Op::src_r(idx_i.regs[0], [0, 0, 0, 0]),
                        l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                    ],
                );
                l.free_val(&idx_i);
                Ok(Val {
                    ty: *elem,
                    regs: vec![dst],
                })
            }
            "GetDimensions" => emit_resinfo_get_dimensions(
                l,
                &ResTarget {
                    label: "Buffer",
                    sym_id: t_sym_id,
                    slot: t_slot,
                    rel_reg: t_rel,
                    coord_comps: 1,
                    is_uav: false,
                },
                args,
                &[0],
                false,
                span,
            ),
            _ => Err(l.err(
                span,
                "X3020",
                format!("unsupported Buffer method `{method}`"),
            )),
        },
        Ty::RwBuffer(elem) => match method {
            "Load" => {
                expect_arg_count(l, "RWBuffer.Load", args, 1, span)?;
                validate_tex_elem_ty(l, &elem, "RWBuffer.Load", span)?;
                let idx_v = l.eval_expr(&args[0])?;
                let idx_i = l.cast_val(&idx_v, &Ty::Scalar(ScalarTy::Int), args[0].span)?;
                l.free_val(&idx_v);
                let dst = l.alloc_temp();
                l.sm5.emit_body(
                    OP_LD_UAV_TYPED,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, ty_mask(&elem)),
                        Op::src_r(idx_i.regs[0], [0, 0, 0, 0]),
                        l.op_u_src_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel),
                    ],
                );
                l.free_val(&idx_i);
                Ok(Val {
                    ty: *elem,
                    regs: vec![dst],
                })
            }
            "GetDimensions" => emit_resinfo_get_dimensions(
                l,
                &ResTarget {
                    label: "RWBuffer",
                    sym_id: t_sym_id,
                    slot: t_slot,
                    rel_reg: t_rel,
                    coord_comps: 1,
                    is_uav: true,
                },
                args,
                &[0],
                false,
                span,
            ),
            _ => Err(l.err(
                span,
                "X3020",
                format!("unsupported RWBuffer method `{method}`"),
            )),
        },
        Ty::StructuredBuffer(elem) => match method {
            "Load" => {
                expect_arg_count(l, "StructuredBuffer.Load", args, 1, span)?;
                let idx_v = l.eval_expr(&args[0])?;
                let idx_u = l.cast_val(&idx_v, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                l.free_val(&idx_v);
                let out = l.load_from_structured_rel(
                    false,
                    false,
                    t_sym_id,
                    t_slot,
                    t_rel,
                    idx_u.regs[0],
                    0,
                    &elem,
                    span,
                )?;
                l.free_val(&idx_u);
                Ok(out)
            }
            "GetDimensions" => {
                let stride = l.byte_size_for(&elem).max(2);
                emit_bufinfo_get_dimensions(
                    l,
                    &ResTarget {
                        label: "StructuredBuffer",
                        sym_id: t_sym_id,
                        slot: t_slot,
                        rel_reg: t_rel,
                        coord_comps: 1,
                        is_uav: false,
                    },
                    Some(stride),
                    args,
                    span,
                )
            }
            _ => Err(l.err(
                span,
                "X3020",
                format!("unsupported StructuredBuffer method `{method}`"),
            )),
        },
        Ty::RwStructuredBuffer(elem) => match method {
            "Load" => {
                expect_arg_count(l, "RWStructuredBuffer.Load", args, 1, span)?;
                let idx_v = l.eval_expr(&args[0])?;
                let idx_u = l.cast_val(&idx_v, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                l.free_val(&idx_v);
                let out = l.load_from_structured_rel(
                    true,
                    false,
                    t_sym_id,
                    t_slot,
                    t_rel,
                    idx_u.regs[0],
                    0,
                    &elem,
                    span,
                )?;
                l.free_val(&idx_u);
                Ok(out)
            }
            "IncrementCounter" => {
                expect_arg_count(l, "RWStructuredBuffer.IncrementCounter", args, 0, span)?;
                let dst = l.alloc_temp();
                l.sm5.emit_body(
                    OP_IMM_ATOMIC_ALLOC,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0x1),
                        l.op_u_dst_rel(t_sym_id, t_slot, 0xF, t_rel),
                    ],
                );
                Ok(Val {
                    ty: Ty::Scalar(ScalarTy::Uint),
                    regs: vec![dst],
                })
            }
            "DecrementCounter" => {
                expect_arg_count(l, "RWStructuredBuffer.DecrementCounter", args, 0, span)?;
                let dst = l.alloc_temp();
                l.sm5.emit_body(
                    OP_IMM_ATOMIC_CONSUME,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0x1),
                        l.op_u_dst_rel(t_sym_id, t_slot, 0xF, t_rel),
                    ],
                );
                Ok(Val {
                    ty: Ty::Scalar(ScalarTy::Uint),
                    regs: vec![dst],
                })
            }
            "GetDimensions" => {
                let stride = l.byte_size_for(&elem).max(2);
                emit_bufinfo_get_dimensions(
                    l,
                    &ResTarget {
                        label: "RWStructuredBuffer",
                        sym_id: t_sym_id,
                        slot: t_slot,
                        rel_reg: t_rel,
                        coord_comps: 1,
                        is_uav: true,
                    },
                    Some(stride),
                    args,
                    span,
                )
            }
            _ => Err(l.err(
                span,
                "X3020",
                format!("unsupported RWStructuredBuffer method `{method}`"),
            )),
        },
        Ty::AppendStructuredBuffer(elem) => match method {
            "Append" => {
                expect_arg_count(l, "AppendStructuredBuffer.Append", args, 1, span)?;
                let cv = l.eval_init(&elem, &args[0])?;
                let idx_r = l.alloc_temp();
                l.sm5.emit_body(
                    OP_IMM_ATOMIC_ALLOC,
                    false,
                    false,
                    &[
                        Op::dst_r(idx_r, 0x1),
                        l.op_u_dst_rel(t_sym_id, t_slot, 0xF, t_rel),
                    ],
                );
                l.store_to_structured_typed_rel(
                    false, t_sym_id, t_slot, t_rel, idx_r, 0, &cv, &elem, span,
                )?;
                l.free_regs(&[idx_r]);
                l.free_val(&cv);
                Ok(Val {
                    ty: Ty::Scalar(ScalarTy::Void),
                    regs: Vec::new(),
                })
            }
            "GetDimensions" => {
                let stride = l.byte_size_for(&elem).max(2);
                emit_bufinfo_get_dimensions(
                    l,
                    &ResTarget {
                        label: "AppendStructuredBuffer",
                        sym_id: t_sym_id,
                        slot: t_slot,
                        rel_reg: t_rel,
                        coord_comps: 1,
                        is_uav: true,
                    },
                    Some(stride),
                    args,
                    span,
                )
            }
            _ => Err(l.err(
                span,
                "X3020",
                format!("unsupported AppendStructuredBuffer method `{method}`"),
            )),
        },
        Ty::ConsumeStructuredBuffer(elem) => match method {
            "Consume" => {
                expect_arg_count(l, "ConsumeStructuredBuffer.Consume", args, 0, span)?;
                let idx_r = l.alloc_temp();
                l.sm5.emit_body(
                    OP_IMM_ATOMIC_CONSUME,
                    false,
                    false,
                    &[
                        Op::dst_r(idx_r, 0x1),
                        l.op_u_dst_rel(t_sym_id, t_slot, 0xF, t_rel),
                    ],
                );
                let out = l.load_from_structured_rel(
                    true, false, t_sym_id, t_slot, t_rel, idx_r, 0, &elem, span,
                )?;
                l.free_regs(&[idx_r]);
                Ok(out)
            }
            "GetDimensions" => {
                let stride = l.byte_size_for(&elem).max(2);
                emit_bufinfo_get_dimensions(
                    l,
                    &ResTarget {
                        label: "ConsumeStructuredBuffer",
                        sym_id: t_sym_id,
                        slot: t_slot,
                        rel_reg: t_rel,
                        coord_comps: 1,
                        is_uav: true,
                    },
                    Some(stride),
                    args,
                    span,
                )
            }
            _ => Err(l.err(
                span,
                "X3020",
                format!("unsupported ConsumeStructuredBuffer method `{method}`"),
            )),
        },
        Ty::ByteAddressBuffer { rw } => {
            if method == "GetDimensions" {
                return emit_bufinfo_get_dimensions(
                    l,
                    &ResTarget {
                        label: if rw {
                            "RWByteAddressBuffer"
                        } else {
                            "ByteAddressBuffer"
                        },
                        sym_id: t_sym_id,
                        slot: t_slot,
                        rel_reg: t_rel,
                        coord_comps: 1,
                        is_uav: rw,
                    },
                    None,
                    args,
                    span,
                );
            }
            if rw
                && matches!(
                    method,
                    "InterlockedAdd"
                        | "InterlockedAnd"
                        | "InterlockedOr"
                        | "InterlockedXor"
                        | "InterlockedMin"
                        | "InterlockedMax"
                        | "InterlockedExchange"
                        | "InterlockedCompareStore"
                        | "InterlockedCompareExchange"
                        | "InterlockedAdd64"
                        | "InterlockedAnd64"
                        | "InterlockedOr64"
                        | "InterlockedXor64"
                        | "InterlockedMin64"
                        | "InterlockedMax64"
                        | "InterlockedExchange64"
                        | "InterlockedCompareStore64"
                        | "InterlockedCompareExchange64"
                )
            {
                if args.is_empty() {
                    return Err(l.err(
                        span,
                        "X3013",
                        format!("`RWByteAddressBuffer.{method}` expects byte address argument"),
                    ));
                }
                let addr = l.eval_expr(&args[0])?;
                let addr_u = l.cast_val(&addr, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                l.free_val(&addr);
                let res_op = l.op_u_dst_rel(t_sym_id, t_slot, 0x1, t_rel);
                let inferred_rhs = args.get(1).and_then(|a| l.infer_expr_ty(a));
                let is_rhs_64 = inferred_rhs
                    .as_ref()
                    .and_then(|t| t.scalar_kind())
                    .is_some_and(|s| matches!(s, ScalarTy::Int64 | ScalarTy::Uint64));
                let elem_ty = if method.ends_with("64") || is_rhs_64 {
                    inferred_rhs
                        .filter(|t| {
                            matches!(t.scalar_kind(), Some(ScalarTy::Int64 | ScalarTy::Uint64))
                        })
                        .unwrap_or(Ty::Scalar(ScalarTy::Uint64))
                } else {
                    inferred_rhs
                        .filter(|t| matches!(t.scalar_kind(), Some(ScalarTy::Int | ScalarTy::Uint)))
                        .unwrap_or(Ty::Scalar(ScalarTy::Uint))
                };
                return emit_interlocked_op(
                    l,
                    method,
                    res_op,
                    addr_u.regs[0],
                    true,
                    elem_ty,
                    &args[1..],
                    span,
                );
            }
            let (is_store, count) = match method {
                "Load" => (false, 1u8),
                "Load2" => (false, 2),
                "Load3" => (false, 3),
                "Load4" => (false, 4),
                "Store" if rw => (true, 1),
                "Store2" if rw => (true, 2),
                "Store3" if rw => (true, 3),
                "Store4" if rw => (true, 4),
                _ => {
                    return Err(l.err(
                        span,
                        "X3020",
                        format!("unsupported ByteAddressBuffer method `{method}`"),
                    ));
                }
            };
            let mask = (1u8 << count) - 1;
            let val_ty = if count == 1 {
                Ty::Scalar(ScalarTy::Uint)
            } else {
                Ty::Vec(ScalarTy::Uint, count)
            };
            if is_store {
                expect_arg_count(l, &format!("RWByteAddressBuffer.{method}"), args, 2, span)?;
                let addr = l.eval_expr(&args[0])?;
                let addr_u = l.cast_val(&addr, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                l.free_val(&addr);
                let val = l.eval_expr(&args[1])?;
                let val_u = l.cast_val(&val, &val_ty, args[1].span)?;
                l.free_val(&val);
                l.sm5.emit_body(
                    OP_STORE_RAW,
                    false,
                    false,
                    &[
                        l.op_u_dst_rel(t_sym_id, t_slot, mask, t_rel),
                        Op::src_r(addr_u.regs[0], [0, 0, 0, 0]),
                        Op::src_r(val_u.regs[0], [0, 1, 2, 3]),
                    ],
                );
                l.free_val(&addr_u);
                l.free_val(&val_u);
                return Ok(Val {
                    ty: Ty::Scalar(ScalarTy::Void),
                    regs: Vec::new(),
                });
            }
            expect_arg_count(l, &format!("ByteAddressBuffer.{method}"), args, 1, span)?;
            let addr = l.eval_expr(&args[0])?;
            let addr_u = l.cast_val(&addr, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
            l.free_val(&addr);
            let dst = l.alloc_temp();
            let src_res = if rw {
                l.op_u_src_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel)
            } else {
                l.op_t_rel(t_sym_id, t_slot, [0, 1, 2, 3], t_rel)
            };
            l.sm5.emit_body(
                OP_LD_RAW,
                false,
                false,
                &[
                    Op::dst_r(dst, mask),
                    Op::src_r(addr_u.regs[0], [0, 0, 0, 0]),
                    src_res,
                ],
            );
            l.free_val(&addr_u);
            Ok(Val {
                ty: val_ty,
                regs: vec![dst],
            })
        }
        _ => Err(l.err(
            span,
            "X3020",
            format!("method `{method}` not supported on resource `{res_ty:?}`"),
        )),
    };
    if let Some(tv) = &t_tmp_val {
        l.free_val(tv);
    }
    result
}

pub(crate) fn eval_templated_method_call(
    l: &mut Lowerer<'_>,
    obj: &Expr,
    method: &str,
    ty_arg: &Ty,
    args: &[Expr],
    span: Span,
) -> Result<Val, HlslCompileError> {
    let res = resolve_resource_by_expr(l, obj, span)?;
    let res_ty = res.ty;
    let t_slot = res.slot;
    let t_sym_id = res.sym_id;
    let t_rel = res.rel_reg;
    let t_tmp_val = res.tmp_val;
    let result = match res_ty {
        Ty::ByteAddressBuffer { rw } => match method {
            "Load" => {
                expect_arg_count(l, "ByteAddressBuffer.Load<T>", args, 1, span)?;
                let addr = l.eval_expr(&args[0])?;
                let addr_u = l.cast_val(&addr, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                l.free_val(&addr);
                let out = l.load_from_raw_typed(
                    rw,
                    t_sym_id,
                    t_slot,
                    t_rel,
                    addr_u.regs[0],
                    0,
                    ty_arg,
                    span,
                );
                l.free_val(&addr_u);
                out
            }
            "Store" if rw => {
                expect_arg_count(l, "RWByteAddressBuffer.Store<T>", args, 2, span)?;
                let addr = l.eval_expr(&args[0])?;
                let addr_u = l.cast_val(&addr, &Ty::Scalar(ScalarTy::Uint), args[0].span)?;
                l.free_val(&addr);
                let val = l.eval_init(ty_arg, &args[1])?;
                let out = l.store_to_raw_typed(
                    t_sym_id,
                    t_slot,
                    t_rel,
                    addr_u.regs[0],
                    0,
                    &val,
                    ty_arg,
                    span,
                );
                l.free_val(&val);
                l.free_val(&addr_u);
                out?;
                Ok(Val {
                    ty: Ty::Scalar(ScalarTy::Void),
                    regs: Vec::new(),
                })
            }
            "Store" => Err(l.err(
                span,
                "X3020",
                "cannot call Store<T> on read-only ByteAddressBuffer",
            )),
            _ => Err(l.err(
                span,
                "X3020",
                format!("unsupported templated ByteAddressBuffer method `{method}<T>`"),
            )),
        },
        _ => Err(l.err(
            span,
            "X3020",
            format!("templated method `{method}<T>` not supported on resource `{res_ty:?}`"),
        )),
    };
    if let Some(tv) = &t_tmp_val {
        l.free_val(tv);
    }
    result
}

pub(super) fn eval_ray_query_method(
    l: &mut Lowerer<'_>,
    rq_id: u32,
    static_flags: u32,
    method: &str,
    args: &[Expr],
    span: Span,
) -> Result<Val, HlslCompileError> {
    match method {
        "TraceRayInline" => {
            expect_arg_count(l, "RayQuery.TraceRayInline", args, 4, span)?;
            let res = resolve_resource_by_expr(l, &args[0], span)?;
            if !matches!(res.ty, Ty::RaytracingAccelerationStructure) {
                if let Some(tv) = &res.tmp_val {
                    l.free_val(tv);
                }
                return Err(l.err(
                    args[0].span,
                    "X3017",
                    "RayQuery.TraceRayInline expects a RaytracingAccelerationStructure as argument 0",
                ));
            }
            let flags_v = l.eval_expr(&args[1])?;
            let flags_u = l.cast_val(&flags_v, &Ty::Scalar(ScalarTy::Uint), args[1].span)?;
            l.free_val(&flags_v);
            let combined_flags_r = if static_flags != 0 {
                let dst = l.alloc_temp();
                l.sm5.emit_body(
                    OP_OR,
                    false,
                    false,
                    &[
                        Op::dst_r(dst, 0x1),
                        Op::src_r(flags_u.regs[0], [0, 0, 0, 0]),
                        Op::imm1(static_flags),
                    ],
                );
                l.free_val(&flags_u);
                dst
            } else {
                flags_u.regs[0]
            };

            let mask_v = l.eval_expr(&args[2])?;
            let mask_u = l.cast_val(&mask_v, &Ty::Scalar(ScalarTy::Uint), args[2].span)?;
            l.free_val(&mask_v);

            let ray_ty = l.infer_expr_ty(&args[3]);
            if !matches!(ray_ty, Some(Ty::Struct(ref n)) if n == "RayDesc") {
                l.free_regs(&[combined_flags_r]);
                l.free_val(&mask_u);
                if let Some(tv) = &res.tmp_val {
                    l.free_val(tv);
                }
                return Err(l.err(
                    args[3].span,
                    "X3017",
                    "RayQuery.TraceRayInline expects a RayDesc struct as argument 3",
                ));
            }
            let mk_field = |field: &str| Expr {
                kind: ExprKind::Member(Box::new(args[3].clone()), field.to_owned()),
                span: args[3].span,
            };
            let orig_raw = l.eval_expr(&mk_field("Origin"))?;
            let orig = l.cast_val(&orig_raw, &Ty::Vec(ScalarTy::Float, 3), args[3].span)?;
            l.free_val(&orig_raw);
            let tmin_raw = l.eval_expr(&mk_field("TMin"))?;
            let tmin = l.cast_val(&tmin_raw, &Ty::Scalar(ScalarTy::Float), args[3].span)?;
            l.free_val(&tmin_raw);
            let dir_raw = l.eval_expr(&mk_field("Direction"))?;
            let dir = l.cast_val(&dir_raw, &Ty::Vec(ScalarTy::Float, 3), args[3].span)?;
            l.free_val(&dir_raw);
            let tmax_raw = l.eval_expr(&mk_field("TMax"))?;
            let tmax = l.cast_val(&tmax_raw, &Ty::Scalar(ScalarTy::Float), args[3].span)?;
            l.free_val(&tmax_raw);

            let orig_tmin = l.alloc_temp();
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[
                    Op::dst_r(orig_tmin, 0x7),
                    Op::src_r(orig.regs[0], [0, 1, 2, 2]),
                ],
            );
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[
                    Op::dst_r(orig_tmin, 0x8),
                    Op::src_r(tmin.regs[0], [0, 0, 0, 0]),
                ],
            );
            let dir_tmax = l.alloc_temp();
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[
                    Op::dst_r(dir_tmax, 0x7),
                    Op::src_r(dir.regs[0], [0, 1, 2, 2]),
                ],
            );
            l.sm5.emit_body(
                OP_MOV,
                false,
                false,
                &[
                    Op::dst_r(dir_tmax, 0x8),
                    Op::src_r(tmax.regs[0], [0, 0, 0, 0]),
                ],
            );
            l.sm5.emit_body(
                crate::dxbc::SM5_OP_RAY_QUERY_TRACE_RAY_INLINE,
                false,
                false,
                &[
                    Op::imm1(rq_id),
                    l.op_t_rel(res.sym_id, res.slot, [0, 1, 2, 3], res.rel_reg),
                    Op::src_r(combined_flags_r, [0, 0, 0, 0]),
                    Op::src_r(mask_u.regs[0], [0, 0, 0, 0]),
                    Op::src_r(orig_tmin, [0, 1, 2, 3]),
                    Op::src_r(dir_tmax, [0, 1, 2, 3]),
                ],
            );
            l.free_regs(&[combined_flags_r, orig_tmin, dir_tmax]);
            l.free_val(&mask_u);
            l.free_val(&orig);
            l.free_val(&tmin);
            l.free_val(&dir);
            l.free_val(&tmax);
            if let Some(tv) = &res.tmp_val {
                l.free_val(tv);
            }
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Void),
                regs: Vec::new(),
            })
        }
        "Proceed" => {
            expect_arg_count(l, "RayQuery.Proceed", args, 0, span)?;
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                crate::dxbc::SM5_OP_RAY_QUERY_PROCEED,
                false,
                false,
                &[Op::dst_r(dst, 0x1), Op::imm1(rq_id)],
            );
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Bool),
                regs: vec![dst],
            })
        }
        "Abort" => {
            expect_arg_count(l, "RayQuery.Abort", args, 0, span)?;
            l.sm5.emit_body(
                crate::dxbc::SM5_OP_RAY_QUERY_ABORT,
                false,
                false,
                &[Op::imm1(rq_id)],
            );
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Void),
                regs: Vec::new(),
            })
        }
        "CommitNonOpaqueTriangleHit" => {
            expect_arg_count(l, "RayQuery.CommitNonOpaqueTriangleHit", args, 0, span)?;
            l.sm5.emit_body(
                crate::dxbc::SM5_OP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT,
                false,
                false,
                &[Op::imm1(rq_id)],
            );
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Void),
                regs: Vec::new(),
            })
        }
        "CommittedStatus"
        | "CommittedInstanceID"
        | "CommittedPrimitiveIndex"
        | "CommittedGeometryIndex"
        | "CandidateType" => {
            expect_arg_count(l, &format!("RayQuery.{method}"), args, 0, span)?;
            let op = match method {
                "CommittedStatus" => crate::dxbc::SM5_OP_RAY_QUERY_COMMITTED_STATUS,
                "CommittedInstanceID" => crate::dxbc::SM5_OP_RAY_QUERY_COMMITTED_INSTANCE_ID,
                "CommittedPrimitiveIndex" => {
                    crate::dxbc::SM5_OP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX
                }
                "CommittedGeometryIndex" => crate::dxbc::SM5_OP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX,
                _ => crate::dxbc::SM5_OP_RAY_QUERY_CANDIDATE_TYPE,
            };
            let dst = l.alloc_temp();
            l.sm5
                .emit_body(op, false, false, &[Op::dst_r(dst, 0x1), Op::imm1(rq_id)]);
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Uint),
                regs: vec![dst],
            })
        }
        "CommittedRayT" | "CandidateTriangleRayT" => {
            expect_arg_count(l, &format!("RayQuery.{method}"), args, 0, span)?;
            let op = if method == "CommittedRayT" {
                crate::dxbc::SM5_OP_RAY_QUERY_COMMITTED_RAY_T
            } else {
                crate::dxbc::SM5_OP_RAY_QUERY_CANDIDATE_TRIANGLE_RAY_T
            };
            let dst = l.alloc_temp();
            l.sm5
                .emit_body(op, false, false, &[Op::dst_r(dst, 0x1), Op::imm1(rq_id)]);
            Ok(Val {
                ty: Ty::Scalar(ScalarTy::Float),
                regs: vec![dst],
            })
        }
        "CommittedTriangleBarycentrics" => {
            expect_arg_count(l, "RayQuery.CommittedTriangleBarycentrics", args, 0, span)?;
            let dst = l.alloc_temp();
            l.sm5.emit_body(
                crate::dxbc::SM5_OP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS,
                false,
                false,
                &[Op::dst_r(dst, 0x3), Op::imm1(rq_id)],
            );
            Ok(Val {
                ty: Ty::Vec(ScalarTy::Float, 2),
                regs: vec![dst],
            })
        }
        _ => Err(l.err(
            span,
            "X3020",
            format!("unsupported RayQuery method `{method}`"),
        )),
    }
}
