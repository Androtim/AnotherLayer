//! MSVC x64 C++ Exception Handling runtime glue and Win64 trampolines.
//!
//! Bridges [`super::cxx_eh`] metadata parsing, matching, and unwind planning
//! with the active Linux `x86_64` guest execution environment (`_CxxThrowException`,
//! `__CxxFrameHandler3`, `std::uncaught_exceptions`, and current-exception TLS).

use super::*;

thread_local! {
    static TLS_CXX_EXCEPTION_STATE: UnsafeCell<[usize; 2]> = const { UnsafeCell::new([0, 0]) };
}

pub(super) unsafe extern "win64" fn hle_vcrt_current_exception() -> *mut *mut c_void {
    TLS_CXX_EXCEPTION_STATE.with(|cell| cell.get().cast::<*mut c_void>())
}

pub(super) unsafe extern "win64" fn hle_vcrt_current_exception_context() -> *mut *mut c_void {
    TLS_CXX_EXCEPTION_STATE.with(|cell| cell.get().cast::<*mut c_void>().add(1))
}

pub(super) fn resolve_guest_image_base_for_addr(addr: u64) -> u64 {
    if addr == 0 {
        return 0;
    }
    if let Some(env) = LinuxExecEnv::get_env() {
        let mods = env
            .loaded_guest_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(m) = mods
            .values()
            .find(|m| addr >= m.base_addr && addr < m.base_addr.saturating_add(m.image_size))
        {
            return m.base_addr;
        }
    }
    if let Some(disp) = active_seh_dispatcher() {
        if let Some((base, _)) = disp.registry().lookup(addr) {
            return base;
        }
    }
    0
}

pub(super) unsafe extern "win64" fn hle_vcrt_uncaught_exceptions() -> i32 {
    cxx_eh::current_uncaught_exceptions()
}

pub(super) unsafe extern "win64" fn hle_msvcp_uncaught_exception() -> u8 {
    u8::from(cxx_eh::current_uncaught_exceptions() > 0)
}

unsafe extern "win64" fn cxx_consolidate_catch_callback(_exc_record: *mut u8) -> u64 {
    let Some(pending) = cxx_eh::TLS_CXX_EH.with(|st| st.borrow_mut().pending_consolidations.pop())
    else {
        return 0;
    };

    let mem = LinuxExecMem::new();
    let mut parent_context = [0u8; WIN64_CONTEXT_SIZE];
    if pending.unwind_ctx_ptr != 0 {
        let _ = mem.read_bytes(pending.unwind_ctx_ptr, &mut parent_context);
    }
    // `RtlUnwindEx` overwrites `CONTEXT::Rip` with `target_ip` (`0` for consolidation) before
    // invoking this callback. Restore the real `parent_control_pc` so Pass 2 unwinds from
    // `parent_context` cleanly, and virtually unwind one frame to obtain `parent_caller_context`
    // for Pass 1 search if the catch funclet rethrows or throws a nested exception.
    parent_context[0xF8..0x100].copy_from_slice(&pending.parent_control_pc.to_le_bytes());
    let mut parent_caller_context = parent_context;
    if pending.parent_control_pc != 0 {
        if let Some(disp) = active_seh_dispatcher() {
            let mut img_base = 0u64;
            let rf_ptr = disp.rtl_lookup_function_entry(
                &mem,
                pending.parent_control_pc,
                &raw mut img_base as usize as u64,
            );
            let rf_addr = rf_ptr as usize as u64;
            if rf_addr != 0 {
                let _ = disp.rtl_virtual_unwind(
                    &mem,
                    0,
                    img_base,
                    pending.parent_control_pc,
                    rf_addr,
                    parent_caller_context.as_mut_ptr() as usize as u64,
                    0,
                    0,
                );
            }
        }
    }

    let _ = cxx_eh::build_catch_object(
        &mem,
        pending.target_frame,
        &pending.handler,
        pending.catchable.as_ref(),
        pending.exc_object,
        pending.throw_image_base,
        |copy_ctor_va, dst_addr, src_addr, has_vbase| {
            if !mem.is_executable(copy_ctor_va) {
                return false;
            }
            if has_vbase {
                let ctor: unsafe extern "win64" fn(u64, u64, i32) =
                    std::mem::transmute(copy_ctor_va as usize);
                ctor(dst_addr, src_addr, 1);
            } else {
                let ctor: unsafe extern "win64" fn(u64, u64) =
                    std::mem::transmute(copy_ctor_va as usize);
                ctor(dst_addr, src_addr);
            }
            true
        },
    );

    let prev_current_exc = *hle_vcrt_current_exception() as usize;
    let prev_current_ctx = *hle_vcrt_current_exception_context() as usize;
    *hle_vcrt_current_exception() = pending.exc_object as usize as *mut c_void;
    *hle_vcrt_current_exception_context() = pending.unwind_ctx_ptr as usize as *mut c_void;

    cxx_eh::TLS_CXX_EH.with(|st| {
        let mut s = st.borrow_mut();
        s.uncaught_exceptions = s.uncaught_exceptions.saturating_sub(1).max(0);
        s.active_catches.push(cxx_eh::ActiveCatchFrame {
            exc_object: pending.exc_object,
            throw_info_addr: pending.throw_info_addr,
            throw_image_base: pending.throw_image_base,
            was_rethrown: false,
            prev_current_exc,
            prev_current_ctx,
            parent_establisher_frame: pending.target_frame,
            parent_context,
            parent_caller_context,
        });
    });

    // Clear in-flight outer unwind TLS so nested throws/catches inside the catch funclet
    // start from their own fresh guest context.
    ACTIVE_RAISE_EXCEPTION_CONTEXT.with(|c| {
        *c.borrow_mut() = None;
    });
    ACTIVE_UNWIND_START_CONTEXT.with(|c| {
        *c.borrow_mut() = None;
    });

    let handler_va = pending
        .handler_image_base
        .wrapping_add(u64::from(pending.handler.disp_of_handler));
    let cont_ip = if handler_va != 0 && mem.is_executable(handler_va) {
        let catch_fn: unsafe extern "win64" fn(u64, u64) -> u64 =
            std::mem::transmute(handler_va as usize);
        catch_fn(handler_va, pending.target_frame)
    } else {
        0
    };

    let popped = cxx_eh::TLS_CXX_EH.with(|st| st.borrow_mut().active_catches.pop());
    if let Some(frame) = popped {
        *hle_vcrt_current_exception() = frame.prev_current_exc as *mut c_void;
        *hle_vcrt_current_exception_context() = frame.prev_current_ctx as *mut c_void;
        if !frame.was_rethrown && pending.throw_info.pmfn_unwind != 0 && pending.exc_object != 0 {
            let dtor_va = pending
                .throw_image_base
                .wrapping_add(u64::from(pending.throw_info.pmfn_unwind));
            if mem.is_executable(dtor_va) {
                let dtor: unsafe extern "win64" fn(u64) = std::mem::transmute(dtor_va as usize);
                dtor(pending.exc_object);
            }
        }
    }

    cont_ip
}

pub(super) unsafe extern "win64" fn hle_vcrt_cxx_frame_handler(
    exc_record: *mut c_void,
    establisher_frame: u64,
    _ctx_record: *mut c_void,
    dispatcher_ctx: *mut c_void,
) -> i32 {
    let continue_search = ExceptionDisposition::ExceptionContinueSearch as i32;
    let exc_addr = exc_record as usize as u64;
    let dc_addr = dispatcher_ctx as usize as u64;
    if exc_addr == 0 || dc_addr == 0 {
        return continue_search;
    }

    let mem = LinuxExecMem::new();
    let Some(exc) = Win64ExceptionRecord::read_from_guest(&mem, exc_addr) else {
        return continue_search;
    };
    let mut dc_raw = [0u8; WIN64_DISPATCHER_CONTEXT_SIZE];
    if !mem.read_bytes(dc_addr, &mut dc_raw) {
        return continue_search;
    }
    let dc = Win64DispatcherContext::from_bytes(&dc_raw);

    let Some(fi) = cxx_eh::parse_func_info(&mem, dc.image_base, dc.handler_data) else {
        return continue_search;
    };
    let Some(cur_state) = cxx_eh::state_from_control_pc(&mem, dc.image_base, &fi, dc.control_pc)
    else {
        return continue_search;
    };
    let real_frame = cxx_eh::resolve_parent_establisher_frame(
        &mem,
        dc.image_base,
        &fi,
        cur_state,
        establisher_frame,
    );

    if (exc.exception_flags & crate::seh_unwind_ex::EXCEPTION_UNWIND) != 0 {
        let mut start_state = cur_state;
        if fi.disp_unwind_help != 0 {
            let help_addr = real_frame.wrapping_add(i64::from(fi.disp_unwind_help) as u64);
            let mut help_raw = [0u8; 4];
            if mem.read_bytes(help_addr, &mut help_raw) {
                let help_state = i32::from_le_bytes(help_raw);
                if help_state != cxx_eh::UNWIND_HELP_INIT
                    && help_state >= cxx_eh::EH_EMPTY_STATE
                    && help_state < fi.max_state
                {
                    start_state = help_state;
                }
            }
        }

        let target_state = if (exc.exception_flags & crate::seh_unwind_ex::EXCEPTION_TARGET_UNWIND)
            != 0
            && exc.exception_code == cxx_eh::STATUS_UNWIND_CONSOLIDATE
        {
            cxx_eh::TLS_CXX_EH
                .with(|st| {
                    st.borrow()
                        .pending_consolidations
                        .last()
                        .filter(|p| p.target_frame == real_frame)
                        .map(|p| p.target_unwind_state)
                })
                .unwrap_or(cxx_eh::EH_EMPTY_STATE)
        } else {
            cxx_eh::EH_EMPTY_STATE
        };

        let steps =
            cxx_eh::plan_unwind_actions(&mem, dc.image_base, &fi, start_state, target_state);
        for step in steps {
            if fi.disp_unwind_help != 0 {
                let help_addr = real_frame.wrapping_add(i64::from(fi.disp_unwind_help) as u64);
                let _ = mem.write_bytes(help_addr, &step.to_state.to_le_bytes());
            }
            if step.action_rva != 0 {
                let action_va = dc.image_base.wrapping_add(u64::from(step.action_rva));
                if mem.is_executable(action_va) {
                    let action_fn: unsafe extern "win64" fn(u64, u64) =
                        std::mem::transmute(action_va as usize);
                    action_fn(action_va, real_frame);
                }
            }
        }
        return continue_search;
    }

    // Pass 1 (search): only match MSVC C++ exceptions (`0xE06D7363`).
    if exc.exception_code != cxx_eh::EH_EXCEPTION_NUMBER || exc.number_parameters < 3 {
        return continue_search;
    }
    let exc_object = exc.exception_information[1];
    let throw_info_addr = exc.exception_information[2];
    let throw_image_base = if exc.number_parameters >= 4 && exc.exception_information[3] != 0 {
        exc.exception_information[3]
    } else {
        resolve_guest_image_base_for_addr(throw_info_addr)
    };
    let Some(throw_info) = cxx_eh::parse_throw_info(&mem, throw_info_addr) else {
        return continue_search;
    };

    let Some(matched) = cxx_eh::find_matching_handler(
        &mem,
        dc.image_base,
        &fi,
        cur_state,
        throw_image_base,
        &throw_info,
    ) else {
        return continue_search;
    };

    // If this catch handler belongs to an outer frame above one or more active catch funclets
    // (for example a rethrow or nested throw inside a catch block), unwind the active catch
    // stack entries and hand `RtlUnwindEx` the outer parent guest CONTEXT so frame walking
    // stays purely in guest PE `.pdata` frames.
    let mut bridged_start_ctx: Option<[u8; WIN64_CONTEXT_SIZE]> = None;
    cxx_eh::TLS_CXX_EH.with(|st| {
        let mut s = st.borrow_mut();
        while let Some(top) = s.active_catches.last() {
            if top.parent_establisher_frame < real_frame {
                let popped = s.active_catches.pop();
                if let Some(frame) = popped {
                    *hle_vcrt_current_exception() = frame.prev_current_exc as *mut c_void;
                    *hle_vcrt_current_exception_context() = frame.prev_current_ctx as *mut c_void;
                    bridged_start_ctx = Some(frame.parent_context);
                }
            } else {
                break;
            }
        }
    });
    if let Some(parent_ctx) = bridged_start_ctx {
        ACTIVE_RAISE_EXCEPTION_CONTEXT.with(|c| {
            *c.borrow_mut() = Some(parent_ctx);
        });
    }

    let mut unwind_ctx = [0u8; WIN64_CONTEXT_SIZE];
    let mut history_table = [0u8; WIN64_UNWIND_HISTORY_TABLE_SIZE];
    let pending = cxx_eh::PendingCxxConsolidation {
        target_frame: real_frame,
        target_unwind_state: matched.try_block.try_low.saturating_sub(1),
        parent_control_pc: dc.control_pc,
        handler_image_base: dc.image_base,
        handler: matched.handler,
        catchable: matched.catchable,
        exc_object,
        throw_info_addr,
        throw_info,
        throw_image_base,
        unwind_ctx_ptr: unwind_ctx.as_mut_ptr() as usize as u64,
    };
    cxx_eh::TLS_CXX_EH.with(|st| {
        st.borrow_mut().pending_consolidations.push(pending);
    });

    let mut consolidate_exc = Win64ExceptionRecord {
        exception_code: cxx_eh::STATUS_UNWIND_CONSOLIDATE,
        exception_flags: crate::seh_unwind_ex::EXCEPTION_NONCONTINUABLE,
        number_parameters: 1,
        ..Default::default()
    };
    consolidate_exc.exception_information[0] =
        cxx_consolidate_catch_callback as *const () as usize as u64;
    let mut consolidate_exc_bytes = consolidate_exc.to_bytes();

    hle_rtl_unwind_ex(
        real_frame,
        0,
        consolidate_exc_bytes.as_mut_ptr(),
        0,
        unwind_ctx.as_mut_ptr(),
        history_table.as_mut_ptr(),
    );

    // Defensive cleanup if `RtlUnwindEx` returned without transferring control.
    cxx_eh::TLS_CXX_EH.with(|st| {
        let mut s = st.borrow_mut();
        if s.pending_consolidations
            .last()
            .is_some_and(|p| p.target_frame == real_frame)
        {
            s.pending_consolidations.pop();
        }
    });
    continue_search
}

unsafe extern "win64" fn hle_vcrt_cxx_throw_exception_inner(
    exc_object: *mut c_void,
    throw_info: *const c_void,
    regs: *const CapturedRegisters,
) -> ! {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "vcruntime140.dll",
            "_CxxThrowException",
            HleCallDisposition::Handled,
        );
    }

    let (eff_obj, eff_ti_addr, eff_img_base) = if exc_object.is_null() && throw_info.is_null() {
        // C++ `throw;` rethrow: reuse the innermost active caught exception on this thread.
        cxx_eh::TLS_CXX_EH.with(|st| {
            let mut s = st.borrow_mut();
            if let Some(top) = s.active_catches.last_mut() {
                top.was_rethrown = true;
                (top.exc_object, top.throw_info_addr, top.throw_image_base)
            } else {
                (0, 0, 0)
            }
        })
    } else {
        let ti_addr = throw_info as usize as u64;
        (
            exc_object as usize as u64,
            ti_addr,
            resolve_guest_image_base_for_addr(ti_addr),
        )
    };

    if eff_ti_addr != 0 && !regs.is_null() {
        *hle_vcrt_current_exception() = eff_obj as usize as *mut c_void;
        cxx_eh::TLS_CXX_EH.with(|st| {
            let mut s = st.borrow_mut();
            s.uncaught_exceptions = s.uncaught_exceptions.saturating_add(1);
        });

        let params = [
            u64::from(cxx_eh::EH_MAGIC_NUMBER1),
            eff_obj,
            eff_ti_addr,
            eff_img_base,
        ];
        let _ = dispatch_win64_exception_with_regs(
            cxx_eh::EH_EXCEPTION_NUMBER,
            crate::seh_unwind_ex::EXCEPTION_NONCONTINUABLE,
            &params,
            regs,
        );

        cxx_eh::TLS_CXX_EH.with(|st| {
            let mut s = st.borrow_mut();
            s.uncaught_exceptions = s.uncaught_exceptions.saturating_sub(1).max(0);
        });
    } else {
        *hle_vcrt_current_exception() = eff_obj as usize as *mut c_void;
    }

    let mem = LinuxExecMem::new();
    let type_name = cxx_eh::parse_throw_info(&mem, eff_ti_addr)
        .and_then(|ti| cxx_eh::primary_thrown_type_name(&mem, eff_img_base, &ti))
        .unwrap_or_else(|| "<unknown>".to_owned());
    if let Some(env) = LinuxExecEnv::get_env() {
        let label = format!("CxxThrowException({type_name})");
        LinuxExecEnv::record_exit_and_clean_env(env, cxx_eh::EH_EXCEPTION_NUMBER, &label);
    }
    exit_current_guest_thread(cxx_eh::EH_EXCEPTION_NUMBER)
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
pub(super) unsafe extern "win64" fn hle_vcrt_cxx_throw_exception(
    _exc_object: *mut c_void,
    _throw_info: *const c_void,
) -> ! {
    core::arch::naked_asm!(
        "pushfq",
        "sub rsp, 0x1D0",
        "mov [rsp + 0x20], rax",
        "mov [rsp + 0x28], rcx",
        "mov [rsp + 0x30], rdx",
        "mov [rsp + 0x38], rbx",
        "lea rax, [rsp + 0x1E0]",
        "mov [rsp + 0x40], rax",
        "mov [rsp + 0x48], rbp",
        "mov [rsp + 0x50], rsi",
        "mov [rsp + 0x58], rdi",
        "mov [rsp + 0x60], r8",
        "mov [rsp + 0x68], r9",
        "mov [rsp + 0x70], r10",
        "mov [rsp + 0x78], r11",
        "mov [rsp + 0x80], r12",
        "mov [rsp + 0x88], r13",
        "mov [rsp + 0x90], r14",
        "mov [rsp + 0x98], r15",
        "mov rax, [rsp + 0x1D8]",
        "mov [rsp + 0xA0], rax",
        "mov eax, dword ptr [rsp + 0x1D0]",
        "mov dword ptr [rsp + 0xA8], eax",
        "stmxcsr dword ptr [rsp + 0xAC]",
        "mov eax, cs",
        "mov word ptr [rsp + 0xB0], ax",
        "mov eax, ds",
        "mov word ptr [rsp + 0xB2], ax",
        "mov eax, es",
        "mov word ptr [rsp + 0xB4], ax",
        "mov eax, fs",
        "mov word ptr [rsp + 0xB6], ax",
        "mov eax, gs",
        "mov word ptr [rsp + 0xB8], ax",
        "mov eax, ss",
        "mov word ptr [rsp + 0xBA], ax",
        "mov dword ptr [rsp + 0xBC], 0",
        "movdqu [rsp + 0xC0], xmm0",
        "movdqu [rsp + 0xD0], xmm1",
        "movdqu [rsp + 0xE0], xmm2",
        "movdqu [rsp + 0xF0], xmm3",
        "movdqu [rsp + 0x100], xmm4",
        "movdqu [rsp + 0x110], xmm5",
        "movdqu [rsp + 0x120], xmm6",
        "movdqu [rsp + 0x130], xmm7",
        "movdqu [rsp + 0x140], xmm8",
        "movdqu [rsp + 0x150], xmm9",
        "movdqu [rsp + 0x160], xmm10",
        "movdqu [rsp + 0x170], xmm11",
        "movdqu [rsp + 0x180], xmm12",
        "movdqu [rsp + 0x190], xmm13",
        "movdqu [rsp + 0x1A0], xmm14",
        "movdqu [rsp + 0x1B0], xmm15",
        "lea r8, [rsp + 0x20]",
        "cld",
        "call {inner}",
        "ud2",
        inner = sym hle_vcrt_cxx_throw_exception_inner,
    );
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) unsafe extern "win64" fn hle_vcrt_cxx_throw_exception(
    exc_object: *mut c_void,
    throw_info: *const c_void,
) -> ! {
    hle_vcrt_cxx_throw_exception_inner(exc_object, throw_info, ptr::null())
}
