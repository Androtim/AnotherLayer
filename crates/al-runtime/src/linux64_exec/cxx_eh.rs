//! MSVC x64 C++ Exception Handling (`_CxxThrowException` + `__CxxFrameHandler3`) parser,
//! type matcher, unwind planner, and thread-local runtime state.
//!
//! Written from public Microsoft x64 ABI and MSVC C++ exception handling specifications
//! (`ehdata.h` / `FuncInfo` / `TryBlockMapEntry` / `HandlerType` / `UnwindMapEntry` /
//! `ThrowInfo` / `CatchableTypeArray` / `TypeDescriptor`). All guest memory reads and writes
//! go through bounds-checked [`GuestMemReader`] / [`GuestMemAccess`] interfaces.

use crate::seh_dispatch::{GuestMemAccess, WIN64_CONTEXT_SIZE};
use crate::seh_unwind::GuestMemReader;
use std::cell::RefCell;
use std::pin::Pin;

/// MSVC C++ exception code (`'msc'` with high bits `0xE0`).
pub(super) const EH_EXCEPTION_NUMBER: u32 = 0xE06D_7363;

/// MSVC x64 `EXCEPTION_RECORD::ExceptionInformation[0]` magic number.
pub(super) const EH_MAGIC_NUMBER1: u32 = 0x1993_0520;
/// MSVC `FuncInfo` magic with `pESTypeList`.
pub(super) const EH_MAGIC_NUMBER2: u32 = 0x1993_0521;
/// MSVC `FuncInfo` magic with `EHFlags`.
pub(super) const EH_MAGIC_NUMBER3: u32 = 0x1993_0522;
/// Mask for the low 29 bits of `FuncInfo::magicNumber` (top 3 bits are `bbtFlags`).
const EH_MAGIC_MASK: u32 = 0x1FFF_FFFF;

/// Empty / initial EH state (no active destructors or try blocks).
pub(super) const EH_EMPTY_STATE: i32 = -1;
/// Sentinel stored in `establisher_frame + disp_unwind_help` before unwinding starts.
pub(super) const UNWIND_HELP_INIT: i32 = -2;

/// Win64 `STATUS_UNWIND_CONSOLIDATE` used by `__CxxFrameHandler3` with `RtlUnwindEx`.
pub(super) const STATUS_UNWIND_CONSOLIDATE: u32 = 0x8000_0029;

/// `HandlerType::adjectives` flags.
pub(super) const HT_IS_CONST: u32 = 0x01;
pub(super) const HT_IS_VOLATILE: u32 = 0x02;
pub(super) const HT_IS_UNALIGNED: u32 = 0x04;
pub(super) const HT_IS_REFERENCE: u32 = 0x08;
pub(super) const HT_IS_STD_DOT_DOT: u32 = 0x40;

/// `ThrowInfo::attributes` flags.
pub(super) const TI_IS_CONST: u32 = 0x01;
pub(super) const TI_IS_VOLATILE: u32 = 0x02;
pub(super) const TI_IS_UNALIGNED: u32 = 0x04;

/// `CatchableType::properties` flags.
pub(super) const CT_IS_SIMPLE_TYPE: u32 = 0x01;
pub(super) const CT_BY_REFERENCE_ONLY: u32 = 0x02;
pub(super) const CT_HAS_VIRTUAL_BASE: u32 = 0x04;

/// Hard bounds to reject corrupted or hostile EH metadata without OOM or infinite loops.
pub(super) const MAX_FUNC_STATES: i32 = 16_384;
pub(super) const MAX_TRY_BLOCKS: u32 = 4_096;
pub(super) const MAX_CATCHES_PER_TRY: i32 = 1_024;
pub(super) const MAX_IP_MAP_ENTRIES: u32 = 65_536;
pub(super) const MAX_CATCHABLE_TYPES: i32 = 1_024;
pub(super) const MAX_TYPE_NAME_LEN: usize = 4_096;
pub(super) const MAX_CATCH_OBJ_COPY_BYTES: usize = 16 * 1024 * 1024;

/// Parsed MSVC x64 `FuncInfo` (40 bytes for magic `0x1993_0522`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FuncInfo {
    pub(super) magic_number: u32,
    pub(super) max_state: i32,
    pub(super) disp_unwind_map: u32,
    pub(super) n_try_blocks: u32,
    pub(super) disp_try_block_map: u32,
    pub(super) n_ip_map_entries: u32,
    pub(super) disp_ip_to_state_map: u32,
    pub(super) disp_unwind_help: i32,
    pub(super) disp_es_type_list: u32,
    pub(super) eh_flags: i32,
}

/// Parsed MSVC x64 `UnwindMapEntry` (8 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct UnwindMapEntry {
    pub(super) to_state: i32,
    pub(super) action: u32,
}

/// Parsed MSVC x64 `TryBlockMapEntry` (20 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TryBlockMapEntry {
    pub(super) try_low: i32,
    pub(super) try_high: i32,
    pub(super) catch_high: i32,
    pub(super) n_catches: i32,
    pub(super) disp_handler_array: u32,
}

/// Parsed MSVC x64 `HandlerType` (20 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct HandlerType {
    pub(super) adjectives: u32,
    pub(super) disp_type: u32,
    pub(super) disp_catch_obj: i32,
    pub(super) disp_of_handler: u32,
    pub(super) disp_frame: u32,
}

/// Parsed MSVC x64 `IPtoStateMapEntry` (8 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct IpToStateMapEntry {
    pub(super) pc_rva: u32,
    pub(super) state: i32,
}

/// Parsed MSVC x64 `ThrowInfo` (16 bytes used on x64).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ThrowInfo {
    pub(super) attributes: u32,
    pub(super) pmfn_unwind: u32,
    pub(super) p_forward_compat: u32,
    pub(super) p_catchable_type_array: u32,
}

/// Parsed MSVC `PMD` (pointer-to-member displacement, 12 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Pmd {
    pub(super) mdisp: i32,
    pub(super) pdisp: i32,
    pub(super) vdisp: i32,
}

/// Parsed MSVC x64 `CatchableType` (28 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CatchableType {
    pub(super) properties: u32,
    pub(super) p_type: u32,
    pub(super) this_displacement: Pmd,
    pub(super) size_or_offset: i32,
    pub(super) copy_function: u32,
}

/// Winning catch handler match returned by [`find_matching_handler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MatchedCatch {
    pub(super) try_block: TryBlockMapEntry,
    pub(super) handler: HandlerType,
    /// `None` for catch-all (`catch (...)`), `Some` for typed catch.
    pub(super) catchable: Option<CatchableType>,
}

/// Planned unwind step returned by [`plan_unwind_actions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PlannedUnwindStep {
    pub(super) from_state: i32,
    pub(super) to_state: i32,
    pub(super) action_rva: u32,
}

#[inline]
fn read_u32_mem<M: GuestMemReader + ?Sized>(mem: &M, addr: u64) -> Option<u32> {
    let mut buf = [0u8; 4];
    if mem.read_bytes(addr, &mut buf) {
        Some(u32::from_le_bytes(buf))
    } else {
        None
    }
}

#[inline]
fn read_i32_mem<M: GuestMemReader + ?Sized>(mem: &M, addr: u64) -> Option<i32> {
    read_u32_mem(mem, addr).map(|v| v as i32)
}

#[inline]
fn read_u64_mem<M: GuestMemReader + ?Sized>(mem: &M, addr: u64) -> Option<u64> {
    let mut buf = [0u8; 8];
    if mem.read_bytes(addr, &mut buf) {
        Some(u64::from_le_bytes(buf))
    } else {
        None
    }
}

#[inline]
fn le_u32(slice: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
}

#[inline]
fn le_i32(slice: &[u8], off: usize) -> i32 {
    le_u32(slice, off) as i32
}

/// Parses an MSVC x64 `FuncInfo` whose 32-bit RVA is stored at `handler_data_addr`.
pub(super) fn parse_func_info<M: GuestMemReader + ?Sized>(
    mem: &M,
    image_base: u64,
    handler_data_addr: u64,
) -> Option<FuncInfo> {
    if image_base == 0 || handler_data_addr == 0 {
        return None;
    }
    let fi_rva = read_u32_mem(mem, handler_data_addr)?;
    if fi_rva == 0 {
        return None;
    }
    let fi_addr = image_base.checked_add(u64::from(fi_rva))?;
    let mut hdr = [0u8; 32];
    if !mem.read_bytes(fi_addr, &mut hdr) {
        return None;
    }
    let magic_raw = le_u32(&hdr, 0);
    let magic = magic_raw & EH_MAGIC_MASK;
    if !(EH_MAGIC_NUMBER1..=EH_MAGIC_NUMBER3).contains(&magic) {
        return None;
    }
    let max_state = le_i32(&hdr, 4);
    let disp_unwind_map = le_u32(&hdr, 8);
    let n_try_blocks = le_u32(&hdr, 12);
    let disp_try_block_map = le_u32(&hdr, 16);
    let n_ip_map_entries = le_u32(&hdr, 20);
    let disp_ip_to_state_map = le_u32(&hdr, 24);
    let disp_unwind_help = le_i32(&hdr, 28);

    if !(0..=MAX_FUNC_STATES).contains(&max_state)
        || n_try_blocks > MAX_TRY_BLOCKS
        || n_ip_map_entries > MAX_IP_MAP_ENTRIES
    {
        return None;
    }

    let disp_es_type_list = if magic >= EH_MAGIC_NUMBER2 {
        read_u32_mem(mem, fi_addr.checked_add(32)?).unwrap_or(0)
    } else {
        0
    };
    let eh_flags = if magic >= EH_MAGIC_NUMBER3 {
        read_i32_mem(mem, fi_addr.checked_add(36)?).unwrap_or(0)
    } else {
        0
    };

    Some(FuncInfo {
        magic_number: magic,
        max_state,
        disp_unwind_map,
        n_try_blocks,
        disp_try_block_map,
        n_ip_map_entries,
        disp_ip_to_state_map,
        disp_unwind_help,
        disp_es_type_list,
        eh_flags,
    })
}

/// Computes the active EH state for `control_pc` from `FuncInfo::disp_ip_to_state_map`.
pub(super) fn state_from_control_pc<M: GuestMemReader + ?Sized>(
    mem: &M,
    image_base: u64,
    fi: &FuncInfo,
    control_pc: u64,
) -> Option<i32> {
    if fi.n_ip_map_entries == 0 || fi.disp_ip_to_state_map == 0 {
        return Some(EH_EMPTY_STATE);
    }
    let pc_rva = u32::try_from(control_pc.checked_sub(image_base)?).ok()?;
    let map_base = image_base.checked_add(u64::from(fi.disp_ip_to_state_map))?;

    let mut cur_state = EH_EMPTY_STATE;
    let mut buf = [0u8; 8];
    for i in 0..fi.n_ip_map_entries {
        let entry_addr = map_base.checked_add(u64::from(i).checked_mul(8)?)?;
        if !mem.read_bytes(entry_addr, &mut buf) {
            return None;
        }
        let entry = IpToStateMapEntry {
            pc_rva: le_u32(&buf, 0),
            state: le_i32(&buf, 4),
        };
        if pc_rva < entry.pc_rva {
            break;
        }
        cur_state = entry.state;
    }

    if cur_state < EH_EMPTY_STATE || cur_state >= fi.max_state {
        return None;
    }
    Some(cur_state)
}

/// Reads `UnwindMapEntry[state]` from `FuncInfo`.
pub(super) fn read_unwind_map_entry<M: GuestMemReader + ?Sized>(
    mem: &M,
    image_base: u64,
    fi: &FuncInfo,
    state: i32,
) -> Option<UnwindMapEntry> {
    if state < 0 || state >= fi.max_state || fi.disp_unwind_map == 0 {
        return None;
    }
    let base = image_base.checked_add(u64::from(fi.disp_unwind_map))?;
    let addr = base.checked_add((state as u64).checked_mul(8)?)?;
    let mut buf = [0u8; 8];
    if !mem.read_bytes(addr, &mut buf) {
        return None;
    }
    Some(UnwindMapEntry {
        to_state: le_i32(&buf, 0),
        action: le_u32(&buf, 4),
    })
}

/// Plans the ordered sequence of unwind steps from `start_state` down to `target_state`.
///
/// Stops if `target_state` is reached, `EH_EMPTY_STATE` is reached, or malformed metadata
/// contains a cycle / out-of-range transition.
pub(super) fn plan_unwind_actions<M: GuestMemReader + ?Sized>(
    mem: &M,
    image_base: u64,
    fi: &FuncInfo,
    start_state: i32,
    target_state: i32,
) -> Vec<PlannedUnwindStep> {
    let mut steps = Vec::new();
    let mut cur = start_state;
    let max_iters = usize::try_from(fi.max_state.max(0)).unwrap_or(0);
    while cur > target_state && cur >= 0 && steps.len() < max_iters {
        let Some(entry) = read_unwind_map_entry(mem, image_base, fi, cur) else {
            break;
        };
        if entry.to_state >= cur || entry.to_state < EH_EMPTY_STATE {
            break;
        }
        steps.push(PlannedUnwindStep {
            from_state: cur,
            to_state: entry.to_state,
            action_rva: entry.action,
        });
        cur = entry.to_state;
    }
    steps
}

/// Reads `TryBlockMapEntry[index]` from `FuncInfo`.
pub(super) fn read_try_block<M: GuestMemReader + ?Sized>(
    mem: &M,
    image_base: u64,
    fi: &FuncInfo,
    index: u32,
) -> Option<TryBlockMapEntry> {
    if index >= fi.n_try_blocks || fi.disp_try_block_map == 0 {
        return None;
    }
    let base = image_base.checked_add(u64::from(fi.disp_try_block_map))?;
    let addr = base.checked_add(u64::from(index).checked_mul(20)?)?;
    let mut buf = [0u8; 20];
    if !mem.read_bytes(addr, &mut buf) {
        return None;
    }
    let try_low = le_i32(&buf, 0);
    let try_high = le_i32(&buf, 4);
    let catch_high = le_i32(&buf, 8);
    let n_catches = le_i32(&buf, 12);
    let disp_handler_array = le_u32(&buf, 16);
    if try_low < 0
        || try_high < try_low
        || catch_high < try_high
        || !(0..=MAX_CATCHES_PER_TRY).contains(&n_catches)
    {
        return None;
    }
    Some(TryBlockMapEntry {
        try_low,
        try_high,
        catch_high,
        n_catches,
        disp_handler_array,
    })
}

/// Reads `HandlerType[index]` from a [`TryBlockMapEntry`].
pub(super) fn read_handler_type<M: GuestMemReader + ?Sized>(
    mem: &M,
    image_base: u64,
    tb: &TryBlockMapEntry,
    index: i32,
) -> Option<HandlerType> {
    if index < 0 || index >= tb.n_catches || tb.disp_handler_array == 0 {
        return None;
    }
    let base = image_base.checked_add(u64::from(tb.disp_handler_array))?;
    let addr = base.checked_add((index as u64).checked_mul(20)?)?;
    let mut buf = [0u8; 20];
    if !mem.read_bytes(addr, &mut buf) {
        return None;
    }
    Some(HandlerType {
        adjectives: le_u32(&buf, 0),
        disp_type: le_u32(&buf, 4),
        disp_catch_obj: le_i32(&buf, 8),
        disp_of_handler: le_u32(&buf, 12),
        disp_frame: le_u32(&buf, 16),
    })
}

/// Parses an MSVC x64 `ThrowInfo` structure at `throw_info_addr`.
pub(super) fn parse_throw_info<M: GuestMemReader + ?Sized>(
    mem: &M,
    throw_info_addr: u64,
) -> Option<ThrowInfo> {
    if throw_info_addr == 0 {
        return None;
    }
    let mut buf = [0u8; 16];
    if !mem.read_bytes(throw_info_addr, &mut buf) {
        return None;
    }
    Some(ThrowInfo {
        attributes: le_u32(&buf, 0),
        pmfn_unwind: le_u32(&buf, 4),
        p_forward_compat: le_u32(&buf, 8),
        p_catchable_type_array: le_u32(&buf, 12),
    })
}

/// Reads a `CatchableType` at `throw_image_base + catchable_rva`.
pub(super) fn read_catchable_type<M: GuestMemReader + ?Sized>(
    mem: &M,
    throw_image_base: u64,
    catchable_rva: u32,
) -> Option<CatchableType> {
    if throw_image_base == 0 || catchable_rva == 0 {
        return None;
    }
    let addr = throw_image_base.checked_add(u64::from(catchable_rva))?;
    let mut buf = [0u8; 28];
    if !mem.read_bytes(addr, &mut buf) {
        return None;
    }
    Some(CatchableType {
        properties: le_u32(&buf, 0),
        p_type: le_u32(&buf, 4),
        this_displacement: Pmd {
            mdisp: le_i32(&buf, 8),
            pdisp: le_i32(&buf, 12),
            vdisp: le_i32(&buf, 16),
        },
        size_or_offset: le_i32(&buf, 20),
        copy_function: le_u32(&buf, 24),
    })
}

/// Reads the decorated RTTI name from `TypeDescriptor::name` (`+0x10` on x64).
pub(super) fn read_type_descriptor_name<M: GuestMemReader + ?Sized>(
    mem: &M,
    image_base: u64,
    type_desc_rva: u32,
) -> Option<Vec<u8>> {
    if image_base == 0 || type_desc_rva == 0 {
        return None;
    }
    let name_addr = image_base
        .checked_add(u64::from(type_desc_rva))?
        .checked_add(16)?;
    let mut out = Vec::new();
    let mut byte = [0u8; 1];
    for i in 0..MAX_TYPE_NAME_LEN {
        let addr = name_addr.checked_add(i as u64)?;
        if !mem.read_bytes(addr, &mut byte) {
            return None;
        }
        if byte[0] == 0 {
            return Some(out);
        }
        out.push(byte[0]);
    }
    // Unterminated type name exceeds sanity bound.
    None
}

/// Returns `true` if `handler` represents `catch (...)`.
#[inline]
pub(super) fn is_catch_all(handler: &HandlerType) -> bool {
    handler.disp_type == 0 || (handler.adjectives & HT_IS_STD_DOT_DOT) != 0
}

/// Evaluates MSVC `TypeMatch(HandlerType, CatchableType, ThrowInfo)`.
pub(super) fn type_matches<M: GuestMemReader + ?Sized>(
    mem: &M,
    handler_image_base: u64,
    handler: &HandlerType,
    throw_image_base: u64,
    throw_info: &ThrowInfo,
    catchable: &CatchableType,
) -> bool {
    if is_catch_all(handler) {
        return true;
    }
    let Some(handler_name) = read_type_descriptor_name(mem, handler_image_base, handler.disp_type)
    else {
        return false;
    };
    if handler_name.is_empty() {
        return true;
    }
    let Some(catchable_name) = read_type_descriptor_name(mem, throw_image_base, catchable.p_type)
    else {
        return false;
    };
    if handler_name != catchable_name {
        return false;
    }
    if (catchable.properties & CT_BY_REFERENCE_ONLY) != 0
        && (handler.adjectives & HT_IS_REFERENCE) == 0
    {
        return false;
    }
    if (throw_info.attributes & TI_IS_CONST) != 0 && (handler.adjectives & HT_IS_CONST) == 0 {
        return false;
    }
    if (throw_info.attributes & TI_IS_VOLATILE) != 0 && (handler.adjectives & HT_IS_VOLATILE) == 0 {
        return false;
    }
    if (throw_info.attributes & TI_IS_UNALIGNED) != 0 && (handler.adjectives & HT_IS_UNALIGNED) == 0
    {
        return false;
    }
    true
}

/// Searches `FuncInfo::TryBlockMap` for the innermost matching catch handler at `cur_state`.
pub(super) fn find_matching_handler<M: GuestMemReader + ?Sized>(
    mem: &M,
    handler_image_base: u64,
    fi: &FuncInfo,
    cur_state: i32,
    throw_image_base: u64,
    throw_info: &ThrowInfo,
) -> Option<MatchedCatch> {
    if cur_state < 0 || fi.n_try_blocks == 0 {
        return None;
    }
    let catchable_types = read_catchable_type_list(mem, throw_image_base, throw_info);

    for tb_idx in 0..fi.n_try_blocks {
        let Some(tb) = read_try_block(mem, handler_image_base, fi, tb_idx) else {
            continue;
        };
        if cur_state < tb.try_low || cur_state > tb.try_high {
            continue;
        }
        for h_idx in 0..tb.n_catches {
            let Some(handler) = read_handler_type(mem, handler_image_base, &tb, h_idx) else {
                continue;
            };
            if is_catch_all(&handler) {
                return Some(MatchedCatch {
                    try_block: tb,
                    handler,
                    catchable: None,
                });
            }
            for catchable in &catchable_types {
                if type_matches(
                    mem,
                    handler_image_base,
                    &handler,
                    throw_image_base,
                    throw_info,
                    catchable,
                ) {
                    return Some(MatchedCatch {
                        try_block: tb,
                        handler,
                        catchable: Some(*catchable),
                    });
                }
            }
        }
    }
    None
}

/// Reads all `CatchableType` entries from `ThrowInfo::p_catchable_type_array`.
pub(super) fn read_catchable_type_list<M: GuestMemReader + ?Sized>(
    mem: &M,
    throw_image_base: u64,
    throw_info: &ThrowInfo,
) -> Vec<CatchableType> {
    let mut out = Vec::new();
    if throw_image_base == 0 || throw_info.p_catchable_type_array == 0 {
        return out;
    }
    let Some(arr_addr) = throw_image_base.checked_add(u64::from(throw_info.p_catchable_type_array))
    else {
        return out;
    };
    let Some(count) = read_i32_mem(mem, arr_addr) else {
        return out;
    };
    if !(0..=MAX_CATCHABLE_TYPES).contains(&count) {
        return out;
    }
    for i in 0..count {
        let Some(slot_addr) = arr_addr
            .checked_add(4)
            .and_then(|base| base.checked_add((i as u64).checked_mul(4)?))
        else {
            break;
        };
        let Some(ct_rva) = read_u32_mem(mem, slot_addr) else {
            break;
        };
        if let Some(ct) = read_catchable_type(mem, throw_image_base, ct_rva) {
            out.push(ct);
        }
    }
    out
}

/// Extracts the primary (most-derived) C++ exception type name for diagnostics.
pub(super) fn primary_thrown_type_name<M: GuestMemReader + ?Sized>(
    mem: &M,
    throw_image_base: u64,
    throw_info: &ThrowInfo,
) -> Option<String> {
    let list = read_catchable_type_list(mem, throw_image_base, throw_info);
    let first = list.first()?;
    let bytes = read_type_descriptor_name(mem, throw_image_base, first.p_type)?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// Adjusts an exception object pointer according to MSVC `PMD` (`mdisp`, `pdisp`, `vdisp`).
pub(super) fn adjust_pointer<M: GuestMemReader + ?Sized>(
    mem: &M,
    obj_addr: u64,
    pmd: Pmd,
) -> Option<u64> {
    if obj_addr == 0 {
        return Some(0);
    }
    let mut ptr = obj_addr;
    if pmd.pdisp >= 0 {
        let vbptr_addr = ptr.wrapping_add(i64::from(pmd.pdisp) as u64);
        let vbtable = read_u64_mem(mem, vbptr_addr)?;
        let vboff = read_i32_mem(mem, vbtable.wrapping_add(i64::from(pmd.vdisp) as u64))?;
        ptr = vbptr_addr.wrapping_add(i64::from(vboff) as u64);
    }
    ptr = ptr.wrapping_add(i64::from(pmd.mdisp) as u64);
    Some(ptr)
}

/// Resolves the parent function's establisher frame when `control_pc` / `cur_state` is inside
/// a catch funclet (`HandlerType::disp_frame != 0`).
pub(super) fn resolve_parent_establisher_frame<M: GuestMemReader + ?Sized>(
    mem: &M,
    image_base: u64,
    fi: &FuncInfo,
    cur_state: i32,
    establisher_frame: u64,
) -> u64 {
    if cur_state < 0 || fi.n_try_blocks == 0 {
        return establisher_frame;
    }
    for tb_idx in 0..fi.n_try_blocks {
        let Some(tb) = read_try_block(mem, image_base, fi, tb_idx) else {
            continue;
        };
        if cur_state > tb.try_high && cur_state <= tb.catch_high {
            for h_idx in 0..tb.n_catches {
                if let Some(h) = read_handler_type(mem, image_base, &tb, h_idx) {
                    if h.disp_frame != 0 {
                        let parent_slot = establisher_frame.wrapping_add(u64::from(h.disp_frame));
                        if let Some(parent_frame) = read_u64_mem(mem, parent_slot) {
                            if parent_frame != 0 {
                                return parent_frame;
                            }
                        }
                    }
                }
            }
        }
    }
    establisher_frame
}

/// Populates the catch variable slot at `establisher_frame + handler.disp_catch_obj`.
///
/// For non-trivial catch-by-value types with `copy_function != 0`, invokes
/// `invoke_copy_ctor(copy_ctor_va, dst_addr, src_addr, has_vbase)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_catch_object<M, F>(
    mem: &M,
    establisher_frame: u64,
    handler: &HandlerType,
    catchable: Option<&CatchableType>,
    exc_object: u64,
    throw_image_base: u64,
    mut invoke_copy_ctor: F,
) -> bool
where
    M: GuestMemAccess + ?Sized,
    F: FnMut(u64, u64, u64, bool) -> bool,
{
    if handler.disp_catch_obj == 0 {
        return true;
    }
    let Some(ct) = catchable else {
        return true;
    };
    let catch_var_addr = establisher_frame.wrapping_add(i64::from(handler.disp_catch_obj) as u64);

    if (handler.adjectives & HT_IS_REFERENCE) != 0 {
        let Some(adjusted) = adjust_pointer(mem, exc_object, ct.this_displacement) else {
            return false;
        };
        return mem.write_u64(catch_var_addr, adjusted);
    }

    if (ct.properties & CT_IS_SIMPLE_TYPE) != 0 {
        let Ok(size) = usize::try_from(ct.size_or_offset) else {
            return false;
        };
        if size == 0 || size > MAX_CATCH_OBJ_COPY_BYTES {
            return false;
        }
        if size == 8 && (ct.this_displacement.mdisp != 0 || ct.this_displacement.pdisp >= 0) {
            let Some(raw_ptr) = read_u64_mem(mem, exc_object) else {
                return false;
            };
            let adjusted = if raw_ptr == 0 {
                0
            } else {
                adjust_pointer(mem, raw_ptr, ct.this_displacement).unwrap_or(raw_ptr)
            };
            return mem.write_u64(catch_var_addr, adjusted);
        }
        let mut buf = vec![0u8; size];
        if !mem.read_bytes(exc_object, &mut buf) {
            return false;
        }
        return mem.write_bytes(catch_var_addr, &buf);
    }

    let Some(adjusted) = adjust_pointer(mem, exc_object, ct.this_displacement) else {
        return false;
    };

    if ct.copy_function == 0 {
        let Ok(size) = usize::try_from(ct.size_or_offset) else {
            return false;
        };
        if size == 0 || size > MAX_CATCH_OBJ_COPY_BYTES {
            return false;
        }
        let mut buf = vec![0u8; size];
        if !mem.read_bytes(adjusted, &mut buf) {
            return false;
        }
        return mem.write_bytes(catch_var_addr, &buf);
    }

    let Some(copy_ctor_va) = throw_image_base.checked_add(u64::from(ct.copy_function)) else {
        return false;
    };
    let has_vbase = (ct.properties & CT_HAS_VIRTUAL_BASE) != 0;
    invoke_copy_ctor(copy_ctor_va, catch_var_addr, adjusted, has_vbase)
}

/// Active catch frame pushed on the current thread while a C++ catch funclet executes.
#[derive(Debug, Clone)]
pub(super) struct ActiveCatchFrame {
    pub(super) exc_object: u64,
    pub(super) throw_info_addr: u64,
    pub(super) throw_image_base: u64,
    pub(super) was_rethrown: bool,
    pub(super) prev_current_exc: usize,
    pub(super) prev_current_ctx: usize,
    pub(super) parent_establisher_frame: u64,
    pub(super) parent_context: [u8; WIN64_CONTEXT_SIZE],
    pub(super) parent_caller_context: [u8; WIN64_CONTEXT_SIZE],
}

/// Pending consolidation handoff between `__CxxFrameHandler3` Pass 1, `EXCEPTION_TARGET_UNWIND`,
/// and `cxx_consolidate_catch_callback`.
#[derive(Debug, Clone)]
pub(super) struct PendingCxxConsolidation {
    pub(super) target_frame: u64,
    pub(super) target_unwind_state: i32,
    pub(super) parent_control_pc: u64,
    pub(super) handler_image_base: u64,
    pub(super) handler: HandlerType,
    pub(super) catchable: Option<CatchableType>,
    pub(super) exc_object: u64,
    pub(super) throw_info_addr: u64,
    pub(super) throw_info: ThrowInfo,
    pub(super) throw_image_base: u64,
    pub(super) unwind_ctx_ptr: u64,
}

#[derive(Debug, Default)]
pub(super) struct CxxEhThreadState {
    pub(super) active_catches: Vec<ActiveCatchFrame>,
    pub(super) uncaught_exceptions: i32,
    pub(super) pending_consolidations: Vec<PendingCxxConsolidation>,
}

thread_local! {
    pub(super) static TLS_CXX_EH: RefCell<CxxEhThreadState> =
        RefCell::new(CxxEhThreadState::default());
}

/// Returns the current thread's `std::uncaught_exceptions()` count.
pub(super) fn current_uncaught_exceptions() -> i32 {
    TLS_CXX_EH.with(|st| st.borrow().uncaught_exceptions.max(0))
}

/// Pinned synthetic MSVC x64 `ThrowInfo` + `CatchableTypeArray` + `TypeDescriptor`s for
/// `std::ios_base::failure` (inheriting `std::runtime_error` and `std::exception`), used when
/// an `MSVCP140` `std::basic_istream` operation sets an error bit enabled in `ios_base::_Except`.
pub(super) struct SyntheticIosFailureMetadata {
    _storage: Pin<Box<[u8; 512]>>,
    pub(super) image_base: u64,
    pub(super) throw_info_addr: u64,
    pub(super) exc_object_addr: u64,
}

// SAFETY: `SyntheticIosFailureMetadata` holds immutable read-only RTTI/EH metadata and a
// read-only prototype `std::ios_base::failure` object stored in a pinned heap buffer.
unsafe impl Sync for SyntheticIosFailureMetadata {}
unsafe impl Send for SyntheticIosFailureMetadata {}

pub(super) fn synthetic_ios_failure_metadata() -> &'static SyntheticIosFailureMetadata {
    use std::sync::OnceLock;
    static META: OnceLock<SyntheticIosFailureMetadata> = OnceLock::new();
    META.get_or_init(|| {
        let mut storage = Box::pin([0u8; 512]);
        let base = storage.as_ptr() as usize as u64;
        let put_u32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let put_i32 = |buf: &mut [u8], off: usize, v: i32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let put_u64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        let put_td = |buf: &mut [u8], off: usize, name: &[u8]| {
            buf[off + 16..off + 16 + name.len()].copy_from_slice(name);
        };

        let buf = storage.as_mut().get_mut();
        // 0x000: ThrowInfo (16 bytes)
        put_u32(buf, 0x000, 0); // attributes
        put_u32(buf, 0x004, 0); // pmfn_unwind (no-op for static prototype)
        put_u32(buf, 0x008, 0); // p_forward_compat
        put_u32(buf, 0x00C, 0x020); // p_catchable_type_array

        // 0x020: CatchableTypeArray (3 types: ios_base::failure, runtime_error, exception)
        put_i32(buf, 0x020, 3);
        put_u32(buf, 0x024, 0x040);
        put_u32(buf, 0x028, 0x060);
        put_u32(buf, 0x02C, 0x080);

        // 0x040: CatchableType[0] -> .?AVfailure@ios_base@std@@ (0x0C0)
        put_u32(buf, 0x040, 0);
        put_u32(buf, 0x044, 0x0C0);
        put_i32(buf, 0x048, 0);
        put_i32(buf, 0x04C, -1);
        put_i32(buf, 0x050, 0);
        put_i32(buf, 0x054, 0x28);
        put_u32(buf, 0x058, 0);

        // 0x060: CatchableType[1] -> .?AVruntime_error@std@@ (0x100)
        put_u32(buf, 0x060, 0);
        put_u32(buf, 0x064, 0x100);
        put_i32(buf, 0x068, 0);
        put_i32(buf, 0x06C, -1);
        put_i32(buf, 0x070, 0);
        put_i32(buf, 0x074, 0x18);
        put_u32(buf, 0x078, 0);

        // 0x080: CatchableType[2] -> .?AVexception@std@@ (0x140)
        put_u32(buf, 0x080, 0);
        put_u32(buf, 0x084, 0x140);
        put_i32(buf, 0x088, 0);
        put_i32(buf, 0x08C, -1);
        put_i32(buf, 0x090, 0);
        put_i32(buf, 0x094, 0x18);
        put_u32(buf, 0x098, 0);

        // TypeDescriptors
        put_td(buf, 0x0C0, b".?AVfailure@ios_base@std@@\0");
        put_td(buf, 0x100, b".?AVruntime_error@std@@\0");
        put_td(buf, 0x140, b".?AVexception@std@@\0");

        // 0x180: Prototype std::ios_base::failure object (40 bytes) + message string at 0x1C0
        let msg = b"iostream stream error\0";
        buf[0x1C0..0x1C0 + msg.len()].copy_from_slice(msg);
        put_u64(buf, 0x180, 0); // vptr (unused by empty catch / what fallback)
        put_u64(buf, 0x188, base + 0x1C0); // __std_exception_data::_What
        put_u64(buf, 0x190, 0); // __std_exception_data::_DoFree = false

        SyntheticIosFailureMetadata {
            _storage: storage,
            image_base: base,
            throw_info_addr: base,
            exc_object_addr: base + 0x180,
        }
    })
}
