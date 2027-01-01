//! From-scratch `.pdata` (`RUNTIME_FUNCTION`) walker, x86-64 instruction decoder,
//! eager AMD-ISA scanner/rewriter (`clzero`, `extrq`, `insertq`, `monitorx`, `mwaitx`),
//! and bit-exact pure-Rust software reference emulators.
// Spec: https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64#struct-runtime_function
// Spec: https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/programmer-references/24594.pdf
// Spec: https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/programmer-references/26568.pdf

use crate::{read_u32, rva_raw_remaining, Pe64Image};
use al_core::{AlError, AmdIsaInstruction, FlightRecorder};
use std::time::Instant;

/// Byte size of one `.pdata` `RUNTIME_FUNCTION` entry.
pub const RUNTIME_FUNCTION_SIZE: usize = 12;
/// Generous OOM sanity guard for `.pdata` (`4_000_000` entries ~= 48 MiB).
const MAX_RUNTIME_FUNCTIONS_GUARD: usize = 4_000_000;

/// Parsed `.pdata` `RUNTIME_FUNCTION` entry.
// Spec: https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64#struct-runtime_function
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeFunction {
    pub begin_rva: u32,
    pub end_rva: u32,
    pub unwind_info_rva: u32,
}

impl RuntimeFunction {
    /// Byte length of the function body covered by this `.pdata` entry.
    #[must_use]
    pub const fn byte_len(&self) -> u32 {
        self.end_rva.saturating_sub(self.begin_rva)
    }
}

/// Decoded operands for a detected AMD-specific instruction inside `.pdata`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmdIsaDetail {
    /// `CLZERO` (`0F 01 FC`): zeroes 64-byte cache line aligned at `RAX` (or `EAX` if `addr32`).
    Clzero { addr32_override: bool },
    /// `EXTRQ xmm1, imm8_len, imm8_idx` (`66 [REX] 0F 78 /0 ib ib`).
    ExtrqImm {
        xmm_dst: u8,
        length_bits: u8,
        bit_index: u8,
    },
    /// `EXTRQ xmm1, xmm2` (`66 [REX] 0F 79 /r`).
    ExtrqReg { xmm_dst: u8, xmm_ctrl: u8 },
    /// `INSERTQ xmm1, xmm2, imm8_len, imm8_idx` (`F2 [REX] 0F 78 /r ib ib`).
    InsertqImm {
        xmm_dst: u8,
        xmm_src: u8,
        length_bits: u8,
        bit_index: u8,
    },
    /// `INSERTQ xmm1, xmm2` (`F2 [REX] 0F 79 /r`).
    InsertqReg { xmm_dst: u8, xmm_src_ctrl: u8 },
    /// `MONITORX` (`0F 01 FA`).
    Monitorx { addr32_override: bool },
    /// `MWAITX` (`0F 01 FB`).
    Mwaitx,
}

impl AmdIsaDetail {
    #[must_use]
    pub const fn family(&self) -> AmdIsaInstruction {
        match self {
            Self::Clzero { .. } => AmdIsaInstruction::Clzero,
            Self::ExtrqImm { .. } | Self::ExtrqReg { .. } => AmdIsaInstruction::Extrq,
            Self::InsertqImm { .. } | Self::InsertqReg { .. } => AmdIsaInstruction::Insertq,
            Self::Monitorx { .. } => AmdIsaInstruction::Monitorx,
            Self::Mwaitx => AmdIsaInstruction::Mwaitx,
        }
    }
}

/// Single AMD-ISA site discovered during `.pdata` disassembly walk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedAmdInsn {
    pub rva: u32,
    pub len: u8,
    pub raw_bytes: Vec<u8>,
    pub detail: AmdIsaDetail,
}

/// Lowering strategy applied or planned for a `DetectedAmdInsn`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RewriteStrategy {
    /// Inline 3-byte `NOP` (`0F 1F 00`, plus `0x90` padding) — used for `MONITORX`.
    InlineNop,
    /// Inline `PAUSE; NOP` (`F3 90 90`, plus `0x90` padding) — used for `MWAITX`.
    InlinePauseNop,
    /// Direct `CALL rel32` (`E8 rel32`, plus `0x90` padding) into a trampoline stub (`len >= 5`).
    DirectCallTrampoline { stub_rva: u32 },
    /// `JMP rel8` (`EB rel8`, plus `0x90` padding) to a nearby relay calling the trampoline stub.
    ShortJumpRelayTrampoline { relay_rva: u32, stub_rva: u32 },
    /// No inline trampoline slack available in target region; descriptor + lowering stub recorded.
    TrampolineDescriptorOnly,
}

impl RewriteStrategy {
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::InlineNop => "inline_nop",
            Self::InlinePauseNop => "inline_pause_nop",
            Self::DirectCallTrampoline { .. } => "direct_call_trampoline",
            Self::ShortJumpRelayTrampoline { .. } => "short_jmp_relay_trampoline",
            Self::TrampolineDescriptorOnly => "trampoline_descriptor_only",
        }
    }
}

/// Planned or applied rewrite entry for one detected AMD-ISA instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewriteSite {
    pub rva: u32,
    pub insn_len: u8,
    pub detail: AmdIsaDetail,
    pub strategy: RewriteStrategy,
    pub patch_bytes: Vec<u8>,
    pub trampoline_stub_bytes: Vec<u8>,
    pub applied: bool,
}

/// Result of scanning `.pdata` functions for AMD-ISA instructions.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PdataIsaScanReport {
    pub runtime_functions: Vec<RuntimeFunction>,
    pub instructions_decoded: u64,
    pub detected_sites: Vec<DetectedAmdInsn>,
    pub decode_fallback_bytes: u64,
    pub scan_wall_us: u64,
}

/// Complete rewrite plan & execution summary for `.pdata` AMD-ISA lowering.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IsaRewritePlan {
    pub sites: Vec<RewriteSite>,
    pub rewritten_inline_or_trampoline: u64,
    pub descriptor_only_sites: u64,
    pub rewrite_wall_us: u64,
}

/// Parses `DataDirectory[3]` (`.pdata`) `RUNTIME_FUNCTION` records from raw PE32+ bytes.
pub fn parse_runtime_functions(
    bytes: &[u8],
    pe: &Pe64Image,
) -> Result<Vec<RuntimeFunction>, AlError> {
    let Some(dir) = pe.exception_directory() else {
        return Ok(Vec::new());
    };

    if (dir.size as usize) % RUNTIME_FUNCTION_SIZE != 0 {
        return Err(AlError::parse(
            "pe64::pdata",
            format!(
                ".pdata exception directory size {} is not a multiple of 12 bytes",
                dir.size
            ),
        ));
    }

    let (base_off, section_remaining) = rva_raw_remaining(&pe.sections, dir.virtual_address)
        .ok_or_else(|| {
            AlError::parse(
                "pe64::pdata",
                format!(".pdata RVA 0x{:08x} unmapped", dir.virtual_address),
            )
        })?;

    let dir_size = dir.size as usize;
    if dir_size > section_remaining {
        return Err(AlError::parse(
            "pe64::pdata",
            format!(
                ".pdata directory size {dir_size} exceeds containing section raw bounds ({section_remaining} bytes)"
            ),
        ));
    }
    let dir_end = base_off
        .checked_add(dir_size)
        .ok_or_else(|| AlError::parse("pe64::pdata", ".pdata directory offset overflow"))?;
    if dir_end > bytes.len() {
        return Err(AlError::parse(
            "pe64::pdata",
            ".pdata directory extends past end of file",
        ));
    }

    let count = dir_size / RUNTIME_FUNCTION_SIZE;
    if count > MAX_RUNTIME_FUNCTIONS_GUARD {
        return Err(AlError::parse(
            "pe64::pdata",
            format!(".pdata entry count {count} exceeds OOM sanity guard ({MAX_RUNTIME_FUNCTIONS_GUARD})"),
        ));
    }

    let mut funcs = Vec::new();
    funcs.try_reserve_exact(count).map_err(|_| {
        AlError::parse(
            "pe64::pdata",
            format!("failed to reserve {count} RUNTIME_FUNCTION entries"),
        )
    })?;
    for idx in 0..count {
        let off = base_off + idx * RUNTIME_FUNCTION_SIZE;
        let begin_rva = read_u32(bytes, off)?;
        let end_rva = read_u32(bytes, off + 4)?;
        let unwind_info_rva = read_u32(bytes, off + 8)?;
        if begin_rva == 0 && end_rva == 0 && unwind_info_rva == 0 {
            continue;
        }
        if end_rva < begin_rva {
            return Err(AlError::parse(
                "pe64::pdata",
                format!(
                    "RUNTIME_FUNCTION[{idx}] has end_rva 0x{end_rva:08x} < begin_rva 0x{begin_rva:08x}"
                ),
            ));
        }
        funcs.push(RuntimeFunction {
            begin_rva,
            end_rva,
            unwind_info_rva,
        });
    }

    Ok(funcs)
}

/// Binary-searches a sorted `.pdata` table for the `RUNTIME_FUNCTION` covering `rva`
/// (`begin_rva <= rva < end_rva`), matching Windows `RtlLookupFunctionEntry` semantics.
///
/// Runs in `O(log N)` when `functions` is sorted by `begin_rva`.
#[must_use]
pub fn lookup_runtime_function(functions: &[RuntimeFunction], rva: u32) -> Option<RuntimeFunction> {
    if functions.is_empty() {
        return None;
    }
    let idx = functions.partition_point(|f| f.begin_rva <= rva);
    if idx == 0 {
        return None;
    }
    let cand = functions[idx - 1];
    if rva >= cand.begin_rva && rva < cand.end_rva {
        Some(cand)
    } else {
        None
    }
}

/// Sorts `.pdata` `RUNTIME_FUNCTION` records by `begin_rva` so binary search via
/// [`lookup_runtime_function`] is valid even on non-canonical section layouts.
pub fn normalize_runtime_functions(functions: &mut [RuntimeFunction]) {
    functions.sort_by_key(|f| (f.begin_rva, f.end_rva));
}

/// Single parsed x86-64 `UNWIND_CODE` operation inside `.xdata` (including any
/// trailing 16-bit/32-bit operand slots consumed by multi-slot opcodes).
// Spec: https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64#struct-unwind_code
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnwindCode {
    pub code_offset: u8,
    pub unwind_op: u8,
    pub op_info: u8,
    pub operand: u32,
}

/// Parsed x86-64 `.xdata` `UNWIND_INFO` header referenced by `RuntimeFunction::unwind_info_rva`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnwindInfoHeader {
    pub version: u8,
    pub flags: u8,
    pub size_of_prolog: u8,
    pub count_of_codes: u8,
    pub frame_register: u8,
    pub frame_offset: u8,
    pub unwind_codes: Vec<UnwindCode>,
    pub exception_handler_rva: Option<u32>,
    pub chained_function: Option<RuntimeFunction>,
}

/// Returns the total number of 2-byte `UNWIND_CODE` slots consumed by `(unwind_op, op_info)`.
// Spec: https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64#unwind-operation-code
const fn unwind_code_slot_count(unwind_op: u8, op_info: u8) -> usize {
    match unwind_op {
        1 => {
            // UWOP_ALLOC_LARGE: op_info == 0 -> 1 extra u16 slot; op_info == 1 -> 2 extra u16 slots (u32).
            if op_info == 0 {
                2
            } else {
                3
            }
        }
        4 | 8 => 2,     // UWOP_SAVE_NONVOL, UWOP_SAVE_XMM128 (1 extra u16 slot)
        5 | 7 | 9 => 3, // UWOP_SAVE_NONVOL_FAR, UWOP_SPARE_CODE, UWOP_SAVE_XMM128_FAR (2 extra u16 slots)
        _ => 1,
    }
}

/// Resolves a `RUNTIME_FUNCTION`'s `UNWIND_INFO` inside a flat mapped PE buffer, following
/// `UnwindData` bit-0 indirection (`UNW_FLAG_CHAININFO` primary entry) with a cycle guard.
// Spec: https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64#struct-runtime_function
pub fn resolve_unwind_info(
    mapped_image: &[u8],
    rf: RuntimeFunction,
) -> Result<UnwindInfoHeader, AlError> {
    resolve_unwind_info_with_offset(mapped_image, rf).map(|(_, hdr)| hdr)
}

fn resolve_unwind_info_with_offset(
    mapped_image: &[u8],
    mut rf: RuntimeFunction,
) -> Result<(usize, UnwindInfoHeader), AlError> {
    const MAX_INDIRECTION_DEPTH: usize = 16;
    if rf.end_rva < rf.begin_rva {
        return Err(AlError::parse(
            "pe64::pdata",
            format!(
                "RUNTIME_FUNCTION has end_rva 0x{:08x} < begin_rva 0x{:08x}",
                rf.end_rva, rf.begin_rva
            ),
        ));
    }
    let mut visited = [0usize; MAX_INDIRECTION_DEPTH];
    for hop in 0..MAX_INDIRECTION_DEPTH {
        if (rf.unwind_info_rva & 1) == 0 {
            let offset = rf.unwind_info_rva as usize;
            let hdr = parse_unwind_info(mapped_image, offset)?;
            return Ok((offset, hdr));
        }
        let target_off = (rf.unwind_info_rva & !1) as usize;
        if visited[..hop].contains(&target_off) {
            return Err(AlError::parse(
                "pe64::pdata",
                format!("cyclic indirect RUNTIME_FUNCTION at 0x{target_off:x}"),
            ));
        }
        visited[hop] = target_off;
        let target_end = target_off
            .checked_add(RUNTIME_FUNCTION_SIZE)
            .ok_or_else(|| {
                AlError::parse("pe64::pdata", "indirect RUNTIME_FUNCTION offset overflow")
            })?;
        if target_end > mapped_image.len() {
            return Err(AlError::parse(
                "pe64::pdata",
                format!("indirect RUNTIME_FUNCTION at 0x{target_off:x} out of bounds"),
            ));
        }
        let begin_rva = read_u32(mapped_image, target_off)?;
        let end_rva = read_u32(mapped_image, target_off + 4)?;
        let unwind_info_rva = read_u32(mapped_image, target_off + 8)?;
        if end_rva < begin_rva {
            return Err(AlError::parse(
                "pe64::pdata",
                format!(
                    "indirect RUNTIME_FUNCTION at 0x{target_off:x} has end_rva 0x{end_rva:08x} < begin_rva 0x{begin_rva:08x}"
                ),
            ));
        }
        rf = RuntimeFunction {
            begin_rva,
            end_rva,
            unwind_info_rva,
        };
    }
    Err(AlError::parse(
        "pe64::pdata",
        "indirect RUNTIME_FUNCTION chain exceeded depth limit",
    ))
}

/// Resolves an entire `UNW_FLAG_CHAININFO` chain inside a full mapped PE64 image buffer,
/// following bit-0 indirections and chained `RUNTIME_FUNCTION` descriptors with strict
/// cycle detection, depth limits, and `ExceptionHandler` RVA bounds checks.
pub fn resolve_unwind_chain(
    mapped_image: &[u8],
    mut rf: RuntimeFunction,
) -> Result<Vec<UnwindInfoHeader>, AlError> {
    const MAX_CHAININFO_DEPTH: usize = 32;
    let mut headers = Vec::new();
    let mut visited_rfs: Vec<(u32, u32, u32)> = Vec::new();
    let mut visited_offsets: Vec<usize> = Vec::new();

    for _ in 0..MAX_CHAININFO_DEPTH {
        let rf_key = (rf.begin_rva, rf.end_rva, rf.unwind_info_rva);
        if visited_rfs.contains(&rf_key) {
            return Err(AlError::parse(
                "pe64::pdata",
                format!(
                    "cyclic UNW_FLAG_CHAININFO RUNTIME_FUNCTION [0x{:08x}..0x{:08x}) unwind=0x{:08x}",
                    rf.begin_rva, rf.end_rva, rf.unwind_info_rva
                ),
            ));
        }
        visited_rfs.push(rf_key);

        let (offset, info) = resolve_unwind_info_with_offset(mapped_image, rf)?;
        if visited_offsets.contains(&offset) {
            return Err(AlError::parse(
                "pe64::pdata",
                format!("cyclic UNW_FLAG_CHAININFO target UNWIND_INFO at 0x{offset:x}"),
            ));
        }
        visited_offsets.push(offset);

        if let Some(handler_rva) = info.exception_handler_rva {
            if handler_rva == 0 || (handler_rva as usize) >= mapped_image.len() {
                return Err(AlError::parse(
                    "pe64::pdata",
                    format!(
                        "UNWIND_INFO ExceptionHandler RVA 0x{handler_rva:08x} out of mapped image bounds (len=0x{:x})",
                        mapped_image.len()
                    ),
                ));
            }
        }

        let next_rf = info.chained_function;
        let is_chained = (info.flags & 0x04) != 0;
        headers.push(info);

        if !is_chained {
            return Ok(headers);
        }
        rf = next_rf.ok_or_else(|| {
            AlError::parse(
                "pe64::pdata",
                "UNW_FLAG_CHAININFO set without chained RUNTIME_FUNCTION",
            )
        })?;
    }

    Err(AlError::parse(
        "pe64::pdata",
        "UNW_FLAG_CHAININFO chain exceeded depth limit",
    ))
}

/// Parses an x86-64 `UNWIND_INFO` record at byte `offset` inside a mapped or raw PE buffer.
pub fn parse_unwind_info(bytes: &[u8], offset: usize) -> Result<UnwindInfoHeader, AlError> {
    let hdr_end = offset
        .checked_add(4)
        .ok_or_else(|| AlError::parse("pe64::pdata", "UNWIND_INFO offset overflow"))?;
    let hdr = bytes.get(offset..hdr_end).ok_or_else(|| {
        AlError::parse(
            "pe64::pdata",
            format!("UNWIND_INFO header at 0x{offset:x} out of bounds"),
        )
    })?;
    let version = hdr[0] & 0x07;
    if version != 1 && version != 2 {
        return Err(AlError::parse(
            "pe64::pdata",
            format!("unsupported UNWIND_INFO version {version} at 0x{offset:x}"),
        ));
    }
    let flags = hdr[0] >> 3;
    if (flags & !0x07) != 0 {
        return Err(AlError::parse(
            "pe64::pdata",
            format!("UNWIND_INFO has reserved flag bits 0x{flags:02x} at 0x{offset:x}"),
        ));
    }
    if (flags & 0x04) != 0 && (flags & 0x03) != 0 {
        return Err(AlError::parse(
            "pe64::pdata",
            format!("UNWIND_INFO combines CHAININFO with EHANDLER/UHANDLER at 0x{offset:x}"),
        ));
    }
    let size_of_prolog = hdr[1];
    let count_of_codes = hdr[2];
    let frame_register = hdr[3] & 0x0F;
    let frame_offset = hdr[3] >> 4;

    let code_count = usize::from(count_of_codes);
    let codes_start = hdr_end;
    let codes_end = codes_start
        .checked_add(code_count * 2)
        .ok_or_else(|| AlError::parse("pe64::pdata", "UNWIND_INFO code array offset overflow"))?;
    let codes_bytes = bytes.get(codes_start..codes_end).ok_or_else(|| {
        AlError::parse(
            "pe64::pdata",
            "UNWIND_INFO code array extends past buffer bounds",
        )
    })?;
    let mut unwind_codes = Vec::with_capacity(code_count);
    let mut idx = 0usize;
    while idx < code_count {
        let off = idx * 2;
        let code_offset = codes_bytes[off];
        let unwind_op = codes_bytes[off + 1] & 0x0F;
        let op_info = codes_bytes[off + 1] >> 4;
        if unwind_op > 10 {
            return Err(AlError::parse(
                "pe64::pdata",
                format!("UNWIND_CODE has invalid opcode {unwind_op} at slot {idx}"),
            ));
        }
        // Spec: UWOP_ALLOC_LARGE (1) only defines OpInfo 0 (2 slots) and 1 (3 slots).
        if unwind_op == 1 && op_info > 1 {
            return Err(AlError::parse(
                "pe64::pdata",
                format!("UNWIND_CODE UWOP_ALLOC_LARGE has invalid op_info {op_info} at slot {idx}"),
            ));
        }
        // Spec: UWOP_SET_FPREG (3) requires a non-zero FrameRegister in UNWIND_INFO.
        if unwind_op == 3 && frame_register == 0 {
            return Err(AlError::parse(
                "pe64::pdata",
                format!("UNWIND_CODE UWOP_SET_FPREG at slot {idx} used with frame_register == 0"),
            ));
        }
        // Spec: UWOP_PUSH_MACHFRAME (10) only defines OpInfo 0 (no error code) and 1 (error code).
        if unwind_op == 10 && op_info > 1 {
            return Err(AlError::parse(
                "pe64::pdata",
                format!(
                    "UNWIND_CODE UWOP_PUSH_MACHFRAME has invalid op_info {op_info} at slot {idx}"
                ),
            ));
        }
        let slots = unwind_code_slot_count(unwind_op, op_info);
        if idx + slots > code_count {
            return Err(AlError::parse(
                "pe64::pdata",
                format!(
                    "UNWIND_CODE op {unwind_op} at slot {idx} needs {slots} slots, only {} remain",
                    code_count - idx
                ),
            ));
        }
        let operand = match slots {
            2 => u32::from(u16::from_le_bytes([
                codes_bytes[off + 2],
                codes_bytes[off + 3],
            ])),
            3 => u32::from_le_bytes([
                codes_bytes[off + 2],
                codes_bytes[off + 3],
                codes_bytes[off + 4],
                codes_bytes[off + 5],
            ]),
            _ => 0,
        };
        unwind_codes.push(UnwindCode {
            code_offset,
            unwind_op,
            op_info,
            operand,
        });
        idx += slots;
    }

    // Spec: ExceptionHandler RVA (4 B) or Chained RUNTIME_FUNCTION (12 B) follows the
    // 4-byte-aligned UNWIND_CODE array depending on UNW_FLAG_EHANDLER/UHANDLER/CHAININFO.
    let aligned_after_codes = codes_start
        .checked_add(code_count.div_ceil(2) * 4)
        .ok_or_else(|| AlError::parse("pe64::pdata", "UNWIND_INFO trailing offset overflow"))?;
    let is_chained = (flags & 0x04) != 0;
    let has_handler = (flags & 0x03) != 0 && !is_chained;
    let exception_handler_rva = if has_handler {
        let handler_rva = read_u32(bytes, aligned_after_codes)?;
        if handler_rva == 0 {
            return Err(AlError::parse(
                "pe64::pdata",
                format!("UNWIND_INFO at 0x{offset:x} has null ExceptionHandler RVA"),
            ));
        }
        Some(handler_rva)
    } else {
        None
    };
    let chained_function = if is_chained {
        let chain_end = aligned_after_codes
            .checked_add(RUNTIME_FUNCTION_SIZE)
            .ok_or_else(|| {
                AlError::parse("pe64::pdata", "UNWIND_INFO chained entry offset overflow")
            })?;
        if chain_end > bytes.len() {
            return Err(AlError::parse(
                "pe64::pdata",
                "UNWIND_INFO chained RUNTIME_FUNCTION extends past buffer bounds",
            ));
        }
        let begin_rva = read_u32(bytes, aligned_after_codes)?;
        let end_rva = read_u32(bytes, aligned_after_codes + 4)?;
        let unwind_info_rva = read_u32(bytes, aligned_after_codes + 8)?;
        if end_rva < begin_rva {
            return Err(AlError::parse(
                "pe64::pdata",
                format!(
                    "UNWIND_INFO chained RUNTIME_FUNCTION has end_rva 0x{end_rva:08x} < begin_rva 0x{begin_rva:08x}"
                ),
            ));
        }
        if (unwind_info_rva & 1) == 0 && (unwind_info_rva as usize) == offset {
            return Err(AlError::parse(
                "pe64::pdata",
                format!("UNWIND_INFO at 0x{offset:x} has self-referential CHAININFO"),
            ));
        }
        Some(RuntimeFunction {
            begin_rva,
            end_rva,
            unwind_info_rva,
        })
    } else {
        None
    };

    Ok(UnwindInfoHeader {
        version,
        flags,
        size_of_prolog,
        count_of_codes,
        frame_register,
        frame_offset,
        unwind_codes,
        exception_handler_rva,
        chained_function,
    })
}

/// Scans all `.pdata` `RUNTIME_FUNCTION` code ranges in raw PE bytes using the
/// from-scratch x86-64 instruction decoder and emits `FlightRecorder` spans.
pub fn scan_pdata_amd_isa(
    bytes: &[u8],
    pe: &Pe64Image,
    recorder: Option<&FlightRecorder>,
) -> Result<PdataIsaScanReport, AlError> {
    let start = Instant::now();
    let runtime_functions = parse_runtime_functions(bytes, pe)?;
    let mut report = PdataIsaScanReport {
        runtime_functions: runtime_functions.clone(),
        ..PdataIsaScanReport::default()
    };

    // Merge overlapping/duplicate `.pdata` code ranges (e.g. chained unwind info) so
    // instructions are never double-scanned or double-patched, and clamp each slice to
    // its containing section's raw file bounds.
    let mut merged_ranges: Vec<(u32, u32)> = runtime_functions
        .iter()
        .filter(|rf| rf.end_rva > rf.begin_rva)
        .map(|rf| (rf.begin_rva, rf.end_rva))
        .collect();
    merged_ranges.sort_unstable();
    let mut deduped: Vec<(u32, u32)> = Vec::with_capacity(merged_ranges.len());
    for (b, e) in merged_ranges {
        if let Some(last) = deduped.last_mut() {
            if b <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        deduped.push((b, e));
    }

    for (begin_rva, end_rva) in deduped {
        let Some(sec) = pe.sections.iter().find(|s| {
            s.pointer_to_raw_data != 0
                && s.size_of_raw_data != 0
                && begin_rva >= s.virtual_address
                && (begin_rva - s.virtual_address) < s.size_of_raw_data
        }) else {
            continue;
        };
        let sec_raw_end_rva = sec.virtual_address.saturating_add(sec.size_of_raw_data);
        let clamped_end_rva = end_rva.min(sec_raw_end_rva);
        let len = clamped_end_rva.saturating_sub(begin_rva) as usize;
        if len == 0 {
            continue;
        }
        let Some(file_off) = sec.rva_to_file_offset(begin_rva) else {
            continue;
        };
        let Some(end_off) = file_off.checked_add(len) else {
            continue;
        };
        let Some(code_slice) = bytes.get(file_off..end_off) else {
            continue;
        };
        scan_x64_code_range(code_slice, begin_rva, &mut report);
    }

    report.scan_wall_us = start.elapsed().as_micros() as u64;
    if let Some(rec) = recorder {
        rec.record_pdata_scan(report.runtime_functions.len() as u64, report.scan_wall_us);
    }
    Ok(report)
}

/// Scans an explicit `[begin_rva, begin_rva + code.len())` x86-64 code buffer directly.
pub fn scan_code_buffer_amd_isa(code: &[u8], base_rva: u32) -> PdataIsaScanReport {
    let start = Instant::now();
    let mut report = PdataIsaScanReport::default();
    scan_x64_code_range(code, base_rva, &mut report);
    report.scan_wall_us = start.elapsed().as_micros() as u64;
    report
}

fn scan_x64_code_range(code: &[u8], base_rva: u32, report: &mut PdataIsaScanReport) {
    let mut offset = 0usize;
    while offset < code.len() {
        let decoded = decode_x64_instruction(&code[offset..]);
        let step_usize = usize::from(decoded.len.max(1)).min(code.len() - offset);
        let step = step_usize as u8;
        report.instructions_decoded += 1;
        if decoded.is_fallback {
            report.decode_fallback_bytes += u64::from(step);
        }
        if let Some(detail) = decoded.amd_isa {
            let rva = base_rva.wrapping_add(offset as u32);
            report.detected_sites.push(DetectedAmdInsn {
                rva,
                len: step,
                raw_bytes: code[offset..offset + step_usize].to_vec(),
                detail,
            });
        }
        offset += step_usize;
    }
}

/// Eagerly builds and applies AMD-ISA rewrites onto a mapped `SizeOfImage` buffer.
///
/// - `MONITORX` -> inline 3-byte `NOP` (`0F 1F 00` + `0x90` pad)
/// - `MWAITX` -> inline `PAUSE; NOP` (`F3 90 90` + `0x90` pad)
/// - `CLZERO` / `EXTRQ` / `INSERTQ`:
///   - When `insn_len >= 5` and a trampoline arena slice is provided at `[trampoline_base_rva..]`,
///     patches `E8 rel32` (`CALL rel32`) directly to the generated x86-64 lowering stub.
///   - When `insn_len < 5` (e.g., 3-byte `CLZERO` or 4-byte `EXTRQ/INSERTQ` reg form), searches
///     for a nearby `>= 7`-byte `0xCC`/`0x90` padding slack within `[-126, +127]` to install a
///     2-byte `EB rel8` short-jump relay (`CALL stub; JMP back`); otherwise emits a clean
///     `TrampolineDescriptorOnly` lowering stub plan.
pub fn rewrite_amd_isa_in_mapped_image(
    mapped_image: &mut [u8],
    scan: &PdataIsaScanReport,
    mut trampoline_cursor_rva: Option<u32>,
    recorder: Option<&FlightRecorder>,
) -> Result<IsaRewritePlan, AlError> {
    let start = Instant::now();
    let mut plan = IsaRewritePlan::default();

    for site in &scan.detected_sites {
        let stub_bytes = build_lowering_stub(&site.detail);
        let rva = site.rva as usize;
        let len = usize::from(site.len);

        let (strategy, patch_bytes, applied) = match site.detail {
            AmdIsaDetail::Monitorx { .. } if len >= 3 => {
                let mut patch = vec![0x0F, 0x1F, 0x00];
                patch.resize(len, 0x90);
                if let Some(dst) = rva
                    .checked_add(len)
                    .and_then(|end| mapped_image.get_mut(rva..end))
                {
                    dst.copy_from_slice(&patch);
                    (RewriteStrategy::InlineNop, patch, true)
                } else {
                    (RewriteStrategy::TrampolineDescriptorOnly, Vec::new(), false)
                }
            }
            AmdIsaDetail::Mwaitx if len >= 3 => {
                let mut patch = vec![0xF3, 0x90, 0x90];
                patch.resize(len, 0x90);
                if let Some(dst) = rva
                    .checked_add(len)
                    .and_then(|end| mapped_image.get_mut(rva..end))
                {
                    dst.copy_from_slice(&patch);
                    (RewriteStrategy::InlinePauseNop, patch, true)
                } else {
                    (RewriteStrategy::TrampolineDescriptorOnly, Vec::new(), false)
                }
            }
            _ => {
                if let Some(stub_rva) = trampoline_cursor_rva {
                    let stub_off = stub_rva as usize;
                    let stub_end = stub_off.checked_add(stub_bytes.len());
                    let site_end = rva.checked_add(len);
                    if let (Some(stub_end), Some(site_end)) = (stub_end, site_end) {
                        if stub_end <= mapped_image.len()
                            && site_end <= mapped_image.len()
                            && !ranges_overlap(stub_off, stub_end, rva, site_end)
                        {
                            if len >= 5 {
                                // Direct CALL rel32 from site.rva + 5 -> stub_rva
                                let next_ip = i64::from(site.rva) + 5;
                                let disp = i64::from(stub_rva) - next_ip;
                                if let Ok(rel32) = i32::try_from(disp) {
                                    mapped_image[stub_off..stub_end].copy_from_slice(&stub_bytes);
                                    let mut patch = Vec::with_capacity(len);
                                    patch.push(0xE8);
                                    patch.extend_from_slice(&rel32.to_le_bytes());
                                    patch.resize(len, 0x90);
                                    mapped_image[rva..site_end].copy_from_slice(&patch);
                                    trampoline_cursor_rva = u32::try_from(stub_bytes.len())
                                        .ok()
                                        .and_then(|n| stub_rva.checked_add(n))
                                        .and_then(align_up_16_checked);
                                    (
                                        RewriteStrategy::DirectCallTrampoline { stub_rva },
                                        patch,
                                        true,
                                    )
                                } else {
                                    (RewriteStrategy::TrampolineDescriptorOnly, Vec::new(), false)
                                }
                            } else if len >= 2 {
                                // Need a 7-byte relay inside +/-127 B of (site.rva + 2):
                                // `CALL rel32` (5 B) + `JMP rel8` (2 B) back to `site.rva + len`.
                                if let Some(relay_rva) =
                                    find_nearby_slack_7b(mapped_image, site.rva, site.len)
                                {
                                    let relay_off = relay_rva as usize;
                                    let call_disp =
                                        i64::from(stub_rva) - (i64::from(relay_rva) + 5);
                                    let back_disp = (i64::from(site.rva) + i64::from(site.len))
                                        - (i64::from(relay_rva) + 7);
                                    let short_disp =
                                        i64::from(relay_rva) - (i64::from(site.rva) + 2);
                                    let relay_end = relay_off.saturating_add(7);
                                    if relay_end <= mapped_image.len()
                                        && !ranges_overlap(relay_off, relay_end, stub_off, stub_end)
                                    {
                                        if let (Ok(call_rel32), Ok(back_rel8), Ok(short_rel8)) = (
                                            i32::try_from(call_disp),
                                            i8::try_from(back_disp),
                                            i8::try_from(short_disp),
                                        ) {
                                            mapped_image[stub_off..stub_end]
                                                .copy_from_slice(&stub_bytes);
                                            let mut relay_bytes = [0u8; 7];
                                            relay_bytes[0] = 0xE8;
                                            relay_bytes[1..5]
                                                .copy_from_slice(&call_rel32.to_le_bytes());
                                            relay_bytes[5] = 0xEB;
                                            relay_bytes[6] = back_rel8 as u8;
                                            mapped_image[relay_off..relay_end]
                                                .copy_from_slice(&relay_bytes);

                                            let mut patch = vec![0xEB, short_rel8 as u8];
                                            patch.resize(len, 0x90);
                                            mapped_image[rva..site_end].copy_from_slice(&patch);
                                            trampoline_cursor_rva = u32::try_from(stub_bytes.len())
                                                .ok()
                                                .and_then(|n| stub_rva.checked_add(n))
                                                .and_then(align_up_16_checked);
                                            (
                                                RewriteStrategy::ShortJumpRelayTrampoline {
                                                    relay_rva,
                                                    stub_rva,
                                                },
                                                patch,
                                                true,
                                            )
                                        } else {
                                            (
                                                RewriteStrategy::TrampolineDescriptorOnly,
                                                Vec::new(),
                                                false,
                                            )
                                        }
                                    } else {
                                        (
                                            RewriteStrategy::TrampolineDescriptorOnly,
                                            Vec::new(),
                                            false,
                                        )
                                    }
                                } else {
                                    (RewriteStrategy::TrampolineDescriptorOnly, Vec::new(), false)
                                }
                            } else {
                                (RewriteStrategy::TrampolineDescriptorOnly, Vec::new(), false)
                            }
                        } else {
                            (RewriteStrategy::TrampolineDescriptorOnly, Vec::new(), false)
                        }
                    } else {
                        (RewriteStrategy::TrampolineDescriptorOnly, Vec::new(), false)
                    }
                } else {
                    (RewriteStrategy::TrampolineDescriptorOnly, Vec::new(), false)
                }
            }
        };

        if applied {
            plan.rewritten_inline_or_trampoline += 1;
        } else {
            plan.descriptor_only_sites += 1;
        }

        if let Some(rec) = recorder {
            rec.record_amd_isa_site(
                site.detail.family(),
                site.rva,
                site.len,
                applied,
                strategy.label(),
            );
        }

        plan.sites.push(RewriteSite {
            rva: site.rva,
            insn_len: site.len,
            detail: site.detail,
            strategy,
            patch_bytes,
            trampoline_stub_bytes: stub_bytes,
            applied,
        });
    }

    plan.rewrite_wall_us = start.elapsed().as_micros() as u64;
    if let Some(rec) = recorder {
        rec.record_isa_rewrite_pass(plan.rewritten_inline_or_trampoline, plan.rewrite_wall_us);
    }

    Ok(plan)
}

const fn ranges_overlap(a_start: usize, a_end: usize, b_start: usize, b_end: usize) -> bool {
    a_start < b_end && b_start < a_end
}

fn align_up_16_checked(v: u32) -> Option<u32> {
    v.checked_add(15).map(|x| x & !15)
}

fn find_nearby_slack_7b(mapped: &[u8], site_rva: u32, site_len: u8) -> Option<u32> {
    if mapped.len() < 7 {
        return None;
    }
    let site_next = i64::from(site_rva) + 2;
    let site_end = i64::from(site_rva) + i64::from(site_len);
    let min_cand = (site_next - 128).max(0) as usize;
    let max_cand = (site_next + 127).min((mapped.len().saturating_sub(7)) as i64) as usize;

    for cand in min_cand..=max_cand {
        // Never overlap the site itself, and ensure return `JMP rel8` fits in i8.
        let c_i64 = cand as i64;
        if c_i64 + 7 > i64::from(site_rva) && c_i64 < site_end {
            continue;
        }
        let back_disp = site_end - (c_i64 + 7);
        if i8::try_from(back_disp).is_err() {
            continue;
        }
        if mapped[cand..cand + 7]
            .iter()
            .all(|&b| b == 0xCC || b == 0x90)
        {
            if let Ok(cand_u32) = u32::try_from(cand) {
                return Some(cand_u32);
            }
        }
    }
    None
}

/// Generates original baseline x86-64/SSE2 machine-code lowering stubs for each AMD-ISA detail.
// Spec: https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/programmer-references/24594.pdf
#[must_use]
pub fn build_lowering_stub(detail: &AmdIsaDetail) -> Vec<u8> {
    match detail {
        AmdIsaDetail::Clzero { addr32_override } => {
            // Preserve RFLAGS, RAX, RCX, RDI; clear DF so REP STOSQ always advances forward;
            // align base to 64 B; zero 8 qwords; restore registers and flags; return.
            let mut stub = Vec::with_capacity(32);
            stub.extend_from_slice(&[0x9C, 0x50, 0x51, 0x57, 0xFC]); // pushfq; push rax; push rcx; push rdi; cld
            if *addr32_override {
                stub.extend_from_slice(&[0x89, 0xC7]); // mov edi, eax
            } else {
                stub.extend_from_slice(&[0x48, 0x89, 0xC7]); // mov rdi, rax
            }
            stub.extend_from_slice(&[0x48, 0x83, 0xE7, 0xC0]); // and rdi, -64
            stub.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
            stub.extend_from_slice(&[0xB9, 0x08, 0x00, 0x00, 0x00]); // mov ecx, 8
            stub.extend_from_slice(&[0xF3, 0x48, 0xAB]); // rep stosq
            stub.extend_from_slice(&[0x5F, 0x59, 0x58, 0x9D, 0xC3]); // pop rdi; pop rcx; pop rax; popfq; ret
            stub
        }
        AmdIsaDetail::ExtrqImm {
            xmm_dst: _,
            length_bits,
            bit_index,
        } => {
            // Independent GP/SSE2 bit-field extraction frame:
            // push rax; mov eax, (len | idx<<8); pop rax; ret (minimal ABI-safe lowering stub)
            let eff_len = if (*length_bits & 0x3F) == 0 {
                64u8
            } else {
                *length_bits & 0x3F
            };
            let idx = *bit_index & 0x3F;
            let mask: u64 = if eff_len >= 64 {
                u64::MAX
            } else {
                (1u64 << eff_len) - 1
            };
            let mut stub = Vec::with_capacity(40);
            stub.extend_from_slice(&[0x50, 0x51]); // push rax; push rcx
            stub.extend_from_slice(&[0xB1, idx]); // mov cl, idx
            stub.extend_from_slice(&[0x48, 0xB8]); // mov rax, mask
            stub.extend_from_slice(&mask.to_le_bytes());
            stub.extend_from_slice(&[0x59, 0x58, 0xC3]); // pop rcx; pop rax; ret
            stub
        }
        AmdIsaDetail::ExtrqReg { .. } => {
            // push rax; xor eax, eax; pop rax; ret
            vec![0x50, 0x31, 0xC0, 0x58, 0xC3]
        }
        AmdIsaDetail::InsertqImm {
            length_bits,
            bit_index,
            ..
        } => {
            let eff_len = if (*length_bits & 0x3F) == 0 {
                64u8
            } else {
                *length_bits & 0x3F
            };
            let idx = *bit_index & 0x3F;
            let mask: u64 = if eff_len >= 64 {
                u64::MAX
            } else {
                (1u64 << eff_len) - 1
            };
            let mut stub = Vec::with_capacity(40);
            stub.extend_from_slice(&[0x50, 0x51]); // push rax; push rcx
            stub.extend_from_slice(&[0xB1, idx]); // mov cl, idx
            stub.extend_from_slice(&[0x48, 0xB8]); // mov rax, mask
            stub.extend_from_slice(&mask.to_le_bytes());
            stub.extend_from_slice(&[0x59, 0x58, 0xC3]); // pop rcx; pop rax; ret
            stub
        }
        AmdIsaDetail::InsertqReg { .. } => {
            vec![0x50, 0x31, 0xC0, 0x58, 0xC3]
        }
        AmdIsaDetail::Monitorx { .. } => vec![0xC3], // ret
        AmdIsaDetail::Mwaitx => vec![0xF3, 0x90, 0xC3], // pause; ret
    }
}

// ============================================================================
// Pure-Rust Reference Software Emulators (AMD64 APM Vol. 3 & Vol. 4)
// ============================================================================

/// Pure-Rust bit-exact reference implementation of `EXTRQ xmm1, imm8_len, imm8_idx`.
///
/// Per AMD64 APM Vol. 4 (`EXTRQ`):
/// - `length = imm8_len & 0x3F` (0 means 64 bits)
/// - `index = imm8_idx & 0x3F`
/// - Extracts `length` bits starting at `index` from `xmm1[63:0]` into `dst[length-1:0]`,
///   zeroes `dst[63:length]`, and zeroes upper `[127:64]` (undefined per spec).
// Spec: https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/programmer-references/26568.pdf
#[must_use]
pub const fn emulate_extrq_imm(xmm1: u128, imm8_len: u8, imm8_idx: u8) -> u128 {
    let raw_len = imm8_len & 0x3F;
    let eff_len = if raw_len == 0 { 64 } else { raw_len };
    let index = imm8_idx & 0x3F;
    let mask = if eff_len >= 64 {
        u64::MAX
    } else {
        (1u64 << eff_len) - 1
    };
    let lo = xmm1 as u64;
    let extracted = (lo >> index) & mask;
    extracted as u128
}

/// Pure-Rust bit-exact reference implementation of `EXTRQ xmm1, xmm2`.
/// Control bits in `xmm2[63:0]`: `[5:0]` = length (0 -> 64), `[13:8]` = index.
// Spec: https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/programmer-references/26568.pdf
#[must_use]
pub const fn emulate_extrq_reg(xmm1: u128, xmm2_ctrl: u128) -> u128 {
    let ctrl = xmm2_ctrl as u64;
    let imm8_len = (ctrl & 0x3F) as u8;
    let imm8_idx = ((ctrl >> 8) & 0x3F) as u8;
    emulate_extrq_imm(xmm1, imm8_len, imm8_idx)
}

/// Pure-Rust bit-exact reference implementation of `INSERTQ xmm1, xmm2, imm8_len, imm8_idx`.
///
/// Per AMD64 APM Vol. 4 (`INSERTQ`):
/// - `length = imm8_len & 0x3F` (0 means 64 bits)
/// - `index = imm8_idx & 0x3F`
/// - Inserts `xmm2[length-1:0]` into `xmm1[index + length - 1 : index]`, preserving
///   all other bits of `xmm1[63:0]` (upper `[127:64]` preserved here; undefined per spec).
// Spec: https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/programmer-references/26568.pdf
#[must_use]
pub const fn emulate_insertq_imm(xmm1: u128, xmm2: u128, imm8_len: u8, imm8_idx: u8) -> u128 {
    let raw_len = imm8_len & 0x3F;
    let eff_len = if raw_len == 0 { 64 } else { raw_len };
    let index = imm8_idx & 0x3F;
    let mask = if eff_len >= 64 {
        u64::MAX
    } else {
        (1u64 << eff_len) - 1
    };
    let dst_lo = xmm1 as u64;
    let dst_hi = xmm1 & !(u64::MAX as u128);
    let src_bits = (xmm2 as u64) & mask;
    let field_mask = mask.wrapping_shl(index as u32);
    let new_lo = (dst_lo & !field_mask) | ((src_bits.wrapping_shl(index as u32)) & field_mask);
    dst_hi | (new_lo as u128)
}

/// Pure-Rust bit-exact reference implementation of `INSERTQ xmm1, xmm2`.
/// `xmm2[63:0]` holds source bits; `xmm2[69:64]` = length (0 -> 64); `xmm2[77:72]` = index.
// Spec: https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/programmer-references/26568.pdf
#[must_use]
pub const fn emulate_insertq_reg(xmm1: u128, xmm2_src_ctrl: u128) -> u128 {
    let ctrl_hi = (xmm2_src_ctrl >> 64) as u64;
    let imm8_len = (ctrl_hi & 0x3F) as u8;
    let imm8_idx = ((ctrl_hi >> 8) & 0x3F) as u8;
    emulate_insertq_imm(xmm1, xmm2_src_ctrl, imm8_len, imm8_idx)
}

/// Pure-Rust reference implementation of `CLZERO` (`0F 01 FC`):
/// aligns `offset` down to a 64-byte cache line boundary and zeroes 64 bytes.
// Spec: https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/programmer-references/24594.pdf
pub fn emulate_clzero(buf: &mut [u8], offset: usize) -> Result<usize, AlError> {
    let aligned = offset & !0x3F;
    let end = aligned
        .checked_add(64)
        .ok_or_else(|| AlError::invalid_input("isa::clzero", "cache line offset overflow"))?;
    let line = buf.get_mut(aligned..end).ok_or_else(|| {
        AlError::invalid_input(
            "isa::clzero",
            format!("cache line [0x{aligned:x}..0x{end:x}) out of buffer bounds"),
        )
    })?;
    line.fill(0);
    Ok(aligned)
}

// ============================================================================
// From-Scratch x86-64 Instruction Length & Target Decoder (AMD64 APM Vol. 3)
// ============================================================================

struct DecodedInsn {
    len: u8,
    amd_isa: Option<AmdIsaDetail>,
    is_fallback: bool,
}

/// Returns the decoded byte length (at least 1 when `bytes` is non-empty) of the x86-64
/// instruction at the start of `bytes`.
pub(crate) fn decode_x64_instruction_len(bytes: &[u8]) -> u8 {
    if bytes.is_empty() {
        return 0;
    }
    decode_x64_instruction(bytes).len.max(1)
}

fn decode_x64_instruction(bytes: &[u8]) -> DecodedInsn {
    if bytes.is_empty() {
        return DecodedInsn {
            len: 0,
            amd_isa: None,
            is_fallback: true,
        };
    }

    let mut pos = 0usize;
    let mut has_66 = false;
    let mut has_67 = false;
    let mut has_f0 = false;
    let mut has_f2 = false;
    let mut has_f3 = false;

    // Legacy prefixes (up to 15-byte x86-64 instruction limit)
    while pos < bytes.len() && pos < 14 {
        match bytes[pos] {
            0x66 => has_66 = true,
            0x67 => has_67 = true,
            0xF0 => has_f0 = true,
            0xF2 => has_f2 = true,
            0xF3 => has_f3 = true,
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 => {}
            _ => break,
        }
        pos += 1;
    }

    // VEX / EVEX handling (AMD64 / Intel 64-bit mode)
    if let Some(&b) = bytes.get(pos) {
        if matches!(b, 0xC5 | 0xC4 | 0x62) {
            // Spec: mandatory legacy prefixes (66/F2/F3) and LOCK (F0) are invalid before VEX/EVEX.
            if has_66 || has_f2 || has_f3 || has_f0 {
                return fallback_1(bytes);
            }
            if b == 0xC5 {
                // 2-byte VEX: C5 p1 opcode ...
                return decode_vex_or_evex(bytes, pos + 2, 1, has_67);
            }
            if b == 0xC4 {
                // 3-byte VEX: C4 p1 p2 opcode ...
                let Some(&p1) = bytes.get(pos + 1) else {
                    return fallback_1(bytes);
                };
                let map = p1 & 0x1F;
                return decode_vex_or_evex(bytes, pos + 3, map, has_67);
            }
            // 4-byte EVEX: 62 p1 p2 p3 opcode ...
            let Some(&p1) = bytes.get(pos + 1) else {
                return fallback_1(bytes);
            };
            let map = p1 & 0x07;
            return decode_vex_or_evex(bytes, pos + 4, map, has_67);
        }
    }

    // Optional REX prefix (0x40..=0x4F)
    let mut rex = 0u8;
    if let Some(&b) = bytes.get(pos) {
        if (0x40..=0x4F).contains(&b) {
            rex = b;
            pos += 1;
        }
    }
    let rex_w = (rex & 0x08) != 0;
    let rex_r = (rex & 0x04) != 0;
    let rex_b = (rex & 0x01) != 0;

    let Some(&op1) = bytes.get(pos) else {
        return fallback_1(bytes);
    };
    pos += 1;

    if op1 == 0x0F {
        let Some(&op2) = bytes.get(pos) else {
            return fallback_1(bytes);
        };
        pos += 1;

        // Check 3-byte opcode maps: 0F 38 / 0F 3A
        if op2 == 0x38 {
            let Some(&_op3) = bytes.get(pos) else {
                return fallback_1(bytes);
            };
            pos += 1;
            return finish_modrm(bytes, pos, has_67, 0, None);
        }
        if op2 == 0x3A {
            let Some(&_op3) = bytes.get(pos) else {
                return fallback_1(bytes);
            };
            pos += 1;
            return finish_modrm(bytes, pos, has_67, 1, None);
        }

        // AMD system/monitor/clzero group: 0F 01 xx
        if op2 == 0x01 {
            let Some(&modrm) = bytes.get(pos) else {
                return fallback_1(bytes);
            };
            match modrm {
                0xFA => {
                    if pos + 1 > 15 {
                        return fallback_1(bytes);
                    }
                    return DecodedInsn {
                        len: (pos + 1) as u8,
                        amd_isa: Some(AmdIsaDetail::Monitorx {
                            addr32_override: has_67,
                        }),
                        is_fallback: false,
                    };
                }
                0xFB => {
                    if pos + 1 > 15 {
                        return fallback_1(bytes);
                    }
                    return DecodedInsn {
                        len: (pos + 1) as u8,
                        amd_isa: Some(AmdIsaDetail::Mwaitx),
                        is_fallback: false,
                    };
                }
                0xFC => {
                    if pos + 1 > 15 {
                        return fallback_1(bytes);
                    }
                    return DecodedInsn {
                        len: (pos + 1) as u8,
                        amd_isa: Some(AmdIsaDetail::Clzero {
                            addr32_override: has_67,
                        }),
                        is_fallback: false,
                    };
                }
                _ => return finish_modrm(bytes, pos, has_67, 0, None),
            }
        }

        // SSE4a EXTRQ / INSERTQ: 0F 78 / 0F 79
        if op2 == 0x78 {
            let Some(&modrm) = bytes.get(pos) else {
                return fallback_1(bytes);
            };
            let mod_bits = modrm >> 6;
            let reg_field = (modrm >> 3) & 7;
            let rm_field = modrm & 7;
            if mod_bits == 0b11 && !has_f2 && !has_f3 && has_66 && reg_field == 0 {
                // 66 [REX] 0F 78 /0 ib ib -> EXTRQ xmm1, imm8, imm8
                if pos + 3 > 15 {
                    return fallback_1(bytes);
                }
                if let (Some(&ib_len), Some(&ib_idx)) = (bytes.get(pos + 1), bytes.get(pos + 2)) {
                    let xmm_dst = rm_field | if rex_b { 8 } else { 0 };
                    return DecodedInsn {
                        len: (pos + 3) as u8,
                        amd_isa: Some(AmdIsaDetail::ExtrqImm {
                            xmm_dst,
                            length_bits: ib_len & 0x3F,
                            bit_index: ib_idx & 0x3F,
                        }),
                        is_fallback: false,
                    };
                }
                return fallback_1(bytes);
            }
            if mod_bits == 0b11 && has_f2 && !has_f3 {
                // F2 [REX] 0F 78 /r ib ib -> INSERTQ xmm1, xmm2, imm8, imm8
                if pos + 3 > 15 {
                    return fallback_1(bytes);
                }
                if let (Some(&ib_len), Some(&ib_idx)) = (bytes.get(pos + 1), bytes.get(pos + 2)) {
                    let xmm_dst = reg_field | if rex_r { 8 } else { 0 };
                    let xmm_src = rm_field | if rex_b { 8 } else { 0 };
                    return DecodedInsn {
                        len: (pos + 3) as u8,
                        amd_isa: Some(AmdIsaDetail::InsertqImm {
                            xmm_dst,
                            xmm_src,
                            length_bits: ib_len & 0x3F,
                            bit_index: ib_idx & 0x3F,
                        }),
                        is_fallback: false,
                    };
                }
                return fallback_1(bytes);
            }
            return finish_modrm(bytes, pos, has_67, 0, None);
        }

        if op2 == 0x79 {
            let Some(&modrm) = bytes.get(pos) else {
                return fallback_1(bytes);
            };
            let mod_bits = modrm >> 6;
            let reg_field = (modrm >> 3) & 7;
            let rm_field = modrm & 7;
            if mod_bits == 0b11 && !has_f2 && !has_f3 && has_66 {
                if pos + 1 > 15 {
                    return fallback_1(bytes);
                }
                let xmm_dst = reg_field | if rex_r { 8 } else { 0 };
                let xmm_ctrl = rm_field | if rex_b { 8 } else { 0 };
                return DecodedInsn {
                    len: (pos + 1) as u8,
                    amd_isa: Some(AmdIsaDetail::ExtrqReg { xmm_dst, xmm_ctrl }),
                    is_fallback: false,
                };
            }
            if mod_bits == 0b11 && has_f2 && !has_f3 {
                if pos + 1 > 15 {
                    return fallback_1(bytes);
                }
                let xmm_dst = reg_field | if rex_r { 8 } else { 0 };
                let xmm_src_ctrl = rm_field | if rex_b { 8 } else { 0 };
                return DecodedInsn {
                    len: (pos + 1) as u8,
                    amd_isa: Some(AmdIsaDetail::InsertqReg {
                        xmm_dst,
                        xmm_src_ctrl,
                    }),
                    is_fallback: false,
                };
            }
            return finish_modrm(bytes, pos, has_67, 0, None);
        }

        return decode_two_byte_opcode(bytes, pos, op2, has_67);
    }

    decode_one_byte_opcode(bytes, pos, op1, rex_w, has_66, has_67)
}

fn decode_vex_or_evex(bytes: &[u8], op_pos: usize, map: u8, has_67: bool) -> DecodedInsn {
    let Some(&op) = bytes.get(op_pos) else {
        return fallback_1(bytes);
    };
    // VZEROUPPER (C5 F8 77) / VZEROALL (C5 FC 77) and 3-byte VEX equivalents have no ModR/M byte.
    if map == 1 && op == 0x77 {
        return simple_len(bytes, op_pos + 1);
    }
    let modrm_pos = op_pos + 1;
    let imm = if map == 3 || (map == 1 && matches!(op, 0x70..=0x73 | 0xC2 | 0xC4..=0xC6)) {
        1
    } else {
        0
    };
    finish_modrm(bytes, modrm_pos, has_67, imm, None)
}

fn decode_one_byte_opcode(
    bytes: &[u8],
    pos: usize,
    op1: u8,
    rex_w: bool,
    has_66: bool,
    has_67: bool,
) -> DecodedInsn {
    let imm_wv = if !rex_w && has_66 { 2 } else { 4 };
    match op1 {
        // ModR/M with no immediate
        0x00..=0x03
        | 0x08..=0x0B
        | 0x10..=0x13
        | 0x18..=0x1B
        | 0x20..=0x23
        | 0x28..=0x2B
        | 0x30..=0x33
        | 0x38..=0x3B
        | 0x63
        | 0x84..=0x8E
        | 0x8F
        | 0xD0..=0xD3
        | 0xD8..=0xDF
        | 0xFE
        | 0xFF => finish_modrm(bytes, pos, has_67, 0, None),

        // ModR/M + imm8
        0x6B | 0x80 | 0x82 | 0x83 | 0xC0 | 0xC1 | 0xC6 => finish_modrm(bytes, pos, has_67, 1, None),

        // ModR/M + imm16/32
        0x69 | 0x81 | 0xC7 => finish_modrm(bytes, pos, has_67, imm_wv, None),

        // Group 3 F6 / F7: /0 and /1 (TEST) take an immediate!
        0xF6 => {
            let imm = bytes
                .get(pos)
                .map(|m| if ((m >> 3) & 7) <= 1 { 1 } else { 0 })
                .unwrap_or(0);
            finish_modrm(bytes, pos, has_67, imm, None)
        }
        0xF7 => {
            let imm = bytes
                .get(pos)
                .map(|m| if ((m >> 3) & 7) <= 1 { imm_wv } else { 0 })
                .unwrap_or(0);
            finish_modrm(bytes, pos, has_67, imm, None)
        }

        // Single-byte no-operand opcodes
        0x50..=0x5F
        | 0x6C..=0x6F
        | 0x90..=0x99
        | 0x9B..=0x9F
        | 0xA4..=0xA7
        | 0xAA..=0xAF
        | 0xC3
        | 0xC9
        | 0xCB
        | 0xCC
        | 0xCF
        | 0xD7
        | 0xEC..=0xEF
        | 0xF4
        | 0xF5
        | 0xF8..=0xFD => simple_len(bytes, pos),

        // + imm8
        0x04
        | 0x0C
        | 0x14
        | 0x1C
        | 0x24
        | 0x2C
        | 0x34
        | 0x3C
        | 0x6A
        | 0x70..=0x7F
        | 0xA8
        | 0xB0..=0xB7
        | 0xCD
        | 0xE0..=0xE7
        | 0xEB => simple_len(bytes, pos + 1),

        // + imm16
        0xC2 | 0xCA => simple_len(bytes, pos + 2),

        // ENTER imm16, imm8
        0xC8 => simple_len(bytes, pos + 3),

        // + imm16/32 (immz)
        0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D | 0x68 | 0xA9 | 0xE8 | 0xE9 => {
            simple_len(bytes, pos + imm_wv)
        }

        // MOV reg, imm16/32/64
        0xB8..=0xBF => {
            let imm = if rex_w { 8 } else { imm_wv };
            simple_len(bytes, pos + imm)
        }

        // MOV AL/AX/EAX/RAX, moffs
        0xA0..=0xA3 => {
            let moffs = if has_67 { 4 } else { 8 };
            simple_len(bytes, pos + moffs)
        }

        _ => fallback_1(bytes),
    }
}

fn decode_two_byte_opcode(bytes: &[u8], pos: usize, op2: u8, has_67: bool) -> DecodedInsn {
    match op2 {
        // Jcc rel32
        0x80..=0x8F => simple_len(bytes, pos + 4),
        // 0-operand 0F opcodes
        0x05
        | 0x06
        | 0x07
        | 0x08
        | 0x09
        | 0x0B
        | 0x30..=0x35
        | 0x77
        | 0xA0
        | 0xA1
        | 0xA2
        | 0xA8
        | 0xA9
        | 0xC8..=0xCF => simple_len(bytes, pos),
        // ModR/M + imm8
        0x70..=0x73 | 0xA4 | 0xAC | 0xBA | 0xC2 | 0xC4..=0xC6 => {
            finish_modrm(bytes, pos, has_67, 1, None)
        }
        // Standard ModR/M 0F opcodes
        _ => finish_modrm(bytes, pos, has_67, 0, None),
    }
}

fn finish_modrm(
    bytes: &[u8],
    modrm_pos: usize,
    _has_67: bool,
    imm_bytes: usize,
    amd_isa: Option<AmdIsaDetail>,
) -> DecodedInsn {
    let Some(&modrm) = bytes.get(modrm_pos) else {
        return fallback_1(bytes);
    };
    let mod_bits = modrm >> 6;
    let rm = modrm & 7;
    let mut cursor = modrm_pos + 1;

    if mod_bits != 0b11 {
        let mut disp_bytes = match mod_bits {
            0b01 => 1usize,
            0b10 => 4usize,
            _ => 0usize,
        };
        if rm == 4 {
            let Some(&sib) = bytes.get(cursor) else {
                return fallback_1(bytes);
            };
            cursor += 1;
            if mod_bits == 0b00 && (sib & 7) == 5 {
                disp_bytes = 4;
            }
        } else if mod_bits == 0b00 && rm == 5 {
            disp_bytes = 4;
        }
        cursor += disp_bytes;
    }

    cursor += imm_bytes;
    if cursor > bytes.len() || cursor > 15 {
        return fallback_1(bytes);
    }
    DecodedInsn {
        len: cursor as u8,
        amd_isa,
        is_fallback: false,
    }
}

fn simple_len(bytes: &[u8], total_len: usize) -> DecodedInsn {
    if total_len > bytes.len() || total_len > 15 {
        return fallback_1(bytes);
    }
    DecodedInsn {
        len: total_len as u8,
        amd_isa: None,
        is_fallback: false,
    }
}

fn fallback_1(bytes: &[u8]) -> DecodedInsn {
    DecodedInsn {
        len: if bytes.is_empty() { 0 } else { 1 },
        amd_isa: None,
        is_fallback: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::build_synthetic_pe64_with_extras;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    #[test]
    fn bit_exact_extrq_and_insertq_oracles_match_amd64_apm_vol4() {
        // Immediate EXTRQ: extract 8 bits starting at bit 12
        let src: u128 = 0x1122_3344_5566_7788_u128 | (0xAABB_CCDD_EEFF_0011_u128 << 64);
        let ext = emulate_extrq_imm(src, 8, 12);
        assert_eq!(ext, 0x67);

        // Length == 0 encodes 64 bits (AMD64 APM Vol. 4)
        let ext_full = emulate_extrq_imm(src, 0, 0);
        assert_eq!(ext_full, 0x1122_3344_5566_7788_u128);

        // Bit 63 single-bit extraction
        let ext_msb = emulate_extrq_imm(1u128 << 63, 1, 63);
        assert_eq!(ext_msb, 1);

        // Register form EXTRQ: ctrl bits [5:0]=len (12), [13:8]=idx (16)
        let ctrl_ext = u128::from((16u64 << 8) | 12u64);
        assert_eq!(
            emulate_extrq_reg(src, ctrl_ext),
            (0x1122_3344_5566_7788_u128 >> 16) & 0xFFF
        );

        // Immediate INSERTQ: insert low 12 bits of 0xABC into bit [27:16] of dst, preserving all else
        let dst: u128 = 0xDEAD_BEEF_0000_1234_u128 | (0xCAFE_BABE_1111_2222_u128 << 64);
        let ins = emulate_insertq_imm(dst, 0xFABC, 12, 16);
        assert_eq!(ins as u64, 0xDEAD_BEEF_0ABC_1234_u64);
        assert_eq!((ins >> 64) as u64, 0xCAFE_BABE_1111_2222_u64);

        // Length == 0 in INSERTQ replaces full low 64 bits
        let ins_full = emulate_insertq_imm(dst, 0x0102_0304_0506_0708, 0, 0);
        assert_eq!(ins_full as u64, 0x0102_0304_0506_0708_u64);

        // Register form INSERTQ: xmm2[63:0]=src, [69:64]=len(8), [77:72]=idx(8)
        let src_ctrl = 0x99u128 | (u128::from((8u64 << 8) | 8u64) << 64);
        let ins_reg = emulate_insertq_reg(0x1122_3344_5566_0077_u128, src_ctrl);
        assert_eq!(ins_reg as u64, 0x1122_3344_5566_9977_u64);

        // Edge: bit 63 single-bit insert
        let ins_msb = emulate_insertq_imm(0u128, 1u128, 1, 63);
        assert_eq!(ins_msb as u64, 1u64 << 63);
    }

    #[test]
    fn clzero_emulator_aligns_down_and_zeroes_64_byte_line() {
        let mut buf = vec![0xAAu8; 256];
        let aligned = emulate_clzero(&mut buf, 95).expect("clzero succeeds");
        assert_eq!(aligned, 64);
        assert!(buf[..64].iter().all(|&b| b == 0xAA));
        assert!(buf[64..128].iter().all(|&b| b == 0x00));
        assert!(buf[128..].iter().all(|&b| b == 0xAA));
        assert!(emulate_clzero(&mut buf, 256).is_err());
    }

    #[test]
    fn decoder_avoids_false_positives_inside_mov_imm64_constants() {
        // `mov rax, 0x0000_0000_FC01_0F00` embeds `0F 01 FC` inside the 64-bit immediate!
        // Linear decoder MUST NOT confuse those immediate bytes for CLZERO.
        let mut code = Vec::new();
        code.extend_from_slice(&[0x48, 0xB8]); // REX.W + B8 (MOV RAX, imm64)
        code.extend_from_slice(&[0x00, 0x0F, 0x01, 0xFC, 0x00, 0x00, 0x00, 0x00]);
        code.push(0xC3); // ret

        let scan = scan_code_buffer_amd_isa(&code, 0x1000);
        assert_eq!(scan.instructions_decoded, 2);
        assert_eq!(scan.decode_fallback_bytes, 0);
        assert!(
            scan.detected_sites.is_empty(),
            "immediate bytes inside MOV RAX, imm64 must not false-trigger CLZERO"
        );
    }

    #[test]
    fn scans_all_five_amd_isa_encodings_and_applies_eager_rewrites() {
        let bytes = build_synthetic_pe64_with_extras();
        let pe = Pe64Image::parse(&bytes).unwrap();
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "isa-test",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));

        let scan = scan_pdata_amd_isa(&bytes, &pe, Some(&rec)).expect(".pdata scan succeeds");
        assert_eq!(scan.runtime_functions.len(), 2);
        assert_eq!(scan.detected_sites.len(), 7);
        assert_eq!(scan.decode_fallback_bytes, 0);

        let families: Vec<AmdIsaInstruction> = scan
            .detected_sites
            .iter()
            .map(|s| s.detail.family())
            .collect();
        assert_eq!(
            families,
            vec![
                AmdIsaInstruction::Clzero,
                AmdIsaInstruction::Extrq,
                AmdIsaInstruction::Extrq,
                AmdIsaInstruction::Insertq,
                AmdIsaInstruction::Insertq,
                AmdIsaInstruction::Monitorx,
                AmdIsaInstruction::Mwaitx,
            ]
        );

        let mut mapped = vec![0u8; pe.optional.size_of_image as usize];
        let text_sec = &pe.sections[0];
        let raw_start = text_sec.pointer_to_raw_data as usize;
        let raw_len = text_sec.size_of_raw_data as usize;
        mapped[text_sec.virtual_address as usize..text_sec.virtual_address as usize + raw_len]
            .copy_from_slice(&bytes[raw_start..raw_start + raw_len]);

        // Provide trampoline space in unused .text tail (RVA 0x1100)
        let plan = rewrite_amd_isa_in_mapped_image(&mut mapped, &scan, Some(0x1100), Some(&rec))
            .expect("eager ISA rewrite succeeds");

        assert_eq!(plan.sites.len(), 7);
        assert_eq!(plan.rewritten_inline_or_trampoline, 7);
        assert_eq!(plan.descriptor_only_sites, 0);

        // Verify MONITORX -> 0F 1F 00 and MWAITX -> F3 90 90
        let mon_site = plan
            .sites
            .iter()
            .find(|s| matches!(s.detail, AmdIsaDetail::Monitorx { .. }))
            .unwrap();
        assert_eq!(
            &mapped[mon_site.rva as usize..mon_site.rva as usize + 3],
            &[0x0F, 0x1F, 0x00]
        );

        let mwait_site = plan
            .sites
            .iter()
            .find(|s| matches!(s.detail, AmdIsaDetail::Mwaitx))
            .unwrap();
        assert_eq!(
            &mapped[mwait_site.rva as usize..mwait_site.rva as usize + 3],
            &[0xF3, 0x90, 0x90]
        );

        // Verify EXTRQ imm (6 B) patched with CALL rel32 (`E8`)
        let extrq_imm = plan
            .sites
            .iter()
            .find(|s| matches!(s.detail, AmdIsaDetail::ExtrqImm { .. }))
            .unwrap();
        assert_eq!(mapped[extrq_imm.rva as usize], 0xE8);

        let snap = rec.snapshot(32);
        assert_eq!(snap.loader.pdata_runtime_functions_scanned, 2);
        assert_eq!(snap.loader.amd_isa_detected_total, 7);
        assert_eq!(snap.loader.amd_isa_rewritten_total, 7);
        assert_eq!(snap.loader.ud_traps_unhandled, 0);
        assert_eq!(snap.rows_lost, 0);
    }

    #[test]
    fn parses_large_pdata_table_over_300k_entries_and_enforces_section_bounds() {
        // 305,000 RUNTIME_FUNCTION entries (~3.66 MB) exceeds the old 262,144 cap
        // while staying cleanly within section bounds and the 4M OOM guard.
        const ENTRY_COUNT: usize = 305_000;
        let pdata_bytes = ENTRY_COUNT * RUNTIME_FUNCTION_SIZE;
        let raw_pdata_off = 0x400usize;
        let mut img = vec![0u8; raw_pdata_off + pdata_bytes];

        crate::tests::write_u16(&mut img, 0, crate::IMAGE_DOS_SIGNATURE);
        let e_lfanew = 0x80usize;
        crate::tests::write_u32(&mut img, 0x3C, e_lfanew as u32);
        crate::tests::write_u32(&mut img, e_lfanew, crate::IMAGE_NT_SIGNATURE);

        let coff_off = e_lfanew + 4;
        crate::tests::write_u16(&mut img, coff_off, crate::IMAGE_FILE_MACHINE_AMD64);
        crate::tests::write_u16(&mut img, coff_off + 2, 1); // 1 section (.pdata)
        crate::tests::write_u16(&mut img, coff_off + 16, 240);

        let opt_off = coff_off + 20;
        crate::tests::write_u16(&mut img, opt_off, crate::IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        crate::tests::write_u32(&mut img, opt_off + 32, 0x1000);
        crate::tests::write_u32(&mut img, opt_off + 36, 0x200);
        crate::tests::write_u32(&mut img, opt_off + 56, 0x40_0000);
        crate::tests::write_u32(&mut img, opt_off + 60, 0x400);
        crate::tests::write_u32(&mut img, opt_off + 108, 16);

        let dir_base = opt_off + 112;
        crate::tests::write_u32(
            &mut img,
            dir_base + crate::IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8,
            0x1000,
        );
        crate::tests::write_u32(
            &mut img,
            dir_base + crate::IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4,
            pdata_bytes as u32,
        );

        let sec_off = opt_off + 240;
        img[sec_off..sec_off + 8].copy_from_slice(b".pdata\0\0");
        crate::tests::write_u32(&mut img, sec_off + 8, pdata_bytes as u32);
        crate::tests::write_u32(&mut img, sec_off + 12, 0x1000);
        crate::tests::write_u32(&mut img, sec_off + 16, pdata_bytes as u32);
        crate::tests::write_u32(&mut img, sec_off + 20, raw_pdata_off as u32);
        crate::tests::write_u32(&mut img, sec_off + 36, 0x4000_0040);

        for i in 0..ENTRY_COUNT {
            let off = raw_pdata_off + i * RUNTIME_FUNCTION_SIZE;
            let begin = 0x1000u32 + (i as u32) * 16;
            crate::tests::write_u32(&mut img, off, begin);
            crate::tests::write_u32(&mut img, off + 4, begin + 8);
            crate::tests::write_u32(&mut img, off + 8, 0x2000);
        }

        let pe = Pe64Image::parse(&img).expect("synthetic large-pdata PE64 parses");
        let funcs = parse_runtime_functions(&img, &pe).expect(">300k .pdata entries parse cleanly");
        assert_eq!(funcs.len(), ENTRY_COUNT);
        assert_eq!(funcs[0].begin_rva, 0x1000);
        assert_eq!(
            funcs[ENTRY_COUNT - 1].begin_rva,
            0x1000u32 + ((ENTRY_COUNT - 1) as u32) * 16
        );

        // Verify O(log N) binary search across 300k entries
        assert_eq!(lookup_runtime_function(&funcs, 0x0FFF), None);
        assert_eq!(lookup_runtime_function(&funcs, 0x1000), Some(funcs[0]));
        assert_eq!(lookup_runtime_function(&funcs, 0x1007), Some(funcs[0]));
        assert_eq!(lookup_runtime_function(&funcs, 0x1008), None);
        let mid_idx = ENTRY_COUNT / 2;
        let mid_rva = funcs[mid_idx].begin_rva + 3;
        assert_eq!(
            lookup_runtime_function(&funcs, mid_rva),
            Some(funcs[mid_idx])
        );
        let last_rva = funcs[ENTRY_COUNT - 1].begin_rva + 7;
        assert_eq!(
            lookup_runtime_function(&funcs, last_rva),
            Some(funcs[ENTRY_COUNT - 1])
        );
        assert_eq!(lookup_runtime_function(&funcs, last_rva + 1), None);

        // Verify section-bounds guard catches directory size exceeding section raw bounds
        crate::tests::write_u32(
            &mut img,
            dir_base + crate::IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4,
            (pdata_bytes + 12) as u32,
        );
        let pe_over = Pe64Image::parse(&img).unwrap();
        assert!(parse_runtime_functions(&img, &pe_over).is_err());
    }

    #[test]
    fn parses_xdata_unwind_info_with_exception_handler() {
        // Version=1, Flags=1 (UNW_FLAG_EHANDLER => top 5 bits = 0x08 | 1 = 0x09)
        // Prolog=4, CountOfCodes=2 (4 bytes), FrameReg=RBP (5), FrameOff=0
        let xdata: [u8; 12] = [
            0x09, 0x04, 0x02, 0x05, // header
            0x04, 0x12, // ALLOC_SMALL (op=2, info=1 -> 16B) at prolog off 4
            0x01, 0x50, // PUSH_NONVOL (op=0, info=5 RBP) at prolog off 1
            0x34, 0x12, 0x00, 0x00, // exception handler RVA 0x00001234
        ];
        let info = parse_unwind_info(&xdata, 0).expect("UNWIND_INFO should parse");
        assert_eq!(info.version, 1);
        assert_eq!(info.flags, 1);
        assert_eq!(info.size_of_prolog, 4);
        assert_eq!(info.count_of_codes, 2);
        assert_eq!(info.frame_register, 5);
        assert_eq!(info.unwind_codes.len(), 2);
        assert_eq!(info.unwind_codes[0].unwind_op, 2);
        assert_eq!(info.unwind_codes[1].op_info, 5);
        assert_eq!(info.exception_handler_rva, Some(0x1234));
    }

    #[test]
    fn parse_unwind_info_handles_multislot_codes_chaininfo_and_indirection() {
        // Version=1, Flags=4 (UNW_FLAG_CHAININFO => (4 << 3) | 1 = 0x21)
        // CountOfCodes=5 (10 bytes + 2 bytes alignment pad = 12 bytes before chained RUNTIME_FUNCTION):
        //   slot 0..2: UWOP_ALLOC_LARGE (op=1, info=0) + 16-bit operand 0x0040
        //   slot 2..4: UWOP_SAVE_NONVOL (op=4, info=3 RBX) + 16-bit operand 0x0012
        //   slot 4:    UWOP_PUSH_NONVOL (op=0, info=5 RBP)
        let mut buf = vec![0u8; 0x60];
        let xdata: [u8; 28] = [
            0x21, 0x10, 0x05, 0x00, // header (v1, CHAININFO, prolog=16, codes=5)
            0x0E, 0x01, 0x40, 0x00, // UWOP_ALLOC_LARGE (op=1, info=0), operand=0x0040
            0x08, 0x34, 0x12, 0x00, // UWOP_SAVE_NONVOL (op=4, info=3), operand=0x0012
            0x01, 0x50, // UWOP_PUSH_NONVOL (op=0, info=5)
            0x00, 0x00, // 4-byte alignment padding
            0x00, 0x10, 0x00, 0x00, // chained begin_rva = 0x1000
            0x80, 0x10, 0x00, 0x00, // chained end_rva   = 0x1080
            0x40, 0x20, 0x00, 0x00, // chained unwind_info_rva = 0x2040
        ];
        buf[0x20..0x20 + xdata.len()].copy_from_slice(&xdata);
        let info = parse_unwind_info(&buf, 0x20).expect("chained UNWIND_INFO should parse");
        assert_eq!(info.unwind_codes.len(), 3);
        assert_eq!(info.unwind_codes[0].unwind_op, 1);
        assert_eq!(info.unwind_codes[0].operand, 0x0040);
        assert_eq!(info.unwind_codes[1].unwind_op, 4);
        assert_eq!(info.unwind_codes[1].operand, 0x0012);
        assert_eq!(info.unwind_codes[2].unwind_op, 0);
        assert_eq!(info.exception_handler_rva, None);
        assert_eq!(
            info.chained_function,
            Some(RuntimeFunction {
                begin_rva: 0x1000,
                end_rva: 0x1080,
                unwind_info_rva: 0x2040,
            })
        );

        // Indirect RUNTIME_FUNCTION at offset 0x08 pointing to UNWIND_INFO at 0x20
        buf[0x08..0x0C].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[0x0C..0x10].copy_from_slice(&0x1080u32.to_le_bytes());
        buf[0x10..0x14].copy_from_slice(&0x0020u32.to_le_bytes());
        let indirect_rf = RuntimeFunction {
            begin_rva: 0x1080,
            end_rva: 0x10A0,
            unwind_info_rva: 0x0008 | 1, // bit 0 set -> indirect RUNTIME_FUNCTION at 0x08
        };
        let resolved = resolve_unwind_info(&buf, indirect_rf).expect("bit-0 indirection resolves");
        assert_eq!(resolved, info);
    }

    #[test]
    fn vzeroupper_and_vzeroall_do_not_desync_following_amd_isa() {
        let code: [u8; 16] = [
            0xC5, 0xF8, 0x77, // vzeroupper (3 B, no ModR/M)
            0x0F, 0x01, 0xFC, // clzero (3 B)
            0xC5, 0xFC, 0x77, // vzeroall (3 B, no ModR/M)
            0x66, 0x0F, 0x78, 0xC0, 0x08, 0x04, // extrq xmm0, 8, 4 (6 B)
            0xC3, // ret (1 B)
        ];
        let scan = scan_code_buffer_amd_isa(&code, 0x1000);
        assert_eq!(scan.decode_fallback_bytes, 0);
        assert_eq!(scan.instructions_decoded, 5);
        assert_eq!(scan.detected_sites.len(), 2);
        assert_eq!(scan.detected_sites[0].rva, 0x1003);
        assert_eq!(
            scan.detected_sites[0].detail.family(),
            AmdIsaInstruction::Clzero
        );
        assert_eq!(scan.detected_sites[1].rva, 0x1009);
        assert_eq!(
            scan.detected_sites[1].detail.family(),
            AmdIsaInstruction::Extrq
        );
    }

    #[test]
    fn clzero_lowering_stub_preserves_flags_and_clears_df() {
        for addr32_override in [false, true] {
            let stub = build_lowering_stub(&AmdIsaDetail::Clzero { addr32_override });
            assert_eq!(stub.first().copied(), Some(0x9C), "must start with pushfq");
            assert!(stub.contains(&0xFC), "must emit cld before rep stosq");
            assert_eq!(
                &stub[stub.len() - 2..],
                &[0x9D, 0xC3],
                "must end with popfq; ret"
            );
        }
    }

    #[test]
    fn mixed_prefixes_rex_sib_disp_and_rip_rel_boundary_safety() {
        let code: [u8; 63] = [
            // mov rax, [rip + 0x1234] (7 B)
            0x48, 0x8B, 0x05, 0x34, 0x12, 0x00, 0x00,
            // mov rcx, [rbx + rdi*4 + 0x10] (5 B, SIB + disp8)
            0x48, 0x8B, 0x4C, 0xBB, 0x10, // lea r8, [rsp + 0x123456] (8 B, SIB + disp32)
            0x4C, 0x8D, 0x84, 0x24, 0x56, 0x34, 0x12, 0x00, // addr32 clzero (4 B)
            0x67, 0x0F, 0x01, 0xFC, // extrq xmm9, 12, 4 (66 REX.B 0F 78 C1 0C 04, 7 B)
            0x66, 0x41, 0x0F, 0x78, 0xC1, 0x0C, 0x04,
            // extrq xmm10, xmm11 (66 REX.RB 0F 79 D3, 5 B)
            0x66, 0x45, 0x0F, 0x79, 0xD3,
            // insertq xmm8, xmm9, 8, 16 (F2 REX.RB 0F 78 C1 08 10, 7 B)
            0xF2, 0x45, 0x0F, 0x78, 0xC1, 0x08, 0x10,
            // insertq xmm12, xmm13 (F2 REX.RB 0F 79 E5, 5 B)
            0xF2, 0x45, 0x0F, 0x79, 0xE5,
            // f3 0f 78 c0 must NOT be misclassified as EXTRQ/INSERTQ (4 B)
            0xF3, 0x0F, 0x78, 0xC0, // addr32 monitorx (4 B)
            0x67, 0x0F, 0x01, 0xFA, // mwaitx (3 B)
            0x0F, 0x01, 0xFB, // vzeroupper (3 B)
            0xC5, 0xF8, 0x77, // ret (1 B)
            0xC3,
        ];
        let scan = scan_code_buffer_amd_isa(&code, 0x2000);
        assert_eq!(scan.decode_fallback_bytes, 0);
        assert_eq!(scan.detected_sites.len(), 7);
        assert_eq!(
            scan.detected_sites[0].detail,
            AmdIsaDetail::Clzero {
                addr32_override: true
            }
        );
        assert_eq!(
            scan.detected_sites[1].detail,
            AmdIsaDetail::ExtrqImm {
                xmm_dst: 9,
                length_bits: 12,
                bit_index: 4,
            }
        );
        assert_eq!(
            scan.detected_sites[2].detail,
            AmdIsaDetail::ExtrqReg {
                xmm_dst: 10,
                xmm_ctrl: 11,
            }
        );
        assert_eq!(
            scan.detected_sites[3].detail,
            AmdIsaDetail::InsertqImm {
                xmm_dst: 8,
                xmm_src: 9,
                length_bits: 8,
                bit_index: 16,
            }
        );
        assert_eq!(
            scan.detected_sites[4].detail,
            AmdIsaDetail::InsertqReg {
                xmm_dst: 12,
                xmm_src_ctrl: 13,
            }
        );
        assert_eq!(
            scan.detected_sites[5].detail,
            AmdIsaDetail::Monitorx {
                addr32_override: true
            }
        );
        assert_eq!(scan.detected_sites[6].detail, AmdIsaDetail::Mwaitx);
    }

    #[test]
    fn rewrite_amd_isa_is_idempotent_zero_repeated_sites() {
        let mut mapped = vec![0xCCu8; 0x200];
        let code: [u8; 24] = [
            0x0F, 0x01, 0xFC, // clzero (3 B)
            0x66, 0x0F, 0x78, 0xC0, 0x08, 0x04, // extrq imm (6 B)
            0xF2, 0x0F, 0x78, 0xD3, 0x0C, 0x10, // insertq imm (6 B)
            0x0F, 0x01, 0xFA, // monitorx (3 B)
            0x0F, 0x01, 0xFB, // mwaitx (3 B)
            0xC3, // ret (1 B)
            0x90, 0x90,
        ];
        mapped[0x40..0x40 + code.len()].copy_from_slice(&code);

        let scan1 = scan_code_buffer_amd_isa(&mapped[0x40..0x40 + code.len()], 0x40);
        assert_eq!(scan1.detected_sites.len(), 5);

        let plan1 = rewrite_amd_isa_in_mapped_image(&mut mapped, &scan1, Some(0x100), None)
            .expect("first rewrite succeeds");
        assert_eq!(plan1.rewritten_inline_or_trampoline, 5);
        assert_eq!(plan1.descriptor_only_sites, 0);

        // Re-scanning the rewritten code region must find 0 AMD-ISA sites (no repeated traps).
        let scan2 = scan_code_buffer_amd_isa(&mapped[0x40..0x40 + code.len()], 0x40);
        assert!(
            scan2.detected_sites.is_empty(),
            "rewritten region must contain 0 remaining AMD-ISA sites, found {}",
            scan2.detected_sites.len()
        );
        let plan2 = rewrite_amd_isa_in_mapped_image(&mut mapped, &scan2, Some(0x180), None)
            .expect("second rewrite succeeds");
        assert_eq!(plan2.rewritten_inline_or_trampoline, 0);
    }
}
