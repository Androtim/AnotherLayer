//! Structured, path-sanitized diagnostics for PE architecture rejection, missing or
//! delay-loaded imports, unhandled guest CPU/SEH faults with `.pdata` function ranges,
//! and CLI path/identifier validation.

use crate::seh::RuntimeFunctionEntry;
use al_core::{sanitize_crash_text, sanitize_label};
use al_loader::{
    IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_FILE_MACHINE_ARM64,
    IMAGE_FILE_MACHINE_I386, IMAGE_NT_OPTIONAL_HDR32_MAGIC, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_NT_SIGNATURE,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

const IMAGE_FILE_MACHINE_ARM: u16 = 0x01C0;
const IMAGE_FILE_MACHINE_ARMNT: u16 = 0x01C4;
const IMAGE_FILE_MACHINE_IA64: u16 = 0x0200;

/// Common Windows x64 exception codes reported on guest faults.
pub const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
pub const EXCEPTION_DATATYPE_MISALIGNMENT: u32 = 0x8000_0002;
pub const EXCEPTION_BREAKPOINT: u32 = 0x8000_0003;
pub const EXCEPTION_SINGLE_STEP: u32 = 0x8000_0004;
pub const EXCEPTION_GUARD_PAGE: u32 = 0x8000_0001;
pub const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
pub const EXCEPTION_INT_DIVIDE_BY_ZERO: u32 = 0xC000_0094;
pub const EXCEPTION_PRIV_INSTRUCTION: u32 = 0xC000_0096;
pub const EXCEPTION_STACK_OVERFLOW: u32 = 0xC000_00FD;

/// Upper bound used to flag probable null-pointer dereferences in fault reports.
const NULL_PAGE_LIMIT: u64 = 0x1_0000;

/// `.pdata` `RUNTIME_FUNCTION` range enclosing a faulting instruction pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdataFunctionRange {
    pub begin_rva: u32,
    pub end_rva: u32,
    pub unwind_info_rva: u32,
}

impl From<RuntimeFunctionEntry> for PdataFunctionRange {
    fn from(entry: RuntimeFunctionEntry) -> Self {
        Self {
            begin_rva: entry.begin_address,
            end_rva: entry.end_address,
            unwind_info_rva: entry.unwind_info_address,
        }
    }
}

/// Structured, sanitized diagnostic summary for an unhandled guest CPU/SEH fault.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuestFaultDiagnostic {
    pub exception_code: u32,
    pub exception_name: String,
    pub signal_name: Option<String>,
    pub access_kind: Option<String>,
    pub module_name: Option<String>,
    pub module_base: Option<u64>,
    pub module_rva: Option<u64>,
    pub pdata_function: Option<PdataFunctionRange>,
    pub rip: u64,
    pub rsp: Option<u64>,
    pub rbp: Option<u64>,
    pub fault_addr: Option<u64>,
    pub thread_id: Option<u32>,
    pub delay_load_hint: Option<String>,
}

impl GuestFaultDiagnostic {
    /// Formats a human-readable, path-sanitized multi-line diagnostic report.
    #[must_use]
    pub fn format_text(&self) -> String {
        let mut out = String::with_capacity(384);
        let exc_name = redact_and_sanitize_diagnostic(&self.exception_name);
        let sig_part = self.signal_name.as_deref().map_or_else(String::new, |s| {
            format!(" via {}", redact_and_sanitize_diagnostic(s))
        });
        let _ = writeln!(
            out,
            "Unhandled guest fault: {exc_name} (0x{:08x}){sig_part}",
            self.exception_code
        );

        let location = match (self.module_name.as_deref(), self.module_rva) {
            (Some(mod_name), Some(rva)) => {
                let clean_mod = redact_and_sanitize_diagnostic(mod_name);
                format!("{clean_mod}+0x{rva:x} (RIP=0x{:016x})", self.rip)
            }
            (Some(mod_name), None) => {
                let clean_mod = redact_and_sanitize_diagnostic(mod_name);
                format!("{clean_mod} (RIP=0x{:016x})", self.rip)
            }
            (None, _) => format!("<unmapped/external> (RIP=0x{:016x})", self.rip),
        };
        let _ = writeln!(out, "  Location: {location}");

        if let Some(pf) = self.pdata_function {
            let _ = writeln!(
                out,
                "  .pdata:   [0x{:08x}..0x{:08x}) unwind_info=0x{:08x}",
                pf.begin_rva, pf.end_rva, pf.unwind_info_rva
            );
        } else if self.module_rva.is_some() {
            let _ = writeln!(out, "  .pdata:   no matching RUNTIME_FUNCTION entry");
        }

        if let Some(addr) = self.fault_addr {
            let access = self
                .access_kind
                .as_deref()
                .map(redact_and_sanitize_diagnostic)
                .unwrap_or_else(|| "access".to_owned());
            let hint = if addr < NULL_PAGE_LIMIT {
                " (probable null-pointer dereference)"
            } else {
                ""
            };
            let _ = writeln!(out, "  Fault:    {access} at 0x{addr:016x}{hint}");
        }

        let mut regs = Vec::with_capacity(3);
        if let Some(rsp) = self.rsp {
            regs.push(format!("RSP=0x{rsp:016x}"));
        }
        if let Some(rbp) = self.rbp {
            regs.push(format!("RBP=0x{rbp:016x}"));
        }
        if let Some(tid) = self.thread_id {
            regs.push(format!("TID={tid}"));
        }
        if !regs.is_empty() {
            let _ = writeln!(out, "  Context:  {}", regs.join(" "));
        }

        if let Some(ref hint) = self.delay_load_hint {
            let clean = redact_and_sanitize_diagnostic(hint);
            if !clean.is_empty() {
                let _ = writeln!(out, "  DelayLoad: {clean}");
            }
        }

        out.trim_end().to_owned()
    }

    /// Serializes a compact, sanitized JSON object describing the fault.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(320);
        out.push('{');
        let _ = write!(
            out,
            "\"exception_code\":\"0x{:08x}\",\"exception_name\":\"{}\"",
            self.exception_code,
            escape_json_str(&self.exception_name)
        );
        if let Some(ref sig) = self.signal_name {
            let _ = write!(out, ",\"signal\":\"{}\"", escape_json_str(sig));
        }
        if let Some(ref access) = self.access_kind {
            let _ = write!(out, ",\"access_kind\":\"{}\"", escape_json_str(access));
        }
        if let Some(ref mod_name) = self.module_name {
            let _ = write!(out, ",\"module\":\"{}\"", escape_json_str(mod_name));
        }
        if let Some(base) = self.module_base {
            let _ = write!(out, ",\"module_base\":\"0x{base:016x}\"");
        }
        if let Some(rva) = self.module_rva {
            let _ = write!(out, ",\"module_rva\":\"0x{rva:x}\"");
        }
        if let Some(pf) = self.pdata_function {
            let _ = write!(
                out,
                ",\"pdata_function\":{{\"begin_rva\":\"0x{:08x}\",\"end_rva\":\"0x{:08x}\",\"unwind_info_rva\":\"0x{:08x}\"}}",
                pf.begin_rva, pf.end_rva, pf.unwind_info_rva
            );
        } else {
            out.push_str(",\"pdata_function\":null");
        }
        let _ = write!(out, ",\"rip\":\"0x{:016x}\"", self.rip);
        if let Some(rsp) = self.rsp {
            let _ = write!(out, ",\"rsp\":\"0x{rsp:016x}\"");
        }
        if let Some(rbp) = self.rbp {
            let _ = write!(out, ",\"rbp\":\"0x{rbp:016x}\"");
        }
        if let Some(addr) = self.fault_addr {
            let _ = write!(out, ",\"fault_addr\":\"0x{addr:016x}\"");
        }
        if let Some(tid) = self.thread_id {
            let _ = write!(out, ",\"thread_id\":{tid}");
        }
        if let Some(ref hint) = self.delay_load_hint {
            let _ = write!(
                out,
                ",\"delay_load_hint\":\"{}\"",
                escape_json_str(&redact_and_sanitize_diagnostic(hint))
            );
        }
        out.push('}');
        out
    }
}

/// Maps a Windows x64 exception code to its standard symbolic name.
#[must_use]
pub const fn win64_exception_name(code: u32) -> &'static str {
    match code {
        EXCEPTION_ACCESS_VIOLATION => "EXCEPTION_ACCESS_VIOLATION",
        EXCEPTION_DATATYPE_MISALIGNMENT => "EXCEPTION_DATATYPE_MISALIGNMENT",
        EXCEPTION_BREAKPOINT => "EXCEPTION_BREAKPOINT",
        EXCEPTION_SINGLE_STEP => "EXCEPTION_SINGLE_STEP",
        EXCEPTION_GUARD_PAGE => "EXCEPTION_GUARD_PAGE",
        EXCEPTION_ILLEGAL_INSTRUCTION => "EXCEPTION_ILLEGAL_INSTRUCTION",
        EXCEPTION_INT_DIVIDE_BY_ZERO => "EXCEPTION_INT_DIVIDE_BY_ZERO",
        EXCEPTION_PRIV_INSTRUCTION => "EXCEPTION_PRIV_INSTRUCTION",
        EXCEPTION_STACK_OVERFLOW => "EXCEPTION_STACK_OVERFLOW",
        _ => "UNKNOWN_EXCEPTION",
    }
}

/// Maps a Linux signal number to its symbolic name.
#[must_use]
pub const fn linux_signal_name(sig: i32) -> &'static str {
    match sig {
        4 => "SIGILL",
        5 => "SIGTRAP",
        6 => "SIGABRT",
        7 => "SIGBUS",
        8 => "SIGFPE",
        11 => "SIGSEGV",
        _ => "SIGNAL",
    }
}

/// Maps a Windows `EXCEPTION_ACCESS_VIOLATION` access code (`0`, `1`, `8`) to text.
#[must_use]
pub const fn access_kind_label(access_type: u64) -> Option<&'static str> {
    match access_type {
        0 => Some("read"),
        1 => Some("write"),
        8 => Some("execute/DEP"),
        _ => None,
    }
}

/// Deduplicated, sanitized missing-import summary grouped by DLL.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MissingImportSummary {
    pub total_raw_entries: usize,
    pub unique_entries: Vec<String>,
    pub by_dll: BTreeMap<String, Vec<String>>,
    pub delay_load_failures: Vec<String>,
}

impl MissingImportSummary {
    /// Builds a deduplicated summary from raw `dll!symbol` (or `dll!symbol (detail)`) strings.
    #[must_use]
    pub fn from_raw_entries(raw: &[String]) -> Self {
        let mut unique_set: BTreeMap<String, String> = BTreeMap::new();
        for entry in raw {
            let clean = redact_and_sanitize_diagnostic(entry).trim().to_owned();
            if clean.is_empty() {
                continue;
            }
            let key = clean.to_ascii_lowercase();
            unique_set.entry(key).or_insert(clean);
        }

        let unique_entries: Vec<String> = unique_set.into_values().collect();
        let mut by_dll: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for item in &unique_entries {
            let (dll, sym) = match item.split_once('!') {
                Some((d, s)) => (d.trim().to_ascii_lowercase(), s.trim().to_owned()),
                None => ("<unknown>".to_owned(), item.clone()),
            };
            by_dll.entry(dll).or_default().push(sym);
        }

        Self {
            total_raw_entries: raw.len(),
            unique_entries,
            by_dll,
            delay_load_failures: Vec::new(),
        }
    }

    /// Attaches deduplicated delay-load resolution failures.
    #[must_use]
    pub fn with_delay_load_failures(mut self, failures: &[String]) -> Self {
        let mut seen = BTreeSet::new();
        for entry in failures {
            let clean = redact_and_sanitize_diagnostic(entry).trim().to_owned();
            if !clean.is_empty() && seen.insert(clean.to_ascii_lowercase()) {
                self.delay_load_failures.push(clean);
            }
        }
        self
    }

    /// Returns `true` when there are no missing or failed imports.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.unique_entries.is_empty() && self.delay_load_failures.is_empty()
    }

    /// Compact single-line error message suitable for `AlError` responses.
    #[must_use]
    pub fn format_compact(&self) -> String {
        let count = self.unique_entries.len();
        let dup_note = if self.total_raw_entries > count {
            format!(" ({} total references)", self.total_raw_entries)
        } else {
            String::new()
        };
        let mut msg = format!(
            "{count} unique unresolved PE64 import(s){dup_note} across {} DLL(s): {}",
            self.by_dll.len(),
            self.unique_entries.join(", ")
        );
        if !self.delay_load_failures.is_empty() {
            let _ = write!(
                msg,
                " | delay-load failures: {}",
                self.delay_load_failures.join(", ")
            );
        }
        msg
    }

    /// Multi-line human-readable report grouped by DLL.
    #[must_use]
    pub fn format_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Unresolved imports: {} unique ({} total) across {} DLL(s)",
            self.unique_entries.len(),
            self.total_raw_entries,
            self.by_dll.len()
        );
        for (dll, syms) in &self.by_dll {
            let _ = writeln!(out, "  {dll}: {}", syms.join(", "));
        }
        if !self.delay_load_failures.is_empty() {
            let _ = writeln!(out, "Delay-load failures:");
            for failure in &self.delay_load_failures {
                let _ = writeln!(out, "  {failure}");
            }
        }
        out.trim_end().to_owned()
    }
}

/// Returns a deduplicated, case-insensitively sorted copy of `symbols` after sanitization.
#[must_use]
pub fn dedupe_sorted_symbols(symbols: &[String]) -> Vec<String> {
    MissingImportSummary::from_raw_entries(symbols).unique_entries
}

/// Returns an actionable, plain-English rejection message if `bytes` is not an AMD64 PE32+
/// executable (for example 32-bit x86 PE32, ARM64 PE, ELF, Mach-O, or ZIP archive).
#[must_use]
pub fn pe_arch_diagnostic(bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() {
        return Some(
            "file is empty (0 bytes); expected a 64-bit x86-64 (AMD64) PE32+ executable".to_owned(),
        );
    }
    if bytes.starts_with(b"\x7fELF") {
        return Some(
            "binary is a Linux ELF executable, not a Windows 64-bit x86-64 (AMD64) PE32+ file"
                .to_owned(),
        );
    }
    if bytes.len() >= 4 {
        let m4 = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if matches!(m4, 0xFEED_FACE | 0xFEED_FACF | 0xCEFA_EDFE | 0xCFFA_EDFE) {
            return Some(
                "binary is a macOS Mach-O executable, not a Windows 64-bit x86-64 (AMD64) PE32+ file"
                    .to_owned(),
            );
        }
        if bytes.starts_with(b"PK\x03\x04") {
            return Some(
                "file is a ZIP archive, not a Windows 64-bit x86-64 (AMD64) PE32+ executable"
                    .to_owned(),
            );
        }
    }

    if bytes.len() < 64 {
        return None;
    }
    let dos_magic = u16::from_le_bytes([bytes[0], bytes[1]]);
    if dos_magic != IMAGE_DOS_SIGNATURE {
        return Some(format!(
            "unsupported executable format (DOS signature 0x{dos_magic:04x}, expected MZ 0x5a4d)"
        ));
    }
    let nt_off = u32::from_le_bytes([bytes[0x3C], bytes[0x3D], bytes[0x3E], bytes[0x3F]]) as usize;
    let nt_end = nt_off.checked_add(24)?;
    if nt_end > bytes.len() {
        return None;
    }
    let nt_sig = u32::from_le_bytes([
        bytes[nt_off],
        bytes[nt_off + 1],
        bytes[nt_off + 2],
        bytes[nt_off + 3],
    ]);
    if nt_sig != IMAGE_NT_SIGNATURE {
        return Some(format!(
            "unsupported executable format (NT signature 0x{nt_sig:08x}, expected PE\\0\\0)"
        ));
    }

    let coff_off = nt_off + 4;
    let machine = u16::from_le_bytes([bytes[coff_off], bytes[coff_off + 1]]);
    let opt_size = u16::from_le_bytes([bytes[coff_off + 16], bytes[coff_off + 17]]) as usize;
    let opt_off = coff_off + 20;
    let opt_magic = if opt_size >= 2 && opt_off.checked_add(2).is_some_and(|e| e <= bytes.len()) {
        Some(u16::from_le_bytes([bytes[opt_off], bytes[opt_off + 1]]))
    } else {
        None
    };

    match machine {
        IMAGE_FILE_MACHINE_I386 => {
            let magic_note = match opt_magic {
                Some(IMAGE_NT_OPTIONAL_HDR32_MAGIC) => " (PE32 optional header 0x010b)",
                Some(_) => "",
                None => "",
            };
            Some(format!(
                "unsupported PE architecture: 32-bit x86 / i386 (machine 0x{machine:04x}){magic_note}; AnotherLayer requires 64-bit x86-64 / AMD64 (PE32+, machine 0x8664)"
            ))
        }
        IMAGE_FILE_MACHINE_ARM64 => Some(format!(
            "unsupported PE architecture: ARM64 / AArch64 (machine 0x{machine:04x}); AnotherLayer requires 64-bit x86-64 / AMD64 (PE32+, machine 0x8664)"
        )),
        IMAGE_FILE_MACHINE_ARM | IMAGE_FILE_MACHINE_ARMNT => Some(format!(
            "unsupported PE architecture: 32-bit ARM (machine 0x{machine:04x}); AnotherLayer requires 64-bit x86-64 / AMD64 (PE32+, machine 0x8664)"
        )),
        IMAGE_FILE_MACHINE_IA64 => Some(format!(
            "unsupported PE architecture: IA-64 / Itanium (machine 0x{machine:04x}); AnotherLayer requires 64-bit x86-64 / AMD64 (PE32+, machine 0x8664)"
        )),
        IMAGE_FILE_MACHINE_AMD64 => {
            if let Some(m) = opt_magic {
                if m != IMAGE_NT_OPTIONAL_HDR64_MAGIC {
                    return Some(format!(
                        "unsupported PE optional header magic 0x{m:04x} for AMD64 binary (expected PE32+ 0x020b)"
                    ));
                }
            }
            None
        }
        other => Some(format!(
            "unsupported PE architecture: unknown COFF machine 0x{other:04x}; AnotherLayer requires 64-bit x86-64 / AMD64 (PE32+, machine 0x8664)"
        )),
    }
}

/// Sanitizes diagnostic text to remove host user paths and redact common secret `KEY=VALUE` pairs.
#[must_use]
pub fn redact_and_sanitize_diagnostic(input: &str) -> String {
    let base = sanitize_crash_text(input);
    redact_secret_assignments(&base)
}

fn redact_secret_assignments(input: &str) -> String {
    const SECRET_KEYS: &[&str] = &[
        "TOKEN",
        "SECRET",
        "PASSWORD",
        "PASSWD",
        "API_KEY",
        "APIKEY",
        "ACCESS_KEY",
        "PRIVATE_KEY",
        "AUTHORIZATION",
    ];
    let mut out = String::with_capacity(input.len());
    let mut token_start: Option<usize> = None;
    let is_sep = |ch: char| ch.is_whitespace() || matches!(ch, '&' | ';');

    let flush_token = |tok: &str, dst: &mut String| {
        if let Some((lhs, rhs)) = tok.split_once('=') {
            let key_upper = lhs
                .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .to_ascii_uppercase();
            let looks_secret = SECRET_KEYS.iter().any(|k| key_upper.contains(k));
            if looks_secret && !rhs.is_empty() {
                let _ = write!(dst, "{lhs}=[REDACTED]");
                return;
            }
        }
        dst.push_str(tok);
    };

    for (idx, ch) in input.char_indices() {
        if is_sep(ch) {
            if let Some(start) = token_start.take() {
                flush_token(&input[start..idx], &mut out);
            }
            out.push(ch);
        } else if token_start.is_none() {
            token_start = Some(idx);
        }
    }
    if let Some(start) = token_start {
        flush_token(&input[start..], &mut out);
    }
    out
}

/// Maximum CLI path length in bytes (matching Win32 extended path limit).
const MAX_CLI_PATH_BYTES: usize = 32_767;

/// Validates a CLI path argument: rejects empty, whitespace-only, leading `-`, interior NUL,
/// ASCII control characters, or paths exceeding `MAX_CLI_PATH_BYTES`.
pub fn validate_cli_path(flag: &str, raw: &str) -> Result<PathBuf, String> {
    if raw.trim().is_empty() {
        return Err(format!("{flag} requires a non-empty path"));
    }
    if raw.len() > MAX_CLI_PATH_BYTES {
        return Err(format!(
            "{flag} path length {} exceeds maximum allowed ({MAX_CLI_PATH_BYTES} bytes)",
            raw.len()
        ));
    }
    if raw.contains('\0') {
        return Err(format!("{flag} path contains an invalid NUL byte"));
    }
    if raw.chars().any(char::is_control) {
        return Err(format!("{flag} path contains invalid control characters"));
    }
    if raw.trim_start().starts_with('-') {
        return Err(format!(
            "{flag} expected a path, got `{}`",
            sanitize_label(raw)
        ));
    }
    Ok(PathBuf::from(raw))
}

/// Returns `true` when `path` contains a `..` parent-directory traversal component
/// under either POSIX (`/`) or Windows (`\`) path separators.
#[must_use]
pub fn path_has_parent_traversal(path: &Path) -> bool {
    if path.components().any(|component| {
        matches!(component, Component::ParentDir)
            || matches!(component, Component::Normal(seg) if seg == "..")
    }) {
        return true;
    }
    path.to_string_lossy()
        .split(['/', '\\'])
        .any(|seg| seg == "..")
}

/// Maximum CLI plugin identifier length in bytes.
const MAX_PLUGIN_ID_BYTES: usize = 128;

/// Validates a CLI `--plugin-info <id>` argument, blocking traversal and path separators.
pub fn validate_plugin_id_arg(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--plugin-info requires a non-empty plugin id".to_owned());
    }
    if raw.len() > MAX_PLUGIN_ID_BYTES {
        return Err(format!(
            "--plugin-info plugin id length {} exceeds maximum allowed ({MAX_PLUGIN_ID_BYTES} bytes)",
            raw.len()
        ));
    }
    if trimmed.starts_with('-') {
        return Err(format!(
            "--plugin-info expected a plugin id, got `{}`",
            sanitize_label(raw)
        ));
    }
    if trimmed == "."
        || raw.contains('\0')
        || raw.chars().any(char::is_control)
        || raw.contains('/')
        || raw.contains('\\')
        || raw.contains(':')
        || raw.contains("..")
        || raw.chars().any(char::is_whitespace)
    {
        return Err(format!(
            "--plugin-info rejected invalid plugin id `{}` (must not contain path separators, '..', ':', whitespace, or control chars)",
            sanitize_label(raw)
        ));
    }
    Ok(raw.to_owned())
}

fn escape_json_str(s: &str) -> String {
    let clean = redact_and_sanitize_diagnostic(s);
    let mut out = String::with_capacity(clean.len() + 8);
    for ch in clean.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_pe_stub(machine: u16, opt_magic: u16) -> Vec<u8> {
        let mut buf = vec![0u8; 0x100];
        buf[0..2].copy_from_slice(&IMAGE_DOS_SIGNATURE.to_le_bytes());
        buf[0x3C..0x40].copy_from_slice(&0x40u32.to_le_bytes());
        buf[0x40..0x44].copy_from_slice(&IMAGE_NT_SIGNATURE.to_le_bytes());
        buf[0x44..0x46].copy_from_slice(&machine.to_le_bytes());
        buf[0x44 + 16..0x44 + 18].copy_from_slice(&240u16.to_le_bytes());
        let opt = 0x44 + 20;
        buf[opt..opt + 2].copy_from_slice(&opt_magic.to_le_bytes());
        buf
    }

    #[test]
    fn pe_arch_diagnostic_explains_non_amd64_and_non_pe_inputs() {
        let x86 = minimal_pe_stub(IMAGE_FILE_MACHINE_I386, IMAGE_NT_OPTIONAL_HDR32_MAGIC);
        let msg = pe_arch_diagnostic(&x86).unwrap();
        assert!(msg.contains("32-bit x86"));
        assert!(msg.contains("0x014c"));
        assert!(msg.contains("0x010b"));

        let arm64 = minimal_pe_stub(IMAGE_FILE_MACHINE_ARM64, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        let msg = pe_arch_diagnostic(&arm64).unwrap();
        assert!(msg.contains("ARM64"));
        assert!(msg.contains("0xaa64"));

        let arm32 = minimal_pe_stub(IMAGE_FILE_MACHINE_ARMNT, IMAGE_NT_OPTIONAL_HDR32_MAGIC);
        assert!(pe_arch_diagnostic(&arm32).unwrap().contains("32-bit ARM"));

        let ia64 = minimal_pe_stub(IMAGE_FILE_MACHINE_IA64, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        assert!(pe_arch_diagnostic(&ia64).unwrap().contains("IA-64"));

        let bad_magic = minimal_pe_stub(IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR32_MAGIC);
        assert!(pe_arch_diagnostic(&bad_magic).unwrap().contains("0x010b"));

        let valid_amd64 = minimal_pe_stub(IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        assert!(pe_arch_diagnostic(&valid_amd64).is_none());

        assert!(pe_arch_diagnostic(b"\x7fELF\x02\x01")
            .unwrap()
            .contains("ELF"));
        assert!(pe_arch_diagnostic(b"PK\x03\x04test")
            .unwrap()
            .contains("ZIP"));
        assert!(pe_arch_diagnostic(&[]).unwrap().contains("empty"));
    }

    #[test]
    fn missing_import_summary_deduplicates_and_groups_by_dll() {
        let raw = vec![
            "KERNEL32.dll!MissingA".to_owned(),
            "kernel32.dll!MissingA".to_owned(),
            "d3d12.dll!MissingB".to_owned(),
            "kernel32.dll!MissingC".to_owned(),
        ];
        let summary = MissingImportSummary::from_raw_entries(&raw).with_delay_load_failures(&[
            "winhttp.dll!WinHttpOpen (ERROR_MOD_NOT_FOUND)".to_owned(),
            "winhttp.dll!WinHttpOpen (ERROR_MOD_NOT_FOUND)".to_owned(),
        ]);
        assert_eq!(summary.total_raw_entries, 4);
        assert_eq!(summary.unique_entries.len(), 3);
        assert_eq!(summary.by_dll.len(), 2);
        assert_eq!(summary.delay_load_failures.len(), 1);

        let text = summary.format_text();
        assert!(text.contains("3 unique (4 total) across 2 DLL(s)"));
        assert!(text.contains("d3d12.dll: MissingB"));
        assert!(text.contains("kernel32.dll: MissingA, MissingC"));
        assert!(text.contains("Delay-load failures:"));
        assert!(!text.contains('\u{2014}'));
    }

    #[test]
    fn guest_fault_diagnostic_formats_pdata_and_redacts_secrets() {
        let diag = GuestFaultDiagnostic {
            exception_code: EXCEPTION_ACCESS_VIOLATION,
            exception_name: win64_exception_name(EXCEPTION_ACCESS_VIOLATION).to_owned(),
            signal_name: Some(linux_signal_name(11).to_owned()),
            access_kind: access_kind_label(0).map(str::to_owned),
            module_name: Some("sample.exe".to_owned()),
            module_base: Some(0x0000_0001_4000_0000),
            module_rva: Some(0x1234),
            pdata_function: Some(PdataFunctionRange {
                begin_rva: 0x1200,
                end_rva: 0x1280,
                unwind_info_rva: 0x3400,
            }),
            rip: 0x0000_0001_4000_1234,
            rsp: Some(0x0000_7FFF_0000_FF00),
            rbp: Some(0x0000_7FFF_0000_FF40),
            fault_addr: Some(0x0000_0000_0000_0010),
            thread_id: Some(42),
            delay_load_hint: Some("API_TOKEN=supersecret123 missing.dll!Foo".to_owned()),
        };

        let text = diag.format_text();
        assert!(text.contains("EXCEPTION_ACCESS_VIOLATION (0xc0000005) via SIGSEGV"));
        assert!(text.contains("sample.exe+0x1234"));
        assert!(text.contains("[0x00001200..0x00001280) unwind_info=0x00003400"));
        assert!(text.contains("probable null-pointer dereference"));
        assert!(text.contains("API_TOKEN=[REDACTED]"));
        assert!(!text.contains("supersecret123"));
        assert!(!text.contains('\u{2014}'));

        let json = diag.to_json();
        assert!(json.contains("\"module\":\"sample.exe\""));
        assert!(json.contains("\"begin_rva\":\"0x00001200\""));
        assert!(!json.contains("supersecret123"));
    }

    #[test]
    fn cli_path_and_plugin_id_validation_reject_bad_inputs() {
        assert!(validate_cli_path("--exec", "").is_err());
        assert!(validate_cli_path("--exec", "   ").is_err());
        assert!(validate_cli_path("--exec", "app\0.exe").is_err());
        assert!(validate_cli_path("--exec", "--other").is_err());
        assert_eq!(
            validate_cli_path("--exec", "demo.exe").unwrap(),
            PathBuf::from("demo.exe")
        );

        assert!(path_has_parent_traversal(Path::new("../plugins")));
        assert!(path_has_parent_traversal(Path::new("a/../b")));
        assert!(!path_has_parent_traversal(Path::new("./plugins")));

        assert!(validate_plugin_id_arg("").is_err());
        assert!(validate_plugin_id_arg("  ").is_err());
        assert!(validate_plugin_id_arg("../escape").is_err());
        assert!(validate_plugin_id_arg("foo/bar").is_err());
        assert!(validate_plugin_id_arg(r"foo\bar").is_err());
        assert!(validate_plugin_id_arg("foo bar").is_err());
        assert!(validate_plugin_id_arg("foo\0bar").is_err());
        assert!(validate_plugin_id_arg("-flag").is_err());
        assert_eq!(
            validate_plugin_id_arg("sample-telemetry").unwrap(),
            "sample-telemetry"
        );
    }
}
