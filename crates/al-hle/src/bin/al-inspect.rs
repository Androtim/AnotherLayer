//! Independent read-only PE32+ (PE64) static inspection, `.pdata` AMD-ISA audit,
//! Win64/GDK HLE import coverage, and optional export/debug/resource/load-config/
//! delay-import CLI (`al-inspect`).
//!
//! Reads a local PE64 binary strictly read-only, inspects headers, imports, `.reloc`,
//! static `.tls`, `.pdata` runtime functions, AMD-specific instructions
//! (`clzero`, `extrq`, `insertq`, `monitorx`, `mwaitx`), HLE import coverage,
//! and (when requested via `--exports`, `--debug`, `--resources`, `--load-config`,
//! `--delay-imports`, or `--all-pe`) exports/forwarders, sanitized CodeView `RSDS`
//! debug metadata, `.rsrc` version/manifest resources, Load Configuration metadata,
//! and delay-load import tables. Optionally exports sanitized JSON / JSONL /
//! OrviaKnowledge v0.1 telemetry without leaking local file paths.

use al_core::{sanitize_label, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::audit_imports;
use al_loader::debug_exports::{parse_debug_directory, parse_export_directory, ExportTarget};
use al_loader::delay_imports::parse_delay_imports as parse_delay_import_directory;
use al_loader::load_config::{
    parse_load_config, GuardFlags, LoadConfig64, DEFAULT_SECURITY_COOKIE_64,
};
use al_loader::resources::{
    extract_manifest_utf8_in_pe, extract_version_info_in_pe, find_resource_in_pe,
    list_resources_in_pe, resource_directory, ResourceDataEntry, ResourceEntry, ResourceId,
    CREATEPROCESS_MANIFEST_RESOURCE_ID, ISOLATIONAWARE_MANIFEST_RESOURCE_ID,
    ISOLATIONAWARE_NOSTATICIMPORT_MANIFEST_RESOURCE_ID, LANG_NEUTRAL, RT_ACCELERATOR, RT_ANICURSOR,
    RT_ANIICON, RT_BITMAP, RT_CURSOR, RT_DIALOG, RT_DLGINCLUDE, RT_FONT, RT_FONTDIR,
    RT_GROUP_CURSOR, RT_GROUP_ICON, RT_HTML, RT_ICON, RT_MANIFEST, RT_MENU, RT_MESSAGETABLE,
    RT_PLUGPLAY, RT_RCDATA, RT_STRING, RT_VERSION, RT_VXD,
};
use al_loader::{
    parse_base_relocations, parse_static_tls, rewrite_amd_isa_in_mapped_image, scan_pdata_amd_isa,
    ImportSymbol, Pe64Image,
};
use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

const MAX_PRINTED_EXPORTS: usize = 32;
const MAX_PRINTED_RESOURCE_TYPES: usize = 24;
const MAX_PRINTED_DELAY_DLLS: usize = 32;
const MAX_PRINTED_DELAY_SYMBOLS: usize = 5;
const MAX_DISPLAY_TEXT_CHARS: usize = 256;
const MAX_INSPECT_FILE_BYTES: u64 = 512 * 1024 * 1024;

const USAGE: &str = "Usage: al-inspect <pe64-file> [--exports] [--debug] [--resources] [--load-config] [--delay-imports] [--all-pe] [--json <summary.json>] [--jsonl <flight_log.jsonl>] [--orvia <record.json>]";

const GUARD_FLAG_NAMES: &[(u32, &str)] = &[
    (GuardFlags::CF_INSTRUMENTED, "CF_INSTRUMENTED"),
    (GuardFlags::CFW_INSTRUMENTED, "CFW_INSTRUMENTED"),
    (
        GuardFlags::CF_FUNCTION_TABLE_PRESENT,
        "CF_FUNCTION_TABLE_PRESENT",
    ),
    (GuardFlags::SECURITY_COOKIE_UNUSED, "SECURITY_COOKIE_UNUSED"),
    (GuardFlags::PROTECT_DELAYLOAD_IAT, "PROTECT_DELAYLOAD_IAT"),
    (
        GuardFlags::DELAYLOAD_IAT_IN_ITS_OWN_SECTION,
        "DELAYLOAD_IAT_IN_ITS_OWN_SECTION",
    ),
    (
        GuardFlags::CF_EXPORT_SUPPRESSION_INFO_PRESENT,
        "CF_EXPORT_SUPPRESSION_INFO_PRESENT",
    ),
    (
        GuardFlags::CF_ENABLE_EXPORT_SUPPRESSION,
        "CF_ENABLE_EXPORT_SUPPRESSION",
    ),
    (
        GuardFlags::CF_LONGJUMP_TABLE_PRESENT,
        "CF_LONGJUMP_TABLE_PRESENT",
    ),
    (GuardFlags::RF_INSTRUMENTED, "RF_INSTRUMENTED"),
    (GuardFlags::RF_ENABLE, "RF_ENABLE"),
    (GuardFlags::RF_STRICT, "RF_STRICT"),
    (GuardFlags::RETPOLINE_PRESENT, "RETPOLINE_PRESENT"),
    (
        GuardFlags::EH_CONTINUATION_TABLE_PRESENT,
        "EH_CONTINUATION_TABLE_PRESENT",
    ),
    (GuardFlags::XFG_ENABLED, "XFG_ENABLED"),
];

const RESOURCE_TYPE_LABELS: &[(u32, &str)] = &[
    (RT_CURSOR, "RT_CURSOR"),
    (RT_BITMAP, "RT_BITMAP"),
    (RT_ICON, "RT_ICON"),
    (RT_MENU, "RT_MENU"),
    (RT_DIALOG, "RT_DIALOG"),
    (RT_STRING, "RT_STRING"),
    (RT_FONTDIR, "RT_FONTDIR"),
    (RT_FONT, "RT_FONT"),
    (RT_ACCELERATOR, "RT_ACCELERATOR"),
    (RT_RCDATA, "RT_RCDATA"),
    (RT_MESSAGETABLE, "RT_MESSAGETABLE"),
    (RT_GROUP_CURSOR, "RT_GROUP_CURSOR"),
    (RT_GROUP_ICON, "RT_GROUP_ICON"),
    (RT_VERSION, "RT_VERSION"),
    (RT_DLGINCLUDE, "RT_DLGINCLUDE"),
    (RT_PLUGPLAY, "RT_PLUGPLAY"),
    (RT_VXD, "RT_VXD"),
    (RT_ANICURSOR, "RT_ANICURSOR"),
    (RT_ANIICON, "RT_ANIICON"),
    (RT_HTML, "RT_HTML"),
    (RT_MANIFEST, "RT_MANIFEST"),
];

#[derive(Debug, Clone, PartialEq, Eq)]
struct CliOptions {
    input_path: PathBuf,
    json_out: Option<PathBuf>,
    jsonl_out: Option<PathBuf>,
    orvia_out: Option<PathBuf>,
    show_exports: bool,
    show_debug: bool,
    show_resources: bool,
    show_load_config: bool,
    show_delay_imports: bool,
}

fn validate_output_path_arg(flag: &str, value: &str) -> Result<PathBuf, String> {
    if value.trim().is_empty() || value.starts_with('-') || value.contains('\0') {
        return Err(format!("{flag} requires a valid output path"));
    }
    Ok(PathBuf::from(value))
}

fn sanitize_display_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_DISPLAY_TEXT_CHARS));
    for ch in raw.chars() {
        if ch.is_control() {
            continue;
        }
        if out.chars().count() >= MAX_DISPLAY_TEXT_CHARS {
            break;
        }
        out.push(ch);
    }
    out
}

fn sanitize_name_label(raw: &str) -> String {
    let base = sanitize_label(raw);
    let cleaned = sanitize_display_text(&base);
    if cleaned.trim().is_empty() {
        "unnamed".to_owned()
    } else {
        cleaned
    }
}

fn parse_args() -> Result<CliOptions, String> {
    parse_args_from(env::args().skip(1))
}

fn parse_args_from<I, S>(iter: I) -> Result<CliOptions, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let args: Vec<String> = iter.into_iter().map(Into::into).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        return Err(USAGE.to_owned());
    }

    let mut input_path: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut jsonl_out: Option<PathBuf> = None;
    let mut orvia_out: Option<PathBuf> = None;
    let mut show_exports = false;
    let mut show_debug = false;
    let mut show_resources = false;
    let mut show_load_config = false;
    let mut show_delay_imports = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--exports" => show_exports = true,
            "--debug" => show_debug = true,
            "--resources" => show_resources = true,
            "--load-config" => show_load_config = true,
            "--delay-imports" => show_delay_imports = true,
            "--all-pe" => {
                show_exports = true;
                show_debug = true;
                show_resources = true;
                show_load_config = true;
                show_delay_imports = true;
            }
            "--json" => {
                if json_out.is_some() {
                    return Err("duplicate --json option".to_owned());
                }
                i += 1;
                let p = args.get(i).ok_or("--json requires an output path")?;
                json_out = Some(validate_output_path_arg("--json", p)?);
            }
            "--jsonl" => {
                if jsonl_out.is_some() {
                    return Err("duplicate --jsonl option".to_owned());
                }
                i += 1;
                let p = args.get(i).ok_or("--jsonl requires an output path")?;
                jsonl_out = Some(validate_output_path_arg("--jsonl", p)?);
            }
            "--orvia" => {
                if orvia_out.is_some() {
                    return Err("duplicate --orvia option".to_owned());
                }
                i += 1;
                let p = args.get(i).ok_or("--orvia requires an output path")?;
                orvia_out = Some(validate_output_path_arg("--orvia", p)?);
            }
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option `{arg}`"));
            }
            path_arg => {
                if path_arg.trim().is_empty() || path_arg.contains('\0') {
                    return Err("invalid input PE64 file path".to_owned());
                }
                if input_path.is_some() {
                    return Err("only one input PE64 path may be specified".to_owned());
                }
                input_path = Some(PathBuf::from(path_arg));
            }
        }
        i += 1;
    }

    let input_path = input_path.ok_or("missing input PE64 file path")?;
    Ok(CliOptions {
        input_path,
        json_out,
        jsonl_out,
        orvia_out,
        show_exports,
        show_debug,
        show_resources,
        show_load_config,
        show_delay_imports,
    })
}

fn format_resource_type(res_type: &ResourceId) -> String {
    match res_type {
        ResourceId::Id(id) => RESOURCE_TYPE_LABELS
            .iter()
            .find_map(|(known_id, label)| (*known_id == *id).then(|| format!("{label} (#{id})")))
            .unwrap_or_else(|| format!("#{id}")),
        ResourceId::Name(name) => {
            let cleaned = sanitize_display_text(name);
            if cleaned.is_empty() {
                "<unnamed>".to_owned()
            } else {
                cleaned
            }
        }
    }
}

fn append_exports_report(out: &mut String, bytes: &[u8], pe: &Pe64Image) -> Result<(), String> {
    let dir = parse_export_directory(bytes, pe)
        .map_err(|err| format!("al-inspect: export directory parse error: {err}"))?;
    let Some(dir) = dir else {
        let _ = writeln!(out, "  Exports: none");
        return Ok(());
    };

    let dll_label = if dir.dll_name.is_empty() {
        "<unnamed>".to_owned()
    } else {
        sanitize_name_label(&dir.dll_name)
    };
    let forwarded_count = dir.forwarded_entries().count();
    let _ = writeln!(
        out,
        "  Exports ({dll_label}): count={} (slots={}, named={})  ordinal_base={}  forwarded={forwarded_count}",
        dir.entries.len(),
        dir.number_of_functions,
        dir.number_of_names,
        dir.ordinal_base,
    );

    for entry in dir.entries.iter().take(MAX_PRINTED_EXPORTS) {
        let name_desc = match &entry.name {
            Some(name) if entry.aliases.is_empty() => sanitize_display_text(name),
            Some(name) => {
                let safe_aliases: Vec<String> = entry
                    .aliases
                    .iter()
                    .map(|a| sanitize_display_text(a))
                    .collect();
                format!(
                    "{} (aliases: {})",
                    sanitize_display_text(name),
                    safe_aliases.join(", ")
                )
            }
            None => "<ordinal-only>".to_owned(),
        };
        let target_desc = match &entry.target {
            ExportTarget::LocalRva(rva) => format!("rva=0x{rva:08x}"),
            ExportTarget::Forwarded { dll, symbol } => {
                format!(
                    "-> {}.{}",
                    sanitize_name_label(dll),
                    sanitize_display_text(&symbol.to_string())
                )
            }
        };
        let _ = writeln!(out, "    #{} {name_desc} [{target_desc}]", entry.ordinal);
    }

    if dir.entries.len() > MAX_PRINTED_EXPORTS {
        let _ = writeln!(
            out,
            "    ... ({} more export(s) omitted; showing first {MAX_PRINTED_EXPORTS})",
            dir.entries.len() - MAX_PRINTED_EXPORTS
        );
    }

    Ok(())
}

fn append_debug_report(out: &mut String, bytes: &[u8], pe: &Pe64Image) -> Result<(), String> {
    let entries = parse_debug_directory(bytes, pe)
        .map_err(|err| format!("al-inspect: debug directory parse error: {err}"))?;
    if entries.is_empty() {
        let _ = writeln!(out, "  Debug Directory: none");
        return Ok(());
    }

    let type_list = entries
        .iter()
        .map(|entry| entry.debug_type.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let _ = writeln!(
        out,
        "  Debug Directory: {} entries (types: {type_list})",
        entries.len()
    );

    let mut saw_codeview = false;
    for entry in &entries {
        if let Some(rsds) = &entry.codeview {
            saw_codeview = true;
            // Privacy boundary: always print `telemetry_pdb_name()` (stripped basename), never `pdb_path`.
            let pdb_name = sanitize_display_text(rsds.telemetry_pdb_name());
            let pdb_label = if pdb_name.is_empty() {
                "<empty>"
            } else {
                pdb_name.as_str()
            };
            let _ = writeln!(
                out,
                "    CodeView RSDS: guid={}  age={}  pdb={pdb_label}  symkey={}",
                rsds.guid_string, rsds.age, rsds.symbol_server_key
            );
        }
        if let Some(flags) = entry.ex_dll_characteristics {
            let _ = writeln!(out, "    ExDllCharacteristics: 0x{flags:08x}");
        }
    }

    if !saw_codeview {
        let _ = writeln!(out, "    CodeView RSDS: none");
    }

    Ok(())
}

fn find_primary_manifest_entry(
    bytes: &[u8],
    pe: &Pe64Image,
    entries: &[ResourceEntry],
) -> Result<Option<(ResourceId, ResourceDataEntry)>, al_core::AlError> {
    for id in [
        CREATEPROCESS_MANIFEST_RESOURCE_ID,
        ISOLATIONAWARE_MANIFEST_RESOURCE_ID,
        ISOLATIONAWARE_NOSTATICIMPORT_MANIFEST_RESOURCE_ID,
    ] {
        if let Some(data) = find_resource_in_pe(bytes, pe, RT_MANIFEST, id, LANG_NEUTRAL)? {
            return Ok(Some((ResourceId::Id(id), data)));
        }
    }
    if let Some(first) = entries
        .iter()
        .find(|entry| entry.res_type == ResourceId::Id(RT_MANIFEST))
    {
        if let Some(data) =
            find_resource_in_pe(bytes, pe, RT_MANIFEST, first.res_name.clone(), LANG_NEUTRAL)?
        {
            return Ok(Some((first.res_name.clone(), data)));
        }
    }
    Ok(None)
}

fn append_resources_report(out: &mut String, bytes: &[u8], pe: &Pe64Image) -> Result<(), String> {
    if resource_directory(pe).is_none() {
        let _ = writeln!(out, "  Resources: none");
        return Ok(());
    }

    let entries = list_resources_in_pe(bytes, pe)
        .map_err(|err| format!("al-inspect: .rsrc parse error: {err}"))?;
    let mut type_counts: BTreeMap<ResourceId, usize> = BTreeMap::new();
    for entry in &entries {
        *type_counts.entry(entry.res_type.clone()).or_insert(0) += 1;
    }

    if type_counts.is_empty() {
        let _ = writeln!(out, "  Resources: 0 entries (0 types)");
    } else {
        let mut type_parts: Vec<String> = type_counts
            .iter()
            .take(MAX_PRINTED_RESOURCE_TYPES)
            .map(|(res_type, count)| format!("{}: {count}", format_resource_type(res_type)))
            .collect();
        if type_counts.len() > MAX_PRINTED_RESOURCE_TYPES {
            type_parts.push(format!(
                "... (+{} more types)",
                type_counts.len() - MAX_PRINTED_RESOURCE_TYPES
            ));
        }
        let _ = writeln!(
            out,
            "  Resources: {} entries ({} types: {})",
            entries.len(),
            type_counts.len(),
            type_parts.join(", ")
        );
    }

    match extract_version_info_in_pe(bytes, pe)
        .map_err(|err| format!("al-inspect: resource version parse error: {err}"))?
    {
        Some(ver) => {
            let _ = writeln!(
                out,
                "    VS_FIXEDFILEINFO: file_version={}  product_version={}  flags=0x{:08x}  os=0x{:08x}  type=0x{:08x}",
                ver.file_version_string(),
                ver.product_version_string(),
                ver.effective_file_flags(),
                ver.file_os,
                ver.file_type
            );
        }
        None => {
            let _ = writeln!(out, "    VS_FIXEDFILEINFO: none");
        }
    }

    match extract_manifest_utf8_in_pe(bytes, pe)
        .map_err(|err| format!("al-inspect: resource manifest parse error: {err}"))?
    {
        Some(manifest) => {
            let primary = find_primary_manifest_entry(bytes, pe, &entries)
                .map_err(|err| format!("al-inspect: resource manifest lookup error: {err}"))?;
            match primary {
                Some((res_id, data)) if data.size as usize == manifest.len() => {
                    let _ = writeln!(
                        out,
                        "    Manifest (RT_MANIFEST): present (id={res_id}, lang=0x{:04x}, {} bytes)",
                        data.language, data.size
                    );
                }
                Some((res_id, data)) => {
                    let _ = writeln!(
                        out,
                        "    Manifest (RT_MANIFEST): present (id={res_id}, lang=0x{:04x}, {} bytes raw, {} bytes utf8)",
                        data.language,
                        data.size,
                        manifest.len()
                    );
                }
                None => {
                    let _ = writeln!(
                        out,
                        "    Manifest (RT_MANIFEST): present ({} bytes)",
                        manifest.len()
                    );
                }
            }
        }
        None => {
            let _ = writeln!(out, "    Manifest (RT_MANIFEST): none");
        }
    }

    Ok(())
}

fn format_guard_flags(flags: GuardFlags) -> String {
    let mut parts: Vec<String> = GUARD_FLAG_NAMES
        .iter()
        .filter(|&&(mask, _)| flags.contains(mask))
        .map(|&(_, label)| label.to_owned())
        .collect();
    let extra_stride = (flags.raw() & GuardFlags::CF_FUNCTION_TABLE_SIZE_MASK)
        >> GuardFlags::CF_FUNCTION_TABLE_SIZE_SHIFT;
    if extra_stride != 0 {
        parts.push(format!("CF_FUNCTION_TABLE_EXTRA={extra_stride}"));
    }
    if parts.is_empty() {
        format!("0x{:08x} (none)", flags.raw())
    } else {
        format!("0x{:08x} ({})", flags.raw(), parts.join(" | "))
    }
}

fn format_security_cookie(bytes: &[u8], pe: &Pe64Image, lc: &LoadConfig64) -> String {
    match lc.security_cookie {
        None => "none".to_owned(),
        Some(0) => "0x0000000000000000 (unused)".to_owned(),
        Some(va) if !lc.uses_security_cookie() => format!("0x{va:016x} (unused)"),
        Some(va) if va == DEFAULT_SECURITY_COOKIE_64 => format!("0x{va:016x} (default)"),
        Some(va) => {
            let slot_value = lc
                .security_cookie_rva(pe.optional.image_base)
                .and_then(|rva| u32::try_from(rva).ok())
                .and_then(|rva| pe.rva_to_file_offset(rva))
                .and_then(|off| off.checked_add(8).and_then(|end| bytes.get(off..end)))
                .and_then(|slice| slice.try_into().ok())
                .map(u64::from_le_bytes);
            match slot_value {
                Some(val) if val == DEFAULT_SECURITY_COOKIE_64 => {
                    format!("0x{va:016x} (default=0x{val:016x})")
                }
                Some(0) => format!("0x{va:016x} (slot=0x0, unused)"),
                _ => format!("0x{va:016x}"),
            }
        }
    }
}

fn append_load_config_report(out: &mut String, bytes: &[u8], pe: &Pe64Image) -> Result<(), String> {
    let lc = parse_load_config(pe, bytes)
        .map_err(|err| format!("al-inspect: load config parse error: {err}"))?;
    let Some(lc) = lc else {
        let _ = writeln!(out, "  LoadConfig: none");
        return Ok(());
    };

    let cookie_desc = format_security_cookie(bytes, pe, &lc);
    let guard_flags_desc = lc
        .parsed_guard_flags()
        .map_or_else(|| "none".to_owned(), format_guard_flags);
    let cf_count_desc = lc
        .guard_cf_function_count
        .map_or_else(|| "none".to_owned(), |c| c.to_string());
    let dep_load_desc = lc
        .dependent_load_flags
        .map_or_else(|| "none".to_owned(), |f| format!("0x{f:04x}"));
    let se_count_desc = lc
        .se_handler_count
        .map_or_else(|| "none".to_owned(), |c| c.to_string());

    let _ = writeln!(
        out,
        "  LoadConfig: size={}  security_cookie={cookie_desc}  dependent_load_flags={dep_load_desc}  se_handler_count={se_count_desc}",
        lc.size
    );
    let _ = writeln!(
        out,
        "    Guard: guard_flags={guard_flags_desc}  guard_cf_function_count={cf_count_desc}"
    );

    Ok(())
}

fn format_import_symbol(symbol: &ImportSymbol) -> String {
    match symbol {
        ImportSymbol::ByName { name, .. } => sanitize_display_text(name),
        ImportSymbol::ByOrdinal(ordinal) => format!("#{ordinal}"),
    }
}

fn append_delay_imports_report(
    out: &mut String,
    bytes: &[u8],
    pe: &Pe64Image,
) -> Result<(), String> {
    let descriptors = parse_delay_import_directory(pe, bytes)
        .map_err(|err| format!("al-inspect: delay-import parse error: {err}"))?;
    if descriptors.is_empty() {
        let _ = writeln!(out, "  Delay Imports: none");
        return Ok(());
    }

    let total_symbols: usize = descriptors
        .iter()
        .fold(0usize, |acc, d| acc.saturating_add(d.entries.len()));
    let _ = writeln!(
        out,
        "  Delay Imports: {} DLLs ({total_symbols} symbols)",
        descriptors.len()
    );

    for desc in descriptors.iter().take(MAX_PRINTED_DELAY_DLLS) {
        let dll_label = if desc.dll_name.is_empty() {
            "<unnamed>".to_owned()
        } else {
            sanitize_name_label(&desc.dll_name)
        };
        let mode = if desc.uses_rva() { "RVA" } else { "VA" };
        let sym_count = desc.entries.len();
        let mut sample: Vec<String> = desc
            .entries
            .iter()
            .take(MAX_PRINTED_DELAY_SYMBOLS)
            .map(|entry| format_import_symbol(&entry.symbol))
            .collect();
        if sym_count > MAX_PRINTED_DELAY_SYMBOLS {
            sample.push(format!(
                "... +{} more",
                sym_count - MAX_PRINTED_DELAY_SYMBOLS
            ));
        }
        let sample_desc = if sample.is_empty() {
            "none".to_owned()
        } else {
            sample.join(", ")
        };
        let _ = writeln!(
            out,
            "    {dll_label} [{mode}]: {sym_count} symbols ({sample_desc})"
        );
    }

    if descriptors.len() > MAX_PRINTED_DELAY_DLLS {
        let _ = writeln!(
            out,
            "    ... ({} more DLL(s) omitted; showing first {MAX_PRINTED_DELAY_DLLS})",
            descriptors.len() - MAX_PRINTED_DELAY_DLLS
        );
    }

    Ok(())
}

fn inspect_pe_bytes(
    bytes: &[u8],
    safe_name: &str,
    opts: &CliOptions,
) -> Result<(String, FlightRecorder), String> {
    if (bytes.len() as u64) > MAX_INSPECT_FILE_BYTES {
        return Err(format!(
            "al-inspect: input exceeds maximum allowed size ({MAX_INSPECT_FILE_BYTES} bytes)"
        ));
    }
    let safe_name = sanitize_name_label(safe_name);
    let pe =
        Pe64Image::parse(bytes).map_err(|err| format!("al-inspect: PE64 parse error: {err}"))?;

    let mut recorder = FlightRecorder::new(ProvenanceMetadata::new(
        format!("inspect-{safe_name}"),
        "AnotherLayer",
        "local-recon",
        HostCpuFeatures::default(),
        false,
        RunKind::LocalBinaryRecon,
    ));

    recorder.record_pe_sections_mapped(
        pe.sections.len() as u64,
        u64::from(pe.optional.size_of_image),
    );

    let relocs = parse_base_relocations(bytes, &pe)
        .map_err(|err| format!("al-inspect: .reloc parse error: {err}"))?;
    let tls_plan = parse_static_tls(bytes, &pe, Some(&recorder))
        .map_err(|err| format!("al-inspect: .tls parse error: {err}"))?;
    let pdata_scan = scan_pdata_amd_isa(bytes, &pe, Some(&recorder))
        .map_err(|err| format!("al-inspect: .pdata scan error: {err}"))?;

    // Dry-run rewrite planner (no trampoline arena -> emits independent lowering descriptors).
    let mut dummy_buf = Vec::new();
    let plan = rewrite_amd_isa_in_mapped_image(&mut dummy_buf, &pdata_scan, None, Some(&recorder))
        .map_err(|err| format!("al-inspect: ISA rewrite planning error: {err}"))?;

    let hle_audit = audit_imports(&pe, &mut recorder);

    let snap = recorder.snapshot(64);
    let mut out = String::new();
    let _ = writeln!(out, "AnotherLayer PE64 Audit: {safe_name}");
    let _ = writeln!(
        out,
        "  ImageBase: 0x{:016x}  SizeOfImage: 0x{:x}  Sections: {}  Imports: {} DLLs ({} symbols)",
        pe.optional.image_base,
        pe.optional.size_of_image,
        pe.sections.len(),
        pe.imports.len(),
        hle_audit.total_imports
    );
    let covered_pct = {
        let pct = hle_audit.covered_ratio() * 100.0;
        if pct.is_finite() {
            pct.clamp(0.0, 100.0)
        } else {
            0.0
        }
    };
    let _ = writeln!(
        out,
        "  HLE Coverage: native_forward={}  hle_implemented={}  hle_stubbed={}  unsupported={}  covered={:.1}%",
        hle_audit.native_forward,
        hle_audit.hle_implemented,
        hle_audit.hle_stubbed,
        hle_audit.unsupported,
        covered_pct
    );
    for dll in hle_audit.per_dll.iter().filter(|d| d.unsupported > 0) {
        let _ = writeln!(
            out,
            "    [unsupported] {}: {} / {} (sample: {})",
            sanitize_name_label(&dll.dll_name),
            dll.unsupported,
            dll.total,
            dll.unsupported_symbols
                .iter()
                .take(5)
                .map(|s| sanitize_display_text(s))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    let _ = writeln!(
        out,
        "  Relocs: {} blocks ({} entries)  StaticTLS: {}",
        relocs.blocks.len(),
        relocs.total_entries,
        match &tls_plan {
            Some(t) => format!(
                "{} B template + {} B zero-fill ({} callbacks)",
                t.template_data.len(),
                t.zero_fill_bytes,
                t.callback_rvas.len()
            ),
            None => "none".to_owned(),
        }
    );
    let _ = writeln!(
        out,
        "  .pdata Functions: {}  Decoded Insns: {}  AMD-ISA Sites: {} (clzero={}, extrq={}, insertq={}, monitorx={}, mwaitx={})",
        pdata_scan.runtime_functions.len(),
        pdata_scan.instructions_decoded,
        pdata_scan.detected_sites.len(),
        snap.loader.clzero_detected,
        snap.loader.extrq_detected,
        snap.loader.insertq_detected,
        snap.loader.monitorx_detected,
        snap.loader.mwaitx_detected,
    );
    let _ = writeln!(
        out,
        "  Rewrite Plan Sites: {}  Scan Wall: {} us  rows_lost: {}",
        plan.sites.len(),
        pdata_scan.scan_wall_us,
        snap.rows_lost
    );

    if opts.show_exports {
        append_exports_report(&mut out, bytes, &pe)?;
    }
    if opts.show_debug {
        append_debug_report(&mut out, bytes, &pe)?;
    }
    if opts.show_resources {
        append_resources_report(&mut out, bytes, &pe)?;
    }
    if opts.show_load_config {
        append_load_config_report(&mut out, bytes, &pe)?;
    }
    if opts.show_delay_imports {
        append_delay_imports_report(&mut out, bytes, &pe)?;
    }

    Ok((out, recorder))
}

fn run_inspect_with_options(opts: &CliOptions) -> Result<String, String> {
    let safe_name = sanitize_name_label(&opts.input_path.to_string_lossy());
    let meta = fs::metadata(&opts.input_path)
        .map_err(|err| format!("al-inspect: failed to stat `{safe_name}`: {err}"))?;
    if meta.len() > MAX_INSPECT_FILE_BYTES {
        return Err(format!(
            "al-inspect: `{safe_name}` exceeds maximum allowed size ({MAX_INSPECT_FILE_BYTES} bytes)"
        ));
    }
    let bytes = fs::read(&opts.input_path)
        .map_err(|err| format!("al-inspect: failed to read `{safe_name}`: {err}"))?;

    let (report, recorder) = inspect_pe_bytes(&bytes, &safe_name, opts)?;

    if let Some(path) = &opts.json_out {
        recorder
            .write_summary_json(path, 64)
            .map_err(|err| format!("al-inspect: failed writing summary JSON: {err}"))?;
    }
    if let Some(path) = &opts.jsonl_out {
        recorder
            .write_jsonl(path)
            .map_err(|err| format!("al-inspect: failed writing flight_log.jsonl: {err}"))?;
    }
    if let Some(path) = &opts.orvia_out {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = fs::create_dir_all(parent);
        }
        let snap = recorder.snapshot(64);
        fs::write(path, snap.to_orvia_knowledge_record_json())
            .map_err(|err| format!("al-inspect: failed writing OrviaKnowledge JSON: {err}"))?;
    }

    Ok(report)
}

fn main() -> ExitCode {
    let opts = match parse_args() {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };

    match run_inspect_with_options(&opts) {
        Ok(report) => {
            print!("{report}");
            ExitCode::SUCCESS
        }
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_loader::debug_exports::{
        CODEVIEW_RSDS_SIGNATURE, IMAGE_DEBUG_DIRECTORY_SIZE, IMAGE_DEBUG_TYPE_CODEVIEW,
        IMAGE_DEBUG_TYPE_EX_DLLCHARACTERISTICS, IMAGE_DEBUG_TYPE_REPRO,
        IMAGE_DIRECTORY_ENTRY_DEBUG, IMAGE_EXPORT_DIRECTORY_SIZE,
    };
    use al_loader::delay_imports::{DELAY_IMPORT_DESCRIPTOR_SIZE, DLATTR_RVA};
    use al_loader::load_config::{
        IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG, IMAGE_GUARD_CF_FUNCTION_TABLE_PRESENT,
        IMAGE_GUARD_CF_INSTRUMENTED, IMAGE_GUARD_PROTECT_DELAYLOAD_IAT,
        IMAGE_GUARD_SECURITY_COOKIE_UNUSED,
    };
    use al_loader::resources::{
        IMAGE_DIRECTORY_ENTRY_RESOURCE, IMAGE_RESOURCE_DATA_IS_DIRECTORY,
        IMAGE_RESOURCE_NAME_IS_STRING, LANG_EN_US, VFT_DLL, VOS_NT_WINDOWS32, VS_FFI_SIGNATURE,
        VS_FF_PRERELEASE, VS_FIXEDFILEINFO_SIZE,
    };
    use al_loader::{
        DataDirectory, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, IMAGE_DIRECTORY_ENTRY_EXPORT,
        IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
        IMAGE_NT_SIGNATURE, IMAGE_ORDINAL_FLAG64,
    };

    const DOS_LFANEW_OFF: usize = 0x3C;
    const COFF_SIZE: usize = 20;
    const OPT_MIN_SIZE: usize = 112;
    const SEC_SIZE: usize = 40;
    const RSRC_DIR_SIZE: usize = 16;
    const RSRC_DIR_ENTRY_SIZE: usize = 8;

    fn write_u16(buf: &mut [u8], off: usize, val: u16) {
        buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
    }

    fn write_u32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn write_u64(buf: &mut [u8], off: usize, val: u64) {
        buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }

    fn align_up(value: usize, align: usize) -> usize {
        if value == 0 {
            align
        } else {
            value.div_ceil(align) * align
        }
    }

    #[derive(Default)]
    struct RdataBuilder {
        base_va: u32,
        base_file: u32,
        buf: Vec<u8>,
    }

    impl RdataBuilder {
        fn new(base_va: u32, base_file: u32) -> Self {
            Self {
                base_va,
                base_file,
                buf: Vec::new(),
            }
        }

        fn cur_va(&self) -> u32 {
            self.base_va + (self.buf.len() as u32)
        }

        fn cur_file(&self) -> u32 {
            self.base_file + (self.buf.len() as u32)
        }

        fn align4(&mut self) {
            while !self.buf.len().is_multiple_of(4) {
                self.buf.push(0);
            }
        }

        fn push_bytes(&mut self, data: &[u8]) -> (u32, u32) {
            let va = self.cur_va();
            let file_off = self.cur_file();
            self.buf.extend_from_slice(data);
            (va, file_off)
        }

        fn push_c_str(&mut self, text: &str) -> u32 {
            let va = self.cur_va();
            self.buf.extend_from_slice(text.as_bytes());
            self.buf.push(0);
            va
        }

        fn push_u64(&mut self, val: u64) -> u32 {
            let va = self.cur_va();
            self.buf.extend_from_slice(&val.to_le_bytes());
            va
        }

        fn push_zeroed(&mut self, len: usize) -> (usize, u32) {
            let off = self.buf.len();
            let va = self.cur_va();
            self.buf.resize(off + len, 0);
            (off, va)
        }
    }

    #[derive(Clone)]
    enum SpecExportTarget {
        Rva(u32),
        Forward(String),
    }

    #[derive(Clone)]
    struct SpecExport {
        names: Vec<String>,
        target: SpecExportTarget,
    }

    fn append_exports(
        b: &mut RdataBuilder,
        dll_name: &str,
        ordinal_base: u32,
        specs: &[SpecExport],
    ) -> DataDirectory {
        let (dir_off, dir_va) = b.push_zeroed(IMAGE_EXPORT_DIRECTORY_SIZE);
        let dll_name_va = b.push_c_str(dll_name);
        b.align4();

        let (eat_off, eat_va) = b.push_zeroed(specs.len() * 4);
        let mut named_pairs: Vec<(u32, u16)> = Vec::new();
        for (idx, spec) in specs.iter().enumerate() {
            let rva = match &spec.target {
                SpecExportTarget::Rva(addr) => *addr,
                SpecExportTarget::Forward(fwd) => b.push_c_str(fwd),
            };
            write_u32(&mut b.buf, eat_off + idx * 4, rva);
            for name in &spec.names {
                let sym_va = b.push_c_str(name);
                named_pairs.push((sym_va, idx as u16));
            }
        }
        b.align4();

        let dir_end_va = b.cur_va();
        let (enpt_off, enpt_va) = b.push_zeroed(named_pairs.len() * 4);
        let (eot_off, eot_va) = b.push_zeroed(named_pairs.len() * 2);
        for (pos, (sym_va, eat_idx)) in named_pairs.iter().enumerate() {
            write_u32(&mut b.buf, enpt_off + pos * 4, *sym_va);
            write_u16(&mut b.buf, eot_off + pos * 2, *eat_idx);
        }
        b.align4();

        write_u32(&mut b.buf, dir_off + 12, dll_name_va);
        write_u32(&mut b.buf, dir_off + 16, ordinal_base);
        write_u32(&mut b.buf, dir_off + 20, specs.len() as u32);
        write_u32(&mut b.buf, dir_off + 24, named_pairs.len() as u32);
        write_u32(&mut b.buf, dir_off + 28, eat_va);
        write_u32(&mut b.buf, dir_off + 32, enpt_va);
        write_u32(&mut b.buf, dir_off + 36, eot_va);

        DataDirectory {
            virtual_address: dir_va,
            size: dir_end_va - dir_va,
        }
    }

    struct DebugEntrySpec<'a> {
        debug_type: u32,
        payload: &'a [u8],
    }

    fn append_debug_directory(b: &mut RdataBuilder, specs: &[DebugEntrySpec<'_>]) -> DataDirectory {
        let mut payloads = Vec::with_capacity(specs.len());
        for spec in specs {
            if spec.payload.is_empty() {
                payloads.push((0u32, 0u32, 0u32));
            } else {
                b.align4();
                let (va, file_off) = b.push_bytes(spec.payload);
                payloads.push((spec.payload.len() as u32, va, file_off));
            }
        }
        b.align4();

        let total_size = specs.len() * IMAGE_DEBUG_DIRECTORY_SIZE;
        let (table_off, table_va) = b.push_zeroed(total_size);
        for (idx, (spec, (sz, va, file_off))) in specs.iter().zip(payloads).enumerate() {
            let entry_off = table_off + idx * IMAGE_DEBUG_DIRECTORY_SIZE;
            write_u32(&mut b.buf, entry_off + 12, spec.debug_type);
            write_u32(&mut b.buf, entry_off + 16, sz);
            write_u32(&mut b.buf, entry_off + 20, va);
            write_u32(&mut b.buf, entry_off + 24, file_off);
        }

        DataDirectory {
            virtual_address: table_va,
            size: total_size as u32,
        }
    }

    fn build_rsds_blob(guid: [u8; 16], age: u32, pdb_path: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(24 + pdb_path.len() + 1);
        out.extend_from_slice(&CODEVIEW_RSDS_SIGNATURE);
        out.extend_from_slice(&guid);
        out.extend_from_slice(&age.to_le_bytes());
        out.extend_from_slice(pdb_path);
        out.push(0);
        out
    }

    #[derive(Default)]
    struct RsrcBuilder {
        buf: Vec<u8>,
    }

    impl RsrcBuilder {
        fn new() -> Self {
            Self { buf: Vec::new() }
        }

        fn alloc_zeroed(&mut self, len: usize) -> usize {
            let off = self.buf.len();
            self.buf.resize(off + len, 0);
            off
        }

        fn align4(&mut self) {
            while !self.buf.len().is_multiple_of(4) {
                self.buf.push(0);
            }
        }

        fn write_dir_header(&mut self, off: usize, num_named: u16, num_id: u16) {
            write_u16(&mut self.buf, off + 12, num_named);
            write_u16(&mut self.buf, off + 14, num_id);
        }

        fn write_dir_entry(&mut self, off: usize, name_or_id: u32, data_or_dir: u32) {
            write_u32(&mut self.buf, off, name_or_id);
            write_u32(&mut self.buf, off + 4, data_or_dir);
        }

        fn push_dir_string(&mut self, s: &str) -> u32 {
            self.align4();
            let off = self.buf.len();
            let units: Vec<u16> = s.encode_utf16().collect();
            self.buf
                .extend_from_slice(&(units.len() as u16).to_le_bytes());
            for u in units {
                self.buf.extend_from_slice(&u.to_le_bytes());
            }
            IMAGE_RESOURCE_NAME_IS_STRING | (off as u32)
        }

        fn push_data_entry(&mut self, data_rva: u32, size: u32, code_page: u32) -> u32 {
            self.align4();
            let off = self.buf.len();
            self.buf.extend_from_slice(&data_rva.to_le_bytes());
            self.buf.extend_from_slice(&size.to_le_bytes());
            self.buf.extend_from_slice(&code_page.to_le_bytes());
            self.buf.extend_from_slice(&0u32.to_le_bytes());
            off as u32
        }
    }

    fn build_vs_version_info_blob(
        file_ver: (u16, u16, u16, u16),
        prod_ver: (u16, u16, u16, u16),
    ) -> Vec<u8> {
        let mut blob = Vec::new();
        blob.extend_from_slice(&0u16.to_le_bytes());
        blob.extend_from_slice(&(VS_FIXEDFILEINFO_SIZE as u16).to_le_bytes());
        blob.extend_from_slice(&0u16.to_le_bytes());
        for u in "VS_VERSION_INFO\0".encode_utf16() {
            blob.extend_from_slice(&u.to_le_bytes());
        }
        while !blob.len().is_multiple_of(4) {
            blob.push(0);
        }
        let file_ms = (u32::from(file_ver.0) << 16) | u32::from(file_ver.1);
        let file_ls = (u32::from(file_ver.2) << 16) | u32::from(file_ver.3);
        let prod_ms = (u32::from(prod_ver.0) << 16) | u32::from(prod_ver.1);
        let prod_ls = (u32::from(prod_ver.2) << 16) | u32::from(prod_ver.3);

        for f in [
            VS_FFI_SIGNATURE,
            0x0001_0000,
            file_ms,
            file_ls,
            prod_ms,
            prod_ls,
            0x3F,
            VS_FF_PRERELEASE,
            VOS_NT_WINDOWS32,
            VFT_DLL,
            0,
            0,
            0,
        ] {
            blob.extend_from_slice(&f.to_le_bytes());
        }
        let w_len = blob.len() as u16;
        write_u16(&mut blob, 0, w_len);
        blob
    }

    fn build_synthetic_rsrc(rsrc_rva: u32, with_bom: bool) -> (Vec<u8>, usize, usize) {
        let mut b = RsrcBuilder::new();
        let root_off = b.alloc_zeroed(RSRC_DIR_SIZE + 3 * RSRC_DIR_ENTRY_SIZE);
        let custom_name_dir = b.alloc_zeroed(RSRC_DIR_SIZE + RSRC_DIR_ENTRY_SIZE);
        let custom_lang_dir = b.alloc_zeroed(RSRC_DIR_SIZE + 2 * RSRC_DIR_ENTRY_SIZE);
        let ver_name_dir = b.alloc_zeroed(RSRC_DIR_SIZE + RSRC_DIR_ENTRY_SIZE);
        let ver_lang_dir = b.alloc_zeroed(RSRC_DIR_SIZE + RSRC_DIR_ENTRY_SIZE);
        let man_name_dir = b.alloc_zeroed(RSRC_DIR_SIZE + RSRC_DIR_ENTRY_SIZE);
        let man_lang_dir = b.alloc_zeroed(RSRC_DIR_SIZE + RSRC_DIR_ENTRY_SIZE);

        let custom_type_str = b.push_dir_string("CUSTOM_CFG");
        let custom_name_str = b.push_dir_string("SETTINGS");

        b.align4();
        let payload_de_off = b.buf.len();
        b.buf.extend_from_slice(b"cfg-de");

        b.align4();
        let payload_en_off = b.buf.len();
        b.buf.extend_from_slice(b"cfg-en");

        b.align4();
        let ver_off = b.buf.len();
        let ver_blob = build_vs_version_info_blob((3, 1, 4, 159), (3, 1, 0, 0));
        b.buf.extend_from_slice(&ver_blob);

        b.align4();
        let man_off = b.buf.len();
        let manifest_xml = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0"/>"#;
        let mut man_blob = Vec::new();
        if with_bom {
            man_blob.extend_from_slice(&[0xEF, 0xBB, 0xBF]);
        }
        man_blob.extend_from_slice(manifest_xml);
        b.buf.extend_from_slice(&man_blob);

        let de_custom_de = b.push_data_entry(rsrc_rva + payload_de_off as u32, 6, 1252);
        let de_custom_en = b.push_data_entry(rsrc_rva + payload_en_off as u32, 6, 65001);
        let de_ver = b.push_data_entry(rsrc_rva + ver_off as u32, ver_blob.len() as u32, 1200);
        let de_man = b.push_data_entry(rsrc_rva + man_off as u32, man_blob.len() as u32, 65001);

        b.write_dir_header(root_off, 1, 2);
        b.write_dir_entry(
            root_off + 16,
            custom_type_str,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (custom_name_dir as u32),
        );
        b.write_dir_entry(
            root_off + 24,
            RT_VERSION,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (ver_name_dir as u32),
        );
        b.write_dir_entry(
            root_off + 32,
            RT_MANIFEST,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (man_name_dir as u32),
        );

        b.write_dir_header(custom_name_dir, 1, 0);
        b.write_dir_entry(
            custom_name_dir + 16,
            custom_name_str,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (custom_lang_dir as u32),
        );

        b.write_dir_header(custom_lang_dir, 0, 2);
        b.write_dir_entry(custom_lang_dir + 16, 0x0407, de_custom_de);
        b.write_dir_entry(custom_lang_dir + 24, u32::from(LANG_EN_US), de_custom_en);

        b.write_dir_header(ver_name_dir, 0, 1);
        b.write_dir_entry(
            ver_name_dir + 16,
            1,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (ver_lang_dir as u32),
        );
        b.write_dir_header(ver_lang_dir, 0, 1);
        b.write_dir_entry(ver_lang_dir + 16, u32::from(LANG_EN_US), de_ver);

        b.write_dir_header(man_name_dir, 0, 1);
        b.write_dir_entry(
            man_name_dir + 16,
            CREATEPROCESS_MANIFEST_RESOURCE_ID,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (man_lang_dir as u32),
        );
        b.write_dir_header(man_lang_dir, 0, 1);
        b.write_dir_entry(man_lang_dir + 16, u32::from(LANG_EN_US), de_man);

        (b.buf, man_blob.len(), manifest_xml.len())
    }

    struct LoadConfigSpec {
        size: u32,
        dependent_load_flags: u16,
        security_cookie: u64,
        se_handler_count: u64,
        guard_cf_function_count: u64,
        guard_flags: u32,
    }

    fn append_load_config(b: &mut RdataBuilder, spec: &LoadConfigSpec) -> DataDirectory {
        b.align4();
        let (off, va) = b.push_zeroed(spec.size as usize);
        write_u32(&mut b.buf, off, spec.size);
        if spec.size >= 80 {
            write_u16(&mut b.buf, off + 78, spec.dependent_load_flags);
        }
        if spec.size >= 96 {
            write_u64(&mut b.buf, off + 88, spec.security_cookie);
        }
        if spec.size >= 112 {
            if spec.se_handler_count > 0 {
                write_u64(&mut b.buf, off + 96, 0x0000_0001_8000_0000 + u64::from(va));
            }
            write_u64(&mut b.buf, off + 104, spec.se_handler_count);
        }
        if spec.size >= 144 {
            if spec.guard_cf_function_count > 0 {
                write_u64(&mut b.buf, off + 128, 0x0000_0001_8000_0000 + u64::from(va));
            }
            write_u64(&mut b.buf, off + 136, spec.guard_cf_function_count);
        }
        if spec.size >= 148 {
            write_u32(&mut b.buf, off + 144, spec.guard_flags);
        }
        DataDirectory {
            virtual_address: va,
            size: spec.size,
        }
    }

    enum SpecDelaySymbol {
        Name(u16, &'static str),
        Ordinal(u16),
    }

    struct SpecDelayDll {
        dll_name: &'static str,
        uses_rva: bool,
        symbols: Vec<SpecDelaySymbol>,
    }

    fn append_delay_imports(
        b: &mut RdataBuilder,
        image_base: u64,
        specs: &[SpecDelayDll],
    ) -> DataDirectory {
        b.align4();
        let table_size = (specs.len() + 1) * DELAY_IMPORT_DESCRIPTOR_SIZE;
        let (table_off, table_va) = b.push_zeroed(table_size);

        for (idx, spec) in specs.iter().enumerate() {
            let name_va = b.push_c_str(spec.dll_name);
            b.align4();
            let (_, hmod_va) = b.push_zeroed(8);
            let (_, iat_va) = b.push_zeroed((spec.symbols.len() + 1) * 8);
            let (int_off, int_va) = b.push_zeroed((spec.symbols.len() + 1) * 8);

            for (slot, sym) in spec.symbols.iter().enumerate() {
                let raw_thunk = match sym {
                    SpecDelaySymbol::Ordinal(ord) => IMAGE_ORDINAL_FLAG64 | u64::from(*ord),
                    SpecDelaySymbol::Name(hint, name) => {
                        b.align4();
                        let hn_va = b.cur_va();
                        b.buf.extend_from_slice(&hint.to_le_bytes());
                        b.buf.extend_from_slice(name.as_bytes());
                        b.buf.push(0);
                        if spec.uses_rva {
                            u64::from(hn_va)
                        } else {
                            image_base + u64::from(hn_va)
                        }
                    }
                };
                write_u64(&mut b.buf, int_off + slot * 8, raw_thunk);
            }

            let desc_off = table_off + idx * DELAY_IMPORT_DESCRIPTOR_SIZE;
            let encode_ptr = |rva: u32| -> u32 {
                if spec.uses_rva {
                    rva
                } else {
                    (image_base as u32).wrapping_add(rva)
                }
            };
            write_u32(
                &mut b.buf,
                desc_off,
                if spec.uses_rva { DLATTR_RVA } else { 0 },
            );
            write_u32(&mut b.buf, desc_off + 4, encode_ptr(name_va));
            write_u32(&mut b.buf, desc_off + 8, encode_ptr(hmod_va));
            write_u32(&mut b.buf, desc_off + 12, encode_ptr(iat_va));
            write_u32(&mut b.buf, desc_off + 16, encode_ptr(int_va));
        }

        DataDirectory {
            virtual_address: table_va,
            size: table_size as u32,
        }
    }

    #[derive(Default)]
    struct SyntheticDirs {
        image_base_opt: Option<u64>,
        export_dir: Option<DataDirectory>,
        debug_dir: Option<DataDirectory>,
        load_config_dir: Option<DataDirectory>,
        delay_import_dir: Option<DataDirectory>,
        rsrc_va_opt: Option<u32>,
    }

    fn build_synthetic_pe64_with_dirs(
        rdata: &[u8],
        rsrc: Option<&[u8]>,
        dirs: SyntheticDirs,
    ) -> Vec<u8> {
        let image_base = dirs.image_base_opt.unwrap_or(0x0000_0001_8000_0000);
        let export_dir = dirs.export_dir;
        let debug_dir = dirs.debug_dir;
        let load_config_dir = dirs.load_config_dir;
        let delay_import_dir = dirs.delay_import_dir;
        let rsrc_va_opt = dirs.rsrc_va_opt;
        let rdata_va = 0x2000u32;
        let rdata_raw_ptr = 0x600u32;
        let rdata_raw_len = align_up(rdata.len(), 0x200);
        let rdata_virt_span = align_up(rdata.len().max(1), 0x1000) as u32;

        let mut section_count = 2u16;
        let mut size_of_image = rdata_va + rdata_virt_span;
        let mut total_file_len = (rdata_raw_ptr as usize) + rdata_raw_len;
        let mut rsrc_raw_ptr = 0u32;
        let mut rsrc_raw_len = 0usize;
        let mut rsrc_dir = None;

        if let Some(rsrc_bytes) = rsrc {
            let rsrc_va = rsrc_va_opt.unwrap_or(rdata_va + rdata_virt_span);
            rsrc_raw_ptr = total_file_len as u32;
            rsrc_raw_len = align_up(rsrc_bytes.len(), 0x200);
            section_count = 3;
            size_of_image = rsrc_va + (align_up(rsrc_bytes.len().max(1), 0x1000) as u32);
            total_file_len += rsrc_raw_len;
            rsrc_dir = Some(DataDirectory {
                virtual_address: rsrc_va,
                size: rsrc_bytes.len() as u32,
            });
        }

        let mut img = vec![0u8; total_file_len];
        write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
        let e_lfanew = 0x80usize;
        write_u32(&mut img, DOS_LFANEW_OFF, e_lfanew as u32);
        write_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

        let coff = e_lfanew + 4;
        write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut img, coff + 2, section_count);
        write_u16(&mut img, coff + 16, 240);
        write_u16(&mut img, coff + 18, 0x2022);

        let opt = coff + COFF_SIZE;
        write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u32(&mut img, opt + 16, 0x1000);
        write_u64(&mut img, opt + 24, image_base);
        write_u32(&mut img, opt + 32, 0x1000);
        write_u32(&mut img, opt + 36, 0x200);
        write_u32(&mut img, opt + 56, size_of_image);
        write_u32(&mut img, opt + 60, 0x400);
        write_u16(&mut img, opt + 68, 3);
        write_u32(&mut img, opt + 108, 16);

        let dd_base = opt + OPT_MIN_SIZE;
        for (idx, dd) in [
            (IMAGE_DIRECTORY_ENTRY_EXPORT, export_dir),
            (IMAGE_DIRECTORY_ENTRY_RESOURCE, rsrc_dir),
            (IMAGE_DIRECTORY_ENTRY_DEBUG, debug_dir),
            (IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG, load_config_dir),
            (IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, delay_import_dir),
        ] {
            if let Some(dir) = dd {
                write_u32(&mut img, dd_base + idx * 8, dir.virtual_address);
                write_u32(&mut img, dd_base + idx * 8 + 4, dir.size);
            }
        }

        let sec1 = opt + 240;
        img[sec1..sec1 + 5].copy_from_slice(b".text");
        write_u32(&mut img, sec1 + 8, 0x100);
        write_u32(&mut img, sec1 + 12, 0x1000);
        write_u32(&mut img, sec1 + 16, 0x200);
        write_u32(&mut img, sec1 + 20, 0x400);
        write_u32(&mut img, sec1 + 36, 0x6000_0020);
        img[0x400] = 0xC3;

        let sec2 = sec1 + SEC_SIZE;
        img[sec2..sec2 + 6].copy_from_slice(b".rdata");
        write_u32(&mut img, sec2 + 8, rdata.len().max(1) as u32);
        write_u32(&mut img, sec2 + 12, rdata_va);
        write_u32(&mut img, sec2 + 16, rdata_raw_len as u32);
        write_u32(&mut img, sec2 + 20, rdata_raw_ptr);
        write_u32(&mut img, sec2 + 36, 0x4000_0040);
        img[(rdata_raw_ptr as usize)..(rdata_raw_ptr as usize) + rdata.len()]
            .copy_from_slice(rdata);

        if let (Some(rsrc_bytes), Some(dir)) = (rsrc, rsrc_dir) {
            let sec3 = sec2 + SEC_SIZE;
            img[sec3..sec3 + 5].copy_from_slice(b".rsrc");
            write_u32(&mut img, sec3 + 8, rsrc_bytes.len() as u32);
            write_u32(&mut img, sec3 + 12, dir.virtual_address);
            write_u32(&mut img, sec3 + 16, rsrc_raw_len as u32);
            write_u32(&mut img, sec3 + 20, rsrc_raw_ptr);
            write_u32(&mut img, sec3 + 36, 0x4000_0040);
            img[(rsrc_raw_ptr as usize)..(rsrc_raw_ptr as usize) + rsrc_bytes.len()]
                .copy_from_slice(rsrc_bytes);
        }

        img
    }

    fn build_synthetic_pe64(
        rdata: &[u8],
        rsrc: Option<&[u8]>,
        export_dir: Option<DataDirectory>,
        debug_dir: Option<DataDirectory>,
        rsrc_va_opt: Option<u32>,
    ) -> Vec<u8> {
        build_synthetic_pe64_with_dirs(
            rdata,
            rsrc,
            SyntheticDirs {
                export_dir,
                debug_dir,
                rsrc_va_opt,
                ..SyntheticDirs::default()
            },
        )
    }

    fn build_rich_synthetic_pe(with_manifest_bom: bool) -> (Vec<u8>, usize, usize) {
        let mut rdata = RdataBuilder::new(0x2000, 0x600);
        let export_dir = append_exports(
            &mut rdata,
            "synth_mod.dll",
            10,
            &[
                SpecExport {
                    names: vec!["InitSubsystem".to_owned(), "InitSubsystemAlias".to_owned()],
                    target: SpecExportTarget::Rva(0x1010),
                },
                SpecExport {
                    names: vec!["AllocBridge".to_owned()],
                    target: SpecExportTarget::Forward("NTDLL.RtlAllocateHeap".to_owned()),
                },
                SpecExport {
                    names: Vec::new(),
                    target: SpecExportTarget::Rva(0x1040),
                },
                SpecExport {
                    names: vec!["LegacyByOrd".to_owned()],
                    target: SpecExportTarget::Forward("KERNEL32.#42".to_owned()),
                },
            ],
        );

        let guid = [
            0x81, 0x0F, 0x95, 0x63, 0xB0, 0x9A, 0x4D, 0x40, 0x85, 0xC9, 0xB5, 0xF1, 0x7E, 0x1E,
            0xB5, 0x4E,
        ];
        let rsds = build_rsds_blob(
            guid,
            7,
            br"C:\Users\PrivateDev\workspace\secret_project\target\release\engine_core.pdb",
        );
        let ex_chars = 0x0041u32.to_le_bytes();
        let debug_dir = append_debug_directory(
            &mut rdata,
            &[
                DebugEntrySpec {
                    debug_type: IMAGE_DEBUG_TYPE_CODEVIEW,
                    payload: &rsds,
                },
                DebugEntrySpec {
                    debug_type: IMAGE_DEBUG_TYPE_REPRO,
                    payload: &[],
                },
                DebugEntrySpec {
                    debug_type: IMAGE_DEBUG_TYPE_EX_DLLCHARACTERISTICS,
                    payload: &ex_chars,
                },
            ],
        );

        let image_base = 0x0000_0001_8000_0000u64;
        let cookie_rva = rdata.push_u64(DEFAULT_SECURITY_COOKIE_64);
        let load_config_dir = append_load_config(
            &mut rdata,
            &LoadConfigSpec {
                size: 320,
                dependent_load_flags: 0x0800,
                security_cookie: image_base + u64::from(cookie_rva),
                se_handler_count: 0,
                guard_cf_function_count: 14,
                guard_flags: IMAGE_GUARD_CF_INSTRUMENTED
                    | IMAGE_GUARD_CF_FUNCTION_TABLE_PRESENT
                    | IMAGE_GUARD_PROTECT_DELAYLOAD_IAT,
            },
        );
        let delay_import_dir = append_delay_imports(
            &mut rdata,
            image_base,
            &[SpecDelayDll {
                dll_name: "dbghelp.dll",
                uses_rva: true,
                symbols: vec![
                    SpecDelaySymbol::Name(0, "SymInitialize"),
                    SpecDelaySymbol::Ordinal(12),
                ],
            }],
        );

        let rsrc_va = 0x4000u32;
        let (rsrc, man_raw_len, man_utf8_len) = build_synthetic_rsrc(rsrc_va, with_manifest_bom);
        let bytes = build_synthetic_pe64_with_dirs(
            &rdata.buf,
            Some(&rsrc),
            SyntheticDirs {
                image_base_opt: Some(image_base),
                export_dir: Some(export_dir),
                debug_dir: Some(debug_dir),
                load_config_dir: Some(load_config_dir),
                delay_import_dir: Some(delay_import_dir),
                rsrc_va_opt: Some(rsrc_va),
            },
        );
        (bytes, man_raw_len, man_utf8_len)
    }

    fn base_opts() -> CliOptions {
        CliOptions {
            input_path: PathBuf::from("synthetic.dll"),
            json_out: None,
            jsonl_out: None,
            orvia_out: None,
            show_exports: false,
            show_debug: false,
            show_resources: false,
            show_load_config: false,
            show_delay_imports: false,
        }
    }

    #[test]
    fn parse_args_supports_pe_flags_and_all_pe() {
        let default_opts = parse_args_from(["bin.dll"]).expect("default args parse");
        assert_eq!(default_opts.input_path, PathBuf::from("bin.dll"));
        assert!(!default_opts.show_exports);
        assert!(!default_opts.show_debug);
        assert!(!default_opts.show_resources);
        assert!(!default_opts.show_load_config);
        assert!(!default_opts.show_delay_imports);

        let single = parse_args_from([
            "bin.dll",
            "--exports",
            "--resources",
            "--load-config",
            "--delay-imports",
        ])
        .expect("exports + resources + load-config + delay-imports parse");
        assert!(single.show_exports);
        assert!(!single.show_debug);
        assert!(single.show_resources);
        assert!(single.show_load_config);
        assert!(single.show_delay_imports);

        let all = parse_args_from([
            "--all-pe",
            "bin.dll",
            "--json",
            "summary.json",
            "--jsonl",
            "flight.jsonl",
            "--orvia",
            "orvia.json",
        ])
        .expect("all-pe parse");
        assert!(all.show_exports);
        assert!(all.show_debug);
        assert!(all.show_resources);
        assert!(all.show_load_config);
        assert!(all.show_delay_imports);
        assert_eq!(all.json_out, Some(PathBuf::from("summary.json")));
        assert_eq!(all.jsonl_out, Some(PathBuf::from("flight.jsonl")));
        assert_eq!(all.orvia_out, Some(PathBuf::from("orvia.json")));

        let help_err = parse_args_from(["--help"]).expect_err("help returns usage");
        assert!(help_err.contains("--exports"));
        assert!(help_err.contains("--debug"));
        assert!(help_err.contains("--resources"));
        assert!(help_err.contains("--load-config"));
        assert!(help_err.contains("--delay-imports"));
        assert!(help_err.contains("--all-pe"));

        let unknown = parse_args_from(["bin.dll", "--bogus"]).expect_err("unknown flag fails");
        assert!(unknown.contains("unknown option `--bogus`"));
    }

    #[test]
    fn default_output_is_backwards_compatible_without_pe_flags() {
        let (pe_bytes, _, _) = build_rich_synthetic_pe(true);
        let (report, _) =
            inspect_pe_bytes(&pe_bytes, "synth_mod.dll", &base_opts()).expect("inspect default");

        assert!(report.starts_with("AnotherLayer PE64 Audit: synth_mod.dll\n"));
        assert!(report.contains("ImageBase: 0x0000000180000000"));
        assert!(report.contains("HLE Coverage:"));
        assert!(report.contains("Relocs: 0 blocks (0 entries)  StaticTLS: none"));
        assert!(report.contains(".pdata Functions: 0"));
        assert!(report.contains("Rewrite Plan Sites: 0"));
        assert!(!report.contains("Exports"));
        assert!(!report.contains("Debug Directory"));
        assert!(!report.contains("CodeView RSDS"));
        assert!(!report.contains("Resources"));
        assert!(!report.contains("VS_FIXEDFILEINFO"));
        assert!(!report.contains("Manifest (RT_MANIFEST)"));
        assert!(!report.contains("LoadConfig"));
        assert!(!report.contains("Delay Imports"));
    }

    #[test]
    fn exports_flag_prints_counts_ordinal_base_forwarders_and_bounded_list() {
        let (pe_bytes, _, _) = build_rich_synthetic_pe(false);
        let opts = CliOptions {
            show_exports: true,
            ..base_opts()
        };
        let (report, _) = inspect_pe_bytes(&pe_bytes, "synth_mod.dll", &opts).expect("inspect");

        assert!(report.contains(
            "Exports (synth_mod.dll): count=4 (slots=4, named=4)  ordinal_base=10  forwarded=2"
        ));
        assert!(report.contains("#10 InitSubsystem (aliases: InitSubsystemAlias) [rva=0x00001010]"));
        assert!(report.contains("#11 AllocBridge [-> NTDLL.RtlAllocateHeap]"));
        assert!(report.contains("#12 <ordinal-only> [rva=0x00001040]"));
        assert!(report.contains("#13 LegacyByOrd [-> KERNEL32.#42]"));

        // Verify bounded export output when more than MAX_PRINTED_EXPORTS exist.
        let mut rdata = RdataBuilder::new(0x2000, 0x600);
        let many_specs: Vec<SpecExport> = (0..40)
            .map(|idx| SpecExport {
                names: vec![format!("Fn_{idx:02}")],
                target: if idx % 10 == 0 {
                    SpecExportTarget::Forward(format!("NTDLL.Fn_{idx:02}"))
                } else {
                    SpecExportTarget::Rva(0x1000 + (idx as u32) * 4)
                },
            })
            .collect();
        let export_dir = append_exports(&mut rdata, "large.dll", 1, &many_specs);
        let large_pe = build_synthetic_pe64(&rdata.buf, None, Some(export_dir), None, None);

        let (large_report, _) = inspect_pe_bytes(&large_pe, "large.dll", &opts).expect("large");
        assert!(large_report.contains(
            "Exports (large.dll): count=40 (slots=40, named=40)  ordinal_base=1  forwarded=4"
        ));
        assert!(large_report.contains("#1 Fn_00 [-> NTDLL.Fn_00]"));
        assert!(large_report.contains("#32 Fn_31 [rva=0x0000107c]"));
        assert!(!large_report.contains("#33 Fn_32"));
        assert!(large_report.contains("... (8 more export(s) omitted; showing first 32)"));
    }

    #[test]
    fn debug_flag_prints_codeview_rsds_and_strips_pdb_directory_prefix() {
        let (pe_bytes, _, _) = build_rich_synthetic_pe(false);
        let opts = CliOptions {
            show_debug: true,
            ..base_opts()
        };
        let (report, _) = inspect_pe_bytes(&pe_bytes, "synth_mod.dll", &opts).expect("debug");

        assert!(report.contains(
            "Debug Directory: 3 entries (types: CODEVIEW, REPRO, EX_DLLCHARACTERISTICS)"
        ));
        assert!(report.contains(
            "CodeView RSDS: guid={63950F81-9AB0-404D-85C9-B5F17E1EB54E}  age=7  pdb=engine_core.pdb  symkey=63950F819AB0404D85C9B5F17E1EB54E7"
        ));
        assert!(report.contains("ExDllCharacteristics: 0x00000041"));

        // Privacy guarantee: directory prefixes must never appear.
        assert!(!report.contains("PrivateDev"));
        assert!(!report.contains("secret_project"));
        assert!(!report.contains(r"C:\"));
        assert!(!report.contains("Users"));

        // POSIX directory prefix stripping + debug directory without CodeView.
        let mut rdata = RdataBuilder::new(0x2000, 0x600);
        let rsds_posix = build_rsds_blob([0x11; 16], 2, b"/home/ci_builder/out/posix_mod.pdb");
        let dbg_posix = append_debug_directory(
            &mut rdata,
            &[DebugEntrySpec {
                debug_type: IMAGE_DEBUG_TYPE_CODEVIEW,
                payload: &rsds_posix,
            }],
        );
        let posix_pe = build_synthetic_pe64(&rdata.buf, None, None, Some(dbg_posix), None);
        let (posix_report, _) = inspect_pe_bytes(&posix_pe, "posix.dll", &opts).expect("posix");
        assert!(posix_report.contains("pdb=posix_mod.pdb"));
        assert!(!posix_report.contains("ci_builder"));
        assert!(!posix_report.contains("/home/"));

        let mut rdata_no_cv = RdataBuilder::new(0x2000, 0x600);
        let dbg_no_cv = append_debug_directory(
            &mut rdata_no_cv,
            &[DebugEntrySpec {
                debug_type: IMAGE_DEBUG_TYPE_REPRO,
                payload: &[],
            }],
        );
        let no_cv_pe = build_synthetic_pe64(&rdata_no_cv.buf, None, None, Some(dbg_no_cv), None);
        let (no_cv_report, _) = inspect_pe_bytes(&no_cv_pe, "nocv.dll", &opts).expect("nocv");
        assert!(no_cv_report.contains("Debug Directory: 1 entries (types: REPRO)"));
        assert!(no_cv_report.contains("CodeView RSDS: none"));
    }

    #[test]
    fn resources_flag_prints_types_counts_version_info_and_manifest() {
        let (pe_with_bom, raw_len, utf8_len) = build_rich_synthetic_pe(true);
        let opts = CliOptions {
            show_resources: true,
            ..base_opts()
        };
        let (report_bom, _) =
            inspect_pe_bytes(&pe_with_bom, "synth_mod.dll", &opts).expect("rsrc bom");

        assert!(report_bom.contains(
            "Resources: 4 entries (3 types: RT_VERSION (#16): 1, RT_MANIFEST (#24): 1, CUSTOM_CFG: 2)"
        ));
        assert!(report_bom.contains(
            "VS_FIXEDFILEINFO: file_version=3.1.4.159  product_version=3.1.0.0  flags=0x00000002  os=0x00040004  type=0x00000002"
        ));
        assert!(report_bom.contains(&format!(
            "Manifest (RT_MANIFEST): present (id=#1, lang=0x0409, {raw_len} bytes raw, {utf8_len} bytes utf8)"
        )));

        let (pe_no_bom, plain_len, _) = build_rich_synthetic_pe(false);
        let (report_plain, _) =
            inspect_pe_bytes(&pe_no_bom, "synth_mod.dll", &opts).expect("rsrc no bom");
        assert!(report_plain.contains(&format!(
            "Manifest (RT_MANIFEST): present (id=#1, lang=0x0409, {plain_len} bytes)"
        )));
    }

    #[test]
    fn load_config_flag_prints_cookie_guard_flags_and_counts() {
        let (pe_bytes, _, _) = build_rich_synthetic_pe(false);
        let opts = CliOptions {
            show_load_config: true,
            ..base_opts()
        };
        let (report, _) = inspect_pe_bytes(&pe_bytes, "synth_mod.dll", &opts).expect("load_config");

        assert!(report.contains("LoadConfig: size=320"));
        assert!(report.contains("security_cookie=0x0000000180002"));
        assert!(report.contains("(default=0x00002b992ddfa232)"));
        assert!(report.contains("dependent_load_flags=0x0800"));
        assert!(report.contains("se_handler_count=0"));
        assert!(report.contains(
            "guard_flags=0x00001500 (CF_INSTRUMENTED | CF_FUNCTION_TABLE_PRESENT | PROTECT_DELAYLOAD_IAT)"
        ));
        assert!(report.contains("guard_cf_function_count=14"));

        let mut rdata = RdataBuilder::new(0x2000, 0x600);
        let lc_unused = append_load_config(
            &mut rdata,
            &LoadConfigSpec {
                size: 160,
                dependent_load_flags: 0x0000,
                security_cookie: 0x0000_0001_8000_9000,
                se_handler_count: 3,
                guard_cf_function_count: 0,
                guard_flags: IMAGE_GUARD_SECURITY_COOKIE_UNUSED,
            },
        );
        let unused_pe = build_synthetic_pe64_with_dirs(
            &rdata.buf,
            None,
            SyntheticDirs {
                load_config_dir: Some(lc_unused),
                ..SyntheticDirs::default()
            },
        );
        let (unused_report, _) =
            inspect_pe_bytes(&unused_pe, "unused.dll", &opts).expect("unused cookie");
        assert!(unused_report.contains("security_cookie=0x0000000180009000 (unused)"));
        assert!(unused_report.contains("guard_flags=0x00000800 (SECURITY_COOKIE_UNUSED)"));
        assert!(unused_report.contains("se_handler_count=3"));
    }

    #[test]
    fn delay_imports_flag_prints_rva_va_modes_counts_and_bounded_symbols() {
        let mut rdata = RdataBuilder::new(0x2000, 0x600);
        let image_base = 0x0000_0000_1000_0000u64;
        let delay_dir = append_delay_imports(
            &mut rdata,
            image_base,
            &[
                SpecDelayDll {
                    dll_name: "winhttp.dll",
                    uses_rva: true,
                    symbols: vec![
                        SpecDelaySymbol::Name(0, "WinHttpOpen"),
                        SpecDelaySymbol::Name(1, "WinHttpConnect"),
                        SpecDelaySymbol::Name(2, "WinHttpOpenRequest"),
                        SpecDelaySymbol::Name(3, "WinHttpSendRequest"),
                        SpecDelaySymbol::Name(4, "WinHttpReceiveResponse"),
                        SpecDelaySymbol::Name(5, "WinHttpReadData"),
                        SpecDelaySymbol::Ordinal(99),
                    ],
                },
                SpecDelayDll {
                    dll_name: "legacy.dll",
                    uses_rva: false,
                    symbols: vec![SpecDelaySymbol::Name(0, "LegacyDelayCall")],
                },
            ],
        );
        let pe_bytes = build_synthetic_pe64_with_dirs(
            &rdata.buf,
            None,
            SyntheticDirs {
                image_base_opt: Some(image_base),
                delay_import_dir: Some(delay_dir),
                ..SyntheticDirs::default()
            },
        );
        let opts = CliOptions {
            show_delay_imports: true,
            ..base_opts()
        };
        let (report, _) = inspect_pe_bytes(&pe_bytes, "delay.dll", &opts).expect("delay_imports");

        assert!(report.contains("Delay Imports: 2 DLLs (8 symbols)"));
        assert!(report.contains(
            "winhttp.dll [RVA]: 7 symbols (WinHttpOpen, WinHttpConnect, WinHttpOpenRequest, WinHttpSendRequest, WinHttpReceiveResponse, ... +2 more)"
        ));
        assert!(!report.contains("WinHttpReadData"));
        assert!(report.contains("legacy.dll [VA]: 1 symbols (LegacyDelayCall)"));
    }

    #[test]
    fn all_pe_handles_absent_directories_and_end_to_end_file_output() {
        let minimal_pe = build_synthetic_pe64(&[0u8; 16], None, None, None, None);
        let all_opts = CliOptions {
            show_exports: true,
            show_debug: true,
            show_resources: true,
            show_load_config: true,
            show_delay_imports: true,
            ..base_opts()
        };
        let (minimal_report, _) =
            inspect_pe_bytes(&minimal_pe, "minimal.dll", &all_opts).expect("minimal");
        assert!(minimal_report.contains("Exports: none"));
        assert!(minimal_report.contains("Debug Directory: none"));
        assert!(minimal_report.contains("Resources: none"));
        assert!(minimal_report.contains("LoadConfig: none"));
        assert!(minimal_report.contains("Delay Imports: none"));

        // End-to-end file read + JSON / JSONL / Orvia export using a clean temp directory.
        let unique_dir =
            std::env::temp_dir().join(format!("al_inspect_entry103_{}", std::process::id()));
        fs::create_dir_all(&unique_dir).expect("create temp dir");
        let pe_path = unique_dir.join("synth_mod.dll");
        let json_path = unique_dir.join("summary.json");
        let jsonl_path = unique_dir.join("flight.jsonl");
        let orvia_path = unique_dir.join("orvia.json");

        let (pe_bytes, _, _) = build_rich_synthetic_pe(true);
        fs::write(&pe_path, &pe_bytes).expect("write temp synthetic PE64");

        let file_opts = parse_args_from([
            pe_path.to_str().expect("utf8 path"),
            "--all-pe",
            "--json",
            json_path.to_str().expect("utf8 path"),
            "--jsonl",
            jsonl_path.to_str().expect("utf8 path"),
            "--orvia",
            orvia_path.to_str().expect("utf8 path"),
        ])
        .expect("parse file opts");

        let report = run_inspect_with_options(&file_opts).expect("run inspect on file");
        assert!(report.contains("AnotherLayer PE64 Audit: synth_mod.dll"));
        assert!(report.contains("Exports (synth_mod.dll): count=4"));
        assert!(report.contains("pdb=engine_core.pdb"));
        assert!(!report.contains("PrivateDev"));
        assert!(report.contains("file_version=3.1.4.159"));
        assert!(report.contains("LoadConfig: size=320"));
        assert!(report.contains("Delay Imports: 1 DLLs (2 symbols)"));
        assert!(report.contains("dbghelp.dll [RVA]: 2 symbols (SymInitialize, #12)"));

        let summary_json = fs::read_to_string(&json_path).expect("read summary json");
        let flight_jsonl = fs::read_to_string(&jsonl_path).expect("read flight jsonl");
        let orvia_json = fs::read_to_string(&orvia_path).expect("read orvia json");
        assert!(summary_json.contains("\"rows_lost\": 0"));
        assert!(!flight_jsonl.is_empty());
        assert!(orvia_json.contains("\"schema_version\": \"0.1\""));
        assert!(!orvia_json.contains("al_inspect_entry103"));

        let _ = fs::remove_dir_all(&unique_dir);
    }

    #[test]
    fn entry840_al_inspect_cli_and_control_char_sanitization_regressions() {
        // Reject empty, flag-like, NUL, and duplicate output path flags.
        for bad_args in [
            vec!["bin.dll", "--json", ""],
            vec!["bin.dll", "--json", "   "],
            vec!["bin.dll", "--json", "--exports"],
            vec!["bin.dll", "--json", "a\0b.json"],
            vec!["bin.dll", "--jsonl", ""],
            vec!["bin.dll", "--orvia", "--debug"],
            vec!["bin.dll", "--json", "a.json", "--json", "b.json"],
            vec!["bin.dll", "--jsonl", "a.jsonl", "--jsonl", "b.jsonl"],
            vec!["bin.dll", "--orvia", "a.json", "--orvia", "b.json"],
            vec!["   "],
            vec!["bad\0file.dll"],
        ] {
            assert!(
                parse_args_from(bad_args.clone()).is_err(),
                "must reject {bad_args:?}"
            );
        }

        // Control chars and path prefixes in safe_name are stripped cleanly.
        let minimal_pe = build_synthetic_pe64(&[0u8; 16], None, None, None, None);
        let (report, _) = inspect_pe_bytes(
            &minimal_pe,
            "C:\\Users\\PrivateDev\\\x1b[31msecret\x07.dll",
            &base_opts(),
        )
        .expect("inspect succeeds");
        assert!(report.contains("AnotherLayer PE64 Audit: [31msecret.dll"));
        assert!(!report.contains("PrivateDev"));
        assert!(!report.contains('\x1b'));
        assert!(!report.contains('\x07'));

        // Control-only name falls back to "unnamed".
        let (unnamed_report, _) =
            inspect_pe_bytes(&minimal_pe, "\x00\x01\x1b\r\n", &base_opts()).expect("unnamed ok");
        assert!(unnamed_report.contains("AnotherLayer PE64 Audit: unnamed\n"));
    }

    #[test]
    fn entry840_fuzz_1000_inspect_pe_bytes_and_cli_args() {
        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
            fn next_usize(&mut self, bound: usize) -> usize {
                if bound == 0 {
                    0
                } else {
                    (self.next_u64() as usize) % bound
                }
            }
        }

        let (rich_pe, _, _) = build_rich_synthetic_pe(true);
        let mut rng = SplitMix64(0x0840_1459_EC70_F022);
        let flag_pool = [
            "--exports",
            "--debug",
            "--resources",
            "--load-config",
            "--delay-imports",
            "--all-pe",
            "--json",
            "--jsonl",
            "--orvia",
            "--bogus",
            "-h",
            "--help",
            "",
            "   ",
            "bad\0.dll",
            "valid.dll",
            "out.json",
        ];

        let mut ok_pe_cases = 0usize;
        for case_idx in 0..1_000usize {
            // 1. Fuzz CLI argument parsing across 1,000 adversarial flag combinations.
            let argc = rng.next_usize(9);
            let mut cli_args = Vec::with_capacity(argc);
            for _ in 0..argc {
                cli_args.push(flag_pool[rng.next_usize(flag_pool.len())]);
            }
            let _ = parse_args_from(cli_args);

            // 2. Fuzz inspect_pe_bytes across empty, random, truncated, and bit-flipped PE64 images.
            let bytes: Vec<u8> = match case_idx % 5 {
                0 => Vec::new(),
                1 => {
                    let len = rng.next_usize(512);
                    (0..len).map(|_| (rng.next_u64() & 0xFF) as u8).collect()
                }
                2 => {
                    let cut = rng.next_usize(rich_pe.len() + 1);
                    rich_pe[..cut].to_vec()
                }
                3 => {
                    let mut mutated = rich_pe.clone();
                    let flips = 1 + rng.next_usize(24);
                    for _ in 0..flips {
                        let idx = rng.next_usize(mutated.len());
                        mutated[idx] ^= ((rng.next_u64() & 0xFF) as u8).max(1);
                    }
                    mutated
                }
                _ => {
                    let mut mutated = rich_pe.clone();
                    let flips = 1 + rng.next_usize(6);
                    for _ in 0..flips {
                        // Target PE headers / data directories / section headers specifically.
                        let idx = rng.next_usize(mutated.len().min(0x400));
                        mutated[idx] = (rng.next_u64() & 0xFF) as u8;
                    }
                    mutated
                }
            };

            let opts = CliOptions {
                input_path: PathBuf::from("fuzz.dll"),
                json_out: None,
                jsonl_out: None,
                orvia_out: None,
                show_exports: (case_idx & 1) == 0,
                show_debug: (case_idx & 2) == 0,
                show_resources: (case_idx & 4) == 0,
                show_load_config: (case_idx & 8) == 0,
                show_delay_imports: (case_idx & 16) == 0,
            };
            let adv_name = match case_idx % 4 {
                0 => "C:\\Users\\PrivateDev\\fuzz\x1b[31m.dll",
                1 => "/home/secret/fuzz\x00\x07.exe",
                2 => "\r\n\t\x7f",
                _ => "normal_mod.dll",
            };

            if let Ok((report, recorder)) = inspect_pe_bytes(&bytes, adv_name, &opts) {
                ok_pe_cases += 1;
                assert!(report.starts_with("AnotherLayer PE64 Audit: "));
                assert!(!report.contains("PrivateDev"));
                assert!(!report.contains("/home/secret/"));
                assert!(!report.contains("NaN"));
                assert!(!report.contains("inf"));
                assert!(
                    !report
                        .chars()
                        .any(|c| c.is_control() && c != '\n' && c != '\t'),
                    "case {case_idx} leaked control char in report"
                );
                let snap = recorder.snapshot(16);
                let summary_json = snap.to_summary_json();
                let orvia_json = snap.to_orvia_knowledge_record_json();
                assert!(!summary_json.contains("PrivateDev"));
                assert!(!orvia_json.contains("PrivateDev"));
            }
        }
        assert!(
            ok_pe_cases > 0,
            "expected at least some mutated PE64 cases to parse and exercise full reporting"
        );
    }
}
