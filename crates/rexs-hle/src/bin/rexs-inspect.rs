//! Independent read-only PE32+ (PE64) static inspection, `.pdata` AMD-ISA audit,
//! and Win64/GDK HLE import coverage CLI (`rexs-inspect`).
//!
//! Reads a local PE64 binary strictly read-only, inspects headers, imports, `.reloc`,
//! static `.tls`, `.pdata` runtime functions, AMD-specific instructions
//! (`clzero`, `extrq`, `insertq`, `monitorx`, `mwaitx`), and HLE import coverage,
//! and optionally exports sanitized JSON / JSONL / OrviaKnowledge v0.1 telemetry
//! without leaking local file paths.

use rexs_core::{sanitize_label, FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use rexs_hle::audit_imports;
use rexs_loader::{
    parse_base_relocations, parse_static_tls, rewrite_amd_isa_in_mapped_image, scan_pdata_amd_isa,
    Pe64Image,
};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

struct CliOptions {
    input_path: PathBuf,
    json_out: Option<PathBuf>,
    jsonl_out: Option<PathBuf>,
    orvia_out: Option<PathBuf>,
}

fn parse_args() -> Result<CliOptions, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        return Err(
            "Usage: rexs-inspect <pe64-file> [--json <summary.json>] [--jsonl <flight_log.jsonl>] [--orvia <record.json>]"
                .to_owned(),
        );
    }

    let mut input_path: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut jsonl_out: Option<PathBuf> = None;
    let mut orvia_out: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                i += 1;
                let p = args.get(i).ok_or("--json requires an output path")?;
                json_out = Some(PathBuf::from(p));
            }
            "--jsonl" => {
                i += 1;
                let p = args.get(i).ok_or("--jsonl requires an output path")?;
                jsonl_out = Some(PathBuf::from(p));
            }
            "--orvia" => {
                i += 1;
                let p = args.get(i).ok_or("--orvia requires an output path")?;
                orvia_out = Some(PathBuf::from(p));
            }
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option `{arg}`"));
            }
            path_arg => {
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
    })
}

fn main() -> ExitCode {
    let opts = match parse_args() {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };

    let bytes = match fs::read(&opts.input_path) {
        Ok(b) => b,
        Err(err) => {
            eprintln!(
                "rexs-inspect: failed to read `{}`: {err}",
                sanitize_label(&opts.input_path.to_string_lossy())
            );
            return ExitCode::FAILURE;
        }
    };

    let pe = match Pe64Image::parse(&bytes) {
        Ok(pe) => pe,
        Err(err) => {
            eprintln!("rexs-inspect: PE64 parse error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let safe_name = sanitize_label(&opts.input_path.to_string_lossy());
    let mut recorder = FlightRecorder::new(ProvenanceMetadata::new(
        format!("inspect-{safe_name}"),
        "ReXS",
        "local-recon",
        HostCpuFeatures::default(),
        false,
        RunKind::LocalBinaryRecon,
    ));

    recorder.record_pe_sections_mapped(
        pe.sections.len() as u64,
        u64::from(pe.optional.size_of_image),
    );

    let relocs = match parse_base_relocations(&bytes, &pe) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("rexs-inspect: .reloc parse error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let tls_plan = match parse_static_tls(&bytes, &pe, Some(&recorder)) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("rexs-inspect: .tls parse error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let pdata_scan = match scan_pdata_amd_isa(&bytes, &pe, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("rexs-inspect: .pdata scan error: {err}");
            return ExitCode::FAILURE;
        }
    };

    // Dry-run rewrite planner (no trampoline arena -> emits independent lowering descriptors).
    let mut dummy_buf = Vec::new();
    let plan =
        match rewrite_amd_isa_in_mapped_image(&mut dummy_buf, &pdata_scan, None, Some(&recorder)) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("rexs-inspect: ISA rewrite planning error: {err}");
                return ExitCode::FAILURE;
            }
        };

    let hle_audit = audit_imports(&pe, &mut recorder);

    let snap = recorder.snapshot(64);
    println!("ReXS PE64 Audit: {safe_name}");
    println!(
        "  ImageBase: 0x{:016x}  SizeOfImage: 0x{:x}  Sections: {}  Imports: {} DLLs ({} symbols)",
        pe.optional.image_base,
        pe.optional.size_of_image,
        pe.sections.len(),
        pe.imports.len(),
        hle_audit.total_imports
    );
    println!(
        "  HLE Coverage: native_forward={}  hle_implemented={}  hle_stubbed={}  unsupported={}  covered={:.1}%",
        hle_audit.native_forward,
        hle_audit.hle_implemented,
        hle_audit.hle_stubbed,
        hle_audit.unsupported,
        hle_audit.covered_ratio() * 100.0
    );
    for dll in hle_audit.per_dll.iter().filter(|d| d.unsupported > 0) {
        println!(
            "    [unsupported] {}: {} / {} (sample: {})",
            dll.dll_name,
            dll.unsupported,
            dll.total,
            dll.unsupported_symbols
                .iter()
                .take(5)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    println!(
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
    println!(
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
    println!(
        "  Rewrite Plan Sites: {}  Scan Wall: {} us  rows_lost: {}",
        plan.sites.len(),
        pdata_scan.scan_wall_us,
        snap.rows_lost
    );

    if let Some(path) = &opts.json_out {
        if let Err(err) = recorder.write_summary_json(path, 64) {
            eprintln!("rexs-inspect: failed writing summary JSON: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Some(path) = &opts.jsonl_out {
        if let Err(err) = recorder.write_jsonl(path) {
            eprintln!("rexs-inspect: failed writing flight_log.jsonl: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Some(path) = &opts.orvia_out {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = fs::create_dir_all(parent);
        }
        if let Err(err) = fs::write(path, snap.to_orvia_knowledge_record_json()) {
            eprintln!("rexs-inspect: failed writing OrviaKnowledge JSON: {err}");
            return ExitCode::FAILURE;
        }
    }

    ExitCode::SUCCESS
}
