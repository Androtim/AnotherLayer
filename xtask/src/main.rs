//! Repository maintenance, policy enforcement, progress-log validation,
//! release staging (`package-beta`), and static site bundle builder CLI
//! (`cargo run -p xtask -- policy`, `devlog-check`, `build-site`, `package-beta`).

use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const MAX_BLOB_BYTES: u64 = 1_048_576;
const ENGINEERING_NOTEBOOK_PDF_PATH: &str = "docs/ENGINEERING_NOTEBOOK.pdf";
const ENGINEERING_NOTEBOOK_MAX_BYTES: u64 = 4_194_304;

fn max_blob_limit_for_path(norm_rel: &str) -> u64 {
    if norm_rel == ENGINEERING_NOTEBOOK_PDF_PATH {
        ENGINEERING_NOTEBOOK_MAX_BYTES
    } else {
        MAX_BLOB_BYTES
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Violation {
    path: String,
    rule: &'static str,
    detail: String,
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("policy") => {
            let root = parse_root_arg(&args[1..]).unwrap_or_else(default_workspace_root);
            match check_repo_policy(&root) {
                Ok(scanned_files) => {
                    println!(
                        "xtask policy: PASS ({scanned_files} files scanned under {})",
                        root.display()
                    );
                    ExitCode::SUCCESS
                }
                Err(violations) => {
                    eprintln!("xtask policy: FAILED ({} violation(s)):", violations.len());
                    for v in violations {
                        eprintln!("  [{}] {}: {}", v.rule, v.path, v.detail);
                    }
                    ExitCode::FAILURE
                }
            }
        }
        Some("devlog-check") => {
            let root = parse_root_arg(&args[1..]).unwrap_or_else(default_workspace_root);
            match check_devlog(&root) {
                Ok(checked_files) => {
                    println!(
                        "xtask devlog-check: PASS ({checked_files} progress/trace files validated under {})",
                        root.display()
                    );
                    ExitCode::SUCCESS
                }
                Err(violations) => {
                    eprintln!(
                        "xtask devlog-check: FAILED ({} violation(s)):",
                        violations.len()
                    );
                    for v in violations {
                        eprintln!("  [{}] {}: {}", v.rule, v.path, v.detail);
                    }
                    ExitCode::FAILURE
                }
            }
        }
        Some("build-site") => {
            let root = parse_root_arg(&args[1..]).unwrap_or_else(default_workspace_root);
            match build_site(&root) {
                Ok((out_dir, count)) => {
                    println!(
                        "xtask build-site: PASS ({count} static files written to {})",
                        out_dir.display()
                    );
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("xtask build-site: FAILED: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("package-beta") => match parse_package_beta_opts(&args[1..]) {
            Ok(opts) => match package_beta(&opts) {
                Ok((out_dir, count)) => {
                    println!(
                        "xtask package-beta: PASS ({count} staged files + SHA256SUMS.txt written to {})",
                        out_dir.display()
                    );
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("xtask package-beta: FAILED: {err}");
                    ExitCode::FAILURE
                }
            },
            Err(err) => {
                eprintln!("xtask package-beta: {err}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!(
                "Usage: cargo run -p xtask -- <policy|devlog-check|build-site|package-beta> [--root <path>]"
            );
            ExitCode::FAILURE
        }
    }
}

fn build_site(root: &Path) -> Result<(PathBuf, usize), String> {
    if let Err(violations) = check_repo_policy(root) {
        return Err(format!(
            "repo policy check failed with {} violation(s)",
            violations.len()
        ));
    }
    if let Err(violations) = check_devlog(root) {
        return Err(format!(
            "devlog-check failed with {} violation(s)",
            violations.len()
        ));
    }

    let site_dir = root.join("site");
    let progress_dir = root.join("progress");
    let out_dir = root.join("dist-site");

    if out_dir.exists() {
        fs::remove_dir_all(&out_dir)
            .map_err(|e| format!("failed to clean {}: {e}", out_dir.display()))?;
    }
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;

    let mut written = 0usize;
    copy_site_tree(&site_dir, &out_dir, &mut written)?;

    let out_progress = out_dir.join("progress");
    copy_json_tree(&progress_dir, &out_progress, &mut written)?;

    let out_docs = out_dir.join("docs");
    fs::create_dir_all(&out_docs)
        .map_err(|e| format!("failed to create {}: {e}", out_docs.display()))?;
    for pdf_name in ["ENGINEERING_NOTEBOOK.pdf", "MILESTONE_SUMMARY.pdf"] {
        let src_pdf = root.join("docs").join(pdf_name);
        if src_pdf.is_file() {
            let dst_pdf = out_docs.join(pdf_name);
            fs::copy(&src_pdf, &dst_pdf)
                .map_err(|e| format!("failed to copy {}: {e}", src_pdf.display()))?;
            written += 1;
        }
    }

    let handbook_src = root.join("docs").join("notebook").join("handbook.html");
    if handbook_src.is_file() {
        let out_handbook = out_dir.join("handbook");
        fs::create_dir_all(&out_handbook)
            .map_err(|e| format!("failed to create {}: {e}", out_handbook.display()))?;
        let raw_html = fs::read_to_string(&handbook_src)
            .map_err(|e| format!("failed to read {}: {e}", handbook_src.display()))?;
        let wrapped = wrap_handbook_for_web(&raw_html);
        fs::write(out_handbook.join("index.html"), wrapped)
            .map_err(|e| format!("failed to write handbook/index.html: {e}"))?;
        written += 1;
    }

    Ok((out_dir, written))
}

fn wrap_handbook_for_web(raw_html: &str) -> String {
    const READER_STYLE: &str = r#"<style id="al-reader-style">
html, body { overflow-x: hidden; background: #EFEBE1; }
.al-reader-bar {
  position: sticky; top: 0; z-index: 100;
  background: rgba(250, 249, 246, 0.96);
  backdrop-filter: blur(8px);
  border-bottom: 1.5px solid #E2DDD2;
  padding: 10px 18px;
  display: flex; align-items: center; justify-content: space-between;
  gap: 12px; flex-wrap: wrap;
  font-family: "Plus Jakarta Sans", "Segoe UI", system-ui, sans-serif;
}
.al-reader-left, .al-reader-actions {
  display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
}
.al-reader-title { font-weight: 800; font-size: 14px; color: #111827; }
.al-reader-btn {
  display: inline-flex; align-items: center; gap: 6px;
  text-decoration: none; font-size: 13px; font-weight: 700;
  padding: 7px 12px; border-radius: 8px;
  border: 1px solid #D1D5DB; background: #FFFFFF; color: #111827;
  white-space: nowrap;
}
.al-reader-btn:hover { border-color: #2563EB; color: #1D4ED8; }
.al-reader-btn-primary {
  background: #2563EB; border-color: #2563EB; color: #FFFFFF;
}
.al-reader-btn-primary:hover { background: #1D4ED8; border-color: #1D4ED8; color: #FFFFFF; }
.deck {
  width: 100% !important; max-width: 1320px;
  margin: 0 max(0px, calc((100% - 1320px) / 2)); padding: 18px 16px 40px;
  display: flex; flex-direction: column; align-items: center; gap: 18px;
}
.al-slide-frame {
  width: 1280px; height: 720px; position: relative;
  border-radius: 12px; overflow: hidden;
  box-shadow: 0 10px 28px rgba(17, 24, 39, 0.12);
  background: #FAF9F6; flex: none;
}
.al-slide-frame > .slide {
  margin: 0 !important; transform-origin: top left;
  page-break-after: initial; break-after: initial;
}
@media print {
  .al-reader-bar { display: none !important; }
  .deck { padding: 0 !important; max-width: none !important; gap: 0 !important; }
  .al-slide-frame { width: 1280px !important; height: 720px !important; border-radius: 0 !important; box-shadow: none !important; page-break-after: always; break-after: page; }
  .al-slide-frame > .slide { transform: none !important; }
}
@media (max-width: 640px) {
  .al-reader-bar { padding: 10px 12px; }
  .al-reader-title { display: none; }
  .al-reader-btn { font-size: 12px; padding: 6px 10px; }
  .deck { padding: 12px 10px 28px; gap: 12px; }
}
</style>
</head>"#;

    const READER_BAR: &str = r#"<body>
<nav class="al-reader-bar" aria-label="Engineering Handbook navigation">
  <div class="al-reader-left">
    <a class="al-reader-btn" href="../">&larr; Back to anotherlayer.dev</a>
    <span class="al-reader-title">Engineering Handbook &middot; Rev 3.8</span>
  </div>
  <div class="al-reader-actions">
    <a class="al-reader-btn" href="../progress/">Progress</a>
    <a class="al-reader-btn al-reader-btn-primary" href="../docs/ENGINEERING_NOTEBOOK.pdf" target="_blank" rel="noopener noreferrer">Open / Download PDF</a>
    <a class="al-reader-btn" href="../docs/MILESTONE_SUMMARY.pdf" target="_blank" rel="noopener noreferrer">Milestone Summary PDF</a>
  </div>
</nav>"#;

    const READER_SCRIPT: &str = r#"<script id="al-reader-script">
(function () {
  var slides = Array.prototype.slice.call(document.querySelectorAll('.deck > .slide'));
  var frames = slides.map(function (slide) {
    var frame = document.createElement('div');
    frame.className = 'al-slide-frame';
    slide.parentNode.insertBefore(frame, slide);
    frame.appendChild(slide);
    return { frame: frame, slide: slide };
  });
  function fit() {
    var deck = document.querySelector('.deck');
    var pad = window.innerWidth <= 640 ? 20 : 32;
    var avail = Math.min(1280, (deck ? deck.clientWidth : window.innerWidth) - pad);
    var scale = Math.max(0.2, Math.min(1, avail / 1280));
    frames.forEach(function (item) {
      item.frame.style.width = Math.round(1280 * scale) + 'px';
      item.frame.style.height = Math.round(720 * scale) + 'px';
      item.slide.style.transform = scale < 1 ? 'scale(' + scale + ')' : 'none';
    });
  }
  fit();
  window.addEventListener('resize', fit);
})();
</script>
</body>"#;

    let out = raw_html.replacen("</head>", READER_STYLE, 1);
    let out = out.replacen("<body>", READER_BAR, 1);
    out.replacen("</body>", READER_SCRIPT, 1)
}

fn copy_site_tree(src_dir: &Path, dst_dir: &Path, written: &mut usize) -> Result<(), String> {
    let entries =
        fs::read_dir(src_dir).map_err(|e| format!("failed to read {}: {e}", src_dir.display()))?;
    let mut paths: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
    paths.sort();

    for path in paths {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if path.is_dir() {
            copy_site_tree(&path, &dst_dir.join(name), written)?;
        } else {
            fs::create_dir_all(dst_dir)
                .map_err(|e| format!("failed to create {}: {e}", dst_dir.display()))?;
            let dst = dst_dir.join(name);
            fs::copy(&path, &dst).map_err(|e| format!("failed to copy {}: {e}", path.display()))?;
            *written += 1;
        }
    }
    Ok(())
}

fn copy_json_tree(src_dir: &Path, dst_dir: &Path, written: &mut usize) -> Result<(), String> {
    let entries =
        fs::read_dir(src_dir).map_err(|e| format!("failed to read {}: {e}", src_dir.display()))?;
    let mut paths: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
    paths.sort();

    for path in paths {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if path.is_dir() {
            copy_json_tree(&path, &dst_dir.join(name), written)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("json") {
            fs::create_dir_all(dst_dir)
                .map_err(|e| format!("failed to create {}: {e}", dst_dir.display()))?;
            let dst = dst_dir.join(name);
            fs::copy(&path, &dst).map_err(|e| format!("failed to copy {}: {e}", path.display()))?;
            *written += 1;
        }
    }
    Ok(())
}

fn parse_root_arg(rest: &[String]) -> Option<PathBuf> {
    if rest.len() >= 2 && rest[0] == "--root" {
        Some(PathBuf::from(&rest[1]))
    } else {
        None
    }
}

fn default_workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask crate has workspace parent")
        .to_path_buf()
}

fn check_repo_policy(root: &Path) -> Result<usize, Vec<Violation>> {
    let mut files = Vec::new();
    collect_files(root, root, &mut files);

    let mut violations = Vec::new();
    for rel_path in &files {
        let full_path = root.join(rel_path);
        let norm_rel = rel_path.to_string_lossy().replace('\\', "/");

        scan_path(&norm_rel, &mut violations);

        let Ok(meta) = fs::metadata(&full_path) else {
            continue;
        };
        let limit = max_blob_limit_for_path(&norm_rel);
        if meta.len() > limit {
            let label = if norm_rel == ENGINEERING_NOTEBOOK_PDF_PATH {
                "4 MiB"
            } else {
                "1 MiB"
            };
            violations.push(Violation {
                path: norm_rel.clone(),
                rule: "max-blob-size",
                detail: format!(
                    "file size {} bytes exceeds {} byte ({label}) limit",
                    meta.len(),
                    limit
                ),
            });
            continue;
        }

        let Ok(bytes) = fs::read(&full_path) else {
            continue;
        };
        // Skip raw compressed PDF stream byte entropy on the living Engineering Notebook PDF;
        // its full Markdown/SVG source (docs/ENGINEERING_NOTEBOOK.md) is scanned directly.
        if norm_rel == ENGINEERING_NOTEBOOK_PDF_PATH && bytes.starts_with(b"%PDF-") {
            continue;
        }
        let text = String::from_utf8_lossy(&bytes);

        scan_text_content(&norm_rel, &text, &mut violations);

        let file_name = full_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if matches!(file_name, "Cargo.toml" | "Cargo.lock") {
            scan_manifest_licenses(&norm_rel, &text, &mut violations);
        }
    }

    if violations.is_empty() {
        Ok(files.len())
    } else {
        Err(violations)
    }
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut sorted: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
    sorted.sort();

    for path in sorted {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if matches!(
            name,
            ".git" | "target" | "dist-site" | "dist-release" | "captures" | "logs" | "reports"
        ) {
            continue;
        }
        if path.is_dir() {
            collect_files(root, &path, out);
        } else if let Ok(rel) = path.strip_prefix(root) {
            out.push(rel.to_path_buf());
        }
    }
}

fn banned_substring_tokens() -> Vec<(&'static str, &'static str)> {
    vec![
        // Modified shader / table override directories
        ("banned-shader-override", concat!("shaders", "/", "replace")),
        ("banned-shader-override", concat!("shader", "_replace")),
        ("banned-shader-override", concat!("shader", "replace")),
        ("banned-shader-override", concat!("custom_", "shaders")),
        ("banned-shader-override", concat!("replaced_", "shaders")),
        ("banned-table-archive", concat!("c", "pack")),
        // Legacy GPL-3.0 / disallowed origin fork names
        ("banned-origin", concat!("mini", "vi")),
        ("banned-origin", concat!("mini", "xs")),
        ("banned-origin", concat!("dar", "ner")),
        ("banned-origin", concat!("mar", "visak")),
        ("banned-origin", concat!("fx", "celess")),
        ("banned-origin", concat!("dex", "nom")),
        ("banned-origin", concat!("belo", "bug")),
        ("banned-origin", concat!("trust", "no1")),
        ("banned-origin", concat!("kel", "varoq")),
        ("banned-origin", concat!("la", "rp", "city")),
        ("banned-origin", concat!("re", "vic", "tory")),
        ("banned-origin", concat!("vic", "tory")),
        ("banned-origin", concat!("rift", "layer")),
        ("banned-origin", concat!("vod", "ka")),
        ("banned-origin", concat!("shad", "ps4")),
        ("banned-origin", concat!("rp", "cs3")),
        ("banned-origin", concat!("yu", "zu")),
        ("banned-origin", concat!("ryu", "jinx")),
        // Copyrighted third-party titles, studio names, trademarks, fictional locations & characters
        ("proprietary-title", concat!("gra", "nd th", "eft au", "to")),
        ("proprietary-title", concat!("g", "ta 6")),
        ("proprietary-title", concat!("g", "ta6")),
        ("proprietary-title", concat!("g", "ta vi")),
        ("proprietary-title", concat!("g", "tavi")),
        ("proprietary-title", concat!("g", "ta 5")),
        ("proprietary-title", concat!("g", "ta5")),
        ("proprietary-title", concat!("g", "ta v")),
        ("proprietary-title", concat!("re", "d de", "ad")),
        ("proprietary-title", concat!("ma", "x pay", "ne")),
        ("proprietary-studio", concat!("rock", "star")),
        ("proprietary-studio", concat!("take", "-two")),
        ("proprietary-studio", concat!("take ", "two")),
        ("proprietary-studio", concat!("t2 inter", "active")),
        ("proprietary-studio", concat!("ra", "ge en", "gine")),
        ("proprietary-ip", concat!("vi", "ce ci", "ty")),
        ("proprietary-ip", concat!("leo", "nida")),
        ("proprietary-ip", concat!("l", "os san", "tos")),
        ("proprietary-ip", concat!("sa", "n and", "reas")),
        ("proprietary-ip", concat!("lib", "erty ci", "ty")),
        ("proprietary-ip", concat!("po", "rt gell", "horn")),
        ("proprietary-ip", concat!("gra", "ssri", "vers")),
        ("proprietary-ip", concat!("lu", "cia cam", "inos")),
        ("proprietary-ip", concat!("ja", "son du", "val")),
        ("proprietary-ip", concat!("c", "al hamp", "ton")),
        ("proprietary-ip", concat!("boo", "bie i", "ke")),
        ("proprietary-ip", concat!("ra", "ul baut", "ista")),
        ("proprietary-ip", concat!("bri", "an he", "der")),
        // Console executable filenames & archive dumps
        ("banned-console-binary", concat!("ga", "me_scar", "lett")),
        ("banned-console-binary", concat!("scar", "lett_master")),
        ("banned-console-binary", concat!("ga", "me_prosp", "ero")),
        ("banned-console-binary", concat!("prosp", "ero_master")),
        ("banned-console-binary", concat!("ga", "me_or", "bis")),
        ("banned-console-binary", concat!("duran", "go_master")),
        ("banned-console-binary", concat!("playg", "ta")),
        ("banned-console-binary", concat!("g", "ta6.exe")),
        ("banned-console-binary", concat!("g", "tavi.exe")),
        ("banned-console-binary", concat!("rpf", "7")),
        ("banned-console-binary", concat!("rpf", "8")),
        ("banned-console-binary", concat!("msix", "vc")),
        // DRM / anti-tamper / circumvention / credential-extraction terms
        ("banned-circumvention", concat!("de", "nuvo")),
        ("banned-circumvention", concat!("ar", "xan")),
        ("banned-circumvention", concat!("vm", "protect")),
        ("banned-circumvention", concat!("the", "mida")),
        ("banned-circumvention", concat!("secu", "rom")),
        ("banned-circumvention", concat!("safe", "disc")),
        ("banned-circumvention", concat!("easy", "anticheat")),
        ("banned-circumvention", concat!("battle", "ye")),
        ("banned-circumvention", concat!("bypass ", "drm")),
        ("banned-circumvention", concat!("drm ", "bypass")),
        ("banned-circumvention", concat!("bypass_", "drm")),
        ("banned-circumvention", concat!("drm_", "bypass")),
        ("banned-circumvention", concat!("bypass ", "anti-tamper")),
        ("banned-circumvention", concat!("anti-tamper ", "bypass")),
        ("banned-circumvention", concat!("antit", "amper ", "bypass")),
        ("banned-circumvention", concat!("crack ", "drm")),
        ("banned-circumvention", concat!("drm ", "crack")),
        ("banned-circumvention", concat!("license_", "bypass")),
        ("banned-circumvention", concat!("license ", "bypass")),
        ("banned-circumvention", concat!("entitlement_", "bypass")),
        ("banned-circumvention", concat!("key", "gen")),
        ("banned-key-material", concat!("key_", "extract")),
        ("banned-key-material", concat!("key-", "extract")),
        ("banned-key-material", concat!("extract_", "key")),
        ("banned-key-material", concat!("extract ", "key")),
        ("banned-key-material", concat!("decryp", "tion_key")),
        ("banned-key-material", concat!("decryp", "tion key")),
        ("banned-key-material", concat!("title_", "key")),
        ("banned-key-material", concat!("title ", "key")),
        ("banned-key-material", concat!("console_", "key")),
        ("banned-key-material", concat!("console ", "key")),
        ("banned-key-material", concat!("boot", "rom_key")),
        ("banned-key-material", concat!("fu", "se_key")),
        ("banned-key-material", concat!("per_console_", "key")),
        ("banned-key-material", concat!("seal", "ed_key")),
        ("banned-key-material", concat!("un", "seal_key")),
        ("banned-key-material", concat!("xv", "d_key")),
        ("banned-key-material", concat!("ci", "k_key")),
        ("banned-key-material", concat!("retail_", "key")),
        // DMCA-sensitive copy/ownership claims & hardcoded backup host/group slugs
        ("banned-dmca-phrase", concat!("legal ", "copy")),
        ("banned-dmca-phrase", concat!("own ", "copy")),
        ("banned-dmca-phrase", concat!("bring ", "your own")),
        ("banned-dmca-phrase", concat!("files the ", "user supplies")),
        ("banned-dmca-phrase", concat!("an xb", "ox series title")),
        ("banned-backup-slug", concat!("re", "xs-group")),
        ("banned-backup-host", concat!("git", "lab.com")),
    ]
}

fn is_prose_or_doc_path(norm_rel: &str) -> bool {
    matches!(
        norm_rel,
        "README.md" | "LICENSE" | "CONTRIBUTING.md" | "SECURITY.md" | "CHARTER.md" | "CREDITS.md"
    ) || norm_rel.starts_with("site/")
        || norm_rel.starts_with("progress/")
        || norm_rel.starts_with("docs/")
        || norm_rel.starts_with(".github/")
}

fn banned_prose_words() -> [&'static str; 10] {
    [
        concat!("ga", "me"),
        concat!("ga", "mes"),
        concat!("ga", "meplay"),
        concat!("ga", "ming"),
        concat!("ga", "mer"),
        concat!("pl", "ayer"),
        concat!("pl", "ayers"),
        concat!("pl", "aying"),
        concat!("pl", "ayable"),
        concat!("pl", "ayability"),
    ]
}

fn banned_word_tokens() -> Vec<(&'static str, &'static str)> {
    vec![
        ("banned-origin", concat!("la", "rp")),
        // Console executable / table filenames (word-boundary matched)
        ("banned-console-binary", concat!("tables", ".bin")),
        ("banned-console-binary", concat!("eb", "oot.bin")),
        ("banned-console-binary", concat!("default", ".xex")),
        ("banned-console-binary", concat!("param", ".sfo")),
        ("banned-console-binary", concat!("boot", ".bin")),
        ("banned-console-binary", concat!("self", ".bin")),
        // Dump release group tags (word-boundary matched)
        ("banned-release-group", concat!("cod", "ex")),
        ("banned-release-group", concat!("emp", "ress")),
        ("banned-release-group", concat!("fit", "girl")),
        ("banned-release-group", concat!("do", "di")),
        ("banned-release-group", concat!("skid", "row")),
        ("banned-release-group", concat!("re", "loaded")),
        ("banned-release-group", concat!("hood", "lum")),
        ("banned-release-group", concat!("razor", "1911")),
        ("banned-release-group", concat!("te", "noke")),
        ("banned-release-group", concat!("fair", "light")),
        ("banned-release-group", concat!("el", "amigos")),
        ("banned-release-group", concat!("insa", "neramzes")),
        ("banned-release-group", concat!("op", "oisso")),
        ("banned-release-group", concat!("cy", "b1k")),
        ("banned-release-group", concat!("fu", "ck", "psn")),
        ("banned-release-group", concat!("ru", "ne")),
        ("banned-release-group", concat!("c", "py")),
        ("banned-release-group", concat!("f", "lt")),
    ]
}

fn banned_path_extensions() -> Vec<(&'static str, &'static str)> {
    vec![
        ("banned-console-binary", concat!(".", "rpf")),
        ("banned-console-binary", concat!(".", "xex")),
        ("banned-console-binary", concat!(".", "xvc")),
        ("banned-console-binary", concat!(".", "xv", "d")),
        ("banned-console-binary", concat!(".", "pkg")),
        ("banned-console-binary", concat!(".", "pup")),
        ("banned-console-binary", concat!(".", "iso")),
        ("banned-console-binary", concat!(".", "bin")),
        ("banned-key-material", concat!(".", "key")),
        ("banned-key-material", concat!(".", "pem")),
        ("banned-key-material", concat!(".", "p12")),
        ("banned-key-material", concat!(".", "pfx")),
        ("banned-key-material", concat!(".", "der")),
        ("banned-key-material", concat!(".", "jks")),
        ("banned-key-material", concat!(".", "keystore")),
    ]
}

fn scan_path(norm_rel: &str, violations: &mut Vec<Violation>) {
    let lower = norm_rel.to_ascii_lowercase();
    for (rule, pat) in banned_substring_tokens() {
        if lower.contains(pat) {
            violations.push(Violation {
                path: norm_rel.to_owned(),
                rule,
                detail: format!("banned path segment matching `{pat}`"),
            });
        }
    }
    for (rule, word) in banned_word_tokens() {
        if contains_ascii_word(&lower, word) {
            violations.push(Violation {
                path: norm_rel.to_owned(),
                rule,
                detail: format!("banned path segment matching `{word}`"),
            });
        }
    }
    for (rule, ext) in banned_path_extensions() {
        if lower.ends_with(ext) {
            violations.push(Violation {
                path: norm_rel.to_owned(),
                rule,
                detail: format!("disallowed binary/key file extension `{ext}`"),
            });
        }
    }
}

fn mask_allowed_maintainer_domains(lower: &str) -> String {
    let allowed_contact = concat!("contact@", "mini", "xs.dev");
    let allowed_domain = concat!("progress.", "mini", "xs.dev");
    lower
        .replace(allowed_contact, "contact@redacted.dev")
        .replace(allowed_domain, "progress.redacted.dev")
}

fn scan_text_content(norm_rel: &str, text: &str, violations: &mut Vec<Violation>) {
    let lower = mask_allowed_maintainer_domains(&text.to_ascii_lowercase());
    for (rule, pat) in banned_substring_tokens() {
        if lower.contains(pat) {
            violations.push(Violation {
                path: norm_rel.to_owned(),
                rule,
                detail: format!("contains banned token `{pat}`"),
            });
        }
    }
    for (rule, word) in banned_word_tokens() {
        if contains_ascii_word(&lower, word) {
            violations.push(Violation {
                path: norm_rel.to_owned(),
                rule,
                detail: format!("contains banned identifier `{word}`"),
            });
        }
    }
    if is_prose_or_doc_path(norm_rel) {
        for word in banned_prose_words() {
            if contains_ascii_word(&lower, word) {
                violations.push(Violation {
                    path: norm_rel.to_owned(),
                    rule: "banned-prose-term",
                    detail: format!("contains non-neutral prose term `{word}`"),
                });
            }
        }
    }
    scan_secrets(norm_rel, text, violations);
}

fn contains_ascii_word(haystack_lower: &str, word: &str) -> bool {
    let bytes = haystack_lower.as_bytes();
    let wlen = word.len();
    let mut start = 0;
    while let Some(rel) = haystack_lower[start..].find(word) {
        let idx = start + rel;
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let right_idx = idx + wlen;
        let right_ok = right_idx >= bytes.len() || !bytes[right_idx].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + wlen;
    }
    false
}

fn scan_manifest_licenses(norm_rel: &str, text: &str, violations: &mut Vec<Violation>) {
    let gpl_markers = [
        concat!("ag", "pl"),
        concat!("lg", "pl"),
        concat!("g", "pl-"),
        concat!("g", "plv"),
        concat!("ss", "pl"),
        concat!("gnu general ", "public license"),
        concat!("gnu lesser ", "general public"),
        concat!("gnu affero ", "general public"),
    ];
    for (line_idx, line) in text.lines().enumerate() {
        let lower = line.to_ascii_lowercase();
        for marker in gpl_markers {
            if lower.contains(marker) {
                violations.push(Violation {
                    path: norm_rel.to_owned(),
                    rule: "gpl-license-string",
                    detail: format!(
                        "line {} contains copyleft/restricted license marker `{marker}`",
                        line_idx + 1
                    ),
                });
            }
        }
        if contains_ascii_word(&lower, concat!("g", "pl")) {
            violations.push(Violation {
                path: norm_rel.to_owned(),
                rule: "gpl-license-string",
                detail: format!("line {} contains `gpl` license marker", line_idx + 1),
            });
        }
    }
}

fn scan_secrets(norm_rel: &str, text: &str, violations: &mut Vec<Violation>) {
    let pem_headers = [
        concat!("-----BEGIN ", "RSA PRIVATE KEY-----"),
        concat!("-----BEGIN ", "OPENSSH PRIVATE KEY-----"),
        concat!("-----BEGIN ", "EC PRIVATE KEY-----"),
        concat!("-----BEGIN ", "DSA PRIVATE KEY-----"),
        concat!("-----BEGIN ", "ENCRYPTED PRIVATE KEY-----"),
        concat!("-----BEGIN ", "PRIVATE KEY-----"),
        concat!("-----BEGIN ", "PGP PRIVATE KEY BLOCK-----"),
        concat!("PuTTY-User-", "Key-File-"),
    ];
    for hdr in pem_headers {
        if text.contains(hdr) {
            violations.push(Violation {
                path: norm_rel.to_owned(),
                rule: "secret-pattern",
                detail: "contains private key PEM/key block".to_owned(),
            });
        }
    }

    let prefixes = [
        ("gitlab-pat", concat!("gl", "pat-"), 16usize),
        ("gitlab-runner-token", concat!("gl", "rt-"), 16),
        ("gitlab-deploy-token", concat!("gl", "dt-"), 16),
        ("gitlab-oauth-token", concat!("gl", "oas-"), 16),
        ("github-token", concat!("gh", "p_"), 20),
        ("github-oauth-token", concat!("gh", "o_"), 20),
        ("github-user-token", concat!("gh", "u_"), 20),
        ("github-server-token", concat!("gh", "s_"), 20),
        ("github-refresh-token", concat!("gh", "r_"), 20),
        ("github-pat", concat!("github", "_pat_"), 20),
        ("slack-token", concat!("xo", "xb-"), 10),
        ("slack-token", concat!("xo", "xp-"), 10),
        ("slack-token", concat!("xo", "xa-"), 10),
        ("api-key", concat!("s", "k-proj-"), 16),
        ("api-key", concat!("s", "k-live-"), 16),
        ("api-key", concat!("s", "k-ant-"), 16),
        ("google-api-key", concat!("AI", "za"), 30),
    ];
    for (label, prefix, min_tail) in prefixes {
        if has_token_with_prefix(text, prefix, min_tail) {
            violations.push(Violation {
                path: norm_rel.to_owned(),
                rule: "secret-pattern",
                detail: format!("contains {label} matching `{prefix}...`"),
            });
        }
    }

    let aws_prefix = concat!("AK", "IA");
    if has_exact_upper_alnum_token(text, aws_prefix, 16) {
        violations.push(Violation {
            path: norm_rel.to_owned(),
            rule: "secret-pattern",
            detail: "contains AWS access key pattern".to_owned(),
        });
    }
}

fn has_token_with_prefix(text: &str, prefix: &str, min_tail: usize) -> bool {
    let bytes = text.as_bytes();
    let mut start = 0;
    while let Some(rel) = text[start..].find(prefix) {
        let tail_start = start + rel + prefix.len();
        let count = bytes[tail_start..]
            .iter()
            .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_' || **b == b'-')
            .count();
        if count >= min_tail {
            return true;
        }
        start = tail_start;
    }
    false
}

fn has_exact_upper_alnum_token(text: &str, prefix: &str, tail_len: usize) -> bool {
    let bytes = text.as_bytes();
    let mut start = 0;
    while let Some(rel) = text[start..].find(prefix) {
        let idx = start + rel;
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let tail_start = idx + prefix.len();
        let tail_end = tail_start + tail_len;
        if left_ok && tail_end <= bytes.len() {
            let tail_ok = bytes[tail_start..tail_end]
                .iter()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit());
            let right_ok = tail_end == bytes.len() || !bytes[tail_end].is_ascii_alphanumeric();
            if tail_ok && right_ok {
                return true;
            }
        }
        start = tail_start;
    }
    false
}

fn check_devlog(root: &Path) -> Result<usize, Vec<Violation>> {
    let mut violations = Vec::new();
    let mut checked = 0usize;

    let push_err =
        |violations: &mut Vec<Violation>, path: &str, rule: &'static str, detail: String| {
            violations.push(Violation {
                path: path.to_owned(),
                rule,
                detail,
            });
        };

    if let Some(val) = load_json(root, "progress/config.json", &mut violations) {
        checked += 1;
        if let Some(obj) = val.as_obj() {
            for key in [
                "display_name",
                "working_name",
                "release_name",
                "beta_milestone",
                "current_stage",
                "status_note",
                "repo_visibility",
            ] {
                if !has_non_empty_str(obj, key) {
                    push_err(
                        &mut violations,
                        "progress/config.json",
                        "devlog-schema",
                        format!("missing or empty string field `{key}`"),
                    );
                }
            }
        } else {
            push_err(
                &mut violations,
                "progress/config.json",
                "devlog-schema",
                "root must be a JSON object".to_owned(),
            );
        }
    }

    if let Some(val) = load_json(root, "progress/milestones.json", &mut violations) {
        checked += 1;
        validate_milestones(&val, &mut violations);
    }

    if let Some(val) = load_json(root, "progress/devlog/index.json", &mut violations) {
        checked += 1;
        checked += validate_devlog_index(root, &val, &mut violations);
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m0-adaptive-vram-trace.json",
        &mut violations,
    ) {
        checked += 1;
        validate_trace(
            &val,
            "progress/traces/m0-adaptive-vram-trace.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m1-loader-isa-telemetry.json",
        &mut violations,
    ) {
        checked += 1;
        validate_m1_flight_trace(
            &val,
            "progress/traces/m1-loader-isa-telemetry.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m2-rhi-oracle-telemetry.json",
        &mut violations,
    ) {
        checked += 1;
        validate_m1_flight_trace(
            &val,
            "progress/traces/m2-rhi-oracle-telemetry.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m2-live-gpu-bringup.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m2-live-gpu-bringup.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m3-live-vram-pressure.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m3-live-vram-pressure.json",
            &mut violations,
        );
        validate_m3_pressure_trace(
            &val,
            "progress/traces/m3-live-vram-pressure.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m4-shader-rayquery-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m4-shader-rayquery-hardware.json",
            &mut violations,
        );
        validate_m4_rayquery_trace(
            &val,
            "progress/traces/m4-shader-rayquery-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m4-shader-expanded-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m4-shader-expanded-hardware.json",
            &mut violations,
        );
        validate_m4_expanded_trace(
            &val,
            "progress/traces/m4-shader-expanded-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m4-shader-loops-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m4-shader-loops-hardware.json",
            &mut violations,
        );
        validate_m4_loops_trace(
            &val,
            "progress/traces/m4-shader-loops-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m4-shader-cache-ubo-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m4-shader-cache-ubo-hardware.json",
            &mut violations,
        );
        validate_m4_shader_cache_ubo_trace(
            &val,
            "progress/traces/m4-shader-cache-ubo-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m4-3d-graphics-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m4-3d-graphics-hardware.json",
            &mut violations,
        );
        validate_m4_3d_graphics_trace(
            &val,
            "progress/traces/m4-3d-graphics-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m4-4k-parity-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m4-4k-parity-hardware.json",
            &mut violations,
        );
        validate_m4_4k_parity_trace(
            &val,
            "progress/traces/m4-4k-parity-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m5-soak-abba-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m5-soak-abba-hardware.json",
            &mut violations,
        );
        validate_m5_soak_abba_trace(
            &val,
            "progress/traces/m5-soak-abba-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m5-30min-soak-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m5-30min-soak-hardware.json",
            &mut violations,
        );
        validate_m5_30min_soak_trace(
            &val,
            "progress/traces/m5-30min-soak-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m5-mt-vfs-runtime.json",
        &mut violations,
    ) {
        checked += 1;
        validate_flight_trace_with_source(
            &val,
            "progress/traces/m5-mt-vfs-runtime.json",
            "live_hardware",
            &mut violations,
        );
        validate_m5_mt_vfs_trace(
            &val,
            "progress/traces/m5-mt-vfs-runtime.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m5-e2e-vertical-slice-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m5-e2e-vertical-slice-hardware.json",
            &mut violations,
        );
        validate_m5_e2e_vertical_slice_trace(
            &val,
            "progress/traces/m5-e2e-vertical-slice-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m5-cmd-translate-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m5-cmd-translate-hardware.json",
            &mut violations,
        );
        validate_m5_cmd_translate_trace(
            &val,
            "progress/traces/m5-cmd-translate-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m5-render-graph-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m5-render-graph-hardware.json",
            &mut violations,
        );
        validate_m5_render_graph_trace(
            &val,
            "progress/traces/m5-render-graph-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m5-pm4-live-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m5-pm4-live-hardware.json",
            &mut violations,
        );
        validate_m5_pm4_live_trace(
            &val,
            "progress/traces/m5-pm4-live-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m6-first-boot-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m6-first-boot-hardware.json",
            &mut violations,
        );
        validate_m6_first_boot_trace(
            &val,
            "progress/traces/m6-first-boot-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m6-async-shader-pool-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m6-async-shader-pool-hardware.json",
            &mut violations,
        );
        validate_m6_async_shader_pool_trace(
            &val,
            "progress/traces/m6-async-shader-pool-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m6-hdr-drs-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m6-hdr-drs-hardware.json",
            &mut violations,
        );
        validate_m6_hdr_drs_trace(
            &val,
            "progress/traces/m6-hdr-drs-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m6-wave-ballot-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m6-wave-ballot-hardware.json",
            &mut violations,
        );
        validate_m6_wave_ballot_trace(
            &val,
            "progress/traces/m6-wave-ballot-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m6-csm-indirect-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m6-csm-indirect-hardware.json",
            &mut violations,
        );
        validate_m6_csm_indirect_trace(
            &val,
            "progress/traces/m6-csm-indirect-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m6-gpu-cull-hiz-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m6-gpu-cull-hiz-hardware.json",
            &mut violations,
        );
        validate_m6_gpu_cull_hiz_trace(
            &val,
            "progress/traces/m6-gpu-cull-hiz-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m6-tiled-ssao-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m6-tiled-ssao-hardware.json",
            &mut violations,
        );
        validate_m6_tiled_ssao_trace(
            &val,
            "progress/traces/m6-tiled-ssao-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m6-skinning-particles-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m6-skinning-particles-hardware.json",
            &mut violations,
        );
        validate_m6_skinning_particles_trace(
            &val,
            "progress/traces/m6-skinning-particles-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m6-taa-ibl-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m6-taa-ibl-hardware.json",
            &mut violations,
        );
        validate_m6_taa_ibl_trace(
            &val,
            "progress/traces/m6-taa-ibl-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m7-volumetric-ssr-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m7-volumetric-ssr-hardware.json",
            &mut violations,
        );
        validate_m7_volumetric_ssr_trace(
            &val,
            "progress/traces/m7-volumetric-ssr-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m7-rt-hybrid-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m7-rt-hybrid-hardware.json",
            &mut violations,
        );
        validate_m7_rt_hybrid_trace(
            &val,
            "progress/traces/m7-rt-hybrid-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m7-meshlet-lod-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m7-meshlet-lod-hardware.json",
            &mut violations,
        );
        validate_m7_meshlet_lod_trace(
            &val,
            "progress/traces/m7-meshlet-lod-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m7-full-stack-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m7-full-stack-hardware.json",
            &mut violations,
        );
        validate_m7_full_stack_trace(
            &val,
            "progress/traces/m7-full-stack-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m8-perf-matrix-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m8-perf-matrix-hardware.json",
            &mut violations,
        );
        validate_m8_perf_matrix_trace(
            &val,
            "progress/traces/m8-perf-matrix-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m8-upscaler-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m8-upscaler-hardware.json",
            &mut violations,
        );
        validate_m8_upscaler_trace(
            &val,
            "progress/traces/m8-upscaler-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m8-pe64-boot-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m8-pe64-boot-hardware.json",
            &mut violations,
        );
        validate_m8_pe64_boot_trace(
            &val,
            "progress/traces/m8-pe64-boot-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m8-d3d12-com-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m8-d3d12-com-hardware.json",
            &mut violations,
        );
        validate_m8_d3d12_com_trace(
            &val,
            "progress/traces/m8-d3d12-com-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m8-full-com-dxbc-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m8-full-com-dxbc-hardware.json",
            &mut violations,
        );
        validate_m8_full_com_dxbc_trace(
            &val,
            "progress/traces/m8-full-com-dxbc-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m8-external-pe64-exec-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m8-external-pe64-exec-hardware.json",
            &mut violations,
        );
        validate_m8_external_pe64_exec_trace(
            &val,
            "progress/traces/m8-external-pe64-exec-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m8-dxgi-vk-window-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m8-dxgi-vk-window-hardware.json",
            &mut violations,
        );
        validate_m8_dxgi_vk_window_trace(
            &val,
            "progress/traces/m8-dxgi-vk-window-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m8-entry41-windowed-exec-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m8-entry41-windowed-exec-hardware.json",
            &mut violations,
        );
        validate_m8_entry41_windowed_exec_trace(
            &val,
            "progress/traces/m8-entry41-windowed-exec-hardware.json",
            &mut violations,
        );
    }

    if let Some(val) = load_json(
        root,
        "progress/traces/m8-entry42-heavy-v04-hardware.json",
        &mut violations,
    ) {
        checked += 1;
        validate_live_hardware_trace(
            &val,
            "progress/traces/m8-entry42-heavy-v04-hardware.json",
            &mut violations,
        );
        validate_m8_entry42_heavy_v04_trace(
            &val,
            "progress/traces/m8-entry42-heavy-v04-hardware.json",
            &mut violations,
        );
    }

    if violations.is_empty() {
        Ok(checked)
    } else {
        Err(violations)
    }
}

fn load_json(root: &Path, rel: &str, violations: &mut Vec<Violation>) -> Option<JsonVal> {
    let full = root.join(rel);
    let text = match fs::read_to_string(&full) {
        Ok(t) => t,
        Err(err) => {
            violations.push(Violation {
                path: rel.to_owned(),
                rule: "devlog-missing",
                detail: format!("unable to read file: {err}"),
            });
            return None;
        }
    };
    match parse_json(&text) {
        Ok(v) => Some(v),
        Err(err) => {
            violations.push(Violation {
                path: rel.to_owned(),
                rule: "devlog-json",
                detail: err,
            });
            None
        }
    }
}

fn validate_milestones(val: &JsonVal, violations: &mut Vec<Violation>) {
    let path = "progress/milestones.json";
    let Some(obj) = val.as_obj() else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "root must be an object".to_owned(),
        });
        return;
    };
    let Some(arr) = obj.get("milestones").and_then(JsonVal::as_arr) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "missing `milestones` array".to_owned(),
        });
        return;
    };

    let mut seen_ids = Vec::new();
    for (idx, item) in arr.iter().enumerate() {
        let Some(m) = item.as_obj() else {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("milestones[{idx}] must be an object"),
            });
            continue;
        };
        if let Some(id) = get_str(m, "id") {
            seen_ids.push(id.to_owned());
        } else {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("milestones[{idx}] missing `id`"),
            });
        }
        if !has_non_empty_str(m, "title") || !has_non_empty_str(m, "exit_criteria") {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("milestones[{idx}] missing `title` or `exit_criteria`"),
            });
        }
        let status = get_str(m, "status").unwrap_or_default();
        if !matches!(status, "pass" | "in_progress" | "pending") {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("milestones[{idx}] invalid status `{status}`"),
            });
        }
        let Some(gates) = m.get("gates").and_then(JsonVal::as_arr) else {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("milestones[{idx}] missing `gates` array"),
            });
            continue;
        };
        if gates.is_empty() {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("milestones[{idx}] `gates` must not be empty"),
            });
        }
        for (g_idx, gate) in gates.iter().enumerate() {
            let Some(g) = gate.as_obj() else {
                violations.push(Violation {
                    path: path.to_owned(),
                    rule: "devlog-schema",
                    detail: format!("milestones[{idx}].gates[{g_idx}] must be an object"),
                });
                continue;
            };
            let g_status = get_str(g, "status").unwrap_or_default();
            if !has_non_empty_str(g, "id")
                || !has_non_empty_str(g, "label")
                || !has_non_empty_str(g, "acceptance_criteria")
                || !matches!(g_status, "pass" | "in_progress" | "pending")
            {
                violations.push(Violation {
                    path: path.to_owned(),
                    rule: "devlog-schema",
                    detail: format!("milestones[{idx}].gates[{g_idx}] invalid fields or status"),
                });
            }
        }
    }

    for expected in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"] {
        if !seen_ids.iter().any(|s| s == expected) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("missing milestone `{expected}`"),
            });
        }
    }
}

fn validate_devlog_index(root: &Path, val: &JsonVal, violations: &mut Vec<Violation>) -> usize {
    let path = "progress/devlog/index.json";
    let Some(obj) = val.as_obj() else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "root must be an object".to_owned(),
        });
        return 0;
    };
    let Some(entries) = obj.get("entries").and_then(JsonVal::as_arr) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "missing `entries` array".to_owned(),
        });
        return 0;
    };
    if entries.is_empty() {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "`entries` must contain at least one day entry".to_owned(),
        });
        return 0;
    }

    let mut count = 0usize;
    for (idx, item) in entries.iter().enumerate() {
        let Some(e) = item.as_obj() else {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("entries[{idx}] must be an object"),
            });
            continue;
        };
        let date = get_str(e, "date").unwrap_or_default();
        let file = get_str(e, "file").unwrap_or_default();
        if !is_valid_iso_date(date) || file.is_empty() || !has_non_empty_str(e, "title") {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("entries[{idx}] invalid date, file, or title"),
            });
            continue;
        }
        let entry_rel = format!("progress/devlog/{file}");
        if let Some(entry_val) = load_json(root, &entry_rel, violations) {
            count += 1;
            validate_devlog_entry(&entry_val, &entry_rel, date, violations);
        }
    }
    count
}

fn validate_devlog_entry(
    val: &JsonVal,
    path: &str,
    expected_date: &str,
    violations: &mut Vec<Violation>,
) {
    let Some(obj) = val.as_obj() else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "entry root must be an object".to_owned(),
        });
        return;
    };
    if get_str(obj, "date") != Some(expected_date) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: format!("entry date does not match index date `{expected_date}`"),
        });
    }
    for key in ["title", "stage", "summary"] {
        if !has_non_empty_str(obj, key) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("missing or empty string field `{key}`"),
            });
        }
    }
    if let Some(subs) = obj.get("subsystems").and_then(JsonVal::as_arr) {
        for sub in subs {
            let s = sub.as_str().unwrap_or_default();
            if !matches!(
                s,
                "Core" | "Loader" | "RHI" | "Bench" | "Infra" | "Research"
            ) {
                violations.push(Violation {
                    path: path.to_owned(),
                    rule: "devlog-schema",
                    detail: format!("unknown subsystem tag `{s}`"),
                });
            }
        }
    } else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "missing `subsystems` array".to_owned(),
        });
    }
    for key in ["shipped", "verified", "open_blockers", "next_day_focus"] {
        if obj.get(key).and_then(JsonVal::as_arr).is_none() {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("missing array field `{key}`"),
            });
        }
    }
}

fn validate_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "trace root must be an object".to_owned(),
        });
        return;
    };
    if get_str(obj, "source") != Some("synthetic_unit_harness") {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "synthetic trace must declare `source: \"synthetic_unit_harness\"`".to_owned(),
        });
    }
    let Some(samples) = obj.get("samples").and_then(JsonVal::as_arr) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "missing `samples` array".to_owned(),
        });
        return;
    };
    if samples.len() != 120 {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: format!("expected 120 trace samples, found {}", samples.len()),
        });
    }
    for (idx, item) in samples.iter().enumerate() {
        let Some(s) = item.as_obj() else {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("samples[{idx}] must be an object"),
            });
            continue;
        };
        for num_key in [
            "tick",
            "budget_mib",
            "used_mib",
            "external_load_mib",
            "pressure_0_1",
        ] {
            match s.get(num_key) {
                Some(JsonVal::Num(v)) if *v >= 0.0 => {
                    if num_key == "pressure_0_1" && *v > 1.0 {
                        violations.push(Violation {
                            path: path.to_owned(),
                            rule: "devlog-schema",
                            detail: format!("samples[{idx}].pressure_0_1 out of [0, 1] range"),
                        });
                    }
                }
                _ => {
                    violations.push(Violation {
                        path: path.to_owned(),
                        rule: "devlog-schema",
                        detail: format!("samples[{idx}] missing non-negative `{num_key}`"),
                    });
                }
            }
        }
        let tier = get_str(s, "tier").unwrap_or_default();
        if !matches!(tier, "Nominal" | "Elevated" | "Critical") {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("samples[{idx}] invalid tier `{tier}`"),
            });
        }
    }
}

fn validate_m1_flight_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    validate_flight_trace_with_source(val, path, "synthetic_unit_harness", violations);
}

fn validate_live_hardware_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    validate_flight_trace_with_source(val, path, "live_hardware", violations);
    if let Some(obj) = val.as_obj() {
        match obj.get("hardware_probe").and_then(JsonVal::as_obj) {
            Some(hp) => {
                for backend in ["vulkan", "d3d12"] {
                    if hp.get(backend).and_then(JsonVal::as_obj).is_none() {
                        violations.push(Violation {
                            path: path.to_owned(),
                            rule: "devlog-schema",
                            detail: format!("live hardware_probe missing `{backend}` object"),
                        });
                    }
                }
            }
            None => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: "live hardware trace missing `hardware_probe` object".to_owned(),
            }),
        }
    }
}

fn validate_flight_trace_with_source(
    val: &JsonVal,
    path: &str,
    expected_source: &str,
    violations: &mut Vec<Violation>,
) {
    let Some(obj) = val.as_obj() else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "flight telemetry root must be an object".to_owned(),
        });
        return;
    };
    if get_str(obj, "source") != Some(expected_source) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: format!("flight trace must declare `source: \"{expected_source}\"`"),
        });
    }
    match obj.get("rows_lost") {
        Some(JsonVal::Num(n)) if *n == 0.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "flight trace must declare `rows_lost: 0`".to_owned(),
        }),
    }
    for domain in ["provenance", "loader", "memory", "rhi", "hle"] {
        if obj.get(domain).and_then(JsonVal::as_obj).is_none() {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("flight trace missing `{domain}` object"),
            });
        }
    }
}

fn validate_m3_pressure_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    if obj.get("m3_streaming").and_then(JsonVal::as_obj).is_none() {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M3 live pressure trace missing `m3_streaming` object".to_owned(),
        });
    }
    match obj.get("samples").and_then(JsonVal::as_arr) {
        Some(samples) if samples.len() == 60 => {}
        Some(samples) => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: format!("expected 60 M3 samples, found {}", samples.len()),
        }),
        None => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M3 live pressure trace missing `samples` array".to_owned(),
        }),
    }
}

fn validate_m4_rayquery_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m4) = obj.get("m4_shader_rayquery").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 live RayQuery trace missing `m4_shader_rayquery` object".to_owned(),
        });
        return;
    };
    match m4.get("ssim") {
        Some(JsonVal::Num(s)) if *s >= 0.990 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 live RayQuery trace requires `ssim >= 0.990`".to_owned(),
        }),
    }
}

fn validate_m4_expanded_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m4) = obj.get("m4_shader_expanded").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 expanded shader trace missing `m4_shader_expanded` object".to_owned(),
        });
        return;
    };
    match m4.get("ssim") {
        Some(JsonVal::Num(s)) if *s >= 0.999 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 expanded shader trace requires `ssim >= 0.999`".to_owned(),
        }),
    }
    match m4.get("diff_pixels") {
        Some(JsonVal::Num(d)) if *d == 0.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 expanded shader trace requires `diff_pixels == 0`".to_owned(),
        }),
    }
    match m4.get("image_sample_ops") {
        Some(JsonVal::Num(n)) if *n >= 1.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 expanded shader trace requires `image_sample_ops >= 1`".to_owned(),
        }),
    }
    match m4.get("cfg_merges_inserted") {
        Some(JsonVal::Num(n)) if *n >= 1.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 expanded shader trace requires `cfg_merges_inserted >= 1`".to_owned(),
        }),
    }
}

fn validate_m4_loops_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m4) = obj.get("m4_shader_loops").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 loop shader trace missing `m4_shader_loops` object".to_owned(),
        });
        return;
    };
    match m4.get("loop_merge_count") {
        Some(JsonVal::Num(n)) if *n >= 1.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 loop shader trace requires `loop_merge_count >= 1`".to_owned(),
        }),
    }
    match m4.get("diff_elements") {
        Some(JsonVal::Num(d)) if *d == 0.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 loop shader trace requires `diff_elements == 0`".to_owned(),
        }),
    }
}

fn validate_m4_3d_graphics_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m4) = obj.get("m4_3d_graphics").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 3D graphics trace missing `m4_3d_graphics` object".to_owned(),
        });
        return;
    };
    match m4.get("ssim") {
        Some(JsonVal::Num(s)) if *s >= 0.995 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 3D graphics trace requires `ssim >= 0.995`".to_owned(),
        }),
    }
    match m4.get("depth_occlusion_inversions") {
        Some(JsonVal::Num(d)) if *d == 0.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 3D graphics trace requires `depth_occlusion_inversions == 0`".to_owned(),
        }),
    }
    match m4.get("readback_cap_hits") {
        Some(JsonVal::Num(c)) if *c == 0.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 3D graphics trace requires `readback_cap_hits == 0`".to_owned(),
        }),
    }
}

fn validate_m4_4k_parity_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    if obj
        .get("swapchain_display_probe")
        .and_then(JsonVal::as_obj)
        .is_none()
    {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 4K parity trace missing `swapchain_display_probe` object".to_owned(),
        });
    }
    let Some(m4) = obj.get("m4_4k_parity").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 4K parity trace missing `m4_4k_parity` object".to_owned(),
        });
        return;
    };
    for mode in ["rt_off", "rt_on"] {
        let Some(run) = m4.get(mode).and_then(JsonVal::as_obj) else {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M4 4K parity trace missing `m4_4k_parity.{mode}`"),
            });
            continue;
        };
        if get_str(run, "resolution") != Some("3840x2160") {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M4 4K parity `{mode}` must report `resolution: \"3840x2160\"`"),
            });
        }
        match run.get("ssim") {
            Some(JsonVal::Num(s)) if *s >= 0.990 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M4 4K parity `{mode}` requires `ssim >= 0.990`"),
            }),
        }
    }
}

fn validate_m5_soak_abba_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(soak) = obj.get("m5_soak").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 soak trace missing `m5_soak` object".to_owned(),
        });
        return;
    };
    match soak.get("recovery_cycles_completed") {
        Some(JsonVal::Num(c)) if *c >= 3.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 soak trace requires `recovery_cycles_completed >= 3`".to_owned(),
        }),
    }
    if get_str(soak, "watchdog_verdict") != Some("Healthy") {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 soak trace requires `watchdog_verdict: \"Healthy\"`".to_owned(),
        });
    }
    let Some(abba) = obj.get("abba_benchmark").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 soak trace missing `abba_benchmark` object".to_owned(),
        });
        return;
    };
    match abba.get("pairs_n") {
        Some(JsonVal::Num(n)) if *n >= 3.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 ABBA benchmark requires `pairs_n >= 3`".to_owned(),
        }),
    }
}

fn validate_m5_30min_soak_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(soak) = obj.get("m5_30min_soak").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 30-min soak trace missing `m5_30min_soak` object".to_owned(),
        });
        return;
    };
    match soak.get("duration_secs") {
        Some(JsonVal::Num(d)) if *d >= 1795.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 30-min soak trace requires `duration_secs >= 1795`".to_owned(),
        }),
    }
    match soak.get("recovery_cycles_completed") {
        Some(JsonVal::Num(c)) if *c >= 6.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 30-min soak trace requires `recovery_cycles_completed >= 6`".to_owned(),
        }),
    }
    if get_str(soak, "watchdog_verdict") != Some("Healthy") {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 30-min soak trace requires `watchdog_verdict: \"Healthy\"`".to_owned(),
        });
    }
    match obj.get("samples").and_then(JsonVal::as_arr) {
        Some(samples) if samples.len() == 31 => {}
        Some(samples) => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: format!("expected 31 M5 30-min samples, found {}", samples.len()),
        }),
        None => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 30-min soak trace missing `samples` array".to_owned(),
        }),
    }
}

fn validate_m4_shader_cache_ubo_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m4) = obj.get("m4_shader_cache_ubo").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 shader cache + UBO trace missing `m4_shader_cache_ubo` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("cache_hits", 1.0),
        ("cache_misses", 1.0),
        ("corrupt_evictions", 1.0),
        ("ubo_param_sets", 2.0),
        ("cold_compile_us", 1.0),
        ("warm_load_us", 1.0),
    ] {
        match m4.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M4 shader cache + UBO trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    match m4.get("diff_elements") {
        Some(JsonVal::Num(d)) if *d == 0.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M4 shader cache + UBO trace requires `diff_elements == 0`".to_owned(),
        }),
    }
}

fn validate_m5_mt_vfs_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m5) = obj.get("m5_mt_vfs").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 multi-thread/VFS runtime trace missing `m5_mt_vfs` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("worker_threads", 4.0),
        ("async_vfs_reads", 8.0),
        ("sha256_verified", 8.0),
        ("traversal_denied", 1.0),
        ("seh_unwind_entries", 1.0),
    ] {
        match m5.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M5 multi-thread/VFS trace requires `{key} >= {min_val}`"),
            }),
        }
    }
}

fn validate_m5_e2e_vertical_slice_trace(
    val: &JsonVal,
    path: &str,
    violations: &mut Vec<Violation>,
) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(e2e) = obj.get("m5_e2e_vertical_slice").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 E2E trace missing `m5_e2e_vertical_slice` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("crates_united", 8.0),
        ("frame_count", 3.0),
        ("distinct_frame_sha256_count", 3.0),
        ("stage1_worker_threads", 4.0),
        ("stage2_sha256_verified", 5.0),
        ("stage3_cache_hits", 2.0),
    ] {
        match e2e.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M5 E2E trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    if get_str(e2e, "watchdog_verdict") != Some("Healthy") {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 E2E trace requires `watchdog_verdict: \"Healthy\"`".to_owned(),
        });
    }
    match e2e.get("readback_cap_hits") {
        Some(JsonVal::Num(c)) if *c == 0.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 E2E trace requires `readback_cap_hits == 0`".to_owned(),
        }),
    }
    match e2e.get("frames").and_then(JsonVal::as_arr) {
        Some(frames) if frames.len() >= 3 => {
            for (idx, item) in frames.iter().enumerate() {
                let Some(fr) = item.as_obj() else {
                    continue;
                };
                match fr.get("ssim") {
                    Some(JsonVal::Num(s)) if *s >= 0.995 => {}
                    _ => violations.push(Violation {
                        path: path.to_owned(),
                        rule: "devlog-schema",
                        detail: format!("M5 E2E frame[{idx}] requires `ssim >= 0.995`"),
                    }),
                }
                match fr.get("depth_occlusion_inversions") {
                    Some(JsonVal::Num(d)) if *d == 0.0 => {}
                    _ => violations.push(Violation {
                        path: path.to_owned(),
                        rule: "devlog-schema",
                        detail: format!(
                            "M5 E2E frame[{idx}] requires `depth_occlusion_inversions == 0`"
                        ),
                    }),
                }
            }
        }
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 E2E trace requires `frames` array with at least 3 frames".to_owned(),
        }),
    }
}

fn validate_m5_cmd_translate_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(ct) = obj.get("m5_cmd_translate").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 cmd-translate trace missing `m5_cmd_translate` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("draw_calls", 3.0),
        ("compute_dispatches", 1.0),
        ("render_passes", 1.0),
        ("emitted_barriers", 1.0),
        ("coalesced_barriers", 1.0),
        ("compute_verified_elements", 64.0),
    ] {
        match ct.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M5 cmd-translate trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    match ct.get("ssim") {
        Some(JsonVal::Num(s)) if *s >= 0.995 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 cmd-translate trace requires `ssim >= 0.995`".to_owned(),
        }),
    }
    for zero_key in [
        "depth_occlusion_inversions",
        "barrier_validation_errors",
        "compute_diff_elements",
    ] {
        match ct.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M5 cmd-translate trace requires `{zero_key} == 0`"),
            }),
        }
    }
}

fn validate_m5_render_graph_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(rg) = obj.get("m5_render_graph").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 render-graph trace missing `m5_render_graph` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("pass_count", 3.0),
        ("emitted_barriers", 6.0),
        ("coalesced_barriers", 1.0),
        ("indirect_draw_count", 2.0),
        ("shadowed_pixel_count", 5000.0),
        ("lit_ground_pixel_count", 20000.0),
        ("shadow_contrast_ratio", 2.5),
    ] {
        match rg.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M5 render-graph trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    match rg.get("ssim") {
        Some(JsonVal::Num(s)) if *s >= 0.995 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 render-graph trace requires `ssim >= 0.995`".to_owned(),
        }),
    }
    for zero_key in ["depth_occlusion_inversions", "readback_cap_hits"] {
        match rg.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M5 render-graph trace requires `{zero_key} == 0`"),
            }),
        }
    }
}

fn validate_m5_pm4_live_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(pm4) = obj.get("m5_pm4_live").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 PM4 live trace missing `m5_pm4_live` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("pm4_packet_count", 10.0),
        ("root_total_dwords", 64.0),
        ("root_inline_bytes", 112.0),
        ("root_spill_bytes", 144.0),
        ("indirect_clamped_draws", 1.0),
        ("indirect_passed_draws", 2.0),
    ] {
        match pm4.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M5 PM4 live trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    match pm4.get("ssim") {
        Some(JsonVal::Num(s)) if *s >= 0.999 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M5 PM4 live trace requires `ssim >= 0.999`".to_owned(),
        }),
    }
    for zero_key in [
        "root_diff_dwords",
        "depth_occlusion_inversions",
        "readback_cap_hits",
    ] {
        match pm4.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M5 PM4 live trace requires `{zero_key} == 0`"),
            }),
        }
    }
}

fn validate_m6_first_boot_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m6) = obj.get("m6_first_boot").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 first-boot trace missing `m6_first_boot` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("crates_united", 8.0),
        ("frames_presented", 60.0),
        ("phase2_vfs_assets_streamed", 6.0),
        ("phase2_splash_nv12_frames", 3.0),
        ("phase3_pso_hit_rate_pct", 95.0),
        ("phase4_audio_frames_written", 48_000.0),
    ] {
        match m6.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 first-boot trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    for zero_key in [
        "phase3_root_diff_dwords",
        "phase3_pool_ring_exhaustions",
        "phase4_audio_underruns",
        "phase4_readback_cap_hits",
    ] {
        match m6.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 first-boot trace requires `{zero_key} == 0`"),
            }),
        }
    }
    let Some(kfs) = m6.get("keyframes").and_then(JsonVal::as_arr) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 first-boot trace missing `keyframes` array".to_owned(),
        });
        return;
    };
    if kfs.len() < 3 {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 first-boot trace requires at least 3 verified keyframes".to_owned(),
        });
    }
    for (idx, kf) in kfs.iter().enumerate() {
        let Some(kobj) = kf.as_obj() else {
            continue;
        };
        match kobj.get("ssim") {
            Some(JsonVal::Num(s)) if *s >= 0.999 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 keyframe[{idx}] requires `ssim >= 0.999`"),
            }),
        }
    }
}

fn validate_m6_async_shader_pool_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m6) = obj.get("m6_async_shader_pool").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 async shader pool trace missing `m6_async_shader_pool` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("frames_rendered", 180.0),
        ("worker_threads", 4.0),
        ("distinct_shaders", 32.0),
        ("dedup_hits", 16.0),
        ("warm_cache_hits", 32.0),
        ("vk_shader_modules_created", 32.0),
        ("ssim", 0.999),
        ("warm_speedup_x", 1.01),
    ] {
        match m6.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 async shader pool trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    for zero_key in [
        "warm_cache_misses",
        "draw_thread_compile_stalls",
        "depth_occlusion_inversions",
    ] {
        match m6.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 async shader pool trace requires `{zero_key} == 0`"),
            }),
        }
    }
    match m6.get("crash_bundle_sanitized") {
        Some(JsonVal::Bool) => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 async shader pool trace requires boolean `crash_bundle_sanitized`"
                .to_owned(),
        }),
    }
}

fn validate_m6_hdr_drs_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m6) = obj.get("m6_hdr_drs").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 HDR+DRS trace missing `m6_hdr_drs` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("frames_rendered", 60.0),
        ("peak_hdr_luminance", 2.5),
        ("hdr_pixels_above_250", 1.0),
        ("bloom_halo_contrast_ratio", 5.0),
        ("ssim_final_100", 0.998),
        ("final_scale", 0.99),
    ] {
        match m6.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 HDR+DRS trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    for zero_key in ["image_reallocations", "depth_occlusion_inversions"] {
        match m6.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 HDR+DRS trace requires `{zero_key} == 0`"),
            }),
        }
    }
}

fn validate_m6_wave_ballot_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m6) = obj.get("m6_wave_ballot").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 Wave Ballot trace missing `m6_wave_ballot` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("reported_subgroup_size", 32.0),
        ("lane_count", 64.0),
        ("rdna2_instructions", 16.0),
        ("spirv_words", 300.0),
        ("wave64_ops_lowered", 4.0),
    ] {
        match m6.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 Wave Ballot trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    for zero_key in ["ballot_mismatches", "bit_count_mismatches"] {
        match m6.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 Wave Ballot trace requires `{zero_key} == 0`"),
            }),
        }
    }
    match m6.get("max_abs_diff") {
        Some(JsonVal::Num(n)) if *n <= 1e-4 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 Wave Ballot trace requires `max_abs_diff <= 1e-4`".to_owned(),
        }),
    }
}

fn validate_m6_csm_indirect_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m6) = obj.get("m6_csm_indirect").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 CSM+Indirect trace missing `m6_csm_indirect` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("cascade_count", 2.0),
        ("pcf_tap_count", 9.0),
        ("indirect_compute_dispatches", 1.0),
        ("clamped_dispatches", 1.0),
        ("proof_threads_verified", 256.0),
        ("near_shadow_px", 1.0),
        ("far_shadow_px", 1.0),
        ("soft_pcf_edge_px", 1.0),
        ("ssim", 0.999),
    ] {
        match m6.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 CSM+Indirect trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    match m6.get("depth_occlusion_inversions") {
        Some(JsonVal::Num(n)) if *n == 0.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 CSM+Indirect trace requires `depth_occlusion_inversions == 0`".to_owned(),
        }),
    }
}

fn validate_m6_gpu_cull_hiz_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m6) = obj.get("m6_gpu_cull_hiz").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 GPU Cull+Hi-Z trace missing `m6_gpu_cull_hiz` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("hiz_mip_levels", 11.0),
        ("total_instances", 256.0),
        ("frustum_culled", 1.0),
        ("hiz_occluded", 1.0),
        ("surviving_drawn", 1.0),
        ("indirect_instance_count", 1.0),
        ("ssim_vs_unculled", 0.9995),
    ] {
        match m6.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 GPU Cull+Hi-Z trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    for zero_key in ["diff_pixels", "depth_occlusion_inversions"] {
        match m6.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 GPU Cull+Hi-Z trace requires `{zero_key} == 0`"),
            }),
        }
    }
}

fn validate_m6_tiled_ssao_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m6) = obj.get("m6_tiled_ssao").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 Tiled+SSAO trace missing `m6_tiled_ssao` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("total_tiles", 3600.0),
        ("light_count", 64.0),
        ("ssao_crevice_contrast", 1.3),
        ("ssim_vs_unculled", 0.9995),
    ] {
        match m6.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 Tiled+SSAO trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    match m6.get("avg_lights_per_tile") {
        Some(JsonVal::Num(n)) if *n > 0.0 && *n < 32.0 => {}
        _ => violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 Tiled+SSAO trace requires `0.0 < avg_lights_per_tile < 32.0`".to_owned(),
        }),
    }
    for zero_key in [
        "diff_pixels",
        "nan_inf_pixels",
        "depth_occlusion_inversions",
    ] {
        match m6.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 Tiled+SSAO trace requires `{zero_key} == 0`"),
            }),
        }
    }
}

fn validate_m6_skinning_particles_trace(
    val: &JsonVal,
    path: &str,
    violations: &mut Vec<Violation>,
) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m6) = obj.get("m6_skinning_particles").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 Skinning+Particles trace missing `m6_skinning_particles` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("bone_count", 16.0),
        ("vertex_count", 2000.0),
        ("frames_simulated", 30.0),
        ("particle_count", 4096.0),
        ("live_particles_drawn", 1.0),
        ("indirect_vertex_count", 6.0),
        ("particle_bounces", 1.0),
        ("particle_respawns", 1.0),
        ("ssim_vs_cpu_ref", 0.9995),
    ] {
        match m6.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 Skinning+Particles trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    for (key, max_val) in [("max_pos_error", 1e-4), ("max_normal_error", 1e-4)] {
        match m6.get(key) {
            Some(JsonVal::Num(n)) if *n < max_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 Skinning+Particles trace requires `{key} < {max_val}`"),
            }),
        }
    }
    for zero_key in [
        "oob_bone_indices",
        "skin_nan_inf_count",
        "nan_inf_pixels",
        "depth_occlusion_inversions",
    ] {
        match m6.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 Skinning+Particles trace requires `{zero_key} == 0`"),
            }),
        }
    }
}

fn validate_m6_taa_ibl_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m6) = obj.get("m6_taa_ibl").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M6 TAA+IBL trace missing `m6_taa_ibl` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("width", 1280.0),
        ("height", 720.0),
        ("frames_accumulated", 16.0),
        ("cubemap_size", 64.0),
        ("cubemap_mip_levels", 5.0),
        ("triangle_count", 200.0),
        ("ssim_vs_4xssaa", 0.995),
        ("edge_aliasing_reduction_pct", 5.0),
        ("motion_pixels_nonzero", 1000.0),
        ("ibl_skybox_luma_mean", 0.1),
        ("ibl_specular_luma_mean", 0.05),
    ] {
        match m6.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 TAA+IBL trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    for zero_key in [
        "wake_ghost_pixels",
        "nan_inf_pixels",
        "depth_occlusion_inversions",
    ] {
        match m6.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M6 TAA+IBL trace requires `{zero_key} == 0`"),
            }),
        }
    }
}

fn validate_m7_volumetric_ssr_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m7) = obj.get("m7_volumetric_ssr").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M7 Volumetric+SSR trace missing `m7_volumetric_ssr` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("width", 1280.0),
        ("height", 720.0),
        ("volumetric_steps", 32.0),
        ("ssr_max_steps", 64.0),
        ("triangle_count", 400.0),
        ("ssr_hit_pixels", 40_001.0),
        ("volumetric_shaft_contrast_ratio", 1.5),
        ("ssim_vs_oracle", 0.999),
    ] {
        match m7.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M7 Volumetric+SSR trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    for zero_key in ["nan_inf_pixels", "depth_occlusion_inversions"] {
        match m7.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M7 Volumetric+SSR trace requires `{zero_key} == 0`"),
            }),
        }
    }
}

fn validate_m7_rt_hybrid_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m7) = obj.get("m7_rt_hybrid").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M7 RT Hybrid trace missing `m7_rt_hybrid` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("width", 1280.0),
        ("height", 720.0),
        ("blas_count", 4.0),
        ("tlas_instance_count", 8.0),
        ("total_tlas_triangles", 200.0),
        ("shadowed_pixels_gpu", 20_000.0),
        ("reflection_hit_pixels_gpu", 80_000.0),
        ("offscreen_arch_reflection_hits_gpu", 2_000.0),
        ("shadow_contrast_ratio", 1.3),
        ("ssim_vs_oracle", 0.999),
    ] {
        match m7.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M7 RT Hybrid trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    for zero_key in [
        "offscreen_arch_primary_pixels",
        "nan_inf_pixels",
        "depth_occlusion_inversions",
    ] {
        match m7.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M7 RT Hybrid trace requires `{zero_key} == 0`"),
            }),
        }
    }
}

fn validate_m7_meshlet_lod_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m7) = obj.get("m7_meshlet_lod").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M7 Meshlet LOD trace missing `m7_meshlet_lod` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("width", 1280.0),
        ("height", 720.0),
        ("object_count", 32.0),
        ("active_lod_meshlets", 256.0),
        ("lod0_clusters_active", 1.0),
        ("lod1_clusters_active", 1.0),
        ("lod2_clusters_active", 1.0),
        ("frustum_culled_clusters", 1.0),
        ("backface_culled_clusters", 1.0),
        ("surviving_meshlets_drawn", 1.0),
        ("triangle_savings_vs_lod0_pct", 40.0),
        ("triangle_savings_vs_active_lod_pct", 40.0),
        ("ssim_vs_unculled", 0.999),
    ] {
        match m7.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M7 Meshlet LOD trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    for zero_key in [
        "diff_pixels_vs_unculled",
        "nan_inf_pixels",
        "depth_occlusion_inversions",
    ] {
        match m7.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M7 Meshlet LOD trace requires `{zero_key} == 0`"),
            }),
        }
    }
}

fn validate_m7_full_stack_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m7) = obj.get("m7_full_stack").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M7 Full-Stack trace missing `m7_full_stack` object".to_owned(),
        });
        return;
    };
    for (key, min_val) in [
        ("width", 1280.0),
        ("height", 720.0),
        ("frames_rendered", 120.0),
        ("blas_count", 4.0),
        ("tlas_instance_count", 10.0),
        ("shadowed_pixels_last_frame", 20_000.0),
        ("rt_reflection_hits_last_frame", 50_000.0),
        ("offscreen_arch_rt_hits_last_frame", 1_000.0),
        ("volumetric_shaft_pixels_last_frame", 50_000.0),
        ("shader_pool_shaders_compiled", 32.0),
        ("audio_sample_rate_hz", 48_000.0),
        ("audio_voices", 4.0),
        ("audio_frames_mixed", 96_000.0),
        ("audio_frames_drained", 96_000.0),
        ("pacing_avg_fps", 55.0),
        ("non_zero_pixels", 800_000.0),
    ] {
        match m7.get(key) {
            Some(JsonVal::Num(n)) if *n >= min_val => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M7 Full-Stack trace requires `{key} >= {min_val}`"),
            }),
        }
    }
    for zero_key in [
        "drs_image_reallocations",
        "shader_pool_draw_stalls",
        "audio_underruns",
        "audio_overruns",
        "audio_clipped_samples",
        "audio_nan_inf_samples",
        "nan_inf_pixels",
        "depth_occlusion_inversions",
    ] {
        match m7.get(zero_key) {
            Some(JsonVal::Num(n)) if *n == 0.0 => {}
            _ => violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M7 Full-Stack trace requires `{zero_key} == 0`"),
            }),
        }
    }
    if get_str(m7, "watchdog_verdict") != Some("Healthy") {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M7 Full-Stack trace requires `watchdog_verdict == \"Healthy\"`".to_owned(),
        });
    }
}

fn validate_m8_perf_matrix_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(m8) = obj.get("m8_perf_matrix").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Perf Matrix trace missing `m8_perf_matrix` object".to_owned(),
        });
        return;
    };
    for sub in ["device_profile", "adaptive_plan", "frame_arena"] {
        if m8.get(sub).and_then(JsonVal::as_obj).is_none() {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 Perf Matrix trace missing `{sub}` object"),
            });
        }
    }
    if let Some(fa) = m8.get("frame_arena").and_then(JsonVal::as_obj) {
        if !matches!(
            fa.get("reallocations_during_steady_state"),
            Some(JsonVal::Num(n)) if *n == 0.0
        ) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: "M8 FrameArena requires `reallocations_during_steady_state == 0`"
                    .to_owned(),
            });
        }
        if !matches!(fa.get("measured_frames"), Some(JsonVal::Num(n)) if *n == 5000.0) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: "M8 FrameArena requires `measured_frames == 5000`".to_owned(),
            });
        }
    }
    let Some(cells) = m8.get("cells").and_then(JsonVal::as_arr) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Perf Matrix trace missing `cells` array".to_owned(),
        });
        return;
    };
    if cells.len() != 6 {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: format!(
                "M8 Perf Matrix trace requires 6 cells, found {}",
                cells.len()
            ),
        });
        return;
    }
    for (idx, item) in cells.iter().enumerate() {
        let Some(c) = item.as_obj() else {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 Perf Matrix cells[{idx}] must be an object"),
            });
            continue;
        };
        for key in ["avg_fps", "p1_low_fps", "p01_low_fps", "gpu_mean_ms"] {
            match c.get(key) {
                Some(JsonVal::Num(n)) if *n > 0.0 => {}
                _ => violations.push(Violation {
                    path: path.to_owned(),
                    rule: "devlog-schema",
                    detail: format!("M8 Perf Matrix cells[{idx}] requires `{key} > 0`"),
                }),
            }
        }
        if !matches!(c.get("nan_inf_pixels"), Some(JsonVal::Num(n)) if *n == 0.0) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 Perf Matrix cells[{idx}] requires `nan_inf_pixels == 0`"),
            });
        }
    }
}

fn validate_m8_upscaler_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(up) = obj.get("m8_upscaler").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Upscaler trace missing `m8_upscaler` object".to_owned(),
        });
        return;
    };
    if !matches!(up.get("speedup_vs_native_4k"), Some(JsonVal::Num(n)) if *n >= 1.5) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Upscaler requires `speedup_vs_native_4k >= 1.5`".to_owned(),
        });
    }
    if !matches!(up.get("ssim_vs_native_4k"), Some(JsonVal::Num(n)) if *n >= 0.985) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Upscaler requires `ssim_vs_native_4k >= 0.985`".to_owned(),
        });
    }
    for sub in ["native_4k", "quality_upscaled"] {
        let Some(p) = up.get(sub).and_then(JsonVal::as_obj) else {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 Upscaler trace missing `{sub}` object"),
            });
            continue;
        };
        if !matches!(p.get("nan_inf_pixels"), Some(JsonVal::Num(n)) if *n == 0.0) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 Upscaler `{sub}` requires `nan_inf_pixels == 0`"),
            });
        }
        if !matches!(p.get("non_zero_pixels"), Some(JsonVal::Num(n)) if *n == 8_294_400.0) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 Upscaler `{sub}` requires 4K `non_zero_pixels == 8294400`"),
            });
        }
    }
}

fn validate_m8_pe64_boot_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(boot) = obj.get("m8_pe64_boot").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 PE64 Boot trace missing `m8_pe64_boot` object".to_owned(),
        });
        return;
    };
    for key in [
        "exit_code",
        "wx_violations",
        "unsupported_imports",
        "xmem_leaked_bytes",
        "audio_underruns",
    ] {
        if !matches!(boot.get(key), Some(JsonVal::Num(n)) if *n == 0.0) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 PE64 Boot requires `{key} == 0`"),
            });
        }
    }
    if !matches!(boot.get("gpu_ssim"), Some(JsonVal::Num(n)) if *n >= 0.99) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 PE64 Boot requires `gpu_ssim >= 0.99`".to_owned(),
        });
    }
}

fn validate_m8_d3d12_com_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(com) = obj.get("m8_d3d12_com").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 D3D12 COM trace missing `m8_d3d12_com` object".to_owned(),
        });
        return;
    };
    for key in [
        "exit_code",
        "live_com_objects",
        "validation_errors",
        "wx_violations",
    ] {
        if !matches!(com.get(key), Some(JsonVal::Num(n)) if *n == 0.0) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 D3D12 COM requires `{key} == 0`"),
            });
        }
    }
    if !matches!(com.get("draws_executed"), Some(JsonVal::Num(n)) if *n >= 1.0) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 D3D12 COM requires `draws_executed >= 1`".to_owned(),
        });
    }
    if !matches!(com.get("gpu_ssim"), Some(JsonVal::Num(n)) if *n >= 0.995) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 D3D12 COM requires `gpu_ssim >= 0.995`".to_owned(),
        });
    }
}

fn validate_m8_full_com_dxbc_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(fc) = obj.get("m8_full_com_dxbc").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Full COM + DXBC trace missing `m8_full_com_dxbc` object".to_owned(),
        });
        return;
    };
    for key in [
        "exit_code",
        "d3d12_live_com_objects",
        "audio_input_live_com_objects",
        "validation_errors",
        "wx_violations",
        "audio_underruns",
    ] {
        if !matches!(fc.get(key), Some(JsonVal::Num(n)) if *n == 0.0) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 Full COM + DXBC requires `{key} == 0`"),
            });
        }
    }
    for (key, min_val) in [
        ("dxbc_shaders_lowered", 4.0),
        ("dxbc_cache_hits", 2.0),
        ("draws_executed", 1.0),
        ("gpu_ssim", 0.995),
        ("audio_samples_played", 480.0),
    ] {
        if !matches!(fc.get(key), Some(JsonVal::Num(n)) if *n >= min_val) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 Full COM + DXBC requires `{key} >= {min_val}`"),
            });
        }
    }
}

fn validate_m8_external_pe64_exec_trace(
    val: &JsonVal,
    path: &str,
    violations: &mut Vec<Violation>,
) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(ext) = obj.get("m8_external_pe64_exec").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 External PE64 Exec trace missing `m8_external_pe64_exec` object".to_owned(),
        });
        return;
    };
    if !matches!(ext.get("native_executed"), Some(JsonVal::Bool)) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 External PE64 Exec requires `native_executed` boolean".to_owned(),
        });
    }
    if !matches!(ext.get("binary_name"), Some(JsonVal::Str(s)) if s == "LayerBench.exe") {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 External PE64 Exec requires `binary_name == \"LayerBench.exe\"`".to_owned(),
        });
    }
    for key in ["unresolved_imports", "wx_violations", "rows_lost"] {
        if !matches!(ext.get(key), Some(JsonVal::Num(n)) if *n == 0.0) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 External PE64 Exec requires `{key} == 0`"),
            });
        }
    }
    for (key, min_val) in [
        ("section_count", 9.0),
        ("total_imports", 200.0),
        ("relocs_applied", 1000.0),
        ("seh_unwind_entries", 1000.0),
        ("hle_calls_recorded", 100.0),
        ("host_forwarded_calls_recorded", 10000.0),
    ] {
        if !matches!(ext.get(key), Some(JsonVal::Num(n)) if *n >= min_val) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 External PE64 Exec requires `{key} >= {min_val}`"),
            });
        }
    }
}

fn validate_m8_dxgi_vk_window_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(win) = obj.get("m8_dxgi_vk_window").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 DXGI Window trace missing `m8_dxgi_vk_window` object".to_owned(),
        });
        return;
    };
    if !matches!(win.get("live_gpu"), Some(JsonVal::Bool)) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 DXGI Window requires `live_gpu` boolean".to_owned(),
        });
    }
    for key in [
        "validation_errors",
        "runtime_errors",
        "live_com_objects",
        "placed_heap_fallback_count",
    ] {
        if !matches!(win.get(key), Some(JsonVal::Num(n)) if *n == 0.0) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 DXGI Window requires `{key} == 0`"),
            });
        }
    }
    for (key, min_val) in [
        ("frames_presented", 64.0),
        ("resize_events", 3.0),
        ("zero_extent_resize_survivals", 1.0),
        ("swapchain_recreate_count", 2.0),
        ("dxil_shaders_lowered", 4.0),
        ("dxil_cache_hits", 2.0),
        ("placed_heap_bound_count", 1.0),
        ("cross_queue_fence_signals", 69.0),
        ("cross_queue_fence_completed", 69.0),
        ("capture_foreground_pixels", 10_000.0),
    ] {
        if !matches!(win.get(key), Some(JsonVal::Num(n)) if *n >= min_val) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 DXGI Window requires `{key} >= {min_val}`"),
            });
        }
    }
}

fn validate_m8_entry41_windowed_exec_trace(
    val: &JsonVal,
    path: &str,
    violations: &mut Vec<Violation>,
) {
    validate_m8_external_pe64_exec_trace(val, path, violations);
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(win) = obj.get("m8_windowed_exec").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Entry #41 trace missing `m8_windowed_exec` object".to_owned(),
        });
        return;
    };
    if !matches!(win.get("is_headless_fallback"), Some(JsonVal::Bool)) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Entry #41 requires `is_headless_fallback` boolean".to_owned(),
        });
    }
    if !matches!(win.get("live_com_objects_leaked"), Some(JsonVal::Num(n)) if *n == 0.0) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Entry #41 requires `live_com_objects_leaked == 0`".to_owned(),
        });
    }
    for (key, min_val) in [
        ("frames_presented", 60.0),
        ("total_com_presents", 60.0),
        ("blit_count", 60.0),
        ("capture_non_black_pixels", 100_000.0),
    ] {
        if !matches!(win.get(key), Some(JsonVal::Num(n)) if *n >= min_val) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 Entry #41 requires `{key} >= {min_val}`"),
            });
        }
    }
    let Some(matrix) = obj
        .get("m8_native_vs_anotherlayer_matrix")
        .and_then(JsonVal::as_obj)
    else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Entry #41 trace missing `m8_native_vs_anotherlayer_matrix` object"
                .to_owned(),
        });
        return;
    };
    for (key, exact) in [
        ("conformance_suites_passed", 8.0),
        ("conformance_checks_passed", 86.0),
        ("anotherlayer_hle_errors", 0.0),
        ("anotherlayer_rows_lost", 0.0),
    ] {
        if !matches!(matrix.get(key), Some(JsonVal::Num(n)) if (*n - exact).abs() < f64::EPSILON) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 Entry #41 matrix requires `{key} == {exact}`"),
            });
        }
    }
    if !matches!(matrix.get("results"), Some(JsonVal::Arr(arr)) if arr.len() >= 8) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Entry #41 matrix requires 8 resolution rows in `results`".to_owned(),
        });
    }
}

fn validate_m8_entry42_heavy_v04_trace(val: &JsonVal, path: &str, violations: &mut Vec<Violation>) {
    validate_m8_external_pe64_exec_trace(val, path, violations);
    let Some(obj) = val.as_obj() else {
        return;
    };
    let Some(win) = obj.get("m8_windowed_exec").and_then(JsonVal::as_obj) else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Entry #42 trace missing `m8_windowed_exec` object".to_owned(),
        });
        return;
    };
    if !matches!(win.get("is_headless_fallback"), Some(JsonVal::Bool)) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Entry #42 requires `is_headless_fallback` boolean".to_owned(),
        });
    }
    if !matches!(win.get("live_com_objects_leaked"), Some(JsonVal::Num(n)) if *n == 0.0) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Entry #42 requires `live_com_objects_leaked == 0`".to_owned(),
        });
    }
    for (key, min_val) in [
        ("frames_presented", 45.0),
        ("total_com_presents", 45.0),
        ("blit_count", 45.0),
        ("capture_non_black_pixels", 1_000_000.0),
    ] {
        if !matches!(win.get(key), Some(JsonVal::Num(n)) if *n >= min_val) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 Entry #42 requires `{key} >= {min_val}`"),
            });
        }
    }
    let Some(conf) = obj
        .get("m8_heavy_v04_conformance")
        .and_then(JsonVal::as_obj)
    else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Entry #42 trace missing `m8_heavy_v04_conformance` object".to_owned(),
        });
        return;
    };
    for (key, exact) in [
        ("conformance_suites_passed", 9.0),
        ("conformance_checks_passed", 102.0),
        ("anotherlayer_hle_errors", 0.0),
        ("anotherlayer_rows_lost", 0.0),
    ] {
        if !matches!(conf.get(key), Some(JsonVal::Num(n)) if (*n - exact).abs() < f64::EPSILON) {
            violations.push(Violation {
                path: path.to_owned(),
                rule: "devlog-schema",
                detail: format!("M8 Entry #42 conformance requires `{key} == {exact}`"),
            });
        }
    }
    let Some(matrix) = obj
        .get("m8_native_vs_anotherlayer_heavy_matrix")
        .and_then(JsonVal::as_obj)
    else {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Entry #42 trace missing `m8_native_vs_anotherlayer_heavy_matrix` object"
                .to_owned(),
        });
        return;
    };
    if !matches!(matrix.get("results"), Some(JsonVal::Arr(arr)) if arr.len() >= 4) {
        violations.push(Violation {
            path: path.to_owned(),
            rule: "devlog-schema",
            detail: "M8 Entry #42 matrix requires at least 4 resolution rows in `results`"
                .to_owned(),
        });
    }
}

fn is_valid_iso_date(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit)
}

fn has_non_empty_str(obj: &BTreeMap<String, JsonVal>, key: &str) -> bool {
    get_str(obj, key).is_some_and(|s| !s.trim().is_empty())
}

fn get_str<'a>(obj: &'a BTreeMap<String, JsonVal>, key: &str) -> Option<&'a str> {
    match obj.get(key) {
        Some(JsonVal::Str(s)) => Some(s.as_str()),
        _ => None,
    }
}

#[derive(Debug)]
enum JsonVal {
    Null,
    Bool,
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    fn as_obj(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
}

fn parse_json(input: &str) -> Result<JsonVal, String> {
    let mut p = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos < p.bytes.len() {
        return Err("trailing characters after JSON".to_owned());
    }
    Ok(val)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true", JsonVal::Bool),
            Some(b'f') => self.expect_lit(b"false", JsonVal::Bool),
            Some(b'n') => self.expect_lit(b"null", JsonVal::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(ch) => Err(format!("unexpected JSON token '{}'", ch as char)),
            None => Err("unexpected EOF in JSON".to_owned()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], out: JsonVal) -> Result<JsonVal, String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(out)
        } else {
            Err("invalid JSON literal".to_owned())
        }
    }

    fn parse_array(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err("expected ',' or ']' in JSON array".to_owned()),
            }
        }
        Ok(JsonVal::Arr(items))
    }

    fn parse_object(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err("expected string key in JSON object".to_owned());
            }
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err("expected ':' after key in JSON object".to_owned());
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err("expected ',' or '}' in JSON object".to_owned()),
            }
        }
        Ok(JsonVal::Obj(map))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1;
        let mut raw = Vec::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => {
                    return String::from_utf8(raw)
                        .map_err(|_| "invalid UTF-8 in JSON string".to_owned());
                }
                b'\\' => {
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| "unterminated JSON escape".to_owned())?;
                    self.pos += 1;
                    match esc {
                        b'"' => raw.push(b'"'),
                        b'\\' => raw.push(b'\\'),
                        b'/' => raw.push(b'/'),
                        b'b' => raw.push(0x08),
                        b'f' => raw.push(0x0C),
                        b'n' => raw.push(b'\n'),
                        b'r' => raw.push(b'\r'),
                        b't' => raw.push(b'\t'),
                        b'u' => {
                            let hex = self
                                .bytes
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| "short \\u escape".to_owned())?;
                            let hex_str = std::str::from_utf8(hex)
                                .map_err(|_| "invalid \\u escape".to_owned())?;
                            let cp = u32::from_str_radix(hex_str, 16)
                                .map_err(|_| "invalid hex in \\u escape".to_owned())?;
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| "invalid unicode codepoint".to_owned())?;
                            let mut buf = [0u8; 4];
                            raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            self.pos += 4;
                        }
                        _ => return Err("unsupported JSON escape".to_owned()),
                    }
                }
                _ => raw.push(b),
            }
        }
        Err("unterminated JSON string".to_owned())
    }

    fn parse_number(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in number".to_owned())?;
        let n = slice
            .parse::<f64>()
            .map_err(|_| format!("invalid JSON number `{slice}`"))?;
        if !n.is_finite() {
            return Err("non-finite JSON number".to_owned());
        }
        Ok(JsonVal::Num(n))
    }
}

struct PackageBetaOpts {
    root: PathBuf,
    profile: String,
    skip_build: bool,
    target_dir: Option<PathBuf>,
}

fn parse_package_beta_opts(rest: &[String]) -> Result<PackageBetaOpts, String> {
    let mut root = default_workspace_root();
    let mut profile = "release".to_owned();
    let mut skip_build = false;
    let mut i = 0usize;
    while i < rest.len() {
        match rest[i].as_str() {
            "--root" => {
                let p = rest.get(i + 1).ok_or("--root requires <path>")?;
                root = PathBuf::from(p);
                i += 2;
            }
            "--profile" => {
                let p = rest.get(i + 1).ok_or("--profile requires release|debug")?;
                if p != "release" && p != "debug" {
                    return Err(format!(
                        "unsupported --profile `{p}` (use release or debug)"
                    ));
                }
                profile = p.clone();
                i += 2;
            }
            "--skip-build" => {
                skip_build = true;
                i += 1;
            }
            other => return Err(format!("unknown package-beta option `{other}`")),
        }
    }
    Ok(PackageBetaOpts {
        root,
        profile,
        skip_build,
        target_dir: None,
    })
}

fn package_beta(opts: &PackageBetaOpts) -> Result<(PathBuf, usize), String> {
    if let Err(violations) = check_repo_policy(&opts.root) {
        return Err(format!(
            "repo policy check failed with {} violation(s)",
            violations.len()
        ));
    }

    let target_dir = opts
        .target_dir
        .clone()
        .or_else(|| env::var_os("CARGO_TARGET_DIR").map(PathBuf::from))
        .unwrap_or_else(|| opts.root.join("target"));

    if !opts.skip_build {
        let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
        let mut cmd = Command::new(cargo);
        cmd.current_dir(&opts.root).arg("build");
        if opts.profile == "release" {
            cmd.arg("--release");
        }
        cmd.args([
            "-p",
            "al-runtime",
            "--bin",
            "al-run",
            "--bin",
            "al-m6-boot",
            "-p",
            "al-rhi",
            "--bin",
            "al-gpu-probe",
        ]);
        if cfg!(target_os = "linux") {
            cmd.args(["-p", "al-hle", "--bin", "al-evdev-probe"]);
        }
        let status = cmd
            .status()
            .map_err(|e| format!("failed to invoke cargo build: {e}"))?;
        if !status.success() {
            return Err(format!("cargo build exited with status {status}"));
        }
    }

    let bin_dir = target_dir.join(&opts.profile);
    let out_dir = opts.root.join("dist-release");
    if out_dir.exists() {
        fs::remove_dir_all(&out_dir)
            .map_err(|e| format!("failed to clean {}: {e}", out_dir.display()))?;
    }
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;

    let exe = if cfg!(windows) { ".exe" } else { "" };
    let mut staged_files: Vec<(String, PathBuf)> = vec![
        (format!("al-run{exe}"), bin_dir.join(format!("al-run{exe}"))),
        (
            format!("al-gpu-probe{exe}"),
            bin_dir.join(format!("al-gpu-probe{exe}")),
        ),
        (
            format!("al-m6-boot{exe}"),
            bin_dir.join(format!("al-m6-boot{exe}")),
        ),
    ];
    if cfg!(target_os = "linux") {
        staged_files.push(("al-evdev-probe".to_owned(), bin_dir.join("al-evdev-probe")));
        for doc in ["docs/evdev.md", "specs/linux-evdev-045e-0b12.md"] {
            staged_files.push((doc.to_owned(), opts.root.join(doc)));
        }
    }
    for doc in ["LICENSE", "README.md", "CREDITS.md"] {
        staged_files.push((doc.to_owned(), opts.root.join(doc)));
    }
    staged_files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut manifest = String::new();
    for (name, src) in &staged_files {
        if !src.is_file() {
            return Err(format!("missing artifact to stage: {}", src.display()));
        }
        let dst = out_dir.join(name);
        if let Some(parent) = dst.parent().filter(|dir| *dir != out_dir) {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        fs::copy(src, &dst)
            .map_err(|e| format!("failed to copy {} -> {}: {e}", src.display(), dst.display()))?;
        let bytes = fs::read(&dst).map_err(|e| format!("failed to read {}: {e}", dst.display()))?;
        let digest = sha256_hex(&bytes);
        let _ = writeln!(manifest, "{digest}  {name}");
    }

    fs::write(out_dir.join("SHA256SUMS.txt"), manifest.as_bytes())
        .map_err(|e| format!("failed to write SHA256SUMS.txt: {e}"))?;

    Ok((out_dir, staged_files.len()))
}

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        let _ = write!(hex, "{word:08x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_text_and_manifest_pass() {
        let mut v = Vec::new();
        scan_path("crates/al-core/src/lib.rs", &mut v);
        scan_text_content(
            "crates/al-core/src/lib.rs",
            "pub fn compact_stats() { /* Spec: public docs */ }",
            &mut v,
        );
        scan_manifest_licenses("Cargo.toml", "license = \"MIT OR Apache-2.0\"", &mut v);
        assert!(v.is_empty(), "unexpected violations: {v:?}");
    }

    #[test]
    fn catches_banned_paths_tokens_gpl_and_secrets() {
        let mut v = Vec::new();
        scan_path(
            &format!("{}/foo.hlsl", concat!("shaders", "/", "replace")),
            &mut v,
        );
        assert!(v.iter().any(|x| x.rule == "banned-shader-override"));

        v.clear();
        scan_text_content("bad.rs", concat!("use ", "c", "pack::Decoder;"), &mut v);
        assert!(v.iter().any(|x| x.rule == "banned-table-archive"));

        v.clear();
        scan_text_content("bad.md", concat!("for ", "g", "ta vi"), &mut v);
        assert!(v.iter().any(|x| x.rule == "proprietary-title"));

        v.clear();
        scan_text_content(
            "site/index.html",
            concat!("made by ", "Rock", "star in ", "Leo", "nida"),
            &mut v,
        );
        assert!(v.iter().any(|x| x.rule == "proprietary-studio"));
        assert!(v.iter().any(|x| x.rule == "proprietary-ip"));

        v.clear();
        scan_text_content(
            "README.md",
            concat!(
                "bring ",
                "your own ",
                "legal ",
                "copy to ",
                "pl",
                "ay ",
                "ga",
                "mes via ",
                "re",
                "xs-group on ",
                "git",
                "lab.com"
            ),
            &mut v,
        );
        assert!(v.iter().any(|x| x.rule == "banned-dmca-phrase"));
        assert!(v.iter().any(|x| x.rule == "banned-backup-slug"));
        assert!(v.iter().any(|x| x.rule == "banned-backup-host"));
        assert!(v.iter().any(|x| x.rule == "banned-prose-term"));

        v.clear();
        scan_text_content("notes.txt", concat!("unpack ", "eb", "oot.bin"), &mut v);
        assert!(v.iter().any(|x| x.rule == "banned-console-binary"));

        v.clear();
        scan_text_content(
            "notes.txt",
            concat!("release by ", "SKID", "ROW and ", "RU", "NE"),
            &mut v,
        );
        assert_eq!(
            v.iter()
                .filter(|x| x.rule == "banned-release-group")
                .count(),
            2
        );

        v.clear();
        scan_text_content(
            "crates/al-loader/src/lib.rs",
            concat!("helper to ", "bypass ", "drm and ", "extract_", "key"),
            &mut v,
        );
        assert!(v.iter().any(|x| x.rule == "banned-circumvention"));
        assert!(v.iter().any(|x| x.rule == "banned-key-material"));

        v.clear();
        scan_path(&format!("keys/dev{}", concat!(".", "pem")), &mut v);
        assert!(v.iter().any(|x| x.rule == "banned-key-material"));

        v.clear();
        scan_text_content("README.md", concat!("ported from ", "shad", "ps4"), &mut v);
        assert!(v.iter().any(|x| x.rule == "banned-origin"));

        v.clear();
        scan_text_content(
            "progress/config.json",
            &format!(
                "\"contact_email\": \"{}\", \"planned_public_domain\": \"{}\"",
                concat!("contact@", "mini", "xs.dev"),
                concat!("progress.", "mini", "xs.dev")
            ),
            &mut v,
        );
        assert!(v.is_empty(), "official contact domain should pass: {v:?}");

        v.clear();
        scan_text_content("bad.rs", concat!("forked from ", "mini", "xs"), &mut v);
        assert!(v.iter().any(|x| x.rule == "banned-origin"));

        v.clear();
        scan_text_content(
            "CONTRIBUTING.md",
            concat!(
                "uses ",
                "files the ",
                "user supplies from ",
                "an xb",
                "ox series title by ",
                "mar",
                "visak ",
                "fx",
                "celess ",
                "dex",
                "nom ",
                "belo",
                "bug ",
                "trust",
                "no1 ",
                "kel",
                "varoq ",
                "la",
                "rp",
                "city ",
                "re",
                "vic",
                "tory"
            ),
            &mut v,
        );
        assert_eq!(
            v.iter().filter(|x| x.rule == "banned-dmca-phrase").count(),
            2
        );
        assert_eq!(v.iter().filter(|x| x.rule == "banned-origin").count(), 9);

        v.clear();
        scan_manifest_licenses(
            "Cargo.lock",
            concat!("license = \"", "G", "PL-3.0\""),
            &mut v,
        );
        assert!(v.iter().any(|x| x.rule == "gpl-license-string"));

        v.clear();
        let fake_aws = format!("{}0123456789ABCDEF", concat!("AK", "IA"));
        scan_secrets("config.txt", &fake_aws, &mut v);
        assert!(v.iter().any(|x| x.rule == "secret-pattern"));

        v.clear();
        let fake_glpat = format!("{}AbCdEfGh1234567890", concat!("gl", "pat-"));
        scan_secrets("mirror.yml", &fake_glpat, &mut v);
        assert!(v.iter().any(|x| x.rule == "secret-pattern"));

        v.clear();
        let fake_ghp = format!("{}0123456789abcdefghij", concat!("gh", "p_"));
        scan_secrets("mirror.yml", &fake_ghp, &mut v);
        assert!(v.iter().any(|x| x.rule == "secret-pattern"));

        v.clear();
        let fake_ghpat = format!("{}0123456789abcdefghij", concat!("github", "_pat_"));
        scan_secrets("mirror.yml", &fake_ghpat, &mut v);
        assert!(v.iter().any(|x| x.rule == "secret-pattern"));
    }

    #[test]
    fn workspace_repo_passes_self_policy_scan() {
        let root = default_workspace_root();
        let scanned = check_repo_policy(&root).expect("workspace repo including xtask must pass");
        assert!(scanned >= 30);
    }

    #[test]
    fn workspace_progress_and_devlog_pass_schema_check() {
        let root = default_workspace_root();
        let checked = check_devlog(&root).expect("workspace progress files should validate");
        assert!(checked >= 5);
    }

    #[test]
    fn build_site_produces_clean_static_bundle() {
        let root = default_workspace_root();
        let (out_dir, count) = build_site(&root).expect("build_site should succeed");
        assert!(count >= 10);
        assert!(out_dir.join("index.html").is_file());
        assert!(out_dir.join("styles.css").is_file());
        assert!(out_dir.join("app.js").is_file());
        assert!(out_dir.join("anotherlayer-logo.svg").is_file());
        assert!(out_dir.join("favicon.svg").is_file());
        assert!(out_dir.join("robots.txt").is_file());
        assert!(out_dir.join("sitemap.xml").is_file());
        assert!(out_dir.join("_headers").is_file());
        assert!(out_dir.join("assets/anotherlayer-logo.svg").is_file());
        assert!(out_dir.join("assets/layerbench-hud.png").is_file());
        assert!(out_dir.join("assets/layerbench-4k.png").is_file());
        assert!(out_dir.join("progress/index.html").is_file());
        assert!(out_dir.join("progress/tracker.css").is_file());
        assert!(out_dir.join("progress/tracker.js").is_file());
        assert!(out_dir.join("progress/config.json").is_file());
        assert!(out_dir.join("progress/milestones.json").is_file());
        assert!(out_dir.join("progress/devlog/index.json").is_file());
        assert!(!out_dir.join("progress/devlog/README.md").exists());
        assert!(!out_dir.join("Cargo.toml").exists());
    }

    #[test]
    fn enforces_1mib_blob_cap_while_allowing_4mib_engineering_notebook_pdf() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let tmp =
            std::env::temp_dir().join(format!("al_xtask_blob_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(tmp.join("docs")).unwrap();
        fs::create_dir_all(tmp.join("assets")).unwrap();

        // 1.5 MiB Engineering Notebook PDF must pass under the dedicated 4 MiB cap
        let nb_ok = vec![b'%'; 1_572_864];
        fs::write(tmp.join("docs/ENGINEERING_NOTEBOOK.pdf"), &nb_ok).unwrap();
        assert!(check_repo_policy(&tmp).is_ok());

        // Normal blob > 1 MiB (1,048,577 B) MUST STILL be rejected!
        let normal_too_big = vec![b'x'; 1_048_577];
        fs::write(tmp.join("assets/oversize.dat"), &normal_too_big).unwrap();
        let err = check_repo_policy(&tmp).unwrap_err();
        assert!(err
            .iter()
            .any(|v| v.rule == "max-blob-size" && v.path == "assets/oversize.dat"));

        // Engineering Notebook PDF > 4 MiB MUST also be rejected
        let _ = fs::remove_file(tmp.join("assets/oversize.dat"));
        let nb_too_big = vec![b'%'; 4_194_305];
        fs::write(tmp.join("docs/ENGINEERING_NOTEBOOK.pdf"), &nb_too_big).unwrap();
        let err_nb = check_repo_policy(&tmp).unwrap_err();
        assert!(err_nb
            .iter()
            .any(|v| v.rule == "max-blob-size" && v.path == "docs/ENGINEERING_NOTEBOOK.pdf"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn package_beta_stages_binaries_docs_and_deterministic_sha256sums() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let tmp = std::env::temp_dir().join(format!(
            "al_xtask_pkg_beta_{}_{}",
            std::process::id(),
            nanos
        ));
        let bin_dir = tmp.join("target").join("release");
        fs::create_dir_all(&bin_dir).unwrap();
        for doc in ["LICENSE", "README.md", "CREDITS.md"] {
            fs::write(tmp.join(doc), format!("AnotherLayer {doc}\n")).unwrap();
        }
        let exe = if cfg!(windows) { ".exe" } else { "" };
        for bin in ["al-run", "al-gpu-probe", "al-m6-boot"] {
            fs::write(bin_dir.join(format!("{bin}{exe}")), format!("bin:{bin}")).unwrap();
        }
        let probe_docs = ["docs/evdev.md", "specs/linux-evdev-045e-0b12.md"];
        if cfg!(target_os = "linux") {
            fs::write(bin_dir.join("al-evdev-probe"), "bin:al-evdev-probe").unwrap();
            for doc in probe_docs {
                let path = tmp.join(doc);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, format!("AnotherLayer {doc}\n")).unwrap();
            }
        }

        let opts = PackageBetaOpts {
            root: tmp.clone(),
            profile: "release".to_owned(),
            skip_build: true,
            target_dir: Some(tmp.join("target")),
        };
        let (out_dir, count) = package_beta(&opts).expect("package_beta succeeds");
        let expected_count = if cfg!(target_os = "linux") { 9 } else { 6 };
        assert_eq!(count, expected_count);
        assert!(out_dir.join("SHA256SUMS.txt").is_file());
        let sums_first = fs::read_to_string(out_dir.join("SHA256SUMS.txt")).unwrap();
        assert!(!sums_first.contains('\r'));
        assert!(sums_first.contains("LICENSE"));
        assert!(sums_first.contains("README.md"));
        assert!(sums_first.contains("CREDITS.md"));
        assert!(sums_first.contains(&format!("al-run{exe}")));

        if cfg!(target_os = "linux") {
            for doc in probe_docs {
                let bytes = fs::read(tmp.join(doc)).unwrap();
                assert_eq!(fs::read(out_dir.join(doc)).unwrap(), bytes);
                let entry = format!("{}  {doc}", sha256_hex(&bytes));
                assert!(sums_first.lines().any(|line| line == entry));
            }
        }

        // Second run must produce byte-identical deterministic SHA256SUMS.txt
        let (_, _) = package_beta(&opts).expect("second package_beta succeeds");
        let sums_second = fs::read_to_string(out_dir.join("SHA256SUMS.txt")).unwrap();
        assert_eq!(sums_first, sums_second);

        // Verify SHA-256 against known empty & "abc" NIST FIPS 180-4 vectors
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn banned_patterns_are_split_and_absent_from_source() {
        let main_lower = include_str!("main.rs").to_ascii_lowercase();
        let generic_code_words = [
            "an",
            "anti",
            "binary",
            "boot",
            "bring",
            "bypass",
            "city",
            "com",
            "console",
            "copy",
            "crack",
            "custom",
            "default",
            "drm",
            "engine",
            "entitlement",
            "exe",
            "extract",
            "files",
            "game",
            "gitlab",
            "group",
            "key",
            "legal",
            "license",
            "master",
            "max",
            "own",
            "param",
            "per",
            "replace",
            "replaced",
            "retail",
            "san",
            "self",
            "series",
            "shader",
            "shaders",
            "supplies",
            "tables",
            "take",
            "tamper",
            "the",
            "title",
            "two",
            "user",
            "your",
        ];

        for (rule, pat) in banned_substring_tokens() {
            assert!(
                !main_lower.contains(pat),
                "xtask/src/main.rs must not contain raw `{rule}` pattern literally"
            );
            for tok in pat
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|t| t.len() >= 3 && !generic_code_words.contains(t))
            {
                assert!(
                    !contains_ascii_word(&main_lower, tok),
                    "xtask/src/main.rs must not contain contiguous `{rule}` word `{tok}`"
                );
                if tok.len() >= 5 {
                    assert!(
                        !main_lower.contains(tok),
                        "xtask/src/main.rs must not contain contiguous `{rule}` token `{tok}`"
                    );
                }
            }
        }

        for (rule, word) in banned_word_tokens() {
            assert!(
                !contains_ascii_word(&main_lower, word),
                "xtask/src/main.rs must not contain raw `{rule}` word literally"
            );
            for tok in word
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|t| t.len() >= 4 && !generic_code_words.contains(t))
            {
                assert!(
                    !contains_ascii_word(&main_lower, tok),
                    "xtask/src/main.rs must not contain contiguous `{rule}` token `{tok}`"
                );
            }
        }
    }
}
