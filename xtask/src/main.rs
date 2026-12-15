//! Repository maintenance & clean-room policy enforcement CLI (`cargo run -p xtask -- policy`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const MAX_BLOB_BYTES: u64 = 1_000_000;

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
        _ => {
            eprintln!("Usage: cargo run -p xtask -- policy [--root <path>]");
            ExitCode::FAILURE
        }
    }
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
        if meta.len() > MAX_BLOB_BYTES {
            violations.push(Violation {
                path: norm_rel.clone(),
                rule: "max-blob-size",
                detail: format!(
                    "file size {} bytes exceeds {} byte (1 MB) limit",
                    meta.len(),
                    MAX_BLOB_BYTES
                ),
            });
            continue;
        }

        let Ok(bytes) = fs::read(&full_path) else {
            continue;
        };
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };

        scan_text_content(&norm_rel, text, &mut violations);

        let file_name = full_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if matches!(file_name, "Cargo.toml" | "Cargo.lock") {
            scan_manifest_licenses(&norm_rel, text, &mut violations);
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
        if matches!(name, ".git" | "target") {
            continue;
        }
        if path.is_dir() {
            collect_files(root, &path, out);
        } else if let Ok(rel) = path.strip_prefix(root) {
            out.push(rel.to_path_buf());
        }
    }
}

fn banned_substring_tokens() -> [(&'static str, &'static str); 18] {
    [
        ("banned-shader-override", concat!("shaders", "/", "replace")),
        ("banned-table-archive", concat!("c", "pack")),
        ("banned-origin", concat!("mini", "vi")),
        ("banned-origin", concat!("mini", "xs")),
        ("banned-origin", concat!("dar", "ner")),
        ("banned-origin", concat!("vic", "tory")),
        ("banned-origin", concat!("rift", "layer")),
        ("banned-origin", concat!("vod", "ka")),
        ("proprietary-title", concat!("grand ", "theft auto")),
        ("proprietary-title", concat!("g", "ta 6")),
        ("proprietary-title", concat!("g", "ta6")),
        ("proprietary-title", concat!("g", "ta vi")),
        ("proprietary-title", concat!("g", "tavi")),
        ("proprietary-title", concat!("rock", "star games")),
        ("proprietary-title", concat!("vice ", "city")),
        ("proprietary-title", concat!("leo", "nida")),
        ("proprietary-title", concat!("take", "-two")),
        ("banned-table-dump", concat!("tables", ".bin")),
    ]
}

fn banned_word_tokens() -> [(&'static str, &'static str); 1] {
    [("banned-origin", concat!("la", "rp"))]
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
}

fn scan_text_content(norm_rel: &str, text: &str, violations: &mut Vec<Violation>) {
    let lower = text.to_ascii_lowercase();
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
        concat!("-----BEGIN ", "PRIVATE KEY-----"),
        concat!("-----BEGIN ", "PGP PRIVATE KEY BLOCK-----"),
    ];
    for hdr in pem_headers {
        if text.contains(hdr) {
            violations.push(Violation {
                path: norm_rel.to_owned(),
                rule: "secret-pattern",
                detail: "contains private key PEM block".to_owned(),
            });
        }
    }

    let prefixes = [
        ("github-token", concat!("gh", "p_"), 20usize),
        ("github-pat", concat!("github", "_pat_"), 20),
        ("slack-token", concat!("xo", "xb-"), 10),
        ("slack-token", concat!("xo", "xp-"), 10),
        ("api-key", concat!("s", "k-proj-"), 16),
        ("api-key", concat!("s", "k-live-"), 16),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_text_and_manifest_pass() {
        let mut v = Vec::new();
        scan_path("crates/rexs-core/src/lib.rs", &mut v);
        scan_text_content(
            "crates/rexs-core/src/lib.rs",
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
    }
}
