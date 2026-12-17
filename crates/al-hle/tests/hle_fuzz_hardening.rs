#![forbid(unsafe_code)]
//! Deterministic CPU-only mutation, malformed-payload, and boundary hardening suite for `al-hle`.
//!
//! Strictly CPU-only and offline (zero Win64 FFI pointer dereferencing, zero network calls, zero
//! host registry/env/user probes). Uses a zero-dependency `splitmix64` PRNG to fuzz and verify:
//! - PE `.rsrc` directory & `VS_VERSIONINFO` parsers + PE checksum (`kernel32_rsrc`, `version_rsrc`, `wintrust_ext`)
//! - URL parsers (`winhttp_ext`, `wininet_ext`)
//! - CryptoAPI Base64 / PEM / Hex codecs (`crypt32_ext`) and `bcrypt_crypto` AES/PBKDF2 primitives
//! - Win32 command-line, shell path, VFS sandbox, 8.3 short-path, and registry codecs (`shell32`, `vfs`, `advapi32`, `ucrt_cli_ext`, `godot_kernel32_*`)
//! - UCRT printf formatter, `strtod`, scanset, integer scanner, IPv4/IPv6, GUID, time, BCP-47, `evdev`, `resolver`, and `xg_layout`.

use al_core::{AlError, ErrorKind};
use al_hle::evdev::{parse_input_events, EvdevGamepadTracker, LINUX_INPUT_EVENT_BYTES};
use al_hle::evdev_device::{capability_has_bit, is_gamepad, parse_capability_bitmap};
use al_hle::resolver::{classify_import, resolve_import_symbol_name, resolve_ordinal_symbol};
use al_hle::vfs::{
    matches_win32_wildcard, normalize_mount_prefix, split_guest_dir_and_pattern, VfsRouter,
};
use al_hle::win64_os_ext::advapi32::{
    decode_value_bytes, encode_wide_bytes, split_subkey_path, RegistryValue, REG_BINARY, REG_DWORD,
    REG_EXPAND_SZ, REG_MULTI_SZ, REG_SZ,
};
use al_hle::win64_os_ext::bcrypt::bcrypt_crypto::{
    aes_cbc_decrypt, aes_cbc_encrypt, aes_ecb_decrypt, aes_ecb_encrypt, aes_gcm_decrypt,
    aes_gcm_encrypt, constant_time_eq, padded_cipher_len, pbkdf2_hmac_sha256, AesKey,
};
use al_hle::win64_os_ext::bgfx_wgpu_100::CrtTm;
use al_hle::win64_os_ext::crypt32_ext::{
    decode_base64_header_str, decode_base64_str, decode_crypt_string, decode_hex_ascii_str,
    decode_hex_raw_str, decode_hex_spaced_tokens, encode_base64_bytes, format_crypt_binary,
    CRYPT_STRING_ANY, CRYPT_STRING_BASE64, CRYPT_STRING_BASE64ANY, CRYPT_STRING_BASE64HEADER,
    CRYPT_STRING_BASE64REQUESTHEADER, CRYPT_STRING_BASE64X509CRLHEADER, CRYPT_STRING_BINARY,
    CRYPT_STRING_HEX, CRYPT_STRING_HEXADDR, CRYPT_STRING_HEXASCII, CRYPT_STRING_HEXASCIIADDR,
    CRYPT_STRING_HEXRAW, CRYPT_STRING_HEX_ANY, CRYPT_STRING_NOCR, CRYPT_STRING_NOCRLF,
};
use al_hle::win64_os_ext::godot_batch4::{
    format_ipv4, format_ipv6_rfc5952, match_scanset, parse_ipv4_strict, parse_ipv6_strict,
    parse_strtod_bytes, scan_integer_token,
};
use al_hle::win64_os_ext::godot_kernel32_batch6::{
    build_short_path, filetime_ticks_to_systemtime, has_traversal_or_unc, is_valid_83_segment,
    normalize_slashes, parse_sandbox_drive_root, systemtime_to_filetime_ticks, SystemTimeWin32,
};
use al_hle::win64_os_ext::godot_kernel32_final::{
    guest_path_to_nt_device_path, is_valid_bcp47_tag, normalize_guest_win32_path,
    strip_dos_device_prefix,
};
use al_hle::win64_os_ext::kernel32_rsrc::{parse_resource_str_or_hash_id, ResourceDirectory};
use al_hle::win64_os_ext::sdl3_raylib_wgpu::parse_braced_guid;
use al_hle::win64_os_ext::shell32::{
    normalize_sandbox_key, parse_command_line_w, path_find_extension_offset,
    path_remove_file_spec_units,
};
use al_hle::win64_os_ext::ucrt_cli_ext::{
    format_ucrt_printf_safe, normalize_tm_to_unix_secs, normalize_win_or_posix_fullpath,
    pad_formatted, unix_secs_to_utc_tm, utf8_seq_len, SafePrintfArg,
};
use al_hle::win64_os_ext::version_rsrc::{
    find_version_child_value, inspect_version_node_layout, parse_sub_block_segments,
    read_utf16_nul_key,
};
use al_hle::win64_os_ext::winhttp_ext::{
    is_valid_host_units, parse_port_units, parse_utf16_url, ICU_REJECT_USERPWD,
};
use al_hle::win64_os_ext::wininet_ext::{parse_url_a, parse_url_w};
use al_hle::win64_os_ext::wintrust_ext::{compute_pe_checksum, find_pe_checksum_location};
use al_hle::xg_layout::{
    compute_texture_layout, tile_linear_to_xg_64kb, untile_xg_64kb_to_linear, XgFormat,
    XgTextureDesc, XgTextureDimension,
};
use al_loader::ImportSymbol;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// Deterministic 64-bit `splitmix64` PRNG for reproducible fuzzing.
#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }

    fn random_bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.next_usize(max_len + 1);
        let mut out = vec![0u8; len];
        self.fill_bytes(&mut out);
        out
    }

    fn mutate_bytes(&mut self, seed_buf: &[u8]) -> Vec<u8> {
        if seed_buf.is_empty() {
            return Vec::new();
        }
        let mut out = seed_buf.to_vec();
        match self.next_usize(5) {
            0 => {
                let flips = 1 + self.next_usize(6);
                for _ in 0..flips {
                    let idx = self.next_usize(out.len());
                    let bit = 1u8 << self.next_usize(8);
                    out[idx] ^= bit;
                }
            }
            1 => {
                let start = self.next_usize(out.len());
                let len = 1 + self.next_usize(16.min(out.len() - start));
                for b in &mut out[start..start + len] {
                    *b = self.next_u64() as u8;
                }
            }
            2 => {
                let poisons = [0xFFFF_FFFFu32, 0x8000_0000u32, 0x7FFF_FFFFu32, 0u32];
                if out.len() >= 4 {
                    let off = self.next_usize(out.len() - 3);
                    let val = poisons[self.next_usize(poisons.len())];
                    out[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
            3 => {
                let new_len = self.next_usize(out.len());
                out.truncate(new_len);
            }
            _ => {
                let extra = 1 + self.next_usize(32);
                for _ in 0..extra {
                    out.push(self.next_u64() as u8);
                }
            }
        }
        out
    }

    fn random_adversarial_text(&mut self, frags: &[&str], max_len: usize) -> String {
        let count = 1 + self.next_usize(10);
        let mut out = String::new();
        for _ in 0..count {
            if out.len() >= max_len {
                break;
            }
            if self.next_usize(4) == 0 {
                let ascii = (self.next_u64() & 0x7F) as u8;
                out.push(ascii as char);
            } else {
                out.push_str(frags[self.next_usize(frags.len())]);
            }
        }
        let mut cut = out.len().min(max_len);
        while cut > 0 && !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
        out
    }
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("al_hle_fuzz_{tag}_{pid}_{seq}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_u16_le(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32_le(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

/// Builds a minimal valid PE32+ image with a checksum field and optional `.rsrc` directory.
fn build_minimal_pe64_with_rsrc(rsrc_payload: &[u8]) -> (Vec<u8>, u32, u32) {
    let e_lfanew = 0x80usize;
    let opt_off = e_lfanew + 24;
    let opt_size = 240usize;
    let sec_off = opt_off + opt_size;
    let hdr_size = 0x400usize;
    let rsrc_rva = 0x1000u32;
    let rsrc_raw_off = hdr_size;
    let total_len = hdr_size + rsrc_payload.len().max(0x200);
    let mut pe = vec![0u8; total_len];

    // DOS header
    write_u16_le(&mut pe, 0, 0x5A4D);
    write_u32_le(&mut pe, 0x3C, e_lfanew as u32);

    // NT signature + COFF header
    write_u32_le(&mut pe, e_lfanew, 0x0000_4550);
    write_u16_le(&mut pe, e_lfanew + 4, 0x8664); // AMD64
    write_u16_le(&mut pe, e_lfanew + 6, 1); // NumberOfSections
    write_u16_le(&mut pe, e_lfanew + 20, opt_size as u16);
    write_u16_le(&mut pe, e_lfanew + 22, 0x0022);

    // OptionalHeader64
    write_u16_le(&mut pe, opt_off, 0x020B);
    write_u32_le(&mut pe, opt_off + 56, 0x2000); // SizeOfImage
    write_u32_le(&mut pe, opt_off + 60, hdr_size as u32); // SizeOfHeaders
    write_u32_le(&mut pe, opt_off + 108, 16); // NumberOfRvaAndSizes
                                              // Resource data directory (index 2 -> opt_off + 112 + 2*8 = opt_off + 128)
    write_u32_le(&mut pe, opt_off + 128, rsrc_rva);
    write_u32_le(&mut pe, opt_off + 132, rsrc_payload.len() as u32);

    // Section ".rsrc\0\0\0"
    pe[sec_off..sec_off + 5].copy_from_slice(b".rsrc");
    write_u32_le(&mut pe, sec_off + 8, rsrc_payload.len().max(0x200) as u32);
    write_u32_le(&mut pe, sec_off + 12, rsrc_rva);
    write_u32_le(&mut pe, sec_off + 16, rsrc_payload.len().max(0x200) as u32);
    write_u32_le(&mut pe, sec_off + 20, rsrc_raw_off as u32);

    if !rsrc_payload.is_empty() {
        pe[rsrc_raw_off..rsrc_raw_off + rsrc_payload.len()].copy_from_slice(rsrc_payload);
    }
    (pe, rsrc_rva, rsrc_payload.len() as u32)
}

/// Builds a synthetic 3-level `.rsrc` tree containing one data entry at `rsrc_rva`.
fn build_synthetic_rsrc_tree(rsrc_rva: u32, payload: &[u8]) -> Vec<u8> {
    // Layout:
    // 0x00: Type dir (16 + 8 = 24 B) -> points to Name dir at 0x18 (0x8000_0018)
    // 0x18: Name dir (16 + 8 = 24 B) -> points to Lang dir at 0x30 (0x8000_0030)
    // 0x30: Lang dir (16 + 8 = 24 B) -> points to DataEntry at 0x48
    // 0x48: IMAGE_RESOURCE_DATA_ENTRY (16 B) -> OffsetToData = rsrc_rva + 0x58
    // 0x58: payload
    let mut rsrc = vec![0u8; 0x58 + payload.len()];
    // Type dir: 1 id entry (type = 16 RT_VERSION)
    write_u16_le(&mut rsrc, 14, 1);
    write_u32_le(&mut rsrc, 16, 16);
    write_u32_le(&mut rsrc, 20, 0x8000_0018);

    // Name dir: 1 id entry (name = 1)
    write_u16_le(&mut rsrc, 0x18 + 14, 1);
    write_u32_le(&mut rsrc, 0x18 + 16, 1);
    write_u32_le(&mut rsrc, 0x18 + 20, 0x8000_0030);

    // Lang dir: 1 id entry (lang = 0x0409)
    write_u16_le(&mut rsrc, 0x30 + 14, 1);
    write_u32_le(&mut rsrc, 0x30 + 16, 0x0409);
    write_u32_le(&mut rsrc, 0x30 + 20, 0x48);

    // Data entry
    write_u32_le(&mut rsrc, 0x48, rsrc_rva + 0x58);
    write_u32_le(&mut rsrc, 0x4C, payload.len() as u32);
    write_u32_le(&mut rsrc, 0x50, 1200);
    rsrc[0x58..].copy_from_slice(payload);
    rsrc
}

fn push_version_node(
    buf: &mut Vec<u8>,
    key: &str,
    val_type: u16,
    val_bytes: &[u8],
    children: &[u8],
) {
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
    let start = buf.len();
    buf.extend_from_slice(&[0u8; 6]);
    for u in key.encode_utf16().chain(std::iter::once(0)) {
        buf.extend_from_slice(&u.to_le_bytes());
    }
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
    buf.extend_from_slice(val_bytes);
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
    buf.extend_from_slice(children);
    let total_len = (buf.len() - start) as u16;
    let val_len = if val_type == 1 {
        (val_bytes.len() / 2) as u16
    } else {
        val_bytes.len() as u16
    };
    write_u16_le(buf, start, total_len);
    write_u16_le(buf, start + 2, val_len);
    write_u16_le(buf, start + 4, val_type);
}

#[test]
fn fuzz_pe_rsrc_version_info_and_checksum() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1370_0001_A5A5_5A5A);

    // 1. Valid synthetic VS_VERSIONINFO nested block + PE64 .rsrc round-trip.
    let mut leaf = Vec::new();
    let leaf_val: Vec<u8> = "1.2.3.4\0"
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect();
    push_version_node(&mut leaf, "FileVersion", 1, &leaf_val, &[]);

    let mut lang_table = Vec::new();
    push_version_node(&mut lang_table, "040904B0", 0, &[], &leaf);

    let mut sfi = Vec::new();
    push_version_node(&mut sfi, "StringFileInfo", 0, &[], &lang_table);

    let mut root_ver = Vec::new();
    let fixed_info = vec![0xBD, 0x04, 0xEF, 0xFE]; // 4 bytes placeholder
    push_version_node(&mut root_ver, "VS_VERSION_INFO", 0, &fixed_info, &sfi);

    let (_, _, children_start) =
        inspect_version_node_layout(&root_ver, 0, root_ver.len()).expect("valid root node");
    let segs = parse_sub_block_segments(r"\StringFileInfo\040904B0\FileVersion").expect("segments");
    let mut budget = 0usize;
    let (voff, vlen) = find_version_child_value(
        &root_ver,
        children_start,
        root_ver.len(),
        &segs,
        0,
        &mut budget,
    )
    .expect("find leaf");
    assert_eq!(usize::from(vlen), "1.2.3.4\0".len());
    assert!(voff + usize::from(vlen) * 2 <= root_ver.len());

    let rsrc_tree = build_synthetic_rsrc_tree(0x1000, &root_ver);
    let (mut pe_seed, rsrc_rva, rsrc_size) = build_minimal_pe64_with_rsrc(&rsrc_tree);

    let dir = ResourceDirectory::from_pe_bytes(&pe_seed).expect("parse synthetic PE .rsrc");
    assert!(dir.has_rsrc);
    assert_eq!(dir.entries.len(), 1);
    assert_eq!(dir.entries[0].data, root_ver);

    // Checksum embed + verify
    let (nt_off, cs_off) = find_pe_checksum_location(&pe_seed).expect("pe checksum loc");
    assert_eq!(nt_off, 0x80);
    let cs1 = compute_pe_checksum(&pe_seed);
    write_u32_le(&mut pe_seed, cs_off, cs1.check_sum);
    let cs2 = compute_pe_checksum(&pe_seed);
    assert_eq!(cs2.header_sum, cs1.check_sum);
    assert_eq!(cs2.check_sum, cs1.check_sum);

    // 2. Mutate PE64 .rsrc, mapped image, VS_VERSIONINFO, and checksum inputs.
    for _ in 0..800 {
        let mut mutated_pe = rng.mutate_bytes(&pe_seed);
        if mutated_pe.len() >= 0x40 && rng.next_usize(4) == 0 {
            // Test odd e_lfanew path in compute_pe_checksum too.
            mutated_pe[0x3C..0x40].copy_from_slice(&0x81u32.to_le_bytes());
        }
        let _ = ResourceDirectory::from_pe_bytes(&mutated_pe);
        let _ = find_pe_checksum_location(&mutated_pe);
        let _ = compute_pe_checksum(&mutated_pe);

        let mapped_rsrc = rng.mutate_bytes(&rsrc_tree);
        let _ = ResourceDirectory::from_mapped_image(&mapped_rsrc, 0, mapped_rsrc.len() as u32);
        let _ = ResourceDirectory::from_mapped_image(&mapped_rsrc, rsrc_rva, rsrc_size);

        let mut mutated_ver = rng.mutate_bytes(&root_ver);
        if mutated_ver.len() >= 6 && rng.next_usize(3) == 0 {
            // Poison node_len / val_len / val_type.
            let len_p = [0u16, 4, 6, 0xFFFF][rng.next_usize(4)];
            let val_p = [0u16, 0xFFFF, 0x8000][rng.next_usize(3)];
            let type_p = [0u16, 1, 2, 0xFFFF][rng.next_usize(4)];
            mutated_ver[0..2].copy_from_slice(&len_p.to_le_bytes());
            mutated_ver[2..4].copy_from_slice(&val_p.to_le_bytes());
            mutated_ver[4..6].copy_from_slice(&type_p.to_le_bytes());
        }
        let _ = read_utf16_nul_key(&mutated_ver, 0, mutated_ver.len());
        let _ = inspect_version_node_layout(&mutated_ver, 0, mutated_ver.len());
        let mut b = 0usize;
        let _ = find_version_child_value(
            &mutated_ver,
            rng.next_usize(mutated_ver.len().saturating_add(8)),
            mutated_ver.len().saturating_add(16),
            &segs,
            0,
            &mut b,
        );
    }

    // 3. Fuzz resource ID and sub-block path string parsers.
    let id_frags = [
        "#",
        "0",
        "65535",
        "9999999999999",
        "ICON",
        "\\",
        "",
        "\0",
        "€",
    ];
    for _ in 0..500 {
        let s = rng.random_adversarial_text(&id_frags, 64);
        let _ = parse_resource_str_or_hash_id(&s);
        let _ = parse_sub_block_segments(&s);
    }
    assert!(parse_resource_str_or_hash_id("#0").is_err());
    assert!(parse_resource_str_or_hash_id("").is_err());
    assert!(parse_sub_block_segments(r"\a\b\c\d\e\f\g\h\i").is_none());

    assert!(start.elapsed().as_secs_f64() < 2.0);
}

#[test]
fn fuzz_winhttp_and_wininet_url_parsers() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1370_0002_BEEF_CAFE);

    let seeds = [
        "http://example.com/",
        "https://user:pass@localhost:8443/v1/items?a=1#frag",
        "http://[::1]:8080/health",
        "https://[2001:db8::1]/",
        "http://127.0.0.1:/empty-port",
        "ftp://unsupported.example/file",
        "http://user@host/path",
    ];
    let frags = [
        "http://",
        "https://",
        "HTTP://",
        "ws://",
        "://",
        "[",
        "]",
        "[::1]",
        ":",
        "@",
        "/",
        "?",
        "#",
        "65535",
        "65536",
        "99999999999",
        " ",
        "\t",
        "\0",
        "example.com",
        "user:pw@",
    ];

    for seed in seeds {
        let u8s = seed.as_bytes();
        let u16s: Vec<u16> = seed.encode_utf16().collect();
        if let Ok(r) = parse_utf16_url(&u16s, 0) {
            assert!(r.scheme.end <= u16s.len());
            assert!(r.host.end <= u16s.len());
            assert!(r.path.end <= u16s.len());
            assert!(r.extra_info.end <= u16s.len());
        }
        let _ = parse_url_a(u8s, 0);
        let _ = parse_url_w(&u16s, 0);
    }

    for i in 0..2500 {
        let text = if i < 500 {
            let base = seeds[i % seeds.len()].as_bytes();
            String::from_utf8_lossy(&rng.mutate_bytes(base)).into_owned()
        } else {
            rng.random_adversarial_text(&frags, 160)
        };
        let flags = if rng.next_usize(2) == 0 {
            0
        } else {
            ICU_REJECT_USERPWD
        };
        let u16s: Vec<u16> = text.encode_utf16().collect();
        if let Ok(r) = parse_utf16_url(&u16s, flags) {
            assert!(r.scheme.start <= r.scheme.end && r.scheme.end <= u16s.len());
            assert!(r.host.start <= r.host.end && r.host.end <= u16s.len());
            assert!(r.user.start <= r.user.end && r.user.end <= u16s.len());
            assert!(r.password.start <= r.password.end && r.password.end <= u16s.len());
            assert!(r.path.start <= r.path.end && r.path.end <= u16s.len());
            assert!(r.extra_info.start <= r.extra_info.end && r.extra_info.end <= u16s.len());
        }
        if let Ok(r) = parse_url_a(text.as_bytes(), flags) {
            assert!(r.host.end <= text.len());
            assert!(r.extra_info.end <= text.len());
        }
        let _ = parse_url_w(&u16s, flags);
        let _ = parse_port_units(&u16s, 80);
        let _ = is_valid_host_units(&u16s);
    }

    // Raw arbitrary UTF-16 code units (including lone surrogates & control chars).
    for _ in 0..500 {
        let len = rng.next_usize(64);
        let units: Vec<u16> = (0..len).map(|_| rng.next_u16()).collect();
        let _ = parse_utf16_url(&units, 0);
        let _ = parse_url_w(&units, 0);
        let _ = parse_port_units(&units, 443);
        let _ = is_valid_host_units(&units);
    }

    assert!(start.elapsed().as_secs_f64() < 2.0);
}

#[test]
fn fuzz_crypt32_codecs_and_bcrypt_crypto() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1370_0003_C0DE_1234);

    let encode_modes = [
        CRYPT_STRING_BASE64,
        CRYPT_STRING_BASE64HEADER,
        CRYPT_STRING_BASE64REQUESTHEADER,
        CRYPT_STRING_BASE64X509CRLHEADER,
        CRYPT_STRING_HEX,
        CRYPT_STRING_HEXASCII,
        CRYPT_STRING_HEXRAW,
    ];
    let eol_flags = [0u32, CRYPT_STRING_NOCR, CRYPT_STRING_NOCRLF];

    // 1. Round-trip verification across all Base64/PEM/Hex formats.
    for i in 0..300 {
        let payload = if i == 0 {
            vec![0xAAu8]
        } else {
            let mut v = rng.random_bytes(96);
            if v.is_empty() {
                v.push(0x42);
            }
            v
        };
        let b64 = encode_base64_bytes(&payload);
        assert_eq!(decode_base64_str(&b64).expect("base64 roundtrip"), payload);

        let mode = encode_modes[i % encode_modes.len()];
        let eol = eol_flags[(i / encode_modes.len()) % eol_flags.len()];
        if let Some(formatted) = format_crypt_binary(&payload, mode | eol) {
            let text = String::from_utf8(formatted).expect("ascii output");
            let decoded = decode_crypt_string(&text, mode).expect("roundtrip decode");
            assert_eq!(decoded.bytes, payload);
            if matches!(
                mode,
                CRYPT_STRING_HEX | CRYPT_STRING_HEXASCII | CRYPT_STRING_HEXRAW
            ) {
                let hex_any =
                    decode_crypt_string(&text, CRYPT_STRING_HEX_ANY).expect("HEX_ANY decode");
                assert_eq!(hex_any.bytes, payload);
                let _ = decode_crypt_string(&text, CRYPT_STRING_ANY);
            } else {
                let any = decode_crypt_string(&text, CRYPT_STRING_ANY).expect("ANY decode");
                assert_eq!(any.bytes, payload);
            }
        }
        let _ = format_crypt_binary(&payload, CRYPT_STRING_BINARY);
        let _ = format_crypt_binary(&payload, CRYPT_STRING_HEXADDR);
        let _ = format_crypt_binary(&payload, CRYPT_STRING_HEXASCIIADDR);
    }

    // 2. Adversarial mutation of PEM headers, Base64 padding, and HexAscii lines.
    let pem_frags = [
        "-----BEGIN CERTIFICATE-----\n",
        "-----END CERTIFICATE-----\n",
        "-----BEGIN X-----\r\n",
        "-----END X-----\r\n",
        "AQID",
        "=",
        "==",
        "===",
        "==== ",
        "41 42  AB\r\n",
        "00 ff  ..\n",
        "€€",
        "  ",
        "\n",
        "\r\n",
        "deadbeef",
        "zz",
    ];
    let decode_modes = [
        CRYPT_STRING_BASE64HEADER,
        CRYPT_STRING_BASE64,
        CRYPT_STRING_BASE64ANY,
        CRYPT_STRING_HEX,
        CRYPT_STRING_HEXASCII,
        CRYPT_STRING_HEXRAW,
        CRYPT_STRING_HEX_ANY,
        CRYPT_STRING_ANY,
        0xFFFF_FFFF,
    ];
    for i in 0..1500 {
        let s = rng.random_adversarial_text(&pem_frags, 160);
        let mode = decode_modes[i % decode_modes.len()];
        let _ = decode_base64_str(&s);
        let _ = decode_base64_header_str(&s, CRYPT_STRING_BASE64HEADER);
        let _ = decode_hex_spaced_tokens(&s);
        let _ = decode_hex_raw_str(&s);
        let _ = decode_hex_ascii_str(&s);
        let _ = decode_crypt_string(&s, mode);
    }

    // 3. Pure-Rust AES-CBC / AES-ECB / AES-GCM / PBKDF2 fuzz & tamper checks.
    for i in 0..150 {
        let mut key_bytes = [0u8; 16];
        rng.fill_bytes(&mut key_bytes);
        let key = AesKey::new(&key_bytes).expect("16-byte key");
        let pt = rng.random_bytes(80);
        let mut iv = [0u8; 16];
        rng.fill_bytes(&mut iv);
        let mut iv_enc = iv;
        let mut iv_dec = iv;
        let ct = aes_cbc_encrypt(&key, &mut iv_enc, &pt, true).expect("cbc encrypt");
        assert_eq!(Some(ct.len()), padded_cipher_len(pt.len(), true));
        assert_eq!(
            aes_cbc_decrypt(&key, &mut iv_dec, &ct, true).expect("cbc decrypt"),
            pt
        );

        let mut bad_ct = rng.mutate_bytes(&ct);
        if bad_ct.is_empty() {
            bad_ct.push(0);
        }
        let mut iv_bad = iv;
        let _ = aes_cbc_decrypt(&key, &mut iv_bad, &bad_ct, true);

        let ecb_ct = aes_ecb_encrypt(&key, &pt, true).expect("ecb encrypt");
        assert_eq!(
            aes_ecb_decrypt(&key, &ecb_ct, true).expect("ecb decrypt"),
            pt
        );

        let nonce = [0x11u8; 12];
        let aad = rng.random_bytes(24);
        let (gcm_ct, tag) = aes_gcm_encrypt(&key, &nonce, &aad, &pt, 16).expect("gcm encrypt");
        assert_eq!(
            aes_gcm_decrypt(&key, &nonce, &aad, &gcm_ct, &tag).expect("gcm decrypt"),
            pt
        );
        let mut bad_tag = tag;
        bad_tag[i % 16] ^= 0x01;
        assert!(aes_gcm_decrypt(&key, &nonce, &aad, &gcm_ct, &bad_tag).is_err());
        assert!(!constant_time_eq(&tag, &bad_tag));
    }
    let mut dk = [0u8; 32];
    pbkdf2_hmac_sha256(b"pass", b"salt", 2, &mut dk).expect("pbkdf2");
    assert_ne!(dk, [0u8; 32]);
    assert!(pbkdf2_hmac_sha256(b"pass", b"salt", 0, &mut dk).is_err());

    assert!(start.elapsed().as_secs_f64() < 2.0);
}

#[test]
fn fuzz_command_line_shell_paths_vfs_and_registry() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1370_0004_5AFE_BEEF);

    // 1. CommandLineToArgvW & Shell path transforms.
    let cmd_frags = [
        "\"",
        "\\",
        "\\\\",
        "\\\"",
        " ",
        "\t",
        "arg",
        "C:\\Program Files\\App\\bin.exe",
        "\"\"\"",
        "€",
        "\0",
    ];
    for _ in 0..1000 {
        let cmd = rng.random_adversarial_text(&cmd_frags, 160);
        let _ = parse_command_line_w(&cmd);
        let _ = normalize_sandbox_key(&cmd);
        let mut units: Vec<u16> = cmd.encode_utf16().collect();
        let ext_off = path_find_extension_offset(&units);
        assert!(ext_off <= units.len());
        let mut steps = 0usize;
        while path_remove_file_spec_units(&mut units) {
            steps += 1;
            assert!(
                steps <= 256,
                "path_remove_file_spec_units did not terminate"
            );
        }
    }

    // 2. VFS sandbox traversal & wildcard fuzzing.
    let sandbox = TempDir::new("vfs");
    let sub = sandbox.path().join("data");
    fs::create_dir_all(&sub).expect("create sub");
    fs::write(sub.join("asset.pak"), b"AL_TEST").expect("write asset");

    let vfs = VfsRouter::new(Arc::new(AtomicU64::new(1)));
    vfs.mount_root("T:\\", sandbox.path()).expect("mount T:");
    assert!(vfs.resolve_guest_path(r"T:\data\asset.pak").is_ok());
    assert!(vfs.resolve_guest_path(r"t:/DATA/asset.pak").is_ok());

    let path_frags = [
        "T:\\",
        "t:/",
        "C:\\",
        "..",
        "...",
        "../",
        "..\\",
        "//?/",
        "\\\\?\\",
        "\\\\server\\share\\",
        "/etc/passwd",
        "data\\",
        "asset.pak",
        "file:ads",
        "\0",
        " ",
        "é:",
        "€",
        "*",
        "?",
    ];
    for _ in 0..1200 {
        let raw = rng.random_adversarial_text(&path_frags, 128);
        if let Ok((root, resolved)) = vfs.resolve_guest_path(&raw) {
            assert!(resolved.starts_with(&root));
        }
        let _ = split_guest_dir_and_pattern(&raw);
        let _ = normalize_mount_prefix(&raw);
        let _ = has_traversal_or_unc(&raw);
        let _ = normalize_slashes(&raw);
        let _ = parse_sandbox_drive_root(&raw, 0x03FF_FFFF);
        let _ = is_valid_83_segment(&raw);
        let mut short_used = BTreeMap::new();
        let _ = build_short_path(&raw, &mut short_used);
        let _ = strip_dos_device_prefix(&raw);
        let _ = normalize_guest_win32_path(&raw);
        let _ = guest_path_to_nt_device_path(&raw);
        let _ = normalize_win_or_posix_fullpath(r"T:\data", &raw);
        let _ = normalize_win_or_posix_fullpath("é:bad", &raw);
    }

    // Wildcard matching including pathological repeated '*' patterns.
    let wc_frags = ["*", "?", "a", "B", ".", "*.*", "pak", "€"];
    for _ in 0..600 {
        let pat = rng.random_adversarial_text(&wc_frags, 48);
        let name = rng.random_adversarial_text(&wc_frags, 48);
        let _ = matches_win32_wildcard(&pat, &name);
    }
    assert!(matches_win32_wildcard("****a***b***", "xxAyyBzz"));
    assert!(!matches_win32_wildcard("****a***b***c", "xxAyyBzz"));

    // 3. Registry path splitting and REG_SZ / REG_MULTI_SZ wide/ANSI round-trips.
    let reg_types = [REG_SZ, REG_EXPAND_SZ, REG_MULTI_SZ, REG_BINARY, REG_DWORD];
    for i in 0..500 {
        let key_path = rng.random_adversarial_text(&["\\", "Software", " ", "€", "SubKey"], 96);
        let _ = split_subkey_path(Some(&key_path));
        let _ = split_subkey_path(None);

        let raw = rng.random_bytes(48);
        let wide_in = (i & 1) == 0;
        let reg_type = reg_types[i % reg_types.len()];
        let encoded = encode_wide_bytes(&raw, wide_in, reg_type);
        if reg_type == REG_MULTI_SZ {
            assert!(encoded.len() >= 4 && encoded.ends_with(&[0, 0, 0, 0]));
        } else if matches!(reg_type, REG_SZ | REG_EXPAND_SZ) {
            assert!(encoded.len() >= 2 && encoded.ends_with(&[0, 0]));
        }
        let val = RegistryValue {
            name: "V".to_owned(),
            reg_type,
            data: encoded,
        };
        let dec_ansi = decode_value_bytes(&val, false);
        let dec_wide = decode_value_bytes(&val, true);
        if reg_type == REG_MULTI_SZ {
            assert!(dec_ansi.len() >= 2 && dec_ansi.ends_with(&[0, 0]));
        }
        assert_eq!(dec_wide, val.data);
    }

    assert!(start.elapsed().as_secs_f64() < 2.0);
}

#[test]
fn fuzz_printf_strtod_scanset_ip_time_evdev_resolver_and_xg_layout() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1370_0005_F00D_9999);

    // 1. Regression checks for UCRT printf hardening (unbounded width/prec & UTF-8 %.Ns truncation).
    let huge_pad = pad_formatted("42".to_owned(), usize::MAX, false, true);
    assert_eq!(huge_pad.len(), 65_536);
    assert_eq!(
        format_ucrt_printf_safe("%999999999999999999d", &[SafePrintfArg::Scalar(7)]).len(),
        65_536
    );
    assert_eq!(
        format_ucrt_printf_safe("%.99999999999999999d", &[SafePrintfArg::Scalar(7)]).len(),
        65_536
    );
    assert_eq!(
        format_ucrt_printf_safe(
            "%*d",
            &[
                SafePrintfArg::Scalar(i32::MIN as u64),
                SafePrintfArg::Scalar(1)
            ]
        )
        .len(),
        65_536
    );
    assert_eq!(
        format_ucrt_printf_safe("%.1s", &[SafePrintfArg::Str("€".to_owned())]),
        ""
    );
    assert_eq!(
        format_ucrt_printf_safe("%.2s", &[SafePrintfArg::Str("é!".to_owned())]),
        "é"
    );
    let huge_float =
        format_ucrt_printf_safe("%.99999999f", &[SafePrintfArg::Scalar(1.5f64.to_bits())]);
    assert!(huge_float.len() <= 1_100);

    // Fuzz UCRT printf with random format specs & mixed safe arguments.
    let fmt_frags = [
        "%",
        "%%",
        "%d",
        "%+08d",
        "%-10x",
        "%#X",
        "%o",
        "%u",
        "%I64d",
        "%lld",
        "%p",
        "%c",
        "%C",
        "%s",
        "%S",
        "%.3s",
        "%*.*d",
        "%.4f",
        "%e",
        "%G",
        "%n",
        "%999999d",
        "%.999999s",
        "€",
        "\0",
    ];
    for _ in 0..1000 {
        let fmt = rng.random_adversarial_text(&fmt_frags, 96);
        let mut args = Vec::with_capacity(6);
        for _ in 0..6 {
            match rng.next_usize(4) {
                0 => args.push(SafePrintfArg::Scalar(rng.next_u64())),
                1 => args.push(SafePrintfArg::Str(
                    rng.random_adversarial_text(&["abc", "€", "é", "\0", "hello"], 24),
                )),
                2 => args.push(SafePrintfArg::WStr(vec![0x0041, 0xD800, 0x20AC])),
                _ => args.push(SafePrintfArg::Null),
            }
        }
        let _ = format_ucrt_printf_safe(&fmt, &args);
    }

    // 2. strtod, scanset, integer scanner, IPv4/IPv6, GUID, BCP-47.
    let num_frags = [
        " ",
        "\t",
        "+",
        "-",
        "0",
        "0x",
        "0X",
        ".",
        "e",
        "E",
        "p",
        "P",
        "inf",
        "INF",
        "infinity",
        "nan",
        "NAN(abc_1)",
        "99999999999999",
        "1.25",
        "1p1024",
        "1p-2000",
        "f",
    ];
    let scan_frags = ["^", "]", "-", "a-z", "0-9", "z-a", "A", "[", "€"];
    for _ in 0..1200 {
        let num = rng.random_adversarial_text(&num_frags, 64);
        if let Some((val, consumed, _)) = parse_strtod_bytes(num.as_bytes()) {
            assert!(consumed <= num.len());
            let _ = val.is_finite();
        }
        if let Some((_, consumed)) =
            scan_integer_token(num.as_bytes(), [0, 8, 10, 16][rng.next_usize(4)])
        {
            assert!(consumed <= num.len());
        }
        let scan = rng.random_adversarial_text(&scan_frags, 32);
        if let Some((_, _, next_idx)) = match_scanset(scan.as_bytes(), 0) {
            assert!(next_idx <= scan.len());
        }
        let _ = utf8_seq_len(rng.next_u64() as u8);
    }

    // IPv4 & IPv6 round-trip + adversarial fuzzing.
    for _ in 0..500 {
        let mut v4 = [0u8; 4];
        rng.fill_bytes(&mut v4);
        assert_eq!(parse_ipv4_strict(&format_ipv4(v4)), Some(v4));

        let mut v6 = [0u8; 16];
        rng.fill_bytes(&mut v6);
        if rng.next_usize(3) == 0 {
            // Zero runs for RFC 5952 compression coverage.
            v6[4..12].fill(0);
        }
        assert_eq!(parse_ipv6_strict(&format_ipv6_rfc5952(v6)), Some(v6));

        let bad_ip = rng.random_adversarial_text(
            &[
                ":", "::", ":::", ".", "256", "01", "ffff", "1.2.3.4", "g", "0",
            ],
            48,
        );
        let _ = parse_ipv4_strict(&bad_ip);
        let _ = parse_ipv6_strict(&bad_ip);
        let _ = parse_braced_guid(&bad_ip);
        let _ = is_valid_bcp47_tag(&bad_ip);
    }
    assert!(parse_braced_guid("{01234567-89AB-CDEF-0123-456789ABCDEF}").is_some());

    // 3. FILETIME / SYSTEMTIME & CRT tm round-trips.
    for _ in 0..400 {
        let ticks = rng.next_u64();
        if let Some(st) = filetime_ticks_to_systemtime(ticks) {
            let round = systemtime_to_filetime_ticks(st).expect("valid systemtime");
            // FILETIME ticks have 100ns resolution; SYSTEMTIME has 1ms resolution.
            assert!(ticks - round < 10_000);
        }
        let rand_st = SystemTimeWin32 {
            w_year: rng.next_u16(),
            w_month: rng.next_u16(),
            w_day_of_week: rng.next_u16(),
            w_day: rng.next_u16(),
            w_hour: rng.next_u16(),
            w_minute: rng.next_u16(),
            w_second: rng.next_u16(),
            w_milliseconds: rng.next_u16(),
        };
        let _ = systemtime_to_filetime_ticks(rand_st);

        let secs = (rng.next_u64() as i64).clamp(-100, 32_536_799_999);
        if let Some(mut tm) = unix_secs_to_utc_tm(secs) {
            assert_eq!(normalize_tm_to_unix_secs(&mut tm), Some(secs));
        }
        let mut wild_tm = CrtTm {
            tm_sec: rng.next_u32() as i32,
            tm_min: rng.next_u32() as i32,
            tm_hour: rng.next_u32() as i32,
            tm_mday: rng.next_u32() as i32,
            tm_mon: rng.next_u32() as i32,
            tm_year: rng.next_u32() as i32,
            tm_wday: 0,
            tm_yday: 0,
            tm_isdst: 0,
        };
        let _ = normalize_tm_to_unix_secs(&mut wild_tm);
    }

    // 4. evdev, resolver, and xg_layout (regression + fuzz).
    let mut tracker = EvdevGamepadTracker::new();
    for _ in 0..400 {
        let len = (rng.next_usize(6) * LINUX_INPUT_EVENT_BYTES) + rng.next_usize(3);
        let mut buf = vec![0u8; len];
        rng.fill_bytes(&mut buf);
        if let Ok(events) = parse_input_events(&buf) {
            for ev in events {
                tracker.apply(&ev);
            }
        }
        let cap_str = rng.random_adversarial_text(&["0", "ffff", " ", "\n", "zzzz", "10000"], 40);
        if let Ok(words) = parse_capability_bitmap(&cap_str) {
            let _ = capability_has_bit(&words, rng.next_u16());
            let _ = is_gamepad(&words, &words);
        }
    }

    let dlls = [
        "kernel32.dll",
        "gameinput.dll",
        "xinput1_4.dll",
        "unknown.dll",
        "api-ms-win-core-synch-l1-2-0.dll",
    ];
    for i in 0..300 {
        let dll = dlls[i % dlls.len()];
        let _ = resolve_ordinal_symbol(dll, rng.next_u16());
        let sym_str =
            rng.random_adversarial_text(&["#", "1", "GetTickCount", "VirtualAlloc", "X", " "], 32);
        let _ = resolve_import_symbol_name(dll, &sym_str);
        let sym = if (i & 1) == 0 {
            ImportSymbol::ByOrdinal(rng.next_u16())
        } else {
            ImportSymbol::ByName {
                hint: rng.next_u16(),
                name: sym_str,
            }
        };
        let _ = classify_import(dll, &sym);
    }

    // Regression: mip_levels >= 32 and giant swizzle dimensions must error cleanly without panic/OOM.
    let bad_mip_desc = XgTextureDesc {
        dimension: XgTextureDimension::Tex2D,
        width: 256,
        height: 256,
        depth_or_array_size: 1,
        mip_levels: u32::MAX,
        format: XgFormat::R8G8B8A8Unorm,
        allow_display: false,
        allow_render_target: false,
        allow_unordered_access: false,
    };
    let err = compute_texture_layout(&bad_mip_desc).expect_err("reject >32 mip levels");
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    let formats = [
        XgFormat::R8Unorm,
        XgFormat::R8G8B8A8Unorm,
        XgFormat::Bc1Unorm,
        XgFormat::Bc7Unorm,
        XgFormat::D32Float,
    ];
    for i in 0..200 {
        let desc = XgTextureDesc {
            dimension: if (i & 1) == 0 {
                XgTextureDimension::Tex2D
            } else {
                XgTextureDimension::Tex3D
            },
            width: rng.next_u32() % 256,
            height: rng.next_u32() % 256,
            depth_or_array_size: rng.next_u32() % 16,
            mip_levels: rng.next_u32() % 40,
            format: formats[i % formats.len()],
            allow_display: (i & 2) != 0,
            allow_render_target: false,
            allow_unordered_access: false,
        };
        if let Ok(layout) = compute_texture_layout(&desc) {
            if desc.width <= 64 && desc.height <= 64 {
                let src = rng.random_bytes(1024);
                let _ = tile_linear_to_xg_64kb(&desc, &layout, 0, &src);
                let _ = untile_xg_64kb_to_linear(&desc, &layout, 0, &src);
            }
        }
    }

    // Verify 64KB Morton tile/untile exact round-trip for 64x64 RGBA8.
    let rt_desc = XgTextureDesc {
        dimension: XgTextureDimension::Tex2D,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: XgFormat::R8G8B8A8Unorm,
        allow_display: false,
        allow_render_target: false,
        allow_unordered_access: false,
    };
    let rt_layout = compute_texture_layout(&rt_desc).expect("64x64 layout");
    let mut linear = vec![0u8; 64 * 64 * 4];
    rng.fill_bytes(&mut linear);
    let tiled = tile_linear_to_xg_64kb(&rt_desc, &rt_layout, 0, &linear).expect("tile");
    let untiled = untile_xg_64kb_to_linear(&rt_desc, &rt_layout, 0, &tiled).expect("untile");
    assert_eq!(untiled, linear);
    let _: fn(&str) -> AlError = |s| AlError::invalid_input("test", s);

    assert!(start.elapsed().as_secs_f64() < 2.0);
}
