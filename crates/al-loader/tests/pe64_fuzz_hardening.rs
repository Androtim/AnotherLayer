#![forbid(unsafe_code)]

use al_loader::apiset::{canonical_module_name, resolve_api_set, ApiSetResolver};
use al_loader::debug_exports::{
    extract_codeview_rsds, parse_codeview_rsds, parse_debug_directory,
    parse_debug_directory_from_mapped, parse_export_directory, parse_export_directory_from_mapped,
    parse_forwarder_string, resolve_export_chain, ExportDirectory, ExportEntry, ExportTarget,
    ForwardedSymbol, IMAGE_DIRECTORY_ENTRY_DEBUG,
};
use al_loader::delay_import;
use al_loader::delay_imports;
use al_loader::load_config::{parse_load_config, parse_load_config_from_mapped};
use al_loader::pdata_isa::{
    parse_runtime_functions, parse_unwind_info, resolve_unwind_info,
    rewrite_amd_isa_in_mapped_image, scan_code_buffer_amd_isa, scan_pdata_amd_isa, RuntimeFunction,
};
use al_loader::reloc::{apply_base_relocations, parse_base_relocations};
use al_loader::resources::{
    extract_manifest_utf8, extract_manifest_utf8_in_pe, extract_version_info,
    extract_version_info_in_pe, find_resource, find_resource_in_pe, list_resource_types,
    list_resource_types_in_pe, list_resources, list_resources_in_pe, parse_vs_fixed_file_info,
    ResourceId, CREATEPROCESS_MANIFEST_RESOURCE_ID, IMAGE_DIRECTORY_ENTRY_RESOURCE, LANG_EN_US,
    LANG_NEUTRAL, RT_MANIFEST, RT_VERSION,
};
use al_loader::tls::{parse_static_tls, parse_static_tls_from_mapped};
use al_loader::{
    run_m1_loader_pipeline, DataDirectory, Pe64Image, IMAGE_DIRECTORY_ENTRY_BASERELOC,
    IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, IMAGE_DIRECTORY_ENTRY_EXCEPTION,
    IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG,
    IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE, IMAGE_ORDINAL_FLAG64,
};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

const IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
const DOS_LFANEW_OFF: usize = 0x3C;
const MAX_FUZZ_MAPPED_BYTES: u32 = 1024 * 1024;

/// Deterministic 64-bit SplitMix64 PRNG (zero external dependencies).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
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

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }
}

fn write_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

struct SectionSpec<'a> {
    name: &'a [u8],
    virt_size: u32,
    virt_addr: u32,
    raw_size: u32,
    raw_ptr: u32,
    characteristics: u32,
}

fn write_section_hdr(buf: &mut [u8], sec_off: usize, spec: SectionSpec<'_>) {
    let n = spec.name.len().min(8);
    buf[sec_off..sec_off + n].copy_from_slice(&spec.name[..n]);
    write_u32(buf, sec_off + 8, spec.virt_size);
    write_u32(buf, sec_off + 12, spec.virt_addr);
    write_u32(buf, sec_off + 16, spec.raw_size);
    write_u32(buf, sec_off + 20, spec.raw_ptr);
    write_u32(buf, sec_off + 36, spec.characteristics);
}

/// Rich synthetic PE64 image containing `.text`, `.rdata` (imports, exports, debug RSDS,
/// load config), `.didat` (delay imports), `.pdata`, `.xdata`, `.reloc`, `.tls`, and `.rsrc`.
fn build_rich_synthetic_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0x1600];

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    let e_lfanew = 0x80usize;
    write_u32(&mut img, DOS_LFANEW_OFF, e_lfanew as u32);
    write_u32(&mut img, e_lfanew, IMAGE_NT_SIGNATURE);

    let coff = e_lfanew + 4;
    write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff + 2, 8);
    write_u16(&mut img, coff + 16, 240);
    write_u16(&mut img, coff + 18, 0x2022);

    let opt = coff + 20;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    img[opt + 2] = 14;
    write_u32(&mut img, opt + 4, 0x200);
    write_u32(&mut img, opt + 16, 0x1000);
    write_u64(&mut img, opt + 24, IMAGE_BASE);
    write_u32(&mut img, opt + 32, 0x1000);
    write_u32(&mut img, opt + 36, 0x200);
    write_u32(&mut img, opt + 56, 0x9000);
    write_u32(&mut img, opt + 60, 0x400);
    write_u16(&mut img, opt + 68, 3);
    write_u16(&mut img, opt + 70, 0x0140);
    write_u32(&mut img, opt + 108, 16);

    let dd = opt + 112;
    // [0] Export
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8, 0x20A0);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8 + 4, 0x80);
    // [1] Import
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8, 0x2000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4, 40);
    // [2] Resource
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8, 0x8000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8 + 4, 0x200);
    // [3] Exception (.pdata)
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8, 0x4000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8 + 4, 24);
    // [5] BaseReloc
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8, 0x6000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4, 16);
    // [6] Debug
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_DEBUG * 8, 0x2120);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_DEBUG * 8 + 4, 28);
    // [9] TLS
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8, 0x7000);
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4, 40);
    // [10] Load Config
    write_u32(&mut img, dd + IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG * 8, 0x2200);
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG * 8 + 4,
        328,
    );
    // [13] Delay Import
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8,
        0x3000,
    );
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8 + 4,
        64,
    );

    let sec = opt + 240;
    let specs = [
        SectionSpec {
            name: b".text",
            virt_size: 0x200,
            virt_addr: 0x1000,
            raw_size: 0x200,
            raw_ptr: 0x400,
            characteristics: 0x6000_0020,
        },
        SectionSpec {
            name: b".rdata",
            virt_size: 0x400,
            virt_addr: 0x2000,
            raw_size: 0x400,
            raw_ptr: 0x600,
            characteristics: 0x4000_0040,
        },
        SectionSpec {
            name: b".didat",
            virt_size: 0x200,
            virt_addr: 0x3000,
            raw_size: 0x200,
            raw_ptr: 0xA00,
            characteristics: 0xC000_0040,
        },
        SectionSpec {
            name: b".pdata",
            virt_size: 0x200,
            virt_addr: 0x4000,
            raw_size: 0x200,
            raw_ptr: 0xC00,
            characteristics: 0x4000_0040,
        },
        SectionSpec {
            name: b".xdata",
            virt_size: 0x200,
            virt_addr: 0x5000,
            raw_size: 0x200,
            raw_ptr: 0xE00,
            characteristics: 0x4000_0040,
        },
        SectionSpec {
            name: b".reloc",
            virt_size: 0x200,
            virt_addr: 0x6000,
            raw_size: 0x200,
            raw_ptr: 0x1000,
            characteristics: 0x4200_0040,
        },
        SectionSpec {
            name: b".tls",
            virt_size: 0x200,
            virt_addr: 0x7000,
            raw_size: 0x200,
            raw_ptr: 0x1200,
            characteristics: 0xC000_0040,
        },
        SectionSpec {
            name: b".rsrc",
            virt_size: 0x200,
            virt_addr: 0x8000,
            raw_size: 0x200,
            raw_ptr: 0x1400,
            characteristics: 0x4000_0040,
        },
    ];
    for (idx, s) in specs.into_iter().enumerate() {
        write_section_hdr(&mut img, sec + idx * 40, s);
    }

    // .text (raw 0x400)
    let code = [
        0x0F, 0x01, 0xFC, // clzero
        0x66, 0x0F, 0x78, 0xC0, 0x08, 0x04, // extrq xmm0, 8, 4
        0xF2, 0x0F, 0x78, 0xC1, 0x08, 0x04, // insertq xmm0, xmm1, 8, 4
        0x0F, 0x01, 0xFA, // monitorx
        0x0F, 0x01, 0xFB, // mwaitx
        0xC3, // ret
    ];
    img[0x400..0x400 + code.len()].copy_from_slice(&code);
    write_u64(&mut img, 0x440, IMAGE_BASE + 0x2000);
    write_u32(&mut img, 0x450, 0x4000_2010);
    img[0x460..0x4A0].fill(0xCC);

    // .rdata imports (raw 0x600 = VA 0x2000)
    write_u32(&mut img, 0x600, 0x2030);
    write_u32(&mut img, 0x600 + 12, 0x2050);
    write_u32(&mut img, 0x600 + 16, 0x2040);
    write_u64(&mut img, 0x630, 0x2080);
    write_u64(&mut img, 0x638, IMAGE_ORDINAL_FLAG64 | 1);
    let imp_dll = b"api-ms-win-core-processthreads-l1-1-0.dll\0";
    img[0x650..0x650 + imp_dll.len()].copy_from_slice(imp_dll);
    write_u16(&mut img, 0x680, 0);
    let imp_sym = b"GetCurrentProcessId\0";
    img[0x682..0x682 + imp_sym.len()].copy_from_slice(imp_sym);

    // .rdata exports (raw 0x6A0 = VA 0x20A0, size 0x80)
    write_u32(&mut img, 0x6A0 + 12, 0x20C8); // Name RVA
    write_u32(&mut img, 0x6A0 + 16, 1); // Base
    write_u32(&mut img, 0x6A0 + 20, 2); // NumberOfFunctions
    write_u32(&mut img, 0x6A0 + 24, 2); // NumberOfNames
    write_u32(&mut img, 0x6A0 + 28, 0x20D8); // AddressOfFunctions
    write_u32(&mut img, 0x6A0 + 32, 0x20E0); // AddressOfNames
    write_u32(&mut img, 0x6A0 + 36, 0x2110); // AddressOfNameOrdinals
    let exp_dll = b"al_test.dll\0";
    img[0x6C8..0x6C8 + exp_dll.len()].copy_from_slice(exp_dll);
    write_u32(&mut img, 0x6D8, 0x1000); // EAT[0] -> local RVA
    write_u32(&mut img, 0x6DC, 0x20E8); // EAT[1] -> forwarder inside [0x20A0, 0x2120)
    write_u32(&mut img, 0x6E0, 0x20F8); // Names[0]
    write_u32(&mut img, 0x6E4, 0x2104); // Names[1]
    let fwd = b"KERNEL32.Sleep\0";
    img[0x6E8..0x6E8 + fwd.len()].copy_from_slice(fwd);
    let sym0 = b"RunEntry\0";
    img[0x6F8..0x6F8 + sym0.len()].copy_from_slice(sym0);
    let sym1 = b"SleepFwd\0";
    img[0x704..0x704 + sym1.len()].copy_from_slice(sym1);
    write_u16(&mut img, 0x710, 0);
    write_u16(&mut img, 0x712, 1);

    // .rdata debug RSDS (raw 0x720 = VA 0x2120)
    write_u32(&mut img, 0x720 + 12, 2); // CODEVIEW
    write_u32(&mut img, 0x720 + 16, 36); // SizeOfData
    write_u32(&mut img, 0x720 + 20, 0x2140); // AddressOfRawData
    write_u32(&mut img, 0x720 + 24, 0x740); // PointerToRawData
    img[0x740..0x744].copy_from_slice(b"RSDS");
    img[0x744..0x754].copy_from_slice(&[1u8; 16]);
    write_u32(&mut img, 0x754, 1);
    let pdb = b"al_test.pdb\0";
    img[0x758..0x758 + pdb.len()].copy_from_slice(pdb);

    // .rdata load config (raw 0x800 = VA 0x2200, size 328)
    write_u32(&mut img, 0x800, 328);
    write_u64(&mut img, 0x800 + 88, IMAGE_BASE + 0x2380);
    write_u32(&mut img, 0x800 + 144, 0x0000_0100);

    // .didat delay imports (raw 0xA00 = VA 0x3000)
    write_u32(&mut img, 0xA00, 1); // grAttrs = 1 (RVA)
    write_u32(&mut img, 0xA00 + 4, 0x3060);
    write_u32(&mut img, 0xA00 + 8, 0x3040);
    write_u32(&mut img, 0xA00 + 12, 0x3048);
    write_u32(&mut img, 0xA00 + 16, 0x3050);
    write_u64(&mut img, 0xA50, 0x3090);
    let delay_dll = b"api-ms-win-core-sysinfo-l1-2-0.dll\0";
    img[0xA60..0xA60 + delay_dll.len()].copy_from_slice(delay_dll);
    write_u16(&mut img, 0xA90, 7);
    let delay_sym = b"GetSystemInfo\0";
    img[0xA92..0xA92 + delay_sym.len()].copy_from_slice(delay_sym);

    // .pdata (raw 0xC00 = VA 0x4000)
    write_u32(&mut img, 0xC00, 0x1000);
    write_u32(&mut img, 0xC04, 0x1016);
    write_u32(&mut img, 0xC08, 0x5000);
    write_u32(&mut img, 0xC0C, 0x1016);
    write_u32(&mut img, 0xC10, 0x1020);
    write_u32(&mut img, 0xC14, 0x5010);

    // .xdata (raw 0xE00 = VA 0x5000)
    img[0xE00] = 0x01; // version 1, flags 0
    img[0xE01] = 0x04;
    img[0xE02] = 0x01; // 1 code
    img[0xE04] = 0x04;
    img[0xE05] = 0x02; // UWOP_ALLOC_SMALL
    img[0xE10] = 0x09; // version 1, EHANDLER
    write_u32(&mut img, 0xE14, 0x1015);

    // .reloc (raw 0x1000 = VA 0x6000)
    write_u32(&mut img, 0x1000, 0x1000);
    write_u32(&mut img, 0x1004, 16);
    write_u16(&mut img, 0x1008, (10 << 12) | 0x040);
    write_u16(&mut img, 0x100A, (3 << 12) | 0x050);
    write_u16(&mut img, 0x100C, 0);
    write_u16(&mut img, 0x100E, 0);

    // .tls (raw 0x1200 = VA 0x7000)
    write_u64(&mut img, 0x1200, IMAGE_BASE + 0x7040);
    write_u64(&mut img, 0x1208, IMAGE_BASE + 0x7050);
    write_u64(&mut img, 0x1210, IMAGE_BASE + 0x7060);
    write_u64(&mut img, 0x1218, IMAGE_BASE + 0x7070);
    write_u32(&mut img, 0x1220, 32);
    img[0x1240..0x1250].copy_from_slice(b"AL_TLS_TEMPLATE\0");
    write_u64(&mut img, 0x1270, IMAGE_BASE + 0x1015);

    // .rsrc (raw 0x1400 = VA 0x8000)
    write_u16(&mut img, 0x1400 + 14, 1); // root: 1 ID entry
    write_u32(&mut img, 0x1400 + 16, RT_MANIFEST);
    write_u32(&mut img, 0x1400 + 20, 0x8000_0018);
    write_u16(&mut img, 0x1418 + 14, 1); // name dir: 1 ID entry
    write_u32(&mut img, 0x1418 + 16, CREATEPROCESS_MANIFEST_RESOURCE_ID);
    write_u32(&mut img, 0x1418 + 20, 0x8000_0030);
    write_u16(&mut img, 0x1430 + 14, 1); // lang dir: 1 ID entry
    write_u32(&mut img, 0x1430 + 16, LANG_EN_US as u32);
    write_u32(&mut img, 0x1430 + 20, 0x48);
    let manifest = b"<assembly manifestVersion=\"1.0\"/>";
    write_u32(&mut img, 0x1448, 0x8060);
    write_u32(&mut img, 0x1448 + 4, manifest.len() as u32);
    write_u32(&mut img, 0x1448 + 8, 65001);
    img[0x1460..0x1460 + manifest.len()].copy_from_slice(manifest);

    img
}

/// Minimal valid PE64 image with legacy VA-based delay import (`grAttrs = 0`).
fn build_legacy_delay_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0x800];
    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, DOS_LFANEW_OFF, 0x80);
    write_u32(&mut img, 0x80, IMAGE_NT_SIGNATURE);

    let coff = 0x84usize;
    write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff + 2, 2);
    write_u16(&mut img, coff + 16, 240);
    write_u16(&mut img, coff + 18, 0x0022);

    let opt = coff + 20;
    let base32 = 0x1000_0000u64;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt + 16, 0x1000);
    write_u64(&mut img, opt + 24, base32);
    write_u32(&mut img, opt + 32, 0x1000);
    write_u32(&mut img, opt + 36, 0x200);
    write_u32(&mut img, opt + 56, 0x3000);
    write_u32(&mut img, opt + 60, 0x400);
    write_u16(&mut img, opt + 68, 3);
    write_u32(&mut img, opt + 108, 16);

    let dd = opt + 112;
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8,
        0x2000,
    );
    write_u32(
        &mut img,
        dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8 + 4,
        64,
    );

    let sec = opt + 240;
    write_section_hdr(
        &mut img,
        sec,
        SectionSpec {
            name: b".text",
            virt_size: 0x200,
            virt_addr: 0x1000,
            raw_size: 0x200,
            raw_ptr: 0x400,
            characteristics: 0x6000_0020,
        },
    );
    write_section_hdr(
        &mut img,
        sec + 40,
        SectionSpec {
            name: b".didat",
            virt_size: 0x200,
            virt_addr: 0x2000,
            raw_size: 0x200,
            raw_ptr: 0x600,
            characteristics: 0xC000_0040,
        },
    );
    img[0x400] = 0xC3;

    write_u32(&mut img, 0x600, 0); // legacy VA encoding
    write_u32(&mut img, 0x604, 0x1000_2060);
    write_u32(&mut img, 0x608, 0x1000_2040);
    write_u32(&mut img, 0x60C, 0x1000_2048);
    write_u32(&mut img, 0x610, 0x1000_2050);
    write_u64(&mut img, 0x650, base32 + 0x2080);
    let dll = b"USER32.dll\0";
    img[0x660..0x660 + dll.len()].copy_from_slice(dll);
    write_u16(&mut img, 0x680, 1);
    let sym = b"MessageBoxW\0";
    img[0x682..0x682 + sym.len()].copy_from_slice(sym);

    img
}

/// Minimal valid empty PE64 with a single `.text` section and zero data directories.
fn build_minimal_empty_pe64() -> Vec<u8> {
    let mut img = vec![0u8; 0x600];
    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, DOS_LFANEW_OFF, 0x80);
    write_u32(&mut img, 0x80, IMAGE_NT_SIGNATURE);

    let coff = 0x84usize;
    write_u16(&mut img, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, coff + 2, 1);
    write_u16(&mut img, coff + 16, 240);
    write_u16(&mut img, coff + 18, 0x0022);

    let opt = coff + 20;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt + 16, 0x1000);
    write_u64(&mut img, opt + 24, IMAGE_BASE);
    write_u32(&mut img, opt + 32, 0x1000);
    write_u32(&mut img, opt + 36, 0x200);
    write_u32(&mut img, opt + 56, 0x2000);
    write_u32(&mut img, opt + 60, 0x400);
    write_u16(&mut img, opt + 68, 3);
    write_u32(&mut img, opt + 108, 16);

    let sec = opt + 240;
    write_section_hdr(
        &mut img,
        sec,
        SectionSpec {
            name: b".text",
            virt_size: 0x200,
            virt_addr: 0x1000,
            raw_size: 0x200,
            raw_ptr: 0x400,
            characteristics: 0x6000_0020,
        },
    );
    img[0x400] = 0xC3;
    img
}

/// Runs all raw-PE and mapped-buffer parser entrypoints on `raw` inside `catch_unwind`.
/// If `fallback_pe` is provided and `Pe64Image::parse(raw)` fails, sub-parsers are also
/// exercised against `fallback_pe` so header corruption does not shield sub-parsers.
fn exercise_all_parsers_no_panic(raw: &[u8], fallback_pe: Option<&Pe64Image>, rng_seed: u64) {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let parsed = Pe64Image::parse(raw);

        if let Ok(ref pe) = parsed {
            let _ = pe.rva_to_file_offset(0x1000);
            let _ = pe.canonical_import_modules();
            if pe.optional.size_of_image <= MAX_FUZZ_MAPPED_BYTES {
                let _ = pe.map_image_buffer(raw, None);
                let _ =
                    run_m1_loader_pipeline(raw, Some(IMAGE_BASE + 0x20_0000), Some(0x1100), None);
            }
            exercise_raw_pe_subparsers(raw, pe);
        } else if let Some(pe) = fallback_pe {
            exercise_raw_pe_subparsers(raw, pe);
        }

        // Exercise mapped / standalone buffer parsers directly on `raw`.
        let _ = delay_imports::parse_delay_imports_from_mapped(raw, IMAGE_BASE);
        let _ = parse_load_config_from_mapped(raw);
        let _ = parse_codeview_rsds(raw);
        let _ = parse_vs_fixed_file_info(raw);
        let _ = parse_unwind_info(raw, 0);
        let _ = parse_unwind_info(raw, (rng_seed as usize) % (raw.len().saturating_add(1)));

        let rva_a = ((rng_seed >> 8) as u32) & 0xFFFF;
        let size_a = ((rng_seed >> 24) as u32) & 0xFFFF;
        let _ = parse_export_directory_from_mapped(raw, rva_a, size_a);
        let _ = parse_debug_directory_from_mapped(raw, rva_a, size_a);
        let _ = list_resources(raw, rva_a, size_a);
        let _ = list_resource_types(raw, rva_a, size_a);
        let _ = find_resource(
            raw,
            rva_a,
            size_a,
            ResourceId::Id(RT_MANIFEST),
            ResourceId::Id(CREATEPROCESS_MANIFEST_RESOURCE_ID),
            LANG_NEUTRAL,
        );
        let _ = extract_manifest_utf8(raw, rva_a, size_a);
        let _ = extract_version_info(raw, rva_a, size_a);

        let scan = scan_code_buffer_amd_isa(raw, 0x1000);
        if raw.len() <= 64 * 1024 {
            let mut scratch = raw.to_vec();
            let _ = rewrite_amd_isa_in_mapped_image(&mut scratch, &scan, Some(0), None);
        }

        let rf = RuntimeFunction {
            begin_rva: 0,
            end_rva: raw.len() as u32,
            unwind_info_rva: (rng_seed as u32) & 0xFFF,
        };
        let _ = resolve_unwind_info(raw, rf);

        if let Ok(text) = std::str::from_utf8(raw) {
            let _ = parse_forwarder_string(text);
            let _ = resolve_api_set(text);
            let _ = canonical_module_name(text);
        }
    }));

    assert!(
        res.is_ok(),
        "panic detected during parser fuzzing (seed=0x{rng_seed:016x}, len={})",
        raw.len()
    );
}

fn exercise_raw_pe_subparsers(raw: &[u8], pe: &Pe64Image) {
    let _ = list_resources_in_pe(raw, pe);
    let _ = list_resource_types_in_pe(raw, pe);
    let _ = find_resource_in_pe(
        raw,
        pe,
        ResourceId::Id(RT_MANIFEST),
        ResourceId::Id(CREATEPROCESS_MANIFEST_RESOURCE_ID),
        LANG_NEUTRAL,
    );
    let _ = find_resource_in_pe(
        raw,
        pe,
        ResourceId::Id(RT_VERSION),
        ResourceId::Id(1),
        LANG_EN_US,
    );
    let _ = extract_manifest_utf8_in_pe(raw, pe);
    let _ = extract_version_info_in_pe(raw, pe);

    let _ = parse_export_directory(raw, pe);
    let _ = parse_debug_directory(raw, pe);
    let _ = extract_codeview_rsds(raw, pe);

    let _ = delay_import::parse_delay_imports(raw, &pe.optional, &pe.sections);
    let _ = delay_imports::parse_delay_imports(pe, raw);
    let _ = parse_load_config(pe, raw);

    if let Ok(relocs) = parse_base_relocations(raw, pe) {
        if pe.optional.size_of_image <= MAX_FUZZ_MAPPED_BYTES {
            let mut dummy_mapped = vec![0u8; pe.optional.size_of_image.min(65536) as usize];
            let _ = apply_base_relocations(
                &mut dummy_mapped,
                &relocs,
                pe.optional.image_base,
                pe.optional.image_base.wrapping_add(0x10_0000),
                None,
            );
        }
    }

    let _ = parse_static_tls(raw, pe, None);
    let _ = parse_static_tls_from_mapped(raw, pe, pe.optional.image_base, None);
    let _ = parse_runtime_functions(raw, pe);
    let _ = scan_pdata_amd_isa(raw, pe, None);
}

#[test]
fn rich_corpus_baseline_parses_all_directories_cleanly() {
    let rich = build_rich_synthetic_pe64();
    let pe = Pe64Image::parse(&rich).expect("rich synthetic PE64 parses");
    assert_eq!(pe.sections.len(), 8);
    assert_eq!(pe.imports.len(), 1);
    assert_eq!(pe.delay_imports.len(), 1);

    let mapped = pe.map_image_buffer(&rich, None).expect("map rich PE64");

    assert_eq!(list_resources_in_pe(&rich, &pe).unwrap().len(), 1);
    assert_eq!(list_resources(&mapped, 0x8000, 0x200).unwrap().len(), 1);
    assert!(extract_manifest_utf8_in_pe(&rich, &pe).unwrap().is_some());

    let exp = parse_export_directory(&rich, &pe).unwrap().unwrap();
    assert_eq!(exp.entries.len(), 2);
    assert!(parse_export_directory_from_mapped(&mapped, 0x20A0, 0x80)
        .unwrap()
        .is_some());

    let dbg = parse_debug_directory(&rich, &pe).unwrap();
    assert_eq!(dbg.len(), 1);
    assert!(dbg[0].codeview.is_some());
    assert!(
        parse_debug_directory_from_mapped(&mapped, 0x2120, 28)
            .unwrap()
            .len()
            == 1
    );

    let delay_m = delay_imports::parse_delay_imports(&pe, &rich).unwrap();
    assert_eq!(delay_m.len(), 1);
    assert_eq!(
        delay_imports::parse_delay_imports_from_mapped(&mapped, IMAGE_BASE)
            .unwrap()
            .len(),
        1
    );

    assert!(parse_load_config(&pe, &rich).unwrap().is_some());
    assert!(parse_load_config_from_mapped(&mapped).unwrap().is_some());
    assert_eq!(parse_base_relocations(&rich, &pe).unwrap().total_entries, 4);
    assert!(parse_static_tls(&rich, &pe, None).unwrap().is_some());
    assert!(parse_static_tls_from_mapped(&mapped, &pe, IMAGE_BASE, None)
        .unwrap()
        .is_some());

    let scan = scan_pdata_amd_isa(&rich, &pe, None).unwrap();
    assert_eq!(scan.runtime_functions.len(), 2);
    assert_eq!(scan.detected_sites.len(), 5);
    let (_, _, audit) =
        run_m1_loader_pipeline(&rich, Some(IMAGE_BASE + 0x10_0000), Some(0x1100), None)
            .expect("M1 pipeline succeeds");
    assert_eq!(audit.isa_rewrite_plan.rewritten_inline_or_trampoline, 5);

    let legacy = build_legacy_delay_pe64();
    let legacy_pe = Pe64Image::parse(&legacy).expect("legacy PE64 parses");
    assert_eq!(legacy_pe.delay_imports.len(), 1);
    assert!(!legacy_pe.delay_imports[0].uses_rva);
}

#[test]
fn truncation_at_every_boundary_and_zeroed_headers_never_panic() {
    let minimal = build_minimal_empty_pe64();
    let min_pe = Pe64Image::parse(&minimal).expect("minimal PE64 parses");
    for len in 0..=minimal.len() {
        exercise_all_parsers_no_panic(&minimal[..len], Some(&min_pe), len as u64);
    }

    let rich = build_rich_synthetic_pe64();
    let rich_pe = Pe64Image::parse(&rich).expect("rich PE64 parses");
    for len in (0..=rich.len()).step_by(16) {
        exercise_all_parsers_no_panic(&rich[..len], Some(&rich_pe), 0x10000 + len as u64);
    }
    exercise_all_parsers_no_panic(&rich[..rich.len() - 1], Some(&rich_pe), 0x1FFFF);

    // Zeroed headers of critical lengths
    for &zlen in &[0usize, 1, 2, 63, 64, 128, 256, 512, 1024, 4096] {
        let zeros = vec![0u8; zlen];
        exercise_all_parsers_no_panic(&zeros, Some(&rich_pe), zlen as u64);
    }

    // Zeroed sub-regions inside rich PE64
    for &(off, span) in &[
        (0usize, 64usize), // DOS header
        (0x80, 4),         // NT signature
        (0x84, 20),        // COFF header
        (0x98, 240),       // Optional header
        (0x188, 320),      // Section table
        (0x600, 0x400),    // .rdata
        (0xA00, 0x200),    // .didat
        (0xC00, 0x200),    // .pdata
        (0x1000, 0x200),   // .reloc
        (0x1200, 0x200),   // .tls
        (0x1400, 0x200),   // .rsrc
    ] {
        let mut buf = rich.clone();
        buf[off..off + span].fill(0);
        exercise_all_parsers_no_panic(&buf, Some(&rich_pe), (off as u64) ^ 0x55AA);
    }
}

#[test]
fn oversized_fields_and_extreme_alignments_never_panic_or_oom() {
    let rich = build_rich_synthetic_pe64();
    let rich_pe = Pe64Image::parse(&rich).expect("rich PE64 parses");
    let mapped_rich = rich_pe
        .map_image_buffer(&rich, None)
        .expect("map rich PE64");

    let extreme_u32s = [
        0u32,
        1,
        3,
        7,
        15,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_FFF0,
        0xFFFF_FFFF,
    ];

    // Header & alignment extremes
    let header_u32_offsets = [
        DOS_LFANEW_OFF,
        0x98 + 32,  // SectionAlignment
        0x98 + 36,  // FileAlignment
        0x98 + 56,  // SizeOfImage
        0x98 + 60,  // SizeOfHeaders
        0x98 + 108, // NumberOfRvaAndSizes
    ];
    for &off in &header_u32_offsets {
        for &val in &extreme_u32s {
            let mut buf = rich.clone();
            write_u32(&mut buf, off, val);
            exercise_all_parsers_no_panic(&buf, Some(&rich_pe), u64::from(val));
        }
    }

    // Extreme COFF NumberOfSections & SizeOfOptionalHeader
    for &val in &[0u16, 1, 0x7FFF, 0xFFFF] {
        let mut buf = rich.clone();
        write_u16(&mut buf, 0x86, val);
        exercise_all_parsers_no_panic(&buf, Some(&rich_pe), u64::from(val));

        let mut buf2 = rich.clone();
        write_u16(&mut buf2, 0x94, val);
        exercise_all_parsers_no_panic(&buf2, Some(&rich_pe), u64::from(val) << 16);
    }

    // Extreme DataDirectory (VirtualAddress, Size) across every directory slot
    for dir_idx in 0..16 {
        let dir_off = 0x98 + 112 + dir_idx * 8;
        for &val in &extreme_u32s {
            let mut buf_rva = rich.clone();
            write_u32(&mut buf_rva, dir_off, val);
            exercise_all_parsers_no_panic(&buf_rva, Some(&rich_pe), val as u64);

            let mut buf_sz = rich.clone();
            write_u32(&mut buf_sz, dir_off + 4, val);
            exercise_all_parsers_no_panic(&buf_sz, Some(&rich_pe), (val as u64) ^ 0xA5A5);
        }
    }

    // Extreme section VirtualSize / VirtualAddress / SizeOfRawData / PointerToRawData
    for sec_idx in 0..8 {
        let sec_off = 0x188 + sec_idx * 40;
        for field_off in [8usize, 12, 16, 20] {
            for &val in &extreme_u32s {
                let mut buf = rich.clone();
                write_u32(&mut buf, sec_off + field_off, val);
                exercise_all_parsers_no_panic(&buf, None, u64::from(val));
            }
        }
    }

    // Direct Pe64Image metadata mutations (exercises overflow guards in sub-parsers directly)
    let mut bad_pe = rich_pe.clone();
    for sec in &mut bad_pe.sections {
        sec.pointer_to_raw_data = 0xFFFF_FFF0;
        sec.size_of_raw_data = 0xFFFF_FFFF;
        sec.virtual_size = 0x7FFF_FFFF;
    }
    exercise_all_parsers_no_panic(&rich, Some(&bad_pe), 0xDEAD_BEEF);

    // Direct mapped_rich size/RVA extremes
    for &val in &extreme_u32s {
        let res = catch_unwind(AssertUnwindSafe(|| {
            let _ = parse_export_directory_from_mapped(&mapped_rich, val, val);
            let _ = parse_debug_directory_from_mapped(&mapped_rich, val, val);
            let _ = list_resources(&mapped_rich, val, val);
            let _ = list_resource_types(&mapped_rich, val, val);
            let _ = extract_manifest_utf8(&mapped_rich, val, val);
            let _ = extract_version_info(&mapped_rich, val, val);
            let _ = scan_code_buffer_amd_isa(&rich[..32], val);
        }));
        assert!(res.is_ok(), "panic on extreme mapped RVA/size 0x{val:08x}");
    }

    // Targeted regression for rewrite_amd_isa_in_mapped_image with near-u32::MAX RVA and OOB site
    let res = catch_unwind(AssertUnwindSafe(|| {
        let clzero_bytes = [0x0F, 0x01, 0xFC, 0xC3];
        let scan_max = scan_code_buffer_amd_isa(&clzero_bytes, 0xFFFF_FFFD);
        let mut small_mapped = vec![0xCCu8; 64];
        let _ = rewrite_amd_isa_in_mapped_image(&mut small_mapped, &scan_max, Some(0), None);

        // Site near end of small_mapped with nearby 0xCC slack
        let scan_edge = scan_code_buffer_amd_isa(&clzero_bytes, 62);
        let _ = rewrite_amd_isa_in_mapped_image(&mut small_mapped, &scan_edge, Some(0), None);
    }));
    assert!(
        res.is_ok(),
        "panic in rewrite_amd_isa_in_mapped_image edge case"
    );

    // Targeted regression for parse_static_tls raw offset overflow (sec.pointer_to_raw_data + delta)
    // and oversized template allocation on a truncated buffer.
    let res_tls = catch_unwind(AssertUnwindSafe(|| {
        let mut tls_pe = rich_pe.clone();
        // Keep .tls directory readable (at 0x7000 -> raw 0x1200), but make .text raw ptr overflow
        // when TLS template points into .text + 0x100.
        tls_pe.sections[0].pointer_to_raw_data = 0xFFFF_FFF0;
        let mut tls_bytes = rich.clone();
        // Point TLS StartAddressOfRawData to ImageBase + 0x1100 and EndAddressOfRawData to + 0x1110
        write_u64(&mut tls_bytes, 0x1200, IMAGE_BASE + 0x1100);
        write_u64(&mut tls_bytes, 0x1208, IMAGE_BASE + 0x1110);
        let _ = parse_static_tls(&tls_bytes, &tls_pe, None);

        // Also test 16 MiB template on a tiny file (must fail bounds check without 16 MiB alloc)
        write_u64(&mut tls_bytes, 0x1200, IMAGE_BASE + 0x7040);
        write_u64(&mut tls_bytes, 0x1208, IMAGE_BASE + 0x7040 + 0x00FF_0000);
        tls_pe.optional.size_of_image = 0x0200_0000;
        tls_pe.sections[6].virtual_size = 0x0100_0000;
        let _ = parse_static_tls(&tls_bytes, &tls_pe, None);
    }));
    assert!(
        res_tls.is_ok(),
        "panic in parse_static_tls overflow edge case"
    );

    // Targeted regression for Pe64Image::parse import C-string cap (no runaway alloc on non-NUL section)
    let mut no_nul_imp = build_rich_synthetic_pe64();
    // Fill .rdata DLL name / hint-name region with non-NUL 'A' bytes up to end of file
    for b in &mut no_nul_imp[0x650..] {
        if *b == 0 {
            *b = b'A';
        }
    }
    assert!(Pe64Image::parse(&no_nul_imp).is_err());
}

#[test]
fn cyclic_resource_and_export_trees_are_rejected_without_panic() {
    // 1. Cyclic .rsrc self-loop and 2-node cycle
    let mut rsrc_cycle = vec![0u8; 0x200];
    // Root at 0x00 points to 0x00 (self-cycle)
    write_u16(&mut rsrc_cycle, 14, 1);
    write_u32(&mut rsrc_cycle, 16, RT_MANIFEST);
    write_u32(&mut rsrc_cycle, 20, 0x8000_0000);
    assert!(list_resources(&rsrc_cycle, 0, 0x200).is_err());
    assert!(list_resource_types(&rsrc_cycle, 0, 0x200).is_err());

    // 2-node cycle: Root(0x00) -> L1(0x20) -> L2(0x40) -> L1(0x20)
    let mut rsrc_2cycle = vec![0u8; 0x200];
    write_u16(&mut rsrc_2cycle, 0x0E, 1);
    write_u32(&mut rsrc_2cycle, 0x10, RT_VERSION);
    write_u32(&mut rsrc_2cycle, 0x14, 0x8000_0020);
    write_u16(&mut rsrc_2cycle, 0x2E, 1);
    write_u32(&mut rsrc_2cycle, 0x30, 1);
    write_u32(&mut rsrc_2cycle, 0x34, 0x8000_0040);
    write_u16(&mut rsrc_2cycle, 0x4E, 1);
    write_u32(&mut rsrc_2cycle, 0x50, 0x0409);
    write_u32(&mut rsrc_2cycle, 0x54, 0x8000_0020);
    assert!(list_resources(&rsrc_2cycle, 0, 0x200).is_err());
    assert!(find_resource(
        &rsrc_2cycle,
        0,
        0x200,
        ResourceId::Id(RT_VERSION),
        ResourceId::Id(1),
        LANG_NEUTRAL
    )
    .is_err());

    // 2. Cyclic export forwarder chain (A -> B -> A and self-loop A -> A)
    let mod_a = ExportDirectory {
        characteristics: 0,
        time_date_stamp: 0,
        major_version: 0,
        minor_version: 0,
        dll_name: "mod_a.dll".to_owned(),
        ordinal_base: 1,
        number_of_functions: 1,
        number_of_names: 1,
        entries: vec![ExportEntry {
            ordinal: 1,
            name: Some("Ping".to_owned()),
            aliases: Vec::new(),
            target: ExportTarget::Forwarded {
                dll: "mod_b.dll".to_owned(),
                symbol: ForwardedSymbol::Name("Pong".to_owned()),
            },
        }],
    };
    let mod_b = ExportDirectory {
        characteristics: 0,
        time_date_stamp: 0,
        major_version: 0,
        minor_version: 0,
        dll_name: "mod_b.dll".to_owned(),
        ordinal_base: 1,
        number_of_functions: 1,
        number_of_names: 1,
        entries: vec![ExportEntry {
            ordinal: 1,
            name: Some("Pong".to_owned()),
            aliases: Vec::new(),
            target: ExportTarget::Forwarded {
                dll: "mod_a.dll".to_owned(),
                symbol: ForwardedSymbol::Name("Ping".to_owned()),
            },
        }],
    };
    let err = resolve_export_chain(&mod_a, &ForwardedSymbol::Name("Ping".to_owned()), |name| {
        if name.eq_ignore_ascii_case("mod_b.dll") {
            Some(&mod_b)
        } else if name.eq_ignore_ascii_case("mod_a.dll") {
            Some(&mod_a)
        } else {
            None
        }
    })
    .unwrap_err();
    assert!(err.to_string().contains("cycle"));

    // 3. ApiSetResolver extreme inputs
    let mut resolver = ApiSetResolver::new();
    resolver.insert_override("api-ms-win-core-test-l1-1-0", "custom.dll");
    for s in [
        "",
        "...",
        "api-",
        "ext-",
        "api-ms-win-core-l---0.dll",
        "KERNEL32.DLL",
        &"a".repeat(2048),
    ] {
        let _ = resolver.resolve(s);
    }
}

#[test]
fn deterministic_prng_fuzz_campaign_zero_panics_and_fast() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1337_C0DE_DEAD_BEEF);

    let rich = build_rich_synthetic_pe64();
    let rich_pe = Pe64Image::parse(&rich).expect("rich PE64 parses");
    let mapped_rich = rich_pe
        .map_image_buffer(&rich, None)
        .expect("map rich PE64");
    let legacy = build_legacy_delay_pe64();
    let minimal = build_minimal_empty_pe64();

    let corpus: [&[u8]; 4] = [&rich, &legacy, &minimal, &mapped_rich];
    let iterations = 2400usize;

    for iter in 0..iterations {
        let base = corpus[iter % corpus.len()];
        let mut mutated = base.to_vec();
        let mode = iter % 6;

        match mode {
            // Single and multi bit flips
            0 => {
                let flips = 1 + rng.next_usize(4);
                for _ in 0..flips {
                    if !mutated.is_empty() {
                        let idx = rng.next_usize(mutated.len());
                        let bit = 1u8 << (rng.next_u8() & 7);
                        mutated[idx] ^= bit;
                    }
                }
            }
            // Byte overwrites
            1 => {
                let edits = 1 + rng.next_usize(8);
                for _ in 0..edits {
                    if !mutated.is_empty() {
                        let idx = rng.next_usize(mutated.len());
                        mutated[idx] = rng.next_u8();
                    }
                }
            }
            // Random truncation or zero-padded extension
            2 => {
                if !mutated.is_empty() && (rng.next_u64() & 1) == 0 {
                    let new_len = rng.next_usize(mutated.len());
                    mutated.truncate(new_len);
                } else {
                    let extra = rng.next_usize(256);
                    mutated.resize(mutated.len() + extra, rng.next_u8());
                }
            }
            // Adversarial u32 / u16 boundary injection
            3 => {
                let magic_vals = [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFF0, 0xFFFF_FFFF];
                let count = 1 + rng.next_usize(4);
                for _ in 0..count {
                    if mutated.len() >= 4 {
                        let off = rng.next_usize(mutated.len() - 3);
                        let val = magic_vals[rng.next_usize(magic_vals.len())];
                        write_u32(&mut mutated, off, val);
                    }
                }
            }
            // Pure pseudo-random garbage buffer
            4 => {
                let len = rng.next_usize(512);
                mutated.resize(len, 0);
                for b in &mut mutated {
                    *b = rng.next_u8();
                }
            }
            // Targeted directory/section payload corruption while preserving outer PE headers
            _ => {
                let payload_start = 0x400usize.min(mutated.len());
                if mutated.len() > payload_start {
                    let edits = 2 + rng.next_usize(12);
                    for _ in 0..edits {
                        let off = payload_start + rng.next_usize(mutated.len() - payload_start);
                        mutated[off] = rng.next_u8();
                    }
                }
            }
        }

        // Also mutate a DataDirectory in fallback_pe periodically to exercise direct RVA/size bounds.
        let mut fallback_owned;
        let fallback_ref = if iter % 5 == 0 {
            fallback_owned = rich_pe.clone();
            let dir_idx = rng.next_usize(fallback_owned.optional.data_directories.len().max(1));
            if let Some(dd) = fallback_owned.optional.data_directories.get_mut(dir_idx) {
                *dd = DataDirectory {
                    virtual_address: rng.next_u32(),
                    size: rng.next_u32(),
                };
            }
            &fallback_owned
        } else {
            &rich_pe
        };

        exercise_all_parsers_no_panic(&mutated, Some(fallback_ref), (iter as u64) ^ rng.next_u64());
    }

    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(30),
        "PE64 fuzz campaign took too long: {elapsed:?}"
    );
}
