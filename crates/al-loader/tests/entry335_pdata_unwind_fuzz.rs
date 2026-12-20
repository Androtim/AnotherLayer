#![forbid(unsafe_code)]
//! Entry #335: PE64 `.pdata` / `RUNTIME_FUNCTION` / `UNWIND_INFO` / `UNW_FLAG_CHAININFO`
//! audit tests plus 2,200 deterministic fuzz cases across `.pdata`/`UNWIND_INFO` and
//! PE64 export/forwarder/import tables.

use al_loader::debug_exports::{
    parse_export_directory, parse_export_directory_from_mapped, parse_forwarder_string,
    resolve_export_chain, ForwardedSymbol,
};
use al_loader::{
    normalize_dll_name, parse_runtime_functions, parse_unwind_info, resolve_unwind_chain,
    resolve_unwind_info, Pe64Image, RuntimeFunction,
};
use std::time::Instant;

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

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let b = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&b[..n]);
        }
    }
}

fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_rf(buf: &mut [u8], off: usize, rf: RuntimeFunction) {
    write_u32(buf, off, rf.begin_rva);
    write_u32(buf, off + 4, rf.end_rva);
    write_u32(buf, off + 8, rf.unwind_info_rva);
}

#[test]
fn entry335_parse_unwind_info_rejects_malformed_records() {
    // Unsupported versions: 0, 3, 7
    for ver in [0u8, 3, 7] {
        let buf = [ver, 0, 0, 0];
        assert!(parse_unwind_info(&buf, 0).is_err(), "version {ver}");
    }

    // Reserved flag bits (0x08 and 0x10)
    for flags in [0x08u8, 0x10, 0x18] {
        let buf = [1 | (flags << 3), 0, 0, 0];
        assert!(parse_unwind_info(&buf, 0).is_err(), "flags 0x{flags:02x}");
    }

    // CHAININFO combined with EHANDLER or UHANDLER
    for flags in [0x05u8, 0x06, 0x07] {
        let buf = [
            1 | (flags << 3),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        assert!(
            parse_unwind_info(&buf, 0).is_err(),
            "combined flags 0x{flags:02x}"
        );
    }

    // Unknown unwind opcode (11..=15)
    for op in 11u8..=15 {
        let buf = [1, 4, 1, 0, 2, op];
        assert!(parse_unwind_info(&buf, 0).is_err(), "unwind_op {op}");
    }

    // UWOP_ALLOC_LARGE (1) with op_info > 1
    let bad_alloc_large = [1, 4, 3, 0, 4, (2 << 4) | 1, 0, 0, 0, 0];
    assert!(parse_unwind_info(&bad_alloc_large, 0).is_err());

    // UWOP_PUSH_MACHFRAME (10) with op_info > 1
    let bad_machframe = [1, 4, 1, 0, 4, (2 << 4) | 10];
    assert!(parse_unwind_info(&bad_machframe, 0).is_err());

    // UWOP_SET_FPREG (3) with frame_register == 0
    let bad_fpreg = [1, 4, 1, 0, 4, 3];
    assert!(parse_unwind_info(&bad_fpreg, 0).is_err());

    // Null ExceptionHandler RVA
    let null_handler = [1 | (1 << 3), 0, 0, 0, 0, 0, 0, 0];
    assert!(parse_unwind_info(&null_handler, 0).is_err());

    // Truncated ExceptionHandler / CHAININFO payload
    let trunc_handler = [1 | (1 << 3), 0, 0, 0, 0x10, 0x20];
    assert!(parse_unwind_info(&trunc_handler, 0).is_err());
    let trunc_chain = [1 | (4 << 3), 0, 0, 0, 0, 0x10, 0, 0];
    assert!(parse_unwind_info(&trunc_chain, 0).is_err());

    // Direct self-referential CHAININFO at offset 0x20
    let mut self_chain = vec![0u8; 0x40];
    self_chain[0x20..0x24].copy_from_slice(&[1 | (4 << 3), 0, 0, 0]);
    write_rf(
        &mut self_chain,
        0x24,
        RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1040,
            unwind_info_rva: 0x20,
        },
    );
    assert!(parse_unwind_info(&self_chain, 0x20).is_err());
}

#[test]
fn entry335_resolve_unwind_chain_valid_cyclic_and_handler_bounds() {
    let mut img = vec![0u8; 0x200];

    // Valid 2-node chain:
    //   0x20: v1, CHAININFO, 0 codes -> chains to [0x1000..0x1040, unwind=0x40]
    //   0x40: v1, EHANDLER, 0 codes -> handler_rva = 0x120 (in bounds)
    img[0x20..0x24].copy_from_slice(&[1 | (4 << 3), 4, 0, 0]);
    write_rf(
        &mut img,
        0x24,
        RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1040,
            unwind_info_rva: 0x40,
        },
    );
    img[0x40..0x44].copy_from_slice(&[1 | (1 << 3), 8, 0, 0]);
    write_u32(&mut img, 0x44, 0x120);

    let rf0 = RuntimeFunction {
        begin_rva: 0x1040,
        end_rva: 0x1080,
        unwind_info_rva: 0x20,
    };
    let chain = resolve_unwind_chain(&img, rf0).expect("valid 2-node chain");
    assert_eq!(chain.len(), 2);
    assert_eq!(chain[1].exception_handler_rva, Some(0x120));

    // Indirect bit-0 alias to valid chain head
    write_rf(&mut img, 0x08, rf0);
    let indirect_rf = RuntimeFunction {
        begin_rva: 0x1080,
        end_rva: 0x10A0,
        unwind_info_rva: 0x08 | 1,
    };
    let indirect_chain = resolve_unwind_chain(&img, indirect_rf).expect("valid indirect chain");
    assert_eq!(indirect_chain, chain);

    // 2-node CHAININFO cycle via different (begin, end) ranges: 0x60 -> 0x80 -> 0x60
    img[0x60..0x64].copy_from_slice(&[1 | (4 << 3), 0, 0, 0]);
    write_rf(
        &mut img,
        0x64,
        RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1010,
            unwind_info_rva: 0x80,
        },
    );
    img[0x80..0x84].copy_from_slice(&[1 | (4 << 3), 0, 0, 0]);
    write_rf(
        &mut img,
        0x84,
        RuntimeFunction {
            begin_rva: 0x1010,
            end_rva: 0x1020,
            unwind_info_rva: 0x60,
        },
    );
    assert!(resolve_unwind_chain(
        &img,
        RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1010,
            unwind_info_rva: 0x60,
        }
    )
    .is_err());

    // Indirect bit-0 cycle: 0xA0 -> 0xB0 | 1 -> 0xA0 | 1
    write_rf(
        &mut img,
        0xA0,
        RuntimeFunction {
            begin_rva: 0x2000,
            end_rva: 0x2010,
            unwind_info_rva: 0xB0 | 1,
        },
    );
    write_rf(
        &mut img,
        0xB0,
        RuntimeFunction {
            begin_rva: 0x2010,
            end_rva: 0x2020,
            unwind_info_rva: 0xA0 | 1,
        },
    );
    assert!(resolve_unwind_info(
        &img,
        RuntimeFunction {
            begin_rva: 0x2000,
            end_rva: 0x2010,
            unwind_info_rva: 0xA0 | 1,
        }
    )
    .is_err());
    assert!(resolve_unwind_chain(
        &img,
        RuntimeFunction {
            begin_rva: 0x2000,
            end_rva: 0x2010,
            unwind_info_rva: 0xA0 | 1,
        }
    )
    .is_err());

    // Handler RVA out of mapped image bounds (0x500 >= 0x200)
    img[0xD0..0xD4].copy_from_slice(&[1 | (2 << 3), 0, 0, 0]);
    write_u32(&mut img, 0xD4, 0x500);
    assert!(resolve_unwind_chain(
        &img,
        RuntimeFunction {
            begin_rva: 0x3000,
            end_rva: 0x3020,
            unwind_info_rva: 0xD0,
        }
    )
    .is_err());
}

#[test]
fn entry335_normalize_dll_name_trailing_dot_and_case() {
    assert_eq!(normalize_dll_name("MyLib."), "mylib");
    assert_eq!(normalize_dll_name("  KERNEL32  "), "kernel32.dll");
    assert_eq!(normalize_dll_name("KERNEL32.DLL"), "kernel32.dll");
    assert_eq!(normalize_dll_name("foo.exe."), "foo.exe");
    assert_eq!(normalize_dll_name(""), "");
}

#[test]
fn entry335_deterministic_2200_pdata_unwind_export_import_fuzz() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0xE335_A10D_EE11_0001);

    // 1. 1,200 deterministic fuzz cases across .pdata / UNWIND_INFO / resolve_unwind_chain.
    for case in 0..1_200usize {
        let len = 4 + rng.next_usize(320);
        let mut buf = vec![0u8; len];
        rng.fill_bytes(&mut buf);

        if case % 3 == 0 && len >= 24 {
            // Bias toward valid-ish UNWIND_INFO headers with random flags/codes/chains.
            let version = [1u8, 2, 0, 3][rng.next_usize(4)];
            let flags = [0u8, 1, 2, 3, 4, 5, 6, 8][rng.next_usize(8)];
            let count_codes = rng.next_u8() % 12;
            let frame_reg = rng.next_u8() & 0x0F;
            let frame_off = rng.next_u8() & 0x0F;
            buf[0] = (version & 0x07) | ((flags & 0x1F) << 3);
            buf[1] = rng.next_u8();
            buf[2] = count_codes;
            buf[3] = frame_reg | (frame_off << 4);
        }

        let off = rng.next_usize(len.max(1));
        let _ = parse_unwind_info(&buf, off);
        let rf = RuntimeFunction {
            begin_rva: rng.next_u32() % 0x2000,
            end_rva: rng.next_u32() % 0x2000,
            unwind_info_rva: if case % 2 == 0 {
                ((rng.next_usize(len) & !1) as u32) | 1
            } else {
                rng.next_usize(len) as u32
            },
        };
        let _ = resolve_unwind_info(&buf, rf);
        let _ = resolve_unwind_chain(&buf, rf);
    }

    // 2. 1,000 deterministic fuzz cases across PE64 export / forwarder / import parsing.
    let fwd_tokens = [
        "NTDLL",
        "kernel32",
        "my.mod.dll",
        ".",
        "#",
        "0",
        "42",
        "65535",
        "65536",
        "-7",
        "FuncA",
        "FuncB",
        " ",
        "\0",
        "api-ms-win-core-synch-l1-2-0",
        "MyLib.",
    ];
    for case in 0..1_000usize {
        if case % 2 == 0 {
            let mut raw = vec![0u8; 64 + rng.next_usize(512)];
            rng.fill_bytes(&mut raw);
            let exp_rva = rng.next_u32() % (raw.len() as u32 + 64);
            let exp_sz = rng.next_u32() % 256;
            let _ = parse_export_directory_from_mapped(&raw, exp_rva, exp_sz);
            if let Ok(pe) = Pe64Image::parse(&raw) {
                let _ = parse_export_directory(&raw, &pe);
                let _ = parse_runtime_functions(&raw, &pe);
            }
        } else {
            let mut s = String::new();
            let parts = 1 + rng.next_usize(6);
            for _ in 0..parts {
                s.push_str(fwd_tokens[rng.next_usize(fwd_tokens.len())]);
            }
            let _ = parse_forwarder_string(&s);
            let _ = normalize_dll_name(&s);
            if let Ok((_dll, sym)) = parse_forwarder_string("alpha.dll.Target") {
                let dir = al_loader::debug_exports::ExportDirectory {
                    characteristics: 0,
                    time_date_stamp: 0,
                    major_version: 0,
                    minor_version: 0,
                    dll_name: "alpha.dll".to_owned(),
                    ordinal_base: 1,
                    number_of_functions: 1,
                    number_of_names: 1,
                    entries: vec![al_loader::debug_exports::ExportEntry {
                        ordinal: 1,
                        name: Some("Target".to_owned()),
                        aliases: Vec::new(),
                        target: if case % 4 == 1 {
                            al_loader::debug_exports::ExportTarget::Forwarded {
                                dll: "alpha.dll".to_owned(),
                                symbol: ForwardedSymbol::Name("Target".to_owned()),
                            }
                        } else {
                            al_loader::debug_exports::ExportTarget::LocalRva(0x1000)
                        },
                    }],
                };
                let _ = resolve_export_chain(&dir, &sym, |_| None);
            }
        }
    }

    assert!(
        start.elapsed().as_secs_f64() < 30.0,
        "entry335 al-loader fuzz took too long: {:?}",
        start.elapsed()
    );
}
