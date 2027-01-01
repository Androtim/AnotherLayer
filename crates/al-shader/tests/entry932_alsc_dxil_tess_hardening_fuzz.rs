//! Entry #932: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-shader` `alsc_v2` cache LZ/CRC decoder, DXIL LLVM 3.7 bitcode abbrev/block
//! bounds, and SM5 tessellation HS/DS bounds.

use al_core::sha256;
use al_shader::cache::{
    compress_lz_bytes, crc32_ieee, decompress_lz_bytes, LocalShaderCache, ALSC_CODEC_LZ,
    ALSC_CODEC_RAW, MAX_ALZ1_DECOMPRESSED_BYTES, SHADER_CACHE_MAGIC, SHADER_CACHE_VERSION,
};
use al_shader::dxbc::{build_dxbc_container, parse_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{
    compile_dxil_to_spirv, extract_dxil_spirv_bindings_and_wg, inspect_dxil_library_entries,
    wrap_bitcode_as_dxil_chunk, BitcodeWriter,
};
use al_shader::passes::WaveTarget;
use al_shader::tessellation::{
    build_passthrough_ds_spirv, build_passthrough_hs_spirv, build_sm5_domain_shex,
    build_sm5_hull_shex, clamp_max_tessfactor, lower_ds_metadata_to_spirv_modes,
    lower_hs_metadata_to_spirv_modes, parse_shex_domain_metadata, parse_shex_hull_metadata,
    validate_control_point_count, validate_tessellation_spirv, DomainShaderMetadata,
    HullShaderMetadata, Sm5DomainSpec, Sm5HullSpec, TessellationPassthroughConfig,
    TessellatorDomain, TessellatorOutputPrimitive, TessellatorPartitioning,
    MAX_PASSTHROUGH_VERTEX_ATTR_LOCATIONS, MAX_TESS_FACTOR, MIN_TESS_FACTOR,
};

#[derive(Clone, Copy)]
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(1024 * 1024)
        .spawn(f)
        .expect("spawn 1 MiB stack thread");
    handle.join().expect("1 MiB stack thread panicked");
}

fn build_forged_alsc_v2(
    key: &[u8; 32],
    word_count: u32,
    codec: u32,
    uncompressed_crc32: u32,
    stored_payload: &[u8],
) -> Vec<u8> {
    let payload_crc32 = crc32_ieee(stored_payload);
    let mut out = Vec::with_capacity(72 + stored_payload.len() + 32);
    out.extend_from_slice(&SHADER_CACHE_MAGIC);
    out.extend_from_slice(&SHADER_CACHE_VERSION.to_le_bytes());
    out.extend_from_slice(key);
    out.extend_from_slice(&1u32.to_le_bytes()); // rdna2_insn_count
    out.extend_from_slice(&10u64.to_le_bytes()); // compile_us
    out.extend_from_slice(&word_count.to_le_bytes());
    out.extend_from_slice(&(stored_payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&codec.to_le_bytes());
    out.extend_from_slice(&uncompressed_crc32.to_le_bytes());
    out.extend_from_slice(&payload_crc32.to_le_bytes());
    out.extend_from_slice(stored_payload);
    let digest = sha256(&out);
    out.extend_from_slice(&digest);
    out
}

#[test]
fn alsc_v2_lz_crc_decompression_bombs_and_1000_case_fuzzer_1mib_stack() {
    run_on_1mib_stack("entry932-alsc-v2-fuzz-1000", || {
        let key = [0x42u8; 32];

        // 1. Direct ALZ1 decompression bombs and malformed streams.
        assert!(decompress_lz_bytes(&[], MAX_ALZ1_DECOMPRESSED_BYTES + 1).is_err());
        assert!(decompress_lz_bytes(&[], usize::MAX).is_err());
        assert!(decompress_lz_bytes(
            &[0x00, 0xAA, 0xFF, 0x01, 0x00],
            MAX_ALZ1_DECOMPRESSED_BYTES + 4
        )
        .is_err());
        assert!(decompress_lz_bytes(&[0x80, 0x00, 0x00], 16).is_err()); // zero offset
        assert!(decompress_lz_bytes(&[0x00, 0x11, 0x80, 0x02, 0x00], 16).is_err()); // OOB back-ref
        assert!(decompress_lz_bytes(&[0x7F, 0x01, 0x02], 128).is_err()); // truncated literal
        assert!(decompress_lz_bytes(&[0x00, 0x11, 0x80, 0x01], 16).is_err()); // truncated match offset
        assert!(decompress_lz_bytes(&[0x00, 0x11], 0).is_err()); // exceeds expected_len=0
        assert!(decompress_lz_bytes(&[0x00, 0x11], 8).is_err()); // short output

        // Roundtrip sanity on small literal + repetitive data.
        let sample = vec![0x5Au8; 256];
        let comp = compress_lz_bytes(&sample);
        assert_eq!(decompress_lz_bytes(&comp, sample.len()).unwrap(), sample);

        // 2. Forged ALSC v2 headers with valid SHA-256 + payload CRC32 but hostile fields.
        //    word_count overflow (u32::MAX), oversized (> 64 MiB), too small (< 5 words), bad codec,
        //    LZ decompression bomb claiming huge word_count with tiny payload.
        for &(wc, codec, payload) in &[
            (u32::MAX, ALSC_CODEC_LZ, &[0x00u8, 0x00][..]),
            (
                ((MAX_ALZ1_DECOMPRESSED_BYTES / 4) + 1) as u32,
                ALSC_CODEC_LZ,
                &[0x00, 0x00][..],
            ),
            (4, ALSC_CODEC_RAW, &[0u8; 16][..]),
            (8, 99, &[0u8; 32][..]),
            (1024, ALSC_CODEC_LZ, &[0x00, 0x00, 0xFF, 0x01, 0x00][..]),
            (16, ALSC_CODEC_RAW, &[0u8; 8][..]),
        ] {
            let forged = build_forged_alsc_v2(&key, wc, codec, 0, payload);
            assert!(LocalShaderCache::decode_verified_alsc_bytes(&forged, &key).is_err());
        }

        // 3. 1,000-case deterministic fuzzer over ALZ1 and ALSC v2 decoding.
        let mut rng = XorShift64(0xE932_A15C_7777_1234);
        let mut buf = Vec::with_capacity(256);
        for case in 0..1000usize {
            let len = rng.next_usize(192);
            buf.clear();
            for _ in 0..len {
                buf.push(rng.next_u32() as u8);
            }
            let expected_len = match case % 5 {
                0 => 0,
                1 => rng.next_usize(256),
                2 => MAX_ALZ1_DECOMPRESSED_BYTES + 1,
                3 => usize::MAX,
                _ => rng.next_usize(4096),
            };
            let _ = decompress_lz_bytes(&buf, expected_len);

            if case % 2 == 0 {
                let _ = LocalShaderCache::decode_verified_alsc_bytes(&buf, &key);
            } else {
                let wc = match case % 4 {
                    0 => u32::MAX,
                    1 => 5 + (rng.next_u32() % 64),
                    2 => ((MAX_ALZ1_DECOMPRESSED_BYTES / 4) as u32).saturating_add(1),
                    _ => rng.next_u32() % 10,
                };
                let codec = rng.next_u32() % 4;
                let forged = build_forged_alsc_v2(&key, wc, codec, rng.next_u32(), &buf);
                let _ = LocalShaderCache::decode_verified_alsc_bytes(&forged, &key);
            }
        }
    });
}

#[test]
fn dxil_bitcode_abbrev_block_recursion_overflow_and_1000_case_fuzzer_1mib_stack() {
    run_on_1mib_stack("entry932-dxil-fuzz-1000", || {
        // 1. Basic invalid/truncated/unaligned bitcode rejected cleanly.
        for bad in [
            &[][..],
            &[0x42, 0x43, 0xC0],
            &[0x00, 0x00, 0x00, 0x00],
            b"BC\xc0\xde\xFF\xFF\xFF\xFF",
        ] {
            let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, bad);
            let dxbc = build_dxbc_container(&[(b"DXIL", &chunk)]);
            assert!(
                compile_dxil_to_spirv(&dxbc, "bad", WaveTarget::Wave32, None, (0, 0, 0), None)
                    .is_err()
            );
        }

        // 2. Deep block nesting (> MAX_BLOCK_DEPTH = 16) rejected cleanly on 1 MiB stack.
        {
            let mut w = BitcodeWriter::new();
            let mut patches = Vec::new();
            let mut parent_abw = 2u32;
            for depth in 0..24u32 {
                patches.push((4u32, w.enter_subblock(parent_abw, 8 + (depth % 4), 4)));
                parent_abw = 4;
            }
            for (abw, p) in patches.into_iter().rev() {
                w.end_subblock(abw, p);
            }
            let bc = w.finish();
            let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc);
            let dxbc = build_dxbc_container(&[(b"DXIL", &chunk)]);
            assert!(compile_dxil_to_spirv(
                &dxbc,
                "deep_blocks",
                WaveTarget::Wave32,
                None,
                (0, 0, 0),
                None
            )
            .is_err());
        }

        // 3. Hostile TYPE_CODE_VECTOR with len = u32::MAX (regression for typed_buffer_stride_bytes mul overflow)
        //    + DxilHsState with NaN max_tess_factor must never panic.
        {
            let mut w = BitcodeWriter::new();
            let m = w.enter_subblock(2, 8, 4); // MODULE_BLOCK
            let tb = w.enter_subblock(4, 17, 4); // TYPE_BLOCK_ID_NEW
            w.write_unabbrev(4, 1, &[5]); // NUMENTRY
            w.write_unabbrev(4, 2, &[]); // 0: void
            w.write_unabbrev(4, 3, &[]); // 1: float
            w.write_unabbrev(4, 12, &[u64::from(u32::MAX), 1]); // 2: <u32::MAX x float>
            w.write_unabbrev(4, 8, &[2, 0]); // 3: ptr to <u32::MAX x float>
            w.write_unabbrev(4, 21, &[0, 0]); // 4: void()
            w.end_subblock(4, tb);
            w.write_unabbrev(4, 7, &[3, 0, 0]); // GLOBALVAR type=3
            w.write_unabbrev(4, 8, &[4, 0, 0]); // FUNCTION defined
            let fb = w.enter_subblock(4, 12, 4); // FUNCTION_BLOCK
            w.write_unabbrev(4, 1, &[1]); // DECLAREBLOCKS
            w.write_unabbrev(4, 10, &[]); // RET void
            w.end_subblock(4, fb);
            w.end_subblock(4, m);
            let bc = w.finish();
            let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc);
            let dxbc = build_dxbc_container(&[(b"DXIL", &chunk)]);
            let _ =
                compile_dxil_to_spirv(&dxbc, "huge_vec", WaveTarget::Wave32, None, (0, 0, 0), None);
            if let Ok(container) = parse_dxbc_container(&dxbc) {
                let _ = extract_dxil_spirv_bindings_and_wg(&container);
            }
            let _ = inspect_dxil_library_entries(&dxbc);
        }

        // 4. Malformed DEFINE_ABBREV / invalid abbrev width / truncated subblock length.
        {
            let mut bad_abbrev_bc = Vec::from(b"BC\xc0\xde".as_slice());
            // ENTER_SUBBLOCK (01), block_id=8, abbrev_width=1 (invalid < 2), followed by zeros.
            bad_abbrev_bc.extend_from_slice(&[0x21, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
            let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 0, &bad_abbrev_bc);
            let dxbc = build_dxbc_container(&[(b"DXIL", &chunk)]);
            assert!(compile_dxil_to_spirv(
                &dxbc,
                "bad_abbrev_w",
                WaveTarget::Wave32,
                None,
                (0, 0, 0),
                None
            )
            .is_err());
        }

        // 5. 1,000-case deterministic fuzzer over raw & wrapped DXIL LLVM 3.7 bitcode streams.
        let mut rng = XorShift64(0xE932_D811_CAFE_BEEF);
        let mut bc = Vec::with_capacity(256);
        for case in 0..1000usize {
            bc.clear();
            bc.extend_from_slice(b"BC\xc0\xde");
            let dwords = 1 + rng.next_usize(32);
            for _ in 0..dwords {
                bc.extend_from_slice(&rng.next_u32().to_le_bytes());
            }
            let stage = match case % 6 {
                0 => DxbcProgramStage::Vertex,
                1 => DxbcProgramStage::Pixel,
                2 => DxbcProgramStage::Compute,
                3 => DxbcProgramStage::Hull,
                4 => DxbcProgramStage::Domain,
                _ => DxbcProgramStage::Geometry,
            };
            let chunk = wrap_bitcode_as_dxil_chunk(stage, 6, (case % 7) as u8, &bc);
            let dxbc = build_dxbc_container(&[(b"DXIL", &chunk)]);
            let _ = compile_dxil_to_spirv(&dxbc, "fuzz", WaveTarget::Wave32, None, (0, 0, 0), None);
            if case % 5 == 0 {
                if let Ok(container) = parse_dxbc_container(&dxbc) {
                    let _ = extract_dxil_spirv_bindings_and_wg(&container);
                }
                let _ = inspect_dxil_library_entries(&dxbc);
            }
        }
    });
}

#[test]
fn tessellation_hs_ds_bounds_oom_guard_and_1000_case_fuzzer_1mib_stack() {
    run_on_1mib_stack("entry932-tess-fuzz-1000", || {
        // 1. Control point, domain, partitioning, output primitive, and tess factor bounds.
        assert!(validate_control_point_count(0, "in").is_err());
        assert!(validate_control_point_count(33, "out").is_err());
        assert!(validate_control_point_count(u32::MAX, "out").is_err());
        assert_eq!(validate_control_point_count(1, "in").unwrap(), 1);
        assert_eq!(validate_control_point_count(32, "out").unwrap(), 32);

        assert!(TessellatorDomain::from_sm5_raw(0).is_err());
        assert!(TessellatorDomain::from_sm5_raw(4).is_err());
        assert!(TessellatorPartitioning::from_sm5_raw(0).is_err());
        assert!(TessellatorPartitioning::from_sm5_raw(5).is_err());
        assert!(TessellatorOutputPrimitive::from_sm5_raw(0).is_err());
        assert!(TessellatorOutputPrimitive::from_sm5_raw(5).is_err());

        assert_eq!(clamp_max_tessfactor(f32::NAN), MIN_TESS_FACTOR);
        assert_eq!(clamp_max_tessfactor(f32::NEG_INFINITY), MIN_TESS_FACTOR);
        assert_eq!(clamp_max_tessfactor(f32::INFINITY), MAX_TESS_FACTOR);
        assert_eq!(clamp_max_tessfactor(-10.0), MIN_TESS_FACTOR);
        assert_eq!(clamp_max_tessfactor(1024.0), MAX_TESS_FACTOR);

        // 2. Hostile TessellationPassthroughConfig: huge passthrough_vertex_attr_locations
        //    must be rejected cleanly instead of OOM-aborting in Vec::with_capacity.
        let oom_cfg = TessellationPassthroughConfig {
            domain: TessellatorDomain::Tri,
            partitioning: TessellatorPartitioning::Integer,
            output_primitive: TessellatorOutputPrimitive::TriangleCw,
            input_control_point_count: 3,
            output_control_point_count: 3,
            max_tessfactor: 64.0,
            default_outer_tess_level: [2.0; 4],
            default_inner_tess_level: [2.0; 2],
            passthrough_vertex_attr_locations: u32::MAX,
            emit_patch_constant_user_output: true,
        };
        assert!(oom_cfg.validate().is_err());
        assert!(build_passthrough_hs_spirv(&oom_cfg).is_err());
        assert!(build_passthrough_ds_spirv(&oom_cfg).is_err());

        // Limit + 1 rejected; exact limit accepted.
        let mut edge_cfg = oom_cfg.clone();
        edge_cfg.passthrough_vertex_attr_locations = MAX_PASSTHROUGH_VERTEX_ATTR_LOCATIONS + 1;
        assert!(edge_cfg.validate().is_err());
        edge_cfg.passthrough_vertex_attr_locations = MAX_PASSTHROUGH_VERTEX_ATTR_LOCATIONS;
        assert!(edge_cfg.validate().is_ok());

        // Incompatible domain/primitive combinations rejected.
        let mut bad_prim = edge_cfg.clone();
        bad_prim.domain = TessellatorDomain::Isoline;
        bad_prim.output_primitive = TessellatorOutputPrimitive::TriangleCw;
        assert!(bad_prim.validate().is_err());

        let mut bad_tf = edge_cfg.clone();
        bad_tf.max_tessfactor = f32::NAN;
        assert!(bad_tf.validate().is_err());

        // Valid HS/DS roundtrip sanity.
        let valid_hs = build_sm5_hull_shex(&Sm5HullSpec {
            input_control_point_count: 3,
            output_control_point_count: 3,
            domain: TessellatorDomain::Tri,
            partitioning: TessellatorPartitioning::FractionalOdd,
            output_primitive: TessellatorOutputPrimitive::TriangleCw,
            max_tessfactor: Some(f32::NAN),
            include_control_point_phase: true,
            fork_phase_instance_counts: vec![Some(3)],
            join_phase_instance_counts: vec![],
        });
        let hs_meta = parse_shex_hull_metadata(&valid_hs).expect("valid HS parses");
        assert_eq!(hs_meta.max_tessfactor, MIN_TESS_FACTOR);
        assert!(lower_hs_metadata_to_spirv_modes(&hs_meta).is_ok());

        let valid_ds = build_sm5_domain_shex(&Sm5DomainSpec {
            domain: TessellatorDomain::Tri,
            input_control_point_count: Some(3),
            emit_tess_factor_siv_input: true,
        });
        let ds_meta = parse_shex_domain_metadata(&valid_ds).expect("valid DS parses");
        assert!(lower_ds_metadata_to_spirv_modes(&ds_meta, Some(&hs_meta)).is_ok());

        // Mismatched HS/DS pair rejected.
        let quad_ds = DomainShaderMetadata {
            domain: TessellatorDomain::Quad,
            input_control_point_count: Some(4),
            partitioning_override: None,
            output_primitive_override: None,
            input_tess_factor_semantics: Vec::new(),
            reads_domain_point: true,
            reads_primitive_id: false,
            reads_patch_constants: false,
        };
        assert!(lower_ds_metadata_to_spirv_modes(&quad_ds, Some(&hs_meta)).is_err());

        // Hostile HullShaderMetadata with out-of-range fields rejected.
        let mut bad_hs: HullShaderMetadata = hs_meta.clone();
        bad_hs.output_control_point_count = 0;
        assert!(lower_hs_metadata_to_spirv_modes(&bad_hs).is_err());

        // 3. 1,000-case deterministic fuzzer over HS/DS SHEX bytes, passthrough configs, and SPIR-V validator.
        let mut rng = XorShift64(0xE932_7E55_900D_F00D);
        let mut raw_shex = Vec::with_capacity(256);
        let mut raw_spv = Vec::with_capacity(64);
        let domains = [
            TessellatorDomain::Isoline,
            TessellatorDomain::Tri,
            TessellatorDomain::Quad,
        ];
        let parts = [
            TessellatorPartitioning::Integer,
            TessellatorPartitioning::Pow2,
            TessellatorPartitioning::FractionalOdd,
            TessellatorPartitioning::FractionalEven,
        ];
        let prims = [
            TessellatorOutputPrimitive::Point,
            TessellatorOutputPrimitive::Line,
            TessellatorOutputPrimitive::TriangleCw,
            TessellatorOutputPrimitive::TriangleCcw,
        ];

        for case in 0..1000usize {
            // Fuzz raw HS/DS SHEX parser with mutated headers & opcodes.
            raw_shex.clear();
            let stage_ver: u32 = if case % 2 == 0 {
                0x0003_0050 // hs_5_0
            } else {
                0x0004_0050 // ds_5_0
            };
            let body_words = 1 + rng.next_usize(24);
            raw_shex.extend_from_slice(&stage_ver.to_le_bytes());
            raw_shex.extend_from_slice(&((2 + body_words) as u32).to_le_bytes());
            for _ in 0..body_words {
                let w = if rng.next_u32() % 3 == 0 {
                    // Synthesize tessellation-range opcodes (0x71..=0x74, 0x93..=0x9A) with random bitfields.
                    let ops = [
                        0x71u32, 0x72, 0x73, 0x74, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A,
                        0x3E,
                    ];
                    let op = ops[rng.next_usize(ops.len())];
                    let len = 1 + (rng.next_u32() % 3);
                    (len << 24) | ((rng.next_u32() & 0x3FF) << 11) | op
                } else {
                    rng.next_u32()
                };
                raw_shex.extend_from_slice(&w.to_le_bytes());
            }
            if case % 2 == 0 {
                let _ = parse_shex_hull_metadata(&raw_shex);
            } else {
                let _ = parse_shex_domain_metadata(&raw_shex);
            }

            // Fuzz TessellationPassthroughConfig validation & SPIR-V generation.
            if case % 10 == 0 {
                let cfg = TessellationPassthroughConfig {
                    domain: domains[rng.next_usize(domains.len())],
                    partitioning: parts[rng.next_usize(parts.len())],
                    output_primitive: prims[rng.next_usize(prims.len())],
                    input_control_point_count: rng.next_u32() % 40,
                    output_control_point_count: rng.next_u32() % 40,
                    max_tessfactor: match case % 30 {
                        0 => f32::NAN,
                        10 => f32::INFINITY,
                        _ => (rng.next_u32() % 80) as f32,
                    },
                    default_outer_tess_level: [f32::NAN, -1.0, 2.0, 999.0],
                    default_inner_tess_level: [f32::NEG_INFINITY, 4.0],
                    passthrough_vertex_attr_locations: if case % 40 == 0 {
                        u32::MAX
                    } else {
                        rng.next_u32() % 4
                    },
                    emit_patch_constant_user_output: (case % 20) == 0,
                };
                let _ = build_passthrough_hs_spirv(&cfg);
                let _ = build_passthrough_ds_spirv(&cfg);
            }

            // Fuzz validate_tessellation_spirv with random/mutated SPIR-V words.
            raw_spv.clear();
            raw_spv.push(0x0723_0203);
            raw_spv.push(0x0001_0500);
            raw_spv.push(0);
            raw_spv.push(64);
            raw_spv.push(0);
            let extra = rng.next_usize(24);
            for _ in 0..extra {
                raw_spv.push(rng.next_u32());
            }
            let _ = validate_tessellation_spirv(&raw_spv);
        }
    });
}
