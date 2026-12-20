//! Deterministic CPU-only mutation, boundary, and corruption stress suite for `al-shader`.
//!
//! Exercises every public parser, decoder, validator, lowerer, and `ALSC` shader cache entrypoint
//! with a deterministic `splitmix64` PRNG, malformed headers/offsets (`0xFFFF_FFFF`), truncations,
//! and corrupted `ALZ1` / `DXBC` / `DXIL` / `SM5` / `RDNA2` / `SPIR-V` payloads.

use al_core::sha256;
use al_shader::tessellation::{
    build_sm5_domain_dxbc, build_sm5_domain_shex, build_sm5_hull_dxbc, build_sm5_hull_shex,
    parse_ds_dxbc_bytes, parse_dxbc_domain_metadata, parse_dxbc_hull_metadata, parse_hs_dxbc_bytes,
    parse_shex_domain_metadata, parse_shex_hull_metadata, validate_tessellation_spirv,
    Sm5DomainSpec, Sm5HullSpec, TessellatorDomain, TessellatorOutputPrimitive,
    TessellatorPartitioning,
};
use al_shader::{
    build_dxbc_container, build_m10_dxil_raytracing_lib_dxbc, build_m8_3d_pixel_dxbc,
    build_m8_3d_vertex_dxbc, build_m8_compute_mad_dxbc, build_m8_dxil_compute_dxbc,
    build_m8_dxil_pixel_dxbc, build_m8_dxil_vertex_dxbc, build_rdna2_compute_alu_program,
    build_rdna2_ubo_compute_program, compile_dxbc_to_spirv, compile_dxil_library_entry_to_spirv,
    compile_dxil_to_spirv, compile_hlsl_to_dxbc, compile_m4_compute_alu_shader,
    compile_rdna2_to_spirv, compress_lz_bytes, crc32_ieee, decompress_lz_bytes,
    extract_dxbc_spirv_bindings, extract_dxbc_workgroup_size, extract_dxil_spirv_bindings_and_wg,
    inspect_dxil_library_entries, lift_rdna2_to_ir, lower_dxbc_to_spirv,
    lower_dxil_container_to_spirv, m4_ubo_compute_bindings, parse_dxbc_container,
    parse_dxil_rdat_subobjects, parse_rdat_subobjects_payload, parse_sm5_program,
    shift_spirv_bindings, transform_spirv_bindings, validate_spirv, wrap_bitcode_as_dxil_chunk,
    BitcodeWriter, DxbcProgramStage, HlslCompileOptions, HlslDefine, LocalShaderCache,
    Rdna2Decoder, ShaderCacheBytesKeyInput, ShaderCacheKeyInput, ShaderStage, WaveTarget,
    ALSC_CODEC_LZ, ALSC_CODEC_RAW, DEFAULT_COMPILER_VERSION, DXBC_MAGIC, SHADER_CACHE_MAGIC,
    SHADER_CACHE_VERSION, SPIRV_MAGIC, SPIRV_VERSION_1_5,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// Deterministic 64-bit `splitmix64` PRNG for reproducible mutation stress testing.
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

    fn mutate_bytes(&mut self, seed_buf: &[u8]) -> Vec<u8> {
        if seed_buf.is_empty() {
            return Vec::new();
        }
        let mut out = seed_buf.to_vec();
        let op = self.next_usize(7);
        match op {
            0 => {
                // Flip 1..=8 random bits.
                let flips = 1 + self.next_usize(8);
                for _ in 0..flips {
                    let idx = self.next_usize(out.len());
                    let bit = 1u8 << self.next_usize(8);
                    out[idx] ^= bit;
                }
            }
            1 => {
                // Overwrite a contiguous span with random bytes.
                let start = self.next_usize(out.len());
                let len = 1 + self.next_usize(32.min(out.len() - start));
                for b in &mut out[start..start + len] {
                    *b = self.next_u64() as u8;
                }
            }
            2 => {
                // Inject boundary 32-bit integers (`0xFFFF_FFFF`, `0x8000_0000`, `0x7FFF_FFFF`, `0`).
                let poisons = [0xFFFF_FFFFu32, 0x8000_0000u32, 0x7FFF_FFFFu32, 0u32];
                let count = 1 + self.next_usize(4);
                for _ in 0..count {
                    if out.len() >= 4 {
                        let max_aligned = (out.len() - 4) / 4 + 1;
                        let off = self.next_usize(max_aligned) * 4;
                        let val = poisons[self.next_usize(poisons.len())];
                        out[off..off + 4].copy_from_slice(&val.to_le_bytes());
                    }
                }
            }
            3 => {
                // Truncate to an arbitrary boundary.
                let new_len = self.next_usize(out.len());
                out.truncate(new_len);
            }
            4 => {
                // Duplicate or splice a slice inside the buffer.
                if out.len() >= 8 {
                    let src = self.next_usize(out.len() - 4);
                    let dst = self.next_usize(out.len() - 4);
                    let span = 1 + self.next_usize((out.len() - src.max(dst)).min(24));
                    let chunk = out[src..src + span].to_vec();
                    out[dst..dst + span].copy_from_slice(&chunk);
                }
            }
            5 => {
                // Append trailing garbage or truncate slightly.
                let extra = 1 + self.next_usize(64);
                for _ in 0..extra {
                    out.push(self.next_u64() as u8);
                }
            }
            _ => {
                // Mixed aligned poison + bitflip.
                if out.len() >= 4 {
                    let off = self.next_usize(out.len() - 3);
                    out[off..off + 4].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
                }
                let idx = self.next_usize(out.len());
                out[idx] ^= 0xFF;
            }
        }
        out
    }

    fn random_bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.next_usize(max_len + 1);
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let v = self.next_u64().to_le_bytes();
            let take = (len - out.len()).min(8);
            out.extend_from_slice(&v[..take]);
        }
        out
    }
}

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(label: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "al_shader_fuzz_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn build_hlsl_dxbc_seeds() -> Vec<Vec<u8>> {
    let vs_hlsl = r#"
        cbuffer FrameCB : register(b0) { float4 u_scale; };
        struct VSIn { float3 pos : POSITION; float2 uv : TEXCOORD0; };
        struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
        VSOut VS_Main(VSIn v) {
            VSOut o;
            o.pos = float4(v.pos * u_scale.xyz, 1.0f);
            o.uv = v.uv;
            return o;
        }
    "#;
    let ps_hlsl = r#"
        Texture2D<float4> tex0 : register(t0);
        SamplerState samp0 : register(s0);
        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
            float4 c = tex0.Sample(samp0, uv);
            if (c.w < 0.1f) discard;
            return c;
        }
    "#;
    let cs_hlsl = r#"
        RWStructuredBuffer<uint> buf0 : register(u0);
        [numthreads(8, 1, 1)]
        void CS_Main(uint3 tid : SV_DispatchThreadID) {
            buf0[tid.x] = tid.x * 3u + 1u;
        }
    "#;

    vec![
        compile_hlsl_to_dxbc(
            vs_hlsl,
            &HlslCompileOptions {
                source_name: "seed_vs.hlsl",
                entry_point: "VS_Main",
                target: "vs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("seed VS compiles"),
        compile_hlsl_to_dxbc(
            ps_hlsl,
            &HlslCompileOptions {
                source_name: "seed_ps.hlsl",
                entry_point: "PS_Main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("seed PS compiles"),
        compile_hlsl_to_dxbc(
            cs_hlsl,
            &HlslCompileOptions {
                source_name: "seed_cs.hlsl",
                entry_point: "CS_Main",
                target: "cs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("seed CS compiles"),
    ]
}

fn default_hull_spec() -> Sm5HullSpec {
    Sm5HullSpec {
        input_control_point_count: 3,
        output_control_point_count: 3,
        domain: TessellatorDomain::Tri,
        partitioning: TessellatorPartitioning::FractionalOdd,
        output_primitive: TessellatorOutputPrimitive::TriangleCw,
        max_tessfactor: Some(16.0),
        include_control_point_phase: true,
        fork_phase_instance_counts: vec![Some(3)],
        join_phase_instance_counts: vec![],
    }
}

fn default_domain_spec() -> Sm5DomainSpec {
    Sm5DomainSpec {
        domain: TessellatorDomain::Tri,
        input_control_point_count: Some(3),
        emit_tess_factor_siv_input: true,
    }
}

fn build_synthetic_dxbc_with_chunk(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    build_dxbc_container(&[(fourcc, payload)])
}

fn build_raw_incompressible_spirv(rng: &mut SplitMix64) -> Vec<u32> {
    // Emit a minimal valid compute SPIR-V module with an incompressible `OpString`
    // payload (~12 KiB of non-repeating bytes so ALZ1 literal headers exceed header
    // savings and `LocalShaderCache` selects `ALSC_CODEC_RAW`).
    let mut words = Vec::new();
    let str_words = 3000u32;
    let id_main = 1u32;
    let id_void = 2u32;
    let id_fn = 3u32;
    let id_lbl = 4u32;
    let id_str = 5u32;
    let bound = 6u32;

    words.extend_from_slice(&[SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, bound, 0]);
    // OpCapability Shader
    words.extend_from_slice(&[(2 << 16) | 17, 1]);
    // OpMemoryModel Logical GLSL450
    words.extend_from_slice(&[(3 << 16) | 14, 0, 1]);
    // OpEntryPoint GLCompute %main "main"
    words.extend_from_slice(&[(5 << 16) | 15, 5, id_main, u32::from_le_bytes(*b"main"), 0]);
    // OpExecutionMode %main LocalSize 1 1 1
    words.extend_from_slice(&[(6 << 16) | 16, id_main, 17, 1, 1, 1]);
    // OpString %id_str <incompressible bytes>
    words.push(((2 + str_words) << 16) | 7);
    words.push(id_str);
    for wi in 0..str_words {
        if wi + 1 == str_words {
            words.push(0); // NUL-terminated
        } else {
            let mut b = [0u8; 4];
            for slot in &mut b {
                *slot = 1 + (rng.next_u32() % 255) as u8;
            }
            words.push(u32::from_le_bytes(b));
        }
    }
    // OpTypeVoid %void
    words.extend_from_slice(&[(2 << 16) | 19, id_void]);
    // OpTypeFunction %fn %void
    words.extend_from_slice(&[(3 << 16) | 33, id_fn, id_void]);
    // OpFunction %void %main 0 %fn
    words.extend_from_slice(&[(5 << 16) | 54, id_void, id_main, 0, id_fn]);
    // OpLabel %lbl
    words.extend_from_slice(&[(2 << 16) | 248, id_lbl]);
    // OpReturn
    words.extend_from_slice(&[(1 << 16) | 253]);
    // OpFunctionEnd
    words.extend_from_slice(&[(1 << 16) | 56]);

    validate_spirv(&words).expect("synthetic raw SPIR-V must validate");
    words
}

fn build_rdat_with_subobject_export_count(exp_count: u32) -> Vec<u8> {
    // RDAT header: version=0x10, part_count=3 (StringBuffer=1, IndexArrays=2, SubobjectTable=6).
    let mut rdat = Vec::new();
    let table_end = 8u32 + 3 * 4; // 20
    let p0_off = table_end;
    let p0_data = b"subobj\0";
    let p1_off = p0_off + 8 + p0_data.len() as u32;
    let p1_data: Vec<u32> = vec![exp_count, 0];
    let p2_off = p1_off + 8 + (p1_data.len() as u32) * 4;

    rdat.extend_from_slice(&0x10u32.to_le_bytes());
    rdat.extend_from_slice(&3u32.to_le_bytes());
    rdat.extend_from_slice(&p0_off.to_le_bytes());
    rdat.extend_from_slice(&p1_off.to_le_bytes());
    rdat.extend_from_slice(&p2_off.to_le_bytes());

    // Part 0: StringBuffer (type=1)
    rdat.extend_from_slice(&1u32.to_le_bytes());
    rdat.extend_from_slice(&(p0_data.len() as u32).to_le_bytes());
    rdat.extend_from_slice(p0_data);

    // Part 1: IndexArrays (type=2)
    rdat.extend_from_slice(&2u32.to_le_bytes());
    rdat.extend_from_slice(&((p1_data.len() * 4) as u32).to_le_bytes());
    for w in &p1_data {
        rdat.extend_from_slice(&w.to_le_bytes());
    }

    // Part 2: SubobjectTable (type=6), 1 record of stride 24, kind=7 (SubobjectToExportsAssociation)
    rdat.extend_from_slice(&6u32.to_le_bytes());
    rdat.extend_from_slice(&(8u32 + 24).to_le_bytes());
    rdat.extend_from_slice(&1u32.to_le_bytes()); // record_count
    rdat.extend_from_slice(&24u32.to_le_bytes()); // record_stride
    rdat.extend_from_slice(&7u32.to_le_bytes()); // kind_raw = 7
    rdat.extend_from_slice(&0u32.to_le_bytes()); // name_off
    rdat.extend_from_slice(&0u32.to_le_bytes()); // w0 = target_name off
    rdat.extend_from_slice(&0u32.to_le_bytes()); // w1 = index_arrays pos 0
    rdat.extend_from_slice(&0u32.to_le_bytes());
    rdat.extend_from_slice(&0u32.to_le_bytes());
    rdat
}

#[test]
fn dxbc_container_sm5_and_spirv_lowering_mutation_stress() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1340_0001_CAFE_BABE);

    let mut seeds = vec![
        build_m8_3d_vertex_dxbc(),
        build_m8_3d_pixel_dxbc(),
        build_m8_compute_mad_dxbc(),
        build_sm5_hull_dxbc(&default_hull_spec()),
        build_sm5_domain_dxbc(&default_domain_spec()),
    ];
    seeds.extend(build_hlsl_dxbc_seeds());

    // Explicit malformed DXBC header / offset / slot / temp-count traps (`0xFFFF_FFFF`).
    let mut malformed_cases = vec![
        Vec::new(),
        b"DXBC".to_vec(),
        vec![0xFF; 32],
        {
            // Chunk count = 0xFFFF_FFFF
            let mut b = seeds[0].clone();
            b[28..32].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            b
        },
        {
            // Total size = 0xFFFF_FFFF
            let mut b = seeds[0].clone();
            b[24..28].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            b
        },
        {
            // Chunk offset = 0xFFFF_FFFF
            let mut b = seeds[0].clone();
            b[32..36].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            b
        },
        {
            // Chunk payload size = 0xFFFF_FFFF inside container
            let mut b = vec![0u8; 48];
            b[0..4].copy_from_slice(&DXBC_MAGIC);
            b[20..24].copy_from_slice(&1u32.to_le_bytes());
            b[24..28].copy_from_slice(&48u32.to_le_bytes());
            b[28..32].copy_from_slice(&1u32.to_le_bytes());
            b[32..36].copy_from_slice(&36u32.to_le_bytes());
            b[36..40].copy_from_slice(b"SHEX");
            b[40..44].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            b
        },
        {
            // `dcl_temps 0xFFFF_FFFF` in a valid DXBC/SHEX container
            let shex: Vec<u8> = [0x0005_0050u32, 5, 0x0200_0068, 0xFFFF_FFFF, 0x0100_003E]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            build_synthetic_dxbc_with_chunk(b"SHEX", &shex)
        },
        {
            // `dcl_resource t[0xFFFF_FFFF]` (checks overflow in `spirv_binding_for_srv`)
            let shex: Vec<u8> = [
                0x0000_0050u32,
                7,
                0x0400_1858,
                0x0010_7000,
                0xFFFF_FFFF,
                0x5555,
                0x0100_003E,
            ]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
            build_synthetic_dxbc_with_chunk(b"SHEX", &shex)
        },
        {
            // Temp register index `0xFFFF_FFFF`
            let shex: Vec<u8> = [
                0x0005_0050u32,
                7,
                0x0400_0036,
                0x0010_0012,
                0xFFFF_FFFF,
                0x0000_4001,
                0,
                0x0100_003E,
            ]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
            // Fix declared_len = 8 words
            let mut words = [
                0x0005_0050u32,
                8,
                0x0400_0036,
                0x0010_0012,
                0xFFFF_FFFF,
                0x0000_4001,
                0,
                0x0100_003E,
            ];
            words[1] = words.len() as u32;
            let _ = shex;
            let payload: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            build_synthetic_dxbc_with_chunk(b"SHEX", &payload)
        },
    ];

    for case in malformed_cases.drain(..) {
        let _ = compile_dxbc_to_spirv(
            &case,
            "malformed_dxbc",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        );
        let _ = parse_hs_dxbc_bytes(&case);
        let _ = parse_ds_dxbc_bytes(&case);
    }

    for iter in 0..1400usize {
        let buf = if iter % 5 == 0 {
            rng.random_bytes(512)
        } else {
            let seed = &seeds[rng.next_usize(seeds.len())];
            rng.mutate_bytes(seed)
        };

        if let Ok(container) = parse_dxbc_container(&buf) {
            let _ = extract_dxbc_spirv_bindings(&container);
            let _ = extract_dxbc_workgroup_size(&container);
            let _ = parse_dxbc_hull_metadata(&container);
            let _ = parse_dxbc_domain_metadata(&container);
            if let Ok(compiled) =
                lower_dxbc_to_spirv(&container, "fuzz_dxbc", WaveTarget::Wave32, None)
            {
                validate_spirv(&compiled.spirv.words)
                    .expect("lowered DXBC SPIR-V output must validate");
            }
        }
        let _ = compile_dxbc_to_spirv(
            &buf,
            "fuzz_dxbc",
            WaveTarget::Wave64,
            None,
            (0x10DE, 1, 1),
            None,
        );
        let _ = parse_hs_dxbc_bytes(&buf);
        let _ = parse_ds_dxbc_bytes(&buf);
    }

    assert!(
        start.elapsed().as_secs_f32() < 30.0,
        "DXBC stress took {:?}",
        start.elapsed()
    );
}

#[test]
fn sm5_bytecode_stream_and_rdat_mutation_stress() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1340_0002_DEAD_BEEF);

    let hs_shex = build_sm5_hull_shex(&default_hull_spec());
    let ds_shex = build_sm5_domain_shex(&default_domain_spec());
    let dxbc_seeds = [
        build_m8_3d_vertex_dxbc(),
        build_m8_3d_pixel_dxbc(),
        build_m8_compute_mad_dxbc(),
    ];
    let mut shex_seeds = vec![hs_shex, ds_shex];
    for d in &dxbc_seeds {
        let c = parse_dxbc_container(d).expect("seed dxbc parses");
        for ch in c.chunks {
            if &ch.fourcc == b"SHEX" || &ch.fourcc == b"SHDR" {
                shex_seeds.push(ch.payload);
            }
        }
    }

    // Regression: RDAT SubobjectToExportsAssociation with `exp_count = 0xFFFF_FFFF` must fail fast.
    let poisoned_rdat = build_rdat_with_subobject_export_count(0xFFFF_FFFF);
    assert!(parse_rdat_subobjects_payload(&poisoned_rdat).is_err());
    let poisoned_rdat_dxbc = build_synthetic_dxbc_with_chunk(b"RDAT", &poisoned_rdat);
    assert!(parse_dxil_rdat_subobjects(&poisoned_rdat_dxbc).is_err());

    // Malformed SM5 CUSTOMDATA (`0x6B`) and extended opcodes.
    let customdata_poison: Vec<u8> = [0x0000_0050u32, 5, 0x0000_006B, 0xFFFF_FFFF, 0x0100_003E]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert!(parse_sm5_program(&customdata_poison).is_err());

    let ext_loop_poison: Vec<u8> = [0x0000_0050u32, 5, 0x8200_0036, 0x8000_0000, 0x8000_0000]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert!(parse_sm5_program(&ext_loop_poison).is_err());

    for iter in 0..1400usize {
        let shex = if iter % 4 == 0 {
            rng.random_bytes(256)
        } else {
            let seed = &shex_seeds[rng.next_usize(shex_seeds.len())];
            rng.mutate_bytes(seed)
        };
        let _ = parse_sm5_program(&shex);
        let _ = parse_shex_hull_metadata(&shex);
        let _ = parse_shex_domain_metadata(&shex);

        let rdat = if iter % 3 == 0 {
            rng.random_bytes(256)
        } else {
            rng.mutate_bytes(&poisoned_rdat)
        };
        let _ = parse_rdat_subobjects_payload(&rdat);
        let _ = parse_dxil_rdat_subobjects(&rdat);
    }

    assert!(
        start.elapsed().as_secs_f32() < 30.0,
        "SM5/RDAT stress took {:?}",
        start.elapsed()
    );
}

#[test]
fn dxil_bitcode_and_container_mutation_stress() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1340_0003_BADC_0FFE);

    let dxil_dxbc_seeds = vec![
        build_m8_dxil_vertex_dxbc(),
        build_m8_dxil_pixel_dxbc(),
        build_m8_dxil_compute_dxbc(),
        build_m10_dxil_raytracing_lib_dxbc(),
    ];

    let mut raw_bitcode_seeds = Vec::new();
    for s in &dxil_dxbc_seeds {
        let c = parse_dxbc_container(s).expect("seed DXIL DXBC parses");
        if let Some(chunk) = c.chunks.iter().find(|ch| &ch.fourcc == b"DXIL") {
            if let Some(info) = &c.dxil_info {
                let start_off = 8usize + info.bitcode_offset as usize;
                let end_off = start_off + info.bitcode_size as usize;
                if end_off <= chunk.payload.len() {
                    raw_bitcode_seeds.push(chunk.payload[start_off..end_off].to_vec());
                }
            }
        }
    }

    // Regression: Bitcode with `MODULE_CODE_VERSION = 0` (`use_relative = false`) and huge value ID
    // (`0xFFFF_FFFF`) in `FUNC_CODE_INST_BINOP` and `FUNC_CODE_INST_PHI` must return `Err`, not OOM.
    {
        let mut bw = BitcodeWriter::new();
        let mod_pos = bw.enter_subblock(2, 8, 3);
        bw.write_unabbrev(3, 1, &[0]); // MODULE_CODE_VERSION = 0 (absolute IDs)
        let ty_pos = bw.enter_subblock(3, 17, 3);
        bw.write_unabbrev(3, 2, &[]); // Void (ty 0)
        bw.write_unabbrev(3, 7, &[32]); // i32 (ty 1)
        bw.write_unabbrev(3, 21, &[0, 0]); // void() (ty 2)
        bw.end_subblock(3, ty_pos);
        bw.write_unabbrev(3, 8, &[2, 0, 0, 0]); // MODULE_CODE_FUNCTION (defined)
        let fn_pos = bw.enter_subblock(3, 12, 3);
        bw.write_unabbrev(3, 1, &[1]); // FUNC_CODE_DECLAREBLOCKS
        bw.write_unabbrev(3, 2, &[0xFFFF_FFFF, 1, 0xFFFF_FFFF, 0]); // BINOP with 0xFFFF_FFFF ID
        bw.write_unabbrev(3, 16, &[1, 0xFFFF_FFFF, 0]); // PHI with 0xFFFF_FFFF ID
        bw.write_unabbrev(3, 10, &[]); // RET
        bw.end_subblock(3, fn_pos);
        bw.end_subblock(2, mod_pos);
        let bc = bw.finish();
        assert!(compile_dxil_to_spirv(
            &bc,
            "abs_id_oom_guard",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None
        )
        .is_err());
    }

    // Regression: `DEFINE_ABBREV` with `Array(Literal(0))` amplification attempt must reject cleanly.
    {
        let mut bw = BitcodeWriter::new();
        let mod_pos = bw.enter_subblock(2, 8, 3);
        // DEFINE_ABBREV: 3 ops => Literal(1), Array(Literal(0))
        bw.write_bits(2, 3); // DEFINE_ABBREV
        bw.write_vbr(3, 5); // num_ops = 3
        bw.write_bits(1, 1); // op0 literal
        bw.write_vbr(1, 8);
        bw.write_bits(0, 1); // op1 non-literal
        bw.write_bits(3, 3); // Array
        bw.write_bits(1, 1); // elem literal
        bw.write_vbr(0, 8);
        // Emit abbrev_id = 4 with len = 262_144
        bw.write_bits(4, 3);
        bw.write_vbr(262_144, 6);
        bw.end_subblock(2, mod_pos);
        let bc = bw.finish();
        assert!(compile_dxil_to_spirv(
            &bc,
            "array_lit_amp",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None
        )
        .is_err());
    }

    for iter in 0..1100usize {
        let mutated_dxbc = if iter % 6 == 0 {
            rng.random_bytes(512)
        } else {
            let seed = &dxil_dxbc_seeds[rng.next_usize(dxil_dxbc_seeds.len())];
            rng.mutate_bytes(seed)
        };

        let _ = compile_dxil_to_spirv(
            &mutated_dxbc,
            "fuzz_dxil",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        );
        let _ = inspect_dxil_library_entries(&mutated_dxbc);
        let _ = compile_dxil_library_entry_to_spirv(
            &mutated_dxbc,
            "RayGen",
            &BTreeMap::new(),
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        );
        if let Ok(c) = parse_dxbc_container(&mutated_dxbc) {
            let _ = extract_dxil_spirv_bindings_and_wg(&c);
            if let Ok(lowered) =
                lower_dxil_container_to_spirv(&c, "fuzz_dxil", WaveTarget::Wave32, None)
            {
                validate_spirv(&lowered.spirv.words).expect("lowered DXIL SPIR-V must validate");
            }
        }

        if !raw_bitcode_seeds.is_empty() {
            let bc = if iter % 5 == 0 {
                let mut v = vec![0x42, 0x43, 0xC0, 0xDE];
                v.extend_from_slice(&rng.random_bytes(256));
                v
            } else {
                let seed = &raw_bitcode_seeds[rng.next_usize(raw_bitcode_seeds.len())];
                rng.mutate_bytes(seed)
            };
            let _ = compile_dxil_to_spirv(
                &bc,
                "fuzz_raw_bc",
                WaveTarget::Wave64,
                None,
                (0, 0, 0),
                None,
            );
            let _ = inspect_dxil_library_entries(&bc);
            if iter % 3 == 0 {
                let wrapped = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc);
                let dxbc = build_synthetic_dxbc_with_chunk(b"DXIL", &wrapped);
                let _ = compile_dxbc_to_spirv(
                    &dxbc,
                    "fuzz_wrapped",
                    WaveTarget::Wave32,
                    None,
                    (0, 0, 0),
                    None,
                );
            }
        }
    }

    assert!(
        start.elapsed().as_secs_f32() < 30.0,
        "DXIL stress took {:?}",
        start.elapsed()
    );
}

#[test]
fn alsc_shader_cache_boundary_smoke_and_corruption_stress() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1340_0004_A15C_7777);
    let tmp = TempTestDir::new("alsc");
    let cache = LocalShaderCache::new(&tmp.path).expect("create local shader cache");

    // 1. Empty / boundary `ALZ1` codec & CRC32 checks.
    assert_eq!(crc32_ieee(&[]), 0);
    let empty_lz = compress_lz_bytes(&[]);
    assert!(empty_lz.is_empty());
    assert_eq!(
        decompress_lz_bytes(&empty_lz, 0).expect("empty ALZ1"),
        Vec::<u8>::new()
    );
    assert!(decompress_lz_bytes(&empty_lz, 1).is_err());
    assert!(decompress_lz_bytes(&[0x00], 0).is_err());
    assert!(decompress_lz_bytes(&[0x00, 0x41], usize::MAX).is_err());
    assert!(decompress_lz_bytes(&[0x80, 0x00, 0x00], 100_000_000).is_err());

    // 2. Raw (`ALSC_CODEC_RAW`) roundtrip via incompressible SPIR-V.
    let raw_words = build_raw_incompressible_spirv(&mut rng);
    let raw_key = ShaderCacheBytesKeyInput {
        source_tag: "RAW-SMOKE",
        source_bytes: b"raw_smoke_seed",
        wave_target: WaveTarget::Wave32,
        compiler_version: DEFAULT_COMPILER_VERSION,
        device_vendor_id: 0x10DE,
        device_id: 0x2803,
        driver_version: 100,
    };
    let raw_cold = cache
        .load_or_compile_bytes("raw_smoke", &raw_key, None, || {
            let val = validate_spirv(&raw_words)?;
            Ok((10, raw_words.clone(), val))
        })
        .expect("raw cold compile");
    assert!(!raw_cold.cache_hit);
    assert_eq!(raw_cold.compression_codec, ALSC_CODEC_RAW);
    let raw_warm = cache
        .load_or_compile_bytes("raw_smoke", &raw_key, None, || {
            unreachable!("warm raw hit should not recompile")
        })
        .expect("raw warm reload");
    assert!(raw_warm.cache_hit);
    assert_eq!(raw_warm.compression_codec, ALSC_CODEC_RAW);
    assert_eq!(raw_warm.spirv_words, raw_words);

    // 3. `ALZ1` (`ALSC_CODEC_LZ`) roundtrip via RDNA2 shader compilation.
    let rdna_words = build_rdna2_ubo_compute_program();
    let rdna_bindings = m4_ubo_compute_bindings();
    let lz_key = ShaderCacheKeyInput {
        rdna2_words: &rdna_words,
        stage: ShaderStage::Compute,
        wave_target: WaveTarget::Wave32,
        workgroup_size: [64, 1, 1],
        bindings: &rdna_bindings,
        stage_inputs: &[],
        compiler_version: DEFAULT_COMPILER_VERSION,
        device_vendor_id: 0x10DE,
        device_id: 0x2803,
        driver_version: 200,
    };
    let lz_cold = cache
        .load_or_compile("lz_smoke", &lz_key, None)
        .expect("lz cold compile");
    assert!(!lz_cold.cache_hit);
    assert_eq!(lz_cold.compression_codec, ALSC_CODEC_LZ);
    let lz_warm = cache
        .load_or_compile("lz_smoke", &lz_key, None)
        .expect("lz warm hit");
    assert!(lz_warm.cache_hit);
    assert_eq!(lz_warm.spirv_words, lz_cold.spirv_words);

    let orig_alsc = fs::read(&lz_cold.entry_path).expect("read valid ALSC file");
    assert_eq!(&orig_alsc[0..4], &SHADER_CACHE_MAGIC);

    // 4. Boundary corruption cases: empty payload, truncated trailer/header, bad SHA-256,
    //    version mismatch (both raw and re-signed SHA-256), and `0xFFFF_FFFF` header fields.
    let resign_alsc = |mut buf: Vec<u8>| -> Vec<u8> {
        if buf.len() >= 32 {
            let body_end = buf.len() - 32;
            let digest = sha256(&buf[..body_end]);
            buf[body_end..].copy_from_slice(&digest);
        }
        buf
    };

    let mut corrupt_cases: Vec<Vec<u8>> = vec![
        Vec::new(),
        orig_alsc[..1].to_vec(),
        orig_alsc[..71].to_vec(),
        orig_alsc[..72].to_vec(),
        orig_alsc[..orig_alsc.len() - 32].to_vec(),
        orig_alsc[..orig_alsc.len() - 1].to_vec(),
        {
            // Bad SHA-256 trailer
            let mut b = orig_alsc.clone();
            let last = b.len() - 1;
            b[last] ^= 0x5A;
            b
        },
        {
            // Version mismatch (with forged valid SHA-256)
            let mut b = orig_alsc.clone();
            b[4..8].copy_from_slice(&(SHADER_CACHE_VERSION + 1).to_le_bytes());
            resign_alsc(b)
        },
        {
            // word_count = 4 (< 5-word SPIR-V header)
            let mut b = orig_alsc.clone();
            b[52..56].copy_from_slice(&4u32.to_le_bytes());
            resign_alsc(b)
        },
        {
            // word_count = 0xFFFF_FFFF
            let mut b = orig_alsc.clone();
            b[52..56].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            resign_alsc(b)
        },
        {
            // stored_len = 0xFFFF_FFFF
            let mut b = orig_alsc.clone();
            b[56..60].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            resign_alsc(b)
        },
        {
            // unsupported codec tag = 99
            let mut b = orig_alsc.clone();
            b[60..64].copy_from_slice(&99u32.to_le_bytes());
            resign_alsc(b)
        },
    ];

    for bad in corrupt_cases.drain(..) {
        fs::write(&lz_cold.entry_path, &bad).expect("write corrupt ALSC");
        let healed = cache
            .load_or_compile("lz_smoke", &lz_key, None)
            .expect("corrupt ALSC must auto-evict and heal");
        assert!(!healed.cache_hit);
        assert!(healed.evicted_corrupt);
        assert_eq!(healed.spirv_words, lz_cold.spirv_words);
    }

    // 5. `splitmix64` mutation stress on `ALSC` disk entries and `ALZ1` compressed streams.
    for iter in 0..120usize {
        let mut mutated = rng.mutate_bytes(&orig_alsc);
        if iter % 4 == 0 && mutated.len() >= 105 {
            // Periodically re-sign SHA-256 so parser reaches inner CRC / codec / SPIR-V checks.
            mutated = resign_alsc(mutated);
        }
        fs::write(&lz_cold.entry_path, &mutated).expect("write mutated ALSC");
        let recovered = cache
            .load_or_compile("lz_smoke", &lz_key, None)
            .expect("mutated ALSC must never panic or poison cache");
        assert_eq!(recovered.spirv_words, lz_cold.spirv_words);
    }

    let valid_lz = compress_lz_bytes(&[0xAA, 0xBB, 0xAA, 0xBB, 0xAA, 0xBB, 0xAA, 0xBB, 1, 2, 3, 4]);
    for iter in 0..2000usize {
        let stream = if iter % 3 == 0 {
            rng.random_bytes(128)
        } else {
            rng.mutate_bytes(&valid_lz)
        };
        let expected_len = match iter % 5 {
            0 => 0,
            1 => 12,
            2 => 64,
            3 => 4096,
            _ => usize::MAX,
        };
        let _ = decompress_lz_bytes(&stream, expected_len);
    }

    assert!(
        start.elapsed().as_secs_f32() < 30.0,
        "ALSC/ALZ1 stress took {:?}",
        start.elapsed()
    );
}

#[test]
fn spirv_rdna2_and_hlsl_mutation_stress() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x1340_0005_51A2_D4A2);

    let spirv_seed = compile_m4_compute_alu_shader(WaveTarget::Wave32, None)
        .expect("compute alu compiles")
        .spirv
        .words;
    let rdna_seed = build_rdna2_compute_alu_program();
    let rdna_bindings = m4_ubo_compute_bindings();

    // Explicit SPIR-V word-count=0 and huge-bound traps.
    let mut bad_spv = spirv_seed.clone();
    bad_spv[5] = 0; // wc = 0
    assert!(validate_spirv(&bad_spv).is_err());
    shift_spirv_bindings(&mut bad_spv, 10);
    let mut huge_wc_spv = spirv_seed.clone();
    huge_wc_spv[5] = 0xFFFF_0011;
    assert!(validate_spirv(&huge_wc_spv).is_err());
    assert!(validate_tessellation_spirv(&spirv_seed).is_err());

    for iter in 0..1000usize {
        // Mutate SPIR-V words.
        let mut spv = spirv_seed.clone();
        let edits = 1 + rng.next_usize(4);
        for _ in 0..edits {
            if !spv.is_empty() {
                let idx = rng.next_usize(spv.len());
                spv[idx] = match rng.next_usize(4) {
                    0 => 0,
                    1 => 0xFFFF_FFFF,
                    2 => spv[idx] ^ (1u32 << rng.next_usize(32)),
                    _ => rng.next_u32(),
                };
            }
        }
        if iter % 8 == 0 {
            let cut = rng.next_usize(spv.len() + 1);
            spv.truncate(cut);
        }
        let _ = validate_spirv(&spv);
        let _ = validate_tessellation_spirv(&spv);
        shift_spirv_bindings(&mut spv, 16);
        transform_spirv_bindings(&mut spv, |b| b.wrapping_add(1));

        // Mutate RDNA2 machine words.
        let mut rwords = if iter % 5 == 0 {
            let len = rng.next_usize(32);
            (0..len).map(|_| rng.next_u32()).collect()
        } else {
            let mut w = rdna_seed.clone();
            let flips = 1 + rng.next_usize(3);
            for _ in 0..flips {
                let idx = rng.next_usize(w.len());
                w[idx] ^= rng.next_u32();
            }
            if iter % 7 == 0 {
                w.truncate(rng.next_usize(w.len() + 1));
            }
            w
        };
        if let Ok(insns) = Rdna2Decoder::decode(&rwords) {
            let _ = lift_rdna2_to_ir(
                "fuzz_rdna",
                ShaderStage::Compute,
                [64, 1, 1],
                rdna_bindings.clone(),
                &insns,
            );
        }
        let _ = compile_rdna2_to_spirv(
            "fuzz_rdna",
            ShaderStage::Compute,
            [64, 1, 1],
            rdna_bindings.clone(),
            &rwords,
            WaveTarget::Wave32,
            None,
        );
        rwords.clear();
    }

    // HLSL preprocessor / parser / lowerer stress.
    let hlsl_seed =
        b"#define K 2.0f\nfloat4 Main(float4 p : SV_Position) : SV_Target { return p * K; }\n";
    let defs = [HlslDefine {
        name: "EXTRA".to_owned(),
        value: "1".to_owned(),
    }];
    for iter in 0..400usize {
        let raw = if iter % 4 == 0 {
            rng.random_bytes(160)
        } else {
            rng.mutate_bytes(hlsl_seed)
        };
        let src = String::from_utf8_lossy(&raw);
        let _ = compile_hlsl_to_dxbc(
            &src,
            &HlslCompileOptions {
                source_name: "fuzz.hlsl",
                entry_point: "Main",
                target: if iter % 2 == 0 { "ps_5_0" } else { "cs_5_0" },
                defines: &defs,
                flags: 0,
            },
        );
    }

    assert!(
        start.elapsed().as_secs_f32() < 30.0,
        "SPIR-V/RDNA2/HLSL stress took {:?}",
        start.elapsed()
    );
}

#[test]
fn hlsl_texture_load_spaces_and_dos_guards() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0253_5105_4151_10AD);

    // 1. Billion-laughs macro expansion bomb must terminate promptly with an error.
    let mut bomb = String::new();
    bomb.push_str("#define M0 1.0f\n");
    for i in 1..28 {
        bomb.push_str(&format!("#define M{i} (M{} + M{})\n", i - 1, i - 1));
    }
    bomb.push_str("float4 Main() : SV_Target { return M27; }\n");
    let res_bomb = compile_hlsl_to_dxbc(
        &bomb,
        &HlslCompileOptions {
            source_name: "macro_bomb.hlsl",
            entry_point: "Main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    );
    assert!(res_bomb.is_err(), "macro bomb must fail cleanly");

    // 2. Self-referential function macro argument expansion must hit depth cap instead of stack overflow.
    let fn_bomb = "#define F(x) F(x)\nfloat4 Main() : SV_Target { return F(F(F(F(1.0)))); }\n";
    let _ = compile_hlsl_to_dxbc(
        fn_bomb,
        &HlslCompileOptions {
            source_name: "fn_macro_bomb.hlsl",
            entry_point: "Main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    );

    // 3. Deeply nested `#if` preprocessor expressions must not overflow stack.
    let deep_pp = format!(
        "#if {}1{}\nfloat4 Main() : SV_Target {{ return 1.0; }}\n#endif\n",
        "(".repeat(256),
        ")".repeat(256)
    );
    let _ = compile_hlsl_to_dxbc(
        &deep_pp,
        &HlslCompileOptions {
            source_name: "deep_pp.hlsl",
            entry_point: "Main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    );

    // 4. Deeply nested parens/braces/ifs must return compile error instead of stack overflow.
    let deep_parens = format!(
        "float4 Main() : SV_Target {{ return {}1.0{}; }}\n",
        "(".repeat(200),
        ")".repeat(200)
    );
    assert!(compile_hlsl_to_dxbc(
        &deep_parens,
        &HlslCompileOptions {
            source_name: "deep_parens.hlsl",
            entry_point: "Main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .is_err());

    let deep_braces = format!(
        "float4 Main() : SV_Target {{ {} return 1.0; {} }}\n",
        "{".repeat(120),
        "}".repeat(120)
    );
    assert!(compile_hlsl_to_dxbc(
        &deep_braces,
        &HlslCompileOptions {
            source_name: "deep_braces.hlsl",
            entry_point: "Main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .is_err());

    let deep_ifs = format!(
        "float4 Main() : SV_Target {{ {} return 1.0; }}\n",
        "if (true) ".repeat(120)
    );
    assert!(compile_hlsl_to_dxbc(
        &deep_ifs,
        &HlslCompileOptions {
            source_name: "deep_ifs.hlsl",
            entry_point: "Main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .is_err());

    // 5. Mutation stress on SM5/SM5.1 Texture2D.Load and register spaces.
    let seeds: [&[u8]; 3] = [
        br#"Texture2D<float4> tex : register(t2, space1);
float4 Main(int3 p : TEXCOORD0) : SV_Target { return tex.Load(p); }"#,
        br#"Texture2D<float4> tex : register(t0, space3);
RWStructuredBuffer<float4> dst : register(u1, space2);
[numthreads(1,1,1)] void Main(uint3 tid : SV_DispatchThreadID) {
    dst[tid.x] = tex.Load(int3(int(tid.x), 0, 0));
}"#,
        br#"Texture2D<float4> tex : register(t0);
float4 Main() : SV_Target { return tex.Load(int2(1, 2)); }"#,
    ];

    for iter in 0..800usize {
        let mutated = rng.mutate_bytes(seeds[iter % seeds.len()]);
        let src = String::from_utf8_lossy(&mutated);
        let target = match iter % 4 {
            0 => "ps_5_0",
            1 => "ps_5_1",
            2 => "cs_5_1",
            _ => "cs_5_0",
        };
        if let Ok(dxbc) = compile_hlsl_to_dxbc(
            &src,
            &HlslCompileOptions {
                source_name: "fuzz_texload.hlsl",
                entry_point: "Main",
                target,
                defines: &[],
                flags: 0,
            },
        ) {
            let _ = compile_dxbc_to_spirv(
                &dxbc,
                "fuzz_texload",
                WaveTarget::Wave32,
                None,
                (0, 0, 0),
                None,
            );
        }
    }

    assert!(
        start.elapsed().as_secs_f32() < 30.0,
        "HLSL Texture2D.Load & DoS guard stress took {:?}",
        start.elapsed()
    );
}

#[test]
fn alsc_v2_bomb_and_dxbc_cstr_cap_guards() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0253_A15C_B011_0001);

    // 1. Decompression bombs with huge expected_len must fail immediately in O(1).
    let repeat_bomb = vec![0xFFu8, 0x01, 0x00];
    assert!(decompress_lz_bytes(&repeat_bomb, 65 * 1024 * 1024).is_err());
    assert!(decompress_lz_bytes(&repeat_bomb, usize::MAX).is_err());
    assert!(decompress_lz_bytes(&repeat_bomb, al_shader::MAX_ALZ1_DECOMPRESSED_BYTES + 1).is_err());

    // 2. Forged ALSC entry with word_count > 64 MiB cap must auto-evict and recompile cleanly.
    let tmp = TempTestDir::new("alsc_bomb");
    let cache = LocalShaderCache::new(&tmp.path).expect("create temp cache");
    let rdna_words = build_rdna2_ubo_compute_program();
    let rdna_bindings = m4_ubo_compute_bindings();
    let key = ShaderCacheKeyInput {
        rdna2_words: &rdna_words,
        stage: ShaderStage::Compute,
        wave_target: WaveTarget::Wave32,
        workgroup_size: [64, 1, 1],
        bindings: &rdna_bindings,
        stage_inputs: &[],
        compiler_version: DEFAULT_COMPILER_VERSION,
        device_vendor_id: 0x10DE,
        device_id: 0x2803,
        driver_version: 253,
    };
    let cold = cache
        .load_or_compile("bomb_probe", &key, None)
        .expect("cold compile");
    let mut forged = fs::read(&cold.entry_path).expect("read ALSC");
    let huge_words = ((al_shader::MAX_ALZ1_DECOMPRESSED_BYTES / 4) as u32) + 1;
    forged[52..56].copy_from_slice(&huge_words.to_le_bytes());
    let body_end = forged.len() - 32;
    let digest = sha256(&forged[..body_end]);
    forged[body_end..].copy_from_slice(&digest);
    fs::write(&cold.entry_path, &forged).expect("write forged ALSC");
    let healed = cache
        .load_or_compile("bomb_probe", &key, None)
        .expect("must auto-evict oversized word_count ALSC");
    assert!(!healed.cache_hit);
    assert!(healed.evicted_corrupt);

    // 3. DXBC ISGN chunk with non-NUL string > 4 KiB must reject cleanly without runaway scan.
    let mut long_isgn = vec![0u8; 8 + 24 + 5000];
    long_isgn[0..4].copy_from_slice(&1u32.to_le_bytes());
    long_isgn[4..8].copy_from_slice(&8u32.to_le_bytes());
    long_isgn[8..12].copy_from_slice(&32u32.to_le_bytes());
    for b in &mut long_isgn[32..] {
        *b = b'A';
    }
    let dxbc_long = build_synthetic_dxbc_with_chunk(b"ISGN", &long_isgn);
    assert!(parse_dxbc_container(&dxbc_long).is_err());

    // 4. Deterministic ALZ1 + RDNA2 do-while + DXIL SM6.6 + HS/DS mutation sweep (1600 cases).
    let dxil_vs = build_m8_dxil_vertex_dxbc();
    let dxil_cs = build_m8_dxil_compute_dxbc();
    let hs_seed = build_sm5_hull_dxbc(&default_hull_spec());
    let ds_seed = build_sm5_domain_dxbc(&default_domain_spec());
    let mut rdna_dowhile = build_rdna2_compute_alu_program();
    rdna_dowhile.push(0xBF86_FFFC); // s_cbranch_scc1 -4
    rdna_dowhile.push(0xBF81_0000); // s_endpgm
    let valid_lz = compress_lz_bytes(&[0x11, 0x22, 0x33, 0x44, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66]);

    for iter in 0..1600usize {
        match iter % 4 {
            0 => {
                let mut m = rng.mutate_bytes(&valid_lz);
                if iter % 8 == 0 {
                    m.extend_from_slice(&[0xFF, 0x01, 0x00]);
                }
                let cap = match iter % 4 {
                    0 => 10,
                    1 => 256,
                    2 => 65_536,
                    _ => al_shader::MAX_ALZ1_DECOMPRESSED_BYTES + 16,
                };
                let _ = decompress_lz_bytes(&m, cap);
            }
            1 => {
                let mut rw = rdna_dowhile.clone();
                let idx = rng.next_usize(rw.len());
                rw[idx] ^= rng.next_u32();
                if iter % 6 == 0 {
                    rw.truncate(rng.next_usize(rw.len() + 1));
                }
                if let Ok(insns) = Rdna2Decoder::decode(&rw) {
                    let _ = lift_rdna2_to_ir(
                        "fuzz_dowhile",
                        ShaderStage::Compute,
                        [64, 1, 1],
                        rdna_bindings.clone(),
                        &insns,
                    );
                }
            }
            2 => {
                let seed = if iter % 8 == 2 { &dxil_vs } else { &dxil_cs };
                let mutated = rng.mutate_bytes(seed);
                if let Ok(c) = parse_dxbc_container(&mutated) {
                    let _ = extract_dxil_spirv_bindings_and_wg(&c);
                    let _ =
                        lower_dxil_container_to_spirv(&c, "fuzz_sm66", WaveTarget::Wave32, None);
                }
            }
            _ => {
                let seed = if iter % 8 == 3 { &hs_seed } else { &ds_seed };
                let mutated = rng.mutate_bytes(seed);
                let _ = parse_hs_dxbc_bytes(&mutated);
                let _ = parse_ds_dxbc_bytes(&mutated);
                if let Ok(c) = parse_dxbc_container(&mutated) {
                    let _ = parse_dxbc_hull_metadata(&c);
                    let _ = parse_dxbc_domain_metadata(&c);
                }
            }
        }
    }

    assert!(
        start.elapsed().as_secs_f32() < 30.0,
        "ALSC bomb / DXBC / SM6.6 / RDNA2 / tessellation sweep took {:?}",
        start.elapsed()
    );
}

#[test]
fn sm5_switch_indexable_temp_icb_and_nested_operand_fuzz_hardening() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0290_5F17_C1B0_0001);

    let pack_shex = |ver: u32, body: &[u32]| -> Vec<u8> {
        let mut out = Vec::with_capacity((body.len() + 2) * 4);
        out.extend_from_slice(&ver.to_le_bytes());
        out.extend_from_slice(&((body.len() + 2) as u32).to_le_bytes());
        for &w in body {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    };
    let build_ps = |body: &[u32]| -> Vec<u8> {
        let shex = pack_shex(0x0000_0050, body);
        build_synthetic_dxbc_with_chunk(b"SHEX", &shex)
    };

    // 1. Targeted malformed edge cases for switch / indexableTemp / customdata icb / deep rel_index.
    let malformed_cases: Vec<Vec<u32>> = vec![
        // Unterminated switch
        vec![0x0200_0068, 2, 0x0300_004A, 0x0010_000A, 0, 0x0100_003E],
        // Case outside switch
        vec![0x0200_0068, 2, 0x0300_0009, 0x0000_4001, 1, 0x0100_003E],
        // Default outside switch
        vec![0x0200_0068, 2, 0x0100_0010, 0x0100_003E],
        // Endswitch outside switch
        vec![0x0200_0068, 2, 0x0100_0017, 0x0100_003E],
        // Nested switch missing inner endswitch
        vec![
            0x0200_0068,
            2,
            0x0300_004A,
            0x0010_000A,
            0,
            0x0300_0009,
            0x0000_4001,
            0,
            0x0300_004A,
            0x0010_000A,
            1,
            0x0100_0017,
            0x0100_003E,
        ],
        // dcl_indexableTemp with zero regs
        vec![0x0400_0069, 0, 0, 4, 0x0100_003E],
        // dcl_indexableTemp with huge slot / huge reg count
        vec![0x0400_0069, 0xFFFF_FFFF, 4, 4, 0x0100_003E],
        vec![0x0400_0069, 0, 0xFFFF_FFFF, 4, 0x0100_003E],
        // customdata icb[] with 0 payload dwords (header only)
        vec![(3 << 11) | 0x35, 2, 0x0100_003E],
        // customdata icb[] with non-multiple-of-4 payload length
        vec![(3 << 11) | 0x35, 5, 1, 2, 3, 0x0100_003E],
        // customdata icb[] claiming huge length overflowing declared_len
        vec![(3 << 11) | 0x35, 0xFFFF_FFFE, 0x0100_003E],
        // Undeclared icb[0] read
        vec![
            0x0200_0068,
            2,
            0x0500_0036,
            0x0010_00F2,
            0,
            0x0010_9E46,
            0,
            0x0100_003E,
        ],
        // Undeclared x0[0] write
        vec![
            0x0200_0068,
            2,
            0x0600_0036,
            0x0020_30F2,
            0,
            0,
            0x0000_4001,
            1,
            0x0100_003E,
        ],
        // Deeply nested relative operands (must trip MAX_OPERAND_NESTING cleanly, no stack overflow!)
        {
            let mut v = vec![0x0200_0068, 2];
            // inst len will be patched below
            let inst_pos = v.len();
            v.push(0); // opcode placeholder
                       // 16 levels of 1D relative-indexed temp operand: rep=2 << 22 | dim=1 << 20 | vec4
            v.resize(v.len() + 16, 0x0090_000A); // num_comp=1, reg=0(temp), dim=1, rep0=2(rel)
            v.push(0x0010_000A); // base temp leaf
            v.push(0); // leaf index
            let inst_len = (v.len() - inst_pos) as u32;
            v[inst_pos] = (inst_len << 24) | 0x36; // mov
            v.push(0x0100_003E);
            v
        },
    ];

    for (i, body) in malformed_cases.iter().enumerate() {
        let dxbc = build_ps(body);
        if let Ok(c) = parse_dxbc_container(&dxbc) {
            let _ =
                lower_dxbc_to_spirv(&c, &format!("malformed_sm5_{i}"), WaveTarget::Wave32, None);
        }
    }

    // Verify deeply nested relative operand is rejected explicitly.
    let deep_dxbc = build_ps(&malformed_cases[malformed_cases.len() - 1]);
    let deep_err = parse_dxbc_container(&deep_dxbc).expect_err("deep rel_index must be rejected");
    assert!(
        deep_err.message().contains("depth"),
        "unexpected error for deep rel_index: {}",
        deep_err.message()
    );

    // 2. Deterministic mutation sweep (1,200 cases) over rich switch + indexableTemp + icb seed.
    let rich_seed_body: Vec<u32> = vec![
        (3 << 11) | 0x35,
        10,
        0x3F80_0000,
        0x4000_0000,
        0x4040_0000,
        0x4080_0000,
        0x3F00_0000,
        0x3E80_0000,
        0x0000_0000,
        0x3F80_0000,
        0x0400_0069,
        0,
        4,
        4, // dcl_indexableTemp x0[4], 4
        0x0200_0068,
        4, // dcl_temps 4
        0x0300_0065,
        0x0010_20F2,
        0, // dcl_output o0.xyzw
        // switch r0.x
        0x0300_004A,
        0x0010_000A,
        0,
        0x0300_0009,
        0x0000_4001,
        0, // case 0
        // mov x0[r0.x + 0].xyzw, icb[r0.x + 0].xyzw
        0x0900_0036,
        0x00E0_30F2,
        0,
        0,
        0x0010_000A,
        0,
        0x00D0_9E46,
        0,
        0x0010_000A,
        0,
        0x0100_0002, // break
        0x0300_0009,
        0x0000_4001,
        1, // case 1
        0x0300_004A,
        0x0010_000A,
        1,           // nested switch r1.x
        0x0100_0010, // default
        0x0100_0002, // break
        0x0100_0017, // endswitch
        0x0100_0002, // break
        0x0100_0010, // default
        0x0100_0017, // endswitch
        0x0100_003E, // ret
    ];
    let rich_dxbc = build_ps(&rich_seed_body);

    for _ in 0..1200usize {
        let mutated = rng.mutate_bytes(&rich_dxbc);
        if let Ok(c) = parse_dxbc_container(&mutated) {
            let _ = lower_dxbc_to_spirv(&c, "fuzz_sw_icb", WaveTarget::Wave32, None);
        }
    }

    assert!(
        start.elapsed().as_secs_f32() < 30.0,
        "SM5 switch/indexableTemp/icb fuzz took {:?}",
        start.elapsed()
    );
}

#[test]
fn tessellation_sm5_and_dxil_hs_ds_fuzz_hardening() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0290_7E55_F022_0002);

    let hs_tri = build_sm5_hull_dxbc(&Sm5HullSpec {
        input_control_point_count: 3,
        output_control_point_count: 3,
        domain: TessellatorDomain::Tri,
        partitioning: TessellatorPartitioning::FractionalEven,
        output_primitive: TessellatorOutputPrimitive::TriangleCcw,
        max_tessfactor: Some(16.0),
        include_control_point_phase: true,
        fork_phase_instance_counts: vec![Some(1)],
        join_phase_instance_counts: vec![Some(2)],
    });
    let hs_quad = build_sm5_hull_dxbc(&Sm5HullSpec {
        input_control_point_count: 4,
        output_control_point_count: 4,
        domain: TessellatorDomain::Quad,
        partitioning: TessellatorPartitioning::FractionalOdd,
        output_primitive: TessellatorOutputPrimitive::TriangleCw,
        max_tessfactor: Some(64.0),
        include_control_point_phase: false,
        fork_phase_instance_counts: vec![Some(4)],
        join_phase_instance_counts: vec![],
    });
    let ds_tri = build_sm5_domain_dxbc(&Sm5DomainSpec {
        domain: TessellatorDomain::Tri,
        input_control_point_count: Some(3),
        emit_tess_factor_siv_input: true,
    });
    let ds_quad = build_sm5_domain_dxbc(&Sm5DomainSpec {
        domain: TessellatorDomain::Quad,
        input_control_point_count: Some(4),
        emit_tess_factor_siv_input: true,
    });

    // Craft minimal DXIL hs_6_0 and ds_6_0 container headers wrapping real bitcode.
    let vs_dxil = build_m8_dxil_vertex_dxbc();
    let vs_c = parse_dxbc_container(&vs_dxil).expect("parse DXIL seed");
    let vs_dxil_raw = vs_c
        .chunks
        .iter()
        .find(|c| &c.fourcc == b"DXIL")
        .expect("DXIL chunk")
        .payload
        .clone();
    let mut hs_dxil_raw = vs_dxil_raw.clone();
    hs_dxil_raw[0..4].copy_from_slice(&0x0003_0060u32.to_le_bytes()); // hs_6_0
    let mut ds_dxil_raw = vs_dxil_raw;
    ds_dxil_raw[0..4].copy_from_slice(&0x0004_0060u32.to_le_bytes()); // ds_6_0
    let hs_dxil = build_synthetic_dxbc_with_chunk(b"DXIL", &hs_dxil_raw);
    let ds_dxil = build_synthetic_dxbc_with_chunk(b"DXIL", &ds_dxil_raw);

    let seeds = [&hs_tri, &hs_quad, &ds_tri, &ds_quad, &hs_dxil, &ds_dxil];
    for iter in 0..1200usize {
        let seed = seeds[iter % seeds.len()];
        let mutated = rng.mutate_bytes(seed);
        let _ = parse_hs_dxbc_bytes(&mutated);
        let _ = parse_ds_dxbc_bytes(&mutated);
        if let Ok(c) = parse_dxbc_container(&mutated) {
            if c.sm5_program.is_some() {
                let _ = parse_dxbc_hull_metadata(&c);
                let _ = parse_dxbc_domain_metadata(&c);
                if let Ok(compiled) =
                    lower_dxbc_to_spirv(&c, "fuzz_tess_sm5", WaveTarget::Wave32, None)
                {
                    if matches!(compiled.stage, ShaderStage::Hull | ShaderStage::Domain) {
                        let _ = validate_tessellation_spirv(&compiled.spirv.words);
                    }
                }
            } else if c.dxil_info.is_some() {
                let _ = extract_dxil_spirv_bindings_and_wg(&c);
                if let Ok(lowered) =
                    lower_dxil_container_to_spirv(&c, "fuzz_tess_dxil", WaveTarget::Wave32, None)
                {
                    if matches!(lowered.stage, ShaderStage::Hull | ShaderStage::Domain) {
                        let _ = validate_tessellation_spirv(&lowered.spirv.words);
                    }
                }
            }
        }
    }

    assert!(
        start.elapsed().as_secs_f32() < 30.0,
        "SM5/DXIL tessellation fuzz took {:?}",
        start.elapsed()
    );
}

#[test]
fn dxil_sm66_heap_annotate_and_dxr_lib66_fuzz_hardening() {
    let start = Instant::now();
    let mut rng = SplitMix64::new(0x0290_66D7_8F02_0003);

    // Seed 1: DXIL SM 6.3/6.6 raytracing library container (TraceRay / CallShader / Hit shaders).
    let rt_lib = build_m10_dxil_raytracing_lib_dxbc();
    // Clone as lib_6_6 by updating program version header in the DXIL chunk.
    let rt_c = parse_dxbc_container(&rt_lib).expect("parse RT lib seed");
    let mut rt66_chunk = rt_c
        .chunks
        .iter()
        .find(|c| &c.fourcc == b"DXIL")
        .expect("DXIL chunk")
        .payload
        .clone();
    rt66_chunk[0..4].copy_from_slice(&0x0006_0066u32.to_le_bytes()); // lib_6_6
    let rt66_dxbc = build_synthetic_dxbc_with_chunk(b"DXIL", &rt66_chunk);

    // Seed 2: Minimal synthetic SM 6.6 bitcode referencing createHandleFromHeap + annotateHandle.
    let mut bw = BitcodeWriter::new();
    bw.write_bits(0x42, 8);
    bw.write_bits(0x43, 8);
    bw.write_bits(0xC0, 8);
    bw.write_bits(0xDE, 8);
    // MODULE_BLOCK (id=8, abbrev_len=3, 32-bit length placeholder)
    bw.write_bits(1, 3); // ENTER_SUBBLOCK
    bw.write_vbr(8, 8);
    bw.write_vbr(3, 4);
    bw.align_32();
    bw.write_bits(2, 32);
    bw.write_bits(0, 3); // END_BLOCK
    bw.align_32();
    let mut sm66_raw = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bw.finish()); // cs_6_6
    sm66_raw.extend_from_slice(b"dx.op.createHandleFromHeap\0dx.op.annotateHandle\0");
    let sm66_dxbc = build_synthetic_dxbc_with_chunk(b"DXIL", &sm66_raw);

    let dxil_cs = build_m8_dxil_compute_dxbc();
    let seeds = [&rt_lib, &rt66_dxbc, &sm66_dxbc, &dxil_cs];
    let local_cbvs = BTreeMap::new();

    for iter in 0..1000usize {
        let seed = seeds[iter % seeds.len()];
        let mutated = rng.mutate_bytes(seed);
        let _ = inspect_dxil_library_entries(&mutated);
        let _ = compile_dxil_library_entry_to_spirv(
            &mutated,
            "RayGen",
            &local_cbvs,
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        );
        let _ = compile_dxil_library_entry_to_spirv(
            &mutated,
            "Miss",
            &local_cbvs,
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        );
        let _ = compile_dxil_library_entry_to_spirv(
            &mutated,
            "Callable",
            &local_cbvs,
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        );
        if let Ok(c) = parse_dxbc_container(&mutated) {
            let _ = extract_dxil_spirv_bindings_and_wg(&c);
            let _ = lower_dxil_container_to_spirv(&c, "fuzz_sm66_dxr", WaveTarget::Wave32, None);
        }
        let _ = compile_dxil_to_spirv(
            &mutated,
            "fuzz_dxil_sm66",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        );
    }

    assert!(
        start.elapsed().as_secs_f32() < 30.0,
        "DXIL SM6.6 heap/annotate & lib_6_6 DXR fuzz took {:?}",
        start.elapsed()
    );
}

#[test]
fn spv_opt_local_store_load_forwarding_fuzz_hardening() {
    const OP_CAPABILITY: u16 = 17;
    const OP_MEMORY_MODEL: u16 = 14;
    const OP_ENTRY_POINT: u16 = 15;
    const OP_EXECUTION_MODE: u16 = 16;
    const OP_DECORATE: u16 = 71;
    const OP_TYPE_VOID: u16 = 19;
    const OP_TYPE_INT: u16 = 21;
    const OP_TYPE_FLOAT: u16 = 22;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_TYPE_FUNCTION: u16 = 33;
    const OP_CONSTANT: u16 = 43;
    const OP_FUNCTION: u16 = 54;
    const OP_FUNCTION_PARAMETER: u16 = 55;
    const OP_FUNCTION_END: u16 = 56;
    const OP_FUNCTION_CALL: u16 = 57;
    const OP_VARIABLE: u16 = 59;
    const OP_LOAD: u16 = 61;
    const OP_STORE: u16 = 62;
    const OP_F_ADD: u16 = 129;
    const OP_CONTROL_BARRIER: u16 = 224;
    const OP_LABEL: u16 = 248;
    const OP_RETURN: u16 = 253;

    let mut rng = SplitMix64::new(0xE304_5F00_DA7A_0001);
    let mut total_forwarded = 0usize;
    let mut total_before = 0usize;
    let mut total_after = 0usize;

    for iter in 0..64u32 {
        let mut words = vec![0x0723_0203u32, 0x0001_0500, 0, 0, 0];
        let mut next_id = 1u32;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };
        let mut emit = |op: u16, ops: &[u32]| {
            words.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
            words.extend_from_slice(ops);
        };

        let t_void = alloc();
        let t_fn = alloc();
        let t_u32 = alloc();
        let t_f32 = alloc();
        let t_in_f32 = alloc();
        let t_out_f32 = alloc();
        let t_fn_f32 = alloc();
        let t_helper = alloc();
        let v_in = alloc();
        let v_out = alloc();
        let c_f1 = alloc();
        let c_f2 = alloc();
        let c_scope = alloc();
        let c_sem = alloc();
        let helper_id = alloc();
        let helper_p = alloc();
        let helper_lbl = alloc();
        let fn_id = alloc();
        let lbl = alloc();
        let v_safe0 = alloc();
        let v_safe1 = alloc();
        let v_esc = alloc();
        let in_val = alloc();
        let mut acc = in_val;

        emit(OP_CAPABILITY, &[1]);
        emit(OP_MEMORY_MODEL, &[0, 1]);
        emit(OP_ENTRY_POINT, &[4, fn_id, 0x6E69_616D, 0, v_in, v_out]);
        emit(OP_EXECUTION_MODE, &[fn_id, 7]);
        emit(OP_DECORATE, &[v_in, 30, 0]);
        emit(OP_DECORATE, &[v_out, 30, 0]);
        emit(OP_TYPE_VOID, &[t_void]);
        emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        emit(OP_TYPE_INT, &[t_u32, 32, 0]);
        emit(OP_TYPE_FLOAT, &[t_f32, 32]);
        emit(OP_TYPE_POINTER, &[t_in_f32, 1, t_f32]);
        emit(OP_TYPE_POINTER, &[t_out_f32, 3, t_f32]);
        emit(OP_TYPE_POINTER, &[t_fn_f32, 7, t_f32]);
        emit(OP_TYPE_FUNCTION, &[t_helper, t_void, t_fn_f32]);
        emit(OP_VARIABLE, &[t_in_f32, v_in, 1]);
        emit(OP_VARIABLE, &[t_out_f32, v_out, 3]);
        emit(
            OP_CONSTANT,
            &[t_f32, c_f1, (1.0f32 + iter as f32 * 0.25).to_bits()],
        );
        emit(OP_CONSTANT, &[t_f32, c_f2, 2.0f32.to_bits()]);
        emit(OP_CONSTANT, &[t_u32, c_scope, 2]);
        emit(OP_CONSTANT, &[t_u32, c_sem, 0]);

        emit(OP_FUNCTION, &[t_void, helper_id, 0, t_helper]);
        emit(OP_FUNCTION_PARAMETER, &[t_fn_f32, helper_p]);
        emit(OP_LABEL, &[helper_lbl]);
        emit(OP_STORE, &[helper_p, c_f2]);
        emit(OP_RETURN, &[]);
        emit(OP_FUNCTION_END, &[]);

        emit(OP_FUNCTION, &[t_void, fn_id, 0, t_fn]);
        emit(OP_LABEL, &[lbl]);
        // Initialized vars so mem2reg leaves them to local_store_to_load_forward.
        emit(OP_VARIABLE, &[t_fn_f32, v_safe0, 7, c_f1]);
        emit(OP_VARIABLE, &[t_fn_f32, v_safe1, 7, c_f2]);
        emit(OP_VARIABLE, &[t_fn_f32, v_esc, 7, c_f1]);
        emit(OP_LOAD, &[t_f32, in_val, v_in]);

        let ops_n = 12 + (rng.next_u64() % 16) as usize;
        for _ in 0..ops_n {
            match rng.next_u64() % 6 {
                0 => {
                    let dst = if (rng.next_u64() & 1) == 0 {
                        v_safe0
                    } else {
                        v_safe1
                    };
                    if (rng.next_u64() & 1) == 0 {
                        emit(OP_STORE, &[dst, acc]);
                    } else {
                        emit(OP_STORE, &[dst, acc, 0x02, 4]);
                    }
                }
                1 | 2 => {
                    let src = if (rng.next_u64() & 1) == 0 {
                        v_safe0
                    } else {
                        v_safe1
                    };
                    let l = alloc();
                    if (rng.next_u64() & 1) == 0 {
                        emit(OP_LOAD, &[t_f32, l, src]);
                    } else {
                        emit(OP_LOAD, &[t_f32, l, src, 0x02, 4]);
                    }
                    let sum = alloc();
                    emit(OP_F_ADD, &[t_f32, sum, acc, l]);
                    acc = sum;
                }
                3 => {
                    emit(OP_CONTROL_BARRIER, &[c_scope, c_scope, c_sem]);
                }
                4 => {
                    let cr = alloc();
                    emit(OP_FUNCTION_CALL, &[t_void, cr, helper_id, v_esc]);
                    let l = alloc();
                    emit(OP_LOAD, &[t_f32, l, v_esc]);
                    let sum = alloc();
                    emit(OP_F_ADD, &[t_f32, sum, acc, l]);
                    acc = sum;
                }
                _ => {
                    emit(OP_STORE, &[v_safe0, c_f2]);
                    let l = alloc();
                    emit(OP_LOAD, &[t_f32, l, v_safe0]);
                    let sum = alloc();
                    emit(OP_F_ADD, &[t_f32, sum, acc, l]);
                    acc = sum;
                }
            }
        }
        emit(OP_STORE, &[v_out, acc]);
        emit(OP_RETURN, &[]);
        emit(OP_FUNCTION_END, &[]);
        words[3] = next_id;

        validate_spirv(&words).expect("fuzz pre-opt spirv must be valid");
        let (opt, stats) =
            al_shader::spv_opt::optimize_spirv_with_stats(words).expect("fuzz opt must succeed");
        validate_spirv(&opt).expect("fuzz post-opt spirv must be valid");
        assert!(stats.insts_after <= stats.insts_before);
        total_forwarded += stats.local_loads_forwarded;
        total_before += stats.insts_before;
        total_after += stats.insts_after;
    }

    assert!(
        total_forwarded > 0,
        "expected forwarded local loads across fuzz corpus"
    );
    assert!(total_after < total_before);
}

#[test]
fn entry333_deterministic_3200_dxil_dxbc_hlsl_fuzz() {
    let mut rng = SplitMix64::new(0xE333_5466_4D45_5348);
    let mut valid_dxil_spirv = 0usize;
    let mut valid_dxbc_spirv = 0usize;
    let mut hlsl_compiled = 0usize;

    // Seed valid DXIL containers covering compute, vertex, pixel, and DXR library stages.
    let dxil_seeds = [
        build_m8_dxil_compute_dxbc(),
        build_m8_dxil_vertex_dxbc(),
        build_m8_dxil_pixel_dxbc(),
        build_m10_dxil_raytracing_lib_dxbc(),
    ];

    // 1. 1,100 deterministic malformed DXIL bitcode & container fuzz cases.
    for case_idx in 0..1_100usize {
        let seed = &dxil_seeds[case_idx % dxil_seeds.len()];
        let mutated = match case_idx % 5 {
            0 => rng.mutate_bytes(seed),
            1 => {
                // Directly wrap mutated raw LLVM bitcode inside a DXIL chunk.
                let mut bc = vec![b'B', b'C', 0xC0, 0xDE];
                let extra = 4 * (rng.next_usize(48));
                for _ in 0..extra {
                    bc.push((rng.next_u64() & 0xFF) as u8);
                }
                let chunk = wrap_bitcode_as_dxil_chunk(
                    match case_idx % 6 {
                        0 => DxbcProgramStage::Compute,
                        1 => DxbcProgramStage::Vertex,
                        2 => DxbcProgramStage::Pixel,
                        3 => DxbcProgramStage::Mesh,
                        4 => DxbcProgramStage::Amplification,
                        _ => DxbcProgramStage::Library,
                    },
                    6,
                    (6 + (case_idx % 2)) as u8,
                    &bc,
                );
                build_dxbc_container(&[(b"DXIL", &chunk)])
            }
            2 => {
                // Inject malformed bitcode length / version / unaligned dword sizes.
                let mut buf = seed.clone();
                if buf.len() > 24 {
                    let pos = rng.next_usize(buf.len() - 4);
                    let evil = match case_idx % 4 {
                        0 => 0xFFFF_FFFFu32,
                        1 => 0x0000_0000u32,
                        2 => 0x8000_0003u32,
                        _ => rng.next_u32(),
                    };
                    buf[pos..pos + 4].copy_from_slice(&evil.to_le_bytes());
                }
                buf
            }
            3 => {
                // Truncate at an arbitrary byte offset.
                let cut = rng.next_usize(seed.len().max(1));
                seed[..cut].to_vec()
            }
            _ => {
                // Double-mutation combining flips, inserts, and splices.
                let tmp = rng.mutate_bytes(seed);
                rng.mutate_bytes(&tmp)
            }
        };

        let empty_local_cbv = BTreeMap::new();
        let _ = inspect_dxil_library_entries(&mutated);
        if let Ok(container) = parse_dxbc_container(&mutated) {
            let _ = extract_dxil_spirv_bindings_and_wg(&container);
            let _ = lower_dxil_container_to_spirv(
                &container,
                "fuzz_dxil_333",
                WaveTarget::Wave32,
                None,
            );
        }
        if let Ok((compiled, _)) = compile_dxil_to_spirv(
            &mutated,
            "fuzz_dxil_333",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        ) {
            validate_spirv(&compiled.spirv.words)
                .expect("any accepted fuzzed DXIL output must pass validate_spirv");
            valid_dxil_spirv += 1;
        }
        let _ = compile_dxil_library_entry_to_spirv(
            &mutated,
            "MainRayGen",
            &empty_local_cbv,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        );
    }

    // 2. 1,100 deterministic malformed DXBC container fuzz cases.
    let dxbc_seeds = [
        build_m8_compute_mad_dxbc(),
        build_m8_3d_vertex_dxbc(),
        build_m8_3d_pixel_dxbc(),
        build_sm5_hull_dxbc(&Sm5HullSpec {
            input_control_point_count: 3,
            output_control_point_count: 3,
            domain: TessellatorDomain::Tri,
            partitioning: TessellatorPartitioning::Integer,
            output_primitive: TessellatorOutputPrimitive::TriangleCw,
            max_tessfactor: Some(8.0),
            include_control_point_phase: true,
            fork_phase_instance_counts: vec![],
            join_phase_instance_counts: vec![],
        }),
        build_sm5_domain_dxbc(&Sm5DomainSpec {
            domain: TessellatorDomain::Tri,
            input_control_point_count: Some(3),
            emit_tess_factor_siv_input: true,
        }),
    ];
    for case_idx in 0..1_100usize {
        let seed = &dxbc_seeds[case_idx % dxbc_seeds.len()];
        let mutated = match case_idx % 4 {
            0 => rng.mutate_bytes(seed),
            1 => {
                let mut buf = Vec::with_capacity(64);
                buf.extend_from_slice(&DXBC_MAGIC);
                let len = 4 + rng.next_usize(96);
                for _ in 0..len {
                    buf.push((rng.next_u64() & 0xFF) as u8);
                }
                buf
            }
            2 => {
                let mut buf = seed.clone();
                if buf.len() >= 36 {
                    // Corrupt chunk count or first chunk offset.
                    let off = if case_idx % 2 == 0 { 28 } else { 32 };
                    let evil = [0u32, 1, 32, 0x7FFF_FFFF, 0xFFFF_FFFF][case_idx % 5];
                    buf[off..off + 4].copy_from_slice(&evil.to_le_bytes());
                }
                buf
            }
            _ => {
                let cut = rng.next_usize(seed.len().max(1));
                seed[..cut].to_vec()
            }
        };

        if let Ok(container) = parse_dxbc_container(&mutated) {
            let _ = extract_dxbc_spirv_bindings(&container);
            let _ = extract_dxbc_workgroup_size(&container);
            if let Ok(compiled) =
                lower_dxbc_to_spirv(&container, "fuzz_dxbc_333", WaveTarget::Wave32, None)
            {
                validate_spirv(&compiled.spirv.words)
                    .expect("any accepted fuzzed DXBC output must pass validate_spirv");
                valid_dxbc_spirv += 1;
            }
        }
        let _ = parse_sm5_program(&mutated);
        let _ = compile_dxbc_to_spirv(
            &mutated,
            "fuzz_dxbc_333",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        );
    }

    // 3. 1,000 deterministic malformed & SM 6.6/RT/Mesh HLSL fuzz cases.
    let hlsl_seeds: &[&str] = &[
        "RWStructuredBuffer<uint> outBuf : register(u0); [numthreads(8,8,1)] void main(uint3 id : SV_DispatchThreadID) { outBuf[id.x] = id.x * 2u + 1u; }",
        "float4 main(float4 pos : POSITION, float2 uv : TEXCOORD0) : SV_POSITION { return pos + float4(uv, 0.0, 1.0); }",
        "float4 main(float4 pos : SV_POSITION, float2 uv : TEXCOORD0) : SV_TARGET { return float4(uv.x, uv.y, 0.5, 1.0); }",
        "Texture2D<float4> ResourceDescriptorHeap[]; SamplerState SamplerDescriptorHeap[]; [numthreads(1,1,1)] void main(uint3 tid : SV_DispatchThreadID) { Texture2D<float4> t = ResourceDescriptorHeap[NonUniformResourceIndex(tid.x)]; }",
        "RaytracingAccelerationStructure gScene : register(t0); [numthreads(1,1,1)] void main() { RayQuery<RAY_FLAG_FORCE_OPAQUE> q; q.Proceed(); }",
        "struct Payload { uint count; }; groupshared Payload gPayload; [numthreads(32,1,1)] void main() { DispatchMesh(1, 1, 1, gPayload); }",
        "struct Vtx { float4 pos : SV_POSITION; }; [outputtopology(\"triangle\")] [numthreads(32,1,1)] void main(out vertices Vtx verts[3], out indices uint3 tris[1]) { SetMeshOutputCounts(3, 1); }",
        "#define A(x) A(x)\nA(1)",
        "cbuffer C : register(b0) { float4 v; }; float4 main() : SV_TARGET { return v; }",
    ];
    let targets = ["cs_5_0", "vs_5_0", "ps_5_0", "cs_6_6"];
    let hlsl_tokens: &[&str] = &[
        "NonUniformResourceIndex(",
        "ResourceDescriptorHeap[",
        "SamplerDescriptorHeap[",
        "DispatchMesh(",
        "SetMeshOutputCounts(",
        "TraceRay(",
        "RayQuery<0>",
        "1e9999999",
        "0xFFFFFFFFFFFFFFFF",
        "/*",
        "*/",
        "{",
        "}",
        "(",
        ")",
        ";",
        ",",
        "\n#if 1\n",
        "\n#endif\n",
        "SV_CullPrimitive",
        "uint4",
        "float",
        "\u{0001}",
        "\u{00E9}",
    ];
    for case_idx in 0..1_000usize {
        let base = hlsl_seeds[case_idx % hlsl_seeds.len()];
        let mut src = String::with_capacity(base.len() + 64);
        match case_idx % 4 {
            0 => {
                // Inject random HLSL tokens into a valid seed.
                let bytes = base.as_bytes();
                let split = rng.next_usize(bytes.len().max(1));
                let split = (0..=split)
                    .rev()
                    .find(|&i| base.is_char_boundary(i))
                    .unwrap_or(0);
                src.push_str(&base[..split]);
                let tok = hlsl_tokens[rng.next_usize(hlsl_tokens.len())];
                src.push_str(tok);
                src.push_str(&base[split..]);
            }
            1 => {
                // Truncate at a UTF-8 boundary.
                let cut = rng.next_usize(base.len().max(1));
                let cut = (0..=cut)
                    .rev()
                    .find(|&i| base.is_char_boundary(i))
                    .unwrap_or(0);
                src.push_str(&base[..cut]);
            }
            2 => {
                // Byte-mutate ASCII/UTF-8 lossily.
                let mut mutated = rng.mutate_bytes(base.as_bytes());
                if mutated.len() > 256 {
                    mutated.truncate(256);
                }
                src = String::from_utf8_lossy(&mutated).into_owned();
            }
            _ => {
                // Synthesize random token stream.
                let n = 1 + rng.next_usize(18);
                for _ in 0..n {
                    src.push_str(hlsl_tokens[rng.next_usize(hlsl_tokens.len())]);
                    src.push(' ');
                }
            }
        }
        let target = targets[case_idx % targets.len()];
        let opts = HlslCompileOptions {
            source_name: "entry333_fuzz.hlsl",
            entry_point: "main",
            target,
            defines: &[],
            flags: 0,
        };
        if let Ok(dxbc) = compile_hlsl_to_dxbc(&src, &opts) {
            hlsl_compiled += 1;
            let _ = parse_dxbc_container(&dxbc);
        }
    }

    // Ensure at least some seeds survived intact or semi-intact as sanity check.
    assert!(
        valid_dxil_spirv + valid_dxbc_spirv + hlsl_compiled >= 1,
        "expected fuzz harness to accept at least one mutated valid seed"
    );
}
