//! Unit tests for Entry #967 generic `"ALR2"` (AnotherLayer RDNA2) shader bytecode support
//! across `decode_shader_bytecode_or_dxbc`, `CreateComputePipelineState`,
//! `CreateGraphicsPipelineState`, and `ID3D12Device2::CreatePipelineState`.

use super::*;
use al_shader::{
    build_rdna2_3d_fragment_program, build_rdna2_3d_vertex_program,
    build_rdna2_compute_alu_program, validate_spirv, Rdna2Encoder, EXEC_MODEL_FRAGMENT,
    EXEC_MODEL_GL_COMPUTE, EXEC_MODEL_VERTEX, SPIRV_MAGIC, SPIRV_VERSION_1_5,
};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn make_alr2_test_bridge() -> Arc<D3D12ComBridge> {
    let sim =
        crate::SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let rec = FlightRecorder::new(al_core::ProvenanceMetadata::new(
        "entry967-alr2-test",
        "AnotherLayer",
        "0.1.0",
        al_core::HostCpuFeatures::default(),
        false,
        al_core::RunKind::SyntheticUnitHarness,
    ));
    D3D12ComBridge::new(caps, budget, None, None, rec).expect("synthetic D3D12ComBridge")
}

fn encode_alr2_blob(
    version: u32,
    stage: u32,
    wave_mode: u32,
    wg: [u32; 3],
    flags: u32,
    rdna2_words: &[u32],
) -> Vec<u8> {
    let payload_len = (rdna2_words.len() * 4) as u32;
    let mut out = Vec::with_capacity(ALR2_HEADER_BYTES + rdna2_words.len() * 4);
    out.extend_from_slice(&ALR2_MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&stage.to_le_bytes());
    out.extend_from_slice(&wave_mode.to_le_bytes());
    out.extend_from_slice(&wg[0].to_le_bytes());
    out.extend_from_slice(&wg[1].to_le_bytes());
    out.extend_from_slice(&wg[2].to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    for &w in rdna2_words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn unique_temp_cache_dir(tag: &str) -> PathBuf {
    let seq = TEMP_DIR_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("al_entry967_{tag}_{pid}_{seq}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp cache dir");
    dir
}

#[test]
fn alr2_rejects_malformed_headers_and_payloads_with_e_invalidarg() {
    let bridge = make_alr2_test_bridge();
    let tiny_cs = build_rdna2_compute_alu_program();

    // 1. Truncated header (< 36 bytes)
    let short_hdr = b"ALR2\x01\x00\x00\x00".to_vec();
    let res = decode_shader_bytecode_or_dxbc(
        &bridge,
        "alr2_short",
        0,
        short_hdr.as_ptr() as usize as u64,
        short_hdr.len() as u64,
    );
    assert_eq!(res.unwrap_err(), E_INVALIDARG);

    // 2. Unsupported version
    let bad_ver = encode_alr2_blob(2, ALR2_STAGE_CS, ALR2_WAVE_AUTO, [64, 1, 1], 0, &tiny_cs);
    assert_eq!(
        decode_shader_bytecode_or_dxbc(
            &bridge,
            "alr2_bad_ver",
            0,
            bad_ver.as_ptr() as usize as u64,
            bad_ver.len() as u64,
        )
        .unwrap_err(),
        E_INVALIDARG
    );

    // 3. Invalid stage (> 7)
    let bad_stage = encode_alr2_blob(ALR2_VERSION, 8, ALR2_WAVE_AUTO, [64, 1, 1], 0, &tiny_cs);
    assert_eq!(
        decode_shader_bytecode_or_dxbc(
            &bridge,
            "alr2_bad_stage",
            0,
            bad_stage.as_ptr() as usize as u64,
            bad_stage.len() as u64,
        )
        .unwrap_err(),
        E_INVALIDARG
    );

    // 4. Invalid wave_mode (not 0, 32, or 64)
    let bad_wave = encode_alr2_blob(ALR2_VERSION, ALR2_STAGE_CS, 16, [64, 1, 1], 0, &tiny_cs);
    assert_eq!(
        decode_shader_bytecode_or_dxbc(
            &bridge,
            "alr2_bad_wave",
            0,
            bad_wave.as_ptr() as usize as u64,
            bad_wave.len() as u64,
        )
        .unwrap_err(),
        E_INVALIDARG
    );

    // 5. Non-zero reserved flags
    let bad_flags = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_CS,
        ALR2_WAVE_32,
        [64, 1, 1],
        1,
        &tiny_cs,
    );
    assert_eq!(
        decode_shader_bytecode_or_dxbc(
            &bridge,
            "alr2_bad_flags",
            0,
            bad_flags.as_ptr() as usize as u64,
            bad_flags.len() as u64,
        )
        .unwrap_err(),
        E_INVALIDARG
    );

    // 6. Zero payload length
    let zero_payload = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_CS,
        ALR2_WAVE_32,
        [64, 1, 1],
        0,
        &[],
    );
    assert_eq!(
        decode_shader_bytecode_or_dxbc(
            &bridge,
            "alr2_zero_payload",
            0,
            zero_payload.as_ptr() as usize as u64,
            zero_payload.len() as u64,
        )
        .unwrap_err(),
        E_INVALIDARG
    );

    // 7. Unaligned rdna2_byte_len (not multiple of 4)
    let mut unaligned = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_CS,
        ALR2_WAVE_32,
        [64, 1, 1],
        0,
        &tiny_cs,
    );
    unaligned[32..36].copy_from_slice(&6u32.to_le_bytes());
    assert_eq!(
        decode_shader_bytecode_or_dxbc(
            &bridge,
            "alr2_unaligned",
            0,
            unaligned.as_ptr() as usize as u64,
            unaligned.len() as u64,
        )
        .unwrap_err(),
        E_INVALIDARG
    );

    // 8. Truncated payload (declared rdna2_byte_len > remaining bytes)
    let mut truncated = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_CS,
        ALR2_WAVE_32,
        [64, 1, 1],
        0,
        &tiny_cs,
    );
    truncated.truncate(truncated.len() - 4);
    assert_eq!(
        decode_shader_bytecode_or_dxbc(
            &bridge,
            "alr2_truncated",
            0,
            truncated.as_ptr() as usize as u64,
            truncated.len() as u64,
        )
        .unwrap_err(),
        E_INVALIDARG
    );

    // 9. Oversized (> 16 MiB)
    let valid_hdr = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_CS,
        ALR2_WAVE_32,
        [64, 1, 1],
        0,
        &tiny_cs,
    );
    assert_eq!(
        decode_shader_bytecode_or_dxbc(
            &bridge,
            "alr2_oversized",
            0,
            valid_hdr.as_ptr() as usize as u64,
            (MAX_ALR2_BYTECODE_BYTES as u64) + 4,
        )
        .unwrap_err(),
        E_INVALIDARG
    );

    // 10. Truncated 64-bit RDNA2 instruction (VOP3 missing second word)
    let corrupt_isa = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_CS,
        ALR2_WAVE_32,
        [64, 1, 1],
        0,
        &[0b110101 << 26],
    );
    assert_eq!(
        decode_shader_bytecode_or_dxbc(
            &bridge,
            "alr2_corrupt_isa",
            0,
            corrupt_isa.as_ptr() as usize as u64,
            corrupt_isa.len() as u64,
        )
        .unwrap_err(),
        E_INVALIDARG
    );
}

#[test]
fn alr2_compute_vs_ps_roundtrip_and_cache_hits_in_memory_and_alsc_disk() {
    let cache_dir = unique_temp_cache_dir("roundtrip");
    let disk_cache = Arc::new(LocalShaderCache::new(&cache_dir).expect("LocalShaderCache"));

    let bridge1 = make_alr2_test_bridge();
    bridge1.attach_shader_cache(Arc::clone(&disk_cache));

    // Real RDNA2 compute shader with trailing 0x0000_0000 and s_code_end padding after s_endpgm.
    let mut cs_words = build_rdna2_compute_alu_program();
    cs_words.push(0xBF9F_0000); // s_code_end
    cs_words.push(0x0000_0000); // zero padding
    let cs_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_CS,
        ALR2_WAVE_32,
        [64, 1, 1],
        0,
        &cs_words,
    );

    // First decode: miss -> compile -> stored in mem + ALSC v2 disk cache.
    let cs_info_1 = decode_shader_bytecode_or_dxbc(
        &bridge1,
        "alr2_cs_test",
        0,
        cs_blob.as_ptr() as usize as u64,
        cs_blob.len() as u64,
    )
    .expect("valid ALR2 CS")
    .expect("decoded CS SPIR-V");
    assert_eq!(cs_info_1.words[0], SPIRV_MAGIC);
    let cs_val = validate_spirv(&cs_info_1.words).expect("valid SPIR-V 1.5 CS");
    assert_eq!(cs_val.version, SPIRV_VERSION_1_5);
    assert_eq!(cs_val.execution_model, EXEC_MODEL_GL_COMPUTE);
    assert_eq!(bridge1.stats().alr2_shaders_lowered, 1);
    assert_eq!(bridge1.stats().alr2_cache_misses, 1);
    assert_eq!(bridge1.stats().alr2_cache_hits, 0);

    // Second decode on same bridge: instantaneous in-memory cache hit.
    let cs_info_2 = decode_shader_bytecode_or_dxbc(
        &bridge1,
        "alr2_cs_test",
        0,
        cs_blob.as_ptr() as usize as u64,
        cs_blob.len() as u64,
    )
    .expect("cached ALR2 CS")
    .expect("decoded CS SPIR-V");
    assert_eq!(cs_info_1.words, cs_info_2.words);
    assert_eq!(bridge1.stats().alr2_shaders_lowered, 2);
    assert_eq!(bridge1.stats().alr2_cache_hits, 1);
    assert_eq!(bridge1.stats().alr2_cache_misses, 1);

    // Fresh bridge sharing the same ALSC v2 disk cache: disk cache hit!
    let bridge2 = make_alr2_test_bridge();
    bridge2.attach_shader_cache(Arc::clone(&disk_cache));
    let cs_info_3 = decode_shader_bytecode_or_dxbc(
        &bridge2,
        "alr2_cs_test",
        0,
        cs_blob.as_ptr() as usize as u64,
        cs_blob.len() as u64,
    )
    .expect("disk-cached ALR2 CS")
    .expect("decoded CS SPIR-V");
    assert_eq!(cs_info_1.words, cs_info_3.words);
    assert_eq!(bridge2.stats().alr2_shaders_lowered, 1);
    assert_eq!(bridge2.stats().alr2_cache_hits, 1);
    assert_eq!(bridge2.stats().alr2_cache_misses, 0);

    // Real RDNA2 VS + PS round-trip (Wave64 mode).
    let vs_words = build_rdna2_3d_vertex_program();
    let vs_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_VS,
        ALR2_WAVE_64,
        [1, 1, 1],
        0,
        &vs_words,
    );
    let vs_info = decode_shader_bytecode_or_dxbc(
        &bridge1,
        "alr2_vs_test",
        0,
        vs_blob.as_ptr() as usize as u64,
        vs_blob.len() as u64,
    )
    .expect("valid ALR2 VS")
    .expect("decoded VS SPIR-V");
    assert_eq!(vs_info.words[0], SPIRV_MAGIC);
    let vs_val = validate_spirv(&vs_info.words).expect("valid VS SPIR-V");
    assert_eq!(vs_val.version, SPIRV_VERSION_1_5);
    assert_eq!(vs_val.execution_model, EXEC_MODEL_VERTEX);

    let ps_words = build_rdna2_3d_fragment_program();
    let ps_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_PS,
        ALR2_WAVE_AUTO,
        [1, 1, 1],
        0,
        &ps_words,
    );
    let ps_info = decode_shader_bytecode_or_dxbc(
        &bridge1,
        "alr2_ps_test",
        0,
        ps_blob.as_ptr() as usize as u64,
        ps_blob.len() as u64,
    )
    .expect("valid ALR2 PS")
    .expect("decoded PS SPIR-V");
    assert_eq!(ps_info.words[0], SPIRV_MAGIC);
    let ps_val = validate_spirv(&ps_info.words).expect("valid PS SPIR-V");
    assert_eq!(ps_val.version, SPIRV_VERSION_1_5);
    assert_eq!(ps_val.execution_model, EXEC_MODEL_FRAGMENT);

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn alr2_pso_creation_paths_compute_graphics_and_stream_with_root_sig() {
    let bridge = make_alr2_test_bridge();
    let dev = bridge.alloc_com(ComObjectKind::D3d12Device, 1);

    // Register a parsed root signature with 1 SRV (t0) and 1 UAV (u0) to verify binding wiring.
    let rs_id = {
        let mut st = bridge.state.lock().unwrap();
        let id = st.next_id;
        st.next_id += 1;
        st.parsed_root_sigs.insert(
            id,
            ParsedRootSignature {
                params: vec![
                    ParsedRootParam::Descriptor {
                        kind: 3, // SRV
                        shader_reg: 0,
                        reg_space: 0,
                        visibility: 0,
                    },
                    ParsedRootParam::Descriptor {
                        kind: 4, // UAV
                        shader_reg: 0,
                        reg_space: 0,
                        visibility: 0,
                    },
                ],
                static_samplers: Vec::new(),
            },
        );
        id
    };
    let rs_com = bridge.alloc_com(ComObjectKind::D3d12RootSignature, rs_id);

    // 1. CreateComputePipelineState with valid ALR2 CS + root signature.
    let mut enc = Rdna2Encoder::new();
    enc.s_endpgm();
    let minimal_cs = enc.finish();
    let cs_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_CS,
        ALR2_WAVE_32,
        [8, 8, 1],
        0,
        &minimal_cs,
    );

    let mut cmp_desc = [0u8; 56];
    cmp_desc[0..8].copy_from_slice(&(rs_com as usize as u64).to_le_bytes());
    cmp_desc[8..16].copy_from_slice(&(cs_blob.as_ptr() as usize as u64).to_le_bytes());
    cmp_desc[16..24].copy_from_slice(&(cs_blob.len() as u64).to_le_bytes());

    let mut pso_cs: *mut GuestComObject = ptr::null_mut();
    let hr = unsafe {
        d3d12_dev_create_compute_pso_impl(
            dev,
            cmp_desc.as_ptr().cast::<c_void>(),
            ptr::null(),
            &mut pso_cs,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!pso_cs.is_null());
    {
        let pso_id = unsafe { (*pso_cs).id };
        let st = bridge.state.lock().unwrap();
        let entry = st.psos.get(&pso_id).expect("compute PSO entry");
        assert!(entry.is_compute);
        assert!(entry.cs_spirv.as_ref().is_some_and(|w| w[0] == SPIRV_MAGIC));
        assert_eq!(entry.bindings.len(), 2);
    }

    // 2. CreateComputePipelineState rejects malformed ALR2 with E_INVALIDARG.
    let bad_alr2 = b"ALR2\x99\x00\x00\x00".to_vec();
    cmp_desc[8..16].copy_from_slice(&(bad_alr2.as_ptr() as usize as u64).to_le_bytes());
    cmp_desc[16..24].copy_from_slice(&(bad_alr2.len() as u64).to_le_bytes());
    let mut pso_bad: *mut GuestComObject = ptr::null_mut();
    let hr_bad = unsafe {
        d3d12_dev_create_compute_pso_impl(
            dev,
            cmp_desc.as_ptr().cast::<c_void>(),
            ptr::null(),
            &mut pso_bad,
        )
    };
    assert_eq!(hr_bad, E_INVALIDARG);
    assert!(pso_bad.is_null());

    // 3. CreateGraphicsPipelineState with valid ALR2 VS + PS.
    let vs_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_VS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &build_rdna2_3d_vertex_program(),
    );
    let ps_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_PS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &build_rdna2_3d_fragment_program(),
    );
    let mut gfx_desc: D3d12GraphicsPipelineStateDesc = unsafe { std::mem::zeroed() };
    gfx_desc.p_root_signature = rs_com;
    gfx_desc.vs = D3d12ShaderBytecode {
        p_shader_bytecode: vs_blob.as_ptr() as usize as u64,
        bytecode_length: vs_blob.len() as u64,
    };
    gfx_desc.ps = D3d12ShaderBytecode {
        p_shader_bytecode: ps_blob.as_ptr() as usize as u64,
        bytecode_length: ps_blob.len() as u64,
    };
    gfx_desc.num_render_targets = 1;
    gfx_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    gfx_desc.sample_desc.count = 1;

    let mut pso_gfx: *mut GuestComObject = ptr::null_mut();
    let hr_gfx =
        unsafe { d3d12_dev_create_graphics_pso_impl(dev, &gfx_desc, ptr::null(), &mut pso_gfx) };
    assert_eq!(hr_gfx, S_OK);
    assert!(!pso_gfx.is_null());
    {
        let pso_id = unsafe { (*pso_gfx).id };
        let st = bridge.state.lock().unwrap();
        let entry = st.psos.get(&pso_id).expect("graphics PSO entry");
        assert!(!entry.is_compute);
        assert!(entry.vs_spirv.as_ref().is_some_and(|w| w[0] == SPIRV_MAGIC));
        assert!(entry.ps_spirv.as_ref().is_some_and(|w| w[0] == SPIRV_MAGIC));
    }

    // 4. ID3D12Device2::CreatePipelineState stream with valid ALR2 CS.
    // D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS = 6 (aligned to 8 bytes -> 8-byte type + 16-byte bytecode).
    let mut stream_buf = Vec::<u8>::new();
    stream_buf.extend_from_slice(&6u64.to_le_bytes());
    stream_buf.extend_from_slice(&(cs_blob.as_ptr() as usize as u64).to_le_bytes());
    stream_buf.extend_from_slice(&(cs_blob.len() as u64).to_le_bytes());
    let stream_desc = D3d12PipelineStateStreamDesc {
        size_in_bytes: stream_buf.len(),
        p_pipeline_state_subobject_stream: stream_buf.as_ptr() as usize as u64,
    };
    let mut pso_stream: *mut GuestComObject = ptr::null_mut();
    let hr_stream = unsafe {
        d3d12_dev2_create_pipeline_state_impl(dev, &stream_desc, ptr::null(), &mut pso_stream)
    };
    assert_eq!(hr_stream, S_OK);
    assert!(!pso_stream.is_null());
    {
        let pso_id = unsafe { (*pso_stream).id };
        let st = bridge.state.lock().unwrap();
        let entry = st.psos.get(&pso_id).expect("stream PSO entry");
        assert!(entry.is_compute);
        assert!(entry.cs_spirv.as_ref().is_some_and(|w| w[0] == SPIRV_MAGIC));
    }

    // Release COM objects cleanly (0 leaks).
    unsafe {
        raw_iunknown_release(pso_stream as usize);
        raw_iunknown_release(pso_gfx as usize);
        raw_iunknown_release(pso_cs as usize);
        raw_iunknown_release(rs_com as usize);
        raw_iunknown_release(dev as usize);
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn alr2_infer_missing_bindings_handles_storage_images_and_dynamic_ubo_size() {
    use al_shader::{Rdna2Encoder, Rdna2Operand};

    let mut enc = Rdna2Encoder::new();
    // s[0:3] (slot 0): SMEM s_buffer_load_dwordx16 at offset 320 -> vec4_index 20..23 -> vec4_count >= 24.
    enc.s_buffer_load_dwordx16(16, 0, 320);
    // s[4:7] (slot 1): MIMG image_load -> StorageImage2d.
    enc.image_load(4, 0, 4, 0xF);
    // s[8:11] (slot 2): MIMG image_store -> StorageImage2d.
    enc.v_add_f32(4, Rdna2Operand::Vgpr(4), 5);
    enc.image_store(4, 0, 8, 0xF);
    enc.s_endpgm();

    let words = enc.finish();
    let mut bindings = Vec::new();
    infer_missing_rdna2_bindings(&words, &mut bindings)
        .expect("infer_missing_rdna2_bindings succeeds");
    assert_eq!(bindings.len(), 3);
    assert_eq!(
        bindings[0].kind,
        BindingKind::UniformBuffer { vec4_count: 24 }
    );
    assert_eq!(bindings[1].kind, BindingKind::StorageImage2d);
    assert_eq!(bindings[2].kind, BindingKind::StorageImage2d);
    // Verify no duplicate binding numbers.
    let unique: std::collections::BTreeSet<u32> = bindings.iter().map(|b| b.binding).collect();
    assert_eq!(unique.len(), bindings.len());
}

#[test]
fn alr2_roundtrip_cs_storage_image_and_vs_mubuf_x2_x3_with_large_smem() {
    use al_shader::{Rdna2Encoder, Rdna2Operand};

    let bridge = make_alr2_test_bridge();
    let dev = bridge.alloc_com(ComObjectKind::D3d12Device, 1);

    // 1. Compute shader using image_load + image_store + s_buffer_load_dwordx16 (no root sig).
    let mut cs_enc = Rdna2Encoder::new();
    cs_enc.s_buffer_load_dwordx16(16, 0, 320);
    cs_enc.image_load(4, 0, 4, 0xF);
    cs_enc.v_add_f32(4, Rdna2Operand::Sgpr(31), 4);
    cs_enc.image_store(4, 0, 8, 0xF);
    cs_enc.s_endpgm();
    let cs_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_CS,
        ALR2_WAVE_64,
        [8, 8, 1],
        0,
        &cs_enc.finish(),
    );
    let mut cs_desc = [0u64; 7];
    cs_desc[0] = 0; // null root signature (pure ISA binding inference)
    cs_desc[1] = cs_blob.as_ptr() as usize as u64;
    cs_desc[2] = cs_blob.len() as u64;
    let mut pso_cs: *mut GuestComObject = ptr::null_mut();
    let hr_cs = unsafe {
        d3d12_dev_create_compute_pso_impl(
            dev,
            cs_desc.as_ptr().cast::<c_void>(),
            ptr::null(),
            &mut pso_cs,
        )
    };
    assert_eq!(hr_cs, S_OK);
    assert!(!pso_cs.is_null());
    {
        let pso_id = unsafe { (*pso_cs).id };
        let st = bridge.state.lock().unwrap();
        let entry = st.psos.get(&pso_id).expect("CS PSO entry");
        assert!(entry.cs_spirv.as_ref().is_some_and(|w| w[0] == SPIRV_MAGIC));
    }

    // 2. Vertex shader using buffer_load_dwordx2 (0x0D), buffer_load_dwordx3 (0x0F),
    //    and s_buffer_load_dwordx16 (0x0C) paired with a simple PS.
    let mut vs_enc = Rdna2Encoder::new();
    vs_enc.s_buffer_load_dwordx16(16, 0, 256);
    vs_enc.buffer_load_dwordx2(2, 0, 4, 0);
    vs_enc.buffer_load_dwordx3(4, 0, 4, 8);
    vs_enc.v_add_f32(4, Rdna2Operand::Sgpr(16), 4);
    vs_enc.v_add_f32(5, Rdna2Operand::Sgpr(17), 5);
    vs_enc.exp(12, 0xF, false, true, [4, 5, 6, 3]);
    vs_enc.s_endpgm();
    let vs_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_VS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &vs_enc.finish(),
    );
    let ps_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_PS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &build_rdna2_3d_fragment_program(),
    );
    let mut gfx_desc: D3d12GraphicsPipelineStateDesc = unsafe { std::mem::zeroed() };
    gfx_desc.vs = D3d12ShaderBytecode {
        p_shader_bytecode: vs_blob.as_ptr() as usize as u64,
        bytecode_length: vs_blob.len() as u64,
    };
    gfx_desc.ps = D3d12ShaderBytecode {
        p_shader_bytecode: ps_blob.as_ptr() as usize as u64,
        bytecode_length: ps_blob.len() as u64,
    };
    gfx_desc.num_render_targets = 1;
    gfx_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    gfx_desc.sample_desc.count = 1;

    let mut pso_gfx: *mut GuestComObject = ptr::null_mut();
    let hr_gfx =
        unsafe { d3d12_dev_create_graphics_pso_impl(dev, &gfx_desc, ptr::null(), &mut pso_gfx) };
    assert_eq!(hr_gfx, S_OK);
    assert!(!pso_gfx.is_null());
    {
        let pso_id = unsafe { (*pso_gfx).id };
        let st = bridge.state.lock().unwrap();
        let entry = st.psos.get(&pso_id).expect("GFX PSO entry");
        assert!(entry.vs_spirv.as_ref().is_some_and(|w| w[0] == SPIRV_MAGIC));
        assert!(entry.ps_spirv.as_ref().is_some_and(|w| w[0] == SPIRV_MAGIC));
    }

    unsafe {
        raw_iunknown_release(pso_gfx as usize);
        raw_iunknown_release(pso_cs as usize);
        raw_iunknown_release(dev as usize);
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn alr2_roundtrip_large_sgpr_smem_mimg_null_root_sig_and_reused_sgpr_quad() {
    use al_shader::{Rdna2Encoder, Rdna2Operand};

    let bridge = make_alr2_test_bridge();
    let dev = bridge.alloc_com(ComObjectKind::D3d12Device, 1);

    // 1. Large-SGPR-number (s[88:91] / s[84:87] / s[92:95]) SMEM + MIMG compute shader
    //    with null root signature (pure ISA binding inference).
    let mut hi_enc = Rdna2Encoder::new();
    hi_enc.s_buffer_load_dwordx16(16, 88, 128);
    hi_enc.image_load(4, 0, 88, 0xF);
    hi_enc.v_add_f32(4, Rdna2Operand::Sgpr(16), 4);
    hi_enc.image_store(4, 0, 92, 0xF);
    hi_enc.s_endpgm();
    let hi_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_CS,
        ALR2_WAVE_64,
        [8, 8, 1],
        0,
        &hi_enc.finish(),
    );
    let mut hi_desc = [0u64; 7];
    hi_desc[0] = 0; // null root signature
    hi_desc[1] = hi_blob.as_ptr() as usize as u64;
    hi_desc[2] = hi_blob.len() as u64;
    let mut pso_hi: *mut GuestComObject = ptr::null_mut();
    let hr_hi = unsafe {
        d3d12_dev_create_compute_pso_impl(
            dev,
            hi_desc.as_ptr().cast::<c_void>(),
            ptr::null(),
            &mut pso_hi,
        )
    };
    assert_eq!(hr_hi, S_OK);
    assert!(!pso_hi.is_null());
    {
        let pso_id = unsafe { (*pso_hi).id };
        let st = bridge.state.lock().unwrap();
        let entry = st.psos.get(&pso_id).expect("high-SGPR CS PSO entry");
        assert!(entry.cs_spirv.as_ref().is_some_and(|w| w[0] == SPIRV_MAGIC));
    }

    // 2. Compute shader reusing s[4:7] (slot 1) and s[16:19] (slot 4) across phases for
    //    both StorageImage2d (image_load / image_store) and SMEM / MUBUF buffers.
    let mut reuse_enc = Rdna2Encoder::new();
    reuse_enc.s_buffer_load_dwordx16(16, 4, 64);
    reuse_enc.buffer_load_dword(2, 0, 4, 0);
    reuse_enc.image_load(4, 0, 4, 0xF);
    reuse_enc.v_add_f32(4, Rdna2Operand::Sgpr(16), 4);
    reuse_enc.v_add_f32(4, Rdna2Operand::Vgpr(2), 4);
    reuse_enc.image_store(4, 0, 16, 0xF);
    reuse_enc.s_buffer_load_dwordx4(20, 16, 0);
    reuse_enc.s_endpgm();
    let reuse_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_CS,
        ALR2_WAVE_64,
        [8, 8, 1],
        0,
        &reuse_enc.finish(),
    );

    // 2a. Null root signature.
    let mut reuse_null_desc = [0u64; 7];
    reuse_null_desc[0] = 0;
    reuse_null_desc[1] = reuse_blob.as_ptr() as usize as u64;
    reuse_null_desc[2] = reuse_blob.len() as u64;
    let mut pso_reuse_null: *mut GuestComObject = ptr::null_mut();
    let hr_reuse_null = unsafe {
        d3d12_dev_create_compute_pso_impl(
            dev,
            reuse_null_desc.as_ptr().cast::<c_void>(),
            ptr::null(),
            &mut pso_reuse_null,
        )
    };
    assert_eq!(hr_reuse_null, S_OK);
    assert!(!pso_reuse_null.is_null());

    // 2b. Explicit root signature with CBVs, SRVs, UAVs, and a static sampler.
    let rs = bridge.alloc_com(ComObjectKind::D3d12RootSignature, 1);
    let rs_id = unsafe { (*rs).id };
    {
        let mut st = bridge.state.lock().unwrap();
        st.parsed_root_sigs.insert(
            rs_id,
            ParsedRootSignature {
                params: vec![
                    ParsedRootParam::Descriptor {
                        kind: 2, // CBV b0
                        shader_reg: 0,
                        reg_space: 0,
                        visibility: 0,
                    },
                    ParsedRootParam::Descriptor {
                        kind: 3, // SRV t0
                        shader_reg: 0,
                        reg_space: 0,
                        visibility: 0,
                    },
                    ParsedRootParam::Descriptor {
                        kind: 4, // UAV u0
                        shader_reg: 0,
                        reg_space: 0,
                        visibility: 0,
                    },
                    ParsedRootParam::Descriptor {
                        kind: 4, // UAV u1
                        shader_reg: 1,
                        reg_space: 0,
                        visibility: 0,
                    },
                ],
                static_samplers: vec![ParsedStaticSampler {
                    shader_reg: 0,
                    reg_space: 0,
                    filter: 0,
                    address_u: 1,
                    address_v: 1,
                    address_w: 1,
                    mip_lod_bias: 0.0,
                    max_anisotropy: 1,
                    comparison_func: 1,
                    border_color: 0,
                    min_lod: 0.0,
                    max_lod: f32::MAX,
                }],
            },
        );
    }
    let mut reuse_rs_desc = [0u64; 7];
    reuse_rs_desc[0] = rs as usize as u64;
    reuse_rs_desc[1] = reuse_blob.as_ptr() as usize as u64;
    reuse_rs_desc[2] = reuse_blob.len() as u64;
    let mut pso_reuse_rs: *mut GuestComObject = ptr::null_mut();
    let hr_reuse_rs = unsafe {
        d3d12_dev_create_compute_pso_impl(
            dev,
            reuse_rs_desc.as_ptr().cast::<c_void>(),
            ptr::null(),
            &mut pso_reuse_rs,
        )
    };
    assert_eq!(hr_reuse_rs, S_OK);
    assert!(!pso_reuse_rs.is_null());
    {
        let pso_id = unsafe { (*pso_reuse_rs).id };
        let st = bridge.state.lock().unwrap();
        let entry = st.psos.get(&pso_id).expect("reused-SGPR RS CS PSO entry");
        assert!(entry.cs_spirv.as_ref().is_some_and(|w| w[0] == SPIRV_MAGIC));
    }

    unsafe {
        raw_iunknown_release(pso_reuse_rs as usize);
        raw_iunknown_release(pso_reuse_null as usize);
        raw_iunknown_release(pso_hi as usize);
        raw_iunknown_release(rs as usize);
        raw_iunknown_release(dev as usize);
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn alr2_compute_shader_with_nested_shared_merge_branches_validates() {
    use al_shader::Rdna2Operand;
    let bridge = make_alr2_test_bridge();
    let dev = bridge.alloc_com(ComObjectKind::D3d12Device, 1);

    // Wave64 compute shader with nested SCC/VCC guards and an if/else-if/else cascade
    // all converging on the same epilogue block (exercising unique OpSelectionMerge
    // trampoline insertion and OpPhi predecessor consistency).
    let mut enc = Rdna2Encoder::new();
    enc.buffer_load_dword(1, 0, 0, 0);
    enc.v_mov_b32(2, Rdna2Operand::InlineFloatBits(0x3F80_0000));
    enc.s_cmp_eq_i32(Rdna2Operand::Sgpr(0), Rdna2Operand::InlineInt(0));
    let br_early = enc.s_cbranch_scc1(0);
    enc.v_cmp_gt_f32(Rdna2Operand::InlineFloatBits(0), 1);
    let br_vcc = enc.s_cbranch_vccz(0);
    enc.v_add_f32(2, Rdna2Operand::Vgpr(2), 1);
    enc.s_cmp_eq_i32(Rdna2Operand::Sgpr(0), Rdna2Operand::InlineInt(2));
    let br_inner = enc.s_cbranch_scc0(0);
    enc.v_mul_f32(2, Rdna2Operand::Vgpr(2), 1);
    let epilogue = enc.current_word_offset();
    enc.patch_sopp_branch(br_early, epilogue);
    enc.patch_sopp_branch(br_vcc, epilogue);
    enc.patch_sopp_branch(br_inner, epilogue);
    enc.buffer_store_dword(2, 0, 4, 0);
    enc.s_endpgm();

    let blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_CS,
        ALR2_WAVE_64,
        [64, 1, 1],
        0,
        &enc.finish(),
    );

    // 1. Null root signature path.
    let mut desc_null = [0u64; 7];
    desc_null[0] = 0;
    desc_null[1] = blob.as_ptr() as usize as u64;
    desc_null[2] = blob.len() as u64;
    let mut pso_null: *mut GuestComObject = ptr::null_mut();
    let hr_null = unsafe {
        d3d12_dev_create_compute_pso_impl(
            dev,
            desc_null.as_ptr().cast::<c_void>(),
            ptr::null(),
            &mut pso_null,
        )
    };
    assert_eq!(hr_null, S_OK);
    assert!(!pso_null.is_null());
    {
        let pso_id = unsafe { (*pso_null).id };
        let st = bridge.state.lock().unwrap();
        let entry = st.psos.get(&pso_id).expect("shared-merge CS PSO entry");
        let words = entry.cs_spirv.as_ref().expect("compiled CS SPIR-V");
        assert_eq!(words[0], SPIRV_MAGIC);
        assert_eq!(words[1], SPIRV_VERSION_1_5);
        let rep = validate_spirv(words).expect("SPIR-V validates with unique merge targets");
        assert_eq!(rep.execution_model, EXEC_MODEL_GL_COMPUTE);
        assert!(rep.selection_merge_count >= 3);
    }

    // 2. Explicit root signature path.
    let rs = bridge.alloc_com(ComObjectKind::D3d12RootSignature, 1);
    let rs_id = unsafe { (*rs).id };
    {
        let mut st = bridge.state.lock().unwrap();
        st.parsed_root_sigs.insert(
            rs_id,
            ParsedRootSignature {
                params: vec![
                    ParsedRootParam::Descriptor {
                        kind: 3, // SRV t0
                        shader_reg: 0,
                        reg_space: 0,
                        visibility: 0,
                    },
                    ParsedRootParam::Descriptor {
                        kind: 4, // UAV u0
                        shader_reg: 0,
                        reg_space: 0,
                        visibility: 0,
                    },
                ],
                static_samplers: Vec::new(),
            },
        );
    }
    let mut desc_rs = [0u64; 7];
    desc_rs[0] = rs as usize as u64;
    desc_rs[1] = blob.as_ptr() as usize as u64;
    desc_rs[2] = blob.len() as u64;
    let mut pso_rs: *mut GuestComObject = ptr::null_mut();
    let hr_rs = unsafe {
        d3d12_dev_create_compute_pso_impl(
            dev,
            desc_rs.as_ptr().cast::<c_void>(),
            ptr::null(),
            &mut pso_rs,
        )
    };
    assert_eq!(hr_rs, S_OK);
    assert!(!pso_rs.is_null());
    {
        let pso_id = unsafe { (*pso_rs).id };
        let st = bridge.state.lock().unwrap();
        let entry = st.psos.get(&pso_id).expect("shared-merge RS CS PSO entry");
        let words = entry.cs_spirv.as_ref().expect("compiled CS SPIR-V");
        let rep = validate_spirv(words).expect("SPIR-V validates with explicit root signature");
        assert_eq!(rep.execution_model, EXEC_MODEL_GL_COMPUTE);
        assert!(rep.selection_merge_count >= 3);
    }

    unsafe {
        raw_iunknown_release(pso_rs as usize);
        raw_iunknown_release(pso_null as usize);
        raw_iunknown_release(rs as usize);
        raw_iunknown_release(dev as usize);
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn alr2_vs_vertex_fetch_binds_active_vb0_and_smem_table_syncs_decoded_bindings() {
    use al_shader::Rdna2Operand;
    let bridge = make_alr2_test_bridge();
    let dev = bridge.alloc_com(ComObjectKind::D3d12Device, 1);
    let rs = bridge.alloc_com(ComObjectKind::D3d12RootSignature, 1);
    let rs_id = unsafe { (*rs).id };
    {
        let mut st = bridge.state.lock().unwrap();
        st.parsed_root_sigs.insert(
            rs_id,
            ParsedRootSignature {
                params: vec![
                    ParsedRootParam::DescriptorTable {
                        ranges: vec![
                            ParsedDescriptorRange {
                                range_type: 2, // CBV b0
                                num_descriptors: 1,
                                base_shader_reg: 0,
                                reg_space: 0,
                                offset_in_table: 0,
                            },
                            ParsedDescriptorRange {
                                range_type: 0, // SRV t0
                                num_descriptors: 1,
                                base_shader_reg: 0,
                                reg_space: 0,
                                offset_in_table: 1,
                            },
                            ParsedDescriptorRange {
                                range_type: 1, // UAV u0
                                num_descriptors: 1,
                                base_shader_reg: 0,
                                reg_space: 0,
                                offset_in_table: 2,
                            },
                        ],
                        visibility: 0,
                    },
                    ParsedRootParam::DescriptorTable {
                        ranges: vec![ParsedDescriptorRange {
                            range_type: 3, // Sampler s0
                            num_descriptors: 1,
                            base_shader_reg: 0,
                            reg_space: 0,
                            offset_in_table: 0,
                        }],
                        visibility: 0,
                    },
                ],
                static_samplers: Vec::new(),
            },
        );
    }

    // 1. Vertex-fetch ALR2 VS loading vertex data from s[8:11] indexed by v0.
    let mut vs_enc = Rdna2Encoder::new();
    vs_enc.s_load_dwordx4(8, 8, 0);
    vs_enc.buffer_load_dwordx4(1, 0, 8, 0);
    vs_enc.buffer_load_dwordx2(5, 0, 8, 16);
    vs_enc.exp(12, 0xF, false, false, [1, 2, 3, 4]);
    vs_enc.exp(32, 0x3, false, true, [5, 6, 0, 0]);
    vs_enc.s_endpgm();
    let vs_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_VS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &vs_enc.finish(),
    );

    // 2. Fragment ALR2 PS using SMEM descriptor-table indirection into temp SGPR quads.
    let mut ps_enc = Rdna2Encoder::new();
    ps_enc.s_load_dwordx4(12, 8, 0);
    ps_enc.s_buffer_load_dwordx4(16, 12, 0);
    ps_enc.s_load_dwordx8(20, 8, 32);
    ps_enc.s_load_dwordx4(24, 8, 0);
    ps_enc.image_sample_lz(4, 0, 20, 24, 0xF);
    ps_enc.v_add_f32(4, Rdna2Operand::Sgpr(16), 4);
    ps_enc.exp(0, 0xF, false, true, [4, 5, 6, 7]);
    ps_enc.s_endpgm();
    let ps_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_PS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &ps_enc.finish(),
    );

    let ps_decoded = decode_alr2_shader_bytecode(&bridge, "test_smem_ps", rs_id, &ps_blob)
        .expect("SMEM-indirected PS must decode");
    assert!(ps_decoded.is_alr2);
    assert!(
        ps_decoded.bindings.iter().any(|b| {
            b.spirv_binding == spirv_binding_for_srv(0) && b.kind == DxbcBindingKind::TextureSrv
        }),
        "SRV t0 must be refined to TextureSrv in DecodedShaderInfo.bindings: {:?}",
        ps_decoded.bindings
    );
    assert!(
        ps_decoded.bindings.iter().any(|b| {
            b.spirv_binding == spirv_binding_for_sampler(0) && b.kind == DxbcBindingKind::Sampler
        }),
        "Sampler s0 must be present in DecodedShaderInfo.bindings: {:?}",
        ps_decoded.bindings
    );

    // Create a graphics PSO with the ALR2 VS + PS and verify build_bound_slots_for_pso binds VB0.
    let mut gfx_desc = vec![0u8; std::mem::size_of::<D3d12GraphicsPipelineStateDesc>()];
    unsafe {
        ptr::write_unaligned(gfx_desc.as_mut_ptr().cast::<u64>(), rs as usize as u64);
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(8).cast::<u64>(),
            vs_blob.as_ptr() as usize as u64,
        );
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(16).cast::<u64>(),
            vs_blob.len() as u64,
        );
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(24).cast::<u64>(),
            ps_blob.as_ptr() as usize as u64,
        );
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(32).cast::<u64>(),
            ps_blob.len() as u64,
        );
    }
    let mut pso_gfx: *mut GuestComObject = ptr::null_mut();
    let hr_gfx = unsafe {
        d3d12_dev_create_graphics_pso_impl(
            dev,
            gfx_desc.as_ptr().cast::<D3d12GraphicsPipelineStateDesc>(),
            ptr::null(),
            &mut pso_gfx,
        )
    };
    assert_eq!(hr_gfx, S_OK);
    assert!(!pso_gfx.is_null());
    {
        let pso_id = unsafe { (*pso_gfx).id };
        let mut st = bridge.state.lock().unwrap();
        let entry = st.psos.get(&pso_id).expect("ALR2 graphics PSO entry");
        assert!(entry.vs_is_alr2);
        let vs_words = entry.vs_spirv.as_ref().expect("compiled VS SPIR-V");
        validate_spirv(vs_words).expect("VS SPIR-V validates");

        // Insert a synthetic VB0 resource and verify build_bound_slots_for_pso binds it
        // to the VS vertex-fetch StorageBuffer binding.
        let vb_rid = 777u64;
        st.resources.insert(
            vb_rid,
            ResourceEntry {
                desc: D3d12ResourceDesc {
                    dimension: 1,
                    alignment: 0,
                    width: 4096,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: 0,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    layout: 1,
                    flags: 0,
                },
                heap_kind: 2,
                host_upload_capable: true,
                dirty_from_cpu: false,
                current_state: 0,
                gpu_va: 0x0001_0000_0000,
                cpu_backing: None,
                placed_heap: None,
                vram_charged_bytes: 0,
                is_swapchain_backbuffer: false,
                resident: true,
                residency_count: 1,
                residency_priority: 0,
                is_reserved: false,
            },
        );
        let mut vb_views = BTreeMap::new();
        vb_views.insert(0u32, (vb_rid, 128u64, 24u32));
        let mut refs = Vec::new();
        let bound = build_bound_slots_for_pso(
            &st,
            pso_id,
            rs_id,
            &[],
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            Some(&vb_views),
            &mut refs,
        );
        assert!(
            bound.iter().any(|slot| {
                slot.kind == 2
                    && (slot.spirv_binding % 1000) < al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET
                    && matches!(
                        slot.payload,
                        D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: 777,
                            offset: 128,
                            size: 3968,
                        }
                    )
            }),
            "ALR2 VS vertex-fetch StorageBuffer slot must bind active_vb_views[0]: {bound:?}"
        );
        assert!(refs.contains(&vb_rid));
        st.resources.remove(&vb_rid);
    }

    // 3. Compute ALR2 CS with SMEM descriptor-table indirection into UAV StorageImage.
    let mut cs_enc = Rdna2Encoder::new();
    cs_enc.s_load_dwordx8(40, 10, 64);
    cs_enc.v_mov_b32(4, Rdna2Operand::InlineFloatBits(0x3F80_0000));
    cs_enc.image_store(4, 0, 40, 0xF);
    cs_enc.s_endpgm();
    let cs_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_CS,
        ALR2_WAVE_64,
        [8, 8, 1],
        0,
        &cs_enc.finish(),
    );
    let cs_decoded = decode_alr2_shader_bytecode(&bridge, "test_smem_cs", rs_id, &cs_blob)
        .expect("SMEM-indirected CS must decode");
    assert!(
        cs_decoded.bindings.iter().any(|b| {
            b.spirv_binding == spirv_binding_for_uav(0) && b.kind == DxbcBindingKind::StorageImage
        }),
        "UAV u0 must be refined to StorageImage in DecodedShaderInfo.bindings: {:?}",
        cs_decoded.bindings
    );

    unsafe {
        raw_iunknown_release(pso_gfx as usize);
        raw_iunknown_release(rs as usize);
        raw_iunknown_release(dev as usize);
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn alr2_runtime_vb0_stride_specialization_and_dt_fallback_past_declared_range() {
    use al_shader::Rdna2Operand;
    let bridge = make_alr2_test_bridge();
    let dev = bridge.alloc_com(ComObjectKind::D3d12Device, 1);
    let rs = bridge.alloc_com(ComObjectKind::D3d12RootSignature, 1);
    let rs_id = unsafe { (*rs).id };
    {
        // Root signature declares ONLY a single n=1 CBV range in p0 (matching a shader that
        // indexes past the declared CBV range at s8 + 0x20 for its texture SRV).
        let mut st = bridge.state.lock().unwrap();
        st.parsed_root_sigs.insert(
            rs_id,
            ParsedRootSignature {
                params: vec![ParsedRootParam::DescriptorTable {
                    ranges: vec![ParsedDescriptorRange {
                        range_type: 2, // CBV b27 space 1, n = 1
                        num_descriptors: 1,
                        base_shader_reg: 27,
                        reg_space: 1,
                        offset_in_table: 0,
                    }],
                    visibility: 0,
                }],
                static_samplers: Vec::new(),
            },
        );
    }

    // VS reads pos (+0x0, 12B) + color (+0xc, 4B 8_8_8_8_UNORM) from VB0 -> inferred stride 16B.
    let mut vs_enc = Rdna2Encoder::new();
    vs_enc.buffer_load_dwordx3(1, 0, 8, 0);
    vs_enc.mtbuf(0x3, 0x38, 4, 0, 8, 128, 12, false, true);
    vs_enc.v_mov_b32(8, Rdna2Operand::InlineFloatBits(0x3F80_0000));
    vs_enc.exp(12, 0xF, false, false, [1, 2, 3, 8]);
    vs_enc.exp(32, 0xF, false, true, [4, 5, 6, 7]);
    vs_enc.s_endpgm();
    let vs_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_VS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &vs_enc.finish(),
    );

    // PS loads texture SRV from s8 + 0x20 (desc_idx = 1, past n = 1 CBV range) and sampler from s8 + 0x0.
    let mut ps_enc = Rdna2Encoder::new();
    ps_enc.s_load_dwordx8(16, 8, 32);
    ps_enc.s_load_dwordx4(24, 8, 0);
    ps_enc.image_sample_lz(4, 0, 16, 24, 0xF);
    ps_enc.exp(0, 0xF, false, true, [4, 5, 6, 7]);
    ps_enc.s_endpgm();
    let ps_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_PS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &ps_enc.finish(),
    );

    let mut gfx_desc = vec![0u8; std::mem::size_of::<D3d12GraphicsPipelineStateDesc>()];
    unsafe {
        ptr::write_unaligned(gfx_desc.as_mut_ptr().cast::<u64>(), rs as usize as u64);
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(8).cast::<u64>(),
            vs_blob.as_ptr() as usize as u64,
        );
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(16).cast::<u64>(),
            vs_blob.len() as u64,
        );
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(24).cast::<u64>(),
            ps_blob.as_ptr() as usize as u64,
        );
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(32).cast::<u64>(),
            ps_blob.len() as u64,
        );
    }
    let mut pso_gfx: *mut GuestComObject = ptr::null_mut();
    let hr = unsafe {
        d3d12_dev_create_graphics_pso_impl(
            dev,
            gfx_desc.as_ptr().cast::<D3d12GraphicsPipelineStateDesc>(),
            ptr::null(),
            &mut pso_gfx,
        )
    };
    assert_eq!(hr, S_OK);
    let base_pso_id = unsafe { (*pso_gfx).id };

    {
        let mut st = bridge.state.lock().unwrap();
        let base_spirv = st.psos[&base_pso_id].vs_spirv.clone().unwrap();
        assert!(st.psos[&base_pso_id].any_is_alr2);
        assert!(
            !st.psos[&base_pso_id].alr2_dt_fallbacks.is_empty(),
            "PS SMEM desc_idx=1 past n=1 range must record an alr2_dt_fallback entry"
        );

        // 1. Test runtime vb0 stride specialization: stride=24 != inferred 16 -> specializes & caches.
        let mut active_vb = BTreeMap::new();
        active_vb.insert(9001u32, (9001u64, 0u64, 0u32));
        active_vb.clear();
        active_vb.insert(0u32, (9001u64, 0u64, 24u32));
        let mut seen_gfx = Vec::new();
        let mut gfx_out = Vec::new();
        let mut seen_cmp = Vec::new();
        let mut cmp_out = Vec::new();
        let spec_pid = resolve_alr2_vb_stride_pso(
            &mut st,
            None,
            &bridge.recorder,
            (0x10DE, 0x2803, 1),
            base_pso_id,
            &active_vb,
            &mut seen_gfx,
            &mut gfx_out,
            &mut seen_cmp,
            &mut cmp_out,
        );
        assert_ne!(
            spec_pid, base_pso_id,
            "stride=24 must specialize a distinct PSO variant from inferred stride=16"
        );
        assert_ne!(
            st.psos[&spec_pid].vs_spirv.as_ref().unwrap(),
            &base_spirv,
            "specialized 24-byte-stride SPIR-V must differ from 16-byte-stride base"
        );
        // Second lookup with the same (base_pso_id, 24) hits the cache.
        let spec_pid_2 = resolve_alr2_vb_stride_pso(
            &mut st,
            None,
            &bridge.recorder,
            (0x10DE, 0x2803, 1),
            base_pso_id,
            &active_vb,
            &mut seen_gfx,
            &mut gfx_out,
            &mut seen_cmp,
            &mut cmp_out,
        );
        assert_eq!(spec_pid, spec_pid_2);

        // 2. Test SMEM descriptor-table fallback past declared n=1 CBV range.
        let cbv_heap_id = 7001u64;
        let samp_heap_id = 7002u64;
        let cbv_heap_cpu = 0xDEAD_1000_0000u64;
        let samp_heap_cpu = 0xDEAD_2000_0000u64;
        st.descriptor_heaps.insert(
            cbv_heap_id,
            DescriptorHeapEntry {
                kind: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 4,
                cpu_start: cbv_heap_cpu,
                gpu_start: 0x1000_0000,
            },
        );
        st.descriptor_heaps.insert(
            samp_heap_id,
            DescriptorHeapEntry {
                kind: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                num_descriptors: 2,
                cpu_start: samp_heap_cpu,
                gpu_start: 0x2000_0000,
            },
        );
        let tex_rid = 8888u64;
        st.descriptors.insert(
            cbv_heap_cpu + u64::from(DESCRIPTOR_INCREMENT_SIZE), // desc_idx = 1 (+0x20)
            D3d12DescriptorEntry::Srv {
                resource_id: tex_rid,
                dimension: 4, // Texture2D
                format: 28,
                shader_4_component_mapping: 0x1688,
                most_detailed_mip: 0,
                mip_levels: 1,
                first_element: 0,
                num_elements: 0,
                struct_stride: 0,
                first_array_slice: 0,
                array_size: 1,
            },
        );
        st.descriptors.insert(
            samp_heap_cpu, // desc_idx = 0 in sampler heap
            D3d12DescriptorEntry::Sampler {
                filter: 0x15,
                address_u: 3,
                address_v: 3,
                address_w: 3,
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison_func: 1,
                border_color: 0,
                custom_border_rgba: None,
                min_lod: 0.0,
                max_lod: 1000.0,
            },
        );

        let mut tables = BTreeMap::new();
        tables.insert(0u32, cbv_heap_cpu);
        let mut refs = Vec::new();
        let bound = build_bound_slots_for_pso(
            &st,
            spec_pid,
            rs_id,
            &[cbv_heap_id, samp_heap_id],
            &tables,
            &BTreeMap::new(),
            &BTreeMap::new(),
            Some(&active_vb),
            &mut refs,
        );
        assert!(
            bound.iter().any(|s| matches!(
                s.payload,
                D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: r, ..
                } if r == tex_rid
            )),
            "ALR2 PS SMEM desc_idx=1 past n=1 CBV range must resolve live TextureSrv: {bound:?}"
        );
        assert!(
            bound
                .iter()
                .any(|s| matches!(s.payload, D3d12ExecResolvedBinding::Sampler { .. })),
            "ALR2 PS Sampler must resolve safely from active sampler heap: {bound:?}"
        );
        assert!(refs.contains(&tex_rid));

        // 3. Out-of-bounds desc_idx must safely return None (no panic or OOB).
        assert_eq!(
            descriptor_table_slot_in_bounds(
                &st.descriptor_heaps,
                &[cbv_heap_id],
                cbv_heap_cpu,
                999,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            ),
            None
        );
        assert_eq!(
            descriptor_table_slot_in_bounds(
                &st.descriptor_heaps,
                &[cbv_heap_id],
                cbv_heap_cpu,
                u32::MAX,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            ),
            None
        );
    }

    unsafe {
        raw_iunknown_release(pso_gfx as usize);
        raw_iunknown_release(rs as usize);
        raw_iunknown_release(dev as usize);
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn alr2_dedicated_vs_vb0_and_cbv_storage_buffer_resolution() {
    use al_shader::Rdna2Operand;
    let bridge = make_alr2_test_bridge();
    let dev = bridge.alloc_com(ComObjectKind::D3d12Device, 1);
    let rs = bridge.alloc_com(ComObjectKind::D3d12RootSignature, 1);
    let rs_id = unsafe { (*rs).id };

    // Root signature: p0 = DT[SRV(t0, offset=0), CBV(b0, offset=1)].
    {
        let mut st = bridge.state.lock().unwrap();
        st.parsed_root_sigs.insert(
            rs_id,
            ParsedRootSignature {
                params: vec![ParsedRootParam::DescriptorTable {
                    ranges: vec![
                        ParsedDescriptorRange {
                            range_type: 0, // SRV t0 at table offset 0
                            num_descriptors: 1,
                            base_shader_reg: 0,
                            reg_space: 0,
                            offset_in_table: 0,
                        },
                        ParsedDescriptorRange {
                            range_type: 2, // CBV b0 at table offset 1
                            num_descriptors: 1,
                            base_shader_reg: 0,
                            reg_space: 0,
                            offset_in_table: 1,
                        },
                    ],
                    visibility: 0,
                }],
                static_samplers: Vec::new(),
            },
        );
    }

    // VS with BOTH 4x4 matrix S_BUFFER_LOAD_DWORDX16 (desc_idx=0 -> binding 0)
    // AND MUBUF + MTBUF vertex fetches indexed by v0.
    let mut vs_enc = Rdna2Encoder::new();
    vs_enc.s_load_dwordx4(8, 4, 0);
    vs_enc.s_buffer_load_dwordx16(16, 8, 0);
    vs_enc.s_load_dwordx4(12, 6, 0);
    vs_enc.buffer_load_dwordx3(1, 0, 12, 0);
    vs_enc.mtbuf(0x3, 0x38, 4, 0, 12, 128, 12, false, true);
    vs_enc.v_mul_f32(1, Rdna2Operand::Sgpr(16), 1);
    vs_enc.v_mov_b32(8, Rdna2Operand::InlineFloatBits(0x3F80_0000));
    vs_enc.exp(12, 0xF, false, false, [1, 2, 3, 8]);
    vs_enc.exp(32, 0xF, false, true, [4, 5, 6, 7]);
    vs_enc.s_endpgm();
    let vs_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_VS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &vs_enc.finish(),
    );

    let mut ps_enc = Rdna2Encoder::new();
    ps_enc.v_mov_b32(0, Rdna2Operand::InlineFloatBits(0x3F80_0000));
    ps_enc.exp(0, 0xF, false, true, [0, 0, 0, 0]);
    ps_enc.s_endpgm();
    let ps_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_PS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &ps_enc.finish(),
    );

    let vs_decoded = decode_alr2_shader_bytecode(&bridge, "test_vs_vb0", rs_id, &vs_blob)
        .expect("ALR2 VS must decode cleanly");
    let vb0_binding = vs_decoded
        .alr2_vs_vb0_binding
        .expect("VS vertex fetch must record dedicated alr2_vs_vb0_binding");
    assert_ne!(
        vb0_binding,
        spirv_binding_for_srv(0),
        "alr2_vs_vb0_binding must not collide with SRV t0 binding"
    );
    assert_ne!(
        vb0_binding,
        spirv_binding_for_cbv(0),
        "alr2_vs_vb0_binding must not collide with CBV b0 binding"
    );
    assert!(
        !vs_decoded.alr2_dt_fallbacks.contains_key(&vb0_binding),
        "alr2_vs_vb0_binding must not be placed in alr2_dt_fallbacks"
    );

    // Create graphics PSO with VS + PS.
    let mut gfx_desc = vec![0u8; std::mem::size_of::<D3d12GraphicsPipelineStateDesc>()];
    unsafe {
        ptr::write_unaligned(gfx_desc.as_mut_ptr().cast::<u64>(), rs as usize as u64);
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(8).cast::<u64>(),
            vs_blob.as_ptr() as usize as u64,
        );
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(16).cast::<u64>(),
            vs_blob.len() as u64,
        );
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(24).cast::<u64>(),
            ps_blob.as_ptr() as usize as u64,
        );
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(32).cast::<u64>(),
            ps_blob.len() as u64,
        );
    }
    let mut pso_gfx: *mut GuestComObject = ptr::null_mut();
    let hr = unsafe {
        d3d12_dev_create_graphics_pso_impl(
            dev,
            gfx_desc.as_ptr().cast::<D3d12GraphicsPipelineStateDesc>(),
            ptr::null(),
            &mut pso_gfx,
        )
    };
    assert_eq!(hr, S_OK);
    let pso_id = unsafe { (*pso_gfx).id };

    {
        let mut st = bridge.state.lock().unwrap();
        let pso = st.psos.get(&pso_id).expect("PSO entry");
        assert_eq!(pso.alr2_vs_vb0_binding, Some(vb0_binding));

        // Populate descriptor heap with a live CBV (64B) at table offset 0 (the SRV-declared slot).
        let heap_id = 4001u64;
        let heap_cpu = 0x5000_0000u64;
        st.descriptor_heaps.insert(
            heap_id,
            DescriptorHeapEntry {
                kind: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 8,
                cpu_start: heap_cpu,
                gpu_start: 0x6000_0000,
            },
        );
        let cbv_rid = 5001u64;
        st.descriptors.insert(
            heap_cpu,
            D3d12DescriptorEntry::Cbv {
                resource_id: cbv_rid,
                offset: 256,
                size_bytes: 64,
            },
        );

        let vb_rid = 888u64;
        st.resources.insert(
            vb_rid,
            ResourceEntry {
                desc: D3d12ResourceDesc {
                    dimension: 1,
                    alignment: 0,
                    width: 4096,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: 0,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    layout: 1,
                    flags: 0,
                },
                heap_kind: 2,
                host_upload_capable: true,
                dirty_from_cpu: false,
                current_state: 0,
                gpu_va: 0x0002_0000_0000,
                cpu_backing: None,
                placed_heap: None,
                vram_charged_bytes: 0,
                is_swapchain_backbuffer: false,
                resident: true,
                residency_count: 1,
                residency_priority: 0,
                is_reserved: false,
            },
        );

        let mut tables = BTreeMap::new();
        tables.insert(0u32, heap_cpu);
        let mut vb_views = BTreeMap::new();
        vb_views.insert(0u32, (vb_rid, 64u64, 16u32));
        let mut refs = Vec::new();
        let bound = build_bound_slots_for_pso(
            &st,
            pso_id,
            rs_id,
            &[heap_id],
            &tables,
            &BTreeMap::new(),
            &BTreeMap::new(),
            Some(&vb_views),
            &mut refs,
        );

        // SRV t0 (module.bindings[0], StorageBuffer kind == 2) must receive the live CBV (size >= 256).
        let srv0_binding = spirv_binding_for_srv(0);
        let slot_srv0 = bound
            .iter()
            .find(|s| s.spirv_binding == srv0_binding)
            .expect("SRV t0 binding must be bound to the live CBV");
        assert_eq!(slot_srv0.kind, 2);
        assert!(
            matches!(
                slot_srv0.payload,
                D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 5001,
                    offset: 256,
                    size: 256,
                }
            ),
            "SRV t0 binding must resolve live CBV as StorageBuffer with size >= 256, got {slot_srv0:?}"
        );

        // Dedicated alr2_vs_vb0 binding must receive active_vb_views[0].
        let slot_vb0 = bound
            .iter()
            .find(|s| s.spirv_binding == vb0_binding)
            .expect("dedicated alr2_vs_vb0 binding must be bound to active_vb_views[0]");
        assert!(
            matches!(
                slot_vb0.payload,
                D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 888,
                    offset: 64,
                    size: 4032,
                }
            ),
            "alr2_vs_vb0 must bind active_vb_views[0], got {slot_vb0:?}"
        );
        assert!(refs.contains(&cbv_rid));
        assert!(refs.contains(&vb_rid));

        // Direct resolve_descriptor_entry_for_kind checks: ALR2 vs non-ALR2 strictness.
        let small_cbv = D3d12DescriptorEntry::Cbv {
            resource_id: 9001,
            offset: 512,
            size_bytes: 64,
        };
        let large_cbv = D3d12DescriptorEntry::Cbv {
            resource_id: 9002,
            offset: 1024,
            size_bytes: 2704,
        };
        let mut r = Vec::new();
        assert!(matches!(
            resolve_descriptor_entry_for_kind(2, &small_cbv, false, true, &mut r),
            Some(D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 9001,
                offset: 512,
                size: 256,
            })
        ));
        assert!(matches!(
            resolve_descriptor_entry_for_kind(4, &large_cbv, false, true, &mut r),
            Some(D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 9002,
                offset: 1024,
                size: 2704,
            })
        ));
        assert!(matches!(
            resolve_descriptor_entry_for_kind(0, &large_cbv, false, true, &mut r),
            Some(D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: 9002,
                offset: 1024,
                size: 2704,
            })
        ));
        // Non-ALR2 must remain strict and reject CBV on StorageBuffer (kind 2 / 4).
        assert!(resolve_descriptor_entry_for_kind(2, &small_cbv, false, false, &mut r).is_none());
        assert!(resolve_descriptor_entry_for_kind(4, &large_cbv, false, false, &mut r).is_none());
    }

    unsafe {
        raw_iunknown_release(pso_gfx as usize);
        raw_iunknown_release(rs as usize);
        raw_iunknown_release(dev as usize);
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn alr2_mubuf_offen_matrix_vs_and_sbuffer_x16_vintrp_compr_ps_compile_and_validate() {
    use al_shader::Rdna2Operand;
    let bridge = make_alr2_test_bridge();
    let dev = bridge.alloc_com(ComObjectKind::D3d12Device, 1);
    let rs = bridge.alloc_com(ComObjectKind::D3d12RootSignature, 1);
    let rs_id = unsafe { (*rs).id };

    {
        let mut st = bridge.state.lock().unwrap();
        st.parsed_root_sigs.insert(
            rs_id,
            ParsedRootSignature {
                params: vec![ParsedRootParam::DescriptorTable {
                    ranges: vec![ParsedDescriptorRange {
                        range_type: 2, // CBV b0 at table offset 0
                        num_descriptors: 1,
                        base_shader_reg: 0,
                        reg_space: 0,
                        offset_in_table: 0,
                    }],
                    visibility: 0,
                }],
                static_samplers: Vec::new(),
            },
        );
    }

    // VS 1: MUBUF idxen=0, offen=1 byte-offset matrix rows (0, 16, 32, 48) + idxen=1 VB0 fetch.
    let mut vs1_enc = Rdna2Encoder::new();
    vs1_enc.v_mov_b32(8, Rdna2Operand::InlineInt(0));
    vs1_enc.v_mov_b32(9, Rdna2Operand::InlineInt(16));
    vs1_enc.v_mov_b32(10, Rdna2Operand::InlineInt(32));
    vs1_enc.v_mov_b32(2, Rdna2Operand::InlineInt(48));
    vs1_enc.mubuf(0x0E, 12, 8, 8, 0x80, 0, true, false);
    vs1_enc.mubuf(0x0E, 16, 9, 8, 0x80, 0, true, false);
    vs1_enc.mubuf(0x0E, 20, 10, 8, 0x80, 0, true, false);
    vs1_enc.mubuf(0x0E, 24, 2, 8, 0x80, 0, true, false);
    vs1_enc.mubuf(0x0E, 4, 0, 12, 0x80, 8, false, true);
    vs1_enc.exp(12, 0xF, false, false, [4, 5, 6, 7]);
    vs1_enc.exp(32, 0xF, false, true, [16, 17, 18, 19]);
    vs1_enc.s_endpgm();
    let vs1_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_VS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &vs1_enc.finish(),
    );
    let vs1_decoded = decode_alr2_shader_bytecode(&bridge, "test_mubuf_offen_vs", rs_id, &vs1_blob)
        .expect("MUBUF offen VS decodes");
    assert!(vs1_decoded.is_alr2);
    validate_spirv(&vs1_decoded.words).expect("MUBUF offen VS SPIR-V validates");

    // VS 2: S_BUFFER_LOAD_DWORDX16 from CBV(64B) -> EXP pos0 + EXP param0.
    let mut vs2_enc = Rdna2Encoder::new();
    vs2_enc.s_buffer_load_dwordx16(16, 0, 0);
    vs2_enc.v_mov_b32(4, Rdna2Operand::Sgpr(16));
    vs2_enc.v_mov_b32(5, Rdna2Operand::Sgpr(21));
    vs2_enc.v_mov_b32(6, Rdna2Operand::Sgpr(26));
    vs2_enc.v_mov_b32(7, Rdna2Operand::Sgpr(31));
    vs2_enc.v_mov_b32(8, Rdna2Operand::Sgpr(20));
    vs2_enc.v_mov_b32(9, Rdna2Operand::Sgpr(21));
    vs2_enc.v_mov_b32(10, Rdna2Operand::Sgpr(22));
    vs2_enc.v_mov_b32(11, Rdna2Operand::Sgpr(23));
    vs2_enc.exp(12, 0xF, false, false, [4, 5, 6, 7]);
    vs2_enc.exp(32, 0xF, false, true, [8, 9, 10, 11]);
    vs2_enc.s_endpgm();
    let vs2_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_VS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &vs2_enc.finish(),
    );
    let vs2_decoded = decode_alr2_shader_bytecode(&bridge, "test_sbuffer_x16_vs", rs_id, &vs2_blob)
        .expect("S_BUFFER_LOAD_DWORDX16 VS decodes");
    assert!(vs2_decoded.is_alr2);
    validate_spirv(&vs2_decoded.words).expect("S_BUFFER_LOAD_DWORDX16 VS SPIR-V validates");

    // PS: VINTRP attr=0 -> v_cvt_pkrtz_f16_f32 -> EXP mrt0 compr=true.
    let mut ps_enc = Rdna2Encoder::new();
    for ch in 0..4u8 {
        ps_enc.v_interp_p2_f32(ch, 0, 0, ch);
    }
    let mut ps_words = ps_enc.finish();
    ps_words.push((0x2Fu32 << 25) | (4u32 << 17) | (1u32 << 9) | 256u32);
    ps_words.push((0x2Fu32 << 25) | (5u32 << 17) | (3u32 << 9) | 258u32);
    let mut ps_tail = Rdna2Encoder::new();
    ps_tail.exp(0, 0xF, true, true, [4, 5, 0, 0]);
    ps_tail.s_endpgm();
    ps_words.extend_from_slice(&ps_tail.finish());
    let ps_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_PS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &ps_words,
    );
    let ps_decoded = decode_alr2_shader_bytecode(&bridge, "test_vintrp_compr_ps", rs_id, &ps_blob)
        .expect("VINTRP + compr EXP PS decodes");
    assert!(ps_decoded.is_alr2);
    validate_spirv(&ps_decoded.words).expect("VINTRP + compr EXP PS SPIR-V validates");

    unsafe {
        raw_iunknown_release(rs as usize);
        raw_iunknown_release(dev as usize);
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn alr2_vs_base_vertex_add_propagates_vb0_binding_and_cbv_binding_0() {
    use al_shader::Rdna2Operand;
    let bridge = make_alr2_test_bridge();
    let dev = bridge.alloc_com(ComObjectKind::D3d12Device, 1);
    let rs = bridge.alloc_com(ComObjectKind::D3d12RootSignature, 1);
    let rs_id = unsafe { (*rs).id };

    // Root signature: p0 = DT[CBV(b0, offset=0)].
    {
        let mut st = bridge.state.lock().unwrap();
        st.parsed_root_sigs.insert(
            rs_id,
            ParsedRootSignature {
                params: vec![ParsedRootParam::DescriptorTable {
                    ranges: vec![ParsedDescriptorRange {
                        range_type: 2, // CBV b0 at table offset 0
                        num_descriptors: 1,
                        base_shader_reg: 0,
                        reg_space: 0,
                        offset_in_table: 0,
                    }],
                    visibility: 0,
                }],
                static_samplers: Vec::new(),
            },
        );
    }

    // VS starts with `V_ADD_NC_U32 v0, s2, v0` (BaseVertex + VertexIndex) before
    // MUBUF + MTBUF vertex fetches and an S_BUFFER_LOAD_DWORDX16 4x4 matrix load.
    let mut vs_enc = Rdna2Encoder::new();
    vs_enc.v_add_nc_u32(0, Rdna2Operand::Sgpr(2), 0);
    vs_enc.s_buffer_load_dwordx16(16, 0, 0);
    vs_enc.buffer_load_dwordx3(1, 0, 12, 0);
    vs_enc.mtbuf(0x3, 0x38, 4, 0, 12, 128, 12, false, true);
    vs_enc.v_mul_f32(1, Rdna2Operand::Sgpr(16), 1);
    vs_enc.v_mov_b32(8, Rdna2Operand::InlineFloatBits(0x3F80_0000));
    vs_enc.exp(12, 0xF, false, false, [1, 2, 3, 8]);
    vs_enc.exp(32, 0xF, false, true, [4, 5, 6, 7]);
    vs_enc.s_endpgm();
    let vs_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_VS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &vs_enc.finish(),
    );

    let mut ps_enc = Rdna2Encoder::new();
    ps_enc.v_mov_b32(0, Rdna2Operand::InlineFloatBits(0x3F80_0000));
    ps_enc.exp(0, 0xF, false, true, [0, 0, 0, 0]);
    ps_enc.s_endpgm();
    let ps_blob = encode_alr2_blob(
        ALR2_VERSION,
        ALR2_STAGE_PS,
        ALR2_WAVE_32,
        [1, 1, 1],
        0,
        &ps_enc.finish(),
    );

    let vs_decoded = decode_alr2_shader_bytecode(&bridge, "test_vs_vadd_vb0", rs_id, &vs_blob)
        .expect("ALR2 VS with V_ADD_NC_U32(s2, v0) must decode cleanly");
    validate_spirv(&vs_decoded.words).expect("VS SPIR-V must validate");
    let vb0_binding = vs_decoded
        .alr2_vs_vb0_binding
        .expect("VS with V_ADD_NC_U32(s2, v0) must record dedicated alr2_vs_vb0_binding");
    let cbv0_binding = spirv_binding_for_cbv(0);
    assert_ne!(
        vb0_binding, cbv0_binding,
        "alr2_vs_vb0_binding must be distinct from CBV binding 0"
    );

    let mut gfx_desc = vec![0u8; std::mem::size_of::<D3d12GraphicsPipelineStateDesc>()];
    unsafe {
        ptr::write_unaligned(gfx_desc.as_mut_ptr().cast::<u64>(), rs as usize as u64);
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(8).cast::<u64>(),
            vs_blob.as_ptr() as usize as u64,
        );
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(16).cast::<u64>(),
            vs_blob.len() as u64,
        );
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(24).cast::<u64>(),
            ps_blob.as_ptr() as usize as u64,
        );
        ptr::write_unaligned(
            gfx_desc.as_mut_ptr().add(32).cast::<u64>(),
            ps_blob.len() as u64,
        );
    }
    let mut pso_gfx: *mut GuestComObject = ptr::null_mut();
    let hr = unsafe {
        d3d12_dev_create_graphics_pso_impl(
            dev,
            gfx_desc.as_ptr().cast::<D3d12GraphicsPipelineStateDesc>(),
            ptr::null(),
            &mut pso_gfx,
        )
    };
    assert_eq!(hr, S_OK);
    let pso_id = unsafe { (*pso_gfx).id };

    {
        let mut st = bridge.state.lock().unwrap();
        let pso = st.psos.get(&pso_id).expect("PSO entry");
        assert_eq!(pso.alr2_vs_vb0_binding, Some(vb0_binding));

        let heap_id = 4101u64;
        let heap_cpu = 0x5100_0000u64;
        st.descriptor_heaps.insert(
            heap_id,
            DescriptorHeapEntry {
                kind: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 4,
                cpu_start: heap_cpu,
                gpu_start: 0x6100_0000,
            },
        );
        let cbv_rid = 5101u64;
        st.descriptors.insert(
            heap_cpu,
            D3d12DescriptorEntry::Cbv {
                resource_id: cbv_rid,
                offset: 128,
                size_bytes: 64,
            },
        );

        let vb_rid = 889u64;
        st.resources.insert(
            vb_rid,
            ResourceEntry {
                desc: D3d12ResourceDesc {
                    dimension: 1,
                    alignment: 0,
                    width: 2048,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: 0,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    layout: 1,
                    flags: 0,
                },
                heap_kind: 2,
                host_upload_capable: true,
                dirty_from_cpu: false,
                current_state: 0,
                gpu_va: 0x0003_0000_0000,
                cpu_backing: None,
                placed_heap: None,
                vram_charged_bytes: 0,
                is_swapchain_backbuffer: false,
                resident: true,
                residency_count: 1,
                residency_priority: 0,
                is_reserved: false,
            },
        );

        let mut tables = BTreeMap::new();
        tables.insert(0u32, heap_cpu);
        let mut vb_views = BTreeMap::new();
        vb_views.insert(0u32, (vb_rid, 32u64, 16u32));
        let mut refs = Vec::new();
        let bound = build_bound_slots_for_pso(
            &st,
            pso_id,
            rs_id,
            &[heap_id],
            &tables,
            &BTreeMap::new(),
            &BTreeMap::new(),
            Some(&vb_views),
            &mut refs,
        );

        let slot_cbv0 = bound
            .iter()
            .find(|s| s.spirv_binding == cbv0_binding)
            .expect("CBV binding 0 must be bound");
        assert!(
            matches!(
                slot_cbv0.payload,
                D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: 5101,
                    offset: 128,
                    size: 256,
                }
            ),
            "CBV b0 must bind to binding 0, got {slot_cbv0:?}"
        );

        let slot_vb0 = bound
            .iter()
            .find(|s| s.spirv_binding == vb0_binding)
            .expect("dedicated alr2_vs_vb0 binding must be bound to active_vb_views[0]");
        assert!(
            matches!(
                slot_vb0.payload,
                D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 889,
                    offset: 32,
                    size: 2016,
                }
            ),
            "alr2_vs_vb0 must bind active_vb_views[0], got {slot_vb0:?}"
        );
    }

    unsafe {
        raw_iunknown_release(pso_gfx as usize);
        raw_iunknown_release(rs as usize);
        raw_iunknown_release(dev as usize);
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}
