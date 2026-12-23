//! Entry #751: M13 hardening regression & 3x 1,000-case deterministic fuzz harnesses
//! for DirectStorage COM/GDeflate (`dstorage_com.rs`), D3DCompiler COM/DXBC
//! (`d3dcompiler_com.rs`), and Winsock2 sandbox (`winsock_sandbox.rs`).

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::d3d12_com::{Guid, E_INVALIDARG, E_POINTER, IID_ID3DBLOB, IID_IUNKNOWN, S_OK};
use al_hle::d3dcompiler_com::{
    build_dxbc_container_md5, compute_dxbc_md5, extract_dxbc_chunk, get_dxbc_blob_part_bytes,
    parse_dxbc_view, strip_dxbc_shader_bytes, verify_dxbc_md5, D3DCreateBlob, D3DGetBlobPart,
    D3DGetInputAndOutputSignatureBlob, D3DGetInputSignatureBlob, D3DGetOutputSignatureBlob,
    D3DReflect, D3DStripShader, D3d11ShaderInputBindDesc, D3d12ShaderInputBindDesc,
    D3dBlobComObject, D3dShaderBufferDesc, D3dShaderDesc, D3dSignatureParameterDesc,
    D3DCOMPILER_STRIP_DEBUG_INFO, D3DCOMPILER_STRIP_PRIVATE_DATA,
    D3DCOMPILER_STRIP_REFLECTION_DATA, D3DCOMPILER_STRIP_ROOT_SIGNATURE,
    D3DCOMPILER_STRIP_TEST_BLOBS, D3D_BLOB_ALL_SIGNATURE_BLOB, D3D_BLOB_DEBUG_INFO,
    D3D_BLOB_INPUT_AND_OUTPUT_SIGNATURE_BLOB, D3D_BLOB_INPUT_SIGNATURE_BLOB,
    D3D_BLOB_OUTPUT_SIGNATURE_BLOB, D3D_BLOB_PATCH_CONSTANT_SIGNATURE_BLOB, D3D_BLOB_PRIVATE_DATA,
    D3D_BLOB_ROOT_SIGNATURE, IID_ID3D11_SHADER_REFLECTION, IID_ID3D12_SHADER_REFLECTION,
};
use al_hle::dstorage_com::{
    decode_gdeflate_stream, dstorage_get_factory_com, DStorageComBridge, DStorageErrorRecord,
    DStorageQueueDesc, DStorageQueueInfo, DStorageRequestOptions, DStorageRequestRaw,
    GDeflateStreamHeader, Win32ByHandleFileInformation, DSTORAGE_COMPRESSION_FORMAT_GDEFLATE,
    DSTORAGE_COMPRESSION_FORMAT_NONE, DSTORAGE_REQUEST_DESTINATION_BUFFER,
    DSTORAGE_REQUEST_DESTINATION_MEMORY, DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION,
    DSTORAGE_REQUEST_SOURCE_FILE, DSTORAGE_REQUEST_SOURCE_MEMORY, IID_IDSTORAGE_FACTORY,
    IID_IDSTORAGE_QUEUE, IID_IDSTORAGE_QUEUE1, IID_IDSTORAGE_STATUS_ARRAY,
};
use al_hle::threading::ThreadingRuntime;
use al_hle::vfs::VfsRouter;
use al_hle::winsock_sandbox::{
    parse_sockaddr_un_path, write_sockaddr_un_path, SandboxSockAddr, WinsockSandbox, AF_INET,
    AF_INET6, AF_UNIX, AF_UNSPEC, FIONBIO, FIONREAD, INVALID_SOCKET, IPPROTO_IPV6, IPPROTO_TCP,
    IPPROTO_UDP, IPV6_V6ONLY, MAX_SOCKOPT_BYTES, MAX_SOCKOPT_ENTRIES, MAX_UDP_DATAGRAM_BYTES,
    MAX_UDP_INBOX_PACKETS, POLLIN, POLLOUT, SOCKET_ERROR, SOCK_DGRAM, SOCK_STREAM,
    WINSOCK_VERSION_2_2, WSAEHOSTUNREACH, WSAEINVAL, WSAEMSGSIZE, WSAENOBUFS, WSA_SUCCESS,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, upper_exclusive: usize) -> usize {
        if upper_exclusive == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper_exclusive
        }
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = (self.next_u64() & 0xFF) as u8;
        }
    }
}

fn test_recorder(name: &str) -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        name,
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

#[cfg(target_arch = "x86_64")]
macro_rules! abi_fn {
    (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
    (fn($($t:ty),* $(,)?)) => { unsafe extern "win64" fn($($t),*) };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! abi_fn {
    (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
    (fn($($t:ty),* $(,)?)) => { unsafe extern "system" fn($($t),*) };
}

unsafe fn vslot<T: Copy>(obj: *mut c_void, index: usize) -> T {
    let vtbl = *(obj as *const *const *const c_void);
    let p = *vtbl.add(index);
    std::mem::transmute_copy(&p)
}

fn build_gdeflate_stored(tiles: &[&[u8]]) -> Vec<u8> {
    let num_tiles = tiles.len() as u16;
    let last_len = tiles.last().map_or(0, |t| t.len());
    let last_field = if last_len == 65_536 {
        0u32
    } else {
        last_len as u32
    };
    let flags = last_field << 4;
    let mut out = Vec::new();
    out.push(0x04);
    out.push(0x04 ^ 0xFF);
    out.extend_from_slice(&num_tiles.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    let mut off = 0u32;
    for t in tiles {
        out.extend_from_slice(&off.to_le_bytes());
        off = off.wrapping_add(t.len() as u32);
    }
    for t in tiles {
        out.extend_from_slice(t);
    }
    out
}

#[test]
fn entry751_dstorage_1000_case_com_gdeflate_queue_fuzz_hardening() {
    let rec = test_recorder("entry751-dstorage-fuzz");
    let next_h = Arc::new(AtomicU64::new(0x5000));
    let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_h)));
    let thr = Arc::new(ThreadingRuntime::new(next_h));
    let ds = DStorageComBridge::new(vfs, Some(Arc::clone(&thr)), None, rec.clone());

    // 1. Targeted regression: GDeflate 128 MiB pre-allocation bomb (num_tiles=2048, tiny input).
    // Must reject in Pass 1 with zero 128 MiB allocation.
    let mut bomb_zero_offsets = Vec::with_capacity(8 + 2048 * 4 + 1);
    bomb_zero_offsets.push(0x04);
    bomb_zero_offsets.push(0xFB);
    bomb_zero_offsets.extend_from_slice(&2048u16.to_le_bytes());
    bomb_zero_offsets.extend_from_slice(&0u32.to_le_bytes()); // last_tile_size = 0 -> 64 KiB * 2048 = 128 MiB
    bomb_zero_offsets.resize(8 + 2048 * 4, 0u8);
    bomb_zero_offsets.push(0xAA);
    assert_eq!(
        decode_gdeflate_stream(&bomb_zero_offsets, 0),
        Err(E_INVALIDARG)
    );

    // Compressed-tile bomb (2048 1-byte tiles -> E_NOTIMPL without allocating 128 MiB).
    let mut bomb_compressed = Vec::with_capacity(8 + 2048 * 4 + 2048);
    bomb_compressed.push(0x04);
    bomb_compressed.push(0xFB);
    bomb_compressed.extend_from_slice(&2048u16.to_le_bytes());
    bomb_compressed.extend_from_slice(&0u32.to_le_bytes());
    for i in 0u32..2048 {
        bomb_compressed.extend_from_slice(&i.to_le_bytes());
    }
    bomb_compressed.resize(8 + 2048 * 4 + 2048, 0x55);
    assert_eq!(
        decode_gdeflate_stream(&bomb_compressed, 0),
        Err(0x8000_4001u32 as i32) // E_NOTIMPL
    );

    // 2. Targeted regression: non-canonical & boundary-straddling guest pointers in COM vtables.
    type FnQi = abi_fn!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32);
    type FnAddRef = abi_fn!(fn(*mut c_void) -> u32);
    type FnRelease = abi_fn!(fn(*mut c_void) -> u32);
    type FnCreateQ =
        abi_fn!(fn(*mut c_void, *const DStorageQueueDesc, *const Guid, *mut *mut c_void) -> i32);
    type FnOpenFile = abi_fn!(fn(*mut c_void, *const u16, *const Guid, *mut *mut c_void) -> i32);
    type FnCreateStatus =
        abi_fn!(fn(*mut c_void, u32, *const u8, *const Guid, *mut *mut c_void) -> i32);
    type FnEnqReq = abi_fn!(fn(*mut c_void, *const DStorageRequestRaw));
    type FnEnqStatus = abi_fn!(fn(*mut c_void, *mut c_void, u32));
    type FnSubmit = abi_fn!(fn(*mut c_void));
    type FnCancel = abi_fn!(fn(*mut c_void, u64, u64));
    type FnErrRec = abi_fn!(fn(*mut c_void, *mut DStorageErrorRecord));
    type FnQuery = abi_fn!(fn(*mut c_void, *mut DStorageQueueInfo));
    type FnIsComp = abi_fn!(fn(*mut c_void, u32) -> bool);
    type FnGetHr = abi_fn!(fn(*mut c_void, u32) -> i32);

    let bad_addrs: [usize; 5] = [
        0,
        0x1000,
        0x0000_7FFF_FFFF_FFFF,
        0x645f_3fa8_0000_0000,
        0xFFFF_8000_0000_0000,
    ];

    unsafe {
        let mut factory_raw = ptr::null_mut();
        assert_eq!(
            dstorage_get_factory_com(&ds, &IID_IDSTORAGE_FACTORY, &mut factory_raw),
            S_OK
        );
        let qi: FnQi = vslot(factory_raw, 0);
        let add_ref: FnAddRef = vslot(factory_raw, 1);
        let release: FnRelease = vslot(factory_raw, 2);
        let create_q: FnCreateQ = vslot(factory_raw, 3);
        let open_file: FnOpenFile = vslot(factory_raw, 4);
        let create_status: FnCreateStatus = vslot(factory_raw, 5);

        for &bad in &bad_addrs {
            assert_eq!(
                dstorage_get_factory_com(&ds, &IID_IDSTORAGE_FACTORY, bad as *mut *mut c_void),
                E_POINTER
            );
            assert_eq!(
                qi(factory_raw, &IID_IUNKNOWN, bad as *mut *mut c_void),
                E_POINTER
            );
            let mut out = ptr::null_mut();
            assert_eq!(qi(factory_raw, bad as *const Guid, &mut out), E_INVALIDARG);
            assert_eq!(qi(bad as *mut c_void, &IID_IUNKNOWN, &mut out), E_POINTER);
            assert_eq!(add_ref(bad as *mut c_void), 0);
            assert_eq!(release(bad as *mut c_void), 0);
            assert_eq!(
                create_q(
                    factory_raw,
                    bad as *const DStorageQueueDesc,
                    &IID_IDSTORAGE_QUEUE,
                    &mut out
                ),
                E_INVALIDARG
            );
            assert_eq!(
                open_file(factory_raw, bad as *const u16, &IID_IUNKNOWN, &mut out),
                E_INVALIDARG
            );
        }

        // Invalid source_type (> MEMORY) rejected.
        let mut bad_q_out = ptr::null_mut();
        let bad_desc = DStorageQueueDesc {
            source_type: 99,
            capacity: 16,
            ..Default::default()
        };
        assert_eq!(
            create_q(factory_raw, &bad_desc, &IID_IDSTORAGE_QUEUE, &mut bad_q_out),
            E_INVALIDARG
        );
        assert!(bad_q_out.is_null());

        // Create valid memory queue & status array for fuzz loop.
        let ok_desc = DStorageQueueDesc {
            source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
            capacity: 64,
            ..Default::default()
        };
        let mut queue_raw = ptr::null_mut();
        assert_eq!(
            create_q(factory_raw, &ok_desc, &IID_IDSTORAGE_QUEUE1, &mut queue_raw),
            S_OK
        );
        let mut status_raw = ptr::null_mut();
        assert_eq!(
            create_status(
                factory_raw,
                21,
                ptr::null(),
                &IID_IDSTORAGE_STATUS_ARRAY,
                &mut status_raw
            ),
            S_OK
        );

        let enq_req: FnEnqReq = vslot(queue_raw, 3);
        let enq_status: FnEnqStatus = vslot(queue_raw, 4);
        let submit: FnSubmit = vslot(queue_raw, 6);
        let cancel: FnCancel = vslot(queue_raw, 7);
        let err_rec: FnErrRec = vslot(queue_raw, 10);
        let query: FnQuery = vslot(queue_raw, 11);
        let is_comp: FnIsComp = vslot(status_raw, 3);
        let get_hr: FnGetHr = vslot(status_raw, 4);

        // Non-canonical pointers to queue methods must not crash.
        for &bad in &bad_addrs {
            enq_req(queue_raw, bad as *const DStorageRequestRaw);
            err_rec(queue_raw, bad as *mut DStorageErrorRecord);
            query(queue_raw, bad as *mut DStorageQueueInfo);
        }

        // 3. 1,000 deterministic structured + mutated cases.
        let mut rng = SplitMix64::new(0x0751_D570_CAFE_0001);
        let seed_payload: Vec<u8> = (0..192u8)
            .map(|i| i.wrapping_mul(37).wrapping_add(11))
            .collect();
        let seed_stream = build_gdeflate_stored(&[&seed_payload]);
        let mut dst_buf = vec![0u8; 256];

        for i in 0..1000usize {
            // (a) GDeflate header & stream fuzzing.
            let gdef_buf: Vec<u8> = match i % 5 {
                0 => {
                    let mut m = seed_stream.clone();
                    let flips = 1 + rng.next_usize(6);
                    for _ in 0..flips {
                        let pos = rng.next_usize(m.len());
                        m[pos] ^= (rng.next_u64() & 0xFF) as u8;
                    }
                    m
                }
                1 => {
                    let cut = rng.next_usize(seed_stream.len().max(1));
                    seed_stream[..cut].to_vec()
                }
                2 => {
                    // Valid magic + arbitrary num_tiles / flags / offset table.
                    let len = 8 + rng.next_usize(96);
                    let mut m = vec![0u8; len];
                    rng.fill_bytes(&mut m);
                    m[0] = 0x04;
                    m[1] = 0xFB;
                    m
                }
                3 => {
                    // Valid stored stream with varying small payload length.
                    let plen = 1 + rng.next_usize(128);
                    let mut p = vec![0u8; plen];
                    rng.fill_bytes(&mut p);
                    build_gdeflate_stored(&[&p])
                }
                _ => {
                    let len = rng.next_usize(128);
                    let mut m = vec![0u8; len];
                    rng.fill_bytes(&mut m);
                    m
                }
            };
            let _ = GDeflateStreamHeader::parse(&gdef_buf)
                .and_then(GDeflateStreamHeader::total_uncompressed_size);
            let exp_sz = if i % 4 == 0 { 0 } else { rng.next_u32() };
            let _ = decode_gdeflate_stream(&gdef_buf, exp_sz);

            // (b) DirectStorage queue request fuzzing (every 20th iteration submits & verifies).
            let src_mode = i % 4;
            let dst_mode = (i / 4) % 4;
            let comp = match i % 3 {
                0 => DSTORAGE_COMPRESSION_FORMAT_NONE,
                1 => DSTORAGE_COMPRESSION_FORMAT_GDEFLATE,
                _ => (rng.next_u64() & 0xFF) as u8,
            };
            let src_type = if src_mode == 0 {
                DSTORAGE_REQUEST_SOURCE_MEMORY
            } else {
                DSTORAGE_REQUEST_SOURCE_FILE
            };
            let dst_type = match dst_mode {
                0 => DSTORAGE_REQUEST_DESTINATION_MEMORY,
                1 => DSTORAGE_REQUEST_DESTINATION_BUFFER,
                2 => DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION,
                _ => rng.next_u64() & 0x7F,
            };
            let source_words = if src_mode == 0 {
                [
                    seed_stream.as_ptr() as usize as u64,
                    seed_stream.len() as u64,
                    0,
                ]
            } else {
                [
                    bad_addrs[i % bad_addrs.len()] as u64,
                    rng.next_u64(),
                    rng.next_u64(),
                ]
            };
            let destination_words = if dst_mode == 0 {
                [
                    dst_buf.as_mut_ptr() as usize as u64,
                    dst_buf.len() as u64,
                    0,
                    0,
                    0,
                ]
            } else if dst_mode == 2 {
                // Inverted texture region box (right < left)
                [
                    bad_addrs[i % bad_addrs.len()] as u64,
                    (100u64 << 32),
                    (50u64) | (20u64 << 32),
                    (10u64) | (5u64 << 32),
                    1u64,
                ]
            } else {
                [
                    bad_addrs[i % bad_addrs.len()] as u64,
                    rng.next_u64(),
                    rng.next_u64(),
                    rng.next_u64(),
                    rng.next_u64(),
                ]
            };
            let req = DStorageRequestRaw {
                options: DStorageRequestOptions {
                    compression_and_reserved: u64::from(comp),
                    source_and_dest_flags: src_type | (dst_type << 1),
                },
                source_words,
                destination_words,
                uncompressed_size: if i % 5 == 0 {
                    0
                } else {
                    seed_payload.len() as u32
                },
                _pad: 0,
                cancellation_tag: i as u64,
                name: bad_addrs[i % bad_addrs.len()] as u64,
            };
            enq_req(queue_raw, &req);
            if i % 17 == 0 {
                cancel(queue_raw, 0xFF, i as u64);
            }
            if i % 50 == 49 {
                let slot = (i / 50) as u32;
                enq_status(queue_raw, status_raw, slot);
                submit(queue_raw);
                let deadline = Instant::now() + Duration::from_secs(5);
                while !is_comp(status_raw, slot) && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(1));
                }
                assert!(is_comp(status_raw, slot));
                let _ = get_hr(status_raw, slot);
                let mut qinfo = DStorageQueueInfo::default();
                query(queue_raw, &mut qinfo);
                let mut erec = DStorageErrorRecord::default();
                err_rec(queue_raw, &mut erec);
            }
        }

        // Verify a clean valid Memory -> Memory GDeflate stored request still succeeds after fuzzing.
        let mut final_dst = vec![0u8; seed_payload.len()];
        let ok_req = DStorageRequestRaw {
            options: DStorageRequestOptions {
                compression_and_reserved: u64::from(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE),
                source_and_dest_flags: DSTORAGE_REQUEST_SOURCE_MEMORY
                    | (DSTORAGE_REQUEST_DESTINATION_MEMORY << 1),
            },
            source_words: [
                seed_stream.as_ptr() as usize as u64,
                seed_stream.len() as u64,
                0,
            ],
            destination_words: [
                final_dst.as_mut_ptr() as usize as u64,
                final_dst.len() as u64,
                0,
                0,
                0,
            ],
            uncompressed_size: seed_payload.len() as u32,
            ..Default::default()
        };
        enq_req(queue_raw, &ok_req);
        enq_status(queue_raw, status_raw, 20);
        submit(queue_raw);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !is_comp(status_raw, 20) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(is_comp(status_raw, 20));
        assert_eq!(get_hr(status_raw, 20), S_OK);
        assert_eq!(final_dst, seed_payload);

        // Clean up unused Win32ByHandleFileInformation type import check.
        let _fi = Win32ByHandleFileInformation::default();

        assert_eq!(release(status_raw), 0);
        assert_eq!(release(queue_raw), 0);
        assert_eq!(release(factory_raw), 0);
    }
    assert_eq!(ds.leaked_com_object_count(), 0);
}

fn build_seed_dxbc() -> Vec<u8> {
    // Minimal ISGN (1 param: POSITION0)
    let mut isgn = Vec::new();
    isgn.extend_from_slice(&1u32.to_le_bytes()); // elem_count
    isgn.extend_from_slice(&8u32.to_le_bytes()); // header_off
    isgn.extend_from_slice(&(8u32 + 24u32).to_le_bytes()); // name_off = 32
    isgn.extend_from_slice(&0u32.to_le_bytes()); // semantic_index
    isgn.extend_from_slice(&0u32.to_le_bytes()); // sv_type
    isgn.extend_from_slice(&3u32.to_le_bytes()); // float32
    isgn.extend_from_slice(&0u32.to_le_bytes()); // register
    isgn.extend_from_slice(&[0x0F, 0x0F, 0, 0]); // mask, rw_mask, pad
    isgn.extend_from_slice(b"POSITION\0");

    // Minimal OSGN (1 param: SV_Position)
    let mut osgn = Vec::new();
    osgn.extend_from_slice(&1u32.to_le_bytes());
    osgn.extend_from_slice(&8u32.to_le_bytes());
    osgn.extend_from_slice(&(8u32 + 24u32).to_le_bytes());
    osgn.extend_from_slice(&0u32.to_le_bytes());
    osgn.extend_from_slice(&1u32.to_le_bytes());
    osgn.extend_from_slice(&3u32.to_le_bytes());
    osgn.extend_from_slice(&0u32.to_le_bytes());
    osgn.extend_from_slice(&[0x0F, 0x00, 0, 0]);
    osgn.extend_from_slice(b"SV_Position\0");

    // Minimal RDEF (1 CB, 1 RB, vs_5_0)
    let mut rdef = Vec::new();
    let cb_off = 28u32;
    let rb_off = cb_off + 24;
    let name_off = rb_off + 32;
    let creator_off = name_off + 7; // "Params\0"
    rdef.extend_from_slice(&1u32.to_le_bytes()); // cb_count
    rdef.extend_from_slice(&cb_off.to_le_bytes());
    rdef.extend_from_slice(&1u32.to_le_bytes()); // rb_count
    rdef.extend_from_slice(&rb_off.to_le_bytes());
    rdef.extend_from_slice(&((1u32 << 16) | 0x0500u32).to_le_bytes()); // vs_5_0
    rdef.extend_from_slice(&0u32.to_le_bytes()); // flags
    rdef.extend_from_slice(&creator_off.to_le_bytes());
    // CB entry (24 bytes)
    rdef.extend_from_slice(&name_off.to_le_bytes());
    rdef.extend_from_slice(&0u32.to_le_bytes());
    rdef.extend_from_slice(&1u32.to_le_bytes());
    rdef.extend_from_slice(&0u32.to_le_bytes());
    rdef.extend_from_slice(&64u32.to_le_bytes());
    rdef.extend_from_slice(&0u32.to_le_bytes());
    // RB entry (32 bytes)
    rdef.extend_from_slice(&name_off.to_le_bytes());
    rdef.extend_from_slice(&0u32.to_le_bytes());
    rdef.extend_from_slice(&0u32.to_le_bytes());
    rdef.extend_from_slice(&0u32.to_le_bytes());
    rdef.extend_from_slice(&0u32.to_le_bytes());
    rdef.extend_from_slice(&0u32.to_le_bytes());
    rdef.extend_from_slice(&1u32.to_le_bytes());
    rdef.extend_from_slice(&0u32.to_le_bytes());
    rdef.extend_from_slice(b"Params\0");
    rdef.extend_from_slice(b"Entry751 Test\0");

    // Minimal SHEX (`vs_5_0`, mov + ret)
    let shex_words: [u32; 4] = [0x0001_0050, 4, (1 << 24) | 0x36, (1 << 24) | 0x3E];
    let mut shex = Vec::with_capacity(16);
    for w in shex_words {
        shex.extend_from_slice(&w.to_le_bytes());
    }
    let stat = vec![0u8; 148];

    build_dxbc_container_md5(
        1,
        0,
        &[
            (b"RDEF", &rdef),
            (b"STAT", &stat),
            (b"ISGN", &isgn),
            (b"OSGN", &osgn),
            (b"SHEX", &shex),
            (b"PRIV", b"priv-data"),
            (b"SDBG", b"dbg-data"),
            (b"RTS0", b"rts0-data"),
        ],
    )
    .expect("build seed DXBC")
}

#[test]
fn entry751_d3dcompiler_1000_case_dxbc_reflect_strip_blob_fuzz_hardening() {
    let seed_dxbc = build_seed_dxbc();
    assert!(verify_dxbc_md5(&seed_dxbc));

    // 1. Targeted regression: overlapping-chunk DXBC amplification bomb (256 aliases of same chunk).
    {
        let chunk_count = 256u32;
        let table_end = 32 + (chunk_count as usize) * 4;
        let payload_len = 4096usize;
        let total_size = table_end + 8 + payload_len;
        let mut bomb = vec![0u8; total_size];
        bomb[0..4].copy_from_slice(b"DXBC");
        bomb[20..22].copy_from_slice(&1u16.to_le_bytes());
        bomb[24..28].copy_from_slice(&(total_size as u32).to_le_bytes());
        bomb[28..32].copy_from_slice(&chunk_count.to_le_bytes());
        for i in 0..chunk_count as usize {
            bomb[32 + i * 4..36 + i * 4].copy_from_slice(&(table_end as u32).to_le_bytes());
        }
        bomb[table_end..table_end + 4].copy_from_slice(b"PRIV");
        bomb[table_end + 4..table_end + 8].copy_from_slice(&(payload_len as u32).to_le_bytes());
        let digest = compute_dxbc_md5(&bomb[20..]);
        bomb[4..20].copy_from_slice(&digest);
        assert_eq!(parse_dxbc_view(&bomb), Err(E_INVALIDARG));
        assert_eq!(strip_dxbc_shader_bytes(&bomb, 0), Err(E_INVALIDARG));
    }

    // 2. Targeted regression: RD11 extended RDEF with cb_offset overlapping the 60-byte header.
    {
        let mut rdef = Vec::new();
        rdef.extend_from_slice(&1u32.to_le_bytes()); // cb_count = 1
        rdef.extend_from_slice(&32u32.to_le_bytes()); // cb_offset = 32 (< 60 RD11 header!)
        rdef.extend_from_slice(&0u32.to_le_bytes()); // rb_count
        rdef.extend_from_slice(&0u32.to_le_bytes()); // rb_offset
        rdef.extend_from_slice(&((5u32 << 16) | 0x0501u32).to_le_bytes()); // cs_5_1
        rdef.extend_from_slice(&0u32.to_le_bytes());
        rdef.extend_from_slice(&0u32.to_le_bytes());
        rdef.extend_from_slice(b"RD11");
        rdef.extend_from_slice(&[0u8; 64]);
        let bad_rd11 = build_dxbc_container_md5(1, 0, &[(b"RDEF", &rdef)]).unwrap();
        let mut out_refl = ptr::null_mut();
        assert_eq!(
            unsafe {
                D3DReflect(
                    bad_rd11.as_ptr().cast(),
                    bad_rd11.len(),
                    &IID_ID3D12_SHADER_REFLECTION,
                    &mut out_refl,
                )
            },
            E_INVALIDARG
        );
        assert!(out_refl.is_null());
    }

    // 3. Targeted regression: non-canonical x86_64 pointers rejected across all COM entrypoints.
    let bad_addrs: [usize; 5] = [
        0,
        0x1000,
        0x0000_7FFF_FFFF_FFFF,
        0x645f_3fa8_0000_0000,
        0xFFFF_8000_0000_0000,
    ];
    type FnRelease = abi_fn!(fn(*mut c_void) -> u32);
    type FnGetDesc = abi_fn!(fn(*mut c_void, *mut D3dShaderDesc) -> i32);
    type FnGetCbIdx = abi_fn!(fn(*mut c_void, u32) -> *mut c_void);
    type FnGetCbName = abi_fn!(fn(*mut c_void, *const u8) -> *mut c_void);
    type FnGetRbDesc = abi_fn!(fn(*mut c_void, u32, *mut c_void) -> i32);
    type FnGetSigDesc = abi_fn!(fn(*mut c_void, u32, *mut D3dSignatureParameterDesc) -> i32);
    type FnGetMinFl = abi_fn!(fn(*mut c_void, *mut u32) -> i32);
    type FnGetTg = abi_fn!(fn(*mut c_void, *mut u32, *mut u32, *mut u32) -> u32);
    type FnCbGetDesc = abi_fn!(fn(*mut c_void, *mut D3dShaderBufferDesc) -> i32);

    unsafe {
        for &bad in &bad_addrs {
            assert_eq!(
                D3DCreateBlob(64, bad as *mut *mut D3dBlobComObject),
                E_INVALIDARG
            );
            let mut blob = ptr::null_mut();
            assert_eq!(
                D3DGetBlobPart(
                    bad as *const c_void,
                    64,
                    D3D_BLOB_INPUT_SIGNATURE_BLOB,
                    0,
                    &mut blob
                ),
                E_INVALIDARG
            );
            assert_eq!(
                D3DGetBlobPart(
                    seed_dxbc.as_ptr().cast(),
                    seed_dxbc.len(),
                    D3D_BLOB_INPUT_SIGNATURE_BLOB,
                    0,
                    bad as *mut *mut D3dBlobComObject
                ),
                E_INVALIDARG
            );
            assert_eq!(
                D3DStripShader(bad as *const c_void, 64, 0, &mut blob),
                E_INVALIDARG
            );
            assert_eq!(
                D3DStripShader(
                    seed_dxbc.as_ptr().cast(),
                    seed_dxbc.len(),
                    0,
                    bad as *mut *mut D3dBlobComObject
                ),
                E_INVALIDARG
            );
            let mut refl = ptr::null_mut();
            assert_eq!(
                D3DReflect(
                    seed_dxbc.as_ptr().cast(),
                    seed_dxbc.len(),
                    &IID_ID3D12_SHADER_REFLECTION,
                    bad as *mut *mut c_void
                ),
                E_POINTER
            );
            assert_eq!(
                D3DReflect(
                    seed_dxbc.as_ptr().cast(),
                    seed_dxbc.len(),
                    bad as *const Guid,
                    &mut refl
                ),
                E_INVALIDARG
            );
            assert_eq!(
                D3DReflect(
                    bad as *const c_void,
                    64,
                    &IID_ID3D12_SHADER_REFLECTION,
                    &mut refl
                ),
                E_INVALIDARG
            );
        }

        // Reflection method non-canonical pointer guards.
        let mut refl = ptr::null_mut();
        assert_eq!(
            D3DReflect(
                seed_dxbc.as_ptr().cast(),
                seed_dxbc.len(),
                &IID_ID3D12_SHADER_REFLECTION,
                &mut refl
            ),
            S_OK
        );
        let get_desc: FnGetDesc = vslot(refl, 3);
        let get_cb_idx: FnGetCbIdx = vslot(refl, 4);
        let get_cb_name: FnGetCbName = vslot(refl, 5);
        let get_rb_desc: FnGetRbDesc = vslot(refl, 6);
        let get_in: FnGetSigDesc = vslot(refl, 7);
        let get_min_fl: FnGetMinFl = vslot(refl, 19);
        let get_tg: FnGetTg = vslot(refl, 20);
        let rel_refl: FnRelease = vslot(refl, 2);

        for &bad in &bad_addrs {
            assert_eq!(get_desc(refl, bad as *mut D3dShaderDesc), E_INVALIDARG);
            assert_eq!(get_rb_desc(refl, 0, bad as *mut c_void), E_INVALIDARG);
            assert_eq!(
                get_in(refl, 0, bad as *mut D3dSignatureParameterDesc),
                E_INVALIDARG
            );
            assert_eq!(get_min_fl(refl, bad as *mut u32), E_INVALIDARG);
            let _ = get_tg(refl, bad as *mut u32, bad as *mut u32, bad as *mut u32);
            let cb_sent = get_cb_name(refl, bad as *const u8);
            let cb_get_desc: FnCbGetDesc = vslot(cb_sent, 0);
            let mut cb_desc = std::mem::zeroed::<D3dShaderBufferDesc>();
            assert_ne!(cb_get_desc(cb_sent, &mut cb_desc), S_OK);
        }
        let cb0 = get_cb_idx(refl, 0);
        let cb_get_desc: FnCbGetDesc = vslot(cb0, 0);
        for &bad in &bad_addrs {
            assert_eq!(
                cb_get_desc(cb0, bad as *mut D3dShaderBufferDesc),
                E_INVALIDARG
            );
        }
        assert_eq!(rel_refl(refl), 0);
    }

    // 4. 1,000 deterministic structured + mutated DXBC cases.
    let mut rng = SplitMix64::new(0x0751_D3DC_BEEF_0002);
    let parts = [
        D3D_BLOB_INPUT_SIGNATURE_BLOB,
        D3D_BLOB_OUTPUT_SIGNATURE_BLOB,
        D3D_BLOB_INPUT_AND_OUTPUT_SIGNATURE_BLOB,
        D3D_BLOB_PATCH_CONSTANT_SIGNATURE_BLOB,
        D3D_BLOB_ALL_SIGNATURE_BLOB,
        D3D_BLOB_ROOT_SIGNATURE,
        D3D_BLOB_DEBUG_INFO,
        D3D_BLOB_PRIVATE_DATA,
        0x7FFF_FFFF,
    ];
    let strip_mask = D3DCOMPILER_STRIP_REFLECTION_DATA
        | D3DCOMPILER_STRIP_DEBUG_INFO
        | D3DCOMPILER_STRIP_TEST_BLOBS
        | D3DCOMPILER_STRIP_PRIVATE_DATA
        | D3DCOMPILER_STRIP_ROOT_SIGNATURE;

    for i in 0..1000usize {
        let buf: Vec<u8> = match i % 5 {
            0 => {
                let mut m = seed_dxbc.clone();
                let flips = 1 + rng.next_usize(10);
                for _ in 0..flips {
                    let pos = rng.next_usize(m.len());
                    m[pos] ^= (rng.next_u64() & 0xFF) as u8;
                }
                m
            }
            1 => {
                let cut = rng.next_usize(seed_dxbc.len().max(1));
                seed_dxbc[..cut].to_vec()
            }
            2 => {
                let len = 32 + rng.next_usize(96);
                let mut m = vec![0u8; len];
                rng.fill_bytes(&mut m);
                m[0..4].copy_from_slice(b"DXBC");
                m
            }
            3 => {
                let tags = [
                    b"ISGN", b"ISG1", b"OSGN", b"OSG5", b"RDEF", b"STAT", b"SHEX", b"SFI0",
                ];
                let tag = tags[i % tags.len()];
                let plen = rng.next_usize(160);
                let mut payload = vec![0u8; plen];
                rng.fill_bytes(&mut payload);
                build_dxbc_container_md5(1, 0, &[(tag, &payload)]).unwrap_or_default()
            }
            _ => {
                let len = rng.next_usize(160);
                let mut m = vec![0u8; len];
                rng.fill_bytes(&mut m);
                m
            }
        };

        let _ = parse_dxbc_view(&buf);
        let _ = verify_dxbc_md5(&buf);
        let _ = extract_dxbc_chunk(&buf, b"RDEF");
        let part = parts[i % parts.len()];
        let flags = if i % 11 == 0 { 1 } else { 0 };
        let _ = get_dxbc_blob_part_bytes(&buf, part, flags);
        let sflags = rng.next_u32() & (if i % 13 == 0 { u32::MAX } else { strip_mask });
        let _ = strip_dxbc_shader_bytes(&buf, sflags);

        unsafe {
            let mut blob: *mut D3dBlobComObject = ptr::null_mut();
            let hr_part = match i % 4 {
                0 => D3DGetBlobPart(buf.as_ptr().cast(), buf.len(), part, flags, &mut blob),
                1 => D3DGetInputSignatureBlob(buf.as_ptr().cast(), buf.len(), &mut blob),
                2 => D3DGetOutputSignatureBlob(buf.as_ptr().cast(), buf.len(), &mut blob),
                _ => D3DGetInputAndOutputSignatureBlob(buf.as_ptr().cast(), buf.len(), &mut blob),
            };
            if hr_part == S_OK {
                assert!(!blob.is_null());
                let rel: FnRelease = vslot(blob.cast(), 2);
                assert_eq!(rel(blob.cast()), 0);
            } else {
                assert!(blob.is_null());
            }

            let mut stripped: *mut D3dBlobComObject = ptr::null_mut();
            let hr_strip = D3DStripShader(buf.as_ptr().cast(), buf.len(), sflags, &mut stripped);
            if hr_strip == S_OK {
                assert!(!stripped.is_null());
                let rel: FnRelease = vslot(stripped.cast(), 2);
                assert_eq!(rel(stripped.cast()), 0);
            } else {
                assert!(stripped.is_null());
            }

            let mut refl: *mut c_void = ptr::null_mut();
            let iid = match i % 3 {
                0 => &IID_ID3D12_SHADER_REFLECTION,
                1 => &IID_ID3D11_SHADER_REFLECTION,
                _ => &IID_ID3DBLOB,
            };
            let hr_refl = D3DReflect(buf.as_ptr().cast(), buf.len(), iid, &mut refl);
            if hr_refl == S_OK {
                assert!(!refl.is_null());
                let get_desc: FnGetDesc = vslot(refl, 3);
                let get_rb: FnGetRbDesc = vslot(refl, 6);
                let get_in: FnGetSigDesc = vslot(refl, 7);
                let rel: FnRelease = vslot(refl, 2);
                let mut desc = std::mem::zeroed::<D3dShaderDesc>();
                assert_eq!(get_desc(refl, &mut desc), S_OK);
                let mut sig = std::mem::zeroed::<D3dSignatureParameterDesc>();
                let _ = get_in(refl, 0, &mut sig);
                if i % 3 == 0 {
                    let mut rb12 = std::mem::zeroed::<D3d12ShaderInputBindDesc>();
                    let _ = get_rb(refl, 0, (&mut rb12 as *mut D3d12ShaderInputBindDesc).cast());
                } else {
                    let mut rb11 = std::mem::zeroed::<D3d11ShaderInputBindDesc>();
                    let _ = get_rb(refl, 0, (&mut rb11 as *mut D3d11ShaderInputBindDesc).cast());
                }
                assert_eq!(rel(refl), 0);
            } else {
                assert!(refl.is_null());
            }
        }
    }
}

#[test]
fn entry751_winsock_1000_case_sockaddr_io_dns_opts_fuzz_hardening() {
    let rec = test_recorder("entry751-winsock-fuzz");
    let ws = WinsockSandbox::new();
    ws.wsa_startup(WINSOCK_VERSION_2_2, &rec).unwrap();

    // 1. Targeted regressions for Winsock2 hardening.
    let udp_rx = ws.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP, &rec);
    let udp_tx = ws.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP, &rec);
    assert_ne!(udp_rx, INVALID_SOCKET);
    assert_ne!(udp_tx, INVALID_SOCKET);
    assert_eq!(
        ws.bind(udp_rx, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
        WSA_SUCCESS
    );
    let udp_addr = ws.bound_addr(udp_rx).unwrap();

    // (a) select(Some(Duration::MAX)) and poll(i32::MAX) must not panic on Instant::now() + d.
    let ready = ws
        .select(&[], &[udp_tx], &[], Some(Duration::MAX), &rec)
        .expect("select with Duration::MAX must not panic");
    assert_eq!(ready.write, vec![udp_tx]);
    let mut poll_fds = [(udp_tx, POLLOUT, 0i16)];
    assert_eq!(ws.poll(&mut poll_fds, i32::MAX, &rec), Ok(1));

    // (b) Oversized UDP datagram (> MAX_UDP_DATAGRAM_BYTES) rejected with WSAEMSGSIZE.
    let huge_udp = vec![0x42u8; MAX_UDP_DATAGRAM_BYTES + 1];
    assert_eq!(ws.sendto(udp_tx, &huge_udp, udp_addr, &rec), SOCKET_ERROR);
    assert_eq!(ws.get_last_error(), WSAEMSGSIZE);

    // (c) UDP inbox cap enforced (MAX_UDP_INBOX_PACKETS -> WSAENOBUFS).
    for _ in 0..MAX_UDP_INBOX_PACKETS {
        assert_eq!(ws.sendto(udp_tx, b"p", udp_addr, &rec), 1);
    }
    assert_eq!(ws.sendto(udp_tx, b"overflow", udp_addr, &rec), SOCKET_ERROR);
    assert_eq!(ws.get_last_error(), WSAENOBUFS);
    assert_eq!(ws.closesocket(udp_rx, &rec), WSA_SUCCESS);
    assert_eq!(ws.closesocket(udp_tx, &rec), WSA_SUCCESS);

    // (d) setsockopt size and entry caps enforced.
    let s_opt = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
    let huge_opt = vec![1u8; MAX_SOCKOPT_BYTES + 1];
    assert_eq!(
        ws.set_sock_opt(s_opt, 0xFFFF, 1, &huge_opt, &rec),
        SOCKET_ERROR
    );
    assert_eq!(ws.get_last_error(), WSAEINVAL);
    for k in 0..MAX_SOCKOPT_ENTRIES as i32 {
        assert_eq!(
            ws.set_sock_opt(s_opt, 0xFFFF, 0x3000 + k, &[1, 0, 0, 0], &rec),
            WSA_SUCCESS
        );
    }
    assert_eq!(
        ws.set_sock_opt(
            s_opt,
            0xFFFF,
            0x3000 + MAX_SOCKOPT_ENTRIES as i32,
            &[1, 0, 0, 0],
            &rec
        ),
        SOCKET_ERROR
    );
    assert_eq!(ws.get_last_error(), WSAENOBUFS);
    assert_eq!(ws.closesocket(s_opt, &rec), WSA_SUCCESS);

    // (e) AF_UNIX path length / embedded NUL rejection.
    let u_sock = ws.socket(AF_UNIX, SOCK_STREAM, 0, &rec);
    let long_path = "a".repeat(120);
    assert_eq!(ws.bind_unix_path(u_sock, &long_path, &rec), SOCKET_ERROR);
    assert_eq!(ws.get_last_error(), WSAEINVAL);
    assert_eq!(ws.bind_unix_path(u_sock, "bad\0path", &rec), SOCKET_ERROR);
    assert_eq!(ws.get_last_error(), WSAEINVAL);
    assert_eq!(ws.closesocket(u_sock, &rec), WSA_SUCCESS);

    // (f) try_pop_accept_into self-accept and connect-on-listening-socket rejected cleanly.
    let lst = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
    assert_eq!(
        ws.bind(lst, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
        WSA_SUCCESS
    );
    let laddr = ws.bound_addr(lst).unwrap();
    assert_eq!(ws.listen(lst, 4, &rec), WSA_SUCCESS);
    assert_eq!(ws.try_pop_accept_into(lst, lst, &rec), Err(WSAEINVAL));
    assert_eq!(ws.connect(lst, laddr, &rec), SOCKET_ERROR);
    assert_eq!(ws.get_last_error(), WSAEINVAL);
    assert_eq!(ws.closesocket(lst, &rec), WSA_SUCCESS);

    // (g) getaddrinfo oversized hostname/service and NUL byte rejection.
    let long_host = "x".repeat(300);
    assert_eq!(
        ws.getaddrinfo(Some(&long_host), Some("80"), AF_UNSPEC, SOCK_STREAM, &rec),
        Err(WSAEHOSTUNREACH)
    );
    assert_eq!(
        ws.getaddrinfo(
            Some("local\0host"),
            Some("80"),
            AF_UNSPEC,
            SOCK_STREAM,
            &rec
        ),
        Err(WSAEHOSTUNREACH)
    );
    let long_svc = "9".repeat(80);
    assert_eq!(
        ws.getaddrinfo(
            Some("localhost"),
            Some(&long_svc),
            AF_UNSPEC,
            SOCK_STREAM,
            &rec
        ),
        Err(WSAEINVAL)
    );

    // 2. 1,000 deterministic structured + mutated Winsock2 cases.
    let mut rng = SplitMix64::new(0x0751_50C4_DEAD_0003);
    let s4 = ws.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP, &rec);
    let s6 = ws.socket(AF_INET6, SOCK_DGRAM, IPPROTO_UDP, &rec);
    assert_eq!(ws.ioctlsocket(s4, FIONBIO, 1, &rec), Ok(1));
    assert_eq!(ws.ioctlsocket(s6, FIONBIO, 1, &rec), Ok(1));

    for i in 0..1000usize {
        let len = rng.next_usize(140);
        let mut raw = vec![0u8; len];
        rng.fill_bytes(&mut raw);
        // Bias 30% of cases to valid AF_INET / AF_INET6 / AF_UNIX families.
        if raw.len() >= 2 && i % 3 == 0 {
            let fam = match i % 9 {
                0 => AF_INET as u16,
                3 => AF_INET6 as u16,
                _ => AF_UNIX as u16,
            };
            raw[0..2].copy_from_slice(&fam.to_le_bytes());
        }

        if let Ok(addr) = SandboxSockAddr::from_sockaddr_bytes(&raw) {
            let is_lo = addr.is_loopback();
            let is_unspec = addr.is_unspecified();
            let _ = addr.to_ipv4_mapped();
            let _ = addr.to_v6_mapped();
            let target_sock = if addr.family() == AF_INET { s4 } else { s6 };
            let rc_conn = ws.connect(target_sock, addr, &rec);
            if !is_lo {
                assert_eq!(rc_conn, SOCKET_ERROR, "external connect must be blocked");
                assert_eq!(ws.get_last_error(), WSAEHOSTUNREACH);
            }
            let rc_send = ws.sendto(target_sock, &raw[..len.min(64)], addr, &rec);
            if !is_lo && !is_unspec {
                assert_eq!(rc_send, SOCKET_ERROR, "external sendto must be blocked");
                assert_eq!(ws.get_last_error(), WSAEHOSTUNREACH);
            }
        }

        let _ = parse_sockaddr_un_path(&raw);
        let mut out_un = vec![0u8; rng.next_usize(128)];
        let lossy = String::from_utf8_lossy(&raw);
        let _ = write_sockaddr_un_path(&mut out_un, &lossy);

        // DNS sandbox enforcement + option/ioctl/select/poll fuzzing.
        let svc_opt = match i % 5 {
            0 => Some("http"),
            1 => Some("https"),
            2 => Some("8080"),
            3 => Some(lossy.as_ref()),
            _ => None,
        };
        let af_hint = [AF_UNSPEC, AF_INET, AF_INET6, 99][i % 4];
        let _ = ws.getaddrinfo(Some(&lossy), svc_opt, af_hint, SOCK_STREAM, &rec);

        let handle = if i % 4 == 0 {
            s4
        } else if i % 4 == 1 {
            s6
        } else {
            rng.next_u64()
        };
        let _ = ws.set_sock_opt(handle, IPPROTO_IPV6, IPV6_V6ONLY, &raw[..len.min(16)], &rec);
        let _ = ws.get_sock_opt(handle, 0xFFFF, 0x1007, &rec);
        let _ = ws.ioctlsocket(handle, FIONREAD, 0, &rec);
        let _ = ws.peer_addr(handle, &rec);
        let _ = ws.recv(handle, rng.next_usize(128), &rec);
        let _ = ws.recvfrom(handle, rng.next_usize(128), &rec);
        let _ = ws.select(&[handle], &[s4], &[s6], Some(Duration::ZERO), &rec);
        let mut pfds = [(handle, POLLIN | POLLOUT, 0i16)];
        let _ = ws.poll(&mut pfds, 0, &rec);
    }

    assert_eq!(ws.closesocket(s4, &rec), WSA_SUCCESS);
    assert_eq!(ws.closesocket(s6, &rec), WSA_SUCCESS);
    assert_eq!(ws.wsa_cleanup(&rec), WSA_SUCCESS);
}
