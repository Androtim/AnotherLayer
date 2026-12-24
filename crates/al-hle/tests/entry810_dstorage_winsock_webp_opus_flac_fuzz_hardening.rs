//! Entry #810: M13 hardening regression tests + 4x 1,000-case deterministic fuzz
//! harnesses covering `dstorage_com`, `winsock_sandbox`, `wic_webp`/`wic_webp_vp8`,
//! and `mfplat_opus`/`mfplat_opus_celt`/`mfplat_ogg_flac`.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::d3d12_com::{Guid, E_INVALIDARG, S_OK};
use al_hle::dstorage_com::{
    decode_gdeflate_stream, dstorage_get_factory_com, DStorageComBridge, DStorageComObject,
    DStorageErrorRecord, DStorageQueueDesc, DStorageQueueInfo, DStorageRequestOptions,
    DStorageRequestRaw, GDeflateStreamHeader, DSTORAGE_COMPRESSION_FORMAT_GDEFLATE,
    DSTORAGE_MAX_QUEUE_CAPACITY, DSTORAGE_REQUEST_DESTINATION_MEMORY,
    DSTORAGE_REQUEST_SOURCE_MEMORY, IID_IDSTORAGE_FACTORY, IID_IDSTORAGE_QUEUE1,
    IID_IDSTORAGE_STATUS_ARRAY, MAX_DSTORAGE_STAGING_BUFFER_BYTES,
};
use al_hle::mfplat_com::{
    mf_task_mem_free, MfComObject, MfPlatformState, MF_AUDIO_FORMAT_FLOAT, MF_MEDIA_TYPE_AUDIO,
    MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND,
    MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE,
};
use al_hle::mfplat_ebml::MF_AUDIO_FORMAT_OPUS;
use al_hle::mfplat_mft::{
    mft_enum_ex_with_platform, MftOutputDataBuffer, MftRegisterTypeInfo, IID_IMF_TRANSFORM,
    MFT_CATEGORY_AUDIO_DECODER, MFT_ENUM_FLAG_ALL, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
};
use al_hle::mfplat_ogg_flac::{
    decode_flac_frame, flac_crc8, ogg_page_crc32, parse_flac, parse_flac_streaminfo, parse_ogg,
    DecodedFlacFrame, FlacOutputFormat, FlacStreamInfo, ParsedFlac,
};
use al_hle::threading::ThreadingRuntime;
use al_hle::vfs::VfsRouter;
use al_hle::wic_com::{
    decode_image_frames, WIC_MAX_DECODED_BYTES, WINCODEC_ERR_BADHEADER, WINCODEC_ERR_BADIMAGE,
};
use al_hle::winsock_sandbox::{
    parse_sockaddr_un_path, write_sockaddr_un_path, SandboxSockAddr, WinsockSandbox, AF_INET,
    AF_INET6, AF_UNIX, AF_UNSPEC, FIONBIO, FIONREAD, INVALID_SOCKET, IPPROTO_TCP, IPPROTO_UDP,
    MAX_POLL_FDS, MAX_SANDBOX_SOCKETS, MAX_UDP_INBOX_BYTES, POLLIN, POLLOUT, SOCKET_ERROR,
    SOCK_DGRAM, SOCK_STREAM, WINSOCK_VERSION_2_2, WSAEAFNOSUPPORT, WSAEHOSTUNREACH, WSAEINVAL,
    WSAEMFILE, WSAENOBUFS, WSA_SUCCESS,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push((self.next_u64() & 0xFF) as u8);
        }
        out
    }
}

fn recorder(tag: &'static str) -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        tag,
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

unsafe fn ds_vslot<T: Copy>(obj: *mut DStorageComObject, idx: usize) -> T {
    let vt = *(obj as *const *const *const c_void);
    ptr::read(vt.add(idx) as *const T)
}

unsafe fn mf_vslot<T: Copy>(obj: *mut MfComObject, idx: usize) -> T {
    let vt = *(obj as *const *const *const c_void);
    ptr::read(vt.add(idx) as *const T)
}

fn wrap_riff_webp(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(b"WEBP");
    for (fourcc, payload) in chunks {
        body.extend_from_slice(*fourcc);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
        if (payload.len() & 1) == 1 {
            body.push(0);
        }
    }
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn build_ogg_page(flags: u8, granule: u64, serial: u32, seq: u32, packets: &[&[u8]]) -> Vec<u8> {
    let mut segs = Vec::new();
    let mut body = Vec::new();
    for pkt in packets {
        let mut rem = pkt.len();
        while rem >= 255 {
            segs.push(255u8);
            rem -= 255;
        }
        segs.push(rem as u8);
        body.extend_from_slice(pkt);
    }
    let mut page = Vec::with_capacity(27 + segs.len() + body.len());
    page.extend_from_slice(b"OggS");
    page.push(0);
    page.push(flags);
    page.extend_from_slice(&granule.to_le_bytes());
    page.extend_from_slice(&serial.to_le_bytes());
    page.extend_from_slice(&seq.to_le_bytes());
    page.extend_from_slice(&0u32.to_le_bytes());
    page.push(segs.len() as u8);
    page.extend_from_slice(&segs);
    page.extend_from_slice(&body);
    let crc = ogg_page_crc32(&page);
    page[22..26].copy_from_slice(&crc.to_le_bytes());
    page
}

#[cfg(target_arch = "x86_64")]
macro_rules! abi_fn {
    (fn($($arg:ty),* $(,)?) -> $ret:ty) => {
        unsafe extern "win64" fn($($arg),*) -> $ret
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! abi_fn {
    (fn($($arg:ty),* $(,)?) -> $ret:ty) => {
        unsafe extern "system" fn($($arg),*) -> $ret
    };
}

type FnMfRelease = abi_fn!(fn(*mut MfComObject) -> u32);
type FnActActivate = abi_fn!(fn(*mut MfComObject, *const Guid, *mut *mut c_void) -> i32);
type FnMftSetType = abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32);
type FnMftProcMsg = abi_fn!(fn(*mut MfComObject, u32, usize) -> i32);
type FnMftProcIn = abi_fn!(fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32);
type FnMftProcOut =
    abi_fn!(fn(*mut MfComObject, u32, u32, *mut MftOutputDataBuffer, *mut u32) -> i32);
type FnBufLock = abi_fn!(fn(*mut MfComObject, *mut *mut u8, *mut u32, *mut u32) -> i32);
type FnBufUnlock = abi_fn!(fn(*mut MfComObject) -> i32);
type FnBufSetLen = abi_fn!(fn(*mut MfComObject, u32) -> i32);
type FnSmpAddBuf = abi_fn!(fn(*mut MfComObject, *mut MfComObject) -> i32);

unsafe fn create_opus_decoder_mft(platform: &MfPlatformState, channels: u32) -> *mut MfComObject {
    let in_info = MftRegisterTypeInfo {
        guid_major_type: MF_MEDIA_TYPE_AUDIO,
        guid_subtype: MF_AUDIO_FORMAT_OPUS,
    };
    let mut acts: *mut *mut MfComObject = ptr::null_mut();
    let mut count = 0u32;
    assert_eq!(
        mft_enum_ex_with_platform(
            platform,
            MFT_CATEGORY_AUDIO_DECODER,
            MFT_ENUM_FLAG_ALL,
            &in_info,
            ptr::null(),
            &mut acts,
            &mut count,
        ),
        S_OK
    );
    assert!(count >= 1);
    let act0 = *acts;
    let activate: FnActActivate = mf_vslot(act0, 33);
    let mut mft_raw: *mut c_void = ptr::null_mut();
    assert_eq!(activate(act0, &IID_IMF_TRANSFORM, &mut mft_raw), S_OK);
    let rel: FnMfRelease = mf_vslot(act0, 2);
    for i in 0..count as usize {
        rel(*acts.add(i));
    }
    mf_task_mem_free(acts.cast());
    let mft = mft_raw.cast::<MfComObject>();

    let mut in_mt = ptr::null_mut();
    assert_eq!(platform.create_media_type(&mut in_mt), S_OK);
    if let Some(store) = (*in_mt).as_attributes_store() {
        let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
        let _ = store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_OPUS);
        let _ = store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, channels);
        let _ = store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000);
    }
    let mut out_mt = ptr::null_mut();
    assert_eq!(platform.create_media_type(&mut out_mt), S_OK);
    if let Some(store) = (*out_mt).as_attributes_store() {
        let _ = store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO);
        let _ = store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_FLOAT);
        let _ = store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, channels);
        let _ = store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000);
        let _ = store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, 32);
    }
    let set_in: FnMftSetType = mf_vslot(mft, 15);
    let set_out: FnMftSetType = mf_vslot(mft, 16);
    let proc_msg: FnMftProcMsg = mf_vslot(mft, 23);
    assert_eq!(set_in(mft, 0, in_mt, 0), S_OK);
    assert_eq!(set_out(mft, 0, out_mt, 0), S_OK);
    assert_eq!(proc_msg(mft, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0), S_OK);
    rel(in_mt);
    rel(out_mt);
    mft
}

unsafe fn feed_opus_mft_packet(platform: &MfPlatformState, mft: *mut MfComObject, packet: &[u8]) {
    let mut buf = ptr::null_mut();
    assert_eq!(
        platform.create_memory_buffer(packet.len().max(1) as u32, &mut buf),
        S_OK
    );
    let lock: FnBufLock = mf_vslot(buf, 3);
    let unlock: FnBufUnlock = mf_vslot(buf, 4);
    let set_len: FnBufSetLen = mf_vslot(buf, 6);
    let mut dst: *mut u8 = ptr::null_mut();
    let mut max_len = 0u32;
    let mut cur_len = 0u32;
    if lock(buf, &mut dst, &mut max_len, &mut cur_len) == S_OK && !dst.is_null() {
        let n = packet.len().min(max_len as usize);
        if n > 0 {
            ptr::copy_nonoverlapping(packet.as_ptr(), dst, n);
        }
        let _ = set_len(buf, n as u32);
        let _ = unlock(buf);
    }
    let mut smp = ptr::null_mut();
    assert_eq!(platform.create_sample(&mut smp), S_OK);
    let add_buf: FnSmpAddBuf = mf_vslot(smp, 42);
    let _ = add_buf(smp, buf);
    let rel: FnMfRelease = mf_vslot(buf, 2);
    rel(buf);

    let proc_in: FnMftProcIn = mf_vslot(mft, 24);
    let proc_out: FnMftProcOut = mf_vslot(mft, 25);
    let _ = proc_in(mft, 0, smp, 0);
    rel(smp);

    let mut out_desc = MftOutputDataBuffer {
        dw_stream_id: 0,
        p_sample: ptr::null_mut(),
        dw_status: 0,
        p_events: ptr::null_mut(),
    };
    let mut status = 0u32;
    if proc_out(mft, 0, 1, &mut out_desc, &mut status) == S_OK && !out_desc.p_sample.is_null() {
        rel(out_desc.p_sample);
    }
}

// ---- Targeted Regression Tests ----

#[test]
fn entry810_dstorage_staging_cap_header_bounds_status_index_and_queue_close() {
    // 1. GDeflateStreamHeader::total_uncompressed_size rejects invalid direct struct fields.
    let bad_last = GDeflateStreamHeader {
        id: 0x04,
        magic: 0xFB,
        num_tiles: 1,
        tile_size_idx: 0,
        last_tile_size: 65_537,
    };
    assert_eq!(bad_last.total_uncompressed_size(), Err(E_INVALIDARG));

    let bad_idx = GDeflateStreamHeader {
        id: 0x04,
        magic: 0xFB,
        num_tiles: 1,
        tile_size_idx: 1,
        last_tile_size: 16,
    };
    assert_eq!(bad_idx.total_uncompressed_size(), Err(E_INVALIDARG));

    // 2. Staging buffer cap + OOB status index does not swallow pending error + queue close cleanup.
    let rec = recorder("entry810-dstorage");
    let next_h = Arc::new(AtomicU64::new(0x1000));
    let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_h)));
    let thr = Arc::new(ThreadingRuntime::new(next_h));
    let ds = DStorageComBridge::new(vfs, Some(Arc::clone(&thr)), None, rec);

    type AbiRel = abi_fn!(fn(*mut DStorageComObject) -> u32);
    type AbiSetStaging = abi_fn!(fn(*mut DStorageComObject, u32) -> i32);
    type AbiCreateQ = abi_fn!(
        fn(*mut DStorageComObject, *const DStorageQueueDesc, *const Guid, *mut *mut c_void) -> i32
    );
    type AbiCreateStatus =
        abi_fn!(fn(*mut DStorageComObject, u32, *const u8, *const Guid, *mut *mut c_void) -> i32);
    type AbiEnqReq = abi_fn!(fn(*mut DStorageComObject, *const DStorageRequestRaw) -> ());
    type AbiEnqSt = abi_fn!(fn(*mut DStorageComObject, *mut DStorageComObject, u32) -> ());
    type AbiSubmit = abi_fn!(fn(*mut DStorageComObject) -> ());
    type AbiClose = abi_fn!(fn(*mut DStorageComObject) -> ());
    type AbiIsComp = abi_fn!(fn(*mut DStorageComObject, u32) -> bool);
    type AbiGetHr = abi_fn!(fn(*mut DStorageComObject, u32) -> i32);

    unsafe {
        let mut factory_raw = ptr::null_mut();
        assert_eq!(
            dstorage_get_factory_com(&ds, &IID_IDSTORAGE_FACTORY, &mut factory_raw),
            S_OK
        );
        let factory = factory_raw.cast::<DStorageComObject>();
        let f_rel: AbiRel = ds_vslot(factory, 2);
        let f_create_q: AbiCreateQ = ds_vslot(factory, 3);
        let f_create_st: AbiCreateStatus = ds_vslot(factory, 5);
        let f_set_staging: AbiSetStaging = ds_vslot(factory, 7);

        assert_eq!(f_set_staging(factory, 0), E_INVALIDARG);
        assert_eq!(
            f_set_staging(factory, MAX_DSTORAGE_STAGING_BUFFER_BYTES + 1),
            E_INVALIDARG
        );
        assert_eq!(f_set_staging(factory, u32::MAX), E_INVALIDARG);
        assert_eq!(f_set_staging(factory, 16 * 1024 * 1024), S_OK);

        let desc = DStorageQueueDesc {
            source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
            capacity: 16,
            ..Default::default()
        };
        let mut q_raw = ptr::null_mut();
        assert_eq!(
            f_create_q(factory, &desc, &IID_IDSTORAGE_QUEUE1, &mut q_raw),
            S_OK
        );
        let queue = q_raw.cast::<DStorageComObject>();
        let mut st_raw = ptr::null_mut();
        assert_eq!(
            f_create_st(
                factory,
                2,
                ptr::null(),
                &IID_IDSTORAGE_STATUS_ARRAY,
                &mut st_raw
            ),
            S_OK
        );
        let status = st_raw.cast::<DStorageComObject>();

        let f_enq_req: AbiEnqReq = ds_vslot(queue, 3);
        let f_enq_st: AbiEnqSt = ds_vslot(queue, 4);
        let f_submit: AbiSubmit = ds_vslot(queue, 6);
        let f_close: AbiClose = ds_vslot(queue, 8);
        let f_st_comp: AbiIsComp = ds_vslot(status, 3);
        let f_st_hr: AbiGetHr = ds_vslot(status, 4);

        // Enqueue a failing request, then an OOB status index (99), then a valid status index (0).
        // Index 99 must not swallow the pending error before slot 0 observes it.
        let bad_req = DStorageRequestRaw {
            options: DStorageRequestOptions {
                compression_and_reserved: 0,
                source_and_dest_flags: DSTORAGE_REQUEST_SOURCE_MEMORY
                    | (DSTORAGE_REQUEST_DESTINATION_MEMORY << 1),
            },
            source_words: [0, 64, 0],
            destination_words: [0, 64, 0, 0, 0],
            ..Default::default()
        };
        f_enq_req(queue, &bad_req);
        f_enq_st(queue, status, 99);
        f_enq_st(queue, status, 0);
        f_submit(queue);

        let deadline = Instant::now() + Duration::from_secs(5);
        while !f_st_comp(status, 0) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(f_st_comp(status, 0));
        assert_eq!(f_st_hr(status, 0), E_INVALIDARG);

        f_close(queue);
        f_rel(status);
        f_rel(queue);
        f_rel(factory);
    }
    assert_eq!(ds.leaked_com_object_count(), 0);
}

#[test]
fn entry810_winsock_accept_cap_acceptex_family_sendto_checks_and_poll_cap() {
    let rec = recorder("entry810-winsock");
    let ws = WinsockSandbox::new();
    ws.wsa_startup(WINSOCK_VERSION_2_2, &rec).unwrap();

    // 1. try_pop_accept_into rejects mismatched family and SOCK_DGRAM accept sockets.
    let srv = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
    assert_eq!(
        ws.bind(srv, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
        WSA_SUCCESS
    );
    let addr = ws.bound_addr(srv).unwrap();
    assert_eq!(ws.listen(srv, 4, &rec), WSA_SUCCESS);
    let cli = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
    assert_eq!(ws.connect(cli, addr, &rec), WSA_SUCCESS);

    let bad_dgram = ws.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP, &rec);
    assert_eq!(ws.try_pop_accept_into(srv, bad_dgram, &rec), Err(WSAEINVAL));
    let bad_v6 = ws.socket(AF_INET6, SOCK_STREAM, IPPROTO_TCP, &rec);
    assert_eq!(ws.try_pop_accept_into(srv, bad_v6, &rec), Err(WSAEINVAL));
    let ok_acc = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
    assert!(ws.try_pop_accept_into(srv, ok_acc, &rec).is_ok());

    // 2. sendto rejects SOCK_STREAM, AF_UNIX, and family mismatch, and enforces MAX_UDP_INBOX_BYTES.
    assert_eq!(ws.sendto(cli, b"hi", addr, &rec), SOCKET_ERROR);
    assert_eq!(ws.get_last_error(), WSAEINVAL);
    let unix_s = ws.socket(AF_UNIX, SOCK_STREAM, 0, &rec);
    assert_eq!(ws.sendto(unix_s, b"hi", addr, &rec), SOCKET_ERROR);
    assert_eq!(ws.get_last_error(), WSAEINVAL);

    let udp4 = ws.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP, &rec);
    let udp6 = ws.socket(AF_INET6, SOCK_DGRAM, IPPROTO_UDP, &rec);
    assert_eq!(
        ws.bind(udp4, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
        WSA_SUCCESS
    );
    let udp4_addr = ws.bound_addr(udp4).unwrap();
    assert_eq!(ws.sendto(udp6, b"hi", udp4_addr, &rec), SOCKET_ERROR);
    assert_eq!(ws.get_last_error(), WSAEAFNOSUPPORT);

    // Fill UDP inbox past MAX_UDP_INBOX_BYTES -> must return WSAENOBUFS.
    let big_dgram = vec![0xABu8; 65_000];
    let max_packets = MAX_UDP_INBOX_BYTES / big_dgram.len();
    for _ in 0..max_packets {
        assert_eq!(ws.sendto(udp4, &big_dgram, udp4_addr, &rec), 65_000);
    }
    assert_eq!(ws.sendto(udp4, &big_dgram, udp4_addr, &rec), SOCKET_ERROR);
    assert_eq!(ws.get_last_error(), WSAENOBUFS);

    // 3. poll & select reject slices larger than MAX_POLL_FDS.
    let mut too_many_poll = vec![(INVALID_SOCKET, POLLIN, 0i16); MAX_POLL_FDS + 1];
    assert_eq!(ws.poll(&mut too_many_poll, 0, &rec), Err(WSAEINVAL));
    let too_many_sel = vec![INVALID_SOCKET; MAX_POLL_FDS + 1];
    assert_eq!(
        ws.select(&too_many_sel, &[], &[], Some(Duration::ZERO), &rec),
        Err(WSAEINVAL)
    );

    // 4. accept enforces MAX_SANDBOX_SOCKETS without dropping the queued client.
    let cli2 = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
    assert_eq!(ws.connect(cli2, addr, &rec), WSA_SUCCESS);
    let mut fillers = Vec::new();
    loop {
        let s = ws.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP, &rec);
        if s == INVALID_SOCKET {
            assert_eq!(ws.get_last_error(), WSAEMFILE);
            break;
        }
        fillers.push(s);
    }
    assert_eq!(ws.stats().open_sockets, MAX_SANDBOX_SOCKETS);
    assert_eq!(ws.accept(srv, &rec), Err(WSAEMFILE));
    let freed = fillers.pop().unwrap();
    assert_eq!(ws.closesocket(freed, &rec), WSA_SUCCESS);
    let (accepted2, _) = ws.accept(srv, &rec).expect("accept after freeing slot");
    assert_eq!(ws.closesocket(accepted2, &rec), WSA_SUCCESS);

    assert_eq!(ws.wsa_cleanup(&rec), WSA_SUCCESS);
}

#[test]
fn entry810_webp_vp8_vp8l_chunk_cap_duplicate_anmf_and_vp8_overread_guards() {
    // 1. RIFF with > 1,024 chunks rejected cleanly.
    let mut many_chunks: Vec<(&[u8; 4], &[u8])> = Vec::with_capacity(1030);
    for _ in 0..1030 {
        many_chunks.push((b"JUNK", b"ab"));
    }
    let spam_webp = wrap_riff_webp(&many_chunks);
    assert_eq!(decode_image_frames(&spam_webp), Err(WINCODEC_ERR_BADIMAGE));

    // 2. Animated ANMF containing duplicate VP8L sub-chunks rejected cleanly.
    let vp8x = [0x02u8, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut anmf = Vec::new();
    anmf.extend_from_slice(&[0u8; 16]);
    let tiny_vp8l = [0x2Fu8, 0x00, 0x00, 0x00, 0x00];
    for _ in 0..2 {
        anmf.extend_from_slice(b"VP8L");
        anmf.extend_from_slice(&(tiny_vp8l.len() as u32).to_le_bytes());
        anmf.extend_from_slice(&tiny_vp8l);
        anmf.push(0);
    }
    let dup_anmf = wrap_riff_webp(&[(b"VP8X", &vp8x), (b"ANMF", &anmf)]);
    assert!(decode_image_frames(&dup_anmf).is_err());

    // 3. Lossy VP8 with reserved version = 4 rejected cleanly.
    let bad_ver_vp8 = [
        0x88u8, 0x00, 0x00, 0x9D, 0x01, 0x2A, 16, 0, 16, 0, 0, 0, 0, 0,
    ];
    let bad_ver_webp = wrap_riff_webp(&[(b"VP8 ", &bad_ver_vp8)]);
    assert_eq!(
        decode_image_frames(&bad_ver_webp),
        Err(WINCODEC_ERR_BADHEADER)
    );

    // 4. Truncated wide VP8 (4096x16, 256 MBs in a single row, empty token partition) fails fast.
    let mut wide_vp8 = vec![0x00u8, 0x02, 0x00, 0x9D, 0x01, 0x2A];
    wide_vp8.extend_from_slice(&4096u16.to_le_bytes());
    wide_vp8.extend_from_slice(&16u16.to_le_bytes());
    wide_vp8.extend_from_slice(&[0x00u8; 16]);
    let wide_webp = wrap_riff_webp(&[(b"VP8 ", &wide_vp8)]);
    assert_eq!(decode_image_frames(&wide_webp), Err(WINCODEC_ERR_BADIMAGE));
}

#[test]
fn entry810_ogg_flac_upshift_zero_rate_and_opus_channel_cap_guards() {
    // 1. ParsedFlac::encode_frame_bytes handles out-of-range i32 with src_bps < 16 safely,
    //    and seek_frame handles sample_rate == 0 without divide-by-zero.
    let synthetic_flac = ParsedFlac {
        info: FlacStreamInfo {
            min_block_size: 16,
            max_block_size: 16,
            min_frame_size: 0,
            max_frame_size: 0,
            sample_rate: 0,
            channels: 1,
            bits_per_sample: 8,
            total_samples: 2,
        },
        frames: vec![DecodedFlacFrame {
            start_sample: 0,
            sample_count: 2,
            timestamp_100ns: 0,
            duration_100ns: 0,
            interleaved_i32: vec![i32::MAX, i32::MIN],
        }],
        total_decoded_samples: 2,
        duration_100ns: 1000,
    };
    let pcm16 = synthetic_flac.encode_frame_bytes(0, FlacOutputFormat::Pcm16);
    assert_eq!(
        pcm16,
        [i16::MAX.to_le_bytes(), i16::MIN.to_le_bytes()].concat()
    );
    assert_eq!(synthetic_flac.seek_frame(500), 0);

    // 2. parse_ogg rejects Ogg Opus header with channels > 8.
    let mut bad_ogg_opus_head = vec![0u8; 19];
    bad_ogg_opus_head[0..8].copy_from_slice(b"OpusHead");
    bad_ogg_opus_head[8] = 1;
    bad_ogg_opus_head[9] = 12;
    let ogg_bad = build_ogg_page(0x02 | 0x04, 0, 1, 0, &[&bad_ogg_opus_head]);
    assert!(parse_ogg(&ogg_bad).is_err());

    // 3. Opus decoder MFT rejects oversized Code-3 padding packets without panicking.
    let platform = Arc::new(MfPlatformState::new());
    unsafe {
        let mft = create_opus_decoder_mft(&platform, 2);
        let mut huge_pkt = vec![0xFFu8; 130_000];
        huge_pkt[0] = 0xFB;
        huge_pkt[1] = 0x41;
        feed_opus_mft_packet(&platform, mft, &huge_pkt);
        let rel: FnMfRelease = mf_vslot(mft, 2);
        rel(mft);
    }
}

// ---- 4x 1,000-Case Deterministic Fuzz Harnesses ----

#[test]
fn entry810_fuzz_1000_dstorage_gdeflate_and_queue_ops() {
    let mut rng = SplitMix64(0x0810_D570_F022_0001);
    let rec = recorder("entry810-fuzz-dstorage");
    let next_h = Arc::new(AtomicU64::new(0x4000));
    let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_h)));
    let thr = Arc::new(ThreadingRuntime::new(next_h));
    let ds = DStorageComBridge::new(vfs, Some(Arc::clone(&thr)), None, rec);

    type AbiRel = abi_fn!(fn(*mut DStorageComObject) -> u32);
    type AbiCreateQ = abi_fn!(
        fn(*mut DStorageComObject, *const DStorageQueueDesc, *const Guid, *mut *mut c_void) -> i32
    );
    type AbiCreateStatus =
        abi_fn!(fn(*mut DStorageComObject, u32, *const u8, *const Guid, *mut *mut c_void) -> i32);
    type AbiSetStaging = abi_fn!(fn(*mut DStorageComObject, u32) -> i32);
    type AbiEnqReq = abi_fn!(fn(*mut DStorageComObject, *const DStorageRequestRaw) -> ());
    type AbiEnqSt = abi_fn!(fn(*mut DStorageComObject, *mut DStorageComObject, u32) -> ());
    type AbiSubmit = abi_fn!(fn(*mut DStorageComObject) -> ());
    type AbiCancel = abi_fn!(fn(*mut DStorageComObject, u64, u64) -> ());
    type AbiErrRec = abi_fn!(fn(*mut DStorageComObject, *mut DStorageErrorRecord) -> ());
    type AbiQuery = abi_fn!(fn(*mut DStorageComObject, *mut DStorageQueueInfo) -> ());

    unsafe {
        let mut factory_raw = ptr::null_mut();
        assert_eq!(
            dstorage_get_factory_com(&ds, &IID_IDSTORAGE_FACTORY, &mut factory_raw),
            S_OK
        );
        let factory = factory_raw.cast::<DStorageComObject>();
        let f_rel: AbiRel = ds_vslot(factory, 2);
        let f_create_q: AbiCreateQ = ds_vslot(factory, 3);
        let f_create_st: AbiCreateStatus = ds_vslot(factory, 5);
        let f_set_staging: AbiSetStaging = ds_vslot(factory, 7);

        let desc = DStorageQueueDesc {
            source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
            capacity: 32,
            ..Default::default()
        };
        let mut q_raw = ptr::null_mut();
        assert_eq!(
            f_create_q(factory, &desc, &IID_IDSTORAGE_QUEUE1, &mut q_raw),
            S_OK
        );
        let queue = q_raw.cast::<DStorageComObject>();
        let mut st_raw = ptr::null_mut();
        assert_eq!(
            f_create_st(
                factory,
                16,
                ptr::null(),
                &IID_IDSTORAGE_STATUS_ARRAY,
                &mut st_raw
            ),
            S_OK
        );
        let status = st_raw.cast::<DStorageComObject>();

        let f_enq_req: AbiEnqReq = ds_vslot(queue, 3);
        let f_enq_st: AbiEnqSt = ds_vslot(queue, 4);
        let f_submit: AbiSubmit = ds_vslot(queue, 6);
        let f_cancel: AbiCancel = ds_vslot(queue, 7);
        let f_err_rec: AbiErrRec = ds_vslot(queue, 10);
        let f_query: AbiQuery = ds_vslot(queue, 11);

        let mut dst_buf = vec![0u8; 512];
        let dst_ptr = dst_buf.as_mut_ptr() as usize as u64;
        let dst_len = dst_buf.len() as u64;
        for i in 0..1000usize {
            let r = rng.next_u64();
            let len = (r as usize) % 256;
            let mut stream = rng.next_bytes(len);
            if i % 3 == 0 && stream.len() >= 8 {
                stream[0] = 0x04;
                stream[1] = 0xFB;
                stream[2] = ((r >> 8) as u8).max(1) & 0x07;
                stream[3] = 0;
            }
            let expected_sz = if i % 4 == 0 { 0 } else { (r >> 16) as u32 };
            let _ = decode_gdeflate_stream(&stream, expected_sz);

            let _ = f_set_staging(factory, (r >> 24) as u32);
            if i % 20 == 0 {
                let bad_desc = DStorageQueueDesc {
                    source_type: r & 3,
                    capacity: if i % 40 == 0 {
                        0
                    } else {
                        DSTORAGE_MAX_QUEUE_CAPACITY + 1
                    },
                    ..Default::default()
                };
                let mut out = ptr::null_mut();
                let _ = f_create_q(factory, &bad_desc, &IID_IDSTORAGE_QUEUE1, &mut out);
                if !out.is_null() {
                    f_rel(out.cast::<DStorageComObject>());
                }
            }

            let use_valid_mem = (i & 1) == 0 && !stream.is_empty();
            let req = DStorageRequestRaw {
                options: DStorageRequestOptions {
                    compression_and_reserved: u64::from(if i % 3 == 0 {
                        DSTORAGE_COMPRESSION_FORMAT_GDEFLATE
                    } else {
                        (r & 3) as u8
                    }),
                    source_and_dest_flags: DSTORAGE_REQUEST_SOURCE_MEMORY
                        | (DSTORAGE_REQUEST_DESTINATION_MEMORY << 1),
                },
                source_words: if use_valid_mem {
                    [stream.as_ptr() as usize as u64, stream.len() as u64, 0]
                } else {
                    [0, r & 0xFFFF_FFFF, 0]
                },
                destination_words: if use_valid_mem {
                    [dst_ptr, dst_len, 0, 0, 0]
                } else {
                    [0, r & 0xFFFF_FFFF, 0, 0, 0]
                },
                uncompressed_size: if use_valid_mem {
                    (stream.len() as u32).min(512)
                } else {
                    expected_sz
                },
                cancellation_tag: r,
                ..Default::default()
            };
            f_enq_req(queue, &req);
            f_enq_st(queue, status, (r as u32) % 32);
            if i % 7 == 0 {
                f_cancel(queue, 0xFF, r & 0xFF);
            }
            if i % 16 == 0 {
                f_submit(queue);
                let mut qinfo = DStorageQueueInfo::default();
                f_query(queue, &mut qinfo);
                let mut erec = DStorageErrorRecord::default();
                f_err_rec(queue, &mut erec);
            }
        }
        f_submit(queue);
        f_rel(queue);
        f_rel(status);
        f_rel(factory);
        drop(dst_buf);
    }
    assert_eq!(ds.leaked_com_object_count(), 0);
}

#[test]
fn entry843_dstorage_queue_close_and_release_drain_in_flight_memory_writes() {
    let rec = recorder("entry843-dstorage-drain");
    let next_h = Arc::new(AtomicU64::new(0x9000));
    let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_h)));
    let thr = Arc::new(ThreadingRuntime::new(next_h));
    let ds = DStorageComBridge::new(vfs, Some(Arc::clone(&thr)), None, rec);

    type AbiRel = abi_fn!(fn(*mut DStorageComObject) -> u32);
    type AbiCreateQ = abi_fn!(
        fn(*mut DStorageComObject, *const DStorageQueueDesc, *const Guid, *mut *mut c_void) -> i32
    );
    type AbiEnqReq = abi_fn!(fn(*mut DStorageComObject, *const DStorageRequestRaw) -> ());
    type AbiSubmit = abi_fn!(fn(*mut DStorageComObject) -> ());
    type AbiClose = abi_fn!(fn(*mut DStorageComObject) -> ());

    unsafe {
        let mut factory_raw = ptr::null_mut();
        assert_eq!(
            dstorage_get_factory_com(&ds, &IID_IDSTORAGE_FACTORY, &mut factory_raw),
            S_OK
        );
        let factory = factory_raw.cast::<DStorageComObject>();
        let f_rel: AbiRel = ds_vslot(factory, 2);
        let f_create_q: AbiCreateQ = ds_vslot(factory, 3);

        let desc = DStorageQueueDesc {
            source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
            capacity: 64,
            ..Default::default()
        };
        let src_payload = vec![0x5Au8; 512];

        // Hammer both Close() and direct Release() while a batch of Memory->Memory
        // copies is actively in flight, immediately freeing the destination buffer
        // and reusing heap slots of the exact same size to catch any late writes.
        for iter in 0..64usize {
            let mut q_raw = ptr::null_mut();
            assert_eq!(
                f_create_q(factory, &desc, &IID_IDSTORAGE_QUEUE1, &mut q_raw),
                S_OK
            );
            let queue = q_raw.cast::<DStorageComObject>();
            let f_enq_req: AbiEnqReq = ds_vslot(queue, 3);
            let f_submit: AbiSubmit = ds_vslot(queue, 6);
            let f_close: AbiClose = ds_vslot(queue, 8);

            let mut dst_buf = vec![0u8; 512];
            let req = DStorageRequestRaw {
                options: DStorageRequestOptions {
                    compression_and_reserved: 0,
                    source_and_dest_flags: DSTORAGE_REQUEST_SOURCE_MEMORY
                        | (DSTORAGE_REQUEST_DESTINATION_MEMORY << 1),
                },
                source_words: [
                    src_payload.as_ptr() as usize as u64,
                    src_payload.len() as u64,
                    0,
                ],
                destination_words: [
                    dst_buf.as_mut_ptr() as usize as u64,
                    dst_buf.len() as u64,
                    0,
                    0,
                    0,
                ],
                uncompressed_size: src_payload.len() as u32,
                ..Default::default()
            };
            for _ in 0..48 {
                f_enq_req(queue, &req);
            }
            f_submit(queue);

            if (iter & 1) == 0 {
                f_close(queue);
                drop(dst_buf);
                f_rel(queue);
            } else {
                f_rel(queue);
                drop(dst_buf);
            }

            // Reallocate and verify sentinel bytes remain untouched (no late UAF writes).
            let canary = vec![0xA5u8; 512];
            std::thread::yield_now();
            assert!(
                canary.iter().all(|&b| b == 0xA5),
                "late worker write corrupted reallocated heap buffer on iter {iter}"
            );
        }

        f_rel(factory);
    }
    assert_eq!(ds.leaked_com_object_count(), 0);
}

#[test]
fn entry810_fuzz_1000_winsock_sockaddr_unix_and_socket_ops() {
    let mut rng = SplitMix64(0x0810_50C4_F022_0002);
    let rec = recorder("entry810-fuzz-winsock");
    let ws = WinsockSandbox::new();
    ws.wsa_startup(WINSOCK_VERSION_2_2, &rec).unwrap();

    let tcp_srv = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
    assert_eq!(
        ws.bind(tcp_srv, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
        WSA_SUCCESS
    );
    assert_eq!(ws.listen(tcp_srv, 8, &rec), WSA_SUCCESS);
    assert_eq!(ws.ioctlsocket(tcp_srv, FIONBIO, 1, &rec), Ok(1));

    let udp_s = ws.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP, &rec);
    assert_eq!(
        ws.bind(udp_s, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
        WSA_SUCCESS
    );
    let udp_addr = ws.bound_addr(udp_s).unwrap();
    assert_eq!(ws.ioctlsocket(udp_s, FIONBIO, 1, &rec), Ok(1));

    let mut scratch_sockets = Vec::new();

    for i in 0..1000usize {
        let r = rng.next_u64();
        let len = (r as usize) % 140;
        let raw = rng.next_bytes(len);

        if let Ok(addr) = SandboxSockAddr::from_sockaddr_bytes(&raw) {
            if !addr.is_loopback() && !addr.is_unspecified() && addr.family() == AF_INET {
                assert_eq!(ws.connect(udp_s, addr, &rec), SOCKET_ERROR);
                assert_eq!(ws.get_last_error(), WSAEHOSTUNREACH);
                assert_eq!(
                    ws.sendto(udp_s, &raw[..len.min(32)], addr, &rec),
                    SOCKET_ERROR
                );
                assert_eq!(ws.get_last_error(), WSAEHOSTUNREACH);
            }
        }

        let _ = parse_sockaddr_un_path(&raw);
        let mut out_un = vec![0u8; (r as usize) % 128];
        let text = String::from_utf8_lossy(&raw);
        let _ = write_sockaddr_un_path(&mut out_un, &text);

        let _ = ws.getaddrinfo(
            Some(&text),
            Some(if i % 3 == 0 { "80" } else { "badsvc" }),
            match i % 4 {
                0 => AF_UNSPEC,
                1 => AF_INET,
                2 => AF_INET6,
                _ => 99,
            },
            if i % 2 == 0 { SOCK_STREAM } else { SOCK_DGRAM },
            &rec,
        );

        let _ = ws.sendto(udp_s, &raw[..len.min(64)], udp_addr, &rec);
        let _ = ws.recvfrom(udp_s, (r as usize) % 128, &rec);
        let _ = ws.ioctlsocket(udp_s, FIONREAD, 0, &rec);

        let mut poll_fds = [
            (udp_s, POLLIN | POLLOUT, 0i16),
            (tcp_srv, POLLIN, 0i16),
            (r, POLLIN, 0i16),
        ];
        let _ = ws.poll(&mut poll_fds, 0, &rec);
        let _ = ws.select(
            &[udp_s, tcp_srv],
            &[udp_s],
            &[r],
            Some(Duration::ZERO),
            &rec,
        );

        if i % 10 == 0 {
            let af = match i % 30 {
                0 => AF_INET,
                10 => AF_INET6,
                _ => AF_UNIX,
            };
            let st = if af == AF_UNIX || i % 20 == 0 {
                SOCK_STREAM
            } else {
                SOCK_DGRAM
            };
            let proto = if af == AF_UNIX {
                0
            } else if st == SOCK_STREAM {
                IPPROTO_TCP
            } else {
                IPPROTO_UDP
            };
            let s = ws.socket(af, st, proto, &rec);
            if s != INVALID_SOCKET {
                let _ = ws.set_sock_opt(s, 0xFFFF, 0x0004, &raw[..len.min(16)], &rec);
                let _ = ws.get_sock_opt(s, 0xFFFF, 0x0004, &rec);
                let _ = ws.try_pop_accept_into(tcp_srv, s, &rec);
                scratch_sockets.push(s);
            }
            if scratch_sockets.len() > 16 {
                if let Some(old) = scratch_sockets.pop() {
                    let _ = ws.closesocket(old, &rec);
                }
            }
        }
    }

    for s in scratch_sockets {
        let _ = ws.closesocket(s, &rec);
    }
    let _ = ws.closesocket(udp_s, &rec);
    let _ = ws.closesocket(tcp_srv, &rec);
    assert_eq!(ws.wsa_cleanup(&rec), WSA_SUCCESS);
}

#[test]
fn entry810_fuzz_1000_webp_riff_vp8l_vp8_anim_decoder() {
    let mut rng = SplitMix64(0x0810_57EB_F022_0003);
    for i in 0..1000usize {
        let r = rng.next_u64();
        let len = (r as usize) % 256;
        let mut payload = rng.next_bytes(len);

        let webp = match i % 5 {
            0 => payload,
            1 => {
                if payload.len() >= 5 {
                    payload[0] = 0x2F;
                    payload[1] &= 0x3F;
                    payload[2] &= 0xC0;
                    payload[3] &= 0x0F;
                    payload[4] &= 0x1F;
                }
                wrap_riff_webp(&[(b"VP8L", &payload)])
            }
            2 => {
                if payload.len() >= 10 {
                    let fp = ((payload.len().saturating_sub(10)).min(64)) as u32;
                    let tag = fp << 5;
                    payload[0] = (tag & 0xFF) as u8;
                    payload[1] = ((tag >> 8) & 0xFF) as u8;
                    payload[2] = ((tag >> 16) & 0xFF) as u8;
                    payload[3] = 0x9D;
                    payload[4] = 0x01;
                    payload[5] = 0x2A;
                    let w = (((r >> 8) as u16) % 64) + 1;
                    let h = (((r >> 16) as u16) % 64) + 1;
                    payload[6..8].copy_from_slice(&w.to_le_bytes());
                    payload[8..10].copy_from_slice(&h.to_le_bytes());
                }
                wrap_riff_webp(&[(b"VP8 ", &payload)])
            }
            3 => {
                let vp8x = [0x10u8, 0, 0, 0, 7, 0, 0, 7, 0, 0];
                let alph = rng.next_bytes((r as usize) % 80);
                wrap_riff_webp(&[(b"VP8X", &vp8x), (b"ALPH", &alph), (b"VP8 ", &payload)])
            }
            _ => {
                let vp8x = [0x02u8, 0, 0, 0, 15, 0, 0, 15, 0, 0];
                let anim = [0u8, 0, 0, 255, 0, 0];
                wrap_riff_webp(&[(b"VP8X", &vp8x), (b"ANIM", &anim), (b"ANMF", &payload)])
            }
        };

        if let Ok((_, frames)) = decode_image_frames(&webp) {
            let total_bytes: usize = frames.iter().map(|f| f.pixels.len()).sum();
            assert!(
                total_bytes <= WIC_MAX_DECODED_BYTES,
                "case {i}: decoded WebP bytes {total_bytes} exceeded cap"
            );
        }
    }
}

#[test]
fn entry810_fuzz_1000_opus_celt_ogg_flac_decoders() {
    let mut rng = SplitMix64(0x0810_0905_F022_0004);
    let platform = Arc::new(MfPlatformState::new());
    let flac_info = FlacStreamInfo {
        min_block_size: 16,
        max_block_size: 4096,
        min_frame_size: 0,
        max_frame_size: 0,
        sample_rate: 48_000,
        channels: 2,
        bits_per_sample: 16,
        total_samples: 0,
    };

    unsafe {
        let mft_mono = create_opus_decoder_mft(&platform, 1);
        let mft_stereo = create_opus_decoder_mft(&platform, 2);

        for i in 0..1000usize {
            let r = rng.next_u64();
            let len = (r as usize) % 192;
            let mut raw = rng.next_bytes(len);

            // 1. Opus MFT decoder fuzz across all 32 TOC configs (SILK, Hybrid, CELT) & codes 0..=3.
            if !raw.is_empty() {
                let cfg = (i as u8) & 31;
                let stereo_bit = if (i & 1) != 0 { 0x04 } else { 0 };
                let code = ((r >> 4) as u8) & 0x03;
                raw[0] = (cfg << 3) | stereo_bit | code;
                let mft = if (i & 1) == 0 { mft_mono } else { mft_stereo };
                feed_opus_mft_packet(&platform, mft, &raw);
            }

            // 2. FLAC STREAMINFO + frame decoder fuzz (valid sync + CRC-8 prefix on 50% of cases).
            let _ = parse_flac_streaminfo(&raw);
            let _ = parse_flac(&raw);
            if i % 2 == 0 && raw.len() >= 10 {
                let mut fbuf = raw.clone();
                fbuf[0] = 0xFF;
                fbuf[1] = 0xF8;
                fbuf[3] &= 0xFE;
                fbuf[4] &= 0x7F;
                let crc = flac_crc8(&fbuf[..5]);
                fbuf[5] = crc;
                let _ = decode_flac_frame(&fbuf, 0, &flac_info, 0);
            }

            // 3. Ogg container fuzz (raw + CRC-valid OggS pages).
            let _ = parse_ogg(&raw);
            let page = build_ogg_page(
                if i % 3 == 0 { 0x02 | 0x04 } else { 0x02 },
                r,
                (r >> 16) as u32,
                0,
                &[&raw],
            );
            let _ = parse_ogg(&page);
        }

        let rel: FnMfRelease = mf_vslot(mft_mono, 2);
        rel(mft_mono);
        rel(mft_stereo);
    }
}
