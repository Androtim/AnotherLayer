//! Systematic Win64 OS, filesystem, process, Winsock, console, shell, security,
//! audio, and GUI `#[repr(C)]` struct & byte-offset ABI audit tests (Entry #332).
//! Reference: Microsoft Windows SDK 10.0.22000.0 headers.

use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::ptr;

use al_hle::audio_input_com::WaveFormatEx;
use al_hle::bcrypt_crypt32::{
    CertInfo, CertPublicKeyInfo, CryptAlgorithmIdentifier, CryptBitBlob, CryptoApiBlob, WinFileTime,
};
use al_hle::dstorage_com::Win32ByHandleFileInformation;
use al_hle::oleaut32_com::{SafeArray, SafeArrayBound, SystemTime as OleSystemTime, Variant};
use al_hle::sys_services::GuestSystemInfo;
use al_hle::win64_os_ext::bcrypt::{
    BcryptAuthenticatedCipherModeInfo, BcryptBuffer, BcryptBufferDesc, BcryptPssPaddingInfo,
};
use al_hle::win64_os_ext::bgfx_wgpu_100::{CrtTm, SpDevinfoData, WndClassExA};
use al_hle::win64_os_ext::cli_batch10_ext::ThreadEntry32;
use al_hle::win64_os_ext::cli_batch11_ext::{CharInfo, SmallRect as Cli11SmallRect};
use al_hle::win64_os_ext::cli_batch12_ext::{
    IcmpEchoReply, Icmpv6EchoReply, IpOptionInformation, Ipv6AddressExBytes,
};
use al_hle::win64_os_ext::cli_batch14_ext::{ShQueryRbInfo, Win32FindStreamData};
use al_hle::win64_os_ext::cli_batch20_ext::{ConsoleScreenBufferInfoEx, NtClientId};
use al_hle::win64_os_ext::cli_batch22_ext::{MibIpForwardRow, MibIpForwardTable, Win32AclHeader};
use al_hle::win64_os_ext::cli_batch23_ext::Timeb64;
use al_hle::win64_os_ext::cli_batch2_ext::CrtUtimbuf64;
use al_hle::win64_os_ext::cli_batch3_ext::hle_virtual_query_ex;
use al_hle::win64_os_ext::cli_batch5_ext::{
    CertExtension, CryptDataBlob, WsaBuf as Cli5WsaBuf, WsaNetworkEvents,
};
use al_hle::win64_os_ext::cli_batch7_ext::{
    GroupAffinity, TimeZoneInformation, WsaBuf as Cli7WsaBuf,
};
use al_hle::win64_os_ext::cli_batch8_ext::{
    hle_pss_capture_snapshot, hle_pss_free_snapshot, hle_pss_query_snapshot, CrtStat64i32,
};
use al_hle::win64_os_ext::cli_batch9_ext::{FindData64W, FindData64i32, ModuleEntry32A, TrusteeW};
use al_hle::win64_os_ext::cli_batch_ext::{ConsoleCursorInfo, GenericMapping, WsaPollFd};
use al_hle::win64_os_ext::comctl_comdlg_imm_ext::{
    CandidateForm, CompositionForm, DllVersionInfo, DllVersionInfo2, InitCommonControlsEx,
    TaskDialogButton, TaskDialogConfig,
};
use al_hle::win64_os_ext::crt_gdi_ext::{CrtStat64, GdiSize};
use al_hle::win64_os_ext::crypt32_ext::{CertChainPolicyStatus, CertContext};
use al_hle::win64_os_ext::dwm_uxtheme_ext::Margins;
use al_hle::win64_os_ext::godot_batch3::{FlashWindowInfo, ProcessMemoryCounters};
use al_hle::win64_os_ext::godot_batch4::{LogBrush, LogFontW, LogPen, StgMedium};
use al_hle::win64_os_ext::godot_batch5::{
    DwmBlurBehind, NotifyIconIdentifier, PropertyKey, SafeArray as GodotSafeArray, ShFileOpStructW,
};
use al_hle::win64_os_ext::godot_kernel32_batch6::{
    ConsoleScreenBufferInfo, Coord, FileTime, SystemTimeWin32,
};
use al_hle::win64_os_ext::godot_kernel32_final::{ModuleInfo, PerformanceInformation};
use al_hle::win64_os_ext::godot_msvcrt_gdi_final::{
    AddrInfoA, CrtStat32, GdiPoint, GdiRect, PixelFormatDescriptor,
};
use al_hle::win64_os_ext::godot_user32_batch6::{
    DisplayConfigModeInfo, DisplayConfigTargetDeviceName, DisplayConfigTargetPreferredMode,
    IconInfo, RidDeviceInfo,
};
use al_hle::win64_os_ext::godot_user32_final_a_m::{
    DlgTemplate, MenuItemInfoW, PointerInfo, PointerPenInfo, TouchInput,
};
use al_hle::win64_os_ext::godot_user32_final_n_z::{
    AnimationInfo, HardwareInput, HighContrastA, KeybdInput, MenuInfo, MouseInput, Point,
    TpmParams, Win64Input,
};
use al_hle::win64_os_ext::gui_apps_ext::{FindData64, GuiMenuBarInfo, GuiRect};
use al_hle::win64_os_ext::sdl3_raylib_wgpu::{
    SystemPowerStatus, TextMetricW, WindowPlacement, WndClassExW,
};
use al_hle::win64_os_ext::secur32_ext::{
    SecBuffer, SecBufferDesc, SecHandle, SecPkgContext_StreamSizes,
};
use al_hle::win64_os_ext::shell32::{ShFileInfoW, ShellExecuteInfoW};
use al_hle::win64_os_ext::userenv_net_ext::WKSTA_INFO_100;
use al_hle::win64_os_ext::uv_ext::{
    CredentialAttributeW, CredentialW, IoStatusBlock, ObjectAttributes, Overlapped, UnicodeString,
};
use al_hle::win64_os_ext::winhttp_ext::{
    URL_COMPONENTSW as WinHttpUrlComponentsW, WINHTTP_CURRENT_USER_IE_PROXY_CONFIG,
    WINHTTP_PROXY_INFO,
};
use al_hle::win64_os_ext::wininet_ext::{
    URL_COMPONENTSA as WinInetUrlComponentsA, URL_COMPONENTSW as WinInetUrlComponentsW,
};
use al_hle::win64_os_ext::xinput_ext::{
    XINPUT_BATTERY_INFORMATION, XINPUT_CAPABILITIES, XINPUT_GAMEPAD, XINPUT_KEYSTROKE,
    XINPUT_STATE, XINPUT_VIBRATION,
};
use al_hle::winsock_sandbox::{
    SandboxSockAddr, AF_INET, AF_INET6, AF_UNSPEC, FIONBIO, FIONREAD, INVALID_SOCKET, IPPROTO_IP,
    IPPROTO_TCP, IPPROTO_UDP, POLLERR, POLLHUP, POLLIN, POLLNVAL, POLLOUT, POLLRDBAND, POLLRDNORM,
    POLLWRNORM, SOCK_DGRAM, SOCK_STREAM, WINSOCK_VERSION_2_2,
};
use al_hle::xaudio2_com::{
    XAudio2Buffer, XAudio2VoiceState, XAudio2WaveFormatEx, XAudio2WaveFormatExtensible,
};

#[test]
fn core_os_process_and_filesystem_structs_match_win64_sdk() {
    // SYSTEM_INFO (48 bytes) serialized layout.
    let si = GuestSystemInfo::host_default().to_win64_bytes();
    assert_eq!(si.len(), 48);
    assert_eq!(u16::from_le_bytes([si[0], si[1]]), 9); // PROCESSOR_ARCHITECTURE_AMD64
    assert_eq!(u32::from_le_bytes(si[4..8].try_into().unwrap()), 4096); // dwPageSize
    assert_eq!(u64::from_le_bytes(si[8..16].try_into().unwrap()), 0x1_0000); // lpMinimumApplicationAddress
    assert_eq!(
        u64::from_le_bytes(si[16..24].try_into().unwrap()),
        0x7FFF_FFFE_FFFF
    ); // lpMaximumApplicationAddress
    assert_eq!(u32::from_le_bytes(si[36..40].try_into().unwrap()), 8664); // dwProcessorType
    assert_eq!(u32::from_le_bytes(si[40..44].try_into().unwrap()), 65_536); // dwAllocationGranularity

    // BY_HANDLE_FILE_INFORMATION (52 bytes)
    assert_eq!(size_of::<Win32ByHandleFileInformation>(), 52);
    assert_eq!(offset_of!(Win32ByHandleFileInformation, file_attributes), 0);
    assert_eq!(
        offset_of!(Win32ByHandleFileInformation, creation_time_low),
        4
    );
    assert_eq!(
        offset_of!(Win32ByHandleFileInformation, volume_serial_number),
        28
    );
    assert_eq!(offset_of!(Win32ByHandleFileInformation, file_size_high), 32);
    assert_eq!(offset_of!(Win32ByHandleFileInformation, file_size_low), 36);
    assert_eq!(
        offset_of!(Win32ByHandleFileInformation, number_of_links),
        40
    );
    assert_eq!(
        offset_of!(Win32ByHandleFileInformation, file_index_high),
        44
    );
    assert_eq!(offset_of!(Win32ByHandleFileInformation, file_index_low), 48);

    // FILETIME, SYSTEMTIME, TIME_ZONE_INFORMATION
    assert_eq!(size_of::<FileTime>(), 8);
    assert_eq!(size_of::<WinFileTime>(), 8);
    assert_eq!(size_of::<SystemTimeWin32>(), 16);
    assert_eq!(size_of::<OleSystemTime>(), 16);
    assert_eq!(size_of::<TimeZoneInformation>(), 172);
    assert_eq!(size_of::<SystemPowerStatus>(), 12);

    // OVERLAPPED (32 bytes), IO_STATUS_BLOCK (16 bytes), UNICODE_STRING (16 bytes), OBJECT_ATTRIBUTES (48 bytes)
    assert_eq!(size_of::<Overlapped>(), 32);
    assert_eq!(offset_of!(Overlapped, internal), 0);
    assert_eq!(offset_of!(Overlapped, internal_high), 8);
    assert_eq!(offset_of!(Overlapped, offset), 16);
    assert_eq!(offset_of!(Overlapped, offset_high), 20);
    assert_eq!(offset_of!(Overlapped, h_event), 24);
    assert_eq!(size_of::<IoStatusBlock>(), 16);
    assert_eq!(size_of::<UnicodeString>(), 16);
    assert_eq!(offset_of!(UnicodeString, buffer), 8);
    assert_eq!(size_of::<ObjectAttributes>(), 48);
    assert_eq!(offset_of!(ObjectAttributes, root_directory), 8);
    assert_eq!(offset_of!(ObjectAttributes, object_name), 16);
    assert_eq!(offset_of!(ObjectAttributes, attributes), 24);
    assert_eq!(offset_of!(ObjectAttributes, security_descriptor), 32);
    assert_eq!(
        offset_of!(ObjectAttributes, security_quality_of_service),
        40
    );

    // CRT finddata / stat / time structs
    assert_eq!(size_of::<FindData64>(), 304);
    assert_eq!(offset_of!(FindData64, size), 32);
    assert_eq!(offset_of!(FindData64, name), 40);
    assert_eq!(size_of::<FindData64W>(), 560);
    assert_eq!(offset_of!(FindData64W, size), 32);
    assert_eq!(offset_of!(FindData64W, name), 40);
    assert_eq!(size_of::<FindData64i32>(), 296);
    assert_eq!(offset_of!(FindData64i32, size), 32);
    assert_eq!(offset_of!(FindData64i32, name), 36);
    assert_eq!(size_of::<Win32FindStreamData>(), 600);
    assert_eq!(offset_of!(Win32FindStreamData, c_stream_name), 8);
    assert_eq!(size_of::<CrtStat32>(), 36);
    assert_eq!(size_of::<CrtStat64i32>(), 48);
    assert_eq!(offset_of!(CrtStat64i32, st_atime), 24);
    assert_eq!(size_of::<CrtStat64>(), 56);
    assert_eq!(offset_of!(CrtStat64, st_size), 24);
    assert_eq!(size_of::<Timeb64>(), 16);
    assert_eq!(size_of::<CrtUtimbuf64>(), 16);
    assert_eq!(size_of::<CrtTm>(), 36);

    // Process / thread / memory structs
    assert_eq!(size_of::<GroupAffinity>(), 16);
    assert_eq!(size_of::<NtClientId>(), 16);
    assert_eq!(size_of::<ThreadEntry32>(), 28);
    assert_eq!(size_of::<ModuleEntry32A>(), 568);
    assert_eq!(offset_of!(ModuleEntry32A, mod_base_addr), 24);
    assert_eq!(offset_of!(ModuleEntry32A, mod_base_size), 32);
    assert_eq!(offset_of!(ModuleEntry32A, h_module), 40);
    assert_eq!(offset_of!(ModuleEntry32A, sz_module), 48);
    assert_eq!(offset_of!(ModuleEntry32A, sz_exe_path), 304);
    assert_eq!(size_of::<ModuleInfo>(), 24);
    assert_eq!(offset_of!(ModuleInfo, size_of_image), 8);
    assert_eq!(offset_of!(ModuleInfo, entry_point), 16);
    assert_eq!(size_of::<ProcessMemoryCounters>(), 72);
    assert_eq!(offset_of!(ProcessMemoryCounters, peak_working_set_size), 8);
    assert_eq!(size_of::<PerformanceInformation>(), 104);
    assert_eq!(offset_of!(PerformanceInformation, commit_total), 8);
    assert_eq!(offset_of!(PerformanceInformation, handle_count), 88);
}

#[test]
fn virtual_query_and_pss_process_information_write_exact_win64_offsets() {
    // MEMORY_BASIC_INFORMATION (48 bytes on Win64)
    let mut mbi = [0xAAu8; 48];
    let ret = unsafe {
        hle_virtual_query_ex(
            usize::MAX as *mut c_void,
            0x0040_1234usize as *const c_void,
            mbi.as_mut_ptr(),
            48,
        )
    };
    assert_eq!(ret, 48);
    assert_eq!(u64::from_le_bytes(mbi[0..8].try_into().unwrap()), 0x40_1000); // BaseAddress
    assert_eq!(
        u64::from_le_bytes(mbi[8..16].try_into().unwrap()),
        0x40_1000
    ); // AllocationBase
    assert_eq!(u32::from_le_bytes(mbi[16..20].try_into().unwrap()), 0x04); // AllocationProtect
    assert_eq!(u64::from_le_bytes(mbi[24..32].try_into().unwrap()), 4096); // RegionSize
    assert_eq!(u32::from_le_bytes(mbi[32..36].try_into().unwrap()), 0x1000); // State (MEM_COMMIT)
    assert_eq!(u32::from_le_bytes(mbi[36..40].try_into().unwrap()), 0x04); // Protect
    assert_eq!(u32::from_le_bytes(mbi[40..44].try_into().unwrap()), 0x20000); // Type (MEM_PRIVATE)

    // PSS_PROCESS_INFORMATION (`processsnapshot.h`, Win64): ProcessId is at offset 28..32.
    let mut snap: *mut c_void = ptr::null_mut();
    unsafe {
        assert_eq!(
            hle_pss_capture_snapshot(usize::MAX as *mut c_void, 0, 0, &raw mut snap),
            0
        );
        let mut too_small = [0u8; 24];
        assert_ne!(
            hle_pss_query_snapshot(snap, 0, too_small.as_mut_ptr().cast(), 24),
            0,
            "buffer smaller than 32 bytes must not satisfy PSS_PROCESS_INFORMATION ProcessId"
        );
        let mut pss = [0xFFu8; 40];
        assert_eq!(
            hle_pss_query_snapshot(snap, 0, pss.as_mut_ptr().cast(), 40),
            0
        );
        assert_eq!(
            u64::from_le_bytes(pss[16..24].try_into().unwrap()),
            0,
            "AffinityMask at offset 16 must remain zero"
        );
        assert_eq!(
            u32::from_le_bytes(pss[28..32].try_into().unwrap()),
            1000,
            "ProcessId must be at Win64 offset 28"
        );
        assert_eq!(hle_pss_free_snapshot(usize::MAX as *mut c_void, snap), 0);
    }
}

#[test]
fn winsock_ip_and_http_structs_and_constants_match_win64_sdk() {
    assert_eq!(WINSOCK_VERSION_2_2, 0x0202);
    assert_eq!(INVALID_SOCKET, u64::MAX);
    assert_eq!(AF_UNSPEC, 0);
    assert_eq!(AF_INET, 2);
    assert_eq!(AF_INET6, 23);
    assert_eq!(SOCK_STREAM, 1);
    assert_eq!(SOCK_DGRAM, 2);
    assert_eq!(IPPROTO_IP, 0);
    assert_eq!(IPPROTO_TCP, 6);
    assert_eq!(IPPROTO_UDP, 17);
    assert_eq!(FIONREAD, 0x4004_667F);
    assert_eq!(FIONBIO, 0x8004_667Eu32 as i32);
    assert_eq!(POLLRDNORM, 0x0100);
    assert_eq!(POLLRDBAND, 0x0200);
    assert_eq!(POLLIN, POLLRDNORM | POLLRDBAND);
    assert_eq!(POLLWRNORM, 0x0010);
    assert_eq!(POLLOUT, POLLWRNORM);
    assert_eq!(POLLERR, 0x0001);
    assert_eq!(POLLHUP, 0x0002);
    assert_eq!(POLLNVAL, 0x0004);

    // sockaddr_in / sockaddr_in6 wire format
    let mut sa4 = [0u8; 16];
    sa4[0..2].copy_from_slice(&(AF_INET as u16).to_le_bytes());
    sa4[2..4].copy_from_slice(&8080u16.to_be_bytes());
    sa4[4..8].copy_from_slice(&[127, 0, 0, 1]);
    assert_eq!(
        SandboxSockAddr::from_sockaddr_bytes(&sa4).unwrap(),
        SandboxSockAddr::ipv4([127, 0, 0, 1], 8080)
    );
    let mut sa6 = [0u8; 28];
    sa6[0..2].copy_from_slice(&(AF_INET6 as u16).to_le_bytes());
    sa6[2..4].copy_from_slice(&443u16.to_be_bytes());
    sa6[23] = 1;
    assert_eq!(
        SandboxSockAddr::from_sockaddr_bytes(&sa6).unwrap(),
        SandboxSockAddr::ipv6([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], 443)
    );

    // WSABUF / WSAPOLLFD / WSANETWORKEVENTS / ADDRINFOA
    assert_eq!(size_of::<Cli5WsaBuf>(), 16);
    assert_eq!(offset_of!(Cli5WsaBuf, buf), 8);
    assert_eq!(size_of::<Cli7WsaBuf>(), 16);
    assert_eq!(size_of::<WsaPollFd>(), 16);
    assert_eq!(offset_of!(WsaPollFd, events), 8);
    assert_eq!(offset_of!(WsaPollFd, revents), 10);
    assert_eq!(size_of::<WsaNetworkEvents>(), 44);
    assert_eq!(size_of::<AddrInfoA>(), 48);
    assert_eq!(offset_of!(AddrInfoA, ai_addrlen), 16);
    assert_eq!(offset_of!(AddrInfoA, ai_canonname), 24);
    assert_eq!(offset_of!(AddrInfoA, ai_addr), 32);
    assert_eq!(offset_of!(AddrInfoA, ai_next), 40);

    // ICMP / IP Helper (`ipexport.h`: IPV6_ADDRESS_EX is packed(1) = 26B, ICMPV6_ECHO_REPLY = 36B)
    assert_eq!(size_of::<IpOptionInformation>(), 16);
    assert_eq!(offset_of!(IpOptionInformation, options_data), 8);
    assert_eq!(size_of::<IcmpEchoReply>(), 40);
    assert_eq!(offset_of!(IcmpEchoReply, data), 16);
    assert_eq!(offset_of!(IcmpEchoReply, options), 24);
    assert_eq!(size_of::<Ipv6AddressExBytes>(), 26);
    assert_eq!(align_of::<Ipv6AddressExBytes>(), 1);
    assert_eq!(size_of::<Icmpv6EchoReply>(), 36);
    assert_eq!(offset_of!(Icmpv6EchoReply, status), 28);
    assert_eq!(offset_of!(Icmpv6EchoReply, round_trip_time), 32);
    assert_eq!(size_of::<MibIpForwardRow>(), 56);
    assert_eq!(size_of::<MibIpForwardTable>(), 60);

    // WinHTTP / WinINet / NetWksta
    assert_eq!(size_of::<WinHttpUrlComponentsW>(), 104);
    assert_eq!(offset_of!(WinHttpUrlComponentsW, lpsz_scheme), 8);
    assert_eq!(offset_of!(WinHttpUrlComponentsW, lpsz_host_name), 24);
    assert_eq!(offset_of!(WinHttpUrlComponentsW, n_port), 36);
    assert_eq!(offset_of!(WinHttpUrlComponentsW, lpsz_user_name), 40);
    assert_eq!(offset_of!(WinHttpUrlComponentsW, dw_extra_info_length), 96);
    assert_eq!(size_of::<WinInetUrlComponentsA>(), 104);
    assert_eq!(size_of::<WinInetUrlComponentsW>(), 104);
    assert_eq!(size_of::<WINHTTP_CURRENT_USER_IE_PROXY_CONFIG>(), 32);
    assert_eq!(size_of::<WINHTTP_PROXY_INFO>(), 24);
    assert_eq!(size_of::<WKSTA_INFO_100>(), 32);
}

#[test]
fn gui_shell_console_security_and_audio_structs_match_win64_sdk() {
    // GUI / User32 / GDI
    assert_eq!(size_of::<Point>(), 8);
    assert_eq!(size_of::<GdiPoint>(), 8);
    assert_eq!(size_of::<GdiSize>(), 8);
    assert_eq!(size_of::<GuiRect>(), 16);
    assert_eq!(size_of::<GdiRect>(), 16);
    assert_eq!(size_of::<WndClassExA>(), 80);
    assert_eq!(offset_of!(WndClassExA, lpfn_wnd_proc), 8);
    assert_eq!(offset_of!(WndClassExA, h_icon_sm), 72);
    assert_eq!(size_of::<WndClassExW>(), 80);
    assert_eq!(offset_of!(WndClassExW, lpfn_wnd_proc), 8);
    assert_eq!(offset_of!(WndClassExW, h_icon_sm), 72);
    assert_eq!(size_of::<WindowPlacement>(), 44);
    assert_eq!(size_of::<LogFontW>(), 92);
    assert_eq!(size_of::<LogBrush>(), 16);
    assert_eq!(size_of::<LogPen>(), 16);
    assert_eq!(size_of::<TextMetricW>(), 60);
    assert_eq!(size_of::<PixelFormatDescriptor>(), 40);
    assert_eq!(size_of::<IconInfo>(), 32);
    assert_eq!(offset_of!(IconInfo, hbm_mask), 16);
    assert_eq!(size_of::<MenuItemInfoW>(), 80);
    assert_eq!(offset_of!(MenuItemInfoW, h_sub_menu), 24);
    assert_eq!(offset_of!(MenuItemInfoW, hbmp_item), 72);
    assert_eq!(size_of::<MenuInfo>(), 40);
    assert_eq!(size_of::<GuiMenuBarInfo>(), 48);
    assert_eq!(size_of::<TpmParams>(), 20);
    assert_eq!(size_of::<MouseInput>(), 32);
    assert_eq!(size_of::<KeybdInput>(), 24);
    assert_eq!(size_of::<HardwareInput>(), 8);
    assert_eq!(size_of::<Win64Input>(), 40);
    assert_eq!(offset_of!(Win64Input, payload), 8);
    assert_eq!(size_of::<HighContrastA>(), 16);
    assert_eq!(size_of::<AnimationInfo>(), 8);
    assert_eq!(size_of::<FlashWindowInfo>(), 32);
    assert_eq!(size_of::<DlgTemplate>(), 18);
    assert_eq!(size_of::<PointerInfo>(), 96);
    assert_eq!(offset_of!(PointerInfo, performance_count), 80);
    assert_eq!(size_of::<PointerPenInfo>(), 120);
    assert_eq!(size_of::<TouchInput>(), 48);
    assert_eq!(size_of::<RidDeviceInfo>(), 32);
    assert_eq!(size_of::<DisplayConfigModeInfo>(), 64);
    assert_eq!(size_of::<DisplayConfigTargetDeviceName>(), 420);
    assert_eq!(size_of::<DisplayConfigTargetPreferredMode>(), 80);
    assert_eq!(size_of::<DwmBlurBehind>(), 24);
    assert_eq!(size_of::<Margins>(), 16);
    assert_eq!(size_of::<SpDevinfoData>(), 32);

    // Shell / CommCtrl / IMM
    assert_eq!(size_of::<ShFileInfoW>(), 696);
    assert_eq!(offset_of!(ShFileInfoW, sz_display_name), 16);
    assert_eq!(offset_of!(ShFileInfoW, sz_type_name), 536);
    assert_eq!(size_of::<ShellExecuteInfoW>(), 112);
    assert_eq!(offset_of!(ShellExecuteInfoW, h_inst_app), 56);
    assert_eq!(offset_of!(ShellExecuteInfoW, h_process), 104);
    assert_eq!(size_of::<ShFileOpStructW>(), 56);
    assert_eq!(offset_of!(ShFileOpStructW, f_flags), 32);
    assert_eq!(offset_of!(ShFileOpStructW, f_any_operations_aborted), 36);
    assert_eq!(size_of::<ShQueryRbInfo>(), 24);
    assert_eq!(size_of::<NotifyIconIdentifier>(), 40);
    assert_eq!(size_of::<InitCommonControlsEx>(), 8);
    assert_eq!(size_of::<DllVersionInfo>(), 20);
    assert_eq!(size_of::<DllVersionInfo2>(), 32);
    assert_eq!(size_of::<TaskDialogButton>(), 12);
    assert_eq!(size_of::<TaskDialogConfig>(), 160);
    assert_eq!(size_of::<CompositionForm>(), 28);
    assert_eq!(size_of::<CandidateForm>(), 32);

    // Console
    assert_eq!(size_of::<Coord>(), 4);
    assert_eq!(size_of::<Cli11SmallRect>(), 8);
    assert_eq!(size_of::<CharInfo>(), 4);
    assert_eq!(size_of::<ConsoleCursorInfo>(), 8);
    assert_eq!(size_of::<ConsoleScreenBufferInfo>(), 22);
    assert_eq!(size_of::<ConsoleScreenBufferInfoEx>(), 96);
    assert_eq!(offset_of!(ConsoleScreenBufferInfoEx, color_table), 32);

    // Security / Crypto / SSPI
    assert_eq!(size_of::<CredentialAttributeW>(), 24);
    assert_eq!(size_of::<CredentialW>(), 80);
    assert_eq!(offset_of!(CredentialW, last_written), 24);
    assert_eq!(offset_of!(CredentialW, credential_blob), 40);
    assert_eq!(offset_of!(CredentialW, attributes), 56);
    assert_eq!(size_of::<TrusteeW>(), 32);
    assert_eq!(size_of::<Win32AclHeader>(), 8);
    assert_eq!(size_of::<GenericMapping>(), 16);
    assert_eq!(size_of::<SecHandle>(), 16);
    assert_eq!(size_of::<SecBuffer>(), 16);
    assert_eq!(size_of::<SecBufferDesc>(), 16);
    assert_eq!(size_of::<SecPkgContext_StreamSizes>(), 20);
    assert_eq!(size_of::<BcryptBuffer>(), 16);
    assert_eq!(size_of::<BcryptBufferDesc>(), 16);
    assert_eq!(size_of::<BcryptPssPaddingInfo>(), 16);
    assert_eq!(size_of::<BcryptAuthenticatedCipherModeInfo>(), 88);
    assert_eq!(offset_of!(BcryptAuthenticatedCipherModeInfo, cb_data), 72);
    assert_eq!(offset_of!(BcryptAuthenticatedCipherModeInfo, dw_flags), 80);
    assert_eq!(size_of::<CryptoApiBlob>(), 16);
    assert_eq!(size_of::<CryptAlgorithmIdentifier>(), 24);
    assert_eq!(size_of::<CryptBitBlob>(), 24);
    assert_eq!(size_of::<CertPublicKeyInfo>(), 48);
    assert_eq!(size_of::<CertInfo>(), 208);
    assert_eq!(size_of::<CertChainPolicyStatus>(), 24);
    assert_eq!(size_of::<CertContext>(), 40);
    assert_eq!(size_of::<CryptDataBlob>(), 16);
    assert_eq!(size_of::<CertExtension>(), 32);

    // OLE / COM / Audio / XInput
    assert_eq!(size_of::<SafeArrayBound>(), 8);
    assert_eq!(size_of::<SafeArray>(), 32);
    assert_eq!(size_of::<GodotSafeArray>(), 32);
    assert_eq!(size_of::<Variant>(), 24);
    assert_eq!(size_of::<PropertyKey>(), 20);
    assert_eq!(size_of::<StgMedium>(), 24);
    assert_eq!(size_of::<WaveFormatEx>(), 18);
    assert_eq!(size_of::<XAudio2WaveFormatEx>(), 18);
    assert_eq!(size_of::<XAudio2WaveFormatExtensible>(), 40);
    assert_eq!(size_of::<XAudio2Buffer>(), 44);
    assert_eq!(size_of::<XAudio2VoiceState>(), 20);
    assert_eq!(size_of::<XINPUT_GAMEPAD>(), 12);
    assert_eq!(size_of::<XINPUT_STATE>(), 16);
    assert_eq!(size_of::<XINPUT_VIBRATION>(), 4);
    assert_eq!(size_of::<XINPUT_CAPABILITIES>(), 20);
    assert_eq!(size_of::<XINPUT_BATTERY_INFORMATION>(), 2);
    assert_eq!(size_of::<XINPUT_KEYSTROKE>(), 8);
}
