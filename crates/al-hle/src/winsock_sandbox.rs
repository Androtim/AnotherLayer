//! Offline-jailed Winsock2 (`ws2_32.dll` / `wsock32.dll`) HLE sandbox shims.
//!
//! Zero host OS sockets or DNS queries are ever created or issued:
//! - `WSAStartup` / `WSACleanup` / `WSAGetLastError` / `WSASetLastError` track per-process
//!   Winsock initialization state cleanly.
//! - `socket` / `closesocket` manage purely synthetic in-memory socket descriptors.
//! - `bind` / `connect` / `getaddrinfo` allow local loopback (`127.0.0.0/8`, `::1`, `localhost`)
//!   simulation ONLY, and deterministically reject any external network address or hostname with
//!   `WSAEHOSTUNREACH` (`10065`) without touching the host network stack.
// Spec: https://learn.microsoft.com/en-us/windows/win32/winsock/windows-sockets-start-page-2

use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const WS2_32_DLL: &str = "ws2_32.dll";

/// Winsock 2.2 version word (`0x0202`).
pub const WINSOCK_VERSION_2_2: u16 = 0x0202;
/// Sentinel invalid socket handle (`!0u64`).
pub const INVALID_SOCKET: u64 = u64::MAX;
/// Standard Winsock error return value (`-1`).
pub const SOCKET_ERROR: i32 = -1;

/// Address families (`AF_UNSPEC`, `AF_UNIX`, `AF_INET`, `AF_INET6`).
pub const AF_UNSPEC: i32 = 0;
pub const AF_UNIX: i32 = 1;
pub const AF_INET: i32 = 2;
pub const AF_INET6: i32 = 23;

/// Socket types (`SOCK_STREAM`, `SOCK_DGRAM`).
pub const SOCK_STREAM: i32 = 1;
pub const SOCK_DGRAM: i32 = 2;

/// Protocols (`IPPROTO_IP`, `IPPROTO_TCP`, `IPPROTO_UDP`, `IPPROTO_IPV6`).
pub const IPPROTO_IP: i32 = 0;
pub const IPPROTO_TCP: i32 = 6;
pub const IPPROTO_UDP: i32 = 17;
pub const IPPROTO_IPV6: i32 = 41;

/// IPv6 socket option constants (ws2ipdef.h).
pub const IPV6_V6ONLY: i32 = 27;

/// Winsock error codes (WinError.h / Winsock2 specification).
pub const WSA_SUCCESS: i32 = 0;
pub const WSAEINTR: i32 = 10004;
pub const WSAEINVAL: i32 = 10022;
pub const WSAEMFILE: i32 = 10024;
pub const WSAEWOULDBLOCK: i32 = 10035;
pub const WSAENOTSOCK: i32 = 10038;
pub const WSAEMSGSIZE: i32 = 10040;
pub const WSAEAFNOSUPPORT: i32 = 10047;
pub const WSAEADDRINUSE: i32 = 10048;
pub const WSAENOBUFS: i32 = 10055;
pub const WSAENOTCONN: i32 = 10057;
pub const WSAECONNREFUSED: i32 = 10061;
pub const WSAEHOSTUNREACH: i32 = 10065;
pub const WSAVERNOTSUPPORTED: i32 = 10092;
pub const WSANOTINITIALISED: i32 = 10093;

/// Hard resource caps protecting the offline Winsock2 sandbox from guest memory/handle exhaustion.
pub const MAX_SANDBOX_SOCKETS: usize = 4096;
pub const MAX_TCP_STREAM_BUFFER_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_UDP_DATAGRAM_BYTES: usize = 65_507;
pub const MAX_UDP_INBOX_PACKETS: usize = 1024;
pub const MAX_UDP_INBOX_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_POLL_FDS: usize = MAX_SANDBOX_SOCKETS;
pub const MAX_ACCEPT_BACKLOG: usize = 512;
pub const MAX_SOCKOPT_BYTES: usize = 4096;
pub const MAX_SOCKOPT_ENTRIES: usize = 128;
pub const MAX_UNIX_PATH_BYTES: usize = 108;
pub const MAX_HOSTNAME_BYTES: usize = 255;
pub const MAX_SERVICE_NAME_BYTES: usize = 64;

/// `ioctlsocket` command constants.
pub const FIONREAD: i32 = 0x4004_667F;
pub const FIONBIO: i32 = 0x8004_667Eu32 as i32;

/// `WSAPoll` event bitmask constants (WinSock2.h).
pub const POLLRDNORM: i16 = 0x0100;
pub const POLLRDBAND: i16 = 0x0200;
pub const POLLIN: i16 = POLLRDNORM | POLLRDBAND;
pub const POLLWRNORM: i16 = 0x0010;
pub const POLLOUT: i16 = POLLWRNORM;
pub const POLLERR: i16 = 0x0001;
pub const POLLHUP: i16 = 0x0002;
pub const POLLNVAL: i16 = 0x0004;

/// `WSADATA` summary returned by `WSAStartup`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WsaDataInfo {
    pub version: u16,
    pub high_version: u16,
    pub description: &'static str,
    pub system_status: &'static str,
}

/// IPv4 or IPv6 socket address evaluated by `bind` and `connect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SandboxSockAddr {
    V4 { ip: [u8; 4], port: u16 },
    V6 { ip: [u8; 16], port: u16 },
}

impl SandboxSockAddr {
    /// Constructs an IPv4 socket address.
    #[must_use]
    pub const fn ipv4(ip: [u8; 4], port: u16) -> Self {
        Self::V4 { ip, port }
    }

    /// Constructs an IPv6 socket address.
    #[must_use]
    pub const fn ipv6(ip: [u8; 16], port: u16) -> Self {
        Self::V6 { ip, port }
    }

    /// Returns `true` strictly for loopback addresses (`127.0.0.0/8` or `::1`).
    #[must_use]
    pub const fn is_loopback(self) -> bool {
        match self {
            Self::V4 { ip, .. } => ip[0] == 127,
            Self::V6 { ip, .. } => {
                (ip[0] == 0
                    && ip[1] == 0
                    && ip[2] == 0
                    && ip[3] == 0
                    && ip[4] == 0
                    && ip[5] == 0
                    && ip[6] == 0
                    && ip[7] == 0
                    && ip[8] == 0
                    && ip[9] == 0
                    && ip[10] == 0
                    && ip[11] == 0
                    && ip[12] == 0
                    && ip[13] == 0
                    && ip[14] == 0
                    && ip[15] == 1)
                    || (ip[0] == 0
                        && ip[1] == 0
                        && ip[2] == 0
                        && ip[3] == 0
                        && ip[4] == 0
                        && ip[5] == 0
                        && ip[6] == 0
                        && ip[7] == 0
                        && ip[8] == 0
                        && ip[9] == 0
                        && ip[10] == 0xff
                        && ip[11] == 0xff
                        && ip[12] == 127)
            }
        }
    }

    /// Returns the embedded IPv4 address if this is an IPv4-mapped IPv6 address (`::ffff:a.b.c.d`).
    #[must_use]
    pub const fn to_ipv4_mapped(self) -> Option<[u8; 4]> {
        match self {
            Self::V6 { ip, .. }
                if ip[0] == 0
                    && ip[1] == 0
                    && ip[2] == 0
                    && ip[3] == 0
                    && ip[4] == 0
                    && ip[5] == 0
                    && ip[6] == 0
                    && ip[7] == 0
                    && ip[8] == 0
                    && ip[9] == 0
                    && ip[10] == 0xff
                    && ip[11] == 0xff =>
            {
                Some([ip[12], ip[13], ip[14], ip[15]])
            }
            _ => None,
        }
    }

    /// Promotes an IPv4 address to its IPv4-mapped IPv6 form (`::ffff:a.b.c.d`).
    #[must_use]
    pub const fn to_v6_mapped(self) -> Self {
        match self {
            Self::V4 { ip, port } => Self::V6 {
                ip: [
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, ip[0], ip[1], ip[2], ip[3],
                ],
                port,
            },
            Self::V6 { .. } => self,
        }
    }

    /// Returns `true` for unspecified wildcard addresses (`0.0.0.0` or `::`).
    #[must_use]
    pub const fn is_unspecified(self) -> bool {
        match self {
            Self::V4 { ip, .. } => ip[0] == 0 && ip[1] == 0 && ip[2] == 0 && ip[3] == 0,
            Self::V6 { ip, .. } => {
                ip[0] == 0
                    && ip[1] == 0
                    && ip[2] == 0
                    && ip[3] == 0
                    && ip[4] == 0
                    && ip[5] == 0
                    && ip[6] == 0
                    && ip[7] == 0
                    && ip[8] == 0
                    && ip[9] == 0
                    && ip[10] == 0
                    && ip[11] == 0
                    && ip[12] == 0
                    && ip[13] == 0
                    && ip[14] == 0
                    && ip[15] == 0
            }
        }
    }

    /// Returns the address family (`AF_INET` or `AF_INET6`).
    #[must_use]
    pub const fn family(self) -> i32 {
        match self {
            Self::V4 { .. } => AF_INET,
            Self::V6 { .. } => AF_INET6,
        }
    }

    /// Returns the port in host byte order.
    #[must_use]
    pub const fn port(self) -> u16 {
        match self {
            Self::V4 { port, .. } | Self::V6 { port, .. } => port,
        }
    }

    /// Parses raw Win32 `sockaddr_in` (16+ bytes) or `sockaddr_in6` (28+ bytes).
    pub fn from_sockaddr_bytes(bytes: &[u8]) -> Result<Self, i32> {
        if bytes.len() < 8 {
            return Err(WSAEINVAL);
        }
        let family = i32::from(u16::from_le_bytes([bytes[0], bytes[1]]));
        let port = u16::from_be_bytes([bytes[2], bytes[3]]);
        match family {
            AF_INET => {
                let ip = [bytes[4], bytes[5], bytes[6], bytes[7]];
                Ok(Self::V4 { ip, port })
            }
            AF_INET6 => {
                if bytes.len() < 24 {
                    return Err(WSAEINVAL);
                }
                let mut ip = [0u8; 16];
                ip.copy_from_slice(&bytes[8..24]);
                Ok(Self::V6 { ip, port })
            }
            _ => Err(WSAEAFNOSUPPORT),
        }
    }
}

/// Synthetic `addrinfo` entry returned by sandboxed `getaddrinfo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxAddrInfo {
    pub family: i32,
    pub sock_type: i32,
    pub protocol: i32,
    pub addr: SandboxSockAddr,
    pub canon_name: String,
}

/// Socket readiness subsets returned by [`WinsockSandbox::select`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SelectReadySets {
    pub read: Vec<u64>,
    pub write: Vec<u64>,
    pub except: Vec<u64>,
}

/// Telemetry counters for offline-jailed Winsock sandbox verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WinsockSandboxStats {
    pub wsa_refcount: u32,
    pub open_sockets: usize,
    pub bound_loopback_ports: usize,
    pub sockets_created: u64,
    pub sockets_closed: u64,
    pub loopback_binds: u64,
    pub loopback_connects: u64,
    pub external_blocked_calls: u64,
    pub getaddrinfo_loopback_hits: u64,
}

#[derive(Debug, Default)]
struct LoopbackTcpPipe {
    buf: Mutex<VecDeque<u8>>,
    closed: AtomicBool,
}

/// Parses a Win32 `sockaddr_un` (`AF_UNIX = 1`, `sun_path[108]`) into a normalized UTF-8 key.
#[must_use]
pub fn parse_sockaddr_un_path(bytes: &[u8]) -> Option<String> {
    if bytes.len() < 2 {
        return None;
    }
    let family = i32::from(u16::from_le_bytes([bytes[0], bytes[1]]));
    if family != AF_UNIX {
        return None;
    }
    let path_bytes = &bytes[2..bytes.len().min(110)];
    let trimmed = if let Some(nul) = path_bytes.iter().position(|&b| b == 0) {
        &path_bytes[..nul]
    } else {
        path_bytes
    };
    Some(String::from_utf8_lossy(trimmed).into_owned())
}

/// Writes a Win32 `sockaddr_un` (`AF_UNIX = 1`, `sun_path[108]`) into `out`, returning bytes written.
#[must_use]
pub fn write_sockaddr_un_path(out: &mut [u8], path: &str) -> Option<usize> {
    if out.len() < 2 {
        return None;
    }
    let raw = path.as_bytes();
    let max_path = out.len().saturating_sub(2).min(108);
    let copy_len = raw.len().min(max_path.saturating_sub(1));
    let total = (2 + copy_len + 1).min(out.len());
    out[..total].fill(0);
    out[0..2].copy_from_slice(&(AF_UNIX as u16).to_le_bytes());
    if copy_len > 0 && 2 + copy_len <= out.len() {
        out[2..2 + copy_len].copy_from_slice(&raw[..copy_len]);
    }
    Some(total)
}

#[derive(Debug, Clone)]
struct PendingTcpAccept {
    client_sock: u64,
    peer_addr: SandboxSockAddr,
    peer_unix_path: Option<String>,
    server_rx: Arc<LoopbackTcpPipe>,
    server_tx: Arc<LoopbackTcpPipe>,
}

#[derive(Debug, Clone)]
struct SandboxSocketState {
    family: i32,
    sock_type: i32,
    _protocol: i32,
    bound_addr: Option<SandboxSockAddr>,
    unix_path: Option<String>,
    owns_port_binding: bool,
    connected_peer: Option<SandboxSockAddr>,
    peer_socket: Option<u64>,
    pending_listener: Option<u64>,
    non_blocking: bool,
    listening: bool,
    connect_failed: bool,
    ipv6_v6only: bool,
    accept_queue: VecDeque<PendingTcpAccept>,
    rx_stream: Option<Arc<LoopbackTcpPipe>>,
    tx_stream: Option<Arc<LoopbackTcpPipe>>,
    udp_inbox: VecDeque<(SandboxSockAddr, Vec<u8>)>,
    sock_opts: BTreeMap<(i32, i32), Vec<u8>>,
}

#[derive(Debug, Default)]
struct WinsockInner {
    wsa_refcount: u32,
    sockets: BTreeMap<u64, SandboxSocketState>,
    bound_ports: BTreeSet<(i32, i32, u16)>,
    bound_unix_paths: BTreeSet<String>,
    next_ephemeral_port: u16,
    sockets_created: u64,
    sockets_closed: u64,
    loopback_binds: u64,
    loopback_connects: u64,
    external_blocked_calls: u64,
    getaddrinfo_loopback_hits: u64,
}

thread_local! {
    // Spec: Win32 Winsock2 `WSAGetLastError` / `WSASetLastError` are per-thread.
    static WSA_THREAD_LAST_ERROR: std::cell::Cell<i32> = const { std::cell::Cell::new(WSA_SUCCESS) };
}

/// Thread-safe, strictly offline-jailed Winsock2 HLE subsystem.
#[derive(Debug)]
pub struct WinsockSandbox {
    next_socket: AtomicU64,
    exiting: AtomicBool,
    inner: Mutex<WinsockInner>,
    cv: Condvar,
}

impl Default for WinsockSandbox {
    fn default() -> Self {
        Self::new()
    }
}

impl WinsockSandbox {
    /// Creates a new offline-jailed `WinsockSandbox`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_socket: AtomicU64::new(0x1000),
            exiting: AtomicBool::new(false),
            inner: Mutex::new(WinsockInner {
                next_ephemeral_port: 49152,
                ..WinsockInner::default()
            }),
            cv: Condvar::new(),
        }
    }

    /// Signals process-wide exit so any guest thread waiting in `accept`, `recv`,
    /// `recvfrom`, `select`, or `poll` wakes immediately instead of blocking.
    pub fn signal_process_exit(&self) {
        self.exiting.store(true, Ordering::Release);
        let _g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.cv.notify_all();
    }

    /// Returns `true` if [`Self::signal_process_exit`] has been called.
    #[must_use]
    pub fn is_process_exiting(&self) -> bool {
        self.exiting.load(Ordering::Acquire)
    }

    /// Returns the calling thread's last Winsock error (`WSAGetLastError`).
    #[must_use]
    pub fn get_last_error(&self) -> i32 {
        WSA_THREAD_LAST_ERROR.with(std::cell::Cell::get)
    }

    /// Sets the calling thread's Winsock error code (`WSASetLastError`).
    pub fn set_last_error(&self, err: i32) {
        WSA_THREAD_LAST_ERROR.with(|c| c.set(err));
    }

    /// `WSAStartup(wVersionRequested, lpWSAData)` shim.
    pub fn wsa_startup(
        &self,
        requested_version: u16,
        recorder: &FlightRecorder,
    ) -> Result<WsaDataInfo, i32> {
        let major = requested_version & 0x00FF;
        if !(1..=2).contains(&major) {
            self.set_last_error(WSAVERNOTSUPPORTED);
            recorder.record_hle_call(WS2_32_DLL, "WSAStartup", HleCallDisposition::Handled);
            return Err(WSAVERNOTSUPPORTED);
        }

        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.wsa_refcount = g.wsa_refcount.saturating_add(1);
        self.set_last_error(WSA_SUCCESS);
        recorder.record_hle_call(WS2_32_DLL, "WSAStartup", HleCallDisposition::Handled);
        Ok(WsaDataInfo {
            version: WINSOCK_VERSION_2_2,
            high_version: WINSOCK_VERSION_2_2,
            description: "AnotherLayer Offline Winsock 2.2 Sandbox",
            system_status: "Offline Loopback-Only Jail",
        })
    }

    /// `WSACleanup()` shim.
    pub fn wsa_cleanup(&self, recorder: &FlightRecorder) -> i32 {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "WSACleanup", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return SOCKET_ERROR;
        }
        g.wsa_refcount -= 1;
        if g.wsa_refcount == 0 {
            for state in g.sockets.values() {
                if let Some(ref tx) = state.tx_stream {
                    tx.closed.store(true, Ordering::Release);
                }
                if let Some(ref rx) = state.rx_stream {
                    rx.closed.store(true, Ordering::Release);
                }
                for pending in &state.accept_queue {
                    pending.server_rx.closed.store(true, Ordering::Release);
                    pending.server_tx.closed.store(true, Ordering::Release);
                }
            }
            g.sockets.clear();
            g.bound_ports.clear();
            g.bound_unix_paths.clear();
            self.cv.notify_all();
        }
        self.set_last_error(WSA_SUCCESS);
        WSA_SUCCESS
    }

    /// `socket(af, type, protocol)` shim allocating a synthetic in-memory handle.
    pub fn socket(&self, af: i32, sock_type: i32, protocol: i32, recorder: &FlightRecorder) -> u64 {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "socket", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return INVALID_SOCKET;
        }
        if !matches!(af, AF_UNIX | AF_INET | AF_INET6) {
            self.set_last_error(WSAEAFNOSUPPORT);
            return INVALID_SOCKET;
        }
        if af == AF_UNIX {
            if sock_type != SOCK_STREAM {
                self.set_last_error(WSAEINVAL);
                return INVALID_SOCKET;
            }
        } else if !matches!(sock_type, SOCK_STREAM | SOCK_DGRAM) {
            self.set_last_error(WSAEINVAL);
            return INVALID_SOCKET;
        }
        let resolved_proto = if af == AF_UNIX {
            if protocol != 0 {
                self.set_last_error(WSAEINVAL);
                return INVALID_SOCKET;
            }
            0
        } else {
            match (sock_type, protocol) {
                (SOCK_STREAM, IPPROTO_IP | IPPROTO_TCP) => IPPROTO_TCP,
                (SOCK_DGRAM, IPPROTO_IP | IPPROTO_UDP) => IPPROTO_UDP,
                _ => {
                    self.set_last_error(WSAEINVAL);
                    return INVALID_SOCKET;
                }
            }
        };

        if g.sockets.len() >= MAX_SANDBOX_SOCKETS {
            self.set_last_error(WSAEMFILE);
            return INVALID_SOCKET;
        }
        let sock = self.next_socket.fetch_add(1, Ordering::Relaxed);
        g.sockets.insert(
            sock,
            SandboxSocketState {
                family: af,
                sock_type,
                _protocol: resolved_proto,
                bound_addr: None,
                unix_path: None,
                owns_port_binding: false,
                connected_peer: None,
                peer_socket: None,
                pending_listener: None,
                non_blocking: false,
                listening: false,
                connect_failed: false,
                ipv6_v6only: true,
                accept_queue: VecDeque::new(),
                rx_stream: None,
                tx_stream: None,
                udp_inbox: VecDeque::new(),
                sock_opts: BTreeMap::new(),
            },
        );
        g.sockets_created += 1;
        self.set_last_error(WSA_SUCCESS);
        sock
    }

    /// `closesocket(s)` shim releasing synthetic socket state & loopback port bindings.
    pub fn closesocket(&self, sock: u64, recorder: &FlightRecorder) -> i32 {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "closesocket", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return SOCKET_ERROR;
        }
        let Some(state) = g.sockets.remove(&sock) else {
            self.set_last_error(WSAENOTSOCK);
            return SOCKET_ERROR;
        };
        if let Some(tx) = state.tx_stream {
            tx.closed.store(true, Ordering::Release);
        }
        if let Some(rx) = state.rx_stream {
            rx.closed.store(true, Ordering::Release);
        }
        for pending in state.accept_queue {
            pending.server_rx.closed.store(true, Ordering::Release);
            pending.server_tx.closed.store(true, Ordering::Release);
        }
        if state.owns_port_binding {
            if let Some(bound) = state.bound_addr {
                g.bound_ports
                    .remove(&(state.family, state.sock_type, bound.port()));
            }
            if let Some(path) = state.unix_path {
                g.bound_unix_paths.remove(&path);
            }
        }
        g.sockets_closed += 1;
        self.cv.notify_all();
        self.set_last_error(WSA_SUCCESS);
        WSA_SUCCESS
    }

    /// `bind(s, name, namelen)` shim: permits loopback (`127.0.0.0/8`, `::1`, or unspecified
    /// clamped to loopback) and blocks all external addresses with `WSAEHOSTUNREACH`.
    pub fn bind(&self, sock: u64, addr: SandboxSockAddr, recorder: &FlightRecorder) -> i32 {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "bind", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return SOCKET_ERROR;
        }
        let Some(existing) = g.sockets.get(&sock).cloned() else {
            self.set_last_error(WSAENOTSOCK);
            return SOCKET_ERROR;
        };
        if existing.bound_addr.is_some() {
            self.set_last_error(WSAEINVAL);
            return SOCKET_ERROR;
        }
        let addr =
            if existing.family == AF_INET6 && !existing.ipv6_v6only && addr.family() == AF_INET {
                addr.to_v6_mapped()
            } else {
                addr
            };
        if existing.family != addr.family() {
            self.set_last_error(WSAEAFNOSUPPORT);
            return SOCKET_ERROR;
        }

        // Offline jail: block any non-loopback non-unspecified address cleanly.
        if !addr.is_loopback() && !addr.is_unspecified() {
            g.external_blocked_calls += 1;
            self.set_last_error(WSAEHOSTUNREACH);
            self.emit_blocked_event(recorder, "bind", &format!("{addr:?}"));
            return SOCKET_ERROR;
        }

        let mut port = addr.port();
        if port == 0 {
            let mut found = None;
            for _ in 0..16_384 {
                let cand = g.next_ephemeral_port;
                g.next_ephemeral_port = if cand == u16::MAX { 49152 } else { cand + 1 };
                if !g
                    .bound_ports
                    .contains(&(existing.family, existing.sock_type, cand))
                {
                    found = Some(cand);
                    break;
                }
            }
            match found {
                Some(p) => port = p,
                None => {
                    self.set_last_error(WSAEADDRINUSE);
                    return SOCKET_ERROR;
                }
            }
        } else if g
            .bound_ports
            .contains(&(existing.family, existing.sock_type, port))
        {
            self.set_last_error(WSAEADDRINUSE);
            return SOCKET_ERROR;
        }

        let clamped_addr = match addr {
            SandboxSockAddr::V4 { ip, .. } => {
                let safe_ip = if addr.is_unspecified() {
                    [127, 0, 0, 1]
                } else {
                    ip
                };
                SandboxSockAddr::V4 { ip: safe_ip, port }
            }
            SandboxSockAddr::V6 { ip, .. } => {
                let safe_ip = if addr.is_unspecified() {
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
                } else {
                    ip
                };
                SandboxSockAddr::V6 { ip: safe_ip, port }
            }
        };

        g.bound_ports
            .insert((existing.family, existing.sock_type, port));
        if let Some(st) = g.sockets.get_mut(&sock) {
            st.bound_addr = Some(clamped_addr);
            st.owns_port_binding = true;
        }
        g.loopback_binds += 1;
        self.set_last_error(WSA_SUCCESS);
        WSA_SUCCESS
    }

    /// `bind` shim for sandboxed local `AF_UNIX` stream sockets (no host filesystem socket created).
    pub fn bind_unix_path(&self, sock: u64, path: &str, recorder: &FlightRecorder) -> i32 {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "bind", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return SOCKET_ERROR;
        }
        let Some(existing) = g.sockets.get(&sock).cloned() else {
            self.set_last_error(WSAENOTSOCK);
            return SOCKET_ERROR;
        };
        if existing.bound_addr.is_some() || existing.unix_path.is_some() {
            self.set_last_error(WSAEINVAL);
            return SOCKET_ERROR;
        }
        if existing.family != AF_UNIX {
            self.set_last_error(WSAEAFNOSUPPORT);
            return SOCKET_ERROR;
        }
        if path.len() > MAX_UNIX_PATH_BYTES || path.as_bytes().contains(&0) {
            self.set_last_error(WSAEINVAL);
            return SOCKET_ERROR;
        }
        let key = if path.is_empty() {
            format!("@anon-{sock}")
        } else {
            path.to_owned()
        };
        if g.bound_unix_paths.contains(&key) {
            self.set_last_error(WSAEADDRINUSE);
            return SOCKET_ERROR;
        }
        g.bound_unix_paths.insert(key.clone());
        if let Some(st) = g.sockets.get_mut(&sock) {
            st.unix_path = Some(key);
            st.owns_port_binding = true;
        }
        g.loopback_binds += 1;
        self.set_last_error(WSA_SUCCESS);
        WSA_SUCCESS
    }

    /// Returns the bound `AF_UNIX` path for a sandbox socket, if any.
    #[must_use]
    pub fn bound_unix_path(&self, sock: u64) -> Option<String> {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.sockets.get(&sock).and_then(|s| s.unix_path.clone())
    }

    /// Returns the address family of a live sandbox socket, if valid.
    #[must_use]
    pub fn socket_family(&self, sock: u64) -> Option<i32> {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.sockets.get(&sock).map(|s| s.family)
    }

    /// Returns the connected loopback peer socket handle, if paired.
    #[must_use]
    pub fn peer_socket(&self, sock: u64) -> Option<u64> {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.sockets.get(&sock).and_then(|s| s.peer_socket)
    }

    /// Returns the listener socket handle awaiting accept for this client, if any.
    #[must_use]
    pub fn pending_listener(&self, client_sock: u64) -> Option<u64> {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.sockets.get(&client_sock).and_then(|s| s.pending_listener)
    }

    /// Returns `true` if `sock` has queued incoming bytes, a pending datagram, or EOF.
    #[must_use]
    pub fn has_readable_or_eof(&self, sock: u64) -> bool {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(st) = g.sockets.get(&sock) else {
            return false;
        };
        if st.sock_type == SOCK_DGRAM {
            return !st.udp_inbox.is_empty();
        }
        if let Some(ref rx) = st.rx_stream {
            let has_bytes = !rx
                .buf
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty();
            return has_bytes || rx.closed.load(Ordering::Acquire);
        }
        false
    }

    /// Non-blocking accept that binds the next queued loopback client directly into
    /// a preallocated `accept_sock` (used by `AcceptEx`).
    /// Returns `(local_addr, remote_addr)` on success, or `Err(wsa_error)`.
    pub fn try_pop_accept_into(
        &self,
        listen_sock: u64,
        accept_sock: u64,
        recorder: &FlightRecorder,
    ) -> Result<(SandboxSockAddr, SandboxSockAddr), i32> {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "AcceptEx", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return Err(WSANOTINITIALISED);
        }
        if listen_sock == accept_sock {
            self.set_last_error(WSAEINVAL);
            return Err(WSAEINVAL);
        }
        let Some(acc_existing) = g.sockets.get(&accept_sock) else {
            self.set_last_error(WSAENOTSOCK);
            return Err(WSAENOTSOCK);
        };
        if acc_existing.listening
            || acc_existing.connected_peer.is_some()
            || acc_existing.sock_type != SOCK_STREAM
        {
            self.set_last_error(WSAEINVAL);
            return Err(WSAEINVAL);
        }
        let acc_family = acc_existing.family;
        let (local_addr, pending) = {
            let Some(listener) = g.sockets.get_mut(&listen_sock) else {
                self.set_last_error(WSAENOTSOCK);
                return Err(WSAENOTSOCK);
            };
            if !listener.listening || listener.family != acc_family {
                self.set_last_error(WSAEINVAL);
                return Err(WSAEINVAL);
            }
            (listener.bound_addr, listener.accept_queue.pop_front())
        };
        let Some(p) = pending else {
            self.set_last_error(WSAEWOULDBLOCK);
            return Err(WSAEWOULDBLOCK);
        };
        let resolved_local = local_addr.unwrap_or(SandboxSockAddr::V4 {
            ip: [127, 0, 0, 1],
            port: 0,
        });
        if let Some(acc) = g.sockets.get_mut(&accept_sock) {
            acc.bound_addr = Some(resolved_local);
            acc.unix_path = p.peer_unix_path;
            acc.connected_peer = Some(p.peer_addr);
            acc.peer_socket = Some(p.client_sock);
            acc.pending_listener = None;
            acc.rx_stream = Some(p.server_rx);
            acc.tx_stream = Some(p.server_tx);
            acc.connect_failed = false;
        }
        if let Some(cli) = g.sockets.get_mut(&p.client_sock) {
            cli.peer_socket = Some(accept_sock);
            cli.pending_listener = None;
        }
        self.cv.notify_all();
        self.set_last_error(WSA_SUCCESS);
        Ok((resolved_local, p.peer_addr))
    }

    /// `connect` shim for sandboxed local `AF_UNIX` stream sockets (strictly in-memory).
    pub fn connect_unix_path(&self, sock: u64, path: &str, recorder: &FlightRecorder) -> i32 {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "connect", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return SOCKET_ERROR;
        }
        let Some(existing) = g.sockets.get(&sock).cloned() else {
            self.set_last_error(WSAENOTSOCK);
            return SOCKET_ERROR;
        };
        if existing.family != AF_UNIX {
            self.set_last_error(WSAEAFNOSUPPORT);
            return SOCKET_ERROR;
        }
        if existing.listening || path.len() > MAX_UNIX_PATH_BYTES || path.as_bytes().contains(&0) {
            self.set_last_error(WSAEINVAL);
            return SOCKET_ERROR;
        }
        let listener_id = g
            .sockets
            .iter()
            .find(|(_, st)| {
                st.listening && st.family == AF_UNIX && st.unix_path.as_deref() == Some(path)
            })
            .map(|(&id, _)| id);
        if let Some(lid) = listener_id {
            if g.sockets
                .get(&lid)
                .is_some_and(|l| l.accept_queue.len() >= MAX_ACCEPT_BACKLOG)
            {
                self.set_last_error(WSAECONNREFUSED);
                return SOCKET_ERROR;
            }
            let c2s = Arc::new(LoopbackTcpPipe::default());
            let s2c = Arc::new(LoopbackTcpPipe::default());
            let cli_addr = SandboxSockAddr::V4 {
                ip: [127, 0, 0, 1],
                port: 0,
            };
            if let Some(listener) = g.sockets.get_mut(&lid) {
                listener.accept_queue.push_back(PendingTcpAccept {
                    client_sock: sock,
                    peer_addr: cli_addr,
                    peer_unix_path: existing.unix_path.clone(),
                    server_rx: Arc::clone(&c2s),
                    server_tx: Arc::clone(&s2c),
                });
            }
            if let Some(cli) = g.sockets.get_mut(&sock) {
                if let Some(old_tx) = cli.tx_stream.take() {
                    old_tx.closed.store(true, Ordering::Release);
                }
                if let Some(old_rx) = cli.rx_stream.take() {
                    old_rx.closed.store(true, Ordering::Release);
                }
                cli.connected_peer = Some(cli_addr);
                cli.peer_socket = None;
                cli.pending_listener = Some(lid);
                cli.rx_stream = Some(s2c);
                cli.tx_stream = Some(c2s);
                cli.connect_failed = false;
            }
            g.loopback_connects += 1;
            self.cv.notify_all();
            self.set_last_error(WSA_SUCCESS);
            return WSA_SUCCESS;
        }
        if existing.non_blocking {
            if let Some(cli) = g.sockets.get_mut(&sock) {
                cli.connect_failed = true;
            }
            self.cv.notify_all();
            self.set_last_error(WSAEWOULDBLOCK);
            return SOCKET_ERROR;
        }
        self.set_last_error(WSAECONNREFUSED);
        SOCKET_ERROR
    }

    /// `connect(s, name, namelen)` shim: permits loopback (`127.0.0.0/8`, `::1`) simulation only
    /// and returns `WSAEHOSTUNREACH` (`10065`) for any external address.
    pub fn connect(&self, sock: u64, addr: SandboxSockAddr, recorder: &FlightRecorder) -> i32 {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "connect", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return SOCKET_ERROR;
        }
        let Some(existing) = g.sockets.get(&sock).cloned() else {
            self.set_last_error(WSAENOTSOCK);
            return SOCKET_ERROR;
        };
        if existing.listening {
            self.set_last_error(WSAEINVAL);
            return SOCKET_ERROR;
        }
        let addr =
            if existing.family == AF_INET6 && !existing.ipv6_v6only && addr.family() == AF_INET {
                addr.to_v6_mapped()
            } else {
                addr
            };
        if existing.family != addr.family() {
            self.set_last_error(WSAEAFNOSUPPORT);
            return SOCKET_ERROR;
        }

        if !addr.is_loopback() {
            g.external_blocked_calls += 1;
            self.set_last_error(WSAEHOSTUNREACH);
            self.emit_blocked_event(recorder, "connect", &format!("{addr:?}"));
            return SOCKET_ERROR;
        }

        if existing.sock_type == SOCK_STREAM {
            let target_port = addr.port();
            let target_is_v4_mapped = addr.to_ipv4_mapped().is_some();
            let listener_id = g
                .sockets
                .iter()
                .find(|(_, st)| {
                    if !st.listening || !st.bound_addr.is_some_and(|b| b.port() == target_port) {
                        return false;
                    }
                    st.family == existing.family
                        || (existing.family == AF_INET6
                            && target_is_v4_mapped
                            && st.family == AF_INET)
                        || (existing.family == AF_INET && st.family == AF_INET6 && !st.ipv6_v6only)
                })
                .map(|(&id, _)| id);
            if let Some(lid) = listener_id {
                if g.sockets
                    .get(&lid)
                    .is_some_and(|l| l.accept_queue.len() >= MAX_ACCEPT_BACKLOG)
                {
                    self.set_last_error(WSAECONNREFUSED);
                    return SOCKET_ERROR;
                }
                let c2s = Arc::new(LoopbackTcpPipe::default());
                let s2c = Arc::new(LoopbackTcpPipe::default());
                let cli_addr = existing
                    .bound_addr
                    .unwrap_or_else(|| match existing.family {
                        AF_INET6 => SandboxSockAddr::V6 {
                            ip: Ipv6Addr::LOCALHOST.octets(),
                            port: 49152,
                        },
                        _ => SandboxSockAddr::V4 {
                            ip: [127, 0, 0, 1],
                            port: 49152,
                        },
                    });
                if let Some(listener) = g.sockets.get_mut(&lid) {
                    listener.accept_queue.push_back(PendingTcpAccept {
                        client_sock: sock,
                        peer_addr: cli_addr,
                        peer_unix_path: None,
                        server_rx: Arc::clone(&c2s),
                        server_tx: Arc::clone(&s2c),
                    });
                }
                if let Some(cli) = g.sockets.get_mut(&sock) {
                    if let Some(old_tx) = cli.tx_stream.take() {
                        old_tx.closed.store(true, Ordering::Release);
                    }
                    if let Some(old_rx) = cli.rx_stream.take() {
                        old_rx.closed.store(true, Ordering::Release);
                    }
                    cli.connected_peer = Some(addr);
                    cli.peer_socket = None;
                    cli.pending_listener = Some(lid);
                    cli.rx_stream = Some(s2c);
                    cli.tx_stream = Some(c2s);
                    cli.connect_failed = false;
                }
                g.loopback_connects += 1;
                self.cv.notify_all();
                self.set_last_error(WSA_SUCCESS);
                return WSA_SUCCESS;
            }
            if existing.non_blocking {
                if let Some(cli) = g.sockets.get_mut(&sock) {
                    cli.connect_failed = true;
                }
                self.cv.notify_all();
                self.set_last_error(WSAEWOULDBLOCK);
                return SOCKET_ERROR;
            }
        }

        if let Some(st) = g.sockets.get_mut(&sock) {
            st.connected_peer = Some(addr);
            st.connect_failed = false;
        }
        g.loopback_connects += 1;
        self.set_last_error(WSA_SUCCESS);
        WSA_SUCCESS
    }

    /// `listen(s, backlog)` shim marking a bound TCP socket ready to accept loopback clients.
    pub fn listen(&self, sock: u64, _backlog: i32, recorder: &FlightRecorder) -> i32 {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "listen", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return SOCKET_ERROR;
        }
        let Some(st) = g.sockets.get_mut(&sock) else {
            self.set_last_error(WSAENOTSOCK);
            return SOCKET_ERROR;
        };
        if st.sock_type != SOCK_STREAM || (st.bound_addr.is_none() && st.unix_path.is_none()) {
            self.set_last_error(WSAEINVAL);
            return SOCKET_ERROR;
        }
        st.listening = true;
        self.set_last_error(WSA_SUCCESS);
        WSA_SUCCESS
    }

    /// `accept(s, addr, addrlen)` shim popping/awaiting an incoming loopback TCP connection.
    pub fn accept(
        &self,
        sock: u64,
        recorder: &FlightRecorder,
    ) -> Result<(u64, SandboxSockAddr), i32> {
        let deadline = Instant::now() + Duration::from_millis(2000);
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "accept", HleCallDisposition::Handled);
        loop {
            if self.exiting.load(Ordering::Acquire) {
                self.set_last_error(WSAEINTR);
                return Err(WSAEINTR);
            }
            if g.wsa_refcount == 0 {
                self.set_last_error(WSANOTINITIALISED);
                return Err(WSANOTINITIALISED);
            }
            let (family, non_blocking, bound_addr, listening, has_pending) = {
                let Some(st) = g.sockets.get(&sock) else {
                    self.set_last_error(WSAENOTSOCK);
                    return Err(WSAENOTSOCK);
                };
                (
                    st.family,
                    st.non_blocking,
                    st.bound_addr,
                    st.listening,
                    !st.accept_queue.is_empty(),
                )
            };
            if !listening {
                self.set_last_error(WSAEINVAL);
                return Err(WSAEINVAL);
            }
            if has_pending && g.sockets.len() >= MAX_SANDBOX_SOCKETS {
                self.set_last_error(WSAEMFILE);
                return Err(WSAEMFILE);
            }
            let pending = g
                .sockets
                .get_mut(&sock)
                .and_then(|st| st.accept_queue.pop_front());
            if let Some(p) = pending {
                let accepted = self.next_socket.fetch_add(1, Ordering::Relaxed);
                g.sockets.insert(
                    accepted,
                    SandboxSocketState {
                        family,
                        sock_type: SOCK_STREAM,
                        _protocol: if family == AF_UNIX { 0 } else { IPPROTO_TCP },
                        bound_addr,
                        unix_path: p.peer_unix_path,
                        owns_port_binding: false,
                        connected_peer: Some(p.peer_addr),
                        peer_socket: Some(p.client_sock),
                        pending_listener: None,
                        non_blocking: false,
                        listening: false,
                        connect_failed: false,
                        ipv6_v6only: true,
                        accept_queue: VecDeque::new(),
                        rx_stream: Some(p.server_rx),
                        tx_stream: Some(p.server_tx),
                        udp_inbox: VecDeque::new(),
                        sock_opts: BTreeMap::new(),
                    },
                );
                if let Some(cli) = g.sockets.get_mut(&p.client_sock) {
                    cli.peer_socket = Some(accepted);
                    cli.pending_listener = None;
                }
                g.sockets_created += 1;
                self.cv.notify_all();
                self.set_last_error(WSA_SUCCESS);
                return Ok((accepted, p.peer_addr));
            }
            if non_blocking {
                self.set_last_error(WSAEWOULDBLOCK);
                return Err(WSAEWOULDBLOCK);
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                self.set_last_error(WSAEWOULDBLOCK);
                return Err(WSAEWOULDBLOCK);
            }
            let (next, tr) = self
                .cv
                .wait_timeout(g, rem)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g = next;
            if tr.timed_out()
                && g.sockets
                    .get(&sock)
                    .map_or(true, |s| s.accept_queue.is_empty())
            {
                self.set_last_error(WSAEWOULDBLOCK);
                return Err(WSAEWOULDBLOCK);
            }
        }
    }

    /// `ioctlsocket(s, cmd, argp)` shim handling `FIONBIO` and `FIONREAD`.
    pub fn ioctlsocket(
        &self,
        sock: u64,
        cmd: i32,
        arg_val: u32,
        recorder: &FlightRecorder,
    ) -> Result<u32, i32> {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "ioctlsocket", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return Err(WSANOTINITIALISED);
        }
        let Some(st) = g.sockets.get_mut(&sock) else {
            self.set_last_error(WSAENOTSOCK);
            return Err(WSAENOTSOCK);
        };
        if cmd == FIONBIO {
            st.non_blocking = arg_val != 0;
            self.set_last_error(WSA_SUCCESS);
            return Ok(arg_val);
        }
        if cmd == FIONREAD {
            let readable = if let Some(ref rx) = st.rx_stream {
                u32::try_from(
                    rx.buf
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .len(),
                )
                .unwrap_or(u32::MAX)
            } else {
                st.udp_inbox
                    .front()
                    .map_or(0, |(_, p)| u32::try_from(p.len()).unwrap_or(u32::MAX))
            };
            self.set_last_error(WSA_SUCCESS);
            return Ok(readable);
        }
        self.set_last_error(WSA_SUCCESS);
        Ok(0)
    }

    /// `send(s, buf, len, flags)` shim writing bytes into the paired loopback TCP stream.
    pub fn send(&self, sock: u64, data: &[u8], recorder: &FlightRecorder) -> i32 {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "send", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return SOCKET_ERROR;
        }
        let Some(st) = g.sockets.get(&sock) else {
            self.set_last_error(WSAENOTSOCK);
            return SOCKET_ERROR;
        };
        if st.sock_type == SOCK_DGRAM {
            let Some(peer) = st.connected_peer else {
                self.set_last_error(WSAENOTCONN);
                return SOCKET_ERROR;
            };
            drop(g);
            return self.sendto(sock, data, peer, recorder);
        }
        let Some(tx) = st.tx_stream.clone() else {
            self.set_last_error(WSAENOTCONN);
            return SOCKET_ERROR;
        };
        if tx.closed.load(Ordering::Acquire) {
            self.set_last_error(WSAENOTCONN);
            return SOCKET_ERROR;
        }
        if data.len() > MAX_TCP_STREAM_BUFFER_BYTES || data.len() > i32::MAX as usize {
            self.set_last_error(WSAENOBUFS);
            return SOCKET_ERROR;
        }
        // Hold `self.inner` across buffer write + notify_all so `recv`/`select` cannot miss wakeups.
        {
            let mut q = tx
                .buf
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if q.len().saturating_add(data.len()) > MAX_TCP_STREAM_BUFFER_BYTES {
                self.set_last_error(WSAENOBUFS);
                return SOCKET_ERROR;
            }
            q.extend(data);
        }
        self.cv.notify_all();
        drop(g);
        self.set_last_error(WSA_SUCCESS);
        data.len() as i32
    }

    /// `recv(s, buf, len, flags)` shim reading bytes from the paired loopback TCP stream
    /// or a bound/connected loopback UDP socket (`SOCK_DGRAM`).
    pub fn recv(
        &self,
        sock: u64,
        max_len: usize,
        recorder: &FlightRecorder,
    ) -> Result<Vec<u8>, i32> {
        let deadline = Instant::now() + Duration::from_millis(2000);
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "recv", HleCallDisposition::Handled);
        loop {
            if self.exiting.load(Ordering::Acquire) {
                self.set_last_error(WSAEINTR);
                return Err(WSAEINTR);
            }
            if g.wsa_refcount == 0 {
                self.set_last_error(WSANOTINITIALISED);
                return Err(WSANOTINITIALISED);
            }
            let (sock_type, non_blocking, rx_opt, udp_pkt) = {
                let Some(st) = g.sockets.get_mut(&sock) else {
                    self.set_last_error(WSAENOTSOCK);
                    return Err(WSAENOTSOCK);
                };
                if st.sock_type == SOCK_DGRAM {
                    (
                        st.sock_type,
                        st.non_blocking,
                        None,
                        st.udp_inbox.pop_front().map(|(_, pkt)| pkt),
                    )
                } else {
                    (st.sock_type, st.non_blocking, st.rx_stream.clone(), None)
                }
            };
            if sock_type == SOCK_DGRAM {
                if let Some(mut pkt) = udp_pkt {
                    pkt.truncate(max_len);
                    self.set_last_error(WSA_SUCCESS);
                    return Ok(pkt);
                }
            } else {
                let Some(rx) = rx_opt else {
                    self.set_last_error(WSAENOTCONN);
                    return Err(WSAENOTCONN);
                };
                {
                    let mut q = rx
                        .buf
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !q.is_empty() {
                        let take = max_len.min(q.len());
                        let out: Vec<u8> = q.drain(..take).collect();
                        self.set_last_error(WSA_SUCCESS);
                        return Ok(out);
                    }
                    if rx.closed.load(Ordering::Acquire) {
                        self.set_last_error(WSA_SUCCESS);
                        return Ok(Vec::new());
                    }
                }
            }
            if non_blocking {
                self.set_last_error(WSAEWOULDBLOCK);
                return Err(WSAEWOULDBLOCK);
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                self.set_last_error(WSAEWOULDBLOCK);
                return Err(WSAEWOULDBLOCK);
            }
            let (next, _) = self
                .cv
                .wait_timeout(g, rem.min(Duration::from_millis(50)))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g = next;
        }
    }

    /// `sendto(s, buf, len, flags, to, tolen)` shim delivering loopback UDP datagrams offline.
    pub fn sendto(
        &self,
        sock: u64,
        data: &[u8],
        to: SandboxSockAddr,
        recorder: &FlightRecorder,
    ) -> i32 {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "sendto", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return SOCKET_ERROR;
        }
        let Some(sender) = g.sockets.get(&sock).cloned() else {
            self.set_last_error(WSAENOTSOCK);
            return SOCKET_ERROR;
        };
        if sender.sock_type != SOCK_DGRAM {
            self.set_last_error(WSAEINVAL);
            return SOCKET_ERROR;
        }
        let to = if sender.family == AF_INET6 && !sender.ipv6_v6only && to.family() == AF_INET {
            to.to_v6_mapped()
        } else {
            to
        };
        if sender.family != to.family() {
            self.set_last_error(WSAEAFNOSUPPORT);
            return SOCKET_ERROR;
        }
        if !to.is_loopback() && !to.is_unspecified() {
            g.external_blocked_calls += 1;
            self.set_last_error(WSAEHOSTUNREACH);
            self.emit_blocked_event(recorder, "sendto", &format!("{to:?}"));
            return SOCKET_ERROR;
        }
        if data.len() > MAX_UDP_DATAGRAM_BYTES {
            self.set_last_error(WSAEMSGSIZE);
            return SOCKET_ERROR;
        }
        let sender_addr = sender.bound_addr.unwrap_or_else(|| match sender.family {
            AF_INET6 => SandboxSockAddr::V6 {
                ip: Ipv6Addr::LOCALHOST.octets(),
                port: 0,
            },
            _ => SandboxSockAddr::V4 {
                ip: [127, 0, 0, 1],
                port: 0,
            },
        });
        let target_port = to.port();
        if let Some((_, dst)) = g.sockets.iter_mut().find(|(_, st)| {
            st.sock_type == SOCK_DGRAM
                && st.family == to.family()
                && st.bound_addr.is_some_and(|b| b.port() == target_port)
        }) {
            if dst.udp_inbox.len() >= MAX_UDP_INBOX_PACKETS {
                self.set_last_error(WSAENOBUFS);
                return SOCKET_ERROR;
            }
            let queued_bytes: usize = dst
                .udp_inbox
                .iter()
                .fold(0usize, |acc, (_, p)| acc.saturating_add(p.len()));
            if queued_bytes.saturating_add(data.len()) > MAX_UDP_INBOX_BYTES {
                self.set_last_error(WSAENOBUFS);
                return SOCKET_ERROR;
            }
            dst.udp_inbox.push_back((sender_addr, data.to_vec()));
            self.cv.notify_all();
        }
        self.set_last_error(WSA_SUCCESS);
        data.len() as i32
    }

    /// `recvfrom(s, buf, len, flags, from, fromlen)` shim popping loopback UDP datagrams.
    pub fn recvfrom(
        &self,
        sock: u64,
        max_len: usize,
        recorder: &FlightRecorder,
    ) -> Result<(SandboxSockAddr, Vec<u8>), i32> {
        let deadline = Instant::now() + Duration::from_millis(2000);
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "recvfrom", HleCallDisposition::Handled);
        loop {
            if self.exiting.load(Ordering::Acquire) {
                self.set_last_error(WSAEINTR);
                return Err(WSAEINTR);
            }
            if g.wsa_refcount == 0 {
                self.set_last_error(WSANOTINITIALISED);
                return Err(WSANOTINITIALISED);
            }
            let (non_blocking, pkt_opt) = {
                let Some(st) = g.sockets.get_mut(&sock) else {
                    self.set_last_error(WSAENOTSOCK);
                    return Err(WSAENOTSOCK);
                };
                (st.non_blocking, st.udp_inbox.pop_front())
            };
            if let Some((from_addr, mut pkt)) = pkt_opt {
                if pkt.len() > max_len {
                    pkt.truncate(max_len);
                }
                self.set_last_error(WSA_SUCCESS);
                return Ok((from_addr, pkt));
            }
            if non_blocking {
                self.set_last_error(WSAEWOULDBLOCK);
                return Err(WSAEWOULDBLOCK);
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                self.set_last_error(WSAEWOULDBLOCK);
                return Err(WSAEWOULDBLOCK);
            }
            let (next, _) = self
                .cv
                .wait_timeout(g, rem.min(Duration::from_millis(50)))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g = next;
        }
    }

    /// `select(...)` shim filtering `(read, write, except)` socket sets with bounded wait.
    pub fn select(
        &self,
        read: &[u64],
        write: &[u64],
        except: &[u64],
        timeout: Option<Duration>,
        recorder: &FlightRecorder,
    ) -> Result<SelectReadySets, i32> {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "select", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return Err(WSANOTINITIALISED);
        }
        if read.len() > MAX_POLL_FDS || write.len() > MAX_POLL_FDS || except.len() > MAX_POLL_FDS {
            self.set_last_error(WSAEINVAL);
            return Err(WSAEINVAL);
        }
        let deadline = timeout.and_then(|d| Instant::now().checked_add(d));
        loop {
            if self.exiting.load(Ordering::Acquire) {
                self.set_last_error(WSAEINTR);
                return Err(WSAEINTR);
            }
            let mut r_out = Vec::new();
            let mut w_out = Vec::new();
            let mut e_out = Vec::new();
            for &s in read {
                if g.sockets.get(&s).is_some_and(Self::is_socket_readable) {
                    r_out.push(s);
                }
            }
            for &s in write {
                if g.sockets.get(&s).is_some_and(Self::is_socket_writable) {
                    w_out.push(s);
                }
            }
            for &s in except {
                if g.sockets.get(&s).is_some_and(|st| st.connect_failed) {
                    e_out.push(s);
                }
            }
            let total = r_out
                .len()
                .saturating_add(w_out.len())
                .saturating_add(e_out.len());
            if total > 0 || timeout == Some(Duration::ZERO) {
                self.set_last_error(WSA_SUCCESS);
                return Ok(SelectReadySets {
                    read: r_out,
                    write: w_out,
                    except: e_out,
                });
            }
            let rem = match deadline {
                Some(dl) => {
                    let r = dl.saturating_duration_since(Instant::now());
                    if r.is_zero() {
                        self.set_last_error(WSA_SUCCESS);
                        return Ok(SelectReadySets {
                            read: r_out,
                            write: w_out,
                            except: e_out,
                        });
                    }
                    r.min(Duration::from_millis(50))
                }
                None => Duration::from_millis(50),
            };
            let (next, _) = self
                .cv
                .wait_timeout(g, rem)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g = next;
        }
    }

    fn is_socket_readable(st: &SandboxSocketState) -> bool {
        (st.listening && !st.accept_queue.is_empty())
            || !st.udp_inbox.is_empty()
            || st.rx_stream.as_ref().is_some_and(|rx| {
                rx.closed.load(Ordering::Acquire)
                    || !rx
                        .buf
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .is_empty()
            })
    }

    fn is_socket_writable(st: &SandboxSocketState) -> bool {
        st.sock_type == SOCK_DGRAM
            || st
                .tx_stream
                .as_ref()
                .is_some_and(|tx| !tx.closed.load(Ordering::Acquire))
    }

    /// `WSAPoll(...)` shim evaluating `(fd, events)` tuples and writing `revents`.
    pub fn poll(
        &self,
        entries: &mut [(u64, i16, i16)],
        timeout_ms: i32,
        recorder: &FlightRecorder,
    ) -> Result<i32, i32> {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "WSAPoll", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return Err(WSANOTINITIALISED);
        }
        if entries.len() > MAX_POLL_FDS {
            self.set_last_error(WSAEINVAL);
            return Err(WSAEINVAL);
        }
        let deadline = if timeout_ms < 0 {
            None
        } else {
            Instant::now().checked_add(Duration::from_millis(timeout_ms as u64))
        };
        loop {
            if self.exiting.load(Ordering::Acquire) {
                self.set_last_error(WSAEINTR);
                return Err(WSAEINTR);
            }
            let mut ready_count = 0i32;
            for (fd, events, revents) in entries.iter_mut() {
                *revents = 0;
                if *fd == INVALID_SOCKET {
                    continue;
                }
                let Some(st) = g.sockets.get(fd) else {
                    *revents = POLLNVAL;
                    ready_count = ready_count.saturating_add(1);
                    continue;
                };
                let mut ev = 0i16;
                if (*events & POLLIN) != 0 && Self::is_socket_readable(st) {
                    ev |= *events & POLLIN;
                }
                if (*events & POLLOUT) != 0 && Self::is_socket_writable(st) {
                    ev |= *events & POLLOUT;
                }
                if st.connect_failed {
                    ev |= POLLERR;
                }
                if st
                    .rx_stream
                    .as_ref()
                    .is_some_and(|rx| rx.closed.load(Ordering::Acquire))
                {
                    ev |= POLLHUP;
                }
                *revents = ev;
                if ev != 0 {
                    ready_count = ready_count.saturating_add(1);
                }
            }
            if ready_count > 0 || timeout_ms == 0 {
                self.set_last_error(WSA_SUCCESS);
                return Ok(ready_count);
            }
            let rem = match deadline {
                Some(dl) => {
                    let r = dl.saturating_duration_since(Instant::now());
                    if r.is_zero() {
                        self.set_last_error(WSA_SUCCESS);
                        return Ok(0);
                    }
                    r.min(Duration::from_millis(50))
                }
                None => Duration::from_millis(50),
            };
            let (next, _) = self
                .cv
                .wait_timeout(g, rem)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g = next;
        }
    }

    /// `getaddrinfo(pNodeName, pServiceName, pHints, ppResult)` shim: strictly offline, zero
    /// host DNS queries. Allows `localhost` / `127.0.0.1` / `::1` / empty node and returns
    /// `WSAEHOSTUNREACH` (`10065`) for any external hostname or IP.
    pub fn getaddrinfo(
        &self,
        node_name: Option<&str>,
        service_name: Option<&str>,
        af_hint: i32,
        sock_type_hint: i32,
        recorder: &FlightRecorder,
    ) -> Result<Vec<SandboxAddrInfo>, i32> {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "getaddrinfo", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return Err(WSANOTINITIALISED);
        }

        let port: u16 = match service_name.map(str::trim).filter(|s| !s.is_empty()) {
            None => 0,
            Some(svc) => {
                if svc.len() > MAX_SERVICE_NAME_BYTES || svc.as_bytes().contains(&0) {
                    self.set_last_error(WSAEINVAL);
                    return Err(WSAEINVAL);
                }
                match svc.parse::<u16>() {
                    Ok(p) => p,
                    Err(_) => match svc.to_ascii_lowercase().as_str() {
                        "http" => 80,
                        "https" => 443,
                        _ => {
                            self.set_last_error(WSAEINVAL);
                            return Err(WSAEINVAL);
                        }
                    },
                }
            }
        };

        let sock_type = if matches!(sock_type_hint, SOCK_STREAM | SOCK_DGRAM) {
            sock_type_hint
        } else {
            SOCK_STREAM
        };
        let protocol = if sock_type == SOCK_DGRAM {
            IPPROTO_UDP
        } else {
            IPPROTO_TCP
        };

        let node = node_name.map(str::trim).unwrap_or("");
        if node.len() > MAX_HOSTNAME_BYTES || node.as_bytes().contains(&0) {
            g.external_blocked_calls += 1;
            self.set_last_error(WSAEHOSTUNREACH);
            self.emit_blocked_event(recorder, "getaddrinfo", node);
            return Err(WSAEHOSTUNREACH);
        }
        let node_lower = node.to_ascii_lowercase();

        // Check if node is strictly local loopback or empty.
        let is_local_name = node.is_empty() || node_lower == "localhost";
        let parsed_v4 = node.parse::<Ipv4Addr>().ok();
        let parsed_v6 = node.parse::<Ipv6Addr>().ok();

        let allowed_v4 = is_local_name || parsed_v4.is_some_and(|ip| ip.octets()[0] == 127);
        let allowed_v6 = is_local_name
            || parsed_v6.is_some_and(|ip| SandboxSockAddr::ipv6(ip.octets(), 0).is_loopback());

        if !allowed_v4 && !allowed_v6 {
            g.external_blocked_calls += 1;
            self.set_last_error(WSAEHOSTUNREACH);
            self.emit_blocked_event(recorder, "getaddrinfo", node);
            return Err(WSAEHOSTUNREACH);
        }

        let mut results = Vec::new();
        if matches!(af_hint, AF_UNSPEC | AF_INET) && (is_local_name || parsed_v4.is_some()) {
            let ip = parsed_v4.map_or([127, 0, 0, 1], |v4| v4.octets());
            results.push(SandboxAddrInfo {
                family: AF_INET,
                sock_type,
                protocol,
                addr: SandboxSockAddr::V4 { ip, port },
                canon_name: "localhost".to_owned(),
            });
        }
        if matches!(af_hint, AF_UNSPEC | AF_INET6) && (is_local_name || parsed_v6.is_some()) {
            let ip = parsed_v6.map_or(Ipv6Addr::LOCALHOST.octets(), |v6| v6.octets());
            results.push(SandboxAddrInfo {
                family: AF_INET6,
                sock_type,
                protocol,
                addr: SandboxSockAddr::V6 { ip, port },
                canon_name: "localhost".to_owned(),
            });
        }

        if results.is_empty() {
            self.set_last_error(WSAEAFNOSUPPORT);
            return Err(WSAEAFNOSUPPORT);
        }

        g.getaddrinfo_loopback_hits += 1;
        self.set_last_error(WSA_SUCCESS);
        Ok(results)
    }

    /// Inspects the bound sandbox address for a socket (if bound).
    #[must_use]
    pub fn bound_addr(&self, sock: u64) -> Option<SandboxSockAddr> {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.sockets.get(&sock).and_then(|s| s.bound_addr)
    }

    /// `getpeername(s, name, namelen)` shim returning the connected loopback peer address.
    pub fn peer_addr(&self, sock: u64, recorder: &FlightRecorder) -> Result<SandboxSockAddr, i32> {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "getpeername", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return Err(WSANOTINITIALISED);
        }
        let Some(st) = g.sockets.get(&sock) else {
            self.set_last_error(WSAENOTSOCK);
            return Err(WSAENOTSOCK);
        };
        let Some(peer) = st.connected_peer else {
            self.set_last_error(WSAENOTCONN);
            return Err(WSAENOTCONN);
        };
        self.set_last_error(WSA_SUCCESS);
        Ok(peer)
    }

    /// `setsockopt(s, level, optname, optval, optlen)` shim storing synthetic per-socket options.
    pub fn set_sock_opt(
        &self,
        sock: u64,
        level: i32,
        optname: i32,
        val: &[u8],
        recorder: &FlightRecorder,
    ) -> i32 {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "setsockopt", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return SOCKET_ERROR;
        }
        let Some(st) = g.sockets.get_mut(&sock) else {
            self.set_last_error(WSAENOTSOCK);
            return SOCKET_ERROR;
        };
        if val.len() > MAX_SOCKOPT_BYTES {
            self.set_last_error(WSAEINVAL);
            return SOCKET_ERROR;
        }
        if !st.sock_opts.contains_key(&(level, optname))
            && st.sock_opts.len() >= MAX_SOCKOPT_ENTRIES
        {
            self.set_last_error(WSAENOBUFS);
            return SOCKET_ERROR;
        }
        if level == IPPROTO_IPV6 && optname == IPV6_V6ONLY && val.len() >= 4 {
            let v = i32::from_le_bytes([val[0], val[1], val[2], val[3]]);
            st.ipv6_v6only = v != 0;
        }
        st.sock_opts.insert((level, optname), val.to_vec());
        self.set_last_error(WSA_SUCCESS);
        WSA_SUCCESS
    }

    /// `getsockopt(s, level, optname, optval, optlen)` shim querying synthetic socket options.
    pub fn get_sock_opt(
        &self,
        sock: u64,
        level: i32,
        optname: i32,
        recorder: &FlightRecorder,
    ) -> Result<Vec<u8>, i32> {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "getsockopt", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return Err(WSANOTINITIALISED);
        }
        let Some(st) = g.sockets.get(&sock) else {
            self.set_last_error(WSAENOTSOCK);
            return Err(WSAENOTSOCK);
        };
        const SOL_SOCKET: i32 = 0xFFFF;
        const SO_ERROR: i32 = 0x1007;
        const SO_TYPE: i32 = 0x1008;
        const SO_PROTOCOL_INFOW: i32 = 0x2005;
        let bytes = if let Some(stored) = st.sock_opts.get(&(level, optname)) {
            stored.clone()
        } else if level == SOL_SOCKET && optname == SO_ERROR {
            let err = if st.connect_failed {
                WSAECONNREFUSED
            } else {
                0
            };
            err.to_le_bytes().to_vec()
        } else if level == SOL_SOCKET && optname == SO_TYPE {
            st.sock_type.to_le_bytes().to_vec()
        } else if level == SOL_SOCKET && optname == SO_PROTOCOL_INFOW {
            // WSAPROTOCOL_INFOW (628 bytes on Win64) with XP1_IFS_HANDLES (0x20000)
            // so libuv uses direct IOCP completion notification modes.
            let mut info = vec![0u8; 628];
            const XP1_IFS_HANDLES: u32 = 0x0002_0000;
            info[0..4].copy_from_slice(&XP1_IFS_HANDLES.to_le_bytes());
            info[72..76].copy_from_slice(&2i32.to_le_bytes()); // iVersion = 2
            info[76..80].copy_from_slice(&st.family.to_le_bytes()); // iAddressFamily
            info[84..88].copy_from_slice(&st.sock_type.to_le_bytes()); // iSocketType
            let proto = if st.sock_type == SOCK_DGRAM {
                IPPROTO_UDP
            } else if st.family == AF_UNIX {
                0
            } else {
                IPPROTO_TCP
            };
            info[88..92].copy_from_slice(&proto.to_le_bytes()); // iProtocol
            info
        } else if level == IPPROTO_IPV6 && optname == IPV6_V6ONLY {
            i32::from(st.ipv6_v6only).to_le_bytes().to_vec()
        } else {
            0i32.to_le_bytes().to_vec()
        };
        self.set_last_error(WSA_SUCCESS);
        Ok(bytes)
    }

    /// `shutdown(s, how)` shim closing receive (`0`), send (`1`), or both (`2`) loopback halves.
    pub fn shutdown(&self, sock: u64, how: i32, recorder: &FlightRecorder) -> i32 {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call(WS2_32_DLL, "shutdown", HleCallDisposition::Handled);
        if g.wsa_refcount == 0 {
            self.set_last_error(WSANOTINITIALISED);
            return SOCKET_ERROR;
        }
        let Some(st) = g.sockets.get(&sock) else {
            self.set_last_error(WSAENOTSOCK);
            return SOCKET_ERROR;
        };
        if !(0..=2).contains(&how) {
            self.set_last_error(WSAEINVAL);
            return SOCKET_ERROR;
        }
        if matches!(how, 0 | 2) {
            if let Some(ref rx) = st.rx_stream {
                rx.closed.store(true, Ordering::Release);
            }
        }
        if matches!(how, 1 | 2) {
            if let Some(ref tx) = st.tx_stream {
                tx.closed.store(true, Ordering::Release);
            }
        }
        self.cv.notify_all();
        self.set_last_error(WSA_SUCCESS);
        WSA_SUCCESS
    }

    /// Returns snapshot telemetry counters for the offline Winsock sandbox.
    #[must_use]
    pub fn stats(&self) -> WinsockSandboxStats {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        WinsockSandboxStats {
            wsa_refcount: g.wsa_refcount,
            open_sockets: g.sockets.len(),
            bound_loopback_ports: g.bound_ports.len(),
            sockets_created: g.sockets_created,
            sockets_closed: g.sockets_closed,
            loopback_binds: g.loopback_binds,
            loopback_connects: g.loopback_connects,
            external_blocked_calls: g.external_blocked_calls,
            getaddrinfo_loopback_hits: g.getaddrinfo_loopback_hits,
        }
    }

    fn emit_blocked_event(&self, recorder: &FlightRecorder, api: &str, target: &str) {
        let safe_target: String = target.chars().take(128).collect();
        let mut fields = BTreeMap::new();
        fields.insert("api".to_owned(), TelemetryValue::Str(api.to_owned()));
        fields.insert(
            "target".to_owned(),
            TelemetryValue::Str(safe_target.clone()),
        );
        fields.insert(
            "wsa_error".to_owned(),
            TelemetryValue::I64(i64::from(WSAEHOSTUNREACH)),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.winsock_sandbox_blocked",
            None,
            format!(
                "Offline Winsock sandbox blocked external `{api}` target `{safe_target}` -> WSAEHOSTUNREACH ({WSAEHOSTUNREACH})"
            ),
            fields,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "winsock-sandbox-unit",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn winsock_requires_wsa_startup_and_manages_synthetic_sockets() {
        let rec = test_recorder();
        let ws = WinsockSandbox::new();

        // Calling socket before WSAStartup returns INVALID_SOCKET + WSANOTINITIALISED
        assert_eq!(
            ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec),
            INVALID_SOCKET
        );
        assert_eq!(ws.get_last_error(), WSANOTINITIALISED);

        // Unsupported version rejected
        assert_eq!(ws.wsa_startup(0x0300, &rec), Err(WSAVERNOTSUPPORTED));
        assert_eq!(ws.get_last_error(), WSAVERNOTSUPPORTED);

        // Valid startup -> socket -> closesocket -> cleanup
        let data = ws
            .wsa_startup(WINSOCK_VERSION_2_2, &rec)
            .expect("WSAStartup 2.2");
        assert_eq!(data.version, WINSOCK_VERSION_2_2);

        let s = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_ne!(s, INVALID_SOCKET);
        assert_eq!(ws.closesocket(s, &rec), WSA_SUCCESS);
        assert_eq!(ws.closesocket(s, &rec), SOCKET_ERROR);
        assert_eq!(ws.get_last_error(), WSAENOTSOCK);

        assert_eq!(ws.wsa_cleanup(&rec), WSA_SUCCESS);
        assert_eq!(ws.wsa_cleanup(&rec), SOCKET_ERROR);
        assert_eq!(ws.get_last_error(), WSANOTINITIALISED);
    }

    #[test]
    fn winsock_sandbox_allows_loopback_only_and_blocks_external_addresses_with_wsaehostunreach() {
        let rec = test_recorder();
        let ws = WinsockSandbox::new();
        ws.wsa_startup(WINSOCK_VERSION_2_2, &rec).unwrap();

        let srv = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        let cli = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_ne!(srv, INVALID_SOCKET);
        assert_ne!(cli, INVALID_SOCKET);

        // Bind to 127.0.0.1:0 succeeds with synthetic ephemeral port
        assert_eq!(
            ws.bind(srv, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
            WSA_SUCCESS
        );
        let bound = ws.bound_addr(srv).expect("bound addr");
        assert!(bound.is_loopback());
        assert!(bound.port() >= 49152);

        // Duplicate bind on same port returns WSAEADDRINUSE
        assert_eq!(
            ws.bind(
                cli,
                SandboxSockAddr::ipv4([127, 0, 0, 1], bound.port()),
                &rec
            ),
            SOCKET_ERROR
        );
        assert_eq!(ws.get_last_error(), WSAEADDRINUSE);

        // Connect to loopback 127.0.0.1 succeeds offline
        assert_eq!(
            ws.connect(
                cli,
                SandboxSockAddr::ipv4([127, 0, 0, 1], bound.port()),
                &rec
            ),
            WSA_SUCCESS
        );

        // External IPv4 / IPv6 bind and connect MUST fail with WSAEHOSTUNREACH (zero host network!)
        for ext in [
            SandboxSockAddr::ipv4([8, 8, 8, 8], 53),
            SandboxSockAddr::ipv4([1, 1, 1, 1], 443),
            SandboxSockAddr::ipv4([192, 168, 1, 50], 8080),
        ] {
            assert_eq!(ws.bind(cli, ext, &rec), SOCKET_ERROR);
            assert_eq!(ws.get_last_error(), WSAEHOSTUNREACH);
            assert_eq!(ws.connect(cli, ext, &rec), SOCKET_ERROR);
            assert_eq!(ws.get_last_error(), WSAEHOSTUNREACH);
        }

        let ext_v6 = SandboxSockAddr::ipv6(
            [
                0x20, 0x01, 0x48, 0x60, 0x48, 0x60, 0, 0, 0, 0, 0, 0, 0, 0, 0x88, 0x88,
            ],
            443,
        );
        let s6 = ws.socket(AF_INET6, SOCK_DGRAM, IPPROTO_UDP, &rec);
        assert_eq!(ws.connect(s6, ext_v6, &rec), SOCKET_ERROR);
        assert_eq!(ws.get_last_error(), WSAEHOSTUNREACH);
        assert_eq!(
            ws.connect(
                s6,
                SandboxSockAddr::ipv6(Ipv6Addr::LOCALHOST.octets(), 9000),
                &rec
            ),
            WSA_SUCCESS
        );

        // getaddrinfo: localhost & 127.0.0.1 succeed locally; external domains/IPs return WSAEHOSTUNREACH
        let local_res = ws
            .getaddrinfo(Some("localhost"), Some("7777"), AF_INET, SOCK_STREAM, &rec)
            .expect("localhost resolves offline");
        assert_eq!(local_res.len(), 1);
        assert_eq!(
            local_res[0].addr,
            SandboxSockAddr::ipv4([127, 0, 0, 1], 7777)
        );

        for external_host in [
            "dns.google",
            "example.com",
            "8.8.8.8",
            "2001:4860:4860::8888",
        ] {
            assert_eq!(
                ws.getaddrinfo(
                    Some(external_host),
                    Some("443"),
                    AF_UNSPEC,
                    SOCK_STREAM,
                    &rec
                ),
                Err(WSAEHOSTUNREACH)
            );
            assert_eq!(ws.get_last_error(), WSAEHOSTUNREACH);
        }

        let st = ws.stats();
        assert_eq!(st.loopback_binds, 1);
        assert_eq!(st.loopback_connects, 2);
        assert_eq!(st.external_blocked_calls, 11);
        assert_eq!(st.getaddrinfo_loopback_hits, 1);
        assert_eq!(ws.wsa_cleanup(&rec), WSA_SUCCESS);
    }

    #[test]
    fn sockaddr_bytes_parser_handles_v4_and_v6() {
        let mut raw_v4 = [0u8; 16];
        raw_v4[0..2].copy_from_slice(&(AF_INET as u16).to_le_bytes());
        raw_v4[2..4].copy_from_slice(&8080u16.to_be_bytes());
        raw_v4[4..8].copy_from_slice(&[127, 0, 0, 1]);
        assert_eq!(
            SandboxSockAddr::from_sockaddr_bytes(&raw_v4),
            Ok(SandboxSockAddr::ipv4([127, 0, 0, 1], 8080))
        );
    }

    #[test]
    fn loopback_tcp_udp_nonblocking_and_select_work_offline() {
        let rec = test_recorder();
        let ws = WinsockSandbox::new();
        ws.wsa_startup(WINSOCK_VERSION_2_2, &rec).unwrap();

        // TCP loopback listen -> connect -> accept -> send -> recv
        let listener = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(
            ws.bind(listener, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
            WSA_SUCCESS
        );
        let laddr = ws.bound_addr(listener).unwrap();
        assert_eq!(ws.listen(listener, 1, &rec), WSA_SUCCESS);
        let client = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(ws.connect(client, laddr, &rec), WSA_SUCCESS);
        let (accepted, _) = ws.accept(listener, &rec).unwrap();
        assert_eq!(ws.send(client, b"hello-ws2", &rec), 9);
        assert_eq!(ws.recv(accepted, 16, &rec).unwrap(), b"hello-ws2");

        // UDP loopback sendto -> recvfrom + non-blocking WSAEWOULDBLOCK
        let rx = ws.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP, &rec);
        let tx = ws.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP, &rec);
        assert_eq!(
            ws.bind(rx, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
            WSA_SUCCESS
        );
        let raddr = ws.bound_addr(rx).unwrap();
        assert_eq!(ws.sendto(tx, b"dgram", raddr, &rec), 5);
        assert_eq!(ws.recvfrom(rx, 16, &rec).unwrap().1, b"dgram");
        assert_eq!(ws.ioctlsocket(rx, FIONBIO, 1, &rec), Ok(1));
        assert_eq!(ws.recvfrom(rx, 16, &rec), Err(WSAEWOULDBLOCK));
        assert_eq!(ws.get_last_error(), WSAEWOULDBLOCK);

        // Non-blocking TCP connect to closed port -> select exceptfds ready
        let closed_tcp = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(ws.ioctlsocket(closed_tcp, FIONBIO, 1, &rec), Ok(1));
        assert_eq!(
            ws.connect(
                closed_tcp,
                SandboxSockAddr::ipv4([127, 0, 0, 1], laddr.port().wrapping_add(1)),
                &rec
            ),
            SOCKET_ERROR
        );
        let ready = ws
            .select(
                &[],
                &[],
                &[closed_tcp],
                Some(Duration::from_millis(5)),
                &rec,
            )
            .unwrap();
        assert_eq!(ready.except, vec![closed_tcp]);

        // getpeername, setsockopt/getsockopt, and shutdown
        assert_eq!(ws.peer_addr(client, &rec), Ok(laddr));
        assert_eq!(
            ws.set_sock_opt(client, 0xFFFF, 0x0004, &1i32.to_le_bytes(), &rec),
            WSA_SUCCESS
        );
        assert_eq!(
            ws.get_sock_opt(client, 0xFFFF, 0x0004, &rec),
            Ok(1i32.to_le_bytes().to_vec())
        );
        assert_eq!(
            ws.get_sock_opt(client, 0xFFFF, 0x1008, &rec),
            Ok(SOCK_STREAM.to_le_bytes().to_vec())
        );
        assert_eq!(ws.shutdown(client, 1, &rec), WSA_SUCCESS);
        assert_eq!(ws.send(client, b"after-shutdown", &rec), SOCKET_ERROR);
    }

    #[test]
    fn accepted_close_keeps_listener_port_rebind_rejected_udp_recv_and_thread_local_error() {
        let ws = std::sync::Arc::new(WinsockSandbox::new());
        let rec = test_recorder();
        ws.wsa_startup(0x0202, &rec).unwrap();

        // 1. Closing accepted socket must NOT free listener's bound port; re-binding fails with WSAEINVAL.
        let listener = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        let addr = SandboxSockAddr::V4 {
            ip: [127, 0, 0, 1],
            port: 54321,
        };
        assert_eq!(ws.bind(listener, addr, &rec), WSA_SUCCESS);
        assert_eq!(ws.bind(listener, addr, &rec), SOCKET_ERROR);
        assert_eq!(ws.get_last_error(), WSAEINVAL);
        assert_eq!(ws.listen(listener, 4, &rec), WSA_SUCCESS);

        let cli = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(ws.connect(cli, addr, &rec), WSA_SUCCESS);
        let (acc, _) = ws.accept(listener, &rec).unwrap();
        assert_eq!(ws.closesocket(acc, &rec), WSA_SUCCESS);

        // Listener still owns port 54321 -> another bind must fail with WSAEADDRINUSE.
        let other = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(ws.bind(other, addr, &rec), SOCKET_ERROR);
        assert_eq!(ws.get_last_error(), WSAEADDRINUSE);

        // 2. recv() works on SOCK_DGRAM.
        let u_srv = ws.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP, &rec);
        let u_addr = SandboxSockAddr::V4 {
            ip: [127, 0, 0, 1],
            port: 54322,
        };
        assert_eq!(ws.bind(u_srv, u_addr, &rec), WSA_SUCCESS);
        let u_cli = ws.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP, &rec);
        assert_eq!(ws.connect(u_cli, u_addr, &rec), WSA_SUCCESS);
        assert_eq!(ws.send(u_cli, b"dgram!", &rec), 6);
        assert_eq!(ws.recv(u_srv, 64, &rec), Ok(b"dgram!".to_vec()));

        // 3. WSAGetLastError is isolated per thread.
        ws.set_last_error(WSAEWOULDBLOCK);
        let ws_bg = std::sync::Arc::clone(&ws);
        let bg_err = std::thread::spawn(move || {
            ws_bg.set_last_error(WSAENOTCONN);
            ws_bg.get_last_error()
        })
        .join()
        .unwrap();
        assert_eq!(bg_err, WSAENOTCONN);
        assert_eq!(ws.get_last_error(), WSAEWOULDBLOCK);
    }

    #[test]
    fn entry336_af_unix_ipc_and_ipv6_dual_stack_stay_sandboxed() {
        let ws = WinsockSandbox::new();
        let rec = test_recorder();
        ws.wsa_startup(0x0202, &rec).unwrap();

        // 1. AF_UNIX stream socket lifecycle (bind, listen, connect, accept, send/recv, close).
        let srv = ws.socket(AF_UNIX, SOCK_STREAM, 0, &rec);
        assert_ne!(srv, INVALID_SOCKET);
        assert_eq!(ws.socket_family(srv), Some(AF_UNIX));
        assert_eq!(ws.bind_unix_path(srv, "viewer.socket", &rec), WSA_SUCCESS);
        assert_eq!(ws.listen(srv, 4, &rec), WSA_SUCCESS);
        assert_eq!(ws.bound_unix_path(srv).as_deref(), Some("viewer.socket"));

        // Duplicate bind must return WSAEADDRINUSE.
        let dup = ws.socket(AF_UNIX, SOCK_STREAM, 0, &rec);
        assert_eq!(ws.bind_unix_path(dup, "viewer.socket", &rec), SOCKET_ERROR);
        assert_eq!(ws.get_last_error(), WSAEADDRINUSE);
        assert_eq!(ws.closesocket(dup, &rec), WSA_SUCCESS);

        let cli = ws.socket(AF_UNIX, SOCK_STREAM, 0, &rec);
        assert_eq!(
            ws.connect_unix_path(cli, "viewer.socket", &rec),
            WSA_SUCCESS
        );
        let (acc, _) = ws.accept(srv, &rec).unwrap();
        assert_eq!(ws.send(cli, b"open-md", &rec), 7);
        assert_eq!(ws.recv(acc, 64, &rec), Ok(b"open-md".to_vec()));
        assert_eq!(ws.closesocket(acc, &rec), WSA_SUCCESS);
        assert_eq!(ws.closesocket(cli, &rec), WSA_SUCCESS);
        assert_eq!(ws.closesocket(srv, &rec), WSA_SUCCESS);

        // sockaddr_un roundtrip.
        let mut raw_un = [0u8; 110];
        let written = write_sockaddr_un_path(&mut raw_un, "viewer.socket").unwrap();
        assert_eq!(
            parse_sockaddr_un_path(&raw_un[..written]).as_deref(),
            Some("viewer.socket")
        );

        // 2. AF_INET6 dual-stack with IPV6_V6ONLY = 0 accepts loopback IPv4 and blocks external IPv4.
        let s6 = ws.socket(AF_INET6, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(
            ws.get_sock_opt(s6, IPPROTO_IPV6, IPV6_V6ONLY, &rec),
            Ok(1i32.to_le_bytes().to_vec())
        );
        // With IPV6_V6ONLY = 1 (default), IPv4 bind returns WSAEAFNOSUPPORT.
        let v4_lo = SandboxSockAddr::ipv4([127, 0, 0, 1], 45678);
        assert_eq!(ws.bind(s6, v4_lo, &rec), SOCKET_ERROR);
        assert_eq!(ws.get_last_error(), WSAEAFNOSUPPORT);

        // Enable dual-stack (IPV6_V6ONLY = 0).
        assert_eq!(
            ws.set_sock_opt(s6, IPPROTO_IPV6, IPV6_V6ONLY, &0i32.to_le_bytes(), &rec),
            WSA_SUCCESS
        );
        let v4_ext = SandboxSockAddr::ipv4([8, 8, 8, 8], 443);
        assert_eq!(ws.connect(s6, v4_ext, &rec), SOCKET_ERROR);
        assert_eq!(ws.get_last_error(), WSAEHOSTUNREACH);

        assert_eq!(ws.bind(s6, v4_lo, &rec), WSA_SUCCESS);
        assert_eq!(ws.listen(s6, 2, &rec), WSA_SUCCESS);
        let c4 = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(ws.connect(c4, v4_lo, &rec), WSA_SUCCESS);
        let (acc6, _) = ws.accept(s6, &rec).unwrap();
        assert_eq!(ws.closesocket(acc6, &rec), WSA_SUCCESS);
        assert_eq!(ws.closesocket(c4, &rec), WSA_SUCCESS);
        assert_eq!(ws.closesocket(s6, &rec), WSA_SUCCESS);

        // Direct ::ffff:127.0.0.1 is recognized as loopback; ::ffff:8.8.8.8 is blocked.
        assert!(SandboxSockAddr::ipv6(
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 127, 0, 0, 1],
            80
        )
        .is_loopback());
        assert!(
            !SandboxSockAddr::ipv6([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 8, 8, 8, 8], 80)
                .is_loopback()
        );
    }

    #[test]
    fn signal_process_exit_wakes_poll_select_accept_recv_and_recvfrom() {
        let rec = test_recorder();
        let ws = std::sync::Arc::new(WinsockSandbox::new());
        ws.wsa_startup(WINSOCK_VERSION_2_2, &rec).unwrap();

        let listener = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(
            ws.bind(listener, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
            WSA_SUCCESS
        );
        assert_eq!(ws.listen(listener, 4, &rec), WSA_SUCCESS);
        let listen_addr = ws.bound_addr(listener).unwrap();

        let client = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(ws.connect(client, listen_addr, &rec), WSA_SUCCESS);
        let (server, _) = ws.accept(listener, &rec).unwrap();

        let udp = ws.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP, &rec);
        assert_eq!(
            ws.bind(udp, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
            WSA_SUCCESS
        );

        let barrier = std::sync::Arc::new(std::sync::Barrier::new(6));
        let mut handles = Vec::new();

        {
            let (ws, rec, b) = (ws.clone(), rec.clone(), barrier.clone());
            handles.push(std::thread::spawn(move || {
                let mut fds = [(listener, POLLIN, 0i16)];
                b.wait();
                assert_eq!(ws.poll(&mut fds, -1, &rec), Err(WSAEINTR));
                assert_eq!(ws.get_last_error(), WSAEINTR);
            }));
        }
        {
            let (ws, rec, b) = (ws.clone(), rec.clone(), barrier.clone());
            handles.push(std::thread::spawn(move || {
                b.wait();
                assert_eq!(ws.select(&[listener], &[], &[], None, &rec), Err(WSAEINTR));
                assert_eq!(ws.get_last_error(), WSAEINTR);
            }));
        }
        {
            let (ws, rec, b) = (ws.clone(), rec.clone(), barrier.clone());
            handles.push(std::thread::spawn(move || {
                b.wait();
                assert_eq!(ws.accept(listener, &rec), Err(WSAEINTR));
                assert_eq!(ws.get_last_error(), WSAEINTR);
            }));
        }
        {
            let (ws, rec, b) = (ws.clone(), rec.clone(), barrier.clone());
            handles.push(std::thread::spawn(move || {
                b.wait();
                assert_eq!(ws.recv(server, 64, &rec), Err(WSAEINTR));
                assert_eq!(ws.get_last_error(), WSAEINTR);
            }));
        }
        {
            let (ws, rec, b) = (ws.clone(), rec.clone(), barrier.clone());
            handles.push(std::thread::spawn(move || {
                b.wait();
                assert_eq!(ws.recvfrom(udp, 64, &rec), Err(WSAEINTR));
                assert_eq!(ws.get_last_error(), WSAEINTR);
            }));
        }

        barrier.wait();
        std::thread::sleep(Duration::from_millis(25));
        let start = Instant::now();
        ws.signal_process_exit();
        assert!(ws.is_process_exiting());
        for h in handles {
            h.join().expect("worker thread must exit cleanly");
        }
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "signal_process_exit took too long to wake waiting sockets: {:?}",
            start.elapsed()
        );

        let _ = ws.closesocket(udp, &rec);
        let _ = ws.closesocket(server, &rec);
        let _ = ws.closesocket(client, &rec);
        let _ = ws.closesocket(listener, &rec);
    }

    #[test]
    fn winsock_cleanup_releases_unix_paths_and_listener_close_wakes_pending_client() {
        let rec = test_recorder();
        let ws = WinsockSandbox::new();

        // 1. WSACleanup releases AF_UNIX paths so re-init can bind the same path.
        ws.wsa_startup(WINSOCK_VERSION_2_2, &rec).unwrap();
        let u1 = ws.socket(AF_UNIX, SOCK_STREAM, 0, &rec);
        assert_eq!(ws.bind_unix_path(u1, "reinit.sock", &rec), WSA_SUCCESS);
        assert_eq!(ws.wsa_cleanup(&rec), WSA_SUCCESS);

        ws.wsa_startup(WINSOCK_VERSION_2_2, &rec).unwrap();
        let u2 = ws.socket(AF_UNIX, SOCK_STREAM, 0, &rec);
        assert_eq!(ws.bind_unix_path(u2, "reinit.sock", &rec), WSA_SUCCESS);
        assert_eq!(ws.closesocket(u2, &rec), WSA_SUCCESS);

        // 2. Closing a listener with an unaccepted queued client signals EOF instead of hanging.
        let listener = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(
            ws.bind(listener, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
            WSA_SUCCESS
        );
        let laddr = ws.bound_addr(listener).unwrap();
        assert_eq!(ws.listen(listener, 2, &rec), WSA_SUCCESS);
        let client = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(ws.connect(client, laddr, &rec), WSA_SUCCESS);
        assert_eq!(ws.closesocket(listener, &rec), WSA_SUCCESS);
        assert_eq!(ws.recv(client, 32, &rec), Ok(Vec::new()));
        assert_eq!(ws.closesocket(client, &rec), WSA_SUCCESS);

        // 3. IPv6 ::1 TCP and UDP loopback parity, FIONREAD, WSAPoll, and socket options.
        let s6 = ws.socket(AF_INET6, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(
            ws.bind(
                s6,
                SandboxSockAddr::ipv6(Ipv6Addr::LOCALHOST.octets(), 0),
                &rec
            ),
            WSA_SUCCESS
        );
        let addr6 = ws.bound_addr(s6).unwrap();
        assert_eq!(ws.listen(s6, 1, &rec), WSA_SUCCESS);
        let c6 = ws.socket(AF_INET6, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(ws.connect(c6, addr6, &rec), WSA_SUCCESS);
        let (a6, _) = ws.accept(s6, &rec).unwrap();
        assert_eq!(ws.send(c6, b"ipv6-ok", &rec), 7);
        assert_eq!(ws.ioctlsocket(a6, FIONREAD, 0, &rec), Ok(7));

        let mut poll_fds = [
            (INVALID_SOCKET, POLLIN, 0i16),
            (0xDEAD_BEEF, POLLIN, 0i16),
            (a6, POLLIN | POLLOUT, 0i16),
        ];
        assert_eq!(ws.poll(&mut poll_fds, 0, &rec), Ok(2));
        assert_eq!(poll_fds[0].2, 0);
        assert_eq!(poll_fds[1].2, POLLNVAL);
        assert_eq!(poll_fds[2].2 & (POLLIN | POLLOUT), POLLIN | POLLOUT);

        let proto_info = ws.get_sock_opt(a6, 0xFFFF, 0x2005, &rec).unwrap();
        assert_eq!(proto_info.len(), 628);
        assert_eq!(ws.recv(a6, 16, &rec).unwrap(), b"ipv6-ok");

        // getaddrinfo parity for ::ffff:127.0.0.1 vs ::ffff:8.8.8.8 and service names
        let mapped = ws
            .getaddrinfo(
                Some("::ffff:127.0.0.1"),
                Some("https"),
                AF_INET6,
                SOCK_STREAM,
                &rec,
            )
            .expect("mapped loopback allowed");
        assert_eq!(mapped[0].addr.port(), 443);
        assert_eq!(
            ws.getaddrinfo(
                Some("::ffff:8.8.8.8"),
                Some("http"),
                AF_UNSPEC,
                SOCK_STREAM,
                &rec
            ),
            Err(WSAEHOSTUNREACH)
        );
        assert_eq!(
            ws.getaddrinfo(
                Some("localhost"),
                Some("not-a-port"),
                AF_UNSPEC,
                SOCK_STREAM,
                &rec
            ),
            Err(WSAEINVAL)
        );

        let _ = ws.closesocket(a6, &rec);
        let _ = ws.closesocket(c6, &rec);
        let _ = ws.closesocket(s6, &rec);
        assert_eq!(ws.wsa_cleanup(&rec), WSA_SUCCESS);
    }

    #[test]
    fn winsock_fuzz_1000_malformed_sockaddr_and_buffers_no_panics() {
        let rec = test_recorder();
        let ws = WinsockSandbox::new();
        ws.wsa_startup(WINSOCK_VERSION_2_2, &rec).unwrap();
        let sock = ws.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP, &rec);

        let mut seed: u64 = 0x682F_1000_CAFE_BABE;
        let mut next_u64 = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for _ in 0..1000usize {
            let len = (next_u64() as usize) % 130;
            let mut raw = vec![0u8; len];
            for b in &mut raw {
                *b = (next_u64() & 0xFF) as u8;
            }
            if let Ok(addr) = SandboxSockAddr::from_sockaddr_bytes(&raw) {
                let _ = addr.is_loopback();
                let _ = addr.is_unspecified();
                let _ = addr.to_ipv4_mapped();
                let _ = addr.to_v6_mapped();
            }
            let _ = parse_sockaddr_un_path(&raw);
            let mut out_un = vec![0u8; (next_u64() as usize) % 120];
            let s = String::from_utf8_lossy(&raw);
            let _ = write_sockaddr_un_path(&mut out_un, &s);

            let bogus_handle = next_u64();
            let _ = ws.set_sock_opt(bogus_handle, 0xFFFF, 0x1001, &raw, &rec);
            let _ = ws.get_sock_opt(bogus_handle, 0xFFFF, 0x1007, &rec);
            let _ = ws.ioctlsocket(bogus_handle, FIONREAD, 0, &rec);
            let _ = ws.shutdown(bogus_handle, (next_u64() % 5) as i32, &rec);
            let _ = ws.set_sock_opt(sock, 0xFFFF, 0x0004, &raw[..len.min(8)], &rec);
            let _ = ws.get_sock_opt(sock, 0xFFFF, 0x0004, &rec);
            let _ = ws.getaddrinfo(Some(&s), None, AF_UNSPEC, SOCK_STREAM, &rec);
        }

        let _ = ws.closesocket(sock, &rec);
        let _ = ws.wsa_cleanup(&rec);
    }
}
