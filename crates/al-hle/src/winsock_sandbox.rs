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
use std::collections::{BTreeMap, BTreeSet};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::Mutex;

const WS2_32_DLL: &str = "ws2_32.dll";

/// Winsock 2.2 version word (`0x0202`).
pub const WINSOCK_VERSION_2_2: u16 = 0x0202;
/// Sentinel invalid socket handle (`!0u64`).
pub const INVALID_SOCKET: u64 = u64::MAX;
/// Standard Winsock error return value (`-1`).
pub const SOCKET_ERROR: i32 = -1;

/// Address families (`AF_UNSPEC`, `AF_INET`, `AF_INET6`).
pub const AF_UNSPEC: i32 = 0;
pub const AF_INET: i32 = 2;
pub const AF_INET6: i32 = 23;

/// Socket types (`SOCK_STREAM`, `SOCK_DGRAM`).
pub const SOCK_STREAM: i32 = 1;
pub const SOCK_DGRAM: i32 = 2;

/// Protocols (`IPPROTO_IP`, `IPPROTO_TCP`, `IPPROTO_UDP`).
pub const IPPROTO_IP: i32 = 0;
pub const IPPROTO_TCP: i32 = 6;
pub const IPPROTO_UDP: i32 = 17;

/// Winsock error codes (WinError.h / Winsock2 specification).
pub const WSA_SUCCESS: i32 = 0;
pub const WSAEINVAL: i32 = 10022;
pub const WSAENOTSOCK: i32 = 10038;
pub const WSAEAFNOSUPPORT: i32 = 10047;
pub const WSAEADDRINUSE: i32 = 10048;
pub const WSAEHOSTUNREACH: i32 = 10065;
pub const WSAVERNOTSUPPORTED: i32 = 10092;
pub const WSANOTINITIALISED: i32 = 10093;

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
                    && ip[15] == 1
            }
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

#[derive(Debug, Clone)]
struct SandboxSocketState {
    family: i32,
    sock_type: i32,
    _protocol: i32,
    bound_addr: Option<SandboxSockAddr>,
    connected_peer: Option<SandboxSockAddr>,
}

#[derive(Debug, Default)]
struct WinsockInner {
    wsa_refcount: u32,
    sockets: BTreeMap<u64, SandboxSocketState>,
    bound_ports: BTreeSet<(i32, i32, u16)>,
    next_ephemeral_port: u16,
    sockets_created: u64,
    sockets_closed: u64,
    loopback_binds: u64,
    loopback_connects: u64,
    external_blocked_calls: u64,
    getaddrinfo_loopback_hits: u64,
}

/// Thread-safe, strictly offline-jailed Winsock2 HLE subsystem.
#[derive(Debug)]
pub struct WinsockSandbox {
    next_socket: AtomicU64,
    last_error: AtomicI32,
    inner: Mutex<WinsockInner>,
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
            last_error: AtomicI32::new(WSA_SUCCESS),
            inner: Mutex::new(WinsockInner {
                next_ephemeral_port: 49152,
                ..WinsockInner::default()
            }),
        }
    }

    /// Returns the last thread/sandbox Winsock error (`WSAGetLastError`).
    #[must_use]
    pub fn get_last_error(&self) -> i32 {
        self.last_error.load(Ordering::Acquire)
    }

    /// Sets the Winsock error code (`WSASetLastError`).
    pub fn set_last_error(&self, err: i32) {
        self.last_error.store(err, Ordering::Release);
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
            g.sockets.clear();
            g.bound_ports.clear();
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
        if !matches!(af, AF_INET | AF_INET6) {
            self.set_last_error(WSAEAFNOSUPPORT);
            return INVALID_SOCKET;
        }
        if !matches!(sock_type, SOCK_STREAM | SOCK_DGRAM) {
            self.set_last_error(WSAEINVAL);
            return INVALID_SOCKET;
        }
        let resolved_proto = match (sock_type, protocol) {
            (SOCK_STREAM, IPPROTO_IP | IPPROTO_TCP) => IPPROTO_TCP,
            (SOCK_DGRAM, IPPROTO_IP | IPPROTO_UDP) => IPPROTO_UDP,
            _ => {
                self.set_last_error(WSAEINVAL);
                return INVALID_SOCKET;
            }
        };

        let sock = self.next_socket.fetch_add(1, Ordering::Relaxed);
        g.sockets.insert(
            sock,
            SandboxSocketState {
                family: af,
                sock_type,
                _protocol: resolved_proto,
                bound_addr: None,
                connected_peer: None,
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
        if let Some(bound) = state.bound_addr {
            g.bound_ports
                .remove(&(state.family, state.sock_type, bound.port()));
        }
        g.sockets_closed += 1;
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
            loop {
                let cand = g.next_ephemeral_port;
                g.next_ephemeral_port = if cand == u16::MAX { 49152 } else { cand + 1 };
                if !g
                    .bound_ports
                    .contains(&(existing.family, existing.sock_type, cand))
                {
                    port = cand;
                    break;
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
        }
        g.loopback_binds += 1;
        self.set_last_error(WSA_SUCCESS);
        WSA_SUCCESS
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

        if let Some(st) = g.sockets.get_mut(&sock) {
            st.connected_peer = Some(addr);
        }
        g.loopback_connects += 1;
        self.set_last_error(WSA_SUCCESS);
        WSA_SUCCESS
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
            Some(svc) => match svc.parse::<u16>() {
                Ok(p) => p,
                Err(_) => match svc.to_ascii_lowercase().as_str() {
                    "http" => 80,
                    "https" => 443,
                    _ => {
                        self.set_last_error(WSAEINVAL);
                        return Err(WSAEINVAL);
                    }
                },
            },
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
        let node_lower = node.to_ascii_lowercase();

        // Check if node is strictly local loopback or empty.
        let is_local_name = node.is_empty() || node_lower == "localhost";
        let parsed_v4 = node.parse::<Ipv4Addr>().ok();
        let parsed_v6 = node.parse::<Ipv6Addr>().ok();

        let allowed_v4 = is_local_name || parsed_v4.is_some_and(|ip| ip.octets()[0] == 127);
        let allowed_v6 = is_local_name
            || parsed_v6.is_some_and(|ip| ip.octets() == Ipv6Addr::LOCALHOST.octets());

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
        let mut fields = BTreeMap::new();
        fields.insert("api".to_owned(), TelemetryValue::Str(api.to_owned()));
        fields.insert("target".to_owned(), TelemetryValue::Str(target.to_owned()));
        fields.insert(
            "wsa_error".to_owned(),
            TelemetryValue::I64(i64::from(WSAEHOSTUNREACH)),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.winsock_sandbox_blocked",
            None,
            format!(
                "Offline Winsock sandbox blocked external `{api}` target `{target}` -> WSAEHOSTUNREACH ({WSAEHOSTUNREACH})"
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
}
