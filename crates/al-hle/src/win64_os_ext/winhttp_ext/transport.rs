use super::*;
use crate::tls13::{
    Tls13Client, Tls13ClientConfig, Tls13ClientOutput, Tls13ClientState, Tls13Error,
};
use std::io::{self, BufRead, BufReader, Cursor, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::{MutexGuard, TryLockError};
use std::time::{Duration, Instant};

const MAX_HEADER_BYTES: u64 = 64 * 1024;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Default)]
struct ReadState {
    pending: Cursor<Vec<u8>>,
    encrypted: Vec<u8>,
    eof: bool,
}

#[derive(Debug)]
pub(super) struct Transport {
    socket: TcpStream,
    reader: Mutex<ReadState>,
    // Serialize TLS state transitions and their writes with application writes.
    writer: Mutex<Option<Box<Tls13Client>>>,
    receive_timeout: Option<Duration>,
    send_timeout: Option<Duration>,
    secure: bool,
}

#[derive(Debug)]
struct TlsFailure(Tls13Error);

impl std::fmt::Display for TlsFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{:?}", self.0)
    }
}

impl std::error::Error for TlsFailure {}

fn tls_error(error: Tls13Error) -> io::Error {
    io::Error::other(TlsFailure(error))
}

fn exchange_error(error: io::Error) -> (u32, String) {
    let code = if error
        .get_ref()
        .is_some_and(|inner| inner.is::<TlsFailure>())
    {
        ERROR_WINHTTP_SECURE_FAILURE
    } else {
        ERROR_WINHTTP_CANNOT_CONNECT
    };
    (code, error.to_string())
}

fn remaining(deadline: Instant) -> io::Result<Duration> {
    let time = deadline.saturating_duration_since(Instant::now());
    if time.is_zero() {
        return Err(io::ErrorKind::TimedOut.into());
    }
    Ok(time)
}

fn lock_until<T>(lock: &Mutex<T>, deadline: Option<Instant>) -> io::Result<MutexGuard<'_, T>> {
    let Some(deadline) = deadline else {
        return Ok(lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner));
    };
    loop {
        let wait = remaining(deadline)?;
        match lock.try_lock() {
            Ok(guard) => return Ok(guard),
            Err(TryLockError::Poisoned(poisoned)) => return Ok(poisoned.into_inner()),
            // TLS reads may wait for an earlier application write to finish.
            Err(TryLockError::WouldBlock) => {
                std::thread::park_timeout(wait.min(Duration::from_millis(1)))
            }
        }
    }
}

impl Transport {
    fn connect(
        host: &str,
        port: u16,
        timeouts: &WinHttpTimeouts,
        trust: Option<Tls13TrustStore>,
    ) -> io::Result<Self> {
        let socket = connect_loopback_stream(host, port, timeouts)?;
        let mut reader = ReadState::default();
        let tls = if let Some(trust_store) = trust {
            let mut cfg = Tls13ClientConfig::new(host);
            cfg.trust_store = trust_store;
            cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
            let mut tls = Box::new(Tls13Client::new(cfg));
            (&socket).write_all(&tls.build_client_hello().map_err(tls_error)?)?;
            let mut buf = [0; 8192];
            while tls.state() != Tls13ClientState::Connected {
                let n = (&socket).read(&mut buf)?;
                if n == 0 {
                    return Err(tls_error(Tls13Error::DecodeError(
                        "EOF during TLS handshake",
                    )));
                }
                let output =
                    receive_tls(&mut tls, &buf[..n], |records| (&socket).write_all(records))?;
                reader.pending.get_mut().extend(output.app_data);
                if output.close_notify_received {
                    return Err(tls_error(Tls13Error::DecodeError(
                        "close_notify during TLS handshake",
                    )));
                }
            }
            Some(tls)
        } else {
            None
        };
        Ok(Self {
            receive_timeout: socket.read_timeout()?,
            send_timeout: socket.write_timeout()?,
            secure: tls.is_some(),
            socket,
            reader: Mutex::new(reader),
            writer: Mutex::new(tls),
        })
    }

    pub(super) fn read(&self, dst: &mut [u8]) -> io::Result<usize> {
        self.read_until(dst, None)
    }

    pub(super) fn read_until(
        &self,
        dst: &mut [u8],
        deadline: Option<Instant>,
    ) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        let mut reader = lock_until(&self.reader, deadline)?;
        loop {
            let timeout = match deadline {
                Some(deadline) => Some(remaining(deadline)?),
                None => self.receive_timeout,
            };
            let n = reader.pending.read(dst)?;
            if n > 0 || reader.eof {
                return Ok(n);
            }
            if reader.encrypted.is_empty() {
                self.socket.set_read_timeout(timeout)?;
                // No writer lock is held during the blocking socket read.
                if !self.secure {
                    return (&self.socket).read(dst);
                }
                let mut buf = [0; 8192];
                let n = (&self.socket).read(&mut buf)?;
                if n == 0 {
                    reader.eof = true;
                    return Ok(0);
                }
                reader.encrypted.extend_from_slice(&buf[..n]);
            }
            let mut writer = lock_until(&self.writer, deadline)?;
            let tls = writer
                .as_mut()
                .expect("secure transport owns its TLS client");
            let output = receive_tls(tls, &reader.encrypted, |records| {
                self.write_wire(records, deadline)
            });
            match output {
                Ok(out) => {
                    reader.encrypted.clear();
                    reader.eof = out.close_notify_received;
                    reader.pending = Cursor::new(out.app_data);
                }
                Err(error) => {
                    let _ = self.shutdown();
                    return Err(error);
                }
            }
        }
    }

    pub(super) fn write_all(&self, data: &[u8]) -> io::Result<()> {
        self.write_until(data, None)
    }

    pub(super) fn write_until(&self, data: &[u8], deadline: Option<Instant>) -> io::Result<()> {
        let mut writer = lock_until(&self.writer, deadline)?;
        let encoded;
        let wire = if let Some(tls) = writer.as_mut() {
            encoded = tls.encrypt_app_data(data).map_err(tls_error)?;
            &encoded
        } else {
            data
        };
        let result = self.write_wire(wire, deadline);
        if result.is_err() {
            let _ = self.shutdown();
        }
        result
    }

    fn write_wire(&self, mut wire: &[u8], deadline: Option<Instant>) -> io::Result<()> {
        if wire.is_empty() {
            return Ok(());
        }
        let Some(deadline) = deadline else {
            self.socket.set_write_timeout(self.send_timeout)?;
            return (&self.socket).write_all(wire);
        };
        while !wire.is_empty() {
            self.socket.set_write_timeout(Some(remaining(deadline)?))?;
            match (&self.socket).write(wire) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => wire = &wire[n..],
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    pub(super) fn shutdown(&self) -> io::Result<()> {
        self.socket.shutdown(Shutdown::Both)
    }

    pub(super) fn finish_tls(&self) -> io::Result<()> {
        let mut writer = self
            .writer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tls) = writer.as_mut() {
            if tls.state() == Tls13ClientState::Connected {
                self.write_wire(&tls.build_close_notify().map_err(tls_error)?, None)?;
            }
        }
        Ok(())
    }

    fn preserve_prefix(&mut self, mut pending: Vec<u8>) {
        let reader = self
            .reader
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending.extend_from_slice(&reader.pending.get_ref()[reader.pending.position() as usize..]);
        reader.pending = Cursor::new(pending);
    }

    #[cfg(test)]
    pub(crate) fn is_read_pending(&self) -> bool {
        self.reader.try_lock().is_err()
    }
}

impl Read for &Transport {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        Transport::read(self, dst)
    }
}

fn receive_tls(
    tls: &mut Tls13Client,
    data: &[u8],
    write: impl FnOnce(&[u8]) -> io::Result<()>,
) -> io::Result<Tls13ClientOutput> {
    let output = tls.process_incoming_bytes(data).map_err(tls_error)?;
    if !output.outbound_records.is_empty() {
        write(&output.outbound_records)?;
    }
    Ok(output)
}

fn connect_loopback_stream(
    server_name: &str,
    server_port: u16,
    timeouts: &WinHttpTimeouts,
) -> std::io::Result<TcpStream> {
    let addr = resolve_loopback_addr(server_name, server_port)
        .or_else(|| {
            if server_name.eq_ignore_ascii_case("localhost") {
                Some(SocketAddr::new(
                    IpAddr::V6(Ipv6Addr::LOCALHOST),
                    server_port,
                ))
            } else {
                None
            }
        })
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::PermissionDenied, "non-loopback"))?;

    let connect_timeout = Duration::from_millis(timeouts.connect_ms.clamp(100, 30_000) as u64);
    let stream = TcpStream::connect_timeout(&addr, connect_timeout).or_else(|e| {
        if server_name.eq_ignore_ascii_case("localhost") && addr.is_ipv4() {
            TcpStream::connect_timeout(
                &SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), server_port),
                connect_timeout,
            )
        } else {
            Err(e)
        }
    })?;
    if timeouts.read_timeout_valid() {
        let _ = stream.set_read_timeout(Some(Duration::from_millis(
            timeouts.receive_ms.clamp(100, 30_000) as u64,
        )));
    }
    if timeouts.write_timeout_valid() {
        let _ = stream.set_write_timeout(Some(Duration::from_millis(
            timeouts.send_ms.clamp(100, 30_000) as u64,
        )));
    }
    Ok(stream)
}

fn format_http11_request(
    server_name: &str,
    server_port: u16,
    default_port: u16,
    user_agent: Option<&str>,
    req: &RequestMetadata,
    send_headers: Option<&str>,
    body: &[u8],
) -> Result<(Vec<u8>, Option<UpgradeHeaders>), (u32, String)> {
    let path = if req.object_name.is_empty() {
        "/"
    } else {
        req.object_name.as_str()
    };
    let host_header = if server_name.contains(':') && !server_name.starts_with('[') {
        format!("[{server_name}]:{server_port}")
    } else if server_port == default_port {
        server_name.to_owned()
    } else {
        format!("{server_name}:{server_port}")
    };

    let mut header_lines = Vec::new();
    let raw = req
        .headers
        .iter()
        .map(|(_, raw)| raw.as_str())
        .chain(send_headers);
    let upgrade = if req.upgrade {
        if !path.starts_with('/')
            || path.bytes().any(|b| b <= b' ' || b == 0x7f)
            || user_agent.is_some_and(|ua| !valid_field_value(ua))
        {
            return Err(invalid_upgrade_request());
        }
        Some(upgrade_headers(&mut header_lines, raw)?)
    } else {
        for value in raw {
            append_parsed_headers(&mut header_lines, value);
        }
        None
    };
    let has_header = |name: &str| {
        header_lines
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case(name))
    };

    let mut wire = Vec::with_capacity(256 + body.len());
    wire.extend_from_slice(format!("{} {} {}\r\n", req.verb, path, req.version).as_bytes());
    if !has_header("host") {
        wire.extend_from_slice(format!("Host: {host_header}\r\n").as_bytes());
    }
    if !has_header("user-agent") {
        if let Some(ua) = user_agent {
            if !ua.is_empty() {
                wire.extend_from_slice(format!("User-Agent: {ua}\r\n").as_bytes());
            }
        }
    }
    if !has_header("content-length") && !body.is_empty() {
        wire.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
    }
    if upgrade.is_none() && !has_header("connection") {
        wire.extend_from_slice(b"Connection: close\r\n");
    }
    for (k, v) in &header_lines {
        wire.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
    }
    wire.extend_from_slice(b"\r\n");
    wire.extend_from_slice(body);
    Ok((wire, upgrade))
}

fn parse_http11_response<R: BufRead>(reader: &mut R) -> std::io::Result<HttpResponseData> {
    let mut head = reader.by_ref().take(MAX_HEADER_BYTES);
    let mut status_line = String::new();
    head.read_line(&mut status_line)?;
    let trimmed_status = status_line
        .strip_suffix("\r\n")
        .unwrap_or_else(|| status_line.trim_end_matches('\n'));
    let mut parts = trimmed_status.splitn(3, ' ');
    let version = parts.next().unwrap_or("HTTP/1.1").to_owned();
    let status_code = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "bad status code"))?;
    let status_text = parts.next().unwrap_or("").to_owned();

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        let n = head.read_line(&mut line)?;
        if head.limit() == 0 && !matches!(line.as_str(), "\r\n" | "\n") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HTTP response head too large",
            ));
        }
        if status_code == 101 && !line.ends_with("\r\n") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unterminated upgrade head",
            ));
        }
        if n == 0 {
            break;
        }
        let trimmed = if status_code == 101 {
            line.strip_suffix("\r\n").expect("checked CRLF")
        } else {
            line.trim_end_matches(['\r', '\n'])
        };
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if status_code == 101 && (!is_token(k) || !valid_field_value(v)) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid upgrade response field",
                ));
            }
            let key = k.trim().to_owned();
            let val = if status_code == 101 {
                trim_ows(v)
            } else {
                v.trim()
            }
            .to_owned();
            if key.eq_ignore_ascii_case("content-length") {
                content_length = val.parse::<usize>().ok();
            } else if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
            headers.push((key, val));
        } else if status_code == 101 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid upgrade response field",
            ));
        }
    }

    // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-6.3
    let resp_body = if status_code == 101 {
        if !status_line.starts_with("HTTP/1.1 101 ") && status_line != "HTTP/1.1 101\r\n" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid upgrade status line",
            ));
        }
        if !status_line.ends_with("\r\n") || !valid_field_value(&status_text) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid upgrade status line",
            ));
        }
        Vec::new()
    } else if is_chunked {
        read_chunked_body(reader)?
    } else if let Some(len) = content_length {
        let capped = len.min(MAX_BODY_BYTES);
        let mut buf = vec![0u8; capped];
        reader.read_exact(&mut buf)?;
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .by_ref()
            .take(MAX_BODY_BYTES as u64)
            .read_to_end(&mut buf)?;
        buf
    };

    Ok(HttpResponseData {
        version,
        status_code,
        status_text,
        headers,
        body: resp_body,
        read_pos: 0,
    })
}

fn append_parsed_headers(out: &mut Vec<(String, String)>, raw: &str) {
    for line in raw.split(['\r', '\n']) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            out.push((k.trim().to_owned(), v.trim().to_owned()));
        }
    }
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader.read_line(&mut size_line)?;
        if n == 0 {
            break;
        }
        let hex = size_line
            .trim_end_matches(['\r', '\n'])
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_size = usize::from_str_radix(hex, 16)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "bad chunk size"))?;
        if chunk_size == 0 {
            // Drain trailing headers until empty line.
            loop {
                let mut trailer = String::new();
                if reader.read_line(&mut trailer)? == 0 {
                    break;
                }
                if trailer.trim_end_matches(['\r', '\n']).is_empty() {
                    break;
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_size) > MAX_BODY_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "chunked body too large",
            ));
        }
        let start = out.len();
        out.resize(start + chunk_size, 0);
        reader.read_exact(&mut out[start..])?;
        let mut crlf = String::new();
        let _ = reader.read_line(&mut crlf)?;
    }
    Ok(out)
}

impl WinHttpTimeouts {
    fn read_timeout_valid(self) -> bool {
        self.receive_ms > 0
    }
    fn write_timeout_valid(self) -> bool {
        self.send_ms > 0
    }
}

struct UpgradeHeaders {
    key: String,
    offered: Vec<String>,
}

fn invalid_upgrade_request() -> (u32, String) {
    (
        ERROR_INVALID_PARAMETER,
        "invalid WebSocket request target or headers".into(),
    )
}

fn trim_ows(value: &str) -> &str {
    value.trim_matches([' ', '\t'])
}

fn is_token(value: &str) -> bool {
    // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-5.6.2
    !value.is_empty()
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^`_|~".contains(&b))
}

fn valid_field_value(value: &str) -> bool {
    value
        .bytes()
        .all(|b| b == b'\t' || (b >= b' ' && b != 0x7f))
}

fn upgrade_headers<'a>(
    fields: &mut Vec<(String, String)>,
    raw_headers: impl Iterator<Item = &'a str>,
) -> Result<UpgradeHeaders, (u32, String)> {
    let mut offered = Vec::new();
    let mut host_seen = false;
    for line in raw_headers
        .flat_map(str::lines)
        .filter(|line| !line.is_empty())
    {
        let (name, value) = line.split_once(':').ok_or_else(invalid_upgrade_request)?;
        let value = trim_ows(value);
        if !is_token(name) || !valid_field_value(value) {
            return Err(invalid_upgrade_request());
        }
        match name.to_ascii_lowercase().as_str() {
            "upgrade"
            | "connection"
            | "sec-websocket-key"
            | "sec-websocket-accept"
            | "sec-websocket-version"
            | "sec-websocket-extensions"
            | "content-length"
            | "transfer-encoding" => return Err(invalid_upgrade_request()),
            "sec-websocket-protocol" => {
                for protocol in value.split(',').map(trim_ows) {
                    if !is_token(protocol) || offered.iter().any(|p| p == protocol) {
                        return Err(invalid_upgrade_request());
                    }
                    offered.push(protocol.to_owned());
                }
                continue;
            }
            "host" => {
                if host_seen || value.is_empty() {
                    return Err(invalid_upgrade_request());
                }
                host_seen = true;
            }
            _ => {}
        }
        fields.push((name.to_owned(), value.to_owned()));
    }
    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-4.1
    let key = crate::websocket::client_key()
        .map_err(|error| (ERROR_WINHTTP_CANNOT_CONNECT, format!("{error:?}")))?;
    fields.extend([
        ("Connection".into(), "Upgrade".into()),
        ("Upgrade".into(), "websocket".into()),
        ("Sec-WebSocket-Version".into(), "13".into()),
        ("Sec-WebSocket-Key".into(), key.clone()),
    ]);
    if !offered.is_empty() {
        fields.push(("Sec-WebSocket-Protocol".into(), offered.join(", ")));
    }
    Ok(UpgradeHeaders { key, offered })
}

pub(super) fn exchange(
    request: &RequestExchange,
    send_headers: Option<&str>,
    body: &[u8],
    trust: Option<Tls13TrustStore>,
) -> Result<HttpExchange, (u32, String)> {
    let default_port = if trust.is_some() {
        INTERNET_DEFAULT_HTTPS_PORT
    } else {
        INTERNET_DEFAULT_HTTP_PORT
    };
    let (wire, upgrade) = format_http11_request(
        &request.server_name,
        request.server_port,
        default_port,
        request.user_agent.as_deref(),
        &request.metadata,
        send_headers,
        body,
    )?;
    let mut transport = Transport::connect(
        &request.server_name,
        request.server_port,
        &request.metadata.timeouts,
        trust,
    )
    .map_err(exchange_error)?;
    transport.write_all(&wire).map_err(exchange_error)?;

    let mut reader = BufReader::new(&transport);
    let response = parse_http11_response(&mut reader).map_err(exchange_error)?;
    let valid_upgrade = response.status_code == 101
        && upgrade.is_some_and(|upgrade| {
            let offered: Vec<_> = upgrade.offered.iter().map(String::as_str).collect();
            crate::websocket::validate_upgrade(
                response.status_code,
                &response.headers,
                &upgrade.key,
                &offered,
            )
            .is_ok()
        });
    let upgrade = if valid_upgrade {
        let prefix = reader.buffer().to_vec();
        transport.preserve_prefix(prefix);
        Some(transport)
    } else {
        let _ = transport.finish_tls();
        None
    };
    Ok(HttpExchange { response, upgrade })
}

#[cfg(test)]
mod tests;
