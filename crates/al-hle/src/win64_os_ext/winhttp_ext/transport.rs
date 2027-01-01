use super::*;
use crate::tls13::{
    Tls13Client, Tls13ClientConfig, Tls13ClientOutput, Tls13ClientState, Tls13Error,
    X509VerifyOptions,
};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Cursor, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{MutexGuard, TryLockError};
use std::time::{Duration, Instant};

const MAX_HEADER_BYTES: u64 = 64 * 1024;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 1024 * 1024;
const READ_CANCEL_INTERVAL: Duration = Duration::from_millis(50);
const WEBSOCKET_TLS_CLOSE_GRACE: Duration = Duration::from_millis(100);
const MAX_PENDING_CONTROL_WRITES: usize = 16;
const MAX_PENDING_CONTROL_BYTES: usize = 16 * 1024;

#[cfg(test)]
type BeforeSocketRead = Box<dyn FnOnce() -> io::Result<()>>;

#[cfg(test)]
thread_local! {
    static BEFORE_WIRE_WRITE: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
    static BEFORE_SOCKET_READ: std::cell::RefCell<Option<BeforeSocketRead>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn before_next_wire_write_for_test(hook: impl FnOnce() + 'static) {
    BEFORE_WIRE_WRITE.with_borrow_mut(|previous| {
        assert!(previous.is_none());
        *previous = Some(Box::new(hook));
    });
}

#[cfg(test)]
pub(super) fn before_next_socket_read_for_test(hook: impl FnOnce() -> io::Result<()> + 'static) {
    BEFORE_SOCKET_READ.with_borrow_mut(|previous| {
        assert!(previous.is_none());
        *previous = Some(Box::new(hook));
    });
}

#[derive(Debug, Default)]
struct ReadState {
    pending: Cursor<Vec<u8>>,
    encrypted: Vec<u8>,
    tls_end: Option<TlsReadEnd>,
}

#[derive(Debug)]
enum TlsReadEnd {
    SocketEof,
    CloseNotify,
}

#[derive(Debug, Default)]
enum UpgradeSocket {
    #[default]
    Pending,
    Connected {
        socket: TcpStream,
        shutdown: Arc<AtomicBool>,
    },
    Cancelled,
}

#[derive(Debug, Default)]
pub(super) struct UpgradeCancellation(Mutex<UpgradeSocket>);

impl UpgradeCancellation {
    fn check_active(&self) -> io::Result<()> {
        let state = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(*state, UpgradeSocket::Cancelled) {
            return Err(io::Error::other("upgrade request closed"));
        }
        Ok(())
    }

    fn register(&self, socket: &TcpStream, shutdown: Arc<AtomicBool>) -> io::Result<()> {
        let mut state = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(*state, UpgradeSocket::Cancelled) {
            return Err(io::Error::other("upgrade request closed"));
        }
        debug_assert!(matches!(*state, UpgradeSocket::Pending));
        *state = UpgradeSocket::Connected {
            socket: socket.try_clone()?,
            shutdown,
        };
        Ok(())
    }

    pub(super) fn cancel(&self) {
        let previous = {
            let mut state = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::replace(&mut *state, UpgradeSocket::Cancelled)
        };
        if let UpgradeSocket::Connected { socket, shutdown } = previous {
            shutdown.store(true, Ordering::Release);
            let _ = socket.shutdown(Shutdown::Both);
        }
    }
}

#[derive(Debug)]
struct ControlWrite {
    wire: Vec<u8>,
    deadline: Instant,
}

#[derive(Debug)]
pub(super) struct Transport {
    socket: TcpStream,
    reader: Mutex<ReadState>,
    // Keep TLS locked until encoded records acquire the writer or join its queue.
    tls: Mutex<Option<Box<Tls13Client>>>,
    writer: Mutex<()>,
    pending_control: Mutex<VecDeque<ControlWrite>>,
    receive_timeout: Option<Duration>,
    send_timeout: Option<Duration>,
    secure: bool,
    websocket_upgrade: bool,
    shutdown: Arc<AtomicBool>,
    #[cfg(test)]
    expire_poll_before_tls_reply: Option<Arc<AtomicBool>>,
}

#[derive(Debug)]
pub(super) struct ControlQueueFull;

impl std::fmt::Display for ControlQueueFull {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("WinHTTP control output queue full")
    }
}

impl std::error::Error for ControlQueueFull {}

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

fn is_socket_timeout(error: &io::Error) -> bool {
    // All transport sockets are blocking. On Unix an expired socket wait can
    // report WouldBlock. TimedOut also covers TcpStream::connect_timeout.
    matches!(
        error.kind(),
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
    )
}

fn exchange_error(error: io::Error, websocket_upgrade: bool) -> (u32, String) {
    let code = if error
        .get_ref()
        .is_some_and(|inner| inner.is::<TlsFailure>())
    {
        ERROR_WINHTTP_SECURE_FAILURE
    } else if websocket_upgrade && is_socket_timeout(&error) {
        ERROR_WINHTTP_TIMEOUT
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

pub(super) fn is_deadline_expiry(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::TimedOut && error.raw_os_error().is_none()
}

pub(super) fn lock_until<T>(
    lock: &Mutex<T>,
    deadline: Option<Instant>,
) -> io::Result<MutexGuard<'_, T>> {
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

#[cfg(windows)]
fn socket_readable(socket: &TcpStream, wait: Duration) -> io::Result<bool> {
    use std::os::windows::io::AsRawSocket;

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsock2/ns-winsock2-wsapollfd
    #[repr(C)]
    struct WsaPollFd {
        fd: usize,
        events: i16,
        revents: i16,
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsock2/nf-winsock2-wsapoll
    #[link(name = "ws2_32")]
    unsafe extern "system" {
        fn WSAPoll(fds: *mut WsaPollFd, count: u32, timeout_ms: i32) -> i32;
        fn WSAGetLastError() -> i32;
    }

    let mut fd = WsaPollFd {
        fd: socket.as_raw_socket() as usize,
        events: 0x0100, // POLLRDNORM
        revents: 0,
    };
    // A positive fractional millisecond needs a blocking wait. The caller
    // bounds wait by READ_CANCEL_INTERVAL, so the rounded value fits in i32.
    let timeout_ms = wait.as_nanos().div_ceil(1_000_000) as i32;
    // SAFETY: fd is a writable WSAPOLLFD, and socket remains open for the call.
    let result = unsafe { WSAPoll(&mut fd, 1, timeout_ms) };
    if result < 0 {
        // SAFETY: This reads the calling thread's error from the failed WSAPoll.
        return Err(io::Error::from_raw_os_error(unsafe { WSAGetLastError() }));
    }
    // A hangup or socket error also makes recv ready to report EOF or failure.
    Ok(result != 0)
}

fn read_cancellable(
    mut socket: &TcpStream,
    dst: &mut [u8],
    deadline: Option<Instant>,
    shutdown: &AtomicBool,
) -> io::Result<usize> {
    loop {
        if shutdown.load(Ordering::Acquire) {
            return Err(io::ErrorKind::ConnectionAborted.into());
        }
        let wait = deadline
            .map(remaining)
            .transpose()?
            .map_or(READ_CANCEL_INTERVAL, |wait| wait.min(READ_CANCEL_INTERVAL));

        #[cfg(windows)]
        {
            // A blocking recv may miss a shutdown wakeup, and a timed-out recv
            // can leave the Windows socket in an indeterminate state.
            if socket_readable(socket, wait)? && !shutdown.load(Ordering::Acquire) {
                return socket.read(dst);
            }
        }
        #[cfg(not(windows))]
        {
            socket.set_read_timeout(Some(wait))?;
            match socket.read(dst) {
                // SO_RCVTIMEO expires with WouldBlock. TimedOut can indicate
                // that TCP has lost the connection and must reach the caller.
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => continue,
                result => return result,
            }
        }
    }
}

impl Transport {
    fn connect(
        host: &str,
        port: u16,
        timeouts: &WinHttpTimeouts,
        trust: Option<(Tls13TrustStore, X509VerifyOptions)>,
        cancellation: Option<&UpgradeCancellation>,
    ) -> io::Result<Self> {
        let socket = connect_loopback_stream(host, port, timeouts, cancellation)?;
        let shutdown = Arc::new(AtomicBool::new(false));
        if let Some(cancel) = cancellation {
            cancel.register(&socket, Arc::clone(&shutdown))?;
        }
        let receive_timeout = socket.read_timeout()?;
        let mut reader = ReadState::default();
        let tls = if let Some((trust_store, verify_options)) = trust {
            let mut cfg = Tls13ClientConfig::new(host);
            cfg.trust_store = trust_store;
            cfg.verify_options = verify_options;
            cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
            let mut tls = Box::new(Tls13Client::new(cfg));
            (&socket).write_all(&tls.build_client_hello().map_err(tls_error)?)?;
            let mut buf = [0; 8192];
            while tls.state() != Tls13ClientState::Connected {
                let n = if cancellation.is_some() {
                    let deadline = receive_timeout.map(|wait| Instant::now() + wait);
                    read_cancellable(&socket, &mut buf, deadline, &shutdown)?
                } else {
                    (&socket).read(&mut buf)?
                };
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
            receive_timeout,
            send_timeout: socket.write_timeout()?,
            secure: tls.is_some(),
            websocket_upgrade: cancellation.is_some(),
            shutdown,
            #[cfg(test)]
            expire_poll_before_tls_reply: None,
            socket,
            reader: Mutex::new(reader),
            tls: Mutex::new(tls),
            writer: Mutex::new(()),
            pending_control: Mutex::default(),
        })
    }

    pub(super) fn read(&self, dst: &mut [u8]) -> io::Result<usize> {
        self.read_data(Some(dst), None, None)
    }

    pub(super) fn poll_websocket_read(
        &self,
        dst: &mut [u8],
        poll: Instant,
        operation: Option<Instant>,
    ) -> io::Result<usize> {
        self.read_data(Some(dst), Some(poll), operation)
    }

    fn read_data(
        &self,
        mut dst: Option<&mut [u8]>,
        poll_deadline: Option<Instant>,
        reply_deadline: Option<Instant>,
    ) -> io::Result<usize> {
        if dst.as_ref().is_some_and(|dst| dst.is_empty()) {
            return Ok(0);
        }
        let mut reader = lock_until(&self.reader, poll_deadline)?;
        loop {
            if let Some(dst) = dst.as_deref_mut() {
                let n = reader.pending.read(dst)?;
                if n > 0 {
                    return Ok(n);
                }
            }
            if reader.tls_end.is_some() {
                return Ok(0);
            }
            if let Some(deadline) = poll_deadline {
                remaining(deadline)?;
            }
            if reader.encrypted.is_empty() {
                // The socket read holds neither the TLS nor the writer lock.
                if !self.secure {
                    return self
                        .read_socket(dst.expect("plain read needs a buffer"), poll_deadline);
                }
                let mut buf = [0; 8192];
                let n = self.read_socket(&mut buf, poll_deadline)?;
                if n == 0 {
                    reader.tls_end = Some(TlsReadEnd::SocketEof);
                    return Ok(0);
                }
                reader.encrypted.extend_from_slice(&buf[..n]);
            }
            let mut tls_state = lock_until(&self.tls, poll_deadline)?;
            let tls = tls_state
                .as_mut()
                .expect("secure transport owns its TLS client");
            // The first HTTP response read may also contain WebSocket frames
            // and the peer's TLS close_notify.
            let output = if self.websocket_upgrade {
                tls.process_winhttp_websocket_bytes(&reader.encrypted)
            } else {
                tls.process_incoming_bytes(&reader.encrypted)
            };
            let out = match output {
                Ok(out) => out,
                Err(error) => {
                    let _ = self.shutdown();
                    return Err(tls_error(error));
                }
            };
            #[cfg(test)]
            if !out.outbound_records.is_empty() {
                if let Some(expired) = &self.expire_poll_before_tls_reply {
                    let poll = poll_deadline.expect("test must use a read poll");
                    while let Ok(wait) = remaining(poll) {
                        std::thread::park_timeout(wait);
                    }
                    expired.store(true, Ordering::Relaxed);
                }
            }
            // A committed TLS reply can outlive the poll slice. Use the receive
            // operation budget to start handling it.
            self.write_control_ordered(tls_state, out.outbound_records, reply_deadline)?;
            reader.encrypted.clear();
            if out.close_notify_received {
                reader.tls_end = Some(TlsReadEnd::CloseNotify);
            }
            // A close-only drain leaves previously buffered plaintext in place.
            if dst.is_some() {
                reader.pending = Cursor::new(out.app_data);
            }
        }
    }

    fn read_socket(&self, dst: &mut [u8], deadline: Option<Instant>) -> io::Result<usize> {
        if !self.websocket_upgrade {
            let timeout = match deadline {
                Some(deadline) => Some(remaining(deadline)?),
                None => self.receive_timeout,
            };
            self.socket.set_read_timeout(timeout)?;
            return (&self.socket).read(dst);
        }

        let deadline = deadline.or_else(|| self.receive_timeout.map(|wait| Instant::now() + wait));
        #[cfg(test)]
        if let Some(hook) = BEFORE_SOCKET_READ.with_borrow_mut(Option::take) {
            hook()?;
        }
        read_cancellable(&self.socket, dst, deadline, &self.shutdown)
    }

    pub(super) fn write_all(&self, data: &[u8]) -> io::Result<()> {
        self.write_until(data, None)
    }

    pub(super) fn write_until(&self, data: &[u8], deadline: Option<Instant>) -> io::Result<()> {
        let mut tls_state = lock_until(&self.tls, deadline)?;
        let encoded;
        let wire = if let Some(tls) = tls_state.as_mut() {
            encoded = tls.encrypt_app_data(data).map_err(tls_error)?;
            &encoded
        } else {
            data
        };
        self.write_ordered(tls_state, wire, deadline)
    }

    pub(super) fn write_control(&self, data: Vec<u8>, deadline: Option<Instant>) -> io::Result<()> {
        let mut tls_state = lock_until(&self.tls, deadline)?;
        let wire = match tls_state.as_mut() {
            Some(tls) => tls.encrypt_app_data(&data).map_err(tls_error)?,
            None => data,
        };
        self.write_control_ordered(tls_state, wire, deadline)
    }

    fn write_control_ordered(
        &self,
        tls_state: MutexGuard<'_, Option<Box<Tls13Client>>>,
        wire: Vec<u8>,
        deadline: Option<Instant>,
    ) -> io::Result<()> {
        if wire.is_empty() {
            return Ok(());
        }
        let mut pending = self
            .pending_control
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.is_shutdown() {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        if deadline.is_some_and(|deadline| deadline <= Instant::now()) {
            let _ = self.shutdown();
            pending.clear();
            return Err(io::ErrorKind::TimedOut.into());
        }
        let writer = match self.writer.try_lock() {
            Ok(writer) => writer,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => {
                let pending_bytes: usize = pending.iter().map(|reply| reply.wire.len()).sum();
                if pending.len() == MAX_PENDING_CONTROL_WRITES
                    || wire.len() > MAX_PENDING_CONTROL_BYTES - pending_bytes
                {
                    let _ = self.shutdown();
                    pending.clear();
                    return Err(io::Error::other(ControlQueueFull));
                }
                // A deferred reply can outlive the read that queued it, so start
                // its own send budget at enqueue time.
                pending.push_back(ControlWrite {
                    wire,
                    deadline: self.bounded_send_deadline(),
                });
                return Ok(());
            }
        };
        drop(pending);
        drop(tls_state);
        self.write_and_drain(writer, &wire, deadline)
    }

    fn write_ordered(
        &self,
        tls_state: MutexGuard<'_, Option<Box<Tls13Client>>>,
        wire: &[u8],
        deadline: Option<Instant>,
    ) -> io::Result<()> {
        if wire.is_empty() {
            return Ok(());
        }
        // Acquire the wire before unlocking TLS so committed records stay in order.
        // Release TLS before writing so an independent read can decrypt data.
        let writer = lock_until(&self.writer, deadline).inspect_err(|_| {
            let _ = self.shutdown();
        })?;
        drop(tls_state);
        self.write_and_drain(writer, wire, deadline)
    }

    fn write_and_drain(
        &self,
        writer: MutexGuard<'_, ()>,
        wire: &[u8],
        deadline: Option<Instant>,
    ) -> io::Result<()> {
        let mut result = self.write_wire(wire, deadline);
        loop {
            let mut pending = self
                .pending_control
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if result.is_err() {
                let _ = self.shutdown();
                pending.clear();
            }
            let Some(reply) = pending.pop_front() else {
                // A producer must hold the queue lock while testing the writer.
                // Release the writer before unlocking the queue so no reply is stranded.
                drop(writer);
                return result;
            };
            drop(pending);
            let reply_deadline =
                deadline.map_or(reply.deadline, |writer| writer.min(reply.deadline));
            result = self.write_wire(&reply.wire, Some(reply_deadline));
        }
    }

    fn write_wire(&self, mut wire: &[u8], deadline: Option<Instant>) -> io::Result<()> {
        #[cfg(test)]
        if let Some(hook) = BEFORE_WIRE_WRITE.with_borrow_mut(Option::take) {
            hook();
        }
        if self.is_shutdown() {
            return Err(io::ErrorKind::BrokenPipe.into());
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
        self.shutdown.store(true, Ordering::Release);
        self.socket.shutdown(Shutdown::Both)
    }

    pub(super) fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    pub(super) fn receive_timeout(&self) -> Option<Duration> {
        self.receive_timeout
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpsettimeouts
    pub(super) fn bounded_send_deadline(&self) -> Instant {
        // Use the default request send timeout for bounded writes on an unlimited request.
        let timeout = self
            .send_timeout
            .unwrap_or_else(|| Duration::from_millis(WinHttpTimeouts::default().send_ms as u64));
        Instant::now() + timeout
    }

    pub(super) fn finish_tls(&self) -> io::Result<()> {
        self.finish_tls_until(None)
    }

    pub(super) fn finish_websocket_tls(&self) -> io::Result<()> {
        if !self.secure {
            return Ok(());
        }
        // Decode the peer's alert while the TLS client can still accept records.
        // Peers can omit the alert after the WebSocket close handshake.
        let deadline = Some(Instant::now() + WEBSOCKET_TLS_CLOSE_GRACE);
        loop {
            match self.read_data(None, deadline, deadline) {
                Ok(_) => break,
                Err(error) if error.kind() == io::ErrorKind::Interrupted && !self.is_shutdown() => {
                    continue;
                }
                Err(error) if is_deadline_expiry(&error) && !self.is_shutdown() => break,
                Err(error) => return Err(error),
            }
        }
        self.finish_tls_until(Some(self.bounded_send_deadline()))
    }

    pub(super) fn finish_tls_until(&self, deadline: Option<Instant>) -> io::Result<()> {
        let mut tls_state = lock_until(&self.tls, deadline)?;
        if let Some(tls) = tls_state.as_mut() {
            if tls.state() == Tls13ClientState::Connected {
                let wire = tls.build_close_notify().map_err(tls_error)?;
                return self.write_ordered(tls_state, &wire, deadline);
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn tls_close_notify_received_for_test(&self) -> bool {
        let reader = lock_until(&self.reader, None).expect("no reader deadline");
        matches!(reader.tls_end, Some(TlsReadEnd::CloseNotify))
    }

    #[cfg(test)]
    pub(super) fn tls_socket_eof_received_for_test(&self) -> bool {
        let reader = lock_until(&self.reader, None).expect("no reader deadline");
        matches!(reader.tls_end, Some(TlsReadEnd::SocketEof))
    }

    #[cfg(test)]
    pub(super) fn buffer_tls_records_for_test(
        &self,
        count: usize,
        timeout: Duration,
    ) -> io::Result<()> {
        assert!(self.secure);
        let mut reader = lock_until(&self.reader, None)?;
        assert!(reader.encrypted.is_empty());
        let mut records = vec![0; count];
        self.socket.set_read_timeout(Some(timeout))?;
        (&self.socket).read_exact(&mut records)?;
        reader.encrypted = records;
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn hold_writer_for_test(&self) -> impl Drop + '_ {
        lock_until(&self.writer, None).expect("no writer deadline")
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
    cancellation: Option<&UpgradeCancellation>,
) -> io::Result<TcpStream> {
    if let Some(cancel) = cancellation {
        cancel.check_active()?;
    }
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
            if let Some(cancel) = cancellation {
                cancel.check_active()?;
            }
            TcpStream::connect_timeout(
                &SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), server_port),
                connect_timeout,
            )
            .map_err(|fallback| {
                // Both loopback addresses failed. Preserve an expired wait.
                if cancellation.is_some() && is_socket_timeout(&e) {
                    e
                } else {
                    fallback
                }
            })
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

    let mut header_lines = request_header_fields(&req.headers, send_headers)?;
    let upgrade = if req.upgrade {
        // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-3
        if server_name.trim() != server_name
            || server_name.chars().any(char::is_control)
            || !path.starts_with('/')
            || path.bytes().any(|b| b <= b' ' || matches!(b, b'#' | 0x7f))
            || user_agent.is_some_and(|ua| !valid_field_value(ua))
        {
            return Err(invalid_upgrade_request());
        }
        Some(upgrade_headers(&mut header_lines)?)
    } else {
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
        if upgrade.is_some() && !valid_upgrade_authority(&host_header) {
            return Err(invalid_upgrade_request());
        }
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

fn response_limit_error() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "response exceeded size cap")
}

fn parse_http11_response<R: BufRead>(
    reader: &mut R,
    response_budget: Option<u64>,
    head_request: bool,
) -> io::Result<HttpResponseData> {
    let head_budget =
        response_budget.map_or(MAX_HEADER_BYTES, |budget| budget.min(MAX_HEADER_BYTES));
    let mut heads = reader.by_ref().take(head_budget);
    let mut response = loop {
        let head = parse_http11_head(&mut heads)?;
        // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-15.2
        if head.status_code == 101 || !(100..200).contains(&head.status_code) {
            break head;
        }
    };
    // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-6.3
    if head_request || matches!(response.status_code, 101 | 204 | 304) {
        return Ok(response);
    }

    let remaining = response_budget.map(|budget| budget - (head_budget - heads.limit()));
    // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-6.3
    let mut transfer_encodings = response
        .headers
        .iter()
        .rev()
        .filter(|(name, _)| name.eq_ignore_ascii_case("transfer-encoding"))
        .peekable();
    let mut content_lengths = response
        .headers
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .map(|(_, value)| value.as_str());
    let length = if transfer_encodings.peek().is_some() {
        if content_lengths.next().is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "response combines transfer encoding and content length",
            ));
        }
        None
    } else {
        agreed_content_length(content_lengths)?
    };
    // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-5.6.1.2
    let chunked = transfer_encodings
        .flat_map(|(_, value)| value.rsplit(','))
        .map(trim_ows)
        .find(|coding| !coding.is_empty())
        .is_some_and(|coding| coding.eq_ignore_ascii_case("chunked"));
    response.body = if chunked {
        read_chunked_body(reader, remaining)?
    } else if let Some(len) = length {
        if len > MAX_BODY_BYTES || remaining.is_some_and(|budget| len as u64 > budget) {
            return Err(response_limit_error());
        }
        let mut buf = Vec::with_capacity(len.min(64 * 1024));
        reader.by_ref().take(len as u64).read_to_end(&mut buf)?;
        if buf.len() != len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated HTTP response body",
            ));
        }
        buf
    } else {
        let mut buf = Vec::new();
        let limit = remaining.unwrap_or(MAX_BODY_BYTES as u64);
        reader.by_ref().take(limit).read_to_end(&mut buf)?;
        if remaining.is_some() && buf.len() as u64 == limit && !reader.fill_buf()?.is_empty() {
            return Err(response_limit_error());
        }
        buf
    };
    Ok(response)
}

pub(super) fn agreed_content_length<'a>(
    fields: impl IntoIterator<Item = &'a str>,
) -> io::Result<Option<usize>> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid response content length",
        )
    };
    let mut length = None;
    for value in fields
        .into_iter()
        .flat_map(|value| value.split(','))
        .map(trim_ows)
    {
        if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(invalid());
        }
        let parsed = value.parse::<usize>().map_err(|_| invalid())?;
        if length
            .replace(parsed)
            .is_some_and(|previous| previous != parsed)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "conflicting response content lengths",
            ));
        }
    }
    Ok(length)
}

fn parse_http11_head<R: BufRead>(head: &mut io::Take<R>) -> io::Result<HttpResponseData> {
    // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-8
    let mut status_line = Vec::new();
    head.read_until(b'\n', &mut status_line)?;
    let trimmed_status = status_line
        .strip_suffix(b"\r\n")
        .or_else(|| status_line.strip_suffix(b"\n"))
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "unterminated HTTP status line")
        })?;
    let mut parts = trimmed_status.splitn(3, |&byte| byte == b' ');
    let version = response_utf8(parts.next().unwrap_or(b"HTTP/1.1"))?.to_owned();
    let status_code = parts
        .next()
        .and_then(|code| std::str::from_utf8(code).ok()?.parse::<u32>().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad status code"))?;
    let switching = status_code == 101;
    let preserve_octets = (100..200).contains(&status_code);
    let status_text = response_text(parts.next().unwrap_or_default(), preserve_octets).into_owned();

    let mut headers = Vec::new();
    let mut line = Vec::new();
    loop {
        line.clear();
        head.read_until(b'\n', &mut line)?;
        if head.limit() == 0 && !matches!(line.as_slice(), b"\r\n" | b"\n") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HTTP response head too large",
            ));
        }
        let trimmed = line
            .strip_suffix(b"\r\n")
            .or_else(|| {
                if switching {
                    None
                } else {
                    line.strip_suffix(b"\n")
                }
            })
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unterminated HTTP response head",
                )
            })?;
        if trimmed.is_empty() {
            break;
        }
        let mut fields = trimmed.splitn(2, |&byte| byte == b':');
        if let (Some(k), Some(v)) = (fields.next(), fields.next()) {
            let k = if preserve_octets {
                response_text(k, true)
            } else {
                Cow::Borrowed(response_utf8(k)?)
            };
            let v = response_text(v, preserve_octets);
            if switching && (!is_token(&k) || !valid_field_value(&v)) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid upgrade response field",
                ));
            }
            let key = k.trim().to_owned();
            let val = trim_ows(&v).to_owned();
            headers.push((key, val));
        } else if switching {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid upgrade response field",
            ));
        } else if !preserve_octets {
            response_utf8(trimmed)?;
        }
    }

    if switching {
        if !status_line.starts_with(b"HTTP/1.1 101 ")
            && status_line.as_slice() != b"HTTP/1.1 101\r\n"
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid upgrade status line",
            ));
        }
        if !status_line.ends_with(b"\r\n") || !valid_field_value(&status_text) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid upgrade status line",
            ));
        }
    }

    Ok(HttpResponseData {
        version,
        status_code,
        status_text,
        headers,
        body: Vec::new(),
        read_pos: 0,
    })
}

fn response_utf8(bytes: &[u8]) -> io::Result<&str> {
    std::str::from_utf8(bytes).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

fn response_text(bytes: &[u8], preserve_octets: bool) -> Cow<'_, str> {
    // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-5.5
    // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-4
    // Map opaque octets reversibly to U+00xx for WinHTTP's UTF-16 queries.
    match std::str::from_utf8(bytes) {
        Ok(text) if !preserve_octets || text.is_ascii() => Cow::Borrowed(text),
        _ => Cow::Owned(bytes.iter().copied().map(char::from).collect()),
    }
}

pub(super) fn check_new_request_headers(
    stored: &[(u32, String)],
    flags: u32,
    raw: &str,
) -> Result<(), (u32, String)> {
    if flags & WINHTTP_ADDREQ_FLAG_ADD_IF_NEW == 0 {
        return validate_request_headers(raw);
    }
    let mut fields = request_header_fields(stored, None)?;
    apply_request_header_block(&mut fields, flags, raw, true)
}

pub(super) fn validate_request_headers(raw: &str) -> Result<(), (u32, String)> {
    request_header_lines(raw).try_for_each(|field| field.map(|_| ()))
}

fn request_header_fields(
    stored: &[(u32, String)],
    send: Option<&str>,
) -> Result<Vec<(String, String)>, (u32, String)> {
    let mut fields = Vec::new();
    for (flags, raw) in stored
        .iter()
        .map(|(flags, raw)| (*flags, raw.as_str()))
        .chain(send.map(|raw| (0, raw)))
    {
        // Stored ADD_IF_NEW blocks have already passed the duplicate check.
        apply_request_header_block(&mut fields, flags, raw, false)?;
    }
    Ok(fields)
}

fn request_header_lines(raw: &str) -> impl Iterator<Item = Result<(&str, &str), (u32, String)>> {
    // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-5.1
    // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-5.5
    raw.lines().filter(|line| !line.is_empty()).map(|line| {
        let invalid = || {
            (
                ERROR_INVALID_PARAMETER,
                "invalid request header field".into(),
            )
        };
        let (name, value) = line.split_once(':').ok_or_else(invalid)?;
        let value = trim_ows(value);
        if !is_token(name) || !valid_field_value(value) {
            return Err(invalid());
        }
        Ok((name, value))
    })
}

fn apply_request_header_block(
    fields: &mut Vec<(String, String)>,
    flags: u32,
    raw: &str,
    check_new: bool,
) -> Result<(), (u32, String)> {
    request_header_lines(raw).try_for_each(|field| {
        let (name, value) = field?;
        apply_request_header(fields, flags, name, value, check_new)
    })
}

fn apply_request_header(
    fields: &mut Vec<(String, String)>,
    flags: u32,
    name: &str,
    value: &str,
    check_new: bool,
) -> Result<(), (u32, String)> {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpaddrequestheaders
    let same_name = |(field, _): &(String, String)| name.eq_ignore_ascii_case(field);
    if flags & WINHTTP_ADDREQ_FLAG_ADD_IF_NEW != 0 {
        if check_new && fields.iter().any(same_name) {
            // Microsoft does not specify the duplicate error. Use ERROR_INVALID_PARAMETER.
            return Err((
                ERROR_INVALID_PARAMETER,
                "request header already exists".into(),
            ));
        }
    } else if flags & WINHTTP_ADDREQ_FLAG_REPLACE != 0 {
        let previous_count = fields.len();
        fields.retain(|field| !same_name(field));
        if value.is_empty()
            || (previous_count == fields.len() && flags & WINHTTP_ADDREQ_FLAG_ADD == 0)
        {
            return Ok(());
        }
    } else {
        let separator = match flags
            & (WINHTTP_ADDREQ_FLAG_COALESCE_WITH_COMMA
                | WINHTTP_ADDREQ_FLAG_COALESCE_WITH_SEMICOLON)
        {
            0 => None,
            WINHTTP_ADDREQ_FLAG_COALESCE_WITH_COMMA => Some(", "),
            _ => Some("; "),
        };
        if let Some((separator, (_, current))) = separator.and_then(|separator| {
            fields
                .iter_mut()
                .find(|field| same_name(field))
                .map(|field| (separator, field))
        }) {
            current.push_str(separator);
            current.push_str(value);
            return Ok(());
        }
    }
    fields.push((name.to_owned(), value.to_owned()));
    Ok(())
}

// Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-7.1
#[derive(Clone, Copy, Default)]
enum ChunkSize {
    #[default]
    Start,
    Digits(usize),
    Whitespace(usize),
    Extension(usize),
    Invalid,
}

impl ChunkSize {
    fn push(&mut self, data: &[u8]) {
        for &byte in data {
            let space = byte.is_ascii() && char::from(byte).is_whitespace();
            *self = match *self {
                Self::Start if space => Self::Start,
                Self::Digits(size) | Self::Whitespace(size) if byte == b';' => {
                    Self::Extension(size)
                }
                Self::Digits(size) | Self::Whitespace(size) if space => Self::Whitespace(size),
                Self::Start | Self::Digits(_) => {
                    let previous = match *self {
                        Self::Digits(size) => size,
                        _ => 0,
                    };
                    let next = char::from(byte)
                        .to_digit(16)
                        .and_then(|digit| previous.checked_mul(16)?.checked_add(digit as usize));
                    next.map_or(Self::Invalid, Self::Digits)
                }
                Self::Extension(_) | Self::Invalid => return,
                Self::Whitespace(_) => Self::Invalid,
            };
        }
    }

    fn value(self) -> io::Result<usize> {
        match self {
            Self::Digits(size) | Self::Whitespace(size) | Self::Extension(size) => Ok(size),
            _ => Err(io::Error::new(io::ErrorKind::InvalidData, "bad chunk size")),
        }
    }
}

struct ChunkLine {
    len: usize,
    blank: bool,
    ends_with_crlf: bool,
}

fn read_chunk_line<R: BufRead>(
    reader: &mut R,
    mut size: Option<&mut ChunkSize>,
) -> io::Result<ChunkLine> {
    let mut len = 0usize;
    let mut blank = true;
    let mut tail = [0; 2];
    loop {
        let buf = match reader.fill_buf() {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        let newline = buf.iter().position(|&byte| byte == b'\n');
        let data = &buf[..newline.map_or(buf.len(), |index| index + 1)];
        tail = match *data {
            [] => break,
            [byte] => [tail[1], byte],
            [.., previous, last] => [previous, last],
        };
        if let Some(size) = size.as_deref_mut() {
            size.push(data);
        }
        let count = data.len();
        len = len.saturating_add(count);
        if len > MAX_CHUNK_LINE_BYTES {
            return Err(response_limit_error());
        }
        blank &= data.iter().all(|byte| matches!(byte, b'\r' | b'\n'));
        reader.consume(count);
        if newline.is_some() {
            break;
        }
    }
    Ok(ChunkLine {
        len,
        blank,
        ends_with_crlf: tail == *b"\r\n",
    })
}

fn read_chunked_body<R: BufRead>(reader: &mut R, budget: Option<u64>) -> io::Result<Vec<u8>> {
    let mut reader = reader.take(budget.unwrap_or(u64::MAX));
    let mut out = Vec::new();
    loop {
        let mut size = ChunkSize::default();
        let size_line = read_chunk_line(&mut reader, Some(&mut size))?;
        if budget.is_some() && !size_line.ends_with_crlf {
            return Err(incomplete_chunked_response(reader.limit()));
        }
        if size_line.len == 0 {
            break;
        }
        let chunk_size = size.value()?;
        if chunk_size == 0 {
            loop {
                let trailer = read_chunk_line(&mut reader, None)?;
                if budget.is_some() && !trailer.ends_with_crlf {
                    return Err(incomplete_chunked_response(reader.limit()));
                }
                if trailer.blank {
                    break;
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_size) > MAX_BODY_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "chunked body too large",
            ));
        }
        if budget.is_some() && (chunk_size as u64).saturating_add(2) > reader.limit() {
            return Err(response_limit_error());
        }
        let start = out.len();
        reader
            .by_ref()
            .take(chunk_size as u64)
            .read_to_end(&mut out)?;
        if out.len().saturating_sub(start) != chunk_size {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated HTTP chunked body",
            ));
        }
        let crlf = read_chunk_line(&mut reader, None)?;
        if budget.is_some() && !(crlf.len == 2 && crlf.ends_with_crlf) {
            return Err(incomplete_chunked_response(reader.limit()));
        }
    }
    Ok(out)
}

fn incomplete_chunked_response(remaining: u64) -> io::Error {
    if remaining == 0 {
        response_limit_error()
    } else {
        io::Error::new(io::ErrorKind::InvalidData, "incomplete chunked response")
    }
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

// Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-5.6.3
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

fn valid_upgrade_authority(value: &str) -> bool {
    // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-7.2
    // Spec: https://www.rfc-editor.org/rfc/rfc3986.html#section-3.2.2
    // Spec: https://www.rfc-editor.org/rfc/rfc3986.html#section-3.2.3
    let valid_port = |port: &str| port.bytes().all(|byte| byte.is_ascii_digit());
    if let Some(literal) = value.strip_prefix('[') {
        let Some((address, suffix)) = literal.split_once(']') else {
            return false;
        };
        return (address.parse::<Ipv6Addr>().is_ok() || is_ipvfuture(address))
            && (suffix.is_empty() || suffix.strip_prefix(':').is_some_and(valid_port));
    }

    let (name, port) = value.split_once(':').unwrap_or((value, ""));
    if name.is_empty() || !valid_port(port) {
        return false;
    }
    let mut name = name.as_bytes();
    while let Some((&byte, rest)) = name.split_first() {
        if byte == b'%'
            && rest
                .get(..2)
                .is_some_and(|escape| escape.iter().all(u8::is_ascii_hexdigit))
        {
            name = &rest[2..];
        } else if reg_name_byte(byte) {
            name = rest;
        } else {
            return false;
        }
    }
    true
}

fn reg_name_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || b"-._~!$&'()*+,;=".contains(&byte)
}

fn is_ipvfuture(address: &str) -> bool {
    let Some((version, address)) = address
        .strip_prefix(['v', 'V'])
        .and_then(|literal| literal.split_once('.'))
    else {
        return false;
    };
    !version.is_empty()
        && version.bytes().all(|byte| byte.is_ascii_hexdigit())
        && !address.is_empty()
        && address
            .bytes()
            .all(|byte| byte == b':' || reg_name_byte(byte))
}

fn upgrade_headers(fields: &mut Vec<(String, String)>) -> Result<UpgradeHeaders, (u32, String)> {
    let mut offered = Vec::new();
    let mut host_seen = false;
    for (name, value) in fields.iter() {
        if !valid_field_value(value) {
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
                // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-4.1
                for protocol in value.split(',').map(trim_ows) {
                    if !is_token(protocol) {
                        return Err((
                            ERROR_INVALID_PARAMETER,
                            "invalid WebSocket subprotocol token".into(),
                        ));
                    }
                    if offered.iter().any(|p| p == protocol) {
                        return Err((
                            ERROR_INVALID_PARAMETER,
                            "duplicate WebSocket subprotocol token".into(),
                        ));
                    }
                    offered.push(protocol.to_owned());
                }
            }
            "host" => {
                if host_seen || !valid_upgrade_authority(value) {
                    return Err(invalid_upgrade_request());
                }
                host_seen = true;
            }
            _ => {}
        }
    }
    fields.retain(|(name, _)| !name.eq_ignore_ascii_case("Sec-WebSocket-Protocol"));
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
    trust: Option<(Tls13TrustStore, X509VerifyOptions)>,
    cancellation: Option<&UpgradeCancellation>,
) -> Result<HttpExchange, (u32, String)> {
    // A refused upgrade can be retried after its entire body has been read.
    // Reject oversized or incomplete bodies so a truncated buffer cannot permit a retry.
    let response_budget =
        (trust.is_some() || request.metadata.upgrade).then_some(MAX_BODY_BYTES as u64);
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
    let websocket_upgrade = upgrade.is_some();
    let map_error = |error| exchange_error(error, websocket_upgrade);
    let mut transport = Transport::connect(
        &request.server_name,
        request.server_port,
        &request.metadata.timeouts,
        trust,
        cancellation,
    )
    .map_err(map_error)?;
    transport.write_all(&wire).map_err(map_error)?;

    let mut reader = BufReader::new(&transport);
    let response = parse_http11_response(
        &mut reader,
        response_budget,
        request.metadata.verb == "HEAD",
    )
    .map_err(map_error)?;
    // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-9.8
    // A successful HTTP parse observes EOF only for a close-delimited body.
    // Its TLS transport must have received close_notify to prove completeness.
    if matches!(
        transport
            .reader
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tls_end,
        Some(TlsReadEnd::SocketEof)
    ) {
        return Err(map_error(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "close-delimited TLS response ended without close_notify",
        )));
    }
    // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-8.6
    // Spec: https://www.rfc-editor.org/rfc/rfc9112.html#section-6.1
    let switching_framing = response.headers.iter().any(|(name, _)| {
        name.eq_ignore_ascii_case("content-length")
            || name.eq_ignore_ascii_case("transfer-encoding")
    });
    let (valid_upgrade, upgrade_rejection) = match upgrade.filter(|_| response.status_code == 101) {
        Some(_) if switching_framing => (false, Some("forbidden framing")),
        Some(upgrade) => {
            let offered: Vec<_> = upgrade.offered.iter().map(String::as_str).collect();
            let valid = crate::websocket::validate_upgrade(
                response.status_code,
                &response.headers,
                &upgrade.key,
                &offered,
            )
            .is_ok();
            (valid, (!valid).then_some("invalid handshake"))
        }
        None => (false, None),
    };
    let upgrade = if valid_upgrade {
        let prefix = reader.buffer().to_vec();
        transport.preserve_prefix(prefix);
        Some(transport)
    } else {
        let _ = transport.finish_tls();
        None
    };
    Ok(HttpExchange {
        response,
        upgrade,
        upgrade_rejection,
    })
}

pub(super) fn parse_http11_response_bytes(
    bytes: &[u8],
    head_request: bool,
) -> io::Result<(u32, usize, usize)> {
    let mut cursor = Cursor::new(bytes);
    let resp = parse_http11_response(&mut cursor, Some(MAX_BODY_BYTES as u64), head_request)?;
    Ok((resp.status_code, resp.headers.len(), resp.body.len()))
}

#[cfg(test)]
mod tests;
