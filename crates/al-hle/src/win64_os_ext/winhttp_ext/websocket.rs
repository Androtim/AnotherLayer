//! Synchronous WinHTTP WebSocket entry points.

use super::{
    transport::{is_deadline_expiry, lock_until, ControlQueueFull},
    *,
};
use crate::websocket::{DataKind, Decoder, Encoder, Error as ProtocolError, Frame, MAX_FRAME_LEN};
use std::io;
use std::sync::atomic::AtomicUsize;
use std::sync::{MutexGuard, TryLockError};
use std::time::{Duration, Instant};

// Spec: https://learn.microsoft.com/en-us/windows/win32/winhttp/option-flags
// Numeric option and handle IDs are ABI assumptions pending a native probe.
pub(super) const WINHTTP_OPTION_WEB_SOCKET_CLOSE_TIMEOUT: u32 = 115;
const WINHTTP_OPTION_CONTEXT_VALUE: u32 = 45;
const WINHTTP_TYPE_WEB_SOCKET: u32 = 4;
const DEFAULT_CLOSE_TIMEOUT_MS: u32 = 10_000;

// Spec: https://learn.microsoft.com/en-us/windows/win32/winhttp/error-messages
const ERROR_WINHTTP_OPERATION_CANCELLED: u32 = 12017;
const ERROR_WINHTTP_CONNECTION_ERROR: u32 = 12030;
const ERROR_WINHTTP_INVALID_SERVER_RESPONSE: u32 = 12152;
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/system-error-codes--4000-5999-
const ERROR_INVALID_OPERATION: u32 = 4317;

const OPEN: u32 = 0;
const CLOSING: u32 = 1;
const CLOSED: u32 = 2;
const RELEASED: u32 = 3;
const FAILED: u32 = 4;
// Bound how long an active receive keeps decoder ownership after Close starts.
const READ_SLICE: Duration = Duration::from_millis(20);

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/ne-winhttp-winhttp_web_socket_buffer_type
const BINARY_MESSAGE: u32 = 0;
const BINARY_FRAGMENT: u32 = 1;
const UTF8_MESSAGE: u32 = 2;
const UTF8_FRAGMENT: u32 = 3;
const CLOSE_BUFFER: u32 = 4;
// Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-7.4.1
const NO_CLOSE_STATUS: u16 = 1005;
const MAX_CLOSE_REASON: usize = 123;

#[derive(Default)]
struct Sender {
    encoder: Encoder,
    closed: bool,
}

struct PendingData {
    payload: Vec<u8>,
    offset: usize,
    kind: DataKind,
    fin: bool,
}

#[derive(Default)]
struct Receiver {
    decoder: Decoder,
    wire: Vec<u8>,
    offset: usize,
    pending: Option<PendingData>,
}

#[derive(Clone)]
struct PeerClose {
    code: u16,
    reason: String,
}

pub(super) struct WebSocket {
    transport: Transport,
    context: AtomicUsize,
    phase: AtomicU32,
    close_timeout: AtomicU32,
    sender: Mutex<Sender>,
    receiver: Mutex<Receiver>,
    peer_close: Mutex<Option<PeerClose>>,
    #[cfg(test)]
    send_observer: Mutex<Option<std::sync::mpsc::Sender<()>>>,
}

impl std::fmt::Debug for WebSocket {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("WebSocket").finish_non_exhaustive()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn try_direction<T>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>, u32> {
    match mutex.try_lock() {
        Ok(guard) => Ok(guard),
        Err(TryLockError::Poisoned(poisoned)) => Ok(poisoned.into_inner()),
        Err(TryLockError::WouldBlock) => Err(ERROR_INVALID_OPERATION),
    }
}

#[cfg(test)]
pub(super) type TestCallOutcome = (u32, Option<(&'static str, &'static str)>);

enum CallFailure {
    Protocol(&'static str),
    ControlQueueFull,
    SendBlocked(&'static str),
    CloseTimeout(&'static str),
}

impl CallFailure {
    fn from_transport(error: &io::Error) -> Option<Self> {
        error
            .get_ref()
            .is_some_and(|cause| cause.is::<ControlQueueFull>())
            .then_some(Self::ControlQueueFull)
    }

    fn note_close_timeout(failure: &mut Option<Self>, code: u32, phase: &'static str) {
        if code == ERROR_WINHTTP_TIMEOUT {
            *failure = Some(Self::CloseTimeout(phase));
        }
    }

    fn field(self, code: u32) -> Option<(&'static str, &'static str)> {
        match (self, code) {
            (Self::Protocol(category), ERROR_WINHTTP_INVALID_SERVER_RESPONSE) => {
                Some(("protocol_failure", category))
            }
            (Self::ControlQueueFull, ERROR_WINHTTP_CONNECTION_ERROR) => {
                Some(("transport_failure", "control_queue_full"))
            }
            (Self::SendBlocked(cause), ERROR_INVALID_OPERATION) => Some(("cause", cause)),
            (Self::CloseTimeout(phase), ERROR_WINHTTP_TIMEOUT) => Some(("phase", phase)),
            _ => None,
        }
    }
}

fn io_code(error: &io::Error) -> u32 {
    match error.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => ERROR_WINHTTP_TIMEOUT,
        _ => ERROR_WINHTTP_CONNECTION_ERROR,
    }
}

fn encode_code(error: ProtocolError) -> u32 {
    match error {
        ProtocolError::RandomUnavailable => 31, // ERROR_GEN_FAILURE
        _ => ERROR_INVALID_PARAMETER,
    }
}

impl WebSocket {
    fn new(transport: Transport, context: usize) -> Self {
        Self {
            transport,
            context: AtomicUsize::new(context),
            phase: AtomicU32::new(OPEN),
            close_timeout: AtomicU32::new(DEFAULT_CLOSE_TIMEOUT_MS),
            sender: Mutex::default(),
            receiver: Mutex::default(),
            peer_close: Mutex::default(),
            #[cfg(test)]
            send_observer: Mutex::default(),
        }
    }

    pub(super) fn set_option(&self, option: u32, bytes: &[u8]) -> Result<(), u32> {
        match option {
            WINHTTP_OPTION_WEB_SOCKET_CLOSE_TIMEOUT => {
                let bytes = bytes.try_into().map_err(|_| ERROR_INVALID_PARAMETER)?;
                self.close_timeout
                    .store(u32::from_le_bytes(bytes), Ordering::Relaxed);
            }
            WINHTTP_OPTION_CONTEXT_VALUE => {
                let bytes = bytes.try_into().map_err(|_| ERROR_INVALID_PARAMETER)?;
                self.context
                    .store(usize::from_le_bytes(bytes), Ordering::Relaxed);
            }
            _ => return Err(ERROR_WINHTTP_INVALID_OPTION),
        }
        Ok(())
    }

    pub(super) fn query_option(&self, option: u32) -> Option<Vec<u8>> {
        Some(match option {
            WINHTTP_OPTION_WEB_SOCKET_CLOSE_TIMEOUT => self
                .close_timeout
                .load(Ordering::Relaxed)
                .to_le_bytes()
                .to_vec(),
            WINHTTP_OPTION_HANDLE_TYPE => WINHTTP_TYPE_WEB_SOCKET.to_le_bytes().to_vec(),
            WINHTTP_OPTION_CONTEXT_VALUE => {
                self.context.load(Ordering::Relaxed).to_le_bytes().to_vec()
            }
            _ => return None,
        })
    }

    #[cfg(test)]
    pub(super) fn tls_close_notify_received_for_test(&self) -> bool {
        self.transport.tls_close_notify_received_for_test()
    }

    #[cfg(test)]
    pub(super) fn tls_socket_eof_received_for_test(&self) -> bool {
        self.transport.tls_socket_eof_received_for_test()
    }

    #[cfg(test)]
    pub(super) fn buffer_tls_records_for_test(
        &self,
        count: usize,
        timeout: Duration,
    ) -> io::Result<()> {
        self.transport.buffer_tls_records_for_test(count, timeout)
    }

    #[cfg(test)]
    pub(super) fn receive_from_transport_for_test(
        transport: Transport,
        finish: bool,
    ) -> Result<(Vec<u8>, u32), u32> {
        let socket = Self::new(transport, 0);
        let mut data = (Vec::new(), 0);
        socket.receive(16, &mut None, |bytes, kind| data = (bytes.to_vec(), kind))?;
        if finish {
            socket.end(true, 1000, &[], &mut None)?;
            assert_eq!(
                lock(&socket.peer_close).as_ref().map(|close| close.code),
                Some(1000)
            );
        }
        Ok(data)
    }

    #[cfg(test)]
    pub(super) fn hold_transport_writer_for_test(&self) -> impl Drop + '_ {
        self.transport.hold_writer_for_test()
    }

    #[cfg(test)]
    pub(super) fn observe_send_for_test(&self) -> std::sync::mpsc::Receiver<()> {
        let (sender, receiver) = std::sync::mpsc::channel();
        *lock(&self.send_observer) = Some(sender);
        receiver
    }

    pub(super) fn release(&self) {
        self.phase.store(RELEASED, Ordering::Release);
        let _ = self.transport.shutdown();
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/winhttp/option-flags#winhttp_option_web_socket_close_timeout
    fn close_deadline(&self) -> Instant {
        Instant::now() + Duration::from_millis(self.close_timeout.load(Ordering::Relaxed).into())
    }

    fn check_phase(&self, expected: u32, active: bool) -> Result<(), u32> {
        Self::check_phase_value(self.phase.load(Ordering::Acquire), expected, active)
    }

    fn check_phase_value(phase: u32, expected: u32, active: bool) -> Result<(), u32> {
        match phase {
            phase if phase == expected => Ok(()),
            CLOSING | CLOSED | RELEASED if active => Err(ERROR_WINHTTP_OPERATION_CANCELLED),
            RELEASED => Err(ERROR_INVALID_HANDLE),
            FAILED if active => Err(ERROR_WINHTTP_CONNECTION_ERROR),
            _ => Err(ERROR_INVALID_OPERATION),
        }
    }

    fn finish(&self, from: u32) {
        let terminal = if from == CLOSING { CLOSED } else { FAILED };
        let _ = self
            .phase
            .compare_exchange(from, terminal, Ordering::AcqRel, Ordering::Acquire);
        let _ = self.transport.shutdown();
    }

    fn finish_write(&self, result: io::Result<()>, phase: u32) -> Result<(), u32> {
        result.map_err(|error| {
            let code = if self.phase.load(Ordering::Acquire) == RELEASED {
                ERROR_WINHTTP_OPERATION_CANCELLED
            } else {
                io_code(&error)
            };
            self.finish(phase);
            code
        })?;
        if self.phase.load(Ordering::Acquire) == RELEASED {
            return Err(ERROR_WINHTTP_OPERATION_CANCELLED);
        }
        Ok(())
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketsend
    fn send(
        &self,
        buffer_type: u32,
        payload: &[u8],
        failure: &mut Option<CallFailure>,
    ) -> Result<(), u32> {
        let (kind, fin) = match buffer_type {
            BINARY_MESSAGE => (DataKind::Binary, true),
            BINARY_FRAGMENT => (DataKind::Binary, false),
            UTF8_MESSAGE => (DataKind::Text, true),
            UTF8_FRAGMENT => (DataKind::Text, false),
            _ => return Err(ERROR_INVALID_PARAMETER),
        };
        let mut sender = try_direction(&self.sender).inspect_err(|_| {
            *failure = Some(CallFailure::SendBlocked("send_busy"));
        })?;
        let phase = self.phase.load(Ordering::Acquire);
        Self::check_phase_value(phase, OPEN, false).inspect_err(|_| {
            if matches!(phase, CLOSING | CLOSED) {
                *failure = Some(CallFailure::SendBlocked("local_close"));
            }
        })?;
        if sender.closed {
            *failure = Some(CallFailure::SendBlocked("local_close"));
            return Err(ERROR_INVALID_OPERATION);
        }
        if lock(&self.peer_close).is_some() {
            *failure = Some(CallFailure::SendBlocked("peer_close"));
            return Err(ERROR_INVALID_OPERATION);
        }
        let wire = sender
            .encoder
            .data(kind, fin, payload)
            .map_err(encode_code)?;
        #[cfg(test)]
        if let Some(observer) = lock(&self.send_observer).take() {
            let _ = observer.send(());
        }
        self.finish_write(self.transport.write_until(&wire, None), OPEN)
    }

    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-7.1.7
    fn report_protocol_failure(
        &self,
        error: ProtocolError,
        deadline: Option<Instant>,
        failure: &mut Option<CallFailure>,
    ) -> u32 {
        let (code, category) = match error {
            ProtocolError::InvalidUtf8 => (1007, "invalid_utf8"),
            ProtocolError::Limit => (1009, "size_limit"),
            _ => (1002, "invalid_frame"),
        };
        *failure = Some(CallFailure::Protocol(category));
        if let Ok(mut sender) = try_direction(&self.sender) {
            if !sender.closed && self.phase.load(Ordering::Acquire) == OPEN {
                if let Ok(wire) = sender.encoder.close(Some(code), &[]) {
                    sender.closed = true;
                    let slice = Instant::now() + READ_SLICE;
                    let limit = deadline.map_or(slice, |deadline| deadline.min(slice));
                    let _ = self.transport.write_until(&wire, Some(limit));
                }
            }
        }
        ERROR_WINHTTP_INVALID_SERVER_RESPONSE
    }

    // The receive owner keeps the decoder and buffered plaintext together.
    fn next_data(
        &self,
        rx: &mut Receiver,
        phase: u32,
        deadline: Option<Instant>,
        failure: &mut Option<CallFailure>,
    ) -> Result<Option<PendingData>, u32> {
        loop {
            self.check_phase(phase, true)?;
            let now = Instant::now();
            if deadline.is_some_and(|deadline| deadline <= now) {
                return Err(ERROR_WINHTTP_TIMEOUT);
            }
            let mut input = &rx.wire[rx.offset..];
            let event = rx
                .decoder
                .consume(&mut input)
                .map_err(|error| self.report_protocol_failure(error, deadline, failure))?;
            rx.offset = rx.wire.len() - input.len();
            match event {
                Some(Frame::Data { kind, fin, payload }) => {
                    return Ok(Some(PendingData {
                        payload,
                        offset: 0,
                        kind,
                        fin,
                    }));
                }
                Some(Frame::Close { code, reason }) => {
                    *lock(&self.peer_close) = Some(PeerClose {
                        code: code.unwrap_or(NO_CLOSE_STATUS),
                        reason,
                    });
                    return Ok(None);
                }
                Some(Frame::Ping(payload)) => {
                    let wire = Encoder::default().pong(&payload).map_err(encode_code)?;
                    let result = self.transport.write_control(wire, deadline);
                    if let Err(error) = &result {
                        *failure = CallFailure::from_transport(error);
                    }
                    self.finish_write(result, phase)?;
                }
                Some(Frame::Pong(_)) => {}
                None => {
                    let slice = now + READ_SLICE;
                    let limit = deadline.map_or(slice, |deadline| deadline.min(slice));
                    let mut buf = [0; 8192];
                    let result = self
                        .transport
                        .poll_websocket_read(&mut buf, limit, deadline);
                    match result {
                        Ok(0) => {
                            self.check_phase(phase, true)?;
                            return Err(ERROR_WINHTTP_CONNECTION_ERROR);
                        }
                        Ok(size) => {
                            rx.wire.clear();
                            rx.wire.extend_from_slice(&buf[..size]);
                            rx.offset = 0;
                        }
                        Err(error)
                            if !self.transport.is_shutdown()
                                && (error.kind() == io::ErrorKind::Interrupted
                                    || is_deadline_expiry(&error)) => {}
                        Err(error) => return Err(self.classify_read_error(phase, &error, failure)),
                    }
                }
            }
        }
    }

    fn classify_read_error(
        &self,
        phase: u32,
        error: &io::Error,
        failure: &mut Option<CallFailure>,
    ) -> u32 {
        *failure = CallFailure::from_transport(error);
        if let Err(code) = self.check_phase(phase, true) {
            return code;
        }
        io_code(error)
    }

    #[cfg(test)]
    pub(super) fn classify_pending_control_overflow_for_test(&self) -> [TestCallOutcome; 2] {
        let overflow = io::Error::other(ControlQueueFull);
        let classify = || {
            let mut failure = None;
            let code = self.classify_read_error(OPEN, &overflow, &mut failure);
            (code, failure.and_then(|failure| failure.field(code)))
        };
        // The TLS reply already failed. Let the interrupted Send publish its
        // failure before classifying the Receive's saved transport error.
        assert_eq!(
            self.finish_write(Err(io::ErrorKind::BrokenPipe.into()), OPEN),
            Err(ERROR_WINHTTP_CONNECTION_ERROR)
        );
        let failed = classify();
        self.release();
        [failed, classify()]
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketreceive
    fn receive(
        &self,
        capacity: usize,
        failure: &mut Option<CallFailure>,
        deliver: impl FnOnce(&[u8], u32),
    ) -> Result<(), u32> {
        let mut rx = try_direction(&self.receiver)?;
        self.check_phase(OPEN, false)?;
        if lock(&self.peer_close).is_some() {
            return Err(ERROR_INVALID_OPERATION);
        }
        if rx.pending.is_none() {
            let deadline = self
                .transport
                .receive_timeout()
                .map(|delay| Instant::now() + delay);
            match self.next_data(&mut rx, OPEN, deadline, failure) {
                Ok(data) => rx.pending = data,
                Err(code) => {
                    if matches!(
                        self.phase.load(Ordering::Acquire),
                        CLOSING | CLOSED | RELEASED
                    ) {
                        return Err(ERROR_WINHTTP_OPERATION_CANCELLED);
                    }
                    if self.transport.is_shutdown()
                        || matches!(
                            code,
                            ERROR_WINHTTP_CONNECTION_ERROR | ERROR_WINHTTP_INVALID_SERVER_RESPONSE
                        )
                    {
                        self.finish(OPEN);
                    }
                    return Err(code);
                }
            }
        }
        self.check_phase(OPEN, true)?;
        if let Some(data) = rx.pending.as_mut() {
            let count = (data.payload.len() - data.offset).min(capacity);
            let end = data.offset + count;
            let complete = end == data.payload.len();
            let kind = match (data.kind, data.fin && complete) {
                (DataKind::Binary, true) => BINARY_MESSAGE,
                (DataKind::Binary, false) => BINARY_FRAGMENT,
                (DataKind::Text, true) => UTF8_MESSAGE,
                (DataKind::Text, false) => UTF8_FRAGMENT,
            };
            deliver(&data.payload[data.offset..end], kind);
            data.offset = end;
            if complete {
                rx.pending = None;
            }
        } else {
            deliver(&[], CLOSE_BUFFER);
        }
        Ok(())
    }

    fn wait_for_peer_close(&self, failure: &mut Option<CallFailure>) -> Result<(), u32> {
        // Start waiting once the Close frame has been sent. Locally,
        // zero expires before the first attempt to acquire the receiver.
        let deadline = Some(self.close_deadline());
        let mut rx = lock_until(&self.receiver, deadline).map_err(|error| io_code(&error))?;
        while lock(&self.peer_close).is_none() {
            self.next_data(&mut rx, CLOSING, deadline, failure)?;
        }
        Ok(())
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketshutdown
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketclose
    fn end(
        &self,
        close: bool,
        code: u16,
        reason: &[u8],
        failure: &mut Option<CallFailure>,
    ) -> Result<(), u32> {
        let wire = Encoder::default()
            .close((code != NO_CLOSE_STATUS).then_some(code), reason)
            .map_err(encode_code)?;
        let mut sender = try_direction(&self.sender)?;
        self.check_phase(OPEN, false)?;
        let phase = if close {
            self.phase
                .compare_exchange(OPEN, CLOSING, Ordering::AcqRel, Ordering::Acquire)
                .map_err(|_| ERROR_WINHTTP_OPERATION_CANCELLED)?;
            CLOSING
        } else {
            if sender.closed {
                return Err(ERROR_INVALID_OPERATION);
            }
            OPEN
        };

        if !sender.closed {
            let deadline = Some(self.transport.bounded_send_deadline());
            self.finish_write(self.transport.write_until(&wire, deadline), phase)
                .inspect_err(|&code| {
                    if close {
                        CallFailure::note_close_timeout(failure, code, "close_write");
                    }
                })?;
            sender.closed = true;
        }
        drop(sender);

        if close {
            let result = (|| {
                if lock(&self.peer_close).is_none() {
                    self.wait_for_peer_close(failure).inspect_err(|&code| {
                        CallFailure::note_close_timeout(failure, code, "peer_wait");
                    })?;
                }
                self.check_phase(CLOSING, true)?;
                self.transport
                    .finish_websocket_tls()
                    .map_err(|error| io_code(&error))
                    .inspect_err(|&code| {
                        CallFailure::note_close_timeout(failure, code, "tls_finish")
                    })
            })();
            let cancelled = self.phase.load(Ordering::Acquire) == RELEASED;
            self.finish(CLOSING);
            if cancelled {
                return Err(ERROR_WINHTTP_OPERATION_CANCELLED);
            }
            result?;
        }
        Ok(())
    }
}

impl WinHttpState {
    pub(super) fn websocket(&self, handle: usize) -> Result<Arc<WebSocket>, u32> {
        match lock(&self.handles).entries.get(&handle) {
            Some(HandleEntry::WebSocket(socket)) => Ok(Arc::clone(socket)),
            Some(_) => Err(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE),
            None => Err(ERROR_INVALID_HANDLE),
        }
    }

    fn complete_upgrade(&self, request: usize, context: usize) -> usize {
        let result = (|| {
            let mut table = lock(&self.handles);
            table.upgrade_request(request)?;
            let handle = table.reserve_handle().ok_or(ERROR_INVALID_HANDLE)?;
            let transport = table
                .upgrade_request(request)?
                .take_upgrade()
                .expect("checked transport");
            table.entries.insert(
                handle,
                HandleEntry::WebSocket(Arc::new(WebSocket::new(transport, context))),
            );
            Ok(handle)
        })();
        let symbol = "WinHttpWebSocketCompleteUpgrade";
        match result {
            Ok(handle) => self.succeed_with(
                symbol,
                format!("{symbol}(request=0x{request:x}) -> socket=0x{handle:x}"),
                handle,
            ),
            Err(code) => self.fail_with(
                symbol,
                code,
                format!("{symbol}(request=0x{request:x}) -> {code}"),
                0,
            ),
        }
    }

    fn websocket_call(
        &self,
        symbol: &str,
        handle: usize,
        perform: impl FnOnce(&WebSocket, &mut Option<CallFailure>) -> Result<(), u32>,
    ) -> u32 {
        let mut failure = None;
        let code = self
            .websocket(handle)
            .and_then(|socket| perform(&socket, &mut failure))
            .err()
            .unwrap_or(ERROR_SUCCESS);
        self.record_call(
            symbol,
            format!("{symbol}(socket=0x{handle:x}) -> {code}"),
            code,
            failure.and_then(|failure| failure.field(code)),
        );
        code
    }
}

fn valid_buffer<T>(buffer: *const T, bytes: usize) -> bool {
    (buffer.is_null() && bytes == 0)
        || (is_valid_guest_ptr(buffer) && (buffer as usize).checked_add(bytes).is_some())
}

unsafe fn input_bytes<'a>(buffer: *const c_void, len: u32, max: usize) -> Result<&'a [u8], u32> {
    let len = len as usize;
    if len > max || !valid_buffer(buffer, len) {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if len == 0 {
        return Ok(&[]);
    }
    // SAFETY: The WinHTTP caller owns this readable buffer for the duration of the call.
    Ok(unsafe { std::slice::from_raw_parts(buffer.cast(), len) })
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketcompleteupgrade
win64_abi_fn!(hle_complete_upgrade(request: usize, context: usize) -> usize {
    default_os_ext().winhttp_ext.complete_upgrade(request, context)
});

win64_abi_fn!(hle_send(handle: usize, kind: u32, buffer: *const c_void, len: u32) -> u32 {
    default_os_ext().winhttp_ext.websocket_call("WinHttpWebSocketSend", handle, |socket, failure| {
        // SAFETY: The guest must supply the documented readable input buffer.
        socket.send(kind, unsafe { input_bytes(buffer, len, MAX_FRAME_LEN)? }, failure)
    })
});

win64_abi_fn!(hle_receive(
    handle: usize, buffer: *mut c_void, capacity: u32, used: *mut u32, kind: *mut u32,
) -> u32 {
    default_os_ext().winhttp_ext.websocket_call("WinHttpWebSocketReceive", handle, |socket, failure| {
        if capacity == 0 || !valid_buffer(buffer, capacity as usize)
            || used.is_null() || !valid_buffer(used, size_of::<u32>())
            || kind.is_null() || !valid_buffer(kind, size_of::<u32>())
        {
            return Err(ERROR_INVALID_PARAMETER);
        }
        socket.receive(capacity as usize, failure, |bytes, buffer_type| {
            // SAFETY: The guest must supply the documented writable output ranges.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.cast(), bytes.len());
                ptr::write_unaligned(used, bytes.len() as u32);
                ptr::write_unaligned(kind, buffer_type);
            }
        })
    })
});

win64_abi_fn!(hle_shutdown(handle: usize, code: u16, reason: *const c_void, len: u32) -> u32 {
    default_os_ext().winhttp_ext.websocket_call("WinHttpWebSocketShutdown", handle, |socket, failure| {
        // SAFETY: The guest must supply the documented readable input buffer.
        let reason = unsafe { input_bytes(reason, len, MAX_CLOSE_REASON)? };
        socket.end(false, code, reason, failure)
    })
});

win64_abi_fn!(hle_close(handle: usize, code: u16, reason: *const c_void, len: u32) -> u32 {
    default_os_ext().winhttp_ext.websocket_call("WinHttpWebSocketClose", handle, |socket, failure| {
        // SAFETY: The guest must supply the documented readable input buffer.
        let reason = unsafe { input_bytes(reason, len, MAX_CLOSE_REASON)? };
        socket.end(true, code, reason, failure)
    })
});

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpwebsocketqueryclosestatus
win64_abi_fn!(hle_query_close_status(
    handle: usize, status: *mut u16, reason: *mut c_void, capacity: u32, used: *mut u32,
) -> u32 {
    default_os_ext().winhttp_ext.websocket_call("WinHttpWebSocketQueryCloseStatus", handle, |socket, _| {
        if status.is_null() || !valid_buffer(status, size_of::<u16>())
            || used.is_null() || !valid_buffer(used, size_of::<u32>())
            || !valid_buffer(reason, capacity as usize)
        {
            return Err(ERROR_INVALID_PARAMETER);
        }
        if socket.phase.load(Ordering::Acquire) == RELEASED {
            return Err(ERROR_INVALID_HANDLE);
        }
        let peer = lock(&socket.peer_close).clone().ok_or(ERROR_INVALID_OPERATION)?;
        let bytes = peer.reason.as_bytes();
        // SAFETY: The guest must supply the documented writable output ranges.
        unsafe {
            ptr::write_unaligned(used, bytes.len() as u32);
            if (capacity as usize) < bytes.len() {
                return Err(ERROR_INSUFFICIENT_BUFFER);
            }
            if !bytes.is_empty() {
                ptr::copy_nonoverlapping(bytes.as_ptr(), reason.cast(), bytes.len());
            }
            ptr::write_unaligned(status, peer.code);
        }
        Ok(())
    })
});

pub(super) fn lookup_export(symbol: &str) -> Option<u64> {
    let addr = match symbol {
        "WinHttpWebSocketCompleteUpgrade" => hle_complete_upgrade as *const (),
        "WinHttpWebSocketSend" => hle_send as *const (),
        "WinHttpWebSocketReceive" => hle_receive as *const (),
        "WinHttpWebSocketShutdown" => hle_shutdown as *const (),
        "WinHttpWebSocketClose" => hle_close as *const (),
        "WinHttpWebSocketQueryCloseStatus" => hle_query_close_status as *const (),
        _ => return None,
    };
    Some(addr as usize as u64)
}
