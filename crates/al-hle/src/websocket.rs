//! RFC 6455 client handshake validation and framing for an external transport.
//! The caller owns I/O, replies to Ping with Pong, and drives the closing handshake.

use crate::win64_os_ext::bcrypt::{fill_os_csprng, Sha1};
use crate::win64_os_ext::crypt32_ext::encode_base64_bytes;

#[cfg(test)]
mod tests;

/// Implementation limits on payload bytes per frame and per fragmented message.
pub const MAX_FRAME_LEN: usize = 1024 * 1024;
pub const MAX_MESSAGE_LEN: usize = 16 * MAX_FRAME_LEN;
/// Maximum number of HTTP response headers accepted during WebSocket upgrade validation.
pub const MAX_HANDSHAKE_HEADERS: usize = 256;
/// Maximum byte length accepted for any single handshake header name or value.
pub const MAX_HANDSHAKE_HEADER_BYTES: usize = 8192;

// Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.2
const FIN: u8 = 0x80;
const MASK: u8 = 0x80;
const MAX_CONTROL_LEN: usize = 125;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidHandshake,
    InvalidFrame,
    InvalidUtf8,
    Limit,
    RandomUnavailable,
    Closed,
}

/// Generates the Sec-WebSocket-Key for a new client handshake.
pub fn client_key() -> Result<String, Error> {
    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-4.1
    Ok(encode_base64_bytes(&random_bytes::<16>()?))
}

fn random_bytes<const N: usize>() -> Result<[u8; N], Error> {
    let mut bytes = [0; N];
    fill_os_csprng(&mut bytes).map_err(|_| Error::RandomUnavailable)?;
    Ok(bytes)
}

fn accept_value(key: &str) -> String {
    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-4.1
    let mut sha1 = Sha1::new();
    sha1.update(key.as_bytes());
    sha1.update(b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
    encode_base64_bytes(&sha1.finalize())
}

/// Validates the HTTP/1.1 response and returns the selected subprotocol, if any.
/// The caller supplies the key it sent and preserves repeated response fields.
/// The client offers no extensions because the codec does not support them.
/// Any `Sec-WebSocket-Extensions` response field fails validation, even if empty.
pub fn validate_upgrade<'a>(
    status: u32,
    headers: &'a [(String, String)],
    key: &str,
    offered: &[&str],
) -> Result<Option<&'a str>, Error> {
    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-4.1
    if status != 101
        || key.is_empty()
        || key.len() > MAX_HANDSHAKE_HEADER_BYTES
        || key.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
        || headers.len() > MAX_HANDSHAKE_HEADERS
        || headers.iter().any(|(name, value)| {
            name.len() > MAX_HANDSHAKE_HEADER_BYTES || value.len() > MAX_HANDSHAKE_HEADER_BYTES
        })
    {
        return Err(Error::InvalidHandshake);
    }

    let values = |name| {
        headers
            .iter()
            .filter(move |(field, _)| field.eq_ignore_ascii_case(name))
            .map(|(_, value)| trim_ows(value))
    };
    // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-5.6.1.2
    // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-7.8
    let list_members = |name| {
        values(name)
            .flat_map(|value| value.split(',').map(trim_ows))
            .filter(|value| !value.is_empty())
    };
    let mut upgrade = list_members("Upgrade");
    if !upgrade
        .next()
        .is_some_and(|value| value.eq_ignore_ascii_case("websocket"))
        || upgrade.next().is_some()
    {
        return Err(Error::InvalidHandshake);
    }

    let mut connection_upgrade = false;
    for value in list_members("Connection") {
        if !is_token(value) || value.eq_ignore_ascii_case("close") {
            return Err(Error::InvalidHandshake);
        }
        connection_upgrade |= value.eq_ignore_ascii_case("upgrade");
    }
    let mut accept = values("Sec-WebSocket-Accept");
    if !connection_upgrade
        || accept.next() != Some(accept_value(key).as_str())
        || accept.next().is_some()
        || values("Sec-WebSocket-Extensions").next().is_some()
    {
        return Err(Error::InvalidHandshake);
    }

    let mut protocols = values("Sec-WebSocket-Protocol");
    let protocol = protocols.next();
    if protocols.next().is_some()
        || protocol.is_some_and(|value| !is_token(value) || !offered.contains(&value))
    {
        return Err(Error::InvalidHandshake);
    }
    Ok(protocol)
}

fn trim_ows(value: &str) -> &str {
    value.trim_matches([' ', '\t'])
}

fn is_token(value: &str) -> bool {
    // Spec: https://www.rfc-editor.org/rfc/rfc9110.html#section-5.6.2
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^`_|~".contains(&byte))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DataKind {
    Text,
    Binary,
}

#[derive(Debug, Eq, PartialEq)]
pub enum Frame {
    Data {
        kind: DataKind,
        fin: bool,
        payload: Vec<u8>,
    },
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    Close {
        code: Option<u16>,
        reason: String,
    },
}

// Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.2
#[derive(Clone, Copy)]
#[repr(u8)]
enum Opcode {
    Continuation = 0x0,
    Text = 0x1,
    Binary = 0x2,
    Close = 0x8,
    Ping = 0x9,
    Pong = 0xa,
}

impl Opcode {
    fn parse(first: u8) -> Result<Self, Error> {
        match first & 0x0f {
            0x0 => Ok(Self::Continuation),
            0x1 => Ok(Self::Text),
            0x2 => Ok(Self::Binary),
            0x8 => Ok(Self::Close),
            0x9 => Ok(Self::Ping),
            0xa => Ok(Self::Pong),
            _ => Err(Error::InvalidFrame),
        }
    }

    fn is_control(self) -> bool {
        matches!(self, Self::Close | Self::Ping | Self::Pong)
    }
}

#[derive(Clone, Copy)]
struct Message {
    kind: DataKind,
    len: usize,
    tail: [u8; 4],
    tail_len: usize,
}

impl Message {
    fn extend(previous: Option<Self>, kind: DataKind, len: usize) -> Result<Self, Error> {
        let mut message = previous.unwrap_or(Self {
            kind,
            len: 0,
            tail: [0; 4],
            tail_len: 0,
        });
        if message.kind != kind {
            return Err(Error::InvalidFrame);
        }
        message.len = message
            .len
            .checked_add(len)
            .filter(|&total| total <= MAX_MESSAGE_LEN)
            .ok_or(Error::Limit)?;
        Ok(message)
    }

    // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-8.1
    fn validate(&mut self, mut bytes: &[u8], fin: bool) -> Result<(), Error> {
        if self.kind == DataKind::Binary {
            return Ok(());
        }
        while self.tail_len != 0 && !bytes.is_empty() {
            if self.tail_len >= self.tail.len() {
                return Err(Error::InvalidUtf8);
            }
            self.tail[self.tail_len] = bytes[0];
            self.tail_len += 1;
            bytes = &bytes[1..];
            match std::str::from_utf8(&self.tail[..self.tail_len]) {
                Ok(_) => self.tail_len = 0,
                Err(error) if error.error_len().is_none() => {}
                Err(_) => return Err(Error::InvalidUtf8),
            }
        }
        if self.tail_len == 0 {
            if let Err(error) = std::str::from_utf8(bytes) {
                if error.error_len().is_some() {
                    return Err(Error::InvalidUtf8);
                }
                let tail = &bytes[error.valid_up_to()..];
                self.tail[..tail.len()].copy_from_slice(tail);
                self.tail_len = tail.len();
            }
        }
        if fin && self.tail_len != 0 {
            return Err(Error::InvalidUtf8);
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Incoming {
    opcode: Opcode,
    fin: bool,
    len: usize,
    message: Option<Message>,
}

/// Decoder for unmasked server frames. Buffers up to one frame and only the
/// length and UTF-8 suffix of a fragmented message between completed frames.
#[derive(Default)]
pub struct Decoder {
    header: [u8; 10],
    header_len: usize,
    pending: Option<Incoming>,
    payload: Vec<u8>,
    message: Option<Message>,
    ended: bool,
}

impl Decoder {
    /// Consumes up to one frame, advancing the input past only the consumed bytes.
    /// None means more bytes are needed. Errors and a Close frame end decoding.
    pub fn consume(&mut self, input: &mut &[u8]) -> Result<Option<Frame>, Error> {
        if self.ended {
            return Err(Error::Closed);
        }
        let event = self.decode(input);
        if matches!(event, Err(_) | Ok(Some(Frame::Close { .. }))) {
            self.ended = true;
            self.payload = Vec::new();
        }
        event
    }

    fn decode(&mut self, input: &mut &[u8]) -> Result<Option<Frame>, Error> {
        if self.pending.is_none() {
            self.pending = self.read_header(input)?;
        }
        let Some(mut pending) = self.pending else {
            return Ok(None);
        };
        let consumed = (pending.len - self.payload.len()).min(input.len());
        if self.payload.is_empty() && consumed != 0 {
            self.payload
                .try_reserve_exact(pending.len)
                .map_err(|_| Error::Limit)?;
        }
        self.payload.extend_from_slice(&input[..consumed]);
        *input = &input[consumed..];
        if self.payload.len() != pending.len {
            return Ok(None);
        }

        let payload = std::mem::take(&mut self.payload);
        self.header_len = 0;
        self.pending = None;
        let frame = if let Some(message) = pending.message.as_mut() {
            message.validate(&payload, pending.fin)?;
            self.message = (!pending.fin).then_some(*message);
            Frame::Data {
                kind: message.kind,
                fin: pending.fin,
                payload,
            }
        } else {
            match pending.opcode {
                Opcode::Ping => Frame::Ping(payload),
                Opcode::Pong => Frame::Pong(payload),
                Opcode::Close => parse_close(&payload)?,
                _ => unreachable!("a data frame has message state"),
            }
        };
        Ok(Some(frame))
    }

    fn read_header(&mut self, input: &mut &[u8]) -> Result<Option<Incoming>, Error> {
        // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.2
        if !self.fill_header(input, 2) {
            return Ok(None);
        }
        let [first, second, ..] = self.header;
        let opcode = Opcode::parse(first)?;
        let fin = first & FIN != 0;
        let length_flag = second & !MASK;
        if first & 0x70 != 0
            || second & MASK != 0
            || (opcode.is_control() && (!fin || usize::from(length_flag) > MAX_CONTROL_LEN))
        {
            return Err(Error::InvalidFrame);
        }

        let kind = match (opcode, self.message) {
            (Opcode::Continuation, Some(message)) => Some(message.kind),
            (Opcode::Text, None) => Some(DataKind::Text),
            (Opcode::Binary, None) => Some(DataKind::Binary),
            (opcode, _) if opcode.is_control() => None,
            _ => return Err(Error::InvalidFrame),
        };
        let (header_len, min_len) = match length_flag {
            126 => (4, 126),
            127 => (10, 65536),
            _ => (2, 0),
        };
        if !self.fill_header(input, header_len) {
            return Ok(None);
        }
        let len = match header_len {
            4 => u64::from(u16::from_be_bytes([self.header[2], self.header[3]])),
            10 => u64::from_be_bytes(self.header[2..].try_into().expect("eight length bytes")),
            _ => u64::from(length_flag),
        };
        if len < min_len || len >> 63 != 0 || (matches!(opcode, Opcode::Close) && len == 1) {
            return Err(Error::InvalidFrame);
        }
        let len = usize::try_from(len).map_err(|_| Error::Limit)?;
        if len > MAX_FRAME_LEN {
            return Err(Error::Limit);
        }
        let message = kind
            .map(|kind| Message::extend(self.message, kind, len))
            .transpose()?;
        Ok(Some(Incoming {
            opcode,
            fin,
            len,
            message,
        }))
    }

    fn fill_header(&mut self, input: &mut &[u8], len: usize) -> bool {
        let consumed = len.saturating_sub(self.header_len).min(input.len());
        self.header[self.header_len..self.header_len + consumed]
            .copy_from_slice(&input[..consumed]);
        self.header_len += consumed;
        *input = &input[consumed..];
        self.header_len >= len
    }
}

// Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-7.4
// Spec: https://www.iana.org/assignments/websocket/websocket.xhtml#close-code-number
fn valid_close_code(code: u16, client: bool) -> bool {
    matches!(code, 1000..=1003 | 1007..=1009 | 1011..=1014 | 3000..=4999)
        || (client && code == 1010)
}

fn parse_close(payload: &[u8]) -> Result<Frame, Error> {
    let (code, reason) = match payload {
        [] => (None, ""),
        [high, low, reason @ ..] => {
            let code = u16::from_be_bytes([*high, *low]);
            if !valid_close_code(code, false) {
                return Err(Error::InvalidFrame);
            }
            let reason = std::str::from_utf8(reason).map_err(|_| Error::InvalidUtf8)?;
            (Some(code), reason)
        }
        _ => return Err(Error::InvalidFrame),
    };
    Ok(Frame::Close {
        code,
        reason: reason.to_owned(),
    })
}

/// Encoder for masked client frames, with independent outgoing message state.
#[derive(Default)]
pub struct Encoder {
    message: Option<Message>,
    sent_close: bool,
}

impl Encoder {
    /// Pass the message kind again on continuations. FIN ends the message.
    /// Commit the returned frame to the transport before encoding another one.
    pub fn data(&mut self, kind: DataKind, fin: bool, payload: &[u8]) -> Result<Vec<u8>, Error> {
        if self.sent_close {
            return Err(Error::Closed);
        }
        if payload.len() > MAX_FRAME_LEN {
            return Err(Error::Limit);
        }
        let opcode = match (self.message, kind) {
            (Some(_), _) => Opcode::Continuation,
            (None, DataKind::Text) => Opcode::Text,
            (None, DataKind::Binary) => Opcode::Binary,
        };
        let mut message = Message::extend(self.message, kind, payload.len())?;
        message.validate(payload, fin)?;
        let wire = mask_frame(opcode, fin, payload, random_bytes()?)?;
        self.message = (!fin).then_some(message);
        Ok(wire)
    }

    /// Replies to a Ping using its exact payload.
    pub fn pong(&self, payload: &[u8]) -> Result<Vec<u8>, Error> {
        if payload.len() > MAX_CONTROL_LEN {
            return Err(Error::InvalidFrame);
        }
        mask_frame(Opcode::Pong, true, payload, random_bytes()?)
    }

    /// Encodes one Close. A missing status requires an empty reason.
    pub fn close(&mut self, code: Option<u16>, reason: &[u8]) -> Result<Vec<u8>, Error> {
        if self.sent_close {
            return Err(Error::Closed);
        }
        let mut payload = [0; MAX_CONTROL_LEN];
        let len = match code {
            Some(code) if valid_close_code(code, true) && reason.len() <= MAX_CONTROL_LEN - 2 => {
                std::str::from_utf8(reason).map_err(|_| Error::InvalidUtf8)?;
                let len = 2 + reason.len();
                payload[..2].copy_from_slice(&code.to_be_bytes());
                payload[2..len].copy_from_slice(reason);
                len
            }
            None if reason.is_empty() => 0,
            _ => return Err(Error::InvalidFrame),
        };
        let wire = mask_frame(Opcode::Close, true, &payload[..len], random_bytes()?)?;
        self.sent_close = true;
        Ok(wire)
    }
}

// Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-5.3
fn mask_frame(opcode: Opcode, fin: bool, payload: &[u8], mask: [u8; 4]) -> Result<Vec<u8>, Error> {
    let capacity = payload.len().checked_add(14).ok_or(Error::Limit)?;
    let mut wire = Vec::new();
    wire.try_reserve_exact(capacity).map_err(|_| Error::Limit)?;
    wire.push(opcode as u8 | if fin { FIN } else { 0 });
    match payload.len() {
        len @ 0..=125 => wire.push(MASK | len as u8),
        len @ 126..=65535 => {
            wire.push(MASK | 126);
            wire.extend_from_slice(&(len as u16).to_be_bytes());
        }
        len => {
            wire.push(MASK | 127);
            wire.extend_from_slice(&(len as u64).to_be_bytes());
        }
    }
    wire.extend_from_slice(&mask);
    wire.extend(payload.iter().zip(mask.iter().cycle()).map(|(a, b)| a ^ b));
    Ok(wire)
}
