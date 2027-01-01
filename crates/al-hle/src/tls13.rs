//! Pure-Rust, zero-unsafe RFC 8446 TLS 1.3 client/record engine, RFC 7748 X25519
//! key exchange, and Schannel token-pump bridge.
//!
//! Implemented strictly from public standards with zero external crates:
//! - RFC 7748 (Elliptic Curves for Security: X25519 Montgomery ladder)
//! - RFC 8446 (The Transport Layer Security Protocol Version 1.3)
//! - RFC 8448 (Example Handshake Traces for TLS 1.3)
//! - Reuses pure-Rust SHA-256, SHA-384, HMAC, HKDF, AES-128/256-GCM, ECDH P-256,
//!   ECDSA P-256, and RSA-PSS primitives from `crate::win64_os_ext::bcrypt`.

use crate::win64_os_ext::bcrypt::bcrypt_asym::{
    ecdh_p256_shared_secret, ecdsa_p256_verify_hash, hkdf_expand, hkdf_extract,
    p256_generate_keypair, BigUint, HashAlg, RsaKey,
};
use crate::win64_os_ext::bcrypt::bcrypt_crypto::{
    aes_gcm_decrypt, aes_gcm_encrypt, constant_time_eq, AesKey, Sha384,
};
use crate::win64_os_ext::bcrypt::{fill_os_csprng, Sha256};

// ============================================================================
// Constants & Wire Identifiers (RFC 8446)
// ============================================================================

/// Legacy TLS record/handshake version (`TLS 1.2` = `0x0303`).
pub const TLS_LEGACY_VERSION: u16 = 0x0303;
/// Legacy initial ClientHello record version (`TLS 1.0` = `0x0301`).
pub const TLS_LEGACY_CLIENT_HELLO_RECORD_VERSION: u16 = 0x0301;
/// TLS 1.3 protocol version identifier (`0x0304`).
pub const TLS_13_VERSION: u16 = 0x0304;

/// Maximum plaintext payload length inside a TLS 1.3 record (RFC 8446 Section 5.1).
pub const MAX_RECORD_PLAINTEXT_LEN: usize = 16_384;
/// Maximum expansion above plaintext for encrypted TLS 1.3 records (RFC 8446 Section 5.2).
pub const MAX_RECORD_CIPHERTEXT_EXPANSION: usize = 256;
/// Maximum wire fragment length of a `TLSCiphertext` record (`16384 + 256`).
pub const MAX_RECORD_CIPHERTEXT_LEN: usize =
    MAX_RECORD_PLAINTEXT_LEN + MAX_RECORD_CIPHERTEXT_EXPANSION;
/// AES-GCM authentication tag size in bytes.
pub const AEAD_TAG_LEN: usize = 16;
/// Fixed TLS 1.3 AEAD nonce length in bytes (RFC 8446 Section 5.3).
pub const TLS13_IV_LEN: usize = 12;
/// Fixed TLS record header size (`content_type` + `legacy_record_version` + `length`).
pub const TLS_RECORD_HEADER_LEN: usize = 5;

/// Defensive cap on a single reassembled TLS handshake message to prevent unbounded allocations.
pub const MAX_HANDSHAKE_MSG_LEN: usize = 256 * 1024;
/// Defensive cap on total DER certificate chain bytes inside a `Certificate` message.
pub const MAX_CERTIFICATE_LIST_LEN: usize = 128 * 1024;
/// Defensive cap on a single DER-encoded X.509 certificate.
pub const MAX_X509_CERT_LEN: usize = 64 * 1024;
/// Defensive cap on the number of certificates in a single chain.
pub const MAX_CERT_CHAIN_LEN: usize = 32;
/// Defensive cap on the number of extensions in a single X.509 certificate.
const MAX_X509_EXTENSIONS: usize = 128;
/// Defensive cap on the number of Subject Alternative Name entries per certificate.
const MAX_X509_SAN_ENTRIES: usize = 256;
/// Defensive cap on the number of extensions in a single TLS handshake message.
const MAX_TLS_EXTENSIONS: usize = 64;
/// Defensive cap on RSA public exponent byte length in X.509 SPKI.
const MAX_RSA_EXPONENT_BYTES: usize = 64;
/// Defensive cap on inbound framed buffer accumulation.
pub const MAX_FRAMER_BUFFER_LEN: usize = 512 * 1024;

/// Special `ServerHello.random` sentinel indicating `HelloRetryRequest` (RFC 8446 Section 4.1.3).
/// Equals `SHA-256("HelloRetryRequest")`.
pub const HELLO_RETRY_REQUEST_RANDOM: [u8; 32] = [
    0xCF, 0x21, 0xAD, 0x74, 0xE5, 0x9A, 0x61, 0x11, 0xBE, 0x1D, 0x8C, 0x02, 0x1E, 0x65, 0xB8, 0x91,
    0xC2, 0xA2, 0x11, 0x16, 0x7A, 0xBB, 0x8C, 0x5E, 0x07, 0x9E, 0x09, 0xE2, 0xC8, 0xA8, 0x33, 0x9C,
];

/// Domain-separation context string for server `CertificateVerify` (RFC 8446 Section 4.4.3).
const SERVER_CERT_VERIFY_CONTEXT: &[u8] = b"TLS 1.3, server CertificateVerify";

/// TLS 1.3 record content types (RFC 8446 Section 5.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ContentType {
    ChangeCipherSpec = 20,
    Alert = 21,
    Handshake = 22,
    ApplicationData = 23,
}

impl ContentType {
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            20 => Some(Self::ChangeCipherSpec),
            21 => Some(Self::Alert),
            22 => Some(Self::Handshake),
            23 => Some(Self::ApplicationData),
            _ => None,
        }
    }
}

/// TLS 1.3 handshake message types (RFC 8446 Section 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum HandshakeType {
    ClientHello = 1,
    ServerHello = 2,
    NewSessionTicket = 4,
    EncryptedExtensions = 8,
    Certificate = 11,
    CertificateRequest = 13,
    CertificateVerify = 15,
    Finished = 20,
    KeyUpdate = 24,
    MessageHash = 254,
}

impl HandshakeType {
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::ClientHello),
            2 => Some(Self::ServerHello),
            4 => Some(Self::NewSessionTicket),
            8 => Some(Self::EncryptedExtensions),
            11 => Some(Self::Certificate),
            13 => Some(Self::CertificateRequest),
            15 => Some(Self::CertificateVerify),
            20 => Some(Self::Finished),
            24 => Some(Self::KeyUpdate),
            254 => Some(Self::MessageHash),
            _ => None,
        }
    }
}

/// Supported TLS 1.3 AEAD cipher suites (RFC 8446 Appendix B.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum CipherSuite {
    TlsAes128GcmSha256 = 0x1301,
    TlsAes256GcmSha384 = 0x1302,
}

impl CipherSuite {
    #[must_use]
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            0x1301 => Some(Self::TlsAes128GcmSha256),
            0x1302 => Some(Self::TlsAes256GcmSha384),
            _ => None,
        }
    }

    #[must_use]
    pub const fn wire_id(self) -> u16 {
        self as u16
    }

    #[must_use]
    pub const fn hash_alg(self) -> HashAlg {
        match self {
            Self::TlsAes128GcmSha256 => HashAlg::Sha256,
            Self::TlsAes256GcmSha384 => HashAlg::Sha384,
        }
    }

    #[must_use]
    pub const fn key_len(self) -> usize {
        match self {
            Self::TlsAes128GcmSha256 => 16,
            Self::TlsAes256GcmSha384 => 32,
        }
    }

    #[must_use]
    pub const fn hash_len(self) -> usize {
        self.hash_alg().digest_len()
    }
}

/// Supported elliptic curve key-agreement groups (RFC 8446 Section 4.2.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum NamedGroup {
    Secp256r1 = 0x0017,
    X25519 = 0x001D,
}

impl NamedGroup {
    #[must_use]
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            0x0017 => Some(Self::Secp256r1),
            0x001D => Some(Self::X25519),
            _ => None,
        }
    }

    #[must_use]
    pub const fn wire_id(self) -> u16 {
        self as u16
    }
}

/// Supported TLS 1.3 signature schemes (RFC 8446 Section 4.2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum SignatureScheme {
    EcdsaSecp256r1Sha256 = 0x0403,
    RsaPssRsaeSha256 = 0x0804,
    RsaPssRsaeSha384 = 0x0805,
}

impl SignatureScheme {
    #[must_use]
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            0x0403 => Some(Self::EcdsaSecp256r1Sha256),
            0x0804 => Some(Self::RsaPssRsaeSha256),
            0x0805 => Some(Self::RsaPssRsaeSha384),
            _ => None,
        }
    }

    #[must_use]
    pub const fn wire_id(self) -> u16 {
        self as u16
    }
}

/// TLS extension type codes used by TLS 1.3 (RFC 8446 Section 4.2).
pub mod ext_type {
    pub const SERVER_NAME: u16 = 0x0000;
    pub const SUPPORTED_GROUPS: u16 = 0x000A;
    pub const SIGNATURE_ALGORITHMS: u16 = 0x000D;
    pub const ALPN: u16 = 0x0010;
    pub const SUPPORTED_VERSIONS: u16 = 0x002B;
    pub const COOKIE: u16 = 0x002C;
    pub const KEY_SHARE: u16 = 0x0033;
}

/// TLS alert severity levels (RFC 8446 Section 6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AlertLevel {
    Warning = 1,
    Fatal = 2,
}

/// Common TLS 1.3 alert descriptions (RFC 8446 Section 6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlertDescription {
    CloseNotify,
    UnexpectedMessage,
    BadRecordMac,
    RecordOverflow,
    HandshakeFailure,
    BadCertificate,
    IllegalParameter,
    DecodeError,
    DecryptError,
    ProtocolVersion,
    MissingExtension,
    Unknown(u8),
}

impl AlertDescription {
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::CloseNotify,
            10 => Self::UnexpectedMessage,
            20 => Self::BadRecordMac,
            22 => Self::RecordOverflow,
            40 => Self::HandshakeFailure,
            42 => Self::BadCertificate,
            47 => Self::IllegalParameter,
            50 => Self::DecodeError,
            51 => Self::DecryptError,
            70 => Self::ProtocolVersion,
            109 => Self::MissingExtension,
            other => Self::Unknown(other),
        }
    }

    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::CloseNotify => 0,
            Self::UnexpectedMessage => 10,
            Self::BadRecordMac => 20,
            Self::RecordOverflow => 22,
            Self::HandshakeFailure => 40,
            Self::BadCertificate => 42,
            Self::IllegalParameter => 47,
            Self::DecodeError => 50,
            Self::DecryptError => 51,
            Self::ProtocolVersion => 70,
            Self::MissingExtension => 109,
            Self::Unknown(v) => v,
        }
    }
}

/// Errors produced by the pure-Rust TLS 1.3 engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tls13Error {
    InvalidParameter,
    InvalidState,
    RecordOverflow,
    BufferLimitExceeded,
    SequenceOverflow,
    DecodeError(&'static str),
    UnexpectedMessage(&'static str),
    UnsupportedVersion,
    UnsupportedCipherSuite,
    UnsupportedGroup,
    UnsupportedSignatureScheme,
    LowOrderPublicKey,
    KeyExchangeFailed,
    BadRecordMac,
    InvalidCertificate(&'static str),
    InvalidSignature,
    BadFinishedVerifyData,
    TooManyHelloRetryRequests,
    PeerAlert(AlertLevel, AlertDescription),
    RngFailed,
    CryptoError,
}

// ============================================================================
// Pure-Rust Constant-Time RFC 7748 X25519 (Curve25519)
// ============================================================================

/// Curve25519 field element in radix `2^51` (`val = sum_{i=0..4} limbs[i] * 2^(51*i)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fe([u64; 5]);

const FE_MASK51: u64 = (1u64 << 51) - 1;
const FE_ZERO: Fe = Fe([0, 0, 0, 0, 0]);
const FE_ONE: Fe = Fe([1, 0, 0, 0, 0]);
/// RFC 7748 Section 5 constant `(A - 2) / 4 = (486662 - 2) / 4 = 121665`.
const A24: Fe = Fe([121_665, 0, 0, 0, 0]);
/// Standard X25519 base point `u = 9` in little-endian 32-byte encoding.
pub const X25519_BASEPOINT: [u8; 32] = [
    9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

impl Fe {
    #[inline]
    fn from_bytes(bytes: &[u8; 32]) -> Self {
        let mut b = *bytes;
        // RFC 7748 Section 5: ignore bit 255 of the u-coordinate.
        b[31] &= 0x7F;
        let load64 = |idx: usize| -> u64 {
            u64::from_le_bytes([
                b[idx],
                b[idx + 1],
                b[idx + 2],
                b[idx + 3],
                b[idx + 4],
                b[idx + 5],
                b[idx + 6],
                b[idx + 7],
            ])
        };
        let t0 = load64(0) & FE_MASK51;
        let t1 = (load64(6) >> 3) & FE_MASK51;
        let t2 = (load64(12) >> 6) & FE_MASK51;
        let t3 = (load64(19) >> 1) & FE_MASK51;
        let t4 = (load64(24) >> 12) & FE_MASK51;
        Self([t0, t1, t2, t3, t4])
    }

    #[inline]
    fn carry_reduce(mut h: [u64; 5]) -> Self {
        for _ in 0..2 {
            let mut c = h[0] >> 51;
            h[0] &= FE_MASK51;
            h[1] = h[1].wrapping_add(c);
            c = h[1] >> 51;
            h[1] &= FE_MASK51;
            h[2] = h[2].wrapping_add(c);
            c = h[2] >> 51;
            h[2] &= FE_MASK51;
            h[3] = h[3].wrapping_add(c);
            c = h[3] >> 51;
            h[3] &= FE_MASK51;
            h[4] = h[4].wrapping_add(c);
            c = h[4] >> 51;
            h[4] &= FE_MASK51;
            h[0] = h[0].wrapping_add(c.wrapping_mul(19));
        }
        Self(h)
    }

    #[inline]
    fn to_bytes(self) -> [u8; 32] {
        // First ensure each limb is < 2^51.
        let mut h = Self::carry_reduce(self.0).0;

        // Constant-time canonical reduction modulo p = 2^255 - 19:
        // Compute q = floor((h + 19) / 2^255) which is 0 or 1.
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;

        // If q == 1, h >= p, so adding 19 * q wraps cleanly modulo 2^255.
        h[0] += 19 * q;
        let mut c = h[0] >> 51;
        h[0] &= FE_MASK51;
        h[1] += c;
        c = h[1] >> 51;
        h[1] &= FE_MASK51;
        h[2] += c;
        c = h[2] >> 51;
        h[2] &= FE_MASK51;
        h[3] += c;
        c = h[3] >> 51;
        h[3] &= FE_MASK51;
        h[4] += c;
        h[4] &= FE_MASK51;

        // Pack five 51-bit limbs into 32 little-endian bytes.
        let w0 = h[0] | (h[1] << 51);
        let w1 = (h[1] >> 13) | (h[2] << 38);
        let w2 = (h[2] >> 26) | (h[3] << 25);
        let w3 = (h[3] >> 39) | (h[4] << 12);

        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&w0.to_le_bytes());
        out[8..16].copy_from_slice(&w1.to_le_bytes());
        out[16..24].copy_from_slice(&w2.to_le_bytes());
        out[24..32].copy_from_slice(&w3.to_le_bytes());
        out
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::carry_reduce([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        // Add 2*p before subtracting so every limb stays strictly non-negative.
        // Inputs from carry_reduce are strictly < 2^51.
        const TWO_P0: u64 = 0x000F_FFFF_FFFF_FFDA; // 2 * ((1 << 51) - 19)
        const TWO_PN: u64 = 0x000F_FFFF_FFFF_FFFE; // 2 * ((1 << 51) - 1)
        Self::carry_reduce([
            self.0[0] + TWO_P0 - rhs.0[0],
            self.0[1] + TWO_PN - rhs.0[1],
            self.0[2] + TWO_PN - rhs.0[2],
            self.0[3] + TWO_PN - rhs.0[3],
            self.0[4] + TWO_PN - rhs.0[4],
        ])
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;

        let b1_19 = u128::from(b[1]) * 19;
        let b2_19 = u128::from(b[2]) * 19;
        let b3_19 = u128::from(b[3]) * 19;
        let b4_19 = u128::from(b[4]) * 19;

        let a0 = u128::from(a[0]);
        let a1 = u128::from(a[1]);
        let a2 = u128::from(a[2]);
        let a3 = u128::from(a[3]);
        let a4 = u128::from(a[4]);

        let b0 = u128::from(b[0]);
        let b1 = u128::from(b[1]);
        let b2 = u128::from(b[2]);
        let b3 = u128::from(b[3]);
        let b4 = u128::from(b[4]);

        let mut t0 = a0 * b0 + a1 * b4_19 + a2 * b3_19 + a3 * b2_19 + a4 * b1_19;
        let mut t1 = a0 * b1 + a1 * b0 + a2 * b4_19 + a3 * b3_19 + a4 * b2_19;
        let mut t2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * b4_19 + a4 * b3_19;
        let mut t3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * b4_19;
        let mut t4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

        let mask = u128::from(FE_MASK51);
        let c0 = t0 >> 51;
        t0 &= mask;
        t1 += c0;
        let c1 = t1 >> 51;
        t1 &= mask;
        t2 += c1;
        let c2 = t2 >> 51;
        t2 &= mask;
        t3 += c2;
        let c3 = t3 >> 51;
        t3 &= mask;
        t4 += c3;
        let c4 = t4 >> 51;
        t4 &= mask;
        t0 += c4 * 19;
        let c0b = t0 >> 51;
        t0 &= mask;
        t1 += c0b;

        Self([t0 as u64, t1 as u64, t2 as u64, t3 as u64, t4 as u64])
    }

    #[inline]
    fn sq(self) -> Self {
        self.mul(self)
    }

    /// Constant-time conditional swap of `a` and `b` when `swap == 1`.
    #[inline]
    fn cswap(swap: u64, a: &mut Self, b: &mut Self) {
        let mask = 0u64.wrapping_sub(swap & 1);
        for i in 0..5 {
            let dummy = mask & (a.0[i] ^ b.0[i]);
            a.0[i] ^= dummy;
            b.0[i] ^= dummy;
        }
    }

    /// Computes `self^(2^255 - 21) mod (2^255 - 19)` in fixed instruction count.
    fn inv(self) -> Self {
        // Exponent p - 2 = 2^255 - 21: bits 254..=5 are 1 (250 ones), bits 4..=0 are 01011.
        let mut acc = FE_ONE;
        for bit in (0..255usize).rev() {
            acc = acc.sq();
            let is_one = if bit >= 5 {
                true
            } else {
                ((0b01011u8 >> bit) & 1) == 1
            };
            if is_one {
                acc = acc.mul(self);
            }
        }
        acc
    }
}

/// Applies RFC 7748 Section 5 scalar clamping for Curve25519.
#[must_use]
pub fn x25519_clamp_scalar(scalar: &[u8; 32]) -> [u8; 32] {
    let mut k = *scalar;
    k[0] &= 248;
    k[31] &= 127;
    k[31] |= 64;
    k
}

/// Constant-time RFC 7748 Section 5 X25519 scalar multiplication `X25519(k, u)`.
#[must_use]
pub fn x25519(scalar: &[u8; 32], u_coord: &[u8; 32]) -> [u8; 32] {
    let k = x25519_clamp_scalar(scalar);
    let x_1 = Fe::from_bytes(u_coord);
    let mut x_2 = FE_ONE;
    let mut z_2 = FE_ZERO;
    let mut x_3 = x_1;
    let mut z_3 = FE_ONE;
    let mut swap = 0u64;

    for t in (0..255usize).rev() {
        let k_t = u64::from((k[t / 8] >> (t % 8)) & 1);
        swap ^= k_t;
        Fe::cswap(swap, &mut x_2, &mut x_3);
        Fe::cswap(swap, &mut z_2, &mut z_3);
        swap = k_t;

        let a = x_2.add(z_2);
        let aa = a.sq();
        let b = x_2.sub(z_2);
        let bb = b.sq();
        let e = aa.sub(bb);
        let c = x_3.add(z_3);
        let d = x_3.sub(z_3);
        let da = d.mul(a);
        let cb = c.mul(b);
        x_3 = da.add(cb).sq();
        z_3 = x_1.mul(da.sub(cb).sq());
        x_2 = aa.mul(bb);
        z_2 = e.mul(aa.add(A24.mul(e)));
    }

    Fe::cswap(swap, &mut x_2, &mut x_3);
    Fe::cswap(swap, &mut z_2, &mut z_3);

    x_2.mul(z_2.inv()).to_bytes()
}

/// Computes the X25519 public key corresponding to `private_key`.
#[must_use]
pub fn x25519_public_key(private_key: &[u8; 32]) -> [u8; 32] {
    x25519(private_key, &X25519_BASEPOINT)
}

/// Computes an X25519 shared secret and rejects low-order peer points (all-zero output).
pub fn x25519_diffie_hellman(
    private_key: &[u8; 32],
    peer_public: &[u8; 32],
) -> Result<[u8; 32], Tls13Error> {
    let shared = x25519(private_key, peer_public);
    let zeros = [0u8; 32];
    if constant_time_eq(&shared, &zeros) {
        return Err(Tls13Error::LowOrderPublicKey);
    }
    Ok(shared)
}

/// Generates a fresh X25519 `(private_key, public_key)` pair using the OS CSPRNG.
pub fn x25519_generate_keypair() -> Result<([u8; 32], [u8; 32]), Tls13Error> {
    let mut priv_bytes = [0u8; 32];
    fill_os_csprng(&mut priv_bytes).map_err(|_| Tls13Error::RngFailed)?;
    let clamped = x25519_clamp_scalar(&priv_bytes);
    let pub_bytes = x25519_public_key(&clamped);
    priv_bytes.fill(0);
    std::hint::black_box(&priv_bytes);
    Ok((clamped, pub_bytes))
}

// ============================================================================
// RFC 8446 Section 7.1 Key Schedule & Transcript Hashing
// ============================================================================

/// Zeroizes a byte vector securely on request.
fn zeroize_vec(buf: &mut [u8]) {
    buf.fill(0);
    std::hint::black_box(buf);
}

/// RFC 8446 Section 7.1 `HKDF-Expand-Label(Secret, Label, Context, Length)`.
pub fn hkdf_expand_label(
    hash_alg: HashAlg,
    secret: &[u8],
    label: &[u8],
    context: &[u8],
    length: usize,
) -> Result<Vec<u8>, Tls13Error> {
    let length_u16 = u16::try_from(length).map_err(|_| Tls13Error::InvalidParameter)?;
    let full_label_len = 6usize
        .checked_add(label.len())
        .ok_or(Tls13Error::InvalidParameter)?;
    let full_label_len_u8 =
        u8::try_from(full_label_len).map_err(|_| Tls13Error::InvalidParameter)?;
    let context_len_u8 = u8::try_from(context.len()).map_err(|_| Tls13Error::InvalidParameter)?;

    let mut info = Vec::with_capacity(2 + 1 + full_label_len + 1 + context.len());
    info.extend_from_slice(&length_u16.to_be_bytes());
    info.push(full_label_len_u8);
    info.extend_from_slice(b"tls13 ");
    info.extend_from_slice(label);
    info.push(context_len_u8);
    info.extend_from_slice(context);

    hkdf_expand(hash_alg, secret, &info, length).map_err(|_| Tls13Error::CryptoError)
}

/// RFC 8446 Section 7.1 `Derive-Secret(Secret, Label, Messages)` over a precomputed transcript hash.
pub fn derive_secret_from_hash(
    hash_alg: HashAlg,
    secret: &[u8],
    label: &[u8],
    transcript_hash: &[u8],
) -> Result<Vec<u8>, Tls13Error> {
    hkdf_expand_label(
        hash_alg,
        secret,
        label,
        transcript_hash,
        hash_alg.digest_len(),
    )
}

/// Computes `Hash("")` for the chosen TLS 1.3 hash algorithm.
#[must_use]
pub fn empty_transcript_hash(hash_alg: HashAlg) -> Vec<u8> {
    hash_alg.digest(&[])
}

/// Derives RFC 8446 Section 7.3 `(write_key, write_iv)` from a traffic secret.
pub fn derive_traffic_keys(
    suite: CipherSuite,
    traffic_secret: &[u8],
) -> Result<TrafficKeys, Tls13Error> {
    let alg = suite.hash_alg();
    let key = hkdf_expand_label(alg, traffic_secret, b"key", &[], suite.key_len())?;
    let iv_vec = hkdf_expand_label(alg, traffic_secret, b"iv", &[], TLS13_IV_LEN)?;
    let mut iv = [0u8; TLS13_IV_LEN];
    iv.copy_from_slice(&iv_vec);
    Ok(TrafficKeys { key, iv })
}

/// Derives RFC 8446 Section 4.4.4 `finished_key` from a base traffic secret.
pub fn derive_finished_key(hash_alg: HashAlg, base_key: &[u8]) -> Result<Vec<u8>, Tls13Error> {
    hkdf_expand_label(hash_alg, base_key, b"finished", &[], hash_alg.digest_len())
}

/// Computes RFC 8446 Section 4.4.4 `verify_data = HMAC(finished_key, transcript_hash)`.
#[must_use]
pub fn compute_finished_verify_data(
    hash_alg: HashAlg,
    finished_key: &[u8],
    transcript_hash: &[u8],
) -> Vec<u8> {
    hash_alg.hmac(finished_key, transcript_hash)
}

/// RFC 8446 Section 7.2 `application_traffic_secret_N+1 = HKDF-Expand-Label(..., "traffic upd", "", Hash.length)`.
pub fn update_traffic_secret(
    hash_alg: HashAlg,
    current_secret: &[u8],
) -> Result<Vec<u8>, Tls13Error> {
    hkdf_expand_label(
        hash_alg,
        current_secret,
        b"traffic upd",
        &[],
        hash_alg.digest_len(),
    )
}

/// AEAD key and base IV derived from a TLS 1.3 traffic secret (zeroized on drop).
#[derive(Clone)]
pub struct TrafficKeys {
    pub key: Vec<u8>,
    pub iv: [u8; TLS13_IV_LEN],
}

impl std::fmt::Debug for TrafficKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrafficKeys")
            .field("key_len", &self.key.len())
            .finish()
    }
}

impl Drop for TrafficKeys {
    fn drop(&mut self) {
        zeroize_vec(&mut self.key);
        self.iv.fill(0);
        std::hint::black_box(&self.iv);
    }
}

/// Incremental TLS 1.3 handshake transcript hasher supporting both SHA-256 and SHA-384.
///
/// Before `ServerHello` selects the cipher suite, both hash states are updated in lockstep
/// so no unbounded copy of handshake bytes needs to be retained.
#[derive(Debug, Clone)]
pub struct TranscriptHash {
    sha256: Sha256,
    sha384: Sha384,
    locked_alg: Option<HashAlg>,
}

impl Default for TranscriptHash {
    fn default() -> Self {
        Self::new()
    }
}

impl TranscriptHash {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sha256: Sha256::new(),
            sha384: Sha384::new(),
            locked_alg: None,
        }
    }

    pub fn update(&mut self, handshake_msg: &[u8]) {
        match self.locked_alg {
            None => {
                self.sha256.update(handshake_msg);
                self.sha384.update(handshake_msg);
            }
            Some(HashAlg::Sha256) => self.sha256.update(handshake_msg),
            Some(HashAlg::Sha384) => self.sha384.update(handshake_msg),
            Some(_) => {}
        }
    }

    pub fn lock_algorithm(&mut self, alg: HashAlg) {
        self.locked_alg = Some(alg);
    }

    #[must_use]
    pub fn current_hash(&self, alg: HashAlg) -> Vec<u8> {
        match alg {
            HashAlg::Sha256 => self.sha256.clone().finalize().to_vec(),
            HashAlg::Sha384 => self.sha384.clone().finalize().to_vec(),
            _ => Vec::new(),
        }
    }

    /// Replaces the running transcript with the synthetic `message_hash` handshake message
    /// required by RFC 8446 Section 4.4.1 on `HelloRetryRequest`.
    pub fn replace_with_message_hash(&mut self, alg: HashAlg) {
        let ch1_hash = self.current_hash(alg);
        let mut msg = Vec::with_capacity(4 + ch1_hash.len());
        msg.push(HandshakeType::MessageHash as u8);
        msg.push(0);
        msg.push(0);
        msg.push(ch1_hash.len() as u8);
        msg.extend_from_slice(&ch1_hash);

        *self = Self::new();
        self.lock_algorithm(alg);
        self.update(&msg);
    }
}

/// RFC 8446 Section 7.1 TLS 1.3 key schedule state machine (zeroized on drop).
#[derive(Clone)]
pub struct KeySchedule {
    suite: CipherSuite,
    early_secret: Vec<u8>,
    handshake_secret: Vec<u8>,
    master_secret: Vec<u8>,
}

impl std::fmt::Debug for KeySchedule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeySchedule")
            .field("suite", &self.suite)
            .field("has_handshake_secret", &!self.handshake_secret.is_empty())
            .field("has_master_secret", &!self.master_secret.is_empty())
            .finish()
    }
}

impl Drop for KeySchedule {
    fn drop(&mut self) {
        zeroize_vec(&mut self.early_secret);
        zeroize_vec(&mut self.handshake_secret);
        zeroize_vec(&mut self.master_secret);
    }
}

impl KeySchedule {
    /// Initializes the key schedule for a non-PSK handshake (`Early Secret = HKDF-Extract(0, 0)`).
    #[must_use]
    pub fn new(suite: CipherSuite) -> Self {
        let alg = suite.hash_alg();
        let zero = vec![0u8; alg.digest_len()];
        let early_secret = hkdf_extract(alg, &zero, &zero);
        Self {
            suite,
            early_secret,
            handshake_secret: Vec::new(),
            master_secret: Vec::new(),
        }
    }

    #[must_use]
    pub const fn suite(&self) -> CipherSuite {
        self.suite
    }

    #[must_use]
    pub fn early_secret(&self) -> &[u8] {
        &self.early_secret
    }

    #[must_use]
    pub fn handshake_secret(&self) -> &[u8] {
        &self.handshake_secret
    }

    #[must_use]
    pub fn master_secret(&self) -> &[u8] {
        &self.master_secret
    }

    /// Computes `Derive-Secret(Early Secret, "derived", "")` and extracts the `Handshake Secret`.
    pub fn advance_to_handshake(&mut self, shared_secret: &[u8]) -> Result<Vec<u8>, Tls13Error> {
        let alg = self.suite.hash_alg();
        let empty = empty_transcript_hash(alg);
        let derived = derive_secret_from_hash(alg, &self.early_secret, b"derived", &empty)?;
        self.handshake_secret = hkdf_extract(alg, &derived, shared_secret);
        Ok(self.handshake_secret.clone())
    }

    /// Derives `(client_handshake_traffic_secret, server_handshake_traffic_secret)`.
    pub fn handshake_traffic_secrets(
        &self,
        transcript_hash_ch_sh: &[u8],
    ) -> Result<(Vec<u8>, Vec<u8>), Tls13Error> {
        if self.handshake_secret.is_empty() {
            return Err(Tls13Error::InvalidState);
        }
        let alg = self.suite.hash_alg();
        let client_hs = derive_secret_from_hash(
            alg,
            &self.handshake_secret,
            b"c hs traffic",
            transcript_hash_ch_sh,
        )?;
        let server_hs = derive_secret_from_hash(
            alg,
            &self.handshake_secret,
            b"s hs traffic",
            transcript_hash_ch_sh,
        )?;
        Ok((client_hs, server_hs))
    }

    /// Computes `Derive-Secret(Handshake Secret, "derived", "")` and extracts the `Master Secret`.
    pub fn advance_to_master(&mut self) -> Result<Vec<u8>, Tls13Error> {
        if self.handshake_secret.is_empty() {
            return Err(Tls13Error::InvalidState);
        }
        let alg = self.suite.hash_alg();
        let empty = empty_transcript_hash(alg);
        let derived = derive_secret_from_hash(alg, &self.handshake_secret, b"derived", &empty)?;
        let zero = vec![0u8; alg.digest_len()];
        self.master_secret = hkdf_extract(alg, &derived, &zero);
        Ok(self.master_secret.clone())
    }

    /// Derives `(client_application_traffic_secret_0, server_application_traffic_secret_0)`.
    pub fn application_traffic_secrets(
        &self,
        transcript_hash_ch_sf: &[u8],
    ) -> Result<(Vec<u8>, Vec<u8>), Tls13Error> {
        if self.master_secret.is_empty() {
            return Err(Tls13Error::InvalidState);
        }
        let alg = self.suite.hash_alg();
        let client_ap = derive_secret_from_hash(
            alg,
            &self.master_secret,
            b"c ap traffic",
            transcript_hash_ch_sf,
        )?;
        let server_ap = derive_secret_from_hash(
            alg,
            &self.master_secret,
            b"s ap traffic",
            transcript_hash_ch_sf,
        )?;
        Ok((client_ap, server_ap))
    }
}

// ============================================================================
// RFC 8446 Section 5.2 AEAD Record Layer & Streaming Framer
// ============================================================================

/// TLS 1.3 AEAD record protector for one traffic direction.
pub struct RecordCipher {
    suite: CipherSuite,
    aes_key: AesKey,
    iv: [u8; TLS13_IV_LEN],
    traffic_secret: Vec<u8>,
    seq: u64,
}

impl std::fmt::Debug for RecordCipher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecordCipher")
            .field("suite", &self.suite)
            .field("seq", &self.seq)
            .finish()
    }
}

impl Drop for RecordCipher {
    fn drop(&mut self) {
        self.iv.fill(0);
        std::hint::black_box(&self.iv);
        zeroize_vec(&mut self.traffic_secret);
    }
}

impl RecordCipher {
    /// Initializes a record cipher from a TLS 1.3 traffic secret.
    pub fn from_traffic_secret(
        suite: CipherSuite,
        traffic_secret: Vec<u8>,
    ) -> Result<Self, Tls13Error> {
        let keys = derive_traffic_keys(suite, &traffic_secret)?;
        let aes_key = AesKey::new(&keys.key).map_err(|_| Tls13Error::CryptoError)?;
        Ok(Self {
            suite,
            aes_key,
            iv: keys.iv,
            traffic_secret,
            seq: 0,
        })
    }

    #[must_use]
    pub const fn sequence_number(&self) -> u64 {
        self.seq
    }

    /// Computes RFC 8446 Section 5.3 per-record nonce: `iv XOR pad_left_12(be_u64(seq))`.
    #[must_use]
    pub fn compute_nonce(&self, seq: u64) -> [u8; TLS13_IV_LEN] {
        let mut nonce = self.iv;
        let seq_be = seq.to_be_bytes();
        for i in 0..8 {
            nonce[4 + i] ^= seq_be[i];
        }
        nonce
    }

    /// Encrypts a `TLSInnerPlaintext` (`payload || content_type || zeros`) into a `TLSCiphertext` wire record.
    pub fn encrypt_record(
        &mut self,
        content_type: ContentType,
        payload: &[u8],
        zero_pad_len: usize,
    ) -> Result<Vec<u8>, Tls13Error> {
        if self.seq == u64::MAX {
            return Err(Tls13Error::SequenceOverflow);
        }
        let inner_body_len = payload
            .len()
            .checked_add(zero_pad_len)
            .ok_or(Tls13Error::RecordOverflow)?;
        if inner_body_len > MAX_RECORD_PLAINTEXT_LEN {
            return Err(Tls13Error::RecordOverflow);
        }
        let inner_len = inner_body_len + 1;
        let cipher_len = inner_len
            .checked_add(AEAD_TAG_LEN)
            .ok_or(Tls13Error::RecordOverflow)?;
        if cipher_len > MAX_RECORD_CIPHERTEXT_LEN {
            return Err(Tls13Error::RecordOverflow);
        }

        let mut inner = Vec::with_capacity(inner_len);
        inner.extend_from_slice(payload);
        inner.push(content_type as u8);
        if zero_pad_len > 0 {
            inner.resize(inner_len, 0u8);
        }

        let cipher_len_u16 = u16::try_from(cipher_len).map_err(|_| Tls13Error::RecordOverflow)?;
        let mut header = [0u8; TLS_RECORD_HEADER_LEN];
        header[0] = ContentType::ApplicationData as u8;
        header[1..3].copy_from_slice(&TLS_LEGACY_VERSION.to_be_bytes());
        header[3..5].copy_from_slice(&cipher_len_u16.to_be_bytes());

        let nonce = self.compute_nonce(self.seq);
        let enc_res = aes_gcm_encrypt(&self.aes_key, &nonce, &header, &inner, AEAD_TAG_LEN);
        zeroize_vec(&mut inner);
        let (ct, tag) = enc_res.map_err(|_| Tls13Error::CryptoError)?;

        self.seq += 1;

        let mut record = Vec::with_capacity(TLS_RECORD_HEADER_LEN + ct.len() + AEAD_TAG_LEN);
        record.extend_from_slice(&header);
        record.extend_from_slice(&ct);
        record.extend_from_slice(&tag);
        Ok(record)
    }

    /// Decrypts a complete `TLSCiphertext` wire record and strips TLS 1.3 inner padding.
    pub fn decrypt_record(&mut self, record: &[u8]) -> Result<(ContentType, Vec<u8>), Tls13Error> {
        if record.len() < TLS_RECORD_HEADER_LEN {
            return Err(Tls13Error::DecodeError("record header truncated"));
        }
        let header = &record[..TLS_RECORD_HEADER_LEN];
        if header[0] != ContentType::ApplicationData as u8 {
            return Err(Tls13Error::UnexpectedMessage(
                "encrypted record outer type is not application_data",
            ));
        }
        let legacy_ver = u16::from_be_bytes([header[1], header[2]]);
        if legacy_ver != TLS_LEGACY_VERSION {
            return Err(Tls13Error::DecodeError(
                "encrypted record legacy version mismatch",
            ));
        }
        let frag_len = u16::from_be_bytes([header[3], header[4]]) as usize;
        // RFC 8446 Section 5.2: TLSCiphertext must contain at least 1 inner content type byte
        // plus the AEAD authentication tag.
        if !(AEAD_TAG_LEN + 1..=MAX_RECORD_CIPHERTEXT_LEN).contains(&frag_len) {
            return Err(Tls13Error::RecordOverflow);
        }
        if record.len() != TLS_RECORD_HEADER_LEN + frag_len {
            return Err(Tls13Error::DecodeError("record length mismatch"));
        }
        if self.seq == u64::MAX {
            return Err(Tls13Error::SequenceOverflow);
        }

        let frag = &record[TLS_RECORD_HEADER_LEN..];
        let ct_len = frag_len - AEAD_TAG_LEN;
        let ct = &frag[..ct_len];
        let tag = &frag[ct_len..];

        let nonce = self.compute_nonce(self.seq);
        let mut inner = aes_gcm_decrypt(&self.aes_key, &nonce, header, ct, tag)
            .map_err(|_| Tls13Error::BadRecordMac)?;

        self.seq += 1;

        while inner.last() == Some(&0) {
            inner.pop();
        }
        let Some(ct_byte) = inner.pop() else {
            return Err(Tls13Error::UnexpectedMessage("all-zero TLSInnerPlaintext"));
        };
        let inner_type = ContentType::from_u8(ct_byte)
            .ok_or(Tls13Error::UnexpectedMessage("unknown inner content type"))?;
        if inner.len() > MAX_RECORD_PLAINTEXT_LEN {
            return Err(Tls13Error::RecordOverflow);
        }
        Ok((inner_type, inner))
    }

    /// Rekeys this record cipher via RFC 8446 Section 7.2 `KeyUpdate` and resets `seq` to `0`.
    pub fn rekey(&mut self) -> Result<(), Tls13Error> {
        let next_secret = update_traffic_secret(self.suite.hash_alg(), &self.traffic_secret)?;
        let next_keys = derive_traffic_keys(self.suite, &next_secret)?;
        let next_aes = AesKey::new(&next_keys.key).map_err(|_| Tls13Error::CryptoError)?;
        zeroize_vec(&mut self.traffic_secret);
        self.iv.fill(0);
        self.traffic_secret = next_secret;
        self.aes_key = next_aes;
        self.iv = next_keys.iv;
        self.seq = 0;
        Ok(())
    }

    /// Forces `seq` to a boundary value for overflow safety testing.
    #[cfg(test)]
    fn set_sequence_for_test(&mut self, seq: u64) {
        self.seq = seq;
    }
}

/// Fallibly wraps a plaintext TLS record fragment with the 5-byte record header,
/// returning [`Tls13Error::RecordOverflow`] if `payload.len() > u16::MAX`.
pub fn try_frame_plaintext_record(
    content_type: ContentType,
    version: u16,
    payload: &[u8],
) -> Result<Vec<u8>, Tls13Error> {
    let len_u16 = u16::try_from(payload.len()).map_err(|_| Tls13Error::RecordOverflow)?;
    let mut out = Vec::with_capacity(TLS_RECORD_HEADER_LEN + payload.len());
    out.push(content_type as u8);
    out.extend_from_slice(&version.to_be_bytes());
    out.extend_from_slice(&len_u16.to_be_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

/// Wraps a plaintext TLS record fragment with the 5-byte record header.
///
/// # Panics
/// Panics if `payload.len() > u16::MAX` (use [`try_frame_plaintext_record`] for untrusted lengths).
#[must_use]
pub fn frame_plaintext_record(content_type: ContentType, version: u16, payload: &[u8]) -> Vec<u8> {
    try_frame_plaintext_record(content_type, version, payload)
        .expect("TLS plaintext record payload exceeds u16::MAX")
}

/// Bounded streaming TLS record framer that splits arbitrary byte chunks into raw records.
#[derive(Debug, Default)]
pub struct RecordFramer {
    buf: Vec<u8>,
}

impl RecordFramer {
    #[must_use]
    pub const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<(), Tls13Error> {
        let new_len = self
            .buf
            .len()
            .checked_add(bytes.len())
            .ok_or(Tls13Error::BufferLimitExceeded)?;
        if new_len > MAX_FRAMER_BUFFER_LEN {
            return Err(Tls13Error::BufferLimitExceeded);
        }
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    /// Pops the next complete raw TLS record (including its 5-byte header), if available.
    pub fn next_record(&mut self) -> Result<Option<(ContentType, Vec<u8>)>, Tls13Error> {
        if self.buf.len() < TLS_RECORD_HEADER_LEN {
            return Ok(None);
        }
        let ct = ContentType::from_u8(self.buf[0])
            .ok_or(Tls13Error::DecodeError("invalid record content type"))?;
        let ver_major = self.buf[1];
        if ver_major != 0x03 {
            return Err(Tls13Error::UnsupportedVersion);
        }
        let len = u16::from_be_bytes([self.buf[3], self.buf[4]]) as usize;
        // RFC 8446 Section 5.1: plaintext records MUST NOT exceed 2^14 bytes (16384).
        // ApplicationData carries TLSCiphertext in TLS 1.3 and may reach 16384 + 256 bytes.
        let max_len = if ct == ContentType::ApplicationData {
            MAX_RECORD_CIPHERTEXT_LEN
        } else {
            MAX_RECORD_PLAINTEXT_LEN
        };
        if len > max_len {
            return Err(Tls13Error::RecordOverflow);
        }
        let total = TLS_RECORD_HEADER_LEN + len;
        if self.buf.len() < total {
            return Ok(None);
        }
        let record: Vec<u8> = self.buf.drain(..total).collect();
        Ok(Some((ct, record)))
    }
}

// ============================================================================
// Bounded Wire Reader / Writer & Minimal ASN.1 DER SPKI / ECDSA Decoder
// ============================================================================

#[derive(Clone, Copy)]
struct WireReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8, Tls13Error> {
        let &b = self
            .data
            .get(self.pos)
            .ok_or(Tls13Error::DecodeError("unexpected end of input (u8)"))?;
        self.pos += 1;
        Ok(b)
    }

    fn read_u16(&mut self) -> Result<u16, Tls13Error> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u24(&mut self) -> Result<usize, Tls13Error> {
        let b = self.read_bytes(3)?;
        Ok(((b[0] as usize) << 16) | ((b[1] as usize) << 8) | (b[2] as usize))
    }

    fn read_u32(&mut self) -> Result<u32, Tls13Error> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], Tls13Error> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(Tls13Error::DecodeError("slice length overflow"))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(Tls13Error::DecodeError("unexpected end of input (bytes)"))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_vec_u8(&mut self) -> Result<&'a [u8], Tls13Error> {
        let len = self.read_u8()? as usize;
        self.read_bytes(len)
    }

    fn read_vec_u16(&mut self) -> Result<&'a [u8], Tls13Error> {
        let len = self.read_u16()? as usize;
        self.read_bytes(len)
    }

    fn read_vec_u24(&mut self) -> Result<&'a [u8], Tls13Error> {
        let len = self.read_u24()?;
        self.read_bytes(len)
    }

    fn expect_end(&self) -> Result<(), Tls13Error> {
        if self.pos == self.data.len() {
            Ok(())
        } else {
            Err(Tls13Error::DecodeError("trailing unexpected bytes"))
        }
    }
}

fn write_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn try_write_vec_u8(out: &mut Vec<u8>, bytes: &[u8]) -> Result<(), Tls13Error> {
    let len = u8::try_from(bytes.len()).map_err(|_| Tls13Error::InvalidParameter)?;
    out.push(len);
    out.extend_from_slice(bytes);
    Ok(())
}

fn try_write_vec_u16(out: &mut Vec<u8>, bytes: &[u8]) -> Result<(), Tls13Error> {
    let len = u16::try_from(bytes.len()).map_err(|_| Tls13Error::InvalidParameter)?;
    write_u16(out, len);
    out.extend_from_slice(bytes);
    Ok(())
}

#[cfg(test)]
fn write_vec_u8(out: &mut Vec<u8>, bytes: &[u8]) {
    out.push(bytes.len() as u8);
    out.extend_from_slice(bytes);
}

#[cfg(test)]
fn write_vec_u16(out: &mut Vec<u8>, bytes: &[u8]) {
    write_u16(out, bytes.len() as u16);
    out.extend_from_slice(bytes);
}

fn wrap_handshake(msg_type: HandshakeType, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + body.len());
    out.push(msg_type as u8);
    let len = body.len();
    out.push(((len >> 16) & 0xFF) as u8);
    out.push(((len >> 8) & 0xFF) as u8);
    out.push((len & 0xFF) as u8);
    out.extend_from_slice(body);
    out
}

/// Minimal bounded ASN.1 DER TLV reader.
#[derive(Clone, Copy)]
struct DerReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> DerReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    const fn is_empty(&self) -> bool {
        self.pos >= self.data.len()
    }

    fn read_tlv(&mut self, expected_tag: u8) -> Result<&'a [u8], Tls13Error> {
        let &tag = self
            .data
            .get(self.pos)
            .ok_or(Tls13Error::DecodeError("DER truncated tag"))?;
        if tag != expected_tag {
            return Err(Tls13Error::DecodeError("DER unexpected tag"));
        }
        self.pos += 1;
        let len = self.read_length()?;
        let end = self
            .pos
            .checked_add(len)
            .ok_or(Tls13Error::DecodeError("DER length overflow"))?;
        let val = self
            .data
            .get(self.pos..end)
            .ok_or(Tls13Error::DecodeError("DER truncated value"))?;
        self.pos = end;
        Ok(val)
    }

    fn read_tlv_with_header(&mut self, expected_tag: u8) -> Result<&'a [u8], Tls13Error> {
        let start = self.pos;
        let _ = self.read_tlv(expected_tag)?;
        Ok(&self.data[start..self.pos])
    }

    fn read_any_tlv(&mut self) -> Result<(u8, &'a [u8]), Tls13Error> {
        let &tag = self
            .data
            .get(self.pos)
            .ok_or(Tls13Error::DecodeError("DER truncated tag"))?;
        self.pos += 1;
        let len = self.read_length()?;
        let end = self
            .pos
            .checked_add(len)
            .ok_or(Tls13Error::DecodeError("DER length overflow"))?;
        let val = self
            .data
            .get(self.pos..end)
            .ok_or(Tls13Error::DecodeError("DER truncated value"))?;
        self.pos = end;
        Ok((tag, val))
    }

    fn read_length(&mut self) -> Result<usize, Tls13Error> {
        let &first = self
            .data
            .get(self.pos)
            .ok_or(Tls13Error::DecodeError("DER truncated length"))?;
        self.pos += 1;
        if first < 0x80 {
            return Ok(first as usize);
        }
        let num_bytes = (first & 0x7F) as usize;
        if num_bytes == 0 || num_bytes > 4 {
            return Err(Tls13Error::DecodeError("DER invalid length encoding"));
        }
        let mut len = 0usize;
        for i in 0..num_bytes {
            let &b = self
                .data
                .get(self.pos)
                .ok_or(Tls13Error::DecodeError("DER truncated long length"))?;
            self.pos += 1;
            // X.690 Section 10.1: DER long-form length MUST be minimal (no leading 0x00).
            if i == 0 && b == 0 {
                return Err(Tls13Error::DecodeError("DER non-canonical length"));
            }
            len = (len << 8) | (b as usize);
        }
        if len < 0x80 {
            return Err(Tls13Error::DecodeError("DER non-canonical short length"));
        }
        Ok(len)
    }
}

/// OID `1.2.840.10045.2.1` (`ecPublicKey`).
const OID_EC_PUBLIC_KEY: &[u8] = &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01];
/// OID `1.2.840.10045.3.1.7` (`secp256r1` / `prime256v1`).
const OID_SECP256R1: &[u8] = &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07];
/// OID `1.2.840.113549.1.1.1` (`rsaEncryption`).
const OID_RSA_ENCRYPTION: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x01];
/// OID `1.2.840.10045.4.3.2` (`ecdsa-with-SHA256`).
const OID_ECDSA_WITH_SHA256: &[u8] = &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02];
/// OID `1.2.840.113549.1.1.11` (`sha256WithRSAEncryption`).
const OID_SHA256_WITH_RSA: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x0B];
/// OID `1.2.840.113549.1.1.12` (`sha384WithRSAEncryption`).
const OID_SHA384_WITH_RSA: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x0C];
/// OID `1.2.840.113549.1.1.13` (`sha512WithRSAEncryption`).
const OID_SHA512_WITH_RSA: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x0D];
/// OID `1.2.840.113549.1.1.10` (`id-RSASSA-PSS`).
const OID_RSASSA_PSS: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x0A];
/// OID `2.16.840.1.101.3.4.2.1` (`id-sha256`).
const OID_SHA256: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01];
/// OID `2.16.840.1.101.3.4.2.2` (`id-sha384`).
const OID_SHA384: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x02];
/// OID `2.16.840.1.101.3.4.2.3` (`id-sha512`).
const OID_SHA512: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x03];
/// OID `2.5.4.3` (`commonName`).
const OID_COMMON_NAME: &[u8] = &[0x55, 0x04, 0x03];
/// OID `2.5.29.17` (`subjectAltName`).
const OID_SUBJECT_ALT_NAME: &[u8] = &[0x55, 0x1D, 0x11];
/// OID `2.5.29.19` (`basicConstraints`).
const OID_BASIC_CONSTRAINTS: &[u8] = &[0x55, 0x1D, 0x13];

/// Decoded leaf certificate public key extracted from X.509 DER `SubjectPublicKeyInfo`.
#[derive(Debug, Clone)]
pub enum CertificatePublicKey {
    EcP256 { x: [u8; 32], y: [u8; 32] },
    Rsa(RsaKey),
}

fn parse_der_positive_int_to_32(val: &[u8]) -> Result<[u8; 32], Tls13Error> {
    if val.is_empty() || (val[0] & 0x80) != 0 {
        return Err(Tls13Error::InvalidSignature);
    }
    if val.len() > 1 && val[0] == 0x00 && (val[1] & 0x80) == 0 {
        return Err(Tls13Error::InvalidSignature);
    }
    let trimmed = if val[0] == 0x00 { &val[1..] } else { val };
    if trimmed.is_empty() || trimmed.len() > 32 {
        return Err(Tls13Error::InvalidSignature);
    }
    let mut out = [0u8; 32];
    out[32 - trimmed.len()..].copy_from_slice(trimmed);
    Ok(out)
}

/// Parses an ASN.1 DER `Ecdsa-Sig-Value ::= SEQUENCE { r INTEGER, s INTEGER }` into `r || s`.
pub fn parse_der_ecdsa_p256_sig(der_sig: &[u8]) -> Result<[u8; 64], Tls13Error> {
    let mut outer = DerReader::new(der_sig);
    let seq = outer.read_tlv(0x30)?;
    if !outer.is_empty() {
        return Err(Tls13Error::InvalidSignature);
    }
    let mut inner = DerReader::new(seq);
    let r_bytes = inner.read_tlv(0x02)?;
    let s_bytes = inner.read_tlv(0x02)?;
    if !inner.is_empty() {
        return Err(Tls13Error::InvalidSignature);
    }
    let r = parse_der_positive_int_to_32(r_bytes)?;
    let s = parse_der_positive_int_to_32(s_bytes)?;
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r);
    sig[32..].copy_from_slice(&s);
    Ok(sig)
}

/// Extracts a supported public key from an X.509 DER certificate (`Certificate ::= SEQUENCE { TBSCertificate, ... }`).
pub fn extract_x509_spki_key(cert_der: &[u8]) -> Result<CertificatePublicKey, Tls13Error> {
    if cert_der.len() > MAX_X509_CERT_LEN {
        return Err(Tls13Error::InvalidCertificate(
            "certificate exceeds size limit",
        ));
    }
    let mut outer = DerReader::new(cert_der);
    let cert_seq = outer.read_tlv(0x30)?;
    if !outer.is_empty() {
        return Err(Tls13Error::InvalidCertificate("trailing bytes after cert"));
    }
    let mut cert = DerReader::new(cert_seq);
    let tbs = cert.read_tlv(0x30)?;
    let mut tbs_reader = DerReader::new(tbs);

    // Optional explicit [0] version tag
    let (tag, _first) = tbs_reader.read_any_tlv()?;
    if tag == 0xA0 {
        let _serial = tbs_reader.read_tlv(0x02)?;
    } else if tag != 0x02 {
        return Err(Tls13Error::InvalidCertificate("expected serialNumber"));
    }
    let _sig_alg = tbs_reader.read_tlv(0x30)?;
    let _issuer = tbs_reader.read_tlv(0x30)?;
    let _validity = tbs_reader.read_tlv(0x30)?;
    let _subject = tbs_reader.read_tlv(0x30)?;
    let spki = tbs_reader.read_tlv(0x30)?;
    parse_spki(spki)
}

fn parse_spki(spki_body: &[u8]) -> Result<CertificatePublicKey, Tls13Error> {
    let mut r = DerReader::new(spki_body);
    let alg_id = r.read_tlv(0x30)?;
    let bit_string = r.read_tlv(0x03)?;
    if !r.is_empty() {
        return Err(Tls13Error::InvalidCertificate("trailing SPKI bytes"));
    }
    if bit_string.is_empty() || bit_string[0] != 0x00 {
        return Err(Tls13Error::InvalidCertificate("invalid SPKI BIT STRING"));
    }
    let key_bytes = &bit_string[1..];

    let mut alg_r = DerReader::new(alg_id);
    let oid = alg_r.read_tlv(0x06)?;

    if oid == OID_EC_PUBLIC_KEY {
        let curve_oid = alg_r.read_tlv(0x06)?;
        if !alg_r.is_empty() {
            return Err(Tls13Error::InvalidCertificate(
                "trailing EC SPKI algorithm parameters",
            ));
        }
        if curve_oid != OID_SECP256R1 {
            return Err(Tls13Error::InvalidCertificate("unsupported EC curve OID"));
        }
        if key_bytes.len() != 65 || key_bytes[0] != 0x04 {
            return Err(Tls13Error::InvalidCertificate(
                "expected uncompressed P-256 point",
            ));
        }
        let mut x = [0u8; 32];
        let mut y = [0u8; 32];
        x.copy_from_slice(&key_bytes[1..33]);
        y.copy_from_slice(&key_bytes[33..65]);
        Ok(CertificatePublicKey::EcP256 { x, y })
    } else if oid == OID_RSA_ENCRYPTION {
        let mut rsa_outer = DerReader::new(key_bytes);
        let rsa_seq = rsa_outer.read_tlv(0x30)?;
        if !rsa_outer.is_empty() {
            return Err(Tls13Error::InvalidCertificate("trailing RSA SPKI bytes"));
        }
        let mut rsa_r = DerReader::new(rsa_seq);
        let n_raw = rsa_r.read_tlv(0x02)?;
        let e_raw = rsa_r.read_tlv(0x02)?;
        if !rsa_r.is_empty() {
            return Err(Tls13Error::InvalidCertificate(
                "trailing RSA public key fields",
            ));
        }
        if n_raw.is_empty()
            || e_raw.is_empty()
            || (n_raw[0] & 0x80) != 0
            || (e_raw[0] & 0x80) != 0
            || (n_raw.len() > 1 && n_raw[0] == 0x00 && (n_raw[1] & 0x80) == 0)
            || (e_raw.len() > 1 && e_raw[0] == 0x00 && (e_raw[1] & 0x80) == 0)
        {
            return Err(Tls13Error::InvalidCertificate("invalid RSA integers"));
        }
        let n_bytes = if n_raw[0] == 0x00 { &n_raw[1..] } else { n_raw };
        let e_bytes = if e_raw[0] == 0x00 { &e_raw[1..] } else { e_raw };
        if n_bytes.is_empty()
            || e_bytes.is_empty()
            || e_bytes.len() > MAX_RSA_EXPONENT_BYTES
            || (e_bytes.len() == 1 && e_bytes[0] < 3)
            || e_bytes.last().map_or(true, |b| (b & 1) == 0)
        {
            return Err(Tls13Error::InvalidCertificate("invalid RSA exponent"));
        }
        let bit_len = n_bytes
            .len()
            .checked_mul(8)
            .and_then(|bits| u32::try_from(bits).ok())
            .ok_or(Tls13Error::InvalidCertificate("invalid RSA modulus"))?;
        if !(512..=4096).contains(&bit_len) || n_bytes.last().map_or(true, |b| (b & 1) == 0) {
            return Err(Tls13Error::InvalidCertificate("invalid RSA modulus"));
        }
        let n = BigUint::from_be_bytes(n_bytes);
        let e = BigUint::from_be_bytes(e_bytes);
        Ok(CertificatePublicKey::Rsa(RsaKey {
            bit_len,
            n,
            e,
            d: None,
            p: None,
            q: None,
            dp: None,
            dq: None,
            qinv: None,
        }))
    } else {
        Err(Tls13Error::InvalidCertificate(
            "unsupported SPKI algorithm OID",
        ))
    }
}

/// Builds the RFC 8446 Section 4.4.3 message signed by the server in `CertificateVerify`.
#[must_use]
pub fn build_server_cert_verify_message(transcript_hash: &[u8]) -> Vec<u8> {
    let mut msg =
        Vec::with_capacity(64 + SERVER_CERT_VERIFY_CONTEXT.len() + 1 + transcript_hash.len());
    msg.resize(64, 0x20u8);
    msg.extend_from_slice(SERVER_CERT_VERIFY_CONTEXT);
    msg.push(0x00);
    msg.extend_from_slice(transcript_hash);
    msg
}

/// Verifies a server `CertificateVerify` signature against the leaf certificate public key.
pub fn verify_server_cert_verify(
    leaf_key: &CertificatePublicKey,
    scheme: SignatureScheme,
    transcript_hash: &[u8],
    signature: &[u8],
) -> Result<(), Tls13Error> {
    let signed_content = build_server_cert_verify_message(transcript_hash);
    match (leaf_key, scheme) {
        (CertificatePublicKey::EcP256 { x, y }, SignatureScheme::EcdsaSecp256r1Sha256) => {
            let digest = HashAlg::Sha256.digest(&signed_content);
            let rs = parse_der_ecdsa_p256_sig(signature)?;
            if ecdsa_p256_verify_hash(x, y, &digest, &rs) {
                Ok(())
            } else {
                Err(Tls13Error::InvalidSignature)
            }
        }
        (CertificatePublicKey::Rsa(rsa), SignatureScheme::RsaPssRsaeSha256) => {
            let digest = HashAlg::Sha256.digest(&signed_content);
            if rsa.verify_pss(
                HashAlg::Sha256,
                &digest,
                HashAlg::Sha256.digest_len(),
                signature,
            ) {
                Ok(())
            } else {
                Err(Tls13Error::InvalidSignature)
            }
        }
        (CertificatePublicKey::Rsa(rsa), SignatureScheme::RsaPssRsaeSha384) => {
            let digest = HashAlg::Sha384.digest(&signed_content);
            if rsa.verify_pss(
                HashAlg::Sha384,
                &digest,
                HashAlg::Sha384.digest_len(),
                signature,
            ) {
                Ok(())
            } else {
                Err(Tls13Error::InvalidSignature)
            }
        }
        _ => Err(Tls13Error::UnsupportedSignatureScheme),
    }
}

// ============================================================================
// Pure-Rust X.509 v3 Parsing, RFC 6125 Hostname & Chain Verification
// ============================================================================

/// Signature algorithm extracted from an X.509 certificate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum X509SignatureAlgorithm {
    EcdsaSha256,
    RsaPkcs1Sha256,
    RsaPkcs1Sha384,
    RsaPkcs1Sha512,
    RsaPss { hash: HashAlg, salt_len: usize },
}

/// Parsed X.509 v3 certificate fields needed for hostname, validity, and chain checks.
#[derive(Debug, Clone)]
pub struct ParsedX509Certificate {
    pub raw_der: Vec<u8>,
    pub tbs_der: Vec<u8>,
    pub sig_alg: X509SignatureAlgorithm,
    pub signature_bytes: Vec<u8>,
    pub issuer_raw: Vec<u8>,
    pub subject_raw: Vec<u8>,
    pub subject_cn: Option<String>,
    pub not_before_unix: i64,
    pub not_after_unix: i64,
    pub spki: CertificatePublicKey,
    pub san_dns: Vec<String>,
    pub san_ips: Vec<std::net::IpAddr>,
    pub has_san_extension: bool,
    pub is_ca: bool,
    pub path_len_constraint: Option<u32>,
}

/// Trust store holding explicitly trusted root CA certificates (empty by default).
#[derive(Debug, Clone, Default)]
pub struct Tls13TrustStore {
    roots: Vec<ParsedX509Certificate>,
}

impl Tls13TrustStore {
    /// Creates an empty trust store that rejects all unpinned certificates.
    #[must_use]
    pub const fn empty() -> Self {
        Self { roots: Vec::new() }
    }

    /// Creates a trust store seeded with a single DER-encoded root CA certificate.
    pub fn with_root_der(root_der: &[u8]) -> Result<Self, Tls13Error> {
        let mut store = Self::empty();
        store.add_root_der(root_der)?;
        Ok(store)
    }

    /// Parses and appends a DER-encoded root CA certificate to this trust store.
    pub fn add_root_der(&mut self, root_der: &[u8]) -> Result<(), Tls13Error> {
        let cert = parse_x509_certificate(root_der)?;
        self.roots.push(cert);
        Ok(())
    }

    /// Returns `true` when no trusted root certificates are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }

    /// Returns the number of registered root CA certificates.
    #[must_use]
    pub fn len(&self) -> usize {
        self.roots.len()
    }

    /// Returns the parsed trusted root certificates.
    #[must_use]
    pub fn roots(&self) -> &[ParsedX509Certificate] {
        &self.roots
    }
}

/// Returns the current host wall-clock timestamp in Unix seconds.
#[must_use]
pub fn current_unix_timestamp() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

fn parse_ascii_digits(bytes: &[u8]) -> Result<i64, Tls13Error> {
    let mut val = 0i64;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return Err(Tls13Error::InvalidCertificate("non-digit in X.509 time"));
        }
        val = val * 10 + i64::from(b - b'0');
    }
    Ok(val)
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Converts a UTC Gregorian civil date (`year`, `month` 1..=12, `day` 1..=31) to days since 1970-01-01.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = month + if month > 2 { -3 } else { 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn parse_x509_time(tag: u8, bytes: &[u8]) -> Result<i64, Tls13Error> {
    let (year, rest) = match tag {
        // UTCTime: YYMMDDHHMMSSZ (RFC 5280 Section 4.1.2.5.1)
        0x17 => {
            if bytes.len() != 13 || bytes[12] != b'Z' {
                return Err(Tls13Error::InvalidCertificate("malformed UTCTime"));
            }
            let yy = parse_ascii_digits(&bytes[0..2])?;
            let year = if yy >= 50 { 1900 + yy } else { 2000 + yy };
            (year, &bytes[2..12])
        }
        // GeneralizedTime: YYYYMMDDHHMMSSZ (RFC 5280 Section 4.1.2.5.2)
        0x18 => {
            if bytes.len() != 15 || bytes[14] != b'Z' {
                return Err(Tls13Error::InvalidCertificate("malformed GeneralizedTime"));
            }
            let year = parse_ascii_digits(&bytes[0..4])?;
            (year, &bytes[4..14])
        }
        _ => return Err(Tls13Error::InvalidCertificate("invalid X.509 time tag")),
    };

    let month = parse_ascii_digits(&rest[0..2])?;
    let day = parse_ascii_digits(&rest[2..4])?;
    let hour = parse_ascii_digits(&rest[4..6])?;
    let minute = parse_ascii_digits(&rest[6..8])?;
    let second = parse_ascii_digits(&rest[8..10])?;

    let max_day = days_in_month(year, month);
    if max_day == 0 || day < 1 || day > max_day || hour > 23 || minute > 59 || second > 59 {
        return Err(Tls13Error::InvalidCertificate("out-of-range X.509 time"));
    }
    let days = days_from_civil(year, month, day);
    Ok(days * 86_400 + hour * 3_600 + minute * 60 + second)
}

fn parse_der_small_uint(bytes: &[u8]) -> Result<u32, Tls13Error> {
    if bytes.is_empty() || (bytes[0] & 0x80) != 0 {
        return Err(Tls13Error::InvalidCertificate("invalid DER integer"));
    }
    if bytes.len() > 1 && bytes[0] == 0x00 && (bytes[1] & 0x80) == 0 {
        return Err(Tls13Error::InvalidCertificate("non-canonical DER integer"));
    }
    let trimmed = if bytes.len() > 1 && bytes[0] == 0x00 {
        &bytes[1..]
    } else {
        bytes
    };
    if trimmed.len() > 4 {
        return Err(Tls13Error::InvalidCertificate("DER integer overflow"));
    }
    let mut out = 0u32;
    for &b in trimmed {
        out = (out << 8) | u32::from(b);
    }
    Ok(out)
}

fn parse_hash_alg_oid(oid: &[u8]) -> Result<HashAlg, Tls13Error> {
    if oid == OID_SHA256 {
        Ok(HashAlg::Sha256)
    } else if oid == OID_SHA384 {
        Ok(HashAlg::Sha384)
    } else if oid == OID_SHA512 {
        Ok(HashAlg::Sha512)
    } else {
        Err(Tls13Error::InvalidCertificate("unsupported hash OID"))
    }
}

fn parse_x509_sig_alg(alg_id_body: &[u8]) -> Result<X509SignatureAlgorithm, Tls13Error> {
    let mut r = DerReader::new(alg_id_body);
    let oid = r.read_tlv(0x06)?;
    if oid == OID_ECDSA_WITH_SHA256 {
        Ok(X509SignatureAlgorithm::EcdsaSha256)
    } else if oid == OID_SHA256_WITH_RSA {
        Ok(X509SignatureAlgorithm::RsaPkcs1Sha256)
    } else if oid == OID_SHA384_WITH_RSA {
        Ok(X509SignatureAlgorithm::RsaPkcs1Sha384)
    } else if oid == OID_SHA512_WITH_RSA {
        Ok(X509SignatureAlgorithm::RsaPkcs1Sha512)
    } else if oid == OID_RSASSA_PSS {
        // RFC 4055 RSASSA-PSS-params defaults: SHA-1 unless specified; we require SHA-256/384/512.
        if r.is_empty() {
            return Err(Tls13Error::InvalidCertificate(
                "missing RSASSA-PSS parameters",
            ));
        }
        let params_seq = r.read_tlv(0x30)?;
        if !r.is_empty() {
            return Err(Tls13Error::InvalidCertificate(
                "trailing RSASSA-PSS parameters",
            ));
        }
        let mut pr = DerReader::new(params_seq);
        let mut hash = HashAlg::Sha256;
        let mut saw_hash = false;
        let mut salt_len: Option<usize> = None;
        while !pr.is_empty() {
            let (tag, val) = pr.read_any_tlv()?;
            match tag {
                // [0] hashAlgorithm
                0xA0 => {
                    if saw_hash {
                        return Err(Tls13Error::InvalidCertificate(
                            "duplicate RSASSA-PSS hashAlgorithm",
                        ));
                    }
                    saw_hash = true;
                    let mut hr = DerReader::new(val);
                    let h_alg = hr.read_tlv(0x30)?;
                    if !hr.is_empty() {
                        return Err(Tls13Error::InvalidCertificate(
                            "trailing RSASSA-PSS hashAlgorithm bytes",
                        ));
                    }
                    let mut h_oid_r = DerReader::new(h_alg);
                    let h_oid = h_oid_r.read_tlv(0x06)?;
                    hash = parse_hash_alg_oid(h_oid)?;
                }
                // [2] saltLength
                0xA2 => {
                    if salt_len.is_some() {
                        return Err(Tls13Error::InvalidCertificate(
                            "duplicate RSASSA-PSS saltLength",
                        ));
                    }
                    let mut sr = DerReader::new(val);
                    let sl_bytes = sr.read_tlv(0x02)?;
                    if !sr.is_empty() {
                        return Err(Tls13Error::InvalidCertificate(
                            "trailing RSASSA-PSS saltLength bytes",
                        ));
                    }
                    let sl = parse_der_small_uint(sl_bytes)? as usize;
                    if sl > 512 {
                        return Err(Tls13Error::InvalidCertificate(
                            "RSASSA-PSS saltLength exceeds limit",
                        ));
                    }
                    salt_len = Some(sl);
                }
                _ => {}
            }
        }
        let final_salt = salt_len.unwrap_or_else(|| hash.digest_len());
        Ok(X509SignatureAlgorithm::RsaPss {
            hash,
            salt_len: final_salt,
        })
    } else {
        Err(Tls13Error::InvalidCertificate(
            "unsupported X.509 signature algorithm",
        ))
    }
}

fn decode_der_string(tag: u8, bytes: &[u8]) -> Option<String> {
    match tag {
        // UTF8String, PrintableString, IA5String, T61String
        0x0C | 0x13 | 0x16 | 0x14 => std::str::from_utf8(bytes).ok().map(str::to_owned),
        // BMPString (UTF-16BE)
        0x1E if bytes.len() % 2 == 0 => {
            let units: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16(&units).ok()
        }
        _ => None,
    }
}

fn extract_subject_cn(subject_body: &[u8]) -> Option<String> {
    let mut rdn_seq = DerReader::new(subject_body);
    let mut last_cn = None;
    while !rdn_seq.is_empty() {
        let Ok(set_body) = rdn_seq.read_tlv(0x31) else {
            break;
        };
        let mut set_r = DerReader::new(set_body);
        while !set_r.is_empty() {
            let Ok(atv_body) = set_r.read_tlv(0x30) else {
                break;
            };
            let mut atv_r = DerReader::new(atv_body);
            let Ok(oid) = atv_r.read_tlv(0x06) else {
                continue;
            };
            if oid == OID_COMMON_NAME {
                if let Ok((val_tag, val_bytes)) = atv_r.read_any_tlv() {
                    if let Some(s) = decode_der_string(val_tag, val_bytes) {
                        last_cn = Some(s);
                    }
                }
            }
        }
    }
    last_cn
}

fn parse_san_extension(
    ext_val: &[u8],
    san_dns: &mut Vec<String>,
    san_ips: &mut Vec<std::net::IpAddr>,
) -> Result<(), Tls13Error> {
    let mut outer = DerReader::new(ext_val);
    let seq = outer.read_tlv(0x30)?;
    if !outer.is_empty() {
        return Err(Tls13Error::InvalidCertificate("trailing bytes in SAN"));
    }
    let mut r = DerReader::new(seq);
    while !r.is_empty() {
        if san_dns.len().saturating_add(san_ips.len()) >= MAX_X509_SAN_ENTRIES {
            return Err(Tls13Error::InvalidCertificate("too many SAN entries"));
        }
        let (tag, val) = r.read_any_tlv()?;
        match tag {
            // [2] dNSName (IA5String)
            0x82 => {
                if val.is_empty() || !val.is_ascii() || val.iter().any(|&b| b <= 0x20 || b == 0x7F)
                {
                    return Err(Tls13Error::InvalidCertificate("invalid SAN dNSName"));
                }
                let dns = std::str::from_utf8(val)
                    .map_err(|_| Tls13Error::InvalidCertificate("invalid SAN dNSName UTF-8"))?;
                san_dns.push(dns.to_owned());
            }
            // [7] iPAddress (4 bytes IPv4 or 16 bytes IPv6)
            0x87 => {
                if val.len() == 4 {
                    let mut octets = [0u8; 4];
                    octets.copy_from_slice(val);
                    san_ips.push(std::net::IpAddr::V4(std::net::Ipv4Addr::from(octets)));
                } else if val.len() == 16 {
                    let mut octets = [0u8; 16];
                    octets.copy_from_slice(val);
                    san_ips.push(std::net::IpAddr::V6(std::net::Ipv6Addr::from(octets)));
                } else {
                    return Err(Tls13Error::InvalidCertificate(
                        "invalid SAN iPAddress length",
                    ));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_basic_constraints(ext_val: &[u8]) -> Result<(bool, Option<u32>), Tls13Error> {
    let mut outer = DerReader::new(ext_val);
    let seq = outer.read_tlv(0x30)?;
    if !outer.is_empty() {
        return Err(Tls13Error::InvalidCertificate(
            "trailing bytes in BasicConstraints",
        ));
    }
    let mut r = DerReader::new(seq);
    let mut is_ca = false;
    let mut path_len = None;
    if !r.is_empty() {
        let (tag, val) = r.read_any_tlv()?;
        if tag == 0x01 {
            if val.len() != 1 {
                return Err(Tls13Error::InvalidCertificate(
                    "invalid BasicConstraints BOOLEAN",
                ));
            }
            is_ca = val[0] != 0x00;
            if !r.is_empty() {
                let pl_bytes = r.read_tlv(0x02)?;
                path_len = Some(parse_der_small_uint(pl_bytes)?);
            }
        } else if tag == 0x02 {
            path_len = Some(parse_der_small_uint(val)?);
        } else {
            return Err(Tls13Error::InvalidCertificate(
                "unexpected BasicConstraints field tag",
            ));
        }
        if !r.is_empty() {
            return Err(Tls13Error::InvalidCertificate(
                "trailing bytes in BasicConstraints sequence",
            ));
        }
    }
    Ok((is_ca, path_len))
}

/// Parses an X.509 v3 DER certificate into [`ParsedX509Certificate`].
pub fn parse_x509_certificate(cert_der: &[u8]) -> Result<ParsedX509Certificate, Tls13Error> {
    if cert_der.len() > MAX_X509_CERT_LEN {
        return Err(Tls13Error::InvalidCertificate(
            "certificate exceeds size limit",
        ));
    }
    let mut outer = DerReader::new(cert_der);
    let cert_seq = outer.read_tlv(0x30)?;
    if !outer.is_empty() {
        return Err(Tls13Error::InvalidCertificate("trailing bytes after cert"));
    }
    let mut cert = DerReader::new(cert_seq);
    let tbs_der = cert.read_tlv_with_header(0x30)?;
    let outer_sig_alg_body = cert.read_tlv(0x30)?;
    let sig_bit_str = cert.read_tlv(0x03)?;
    if !cert.is_empty() {
        return Err(Tls13Error::InvalidCertificate(
            "trailing bytes in certificate sequence",
        ));
    }
    if sig_bit_str.is_empty() || sig_bit_str[0] != 0x00 {
        return Err(Tls13Error::InvalidCertificate(
            "invalid certificate signature BIT STRING",
        ));
    }
    let sig_alg = parse_x509_sig_alg(outer_sig_alg_body)?;
    let signature_bytes = sig_bit_str[1..].to_vec();

    let mut tbs_outer = DerReader::new(tbs_der);
    let tbs_body = tbs_outer.read_tlv(0x30)?;
    let mut tbs_r = DerReader::new(tbs_body);

    // Optional explicit [0] version tag
    let (tag, _first) = tbs_r.read_any_tlv()?;
    if tag == 0xA0 {
        let _serial = tbs_r.read_tlv(0x02)?;
    } else if tag != 0x02 {
        return Err(Tls13Error::InvalidCertificate("expected serialNumber"));
    }
    let tbs_sig_alg_body = tbs_r.read_tlv(0x30)?;
    if tbs_sig_alg_body != outer_sig_alg_body {
        return Err(Tls13Error::InvalidCertificate(
            "TBS signature algorithm mismatch",
        ));
    }

    let issuer_raw = tbs_r.read_tlv_with_header(0x30)?.to_vec();

    let validity_body = tbs_r.read_tlv(0x30)?;
    let mut val_r = DerReader::new(validity_body);
    let (nb_tag, nb_bytes) = val_r.read_any_tlv()?;
    let (na_tag, na_bytes) = val_r.read_any_tlv()?;
    if !val_r.is_empty() {
        return Err(Tls13Error::InvalidCertificate(
            "trailing bytes in X.509 validity",
        ));
    }
    let not_before_unix = parse_x509_time(nb_tag, nb_bytes)?;
    let not_after_unix = parse_x509_time(na_tag, na_bytes)?;
    if not_before_unix > not_after_unix {
        return Err(Tls13Error::InvalidCertificate("inverted validity window"));
    }

    let subject_raw_slice = tbs_r.read_tlv_with_header(0x30)?;
    let mut subj_inner_r = DerReader::new(subject_raw_slice);
    let subj_body = subj_inner_r.read_tlv(0x30)?;
    let subject_cn = extract_subject_cn(subj_body);
    let subject_raw = subject_raw_slice.to_vec();

    let spki_body = tbs_r.read_tlv(0x30)?;
    let spki = parse_spki(spki_body)?;

    let mut san_dns = Vec::new();
    let mut san_ips = Vec::new();
    let mut has_san_extension = false;
    let mut has_basic_constraints = false;
    let mut is_ca = false;
    let mut path_len_constraint = None;

    let mut saw_extensions = false;
    while !tbs_r.is_empty() {
        let (ext_tag, ext_val) = tbs_r.read_any_tlv()?;
        if ext_tag == 0xA3 {
            if saw_extensions {
                return Err(Tls13Error::InvalidCertificate(
                    "duplicate X.509 extensions block",
                ));
            }
            saw_extensions = true;
            let mut exts_outer = DerReader::new(ext_val);
            let exts_seq = exts_outer.read_tlv(0x30)?;
            if !exts_outer.is_empty() {
                return Err(Tls13Error::InvalidCertificate(
                    "trailing bytes in X.509 extensions wrapper",
                ));
            }
            let mut exts_r = DerReader::new(exts_seq);
            let mut ext_count = 0usize;
            while !exts_r.is_empty() {
                ext_count += 1;
                if ext_count > MAX_X509_EXTENSIONS {
                    return Err(Tls13Error::InvalidCertificate("too many X.509 extensions"));
                }
                let ext_seq = exts_r.read_tlv(0x30)?;
                let mut er = DerReader::new(ext_seq);
                let oid = er.read_tlv(0x06)?;
                let (next_tag, next_val) = er.read_any_tlv()?;
                let octet_val = if next_tag == 0x01 {
                    if next_val.len() != 1 {
                        return Err(Tls13Error::InvalidCertificate(
                            "invalid X.509 extension critical flag",
                        ));
                    }
                    er.read_tlv(0x04)?
                } else if next_tag == 0x04 {
                    next_val
                } else {
                    return Err(Tls13Error::InvalidCertificate("invalid X.509 extension"));
                };
                if !er.is_empty() {
                    return Err(Tls13Error::InvalidCertificate(
                        "trailing bytes in X.509 extension",
                    ));
                }
                if oid == OID_SUBJECT_ALT_NAME {
                    if has_san_extension {
                        return Err(Tls13Error::InvalidCertificate("duplicate SAN extension"));
                    }
                    has_san_extension = true;
                    parse_san_extension(octet_val, &mut san_dns, &mut san_ips)?;
                } else if oid == OID_BASIC_CONSTRAINTS {
                    if has_basic_constraints {
                        return Err(Tls13Error::InvalidCertificate(
                            "duplicate BasicConstraints extension",
                        ));
                    }
                    has_basic_constraints = true;
                    let (ca, pl) = parse_basic_constraints(octet_val)?;
                    is_ca = ca;
                    path_len_constraint = pl;
                }
            }
        }
    }

    Ok(ParsedX509Certificate {
        raw_der: cert_der.to_vec(),
        tbs_der: tbs_der.to_vec(),
        sig_alg,
        signature_bytes,
        issuer_raw,
        subject_raw,
        subject_cn,
        not_before_unix,
        not_after_unix,
        spki,
        san_dns,
        san_ips,
        has_san_extension,
        is_ca,
        path_len_constraint,
    })
}

/// Matches a DNS pattern against a normalized host per RFC 6125 Section 6.4.3.
#[must_use]
pub fn match_dns_name_rfc6125(pattern: &str, host: &str) -> bool {
    let p = pattern.trim().trim_end_matches('.').to_ascii_lowercase();
    let h = host.trim().trim_end_matches('.').to_ascii_lowercase();
    if p.is_empty()
        || h.is_empty()
        || !p.is_ascii()
        || !h.is_ascii()
        || p.bytes().any(|b| b <= 0x20 || b == 0x7F)
        || h.bytes().any(|b| b <= 0x20 || b == 0x7F)
        || p.split('.').any(str::is_empty)
        || h.split('.').any(str::is_empty)
    {
        return false;
    }
    if !p.contains('*') {
        return p == h;
    }
    // Wildcard must be the entire leftmost label, with no other '*' in the pattern.
    let Some(suffix) = p.strip_prefix("*.") else {
        return false;
    };
    if suffix.contains('*') || !suffix.contains('.') {
        return false;
    }
    let Some((first_label, rest)) = h.split_once('.') else {
        return false;
    };
    !first_label.is_empty() && rest == suffix
}

/// Verifies that `cert` matches `server_name` per RFC 6125 (SAN DNS/IP, CN fallback only if no SAN).
pub fn verify_x509_hostname(
    cert: &ParsedX509Certificate,
    server_name: &str,
) -> Result<(), Tls13Error> {
    let trimmed = server_name.trim();
    if trimmed.is_empty() {
        return Err(Tls13Error::InvalidCertificate("empty server name"));
    }
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);

    if let Ok(ip) = unbracketed.parse::<std::net::IpAddr>() {
        if cert.san_ips.contains(&ip) {
            return Ok(());
        }
        return Err(Tls13Error::InvalidCertificate("hostname mismatch"));
    }

    if cert.has_san_extension {
        if cert
            .san_dns
            .iter()
            .any(|pat| match_dns_name_rfc6125(pat, trimmed))
        {
            return Ok(());
        }
        return Err(Tls13Error::InvalidCertificate("hostname mismatch"));
    }

    if let Some(cn) = cert.subject_cn.as_deref() {
        if match_dns_name_rfc6125(cn, trimmed) {
            return Ok(());
        }
    }
    Err(Tls13Error::InvalidCertificate("hostname mismatch"))
}

/// Verifies `child`'s X.509 signature using `issuer_key`.
pub fn verify_x509_signature(
    child: &ParsedX509Certificate,
    issuer_key: &CertificatePublicKey,
) -> Result<(), Tls13Error> {
    match (child.sig_alg, issuer_key) {
        (X509SignatureAlgorithm::EcdsaSha256, CertificatePublicKey::EcP256 { x, y }) => {
            let digest = HashAlg::Sha256.digest(&child.tbs_der);
            let rs = parse_der_ecdsa_p256_sig(&child.signature_bytes)?;
            if ecdsa_p256_verify_hash(x, y, &digest, &rs) {
                Ok(())
            } else {
                Err(Tls13Error::InvalidCertificate(
                    "certificate chain signature invalid",
                ))
            }
        }
        (X509SignatureAlgorithm::RsaPkcs1Sha256, CertificatePublicKey::Rsa(rsa)) => {
            let digest = HashAlg::Sha256.digest(&child.tbs_der);
            if rsa.verify_pkcs1(Some(HashAlg::Sha256), &digest, &child.signature_bytes) {
                Ok(())
            } else {
                Err(Tls13Error::InvalidCertificate(
                    "certificate chain signature invalid",
                ))
            }
        }
        (X509SignatureAlgorithm::RsaPkcs1Sha384, CertificatePublicKey::Rsa(rsa)) => {
            let digest = HashAlg::Sha384.digest(&child.tbs_der);
            if rsa.verify_pkcs1(Some(HashAlg::Sha384), &digest, &child.signature_bytes) {
                Ok(())
            } else {
                Err(Tls13Error::InvalidCertificate(
                    "certificate chain signature invalid",
                ))
            }
        }
        (X509SignatureAlgorithm::RsaPkcs1Sha512, CertificatePublicKey::Rsa(rsa)) => {
            let digest = HashAlg::Sha512.digest(&child.tbs_der);
            if rsa.verify_pkcs1(Some(HashAlg::Sha512), &digest, &child.signature_bytes) {
                Ok(())
            } else {
                Err(Tls13Error::InvalidCertificate(
                    "certificate chain signature invalid",
                ))
            }
        }
        (X509SignatureAlgorithm::RsaPss { hash, salt_len }, CertificatePublicKey::Rsa(rsa)) => {
            let digest = hash.digest(&child.tbs_der);
            if rsa.verify_pss(hash, &digest, salt_len, &child.signature_bytes) {
                Ok(())
            } else {
                Err(Tls13Error::InvalidCertificate(
                    "certificate chain signature invalid",
                ))
            }
        }
        _ => Err(Tls13Error::InvalidCertificate(
            "issuer key algorithm mismatch",
        )),
    }
}

fn check_cert_validity(cert: &ParsedX509Certificate, now_unix: i64) -> Result<(), Tls13Error> {
    if now_unix < cert.not_before_unix {
        return Err(Tls13Error::InvalidCertificate("certificate not yet valid"));
    }
    if now_unix > cert.not_after_unix {
        return Err(Tls13Error::InvalidCertificate("certificate expired"));
    }
    Ok(())
}

/// Explicit opt-out flags for X.509 certificate chain verification.
///
/// All flags default to `false` (strict default-deny verification).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct X509VerifyOptions {
    /// Skips root trust anchor chain checking (`SECURITY_FLAG_IGNORE_UNKNOWN_CA`).
    pub ignore_unknown_ca: bool,
    /// Skips hostname/SAN/CN matching (`SECURITY_FLAG_IGNORE_CERT_CN_INVALID`).
    pub ignore_cn_invalid: bool,
    /// Skips NotBefore/NotAfter validity window checks (`SECURITY_FLAG_IGNORE_CERT_DATE_INVALID`).
    pub ignore_date_invalid: bool,
}

/// Verifies an X.509 certificate chain (`[leaf, intermediates...]`) for `server_name`
/// against `trust_store` at Unix timestamp `now_unix` using strict default-deny options.
pub fn verify_x509_chain(
    chain_ders: &[Vec<u8>],
    server_name: &str,
    trust_store: &Tls13TrustStore,
    now_unix: i64,
) -> Result<ParsedX509Certificate, Tls13Error> {
    verify_x509_chain_with_options(
        chain_ders,
        server_name,
        trust_store,
        now_unix,
        X509VerifyOptions::default(),
    )
}

/// Verifies an X.509 certificate chain (`[leaf, intermediates...]`) for `server_name`
/// against `trust_store` at Unix timestamp `now_unix`, honoring explicit `options`.
pub fn verify_x509_chain_with_options(
    chain_ders: &[Vec<u8>],
    server_name: &str,
    trust_store: &Tls13TrustStore,
    now_unix: i64,
    options: X509VerifyOptions,
) -> Result<ParsedX509Certificate, Tls13Error> {
    if chain_ders.is_empty() {
        return Err(Tls13Error::InvalidCertificate("empty certificate chain"));
    }
    if chain_ders.len() > MAX_CERT_CHAIN_LEN {
        return Err(Tls13Error::InvalidCertificate("certificate chain too long"));
    }
    let leaf = parse_x509_certificate(&chain_ders[0])?;
    if !options.ignore_date_invalid {
        check_cert_validity(&leaf, now_unix)?;
    }
    if !options.ignore_cn_invalid {
        verify_x509_hostname(&leaf, server_name)?;
    }

    if options.ignore_unknown_ca {
        return Ok(leaf);
    }

    if trust_store.is_empty() {
        return Err(Tls13Error::InvalidCertificate("untrusted root certificate"));
    }

    // Walk supplied intermediates and verify each signature and CA BasicConstraints.
    let mut current = leaf.clone();
    let mut intermediates_passed = 0u32;
    for inter_der in &chain_ders[1..] {
        let issuer = parse_x509_certificate(inter_der)?;
        if !options.ignore_date_invalid {
            check_cert_validity(&issuer, now_unix)?;
        }
        if !issuer.is_ca {
            return Err(Tls13Error::InvalidCertificate(
                "CA BasicConstraints missing",
            ));
        }
        if let Some(max_len) = issuer.path_len_constraint {
            if intermediates_passed > max_len {
                return Err(Tls13Error::InvalidCertificate(
                    "CA pathLenConstraint exceeded",
                ));
            }
        }
        if current.issuer_raw != issuer.subject_raw {
            return Err(Tls13Error::InvalidCertificate(
                "certificate issuer mismatch",
            ));
        }
        verify_x509_signature(&current, &issuer.spki)?;
        // If this supplied cert is itself a pinned trust anchor, chain verification succeeds.
        if trust_store
            .roots()
            .iter()
            .any(|r| r.raw_der == issuer.raw_der)
        {
            return Ok(leaf);
        }
        current = issuer;
        intermediates_passed = intermediates_passed.saturating_add(1);
    }

    // Check if the leaf (or last intermediate) directly matches a pinned trust anchor
    // (supports self-signed loopback certs pinned explicitly in the trust store).
    for root in trust_store.roots() {
        if root.raw_der == current.raw_der {
            if !options.ignore_date_invalid {
                check_cert_validity(root, now_unix)?;
            }
            return Ok(leaf);
        }
    }

    // Otherwise find a valid trusted root CA that issued `current`.
    let mut saw_matching_subject = false;
    let mut last_err = Tls13Error::InvalidCertificate("untrusted root certificate");
    for root in trust_store.roots() {
        if current.issuer_raw != root.subject_raw {
            continue;
        }
        saw_matching_subject = true;
        if !options.ignore_date_invalid {
            if let Err(e) = check_cert_validity(root, now_unix) {
                last_err = e;
                continue;
            }
        }
        if !root.is_ca {
            last_err = Tls13Error::InvalidCertificate("CA BasicConstraints missing");
            continue;
        }
        if let Some(max_len) = root.path_len_constraint {
            if intermediates_passed > max_len {
                last_err = Tls13Error::InvalidCertificate("CA pathLenConstraint exceeded");
                continue;
            }
        }
        match verify_x509_signature(&current, &root.spki) {
            Ok(()) => return Ok(leaf),
            Err(e) => last_err = e,
        }
    }
    if saw_matching_subject {
        Err(last_err)
    } else {
        Err(Tls13Error::InvalidCertificate("untrusted root certificate"))
    }
}

// ============================================================================
// Parsed TLS 1.3 Handshake Messages
// ============================================================================

#[derive(Debug, Clone)]
struct ParsedServerHello {
    legacy_session_id_echo: Vec<u8>,
    cipher_suite: CipherSuite,
    selected_version: Option<u16>,
    key_share_group: Option<NamedGroup>,
    key_share_data: Option<Vec<u8>>,
    cookie: Option<Vec<u8>>,
    is_hrr: bool,
}

fn parse_server_hello(body: &[u8]) -> Result<ParsedServerHello, Tls13Error> {
    let mut r = WireReader::new(body);
    let legacy_version = r.read_u16()?;
    if legacy_version != TLS_LEGACY_VERSION {
        return Err(Tls13Error::UnsupportedVersion);
    }
    let random_slice = r.read_bytes(32)?;
    let mut random = [0u8; 32];
    random.copy_from_slice(random_slice);
    let is_hrr = constant_time_eq(&random, &HELLO_RETRY_REQUEST_RANDOM);

    let sid = r.read_vec_u8()?.to_vec();
    if sid.len() > 32 {
        return Err(Tls13Error::DecodeError("ServerHello session_id > 32 bytes"));
    }
    let cs_raw = r.read_u16()?;
    let cipher_suite = CipherSuite::from_u16(cs_raw).ok_or(Tls13Error::UnsupportedCipherSuite)?;
    let compression = r.read_u8()?;
    if compression != 0 {
        return Err(Tls13Error::IllegalCompression);
    }

    let ext_bytes = r.read_vec_u16()?;
    r.expect_end()?;

    let mut er = WireReader::new(ext_bytes);
    let mut selected_version = None;
    let mut key_share_group = None;
    let mut key_share_data = None;
    let mut cookie = None;
    let mut seen_exts: Vec<u16> = Vec::new();

    while er.remaining() > 0 {
        if seen_exts.len() >= MAX_TLS_EXTENSIONS {
            return Err(Tls13Error::DecodeError("too many ServerHello extensions"));
        }
        let et = er.read_u16()?;
        if seen_exts.contains(&et) {
            return Err(Tls13Error::IllegalParameter);
        }
        seen_exts.push(et);
        let ev = er.read_vec_u16()?;
        match et {
            ext_type::SUPPORTED_VERSIONS => {
                if ev.len() != 2 {
                    return Err(Tls13Error::DecodeError("bad supported_versions length"));
                }
                selected_version = Some(u16::from_be_bytes([ev[0], ev[1]]));
            }
            ext_type::KEY_SHARE => {
                let mut kr = WireReader::new(ev);
                let g_raw = kr.read_u16()?;
                let group = NamedGroup::from_u16(g_raw).ok_or(Tls13Error::UnsupportedGroup)?;
                if is_hrr {
                    kr.expect_end()?;
                    key_share_group = Some(group);
                } else {
                    let data = kr.read_vec_u16()?.to_vec();
                    kr.expect_end()?;
                    key_share_group = Some(group);
                    key_share_data = Some(data);
                }
            }
            ext_type::COOKIE => {
                if !is_hrr {
                    return Err(Tls13Error::IllegalParameter);
                }
                let mut cr = WireReader::new(ev);
                let c = cr.read_vec_u16()?.to_vec();
                cr.expect_end()?;
                if c.is_empty() {
                    return Err(Tls13Error::DecodeError("empty HRR cookie"));
                }
                cookie = Some(c);
            }
            _ => {}
        }
    }

    Ok(ParsedServerHello {
        legacy_session_id_echo: sid,
        cipher_suite,
        selected_version,
        key_share_group,
        key_share_data,
        cookie,
        is_hrr,
    })
}

fn validate_tls_extensions_block(ext_bytes: &[u8]) -> Result<(), Tls13Error> {
    let mut er = WireReader::new(ext_bytes);
    let mut seen: Vec<u16> = Vec::new();
    while er.remaining() > 0 {
        if seen.len() >= MAX_TLS_EXTENSIONS {
            return Err(Tls13Error::DecodeError("too many TLS extensions"));
        }
        let et = er.read_u16()?;
        if seen.contains(&et) {
            return Err(Tls13Error::IllegalParameter);
        }
        seen.push(et);
        let _ev = er.read_vec_u16()?;
    }
    Ok(())
}

fn parse_encrypted_extensions(body: &[u8]) -> Result<Option<Vec<u8>>, Tls13Error> {
    let mut r = WireReader::new(body);
    let ext_bytes = r.read_vec_u16()?;
    r.expect_end()?;
    let mut er = WireReader::new(ext_bytes);
    let mut alpn = None;
    let mut seen_exts: Vec<u16> = Vec::new();
    while er.remaining() > 0 {
        if seen_exts.len() >= MAX_TLS_EXTENSIONS {
            return Err(Tls13Error::DecodeError(
                "too many EncryptedExtensions entries",
            ));
        }
        let et = er.read_u16()?;
        if seen_exts.contains(&et) {
            return Err(Tls13Error::IllegalParameter);
        }
        seen_exts.push(et);
        let ev = er.read_vec_u16()?;
        if et == ext_type::ALPN {
            let mut ar = WireReader::new(ev);
            let list = ar.read_vec_u16()?;
            ar.expect_end()?;
            let mut lr = WireReader::new(list);
            let proto = lr.read_vec_u8()?;
            lr.expect_end()?;
            if proto.is_empty() {
                return Err(Tls13Error::DecodeError("empty ALPN protocol"));
            }
            alpn = Some(proto.to_vec());
        }
    }
    Ok(alpn)
}

fn parse_certificate_message(body: &[u8]) -> Result<Vec<Vec<u8>>, Tls13Error> {
    let mut r = WireReader::new(body);
    let ctx = r.read_vec_u8()?;
    if !ctx.is_empty() {
        return Err(Tls13Error::IllegalParameter);
    }
    let list_bytes = r.read_vec_u24()?;
    r.expect_end()?;
    if list_bytes.len() > MAX_CERTIFICATE_LIST_LEN {
        return Err(Tls13Error::BufferLimitExceeded);
    }
    let mut lr = WireReader::new(list_bytes);
    let mut certs = Vec::new();
    while lr.remaining() > 0 {
        if certs.len() >= MAX_CERT_CHAIN_LEN {
            return Err(Tls13Error::InvalidCertificate("certificate chain too long"));
        }
        let cert_data = lr.read_vec_u24()?.to_vec();
        if cert_data.is_empty() {
            return Err(Tls13Error::InvalidCertificate("empty cert entry"));
        }
        let exts = lr.read_vec_u16()?;
        validate_tls_extensions_block(exts)?;
        certs.push(cert_data);
    }
    if certs.is_empty() {
        return Err(Tls13Error::InvalidCertificate("empty certificate chain"));
    }
    Ok(certs)
}

fn parse_certificate_verify(body: &[u8]) -> Result<(SignatureScheme, Vec<u8>), Tls13Error> {
    let mut r = WireReader::new(body);
    let scheme_raw = r.read_u16()?;
    let scheme =
        SignatureScheme::from_u16(scheme_raw).ok_or(Tls13Error::UnsupportedSignatureScheme)?;
    let sig = r.read_vec_u16()?.to_vec();
    r.expect_end()?;
    if sig.is_empty() {
        return Err(Tls13Error::InvalidSignature);
    }
    Ok((scheme, sig))
}

fn parse_new_session_ticket(body: &[u8]) -> Result<NewSessionTicket, Tls13Error> {
    let mut r = WireReader::new(body);
    let lifetime_secs = r.read_u32()?;
    let age_add = r.read_u32()?;
    let nonce = r.read_vec_u8()?.to_vec();
    let ticket = r.read_vec_u16()?.to_vec();
    if ticket.is_empty() {
        return Err(Tls13Error::DecodeError("empty session ticket"));
    }
    let exts = r.read_vec_u16()?;
    validate_tls_extensions_block(exts)?;
    r.expect_end()?;
    Ok(NewSessionTicket {
        lifetime_secs,
        age_add,
        nonce,
        ticket,
    })
}

/// Parsed RFC 8446 Section 4.6.1 `NewSessionTicket`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewSessionTicket {
    pub lifetime_secs: u32,
    pub age_add: u32,
    pub nonce: Vec<u8>,
    pub ticket: Vec<u8>,
}

// ============================================================================
// Client State Machine & Ephemeral Key Shares
// ============================================================================

/// Ephemeral key pair generated for a single TLS 1.3 key-agreement group.
#[derive(Clone)]
pub enum EphemeralKeyPair {
    X25519 {
        private_key: [u8; 32],
        public_key: [u8; 32],
    },
    P256 {
        private_d: [u8; 32],
        public_x: [u8; 32],
        public_y: [u8; 32],
    },
}

impl std::fmt::Debug for EphemeralKeyPair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::X25519 { .. } => f.write_str("EphemeralKeyPair::X25519"),
            Self::P256 { .. } => f.write_str("EphemeralKeyPair::P256"),
        }
    }
}

impl Drop for EphemeralKeyPair {
    fn drop(&mut self) {
        match self {
            Self::X25519 { private_key, .. } => {
                private_key.fill(0);
                std::hint::black_box(private_key);
            }
            Self::P256 { private_d, .. } => {
                private_d.fill(0);
                std::hint::black_box(private_d);
            }
        }
    }
}

impl EphemeralKeyPair {
    pub fn generate(group: NamedGroup) -> Result<Self, Tls13Error> {
        match group {
            NamedGroup::X25519 => {
                let (private_key, public_key) = x25519_generate_keypair()?;
                Ok(Self::X25519 {
                    private_key,
                    public_key,
                })
            }
            NamedGroup::Secp256r1 => {
                let (public_x, public_y, private_d) =
                    p256_generate_keypair().map_err(|_| Tls13Error::KeyExchangeFailed)?;
                Ok(Self::P256 {
                    private_d,
                    public_x,
                    public_y,
                })
            }
        }
    }

    #[must_use]
    pub const fn group(&self) -> NamedGroup {
        match self {
            Self::X25519 { .. } => NamedGroup::X25519,
            Self::P256 { .. } => NamedGroup::Secp256r1,
        }
    }

    #[must_use]
    pub fn public_key_bytes(&self) -> Vec<u8> {
        match self {
            Self::X25519 { public_key, .. } => public_key.to_vec(),
            Self::P256 {
                public_x, public_y, ..
            } => {
                let mut out = Vec::with_capacity(65);
                out.push(0x04);
                out.extend_from_slice(public_x);
                out.extend_from_slice(public_y);
                out
            }
        }
    }

    pub fn agree(&self, peer_public: &[u8]) -> Result<Vec<u8>, Tls13Error> {
        match self {
            Self::X25519 { private_key, .. } => {
                if peer_public.len() != 32 {
                    return Err(Tls13Error::DecodeError("X25519 key share != 32 bytes"));
                }
                let mut pk = [0u8; 32];
                pk.copy_from_slice(peer_public);
                let ss = x25519_diffie_hellman(private_key, &pk)?;
                Ok(ss.to_vec())
            }
            Self::P256 { private_d, .. } => {
                if peer_public.len() != 65 || peer_public[0] != 0x04 {
                    return Err(Tls13Error::DecodeError(
                        "P-256 key share != 65-byte uncompressed point",
                    ));
                }
                let mut px = [0u8; 32];
                let mut py = [0u8; 32];
                px.copy_from_slice(&peer_public[1..33]);
                py.copy_from_slice(&peer_public[33..65]);
                let ss = ecdh_p256_shared_secret(private_d, &px, &py)
                    .map_err(|_| Tls13Error::KeyExchangeFailed)?;
                Ok(ss.to_vec())
            }
        }
    }
}

/// TLS 1.3 client configuration.
#[derive(Debug, Clone)]
pub struct Tls13ClientConfig {
    pub server_name: String,
    pub cipher_suites: Vec<CipherSuite>,
    pub key_share_groups: Vec<NamedGroup>,
    pub alpn_protocols: Vec<Vec<u8>>,
    /// Trusted root CA certificates used when verifying peer chains.
    /// Empty by default so untrusted certificates are strictly rejected.
    pub trust_store: Tls13TrustStore,
    /// When `true` (default), verifies peer X.509 validity, hostname, and chain signature.
    pub verify_peer_certificate: bool,
    /// Optional explicit opt-out flags for individual X.509 checks (all `false` by default).
    pub verify_options: X509VerifyOptions,
    /// Optional fixed Unix timestamp for deterministic certificate validity checks.
    pub now_unix_override: Option<i64>,
}

impl Tls13ClientConfig {
    #[must_use]
    pub fn new(server_name: impl Into<String>) -> Self {
        Self {
            server_name: server_name.into(),
            cipher_suites: vec![
                CipherSuite::TlsAes128GcmSha256,
                CipherSuite::TlsAes256GcmSha384,
            ],
            key_share_groups: vec![NamedGroup::X25519],
            alpn_protocols: Vec::new(),
            trust_store: Tls13TrustStore::empty(),
            verify_peer_certificate: true,
            verify_options: X509VerifyOptions::default(),
            now_unix_override: None,
        }
    }
}

/// Current state of the RFC 8446 TLS 1.3 client state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tls13ClientState {
    Initial,
    WaitServerHello,
    WaitEncryptedExtensions,
    WaitCertificate,
    WaitCertificateVerify,
    WaitFinished,
    Connected,
    Closed,
}

/// Output produced by feeding inbound TLS record bytes into [`Tls13Client`].
#[derive(Debug, Default)]
pub struct Tls13ClientOutput {
    pub outbound_records: Vec<u8>,
    pub app_data: Vec<u8>,
    pub handshake_completed: bool,
    pub key_updated: bool,
    pub close_notify_received: bool,
}

const MAX_CONSECUTIVE_KEY_UPDATES: u32 = 32;
const MAX_HANDSHAKE_CCS_RECORDS: u8 = 4;

/// Pure-Rust RFC 8446 TLS 1.3 client state machine.
#[derive(Debug)]
pub struct Tls13Client {
    config: Tls13ClientConfig,
    state: Tls13ClientState,
    transcript: TranscriptHash,
    framer: RecordFramer,
    handshake_buf: Vec<u8>,
    legacy_session_id: [u8; 32],
    client_random: [u8; 32],
    key_shares: Vec<EphemeralKeyPair>,
    hrr_received: bool,
    key_schedule: Option<KeySchedule>,
    read_cipher: Option<RecordCipher>,
    write_cipher: Option<RecordCipher>,
    client_hs_traffic_secret: Vec<u8>,
    client_app_traffic_secret: Vec<u8>,
    server_app_traffic_secret: Vec<u8>,
    negotiated_suite: Option<CipherSuite>,
    negotiated_alpn: Option<Vec<u8>>,
    negotiated_group: Option<NamedGroup>,
    peer_leaf_key: Option<CertificatePublicKey>,
    peer_certs: Vec<Vec<u8>>,
    session_tickets: Vec<NewSessionTicket>,
    consecutive_key_updates: u32,
    handshake_ccs_count: u8,
}

impl Drop for Tls13Client {
    fn drop(&mut self) {
        zeroize_vec(&mut self.client_hs_traffic_secret);
        zeroize_vec(&mut self.client_app_traffic_secret);
        zeroize_vec(&mut self.server_app_traffic_secret);
        self.client_random.fill(0);
    }
}

impl Tls13Client {
    #[must_use]
    pub fn new(config: Tls13ClientConfig) -> Self {
        Self {
            config,
            state: Tls13ClientState::Initial,
            transcript: TranscriptHash::new(),
            framer: RecordFramer::new(),
            handshake_buf: Vec::new(),
            legacy_session_id: [0u8; 32],
            client_random: [0u8; 32],
            key_shares: Vec::new(),
            hrr_received: false,
            key_schedule: None,
            read_cipher: None,
            write_cipher: None,
            client_hs_traffic_secret: Vec::new(),
            client_app_traffic_secret: Vec::new(),
            server_app_traffic_secret: Vec::new(),
            negotiated_suite: None,
            negotiated_alpn: None,
            negotiated_group: None,
            peer_leaf_key: None,
            peer_certs: Vec::new(),
            session_tickets: Vec::new(),
            consecutive_key_updates: 0,
            handshake_ccs_count: 0,
        }
    }

    #[must_use]
    pub const fn state(&self) -> Tls13ClientState {
        self.state
    }

    #[must_use]
    pub const fn negotiated_suite(&self) -> Option<CipherSuite> {
        self.negotiated_suite
    }

    #[must_use]
    pub fn negotiated_alpn(&self) -> Option<&[u8]> {
        self.negotiated_alpn.as_deref()
    }

    #[must_use]
    pub const fn negotiated_group(&self) -> Option<NamedGroup> {
        self.negotiated_group
    }

    #[must_use]
    pub fn peer_certificates(&self) -> &[Vec<u8>] {
        &self.peer_certs
    }

    #[must_use]
    pub fn session_tickets(&self) -> &[NewSessionTicket] {
        &self.session_tickets
    }

    #[must_use]
    pub fn read_sequence_number(&self) -> Option<u64> {
        self.read_cipher.as_ref().map(RecordCipher::sequence_number)
    }

    #[must_use]
    pub fn write_sequence_number(&self) -> Option<u64> {
        self.write_cipher
            .as_ref()
            .map(RecordCipher::sequence_number)
    }

    /// Generates and encodes the initial RFC 8446 `ClientHello` record.
    pub fn build_client_hello(&mut self) -> Result<Vec<u8>, Tls13Error> {
        if self.state != Tls13ClientState::Initial {
            return Err(Tls13Error::InvalidState);
        }
        fill_os_csprng(&mut self.client_random).map_err(|_| Tls13Error::RngFailed)?;
        fill_os_csprng(&mut self.legacy_session_id).map_err(|_| Tls13Error::RngFailed)?;

        if self.config.cipher_suites.is_empty()
            || self.config.key_share_groups.is_empty()
            || self.config.cipher_suites.len() > 256
            || self.config.key_share_groups.len() > 16
            || self.config.alpn_protocols.len() > 64
        {
            return Err(Tls13Error::InvalidParameter);
        }
        self.key_shares.clear();
        for &group in &self.config.key_share_groups {
            self.key_shares.push(EphemeralKeyPair::generate(group)?);
        }
        if self.config.server_name.len() > 65_500 {
            return Err(Tls13Error::InvalidParameter);
        }
        for proto in &self.config.alpn_protocols {
            if proto.is_empty() || proto.len() > 255 {
                return Err(Tls13Error::InvalidParameter);
            }
        }

        let record = self.encode_client_hello(None)?;
        self.state = Tls13ClientState::WaitServerHello;
        Ok(record)
    }

    fn encode_client_hello(&mut self, cookie: Option<&[u8]>) -> Result<Vec<u8>, Tls13Error> {
        let mut body = Vec::with_capacity(256);
        write_u16(&mut body, TLS_LEGACY_VERSION);
        body.extend_from_slice(&self.client_random);
        try_write_vec_u8(&mut body, &self.legacy_session_id)?;

        // Cipher suites
        let cs_bytes = self
            .config
            .cipher_suites
            .len()
            .checked_mul(2)
            .filter(|&n| n <= usize::from(u16::MAX))
            .ok_or(Tls13Error::InvalidParameter)?;
        let mut cs_buf = Vec::with_capacity(cs_bytes);
        for &suite in &self.config.cipher_suites {
            write_u16(&mut cs_buf, suite.wire_id());
        }
        try_write_vec_u16(&mut body, &cs_buf)?;

        // legacy_compression_methods = [0]
        body.push(1);
        body.push(0);

        // Extensions
        let mut exts = Vec::with_capacity(192);

        // server_name (SNI)
        if !self.config.server_name.is_empty() {
            let sni_bytes = self.config.server_name.as_bytes();
            let mut sni_list = Vec::with_capacity(3usize.saturating_add(sni_bytes.len()));
            sni_list.push(0); // host_name
            try_write_vec_u16(&mut sni_list, sni_bytes)?;
            let mut sni_ext = Vec::with_capacity(2usize.saturating_add(sni_list.len()));
            try_write_vec_u16(&mut sni_ext, &sni_list)?;
            write_u16(&mut exts, ext_type::SERVER_NAME);
            try_write_vec_u16(&mut exts, &sni_ext)?;
        }

        // supported_versions (TLS 1.3 only)
        write_u16(&mut exts, ext_type::SUPPORTED_VERSIONS);
        try_write_vec_u16(&mut exts, &[2, 0x03, 0x04])?;

        // supported_groups
        let mut groups = Vec::with_capacity(4);
        write_u16(&mut groups, NamedGroup::X25519.wire_id());
        write_u16(&mut groups, NamedGroup::Secp256r1.wire_id());
        let mut groups_ext = Vec::with_capacity(2 + groups.len());
        try_write_vec_u16(&mut groups_ext, &groups)?;
        write_u16(&mut exts, ext_type::SUPPORTED_GROUPS);
        try_write_vec_u16(&mut exts, &groups_ext)?;

        // signature_algorithms
        let mut sigalgs = Vec::with_capacity(6);
        write_u16(
            &mut sigalgs,
            SignatureScheme::EcdsaSecp256r1Sha256.wire_id(),
        );
        write_u16(&mut sigalgs, SignatureScheme::RsaPssRsaeSha256.wire_id());
        write_u16(&mut sigalgs, SignatureScheme::RsaPssRsaeSha384.wire_id());
        let mut sigalgs_ext = Vec::with_capacity(2 + sigalgs.len());
        try_write_vec_u16(&mut sigalgs_ext, &sigalgs)?;
        write_u16(&mut exts, ext_type::SIGNATURE_ALGORITHMS);
        try_write_vec_u16(&mut exts, &sigalgs_ext)?;

        // key_share
        let mut shares = Vec::with_capacity(128);
        for kp in &self.key_shares {
            write_u16(&mut shares, kp.group().wire_id());
            try_write_vec_u16(&mut shares, &kp.public_key_bytes())?;
        }
        let mut ks_ext = Vec::with_capacity(2usize.saturating_add(shares.len()));
        try_write_vec_u16(&mut ks_ext, &shares)?;
        write_u16(&mut exts, ext_type::KEY_SHARE);
        try_write_vec_u16(&mut exts, &ks_ext)?;

        // Optional ALPN
        if !self.config.alpn_protocols.is_empty() {
            let mut proto_list = Vec::new();
            for proto in &self.config.alpn_protocols {
                try_write_vec_u8(&mut proto_list, proto)?;
            }
            let mut alpn_ext = Vec::with_capacity(2usize.saturating_add(proto_list.len()));
            try_write_vec_u16(&mut alpn_ext, &proto_list)?;
            write_u16(&mut exts, ext_type::ALPN);
            try_write_vec_u16(&mut exts, &alpn_ext)?;
        }

        // Optional HRR cookie echo
        if let Some(cookie_bytes) = cookie {
            let mut cookie_ext = Vec::with_capacity(2usize.saturating_add(cookie_bytes.len()));
            try_write_vec_u16(&mut cookie_ext, cookie_bytes)?;
            write_u16(&mut exts, ext_type::COOKIE);
            try_write_vec_u16(&mut exts, &cookie_ext)?;
        }

        try_write_vec_u16(&mut body, &exts)?;

        let hs_msg = wrap_handshake(HandshakeType::ClientHello, &body);
        if hs_msg.len() > MAX_RECORD_PLAINTEXT_LEN {
            return Err(Tls13Error::RecordOverflow);
        }
        self.transcript.update(&hs_msg);
        Ok(frame_plaintext_record(
            ContentType::Handshake,
            TLS_LEGACY_CLIENT_HELLO_RECORD_VERSION,
            &hs_msg,
        ))
    }

    /// Feeds arbitrary bytes received from the peer into the framer and state machine.
    pub fn process_incoming_bytes(&mut self, data: &[u8]) -> Result<Tls13ClientOutput, Tls13Error> {
        self.process_incoming(data, false)
    }

    /// The WinHTTP WebSocket transport treats close_notify as read EOF and
    /// keeps the write side available for pending frames and its own alert.
    pub(crate) fn process_winhttp_websocket_bytes(
        &mut self,
        data: &[u8],
    ) -> Result<Tls13ClientOutput, Tls13Error> {
        self.process_incoming(data, true)
    }

    fn process_incoming(
        &mut self,
        data: &[u8],
        keep_write_open: bool,
    ) -> Result<Tls13ClientOutput, Tls13Error> {
        let mut out = Tls13ClientOutput::default();
        if self.state == Tls13ClientState::Closed {
            return Ok(out);
        }
        self.framer.push_bytes(data)?;

        while let Some((outer_ct, raw_record)) = self.framer.next_record()? {
            if self.state == Tls13ClientState::Closed {
                break;
            }
            let (inner_ct, payload) = match self.read_cipher.as_mut() {
                Some(cipher) if outer_ct == ContentType::ApplicationData => {
                    cipher.decrypt_record(&raw_record)?
                }
                Some(_) if outer_ct == ContentType::ChangeCipherSpec => {
                    // RFC 8446 Section 5 middlebox compatibility record during handshake.
                    if matches!(self.state, Tls13ClientState::Connected) {
                        return Err(Tls13Error::UnexpectedMessage(
                            "ChangeCipherSpec after handshake",
                        ));
                    }
                    let body = &raw_record[TLS_RECORD_HEADER_LEN..];
                    if body != [0x01] {
                        return Err(Tls13Error::DecodeError("invalid ChangeCipherSpec body"));
                    }
                    self.handshake_ccs_count = self.handshake_ccs_count.saturating_add(1);
                    if self.handshake_ccs_count > MAX_HANDSHAKE_CCS_RECORDS {
                        return Err(Tls13Error::UnexpectedMessage(
                            "excessive ChangeCipherSpec records",
                        ));
                    }
                    continue;
                }
                Some(_) => {
                    return Err(Tls13Error::UnexpectedMessage(
                        "unexpected plaintext record after encryption enabled",
                    ));
                }
                None => {
                    let body = &raw_record[TLS_RECORD_HEADER_LEN..];
                    if body.len() > MAX_RECORD_PLAINTEXT_LEN {
                        return Err(Tls13Error::RecordOverflow);
                    }
                    (outer_ct, body.to_vec())
                }
            };

            match inner_ct {
                ContentType::ChangeCipherSpec => {
                    if self.read_cipher.is_some() {
                        return Err(Tls13Error::UnexpectedMessage(
                            "encrypted ChangeCipherSpec record",
                        ));
                    }
                    if payload != [0x01] {
                        return Err(Tls13Error::DecodeError("invalid ChangeCipherSpec body"));
                    }
                    self.handshake_ccs_count = self.handshake_ccs_count.saturating_add(1);
                    if self.handshake_ccs_count > MAX_HANDSHAKE_CCS_RECORDS {
                        return Err(Tls13Error::UnexpectedMessage(
                            "excessive ChangeCipherSpec records",
                        ));
                    }
                }
                ContentType::Alert => {
                    self.handle_alert(&payload, &mut out, keep_write_open)?;
                    // Spec: https://www.rfc-editor.org/rfc/rfc8446.html#section-6.1
                    // Ignore records following peer close_notify, even in this batch.
                    if out.close_notify_received {
                        self.framer.buf.clear();
                        break;
                    }
                }
                ContentType::ApplicationData => {
                    if self.state != Tls13ClientState::Connected {
                        return Err(Tls13Error::UnexpectedMessage(
                            "application_data before handshake complete",
                        ));
                    }
                    self.consecutive_key_updates = 0;
                    out.app_data.extend_from_slice(&payload);
                }
                ContentType::Handshake => {
                    // RFC 8446 Section 5.1: zero-length Handshake fragments are forbidden.
                    if payload.is_empty() {
                        return Err(Tls13Error::UnexpectedMessage(
                            "zero-length handshake record",
                        ));
                    }
                    self.append_and_drain_handshake(&payload, &mut out)?;
                }
            }
        }
        Ok(out)
    }

    fn handle_alert(
        &mut self,
        payload: &[u8],
        out: &mut Tls13ClientOutput,
        keep_write_open: bool,
    ) -> Result<(), Tls13Error> {
        if payload.len() != 2 {
            return Err(Tls13Error::DecodeError("alert length != 2"));
        }
        let level = match payload[0] {
            1 => AlertLevel::Warning,
            2 => AlertLevel::Fatal,
            _ => return Err(Tls13Error::DecodeError("invalid alert level")),
        };
        let desc = AlertDescription::from_u8(payload[1]);
        if desc == AlertDescription::CloseNotify {
            if !keep_write_open {
                self.state = Tls13ClientState::Closed;
            }
            out.close_notify_received = true;
            return Ok(());
        }
        Err(Tls13Error::PeerAlert(level, desc))
    }

    fn append_and_drain_handshake(
        &mut self,
        payload: &[u8],
        out: &mut Tls13ClientOutput,
    ) -> Result<(), Tls13Error> {
        let next_len = self
            .handshake_buf
            .len()
            .checked_add(payload.len())
            .ok_or(Tls13Error::BufferLimitExceeded)?;
        if next_len > MAX_HANDSHAKE_MSG_LEN {
            return Err(Tls13Error::BufferLimitExceeded);
        }
        self.handshake_buf.extend_from_slice(payload);

        while self.handshake_buf.len() >= 4 {
            let msg_type_raw = self.handshake_buf[0];
            let body_len = ((self.handshake_buf[1] as usize) << 16)
                | ((self.handshake_buf[2] as usize) << 8)
                | (self.handshake_buf[3] as usize);
            if body_len > MAX_HANDSHAKE_MSG_LEN {
                return Err(Tls13Error::BufferLimitExceeded);
            }
            let total_len = 4 + body_len;
            if self.handshake_buf.len() < total_len {
                break;
            }
            let full_msg: Vec<u8> = self.handshake_buf.drain(..total_len).collect();
            let msg_type = HandshakeType::from_u8(msg_type_raw)
                .ok_or(Tls13Error::UnexpectedMessage("unknown handshake type"))?;
            self.dispatch_handshake(msg_type, &full_msg, out)?;
        }
        Ok(())
    }

    fn dispatch_handshake(
        &mut self,
        msg_type: HandshakeType,
        full_msg: &[u8],
        out: &mut Tls13ClientOutput,
    ) -> Result<(), Tls13Error> {
        let body = &full_msg[4..];
        match (self.state, msg_type) {
            (Tls13ClientState::WaitServerHello, HandshakeType::ServerHello) => {
                self.handle_server_hello(full_msg, body, out)?;
            }
            (Tls13ClientState::WaitEncryptedExtensions, HandshakeType::EncryptedExtensions) => {
                let alpn = parse_encrypted_extensions(body)?;
                if let Some(ref proto) = alpn {
                    if !self.config.alpn_protocols.iter().any(|p| p == proto) {
                        return Err(Tls13Error::IllegalParameter);
                    }
                }
                self.negotiated_alpn = alpn;
                self.transcript.update(full_msg);
                self.state = Tls13ClientState::WaitCertificate;
            }
            (Tls13ClientState::WaitCertificate, HandshakeType::Certificate) => {
                let certs = parse_certificate_message(body)?;
                let leaf_key = if self.config.verify_peer_certificate {
                    let now_unix = self
                        .config
                        .now_unix_override
                        .unwrap_or_else(current_unix_timestamp);
                    let parsed = verify_x509_chain_with_options(
                        &certs,
                        &self.config.server_name,
                        &self.config.trust_store,
                        now_unix,
                        self.config.verify_options,
                    )?;
                    parsed.spki
                } else {
                    extract_x509_spki_key(&certs[0])?
                };
                self.peer_certs = certs;
                self.peer_leaf_key = Some(leaf_key);
                self.transcript.update(full_msg);
                self.state = Tls13ClientState::WaitCertificateVerify;
            }
            (Tls13ClientState::WaitCertificateVerify, HandshakeType::CertificateVerify) => {
                let (scheme, sig) = parse_certificate_verify(body)?;
                let suite = self.negotiated_suite.ok_or(Tls13Error::InvalidState)?;
                let leaf_key = self
                    .peer_leaf_key
                    .as_ref()
                    .ok_or(Tls13Error::InvalidState)?;
                let th = self.transcript.current_hash(suite.hash_alg());
                verify_server_cert_verify(leaf_key, scheme, &th, &sig)?;
                self.transcript.update(full_msg);
                self.state = Tls13ClientState::WaitFinished;
            }
            (Tls13ClientState::WaitFinished, HandshakeType::Finished) => {
                self.handle_server_finished(full_msg, body, out)?;
            }
            (Tls13ClientState::Connected, HandshakeType::NewSessionTicket) => {
                let ticket = parse_new_session_ticket(body)?;
                if self.session_tickets.len() < 16 {
                    self.session_tickets.push(ticket);
                }
            }
            (Tls13ClientState::Connected, HandshakeType::KeyUpdate) => {
                self.handle_key_update(body, out)?;
            }
            _ => {
                return Err(Tls13Error::UnexpectedMessage(
                    "handshake message unexpected in current state",
                ));
            }
        }
        Ok(())
    }

    fn handle_server_hello(
        &mut self,
        full_msg: &[u8],
        body: &[u8],
        out: &mut Tls13ClientOutput,
    ) -> Result<(), Tls13Error> {
        let sh = parse_server_hello(body)?;
        if sh.selected_version != Some(TLS_13_VERSION) {
            return Err(Tls13Error::UnsupportedVersion);
        }
        if sh.legacy_session_id_echo != self.legacy_session_id {
            return Err(Tls13Error::IllegalParameter);
        }
        if !self.config.cipher_suites.contains(&sh.cipher_suite) {
            return Err(Tls13Error::UnsupportedCipherSuite);
        }

        let alg = sh.cipher_suite.hash_alg();

        if sh.is_hrr {
            if !self.handshake_buf.is_empty() {
                return Err(Tls13Error::UnexpectedMessage(
                    "handshake message coalesced after HelloRetryRequest",
                ));
            }
            if self.hrr_received {
                return Err(Tls13Error::TooManyHelloRetryRequests);
            }
            self.hrr_received = true;
            let requested_group = sh.key_share_group.ok_or(Tls13Error::UnsupportedGroup)?;
            if self.key_shares.iter().any(|k| k.group() == requested_group) {
                return Err(Tls13Error::IllegalParameter);
            }
            // RFC 8446 Section 4.4.1: replace ClientHello1 transcript with message_hash.
            self.transcript.replace_with_message_hash(alg);
            self.transcript.update(full_msg);

            self.negotiated_suite = Some(sh.cipher_suite);
            self.key_shares = vec![EphemeralKeyPair::generate(requested_group)?];
            let ch2 = self.encode_client_hello(sh.cookie.as_deref())?;
            out.outbound_records.extend_from_slice(&ch2);
            return Ok(());
        }

        // Standard ServerHello
        // RFC 8446 Section 5.1: handshake messages MUST NOT span key changes.
        if !self.handshake_buf.is_empty() {
            return Err(Tls13Error::UnexpectedMessage(
                "handshake message spans key change",
            ));
        }
        let group = sh.key_share_group.ok_or(Tls13Error::UnsupportedGroup)?;
        let peer_share = sh
            .key_share_data
            .as_deref()
            .ok_or(Tls13Error::DecodeError("missing server key_share data"))?;
        if let Some(prev_suite) = self.negotiated_suite {
            if prev_suite != sh.cipher_suite {
                return Err(Tls13Error::IllegalParameter);
            }
        }
        let kp = self
            .key_shares
            .iter()
            .find(|k| k.group() == group)
            .ok_or(Tls13Error::UnsupportedGroup)?;
        let shared_secret = kp.agree(peer_share)?;
        self.key_shares.clear();

        self.transcript.lock_algorithm(alg);
        self.transcript.update(full_msg);
        let th_ch_sh = self.transcript.current_hash(alg);

        let mut ks = KeySchedule::new(sh.cipher_suite);
        ks.advance_to_handshake(&shared_secret)?;
        let (client_hs, server_hs) = ks.handshake_traffic_secrets(&th_ch_sh)?;

        let read_cipher = RecordCipher::from_traffic_secret(sh.cipher_suite, server_hs)?;
        let write_cipher = RecordCipher::from_traffic_secret(sh.cipher_suite, client_hs.clone())?;

        self.negotiated_suite = Some(sh.cipher_suite);
        self.negotiated_group = Some(group);
        self.client_hs_traffic_secret = client_hs;
        self.key_schedule = Some(ks);
        self.read_cipher = Some(read_cipher);
        self.write_cipher = Some(write_cipher);
        self.state = Tls13ClientState::WaitEncryptedExtensions;
        Ok(())
    }

    fn handle_server_finished(
        &mut self,
        full_msg: &[u8],
        body: &[u8],
        out: &mut Tls13ClientOutput,
    ) -> Result<(), Tls13Error> {
        let suite = self.negotiated_suite.ok_or(Tls13Error::InvalidState)?;
        let alg = suite.hash_alg();
        if body.len() != alg.digest_len() {
            return Err(Tls13Error::BadFinishedVerifyData);
        }

        let server_read = self.read_cipher.as_ref().ok_or(Tls13Error::InvalidState)?;
        let server_fin_key = derive_finished_key(alg, &server_read.traffic_secret)?;
        let th_before_sf = self.transcript.current_hash(alg);
        let expected_sf = compute_finished_verify_data(alg, &server_fin_key, &th_before_sf);
        if !constant_time_eq(body, &expected_sf) {
            return Err(Tls13Error::BadFinishedVerifyData);
        }

        // Update transcript with server Finished to derive application traffic secrets.
        // RFC 8446 Section 5.1: handshake messages MUST NOT span key changes.
        if !self.handshake_buf.is_empty() {
            return Err(Tls13Error::UnexpectedMessage(
                "handshake message spans key change",
            ));
        }
        self.transcript.update(full_msg);
        let th_after_sf = self.transcript.current_hash(alg);

        let ks = self.key_schedule.as_mut().ok_or(Tls13Error::InvalidState)?;
        ks.advance_to_master()?;
        let (client_ap, server_ap) = ks.application_traffic_secrets(&th_after_sf)?;

        // Send client Finished encrypted with client handshake traffic key.
        let client_fin_key = derive_finished_key(alg, &self.client_hs_traffic_secret)?;
        let client_verify_data = compute_finished_verify_data(alg, &client_fin_key, &th_after_sf);
        let client_fin_msg = wrap_handshake(HandshakeType::Finished, &client_verify_data);
        let hs_write = self.write_cipher.as_mut().ok_or(Tls13Error::InvalidState)?;
        let fin_record = hs_write.encrypt_record(ContentType::Handshake, &client_fin_msg, 0)?;
        out.outbound_records.extend_from_slice(&fin_record);
        self.transcript.update(&client_fin_msg);

        // Switch both directions to application traffic keys.
        zeroize_vec(&mut self.client_hs_traffic_secret);
        self.client_hs_traffic_secret.clear();
        self.read_cipher = Some(RecordCipher::from_traffic_secret(suite, server_ap.clone())?);
        self.write_cipher = Some(RecordCipher::from_traffic_secret(suite, client_ap.clone())?);
        self.server_app_traffic_secret = server_ap;
        self.client_app_traffic_secret = client_ap;
        self.state = Tls13ClientState::Connected;
        out.handshake_completed = true;
        Ok(())
    }

    fn handle_key_update(
        &mut self,
        body: &[u8],
        out: &mut Tls13ClientOutput,
    ) -> Result<(), Tls13Error> {
        if body.len() != 1 {
            return Err(Tls13Error::DecodeError("KeyUpdate length != 1"));
        }
        let update_req = body[0];
        if update_req > 1 {
            return Err(Tls13Error::IllegalParameter);
        }
        // RFC 8446 Section 5.1: handshake messages MUST NOT span key changes.
        if !self.handshake_buf.is_empty() {
            return Err(Tls13Error::UnexpectedMessage(
                "handshake message spans key change",
            ));
        }
        self.consecutive_key_updates = self.consecutive_key_updates.saturating_add(1);
        if self.consecutive_key_updates > MAX_CONSECUTIVE_KEY_UPDATES {
            return Err(Tls13Error::UnexpectedMessage(
                "excessive consecutive KeyUpdate messages",
            ));
        }
        let read_cipher = self.read_cipher.as_mut().ok_or(Tls13Error::InvalidState)?;
        read_cipher.rekey()?;
        self.server_app_traffic_secret = read_cipher.traffic_secret.clone();
        out.key_updated = true;

        if update_req == 1 {
            let reply = wrap_handshake(HandshakeType::KeyUpdate, &[0u8]);
            let write_cipher = self.write_cipher.as_mut().ok_or(Tls13Error::InvalidState)?;
            let rec = write_cipher.encrypt_record(ContentType::Handshake, &reply, 0)?;
            out.outbound_records.extend_from_slice(&rec);
            write_cipher.rekey()?;
            self.client_app_traffic_secret = write_cipher.traffic_secret.clone();
        }
        Ok(())
    }

    /// Encrypts arbitrary application data into one or more TLS 1.3 `ApplicationData` records.
    pub fn encrypt_app_data(&mut self, plaintext: &[u8]) -> Result<Vec<u8>, Tls13Error> {
        if self.state != Tls13ClientState::Connected {
            return Err(Tls13Error::InvalidState);
        }
        let write_cipher = self.write_cipher.as_mut().ok_or(Tls13Error::InvalidState)?;
        let mut out = Vec::new();
        for chunk in plaintext.chunks(MAX_RECORD_PLAINTEXT_LEN) {
            let rec = write_cipher.encrypt_record(ContentType::ApplicationData, chunk, 0)?;
            out.extend_from_slice(&rec);
        }
        Ok(out)
    }

    /// Initiates a client-side `KeyUpdate` and rotates the client write traffic keys.
    pub fn request_key_update(&mut self, request_peer_update: bool) -> Result<Vec<u8>, Tls13Error> {
        if self.state != Tls13ClientState::Connected {
            return Err(Tls13Error::InvalidState);
        }
        let msg = wrap_handshake(HandshakeType::KeyUpdate, &[u8::from(request_peer_update)]);
        let write_cipher = self.write_cipher.as_mut().ok_or(Tls13Error::InvalidState)?;
        let rec = write_cipher.encrypt_record(ContentType::Handshake, &msg, 0)?;
        write_cipher.rekey()?;
        self.client_app_traffic_secret = write_cipher.traffic_secret.clone();
        Ok(rec)
    }

    /// Sends an encrypted `close_notify` alert and closes the client state machine.
    pub fn build_close_notify(&mut self) -> Result<Vec<u8>, Tls13Error> {
        if self.state != Tls13ClientState::Connected {
            return Err(Tls13Error::InvalidState);
        }
        let write_cipher = self.write_cipher.as_mut().ok_or(Tls13Error::InvalidState)?;
        let rec = write_cipher.encrypt_record(
            ContentType::Alert,
            &[
                AlertLevel::Warning as u8,
                AlertDescription::CloseNotify.to_u8(),
            ],
            0,
        )?;
        self.state = Tls13ClientState::Closed;
        Ok(rec)
    }
}

impl Tls13Error {
    #[allow(non_upper_case_globals)]
    const IllegalCompression: Self = Self::DecodeError("illegal non-null compression method");
    #[allow(non_upper_case_globals)]
    const IllegalParameter: Self = Self::UnexpectedMessage("illegal TLS 1.3 parameter");
}

// ============================================================================
// Schannel Token-Pump Bridge Contract
// ============================================================================

/// Status returned by [`SchannelTlsBridge::initialize_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchannelStepStatus {
    /// Handshake needs another round-trip (`SEC_I_CONTINUE_NEEDED`).
    ContinueNeeded,
    /// Handshake completed cleanly (`SEC_E_OK`).
    Complete,
}

/// Output of one `InitializeSecurityContext`-style token-pump step.
#[derive(Debug, Clone)]
pub struct SchannelStepOutput {
    pub status: SchannelStepStatus,
    pub output_token: Vec<u8>,
}

/// Stateful Schannel-style token-pump wrapper around [`Tls13Client`].
///
/// Maps `InitializeSecurityContext` (`SECBUFFER_TOKEN`), `EncryptMessage`, and
/// `DecryptMessage` (`SECBUFFER_DATA`) directly onto the pure-Rust RFC 8446 engine.
#[derive(Debug)]
pub struct SchannelTlsBridge {
    client: Tls13Client,
    started: bool,
}

impl SchannelTlsBridge {
    #[must_use]
    pub fn new(config: Tls13ClientConfig) -> Self {
        Self {
            client: Tls13Client::new(config),
            started: false,
        }
    }

    #[must_use]
    pub const fn client(&self) -> &Tls13Client {
        &self.client
    }

    /// Runs one step of the TLS 1.3 handshake token pump.
    pub fn initialize_step(
        &mut self,
        input_token: &[u8],
    ) -> Result<SchannelStepOutput, Tls13Error> {
        if !self.started {
            let ch = self.client.build_client_hello()?;
            self.started = true;
            return Ok(SchannelStepOutput {
                status: SchannelStepStatus::ContinueNeeded,
                output_token: ch,
            });
        }
        let out = self.client.process_incoming_bytes(input_token)?;
        if self.client.state() == Tls13ClientState::Closed {
            return Err(Tls13Error::PeerAlert(
                AlertLevel::Warning,
                AlertDescription::CloseNotify,
            ));
        }
        let status = if self.client.state() == Tls13ClientState::Connected {
            SchannelStepStatus::Complete
        } else {
            SchannelStepStatus::ContinueNeeded
        };
        Ok(SchannelStepOutput {
            status,
            output_token: out.outbound_records,
        })
    }

    /// Equivalent to `EncryptMessage` for an established TLS 1.3 session.
    pub fn encrypt_message(&mut self, plaintext: &[u8]) -> Result<Vec<u8>, Tls13Error> {
        self.client.encrypt_app_data(plaintext)
    }

    /// Equivalent to `DecryptMessage` for an established TLS 1.3 session.
    pub fn decrypt_message(&mut self, ciphertext_records: &[u8]) -> Result<Vec<u8>, Tls13Error> {
        let out = self.client.process_incoming_bytes(ciphertext_records)?;
        Ok(out.app_data)
    }

    /// Detailed `DecryptMessage` exposing `close_notify_received` and `outbound_records` (e.g. `KeyUpdate` replies).
    pub fn decrypt_record_detailed(
        &mut self,
        ciphertext_records: &[u8],
    ) -> Result<Tls13ClientOutput, Tls13Error> {
        self.client.process_incoming_bytes(ciphertext_records)
    }

    /// Builds an encrypted TLS 1.3 `close_notify` alert record.
    pub fn build_close_notify(&mut self) -> Result<Vec<u8>, Tls13Error> {
        self.client.build_close_notify()
    }
}

// ============================================================================
// Tests: RFC 7748, RFC 8448, RFC 8446, Loopback Handshakes & Fuzzing
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::bcrypt::bcrypt_asym::{
        ecdsa_p256_sign_hash, p256_public_from_private,
    };

    fn to_hex(bytes: &[u8]) -> String {
        use std::fmt::Write;
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    fn from_hex(hex: &str) -> Vec<u8> {
        let bytes = hex.as_bytes();
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for pair in bytes.chunks_exact(2) {
            let hi = (pair[0] as char).to_digit(16).expect("valid hex") as u8;
            let lo = (pair[1] as char).to_digit(16).expect("valid hex") as u8;
            out.push((hi << 4) | lo);
        }
        out
    }

    fn hex32(hex: &str) -> [u8; 32] {
        from_hex(hex).try_into().expect("32-byte hex")
    }

    // ---- Minimal DER builders for self-signed synthetic test certificates ----

    fn der_len(len: usize) -> Vec<u8> {
        if len < 0x80 {
            vec![len as u8]
        } else if len <= 0xFF {
            vec![0x81, len as u8]
        } else {
            vec![0x82, ((len >> 8) & 0xFF) as u8, (len & 0xFF) as u8]
        }
    }

    fn der_tlv(tag: u8, content: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(1 + 3 + content.len());
        out.push(tag);
        out.extend_from_slice(&der_len(content.len()));
        out.extend_from_slice(content);
        out
    }

    fn der_int_be(val: &[u8]) -> Vec<u8> {
        let trimmed = val
            .iter()
            .position(|&b| b != 0)
            .map_or(&val[val.len() - 1..], |idx| &val[idx..]);
        let mut content = Vec::with_capacity(trimmed.len() + 1);
        if (trimmed[0] & 0x80) != 0 {
            content.push(0x00);
        }
        content.extend_from_slice(trimmed);
        der_tlv(0x02, &content)
    }

    fn encode_der_ecdsa_sig(rs: &[u8; 64]) -> Vec<u8> {
        let mut body = der_int_be(&rs[..32]);
        body.extend_from_slice(&der_int_be(&rs[32..64]));
        der_tlv(0x30, &body)
    }

    fn build_synthetic_x509_cert_with_spki(spki_der: &[u8]) -> Vec<u8> {
        let version = der_tlv(0xA0, &der_tlv(0x02, &[2]));
        let serial = der_tlv(0x02, &[1]);
        let alg_id = der_tlv(0x30, &der_tlv(0x06, OID_EC_PUBLIC_KEY));
        let empty_name = der_tlv(0x30, &[]);
        let validity = der_tlv(0x30, &[]);

        let mut tbs_body = Vec::new();
        tbs_body.extend_from_slice(&version);
        tbs_body.extend_from_slice(&serial);
        tbs_body.extend_from_slice(&alg_id);
        tbs_body.extend_from_slice(&empty_name);
        tbs_body.extend_from_slice(&validity);
        tbs_body.extend_from_slice(&empty_name);
        tbs_body.extend_from_slice(spki_der);
        let tbs = der_tlv(0x30, &tbs_body);

        let mut cert_body = tbs;
        cert_body.extend_from_slice(&alg_id);
        cert_body.extend_from_slice(&der_tlv(0x03, &[0x00, 0x01]));
        der_tlv(0x30, &cert_body)
    }

    fn build_p256_spki(x: &[u8; 32], y: &[u8; 32]) -> Vec<u8> {
        let mut alg_body = der_tlv(0x06, OID_EC_PUBLIC_KEY);
        alg_body.extend_from_slice(&der_tlv(0x06, OID_SECP256R1));
        let alg_id = der_tlv(0x30, &alg_body);

        let mut bit_body = Vec::with_capacity(66);
        bit_body.push(0x00);
        bit_body.push(0x04);
        bit_body.extend_from_slice(x);
        bit_body.extend_from_slice(y);
        let bit_str = der_tlv(0x03, &bit_body);

        let mut spki = alg_id;
        spki.extend_from_slice(&bit_str);
        der_tlv(0x30, &spki)
    }

    fn build_rsa_spki(rsa: &RsaKey) -> Vec<u8> {
        let mut alg_body = der_tlv(0x06, OID_RSA_ENCRYPTION);
        alg_body.extend_from_slice(&[0x05, 0x00]); // NULL
        let alg_id = der_tlv(0x30, &alg_body);

        let n_bytes = rsa.n.to_be_bytes_padded(rsa.modulus_len()).unwrap();
        let e_bytes = rsa.e.to_be_bytes_padded(3).unwrap();
        let mut rsa_pub_body = der_int_be(&n_bytes);
        rsa_pub_body.extend_from_slice(&der_int_be(&e_bytes));
        let rsa_pub = der_tlv(0x30, &rsa_pub_body);

        let mut bit_body = vec![0x00];
        bit_body.extend_from_slice(&rsa_pub);
        let bit_str = der_tlv(0x03, &bit_body);

        let mut spki = alg_id;
        spki.extend_from_slice(&bit_str);
        der_tlv(0x30, &spki)
    }

    // ---- Deterministic in-memory TLS 1.3 loopback test server ----

    enum TestServerSigningKey {
        P256 { priv_d: [u8; 32], cert_der: Vec<u8> },
        Rsa { key: RsaKey, cert_der: Vec<u8> },
    }

    impl TestServerSigningKey {
        fn new_p256(seed_byte: u8) -> Self {
            let mut priv_d = [seed_byte; 32];
            priv_d[0] = 0x11;
            priv_d[31] = 0x42;
            let (qx, qy) = p256_public_from_private(&priv_d).expect("valid P-256 scalar");
            let cert_der = build_synthetic_x509_cert_with_spki(&build_p256_spki(&qx, &qy));
            Self::P256 { priv_d, cert_der }
        }

        fn new_rsa_1024() -> Self {
            let key = RsaKey::generate(1024).expect("RSA-1024 generation");
            let cert_der = build_synthetic_x509_cert_with_spki(&build_rsa_spki(&key));
            Self::Rsa { key, cert_der }
        }

        fn cert_der(&self) -> &[u8] {
            match self {
                Self::P256 { cert_der, .. } | Self::Rsa { cert_der, .. } => cert_der,
            }
        }

        fn sign_cert_verify(&self, th: &[u8]) -> (SignatureScheme, Vec<u8>) {
            let msg = build_server_cert_verify_message(th);
            match self {
                Self::P256 { priv_d, .. } => {
                    let digest = HashAlg::Sha256.digest(&msg);
                    let rs = ecdsa_p256_sign_hash(priv_d, &digest).expect("ECDSA sign");
                    (
                        SignatureScheme::EcdsaSecp256r1Sha256,
                        encode_der_ecdsa_sig(&rs),
                    )
                }
                Self::Rsa { key, .. } => {
                    let digest = HashAlg::Sha256.digest(&msg);
                    let sig = key
                        .sign_pss(HashAlg::Sha256, &digest, HashAlg::Sha256.digest_len())
                        .expect("RSA-PSS sign");
                    (SignatureScheme::RsaPssRsaeSha256, sig)
                }
            }
        }
    }

    struct TestServerConfig {
        suite: CipherSuite,
        group: NamedGroup,
        send_hrr_first: bool,
        send_double_hrr: bool,
        tamper_cert_verify: bool,
        tamper_server_finished: bool,
        tamper_version: Option<u16>,
        alpn: Option<Vec<u8>>,
        signing_key: TestServerSigningKey,
    }

    struct TestTls13Server {
        cfg: TestServerConfig,
        transcript: TranscriptHash,
        framer: RecordFramer,
        hrr_sent: bool,
        server_hs_cipher: Option<RecordCipher>,
        client_hs_cipher: Option<RecordCipher>,
        server_app_cipher: Option<RecordCipher>,
        client_app_cipher: Option<RecordCipher>,
        client_hs_secret: Vec<u8>,
        connected: bool,
    }

    impl TestTls13Server {
        fn new(cfg: TestServerConfig) -> Self {
            Self {
                cfg,
                transcript: TranscriptHash::new(),
                framer: RecordFramer::new(),
                hrr_sent: false,
                server_hs_cipher: None,
                client_hs_cipher: None,
                server_app_cipher: None,
                client_app_cipher: None,
                client_hs_secret: Vec::new(),
                connected: false,
            }
        }

        fn parse_client_hello(body: &[u8]) -> (Vec<u8>, Vec<(NamedGroup, Vec<u8>)>) {
            let mut r = WireReader::new(body);
            let _ver = r.read_u16().unwrap();
            let _rand = r.read_bytes(32).unwrap();
            let sid = r.read_vec_u8().unwrap().to_vec();
            let _cs = r.read_vec_u16().unwrap();
            let _comp = r.read_vec_u8().unwrap();
            let ext_bytes = r.read_vec_u16().unwrap();
            let mut er = WireReader::new(ext_bytes);
            let mut shares = Vec::new();
            while er.remaining() > 0 {
                let et = er.read_u16().unwrap();
                let ev = er.read_vec_u16().unwrap();
                if et == ext_type::KEY_SHARE {
                    let mut kr = WireReader::new(ev);
                    let list = kr.read_vec_u16().unwrap();
                    let mut lr = WireReader::new(list);
                    while lr.remaining() > 0 {
                        let g = NamedGroup::from_u16(lr.read_u16().unwrap()).unwrap();
                        let data = lr.read_vec_u16().unwrap().to_vec();
                        shares.push((g, data));
                    }
                }
            }
            (sid, shares)
        }

        fn build_server_hello(
            &self,
            sid: &[u8],
            is_hrr: bool,
            pub_share: Option<&[u8]>,
        ) -> Vec<u8> {
            let mut body = Vec::new();
            write_u16(&mut body, TLS_LEGACY_VERSION);
            if is_hrr {
                body.extend_from_slice(&HELLO_RETRY_REQUEST_RANDOM);
            } else {
                body.extend_from_slice(&[0x5Au8; 32]);
            }
            write_vec_u8(&mut body, sid);
            write_u16(&mut body, self.cfg.suite.wire_id());
            body.push(0); // null compression

            let mut exts = Vec::new();
            let ver = self.cfg.tamper_version.unwrap_or(TLS_13_VERSION);
            write_u16(&mut exts, ext_type::SUPPORTED_VERSIONS);
            write_vec_u16(&mut exts, &ver.to_be_bytes());

            let mut ks = Vec::new();
            write_u16(&mut ks, self.cfg.group.wire_id());
            if let Some(share) = pub_share {
                write_vec_u16(&mut ks, share);
            }
            write_u16(&mut exts, ext_type::KEY_SHARE);
            write_vec_u16(&mut exts, &ks);

            if is_hrr {
                let mut cookie_ext = Vec::new();
                write_vec_u16(&mut cookie_ext, b"al-hrr-cookie");
                write_u16(&mut exts, ext_type::COOKIE);
                write_vec_u16(&mut exts, &cookie_ext);
            }

            write_vec_u16(&mut body, &exts);
            wrap_handshake(HandshakeType::ServerHello, &body)
        }

        fn process_client_bytes(&mut self, bytes: &[u8]) -> (Vec<u8>, Vec<u8>) {
            self.framer.push_bytes(bytes).unwrap();
            let mut out = Vec::new();
            let mut app = Vec::new();
            while let Some((outer_ct, raw)) = self.framer.next_record().unwrap() {
                if !self.connected && self.client_hs_cipher.is_none() {
                    let hs = &raw[TLS_RECORD_HEADER_LEN..];
                    assert_eq!(outer_ct, ContentType::Handshake);
                    let (sid, shares) = Self::parse_client_hello(&hs[4..]);
                    let alg = self.cfg.suite.hash_alg();

                    if (self.cfg.send_hrr_first && !self.hrr_sent)
                        || (self.cfg.send_double_hrr && self.hrr_sent)
                    {
                        if !self.hrr_sent {
                            self.transcript.update(hs);
                            self.transcript.replace_with_message_hash(alg);
                            self.hrr_sent = true;
                        }
                        let hrr = self.build_server_hello(&sid, true, None);
                        self.transcript.update(&hrr);
                        out.extend_from_slice(&frame_plaintext_record(
                            ContentType::Handshake,
                            TLS_LEGACY_VERSION,
                            &hrr,
                        ));
                        continue;
                    }

                    self.transcript.update(hs);
                    let peer_share = shares
                        .iter()
                        .find(|(g, _)| *g == self.cfg.group)
                        .map(|(_, d)| d.clone())
                        .expect("client provided expected group key share");
                    let kp = EphemeralKeyPair::generate(self.cfg.group).unwrap();
                    let shared = kp.agree(&peer_share).unwrap();
                    let sh = self.build_server_hello(&sid, false, Some(&kp.public_key_bytes()));
                    self.transcript.lock_algorithm(alg);
                    self.transcript.update(&sh);
                    let th_ch_sh = self.transcript.current_hash(alg);

                    let mut ks = KeySchedule::new(self.cfg.suite);
                    ks.advance_to_handshake(&shared).unwrap();
                    let (c_hs, s_hs) = ks.handshake_traffic_secrets(&th_ch_sh).unwrap();
                    let mut s_cipher =
                        RecordCipher::from_traffic_secret(self.cfg.suite, s_hs).unwrap();
                    let c_cipher =
                        RecordCipher::from_traffic_secret(self.cfg.suite, c_hs.clone()).unwrap();

                    out.extend_from_slice(&frame_plaintext_record(
                        ContentType::Handshake,
                        TLS_LEGACY_VERSION,
                        &sh,
                    ));
                    // Optional middlebox CCS record
                    out.extend_from_slice(&frame_plaintext_record(
                        ContentType::ChangeCipherSpec,
                        TLS_LEGACY_VERSION,
                        &[0x01],
                    ));

                    // EncryptedExtensions
                    let mut ee_exts = Vec::new();
                    if let Some(proto) = &self.cfg.alpn {
                        let mut p = Vec::new();
                        write_vec_u8(&mut p, proto);
                        let mut pl = Vec::new();
                        write_vec_u16(&mut pl, &p);
                        write_u16(&mut ee_exts, ext_type::ALPN);
                        write_vec_u16(&mut ee_exts, &pl);
                    }
                    let mut ee_body = Vec::new();
                    write_vec_u16(&mut ee_body, &ee_exts);
                    let ee = wrap_handshake(HandshakeType::EncryptedExtensions, &ee_body);
                    self.transcript.update(&ee);
                    out.extend_from_slice(
                        &s_cipher
                            .encrypt_record(ContentType::Handshake, &ee, 3)
                            .unwrap(),
                    );

                    // Certificate
                    let cert_der = self.cfg.signing_key.cert_der();
                    let mut entry = Vec::new();
                    entry.push(((cert_der.len() >> 16) & 0xFF) as u8);
                    entry.push(((cert_der.len() >> 8) & 0xFF) as u8);
                    entry.push((cert_der.len() & 0xFF) as u8);
                    entry.extend_from_slice(cert_der);
                    write_u16(&mut entry, 0);
                    let mut cert_body = vec![0u8]; // empty request context
                    cert_body.push(((entry.len() >> 16) & 0xFF) as u8);
                    cert_body.push(((entry.len() >> 8) & 0xFF) as u8);
                    cert_body.push((entry.len() & 0xFF) as u8);
                    cert_body.extend_from_slice(&entry);
                    let cert_msg = wrap_handshake(HandshakeType::Certificate, &cert_body);
                    self.transcript.update(&cert_msg);
                    out.extend_from_slice(
                        &s_cipher
                            .encrypt_record(ContentType::Handshake, &cert_msg, 0)
                            .unwrap(),
                    );

                    // CertificateVerify
                    let th_cv = self.transcript.current_hash(alg);
                    let (scheme, mut sig) = self.cfg.signing_key.sign_cert_verify(&th_cv);
                    if self.cfg.tamper_cert_verify {
                        let last = sig.len() - 1;
                        sig[last] ^= 0x01;
                    }
                    let mut cv_body = Vec::new();
                    write_u16(&mut cv_body, scheme.wire_id());
                    write_vec_u16(&mut cv_body, &sig);
                    let cv_msg = wrap_handshake(HandshakeType::CertificateVerify, &cv_body);
                    self.transcript.update(&cv_msg);
                    out.extend_from_slice(
                        &s_cipher
                            .encrypt_record(ContentType::Handshake, &cv_msg, 0)
                            .unwrap(),
                    );

                    // Server Finished
                    let th_sf = self.transcript.current_hash(alg);
                    let s_fin_key = derive_finished_key(alg, &s_cipher.traffic_secret).unwrap();
                    let mut s_vd = compute_finished_verify_data(alg, &s_fin_key, &th_sf);
                    if self.cfg.tamper_server_finished {
                        s_vd[0] ^= 0xFF;
                    }
                    let sf_msg = wrap_handshake(HandshakeType::Finished, &s_vd);
                    self.transcript.update(&sf_msg);
                    out.extend_from_slice(
                        &s_cipher
                            .encrypt_record(ContentType::Handshake, &sf_msg, 5)
                            .unwrap(),
                    );

                    // Derive application traffic keys
                    let th_after_sf = self.transcript.current_hash(alg);
                    ks.advance_to_master().unwrap();
                    let (c_ap, s_ap) = ks.application_traffic_secrets(&th_after_sf).unwrap();

                    self.server_hs_cipher = Some(s_cipher);
                    self.client_hs_cipher = Some(c_cipher);
                    self.server_app_cipher =
                        Some(RecordCipher::from_traffic_secret(self.cfg.suite, s_ap).unwrap());
                    self.client_app_cipher =
                        Some(RecordCipher::from_traffic_secret(self.cfg.suite, c_ap).unwrap());
                    self.client_hs_secret = c_hs;
                } else if !self.connected {
                    let c_hs = self.client_hs_cipher.as_mut().unwrap();
                    let (inner_ct, payload) = c_hs.decrypt_record(&raw).unwrap();
                    assert_eq!(inner_ct, ContentType::Handshake);
                    assert_eq!(payload[0], HandshakeType::Finished as u8);
                    let alg = self.cfg.suite.hash_alg();
                    let c_fin_key = derive_finished_key(alg, &self.client_hs_secret).unwrap();
                    let th = self.transcript.current_hash(alg);
                    let expected = compute_finished_verify_data(alg, &c_fin_key, &th);
                    assert!(constant_time_eq(&payload[4..], &expected));
                    self.connected = true;
                } else {
                    let c_ap = self.client_app_cipher.as_mut().unwrap();
                    let (inner_ct, payload) = c_ap.decrypt_record(&raw).unwrap();
                    match inner_ct {
                        ContentType::ApplicationData => app.extend_from_slice(&payload),
                        ContentType::Handshake if payload[0] == HandshakeType::KeyUpdate as u8 => {
                            c_ap.rekey().unwrap();
                        }
                        ContentType::Alert => {}
                        other => panic!("unexpected inner content type: {other:?}"),
                    }
                }
            }
            (out, app)
        }

        fn send_app_data(&mut self, data: &[u8]) -> Vec<u8> {
            let s_ap = self.server_app_cipher.as_mut().unwrap();
            let mut out = Vec::new();
            for chunk in data.chunks(MAX_RECORD_PLAINTEXT_LEN) {
                out.extend_from_slice(
                    &s_ap
                        .encrypt_record(ContentType::ApplicationData, chunk, 0)
                        .unwrap(),
                );
            }
            out
        }

        fn send_new_session_ticket(&mut self) -> Vec<u8> {
            let mut body = Vec::new();
            body.extend_from_slice(&7200u32.to_be_bytes());
            body.extend_from_slice(&0x1234_5678u32.to_be_bytes());
            write_vec_u8(&mut body, &[1, 2, 3, 4]);
            write_vec_u16(&mut body, b"synthetic-session-ticket-payload");
            write_u16(&mut body, 0);
            let msg = wrap_handshake(HandshakeType::NewSessionTicket, &body);
            self.server_app_cipher
                .as_mut()
                .unwrap()
                .encrypt_record(ContentType::Handshake, &msg, 0)
                .unwrap()
        }

        fn send_key_update(&mut self, request_peer_update: bool) -> Vec<u8> {
            let msg = wrap_handshake(HandshakeType::KeyUpdate, &[u8::from(request_peer_update)]);
            let s_ap = self.server_app_cipher.as_mut().unwrap();
            let rec = s_ap
                .encrypt_record(ContentType::Handshake, &msg, 0)
                .unwrap();
            s_ap.rekey().unwrap();
            rec
        }

        fn send_close_notify(&mut self) -> Vec<u8> {
            self.server_app_cipher
                .as_mut()
                .unwrap()
                .encrypt_record(
                    ContentType::Alert,
                    &[
                        AlertLevel::Warning as u8,
                        AlertDescription::CloseNotify.to_u8(),
                    ],
                    0,
                )
                .unwrap()
        }
    }

    #[test]
    fn rfc_7748_x25519_section_6_1_vectors_and_low_order_rejection() {
        // Section 6.1 Diffie-Hellman key pair test vector
        let alice_priv = hex32("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a");
        let alice_pub = x25519_public_key(&alice_priv);
        assert_eq!(
            to_hex(&alice_pub),
            "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a"
        );

        let bob_priv = hex32("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb");
        let bob_pub = x25519_public_key(&bob_priv);
        assert_eq!(
            to_hex(&bob_pub),
            "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f"
        );

        let alice_shared = x25519_diffie_hellman(&alice_priv, &bob_pub).unwrap();
        let bob_shared = x25519_diffie_hellman(&bob_priv, &alice_pub).unwrap();
        assert_eq!(alice_shared, bob_shared);
        assert_eq!(
            to_hex(&alice_shared),
            "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"
        );

        // Section 5.2 scalar-multiplication test vector 1
        let v1_k = hex32("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4");
        let v1_u = hex32("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c");
        assert_eq!(
            to_hex(&x25519(&v1_k, &v1_u)),
            "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552"
        );

        // Section 5.2 / 6.1 iterated X25519 vectors starting from k = u = 9 (1 and 1,000 iterations)
        let mut k = X25519_BASEPOINT;
        let mut u = X25519_BASEPOINT;

        let iter_1 = x25519(&k, &u);
        assert_eq!(
            to_hex(&iter_1),
            "422c8e7a6227d7bca1350b3e2bb7279f7897b87bb6854b783c60e80311ae3079"
        );
        u = k;
        k = iter_1;
        for _ in 1..1_000 {
            let next = x25519(&k, &u);
            u = k;
            k = next;
        }
        assert_eq!(
            to_hex(&k),
            "684cf59ba83309552800ef566f2f4d3c1c3887c49360e3875f2eb94d99532c51"
        );

        // MSB bit 255 of u-coordinate must be masked out (RFC 7748 Section 5)
        let mut bob_pub_high_bit = bob_pub;
        bob_pub_high_bit[31] |= 0x80;
        assert_eq!(
            x25519_diffie_hellman(&alice_priv, &bob_pub_high_bit).unwrap(),
            alice_shared
        );

        // Clamping verification
        let clamped = x25519_clamp_scalar(&[0xFF; 32]);
        assert_eq!(clamped[0] & 0x07, 0);
        assert_eq!(clamped[31] & 0x80, 0);
        assert_eq!(clamped[31] & 0x40, 0x40);

        // Low-order / small-subgroup points MUST be rejected
        let low_order_points: [&str; 4] = [
            "0000000000000000000000000000000000000000000000000000000000000000",
            "0100000000000000000000000000000000000000000000000000000000000000",
            "e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800",
            "5f9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f1157",
        ];
        for pt in low_order_points {
            let p = hex32(pt);
            assert_eq!(
                x25519_diffie_hellman(&alice_priv, &p),
                Err(Tls13Error::LowOrderPublicKey)
            );
        }
    }

    #[test]
    fn rfc_8448_section_3_key_schedule_vectors() {
        // RFC 8448 Section 3 (TLS_AES_128_GCM_SHA256)
        let mut ks = KeySchedule::new(CipherSuite::TlsAes128GcmSha256);
        assert_eq!(
            to_hex(ks.early_secret()),
            "33ad0a1c607ec03b09e6cd9893680ce210adf300aa1f2660e1b22e10f170f92a"
        );

        let empty_sha256 = empty_transcript_hash(HashAlg::Sha256);
        let derived_for_hs = derive_secret_from_hash(
            HashAlg::Sha256,
            ks.early_secret(),
            b"derived",
            &empty_sha256,
        )
        .unwrap();
        assert_eq!(
            to_hex(&derived_for_hs),
            "6f2615a108c702c5678f54fc9dbab69716c076189c48250cebeac3576c3611ba"
        );

        // RFC 8448 Section 3 X25519 shared secret
        let ecdhe = from_hex("8bd4054fb55b9d63fdfbacf9f04b9f0d35e6d63f537563efd46272900f89492d");
        let hs_secret = ks.advance_to_handshake(&ecdhe).unwrap();
        assert_eq!(
            to_hex(&hs_secret),
            "1dc826e93606aa6fdc0aadc12f741b01046aa6b99f691ed221a9f0ca043fbeac"
        );

        // Server handshake write key & IV from RFC 8448 Section 3 s_hs_traffic secret
        let s_hs_traffic =
            from_hex("b67b7d690cc16c4e75e54213cb2d37b4e9c912bcded9105d42befd59d391ad38");
        let s_hs_keys =
            derive_traffic_keys(CipherSuite::TlsAes128GcmSha256, &s_hs_traffic).unwrap();
        assert_eq!(to_hex(&s_hs_keys.key), "3fce516009c21727d0f2e4e86ee403bc");
        assert_eq!(to_hex(&s_hs_keys.iv), "5d313eb2671276ee13000b30");

        let derived_for_master = derive_secret_from_hash(
            HashAlg::Sha256,
            ks.handshake_secret(),
            b"derived",
            &empty_sha256,
        )
        .unwrap();
        assert_eq!(
            to_hex(&derived_for_master),
            "43de77e0c77713859a944db9db2590b53190a65b3ee2e4f12dd7a0bb7ce254b4"
        );

        let master_secret = ks.advance_to_master().unwrap();
        assert_eq!(
            to_hex(&master_secret),
            "18df06843d13a08bf2a449844c5f8a478001bc4d4c627984d5a41da8d0402919"
        );

        // Verify SHA-384 suite produces distinct 48-byte secrets and 32-byte AES-256 key
        let mut ks384 = KeySchedule::new(CipherSuite::TlsAes256GcmSha384);
        assert_eq!(ks384.early_secret().len(), 48);
        ks384.advance_to_handshake(&[0x42u8; 32]).unwrap();
        let (c_hs384, s_hs384) = ks384.handshake_traffic_secrets(&[0x11u8; 48]).unwrap();
        assert_eq!(c_hs384.len(), 48);
        assert_eq!(s_hs384.len(), 48);
        assert_ne!(c_hs384, s_hs384);
        let keys384 = derive_traffic_keys(CipherSuite::TlsAes256GcmSha384, &c_hs384).unwrap();
        assert_eq!(keys384.key.len(), 32);
        assert_eq!(keys384.iv.len(), 12);
        let next384 = update_traffic_secret(HashAlg::Sha384, &c_hs384).unwrap();
        assert_eq!(next384.len(), 48);
        assert_ne!(next384, c_hs384);
    }

    #[test]
    fn rfc_8446_record_layer_roundtrip_padding_and_overflow_caps() {
        let secret = vec![0xA5u8; 32];
        let mut tx =
            RecordCipher::from_traffic_secret(CipherSuite::TlsAes128GcmSha256, secret.clone())
                .unwrap();
        let mut rx =
            RecordCipher::from_traffic_secret(CipherSuite::TlsAes128GcmSha256, secret).unwrap();

        // Empty payload, normal payload, padded payload, max-size payload
        let r0 = tx
            .encrypt_record(ContentType::ApplicationData, &[], 0)
            .unwrap();
        assert_eq!(
            rx.decrypt_record(&r0).unwrap(),
            (ContentType::ApplicationData, Vec::new())
        );

        let r1 = tx
            .encrypt_record(ContentType::ApplicationData, b"hello tls13", 17)
            .unwrap();
        assert_eq!(
            rx.decrypt_record(&r1).unwrap(),
            (ContentType::ApplicationData, b"hello tls13".to_vec())
        );

        let max_pt = vec![0x55u8; MAX_RECORD_PLAINTEXT_LEN];
        let rmax = tx
            .encrypt_record(ContentType::ApplicationData, &max_pt, 0)
            .unwrap();
        assert_eq!(
            rx.decrypt_record(&rmax).unwrap(),
            (ContentType::ApplicationData, max_pt)
        );

        // Over-limit plaintext rejected
        let too_big = vec![0x55u8; MAX_RECORD_PLAINTEXT_LEN + 1];
        assert_eq!(
            tx.encrypt_record(ContentType::ApplicationData, &too_big, 0),
            Err(Tls13Error::RecordOverflow)
        );

        // Tampered tag, ciphertext, and header rejected
        let mut bad_tag = r1.clone();
        let last = bad_tag.len() - 1;
        bad_tag[last] ^= 0x01;
        assert_eq!(rx.decrypt_record(&bad_tag), Err(Tls13Error::BadRecordMac));

        let mut bad_aad = r1.clone();
        bad_aad[2] ^= 0x01;
        assert!(rx.decrypt_record(&bad_aad).is_err());

        // Oversized wire record rejected
        let mut oversized = vec![ContentType::ApplicationData as u8, 0x03, 0x03];
        let over_len = (MAX_RECORD_CIPHERTEXT_LEN + 1) as u16;
        oversized.extend_from_slice(&over_len.to_be_bytes());
        oversized.resize(5 + over_len as usize, 0);
        assert_eq!(
            rx.decrypt_record(&oversized),
            Err(Tls13Error::RecordOverflow)
        );

        // Sequence number overflow protection
        tx.set_sequence_for_test(u64::MAX);
        assert_eq!(
            tx.encrypt_record(ContentType::ApplicationData, b"x", 0),
            Err(Tls13Error::SequenceOverflow)
        );
        rx.set_sequence_for_test(u64::MAX);
        assert_eq!(rx.decrypt_record(&r1), Err(Tls13Error::SequenceOverflow));

        // Truncated ciphertext fragment (only tag length, missing inner content type byte)
        // must fail before touching sequence number.
        let mut rx_trunc =
            RecordCipher::from_traffic_secret(CipherSuite::TlsAes128GcmSha256, vec![0xA5u8; 32])
                .unwrap();
        let mut trunc = vec![ContentType::ApplicationData as u8, 0x03, 0x03];
        trunc.extend_from_slice(&(AEAD_TAG_LEN as u16).to_be_bytes());
        trunc.resize(TLS_RECORD_HEADER_LEN + AEAD_TAG_LEN, 0);
        assert_eq!(
            rx_trunc.decrypt_record(&trunc),
            Err(Tls13Error::RecordOverflow)
        );
        assert_eq!(rx_trunc.sequence_number(), 0);

        // Trailing garbage after a valid encrypted record must be rejected.
        let mut trailing = r1;
        trailing.push(0xFF);
        assert!(matches!(
            rx_trunc.decrypt_record(&trailing),
            Err(Tls13Error::DecodeError(_))
        ));
        assert_eq!(rx_trunc.sequence_number(), 0);

        // RFC 8446 Section 5.1: plaintext Handshake records > 16384 bytes must be rejected.
        let mut framer = RecordFramer::new();
        let mut over_pt_hdr = vec![ContentType::Handshake as u8, 0x03, 0x03];
        over_pt_hdr.extend_from_slice(&((MAX_RECORD_PLAINTEXT_LEN + 1) as u16).to_be_bytes());
        framer.push_bytes(&over_pt_hdr).unwrap();
        assert_eq!(framer.next_record(), Err(Tls13Error::RecordOverflow));

        // Zero-length plaintext Handshake record must be rejected by the client.
        let mut client = Tls13Client::new(Tls13ClientConfig::new("edge.local"));
        client.build_client_hello().unwrap();
        let empty_hs = frame_plaintext_record(ContentType::Handshake, TLS_LEGACY_VERSION, &[]);
        assert!(matches!(
            client.process_incoming_bytes(&empty_hs),
            Err(Tls13Error::UnexpectedMessage(_))
        ));
    }

    #[test]
    fn loopback_tls13_x25519_aes128_gcm_sha256_ecdsa_handshake_and_key_update() {
        let mut client_cfg = Tls13ClientConfig::new("example.anotherlayer.local");
        client_cfg.verify_peer_certificate = false;
        client_cfg.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
        let mut client = Tls13Client::new(client_cfg);
        let mut server = TestTls13Server::new(TestServerConfig {
            suite: CipherSuite::TlsAes128GcmSha256,
            group: NamedGroup::X25519,
            send_hrr_first: false,
            send_double_hrr: false,
            tamper_cert_verify: false,
            tamper_server_finished: false,
            tamper_version: None,
            alpn: Some(b"h2".to_vec()),
            signing_key: TestServerSigningKey::new_p256(0x33),
        });

        let ch = client.build_client_hello().unwrap();
        let (sh_flight, _) = server.process_client_bytes(&ch);

        // Feed server flight byte-by-byte to prove streaming framer + reassembly work cleanly
        let mut client_flight = Vec::new();
        let mut completed = false;
        for chunk in sh_flight.chunks(7) {
            let out = client.process_incoming_bytes(chunk).unwrap();
            client_flight.extend_from_slice(&out.outbound_records);
            completed |= out.handshake_completed;
        }
        assert!(completed);
        assert_eq!(client.state(), Tls13ClientState::Connected);
        assert_eq!(
            client.negotiated_suite(),
            Some(CipherSuite::TlsAes128GcmSha256)
        );
        assert_eq!(client.negotiated_group(), Some(NamedGroup::X25519));
        assert_eq!(client.negotiated_alpn(), Some(&b"h2"[..]));

        let (_, _) = server.process_client_bytes(&client_flight);
        assert!(server.connected);

        // Bidirectional application data including multi-record > 16384 payload
        let req = b"GET /health HTTP/1.1\r\nHost: example.anotherlayer.local\r\n\r\n";
        let req_rec = client.encrypt_app_data(req).unwrap();
        let (_, srv_rx) = server.process_client_bytes(&req_rec);
        assert_eq!(srv_rx, req);

        let large_resp = vec![0x7Au8; MAX_RECORD_PLAINTEXT_LEN + 2_500];
        let resp_recs = server.send_app_data(&large_resp);
        let c_out = client.process_incoming_bytes(&resp_recs).unwrap();
        assert_eq!(c_out.app_data, large_resp);

        // NewSessionTicket
        let nst = server.send_new_session_ticket();
        let _ = client.process_incoming_bytes(&nst).unwrap();
        assert_eq!(client.session_tickets().len(), 1);

        // Server-initiated KeyUpdate with update_requested=1
        let ku = server.send_key_update(true);
        let ku_out = client.process_incoming_bytes(&ku).unwrap();
        assert!(ku_out.key_updated);
        assert!(!ku_out.outbound_records.is_empty());
        let (_, _) = server.process_client_bytes(&ku_out.outbound_records);

        // Verify post-KeyUpdate bidirectional encryption works with new traffic keys
        let post_req = b"post-key-update-client-ping";
        let post_rec = client.encrypt_app_data(post_req).unwrap();
        let (_, post_srv_rx) = server.process_client_bytes(&post_rec);
        assert_eq!(post_srv_rx, post_req);

        let post_resp = b"post-key-update-server-pong";
        let post_resp_rec = server.send_app_data(post_resp);
        let post_c_out = client.process_incoming_bytes(&post_resp_rec).unwrap();
        assert_eq!(post_c_out.app_data, post_resp);

        // Clean client-initiated KeyUpdate(0)
        let c_ku = client.request_key_update(false).unwrap();
        let (_, _) = server.process_client_bytes(&c_ku);
        let post_rec2 = client.encrypt_app_data(b"after-client-ku").unwrap();
        let (_, post_srv_rx2) = server.process_client_bytes(&post_rec2);
        assert_eq!(post_srv_rx2, b"after-client-ku");

        // Clean close_notify
        let cn = server.send_close_notify();
        let cn_out = client.process_incoming_bytes(&cn).unwrap();
        assert!(cn_out.close_notify_received);
        assert_eq!(client.state(), Tls13ClientState::Closed);
    }

    #[test]
    fn loopback_tls13_p256_aes256_gcm_sha384_rsa_pss_and_hrr_full_handshake() {
        let mut client_cfg = Tls13ClientConfig::new("p256.anotherlayer.local");
        client_cfg.verify_peer_certificate = false;
        // Client offers X25519 initially while server requires P-256 -> triggers HelloRetryRequest!
        client_cfg.key_share_groups = vec![NamedGroup::X25519];
        let mut client = Tls13Client::new(client_cfg);
        let mut server = TestTls13Server::new(TestServerConfig {
            suite: CipherSuite::TlsAes256GcmSha384,
            group: NamedGroup::Secp256r1,
            send_hrr_first: true,
            send_double_hrr: false,
            tamper_cert_verify: false,
            tamper_server_finished: false,
            tamper_version: None,
            alpn: None,
            signing_key: TestServerSigningKey::new_rsa_1024(),
        });

        let ch1 = client.build_client_hello().unwrap();
        let (hrr_rec, _) = server.process_client_bytes(&ch1);
        let hrr_out = client.process_incoming_bytes(&hrr_rec).unwrap();
        assert!(!hrr_out.outbound_records.is_empty());
        assert_eq!(client.state(), Tls13ClientState::WaitServerHello);

        let (sh_flight, _) = server.process_client_bytes(&hrr_out.outbound_records);
        let sh_out = client.process_incoming_bytes(&sh_flight).unwrap();
        assert!(sh_out.handshake_completed);
        assert_eq!(client.state(), Tls13ClientState::Connected);
        assert_eq!(
            client.negotiated_suite(),
            Some(CipherSuite::TlsAes256GcmSha384)
        );
        assert_eq!(client.negotiated_group(), Some(NamedGroup::Secp256r1));

        let (_, _) = server.process_client_bytes(&sh_out.outbound_records);
        assert!(server.connected);

        let msg = b"p256-aes256-gcm-sha384-rsa-pss-verified";
        let rec = client.encrypt_app_data(msg).unwrap();
        let (_, rx) = server.process_client_bytes(&rec);
        assert_eq!(rx, msg);
    }

    #[test]
    fn loopback_tls13_rejects_tampered_messages_and_downgrades() {
        let make_cfg = |host: &str| {
            let mut cfg = Tls13ClientConfig::new(host);
            cfg.verify_peer_certificate = false;
            cfg
        };
        // 1. Tampered CertificateVerify
        {
            let mut client = Tls13Client::new(make_cfg("t1.local"));
            let mut server = TestTls13Server::new(TestServerConfig {
                suite: CipherSuite::TlsAes128GcmSha256,
                group: NamedGroup::X25519,
                send_hrr_first: false,
                send_double_hrr: false,
                tamper_cert_verify: true,
                tamper_server_finished: false,
                tamper_version: None,
                alpn: None,
                signing_key: TestServerSigningKey::new_p256(0x44),
            });
            let ch = client.build_client_hello().unwrap();
            let (flight, _) = server.process_client_bytes(&ch);
            assert_eq!(
                client.process_incoming_bytes(&flight).unwrap_err(),
                Tls13Error::InvalidSignature
            );
        }

        // 2. Tampered Server Finished verify_data
        {
            let mut client = Tls13Client::new(make_cfg("t2.local"));
            let mut server = TestTls13Server::new(TestServerConfig {
                suite: CipherSuite::TlsAes128GcmSha256,
                group: NamedGroup::X25519,
                send_hrr_first: false,
                send_double_hrr: false,
                tamper_cert_verify: false,
                tamper_server_finished: true,
                tamper_version: None,
                alpn: None,
                signing_key: TestServerSigningKey::new_p256(0x55),
            });
            let ch = client.build_client_hello().unwrap();
            let (flight, _) = server.process_client_bytes(&ch);
            assert_eq!(
                client.process_incoming_bytes(&flight).unwrap_err(),
                Tls13Error::BadFinishedVerifyData
            );
        }

        // 3. Tampered AEAD tag in server flight
        {
            let mut client = Tls13Client::new(make_cfg("t3.local"));
            let mut server = TestTls13Server::new(TestServerConfig {
                suite: CipherSuite::TlsAes128GcmSha256,
                group: NamedGroup::X25519,
                send_hrr_first: false,
                send_double_hrr: false,
                tamper_cert_verify: false,
                tamper_server_finished: false,
                tamper_version: None,
                alpn: None,
                signing_key: TestServerSigningKey::new_p256(0x66),
            });
            let ch = client.build_client_hello().unwrap();
            let (mut flight, _) = server.process_client_bytes(&ch);
            let last = flight.len() - 1;
            flight[last] ^= 0x80;
            assert_eq!(
                client.process_incoming_bytes(&flight).unwrap_err(),
                Tls13Error::BadRecordMac
            );
        }

        // 4. Double HelloRetryRequest rejected
        {
            let mut client = Tls13Client::new(make_cfg("t4.local"));
            let mut server = TestTls13Server::new(TestServerConfig {
                suite: CipherSuite::TlsAes128GcmSha256,
                group: NamedGroup::Secp256r1,
                send_hrr_first: true,
                send_double_hrr: true,
                tamper_cert_verify: false,
                tamper_server_finished: false,
                tamper_version: None,
                alpn: None,
                signing_key: TestServerSigningKey::new_p256(0x77),
            });
            let ch1 = client.build_client_hello().unwrap();
            let (hrr1, _) = server.process_client_bytes(&ch1);
            let ch2 = client
                .process_incoming_bytes(&hrr1)
                .unwrap()
                .outbound_records;
            let (hrr2, _) = server.process_client_bytes(&ch2);
            assert_eq!(
                client.process_incoming_bytes(&hrr2).unwrap_err(),
                Tls13Error::TooManyHelloRetryRequests
            );
        }

        // 5. Downgrade to TLS 1.2 rejected
        {
            let mut client = Tls13Client::new(make_cfg("t5.local"));
            let mut server = TestTls13Server::new(TestServerConfig {
                suite: CipherSuite::TlsAes128GcmSha256,
                group: NamedGroup::X25519,
                send_hrr_first: false,
                send_double_hrr: false,
                tamper_cert_verify: false,
                tamper_server_finished: false,
                tamper_version: Some(TLS_LEGACY_VERSION),
                alpn: None,
                signing_key: TestServerSigningKey::new_p256(0x88),
            });
            let ch = client.build_client_hello().unwrap();
            let (flight, _) = server.process_client_bytes(&ch);
            assert_eq!(
                client.process_incoming_bytes(&flight).unwrap_err(),
                Tls13Error::UnsupportedVersion
            );
        }
    }

    #[test]
    fn schannel_bridge_token_pump_roundtrip() {
        let mut cfg = Tls13ClientConfig::new("schannel.local");
        cfg.verify_peer_certificate = false;
        let mut bridge = SchannelTlsBridge::new(cfg);
        let mut server = TestTls13Server::new(TestServerConfig {
            suite: CipherSuite::TlsAes128GcmSha256,
            group: NamedGroup::X25519,
            send_hrr_first: false,
            send_double_hrr: false,
            tamper_cert_verify: false,
            tamper_server_finished: false,
            tamper_version: None,
            alpn: None,
            signing_key: TestServerSigningKey::new_p256(0x21),
        });

        let step1 = bridge.initialize_step(&[]).unwrap();
        assert_eq!(step1.status, SchannelStepStatus::ContinueNeeded);

        let (sh_flight, _) = server.process_client_bytes(&step1.output_token);
        let step2 = bridge.initialize_step(&sh_flight).unwrap();
        assert_eq!(step2.status, SchannelStepStatus::Complete);

        let (_, _) = server.process_client_bytes(&step2.output_token);
        let ct = bridge.encrypt_message(b"schannel-secret").unwrap();
        let (_, rx) = server.process_client_bytes(&ct);
        assert_eq!(rx, b"schannel-secret");

        let srv_ct = server.send_app_data(b"schannel-reply");
        let pt = bridge.decrypt_message(&srv_ct).unwrap();
        assert_eq!(pt, b"schannel-reply");
    }

    #[test]
    fn fuzz_2500_malformed_tls13_records_and_handshake_messages() {
        let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || -> u64 {
            let mut x = rng_state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            rng_state = x;
            x
        };

        for iter in 0..2_500usize {
            let len = (next_u64() % 280) as usize;
            let mut buf = vec![0u8; len];
            for b in &mut buf {
                *b = (next_u64() & 0xFF) as u8;
            }

            // Inject valid-looking record / handshake headers on half of cases to exercise deep parsing.
            if iter % 2 == 0 && len >= 9 {
                buf[0] = ContentType::Handshake as u8;
                buf[1] = 0x03;
                buf[2] = 0x03;
                let frag_len = (len - 5) as u16;
                buf[3..5].copy_from_slice(&frag_len.to_be_bytes());
                let hs_types = [1u8, 2, 4, 8, 11, 13, 15, 20, 24, 254];
                buf[5] = hs_types[iter % hs_types.len()];
                let hs_len = len.saturating_sub(9);
                buf[6] = ((hs_len >> 16) & 0xFF) as u8;
                buf[7] = ((hs_len >> 8) & 0xFF) as u8;
                buf[8] = (hs_len & 0xFF) as u8;
            }

            let mut client = Tls13Client::new(Tls13ClientConfig::new("fuzz.local"));
            let _ = client.build_client_hello();
            let _ = client.process_incoming_bytes(&buf);

            // Also fuzz standalone parsers directly.
            let _ = parse_server_hello(&buf);
            let _ = parse_encrypted_extensions(&buf);
            let _ = parse_certificate_message(&buf);
            let _ = parse_certificate_verify(&buf);
            let _ = parse_new_session_ticket(&buf);
            let _ = parse_der_ecdsa_p256_sig(&buf);
            let _ = extract_x509_spki_key(&buf);

            // Fuzz streaming framer with huge claimed record lengths (must reject cleanly).
            let mut framer = RecordFramer::new();
            let _ = framer.push_bytes(&buf);
            let _ = framer.next_record();
        }
    }

    #[test]
    fn fuzz_1000_entry696_malformed_tls_records_and_handshakes() {
        let mut cipher =
            RecordCipher::from_traffic_secret(CipherSuite::TlsAes128GcmSha256, vec![0x3Cu8; 32])
                .unwrap();
        let mut rng_state = 0x243F_6A88_85A3_08D3u64;
        let mut next_u64 = || -> u64 {
            let mut x = rng_state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            rng_state = x;
            x
        };

        for iter in 0..1_000usize {
            let len = (next_u64() % 300) as usize;
            let mut raw = vec![0u8; len];
            for b in &mut raw {
                *b = (next_u64() & 0xFF) as u8;
            }
            if iter % 3 == 0 && len >= TLS_RECORD_HEADER_LEN {
                let cts = [
                    ContentType::ChangeCipherSpec as u8,
                    ContentType::Alert as u8,
                    ContentType::Handshake as u8,
                    ContentType::ApplicationData as u8,
                    0xFF,
                ];
                raw[0] = cts[iter % cts.len()];
                raw[1] = 0x03;
                raw[2] = 0x03;
                let claimed = match iter % 4 {
                    0 => 0u16,
                    1 => (MAX_RECORD_PLAINTEXT_LEN + 1) as u16,
                    2 => (MAX_RECORD_CIPHERTEXT_LEN + 1) as u16,
                    _ => (len - TLS_RECORD_HEADER_LEN) as u16,
                };
                raw[3..5].copy_from_slice(&claimed.to_be_bytes());
            }

            let mut framer = RecordFramer::new();
            let _ = framer.push_bytes(&raw);
            while let Ok(Some(_)) = framer.next_record() {}

            let _ = cipher.decrypt_record(&raw);

            let mut client = Tls13Client::new(Tls13ClientConfig::new("fuzz696.local"));
            let _ = client.build_client_hello();
            let _ = client.process_incoming_bytes(&raw);
        }
    }

    #[test]
    fn x509_san_wildcard_ip_validity_and_chain_verification() {
        use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
        use test_support::{
            build_signed_x509_v3_cert, generate_test_p256_key, CertBuildOptions, CertSigner,
        };

        // RFC 6125 wildcard matching rules
        assert!(match_dns_name_rfc6125(
            "api.example.com",
            "API.EXAMPLE.COM."
        ));
        assert!(match_dns_name_rfc6125("*.example.com", "api.example.com"));
        assert!(!match_dns_name_rfc6125("*.example.com", "example.com"));
        assert!(!match_dns_name_rfc6125("*.example.com", "a.b.example.com"));
        assert!(!match_dns_name_rfc6125("*.com", "example.com"));
        assert!(!match_dns_name_rfc6125("a*.example.com", "abc.example.com"));
        assert!(!match_dns_name_rfc6125(
            "*.*.example.com",
            "a.b.example.com"
        ));

        // Fixed reference time: 2026-06-01T00:00:00Z
        let now_unix = days_from_civil(2026, 6, 1) * 86_400;
        let not_before = b"250101000000Z";
        let not_after = b"300101000000Z";

        // Build ECDSA-P256 Root CA -> Intermediate CA -> Leaf (SAN DNS wildcard + IPv4 + IPv6)
        let (root_d, root_x, root_y) = generate_test_p256_key(0x11);
        let root_spki = build_p256_spki(&root_x, &root_y);
        let root_signer = CertSigner::P256(root_d);
        let root_cert = build_signed_x509_v3_cert(
            &CertBuildOptions {
                subject_cn: "AnotherLayer Test Root CA",
                issuer_cn: "AnotherLayer Test Root CA",
                not_before,
                not_after,
                is_generalized_time: false,
                san_dns: &[],
                san_ips: &[],
                include_san: false,
                is_ca: Some((true, Some(1))),
            },
            &root_spki,
            &root_signer,
        );

        let (inter_d, inter_x, inter_y) = generate_test_p256_key(0x22);
        let inter_spki = build_p256_spki(&inter_x, &inter_y);
        let inter_signer = CertSigner::P256(inter_d);
        let inter_cert = build_signed_x509_v3_cert(
            &CertBuildOptions {
                subject_cn: "AnotherLayer Test Intermediate CA",
                issuer_cn: "AnotherLayer Test Root CA",
                not_before,
                not_after,
                is_generalized_time: false,
                san_dns: &[],
                san_ips: &[],
                include_san: false,
                is_ca: Some((true, Some(0))),
            },
            &inter_spki,
            &root_signer,
        );

        let (_leaf_d, leaf_x, leaf_y) = generate_test_p256_key(0x33);
        let leaf_spki = build_p256_spki(&leaf_x, &leaf_y);
        let leaf_cert = build_signed_x509_v3_cert(
            &CertBuildOptions {
                subject_cn: "fallback-ignored.invalid",
                issuer_cn: "AnotherLayer Test Intermediate CA",
                not_before: b"20250101000000Z",
                not_after: b"20300101000000Z",
                is_generalized_time: true,
                san_dns: &["*.loopback.local", "localhost"],
                san_ips: &[
                    IpAddr::V4(Ipv4Addr::LOCALHOST),
                    IpAddr::V6(Ipv6Addr::LOCALHOST),
                ],
                include_san: true,
                is_ca: Some((false, None)),
            },
            &leaf_spki,
            &inter_signer,
        );

        let store = Tls13TrustStore::with_root_der(&root_cert).unwrap();
        let chain = vec![leaf_cert.clone(), inter_cert.clone()];

        // Wildcard DNS, exact DNS, IPv4, IPv6 all pass
        assert!(verify_x509_chain(&chain, "api.loopback.local", &store, now_unix).is_ok());
        assert!(verify_x509_chain(&chain, "localhost", &store, now_unix).is_ok());
        assert!(verify_x509_chain(&chain, "127.0.0.1", &store, now_unix).is_ok());
        assert!(verify_x509_chain(&chain, "::1", &store, now_unix).is_ok());
        assert!(verify_x509_chain(&chain, "[::1]", &store, now_unix).is_ok());

        // CN fallback MUST be ignored when SAN extension is present
        assert_eq!(
            verify_x509_chain(&chain, "fallback-ignored.invalid", &store, now_unix).unwrap_err(),
            Tls13Error::InvalidCertificate("hostname mismatch")
        );
        // Empty trust store rejects by default
        assert_eq!(
            verify_x509_chain(&chain, "localhost", &Tls13TrustStore::empty(), now_unix)
                .unwrap_err(),
            Tls13Error::InvalidCertificate("untrusted root certificate")
        );
        // Multi-label wildcard and wrong IP rejected
        assert_eq!(
            verify_x509_chain(&chain, "a.b.loopback.local", &store, now_unix).unwrap_err(),
            Tls13Error::InvalidCertificate("hostname mismatch")
        );
        assert_eq!(
            verify_x509_chain(&chain, "127.0.0.2", &store, now_unix).unwrap_err(),
            Tls13Error::InvalidCertificate("hostname mismatch")
        );
        // Expired and not-yet-valid rejected
        let past = days_from_civil(2024, 1, 1) * 86_400;
        let future = days_from_civil(2035, 1, 1) * 86_400;
        assert_eq!(
            verify_x509_chain(&chain, "localhost", &store, past).unwrap_err(),
            Tls13Error::InvalidCertificate("certificate not yet valid")
        );
        assert_eq!(
            verify_x509_chain(&chain, "localhost", &store, future).unwrap_err(),
            Tls13Error::InvalidCertificate("certificate expired")
        );

        // Missing CA BasicConstraints on intermediate rejected
        let bad_inter = build_signed_x509_v3_cert(
            &CertBuildOptions {
                subject_cn: "AnotherLayer Test Intermediate CA",
                issuer_cn: "AnotherLayer Test Root CA",
                not_before,
                not_after,
                is_generalized_time: false,
                san_dns: &[],
                san_ips: &[],
                include_san: false,
                is_ca: Some((false, None)),
            },
            &inter_spki,
            &root_signer,
        );
        assert_eq!(
            verify_x509_chain(
                &[leaf_cert.clone(), bad_inter],
                "localhost",
                &store,
                now_unix
            )
            .unwrap_err(),
            Tls13Error::InvalidCertificate("CA BasicConstraints missing")
        );

        // Tampered certificate signature rejected
        let mut tampered_leaf = leaf_cert.clone();
        let last = tampered_leaf.len() - 1;
        tampered_leaf[last] ^= 0x01;
        assert_eq!(
            verify_x509_chain(&[tampered_leaf, inter_cert], "localhost", &store, now_unix)
                .unwrap_err(),
            Tls13Error::InvalidCertificate("certificate chain signature invalid")
        );

        // CN fallback works when SAN extension is absent (DNS only, never IP)
        let cn_only_leaf = build_signed_x509_v3_cert(
            &CertBuildOptions {
                subject_cn: "cn-only.local",
                issuer_cn: "AnotherLayer Test Root CA",
                not_before,
                not_after,
                is_generalized_time: false,
                san_dns: &[],
                san_ips: &[],
                include_san: false,
                is_ca: Some((false, None)),
            },
            &leaf_spki,
            &root_signer,
        );
        assert!(verify_x509_chain(
            std::slice::from_ref(&cn_only_leaf),
            "cn-only.local",
            &store,
            now_unix
        )
        .is_ok());
        assert_eq!(
            verify_x509_chain(&[cn_only_leaf], "127.0.0.1", &store, now_unix).unwrap_err(),
            Tls13Error::InvalidCertificate("hostname mismatch")
        );

        // RSA-PKCS1-SHA256 & RSA-PSS-SHA256 CA -> leaf verification
        let rsa_ca = RsaKey::generate(1024).expect("RSA-1024 CA");
        let rsa_ca_spki = build_rsa_spki(&rsa_ca);
        let rsa_pkcs1_signer = CertSigner::RsaPkcs1Sha256(&rsa_ca);
        let rsa_pss_signer = CertSigner::RsaPssSha256(&rsa_ca);
        let rsa_root = build_signed_x509_v3_cert(
            &CertBuildOptions {
                subject_cn: "RSA Root CA",
                issuer_cn: "RSA Root CA",
                not_before,
                not_after,
                is_generalized_time: false,
                san_dns: &[],
                san_ips: &[],
                include_san: false,
                is_ca: Some((true, None)),
            },
            &rsa_ca_spki,
            &rsa_pkcs1_signer,
        );
        let rsa_store = Tls13TrustStore::with_root_der(&rsa_root).unwrap();
        let rsa_leaf_pkcs1 = build_signed_x509_v3_cert(
            &CertBuildOptions {
                subject_cn: "rsa-pkcs1.local",
                issuer_cn: "RSA Root CA",
                not_before,
                not_after,
                is_generalized_time: false,
                san_dns: &["rsa-pkcs1.local"],
                san_ips: &[],
                include_san: true,
                is_ca: None,
            },
            &leaf_spki,
            &rsa_pkcs1_signer,
        );
        let rsa_leaf_pss = build_signed_x509_v3_cert(
            &CertBuildOptions {
                subject_cn: "rsa-pss.local",
                issuer_cn: "RSA Root CA",
                not_before,
                not_after,
                is_generalized_time: false,
                san_dns: &["rsa-pss.local"],
                san_ips: &[],
                include_san: true,
                is_ca: None,
            },
            &leaf_spki,
            &rsa_pss_signer,
        );
        assert!(
            verify_x509_chain(&[rsa_leaf_pkcs1], "rsa-pkcs1.local", &rsa_store, now_unix).is_ok()
        );
        assert!(verify_x509_chain(&[rsa_leaf_pss], "rsa-pss.local", &rsa_store, now_unix).is_ok());
    }

    #[test]
    fn tls13_client_enforces_x509_trust_store_by_default() {
        let chain = test_support::TestCaAndLeaf::new("verified.local", &[], 0x51);
        let server_cfg = || {
            test_support::LoopbackTlsServer::new(
                chain.leaf_priv,
                chain.leaf_cert.clone(),
                vec![chain.root_cert.clone()],
            )
        };

        // Default config has empty trust store -> rejects untrusted peer cert!
        {
            let mut client = Tls13Client::new(Tls13ClientConfig::new("verified.local"));
            let mut server = server_cfg();
            let ch = client.build_client_hello().unwrap();
            let (sh_flight, _) = server.process_client_bytes(&ch);
            assert_eq!(
                client.process_incoming_bytes(&sh_flight).unwrap_err(),
                Tls13Error::InvalidCertificate("untrusted root certificate")
            );
        }

        // Wrong hostname rejected even with trusted root!
        {
            let mut cfg = Tls13ClientConfig::new("wrong-host.local");
            cfg.trust_store = chain.trust_store.clone();
            let mut client = Tls13Client::new(cfg);
            let mut server = server_cfg();
            let ch = client.build_client_hello().unwrap();
            let (sh_flight, _) = server.process_client_bytes(&ch);
            assert_eq!(
                client.process_incoming_bytes(&sh_flight).unwrap_err(),
                Tls13Error::InvalidCertificate("hostname mismatch")
            );
        }

        // Matching hostname + trusted root completes handshake cleanly!
        {
            let mut cfg = Tls13ClientConfig::new("verified.local");
            cfg.trust_store = chain.trust_store.clone();
            let mut client = Tls13Client::new(cfg);
            let mut server = server_cfg();
            let ch = client.build_client_hello().unwrap();
            let (sh_flight, _) = server.process_client_bytes(&ch);
            let out = client.process_incoming_bytes(&sh_flight).unwrap();
            assert!(out.handshake_completed);
            assert_eq!(client.state(), Tls13ClientState::Connected);
        }
    }

    #[test]
    fn entry854_trailing_bytes_after_close_notify_preserve_app_data() {
        let chain = test_support::TestCaAndLeaf::new("example.test", &[], 0x54);
        let mut cfg = Tls13ClientConfig::new("example.test");
        cfg.trust_store = chain.trust_store.clone();
        let mut client = Tls13Client::new(cfg);
        let mut server =
            test_support::LoopbackTlsServer::new(chain.leaf_priv, chain.leaf_cert, Vec::new());

        let ch = client.build_client_hello().unwrap();
        let (sf, _) = server.process_client_bytes(&ch);
        let out_hs = client.process_incoming_bytes(&sf).unwrap();
        assert!(out_hs.handshake_completed);
        let _ = server.process_client_bytes(&out_hs.outbound_records);

        // Batch: encrypted app_data + encrypted close_notify + corrupted trailing bytes.
        let mut batch = server.send_app_data(b"hello-before-close");
        batch.extend_from_slice(&server.send_close_notify());
        batch.extend_from_slice(&[0x17, 0x03, 0x03, 0x00, 0x10, 0xDE, 0xAD, 0xBE, 0xEF]);

        let out = client.process_incoming_bytes(&batch).unwrap();
        assert_eq!(out.app_data, b"hello-before-close");
        assert!(out.close_notify_received);
        assert_eq!(client.state(), Tls13ClientState::Closed);
    }

    #[test]
    fn entry854_unsolicited_and_unoffered_alpn_rejected() {
        // Case 1: Client offered no ALPN, server returns "h2".
        let mut cfg1 = Tls13ClientConfig::new("example.test");
        cfg1.verify_peer_certificate = false;
        cfg1.alpn_protocols.clear();
        let mut client1 = Tls13Client::new(cfg1);
        let srv_cfg1 = TestServerConfig {
            suite: CipherSuite::TlsAes128GcmSha256,
            group: NamedGroup::X25519,
            send_hrr_first: false,
            send_double_hrr: false,
            tamper_cert_verify: false,
            tamper_server_finished: false,
            tamper_version: None,
            alpn: Some(b"h2".to_vec()),
            signing_key: TestServerSigningKey::new_p256(0x54),
        };
        let mut server1 = TestTls13Server::new(srv_cfg1);
        let ch1 = client1.build_client_hello().unwrap();
        let (flight1, _) = server1.process_client_bytes(&ch1);
        let err1 = client1.process_incoming_bytes(&flight1).unwrap_err();
        assert_eq!(err1, Tls13Error::IllegalParameter);

        // Case 2: Client offered "http/1.1", server returns unoffered "h2".
        let mut cfg2 = Tls13ClientConfig::new("example.test");
        cfg2.verify_peer_certificate = false;
        cfg2.alpn_protocols = vec![b"http/1.1".to_vec()];
        let mut client2 = Tls13Client::new(cfg2);
        let srv_cfg2 = TestServerConfig {
            suite: CipherSuite::TlsAes128GcmSha256,
            group: NamedGroup::X25519,
            send_hrr_first: false,
            send_double_hrr: false,
            tamper_cert_verify: false,
            tamper_server_finished: false,
            tamper_version: None,
            alpn: Some(b"h2".to_vec()),
            signing_key: TestServerSigningKey::new_p256(0x55),
        };
        let mut server2 = TestTls13Server::new(srv_cfg2);
        let ch2 = client2.build_client_hello().unwrap();
        let (flight2, _) = server2.process_client_bytes(&ch2);
        let err2 = client2.process_incoming_bytes(&flight2).unwrap_err();
        assert_eq!(err2, Tls13Error::IllegalParameter);
    }

    #[test]
    fn entry854_key_update_flood_rejected_and_app_data_resets_counter() {
        let chain = test_support::TestCaAndLeaf::new("example.test", &[], 0x54);
        let mut cfg = Tls13ClientConfig::new("example.test");
        cfg.trust_store = chain.trust_store.clone();
        let mut client = Tls13Client::new(cfg);
        let mut server =
            test_support::LoopbackTlsServer::new(chain.leaf_priv, chain.leaf_cert, Vec::new());

        let ch = client.build_client_hello().unwrap();
        let (sf, _) = server.process_client_bytes(&ch);
        let out_hs = client.process_incoming_bytes(&sf).unwrap();
        assert!(out_hs.handshake_completed);
        let _ = server.process_client_bytes(&out_hs.outbound_records);

        // 16 KeyUpdates, then 1 ApplicationData resets the counter.
        for _ in 0..16 {
            let ku = server.request_key_update();
            let out = client.process_incoming_bytes(&ku).unwrap();
            assert!(out.key_updated);
            let _ = server.process_client_bytes(&out.outbound_records);
        }
        let app = server.send_app_data(b"reset");
        let out_app = client.process_incoming_bytes(&app).unwrap();
        assert_eq!(out_app.app_data, b"reset");

        // Now 32 consecutive KeyUpdates succeed, and the 33rd is rejected.
        for _ in 0..MAX_CONSECUTIVE_KEY_UPDATES {
            let ku = server.request_key_update();
            let out = client.process_incoming_bytes(&ku).unwrap();
            assert!(out.key_updated);
            let _ = server.process_client_bytes(&out.outbound_records);
        }
        let ku_overflow = server.request_key_update();
        let err = client.process_incoming_bytes(&ku_overflow).unwrap_err();
        assert!(matches!(err, Tls13Error::UnexpectedMessage(_)));
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::win64_os_ext::bcrypt::bcrypt_asym::{
        ecdsa_p256_sign_hash, p256_public_from_private,
    };
    use std::net::IpAddr;

    fn der_tlv(tag: u8, content: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(content.len() + 5);
        out.push(tag);
        let len = content.len();
        if len < 0x80 {
            out.push(len as u8);
        } else if len <= 0xFF {
            out.push(0x81);
            out.push(len as u8);
        } else {
            out.push(0x82);
            out.push((len >> 8) as u8);
            out.push((len & 0xFF) as u8);
        }
        out.extend_from_slice(content);
        out
    }

    fn der_int_be(val: &[u8]) -> Vec<u8> {
        let trimmed = val
            .iter()
            .position(|&b| b != 0)
            .map_or(&val[val.len() - 1..], |idx| &val[idx..]);
        let mut content = Vec::with_capacity(trimmed.len() + 1);
        if (trimmed[0] & 0x80) != 0 {
            content.push(0x00);
        }
        content.extend_from_slice(trimmed);
        der_tlv(0x02, &content)
    }

    fn encode_der_ecdsa_sig(rs: &[u8; 64]) -> Vec<u8> {
        let mut body = der_int_be(&rs[..32]);
        body.extend_from_slice(&der_int_be(&rs[32..64]));
        der_tlv(0x30, &body)
    }

    pub(crate) fn generate_test_p256_key(seed_byte: u8) -> ([u8; 32], [u8; 32], [u8; 32]) {
        let mut priv_d = [seed_byte; 32];
        priv_d[0] = 0x13;
        priv_d[31] = 0x45;
        let (x, y) = p256_public_from_private(&priv_d).expect("valid P-256 test scalar");
        (priv_d, x, y)
    }

    fn build_p256_spki(x: &[u8; 32], y: &[u8; 32]) -> Vec<u8> {
        let mut alg_body = der_tlv(0x06, OID_EC_PUBLIC_KEY);
        alg_body.extend_from_slice(&der_tlv(0x06, OID_SECP256R1));
        let alg_id = der_tlv(0x30, &alg_body);
        let mut bit_body = Vec::with_capacity(66);
        bit_body.push(0x00);
        bit_body.push(0x04);
        bit_body.extend_from_slice(x);
        bit_body.extend_from_slice(y);
        let mut spki = alg_id;
        spki.extend_from_slice(&der_tlv(0x03, &bit_body));
        der_tlv(0x30, &spki)
    }

    fn build_cn_name(cn: &str) -> Vec<u8> {
        let mut atv = der_tlv(0x06, OID_COMMON_NAME);
        atv.extend_from_slice(&der_tlv(0x0C, cn.as_bytes()));
        let rdn = der_tlv(0x31, &der_tlv(0x30, &atv));
        der_tlv(0x30, &rdn)
    }

    pub(crate) enum CertSigner<'a> {
        P256([u8; 32]),
        RsaPkcs1Sha256(&'a RsaKey),
        RsaPssSha256(&'a RsaKey),
    }

    pub(crate) struct CertBuildOptions<'a> {
        pub subject_cn: &'a str,
        pub issuer_cn: &'a str,
        pub not_before: &'a [u8],
        pub not_after: &'a [u8],
        pub is_generalized_time: bool,
        pub san_dns: &'a [&'a str],
        pub san_ips: &'a [IpAddr],
        pub include_san: bool,
        pub is_ca: Option<(bool, Option<u32>)>,
    }

    pub(crate) fn build_signed_x509_v3_cert(
        opts: &CertBuildOptions<'_>,
        spki_der: &[u8],
        signer: &CertSigner<'_>,
    ) -> Vec<u8> {
        let sig_alg_id = match signer {
            CertSigner::P256(_) => der_tlv(0x30, &der_tlv(0x06, OID_ECDSA_WITH_SHA256)),
            CertSigner::RsaPkcs1Sha256(_) => {
                let mut body = der_tlv(0x06, OID_SHA256_WITH_RSA);
                body.extend_from_slice(&[0x05, 0x00]);
                der_tlv(0x30, &body)
            }
            CertSigner::RsaPssSha256(_) => {
                let hash_alg = der_tlv(0x30, &der_tlv(0x06, OID_SHA256));
                let mut params = der_tlv(0xA0, &hash_alg);
                params.extend_from_slice(&der_tlv(0xA2, &der_tlv(0x02, &[32])));
                let mut body = der_tlv(0x06, OID_RSASSA_PSS);
                body.extend_from_slice(&der_tlv(0x30, &params));
                der_tlv(0x30, &body)
            }
        };

        let version = der_tlv(0xA0, &der_tlv(0x02, &[2]));
        let serial = der_tlv(0x02, &[1]);
        let issuer = build_cn_name(opts.issuer_cn);
        let time_tag = if opts.is_generalized_time { 0x18 } else { 0x17 };
        let mut validity_body = der_tlv(time_tag, opts.not_before);
        validity_body.extend_from_slice(&der_tlv(time_tag, opts.not_after));
        let validity = der_tlv(0x30, &validity_body);
        let subject = build_cn_name(opts.subject_cn);

        let mut exts_body = Vec::new();
        if let Some((ca, path_len)) = opts.is_ca {
            let mut bc_seq = Vec::new();
            if ca {
                bc_seq.extend_from_slice(&der_tlv(0x01, &[0xFF]));
            }
            if let Some(pl) = path_len {
                bc_seq.extend_from_slice(&der_int_be(&pl.to_be_bytes()));
            }
            let bc_val = der_tlv(0x30, &bc_seq);
            let mut ext = der_tlv(0x06, OID_BASIC_CONSTRAINTS);
            ext.extend_from_slice(&der_tlv(0x01, &[0xFF])); // critical
            ext.extend_from_slice(&der_tlv(0x04, &bc_val));
            exts_body.extend_from_slice(&der_tlv(0x30, &ext));
        }
        if opts.include_san {
            let mut san_seq = Vec::new();
            for dns in opts.san_dns {
                san_seq.extend_from_slice(&der_tlv(0x82, dns.as_bytes()));
            }
            for ip in opts.san_ips {
                match ip {
                    IpAddr::V4(v4) => san_seq.extend_from_slice(&der_tlv(0x87, &v4.octets())),
                    IpAddr::V6(v6) => san_seq.extend_from_slice(&der_tlv(0x87, &v6.octets())),
                }
            }
            let san_val = der_tlv(0x30, &san_seq);
            let mut ext = der_tlv(0x06, OID_SUBJECT_ALT_NAME);
            ext.extend_from_slice(&der_tlv(0x04, &san_val));
            exts_body.extend_from_slice(&der_tlv(0x30, &ext));
        }

        let mut tbs_body = Vec::new();
        tbs_body.extend_from_slice(&version);
        tbs_body.extend_from_slice(&serial);
        tbs_body.extend_from_slice(&sig_alg_id);
        tbs_body.extend_from_slice(&issuer);
        tbs_body.extend_from_slice(&validity);
        tbs_body.extend_from_slice(&subject);
        tbs_body.extend_from_slice(spki_der);
        if !exts_body.is_empty() {
            tbs_body.extend_from_slice(&der_tlv(0xA3, &der_tlv(0x30, &exts_body)));
        }
        let tbs = der_tlv(0x30, &tbs_body);

        let raw_sig = match signer {
            CertSigner::P256(priv_d) => {
                let digest = HashAlg::Sha256.digest(&tbs);
                let rs = ecdsa_p256_sign_hash(priv_d, &digest).expect("ECDSA cert sign");
                encode_der_ecdsa_sig(&rs)
            }
            CertSigner::RsaPkcs1Sha256(rsa) => {
                let digest = HashAlg::Sha256.digest(&tbs);
                rsa.sign_pkcs1(Some(HashAlg::Sha256), &digest)
                    .expect("RSA PKCS1 cert sign")
            }
            CertSigner::RsaPssSha256(rsa) => {
                let digest = HashAlg::Sha256.digest(&tbs);
                rsa.sign_pss(HashAlg::Sha256, &digest, HashAlg::Sha256.digest_len())
                    .expect("RSA PSS cert sign")
            }
        };

        let mut sig_bit = Vec::with_capacity(1 + raw_sig.len());
        sig_bit.push(0x00);
        sig_bit.extend_from_slice(&raw_sig);

        let mut cert_body = tbs;
        cert_body.extend_from_slice(&sig_alg_id);
        cert_body.extend_from_slice(&der_tlv(0x03, &sig_bit));
        der_tlv(0x30, &cert_body)
    }

    pub(crate) struct TestCaAndLeaf {
        pub root_cert: Vec<u8>,
        pub leaf_cert: Vec<u8>,
        pub leaf_priv: [u8; 32],
        pub trust_store: Tls13TrustStore,
    }

    impl TestCaAndLeaf {
        pub(crate) fn new(dns_name: &str, ips: &[IpAddr], seed: u8) -> Self {
            let (ca_d, ca_x, ca_y) = generate_test_p256_key(seed);
            let ca_spki = build_p256_spki(&ca_x, &ca_y);
            let ca_signer = CertSigner::P256(ca_d);
            let root_cert = build_signed_x509_v3_cert(
                &CertBuildOptions {
                    subject_cn: "AnotherLayer Loopback Root CA",
                    issuer_cn: "AnotherLayer Loopback Root CA",
                    not_before: b"200101000000Z",
                    not_after: b"400101000000Z",
                    is_generalized_time: false,
                    san_dns: &[],
                    san_ips: &[],
                    include_san: false,
                    is_ca: Some((true, None)),
                },
                &ca_spki,
                &ca_signer,
            );

            let (leaf_d, leaf_x, leaf_y) = generate_test_p256_key(seed.wrapping_add(17));
            let leaf_spki = build_p256_spki(&leaf_x, &leaf_y);
            let dns_slice = if dns_name.is_empty() {
                vec![]
            } else {
                vec![dns_name]
            };
            let leaf_cert = build_signed_x509_v3_cert(
                &CertBuildOptions {
                    subject_cn: if dns_name.is_empty() {
                        "loopback"
                    } else {
                        dns_name
                    },
                    issuer_cn: "AnotherLayer Loopback Root CA",
                    not_before: b"200101000000Z",
                    not_after: b"400101000000Z",
                    is_generalized_time: false,
                    san_dns: &dns_slice,
                    san_ips: ips,
                    include_san: true,
                    is_ca: Some((false, None)),
                },
                &leaf_spki,
                &ca_signer,
            );
            let trust_store = Tls13TrustStore::with_root_der(&root_cert).expect("valid root cert");
            Self {
                root_cert,
                leaf_cert,
                leaf_priv: leaf_d,
                trust_store,
            }
        }
    }

    pub(crate) struct LoopbackTlsServer {
        leaf_priv: [u8; 32],
        cert_chain: Vec<Vec<u8>>,
        transcript: TranscriptHash,
        framer: RecordFramer,
        server_hs_cipher: Option<RecordCipher>,
        client_hs_cipher: Option<RecordCipher>,
        server_app_cipher: Option<RecordCipher>,
        client_app_cipher: Option<RecordCipher>,
        client_hs_secret: Vec<u8>,
        pub(crate) connected: bool,
        pub(crate) close_notify_received: bool,
        pub(crate) key_update_replies: usize,
    }

    impl LoopbackTlsServer {
        pub(crate) fn new(
            leaf_priv: [u8; 32],
            leaf_cert: Vec<u8>,
            extra_certs: Vec<Vec<u8>>,
        ) -> Self {
            let mut cert_chain = vec![leaf_cert];
            cert_chain.extend(extra_certs);
            Self {
                leaf_priv,
                cert_chain,
                transcript: TranscriptHash::new(),
                framer: RecordFramer::new(),
                server_hs_cipher: None,
                client_hs_cipher: None,
                server_app_cipher: None,
                client_app_cipher: None,
                client_hs_secret: Vec::new(),
                connected: false,
                close_notify_received: false,
                key_update_replies: 0,
            }
        }

        pub(crate) fn process_client_bytes(&mut self, data: &[u8]) -> (Vec<u8>, Vec<u8>) {
            let mut out = Vec::new();
            let mut app = Vec::new();
            self.framer.push_bytes(data).unwrap();
            while let Some((ct, raw)) = self.framer.next_record().unwrap() {
                if self.server_hs_cipher.is_none() {
                    assert_eq!(ct, ContentType::Handshake);
                    let hs = &raw[TLS_RECORD_HEADER_LEN..];
                    assert_eq!(hs[0], HandshakeType::ClientHello as u8);
                    let mut r = WireReader::new(&hs[4..]);
                    let _ver = r.read_u16().unwrap();
                    let _rand = r.read_bytes(32).unwrap();
                    let sid = r.read_vec_u8().unwrap().to_vec();
                    let _cs = r.read_vec_u16().unwrap();
                    let _comp = r.read_vec_u8().unwrap();
                    let ext_bytes = r.read_vec_u16().unwrap();
                    let mut er = WireReader::new(ext_bytes);
                    let mut client_x25519 = None;
                    while er.remaining() > 0 {
                        let et = er.read_u16().unwrap();
                        let ev = er.read_vec_u16().unwrap();
                        if et == ext_type::KEY_SHARE {
                            let mut kr = WireReader::new(ev);
                            let list = kr.read_vec_u16().unwrap();
                            let mut lr = WireReader::new(list);
                            while lr.remaining() > 0 {
                                let g = lr.read_u16().unwrap();
                                let kd = lr.read_vec_u16().unwrap();
                                if g == NamedGroup::X25519.wire_id() {
                                    client_x25519 = Some(kd.to_vec());
                                }
                            }
                        }
                    }
                    let suite = CipherSuite::TlsAes128GcmSha256;
                    let alg = suite.hash_alg();
                    self.transcript.lock_algorithm(alg);
                    self.transcript.update(hs);

                    let (srv_priv, srv_pub) = x25519_generate_keypair().unwrap();
                    let mut peer = [0u8; 32];
                    peer.copy_from_slice(&client_x25519.expect("client X25519 share"));
                    let shared = x25519_diffie_hellman(&srv_priv, &peer).unwrap();

                    let mut sh_body = Vec::new();
                    write_u16(&mut sh_body, TLS_LEGACY_VERSION);
                    sh_body.extend_from_slice(&[0x5Au8; 32]);
                    write_vec_u8(&mut sh_body, &sid);
                    write_u16(&mut sh_body, suite.wire_id());
                    sh_body.push(0);
                    let mut exts = Vec::new();
                    write_u16(&mut exts, ext_type::SUPPORTED_VERSIONS);
                    write_vec_u16(&mut exts, &TLS_13_VERSION.to_be_bytes());
                    let mut ks_val = Vec::new();
                    write_u16(&mut ks_val, NamedGroup::X25519.wire_id());
                    write_vec_u16(&mut ks_val, &srv_pub);
                    write_u16(&mut exts, ext_type::KEY_SHARE);
                    write_vec_u16(&mut exts, &ks_val);
                    write_vec_u16(&mut sh_body, &exts);
                    let sh_msg = wrap_handshake(HandshakeType::ServerHello, &sh_body);
                    self.transcript.update(&sh_msg);
                    out.extend_from_slice(&frame_plaintext_record(
                        ContentType::Handshake,
                        TLS_LEGACY_VERSION,
                        &sh_msg,
                    ));

                    let th = self.transcript.current_hash(alg);
                    let mut ks = KeySchedule::new(suite);
                    ks.advance_to_handshake(&shared).unwrap();
                    let (c_hs, s_hs) = ks.handshake_traffic_secrets(&th).unwrap();
                    let mut s_cipher = RecordCipher::from_traffic_secret(suite, s_hs).unwrap();
                    let c_cipher = RecordCipher::from_traffic_secret(suite, c_hs.clone()).unwrap();

                    // EncryptedExtensions
                    let ee_msg = wrap_handshake(HandshakeType::EncryptedExtensions, &[0, 0]);
                    self.transcript.update(&ee_msg);
                    out.extend_from_slice(
                        &s_cipher
                            .encrypt_record(ContentType::Handshake, &ee_msg, 0)
                            .unwrap(),
                    );

                    // Certificate list
                    let mut entries = Vec::new();
                    for cert_der in &self.cert_chain {
                        entries.push(((cert_der.len() >> 16) & 0xFF) as u8);
                        entries.push(((cert_der.len() >> 8) & 0xFF) as u8);
                        entries.push((cert_der.len() & 0xFF) as u8);
                        entries.extend_from_slice(cert_der);
                        write_u16(&mut entries, 0);
                    }
                    let mut cert_body = vec![0u8];
                    cert_body.push(((entries.len() >> 16) & 0xFF) as u8);
                    cert_body.push(((entries.len() >> 8) & 0xFF) as u8);
                    cert_body.push((entries.len() & 0xFF) as u8);
                    cert_body.extend_from_slice(&entries);
                    let cert_msg = wrap_handshake(HandshakeType::Certificate, &cert_body);
                    self.transcript.update(&cert_msg);
                    out.extend_from_slice(
                        &s_cipher
                            .encrypt_record(ContentType::Handshake, &cert_msg, 0)
                            .unwrap(),
                    );

                    // CertificateVerify
                    let th_cv = self.transcript.current_hash(alg);
                    let cv_digest =
                        HashAlg::Sha256.digest(&build_server_cert_verify_message(&th_cv));
                    let rs = ecdsa_p256_sign_hash(&self.leaf_priv, &cv_digest).unwrap();
                    let sig = encode_der_ecdsa_sig(&rs);
                    let mut cv_body = Vec::new();
                    write_u16(
                        &mut cv_body,
                        SignatureScheme::EcdsaSecp256r1Sha256.wire_id(),
                    );
                    write_vec_u16(&mut cv_body, &sig);
                    let cv_msg = wrap_handshake(HandshakeType::CertificateVerify, &cv_body);
                    self.transcript.update(&cv_msg);
                    out.extend_from_slice(
                        &s_cipher
                            .encrypt_record(ContentType::Handshake, &cv_msg, 0)
                            .unwrap(),
                    );

                    // Finished
                    let th_sf = self.transcript.current_hash(alg);
                    let s_fin_key = derive_finished_key(alg, &s_cipher.traffic_secret).unwrap();
                    let s_vd = compute_finished_verify_data(alg, &s_fin_key, &th_sf);
                    let sf_msg = wrap_handshake(HandshakeType::Finished, &s_vd);
                    self.transcript.update(&sf_msg);
                    out.extend_from_slice(
                        &s_cipher
                            .encrypt_record(ContentType::Handshake, &sf_msg, 0)
                            .unwrap(),
                    );

                    let th_after = self.transcript.current_hash(alg);
                    ks.advance_to_master().unwrap();
                    let (c_ap, s_ap) = ks.application_traffic_secrets(&th_after).unwrap();
                    self.server_hs_cipher = Some(s_cipher);
                    self.client_hs_cipher = Some(c_cipher);
                    self.server_app_cipher =
                        Some(RecordCipher::from_traffic_secret(suite, s_ap).unwrap());
                    self.client_app_cipher =
                        Some(RecordCipher::from_traffic_secret(suite, c_ap).unwrap());
                    self.client_hs_secret = c_hs;
                } else if !self.connected {
                    let c_hs = self.client_hs_cipher.as_mut().unwrap();
                    let (inner_ct, payload) = c_hs.decrypt_record(&raw).unwrap();
                    assert_eq!(inner_ct, ContentType::Handshake);
                    assert_eq!(payload[0], HandshakeType::Finished as u8);
                    let alg = CipherSuite::TlsAes128GcmSha256.hash_alg();
                    let c_fin_key = derive_finished_key(alg, &self.client_hs_secret).unwrap();
                    let th = self.transcript.current_hash(alg);
                    let expected = compute_finished_verify_data(alg, &c_fin_key, &th);
                    assert!(constant_time_eq(&payload[4..], &expected));
                    self.connected = true;
                } else {
                    let c_ap = self.client_app_cipher.as_mut().unwrap();
                    let (inner_ct, payload) = c_ap.decrypt_record(&raw).unwrap();
                    match inner_ct {
                        ContentType::ApplicationData => app.extend_from_slice(&payload),
                        ContentType::Alert => {
                            assert_eq!(
                                payload,
                                [
                                    AlertLevel::Warning as u8,
                                    AlertDescription::CloseNotify.to_u8()
                                ]
                            );
                            assert!(!self.close_notify_received, "duplicate client close_notify");
                            self.close_notify_received = true;
                        }
                        ContentType::Handshake if payload[0] == HandshakeType::KeyUpdate as u8 => {
                            if payload == [HandshakeType::KeyUpdate as u8, 0, 0, 1, 0] {
                                self.key_update_replies += 1;
                            }
                            c_ap.rekey().unwrap();
                        }
                        other => panic!("unexpected inner ct: {other:?}"),
                    }
                }
            }
            (out, app)
        }

        pub(crate) fn send_app_data(&mut self, data: &[u8]) -> Vec<u8> {
            let s_ap = self.server_app_cipher.as_mut().unwrap();
            let mut out = Vec::new();
            for chunk in data.chunks(MAX_RECORD_PLAINTEXT_LEN) {
                out.extend_from_slice(
                    &s_ap
                        .encrypt_record(ContentType::ApplicationData, chunk, 0)
                        .unwrap(),
                );
            }
            out
        }

        pub(crate) fn request_key_update(&mut self) -> Vec<u8> {
            let cipher = self.server_app_cipher.as_mut().unwrap();
            let message = wrap_handshake(HandshakeType::KeyUpdate, &[1]);
            let record = cipher
                .encrypt_record(ContentType::Handshake, &message, 0)
                .unwrap();
            cipher.rekey().unwrap();
            record
        }

        pub(crate) fn send_close_notify(&mut self) -> Vec<u8> {
            self.server_app_cipher
                .as_mut()
                .unwrap()
                .encrypt_record(
                    ContentType::Alert,
                    &[
                        AlertLevel::Warning as u8,
                        AlertDescription::CloseNotify.to_u8(),
                    ],
                    0,
                )
                .unwrap()
        }
    }
}
