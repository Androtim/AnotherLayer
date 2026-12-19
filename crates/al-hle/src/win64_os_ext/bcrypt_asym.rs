//! Pure-Rust, zero-unsafe, std-only asymmetric cryptography and KDF primitives for
//! Windows CNG (`bcrypt.dll`).
//!
//! Built strictly from public mathematical standards with zero external crates:
//! - FIPS 186-4 / SEC 2 (NIST P-256 elliptic curve, ECDSA)
//! - RFC 6979 (deterministic ECDSA nonce generation via HMAC-SHA256)
//! - NIST SP 800-56A / RFC 5903 (ECDH P-256 secret agreement)
//! - RFC 8017 (RSA PKCS#1 v1.5 and RSASSA-PSS with MGF1)
//! - RFC 5869 (HKDF extract-and-expand)
//! - NIST SP 800-108 (counter-mode HMAC KDF)
//! - RFC 5246 / RFC 4346 (TLS PRF)
//! - Microsoft Win32 CNG (`bcrypt.h`) public key blob ABI formats.

use super::bcrypt_crypto::{constant_time_eq, CryptoError, Hmac, Sha384, Sha512};
use super::{fill_os_csprng, Sha1, Sha256};
use crate::bcrypt_crypt32::Md5;

// ---- Public CNG Blob Magics ----

/// `BCRYPT_ECDSA_PUBLIC_P256_MAGIC` (`"ECS1"`).
pub const BCRYPT_ECDSA_PUBLIC_P256_MAGIC: u32 = 0x3153_4345;
/// `BCRYPT_ECDSA_PRIVATE_P256_MAGIC` (`"ECS2"`).
pub const BCRYPT_ECDSA_PRIVATE_P256_MAGIC: u32 = 0x3253_4345;
/// `BCRYPT_ECDH_PUBLIC_P256_MAGIC` (`"ECK1"`).
pub const BCRYPT_ECDH_PUBLIC_P256_MAGIC: u32 = 0x314B_4345;
/// `BCRYPT_ECDH_PRIVATE_P256_MAGIC` (`"ECK2"`).
pub const BCRYPT_ECDH_PRIVATE_P256_MAGIC: u32 = 0x324B_4345;

/// `BCRYPT_RSAPUBLIC_MAGIC` (`"RSA1"`).
pub const BCRYPT_RSAPUBLIC_MAGIC: u32 = 0x3141_5352;
/// `BCRYPT_RSAPRIVATE_MAGIC` (`"RSA2"`).
pub const BCRYPT_RSAPRIVATE_MAGIC: u32 = 0x3241_5352;
/// `BCRYPT_RSAFULLPRIVATE_MAGIC` (`"RSA3"`).
pub const BCRYPT_RSAFULLPRIVATE_MAGIC: u32 = 0x3341_5352;

/// Fixed byte length of `BCRYPT_ECCKEY_BLOB` header.
pub const ECC_BLOB_HEADER_LEN: usize = 8;
/// Fixed byte length of a NIST P-256 coordinate or scalar.
pub const P256_COORD_LEN: usize = 32;
/// Fixed byte length of `BCRYPT_RSAKEY_BLOB` header.
pub const RSA_BLOB_HEADER_LEN: usize = 24;

/// Maximum byte length allowed for MGF1 mask generation (anti-OOM cap).
pub const MAX_MGF1_LEN: usize = 64 * 1024;
/// Maximum byte length allowed for KDF output expansion (anti-OOM cap).
pub const MAX_KDF_OUT_LEN: usize = 1024 * 1024;

/// Errors specific to signature verification and asymmetric operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsymError {
    InvalidParameter,
    InvalidSignature,
    InvalidKey,
    BufferTooSmall,
    NotSupported,
    RngFailed,
}

/// Supported hash algorithms for RSA padding, HKDF, SP 800-108, and CNG KDFs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HashAlg {
    Md5,
    Sha1,
    Sha256,
    Sha384,
    Sha512,
}

impl HashAlg {
    /// Parses a CNG hash algorithm identifier (case-insensitive).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let trimmed = name.trim_end_matches('\0').trim();
        if trimmed.eq_ignore_ascii_case("MD5") {
            Some(Self::Md5)
        } else if trimmed.eq_ignore_ascii_case("SHA1") {
            Some(Self::Sha1)
        } else if trimmed.eq_ignore_ascii_case("SHA256") {
            Some(Self::Sha256)
        } else if trimmed.eq_ignore_ascii_case("SHA384") {
            Some(Self::Sha384)
        } else if trimmed.eq_ignore_ascii_case("SHA512") {
            Some(Self::Sha512)
        } else {
            None
        }
    }

    /// Returns the CNG algorithm string name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Md5 => "MD5",
            Self::Sha1 => "SHA1",
            Self::Sha256 => "SHA256",
            Self::Sha384 => "SHA384",
            Self::Sha512 => "SHA512",
        }
    }

    /// Returns the digest output size in bytes.
    #[must_use]
    pub const fn digest_len(self) -> usize {
        match self {
            Self::Md5 => 16,
            Self::Sha1 => 20,
            Self::Sha256 => 32,
            Self::Sha384 => 48,
            Self::Sha512 => 64,
        }
    }

    /// Computes a single-shot hash digest.
    #[must_use]
    pub fn digest(self, data: &[u8]) -> Vec<u8> {
        match self {
            Self::Md5 => {
                let mut h = Md5::new();
                h.update(data);
                h.finalize().to_vec()
            }
            Self::Sha1 => {
                let mut h = Sha1::new();
                h.update(data);
                h.finalize().to_vec()
            }
            Self::Sha256 => {
                let mut h = Sha256::new();
                h.update(data);
                h.finalize().to_vec()
            }
            Self::Sha384 => {
                let mut h = Sha384::new();
                h.update(data);
                h.finalize().to_vec()
            }
            Self::Sha512 => {
                let mut h = Sha512::new();
                h.update(data);
                h.finalize().to_vec()
            }
        }
    }

    /// Computes a single-shot RFC 2104 HMAC tag.
    #[must_use]
    pub fn hmac(self, key: &[u8], data: &[u8]) -> Vec<u8> {
        match self {
            Self::Md5 => {
                let mut m = Hmac::<Md5>::new(key);
                m.update(data);
                m.finalize_vec()
            }
            Self::Sha1 => {
                let mut m = Hmac::<Sha1>::new(key);
                m.update(data);
                m.finalize_vec()
            }
            Self::Sha256 => {
                let mut m = Hmac::<Sha256>::new(key);
                m.update(data);
                m.finalize_vec()
            }
            Self::Sha384 => {
                let mut m = Hmac::<Sha384>::new(key);
                m.update(data);
                m.finalize_vec()
            }
            Self::Sha512 => {
                let mut m = Hmac::<Sha512>::new(key);
                m.update(data);
                m.finalize_vec()
            }
        }
    }

    /// RFC 8017 Section 9.2 DER `DigestInfo` prefix (with explicit ASN.1 NULL parameter).
    #[must_use]
    pub const fn pkcs1_digest_info_prefix(self) -> &'static [u8] {
        match self {
            Self::Md5 => &[
                0x30, 0x20, 0x30, 0x0C, 0x06, 0x08, 0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x02, 0x05,
                0x05, 0x00, 0x04, 0x10,
            ],
            Self::Sha1 => &[
                0x30, 0x21, 0x30, 0x09, 0x06, 0x05, 0x2B, 0x0E, 0x03, 0x02, 0x1A, 0x05, 0x00, 0x04,
                0x14,
            ],
            Self::Sha256 => &[
                0x30, 0x31, 0x30, 0x0D, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02,
                0x01, 0x05, 0x00, 0x04, 0x20,
            ],
            Self::Sha384 => &[
                0x30, 0x41, 0x30, 0x0D, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02,
                0x02, 0x05, 0x00, 0x04, 0x30,
            ],
            Self::Sha512 => &[
                0x30, 0x51, 0x30, 0x0D, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02,
                0x03, 0x05, 0x00, 0x04, 0x40,
            ],
        }
    }
}

// ============================================================================
// Part 1: Fixed-Width 256-bit Constant-Time Arithmetic & NIST P-256 (secp256r1)
// ============================================================================

/// Little-endian 256-bit unsigned integer represented as four `u64` limbs.
type U256 = [u64; 4];

const U256_ZERO: U256 = [0, 0, 0, 0];
const U256_ONE: U256 = [1, 0, 0, 0];

/// P-256 field prime `p = 2^256 - 2^224 + 2^192 + 2^96 - 1`.
const P256_P: U256 = [
    0xFFFF_FFFF_FFFF_FFFF,
    0x0000_0000_FFFF_FFFF,
    0x0000_0000_0000_0000,
    0xFFFF_FFFF_0000_0001,
];

/// `-p^(-1) mod 2^64 = 1`.
const P256_P_M0INV: u64 = 1;

/// `R = 2^256 mod p`.
const P256_P_R: U256 = [
    0x0000_0000_0000_0001,
    0xFFFF_FFFF_0000_0000,
    0xFFFF_FFFF_FFFF_FFFF,
    0x0000_0000_FFFF_FFFE,
];

/// `R^2 mod p`.
const P256_P_R2: U256 = [
    0x0000_0000_0000_0003,
    0xFFFF_FFFB_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFE,
    0x0000_0004_FFFF_FFFD,
];

/// P-256 curve parameter `b` (standard affine form).
const P256_B: U256 = [
    0x3BCE_3C3E_27D2_604B,
    0x651D_06B0_CC53_B0F6,
    0xB3EB_BD55_7698_86BC,
    0x5AC6_35D8_AA3A_93E7,
];

/// P-256 group order `n`.
const P256_N: U256 = [
    0xF3B9_CAC2_FC63_2551,
    0xBCE6_FAAD_A717_9E84,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_0000_0000,
];

/// `-n^(-1) mod 2^64`.
const P256_N_M0INV: u64 = 0xCCD1_C8AA_EE00_BC4F;

/// `R^2 mod n`.
const P256_N_R2: U256 = [
    0x8324_4C95_BE79_EEA2,
    0x4699_799C_49BD_6FA6,
    0x2845_B239_2B6B_EC59,
    0x66E1_2D94_F3D9_5620,
];

/// P-256 base point `G.x`.
const P256_GX: U256 = [
    0xF4A1_3945_D898_C296,
    0x7703_7D81_2DEB_33A0,
    0xF8BC_E6E5_63A4_40F2,
    0x6B17_D1F2_E12C_4247,
];

/// P-256 base point `G.y`.
const P256_GY: U256 = [
    0xCBB6_4068_37BF_51F5,
    0x2BCE_3357_6B31_5ECE,
    0x8EE7_EB4A_7C0F_9E16,
    0x4FE3_42E2_FE1A_7F9B,
];

/// `p - 2` for Fermat inversion in `F_p`.
const P256_P_MINUS_2: U256 = [
    0xFFFF_FFFF_FFFF_FFFD,
    0x0000_0000_FFFF_FFFF,
    0x0000_0000_0000_0000,
    0xFFFF_FFFF_0000_0001,
];

/// `n - 2` for Fermat inversion in `F_n`.
const P256_N_MINUS_2: U256 = [
    0xF3B9_CAC2_FC63_254F,
    0xBCE6_FAAD_A717_9E84,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_0000_0000,
];

#[inline]
fn u256_from_be(bytes: &[u8; 32]) -> U256 {
    [
        u64::from_be_bytes(bytes[24..32].try_into().unwrap()),
        u64::from_be_bytes(bytes[16..24].try_into().unwrap()),
        u64::from_be_bytes(bytes[8..16].try_into().unwrap()),
        u64::from_be_bytes(bytes[0..8].try_into().unwrap()),
    ]
}

#[inline]
fn u256_to_be(v: &U256) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&v[3].to_be_bytes());
    out[8..16].copy_from_slice(&v[2].to_be_bytes());
    out[16..24].copy_from_slice(&v[1].to_be_bytes());
    out[24..32].copy_from_slice(&v[0].to_be_bytes());
    out
}

#[inline]
fn u256_is_zero(a: &U256) -> u64 {
    let x = a[0] | a[1] | a[2] | a[3];
    let z = x | x.wrapping_neg();
    ((z >> 63) ^ 1) & 1
}

#[inline]
fn u256_eq(a: &U256, b: &U256) -> u64 {
    let d = (a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2]) | (a[3] ^ b[3]);
    let z = d | d.wrapping_neg();
    ((z >> 63) ^ 1) & 1
}

#[inline]
fn u256_select(a: &U256, b: &U256, choose_b: u64) -> U256 {
    let mask = 0u64.wrapping_sub(choose_b & 1);
    [
        a[0] ^ ((a[0] ^ b[0]) & mask),
        a[1] ^ ((a[1] ^ b[1]) & mask),
        a[2] ^ ((a[2] ^ b[2]) & mask),
        a[3] ^ ((a[3] ^ b[3]) & mask),
    ]
}

#[inline]
fn u256_add_raw(a: &U256, b: &U256) -> (U256, u64) {
    let mut out = [0u64; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let sum = u128::from(a[i]) + u128::from(b[i]) + carry;
        out[i] = sum as u64;
        carry = sum >> 64;
    }
    (out, carry as u64)
}

#[inline]
fn u256_sub_raw(a: &U256, b: &U256) -> (U256, u64) {
    let mut out = [0u64; 4];
    let mut borrow = 0u128;
    for i in 0..4 {
        let diff = u128::from(a[i])
            .wrapping_sub(u128::from(b[i]))
            .wrapping_sub(borrow);
        out[i] = diff as u64;
        borrow = (diff >> 127) & 1;
    }
    (out, borrow as u64)
}

#[inline]
fn u256_gte(a: &U256, b: &U256) -> u64 {
    let (_, borrow) = u256_sub_raw(a, b);
    borrow ^ 1
}

#[inline]
fn u256_add_mod(a: &U256, b: &U256, m: &U256) -> U256 {
    let (sum, carry) = u256_add_raw(a, b);
    let (sub, borrow) = u256_sub_raw(&sum, m);
    let use_sub = carry | (borrow ^ 1);
    u256_select(&sum, &sub, use_sub)
}

#[inline]
fn u256_sub_mod(a: &U256, b: &U256, m: &U256) -> U256 {
    let (diff, borrow) = u256_sub_raw(a, b);
    let (fixed, _) = u256_add_raw(&diff, m);
    u256_select(&diff, &fixed, borrow)
}

#[inline]
fn u256_reduce_once(a: &U256, m: &U256) -> U256 {
    let (sub, borrow) = u256_sub_raw(a, m);
    u256_select(a, &sub, borrow ^ 1)
}

/// Constant-time 4-limb CIOS Montgomery multiplication: returns `a * b * R^(-1) mod m`.
fn u256_mont_mul(a: &U256, b: &U256, m: &U256, m0_inv: u64) -> U256 {
    let mut t = [0u64; 6];
    for &ai in a {
        let mut carry = 0u128;
        for j in 0..4 {
            let prod = u128::from(t[j]) + u128::from(ai) * u128::from(b[j]) + carry;
            t[j] = prod as u64;
            carry = prod >> 64;
        }
        let top = u128::from(t[4]) + carry;
        t[4] = top as u64;
        t[5] = t[5].wrapping_add((top >> 64) as u64);

        let k = t[0].wrapping_mul(m0_inv);
        let prod0 = u128::from(t[0]) + u128::from(k) * u128::from(m[0]);
        let mut rcarry = prod0 >> 64;
        for j in 1..4 {
            let prod = u128::from(t[j]) + u128::from(k) * u128::from(m[j]) + rcarry;
            t[j - 1] = prod as u64;
            rcarry = prod >> 64;
        }
        let top2 = u128::from(t[4]) + rcarry;
        t[3] = top2 as u64;
        t[4] = t[5].wrapping_add((top2 >> 64) as u64);
        t[5] = 0;
    }
    let res = [t[0], t[1], t[2], t[3]];
    let (sub, borrow) = u256_sub_raw(&res, m);
    let use_sub = t[4] | (borrow ^ 1);
    u256_select(&res, &sub, use_sub)
}

#[inline]
fn fp_to_mont(a: &U256) -> U256 {
    u256_mont_mul(a, &P256_P_R2, &P256_P, P256_P_M0INV)
}

#[inline]
fn fp_from_mont(a: &U256) -> U256 {
    u256_mont_mul(a, &U256_ONE, &P256_P, P256_P_M0INV)
}

#[inline]
fn fp_add(a: &U256, b: &U256) -> U256 {
    u256_add_mod(a, b, &P256_P)
}

#[inline]
fn fp_sub(a: &U256, b: &U256) -> U256 {
    u256_sub_mod(a, b, &P256_P)
}

#[inline]
fn fp_mul(a: &U256, b: &U256) -> U256 {
    u256_mont_mul(a, b, &P256_P, P256_P_M0INV)
}

#[inline]
fn fp_sqr(a: &U256) -> U256 {
    u256_mont_mul(a, a, &P256_P, P256_P_M0INV)
}

fn fp_inv(a: &U256) -> U256 {
    u256_mont_pow(a, &P256_P_MINUS_2, &P256_P, P256_P_M0INV, &P256_P_R)
}

#[inline]
fn fn_to_mont(a: &U256) -> U256 {
    u256_mont_mul(a, &P256_N_R2, &P256_N, P256_N_M0INV)
}

#[inline]
fn fn_from_mont(a: &U256) -> U256 {
    u256_mont_mul(a, &U256_ONE, &P256_N, P256_N_M0INV)
}

#[inline]
fn fn_mul(a: &U256, b: &U256) -> U256 {
    fn_from_mont(&u256_mont_mul(
        &fn_to_mont(a),
        &fn_to_mont(b),
        &P256_N,
        P256_N_M0INV,
    ))
}

#[inline]
fn fn_add(a: &U256, b: &U256) -> U256 {
    u256_add_mod(a, b, &P256_N)
}

fn fn_inv(a: &U256) -> U256 {
    let r = u256_mont_mul(&U256_ONE, &P256_N_R2, &P256_N, P256_N_M0INV);
    let a_m = fn_to_mont(a);
    let inv_m = u256_mont_pow(&a_m, &P256_N_MINUS_2, &P256_N, P256_N_M0INV, &r);
    fn_from_mont(&inv_m)
}

/// Constant-time Montgomery modular exponentiation (inputs and outputs in Montgomery form).
fn u256_mont_pow(base: &U256, exp: &U256, m: &U256, m0_inv: u64, one_mont: &U256) -> U256 {
    let mut acc = *one_mont;
    for limb_idx in (0..4).rev() {
        let limb = exp[limb_idx];
        for bit in (0..64).rev() {
            acc = u256_mont_mul(&acc, &acc, m, m0_inv);
            let prod = u256_mont_mul(&acc, base, m, m0_inv);
            let take = (limb >> bit) & 1;
            acc = u256_select(&acc, &prod, take);
        }
    }
    acc
}

/// Jacobian projective point on NIST P-256 with coordinates in Montgomery form mod `p`.
#[derive(Debug, Clone, Copy)]
struct JacobianPoint {
    x: U256,
    y: U256,
    z: U256,
}

impl JacobianPoint {
    const INFINITY: Self = Self {
        x: U256_ZERO,
        y: P256_P_R,
        z: U256_ZERO,
    };

    fn from_affine_mont(x: U256, y: U256) -> Self {
        Self { x, y, z: P256_P_R }
    }

    fn generator() -> Self {
        Self::from_affine_mont(fp_to_mont(&P256_GX), fp_to_mont(&P256_GY))
    }

    fn is_infinity(&self) -> u64 {
        u256_is_zero(&self.z)
    }

    fn select(a: &Self, b: &Self, choose_b: u64) -> Self {
        Self {
            x: u256_select(&a.x, &b.x, choose_b),
            y: u256_select(&a.y, &b.y, choose_b),
            z: u256_select(&a.z, &b.z, choose_b),
        }
    }

    fn to_affine(self) -> Option<(U256, U256)> {
        if self.is_infinity() == 1 {
            return None;
        }
        let z_inv = fp_inv(&self.z);
        let z_inv2 = fp_sqr(&z_inv);
        let z_inv3 = fp_mul(&z_inv2, &z_inv);
        let x = fp_from_mont(&fp_mul(&self.x, &z_inv2));
        let y = fp_from_mont(&fp_mul(&self.y, &z_inv3));
        Some((x, y))
    }

    /// Jacobian point doubling using `a = -3`.
    fn double(&self) -> Self {
        let is_inf = self.is_infinity() | u256_is_zero(&self.y);
        let zz = fp_sqr(&self.z);
        let gamma = fp_sqr(&self.y);
        let x_plus = fp_add(&self.x, &zz);
        let x_minus = fp_sub(&self.x, &zz);
        let mut m = fp_mul(&x_plus, &x_minus);
        let m2 = fp_add(&m, &m);
        m = fp_add(&m2, &m); // 3 * (X - Z^2) * (X + Z^2)

        let xg = fp_mul(&self.x, &gamma);
        let xg2 = fp_add(&xg, &xg);
        let s = fp_add(&xg2, &xg2); // 4 * X * Y^2

        let s2 = fp_add(&s, &s);
        let x3 = fp_sub(&fp_sqr(&m), &s2);

        let g2 = fp_sqr(&gamma);
        let g4 = fp_add(&g2, &g2);
        let g8 = fp_add(&g4, &g4);
        let g8 = fp_add(&g8, &g8);
        let y3 = fp_sub(&fp_mul(&m, &fp_sub(&s, &x3)), &g8);

        let yz = fp_mul(&self.y, &self.z);
        let z3 = fp_add(&yz, &yz);

        let doubled = Self {
            x: x3,
            y: y3,
            z: z3,
        };
        Self::select(&doubled, &Self::INFINITY, is_inf)
    }

    /// Jacobian point addition handling infinity, doubling, and inverse points cleanly.
    fn add(&self, other: &Self) -> Self {
        let inf1 = self.is_infinity();
        let inf2 = other.is_infinity();

        let z1z1 = fp_sqr(&self.z);
        let z2z2 = fp_sqr(&other.z);
        let u1 = fp_mul(&self.x, &z2z2);
        let u2 = fp_mul(&other.x, &z1z1);
        let s1 = fp_mul(&self.y, &fp_mul(&other.z, &z2z2));
        let s2 = fp_mul(&other.y, &fp_mul(&self.z, &z1z1));

        let h = fp_sub(&u2, &u1);
        let r = fp_sub(&s2, &s1);
        let h_zero = u256_is_zero(&h);
        let r_zero = u256_is_zero(&r);

        let hh = fp_sqr(&h);
        let hhh = fp_mul(&h, &hh);
        let v = fp_mul(&u1, &hh);
        let v2 = fp_add(&v, &v);
        let x3 = fp_sub(&fp_sub(&fp_sqr(&r), &hhh), &v2);
        let y3 = fp_sub(&fp_mul(&r, &fp_sub(&v, &x3)), &fp_mul(&s1, &hhh));
        let z3 = fp_mul(&fp_mul(&self.z, &other.z), &h);
        let sum = Self {
            x: x3,
            y: y3,
            z: z3,
        };

        let same_point = h_zero & r_zero & (inf1 ^ 1) & (inf2 ^ 1);
        let opp_point = h_zero & (r_zero ^ 1) & (inf1 ^ 1) & (inf2 ^ 1);

        let doubled = self.double();
        let mut res = Self::select(&sum, &Self::INFINITY, opp_point);
        res = Self::select(&res, &doubled, same_point);
        res = Self::select(&res, other, inf1);
        res = Self::select(&res, self, inf2);
        res
    }

    /// Constant-time scalar multiplication (`scalar * point`) via double-and-add-always.
    fn scalar_mul_ct(&self, scalar: &U256) -> Self {
        let mut r0 = Self::INFINITY;
        let mut r1 = *self;
        for limb_idx in (0..4).rev() {
            let limb = scalar[limb_idx];
            for bit in (0..64).rev() {
                let b = (limb >> bit) & 1;
                let sum = r0.add(&r1);
                let d0 = r0.double();
                let d1 = r1.double();
                r0 = Self::select(&d0, &sum, b);
                r1 = Self::select(&sum, &d1, b);
            }
        }
        r0
    }
}

/// Validates that `(x, y)` is an affine point on NIST P-256 and not the point at infinity.
#[must_use]
pub fn validate_p256_point(x_be: &[u8; 32], y_be: &[u8; 32]) -> bool {
    let x = u256_from_be(x_be);
    let y = u256_from_be(y_be);
    if u256_gte(&x, &P256_P) == 1 || u256_gte(&y, &P256_P) == 1 {
        return false;
    }
    let xm = fp_to_mont(&x);
    let ym = fp_to_mont(&y);
    let bm = fp_to_mont(&P256_B);

    let lhs = fp_sqr(&ym);
    let x2 = fp_sqr(&xm);
    let x3 = fp_mul(&x2, &xm);
    let three_x = fp_add(&fp_add(&xm, &xm), &xm);
    let rhs = fp_add(&fp_sub(&x3, &three_x), &bm);
    u256_eq(&lhs, &rhs) == 1
}

/// Computes the P-256 public key `(x, y) = d * G` for a valid private scalar `1 <= d < n`.
pub fn p256_public_from_private(d_be: &[u8; 32]) -> Result<([u8; 32], [u8; 32]), AsymError> {
    let d = u256_from_be(d_be);
    if u256_is_zero(&d) == 1 || u256_gte(&d, &P256_N) == 1 {
        return Err(AsymError::InvalidKey);
    }
    let pt = JacobianPoint::generator().scalar_mul_ct(&d);
    let (qx, qy) = pt.to_affine().ok_or(AsymError::InvalidKey)?;
    Ok((u256_to_be(&qx), u256_to_be(&qy)))
}

/// Generated NIST P-256 key pair coordinates `(pub_x, pub_y, priv_d)` in big-endian form.
pub type P256KeypairBytes = ([u8; 32], [u8; 32], [u8; 32]);

/// Generates a fresh NIST P-256 key pair `(pub_x, pub_y, priv_d)` using the host OS CSPRNG.
pub fn p256_generate_keypair() -> Result<P256KeypairBytes, AsymError> {
    let mut d_be = [0u8; 32];
    for _ in 0..64 {
        fill_os_csprng(&mut d_be).map_err(|_| AsymError::RngFailed)?;
        let d = u256_from_be(&d_be);
        if u256_is_zero(&d) == 0 && u256_gte(&d, &P256_N) == 0 {
            let (qx, qy) = p256_public_from_private(&d_be)?;
            return Ok((qx, qy, d_be));
        }
    }
    d_be.fill(0);
    Err(AsymError::RngFailed)
}

/// Converts an arbitrary-length digest into a P-256 scalar per FIPS 186-4 Section 6.4.1.
fn bits2int_p256(hash: &[u8]) -> [u8; 32] {
    let mut buf = [0u8; 32];
    if hash.len() >= 32 {
        buf.copy_from_slice(&hash[..32]);
    } else {
        buf[32 - hash.len()..].copy_from_slice(hash);
    }
    buf
}

fn bits2octets_p256(hash: &[u8]) -> [u8; 32] {
    let z = u256_from_be(&bits2int_p256(hash));
    u256_to_be(&u256_reduce_once(&z, &P256_N))
}

/// Deterministic ECDSA P-256 signing using RFC 6979 HMAC-SHA256 nonce generation.
///
/// Returns the 64-byte big-endian `r || s` signature format used by Windows CNG.
pub fn ecdsa_p256_sign_hash(priv_d_be: &[u8; 32], hash: &[u8]) -> Result<[u8; 64], AsymError> {
    let d = u256_from_be(priv_d_be);
    if u256_is_zero(&d) == 1 || u256_gte(&d, &P256_N) == 1 {
        return Err(AsymError::InvalidKey);
    }
    if hash.is_empty() {
        return Err(AsymError::InvalidParameter);
    }
    let z_be = bits2octets_p256(hash);
    let z = u256_from_be(&z_be);

    // RFC 6979 Section 3.2 (qlen = 256, hlen = 256, HMAC-SHA256)
    let mut v = [0x01u8; 32];
    let mut k_hmac = [0x00u8; 32];

    let mut msg = Vec::with_capacity(32 + 1 + 32 + 32);
    msg.extend_from_slice(&v);
    msg.push(0x00);
    msg.extend_from_slice(priv_d_be);
    msg.extend_from_slice(&z_be);
    let next_k = HashAlg::Sha256.hmac(&k_hmac, &msg);
    k_hmac.copy_from_slice(&next_k);
    let next_v = HashAlg::Sha256.hmac(&k_hmac, &v);
    v.copy_from_slice(&next_v);

    msg[..32].copy_from_slice(&v);
    msg[32] = 0x01;
    let next_k = HashAlg::Sha256.hmac(&k_hmac, &msg);
    k_hmac.copy_from_slice(&next_k);
    let next_v = HashAlg::Sha256.hmac(&k_hmac, &v);
    v.copy_from_slice(&next_v);

    let g = JacobianPoint::generator();
    for _ in 0..128 {
        let next_v = HashAlg::Sha256.hmac(&k_hmac, &v);
        v.copy_from_slice(&next_v);
        let k = u256_from_be(&v);
        if u256_is_zero(&k) == 0 && u256_gte(&k, &P256_N) == 0 {
            let pt = g.scalar_mul_ct(&k);
            if let Some((rx, _)) = pt.to_affine() {
                let r = u256_reduce_once(&rx, &P256_N);
                if u256_is_zero(&r) == 0 {
                    let k_inv = fn_inv(&k);
                    let s = fn_mul(&k_inv, &fn_add(&z, &fn_mul(&r, &d)));
                    if u256_is_zero(&s) == 0 {
                        let mut sig = [0u8; 64];
                        sig[..32].copy_from_slice(&u256_to_be(&r));
                        sig[32..].copy_from_slice(&u256_to_be(&s));
                        k_hmac.fill(0);
                        v.fill(0);
                        msg.fill(0);
                        return Ok(sig);
                    }
                }
            }
        }
        let mut retry = [0u8; 33];
        retry[..32].copy_from_slice(&v);
        retry[32] = 0x00;
        let next_k = HashAlg::Sha256.hmac(&k_hmac, &retry);
        k_hmac.copy_from_slice(&next_k);
        let next_v = HashAlg::Sha256.hmac(&k_hmac, &v);
        v.copy_from_slice(&next_v);
    }
    k_hmac.fill(0);
    v.fill(0);
    msg.fill(0);
    Err(AsymError::RngFailed)
}

/// Verifies a 64-byte big-endian `r || s` ECDSA P-256 signature against `(pub_x, pub_y)` and `hash`.
#[must_use]
pub fn ecdsa_p256_verify_hash(
    pub_x_be: &[u8; 32],
    pub_y_be: &[u8; 32],
    hash: &[u8],
    sig: &[u8],
) -> bool {
    if sig.len() != 64 || hash.is_empty() {
        return false;
    }
    if !validate_p256_point(pub_x_be, pub_y_be) {
        return false;
    }
    let r_bytes: [u8; 32] = sig[..32].try_into().unwrap();
    let s_bytes: [u8; 32] = sig[32..64].try_into().unwrap();
    let r = u256_from_be(&r_bytes);
    let s = u256_from_be(&s_bytes);
    if u256_is_zero(&r) == 1 || u256_gte(&r, &P256_N) == 1 {
        return false;
    }
    if u256_is_zero(&s) == 1 || u256_gte(&s, &P256_N) == 1 {
        return false;
    }

    let z = u256_reduce_once(&u256_from_be(&bits2int_p256(hash)), &P256_N);
    let w = fn_inv(&s);
    let u1 = fn_mul(&z, &w);
    let u2 = fn_mul(&r, &w);

    let g = JacobianPoint::generator();
    let q = JacobianPoint::from_affine_mont(
        fp_to_mont(&u256_from_be(pub_x_be)),
        fp_to_mont(&u256_from_be(pub_y_be)),
    );
    let pt = g.scalar_mul_ct(&u1).add(&q.scalar_mul_ct(&u2));
    let Some((rx, _)) = pt.to_affine() else {
        return false;
    };
    let v = u256_reduce_once(&rx, &P256_N);
    u256_eq(&v, &r) == 1
}

/// Computes the NIST SP 800-56A ECDH P-256 shared secret (big-endian 32-byte x-coordinate).
pub fn ecdh_p256_shared_secret(
    priv_d_be: &[u8; 32],
    peer_x_be: &[u8; 32],
    peer_y_be: &[u8; 32],
) -> Result<[u8; 32], AsymError> {
    let d = u256_from_be(priv_d_be);
    if u256_is_zero(&d) == 1 || u256_gte(&d, &P256_N) == 1 {
        return Err(AsymError::InvalidKey);
    }
    if !validate_p256_point(peer_x_be, peer_y_be) {
        return Err(AsymError::InvalidKey);
    }
    let q = JacobianPoint::from_affine_mont(
        fp_to_mont(&u256_from_be(peer_x_be)),
        fp_to_mont(&u256_from_be(peer_y_be)),
    );
    let shared = q.scalar_mul_ct(&d);
    let (sx, _) = shared.to_affine().ok_or(AsymError::InvalidKey)?;
    Ok(u256_to_be(&sx))
}

/// Encodes a P-256 public key into a `BCRYPT_ECCKEY_BLOB` (`ECS1` or `ECK1`).
#[must_use]
pub fn encode_ecc_public_blob(magic: u32, x: &[u8; 32], y: &[u8; 32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ECC_BLOB_HEADER_LEN + 64);
    out.extend_from_slice(&magic.to_le_bytes());
    out.extend_from_slice(&(P256_COORD_LEN as u32).to_le_bytes());
    out.extend_from_slice(x);
    out.extend_from_slice(y);
    out
}

/// Encodes a P-256 private key into a `BCRYPT_ECCKEY_BLOB` (`ECS2` or `ECK2`).
#[must_use]
pub fn encode_ecc_private_blob(magic: u32, x: &[u8; 32], y: &[u8; 32], d: &[u8; 32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ECC_BLOB_HEADER_LEN + 96);
    out.extend_from_slice(&magic.to_le_bytes());
    out.extend_from_slice(&(P256_COORD_LEN as u32).to_le_bytes());
    out.extend_from_slice(x);
    out.extend_from_slice(y);
    out.extend_from_slice(d);
    out
}

/// Decoded NIST P-256 key blob.
#[derive(Debug, Clone)]
pub struct DecodedEccBlob {
    pub magic: u32,
    pub x: [u8; 32],
    pub y: [u8; 32],
    pub d: Option<[u8; 32]>,
}

impl Drop for DecodedEccBlob {
    fn drop(&mut self) {
        if let Some(ref mut d) = self.d {
            d.fill(0);
            std::hint::black_box(d);
        }
    }
}

/// Decodes and validates a P-256 `ECCPUBLICBLOB` or `ECCPRIVATEBLOB`.
pub fn decode_ecc_blob(blob: &[u8], expect_private: bool) -> Result<DecodedEccBlob, AsymError> {
    if blob.len() < ECC_BLOB_HEADER_LEN {
        return Err(AsymError::InvalidParameter);
    }
    let magic = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]);
    let cb_key = u32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]) as usize;
    if cb_key != P256_COORD_LEN {
        return Err(AsymError::NotSupported);
    }
    if expect_private {
        if magic != BCRYPT_ECDSA_PRIVATE_P256_MAGIC && magic != BCRYPT_ECDH_PRIVATE_P256_MAGIC {
            return Err(AsymError::InvalidParameter);
        }
        if blob.len() < ECC_BLOB_HEADER_LEN + 96 {
            return Err(AsymError::InvalidParameter);
        }
        let mut x: [u8; 32] = blob[8..40].try_into().unwrap();
        let mut y: [u8; 32] = blob[40..72].try_into().unwrap();
        let d: [u8; 32] = blob[72..104].try_into().unwrap();
        let d_scalar = u256_from_be(&d);
        if u256_is_zero(&d_scalar) == 1 || u256_gte(&d_scalar, &P256_N) == 1 {
            return Err(AsymError::InvalidKey);
        }
        if x.iter().all(|&b| b == 0) && y.iter().all(|&b| b == 0) {
            let (cx, cy) = p256_public_from_private(&d)?;
            x = cx;
            y = cy;
        } else if !validate_p256_point(&x, &y) {
            return Err(AsymError::InvalidKey);
        } else {
            let (cx, cy) = p256_public_from_private(&d)?;
            if !constant_time_eq(&x, &cx) || !constant_time_eq(&y, &cy) {
                return Err(AsymError::InvalidKey);
            }
        }
        Ok(DecodedEccBlob {
            magic,
            x,
            y,
            d: Some(d),
        })
    } else {
        if magic != BCRYPT_ECDSA_PUBLIC_P256_MAGIC && magic != BCRYPT_ECDH_PUBLIC_P256_MAGIC {
            return Err(AsymError::InvalidParameter);
        }
        if blob.len() < ECC_BLOB_HEADER_LEN + 64 {
            return Err(AsymError::InvalidParameter);
        }
        let x: [u8; 32] = blob[8..40].try_into().unwrap();
        let y: [u8; 32] = blob[40..72].try_into().unwrap();
        if !validate_p256_point(&x, &y) {
            return Err(AsymError::InvalidKey);
        }
        Ok(DecodedEccBlob {
            magic,
            x,
            y,
            d: None,
        })
    }
}

// ============================================================================
// Part 2: Pure-Rust Arbitrary-Precision BigUint & RSA (1024/2048/3072/4096)
// ============================================================================

/// Little-endian arbitrary-precision unsigned integer with no trailing zero limbs.
#[derive(Clone, PartialEq, Eq)]
pub struct BigUint {
    limbs: Vec<u64>,
}

impl std::fmt::Debug for BigUint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BigUint({} bits)", self.bit_len())
    }
}

impl BigUint {
    fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    fn one() -> Self {
        Self { limbs: vec![1] }
    }

    fn from_u64(v: u64) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            Self { limbs: vec![v] }
        }
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn is_one(&self) -> bool {
        self.limbs.len() == 1 && self.limbs[0] == 1
    }

    fn is_even(&self) -> bool {
        self.limbs.first().map_or(true, |&w| (w & 1) == 0)
    }

    fn bit_len(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 64 + (64 - top.leading_zeros() as usize),
        }
    }

    fn byte_len(&self) -> usize {
        self.bit_len().div_ceil(8)
    }

    fn get_bit(&self, idx: usize) -> bool {
        let word = idx / 64;
        let bit = idx % 64;
        self.limbs.get(word).is_some_and(|&w| ((w >> bit) & 1) != 0)
    }

    fn set_bit(&mut self, idx: usize) {
        let word = idx / 64;
        let bit = idx % 64;
        if word >= self.limbs.len() {
            self.limbs.resize(word + 1, 0);
        }
        self.limbs[word] |= 1u64 << bit;
    }

    pub fn from_be_bytes(bytes: &[u8]) -> Self {
        let first_nz = bytes.iter().position(|&b| b != 0);
        let Some(start) = first_nz else {
            return Self::zero();
        };
        let slice = &bytes[start..];
        let mut limbs = Vec::with_capacity(slice.len().div_ceil(8));
        let mut idx = slice.len();
        while idx > 0 {
            let take = idx.min(8);
            let mut buf = [0u8; 8];
            buf[8 - take..].copy_from_slice(&slice[idx - take..idx]);
            limbs.push(u64::from_be_bytes(buf));
            idx -= take;
        }
        let mut out = Self { limbs };
        out.trim();
        out
    }

    pub fn to_be_bytes_padded(&self, len: usize) -> Result<Vec<u8>, AsymError> {
        let needed = self.byte_len();
        if needed > len {
            return Err(AsymError::InvalidParameter);
        }
        let mut out = vec![0u8; len];
        let mut pos = len;
        for &limb in &self.limbs {
            let be = limb.to_be_bytes();
            for &b in be.iter().rev() {
                if pos == 0 {
                    break;
                }
                pos -= 1;
                out[pos] = b;
            }
        }
        Ok(out)
    }

    fn zeroize(&mut self) {
        self.limbs.fill(0);
        std::hint::black_box(&self.limbs);
    }

    fn cmp_mag(&self, other: &Self) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        match self.limbs.len().cmp(&other.limbs.len()) {
            Ordering::Equal => {
                for (&a, &b) in self.limbs.iter().rev().zip(other.limbs.iter().rev()) {
                    let ord = a.cmp(&b);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                Ordering::Equal
            }
            ord => ord,
        }
    }

    fn add(&self, other: &Self) -> Self {
        let n = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u128;
        for i in 0..n {
            let a = self.limbs.get(i).copied().unwrap_or(0);
            let b = other.limbs.get(i).copied().unwrap_or(0);
            let sum = u128::from(a) + u128::from(b) + carry;
            out.push(sum as u64);
            carry = sum >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    /// Computes `self - other`, returning `None` if `self < other`.
    fn sub(&self, other: &Self) -> Option<Self> {
        if self.cmp_mag(other) == std::cmp::Ordering::Less {
            return None;
        }
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0u128;
        for (i, &a) in self.limbs.iter().enumerate() {
            let b = other.limbs.get(i).copied().unwrap_or(0);
            let diff = u128::from(a)
                .wrapping_sub(u128::from(b))
                .wrapping_sub(borrow);
            out.push(diff as u64);
            borrow = (diff >> 127) & 1;
        }
        let mut res = Self { limbs: out };
        res.trim();
        Some(res)
    }

    fn sub_unchecked(&self, other: &Self) -> Self {
        self.sub(other).unwrap_or_else(Self::zero)
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u64; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &b) in other.limbs.iter().enumerate() {
                let prod = u128::from(out[i + j]) + u128::from(a) * u128::from(b) + carry;
                out[i + j] = prod as u64;
                carry = prod >> 64;
            }
            let mut k = i + other.limbs.len();
            while carry != 0 {
                let sum = u128::from(out[k]) + carry;
                out[k] = sum as u64;
                carry = sum >> 64;
                k += 1;
            }
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn trailing_zeros(&self) -> usize {
        for (i, &w) in self.limbs.iter().enumerate() {
            if w != 0 {
                return i * 64 + w.trailing_zeros() as usize;
            }
        }
        0
    }

    fn shr_bits(&self, bits: usize) -> Self {
        if bits == 0 || self.is_zero() {
            return self.clone();
        }
        let word_shift = bits / 64;
        let bit_shift = bits % 64;
        if word_shift >= self.limbs.len() {
            return Self::zero();
        }
        let mut out = vec![0u64; self.limbs.len() - word_shift];
        if bit_shift == 0 {
            out.copy_from_slice(&self.limbs[word_shift..]);
        } else {
            let rev = 64 - bit_shift;
            for (i, dst) in out.iter_mut().enumerate() {
                let lo = self.limbs[i + word_shift] >> bit_shift;
                let hi = self.limbs.get(i + word_shift + 1).map_or(0, |&w| w << rev);
                *dst = lo | hi;
            }
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn shl_bits(&self, bits: usize) -> Self {
        if bits == 0 || self.is_zero() {
            return self.clone();
        }
        let word_shift = bits / 64;
        let bit_shift = bits % 64;
        let mut out = vec![0u64; self.limbs.len() + word_shift + usize::from(bit_shift != 0)];
        if bit_shift == 0 {
            out[word_shift..word_shift + self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let rev = 64 - bit_shift;
            let mut carry = 0u64;
            for (i, &w) in self.limbs.iter().enumerate() {
                out[i + word_shift] = (w << bit_shift) | carry;
                carry = w >> rev;
            }
            if carry != 0 {
                out[word_shift + self.limbs.len()] = carry;
            }
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    /// Computes `self % d` for a small `u64` divisor.
    fn rem_u64(&self, d: u64) -> u64 {
        let mut rem = 0u128;
        let dm = u128::from(d);
        for &w in self.limbs.iter().rev() {
            rem = ((rem << 64) | u128::from(w)) % dm;
        }
        rem as u64
    }

    /// Euclidean division `(quotient, remainder)` using normalized shift-and-subtract.
    ///
    /// For multi-limb divisors uses Knuth Algorithm D-style word-level estimation;
    /// fast and exact for arbitrary RSA sizes.
    fn div_rem(&self, divisor: &Self) -> Option<(Self, Self)> {
        use std::cmp::Ordering;
        if divisor.is_zero() {
            return None;
        }
        match self.cmp_mag(divisor) {
            Ordering::Less => return Some((Self::zero(), self.clone())),
            Ordering::Equal => return Some((Self::one(), Self::zero())),
            Ordering::Greater => {}
        }
        if divisor.limbs.len() == 1 {
            let d = u128::from(divisor.limbs[0]);
            let mut q = vec![0u64; self.limbs.len()];
            let mut rem = 0u128;
            for i in (0..self.limbs.len()).rev() {
                let cur = (rem << 64) | u128::from(self.limbs[i]);
                q[i] = (cur / d) as u64;
                rem = cur % d;
            }
            let mut q = Self { limbs: q };
            q.trim();
            return Some((q, Self::from_u64(rem as u64)));
        }

        // Knuth Algorithm D (base B = 2^64).
        let n = divisor.limbs.len();
        let shift = divisor.limbs[n - 1].leading_zeros() as usize;
        let d_norm = divisor.shl_bits(shift);
        let mut u = self.shl_bits(shift).limbs;
        u.push(0); // extra top word
        let m = u.len() - n - 1;
        let mut q = vec![0u64; m + 1];

        let dn1 = u128::from(d_norm.limbs[n - 1]);
        let dn2 = u128::from(d_norm.limbs[n - 2]);
        let base = 1u128 << 64;

        for j in (0..=m).rev() {
            let top = (u128::from(u[j + n]) << 64) | u128::from(u[j + n - 1]);
            let mut qhat = top / dn1;
            let mut rhat = top % dn1;
            while qhat >= base || (qhat * dn2 > (rhat << 64) | u128::from(u[j + n - 2])) {
                qhat -= 1;
                rhat += dn1;
                if rhat >= base {
                    break;
                }
            }

            // Multiply and subtract: u[j..=j+n] -= qhat * d_norm
            let mut borrow = 0i128;
            let mut mul_carry = 0u128;
            for i in 0..n {
                let prod = qhat * u128::from(d_norm.limbs[i]) + mul_carry;
                mul_carry = prod >> 64;
                let p_lo = prod as u64;
                let diff = i128::from(u[j + i]) - i128::from(p_lo) - borrow;
                if diff < 0 {
                    u[j + i] = (diff + (1i128 << 64)) as u64;
                    borrow = 1;
                } else {
                    u[j + i] = diff as u64;
                    borrow = 0;
                }
            }
            let diff_top = i128::from(u[j + n]) - (mul_carry as i128) - borrow;
            if diff_top < 0 {
                // qhat was 1 too large; add back d_norm
                qhat -= 1;
                let mut add_carry = 0u128;
                for i in 0..n {
                    let s = u128::from(u[j + i]) + u128::from(d_norm.limbs[i]) + add_carry;
                    u[j + i] = s as u64;
                    add_carry = s >> 64;
                }
                u[j + n] = (diff_top + (add_carry as i128)) as u64;
            } else {
                u[j + n] = diff_top as u64;
            }
            q[j] = qhat as u64;
        }

        let mut q_res = Self { limbs: q };
        q_res.trim();
        u.truncate(n);
        let mut r_res = Self { limbs: u };
        r_res.trim();
        r_res = r_res.shr_bits(shift);
        Some((q_res, r_res))
    }

    fn rem(&self, modulus: &Self) -> Self {
        self.div_rem(modulus).map_or_else(Self::zero, |(_, r)| r)
    }

    /// Computes `(-m[0])^(-1) mod 2^64` for odd `m`.
    fn mont_m0_inv(m0: u64) -> u64 {
        let mut inv = 1u64;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(m0.wrapping_mul(inv)));
        }
        inv.wrapping_neg()
    }

    /// CIOS Montgomery multiplication: returns `a * b * R^(-1) mod m` where `a, b < m` and `m` odd.
    fn mont_mul(a: &[u64], b: &[u64], m: &[u64], m0_inv: u64) -> Vec<u64> {
        let k = m.len();
        let mut t = vec![0u64; k + 2];
        for i in 0..k {
            let ai = a.get(i).copied().unwrap_or(0);
            let mut carry = 0u128;
            for (j, tj) in t.iter_mut().enumerate().take(k) {
                let bj = b.get(j).copied().unwrap_or(0);
                let prod = u128::from(*tj) + u128::from(ai) * u128::from(bj) + carry;
                *tj = prod as u64;
                carry = prod >> 64;
            }
            let top = u128::from(t[k]) + carry;
            t[k] = top as u64;
            t[k + 1] = t[k + 1].wrapping_add((top >> 64) as u64);

            let q = t[0].wrapping_mul(m0_inv);
            let prod0 = u128::from(t[0]) + u128::from(q) * u128::from(m[0]);
            let mut rcarry = prod0 >> 64;
            for j in 1..k {
                let prod = u128::from(t[j]) + u128::from(q) * u128::from(m[j]) + rcarry;
                t[j - 1] = prod as u64;
                rcarry = prod >> 64;
            }
            let top2 = u128::from(t[k]) + rcarry;
            t[k - 1] = top2 as u64;
            t[k] = t[k + 1].wrapping_add((top2 >> 64) as u64);
            t[k + 1] = 0;
        }

        // Conditional subtraction if t >= m
        let mut gte = t[k] != 0;
        if !gte {
            gte = true;
            for j in (0..k).rev() {
                if t[j] > m[j] {
                    break;
                }
                if t[j] < m[j] {
                    gte = false;
                    break;
                }
            }
        }
        if gte {
            let mut borrow = 0u128;
            for j in 0..k {
                let diff = u128::from(t[j])
                    .wrapping_sub(u128::from(m[j]))
                    .wrapping_sub(borrow);
                t[j] = diff as u64;
                borrow = (diff >> 127) & 1;
            }
        }
        t.truncate(k);
        t
    }

    /// Computes `self^exp mod modulus` (Montgomery ladder for odd modulus).
    pub fn mod_pow(&self, exp: &Self, modulus: &Self) -> Result<Self, AsymError> {
        if modulus.is_zero() {
            return Err(AsymError::InvalidParameter);
        }
        if modulus.is_one() {
            return Ok(Self::zero());
        }
        if exp.is_zero() {
            return Ok(Self::one());
        }
        if modulus.is_even() {
            // Simple binary square-and-multiply fallback for even modulus.
            let mut result = Self::one();
            let mut base = self.rem(modulus);
            for i in 0..exp.bit_len() {
                if exp.get_bit(i) {
                    result = result.mul(&base).rem(modulus);
                }
                if i + 1 < exp.bit_len() {
                    base = base.mul(&base).rem(modulus);
                }
            }
            return Ok(result);
        }

        let k = modulus.limbs.len();
        let m = &modulus.limbs;
        let m0_inv = Self::mont_m0_inv(m[0]);

        // R = 2^(64*k) mod m, R^2 = 2^(128*k) mod m
        let mut r_big = Self::zero();
        r_big.set_bit(k * 64);
        let r_mod = r_big.rem(modulus);
        let r2_mod = r_mod.mul(&r_mod).rem(modulus);

        let mut base_limbs = self.rem(modulus).limbs;
        base_limbs.resize(k, 0);
        let mut r2_limbs = r2_mod.limbs;
        r2_limbs.resize(k, 0);
        let mut acc = r_mod.limbs;
        acc.resize(k, 0);

        let base_m = Self::mont_mul(&base_limbs, &r2_limbs, m, m0_inv);
        let bits = exp.bit_len();
        for i in (0..bits).rev() {
            acc = Self::mont_mul(&acc, &acc, m, m0_inv);
            if exp.get_bit(i) {
                acc = Self::mont_mul(&acc, &base_m, m, m0_inv);
            }
        }
        let mut one = vec![0u64; k];
        one[0] = 1;
        let res_limbs = Self::mont_mul(&acc, &one, m, m0_inv);
        let mut res = Self { limbs: res_limbs };
        res.trim();
        Ok(res)
    }

    fn gcd(mut a: Self, mut b: Self) -> Self {
        while !b.is_zero() {
            let r = a.rem(&b);
            a = b;
            b = r;
        }
        a
    }

    fn lcm(a: &Self, b: &Self) -> Self {
        if a.is_zero() || b.is_zero() {
            return Self::zero();
        }
        let g = Self::gcd(a.clone(), b.clone());
        let (q, _) = a.div_rem(&g).unwrap();
        q.mul(b)
    }

    /// Computes modular multiplicative inverse `self^(-1) mod modulus` via extended Euclid.
    fn mod_inv(&self, modulus: &Self) -> Option<Self> {
        if self.is_zero() || modulus.is_zero() || modulus.is_one() {
            return None;
        }
        let mut r0 = modulus.clone();
        let mut r1 = self.rem(modulus);
        let mut t0 = (Self::zero(), false); // (magnitude, negative)
        let mut t1 = (Self::one(), false);

        while !r1.is_zero() {
            let (q, r2) = r0.div_rem(&r1)?;
            let qt1_mag = q.mul(&t1.0);
            let qt1_neg = t1.1;
            // t2 = t0 - qt1
            let t2 = signed_sub(t0, (qt1_mag, qt1_neg));
            r0 = r1;
            r1 = r2;
            t0 = t1;
            t1 = t2;
        }
        if !r0.is_one() {
            return None;
        }
        if t0.1 {
            let rem = t0.0.rem(modulus);
            if rem.is_zero() {
                Some(Self::zero())
            } else {
                modulus.sub(&rem)
            }
        } else {
            Some(t0.0.rem(modulus))
        }
    }
}

fn signed_sub(a: (BigUint, bool), b: (BigUint, bool)) -> (BigUint, bool) {
    // a - b = a + (-b)
    let b_neg = !b.1;
    if a.1 == b_neg {
        let mag = a.0.add(&b.0);
        let neg = if mag.is_zero() { false } else { a.1 };
        (mag, neg)
    } else {
        match a.0.cmp_mag(&b.0) {
            std::cmp::Ordering::Greater => (a.0.sub_unchecked(&b.0), a.1),
            std::cmp::Ordering::Less => (b.0.sub_unchecked(&a.0), b_neg),
            std::cmp::Ordering::Equal => (BigUint::zero(), false),
        }
    }
}

/// First 128 odd prime numbers for fast prime candidate filtering.
const SMALL_PRIMES: [u64; 128] = [
    3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
    197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307,
    311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421,
    431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547,
    557, 563, 569, 571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659,
    661, 673, 677, 683, 691, 701, 709, 719, 727,
];

/// Probabilistic Miller-Rabin primality test with CSPRNG bases.
fn is_probable_prime(n: &BigUint, rounds: usize) -> Result<bool, AsymError> {
    if n.is_zero() || n.is_one() || n.is_even() {
        return Ok(n.limbs.len() == 1 && n.limbs[0] == 2);
    }
    for &p in &SMALL_PRIMES {
        if n.limbs.len() == 1 && n.limbs[0] == p {
            return Ok(true);
        }
        if n.rem_u64(p) == 0 {
            return Ok(false);
        }
    }
    let one = BigUint::one();
    let n_minus_1 = n.sub_unchecked(&one);
    let s = n_minus_1.trailing_zeros();
    let d = n_minus_1.shr_bits(s);
    let n_bytes = n.byte_len();
    let mut a_buf = vec![0u8; n_bytes];
    let two = BigUint::from_u64(2);
    let n_minus_3 = n_minus_1.sub_unchecked(&two);

    for _ in 0..rounds {
        fill_os_csprng(&mut a_buf).map_err(|_| AsymError::RngFailed)?;
        let a = BigUint::from_be_bytes(&a_buf).rem(&n_minus_3).add(&two);
        let mut x = a.mod_pow(&d, n)?;
        if x.is_one() || x == n_minus_1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = x.mod_pow(&two, n)?;
            if x == n_minus_1 {
                composite = false;
                break;
            }
        }
        if composite {
            return Ok(false);
        }
    }
    Ok(true)
}

fn generate_rsa_prime(bits: usize, e: &BigUint) -> Result<BigUint, AsymError> {
    let bytes = bits.div_ceil(8);
    let top_bit_in_byte = (bits - 1) % 8;
    let mut buf = vec![0u8; bytes];
    let one = BigUint::one();

    for _ in 0..4096 {
        fill_os_csprng(&mut buf).map_err(|_| AsymError::RngFailed)?;
        // Set top two bits so p * q always achieves exact bit length, and force odd.
        buf[0] |= 1u8 << top_bit_in_byte;
        if top_bit_in_byte > 0 {
            buf[0] |= 1u8 << (top_bit_in_byte - 1);
        } else if bytes > 1 {
            buf[1] |= 0x80;
        }
        let excess = bytes * 8 - bits;
        if excess > 0 {
            buf[0] &= 0xFFu8 >> excess;
        }
        buf[bytes - 1] |= 1;

        let candidate = BigUint::from_be_bytes(&buf);
        let p_minus_1 = candidate.sub_unchecked(&one);
        if !BigUint::gcd(p_minus_1, e.clone()).is_one() {
            continue;
        }
        if is_probable_prime(&candidate, 20)? {
            return Ok(candidate);
        }
    }
    buf.fill(0);
    Err(AsymError::RngFailed)
}

/// Pure-Rust RSA public or private key (supports 512..=4096-bit moduli).
#[derive(Clone)]
pub struct RsaKey {
    pub bit_len: u32,
    pub n: BigUint,
    pub e: BigUint,
    pub d: Option<BigUint>,
    pub p: Option<BigUint>,
    pub q: Option<BigUint>,
    pub dp: Option<BigUint>,
    pub dq: Option<BigUint>,
    pub qinv: Option<BigUint>,
}

impl std::fmt::Debug for RsaKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RsaKey")
            .field("bit_len", &self.bit_len)
            .field("has_private", &self.d.is_some())
            .finish()
    }
}

impl Drop for RsaKey {
    fn drop(&mut self) {
        if let Some(ref mut v) = self.d {
            v.zeroize();
        }
        if let Some(ref mut v) = self.p {
            v.zeroize();
        }
        if let Some(ref mut v) = self.q {
            v.zeroize();
        }
        if let Some(ref mut v) = self.dp {
            v.zeroize();
        }
        if let Some(ref mut v) = self.dq {
            v.zeroize();
        }
        if let Some(ref mut v) = self.qinv {
            v.zeroize();
        }
    }
}

impl RsaKey {
    /// Generates a fresh RSA key pair of `bits` length (1024, 2048, 3072, or 4096 recommended).
    pub fn generate(bits: u32) -> Result<Self, AsymError> {
        if !(512..=4096).contains(&bits) || bits % 64 != 0 {
            return Err(AsymError::NotSupported);
        }
        let e = BigUint::from_u64(65537);
        let p_bits = (bits / 2) as usize;
        let q_bits = bits as usize - p_bits;
        let mut p = generate_rsa_prime(p_bits, &e)?;
        let mut q = generate_rsa_prime(q_bits, &e)?;
        while p == q {
            q = generate_rsa_prime(q_bits, &e)?;
        }
        if p.cmp_mag(&q) == std::cmp::Ordering::Less {
            std::mem::swap(&mut p, &mut q);
        }
        Self::from_primes(e, p, q)
    }

    /// Constructs a full CRT RSA private key from `(e, p, q)`.
    pub fn from_primes(e: BigUint, p: BigUint, q: BigUint) -> Result<Self, AsymError> {
        if e.is_even() || e.cmp_mag(&BigUint::from_u64(3)) == std::cmp::Ordering::Less {
            return Err(AsymError::InvalidKey);
        }
        if p.bit_len() < 2 || q.bit_len() < 2 || p.is_even() || q.is_even() || p == q {
            return Err(AsymError::InvalidKey);
        }
        let one = BigUint::one();
        let p1 = p.sub(&one).ok_or(AsymError::InvalidKey)?;
        let q1 = q.sub(&one).ok_or(AsymError::InvalidKey)?;
        let lambda = BigUint::lcm(&p1, &q1);
        let d = e.mod_inv(&lambda).ok_or(AsymError::InvalidKey)?;
        let dp = d.rem(&p1);
        let dq = d.rem(&q1);
        let qinv = q.mod_inv(&p).ok_or(AsymError::InvalidKey)?;
        let n = p.mul(&q);
        let bit_len = n.bit_len() as u32;
        if !(512..=4096).contains(&bit_len) {
            return Err(AsymError::NotSupported);
        }
        Ok(Self {
            bit_len,
            n,
            e,
            d: Some(d),
            p: Some(p),
            q: Some(q),
            dp: Some(dp),
            dq: Some(dq),
            qinv: Some(qinv),
        })
    }

    #[must_use]
    pub fn modulus_len(&self) -> usize {
        self.bit_len.div_ceil(8) as usize
    }

    #[must_use]
    pub fn has_private(&self) -> bool {
        self.d.is_some()
    }

    fn public_op(&self, sig: &BigUint) -> Result<BigUint, AsymError> {
        if sig.cmp_mag(&self.n) != std::cmp::Ordering::Less {
            return Err(AsymError::InvalidSignature);
        }
        sig.mod_pow(&self.e, &self.n)
    }

    fn private_op(&self, msg: &BigUint) -> Result<BigUint, AsymError> {
        if msg.cmp_mag(&self.n) != std::cmp::Ordering::Less {
            return Err(AsymError::InvalidParameter);
        }
        let d = self.d.as_ref().ok_or(AsymError::InvalidKey)?;
        let out = if let (Some(p), Some(q), Some(dp), Some(dq), Some(qinv)) =
            (&self.p, &self.q, &self.dp, &self.dq, &self.qinv)
        {
            let m1 = msg.rem(p).mod_pow(dp, p)?;
            let m2 = msg.rem(q).mod_pow(dq, q)?;
            let m2_mod_p = m2.rem(p);
            let diff = match m1.cmp_mag(&m2_mod_p) {
                std::cmp::Ordering::Less => m1.add(p).sub_unchecked(&m2_mod_p),
                _ => m1.sub_unchecked(&m2_mod_p),
            };
            let h = qinv.mul(&diff).rem(p);
            m2.add(&h.mul(q))
        } else {
            msg.mod_pow(d, &self.n)?
        };
        // Consistency check against faulted CRT parameters.
        if self.public_op(&out)? != *msg {
            return Err(AsymError::InvalidKey);
        }
        Ok(out)
    }

    /// Encodes this key as `BCRYPT_RSAPUBLIC_BLOB` (`RSA1`).
    pub fn export_public_blob(&self) -> Result<Vec<u8>, AsymError> {
        let e_bytes = self.e.to_be_bytes_padded(self.e.byte_len().max(1))?;
        let mod_len = self.modulus_len();
        let n_bytes = self.n.to_be_bytes_padded(mod_len)?;
        let mut out = Vec::with_capacity(RSA_BLOB_HEADER_LEN + e_bytes.len() + n_bytes.len());
        out.extend_from_slice(&BCRYPT_RSAPUBLIC_MAGIC.to_le_bytes());
        out.extend_from_slice(&self.bit_len.to_le_bytes());
        out.extend_from_slice(&(e_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(n_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&e_bytes);
        out.extend_from_slice(&n_bytes);
        Ok(out)
    }

    /// Encodes this key as `BCRYPT_RSAPRIVATE_BLOB` (`RSA2`).
    pub fn export_private_blob(&self) -> Result<Vec<u8>, AsymError> {
        let p = self.p.as_ref().ok_or(AsymError::InvalidKey)?;
        let q = self.q.as_ref().ok_or(AsymError::InvalidKey)?;
        let e_bytes = self.e.to_be_bytes_padded(self.e.byte_len().max(1))?;
        let mod_len = self.modulus_len();
        let n_bytes = self.n.to_be_bytes_padded(mod_len)?;
        let p_bytes = p.to_be_bytes_padded(p.byte_len().max(1))?;
        let q_bytes = q.to_be_bytes_padded(q.byte_len().max(1))?;
        let mut out = Vec::with_capacity(
            RSA_BLOB_HEADER_LEN + e_bytes.len() + n_bytes.len() + p_bytes.len() + q_bytes.len(),
        );
        out.extend_from_slice(&BCRYPT_RSAPRIVATE_MAGIC.to_le_bytes());
        out.extend_from_slice(&self.bit_len.to_le_bytes());
        out.extend_from_slice(&(e_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(n_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(p_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(q_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&e_bytes);
        out.extend_from_slice(&n_bytes);
        out.extend_from_slice(&p_bytes);
        out.extend_from_slice(&q_bytes);
        Ok(out)
    }

    /// Encodes this key as `BCRYPT_RSAFULLPRIVATE_BLOB` (`RSA3`).
    pub fn export_full_private_blob(&self) -> Result<Vec<u8>, AsymError> {
        let p = self.p.as_ref().ok_or(AsymError::InvalidKey)?;
        let q = self.q.as_ref().ok_or(AsymError::InvalidKey)?;
        let dp = self.dp.as_ref().ok_or(AsymError::InvalidKey)?;
        let dq = self.dq.as_ref().ok_or(AsymError::InvalidKey)?;
        let qinv = self.qinv.as_ref().ok_or(AsymError::InvalidKey)?;
        let d = self.d.as_ref().ok_or(AsymError::InvalidKey)?;

        let e_bytes = self.e.to_be_bytes_padded(self.e.byte_len().max(1))?;
        let mod_len = self.modulus_len();
        let n_bytes = self.n.to_be_bytes_padded(mod_len)?;
        let p_len = p.byte_len().max(1);
        let q_len = q.byte_len().max(1);
        let p_bytes = p.to_be_bytes_padded(p_len)?;
        let q_bytes = q.to_be_bytes_padded(q_len)?;
        let dp_bytes = dp.to_be_bytes_padded(p_len)?;
        let dq_bytes = dq.to_be_bytes_padded(q_len)?;
        let qinv_bytes = qinv.to_be_bytes_padded(p_len)?;
        let d_bytes = d.to_be_bytes_padded(mod_len)?;

        let mut out = Vec::with_capacity(
            RSA_BLOB_HEADER_LEN + e_bytes.len() + 2 * mod_len + 3 * p_len + 2 * q_len,
        );
        out.extend_from_slice(&BCRYPT_RSAFULLPRIVATE_MAGIC.to_le_bytes());
        out.extend_from_slice(&self.bit_len.to_le_bytes());
        out.extend_from_slice(&(e_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(mod_len as u32).to_le_bytes());
        out.extend_from_slice(&(p_len as u32).to_le_bytes());
        out.extend_from_slice(&(q_len as u32).to_le_bytes());
        out.extend_from_slice(&e_bytes);
        out.extend_from_slice(&n_bytes);
        out.extend_from_slice(&p_bytes);
        out.extend_from_slice(&q_bytes);
        out.extend_from_slice(&dp_bytes);
        out.extend_from_slice(&dq_bytes);
        out.extend_from_slice(&qinv_bytes);
        out.extend_from_slice(&d_bytes);
        Ok(out)
    }

    /// Imports an `RSA1`, `RSA2`, or `RSA3` CNG key blob.
    pub fn import_blob(blob: &[u8]) -> Result<Self, AsymError> {
        if blob.len() < RSA_BLOB_HEADER_LEN {
            return Err(AsymError::InvalidParameter);
        }
        let magic = u32::from_le_bytes(blob[0..4].try_into().unwrap());
        let bit_len = u32::from_le_bytes(blob[4..8].try_into().unwrap());
        let cb_exp = u32::from_le_bytes(blob[8..12].try_into().unwrap()) as usize;
        let cb_mod = u32::from_le_bytes(blob[12..16].try_into().unwrap()) as usize;
        let cb_p1 = u32::from_le_bytes(blob[16..20].try_into().unwrap()) as usize;
        let cb_p2 = u32::from_le_bytes(blob[20..24].try_into().unwrap()) as usize;

        if cb_exp == 0 || !(64..=512).contains(&cb_mod) {
            return Err(AsymError::InvalidParameter);
        }
        if cb_exp > cb_mod || cb_p1 > cb_mod || cb_p2 > cb_mod {
            return Err(AsymError::InvalidParameter);
        }
        let mut cursor = RSA_BLOB_HEADER_LEN;
        let exp_end = cursor
            .checked_add(cb_exp)
            .ok_or(AsymError::InvalidParameter)?;
        let mod_end = exp_end
            .checked_add(cb_mod)
            .ok_or(AsymError::InvalidParameter)?;
        if mod_end > blob.len() {
            return Err(AsymError::InvalidParameter);
        }
        let e = BigUint::from_be_bytes(&blob[cursor..exp_end]);
        let n = BigUint::from_be_bytes(&blob[exp_end..mod_end]);
        cursor = mod_end;

        if e.is_even() || e.cmp_mag(&BigUint::from_u64(3)) == std::cmp::Ordering::Less {
            return Err(AsymError::InvalidKey);
        }
        let n_bits = n.bit_len();
        if n.is_even() || !(512..=4096).contains(&n_bits) {
            return Err(AsymError::InvalidKey);
        }
        let actual_bits = if bit_len != 0 {
            if bit_len != n_bits as u32 {
                return Err(AsymError::InvalidKey);
            }
            bit_len
        } else {
            n_bits as u32
        };

        match magic {
            BCRYPT_RSAPUBLIC_MAGIC => Ok(Self {
                bit_len: actual_bits,
                n,
                e,
                d: None,
                p: None,
                q: None,
                dp: None,
                dq: None,
                qinv: None,
            }),
            BCRYPT_RSAPRIVATE_MAGIC => {
                if cb_p1 == 0 || cb_p2 == 0 {
                    return Err(AsymError::InvalidParameter);
                }
                let p1_end = cursor
                    .checked_add(cb_p1)
                    .ok_or(AsymError::InvalidParameter)?;
                let p2_end = p1_end
                    .checked_add(cb_p2)
                    .ok_or(AsymError::InvalidParameter)?;
                if p2_end > blob.len() {
                    return Err(AsymError::InvalidParameter);
                }
                let p = BigUint::from_be_bytes(&blob[cursor..p1_end]);
                let q = BigUint::from_be_bytes(&blob[p1_end..p2_end]);
                if p.mul(&q) != n {
                    return Err(AsymError::InvalidKey);
                }
                Self::from_primes(e, p, q)
            }
            BCRYPT_RSAFULLPRIVATE_MAGIC => {
                if cb_p1 == 0 || cb_p2 == 0 {
                    return Err(AsymError::InvalidParameter);
                }
                let need = cb_p1
                    .checked_mul(3)
                    .and_then(|v| v.checked_add(cb_p2.checked_mul(2)?))
                    .and_then(|v| v.checked_add(cb_mod))
                    .ok_or(AsymError::InvalidParameter)?;
                let end = cursor
                    .checked_add(need)
                    .ok_or(AsymError::InvalidParameter)?;
                if end > blob.len() {
                    return Err(AsymError::InvalidParameter);
                }
                let p = BigUint::from_be_bytes(&blob[cursor..cursor + cb_p1]);
                cursor += cb_p1;
                let q = BigUint::from_be_bytes(&blob[cursor..cursor + cb_p2]);
                cursor += cb_p2;
                let dp = BigUint::from_be_bytes(&blob[cursor..cursor + cb_p1]);
                cursor += cb_p1;
                let dq = BigUint::from_be_bytes(&blob[cursor..cursor + cb_p2]);
                cursor += cb_p2;
                let qinv = BigUint::from_be_bytes(&blob[cursor..cursor + cb_p1]);
                cursor += cb_p1;
                let d = BigUint::from_be_bytes(&blob[cursor..cursor + cb_mod]);

                if p.bit_len() < 2 || q.bit_len() < 2 || p.is_even() || q.is_even() || p == q {
                    return Err(AsymError::InvalidKey);
                }
                if p.mul(&q) != n {
                    return Err(AsymError::InvalidKey);
                }
                let one = BigUint::one();
                let p1 = p.sub(&one).ok_or(AsymError::InvalidKey)?;
                let q1 = q.sub(&one).ok_or(AsymError::InvalidKey)?;
                if d.is_zero()
                    || d.rem(&p1) != dp
                    || d.rem(&q1) != dq
                    || q.mul(&qinv).rem(&p) != one
                {
                    return Err(AsymError::InvalidKey);
                }
                Ok(Self {
                    bit_len: actual_bits,
                    n,
                    e,
                    d: Some(d),
                    p: Some(p),
                    q: Some(q),
                    dp: Some(dp),
                    dq: Some(dq),
                    qinv: Some(qinv),
                })
            }
            _ => Err(AsymError::InvalidParameter),
        }
    }

    /// Signs a pre-hashed digest using RSASSA-PKCS1-v1_5 (RFC 8017 Section 8.2.1).
    pub fn sign_pkcs1(
        &self,
        hash_alg: Option<HashAlg>,
        digest: &[u8],
    ) -> Result<Vec<u8>, AsymError> {
        let k = self.modulus_len();
        let mut t = Vec::new();
        if let Some(alg) = hash_alg {
            if digest.len() != alg.digest_len() {
                return Err(AsymError::InvalidParameter);
            }
            t.extend_from_slice(alg.pkcs1_digest_info_prefix());
        }
        t.extend_from_slice(digest);
        if k < t.len() + 11 {
            return Err(AsymError::InvalidParameter);
        }
        let mut em = vec![0xFFu8; k];
        em[0] = 0x00;
        em[1] = 0x01;
        let sep_idx = k - t.len() - 1;
        em[sep_idx] = 0x00;
        em[sep_idx + 1..].copy_from_slice(&t);

        let m = BigUint::from_be_bytes(&em);
        let s = self.private_op(&m)?;
        s.to_be_bytes_padded(k)
    }

    /// Verifies an RSASSA-PKCS1-v1_5 signature (RFC 8017 Section 8.2.2).
    #[must_use]
    pub fn verify_pkcs1(&self, hash_alg: Option<HashAlg>, digest: &[u8], sig: &[u8]) -> bool {
        let k = self.modulus_len();
        if sig.len() != k {
            return false;
        }
        let mut t = Vec::new();
        if let Some(alg) = hash_alg {
            if digest.len() != alg.digest_len() {
                return false;
            }
            t.extend_from_slice(alg.pkcs1_digest_info_prefix());
        }
        t.extend_from_slice(digest);
        if k < t.len() + 11 {
            return false;
        }
        let mut expected = vec![0xFFu8; k];
        expected[0] = 0x00;
        expected[1] = 0x01;
        let sep_idx = k - t.len() - 1;
        expected[sep_idx] = 0x00;
        expected[sep_idx + 1..].copy_from_slice(&t);

        let s = BigUint::from_be_bytes(sig);
        let Ok(m) = self.public_op(&s) else {
            return false;
        };
        let Ok(em) = m.to_be_bytes_padded(k) else {
            return false;
        };
        constant_time_eq(&em, &expected)
    }

    /// Signs a pre-hashed digest using RSASSA-PSS (RFC 8017 Section 8.1.1) with OS CSPRNG salt.
    pub fn sign_pss(
        &self,
        hash_alg: HashAlg,
        digest: &[u8],
        salt_len: usize,
    ) -> Result<Vec<u8>, AsymError> {
        let h_len = hash_alg.digest_len();
        if digest.len() != h_len {
            return Err(AsymError::InvalidParameter);
        }
        let em_bits = (self.bit_len as usize)
            .checked_sub(1)
            .filter(|&b| b > 0)
            .ok_or(AsymError::InvalidKey)?;
        let em_len = em_bits.div_ceil(8);
        let min_em_len = h_len
            .checked_add(salt_len)
            .and_then(|v| v.checked_add(2))
            .ok_or(AsymError::InvalidParameter)?;
        if em_len < min_em_len {
            return Err(AsymError::InvalidParameter);
        }
        let mut salt = vec![0u8; salt_len];
        if salt_len > 0 {
            fill_os_csprng(&mut salt).map_err(|_| AsymError::RngFailed)?;
        }
        let res = self.sign_pss_with_salt(hash_alg, digest, &salt);
        salt.fill(0);
        res
    }

    /// Signs a pre-hashed digest using RSASSA-PSS with an explicit caller-supplied salt.
    pub fn sign_pss_with_salt(
        &self,
        hash_alg: HashAlg,
        digest: &[u8],
        salt: &[u8],
    ) -> Result<Vec<u8>, AsymError> {
        let h_len = hash_alg.digest_len();
        if digest.len() != h_len {
            return Err(AsymError::InvalidParameter);
        }
        let k = self.modulus_len();
        let em_bits = (self.bit_len as usize)
            .checked_sub(1)
            .filter(|&b| b > 0)
            .ok_or(AsymError::InvalidKey)?;
        let em_len = em_bits.div_ceil(8);
        let min_em_len = h_len
            .checked_add(salt.len())
            .and_then(|v| v.checked_add(2))
            .ok_or(AsymError::InvalidParameter)?;
        if em_len < min_em_len {
            return Err(AsymError::InvalidParameter);
        }

        let mut m_prime = Vec::with_capacity(8 + h_len + salt.len());
        m_prime.extend_from_slice(&[0u8; 8]);
        m_prime.extend_from_slice(digest);
        m_prime.extend_from_slice(salt);
        let h = hash_alg.digest(&m_prime);

        let ps_len = em_len - salt.len() - h_len - 2;
        let db_len = em_len - h_len - 1;
        let mut db = vec![0u8; db_len];
        db[ps_len] = 0x01;
        db[ps_len + 1..].copy_from_slice(salt);

        let db_mask = mgf1(hash_alg, &h, db_len);
        for (d, m) in db.iter_mut().zip(db_mask.iter()) {
            *d ^= *m;
        }
        let unused_bits = 8 * em_len - em_bits;
        if unused_bits > 0 {
            db[0] &= 0xFFu8 >> unused_bits;
        }

        let mut em = Vec::with_capacity(em_len);
        em.extend_from_slice(&db);
        em.extend_from_slice(&h);
        em.push(0xBC);

        let m = BigUint::from_be_bytes(&em);
        let s = self.private_op(&m)?;
        s.to_be_bytes_padded(k)
    }

    /// Verifies an RSASSA-PSS signature (RFC 8017 Section 8.1.2).
    #[must_use]
    pub fn verify_pss(
        &self,
        hash_alg: HashAlg,
        digest: &[u8],
        salt_len: usize,
        sig: &[u8],
    ) -> bool {
        let h_len = hash_alg.digest_len();
        let k = self.modulus_len();
        if digest.len() != h_len || sig.len() != k {
            return false;
        }
        let Some(em_bits) = (self.bit_len as usize).checked_sub(1).filter(|&b| b > 0) else {
            return false;
        };
        let em_len = em_bits.div_ceil(8);
        let Some(min_em_len) = h_len.checked_add(salt_len).and_then(|v| v.checked_add(2)) else {
            return false;
        };
        if em_len < min_em_len {
            return false;
        }
        let s = BigUint::from_be_bytes(sig);
        let Ok(m) = self.public_op(&s) else {
            return false;
        };
        let Ok(em) = m.to_be_bytes_padded(em_len) else {
            return false;
        };
        if em[em_len - 1] != 0xBC {
            return false;
        }
        let db_len = em_len - h_len - 1;
        let mut db = em[..db_len].to_vec();
        let h = &em[db_len..db_len + h_len];
        let unused_bits = 8 * em_len - em_bits;
        if unused_bits > 0 {
            let mask = !(0xFFu8 >> unused_bits);
            if (db[0] & mask) != 0 {
                return false;
            }
        }
        let db_mask = mgf1(hash_alg, h, db_len);
        for (d, mk) in db.iter_mut().zip(db_mask.iter()) {
            *d ^= *mk;
        }
        if unused_bits > 0 {
            db[0] &= 0xFFu8 >> unused_bits;
        }
        let ps_len = em_len - h_len - salt_len - 2;
        if !db[..ps_len].iter().all(|&b| b == 0) || db[ps_len] != 0x01 {
            return false;
        }
        let salt = &db[ps_len + 1..];
        let mut m_prime = Vec::with_capacity(8 + h_len + salt_len);
        m_prime.extend_from_slice(&[0u8; 8]);
        m_prime.extend_from_slice(digest);
        m_prime.extend_from_slice(salt);
        let h_prime = hash_alg.digest(&m_prime);
        constant_time_eq(h, &h_prime)
    }
}

/// RFC 8017 Appendix B.2.1 MGF1 mask generation function.
#[must_use]
pub fn mgf1(hash_alg: HashAlg, seed: &[u8], mask_len: usize) -> Vec<u8> {
    let capped_len = mask_len.min(MAX_MGF1_LEN);
    let h_len = hash_alg.digest_len();
    let mut out = Vec::with_capacity(capped_len.saturating_add(h_len));
    let mut counter = 0u32;
    let mut buf = Vec::with_capacity(seed.len().saturating_add(4));
    buf.extend_from_slice(seed);
    while out.len() < capped_len {
        buf.truncate(seed.len());
        buf.extend_from_slice(&counter.to_be_bytes());
        out.extend_from_slice(&hash_alg.digest(&buf));
        counter = counter.wrapping_add(1);
    }
    out.truncate(capped_len);
    out
}

// ============================================================================
// Part 3: KDF Primitives (RFC 5869 HKDF, NIST SP 800-108, TLS PRF, CryptoAPI)
// ============================================================================

/// RFC 5869 Section 2.2 HKDF-Extract.
#[must_use]
pub fn hkdf_extract(hash_alg: HashAlg, salt: &[u8], ikm: &[u8]) -> Vec<u8> {
    let zero_salt = vec![0u8; hash_alg.digest_len()];
    let eff_salt = if salt.is_empty() {
        &zero_salt[..]
    } else {
        salt
    };
    hash_alg.hmac(eff_salt, ikm)
}

/// RFC 5869 Section 2.3 HKDF-Expand.
pub fn hkdf_expand(
    hash_alg: HashAlg,
    prk: &[u8],
    info: &[u8],
    out_len: usize,
) -> Result<Vec<u8>, CryptoError> {
    let h_len = hash_alg.digest_len();
    if out_len > 255 * h_len {
        return Err(CryptoError::InvalidInputLength);
    }
    if out_len == 0 {
        return Ok(Vec::new());
    }
    if out_len > MAX_KDF_OUT_LEN {
        return Err(CryptoError::InvalidInputLength);
    }
    let mut okm = Vec::with_capacity(out_len);
    let mut prev: Vec<u8> = Vec::new();
    let mut counter = 1u8;
    while okm.len() < out_len {
        let mut msg = Vec::with_capacity(prev.len() + info.len() + 1);
        msg.extend_from_slice(&prev);
        msg.extend_from_slice(info);
        msg.push(counter);
        prev = hash_alg.hmac(prk, &msg);
        let take = (out_len - okm.len()).min(prev.len());
        okm.extend_from_slice(&prev[..take]);
        counter = counter.wrapping_add(1);
    }
    Ok(okm)
}

/// Combined RFC 5869 HKDF Extract + Expand.
pub fn hkdf(
    hash_alg: HashAlg,
    salt: &[u8],
    ikm: &[u8],
    info: &[u8],
    out_len: usize,
) -> Result<Vec<u8>, CryptoError> {
    let prk = hkdf_extract(hash_alg, salt, ikm);
    hkdf_expand(hash_alg, &prk, info, out_len)
}

/// NIST SP 800-108 Section 5.1 KDF in Counter Mode with HMAC PRF.
pub fn sp800_108_ctr_hmac(
    hash_alg: HashAlg,
    key: &[u8],
    label: Option<&[u8]>,
    context: Option<&[u8]>,
    generic: Option<&[u8]>,
    out_len: usize,
) -> Result<Vec<u8>, CryptoError> {
    if out_len == 0 {
        return Ok(Vec::new());
    }
    if out_len > MAX_KDF_OUT_LEN {
        return Err(CryptoError::InvalidInputLength);
    }
    let l_bits = u32::try_from(
        out_len
            .checked_mul(8)
            .ok_or(CryptoError::InvalidInputLength)?,
    )
    .map_err(|_| CryptoError::InvalidInputLength)?;
    let mut out = Vec::with_capacity(out_len);
    let mut counter = 1u32;
    while out.len() < out_len {
        let mut input = Vec::new();
        input.extend_from_slice(&counter.to_be_bytes());
        if let Some(fixed_data) = generic {
            input.extend_from_slice(fixed_data);
        } else {
            if let Some(lbl) = label {
                input.extend_from_slice(lbl);
            }
            input.push(0x00);
            if let Some(ctx) = context {
                input.extend_from_slice(ctx);
            }
            input.extend_from_slice(&l_bits.to_be_bytes());
        }
        let block = hash_alg.hmac(key, &input);
        let take = (out_len - out.len()).min(block.len());
        out.extend_from_slice(&block[..take]);
        counter = counter
            .checked_add(1)
            .ok_or(CryptoError::InvalidInputLength)?;
    }
    Ok(out)
}

/// RFC 5246 / RFC 4346 `P_hash` expansion function.
#[must_use]
pub fn tls_p_hash(hash_alg: HashAlg, secret: &[u8], seed: &[u8], out_len: usize) -> Vec<u8> {
    let capped_len = out_len.min(MAX_KDF_OUT_LEN);
    if capped_len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(capped_len);
    let mut a = hash_alg.hmac(secret, seed);
    while out.len() < capped_len {
        let mut msg = Vec::with_capacity(a.len().saturating_add(seed.len()));
        msg.extend_from_slice(&a);
        msg.extend_from_slice(seed);
        let block = hash_alg.hmac(secret, &msg);
        let take = (capped_len - out.len()).min(block.len());
        out.extend_from_slice(&block[..take]);
        a = hash_alg.hmac(secret, &a);
    }
    out
}

/// Computes the CryptoAPI (`CryptDeriveKey` / `BCryptDeriveKeyCapi`) derived key bytes from a hash digest.
pub fn derive_key_capi(
    hash_alg: HashAlg,
    digest: &[u8],
    out_len: usize,
) -> Result<Vec<u8>, CryptoError> {
    let h_len = hash_alg.digest_len();
    if digest.len() != h_len || out_len == 0 {
        return Err(CryptoError::InvalidParameter);
    }
    if out_len <= h_len {
        return Ok(digest[..out_len].to_vec());
    }
    if out_len > 2 * h_len {
        return Err(CryptoError::InvalidInputLength);
    }
    let mut buf1 = [0x36u8; 64];
    let mut buf2 = [0x5Cu8; 64];
    for i in 0..h_len.min(64) {
        buf1[i] ^= digest[i];
        buf2[i] ^= digest[i];
    }
    let d1 = hash_alg.digest(&buf1);
    let d2 = hash_alg.digest(&buf2);
    let mut combined = Vec::with_capacity(d1.len() + d2.len());
    combined.extend_from_slice(&d1);
    combined.extend_from_slice(&d2);
    combined.truncate(out_len);
    Ok(combined)
}
