//! From-scratch PE32+ (PE64) Attribute Certificate / Security Directory (`DataDirectory[4]`,
//! `IMAGE_DIRECTORY_ENTRY_SECURITY`) bounds validator and `WIN_CERTIFICATE` parser.
//!
//! Written strictly from the public Microsoft PE/COFF specification using safe Rust `std` only
//! (`#![forbid(unsafe_code)]`, overflow-checked, and infinite-loop safe on malformed inputs).
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#the-attribute-certificate-table-image-only

#![forbid(unsafe_code)]

use crate::{
    read_u16, read_u32, DataDirectory, Pe64Image, DOS_HEADER_SIZE, IMAGE_DIRECTORY_ENTRY_SECURITY,
};
use al_core::AlError;
use std::ops::Range;

/// Fixed header byte size of a `WIN_CERTIFICATE` entry (`dwLength`, `wRevision`, `wCertificateType`).
pub const WIN_CERTIFICATE_HEADER_SIZE: usize = 8;

/// Alignment granularity (bytes) required for the certificate table offset and entry stride.
pub const WIN_CERTIFICATE_ALIGNMENT: usize = 8;

/// Legacy certificate structure revision (`WIN_CERT_REVISION_1_0`).
pub const WIN_CERT_REVISION_1_0: u16 = 0x0100;

/// Current certificate structure revision (`WIN_CERT_REVISION_2_0`).
pub const WIN_CERT_REVISION_2_0: u16 = 0x0200;

/// X.509 certificate payload (`WIN_CERT_TYPE_X509`).
pub const WIN_CERT_TYPE_X509: u16 = 0x0001;

/// PKCS#7 SignedData Authenticode signature payload (`WIN_CERT_TYPE_PKCS_SIGNED_DATA`).
pub const WIN_CERT_TYPE_PKCS_SIGNED_DATA: u16 = 0x0002;

/// Reserved type code (`WIN_CERT_TYPE_RESERVED_1`).
pub const WIN_CERT_TYPE_RESERVED_1: u16 = 0x0003;

/// Terminal Server Protocol Stack signed payload (`WIN_CERT_TYPE_TS_STACK_SIGNED`).
pub const WIN_CERT_TYPE_TS_STACK_SIGNED: u16 = 0x0004;

/// Safety cap on the number of `WIN_CERTIFICATE` records parsed from a single PE image.
pub const MAX_SECURITY_CERTIFICATES: usize = 64;

/// Parsed `WIN_CERTIFICATE` entry from PE `DataDirectory[4]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WinCertificate {
    /// Raw file offset of this `WIN_CERTIFICATE` header inside the PE file buffer.
    pub file_offset: usize,
    /// Declared `dwLength` in bytes (includes the 8-byte header).
    pub length: u32,
    /// Certificate format revision (`WIN_CERT_REVISION_*`).
    pub revision: u16,
    /// Certificate payload type (`WIN_CERT_TYPE_*`).
    pub certificate_type: u16,
    /// Byte range of `bCertificate` payload inside the PE file buffer.
    pub payload_range: Range<usize>,
}

impl WinCertificate {
    /// Returns the raw `bCertificate` payload slice from `pe_bytes`, if still in bounds.
    #[must_use]
    pub fn payload<'a>(&self, pe_bytes: &'a [u8]) -> Option<&'a [u8]> {
        pe_bytes.get(self.payload_range.clone())
    }

    /// Returns `true` when this entry carries a PKCS#7 SignedData Authenticode payload.
    #[must_use]
    pub const fn is_authenticode_pkcs7(&self) -> bool {
        self.certificate_type == WIN_CERT_TYPE_PKCS_SIGNED_DATA
    }

    /// Validates that a `WIN_CERT_TYPE_PKCS_SIGNED_DATA` payload begins with a bounded
    /// ASN.1 DER `SEQUENCE` envelope whose declared length fits within `payload_range`.
    pub fn validate_pkcs7_der_bounds(&self, pe_bytes: &[u8]) -> Result<usize, AlError> {
        let payload = self.payload(pe_bytes).ok_or_else(|| {
            AlError::parse(
                "pe64::security",
                "WIN_CERTIFICATE payload range out of PE file bounds",
            )
        })?;
        validate_pkcs7_der_envelope(payload)
    }
}

/// Validates that `payload` begins with a canonical, bounded ASN.1 DER `SEQUENCE` (tag `0x30`)
/// using definite-length encoding whose total encoded byte length fits within `payload.len()`.
///
/// Returns the total DER envelope length in bytes on success.
pub fn validate_pkcs7_der_envelope(payload: &[u8]) -> Result<usize, AlError> {
    if payload.len() < 2 {
        return Err(AlError::parse(
            "pe64::security",
            "PKCS#7 DER payload shorter than 2-byte tag+length header",
        ));
    }
    if payload[0] != 0x30 {
        return Err(AlError::parse(
            "pe64::security",
            format!(
                "PKCS#7 DER payload must begin with SEQUENCE tag 0x30, got 0x{:02x}",
                payload[0]
            ),
        ));
    }
    let first_len = payload[1];
    let (hdr_len, content_len) = if (first_len & 0x80) == 0 {
        (2usize, usize::from(first_len))
    } else {
        let num_octets = usize::from(first_len & 0x7F);
        if num_octets == 0 {
            return Err(AlError::parse(
                "pe64::security",
                "PKCS#7 DER indefinite-length encoding is not allowed",
            ));
        }
        if num_octets > 4 {
            return Err(AlError::parse(
                "pe64::security",
                format!("PKCS#7 DER length uses {num_octets} octets (maximum 4)"),
            ));
        }
        let hdr_len = 2usize + num_octets;
        if payload.len() < hdr_len {
            return Err(AlError::parse(
                "pe64::security",
                "truncated PKCS#7 DER long-form length",
            ));
        }
        if payload[2] == 0 {
            return Err(AlError::parse(
                "pe64::security",
                "non-canonical PKCS#7 DER length with leading zero octet",
            ));
        }
        let mut len = 0usize;
        for &b in &payload[2..hdr_len] {
            len = (len << 8) | usize::from(b);
        }
        if len < 0x80 {
            return Err(AlError::parse(
                "pe64::security",
                "non-canonical PKCS#7 DER long-form length below 128",
            ));
        }
        (hdr_len, len)
    };

    let total_len = hdr_len
        .checked_add(content_len)
        .ok_or_else(|| AlError::parse("pe64::security", "PKCS#7 DER length overflow"))?;
    if total_len > payload.len() {
        return Err(AlError::parse(
            "pe64::security",
            format!(
                "PKCS#7 DER envelope ({total_len} bytes) exceeds WIN_CERTIFICATE payload ({} bytes)",
                payload.len()
            ),
        ));
    }
    Ok(total_len)
}

/// Validates `DataDirectory[4]` (`IMAGE_DIRECTORY_ENTRY_SECURITY`) as a raw file-offset span
/// inside `bytes`.
///
/// Note: Per the PE/COFF spec, `DataDirectory[4].virtual_address` is a **raw file offset**, not
/// an RVA. Returns `Ok(None)` when absent or empty, or `Ok(Some((offset, end)))` when valid.
pub fn validate_security_directory_bounds(
    bytes: &[u8],
    pe: &Pe64Image,
) -> Result<Option<(usize, usize)>, AlError> {
    let Some(dir) = pe
        .optional
        .data_directories
        .get(IMAGE_DIRECTORY_ENTRY_SECURITY)
        .copied()
        .filter(DataDirectory::is_present)
    else {
        return Ok(None);
    };

    let offset = dir.virtual_address as usize;
    let size = dir.size as usize;

    let min_offset = (pe.optional.size_of_headers as usize).max(DOS_HEADER_SIZE);
    if offset < min_offset {
        return Err(AlError::parse(
            "pe64::security",
            format!(
                "security directory file offset 0x{offset:x} overlaps PE headers (min 0x{min_offset:x})"
            ),
        ));
    }

    if offset % WIN_CERTIFICATE_ALIGNMENT != 0 {
        return Err(AlError::parse(
            "pe64::security",
            format!(
                "security directory file offset 0x{offset:x} is not {WIN_CERTIFICATE_ALIGNMENT}-byte aligned"
            ),
        ));
    }

    if size < WIN_CERTIFICATE_HEADER_SIZE {
        return Err(AlError::parse(
            "pe64::security",
            format!(
                "security directory size {size} smaller than {WIN_CERTIFICATE_HEADER_SIZE}-byte WIN_CERTIFICATE header"
            ),
        ));
    }

    let end = offset.checked_add(size).ok_or_else(|| {
        AlError::parse(
            "pe64::security",
            "security directory file offset + size overflow",
        )
    })?;
    if end > bytes.len() {
        return Err(AlError::parse(
            "pe64::security",
            format!(
                "security directory span 0x{offset:x}..0x{end:x} exceeds PE file bounds ({} bytes)",
                bytes.len()
            ),
        ));
    }

    for sec in &pe.sections {
        if sec.pointer_to_raw_data == 0 || sec.size_of_raw_data == 0 {
            continue;
        }
        let sec_start = sec.pointer_to_raw_data as usize;
        let sec_end = sec_start.saturating_add(sec.size_of_raw_data as usize);
        if offset < sec_end && sec_start < end {
            return Err(AlError::parse(
                "pe64::security",
                format!(
                    "security directory span 0x{offset:x}..0x{end:x} overlaps section {} raw data (0x{sec_start:x}..0x{sec_end:x})",
                    sec.name
                ),
            ));
        }
    }

    Ok(Some((offset, end)))
}

/// Parses all `WIN_CERTIFICATE` records from PE `DataDirectory[4]`.
///
/// Returns an empty vector when the Security Directory is absent or empty.
pub fn parse_security_directory(
    bytes: &[u8],
    pe: &Pe64Image,
) -> Result<Vec<WinCertificate>, AlError> {
    let Some((table_start, table_end)) = validate_security_directory_bounds(bytes, pe)? else {
        return Ok(Vec::new());
    };

    let mut cursor = table_start;
    let mut certs = Vec::new();

    while cursor < table_end {
        let remaining = table_end - cursor;
        if remaining < WIN_CERTIFICATE_HEADER_SIZE {
            // Allow trailing zero alignment padding strictly shorter than a header.
            if bytes[cursor..table_end].iter().all(|&b| b == 0) {
                break;
            }
            return Err(AlError::parse(
                "pe64::security",
                format!(
                    "truncated WIN_CERTIFICATE header at file offset 0x{cursor:x} ({remaining} bytes remaining)"
                ),
            ));
        }

        if certs.len() >= MAX_SECURITY_CERTIFICATES {
            return Err(AlError::parse(
                "pe64::security",
                format!(
                    "security directory exceeds {MAX_SECURITY_CERTIFICATES}-certificate safety cap"
                ),
            ));
        }

        let length = read_u32(bytes, cursor)?;
        let revision = read_u16(bytes, cursor + 4)?;
        let certificate_type = read_u16(bytes, cursor + 6)?;

        let length_usize = length as usize;
        if length_usize < WIN_CERTIFICATE_HEADER_SIZE {
            return Err(AlError::parse(
                "pe64::security",
                format!(
                    "invalid WIN_CERTIFICATE dwLength {length} at file offset 0x{cursor:x} (minimum {WIN_CERTIFICATE_HEADER_SIZE})"
                ),
            ));
        }

        let entry_end = cursor.checked_add(length_usize).ok_or_else(|| {
            AlError::parse(
                "pe64::security",
                "WIN_CERTIFICATE entry end offset overflow",
            )
        })?;
        if entry_end > table_end {
            return Err(AlError::parse(
                "pe64::security",
                format!(
                    "WIN_CERTIFICATE at 0x{cursor:x} declares {length} bytes extending past security directory end 0x{table_end:x}"
                ),
            ));
        }

        let payload_start = cursor
            .checked_add(WIN_CERTIFICATE_HEADER_SIZE)
            .ok_or_else(|| {
                AlError::parse("pe64::security", "WIN_CERTIFICATE payload offset overflow")
            })?;

        certs.push(WinCertificate {
            file_offset: cursor,
            length,
            revision,
            certificate_type,
            payload_range: payload_start..entry_end,
        });

        let padded_len = length_usize
            .checked_next_multiple_of(WIN_CERTIFICATE_ALIGNMENT)
            .ok_or_else(|| {
                AlError::parse(
                    "pe64::security",
                    "WIN_CERTIFICATE stride alignment overflow",
                )
            })?;
        let next_cursor = cursor.checked_add(padded_len).ok_or_else(|| {
            AlError::parse("pe64::security", "WIN_CERTIFICATE next offset overflow")
        })?;
        if next_cursor <= cursor {
            return Err(AlError::parse(
                "pe64::security",
                "WIN_CERTIFICATE cursor failed to advance",
            ));
        }
        // Per PE/COFF spec, padding bytes between entries lie inside the table span;
        // if padding pushes past table_end, stop only if remaining bytes after entry_end are zero.
        if next_cursor > table_end {
            if bytes[entry_end..table_end].iter().all(|&b| b == 0) {
                break;
            }
            return Err(AlError::parse(
                "pe64::security",
                "WIN_CERTIFICATE alignment padding extends past security directory bounds",
            ));
        }
        cursor = next_cursor;
    }

    Ok(certs)
}
