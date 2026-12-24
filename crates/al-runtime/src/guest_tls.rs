//! Loader-managed static TLS slot for manually mapped PE64 guests.
//!
//! The guest image is not known to the OS loader, so nothing assigns it a static TLS index or
//! builds its per-thread block. `TEB.ThreadLocalStoragePointer` (`gs:[0x58]`) cannot be replaced
//! to make room for one: the loader owns that array, keeps private data in front of it, and
//! reallocates it from other threads whenever a DLL with static TLS grows the table.
//!
//! Instead, the guest's TLS template is wrapped in a minimal DLL that has no code or entry point. Loading it makes the OS loader assign a real index and give every current and
//! future thread its own initialized block, for as long as the DLL stays loaded.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#the-tls-section

use crate::pe64_boot::{write_cstr, write_u16, write_u32, write_u64};
use al_core::{AlError, ErrorKind};
use al_loader::{
    StaticTlsPlan, IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE,
    IMAGE_DLLCHARACTERISTICS_NX_COMPAT, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
};
use std::ffi::c_void;
use std::io::Write as _;
use std::os::windows::ffi::OsStrExt as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::{fs, io, ptr};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
}

const IMAGE_BASE: u64 = 0x1_8000_0000;
const FILE_ALIGN: usize = 0x200;
const SECTION_RVA: usize = 0x1000;
const INDEX_RVA: usize = SECTION_RVA + 40;
const RELOC_RVA: usize = SECTION_RVA + 48;
const RELOC_BYTES: usize = 16;
const IMPORT_RVA: usize = SECTION_RVA + 64;
const IMPORT_BYTES: usize = 40;
const LOOKUP_RVA: usize = IMPORT_RVA + IMPORT_BYTES;
const IAT_RVA: usize = LOOKUP_RVA + 16;
const IMPORT_NAME_RVA: usize = IAT_RVA + 16;
const IMPORT_DLL_RVA: usize = IMPORT_NAME_RVA + 24;
const TEMPLATE_RVA: usize = IMPORT_DLL_RVA + 16;
/// Stored in the file so that a loader which skipped the TLS directory is detected: index 0 is a
/// real slot, normally the host executable's.
const INDEX_UNASSIGNED: u32 = u32::MAX;

/// Keeps a guest's static TLS slot allocated; dropping it releases the slot.
pub(crate) struct GuestTlsModule {
    module: usize,
    path: PathBuf,
}

impl GuestTlsModule {
    pub(crate) fn load(plan: &StaticTlsPlan) -> Result<Self, AlError> {
        let image = build_tls_dll(plan)?;
        let path = write_unique_temp_dll(&image).map_err(|err| {
            AlError::new(
                ErrorKind::Io,
                "runtime::guest_tls",
                format!("failed writing guest TLS helper DLL: {err}"),
            )
        })?;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), ptr::null_mut(), 0) };
        if module.is_null() {
            let err = io::Error::last_os_error();
            let _ = fs::remove_file(&path);
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::guest_tls",
                format!("Windows refused to load the guest TLS helper DLL: {err}"),
            ));
        }
        let loaded = Self {
            module: module as usize,
            path,
        };
        if loaded.index() == INDEX_UNASSIGNED {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "runtime::guest_tls",
                "Windows did not assign a TLS index to the guest TLS helper DLL",
            ));
        }
        Ok(loaded)
    }

    /// TLS index the OS loader assigned, to be stored at the guest's `AddressOfIndex`.
    pub(crate) fn index(&self) -> u32 {
        unsafe { ((self.module + INDEX_RVA) as *const u32).read() }
    }
}

impl Drop for GuestTlsModule {
    fn drop(&mut self) {
        unsafe {
            let _ = FreeLibrary(self.module as *mut c_void);
        }
        let _ = fs::remove_file(&self.path);
    }
}

fn write_unique_temp_dll(image: &[u8]) -> io::Result<PathBuf> {
    const MAX_TEMP_DLL_ATTEMPTS: u32 = 4096;
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let dir = std::path::absolute(std::env::temp_dir())?;
    for _ in 0..MAX_TEMP_DLL_ATTEMPTS {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("al-guest-tls-{}-{n}.dll", std::process::id()));
        match write_new(&path, image) {
            // Left behind by a crashed process that had the same id.
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err),
            Ok(()) => return Ok(path),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "exhausted unique temp DLL filename attempts",
    ))
}

fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = fs::File::create_new(path)?;
    file.write_all(bytes).inspect_err(|_| {
        let _ = fs::remove_file(path);
    })
}

/// One read/write section: TLS directory, index, base relocations, import table, then the
/// template. The unused import is required: Windows skips the TLS directory of a DLL that has no
/// import table. The zero fill is part of the template range because the loader only copies
/// `[Start, End)`.
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#optional-header-image-only
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#the-reloc-section-image-only
// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format#the-idata-section
fn build_tls_dll(plan: &StaticTlsPlan) -> Result<Vec<u8>, AlError> {
    let total_slot_bytes = plan.total_slot_bytes();
    if plan.template_data.len() > total_slot_bytes {
        return Err(AlError::invalid_input(
            "runtime::guest_tls",
            "guest static TLS template exceeds total slot bytes",
        ));
    }
    let template_end = TEMPLATE_RVA.checked_add(total_slot_bytes).ok_or_else(|| {
        AlError::invalid_input("runtime::guest_tls", "guest static TLS block size overflow")
    })?;
    let image_size = template_end
        .checked_next_multiple_of(0x1000)
        .and_then(|aligned| u32::try_from(aligned).ok())
        .filter(|&size| i32::try_from(size).is_ok())
        .ok_or_else(|| {
            AlError::invalid_input("runtime::guest_tls", "guest static TLS block exceeds 2 GiB")
        })?;
    let raw_size = (TEMPLATE_RVA - SECTION_RVA)
        .checked_add(plan.template_data.len())
        .and_then(|v| v.checked_next_multiple_of(FILE_ALIGN))
        .ok_or_else(|| {
            AlError::invalid_input("runtime::guest_tls", "guest static TLS raw size overflow")
        })?;
    let total_file_len = FILE_ALIGN.checked_add(raw_size).ok_or_else(|| {
        AlError::invalid_input("runtime::guest_tls", "guest static TLS file size overflow")
    })?;
    let mut img = vec![0u8; total_file_len];

    write_u16(&mut img, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut img, 0x3C, 0x40);
    write_u32(&mut img, 0x40, IMAGE_NT_SIGNATURE);
    write_u16(&mut img, 0x44, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut img, 0x46, 1); // NumberOfSections
    write_u16(&mut img, 0x54, 240); // SizeOfOptionalHeader
    write_u16(&mut img, 0x56, 0x2022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE | DLL

    let opt = 0x58;
    write_u16(&mut img, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u32(&mut img, opt + 8, raw_size as u32); // SizeOfInitializedData
    write_u64(&mut img, opt + 24, IMAGE_BASE);
    write_u32(&mut img, opt + 32, 0x1000); // SectionAlignment
    write_u32(&mut img, opt + 36, FILE_ALIGN as u32);
    write_u16(&mut img, opt + 40, 6); // MajorOperatingSystemVersion
    write_u16(&mut img, opt + 48, 6); // MajorSubsystemVersion
    write_u32(&mut img, opt + 56, image_size);
    write_u32(&mut img, opt + 60, FILE_ALIGN as u32); // SizeOfHeaders
    write_u16(&mut img, opt + 68, 2); // IMAGE_SUBSYSTEM_WINDOWS_GUI
    write_u16(
        &mut img,
        opt + 70,
        IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE | IMAGE_DLLCHARACTERISTICS_NX_COMPAT | 0x0020,
    );
    write_u32(&mut img, opt + 108, 16); // NumberOfRvaAndSizes
    for (dir, rva, size) in [
        (IMAGE_DIRECTORY_ENTRY_IMPORT, IMPORT_RVA, IMPORT_BYTES),
        (IMAGE_DIRECTORY_ENTRY_BASERELOC, RELOC_RVA, RELOC_BYTES),
        (IMAGE_DIRECTORY_ENTRY_TLS, SECTION_RVA, 40),
    ] {
        write_u32(&mut img, opt + 112 + dir * 8, rva as u32);
        write_u32(&mut img, opt + 116 + dir * 8, size as u32);
    }

    let sec = opt + 240;
    img[sec..sec + 4].copy_from_slice(b".tls");
    write_u32(&mut img, sec + 8, (template_end - SECTION_RVA) as u32);
    write_u32(&mut img, sec + 12, SECTION_RVA as u32);
    write_u32(&mut img, sec + 16, raw_size as u32);
    write_u32(&mut img, sec + 20, FILE_ALIGN as u32);
    write_u32(&mut img, sec + 36, 0xC000_0040); // INITIALIZED_DATA | MEM_READ | MEM_WRITE

    let off = |rva: usize| rva - SECTION_RVA + FILE_ALIGN;
    let tls = off(SECTION_RVA);
    write_u64(&mut img, tls, IMAGE_BASE + TEMPLATE_RVA as u64);
    write_u64(&mut img, tls + 8, IMAGE_BASE + template_end as u64);
    write_u64(&mut img, tls + 16, IMAGE_BASE + INDEX_RVA as u64);
    // Sanitize alignment bits (bits 20..23): max valid PE alignment is 8192 bytes (0x00E0_0000).
    let align_bits = (plan.directory.characteristics & 0x00F0_0000).min(0x00E0_0000);
    write_u32(&mut img, tls + 36, align_bits); // alignment

    write_u32(&mut img, off(INDEX_RVA), INDEX_UNASSIGNED);

    let reloc = off(RELOC_RVA);
    write_u32(&mut img, reloc, SECTION_RVA as u32);
    write_u32(&mut img, reloc + 4, RELOC_BYTES as u32);
    for (i, field) in [0u16, 8, 16].into_iter().enumerate() {
        write_u16(&mut img, reloc + 8 + i * 2, 0xA000 | field); // IMAGE_REL_BASED_DIR64
    }

    let import = off(IMPORT_RVA);
    write_u32(&mut img, import, LOOKUP_RVA as u32);
    write_u32(&mut img, import + 12, IMPORT_DLL_RVA as u32);
    write_u32(&mut img, import + 16, IAT_RVA as u32);
    write_u64(&mut img, off(LOOKUP_RVA), IMPORT_NAME_RVA as u64);
    write_u64(&mut img, off(IAT_RVA), IMPORT_NAME_RVA as u64);
    write_cstr(&mut img, off(IMPORT_NAME_RVA) + 2, "GetCurrentThreadId");
    write_cstr(&mut img, off(IMPORT_DLL_RVA), "KERNEL32.dll");

    let template = off(TEMPLATE_RVA);
    img[template..template + plan.template_data.len()].copy_from_slice(&plan.template_data);
    Ok(img)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use al_loader::ImageTlsDirectory64;
    use std::sync::mpsc;

    pub(crate) fn plan(template_data: Vec<u8>, zero_fill_bytes: u32) -> StaticTlsPlan {
        StaticTlsPlan {
            directory: ImageTlsDirectory64 {
                start_address_of_raw_data: 0,
                end_address_of_raw_data: 0,
                address_of_index: 0,
                address_of_callbacks: 0,
                size_of_zero_fill: zero_fill_bytes,
                characteristics: 0x0070_0000, // IMAGE_SCN_ALIGN_64BYTES
            },
            template_data,
            zero_fill_bytes,
            index_rva: None,
            callback_vas: Vec::new(),
            callback_rvas: Vec::new(),
        }
    }

    fn current_thread_block(index: u32) -> *mut u8 {
        unsafe {
            let slots: *const *mut u8;
            std::arch::asm!("mov {}, gs:[0x58]", out(reg) slots, options(nostack, readonly));
            *slots.add(index as usize)
        }
    }

    fn check_fresh_block(index: u32, template: &[u8], zero_fill: usize) {
        let block = current_thread_block(index);
        assert_eq!(block as usize % 64, 0, "guest alignment is honored");
        let bytes = unsafe { std::slice::from_raw_parts_mut(block, template.len() + zero_fill) };
        assert_eq!(&bytes[..template.len()], template);
        assert!(bytes[template.len()..].iter().all(|&b| b == 0));
        bytes.fill(0xEE); // must not be visible to any other thread
    }

    #[test]
    fn existing_and_new_threads_get_private_initialized_blocks() {
        let template: Vec<u8> = (1..=200).collect();
        let (tx, rx) = mpsc::channel::<u32>();
        let expected = template.clone();
        let existing = std::thread::spawn(move || {
            check_fresh_block(rx.recv().unwrap(), &expected, 9000);
        });
        let module = GuestTlsModule::load(&plan(template.clone(), 9000)).unwrap();
        let index = module.index();
        tx.send(index).unwrap();
        existing.join().unwrap();
        check_fresh_block(index, &template, 9000);
        std::thread::spawn(move || check_fresh_block(index, &template, 9000))
            .join()
            .unwrap();

        let path = module.path.clone();
        drop(module);
        assert!(!path.exists(), "helper DLL is deleted after unload");
    }

    #[test]
    fn empty_template_still_gets_an_index_and_oversized_one_is_rejected() {
        let a = GuestTlsModule::load(&plan(Vec::new(), 0)).unwrap();
        let b = GuestTlsModule::load(&plan(Vec::new(), 0)).unwrap();
        assert_ne!(a.index(), b.index());
        assert!(GuestTlsModule::load(&plan(Vec::new(), u32::MAX)).is_err());
    }

    #[test]
    fn build_tls_dll_sanitizes_reserved_alignment_and_rejects_overflow() {
        let mut p = plan(vec![1, 2, 3, 4], 16);
        p.directory.characteristics = 0xFFFF_FFFF; // reserved alignment 0xF + garbage bits
        let img = build_tls_dll(&p).expect("build_tls_dll sanitizes characteristics");
        let tls_off = FILE_ALIGN;
        let written_chars = u32::from_le_bytes(img[tls_off + 36..tls_off + 40].try_into().unwrap());
        assert_eq!(written_chars, 0x00E0_0000);

        let huge = plan(Vec::new(), u32::MAX);
        assert!(build_tls_dll(&huge).is_err());
    }
}
