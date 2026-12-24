//! Win64 `.pdata` `RUNTIME_FUNCTION` dynamic SEH unwind table registration.
//!
//! - On Windows `x86_64`, registers mapped `W^X` function tables with the OS
//!   unwinder via `RtlAddFunctionTable` and unregisters them cleanly on `Drop`
//!   via `RtlDeleteFunctionTable`.
//! - On Linux and non-Windows targets, maintains the sorted cross-platform
//!   `SehUnwindTable` registry for deterministic `.pdata` lookup and testing.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtladdfunctiontable
// Spec: https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64

use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use al_loader::RuntimeFunction;
use std::collections::BTreeMap;

/// Exact 12-byte Windows x64 `IMAGE_RUNTIME_FUNCTION_ENTRY` layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeFunctionEntry {
    pub begin_address: u32,
    pub end_address: u32,
    pub unwind_info_address: u32,
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod os_seh {
    use super::RuntimeFunctionEntry;
    use std::ffi::c_void;
    use std::ptr;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn RtlAddFunctionTable(
            function_table: *mut RuntimeFunctionEntry,
            entry_count: u32,
            base_address: u64,
        ) -> u8;
        fn RtlDeleteFunctionTable(function_table: *mut RuntimeFunctionEntry) -> u8;
        fn RtlLookupFunctionEntry(
            control_pc: u64,
            image_base: *mut u64,
            history_table: *mut c_void,
        ) -> *const RuntimeFunctionEntry;
    }

    pub unsafe fn add_table(entries: &mut [RuntimeFunctionEntry], base_address: u64) -> bool {
        if entries.is_empty() {
            return true;
        }
        let Ok(count) = u32::try_from(entries.len()) else {
            return false;
        };
        RtlAddFunctionTable(entries.as_mut_ptr(), count, base_address) != 0
    }

    pub unsafe fn delete_table(entries: &mut [RuntimeFunctionEntry]) -> bool {
        if entries.is_empty() {
            return true;
        }
        RtlDeleteFunctionTable(entries.as_mut_ptr()) != 0
    }

    pub unsafe fn lookup_entry(pc: u64) -> Option<(u64, RuntimeFunctionEntry)> {
        let mut image_base: u64 = 0;
        let ptr = RtlLookupFunctionEntry(pc, &mut image_base, ptr::null_mut());
        if ptr.is_null() {
            None
        } else {
            Some((image_base, *ptr))
        }
    }
}

/// Sanity cap on `.pdata` `RUNTIME_FUNCTION` entries registered in one [`SehUnwindTable`].
pub const MAX_SEH_TABLE_ENTRIES: usize = 4_000_000;

/// Registered `.pdata` SEH unwind table tied to a mapped PE64 image's lifetime.
pub struct SehUnwindTable {
    base_address: u64,
    entries: Box<[RuntimeFunctionEntry]>,
    os_registered: bool,
}

impl SehUnwindTable {
    /// Sorts and registers `.pdata` `RUNTIME_FUNCTION` entries for `base_address`.
    pub fn register(
        base_address: u64,
        pdata_entries: &[RuntimeFunction],
        recorder: Option<&FlightRecorder>,
    ) -> Result<Self, AlError> {
        let mut entries_vec: Vec<RuntimeFunctionEntry> = pdata_entries
            .iter()
            .filter(|rf| {
                rf.begin_rva < rf.end_rva
                    && base_address.checked_add(u64::from(rf.end_rva)).is_some()
                    && base_address
                        .checked_add(u64::from(rf.unwind_info_rva & !1))
                        .is_some()
            })
            .take(MAX_SEH_TABLE_ENTRIES)
            .map(|rf| RuntimeFunctionEntry {
                begin_address: rf.begin_rva,
                end_address: rf.end_rva,
                unwind_info_address: rf.unwind_info_rva,
            })
            .collect();
        // RtlAddFunctionTable requires entries sorted by BeginAddress ascending.
        // Ordering by (begin_address, end_address) ensures wider duplicate-begin ranges
        // are not shadowed by narrower entries in partition_point lookup.
        entries_vec.sort_by_key(|e| (e.begin_address, e.end_address, e.unwind_info_address));
        entries_vec.dedup();
        let mut entries = entries_vec.into_boxed_slice();

        let os_registered = {
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            {
                if entries.is_empty() {
                    false
                } else {
                    let ok = unsafe { os_seh::add_table(&mut entries, base_address) };
                    if !ok {
                        return Err(AlError::new(
                            ErrorKind::BackendFailure,
                            "runtime::seh",
                            format!(
                                "RtlAddFunctionTable failed for {} entries at 0x{base_address:016x}",
                                entries.len()
                            ),
                        ));
                    }
                    true
                }
            }
            #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
            {
                let _ = &mut entries;
                let _ = ErrorKind::BackendFailure;
                false
            }
        };

        if let Some(rec) = recorder {
            let mut fields = BTreeMap::new();
            fields.insert(
                "unwind_entry_count".to_owned(),
                TelemetryValue::U64(entries.len() as u64),
            );
            fields.insert("base_address".to_owned(), TelemetryValue::U64(base_address));
            fields.insert(
                "os_registered".to_owned(),
                TelemetryValue::Bool(os_registered),
            );
            rec.emit_event(
                SubsystemDomain::Loader,
                "runtime.seh_register",
                None,
                format!(
                    "Registered {} .pdata SEH unwind entries at 0x{base_address:016x} (os_registered={os_registered})",
                    entries.len()
                ),
                fields,
            );
        }

        Ok(Self {
            base_address,
            entries,
            os_registered,
        })
    }

    /// Number of registered `.pdata` `RUNTIME_FUNCTION` entries.
    #[must_use]
    pub fn unwind_entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if registered with the Windows x64 OS dynamic function table (`RtlAddFunctionTable`).
    #[must_use]
    pub const fn is_os_registered(&self) -> bool {
        self.os_registered
    }

    /// Performs a cross-platform binary-search lookup in the sorted `.pdata` table for host `pc`.
    #[must_use]
    pub fn lookup_function_entry(&self, pc: u64) -> Option<RuntimeFunctionEntry> {
        let rva_u64 = pc.checked_sub(self.base_address)?;
        let rva = u32::try_from(rva_u64).ok()?;
        let idx = self.entries.partition_point(|e| e.begin_address <= rva);
        let candidate = idx.checked_sub(1).and_then(|i| self.entries.get(i))?;
        if rva >= candidate.begin_address && rva < candidate.end_address {
            Some(*candidate)
        } else {
            None
        }
    }

    /// Queries the live OS unwinder (`RtlLookupFunctionEntry` on Windows x64, or local table elsewhere).
    #[must_use]
    pub fn lookup_os_function_entry(&self, pc: u64) -> Option<(u64, RuntimeFunctionEntry)> {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            unsafe { os_seh::lookup_entry(pc) }
        }
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
        {
            self.lookup_function_entry(pc)
                .map(|entry| (self.base_address, entry))
        }
    }
}

impl Drop for SehUnwindTable {
    fn drop(&mut self) {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        if self.os_registered && !self.entries.is_empty() {
            unsafe {
                let _ = os_seh::delete_table(&mut self.entries);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seh_table_sorts_looks_up_and_drops_cleanly() {
        let base = 0x0000_0200_0000_0000u64;
        let funcs = vec![
            RuntimeFunction {
                begin_rva: 0x1100,
                end_rva: 0x1140,
                unwind_info_rva: 0x2200,
            },
            RuntimeFunction {
                begin_rva: 0x1000,
                end_rva: 0x1050,
                unwind_info_rva: 0x21A0,
            },
        ];
        let table = SehUnwindTable::register(base, &funcs, None).unwrap();
        assert_eq!(table.unwind_entry_count(), 2);
        let hit = table.lookup_function_entry(base + 0x1010).unwrap();
        assert_eq!(hit.begin_address, 0x1000);
        assert_eq!(hit.end_address, 0x1050);
        assert!(table.lookup_function_entry(base + 0x1050).is_none());

        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            assert!(table.is_os_registered());
            let (os_base, os_hit) = table.lookup_os_function_entry(base + 0x1010).unwrap();
            assert_eq!(os_base, base);
            assert_eq!(os_hit, hit);
        }
    }
}
