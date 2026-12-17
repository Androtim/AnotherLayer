//! Manual Linux smoke test. Building or inspecting this PE never executes it.
//! Use one freshly identified physical pad. The virtual slot can also return
//! success and advertise both motors, so always check host logs and feel.

use super::{inspect_external_pe64_bytes, tests::build_custom_pe64};
use crate::pe64_boot::{write_cstr, write_u32, X64Asm};
use std::collections::BTreeMap;

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/ns-xinput-xinput_vibration
const LEFT: u32 = 0x4000;
const RIGHT: u32 = LEFT << 16;
const BOTH: u32 = LEFT | RIGHT;

// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format
// Scratch in the builder's writable .data section, beyond its TLS fixtures.
const STATE: u32 = 0x3100;
const CAPS: u32 = 0x3120;
const START: u32 = 0x3150;
const WRITTEN: u32 = 0x3160;

const FAILED: u32 = 1;
const USAGE: u32 = 2;
const UNAVAILABLE: u32 = 3;
const UNVERIFIED: u32 = 4;
const OUTPUT_ERROR: u32 = 5;
// Internal branch labels. All missed observations return UNVERIFIED.
const NO_RECONNECT: u32 = 6;
const NO_PRESS: u32 = 7;
const NO_TILT: u32 = 8;
const NOT_RELEASED: u32 = 9;
const NOT_CENTERED: u32 = 10;

struct Guest<'a> {
    asm: X64Asm<'a>,
    imports: BTreeMap<String, u32>,
    strings: u32,
}

// Spec: https://learn.microsoft.com/en-us/cpp/build/x64-calling-convention
// Spec: https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html
impl Guest<'_> {
    fn call(&mut self, symbol: &str) {
        self.asm
            .emit_rip_disp32(&[0xff, 0x15], self.imports[symbol]);
    }

    fn arg(&mut self, value: u32) {
        self.asm.emit(&[0xb9]); // mov ecx, imm32
        self.asm.emit(&value.to_le_bytes());
    }

    fn string(&mut self, message: &str) -> u32 {
        let at = self.strings;
        self.strings += write_cstr(self.asm.buf, at as usize, message) as u32;
        assert!(self.strings <= 0x3000);
        at
    }

    fn say(&mut self, message: &str) {
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-writefile
        let text = self.string(&format!("{message}\n"));
        self.arg(-11i32 as u32); // STD_OUTPUT_HANDLE
        self.call("GetStdHandle");
        self.asm.emit(&[0x48, 0x89, 0xc1]); // rcx = handle
        self.asm.emit_rip_disp32(&[0x48, 0x8d, 0x15], text);
        self.asm.emit(&[0x41, 0xb8]); // r8d = length
        self.asm.emit(&(message.len() as u32 + 1).to_le_bytes());
        self.asm.emit_rip_disp32(&[0x4c, 0x8d, 0x0d], WRITTEN);
        self.asm.emit(&[0x48, 0xc7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // no OVERLAPPED
        self.call("WriteFile");
        self.asm.emit(&[0x85, 0xc0]);
        self.asm.jcc_fail(0x84, OUTPUT_ERROR);
        self.asm.emit_rip_disp32(&[0x8b, 0x05], WRITTEN);
        self.asm.emit(&[0x3d]);
        self.asm.emit(&(message.len() as u32 + 1).to_le_bytes());
        self.asm.jcc_fail(0x85, OUTPUT_ERROR);
    }

    fn sleep(&mut self, ms: u32) {
        self.arg(ms);
        self.call("Sleep");
    }

    fn exit(&mut self, code: u32) {
        self.arg(code);
        self.call("ExitProcess");
        self.asm.emit(&[0x0f, 0x0b]); // unreachable
    }

    fn check(&mut self) {
        self.asm.emit(&[0x85, 0xc0]);
        self.asm.jcc_fail(0x85, FAILED);
    }

    fn set_state(&mut self, value: u32) {
        self.arg(0);
        self.asm.emit(&[0xc7, 0x44, 0x24, 0x28]); // vibration at rsp + 40
        self.asm.emit(&value.to_le_bytes());
        self.asm.emit(&[0x48, 0x8d, 0x54, 0x24, 0x28]);
        self.call("XInputSetState");
    }

    fn motors(&mut self, value: u32) {
        self.set_state(value);
        self.check();
    }

    fn capabilities(&mut self) {
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/ns-xinput-xinput_capabilities
        self.arg(0);
        self.asm.emit(&[0x31, 0xd2]); // flags = 0
        self.asm.emit_rip_disp32(&[0x4c, 0x8d, 0x05], CAPS);
        self.call("XInputGetCapabilities");
        self.check();
        self.asm.emit_rip_disp32(&[0x8b, 0x05], CAPS + 16);
        self.asm.emit(&[0x83, 0xf8, 0xff]); // both WORDs must be 0xffff
        self.asm.jcc_fail(0x85, UNAVAILABLE);
    }

    fn state(&mut self) {
        self.arg(0);
        self.asm.emit_rip_disp32(&[0x48, 0x8d, 0x15], STATE);
        self.call("XInputGetState");
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/ns-xinput-xinput_state
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/ns-xinput-xinput_gamepad
    // Require A and a definite tilt. Ignore unrelated buttons and stick drift.
    fn sample(&mut self, held: bool) {
        self.state();
        self.check();
        self.asm.emit_rip_disp32(&[0x0f, 0xb7, 0x05], STATE + 4);
        self.asm.emit(&[0xa9]); // test eax, XINPUT_GAMEPAD_A
        self.asm
            .emit(&u32::from(al_hle::XINPUT_GAMEPAD_A).to_le_bytes());
        if held {
            self.asm.jcc_fail(0x84, NO_PRESS);
        } else {
            self.asm.jcc_fail(0x85, NOT_RELEASED);
        }

        // Signed 16-bit axes. Their squared radius fits an unsigned DWORD.
        self.asm.emit_rip_disp32(&[0x0f, 0xbf, 0x05], STATE + 8); // movsx eax, LX
        self.asm.emit_rip_disp32(&[0x0f, 0xbf, 0x0d], STATE + 10); // movsx ecx, LY
        self.asm.emit(&[0x0f, 0xaf, 0xc0, 0x0f, 0xaf, 0xc9]); // square both
        self.asm.emit(&[0x01, 0xc8, 0x3d]); // add eax, ecx / cmp eax, radius²
        let radius = i32::from(al_hle::XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE);
        self.asm.emit(&(radius * radius).to_le_bytes());
        if held {
            self.asm.jcc_fail(0x86, NO_TILT); // jbe
        } else {
            self.asm.jcc_fail(0x87, NOT_CENTERED); // ja
        }
    }

    fn hold(&mut self) {
        self.say("hold: both at 25% for 3 s without polling, then stop.");
        self.motors(BOTH);
        self.sleep(3000);
        self.motors(0);
        self.capabilities();
        self.sleep(500);
        self.say("hold: left for 750 ms, disable for 1 s. Expect silence while disabled.");
        self.motors(LEFT);
        self.sleep(750);
        self.arg(0);
        self.call("XInputEnable");
        self.motors(RIGHT);
        self.sleep(1000);
        self.say("hold: enabling now. Expect only the right motor for 750 ms.");
        self.arg(1);
        self.call("XInputEnable");
        self.sleep(750);
        self.motors(0);
        self.say("hold: release all controls for 2 s for the baseline.");
        self.sleep(2000);
        self.sample(false);
        self.say("hold: press and hold A and tilt the left stick NOW. Keep holding through 6 s of silence and the next pulse.");
        self.sleep(6000);
        self.say("hold: both at 25% for 2 s now. Keep holding A and the left stick until stop.");
        self.motors(BOTH);
        self.sleep(2000);
        self.sample(true);
        self.motors(0);
        self.say("hold: release A and center the left stick NOW. Sampling again in 6 s.");
        self.sleep(6000);
        self.sample(false);
        self.say("hold: API calls succeeded and inputs changed. Confirm pulses and stops by feel.");
        self.exit(0);
    }

    fn exit_running(&mut self) {
        self.capabilities();
        self.say(
            "exit: both at 25%. Guest exits during vibration in 750 ms. Check immediate stop.",
        );
        self.motors(BOTH);
        self.sleep(750);
        self.exit(0);
    }

    // Poll until the expected transition or a monotonic timeout. Limit the
    // number of sleeps as well, even if a guest clock were to stall.
    fn wait_for_connection(&mut self, connected: bool, ms: u32) {
        self.call("GetTickCount64");
        self.asm.emit_rip_disp32(&[0x48, 0x89, 0x05], START);
        self.asm.emit(&[0xc7, 0x44, 0x24, 0x30]); // countdown at rsp + 48
        self.asm.emit(&(ms / 50 + 1).to_le_bytes());
        let again = self.asm.cur_rva();
        self.sleep(50);
        self.state();
        self.asm.emit(&[0x3d]); // cmp eax, ERROR_DEVICE_NOT_CONNECTED
        self.asm.emit(&1167u32.to_le_bytes());
        self.asm.emit(&[0x0f, 0x84]);
        let disconnected = self.asm.cursor;
        self.asm.emit(&[0; 4]);
        self.check();
        let mut done = disconnected;
        if connected {
            self.asm.emit(&[0xe9]);
            done = self.asm.cursor;
            self.asm.emit(&[0; 4]);
            self.asm.patch_rel32(disconnected, self.asm.cur_rva());
        }
        self.call("GetTickCount64");
        self.asm.emit_rip_disp32(&[0x48, 0x2b, 0x05], START);
        self.asm.emit(&[0x48, 0x3d]);
        self.asm.emit(&ms.to_le_bytes());
        let timeout = if connected { NO_RECONNECT } else { UNVERIFIED };
        self.asm.jcc_fail(0x83, timeout); // elapsed >= ms
        self.asm.emit(&[0xff, 0x4c, 0x24, 0x30]);
        self.asm.jcc_fail(0x84, timeout);
        self.asm.emit_rip_disp32(&[0xe9], again);
        self.asm.patch_rel32(done, self.asm.cur_rva());
    }

    fn unplug(&mut self) {
        self.capabilities();
        self.say(
            "unplug: both at 25%. Disconnect now during vibration (5 s). Wait for the prompt.",
        );
        self.motors(BOTH);
        self.wait_for_connection(false, 5000);
        self.say("unplug: reconnect now (30 s). Leave controls centered. Pad must stay silent.");
        self.wait_for_connection(true, 30000);
        self.capabilities();
        self.sample(false);
        self.say(
            "unplug: press and hold A and tilt the left stick NOW. Keep holding for 6 s. The pad must stay silent.",
        );
        self.sleep(6000);
        self.sample(true);
        self.say("unplug: inputs changed. New command now, both at 25% for 250 ms, then stop.");
        self.motors(BOTH);
        self.sleep(250);
        self.motors(0);
        self.say(
            "unplug: API calls succeeded. Confirm silence before the new command and after stop.",
        );
        self.exit(0);
    }
}

fn smoke_pe() -> Vec<u8> {
    let (mut image, slots) = build_custom_pe64(
        &[
            (
                "kernel32.dll",
                &[
                    "Sleep",
                    "ExitProcess",
                    "GetTickCount64",
                    "GetStdHandle",
                    "WriteFile",
                ],
            ),
            ("msvcrt.dll", &["__p___argc", "__p___argv", "strcmp"]),
            (
                "xinput1_4.dll",
                &[
                    "XInputSetState",
                    "XInputGetState",
                    "XInputGetCapabilities",
                    "XInputEnable",
                ],
            ),
        ],
        None,
    );
    let mut guest = Guest {
        asm: X64Asm::new(&mut image, 0x1000, 0x1000),
        imports: slots
            .into_iter()
            .map(|((_, name), rva)| (name, rva))
            .collect(),
        strings: 0x2100,
    };
    // SAFETY: Match the builder's 72-byte unwind allocation, leaving the
    // shadow area and fifth argument free. Touch only volatile registers.
    guest.asm.emit(&[0x48, 0x83, 0xec, 0x48]);
    guest.call("__p___argc");
    guest.asm.emit(&[0x83, 0x38, 2]); // exactly one argument
    guest.asm.jcc_fail(0x85, USAGE);
    for mode in ["hold", "exit", "unplug"] {
        let name = guest.string(mode);
        guest.call("__p___argv");
        guest.asm.emit(&[0x48, 0x8b, 0x00, 0x48, 0x8b, 0x48, 8]); // rcx = argv[1]
        guest.asm.emit_rip_disp32(&[0x48, 0x8d, 0x15], name);
        guest.call("strcmp");
        guest.asm.emit(&[0x85, 0xc0, 0x0f, 0x85]); // jne next
        let next = guest.asm.cursor;
        guest.asm.emit(&[0; 4]);
        match mode {
            "hold" => guest.hold(),
            "exit" => guest.exit_running(),
            _ => guest.unplug(),
        }
        guest.asm.patch_rel32(next, guest.asm.cur_rva());
    }
    let mut exits = BTreeMap::new();
    for (code, message) in [
        (
            USAGE,
            "Use --guest-args hold, exit or unplug with one verified physical pad.",
        ),
        (
            UNVERIFIED,
            "Unverified: no disconnect detected within 5 s.",
        ),
        (NO_RECONNECT, "Unverified: did not reconnect within 30 s."),
        (NO_PRESS, "Unverified: A was not pressed at the sample. Release all controls."),
        (NO_TILT, "Unverified: left stick stayed inside the dead zone at the sample. Release all controls."),
        (NOT_RELEASED, "Unverified: A was pressed during the neutral sample."),
        (NOT_CENTERED, "Unverified: left stick was outside the dead zone during the neutral sample."),
        (
            UNAVAILABLE,
            "Unavailable: slot 0 does not advertise both motors.",
        ),
        (
            FAILED,
            "Failed: XInput call failed. Check host logs and confirm the pad stopped.",
        ),
    ] {
        exits.insert(code, guest.asm.cur_rva());
        if matches!(code, UNVERIFIED | NO_PRESS | NO_TILT) {
            guest.motors(0);
        } else if code == FAILED {
            // Try to stop before printing, even if a read failed mid-pulse.
            // A disconnected device can reject this too. Don't loop on failure.
            guest.set_state(0);
        }
        guest.say(message);
        guest.exit(if code >= NO_RECONNECT {
            UNVERIFIED
        } else {
            code
        });
    }
    exits.insert(OUTPUT_ERROR, guest.asm.cur_rva());
    guest.exit(OUTPUT_ERROR);
    for (offset, code) in std::mem::take(&mut guest.asm.fail_jumps) {
        guest.asm.patch_rel32(offset, exits[&code]);
    }
    let end = guest.asm.cur_rva();
    assert!(end <= 0x2000);
    write_u32(&mut image, 0x5004, end); // .pdata EndAddress
    image
}

#[test]
fn smoke_pe_imports_resolve_on_linux() {
    let image = smoke_pe();
    let report = inspect_external_pe64_bytes(&image, "rumble-smoke.exe", false).unwrap();
    assert_eq!(report.total_imports, 12);
    assert_eq!(
        report.linux_unresolved_imports, 0,
        "{:?}",
        report.linux_unresolved_symbols
    );
    assert_eq!(report.linux_hle_handled_imports, report.total_imports);
}

#[test]
#[ignore = "writes the manual rumble guest to workspace target/"]
fn generate_rumble_smoke() {
    let target = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
    std::fs::create_dir_all(&target).unwrap();
    std::fs::write(target.join("rumble-smoke.exe"), smoke_pe()).unwrap();
}

// Read back the generated code without mapping it executable. Walk the
// argument rejection branches just as a missing or unknown mode would.
#[test]
fn smoke_pe_rejects_bad_arguments_before_any_xinput_call() {
    let image = smoke_pe();
    let target = |at: usize| {
        let disp = i32::from_le_bytes(image[at..at + 4].try_into().unwrap());
        (at + 4).checked_add_signed(disp as isize).unwrap()
    };
    let call = |at: usize, symbol: &str| {
        assert_eq!(&image[at..at + 2], &[0xff, 0x15]);
        let slot = target(at + 2);
        let hint = u64::from_le_bytes(image[slot..slot + 8].try_into().unwrap()) as usize;
        assert_eq!(
            std::ffi::CStr::from_bytes_until_nul(&image[hint + 2..])
                .unwrap()
                .to_bytes(),
            symbol.as_bytes()
        );
    };
    call(0x1004, "__p___argc");
    assert_eq!(&image[0x100a..0x100f], &[0x83, 0x38, 2, 0x0f, 0x85]);
    let usage = target(0x100f);
    let mut at = 0x1013;
    for name in ["hold\0", "exit\0", "unplug\0"] {
        call(at, "__p___argv");
        let text = target(at + 16);
        assert_eq!(&image[text..text + name.len()], name.as_bytes());
        call(at + 20, "strcmp");
        assert_eq!(&image[at + 26..at + 30], &[0x85, 0xc0, 0x0f, 0x85]);
        at = target(at + 30);
        call(at - 8, "ExitProcess");
    }
    assert_eq!(at, usage);
    call(usage + 5, "GetStdHandle");
}
