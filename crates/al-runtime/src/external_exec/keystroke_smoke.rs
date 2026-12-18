//! Interactive test with one physical pad. Only the ignored test polls a device.
//! cargo test -p al-runtime --lib keystroke_smoke::linux_xinput_keystroke_live -- --ignored --nocapture

use super::{execute_external_pe64_bytes, tests::build_custom_pe64, ExternalExecConfig};
use crate::pe64_boot::{write_cstr, write_u32, X64Asm};

// Spec: https://learn.microsoft.com/en-us/windows/win32/debug/pe-format
// The PE builder reserves .data from 0x3100 onward for guest scratch space.
const EVENT: u32 = 0x3100;
const START: u32 = 0x3110;
const USER: u32 = 0x3118;
const SEEN: u32 = 0x311c;
const HELD: u32 = 0x311d;
const PRESSED: u32 = 0x3200;
const CATEGORY: u32 = 0x2400;
const FIXTURE: u32 = 0x2500;
const INDEX: u32 = 0x3300;

const POLL: u32 = 1;
const WAIT: u32 = 2;
const REPORT: u32 = 3;
const RELEASE: u32 = 4;
const REPEAT: u32 = 5;
const DONE: u32 = 6;
const TIMEOUT: u32 = 7;
const FAILED: u32 = 8;
const API_ERROR: u32 = 9;
const BAD_USER: u32 = 10;
const COMPLETE: u32 = 20;
const SKIP: u32 = 30;
const ACTIONS: [&str; 6] = [
    "A with repeat",
    "LT",
    "RT",
    "D-pad",
    "left stick",
    "right stick",
];

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/ns-xinput-xinput_keystroke
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/nf-xinput-xinputgetkeystroke
// Spec: https://learn.microsoft.com/en-us/cpp/build/x64-calling-convention
// Spec: https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html
fn smoke_pe(fixture: Option<&[(u16, u16)]>) -> Vec<u8> {
    let (mut image, slots) = build_custom_pe64(
        &[
            ("kernel32.dll", &["Sleep", "GetTickCount64"]),
            ("msvcrt.dll", &["printf"]),
            ("xinput1_4.dll", &["XInputGetKeystroke"]),
        ],
        None,
    );
    let slot = |dll: &str, name: &str| slots[&(dll.to_owned(), name.to_owned())];
    let printf = slot("msvcrt.dll", "printf");
    let ticks = slot("kernel32.dll", "GetTickCount64");
    let mut a = X64Asm::new(&mut image, 0x1000, 0x1000);
    let mut labels = std::collections::BTreeMap::new();
    let mut text = 0x2040;
    let mut say = |a: &mut X64Asm<'_>, msg: &str| {
        if fixture.is_some() {
            return; // Keep CI quiet. The replay still takes the same verdict branches.
        }
        a.emit_rip_disp32(&[0x48, 0x8d, 0x0d], text); // rcx = format
        text += write_cstr(a.buf, text as usize, msg) as u32;
        assert!(text <= CATEGORY);
        a.emit_rip_disp32(&[0xff, 0x15], printf);
    };

    // Index by VK - VK_PAD_A. Any one direction suffices for each stick or D-pad.
    let masks = &mut a.buf[CATEGORY as usize..FIXTURE as usize];
    masks[0] = 1; // A
    masks[6] = 2; // LT
    masks[7] = 4; // RT
    masks[0x10..=0x13].fill(8);
    masks[0x20..=0x27].fill(16);
    masks[0x30..=0x37].fill(32);
    a.buf[USER as usize] = 0xff;

    a.emit(&[0x48, 0x83, 0xec, 0x48]); // match the builder's unwind data
    say(&mut a, "READY (120 s): hold A for 2 s and release. Press and release each trigger and the D-pad. Tilt and center both sticks.\n");
    a.emit_rip_disp32(&[0xff, 0x15], ticks);
    a.emit_rip_disp32(&[0x48, 0x89, 0x05], START);
    labels.insert(POLL, a.cur_rva());
    if let Some(events) = fixture {
        // Exercise the same PE verdict logic in CI without calling any input API.
        assert!(events.len() <= (0x3000 - FIXTURE) as usize / 8);
        for (pair, &(vk, flags)) in a.buf[FIXTURE as usize..].chunks_exact_mut(8).zip(events) {
            pair[..2].copy_from_slice(&vk.to_le_bytes());
            pair[4..6].copy_from_slice(&flags.to_le_bytes());
        }
        a.emit_rip_disp32(&[0x8b, 0x05], INDEX);
        a.emit(&[0x3d]); // cmp eax, event count
        a.emit(&(events.len() as u32).to_le_bytes());
        a.jcc_fail(0x83, WAIT);
        a.emit_rip_disp32(&[0xff, 0x05], INDEX);
        a.emit_rip_disp32(&[0x48, 0x8d, 0x0d], FIXTURE);
        a.emit(&[0x48, 0x8b, 0x04, 0xc1]); // mov rax, [rcx + rax * 8]
        a.emit_rip_disp32(&[0x48, 0x89, 0x05], EVENT);
    } else {
        a.emit_rip_disp32(&[0xff, 0x15], ticks);
        a.emit_rip_disp32(&[0x48, 0x2b, 0x05], START);
        a.emit(&[0x48, 0x3d]);
        a.emit(&120_000u32.to_le_bytes());
        a.jcc_fail(0x83, TIMEOUT);
        a.emit(&[0xb9, 0xff, 0, 0, 0, 0x31, 0xd2]); // XUSER_INDEX_ANY, reserved = 0
        a.emit_rip_disp32(&[0x4c, 0x8d, 0x05], EVENT); // r8 = &keystroke
        a.emit_rip_disp32(&[0xff, 0x15], slot("xinput1_4.dll", "XInputGetKeystroke"));
        a.emit(&[0x3d]);
        a.emit(&4306u32.to_le_bytes()); // ERROR_EMPTY, not proof of a physical pad
        a.jcc_fail(0x84, WAIT);
        a.emit(&[0x85, 0xc0]);
        a.jcc_fail(0x85, API_ERROR);
    }

    a.emit_rip_disp32(&[0x0f, 0xb6, 0x15], EVENT + 6); // edx = UserIndex
    a.emit(&[0x83, 0xfa, 4]);
    a.jcc_fail(0x83, BAD_USER);
    a.emit_rip_disp32(&[0x3a, 0x15], USER);
    a.jcc_fail(0x84, REPORT);
    a.emit_rip_disp32(&[0x0f, 0xb6, 0x05], USER);
    a.emit(&[0x3c, 0xff]); // only accept events from one pad
    a.jcc_fail(0x85, BAD_USER);
    a.emit_rip_disp32(&[0x88, 0x15], USER);
    say(&mut a, "CONNECTED user=%u (first event)\n");

    labels.insert(REPORT, a.cur_rva());
    a.emit_rip_disp32(&[0x0f, 0xb6, 0x15], USER);
    a.emit_rip_disp32(&[0x44, 0x0f, 0xb7, 0x05], EVENT);
    a.emit_rip_disp32(&[0x44, 0x0f, 0xb7, 0x0d], EVENT + 4);
    say(&mut a, "user=%u vk=0x%x flags=0x%x\n");
    a.emit_rip_disp32(&[0x8b, 0x05], EVENT); // VK and Unicode (must be zero)
    a.emit(&[0x2d, 0, 0x58, 0, 0, 0x83, 0xf8, 0x37]);
    a.jcc_fail(0x87, FAILED); // unsigned bounds before indexing
    a.emit(&[0xa8, 0x08]); // test al, 8: each VK_PAD bank has only eight codes
    a.jcc_fail(0x85, FAILED);
    a.emit_rip_disp32(&[0x48, 0x8d, 0x15], PRESSED); // rdx = pressed state per VK
    a.emit_rip_disp32(&[0x0f, 0xb7, 0x0d], EVENT + 4); // ecx = flags
    a.emit(&[0x83, 0xf9, 2]);
    a.jcc_fail(0x84, RELEASE);
    a.emit(&[0x83, 0xf9, 5]);
    a.jcc_fail(0x84, REPEAT);
    a.emit(&[0x83, 0xf9, 1]);
    a.jcc_fail(0x85, FAILED);
    a.emit(&[0x80, 0x3c, 0x02, 0]); // cmp byte ptr [rdx + rax], 0
    a.jcc_fail(0x85, FAILED); // duplicate down
    a.emit(&[0x88, 0x0c, 0x02]); // pressed[vk] = DOWN
    a.emit_rip_disp32(&[0xfe, 0x05], HELD); // inc byte ptr [held]
    a.emit_rip_disp32(&[0xe9], labels[&POLL]);

    labels.insert(REPEAT, a.cur_rva());
    a.emit(&[0x80, 0x3c, 0x02, 0]);
    a.jcc_fail(0x84, FAILED); // repeat without down
    a.emit(&[0x88, 0x0c, 0x02]); // pressed[vk] = DOWN | REPEAT
    a.emit_rip_disp32(&[0xe9], labels[&POLL]);

    labels.insert(RELEASE, a.cur_rva());
    a.emit(&[0x31, 0xc9, 0x86, 0x0c, 0x02]); // cl = pressed[vk], clear it
    a.emit(&[0x84, 0xc9]);
    a.jcc_fail(0x84, FAILED); // up without down
    a.emit_rip_disp32(&[0xfe, 0x0d], HELD); // dec byte ptr [held]
    a.emit(&[0x01, 0xc1, 0x83, 0xf9, 1]); // VK index + flags == 1 only for A without repeat
    a.jcc_fail(0x84, POLL);
    a.emit_rip_disp32(&[0x48, 0x8d, 0x15], CATEGORY);
    a.emit(&[0x8a, 0x0c, 0x02]); // cl = category[vk]
    a.emit_rip_disp32(&[0x84, 0x0d], SEEN); // test [seen], cl
    a.jcc_fail(0x85, POLL); // only acknowledge the first completion
    a.emit_rip_disp32(&[0x08, 0x0d], SEEN); // completed |= category
    for i in 0..ACTIONS.len() {
        a.emit(&[0x80, 0xf9, 1 << i]); // cmp cl, mask
        a.jcc_fail(0x84, COMPLETE + i as u32);
    }
    a.emit_rip_disp32(&[0xe9], labels[&POLL]);
    for (i, name) in ACTIONS.iter().enumerate() {
        labels.insert(COMPLETE + i as u32, a.cur_rva());
        say(&mut a, &format!("OK {name}\n"));
        a.emit_rip_disp32(&[0xe9], labels[&POLL]);
    }

    labels.insert(WAIT, a.cur_rva());
    // A stick rotation can queue UP then DOWN. Drain the queue and wait for neutral.
    a.emit_rip_disp32(&[0x0f, 0xb7, 0x05], SEEN); // low byte = seen, high byte = held
    a.emit(&[0x83, 0xf8, 0x3f]);
    a.jcc_fail(0x84, DONE);
    if fixture.is_none() {
        a.emit(&[0xb9, 20, 0, 0, 0]);
        a.emit_rip_disp32(&[0xff, 0x15], slot("kernel32.dll", "Sleep"));
        a.emit_rip_disp32(&[0xe9], labels[&POLL]);
    }
    let exit = |a: &mut X64Asm<'_>, code| {
        a.emit(&[0xb8, code, 0, 0, 0, 0x48, 0x83, 0xc4, 0x48, 0xc3]);
    };
    labels.insert(TIMEOUT, a.cur_rva());
    a.emit_rip_disp32(&[0x0f, 0xb6, 0x15], HELD);
    say(&mut a, "TIMEOUT. Controls still held: %u\n");
    for (i, name) in ACTIONS.iter().enumerate() {
        a.emit_rip_disp32(&[0x8a, 0x05], SEEN);
        a.emit(&[0xa8, 1 << i]); // test al, mask
        a.jcc_fail(0x85, SKIP + i as u32);
        say(&mut a, &format!("Missing {name}\n"));
        labels.insert(SKIP + i as u32, a.cur_rva());
    }
    exit(&mut a, 1);
    labels.insert(DONE, a.cur_rva());
    say(
        &mut a,
        "PASS: A with repeat, LT, RT, D-pad and both sticks.\n",
    );
    exit(&mut a, 0);
    labels.insert(API_ERROR, a.cur_rva());
    a.emit(&[0x89, 0xc2]); // edx = return code
    say(&mut a, "FAIL: XInputGetKeystroke returned %u\n");
    exit(&mut a, 2);
    labels.insert(BAD_USER, a.cur_rva());
    a.emit_rip_disp32(&[0x44, 0x0f, 0xb6, 0x05], USER);
    say(
        &mut a,
        "FAIL: user=%u first=%u (255 means no prior event)\n",
    );
    exit(&mut a, 2);
    labels.insert(FAILED, a.cur_rva());
    a.emit_rip_disp32(&[0x0f, 0xb7, 0x15], EVENT);
    a.emit_rip_disp32(&[0x44, 0x0f, 0xb7, 0x05], EVENT + 4);
    say(&mut a, "FAIL: invalid transition vk=0x%x flags=0x%x\n");
    exit(&mut a, 2);
    for (offset, label) in std::mem::take(&mut a.fail_jumps) {
        a.patch_rel32(offset, labels[&label]);
    }
    let end = a.cur_rva();
    assert!(end <= 0x2000);
    write_u32(&mut image, 0x5004, end);
    image
}

fn run(fixture: Option<&[(u16, u16)]>) -> u32 {
    let cfg = ExternalExecConfig {
        live_gpu: false,
        ..ExternalExecConfig::default()
    };
    let name = "keystroke-smoke.exe";
    let report = execute_external_pe64_bytes(&smoke_pe(fixture), name, name, &cfg).unwrap();
    assert!(report.native_executed);
    assert_eq!(report.exit_intercepted_via, "EntryReturn");
    assert_eq!(report.rows_lost, 0);
    report.guest_exit_code
}

#[test]
#[ignore = "requires one physical Linux gamepad and manual input for up to 120 seconds"]
fn linux_xinput_keystroke_live() {
    assert_eq!(run(None), 0);
}

#[test]
fn live_guest_imports_resolve_without_execution() {
    let report =
        super::inspect_external_pe64_bytes(&smoke_pe(None), "keystroke-smoke.exe", false).unwrap();
    assert_eq!(report.total_imports, 4);
    assert_eq!(report.linux_hle_handled_imports, report.total_imports);
}

#[test]
fn smoke_verdict_requires_matching_releases_and_a_repeat() {
    let mut events = Vec::new();
    for vk in [0x5806, 0x5837, 0x5812, 0x5807, 0x5821, 0x5800] {
        events.extend([(vk, 1), (vk, 2)]);
    }
    assert_eq!(run(Some(&events)), 1); // A without repeat
    events.insert(events.len() - 1, (0x5800, 5));
    assert_eq!(run(Some(&events)), 0);
    let mut invalid = events.clone();
    invalid.extend([(0x5808, 1), (0x5808, 2)]);
    assert_eq!(run(Some(&invalid)), 2);
    events.push((0x5827, 1)); // still off center
    assert_eq!(run(Some(&events)), 1);
    events[1].0 = 0x5807; // LT down followed by RT up
    assert_eq!(run(Some(&events)), 2);
}
