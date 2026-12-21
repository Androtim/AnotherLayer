use super::*;
use std::io::Write;

pub(in super::super) fn map_from_text(text: &str, xcb: bool) -> Result<Map, Failure> {
    let path = std::env::temp_dir().join(format!(
        "al-profile-{}-{:?}",
        std::process::id(),
        std::thread::current().id(),
    ));
    let mut file = File::create_new(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    file.write_all(text.as_bytes()).unwrap();
    file.write_all(&[0]).unwrap();
    let size = (text.len() + 1) as u32;
    if xcb {
        Map::read_xcb(file, 1, size)
    } else {
        Map::read(file, 1, size)
    }
}

pub(in super::super) fn custom_keys(xcb: bool, selector: &str, action: &str) -> Map {
    map_from_text(&custom_source(xcb, selector, action), xcb).expect("custom keymap")
}

fn custom_source(xcb: bool, selector: &str, action: &str) -> String {
    let ad01 = if xcb { 160 } else { 24 };
    format!(
        r#"xkb_keymap {{
                xkb_keycodes {{
                    minimum=8; maximum=255;
                    <AD01>={ad01}; <AC01>=38; <AC02>=39;
                    <LFSH>=50; <RALT>=108; <RCTL>=105; <KPDL>=91;
                }};
                xkb_types {{
                    type "ONE" {{ modifiers=None; }};
                    type "LETTERS" {{
                        modifiers=Shift+Lock;
                        map[Shift]=Level2;
                        map[Lock]=Level2;
                        map[Shift+Lock]=Level1;
                    }};
                    type "EXTRA" {{
                        modifiers=Shift+Mod3;
                        map[Shift]=Level2;
                        map[Mod3]=Level3;
                        map[Shift+Mod3]=Level4;
                    }};
                }};
                xkb_compatibility {{
                    interpret Shift_L {{ action=SetMods(modifiers=Shift); }};
                    interpret {selector} {{ action={action}; }};
                }};
                xkb_symbols {{
                    name[Group1]="Custom";
                    name[Group2]="Custom";
                    key <AD01> {{ type="LETTERS", symbols[Group1]=[e,E], symbols[Group2]=[q,Q] }};
                    key <AC01> {{ type="EXTRA", [a,A,NoSymbol,U1F600] }};
                    key <AC02> {{ type="LETTERS", symbols[Group1]=[s,S], symbols[Group3]=[b,B] }};
                    key <LFSH> {{ type="ONE", [Shift_L] }};
                    key <RALT> {{ type="ONE", [{selector}] }};
                    key <RCTL> {{ type="ONE", [Control_R] }};
                    key <KPDL> {{ type="ONE", [KP_Decimal] }};
                }};
            }};"#
    )
}

fn key(map: &Map, scan: u16, code: u32) -> HostKey {
    let mut key = HostKey::new(
        virtual_key_for_scan(scan, 0).unwrap(),
        scan,
        KeyAction::Down,
    );
    map.resolve(&mut key, Some(code));
    key
}

#[test]
fn keyboard_xkb_custom_projection_modifiers() {
    for xcb in [false, true] {
        let mut map = custom_keys(xcb, "ISO_Level3_Shift", "SetMods(modifiers=Mod3)");
        let projection = map.profile().expect("group projection");
        assert!(projection.altgr);
        assert_eq!(projection.virtual_key(16), Some(b'E'.into()));
        let ad01 = if xcb { 160 } else { 24 };
        for (shift, caps, expected) in [
            (false, false, 'e'),
            (true, false, 'E'),
            (false, true, 'E'),
            (true, true, 'e'),
        ] {
            map.masks([u32::from(shift), 0, u32::from(caps) << 1, 0]);
            assert_eq!(key(&map, 16, ad01).text, Some(expected));
            assert_eq!(
                projection.symbol(b'E'.into(), shift, caps, false),
                Some(Some((expected, false)))
            );
        }
        let mod3 = 1 << 5;
        map.masks([mod3, 0, 0, 0]);
        assert!(key(&map, 30, 38).altgr);
        assert_eq!(key(&map, 30, 38).text, None);
        assert_eq!(
            projection.symbol(b'A'.into(), false, false, true),
            Some(None)
        );
        map.masks([mod3 | 1, 0, 0, 0]);
        assert_eq!(key(&map, 30, 38).text, Some('😀'));
        assert_eq!(
            projection.symbol(b'A'.into(), true, false, true),
            Some(Some(('😀', false)))
        );
        assert_eq!(projection.virtual_key(83), None);
        assert_eq!(key(&map, 83, 91).vkey, 0x6e);
        assert!(Arc::ptr_eq(&projection, &map.profile().unwrap()));
        assert_eq!(map.projection.as_ref().unwrap().builds.get(), 1);
    }
}

#[test]
fn keyboard_xkb_altgr_requires_reachable_right_alt() {
    let mod3 = 1 << 5;
    for (selector, action) in [
        ("ISO_Level3_Shift", "NoAction()"),
        ("ISO_Level3_Shift", "SetMods(modifiers=Control)"),
        ("Alt_R", "SetMods(modifiers=Mod1)"),
    ] {
        let mut map = custom_keys(false, selector, action);
        let projection = map.profile().expect("group projection");
        assert!(!projection.altgr, "{selector} {action}");
        assert_eq!(
            projection.symbol(b'A'.into(), true, false, true),
            Some(None)
        );
        map.masks([mod3 | 1, 0, 0, 0]);
        // A mask supplied by the backend can produce live text even if
        // Win32 cannot send the combination through the physical right Alt.
        assert_eq!(key(&map, 30, 38).text, Some('😀'));
    }
}

#[test]
fn keyboard_xkb_right_alt_make_uses_selected_action() {
    let source = custom_source(false, "ISO_Level3_Shift", "SetMods(modifiers=Mod3)").replace(
        "type=\"ONE\", [ISO_Level3_Shift]",
        r#"type="LETTERS", symbols[Group1]=[ISO_Level3_Shift, Alt_R],
           actions[Group1]=[SetMods(modifiers=Mod3), SetMods(modifiers=Mod1)]"#,
    );
    let mut map = map_from_text(&source, false).unwrap();
    let projection = map.profile().unwrap();
    assert!(projection.altgr);
    assert_eq!(
        projection.symbol(b'A'.into(), true, false, true),
        Some(None)
    );

    assert!(key(&map, 0xe038, 108).altgr);
    map.masks([1, 0, 0, 0]);
    assert!(!key(&map, 0xe038, 108).altgr);
    assert!(map.profile().unwrap().altgr);

    // Drive right Alt, then Shift on a separate server state. Use its
    // observed mask so the held lookup cannot pass on a guessed Shift bit.
    let reference = map_from_text(&source, false).unwrap();
    // SAFETY: The second map owns the state and library for these calls.
    let depressed = unsafe {
        let press: unsafe extern "C" fn(Ptr, u32, i32) -> u32 =
            dl_sym(reference._lib.0, c"xkb_state_update_key").unwrap();
        let mods: Lookup = dl_sym(reference._lib.0, c"xkb_state_serialize_mods").unwrap();
        press(reference.state, 108, 1);
        press(reference.state, 50, 1);
        mods(reference.state, 1)
    };
    assert_eq!(depressed, 1 << 5 | 1);
    map.masks([depressed, 0, 0, 0]);
    let input = key(&map, 30, 38);
    assert_eq!(
        projection.held_altgr_symbol(b'A'.into(), true, false, false),
        Some(('😀', false))
    );
    assert_eq!(input.text, Some('😀'));
    assert!(input.altgr);
    assert!(!key(&map, 0xe038, 108).altgr);
}

#[test]
fn keyboard_xkb_right_alt_make_can_be_proven_in_only_one_order() {
    let source = custom_source(false, "ISO_Level3_Shift", "SetMods(modifiers=Mod3)")
        .replace(
            "xkb_types {",
            r#"xkb_types {
                type "GATED_SHIFT" { modifiers=Mod3; map[Mod3]=Level2; };"#,
        )
        .replace(
            "type=\"ONE\", [Shift_L]",
            r#"type="GATED_SHIFT", symbols[Group1]=[Shift_L, Shift_L],
               actions[Group1]=[SetMods(modifiers=Shift), SetMods(modifiers=Mod4)]"#,
        )
        .replace(
            "type=\"ONE\", [ISO_Level3_Shift]",
            r#"type="LETTERS", symbols[Group1]=[ISO_Level3_Shift, Multi_key],
               actions[Group1]=[SetMods(modifiers=Mod3), SetMods(modifiers=Mod3)]"#,
        );
    let mut map = map_from_text(&source, false).unwrap();
    let projection = map.profile().unwrap();
    assert!(projection.altgr);
    assert_eq!(
        projection.symbol(b'A'.into(), true, false, true),
        Some(None)
    );
    map.masks([1, 0, 0, 0]);
    assert!(key(&map, 0xe038, 108).altgr);
}

#[test]
fn keyboard_xkb_group_specific_selector_action_is_not_inherited() {
    let source = custom_source(false, "ISO_Level3_Shift", "SetMods(modifiers=Mod3)").replace(
        "type=\"ONE\", [ISO_Level3_Shift]",
        r#"type="ONE", symbols[Group1]=[ISO_Level3_Shift],
           symbols[Group2]=[ISO_Level3_Shift], actions[Group2]=[SetMods(modifiers=Mod4)]"#,
    );
    let mut map = map_from_text(&source, false).unwrap();
    assert!(map.profile().unwrap().altgr);
    map.masks([0, 0, 0, 1]);
    let second = map.profile().unwrap();
    assert!(!second.altgr);
    assert_eq!(second.symbol(b'A'.into(), true, false, true), Some(None));
    map.masks([0; 4]);
    assert!(map.profile().unwrap().altgr);
}

#[test]
fn keyboard_xkb_level_three_on_another_key_is_live_only() {
    let source = custom_source(false, "Alt_R", "SetMods(modifiers=Mod1)")
        .replace("maximum=255;", "maximum=255; <MENU>=135;")
        .replace(
            "xkb_compatibility {",
            r#"xkb_compatibility {
                virtual_modifiers LevelThree;
                interpret ISO_Level3_Shift {
                    virtualModifier=LevelThree;
                    action=SetMods(modifiers=Mod3);
                };"#,
        )
        .replace(
            "key <KPDL>",
            r#"key <MENU> { type="ONE", [ISO_Level3_Shift] };
                modifier_map Mod3 { <MENU> };
                key <KPDL>"#,
        );
    let mut map = map_from_text(&source, false).unwrap();
    let projection = map.profile().unwrap();
    assert!(!projection.altgr);
    map.masks([1 << 3, 0, 0, 0]);
    assert!(!key(&map, 0xe038, 108).altgr);
    map.masks([1 << 5 | 1, 0, 0, 0]);
    assert_eq!(key(&map, 30, 38).text, Some('😀'));
    assert!(key(&map, 30, 38).altgr);
    assert_eq!(
        projection.symbol(b'A'.into(), true, false, true),
        Some(None)
    );
}

#[test]
fn keyboard_xkb_custom_projection_groups_and_reload() {
    let mut map = custom_keys(false, "ISO_Level3_Shift", "SetMods(modifiers=Mod3)");
    let first = map.profile().unwrap();
    assert_eq!(first.layout, u16::MAX);
    assert_eq!(first.virtual_key(16), Some(b'E'.into()));
    assert_eq!(map.masks([0, 0, 0, 1]), Some(KeyAction::Layout));
    let second = map.profile().unwrap();
    assert_ne!(first.id(), second.id());
    assert_eq!(second.layout, u16::MAX);
    assert_eq!(second.virtual_key(16), Some(b'Q'.into()));
    assert_eq!(second.virtual_key(30), Some(b'A'.into()));
    assert_eq!(key(&map, 30, 38).text, Some('a'));
    map.masks([0, 0, 0, 2]);
    let third = map.profile().unwrap();
    assert_eq!(third.layout, u16::MAX);
    assert_eq!(third.virtual_key(31), Some(b'B'.into()));
    map.masks([0; 4]);
    assert!(Arc::ptr_eq(&map.profile().unwrap(), &first));
    assert_eq!(map.projection.as_ref().unwrap().builds.get(), 3);

    let mut replacement = custom_keys(false, "Alt_R", "SetMods(modifiers=Mod1)");
    assert_ne!(replacement.profile().unwrap().id(), first.id());
    assert!(!replacement.profile().unwrap().altgr);
    assert!(first.altgr);
    let retired = Arc::downgrade(&first);
    drop(first);
    drop(map);
    assert!(retired.upgrade().is_none());

    // Loss of optional projection must leave native key text intact.
    replacement.projection = None;
    assert!(replacement.profile().is_none());
    assert_eq!(key(&replacement, 16, 24).text, Some('e'));
    assert!(map_from_text("invalid keymap", false).is_err());
    assert!(custom_keys(false, "Alt_R", "NoAction()")
        .profile()
        .is_some());
}

#[test]
fn keyboard_xkb_projection_warning_tracks_live_availability() {
    let mut fallback = Fallback::default();
    let mut log = Vec::new();
    for available in [true, false, false, true, false] {
        let mut map = fallback
            .install("Wayland", Ok(custom_keys(false, "Alt_R", "NoAction()")))
            .unwrap();
        if !available {
            map.projection = None;
        }
        for _ in 0..3 {
            let profile = map.profile_with_warning(|| &mut log);
            assert_eq!(profile.is_some(), available);
        }
        if !available {
            assert_eq!(key(&map, 16, 24).text, Some('e'));
        }
    }
    let warning = "[al-rhi] XKB keyboard profile unavailable. Live input remains available.\n";
    assert_eq!(log, warning.repeat(2).as_bytes());
}

#[test]
fn keyboard_xkb_virtual_key_collisions_and_num_lock() {
    let source = custom_source(false, "Alt_R", "NoAction()")
        .replace("maximum=255;", "maximum=255; <AE01>=10;")
        .replace(
            "key <AD01>",
            "key <AE01> { type=\"LETTERS\", [q,Q] }; key <AD01>",
        );
    let mut map = map_from_text(&source, false).unwrap();
    let first = map.profile().unwrap();
    assert_eq!(first.virtual_key(2), Some(b'Q'.into()));
    assert_eq!(first.scan_for_virtual_key(b'Q'.into()), Some(2));
    map.masks([0, 0, 0, 1]);
    let second = map.profile().unwrap();
    // Two physical Qs no longer claim the same virtual key.
    assert_eq!(second.virtual_key(2), Some(b'1'.into()));
    assert_eq!(second.virtual_key(16), Some(b'Q'.into()));

    let mut standard = map_from_text(
        r#"xkb_keymap {
            xkb_keycodes { include "evdev" };
            xkb_types { include "complete" };
            xkb_compatibility { include "complete" };
            xkb_symbols { include "pc+us" };
        };"#,
        false,
    )
    .unwrap();
    let clear = key(&standard, 79, 87);
    assert_eq!((clear.text, clear.locks, clear.vkey), (None, 0, 0x61));
    assert_eq!(standard.masks([0, 0, 1 << 4, 0]), Some(KeyAction::Locks));
    let num = key(&standard, 79, 87);
    assert_eq!((num.text, num.locks, num.vkey), (Some('1'), 2, 0x61));
}

#[test]
fn keyboard_xkb_standard_name_requires_every_letter() {
    // Change positions outside the old three-letter signature while keeping
    // the same group name, and verify both directions in the resulting map.
    let map = map_from_text(
        r#"xkb_keymap {
            xkb_keycodes { include "evdev" };
            xkb_types { include "complete" };
            xkb_compatibility { include "complete" };
            xkb_symbols {
                include "pc+us"
                replace key <AC03> { [ f, F ] };
                replace key <AC04> { [ d, D ] };
            };
        };"#,
        false,
    )
    .unwrap();
    let profile = map.profile().unwrap();
    assert_eq!(profile.layout, u16::MAX);
    for (scan, ch) in [(32, b'F'), (33, b'D')] {
        assert_eq!(key(&map, scan, u32::from(scan) + 8).vkey, ch.into());
        assert_eq!(profile.scan_for_virtual_key(ch.into()), Some(scan));
    }
}
